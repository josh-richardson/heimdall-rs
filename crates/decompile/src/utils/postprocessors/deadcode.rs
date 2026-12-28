use std::collections::HashSet;

use crate::{
    core::{
        ir::{Expr, Statement},
        postprocess::PostprocessorState,
    },
    interfaces::AnalyzedFunction,
    Error,
};

fn local_assignment(statement: &Statement) -> Option<&str> {
    let target = match statement {
        Statement::Assign { target, .. } | Statement::DeclareAssign { target, .. } => target,
        _ => return None,
    };
    match target {
        Expr::Identifier(name) if name.starts_with("var_") => Some(name),
        _ => None,
    }
}

fn statement_usages(statement: &Statement) -> HashSet<String> {
    let mut usages = HashSet::new();
    let mut collect = |expr: &Expr| expr.collect_identifiers(&mut usages);

    match statement {
        Statement::Assign { target, value } | Statement::DeclareAssign { target, value, .. } => {
            if !matches!(target, Expr::Identifier(_)) {
                collect(target);
            }
            collect(value);
        }
        Statement::If { condition } => collect(condition),
        Statement::IfElse { condition, then_body, else_body } => {
            collect(condition);
            for nested in then_body.iter().chain(else_body) {
                usages.extend(statement_usages(nested));
            }
        }
        Statement::While { condition, body } => {
            collect(condition);
            for nested in body {
                usages.extend(statement_usages(nested));
            }
        }
        Statement::Assembly(body) => {
            for nested in body {
                usages.extend(statement_usages(nested));
            }
        }
        Statement::YulBinding { value, .. } => {
            if let Some(value) = value {
                collect(value);
            }
        }
        Statement::Require { condition, reason } => {
            collect(condition);
            if let Some(reason) = reason {
                collect(reason);
            }
        }
        Statement::Return(value) |
        Statement::Expression(value) |
        Statement::KeccakSnapshot(value) => collect(value),
        Statement::Revert(reason) => {
            if let Some(reason) = reason {
                collect(reason);
            }
        }
        Statement::Emit { args, .. } | Statement::AssemblyAssign { args, .. } => {
            for arg in args {
                collect(arg);
            }
        }
        Statement::ExternalCall { address, args, gas, value, .. } => {
            collect(address);
            for arg in args {
                collect(arg);
            }
            if let Some(gas) = gas {
                collect(gas);
            }
            if let Some(value) = value {
                collect(value);
            }
        }
        Statement::Else |
        Statement::Noop |
        Statement::CloseBlock |
        Statement::Break |
        Statement::Continue => {}
    }

    usages
}

fn eliminate_dead_variables_in_block(statements: &mut Vec<Statement>, live_out: &HashSet<String>) {
    let mut live = live_out.clone();
    let mut flat_depth = 0usize;

    for idx in (0..statements.len()).rev() {
        match &mut statements[idx] {
            Statement::CloseBlock => {
                flat_depth += 1;
            }
            Statement::If { condition } => {
                flat_depth = flat_depth.saturating_sub(1);
                condition.collect_identifiers(&mut live);
            }
            Statement::IfElse { condition, then_body, else_body } => {
                eliminate_dead_variables_in_block(then_body, &live);
                eliminate_dead_variables_in_block(else_body, &live);
                condition.collect_identifiers(&mut live);
                for nested in then_body.iter().chain(else_body.iter()) {
                    live.extend(statement_usages(nested));
                }
            }
            Statement::Noop | Statement::Else => {}
            statement => {
                if let Some(var) = local_assignment(statement) {
                    let var = var.to_string();
                    if !live.contains(&var) {
                        *statement = Statement::Noop;
                    } else {
                        let rhs_usages = statement_usages(statement);
                        if flat_depth == 0 {
                            live.remove(&var);
                        }
                        live.extend(rhs_usages);
                    }
                } else {
                    live.extend(statement_usages(statement));
                }
            }
        }
    }

    statements.retain(|statement| !matches!(statement, Statement::Noop));
}

/// Eliminates local assignments that are overwritten or never subsequently referenced.
pub(crate) fn eliminate_dead_variables(
    function: &mut AnalyzedFunction,
    _: &mut PostprocessorState,
) -> Result<(), Error> {
    eliminate_dead_variables_in_block(&mut function.statements, &HashSet::new());
    Ok(())
}

#[cfg(test)]
mod tests {
    use alloy::primitives::U256;

    use super::*;
    use crate::core::types::SolidityType;

    fn assignment(name: &str, value: Expr) -> Statement {
        Statement::DeclareAssign {
            ty: SolidityType::Uint(256),
            target: Expr::identifier(name),
            value,
        }
    }

    #[test]
    fn removes_unused_assignment() {
        let mut function = AnalyzedFunction::new("00000000", false);
        function.statements = vec![
            assignment("var_a", Expr::Literal(U256::from(1))),
            Statement::Return(Expr::Literal(U256::from(1))),
        ];
        eliminate_dead_variables(&mut function, &mut PostprocessorState::default()).unwrap();
        assert_eq!(function.statements.len(), 1);
    }

    #[test]
    fn retains_used_assignment() {
        let mut function = AnalyzedFunction::new("00000000", false);
        function.statements = vec![
            assignment("var_a", Expr::identifier("arg0")),
            Statement::Return(Expr::identifier("var_a")),
        ];
        eliminate_dead_variables(&mut function, &mut PostprocessorState::default()).unwrap();
        assert_eq!(function.statements.len(), 2);
    }

    #[test]
    fn retains_usage_in_storage_target() {
        let mut function = AnalyzedFunction::new("00000000", false);
        function.statements = vec![
            assignment("var_a", Expr::identifier("arg0")),
            Statement::Assign {
                target: Expr::index("storage", Expr::identifier("var_a")),
                value: Expr::Literal(U256::from(1)),
            },
        ];
        eliminate_dead_variables(&mut function, &mut PostprocessorState::default()).unwrap();
        assert_eq!(function.statements.len(), 2);
    }

    #[test]
    fn eliminates_cascading_dead_variables_and_nested_if_else_dead_code() {
        let mut function = AnalyzedFunction::new("00000000", false);
        function.statements = vec![
            assignment("var_a", Expr::identifier("arg0")),
            assignment("var_b", Expr::identifier("var_a")),
            Statement::IfElse {
                condition: Expr::identifier("cond"),
                then_body: vec![
                    assignment("var_dead", Expr::identifier("var_b")),
                    assignment("var_live", Expr::Literal(U256::from(42))),
                ],
                else_body: Vec::new(),
            },
            Statement::Return(Expr::identifier("var_live")),
        ];
        eliminate_dead_variables(&mut function, &mut PostprocessorState::default()).unwrap();
        assert_eq!(
            function.statements,
            vec![
                Statement::IfElse {
                    condition: Expr::identifier("cond"),
                    then_body: vec![assignment("var_live", Expr::Literal(U256::from(42)))],
                    else_body: Vec::new(),
                },
                Statement::Return(Expr::identifier("var_live")),
            ]
        );
    }
}
