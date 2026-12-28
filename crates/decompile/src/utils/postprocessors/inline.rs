use std::collections::HashSet;

use crate::{
    core::{
        ir::{Expr, Statement},
        postprocess::PostprocessorState,
    },
    interfaces::AnalyzedFunction,
    Error,
};

fn assignment(statement: &Statement) -> Option<(&str, &Expr)> {
    match statement {
        Statement::Assign { target: Expr::Identifier(name), value } |
        Statement::DeclareAssign { target: Expr::Identifier(name), value, .. }
            if name.starts_with("var_") =>
        {
            Some((name, value))
        }
        _ => None,
    }
}

fn is_trivial_alias(expr: &Expr) -> bool {
    matches!(expr, Expr::Identifier(_) | Expr::Literal(_) | Expr::Bool(_) | Expr::StringLiteral(_))
}

fn is_pure_inline_candidate(expr: &Expr) -> bool {
    match expr {
        Expr::Empty |
        Expr::Identifier(_) |
        Expr::Literal(_) |
        Expr::Bool(_) |
        Expr::StringLiteral(_) => true,
        Expr::Unary { value, .. } | Expr::Cast { value, .. } => is_pure_inline_candidate(value),
        Expr::Binary { lhs, rhs, .. } => {
            is_pure_inline_candidate(lhs) && is_pure_inline_candidate(rhs)
        }
        Expr::Member { base, .. } => is_pure_inline_candidate(base),
        Expr::Call { callee, args } if matches!(callee.as_str(), "blockhash" | "keccak256") => {
            args.iter().all(is_pure_inline_candidate)
        }
        Expr::Tuple(items) => items.iter().all(is_pure_inline_candidate),
        Expr::Raw(_) |
        Expr::Index { .. } |
        Expr::Slice { .. } |
        Expr::Keccak { .. } |
        Expr::StorageAccess(_) |
        Expr::Call { .. } => false,
    }
}

fn usage_count(statement: &Statement, variable: &str) -> usize {
    let mut count: usize = 0;
    let mut statement = statement.clone();
    statement.visit_exprs_mut(&mut |expr| {
        if matches!(expr, Expr::Identifier(name) if name == variable) {
            count += 1;
        }
    });

    if matches!(
        statement,
        Statement::Assign { target: Expr::Identifier(ref name), .. } |
        Statement::DeclareAssign { target: Expr::Identifier(ref name), .. }
            if name == variable
    ) {
        count = count.saturating_sub(1);
    }
    count
}

fn statement_assigns(statement: &Statement, predicate: &impl Fn(&str) -> bool) -> bool {
    match statement {
        Statement::Assign { target: Expr::Identifier(name), .. } |
        Statement::DeclareAssign { target: Expr::Identifier(name), .. } => predicate(name),
        Statement::AssemblyAssign { target, .. } | Statement::YulBinding { name: target, .. } => {
            predicate(target)
        }
        Statement::While { body, .. } | Statement::Assembly(body) => {
            body.iter().any(|statement| statement_assigns(statement, predicate))
        }
        Statement::IfElse { then_body, else_body, .. } => {
            then_body.iter().chain(else_body).any(|stmt| statement_assigns(stmt, predicate))
        }
        _ => false,
    }
}

fn collect_statement_identifiers(statement: &Statement, identifiers: &mut HashSet<String>) {
    let mut cloned = statement.clone();
    cloned.visit_exprs_mut(&mut |expr| {
        if let Expr::Identifier(name) = expr {
            identifiers.insert(name.clone());
        }
    });
}

fn inline_block(statements: &mut [Statement], live_out: &HashSet<String>) {
    for assignment_idx in 0..statements.len() {
        let Some((variable, value)) = assignment(&statements[assignment_idx]) else {
            continue
        };
        let variable = variable.to_string();
        let value = value.clone();
        if !is_pure_inline_candidate(&value) {
            continue
        }
        let mut identifiers = HashSet::new();
        value.collect_identifiers(&mut identifiers);
        if identifiers.contains(&variable) {
            continue
        }

        let end = (assignment_idx + 1..statements.len())
            .find(|&idx| {
                assignment(&statements[idx]).is_some_and(|(name, _)| name == variable)
            })
            .unwrap_or(statements.len());
        // Do not erase an assignment whose value may still be read after this block.
        if end == statements.len() && live_out.contains(&variable) {
            continue
        }
        // Substitution is only sound while neither the target (inside a nested branch) nor any
        // identifier captured by the value is reassigned before the end of the live range.
        if statements[assignment_idx + 1..end].iter().any(|statement| {
            statement_assigns(statement, &|name| name == variable || identifiers.contains(name))
        }) {
            continue
        }
        let uses = statements[assignment_idx + 1..end]
            .iter()
            .map(|statement| usage_count(statement, &variable))
            .sum::<usize>();
        if uses == 0 || (uses != 1 && !is_trivial_alias(&value)) {
            continue
        }

        for statement in &mut statements[assignment_idx + 1..end] {
            statement.visit_exprs_mut(&mut |expr| {
                if matches!(expr, Expr::Identifier(name) if name == &variable) {
                    *expr = value.clone();
                }
            });
        }
        statements[assignment_idx] = Statement::Noop;
    }

    for idx in 0..statements.len() {
        if !matches!(statements[idx], Statement::IfElse { .. }) {
            continue;
        }
        let mut child_live_out = live_out.clone();
        for trailing in &statements[idx + 1..] {
            collect_statement_identifiers(trailing, &mut child_live_out);
        }
        if let Statement::IfElse { then_body, else_body, .. } = &mut statements[idx] {
            inline_block(then_body, &child_live_out);
            inline_block(else_body, &child_live_out);
        }
    }
}

/// Inlines pure local values used exactly once before their next assignment.
pub(crate) fn inline_single_use_variables(
    function: &mut AnalyzedFunction,
    _: &mut PostprocessorState,
) -> Result<(), Error> {
    inline_block(&mut function.statements, &HashSet::new());
    Ok(())
}

#[cfg(test)]
mod tests {
    use alloy::primitives::U256;

    use super::*;
    use crate::core::{
        ir::{RenderTarget, Statement},
        types::SolidityType,
    };

    #[test]
    fn inlines_single_use_cast() {
        let mut function = AnalyzedFunction::new("00000000", false);
        function.statements = vec![
            Statement::DeclareAssign {
                ty: SolidityType::Address,
                target: Expr::identifier("var_a"),
                value: Expr::Cast {
                    ty: SolidityType::Address,
                    value: Box::new(Expr::identifier("arg0")),
                },
            },
            Statement::Return(Expr::index("storage_map_a", Expr::identifier("var_a"))),
        ];
        inline_single_use_variables(&mut function, &mut PostprocessorState::default()).unwrap();
        assert!(matches!(function.statements[0], Statement::Noop));
        assert_eq!(
            function.statements[1].render(RenderTarget::Solidity),
            "return storage_map_a[address(arg0)];"
        );
    }

    #[test]
    fn inlines_single_use_pure_builtin() {
        let mut function = AnalyzedFunction::new("00000000", false);
        function.statements = vec![
            Statement::DeclareAssign {
                ty: SolidityType::FixedBytes(32),
                target: Expr::identifier("var_a"),
                value: Expr::Call {
                    callee: "blockhash".to_string(),
                    args: vec![Expr::identifier("arg0")],
                },
            },
            Statement::Return(Expr::identifier("var_a")),
        ];
        inline_single_use_variables(&mut function, &mut PostprocessorState::default()).unwrap();
        assert_eq!(
            function.statements[1].render(RenderTarget::Solidity),
            "return blockhash(arg0);"
        );
    }

    #[test]
    fn does_not_inline_when_operand_is_reassigned_before_use() {
        let mut function = AnalyzedFunction::new("00000000", false);
        function.statements = vec![
            Statement::Assign {
                target: Expr::identifier("var_a"),
                value: Expr::binary(
                    crate::core::ir::BinaryOp::Add,
                    Expr::identifier("var_b"),
                    Expr::Literal(U256::from(1)),
                ),
            },
            Statement::Assign {
                target: Expr::identifier("var_b"),
                value: Expr::Literal(U256::from(99)),
            },
            Statement::Return(Expr::identifier("var_a")),
        ];
        inline_single_use_variables(&mut function, &mut PostprocessorState::default()).unwrap();
        assert!(!matches!(function.statements[0], Statement::Noop));
        assert_eq!(function.statements[2].render(RenderTarget::Solidity), "return var_a;");
    }

    #[test]
    fn does_not_inline_multiple_uses() {
        let mut function = AnalyzedFunction::new("00000000", false);
        function.statements = vec![
            Statement::Assign {
                target: Expr::identifier("var_a"),
                value: Expr::binary(
                    crate::core::ir::BinaryOp::Add,
                    Expr::identifier("arg0"),
                    Expr::Literal(U256::from(1)),
                ),
            },
            Statement::Return(Expr::binary(
                crate::core::ir::BinaryOp::Add,
                Expr::identifier("var_a"),
                Expr::identifier("var_a"),
            )),
        ];
        inline_single_use_variables(&mut function, &mut PostprocessorState::default()).unwrap();
        assert!(!matches!(function.statements[0], Statement::Noop));
    }

    #[test]
    fn inlines_inside_nested_if_else_without_clobbering_live_out() {
        let mut function = AnalyzedFunction::new("00000000", false);
        function.statements = vec![
            Statement::IfElse {
                condition: Expr::identifier("cond"),
                then_body: vec![
                    Statement::DeclareAssign {
                        ty: SolidityType::Uint(256),
                        target: Expr::identifier("var_a"),
                        value: Expr::binary(
                            crate::core::ir::BinaryOp::Add,
                            Expr::identifier("arg0"),
                            Expr::Literal(U256::from(1)),
                        ),
                    },
                    Statement::Return(Expr::identifier("var_a")),
                ],
                else_body: vec![
                    Statement::Assign {
                        target: Expr::identifier("var_b"),
                        value: Expr::Literal(U256::from(7)),
                    },
                    Statement::Expression(Expr::identifier("var_b")),
                ],
            },
            Statement::Return(Expr::identifier("var_b")),
        ];
        inline_single_use_variables(&mut function, &mut PostprocessorState::default()).unwrap();
        let Statement::IfElse { then_body, else_body, .. } = &function.statements[0] else {
            panic!("expected IfElse");
        };
        assert!(matches!(then_body[0], Statement::Noop));
        assert_eq!(then_body[1].render(RenderTarget::Solidity), "return arg0 + 0x01;");
        // `var_b` is live after the IfElse, so its assignment in `else_body` must be kept.
        assert!(!matches!(else_body[0], Statement::Noop));
    }
}
