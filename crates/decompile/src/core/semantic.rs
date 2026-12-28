use alloy::primitives::U256;
use hashbrown::HashMap;

use super::{
    analyze::AnalyzerType,
    ir::{BinaryOp, Expr, Statement, UnaryOp},
    out::source::StorageVariable,
};
use crate::interfaces::AnalyzedFunction;

/// A shared guard lifted from equivalent function prefixes and, for locks, suffixes.
#[derive(Clone, Debug)]
pub(crate) struct SemanticModifier {
    pub name: &'static str,
    pub before: Vec<Statement>,
    pub after: Vec<Statement>,
}

impl SemanticModifier {
    fn matches(&self, statements: &[Statement]) -> bool {
        statements.len() >= self.before.len() + self.after.len() &&
            statements.starts_with(&self.before) &&
            statements.ends_with(&self.after)
    }
}

fn scalar_slot<'a>(expr: &'a Expr, storage: &HashMap<String, StorageVariable>) -> Option<&'a str> {
    let Expr::Identifier(name) = expr else { return None };
    let slot = storage.get(name)?;
    // A name alone is insufficient: dynamically indexed slots also get generated names.
    slot.slot.as_ref()?.parse::<U256>().ok()?;
    (!slot.typ.is_mapping() && slot.packed_struct.is_none()).then_some(name)
}

fn owner_guard<'a>(
    statement: &'a Statement,
    storage: &HashMap<String, StorageVariable>,
) -> Option<&'a str> {
    let Statement::Require { condition: Expr::Binary { op: BinaryOp::Eq, lhs, rhs }, .. } =
        statement
    else {
        return None;
    };
    let sender = |expr: &Expr| matches!(expr, Expr::Identifier(name) if name == "msg.sender");
    let slot = if sender(lhs) {
        rhs
    } else if sender(rhs) {
        lhs
    } else {
        return None;
    };
    let slot = match &**slot {
        Expr::Cast { ty: super::types::SolidityType::Address, value } => value,
        slot => slot,
    };
    let name = scalar_slot(slot, storage)?;
    (!storage[name].is_transient).then_some(name)
}

fn literal(expr: &Expr) -> Option<U256> {
    match expr {
        Expr::Literal(value) => Some(*value),
        Expr::Bool(value) => Some(U256::from(u8::from(*value))),
        _ => None,
    }
}

fn guard_accepts(condition: &Expr, slot: &Expr, value: U256) -> Option<bool> {
    if condition == slot {
        return Some(!value.is_zero());
    }
    match condition {
        Expr::Unary { op: UnaryOp::LogicalNot, value: inner } if &**inner == slot => {
            Some(value.is_zero())
        }
        Expr::Binary { op, lhs, rhs } => {
            let other = if &**lhs == slot {
                literal(rhs)?
            } else if &**rhs == slot {
                literal(lhs)?
            } else {
                return None;
            };
            match op {
                BinaryOp::Eq => Some(value == other),
                BinaryOp::Ne => Some(value != other),
                _ => None,
            }
        }
        _ => None,
    }
}

fn structured_lock_body(statement: &Statement) -> bool {
    match statement {
        // A successful early exit, assembly exit, or unstructured edge could skip the reset.
        Statement::Return(_) |
        Statement::Assembly(_) |
        Statement::AssemblyAssign { .. } |
        Statement::If { .. } |
        Statement::Else |
        Statement::CloseBlock => false,
        Statement::IfElse { then_body, else_body, .. } => {
            then_body.iter().chain(else_body).all(structured_lock_body)
        }
        Statement::While { body, .. } => body.iter().all(structured_lock_body),
        _ => {
            let mut opaque = false;
            statement.clone().visit_exprs_mut(&mut |expr| {
                opaque |= matches!(expr, Expr::Raw(_)) ||
                    matches!(expr, Expr::Call { callee, .. }
                    if matches!(callee.as_str(), "selfdestruct" | "stop" | "return"));
            });
            !opaque
        }
    }
}

fn lock_guard(
    statements: &[Statement],
    storage: &HashMap<String, StorageVariable>,
) -> Option<SemanticModifier> {
    let [check @ Statement::Require { condition, .. }, lock @ Statement::Assign { target, value }, body @ .., unlock @ Statement::Assign { target: reset_target, value: reset_value }] =
        statements
    else {
        return None;
    };
    scalar_slot(target, storage)?;
    if target != reset_target ||
        guard_accepts(condition, target, literal(value)?) != Some(false) ||
        guard_accepts(condition, target, literal(reset_value)?) != Some(true) ||
        !body.iter().all(structured_lock_body)
    {
        return None;
    }
    Some(SemanticModifier {
        name: "nonReentrant",
        before: vec![check.clone(), lock.clone()],
        after: vec![unlock.clone()],
    })
}

pub(crate) fn eligible(function: &AnalyzedFunction) -> bool {
    function.analyzer_type == AnalyzerType::Solidity &&
        !function.fallback &&
        function.truncations.is_empty() &&
        !function.notices.iter().any(|notice| notice.starts_with("Incomplete decompilation:"))
}

fn name_is_free(
    name: &str,
    functions: &[AnalyzedFunction],
    storage: &HashMap<String, StorageVariable>,
) -> bool {
    !storage.contains_key(name) && !functions.iter().any(|function| function.emitted_name() == name)
}

fn rename_owner(
    old_name: &str,
    functions: &mut [AnalyzedFunction],
    storage: &mut HashMap<String, StorageVariable>,
) {
    // Let an existing getter keep its chosen name and declaration.
    if !name_is_free("owner", functions, storage) ||
        functions.iter().any(|function| function.maybe_getter_for.as_deref() == Some(old_name))
    {
        return;
    }
    let Some(variable) = storage.remove(old_name) else { return };
    storage.insert("owner".to_owned(), variable);
    for function in functions {
        for statement in &mut function.statements {
            rename_expr(statement, old_name);
        }
        for modifier in &mut function.semantic_modifiers {
            for statement in modifier.before.iter_mut().chain(&mut modifier.after) {
                rename_expr(statement, old_name);
            }
        }
        function.render_statements();
    }
}

fn rename_expr(statement: &mut Statement, old_name: &str) {
    statement.visit_exprs_mut(&mut |expr| {
        if matches!(expr, Expr::Identifier(name) if name == old_name) {
            *expr = Expr::identifier("owner");
        }
    });
}

/// Recover repeated guards without moving a check past any original operation.
pub(crate) fn recover_roles(
    functions: &mut [AnalyzedFunction],
    storage: &mut HashMap<String, StorageVariable>,
) {
    if name_is_free("onlyOwner", functions, storage) {
        let owner_candidates: Vec<_> = functions
            .iter()
            .filter(|function| eligible(function))
            .filter_map(|function| function.statements.first())
            .filter_map(|guard| owner_guard(guard, storage).map(|name| (guard, name)))
            .collect();
        let mut repeated = owner_candidates.iter().filter(|(guard, _)| {
            owner_candidates.iter().filter(|(other, _)| other == guard).count() >= 2
        });
        if let Some((guard, name)) = repeated.next() {
            if repeated.all(|(other, _)| other == guard) {
                let name = (*name).to_owned();
                let modifier = SemanticModifier {
                    name: "onlyOwner",
                    before: vec![(*guard).clone()],
                    after: vec![],
                };
                apply_modifier(functions, &modifier);
                rename_owner(&name, functions, storage);
            }
        }
    }

    if name_is_free("nonReentrant", functions, storage) {
        let mut locks = functions
            .iter()
            .filter(|function| eligible(function))
            .filter_map(|function| lock_guard(&function.statements, storage));
        if let Some(modifier) = locks.next() {
            let matching = locks
                .clone()
                .filter(|other| other.before == modifier.before && other.after == modifier.after)
                .count();
            if matching > 0 &&
                locks.all(|other| {
                    other.before == modifier.before && other.after == modifier.after
                })
            {
                apply_modifier(functions, &modifier);
            }
        }
    }
}

fn apply_modifier(functions: &mut [AnalyzedFunction], modifier: &SemanticModifier) {
    for function in functions.iter_mut().filter(|function| eligible(function)) {
        if !modifier.matches(&function.statements) ||
            (modifier.name == "nonReentrant" && lock_guard_body_is_opaque(function, modifier))
        {
            continue;
        }
        function.statements.truncate(function.statements.len() - modifier.after.len());
        function.statements.drain(..modifier.before.len());
        function.logic.clear();
        function.render_statements();
        function.semantic_modifiers.push(modifier.clone());
    }
}

fn lock_guard_body_is_opaque(function: &AnalyzedFunction, modifier: &SemanticModifier) -> bool {
    !function.statements[modifier.before.len()..function.statements.len() - modifier.after.len()]
        .iter()
        .all(structured_lock_body)
}
