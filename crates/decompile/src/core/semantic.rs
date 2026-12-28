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

fn fixed_non_transient_slot<'a>(
    expr: &'a Expr,
    storage: &HashMap<String, StorageVariable>,
) -> Option<&'a str> {
    let Expr::Identifier(name) = expr else { return None };
    let slot = storage.get(name)?;
    slot.slot.as_ref()?.parse::<U256>().ok()?;
    (!slot.typ.is_mapping() && !slot.is_transient).then_some(name)
}

fn is_pure_revert_block(statements: &[Statement]) -> bool {
    if statements.is_empty() {
        return false;
    }
    let Some(last) = statements.last() else { return false };
    if !matches!(last, Statement::Revert(_)) {
        return false;
    }
    statements[..statements.len() - 1].iter().all(|stmt| {
        matches!(
            stmt,
            Statement::Expression(Expr::Call { callee, .. }) if callee == "mstore"
        )
    })
}

fn is_calldata_size_check(statement: &Statement) -> bool {
    let Statement::Require { condition, reason: None } = statement else { return false };
    let mut mentions_calldata = false;
    let mut mentions_storage_or_call = false;
    condition.clone().visit_mut(&mut |expr| {
        if matches!(expr, Expr::Identifier(name) if name == "msg.data.length") {
            mentions_calldata = true;
        }
        if matches!(expr, Expr::Identifier(name) if name.starts_with("store_") || name == "msg.sender") {
            mentions_storage_or_call = true;
        }
    });
    mentions_calldata && !mentions_storage_or_call
}

fn is_pure_entry_preamble(statement: &Statement) -> bool {
    match statement {
        Statement::Expression(Expr::Raw(raw)) if raw.trim_start().starts_with("//") => true,
        Statement::Require { condition: Expr::Bool(true), reason: None } => true,
        Statement::Require {
            condition: Expr::Unary { op: UnaryOp::LogicalNot, value },
            reason: None,
        } if matches!(&**value, Expr::Literal(v) if v.is_zero()) => true,
        _ => is_calldata_size_check(statement),
    }
}
fn unwrap_address_cast(expr: &Expr) -> &Expr {
    match expr {
        Expr::Cast { ty: super::types::SolidityType::Address, value } => value,
        other => other,
    }
}

fn sender_slot_pair<'a>(
    lhs: &'a Expr,
    rhs: &'a Expr,
    storage: &HashMap<String, StorageVariable>,
) -> Option<&'a str> {
    let sender = |expr: &Expr| {
        matches!(unwrap_address_cast(expr), Expr::Identifier(name) if name == "msg.sender")
    };
    let slot = if sender(lhs) {
        rhs
    } else if sender(rhs) {
        lhs
    } else {
        return None;
    };
    fixed_non_transient_slot(unwrap_address_cast(slot), storage)
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct OwnerGuardMatch {
    slot_name: String,
    guard_statement: Statement,
    index: usize,
    unwrap_branch: Option<bool>, // Some(true) => unwrap then_body, Some(false) => unwrap else_body
}

fn owner_guard_at(
    statements: &[Statement],
    storage: &HashMap<String, StorageVariable>,
) -> Option<OwnerGuardMatch> {
    let index = statements.iter().take_while(|stmt| is_pure_entry_preamble(stmt)).count();
    let statement = statements.get(index)?;
    match statement {
        Statement::Require { condition: Expr::Binary { op: BinaryOp::Eq, lhs, rhs }, .. } => {
            let name = sender_slot_pair(lhs, rhs, storage)?;
            Some(OwnerGuardMatch {
                slot_name: name.to_owned(),
                guard_statement: statement.clone(),
                index,
                unwrap_branch: None,
            })
        }
        Statement::IfElse { condition, then_body, else_body } => match condition {
            // `if (msg.sender != owner)` or `if (msg.sender - owner)` -> revert in then_body
            Expr::Binary { op: BinaryOp::Ne | BinaryOp::Sub, lhs, rhs }
                if is_pure_revert_block(then_body) && !else_body.is_empty() =>
            {
                let name = sender_slot_pair(lhs, rhs, storage)?;
                let guard = Statement::Require {
                    condition: Expr::binary(
                        BinaryOp::Eq,
                        Expr::identifier("msg.sender"),
                        Expr::identifier(name),
                    ),
                    reason: None,
                };
                Some(OwnerGuardMatch {
                    slot_name: name.to_owned(),
                    guard_statement: guard,
                    index,
                    unwrap_branch: Some(false),
                })
            }
            // `if (msg.sender == owner) { body } else { revert }`
            Expr::Binary { op: BinaryOp::Eq, lhs, rhs }
                if is_pure_revert_block(else_body) && !then_body.is_empty() =>
            {
                let name = sender_slot_pair(lhs, rhs, storage)?;
                let guard = Statement::Require {
                    condition: Expr::binary(
                        BinaryOp::Eq,
                        Expr::identifier("msg.sender"),
                        Expr::identifier(name),
                    ),
                    reason: None,
                };
                Some(OwnerGuardMatch {
                    slot_name: name.to_owned(),
                    guard_statement: guard,
                    index,
                    unwrap_branch: Some(true),
                })
            }
            _ => None,
        },
        _ => None,
    }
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
    // Pattern 1: linear `require(cond); lock = locked; ...body...; lock = unlocked; [return ...;]`
    let (core, has_trailing_return) = match statements.last() {
        Some(Statement::Return(_)) => (&statements[..statements.len() - 1], true),
        _ => (statements, false),
    };
    if let [check @ Statement::Require { condition, .. }, lock @ Statement::Assign { target, value }, body @ .., unlock @ Statement::Assign { target: reset_target, value: reset_value }] =
        core
    {
        if scalar_slot(target, storage).is_some() &&
            target == reset_target &&
            guard_accepts(condition, target, literal(value)?) == Some(false) &&
            guard_accepts(condition, target, literal(reset_value)?) == Some(true) &&
            body.iter().all(structured_lock_body) &&
            (!has_trailing_return || !body.is_empty())
        {
            return Some(SemanticModifier {
                name: "nonReentrant",
                before: vec![check.clone(), lock.clone()],
                after: vec![unlock.clone()],
            });
        }
    }

    // Pattern 2: wrapped `if (cond) { lock = locked; ...body...; lock = unlocked; } else { revert; }`
    let [Statement::IfElse { condition, then_body, else_body }] = statements else {
        return None;
    };
    if !is_pure_revert_block(else_body) {
        return None;
    }
    let [lock @ Statement::Assign { target, value }, body @ .., unlock @ Statement::Assign { target: reset_target, value: reset_value }] =
        then_body.as_slice()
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
        before: vec![
            Statement::Require { condition: condition.clone(), reason: None },
            lock.clone(),
        ],
        after: vec![unlock.clone()],
    })
}

pub(crate) fn eligible(function: &AnalyzedFunction) -> bool {
    function.analyzer_type == AnalyzerType::Solidity &&
        !function.fallback &&
        !function.assembly_fallback &&
        function.truncations.is_empty() &&
        !function.notices.iter().any(|notice| notice.starts_with("Incomplete decompilation:"))
}

fn eligible_for_prefix_guard(function: &AnalyzedFunction) -> bool {
    function.analyzer_type == AnalyzerType::Solidity &&
        !function.fallback &&
        !function.assembly_fallback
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
    // Let an existing getter or packed struct keep its chosen name and declaration.
    if !name_is_free("owner", functions, storage) ||
        storage.get(old_name).is_none_or(|var| var.packed_struct.is_some()) ||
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
            .filter(|function| eligible_for_prefix_guard(function))
            .filter_map(|function| owner_guard_at(&function.statements, storage))
            .collect();
        let mut repeated = owner_candidates.iter().filter(|candidate| {
            owner_candidates
                .iter()
                .filter(|other| other.slot_name == candidate.slot_name)
                .count() >= 2
        });
        if let Some(first) = repeated.next() {
            if repeated.all(|other| other.slot_name == first.slot_name) {
                let slot_name = first.slot_name.clone();
                let modifier = SemanticModifier {
                    name: "onlyOwner",
                    before: vec![first.guard_statement.clone()],
                    after: vec![],
                };
                apply_owner_modifier(functions, storage, &slot_name, &modifier);
                rename_owner(&slot_name, functions, storage);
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
                apply_lock_modifier(functions, &modifier);
            }
        }
    }
}

fn apply_owner_modifier(
    functions: &mut [AnalyzedFunction],
    storage: &HashMap<String, StorageVariable>,
    slot_name: &str,
    modifier: &SemanticModifier,
) {
    for function in functions.iter_mut().filter(|function| eligible_for_prefix_guard(function)) {
        let Some(matched) = owner_guard_at(&function.statements, storage) else {
            continue;
        };
        if matched.slot_name != slot_name {
            continue;
        }
        match matched.unwrap_branch {
            None => {
                function.statements.remove(matched.index);
            }
            Some(use_then) => {
                let Statement::IfElse { then_body, else_body, .. } =
                    function.statements.remove(matched.index)
                else {
                    unreachable!();
                };
                let replacement = if use_then { then_body } else { else_body };
                function.statements.splice(matched.index..matched.index, replacement);
            }
        }
        function.logic.clear();
        function.render_statements();
        function.semantic_modifiers.push(modifier.clone());
    }
}

fn apply_lock_modifier(functions: &mut [AnalyzedFunction], modifier: &SemanticModifier) {
    for function in functions.iter_mut().filter(|function| eligible(function)) {
        if modifier.matches(&function.statements) && !lock_guard_body_is_opaque(function, modifier) {
            function.statements.truncate(function.statements.len() - modifier.after.len());
            function.statements.drain(..modifier.before.len());
            function.logic.clear();
            function.render_statements();
            function.semantic_modifiers.push(modifier.clone());
            continue;
        }
        // Linear pattern with trailing `return ...;` right after unlock.
        if let Some(Statement::Return(_)) = function.statements.last() {
            let prefix_len = function.statements.len() - 1;
            if modifier.matches(&function.statements[..prefix_len]) &&
                function.statements[modifier.before.len()..prefix_len - modifier.after.len()]
                    .iter()
                    .all(structured_lock_body)
            {
                let ret = function.statements.pop().unwrap();
                function.statements.truncate(function.statements.len() - modifier.after.len());
                function.statements.drain(..modifier.before.len());
                function.statements.push(ret);
                function.logic.clear();
                function.render_statements();
                function.semantic_modifiers.push(modifier.clone());
                continue;
            }
        }
        // Wrapped `IfElse` pattern.
        if let [Statement::IfElse { condition, then_body, else_body }] =
            function.statements.as_slice()
        {
            if is_pure_revert_block(else_body) &&
                modifier.before.len() == 2 &&
                matches!(&modifier.before[0], Statement::Require { condition: c, .. } if c == condition) &&
                then_body.starts_with(&modifier.before[1..]) &&
                then_body.ends_with(&modifier.after) &&
                then_body[1..then_body.len() - modifier.after.len()]
                    .iter()
                    .all(structured_lock_body)
            {
                let mut body = then_body[1..then_body.len() - modifier.after.len()].to_vec();
                function.statements.clear();
                function.statements.append(&mut body);
                function.logic.clear();
                function.render_statements();
                function.semantic_modifiers.push(modifier.clone());
            }
        }
    }
}

fn lock_guard_body_is_opaque(function: &AnalyzedFunction, modifier: &SemanticModifier) -> bool {
    !function.statements[modifier.before.len()..function.statements.len() - modifier.after.len()]
        .iter()
        .all(structured_lock_body)
}
