use std::sync::OnceLock;

use alloy::primitives::{keccak256, U256};
use heimdall_common::utils::strings::base26_encode;

use crate::{
    core::{
        ir::{BinaryOp, Expr, Statement},
        postprocess::PostprocessorState,
        types::SolidityType,
    },
    Error,
};

fn keccak_minus_one(label: &str) -> U256 {
    U256::from_be_bytes(keccak256(label.as_bytes()).0).wrapping_sub(U256::from(1))
}

fn erc7201_slot(namespace: &str) -> U256 {
    let inner = U256::from_be_bytes(keccak256(namespace.as_bytes()).0).wrapping_sub(U256::from(1));
    let outer = U256::from_be_bytes(keccak256(inner.to_be_bytes::<32>()).0);
    outer & !U256::from(0xffu8)
}

/// Resolves well-known 256-bit transient storage slot constants to their canonical names and types.
pub(crate) fn known_transient_slot_name(slot: U256) -> Option<(&'static str, SolidityType)> {
    static KNOWN_SLOTS: OnceLock<[(U256, &'static str, SolidityType); 6]> = OnceLock::new();
    let slots = KNOWN_SLOTS.get_or_init(|| {
        [
            // Uniswap v4 PoolManager (Lock.sol / NonzeroDeltaCount.sol)
            (keccak_minus_one("Unlocked"), "UNLOCKED", SolidityType::Bool),
            (keccak_minus_one("NonzeroDeltaCount"), "NONZERO_DELTA_COUNT", SolidityType::Uint(256)),
            // Uniswap v4 PositionManager / ReentrancyLock
            (keccak_minus_one("LockedBy"), "LOCKED_BY", SolidityType::Address),
            // Uniswap UniversalRouter (Locker.sol / MaxBalance)
            (keccak_minus_one("Locker"), "LOCKER", SolidityType::Address),
            (keccak_minus_one("MaxAmountIn"), "MAX_AMOUNT_IN", SolidityType::Uint(256)),
            // OpenZeppelin ReentrancyGuardTransient (ERC-7201)
            (
                erc7201_slot("openzeppelin.storage.ReentrancyGuard"),
                "REENTRANCY_GUARD",
                SolidityType::Uint(256),
            ),
        ]
    });

    slots.iter().find(|(known_slot, _, _)| *known_slot == slot).map(|(_, name, ty)| (*name, ty.clone()))
}

fn is_transient_base(expr: &Expr) -> bool {
    matches!(expr, Expr::Raw(name) | Expr::Identifier(name) if name == "transient")
}

fn expression_type(expr: &Expr, state: &PostprocessorState) -> SolidityType {
    match expr {
        Expr::Cast { ty, .. } => ty.clone(),
        Expr::Identifier(name) => {
            state.memory_type_map.get(name).cloned().unwrap_or(SolidityType::FixedBytes(32))
        }
        Expr::Binary { op, .. }
            if !matches!(op, BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor) =>
        {
            SolidityType::Uint(256)
        }
        Expr::Literal(_) => SolidityType::Uint(256),
        _ => SolidityType::FixedBytes(32),
    }
}

fn mapping_key(slot: &Expr) -> Option<Expr> {
    match slot {
        Expr::Call { callee, args } if callee == "keccak256" => args.first().cloned(),
        _ => None,
    }
}

/// Replaces transient-storage accesses with stable variable references and infers their types.
pub(crate) fn transient_postprocessor(
    statement: &mut Statement,
    state: &mut PostprocessorState,
) -> Result<(), Error> {
    // Track conditional nesting depth so we don't record block-local variables.
    match statement {
        Statement::If { .. } => state.conditional_depth += 1,
        // The else arm remains conditional until its matching closing marker.
        Statement::CloseBlock => {
            state.conditional_depth = state.conditional_depth.saturating_sub(1);
        }
        _ => {}
    }

    statement.visit_exprs_mut(&mut |expr| {
        let Expr::Index { base, index } = expr else { return };
        if !is_transient_base(base) {
            return;
        }

        let storage_loc = Expr::Index { base: base.clone(), index: index.clone() };
        let replacement = state.transient_map.get(&storage_loc).cloned().unwrap_or_else(|| {
            let replacement = if let Expr::Literal(slot) = &**index {
                if let Some((name, ty)) = known_transient_slot_name(*slot) {
                    let var_name = name.to_string();
                    state.transient_type_map.entry(var_name.clone()).or_insert(ty);
                    state.transient_root_slots.insert(var_name.clone(), Expr::Literal(*slot));
                    Expr::identifier(var_name)
                } else {
                    let suffix = base26_encode(state.transient_map.len() + 1);
                    let var_name = format!("tstore_{suffix}");
                    state.transient_root_slots.insert(var_name.clone(), Expr::Literal(*slot));
                    Expr::identifier(var_name)
                }
            } else if let Some(key) = mapping_key(index) {
                let suffix = base26_encode(state.transient_map.len() + 1);
                let var_name = format!("transient_map_{suffix}");
                state.transient_root_slots.insert(var_name.clone(), (**index).clone());
                Expr::Index { base: Box::new(Expr::identifier(var_name)), index: Box::new(key) }
            } else {
                let suffix = base26_encode(state.transient_map.len() + 1);
                let var_name = format!("tstore_{suffix}");
                state.transient_root_slots.insert(var_name.clone(), (**index).clone());
                Expr::identifier(var_name)
            };
            state.transient_map.insert(storage_loc, replacement.clone());
            replacement
        });
        *expr = replacement;
    });

    let (target, value) = match statement {
        Statement::Assign { target, value } | Statement::DeclareAssign { target, value, .. } => {
            (target, value)
        }
        _ => return Ok(()),
    };
    let root = match target {
        Expr::Identifier(name) => name.clone(),
        Expr::Index { base, .. } => match &**base {
            Expr::Identifier(name) => name.clone(),
            _ => return Ok(()),
        },
        _ => return Ok(()),
    };
    let is_known_transient = state.transient_root_slots.contains_key(&root) &&
        !root.starts_with("tstore_") &&
        !root.starts_with("transient_map_");
    if !root.starts_with("tstore_") && !root.starts_with("transient_map_") && !is_known_transient {
        return Ok(());
    }

    // Only record the assignment for future substitution if it is at the top level.
    if state.conditional_depth == 0 {
        state.variable_map.insert(target.clone(), value.clone());
    }
    if is_known_transient {
        return Ok(());
    }
    if root.starts_with("transient_map_") {
        let key_type = match target {
            Expr::Index { index, .. } => expression_type(index, state),
            _ => SolidityType::FixedBytes(32),
        };
        state.transient_type_map.insert(
            root,
            SolidityType::Mapping {
                key: Box::new(key_type),
                value: Box::new(expression_type(value, state)),
            },
        );
    } else {
        state.transient_type_map.insert(root, expression_type(value, state));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use alloy::primitives::U256;

    use super::*;
    use crate::core::ir::RenderTarget;

    #[test]
    fn names_transient_slot() {
        let mut statement = Statement::Assign {
            target: Expr::index("transient", Expr::Literal(U256::ZERO)),
            value: Expr::identifier("arg0"),
        };
        let mut state = PostprocessorState::default();
        transient_postprocessor(&mut statement, &mut state).unwrap();
        assert_eq!(statement.render(RenderTarget::Solidity), "tstore_a = arg0;");
        assert_eq!(state.transient_type_map.get("tstore_a"), Some(&SolidityType::FixedBytes(32)));
        assert_eq!(state.transient_root_slots.get("tstore_a"), Some(&Expr::Literal(U256::ZERO)));
    }

    #[test]
    fn recognizes_known_transient_slots_and_records_root_slots() {
        let unlocked_slot = keccak_minus_one("Unlocked");
        let locked_by_slot = keccak_minus_one("LockedBy");
        let locker_slot = keccak_minus_one("Locker");
        let oz_reentrancy_slot = U256::from_str_radix(
            "9b779b17422d0df92223018b32b4d1fa46e071723d6817e2486d003becc55f00",
            16,
        )
        .unwrap();

        assert_eq!(known_transient_slot_name(unlocked_slot), Some(("UNLOCKED", SolidityType::Bool)));
        assert_eq!(
            known_transient_slot_name(keccak_minus_one("NonzeroDeltaCount")),
            Some(("NONZERO_DELTA_COUNT", SolidityType::Uint(256)))
        );
        assert_eq!(
            known_transient_slot_name(locked_by_slot),
            Some(("LOCKED_BY", SolidityType::Address))
        );
        assert_eq!(known_transient_slot_name(locker_slot), Some(("LOCKER", SolidityType::Address)));
        assert_eq!(
            known_transient_slot_name(keccak_minus_one("MaxAmountIn")),
            Some(("MAX_AMOUNT_IN", SolidityType::Uint(256)))
        );
        assert_eq!(
            known_transient_slot_name(oz_reentrancy_slot),
            Some(("REENTRANCY_GUARD", SolidityType::Uint(256)))
        );

        let mut state = PostprocessorState::default();

        let mut unlock_stmt = Statement::Assign {
            target: Expr::index("transient", Expr::Literal(unlocked_slot)),
            value: Expr::Literal(U256::from(1)),
        };
        transient_postprocessor(&mut unlock_stmt, &mut state).unwrap();
        assert_eq!(unlock_stmt.render(RenderTarget::Solidity), "UNLOCKED = 0x01;");
        assert_eq!(state.transient_type_map.get("UNLOCKED"), Some(&SolidityType::Bool));
        assert_eq!(
            state.transient_root_slots.get("UNLOCKED"),
            Some(&Expr::Literal(unlocked_slot))
        );

        let mut locked_by_stmt = Statement::Assign {
            target: Expr::index("transient", Expr::Literal(locked_by_slot)),
            value: Expr::identifier("msg.sender"),
        };
        transient_postprocessor(&mut locked_by_stmt, &mut state).unwrap();
        assert_eq!(locked_by_stmt.render(RenderTarget::Solidity), "LOCKED_BY = msg.sender;");
        assert_eq!(state.transient_type_map.get("LOCKED_BY"), Some(&SolidityType::Address));
        assert_eq!(
            state.transient_root_slots.get("LOCKED_BY"),
            Some(&Expr::Literal(locked_by_slot))
        );

        let mut locker_stmt = Statement::Return(Expr::index("transient", Expr::Literal(locker_slot)));
        transient_postprocessor(&mut locker_stmt, &mut state).unwrap();
        assert_eq!(locker_stmt.render(RenderTarget::Solidity), "return LOCKER;");
        assert_eq!(state.transient_type_map.get("LOCKER"), Some(&SolidityType::Address));
        assert_eq!(state.transient_root_slots.get("LOCKER"), Some(&Expr::Literal(locker_slot)));
    }

    #[test]
    fn records_non_literal_transient_root_slot() {
        let slot_expr = Expr::Call {
            callee: "keccak256".to_string(),
            args: vec![Expr::identifier("arg0")],
        };
        let mut statement = Statement::Assign {
            target: Expr::index("transient", slot_expr.clone()),
            value: Expr::Literal(U256::from(1)),
        };
        let mut state = PostprocessorState::default();
        transient_postprocessor(&mut statement, &mut state).unwrap();
        assert_eq!(statement.render(RenderTarget::Solidity), "transient_map_a[arg0] = 0x01;");
        assert_eq!(state.transient_root_slots.get("transient_map_a"), Some(&slot_expr));
    }
}
