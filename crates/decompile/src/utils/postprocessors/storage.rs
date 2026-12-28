use alloy::primitives::{uint, U256};
use heimdall_common::utils::strings::base26_encode;

use crate::{
    core::{
        ir::{BinaryOp, Expr, Statement, StoragePath},
        postprocess::PostprocessorState,
        types::SolidityType,
    },
    Error,
};

fn known_storage_slot(slot: U256) -> Option<(&'static str, Option<SolidityType>)> {
    const ERC20_STORAGE: U256 =
        uint!(0x52c63247e1f47db19d5ce0460030c497f067ca4cebf71ba98eeadabe20bace00_U256);
    const NONCES_STORAGE: U256 =
        uint!(0x5ab42ced628888259c08ac98db1eb0cf702fc1501344311d8b100cd1bfe4bb00_U256);
    const INITIALIZABLE_STORAGE: U256 =
        uint!(0xf0c57e16840df040f15088dc2f81fe391c3923bec73e23a9662efc9c229c6a00_U256);
    const OWNABLE_STORAGE: U256 =
        uint!(0x9016d09d72d40fdae2fd8ceac6b6234c7706214fd39c1cd1e609a0528c199300_U256);
    const PAUSABLE_STORAGE: U256 =
        uint!(0xcd5ed15c6e187e77e9aee88184c21f4f2182ab5827cb3b7e07fbedcd63f03300_U256);
    const ACCESS_CONTROL_STORAGE: U256 =
        uint!(0x02dd7bc7dec4dceedda775e58dd541e08a116c6c53815c0bd028192f7b626800_U256);
    const EIP1967_IMPLEMENTATION: U256 =
        uint!(0x360894a13ba1a3210667c828492db98dca3e2076cc3735a920a3ca505d382bbc_U256);
    const EIP1967_ADMIN: U256 =
        uint!(0xb53127684a568b3173ae13b9f8a6016e243e63b6e8ee1178d6a717850b5d6103_U256);
    const EIP1967_BEACON: U256 =
        uint!(0xa3f0ad74e5423aebfd80d3ef4346578335a9a72aeaee59ff6cb3582b35133d50_U256);

    match slot {
        ERC20_STORAGE => Some(("ERC20_STORAGE", None)),
        NONCES_STORAGE => Some(("NONCES_STORAGE", None)),
        INITIALIZABLE_STORAGE => Some(("INITIALIZABLE_STORAGE", None)),
        OWNABLE_STORAGE => Some(("OWNABLE_STORAGE", Some(SolidityType::Address))),
        PAUSABLE_STORAGE => Some(("PAUSABLE_STORAGE", Some(SolidityType::Bool))),
        ACCESS_CONTROL_STORAGE => Some(("ACCESS_CONTROL_STORAGE", None)),
        EIP1967_IMPLEMENTATION => Some(("EIP1967_IMPLEMENTATION", Some(SolidityType::Address))),
        EIP1967_ADMIN => Some(("EIP1967_ADMIN", Some(SolidityType::Address))),
        EIP1967_BEACON => Some(("EIP1967_BEACON", Some(SolidityType::Address))),
        _ => None,
    }
}

fn expression_type(expr: &Expr, state: &PostprocessorState) -> SolidityType {
    match expr {
        Expr::Cast { ty, .. } => ty.clone(),
        Expr::Identifier(name) => {
            if matches!(name.as_str(), "msg.sender" | "tx.origin" | "address(this)") {
                SolidityType::Address
            } else {
                state.memory_type_map.get(name).cloned().unwrap_or(SolidityType::FixedBytes(32))
            }
        }
        Expr::Binary { op, .. }
            if !matches!(op, BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor) =>
        {
            SolidityType::Uint(256)
        }
        Expr::Bool(_) => SolidityType::Bool,
        Expr::Literal(_) => SolidityType::Uint(256),
        Expr::Keccak { .. } => SolidityType::FixedBytes(32),
        _ => SolidityType::FixedBytes(32),
    }
}

fn is_collection(path: &StoragePath) -> bool {
    match path {
        StoragePath::Slot { .. } => false,
        StoragePath::Mapping { .. } | StoragePath::DynamicArray { .. } => true,
        StoragePath::Field { parent, .. } | StoragePath::PackedField { parent, .. } => {
            is_collection(parent)
        }
    }
}

pub(crate) fn packed_key(path: &StoragePath) -> Expr {
    match path {
        StoragePath::PackedField { parent, bit_offset, bit_width } if !is_collection(parent) => {
            Expr::Call {
                callee: "packed_slot".to_string(),
                args: vec![
                    parent.root().clone(),
                    Expr::Literal(U256::from(*bit_offset as u64)),
                    Expr::Literal(U256::from(*bit_width as u64)),
                ],
            }
        }
        _ => path.root().clone(),
    }
}

fn replacement_root(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Identifier(name) => Some(name.clone()),
        Expr::Index { base, .. } | Expr::Member { base, .. } => replacement_root(base),
        _ => None,
    }
}

fn render_path(path: &StoragePath, root: &str) -> Expr {
    match path {
        StoragePath::Slot { .. } => Expr::identifier(root),
        StoragePath::Mapping { parent, key } => {
            Expr::Index { base: Box::new(render_path(parent, root)), index: key.clone() }
        }
        StoragePath::DynamicArray { parent, index } => {
            Expr::Index { base: Box::new(render_path(parent, root)), index: index.clone() }
        }
        StoragePath::Field { parent, offset } => Expr::Member {
            base: Box::new(render_path(parent, root)),
            member: format!("field_{offset}"),
        },
        StoragePath::PackedField { .. } => unreachable!("packed paths are rendered separately"),
    }
}

fn render_packed_path(path: &StoragePath, root: &str) -> Expr {
    let path = super::packed_storage::element_path(path);
    if let StoragePath::DynamicArray { parent, index } = path {
        if let Some((index, _)) = super::packed_storage::array_stride(index) {
            return Expr::Index {
                base: Box::new(render_path(parent, root)),
                index: Box::new(index.clone()),
            };
        }
    }
    render_path(path, root)
}

fn storage_type(
    path: &StoragePath,
    leaf: SolidityType,
    state: &PostprocessorState,
    collapse_dynamic: bool,
) -> SolidityType {
    match path {
        StoragePath::Slot { .. } => leaf,
        StoragePath::Mapping { parent, key } => storage_type(
            parent,
            SolidityType::Mapping {
                key: Box::new(expression_type(key, state)),
                value: Box::new(leaf),
            },
            state,
            collapse_dynamic,
        ),
        StoragePath::DynamicArray { parent, .. } => storage_type(
            parent,
            if collapse_dynamic {
                leaf
            } else {
                SolidityType::Array { element: Box::new(leaf), length: None }
            },
            state,
            collapse_dynamic,
        ),
        // Struct synthesis will replace this placeholder in a subsequent layout pass.
        StoragePath::Field { parent, .. } => {
            storage_type(parent, SolidityType::FixedBytes(32), state, collapse_dynamic)
        }
        StoragePath::PackedField { parent, .. } => {
            storage_type(parent, leaf, state, collapse_dynamic)
        }
    }
}

/// Names semantic storage paths consistently and infers mapping/array declarations.
pub(crate) fn storage_postprocessor(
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

    let written_path = match statement {
        Statement::Assign { target: Expr::StorageAccess(path), .. } => Some((**path).clone()),
        _ => None,
    };

    let mut observed_paths = Vec::new();
    statement.visit_exprs_mut(&mut |expr| {
        let original = expr.clone();
        let Expr::StorageAccess(path) = expr else { return };
        let packed = match &**path {
            StoragePath::PackedField { parent, bit_offset, bit_width } => {
                Some((&**parent, *bit_offset, *bit_width))
            }
            _ => None,
        };
        let parent = packed.map_or(&**path, |(parent, ..)| parent);
        let layout = state.packed_layouts.get(path.root());
        let field = packed.and_then(|(parent, offset, width)| layout?.field(parent, offset, width));
        let key = if field.is_some() { packed_key(path) } else { path.root().clone() };
        let known = match path.root() {
            Expr::Literal(slot) => known_storage_slot(*slot),
            _ => None,
        };
        let root = state.storage_roots.get(&key).cloned().unwrap_or_else(|| {
            let root = if let (Some(field), Some(layout), Expr::Literal(slot)) =
                (field, layout, path.root())
            {
                if layout.collection {
                    format!("storage_map_{slot}")
                } else {
                    format!("store_{slot}_{}", field.offset / 8)
                }
            } else if let Some((name, _)) = &known {
                (*name).to_string()
            } else {
                let suffix = base26_encode(state.storage_roots.len() + 1);
                if is_collection(path) {
                    format!("storage_map_{suffix}")
                } else {
                    format!("store_{suffix}")
                }
            };
            state.storage_roots.insert(key, root.clone());
            root
        });
        if let Some((_, Some(known_ty))) = known {
            if !is_collection(path) &&
                matches!(
                    state.storage_type_map.get(&root),
                    None | Some(SolidityType::FixedBytes(32))
                )
            {
                state.storage_type_map.insert(root.clone(), known_ty);
            }
        }
        state.storage_root_slots.entry(root.clone()).or_insert_with(|| path.root().clone());
        let mut replacement = if field.is_some() {
            render_packed_path(parent, &root)
        } else {
            render_path(parent, &root)
        };
        if let (Some(field), Some(layout)) = (field, layout) {
            if layout.collection {
                let name = super::packed_storage::PackedLayout::struct_name(path.root());
                state.storage_structs.insert(root.clone(), (name.clone(), layout.fields.clone()));
                let ty = storage_type(
                    super::packed_storage::element_path(parent),
                    SolidityType::Custom(name),
                    state,
                    false,
                );
                state.storage_type_map.insert(root, ty);
                replacement = Expr::Member { base: Box::new(replacement), member: field.member() };
            } else {
                state.storage_bit_offsets.insert(root.clone(), field.offset);
                state.storage_type_map.insert(root, field.ty());
            }
        } else {
            observed_paths.push((root, parent.clone()));
            if let Some((_, offset, width)) = packed {
                if !state.storage_type_hints.contains_key(path.root()) {
                    if offset != 0 {
                        replacement = Expr::binary(
                            BinaryOp::Shr,
                            replacement,
                            Expr::Literal(U256::from(offset)),
                        );
                    }
                    replacement =
                        Expr::Cast { ty: SolidityType::Uint(width), value: Box::new(replacement) };
                }
            }
        }
        state.storage_map.insert(original, replacement.clone());
        *expr = replacement;
    });

    for (root, path) in observed_paths {
        let hint = state.storage_type_hints.get(path.root()).cloned();
        let inferred = storage_type(
            &path,
            hint.clone().unwrap_or(SolidityType::FixedBytes(32)),
            state,
            hint.is_some(),
        );
        let existing = state.storage_type_map.get(&root);
        if hint.is_some() ||
            existing.is_none() ||
            existing.is_some_and(|ty| ty == &SolidityType::FixedBytes(32))
        {
            state.storage_type_map.insert(root, inferred);
        }
    }

    let (target, value) = match statement {
        Statement::Assign { target, value } | Statement::DeclareAssign { target, value, .. } => {
            (target, value)
        }
        _ => return Ok(()),
    };
    let Some(root) = replacement_root(target) else { return Ok(()) };
    if !root.starts_with("store_") &&
        !root.starts_with("storage_map_") &&
        !state.storage_root_slots.contains_key(&root)
    {
        return Ok(());
    }

    // Only record the assignment for future substitution if it is at the top level.
    if state.conditional_depth == 0 {
        state.variable_map.insert(target.clone(), value.clone());
    }
    if let Some(path) = written_path {
        if matches!(path, StoragePath::PackedField { .. }) {
            return Ok(());
        }
        let hint = state.storage_type_hints.get(path.root()).cloned();
        let ty = storage_type(
            &path,
            hint.clone().unwrap_or_else(|| expression_type(value, state)),
            state,
            hint.is_some(),
        );
        let existing = state.storage_type_map.get(&root);
        if hint.is_some() ||
            ty != SolidityType::FixedBytes(32) ||
            existing.is_none() ||
            existing.is_some_and(|cur| cur == &SolidityType::FixedBytes(32))
        {
            state.storage_type_map.insert(root, ty);
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::ir::RenderTarget;

    #[test]
    fn names_storage_slot_and_infers_value_type() {
        let mut statement = Statement::Assign {
            target: Expr::StorageAccess(Box::new(StoragePath::Slot {
                slot: Box::new(Expr::Literal(U256::ZERO)),
            })),
            value: Expr::identifier("arg0"),
        };
        let mut state = PostprocessorState::default();
        state.memory_type_map.insert("arg0".to_string(), SolidityType::Address);
        storage_postprocessor(&mut statement, &mut state).unwrap();
        assert_eq!(statement.render(RenderTarget::Solidity), "store_a = arg0;");
        assert_eq!(state.storage_type_map.get("store_a"), Some(&SolidityType::Address));
    }

    #[test]
    fn infers_nested_mapping_type() {
        let path = StoragePath::Mapping {
            parent: Box::new(StoragePath::Mapping {
                parent: Box::new(StoragePath::Slot {
                    slot: Box::new(Expr::Literal(U256::from(5))),
                }),
                key: Box::new(Expr::identifier("arg0")),
            }),
            key: Box::new(Expr::identifier("arg1")),
        };
        let mut statement = Statement::Assign {
            target: Expr::StorageAccess(Box::new(path)),
            value: Expr::Literal(U256::from(1)),
        };
        let mut state = PostprocessorState::default();
        state.memory_type_map.insert("arg0".to_string(), SolidityType::Address);
        state.memory_type_map.insert("arg1".to_string(), SolidityType::Address);
        storage_postprocessor(&mut statement, &mut state).unwrap();
        assert_eq!(
            state.storage_type_map.get("storage_map_a").map(ToString::to_string),
            Some("mapping(address => mapping(address => uint256))".to_string())
        );
    }

    #[test]
    fn unifies_direct_and_dynamic_views_of_string_root() {
        let root = Expr::Literal(U256::from(2));
        let mut direct = Statement::Return(Expr::StorageAccess(Box::new(StoragePath::Slot {
            slot: Box::new(root.clone()),
        })));
        let mut dynamic =
            Statement::Return(Expr::StorageAccess(Box::new(StoragePath::DynamicArray {
                parent: Box::new(StoragePath::Slot { slot: Box::new(root.clone()) }),
                index: Box::new(Expr::identifier("arg0")),
            })));
        let mut state = PostprocessorState::default();
        state.storage_type_hints.insert(root, SolidityType::String);
        storage_postprocessor(&mut direct, &mut state).unwrap();
        storage_postprocessor(&mut dynamic, &mut state).unwrap();
        assert_eq!(state.storage_roots.len(), 1);
        assert_eq!(direct.render(RenderTarget::Solidity), "return store_a;");
        assert_eq!(dynamic.render(RenderTarget::Solidity), "return store_a[arg0];");
        assert_eq!(state.storage_type_map.get("store_a"), Some(&SolidityType::String));
    }

    #[test]
    fn reuses_mapping_name_across_keys() {
        let path = |key| StoragePath::Mapping {
            parent: Box::new(StoragePath::Slot { slot: Box::new(Expr::Literal(U256::from(5))) }),
            key: Box::new(Expr::identifier(key)),
        };
        let mut first = Statement::Return(Expr::StorageAccess(Box::new(path("arg0"))));
        let mut second = Statement::Return(Expr::StorageAccess(Box::new(path("arg1"))));
        let mut state = PostprocessorState::default();
        storage_postprocessor(&mut first, &mut state).unwrap();
        storage_postprocessor(&mut second, &mut state).unwrap();
        assert_eq!(first.render(RenderTarget::Solidity), "return storage_map_a[arg0];");
        assert_eq!(second.render(RenderTarget::Solidity), "return storage_map_a[arg1];");
    }

    #[test]
    fn recognizes_erc7201_and_eip1967_known_storage_slots() {
        let erc20_slot =
            uint!(0x52c63247e1f47db19d5ce0460030c497f067ca4cebf71ba98eeadabe20bace00_U256);
        let initializable_slot =
            uint!(0xf0c57e16840df040f15088dc2f81fe391c3923bec73e23a9662efc9c229c6a00_U256);
        let impl_slot =
            uint!(0x360894a13ba1a3210667c828492db98dca3e2076cc3735a920a3ca505d382bbc_U256);

        let mut erc20_stmt =
            Statement::Return(Expr::StorageAccess(Box::new(StoragePath::Mapping {
                parent: Box::new(StoragePath::Slot { slot: Box::new(Expr::Literal(erc20_slot)) }),
                key: Box::new(Expr::identifier("arg0")),
            })));
        let mut init_stmt = Statement::Return(Expr::StorageAccess(Box::new(StoragePath::Slot {
            slot: Box::new(Expr::Literal(initializable_slot)),
        })));
        let mut impl_stmt = Statement::Return(Expr::StorageAccess(Box::new(StoragePath::Slot {
            slot: Box::new(Expr::Literal(impl_slot)),
        })));

        let mut state = PostprocessorState::default();
        state.memory_type_map.insert("arg0".to_string(), SolidityType::Address);
        storage_postprocessor(&mut erc20_stmt, &mut state).unwrap();
        storage_postprocessor(&mut init_stmt, &mut state).unwrap();
        storage_postprocessor(&mut impl_stmt, &mut state).unwrap();

        assert_eq!(erc20_stmt.render(RenderTarget::Solidity), "return ERC20_STORAGE[arg0];");
        assert_eq!(
            state.storage_type_map.get("ERC20_STORAGE").map(ToString::to_string),
            Some("mapping(address => bytes32)".to_string())
        );
        assert_eq!(init_stmt.render(RenderTarget::Solidity), "return INITIALIZABLE_STORAGE;");
        assert_eq!(
            state.storage_type_map.get("INITIALIZABLE_STORAGE"),
            Some(&SolidityType::FixedBytes(32))
        );
        assert_eq!(impl_stmt.render(RenderTarget::Solidity), "return EIP1967_IMPLEMENTATION;");
        assert_eq!(
            state.storage_type_map.get("EIP1967_IMPLEMENTATION"),
            Some(&SolidityType::Address)
        );
    }
}
