use alloy::primitives::U256;

use crate::{
    core::{
        ir::{BinaryOp, Expr, Statement, StoragePath},
        postprocess::PostprocessorState,
    },
    Error,
};

fn literal_usize(expr: &Expr) -> Option<usize> {
    match expr {
        Expr::Literal(value) => (*value).try_into().ok(),
        _ => None,
    }
}

fn capture_keccak(expr: &mut Expr, state: &PostprocessorState) {
    let Expr::Keccak { offset, size, preimage } = expr else { return };
    let (Some(offset), Some(size)) = (literal_usize(offset), literal_usize(size)) else { return };
    if size == 0 || size > 512 || !size.is_multiple_of(32) {
        return;
    }

    let words = (0..size / 32)
        .map(|word| state.symbolic_memory.get(&U256::from(offset + word * 32)).cloned())
        .collect::<Option<Vec<_>>>();
    if let Some(words) = words {
        *preimage = Some(words);
    }
}

fn resolve_keccak(expr: &mut Expr, state: &PostprocessorState) {
    let original = expr.clone();
    let Expr::Keccak { preimage: preimage @ None, .. } = expr else { return };
    if let Some(known) = state.keccak_preimages.get(&original).and_then(|values| values.last()) {
        *preimage = Some(known.clone());
    } else {
        capture_keccak(expr, state);
    }
}

fn path_from_keccak(expr: &Expr) -> Option<StoragePath> {
    let Expr::Keccak { preimage: Some(words), .. } = expr else { return None };
    match words.as_slice() {
        [Expr::Call { callee, .. }] if callee == "abi.encodePacked" => None,
        [root] => Some(StoragePath::DynamicArray {
            parent: Box::new(path_from_slot(root.clone())),
            index: Box::new(Expr::Literal(U256::ZERO)),
        }),
        [key, root] => Some(StoragePath::Mapping {
            parent: Box::new(path_from_slot(root.clone())),
            key: Box::new(key.clone()),
        }),
        _ => None,
    }
}

fn array_path(root: &Expr, offset: &Expr) -> StoragePath {
    if let Expr::Binary { op: BinaryOp::Add, lhs, rhs } = offset {
        for (index, field) in [(&**lhs, &**rhs), (&**rhs, &**lhs)] {
            if let (Some((_, stride)), Expr::Literal(field)) =
                (super::packed_storage::array_stride(index), field)
            {
                if *field < U256::from(stride) {
                    return StoragePath::Field {
                        parent: Box::new(array_path(root, index)),
                        offset: *field,
                    };
                }
            }
        }
    }
    StoragePath::DynamicArray {
        parent: Box::new(path_from_slot(root.clone())),
        index: Box::new(offset.clone()),
    }
}

fn path_from_slot(slot: Expr) -> StoragePath {
    if let Some(path) = path_from_keccak(&slot) {
        return path;
    }

    if let Expr::Binary { op: BinaryOp::Add, lhs, rhs } = &slot {
        for (hash, offset) in [(&**lhs, &**rhs), (&**rhs, &**lhs)] {
            let Expr::Keccak { preimage: Some(words), .. } = hash else { continue };
            match words.as_slice() {
                [Expr::Call { callee, .. }] if callee == "abi.encodePacked" => {}
                [root] => return array_path(root, offset),
                [key, root] => {
                    let parent = StoragePath::Mapping {
                        parent: Box::new(path_from_slot(root.clone())),
                        key: Box::new(key.clone()),
                    };
                    if let Expr::Literal(field_offset) = offset {
                        return StoragePath::Field {
                            parent: Box::new(parent),
                            offset: *field_offset,
                        };
                    }
                }
                _ => {}
            }
        }
    }

    if let Expr::Binary { op: BinaryOp::Add, lhs, rhs } = &slot {
        for (base, offset) in [(&**lhs, &**rhs), (&**rhs, &**lhs)] {
            if let (Expr::Binary { op: BinaryOp::Add, .. }, Expr::Literal(offset)) = (base, offset)
            {
                let base_path = path_from_slot(base.clone());
                if let StoragePath::DynamicArray { index, .. } = &base_path {
                    if super::packed_storage::array_stride(index)
                        .is_some_and(|(_, stride)| *offset < U256::from(stride))
                    {
                        return StoragePath::Field { parent: Box::new(base_path), offset: *offset };
                    }
                }
            }
        }
    }

    StoragePath::Slot { slot: Box::new(slot) }
}

/// Resolves SHA3 memory preimages and classifies storage expressions into semantic paths.
pub(crate) fn storage_inference_postprocessor(
    statement: &mut Statement,
    state: &mut PostprocessorState,
) -> Result<(), Error> {
    if let Statement::KeccakSnapshot(hash) = statement {
        let original = hash.clone();
        capture_keccak(hash, state);
        if let Expr::Keccak { preimage: Some(preimage), .. } = hash {
            state.keccak_preimages.entry(original).or_default().push(preimage.clone());
        }
        *statement = Statement::Noop;
        return Ok(());
    }

    if matches!(statement, Statement::Else) {
        if let Some(parent) = state.symbolic_memory_scopes.pop() {
            state.symbolic_memory = parent;
        }
        if let Some(parent) = state.keccak_preimage_scopes.pop() {
            state.keccak_preimages = parent;
        }
        state.symbolic_memory_scopes.push(state.symbolic_memory.clone());
        state.keccak_preimage_scopes.push(state.keccak_preimages.clone());
        return Ok(());
    }

    if matches!(statement, Statement::CloseBlock) {
        if let Some(parent) = state.symbolic_memory_scopes.pop() {
            state.symbolic_memory = parent;
        }
        if let Some(parent) = state.keccak_preimage_scopes.pop() {
            state.keccak_preimages = parent;
        }
        return Ok(());
    }

    statement.visit_exprs_mut(&mut |expr| {
        resolve_keccak(expr, state);
        if let Expr::StorageAccess(path) = expr {
            if let StoragePath::Slot { slot } = &**path {
                **path = path_from_slot(*slot.clone());
            }
        }
        if let Some(packed) = super::packed_storage::packed_read(expr) {
            *expr = packed;
        }
    });

    if matches!(statement, Statement::If { .. } | Statement::IfElse { .. }) {
        state.symbolic_memory_scopes.push(state.symbolic_memory.clone());
        state.keccak_preimage_scopes.push(state.keccak_preimages.clone());
    }

    if let Statement::Assign { target: Expr::Index { base, index }, value } = statement {
        if matches!(&**base, Expr::Raw(name) | Expr::Identifier(name) if name == "memory") {
            if let Expr::Literal(offset) = &**index {
                state.symbolic_memory.insert(*offset, value.clone());
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{
        ir::{BinaryOp, RenderTarget},
        types::SolidityType,
    };

    fn memory_write(offset: u64, value: Expr) -> Statement {
        Statement::Assign {
            target: Expr::index("memory", Expr::Literal(U256::from(offset))),
            value,
        }
    }

    fn two_word_hash() -> Expr {
        Expr::Keccak {
            offset: Box::new(Expr::Literal(U256::ZERO)),
            size: Box::new(Expr::Literal(U256::from(64))),
            preimage: None,
        }
    }

    #[test]
    fn snapshots_reused_memory_for_nested_mapping() {
        let mut state = PostprocessorState::default();
        for mut statement in [
            memory_write(0, Expr::identifier("owner")),
            memory_write(32, Expr::Literal(U256::from(5))),
            Statement::KeccakSnapshot(two_word_hash()),
            memory_write(0, Expr::identifier("spender")),
            memory_write(32, two_word_hash()),
            Statement::KeccakSnapshot(two_word_hash()),
        ] {
            storage_inference_postprocessor(&mut statement, &mut state).unwrap();
        }

        let mut access = Statement::Return(Expr::StorageAccess(Box::new(StoragePath::Slot {
            slot: Box::new(two_word_hash()),
        })));
        storage_inference_postprocessor(&mut access, &mut state).unwrap();
        assert_eq!(
            access.render(RenderTarget::Solidity),
            "return storage[keccak256(spender, keccak256(owner, 0x05))];"
        );
    }

    #[test]
    fn resolves_mapping_preimage() {
        let mut state = PostprocessorState::default();
        storage_inference_postprocessor(
            &mut memory_write(0, Expr::identifier("msg.sender")),
            &mut state,
        )
        .unwrap();
        storage_inference_postprocessor(
            &mut memory_write(32, Expr::Literal(U256::from(5))),
            &mut state,
        )
        .unwrap();

        let mut load = Statement::Return(Expr::StorageAccess(Box::new(StoragePath::Slot {
            slot: Box::new(Expr::Keccak {
                offset: Box::new(Expr::Literal(U256::ZERO)),
                size: Box::new(Expr::Literal(U256::from(64))),
                preimage: None,
            }),
        })));
        storage_inference_postprocessor(&mut load, &mut state).unwrap();
        assert_eq!(
            load.render(RenderTarget::Solidity),
            "return storage[keccak256(msg.sender, 0x05)];"
        );
        assert!(matches!(
            load,
            Statement::Return(Expr::StorageAccess(path))
                if matches!(*path, StoragePath::Mapping { .. })
        ));
    }

    #[test]
    fn does_not_leak_memory_writes_out_of_branch() {
        let mut state = PostprocessorState::default();
        let mut branch = Statement::If { condition: Expr::Bool(true) };
        storage_inference_postprocessor(&mut branch, &mut state).unwrap();
        storage_inference_postprocessor(
            &mut memory_write(0, Expr::identifier("branch_value")),
            &mut state,
        )
        .unwrap();
        storage_inference_postprocessor(&mut Statement::CloseBlock, &mut state).unwrap();
        assert!(!state.symbolic_memory.contains_key(&U256::ZERO));
    }

    #[test]
    fn recognizes_packed_field() {
        let mut statement = Statement::Return(Expr::Cast {
            ty: SolidityType::Address,
            value: Box::new(Expr::Binary {
                op: BinaryOp::Shr,
                lhs: Box::new(Expr::StorageAccess(Box::new(StoragePath::Slot {
                    slot: Box::new(Expr::Literal(U256::from(3))),
                }))),
                rhs: Box::new(Expr::Literal(U256::from(32))),
            }),
        });
        storage_inference_postprocessor(&mut statement, &mut PostprocessorState::default())
            .unwrap();
        let Statement::Return(Expr::Cast { ty: SolidityType::Address, value }) = statement else {
            panic!("expected address-typed field evidence");
        };
        assert!(matches!(
            *value,
            Expr::StorageAccess(path) if matches!(*path, StoragePath::PackedField {
                bit_offset: 32, bit_width: 160, ..
            })
        ));
    }

    #[test]
    fn recognizes_dynamic_array_index() {
        let hash = Expr::Keccak {
            offset: Box::new(Expr::Literal(U256::ZERO)),
            size: Box::new(Expr::Literal(U256::from(32))),
            preimage: Some(vec![Expr::Literal(U256::from(7))]),
        };
        let path = path_from_slot(Expr::binary(BinaryOp::Add, hash, Expr::identifier("arg0")));
        assert!(matches!(path, StoragePath::DynamicArray { .. }));
    }

    #[test]
    fn recognizes_a_field_of_an_array_with_explicit_stride() {
        let root = Expr::Literal(U256::from(7));
        let hash = Expr::Keccak {
            offset: Box::new(Expr::Literal(U256::ZERO)),
            size: Box::new(Expr::Literal(U256::from(32))),
            preimage: Some(vec![root]),
        };
        let index =
            Expr::binary(BinaryOp::Mul, Expr::identifier("arg0"), Expr::Literal(U256::from(2)));
        let element = Expr::binary(BinaryOp::Add, hash, index.clone());
        let path =
            path_from_slot(Expr::binary(BinaryOp::Add, element, Expr::Literal(U256::from(1))));
        assert!(matches!(path, StoragePath::Field { parent, offset }
            if offset == U256::from(1) && matches!(&*parent, StoragePath::DynamicArray { index: recovered, .. } if **recovered == index)));
    }
}
