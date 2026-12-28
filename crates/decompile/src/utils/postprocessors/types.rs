use alloy::primitives::U256;

use crate::{
    core::{
        ir::{BinaryOp, Expr, Statement, UnaryOp},
        postprocess::PostprocessorState,
        types::SolidityType,
    },
    interfaces::AnalyzedFunction,
    Error,
};

fn split_tuple_components(inner: &str) -> Vec<&str> {
    let mut components = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (idx, byte) in inner.as_bytes().iter().enumerate() {
        match byte {
            b'(' | b'[' => depth += 1,
            b')' | b']' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                components.push(inner[start..idx].trim());
                start = idx + 1;
            }
            _ => {}
        }
    }
    let tail = inner[start..].trim();
    if !tail.is_empty() {
        components.push(tail);
    }
    components
}

fn tuple_component_type(ty: &SolidityType, index: usize) -> SolidityType {
    let SolidityType::Custom(spec) = ty.without_location() else {
        return SolidityType::Unknown;
    };
    let Some(inner) = spec.strip_prefix('(').and_then(|s| s.strip_suffix(')')) else {
        return SolidityType::Unknown;
    };
    split_tuple_components(inner)
        .get(index)
        .map(|component| SolidityType::parse(component))
        .unwrap_or(SolidityType::Unknown)
}

fn infer_type(expr: &Expr, state: &PostprocessorState) -> SolidityType {
    match expr {
        Expr::Identifier(name) => match name.as_str() {
            "msg.sender" | "tx.origin" | "address(this)" => SolidityType::Address,
            "msg.value" | "block.timestamp" | "block.number" | "block.chainid" => {
                SolidityType::Uint(256)
            }
            _ => state
                .memory_type_map
                .get(name)
                .or_else(|| state.storage_type_map.get(name))
                .cloned()
                .unwrap_or(SolidityType::Unknown),
        },
        Expr::Literal(_) => SolidityType::Uint(256),
        Expr::Bool(_) => SolidityType::Bool,
        Expr::StringLiteral(_) => SolidityType::String,
        Expr::Cast { ty, .. } => ty.clone(),
        Expr::Unary { op: UnaryOp::LogicalNot, .. } => SolidityType::Bool,
        Expr::Unary { .. } => SolidityType::Uint(256),
        Expr::Binary { op, .. } => match op {
            BinaryOp::LogicalAnd |
            BinaryOp::Lt |
            BinaryOp::Le |
            BinaryOp::Gt |
            BinaryOp::Ge |
            BinaryOp::Eq |
            BinaryOp::Ne => SolidityType::Bool,
            _ => SolidityType::Uint(256),
        },
        Expr::Call { callee, .. } if callee == "keccak256" => SolidityType::FixedBytes(32),
        Expr::Keccak { .. } => SolidityType::FixedBytes(32),
        Expr::Index { base, .. } => infer_type(base, state).indexed(),
        Expr::Member { base, member } if member == "balance" => {
            let _ = base;
            SolidityType::Uint(256)
        }
        Expr::Member { base, member } => member
            .strip_prefix("component")
            .and_then(|idx| idx.parse::<usize>().ok())
            .map(|idx| tuple_component_type(&infer_type(base, state), idx))
            .unwrap_or(SolidityType::Unknown),
        _ => SolidityType::Unknown,
    }
}

/// Removes casts proven redundant by ABI, builtin, local-variable, or storage type information.
pub(crate) fn type_cleanup_postprocessor(
    statement: &mut Statement,
    state: &mut PostprocessorState,
) -> Result<(), Error> {
    statement.visit_exprs_mut(&mut |expr| match expr {
        Expr::Literal(value) if *value == alloy::primitives::U256::MAX => {
            *expr = Expr::identifier("type(uint256).max");
        }
        Expr::Cast { ty, value } => {
            let target = ty.without_location();
            if target != SolidityType::Unknown &&
                infer_type(value, state).without_location() == target
            {
                *expr = *value.clone();
            }
        }
        _ => {}
    });
    Ok(())
}

fn is_upper_96_bit_mask(expr: &Expr, target: &Expr) -> bool {
    const UPPER_ADDRESS_MASK: U256 = U256::from_be_bytes([
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00,
    ]);
    let Expr::Binary { op: BinaryOp::BitAnd, lhs, rhs } = expr else {
        return false;
    };
    matches!(
        (lhs.as_ref(), rhs.as_ref()),
        (Expr::Literal(mask), t) | (t, Expr::Literal(mask))
            if *mask == UPPER_ADDRESS_MASK && t == target
    )
}

fn unwrap_packed_address_write(target: &Expr, value: Expr, state: &PostprocessorState) -> Expr {
    // The layout pass rewrites proven fields before naming storage. A remaining write to a
    // physical word must keep its original mask, even when the slot has an address type hint.
    let mut root = target;
    while let Expr::Index { base, .. } | Expr::Member { base, .. } = root {
        root = base;
    }
    if matches!(root, Expr::Identifier(name) if state.storage_root_slots.contains_key(name)) {
        return value;
    }
    let is_address = |expr| infer_type(expr, state).without_location() == SolidityType::Address;
    let target_is_address = is_address(target);
    match value {
        Expr::Binary { op: BinaryOp::BitOr, lhs, rhs } => {
            if is_upper_96_bit_mask(&lhs, target) && (target_is_address || is_address(&rhs)) {
                *rhs
            } else if is_upper_96_bit_mask(&rhs, target) && (target_is_address || is_address(&lhs))
            {
                *lhs
            } else {
                Expr::Binary { op: BinaryOp::BitOr, lhs, rhs }
            }
        }
        other => other,
    }
}

/// Canonicalizes a fully transformed function immediately before source lowering.
///
/// Function-wide transforms expose fresh simplification opportunities after the statement-local
/// passes have run. Revisit the nested IR so no-op statements and decidable branches are removed
/// without parsing rendered Solidity.
pub(crate) fn finalize_function(
    function: &mut AnalyzedFunction,
    state: &mut PostprocessorState,
) -> Result<(), Error> {
    fn finalize_block(
        statements: Vec<Statement>,
        state: &mut PostprocessorState,
    ) -> Result<Vec<Statement>, Error> {
        let mut output = Vec::with_capacity(statements.len());
        for mut statement in statements {
            statement = statement.simplify();
            type_cleanup_postprocessor(&mut statement, state)?;
            statement = statement.simplify();

            match statement {
                Statement::Noop => {}
                Statement::Require { condition: Expr::Bool(true), .. } => {}
                Statement::Assign { target, value } => {
                    let value = unwrap_packed_address_write(&target, value, state);
                    output.push(Statement::Assign { target, value });
                }
                Statement::IfElse { condition, then_body, else_body } => {
                    let then_body = finalize_block(then_body, state)?;
                    let else_body = finalize_block(else_body, state)?;
                    // Constant-looking branches can be artifacts of concrete placeholder values
                    // in an incomplete symbolic trace. Preserve both alternatives unless neither
                    // contains behavior; branch pruning is only safe while trace completeness is
                    // still available to the control-flow analyzer.
                    if !then_body.is_empty() || !else_body.is_empty() {
                        output.push(Statement::IfElse { condition, then_body, else_body });
                    }
                }
                statement => output.push(statement),
            }
        }
        Ok(output)
    }

    function.statements = finalize_block(std::mem::take(&mut function.statements), state)?;
    Ok(())
}

fn rewrite_tuple_returns(statements: &mut [Statement], arity: usize) {
    for statement in statements {
        match statement {
            Statement::Return(Expr::Call { callee, args })
                if callee == "abi.encodePacked" && args.len() == arity =>
            {
                *statement = Statement::Return(Expr::Tuple(std::mem::take(args)));
            }
            Statement::IfElse { then_body, else_body, .. } => {
                rewrite_tuple_returns(then_body, arity);
                rewrite_tuple_returns(else_body, arity);
            }
            _ => {}
        }
    }
}

/// Rewrites literal return values using the function's inferred return type.
pub(crate) fn normalize_typed_returns(
    function: &mut AnalyzedFunction,
    _: &mut PostprocessorState,
) -> Result<(), Error> {
    match function.returns.as_ref() {
        Some(SolidityType::Bool) => {
            for statement in &mut function.statements {
                if let Statement::Return(Expr::Literal(value)) = statement {
                    if value.is_zero() || *value == U256::from(1) {
                        *statement = Statement::Return(Expr::Bool(!value.is_zero()));
                    }
                }
            }
        }
        Some(SolidityType::Custom(spec)) if spec.contains(", ") => {
            let arity = spec.split(", ").count();
            rewrite_tuple_returns(&mut function.statements, arity);
        }
        _ => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::ir::RenderTarget;

    #[test]
    fn renders_uint256_max_symbolically() {
        let mut statement = Statement::Return(Expr::Literal(alloy::primitives::U256::MAX));
        type_cleanup_postprocessor(&mut statement, &mut PostprocessorState::default()).unwrap();
        assert_eq!(statement.render(RenderTarget::Solidity), "return type(uint256).max;");
    }

    #[test]
    fn renders_boolean_return() {
        let mut function = AnalyzedFunction::new("00000000", false);
        function.returns = Some(SolidityType::Bool);
        function.statements =
            vec![Statement::Return(Expr::Literal(alloy::primitives::U256::from(1)))];
        normalize_typed_returns(&mut function, &mut PostprocessorState::default()).unwrap();
        assert_eq!(function.statements[0].render(RenderTarget::Solidity), "return true;");
    }

    #[test]
    fn removes_redundant_address_casts() {
        let mut statement = Statement::Return(Expr::Cast {
            ty: SolidityType::Address,
            value: Box::new(Expr::Cast {
                ty: SolidityType::Address,
                value: Box::new(Expr::identifier("arg0")),
            }),
        });
        let mut state = PostprocessorState::default();
        state.memory_type_map.insert("arg0".to_string(), SolidityType::Address);
        type_cleanup_postprocessor(&mut statement, &mut state).unwrap();
        assert_eq!(statement.render(RenderTarget::Solidity), "return arg0;");
    }

    #[test]
    fn removes_redundant_address_conversion() {
        let mut statement = Statement::Return(Expr::Cast {
            ty: SolidityType::Address,
            value: Box::new(Expr::identifier("msg.sender")),
        });
        type_cleanup_postprocessor(&mut statement, &mut PostprocessorState::default()).unwrap();
        assert_eq!(statement.render(RenderTarget::Solidity), "return msg.sender;");
    }

    #[test]
    fn keeps_cast_for_single_index_into_nested_mapping() {
        let mut statement = Statement::Return(Expr::Cast {
            ty: SolidityType::Bool,
            value: Box::new(Expr::Index {
                base: Box::new(Expr::identifier("storage_map")),
                index: Box::new(Expr::identifier("arg0")),
            }),
        });
        let mut state = PostprocessorState::default();
        state.storage_type_map.insert(
            "storage_map".to_string(),
            SolidityType::Mapping {
                key: Box::new(SolidityType::Address),
                value: Box::new(SolidityType::Mapping {
                    key: Box::new(SolidityType::Uint(256)),
                    value: Box::new(SolidityType::Bool),
                }),
            },
        );
        type_cleanup_postprocessor(&mut statement, &mut state).unwrap();
        assert_eq!(statement.render(RenderTarget::Solidity), "return bool(storage_map[arg0]);");
    }

    #[test]
    fn infers_value_after_indexing_every_mapping_layer() {
        let indexed = Expr::Index {
            base: Box::new(Expr::Index {
                base: Box::new(Expr::identifier("storage_map")),
                index: Box::new(Expr::identifier("arg0")),
            }),
            index: Box::new(Expr::identifier("arg1")),
        };
        let mut state = PostprocessorState::default();
        state.storage_type_map.insert(
            "storage_map".to_string(),
            SolidityType::Mapping {
                key: Box::new(SolidityType::Address),
                value: Box::new(SolidityType::Mapping {
                    key: Box::new(SolidityType::Uint(256)),
                    value: Box::new(SolidityType::Bool),
                }),
            },
        );
        assert_eq!(infer_type(&indexed, &state), SolidityType::Bool);
    }

    #[test]
    fn keeps_narrowing_cast() {
        let mut statement = Statement::Return(Expr::Cast {
            ty: SolidityType::Uint(8),
            value: Box::new(Expr::identifier("arg0")),
        });
        let mut state = PostprocessorState::default();
        state.memory_type_map.insert("arg0".to_string(), SolidityType::Uint(256));
        type_cleanup_postprocessor(&mut statement, &mut state).unwrap();
        assert_eq!(statement.render(RenderTarget::Solidity), "return uint8(arg0);");
    }

    #[test]
    fn finalization_removes_tautologies_but_preserves_constant_branches() {
        let mut function = AnalyzedFunction::new("00000000", false);
        function.statements = vec![
            Statement::Require { condition: Expr::Bool(true), reason: None },
            Statement::IfElse {
                condition: Expr::Bool(false),
                then_body: vec![Statement::Return(Expr::Literal(alloy::primitives::U256::ZERO))],
                else_body: vec![Statement::Return(Expr::Cast {
                    ty: SolidityType::Address,
                    value: Box::new(Expr::identifier("arg0")),
                })],
            },
        ];
        let mut state = PostprocessorState::default();
        state.memory_type_map.insert("arg0".to_string(), SolidityType::Address);

        finalize_function(&mut function, &mut state).unwrap();

        assert_eq!(
            function.statements,
            vec![Statement::IfElse {
                condition: Expr::Bool(false),
                then_body: vec![Statement::Return(Expr::Literal(alloy::primitives::U256::ZERO,))],
                else_body: vec![Statement::Return(Expr::identifier("arg0"))],
            }]
        );
    }

    #[test]
    fn rewrites_abi_encode_packed_returns_for_tuple_return_types() {
        let mut function = AnalyzedFunction::new("00000000", false);
        function.returns = Some(SolidityType::Custom("uint112, uint112, uint32".to_string()));
        function.statements = vec![Statement::IfElse {
            condition: Expr::identifier("flag"),
            then_body: vec![Statement::Return(Expr::Call {
                callee: "abi.encodePacked".to_string(),
                args: vec![
                    Expr::identifier("reserve0"),
                    Expr::identifier("reserve1"),
                    Expr::identifier("blockTimestampLast"),
                ],
            })],
            else_body: vec![Statement::Return(Expr::Call {
                callee: "abi.encodePacked".to_string(),
                args: vec![Expr::identifier("only_one")],
            })],
        }];

        normalize_typed_returns(&mut function, &mut PostprocessorState::default()).unwrap();

        assert_eq!(
            function.statements[0].render(RenderTarget::Solidity),
            "if (flag) {\nreturn (reserve0, reserve1, blockTimestampLast);\n} else {\nreturn abi.encodePacked(only_one);\n}"
        );
    }

    #[test]
    fn infers_tuple_component_types_and_strips_redundant_type_guard() {
        let mut function = AnalyzedFunction::new("00000000", false);
        let component = Expr::Member {
            base: Box::new(Expr::identifier("arg0")),
            member: "component0".to_string(),
        };
        function.statements = vec![Statement::Require {
            condition: Expr::Binary {
                op: BinaryOp::Eq,
                lhs: Box::new(component.clone()),
                rhs: Box::new(Expr::Cast {
                    ty: SolidityType::Address,
                    value: Box::new(component.clone()),
                }),
            },
            reason: None,
        }];
        let mut state = PostprocessorState::default();
        state.memory_type_map.insert(
            "arg0".to_string(),
            SolidityType::parse("(address, uint256) memory"),
        );

        assert_eq!(infer_type(&component, &state), SolidityType::Address);

        finalize_function(&mut function, &mut state).unwrap();
        assert!(function.statements.is_empty());
    }

    #[test]
    fn simplifies_packed_full_slot_address_writes() {
        let mask = U256::from_str_radix(
            "ffffffffffffffffffffffff0000000000000000000000000000000000000000",
            16,
        )
        .unwrap();
        let target = Expr::identifier("token0");
        let mut function = AnalyzedFunction::new("00000000", false);
        function.statements = vec![
            Statement::Assign {
                target: target.clone(),
                value: Expr::Binary {
                    op: BinaryOp::BitOr,
                    lhs: Box::new(Expr::Binary {
                        op: BinaryOp::BitAnd,
                        lhs: Box::new(Expr::Literal(mask)),
                        rhs: Box::new(target.clone()),
                    }),
                    rhs: Box::new(Expr::identifier("arg0")),
                },
            },
            Statement::Assign {
                target: target.clone(),
                value: Expr::Binary {
                    op: BinaryOp::BitOr,
                    lhs: Box::new(Expr::identifier("arg1")),
                    rhs: Box::new(Expr::Binary {
                        op: BinaryOp::BitAnd,
                        lhs: Box::new(target),
                        rhs: Box::new(Expr::Literal(mask)),
                    }),
                },
            },
        ];
        let mut state = PostprocessorState::default();
        state.storage_type_map.insert("token0".to_string(), SolidityType::Address);

        let mut rhs_typed = function.clone();
        let mut rhs_state = PostprocessorState::default();
        for arg in ["arg0", "arg1"] {
            rhs_state.memory_type_map.insert(arg.to_string(), SolidityType::Address);
        }
        finalize_function(&mut rhs_typed, &mut rhs_state).unwrap();
        assert_eq!(rhs_typed.statements[0].render(RenderTarget::Solidity), "token0 = arg0;");
        assert_eq!(rhs_typed.statements[1].render(RenderTarget::Solidity), "token0 = arg1;");

        let mut raw = function.clone();
        let mut raw_state = state.clone();
        raw_state.storage_root_slots.insert("token0".to_string(), Expr::Literal(U256::ZERO));
        finalize_function(&mut raw, &mut raw_state).unwrap();
        assert_eq!(raw.statements, function.statements);

        finalize_function(&mut function, &mut state).unwrap();

        assert_eq!(function.statements[0].render(RenderTarget::Solidity), "token0 = arg0;");
        assert_eq!(function.statements[1].render(RenderTarget::Solidity), "token0 = arg1;");
    }
}
