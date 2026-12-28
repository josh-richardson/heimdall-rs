use alloy::primitives::U256;
use alloy_dyn_abi::{DynSolType, DynSolValue};
use futures::future::BoxFuture;
use heimdall_vm::core::vm::State;

use crate::{
    core::{
        analyze::AnalyzerState,
        ir::{BinaryOp, Expr, Statement, StoragePath},
        types::SolidityType,
    },
    interfaces::{AnalyzedFunction, StorageFrame},
    Error,
};

pub(crate) fn solidity_heuristic<'a>(
    function: &'a mut AnalyzedFunction,
    state: &'a State,
    analyzer_state: &'a mut AnalyzerState,
) -> BoxFuture<'a, Result<(), Error>> {
    Box::pin(async move {
        let instruction = &state.last_instruction;

        match instruction.opcode {
            // SHA3: retain a point-in-time memory snapshot for storage-path recovery.
            0x20 if analyzer_state.trace_memory.is_none() => {
                function.push_statement(Statement::KeccakSnapshot(Expr::Keccak {
                    offset: Box::new(analyzer_state.expr(&instruction.input_operations[0])),
                    size: Box::new(analyzer_state.expr(&instruction.input_operations[1])),
                    preimage: None,
                }));
            }

            // CALLDATACOPY
            0x37 => {
                let source_offset = analyzer_state.expr(&instruction.input_operations[1]);
                let size = analyzer_state.expr(&instruction.input_operations[2]);
                function.push_statement(Statement::Assign {
                    target: Expr::index(
                        "memory",
                        analyzer_state.expr(&instruction.input_operations[0]),
                    ),
                    value: Expr::slice(
                        "msg.data",
                        source_offset.clone(),
                        Expr::binary(BinaryOp::Add, source_offset, size),
                    ),
                });
            }

            // CODECOPY
            0x39 => {
                let source_offset = analyzer_state.expr(&instruction.input_operations[1]);
                let size = analyzer_state.expr(&instruction.input_operations[2]);
                function.push_statement(Statement::Assign {
                    target: Expr::index(
                        "memory",
                        analyzer_state.expr(&instruction.input_operations[0]),
                    ),
                    value: Expr::slice(
                        "this.code",
                        source_offset.clone(),
                        Expr::binary(BinaryOp::Add, source_offset, size),
                    ),
                });
            }

            // EXTCODECOPY
            0x3C => {
                let source_offset = analyzer_state.expr(&instruction.input_operations[2]);
                let size = analyzer_state.expr(&instruction.input_operations[3]);
                function.push_statement(Statement::Assign {
                    target: Expr::index(
                        "memory",
                        analyzer_state.expr(&instruction.input_operations[1]),
                    ),
                    value: Expr::Slice {
                        base: Box::new(Expr::Member {
                            base: Box::new(Expr::Cast {
                                ty: SolidityType::Address,
                                value: Box::new(
                                    analyzer_state.expr(&instruction.input_operations[0]),
                                ),
                            }),
                            member: "code".to_string(),
                        }),
                        start: Box::new(source_offset.clone()),
                        end: Box::new(Expr::binary(BinaryOp::Add, source_offset, size)),
                    },
                });
            }

            // MSTORE / MSTORE8
            0x52 | 0x53 => {
                let key = instruction.inputs[0];
                let value = instruction.inputs[1];
                let operation = instruction.input_operations[1].to_owned();

                // add the mstore to the function's memory map
                function.memory.insert(key, StorageFrame { operation, value });
                let offset = &instruction.input_operations[0];
                let destination = analyzer_state.trace_memory.as_ref().map_or_else(
                    || Expr::Literal(key),
                    |memory| {
                        memory.address(offset).map_or_else(
                            || memory.expr(offset),
                            |offset| Expr::Literal(U256::from(offset)),
                        )
                    },
                );
                let value = analyzer_state.expr(&instruction.input_operations[1]);
                let statement =
                    if instruction.opcode == 0x52 && matches!(destination, Expr::Literal(_)) {
                        Statement::Assign { target: Expr::index("memory", destination), value }
                    } else {
                        Statement::Expression(Expr::Call {
                            callee: if instruction.opcode == 0x52 { "mstore" } else { "mstore8" }
                                .to_string(),
                            args: vec![destination, value],
                        })
                    };
                function.push_statement(statement);
            }

            // SSTORE
            0x55 => {
                function.push_statement(Statement::Assign {
                    target: Expr::StorageAccess(Box::new(StoragePath::Slot {
                        slot: Box::new(analyzer_state.expr(&instruction.input_operations[0])),
                    })),
                    value: analyzer_state.expr(&instruction.input_operations[1]),
                });
            }

            // JUMPI control flow is reconstructed by the analyzer from VMTrace children.
            0x57 => {}

            // TSTORE
            0x5d => {
                function.push_statement(Statement::Assign {
                    target: Expr::index(
                        "transient",
                        analyzer_state.expr(&instruction.input_operations[0]),
                    ),
                    value: analyzer_state.expr(&instruction.input_operations[1]),
                });
            }

            // CREATE / CREATE2
            0xf0 | 0xf5 => {
                function.push_statement(Statement::AssemblyAssign {
                    target: "addr".to_string(),
                    function: if instruction.opcode == 0xf5 {
                        "create2".to_string()
                    } else {
                        "create".to_string()
                    },
                    args: instruction
                        .input_operations
                        .iter()
                        .map(|op| analyzer_state.expr(op))
                        .collect(),
                });
            }

            // REVERT
            0xfd => {
                let forwarded = analyzer_state.trace_memory.as_ref().and_then(|memory| {
                    memory.bubble_revert(
                        &instruction.input_operations[0],
                        &instruction.input_operations[1],
                    )
                });
                if let Some(reason) = forwarded {
                    function.push_statement(Statement::Revert(Some(reason)));
                    return Ok(());
                }

                // Safely convert U256 to usize
                let offset: usize = instruction.inputs[0].try_into().unwrap_or(0);
                let size: usize = instruction.inputs[1].try_into().unwrap_or(0);
                let revert_data = state.memory.read(offset, size);

                // (1) if revert_data starts with 0x08c379a0, the following is an error string
                //     abi-encoded
                // (2) if revert_data starts with 0x4e487b71, the following is a compiler
                //     Panic(uint256)
                // (3) if revert_data starts with any other 4-byte selector, it is a custom error
                //     and should be resolved and added to the generated ABI
                // (4) if revert_data is empty, it is an empty revert. Ex:
                //       - if (true != false) { revert() };
                //       - require(true != false)
                let reason = if revert_data.starts_with(&[0x08, 0xc3, 0x79, 0xa0]) {
                    let revert_string = match revert_data.get(4..) {
                        Some(hex_data) => match DynSolType::String.abi_decode(hex_data) {
                            Ok(DynSolValue::String(revert)) => revert,
                            _ => "decoding error".to_string(),
                        },
                        None => "decoding error".to_string(),
                    };
                    Some(Expr::StringLiteral(revert_string))
                } else if revert_data.starts_with(&[0x4e, 0x48, 0x7b, 0x71]) {
                    let code = revert_data
                        .get(4..36)
                        .map(U256::from_be_slice)
                        .unwrap_or(U256::ZERO);
                    Some(Expr::Call {
                        callee: "Panic".to_string(),
                        args: vec![Expr::Literal(code)],
                    })
                } else {
                    match revert_data.get(0..4) {
                        Some(selector) => {
                            let selector_u256 = U256::from_be_slice(selector);
                            function.errors.insert(selector_u256);
                            let padded = format!("{selector_u256:064x}");
                            let short = &padded[padded.len() - 8..];

                            let mut args = Vec::new();
                            if size > 4 {
                                let arg_count = ((size - 4) / 32).min(8);
                                for i in 0..arg_count {
                                    let mem_offset = offset.saturating_add(4 + i * 32);
                                    let arg = if let Some(frame) =
                                        function.memory.get(&U256::from(mem_offset))
                                    {
                                        analyzer_state.expr(&frame.operation)
                                    } else {
                                        let data_start = 4 + i * 32;
                                        let data_end = data_start + 32;
                                        let word = revert_data
                                            .get(data_start..data_end)
                                            .map(U256::from_be_slice)
                                            .unwrap_or(U256::ZERO);
                                        Expr::Literal(word)
                                    };
                                    args.push(arg);
                                }
                            }

                            Some(Expr::Call { callee: format!("CustomError_{short}"), args })
                        }
                        None => None,
                    }
                };

                function.push_statement(Statement::Revert(reason));
            }

            // SELFDESTRUCT
            0xff => {
                function.push_statement(Statement::Expression(Expr::Call {
                    callee: "selfdestruct".to_string(),
                    args: vec![analyzer_state.expr(&instruction.input_operations[0])],
                }));
            }

            _ => {}
        };

        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::analyze::AnalyzerType;
    use heimdall_vm::core::{
        memory::Memory,
        opcodes::{self, WrappedInput, WrappedOpcode},
        stack::Stack,
        storage::Storage,
        vm::Instruction,
    };

    fn make_analyzer_state() -> AnalyzerState {
        AnalyzerState {
            analyzer_type: AnalyzerType::Solidity,
            skip_resolving: true,
            memory_reads: vec![],
            trace_memory: None,
        }
    }

    fn make_revert_state(offset: usize, data: &[u8]) -> State {
        let mut memory = Memory::new();
        memory.store(offset, data.len(), data);
        State {
            last_instruction: Instruction {
                instruction: 0,
                opcode: 0xfd,
                inputs: vec![U256::from(offset), U256::from(data.len())],
                outputs: vec![],
                input_operations: vec![],
                output_operations: vec![],
            },
            gas_used: 0,
            gas_remaining: 0,
            stack: Stack::new(),
            memory,
            storage: Storage::new(),
            events: vec![],
        }
    }

    #[tokio::test]
    async fn decodes_solidity_panic_code() {
        let mut data = vec![0x4e, 0x48, 0x7b, 0x71];
        data.extend_from_slice(&U256::from(0x11u8).to_be_bytes::<32>());

        let mut function = AnalyzedFunction::new("12345678", false);
        let state = make_revert_state(0x00, &data);
        let mut analyzer_state = make_analyzer_state();

        solidity_heuristic(&mut function, &state, &mut analyzer_state).await.unwrap();

        assert_eq!(
            function.statements,
            vec![Statement::Revert(Some(Expr::Call {
                callee: "Panic".to_string(),
                args: vec![Expr::Literal(U256::from(0x11u8))],
            }))]
        );
    }

    #[tokio::test]
    async fn pads_leading_zero_custom_error_selector() {
        let data = [0x00, 0xab, 0xcd, 0xef];

        let mut function = AnalyzedFunction::new("12345678", false);
        let state = make_revert_state(0x00, &data);
        let mut analyzer_state = make_analyzer_state();

        solidity_heuristic(&mut function, &state, &mut analyzer_state).await.unwrap();

        assert_eq!(
            function.statements,
            vec![Statement::Revert(Some(Expr::Call {
                callee: "CustomError_00abcdef".to_string(),
                args: vec![],
            }))]
        );
        assert!(function.errors.contains(&U256::from(0x00abcdefu64)));
    }

    #[tokio::test]
    async fn recovers_custom_error_argument_from_memory() {
        let mut data = vec![0xde, 0xad, 0xbe, 0xef];
        data.extend_from_slice(&U256::from(0x42u8).to_be_bytes::<32>());

        let mut function = AnalyzedFunction::new("12345678", false);
        // Simulate symbolic arg0 stored at revert offset + 4 (0x84).
        let arg0_op =
            WrappedOpcode::new(opcodes::CALLDATALOAD, vec![WrappedInput::Raw(U256::from(4u8))]);
        function.memory.insert(
            U256::from(0x84u8),
            StorageFrame { operation: arg0_op, value: U256::from(0x42u8) },
        );

        let state = make_revert_state(0x80, &data);
        let mut analyzer_state = make_analyzer_state();

        solidity_heuristic(&mut function, &state, &mut analyzer_state).await.unwrap();

        assert_eq!(
            function.statements,
            vec![Statement::Revert(Some(Expr::Call {
                callee: "CustomError_deadbeef".to_string(),
                args: vec![Expr::identifier("arg0")],
            }))]
        );
    }
}
