use alloy::primitives::U256;
use futures::future::BoxFuture;
use hashbrown::HashSet;

use heimdall_vm::core::{
    opcodes::{self, opcode_name, WrappedInput, WrappedOpcode, CALLDATALOAD, ISZERO},
    types::{byte_size_to_type, convert_bitmask},
    vm::{Instruction, State},
};
use tracing::debug;

use crate::{
    core::{
        analyze::{AnalyzerState, AnalyzerType},
        ir::{BinaryOp, Expr, Statement},
        types::SolidityType,
    },
    interfaces::{AnalyzedFunction, CalldataFrame, StorageFrame, TypeHeuristic},
    utils::constants::{AND_BITMASK_REGEX, AND_BITMASK_REGEX_2},
    Error,
};

fn constant_input(input: &WrappedInput) -> Option<U256> {
    match input {
        WrappedInput::Raw(value) => Some(*value),
        WrappedInput::Opcode(op) => super::calldata::constant_op(op),
    }
}

fn contains_copy_opcode(op: &WrappedOpcode) -> bool {
    if matches!(op.opcode, opcodes::CALLDATACOPY | opcodes::CODECOPY | opcodes::RETURNDATACOPY) {
        return true;
    }
    op.inputs.iter().any(|input| match input {
        WrappedInput::Opcode(inner) => contains_copy_opcode(inner),
        WrappedInput::Raw(_) => false,
    })
}

fn is_static_size_expr(op: &WrappedOpcode) -> bool {
    if super::calldata::constant_op(op).is_some() {
        return true;
    }
    match op.opcode {
        opcodes::ADD | opcodes::SUB => op.inputs.iter().all(|input| match input {
            WrappedInput::Raw(_) => true,
            WrappedInput::Opcode(inner) => is_static_size_expr(inner),
        }),
        opcodes::MLOAD => {
            op.inputs.first().and_then(constant_input).is_some_and(|slot| slot == U256::from(0x40))
        }
        _ => false,
    }
}

fn is_dynamic_abi_head_offset(word0: &StorageFrame, size: usize) -> bool {
    let size_u256 = U256::from(size);
    let thirty_two = U256::from(32);

    let offset_candidate = super::calldata::constant_op(&word0.operation)
        .or_else(|| (word0.operation.opcode == opcodes::SUB).then_some(word0.value));

    offset_candidate
        .is_some_and(|val| val >= thirty_two && val < size_u256 && val % thirty_two == U256::ZERO)
}

fn infer_return_word_type(frame: &StorageFrame) -> SolidityType {
    let op = &frame.operation;

    // High-aligned 4-byte selector/bytes4 literal or shift by 0xe0 (224 bits)
    let shl_224_factor = U256::from(1u8) << 224;
    let lower_28_mask = shl_224_factor - U256::from(1u8);
    let high_4_mask = U256::from(0xffff_ffffu64) << 224;

    if op.opcode == opcodes::SHL &&
        op.inputs.first().and_then(constant_input) == Some(U256::from(0xe0u64))
    {
        return SolidityType::FixedBytes(4);
    }
    if op.opcode == opcodes::MUL &&
        op.inputs.iter().any(|input| constant_input(input) == Some(shl_224_factor))
    {
        return SolidityType::FixedBytes(4);
    }
    if let Some(val) = super::calldata::constant_op(op) {
        if val != U256::ZERO && (val & lower_28_mask) == U256::ZERO {
            return SolidityType::FixedBytes(4);
        }
    }

    // Masked with AND by a constant bitmask
    if op.opcode == opcodes::AND {
        for input in &op.inputs {
            if let Some(mask) = constant_input(input) {
                if mask == high_4_mask {
                    return SolidityType::FixedBytes(4);
                }
                if mask == U256::from(1u8) {
                    return SolidityType::Bool;
                }
                if mask != U256::ZERO &&
                    mask != U256::MAX &&
                    ((mask + U256::from(1u8)) & mask) == U256::ZERO
                {
                    let bits = mask.bit_len();
                    if bits == 160 {
                        return SolidityType::Address;
                    }
                    if bits >= 8 && bits < 256 && bits % 8 == 0 {
                        return SolidityType::Uint(bits as u16);
                    }
                }
            }
        }
    }

    // SIGNEXTEND -> signed integer
    if op.opcode == opcodes::SIGNEXTEND {
        if let Some(width) = op
            .inputs
            .first()
            .and_then(constant_input)
            .and_then(|w| usize::try_from(w).ok())
            .filter(|w| *w < 32)
        {
            return SolidityType::Int(((width + 1) * 8) as u16);
        }
        return SolidityType::Int(256);
    }

    // Boolean comparison / negation opcodes
    if matches!(
        op.opcode,
        opcodes::ISZERO | opcodes::EQ | opcodes::LT | opcodes::GT | opcodes::SLT | opcodes::SGT
    ) {
        return SolidityType::Bool;
    }

    // Address-producing environment opcodes
    if matches!(
        op.opcode,
        opcodes::ADDRESS | opcodes::ORIGIN | opcodes::CALLER | opcodes::COINBASE
    ) {
        return SolidityType::Address;
    }

    SolidityType::Uint(256)
}

fn infer_static_return_tuple(
    instruction: &Instruction,
    return_memory_operations: &[StorageFrame],
    size: usize,
    selector: &str,
) -> Option<SolidityType> {
    if !(64..=320).contains(&size) || size % 32 != 0 {
        return None;
    }
    if ["06fdde03", "95d89b41", "6a98de4c", "9d2b0822", "1a0d4bca"].contains(&selector) {
        return None;
    }
    let size_op = instruction.input_operations.get(1)?;
    if !is_static_size_expr(size_op) {
        return None;
    }

    let num_words = size / 32;
    if return_memory_operations.len() != num_words {
        return None;
    }
    if return_memory_operations.iter().any(|frame| contains_copy_opcode(&frame.operation)) {
        return None;
    }
    if is_dynamic_abi_head_offset(&return_memory_operations[0], size) {
        return None;
    }

    let word_types: Vec<String> = return_memory_operations
        .iter()
        .map(|frame| infer_return_word_type(frame).to_string())
        .collect();

    Some(SolidityType::Custom(word_types.join(", ")))
}

fn address_literal(operation: &WrappedOpcode) -> bool {
    let [WrappedInput::Raw(value)] = operation.inputs.as_slice() else { return false };
    let address_mask = (U256::from(1u8) << 160) - U256::from(1u8);
    match operation.opcode {
        opcodes::PUSH20 => *value != address_mask,
        opcodes::PUSH32 => {
            *value >= U256::from(1u8) << 128 &&
                *value < address_mask &&
                (*value & value.wrapping_add(U256::from(1u8))) != U256::ZERO
        }
        _ => false,
    }
}

pub(crate) fn argument_heuristic<'a>(
    function: &'a mut AnalyzedFunction,
    state: &'a State,
    analyzer_state: &'a mut AnalyzerState,
) -> BoxFuture<'a, Result<(), Error>> {
    Box::pin(async move {
        super::calldata::infer_dynamic_arguments(function, &state.last_instruction);
        match state.last_instruction.opcode {
            // CALLDATALOAD
            0x35 => {
                function.has_calldata_loads = true;
                // Concrete symbolic-execution calldata is zero-filled. Only a constant,
                // aligned head offset denotes a new argument; tail reads belong to that head.
                if let Some(arg_index) =
                    super::calldata::head_index(&state.last_instruction.input_operations[0])
                {
                    function.arguments.entry(arg_index).or_insert_with(|| CalldataFrame {
                        arg_op: state.last_instruction.input_operations[0].to_string(),
                        mask_size: 32,
                        heuristics: HashSet::new(),
                        dynamic_type: None,
                        resolved_type: None,
                    });
                }
            }

            // AND | OR
            0x16 | 0x17 => {
                // if this is a bitwise mask operation on CALLDATALOAD, we can use it to determine
                // the size (and consequently type) of the variable
                if let Some(calldataload_op) = state
                    .last_instruction
                    .input_operations
                    .iter()
                    .find(|op| op.opcode == CALLDATALOAD)
                {
                    // this is a bitwise mask, we can use it to determine the size of the variable
                    let (mask_size_bytes, _potential_types) =
                        convert_bitmask(&state.last_instruction);

                    // yulify the calldataload operation, and find the associated argument index
                    // this MUST exist, as we have already inserted it in the CALLDATALOAD heuristic
                    let arg_op = calldataload_op.inputs[0].to_string();
                    if let Some((arg_index, frame)) =
                        function.arguments.iter_mut().find(|(_, frame)| frame.arg_op == arg_op)
                    {
                        debug!(
                            "instruction {} ({}) indicates argument {} is masked to {} bytes",
                            state.last_instruction.instruction,
                            opcode_name(state.last_instruction.opcode),
                            arg_index,
                            mask_size_bytes
                        );

                        frame.mask_size = mask_size_bytes;
                    }
                }
            }

            // SIGNEXTEND may clean a decoded signed integer or cast a wider input in the body.
            0x0b => {
                if let Some(calldataload) = state
                    .last_instruction
                    .input_operations
                    .get(1)
                    .filter(|operation| operation.opcode == CALLDATALOAD)
                {
                    if let Some(offset) = calldataload.inputs.first() {
                        let arg_op = offset.to_string();
                        if let Some(frame) =
                            function.arguments.values_mut().find(|frame| frame.arg_op == arg_op)
                        {
                            frame.heuristics.insert(TypeHeuristic::Numeric);
                            if let Some(width) = state
                                .last_instruction
                                .input_operations
                                .first()
                                .and_then(super::calldata::constant_op)
                                .and_then(|width| usize::try_from(width).ok())
                                .filter(|width| *width < 32)
                            {
                                frame
                                    .heuristics
                                    .insert(TypeHeuristic::Signed(((width + 1) * 8) as u16));
                            }
                        }
                    }
                }
            }

            // RETURN
            0xf3 => {
                // Safely convert U256 to usize
                let size: usize = state.last_instruction.inputs[1].try_into().unwrap_or(0);

                let return_memory_operations = function.get_memory_range(
                    state.last_instruction.inputs[0],
                    state.last_instruction.inputs[1],
                );
                let return_memory_operations_solidified = return_memory_operations
                    .iter()
                    .map(|x| x.operation.solidify())
                    .collect::<Vec<String>>()
                    .join(", ");

                // add the return statement to the function logic
                if analyzer_state.analyzer_type == AnalyzerType::Solidity {
                    let offset_op = &state.last_instruction.input_operations[0];
                    let size_op = &state.last_instruction.input_operations[1];
                    let value = if let Some(memory) = &analyzer_state.trace_memory {
                        match memory.read(offset_op, size_op) {
                            Some(span) => match span.words().as_deref() {
                                Some([]) => Expr::Empty,
                                Some([word]) => word.clone(),
                                Some(words) => Expr::Call {
                                    callee: "abi.encodePacked".to_string(),
                                    args: words.to_vec(),
                                },
                                None => span.packed(),
                            },
                            None if memory.address(size_op) == Some(32) &&
                                memory.return_word(offset_op).is_some() =>
                            {
                                memory.return_word(offset_op).expect("checked return word")
                            }
                            None => {
                                let offset = memory.expr(offset_op);
                                Expr::slice(
                                    "memory",
                                    offset.clone(),
                                    Expr::binary(BinaryOp::Add, offset, memory.expr(size_op)),
                                )
                            }
                        }
                    } else if return_memory_operations.len() <= 1 {
                        return_memory_operations
                            .first()
                            .map(|frame| Expr::from_opcode(&frame.operation))
                            .unwrap_or(Expr::Empty)
                    } else {
                        Expr::Call {
                            callee: "abi.encodePacked".to_string(),
                            args: return_memory_operations
                                .iter()
                                .map(|frame| Expr::from_opcode(&frame.operation))
                                .collect(),
                        }
                    };
                    function.push_statement(Statement::Return(value));
                } else if analyzer_state.analyzer_type == AnalyzerType::Yul {
                    function.push_statement(Statement::Expression(Expr::Call {
                        callee: "return".to_string(),
                        args: vec![
                            Expr::from_yul_opcode(&state.last_instruction.input_operations[0]),
                            Expr::from_yul_opcode(&state.last_instruction.input_operations[1]),
                        ],
                    }));
                }

                // if we've already determined a return type, we don't want to do it again.
                // we use bytes32 as a default return type
                if function.returns.is_some() &&
                    function.returns.as_ref() != Some(&SolidityType::FixedBytes(32))
                {
                    return Ok(());
                }

                // Guarded static multi-word return tuple inference (2..=10 words).
                if let Some(tuple_ty) = infer_static_return_tuple(
                    &state.last_instruction,
                    &return_memory_operations,
                    size,
                    function.selector.as_str(),
                ) {
                    function.returns = Some(tuple_ty);
                }
                // if the any input op is ISZERO(x), this is a boolean return
                else if return_memory_operations.iter().any(|x| x.operation.opcode == ISZERO) {
                    function.returns = Some(SolidityType::Bool);
                }
                // if the input op is any of the following, it is a uint256 return
                // this is because these push numeric values onto the stack
                else if return_memory_operations.iter().any(|x| {
                    [0x31, 0x34, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x58, 0x5a]
                        .contains(&x.operation.opcode)
                }) {
                    function.returns = Some(SolidityType::Uint(256));
                }
                // if the input op is any of the following, it is an address return
                // this is because these push address values onto the stack
                else if return_memory_operations
                    .iter()
                    .any(|x| [0x30, 0x32, 0x33, 0x41].contains(&x.operation.opcode))
                {
                    function.returns = Some(SolidityType::Address);
                }
                // Address immutables can use a full PUSH32 with twelve zero bytes.
                else if size == 32 &&
                    matches!(return_memory_operations.as_slice(), [frame] if address_literal(&frame.operation))
                {
                    function.returns = Some(SolidityType::Address);
                }
                // if the size of returndata is > 32, it must be a bytes or string return.
                else if size > 32 {
                    // some hardcoded function selectors where the return type is known to be a
                    // string
                    if ["06fdde03", "95d89b41", "6a98de4c", "9d2b0822", "1a0d4bca"]
                        .contains(&function.selector.as_str())
                    {
                        function.returns = Some(SolidityType::String.in_memory());
                    } else {
                        function.returns = Some(SolidityType::Bytes.in_memory());
                    }
                } else {
                    // attempt to find a return type within the return memory operations
                    let byte_size = match AND_BITMASK_REGEX
                        .find(&return_memory_operations_solidified)
                        .ok()
                        .flatten()
                    {
                        Some(bitmask) => {
                            let cast = bitmask.as_str();

                            cast.matches("ff").count()
                        }
                        None => match AND_BITMASK_REGEX_2
                            .find(&return_memory_operations_solidified)
                            .ok()
                            .flatten()
                        {
                            Some(bitmask) => {
                                let cast = bitmask.as_str();

                                cast.matches("ff").count()
                            }
                            None => 32,
                        },
                    };

                    // convert the cast size to a string
                    let (_, cast_types) = byte_size_to_type(byte_size);
                    function.returns = Some(SolidityType::parse(&cast_types[0]));
                }

                debug!(
                    "return type determined to be '{:?}' from ops '{}'",
                    function.returns, return_memory_operations_solidified
                );
            }

            // integer type heuristics
            0x02 | 0x04 | 0x05 | 0x06 | 0x07 | 0x08 | 0x09 | 0x10 | 0x11 | 0x12 | 0x13 => {
                // check if this instruction is operating on a known argument.
                // if it is, add 'integer' to the list of heuristics
                if let Some((arg_index, frame)) =
                    function.arguments.iter_mut().find(|(_, frame)| {
                        state
                            .last_instruction
                            .output_operations
                            .iter()
                            .any(|operation| operation.to_string().contains(frame.arg_op.as_str()))
                    })
                {
                    debug!(
                        "instruction {} ({}) indicates argument {} may be a numeric type",
                        state.last_instruction.instruction,
                        opcode_name(state.last_instruction.opcode),
                        arg_index
                    );

                    frame.heuristics.insert(TypeHeuristic::Numeric);
                }
            }

            // bytes type heuristics
            0x18 | 0x1a | 0x1b | 0x1c | 0x1d | 0x20 => {
                // check if this instruction is operating on a known argument.
                // if it is, add 'bytes' to the list of heuristics
                if let Some((arg_index, frame)) =
                    function.arguments.iter_mut().find(|(_, frame)| {
                        state
                            .last_instruction
                            .output_operations
                            .iter()
                            .any(|operation| operation.to_string().contains(frame.arg_op.as_str()))
                    })
                {
                    debug!(
                        "instruction {} ({}) indicates argument {} may be a bytes type",
                        state.last_instruction.instruction,
                        opcode_name(state.last_instruction.opcode),
                        arg_index
                    );

                    frame.heuristics.insert(TypeHeuristic::Bytes);
                }
            }

            // boolean type heuristics
            0x15 => {
                // if this is a boolean check on CALLDATALOAD, we can add boolean to the potential
                // types
                if let Some(calldataload_op) = state
                    .last_instruction
                    .input_operations
                    .iter()
                    .find(|op| op.opcode == CALLDATALOAD)
                {
                    // yulify the calldataload operation, and find the associated argument index
                    // this MUST exist, as we have already inserted it in the CALLDATALOAD heuristic
                    let arg_op = calldataload_op.inputs[0].to_string();
                    if let Some((arg_index, frame)) =
                        function.arguments.iter_mut().find(|(_, frame)| frame.arg_op == arg_op)
                    {
                        debug!(
                            "instruction {} ({}) indicates argument {} may be a boolean",
                            state.last_instruction.instruction,
                            opcode_name(state.last_instruction.opcode),
                            arg_index
                        );

                        // NOTE: we don't want to update mask_size here, as we are only adding
                        // potential types
                        frame.heuristics.insert(TypeHeuristic::Boolean);
                    }
                }
            }

            _ => {}
        };

        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloy::primitives::Address;
    use heimdall_vm::core::{opcodes, vm::VM};

    async fn analyze_signextend(width_program: &[u8]) -> AnalyzedFunction {
        let mut bytecode = vec![opcodes::PUSH1, 4, opcodes::CALLDATALOAD];
        bytecode.extend_from_slice(width_program);
        bytecode.extend_from_slice(&[opcodes::SIGNEXTEND, opcodes::STOP]);
        let mut vm =
            VM::new(&bytecode, &[], Address::ZERO, Address::ZERO, Address::ZERO, 0, 1_000_000);
        let mut function = AnalyzedFunction::new("12345678", false);
        let mut analyzer_state = AnalyzerState {
            analyzer_type: AnalyzerType::Abi,
            skip_resolving: true,
            memory_reads: Vec::new(),
            trace_memory: None,
        };
        while vm.exitcode == 255 {
            let state = vm.step().unwrap();
            argument_heuristic(&mut function, &state, &mut analyzer_state).await.unwrap();
        }
        function
    }

    #[tokio::test]
    async fn signextend_adds_only_statically_proven_signed_hints() {
        for (index, expected_bits) in [(0, Some(8)), (15, Some(128)), (31, Some(256)), (32, None)] {
            let function = analyze_signextend(&[opcodes::PUSH1, index]).await;
            let frame = &function.arguments[&0];
            assert_eq!(frame.mask_size, 32);
            let signed: Vec<_> =
                frame
                    .heuristics
                    .iter()
                    .filter_map(|hint| {
                        if let TypeHeuristic::Signed(bits) = hint {
                            Some(*bits)
                        } else {
                            None
                        }
                    })
                    .collect();
            assert_eq!(signed, expected_bits.into_iter().collect::<Vec<_>>());
        }
        let function = analyze_signextend(&[opcodes::PUSH0]).await;
        assert_eq!(function.arguments[&0].mask_size, 32);
        assert!(function.arguments[&0].heuristics.contains(&TypeHeuristic::Signed(8)));
        assert!(function.arguments[&0].potential_types().contains(&SolidityType::Int(256)));

        // Empty execution calldata makes the width numerically zero, but it remains symbolic.
        let function = analyze_signextend(&[opcodes::PUSH1, 36, opcodes::CALLDATALOAD]).await;
        assert_eq!(function.arguments[&0].mask_size, 32);
        assert_eq!(function.arguments[&1].mask_size, 32);
        assert!(!function.arguments[&0]
            .heuristics
            .iter()
            .any(|hint| matches!(hint, TypeHeuristic::Signed(_))));
    }

    async fn run_return_program(bytecode: &[u8]) -> AnalyzedFunction {
        let mut vm =
            VM::new(bytecode, &[], Address::ZERO, Address::ZERO, Address::ZERO, 0, 1_000_000);
        let mut function = AnalyzedFunction::new("12345678", false);
        let mut analyzer_state = AnalyzerState {
            analyzer_type: AnalyzerType::Solidity,
            skip_resolving: true,
            memory_reads: Vec::new(),
            trace_memory: None,
        };
        while vm.exitcode == 255 {
            let state = vm.step().unwrap();
            if state.last_instruction.opcode == opcodes::MSTORE {
                let key = state.last_instruction.inputs[0];
                let value = state.last_instruction.inputs[1];
                let operation = state.last_instruction.input_operations[1].clone();
                function.memory.insert(key, StorageFrame { operation, value });
            }
            argument_heuristic(&mut function, &state, &mut analyzer_state).await.unwrap();
        }
        function
    }

    #[tokio::test]
    async fn infers_static_three_word_return_tuple() {
        // Word 0 at 0x80: SHL(0xe0, 0x12345678) -> bytes4
        // Word 1 at 0xa0: CALLDATALOAD(0x04)    -> uint256
        // Word 2 at 0xc0: AND(CALLDATALOAD(0x24), 0xffffff) -> uint24
        // RETURN(0x80, 0x60)
        let bytecode = vec![
            // mstore(0x80, shl(0xe0, 0x12345678))
            opcodes::PUSH4, 0x12, 0x34, 0x56, 0x78,
            opcodes::PUSH1, 0xe0,
            opcodes::SHL,
            opcodes::PUSH1, 0x80,
            opcodes::MSTORE,
            // mstore(0xa0, calldataload(0x04))
            opcodes::PUSH1, 0x04,
            opcodes::CALLDATALOAD,
            opcodes::PUSH1, 0xa0,
            opcodes::MSTORE,
            // mstore(0xc0, and(calldataload(0x24), 0xffffff))
            opcodes::PUSH1, 0x24,
            opcodes::CALLDATALOAD,
            opcodes::PUSH3, 0xff, 0xff, 0xff,
            opcodes::AND,
            opcodes::PUSH1, 0xc0,
            opcodes::MSTORE,
            // return(0x80, 0x60)
            opcodes::PUSH1, 0x60,
            opcodes::PUSH1, 0x80,
            opcodes::RETURN,
        ];

        let function = run_return_program(&bytecode).await;
        assert_eq!(
            function.returns,
            Some(SolidityType::Custom("bytes4, uint256, uint24".to_string()))
        );
    }

    #[tokio::test]
    async fn keeps_dynamic_bytes_with_0x20_head_offset_not_tuple() {
        // Dynamic ABI-encoded bytes/string:
        // Word 0 at 0x80: 0x20 (offset)
        // Word 1 at 0xa0: 0x05 (length)
        // Word 2 at 0xc0: 0x68656c6c6f00... ("hello")
        // RETURN(0x80, 0x60)
        let bytecode = vec![
            // mstore(0x80, 0x20)
            opcodes::PUSH1, 0x20,
            opcodes::PUSH1, 0x80,
            opcodes::MSTORE,
            // mstore(0xa0, 0x05)
            opcodes::PUSH1, 0x05,
            opcodes::PUSH1, 0xa0,
            opcodes::MSTORE,
            // mstore(0xc0, 0x68656c6c6f)
            opcodes::PUSH5, 0x68, 0x65, 0x6c, 0x6c, 0x6f,
            opcodes::PUSH1, 0xc0,
            opcodes::MSTORE,
            // return(0x80, 0x60)
            opcodes::PUSH1, 0x60,
            opcodes::PUSH1, 0x80,
            opcodes::RETURN,
        ];

        let function = run_return_program(&bytecode).await;
        assert_eq!(function.returns, Some(SolidityType::Bytes.in_memory()));
    }

    #[tokio::test]
    async fn infers_padded_push32_address_and_excludes_integer_and_mask() {
        let address = [0x12; 20];
        let mut word = [0; 32];
        word[12..].copy_from_slice(&address);
        for (word, expected) in [(word, true), ([0xff; 32], false), ([0; 32], false)] {
            let mut bytecode = vec![opcodes::PUSH32];
            bytecode.extend(word);
            bytecode.extend([
                opcodes::PUSH0,
                opcodes::MSTORE,
                opcodes::PUSH1,
                32,
                opcodes::PUSH0,
                opcodes::RETURN,
            ]);
            assert_eq!(
                run_return_program(&bytecode).await.returns == Some(SolidityType::Address),
                expected
            );
        }
    }

    #[tokio::test]
    async fn infers_address_for_push20_immutable_but_not_all_ff_bitmask() {
        // Non-bitmask PUSH20 literal (e.g. `address immutable public router`)
        let mut addr_bytecode = vec![opcodes::PUSH20];
        addr_bytecode.extend_from_slice(&[
            0x7a, 0x25, 0x0d, 0x56, 0x30, 0xb4, 0xcf, 0x53, 0x97, 0x39, 0xdf, 0x2c, 0x5d, 0xac,
            0xb4, 0xc6, 0x59, 0xf2, 0x48, 0x8d,
        ]);
        addr_bytecode.extend_from_slice(&[
            opcodes::PUSH1,
            0x80,
            opcodes::MSTORE,
            opcodes::PUSH1,
            0x20,
            opcodes::PUSH1,
            0x80,
            opcodes::RETURN,
        ]);

        let function = run_return_program(&addr_bytecode).await;
        assert_eq!(function.returns, Some(SolidityType::Address));

        // 20-byte all-0xff bitmask should NOT be inferred as `address`
        let mut mask_bytecode = vec![opcodes::PUSH20];
        mask_bytecode.extend_from_slice(&[0xff; 20]);
        mask_bytecode.extend_from_slice(&[
            opcodes::PUSH1,
            0x80,
            opcodes::MSTORE,
            opcodes::PUSH1,
            0x20,
            opcodes::PUSH1,
            0x80,
            opcodes::RETURN,
        ]);

        let mask_function = run_return_program(&mask_bytecode).await;
        assert_ne!(mask_function.returns, Some(SolidityType::Address));
    }
}
