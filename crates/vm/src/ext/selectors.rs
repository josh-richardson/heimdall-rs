use hashbrown::{HashMap, HashSet};
use std::{
    sync::{Arc, Mutex},
    time::Instant,
};

use alloy::primitives::U256;
use eyre::Result;
use heimdall_common::{
    ether::signatures::{ResolveSelector, ResolvedFunction},
    utils::strings::{decode_hex, encode_hex_reduced},
};
use tokio::task;
use tracing::{debug, error, info, trace, warn};

use crate::core::vm::VM;

/// Finds and resolves function selectors from disassembled bytecode
///
/// This function analyzes disassembled EVM bytecode to extract function selectors
/// and optionally resolves them to human-readable function signatures.
///
/// # Arguments
/// * `disassembled_bytecode` - The disassembled EVM bytecode to analyze
/// * `skip_resolving` - If true, skip the process of resolving selectors to function signatures
/// * `evm` - The VM instance to use for analysis
///
/// # Returns
/// * A Result containing a tuple with:
///   - A HashMap mapping selector strings to their instruction offsets
///   - A HashMap mapping selector strings to their resolved function information
pub async fn get_resolved_selectors(
    disassembled_bytecode: &str,
    skip_resolving: &bool,
    evm: &VM,
) -> Result<(HashMap<String, u128>, HashMap<String, Vec<ResolvedFunction>>)> {
    let selectors = find_function_selectors(evm, disassembled_bytecode);

    let mut resolved_selectors = HashMap::new();
    if !skip_resolving {
        resolved_selectors =
            resolve_selectors::<ResolvedFunction>(selectors.keys().cloned().collect()).await;

        trace!(
            "resolved {} possible functions from {} detected selectors.",
            resolved_selectors.len(),
            selectors.len()
        );
    } else {
        trace!("found {} possible function selectors.", selectors.len());
    }

    Ok((selectors, resolved_selectors))
}

/// find all function selectors in the given EVM assembly.
pub fn find_function_selectors(evm: &VM, assembly: &str) -> HashMap<String, u128> {
    let mut function_selectors = HashMap::new();
    let mut handled_selectors = HashSet::new();

    // search through assembly for PUSHN (where 1 <= N <= 4) instructions, optimistically assuming
    // that they are function selectors
    for line in assembly.lines() {
        let instruction_args: Vec<&str> = line.split_whitespace().collect();

        if instruction_args.len() >= 3 {
            let instruction = instruction_args[1];

            if matches!(instruction, "PUSH1" | "PUSH2" | "PUSH3" | "PUSH4") {
                let raw_selector = instruction_args[2]
                    .strip_prefix("0x")
                    .or_else(|| instruction_args[2].strip_prefix("0X"))
                    .unwrap_or(instruction_args[2]);

                if raw_selector.is_empty() ||
                    raw_selector.len() > 8 ||
                    !raw_selector.chars().all(|c| c.is_ascii_hexdigit())
                {
                    continue;
                }

                let function_selector = format!("{:0>8}", raw_selector.to_ascii_lowercase());

                // check if this function selector has already been handled
                if handled_selectors.contains(&function_selector) {
                    continue;
                }

                trace!(
                    "optimistically assuming instruction {} {} {} is a function selector",
                    instruction_args[0],
                    instruction_args[1],
                    instruction_args[2]
                );

                // add the function selector to the handled selectors
                handled_selectors.insert(function_selector.clone());

                // get the function's entry point
                let function_entry_point =
                    match resolve_entry_point(&mut evm.clone(), &function_selector) {
                        0 => continue,
                        x => x,
                    };

                trace!(
                    "found function selector {} at entry point {}",
                    function_selector,
                    function_entry_point
                );

                function_selectors.insert(function_selector, function_entry_point);
            }
        }
    }

    info!("discovered {} function selectors in assembly", function_selectors.len());
    function_selectors
}

/// Checks whether `reduced_selector` appears as a whole operand on either side of `op`
/// in `condition` (e.g. `0x1234 == ...` or `... == 0x1234`).
fn matches_selector_op(condition: &str, reduced_selector: &str, op: &str) -> bool {
    let is_boundary =
        |b: Option<u8>| !matches!(b, Some(c) if c.is_ascii_alphanumeric() || c == b'_');

    let lhs = format!("{reduced_selector}{op}");
    for (idx, _) in condition.match_indices(&lhs) {
        let prev = idx.checked_sub(1).map(|i| condition.as_bytes()[i]);
        if is_boundary(prev) {
            return true;
        }
    }

    let rhs = format!("{op}{reduced_selector}");
    for (idx, _) in condition.match_indices(&rhs) {
        let next = condition.as_bytes().get(idx + rhs.len()).copied();
        if is_boundary(next) {
            return true;
        }
    }

    false
}

/// resolve a selector's function entry point from the EVM bytecode
pub fn resolve_entry_point(vm: &mut VM, selector: &str) -> u128 {
    let mut handled_jumps = HashSet::new();
    let mut copied_selector_to_mem0 = false;

    // execute the EVM call to find the entry point for the given selector
    let selector_bytes = decode_hex(selector).expect("Failed to decode selector.");
    vm.calldata = selector_bytes.clone();

    // selectors with leading zero-bytes (e.g. `0x00aabbcc`) are solidified without those
    // bytes in the jump condition (e.g. `0xaabbcc`), so match against the same reduced form
    // that `solidify` produces. otherwise these functions are dropped from the dispatcher.
    let reduced_selector = encode_hex_reduced(U256::from_be_slice(&selector_bytes));

    while vm.bytecode.len() >= vm.instruction as usize {
        let call = match vm.step() {
            Ok(call) => call,
            Err(_) => break, // the call failed, so we can't resolve the selector
        };

        // Vyper 0.2.x copies the 4-byte selector into memory[0..32] via
        // CALLDATACOPY(destOffset <= 28, offset = 0, size >= 4) and then reads it with MLOAD(0).
        if call.last_instruction.opcode == 0x37 {
            let inputs = &call.last_instruction.inputs;
            if inputs.get(1) == Some(&U256::ZERO) &&
                inputs.first().is_some_and(|dest| *dest <= U256::from(28)) &&
                inputs.get(2).is_some_and(|sz| *sz >= U256::from(4))
            {
                copied_selector_to_mem0 = true;
            }
        }

        // if the opcode is a JUMPI and it matched the selector, return the function's entry point
        if call.last_instruction.opcode == 0x57 {
            let jump_condition = call.last_instruction.input_operations[1].solidify();
            let jump_taken = !call.last_instruction.inputs[1].is_zero();

            let has_selector_source = jump_condition.contains("msg.data[0]") ||
                (copied_selector_to_mem0 &&
                    (jump_condition.contains("memory[0]") ||
                        jump_condition.contains("memory[0x00]")));

            if has_selector_source {
                // Solidity `EQ` dispatch: jump is taken to the function body
                if jump_taken &&
                    !jump_condition.contains('!') &&
                    matches_selector_op(&jump_condition, &reduced_selector, " == ")
                {
                    return call.last_instruction.inputs[0].try_into().unwrap_or(0);
                }

                // Vyper / Huff fallthrough dispatch (`ISZERO(EQ)`, `XOR`, `SUB`):
                // jump is NOT taken when the selector matches, so execution falls through
                // to the instruction immediately after JUMPI.
                if !jump_taken &&
                    ((jump_condition.contains('!') &&
                        matches_selector_op(&jump_condition, &reduced_selector, " == ")) ||
                        matches_selector_op(&jump_condition, &reduced_selector, " ^ ") ||
                        matches_selector_op(&jump_condition, &reduced_selector, " - "))
                {
                    return call.last_instruction.instruction;
                }
            }

            if jump_taken {
                // if handled_jumps contains the jumpi, we have already handled this jump.
                // loops aren't supported in the dispatcher, so we can just return 0
                let target: u128 = call.last_instruction.inputs[0].try_into().unwrap_or(0);
                if handled_jumps.contains(&target) {
                    return 0;
                } else {
                    handled_jumps.insert(target);
                }
            }
        }

        if vm.exitcode != 255 || !vm.returndata.is_empty() {
            break;
        }
    }

    0
}

/// Resolve a list of selectors to their function signatures.
pub async fn resolve_selectors<T>(selectors: Vec<String>) -> HashMap<String, Vec<T>>
where
    T: ResolveSelector + Send + Clone + 'static, {
    // short-circuit if there are no selectors
    if selectors.is_empty() {
        return HashMap::new();
    }

    let resolved_functions: Arc<Mutex<HashMap<String, Vec<T>>>> =
        Arc::new(Mutex::new(HashMap::new()));
    let mut threads = Vec::new();
    let start_time = Instant::now();
    let selector_count = selectors.len();

    for selector in selectors {
        let function_clone = resolved_functions.clone();

        // create a new thread for each selector
        threads.push(task::spawn(async move {
            if let Ok(Some(function)) = T::resolve(&selector).await {
                let mut _resolved_functions =
                    function_clone.lock().expect("Could not obtain lock on function_clone.");
                _resolved_functions.insert(selector, function);
            }
        }));
    }

    // wait for all threads to finish
    for thread in threads {
        if let Err(e) = thread.await {
            // Handle error
            error!("failed to resolve selector: {:?}", e);
        }
    }

    let signatures =
        resolved_functions.lock().expect("failed to obtain lock on resolved_functions.").clone();
    if signatures.is_empty() {
        warn!("failed to resolve any signatures from {} selectors", selector_count);
    }
    info!("resolved {} signatures from {} selectors", signatures.len(), selector_count);
    debug!("signature resolution took {:?}", start_time.elapsed());
    signatures
}

#[cfg(test)]
mod tests {
    use alloy::primitives::Address;
    use heimdall_common::utils::strings::decode_hex;

    use super::*;

    fn new_selector_vm(bytecode_hex: &str) -> VM {
        VM::new(
            &decode_hex(bytecode_hex).expect("failed to decode bytecode"),
            &[],
            Address::ZERO,
            Address::ZERO,
            Address::ZERO,
            0,
            1_000_000,
        )
    }

    #[test]
    fn test_solidity_push4_eq_jumpi_dispatch() {
        // 00: PUSH1 00; CALLDATALOAD; PUSH1 e0; SHR; DUP1; PUSH4 aabbccdd; EQ; PUSH1 11; JUMPI;
        // 10: STOP; 11: JUMPDEST; STOP
        let vm = new_selector_vm("0x60003560e01c8063aabbccdd14601157005b00");
        let asm = "\
            000000 PUSH1 00\n\
            000002 CALLDATALOAD\n\
            000003 PUSH1 e0\n\
            000005 SHR\n\
            000006 DUP1\n\
            000007 PUSH4 aabbccdd\n\
            00000c EQ\n\
            00000d PUSH1 11\n\
            00000f JUMPI\n\
            000010 STOP\n\
            000011 JUMPDEST\n\
            000012 STOP";

        let selectors = find_function_selectors(&vm, asm);
        assert_eq!(selectors.len(), 1);
        assert_eq!(selectors.get("aabbccdd"), Some(&0x11));
    }

    #[test]
    fn test_leading_zero_push2_selector_dispatch() {
        // 00: PUSH1 00; CALLDATALOAD; PUSH1 e0; SHR; DUP1; PUSH2 1234; EQ; PUSH1 0f; JUMPI;
        // 0e: STOP; 0f: JUMPDEST; STOP
        let vm = new_selector_vm("0x60003560e01c8061123414600f57005b00");
        let asm = "\
            000000 PUSH1 00\n\
            000002 CALLDATALOAD\n\
            000003 PUSH1 e0\n\
            000005 SHR\n\
            000006 DUP1\n\
            000007 PUSH2 1234\n\
            00000a EQ\n\
            00000b PUSH1 0f\n\
            00000d JUMPI\n\
            00000e STOP\n\
            00000f JUMPDEST\n\
            000010 STOP";

        let selectors = find_function_selectors(&vm, asm);
        assert_eq!(selectors.len(), 1);
        assert_eq!(selectors.get("00001234"), Some(&0x0f));
    }

    #[test]
    fn test_vyper_xor_and_sub_fallthrough_dispatch() {
        // Branch 1 (XOR 0x11223344): JUMPI at 0x0f -> fallthrough at 0x10, mismatch jumps to 0x11
        // Branch 2 (SUB 0x55667788): JUMPI at 0x1b -> fallthrough at 0x1c, mismatch jumps to 0x1d
        let vm = new_selector_vm(
            "0x60003560e01c80631122334418601157005b80635566778803601d57005b00",
        );
        let asm = "\
            000000 PUSH1 00\n\
            000002 CALLDATALOAD\n\
            000003 PUSH1 e0\n\
            000005 SHR\n\
            000006 DUP1\n\
            000007 PUSH4 11223344\n\
            00000c XOR\n\
            00000d PUSH1 11\n\
            00000f JUMPI\n\
            000010 STOP\n\
            000011 JUMPDEST\n\
            000012 DUP1\n\
            000013 PUSH4 55667788\n\
            000018 SUB\n\
            000019 PUSH1 1d\n\
            00001b JUMPI\n\
            00001c STOP\n\
            00001d JUMPDEST\n\
            00001e STOP";

        let selectors = find_function_selectors(&vm, asm);
        assert_eq!(selectors.len(), 2);
        assert_eq!(selectors.get("11223344"), Some(&0x10));
        assert_eq!(selectors.get("55667788"), Some(&0x1c));
    }

    #[test]
    fn test_vyper_iszero_eq_fallthrough_dispatch() {
        // Branch 1 (ISZERO(EQ(0xdeadbeef))): JUMPI at 0x10 -> fallthrough at 0x11
        // Branch 2 (ISZERO(EQ(0x0000cafe))): JUMPI at 0x1b -> fallthrough at 0x1c
        let vm = new_selector_vm(
            "0x60003560e01c8063deadbeef1415601257005b8061cafe1415601d57005b00",
        );
        let asm = "\
            000000 PUSH1 00\n\
            000002 CALLDATALOAD\n\
            000003 PUSH1 e0\n\
            000005 SHR\n\
            000006 DUP1\n\
            000007 PUSH4 deadbeef\n\
            00000c EQ\n\
            00000d ISZERO\n\
            00000e PUSH1 12\n\
            000010 JUMPI\n\
            000011 STOP\n\
            000012 JUMPDEST\n\
            000013 DUP1\n\
            000014 PUSH2 cafe\n\
            000017 EQ\n\
            000018 ISZERO\n\
            000019 PUSH1 1d\n\
            00001b JUMPI\n\
            00001c STOP\n\
            00001d JUMPDEST\n\
            00001e STOP";

        let selectors = find_function_selectors(&vm, asm);
        assert_eq!(selectors.len(), 2);
        assert_eq!(selectors.get("deadbeef"), Some(&0x11));
        assert_eq!(selectors.get("0000cafe"), Some(&0x1c));
    }

    #[test]
    fn test_vyper_0_2_memory_backed_selector_dispatch() {
        // Vyper 0.2.x style dispatcher:
        // 00: PUSH1 04; PUSH1 00; PUSH1 1c; CALLDATACOPY;
        // 07: PUSH1 00; MLOAD; DUP1; PUSH4 aabbccdd; EQ; PUSH2 0016; JUMPI;
        // 15: STOP; 16: JUMPDEST; STOP
        let vm = new_selector_vm("0x60046000601c376000518063aabbccdd1461001657005b00");
        let asm = "\
            000000 PUSH1 04\n\
            000002 PUSH1 00\n\
            000004 PUSH1 1c\n\
            000006 CALLDATACOPY\n\
            000007 PUSH1 00\n\
            000009 MLOAD\n\
            00000a DUP1\n\
            00000b PUSH4 aabbccdd\n\
            000010 EQ\n\
            000011 PUSH2 0016\n\
            000014 JUMPI\n\
            000015 STOP\n\
            000016 JUMPDEST\n\
            000017 STOP";

        let selectors = find_function_selectors(&vm, asm);
        assert_eq!(selectors.len(), 1);
        assert_eq!(selectors.get("aabbccdd"), Some(&0x16));
        assert_eq!(resolve_entry_point(&mut vm.clone(), "aabbccdd"), 0x16);
    }
}
