//! Regression tests for Inkidents token decompilation, dispatcher constraint propagation,
//! shared internal helper recovery, and explicit incompleteness reporting.

use alloy_json_abi::StateMutability;
use heimdall_decompiler::{decompile, DecompilerArgsBuilder};
use heimdall_vm::core::hardfork::HardFork;

const INKIDENTS_TOKEN: &str = include_str!("testdata/inkidents-token/InkidentsToken.hex");

#[tokio::test]
async fn inkidents_token_propagates_dispatcher_non_payable_and_recovers_shared_helpers() {
    let result = decompile(
        DecompilerArgsBuilder::new()
            .target(INKIDENTS_TOKEN.trim().to_string())
            .skip_resolving(true)
            .include_solidity(true)
            .hardfork(HardFork::Cancun)
            .build()
            .unwrap(),
    )
    .await
    .expect("failed to decompile Inkidents token fixture");

    let source = result.source.expect("missing Solidity source");

    // Top-level CALLVALUE guard in the dispatcher rejects ETH for every entry point.
    for function in result.abi.functions() {
        assert_ne!(
            function.state_mutability,
            StateMutability::Payable,
            "function {} must not be payable under top-level CALLVALUE guard",
            function.name
        );
    }

    // `transferFrom` (0x23b872dd) calls `abi_decode_address` twice; it must recover all 3
    // arguments and its transfer/allowance logic rather than collapsing to a pure 1-arg stub.
    let transfer_from = result
        .abi
        .functions()
        .find(|f| f.name == "Unresolved_23b872dd")
        .expect("missing transferFrom selector 0x23b872dd");
    assert_eq!(transfer_from.inputs.len(), 3, "transferFrom lost arguments: {transfer_from:?}");
    assert_eq!(transfer_from.state_mutability, StateMutability::NonPayable);
    assert!(
        source.contains("function Unresolved_23b872dd(address arg0, address arg1, uint256 arg2)"),
        "unexpected transferFrom signature:\n{source}"
    );

    // `allowance` (0xdd62ed3e) calls `abi_decode_address` twice; it must recover both address
    // arguments and must not be emitted as a pure 1-arg stub.
    let allowance = result
        .abi
        .functions()
        .find(|f| f.name == "Unresolved_dd62ed3e")
        .expect("missing allowance selector 0xdd62ed3e");
    assert_eq!(allowance.inputs.len(), 2, "allowance lost arguments: {allowance:?}");
    assert_ne!(allowance.state_mutability, StateMutability::Pure);
}

#[tokio::test]
async fn truncated_function_is_explicitly_marked_incomplete_and_never_pure_or_view() {
    // Minimal contract with selector 0x11223344 that loops on a symbolic calldata counter:
    // 00: PUSH1 0x00 CALLDATALOAD PUSH1 0xe0 SHR
    // 06: PUSH4 0x11223344 EQ PUSH1 0x14 JUMPI
    // 0f: PUSH1 0x00 PUSH1 0x00 REVERT
    // 14: JUMPDEST PUSH1 0x04 CALLDATALOAD
    // 18: JUMPDEST PUSH1 0x01 ADD DUP1 PUSH1 0x18 JUMPI
    // 20: STOP
    let bytecode = "0x60003560e01c63112233441460145760006000fd5b6004355b6001018060185700";

    let result = decompile(
        DecompilerArgsBuilder::new()
            .target(bytecode.to_string())
            .skip_resolving(true)
            .include_solidity(true)
            .hardfork(HardFork::Cancun)
            .build()
            .unwrap(),
    )
    .await
    .expect("failed to decompile looping contract");

    let source = result.source.expect("missing Solidity source");
    let func = result
        .abi
        .functions()
        .find(|f| f.name == "Unresolved_11223344")
        .expect("missing selector 0x11223344");

    assert_ne!(func.state_mutability, StateMutability::Pure, "truncated function must not be pure");
    assert_ne!(func.state_mutability, StateMutability::View, "truncated function must not be view");
    assert!(
        source.contains("Incomplete decompilation:") &&
            source.contains("// WARNING: incomplete decompilation"),
        "truncated function must surface explicit incompleteness warning:\n{source}"
    );
}
