//! Offline selector discovery for the deployed Vyper Curve 3pool dispatcher.

use alloy::primitives::{keccak256, Address};
use heimdall_common::utils::strings::{decode_hex, encode_hex};
use heimdall_vm::{
    core::{opcodes, program::Program, vm::VM, HardFork},
    ext::selectors::find_function_selectors,
};
use std::collections::BTreeSet;

#[test]
fn discovers_curve_3pool_selectors_from_mstore_at_0x1c() {
    // Ethereum mainnet 0xbEbc44782C7dB0a1A60Cb6fe97d0b483032FF1C7.
    let bytes = decode_hex(include_str!("testdata/curve-3pool.hex").trim()).unwrap();
    let vm = VM::new(&bytes, &[], Address::ZERO, Address::ZERO, Address::ZERO, 0, u128::MAX);
    let asm = Program::decode(&bytes, HardFork::Latest)
        .instructions
        .into_iter()
        .filter(|op| (opcodes::PUSH1..=opcodes::PUSH4).contains(&op.opcode))
        .map(|op| {
            format!(
                "{:06x} {} {}",
                op.pc,
                opcodes::opcode_name(op.opcode),
                encode_hex(&op.immediate)
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let expected = [
        "A()",
        "get_virtual_price()",
        "calc_token_amount(uint256[3],bool)",
        "add_liquidity(uint256[3],uint256)",
        "get_dy(int128,int128,uint256)",
        "get_dy_underlying(int128,int128,uint256)",
        "exchange(int128,int128,uint256,uint256)",
        "remove_liquidity(uint256,uint256[3])",
        "remove_liquidity_imbalance(uint256[3],uint256)",
        "calc_withdraw_one_coin(uint256,int128)",
        "remove_liquidity_one_coin(uint256,int128,uint256)",
        "ramp_A(uint256,uint256)",
        "stop_ramp_A()",
        "commit_new_fee(uint256,uint256)",
        "apply_new_fee()",
        "revert_new_parameters()",
        "commit_transfer_ownership(address)",
        "apply_transfer_ownership()",
        "revert_transfer_ownership()",
        "admin_balances(uint256)",
        "withdraw_admin_fees()",
        "donate_admin_fees()",
        "kill_me()",
        "unkill_me()",
        "coins(uint256)",
        "balances(uint256)",
        "fee()",
        "admin_fee()",
        "owner()",
        "initial_A()",
        "future_A()",
        "initial_A_time()",
        "future_A_time()",
        "admin_actions_deadline()",
        "transfer_ownership_deadline()",
        "future_fee()",
        "future_admin_fee()",
        "future_owner()",
    ]
    .into_iter()
    .map(|signature| {
        encode_hex(&keccak256(signature).as_slice()[..4]).trim_start_matches("0x").to_owned()
    })
    .collect::<BTreeSet<_>>();
    let actual = find_function_selectors(&vm, &asm).into_keys().collect::<BTreeSet<_>>();
    assert_eq!(actual, expected);
}
