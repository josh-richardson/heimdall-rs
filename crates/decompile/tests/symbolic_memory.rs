//! Offline regressions for byte-accurate symbolic memory.

use heimdall_decompiler::{decompile, DecompilerArgsBuilder};

#[tokio::test]
async fn swap_router_recovers_create2_preimage() {
    let source = decompile(
        DecompilerArgsBuilder::new()
            .target(
                include_str!("testdata/benchmarks/uniswap-v3-swap-router.hex").trim().to_owned(),
            )
            .skip_resolving(true)
            .include_solidity(true)
            .timeout(10_000)
            .build()
            .unwrap(),
    )
    .await
    .unwrap()
    .source
    .unwrap();
    let function = source
        .split("function Unresolved_414bf389(")
        .nth(1)
        .unwrap()
        .split("/// @custom:selector")
        .next()
        .unwrap();
    let derivation = function
        .lines()
        .find(|line| {
            line.contains("keccak256(abi.encodePacked(") &&
                line.contains("1f98431c8ad98523631ae4a59f267346ea31f984") &&
                line.contains("e34f199b19b2b4f47f68442619d555527d244f78a3297ea89325f843f87b8b54")
        })
        .unwrap_or_else(|| panic!("missing CREATE2 preimage in exactInputSingle:\n{function}"));
    assert!(derivation.contains("keccak256(abi.encode("), "{derivation}");
    assert!(!function.contains("+= 0x60"), "dead allocator increments:\n{function}");
}
