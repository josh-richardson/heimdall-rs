//! Offline regression for the deployed Ink hook's address-array registration loop.

use heimdall_decompiler::{decompile, DecompilerArgsBuilder, HardFork};

#[tokio::test]
async fn recovers_register_loop_and_wallet_storage_write() {
    let source = decompile(
        DecompilerArgsBuilder::new()
            .target(include_str!("testdata/ink-hook/InkHook.hex").trim().to_owned())
            .skip_resolving(true)
            .include_solidity(true)
            .hardfork(HardFork::Cancun)
            .build()
            .unwrap(),
    )
    .await
    .expect("decompile Ink hook")
    .source
    .expect("Solidity source");
    let (header, function) =
        source.split_once("function Unresolved_d939a564").expect("register selector");
    let function = function.split("/// @custom:selector").next().unwrap();
    let register_docs = header.rsplit("/// @custom:selector").next().unwrap();
    let (_, registration_loop) = function
        .split_once("// Natural loop at pc=0x561")
        .unwrap_or_else(|| panic!("{register_docs}\n{function}"));
    let mut depth = 0;
    let loop_body = registration_loop
        .lines()
        .skip_while(|line| !line.trim().starts_with("for { }"))
        .take_while(|line| {
            depth += line.matches('{').count() as isize - line.matches('}').count() as isize;
            depth > 0
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(loop_body.contains("sstore("), "{function}");
    assert!(loop_body.contains("continue"), "{function}");
    assert!(!register_docs.contains("Incomplete decompilation"), "{register_docs}");
    assert!(!function.contains("loop cutoff"), "{function}");
}

#[tokio::test]
async fn recovers_swap_router_multicall_delegatecall_loop() {
    let source = decompile(
        DecompilerArgsBuilder::new()
            .target(
                include_str!("testdata/benchmarks/uniswap-v3-swap-router.hex").trim().to_owned(),
            )
            .skip_resolving(true)
            .include_solidity(true)
            .build()
            .unwrap(),
    )
    .await
    .expect("decompile SwapRouter")
    .source
    .expect("Solidity source");
    let (header, function) =
        source.split_once("function Unresolved_ac9650d8").expect("multicall selector");
    let function = function.split("/// @custom:selector").next().unwrap();
    let multicall_docs = header.rsplit("/// @custom:selector").next().unwrap();
    let (_, loop_body) = function
        .split_once("Natural loop at pc=0xaa9")
        .and_then(|(_, region)| region.split_once("for { }"))
        .expect("structured multicall loop");
    assert!(loop_body.contains("delegatecall("), "{function}");
    assert!(loop_body.contains("continue"), "{function}");
    assert!(!multicall_docs.contains("Incomplete decompilation"), "{multicall_docs}");
}
