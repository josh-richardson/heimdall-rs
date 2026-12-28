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
