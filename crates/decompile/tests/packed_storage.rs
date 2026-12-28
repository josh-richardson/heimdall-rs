//! Offline regression for the Uniswap V2 WETH/USDC pair on Ethereum mainnet.
//! Runtime bytecode at 0xB4e16d0168e52d35CaCD2c6185b44281Ec28C9Dc.

use heimdall_decompiler::{decompile, DecompilerArgsBuilder};

const UNISWAP_V2_PAIR: &str = include_str!("testdata/benchmarks/uniswap-v2-pair.hex");

#[tokio::test]
async fn recovers_uniswap_v2_reserve_reads_and_updates() {
    let source = decompile(
        DecompilerArgsBuilder::new()
            .target(UNISWAP_V2_PAIR.trim().to_string())
            .skip_resolving(true)
            .include_solidity(true)
            .build()
            .unwrap(),
    )
    .await
    .expect("decompile Uniswap V2 pair")
    .source
    .expect("render Solidity");

    for declaration in [
        "uint112 store_8_0; // storage slot: 0x08, byte offset: 0",
        "uint112 store_8_14; // storage slot: 0x08, byte offset: 14",
        "uint32 store_8_28; // storage slot: 0x08, byte offset: 28",
    ] {
        assert!(source.contains(declaration), "missing packed declaration: {declaration}");
    }
    let getter =
        source.split_once("function Unresolved_0902f1ac(").expect("getReserves function").1;
    let getter_body = getter.split_once('}').expect("end of getReserves").0;
    assert!(getter_body.contains("return (store_8_0, store_8_14, store_8_28);"), "{getter_body}");

    let sync = source.split_once("function Unresolved_fff6cae9(").expect("sync function").1;
    let sync_body = sync.split_once("/// @custom:selector").map_or(sync, |(body, _)| body);
    let update = sync_body
        .lines()
        .find(|line| line.contains("(store_8_0, store_8_14, store_8_28) = "))
        .expect("sync inlines _update and writes all three fields");
    assert!(update.contains("uint32(block.timestamp)"), "{update}");
    assert!(!update.contains('|') && !update.contains('*'), "{update}");
    assert_eq!(source.matches("// storage slot: 0x08").count(), 3);
}
