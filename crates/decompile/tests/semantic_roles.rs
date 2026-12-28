//! Offline regressions for bytecode-backed role and interface recovery.

use heimdall_decompiler::{decompile, DecompilerArgsBuilder, HardFork};

async fn source(bytecode: &str) -> String {
    let args = DecompilerArgsBuilder::new()
        .target(bytecode.to_owned())
        .hardfork(HardFork::Cancun)
        .skip_resolving(true)
        .include_solidity(true)
        .build()
        .unwrap();
    decompile(args).await.unwrap().source.unwrap()
}

#[tokio::test]
async fn shares_the_owner_check_between_functions() {
    // Two entries enforce CALLER == SLOAD(0) before writing different storage slots.
    let output = source(concat!(
        "60003560e01c80631111111114601d57632222222214603257600080fd",
        "5b506000543314602b57600080fd5b600560015500",
        "5b6000543314603f57600080fd5b600660025500",
    ))
    .await;
    assert!(output.contains("modifier onlyOwner()"), "{output}");
    assert!(output.contains("require(msg.sender == owner);"), "{output}");
    assert_eq!(output.matches(" onlyOwner ").count(), 2, "{output}");
    assert_eq!(output.matches("require(msg.sender == owner)").count(), 1, "{output}");
}

#[tokio::test]
async fn shares_the_transient_lock_with_acquire_and_release() {
    // Both entries reject a held lock, acquire it, write storage, and release it.
    let output = source(concat!(
        "60003560e01c80631111111114601d57632222222214603b57600080fd",
        "5b5060005c15602a57600080fd5b600160005d6005600155600060005d00",
        "5b60005c15604757600080fd5b600160005d6006600255600060005d00",
    ))
    .await;
    assert!(output.contains("modifier nonReentrant()"), "{output}");
    assert_eq!(output.matches(" nonReentrant ").count(), 2, "{output}");
    let lock = output.split_once("modifier nonReentrant()").unwrap().1;
    let (before, after) = lock.split_once("_;").unwrap();
    assert!(before.contains("require(") && before.contains(" = "), "{output}");
    assert!(after.lines().take(2).any(|line| line.contains(" = ")), "{output}");
}

#[tokio::test]
async fn lifts_checked_erc20_balance_query_offline() {
    // Check EXTCODESIZE, staticcall with balanceOf(address(this)), bubble failure,
    // reject a short result, and return exactly the first complete result word.
    let bytecode = concat!(
        "60003560e01c631111111114601357600080fd5b60103b601e57600080fd5b",
        "6370a0823160e01b60005230600452602060806024600060105afa604657",
        "3d6000803e3d6000fd5b60203d1060535760206080f35b600080fd",
    );
    let output = source(bytecode).await;
    assert!(output.contains("interface IERC20 {"), "{output}");
    assert!(output.contains(".balanceOf(address(this));"), "{output}");
    assert!(!output.contains("bytes memory ret0"), "{output}");

    // Keeping the branch layout, replace a 32-byte minimum with 31 bytes. The
    // output word can include a stale byte and cannot be decoded as uint256.
    let unchecked = bytecode.replace("5b60203d10", "5b601f3d10");
    let output = source(&unchecked).await;
    assert!(!output.contains("interface IERC20"), "{output}");
    assert!(output.contains("bytes memory ret0"), "{output}");
}

#[tokio::test]
async fn lifts_transfer_only_after_canonical_boolean_validation() {
    // A transfer with the same compiler checks plus the ABI bool decoder's
    // canonical-word check. The recipient and amount are separate payload words.
    let bytecode = concat!(
        "60003560e01c631111111114601357600080fd5b60103b601e57600080fd5b",
        "63a9059cbb60e01b6000523060045260076024526020608060446000600060105af1604d57",
        "3d6000803e3d6000fd5b60203d10606d57600160805111606d57",
        "6000608051141560805260206080f35b600080fd",
    );
    let output = source(bytecode).await;
    assert!(output.contains("function transfer(address to, uint256 amount)"), "{output}");
    assert!(output.contains(".transfer(address(this), uint256(0x07));"), "{output}");

    let unchecked = bytecode.replace("600160805111", "600260805111");
    let output = source(&unchecked).await;
    assert!(!output.contains("interface IERC20"), "{output}");
    assert!(output.contains("Unresolved_a9059cbb"), "{output}");
    assert!(!output.contains("payable(address("), "{output}");
}
