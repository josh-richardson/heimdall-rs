//! Offline tests for the decompiler's JSON CLI.

use std::process::Command;

use serde_json::Value;

fn decompile_json(bytecode: &str) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_heimdall"))
        .args(["decompile", bytecode, "--json", "--skip-resolving", "-vvvv"])
        .output()
        .expect("run heimdall");
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    serde_json::from_slice(&output.stdout).expect("stdout is one JSON document")
}

#[test]
fn emits_source_storage_and_repeatable_verification() {
    // Store calldata[4] + 7 to slot 0.
    let first = decompile_json("60043560070160005500");
    assert_eq!(first, decompile_json("60043560070160005500"));
    assert_eq!(first["schema_version"], 1);
    assert!(first["proxy"].is_null());
    assert_eq!(first["functions"][0]["status"], "complete");
    assert_eq!(first["functions"][0]["verification"]["verified_blocks"], 1);
    assert!(first["functions"][0]["selector"].is_null());
    assert!(first["functions"][0]["source"].as_str().unwrap().contains("store_"));
    assert_eq!(first["storage"][0]["slot"], "0x00");
    assert_eq!(first["storage"][0]["width"], 256);
    for field in ["events", "errors", "constants", "abi"] {
        assert!(first[field].is_array(), "{field}: {first}");
    }
    assert!(first["source"].as_str().unwrap().contains("contract DecompiledContract"));
}

#[test]
fn reports_exact_pc_and_assembly_for_unresolved_jump() {
    let output = decompile_json("60043556");
    let fallback = &output["functions"][0];
    assert_eq!(fallback["status"], "fallback");
    assert_ne!(fallback["mutability"], "pure");
    assert_ne!(fallback["mutability"], "view");
    assert!(fallback["truncations"].as_array().unwrap().iter().any(|entry| entry["pc"] == "0x3"));
    assert!(fallback["source"].as_str().unwrap().contains("unresolved dynamic jump at pc=0x3"));
}
