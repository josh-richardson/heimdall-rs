pub(crate) mod analyze;
mod canonical;
pub(crate) mod control_flow;
mod event_logs;
pub(crate) mod ir;
pub(crate) mod memory;
pub(crate) mod out;
pub(crate) mod postprocess;
mod proxy;
pub(crate) mod resolve;
pub(crate) mod semantic;
pub(crate) mod types;
pub(crate) mod typed_calls;
pub(crate) mod verify;

use alloy::primitives::Address;
use alloy_dyn_abi::{DynSolType, DynSolValue};
use alloy_json_abi::JsonAbi;
use eyre::eyre;
use hashbrown::HashMap;
use heimdall_common::{
    ether::{
        compiler::{detect_compiler, Compiler},
        signatures::{
            cache_signatures_from_abi, score_signature, ResolvedError, ResolvedFunction,
            ResolvedLog,
        },
        types::to_type,
    },
    utils::strings::{decode_hex, encode_hex, encode_hex_reduced, StringExt},
};
use heimdall_disassembler::{disassemble, DisassemblerArgsBuilder};
use heimdall_vm::{
    core::vm::VM,
    ext::selectors::{find_function_selectors, resolve_selectors},
};
use rayon::prelude::*;
use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};

use crate::{
    core::{
        analyze::{Analyzer, AnalyzerType},
        out::{
            build_abi, build_abi_with_details,
            source::{build_source, StorageVariable},
        },
        postprocess::PostprocessOrchestrator,
        resolve::{apply_resolved_signature, match_parameters},
    },
    error::Error,
    interfaces::{sort_analyzed_functions, AnalyzedFunction, DecompilerArgs},
};
use tracing::{debug, info, warn};

pub use proxy::{CwiaAbiWord, ProxyFacet, ProxyKind, ProxyMetadata};

#[derive(Debug, Clone)]
/// Result of a successful decompile operation
///
/// Contains the decompiled source code (if requested) and the reconstructed ABI
/// of the contract.
pub struct DecompileResult {
    /// The decompiled source code in Solidity or Yul format (if requested)
    pub source: Option<String>,
    /// The reconstructed JSON ABI of the contract
    pub abi: JsonAbi,
    /// The extended ABI with selector and signature information
    pub abi_with_details: serde_json::Value,
    /// Per-function differential verification coverage, keyed by selector.
    pub verification: BTreeMap<String, verify::VerifyReport>,
    /// Versioned machine-readable analysis, including function status and source.
    pub report: serde_json::Value,
    /// Proxy discovery metadata when enabled and a supported proxy was identified.
    pub proxy: Option<ProxyMetadata>,
}

/// Decompiles EVM bytecode into higher-level Solidity-like code
///
/// This function analyzes the bytecode of a contract through symbolic execution
/// and attempts to reconstruct the original source code or a functionally equivalent
/// representation. It also generates an ABI for the contract.
///
/// # Arguments
///
/// * `args` - Configuration parameters for the decompile operation
///
/// # Returns
///
/// A DecompileResult containing the decompiled source (if requested) and the ABI
pub async fn decompile(args: DecompilerArgs) -> Result<DecompileResult, Error> {
    // Erase the pipeline's nested async state machine behind a boxed trait object
    // so downstream crates never overflow rustc's layout query depth.
    let fut: futures::future::BoxFuture<'static, Result<DecompileResult, Error>> =
        Box::pin(decompile_inner(args));
    fut.await
}

async fn decompile_inner(args: DecompilerArgs) -> Result<DecompileResult, Error> {
    // init
    let start_time = Instant::now();
    let mut all_resolved_events: HashMap<String, ResolvedLog> = HashMap::new();
    let mut all_resolved_errors: HashMap<String, ResolvedError> = HashMap::new();

    // validate arguments
    if args.include_solidity && args.include_yul {
        return Err(Error::Eyre(eyre!(
            "arguments '--include-sol' and '--include-yul' are mutually exclusive.".to_string(),
        )));
    }
    if args.llm_postprocess && args.openrouter_api_key.is_empty() {
        return Err(Error::Eyre(eyre!(
                "llm postprocessing requires an OpenRouter API key. please provide one using the '--openrouter-api-key' flag."
            )));
    }
    if !args.include_solidity && args.llm_postprocess {
        return Err(Error::Eyre(eyre!(
            "llm postprocessing requires including solidity source code. please enable the '--include-sol' flag."
        )));
    }

    if args.indexed_log_check {
        event_logs::validate_lookup(&args)?;
    }

    let analyzer_type = AnalyzerType::from_args(args.include_solidity, args.include_yul);

    // parse and cache signatures from the ABI, if provided
    if let Some(abi_path) = args.abi.as_ref() {
        cache_signatures_from_abi(abi_path.into())
            .map_err(|e| Error::Eyre(eyre!("caching signatures from ABI failed: {}", e)))?;
    }

    // get the bytecode from the target
    let start_fetch_time = Instant::now();
    let mut contract_bytecode = args
        .get_bytecode()
        .await
        .map_err(|e| Error::FetchError(format!("fetching target bytecode failed: {e}")))?;
    debug!("fetching target bytecode took {:?}", start_fetch_time.elapsed());

    if contract_bytecode.is_empty() {
        return Err(Error::Eyre(eyre!(
            "contract bytecode is empty. This may be a self-destructed contract. \
            try passing an Etherscan API key to attempt to fetch creation bytecode: \
            \
            `--etherscan_api_key <YOUR_KEY>`"
        )));
    }

    let mut proxy = None;
    if args.follow_proxies {
        let (metadata, implementation_code) =
            proxy::resolve(&contract_bytecode, args.target.parse().ok(), &args.rpc_url).await;
        if let Some(code) = implementation_code {
            contract_bytecode = code;
        }
        proxy = metadata;
    }

    // Auto hardfork detection follows the creation block of the code being analyzed.
    let start_hardfork_resolve = Instant::now();
    let implementation = proxy
        .as_ref()
        .filter(|metadata| metadata.followed)
        .and_then(|metadata| metadata.implementation);
    let hardfork = args.get_hardfork_for_address(implementation).await;
    debug!("resolved hardfork: {} (took {:?})", hardfork, start_hardfork_resolve.elapsed());

    // perform versioning and compiler heuristics
    let (compiler, _version) = detect_compiler(&contract_bytecode);
    let solidity_allocator = compiler == Compiler::Solc;

    // create a new EVM instance. we will use this for finding function selectors,
    // performing symbolic execution, and more.
    let mut evm = VM::new(
        &contract_bytecode,
        &[],
        Address::default(),
        Address::default(),
        Address::default(),
        0,
        u128::MAX,
    )
    .with_hardfork(hardfork);

    // disassemble the contract's bytecode
    let assembly = disassemble(
        DisassemblerArgsBuilder::new()
            .target(encode_hex(&contract_bytecode))
            .hardfork(hardfork)
            .build()
            .expect("impossible case: failed to build disassembly arguments"),
    )
    .await
    .map_err(|e| Error::Eyre(eyre!("disassembling contract bytecode failed: {}", e)))?;

    // find all the function selectors in the bytecode
    let start_selectors_time = Instant::now();
    let selectors = find_function_selectors(&evm, &assembly);
    debug!("finding function selectors took {:?}", start_selectors_time.elapsed());

    // resolve selectors (if enabled)
    let resolved_selectors = match args.skip_resolving {
        true => HashMap::new(),
        false => resolve_selectors::<ResolvedFunction>(selectors.keys().cloned().collect()).await,
    };

    info!("performing symbolic execution on '{}'", args.target.truncate(64));

    let mut symbolic_execution_maps = HashMap::new();
    if selectors.is_empty() {
        warn!("discovered no function selectors in the bytecode.");
        let start_sym_exec_time = Instant::now();
        let (map, jumpdest_count) = evm
            .symbolic_exec(
                Instant::now()
                    .checked_add(Duration::from_millis(args.timeout))
                    .expect("invalid timeout"),
            )
            .map_err(|e| Error::Eyre(eyre!("symbolic execution failed: {}", e)))?;

        symbolic_execution_maps.insert("fallback".to_string(), map);
        debug!("symbolic execution (fallback) took {:?}", start_sym_exec_time.elapsed());
        debug!("'fallback' has {} unique branches", jumpdest_count);
    }

    let entries = selectors.clone();
    let overall_sym_exec_time = Instant::now();
    symbolic_execution_maps.extend(symbolic_exec_selectors(&evm, selectors, args.timeout));
    debug!("symbolic execution took {:?}", overall_sym_exec_time.elapsed());
    info!("symbolically executed {} selectors", symbolic_execution_maps.len());

    let start_analysis_time = Instant::now();
    let mut analyzed_functions = analyze_traces(
        symbolic_execution_maps,
        &evm,
        analyzer_type,
        args.skip_resolving,
        solidity_allocator,
    )
    .await?;
    // Hash-map iteration order must not determine generated storage names or which type hint wins.
    analyzed_functions.sort_by(|a, b| a.selector.cmp(&b.selector));

    debug!("analyzing symbolic execution results took {:?}", start_analysis_time.elapsed());
    info!("analyzed {} symbolic execution traces", analyzed_functions.len());

    // resolve event and error selectors
    if !args.skip_resolving {
        // resolve error selectors
        let start_error_resolving_time = Instant::now();
        let mut error_selectors: Vec<String> = analyzed_functions
            .iter()
            .flat_map(|f| f.errors.iter().map(|e| encode_hex_reduced(*e).replacen("0x", "", 1)))
            .collect();
        error_selectors.dedup();
        debug!("resolving {} error signatures", error_selectors.len());
        let resolved_errors: HashMap<String, ResolvedError> =
            resolve_selectors(error_selectors.clone())
                .await
                .into_iter()
                .map(|(k, mut potential_values)| {
                    // sort by score, take the highest
                    potential_values.sort_by(|a: &ResolvedError, b: &ResolvedError| {
                        let a_score = score_signature(&a.signature, None);
                        let b_score = score_signature(&b.signature, None);
                        b_score.cmp(&a_score)
                    });

                    (k, potential_values.remove(0))
                })
                .collect();
        debug!("resolving error signatures took {:?}", start_error_resolving_time.elapsed());
        info!(
            "resolved {} error signatures from {} selectors",
            resolved_errors.len(),
            error_selectors.len()
        );
        all_resolved_errors.extend(resolved_errors);

        // resolve event selectors
        let start_event_resolving_time = Instant::now();
        let mut event_selectors: Vec<String> = analyzed_functions
            .iter()
            .flat_map(|f| f.events.iter().map(|e| encode_hex_reduced(*e).replacen("0x", "", 1)))
            .collect();
        event_selectors.dedup();
        debug!("resolving {} event signatures", event_selectors.len());
        let resolved_events: HashMap<String, ResolvedLog> =
            resolve_selectors(event_selectors.clone())
                .await
                .into_iter()
                .map(|(k, mut potential_values)| {
                    // sort by score, take the highest
                    potential_values.sort_by(|a: &ResolvedLog, b: &ResolvedLog| {
                        let a_score = score_signature(&a.signature, None);
                        let b_score = score_signature(&b.signature, None);
                        b_score.cmp(&a_score)
                    });

                    (k, potential_values.remove(0))
                })
                .collect();
        debug!("resolving event signaturess took {:?}", start_event_resolving_time.elapsed());
        info!(
            "resolved {} event signatures from {} selectors",
            resolved_events.len(),
            event_selectors.len()
        );
        all_resolved_events.extend(resolved_events);
    }

    // match analyzed parameters with resolved signatures for each function
    analyzed_functions.iter_mut().for_each(|f| {
        let resolve_function_signatures =
            resolved_selectors.get(&f.selector).unwrap_or(&Vec::new()).to_owned();
        let matched_resolved_functions = match_parameters(resolve_function_signatures, f);
        debug!(
            "matched {} resolved functions for '{}'",
            matched_resolved_functions.len(),
            f.selector
        );

        if let Some(signature) = matched_resolved_functions.into_iter().next() {
            apply_resolved_signature(f, signature);
        }
        debug!(
            "using signature '{}' for '{}'",
            f.resolved_function.as_ref().map(|r| &r.signature).unwrap_or(&String::new()),
            f.selector
        );
    });

    // sort the analyzed functions into a deterministic order, so that repeated decompilation of
    // the same bytecode always produces identical output
    sort_analyzed_functions(&mut analyzed_functions);

    // get a new PostprocessorOrchestrator
    // note: this will do nothing if the include_solidity and include_yul flags are false
    let mut postprocessor = PostprocessOrchestrator::new(analyzer_type)?;
    postprocessor.prepare_storage(&mut analyzed_functions)?;
    let states = analyzed_functions
        .iter_mut()
        .filter_map(|f| {
            postprocessor.postprocess(f).map_err(|e| f.notices.push(e.to_string())).ok()
        })
        .collect::<Vec<_>>();

    let storage_slots = states
        .iter()
        .flat_map(|state| state.storage_root_slots.iter())
        .map(|(name, slot)| {
            let rendered = slot.render();
            (name.clone(), if rendered == "0" { "0x00".to_string() } else { rendered })
        })
        .collect::<HashMap<String, String>>();
    let transient_slots = states
        .iter()
        .flat_map(|state| state.transient_root_slots.iter())
        .map(|(name, slot)| {
            let rendered = slot.render();
            (name.clone(), if rendered == "0" { "0x00".to_string() } else { rendered })
        })
        .collect::<HashMap<String, String>>();
    let last_state = states.last();
    let mut storage_variables = states
        .iter()
        .flat_map(|state| state.storage_type_map.iter())
        .map(|(name, typ)| {
            (
                name.clone(),
                StorageVariable {
                    typ: typ.clone(),
                    slot: storage_slots.get(name).cloned(),
                    is_transient: false,
                    bit_offset: last_state
                        .and_then(|state| state.storage_bit_offsets.get(name).copied()),
                    packed_struct: last_state
                        .and_then(|state| state.storage_structs.get(name).cloned()),
                },
            )
        })
        .chain(states.iter().flat_map(|state| state.transient_type_map.iter()).map(
            |(name, typ)| {
                (
                    name.clone(),
                    StorageVariable {
                        typ: typ.clone(),
                        slot: transient_slots.get(name).cloned(),
                        is_transient: true,
                        bit_offset: None,
                        packed_struct: None,
                    },
                )
            },
        ))
        .collect::<HashMap<_, _>>();

    let start_canonical_time = Instant::now();
    canonical_recover_all(&contract_bytecode, hardfork, &entries, &mut analyzed_functions);
    debug!("canonical recovery and verification took {:?}", start_canonical_time.elapsed());
    let verification = analyzed_functions
        .iter()
        .map(|function| (function.selector.clone(), function.verification.clone()))
        .collect();

    semantic::recover_roles(&mut analyzed_functions, &mut storage_variables);
    typed_calls::recover_calls(&mut analyzed_functions, &storage_variables);

    // construct the abi for the given analyzed functions
    let mut abi = build_abi(&analyzed_functions, &all_resolved_errors, &all_resolved_events)?;
    if args.indexed_log_check && event_logs::recover_event_indexing(&mut abi, &args).await.is_err()
    {
        // Provider errors can contain credentials from the RPC URL.
        warn!("indexed log lookup failed; retaining inferred event layouts");
    }
    let abi_with_details = build_abi_with_details(&abi, &analyzed_functions)?;
    let mut source = build_source(
        &analyzed_functions,
        &all_resolved_errors,
        &all_resolved_events,
        &abi,
        &storage_variables,
        args.llm_postprocess,
        args.openrouter_api_key,
        args.model,
    )
    .await?;

    debug!("decompilation took {:?}", start_time.elapsed());

    if let (Some(source), Some(proxy)) = (&mut source, &proxy) {
        source.insert_str(0, &proxy.source_note());
    }

    let report = out::report::build_report(
        &analyzed_functions,
        &storage_variables,
        &abi,
        source.as_deref(),
        proxy.as_ref(),
    )?;
    Ok(DecompileResult { source, abi, abi_with_details, verification, proxy, report })
}

fn canonical_recover_all(
    bytecode: &[u8],
    hardfork: heimdall_vm::core::HardFork,
    entries: &HashMap<String, u128>,
    analyzed_functions: &mut [AnalyzedFunction],
) {
    let canonical = canonical::CanonicalAnalysis::new(bytecode, hardfork);
    analyzed_functions.par_iter_mut().for_each(|function| {
        if let Some(pc) = entries
            .get(&function.selector)
            .and_then(|pc| usize::try_from(*pc).ok())
            .or_else(|| function.fallback.then_some(0))
        {
            canonical.recover_function(function, pc);
        }
    });
}

fn symbolic_exec_selectors(
    evm: &VM,
    selectors: HashMap<String, u128>,
    timeout_ms: u64,
) -> Vec<(String, heimdall_vm::ext::exec::VMTrace)> {
    selectors
        .into_iter()
        .collect::<Vec<_>>()
        .into_par_iter()
        .map_init(
            || evm.clone(),
            |local_evm, (selector, entry_point)| {
                let start_sym_exec_time = Instant::now();
                local_evm.reset();
                match local_evm.symbolic_exec_selector(
                    &selector,
                    entry_point,
                    Instant::now()
                        .checked_add(Duration::from_millis(timeout_ms))
                        .expect("invalid timeout"),
                ) {
                    Ok((map, jumpdest_count)) => {
                        debug!(
                            "symbolically executed '{}' in {:?}",
                            selector,
                            start_sym_exec_time.elapsed()
                        );
                        debug!("'{}' has {} unique branches", selector, jumpdest_count);
                        Some((selector, map))
                    }
                    Err(e) => {
                        warn!("failed to symbolically execute '{}': {}", selector, e);
                        None
                    }
                }
            },
        )
        .flatten()
        .collect()
}

fn analyze_traces<'a>(
    symbolic_execution_maps: HashMap<String, heimdall_vm::ext::exec::VMTrace>,
    evm: &'a VM,
    analyzer_type: AnalyzerType,
    skip_resolving: bool,
    solidity_allocator: bool,
) -> futures::future::BoxFuture<'a, Result<Vec<AnalyzedFunction>, Error>> {
    Box::pin(async move {
        let handles = symbolic_execution_maps.into_iter().map(|(selector, trace_root)| {
            let mut evm_clone = evm.clone();
            tokio::spawn(async move {
                let mut analyzer = Analyzer::new(
                    analyzer_type,
                    skip_resolving,
                    AnalyzedFunction::new(&selector, selector == "fallback"),
                )
                .with_solidity_allocator(solidity_allocator);

                let mut analyzed_function = analyzer.analyze(trace_root).await?;

                if analyzed_function.is_constant() && !analyzed_function.fallback {
                    evm_clone.reset();
                    let x = evm_clone.call(&decode_hex(&selector).expect("invalid selector"), 0)?;

                    let returns_param_type = analyzed_function
                        .returns
                        .as_ref()
                        .map(|ret_type| to_type(&ret_type.without_location().to_string()))
                        .unwrap_or(DynSolType::Bytes);

                    let decoded = returns_param_type
                        .abi_decode(&x.returndata)
                        .map(|decoded| match decoded {
                            DynSolValue::String(s) => format!("\"{s}\""),
                            DynSolValue::Uint(x, _) => x.to_string(),
                            DynSolValue::Int(x, _) => x.to_string(),
                            DynSolValue::Address(addr) => addr.to_checksum(None),
                            token => format!("0x{token:?}"),
                        })
                        .unwrap_or_else(|_| encode_hex(&x.returndata));

                    analyzed_function.constant_value = Some(decoded);
                }

                Ok::<_, Error>(analyzed_function)
            })
        });
        futures::future::try_join_all(handles)
            .await
            .map_err(|e| Error::Eyre(eyre!("analysis task panicked: {e}")))?
            .into_iter()
            .collect::<Result<Vec<_>, Error>>()
    })
}

#[cfg(test)]
mod tests {
    use super::decompile;
    use crate::{DecompilerArgsBuilder, HardFork};

    #[tokio::test]
    async fn renders_a_checksummed_push32_address_constant() {
        let address: alloy::primitives::Address =
            "0x7a250d5630b4cf539739df2c5dacb4c659f2488d".parse().unwrap();
        let bytecode = format!(
            "60003560e01c631122334414601057005b7f{:0>64}5f5260205ff3",
            alloy::hex::encode(address),
        );
        let result = decompile(
            DecompilerArgsBuilder::new()
                .target(bytecode)
                .skip_resolving(true)
                .include_solidity(true)
                .build()
                .unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(result.report["constants"][0]["type"], "address");
        assert_eq!(result.report["constants"][0]["value"], address.to_checksum(None));
    }

    #[tokio::test]
    async fn reports_repeatable_verification_for_lifted_blocks() {
        // Store calldata[4] + 7 to slot 0.
        let args = DecompilerArgsBuilder::new()
            .target("60043560070160005500".to_owned())
            .hardfork(HardFork::Latest)
            .skip_resolving(true)
            .include_solidity(true)
            .build()
            .unwrap();
        let first = decompile(args.clone()).await.unwrap();
        let second = decompile(args).await.unwrap();
        let report = &first.verification["00000000"];
        assert_eq!(report.verified_blocks, 1);
        assert!(report.mismatches.is_empty());
        assert_eq!(report.inconclusive, 0);
        assert_eq!(first.verification, second.verification);
    }

    #[tokio::test]
    async fn decompiles_blob_and_block_environment_arithmetic() {
        let cases = [
            ("60056000490160015500", "store_a = blobhash(0) + 0x05;"),
            ("60056002490160015500", "store_a = blobhash(0x02) + 0x05;"),
            ("60054a0160015500", "store_a = block.blobbasefee + 0x05;"),
            ("60056000400160015500", "store_a = blockhash(0) + 0x05;"),
            ("6005480160015500", "store_a = block.basefee + 0x05;"),
        ];

        for (bytecode, expected) in cases {
            let args = DecompilerArgsBuilder::new()
                .target(bytecode.to_string())
                .hardfork(HardFork::Cancun)
                .skip_resolving(true)
                .include_solidity(true)
                .build()
                .unwrap();
            let source = decompile(args).await.unwrap().source.unwrap();
            assert!(source.contains(expected), "expected {expected} for {bytecode}:\n{source}");
        }
    }
}
