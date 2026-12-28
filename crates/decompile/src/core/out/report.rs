use alloy_json_abi::JsonAbi;
use hashbrown::HashMap;
use heimdall_vm::ext::exec::TraceTruncation;
use serde_json::{json, Value};

use super::source::{
    deduplicated_storage_aliases, function_source_lines, indent_source, replace_identifier,
    unique_getter, StorageVariable,
};
use crate::{
    core::{analyze::AnalyzerType, types::SolidityType, ProxyMetadata},
    interfaces::AnalyzedFunction,
};

fn truncation_value(truncation: &TraceTruncation) -> Value {
    match truncation {
        TraceTruncation::Timeout { pc } => {
            json!({"kind": "timeout", "pc": format!("{pc:#x}")})
        }
        TraceTruncation::StepError { pc, reason } => {
            json!({"kind": "step_error", "pc": format!("{pc:#x}"), "reason": reason})
        }
        TraceTruncation::Canonical { pc, reason } => {
            json!({"kind": "canonical", "pc": format!("{pc:#x}"), "reason": reason})
        }
        TraceTruncation::LoopCutoff { pc, jumpdest, heuristic } => {
            json!({"kind": "loop_cutoff", "pc": format!("{pc:#x}"), "jumpdest": format!("{jumpdest:#x}"), "reason": heuristic})
        }
    }
}

fn signature(function: &AnalyzedFunction) -> Option<String> {
    if function.fallback {
        return None;
    }
    if let Some(resolved) = &function.resolved_function {
        return Some(resolved.signature.clone());
    }
    let params = function
        .sorted_arguments()
        .iter()
        .map(|(_, arg)| {
            arg.potential_types()
                .first()
                .cloned()
                .unwrap_or(SolidityType::FixedBytes(32))
                .without_location()
                .to_string()
        })
        .collect::<Vec<_>>()
        .join(",");
    Some(format!("{}({params})", function.emitted_name()))
}

fn storage_width(ty: &SolidityType) -> Option<u16> {
    match ty.without_location() {
        SolidityType::Uint(width) | SolidityType::Int(width) => Some(width),
        SolidityType::Address => Some(160),
        SolidityType::Bool => Some(8),
        SolidityType::FixedBytes(size) => Some(u16::from(size) * 8),
        _ => None,
    }
}

pub(crate) fn build_report(
    functions: &[AnalyzedFunction],
    storage_variables: &HashMap<String, StorageVariable>,
    abi: &JsonAbi,
    source: Option<&str>,
    proxy: Option<&ProxyMetadata>,
) -> eyre::Result<Value> {
    let redundant_aliases = deduplicated_storage_aliases(storage_variables, functions);
    let mut renames = redundant_aliases.clone();
    let mut names = storage_variables.keys().collect::<Vec<_>>();
    names.sort_unstable();
    let storage = names
        .iter()
        .filter_map(|&name| {
            if redundant_aliases.contains_key(name) {
                return None;
            }
            let variable = &storage_variables[name];
            let name = match unique_getter(functions, storage_variables, name) {
                Some(getter) => {
                    let getter = getter.resolved_function.as_ref().map_or_else(
                        || format!("unresolved_{}", getter.selector),
                        |resolved| resolved.name.clone(),
                    );
                    renames.insert(name.clone(), getter.clone());
                    getter
                }
                None => name.clone(),
            };
            let fields = variable.packed_struct.as_ref().map(|(_, fields)| {
                fields
                    .iter()
                    .map(|field| {
                        json!({
                            "name": field.member(),
                            "slot_offset": field.slot,
                            "byte_offset": field.offset / 8,
                            "width": field.width,
                            "type": field.ty().to_string(),
                        })
                    })
                    .collect::<Vec<_>>()
            });
            Some(json!({
                "slot": variable.slot,
                "byte_offset": variable.slot.as_ref().map(|_| variable.bit_offset.unwrap_or(0) / 8),
                "width": storage_width(&variable.typ),
                "type": variable.typ.to_string(),
                "name": name,
                "is_transient": variable.is_transient,
                "fields": fields,
            }))
        })
        .collect::<Vec<_>>();
    let mut renames = renames.into_iter().collect::<Vec<_>>();
    renames.sort_unstable_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));

    let constants = functions
        .iter()
        .filter_map(|function| {
            if !function.is_constant() || function.maybe_getter_for.is_some() {
                return None;
            }
            Some(json!({
                "selector": format!("0x{}", function.selector),
                "name": function.resolved_function.as_ref().map_or_else(
                    || format!("unresolved_{}", function.selector),
                    |resolved| resolved.name.clone(),
                ),
                "type": function.returns.as_ref()?.without_location().to_string(),
                "value": function.constant_value.as_ref()?,
            }))
        })
        .collect::<Vec<_>>();
    let functions = functions.iter().map(|function| {
        let snippet = (function.analyzer_type != AnalyzerType::Abi).then(|| {
            let mut lines = function_source_lines(function);
            indent_source(&mut lines);
            let mut snippet = lines.join("\n").trim().to_owned();
            for (from, to) in &renames {
                snippet = replace_identifier(&snippet, from, to);
            }
            snippet
        });
        let mutability = if function.pure {
            "pure"
        } else if function.view {
            "view"
        } else if function.payable {
            "payable"
        } else {
            "nonpayable"
        };
        let status = if function.assembly_fallback {
            "fallback"
        } else if function.truncations.is_empty() {
            "complete"
        } else {
            "incomplete"
        };
        json!({
            "selector": (!function.fallback).then(|| format!("0x{}", function.selector)),
            "signature": signature(function),
            "mutability": mutability,
            "status": status,
            "truncations": function.truncations.iter().map(truncation_value).collect::<Vec<_>>(),
            "verification": function.verification,
            "source": snippet,
        })
    }).collect::<Vec<_>>();
    let abi = serde_json::to_value(abi)?;
    let entries = |kind| {
        abi.as_array()
            .into_iter()
            .flatten()
            .filter(|entry| entry["type"] == kind)
            .cloned()
            .collect::<Vec<_>>()
    };
    Ok(json!({
        "schema_version": 1,
        "proxy": proxy,
        "functions": functions,
        "storage": storage,
        "events": entries("event"),
        "errors": entries("error"),
        "constants": constants,
        "abi": abi,
        "source": source,
    }))
}
