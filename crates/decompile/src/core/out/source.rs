use hashbrown::HashMap;
use std::{collections::BTreeSet, str::FromStr, time::Instant};

use alloy::primitives::U256;
use alloy_json_abi::{JsonAbi, StateMutability};

use eyre::{OptionExt, Result};
use heimdall_common::{
    ether::signatures::{ResolvedError, ResolvedLog},
    resources::openrouter::{complete_chat_structured, AnnotatedContractResponse},
    utils::{hex::ToLowerHex, strings::encode_hex_reduced},
};

use tracing::debug;

use crate::{
    core::{
        analyze::AnalyzerType,
        ir::{BinaryOp, Expr, RenderTarget, Statement},
        postprocess::getter_type_matches,
        types::SolidityType,
    },
    interfaces::AnalyzedFunction,
    utils::constants::{
        DECOMPILED_SOURCE_HEADER_SOL, DECOMPILED_SOURCE_HEADER_YUL, LLM_POSTPROCESSING_PROMPT,
    },
};

/// Annotates the entire contract source code using an LLM with structured output.
async fn annotate_contract(source: &str, openrouter_api_key: &str, model: &str) -> Result<String> {
    let response: AnnotatedContractResponse = complete_chat_structured(
        &LLM_POSTPROCESSING_PROMPT.replace("{source}", source),
        openrouter_api_key,
        model,
        "annotated_contract",
    )
    .await
    .ok_or_eyre("failed to llm postprocess contract")?;

    Ok(response.source)
}

#[derive(Clone, Debug)]
pub(crate) struct StorageVariable {
    pub typ: SolidityType,
    pub slot: Option<String>,
    pub is_transient: bool,
    pub bit_offset: Option<u16>,
    pub packed_struct:
        Option<(String, Vec<crate::utils::postprocessors::packed_storage::LayoutField>)>,
}

pub(crate) async fn build_source(
    functions: &[AnalyzedFunction],
    all_resolved_errors: &HashMap<String, ResolvedError>,
    all_resolved_logs: &HashMap<String, ResolvedLog>,
    abi: &JsonAbi,
    storage_variables: &HashMap<String, StorageVariable>,
    llm_postprocess: bool,
    openrouter_api_key: String,
    model: String,
) -> Result<Option<String>> {
    // we can get the AnalyzerType from the first function, since they are all the same
    let analyzer_type = functions.first().map(|f| f.analyzer_type).unwrap_or(AnalyzerType::Yul);
    if analyzer_type == AnalyzerType::Abi {
        debug!("skipping source construction for due to {} analyzer type", analyzer_type);
        return Ok(None);
    }

    debug!("constructing {} source representation", analyzer_type);
    let mut source = Vec::new();
    let start_time = Instant::now();

    // write the header to the output file
    source.extend(get_source_header(&analyzer_type));

    if analyzer_type == AnalyzerType::Solidity {
        let interface_methods = functions
            .iter()
            .flat_map(|function| function.interface_methods.iter().copied())
            .collect::<BTreeSet<_>>();
        if !interface_methods.is_empty() {
            let interface = std::iter::once("interface IERC20 {".to_owned())
                .chain(interface_methods.into_iter().map(|method| method.declaration().to_owned()))
                .chain(["}".to_owned(), String::new()]);
            // Place declarations after the pragma and before the contract's NatSpec.
            source.splice(3..3, interface);
        }
        source.extend(get_constants(functions));
    }

    // add storage variables
    if analyzer_type == AnalyzerType::Solidity {
        source.extend(get_storage_variables(storage_variables, functions));
    }

    // add event and error declarations
    let declarations =
        get_event_and_error_declarations(functions, all_resolved_errors, all_resolved_logs, abi);
    if analyzer_type == AnalyzerType::Solidity {
        source.extend(declarations.iter().map(|declaration| declaration.line.clone()));

        let mut modifiers = functions
            .iter()
            .flat_map(|function| function.semantic_modifiers.iter())
            .collect::<Vec<_>>();
        modifiers.sort_unstable_by_key(|modifier| modifier.name);
        modifiers.dedup_by_key(|modifier| modifier.name);
        for modifier in modifiers {
            source.push(String::new());
            source.push(format!("modifier {}() {{", modifier.name));
            source.extend(
                modifier.before.iter().flat_map(|stmt| stmt.render_lines(RenderTarget::Solidity)),
            );
            source.push("_;".to_owned());
            source.extend(
                modifier.after.iter().flat_map(|stmt| stmt.render_lines(RenderTarget::Solidity)),
            );
            source.push("}".to_owned());
        }

        // add the fallback function, if it exists
        if let Some(fallback) = functions.iter().find(|f| f.fallback) {
            source.push(String::from("fallback() external payable {"));
            source.extend(
                fallback
                    .notices
                    .iter()
                    .filter(|notice| notice.starts_with("Incomplete decompilation:"))
                    .map(|notice| format!("// {notice}")),
            );
            source.extend(fallback.logic.clone());
            source.extend(vec![String::from("}"), String::from("")]);
        }
    }

    // add functions
    for f in functions.iter().filter(|f| {
        let collapsible_getter = is_collapsible_getter(f, functions, storage_variables);
        let standalone_constant = f.is_constant() && f.maybe_getter_for.is_none();
        !f.fallback &&
            (analyzer_type == AnalyzerType::Yul || (!collapsible_getter && !standalone_constant))
    }) {
        source.extend(function_source_lines(f));
    }

    if analyzer_type == AnalyzerType::Yul {
        // add the fallback function, if it exists
        if let Some(fallback) = functions.iter().find(|f| f.fallback) {
            source.push("default {".to_string());
            source.extend(fallback.logic.clone());
            source.push("}".to_string());
        } else {
            source.push("default { revert(0, 0) }".to_string());
        }
    }

    // add missing closing brackets
    let imbalance = get_indentation_imbalance(&source);
    source.extend(vec!["}".to_string(); imbalance as usize]);

    // indent and combine source
    indent_source(&mut source);
    let mut source = source.join("\n");

    // replace all custom event and error declarations with their resolved names
    declarations.iter().for_each(|declaration| {
        source = source.replace(&declaration.unresolved_name, &declaration.name);
    });

    // replace all storage variables w/ getters (and deduplicated slot aliases) w/ their resolved names
    let mut storage_renames: Vec<(String, String)> = functions
        .iter()
        .filter(|function| is_collapsible_getter(function, functions, storage_variables))
        .map(|f| {
            let getter_for_storage_variable =
                f.maybe_getter_for.as_ref().expect("impossible").clone();
            let resolved_name = f
                .resolved_function
                .as_ref()
                .map(|x| x.name.clone())
                .unwrap_or_else(|| format!("unresolved_{}", f.selector));
            (getter_for_storage_variable, resolved_name)
        })
        .collect();
    storage_renames.extend(deduplicated_storage_aliases(storage_variables, functions));
    storage_renames.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));
    for (old_name, new_name) in storage_renames {
        source = replace_identifier(&source, &old_name, &new_name);
    }

    // Preserve fallback warnings and exact instruction listings through rendering.
    if llm_postprocess && !functions.iter().any(|function| function.assembly_fallback) {
        let postprocess_start = Instant::now();
        debug!("llm postprocessing entire contract source");

        match annotate_contract(&source, &openrouter_api_key, &model).await {
            Ok(annotated_source) => {
                debug!("llm postprocessing contract took {:?}", postprocess_start.elapsed());
                source = annotated_source;
            }
            Err(e) => {
                debug!("llm postprocessing contract failed: {:?}", e);
            }
        }
    }

    debug!("constructing {} source took {:?}", analyzer_type, start_time.elapsed());

    Ok(Some(source))
}

/// Helper function which returns the header for the decompiled source code.
fn get_source_header(analyzer_type: &AnalyzerType) -> Vec<String> {
    match analyzer_type {
        AnalyzerType::Solidity => DECOMPILED_SOURCE_HEADER_SOL
            .replace("{}", env!("CARGO_PKG_VERSION"))
            .split('\n')
            .map(|x| x.to_string())
            .collect(),
        AnalyzerType::Yul => DECOMPILED_SOURCE_HEADER_YUL
            .replace("{}", env!("CARGO_PKG_VERSION"))
            .split('\n')
            .map(|x| x.to_string())
            .collect(),
        _ => vec![],
    }
}

pub(super) fn function_source_lines(function: &AnalyzedFunction) -> Vec<String> {
    let mut source = if function.fallback {
        let header = match function.analyzer_type {
            AnalyzerType::Yul => "default {",
            _ => "fallback() external payable {",
        };
        vec![header.to_string()]
    } else {
        get_function_header(function)
    };
    source.extend(function.logic.iter().cloned());
    if function.analyzer_type == AnalyzerType::Solidity {
        source.extend(
            function
                .truncations
                .iter()
                .map(|truncation| format!("// WARNING: incomplete decompilation ({truncation})")),
        );
    }
    source.push("}".to_string());
    let imbalance = get_indentation_imbalance(&source);
    source.extend(vec!["}".to_string(); imbalance as usize]);
    source
}

/// Helper function which will get the function header/signature for a given [`AnalyzedFunction`].
fn get_function_header(f: &AnalyzedFunction) -> Vec<String> {
    // determine the state mutability of the function
    let state_mutability = match f.pure {
        true => StateMutability::Pure,
        false => match f.view {
            true => StateMutability::View,
            false => match f.payable {
                true => StateMutability::Payable,
                false => StateMutability::NonPayable,
            },
        },
    };

    // build function modifiers
    let mut function_modifiers = vec!["public".to_string()];
    if let Some(state_mutability) = state_mutability.as_str() {
        function_modifiers.push(state_mutability.to_owned());
    }
    function_modifiers.extend(f.semantic_modifiers.iter().map(|modifier| modifier.name.to_owned()));
    if let Some(returns) = f.returns.as_ref() {
        function_modifiers.push(format!("returns ({returns})"));
    }

    // determine the name of the function
    let function_name = f.emitted_name();

    let function_signature = match f.resolved_function {
        Some(ref sig) => format!(
            "{}({}) {}",
            function_name,
            sig.inputs()
                .iter()
                .enumerate()
                .map(|(i, arg)| {
                    format!(
                        "{} arg{i}",
                        SolidityType::parse(&arg.to_string()).as_public_parameter()
                    )
                })
                .collect::<Vec<String>>()
                .join(", "),
            function_modifiers.join(" ")
        ),
        None => format!(
            "{}({}) {}",
            function_name,
            f.sorted_arguments()
                .iter()
                .enumerate()
                .map(|(i, (_, arg))| {
                    format!(
                        "{} arg{i}",
                        arg.potential_types()
                            .first()
                            .cloned()
                            .unwrap_or(SolidityType::FixedBytes(32))
                            .as_public_parameter()
                    )
                })
                .collect::<Vec<String>>()
                .join(", "),
            function_modifiers.join(" ")
        ),
    };

    match f.analyzer_type {
        AnalyzerType::Solidity => {
            let mut output = vec![
                String::new(),
                format!("/// @custom:selector    0x{}", f.selector),
                format!("/// @custom:signature   {function_signature}"),
            ];
            output
                .extend(f.notices.iter().map(|notice| format!("/// @notice             {notice}")));
            output.extend(f.sorted_arguments().iter().map(|(i, arg)| {
                let potential_types =
                    arg.potential_types().iter().map(ToString::to_string).collect::<Vec<_>>();
                format!("/// @param              arg{i} {potential_types:?}")
            }));
            output.push(format!("function {function_signature} {{"));

            output
        }
        AnalyzerType::Yul => {
            let mut output = vec![
                String::new(),
                format!("/*"),
                format!(" * @custom:signature    {function_signature}"),
            ];
            output
                .extend(f.notices.iter().map(|notice| format!(" * @notice             {notice}")));
            output.extend(f.sorted_arguments().iter().map(|(i, arg)| {
                let potential_types =
                    arg.potential_types().iter().map(ToString::to_string).collect::<Vec<_>>();
                format!(" * @param                arg{i} {potential_types:?}")
            }));
            output.extend(vec![" */".to_string(), format!("case 0x{} {{", f.selector)]);

            output
        }
        _ => vec![],
    }
}

pub(super) fn unique_getter<'a>(
    functions: &'a [AnalyzedFunction],
    storage_variables: &HashMap<String, StorageVariable>,
    storage_name: &str,
) -> Option<&'a AnalyzedFunction> {
    let storage_type = &storage_variables.get(storage_name)?.typ;
    let mut matches = functions.iter().filter(|function| {
        function.maybe_getter_for.as_deref() == Some(storage_name) &&
            getter_type_matches(function, storage_type)
    });
    let getter = matches.next()?;
    matches.next().is_none().then_some(getter)
}

fn is_collapsible_getter(
    function: &AnalyzedFunction,
    functions: &[AnalyzedFunction],
    storage_variables: &HashMap<String, StorageVariable>,
) -> bool {
    function.maybe_getter_for.as_ref().is_some_and(|name| {
        unique_getter(functions, storage_variables, name)
            .is_some_and(|getter| getter.selector == function.selector)
    })
}

/// Helper function which will write constant variables to the source code.
fn get_constants(functions: &[AnalyzedFunction]) -> Vec<String> {
    let mut output: Vec<String> = functions
        .iter()
        .filter_map(|f| {
            if f.is_constant() && f.maybe_getter_for.is_none() {
                Some(format!(
                    "{} public constant {} = {};",
                    f.returns
                        .as_ref()
                        .map(SolidityType::without_location)
                        .unwrap_or(SolidityType::Bytes),
                    f.resolved_function
                        .as_ref()
                        .map(|x| x.name.clone())
                        .unwrap_or_else(|| format!("unresolved_{}", f.selector)),
                    f.constant_value.as_deref().unwrap_or("0x")
                ))
            } else {
                None
            }
        })
        .collect();
    if !output.is_empty() {
        output.push("".to_string());
    }
    output
}

fn is_scalar_storage_type(ty: &SolidityType) -> bool {
    !matches!(ty.without_location(), SolidityType::Mapping { .. } | SolidityType::Array { .. })
}

fn is_compatible_scalar_alias(alias_ty: &SolidityType, canonical_ty: &SolidityType) -> bool {
    let alias = alias_ty.without_location();
    let canonical = canonical_ty.without_location();
    if !is_scalar_storage_type(&alias) || !is_scalar_storage_type(&canonical) {
        return false;
    }
    alias == canonical || matches!(alias, SolidityType::FixedBytes(32) | SolidityType::Unknown)
}

/// Maps redundant non-getter `store_*` variables to the resolved name of a unique collapsed
/// public getter sharing the exact same physical storage slot and a compatible scalar type.
pub(super) fn deduplicated_storage_aliases(
    storage_variables: &HashMap<String, StorageVariable>,
    functions: &[AnalyzedFunction],
) -> HashMap<String, String> {
    let mut getters_by_slot: HashMap<&str, Vec<(&str, &SolidityType, String)>> = HashMap::new();
    for (name, variable) in storage_variables {
        if variable.bit_offset.is_some() {
            continue;
        }
        let Some(slot) = variable.slot.as_deref().filter(|slot| *slot != "unknown") else {
            continue;
        };
        if let Some(getter) = unique_getter(functions, storage_variables, name) {
            let resolved_name = getter
                .resolved_function
                .as_ref()
                .map(|x| x.name.clone())
                .unwrap_or_else(|| format!("unresolved_{}", getter.selector));
            getters_by_slot.entry(slot).or_default().push((name, &variable.typ, resolved_name));
        }
    }

    let mut aliases = HashMap::new();
    for (name, variable) in storage_variables {
        if variable.bit_offset.is_some() ||
            !name.starts_with("store_") ||
            unique_getter(functions, storage_variables, name).is_some()
        {
            continue;
        }
        let Some(slot) = variable.slot.as_deref().filter(|slot| *slot != "unknown") else {
            continue;
        };
        let Some(candidates) = getters_by_slot.get(slot) else {
            continue;
        };
        if candidates.len() != 1 {
            continue;
        }
        let (canonical_name, canonical_ty, resolved_name) = &candidates[0];
        if *canonical_name != name.as_str() &&
            is_compatible_scalar_alias(&variable.typ, canonical_ty)
        {
            aliases.insert(name.clone(), resolved_name.clone());
        }
    }
    aliases
}

fn is_ident_char(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

pub(super) fn replace_identifier(source: &str, from: &str, to: &str) -> String {
    if from.is_empty() || from == to {
        return source.to_string();
    }
    let bytes = source.as_bytes();
    let mut result = String::with_capacity(source.len());
    let mut cursor = 0;
    while let Some(offset) = source[cursor..].find(from) {
        let start = cursor + offset;
        let end = start + from.len();
        let left_ok = start == 0 || !is_ident_char(bytes[start - 1]);
        let right_ok = end == bytes.len() || !is_ident_char(bytes[end]);
        if left_ok && right_ok {
            result.push_str(&source[cursor..start]);
            result.push_str(to);
        } else {
            result.push_str(&source[cursor..end]);
        }
        cursor = end;
    }
    result.push_str(&source[cursor..]);
    result
}

/// Helper function which will write the storage variable declarations for the decompiled source
/// code.
fn get_storage_variables(
    storage_variables: &HashMap<String, StorageVariable>,
    functions: &[AnalyzedFunction],
) -> Vec<String> {
    let aliases = deduplicated_storage_aliases(storage_variables, functions);
    let mut declarations = storage_variables
        .iter()
        .filter(|(name, _)| !aliases.contains_key(*name))
        .map(|(name, variable)| {
            let typ = &variable.typ;
            let slot = variable.slot.as_deref().unwrap_or("unknown");
            let slot_kind = if variable.is_transient { "transient" } else { "storage" };
            let offset = variable
                .bit_offset
                .map(|offset| format!(", byte offset: {}", offset / 8))
                .unwrap_or_default();

            if let Some(f) = unique_getter(functions, storage_variables, name) {
                let name = f
                    .resolved_function
                    .as_ref()
                    .map(|x| x.name.clone())
                    .unwrap_or_else(|| format!("unresolved_{}", f.selector));

                // TODO: for public getters, we can use `eth_getStorageAt` to get the value
                return (
                    typ.is_mapping(),
                    U256::from_str(slot).ok(),
                    variable.bit_offset,
                    format!("{typ} public {name}; // {slot_kind} slot: {slot}{offset}"),
                );
            }

            (
                typ.is_mapping(),
                U256::from_str(slot).ok(),
                variable.bit_offset,
                format!("{typ} {name}; // {slot_kind} slot: {slot}{offset}"),
            )
        })
        .collect::<Vec<_>>();
    declarations.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.unwrap_or(U256::MAX).cmp(&b.1.unwrap_or(U256::MAX)))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
    });

    let first_mapping = declarations.iter().position(|(mapping, ..)| *mapping);
    let mut output = Vec::new();
    let mut structs = storage_variables
        .values()
        .filter_map(|variable| variable.packed_struct.as_ref())
        .collect::<Vec<_>>();
    structs.sort_unstable_by_key(|(name, _)| name);
    for (name, fields) in structs {
        output.push(format!("struct {name} {{"));
        let mut position = 0;
        for field in fields {
            let start = field.slot * 256 + field.offset;
            while position < start {
                let padding = (start - position).min(256 - position % 256);
                output.push(format!("uint{padding} _padding_{};", position / 8));
                position += padding;
            }
            output.push(format!(
                "{} {}; // slot offset: {}, byte offset: {}",
                field.ty(),
                field.member(),
                field.slot,
                field.offset / 8
            ));
            position = start + field.width;
        }
        output.push("}".to_string());
        output.push(String::new());
    }
    for (index, (_, _, _, declaration)) in declarations.into_iter().enumerate() {
        if first_mapping == Some(index) && index > 0 {
            output.push(String::new());
        }
        output.push(declaration);
    }
    if !output.is_empty() {
        output.push(String::new());
    }
    output
}

/// A single event or custom error declaration emitted in the decompiled source code.
struct Declaration {
    /// the name the declaration is emitted with before resolution, i.e. `Event_ddf252ad`
    unresolved_name: String,
    /// the name the declaration is emitted with, i.e. `Transfer`
    name: String,
    /// the full declaration line, i.e. `event Transfer(address, address);`
    line: String,
}

fn event_argument_type(expr: &Expr, function: &AnalyzedFunction) -> SolidityType {
    match expr {
        Expr::Identifier(name)
            if matches!(name.as_str(), "msg.sender" | "tx.origin" | "address(this)") =>
        {
            SolidityType::Address
        }
        Expr::Identifier(name) => name
            .strip_prefix("arg")
            .and_then(|index| index.parse::<usize>().ok())
            .and_then(|index| function.arguments.get(&index))
            .and_then(|argument| argument.potential_types().first().cloned())
            .unwrap_or(SolidityType::FixedBytes(32)),
        Expr::Cast { ty, .. } => ty.without_location(),
        Expr::Bool(_) => SolidityType::Bool,
        Expr::Literal(_) => SolidityType::Uint(256),
        Expr::StringLiteral(_) => SolidityType::String,
        Expr::Binary {
            op:
                BinaryOp::LogicalAnd |
                BinaryOp::Lt |
                BinaryOp::Le |
                BinaryOp::Gt |
                BinaryOp::Ge |
                BinaryOp::Eq |
                BinaryOp::Ne,
            ..
        } => SolidityType::Bool,
        Expr::Binary { .. } => SolidityType::Uint(256),
        _ => SolidityType::FixedBytes(32),
    }
}

fn find_event_observation<'a>(
    statements: &'a [Statement],
    event_name: &str,
) -> Option<(&'a [Expr], usize)> {
    statements.iter().find_map(|statement| match statement {
        Statement::Emit { event, args, indexed_args, .. } if event == event_name => {
            Some((args.as_slice(), *indexed_args))
        }
        Statement::IfElse { then_body, else_body, .. } => {
            find_event_observation(then_body, event_name)
                .or_else(|| find_event_observation(else_body, event_name))
        }
        _ => None,
    })
}

fn observed_event(
    functions: &[AnalyzedFunction],
    event_name: &str,
) -> Option<(Vec<SolidityType>, usize)> {
    functions.iter().find_map(|function| {
        find_event_observation(&function.statements, event_name).map(|(args, indexed)| {
            (args.iter().map(|arg| event_argument_type(arg, function)).collect(), indexed)
        })
    })
}

fn short_selector(value: U256) -> String {
    let padded = format!("{value:064x}");
    padded[padded.len() - 8..].to_string()
}

/// Helper function which will get the event and error declarations for the decompiled source code,
/// deduplicated by their unresolved name and sorted for deterministic output.
fn get_event_and_error_declarations(
    functions: &[AnalyzedFunction],
    all_resolved_errors: &HashMap<String, ResolvedError>,
    all_resolved_logs: &HashMap<String, ResolvedLog>,
    abi: &JsonAbi,
) -> Vec<Declaration> {
    let mut declarations = HashMap::new();

    // add event declarations
    let all_events =
        functions.iter().flat_map(|f| f.events.iter().copied()).collect::<BTreeSet<_>>();
    all_events.iter().for_each(|event_selector| {
        let unresolved_name = format!(
            "Event_{}",
            event_selector.to_lower_hex().replacen("0x", "", 1).get(0..8).unwrap_or("00000000")
        );
        let observation = observed_event(functions, &unresolved_name);

        // determine the name of the event
        let (name, inputs) = match all_resolved_logs
            .get(&encode_hex_reduced(*event_selector).replacen("0x", "", 1))
        {
            Some(event) => {
                let indexed = abi.events.get(&event.name).and_then(|events| {
                    events.iter().find(|candidate| candidate.signature() == event.signature)
                });
                let inputs = event
                    .inputs()
                    .iter()
                    .enumerate()
                    .map(|(index, ty)| {
                        if indexed.is_some_and(|event| event.inputs[index].indexed) {
                            format!("{ty} indexed")
                        } else {
                            ty.to_string()
                        }
                    })
                    .collect();
                (event.name.clone(), inputs)
            }
            None => {
                let inputs: Vec<String> = observation
                    .as_ref()
                    .map(|(types, indexed)| {
                        types
                            .iter()
                            .enumerate()
                            .map(|(index, ty)| {
                                format!("{ty}{}", if index < *indexed { " indexed" } else { "" })
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                (unresolved_name.clone(), inputs)
            }
        };

        declarations.insert(
            unresolved_name.clone(),
            Declaration {
                unresolved_name,
                line: format!("event {name}({});", inputs.join(", ")),
                name,
            },
        );
    });

    // add error declarations
    let all_errors =
        functions.iter().flat_map(|f| f.errors.iter().copied()).collect::<BTreeSet<_>>();
    all_errors.iter().for_each(|error_selector| {
        let unresolved_name = format!("CustomError_{}", short_selector(*error_selector));

        // determine the name of the error
        let (name, inputs) = match all_resolved_errors
            .get(&encode_hex_reduced(*error_selector).replacen("0x", "", 1))
        {
            Some(error) => {
                (error.name.clone(), error.inputs().iter().map(|i| i.to_string()).collect())
            }
            None => (unresolved_name.clone(), vec![]),
        };

        declarations.insert(
            unresolved_name.clone(),
            Declaration {
                unresolved_name,
                line: format!("error {name}({});", inputs.join(", ")),
                name,
            },
        );
    });

    // sort the declarations, so that the generated output is deterministic
    let mut declarations = declarations.into_values().collect::<Vec<_>>();
    declarations.sort_unstable_by(|a, b| a.line.cmp(&b.line));
    declarations
}

/// Helper function which will indent the source code.
pub(super) fn indent_source(source: &mut [String]) {
    let mut indentation_level = 0;
    for line in source.iter_mut() {
        if line.trim().starts_with('}') {
            indentation_level -= 1;
        }

        let mut new_line = String::new();
        for _ in 0..indentation_level {
            new_line.push_str("    ");
        }
        new_line.push_str(line.trim_start());
        *line = new_line;

        if line.trim().ends_with('{') && !line.trim_start().starts_with("//") {
            indentation_level += 1;
        }
    }
}

/// Helper function which returns the imbalance of the source code's indentation. For example, if we
/// are missing 3 closing brackets, this function will return 3.
fn get_indentation_imbalance(source: &[String]) -> i32 {
    let mut indentation_level = 0;
    for line in source.iter() {
        if line.trim().starts_with('}') {
            indentation_level -= 1;
        }
        if line.trim().ends_with('{') && !line.trim_start().starts_with("//") {
            indentation_level += 1;
        }
    }

    indentation_level
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interfaces::sort_analyzed_functions;
    use heimdall_common::ether::signatures::ResolvedFunction;

    /// Builds a function with a distinguishable body, so we can assert that bodies stay attached
    /// to their headers when functions are reordered.
    fn analyzed_function(
        selector: &str,
        resolved: Option<(&str, &str)>,
        analyzer_type: AnalyzerType,
    ) -> AnalyzedFunction {
        let mut function = AnalyzedFunction::new(selector, false);
        function.analyzer_type = analyzer_type;
        function.logic = vec![format!("return {selector};")];
        function.pure = false;
        function.view = false;
        function.payable = false;
        function.resolved_function = resolved.map(|(name, signature)| ResolvedFunction {
            name: name.to_string(),
            signature: signature.to_string(),
            inputs: vec![],
            decoded_inputs: None,
        });
        function
    }

    fn fixture(analyzer_type: AnalyzerType) -> Vec<AnalyzedFunction> {
        let mut transfer = analyzed_function(
            "a9059cbb",
            Some(("transfer", "transfer(address,uint256)")),
            analyzer_type,
        );
        transfer.events = BTreeSet::from([U256::from(1), U256::from(2)]);
        let mut approve = analyzed_function(
            "095ea7b3",
            Some(("approve", "approve(address,uint256)")),
            analyzer_type,
        );
        approve.errors = BTreeSet::from([U256::from(3), U256::from(4)]);
        let mut fallback = analyzed_function("00000000", None, analyzer_type);
        fallback.fallback = true;

        vec![
            transfer,
            approve,
            analyzed_function("18160ddd", Some(("totalSupply", "totalSupply()")), analyzer_type),
            analyzed_function("deadbeef", None, analyzer_type),
            analyzed_function("00c0ffee", None, analyzer_type),
            fallback,
        ]
    }

    fn permutations(functions: &[AnalyzedFunction]) -> Vec<Vec<AnalyzedFunction>> {
        let reversed = functions.iter().rev().cloned().collect::<Vec<_>>();
        let mut rotated = functions.to_vec();
        rotated.rotate_left(3);
        vec![functions.to_vec(), reversed, rotated]
    }

    async fn build(functions: &[AnalyzedFunction]) -> String {
        build_source(
            functions,
            &HashMap::new(),
            &HashMap::new(),
            &JsonAbi::new(),
            &HashMap::new(),
            false,
            String::new(),
            String::new(),
        )
        .await
        .expect("failed to build source")
        .expect("source is empty")
    }

    /// Returns the emitted function names, in the order they appear in the source.
    fn emitted_names(source: &str) -> Vec<String> {
        source
            .lines()
            .filter_map(|line| {
                line.trim()
                    .strip_prefix("function ")
                    .or_else(|| line.trim().strip_prefix("* @custom:signature    "))
            })
            .map(|signature| {
                signature.split('(').next().expect("signature is empty").trim().to_string()
            })
            .collect()
    }

    #[tokio::test]
    async fn solidity_functions_are_sorted_alphabetically() {
        let mut sources = Vec::new();
        for mut functions in permutations(&fixture(AnalyzerType::Solidity)) {
            sort_analyzed_functions(&mut functions);
            sources.push(build(&functions).await);
        }

        // repeated generation from any insertion order is byte-identical
        assert!(sources.windows(2).all(|window| window[0] == window[1]));

        let source = &sources[0];
        let names = emitted_names(source);
        assert_eq!(
            names,
            vec![
                "approve",
                "totalSupply",
                "transfer",
                "Unresolved_00c0ffee",
                "Unresolved_deadbeef",
            ]
        );

        // function bodies remain attached to their headers
        let lines = source.lines().map(|line| line.trim()).collect::<Vec<_>>();
        for (name, selector) in [
            ("approve", "095ea7b3"),
            ("totalSupply", "18160ddd"),
            ("transfer", "a9059cbb"),
            ("Unresolved_00c0ffee", "00c0ffee"),
            ("Unresolved_deadbeef", "deadbeef"),
        ] {
            let header = lines
                .iter()
                .position(|line| line.starts_with(&format!("function {name}(")))
                .unwrap_or_else(|| panic!("missing function {name}"));
            assert_eq!(lines[header + 1], format!("return {selector};"));
        }

        // the fallback function is still emitted as a fallback
        let fallback = lines
            .iter()
            .position(|line| *line == "fallback() external payable {")
            .expect("missing fallback");
        assert_eq!(lines[fallback + 1], "return 00000000;");
    }

    #[tokio::test]
    async fn yul_cases_are_sorted_alphabetically() {
        let mut sources = Vec::new();
        for mut functions in permutations(&fixture(AnalyzerType::Yul)) {
            sort_analyzed_functions(&mut functions);
            sources.push(build(&functions).await);
        }

        assert!(sources.windows(2).all(|window| window[0] == window[1]));

        // the yul header declares helper functions of its own, so only the trailing signatures
        // belong to the decompiled contract
        let source = &sources[0];
        let names = emitted_names(source);
        assert_eq!(
            names[names.len() - 5..],
            ["approve", "totalSupply", "transfer", "Unresolved_00c0ffee", "Unresolved_deadbeef"]
        );

        let lines = source.lines().map(|line| line.trim()).collect::<Vec<_>>();
        let cases =
            lines.iter().filter(|line| line.starts_with("case 0x")).copied().collect::<Vec<_>>();
        assert_eq!(
            cases,
            vec![
                "case 0x095ea7b3 {",
                "case 0x18160ddd {",
                "case 0xa9059cbb {",
                "case 0x00c0ffee {",
                "case 0xdeadbeef {",
            ]
        );

        // the fallback function is still emitted as the default case
        let fallback = lines.iter().position(|line| *line == "default {").expect("missing default");
        assert_eq!(lines[fallback + 1], "return 00000000;");
    }

    #[tokio::test]
    async fn overloads_are_sorted_by_signature() {
        let mut functions = vec![
            analyzed_function(
                "a9059cbb",
                Some(("transfer", "transfer(address,uint256)")),
                AnalyzerType::Solidity,
            ),
            analyzed_function(
                "1a695230",
                Some(("transfer", "transfer(address)")),
                AnalyzerType::Solidity,
            ),
        ];
        sort_analyzed_functions(&mut functions);
        assert_eq!(
            functions.iter().map(|f| f.selector.clone()).collect::<Vec<_>>(),
            vec!["1a695230", "a9059cbb"]
        );
    }

    #[test]
    fn names_are_sorted_case_insensitively() {
        let mut functions = vec![
            analyzed_function("00000001", Some(("Beta", "Beta()")), AnalyzerType::Solidity),
            analyzed_function("00000002", Some(("alpha", "alpha()")), AnalyzerType::Solidity),
            analyzed_function(
                "00000003",
                Some(("Transfer", "Transfer(address)")),
                AnalyzerType::Solidity,
            ),
            analyzed_function(
                "00000004",
                Some(("transfer", "transfer(address,uint256)")),
                AnalyzerType::Solidity,
            ),
        ];
        sort_analyzed_functions(&mut functions);

        // names which only differ in case are tie-broken by their resolved signature
        assert_eq!(
            functions.iter().map(|f| f.emitted_name()).collect::<Vec<_>>(),
            vec!["alpha", "Beta", "Transfer", "transfer"]
        );
    }

    #[test]
    fn event_and_error_declarations_are_sorted() {
        let mut function = AnalyzedFunction::new("a9059cbb", false);
        function.events = BTreeSet::from([U256::from(0xbb) << 248, U256::from(0xaa) << 248]);
        function.errors = BTreeSet::from([U256::from(0xdd000000u64), U256::from(0xcc000000u64)]);

        let declarations = get_event_and_error_declarations(
            &[function],
            &HashMap::new(),
            &HashMap::new(),
            &JsonAbi::new(),
        );
        assert_eq!(
            declarations.iter().map(|d| d.line.clone()).collect::<Vec<_>>(),
            vec![
                "error CustomError_cc000000();",
                "error CustomError_dd000000();",
                "event Event_aa000000();",
                "event Event_bb000000();",
            ]
        );
    }

    #[test]
    fn declarations_are_deduplicated_by_unresolved_name() {
        let mut first = AnalyzedFunction::new("a9059cbb", false);
        first.errors = BTreeSet::from([U256::from(0x11), U256::from(0x22)]);
        let mut second = AnalyzedFunction::new("095ea7b3", false);
        second.errors = BTreeSet::from([U256::from(0x11)]);

        let declarations = get_event_and_error_declarations(
            &[first, second],
            &HashMap::new(),
            &HashMap::new(),
            &JsonAbi::new(),
        );
        assert_eq!(
            declarations.iter().map(|d| d.line.clone()).collect::<Vec<_>>(),
            vec!["error CustomError_00000011();", "error CustomError_00000022();"]
        );
    }

    #[test]
    fn duplicate_getters_are_not_collapsed() {
        let mut first = AnalyzedFunction::new("00000001", false);
        first.maybe_getter_for = Some("store_a".to_string());
        first.returns = Some(SolidityType::Uint(256));
        let mut second = AnalyzedFunction::new("00000002", false);
        second.maybe_getter_for = Some("store_a".to_string());
        second.returns = Some(SolidityType::Uint(256));
        let variables = HashMap::from([(
            "store_a".to_string(),
            StorageVariable {
                typ: SolidityType::Uint(256),
                slot: Some("0x00".to_string()),
                is_transient: false,
                bit_offset: None,
                packed_struct: None,
            },
        )]);
        assert!(unique_getter(&[first, second], &variables, "store_a").is_none());
    }

    #[test]
    fn incompatible_alias_is_not_collapsed_with_canonical_getter() {
        let mut canonical = AnalyzedFunction::new("00000001", false);
        canonical.maybe_getter_for = Some("store_a".to_string());
        canonical.returns = Some(SolidityType::Uint(256));
        let mut alias = AnalyzedFunction::new("00000002", false);
        alias.maybe_getter_for = Some("store_a".to_string());
        alias.returns = Some(SolidityType::Address);
        let functions = vec![canonical, alias];
        let variables = HashMap::from([(
            "store_a".to_string(),
            StorageVariable {
                typ: SolidityType::Uint(256),
                slot: Some("0x00".to_string()),
                is_transient: false,
                bit_offset: None,
                packed_struct: None,
            },
        )]);
        assert!(is_collapsible_getter(&functions[0], &functions, &variables));
        assert!(!is_collapsible_getter(&functions[1], &functions, &variables));
    }

    #[test]
    fn storage_declarations_include_base_slots() {
        let variables = HashMap::from([
            (
                "storage_map_a".to_string(),
                StorageVariable {
                    typ: SolidityType::Mapping {
                        key: Box::new(SolidityType::Address),
                        value: Box::new(SolidityType::Uint(256)),
                    },
                    slot: Some("0x03".to_string()),
                    is_transient: false,
                    bit_offset: None,
                    packed_struct: None,
                },
            ),
            (
                "store_b".to_string(),
                StorageVariable {
                    typ: SolidityType::String,
                    slot: Some("0x00".to_string()),
                    is_transient: false,
                    bit_offset: None,
                    packed_struct: None,
                },
            ),
            (
                "UNLOCKED".to_string(),
                StorageVariable {
                    typ: SolidityType::Bool,
                    slot: Some("0x01".to_string()),
                    is_transient: true,
                    bit_offset: None,
                    packed_struct: None,
                },
            ),
        ]);
        let output = get_storage_variables(&variables, &[]);
        assert_eq!(
            output,
            vec![
                "string store_b; // storage slot: 0x00",
                "bool UNLOCKED; // transient slot: 0x01",
                "",
                "mapping(address => uint256) storage_map_a; // storage slot: 0x03",
                "",
            ]
        );
    }

    #[tokio::test]
    async fn deduplicates_compatible_scalar_store_alias_for_getter_slot() {
        let mut getter = analyzed_function("8da5cb5b", None, AnalyzerType::Solidity);
        getter.view = true;
        getter.maybe_getter_for = Some("store_a".to_string());
        getter.returns = Some(SolidityType::Address);

        let mut writer = analyzed_function(
            "f2fde38b",
            Some(("transferOwnership", "transferOwnership(address)")),
            AnalyzerType::Solidity,
        );
        writer.logic = vec!["store_f = arg0;".to_string()];

        let variables = HashMap::from([
            (
                "store_a".to_string(),
                StorageVariable {
                    typ: SolidityType::Address,
                    slot: Some("0x00".to_string()),
                    is_transient: false,
                    bit_offset: None,
                    packed_struct: None,
                },
            ),
            (
                "store_f".to_string(),
                StorageVariable {
                    typ: SolidityType::FixedBytes(32),
                    slot: Some("0x00".to_string()),
                    is_transient: false,
                    bit_offset: None,
                    packed_struct: None,
                },
            ),
            (
                "store_packed".to_string(),
                StorageVariable {
                    typ: SolidityType::Bool,
                    slot: Some("0x00".to_string()),
                    is_transient: false,
                    bit_offset: None,
                    packed_struct: None,
                },
            ),
        ]);

        let functions = vec![getter, writer];
        let declarations = get_storage_variables(&variables, &functions);
        assert_eq!(
            declarations,
            vec![
                "address public unresolved_8da5cb5b; // storage slot: 0x00",
                "bool store_packed; // storage slot: 0x00",
                "",
            ]
        );

        let rendered = build_source(
            &functions,
            &HashMap::new(),
            &HashMap::new(),
            &JsonAbi::new(),
            &variables,
            false,
            String::new(),
            String::new(),
        )
        .await
        .expect("failed to build source")
        .expect("source is empty");
        assert!(rendered.contains("unresolved_8da5cb5b = arg0;"));
        assert!(!rendered.contains("bytes32 store_f;"));
    }
}
