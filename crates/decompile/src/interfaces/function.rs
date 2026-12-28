use std::collections::BTreeSet;

use hashbrown::{HashMap, HashSet};

use alloy::primitives::U256;
use heimdall_common::ether::signatures::ResolvedFunction;
use heimdall_vm::{
    core::{opcodes::WrappedOpcode, types::byte_size_to_type},
    ext::exec::TraceTruncation,
};

use crate::core::{
    analyze::AnalyzerType,
    ir::{RenderTarget, Statement},
    semantic::SemanticModifier,
    typed_calls::Erc20Method,
    types::SolidityType,
    verify::VerifyReport,
};

/// The [`AnalyzedFunction`] struct represents a function that has been analyzed by the decompiler.
#[derive(Clone, Debug)]
pub(crate) struct AnalyzedFunction {
    /// the function's 4byte selector
    pub selector: String,

    /// argument structure:
    ///   - key : slot operations of the argument.
    ///   - value : tuple of ({slot: U256, mask: usize}, potential_types)
    pub arguments: HashMap<usize, CalldataFrame>,

    /// A calldata load was observed, including reads that are not aligned ABI heads.
    pub has_calldata_loads: bool,

    /// memory structure:
    ///   - key : slot of the argument. I.E: slot 0 is CALLDATALOAD(4).
    ///   - value : tuple of ({value: U256, operation: WrappedOpcode})
    pub memory: HashMap<U256, StorageFrame>,

    /// returns the return type for the function.
    pub returns: Option<SolidityType>,

    /// Structured statements produced by analysis before source rendering.
    pub statements: Vec<Statement>,

    /// Rendered function logic. This is populated at the postprocessing boundary.
    pub logic: Vec<String>,

    /// holds all found event selectors found
    pub events: BTreeSet<U256>,

    /// holds all found custom error selectors found
    pub errors: BTreeSet<U256>,

    /// stores the matched resolved function for this Functon
    pub resolved_function: Option<ResolvedFunction>,

    /// stores decompiler notices
    pub notices: Vec<String>,

    /// symbolic execution truncations observed while analyzing this function
    pub truncations: Vec<TraceTruncation>,

    /// Differential verification outcomes for the reachable contextual blocks.
    pub verification: VerifyReport,

    /// Whether a low-level listing replaced the recovered high-level body.
    pub assembly_fallback: bool,
    /// Modifiers recovered from equivalent guards in multiple functions.
    pub semantic_modifiers: Vec<SemanticModifier>,

    /// Typed interface methods used by the rendered function.
    pub interface_methods: BTreeSet<Erc20Method>,

    /// modifiers
    pub pure: bool,
    pub view: bool,
    pub payable: bool,

    /// whether this is the fallback function for the contract
    pub fallback: bool,

    /// the analyzer type used to analyze this function
    pub analyzer_type: AnalyzerType,

    /// the underlying storage variable, if this is a public getter
    pub maybe_getter_for: Option<String>,

    /// optional constant value for this function
    pub constant_value: Option<String>,
}

#[derive(Clone, Debug)]
pub(crate) struct StorageFrame {
    pub operation: WrappedOpcode,
    pub value: U256,
}

#[derive(Clone, Debug)]
pub(crate) struct CalldataFrame {
    pub arg_op: String,
    pub mask_size: usize,
    pub heuristics: HashSet<TypeHeuristic>,
    /// Dynamic shape established by calldata length/bounds checks.
    pub dynamic_type: Option<SolidityType>,
    /// Exact parameter type from a compatible resolved signature, after head-word normalization.
    pub resolved_type: Option<SolidityType>,
}

impl CalldataFrame {
    /// Get the potential types for the given argument
    pub(crate) fn potential_types(&self) -> Vec<SolidityType> {
        if let Some(ty) = &self.resolved_type {
            return vec![ty.clone()];
        }
        if let Some(ty) = &self.dynamic_type {
            return match ty {
                SolidityType::Bytes => vec![SolidityType::Bytes, SolidityType::String],
                ty => vec![ty.clone()],
            };
        }
        // get all potential types that can fit in self.mask_size
        byte_size_to_type(self.mask_size).1.iter().map(|ty| SolidityType::parse(ty)).collect()
    }
}

#[derive(Debug, Clone, PartialEq, Hash, Eq)]
pub(crate) enum TypeHeuristic {
    Numeric,
    /// A signed cleanup or cast observed at this bit width; does not narrow the input itself.
    Signed(u16),
    Bytes,
    Boolean,
}

impl AnalyzedFunction {
    pub(crate) fn new(selector: &str, fallback: bool) -> Self {
        AnalyzedFunction {
            selector: if fallback { "00000000".to_string() } else { selector.to_string() },
            arguments: HashMap::new(),
            has_calldata_loads: false,
            memory: HashMap::new(),
            returns: None,
            statements: Vec::new(),
            logic: Vec::new(),
            events: BTreeSet::new(),
            errors: BTreeSet::new(),
            resolved_function: None,
            notices: Vec::new(),
            truncations: Vec::new(),
            verification: VerifyReport::default(),
            assembly_fallback: false,
            semantic_modifiers: Vec::new(),
            interface_methods: BTreeSet::new(),
            pure: true,
            view: true,
            payable: true,
            analyzer_type: AnalyzerType::Abi,
            fallback,
            maybe_getter_for: None,
            constant_value: None,
        }
    }

    /// Add a structured statement to this function's intermediate representation.
    pub(crate) fn push_statement(&mut self, statement: Statement) {
        self.statements.push(statement);
    }

    /// Render the intermediate representation for legacy textual postprocessors and output.
    pub(crate) fn render_statements(&mut self) {
        if !self.statements.is_empty() {
            self.statements = self.statements.drain(..).map(Statement::simplify).collect();
            let target = match self.analyzer_type {
                AnalyzerType::Yul => RenderTarget::Yul,
                AnalyzerType::Solidity | AnalyzerType::Abi => RenderTarget::Solidity,
            };
            self.logic = self
                .statements
                .iter()
                .flat_map(|statement| statement.render_lines(target))
                .filter(|line| !line.is_empty())
                .collect();
        }
    }

    /// Whether this function has positive evidence of being a constant getter.
    ///
    /// Purity and an empty parameter list are not sufficient: an incomplete trace can otherwise
    /// turn a stateful no-argument function into a bogus constant declaration. Require a recovered
    /// return value as well as a return type.
    pub(crate) fn is_constant(&self) -> bool {
        fn has_return(statements: &[Statement]) -> bool {
            statements.iter().any(|statement| match statement {
                Statement::Return(_) => true,
                Statement::IfElse { then_body, else_body, .. } => {
                    has_return(then_body) || has_return(else_body)
                }
                _ => false,
            })
        }

        self.pure &&
            self.truncations.is_empty() &&
            self.arguments.is_empty() &&
            !self.has_calldata_loads &&
            self.returns.is_some() &&
            has_return(&self.statements)
    }

    /// Gets the inputs for a range of memory
    pub(crate) fn get_memory_range(&self, _offset: U256, _size: U256) -> Vec<StorageFrame> {
        let mut memory_slice: Vec<StorageFrame> = Vec::new();

        // Safely convert U256 to usize
        let mut offset: usize = std::cmp::min(_offset.try_into().unwrap_or(0), 2048);
        let mut size: usize = std::cmp::min(_size.try_into().unwrap_or(0), 2048);

        // get the memory range
        while size > 0 {
            if let Some(memory) = self.memory.get(&U256::from(offset)) {
                memory_slice.push(memory.clone());
            }
            offset += 32;
            size = size.saturating_sub(32);
        }

        memory_slice
    }

    /// Get the arguments in a sorted vec
    pub(crate) fn sorted_arguments(&self) -> Vec<(usize, CalldataFrame)> {
        let mut arguments: Vec<_> = self.arguments.clone().into_iter().collect();
        arguments.sort_by(|x, y| x.0.cmp(&y.0));
        arguments
    }

    /// The name this function is emitted with in the generated output
    pub(crate) fn emitted_name(&self) -> String {
        match self.resolved_function {
            Some(ref sig) => sig.name.clone(),
            None => format!("Unresolved_{}", self.selector),
        }
    }

    /// The key used to order functions in the generated output. Functions are ordered
    /// alphabetically by their emitted name, using the resolved signature (for overloads) and
    /// the selector (for unresolved names) as tie-breakers.
    fn output_order_key(&self) -> (String, String, String) {
        (
            self.emitted_name().to_lowercase(),
            self.resolved_function.as_ref().map(|sig| sig.signature.clone()).unwrap_or_default(),
            self.selector.clone(),
        )
    }
}

/// Sorts analyzed functions into the deterministic order used by all generated output, so that
/// decompiling the same bytecode twice always yields byte-identical results.
pub(crate) fn sort_analyzed_functions(functions: &mut [AnalyzedFunction]) {
    functions.sort_by_cached_key(|f| f.output_order_key());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::ir::Expr;

    #[test]
    fn incomplete_no_argument_function_is_not_a_constant() {
        let mut function = AnalyzedFunction::new("00000000", false);
        function.pure = true;
        function.returns = Some(SolidityType::Uint(256));
        assert!(!function.is_constant());

        function.statements.push(Statement::Return(Expr::Literal(U256::from(7))));
        assert!(function.is_constant());
    }
}
