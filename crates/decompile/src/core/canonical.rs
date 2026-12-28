//! Lowers complete natural-loop functions from contextual bytecode CFG and stack SSA.

use std::collections::{BTreeMap, BTreeSet};

use alloy::primitives::Address;
use hashbrown::HashMap;
use heimdall_vm::{
    core::{
        analysis::InstructionEffectKind,
        context::{
            analyze_contextual_with_config, ContextualAnalysisConfig, ContextualCfg,
            ContextualEdge, ContextualEdgeKind, ContextualPoint,
        },
        control_flow::{analyze_contextual_control_flow, ContextualControlFlow, NaturalLoop},
        opcodes::{self, OpCodeInfo},
        program::{BlockTerminator, Program},
        ssa::{build_contextual_ssa, ContextualSsa, SsaPredecessor, SsaValue, SsaValueId},
        vm::VM,
        HardFork,
    },
    ext::exec::TraceTruncation,
};
use rayon::prelude::*;

use super::{
    analyze::AnalyzerType,
    ir::{Expr, Statement},
    verify::{verify_block_with_vm, VerifyMismatch, VerifyOutcome},
};
use crate::interfaces::AnalyzedFunction;

// The Solidity path runs this pass after legacy analysis. Bound its additional work
// independently so heavily shared dispatcher or helper code cannot dominate runtime.
const MAX_ANALYSIS_ITERATIONS: usize = 32_768;

// Recursively expanded joins can duplicate code. Keep source lowering independently bounded.
const MAX_EXPANDED_BLOCKS: usize = 512;
const MAX_RENDER_DEPTH: usize = 128;
const MAX_FALLBACK_INSTRUCTIONS: usize = 80;
const MAX_INLINE_EXPR_DEPTH: usize = 5;

pub(crate) struct CanonicalAnalysis {
    program: Program,
    cfg: ContextualCfg,
    flow: ContextualControlFlow,
    ssa: ContextualSsa,
    /// Pre-verified block outcomes keyed by unique `ContextualPoint`, avoiding redundant
    /// re-verification of shared helper blocks across functions.
    block_verifications: HashMap<ContextualPoint, VerifyOutcome>,
}

impl CanonicalAnalysis {
    pub(crate) fn new(bytecode: &[u8], hardfork: HardFork) -> Self {
        let program = Program::decode(bytecode, hardfork);
        let cfg = analyze_contextual_with_config(
            &program,
            ContextualAnalysisConfig {
                max_iterations: MAX_ANALYSIS_ITERATIONS,
                ..Default::default()
            },
        );
        let flow = analyze_contextual_control_flow(&cfg);
        let ssa = build_contextual_ssa(&program, &cfg);
        let mut analysis = Self {
            program,
            cfg,
            flow,
            ssa,
            block_verifications: HashMap::new(),
        };
        analysis.refresh_verifications(hardfork);
        analysis
    }

    fn refresh_verifications(&mut self, hardfork: HardFork) {
        let points: Vec<ContextualPoint> = self.cfg.exit_states.keys().cloned().collect();
        let program = &self.program;
        let ssa = &self.ssa;
        self.block_verifications = points
            .into_par_iter()
            .map_init(
                || {
                    VM::new(
                        &program.bytecode,
                        &[],
                        Address::ZERO,
                        Address::ZERO,
                        Address::ZERO,
                        0,
                        u128::MAX,
                    )
                    .with_hardfork(hardfork)
                },
                |vm, point| {
                    let outcome = verify_block_with_vm(program, &point, ssa, vm);
                    (point, outcome)
                },
            )
            .collect::<Vec<_>>()
            .into_iter()
            .collect();
    }

    pub(crate) fn recover_function(&self, function: &mut AnalyzedFunction, entry_pc: usize) {
        let Some(entry) = self.program.block_at(entry_pc) else {
            function.verification.inconclusive += 1;
            report(function, [(entry_pc, "invalid canonical selector entry".to_owned())]);
            return;
        };
        let mut entries = self.cfg.entry_states.keys().filter(|point| point.block == entry.id);
        let Some(root) = entries.next() else {
            function.verification.inconclusive += 1;
            report(function, [(entry_pc, "unreached canonical selector entry".to_owned())]);
            return;
        };
        if entries.next().is_some() {
            function.verification.inconclusive += 1;
            report(function, [(entry_pc, "ambiguous canonical selector entry".to_owned())]);
            return;
        }

        let graph = FunctionGraph::new(self, root);
        for point in &graph.members {
            let Some(outcome) = self.block_verifications.get(*point) else {
                function.verification.inconclusive += 1;
                continue;
            };
            match outcome {
                VerifyOutcome::Agree => function.verification.verified_blocks += 1,
                VerifyOutcome::Mismatch { pc, reason } => {
                    function
                        .verification
                        .mismatches
                        .push(VerifyMismatch { pc: *pc, reason: reason.clone() });
                }
                VerifyOutcome::Inconclusive { .. } => function.verification.inconclusive += 1,
            }
        }

        let diagnostics = graph.diagnostics(self);
        let mismatch_warnings = function
            .verification
            .mismatches
            .iter()
            .map(|mismatch| {
                format!("verification mismatch at pc={:#x}: {}", mismatch.pc, mismatch.reason)
            })
            .collect::<BTreeSet<_>>();
        let unresolved_warnings = graph
            .members
            .iter()
            .filter(|point| self.cfg.unresolved_jumps.contains(**point))
            .map(|point| format!("unresolved dynamic jump at pc={:#x}", self.last_pc(point)))
            .collect::<BTreeSet<_>>();

        if !mismatch_warnings.is_empty() ||
            (!unresolved_warnings.is_empty() && function.logic.is_empty())
        {
            if !diagnostics.is_empty() {
                report(function, diagnostics);
            }
            let mut warnings = mismatch_warnings;
            warnings.extend(unresolved_warnings);
            self.render_fallback(function, &graph, warnings);
            return;
        }
        if !unresolved_warnings.is_empty() {
            if !diagnostics.is_empty() {
                report(function, diagnostics);
            } else {
                function.pure = false;
                function.view = false;
                function.constant_value = None;
                function.maybe_getter_for = None;
            }
            function
                .notices
                .extend(unresolved_warnings.iter().map(|message| format!("WARNING: {message}")));
            let prefix = unresolved_warnings
                .into_iter()
                .map(|warning| {
                    Statement::Expression(Expr::raw(format!(
                        "// WARNING: {warning} (partial high-level recovery)"
                    )))
                })
                .collect::<Vec<_>>();
            if !function.statements.is_empty() {
                let mut updated = prefix;
                updated.append(&mut function.statements);
                function.statements = updated;
                function.render_statements();
            } else {
                let mut updated = prefix
                    .into_iter()
                    .flat_map(|stmt| stmt.render_lines(super::ir::RenderTarget::Solidity))
                    .collect::<Vec<_>>();
                updated.append(&mut function.logic);
                function.logic = updated;
            }
            return;
        }
        if !diagnostics.is_empty() {
            report(function, diagnostics);
            return;
        }

        if function.analyzer_type != AnalyzerType::Solidity {
            return;
        }

        // Preserve the typed legacy path where its analysis completed or where the loop only
        // belongs to compiler-generated memory/ABI helpers.
        let profitable = graph.loops.values().any(|region| {
            let effectful = region.members.iter().any(|point| {
                self.ssa.blocks[point].effects.iter().any(|effect| {
                    matches!(
                        effect.kind,
                        InstructionEffectKind::StorageWrite |
                            InstructionEffectKind::TransientStorageWrite |
                            InstructionEffectKind::ExternalCall |
                            InstructionEffectKind::Log
                    )
                })
            });
            effectful &&
                function.truncations.iter().any(|truncation| match truncation {
                    TraceTruncation::LoopCutoff { pc, .. } => region.members.iter().any(|point| {
                        let block = &self.program.blocks[point.block.index()];
                        block.start_pc as u128 <= *pc && *pc <= block.end_pc as u128
                    }),
                    _ => false,
                })
        });
        if !profitable {
            return;
        }

        let mut lower = Lowerer::new(self, &graph);
        match lower.function(root) {
            Ok(body) => {
                function.statements = vec![Statement::Assembly(body)];
                function.render_statements();
                function.truncations.clear();
                function.notices.retain(|notice| !notice.starts_with("Incomplete decompilation:"));
            }
            Err(reason) => {
                report(function, [(entry_pc, reason)]);
            }
        }
    }

    fn render_fallback(
        &self,
        function: &mut AnalyzedFunction,
        graph: &FunctionGraph<'_>,
        warnings: BTreeSet<String>,
    ) {
        function.assembly_fallback = true;
        function.pure = false;
        function.view = false;
        function.constant_value = None;
        function.maybe_getter_for = None;
        function.notices.extend(warnings.iter().map(|message| format!("WARNING: {message}")));

        let mut listing = warnings
            .into_iter()
            .map(|warning| Statement::Expression(Expr::raw(format!("// WARNING: {warning}"))))
            .collect::<Vec<_>>();
        listing.push(Statement::Expression(Expr::raw(
            "// EVM instruction listing for known reachable blocks. Execution of this placeholder reverts.",
        )));
        let mismatch_pcs = function
            .verification
            .mismatches
            .iter()
            .map(|mismatch| mismatch.pc)
            .collect::<BTreeSet<_>>();
        let priority_blocks = graph
            .members
            .iter()
            .filter(|point| {
                self.cfg.unresolved_jumps.contains(**point) || {
                    let block = &self.program.blocks[point.block.index()];
                    mismatch_pcs
                        .range(block.start_pc..=block.end_pc)
                        .next()
                        .is_some()
                }
            })
            .map(|point| point.block)
            .collect::<BTreeSet<_>>();
        let other_blocks = graph
            .members
            .iter()
            .map(|point| point.block)
            .filter(|block| !priority_blocks.contains(block))
            .collect::<BTreeSet<_>>();
        let mut emitted_instructions = 0usize;
        let mut omitted_instructions = 0usize;
        let mut omitted_blocks = 0usize;
        for block in priority_blocks.into_iter().chain(other_blocks) {
            let instructions = self.program.block_instructions(block);
            if emitted_instructions >= MAX_FALLBACK_INSTRUCTIONS {
                omitted_instructions += instructions.len();
                omitted_blocks += 1;
                continue;
            }
            for instruction in instructions {
                if emitted_instructions >= MAX_FALLBACK_INSTRUCTIONS {
                    omitted_instructions += 1;
                    continue;
                }
                let name = OpCodeInfo::from(instruction.opcode).name();
                let bytes = heimdall_common::utils::strings::encode_hex(&instruction.immediate);
                let operand =
                    if bytes.is_empty() { String::new() } else { format!(" 0x{bytes}") };
                listing.push(Statement::Expression(Expr::raw(format!(
                    "// pc={:#06x} [{:#04x}] {name}{operand}",
                    instruction.pc, instruction.opcode,
                ))));
                emitted_instructions += 1;
            }
        }
        if omitted_instructions > 0 {
            listing.push(Statement::Expression(Expr::raw(format!(
                "// ... omitted {omitted_instructions} additional instructions across {omitted_blocks} reachable blocks",
            ))));
        }
        if function.verification.mismatches.is_empty() && !function.logic.is_empty() {
            listing.push(Statement::Expression(Expr::raw(
                "// Partial high-level findings for reference only. The unresolved path can change this behavior.",
            )));
            listing.extend(
                function.logic.iter().flat_map(|line| line.lines()).map(|line| {
                    Statement::Expression(Expr::raw(format!("// {}", line.trim_start())))
                }),
            );
        }
        listing.push(Statement::Expression(Expr::raw("revert(0, 0)")));
        function.statements = vec![Statement::Assembly(listing)];
        function.render_statements();
    }

    fn pc(&self, point: &ContextualPoint) -> usize {
        self.program.blocks[point.block.index()].start_pc
    }

    fn last_pc(&self, point: &ContextualPoint) -> usize {
        self.program
            .block_instructions(point.block)
            .last()
            .map_or_else(|| self.pc(point), |instruction| instruction.pc)
    }
}

fn report(function: &mut AnalyzedFunction, diagnostics: impl IntoIterator<Item = (usize, String)>) {
    function.pure = false;
    function.view = false;
    function.constant_value = None;
    function.maybe_getter_for = None;
    let summary = diagnostics
        .into_iter()
        .map(|(pc, reason)| {
            let diagnostic = TraceTruncation::Canonical { pc, reason };
            let text = diagnostic.to_string();
            function.truncations.push(diagnostic);
            text
        })
        .collect::<Vec<_>>()
        .join(", ");
    function.notices.push(format!("Incomplete decompilation: {summary}"));
}

struct FunctionGraph<'a> {
    members: BTreeSet<&'a ContextualPoint>,
    outgoing: BTreeMap<&'a ContextualPoint, Vec<&'a ContextualEdge>>,
    incoming: BTreeMap<&'a ContextualPoint, Vec<&'a ContextualEdge>>,
    loops: BTreeMap<&'a ContextualPoint, &'a NaturalLoop>,
}

impl<'a> FunctionGraph<'a> {
    fn new(analysis: &'a CanonicalAnalysis, entry: &'a ContextualPoint) -> Self {
        let mut outgoing = BTreeMap::<_, Vec<_>>::new();
        let mut incoming = BTreeMap::<_, Vec<_>>::new();
        for edge in &analysis.cfg.edges {
            outgoing.entry(&edge.source).or_default().push(edge);
            incoming.entry(&edge.target).or_default().push(edge);
        }
        let mut members = BTreeSet::new();
        let mut pending = vec![entry];
        while let Some(point) = pending.pop() {
            if members.insert(point) {
                pending.extend(outgoing.get(point).into_iter().flatten().map(|edge| &edge.target));
            }
        }
        let loops = analysis
            .flow
            .natural_loops
            .iter()
            .filter(|region| members.contains(&region.header))
            .map(|region| (&region.header, region))
            .collect::<Vec<_>>()
            .into_iter()
            .collect();
        Self { members, outgoing, incoming, loops }
    }

    fn diagnostics(&self, analysis: &CanonicalAnalysis) -> Vec<(usize, String)> {
        let mut issues = BTreeSet::new();
        for &point in &self.members {
            let cfg = &analysis.cfg;
            let block_pc = analysis.pc(point);
            if cfg.unresolved_jumps.contains(point) {
                issues.insert((analysis.last_pc(point), "unresolved jump".to_owned()));
            }
            if cfg.invalid_stack_points.contains(point) {
                issues.insert((block_pc, "unresolved stack".to_owned()));
            }
            if cfg.invalid_jump_points.contains(point) {
                issues.insert((analysis.last_pc(point), "invalid jump alternative".to_owned()));
            }
            if cfg.budget_exhausted_points.contains(point) {
                issues.insert((block_pc, "CFG analysis budget exhausted".to_owned()));
            }
            if cfg.collapsed_contexts.contains(point) || point.context.is_truncated() {
                issues.insert((block_pc, "continuation context budget exhausted".to_owned()));
            }
        }
        for component in &analysis.flow.sccs {
            if component.irreducible &&
                component.members.iter().any(|point| self.members.contains(point))
            {
                for point in &component.entries {
                    issues.insert((analysis.pc(point), "irreducible control flow".to_owned()));
                }
            }
        }
        issues.into_iter().collect()
    }
}

#[derive(Clone, Copy)]
struct Region<'a> {
    info: &'a NaturalLoop,
    exits: &'a BTreeMap<ContextualPoint, usize>,
}

struct Lowerer<'a> {
    analysis: &'a CanonicalAnalysis,
    graph: &'a FunctionGraph<'a>,
    expanded: usize,
    bindings: BTreeSet<String>,
    live_phis: BTreeSet<SsaValueId>,
    live_values: BTreeSet<SsaValueId>,
    aliases: BTreeMap<SsaValueId, SsaValueId>,
    use_counts: HashMap<SsaValueId, usize>,
    cross_block_uses: BTreeSet<SsaValueId>,
}

impl<'a> Lowerer<'a> {
    fn new(analysis: &'a CanonicalAnalysis, graph: &'a FunctionGraph<'a>) -> Self {
        let mut aliases = BTreeMap::new();
        for block in analysis.ssa.blocks.values() {
            for phi in &block.phis {
                // A single predecessor is a copy. Collapse chains in references, not in SSA.
                if phi.inputs.len() == 1 && phi.inputs[0].value != phi.result {
                    aliases.insert(phi.result, phi.inputs[0].value);
                }
            }
        }
        Self {
            analysis,
            graph,
            expanded: 0,
            bindings: BTreeSet::new(),
            live_values: BTreeSet::new(),
            live_phis: BTreeSet::new(),
            aliases,
            use_counts: HashMap::new(),
            cross_block_uses: BTreeSet::new(),
        }
    }

    fn function(&mut self, entry: &'a ContextualPoint) -> Result<Vec<Statement>, String> {
        // Find the dispatcher path to the selector's entry. Execute its stack and memory effects
        // while following the selector-specific edges. The outer function declaration serves as
        // the dispatch guard. Ambiguous preambles are ineligible for replacement.
        let prelude = self.prelude(entry)?;
        self.mark_live(
            prelude.iter().map(|edge| &edge.source).chain(self.graph.members.iter().copied()),
        );

        let mut output = Vec::new();
        for edge in prelude {
            let (ops, _) = self.operations(&edge.source)?;
            output.extend(ops);
            output.extend(self.transfer(edge)?);
        }
        output.extend(self.region(entry, None, &mut BTreeSet::new(), 0)?);
        let mut declarations =
            self.bindings.iter().map(|name| binding(name.clone(), None, true)).collect::<Vec<_>>();
        declarations.append(&mut output);
        Ok(declarations)
    }

    fn prelude(&self, entry: &'a ContextualPoint) -> Result<Vec<&'a ContextualEdge>, String> {
        let mut path = Vec::new();
        let mut current = entry;
        let mut seen = BTreeSet::new();
        while !self.analysis.cfg.initial_states.contains_key(current) {
            // Disallow a prelude with repeated points or multiple entry paths. Pure dispatcher
            // constants are still evaluated via SSA and its memory writes remain ordered.
            let error =
                || format!("ambiguous selector prelude at pc={:#x}", self.analysis.pc(current));
            if !seen.insert(current) {
                return Err(error());
            }
            let mut candidates = self
                .graph
                .incoming
                .get(current)
                .into_iter()
                .flatten()
                .filter(|edge| !self.graph.members.contains(&edge.source));
            let edge = *candidates.next().ok_or_else(error)?;
            if candidates.next().is_some() ||
                self.analysis.cfg.unresolved_jumps.contains(&edge.source)
            {
                return Err(error());
            }
            path.push(edge);
            current = &edge.source;
        }
        path.reverse();
        Ok(path)
    }

    fn resolve(&self, mut id: SsaValueId) -> SsaValueId {
        for _ in 0..=self.aliases.len() {
            let Some(&next) = self.aliases.get(&id) else { return id };
            id = next;
        }
        id
    }

    fn mark_live<'p>(&mut self, points: impl Iterator<Item = &'p ContextualPoint>) {
        let ssa = &self.analysis.ssa;
        let all_points: Vec<&'p ContextualPoint> = points.collect();
        let mut def_block = HashMap::<SsaValueId, &ContextualPoint>::new();
        for &point in &all_points {
            let block = &ssa.blocks[point];
            for &id in &block.definitions {
                def_block.insert(id, point);
            }
        }

        let aliases = &self.aliases;
        let resolve_id = |mut id: SsaValueId| {
            for _ in 0..=aliases.len() {
                let Some(&next) = aliases.get(&id) else { return id };
                id = next;
            }
            id
        };
        let record_use = |raw_id: SsaValueId,
                          use_point: Option<&ContextualPoint>,
                          use_counts: &mut HashMap<SsaValueId, usize>,
                          cross_block: &mut BTreeSet<SsaValueId>| {
            let id = resolve_id(raw_id);
            *use_counts.entry(id).or_insert(0) += 1;
            if use_point.is_none() || def_block.get(&id).copied() != use_point {
                cross_block.insert(id);
            }
        };

        let mut pending = Vec::new();
        for &point in &all_points {
            let block = &ssa.blocks[point];
            if let Some(cond) = block.condition {
                record_use(cond, Some(point), &mut self.use_counts, &mut self.cross_block_uses);
                pending.push(cond);
            }
            if let Some(target) = block.jump_target {
                record_use(target, Some(point), &mut self.use_counts, &mut self.cross_block_uses);
                pending.push(target);
            }
            for effect in &block.effects {
                for &input in &effect.inputs {
                    record_use(input, Some(point), &mut self.use_counts, &mut self.cross_block_uses);
                    pending.push(input);
                }
            }
            // Reads can observe state and memory expansion even when their stack result is dead.
            pending.extend(block.definitions.iter().copied().filter(|id| {
                matches!(
                    ssa.value(*id),
                    Some(SsaValue::Operation {
                        opcode: opcodes::MLOAD | opcodes::SLOAD | opcodes::TLOAD | opcodes::SHA3,
                        ..
                    })
                )
            }));
        }
        while let Some(id) = pending.pop() {
            let id = self.resolve(id);
            if !self.live_values.insert(id) {
                continue;
            }
            match ssa.value(id) {
                Some(SsaValue::Operation { inputs, .. }) => {
                    let owner = def_block.get(&id).copied();
                    for &input in inputs {
                        record_use(input, owner, &mut self.use_counts, &mut self.cross_block_uses);
                        pending.push(input);
                    }
                }
                Some(SsaValue::Phi { point, slot }) => {
                    self.live_phis.insert(id);
                    for input in &ssa.blocks[point].phis[*slot].inputs {
                        record_use(
                            input.value,
                            None,
                            &mut self.use_counts,
                            &mut self.cross_block_uses,
                        );
                        pending.push(input.value);
                    }
                }
                _ => {}
            }
        }
    }

    fn value(&self, id: SsaValueId) -> Result<Expr, String> {
        let id = self.resolve(id);
        match self.analysis.ssa.value(id) {
            Some(SsaValue::Constant(constant)) => Ok(Expr::Literal(*constant)),
            Some(SsaValue::Operation { .. } | SsaValue::Phi { .. }) => {
                Ok(Expr::identifier(name(id)))
            }
            _ => Err("unknown live stack value in canonical loop region".to_owned()),
        }
    }

    fn value_with_inlined(
        &self,
        id: SsaValueId,
        inlined: &HashMap<SsaValueId, (Expr, usize)>,
    ) -> Result<(Expr, usize), String> {
        let id = self.resolve(id);
        if let Some((expr, depth)) = inlined.get(&id) {
            return Ok((expr.clone(), *depth));
        }
        Ok((self.value(id)?, 1))
    }

    fn values_with_inlined(
        &self,
        ids: &[SsaValueId],
        inlined: &HashMap<SsaValueId, (Expr, usize)>,
    ) -> Result<(Vec<Expr>, usize), String> {
        let mut out = Vec::with_capacity(ids.len());
        let mut max_depth = 0usize;
        for &id in ids {
            let (expr, depth) = self.value_with_inlined(id, inlined)?;
            max_depth = max_depth.max(depth);
            out.push(expr);
        }
        Ok((out, max_depth))
    }

    fn operations(
        &mut self,
        point: &ContextualPoint,
    ) -> Result<(Vec<Statement>, HashMap<SsaValueId, (Expr, usize)>), String> {
        let block = &self.analysis.ssa.blocks[point];
        let mut statements = Vec::new();
        let mut inlined = HashMap::<SsaValueId, (Expr, usize)>::new();
        let mut effects = block.effects.iter().peekable();
        for &id in &block.definitions {
            let Some(SsaValue::Operation { pc, opcode, inputs, .. }) = self.analysis.ssa.value(id)
            else {
                continue;
            };
            while let Some(effect) = effects.next_if(|effect| effect.pc < *pc) {
                let (args, _) = self.values_with_inlined(&effect.inputs, &inlined)?;
                statements.push(Statement::Expression(evm_call(effect.opcode, args)));
            }
            let effect = effects.next_if(|effect| effect.pc == *pc);
            if effect.is_some() || self.live_values.contains(&id) {
                let (args, max_depth) = self.values_with_inlined(inputs, &inlined)?;
                let value = evm_call(*opcode, args);
                let depth = max_depth + 1;
                let can_inline = effect.is_none() &&
                    is_pure_inlineable_opcode(*opcode) &&
                    depth <= MAX_INLINE_EXPR_DEPTH &&
                    self.use_counts.get(&id).copied().unwrap_or(0) == 1 &&
                    !self.cross_block_uses.contains(&id);
                if can_inline {
                    inlined.insert(id, (value, depth));
                } else if self.live_values.contains(&id) {
                    self.bindings.insert(name(id));
                    statements.push(binding(name(id), Some(value), false));
                } else {
                    statements.push(Statement::Expression(evm_call(opcodes::POP, vec![value])));
                }
            }
        }
        for effect in effects {
            let (args, _) = self.values_with_inlined(&effect.inputs, &inlined)?;
            statements.push(Statement::Expression(evm_call(effect.opcode, args)));
        }
        Ok((statements, inlined))
    }

    fn transfer(&mut self, edge: &ContextualEdge) -> Result<Vec<Statement>, String> {
        let mut staged = Vec::new();
        let mut copies = Vec::new();
        for phi in &self.analysis.ssa.blocks[&edge.target].phis {
            if !self.live_phis.contains(&phi.result) {
                continue;
            }
            let Some(input) = phi.inputs.iter().find(|input| {
                matches!(&input.predecessor,
                SsaPredecessor::Point(from) if *from == edge.source)
            }) else {
                return Err(format!(
                    "missing SSA input at pc={:#x}",
                    self.analysis.pc(&edge.target)
                ));
            };
            if self.resolve(input.value) == phi.result {
                continue;
            }
            let target = name(phi.result);
            let temporary = format!("{target}_next");
            staged.push(binding(temporary.clone(), Some(self.value(input.value)?), true));
            copies.push(binding(target.clone(), Some(Expr::identifier(temporary)), false));
            self.bindings.insert(target);
        }
        if staged.is_empty() {
            return Ok(staged);
        }
        staged.insert(0, raw("{"));
        staged.extend(copies);
        staged.push(raw("}"));
        Ok(staged)
    }

    fn region(
        &mut self,
        point: &'a ContextualPoint,
        active: Option<Region<'_>>,
        path: &mut BTreeSet<&'a ContextualPoint>,
        depth: usize,
    ) -> Result<Vec<Statement>, String> {
        self.expanded += 1;
        if self.expanded > MAX_EXPANDED_BLOCKS || depth >= MAX_RENDER_DEPTH {
            return Err(format!(
                "loop structuring budget exhausted at pc={:#x}",
                self.analysis.pc(point)
            ));
        }
        if !path.insert(point) {
            return Err(format!("unstructured back edge at pc={:#x}", self.analysis.pc(point)));
        }
        let body = if let Some(&info) = self.graph.loops.get(point) {
            self.loop_region(info, active, path, depth)?
        } else {
            self.block(point, active, path, depth)?
        };
        path.remove(point);
        Ok(body)
    }

    fn loop_region(
        &mut self,
        info: &'a NaturalLoop,
        active: Option<Region<'_>>,
        path: &mut BTreeSet<&'a ContextualPoint>,
        depth: usize,
    ) -> Result<Vec<Statement>, String> {
        if active.is_some_and(|parent| !info.members.is_subset(&parent.info.members)) {
            return Err(format!(
                "overlapping loop regions at pc={:#x}",
                self.analysis.pc(&info.header)
            ));
        }
        let mut exits = BTreeMap::new();
        for member in &info.members {
            for edge in self.graph.outgoing.get(member).into_iter().flatten() {
                if !info.members.contains(&edge.target) {
                    exits.insert(edge.target.clone(), 0usize);
                }
            }
        }
        for (index, id) in exits.values_mut().enumerate() {
            *id = index;
        }

        let loop_id = self.loop_name(info);
        let mut output =
            vec![raw(format!("// Natural loop at pc={:#x}", self.analysis.pc(&info.header)))];
        if exits.len() > 1 {
            output.push(binding(loop_id.clone(), None, true));
        }
        let body = self.block(&info.header, Some(Region { info, exits: &exits }), path, depth)?;
        output.push(Statement::While {
            condition: Expr::Literal(alloy::primitives::U256::from(1)),
            body,
        });
        for (target, &index) in &exits {
            let target =
                self.analysis.ssa.blocks.get_key_value(target).expect("edge target in SSA").0;
            let after = self.next(target, active, path, depth + 1)?;
            if exits.len() == 1 {
                output.extend(after);
            } else {
                output.push(Statement::IfElse {
                    condition: evm_call(
                        opcodes::EQ,
                        vec![
                            Expr::identifier(&loop_id),
                            Expr::Literal(alloy::primitives::U256::from(index)),
                        ],
                    ),
                    then_body: after,
                    else_body: Vec::new(),
                });
            }
        }
        Ok(output)
    }

    fn loop_name(&self, info: &NaturalLoop) -> String {
        format!("loop_exit_{:x}", self.analysis.pc(&info.header))
    }

    fn next(
        &mut self,
        target: &'a ContextualPoint,
        active: Option<Region<'_>>,
        path: &mut BTreeSet<&'a ContextualPoint>,
        depth: usize,
    ) -> Result<Vec<Statement>, String> {
        if let Some(region) = active {
            if target == &region.info.header {
                return Ok(vec![Statement::Continue]);
            }
            if let Some(&index) = region.exits.get(target) {
                let mut lines = Vec::new();
                if region.exits.len() > 1 {
                    lines.push(binding(
                        self.loop_name(region.info),
                        Some(Expr::Literal(alloy::primitives::U256::from(index))),
                        false,
                    ));
                }
                lines.push(Statement::Break);
                return Ok(lines);
            }
        }
        self.region(target, active, path, depth)
    }

    fn block(
        &mut self,
        point: &'a ContextualPoint,
        active: Option<Region<'_>>,
        path: &mut BTreeSet<&'a ContextualPoint>,
        depth: usize,
    ) -> Result<Vec<Statement>, String> {
        let (mut statements, inlined) = self
            .operations(point)
            .map_err(|error| format!("{error} at pc={:#x}", self.analysis.pc(point)))?;
        let edges = self.graph.outgoing.get(point).map(Vec::as_slice).unwrap_or_default();
        let block = &self.analysis.ssa.blocks[point];
        let decoded = &self.analysis.program.blocks[point.block.index()];
        let terminal = &decoded.terminator;
        if *terminal == BlockTerminator::ConditionalJump &&
            !decoded
                .static_edges
                .iter()
                .any(|edge| edge.kind == heimdall_vm::core::program::EdgeKind::ConditionalFalse) &&
            !self.analysis.cfg.pruned_branches.contains(&(point.clone(), false))
        {
            return Err(format!(
                "unmodeled end-of-code fallthrough at pc={:#x}",
                self.analysis.last_pc(point)
            ));
        }
        if edges.is_empty() {
            match terminal {
                BlockTerminator::Invalid => {
                    statements.push(Statement::Expression(evm_call(opcodes::INVALID, vec![])))
                }
                BlockTerminator::Halt
                    if matches!(self.analysis.program.block_instructions(point.block).last(),
                    Some(instruction) if instruction.opcode != opcodes::STOP) => {}
                BlockTerminator::Halt | BlockTerminator::Fallthrough => {
                    statements.push(Statement::Expression(evm_call(opcodes::STOP, vec![])))
                }
                _ => {
                    return Err(format!(
                        "missing successor at pc={:#x}",
                        self.analysis.last_pc(point)
                    ))
                }
            }
            return Ok(statements);
        }
        let mut branch = |branch_edges: Vec<&'a ContextualEdge>| -> Result<Vec<Statement>, String> {
            let destinations = branch_edges
                .iter()
                .map(|edge| self.analysis.pc(&edge.target))
                .collect::<BTreeSet<_>>();
            if destinations.len() != branch_edges.len() {
                return Err(format!(
                    "ambiguous contextual target at jump pc={:#x}",
                    self.analysis.last_pc(point)
                ));
            }
            let mut output = Vec::new();
            for edge in &branch_edges {
                let mut lines = self.transfer(edge)?;
                lines.extend(self.next(&edge.target, active, path, depth + 1)?);
                if branch_edges.len() == 1 {
                    output.extend(lines);
                } else {
                    let destination = block.jump_target.ok_or_else(|| {
                        format!("unresolved jump at pc={:#x}", self.analysis.last_pc(point))
                    })?;
                    output.push(Statement::IfElse {
                        condition: evm_call(
                            opcodes::EQ,
                            vec![
                                self.value_with_inlined(destination, &inlined)?.0,
                                Expr::Literal(alloy::primitives::U256::from(
                                    self.analysis.pc(&edge.target),
                                )),
                            ],
                        ),
                        then_body: lines,
                        else_body: Vec::new(),
                    });
                }
            }
            Ok(output)
        };
        let taken = edges
            .iter()
            .copied()
            .filter(|edge| edge.kind != ContextualEdgeKind::ConditionalFalse)
            .collect::<Vec<_>>();
        let fallthrough = edges
            .iter()
            .copied()
            .filter(|edge| edge.kind == ContextualEdgeKind::ConditionalFalse)
            .collect::<Vec<_>>();
        if !taken.is_empty() && !fallthrough.is_empty() {
            let then_body = branch(taken)?;
            let else_body = branch(fallthrough)?;
            let condition = self
                .value_with_inlined(
                    block.condition.ok_or_else(|| {
                        format!("missing condition at pc={:#x}", self.analysis.last_pc(point))
                    })?,
                    &inlined,
                )?
                .0;
            statements.push(Statement::IfElse { condition, then_body, else_body });
        } else {
            statements.extend(branch(if taken.is_empty() { fallthrough } else { taken })?);
        }
        Ok(statements)
    }
}

fn name(id: SsaValueId) -> String {
    format!("v{}", id.index())
}

fn binding(name: String, value: Option<Expr>, declare: bool) -> Statement {
    Statement::YulBinding { name, value, declare }
}

fn raw(text: impl Into<String>) -> Statement {
    Statement::Expression(Expr::raw(text))
}

fn is_pure_inlineable_opcode(opcode: u8) -> bool {
    matches!(
        opcode,
        opcodes::ADD |
            opcodes::MUL |
            opcodes::SUB |
            opcodes::DIV |
            opcodes::SDIV |
            opcodes::MOD |
            opcodes::SMOD |
            opcodes::ADDMOD |
            opcodes::MULMOD |
            opcodes::EXP |
            opcodes::SIGNEXTEND |
            opcodes::LT |
            opcodes::GT |
            opcodes::SLT |
            opcodes::SGT |
            opcodes::EQ |
            opcodes::ISZERO |
            opcodes::AND |
            opcodes::OR |
            opcodes::XOR |
            opcodes::NOT |
            opcodes::BYTE |
            opcodes::SHL |
            opcodes::SHR |
            opcodes::SAR |
            opcodes::CALLDATALOAD |
            opcodes::CALLDATASIZE |
            opcodes::CALLVALUE |
            opcodes::ADDRESS |
            opcodes::CALLER |
            opcodes::ORIGIN |
            opcodes::GASPRICE |
            opcodes::COINBASE |
            opcodes::TIMESTAMP |
            opcodes::NUMBER |
            opcodes::PREVRANDAO |
            opcodes::GASLIMIT |
            opcodes::CHAINID |
            opcodes::BASEFEE
    )
}

fn evm_call(opcode: u8, args: Vec<Expr>) -> Expr {
    let callee = match opcode {
        opcodes::SHA3 => "keccak256".to_owned(),
        opcodes::PREVRANDAO => "prevrandao".to_owned(),
        _ => OpCodeInfo::from(opcode).name().to_ascii_lowercase(),
    };
    Expr::Call { callee, args }
}

#[cfg(test)]
mod tests {
    use super::*;
    use heimdall_vm::core::opcodes;

    #[test]
    fn mismatch_replaces_high_level_body_with_exact_pc_listing() {
        let lifted = [opcodes::PUSH1, 7, opcodes::STOP];
        let executed = [opcodes::PUSH1, 9, opcodes::STOP];
        let mut analysis = CanonicalAnalysis::new(&lifted, HardFork::Latest);
        analysis.program = Program::decode(&executed, HardFork::Latest);
        analysis.refresh_verifications(HardFork::Latest);
        let mut function = AnalyzedFunction::new("fallback", true);
        function.analyzer_type = AnalyzerType::Solidity;
        function.logic.push("return 7;".to_owned());
        function.constant_value = Some("7".to_owned());
        analysis.recover_function(&mut function, 0);

        let body = function.logic.join("\n");
        assert!(body.contains("// WARNING: verification mismatch at pc=0x0"));
        assert!(body.contains("assembly {"));
        assert!(body.contains("pc=0x0000 [0x60] PUSH1 0x09"));
        assert!(body.contains("revert(0, 0)"));
        assert!(!body.contains("Partial high-level findings"));
        assert!(!body.contains("return 7;"));
        assert!(function.assembly_fallback);
        assert!(function.constant_value.is_none());
        assert_eq!(function.verification.mismatches[0].pc, 0);
    }

    #[test]
    fn unresolved_jump_marks_function_incomplete_without_legacy_cutoff() {
        let analysis =
            CanonicalAnalysis::new(&[opcodes::CALLVALUE, opcodes::JUMP], HardFork::Latest);
        let mut function = AnalyzedFunction::new("fallback", true);
        function.logic.push("store_a = msg.value;\nreturn store_a;".to_owned());
        analysis.recover_function(&mut function, 0);

        assert!(function.logic.iter().any(|line| line.contains("store_a = msg.value;")));
        assert!(function.logic.iter().any(|line| line.contains("return store_a;")));
        assert!(!function.pure && !function.view);
        assert!(!function.assembly_fallback);
        assert!(function
            .logic
            .iter()
            .any(|line| line.contains("unresolved dynamic jump at pc=0x1")));
        assert!(function.notices.iter().any(|notice| notice.contains("unresolved jump at pc=0x1")));
        assert!(matches!(
            function.truncations.as_slice(),
            [TraceTruncation::Canonical { pc: 1, .. }]
        ));
    }
}
