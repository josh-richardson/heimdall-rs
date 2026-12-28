//! Context-sensitive stack SSA derived from canonical abstract CFG states.
//!
//! Abstract interpretation intentionally joins values to reach a fixpoint. This module retains the
//! predecessor relationship behind those joins as explicit phi nodes and maps instruction effects
//! onto stable SSA operands without flattening calling contexts.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use alloy::primitives::U256;

use super::{
    analysis::{AbstractValue, EffectStateRoots, InstructionEffectKind},
    context::{ContextualCfg, ContextualPoint},
    opcodes::{self, OpCodeInfo},
    program::{BlockTerminator, Program},
};

/// Stable identifier for one canonical SSA value.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct SsaValueId(usize);

impl SsaValueId {
    /// Return this value's arena index.
    pub fn index(self) -> usize {
        self.0
    }
}

/// Definition of one canonical SSA value.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SsaValue {
    /// Concrete, symbolic, mixed, or unknown abstract value.
    Abstract(AbstractValue),
    /// Literal produced by a PUSH, PC, or CODESIZE instruction.
    Constant(U256),
    /// An instruction result with operands referring to their unique stack definitions.
    Operation {
        /// Opcode program counter.
        pc: usize,
        /// EVM opcode.
        opcode: u8,
        /// Result index for multi-output instructions.
        output: u8,
        /// Instruction inputs in EVM pop order.
        inputs: Vec<SsaValueId>,
    },
    /// Entry-stack merge at a contextual block.
    Phi {
        /// Contextual block containing the merge.
        point: ContextualPoint,
        /// Zero-based stack slot from the top.
        slot: usize,
    },
}

/// Origin of a value entering a phi node.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum SsaPredecessor {
    /// Explicit seed supplied to contextual analysis.
    Entry,
    /// Executed predecessor contextual block.
    Point(ContextualPoint),
}

/// One predecessor-qualified phi input.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SsaPhiInput {
    /// Control-flow predecessor.
    pub predecessor: SsaPredecessor,
    /// Value supplied by that predecessor.
    pub value: SsaValueId,
}

/// Explicit merge for one contextual entry-stack slot.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SsaPhi {
    /// SSA result defined by this phi.
    pub result: SsaValueId,
    /// Stack slot defined by this phi.
    pub slot: usize,
    /// Inputs in deterministic predecessor order.
    pub inputs: Vec<SsaPhiInput>,
}

/// Effect record rewritten to stable SSA operands.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SsaEffect {
    /// Bytecode program counter.
    pub pc: usize,
    /// Raw EVM opcode.
    pub opcode: u8,
    /// Observable effect category.
    pub kind: InstructionEffectKind,
    /// SSA operands in EVM pop order.
    pub inputs: Vec<SsaValueId>,
    /// SSA outputs produced by the effect.
    pub outputs: Vec<SsaValueId>,
    /// Persistent roots before the effect.
    pub before: EffectStateRoots,
    /// Persistent roots after the effect.
    pub after: EffectStateRoots,
}

/// SSA view of one contextual canonical block.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SsaBlock {
    /// SSA values occupying the explicit entry stack, top first.
    pub entry_stack: Vec<SsaValueId>,
    /// SSA stack after executing the block, top first.
    pub exit_stack: Vec<SsaValueId>,
    /// SSA operand consumed by a conditional jump.
    pub condition: Option<SsaValueId>,
    /// SSA destination consumed by a jump.
    pub jump_target: Option<SsaValueId>,
    /// Definitions introduced in the block, in execution order.
    pub definitions: Vec<SsaValueId>,
    /// Phi nodes required at this block entry.
    pub phis: Vec<SsaPhi>,
    /// Observable effects in instruction order.
    pub effects: Vec<SsaEffect>,
}

/// Context-sensitive SSA graph and value arena.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ContextualSsa {
    values: Vec<SsaValue>,
    /// Blocks keyed by full shrinking continuation context.
    pub blocks: BTreeMap<ContextualPoint, SsaBlock>,
}

impl ContextualSsa {
    /// Look up an SSA value definition.
    pub fn value(&self, id: SsaValueId) -> Option<&SsaValue> {
        self.values.get(id.0)
    }

    /// Number of SSA values retained by this graph.
    pub fn value_count(&self) -> usize {
        self.values.len()
    }
}

/// Build contextual stack SSA from decoded instructions and abstract control flow.
pub fn build_contextual_ssa(program: &Program, cfg: &ContextualCfg) -> ContextualSsa {
    let mut ssa = ContextualSsa::default();
    let mut points = cfg.entry_states.keys().collect::<Vec<_>>();
    points.sort();
    let unknown = ssa.define(SsaValue::Abstract(AbstractValue::Unknown));

    // Allocate all entry definitions before traversing blocks, including cyclic edges.
    for &point in &points {
        let mut block = SsaBlock::default();
        for slot in 0..cfg.entry_states[point].stack.values().len() {
            let result = ssa.define(SsaValue::Phi { point: point.clone(), slot });
            block.entry_stack.push(result);
            block.phis.push(SsaPhi { result, slot, inputs: Vec::new() });
        }
        ssa.blocks.insert(point.clone(), block);
    }

    for &point in &points {
        let Some(exit) = cfg.exit_states.get(point) else { continue };
        let mut block = ssa.blocks.remove(point).expect("allocated entry");
        let mut stack = VecDeque::from(block.entry_stack.clone());
        let mut effects = exit.effects.iter().peekable();
        for ins in program.block_instructions(point.block) {
            if ins.pc + ins.size() == program.blocks[point.block.index()].end_pc &&
                program.blocks[point.block.index()].terminator == BlockTerminator::Invalid
            {
                break;
            }
            match ins.opcode {
                opcodes::DUP1..=opcodes::DUP16 => {
                    let slot = (ins.opcode - opcodes::DUP1) as usize;
                    stack.push_front(stack.get(slot).copied().unwrap_or(unknown));
                }
                opcodes::SWAP1..=opcodes::SWAP16 => {
                    let slot = (ins.opcode - opcodes::SWAP1 + 1) as usize;
                    if slot >= stack.len() {
                        stack.resize(slot + 1, unknown);
                    }
                    stack.swap(0, slot);
                }
                opcodes::JUMP | opcodes::JUMPI => {
                    block.jump_target = Some(stack.pop_front().unwrap_or(unknown));
                    if ins.opcode == opcodes::JUMPI {
                        block.condition = Some(stack.pop_front().unwrap_or(unknown));
                    }
                }
                opcode => {
                    let info = OpCodeInfo::from(opcode);
                    let inputs = (0..info.inputs())
                        .map(|_| stack.pop_front().unwrap_or(unknown))
                        .collect::<Vec<_>>();
                    let mut outputs = Vec::new();
                    for output in 0..info.outputs() {
                        let value = match opcode {
                            opcodes::PUSH0 => SsaValue::Constant(U256::ZERO),
                            opcodes::PUSH1..=opcodes::PUSH32 => {
                                SsaValue::Constant(ins.push_value().expect("decoded PUSH"))
                            }
                            opcodes::PC => SsaValue::Constant(U256::from(ins.pc)),
                            opcodes::CODESIZE => {
                                SsaValue::Constant(U256::from(program.bytecode.len()))
                            }
                            _ => SsaValue::Operation {
                                pc: ins.pc,
                                opcode,
                                output,
                                inputs: inputs.clone(),
                            },
                        };
                        let id = ssa.define(value);
                        block.definitions.push(id);
                        outputs.push(id);
                        stack.push_front(id);
                    }
                    if let Some(effect) = effects.next_if(|effect| effect.pc == ins.pc) {
                        if effect.kind == InstructionEffectKind::ExternalCall {
                            // Return-data length changes with a call even though it is not pushed.
                            outputs.push(ssa.define(SsaValue::Operation {
                                pc: ins.pc,
                                opcode,
                                output: 1,
                                inputs: inputs.clone(),
                            }));
                        }
                        block.effects.push(SsaEffect {
                            pc: ins.pc,
                            opcode,
                            kind: effect.kind,
                            inputs,
                            outputs,
                            before: effect.before,
                            after: effect.after,
                        });
                    }
                }
            }
        }
        block.exit_stack = stack.into();
        ssa.blocks.insert(point.clone(), block);
    }

    let mut incoming = BTreeMap::<_, BTreeSet<_>>::new();
    for edge in &cfg.edges {
        incoming.entry(&edge.target).or_default().insert(&edge.source);
    }
    for point in points {
        let mut block = ssa.blocks.remove(point).expect("allocated entry");
        for phi in &mut block.phis {
            if let Some(seed) = cfg.initial_states.get(point) {
                let value =
                    seed.stack.values().get(phi.slot).cloned().unwrap_or(AbstractValue::Unknown);
                let value = ssa.define(SsaValue::Abstract(value));
                phi.inputs.push(SsaPhiInput { predecessor: SsaPredecessor::Entry, value });
            }
            for &predecessor in incoming.get(point).into_iter().flatten() {
                let source = if predecessor == point {
                    Some(&block.exit_stack)
                } else {
                    ssa.blocks.get(predecessor).map(|other| &other.exit_stack)
                };
                let value =
                    source.and_then(|stack| stack.get(phi.slot)).copied().unwrap_or(unknown);
                phi.inputs.push(SsaPhiInput {
                    predecessor: SsaPredecessor::Point(predecessor.clone()),
                    value,
                });
            }
        }
        ssa.blocks.insert(point.clone(), block);
    }
    ssa
}

impl ContextualSsa {
    fn define(&mut self, value: SsaValue) -> SsaValueId {
        let id = SsaValueId(self.values.len());
        self.values.push(value);
        id
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{context::analyze_contextual, hardfork::HardFork, opcodes, program::Program};

    fn program(bytecode: &[u8]) -> Program {
        Program::decode(bytecode, HardFork::Latest)
    }

    #[test]
    fn creates_predecessor_qualified_stack_phi_nodes() {
        let program = program(&[
            opcodes::CALLVALUE,
            opcodes::PUSH1,
            10,
            opcodes::JUMPI,
            opcodes::PUSH1,
            1,
            opcodes::PUSH1,
            16,
            opcodes::JUMP,
            opcodes::STOP,
            opcodes::JUMPDEST,
            opcodes::PUSH1,
            2,
            opcodes::PUSH1,
            16,
            opcodes::JUMP,
            opcodes::JUMPDEST,
            opcodes::STOP,
        ]);
        let cfg = analyze_contextual(&program);
        let ssa = build_contextual_ssa(&program, &cfg);
        let join = program.block_at(16).unwrap().id;
        let block = ssa.blocks.iter().find(|(point, _)| point.block == join).unwrap().1;

        assert_eq!(block.phis.len(), 1);
        assert_eq!(block.phis[0].slot, 0);
        assert_eq!(block.phis[0].inputs.len(), 2);
        assert!(block.phis[0]
            .inputs
            .iter()
            .all(|input| matches!(input.predecessor, SsaPredecessor::Point(_))));
        assert!(matches!(ssa.value(block.phis[0].result), Some(SsaValue::Phi { .. })));
    }

    #[test]
    fn lowers_effect_operands_without_flattening_contexts() {
        let program = program(&[opcodes::PUSH1, 7, opcodes::PUSH0, opcodes::SSTORE, opcodes::STOP]);
        let cfg = analyze_contextual(&program);
        let ssa = build_contextual_ssa(&program, &cfg);
        let block = ssa.blocks.values().next().unwrap();

        assert_eq!(block.effects.len(), 1);
        assert_eq!(block.effects[0].kind, InstructionEffectKind::StorageWrite);
        assert_eq!(block.effects[0].inputs.len(), 2);
        assert_ne!(block.effects[0].before.storage, block.effects[0].after.storage);
    }
}
