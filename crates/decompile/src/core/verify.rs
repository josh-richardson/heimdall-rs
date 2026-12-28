//! Block-level differential verification oracle for lifted IR expressions.
//!
//! Evaluates lifted [`Expr`] trees against concrete [`heimdall_vm::core::vm::VM`] executions
//! over deterministic pseudo-random EVM environments to detect semantic mismatches.

use std::collections::HashMap;

use alloy::primitives::{Address, U256};
use heimdall_vm::core::{
    context::ContextualPoint,
    opcodes::{self, OpCodeInfo, WrappedOpcode},
    program::{BlockTerminator, Program},
    ssa::{ContextualSsa, SsaValue},
    vm::VM,
    HardFork,
};
use serde::Serialize;

use crate::core::ir::BinaryOp;
#[cfg(test)]
use crate::core::{
    ir::{Expr, StoragePath, UnaryOp},
    types::SolidityType,
};

/// Outcome of comparing a lifted expression against concrete bytecode execution on a single input.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum VerifyOutcome {
    /// Both the VM and the lifted expression produced the exact same 256-bit value.
    Agree,
    /// The VM and the lifted expression produced different concrete values.
    Mismatch {
        /// Human-readable description of the discrepancy.
        pc: usize,
        reason: String,
    },
    /// Verification could not reach a definitive result for this input.
    Inconclusive {
        /// Human-readable explanation of why this run was inconclusive.
        reason: String,
    },
}

/// A discrepancy between lifted code and a concrete VM execution.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct VerifyMismatch {
    /// Bytecode offset of the differing instruction or block.
    pub pc: usize,
    /// Description of the observed discrepancy.
    pub reason: String,
}

/// Differential verification coverage for a function, counted by contextual block.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize)]
pub struct VerifyReport {
    /// Blocks where at least one concrete trial completed and all completed trials agreed.
    pub verified_blocks: usize,
    /// Blocks with a discrepancy, including the first failing instruction and trial.
    pub mismatches: Vec<VerifyMismatch>,
    /// Blocks for which no trial gave a definitive result.
    pub inconclusive: usize,
}

#[cfg(test)]
#[derive(Default)]
struct ExpressionReport {
    runs: usize,
    agreements: usize,
    mismatches: Vec<VerifyMismatch>,
    inconclusive: usize,
}

#[cfg(test)]
impl ExpressionReport {
    fn record(&mut self, outcome: VerifyOutcome) {
        self.runs += 1;
        match outcome {
            VerifyOutcome::Agree => self.agreements += 1,
            VerifyOutcome::Mismatch { pc, reason } => {
                self.mismatches.push(VerifyMismatch { pc, reason });
            }
            VerifyOutcome::Inconclusive { .. } => self.inconclusive += 1,
        }
    }
}

/// Concrete EVM execution environment used to evaluate lifted [`Expr`] trees.
#[derive(Clone, Debug, Default)]
pub(crate) struct EvalEnv {
    /// `msg.sender` / `CALLER` (20-byte address right-aligned in 256 bits).
    pub(crate) caller: U256,
    /// `tx.origin` / `ORIGIN` (20-byte address right-aligned in 256 bits).
    pub(crate) origin: U256,
    /// `address(this)` / `ADDRESS` (20-byte address right-aligned in 256 bits).
    pub(crate) address: U256,
    /// `msg.value` / `CALLVALUE`.
    pub(crate) callvalue: U256,
    /// Raw transaction calldata (`msg.data`).
    pub(crate) calldata: Vec<u8>,
    /// Contract persistent storage slots (`SLOAD`).
    pub(crate) storage: HashMap<U256, U256>,
    /// Word-addressed memory map (`MLOAD`).
    #[cfg(test)]
    pub(crate) memory: HashMap<U256, U256>,
    /// Local variable bindings (takes precedence over builtin identifiers when present).
    #[cfg(test)]
    pub(crate) locals: HashMap<String, U256>,
    /// `block.number` / `NUMBER`.
    #[cfg(test)]
    pub(crate) block_number: U256,
    /// `block.timestamp` / `TIMESTAMP`.
    #[cfg(test)]
    pub(crate) timestamp: U256,
    /// `block.chainid` / `CHAINID`.
    #[cfg(test)]
    pub(crate) chainid: U256,
    /// `block.gaslimit` / `GASLIMIT`.
    #[cfg(test)]
    pub(crate) gaslimit: U256,
    /// `block.basefee` / `BASEFEE`.
    #[cfg(test)]
    pub(crate) basefee: U256,
    /// `block.coinbase` / `COINBASE`.
    #[cfg(test)]
    pub(crate) coinbase: U256,
}

/// Evaluates a lifted [`Expr`] against a concrete [`EvalEnv`] using exact 256-bit EVM semantics.
#[cfg(test)]
pub(crate) fn eval_expr(expr: &Expr, env: &EvalEnv) -> Result<U256, String> {
    match expr {
        Expr::Literal(value) => Ok(*value),
        Expr::Bool(value) => Ok(u256_bool(*value)),
        Expr::Identifier(name) => eval_identifier(name, env),
        Expr::Unary { op, value } => {
            let v = eval_expr(value, env)?;
            Ok(match op {
                UnaryOp::LogicalNot => u256_bool(v.is_zero()),
                UnaryOp::BitwiseNot => !v,
            })
        }
        Expr::Binary { op, lhs, rhs } => {
            let l = eval_expr(lhs, env)?;
            let r = eval_expr(rhs, env)?;
            Ok(eval_binary(*op, l, r))
        }
        Expr::Cast { ty, value } => {
            let v = eval_expr(value, env)?;
            Ok(eval_cast(ty, v))
        }
        Expr::StorageAccess(path) => match path.as_ref() {
            StoragePath::Slot { slot } => {
                let s = eval_expr(slot, env)?;
                Ok(env.storage.get(&s).copied().unwrap_or(U256::ZERO))
            }
            other => Err(format!("unsupported storage path: {other:?}")),
        },
        Expr::Index { base, index } => {
            let idx = eval_expr(index, env)?;
            match base.as_ref() {
                Expr::Raw(name) | Expr::Identifier(name) => match name.as_str() {
                    "msg.data" => Ok(read_calldata_word(&env.calldata, idx)),
                    "memory" => Ok(env.memory.get(&idx).copied().unwrap_or(U256::ZERO)),
                    "storage" => Ok(env.storage.get(&idx).copied().unwrap_or(U256::ZERO)),
                    _ => Err(format!("unsupported index base: {name}")),
                },
                other => Err(format!("unsupported index base expression: {other:?}")),
            }
        }
        other => Err(format!("unsupported expression for concrete evaluation: {other:?}")),
    }
}

/// Runs differential verification between `bytecode` executed on [`VM`] and the lifted `expr`
/// across `runs` deterministic pseudo-random [`EvalEnv`] inputs.
#[cfg(test)]
fn verify_expr_against_bytecode(bytecode: &[u8], expr: &Expr, runs: usize) -> ExpressionReport {
    let mut report = ExpressionReport::default();
    let mut rng = SplitMix64::new(0x5eed_cafe_1234_5678);

    for run in 0..runs {
        let env = generate_random_env(&mut rng);
        let outcome = verify_single_run(bytecode, expr, &env, run);
        report.record(outcome);
    }

    report
}

#[cfg(test)]
fn verify_single_run(bytecode: &[u8], expr: &Expr, env: &EvalEnv, run: usize) -> VerifyOutcome {
    let address = u256_to_address(env.address);
    let origin = u256_to_address(env.origin);
    let caller = u256_to_address(env.caller);
    let value: u128 = env.callvalue.try_into().unwrap_or(0);

    let mut vm = VM::new(bytecode, &env.calldata, address, origin, caller, value, u128::MAX);
    for (slot, val) in &env.storage {
        vm.storage.storage.insert(*slot, *val);
    }
    for (offset, val) in &env.memory {
        if let Ok(off) = usize::try_from(*offset) {
            if off <= 65_536 {
                vm.memory.store(off, 32, &val.to_be_bytes::<32>());
            }
        }
    }

    let exec_result = match vm.execute() {
        Ok(res) => res,
        Err(err) => {
            return VerifyOutcome::Inconclusive { reason: format!("run {run}: vm error: {err}") }
        }
    };

    // Normal exit codes in heimdall-vm: 0 (RETURN), 10 (STOP), 255 (fell off end of bytecode).
    if exec_result.exitcode != 0 && exec_result.exitcode != 10 && exec_result.exitcode != 255 {
        return VerifyOutcome::Inconclusive {
            reason: format!("run {run}: vm halted with exitcode {}", exec_result.exitcode),
        };
    }

    let vm_value = if !exec_result.returndata.is_empty() {
        if exec_result.returndata.len() >= 32 {
            U256::from_be_slice(&exec_result.returndata[..32])
        } else {
            U256::from_be_slice(&exec_result.returndata)
        }
    } else if let Some(top) = vm.stack.stack.front() {
        top.value
    } else {
        return VerifyOutcome::Inconclusive {
            reason: format!("run {run}: vm produced neither returndata nor stack output"),
        };
    };

    let expr_value = match eval_expr(expr, env) {
        Ok(val) => val,
        Err(reason) => {
            return VerifyOutcome::Inconclusive { reason: format!("run {run}: {reason}") }
        }
    };

    if vm_value == expr_value {
        VerifyOutcome::Agree
    } else {
        VerifyOutcome::Mismatch {
            pc: 0,
            reason: format!("run {run}: vm={vm_value:#x}, expr={expr_value:#x}"),
        }
    }
}

/// Check each contextual block with independently seeded stack and environment inputs.
pub(crate) fn verify_block(
    program: &Program,
    point: &ContextualPoint,
    ssa: &ContextualSsa,
    hardfork: HardFork,
) -> VerifyOutcome {
    let block = &program.blocks[point.block.index()];
    if block.terminator == BlockTerminator::Invalid {
        return inconclusive("invalid or inactive opcode");
    }
    if program.block_instructions(point.block).iter().any(|instruction| instruction.truncated) {
        return inconclusive("truncated PUSH immediate");
    }
    let mut rng = SplitMix64::new(0x5eed_cafe_1234_5678 ^ block.start_pc as u64);
    let mut result = inconclusive("no completed trials");

    for trial in 0..4 {
        let env = generate_random_env(&mut rng);
        let mut vm = VM::new(
            &program.bytecode,
            &env.calldata,
            u256_to_address(env.address),
            u256_to_address(env.origin),
            u256_to_address(env.caller),
            env.callvalue.to::<u128>(),
            u128::MAX,
        )
        .with_hardfork(hardfork);
        vm.instruction = block.start_pc as u128 + 1;
        vm.storage.storage.extend(env.storage.iter().map(|(slot, value)| (*slot, *value)));
        for _ in &ssa.blocks[point].entry_stack {
            let input = match trial {
                0 => U256::ZERO,
                1 => U256::from(rng.next_u64() % 128),
                2 => rng.next_u256(),
                _ => U256::MAX - U256::from(rng.next_u64() % 256),
            };
            vm.stack.push(input, WrappedOpcode::default());
        }
        match verify_ssa_block(program, point, ssa, &mut vm) {
            VerifyOutcome::Agree => result = VerifyOutcome::Agree,
            VerifyOutcome::Mismatch { pc, reason } => {
                return VerifyOutcome::Mismatch { pc, reason: format!("trial {trial}: {reason}") };
            }
            outcome @ VerifyOutcome::Inconclusive { .. } => {
                if result != VerifyOutcome::Agree {
                    result = outcome;
                }
            }
        }
    }
    result
}

fn inconclusive(reason: impl Into<String>) -> VerifyOutcome {
    VerifyOutcome::Inconclusive { reason: reason.into() }
}

/// Compares SSA definitions, effect operands, branch operands, and final stack for one block.
fn verify_ssa_block(
    program: &Program,
    point: &ContextualPoint,
    ssa: &ContextualSsa,
    vm: &mut VM,
) -> VerifyOutcome {
    let block = &ssa.blocks[point];
    let mut values = block
        .entry_stack
        .iter()
        .copied()
        .zip(vm.stack.stack.iter().map(|frame| frame.value))
        .collect::<HashMap<_, _>>();
    let mut definitions = block.definitions.iter();
    let mut effects = block.effects.iter().peekable();
    for instruction in program.block_instructions(point.block) {
        let pc = instruction.pc;
        let opcode = instruction.opcode;
        let mismatch = |reason: &str| VerifyOutcome::Mismatch { pc, reason: reason.to_owned() };
        let observed_inputs = vm.stack.stack.iter().map(|frame| frame.value);
        let info = OpCodeInfo::from(opcode);
        if vm.stack.stack.len() < usize::from(info.inputs()) {
            return inconclusive(format!("synthetic stack underflow at pc={pc:#x}"));
        }
        if matches!(opcode, opcodes::JUMP | opcodes::JUMPI) {
            let Some(target) = block.jump_target.and_then(|id| values.get(&id)).copied() else {
                return inconclusive(format!("no concrete SSA jump destination at pc={pc:#x}"));
            };
            if Some(target) != observed_inputs.clone().next() {
                return mismatch("jump destination differs");
            }
            if opcode == opcodes::JUMPI {
                let Some(condition) = block.condition.and_then(|id| values.get(&id)).copied()
                else {
                    return inconclusive(format!("no concrete SSA branch condition at pc={pc:#x}"));
                };
                if Some(condition) != observed_inputs.clone().nth(1) {
                    return mismatch("branch condition differs");
                }
            }
        }
        if let Some(effect) = effects.next_if(|effect| effect.pc == pc) {
            let Some(expected) =
                effect.inputs.iter().map(|id| values.get(id).copied()).collect::<Option<Vec<_>>>()
            else {
                return inconclusive(format!("no concrete SSA effect operands at pc={pc:#x}"));
            };
            if effect.opcode != opcode ||
                expected.into_iter().ne(observed_inputs.take(usize::from(info.inputs())))
            {
                return mismatch("effect opcode or operands differ");
            }
        }

        let mut expected = Vec::new();
        if !matches!(opcode, opcodes::DUP1..=opcodes::DUP16 | opcodes::SWAP1..=opcodes::SWAP16) {
            for _ in 0..info.outputs() {
                let Some((&id, definition)) =
                    definitions.next().and_then(|id| ssa.value(*id).map(|value| (id, value)))
                else {
                    return mismatch("SSA definition missing");
                };
                let value = match definition {
                    SsaValue::Constant(value) => *value,
                    SsaValue::Operation { opcode, inputs, .. } => {
                        let args = inputs
                            .iter()
                            .map(|id| values.get(id).copied())
                            .collect::<Option<Vec<_>>>();
                        let Some(value) =
                            args.and_then(|args| eval_ssa_operation(*opcode, &args, vm))
                        else {
                            return inconclusive(format!(
                                "unsupported SSA operation {opcode:#x} at pc={pc:#x}"
                            ));
                        };
                        value
                    }
                    _ => return mismatch("unexpected SSA definition"),
                };
                expected.push(value);
                values.insert(id, value);
            }
        }

        // A synthetic entry stack can supply a jump destination that no predecessor
        // would produce. Never hand a taken invalid jump to the VM's jump handler.
        if (opcode == opcodes::JUMP ||
            (opcode == opcodes::JUMPI &&
                vm.stack.stack.get(1).is_some_and(|frame| !frame.value.is_zero()))) &&
            !vm.stack
                .stack
                .front()
                .and_then(|frame| usize::try_from(frame.value).ok())
                .is_some_and(|target| program.is_valid_jumpdest(target))
        {
            return inconclusive(format!("synthetic jump target is invalid at pc={pc:#x}"));
        }
        if exceeds_memory_bound(opcode, vm) {
            return inconclusive(format!("synthetic memory range exceeds VM bounds at pc={pc:#x}"));
        }
        let Ok(run) = vm.step() else {
            return inconclusive(format!("VM step failed at pc={pc:#x}"));
        };
        let observed = run.last_instruction;
        if !expected.is_empty() && expected != observed.outputs {
            return VerifyOutcome::Mismatch {
                pc,
                reason: format!(
                    "SSA outputs {expected:?} differ from VM outputs {:?}",
                    observed.outputs
                ),
            };
        }
    }

    let Some(expected) =
        block.exit_stack.iter().map(|id| values.get(id).copied()).collect::<Option<Vec<_>>>()
    else {
        return inconclusive("no concrete SSA exit stack");
    };
    let observed = vm.stack.stack.iter().map(|frame| frame.value);
    if expected.into_iter().ne(observed) {
        return VerifyOutcome::Mismatch {
            pc: program.blocks[point.block.index()].start_pc,
            reason: "exit stack differs".to_owned(),
        };
    }
    VerifyOutcome::Agree
}

fn exceeds_memory_bound(opcode: u8, vm: &VM) -> bool {
    // Limit requests to ranges the concrete VM models without clamping. In particular,
    // copy operations can allocate a buffer before the VM applies its per-access cap.
    let max = U256::from(65_536);
    let beyond = |slot: usize| vm.stack.stack.get(slot).is_some_and(|frame| frame.value > max);
    match opcode {
        opcodes::MLOAD | opcodes::MSTORE | opcodes::MSTORE8 => beyond(0),
        opcodes::CALLDATACOPY | opcodes::CODECOPY | opcodes::RETURNDATACOPY => {
            beyond(0) || beyond(2)
        }
        opcodes::EXTCODECOPY => beyond(1) || beyond(3),
        opcodes::MCOPY => beyond(0) || beyond(1) || beyond(2),
        opcodes::RETURN | opcodes::REVERT | opcodes::LOG0..=opcodes::LOG4 => beyond(0) || beyond(1),
        _ => false,
    }
}

fn eval_ssa_operation(opcode: u8, args: &[U256], vm: &VM) -> Option<U256> {
    let op = match opcode {
        opcodes::ADD => BinaryOp::Add,
        opcodes::SUB => BinaryOp::Sub,
        opcodes::MUL => BinaryOp::Mul,
        opcodes::DIV => BinaryOp::Div,
        opcodes::MOD => BinaryOp::Mod,
        opcodes::EXP => BinaryOp::Exp,
        opcodes::LT => BinaryOp::Lt,
        opcodes::GT => BinaryOp::Gt,
        opcodes::EQ => BinaryOp::Eq,
        opcodes::AND => BinaryOp::BitAnd,
        opcodes::OR => BinaryOp::BitOr,
        opcodes::XOR => BinaryOp::BitXor,
        opcodes::SHL | opcodes::SHR => {
            let [shift, value] = args else { return None };
            let op = if opcode == opcodes::SHL { BinaryOp::Shl } else { BinaryOp::Shr };
            return Some(eval_binary(op, *value, *shift));
        }
        _ => {
            return match (opcode, args) {
                (opcodes::ISZERO, [a]) => Some(u256_bool(a.is_zero())),
                (opcodes::NOT, [a]) => Some(!a),
                (opcodes::CALLDATALOAD, [offset]) => {
                    Some(read_calldata_word(&vm.calldata, *offset))
                }
                (opcodes::CALLDATASIZE, []) => Some(U256::from(vm.calldata.len())),
                (opcodes::ADDRESS, []) => Some(address_to_u256(vm.address)),
                (opcodes::CALLER, []) => Some(address_to_u256(vm.caller)),
                (opcodes::ORIGIN, []) => Some(address_to_u256(vm.origin)),
                (opcodes::CALLVALUE, []) => Some(U256::from(vm.value)),
                (opcodes::SLOAD, [slot]) => {
                    Some(vm.storage.storage.get(slot).copied().unwrap_or_default())
                }
                (opcodes::MLOAD, [offset]) => {
                    let offset = usize::try_from(*offset).ok()?;
                    let mut word = [0; 32];
                    if let Some(bytes) = vm.memory.memory.get(offset..) {
                        let len = bytes.len().min(32);
                        word[..len].copy_from_slice(&bytes[..len]);
                    }
                    Some(U256::from_be_bytes(word))
                }
                _ => None,
            }
        }
    };
    let [lhs, rhs] = args else { return None };
    Some(eval_binary(op, *lhs, *rhs))
}

#[cfg(test)]
fn eval_identifier(name: &str, env: &EvalEnv) -> Result<U256, String> {
    if let Some(local) = env.locals.get(name) {
        return Ok(*local);
    }

    match name {
        "msg.sender" => Ok(env.caller),
        "tx.origin" => Ok(env.origin),
        "address(this)" => Ok(env.address),
        "msg.value" => Ok(env.callvalue),
        "msg.data.length" => Ok(U256::from(env.calldata.len())),
        "block.number" => Ok(env.block_number),
        "block.timestamp" => Ok(env.timestamp),
        "block.chainid" => Ok(env.chainid),
        "block.gaslimit" => Ok(env.gaslimit),
        "block.basefee" => Ok(env.basefee),
        "block.coinbase" => Ok(env.coinbase),
        _ => {
            if let Some(index_str) = name.strip_prefix("arg") {
                if let Ok(index) = index_str.parse::<usize>() {
                    let offset = U256::from(4usize.saturating_add(index.saturating_mul(32)));
                    return Ok(read_calldata_word(&env.calldata, offset));
                }
            }
            Err(format!("unresolved identifier: {name}"))
        }
    }
}

fn eval_binary(op: BinaryOp, lhs: U256, rhs: U256) -> U256 {
    match op {
        BinaryOp::Add => lhs.wrapping_add(rhs),
        BinaryOp::Sub => lhs.wrapping_sub(rhs),
        BinaryOp::Mul => lhs.wrapping_mul(rhs),
        BinaryOp::Div => {
            if rhs.is_zero() {
                U256::ZERO
            } else {
                lhs / rhs
            }
        }
        BinaryOp::Mod => {
            if rhs.is_zero() {
                U256::ZERO
            } else {
                lhs % rhs
            }
        }
        BinaryOp::Exp => lhs.wrapping_pow(rhs),
        BinaryOp::Lt => u256_bool(lhs < rhs),
        BinaryOp::Le => u256_bool(lhs <= rhs),
        BinaryOp::Gt => u256_bool(lhs > rhs),
        BinaryOp::Ge => u256_bool(lhs >= rhs),
        BinaryOp::Eq => u256_bool(lhs == rhs),
        BinaryOp::Ne => u256_bool(lhs != rhs),
        BinaryOp::BitAnd => lhs & rhs,
        BinaryOp::BitOr => lhs | rhs,
        BinaryOp::BitXor => lhs ^ rhs,
        BinaryOp::Shl => {
            if rhs >= U256::from(256u16) {
                U256::ZERO
            } else {
                lhs.wrapping_shl(rhs.to::<usize>())
            }
        }
        BinaryOp::Shr => {
            if rhs >= U256::from(256u16) {
                U256::ZERO
            } else {
                lhs.wrapping_shr(rhs.to::<usize>())
            }
        }
        BinaryOp::LogicalAnd => u256_bool(!lhs.is_zero() && !rhs.is_zero()),
    }
}

#[cfg(test)]
fn eval_cast(ty: &SolidityType, value: U256) -> U256 {
    match ty.without_location() {
        SolidityType::Address => value & bit_mask(160),
        SolidityType::Bool => u256_bool(!value.is_zero()),
        SolidityType::Uint(bits) | SolidityType::Int(bits) => value & bit_mask(bits as usize),
        SolidityType::FixedBytes(bytes) => value & bit_mask((bytes as usize).saturating_mul(8)),
        _ => value,
    }
}

#[cfg(test)]
fn bit_mask(bits: usize) -> U256 {
    if bits == 0 {
        U256::ZERO
    } else if bits >= 256 {
        U256::MAX
    } else {
        (U256::from(1u8) << bits) - U256::from(1u8)
    }
}

fn u256_bool(value: bool) -> U256 {
    if value {
        U256::from(1u8)
    } else {
        U256::ZERO
    }
}

fn read_calldata_word(calldata: &[u8], offset: U256) -> U256 {
    let Ok(start) = usize::try_from(offset) else {
        return U256::ZERO;
    };
    if start >= calldata.len() {
        return U256::ZERO;
    }

    let mut word = [0u8; 32];
    let available = (calldata.len() - start).min(32);
    word[..available].copy_from_slice(&calldata[start..start + available]);
    U256::from_be_bytes(word)
}

fn address_to_u256(address: Address) -> U256 {
    let mut bytes = [0u8; 32];
    bytes[12..].copy_from_slice(address.as_slice());
    U256::from_be_bytes(bytes)
}

fn u256_to_address(value: U256) -> Address {
    let bytes = value.to_be_bytes::<32>();
    Address::from_slice(&bytes[12..32])
}

fn generate_random_env(rng: &mut SplitMix64) -> EvalEnv {
    let caller = address_to_u256(rng.next_address());
    let origin = address_to_u256(rng.next_address());
    let address = address_to_u256(rng.next_address());
    let callvalue = U256::from(rng.next_u128());

    // 4-byte selector + 4 ABI-encoded 32-byte argument words.
    let mut calldata = Vec::with_capacity(4 + 4 * 32);
    calldata.extend_from_slice(&(rng.next_u64() as u32).to_be_bytes());
    for _ in 0..4 {
        calldata.extend_from_slice(&rng.next_u256().to_be_bytes::<32>());
    }

    let mut storage = HashMap::new();
    for slot in 0u8..4 {
        storage.insert(U256::from(slot), rng.next_u256());
    }

    EvalEnv {
        caller,
        origin,
        address,
        callvalue,
        calldata,
        storage,
        #[cfg(test)]
        memory: HashMap::new(),
        #[cfg(test)]
        locals: HashMap::new(),
        #[cfg(test)]
        block_number: U256::from(1u8),
        #[cfg(test)]
        timestamp: U256::from(rng.next_u64()),
        #[cfg(test)]
        chainid: U256::from(1u8),
        #[cfg(test)]
        gaslimit: U256::from(1u8),
        #[cfg(test)]
        basefee: U256::from(1u8),
        #[cfg(test)]
        coinbase: *heimdall_vm::core::constants::COINBASE_ADDRESS,
    }
}

/// Deterministic SplitMix64 PRNG for reproducible differential verification inputs.
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_u128(&mut self) -> u128 {
        (u128::from(self.next_u64()) << 64) | u128::from(self.next_u64())
    }

    fn next_u256(&mut self) -> U256 {
        U256::from_limbs([self.next_u64(), self.next_u64(), self.next_u64(), self.next_u64()])
    }

    fn next_address(&mut self) -> Address {
        let mut bytes = [0u8; 20];
        bytes[0..8].copy_from_slice(&self.next_u64().to_be_bytes());
        bytes[8..16].copy_from_slice(&self.next_u64().to_be_bytes());
        bytes[16..20].copy_from_slice(&(self.next_u64() as u32).to_be_bytes());
        Address::from(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verifies_matching_arithmetic_and_calldata_expression() {
        // PUSH1 0x24, CALLDATALOAD (arg1), PUSH1 0x04, CALLDATALOAD (arg0), MUL,
        // PUSH1 0x07, ADD, STOP
        // Computes: (arg0 * arg1) + 7
        let bytecode = [
            0x60, 0x24, // PUSH1 0x24
            0x35, // CALLDATALOAD -> arg1
            0x60, 0x04, // PUSH1 0x04
            0x35, // CALLDATALOAD -> arg0
            0x02, // MUL
            0x60, 0x07, // PUSH1 0x07
            0x01, // ADD
            0x00, // STOP
        ];

        let expr = Expr::binary(
            BinaryOp::Add,
            Expr::binary(BinaryOp::Mul, Expr::identifier("arg0"), Expr::identifier("arg1")),
            Expr::Literal(U256::from(7u8)),
        );

        let report = verify_expr_against_bytecode(&bytecode, &expr, 16);
        assert_eq!(report.runs, 16);
        assert_eq!(report.agreements, 16);
        assert!(report.mismatches.is_empty());
        assert_eq!(report.inconclusive, 0);
    }

    #[test]
    fn verifies_matching_bitwise_and_return_expression() {
        // PUSH1 0x24, CALLDATALOAD (arg1), PUSH1 0x04, CALLDATALOAD (arg0), XOR,
        // PUSH1 0x08, SHR, PUSH1 0x00, MSTORE, PUSH1 0x20, PUSH1 0x00, RETURN
        // Computes: (arg0 ^ arg1) >> 8 and returns it in returndata.
        let bytecode = [
            0x60, 0x24, // PUSH1 0x24
            0x35, // CALLDATALOAD -> arg1
            0x60, 0x04, // PUSH1 0x04
            0x35, // CALLDATALOAD -> arg0
            0x18, // XOR
            0x60, 0x08, // PUSH1 0x08
            0x1c, // SHR -> (arg0 ^ arg1) >> 8
            0x60, 0x00, // PUSH1 0x00
            0x52, // MSTORE
            0x60, 0x20, // PUSH1 0x20
            0x60, 0x00, // PUSH1 0x00
            0xf3, // RETURN
        ];

        let expr = Expr::binary(
            BinaryOp::Shr,
            Expr::binary(BinaryOp::BitXor, Expr::identifier("arg0"), Expr::identifier("arg1")),
            Expr::Literal(U256::from(8u8)),
        );

        let report = verify_expr_against_bytecode(&bytecode, &expr, 16);
        assert_eq!(report.runs, 16);
        assert_eq!(report.agreements, 16);
        assert!(report.mismatches.is_empty());
        assert_eq!(report.inconclusive, 0);
    }

    #[test]
    fn catches_corrupted_expression_as_mismatch() {
        // Bytecode computes: arg0 * arg1
        let bytecode = [
            0x60, 0x24, // PUSH1 0x24
            0x35, // CALLDATALOAD -> arg1
            0x60, 0x04, // PUSH1 0x04
            0x35, // CALLDATALOAD -> arg0
            0x02, // MUL
            0x00, // STOP
        ];

        // Corrupted lifted expression: 11 * 11 instead of arg0 * arg1
        let corrupted = Expr::Binary {
            op: BinaryOp::Mul,
            lhs: Box::new(Expr::Literal(U256::from(11u8))),
            rhs: Box::new(Expr::Literal(U256::from(11u8))),
        };

        let report = verify_expr_against_bytecode(&bytecode, &corrupted, 16);
        assert_eq!(report.runs, 16);
        assert_eq!(report.agreements, 0);
        assert_eq!(report.mismatches.len(), 16);
        assert_eq!(report.inconclusive, 0);
    }

    #[test]
    fn verifies_storage_and_environment_builtins() {
        // PUSH1 0x01, SLOAD, CALLER, ADD, STOP
        // Computes: storage[1] + msg.sender
        let bytecode = [
            0x60, 0x01, // PUSH1 0x01
            0x54, // SLOAD
            0x33, // CALLER
            0x01, // ADD
            0x00, // STOP
        ];

        let expr = Expr::binary(
            BinaryOp::Add,
            Expr::StorageAccess(Box::new(StoragePath::Slot {
                slot: Box::new(Expr::Literal(U256::from(1u8))),
            })),
            Expr::identifier("msg.sender"),
        );

        let report = verify_expr_against_bytecode(&bytecode, &expr, 16);
        assert_eq!(report.runs, 16);
        assert_eq!(report.agreements, 16);
        assert!(report.mismatches.is_empty());
        assert_eq!(report.inconclusive, 0);
    }

    #[test]
    fn verifies_loop_header_branch_and_body_write_operands() {
        use heimdall_vm::core::{
            context::analyze_contextual,
            control_flow::analyze_contextual_control_flow,
            opcodes::{self, WrappedOpcode},
            program::Program,
            ssa::build_contextual_ssa,
            HardFork,
        };

        // Stack at header is [i]. Test i < 3, then write storage[i] = i and increment i.
        let code = [
            opcodes::PUSH0,
            opcodes::JUMPDEST,
            opcodes::PUSH1,
            3,
            opcodes::DUP2,
            opcodes::LT,
            opcodes::PUSH1,
            10,
            opcodes::JUMPI,
            opcodes::STOP,
            opcodes::JUMPDEST,
            opcodes::DUP1,
            opcodes::DUP1,
            opcodes::SSTORE,
            opcodes::PUSH1,
            1,
            opcodes::ADD,
            opcodes::PUSH1,
            1,
            opcodes::JUMP,
        ];
        let program = Program::decode(&code, HardFork::Latest);
        let cfg = analyze_contextual(&program);
        let flow = analyze_contextual_control_flow(&cfg);
        let ssa = build_contextual_ssa(&program, &cfg);
        let region = flow.natural_loops.first().expect("natural loop");
        assert_eq!(region.members.len(), 2);

        for point in &region.members {
            let start = program.blocks[point.block.index()].start_pc;
            for i in [0u64, 1, 2, 3, 10, u64::MAX] {
                let mut vm =
                    VM::new(&code, &[], Address::ZERO, Address::ZERO, Address::ZERO, 0, u128::MAX)
                        .with_hardfork(HardFork::Latest);
                vm.instruction = start as u128 + 1;
                vm.stack.push(U256::from(i), WrappedOpcode::default());
                assert_eq!(
                    super::verify_ssa_block(&program, point, &ssa, &mut vm),
                    VerifyOutcome::Agree
                );
            }
        }
    }
}
