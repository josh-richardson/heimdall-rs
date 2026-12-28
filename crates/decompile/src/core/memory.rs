use std::{
    collections::BTreeMap,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
};

use alloy::primitives::U256;
use heimdall_vm::core::{
    opcodes::{self, WrappedInput, WrappedOpcode},
    vm::Instruction,
};

use super::{
    ir::{BinaryOp, Expr},
    types::SolidityType,
};

const MAX_RECOVERED_BYTES: u64 = 1024;

/// A byte retains its position in the EVM word that supplied it. Overlapping
/// writes replace only the bytes they touch, including the low byte of MSTORE8.
#[derive(Clone, Debug)]
struct Byte {
    word: Arc<Expr>,
    index: u8,
}

#[derive(Clone, Debug)]
pub(super) struct Segment {
    word: Arc<Expr>,
    first: u8,
    len: u8,
}

impl Segment {
    fn full_word(&self) -> bool {
        self.first == 0 && self.len == 32
    }

    fn value(&self) -> Expr {
        let trailing_bits = usize::from(32 - self.first - self.len) * 8;
        if let Expr::Literal(value) = self.word.as_ref() {
            let value = value.wrapping_shr(trailing_bits);
            let mask = U256::MAX.wrapping_shr(256 - usize::from(self.len) * 8);
            return Expr::Literal(value & mask);
        }
        let word = self.word.as_ref().clone();
        if trailing_bits == 0 {
            word
        } else {
            Expr::binary(BinaryOp::Shr, word, Expr::Literal(U256::from(trailing_bits)))
        }
    }

    fn packed(&self) -> Expr {
        let cast = |ty, value| Expr::Cast { ty, value: Box::new(value) };
        let narrow = cast(SolidityType::Uint(u16::from(self.len) * 8), self.value());
        cast(SolidityType::FixedBytes(self.len), narrow)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct MemorySpan(Vec<Segment>);

impl MemorySpan {
    fn word(&self) -> Option<Expr> {
        if let [segment] = self.0.as_slice() {
            if segment.full_word() {
                return Some(segment.value());
            }
        }
        if let Some(literal) = self.literal_bytes() {
            return (literal.len() == 32).then(|| Expr::Literal(U256::from_be_slice(&literal)));
        }
        let mut remaining = 32u8;
        let mut value = Expr::Literal(U256::ZERO);
        for segment in &self.0 {
            remaining = remaining.checked_sub(segment.len)?;
            let chunk = Expr::Cast {
                ty: SolidityType::Uint(256),
                value: Box::new(Expr::Cast {
                    ty: SolidityType::Uint(u16::from(segment.len) * 8),
                    value: Box::new(segment.value()),
                }),
            };
            let shifted =
                Expr::binary(BinaryOp::Shl, chunk, Expr::Literal(U256::from(remaining * 8)));
            value = Expr::binary(BinaryOp::BitOr, value, shifted);
        }
        (remaining == 0).then_some(value)
    }

    pub(crate) fn words(&self) -> Option<Vec<Expr>> {
        self.0.iter().all(Segment::full_word).then(|| self.0.iter().map(Segment::value).collect())
    }

    pub(crate) fn packed(&self) -> Expr {
        Expr::Call {
            callee: "abi.encodePacked".to_string(),
            args: self.0.iter().map(Segment::packed).collect(),
        }
    }

    pub(crate) fn literal_bytes(&self) -> Option<Vec<u8>> {
        let mut bytes = Vec::new();
        for segment in &self.0 {
            let Expr::Literal(value) = segment.value() else { return None };
            bytes.extend_from_slice(&value.to_be_bytes::<32>()[32 - usize::from(segment.len)..]);
        }
        Some(bytes)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ReadRange {
    offset: Option<Address>,
    size: Option<u64>,
}

/// Point-in-time memory for one trace path. An address becomes usable only when
/// its provenance fixes its numeric value. In particular, MLOAD(0x40) follows
/// preceding stores and each proven allocation bump yields a distinct base.
/// No offset is inferred from the VM's sample calldata.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Base {
    Absolute,
    Allocation(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Address {
    base: Base,
    offset: u64,
}

impl Address {
    fn absolute(offset: u64) -> Self {
        Self { base: Base::Absolute, offset }
    }

    fn add(self, delta: u64) -> Option<Self> {
        Some(Self { offset: self.offset.checked_add(delta)?, ..self })
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct TraceMemory {
    bytes: BTreeMap<Address, Byte>,
    allocations: BTreeMap<(u8, usize), Address>,
    allocator: Option<Address>,
    next_allocation: u32,
    recognize_allocator: bool,
    allocator_is_observable: Arc<AtomicBool>,
    allocator_initialized: Arc<AtomicBool>,
    opaque_reads: Arc<Mutex<Vec<ReadRange>>>,
    /// Cloning WrappedOpcode shares its inner Arc. Each executed MLOAD/SHA3
    /// has a fresh first operand Arc, even when its offset expression repeats.
    results: BTreeMap<(u8, usize), (WrappedOpcode, Expr)>,
    /// Return buffer written by the only call seen on this path.
    return_word: Option<(Address, u128)>,
    /// Full return-data copy whose bytes can be forwarded by REVERT.
    revert_data: Option<(Address, u128)>,
    returndata_seen: bool,
}

fn capture_key(operation: &WrappedOpcode) -> Option<(u8, usize)> {
    if !matches!(operation.opcode, opcodes::MLOAD | opcodes::SHA3) {
        return None;
    }
    let WrappedInput::Opcode(input) = operation.inputs.first()? else { return None };
    Some((operation.opcode, Arc::as_ptr(input) as usize))
}

impl TraceMemory {
    pub(crate) fn new(recognize_allocator: bool) -> Self {
        Self { recognize_allocator, ..Self::default() }
    }

    pub(crate) fn allocator_writes_are_dead(&self) -> bool {
        self.allocator_initialized.load(Ordering::Relaxed) &&
            !self.allocator_is_observable.load(Ordering::Relaxed)
    }

    pub(crate) fn preserve_store(&self, offset: u64) -> bool {
        self.opaque_reads.lock().expect("memory read ranges poisoned").iter().any(
            |ReadRange { offset: start, size }| {
                if let Some(Address { base: Base::Absolute, offset: start }) = start {
                    offset.saturating_add(32) > *start &&
                        size.and_then(|size| start.checked_add(size))
                            .is_none_or(|end| offset < end)
                } else {
                    true
                }
            },
        )
    }

    fn record_opaque_read(&self, offset: Option<Address>, size: Option<u64>) {
        if size != Some(0) {
            let mut reads = self.opaque_reads.lock().expect("memory read ranges poisoned");
            let range = ReadRange { offset, size };
            if !reads.contains(&range) {
                reads.push(range);
            }
        }
    }

    fn record_allocator_read(&self, offset: Option<Address>, size: Option<u64>) {
        if Self::may_overlap_allocator(offset, size) {
            self.allocator_is_observable.store(true, Ordering::Relaxed);
        }
    }

    fn may_overlap_allocator(offset: Option<Address>, size: Option<u64>) -> bool {
        if size == Some(0) {
            return false;
        }
        let Some(Address { base: Base::Absolute, offset }) = offset else { return true };
        offset < 96 && size.and_then(|size| offset.checked_add(size)).is_none_or(|end| end > 64)
    }

    fn pointer(&self, operation: &WrappedOpcode) -> Option<Address> {
        capture_key(operation).and_then(|key| self.allocations.get(&key)).copied()
    }

    fn resolve_address(&self, operation: &WrappedOpcode) -> Option<Address> {
        if let Some(address) = self.pointer(operation) {
            return Some(address);
        }
        if let Some(address) = self.address(operation) {
            return Some(Address::absolute(address));
        }
        let [WrappedInput::Opcode(lhs), WrappedInput::Opcode(rhs)] = operation.inputs.as_slice()
        else {
            return None;
        };
        match operation.opcode {
            opcodes::ADD => {
                let (base, offset) = if let Some(value) = self.address(rhs) {
                    (lhs, value)
                } else {
                    (rhs, self.address(lhs)?)
                };
                self.resolve_address(base)?.add(offset)
            }
            opcodes::SUB => {
                let base = self.resolve_address(lhs)?;
                Some(Address { offset: base.offset.checked_sub(self.address(rhs)?)?, ..base })
            }
            _ => None,
        }
    }

    fn allocator_update(&mut self, value: &WrappedOpcode) -> Option<Address> {
        let constant = self.address(value);
        if constant == Some(0x80) || constant == Some(0x60) {
            self.allocator_initialized.store(true, Ordering::Relaxed);
            return constant.map(Address::absolute);
        }
        let old = self.allocator?;
        if let Some(constant) = constant {
            return (old.base == Base::Absolute && constant > old.offset)
                .then(|| Address::absolute(constant));
        }
        let [WrappedInput::Opcode(lhs), WrappedInput::Opcode(rhs)] = value.inputs.as_slice() else {
            return None;
        };
        if value.opcode == opcodes::ADD &&
            (self.resolve_address(lhs) == Some(old) || self.resolve_address(rhs) == Some(old))
        {
            let allocation = self.next_allocation;
            self.next_allocation = allocation.checked_add(1)?;
            return Some(Address { base: Base::Allocation(allocation), offset: 0 });
        }
        None
    }

    pub(crate) fn expr(&self, opcode: &WrappedOpcode) -> Expr {
        Expr::from_opcode_with(opcode, &|operation| {
            if let Some((_, expr)) = capture_key(operation).and_then(|key| self.results.get(&key)) {
                return Some(expr.clone());
            }
            let callee = match operation.opcode {
                opcodes::BYTE => "byte",
                opcodes::ADDMOD => "addmod",
                opcodes::MULMOD => "mulmod",
                opcodes::SAR => "sar",
                opcodes::SDIV => "sdiv",
                opcodes::SMOD => "smod",
                opcodes::SLT => "slt",
                opcodes::SGT => "sgt",
                _ => return None,
            };
            Some(Expr::Call {
                callee: callee.to_string(),
                args: operation
                    .inputs
                    .iter()
                    .map(|operand| match operand {
                        WrappedInput::Raw(value) => Expr::Literal(*value),
                        WrappedInput::Opcode(op) => self.expr(op),
                    })
                    .collect(),
            })
        })
    }

    /// The small evaluator accepts only operations with unambiguous EVM
    /// semantics. The presentation IR deliberately merges some signed and
    /// unsigned opcodes, so it cannot establish memory aliasing.
    fn constant(&self, opcode: &WrappedOpcode) -> Option<U256> {
        if let Some((_, Expr::Literal(value))) =
            capture_key(opcode).and_then(|key| self.results.get(&key))
        {
            return Some(*value);
        }
        let input = |index| match opcode.inputs.get(index)? {
            WrappedInput::Raw(value) => Some(*value),
            WrappedInput::Opcode(operation) => self.constant(operation),
        };
        match opcode.opcode {
            opcodes::PUSH0 => Some(U256::ZERO),
            opcodes::PUSH1..=opcodes::PUSH32 => input(0),
            opcodes::ADD => Some(input(0)?.wrapping_add(input(1)?)),
            opcodes::SUB => Some(input(0)?.wrapping_sub(input(1)?)),
            opcodes::MUL => Some(input(0)?.wrapping_mul(input(1)?)),
            opcodes::AND => Some(input(0)? & input(1)?),
            opcodes::OR => Some(input(0)? | input(1)?),
            opcodes::BYTE => {
                let index = usize::try_from(input(0)?).unwrap_or(32);
                Some(U256::from(input(1)?.to_be_bytes::<32>().get(index).copied().unwrap_or(0)))
            }
            opcodes::SHL => Some(input(1)?.wrapping_shl(input(0)?.try_into().unwrap_or(256))),
            opcodes::SHR => Some(input(1)?.wrapping_shr(input(0)?.try_into().unwrap_or(256))),
            _ => None,
        }
    }

    pub(crate) fn address(&self, opcode: &WrappedOpcode) -> Option<u64> {
        if opcode.opcode == opcodes::SUB {
            if let [WrappedInput::Opcode(lhs), WrappedInput::Opcode(rhs)] = opcode.inputs.as_slice()
            {
                if let Some((lhs, rhs)) = self.resolve_address(lhs).zip(self.resolve_address(rhs)) {
                    if lhs.base == rhs.base {
                        return lhs.offset.checked_sub(rhs.offset);
                    }
                }
            }
        }
        self.constant(opcode)?.try_into().ok()
    }

    #[cfg(test)]
    fn span(&self, offset: u64, size: u64) -> Option<MemorySpan> {
        self.span_at(Address::absolute(offset), size)
    }

    fn span_at(&self, address: Address, size: u64) -> Option<MemorySpan> {
        if size > MAX_RECOVERED_BYTES {
            return None;
        }
        let mut segments: Vec<Segment> = Vec::new();
        for offset in address.offset..address.offset.checked_add(size)? {
            let byte = self.bytes.get(&Address { offset, ..address })?;
            if let Some(last) = segments.last_mut() {
                if Arc::ptr_eq(&last.word, &byte.word) && last.first + last.len == byte.index {
                    last.len += 1;
                    continue;
                }
            }
            segments.push(Segment { word: Arc::clone(&byte.word), first: byte.index, len: 1 });
        }
        Some(MemorySpan(segments))
    }

    pub(crate) fn read_at(
        &self,
        offset: &WrappedOpcode,
        delta: u64,
        size: u64,
    ) -> Option<MemorySpan> {
        self.span_at(self.resolve_address(offset)?.add(delta)?, size)
    }

    pub(crate) fn read(&self, offset: &WrappedOpcode, size: &WrappedOpcode) -> Option<MemorySpan> {
        let size = self.address(size)?;
        self.span_at(
            if size == 0 { Address::absolute(0) } else { self.resolve_address(offset)? },
            size,
        )
    }

    pub(crate) fn return_word(&self, offset: &WrappedOpcode) -> Option<Expr> {
        let (start, pc) = self.return_word?;
        if self.resolve_address(offset)? != start {
            return None;
        }
        Some(Expr::Call {
            callee: super::typed_calls::RESULT_WORD.to_owned(),
            args: vec![Expr::Literal(U256::from(pc)), self.expr(offset)],
        })
    }

    pub(crate) fn bubble_revert(
        &self,
        offset: &WrappedOpcode,
        size: &WrappedOpcode,
    ) -> Option<Expr> {
        let (start, pc) = self.revert_data?;
        if self.resolve_address(offset)? != start || size.opcode != opcodes::RETURNDATASIZE {
            return None;
        }
        Some(Expr::Call {
            callee: super::typed_calls::BUBBLE.to_owned(),
            args: vec![Expr::Literal(U256::from(pc))],
        })
    }

    fn clobber(&mut self, offset: Option<Address>, size: Option<u64>) {
        if size == Some(0) {
            return;
        }
        // The entire copy is required for bubbling. Its length is unknown.
        self.revert_data = None;
        self.return_word = self.return_word.filter(|(word, _)| {
            offset.zip(size).is_some_and(|(start, size)| {
                start.base == word.base &&
                    (start.offset.saturating_add(size) <= word.offset ||
                        word.offset.saturating_add(32) <= start.offset)
            })
        });
        if Self::may_overlap_allocator(offset, size) {
            self.allocator = None;
        }
        match offset.zip(size).and_then(|(start, size)| Some((start, start.add(size)?))) {
            // Different unresolved bases may overlap each other or absolute memory.
            Some((start, end)) => self.bytes.retain(|address, _| {
                address.base == start.base && !(start.offset..end.offset).contains(&address.offset)
            }),
            None => {
                if let Some(start) = offset.filter(|_| size.is_none()) {
                    self.bytes.retain(|address, _| {
                        address.base == start.base && address.offset < start.offset
                    });
                } else {
                    self.bytes.clear();
                }
            }
        }
    }

    /// Observe the operation after clients read its input ranges (CALL can
    /// overwrite an overlapping output buffer).
    pub(crate) fn observe(&mut self, instruction: &Instruction) {
        use opcodes::*;
        let inputs = &instruction.input_operations;
        let address =
            |this: &Self, index| inputs.get(index).and_then(|op| this.resolve_address(op));
        let size = |this: &Self, index| inputs.get(index).and_then(|op| this.address(op));
        let read_range = match instruction.opcode {
            SHA3 | RETURN | REVERT | LOG0..=LOG4 => Some((0, 1)),
            CALL | CALLCODE => Some((3, 4)),
            DELEGATECALL | STATICCALL => Some((2, 3)),
            CREATE | CREATE2 => Some((1, 2)),
            MCOPY => Some((1, 2)),
            _ => None,
        };
        if let Some((offset, len)) = read_range {
            let start = address(self, offset);
            let len = size(self, len);
            self.record_allocator_read(start, len);
            if matches!(
                instruction.opcode,
                SHA3 | RETURN | CALL | CALLCODE | DELEGATECALL | STATICCALL
            ) && len != Some(0) &&
                start.zip(len).and_then(|(start, len)| self.span_at(start, len)).is_none()
            {
                self.record_opaque_read(start, len);
            }
        }
        if instruction.opcode == MSIZE {
            self.record_allocator_read(None, None);
        }
        match instruction.opcode {
            MSTORE | MSTORE8 => {
                let dest = address(self, 0);
                let first = if instruction.opcode == MSTORE8 { 31 } else { 0 };
                let Some(value) = inputs.get(1) else { return };
                let alloc = if self.recognize_allocator &&
                    instruction.opcode == MSTORE &&
                    dest == Some(Address::absolute(64))
                {
                    self.allocator_update(value)
                } else {
                    None
                };
                let word =
                    Arc::new(self.constant(value).map_or_else(|| self.expr(value), Expr::Literal));
                self.clobber(dest, Some(u64::from(32 - first)));
                if let Some(alloc) = alloc {
                    self.allocator = Some(alloc);
                }
                let Some(dest) = dest else { return };
                for (relative, index) in (0..).zip(first..32) {
                    if let Some(address) = dest.add(relative) {
                        self.bytes.insert(address, Byte { word: Arc::clone(&word), index });
                    }
                }
            }
            MLOAD | SHA3 => {
                let Some(result) = instruction.output_operations.first() else { return };
                let Some(key) = capture_key(result) else { return };
                let expr = if instruction.opcode == MLOAD {
                    let offset = address(self, 0);
                    let value = offset
                        .and_then(|offset| self.span_at(offset, 32))
                        .and_then(|span| span.word());
                    if let Some(allocator) = self
                        .allocator
                        .filter(|_| offset == Some(Address::absolute(64)) && value.is_some())
                    {
                        self.allocations.insert(key, allocator);
                    } else {
                        self.record_allocator_read(offset, Some(32));
                    }
                    Some(value.unwrap_or_else(|| {
                        self.record_opaque_read(offset, Some(32));
                        self.return_word(&inputs[0]).unwrap_or_else(|| Expr::Call {
                            callee: "mload".to_string(),
                            args: vec![self.expr(&inputs[0])],
                        })
                    }))
                } else {
                    let span = inputs
                        .first()
                        .zip(inputs.get(1))
                        .and_then(|(offset, size)| self.read(offset, size));
                    let preimage = span.map(|span| {
                        span.words()
                            .filter(|words| !words.is_empty())
                            .unwrap_or_else(|| vec![span.packed()])
                    });
                    let offset = self.expr(&inputs[0]);
                    let size = self.expr(&inputs[1]);
                    Some(if let Some(preimage) = preimage {
                        Expr::Keccak {
                            offset: Box::new(offset),
                            size: Box::new(size),
                            preimage: Some(preimage),
                        }
                    } else {
                        // This hash's read failed at the actual instruction. Do not let
                        // later writes supply a speculative preimage during postprocessing.
                        Expr::Call {
                            callee: "keccak256".to_string(),
                            args: vec![Expr::slice(
                                "memory",
                                offset.clone(),
                                Expr::binary(BinaryOp::Add, offset, size),
                            )],
                        }
                    })
                };
                if let Some(expr) = expr {
                    self.results.insert(key, (result.clone(), expr));
                }
            }
            MCOPY => {
                // Capture first: MCOPY permits overlapping source and destination.
                let copy = address(self, 1).zip(size(self, 2)).and_then(|(source, size)| {
                    if size > MAX_RECOVERED_BYTES {
                        return None;
                    }
                    Some(
                        (source.offset..source.offset.checked_add(size)?)
                            .map(|offset| self.bytes.get(&Address { offset, ..source }).cloned())
                            .collect::<Vec<_>>(),
                    )
                });
                let dest = address(self, 0);
                self.clobber(dest, size(self, 2));
                if let Some((dest, copy)) = dest.zip(copy) {
                    for (index, byte) in copy.into_iter().enumerate() {
                        if let Some((offset, byte)) = dest.add(index as u64).zip(byte) {
                            self.bytes.insert(offset, byte);
                        }
                    }
                }
            }
            RETURNDATACOPY => {
                let destination = address(self, 0);
                let current_call = self.return_word.map(|(_, pc)| pc);
                self.clobber(destination, size(self, 2));
                if size(self, 1) == Some(0) && inputs[2].opcode == RETURNDATASIZE {
                    self.revert_data = destination.zip(current_call);
                }
            }
            CALLDATACOPY | CODECOPY => self.clobber(address(self, 0), size(self, 2)),
            EXTCODECOPY => self.clobber(address(self, 1), size(self, 3)),
            CALL | CALLCODE | DELEGATECALL | STATICCALL => {
                let output_index =
                    if matches!(instruction.opcode, CALL | CALLCODE) { 5 } else { 4 };
                let destination = address(self, output_index);
                let size = size(self, output_index + 1);
                self.clobber(destination, size);
                self.return_word = if !self.returndata_seen &&
                    size == Some(32) &&
                    matches!(instruction.opcode, CALL | STATICCALL)
                {
                    destination.map(|start| (start, instruction.instruction))
                } else {
                    None
                };
                self.returndata_seen = true;
                self.revert_data = None;
            }
            CREATE | CREATE2 => {
                self.returndata_seen = true;
                self.return_word = None;
                self.revert_data = None;
            }
            RETURNDATASIZE => self.returndata_seen = true,
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use opcodes::*;

    fn op(opcode: u8, inputs: &[WrappedOpcode]) -> WrappedOpcode {
        WrappedOpcode::new(
            opcode,
            inputs.iter().map(|input| WrappedInput::Opcode(Arc::new(input.clone()))).collect(),
        )
    }

    fn literal(value: u64) -> WrappedOpcode {
        WrappedOpcode::new(PUSH32, vec![WrappedInput::Raw(U256::from(value))])
    }

    fn observe(memory: &mut TraceMemory, opcode: u8, inputs: &[WrappedOpcode]) -> WrappedOpcode {
        let output = op(opcode, inputs);
        memory.observe(&Instruction {
            instruction: 0,
            opcode,
            inputs: Vec::new(),
            outputs: Vec::new(),
            input_operations: inputs.to_vec(),
            output_operations: vec![output.clone()],
        });
        output
    }

    #[test]
    fn overlapping_stores_and_mstore8_overwrite_only_their_bytes() {
        let mut memory = TraceMemory::default();
        let ones = WrappedOpcode::new(PUSH32, vec![WrappedInput::Raw(U256::MAX)]);
        observe(&mut memory, MSTORE, &[literal(128), ones]);
        observe(&mut memory, MSTORE, &[literal(132), literal(0)]);
        observe(&mut memory, MSTORE8, &[literal(131), literal(0x102)]);
        let span = memory.span(128, 8).unwrap();
        assert_eq!(span.literal_bytes().unwrap(), [0xff, 0xff, 0xff, 2, 0, 0, 0, 0]);
        assert!(span.words().is_none());
    }

    #[test]
    fn captured_loads_and_hashes_survive_later_writes() {
        let mut memory = TraceMemory::new(true);
        observe(&mut memory, MSTORE, &[literal(64), literal(128)]);
        let first = observe(&mut memory, MLOAD, &[literal(64)]);
        observe(&mut memory, MSTORE, &[literal(64), op(ADD, &[first.clone(), literal(32)])]);
        let second = observe(&mut memory, MLOAD, &[literal(64)]);
        assert_eq!(memory.address(&first), Some(128));
        assert_eq!(memory.address(&second), Some(160));

        observe(&mut memory, MSTORE, &[first.clone(), literal(10)]);
        observe(&mut memory, MSTORE, &[second, literal(20)]);
        let hash = observe(&mut memory, SHA3, &[first.clone(), literal(32)]);
        observe(&mut memory, MSTORE, &[first, literal(30)]);
        assert!(matches!(
            memory.expr(&hash),
            Expr::Keccak { preimage: Some(words), .. } if words == [Expr::Literal(U256::from(10))]
        ));
        assert!(memory.allocator_writes_are_dead());
    }

    #[test]
    fn symbolic_allocations_have_distinct_bases_but_may_alias() {
        let mut memory = TraceMemory::new(true);
        observe(&mut memory, MSTORE, &[literal(64), literal(128)]);
        let start = observe(&mut memory, MLOAD, &[literal(64)]);
        let dynamic_len = op(CALLDATALOAD, &[literal(4)]);
        observe(&mut memory, MSTORE, &[literal(64), op(ADD, &[start, dynamic_len.clone()])]);
        let first = observe(&mut memory, MLOAD, &[literal(64)]);
        observe(&mut memory, MSTORE, &[literal(64), op(ADD, &[first.clone(), dynamic_len])]);
        let second = observe(&mut memory, MLOAD, &[literal(64)]);

        let from = op(ADD, &[first, literal(4)]);
        let to = op(ADD, &[second, literal(4)]);
        assert_ne!(memory.resolve_address(&from), memory.resolve_address(&to));
        let end = op(ADD, &[from.clone(), literal(32)]);
        let size = op(SUB, &[end, from.clone()]);

        observe(&mut memory, MSTORE, &[from.clone(), literal(1)]);
        assert_eq!(
            memory.read(&from, &size).unwrap().words(),
            Some(vec![Expr::Literal(U256::from(1))])
        );
        assert!(memory.read(&to, &size).is_none());
        observe(&mut memory, MSTORE, &[to, literal(2)]);
        assert!(memory.read(&from, &size).is_none());
    }

    #[test]
    fn arbitrary_memory_alias_invalidates_values_instead_of_using_sample_offsets() {
        let mut memory = TraceMemory::default();
        observe(&mut memory, MSTORE, &[literal(64), literal(128)]);
        observe(&mut memory, MSTORE, &[op(CALLDATALOAD, &[literal(4)]), literal(1)]);
        assert!(memory.span(64, 32).is_none());
        assert!(!memory.allocator_writes_are_dead());
    }

    async fn analyze_program(code: &str) -> Vec<crate::core::ir::Statement> {
        use std::time::{Duration, Instant};

        use alloy::primitives::Address;
        use heimdall_common::utils::strings::decode_hex;
        use heimdall_vm::core::vm::VM;

        use crate::{
            core::analyze::{Analyzer, AnalyzerType},
            interfaces::AnalyzedFunction,
        };

        let code = decode_hex(code).unwrap();
        let mut vm = VM::new(&code, &[], Address::ZERO, Address::ZERO, Address::ZERO, 0, u128::MAX);
        let (trace, _) = vm.symbolic_exec(Instant::now() + Duration::from_secs(2)).unwrap();
        Analyzer::new(AnalyzerType::Solidity, true, AnalyzedFunction::new("12345678", false))
            .with_solidity_allocator(true)
            .analyze(trace)
            .await
            .unwrap()
            .statements
    }

    #[tokio::test]
    async fn recovers_return_at_allocator_pointer_and_drops_dead_allocator_write() {
        use crate::core::ir::{RenderTarget, Statement};

        // mstore(0x40, 0x80); mstore(mload(0x40), calldataload(4)); return(mload(0x40), 32)
        let statements = analyze_program("6080604052600435604051526020604051f3").await;
        assert!(statements.iter().any(|statement| matches!(statement, Statement::Return(_))));
        let source = statements
            .iter()
            .map(|statement| statement.render(RenderTarget::Solidity))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(source.contains("return arg0;"), "{source}");
        assert!(!source.contains("memory[0x40]"), "{source}");
    }

    #[tokio::test]
    async fn recovers_call_selector_and_arguments_at_allocator_pointer() {
        use crate::core::ir::Statement;

        let statements = analyze_program(concat!(
            "6080604052",                       // mstore(0x40, 0x80)
            "631234567860e01b60405152",         // mstore(mload(0x40), 0x12345678 << 224)
            "60043560405160040152",             // mstore(mload(0x40) + 4, calldataload(4))
            "6000600060246040516000602a5af100", // call(gas(), 0x2a, 0, mload(0x40), 36, 0, 0)
        ))
        .await;
        assert!(
            statements.iter().any(|statement| matches!(
                statement,
                Statement::ExternalCall { function, args, .. }
                    if function == "Unresolved_12345678" && args == &[Expr::identifier("arg0")]
            )),
            "{statements:?}"
        );
    }
}
