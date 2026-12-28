//! Contract-wide packed storage recovery. Layouts are accepted only when every access to a
//! physical word fits the same non-overlapping set of fields.

use alloy::primitives::U256;
use hashbrown::HashMap;

use crate::{
    core::{
        ir::{BinaryOp, Expr, Statement, StoragePath},
        types::SolidityType,
    },
    interfaces::AnalyzedFunction,
};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct Field {
    offset: u16,
    width: u16,
}

impl Field {
    fn mask(self) -> U256 {
        low_mask(self.width) << usize::from(self.offset)
    }

    fn ty(self) -> SolidityType {
        SolidityType::Uint(self.width)
    }

    fn access(self, parent: &StoragePath) -> Expr {
        Expr::StorageAccess(Box::new(StoragePath::PackedField {
            parent: Box::new(parent.clone()),
            bit_offset: self.offset,
            bit_width: self.width,
        }))
    }

    fn from_mask(mask: U256) -> Option<Self> {
        let offset = mask.trailing_zeros() as u16;
        let width = mask.count_ones() as u16;
        let field = Self { offset, width };
        (width > 0 &&
            width < 256 &&
            width.is_multiple_of(8) &&
            offset.is_multiple_of(8) &&
            field.mask() == mask)
            .then_some(field)
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct LayoutField {
    pub slot: u16,
    pub offset: u16,
    pub width: u16,
    pub address: bool,
}

impl LayoutField {
    fn range(self) -> Field {
        Field { offset: self.offset, width: self.width }
    }

    pub(crate) fn ty(self) -> SolidityType {
        if self.address {
            SolidityType::Address
        } else {
            self.range().ty()
        }
    }

    pub(crate) fn member(self) -> String {
        format!("field_{}", usize::from(self.slot) * 32 + usize::from(self.offset / 8))
    }
}

#[derive(Clone, Debug)]
pub(crate) struct PackedLayout {
    pub fields: Vec<LayoutField>,
    pub collection: bool,
    shape: StoragePath,
}

impl PackedLayout {
    pub(crate) fn field(
        &self,
        parent: &StoragePath,
        offset: u16,
        width: u16,
    ) -> Option<LayoutField> {
        let slot = physical_offset(parent)?;
        self.fields
            .iter()
            .copied()
            .find(|field| field.slot == slot && field.offset == offset && field.width == width)
    }

    pub(crate) fn struct_name(root: &Expr) -> String {
        let Expr::Literal(slot) = root else { unreachable!("layout roots are literal") };
        format!("StorageSlot{slot}")
    }
}

fn low_mask(width: u16) -> U256 {
    if width == 0 {
        U256::ZERO
    } else {
        U256::MAX >> usize::from(256 - width)
    }
}

fn width(ty: &SolidityType) -> Option<u16> {
    match ty {
        SolidityType::Uint(width) if (8..256).contains(width) && width.is_multiple_of(8) => {
            Some(*width)
        }
        SolidityType::Address => Some(160),
        _ => None,
    }
}

fn power_shift(expr: &Expr) -> Option<u16> {
    let Expr::Literal(value) = expr else { return None };
    (value.count_ones() == 1).then(|| value.trailing_zeros() as u16)
}

fn split_shift(expr: &Expr) -> (&Expr, u16) {
    match expr {
        Expr::Binary { op: BinaryOp::Shr, lhs, rhs } => {
            if let Expr::Literal(offset) = &**rhs {
                if let Ok(offset) = u16::try_from(*offset) {
                    return (lhs, offset);
                }
            }
        }
        Expr::Binary { op: BinaryOp::Div, lhs, rhs } => {
            if let Some(offset) = power_shift(rhs) {
                return (lhs, offset);
            }
        }
        _ => {}
    }
    (expr, 0)
}

fn literal_operand<'a>(lhs: &'a Expr, rhs: &'a Expr) -> Option<(&'a Expr, U256)> {
    match (lhs, rhs) {
        (Expr::Literal(value), operand) | (operand, Expr::Literal(value)) => {
            Some((operand, *value))
        }
        _ => None,
    }
}

/// The potential set bits and the unshifted expression for a disjoint contribution to a word.
struct WordPart<'a> {
    mask: U256,
    shift: u16,
    value: &'a Expr,
}

fn word_parts<'a>(expr: &'a Expr, allowed: U256, shift: u16, parts: &mut Vec<WordPart<'a>>) {
    if allowed.is_zero() || shift >= 256 {
        return;
    }
    let mut mask = allowed << usize::from(shift);
    match expr {
        Expr::Binary { op: BinaryOp::BitOr, lhs, rhs } => {
            word_parts(lhs, allowed, shift, parts);
            word_parts(rhs, allowed, shift, parts);
            return;
        }
        Expr::Binary { op: BinaryOp::BitAnd, lhs, rhs } => {
            if let Some((value, keep)) = literal_operand(lhs, rhs) {
                word_parts(value, allowed & keep, shift, parts);
                return;
            }
        }
        Expr::Binary { op, lhs, rhs } => {
            let shifted = match op {
                BinaryOp::Mul => power_shift(rhs)
                    .map(|offset| (&**lhs, offset))
                    .or_else(|| power_shift(lhs).map(|offset| (&**rhs, offset))),
                BinaryOp::Shl => match &**rhs {
                    Expr::Literal(offset) => {
                        u16::try_from(*offset).ok().map(|offset| (&**lhs, offset))
                    }
                    _ => None,
                },
                _ => None,
            };
            if let Some((value, offset)) = shifted {
                if offset < 256 {
                    word_parts(value, allowed >> usize::from(offset), shift + offset, parts);
                }
                return;
            }
        }
        Expr::Cast { ty, value } => {
            if let Some(width) = width(ty) {
                word_parts(value, allowed & low_mask(width), shift, parts);
                return;
            }
        }
        Expr::Literal(value) => mask &= *value << usize::from(shift),
        Expr::StorageAccess(path) => {
            if let StoragePath::PackedField { bit_width, .. } = &**path {
                mask &= low_mask(*bit_width) << usize::from(shift);
            }
        }
        _ => {}
    }
    if !mask.is_zero() {
        parts.push(WordPart { mask, shift, value: expr });
    }
}

fn shift_right(value: Expr, offset: u16) -> Expr {
    if offset == 0 {
        value
    } else {
        Expr::binary(BinaryOp::Shr, value, Expr::Literal(U256::from(offset)))
    }
}

fn cast(ty: SolidityType, value: Expr) -> Expr {
    Expr::Cast { ty, value: Box::new(value) }
}

fn project_part(part: &WordPart<'_>, field: Field, ty: SolidityType) -> Expr {
    let portion = (part.mask & field.mask()) >> usize::from(field.offset);
    if matches!(part.value, Expr::Literal(_)) {
        return Expr::Literal(portion);
    }
    let value = if part.shift <= field.offset {
        shift_right(part.value.clone(), field.offset - part.shift)
    } else {
        Expr::binary(
            BinaryOp::Shl,
            part.value.clone(),
            Expr::Literal(U256::from(part.shift - field.offset)),
        )
    };
    let value = if portion != low_mask(field.width) {
        Expr::binary(BinaryOp::BitAnd, value, Expr::Literal(portion))
    } else {
        value
    };
    cast(ty, value)
}

/// Classify a field read, or simplify a field projection of an explicitly assembled word such
/// as the value returned by a symbolic SLOAD after an SSTORE.
pub(crate) fn packed_read(expr: &Expr) -> Option<Expr> {
    let Expr::Cast { ty, value } = expr else { return None };
    let width = width(ty)?;
    let (word, offset) = split_shift(value);
    if !offset.is_multiple_of(8) || offset > 256 - width {
        return None;
    }
    let field = Field { offset, width };
    if let Expr::StorageAccess(parent) = word {
        if !matches!(&**parent, StoragePath::PackedField { .. }) {
            let access = field.access(parent);
            return Some(if width == 160 { cast(ty.clone(), access) } else { access });
        }
        return None;
    }
    // Only strip a word construction when exactly one contribution can supply the requested
    // byte range. Other expressions retain their original masks and casts.
    if !matches!(word, Expr::Binary { op: BinaryOp::BitOr | BinaryOp::BitAnd, .. }) {
        return None;
    }
    let mut parts = Vec::new();
    word_parts(word, field.mask(), 0, &mut parts);
    let [part] = parts.as_slice() else { return None };
    if part.mask != field.mask() {
        return None;
    }
    let projected = project_part(part, field, ty.clone());
    if projected == *expr {
        return None;
    }
    Some(packed_read(&projected).unwrap_or(projected))
}

// Keep shape and physical offset separate: users of two words of the same collection
// element must agree on their collection, but their fields have independent masks.
pub(crate) fn array_stride(index: &Expr) -> Option<(&Expr, u16)> {
    let Expr::Binary { op: BinaryOp::Mul, lhs, rhs } = index else { return None };
    let (index, stride) = literal_operand(lhs, rhs)?;
    let stride: u16 = stride.try_into().ok()?;
    (2..=16).contains(&stride).then_some((index, stride))
}

pub(crate) fn element_path(path: &StoragePath) -> &StoragePath {
    match path {
        StoragePath::Field { parent, .. } if physical_offset(path).is_some() => parent,
        _ => path,
    }
}

fn physical_offset(path: &StoragePath) -> Option<u16> {
    let StoragePath::Field { parent, offset } = path else { return Some(0) };
    let limit = match &**parent {
        StoragePath::Mapping { .. } => 16,
        StoragePath::DynamicArray { index, .. } => array_stride(index)?.1,
        _ => return None,
    };
    // Avoid fabricating unbounded padding for arbitrary slot arithmetic.
    u16::try_from(*offset).ok().filter(|offset| *offset < limit)
}

fn shape(path: &StoragePath) -> Option<StoragePath> {
    let dummy = || Box::new(Expr::Empty);
    Some(match element_path(path) {
        StoragePath::Slot { slot } if matches!(&**slot, Expr::Literal(_)) => path.clone(),
        StoragePath::Mapping { parent, .. } => {
            if matches!(&**parent, StoragePath::Field { .. }) {
                return None;
            }
            StoragePath::Mapping { parent: Box::new(shape(parent)?), key: dummy() }
        }
        StoragePath::DynamicArray { parent, index } => {
            if matches!(&**parent, StoragePath::Field { .. }) {
                return None;
            }
            StoragePath::DynamicArray {
                parent: Box::new(shape(parent)?),
                index: Box::new(Expr::Literal(U256::from(
                    array_stride(index).map_or(1, |(_, stride)| stride),
                ))),
            }
        }
        _ => return None,
    })
}

fn preserved(part: &WordPart<'_>, target: &StoragePath) -> bool {
    if part.shift != 0 {
        return false;
    }
    let Expr::StorageAccess(path) = part.value else { return false };
    match &**path {
        StoragePath::PackedField { parent, bit_offset: 0, .. } => &**parent == target,
        path => path == target,
    }
}

struct Write<'a> {
    target: &'a StoragePath,
    parts: Vec<WordPart<'a>>,
    changed: U256,
}

impl<'a> Write<'a> {
    fn parse(statement: &'a Statement) -> Option<Self> {
        let Statement::Assign { target: Expr::StorageAccess(path), value } = statement else {
            return None;
        };
        shape(path)?;
        let mut parts = Vec::new();
        word_parts(value, U256::MAX, 0, &mut parts);
        let mut kept = U256::ZERO;
        for part in &parts {
            if preserved(part, path) {
                kept |= part.mask;
            }
        }
        let changed = !kept;
        parts.retain(|part| !preserved(part, path));
        let mut written = U256::ZERO;
        for part in &parts {
            if !(part.mask & (written | kept)).is_zero() {
                return None;
            }
            written |= part.mask;
        }
        Some(Self { target: path, parts, changed })
    }

    fn assignments(&self, layout: &PackedLayout) -> Option<Vec<(Expr, Expr)>> {
        if shape(self.target)? != layout.shape {
            return None;
        }
        let slot = physical_offset(self.target)?;
        let mut changed = self.changed;
        let mut assignments = Vec::new();
        for field in layout.fields.iter().filter(|field| field.slot == slot) {
            let range = field.range();
            let mask = range.mask();
            if (mask & changed).is_zero() {
                continue;
            }
            if (mask & changed) != mask {
                return None;
            }
            let mut matching = self.parts.iter().filter(|part| !(part.mask & mask).is_zero());
            let value = if let Some(part) = matching.next() {
                if matching.next().is_some() || !(part.mask & !mask).is_zero() {
                    return None;
                }
                project_part(part, range, field.ty())
            } else {
                Expr::Literal(U256::ZERO)
            };
            assignments.push((range.access(self.target), value));
            changed &= !mask;
        }
        changed.is_zero().then_some(assignments)
    }
}

#[derive(Default)]
struct Evidence {
    shape: Option<StoragePath>,
    fields: Vec<LayoutField>,
    conflict: bool,
}

type EvidenceMap = HashMap<Expr, Evidence>;

fn observe(evidence: &mut EvidenceMap, path: &StoragePath, field: Option<Field>, address: bool) {
    let entry = evidence.entry(path.root().clone()).or_default();
    let candidate = shape(path);
    if candidate.is_none() ||
        entry.shape.as_ref().is_some_and(|known| Some(known) != candidate.as_ref())
    {
        entry.conflict = true;
    }
    entry.shape = candidate;
    if let (Some(field), Some(slot)) = (field, physical_offset(path)) {
        if let Some(known) =
            entry.fields.iter_mut().find(|known| known.slot == slot && known.range() == field)
        {
            known.address |= address;
        } else {
            entry.fields.push(LayoutField {
                slot,
                offset: field.offset,
                width: field.width,
                address,
            });
        }
    } else {
        entry.conflict = true;
    }
}

fn observe_expr(expr: &mut Expr, evidence: &mut EvidenceMap) {
    let (path, address) = match expr {
        Expr::StorageAccess(path) => (&**path, false),
        Expr::Cast { ty: SolidityType::Address, value } => {
            let Expr::StorageAccess(path) = &**value else { return };
            if !matches!(&**path, StoragePath::PackedField { bit_width: 160, .. }) {
                return;
            }
            (&**path, true)
        }
        _ => return,
    };
    if let StoragePath::PackedField { parent, bit_offset, bit_width } = path {
        observe(evidence, parent, Some(Field { offset: *bit_offset, width: *bit_width }), address);
    } else {
        observe(evidence, path, None, false);
    }
}

fn visit_statements(statements: &[Statement], visitor: &mut impl FnMut(&Statement)) {
    for statement in statements {
        if let Statement::IfElse { condition, then_body, else_body } = statement {
            visitor(&Statement::If { condition: condition.clone() });
            visit_statements(then_body, visitor);
            visit_statements(else_body, visitor);
        } else {
            visitor(statement);
        }
    }
}

fn address_input(expr: &Expr, function: &AnalyzedFunction) -> bool {
    let Expr::Identifier(name) = expr else {
        return matches!(expr, Expr::Cast { ty: SolidityType::Address, .. });
    };
    if matches!(name.as_str(), "msg.sender" | "tx.origin" | "address(this)") {
        return true;
    }
    name.strip_prefix("arg")
        .and_then(|index| index.parse::<usize>().ok())
        .and_then(|index| function.arguments.get(&index))
        .is_some_and(|argument| argument.potential_types().first() == Some(&SolidityType::Address))
}

pub(crate) fn recover_layouts(functions: &mut [AnalyzedFunction]) -> HashMap<Expr, PackedLayout> {
    let mut evidence = EvidenceMap::new();
    for function in functions.iter() {
        visit_statements(&function.statements, &mut |statement| {
            if let Some(write) = Write::parse(statement) {
                if let Some(field) = Field::from_mask(write.changed) {
                    let address = field.width == 160 &&
                        write.parts.as_slice().first().is_some_and(|part| {
                            write.parts.len() == 1 && address_input(part.value, function)
                        });
                    observe(&mut evidence, write.target, Some(field), address);
                }
                // Preservation reads describe the destination word. Only the retained inputs
                // can be evidence for fields that feed this write.
                for part in write.parts {
                    part.value.clone().visit_mut(&mut |expr| observe_expr(expr, &mut evidence));
                }
            } else {
                statement.clone().visit_exprs_mut(&mut |expr| observe_expr(expr, &mut evidence));
            }
        });
    }

    let mut layouts = HashMap::new();
    for (root, mut evidence) in evidence {
        let Some(shape) = evidence.shape else { continue };
        evidence.fields.sort_unstable();
        let collection = !matches!(shape, StoragePath::Slot { .. });
        let mut end = 0;
        if evidence.conflict ||
            evidence.fields.is_empty() ||
            evidence.fields.iter().any(|field| {
                let start = field.slot * 256 + field.offset;
                let conflict = start < end;
                end = start + field.width;
                conflict
            }) ||
            (collection && evidence.fields.len() < 2)
        {
            continue;
        }
        layouts.insert(root, PackedLayout { fields: evidence.fields, collection, shape });
    }

    // Validate all stores against the layout and propagate conflicts from raw reads in RHS values.
    // A disabled layout exposes the original word operations, which may invalidate another layout.
    loop {
        let mut conflicts = EvidenceMap::new();
        for function in functions.iter() {
            visit_statements(&function.statements, &mut |statement| {
                if let Some(write) = Write::parse(statement) {
                    if let Some(assignments) = layouts
                        .get(write.target.root())
                        .and_then(|layout| write.assignments(layout))
                    {
                        for (_, mut value) in assignments {
                            value.visit_mut(&mut |expr| observe_expr(expr, &mut conflicts));
                        }
                        return;
                    }
                }
                statement.clone().visit_exprs_mut(&mut |expr| observe_expr(expr, &mut conflicts));
            });
        }
        let before = layouts.len();
        layouts.retain(|root, layout| {
            conflicts.get(root).is_none_or(|entry| {
                !entry.conflict &&
                    entry.shape.as_ref() == Some(&layout.shape) &&
                    entry.fields.iter().all(|field| {
                        layout
                            .fields
                            .iter()
                            .any(|known| known.slot == field.slot && known.range() == field.range())
                    })
            })
        });
        if before == layouts.len() {
            break;
        }
    }

    for function in functions {
        rewrite_block(&mut function.statements, &layouts);
    }
    layouts
}

fn rewrite_block(statements: &mut [Statement], layouts: &HashMap<Expr, PackedLayout>) {
    for statement in statements {
        if let Statement::IfElse { then_body, else_body, .. } = statement {
            rewrite_block(then_body, layouts);
            rewrite_block(else_body, layouts);
        }
        if let Some(write) = Write::parse(statement) {
            if let Some(assignments) =
                layouts.get(write.target.root()).and_then(|layout| write.assignments(layout))
            {
                let (targets, values): (Vec<_>, Vec<_>) = assignments.into_iter().unzip();
                *statement = match targets.len() {
                    0 => Statement::Noop,
                    1 => Statement::Assign {
                        target: targets.into_iter().next().unwrap(),
                        value: values.into_iter().next().unwrap(),
                    },
                    _ => Statement::Assign {
                        target: Expr::Tuple(targets),
                        value: Expr::Tuple(values),
                    },
                };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root() -> StoragePath {
        StoragePath::Slot { slot: Box::new(Expr::Literal(U256::from(8))) }
    }

    fn function(statements: Vec<Statement>) -> AnalyzedFunction {
        let mut function = AnalyzedFunction::new("00000000", false);
        function.statements = statements;
        function
    }

    fn write(target: &StoragePath, field: Field) -> Statement {
        let target = Expr::StorageAccess(Box::new(target.clone()));
        let keep = Expr::binary(BinaryOp::BitAnd, target.clone(), Expr::Literal(!field.mask()));
        let value = Expr::binary(
            BinaryOp::Shl,
            cast(field.ty(), Expr::identifier("arg0")),
            Expr::Literal(U256::from(field.offset)),
        );
        Statement::Assign { target, value: Expr::binary(BinaryOp::BitOr, keep, value) }
    }

    #[test]
    fn recognizes_a_field_read_only_as_input_to_another_store() {
        let source = root();
        let target = StoragePath::Slot { slot: Box::new(Expr::Literal(U256::from(9))) };
        let field = Field { offset: 0, width: 112 };
        let mut functions = [function(vec![Statement::Assign {
            target: Expr::StorageAccess(Box::new(target)),
            value: field.access(&source),
        }])];
        let layouts = recover_layouts(&mut functions);
        assert_eq!(layouts[source.root()].fields[0].range(), field);
    }

    #[test]
    fn ignores_overlapping_read_and_write_evidence() {
        let path = root();
        let low = Field { offset: 0, width: 112 };
        let overlap = Field { offset: 96, width: 112 };
        let mut functions = [
            function(vec![Statement::Return(low.access(&path))]),
            function(vec![write(&path, overlap)]),
        ];
        let original = functions[1].statements.clone();
        assert!(recover_layouts(&mut functions).is_empty());
        assert_eq!(functions[1].statements, original);
    }

    #[test]
    fn ignores_a_layout_with_a_raw_word_read() {
        let path = root();
        let low = Field { offset: 0, width: 112 };
        let mut functions = [
            function(vec![write(&path, low)]),
            function(vec![Statement::Return(Expr::StorageAccess(Box::new(path)))]),
        ];
        assert!(recover_layouts(&mut functions).is_empty());
    }

    #[test]
    fn aggregates_mapping_fields_across_different_keys() {
        let element = |key| StoragePath::Mapping {
            parent: Box::new(root()),
            key: Box::new(Expr::identifier(key)),
        };
        let low = Field { offset: 0, width: 112 };
        let high = Field { offset: 112, width: 112 };
        let mut functions = [
            function(vec![Statement::Return(low.access(&element("arg0")))]),
            function(vec![write(&element("arg1"), high)]),
        ];
        let layouts = recover_layouts(&mut functions);
        let layout = &layouts[root().root()];
        assert!(layout.collection);
        assert_eq!(
            layout.fields.iter().map(|field| field.range()).collect::<Vec<_>>(),
            vec![low, high]
        );
        assert_eq!(
            functions[1].statements,
            vec![Statement::Assign {
                target: high.access(&element("arg1")),
                value: cast(high.ty(), Expr::identifier("arg0"))
            }]
        );
    }

    #[test]
    fn retains_distinct_physical_slots_of_mapping_values() {
        let mapping = StoragePath::Mapping {
            parent: Box::new(root()),
            key: Box::new(Expr::identifier("arg0")),
        };
        let second_word =
            StoragePath::Field { parent: Box::new(mapping.clone()), offset: U256::from(1) };
        let field = Field { offset: 0, width: 112 };
        let mut functions =
            [function(vec![Statement::Return(field.access(&mapping)), write(&second_word, field)])];
        let layouts = recover_layouts(&mut functions);
        let layout = &layouts[root().root()];
        assert_eq!(layout.fields.iter().map(|field| field.slot).collect::<Vec<_>>(), vec![0, 1]);
        assert_eq!(layout.fields[1].member(), "field_32");
    }
}
