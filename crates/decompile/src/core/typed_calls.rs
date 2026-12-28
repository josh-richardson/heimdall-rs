use std::collections::BTreeSet;

use alloy::primitives::U256;
use hashbrown::HashMap;
use heimdall_vm::core::{opcodes, vm::Instruction};

use super::{
    ir::{BinaryOp, Expr, Statement},
    out::source::StorageVariable,
    semantic::eligible,
    types::SolidityType,
};
use crate::interfaces::AnalyzedFunction;

/// IR proof of a first word read from the buffer of an identified call.
pub(crate) const RESULT_WORD: &str = "__call_result_word";
/// IR proof of an exact copy followed by a revert with all bytes from an identified call.
pub(crate) const BUBBLE: &str = "__bubble_call_revert";

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum Erc20Method {
    Allowance,
    Approve,
    BalanceOf,
    TotalSupply,
    Transfer,
    TransferFrom,
}

impl Erc20Method {
    pub(crate) fn declaration(self) -> &'static str {
        match self {
            Self::Allowance => {
                "function allowance(address owner, address spender) external view returns (uint256);"
            }
            Self::Approve => {
                "function approve(address spender, uint256 amount) external returns (bool);"
            }
            Self::BalanceOf => {
                "function balanceOf(address account) external view returns (uint256);"
            }
            Self::TotalSupply => "function totalSupply() external view returns (uint256);",
            Self::Transfer => {
                "function transfer(address to, uint256 amount) external returns (bool);"
            }
            Self::TransferFrom => {
                "function transferFrom(address from, address to, uint256 amount) external returns (bool);"
            }
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Allowance => "allowance",
            Self::Approve => "approve",
            Self::BalanceOf => "balanceOf",
            Self::TotalSupply => "totalSupply",
            Self::Transfer => "transfer",
            Self::TransferFrom => "transferFrom",
        }
    }

    fn return_type(self) -> SolidityType {
        match self {
            Self::Allowance | Self::BalanceOf | Self::TotalSupply => SolidityType::Uint(256),
            Self::Approve | Self::Transfer | Self::TransferFrom => SolidityType::Bool,
        }
    }

    fn is_uint_view(self) -> bool {
        matches!(self, Self::Allowance | Self::BalanceOf | Self::TotalSupply)
    }
}

/// A known method backed by a symbolically recovered selector and full ABI head words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AbiCall {
    pc: u128,
    method: Erc20Method,
}

impl AbiCall {
    pub(crate) fn recognize(
        instruction: &Instruction,
        selector: &str,
        words: &[Expr],
    ) -> Option<Self> {
        let empty = BTreeSet::new();
        let method = match (instruction.opcode, selector, words.len()) {
            (opcodes::STATICCALL, "18160ddd", 0) => Erc20Method::TotalSupply,
            (opcodes::STATICCALL, "70a08231", 1)
                if is_address_argument(&words[0], &empty) =>
            {
                Erc20Method::BalanceOf
            }
            (opcodes::STATICCALL, "dd62ed3e", 2)
                if is_address_argument(&words[0], &empty) &&
                    is_address_argument(&words[1], &empty) =>
            {
                Erc20Method::Allowance
            }
            (opcodes::CALL, "a9059cbb", 2) if is_address_argument(&words[0], &empty) => {
                Erc20Method::Transfer
            }
            (opcodes::CALL, "095ea7b3", 2) if is_address_argument(&words[0], &empty) => {
                Erc20Method::Approve
            }
            (opcodes::CALL, "23b872dd", 3)
                if is_address_argument(&words[0], &empty) &&
                    is_address_argument(&words[1], &empty) =>
            {
                Erc20Method::TransferFrom
            }
            _ => return None,
        };
        Some(Self { pc: instruction.instruction, method })
    }

    fn origin(self) -> Expr {
        Expr::Literal(U256::from(self.pc))
    }
}

fn zero(expr: &Expr) -> bool {
    matches!(expr, Expr::Literal(value) if value.is_zero())
}

fn compiler_code_check(statement: &Statement, address: &Expr) -> bool {
    let Statement::Require { condition, reason: None } = statement else { return false };
    let code_length = |expr: &Expr| {
        matches!(expr, Expr::Member { base, member }
        if member == "code.length" && (&**base == address || matches!(&**base,
            Expr::Cast { ty: SolidityType::Address, value } if &**value == address)))
    };
    match condition {
        expr if code_length(expr) => true,
        Expr::Binary { op: BinaryOp::Gt | BinaryOp::Ne, lhs, rhs } => {
            (code_length(lhs) && zero(rhs)) ||
                (matches!(condition, Expr::Binary { op: BinaryOp::Ne, .. }) &&
                    zero(lhs) &&
                    code_length(rhs))
        }
        _ => false,
    }
}

fn compiler_length_check(statement: &Statement) -> bool {
    let Statement::Require { condition: Expr::Binary { op, lhs, rhs }, reason: None } = statement
    else {
        return false;
    };
    let length = |expr: &Expr| matches!(expr, Expr::Identifier(name) if name == "ret0.length");
    let bytes = |expr: &Expr, count: u64| matches!(expr, Expr::Literal(value) if *value == U256::from(count));
    match op {
        BinaryOp::Ge => length(lhs) && bytes(rhs, 32),
        BinaryOp::Le => length(rhs) && bytes(lhs, 32),
        BinaryOp::Gt => length(lhs) && bytes(rhs, 31),
        BinaryOp::Lt => length(rhs) && bytes(lhs, 31),
        _ => false,
    }
}

fn is_address_argument(expr: &Expr, arguments: &BTreeSet<String>) -> bool {
    match expr {
        Expr::Identifier(name) => {
            matches!(name.as_str(), "address(this)" | "msg.sender" | "tx.origin") ||
                arguments.contains(name)
        }
        Expr::Cast { ty: SolidityType::Address, .. } => true,
        Expr::Literal(value) => *value < (U256::from(1) << 160),
        _ => false,
    }
}

fn result_offset(word: &Expr, abi: AbiCall) -> Option<&Expr> {
    let Expr::Call { callee, args } = word else { return None };
    let [origin, offset] = args.as_slice() else { return None };
    (callee == RESULT_WORD && *origin == abi.origin()).then_some(offset)
}

fn bool_decoder(statements: &[Statement], abi: AbiCall) -> bool {
    let [Statement::Require {
        condition: Expr::Binary { op: BinaryOp::Le, lhs: word, rhs: one },
        reason: None,
    }, encoding @ .., Statement::Return(result)] = statements
    else {
        return false;
    };
    let Some(offset) = result_offset(word, abi) else { return false };
    if **one != Expr::Literal(U256::from(1)) ||
        (result != &**word &&
            !matches!(result, Expr::Binary { op: BinaryOp::Ne, lhs, rhs }
            if lhs == word && zero(rhs)))
    {
        return false;
    }

    match encoding {
        [] => true,
        [Statement::Expression(Expr::Call { callee, args })] => {
            callee == "mstore" &&
                matches!(args.as_slice(),
                [destination, value] if destination == offset && value == result)
        }
        _ => false,
    }
}

fn build_erc20_call(
    method: Erc20Method,
    address: &Expr,
    args: &[Expr],
    address_args: &BTreeSet<String>,
) -> Expr {
    let address_cast = |value: &Expr| {
        if is_address_argument(value, address_args) && !matches!(value, Expr::Literal(_)) {
            return value.clone();
        }
        Expr::Cast {
            ty: SolidityType::Address,
            value: Box::new(Expr::Cast {
                ty: SolidityType::Uint(160),
                value: Box::new(Expr::Cast {
                    ty: SolidityType::Uint(256),
                    value: Box::new(value.clone()),
                }),
            }),
        }
    };
    let mut typed_args = vec![address_cast(address)];
    match method {
        Erc20Method::TotalSupply => {}
        Erc20Method::BalanceOf => {
            if let Some(account) = args.first() {
                typed_args.push(address_cast(account));
            }
        }
        Erc20Method::Allowance => {
            if let Some(owner) = args.first() {
                typed_args.push(address_cast(owner));
            }
            if let Some(spender) = args.get(1) {
                typed_args.push(address_cast(spender));
            }
        }
        Erc20Method::Transfer | Erc20Method::Approve => {
            if let Some(to) = args.first() {
                typed_args.push(address_cast(to));
            }
            if let Some(amount) = args.get(1) {
                typed_args.push(Expr::Cast {
                    ty: SolidityType::Uint(256),
                    value: Box::new(amount.clone()),
                });
            }
        }
        Erc20Method::TransferFrom => {
            if let Some(from) = args.first() {
                typed_args.push(address_cast(from));
            }
            if let Some(to) = args.get(1) {
                typed_args.push(address_cast(to));
            }
            if let Some(amount) = args.get(2) {
                typed_args.push(Expr::Cast {
                    ty: SolidityType::Uint(256),
                    value: Box::new(amount.clone()),
                });
            }
        }
    }
    Expr::Call { callee: format!("IERC20.{}", method.name()), args: typed_args }
}

fn compiler_success_check(statement: &Statement, abi: AbiCall) -> bool {
    matches!(
        statement,
        Statement::Require { condition, reason: None } if *condition == Expr::identifier("success")
    ) || matches!(
        statement,
        Statement::Require {
            condition,
            reason: Some(Expr::Call { callee: bubble, args: bubble_args }),
        } if *condition == Expr::identifier("success") &&
            bubble == BUBBLE &&
            bubble_args.as_slice() == [abi.origin()]
    )
}

fn is_call_setup_mstore(statement: &Statement, scratch_base: u64) -> bool {
    let Statement::Expression(Expr::Call { callee, args }) = statement else { return false };
    if callee != "mstore" {
        return false;
    }
    let [Expr::Literal(offset), _] = args.as_slice() else { return false };
    let Ok(offset) = u64::try_from(*offset) else { return false };
    offset >= scratch_base && offset <= scratch_base + 0x64
}

fn replace_scratch_mload(
    statements: &mut [Statement],
    scratch_base: U256,
    abi_origin: &Expr,
    replacement: &str,
) -> bool {
    let mut overwritten = false;
    for stmt in statements {
        if overwritten {
            break;
        }
        if let Statement::Expression(Expr::Call { callee, args }) = stmt {
            if callee == "mstore" {
                if let [Expr::Literal(offset), _] = args.as_slice() {
                    if *offset == scratch_base {
                        overwritten = true;
                        break;
                    }
                }
            }
        }
        if matches!(stmt, Statement::ExternalCall { .. }) {
            overwritten = true;
            break;
        }
        match stmt {
            Statement::IfElse { condition, then_body, else_body } => {
                replace_mload_in_expr(condition, scratch_base, abi_origin, replacement);
                let then_ow =
                    replace_scratch_mload(then_body, scratch_base, abi_origin, replacement);
                let else_ow =
                    replace_scratch_mload(else_body, scratch_base, abi_origin, replacement);
                if then_ow && else_ow {
                    overwritten = true;
                }
            }
            Statement::While { condition, body } => {
                replace_mload_in_expr(condition, scratch_base, abi_origin, replacement);
                let _ = replace_scratch_mload(body, scratch_base, abi_origin, replacement);
                overwritten = true;
            }
            _ => {
                stmt.visit_exprs_mut(&mut |expr| {
                    replace_mload_in_expr(expr, scratch_base, abi_origin, replacement);
                });
            }
        }
    }
    overwritten
}

fn replace_mload_in_expr(
    expr: &mut Expr,
    scratch_base: U256,
    abi_origin: &Expr,
    replacement: &str,
) {
    expr.visit_mut(&mut |node| {
        let is_target = matches!(
            node,
            Expr::Call { callee, args }
                if (callee == "mload" &&
                    matches!(args.as_slice(), [Expr::Literal(offset)] if *offset == scratch_base)) ||
                    (callee == RESULT_WORD &&
                        matches!(args.as_slice(), [origin, _] if origin == abi_origin))
        );
        if is_target {
            *node = Expr::identifier(replacement);
        }
    });
}

fn lift_inline_calls(
    statements: &mut Vec<Statement>,
    address_args: &BTreeSet<String>,
    methods: &mut BTreeSet<Erc20Method>,
    counter: &mut usize,
) -> bool {
    let mut changed = false;
    let mut i = 0;
    while i < statements.len() {
        if i + 3 < statements.len() {
            let matched = if let Statement::ExternalCall {
                abi: Some(abi),
                address,
                gas: None,
                value,
                ..
            } = &statements[i + 1]
            {
                abi.method.is_uint_view() &&
                    value.as_ref().is_none_or(zero) &&
                    compiler_code_check(&statements[i], address) &&
                    compiler_success_check(&statements[i + 2], *abi) &&
                    compiler_length_check(&statements[i + 3])
            } else {
                false
            };

            if matched {
                let Statement::ExternalCall { abi: Some(abi), address, args, .. } =
                    statements[i + 1].clone()
                else {
                    unreachable!();
                };
                // Keep the explicit code existence check normalized to `!= 0`.
                if let Statement::Require { condition: condition @ Expr::Member { .. }, .. } =
                    &mut statements[i]
                {
                    *condition =
                        Expr::binary(BinaryOp::Ne, condition.clone(), Expr::Literal(U256::ZERO));
                }

                // Strip immediately preceding scratch ABI-encoding mstores (e.g., 0x80, 0x84, 0xa4).
                let mut setup_start = i;
                let scratch_base = 0x80u64;
                while setup_start > 0 &&
                    i - setup_start < 4 &&
                    is_call_setup_mstore(&statements[setup_start - 1], scratch_base)
                {
                    setup_start -= 1;
                }
                let code_check = statements[i].clone();
                let call_expr = build_erc20_call(abi.method, &address, &args, address_args);
                let var_name = if *counter == 0 {
                    format!("ret_{}", abi.method.name())
                } else {
                    format!("ret_{}_{}", abi.method.name(), *counter)
                };
                *counter += 1;

                let decl = Statement::DeclareAssign {
                    ty: abi.method.return_type(),
                    target: Expr::identifier(var_name.clone()),
                    value: call_expr,
                };
                statements.splice(setup_start..=i + 3, [code_check, decl]);
                let after = setup_start + 2;
                if after < statements.len() {
                    let origin = abi.origin();
                    replace_scratch_mload(
                        &mut statements[after..],
                        U256::from(scratch_base),
                        &origin,
                        &var_name,
                    );
                }
                methods.insert(abi.method);
                changed = true;
                i = after;
                continue;
            }
        }

        match &mut statements[i] {
            Statement::IfElse { then_body, else_body, .. } => {
                changed |= lift_inline_calls(then_body, address_args, methods, counter);
                changed |= lift_inline_calls(else_body, address_args, methods, counter);
            }
            Statement::While { body, .. } => {
                changed |= lift_inline_calls(body, address_args, methods, counter);
            }
            _ => {}
        }
        i += 1;
    }
    changed
}

fn typed_return(
    statements: &[Statement],
    returns: Option<&SolidityType>,
    address_args: &BTreeSet<String>,
) -> Option<(Erc20Method, Statement)> {
    let [code_check, Statement::ExternalCall { abi: Some(abi), address, args, gas: None, value, .. }, Statement::Require {
        condition: success,
        reason: Some(Expr::Call { callee: bubble, args: bubble_args }),
    }, length_check, return_tail @ ..] = statements
    else {
        return None;
    };
    if !matches!(returns, Some(SolidityType::FixedBytes(32))) &&
        returns != Some(&abi.method.return_type())
    {
        return None;
    }
    if value.as_ref().is_some_and(|value| !zero(value)) ||
        !compiler_code_check(code_check, address) ||
        *success != Expr::identifier("success") ||
        bubble != BUBBLE ||
        bubble_args.as_slice() != [abi.origin()] ||
        !compiler_length_check(length_check)
    {
        return None;
    }

    match (abi.method, return_tail) {
        (
            Erc20Method::BalanceOf | Erc20Method::Allowance | Erc20Method::TotalSupply,
            [Statement::Return(word)],
        ) if result_offset(word, *abi).is_some() => {}
        (Erc20Method::Transfer | Erc20Method::TransferFrom | Erc20Method::Approve, tail)
            if bool_decoder(tail, *abi) => {}
        _ => return None,
    }

    let value = build_erc20_call(abi.method, address, args, address_args);
    Some((abi.method, Statement::Return(value)))
}

/// Recover checked ERC-20 calls both as terminal returns and inline within function bodies.
pub(crate) fn recover_calls(
    functions: &mut [AnalyzedFunction],
    storage: &HashMap<String, StorageVariable>,
) {
    let address_storage: BTreeSet<String> = storage
        .iter()
        .filter(|(_, var)| var.typ == SolidityType::Address)
        .map(|(name, _)| name.clone())
        .collect();
    for function in functions.iter_mut() {
        if function.analyzer_type != super::analyze::AnalyzerType::Solidity ||
            function.fallback ||
            function.assembly_fallback
        {
            continue;
        }
        let mut address_args: BTreeSet<String> = function
            .arguments
            .iter()
            .filter(|(_, argument)| argument.resolved_type == Some(SolidityType::Address))
            .map(|(index, _)| format!("arg{index}"))
            .collect();
        address_args.extend(address_storage.iter().cloned());

        let mut changed = false;
        if eligible(function) {
            if let Some((index, method, statement)) =
                (0..function.statements.len()).find_map(|index| {
                    let (method, statement) = typed_return(
                        &function.statements[index..],
                        function.returns.as_ref(),
                        &address_args,
                    )?;
                    Some((index, method, statement))
                })
            {
                // Keep the explicit existence check even when the target compiler version would omit it.
                if let Statement::Require { condition: condition @ Expr::Member { .. }, .. } =
                    &mut function.statements[index]
                {
                    *condition =
                        Expr::binary(BinaryOp::Ne, condition.clone(), Expr::Literal(U256::ZERO));
                }
                function.statements.truncate(index + 1);
                function.statements.push(statement);
                function.interface_methods.insert(method);
                function.returns = Some(method.return_type());
                changed = true;
            }
        }

        let mut counter = 0usize;
        if lift_inline_calls(
            &mut function.statements,
            &address_args,
            &mut function.interface_methods,
            &mut counter,
        ) {
            changed = true;
        }

        if changed {
            function.render_statements();
        }
    }
}
