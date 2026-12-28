use std::collections::BTreeSet;

use alloy::primitives::U256;
use heimdall_vm::core::{opcodes, vm::Instruction};

use super::{
    ir::{BinaryOp, Expr, Statement},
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
    BalanceOf,
    Transfer,
}

impl Erc20Method {
    pub(crate) fn declaration(self) -> &'static str {
        match self {
            Self::BalanceOf => {
                "function balanceOf(address account) external view returns (uint256);"
            }
            Self::Transfer => {
                "function transfer(address to, uint256 amount) external returns (bool);"
            }
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::BalanceOf => "balanceOf",
            Self::Transfer => "transfer",
        }
    }

    fn return_type(self) -> SolidityType {
        match self {
            Self::BalanceOf => SolidityType::Uint(256),
            Self::Transfer => SolidityType::Bool,
        }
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
        // Check the actual ABI word before type cleanup can elide a proven address mask.
        if !words.first().is_some_and(|word| is_address_argument(word, &BTreeSet::new())) {
            return None;
        }
        let method = match (instruction.opcode, selector, words.len()) {
            (opcodes::STATICCALL, "70a08231", 1) => Erc20Method::BalanceOf,
            (opcodes::CALL, "a9059cbb", 2) => Erc20Method::Transfer,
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
        (Erc20Method::BalanceOf, [Statement::Return(word)])
            if result_offset(word, *abi).is_some() => {}
        (Erc20Method::Transfer, tail) if bool_decoder(tail, *abi) => {}
        _ => return None,
    }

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
    let mut typed_args = vec![address_cast(address), address_cast(&args[0])];
    if let Some(amount) = args.get(1) {
        typed_args
            .push(Expr::Cast { ty: SolidityType::Uint(256), value: Box::new(amount.clone()) });
    }
    let value = Expr::Call { callee: format!("IERC20.{}", abi.method.name()), args: typed_args };
    Some((abi.method, Statement::Return(value)))
}

/// Recover one checked call and its exact decoder when they form a terminal sequence.
pub(crate) fn recover_calls(functions: &mut [AnalyzedFunction]) {
    for function in functions.iter_mut().filter(|function| eligible(function)) {
        let address_args = function
            .arguments
            .iter()
            .filter(|(_, argument)| argument.resolved_type == Some(SolidityType::Address))
            .map(|(index, _)| format!("arg{index}"))
            .collect();

        let Some((index, method, statement)) = (0..function.statements.len()).find_map(|index| {
            let (method, statement) = typed_return(
                &function.statements[index..],
                function.returns.as_ref(),
                &address_args,
            )?;
            Some((index, method, statement))
        }) else {
            continue;
        };

        // Keep the explicit existence check even when the target compiler version would omit it.
        if let Statement::Require { condition: condition @ Expr::Member { .. }, .. } =
            &mut function.statements[index]
        {
            *condition = Expr::binary(BinaryOp::Ne, condition.clone(), Expr::Literal(U256::ZERO));
        }
        function.statements.truncate(index + 1);
        function.statements.push(statement);
        function.interface_methods.insert(method);
        function.returns = Some(method.return_type());
        function.render_statements();
    }
}
