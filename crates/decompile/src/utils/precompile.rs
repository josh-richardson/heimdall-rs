use crate::{
    core::{
        ir::{BinaryOp, Expr, Statement},
        types::SolidityType,
    },
    interfaces::StorageFrame,
};

/// Detects the usage of precompiled contracts within the EVM. Whenever an internal call is found
/// within symbolic execution traces, this function will attempt to detect if the call is to a
/// precompiled contract. It is relatively trivial to do this, as calls to specific addresses (i.e,
/// `0x..01`), are precompiled contracts.
/// Once a precompile has been detected, this function returns a structured source-level call.
/// TODO: move to common
pub(crate) fn decode_precompile(
    precompile_address: &Expr,
    extcalldata_memory: &[StorageFrame],
    return_data_offset: Expr,
    return_data_size: Option<Expr>,
) -> Option<Statement> {
    let Expr::Literal(address) = precompile_address else { return None };
    let address = usize::try_from(*address).ok()?;
    let (ty, callee) = match address {
        1 => (SolidityType::Address, "ecrecover"),
        2 => (SolidityType::Bytes, "sha256"),
        3 => (SolidityType::Bytes, "ripemd160"),
        _ => return None,
    };

    let value = Expr::Call {
        callee: callee.to_string(),
        args: extcalldata_memory.iter().map(|frame| Expr::from_opcode(&frame.operation)).collect(),
    };
    Some(if let Some(size) = return_data_size {
        // A later opaque MLOAD or RETURN still observes the precompile's output buffer.
        // Using a slice preserves the memory write through the local-variable passes.
        let end = Expr::binary(BinaryOp::Add, return_data_offset.clone(), size);
        Statement::Assign { target: Expr::slice("memory", return_data_offset, end), value }
    } else {
        Statement::DeclareAssign { ty, target: Expr::index("memory", return_data_offset), value }
    })
}
