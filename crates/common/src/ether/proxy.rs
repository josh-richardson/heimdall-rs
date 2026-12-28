//! EIP-1167 minimal proxy and Clones With Immutable Args (CWIA) detection utilities.

use alloy::primitives::Address;

/// Canonical 10-byte EIP-1167 runtime prefix (`363d3d373d3d3d363d73`).
const EIP1167_PREFIX: [u8; 10] = [0x36, 0x3d, 0x3d, 0x37, 0x3d, 0x3d, 0x3d, 0x36, 0x3d, 0x73];

/// Canonical 15-byte EIP-1167 runtime suffix (`5af43d82803e903d91602b57fd5bf3`).
const EIP1167_SUFFIX: [u8; 15] = [
    0x5a, 0xf4, 0x3d, 0x82, 0x80, 0x3e, 0x90, 0x3d, 0x91, 0x60, 0x2b, 0x57, 0xfd, 0x5b, 0xf3,
];

/// Total length in bytes of a standard EIP-1167 minimal proxy runtime bytecode.
const EIP1167_LEN: usize = 45;

/// Detects whether the given runtime bytecode is a canonical EIP-1167 minimal proxy
/// (or a Clones With Immutable Args proxy sharing the canonical 45-byte runtime prefix)
/// and returns its target implementation [`Address`].
///
/// Matches the canonical 45-byte layout:
/// - 10-byte prefix: `363d3d373d3d3d363d73`
/// - 20-byte implementation address
/// - 15-byte suffix: `5af43d82803e903d91602b57fd5bf3`
///
/// Trailing immutable arguments (`bytecode.len() > 45`) are permitted.
pub fn detect_eip1167_implementation(bytecode: &[u8]) -> Option<Address> {
    if bytecode.len() < EIP1167_LEN {
        return None;
    }

    if bytecode[..10] == EIP1167_PREFIX && bytecode[30..EIP1167_LEN] == EIP1167_SUFFIX {
        Some(Address::from_slice(&bytecode[10..30]))
    } else {
        None
    }
}

/// Extracts trailing Clones With Immutable Args (CWIA) data appended after a canonical
/// 45-byte EIP-1167 minimal proxy.
///
/// Returns `Some(&bytecode[45..])` when `bytecode` starts with a valid EIP-1167 minimal
/// proxy and has at least one trailing byte, or `None` otherwise.
pub fn extract_cwia_args(bytecode: &[u8]) -> Option<&[u8]> {
    if detect_eip1167_implementation(bytecode).is_some() && bytecode.len() > EIP1167_LEN {
        Some(&bytecode[EIP1167_LEN..])
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::strings::decode_hex;

    #[test]
    fn test_detect_standard_eip1167_clone() {
        let impl_hex = "bebebebebebebebebebebebebebebebebebebebe";
        let bytecode = decode_hex(&format!(
            "0x363d3d373d3d3d363d73{impl_hex}5af43d82803e903d91602b57fd5bf3"
        ))
        .expect("valid hex");
        assert_eq!(bytecode.len(), 45);

        let expected: Address = format!("0x{impl_hex}").parse().expect("valid address");
        assert_eq!(detect_eip1167_implementation(&bytecode), Some(expected));
        assert_eq!(extract_cwia_args(&bytecode), None);
    }

    #[test]
    fn test_detect_cwia_clone_with_trailing_args() {
        let impl_hex = "1234567890abcdef1234567890abcdef12345678";
        let trailing_hex = "deadbeef00000000000000000000000000000001";
        let bytecode = decode_hex(&format!(
            "0x363d3d373d3d3d363d73{impl_hex}5af43d82803e903d91602b57fd5bf3{trailing_hex}"
        ))
        .expect("valid hex");

        let expected_addr: Address = format!("0x{impl_hex}").parse().expect("valid address");
        let expected_args = decode_hex(&format!("0x{trailing_hex}")).expect("valid hex");

        assert_eq!(detect_eip1167_implementation(&bytecode), Some(expected_addr));
        assert_eq!(extract_cwia_args(&bytecode), Some(expected_args.as_slice()));
    }

    #[test]
    fn test_non_proxy_bytecode_returns_none() {
        let regular_bytecode =
            decode_hex("0x6080604052348015600f57600080fd5b506004361060285760003560e01c")
                .expect("valid hex");

        assert_eq!(detect_eip1167_implementation(&regular_bytecode), None);
        assert_eq!(extract_cwia_args(&regular_bytecode), None);
        assert_eq!(detect_eip1167_implementation(&[]), None);
        assert_eq!(extract_cwia_args(&[]), None);
    }
}
