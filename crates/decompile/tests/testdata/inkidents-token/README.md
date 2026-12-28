# Inkidents Token (`0x90657a620522c14Dd5303545157008B36890f8B2`, Ink Chain)

Deployed ERC-20 runtime bytecode used as an offline regression fixture for:

- Top-level dispatcher `CALLVALUE` guard propagation (none of the dispatched functions may be marked `payable`).
- Shared internal helper call-site separation (`transferFrom` `0x23b872dd` and `allowance` `0xdd62ed3e` both call `abi_decode_address` twice and must not be cut off as recursive loops or emitted as `pure` stubs).
- Explicit incompleteness reporting whenever symbolic execution truncates a reachable path.
