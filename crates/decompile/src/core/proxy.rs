use alloy::{
    primitives::{b256, Address, Bytes, FixedBytes, B256, U256},
    sol,
    sol_types::SolCall,
};
use heimdall_common::ether::{
    provider::MultiTransportProvider,
    proxy::{detect_eip1167_implementation, extract_cwia_args},
};
use serde::Serialize;
use std::collections::BTreeSet;

const IMPLEMENTATION_SLOT: B256 =
    b256!("360894a13ba1a3210667c828492db98dca3e2076cc3735a920a3ca505d382bbc");
const BEACON_SLOT: B256 = b256!("a3f0ad74e5423aebfd80d3ef4346578335a9a72aeaee59ff6cb3582b35133d50");
const ADMIN_SLOT: B256 = b256!("b53127684a568b3173ae13b9f8a6016e243e63b6e8ee1178d6a717850b5d6103");

sol! {
    function implementation() external view returns (address);

    struct Facet {
        address facetAddress;
        bytes4[] functionSelectors;
    }

    function facets() external view returns (Facet[]);
}

/// The standard pattern used to identify a proxy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ProxyKind {
    /// Canonical minimal proxy.
    Eip1167,
    /// Minimal proxy with appended immutable data.
    Cwia,
    /// Proxy whose implementation is stored in the ERC-1967 implementation slot.
    Eip1967,
    /// Proxy that queries an ERC-1967 beacon.
    Beacon,
    /// ERC-2535 diamond discovered through its loupe.
    Diamond,
}

/// A candidate interpretation of a word in the head of an ABI-encoded CWIA payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CwiaAbiWord {
    /// A word whose type cannot be determined from the payload alone.
    Word {
        /// The untyped, full-width word.
        value: B256,
    },
    /// A candidate pointer to a length-prefixed, word-padded byte sequence.
    Dynamic {
        /// Offset of the byte sequence's length word from the start of the payload.
        offset: usize,
        /// The bytes, excluding length and padding.
        bytes: Bytes,
        /// UTF-8 rendering when all bytes make up valid, printable text.
        utf8: Option<String>,
    },
}

/// A facet and its installed selectors, reported by an ERC-2535 loupe call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ProxyFacet {
    /// Address that supplies the facet's implementation.
    pub address: Address,
    /// Function selectors installed on the diamond for this facet.
    pub selectors: Vec<FixedBytes<4>>,
}

/// Proxy information found during opt-in decompilation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ProxyMetadata {
    /// The pattern used to identify the proxy.
    #[serde(rename = "type")]
    pub kind: ProxyKind,
    /// Target address, when supplied as an address.
    pub address: Option<Address>,
    /// Discovered implementation address.
    pub implementation: Option<Address>,
    /// Complete immutable payload as appended to the runtime.
    pub cwia_args: Option<Bytes>,
    /// Candidate ABI interpretation when the payload has a canonical dynamic layout.
    pub cwia_abi_words: Option<Vec<CwiaAbiWord>>,
    /// Beacon address from the ERC-1967 beacon slot.
    pub beacon: Option<Address>,
    /// Address from the ERC-1967 admin slot, when populated.
    pub admin: Option<Address>,
    /// Facet addresses and their installed function selectors.
    pub facets: Vec<ProxyFacet>,
    /// Whether the output is based on the implementation's bytecode.
    pub followed: bool,
    /// Discovery failures or scope limits that affect the interpretation of the output.
    pub diagnostics: Vec<String>,
}

impl ProxyMetadata {
    fn new(kind: ProxyKind, address: Option<Address>) -> Self {
        Self {
            kind,
            address,
            implementation: None,
            cwia_args: None,
            cwia_abi_words: None,
            beacon: None,
            admin: None,
            facets: Vec::new(),
            followed: false,
            diagnostics: Vec::new(),
        }
    }

    pub(super) fn source_note(&self) -> String {
        if self.followed {
            if let Some(implementation) = self.implementation {
                return format!(
                    "// Decompiled runtime from proxy implementation {implementation}.\n\n"
                );
            }
        }
        "// Proxy shell analysis. See proxy metadata for resolution details.\n\n".to_string()
    }
}

/// Discover the proxy and return its implementation bytecode, if fetchable. A failed
/// lookup preserves both the shell and any independently established metadata.
pub(super) async fn resolve(
    bytecode: &[u8],
    address: Option<Address>,
    rpc_url: &str,
) -> (Option<ProxyMetadata>, Option<Vec<u8>>) {
    let clone = detect_eip1167_implementation(bytecode).map(|implementation| {
        let args = extract_cwia_args(bytecode);
        let kind = if args.is_some() { ProxyKind::Cwia } else { ProxyKind::Eip1167 };
        let mut metadata = ProxyMetadata::new(kind, address);
        metadata.implementation = (!implementation.is_zero()).then_some(implementation);
        metadata.cwia_abi_words = args.and_then(decode_cwia_abi_words);
        metadata.cwia_args = args.map(Bytes::copy_from_slice);
        metadata
    });

    let inspect_slots = address.is_some() && has_delegatecall(bytecode);
    if clone.is_none() && (!inspect_slots || rpc_url.is_empty()) {
        return (None, None);
    }
    let provider = match MultiTransportProvider::connect(rpc_url).await {
        Ok(provider) => provider,
        Err(_) => {
            let metadata = clone.map(|mut metadata| {
                let reason = if rpc_url.is_empty() {
                    "an RPC URL is required to fetch implementation bytecode"
                } else {
                    "could not connect to RPC to fetch implementation bytecode"
                };
                metadata.diagnostics.push(reason.to_string());
                metadata
            });
            return (metadata, None);
        }
    };

    let mut metadata = match (clone, address) {
        (Some(clone), _) => clone,
        (None, Some(address)) => match inspect_address(&provider, address).await {
            Some(metadata) => metadata,
            None => return (None, None),
        },
        (None, None) => return (None, None),
    };
    let implementation_code = match metadata.implementation {
        Some(implementation) if Some(implementation) == address => {
            metadata.diagnostics.push("implementation points to the proxy itself".to_string());
            None
        }
        Some(implementation) => match provider.get_code_at(implementation).await {
            Ok(code) if !code.is_empty() => {
                metadata.followed = true;
                Some(code)
            }
            Ok(_) => {
                metadata.diagnostics.push("implementation has no runtime bytecode".to_string());
                None
            }
            Err(_) => {
                metadata.diagnostics.push("could not fetch implementation bytecode".to_string());
                None
            }
        },
        None => {
            if metadata.kind != ProxyKind::Diamond {
                metadata.diagnostics.push("implementation address is unavailable".to_string());
            }
            None
        }
    };

    (Some(metadata), implementation_code)
}

async fn inspect_address(
    provider: &MultiTransportProvider,
    address: Address,
) -> Option<ProxyMetadata> {
    let implementation = read_address_slot(provider, address, IMPLEMENTATION_SLOT).await;
    let beacon = read_address_slot(provider, address, BEACON_SLOT).await;
    let admin = read_address_slot(provider, address, ADMIN_SLOT).await;

    let mut metadata = ProxyMetadata::new(ProxyKind::Eip1967, Some(address));
    metadata.admin = admin.ok().flatten();
    metadata.beacon = beacon.ok().flatten();
    metadata.implementation = implementation.ok().flatten();
    if metadata.implementation.is_some() {
        if metadata.beacon.is_some() {
            metadata.diagnostics.push(
                "both ERC-1967 implementation and beacon slots are populated; the implementation slot takes precedence".to_string(),
            );
        }
    } else if implementation == Ok(None) && metadata.beacon.is_some() {
        metadata.kind = ProxyKind::Beacon;
        let beacon_address = metadata.beacon?;
        // A conforming beacon must return the same implementation for any caller.
        metadata.implementation = provider
            .call(beacon_address, implementationCall::SELECTOR.into())
            .await
            .ok()
            .and_then(|bytes| decode_abi_address(&bytes).ok())
            .flatten();
        if metadata.implementation.is_none() {
            metadata.diagnostics.push("beacon implementation() did not return an address".into());
        }
    } else if metadata.beacon.is_none() && metadata.admin.is_none() {
        let bytes = provider.call(address, facetsCall::SELECTOR.into()).await.ok()?;
        metadata.kind = ProxyKind::Diamond;
        metadata.facets = decode_facets(&bytes)?;
        metadata.diagnostics.push(
            "facet routing discovered; the decompiled output covers the diamond shell".into(),
        );
        return Some(metadata);
    }

    for (slot, result) in [("implementation", implementation), ("beacon", beacon), ("admin", admin)]
    {
        if let Err(reason) = result {
            metadata.diagnostics.push(format!("ERC-1967 {slot} slot {reason}"));
        }
    }
    Some(metadata)
}

async fn read_address_slot(
    provider: &MultiTransportProvider,
    address: Address,
    slot: B256,
) -> Result<Option<Address>, &'static str> {
    let word = provider
        .get_storage_at(address, U256::from_be_bytes(slot.0))
        .await
        .map_err(|_| "could not be read")?;
    decode_abi_address(&word.to_be_bytes::<32>())
}

fn decode_abi_address(bytes: &[u8]) -> Result<Option<Address>, &'static str> {
    let word: &[u8; 32] = bytes.try_into().map_err(|_| "does not contain one address word")?;
    if word[..12] != [0; 12] {
        return Err("does not contain a zero-padded address");
    }
    let address = Address::from_slice(&word[12..]);
    Ok((!address.is_zero()).then_some(address))
}

fn decode_facets(bytes: &[u8]) -> Option<Vec<ProxyFacet>> {
    let facets = facetsCall::abi_decode_returns_validate(bytes).ok()?;
    if facets.is_empty() {
        return None;
    }

    let mut addresses = BTreeSet::new();
    let mut selectors = BTreeSet::new();
    facets
        .into_iter()
        .map(|facet| {
            if facet.facetAddress.is_zero() ||
                !addresses.insert(facet.facetAddress) ||
                facet.functionSelectors.is_empty() ||
                facet.functionSelectors.iter().any(|selector| !selectors.insert(*selector))
            {
                return None;
            }
            Some(ProxyFacet { address: facet.facetAddress, selectors: facet.functionSelectors })
        })
        .collect()
}

fn has_delegatecall(bytecode: &[u8]) -> bool {
    let mut pc = 0;
    while let Some(&opcode) = bytecode.get(pc) {
        if opcode == 0xf4 {
            return true;
        }
        pc += 1;
        if (0x60..=0x7f).contains(&opcode) {
            pc += usize::from(opcode - 0x5f);
        }
    }
    false
}

fn read_size(word: &[u8; 32]) -> Option<usize> {
    usize::try_from(U256::from_be_bytes(*word)).ok()
}

fn decode_cwia_abi_words(args: &[u8]) -> Option<Vec<CwiaAbiWord>> {
    let (words, trailing) = args.as_chunks::<32>();
    if !trailing.is_empty() {
        return None;
    }
    // A flat ABI tuple with dynamic members starts its first tail just past the head.
    // Require canonical offsets, padding and complete coverage before offering an interpretation.
    let head_len = words
        .iter()
        .enumerate()
        .filter_map(|(index, word)| {
            let offset = read_size(word)?;
            (offset % 32 == 0 && offset / 32 > index && offset < args.len()).then_some(offset)
        })
        .min()?;
    let mut tail = head_len;
    let mut dynamic = false;
    let head = words[..head_len / 32]
        .iter()
        .map(|word| {
            let offset = tail;
            if read_size(word) != Some(offset) {
                return Some(CwiaAbiWord::Word { value: B256::from(*word) });
            }
            let size = read_size(words.get(offset / 32)?)?;
            let start = offset.checked_add(32)?;
            let end = start.checked_add(size)?;
            tail = end.checked_next_multiple_of(32)?;
            if args.get(end..tail)?.iter().any(|&byte| byte != 0) {
                return None;
            }
            let bytes = args.get(start..end)?;
            let utf8 = std::str::from_utf8(bytes)
                .ok()
                .filter(|text| !text.chars().any(char::is_control))
                .map(str::to_owned);
            dynamic = true;
            Some(CwiaAbiWord::Dynamic { offset, bytes: Bytes::copy_from_slice(bytes), utf8 })
        })
        .collect::<Option<Vec<_>>>()?;
    (dynamic && tail == args.len()).then_some(head)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloy::{hex, primitives::address};
    use serde_json::{json, Value};
    use std::time::Duration;
    use tokio::{
        io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
        net::TcpListener,
        task::JoinHandle,
        time::timeout,
    };

    const PROXY: Address = address!("a977e93fdc31d0edb00ac5146a9e51ddfbdef5df");
    const IMPLEMENTATION: Address = address!("05f2bed36de7c2adf4f847c093b6b5e0d2526b55");
    const BEACON: Address = address!("bb000000000000000000000000000000000000bb");
    const ADMIN: Address = address!("aa000000000000000000000000000000000000aa");
    const INK_CLONE: &str = include_str!("../../tests/fixtures/proxy/ink-cwia.hex");
    const INK_IMPLEMENTATION: &str =
        include_str!("../../tests/fixtures/proxy/ink-implementation.hex");

    async fn replay(expected: Vec<(&'static str, Value, Value)>) -> (String, JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let task = tokio::spawn(async move {
            for (method, params, result) in expected {
                let (stream, _) = timeout(Duration::from_secs(5), listener.accept())
                    .await
                    .expect("decompile did not send the expected RPC request")
                    .unwrap();
                let mut stream = BufReader::new(stream);
                let mut content_length = 0;
                loop {
                    let mut line = String::new();
                    assert_ne!(stream.read_line(&mut line).await.unwrap(), 0);
                    if line == "\r\n" {
                        break;
                    }
                    if let Some(length) = line.to_ascii_lowercase().strip_prefix("content-length:")
                    {
                        content_length = length.trim().parse().unwrap();
                    }
                }
                let mut body = vec![0; content_length];
                stream.read_exact(&mut body).await.unwrap();
                let request: Value = serde_json::from_slice(&body).unwrap();
                assert_eq!(request["method"], method);
                if method == "eth_call" {
                    assert_eq!(request["params"][0]["to"], params[0]["to"]);
                    let calldata = request["params"][0]
                        .get("input")
                        .unwrap_or_else(|| &request["params"][0]["data"]);
                    assert_eq!(calldata, &params[0]["input"]);
                    assert_eq!(request["params"][1], params[1]);
                } else {
                    assert_eq!(request["params"], params);
                }
                let response =
                    json!({"jsonrpc": "2.0", "id": request["id"], "result": result}).to_string();
                let headers = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    response.len()
                );
                stream.write_all(headers.as_bytes()).await.unwrap();
                stream.write_all(response.as_bytes()).await.unwrap();
            }
        });
        (url, task)
    }

    fn address_word(address: Address) -> B256 {
        let mut word = B256::ZERO;
        word[12..].copy_from_slice(address.as_slice());
        word
    }

    fn storage_request(slot: B256, address: Address) -> (&'static str, Value, Value) {
        (
            "eth_getStorageAt",
            json!([PROXY, U256::from_be_bytes(slot.0), "latest"]),
            json!(address_word(address)),
        )
    }

    #[tokio::test]
    async fn detects_ink_cwia_offline() {
        let shell = hex::decode(INK_CLONE.trim()).unwrap();
        let (metadata, code) = resolve(&shell, Some(PROXY), "").await;
        assert!(code.is_none());
        let metadata = metadata.unwrap();
        assert_eq!(metadata.kind, ProxyKind::Cwia);
        assert_eq!(metadata.implementation, Some(IMPLEMENTATION));
        assert_eq!(metadata.cwia_args.unwrap().len(), 384);
        let words = metadata.cwia_abi_words.unwrap();
        assert_eq!(words.len(), 4);
        assert_eq!(words[0], CwiaAbiWord::Word { value: B256::with_last_byte(2) });
        let CwiaAbiWord::Dynamic { utf8, .. } = &words[2] else {
            panic!("expected dynamic word for the symbol");
        };
        assert_eq!(utf8.as_deref(), Some("INKUBATOR"));
        assert!(!metadata.followed);
    }

    #[tokio::test]
    async fn follows_ink_implementation_over_replayed_rpc() {
        let (url, task) = replay(vec![(
            "eth_getCode",
            json!([IMPLEMENTATION, "latest"]),
            json!(INK_IMPLEMENTATION.trim()),
        )])
        .await;
        let args = crate::DecompilerArgsBuilder::new()
            .target(INK_CLONE.trim().to_owned())
            .rpc_url(url)
            .skip_resolving(true)
            .follow_proxies(true)
            .timeout(100)
            .build()
            .unwrap();
        let result = crate::decompile(args).await.unwrap();
        task.await.unwrap();
        let metadata = result.proxy.unwrap();
        assert!(metadata.followed);
        assert_eq!(metadata.kind, ProxyKind::Cwia);
        assert_eq!(metadata.implementation, Some(IMPLEMENTATION));
        assert_eq!(result.abi.functions.len(), 45);
        assert!(
            result.abi.functions.contains_key("Unresolved_06fdde03"),
            "{:?}",
            result.abi.functions.keys()
        );
    }

    #[tokio::test]
    async fn follows_erc1967_implementation_and_reports_admin() {
        let (url, task) = replay(vec![
            storage_request(IMPLEMENTATION_SLOT, IMPLEMENTATION),
            storage_request(BEACON_SLOT, Address::ZERO),
            storage_request(ADMIN_SLOT, ADMIN),
            ("eth_getCode", json!([IMPLEMENTATION, "latest"]), json!("0x6000")),
        ])
        .await;
        let (metadata, code) = resolve(&[0xf4], Some(PROXY), &url).await;
        task.await.unwrap();
        let metadata = metadata.unwrap();
        assert_eq!(metadata.kind, ProxyKind::Eip1967);
        assert_eq!(metadata.implementation, Some(IMPLEMENTATION));
        assert_eq!(metadata.admin, Some(ADMIN));
        assert_eq!(code, Some(vec![0x60, 0x00]));
    }

    #[tokio::test]
    async fn follows_erc1967_beacon_implementation() {
        let (url, task) = replay(vec![
            storage_request(IMPLEMENTATION_SLOT, Address::ZERO),
            storage_request(BEACON_SLOT, BEACON),
            storage_request(ADMIN_SLOT, Address::ZERO),
            (
                "eth_call",
                json!([{"to": BEACON, "input": Bytes::from(implementationCall::SELECTOR)}, "latest"]),
                json!(address_word(IMPLEMENTATION)),
            ),
            ("eth_getCode", json!([IMPLEMENTATION, "latest"]), json!("0x6000")),
        ])
        .await;
        let (metadata, code) = resolve(&[0xf4], Some(PROXY), &url).await;
        task.await.unwrap();
        let metadata = metadata.unwrap();
        assert_eq!(metadata.kind, ProxyKind::Beacon);
        assert_eq!(metadata.beacon, Some(BEACON));
        assert_eq!(metadata.implementation, Some(IMPLEMENTATION));
        assert_eq!(code, Some(vec![0x60, 0x00]));
    }

    #[tokio::test]
    async fn discovers_erc2535_facet_routes() {
        let selector: FixedBytes<4> = "0x1234abcd".parse().unwrap();
        let facets =
            vec![Facet { facetAddress: IMPLEMENTATION, functionSelectors: vec![selector] }];
        let (url, task) = replay(vec![
            storage_request(IMPLEMENTATION_SLOT, Address::ZERO),
            storage_request(BEACON_SLOT, Address::ZERO),
            storage_request(ADMIN_SLOT, Address::ZERO),
            (
                "eth_call",
                json!([{"to": PROXY, "input": Bytes::from(facetsCall::SELECTOR)}, "latest"]),
                json!(Bytes::from(facetsCall::abi_encode_returns(&facets))),
            ),
        ])
        .await;
        let (metadata, code) = resolve(&[0xf4], Some(PROXY), &url).await;
        task.await.unwrap();
        let metadata = metadata.unwrap();
        assert_eq!(metadata.kind, ProxyKind::Diamond);
        assert_eq!(
            metadata.facets,
            [ProxyFacet { address: IMPLEMENTATION, selectors: vec![selector] }]
        );
        assert!(!metadata.followed);
        assert!(code.is_none());
    }
}
