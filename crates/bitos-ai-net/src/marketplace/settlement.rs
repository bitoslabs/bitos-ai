//! Multi-recipient payment settlement adapters (T-14.4).
//!
//! Defines the narrow [`PaymentSettlementAdapter`] trait plus a deterministic
//! offline [`MockPaymentAdapter`]. Feature `nostr-payments` enables the live
//! contract adapters for **LNbits Split Payments** and **NWC (NIP-47)**.
//! Adapters never log credentials, API keys, or decrypted wallet payloads.

use std::collections::HashMap;
use std::fmt;

use crate::error::{NetError, NetResult};

/// Invoice returned by a settlement adapter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PaymentInvoice {
    /// BOLT11 payment request.
    pub invoice: String,
    /// Payment hash identifying the invoice.
    pub payment_hash: String,
    /// Amount in millisatoshis.
    pub amount_msats: u64,
}

/// Result of an outgoing payment attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PaymentReceipt {
    pub payment_hash: String,
    pub preimage: Option<String>,
    pub paid: bool,
    pub fee_msats: u64,
    pub amount_msats: u64,
}

/// One payout leg for a multi-recipient split settlement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PayoutInstruction {
    pub worker_id: String,
    /// Destination payment request / Lightning address / invoice.
    pub destination: String,
    pub amount_msats: u64,
}

impl PayoutInstruction {
    /// Construct a payout leg.
    #[must_use]
    pub fn new(
        worker_id: impl Into<String>,
        destination: impl Into<String>,
        amount_msats: u64,
    ) -> Self {
        Self {
            worker_id: worker_id.into(),
            destination: destination.into(),
            amount_msats,
        }
    }
}

/// Result of one payout leg.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PayoutResult {
    pub worker_id: String,
    pub paid_msats: u64,
    pub success: bool,
    pub payment_hash: Option<String>,
    pub reference: Option<String>,
    /// `true` when a free contributor's `0` msat leg was intentionally skipped.
    pub skipped_zero: bool,
}

/// Narrow payment settlement adapter boundary.
pub trait PaymentSettlementAdapter {
    /// Stable adapter name for traces/telemetry (never includes secrets).
    fn adapter_name(&self) -> &'static str;
    /// Create an incoming Lightning invoice for `amount_msats`.
    fn create_invoice(&mut self, amount_msats: u64, memo: &str) -> NetResult<PaymentInvoice>;
    /// Pay an outgoing BOLT11 invoice.
    fn pay_invoice(&mut self, invoice: &str) -> NetResult<PaymentReceipt>;
    /// Pay multiple recipients in one split settlement (`0` msat legs are skipped).
    fn split_payout(&mut self, payouts: &[PayoutInstruction]) -> NetResult<Vec<PayoutResult>>;
    /// Verify whether a payment hash has settled.
    fn verify_payment(&mut self, payment_hash: &str) -> NetResult<bool>;
}

/// Deterministic FNV-1a hash helper for mock payment identifiers.
fn deterministic_hex(seed: u64, input: &str) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325u64 ^ seed;
    for byte in input.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// Offline deterministic mock adapter used by tests and dry-run flows.
#[derive(Debug, Clone)]
pub struct MockPaymentAdapter {
    seed: u64,
    counter: u64,
    invoices: HashMap<String, PaymentInvoice>,
    receipts: HashMap<String, PaymentReceipt>,
    payout_batches: Vec<Vec<PayoutInstruction>>,
}

impl MockPaymentAdapter {
    /// Create a deterministic adapter with an explicit seed.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            counter: 0,
            invoices: HashMap::new(),
            receipts: HashMap::new(),
            payout_batches: Vec::new(),
        }
    }

    /// Mark a previously created invoice as settled (used by offline tests).
    pub fn mark_invoice_paid(&mut self, payment_hash: &str) -> NetResult<()> {
        let invoice =
            self.invoices.get(payment_hash).cloned().ok_or_else(|| {
                NetError::Marketplace(format!("unknown invoice `{payment_hash}`"))
            })?;
        self.receipts.insert(
            payment_hash.to_owned(),
            PaymentReceipt {
                payment_hash: payment_hash.to_owned(),
                preimage: Some(deterministic_hex(
                    self.seed,
                    &format!("preimage:{payment_hash}"),
                )),
                paid: true,
                fee_msats: 0,
                amount_msats: invoice.amount_msats,
            },
        );
        Ok(())
    }

    /// Recorded split payout batches (for contract assertions).
    #[must_use]
    pub fn payout_batches(&self) -> &[Vec<PayoutInstruction>] {
        &self.payout_batches
    }
}

impl PaymentSettlementAdapter for MockPaymentAdapter {
    fn adapter_name(&self) -> &'static str {
        "mock"
    }

    fn create_invoice(&mut self, amount_msats: u64, memo: &str) -> NetResult<PaymentInvoice> {
        if amount_msats == 0 {
            return Err(NetError::Marketplace(
                "invoice amount_msats must be > 0".into(),
            ));
        }
        self.counter = self.counter.saturating_add(1);
        let payment_hash = deterministic_hex(
            self.seed,
            &format!("invoice:{amount_msats}:{memo}:{}", self.counter),
        );
        let invoice = format!("lnbcrt{amount_msats}n1mock{payment_hash}");
        let record = PaymentInvoice {
            invoice,
            payment_hash: payment_hash.clone(),
            amount_msats,
        };
        self.invoices.insert(payment_hash, record.clone());
        Ok(record)
    }

    fn pay_invoice(&mut self, invoice: &str) -> NetResult<PaymentReceipt> {
        if !invoice.starts_with("lnbc") {
            return Err(NetError::Marketplace(
                "invalid BOLT11 invoice prefix".into(),
            ));
        }
        self.counter = self.counter.saturating_add(1);
        let payment_hash = deterministic_hex(self.seed, &format!("pay:{invoice}:{}", self.counter));
        let receipt = PaymentReceipt {
            payment_hash: payment_hash.clone(),
            preimage: Some(deterministic_hex(
                self.seed,
                &format!("preimage:{payment_hash}"),
            )),
            paid: true,
            fee_msats: 0,
            amount_msats: self
                .invoices
                .values()
                .find(|record| record.invoice == invoice)
                .map_or(0, |record| record.amount_msats),
        };
        self.receipts.insert(payment_hash, receipt.clone());
        Ok(receipt)
    }

    fn split_payout(&mut self, payouts: &[PayoutInstruction]) -> NetResult<Vec<PayoutResult>> {
        self.payout_batches.push(payouts.to_vec());
        let mut results = Vec::with_capacity(payouts.len());
        for payout in payouts {
            if payout.amount_msats == 0 {
                results.push(PayoutResult {
                    worker_id: payout.worker_id.clone(),
                    paid_msats: 0,
                    success: true,
                    payment_hash: None,
                    reference: Some("zero-sat-skip".to_owned()),
                    skipped_zero: true,
                });
                continue;
            }
            if payout.destination.trim().is_empty() {
                return Err(NetError::Marketplace(format!(
                    "payout destination for worker `{}` must not be empty",
                    payout.worker_id
                )));
            }
            self.counter = self.counter.saturating_add(1);
            let payment_hash = deterministic_hex(
                self.seed,
                &format!(
                    "payout:{}:{}:{}",
                    payout.worker_id, payout.destination, self.counter
                ),
            );
            results.push(PayoutResult {
                worker_id: payout.worker_id.clone(),
                paid_msats: payout.amount_msats,
                success: true,
                payment_hash: Some(payment_hash.clone()),
                reference: Some(format!("mock-payout-{payment_hash}")),
                skipped_zero: false,
            });
        }
        Ok(results)
    }

    fn verify_payment(&mut self, payment_hash: &str) -> NetResult<bool> {
        Ok(self
            .receipts
            .get(payment_hash)
            .is_some_and(|receipt| receipt.paid))
    }
}

/// Redacted credential wrapper that never prints its secret in `Debug`/`Display`.
#[derive(Clone, PartialEq, Eq)]
pub struct RedactedCredential(String);

impl RedactedCredential {
    /// Wrap a secret credential.
    #[must_use]
    pub fn new(secret: impl Into<String>) -> Self {
        Self(secret.into())
    }

    /// Borrow the secret value for authorized request construction only.
    #[must_use]
    pub fn expose(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for RedactedCredential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[REDACTED]")
    }
}

impl fmt::Display for RedactedCredential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[REDACTED]")
    }
}

#[cfg(feature = "nostr-payments")]
mod live_adapters {
    use std::collections::HashMap;
    use std::fmt;

    use serde_json::{Value, json};

    use crate::error::{NetError, NetResult};
    use crate::nostr::event::NostrEvent;
    use crate::nostr::keys::{NostrKeypair, from_hex_32};
    use crate::nostr::nip44::{Nip44Cipher, x25519_pubkey};

    use super::{
        PaymentInvoice, PaymentReceipt, PaymentSettlementAdapter, PayoutInstruction, PayoutResult,
        RedactedCredential, deterministic_hex,
    };

    /// Minimal HTTP transport abstraction for LNbits contract tests and live clients.
    #[derive(Clone, PartialEq, Eq)]
    pub struct HttpRequest {
        pub method: String,
        pub url: String,
        pub headers: Vec<(String, String)>,
        pub body: Option<String>,
    }

    impl fmt::Debug for HttpRequest {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            let headers: Vec<(String, String)> = self
                .headers
                .iter()
                .map(|(name, value)| {
                    let sensitive = name.eq_ignore_ascii_case("x-api-key")
                        || name.eq_ignore_ascii_case("authorization");
                    (
                        name.clone(),
                        if sensitive {
                            "[REDACTED]".to_owned()
                        } else {
                            value.clone()
                        },
                    )
                })
                .collect();
            f.debug_struct("HttpRequest")
                .field("method", &self.method)
                .field("url", &self.url)
                .field("headers", &headers)
                .field("body", &self.body)
                .finish()
        }
    }

    /// HTTP response returned by a [`PaymentHttpTransport`].
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct HttpResponse {
        pub status: u16,
        pub body: String,
    }

    /// Pluggable HTTP transport (mock in tests, live client in production).
    pub trait PaymentHttpTransport: Send + Sync {
        fn send(&self, request: &HttpRequest) -> NetResult<HttpResponse>;
    }

    /// LNbits Split Payments adapter (REST API `/api/v1/payments`).
    ///
    /// `api_key` is stored in a redacted wrapper and never included in `Debug`
    /// output or error messages. `split_payout` issues one outgoing payment per
    /// positive-amount leg and skips `0` msat free-contributor legs.
    pub struct LnbitsAdapter {
        base_url: String,
        api_key: RedactedCredential,
        transport: Box<dyn PaymentHttpTransport>,
    }

    impl fmt::Debug for LnbitsAdapter {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("LnbitsAdapter")
                .field("base_url", &self.base_url)
                .field("api_key", &"[REDACTED]")
                .finish_non_exhaustive()
        }
    }

    impl LnbitsAdapter {
        /// Create an LNbits adapter. Fails if `base_url` or `api_key` is empty.
        pub fn new(
            base_url: impl Into<String>,
            api_key: impl Into<String>,
            transport: Box<dyn PaymentHttpTransport>,
        ) -> NetResult<Self> {
            let base_url = base_url.into().trim().trim_end_matches('/').to_owned();
            if base_url.is_empty() {
                return Err(NetError::Marketplace(
                    "LNbits base_url must not be empty".into(),
                ));
            }
            let api_key = api_key.into();
            if api_key.trim().is_empty() {
                return Err(NetError::Marketplace(
                    "LNbits api_key must not be empty".into(),
                ));
            }
            Ok(Self {
                base_url,
                api_key: RedactedCredential::new(api_key),
                transport,
            })
        }

        fn headers(&self) -> Vec<(String, String)> {
            vec![
                ("X-Api-Key".to_owned(), self.api_key.expose().to_owned()),
                ("Content-Type".to_owned(), "application/json".to_owned()),
                ("Accept".to_owned(), "application/json".to_owned()),
            ]
        }

        fn parse_json_response(status: u16, body: &str, operation: &str) -> NetResult<Value> {
            if !(200..300).contains(&status) {
                // Deliberately omit response body: it may echo sensitive data.
                return Err(NetError::Marketplace(format!(
                    "LNbits {operation} failed with HTTP status {status}"
                )));
            }
            serde_json::from_str(body).map_err(|_| {
                NetError::Marketplace(format!(
                    "LNbits {operation} returned invalid JSON (status {status})"
                ))
            })
        }

        fn post_payment(&self, payload: &Value, operation: &str) -> NetResult<Value> {
            let body = serde_json::to_string(payload).map_err(|_| {
                NetError::Marketplace(format!("LNbits {operation} payload encoding failed"))
            })?;
            let response = self.transport.send(&HttpRequest {
                method: "POST".to_owned(),
                url: format!("{}/api/v1/payments", self.base_url),
                headers: self.headers(),
                body: Some(body),
            })?;
            Self::parse_json_response(response.status, &response.body, operation)
        }

        fn get_payment(&self, payment_hash: &str) -> NetResult<Value> {
            let response = self.transport.send(&HttpRequest {
                method: "GET".to_owned(),
                url: format!("{}/api/v1/payments/{payment_hash}", self.base_url),
                headers: self.headers(),
                body: None,
            })?;
            Self::parse_json_response(response.status, &response.body, "lookup payment")
        }
    }

    impl PaymentSettlementAdapter for LnbitsAdapter {
        fn adapter_name(&self) -> &'static str {
            "lnbits"
        }

        fn create_invoice(&mut self, amount_msats: u64, memo: &str) -> NetResult<PaymentInvoice> {
            if amount_msats == 0 {
                return Err(NetError::Marketplace(
                    "invoice amount_msats must be > 0".into(),
                ));
            }
            let value = self.post_payment(
                &json!({
                    "out": false,
                    "amount": amount_msats,
                    "unit": "msat",
                    "memo": memo,
                    "expiry": 3600,
                }),
                "create invoice",
            )?;
            let invoice = value
                .get("payment_request")
                .or_else(|| value.get("bolt11"))
                .and_then(Value::as_str)
                .filter(|value| !value.is_empty())
                .ok_or_else(|| {
                    NetError::Marketplace(
                        "LNbits create invoice response missing payment_request".into(),
                    )
                })?
                .to_owned();
            let payment_hash = value
                .get("payment_hash")
                .and_then(Value::as_str)
                .filter(|value| !value.is_empty())
                .ok_or_else(|| {
                    NetError::Marketplace(
                        "LNbits create invoice response missing payment_hash".into(),
                    )
                })?
                .to_owned();
            let returned_amount = value
                .get("amount")
                .and_then(Value::as_u64)
                .unwrap_or(amount_msats);
            Ok(PaymentInvoice {
                invoice,
                payment_hash,
                amount_msats: returned_amount,
            })
        }

        fn pay_invoice(&mut self, invoice: &str) -> NetResult<PaymentReceipt> {
            if invoice.trim().is_empty() {
                return Err(NetError::Marketplace(
                    "cannot pay an empty BOLT11 invoice".into(),
                ));
            }
            let value = self.post_payment(
                &json!({
                    "out": true,
                    "bolt11": invoice,
                }),
                "pay invoice",
            )?;
            let payment_hash = value
                .get("payment_hash")
                .and_then(Value::as_str)
                .filter(|value| !value.is_empty())
                .map_or_else(|| deterministic_hex(0, invoice), str::to_owned);
            let preimage = value
                .get("preimage")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let fee_msats = value
                .get("fee")
                .and_then(Value::as_u64)
                .or_else(|| value.get("fee_msat").and_then(Value::as_u64))
                .unwrap_or(0);
            Ok(PaymentReceipt {
                payment_hash,
                preimage,
                paid: true,
                fee_msats,
                amount_msats: value.get("amount").and_then(Value::as_u64).unwrap_or(0),
            })
        }

        fn split_payout(&mut self, payouts: &[PayoutInstruction]) -> NetResult<Vec<PayoutResult>> {
            let mut results = Vec::with_capacity(payouts.len());
            for payout in payouts {
                if payout.amount_msats == 0 {
                    results.push(PayoutResult {
                        worker_id: payout.worker_id.clone(),
                        paid_msats: 0,
                        success: true,
                        payment_hash: None,
                        reference: Some("zero-sat-skip".to_owned()),
                        skipped_zero: true,
                    });
                    continue;
                }
                if payout.destination.trim().is_empty() {
                    return Err(NetError::Marketplace(format!(
                        "payout destination for worker `{}` must not be empty",
                        payout.worker_id
                    )));
                }
                let receipt = self.pay_invoice(&payout.destination)?;
                results.push(PayoutResult {
                    worker_id: payout.worker_id.clone(),
                    paid_msats: payout.amount_msats,
                    success: receipt.paid,
                    payment_hash: Some(receipt.payment_hash.clone()),
                    reference: Some(format!("lnbits:{}", receipt.payment_hash)),
                    skipped_zero: false,
                });
            }
            Ok(results)
        }

        fn verify_payment(&mut self, payment_hash: &str) -> NetResult<bool> {
            if payment_hash.trim().is_empty() {
                return Err(NetError::Marketplace(
                    "payment_hash must not be empty".into(),
                ));
            }
            let value = self.get_payment(payment_hash)?;
            Ok(value.get("paid").and_then(Value::as_bool).unwrap_or(false)
                || value.get("status").and_then(Value::as_str) == Some("success"))
        }
    }

    /// Transport sending a NIP-47 kind `23194` request and returning kind `23195` response.
    pub trait NwcRelayTransport: Send + Sync {
        fn send_nwc_event(&self, relay_url: &str, request: &NostrEvent) -> NetResult<NostrEvent>;
    }

    /// NWC (NIP-47) adapter over NIP-44 encrypted kind `23194`/`23195` events.
    pub struct NwcAdapter {
        relay_url: String,
        wallet_x25519_pub_hex: String,
        client_keys: NostrKeypair,
        transport: Box<dyn NwcRelayTransport>,
        invoice_hashes: HashMap<String, String>,
    }

    impl fmt::Debug for NwcAdapter {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("NwcAdapter")
                .field("relay_url", &self.relay_url)
                .field("wallet_x25519_pub_hex", &"[REDACTED]")
                .field("client_keys", &"[REDACTED]")
                .finish_non_exhaustive()
        }
    }

    impl NwcAdapter {
        /// Create an NWC adapter bound to a wallet service pubkey and client keypair.
        pub fn new(
            relay_url: impl Into<String>,
            wallet_x25519_pub_hex: &str,
            client_keys: NostrKeypair,
            transport: Box<dyn NwcRelayTransport>,
        ) -> NetResult<Self> {
            let relay_url = relay_url.into();
            if relay_url.trim().is_empty() {
                return Err(NetError::Marketplace(
                    "NWC relay_url must not be empty".into(),
                ));
            }
            let _ = from_hex_32(wallet_x25519_pub_hex.trim())?;
            Ok(Self {
                relay_url: relay_url.trim().to_owned(),
                wallet_x25519_pub_hex: wallet_x25519_pub_hex.trim().to_owned(),
                client_keys,
                transport,
                invoice_hashes: HashMap::new(),
            })
        }

        fn send_request(&mut self, method: &str, params: &Value) -> NetResult<Value> {
            let wallet_x25519 = from_hex_32(&self.wallet_x25519_pub_hex)?;
            let cipher = Nip44Cipher::between(&self.client_keys, &wallet_x25519);
            let request_payload = serde_json::to_string(&json!({
                "method": method,
                "params": params,
            }))
            .map_err(|_| NetError::Marketplace("NWC request encoding failed".into()))?;
            let ciphertext = cipher.encrypt(&request_payload)?;
            let tags = vec![
                vec!["p".to_owned(), self.wallet_x25519_pub_hex.clone()],
                vec![
                    "x25519".to_owned(),
                    crate::nostr::keys::to_hex(&x25519_pubkey(&self.client_keys)),
                ],
            ];
            let request_event = NostrEvent::new_signed(&self.client_keys, 23194, tags, ciphertext)?;
            let response = self
                .transport
                .send_nwc_event(&self.relay_url, &request_event)?;
            if response.kind != 23195 {
                return Err(NetError::Marketplace(format!(
                    "NWC response has unexpected kind {}",
                    response.kind
                )));
            }
            if !response.verify_id()? {
                return Err(NetError::Marketplace(
                    "NWC response event id verification failed".into(),
                ));
            }
            let plaintext = cipher.decrypt(&response.content)?;
            let value: Value = serde_json::from_str(&plaintext).map_err(|_| {
                NetError::Marketplace("NWC response payload is not valid JSON".into())
            })?;
            if let Some(error) = value.get("error")
                && !error.is_null()
            {
                return Err(NetError::Marketplace(
                    "NWC wallet returned an error response".into(),
                ));
            }
            value
                .get("result")
                .cloned()
                .ok_or_else(|| NetError::Marketplace("NWC response missing result".into()))
        }
    }

    impl PaymentSettlementAdapter for NwcAdapter {
        fn adapter_name(&self) -> &'static str {
            "nwc"
        }

        fn create_invoice(&mut self, amount_msats: u64, memo: &str) -> NetResult<PaymentInvoice> {
            if amount_msats == 0 {
                return Err(NetError::Marketplace(
                    "invoice amount_msats must be > 0".into(),
                ));
            }
            let result = self.send_request(
                "make_invoice",
                &json!({
                    "amount": amount_msats,
                    "description": memo,
                }),
            )?;
            let invoice = result
                .get("invoice")
                .or_else(|| result.get("bolt11"))
                .and_then(Value::as_str)
                .filter(|value| !value.is_empty())
                .ok_or_else(|| {
                    NetError::Marketplace("NWC make_invoice response missing invoice".into())
                })?
                .to_owned();
            let payment_hash = result
                .get("payment_hash")
                .and_then(Value::as_str)
                .filter(|value| !value.is_empty())
                .ok_or_else(|| {
                    NetError::Marketplace("NWC make_invoice response missing payment_hash".into())
                })?
                .to_owned();
            self.invoice_hashes
                .insert(invoice.clone(), payment_hash.clone());
            Ok(PaymentInvoice {
                invoice,
                payment_hash,
                amount_msats,
            })
        }

        fn pay_invoice(&mut self, invoice: &str) -> NetResult<PaymentReceipt> {
            if invoice.trim().is_empty() {
                return Err(NetError::Marketplace(
                    "cannot pay an empty BOLT11 invoice".into(),
                ));
            }
            let result = self.send_request("pay_invoice", &json!({ "invoice": invoice }))?;
            let preimage = result
                .get("preimage")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let payment_hash = result
                .get("payment_hash")
                .and_then(Value::as_str)
                .map(str::to_owned)
                .or_else(|| self.invoice_hashes.get(invoice).cloned())
                .unwrap_or_else(|| deterministic_hex(47, invoice));
            let fee_msats = result
                .get("fees_paid")
                .and_then(Value::as_u64)
                .or_else(|| result.get("fee_msat").and_then(Value::as_u64))
                .unwrap_or(0);
            Ok(PaymentReceipt {
                payment_hash,
                preimage,
                paid: true,
                fee_msats,
                amount_msats: result.get("amount").and_then(Value::as_u64).unwrap_or(0),
            })
        }

        fn split_payout(&mut self, payouts: &[PayoutInstruction]) -> NetResult<Vec<PayoutResult>> {
            let mut results = Vec::with_capacity(payouts.len());
            for payout in payouts {
                if payout.amount_msats == 0 {
                    results.push(PayoutResult {
                        worker_id: payout.worker_id.clone(),
                        paid_msats: 0,
                        success: true,
                        payment_hash: None,
                        reference: Some("zero-sat-skip".to_owned()),
                        skipped_zero: true,
                    });
                    continue;
                }
                if payout.destination.trim().is_empty() {
                    return Err(NetError::Marketplace(format!(
                        "payout destination for worker `{}` must not be empty",
                        payout.worker_id
                    )));
                }
                let receipt = self.pay_invoice(&payout.destination)?;
                results.push(PayoutResult {
                    worker_id: payout.worker_id.clone(),
                    paid_msats: payout.amount_msats,
                    success: receipt.paid,
                    payment_hash: Some(receipt.payment_hash.clone()),
                    reference: Some(format!("nwc:{}", receipt.payment_hash)),
                    skipped_zero: false,
                });
            }
            Ok(results)
        }

        fn verify_payment(&mut self, payment_hash: &str) -> NetResult<bool> {
            if payment_hash.trim().is_empty() {
                return Err(NetError::Marketplace(
                    "payment_hash must not be empty".into(),
                ));
            }
            let result =
                self.send_request("lookup_invoice", &json!({ "payment_hash": payment_hash }))?;
            Ok(result
                .get("settled")
                .and_then(Value::as_bool)
                .unwrap_or(false)
                || result.get("paid").and_then(Value::as_bool).unwrap_or(false)
                || result.get("state").and_then(Value::as_str) == Some("settled"))
        }
    }

    #[cfg(test)]
    mod tests {
        use std::sync::{Arc, Mutex};

        use super::*;
        use crate::nostr::keys::from_hex_32;

        struct MockHttp {
            requests: Arc<Mutex<Vec<HttpRequest>>>,
            next_responses: Arc<Mutex<Vec<HttpResponse>>>,
        }

        impl PaymentHttpTransport for MockHttp {
            fn send(&self, request: &HttpRequest) -> NetResult<HttpResponse> {
                self.requests.lock().unwrap().push(request.clone());
                let mut responses = self.next_responses.lock().unwrap();
                if responses.is_empty() {
                    return Ok(HttpResponse {
                        status: 200,
                        body: "{}".to_owned(),
                    });
                }
                Ok(responses.remove(0))
            }
        }

        #[test]
        fn lnbits_adapter_contract_roundtrip_and_redaction() {
            let requests = Arc::new(Mutex::new(Vec::new()));
            let responses = Arc::new(Mutex::new(vec![
                HttpResponse {
                    status: 201,
                    body: json!({
                        "payment_hash": "hash-1",
                        "payment_request": "lnbc1invoice",
                        "amount": 2_500,
                    })
                    .to_string(),
                },
                HttpResponse {
                    status: 200,
                    body: json!({
                        "payment_hash": "hash-pay-1",
                        "preimage": "preimage-1",
                        "fee": 7,
                    })
                    .to_string(),
                },
                HttpResponse {
                    status: 200,
                    body: json!({"paid": true}).to_string(),
                },
                HttpResponse {
                    status: 200,
                    body: json!({
                        "payment_hash": "hash-pay-2",
                        "preimage": "preimage-2",
                    })
                    .to_string(),
                },
            ]));
            let transport = MockHttp {
                requests: Arc::clone(&requests),
                next_responses: Arc::clone(&responses),
            };
            let secret = "lnbits-super-secret-key-123";
            let mut adapter =
                LnbitsAdapter::new("https://lnbits.example/", secret, Box::new(transport)).unwrap();
            assert_eq!(adapter.adapter_name(), "lnbits");
            let debug = format!("{adapter:?}");
            assert!(!debug.contains(secret), "Debug leaked credential: {debug}");
            assert!(debug.contains("[REDACTED]"));

            let invoice = adapter.create_invoice(2_500, "swarm chunk").unwrap();
            assert_eq!(invoice.invoice, "lnbc1invoice");
            assert_eq!(invoice.payment_hash, "hash-1");
            assert_eq!(invoice.amount_msats, 2_500);
            let receipt = adapter.pay_invoice("lnbc1invoice").unwrap();
            assert_eq!(receipt.payment_hash, "hash-pay-1");
            assert_eq!(receipt.preimage.as_deref(), Some("preimage-1"));
            assert_eq!(receipt.fee_msats, 7);
            assert!(adapter.verify_payment("hash-1").unwrap());

            let legs = vec![
                PayoutInstruction::new("worker-a", "lnbc1worker-a", 1_500),
                PayoutInstruction::new("worker-free", "", 0),
            ];
            let results = adapter.split_payout(&legs).unwrap();
            assert_eq!(results.len(), 2);
            assert_eq!(results[0].paid_msats, 1_500);
            assert!(results[0].success);
            assert!(results[1].skipped_zero);
            assert_eq!(results[1].paid_msats, 0);

            let recorded = requests.lock().unwrap();
            assert_eq!(recorded.len(), 4);
            let create_body: Value =
                serde_json::from_str(recorded[0].body.as_deref().unwrap()).unwrap();
            assert_eq!(create_body["out"], json!(false));
            assert_eq!(create_body["amount"], json!(2_500));
            assert_eq!(create_body["unit"], json!("msat"));
            assert_eq!(recorded[0].method, "POST");
            assert_eq!(recorded[0].url, "https://lnbits.example/api/v1/payments");
            let pay_body: Value =
                serde_json::from_str(recorded[1].body.as_deref().unwrap()).unwrap();
            assert_eq!(pay_body["out"], json!(true));
            assert_eq!(pay_body["bolt11"], json!("lnbc1invoice"));
            assert_eq!(recorded[2].method, "GET");
            assert_eq!(
                recorded[2].url,
                "https://lnbits.example/api/v1/payments/hash-1"
            );
            assert!(!format!("{:?}", recorded[3]).contains(secret));
        }

        #[test]
        fn lnbits_errors_never_expose_api_key_or_body() {
            let requests = Arc::new(Mutex::new(Vec::new()));
            let responses = Arc::new(Mutex::new(vec![HttpResponse {
                status: 401,
                body: "api key super-secret-xyz rejected".to_owned(),
            }]));
            let transport = MockHttp {
                requests,
                next_responses: responses,
            };
            let mut adapter = LnbitsAdapter::new(
                "https://lnbits.example",
                "super-secret-xyz",
                Box::new(transport),
            )
            .unwrap();
            let err = adapter.create_invoice(100, "memo").unwrap_err().to_string();
            assert!(err.contains("HTTP status 401"), "{err}");
            assert!(!err.contains("super-secret-xyz"), "{err}");
            assert!(!format!("{adapter:?}").contains("super-secret-xyz"));
        }

        #[derive(Clone)]
        struct MockNwcWallet {
            wallet_keys: NostrKeypair,
            calls: Arc<Mutex<Vec<(u16, String, Value)>>>,
        }

        impl NwcRelayTransport for MockNwcWallet {
            fn send_nwc_event(
                &self,
                _relay_url: &str,
                request: &NostrEvent,
            ) -> NetResult<NostrEvent> {
                assert_eq!(request.kind, 23194);
                assert!(request.verify_id()?);
                let client_x25519_hex = request
                    .first_tag_value("x25519")
                    .ok_or_else(|| NetError::Marketplace("missing x25519 tag".into()))?;
                let client_x25519 = from_hex_32(client_x25519_hex)?;
                let cipher = Nip44Cipher::between(&self.wallet_keys, &client_x25519);
                let plaintext = cipher.decrypt(&request.content)?;
                let payload: Value = serde_json::from_str(&plaintext).unwrap();
                let method = payload["method"].as_str().unwrap().to_owned();
                let params = payload["params"].clone();
                self.calls
                    .lock()
                    .unwrap()
                    .push((request.kind, method.clone(), params.clone()));
                let result = match method.as_str() {
                    "make_invoice" => json!({
                        "invoice": "lnbc47invoice",
                        "payment_hash": "nwc-hash-1",
                        "amount": params["amount"],
                    }),
                    "pay_invoice" => json!({
                        "preimage": "nwc-preimage-1",
                        "fees_paid": 3,
                        "payment_hash": "nwc-pay-hash-1",
                    }),
                    "lookup_invoice" => json!({"settled": true}),
                    other => json!({"error": format!("unknown method {other}")}),
                };
                let response_payload = if method == "unknown" {
                    json!({"result_type": method, "error": "unknown method"})
                } else {
                    json!({"result_type": method, "error": null, "result": result})
                };
                let encrypted = cipher.encrypt(&response_payload.to_string())?;
                NostrEvent::new_signed(
                    &self.wallet_keys,
                    23195,
                    vec![vec!["p".to_owned(), request.pubkey.clone()]],
                    encrypted,
                )
            }
        }

        #[test]
        fn nwc_adapter_nip47_contract_and_redaction() {
            let wallet_keys = NostrKeypair::generate_seeded(77);
            let client_keys = NostrKeypair::generate_seeded(88);
            let wallet_x25519_hex = crate::nostr::keys::to_hex(&x25519_pubkey(&wallet_keys));
            let calls = Arc::new(Mutex::new(Vec::new()));
            let mut adapter = NwcAdapter::new(
                "wss://relay.example",
                &wallet_x25519_hex,
                client_keys,
                Box::new(MockNwcWallet {
                    wallet_keys,
                    calls: Arc::clone(&calls),
                }),
            )
            .unwrap();
            assert_eq!(adapter.adapter_name(), "nwc");
            let debug = format!("{adapter:?}");
            assert!(debug.contains("[REDACTED]"));
            assert!(!debug.contains(&wallet_x25519_hex));

            let invoice = adapter.create_invoice(1_000, "nwc memo").unwrap();
            assert_eq!(invoice.invoice, "lnbc47invoice");
            assert_eq!(invoice.payment_hash, "nwc-hash-1");
            let receipt = adapter.pay_invoice("lnbc47invoice").unwrap();
            assert_eq!(receipt.preimage.as_deref(), Some("nwc-preimage-1"));
            assert_eq!(receipt.fee_msats, 3);
            assert!(adapter.verify_payment("nwc-hash-1").unwrap());
            let results = adapter
                .split_payout(&[
                    PayoutInstruction::new("w-paid", "lnbc47worker", 700),
                    PayoutInstruction::new("w-free", "", 0),
                ])
                .unwrap();
            assert_eq!(results[0].paid_msats, 700);
            assert!(results[0].success);
            assert!(results[1].skipped_zero);
            let recorded = calls.lock().unwrap();
            assert_eq!(recorded.len(), 4);
            assert_eq!(recorded[0].1, "make_invoice");
            assert_eq!(recorded[0].2["amount"], json!(1_000));
            assert_eq!(recorded[1].1, "pay_invoice");
            assert_eq!(recorded[2].1, "lookup_invoice");
            assert_eq!(recorded[2].2["payment_hash"], json!("nwc-hash-1"));
            assert_eq!(recorded[3].1, "pay_invoice");
            assert_eq!(recorded[3].2["invoice"], json!("lnbc47worker"));
        }
    }
}

#[cfg(feature = "nostr-payments")]
pub use live_adapters::{
    HttpRequest, HttpResponse, LnbitsAdapter, NwcAdapter, NwcRelayTransport, PaymentHttpTransport,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mock_adapter_is_deterministic_and_skips_zero_sat_payouts() {
        let mut first = MockPaymentAdapter::new(42);
        let mut second = MockPaymentAdapter::new(42);
        let invoice_a = first.create_invoice(1_500, "memo").unwrap();
        let invoice_b = second.create_invoice(1_500, "memo").unwrap();
        assert_eq!(invoice_a, invoice_b);
        assert!(invoice_a.invoice.starts_with("lnbcrt1500n1mock"));

        let receipt = first.pay_invoice(&invoice_a.invoice).unwrap();
        assert!(receipt.paid);
        assert!(first.verify_payment(&receipt.payment_hash).unwrap());
        assert!(!first.verify_payment("missing").unwrap());

        let legs = vec![
            PayoutInstruction::new("w1", "lnbc1w1", 600),
            PayoutInstruction::new("free", "", 0),
        ];
        let results = first.split_payout(&legs).unwrap();
        assert_eq!(results[0].paid_msats, 600);
        assert!(results[0].success);
        assert!(!results[0].skipped_zero);
        assert!(results[1].skipped_zero);
        assert_eq!(first.payout_batches().len(), 1);
    }

    #[test]
    fn redacted_credential_never_prints_secret() {
        let credential = RedactedCredential::new("top-secret-value");
        assert_eq!(format!("{credential:?}"), "[REDACTED]");
        assert_eq!(credential.to_string(), "[REDACTED]");
    }
}
