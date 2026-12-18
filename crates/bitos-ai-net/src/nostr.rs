//! Nostr control plane: NIP-01 relays, NIP-90 DVM jobs, NIP-44 E2EE, node discovery, Blossom, and Lightning/Cashu payments.

#[derive(Debug, Clone)]
pub struct NostrConfig {
    pub relays: Vec<String>,
    pub dvm_kind_request: u16,
    pub dvm_kind_result: u16,
    pub dvm_kind_feedback: u16,
    pub require_nip44_encryption: bool,
}
