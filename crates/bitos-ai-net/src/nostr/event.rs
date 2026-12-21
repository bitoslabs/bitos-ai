//! NIP-01 Nostr events, canonical SHA-256 event IDs, and subscription filters (T-09.1).

use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{NetError, NetResult};
use crate::nostr::keys::{NostrKeypair, to_hex, verify_event_signature};

/// Standard NIP-01 Nostr event.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NostrEvent {
    pub id: String,
    pub pubkey: String,
    pub created_at: u64,
    pub kind: u16,
    pub tags: Vec<Vec<String>>,
    pub content: String,
    pub sig: String,
}

impl NostrEvent {
    /// Compute the canonical NIP-01 SHA-256 event ID for `[0, pubkey, created_at, kind, tags, content]`.
    pub fn compute_id(
        pubkey: &str,
        created_at: u64,
        kind: u16,
        tags: &[Vec<String>],
        content: &str,
    ) -> NetResult<String> {
        let canonical = serde_json::json!([0, pubkey, created_at, kind, tags, content]);
        let serialized = serde_json::to_string(&canonical)
            .map_err(|err| NetError::Nostr(format!("event canonical JSON failed: {err}")))?;
        let digest: [u8; 32] = Sha256::digest(serialized.as_bytes()).into();
        Ok(to_hex(&digest))
    }

    /// Construct and sign a new NIP-01 event using `keypair`.
    pub fn new_signed(
        keypair: &NostrKeypair,
        kind: u16,
        tags: Vec<Vec<String>>,
        content: impl Into<String>,
    ) -> NetResult<Self> {
        let created_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let pubkey = keypair.pubkey_hex();
        let content = content.into();
        let id = Self::compute_id(&pubkey, created_at, kind, &tags, &content)?;
        let sig = keypair.sign_event_id(&id);
        Ok(Self {
            id,
            pubkey,
            created_at,
            kind,
            tags,
            content,
            sig,
        })
    }

    /// Verify that `self.id` matches the canonical NIP-01 SHA-256 hash of the event fields.
    pub fn verify_id(&self) -> NetResult<bool> {
        let expected = Self::compute_id(
            &self.pubkey,
            self.created_at,
            self.kind,
            &self.tags,
            &self.content,
        )?;
        Ok(expected == self.id)
    }

    /// Verify the BIP340 Schnorr signature `sig` over `id` using `pubkey`.
    pub fn verify_signature(&self) -> NetResult<bool> {
        Ok(verify_event_signature(&self.pubkey, &self.id, &self.sig))
    }

    /// Verify both canonical event ID and BIP340 Schnorr signature.
    pub fn verify(&self) -> NetResult<bool> {
        Ok(self.verify_id()? && self.verify_signature()?)
    }

    /// Find the first tag value matching `tag_name` (e.g. `"e"`, `"p"`, `"i"`, `"status"`).
    #[must_use]
    pub fn first_tag_value(&self, tag_name: &str) -> Option<&str> {
        self.tags
            .iter()
            .find(|t| t.first().map(String::as_str) == Some(tag_name))
            .and_then(|t| t.get(1))
            .map(String::as_str)
    }
}

/// NIP-01 subscription filter for querying events from relays.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NostrFilter {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kinds: Option<Vec<u16>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub authors: Option<Vec<String>>,
    #[serde(rename = "#e", skip_serializing_if = "Option::is_none")]
    pub e_tags: Option<Vec<String>>,
    #[serde(rename = "#p", skip_serializing_if = "Option::is_none")]
    pub p_tags: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub since: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub limit: Option<usize>,
}

impl NostrFilter {
    /// Returns `true` if `event` satisfies all configured filter predicates.
    #[must_use]
    pub fn matches(&self, event: &NostrEvent) -> bool {
        if let Some(kinds) = &self.kinds
            && !kinds.contains(&event.kind)
        {
            return false;
        }
        if let Some(authors) = &self.authors
            && !authors.contains(&event.pubkey)
        {
            return false;
        }
        if let Some(since) = self.since
            && event.created_at < since
        {
            return false;
        }
        if let Some(e_tags) = &self.e_tags {
            let has_match = event.tags.iter().any(|t| {
                t.first().map(String::as_str) == Some("e")
                    && t.get(1).is_some_and(|v| e_tags.contains(v))
            });
            if !has_match {
                return false;
            }
        }
        if let Some(p_tags) = &self.p_tags {
            let has_match = event.tags.iter().any(|t| {
                t.first().map(String::as_str) == Some("p")
                    && t.get(1).is_some_and(|v| p_tags.contains(v))
            });
            if !has_match {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bip340_event_signature_verifies_and_rejects_tampering_or_wrong_key() {
        let keys = NostrKeypair::generate_seeded(4242);
        let other = NostrKeypair::generate_seeded(4243);
        let event = NostrEvent::new_signed(
            &keys,
            1,
            vec![vec!["p".to_owned(), other.pubkey_hex()]],
            "hello nostr",
        )
        .unwrap();
        assert!(event.verify_id().unwrap());
        assert!(event.verify_signature().unwrap());
        assert!(event.verify().unwrap());

        let mut tampered_sig = event.clone();
        tampered_sig.sig.replace_range(0..2, "00");
        assert!(!tampered_sig.verify_signature().unwrap());
        assert!(!tampered_sig.verify().unwrap());

        let mut wrong_pubkey = event.clone();
        wrong_pubkey.pubkey = other.pubkey_hex();
        assert!(!wrong_pubkey.verify_id().unwrap());
        assert!(!wrong_pubkey.verify().unwrap());

        let mut forged = event.clone();
        forged.id = "00".repeat(32);
        assert!(!forged.verify().unwrap());
    }
}
