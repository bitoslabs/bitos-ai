//! Decentralized Model Hub & Dataset Hub Protocol over Nostr + Blossom (T-11.1).
//!
//! Enforces `ADR-004` (out-of-band Blossom blobs referenced by SHA-256) and
//! `ADR-006` (explicit license & provenance metadata separate from code license).
//! Enables publishing, searching, pulling, and verifying community models,
//! LoRA adapters, tokenizers, and datasets by ID or SHA-256 hash.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::error::{NetError, NetResult};
use crate::nostr::blossom::{BlossomClient, BlossomTransport};
use crate::nostr::event::{NostrEvent, NostrFilter};
use crate::nostr::keys::NostrKeypair;
use crate::nostr::relay_pool::{RelayPool, RelayTransport};

/// Parameterized replaceable Nostr event kind for Model & Dataset Hub manifests.
pub const KIND_HUB_MANIFEST: u16 = 31_995;

/// Category of an artifact published to the BitOS Hub.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HubArtifactKind {
    Model,
    LoraAdapter,
    Dataset,
    Tokenizer,
}

impl HubArtifactKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Model => "model",
            Self::LoraAdapter => "lora_adapter",
            Self::Dataset => "dataset",
            Self::Tokenizer => "tokenizer",
        }
    }
}

/// Content-addressed file entry inside a [`HubArtifactManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactFile {
    pub filename: String,
    pub sha256: String,
    pub size_bytes: u64,
    pub mime_type: String,
    pub mirrors: Vec<String>,
}

/// Canonical manifest for a community model, LoRA adapter, tokenizer, or dataset.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HubArtifactManifest {
    pub id: String,
    pub kind: HubArtifactKind,
    pub version: String,
    pub license: String,
    pub provenance: String,
    pub languages: Vec<String>,
    pub tags: Vec<String>,
    pub files: Vec<ArtifactFile>,
    pub publisher_pubkey: String,
    pub updated_at: u64,
}

/// Search criteria for querying the decentralized Model & Dataset Hub.
#[derive(Debug, Clone, Default)]
pub struct HubQuery {
    pub kind: Option<HubArtifactKind>,
    pub id_contains: Option<String>,
    pub language: Option<String>,
    pub license: Option<String>,
    pub sha256: Option<String>,
    pub tag: Option<String>,
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

impl HubArtifactManifest {
    /// Validate required manifest fields, license/provenance (`ADR-006`), and SHA-256 hashes.
    pub fn validate(&self) -> NetResult<()> {
        if self.id.trim().is_empty() {
            return Err(NetError::Nostr(
                "hub manifest `id` must not be empty".into(),
            ));
        }
        if self.version.trim().is_empty() {
            return Err(NetError::Nostr(
                "hub manifest `version` must not be empty".into(),
            ));
        }
        if self.license.trim().is_empty() {
            return Err(NetError::Nostr(
                "hub manifest `license` is required (ADR-006)".into(),
            ));
        }
        if self.provenance.trim().is_empty() {
            return Err(NetError::Nostr(
                "hub manifest `provenance` is required (ADR-006)".into(),
            ));
        }
        if self.files.is_empty() {
            return Err(NetError::Nostr(
                "hub manifest must reference at least one content-addressed file".into(),
            ));
        }
        for file in &self.files {
            if file.filename.trim().is_empty() || !is_valid_sha256_hex(&file.sha256) {
                return Err(NetError::Nostr(format!(
                    "hub manifest file `{}` has invalid filename or SHA-256 hash",
                    file.filename
                )));
            }
        }
        Ok(())
    }

    /// Canonical `d`-tag key for replaceable Nostr index events.
    #[must_use]
    pub fn d_tag(&self) -> String {
        format!("{}:{}@{}", self.kind.as_str(), self.id, self.version)
    }

    /// Sign and serialize this manifest into a `kind: 31995` Nostr index event.
    pub fn to_signed_event(&self, keys: &NostrKeypair) -> NetResult<NostrEvent> {
        self.validate()?;
        let content = serde_json::to_string(self)
            .map_err(|err| NetError::Nostr(format!("failed to serialize hub manifest: {err}")))?;

        let mut tags = vec![
            vec!["d".to_owned(), self.d_tag()],
            vec!["hub_id".to_owned(), self.id.clone()],
            vec!["hub_kind".to_owned(), self.kind.as_str().to_owned()],
            vec!["version".to_owned(), self.version.clone()],
            vec!["license".to_owned(), self.license.clone()],
        ];
        for lang in &self.languages {
            tags.push(vec!["l".to_owned(), lang.clone()]);
        }
        for t in &self.tags {
            tags.push(vec!["t".to_owned(), t.clone()]);
        }
        for file in &self.files {
            tags.push(vec!["x".to_owned(), file.sha256.clone()]);
        }

        NostrEvent::new_signed(keys, KIND_HUB_MANIFEST, tags, content)
    }

    /// Parse and validate a [`HubArtifactManifest`] from a `kind: 31995` Nostr event.
    pub fn from_event(event: &NostrEvent) -> NetResult<Self> {
        if !event.verify()? {
            return Err(NetError::Nostr(
                "hub manifest event has invalid ID or signature".into(),
            ));
        }
        if event.kind != KIND_HUB_MANIFEST {
            return Err(NetError::Nostr(format!(
                "expected Hub manifest kind {KIND_HUB_MANIFEST}, got {}",
                event.kind
            )));
        }
        let mut manifest: Self = serde_json::from_str(&event.content)
            .map_err(|err| NetError::Nostr(format!("invalid Hub manifest JSON: {err}")))?;
        manifest.publisher_pubkey.clone_from(&event.pubkey);
        manifest.updated_at = event.created_at;
        manifest.validate()?;
        Ok(manifest)
    }

    /// Return whether this manifest matches `query`.
    #[must_use]
    pub fn matches(&self, query: &HubQuery) -> bool {
        if let Some(kind) = query.kind
            && self.kind != kind
        {
            return false;
        }
        if let Some(ref substr) = query.id_contains
            && !self
                .id
                .to_ascii_lowercase()
                .contains(&substr.to_ascii_lowercase())
        {
            return false;
        }
        if let Some(ref lang) = query.language
            && !self.languages.iter().any(|l| l.eq_ignore_ascii_case(lang))
        {
            return false;
        }
        if let Some(ref lic) = query.license
            && !self.license.eq_ignore_ascii_case(lic)
        {
            return false;
        }
        if let Some(ref hash) = query.sha256
            && !self.files.iter().any(|f| f.sha256 == *hash)
        {
            return false;
        }
        if let Some(ref tag) = query.tag
            && !self.tags.iter().any(|t| t.eq_ignore_ascii_case(tag))
        {
            return false;
        }
        true
    }
}

/// Result of pulling and SHA-256-verifying an artifact from the Hub.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PulledArtifact {
    pub manifest: HubArtifactManifest,
    pub files: Vec<(String, Vec<u8>)>,
}

/// Decentralized Model & Dataset Hub client combining Nostr index relays and Blossom storage.
pub struct HubClient<R: RelayTransport, B: BlossomTransport> {
    pool: RelayPool<R>,
    blossom: BlossomClient<B>,
}

impl<R: RelayTransport, B: BlossomTransport> HubClient<R, B> {
    /// Create a new [`HubClient`] backed by a Nostr [`RelayPool`] and [`BlossomClient`].
    #[must_use]
    pub const fn new(pool: RelayPool<R>, blossom: BlossomClient<B>) -> Self {
        Self { pool, blossom }
    }

    /// Upload all artifact files to Blossom, populate content-addressed SHA-256 descriptors,
    /// and publish the signed `kind: 31995` manifest to Nostr relays.
    pub fn publish(
        &self,
        keys: &NostrKeypair,
        mut manifest: HubArtifactManifest,
        payloads: &[(&str, &str, &[u8])],
    ) -> NetResult<HubArtifactManifest> {
        if payloads.is_empty() {
            return Err(NetError::Nostr(
                "publish requires at least one file payload".into(),
            ));
        }

        let mut uploaded_files = Vec::with_capacity(payloads.len());
        for &(filename, mime_type, bytes) in payloads {
            let desc = self.blossom.upload(bytes, mime_type)?;
            uploaded_files.push(ArtifactFile {
                filename: filename.to_owned(),
                sha256: desc.sha256,
                size_bytes: desc.size,
                mime_type: desc.mime_type,
                mirrors: desc.urls,
            });
        }

        manifest.files = uploaded_files;
        manifest.publisher_pubkey = keys.pubkey_hex();
        let event = manifest.to_signed_event(keys)?;
        manifest.updated_at = event.created_at;
        self.pool.publish(event)?;
        Ok(manifest)
    }

    /// Search community models and datasets indexed on Nostr relays.
    pub fn search(&self, query: &HubQuery) -> NetResult<Vec<HubArtifactManifest>> {
        let filter = NostrFilter {
            kinds: Some(vec![KIND_HUB_MANIFEST]),
            ..NostrFilter::default()
        };
        let events = self.pool.poll_unique(&filter)?;

        let mut latest: HashMap<(String, String), HubArtifactManifest> = HashMap::new();
        for ev in &events {
            if let Ok(m) = HubArtifactManifest::from_event(ev) {
                let key = (m.publisher_pubkey.clone(), m.d_tag());
                let replace = latest
                    .get(&key)
                    .is_none_or(|prev| m.updated_at >= prev.updated_at);
                if replace {
                    latest.insert(key, m);
                }
            }
        }

        let mut results: Vec<HubArtifactManifest> =
            latest.into_values().filter(|m| m.matches(query)).collect();
        results.sort_by(|a, b| a.id.cmp(&b.id).then_with(|| a.version.cmp(&b.version)));
        Ok(results)
    }

    /// Download and SHA-256 verify every file referenced by an already-discovered `manifest`.
    pub fn download_manifest(
        &self,
        manifest: &HubArtifactManifest,
    ) -> NetResult<Vec<(String, Vec<u8>)>> {
        let mut downloaded = Vec::with_capacity(manifest.files.len());
        for file in &manifest.files {
            let bytes = self.blossom.download_verified(&file.sha256)?;
            downloaded.push((file.filename.clone(), bytes));
        }
        Ok(downloaded)
    }

    /// Pull an artifact by ID (`"bitos/nano-v1"`), `"id@version"`, or any file's SHA-256 hash,
    /// downloading and verifying every file against its manifest SHA-256 digest.
    pub fn pull_verified(&self, id_or_hash: &str) -> NetResult<PulledArtifact> {
        let all = self.search(&HubQuery::default())?;
        let manifest = all
            .into_iter()
            .find(|m| {
                m.id == id_or_hash
                    || format!("{}@{}", m.id, m.version) == id_or_hash
                    || m.files.iter().any(|f| f.sha256 == id_or_hash)
            })
            .ok_or_else(|| {
                NetError::Nostr(format!("hub artifact `{id_or_hash}` not found on relays"))
            })?;

        let downloaded = self.download_manifest(&manifest)?;

        Ok(PulledArtifact {
            manifest,
            files: downloaded,
        })
    }
}
