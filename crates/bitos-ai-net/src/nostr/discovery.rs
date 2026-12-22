//! Nostr Node Discovery & Capability Registry via replaceable events (T-09.4).
//!
//! AI provider nodes publish parameterized replaceable events (`kind: 31990`,
//! `d = "bitos-ai-node"`) advertising available models, quantization formats,
//! VRAM/RAM capacity, pricing, optional QUIC P2P tickets, and X25519 E2EE pubkeys.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::error::{NetError, NetResult};
use crate::marketplace::types::{PricingUnit, ServiceMode, ServicePricing, default_service_types};
use crate::nostr::event::{NostrEvent, NostrFilter};
use crate::nostr::keys::NostrKeypair;
use crate::nostr::relay_pool::{RelayPool, RelayTransport};

/// NIP-89 / BitOS parameterized replaceable event kind for AI node capabilities.
pub const KIND_NODE_CAPABILITY: u16 = 31_990;
/// Canonical `d`-tag identifier for BitOS AI provider announcements.
pub const NODE_CAPABILITY_D_TAG: &str = "bitos-ai-node";

/// Live availability state of a BitOS AI compute node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeStatus {
    Online,
    IdleOnly,
    Busy,
    Offline,
}

impl NodeStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Online => "online",
            Self::IdleOnly => "idle_only",
            Self::Busy => "busy",
            Self::Offline => "offline",
        }
    }
}

/// Advertised capabilities of an AI provider node on the Nostr network.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeCapability {
    pub node_pubkey: String,
    pub models: Vec<String>,
    pub quantizations: Vec<String>,
    pub vram_mb: u64,
    pub ram_mb: u64,
    pub price_msats_per_1k_tokens: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub p2p_ticket: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub x25519_pubkey_hex: Option<String>,
    pub status: NodeStatus,
    pub updated_at: u64,
    /// General service types advertised by this node (e.g. `llm-inference`, `iot-sensor`).
    #[serde(default = "default_service_types")]
    pub service_types: Vec<String>,
    /// Commercial mode (`paid`, `free`, or `pool`).
    #[serde(default)]
    pub mode: ServiceMode,
    /// Generalized `(amount_msats, unit)` price.
    #[serde(default)]
    pub pricing: ServicePricing,
    /// Coarse hardware class (e.g. `esp32`, `rpi5-8gb`, `apple-m1`, `gpu-cuda`).
    #[serde(default)]
    pub hardware_class: String,
}

/// Filter criteria for discovering matching AI providers from relays.
#[derive(Debug, Clone, Default)]
pub struct CapabilityQuery {
    pub model: Option<String>,
    pub quantization: Option<String>,
    pub max_price_msats: Option<u64>,
    pub min_vram_mb: Option<u64>,
    pub only_available: bool,
    /// Required service type (e.g. `llm-inference`, `iot-sensor`).
    pub service: Option<String>,
    /// Required commercial mode.
    pub mode: Option<ServiceMode>,
    /// Required hardware class (e.g. `esp32`, `rpi5-8gb`, `gpu-cuda`).
    pub hardware_class: Option<String>,
}

impl NodeCapability {
    /// Fill generalized fields for legacy LLM-only announcements.
    pub fn normalize_legacy(&mut self) {
        if self.service_types.is_empty() {
            self.service_types = default_service_types();
        }
        if self.hardware_class.trim().is_empty() {
            self.hardware_class = if self.vram_mb > 0 {
                "gpu-cuda".to_owned()
            } else if (16_384..32_768).contains(&self.ram_mb) {
                "rpi5-8gb".to_owned()
            } else {
                "cpu-x86".to_owned()
            };
        }
        if self.pricing == ServicePricing::default() {
            if self.price_msats_per_1k_tokens > 0 {
                self.pricing = ServicePricing::per_1k_tokens(self.price_msats_per_1k_tokens);
            } else {
                self.pricing = ServicePricing::free();
                self.mode = ServiceMode::Free;
            }
        }
        if self.mode == ServiceMode::Free {
            self.pricing = ServicePricing::free();
        }
    }

    /// Effective pricing, normalizing legacy price-only announcements on the fly.
    #[must_use]
    pub fn effective_pricing(&self) -> ServicePricing {
        if self.pricing == ServicePricing::default() && self.price_msats_per_1k_tokens > 0 {
            ServicePricing::per_1k_tokens(self.price_msats_per_1k_tokens)
        } else {
            self.pricing
        }
    }

    /// Build and sign a replaceable `kind: 31990` Nostr announcement event.
    pub fn to_signed_event(&self, keys: &NostrKeypair) -> NetResult<NostrEvent> {
        let content = serde_json::to_string(self)
            .map_err(|err| NetError::Nostr(format!("failed to serialize capability: {err}")))?;

        let mut tags = vec![
            vec!["d".to_owned(), NODE_CAPABILITY_D_TAG.to_owned()],
            vec!["status".to_owned(), self.status.as_str().to_owned()],
        ];
        for m in &self.models {
            tags.push(vec!["model".to_owned(), m.clone()]);
        }
        for q in &self.quantizations {
            tags.push(vec!["quant".to_owned(), q.clone()]);
        }
        for service in &self.service_types {
            tags.push(vec!["service".to_owned(), service.clone()]);
        }
        tags.push(vec!["mode".to_owned(), self.mode.as_str().to_owned()]);
        let pricing = self.effective_pricing();
        tags.push(vec![
            "pricing".to_owned(),
            format!("{}:{}", pricing.amount_msats, pricing.unit.as_str()),
        ]);
        if !self.hardware_class.trim().is_empty() {
            tags.push(vec!["hardware".to_owned(), self.hardware_class.clone()]);
        }

        NostrEvent::new_signed(keys, KIND_NODE_CAPABILITY, tags, content)
    }

    /// Parse a [`NodeCapability`] from a `kind: 31990` Nostr event.
    pub fn from_event(event: &NostrEvent) -> NetResult<Self> {
        if !event.verify()? {
            return Err(NetError::Nostr(
                "node capability event has invalid ID or signature".into(),
            ));
        }
        if event.kind != KIND_NODE_CAPABILITY {
            return Err(NetError::Nostr(format!(
                "expected capability event kind {KIND_NODE_CAPABILITY}, got {}",
                event.kind
            )));
        }
        let mut cap: Self = serde_json::from_str(&event.content)
            .map_err(|err| NetError::Nostr(format!("invalid capability JSON: {err}")))?;
        // Bind the capability record authoritatively to the signed event pubkey/timestamp.
        cap.node_pubkey.clone_from(&event.pubkey);
        cap.updated_at = event.created_at;
        cap.normalize_legacy();
        Ok(cap)
    }

    /// Check whether this node satisfies `query`.
    #[must_use]
    pub fn matches(&self, query: &CapabilityQuery) -> bool {
        if query.only_available && !matches!(self.status, NodeStatus::Online | NodeStatus::IdleOnly)
        {
            return false;
        }
        if let Some(ref model) = query.model
            && !self.models.iter().any(|m| m == model)
        {
            return false;
        }
        if let Some(ref quant) = query.quantization
            && !self.quantizations.iter().any(|q| q == quant)
        {
            return false;
        }
        if let Some(ref service) = query.service
            && !self.service_types.iter().any(|s| s == service)
        {
            return false;
        }
        if let Some(mode) = query.mode
            && self.mode != mode
        {
            return false;
        }
        if let Some(ref hardware) = query.hardware_class
            && !self.hardware_class.eq_ignore_ascii_case(hardware)
        {
            return false;
        }
        let pricing = self.effective_pricing();
        if let Some(max_price) = query.max_price_msats
            && pricing.unit != PricingUnit::Free
            && pricing.amount_msats > max_price
        {
            return false;
        }
        if let Some(min_vram) = query.min_vram_mb
            && self.vram_mb < min_vram
        {
            return false;
        }
        true
    }
}

/// Decentralized capability registry backed by a Nostr [`RelayPool`].
pub struct CapabilityRegistry<T: RelayTransport> {
    pool: RelayPool<T>,
}

impl<T: RelayTransport> CapabilityRegistry<T> {
    /// Create a new [`CapabilityRegistry`] over `pool`.
    #[must_use]
    pub const fn new(pool: RelayPool<T>) -> Self {
        Self { pool }
    }

    /// Publish (or update) this node's replaceable capability announcement on all relays.
    pub fn publish(&self, keys: &NostrKeypair, capability: &NodeCapability) -> NetResult<String> {
        let ev = capability.to_signed_event(keys)?;
        let id = ev.id.clone();
        self.pool.publish(ev)?;
        Ok(id)
    }

    /// Discover active nodes matching `query`, keeping only the newest replaceable
    /// announcement per provider pubkey and sorting by lowest price then highest VRAM.
    pub fn discover(&self, query: &CapabilityQuery) -> NetResult<Vec<NodeCapability>> {
        let filter = NostrFilter {
            kinds: Some(vec![KIND_NODE_CAPABILITY]),
            ..NostrFilter::default()
        };
        let events = self.pool.poll_unique(&filter)?;

        let mut latest_by_pubkey: HashMap<String, NodeCapability> = HashMap::new();
        for ev in &events {
            if let Ok(cap) = NodeCapability::from_event(ev) {
                let replace = latest_by_pubkey
                    .get(&cap.node_pubkey)
                    .is_none_or(|prev| cap.updated_at >= prev.updated_at);
                if replace {
                    latest_by_pubkey.insert(cap.node_pubkey.clone(), cap);
                }
            }
        }

        let mut matched: Vec<NodeCapability> = latest_by_pubkey
            .into_values()
            .filter(|cap| cap.matches(query))
            .collect();

        matched.sort_by(|a, b| {
            a.effective_pricing()
                .amount_msats
                .cmp(&b.effective_pricing().amount_msats)
                .then_with(|| b.vram_mb.cmp(&a.vram_mb))
                .then_with(|| a.node_pubkey.cmp(&b.node_pubkey))
        });

        Ok(matched)
    }
}
