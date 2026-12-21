//! Live Nostr Relay Corpus Collector (`T-05.2`) & Web of Trust (WoT) Anti-Spam Filter (`T-05.5`).
//!
//! Ingests public Nostr short notes (`kind: 1`) and NIP-23 long-form articles (`kind: 30023`)
//! into unified [`TextRecord`]s while filtering spam/bot accounts using a NIP-02 (`kind: 3`)
//! follow-graph + NIP-57 (`kind: 9735`) Zap-verified Web of Trust graph.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::error::{DataError, DataResult};
use crate::ingest::TextRecord;

/// Nostr event kind constants relevant to corpus collection & Web of Trust.
pub const KIND_SHORT_NOTE: u32 = 1;
pub const KIND_CONTACT_LIST: u32 = 3;
pub const KIND_ZAP_RECEIPT: u32 = 9735;
pub const KIND_LONG_FORM_ARTICLE: u32 = 30023;

/// Parsed Nostr event record from a relay stream or JSONL archive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NostrNoteRecord {
    pub id: String,
    pub pubkey: String,
    pub kind: u32,
    pub created_at: u64,
    pub content: String,
    pub tags: Vec<Vec<String>>,
    pub relay_url: String,
}

impl NostrNoteRecord {
    /// Parse either a NIP-01 relay wire frame (`["EVENT", "<sub_id>", { ... }]`)
    /// or a bare Nostr event JSON object (`{ "id": ..., "pubkey": ..., ... }`).
    ///
    /// Non-event relay control frames (`EOSE`, `NOTICE`, `OK`) return `Ok(None)`.
    pub fn from_relay_json(relay_url: &str, raw_json: &str) -> DataResult<Option<Self>> {
        let trimmed = raw_json.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        let val: serde_json::Value =
            serde_json::from_str(trimmed).map_err(|err| DataError::Source {
                source_name: relay_url.to_owned(),
                reason: format!("invalid Nostr JSON frame: {err}"),
            })?;

        let event_obj = if let Some(arr) = val.as_array() {
            let msg_type = arr.first().and_then(serde_json::Value::as_str);
            if msg_type != Some("EVENT") {
                return Ok(None);
            }
            arr.get(2).ok_or_else(|| DataError::Source {
                source_name: relay_url.to_owned(),
                reason: "Nostr EVENT frame missing event object at index 2".into(),
            })?
        } else {
            &val
        };

        let id = event_obj
            .get("id")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| DataError::Source {
                source_name: relay_url.to_owned(),
                reason: "Nostr event missing string `id`".into(),
            })?
            .to_owned();
        let pubkey = event_obj
            .get("pubkey")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| DataError::Source {
                source_name: relay_url.to_owned(),
                reason: "Nostr event missing string `pubkey`".into(),
            })?
            .to_owned();
        let kind = event_obj
            .get("kind")
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| DataError::Source {
                source_name: relay_url.to_owned(),
                reason: "Nostr event missing integer `kind`".into(),
            })?;
        let kind = u32::try_from(kind).map_err(|_| DataError::Source {
            source_name: relay_url.to_owned(),
            reason: "Nostr event `kind` exceeds u32".into(),
        })?;
        let created_at = event_obj
            .get("created_at")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let content = event_obj
            .get("content")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
            .to_owned();

        let mut tags = Vec::new();
        if let Some(tag_arr) = event_obj.get("tags").and_then(serde_json::Value::as_array) {
            for tag in tag_arr {
                if let Some(items) = tag.as_array() {
                    let row: Vec<String> = items
                        .iter()
                        .filter_map(serde_json::Value::as_str)
                        .map(ToOwned::to_owned)
                        .collect();
                    if !row.is_empty() {
                        tags.push(row);
                    }
                }
            }
        }

        Ok(Some(Self {
            id,
            pubkey,
            kind,
            created_at,
            content,
            tags,
            relay_url: relay_url.to_owned(),
        }))
    }

    /// Return the first tag value matching `tag_name` (e.g., `"title"`, `"p"`, `"amount"`).
    #[must_use]
    pub fn first_tag_value(&self, tag_name: &str) -> Option<&str> {
        self.tags.iter().find_map(|tag| {
            if tag.first().is_some_and(|k| k == tag_name) {
                tag.get(1).map(String::as_str)
            } else {
                None
            }
        })
    }

    /// Convert this Nostr note or long-form article into a unified [`TextRecord`].
    #[must_use]
    pub fn to_text_record(&self) -> TextRecord {
        let text = if self.kind == KIND_LONG_FORM_ARTICLE {
            if let Some(title) = self.first_tag_value("title") {
                format!("# {title}\n\n{}", self.content.trim())
            } else {
                self.content.trim().to_owned()
            }
        } else {
            self.content.trim().to_owned()
        };

        TextRecord {
            text,
            source: format!(
                "nostr://{}/{}/{}/{}",
                self.relay_url.trim_start_matches("wss://"),
                self.kind,
                self.pubkey,
                self.id
            ),
        }
    }
}

/// Configuration for the Nostr Web of Trust (WoT) anti-spam filter (`T-05.5`).
#[derive(Debug, Clone, Copy)]
pub struct WotConfig {
    /// Maximum follow-graph hops from seed pubkeys (`0` = seeds only, `2` = follows-of-follows).
    pub max_hops: u8,
    /// Minimum aggregate trust score required to retain a note.
    pub min_trust_score: f32,
    /// Decay factor applied per follow hop (e.g., `0.5`: hop0=`1.0`, hop1=`0.5`, hop2=`0.25`).
    pub hop_decay: f32,
    /// Minimum cumulative NIP-57 Zap receipts (in satoshis) to qualify as Zap-verified.
    pub min_zap_sats: u64,
    /// Trust bonus added for Zap-verified pubkeys.
    pub zap_trust_bonus: f32,
}

impl Default for WotConfig {
    fn default() -> Self {
        Self {
            max_hops: 2,
            min_trust_score: 0.25,
            hop_decay: 0.5,
            min_zap_sats: 1_000,
            zap_trust_bonus: 0.35,
        }
    }
}

/// Directed Nostr Web of Trust graph combining NIP-02 follow lists (`kind: 3`),
/// NIP-57 Zap receipts (`kind: 9735`), and mute/spam denylists.
#[derive(Debug, Clone, Default)]
pub struct WebOfTrustGraph {
    seeds: HashSet<String>,
    follows: HashMap<String, HashSet<String>>,
    zap_sats: HashMap<String, u64>,
    muted: HashSet<String>,
    hops: HashMap<String, u8>,
    scores: HashMap<String, f32>,
}

impl WebOfTrustGraph {
    /// Initialize a WoT graph with one or more trusted seed pubkeys (hop `0`).
    pub fn new(seed_pubkeys: impl IntoIterator<Item = String>) -> Self {
        Self {
            seeds: seed_pubkeys.into_iter().collect(),
            ..Self::default()
        }
    }

    /// Add explicit spam/bot pubkeys to the mute denylist (always rejected with score `0.0`).
    pub fn add_muted(&mut self, pubkeys: impl IntoIterator<Item = String>) {
        self.muted.extend(pubkeys);
    }

    /// Ingest a NIP-02 contact list (`kind: 3`) event, recording all `["p", "<pubkey>"]` edges.
    pub fn ingest_contact_list(&mut self, event: &NostrNoteRecord) {
        if event.kind != KIND_CONTACT_LIST {
            return;
        }
        let entry = self.follows.entry(event.pubkey.clone()).or_default();
        for tag in &event.tags {
            if tag.first().is_some_and(|k| k == "p")
                && let Some(followed) = tag.get(1)
                && !followed.is_empty()
            {
                entry.insert(followed.clone());
            }
        }
    }

    /// Ingest a NIP-57 Zap receipt (`kind: 9735`) event, crediting verified sats to the recipient.
    ///
    /// Supports `["amount", "<millisats>"]` (NIP-57 standard) or `["sats", "<satoshis>"]`.
    pub fn ingest_zap_receipt(&mut self, event: &NostrNoteRecord) {
        if event.kind != KIND_ZAP_RECEIPT {
            return;
        }
        let Some(recipient) = event.first_tag_value("p") else {
            return;
        };
        let sats = if let Some(msats_str) = event.first_tag_value("amount") {
            msats_str.parse::<u64>().unwrap_or(0) / 1_000
        } else if let Some(sats_str) = event.first_tag_value("sats") {
            sats_str.parse::<u64>().unwrap_or(0)
        } else {
            0
        };
        if sats > 0 {
            let total = self.zap_sats.entry(recipient.to_owned()).or_insert(0);
            *total = total.saturating_add(sats);
        }
    }

    /// Recompute shortest hop distances and trust scores across the follow & zap graphs.
    pub fn recompute(&mut self, config: &WotConfig) {
        self.hops.clear();
        self.scores.clear();

        let hop_decay = if config.hop_decay.is_finite() && config.hop_decay >= 0.0 {
            config.hop_decay
        } else {
            0.0
        };
        let zap_bonus = if config.zap_trust_bonus.is_finite() && config.zap_trust_bonus >= 0.0 {
            config.zap_trust_bonus.min(1.0)
        } else {
            0.0
        };
        let mut seeds: Vec<&String> = self.seeds.iter().collect();
        seeds.sort();
        let mut queue: VecDeque<(String, u8)> = VecDeque::new();
        for seed in seeds {
            if !self.muted.contains(seed) {
                self.hops.insert(seed.clone(), 0);
                self.scores.insert(seed.clone(), 1.0);
                queue.push_back((seed.clone(), 0));
            }
        }

        // BFS up to `config.max_hops` in deterministic sorted order.
        while let Some((pk, depth)) = queue.pop_front() {
            if depth >= config.max_hops {
                continue;
            }
            let next_depth = depth.saturating_add(1);
            let hop_score = hop_decay.powi(i32::from(next_depth));

            if let Some(targets) = self.follows.get(&pk) {
                let mut sorted_targets: Vec<&String> = targets.iter().collect();
                sorted_targets.sort();
                for target in sorted_targets {
                    if self.muted.contains(target) {
                        continue;
                    }
                    if let std::collections::hash_map::Entry::Vacant(e) =
                        self.hops.entry(target.clone())
                    {
                        e.insert(next_depth);
                        self.scores.insert(target.clone(), hop_score);
                        queue.push_back((target.clone(), next_depth));
                    } else if let Some(score) = self.scores.get_mut(target) {
                        // Additional independent endorsement slightly boosts trust (capped at 1.0).
                        *score = (*score + hop_score * 0.2).min(1.0);
                    }
                }
            }
        }

        // Apply Zap-verified bonus (allows Zap-backed creators to earn trust even outside follows).
        let mut zap_entries: Vec<(&String, &u64)> = self.zap_sats.iter().collect();
        zap_entries.sort_by(|a, b| a.0.cmp(b.0));
        for (pk, &sats) in zap_entries {
            if self.muted.contains(pk) || sats < config.min_zap_sats {
                continue;
            }
            let entry = self.scores.entry(pk.clone()).or_insert(0.0);
            *entry = (*entry + zap_bonus).min(1.0);
        }
    }

    /// Shortest follow-graph hop distance from any seed pubkey (`None` if unreachable).
    #[must_use]
    pub fn hop_distance(&self, pubkey: &str) -> Option<u8> {
        self.hops.get(pubkey).copied()
    }

    /// Total verified NIP-57 Zap satoshis received by `pubkey`.
    #[must_use]
    pub fn received_sats(&self, pubkey: &str) -> u64 {
        self.zap_sats.get(pubkey).copied().unwrap_or(0)
    }

    /// Aggregate trust score in `[0.0, 1.0]` (`0.0` for muted or unknown unzapped pubkeys).
    #[must_use]
    pub fn trust_score(&self, pubkey: &str) -> f32 {
        if self.muted.contains(pubkey) {
            return 0.0;
        }
        self.scores.get(pubkey).copied().unwrap_or(0.0)
    }

    /// Returns `true` iff `pubkey` is not muted and meets `config.min_trust_score`.
    #[must_use]
    pub fn is_trusted(&self, pubkey: &str, config: &WotConfig) -> bool {
        !self.muted.contains(pubkey) && self.trust_score(pubkey) >= config.min_trust_score
    }
}

/// Statistics collected while ingesting a Nostr relay corpus feed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CorpusCollectStats {
    pub total_events: usize,
    pub kept_notes: usize,
    pub filtered_by_kind: usize,
    pub filtered_by_wot: usize,
    pub filtered_empty: usize,
}

/// Nostr Relay corpus collector with optional Web of Trust anti-spam filtering (`T-05.2` + `T-05.5`).
#[derive(Debug, Clone)]
pub struct NostrCorpusCollector {
    relay_url: String,
    allowed_kinds: Vec<u32>,
    wot: Option<(WebOfTrustGraph, WotConfig)>,
    stats: CorpusCollectStats,
}

impl NostrCorpusCollector {
    /// Create a collector targeting `relay_url` for public notes (`kind: 1`) and
    /// NIP-23 long-form articles (`kind: 30023`).
    #[must_use]
    pub fn new(relay_url: impl Into<String>) -> Self {
        Self {
            relay_url: relay_url.into(),
            allowed_kinds: vec![KIND_SHORT_NOTE, KIND_LONG_FORM_ARTICLE],
            wot: None,
            stats: CorpusCollectStats::default(),
        }
    }

    /// Attach a pre-computed [`WebOfTrustGraph`] and [`WotConfig`] anti-spam filter.
    #[must_use]
    pub fn with_wot(mut self, graph: WebOfTrustGraph, config: WotConfig) -> Self {
        self.wot = Some((graph, config));
        self
    }

    /// Build a standard NIP-01 `["REQ", sub_id, filter]` JSON subscription frame for live relays.
    #[must_use]
    pub fn build_req_frame(
        &self,
        sub_id: &str,
        since: Option<u64>,
        limit: Option<usize>,
    ) -> String {
        let mut filter = serde_json::Map::new();
        filter.insert(
            "kinds".into(),
            serde_json::Value::Array(
                self.allowed_kinds
                    .iter()
                    .map(|&k| serde_json::Value::from(k))
                    .collect(),
            ),
        );
        if let Some(s) = since {
            filter.insert("since".into(), serde_json::Value::from(s));
        }
        if let Some(l) = limit {
            filter.insert("limit".into(), serde_json::Value::from(l));
        }
        serde_json::Value::Array(vec![
            serde_json::Value::String("REQ".into()),
            serde_json::Value::String(sub_id.to_owned()),
            serde_json::Value::Object(filter),
        ])
        .to_string()
    }

    /// Cumulative collection & filtering statistics.
    #[must_use]
    pub const fn stats(&self) -> CorpusCollectStats {
        self.stats
    }

    /// Process a single raw Nostr relay JSON line/frame into an optional [`TextRecord`].
    pub fn ingest_relay_frame(&mut self, raw_json: &str) -> DataResult<Option<TextRecord>> {
        let Some(note) = NostrNoteRecord::from_relay_json(&self.relay_url, raw_json)? else {
            return Ok(None);
        };
        Ok(self.ingest_note(&note))
    }

    /// Filter and convert a parsed [`NostrNoteRecord`] into a [`TextRecord`].
    pub fn ingest_note(&mut self, note: &NostrNoteRecord) -> Option<TextRecord> {
        self.stats.total_events += 1;

        if !self.allowed_kinds.contains(&note.kind) {
            self.stats.filtered_by_kind += 1;
            return None;
        }
        if note.content.trim().is_empty() {
            self.stats.filtered_empty += 1;
            return None;
        }
        if let Some((graph, cfg)) = &self.wot
            && !graph.is_trusted(&note.pubkey, cfg)
        {
            self.stats.filtered_by_wot += 1;
            return None;
        }

        self.stats.kept_notes += 1;
        Some(note.to_text_record())
    }

    /// Stream and filter a newline-delimited Nostr relay dump (`.jsonl` / relay frames) in constant memory.
    pub fn collect_from_file(&mut self, path: &Path) -> DataResult<Vec<TextRecord>> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        let mut records = Vec::new();
        for line in reader.lines() {
            let line = line?;
            if let Some(rec) = self.ingest_relay_frame(&line)? {
                records.push(rec);
            }
        }
        Ok(records)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_event(
        id: &str,
        pubkey: &str,
        kind: u32,
        content: &str,
        tags: Vec<Vec<String>>,
    ) -> NostrNoteRecord {
        NostrNoteRecord {
            id: id.into(),
            pubkey: pubkey.into(),
            kind,
            created_at: 1_700_000_000,
            content: content.into(),
            tags,
            relay_url: "wss://relay.bitos.ai".into(),
        }
    }

    #[test]
    fn nostr_wot_retains_follow_graph_and_zap_verified_and_blocks_spam() {
        let cfg = WotConfig::default();
        let mut wot = WebOfTrustGraph::new(["seed_pk".to_owned()]);

        // Hop 1: seed follows alice & muted_bot.
        wot.ingest_contact_list(&make_event(
            "c1",
            "seed_pk",
            KIND_CONTACT_LIST,
            "",
            vec![
                vec!["p".into(), "alice_pk".into()],
                vec!["p".into(), "muted_bot".into()],
            ],
        ));
        // Hop 2: alice follows bob.
        wot.ingest_contact_list(&make_event(
            "c2",
            "alice_pk",
            KIND_CONTACT_LIST,
            "",
            vec![vec!["p".into(), "bob_pk".into()]],
        ));
        // Zap-verified creator outside follow graph (2,100 sats = 2,100,000 msats).
        wot.ingest_zap_receipt(&make_event(
            "z1",
            "zap_provider",
            KIND_ZAP_RECEIPT,
            "",
            vec![
                vec!["p".into(), "zapped_creator".into()],
                vec!["amount".into(), "2100000".into()],
            ],
        ));
        // Explicitly mute a compromised/spam account even though it was followed.
        wot.add_muted(["muted_bot".to_owned()]);
        wot.recompute(&cfg);

        assert_eq!(wot.hop_distance("seed_pk"), Some(0));
        assert_eq!(wot.hop_distance("alice_pk"), Some(1));
        assert_eq!(wot.hop_distance("bob_pk"), Some(2));
        assert_eq!(wot.hop_distance("zapped_creator"), None);
        assert_eq!(wot.received_sats("zapped_creator"), 2_100);

        assert!(wot.is_trusted("seed_pk", &cfg));
        assert!(wot.is_trusted("alice_pk", &cfg));
        assert!(wot.is_trusted("bob_pk", &cfg));
        assert!(wot.is_trusted("zapped_creator", &cfg));
        assert!(!wot.is_trusted("muted_bot", &cfg));
        assert!(!wot.is_trusted("random_spammer", &cfg));

        let mut collector = NostrCorpusCollector::new("wss://relay.bitos.ai").with_wot(wot, cfg);
        let req = collector.build_req_frame("corpus-1", Some(1_700_000_000), Some(100));
        assert!(req.contains("\"REQ\""));
        assert!(req.contains("30023"));

        // Relay wire frames: EOSE (ignored), trusted Lao note, trusted NIP-23 Thai article,
        // Zap-verified English note, and untrusted spammer (filtered by WoT).
        let frames = [
            r#"["EOSE","corpus-1"]"#,
            r#"["EVENT","corpus-1",{"id":"e1","pubkey":"alice_pk","kind":1,"created_at":1700000001,"tags":[],"content":"ສະບາຍດີ BitOS AI ພາສາລາວ"}]"#,
            r#"["EVENT","corpus-1",{"id":"e2","pubkey":"bob_pk","kind":30023,"created_at":1700000002,"tags":[["title","Rust AI ไทย"]],"content":"คู่มือพัฒนา AI แบบกระจายศูนย์"}]"#,
            r#"["EVENT","corpus-1",{"id":"e3","pubkey":"zapped_creator","kind":1,"created_at":1700000003,"tags":[],"content":"Decentralized inference over Nostr + QUIC"}]"#,
            r#"["EVENT","corpus-1",{"id":"e4","pubkey":"random_spammer","kind":1,"created_at":1700000004,"tags":[],"content":"FREE CRYPTO AIRDROP CLICK NOW"}]"#,
            r#"["EVENT","corpus-1",{"id":"e5","pubkey":"muted_bot","kind":1,"created_at":1700000005,"tags":[],"content":"Automated spam reply"}]"#,
        ];

        let mut kept = Vec::new();
        for frame in frames {
            if let Some(rec) = collector.ingest_relay_frame(frame).unwrap() {
                kept.push(rec);
            }
        }

        assert_eq!(kept.len(), 3);
        assert_eq!(kept[0].text, "ສະບາຍດີ BitOS AI ພາສາລາວ");
        assert!(kept[1].text.starts_with("# Rust AI ไทย\n\n"));
        assert!(
            kept[2]
                .source
                .starts_with("nostr://relay.bitos.ai/1/zapped_creator/e3")
        );
        assert_eq!(collector.stats().kept_notes, 3);
        assert_eq!(collector.stats().filtered_by_wot, 2);
    }
}
