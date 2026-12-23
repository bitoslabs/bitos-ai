//! Held-out evaluation gate over `evaluation/seed_eval.jsonl` (MODEL_FAMILY_PLAN Phase 1).
//!
//! Loads chat JSONL records with a final assistant reference turn, encodes the
//! prompt with the shared chat template, and scores the reference assistant
//! tokens with `response_logprob` to produce held-out NLL/perplexity plus
//! per-language and per-domain breakdowns. Threshold violations fail the gate.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail};
use bitos_ai_tokenizer::{ChatMessage, ChatRole, ChatTemplate};
use bitos_ai_train::{EvalGatePolicy, EvalGateReport, HeldOutItem, evaluate_held_out};
use serde::Deserialize;

use crate::model_io::{LoadedLocalModel, LoadedTokenizer};

/// Default held-out dataset path produced by `scripts/build_bitos_seed_dataset.py`.
pub const DEFAULT_GATE_DATASET: &str = "data/bitos_seed/v0.1/evaluation/seed_eval.jsonl";

/// Raw chat record schema matching `evaluation/seed_eval.jsonl`.
#[derive(Debug, Deserialize)]
struct RawRecord {
    #[serde(default)]
    id: Option<String>,
    messages: Vec<RawMessage>,
    #[serde(default)]
    metadata: Option<RawMetadata>,
}

#[derive(Debug, Deserialize)]
struct RawMessage {
    role: String,
    content: String,
}

#[derive(Debug, Deserialize)]
struct RawMetadata {
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    domain: Option<String>,
}

fn parse_role(raw: &str, id: &str) -> Result<ChatRole> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "system" => Ok(ChatRole::System),
        "user" => Ok(ChatRole::User),
        "assistant" => Ok(ChatRole::Assistant),
        "tool" => Ok(ChatRole::Tool),
        other => bail!("held-out record `{id}` has unsupported role `{other}`"),
    }
}

/// Load a held-out chat JSONL dataset into prompt/reference token pairs.
///
/// Records without a leading system message receive the canonical BitOS Seed
/// system prompt, matching `cmd_train` SFT encoding. Multi-turn records use the
/// final non-empty assistant turn as the held-out reference and everything
/// before it as context.
pub fn load_held_out_items(path: &Path, tokenizer: &LoadedTokenizer) -> Result<Vec<HeldOutItem>> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed to read held-out eval dataset {}", path.display()))?;
    let template = ChatTemplate::new();
    let mut items = Vec::new();
    let mut seen_ids = BTreeSet::new();

    for (line_no, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let where_ = format!("{}:{}", path.display(), line_no + 1);
        let record: RawRecord = serde_json::from_str(trimmed)
            .with_context(|| format!("invalid held-out JSON in {where_}"))?;
        if record.messages.is_empty() {
            bail!("held-out record at {where_} has an empty `messages` array");
        }
        let id = record
            .id
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map_or_else(|| format!("line-{}", line_no + 1), ToOwned::to_owned);
        if !seen_ids.insert(id.clone()) {
            bail!("duplicate held-out record id `{id}` at {where_}");
        }
        let mut messages = Vec::with_capacity(record.messages.len() + 1);
        for message in &record.messages {
            messages.push(ChatMessage::new(
                parse_role(&message.role, &id)?,
                message.content.clone(),
            ));
        }
        if messages.first().map(|m| m.role) != Some(ChatRole::System) {
            messages.insert(0, ChatMessage::system(crate::chat::DEFAULT_SYSTEM_PROMPT));
        }
        let Some(reference_index) = messages
            .iter()
            .rposition(|m| m.role == ChatRole::Assistant && !m.content.trim().is_empty())
        else {
            bail!("held-out record `{id}` at {where_} has no non-empty assistant turn");
        };
        let prompt_messages = &messages[..reference_index];
        let reference_messages = &messages[..=reference_index];
        if prompt_messages.is_empty() {
            bail!("held-out record `{id}` at {where_} has no prompt context before assistant");
        }

        let prompt_encoded = template
            .encode_messages(tokenizer, prompt_messages, true)
            .with_context(|| format!("failed to encode prompt for held-out record `{id}`"))?;
        let full_encoded = template
            .encode_messages(tokenizer, reference_messages, false)
            .with_context(|| format!("failed to encode reference for held-out record `{id}`"))?;
        let prompt_len = prompt_encoded.input_ids.len();
        if full_encoded.input_ids.len() <= prompt_len
            || full_encoded.input_ids[..prompt_len] != prompt_encoded.input_ids[..]
        {
            bail!(
                "held-out record `{id}` at {where_} reference tokens do not align with prompt encoding"
            );
        }
        let reference_ids: Vec<usize> = full_encoded.input_ids[prompt_len..]
            .iter()
            .map(|&token| token as usize)
            .collect();
        let prompt_ids: Vec<usize> = prompt_encoded
            .input_ids
            .iter()
            .map(|&token| token as usize)
            .collect();
        if reference_ids.is_empty() {
            bail!("held-out record `{id}` at {where_} encoded to an empty reference");
        }
        items.push(HeldOutItem {
            id,
            prompt_ids,
            reference_ids,
            language: record
                .metadata
                .as_ref()
                .and_then(|meta| meta.language.clone()),
            domain: record
                .metadata
                .as_ref()
                .and_then(|meta| meta.domain.clone()),
        });
    }

    if items.is_empty() {
        bail!(
            "held-out eval dataset {} contains no records",
            path.display()
        );
    }
    Ok(items)
}

/// Evaluate the held-out dataset against `loaded` and apply `policy`.
pub fn run_held_out_gate(
    loaded: &LoadedLocalModel,
    dataset: &Path,
    policy: &EvalGatePolicy,
) -> Result<EvalGateReport> {
    policy
        .validate()
        .map_err(|err| anyhow::anyhow!("invalid eval gate policy: {err}"))?;
    let items = load_held_out_items(dataset, loaded.tokenizer())?;
    let dense = loaded
        .dequantize_f32()
        .context("failed to dequantize model for held-out evaluation")?;
    let report = evaluate_held_out(&dense, dataset.display().to_string(), &items)
        .context("held-out evaluation failed")?;
    Ok(report.check_gate(policy))
}

#[cfg(test)]
mod tests {
    use std::time::{SystemTime, UNIX_EPOCH};

    use bitos_ai_model::{ModelConfig, TransformerLM};
    use bitos_ai_tokenizer::Tokenizer;

    use super::*;

    fn temp_jsonl(label: &str, content: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "bitos-eval-gate-{label}-{}-{nanos}.jsonl",
            std::process::id()
        ));
        fs::write(&path, content).unwrap();
        path
    }

    fn tiny_loaded() -> (LoadedLocalModel, std::path::PathBuf) {
        let tokenizer = LoadedTokenizer::byte();
        let cfg = ModelConfig {
            vocab_size: tokenizer.vocab_size(),
            d_model: 32,
            n_layers: 1,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 64,
            max_seq_len: 256,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        };
        let model = TransformerLM::new(cfg.clone(), 7).unwrap();
        let loaded = LoadedLocalModel {
            config: cfg,
            model: crate::model_io::LoadedModel::f32(model),
            tokenizer,
            model_name: "gate-test".to_owned(),
        };
        let jsonl = concat!(
            r#"{"id":"eval-1","messages":[{"role":"system","content":"You are BitOS Seed."},{"role":"user","content":"Hello"},{"role":"assistant","content":"Hi there!"}],"metadata":{"language":"en","domain":"garden"}}"#,
            "\n",
            r#"{"messages":[{"role":"user","content":"ສະບາຍດີ"},{"role":"assistant","content":"ສະບາຍດີເຊັ່ນກັນ"}],"metadata":{"language":"lo","domain":"business"}}"#,
            "\n"
        );
        let path = temp_jsonl("valid", jsonl);
        (loaded, path)
    }

    #[test]
    fn loads_seed_eval_shaped_jsonl_and_gates_thresholds() {
        let (loaded, path) = tiny_loaded();
        let items = load_held_out_items(&path, loaded.tokenizer()).unwrap();
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].id, "eval-1");
        assert_eq!(items[0].language.as_deref(), Some("en"));
        assert_eq!(items[0].domain.as_deref(), Some("garden"));
        assert_eq!(items[1].id, "line-2");
        assert_eq!(items[1].language.as_deref(), Some("lo"));
        assert_ne!(items[0].prompt_ids.len(), 0);
        assert_ne!(items[0].reference_ids.len(), 0);

        let passing_policy = EvalGatePolicy {
            min_samples: 2,
            max_mean_nll: None,
            max_perplexity: None,
        };
        let passing = run_held_out_gate(&loaded, &path, &passing_policy).unwrap();
        assert!(passing.passed);
        assert_eq!(passing.held_out.total_samples, 2);
        assert_eq!(passing.held_out.by_language.len(), 2);
        assert_eq!(passing.held_out.by_domain.len(), 2);
        assert!(passing.held_out.perplexity.is_finite());

        let failing_policy = EvalGatePolicy {
            min_samples: 3,
            max_mean_nll: Some(0.0),
            max_perplexity: Some(1.0),
        };
        let failing = run_held_out_gate(&loaded, &path, &failing_policy).unwrap();
        assert!(!failing.passed);
        assert_eq!(failing.violations.len(), 3);
        assert!(failing.to_markdown().contains("FAIL"));
        let _ = fs::remove_file(path);
    }

    #[test]
    fn rejects_invalid_held_out_datasets_and_policies() {
        let (loaded, valid_path) = tiny_loaded();
        let _ = fs::remove_file(valid_path);

        let missing_assistant = temp_jsonl(
            "no-assistant",
            r#"{"id":"bad","messages":[{"role":"user","content":"hello"}]}"#,
        );
        assert!(load_held_out_items(&missing_assistant, loaded.tokenizer()).is_err());
        let _ = fs::remove_file(missing_assistant);

        let duplicate = temp_jsonl(
            "duplicate",
            concat!(
                r#"{"id":"dup","messages":[{"role":"user","content":"a"},{"role":"assistant","content":"b"}]}"#,
                "\n",
                r#"{"id":"dup","messages":[{"role":"user","content":"c"},{"role":"assistant","content":"d"}]}"#,
                "\n"
            ),
        );
        assert!(load_held_out_items(&duplicate, loaded.tokenizer()).is_err());
        let _ = fs::remove_file(duplicate);

        let invalid_role = temp_jsonl(
            "role",
            r#"{"id":"r","messages":[{"role":"alien","content":"x"},{"role":"assistant","content":"y"}]}"#,
        );
        assert!(load_held_out_items(&invalid_role, loaded.tokenizer()).is_err());
        let _ = fs::remove_file(invalid_role);

        let empty = temp_jsonl("empty", "\n\n");
        assert!(load_held_out_items(&empty, loaded.tokenizer()).is_err());
        let _ = fs::remove_file(empty);

        let (_, path) = tiny_loaded();
        let bad_policy = EvalGatePolicy {
            min_samples: 0,
            max_mean_nll: None,
            max_perplexity: None,
        };
        assert!(run_held_out_gate(&loaded, &path, &bad_policy).is_err());
        let _ = fs::remove_file(path);
    }
}
