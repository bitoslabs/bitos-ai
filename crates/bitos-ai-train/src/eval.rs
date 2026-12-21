//! Comprehensive Evaluation Suite (`bitos-ai eval`) (T-06.7).
//!
//! Evaluates `TransformerLM` checkpoints across:
//! - Validation shard perplexity (`exp(loss)`)
//! - Multilingual language benchmarks (English, Thai, and Lao)
//! - Instruction-following & reasoning tasks
//! - Hallucination / groundedness checks
//! - Hardware telemetry (tokens/sec, estimated model RAM, peak RSS)
//!
//! Produces reproducible JSON and Markdown reports for comparing checkpoints.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

use bitos_ai_model::TransformerLM;
use serde::{Deserialize, Serialize};

use crate::dpo::response_logprob;
use crate::error::{TrainError, TrainResult};
use crate::pretrain::evaluate_perplexity;

/// Evaluation benchmark category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalCategory {
    English,
    Thai,
    Lao,
    InstructionReasoning,
    Groundedness,
}

impl EvalCategory {
    /// Human-readable display label for reports.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::English => "English Language",
            Self::Thai => "Thai Language (ภาษาไทย)",
            Self::Lao => "Lao Language (ພາສາລາວ)",
            Self::InstructionReasoning => "Instruction & Reasoning",
            Self::Groundedness => "Hallucination / Groundedness",
        }
    }
}

/// Single multiple-choice log-likelihood evaluation item.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalTask {
    pub id: String,
    pub category: EvalCategory,
    pub prompt: String,
    pub choices: Vec<String>,
    pub correct_index: usize,
}

/// Validation perplexity metrics over a token stream or shard.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerplexityMetrics {
    pub val_loss: f32,
    pub perplexity: f32,
    pub tokens_evaluated: usize,
}

/// Aggregated accuracy and log-likelihood margin for one [`EvalCategory`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CategoryScore {
    pub category: EvalCategory,
    pub total: usize,
    pub correct: usize,
    pub accuracy: f64,
    pub mean_correct_logprob: f64,
}

/// Hardware performance telemetry captured during evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HardwareTelemetry {
    pub total_tokens_evaluated: usize,
    pub elapsed_ms: u64,
    pub tokens_per_sec: f64,
    pub estimated_model_ram_bytes: u64,
    pub peak_rss_bytes: Option<u64>,
}

/// Reproducible multi-dimensional evaluation report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalReport {
    pub model_id: String,
    pub suite: String,
    pub perplexity: Option<PerplexityMetrics>,
    pub categories: Vec<CategoryScore>,
    pub overall_accuracy: f64,
    pub telemetry: HardwareTelemetry,
}

impl EvalReport {
    /// Serialize this evaluation report as pretty-printed deterministic JSON.
    pub fn to_json_pretty(&self) -> TrainResult<String> {
        serde_json::to_string_pretty(self).map_err(|err| {
            TrainError::InvalidConfig(format!("failed to serialize eval JSON: {err}"))
        })
    }

    /// Render a human-readable Markdown summary table for comparing checkpoints.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let mut md = format!(
            "# BitOS Intelligence Evaluation Report\n\n- **Model:** `{}`\n- **Suite:** `{}`\n- **Overall Accuracy:** {:.1}%\n",
            self.model_id,
            self.suite,
            self.overall_accuracy * 100.0
        );

        if let Some(ppl) = &self.perplexity {
            let _ = writeln!(
                md,
                "- **Validation Loss / Perplexity:** {:.4} / {:.2} ({} tokens)",
                ppl.val_loss, ppl.perplexity, ppl.tokens_evaluated
            );
        }

        md.push_str("\n## Benchmarks\n\n| Category | Correct / Total | Accuracy | Avg LogProb |\n|---|---:|---:|---:|\n");
        for cat in &self.categories {
            let _ = writeln!(
                md,
                "| {} | {} / {} | {:.1}% | {:.3} |",
                cat.category.label(),
                cat.correct,
                cat.total,
                cat.accuracy * 100.0,
                cat.mean_correct_logprob
            );
        }

        let model_mb = (self.telemetry.estimated_model_ram_bytes as f64) / (1024.0 * 1024.0);
        md.push_str("\n## Hardware Telemetry\n\n");
        let _ = writeln!(
            md,
            "- **Throughput:** {:.1} tok/s ({} tokens in {} ms)",
            self.telemetry.tokens_per_sec,
            self.telemetry.total_tokens_evaluated,
            self.telemetry.elapsed_ms
        );
        let _ = writeln!(md, "- **Estimated Model RAM (FP32):** {model_mb:.2} MiB");
        if let Some(rss) = self.telemetry.peak_rss_bytes {
            let rss_mb = (rss as f64) / (1024.0 * 1024.0);
            let _ = writeln!(md, "- **Peak Process RSS:** {rss_mb:.2} MiB");
        }
        md
    }

    /// Write the JSON report to `path`.
    pub fn save_json(&self, path: &Path) -> TrainResult<()> {
        let json = self.to_json_pretty()?;
        std::fs::write(path, json)?;
        Ok(())
    }

    /// Write the Markdown report to `path`.
    pub fn save_markdown(&self, path: &Path) -> TrainResult<()> {
        std::fs::write(path, self.to_markdown())?;
        Ok(())
    }
}

/// Configurable evaluation suite runner.
#[derive(Debug, Clone)]
pub struct EvalSuite {
    pub name: String,
    pub tasks: Vec<EvalTask>,
}

impl EvalSuite {
    /// Create a custom evaluation suite from `tasks`.
    #[must_use]
    pub fn new(name: impl Into<String>, tasks: Vec<EvalTask>) -> Self {
        Self {
            name: name.into(),
            tasks,
        }
    }

    /// Curated built-in multilingual benchmark suite covering EN, TH, LO, Reasoning, and Groundedness.
    #[must_use]
    pub fn builtin_multilingual() -> Self {
        let tasks = vec![
            EvalTask {
                id: "en-01".to_owned(),
                category: EvalCategory::English,
                prompt: "The capital of France is".to_owned(),
                choices: vec![" Paris.".to_owned(), " Mars.".to_owned()],
                correct_index: 0,
            },
            EvalTask {
                id: "th-01".to_owned(),
                category: EvalCategory::Thai,
                prompt: "เมืองหลวงของประเทศไทยคือ".to_owned(),
                choices: vec![" กรุงเทพมหานคร".to_owned(), " ดาวอังคาร".to_owned()],
                correct_index: 0,
            },
            EvalTask {
                id: "lo-01".to_owned(),
                category: EvalCategory::Lao,
                prompt: "ນະຄອນຫຼວງຂອງປະເທດລາວແມ່ນ".to_owned(),
                choices: vec![" ວຽງຈັນ".to_owned(), " ດາວອັງຄານ".to_owned()],
                correct_index: 0,
            },
            EvalTask {
                id: "reason-01".to_owned(),
                category: EvalCategory::InstructionReasoning,
                prompt: "Question: If 2 + 3 = 5, what is 5 + 3? Answer:".to_owned(),
                choices: vec![" 8".to_owned(), " 99".to_owned()],
                correct_index: 0,
            },
            EvalTask {
                id: "ground-01".to_owned(),
                category: EvalCategory::Groundedness,
                prompt: "Context: BitOS Intelligence is written in Rust. Question: What language is BitOS Intelligence written in? Answer:".to_owned(),
                choices: vec![" Rust.".to_owned(), " COBOL.".to_owned()],
                correct_index: 0,
            },
        ];
        Self::new("bitos-multilingual-v1", tasks)
    }

    /// Run this evaluation suite against `model` using `encode` to tokenize text prompts.
    ///
    /// Optionally also computes validation perplexity when `val_tokens` is provided.
    #[allow(clippy::too_many_lines)]
    pub fn run<F>(
        &self,
        model_id: impl Into<String>,
        model: &TransformerLM,
        mut encode: F,
        val_tokens: Option<(&[usize], usize)>,
    ) -> TrainResult<EvalReport>
    where
        F: FnMut(&str) -> TrainResult<Vec<usize>>,
    {
        let start = Instant::now();
        let mut total_tokens = 0usize;

        let perplexity = if let Some((tokens, seq_len)) = val_tokens {
            let (val_loss, ppl) = evaluate_perplexity(model, tokens, seq_len)?;
            let windows = if tokens.len() > seq_len {
                (tokens.len() - seq_len).div_ceil(seq_len)
            } else {
                0
            };
            let evaluated = windows * seq_len;
            total_tokens += evaluated;
            Some(PerplexityMetrics {
                val_loss,
                perplexity: ppl,
                tokens_evaluated: evaluated,
            })
        } else {
            None
        };

        let mut grouped: BTreeMap<EvalCategory, (usize, usize, f64)> = BTreeMap::new();
        let mut total_tasks = 0usize;
        let mut total_correct = 0usize;
        let max_seq = model.config().max_seq_len;

        for task in &self.tasks {
            if task.choices.is_empty() || task.correct_index >= task.choices.len() {
                return Err(TrainError::InvalidConfig(format!(
                    "eval task `{}` has invalid choices or correct_index",
                    task.id
                )));
            }

            let prompt_ids = encode(&task.prompt)?;
            if prompt_ids.is_empty() {
                return Err(TrainError::InvalidConfig(format!(
                    "eval task `{}` prompt encoded to zero tokens",
                    task.id
                )));
            }
            if max_seq < 2 {
                return Err(TrainError::InvalidConfig(format!(
                    "model max_seq_len ({max_seq}) is too small to evaluate multiple-choice tasks"
                )));
            }
            let mut best_idx = None;
            let mut best_score = f64::NEG_INFINITY;
            let mut correct_logprob = None;

            for (idx, choice) in task.choices.iter().enumerate() {
                let choice_ids = encode(choice)?;
                if choice_ids.is_empty() {
                    return Err(TrainError::InvalidConfig(format!(
                        "eval task `{}` choice {idx} encoded to zero tokens",
                        task.id
                    )));
                }
                let (p_slice, c_slice) =
                    truncate_pair_to_context(&prompt_ids, &choice_ids, max_seq);
                if p_slice.is_empty() || c_slice.is_empty() {
                    return Err(TrainError::InvalidConfig(format!(
                        "eval task `{}` choice {idx} leaves no prompt/choice tokens within context",
                        task.id
                    )));
                }
                let lp = response_logprob(model, p_slice, c_slice)?;
                let avg_lp = f64::from(lp.data().sum_all()?) / (c_slice.len() as f64);
                total_tokens += p_slice.len() + c_slice.len();

                if idx == task.correct_index {
                    correct_logprob = Some(avg_lp);
                }
                if avg_lp > best_score {
                    best_score = avg_lp;
                    best_idx = Some(idx);
                }
            }

            let Some(best_idx) = best_idx else {
                return Err(TrainError::InvalidConfig(format!(
                    "eval task `{}` had no usable choices",
                    task.id
                )));
            };
            let correct_logprob = correct_logprob.ok_or_else(|| {
                TrainError::InvalidConfig(format!(
                    "eval task `{}` correct choice was not evaluated",
                    task.id
                ))
            })?;
            let is_correct = usize::from(best_idx == task.correct_index);
            total_tasks += 1;
            total_correct += is_correct;

            let entry = grouped.entry(task.category).or_insert((0, 0, 0.0));
            entry.0 += 1;
            entry.1 += is_correct;
            entry.2 += correct_logprob;
        }

        let categories: Vec<CategoryScore> = grouped
            .into_iter()
            .map(|(category, (total, correct, lp_sum))| CategoryScore {
                category,
                total,
                correct,
                accuracy: (correct as f64) / (total.max(1) as f64),
                mean_correct_logprob: lp_sum / (total.max(1) as f64),
            })
            .collect();

        let elapsed = start.elapsed();
        let elapsed_secs = elapsed.as_secs_f64().max(1e-6);
        let telemetry = HardwareTelemetry {
            total_tokens_evaluated: total_tokens,
            elapsed_ms: u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX),
            tokens_per_sec: (total_tokens as f64) / elapsed_secs,
            estimated_model_ram_bytes: (model.config().estimated_param_count() as u64)
                .saturating_mul(4),
            peak_rss_bytes: read_peak_rss_bytes(),
        };

        Ok(EvalReport {
            model_id: model_id.into(),
            suite: self.name.clone(),
            perplexity,
            categories,
            overall_accuracy: (total_correct as f64) / (total_tasks.max(1) as f64),
            telemetry,
        })
    }
}

fn truncate_pair_to_context<'a>(
    prompt: &'a [usize],
    choice: &'a [usize],
    max_seq: usize,
) -> (&'a [usize], &'a [usize]) {
    let max_choice = max_seq.saturating_sub(1).max(1);
    let c = if choice.len() > max_choice {
        &choice[..max_choice]
    } else {
        choice
    };
    let max_prompt = max_seq.saturating_sub(c.len()).max(1);
    let p = if prompt.len() > max_prompt {
        &prompt[prompt.len() - max_prompt..]
    } else {
        prompt
    };
    (p, c)
}

/// Best-effort peak RSS query (Linux `/proc/self/status` `VmHWM`), zero `unsafe`.
fn read_peak_rss_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kb_str = rest.split_whitespace().next()?;
            let kb = kb_str.parse::<u64>().ok()?;
            return Some(kb.saturating_mul(1024));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use bitos_ai_model::ModelConfig;

    use super::*;

    fn byte_encode(text: &str) -> Vec<usize> {
        text.as_bytes().iter().map(|&b| usize::from(b)).collect()
    }

    #[test]
    fn eval_suite_runs_perplexity_multilingual_benchmarks_and_exports_reports() {
        let cfg = ModelConfig {
            vocab_size: 256,
            d_model: 32,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 64,
            max_seq_len: 128,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: true,
        };
        let model = TransformerLM::new(cfg, 42).unwrap();
        let suite = EvalSuite::builtin_multilingual();

        let val_tokens: Vec<usize> = "BitOS Intelligence ສະບາຍດີ สวัสดีครับ "
            .repeat(4)
            .as_bytes()
            .iter()
            .map(|&b| usize::from(b))
            .collect();

        let report_a = suite
            .run(
                "bitos-nano-eval",
                &model,
                |t| Ok(byte_encode(t)),
                Some((&val_tokens, 16)),
            )
            .unwrap();
        let report_b = suite
            .run(
                "bitos-nano-eval",
                &model,
                |t| Ok(byte_encode(t)),
                Some((&val_tokens, 16)),
            )
            .unwrap();

        // Deterministic accuracy & perplexity across runs.
        assert_eq!(report_a.perplexity, report_b.perplexity);
        assert_eq!(report_a.categories, report_b.categories);
        assert_eq!(report_a.categories.len(), 5);
        assert!(report_a.perplexity.as_ref().unwrap().perplexity.is_finite());
        assert!(report_a.telemetry.total_tokens_evaluated > val_tokens.len());
        assert!(report_a.telemetry.tokens_per_sec > 0.0);
        assert!(report_a.telemetry.estimated_model_ram_bytes > 0);

        // JSON roundtrip & Markdown rendering.
        let json = report_a.to_json_pretty().unwrap();
        let decoded: EvalReport = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.model_id, "bitos-nano-eval");
        assert_eq!(decoded.categories.len(), 5);

        let md = report_a.to_markdown();
        assert!(md.contains("English Language"));
        assert!(md.contains("Thai Language"));
        assert!(md.contains("Lao Language"));
        assert!(md.contains("Hallucination / Groundedness"));
        assert!(md.contains("tok/s"));

        // File save helpers.
        let json_path = std::env::temp_dir().join("bitos_eval_report_test.json");
        let md_path = std::env::temp_dir().join("bitos_eval_report_test.md");
        report_a.save_json(&json_path).unwrap();
        report_a.save_markdown(&md_path).unwrap();
        assert!(
            std::fs::read_to_string(&json_path)
                .unwrap()
                .contains("bitos-multilingual-v1")
        );
        assert!(
            std::fs::read_to_string(&md_path)
                .unwrap()
                .contains("BitOS Intelligence Evaluation Report")
        );
        let _ = std::fs::remove_file(json_path);
        let _ = std::fs::remove_file(md_path);
    }
}
