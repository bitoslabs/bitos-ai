//! `bitos-ai data transform` command and native `file-transform` executor (T-16.2).

use std::fs;
use std::path::Path;

use anyhow::{Context, Result, anyhow};
use bitos_ai_data::transform::FileFormat;
use bitos_ai_data::{FileTransformer, TransformConfig};
use bitos_ai_net::error::{NetError, NetResult};
use bitos_ai_net::services::file_transform::{
    FileTransformChunk, FileTransformExecutor, FileTransformOutput, FileTransformParams,
};

use crate::cli::DataAction;

/// Execute the `bitos-ai data transform` CLI action.
pub fn run_data_transform_action(action: &DataAction) -> Result<()> {
    let DataAction::Transform {
        input,
        output,
        from,
        to,
        chunk_size,
        no_clean,
    } = action
    else {
        return Err(anyhow!("expected data transform action"));
    };
    run_data_transform(input, output, from, to, *chunk_size, !*no_clean)
}

/// Adapter exposing the native `bitos-ai-data` transformer as a `file-transform` executor.
#[derive(Debug, Clone, Copy, Default)]
pub struct CliFileTransformExecutor;

impl FileTransformExecutor for CliFileTransformExecutor {
    fn transform(
        &self,
        input: &[u8],
        params: &FileTransformParams,
    ) -> NetResult<FileTransformOutput> {
        params.validate()?;
        let from = FileFormat::parse(&params.from).map_err(|err| {
            NetError::Marketplace(format!("file-transform invalid `from` format: {err}"))
        })?;
        let to = FileFormat::parse(&params.to).map_err(|err| {
            NetError::Marketplace(format!("file-transform invalid `to` format: {err}"))
        })?;
        let config = TransformConfig {
            from,
            to,
            chunk_chars: params.chunk_chars,
            clean: params.clean,
        };
        config
            .validate()
            .map_err(|err| NetError::Marketplace(format!("invalid transform config: {err}")))?;
        let output = FileTransformer::new()
            .transform(input, &config)
            .map_err(|err| NetError::Marketplace(format!("file-transform failed: {err}")))?;
        Ok(FileTransformOutput {
            chunks: output
                .chunks
                .into_iter()
                .map(|chunk| FileTransformChunk {
                    index: chunk.index,
                    text: chunk.text,
                    sha256: chunk.sha256,
                })
                .collect(),
            output_bytes: output.output_bytes,
            output_sha256: output.output_sha256,
            mime_type: output.mime_type,
            format: output.format.as_str().to_owned(),
        })
    }
}

/// Clean, convert, and chunk a document batch, printing chunk count and output SHA-256.
pub fn run_data_transform(
    input: &Path,
    output: &Path,
    from: &str,
    to: &str,
    chunk_size: usize,
    clean: bool,
) -> Result<()> {
    if !input.exists() {
        return Err(anyhow!("input path does not exist: {}", input.display()));
    }
    let bytes =
        fs::read(input).with_context(|| format!("failed to read input {}", input.display()))?;
    let params = FileTransformParams {
        from: from.to_owned(),
        to: to.to_owned(),
        chunk_chars: chunk_size,
        clean,
    };
    let result = CliFileTransformExecutor
        .transform(&bytes, &params)
        .map_err(|err| anyhow!("{err}"))
        .with_context(|| format!("failed to transform {}", input.display()))?;
    if let Some(parent) = output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create output directory {}", parent.display()))?;
    }
    fs::write(output, &result.output_bytes)
        .with_context(|| format!("failed to write output {}", output.display()))?;
    println!("Output: {}", output.display());
    println!("Format: {}", result.format);
    println!("SHA-256: {}", result.output_sha256);
    println!("Chunks: {}", result.chunks.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::time::{SystemTime, UNIX_EPOCH};

    use bitos_ai_data::transform::sha256_hex;
    use bitos_ai_net::marketplace::{
        ChunkVerification, MarketplaceCoordinator, ParentJob, PaymentRail, PricingUnit,
        SERVICE_FILE_TRANSFORM, ServiceMode, ServicePricing, SwarmStatus, WorkerProfile,
        WorkerStatus, swarm_checksum,
    };
    use bitos_ai_net::nostr::blossom::{BlossomTransport, InMemoryBlossomStore};

    use super::*;

    fn transform_worker(
        worker_id: &str,
        mode: ServiceMode,
        compute_score: f64,
        latency_ms: f64,
    ) -> WorkerProfile {
        let pricing = if mode == ServiceMode::Free {
            ServicePricing::free()
        } else {
            ServicePricing {
                amount_msats: 10,
                unit: PricingUnit::PerRequest,
            }
        };
        WorkerProfile {
            worker_id: worker_id.to_owned(),
            models: Vec::new(),
            quantizations: Vec::new(),
            vram_mb: 0,
            ram_mb: 8_192,
            compute_score,
            latency_ms,
            price_msats_per_1k_tokens: 0,
            payment_rails: vec![PaymentRail::Lightning],
            status: WorkerStatus::Available,
            updated_at_ms: 0,
            reliability_bps: 9_000,
            service_types: vec![SERVICE_FILE_TRANSFORM.to_owned()],
            mode,
            pricing,
            hardware_class: "cpu-x86".to_owned(),
        }
    }

    fn temp_path(label: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "bitos-cli-service-{label}-{}-{nanos}",
            std::process::id()
        ))
    }

    #[test]
    fn cli_data_transform_writes_converted_output_and_reports_hash() {
        let dir = temp_path("transform");
        fs::create_dir_all(&dir).unwrap();
        let input = dir.join("documents.txt");
        fs::write(&input, "<p>Hello &amp; world</p>\nສະບາຍດີ\n").unwrap();
        let output = dir.join("out").join("documents.jsonl");

        run_data_transform(&input, &output, "txt", "jsonl", 512, true).unwrap();

        let bytes = fs::read(&output).unwrap();
        let text = String::from_utf8(bytes.clone()).unwrap();
        assert_eq!(
            text,
            "{\"text\":\"Hello & world\"}\n{\"text\":\"ສະບາຍດີ\"}\n"
        );
        assert_eq!(sha256_hex(&bytes).len(), 64);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn e2e_swarm_splits_document_batch_across_workers_verifies_hashes_and_aggregates() {
        let lines: Vec<String> = (0..4)
            .map(|index| format!("doc-{index:02} ສະບາຍດີ"))
            .collect();
        let line_len = lines[0].chars().count();
        assert!(lines.iter().all(|line| line.chars().count() == line_len));
        let payload = format!("{}\n", lines.join("\n"));

        let mut coordinator = MarketplaceCoordinator::with_defaults();
        coordinator
            .register_worker(transform_worker(
                "worker-pool",
                ServiceMode::Pool,
                30.0,
                120.0,
            ))
            .unwrap();
        coordinator
            .register_worker(transform_worker(
                "worker-free",
                ServiceMode::Free,
                20.0,
                150.0,
            ))
            .unwrap();

        let parent = ParentJob {
            job_id: "file-transform-e2e".to_owned(),
            requester_id: "requester".to_owned(),
            service: SERVICE_FILE_TRANSFORM.to_owned(),
            payload: payload.clone(),
            chunk_count: 2,
            max_budget_msats: 0,
            payment_rail: PaymentRail::Lightning,
            required_model: None,
            verification: ChunkVerification::Checksum,
            chunk_timeout_ms: 1_000,
            created_at_ms: 100,
        };
        let job = coordinator.submit_swarm_job(parent.clone(), 1_000).unwrap();
        assert_eq!(job.chunks.len(), 2);
        assert_eq!(job.chunks[0].input, format!("{}\n{}\n", lines[0], lines[1]));
        assert_eq!(job.chunks[1].input, format!("{}\n{}\n", lines[2], lines[3]));
        let workers: BTreeSet<String> = job
            .chunks
            .iter()
            .filter_map(|chunk| chunk.assigned_worker.clone())
            .collect();
        assert_eq!(
            workers.len(),
            2,
            "document batch should split across two workers: {workers:?}"
        );
        assert!(workers.contains("worker-free"));
        assert!(workers.contains("worker-pool"));

        let executor = CliFileTransformExecutor;
        let params = FileTransformParams {
            from: "txt".to_owned(),
            to: "jsonl".to_owned(),
            chunk_chars: 512,
            clean: false,
        };
        let blossom = InMemoryBlossomStore::new("http://blossom.e2e.test");
        let mut outputs_by_index: Vec<(usize, String, String)> = Vec::new();
        for chunk in &job.chunks {
            let worker_id = chunk
                .assigned_worker
                .clone()
                .expect("chunk should be auto-assigned to a worker");
            let output = executor.transform(chunk.input.as_bytes(), &params).unwrap();
            assert_eq!(output.format, "jsonl");
            assert_eq!(output.chunks.len(), 2);
            for transformed in &output.chunks {
                assert_eq!(transformed.sha256, sha256_hex(transformed.text.as_bytes()));
            }
            assert_eq!(output.output_sha256, sha256_hex(&output.output_bytes));

            // Blossom upload/fetch verifies the content-addressed output hash.
            let descriptor = blossom
                .put_blob(
                    &output.output_sha256,
                    &output.output_bytes,
                    &output.mime_type,
                )
                .unwrap();
            assert_eq!(descriptor.sha256, output.output_sha256);
            let fetched = blossom.get_blob(&output.output_sha256).unwrap();
            assert_eq!(fetched, output.output_bytes);
            assert_eq!(sha256_hex(&fetched), output.output_sha256);

            let output_text = String::from_utf8(output.output_bytes).unwrap();
            let output_sha256 = sha256_hex(output_text.as_bytes());
            assert_eq!(output_sha256, output.output_sha256);
            let progress = coordinator
                .submit_swarm_chunk_output(
                    &parent.job_id,
                    chunk.chunk_index,
                    &worker_id,
                    &output_text,
                    Some(&swarm_checksum(&output_text)),
                    1_100 + chunk.chunk_index as u64,
                )
                .unwrap();
            assert!(progress.chunk_verified);
            outputs_by_index.push((chunk.chunk_index, worker_id, output_sha256));
        }

        let ready = coordinator.swarm_job(&parent.job_id).unwrap();
        assert_eq!(ready.status, SwarmStatus::InProgress);
        assert_eq!(ready.verified_chunks(), 2);
        assert!(ready.all_chunks_verified());
        assert!(
            ready
                .chunks
                .iter()
                .all(|chunk| chunk.verified_checksum.is_some())
        );
        let aggregated = coordinator
            .aggregate_swarm_job::<fn(&str, &str) -> bool>(&parent.job_id, None, 2_000)
            .unwrap();
        let mut expected = String::new();
        for line in &lines {
            expected.push_str("{\"text\":\"");
            expected.push_str(line);
            expected.push_str("\"}\n");
        }
        assert_eq!(aggregated, expected);
        let positions: Vec<usize> = (0..4)
            .map(|index| aggregated.find(&format!("doc-{index:02} ສະບາຍດີ")).unwrap())
            .collect();
        assert!(positions.windows(2).all(|pair| pair[0] < pair[1]));

        let mut seen_hashes = BTreeSet::new();
        for (index, _, digest) in outputs_by_index {
            assert_eq!(digest.len(), 64);
            assert!(seen_hashes.insert(digest), "chunk {index} hash duplicated");
        }
        assert_eq!(seen_hashes.len(), 2);
        let final_job = coordinator.swarm_job(&parent.job_id).unwrap();
        assert_eq!(final_job.status, SwarmStatus::Completed);
        assert_eq!(
            final_job.aggregated_checksum.as_deref(),
            Some(swarm_checksum(&expected).as_str())
        );
    }
}
