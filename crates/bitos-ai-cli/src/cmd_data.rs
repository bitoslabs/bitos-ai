//! `bitos-ai data prepare` command: ingest, clean, deduplicate, and shard text corpora.

use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use bitos_ai_data::{
    DEFAULT_CODE_AND_DOC_EXTENSIONS, DedupStats, Deduplicator, DirStream, JsonlStream, Language,
    QualityFilterConfig, ShardMeta, ShardWriter, TextCleaner, TxtStream,
};
#[cfg(feature = "parquet")]
use bitos_ai_data::{parquet_files_in_dir, read_parquet_documents};
use bitos_ai_tokenizer::{
    BpeTokenizer, ByteLevelTokenizer, SpecialTokenLookup, SpecialTokens, Tokenizer,
};

/// Prepare a cleaned, deduplicated, tokenized `.bin` shard from `input`.
pub fn run_data_prepare(
    input: &Path,
    output: &Path,
    tokenizer: Option<&Path>,
    lang: &str,
    dedup: &str,
) -> Result<()> {
    let docs = read_documents(input)?;
    let raw_docs = docs.len();

    let allowed_languages = parse_languages(lang)?;
    let text_cleaner = TextCleaner::new(QualityFilterConfig {
        allowed_languages,
        ..QualityFilterConfig::default()
    });
    let (cleaned_docs, cleaning_stats) = text_cleaner.clean_corpus(docs);
    let cleaned_count = cleaned_docs.len();

    let (kept_docs, dedup_stats) = match parse_dedup(dedup)? {
        None => (cleaned_docs, DedupStats::default()),
        Some(threshold) => {
            let mut deduplicator = Deduplicator::new(threshold);
            deduplicator.deduplicate(cleaned_docs)
        }
    };

    if kept_docs.is_empty() {
        bail!(
            "no documents remained after cleaning and deduplication (raw={raw_docs}, cleaned={cleaned_count})"
        );
    }

    let shard_path = resolve_shard_path(output)?;
    if let Some(parent) = shard_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create output directory {}", parent.display()))?;
    }

    let provenance = format!(
        "source={};lang={};dedup={};license=unknown",
        input.display(),
        lang,
        dedup
    );

    let meta = if let Some(path) = tokenizer {
        let tok = BpeTokenizer::load_json(path)
            .with_context(|| format!("failed to load tokenizer {}", path.display()))?;
        write_shard(&shard_path, &provenance, &tok, &kept_docs)?
    } else {
        let tok = ByteLevelTokenizer::new();
        write_shard(&shard_path, &provenance, &tok, &kept_docs)?
    };

    println!("Shard: {}", shard_path.display());
    println!("Tokens: {}", meta.token_count);
    println!("SHA-256: {}", meta.sha256_hex);
    println!("Documents: raw={raw_docs}, cleaned={cleaned_count}");
    println!(
        "Cleaning: kept={}, dropped_length={}, dropped_low_alpha={}, dropped_language={}",
        cleaning_stats.kept,
        cleaning_stats.dropped_length,
        cleaning_stats.dropped_low_alpha,
        cleaning_stats.dropped_language
    );
    let dedup_kept = if dedup_stats.kept == 0 {
        kept_docs.len()
    } else {
        dedup_stats.kept
    };
    println!(
        "Dedup: exact_duplicates={}, near_duplicates={}, kept={}",
        dedup_stats.exact_duplicates, dedup_stats.near_duplicates, dedup_kept
    );
    Ok(())
}

fn read_documents(input: &Path) -> Result<Vec<String>> {
    let column = parquet_column_from_env();
    read_documents_with_parquet_column(input, column.as_deref())
}

fn parquet_column_from_env() -> Option<String> {
    #[cfg(feature = "parquet")]
    {
        std::env::var("BITOS_AI_PARQUET_COLUMN")
            .ok()
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty())
    }
    #[cfg(not(feature = "parquet"))]
    {
        None
    }
}

fn read_documents_with_parquet_column(
    input: &Path,
    parquet_column: Option<&str>,
) -> Result<Vec<String>> {
    if !input.exists() {
        bail!("input path does not exist: {}", input.display());
    }

    let records: Vec<String> = if input.is_dir() {
        let docs: Vec<String> = DirStream::open(input, DEFAULT_CODE_AND_DOC_EXTENSIONS)
            .with_context(|| format!("failed to open directory {}", input.display()))?
            .map(|record| {
                record
                    .map(|r| r.text)
                    .with_context(|| format!("failed to read corpus from {}", input.display()))
            })
            .collect::<Result<_>>()?;
        #[cfg(feature = "parquet")]
        let docs = {
            let mut docs = docs;
            let parquet_files = parquet_files_in_dir(input).with_context(|| {
                format!(
                    "failed to scan directory {} for Parquet files",
                    input.display()
                )
            })?;
            for path in parquet_files {
                let parquet_docs =
                    read_parquet_documents(&path, parquet_column).with_context(|| {
                        format!("failed to read Parquet corpus from {}", path.display())
                    })?;
                docs.extend(parquet_docs);
            }
            docs
        };
        #[cfg(not(feature = "parquet"))]
        let _ = parquet_column;
        docs
    } else {
        let ext = input
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase);
        match ext.as_deref() {
            Some("parquet") => {
                #[cfg(feature = "parquet")]
                {
                    read_parquet_documents(input, parquet_column).with_context(|| {
                        format!("failed to read Parquet corpus from {}", input.display())
                    })?
                }
                #[cfg(not(feature = "parquet"))]
                {
                    let _ = parquet_column;
                    bail!(
                        "Parquet input requires rebuilding `bitos-ai` with `--features parquet`: {}",
                        input.display()
                    );
                }
            }
            Some("jsonl" | "json") => {
                let field = detect_jsonl_field(input)?;
                JsonlStream::open(input, field)
                    .with_context(|| format!("failed to open {}", input.display()))?
                    .map(|record| {
                        record.map(|r| r.text).with_context(|| {
                            format!("failed to read line from {}", input.display())
                        })
                    })
                    .collect::<Result<_>>()?
            }
            _ => TxtStream::open(input)
                .with_context(|| format!("failed to open {}", input.display()))?
                .map(|record| {
                    record
                        .map(|r| r.text)
                        .with_context(|| format!("failed to read line from {}", input.display()))
                })
                .collect::<Result<_>>()?,
        }
    };

    if records.is_empty() {
        bail!("input {} yielded no documents", input.display());
    }
    Ok(records)
}

fn detect_jsonl_field(input: &Path) -> Result<String> {
    let file = File::open(input).with_context(|| format!("failed to open {}", input.display()))?;
    let mut reader = BufReader::new(file);
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .with_context(|| format!("failed to read {}", input.display()))?;
        if n == 0 {
            return Ok("text".to_owned());
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let value: serde_json::Value = serde_json::from_str(trimmed)
            .with_context(|| format!("invalid JSON in {}", input.display()))?;
        if value
            .get("text")
            .and_then(serde_json::Value::as_str)
            .is_some()
        {
            return Ok("text".to_owned());
        }
        if value
            .get("content")
            .and_then(serde_json::Value::as_str)
            .is_some()
        {
            return Ok("content".to_owned());
        }
        return Ok("text".to_owned());
    }
}

fn parse_languages(lang: &str) -> Result<Vec<Language>> {
    let mut languages = Vec::new();
    for raw in lang.split(',') {
        let code = raw.trim().to_ascii_lowercase();
        if code.is_empty() {
            continue;
        }
        let language = match code.as_str() {
            "en" => Language::English,
            "th" => Language::Thai,
            "lo" => Language::Lao,
            "mixed" => Language::Mixed,
            "other" => Language::Other,
            other => bail!("unknown language code `{other}`"),
        };
        if !languages.contains(&language) {
            languages.push(language);
        }
    }
    if languages.is_empty() {
        Ok(QualityFilterConfig::default().allowed_languages)
    } else {
        Ok(languages)
    }
}

fn parse_dedup(dedup: &str) -> Result<Option<f32>> {
    let normalized = dedup.trim().to_ascii_lowercase();
    match normalized.as_str() {
        "none" | "off" => return Ok(None),
        "minhash" | "on" => return Ok(Some(0.85)),
        _ => {}
    }
    let threshold_str = normalized
        .strip_prefix("minhash:")
        .or_else(|| normalized.strip_prefix("dedup:"))
        .unwrap_or(&normalized)
        .trim();
    let threshold: f32 = threshold_str
        .parse()
        .with_context(|| format!("invalid dedup mode or threshold `{dedup}`"))?;
    if !threshold.is_finite() || threshold <= 0.0 || threshold > 1.0 {
        bail!("dedup threshold must be in (0, 1], got {threshold}");
    }
    Ok(Some(threshold))
}

fn resolve_shard_path(output: &Path) -> Result<PathBuf> {
    let is_bin = output
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("bin"));
    if is_bin {
        Ok(output.to_path_buf())
    } else {
        fs::create_dir_all(output)
            .with_context(|| format!("failed to create output directory {}", output.display()))?;
        Ok(output.join("train.bin"))
    }
}

fn write_shard<T>(
    shard_path: &Path,
    provenance: &str,
    tokenizer: &T,
    docs: &[String],
) -> Result<ShardMeta>
where
    T: Tokenizer + SpecialTokenLookup,
{
    let eos_id = tokenizer.lookup_special_token(SpecialTokens::EOS);
    ShardWriter::write_from_docs(
        shard_path,
        provenance,
        tokenizer,
        docs.iter().map(String::as_str),
        eos_id,
    )
    .with_context(|| format!("failed to write shard {}", shard_path.display()))
}

#[cfg(test)]
mod tests {
    use std::time::{SystemTime, UNIX_EPOCH};

    use bitos_ai_data::MmapShard;
    #[cfg(feature = "parquet")]
    use bitos_ai_data::{
        ParquetCompression, write_dictionary_text_parquet, write_optional_text_parquet,
        write_optional_text_parquet_v2, write_text_parquet_v2, write_text_parquet_with_compression,
        write_uncompressed_text_parquet,
    };

    use super::*;

    #[cfg(feature = "parquet")]
    const PARQUET_ROW_ONE: &str =
        "BitOS Intelligence builds open local-first Rust AI infrastructure.";
    #[cfg(feature = "parquet")]
    const PARQUET_ROW_TWO: &str = "Distributed compute over Nostr and QUIC enables edge inference.";
    #[cfg(feature = "parquet")]
    const PARQUET_ROW_THREE: &str =
        "BitOS Intelligence cleans, deduplicates, and shards multilingual corpora.";

    fn temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "bitos-cli-data-{}-{}-{}",
            label,
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_sample_txt(dir: &Path) -> PathBuf {
        let input = dir.join("corpus.txt");
        let content = concat!(
            "BitOS Intelligence builds open local-first Rust AI infrastructure.\n",
            "BitOS Intelligence builds open local-first Rust AI infrastructure.\n",
            "The decentralized network uses Nostr and QUIC for remote compute.\n",
        );
        fs::write(&input, content).unwrap();
        input
    }

    #[test]
    fn prepares_shard_with_dedup_off_and_provenance() {
        let dir = temp_dir("off");
        let input = write_sample_txt(&dir);
        let out_dir = dir.join("out");

        run_data_prepare(&input, &out_dir, None, "en", "off").unwrap();

        let shard_path = out_dir.join("train.bin");
        assert!(shard_path.exists());
        let shard = MmapShard::open(&shard_path, true).unwrap();
        assert!(shard.meta().token_count > 0);
        let prov = &shard.meta().provenance;
        assert!(prov.contains(&format!("source={};", input.display())));
        assert!(prov.contains("lang=en;"));
        assert!(prov.contains("dedup=off;"));
        assert!(prov.contains("license=unknown"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn minhash_dedup_reduces_token_count_and_removes_exact_duplicate() {
        let dir = temp_dir("dedup");
        let input = write_sample_txt(&dir);
        let off_dir = dir.join("off");
        let dedup_dir = dir.join("dedup");

        run_data_prepare(&input, &off_dir, None, "en", "off").unwrap();
        run_data_prepare(&input, &dedup_dir, None, "en", "minhash").unwrap();

        let off_shard = MmapShard::open(&off_dir.join("train.bin"), true).unwrap();
        let dedup_shard = MmapShard::open(&dedup_dir.join("train.bin"), true).unwrap();
        assert!(dedup_shard.meta().token_count > 0);
        assert!(dedup_shard.meta().token_count < off_shard.meta().token_count);
        assert!(dedup_shard.meta().provenance.contains("dedup=minhash;"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn minhash_threshold_override_is_used_and_recorded_in_provenance() {
        let dir = temp_dir("dedup-threshold");
        let input = write_sample_txt(&dir);
        let out_dir = dir.join("out");

        run_data_prepare(&input, &out_dir, None, "en", "minhash:0.7").unwrap();

        let shard_path = out_dir.join("train.bin");
        assert!(shard_path.exists());
        let shard = MmapShard::open(&shard_path, true).unwrap();
        assert!(shard.meta().token_count > 0);
        assert!(shard.meta().provenance.contains("dedup=minhash:0.7;"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bin_output_extension_writes_exactly_there() {
        let dir = temp_dir("bin");
        let input = write_sample_txt(&dir);
        let out_file = dir.join("custom").join("tokens.bin");

        run_data_prepare(&input, &out_file, None, "en", "off").unwrap();

        assert!(out_file.exists());
        let shard = MmapShard::open(&out_file, true).unwrap();
        assert!(shard.meta().token_count > 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn thai_language_filter_rejects_english_corpus_and_unknown_lang_errors() {
        let dir = temp_dir("lang");
        let input = write_sample_txt(&dir);

        let err = run_data_prepare(&input, &dir.join("th-out"), None, "th", "off")
            .err()
            .unwrap();
        assert!(err.to_string().contains("no documents"));

        let err = run_data_prepare(&input, &dir.join("bad-out"), None, "xx", "off")
            .err()
            .unwrap();
        assert!(err.to_string().contains("xx"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_and_empty_inputs_error() {
        let dir = temp_dir("errors");
        let missing = dir.join("does-not-exist.txt");
        assert!(run_data_prepare(&missing, &dir.join("out1"), None, "en", "off").is_err());

        let empty = dir.join("empty.txt");
        fs::write(&empty, "   \n\n").unwrap();
        assert!(run_data_prepare(&empty, &dir.join("out2"), None, "en", "off").is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn jsonl_text_field_and_content_fallback_work() {
        let dir = temp_dir("jsonl");
        let input = dir.join("corpus.jsonl");
        fs::write(
            &input,
            concat!(
                "{\"text\":\"BitOS Intelligence builds open local-first Rust AI infrastructure.\"}\n",
                "{\"text\":\"Distributed compute over Nostr and QUIC enables edge inference.\"}\n",
            ),
        )
        .unwrap();
        let out_dir = dir.join("out");
        run_data_prepare(&input, &out_dir, None, "en", "off").unwrap();
        assert!(out_dir.join("train.bin").exists());

        let content_input = dir.join("content.jsonl");
        fs::write(
            &content_input,
            "{\"content\":\"BitOS Intelligence builds open local-first Rust AI infrastructure.\"}\n",
        )
        .unwrap();
        let content_out = dir.join("content-out");
        run_data_prepare(&content_input, &content_out, None, "en", "off").unwrap();
        assert!(content_out.join("train.bin").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "parquet")]
    #[test]
    fn parquet_single_file_explicit_column_and_prepare_shard() {
        let dir = temp_dir("parquet-single");
        let input = dir.join("corpus.parquet");
        write_uncompressed_text_parquet(&input, "text", &[PARQUET_ROW_ONE, PARQUET_ROW_TWO])
            .unwrap();

        let auto = read_documents_with_parquet_column(&input, None).unwrap();
        assert_eq!(
            auto,
            vec![PARQUET_ROW_ONE.to_owned(), PARQUET_ROW_TWO.to_owned()]
        );
        let explicit = read_documents_with_parquet_column(&input, Some("text")).unwrap();
        assert_eq!(explicit, auto);

        let err = read_documents_with_parquet_column(&input, Some("missing"))
            .err()
            .unwrap();
        let message = format!("{err:#}");
        assert!(message.contains("missing"), "{message}");
        assert!(message.contains("not found"), "{message}");

        let out_dir = dir.join("out");
        run_data_prepare(&input, &out_dir, None, "en", "off").unwrap();
        let shard_path = out_dir.join("train.bin");
        assert!(shard_path.exists());
        let shard = MmapShard::open(&shard_path, true).unwrap();
        assert!(shard.meta().token_count > 0);
        assert!(
            shard
                .meta()
                .provenance
                .contains(&format!("source={};", input.display()))
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "parquet")]
    #[test]
    fn parquet_compressed_snappy_and_gzip_files_prepare_shard() {
        let dir = temp_dir("parquet-compressed");
        for (label, compression) in [
            ("snappy", ParquetCompression::Snappy),
            ("gzip", ParquetCompression::Gzip),
        ] {
            let input = dir.join(format!("{label}.parquet"));
            write_text_parquet_with_compression(
                &input,
                "text",
                &[PARQUET_ROW_ONE, PARQUET_ROW_TWO],
                compression,
            )
            .unwrap();

            let auto = read_documents_with_parquet_column(&input, None).unwrap();
            assert_eq!(
                auto,
                vec![PARQUET_ROW_ONE.to_owned(), PARQUET_ROW_TWO.to_owned()]
            );
            let explicit = read_documents_with_parquet_column(&input, Some("text")).unwrap();
            assert_eq!(explicit, auto);

            let out_dir = dir.join(format!("out-{label}"));
            run_data_prepare(&input, &out_dir, None, "en", "off").unwrap();
            let shard = MmapShard::open(&out_dir.join("train.bin"), true).unwrap();
            assert!(shard.meta().token_count > 0);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "parquet")]
    #[test]
    fn parquet_dictionary_encoded_file_prepares_shard() {
        let dir = temp_dir("parquet-dict");
        let input = dir.join("dict.parquet");
        let rows = [PARQUET_ROW_ONE, PARQUET_ROW_TWO, PARQUET_ROW_ONE];
        write_dictionary_text_parquet(&input, "text", &rows).unwrap();

        let auto = read_documents_with_parquet_column(&input, None).unwrap();
        assert_eq!(
            auto,
            vec![
                PARQUET_ROW_ONE.to_owned(),
                PARQUET_ROW_TWO.to_owned(),
                PARQUET_ROW_ONE.to_owned(),
            ]
        );
        let explicit = read_documents_with_parquet_column(&input, Some("text")).unwrap();
        assert_eq!(explicit, auto);

        let out_dir = dir.join("out");
        run_data_prepare(&input, &out_dir, None, "en", "off").unwrap();
        let shard = MmapShard::open(&out_dir.join("train.bin"), true).unwrap();
        assert!(shard.meta().token_count > 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "parquet")]
    #[test]
    fn parquet_optional_text_with_nulls_prepares_shard() {
        let dir = temp_dir("parquet-optional");
        let input = dir.join("optional.parquet");
        let rows = [
            Some(PARQUET_ROW_ONE),
            None,
            Some(PARQUET_ROW_TWO),
            None,
            Some(PARQUET_ROW_THREE),
        ];
        write_optional_text_parquet(&input, "text", &rows).unwrap();

        let expected = vec![
            PARQUET_ROW_ONE.to_owned(),
            PARQUET_ROW_TWO.to_owned(),
            PARQUET_ROW_THREE.to_owned(),
        ];
        let auto = read_documents_with_parquet_column(&input, None).unwrap();
        assert_eq!(auto, expected);
        let explicit = read_documents_with_parquet_column(&input, Some("text")).unwrap();
        assert_eq!(explicit, auto);

        let out_dir = dir.join("out");
        run_data_prepare(&input, &out_dir, None, "en", "off").unwrap();
        let shard = MmapShard::open(&out_dir.join("train.bin"), true).unwrap();
        assert!(shard.meta().token_count > 0);
        assert!(
            shard
                .meta()
                .provenance
                .contains(&format!("source={};", input.display()))
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "parquet")]
    #[test]
    fn parquet_data_page_v2_files_prepare_shard() {
        let dir = temp_dir("parquet-v2");
        let required = dir.join("required.parquet");
        write_text_parquet_v2(
            &required,
            "text",
            &[PARQUET_ROW_ONE, PARQUET_ROW_TWO],
            ParquetCompression::Snappy,
        )
        .unwrap();
        assert_eq!(
            read_documents_with_parquet_column(&required, None).unwrap(),
            vec![PARQUET_ROW_ONE.to_owned(), PARQUET_ROW_TWO.to_owned()]
        );
        let required_out = dir.join("out-required");
        run_data_prepare(&required, &required_out, None, "en", "off").unwrap();
        let shard = MmapShard::open(&required_out.join("train.bin"), true).unwrap();
        assert!(shard.meta().token_count > 0);

        let optional = dir.join("optional.parquet");
        let rows = [
            Some(PARQUET_ROW_ONE),
            None,
            Some(PARQUET_ROW_TWO),
            None,
            Some(PARQUET_ROW_THREE),
        ];
        write_optional_text_parquet_v2(&optional, "text", &rows, ParquetCompression::Gzip).unwrap();
        let expected = vec![
            PARQUET_ROW_ONE.to_owned(),
            PARQUET_ROW_TWO.to_owned(),
            PARQUET_ROW_THREE.to_owned(),
        ];
        let auto = read_documents_with_parquet_column(&optional, None).unwrap();
        assert_eq!(auto, expected);
        let explicit = read_documents_with_parquet_column(&optional, Some("text")).unwrap();
        assert_eq!(explicit, expected);
        let optional_out = dir.join("out-optional");
        run_data_prepare(&optional, &optional_out, None, "en", "off").unwrap();
        let shard = MmapShard::open(&optional_out.join("train.bin"), true).unwrap();
        assert!(shard.meta().token_count > 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "parquet")]
    #[test]
    fn parquet_directory_combines_txt_and_parquet_and_works_alone() {
        let dir = temp_dir("parquet-dir");
        let input = dir.join("corpus");
        fs::create_dir_all(input.join("nested")).unwrap();
        fs::create_dir_all(input.join(".git")).unwrap();
        fs::write(input.join("a.txt"), format!("{PARQUET_ROW_ONE}\n")).unwrap();
        write_uncompressed_text_parquet(
            &input.join("nested").join("first.parquet"),
            "text",
            &[PARQUET_ROW_TWO],
        )
        .unwrap();
        write_uncompressed_text_parquet(&input.join("z.parquet"), "body", &[PARQUET_ROW_THREE])
            .unwrap();
        fs::write(
            input.join(".git").join("ignored.parquet"),
            b"not a parquet file",
        )
        .unwrap();

        let docs = read_documents_with_parquet_column(&input, None).unwrap();
        assert_eq!(
            docs,
            vec![
                format!("{PARQUET_ROW_ONE}\n"),
                PARQUET_ROW_TWO.to_owned(),
                PARQUET_ROW_THREE.to_owned(),
            ]
        );
        let docs_again = read_documents_with_parquet_column(&input, None).unwrap();
        assert_eq!(docs_again, docs);

        let mixed_out = dir.join("mixed-out");
        run_data_prepare(&input, &mixed_out, None, "en", "off").unwrap();
        assert!(mixed_out.join("train.bin").exists());

        let only = dir.join("only-parquet");
        fs::create_dir_all(only.join("nested")).unwrap();
        write_uncompressed_text_parquet(
            &only.join("nested").join("a.parquet"),
            "content",
            &[PARQUET_ROW_ONE, PARQUET_ROW_TWO],
        )
        .unwrap();
        let only_docs = read_documents_with_parquet_column(&only, None).unwrap();
        assert_eq!(
            only_docs,
            vec![PARQUET_ROW_ONE.to_owned(), PARQUET_ROW_TWO.to_owned()]
        );
        let only_out = dir.join("only-out");
        run_data_prepare(&only, &only_out, None, "en", "off").unwrap();
        let shard = MmapShard::open(&only_out.join("train.bin"), true).unwrap();
        assert!(shard.meta().token_count > 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "parquet")]
    #[test]
    fn parquet_malformed_and_missing_inputs_error_with_path() {
        let dir = temp_dir("parquet-errors");
        let bad = dir.join("bad.parquet");
        fs::write(&bad, b"PAR1not-a-valid-parquet").unwrap();
        let err = read_documents_with_parquet_column(&bad, None)
            .err()
            .unwrap();
        let message = format!("{err:#}");
        assert!(message.contains("bad.parquet"), "{message}");

        let missing = dir.join("missing.parquet");
        let err = read_documents_with_parquet_column(&missing, None)
            .err()
            .unwrap();
        let message = format!("{err:#}");
        assert!(message.contains("missing.parquet"), "{message}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(not(feature = "parquet"))]
    #[test]
    fn parquet_input_without_feature_reports_rebuild_hint() {
        let dir = temp_dir("parquet-off");
        let input = dir.join("corpus.parquet");
        fs::write(&input, b"placeholder").unwrap();

        let err = read_documents_with_parquet_column(&input, None)
            .err()
            .unwrap();
        let message = format!("{err:#}");
        assert!(
            message
                .contains("Parquet input requires rebuilding `bitos-ai` with `--features parquet`"),
            "{message}"
        );
        assert!(message.contains("corpus.parquet"), "{message}");
        assert!(run_data_prepare(&input, &dir.join("out"), None, "en", "off").is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
