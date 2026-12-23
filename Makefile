SHELL := /bin/bash
.DEFAULT_GOAL := help

CARGO ?= cargo
# Use `RELEASE=1` to run targets with the optimized release binary (recommended on Apple Silicon).
RELEASE ?= 0
ifeq ($(RELEASE),1)
BIN ?= target/release/bitos-ai
BUILD_TARGET := build-release
else
BIN ?= target/debug/bitos-ai
BUILD_TARGET := build
endif
CONFIG ?= configs/default.toml
CONFIG_FLAG := --config "$(CONFIG)"

# External HDD work root (MTS-HHD) for builds/outputs; override with EXTERNAL_ROOT=...
EXTERNAL_ROOT ?= /Volumes/MTS-HHD/bitos-ai
EXTERNAL_TARGET ?= $(EXTERNAL_ROOT)/target

# Training pipeline inputs/outputs
DATA_DIR ?= data
CORPUS ?= $(DATA_DIR)/corpus/train.txt
TOKENIZER ?= $(DATA_DIR)/tokenizer.json
TOKENIZER_LAO ?= $(DATA_DIR)/tokenizer_lao.json
SHARDS ?= $(DATA_DIR)/shards
SHARD ?= $(SHARDS)/train.bin
MODEL ?= $(DATA_DIR)/seed.safetensors
HELLO_MODEL ?= $(DATA_DIR)/seed.safetensors
HELLO_MAX_TOKENS ?= 60
QUANTIZED ?= $(DATA_DIR)/nano-q4.btq
ADAPTER ?= $(DATA_DIR)/adapter.btla
NOSTR_OUTPUT ?= $(DATA_DIR)/nostr.bin

# Pipeline options
PRESET ?= nano
STAGE ?= pretrain
VOCAB_SIZE ?= 32000
DATA_LANG ?= en,th,lo
DEDUP ?= minhash
MAX_STEPS ?= 2
LR ?= 3e-4
BATCH_SIZE ?= 1
# 0 disables the full-validation pass (use e.g. 250 to re-enable periodic eval).
EVAL_EVERY_STEPS ?= 0
SUITE ?= ppl
METHOD ?= q4_0
RELAYS ?=
WOT_SEED ?=

# Seed tier pipeline options (`configs/bitos-seed-{mini,small,base}.toml`)
TIER ?= mini
TIER_CONFIG ?= configs/bitos-seed-$(TIER).toml
TIER_WORK_DIR ?= $(DATA_DIR)/seed_tiers/$(TIER)
BENCH_BACKENDS ?= cpu
BENCH_PROMPT_TOKENS ?= 16
BENCH_OUTPUT_TOKENS ?= 8

# Checkpoint provenance/gate/publish options (`scripts/seed_checkpoint.py`)
CHECKPOINT_MODEL ?= $(MODEL)
CHECKPOINT_TOKENIZER ?= $(TOKENIZER_LAO)
CHECKPOINT_MODEL_ID ?= bitos-seed-nano
CHECKPOINT_VERSION ?= 0.1.0
CHECKPOINT_LICENSE ?= Apache-2.0
CHECKPOINT_OUTPUT ?= $(DATA_DIR)/checkpoints/$(CHECKPOINT_MODEL_ID)-$(CHECKPOINT_VERSION).manifest.json
CHECKPOINT_ARGS ?=

# Domain LoRA pipeline options (`scripts/seed_domain_pipeline.py`)
DOMAIN ?= all
DOMAIN_TIER ?= nano
DOMAIN_BASE_MODEL ?= $(MODEL)
DOMAIN_WORK_DIR ?= $(DATA_DIR)/seed_domains/$(DOMAIN_TIER)
DOMAIN_MERGE_DOMAINS ?= garden,farmer
DOMAIN_MERGE_METHOD ?= linear
DOMAIN_ARGS ?=

# Quantized variant release pipeline options (`scripts/seed_quantize_pipeline.py`)
QUANT_MODEL ?= $(MODEL)
QUANT_MODEL_ID ?= bitos-seed-nano
QUANT_TIER ?= nano
QUANT_METHODS ?= all
QUANT_METHOD ?= q4_0
QUANT_WORK_DIR ?= $(DATA_DIR)/seed_quantized/$(QUANT_MODEL_ID)
QUANT_ARGS ?=

# Instruct SFT pipeline options (`scripts/seed_instruct_pipeline.py`)
INSTRUCT_BASE_MODEL ?= $(MODEL)
INSTRUCT_TIER ?= nano
INSTRUCT_MODEL_ID ?= bitos-seed-instruct
INSTRUCT_WORK_DIR ?= $(DATA_DIR)/seed_instruct/$(INSTRUCT_MODEL_ID)
INSTRUCT_ARGS ?=

# THLA Thai+Lao specialization pipeline options (`scripts/seed_thla_pipeline.py`)
THLA_BASE_MODEL ?= $(MODEL)
THLA_TIER ?= nano
THLA_MODEL_ID ?= bitos-seed-thla
THLA_WORK_DIR ?= $(DATA_DIR)/seed_thla/$(THLA_MODEL_ID)
THLA_ARGS ?=

# Seed dataset quality audit options (`scripts/seed_data_audit.py`)
SEED_DATASET_DIR ?= $(DATA_DIR)/bitos_seed/v0.1
SEED_AUDIT_ARGS ?=

# Seed human/native-speaker review kit options (`scripts/seed_review_kit.py`)
REVIEW_WORK_DIR ?= $(DATA_DIR)/seed_review
REVIEW_INPUT ?= $(REVIEW_WORK_DIR)/review.csv
REVIEW_MERGED_DIR ?= $(REVIEW_WORK_DIR)/merged
REVIEW_ARGS ?=

# Dataset release archive/publish options (`scripts/seed_dataset_release.py`)
DATASET_RELEASE_DIR ?= $(DATA_DIR)/seed_dataset_release
DATASET_RELEASE_ID ?= bitoslabs/bitos-seed-dataset
DATASET_RELEASE_ARGS ?=

# SFT/LoRA recipe sweep options (`scripts/seed_sft_experiment.py`)
SFT_EXPERIMENT_BASE_MODEL ?= $(MODEL)
SFT_EXPERIMENT_WORK_DIR ?= $(DATA_DIR)/seed_experiments
SFT_EXPERIMENT_ARGS ?=

# Server / network options
BIND ?= 127.0.0.1:8080
ENDPOINT ?= http://$(BIND)
BLOSSOM_BIND ?= 127.0.0.1:9095
BLOSSOM_DIR ?= $(DATA_DIR)/blossom
CHAT_ARGS ?=
SERVE_ARGS ?=
ARGS ?=

.PHONY: help package-support package-release build build-release build-metal build-edge build-full info check \
	fmt fmt-check clippy test test-backend test-chat test-e2e test-multi-e2e e2e-verify all-features \
	edge-check e2e e2e-local pipeline tokenizer data data-nostr-sync train \
	tier-selftest tier-pipeline tier-bench \
	seed-checkpoint-selftest seed-checkpoint seed-checkpoint-publish \
	seed-domain-selftest seed-domain seed-domain-merge seed-domain-publish \
	seed-quantize-selftest seed-quantize seed-quantize-publish \
	seed-instruct-selftest seed-instruct seed-instruct-publish \
	seed-audit-selftest seed-audit \
	seed-review-selftest seed-review-export seed-review-import \
	seed-thla-selftest seed-thla seed-thla-publish \
	seed-dataset-release-selftest seed-dataset-release seed-dataset-release-publish \
	seed-sft-experiment-selftest seed-sft-experiment \
	bench-m1 eval chat chat-demo chat-model hello hello-lao serve serve-demo chat-remote quantize \
	blossom nostr-dvm hub lora worker agent marketplace p2p cli clean \
	clean-artifacts check-corpus external-info build-ext run

help:
	@echo "BitOS Intelligence — make targets"
	@echo ""
	@echo "Build & verify:"
	@echo "  make build             Build bitos-ai-cli (debug)"
	@echo "  make build-release     Build release binary (SIMD + thin LTO; use RELEASE=1 for targets)"
	@echo "  make build-metal       Release build with Metal + HTTP/WS + Nostr"
	@echo "  make build-edge        Edge/Raspberry Pi feature profile build"
	@echo "  make build-full        Full distributed cluster feature build"
	@echo "  make build-ext         Release build into $(EXTERNAL_TARGET)"
	@echo "  make external-info     Show external HDD ($(EXTERNAL_ROOT)) paths and free space"
	@echo "  make info              Show hardware/features/config/external-storage info"
	@echo "  make fmt               Format workspace"
	@echo "  make fmt-check         Check formatting"
	@echo "  make clippy            Clippy all targets + all features (-D warnings)"
	@echo "  make test              Run workspace tests"
	@echo "  make test-backend      CPU + SIMD backend tests"
	@echo "  make test-chat         Chat unit tests"
	@echo "  make test-e2e          CLI e2e tests"
	@echo "  make test-multi-e2e    Multi-process E2E suite (serve/blossom/chat/marketplace/worker/p2p)"
	@echo "  make e2e-verify        Full E2E harness with JSON telemetry report (docs/E2E_MULTI_DEVICE.md)"
	@echo "  make all-features      cargo check --workspace --all-features"
	@echo "  make edge-check        Raspberry Pi / edge feature-profile check"
	@echo "  make check             Full CI verification suite"
	@echo "  make e2e               Info + e2e tests + chat smoke"
	@echo ""
	@echo "Training data pipeline:"
	@echo "  make tokenizer         Train tokenizer -> $(TOKENIZER)"
	@echo "  make data              Prepare mmap shard -> $(SHARD)"
	@echo "  make data-nostr-sync   Ingest Nostr notes (RELAYS=..., optional WOT_SEED=...)"
	@echo "  make train             Pretrain -> $(MODEL) (RELEASE=1 CONFIG=configs/mac-m1.toml on M1)"
	@echo "  make bench-m1          20-step release benchmark with eval disabled (Mac M1)"
	@echo "  make pipeline          tokenizer + data + train"
	@echo "  make tier-pipeline     Tier tokenizer/data/train/bench pipeline (TIER=mini|small|base)"
	@echo "  make tier-bench        Benchmark tier checkpoint across BENCH_BACKENDS=cpu,metal"
	@echo "  make tier-selftest     Validate tier configs and pipeline math offline"
	@echo "  make seed-checkpoint   Verify hashes + held-out gate + write provenance manifest"
	@echo "  make seed-checkpoint-publish  Publish manifest via Blossom/Nostr (CHECKPOINT_ARGS=...)"
	@echo "  make seed-checkpoint-selftest Validate checkpoint pipeline offline"
	@echo "  make seed-domain       Train/gate per-domain LoRA adapters (DOMAIN=garden,farmer or all)"
	@echo "  make seed-domain-merge Merge domain adapters (DOMAIN_MERGE_METHOD=linear|ties|dare)"
	@echo "  make seed-domain-publish  Publish gated adapters (DOMAIN_ARGS=\"--relays ... --blossom ...\")"
	@echo "  make seed-domain-selftest Validate domain LoRA pipeline offline"
	@echo "  make seed-quantize     Quantize/gate/manifest q8_0,q4_0,q4_k variants (same model ID)"
	@echo "  make seed-quantize-publish  Publish a gated variant manifest (QUANT_METHOD=q4_0 QUANT_ARGS=...)"
	@echo "  make seed-quantize-selftest Validate quantized variants pipeline offline"
	@echo "  make seed-audit        Audit seed dataset schema, hashes, leakage, balance, review status"
	@echo "  make seed-audit-selftest Validate seed data audit offline"
	@echo "  make seed-review-export Export editable review.csv/review.jsonl for human review"
	@echo "  make seed-review-import Import reviewed decisions/edits into split copies"
	@echo "  make seed-review-selftest Validate review kit offline"
	@echo "  make seed-instruct     Run base+identity SFT, gate, and manifest bitos-seed-instruct"
	@echo "  make seed-instruct-publish  Publish the instruct manifest (INSTRUCT_ARGS=--relays ... --blossom ...)"
	@echo "  make seed-instruct-selftest Validate instruct SFT pipeline offline"
	@echo "  make seed-thla         Curate Thai/Lao splits, SFT, gate, manifest bitos-seed-thla"
	@echo "  make seed-thla-publish Publish the THLA manifest (THLA_ARGS=--relays ... --blossom ...)"
	@echo "  make seed-thla-selftest Validate THLA specialization pipeline offline"
	@echo "  make seed-dataset-release  Build deterministic dataset archive + release manifest"
	@echo "  make seed-dataset-release-publish Publish dataset release (DATASET_RELEASE_ARGS=...)"
	@echo "  make seed-dataset-release-selftest Validate dataset release pipeline offline"
	@echo "  make seed-sft-experiment  Sweep SFT/LoRA recipes against the held-out gate"
	@echo "  make seed-sft-experiment-selftest Validate SFT experiment harness offline"
	@echo "  make e2e-local         pipeline + non-interactive chat smoke"
	@echo "  make eval              Evaluate $(MODEL)"
	@echo "  make quantize          Quantize $(MODEL) -> $(QUANTIZED)"
	@echo ""
	@echo "Chat & serve:"
	@echo "  make chat              Interactive local chat (demo model)"
	@echo "  make chat-demo         Alias for make chat"
	@echo "  make chat-model        Interactive local chat with $(MODEL)"
	@echo "  make hello             One-shot chat smoke: sends 'Hello' to $(HELLO_MODEL)"
	@echo "  make hello-lao         One-shot Lao greeting smoke: sends 'ສະບາຍດີ'"
	@echo "  make serve             Start HTTP API server with $(MODEL)"
	@echo "  make serve-demo        Start HTTP API server with demo model"
	@echo "  make chat-remote       Chat against $(ENDPOINT)"
	@echo "  make run ARGS=...      Easy runner script (scripts/run.sh; uses external HDD when mounted)"
	@echo ""
	@echo "All other CLI commands (ARGS is passed to the subcommand):"
	@echo "  make blossom ARGS=...       Blossom BUD-01 blob server (defaults if ARGS empty)"
	@echo "  make nostr-dvm RELAYS=...   Nostr NIP-90 DVM provider"
	@echo "  make hub ARGS=\"...\"         hub publish|search|pull|verify"
	@echo "  make lora ARGS=\"...\"        lora publish|list|pull|fetch|merge"
	@echo "  make worker ARGS=\"...\"      Join compute cluster (LAN/QUIC/Nostr)"
	@echo "  make agent ARGS=\"...\"       AI Agent runtime"
	@echo "  make marketplace ARGS=\"...\" Marketplace API client"
	@echo "  make p2p ARGS=\"...\"         p2p keygen|signal|discover"
	@echo "  make cli ARGS=\"...\"         Run any bitos-ai command directly"
	@echo "  make package-release        Package release tarball into dist/"
	@echo "  make package-support        Write redacted doctor support bundle"
	@echo ""
	@echo "Cleanup:"
	@echo "  make clean             cargo clean"
	@echo "  make clean-artifacts   Remove generated tokenizer/shard/model/btq files"
	@echo ""
	@echo "Examples:"
	@echo "  make pipeline VOCAB_SIZE=32000 MAX_STEPS=5"
	@echo "  make train RELEASE=1 CONFIG=configs/mac-m1.toml MAX_STEPS=100 BATCH_SIZE=8 EVAL_EVERY_STEPS=0"
	@echo "  make bench-m1"
	@echo "  make hub ARGS=\"search --relays wss://relay.example --kind dataset\""
	@echo "  make p2p ARGS=\"keygen --output certs --nodes 2\""
	@echo "  make hello HELLO_MODEL=$(HELLO_MODEL) RELEASE=1"
	@echo "  make build-ext EXTERNAL_ROOT=/Volumes/MTS-HHD/bitos-ai"
	@echo "  make run ARGS=\"hello\"  (or: ./scripts/run.sh hello)"
	@echo "See docs/RUN_AND_TEST.md for full details."

build:
	$(CARGO) build -p bitos-ai-cli

build-release:
	$(CARGO) build --release -p bitos-ai-cli --features "simd"

build-metal:
	$(CARGO) build --release -p bitos-ai-cli --features "metal,http,ws,nostr"

build-edge:
	$(CARGO) build --release -p bitos-ai-cli --no-default-features --features "cpu,simd,q8,q4,lan-mdns,nostr,idle-guard"

build-full:
	$(CARGO) build --release -p bitos-ai-cli --features "cuda,candle,http,ws,nostr,nostr-payments,p2p-quic"

info: $(BUILD_TARGET)
	$(BIN) info

external-info:
	@echo "External root:   $(EXTERNAL_ROOT)"
	@echo "External target: $(EXTERNAL_TARGET)"
	@if [ -d "$(EXTERNAL_ROOT)" ]; then \
		du -sh "$(EXTERNAL_ROOT)" 2>/dev/null || true; \
		df -h "$(EXTERNAL_ROOT)"; \
	else \
		echo "External root not found (is MTS-HHD mounted?)"; \
	fi

build-ext:
	CARGO_TARGET_DIR="$(EXTERNAL_TARGET)" $(CARGO) build --release -p bitos-ai-cli --features "simd"

run:
	./scripts/run.sh $(ARGS)

fmt:
	$(CARGO) fmt --all

fmt-check:
	$(CARGO) fmt --all -- --check

clippy:
	$(CARGO) clippy --workspace --all-targets --all-features -- -D warnings

test:
	$(CARGO) test --workspace

test-backend:
	$(CARGO) test -p bitos-ai-backend --features "cpu,simd"

test-chat:
	$(CARGO) test -p bitos-ai-cli chat

test-e2e:
	$(CARGO) test -p bitos-ai-cli e2e

test-multi-e2e:
	$(CARGO) test -p bitos-ai-cli --test multi_process_e2e

e2e-verify: $(BUILD_TARGET)
	python3 scripts/e2e_verify.py --binary "$(abspath $(BIN))" --report e2e-telemetry-report.json

all-features:
	$(CARGO) check --workspace --all-features

edge-check:
	$(CARGO) check -p bitos-ai-cli --no-default-features --features "cpu,simd,q8,q4,lan-mdns,nostr,idle-guard"

check: fmt-check clippy test test-backend all-features edge-check

check-corpus:
	@test -f "$(CORPUS)" || { echo "Missing corpus: $(CORPUS)"; echo "Add a corpus or pass CORPUS=path/to/corpus.txt"; exit 1; }

tokenizer: $(BUILD_TARGET) check-corpus
	$(BIN) tokenizer train \
		--input "$(CORPUS)" \
		--vocab-size "$(VOCAB_SIZE)" \
		--output "$(TOKENIZER)"

data: $(BUILD_TARGET) tokenizer
	$(BIN) data prepare \
		--input "$(CORPUS)" \
		--output "$(SHARDS)" \
		--tokenizer "$(TOKENIZER)" \
		--lang "$(DATA_LANG)" \
		--dedup "$(DEDUP)"

data-nostr-sync: $(BUILD_TARGET)
	@test -n "$(RELAYS)" || { echo "Pass RELAYS=wss://relay.example"; exit 1; }
	$(BIN) data nostr-sync \
		--relays "$(RELAYS)" \
		$(if $(WOT_SEED),--wot-seed "$(WOT_SEED)",) \
		--output "$(NOSTR_OUTPUT)"

train: $(BUILD_TARGET) data
	$(BIN) $(CONFIG_FLAG) train \
		--stage "$(STAGE)" \
		--preset "$(PRESET)" \
		--data "$(SHARD)" \
		--tokenizer "$(TOKENIZER)" \
		--max-steps "$(MAX_STEPS)" \
		--lr "$(LR)" \
		--batch-size "$(BATCH_SIZE)" \
		--eval-every-steps "$(EVAL_EVERY_STEPS)" \
		--output "$(MODEL)"

bench-m1: build-release
	target/release/bitos-ai --config configs/mac-m1.toml train \
		--stage pretrain \
		--preset "$(PRESET)" \
		--data "$(SHARD)" \
		--tokenizer "$(TOKENIZER)" \
		--max-steps 20 \
		--batch-size 8 \
		--grad-accum-steps 1 \
		--lr "$(LR)" \
		--eval-every-steps 0 \
		--output /tmp/bitos-ai-m1-bench.safetensors

pipeline: tokenizer data train

tier-selftest:
	python3 scripts/seed_tier_pipeline.py --self-test

tier-pipeline: $(BUILD_TARGET)
	python3 scripts/seed_tier_pipeline.py run \
		--tier "$(TIER)" \
		--binary "$(abspath $(BIN))" \
		--work-dir "$(TIER_WORK_DIR)" \
		--tokenizer "$(TOKENIZER_LAO)" \
		--max-steps "$(MAX_STEPS)" \
		--batch-size "$(BATCH_SIZE)" \
		--backends $(BENCH_BACKENDS) \
		--bench-prompt-tokens "$(BENCH_PROMPT_TOKENS)" \
		--bench-output-tokens "$(BENCH_OUTPUT_TOKENS)"

tier-bench: $(BUILD_TARGET)
	python3 scripts/seed_tier_pipeline.py bench \
		--tier "$(TIER)" \
		--binary "$(abspath $(BIN))" \
		--work-dir "$(TIER_WORK_DIR)" \
		--tokenizer "$(TOKENIZER_LAO)" \
		--model "$(TIER_WORK_DIR)/model.safetensors" \
		--backends $(BENCH_BACKENDS) \
		--bench-prompt-tokens "$(BENCH_PROMPT_TOKENS)" \
		--bench-output-tokens "$(BENCH_OUTPUT_TOKENS)"

seed-checkpoint-selftest:
	python3 scripts/seed_checkpoint.py --self-test

seed-checkpoint: $(BUILD_TARGET)
	python3 scripts/seed_checkpoint.py manifest \
		--binary "$(abspath $(BIN))" \
		--weights "$(CHECKPOINT_MODEL)" \
		--tokenizer "$(CHECKPOINT_TOKENIZER)" \
		--model-id "$(CHECKPOINT_MODEL_ID)" \
		--version "$(CHECKPOINT_VERSION)" \
		--license "$(CHECKPOINT_LICENSE)" \
		--output "$(CHECKPOINT_OUTPUT)" \
		$(CHECKPOINT_ARGS)

seed-checkpoint-publish:
	python3 scripts/seed_checkpoint.py publish \
		--binary "$(abspath $(BIN))" \
		--manifest "$(CHECKPOINT_OUTPUT)" \
		$(CHECKPOINT_ARGS)

seed-domain-selftest:
	python3 scripts/seed_domain_pipeline.py --self-test

seed-domain: $(BUILD_TARGET)
	python3 scripts/seed_domain_pipeline.py run \
		--binary "$(abspath $(BIN))" \
		--tier "$(DOMAIN_TIER)" \
		--base-model "$(DOMAIN_BASE_MODEL)" \
		--tokenizer "$(TOKENIZER_LAO)" \
		--domains "$(DOMAIN)" \
		--work-dir "$(DOMAIN_WORK_DIR)" \
		$(DOMAIN_ARGS)

seed-domain-merge: $(BUILD_TARGET)
	python3 scripts/seed_domain_pipeline.py merge \
		--binary "$(abspath $(BIN))" \
		--tier "$(DOMAIN_TIER)" \
		--base-model "$(DOMAIN_BASE_MODEL)" \
		--tokenizer "$(TOKENIZER_LAO)" \
		--domains "$(DOMAIN_MERGE_DOMAINS)" \
		--method "$(DOMAIN_MERGE_METHOD)" \
		--work-dir "$(DOMAIN_WORK_DIR)" \
		$(DOMAIN_ARGS)

seed-domain-publish:
	python3 scripts/seed_domain_pipeline.py publish \
		--binary "$(abspath $(BIN))" \
		--report "$(DOMAIN_WORK_DIR)/report.json" \
		$(DOMAIN_ARGS)

seed-quantize-selftest:
	python3 scripts/seed_quantize_pipeline.py --self-test

seed-quantize: $(BUILD_TARGET)
	python3 scripts/seed_quantize_pipeline.py run \
		--binary "$(abspath $(BIN))" \
		--weights "$(QUANT_MODEL)" \
		--tokenizer "$(TOKENIZER_LAO)" \
		--model-id "$(QUANT_MODEL_ID)" \
		--tier "$(QUANT_TIER)" \
		--methods "$(QUANT_METHODS)" \
		--work-dir "$(QUANT_WORK_DIR)" \
		$(QUANT_ARGS)

seed-quantize-publish:
	python3 scripts/seed_checkpoint.py publish \
		--binary "$(abspath $(BIN))" \
		--manifest "$(QUANT_WORK_DIR)/$(QUANT_METHOD)/manifest.json" \
		$(QUANT_ARGS)

seed-instruct-selftest:
	python3 scripts/seed_instruct_pipeline.py --self-test

seed-instruct: $(BUILD_TARGET)
	python3 scripts/seed_instruct_pipeline.py run \
		--binary "$(abspath $(BIN))" \
		--base-model "$(INSTRUCT_BASE_MODEL)" \
		--tier "$(INSTRUCT_TIER)" \
		--model-id "$(INSTRUCT_MODEL_ID)" \
		--tokenizer "$(TOKENIZER_LAO)" \
		--work-dir "$(INSTRUCT_WORK_DIR)" \
		$(INSTRUCT_ARGS)

seed-audit-selftest:
	python3 scripts/seed_data_audit.py --self-test

seed-audit:
	python3 scripts/seed_data_audit.py --dataset "$(SEED_DATASET_DIR)" $(SEED_AUDIT_ARGS)

seed-review-selftest:
	python3 scripts/seed_review_kit.py --self-test

seed-review-export:
	python3 scripts/seed_review_kit.py export \
		--dataset "$(SEED_DATASET_DIR)" \
		--output-dir "$(REVIEW_WORK_DIR)" \
		$(REVIEW_ARGS)

seed-review-import:
	python3 scripts/seed_review_kit.py import \
		--dataset "$(SEED_DATASET_DIR)" \
		--input "$(REVIEW_INPUT)" \
		--output-dir "$(REVIEW_MERGED_DIR)" \
		$(REVIEW_ARGS)

seed-instruct-publish:
	python3 scripts/seed_checkpoint.py publish \
		--binary "$(abspath $(BIN))" \
		--manifest "$(INSTRUCT_WORK_DIR)/manifest.json" \
		$(INSTRUCT_ARGS)

seed-thla-selftest:
	python3 scripts/seed_thla_pipeline.py --self-test

seed-thla: $(BUILD_TARGET)
	python3 scripts/seed_thla_pipeline.py run \
		--binary "$(abspath $(BIN))" \
		--base-model "$(THLA_BASE_MODEL)" \
		--tier "$(THLA_TIER)" \
		--model-id "$(THLA_MODEL_ID)" \
		--tokenizer "$(TOKENIZER_LAO)" \
		--work-dir "$(THLA_WORK_DIR)" \
		$(THLA_ARGS)

seed-thla-publish:
	python3 scripts/seed_checkpoint.py publish \
		--binary "$(abspath $(BIN))" \
		--manifest "$(THLA_WORK_DIR)/manifest.json" \
		$(THLA_ARGS)

seed-dataset-release-selftest:
	python3 scripts/seed_dataset_release.py --self-test

seed-dataset-release:
	python3 scripts/seed_dataset_release.py build \
		--dataset "$(SEED_DATASET_DIR)" \
		--output-dir "$(DATASET_RELEASE_DIR)" \
		--id "$(DATASET_RELEASE_ID)" \
		--binary "$(abspath $(BIN))" \
		$(DATASET_RELEASE_ARGS)

seed-dataset-release-publish:
	python3 scripts/seed_dataset_release.py publish \
		--manifest "$(DATASET_RELEASE_DIR)/release-manifest.json" \
		--binary "$(abspath $(BIN))" \
		$(DATASET_RELEASE_ARGS)

seed-sft-experiment-selftest:
	python3 scripts/seed_sft_experiment.py --self-test

seed-sft-experiment: $(BUILD_TARGET)
	python3 scripts/seed_sft_experiment.py run \
		--binary "$(abspath $(BIN))" \
		--base-model "$(SFT_EXPERIMENT_BASE_MODEL)" \
		--tokenizer "$(TOKENIZER_LAO)" \
		--work-dir "$(SFT_EXPERIMENT_WORK_DIR)" \
		$(SFT_EXPERIMENT_ARGS)

e2e: info test-e2e
	@printf '/help\n/model\n/exit\n' | $(BIN) chat --mode local

e2e-local: pipeline
	@printf '/help\n/model\n/exit\n' | $(BIN) chat --mode local --model "$(MODEL)" --tokenizer "$(TOKENIZER)"
	@echo "Local smoke complete: $(MODEL)"

eval: $(BUILD_TARGET)
	$(BIN) eval \
		--model "$(MODEL)" \
		--tokenizer "$(TOKENIZER)" \
		--suite "$(SUITE)"

chat: $(BUILD_TARGET)
	$(BIN) chat --mode local $(CHAT_ARGS)

chat-demo: chat

chat-model: $(BUILD_TARGET)
	$(BIN) chat --mode local --model "$(MODEL)" --tokenizer "$(TOKENIZER)" $(CHAT_ARGS)

hello: $(BUILD_TARGET)
	@printf 'Hello\n/exit\n' | $(BIN) $(CONFIG_FLAG) chat --mode local \
		--model "$(HELLO_MODEL)" --tokenizer "$(TOKENIZER_LAO)" \
		--max-tokens "$(HELLO_MAX_TOKENS)"

hello-lao: $(BUILD_TARGET)
	@printf 'ສະບາຍດີ\n/exit\n' | $(BIN) $(CONFIG_FLAG) chat --mode local \
		--model "$(HELLO_MODEL)" --tokenizer "$(TOKENIZER_LAO)" \
		--max-tokens "$(HELLO_MAX_TOKENS)"

serve: $(BUILD_TARGET)
	$(BIN) serve --bind "$(BIND)" --model "$(MODEL)" --tokenizer "$(TOKENIZER)" $(SERVE_ARGS)

serve-demo: $(BUILD_TARGET)
	$(BIN) serve --bind "$(BIND)" $(SERVE_ARGS)

chat-remote: $(BUILD_TARGET)
	$(BIN) chat --mode remote --endpoint "$(ENDPOINT)" $(CHAT_ARGS)

quantize: $(BUILD_TARGET)
	$(BIN) quantize \
		--input "$(MODEL)" \
		--output "$(QUANTIZED)" \
		--method "$(METHOD)"

blossom: $(BUILD_TARGET)
	$(BIN) blossom $(if $(ARGS),$(ARGS),--bind "$(BLOSSOM_BIND)" --data-dir "$(BLOSSOM_DIR)")

nostr-dvm: $(BUILD_TARGET)
	@test -n "$(RELAYS)" || { echo "Pass RELAYS=wss://relay.example"; exit 1; }
	$(BIN) nostr dvm --relays "$(RELAYS)" --model "$(MODEL)" $(ARGS)

hub: $(BUILD_TARGET)
	$(BIN) hub $(ARGS)

lora: $(BUILD_TARGET)
	$(BIN) lora $(ARGS)

worker: $(BUILD_TARGET)
	$(BIN) worker $(ARGS)

agent: $(BUILD_TARGET)
	$(BIN) agent $(ARGS)

marketplace: $(BUILD_TARGET)
	$(BIN) marketplace $(ARGS)

p2p: $(BUILD_TARGET)
	$(BIN) p2p $(ARGS)

package-support: $(BUILD_TARGET)
	$(BIN) doctor --bundle $(ARGS)

package-release:
	TARGET="$(shell rustc -vV | awk '/^host:/ {print $$2}')" OUT_DIR=dist scripts/package-release.sh

cli: $(BUILD_TARGET)
	$(BIN) $(ARGS)

clean:
	$(CARGO) clean

clean-artifacts:
	rm -f "$(TOKENIZER)" "$(MODEL)" "$(QUANTIZED)" "$(SHARD)"
