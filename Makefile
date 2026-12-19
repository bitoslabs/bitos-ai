SHELL := /bin/bash
.DEFAULT_GOAL := help

CARGO ?= cargo
BIN ?= target/debug/bitos-ai

# Training pipeline inputs/outputs
DATA_DIR ?= data
CORPUS ?= $(DATA_DIR)/corpus/train.txt
TOKENIZER ?= $(DATA_DIR)/tokenizer.json
SHARDS ?= $(DATA_DIR)/shards
SHARD ?= $(SHARDS)/train.bin
MODEL ?= $(DATA_DIR)/nano-lao.safetensors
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
SUITE ?= ppl
METHOD ?= q4_0
RELAYS ?=
WOT_SEED ?=

# Server / network options
BIND ?= 127.0.0.1:8080
ENDPOINT ?= http://$(BIND)
BLOSSOM_BIND ?= 127.0.0.1:9095
BLOSSOM_DIR ?= $(DATA_DIR)/blossom
CHAT_ARGS ?=
SERVE_ARGS ?=
ARGS ?=

.PHONY: help build build-release build-metal build-edge build-full info check \
	fmt fmt-check clippy test test-backend test-chat test-e2e all-features \
	edge-check e2e e2e-local pipeline tokenizer data data-nostr-sync train \
	eval chat chat-demo chat-model serve serve-demo chat-remote quantize \
	blossom nostr-dvm hub lora worker agent marketplace p2p cli clean \
	clean-artifacts check-corpus

help:
	@echo "BitOS Intelligence — make targets"
	@echo ""
	@echo "Build & verify:"
	@echo "  make build             Build bitos-ai-cli (debug)"
	@echo "  make build-release     Build release binary"
	@echo "  make build-metal       Release build with Metal + HTTP/WS + Nostr"
	@echo "  make build-edge        Edge/Raspberry Pi feature profile build"
	@echo "  make build-full        Full distributed cluster feature build"
	@echo "  make info              Show hardware/features/config info"
	@echo "  make fmt               Format workspace"
	@echo "  make fmt-check         Check formatting"
	@echo "  make clippy            Clippy all targets + all features (-D warnings)"
	@echo "  make test              Run workspace tests"
	@echo "  make test-backend      CPU + SIMD backend tests"
	@echo "  make test-chat         Chat unit tests"
	@echo "  make test-e2e          CLI e2e tests"
	@echo "  make all-features      cargo check --workspace --all-features"
	@echo "  make edge-check        Raspberry Pi / edge feature-profile check"
	@echo "  make check             Full CI verification suite"
	@echo "  make e2e               Info + e2e tests + chat smoke"
	@echo ""
	@echo "Training data pipeline:"
	@echo "  make tokenizer         Train tokenizer -> $(TOKENIZER)"
	@echo "  make data              Prepare mmap shard -> $(SHARD)"
	@echo "  make data-nostr-sync   Ingest Nostr notes (RELAYS=..., optional WOT_SEED=...)"
	@echo "  make train             Pretrain -> $(MODEL)"
	@echo "  make pipeline          tokenizer + data + train"
	@echo "  make e2e-local         pipeline + non-interactive chat smoke"
	@echo "  make eval              Evaluate $(MODEL)"
	@echo "  make quantize          Quantize $(MODEL) -> $(QUANTIZED)"
	@echo ""
	@echo "Chat & serve:"
	@echo "  make chat              Interactive local chat (demo model)"
	@echo "  make chat-demo         Alias for make chat"
	@echo "  make chat-model        Interactive local chat with $(MODEL)"
	@echo "  make serve             Start HTTP API server with $(MODEL)"
	@echo "  make serve-demo        Start HTTP API server with demo model"
	@echo "  make chat-remote       Chat against $(ENDPOINT)"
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
	@echo ""
	@echo "Cleanup:"
	@echo "  make clean             cargo clean"
	@echo "  make clean-artifacts   Remove generated tokenizer/shard/model/btq files"
	@echo ""
	@echo "Examples:"
	@echo "  make pipeline VOCAB_SIZE=32000 MAX_STEPS=5"
	@echo "  make hub ARGS=\"search --relays wss://relay.example --kind dataset\""
	@echo "  make p2p ARGS=\"keygen --output certs --nodes 2\""
	@echo "See docs/RUN_AND_TEST.md for full details."

build:
	$(CARGO) build -p bitos-ai-cli

build-release:
	$(CARGO) build --release -p bitos-ai-cli

build-metal:
	$(CARGO) build --release -p bitos-ai-cli --features "metal,http,ws,nostr"

build-edge:
	$(CARGO) build --release -p bitos-ai-cli --no-default-features --features "cpu,simd,q8,q4,lan-mdns,nostr,idle-guard"

build-full:
	$(CARGO) build --release -p bitos-ai-cli --features "cuda,candle,http,ws,nostr,nostr-payments,p2p-quic"

info: build
	$(BIN) info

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

all-features:
	$(CARGO) check --workspace --all-features

edge-check:
	$(CARGO) check -p bitos-ai-cli --no-default-features --features "cpu,simd,q8,q4,lan-mdns,nostr,idle-guard"

check: fmt-check clippy test test-backend all-features edge-check

check-corpus:
	@test -f "$(CORPUS)" || { echo "Missing corpus: $(CORPUS)"; echo "Add a corpus or pass CORPUS=path/to/corpus.txt"; exit 1; }

tokenizer: build check-corpus
	$(BIN) tokenizer train \
		--input "$(CORPUS)" \
		--vocab-size "$(VOCAB_SIZE)" \
		--output "$(TOKENIZER)"

data: build tokenizer
	$(BIN) data prepare \
		--input "$(CORPUS)" \
		--output "$(SHARDS)" \
		--tokenizer "$(TOKENIZER)" \
		--lang "$(DATA_LANG)" \
		--dedup "$(DEDUP)"

data-nostr-sync: build
	@test -n "$(RELAYS)" || { echo "Pass RELAYS=wss://relay.example"; exit 1; }
	$(BIN) data nostr-sync \
		--relays "$(RELAYS)" \
		$(if $(WOT_SEED),--wot-seed "$(WOT_SEED)",) \
		--output "$(NOSTR_OUTPUT)"

train: build data
	$(BIN) train \
		--stage "$(STAGE)" \
		--preset "$(PRESET)" \
		--data "$(SHARD)" \
		--tokenizer "$(TOKENIZER)" \
		--max-steps "$(MAX_STEPS)" \
		--lr "$(LR)" \
		--batch-size "$(BATCH_SIZE)" \
		--output "$(MODEL)"

pipeline: tokenizer data train

e2e: info test-e2e
	@printf '/help\n/model\n/exit\n' | $(BIN) chat --mode local

e2e-local: pipeline
	@printf '/help\n/model\n/exit\n' | $(BIN) chat --mode local --model "$(MODEL)" --tokenizer "$(TOKENIZER)"
	@echo "Local smoke complete: $(MODEL)"

eval: build
	$(BIN) eval \
		--model "$(MODEL)" \
		--tokenizer "$(TOKENIZER)" \
		--suite "$(SUITE)"

chat: build
	$(BIN) chat --mode local $(CHAT_ARGS)

chat-demo: chat

chat-model: build
	$(BIN) chat --mode local --model "$(MODEL)" --tokenizer "$(TOKENIZER)" $(CHAT_ARGS)

serve: build
	$(BIN) serve --bind "$(BIND)" --model "$(MODEL)" --tokenizer "$(TOKENIZER)" $(SERVE_ARGS)

serve-demo: build
	$(BIN) serve --bind "$(BIND)" $(SERVE_ARGS)

chat-remote: build
	$(BIN) chat --mode remote --endpoint "$(ENDPOINT)" $(CHAT_ARGS)

quantize: build
	$(BIN) quantize \
		--input "$(MODEL)" \
		--output "$(QUANTIZED)" \
		--method "$(METHOD)"

blossom: build
	$(BIN) blossom $(if $(ARGS),$(ARGS),--bind "$(BLOSSOM_BIND)" --data-dir "$(BLOSSOM_DIR)")

nostr-dvm: build
	@test -n "$(RELAYS)" || { echo "Pass RELAYS=wss://relay.example"; exit 1; }
	$(BIN) nostr dvm --relays "$(RELAYS)" --model "$(MODEL)" $(ARGS)

hub: build
	$(BIN) hub $(ARGS)

lora: build
	$(BIN) lora $(ARGS)

worker: build
	$(BIN) worker $(ARGS)

agent: build
	$(BIN) agent $(ARGS)

marketplace: build
	$(BIN) marketplace $(ARGS)

p2p: build
	$(BIN) p2p $(ARGS)

cli: build
	$(BIN) $(ARGS)

clean:
	$(CARGO) clean

clean-artifacts:
	rm -f "$(TOKENIZER)" "$(MODEL)" "$(QUANTIZED)" "$(SHARD)"
