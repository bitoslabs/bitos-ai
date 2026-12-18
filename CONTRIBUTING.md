# Contributing to BitOS Intelligence

Thank you for contributing to **BitOS Intelligence** (`bitoslabs/bitos-intelligence`).

## Workflow
1. Pick an open task from [`docs/EPICS_AND_TASKS.md`](docs/EPICS_AND_TASKS.md) (referencing its Task ID, e.g. `T-02.1`).
2. Follow the architectural boundaries in [`docs/adr/ADR.md`](docs/adr/ADR.md) — notably, `bitos-ai-core` must never depend on network, API, or CLI crates.
3. Run checks before opening a PR:
   ```bash
   cargo fmt --all -- --check
   cargo clippy --workspace --all-targets
   cargo test --workspace
   ```
4. Source code is licensed under **Apache-2.0**. Model weights and datasets carry separate provenance and license metadata (see `models/README.md` and `datasets/README.md`).
