# Models Directory

Large model weights (`*.safetensors`, `*.gguf`, `*.bin`) are gitignored and must not be committed to the repository.

Per **ADR-006**, every distributed model must include metadata specifying:
- Model name, architecture, and version
- SHA-256 integrity hash (for Blossom / HTTP verification)
- License (separate from the Apache-2.0 source code license)
- Training/fine-tuning provenance
