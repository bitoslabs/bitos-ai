# Security Policy

## Reporting a Vulnerability
Please report security issues (especially regarding NIP-44 encryption, key handling, API authentication, or P2P tensor parsing) privately to the maintainers rather than opening a public issue.

## Key & Data Hygiene
- Never commit `nsec` private keys, API keys, `.env` files, or private user prompts.
- Never publish unencrypted private prompts to public Nostr relays (use NIP-44 E2EE).
- Verify SHA-256 hashes before loading remote model weights or LoRA adapters from Blossom/HTTP.
