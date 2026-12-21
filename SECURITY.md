# Security Policy

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.
Report vulnerabilities privately via GitHub Security Advisories on this repository with:
- Steps to reproduce or a minimal proof of concept
- Affected crate(s) and Oktin version
- Impact assessment (e.g., memory safety, parser DoS, IPC permission bypass)

## Built-In Security Guarantees (v0.1)

- **Local-only UDS IPC:** `oktin` daemon listens exclusively on a Unix Domain Socket (`0600` permissions, zero open TCP ports by default).
- **SafeTensors / `.oktin` parser hardening:** Checked offset arithmetic, header length bounds, and zero pickle/arbitrary code execution.
- **Sidecar DoS protection:** `oktin-edge` enforces a 16 MiB request body cap (`HTTP 413`), Bearer token authentication (with explicit opt-in `--no-auth-loopback` restricted to `127.0.0.1` / `::1`), and per-tenant token-bucket rate limiting.
- **Supply-chain gates:** Verified with `cargo audit --deny warnings`, `cargo deny check`, and `cargo-fuzz` targets under `fuzz/`.
