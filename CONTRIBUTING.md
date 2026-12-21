# Contributing to Oktin

Thank you for helping make local AI inference faster, lighter, and more transparent.

## Clean-Room Policy

Oktin is built from scratch in Rust and CUDA without wrapping `llama.cpp`, Ollama, or vLLM.
- Do not copy source code verbatim from GPL/AGPL or external runtimes.
- Keep all UI, CLI, error messages, and documentation in clear, plain English.
- Every performance claim must be reproducible and backed by real measurements on real hardware.

## Local Verification Gate

Before opening a pull request, make sure all checks pass locally:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo audit --deny warnings
cargo deny check
```

If you have an NVIDIA GPU with CUDA installed, also run:

```bash
cargo clippy -p oktin-daemon --features cuda --all-targets -- -D warnings
cargo test -p oktin-cuda --features cuda
```

## Areas Looking for Contributors (Hardware & Platform Expansion)

- **macOS / Apple Silicon (Metal & Unified Memory)** — native Metal backend and unified-memory KV cache.
- **Windows (DX12 / CUDA / MSVC)** — native packaging and named-pipe IPC transport.
- **AMD ROCm / Vulkan** — cross-vendor GPU acceleration.
- **Speculative Decoding & Multi-Token Prediction** — drafting heads on top of `oktin-core` and `oktin-cuda`.
