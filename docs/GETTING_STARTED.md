# Getting Started with Oktin

New to local LLMs? Follow these four steps — no config files, no Python, no Docker.

## 1. Install Oktin

**Linux / macOS:**
```bash
curl -fsSL https://raw.githubusercontent.com/oktin-labs/oktin/main/install.sh | bash
```

**Windows (PowerShell):**
```powershell
irm https://raw.githubusercontent.com/oktin-labs/oktin/main/install.ps1 | iex
```

Need musl, ARM64, CUDA, ROCm, Metal, Vulkan, or offline install details? See [INSTALLATION.md](INSTALLATION.md).

## 2. Check Your Hardware

```bash
oktin doctor
oktin config
```

`oktin doctor` detects CPU SIMD (`AVX2`, `AVX-512`, `NEON`), RAM budgets, GPU availability, and local socket health. `oktin config` shows the zero-configuration defaults resolved for your machine.

## 3. Run Your First Model

```bash
oktin run Qwen/Qwen3-1.7B "Explain Rust ownership in two sentences."
```

On first run, Oktin automatically:
1. Downloads the `SafeTensors` checkpoint from Hugging Face (no GGUF conversion needed).
2. Selects the best available backend (`auto`) and memory-safe defaults (`q4`, `k8v4`, `ctx=2048`).
3. Starts the warm local daemon and streams the answer.

Subsequent runs reuse the warm daemon instantly.

## 4. Manage Models & Stay Updated

```bash
oktin models              # list installed models (aliases: list, ls)
oktin download owner/repo # pre-download a model (alias: pull)
oktin stop                # stop the daemon and free RAM/VRAM
oktin update --check      # check for a newer release
oktin update              # safely update with SHA-256 verification
```

Your models, caches, and settings are preserved across updates.

## Next Steps

- **Full installation matrix:** [INSTALLATION.md](INSTALLATION.md)
- **Complete command reference:** [CLI_REFERENCE.md](CLI_REFERENCE.md)
- **Common errors & fixes:** [TROUBLESHOOTING.md](TROUBLESHOOTING.md)
- **Privacy & Zero Data Retention:** [ZDR_POLICY.md](ZDR_POLICY.md)
- **Continuous batching & API server:** [CONTINUOUS_BATCHING.md](CONTINUOUS_BATCHING.md)
- **Engine architecture (advanced):** [ARCHITECTURE.md](ARCHITECTURE.md)
