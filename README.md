# Oktin

Clean-slate local LLM inference runtime written from scratch in Rust and CUDA.

Oktin loads standard Hugging Face `SafeTensors` (single-file and sharded) and native `.oktin` weights directly via zero-copy `mmap`, quantizes in-situ to `Q4_G64` on load, and releases GPU/host memory cleanly when stopped. No `llama.cpp`, Ollama, Python runtime wrapper, or mock fallbacks.

<p>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/Rust-1.100%2B-black?style=flat-square" alt="Rust" height="20" /></a>
  <a href="https://developer.nvidia.com/cuda-toolkit"><img src="https://img.shields.io/badge/CUDA-sm__86%2B-black?style=flat-square" alt="CUDA" height="20" /></a>
  <a href="LICENSE-MIT"><img src="https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-black?style=flat-square" alt="License" height="20" /></a>
  <a href="SECURITY.md"><img src="https://img.shields.io/badge/cargo--audit-0%20vulns-black?style=flat-square" alt="Audit" height="20" /></a>
</p>

---

## Benchmarks & Leaderboard

All engines were benchmarked on the **same machine**, **same prompt**, **`ctx=2048`**, **`temperature=0`**, **`max_tokens=256`**, **1 warm-up + 3 measured runs** using [`benches/h2h/run_h2h.py`](benches/h2h/run_h2h.py).

- **Host:** Pop!\_OS Linux x86\_64, Intel Core i5-11400H (6 physical / 12 logical cores, AVX-512 VNNI/AVX2/FMA, 18.3 GB/s DDR4), 15.4 GB RAM, NVIDIA GeForce RTX 3050 Mobile (4096 MiB GDDR6, `sm_86`, CUDA 13.2.86).
- **Fairness notes:**
  - Oktin quantizes SafeTensors in-situ to **`Q4_G64`** (symmetric 4-bit, group size 64, BF16 scales on GPU with INT8 `DP4A` activation quantization / F32 scales on CPU with AVX-512 VNNI). `llama-server`, `Ollama`, and `KoboldCpp` all run the exact same **`Q4_K_M` GGUF** blob.
  - Decode speed and TTFT are reported separately. Oktin leads on **GPU decode** (`+12.4%` on 1.5B, `+16.9%` on 3B vs `llama-server`), **Hybrid decode** (`+18.0%`), **CPU decode** (hitting `96%` of the host's `18.3 GB/s` DDR4 ceiling), **warm HTTP TTFT** (`6.4 ms` on 1.5B, `11.1 ms` on 3B — `2.38x`–`2.91x` faster than `llama-server`), and **active VRAM** (`651 MiB` lower on 3B). **`llama-server` still leads on cold first-request TTFT** (`50.4 ms` vs `140.5 ms` on 1.5B; `102.4 ms` vs `267.1 ms` on 3B) via cuBLAS/MMQ tensor-core prefill.

### Qwen2.5-3B-Instruct (3.09B, 36 layers — Sharded SafeTensors vs GGUF on 4 GB VRAM)

<p><img src="assets/leaderboard-3b.svg" width="100%" alt="Qwen2.5-3B-Instruct Leaderboard" /></p>

### Qwen2.5-Coder-1.5B-Instruct (1.54B, 28 layers — GPU, Hybrid 18/10, CPU)

<p><img src="assets/leaderboard-1.5b.svg" width="100%" alt="Qwen2.5-Coder-1.5B-Instruct Leaderboard" /></p>

### Transport Comparison — Direct Socket vs HTTP API vs Native CLI

<p><img src="assets/transport-comparison.svg" width="100%" alt="Oktin Transport Comparison" /></p>

<details>
<summary>Raw benchmark tables (3B, 1.5B, Socket vs HTTP, and BF16 vs Q4_G64)</summary>

#### Qwen2.5-3B-Instruct — GPU Full Offload (`36/0` layers)
| Engine | Format / Quant | Cold TTFT | Warm TTFT (Median) | Decode (Median) | Run Range | Active VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Oktin `v0.1.0`** | SafeTensors `Q4_G64` | `267.1 ms` | **`11.1 ms`** *(2.91x faster)* | **`90.20 tok/s`** | `90.03–90.24` | **`1868 MiB`** *(1635 engine)* |
| `llama-server b13562` | GGUF `Q4_K_M` | **`102.4 ms`** | `32.3 ms` | `77.19 tok/s` | `76.75–77.83` | `2519 MiB` |
| `Ollama 0.32.5` | GGUF `Q4_K_M` | `3696.9 ms` | `210.4 ms` | `60.21 tok/s` | `58.80–62.38` | — |
| `KoboldCpp 1.126.2` | GGUF `Q4_K_M` | `368.9 ms` | `522.6 ms` | `43.53 tok/s` | `42.64–45.08` | `2757 MiB` |

#### Qwen2.5-Coder-1.5B-Instruct — GPU / Hybrid / CPU
| Profile | Oktin `v0.1.0` (`Q4_G64`) | `llama-server b13562` (`Q4_K_M`) | `Ollama 0.32.5` (`Q4_K_M`) | `KoboldCpp 1.126.2` (`Q4_K_M`) |
| :--- | :---: | :---: | :---: | :---: |
| **GPU (`28/0`) Decode** | **`162.07 tok/s`** (`1046 MiB`) | `144.21 tok/s` (`1156 MiB`) | `112.62 tok/s` | `49.08 tok/s` (`1910 MiB`) |
| **GPU (`28/0`) Warm HTTP TTFT** | **`6.4 ms`** *(8.0 ms CLI)* | `15.2 ms` | `174.6 ms` | `523.9 ms` |
| **Hybrid (`18/10`) Decode** | **`50.86 tok/s`** (`746 MiB`) | `43.09 tok/s` (`840 MiB`) | `39.62 tok/s` | `38.12 tok/s` (`1580 MiB`) |
| **CPU (`6 cores`) Decode** | **`20.01 tok/s`** (`892 MB RSS`) | `19.06 tok/s` | `18.12 tok/s` | `17.05 tok/s` |

#### Unquantized (`BF16`) vs Native Quantized (`Q4_G64`) on Oktin GPU
| Model | BF16 Decode / Engine VRAM | `Q4_G64` Decode / Engine VRAM | Speedup |
| :--- | :---: | :---: | :---: |
| `Qwen2.5-0.5B-Instruct` | `134.04 tok/s` / `954 MiB` | **`276.50 tok/s`** / **`274 MiB`** | `2.06x` |
| `Qwen2.5-Coder-1.5B-Instruct` | `53.88 tok/s` / `3000 MiB` | **`162.07 tok/s`** / **`838 MiB`** | `3.01x` |
| `Qwen2.5-3B-Instruct` (sharded) | *(exceeds 4 GB VRAM)* | **`90.20 tok/s`** / **`1635 MiB`** | fits 4 GB |

</details>

---

## Quick Start

```bash
# Build release binaries (NVIDIA CUDA sm_86+)
cargo build --release -p oktin-daemon --features cuda
cargo build --release -p oktin-edge
install -m 755 target/release/oktin ~/.local/bin/oktin
install -m 755 target/release/oktin-edge ~/.local/bin/oktin-edge

# Check hardware, SIMD, GPU VRAM, and socket health
oktin doctor

# Pull a SafeTensors model from Hugging Face (single-file or sharded)
oktin pull Qwen/Qwen2.5-3B-Instruct

# Run one-shot or interactive chat (auto-switches loaded model; defaults to Q4_G64)
oktin run qwen2.5-3b-instruct "Explain Rust ownership in two concise sentences."

# Launch interactive terminal UI (non-blocking async model switching, 20-turn KV reuse,
# /model, /load, /set, /show, /save, /clear, /compact, /stats, /ps)
oktin

# Inspect installed / running models and release memory cleanly
oktin list
oktin ps
oktin stop
```

### Local & Multi-Tenant OpenAI-Compatible Gateway (`oktin-edge`)

```bash
# Terminal 1: start daemon on local Unix socket (0600, no TCP ports)
oktin serve --model qwen2.5-3b-instruct --device gpu --quant q4

# Terminal 2 (local loopback only, e.g. OpenCode / local tools):
oktin-edge --bind 127.0.0.1:8080 --no-auth-loopback

# Or with explicit Bearer API key authentication, rate limiting, and token metering:
oktin-edge --bind 127.0.0.1:8080 --key "sk-live-secret:acme-corp:30:1.50"
```

---

## Workspace Structure

| Crate / Component | Purpose |
| :--- | :--- |
| `crates/oktin-hw` | Hardware auto-profiler (physical cores, SIMD, RAM/Swap/VRAM budgets, Linux PSI) |
| `crates/oktin-loader` | Zero-copy `mmap` loader for single/sharded SafeTensors and `.oktin` with `MADV_DONTNEED` |
| `crates/oktin-core` | AVX-512 VNNI (`_mm512_dpbusd_epi32`) / AVX2+FMA `Q4_G64` CPU engine, 4-row unrolling, fused QKV & SwiGLU, ternary `I2_S`, `BatchScheduler` (RAII), BPE tokenizer, sampling |
| `crates/oktin-cuda` | Resident CUDA backend (`sm_86`) with pre-warmed CUDA Graphs, async pipelined decode, `DP4A` Q4×Q8 GEMV, fused `RMSNorm+Q8`, fused `GQA+Q8`, fused `QKV` & `SwiGLU`, batched `M>1` prefill, Hybrid CUDA Graphs |
| `crates/oktin-kv`, `crates/oktin-ctx`, `crates/oktin-ipc` | KV prefix reuse, context budgeting/compaction, `0600` UDS NDJSON IPC |
| `crates/oktin-tui`, `crates/oktin-daemon`, `sidecars/oktin-edge` | Non-blocking `ratatui` TUI (async model switching, 20-turn KV reuse, self-healing UDS reconnect), CLI/daemon binary, OpenAI-compatible HTTP/SSE gateway (explicit Bearer `--key` or `--no-auth-loopback`, `16 MiB` body cap, early-disconnect cancel) |

---

## Contributing & Security

Oktin `v0.1.0` is verified on Linux x86\_64 + NVIDIA CUDA (`cargo fmt`, `cargo clippy -D warnings`, `cargo test --workspace`, `cargo audit --deny warnings`, `cargo deny check`). Contributions for **macOS/Apple Silicon (Metal)**, **Windows**, **AMD ROCm/Vulkan**, and **speculative decoding** are welcome.

- Contributing guidelines: [`CONTRIBUTING.md`](CONTRIBUTING.md)
- Security policy: [`SECURITY.md`](SECURITY.md)
- License: Dual-licensed under [`MIT`](LICENSE-MIT) or [`Apache-2.0`](LICENSE-APACHE).
