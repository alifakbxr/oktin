# CLI Reference

This reference mirrors `crates/oktin-daemon/src/cli/help.rs` and `crates/oktin-daemon/src/main.rs`. Run `oktin <command> --help` for full flag descriptions.

## Quick Commands

| Command | Aliases | Description |
|---|---|---|
| `oktin run <model> [prompt]` | — | Run inference (auto-detects device, defaults to `q4`, auto-starts daemon). |
| `oktin serve` | `up` | Start the headless daemon (`--device auto` on GPU builds, `cpu` on CPU-only). |
| `oktin stop` | `unload` | Stop the running daemon and release RAM/VRAM. |
| `oktin ps` | — | List models currently loaded in the running daemon. |
| `oktin status` | — | Check daemon ping, governor state, and loaded models. |

## Models & Updates

| Command | Aliases | Description |
|---|---|---|
| `oktin pull <owner/repo>` | `download` | Pull a `SafeTensors` model from Hugging Face Hub. |
| `oktin list` | `ls`, `models` | List locally installed models. |
| `oktin show <model>` | — | Show metadata, format, and size for an installed model. |
| `oktin inspect <model>` | — | Header-only compatibility & RAM/VRAM estimate (zero weight load). |
| `oktin rm <model>` | — | Remove an installed model (or `--cache` for `.oktin` Q4 cache). |
| `oktin update` | `upgrade` | Check for or install the latest release (`--check`, `--version`, `--cpu`, `--force`, `--json`). |

## Diagnostics, Configuration & Tuning

| Command | Aliases | Description |
|---|---|---|
| `oktin doctor` | — | Check CPU SIMD, RAM, GPU VRAM, CUDA/Vulkan status, and socket health (`--reprobe`). |
| `oktin config` | — | Show resolved zero-config defaults, paths, and active `OKTIN_*` overrides (`--json`). |
| `oktin profile` | — | Show hardware profile and memory budgets. |
| `oktin mode [auto\|shared\|dedicated]` | — | Inspect or hot-switch Elastic Governor mode. |
| `oktin tune [model]` | — | Recommend quant tier, KV mode, and GPU/CPU layer split. |
| `oktin calibrate` | — | Probe & cache optimal GPU/CPU split and KV settings. |
| `oktin eval-kl` | — | Report per-tier quantization RMSE, SQNR, and logit-KL drift. |
| `oktin parity` | — | Run the 18-op cross-backend Parity Oracle (`--all-backends`). |
| `oktin bench --model <name>` | — | Run reproducible TTFT and TTFT-excluded decode TPS benchmark. |

## Tasks, Server & Privacy

| Command | Aliases | Description |
|---|---|---|
| `oktin embed <model> <text>` | — | Compute dense text embeddings (`mean`, `cls`, `last`, `weighted_mean`). |
| `oktin rerank <model>` | — | Rank documents against a query by relevance score. |
| `oktin classify <model> <text>` | — | Classify text or compute reward score. |
| `oktin launch <agent>` | — | Print local agent config (`opencode`, `claude`, `pi`, `hermes`, `openclaw`). |
| `oktin trim` | — | Reclaim daemon KV/scratch memory without unloading weights. |
| `oktin zdr` | — | Audit or purge Zero Data Retention posture (`--check`, `--purge`, `--json`). |
| `oktin health` | — | Check daemon readiness (exit `0` when ready, `1` otherwise). |
| `oktin monitor` | `top` | Lightweight live host & daemon telemetry. |
| `oktin metrics` | — | Export Prometheus or JSON metrics. |
| `oktin runs` | — | Show recent stateless run receipts from `runs.jsonl`. |
| `oktin cache <subcmd>` | — | Inspect, verify, or clean local caches (`ls`, `info`, `verify`, `clean`). |
| `oktin ssd <subcmd>` | — | Manage opt-in SSD prefix snapshot cache. |
| `oktin schema` | — | Print JSON Schema for `oktin-protocol` types. |
| `oktin version` | `-v`, `--version` | Show installed Oktin version. |
| `oktin help [cmd]` | `-h`, `--help` | Show top-level or per-command help. |
