# Changelog

## [0.1.2] - 2026-12-25

- Pure headless LLM inference engine: removed `oktin-tui`, `oktin-ctx`, `chat` subcommand, and interactive fallback (`117 -> 30` crates, **2.0 MB** binary).
- Strict 4-layer DAG enforced by `crates/oktin-engine/tests/workspace_dag.rs` (including blocking `backend -> oktin-core`): added `oktin-protocol` (unified `KvMode`, `ZdrMode`, `ZdrPolicy`, `ErrorCode`, `SpeculativeStats`, `TrimLevel`, `RungMap`, `RunReceipt`, volatile zeroizers), `oktin-backend` (18-op `CanonicalOp` + Parity Oracle + `HybridCpuOverflow` trait + `SamplingConfig`/`sample_logits`), `oktin-quant`, `oktin-scheduler` (`hybrid_dp.rs`), `oktin-tokenizer`, `oktin-engine`, and `oktin-ffi` (`include/oktin.h`); decoupled `oktin-edge` from `oktin-daemon` and `oktin-cuda` from `oktin-core`.
- 18/18 cross-vendor shader/kernel parity: Vulkan 1.3 (18 FP64-free SPIR-V shaders validated by `glslangValidator`), AMD ROCm/HIP (18 ops + explicit `hipStream_t` + online softmax), Apple Silicon Metal MSL (18 ops + `hasUnifiedMemory` guard), and CUDA flagship kernels (`libnvrtc.so` in-memory `dlsym` JIT, `oktin_turbo_fwht_rotate_f32`, `oktin_cuda_l2_pin_window`/`reset`, `oktin_q4_unpack_magic_bf16`, `oktin_cuda_sm_version`/`supports_tma_wgmma`, `MultiSeqKvPool`).
- ZDR-by-default (`ZdrMode::Strict`): `cold_dir = None`, `runs.jsonl` gated behind `--zdr-mode standard --allow-runs-log`, `allow_prefix_cache` enforced inside `TransformerEngine`, `OKTIN_OFFLINE=1` network guard, no `/tmp` fallback, and `crates/oktin-engine/tests/zdr_canary.rs`.
- Modularized codebase (`helpers.rs`, `safetensors.rs`, `math_ops.rs`, `tests.rs`, `cpu_engine/{cpu_pool,cpu_resident}.rs`, `dispatch.rs`, `cli/{bench,cache,doctor,help,launch,models,ops,parity,zdr}.rs`), zero runtime `.unwrap()`/`.expect()`, and `[workspace.lints.clippy]` (`todo = "deny"`, `unimplemented = "deny"`).
- Added NVML/RAPL power & thermal telemetry (`crates/oktin-hw/src/power.rs`), `oktin bench [--soak N] --json`, `zdr`, `health`, `monitor`/`top`, `metrics`, `cache`, `schema`, `docs/{ARCHITECTURE,ZDR_POLICY,EMBEDDER_GUIDE}.md`, and `examples/wrappers/*`.
- Minor v0.1.2 polish: upgraded workspace & fuzz crate to **Rust 1.101 / Edition 2024**, eliminated per-token host scratch allocations in CUDA (`host_logits_scratch`, `host_hidden_scratch`, `recent_unique_scratch`) and CPU (`rmsnorm_inplace`, `logits_scratch`), enabled `lto = "fat"` + `panic = "abort"` (`oktin` **2.0 MB**, `oktin-edge` **447 KB**, `liboktin_ffi.so` **748 KB**), consolidated 5 small CLI modules into `cli/ops.rs`, and removed unreferenced `scripts/verify_hardware.sh`.

## [0.1.1] - 2026-12-22

- Cross-platform RAM/accelerator auto-detection (`oktin-hw`, `oktin-cuda/build.rs`), `Q2_I64`–`Q8_G64` ladder, Anthropic `/v1/messages` bridge, `/health`, `/metrics`, `/v1/mode`, `oktin tune`, `eval-kl`, `launch`, hardened Windows loopback IPC, and NVRTC PTX disk cache.

## [0.1.0] - 2026-12-21

- Initial Rust + optional CUDA release with SafeTensors/`.oktin` loading, `Q4_G64`, `cp.async` prefill, `k8v4` KV cache, Elastic Governor, `oktin-edge`, and 5-target CI matrix.
