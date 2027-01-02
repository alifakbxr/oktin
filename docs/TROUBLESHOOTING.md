# Troubleshooting

## `oktin: command not found`
- **Cause:** Install directory is not in your shell `PATH`.
- **Fix (Linux/macOS):** `export PATH="$HOME/.local/bin:$PATH"` (add to `~/.bashrc` or `~/.zshrc`).
- **Fix (Windows):** `[Environment]::SetEnvironmentVariable('Path', $env:Path + ";$env:LOCALAPPDATA\oktin\bin", 'User')`, then reopen your terminal.

## `oktin update` says `OKTIN_OFFLINE=1 is set`
- **Cause:** Offline mode is explicitly enabled in your environment.
- **Fix:** Unset `OKTIN_OFFLINE` (e.g. `env -u OKTIN_OFFLINE oktin update --check`).

## `oktin update` refuses to downgrade a GPU build
- **Cause:** Your binary was compiled with `--features cuda`, `rocm`, or `vulkan`, and standard prebuilt archives are CPU-only.
- **Fix:** Follow the printed `--from-source --<backend>` command, or pass `oktin update --cpu` to switch explicitly.

## Out of memory / VRAM exceeded
- **Fix:**
  1. Run `oktin inspect <model> --json` to check memory requirements before loading.
  2. Use `--quant q4` and `--kv-quant k8v4` (or `turbo`).
  3. Use `--device hybrid` to split layers between GPU and CPU, or `--mode shared`.
  4. Reduce context with `--ctx 2048` or run `oktin trim` to reclaim scratch memory.

## `invalid_batch_config: OKTIN_MAX_CONCURRENT requires a positive integer`
- **Cause:** `OKTIN_MAX_CONCURRENT` is set to `0` or a non-numeric value.
- **Fix:** Unset it (default `1`) or set it to a positive integer (e.g. `OKTIN_MAX_CONCURRENT=4`).

## Slow CPU performance
- **Fix:** Run `oktin doctor --reprobe` to check detected SIMD (`AVX-512` / `AVX2` / `NEON`) and measured memory bandwidth. Prefer `--quant q4` on CPU and verify no other heavy process is saturating memory bandwidth.

## Daemon socket permission or stale socket errors
- **Fix:** Run `oktin stop` to clean up stale PID/socket files, then restart. Oktin enforces `0700`/`0600` private Unix socket directories.

## `SHA256SUMS.txt` mismatch during install or update
- **Cause:** Truncated download, proxy interception, or stale mirror cache.
- **Fix:** Retry on a reliable connection. Do **not** pass `--allow-unverified` unless you trust the source manually.

## Verify Engine Correctness & Privacy
```bash
oktin parity --all-backends
oktin zdr --check --json
```
