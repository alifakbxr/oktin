# Installation & Distribution

Oktin ships prebuilt binaries for major desktop and ARM64 platforms with SHA-256 verification (`SHA256SUMS.txt`). Source builds require Rust `1.101+` (or `--ignore-rust-version` when testing older toolchains).

## Supported Prebuilt Assets (`v0.1.4.5`)

| Platform | Archive | Notes |
|---|---|---|
| Linux `x86_64` (glibc) | `oktin-linux-x86_64.tar.gz` | Auto-selected by `install.sh` |
| Linux `x86_64` (musl) | `oktin-linux-x86_64-musl.tar.gz` | Auto-selected on Alpine / musl hosts |
| Linux `aarch64` (glibc) | `oktin-linux-aarch64.tar.gz` | ARM64 servers & SBCs |
| Linux `aarch64` (musl) | `oktin-linux-aarch64-musl.tar.gz` | Static ARM64 Linux |
| macOS `aarch64` | `oktin-macos-aarch64.tar.gz` | Apple Silicon |
| Windows `x86_64` | `oktin-windows-x86_64.zip` | CPU build (`install.ps1`) |
| Windows `aarch64` | `oktin-windows-aarch64.zip` | ARM64 Windows |
| Windows `x86_64` CUDA 12.9 (`sm_61`) | `oktin-windows-x86_64-cuda12.9-sm61.zip` | Decoupled Pascal GPU build |

All source-of-truth metadata lives in [release-metadata.json](../release-metadata.json).

## One-Command Install

**Linux / macOS:**
```bash
curl -fsSL https://raw.githubusercontent.com/oktin-labs/oktin/main/install.sh | bash
```

Install a specific version:
```bash
curl -fsSL https://raw.githubusercontent.com/oktin-labs/oktin/main/install.sh | bash -s -- --version v0.1.4.5
```

**Windows (PowerShell):**
```powershell
irm https://raw.githubusercontent.com/oktin-labs/oktin/main/install.ps1 | iex
```

With explicit parameters (local script):
```powershell
.\install.ps1 -Version v0.1.4.5 -Backend auto
```

## Source Builds for GPU Backends

Standard GitHub prebuilt CPU archives do not include CUDA/ROCm toolkits. When `nvcc`, `hipcc`, or Vulkan SDK are present, build from source:

```bash
./install.sh --from-source --cuda    # NVIDIA CUDA (requires nvcc)
./install.sh --from-source --rocm    # AMD ROCm/HIP (requires hipcc)
./install.sh --from-source --metal   # Apple Silicon Metal (macOS)
./install.sh --from-source --vulkan  # Vulkan 1.3 compute (requires glslangValidator/glslc)
./install.sh --from-source --cpu     # Pure CPU build
```

For CUDA runtime PTX fallback on unlisted GPU architectures, build directly with Cargo:
```bash
cargo build --release --locked -p oktin-daemon --features cuda,nvrtc
```

## Updates

```bash
oktin update --check   # check for a newer release
oktin update           # download, verify SHA-256, smoke-test, and swap atomically
```

GPU-compiled binaries refuse silent downgrade to CPU-only prebuilts and print the exact upgrade command (pass `--cpu` if you want to switch explicitly).

## Offline Mode & Verification

- Set `OKTIN_OFFLINE=1` to disable network checks (`oktin update`, model downloads).
- Installers verify `SHA256SUMS.txt` by default and refuse unverified archives unless `--allow-unverified` / `-AllowUnverified` is passed explicitly.

## Uninstall

Remove installed binaries (and optionally model/cache directories):
```bash
oktin stop
rm -f ~/.local/bin/oktin ~/.local/bin/oktin-edge
# Optional: remove downloaded models & caches
rm -rf ~/.local/share/oktin ~/.cache/oktin ~/.local/state/oktin
```

On Windows PowerShell:
```powershell
oktin stop
Remove-Item -Force "$env:LOCALAPPDATA\oktin\bin\oktin.exe","$env:LOCALAPPDATA\oktin\bin\oktin-edge.exe"
```
