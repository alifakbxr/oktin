use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{self, Command};

const DEFAULT_REPO: &str = "oktin-labs/oktin";

pub fn normalize_version_tag(raw: &str) -> String {
    let trimmed = raw.trim();
    trimmed.strip_prefix('v').unwrap_or(trimmed).to_string()
}

fn parse_version_parts(raw: &str) -> Vec<u64> {
    let clean = normalize_version_tag(raw);
    let core = clean.split(['-', '+']).next().unwrap_or(&clean);
    core.split('.')
        .filter_map(|p| p.parse::<u64>().ok())
        .collect()
}

/// Returns `Some(true)` if `latest` is strictly newer than `current`.
pub fn is_newer_version(current: &str, latest: &str) -> bool {
    let cur = parse_version_parts(current);
    let lat = parse_version_parts(latest);
    if cur.is_empty() || lat.is_empty() {
        return normalize_version_tag(current) != normalize_version_tag(latest);
    }
    let max_len = cur.len().max(lat.len());
    for i in 0..max_len {
        let a = cur.get(i).copied().unwrap_or(0);
        let b = lat.get(i).copied().unwrap_or(0);
        if b != a {
            return b > a;
        }
    }
    false
}

pub fn select_update_asset(os: &str, arch: &str, is_musl: bool) -> Option<&'static str> {
    match (os, arch, is_musl) {
        ("linux", "x86_64", true) => Some("oktin-linux-x86_64-musl.tar.gz"),
        ("linux", "x86_64", false) => Some("oktin-linux-x86_64.tar.gz"),
        ("linux", "aarch64", true) => Some("oktin-linux-aarch64-musl.tar.gz"),
        ("linux", "aarch64", false) => Some("oktin-linux-aarch64.tar.gz"),
        ("macos", "aarch64", _) => Some("oktin-macos-aarch64.tar.gz"),
        ("windows", "x86_64", _) => Some("oktin-windows-x86_64.zip"),
        ("windows", "aarch64", _) => Some("oktin-windows-aarch64.zip"),
        _ => None,
    }
}

pub fn parse_sha256sums_line(sums: &str, asset: &str) -> Option<String> {
    for line in sums.lines() {
        let mut parts = line.split_whitespace();
        let Some(hash) = parts.next() else {
            continue;
        };
        let Some(name) = parts.next() else {
            continue;
        };
        if name == asset || name.strip_prefix('*') == Some(asset) {
            return Some(hash.to_ascii_lowercase());
        }
    }
    None
}

pub fn parse_release_tag_from_json(json: &str) -> Option<String> {
    let key = "\"tag_name\"";
    let start = json.find(key)? + key.len();
    let rest = json[start..].trim_start().strip_prefix(':')?.trim_start();
    let body = rest.strip_prefix('"')?;
    let end = body.find('"')?;
    let tag = body[..end].trim();
    if tag.is_empty() {
        None
    } else {
        Some(tag.to_string())
    }
}

fn compiled_gpu_backend() -> Option<&'static str> {
    if cfg!(feature = "cuda") {
        Some("cuda")
    } else if cfg!(feature = "rocm") {
        Some("rocm")
    } else if cfg!(feature = "vulkan") {
        Some("vulkan")
    } else {
        None
    }
}

fn detect_musl() -> bool {
    #[cfg(target_os = "linux")]
    {
        if let Ok(out) = Command::new("ldd").arg("--version").output() {
            let text = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            return text.to_ascii_lowercase().contains("musl");
        }
    }
    false
}

fn fetch_text(url: &str) -> Result<String, String> {
    #[cfg(not(windows))]
    {
        let out = Command::new("curl")
            .args([
                "-fsSL",
                "--connect-timeout",
                "10",
                "--max-time",
                "30",
                "-H",
                "User-Agent: oktin-updater",
                url,
            ])
            .output()
            .map_err(|e| format!("failed to run curl: {e}"))?;
        if !out.status.success() {
            return Err(format!("request failed for {url}"));
        }
        String::from_utf8(out.stdout).map_err(|e| format!("invalid UTF-8 response: {e}"))
    }
    #[cfg(windows)]
    {
        let cmd = format!(
            "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; \
             (Invoke-WebRequest -Uri '{}' -UseBasicParsing -Headers @{{'User-Agent'='oktin-updater'}}).Content",
            url.replace('\'', "''")
        );
        let out = Command::new("powershell")
            .args(["-NoProfile", "-Command", &cmd])
            .output()
            .map_err(|e| format!("failed to run PowerShell: {e}"))?;
        if !out.status.success() {
            return Err(format!("request failed for {url}"));
        }
        String::from_utf8(out.stdout).map_err(|e| format!("invalid UTF-8 response: {e}"))
    }
}

fn download_file(url: &str, dest: &Path) -> Result<(), String> {
    #[cfg(not(windows))]
    {
        let status = Command::new("curl")
            .args([
                "-fsSL",
                "--connect-timeout",
                "10",
                "--max-time",
                "180",
                "-o",
                &dest.to_string_lossy(),
                url,
            ])
            .status()
            .map_err(|e| format!("failed to run curl: {e}"))?;
        if !status.success() {
            return Err(format!("failed to download {url}"));
        }
        Ok(())
    }
    #[cfg(windows)]
    {
        let cmd = format!(
            "Invoke-WebRequest -Uri '{}' -OutFile '{}' -UseBasicParsing",
            url.replace('\'', "''"),
            dest.to_string_lossy().replace('\'', "''")
        );
        let status = Command::new("powershell")
            .args(["-NoProfile", "-Command", &cmd])
            .status()
            .map_err(|e| format!("failed to run PowerShell: {e}"))?;
        if !status.success() {
            return Err(format!("failed to download {url}"));
        }
        Ok(())
    }
}

fn compute_sha256(path: &Path) -> Result<String, String> {
    #[cfg(not(windows))]
    {
        let p = path.to_string_lossy();
        let try_cmd = |bin: &str, args: &[&str]| -> Option<String> {
            let out = Command::new(bin).args(args).output().ok()?;
            if !out.status.success() {
                return None;
            }
            let txt = String::from_utf8_lossy(&out.stdout);
            txt.split_whitespace()
                .next()
                .map(|s| s.to_ascii_lowercase())
        };
        try_cmd("sha256sum", &[p.as_ref()])
            .or_else(|| try_cmd("shasum", &["-a", "256", p.as_ref()]))
            .ok_or_else(|| "neither sha256sum nor shasum found for verification".to_string())
    }
    #[cfg(windows)]
    {
        let cmd = format!(
            "(Get-FileHash -Path '{}' -Algorithm SHA256).Hash.ToLower()",
            path.to_string_lossy().replace('\'', "''")
        );
        let out = Command::new("powershell")
            .args(["-NoProfile", "-Command", &cmd])
            .output()
            .map_err(|e| format!("failed to compute SHA-256: {e}"))?;
        if !out.status.success() {
            return Err("Get-FileHash failed".to_string());
        }
        Ok(String::from_utf8_lossy(&out.stdout)
            .trim()
            .to_ascii_lowercase())
    }
}

fn swap_binary(src: &Path, dst: &Path) -> Result<(), String> {
    let bak = dst.with_extension("bak");
    let had_dst = dst.exists();
    #[cfg(unix)]
    {
        let tmp = dst.with_extension("new");
        fs::copy(src, &tmp).map_err(|e| format!("copy temp failed: {e}"))?;
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&tmp, fs::Permissions::from_mode(0o755))
            .map_err(|e| format!("chmod failed: {e}"))?;
        if had_dst {
            let _ = fs::copy(dst, &bak);
        }
        if let Err(e) = fs::rename(&tmp, dst) {
            let _ = fs::remove_file(&tmp);
            if had_dst && bak.exists() {
                let _ = fs::rename(&bak, dst);
            }
            return Err(format!("replace failed: {e}"));
        }
        let _ = fs::remove_file(&bak);
        Ok(())
    }
    #[cfg(windows)]
    {
        if had_dst {
            let _ = fs::remove_file(&bak);
            fs::rename(dst, &bak).map_err(|e| format!("backup move failed: {e}"))?;
        }
        if let Err(e) = fs::copy(src, dst) {
            if had_dst && bak.exists() {
                let _ = fs::rename(&bak, dst);
            }
            return Err(format!("copy failed: {e}"));
        }
        let _ = fs::remove_file(&bak);
        Ok(())
    }
}

pub fn cmd_update(args: &[String]) {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        let _ = super::help::print_command_help("update");
        return;
    }
    let check_only = args.iter().any(|a| a == "--check");
    let json = args.iter().any(|a| a == "--json");
    let allow_cpu_switch = args.iter().any(|a| a == "--cpu");
    let force = args.iter().any(|a| a == "--force");
    let requested = super::parse_flag_value(args, "--version");
    let repo = env::var("OKTIN_REPO").unwrap_or_else(|_| DEFAULT_REPO.to_string());
    let current = oktin_daemon::DISPLAY_VERSION;

    if env::var("OKTIN_OFFLINE").ok().as_deref() == Some("1") {
        if json {
            println!(
                "{{\"status\":\"offline\",\"current\":\"{current}\",\"error\":\"OKTIN_OFFLINE=1 disables network update checks\"}}"
            );
        } else {
            eprintln!(
                "Update check skipped: OKTIN_OFFLINE=1 is set. Unset it to check https://github.com/{repo}/releases."
            );
        }
        process::exit(1);
    }

    let api_url = match &requested {
        Some(tag) => format!("https://api.github.com/repos/{repo}/releases/tags/{tag}"),
        None => format!("https://api.github.com/repos/{repo}/releases/latest"),
    };
    let body = match fetch_text(&api_url) {
        Ok(b) => b,
        Err(e) => {
            if json {
                println!(
                    "{{\"status\":\"error\",\"current\":\"{current}\",\"error\":\"{}\"}}",
                    oktin_ipc::escape_json(&e)
                );
            } else {
                eprintln!(
                    "Failed to check updates: {e}\nManual releases: https://github.com/{repo}/releases"
                );
            }
            process::exit(1);
        }
    };
    let Some(latest_tag) = parse_release_tag_from_json(&body) else {
        eprintln!("Could not parse release tag from GitHub response.");
        process::exit(1);
    };
    let asset = select_update_asset(env::consts::OS, env::consts::ARCH, detect_musl());
    let update_available = is_newer_version(current, &latest_tag);

    if check_only {
        if json {
            println!(
                "{{\"status\":\"checked\",\"current\":\"{current}\",\"latest\":\"{latest_tag}\",\"update_available\":{update_available},\"asset\":\"{}\"}}",
                asset.unwrap_or("")
            );
        } else if update_available {
            println!(
                "Update available: v{current} -> {latest_tag}\nRun 'oktin update' to install."
            );
        } else {
            println!("Oktin is up to date (v{current}, latest: {latest_tag}).");
        }
        return;
    }

    if !update_available && !force && requested.is_none() {
        if json {
            println!(
                "{{\"status\":\"up_to_date\",\"current\":\"{current}\",\"latest\":\"{latest_tag}\"}}"
            );
        } else {
            println!("Oktin is already up to date (v{current}).");
        }
        return;
    }

    if let Some(gpu_backend) = compiled_gpu_backend()
        && !allow_cpu_switch
    {
        let hint = if cfg!(windows) {
            format!(
                "irm https://raw.githubusercontent.com/{repo}/main/install.ps1 | iex  (with $env:OKTIN_BACKEND='{gpu_backend}')"
            )
        } else {
            format!(
                "curl -fsSL https://raw.githubusercontent.com/{repo}/main/install.sh | bash -s -- --from-source --{gpu_backend}"
            )
        };
        if json {
            println!(
                "{{\"status\":\"gpu_build\",\"current\":\"{current}\",\"latest\":\"{latest_tag}\",\"backend\":\"{gpu_backend}\",\"hint\":\"{}\"}}",
                oktin_ipc::escape_json(&hint)
            );
        } else {
            println!(
                "This binary was built with --features {gpu_backend}.\n\
                 To avoid downgrading to a CPU-only prebuilt, upgrade via:\n  {hint}\n\
                 Or pass '--cpu' to switch to the prebuilt CPU binary."
            );
        }
        return;
    }

    let Some(asset) = asset else {
        eprintln!(
            "No prebuilt binary for {}/{}. Build from source via ./install.sh --from-source.",
            env::consts::OS,
            env::consts::ARCH
        );
        process::exit(1);
    };

    let base_url = format!("https://github.com/{repo}/releases/download/{latest_tag}");
    let tmp_dir = env::temp_dir().join(format!("oktin-update-{}", process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    if let Err(e) = fs::create_dir_all(&tmp_dir) {
        eprintln!("Failed to create temp directory: {e}");
        process::exit(1);
    }
    let archive_path = tmp_dir.join(asset);
    let extract_dir = tmp_dir.join("extract");
    let _ = fs::create_dir_all(&extract_dir);

    let result = (|| -> Result<(), String> {
        let sums = fetch_text(&format!("{base_url}/SHA256SUMS.txt"))?;
        let expected = parse_sha256sums_line(&sums, asset)
            .ok_or_else(|| format!("checksum entry for {asset} missing in SHA256SUMS.txt"))?;
        if !json {
            println!("Downloading {asset} ({latest_tag})...");
        }
        download_file(&format!("{base_url}/{asset}"), &archive_path)?;
        let actual = compute_sha256(&archive_path)?;
        if actual != expected {
            return Err(format!(
                "SHA-256 mismatch for {asset} (expected {expected}, got {actual})"
            ));
        }

        #[cfg(not(windows))]
        let status = Command::new("tar")
            .args([
                "-xzf",
                &archive_path.to_string_lossy(),
                "-C",
                &extract_dir.to_string_lossy(),
            ])
            .status()
            .map_err(|e| format!("failed to run tar: {e}"))?;
        #[cfg(windows)]
        let status = Command::new("powershell")
            .args([
                "-NoProfile",
                "-Command",
                &format!(
                    "Expand-Archive -Path '{}' -DestinationPath '{}' -Force",
                    archive_path.to_string_lossy().replace('\'', "''"),
                    extract_dir.to_string_lossy().replace('\'', "''")
                ),
            ])
            .status()
            .map_err(|e| format!("failed to extract archive: {e}"))?;
        if !status.success() {
            return Err("failed to extract release archive".to_string());
        }

        let bin_name = if cfg!(windows) { "oktin.exe" } else { "oktin" };
        let edge_name = if cfg!(windows) {
            "oktin-edge.exe"
        } else {
            "oktin-edge"
        };
        let new_bin = extract_dir.join(bin_name);
        if !new_bin.is_file() {
            return Err(format!("archive missing {bin_name}"));
        }
        let check = Command::new(&new_bin)
            .arg("--version")
            .output()
            .map_err(|e| format!("failed to verify new binary: {e}"))?;
        if !check.status.success() {
            return Err("new binary failed --version smoke check".to_string());
        }

        let cur_exe = env::current_exe().map_err(|e| format!("cannot locate current exe: {e}"))?;
        swap_binary(&new_bin, &cur_exe)?;
        let new_edge = extract_dir.join(edge_name);
        if new_edge.is_file()
            && let Some(dir) = cur_exe.parent()
        {
            let dst_edge = dir.join(edge_name);
            let _ = swap_binary(&new_edge, &dst_edge);
        }
        Ok(())
    })();
    let _ = fs::remove_dir_all(&tmp_dir);

    match result {
        Ok(()) => {
            if json {
                println!(
                    "{{\"status\":\"updated\",\"from\":\"{current}\",\"to\":\"{latest_tag}\"}}"
                );
            } else {
                println!(
                    "Updated Oktin: v{current} -> {latest_tag}\nModels, caches, and settings were preserved."
                );
            }
        }
        Err(e) => {
            if json {
                println!(
                    "{{\"status\":\"error\",\"current\":\"{current}\",\"error\":\"{}\"}}",
                    oktin_ipc::escape_json(&e)
                );
            } else {
                eprintln!("Update failed (previous binary preserved): {e}");
            }
            process::exit(1);
        }
    }
}

pub fn cmd_config(args: &[String]) {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        let _ = super::help::print_command_help("config");
        return;
    }
    let json = args.iter().any(|a| a == "--json");
    let hw = oktin_hw::HardwareProfile::detect();
    let sock = oktin_ipc::default_socket_path();
    let default_serve_dev = if cfg!(any(feature = "cuda", feature = "rocm")) {
        "auto"
    } else {
        "cpu"
    };
    let models_dir: PathBuf = if cfg!(windows) {
        env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."))
            .join("oktin")
            .join("models")
    } else {
        env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".local/share/oktin/models")
    };
    let active_env: Vec<String> = [
        "OKTIN_OFFLINE",
        "OKTIN_SOCKET",
        "OKTIN_KV_QUANT",
        "OKTIN_SPECULATIVE",
        "OKTIN_ZDR_MODE",
        "OKTIN_MAX_CONCURRENT",
    ]
    .into_iter()
    .filter_map(|k| {
        env::var(k)
            .ok()
            .filter(|v| !v.is_empty())
            .map(|v| format!("{k}={v}"))
    })
    .collect();

    if json {
        let env_json = active_env
            .iter()
            .map(|s| format!("\"{}\"", oktin_ipc::escape_json(s)))
            .collect::<Vec<_>>()
            .join(",");
        println!(
            "{{\"version\":\"{}\",\"os\":\"{}\",\"arch\":\"{}\",\"hot_ram_budget_mb\":{},\"run_defaults\":{{\"device\":\"auto\",\"quant\":\"q4\",\"kv\":\"k8v4\",\"ctx\":2048}},\"serve_defaults\":{{\"device\":\"{default_serve_dev}\",\"zdr_mode\":\"strict\"}},\"models_dir\":\"{}\",\"socket\":\"{}\",\"env_overrides\":[{env_json}]}}",
            oktin_daemon::DISPLAY_VERSION,
            env::consts::OS,
            env::consts::ARCH,
            hw.budget.hot_ram_budget_mb,
            oktin_ipc::escape_json(&models_dir.to_string_lossy()),
            oktin_ipc::escape_json(&sock.to_string_lossy()),
        );
    } else {
        println!(
            "Oktin v{} ({}/{})\n\
             Models dir     : {}\n\
             Socket         : {}\n\
             Hot RAM budget : {} MiB\n\
             Run defaults   : device=auto quant=q4 kv=k8v4 ctx=2048\n\
             Serve defaults : device={default_serve_dev} zdr_mode=strict\n\
             Env overrides  : {}",
            oktin_daemon::DISPLAY_VERSION,
            env::consts::OS,
            env::consts::ARCH,
            models_dir.display(),
            sock.display(),
            hw.budget.hot_ram_budget_mb,
            if active_env.is_empty() {
                "none".to_string()
            } else {
                active_env.join(", ")
            }
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_version_and_asset_helpers() {
        assert!(is_newer_version("0.1.4.4", "v0.1.4.5"));
        assert!(is_newer_version("0.1.4.4-130-g113cf18", "v0.1.4.5"));
        assert!(!is_newer_version("0.1.4.5", "v0.1.4.5"));
        assert!(!is_newer_version("0.2.0", "v0.1.9"));

        assert_eq!(
            select_update_asset("linux", "x86_64", false),
            Some("oktin-linux-x86_64.tar.gz")
        );
        assert_eq!(
            select_update_asset("linux", "x86_64", true),
            Some("oktin-linux-x86_64-musl.tar.gz")
        );
        assert_eq!(
            select_update_asset("macos", "aarch64", false),
            Some("oktin-macos-aarch64.tar.gz")
        );
        assert_eq!(
            select_update_asset("windows", "x86_64", false),
            Some("oktin-windows-x86_64.zip")
        );
        assert_eq!(select_update_asset("freebsd", "x86_64", false), None);

        let sums = "abcd1234  oktin-linux-x86_64.tar.gz\nefff5678 *oktin-windows-x86_64.zip\n";
        assert_eq!(
            parse_sha256sums_line(sums, "oktin-linux-x86_64.tar.gz").as_deref(),
            Some("abcd1234")
        );
        assert_eq!(
            parse_sha256sums_line(sums, "oktin-windows-x86_64.zip").as_deref(),
            Some("efff5678")
        );
        assert_eq!(
            parse_release_tag_from_json(r#"{"tag_name": "v0.1.4.6", "draft": false}"#).as_deref(),
            Some("v0.1.4.6")
        );
    }
}
