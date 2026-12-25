//! NVRTC runtime PTX disk-cache helper for zero-`nvcc` binary distribution.
//!
//! Stores compiled PTX keyed by `(compute_cap, FNV-1a(source))` inside
//! `${XDG_CACHE_HOME:-$HOME/.cache}/oktin/kernels/` so first-run compilation is cached.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// Computes a deterministic 64-bit FNV-1a hash of CUDA kernel source bytes.
pub fn fnv1a_source_hash(src: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in src {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Returns the default PTX cache directory (`$XDG_CACHE_HOME/oktin/kernels` or `~/.cache/...`).
pub fn default_ptx_cache_dir() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("oktin").join("kernels");
        }
    }
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        return PathBuf::from(home)
            .join(".cache")
            .join("oktin")
            .join("kernels");
    }
    std::env::temp_dir().join("oktin-kernels")
}

/// Builds the deterministic PTX cache file path for `arch` (e.g. `sm_86`) and kernel source.
pub fn ptx_cache_path(cache_dir: &Path, arch: &str, kernel_src: &[u8]) -> PathBuf {
    let mut safe_arch: String = arch
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    if safe_arch.is_empty() {
        safe_arch.push_str("unknown");
    }
    let hash = fnv1a_source_hash(kernel_src);
    cache_dir.join(format!("{safe_arch}-{hash:016x}.ptx"))
}

/// Loads cached PTX bytes if present.
pub fn load_cached_ptx(path: &Path) -> Option<Vec<u8>> {
    let bytes = fs::read(path).ok()?;
    if bytes.is_empty() {
        None
    } else {
        Some(bytes)
    }
}

/// Atomically writes compiled PTX bytes to the cache file via a unique `.tmp` + rename.
pub fn save_cached_ptx(path: &Path, ptx: &[u8]) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
        }
    }
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let tmp = path.with_extension(format!("ptx.{}.{nanos}.tmp", std::process::id()));
    if let Err(e) = fs::write(&tmp, ptx) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

/// Checks whether a runtime NVRTC shared library (`libnvrtc.so`) is loadable on this host.
#[cfg(all(unix, feature = "nvrtc"))]
pub fn is_nvrtc_runtime_available() -> bool {
    use std::ffi::CString;
    extern "C" {
        fn dlopen(
            filename: *const std::os::raw::c_char,
            flags: std::os::raw::c_int,
        ) -> *mut std::ffi::c_void;
        fn dlclose(handle: *mut std::ffi::c_void) -> std::os::raw::c_int;
    }
    const RTLD_LAZY: std::os::raw::c_int = 1;
    for candidate in ["libnvrtc.so", "libnvrtc.so.12", "libnvrtc.so.13"] {
        if let Ok(name) = CString::new(candidate) {
            // SAFETY: Standard POSIX dlopen probe; handle is closed immediately if non-null.
            let handle = unsafe { dlopen(name.as_ptr(), RTLD_LAZY) };
            if !handle.is_null() {
                unsafe {
                    dlclose(handle);
                }
                return true;
            }
        }
    }
    false
}

/// Compiles CUDA C++ source in-memory to PTX via `libnvrtc.so` when available,
/// caching the result at [`ptx_cache_path`]. Returns `Err` cleanly if NVRTC is unavailable
/// or compilation fails (including the NVRTC compiler log).
#[cfg(all(unix, feature = "nvrtc"))]
pub fn compile_to_ptx_cached(
    cache_dir: &Path,
    arch: &str,
    kernel_src: &str,
) -> Result<Vec<u8>, String> {
    use std::ffi::{CStr, CString};
    use std::os::raw::{c_char, c_int, c_void};

    let path = ptx_cache_path(cache_dir, arch, kernel_src.as_bytes());
    if let Some(cached) = load_cached_ptx(&path) {
        return Ok(cached);
    }

    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    type NvrtcProgram = *mut c_void;
    type FnCreate = unsafe extern "C" fn(
        prog: *mut NvrtcProgram,
        src: *const c_char,
        name: *const c_char,
        num_headers: c_int,
        headers: *const *const c_char,
        include_names: *const *const c_char,
    ) -> c_int;
    type FnCompile = unsafe extern "C" fn(
        prog: NvrtcProgram,
        num_opts: c_int,
        opts: *const *const c_char,
    ) -> c_int;
    type FnGetSize = unsafe extern "C" fn(prog: NvrtcProgram, size_ret: *mut usize) -> c_int;
    type FnGetBuf = unsafe extern "C" fn(prog: NvrtcProgram, buf: *mut c_char) -> c_int;
    type FnDestroy = unsafe extern "C" fn(prog: *mut NvrtcProgram) -> c_int;

    struct DlGuard(*mut c_void);
    impl Drop for DlGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: Handle came from `dlopen` and is non-null.
                unsafe {
                    dlclose(self.0);
                }
            }
        }
    }

    struct ProgGuard {
        prog: NvrtcProgram,
        destroy: FnDestroy,
    }
    impl Drop for ProgGuard {
        fn drop(&mut self) {
            if !self.prog.is_null() {
                // SAFETY: `prog` came from `nvrtcCreateProgram` and `destroy` from `dlsym`.
                unsafe {
                    (self.destroy)(&mut self.prog);
                }
            }
        }
    }

    const RTLD_LAZY: c_int = 1;
    let mut handle = std::ptr::null_mut();
    for candidate in ["libnvrtc.so", "libnvrtc.so.12", "libnvrtc.so.13"] {
        if let Ok(name) = CString::new(candidate) {
            // SAFETY: Valid NUL-terminated library name.
            let h = unsafe { dlopen(name.as_ptr(), RTLD_LAZY) };
            if !h.is_null() {
                handle = h;
                break;
            }
        }
    }
    if handle.is_null() {
        return Err("libnvrtc.so not available on this host".to_string());
    }
    let _dl_guard = DlGuard(handle);

    let load_sym = |sym: &str| -> Result<*mut c_void, String> {
        let cs = CString::new(sym).map_err(|e| format!("invalid symbol '{sym}': {e}"))?;
        // SAFETY: `handle` is open and `cs` is NUL-terminated.
        let ptr = unsafe { dlsym(handle, cs.as_ptr()) };
        if ptr.is_null() {
            Err(format!("missing NVRTC symbol '{sym}'"))
        } else {
            Ok(ptr)
        }
    };

    // SAFETY: Function pointer signatures match NVIDIA NVRTC C API.
    let (create, compile, get_log_size, get_log, get_ptx_size, get_ptx, destroy) = unsafe {
        (
            std::mem::transmute::<*mut c_void, FnCreate>(load_sym("nvrtcCreateProgram")?),
            std::mem::transmute::<*mut c_void, FnCompile>(load_sym("nvrtcCompileProgram")?),
            std::mem::transmute::<*mut c_void, FnGetSize>(load_sym("nvrtcGetProgramLogSize")?),
            std::mem::transmute::<*mut c_void, FnGetBuf>(load_sym("nvrtcGetProgramLog")?),
            std::mem::transmute::<*mut c_void, FnGetSize>(load_sym("nvrtcGetPTXSize")?),
            std::mem::transmute::<*mut c_void, FnGetBuf>(load_sym("nvrtcGetPTX")?),
            std::mem::transmute::<*mut c_void, FnDestroy>(load_sym("nvrtcDestroyProgram")?),
        )
    };

    let src_c = CString::new(kernel_src).map_err(|e| format!("invalid CUDA source: {e}"))?;
    let name_c = CString::new("oktin_kernels.cu").map_err(|e| e.to_string())?;
    let mut prog: NvrtcProgram = std::ptr::null_mut();
    // SAFETY: All pointers are valid NUL-terminated strings or null header lists.
    let rc_create = unsafe {
        create(
            &mut prog,
            src_c.as_ptr(),
            name_c.as_ptr(),
            0,
            std::ptr::null(),
            std::ptr::null(),
        )
    };
    if rc_create != 0 || prog.is_null() {
        return Err(format!("nvrtcCreateProgram failed (rc={rc_create})"));
    }
    let _prog_guard = ProgGuard { prog, destroy };

    let digits: String = arch
        .trim_start_matches("sm_")
        .trim_start_matches("compute_")
        .chars()
        .filter(|c| c.is_ascii_digit())
        .collect();
    let compute_arch = if digits.len() >= 2 {
        format!("compute_{digits}")
    } else {
        "compute_75".to_string()
    };
    let opt_arch =
        CString::new(format!("--gpu-architecture={compute_arch}")).map_err(|e| e.to_string())?;
    let opts = [opt_arch.as_ptr()];

    // SAFETY: `prog` is valid and `opts` holds valid NUL-terminated C strings.
    let rc_compile = unsafe { compile(prog, opts.len() as c_int, opts.as_ptr()) };
    if rc_compile != 0 {
        let mut log_size = 0usize;
        // SAFETY: Querying program log size and contents for a valid program.
        let log = unsafe {
            if get_log_size(prog, &mut log_size) == 0 && log_size > 1 {
                let mut buf = vec![0u8; log_size];
                if get_log(prog, buf.as_mut_ptr() as *mut c_char) == 0 {
                    CStr::from_bytes_until_nul(&buf)
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_default()
                } else {
                    String::new()
                }
            } else {
                String::new()
            }
        };
        return Err(format!(
            "nvrtcCompileProgram failed for {compute_arch} (rc={rc_compile}): {log}"
        ));
    }

    let mut ptx_size = 0usize;
    // SAFETY: Valid compiled program handle.
    let rc_sz = unsafe { get_ptx_size(prog, &mut ptx_size) };
    if rc_sz != 0 || ptx_size == 0 {
        return Err(format!("nvrtcGetPTXSize failed (rc={rc_sz})"));
    }
    let mut ptx = vec![0u8; ptx_size];
    // SAFETY: `ptx` has capacity `ptx_size` as reported by `nvrtcGetPTXSize`.
    let rc_ptx = unsafe { get_ptx(prog, ptx.as_mut_ptr() as *mut c_char) };
    if rc_ptx != 0 {
        return Err(format!("nvrtcGetPTX failed (rc={rc_ptx})"));
    }
    if ptx.last() == Some(&0) {
        ptx.pop();
    }
    let _ = save_cached_ptx(&path, &ptx);
    Ok(ptx)
}

#[cfg(not(all(unix, feature = "nvrtc")))]
pub fn is_nvrtc_runtime_available() -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ptx_cache_key_and_roundtrip() {
        let dir = std::env::temp_dir().join(format!(
            "oktin-nvrtc-test-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let src = b"extern \"C\" __global__ void k() {}";
        let p = ptx_cache_path(&dir, "sm_86", src);
        assert!(p.to_string_lossy().contains("sm_86-"));
        assert!(load_cached_ptx(&p).is_none());

        save_cached_ptx(&p, b".version 8.0\n.target sm_86\n").expect("save");
        assert_eq!(
            load_cached_ptx(&p).expect("load"),
            b".version 8.0\n.target sm_86\n"
        );
        let fallback = ptx_cache_path(&dir, "!!!", src);
        assert!(fallback.to_string_lossy().contains("unknown-"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_nvrtc_runtime_probe_and_cache_hit() {
        let _avail = is_nvrtc_runtime_available();
        #[cfg(all(unix, feature = "nvrtc"))]
        {
            let dir = std::env::temp_dir().join(format!(
                "oktin-nvrtc-cache-hit-{}",
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos()
            ));
            let src = "extern \"C\" __global__ void noop() {}";
            let p = ptx_cache_path(&dir, "sm_86", src.as_bytes());
            save_cached_ptx(&p, b".version 8.0\n").expect("save");
            let hit = compile_to_ptx_cached(&dir, "sm_86", src).expect("cache hit");
            assert_eq!(hit, b".version 8.0\n");
            let miss = compile_to_ptx_cached(&dir, "sm_75", src);
            if is_nvrtc_runtime_available() {
                let ptx = miss.expect("live NVRTC compile on host with libnvrtc.so");
                assert!(!ptx.is_empty());
            } else {
                assert!(miss.is_err());
            }
            let _ = fs::remove_dir_all(&dir);
        }
    }
}
