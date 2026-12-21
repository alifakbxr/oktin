use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_nvcc() -> Option<PathBuf> {
    if let Ok(cuda_home) = env::var("CUDA_HOME") {
        let p = Path::new(&cuda_home).join("bin/nvcc");
        if p.exists() {
            return Some(p);
        }
    }
    for candidate in [
        "/usr/local/cuda-13.2/bin/nvcc",
        "/usr/local/cuda/bin/nvcc",
        "/usr/bin/nvcc",
    ] {
        let p = Path::new(candidate);
        if p.exists() {
            return Some(p.to_path_buf());
        }
    }
    None
}

fn main() {
    println!("cargo:rerun-if-changed=kernels/oktin_kernels.cu");
    println!("cargo:rerun-if-env-changed=OKTIN_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");

    if env::var("CARGO_FEATURE_CUDA").is_err() {
        return;
    }

    let nvcc = find_nvcc().expect(
        "CUDA feature enabled but nvcc was not found. Set CUDA_HOME or install CUDA toolkit.",
    );
    let arch = env::var("OKTIN_CUDA_ARCH").unwrap_or_else(|_| "sm_86".to_string());
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let obj_path = out_dir.join("oktin_kernels.o");
    let lib_path = out_dir.join("liboktin_kernels.a");

    let status = Command::new(&nvcc)
        .args([
            "-O3",
            "--use_fast_math",
            &format!("-arch={arch}"),
            "-Xcompiler",
            "-fPIC",
            "-c",
            "kernels/oktin_kernels.cu",
            "-o",
        ])
        .arg(&obj_path)
        .status()
        .expect("failed to invoke nvcc");
    assert!(
        status.success(),
        "nvcc compilation of oktin_kernels.cu failed"
    );

    let ar_status = Command::new("ar")
        .args(["crs"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("failed to invoke ar");
    assert!(
        ar_status.success(),
        "ar archiving of liboktin_kernels.a failed"
    );

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=oktin_kernels");

    for lib_dir in ["/usr/local/cuda-13.2/lib64", "/usr/local/cuda/lib64"] {
        if Path::new(lib_dir).exists() {
            println!("cargo:rustc-link-search=native={lib_dir}");
            break;
        }
    }
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
