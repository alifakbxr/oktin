use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

const SHADERS: &[&str] = &[
    "q4_gemv",
    "rmsnorm",
    "embed_lookup",
    "residual_add_rmsnorm",
    "quantize_act_q8",
    "gemm_prefill",
    "qkv_proj_fused",
    "swiglu_fused",
    "rope_apply",
    "kv_append",
    "attention_decode",
    "attention_prefill",
    "mla_absorb_kv",
    "moe_route_gather",
    "logits_proj",
    "rep_penalty",
    "argmax_sample",
    "device_sync_and_mem",
];

fn compile_spv(src: &str, out: &Path) {
    if let Ok(status) = Command::new("glslangValidator")
        .args(["-V", "--target-env", "vulkan1.3", src, "-o"])
        .arg(out)
        .status()
    {
        if status.success() {
            return;
        }
    }
    if let Ok(status) = Command::new("glslc")
        .args(["--target-env=vulkan1.3", src, "-o"])
        .arg(out)
        .status()
    {
        if status.success() {
            return;
        }
    }
    panic!(
        "Failed to compile Vulkan shader {src} to SPIR-V. Install glslang-tools (glslangValidator) or shaderc (glslc)."
    );
}

fn main() {
    for name in SHADERS {
        println!("cargo:rerun-if-changed=../../backends/vulkan/{name}.comp");
    }

    if env::var_os("CARGO_FEATURE_VULKAN").is_none() {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    for name in SHADERS {
        let src = format!("../../backends/vulkan/{name}.comp");
        compile_spv(&src, &out_dir.join(format!("{name}.spv")));
    }
}
