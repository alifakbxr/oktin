#[cfg(feature = "cuda")]
use oktin_cuda::resident::{
    CpuLayer, DeviceBuf, DeviceWeight, ResidentConfig, ResidentCudaEngine, ResidentLayerWeights,
};
#[cfg(feature = "cuda")]
use oktin_loader::{AdviceHint, ModelFormatLoader};

#[cfg(feature = "cuda")]
pub fn load_resident_cuda(
    loader: &dyn ModelFormatLoader,
    max_seq: usize,
    use_q4: bool,
    gpu_layer_limit: Option<usize>,
) -> Result<ResidentCudaEngine, String> {
    let entries = loader.tensor_entries();
    let meta = loader.metadata();

    let find = |candidates: &[&str]| -> Result<&oktin_loader::TensorEntry, String> {
        for c in candidates {
            if let Some(e) = entries.iter().find(|e| e.name == *c) {
                return Ok(e);
            }
        }
        Err(format!("missing tensor: {}", candidates.join(", ")))
    };

    let upload_buf = |name_candidates: &[&str]| -> Result<DeviceBuf, String> {
        let e = find(name_candidates)?;
        let bytes = loader
            .weights_slice(&e.name)
            .map_err(|err| format!("read {}: {err}", e.name))?;
        let res = DeviceBuf::upload_bytes(bytes).map_err(|err| format!("upload {}: {err}", e.name));
        let _ = loader.advise_tensor(&e.name, AdviceHint::DontNeed);
        res
    };

    let upload_weight = |name_candidates: &[&str]| -> Result<DeviceWeight, String> {
        let e = find(name_candidates)?;
        let bytes = loader
            .weights_slice(&e.name)
            .map_err(|err| format!("read {}: {err}", e.name))?;
        let res = if use_q4 && e.shape.len() == 2 {
            DeviceWeight::upload_q4_from_bf16(bytes, e.shape[0], e.shape[1])
                .map_err(|err| format!("upload q4 {}: {err}", e.name))
        } else {
            DeviceWeight::upload_bf16(bytes).map_err(|err| format!("upload bf16 {}: {err}", e.name))
        };
        // Immediately advise OS to drop mmap backing pages so host VmRSS stays low (~500 MB)
        let _ = loader.advise_tensor(&e.name, AdviceHint::DontNeed);
        res
    };

    let upload_opt_buf = |name: &str| -> Result<Option<DeviceBuf>, String> {
        if entries.iter().any(|e| e.name == name) {
            let bytes = loader
                .weights_slice(name)
                .map_err(|err| format!("read {name}: {err}"))?;
            let res = DeviceBuf::upload_bytes(bytes).map_err(|err| format!("upload {name}: {err}"));
            let _ = loader.advise_tensor(name, AdviceHint::DontNeed);
            Ok(Some(res?))
        } else {
            Ok(None)
        }
    };

    let hidden = meta.hidden_size as usize;
    let vocab = meta.vocab_size as usize;
    let n_layers = meta.layer_count as usize;
    let gpu_layers = gpu_layer_limit.unwrap_or(n_layers).min(n_layers);
    let rms_eps = if meta.rms_norm_eps > 0.0 {
        meta.rms_norm_eps
    } else {
        1e-6
    };
    let rope_theta = if meta.rope_theta > 0.0 {
        meta.rope_theta
    } else {
        1_000_000.0
    };

    let q0 = find(&["model.layers.0.self_attn.q_proj.weight"])?;
    let k0 = find(&["model.layers.0.self_attn.k_proj.weight"])?;
    let g0 = find(&["model.layers.0.mlp.gate_proj.weight"])?;
    let q_dim = q0.shape.first().copied().unwrap_or(hidden);
    let kv_dim = k0.shape.first().copied().unwrap_or(hidden);
    let inter_dim = g0.shape.first().copied().unwrap_or(hidden * 2);

    let num_heads = if meta.num_attention_heads > 0 {
        meta.num_attention_heads as usize
    } else {
        (q_dim / 128).max(1)
    };
    let head_dim = (q_dim / num_heads).max(1);
    let num_kv_heads = if meta.num_key_value_heads > 0 {
        meta.num_key_value_heads as usize
    } else {
        (kv_dim / head_dim).max(1)
    };

    let embed_w = upload_weight(&["model.embed_tokens.weight", "embed_tokens.weight"])?;
    let final_norm_w = upload_buf(&["model.norm.weight", "norm.weight"])?;
    let lm_head_w = if entries.iter().any(|e| e.name == "lm_head.weight") {
        Some(upload_weight(&["lm_head.weight"])?)
    } else {
        None
    };

    let mut layers = Vec::with_capacity(gpu_layers);
    for l in 0..gpu_layers {
        layers.push(ResidentLayerWeights {
            in_norm: upload_buf(&[&format!("model.layers.{l}.input_layernorm.weight")])?,
            q_w: upload_weight(&[&format!("model.layers.{l}.self_attn.q_proj.weight")])?,
            q_b: upload_opt_buf(&format!("model.layers.{l}.self_attn.q_proj.bias"))?,
            k_w: upload_weight(&[&format!("model.layers.{l}.self_attn.k_proj.weight")])?,
            k_b: upload_opt_buf(&format!("model.layers.{l}.self_attn.k_proj.bias"))?,
            v_w: upload_weight(&[&format!("model.layers.{l}.self_attn.v_proj.weight")])?,
            v_b: upload_opt_buf(&format!("model.layers.{l}.self_attn.v_proj.bias"))?,
            o_w: upload_weight(&[&format!("model.layers.{l}.self_attn.o_proj.weight")])?,
            post_norm: upload_buf(&[&format!("model.layers.{l}.post_attention_layernorm.weight")])?,
            gate_w: upload_weight(&[&format!("model.layers.{l}.mlp.gate_proj.weight")])?,
            up_w: upload_weight(&[&format!("model.layers.{l}.mlp.up_proj.weight")])?,
            down_w: upload_weight(&[&format!("model.layers.{l}.mlp.down_proj.weight")])?,
        });
    }

    let mut cpu_layers = Vec::with_capacity(n_layers.saturating_sub(gpu_layers));
    for l in gpu_layers..n_layers {
        cpu_layers.push(CpuLayer::load(loader, l, use_q4)?);
    }

    let cfg = ResidentConfig {
        hidden,
        q_dim,
        kv_dim,
        inter_dim,
        vocab,
        num_heads,
        num_kv_heads,
        head_dim,
        rms_eps,
        rope_theta,
        max_seq,
    };

    let mut engine = ResidentCudaEngine::new(cfg, embed_w, final_norm_w, lm_head_w, layers)
        .map_err(|e| format!("ResidentCudaEngine init failed: {e}"))?;
    if !cpu_layers.is_empty() {
        engine.set_cpu_layers(cpu_layers);
    }
    let _ = engine.warmup_graphs();
    Ok(engine)
}
