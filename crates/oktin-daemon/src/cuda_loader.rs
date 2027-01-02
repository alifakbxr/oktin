#[cfg(feature = "cuda")]
use oktin_cuda::resident::{
    DeviceBuf, DeviceWeight, ResidentConfig, ResidentCudaEngine, ResidentLayerWeights,
};
#[cfg(feature = "cuda")]
use oktin_loader::{AdviceHint, ModelFormatLoader, TensorDtype};

#[cfg(feature = "cuda")]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x03FF) as u32;
    let f_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13)
    };
    f32::from_bits(f_bits)
}

#[cfg(feature = "cuda")]
fn to_bf16_bytes<'a>(
    name: &str,
    dtype: TensorDtype,
    raw: &'a [u8],
) -> Result<std::borrow::Cow<'a, [u8]>, String> {
    match dtype {
        TensorDtype::BF16 => Ok(std::borrow::Cow::Borrowed(raw)),
        TensorDtype::F16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(format!(
                    "tensor '{name}' has odd F16 byte length {}",
                    raw.len()
                ));
            }
            let mut out = Vec::with_capacity(raw.len());
            for chunk in raw.as_chunks::<2>().0 {
                let f = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                let bf = oktin_cuda::resident::f32_to_bf16_bits(f);
                out.extend_from_slice(&bf.to_le_bytes());
            }
            Ok(std::borrow::Cow::Owned(out))
        }
        TensorDtype::F32 => {
            if !raw.len().is_multiple_of(4) {
                return Err(format!(
                    "tensor '{name}' has invalid F32 byte length {}",
                    raw.len()
                ));
            }
            let mut out = Vec::with_capacity(raw.len() / 2);
            for chunk in raw.as_chunks::<4>().0 {
                let f = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let bf = oktin_cuda::resident::f32_to_bf16_bits(f);
                out.extend_from_slice(&bf.to_le_bytes());
            }
            Ok(std::borrow::Cow::Owned(out))
        }
        other => Err(format!(
            "unsupported tensor dtype '{other:?}' for '{name}' on CUDA backend (expected BF16, F16, or F32)"
        )),
    }
}

#[cfg(feature = "cuda")]
pub fn load_resident_cuda_with_kv_quant(
    loader: &dyn ModelFormatLoader,
    max_seq: usize,
    use_q4: bool,
    gpu_layer_limit: Option<usize>,
    kv_quant: oktin_protocol::KvMode,
) -> Result<ResidentCudaEngine, String> {
    load_resident_cuda_with_options(loader, max_seq, use_q4, gpu_layer_limit, kv_quant, None)
}

#[cfg(feature = "cuda")]
pub fn load_resident_cuda_with_options(
    loader: &dyn ModelFormatLoader,
    max_seq: usize,
    use_q4: bool,
    gpu_layer_limit: Option<usize>,
    kv_quant: oktin_protocol::KvMode,
    cache_tag: Option<&str>,
) -> Result<ResidentCudaEngine, String> {
    load_resident_cuda_with_options_and_label(
        loader,
        max_seq,
        use_q4,
        gpu_layer_limit,
        kv_quant,
        cache_tag,
        "GPU",
    )
}

#[cfg(feature = "cuda")]
pub fn load_resident_cuda_with_options_and_label(
    loader: &dyn ModelFormatLoader,
    max_seq: usize,
    use_q4: bool,
    gpu_layer_limit: Option<usize>,
    kv_quant: oktin_protocol::KvMode,
    cache_tag: Option<&str>,
    gpu_progress_label: &'static str,
) -> Result<ResidentCudaEngine, String> {
    use oktin_loader::q4_cache::{
        AsyncQ4CacheWriter, Q4CacheEntry, Q4CacheMetadata, Q4CacheMmap, compute_fingerprint,
        default_q4_cache_dir,
    };

    let quant_policy = crate::cold_load::QuantDevicePolicy::from_env()?;
    let t_load_start = std::time::Instant::now();
    let timings = std::cell::RefCell::new(oktin_core::cpu_engine::LoadPhaseTimings::default());
    let entries = loader.tensor_entries();
    let meta = loader.metadata();
    let n_layers = meta.layer_count as usize;
    let gpu_layers = gpu_layer_limit.unwrap_or(n_layers).min(n_layers);
    let total_tensor_bytes: u64 = entries.iter().map(|e| e.byte_len as u64).sum();
    // Device-agnostic cache key: GPU IEEE-754 Q4_G64 is bit-exact with CPU oktin-quant,
    // so existing `.oktin` caches, CPU, Hybrid, and CUDA loads share one file seamlessly.
    let cache_fp = cache_tag
        .filter(|_| use_q4)
        .map(|tag| compute_fingerprint(tag, total_tensor_bytes, entries.len() as u32));
    let cache_path = cache_fp.map(|fp| default_q4_cache_dir().join(format!("{fp:016x}.oktin")));
    let verify_cache = std::env::var("OKTIN_VERIFY_CACHE")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let q4_cache = match (cache_fp, cache_path.as_ref()) {
        (Some(fp), Some(path)) if path.is_file() => {
            Q4CacheMmap::open_with_options(path, fp, verify_cache).ok()
        }
        _ => None,
    };
    let cache_writer: std::cell::RefCell<Option<AsyncQ4CacheWriter>> =
        std::cell::RefCell::new(match (cache_fp, cache_path.as_ref(), q4_cache.is_none()) {
            (Some(fp), Some(path), true) => {
                AsyncQ4CacheWriter::create(path, fp, Q4CacheMetadata::default()).ok()
            }
            _ => None,
        });

    let max_tensor_bf16_bytes: u64 = entries
        .iter()
        .filter(|e| e.shape.len() == 2)
        .map(|e| {
            (e.shape[0] as u64)
                .saturating_mul(e.shape[1] as u64)
                .saturating_mul(2)
        })
        .max()
        .unwrap_or(0);
    let sm_version = oktin_cuda::resident::cuda_sm_version()
        .ok()
        .filter(|&(maj, min)| maj >= 0 && min >= 0)
        .map(|(maj, min)| (maj as u32) * 10 + (min as u32))
        .unwrap_or(0);
    let free_vram_bytes = oktin_cuda::resident::cuda_current_device_free_vram_bytes().unwrap_or(0);
    let est_head_dim = meta.head_dim.unwrap_or_else(|| {
        (meta.hidden_size as usize)
            .checked_div((meta.num_attention_heads as usize).max(1))
            .unwrap_or(128)
            .max(1)
    }) as u64;
    let kv_elems = (max_seq as u64)
        .saturating_mul(meta.num_key_value_heads.max(1) as u64)
        .saturating_mul(est_head_dim)
        .saturating_mul(gpu_layers as u64);
    let est_kv_bytes: u64 = match kv_quant {
        oktin_protocol::KvMode::Bf16 => kv_elems.saturating_mul(4),
        oktin_protocol::KvMode::Q8 | oktin_protocol::KvMode::Affine8 => kv_elems.saturating_mul(2),
        oktin_protocol::KvMode::K8V4
        | oktin_protocol::KvMode::Turbo
        | oktin_protocol::KvMode::Affine4 => kv_elems.saturating_mul(3) / 2,
    };
    // Estimate GPU-resident Q4_G64 + BF16 scale footprint (17/64 of BF16-equivalent 2D bytes
    // scaled by GPU layer fraction, plus resident embed/lm_head headroom).
    let total_bf16_equiv_2d: u64 = entries
        .iter()
        .filter(|e| e.shape.len() == 2)
        .map(|e| {
            (e.shape[0] as u64)
                .saturating_mul(e.shape[1] as u64)
                .saturating_mul(2)
        })
        .sum();
    let gpu_frac_num = (gpu_layers as u64).min(n_layers.max(1) as u64);
    let gpu_frac_den = n_layers.max(1) as u64;
    let est_model_q4_bytes =
        total_bf16_equiv_2d.saturating_mul(17) / 64 * gpu_frac_num / gpu_frac_den;
    let est_prefill_scratch_bytes = (meta.hidden_size as u64)
        .saturating_mul(256)
        .saturating_mul(16)
        .max(64 * 1024 * 1024);
    // Warm `.oktin` cache hits require no quantization staging buffers; only admit on cold loads.
    let quant_backend = std::cell::Cell::new(if use_q4 && q4_cache.is_none() {
        crate::cold_load::admit_gpu_quantization(
            crate::cold_load::QuantAdmissionInput {
                cuda_available: sm_version > 0,
                sm_version,
                free_vram_bytes,
                model_q4_bytes: est_model_q4_bytes,
                kv_cache_bytes: est_kv_bytes,
                prefill_scratch_bytes: est_prefill_scratch_bytes,
                max_tensor_bf16_bytes,
                max_tensor_q4_bytes: max_tensor_bf16_bytes / 4,
                max_scales_bytes: max_tensor_bf16_bytes / 64,
            },
            quant_policy,
        )?
    } else {
        crate::cold_load::QuantBackend::Cpu
    });

    let find = |candidates: &[&str]| -> Result<&oktin_loader::TensorEntry, String> {
        for c in candidates {
            if let Some(e) = entries.iter().find(|e| e.name == *c) {
                return Ok(e);
            }
        }
        Err(format!("missing tensor: {}", candidates.join(", ")))
    };

    // Declare GPU weight containers *before* `uploader` so Rust's LIFO drop order
    // guarantees `PinnedH2DUploader::drop` syncs the upload stream before any `DeviceBuf`
    // is freed on an early `?` error path.
    let embed_w_slot: Option<DeviceWeight>;
    let final_norm_w_slot: Option<DeviceBuf>;
    let lm_head_w_slot: Option<DeviceWeight>;
    let score_head_slot: Option<(DeviceWeight, usize)>;
    // Only prefetch raw SafeTensors on cold loads; warm `.oktin` cache hits skip raw weights.
    let advise_safetensors = q4_cache.is_none() && !oktin_loader::release_weights_enabled();
    let layer_tensors = if advise_safetensors {
        oktin_core::cpu_engine::index_tensors_by_layer(entries, n_layers)
    } else {
        Vec::new()
    };
    let mut layers: Vec<ResidentLayerWeights> = Vec::with_capacity(gpu_layers);
    let (
        hidden,
        vocab,
        rms_eps,
        rope_theta,
        q_dim,
        kv_dim,
        num_heads,
        num_kv_heads,
        head_dim,
        inter_dim,
    ) = {
        let uploader = std::cell::RefCell::new(oktin_cuda::resident::PinnedH2DUploader::new().ok());
        let do_upload_bytes = |data: &[u8]| -> Result<DeviceBuf, oktin_cuda::CudaError> {
            if let Some(u) = uploader.borrow_mut().as_mut() {
                u.upload_bytes(data)
            } else {
                DeviceBuf::upload_bytes(data)
            }
        };
        let do_upload_bf16 = |data: &[u8]| -> Result<DeviceWeight, oktin_cuda::CudaError> {
            if let Some(u) = uploader.borrow_mut().as_mut() {
                u.upload_bf16(data)
            } else {
                DeviceWeight::upload_bf16(data)
            }
        };
        let do_upload_q4 =
            |packed: &[u8], scales: &[u8]| -> Result<DeviceWeight, oktin_cuda::CudaError> {
                if let Some(u) = uploader.borrow_mut().as_mut() {
                    u.upload_q4_raw(packed, scales)
                } else {
                    DeviceWeight::upload_q4_raw(packed, scales)
                }
            };

        let upload_buf = |name_candidates: &[&str]| -> Result<DeviceBuf, String> {
            let e = find(name_candidates)?;
            let t_read = std::time::Instant::now();
            let bytes = loader
                .weights_slice(&e.name)
                .map_err(|err| format!("read {}: {err}", e.name))?;
            let bf16 = to_bf16_bytes(&e.name, e.dtype, bytes)?;
            timings.borrow_mut().mmap_read += t_read.elapsed();
            let t_up = std::time::Instant::now();
            let res = do_upload_bytes(&bf16).map_err(|err| format!("upload {}: {err}", e.name));
            timings.borrow_mut().h2d_upload += t_up.elapsed();
            let _ = loader.advise_tensor(&e.name, AdviceHint::DontNeed);
            res
        };

        let progress_writer = crate::progress::ProgressWriter::from_env_stderr();
        let staging = std::cell::RefCell::new(oktin_cuda::resident::Q4UploadStaging::default());
        let gpu_quantizer = std::cell::RefCell::new(oktin_cuda::resident::GpuQ4Quantizer::new());
        let quantize_and_upload_2d = |logical_name: &str,
                                      bf16: &[u8],
                                      out_dim: usize,
                                      in_dim: usize,
                                      advise_name: Option<&str>|
         -> Result<DeviceWeight, String> {
            let mut st = staging.borrow_mut();
            let need_cache = cache_writer.borrow().is_some();
            if quant_backend.get() == crate::cold_load::QuantBackend::Gpu
                && in_dim.is_multiple_of(64)
            {
                let t_q = std::time::Instant::now();
                let gpu_res = gpu_quantizer.borrow_mut().quantize_bf16_to_device_weight(
                    bf16,
                    out_dim,
                    in_dim,
                    need_cache.then_some(&mut *st),
                );
                timings.borrow_mut().quantize += t_q.elapsed();
                match gpu_res {
                    Ok(weight) => {
                        if let Some(name) = advise_name {
                            let _ = loader.advise_tensor(name, AdviceHint::DontNeed);
                        }
                        if need_cache {
                            let mut cw = cache_writer.borrow_mut();
                            if let Some(writer) = cw.as_mut() {
                                let t_cw = std::time::Instant::now();
                                let res = writer.write_entry(&Q4CacheEntry {
                                    name: logical_name,
                                    out_dim,
                                    in_dim,
                                    q4_data: &st.packed,
                                    scales_bf16: &st.scales_bf16,
                                });
                                timings.borrow_mut().cache_write += t_cw.elapsed();
                                if let Err(err) = res {
                                    progress_writer.clear_for_signal();
                                    oktin_protocol::oktin_log!(
                                        oktin_protocol::LogLevel::Warn,
                                        "oktin-daemon",
                                        "q4_cache_write_failed",
                                        "Disabling Q4 cache writer after write error on {logical_name}: {err}"
                                    );
                                    *cw = None;
                                }
                            }
                        }
                        return Ok(weight);
                    }
                    Err(err) => {
                        gpu_quantizer.borrow_mut().clear_staging();
                        if quant_policy == crate::cold_load::QuantDevicePolicy::Gpu {
                            return Err(format!(
                                "OKTIN_QUANT_DEVICE=gpu quantization failed on {logical_name}: {err}"
                            ));
                        }
                        // Auto policy: free staging VRAM immediately, latch CPU fallback, and warn once.
                        quant_backend.set(crate::cold_load::QuantBackend::Cpu);
                        progress_writer.clear_for_signal();
                        oktin_protocol::oktin_log!(
                            oktin_protocol::LogLevel::Warn,
                            "oktin-daemon",
                            "gpu_quant_fallback_cpu",
                            "GPU quantization failed on {logical_name} ({err}); releasing staging VRAM and falling back to CPU quantization"
                        );
                    }
                }
            }
            let t_q = std::time::Instant::now();
            let quantized =
                oktin_cuda::resident::quantize_bf16_to_q4_g64_into(bf16, out_dim, in_dim, &mut st);
            timings.borrow_mut().quantize += t_q.elapsed();
            if quantized {
                if let Some(name) = advise_name {
                    let _ = loader.advise_tensor(name, AdviceHint::DontNeed);
                }
                let t_up = std::time::Instant::now();
                let uploaded = do_upload_q4(&st.packed, &st.scales_bf16)
                    .map_err(|err| format!("upload q4 {logical_name}: {err}"));
                timings.borrow_mut().h2d_upload += t_up.elapsed();
                if uploaded.is_ok() {
                    let mut cw = cache_writer.borrow_mut();
                    if let Some(writer) = cw.as_mut() {
                        let t_cw = std::time::Instant::now();
                        let res = writer.write_entry(&Q4CacheEntry {
                            name: logical_name,
                            out_dim,
                            in_dim,
                            q4_data: &st.packed,
                            scales_bf16: &st.scales_bf16,
                        });
                        timings.borrow_mut().cache_write += t_cw.elapsed();
                        if let Err(err) = res {
                            progress_writer.clear_for_signal();
                            oktin_protocol::oktin_log!(
                                oktin_protocol::LogLevel::Warn,
                                "oktin-daemon",
                                "q4_cache_write_failed",
                                "Disabling Q4 cache writer after write error on {logical_name}: {err}"
                            );
                            *cw = None;
                        }
                    }
                }
                uploaded
            } else {
                let t_up = std::time::Instant::now();
                let uploaded = do_upload_bf16(bf16)
                    .map_err(|err| format!("upload bf16 {logical_name}: {err}"));
                timings.borrow_mut().h2d_upload += t_up.elapsed();
                if let Some(name) = advise_name {
                    let _ = loader.advise_tensor(name, AdviceHint::DontNeed);
                }
                uploaded
            }
        };

        let upload_weight = |name_candidates: &[&str]| -> Result<DeviceWeight, String> {
            let e = find(name_candidates)?;
            if use_q4
                && e.shape.len() == 2
                && let Some(ref cache) = q4_cache
            {
                let t_hit = std::time::Instant::now();
                let hit = cache
                    .get(&e.name)
                    .filter(|(od, id, _, _)| *od == e.shape[0] && *id == e.shape[1]);
                timings.borrow_mut().mmap_read += t_hit.elapsed();
                if let Some((_, _, q4, scales)) = hit {
                    let t_up = std::time::Instant::now();
                    let res = do_upload_q4(q4, scales)
                        .map_err(|err| format!("upload cached q4 {}: {err}", e.name));
                    {
                        let mut lt = timings.borrow_mut();
                        lt.h2d_upload += t_up.elapsed();
                        lt.cache_hits += 1;
                    }
                    cache.advise_dont_need(&e.name);
                    return res;
                }
                timings.borrow_mut().cache_misses += 1;
            }
            let t_read = std::time::Instant::now();
            let bytes = loader
                .weights_slice(&e.name)
                .map_err(|err| format!("read {}: {err}", e.name))?;
            let bf16 = to_bf16_bytes(&e.name, e.dtype, bytes)?;
            timings.borrow_mut().mmap_read += t_read.elapsed();
            if use_q4 && e.shape.len() == 2 {
                quantize_and_upload_2d(&e.name, &bf16, e.shape[0], e.shape[1], Some(&e.name))
            } else {
                let t_up = std::time::Instant::now();
                let uploaded =
                    do_upload_bf16(&bf16).map_err(|err| format!("upload bf16 {}: {err}", e.name));
                timings.borrow_mut().h2d_upload += t_up.elapsed();
                let _ = loader.advise_tensor(&e.name, AdviceHint::DontNeed);
                uploaded
            }
        };

        let upload_opt_buf = |name: &str| -> Result<Option<DeviceBuf>, String> {
            if let Some(e) = entries.iter().find(|e| e.name == name) {
                let bytes = loader
                    .weights_slice(name)
                    .map_err(|err| format!("read {name}: {err}"))?;
                let bf16 = to_bf16_bytes(name, e.dtype, bytes)?;
                let res = do_upload_bytes(&bf16).map_err(|err| format!("upload {name}: {err}"));
                let _ = loader.advise_tensor(name, AdviceHint::DontNeed);
                Ok(Some(res?))
            } else {
                Ok(None)
            }
        };

        let hidden = meta.hidden_size as usize;
        let vocab = meta.vocab_size as usize;
        if hidden == 0 {
            return Err("invalid model config: hidden_size must be > 0".to_string());
        }
        if vocab == 0 {
            return Err("invalid model config: vocab_size must be > 0".to_string());
        }
        if max_seq == 0 {
            return Err("invalid model config: max_seq must be > 0".to_string());
        }
        let rms_eps = if meta.rms_norm_eps.is_finite() && meta.rms_norm_eps > 0.0 {
            meta.rms_norm_eps
        } else {
            1e-6
        };
        let rope_theta = if meta.rope_theta.is_finite() && meta.rope_theta > 0.0 {
            meta.rope_theta
        } else {
            1_000_000.0
        };

        let upload_weight_slice = |logical_name: &str,
                                   bf16: &[u8],
                                   out_dim: usize,
                                   in_dim: usize|
         -> Result<DeviceWeight, String> {
            if use_q4 && let Some(ref cache) = q4_cache {
                let t_hit = std::time::Instant::now();
                let hit = cache
                    .get(logical_name)
                    .filter(|(od, id, _, _)| *od == out_dim && *id == in_dim);
                timings.borrow_mut().mmap_read += t_hit.elapsed();
                if let Some((_, _, q4, scales)) = hit {
                    let t_up = std::time::Instant::now();
                    let res = do_upload_q4(q4, scales)
                        .map_err(|err| format!("upload cached q4 {logical_name}: {err}"));
                    {
                        let mut lt = timings.borrow_mut();
                        lt.h2d_upload += t_up.elapsed();
                        lt.cache_hits += 1;
                    }
                    cache.advise_dont_need(logical_name);
                    return res;
                }
                timings.borrow_mut().cache_misses += 1;
            }
            if use_q4 {
                return quantize_and_upload_2d(logical_name, bf16, out_dim, in_dim, None);
            }
            let t_up = std::time::Instant::now();
            let uploaded =
                do_upload_bf16(bf16).map_err(|err| format!("upload bf16 {logical_name}: {err}"));
            timings.borrow_mut().h2d_upload += t_up.elapsed();
            uploaded
        };

        let layer_prefix = if entries.iter().any(|e| e.name.starts_with("model.layers.")) {
            "model.layers."
        } else {
            "layers."
        };
        let shape0_opt = |name: &str| -> Option<usize> {
            entries
                .iter()
                .find(|e| e.name == name)
                .and_then(|e| e.shape.first().copied())
        };
        let (q_dim, kv_dim, num_heads, num_kv_heads, head_dim) = if let (Some(qd), Some(kvd)) = (
            shape0_opt(&format!("{layer_prefix}0.self_attn.q_proj.weight")),
            shape0_opt(&format!("{layer_prefix}0.self_attn.k_proj.weight")),
        ) {
            let nh = if meta.num_attention_heads > 0 {
                meta.num_attention_heads as usize
            } else {
                (qd / 128).max(1)
            };
            let hd = meta.head_dim.unwrap_or((qd / nh).max(1));
            let nkv = if meta.num_key_value_heads > 0 {
                meta.num_key_value_heads as usize
            } else {
                (kvd / hd).max(1)
            };
            (qd, kvd, nh, nkv, hd)
        } else if let Some(qkv_rows) =
            shape0_opt(&format!("{layer_prefix}0.self_attn.qkv_proj.weight"))
        {
            let nh = meta.num_attention_heads as usize;
            if nh == 0 {
                return Err("missing num_attention_heads for fused qkv_proj".to_string());
            }
            let nkv = if meta.num_key_value_heads > 0 {
                meta.num_key_value_heads as usize
            } else {
                nh
            };
            let hd = meta.head_dim.unwrap_or_else(|| (hidden / nh).max(1));
            let qd = nh * hd;
            let kvd = nkv * hd;
            if qkv_rows != qd + 2 * kvd {
                return Err(format!(
                    "fused qkv_proj row mismatch: got {qkv_rows}, expected {} ({qd}+2*{kvd})",
                    qd + 2 * kvd
                ));
            }
            (qd, kvd, nh, nkv, hd)
        } else {
            return Err(format!(
                "missing tensor: {layer_prefix}0.self_attn.q_proj.weight (or qkv_proj.weight)"
            ));
        };
        let inter_dim = if let Some(id) =
            shape0_opt(&format!("{layer_prefix}0.mlp.gate_proj.weight"))
        {
            id
        } else if let Some(gu) = shape0_opt(&format!("{layer_prefix}0.mlp.gate_up_proj.weight")) {
            if !gu.is_multiple_of(2) {
                return Err(format!("fused gate_up_proj has odd row count: {gu}"));
            }
            gu / 2
        } else {
            return Err(format!(
                "missing tensor: {layer_prefix}0.mlp.gate_proj.weight (or gate_up_proj.weight)"
            ));
        };

        embed_w_slot = Some(upload_weight(&[
            "model.embed_tokens.weight",
            "embed_tokens.weight",
        ])?);
        final_norm_w_slot = Some(upload_buf(&["model.norm.weight", "norm.weight"])?);
        lm_head_w_slot = if entries.iter().any(|e| e.name == "lm_head.weight") {
            Some(upload_weight(&["lm_head.weight"])?)
        } else {
            None
        };
        score_head_slot = [
            "score.weight",
            "classifier.weight",
            "classifier.out_proj.weight",
            "model.score.weight",
            "model.classifier.weight",
        ]
        .iter()
        .find_map(|c| entries.iter().find(|e| e.name == *c))
        .and_then(|e| {
            if e.shape.len() != 2 || e.shape[0] == 0 || e.shape[1] != hidden {
                return None;
            }
            let out_dim = e.shape[0];
            upload_weight(&[e.name.as_str()]).ok().map(|w| (w, out_dim))
        });

        // Release large embed_tokens/lm_head BF16 staging buffer before uploading transformer
        // layers so peak VRAM stays bounded to a single layer's largest projection.
        gpu_quantizer.borrow_mut().clear_staging();

        if advise_safetensors && n_layers > 0 {
            oktin_core::cpu_engine::advise_layer_slice_willneed(loader, &layer_tensors[0]);
        }
        let mut gpu_progress = (gpu_layers > 0).then(|| {
            progress_writer.bar(
                format!("Loading {gpu_progress_label}"),
                Some(gpu_layers as u64),
                "layer",
            )
        });
        for l in 0..gpu_layers {
            // Overlap OS page-cache readahead for layer l+1 with quantization / H2D upload of layer l.
            if advise_safetensors && l + 1 < n_layers {
                oktin_core::cpu_engine::advise_layer_slice_willneed(loader, &layer_tensors[l + 1]);
            }
            let lp = format!("{layer_prefix}{l}.");
            let q_name = format!("{lp}self_attn.q_proj.weight");
            let (q_w, q_b, k_w, k_b, v_w, v_b) = if entries.iter().any(|e| e.name == q_name) {
                (
                    upload_weight(&[&q_name])?,
                    upload_opt_buf(&format!("{lp}self_attn.q_proj.bias"))?,
                    upload_weight(&[&format!("{lp}self_attn.k_proj.weight")])?,
                    upload_opt_buf(&format!("{lp}self_attn.k_proj.bias"))?,
                    upload_weight(&[&format!("{lp}self_attn.v_proj.weight")])?,
                    upload_opt_buf(&format!("{lp}self_attn.v_proj.bias"))?,
                )
            } else {
                // Phi-3 / Phi-4-mini fused `qkv_proj` split-on-load into canonical logical Q/K/V weights.
                let fused_name = format!("{lp}self_attn.qkv_proj.weight");
                let fe = find(&[&fused_name])?;
                let raw = loader
                    .weights_slice(&fe.name)
                    .map_err(|err| format!("read {}: {err}", fe.name))?;
                let bf16 = to_bf16_bytes(&fe.name, fe.dtype, raw)?;
                let row_b = hidden * 2;
                let q_slice = &bf16[0..q_dim * row_b];
                let k_slice = &bf16[q_dim * row_b..(q_dim + kv_dim) * row_b];
                let v_slice = &bf16[(q_dim + kv_dim) * row_b..(q_dim + 2 * kv_dim) * row_b];
                let qw = upload_weight_slice(&q_name, q_slice, q_dim, hidden)?;
                let kw = upload_weight_slice(
                    &format!("{lp}self_attn.k_proj.weight"),
                    k_slice,
                    kv_dim,
                    hidden,
                )?;
                let vw = upload_weight_slice(
                    &format!("{lp}self_attn.v_proj.weight"),
                    v_slice,
                    kv_dim,
                    hidden,
                )?;
                let (qb, kb, vb) = if let Some(be) = entries
                    .iter()
                    .find(|e| e.name == format!("{lp}self_attn.qkv_proj.bias"))
                {
                    let braw = loader
                        .weights_slice(&be.name)
                        .map_err(|err| format!("read {}: {err}", be.name))?;
                    let bbf16 = to_bf16_bytes(&be.name, be.dtype, braw)?;
                    let b_q = &bbf16[0..q_dim * 2];
                    let b_k = &bbf16[q_dim * 2..(q_dim + kv_dim) * 2];
                    let b_v = &bbf16[(q_dim + kv_dim) * 2..(q_dim + 2 * kv_dim) * 2];
                    let bias = (
                        Some(do_upload_bytes(b_q).map_err(|e| e.to_string())?),
                        Some(do_upload_bytes(b_k).map_err(|e| e.to_string())?),
                        Some(do_upload_bytes(b_v).map_err(|e| e.to_string())?),
                    );
                    let _ = loader.advise_tensor(&be.name, AdviceHint::DontNeed);
                    bias
                } else {
                    (None, None, None)
                };
                let _ = loader.advise_tensor(&fe.name, AdviceHint::DontNeed);
                (qw, qb, kw, kb, vw, vb)
            };

            let gate_name = format!("{lp}mlp.gate_proj.weight");
            let (gate_w, up_w) = if entries.iter().any(|e| e.name == gate_name) {
                (
                    upload_weight(&[&gate_name])?,
                    upload_weight(&[&format!("{lp}mlp.up_proj.weight")])?,
                )
            } else {
                // Phi-3 / Phi-4-mini fused `gate_up_proj` split-on-load into canonical logical gate/up.
                let fused_name = format!("{lp}mlp.gate_up_proj.weight");
                let fe = find(&[&fused_name])?;
                let raw = loader
                    .weights_slice(&fe.name)
                    .map_err(|err| format!("read {}: {err}", fe.name))?;
                let bf16 = to_bf16_bytes(&fe.name, fe.dtype, raw)?;
                let mid = inter_dim * hidden * 2;
                let gw = upload_weight_slice(&gate_name, &bf16[..mid], inter_dim, hidden)?;
                let uw = upload_weight_slice(
                    &format!("{lp}mlp.up_proj.weight"),
                    &bf16[mid..],
                    inter_dim,
                    hidden,
                )?;
                let _ = loader.advise_tensor(&fe.name, AdviceHint::DontNeed);
                (gw, uw)
            };

            layers.push(ResidentLayerWeights {
                in_norm: upload_buf(&[&format!("{lp}input_layernorm.weight")])?,
                q_w,
                q_b,
                q_norm: upload_opt_buf(&format!("{lp}self_attn.q_norm.weight"))?,
                k_w,
                k_b,
                k_norm: upload_opt_buf(&format!("{lp}self_attn.k_norm.weight"))?,
                v_w,
                v_b,
                o_w: upload_weight(&[&format!("{lp}self_attn.o_proj.weight")])?,
                post_norm: upload_buf(&[&format!("{lp}post_attention_layernorm.weight")])?,
                gate_w,
                up_w,
                down_w: upload_weight(&[&format!("{lp}mlp.down_proj.weight")])?,
            });
            if let Some(bar) = gpu_progress.as_mut() {
                bar.set((l + 1) as u64);
            }
        }
        if let Some(bar) = gpu_progress.as_mut() {
            bar.finish();
        }
        gpu_quantizer.borrow_mut().clear_staging();
        // Synchronize all queued pinned H2D transfers and release the 32 MiB pinned staging pool
        // immediately after GPU weights finish uploading (and before CPU layers or engine init).
        if let Some(mut u) = uploader.into_inner() {
            u.sync()
                .map_err(|err| format!("pinned H2D upload sync failed: {err}"))?;
        }
        (
            hidden,
            vocab,
            rms_eps,
            rope_theta,
            q_dim,
            kv_dim,
            num_heads,
            num_kv_heads,
            head_dim,
            inter_dim,
        )
    };
    let embed_w = embed_w_slot.ok_or_else(|| "missing embed_tokens weight".to_string())?;
    let final_norm_w = final_norm_w_slot.ok_or_else(|| "missing final norm weight".to_string())?;
    let lm_head_w = lm_head_w_slot;
    let score_head = score_head_slot;

    let mut cpu_layers = Vec::with_capacity(n_layers.saturating_sub(gpu_layers));
    {
        let mut writer_guard = cache_writer.borrow_mut();
        let cpu_total = n_layers.saturating_sub(gpu_layers);
        let cpu_progress_writer = crate::progress::ProgressWriter::from_env_stderr();
        let mut cpu_progress = (cpu_total > 0)
            .then(|| cpu_progress_writer.bar("Loading CPU", Some(cpu_total as u64), "layer"));
        for l in gpu_layers..n_layers {
            oktin_hw::check_load_headroom(l, n_layers)?;
            if advise_safetensors && l + 1 < n_layers {
                oktin_core::cpu_engine::advise_layer_slice_willneed(loader, &layer_tensors[l + 1]);
            }
            cpu_layers.push(oktin_core::cpu_engine::CpuLayer::load_with_cache_timings(
                loader,
                l,
                use_q4,
                q4_cache.as_ref(),
                writer_guard
                    .as_mut()
                    .map(|w| w as &mut dyn oktin_loader::q4_cache::Q4CacheSink),
                Some(&mut *timings.borrow_mut()),
            )?);
            if let Some(bar) = cpu_progress.as_mut() {
                bar.set((l - gpu_layers + 1) as u64);
            }
        }
        if let Some(bar) = cpu_progress.as_mut() {
            bar.finish();
        }
    }

    let prf = meta.partial_rotary_factor;
    let rotary_dim = if prf.is_finite() && prf > 0.0 && prf < 1.0 {
        (((head_dim as f32 * prf) as usize) & !1).clamp(2, head_dim)
    } else {
        head_dim
    };
    if num_heads == 0 || num_kv_heads == 0 || !num_heads.is_multiple_of(num_kv_heads) {
        return Err(format!(
            "invalid model config: num_attention_heads ({num_heads}) / num_key_value_heads ({num_kv_heads})"
        ));
    }
    if head_dim == 0 || inter_dim == 0 {
        return Err("invalid model config: head_dim and intermediate_size must be > 0".to_string());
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
        rotary_dim,
        rms_eps,
        rope_theta,
        max_seq,
    };

    if let Some(writer) = cache_writer.into_inner() {
        let t_cw = std::time::Instant::now();
        if let Err(err) = writer.finish() {
            oktin_protocol::oktin_log!(
                oktin_protocol::LogLevel::Warn,
                "oktin-daemon",
                "q4_cache_write_failed",
                "async Q4 cache finalization failed (non-fatal, partial cache cleaned): {err}"
            );
        }
        timings.borrow_mut().cache_write += t_cw.elapsed();
    }
    if let Some(cache) = q4_cache {
        cache.evict_all();
        drop(cache);
    }

    let mut engine = ResidentCudaEngine::new_with_kv_quant(
        cfg.clone(),
        embed_w,
        final_norm_w,
        lm_head_w,
        layers,
        kv_quant,
    )
    .map_err(|e| format!("ResidentCudaEngine init failed: {e}"))?;
    if let Some((sh_w, sh_out)) = score_head {
        engine.set_score_head(sh_w, sh_out);
    }
    if !cpu_layers.is_empty() {
        let arch_desc =
            oktin_loader::arch::ModelArch::from_model_type(&meta.model_type).descriptor();
        let cpu_cfg = oktin_core::cpu_engine::CpuModelConfig {
            hidden: cfg.hidden,
            q_dim: cfg.q_dim,
            kv_dim: cfg.kv_dim,
            inter_dim: cfg.inter_dim,
            vocab: cfg.vocab,
            num_heads: cfg.num_heads,
            num_kv_heads: cfg.num_kv_heads,
            head_dim: cfg.head_dim,
            rotary_dim: cfg.rotary_dim,
            rms_eps: cfg.rms_eps,
            rope_theta: cfg.rope_theta,
            max_seq: cfg.max_seq,
            rmsnorm_unit_offset: arch_desc.rmsnorm_unit_offset,
            scale_embeddings: arch_desc.scale_embeddings,
            use_gelu_tanh: arch_desc.activation == oktin_loader::arch::ActivationKind::GeluTanh,
            query_pre_attn_scalar: meta.query_pre_attn_scalar,
            attn_logit_softcapping: meta.attn_logit_softcapping,
            final_logit_softcapping: meta.final_logit_softcapping,
            is_moe: arch_desc.is_moe,
            is_causal: meta.is_causal,
            is_encoder_post_ln: arch_desc.arch.is_encoder_only(),
            rope_scaling: oktin_core::cpu_engine::RopeScaling::None,
        };
        let rope =
            oktin_core::cpu_engine::Rope::new_partial(cfg.head_dim, cfg.rotary_dim, cfg.rope_theta);
        engine.set_cpu_overflow(Box::new(oktin_core::cpu_engine::CpuOverflowRunner {
            layers: cpu_layers,
            cfg: cpu_cfg,
            rope,
            scratch: oktin_core::cpu_engine::CpuDecodeScratch::default(),
        }));
    }
    engine
        .verify_kernels_loaded()
        .map_err(|e| format!("CUDA kernel self-check failed: {e}"))?;
    let _ = engine.warmup_graphs();
    oktin_protocol::oktin_log!(
        oktin_protocol::LogLevel::Info,
        "oktin-daemon",
        "cuda_load_timings",
        "{}",
        timings.into_inner().format_summary(t_load_start.elapsed())
    );
    Ok(engine)
}
