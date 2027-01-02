//! Shared stateless transformer math helpers (RoPE, GQA attention, SwiGLU)
//! for GPU backends (`oktin-vulkan`, `oktin-rocm`, `oktin-metal`).

/// Applies Rotary Position Embedding (RoPE) in-place across `num_heads` heads of dimension `head_dim`.
/// Hoists trig computation outside the head loop (`head_dim/2` calls instead of `num_heads * head_dim/2`)
/// and guards against zero/non-finite dimensions or short buffers.
pub fn rope_apply(buf: &mut [f32], num_heads: usize, head_dim: usize, pos: usize, rope_theta: f32) {
    if num_heads == 0 || head_dim < 2 || rope_theta <= 0.0 || !rope_theta.is_finite() {
        return;
    }
    let half = head_dim / 2;
    let active_heads = num_heads.min(buf.len() / head_dim);
    let inv_hd = 1.0 / (head_dim as f32);
    for i in 0..half {
        let inv_freq = 1.0 / rope_theta.powf((2 * i) as f32 * inv_hd);
        let angle = (pos as f32) * inv_freq;
        let (sin_a, cos_a) = angle.sin_cos();
        for h in 0..active_heads {
            let base = h * head_dim;
            let x0 = buf[base + i];
            let x1 = buf[base + i + half];
            buf[base + i] = x0 * cos_a - x1 * sin_a;
            buf[base + i + half] = x0 * sin_a + x1 * cos_a;
        }
    }
}

/// Grouped-Query Attention (GQA) over cached K/V sequences up to `seq_len` (inclusive of current token).
/// Guards against zero dimensions and undersized cache buffers to prevent NaN/Inf or panics.
pub fn gqa_attention(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
) -> Vec<f32> {
    if num_heads == 0 || num_kv_heads == 0 || head_dim == 0 || seq_len == 0 {
        return vec![0.0f32; num_heads * head_dim];
    }
    let kv_dim = num_kv_heads * head_dim;
    let needed_kv = seq_len.saturating_mul(kv_dim);
    if q.len() < num_heads * head_dim || k_cache.len() < needed_kv || v_cache.len() < needed_kv {
        return vec![0.0f32; num_heads * head_dim];
    }
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; num_heads * head_dim];
    let mut scores = vec![0.0f32; seq_len];

    for h in 0..num_heads {
        let kvh = (h * num_kv_heads) / num_heads;
        let q_head = &q[h * head_dim..(h + 1) * head_dim];

        let mut max_score = f32::NEG_INFINITY;
        for (t, slot) in scores.iter_mut().enumerate() {
            let k_off = t * kv_dim + kvh * head_dim;
            let k_head = &k_cache[k_off..k_off + head_dim];
            let mut dot = 0.0f32;
            for i in 0..head_dim {
                dot += q_head[i] * k_head[i];
            }
            let s = dot * scale;
            if s > max_score {
                max_score = s;
            }
            *slot = s;
        }

        let mut sum_exp = 0.0f32;
        if max_score.is_finite() {
            for s in &mut scores {
                let e = (*s - max_score).exp();
                *s = if e.is_finite() { e } else { 0.0 };
                sum_exp += *s;
            }
        }
        let inv_sum = if sum_exp > 0.0 && sum_exp.is_finite() {
            1.0 / sum_exp
        } else {
            0.0
        };

        let out_head = &mut out[h * head_dim..(h + 1) * head_dim];
        for (t, &w) in scores.iter().enumerate() {
            let prob = w * inv_sum;
            let v_off = t * kv_dim + kvh * head_dim;
            let v_head = &v_cache[v_off..v_off + head_dim];
            for i in 0..head_dim {
                out_head[i] += prob * v_head[i];
            }
        }
    }
    out
}

/// SwiGLU activation: `silu(gate) * up`.
pub fn swiglu_mul(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter()
        .zip(up.iter())
        .map(|(&g, &u)| {
            let silu = g / (1.0 + (-g).exp());
            silu * u
        })
        .collect()
}

/// Default repetition penalty applied across CPU, GPU, and Hybrid engines.
pub const DEFAULT_REPETITION_PENALTY: f32 = 1.15;

/// Sampling parameters shared by CPU, GPU, and Hybrid engines.
/// When `temperature <= 0.0`, engines use deterministic greedy `argmax` (zero overhead).
#[derive(Debug, Clone, Copy)]
pub struct SamplingConfig {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub repeat_penalty: f32,
    pub seed: u64,
    pub max_tokens: usize,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 0.9,
            top_k: 40,
            repeat_penalty: DEFAULT_REPETITION_PENALTY,
            seed: 42,
            max_tokens: 512,
        }
    }
}

/// Deterministic Xorshift64* PRNG returning `u in [0, 1)`.
#[inline]
pub fn next_rand_f32(state: &mut u64) -> f32 {
    let mut x = if *state == 0 {
        0x9E37_79B9_7F4A_7C15
    } else {
        *state
    };
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
    ((v >> 40) as f32) / ((1u32 << 24) as f32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn argmax_f32_avx2(logits: &[f32]) -> (usize, f32) {
    use std::arch::x86_64::*;
    let sign_mask = _mm256_set1_ps(-0.0);
    let pos_inf = _mm256_set1_ps(f32::INFINITY);
    let neg_inf = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut best_v = neg_inf;
    let mut best_i = _mm256_setzero_si256();
    let mut cur_i = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let step_i = _mm256_set1_epi32(8);

    let simd_len = (logits.len() & !7).min(i32::MAX as usize & !7);
    let ptr = logits.as_ptr();
    let mut i = 0usize;
    while i < simd_len {
        let v = unsafe { _mm256_loadu_ps(ptr.add(i)) };
        let abs_v = _mm256_andnot_ps(sign_mask, v);
        // `_CMP_LT_OQ` is true iff `v` is finite (false for NaN and ±Inf).
        let is_fin = _mm256_cmp_ps(abs_v, pos_inf, _CMP_LT_OQ);
        let clean = _mm256_blendv_ps(neg_inf, v, is_fin);
        let gt = _mm256_cmp_ps(clean, best_v, _CMP_GT_OQ);
        best_v = _mm256_blendv_ps(best_v, clean, gt);
        best_i = _mm256_blendv_epi8(best_i, cur_i, _mm256_castps_si256(gt));
        cur_i = _mm256_add_epi32(cur_i, step_i);
        i += 8;
    }

    let mut vals = [0.0f32; 8];
    let mut idxs = [0i32; 8];
    unsafe {
        _mm256_storeu_ps(vals.as_mut_ptr(), best_v);
        _mm256_storeu_si256(idxs.as_mut_ptr() as *mut __m256i, best_i);
    }

    let mut out_i = 0usize;
    let mut out_v = f32::NEG_INFINITY;
    for lane in 0..8 {
        let v = vals[lane];
        let idx = idxs[lane] as usize;
        if v.is_finite() && (v > out_v || (v == out_v && idx < out_i)) {
            out_v = v;
            out_i = idx;
        }
    }
    for (idx, &v) in logits.iter().enumerate().skip(simd_len) {
        if v.is_finite() && v > out_v {
            out_v = v;
            out_i = idx;
        }
    }
    (out_i, out_v)
}

fn argmax_with_max_f32(logits: &[f32]) -> (usize, f32) {
    #[cfg(target_arch = "x86_64")]
    if logits.len() >= 32 && std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 availability verified above.
        return unsafe { argmax_f32_avx2(logits) };
    }
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() && v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    (best_i, best_v)
}

/// Greedy argmax over `logits`, ignoring non-finite values and breaking ties by lowest index.
pub fn argmax_f32(logits: &[f32]) -> u32 {
    argmax_with_max_f32(logits).0 as u32
}

/// Samples a token ID from `logits` using greedy argmax (`temperature <= 0.0`)
/// or temperature + top-k + top-p (nucleus) sampling.
pub fn sample_logits(logits: &[f32], cfg: &SamplingConfig, rng_state: &mut u64) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if !cfg.temperature.is_finite() || cfg.temperature <= 0.0 {
        return argmax_f32(logits);
    }
    let temp = cfg.temperature.max(1e-5);
    let inv_t = 1.0 / temp;
    let disable_topk = cfg.top_k == 0 || cfg.top_k >= logits.len();
    let cmp_desc =
        |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
    let mut top: Vec<(usize, f32)> = if disable_topk {
        // Single pass for max finite logit (AVX2 on x86_64), then keep logits within -20.0
        // scaled log-prob (worst-case omitted mass on 151,936 vocab: 151,936 * exp(-20) < 0.00032).
        let (_, max_l) = argmax_with_max_f32(logits);
        if !max_l.is_finite() {
            return 0;
        }
        let min_keep = max_l - 20.0 * temp;
        let mut kept: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .filter_map(|(i, &val)| (val.is_finite() && val >= min_keep).then_some((i, val)))
            .collect();
        if kept.is_empty() {
            return 0;
        }
        if kept.len() == 1 {
            let _ = next_rand_f32(rng_state);
            return kept[0].0 as u32;
        }
        kept.sort_unstable_by(cmp_desc);
        kept
    } else if cfg.top_k > 256 {
        let k = cfg.top_k.min(logits.len());
        let mut all: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .filter_map(|(i, &val)| val.is_finite().then_some((i, val)))
            .collect();
        if all.is_empty() {
            return 0;
        }
        if all.len() > k {
            all.select_nth_unstable_by(k - 1, cmp_desc);
            all.truncate(k);
        }
        all.sort_unstable_by(cmp_desc);
        all
    } else {
        let k = cfg.top_k.min(logits.len());
        let mut buf: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
        let mut min_in_top = f32::NEG_INFINITY;
        for (i, &val) in logits.iter().enumerate() {
            if !val.is_finite() {
                continue;
            }
            if buf.len() < k {
                buf.push((i, val));
                if buf.len() == k {
                    buf.sort_unstable_by(cmp_desc);
                    min_in_top = buf[k - 1].1;
                }
            } else if val > min_in_top {
                buf[k - 1] = (i, val);
                let mut j = k - 1;
                while j > 0 && buf[j].1 > buf[j - 1].1 {
                    buf.swap(j, j - 1);
                    j -= 1;
                }
                min_in_top = buf[k - 1].1;
            }
        }
        if buf.is_empty() {
            return 0;
        }
        if buf.len() < k {
            buf.sort_unstable_by(cmp_desc);
        }
        buf
    };
    let max_logit = top[0].1;
    let mut probs: Vec<(usize, f32)> = Vec::with_capacity(top.len());
    let mut sum = 0.0f32;
    for (idx, val) in top.drain(..) {
        let p = ((val - max_logit) * inv_t).exp();
        sum += p;
        probs.push((idx, p));
    }
    let inv_sum = 1.0 / sum.max(1e-12);
    for (_, p) in &mut probs {
        *p *= inv_sum;
    }
    let cutoff = if cfg.top_p.is_finite() {
        cfg.top_p.clamp(0.01, 1.0)
    } else {
        1.0
    };
    let mut cum = 0.0f32;
    let mut keep = 0usize;
    for (_, p) in &probs {
        cum += *p;
        keep += 1;
        if cum >= cutoff {
            break;
        }
    }
    probs.truncate(keep.max(1));
    let renorm: f32 = probs.iter().map(|(_, p)| *p).sum();
    let r = next_rand_f32(rng_state) * renorm;
    let mut acc = 0.0f32;
    for &(idx, p) in &probs {
        acc += p;
        if r <= acc {
            return idx as u32;
        }
    }
    probs[0].0 as u32
}

/// Normalizes `vec` in-place to unit L2 norm (leaves zero/tiny vectors untouched to avoid NaN).
pub fn l2_normalize_inplace(vec: &mut [f32]) {
    let mut sum_sq = 0.0f64;
    for &v in vec.iter() {
        if v.is_finite() {
            let d = v as f64;
            sum_sq += d * d;
        }
    }
    let norm = sum_sq.sqrt();
    if norm > 1e-12 && norm.is_finite() {
        let inv = (1.0 / norm) as f32;
        for v in vec.iter_mut() {
            *v = if v.is_finite() { *v * inv } else { 0.0 };
        }
    }
}

/// Applies sigmoid activation stably for binary/reranker logits.
#[inline]
pub fn sigmoid_f32(x: f32) -> f32 {
    if !x.is_finite() {
        return if x.is_sign_positive() { 1.0 } else { 0.0 };
    }
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Computes numerically stable softmax over `logits` in-place.
pub fn softmax_inplace(logits: &mut [f32]) {
    if logits.is_empty() {
        return;
    }
    let max_v = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max_v.is_finite() {
        let u = 1.0 / logits.len() as f32;
        logits.fill(u);
        return;
    }
    let mut sum = 0.0f32;
    for v in logits.iter_mut() {
        let e = if v.is_finite() {
            (*v - max_v).exp()
        } else {
            0.0
        };
        *v = e;
        sum += e;
    }
    let inv = if sum > 0.0 && sum.is_finite() {
        1.0 / sum
    } else {
        0.0
    };
    for v in logits.iter_mut() {
        *v *= inv;
    }
}

/// Pools flat row-major hidden states `[seq_len, hidden]` into a single `[hidden]` vector.
pub fn pool_hidden_states(
    hidden: &[f32],
    seq_len: usize,
    hidden_dim: usize,
    pooling: oktin_protocol::PoolingMode,
    normalize: bool,
) -> Vec<f32> {
    if seq_len == 0 || hidden_dim == 0 || hidden.len() < seq_len.saturating_mul(hidden_dim) {
        return vec![0.0f32; hidden_dim];
    }
    let mut out = vec![0.0f32; hidden_dim];
    match pooling {
        oktin_protocol::PoolingMode::Cls => {
            out.copy_from_slice(&hidden[..hidden_dim]);
        }
        oktin_protocol::PoolingMode::Last => {
            let start = (seq_len - 1) * hidden_dim;
            out.copy_from_slice(&hidden[start..start + hidden_dim]);
        }
        oktin_protocol::PoolingMode::Mean => {
            let inv = 1.0 / (seq_len as f32);
            for t in 0..seq_len {
                let row = &hidden[t * hidden_dim..(t + 1) * hidden_dim];
                for (o, &v) in out.iter_mut().zip(row.iter()) {
                    *o += v;
                }
            }
            for o in &mut out {
                *o *= inv;
            }
        }
        oktin_protocol::PoolingMode::WeightedMean => {
            let n = seq_len as f64;
            let weight_sum = n * (n + 1.0) * 0.5;
            let inv = (1.0 / weight_sum.max(1e-12)) as f32;
            for t in 0..seq_len {
                let w = (t + 1) as f32;
                let row = &hidden[t * hidden_dim..(t + 1) * hidden_dim];
                for (o, &v) in out.iter_mut().zip(row.iter()) {
                    *o += w * v;
                }
            }
            for o in &mut out {
                *o *= inv;
            }
        }
    }
    if normalize {
        l2_normalize_inplace(&mut out);
    }
    out
}

/// Computes cosine similarity between two equal-length vectors.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xd = x as f64;
        let yd = y as f64;
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    let denom = (na * nb).sqrt();
    if denom > 1e-12 && denom.is_finite() {
        (dot / denom) as f32
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pooling_and_normalization_math() {
        let hidden = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]; // seq_len=3, hidden_dim=2
        let cls = pool_hidden_states(&hidden, 3, 2, oktin_protocol::PoolingMode::Cls, false);
        assert_eq!(cls, vec![1.0, 2.0]);
        let last = pool_hidden_states(&hidden, 3, 2, oktin_protocol::PoolingMode::Last, false);
        assert_eq!(last, vec![5.0, 6.0]);
        let mean = pool_hidden_states(&hidden, 3, 2, oktin_protocol::PoolingMode::Mean, false);
        assert_eq!(mean, vec![3.0, 4.0]);
        let wmean = pool_hidden_states(
            &hidden,
            3,
            2,
            oktin_protocol::PoolingMode::WeightedMean,
            false,
        );
        // weights 1,2,3 (sum 6): (1*1+2*3+3*5)/6 = 22/6, (1*2+2*4+3*6)/6 = 28/6
        assert!((wmean[0] - 22.0 / 6.0).abs() < 1e-5);
        assert!((wmean[1] - 28.0 / 6.0).abs() < 1e-5);

        let normed = pool_hidden_states(&hidden, 3, 2, oktin_protocol::PoolingMode::Mean, true);
        let norm: f32 = normed.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
        assert!((cosine_similarity(&normed, &normed) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_sigmoid_and_softmax_stability() {
        assert!((sigmoid_f32(0.0) - 0.5).abs() < 1e-6);
        assert_eq!(sigmoid_f32(f32::INFINITY), 1.0);
        assert_eq!(sigmoid_f32(f32::NEG_INFINITY), 0.0);
        assert!((sigmoid_f32(-100.0)).abs() < 1e-6);

        let mut logits = vec![1000.0f32, 1001.0, 1002.0];
        softmax_inplace(&mut logits);
        let sum: f32 = logits.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(logits[2] > logits[1] && logits[1] > logits[0]);
    }

    #[test]
    fn test_rope_norm_preserving_and_guards() {
        let mut x = vec![1.0f32, 0.5, -0.25, 0.75, 0.3, -0.6, 0.2, 0.9];
        let orig_norm_sq: f32 = x.iter().map(|v| v * v).sum();
        rope_apply(&mut x, 2, 4, 7, 10000.0);
        let new_norm_sq: f32 = x.iter().map(|v| v * v).sum();
        assert!((orig_norm_sq - new_norm_sq).abs() < 1e-4);

        // Edge guards must not panic or produce NaN
        let mut empty: Vec<f32> = Vec::new();
        rope_apply(&mut empty, 2, 0, 5, 10000.0);
        rope_apply(&mut x, 2, 4, 5, 0.0);
        rope_apply(&mut x, 2, 4, 5, f32::NAN);
        assert!(x.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_gqa_attention_edge_guards_and_single_token() {
        assert!(gqa_attention(&[], &[], &[], 0, 0, 0, 0).is_empty());
        assert_eq!(gqa_attention(&[1.0], &[], &[], 1, 1, 1, 1), vec![0.0]);
        let q = vec![0.5, -0.5, 0.25, 0.75];
        let k = vec![0.5, -0.5, 0.25, 0.75];
        let v = vec![1.0, 2.0, 3.0, 4.0];
        let out = gqa_attention(&q, &k, &v, 1, 1, 4, 1);
        for (a, b) in out.iter().zip(v.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn test_argmax_f32_finite_and_lowest_index_tie_breaking() {
        // Length >= 32 exercises AVX2 path on x86_64 with cross-lane ties + non-finite values.
        let mut logits = vec![-1.0f32; 45];
        logits[3] = f32::NAN;
        logits[11] = f32::INFINITY;
        logits[19] = f32::NEG_INFINITY;
        logits[13] = 4.25;
        logits[29] = 4.25; // tie in a different lane (lane 5 vs lane 5, and add lane 1 below)
        logits[33] = 4.25; // lane 1 > index 13
        assert_eq!(argmax_f32(&logits), 13);

        logits[1] = 4.25; // lane 1 < index 13 -> must pick lowest index 1
        assert_eq!(argmax_f32(&logits), 1);

        // Tail element beats SIMD region
        logits[44] = 9.5;
        assert_eq!(argmax_f32(&logits), 44);

        // All non-finite -> returns 0 deterministically
        let bad = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY].repeat(16);
        assert_eq!(argmax_f32(&bad), 0);
    }

    #[test]
    fn test_sample_logits_topk_zero_small_and_large() {
        let mut logits = vec![-50.0f32; 600];
        logits[10] = 5.0;
        logits[200] = 4.9;
        logits[500] = 4.8;
        logits[599] = f32::NAN;

        // top_k == 0 (unbounded, -20.0 cutoff)
        let cfg0 = SamplingConfig {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 0,
            ..Default::default()
        };
        let mut rng = 12345u64;
        for _ in 0..32 {
            let tok = sample_logits(&logits, &cfg0, &mut rng);
            assert!(matches!(tok, 10 | 200 | 500), "unexpected tok {tok}");
        }

        // 1 <= top_k <= 256 (bounded small buffer)
        let cfg40 = SamplingConfig {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 40,
            ..Default::default()
        };
        for _ in 0..32 {
            let tok = sample_logits(&logits, &cfg40, &mut rng);
            assert!(matches!(tok, 10 | 200 | 500), "unexpected tok {tok}");
        }

        // top_k > 256 (linear select_nth_unstable_by path)
        let cfg300 = SamplingConfig {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 300,
            ..Default::default()
        };
        for _ in 0..32 {
            let tok = sample_logits(&logits, &cfg300, &mut rng);
            assert!(matches!(tok, 10 | 200 | 500), "unexpected tok {tok}");
        }
    }

    #[test]
    fn test_sample_logits_adversarial_non_finite_and_empty() {
        let mut rng = 99u64;
        assert_eq!(sample_logits(&[], &SamplingConfig::default(), &mut rng), 0);
        assert_eq!(
            sample_logits(
                &[f32::NAN, f32::NEG_INFINITY],
                &SamplingConfig::default(),
                &mut rng
            ),
            0
        );
        let logits = [1.0f32, 9.0, 2.0, f32::NAN, f32::INFINITY];
        for bad_temp in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0] {
            let cfg = SamplingConfig {
                temperature: bad_temp,
                top_p: f32::NAN,
                top_k: 0,
                ..Default::default()
            };
            assert_eq!(
                sample_logits(&logits, &cfg, &mut rng),
                1,
                "non-finite/negative temp {bad_temp} must fall back to greedy finite argmax"
            );
        }
        let cfg_bad_top_p = SamplingConfig {
            temperature: 0.5,
            top_p: f32::NAN,
            top_k: 2,
            ..Default::default()
        };
        let tok = sample_logits(&logits, &cfg_bad_top_p, &mut rng);
        assert!(matches!(tok, 1 | 2), "unexpected tok {tok}");
    }
}
