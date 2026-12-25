#include <metal_stdlib>
using namespace metal;

// Oktin Apple Silicon Metal kernels (M1–M5 unified-memory ready).
// Consumes Oktin's in-memory Q4Matrix buffer layout (packed nibbles + f32 per-group scales, G=64).

static inline float bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

kernel void q4_g64_gemv(
    device const uchar* weight_q4   [[buffer(0)]],
    device const float* scales      [[buffer(1)]],
    device const float* x           [[buffer(2)]],
    device float* out_y             [[buffer(3)]],
    constant uint& out_dim          [[buffer(4)]],
    constant uint& in_dim           [[buffer(5)]],
    uint row                        [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_threadgroup]]
) {
    if (row >= out_dim) return;
    uint groups = in_dim >> 6;
    if (groups == 0u) {
        if (lane == 0u) out_y[row] = 0.0f;
        return;
    }
    device const uchar* w_row = weight_q4 + (size_t)row * (in_dim >> 1);
    device const float* s_row = scales + (size_t)row * groups;

    float sum = 0.0f;
    for (uint g = lane; g < groups; g += 32u) {
        float sc = s_row[g];
        uint p_base = g << 5;
        uint x_base = g << 6;
        float gsum = 0.0f;
        for (uint p = 0u; p < 32u; ++p) {
            uchar byte = w_row[p_base + p];
            float q0 = float(int(byte & 0x0Fu) - 8);
            float q1 = float(int((byte >> 4u) & 0x0Fu) - 8);
            gsum = fma(q0, x[x_base + p * 2u], gsum);
            gsum = fma(q1, x[x_base + p * 2u + 1u], gsum);
        }
        sum = fma(gsum, sc, sum);
    }

    sum = simd_sum(sum);
    if (lane == 0u) {
        out_y[row] = sum;
    }
}

kernel void bf16_gemv(
    device const ushort* weight_bf16 [[buffer(0)]],
    device const float* x            [[buffer(1)]],
    device float* out_y              [[buffer(2)]],
    constant uint& out_dim           [[buffer(3)]],
    constant uint& in_dim            [[buffer(4)]],
    uint row                         [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_threadgroup]]
) {
    if (row >= out_dim) return;
    device const ushort* w_row = weight_bf16 + (size_t)row * in_dim;
    float sum = 0.0f;
    for (uint i = lane; i < in_dim; i += 32u) {
        sum = fma(bf16_to_f32(w_row[i]), x[i], sum);
    }
    sum = simd_sum(sum);
    if (lane == 0u) out_y[row] = sum;
}

kernel void rmsnorm_f32(
    device const float* x           [[buffer(0)]],
    device const float* w           [[buffer(1)]],
    device float* out_y             [[buffer(2)]],
    constant uint& hidden           [[buffer(3)]],
    constant float& eps             [[buffer(4)]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    if (hidden == 0u) return;
    threadgroup float s_sum[128];
    float acc = 0.0f;
    for (uint i = tid; i < hidden; i += 128u) {
        float v = x[i];
        acc = fma(v, v, acc);
    }
    s_sum[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 64u; stride > 0u; stride >>= 1u) {
        if (tid < stride) s_sum[tid] += s_sum[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_rms = rsqrt(s_sum[0] / float(hidden) + eps);
    for (uint i = tid; i < hidden; i += 128u) {
        out_y[i] = x[i] * inv_rms * w[i];
    }
}

kernel void rope_apply_f32(
    device float* vec               [[buffer(0)]],
    constant uint& num_heads        [[buffer(1)]],
    constant uint& head_dim         [[buffer(2)]],
    constant uint& pos              [[buffer(3)]],
    constant float& theta           [[buffer(4)]],
    uint h                          [[threadgroup_position_in_grid]],
    uint i                          [[thread_index_in_threadgroup]]
) {
    uint half_d = head_dim >> 1u;
    if (h >= num_heads || i >= half_d) return;
    float freq = 1.0f / pow(theta, (2.0f * float(i)) / float(head_dim));
    float angle = float(pos) * freq;
    float s = sin(angle);
    float c = cos(angle);
    device float* head = vec + (size_t)h * head_dim;
    float x0 = head[i];
    float x1 = head[i + half_d];
    head[i] = x0 * c - x1 * s;
    head[i + half_d] = x1 * c + x0 * s;
}

kernel void swiglu_silu_mul_f32(
    device const float* gate        [[buffer(0)]],
    device const float* up          [[buffer(1)]],
    device float* out_y             [[buffer(2)]],
    constant uint& n                [[buffer(3)]],
    uint i                          [[thread_position_in_grid]]
) {
    if (i < n) {
        float g = gate[i];
        out_y[i] = (g / (1.0f + exp(-g))) * up[i];
    }
}

kernel void add_inplace_f32(
    device float* a                 [[buffer(0)]],
    device const float* b           [[buffer(1)]],
    constant uint& n                [[buffer(2)]],
    uint i                          [[thread_position_in_grid]]
) {
    if (i < n) a[i] += b[i];
}

kernel void gqa_attention_kv_f32(
    device const float* q           [[buffer(0)]],
    device const float* k_cache     [[buffer(1)]],
    device const float* v_cache     [[buffer(2)]],
    device float* out_y             [[buffer(3)]],
    constant uint& num_heads        [[buffer(4)]],
    constant uint& num_kv_heads     [[buffer(5)]],
    constant uint& head_dim         [[buffer(6)]],
    constant uint& seq_len          [[buffer(7)]],
    constant float& scale           [[buffer(8)]],
    uint h                          [[threadgroup_position_in_grid]],
    uint d                          [[thread_index_in_threadgroup]]
) {
    if (h >= num_heads || d >= head_dim) return;
    uint kv_group = max(1u, num_heads / max(1u, num_kv_heads));
    uint kv_h = h / kv_group;
    uint kv_dim = num_kv_heads * head_dim;
    device const float* qh = q + (size_t)h * head_dim;

    float max_s = -INFINITY;
    for (uint p = 0u; p < seq_len; ++p) {
        device const float* kh = k_cache + (size_t)p * kv_dim + (size_t)kv_h * head_dim;
        float dot = 0.0f;
        for (uint i = 0u; i < head_dim; ++i) dot = fma(qh[i], kh[i], dot);
        max_s = max(max_s, dot * scale);
    }

    float denom = 0.0f;
    float acc = 0.0f;
    for (uint p = 0u; p < seq_len; ++p) {
        device const float* kh = k_cache + (size_t)p * kv_dim + (size_t)kv_h * head_dim;
        device const float* vh = v_cache + (size_t)p * kv_dim + (size_t)kv_h * head_dim;
        float dot = 0.0f;
        for (uint i = 0u; i < head_dim; ++i) dot = fma(qh[i], kh[i], dot);
        float w = exp(dot * scale - max_s);
        denom += w;
        acc = fma(w, vh[d], acc);
    }
    out_y[(size_t)h * head_dim + d] = denom > 0.0f ? acc / denom : 0.0f;
}

// ============================================================================
// Oktin v0.1.2 — Full 18-Op Apple Silicon Metal MSL Kernel Parity
// ============================================================================

kernel void embed_lookup_f32(
    device const float* table       [[buffer(0)]],
    device float* out_h             [[buffer(1)]],
    constant uint& token_id         [[buffer(2)]],
    constant uint& vocab            [[buffer(3)]],
    constant uint& hidden           [[buffer(4)]],
    uint i                          [[thread_position_in_grid]]
) {
    if (i >= hidden) return;
    out_h[i] = (token_id < vocab) ? table[(size_t)token_id * hidden + i] : 0.0f;
}

kernel void residual_add_rmsnorm_f32(
    device float* x                 [[buffer(0)]],
    device const float* delta       [[buffer(1)]],
    device const float* w           [[buffer(2)]],
    device float* out_y             [[buffer(3)]],
    constant uint& hidden           [[buffer(4)]],
    constant float& eps             [[buffer(5)]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    if (hidden == 0u) return;
    threadgroup float s_sum[128];
    float acc = 0.0f;
    for (uint i = tid; i < hidden; i += 128u) {
        float v = x[i] + delta[i];
        x[i] = v;
        acc = fma(v, v, acc);
    }
    s_sum[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 64u; stride > 0u; stride >>= 1u) {
        if (tid < stride) s_sum[tid] += s_sum[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_rms = rsqrt(s_sum[0] / float(hidden) + eps);
    for (uint i = tid; i < hidden; i += 128u) {
        out_y[i] = x[i] * inv_rms * w[i];
    }
}

kernel void quantize_act_q8(
    device const float* x           [[buffer(0)]],
    device char* out_q              [[buffer(1)]],
    device float* out_scales        [[buffer(2)]],
    constant uint& n                [[buffer(3)]],
    uint g                          [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_threadgroup]]
) {
    threadgroup float s_max[64];
    uint idx = g * 64u + lane;
    float v = (idx < n) ? x[idx] : 0.0f;
    s_max[lane] = fabs(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        if (lane < stride) s_max[lane] = max(s_max[lane], s_max[lane + stride]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float scale = (s_max[0] > 0.0f) ? (s_max[0] / 127.0f) : 1.0f;
    if (lane == 0u) out_scales[g] = scale;
    if (idx < n) {
        out_q[idx] = char(clamp(rint(v / scale), -127.0f, 127.0f));
    }
}

kernel void gemm_prefill_q4(
    device const uchar* weight_q4   [[buffer(0)]],
    device const float* scales      [[buffer(1)]],
    device const float* x_batch     [[buffer(2)]],
    device float* out_batch         [[buffer(3)]],
    constant uint& batch_m          [[buffer(4)]],
    constant uint& out_dim          [[buffer(5)]],
    constant uint& in_dim           [[buffer(6)]],
    uint2 tg                        [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_threadgroup]]
) {
    uint row = tg.x;
    uint m = tg.y;
    if (row >= out_dim || m >= batch_m) return;
    uint groups = in_dim >> 6;
    device const uchar* w_row = weight_q4 + (size_t)row * (in_dim >> 1);
    device const float* s_row = scales + (size_t)row * groups;
    device const float* x_row = x_batch + (size_t)m * in_dim;
    float sum = 0.0f;
    for (uint g = lane; g < groups; g += 32u) {
        float sc = s_row[g];
        uint p_base = g << 5;
        uint x_base = g << 6;
        float gsum = 0.0f;
        for (uint p = 0u; p < 32u; ++p) {
            uchar byte = w_row[p_base + p];
            gsum = fma(float(int(byte & 0x0Fu) - 8), x_row[x_base + p * 2u], gsum);
            gsum = fma(float(int((byte >> 4u) & 0x0Fu) - 8), x_row[x_base + p * 2u + 1u], gsum);
        }
        sum = fma(gsum, sc, sum);
    }
    sum = simd_sum(sum);
    if (lane == 0u) out_batch[(size_t)m * out_dim + row] = sum;
}

kernel void qkv_proj_fused_q4(
    device const uchar* weight_q4   [[buffer(0)]],
    device const float* scales      [[buffer(1)]],
    device const float* x           [[buffer(2)]],
    device float* out_q             [[buffer(3)]],
    device float* out_k             [[buffer(4)]],
    device float* out_v             [[buffer(5)]],
    constant uint& q_dim            [[buffer(6)]],
    constant uint& k_dim            [[buffer(7)]],
    constant uint& v_dim            [[buffer(8)]],
    constant uint& in_dim           [[buffer(9)]],
    uint row                        [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_threadgroup]]
) {
    uint total = q_dim + k_dim + v_dim;
    if (row >= total) return;
    uint groups = in_dim >> 6;
    device const uchar* w_row = weight_q4 + (size_t)row * (in_dim >> 1);
    device const float* s_row = scales + (size_t)row * groups;
    float sum = 0.0f;
    for (uint g = lane; g < groups; g += 32u) {
        float sc = s_row[g];
        uint p_base = g << 5;
        uint x_base = g << 6;
        float gsum = 0.0f;
        for (uint p = 0u; p < 32u; ++p) {
            uchar byte = w_row[p_base + p];
            gsum = fma(float(int(byte & 0x0Fu) - 8), x[x_base + p * 2u], gsum);
            gsum = fma(float(int((byte >> 4u) & 0x0Fu) - 8), x[x_base + p * 2u + 1u], gsum);
        }
        sum = fma(gsum, sc, sum);
    }
    sum = simd_sum(sum);
    if (lane == 0u) {
        if (row < q_dim) out_q[row] = sum;
        else if (row < q_dim + k_dim) out_k[row - q_dim] = sum;
        else out_v[row - q_dim - k_dim] = sum;
    }
}

kernel void kv_append_f32(
    device float* k_cache           [[buffer(0)]],
    device float* v_cache           [[buffer(1)]],
    device const float* k_src       [[buffer(2)]],
    device const float* v_src       [[buffer(3)]],
    constant uint& pos              [[buffer(4)]],
    constant uint& kv_dim           [[buffer(5)]],
    uint i                          [[thread_position_in_grid]]
) {
    if (i < kv_dim) {
        size_t idx = (size_t)pos * kv_dim + i;
        k_cache[idx] = k_src[i];
        v_cache[idx] = v_src[i];
    }
}

kernel void attention_prefill_f32(
    device const float* q_batch     [[buffer(0)]],
    device const float* k_cache     [[buffer(1)]],
    device const float* v_cache     [[buffer(2)]],
    device float* out_batch         [[buffer(3)]],
    constant uint& batch_m          [[buffer(4)]],
    constant uint& start_pos        [[buffer(5)]],
    constant uint& num_heads        [[buffer(6)]],
    constant uint& num_kv_heads     [[buffer(7)]],
    constant uint& head_dim         [[buffer(8)]],
    constant float& scale           [[buffer(9)]],
    uint2 tg                        [[threadgroup_position_in_grid]],
    uint d                          [[thread_index_in_threadgroup]]
) {
    uint h = tg.x;
    uint m = tg.y;
    if (h >= num_heads || m >= batch_m || d >= head_dim) return;
    uint seq_len = start_pos + m + 1u;
    uint kv_group = max(1u, num_heads / max(1u, num_kv_heads));
    uint kv_h = h / kv_group;
    uint q_dim = num_heads * head_dim;
    uint kv_dim = num_kv_heads * head_dim;
    device const float* qh = q_batch + (size_t)m * q_dim + (size_t)h * head_dim;

    float max_s = -INFINITY;
    float sum_w = 0.0f;
    float acc = 0.0f;
    for (uint p = 0u; p < seq_len; ++p) {
        device const float* kh = k_cache + (size_t)p * kv_dim + (size_t)kv_h * head_dim;
        device const float* vh = v_cache + (size_t)p * kv_dim + (size_t)kv_h * head_dim;
        float dot = 0.0f;
        for (uint i = 0u; i < head_dim; ++i) dot = fma(qh[i], kh[i], dot);
        float s = dot * scale;
        float new_max = max(max_s, s);
        float alpha = (sum_w > 0.0f) ? exp(max_s - new_max) : 0.0f;
        float w = exp(s - new_max);
        acc = fma(w, vh[d], acc * alpha);
        sum_w = fma(sum_w, alpha, w);
        max_s = new_max;
    }
    out_batch[(size_t)m * q_dim + (size_t)h * head_dim + d] = (sum_w > 0.0f) ? (acc / sum_w) : 0.0f;
}

kernel void mla_absorb_kv_f32(
    device const float* latent      [[buffer(0)]],
    device const float* w           [[buffer(1)]],
    device float* out_y             [[buffer(2)]],
    constant uint& latent_dim       [[buffer(3)]],
    constant uint& out_dim          [[buffer(4)]],
    uint row                        [[thread_position_in_grid]]
) {
    if (row >= out_dim) return;
    device const float* wr = w + (size_t)row * latent_dim;
    float sum = 0.0f;
    for (uint i = 0u; i < latent_dim; ++i) sum = fma(latent[i], wr[i], sum);
    out_y[row] = sum;
}

kernel void moe_route_gather_f32(
    device const float* experts     [[buffer(0)]],
    device const float* weights     [[buffer(1)]],
    device float* out_h             [[buffer(2)]],
    constant uint& top_k            [[buffer(3)]],
    constant uint& hidden           [[buffer(4)]],
    uint d                          [[thread_position_in_grid]]
) {
    if (d >= hidden) return;
    float acc = 0.0f;
    for (uint k = 0u; k < top_k; ++k) acc = fma(weights[k], experts[(size_t)k * hidden + d], acc);
    out_h[d] = acc;
}

kernel void rep_penalty_f32(
    device float* logits            [[buffer(0)]],
    device const uint* recent       [[buffer(1)]],
    constant uint& window_len       [[buffer(2)]],
    constant uint& vocab_size       [[buffer(3)]],
    constant float& penalty         [[buffer(4)]],
    uint i                          [[thread_position_in_grid]]
) {
    if (i >= window_len) return;
    uint tok = recent[i];
    if (tok >= vocab_size) return;
    for (uint j = 0u; j < i; ++j) if (recent[j] == tok) return;
    float v = logits[tok];
    logits[tok] = (v > 0.0f) ? (v / penalty) : (v * penalty);
}

kernel void argmax_sample_f32(
    device const float* logits      [[buffer(0)]],
    device uint* out_idx            [[buffer(1)]],
    constant uint& vocab_size       [[buffer(2)]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup float s_val[256];
    threadgroup uint s_idx[256];
    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint i = tid; i < vocab_size; i += 256u) {
        float v = logits[i];
        if (!isnan(v) && !isinf(v) && v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride && s_val[tid + stride] > s_val[tid]) {
            s_val[tid] = s_val[tid + stride];
            s_idx[tid] = s_idx[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) out_idx[0] = s_idx[0];
}
