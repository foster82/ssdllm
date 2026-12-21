// =============================================================================
// ssdllm Milestone 3.5 — Full-GPU WGSL Compute Shaders (1 Submit Per Token!)
// =============================================================================
//
// Six readable compute shaders run an ENTIRE Transformer pass inside GTX 1060
// VRAM with ZERO per-layer CPU round-trips:
//   1. `q8_0_matvec`       — Quantized Q8_0 Matrix-Vector Multiply
//   2. `rmsnorm`           — Root Mean Square Layer Normalization
//   3. `rope_and_kv_write` — Rotary Position Embeddings + KV Cache update
//   4. `gqa_attention`     — Grouped-Query Multi-Head Attention (all heads in parallel)
//   5. `swiglu`            — SwiGLU activation: gate[i] = silu(gate[i]) * up[i]
//   6. `vec_add`           — Residual connection: dst[i] += src[i]

// -----------------------------------------------------------------------------
// 1. Coalesced Q8_0 Matrix-Vector Multiply: out[row] = dot(W_row, x)
// -----------------------------------------------------------------------------
// Memory layout in `mv_w` (Structure-of-Arrays for 100% coalesced warp reads!):
//   [0 .. out_dim * n_blocks)                   : f32 scales (1 per 32 weights)
//   [out_dim * n_blocks .. out_dim * n_blocks*9): u32 packed quants (4 i8s/word)
//
// Because all quant words for a row are contiguous (no scale gaps every 8 words),
// adjacent threads `lid = 0..31` in a warp read 32 consecutive u32 words = ONE
// single 128-byte GDDR5 burst, and `mv_x` is loaded as 128-bit `vec4<f32>`!

struct MatVecParams {
    in_dim: u32,
    out_dim: u32,
    n_blocks: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> mv_params: MatVecParams;
@group(0) @binding(1) var<storage, read> mv_x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> mv_w: array<u32>;
@group(0) @binding(3) var<storage, read_write> mv_out: array<f32>;

var<workgroup> mv_shared: array<f32, 128>;

@compute @workgroup_size(128)
fn q8_0_matvec(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let row = wid.y * 32768u + wid.x;
    let lid = lid_v.x;
    if (row >= mv_params.out_dim) {
        return;
    }

    let n_blocks = mv_params.n_blocks;
    let n_words = n_blocks * 8u;
    let row_scale_base = row * n_blocks;
    let row_quant_base = mv_params.out_dim * n_blocks + row * n_words;

    var acc: f32 = 0.0;
    for (var w = lid; w < n_words; w += 128u) {
        let packed = bitcast<i32>(mv_w[row_quant_base + w]);
        let scale = bitcast<f32>(mv_w[row_scale_base + (w >> 3u)]);
        let xv = mv_x[w];
        let qv = vec4<f32>(
            f32(extractBits(packed, 0u, 8u)),
            f32(extractBits(packed, 8u, 8u)),
            f32(extractBits(packed, 16u, 8u)),
            f32(extractBits(packed, 24u, 8u)),
        );
        acc += dot(qv, xv) * scale;
    }

    mv_shared[lid] = acc;
    workgroupBarrier();

    if (lid < 64u) { mv_shared[lid] += mv_shared[lid + 64u]; }
    workgroupBarrier();
    if (lid < 32u) { mv_shared[lid] += mv_shared[lid + 32u]; }
    workgroupBarrier();
    if (lid < 16u) { mv_shared[lid] += mv_shared[lid + 16u]; }
    workgroupBarrier();
    if (lid < 8u)  { mv_shared[lid] += mv_shared[lid + 8u]; }
    workgroupBarrier();
    if (lid < 4u)  { mv_shared[lid] += mv_shared[lid + 4u]; }
    workgroupBarrier();
    if (lid < 2u)  { mv_shared[lid] += mv_shared[lid + 2u]; }
    workgroupBarrier();

    if (lid == 0u) {
        mv_out[row] = mv_shared[0] + mv_shared[1];
    }
}

// -----------------------------------------------------------------------------
// 2. RMSNorm: out[i] = (x[i] / sqrt(mean(x^2) + eps)) * weight[i]
// -----------------------------------------------------------------------------
struct NormParams {
    dim: u32,
    eps: f32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<uniform> norm_params: NormParams;
@group(0) @binding(1) var<storage, read> norm_x: array<f32>;
@group(0) @binding(2) var<storage, read> norm_w: array<f32>;
@group(0) @binding(3) var<storage, read_write> norm_out: array<f32>;

var<workgroup> norm_shared: array<f32, 256>;

@compute @workgroup_size(256)
fn rmsnorm(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    let lid = lid_v.x;
    let dim = norm_params.dim;

    var ss: f32 = 0.0;
    for (var i = lid; i < dim; i += 256u) {
        let v = norm_x[i];
        ss += v * v;
    }
    norm_shared[lid] = ss;
    workgroupBarrier();

    if (lid < 128u) { norm_shared[lid] += norm_shared[lid + 128u]; }
    workgroupBarrier();
    if (lid < 64u)  { norm_shared[lid] += norm_shared[lid + 64u]; }
    workgroupBarrier();
    if (lid < 32u)  { norm_shared[lid] += norm_shared[lid + 32u]; }
    workgroupBarrier();
    if (lid < 16u)  { norm_shared[lid] += norm_shared[lid + 16u]; }
    workgroupBarrier();
    if (lid < 8u)   { norm_shared[lid] += norm_shared[lid + 8u]; }
    workgroupBarrier();
    if (lid < 4u)   { norm_shared[lid] += norm_shared[lid + 4u]; }
    workgroupBarrier();
    if (lid < 2u)   { norm_shared[lid] += norm_shared[lid + 2u]; }
    workgroupBarrier();

    let total_ss = norm_shared[0] + norm_shared[1];
    let inv_rms = inverseSqrt(total_ss / f32(dim) + norm_params.eps);

    for (var i = lid; i < dim; i += 256u) {
        norm_out[i] = norm_x[i] * inv_rms * norm_w[i];
    }
}

// -----------------------------------------------------------------------------
// 3. RoPE + KV Cache Write (all pairs in Q and K rotated in parallel)
// -----------------------------------------------------------------------------
struct AttnConfig {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    kv_dim: u32,
    freq_base: f32,
    inv_sqrt_d: f32,
    kv_mul: u32,
    _pad: u32,
}

struct PosUniform {
    pos: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<uniform> rope_cfg: AttnConfig;
@group(0) @binding(1) var<uniform> rope_pos: PosUniform;
@group(0) @binding(2) var<storage, read_write> rope_q: array<f32>;
@group(0) @binding(3) var<storage, read> rope_k: array<f32>;
@group(0) @binding(4) var<storage, read> rope_v: array<f32>;
@group(0) @binding(5) var<storage, read_write> rope_k_cache: array<u32>;
@group(0) @binding(6) var<storage, read_write> rope_v_cache: array<u32>;

@compute @workgroup_size(256)
fn rope_and_kv_write(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    let half_head = rope_cfg.head_dim / 2u;
    let total_q_pairs = rope_cfg.n_heads * half_head;
    if (p >= total_q_pairs) {
        return;
    }

    let pair_in_head = p % half_head;
    let i = pair_in_head * 2u;
    let freq = 1.0 / pow(rope_cfg.freq_base, f32(i) / f32(rope_cfg.head_dim));
    let angle = f32(rope_pos.pos) * freq;
    let c = cos(angle);
    let s = sin(angle);

    let idx = p * 2u;
    let q0 = rope_q[idx];
    let q1 = rope_q[idx + 1u];
    rope_q[idx] = q0 * c - q1 * s;
    rope_q[idx + 1u] = q0 * s + q1 * c;

    // Also rotate K and write packed f16 K & V into this layer's VRAM KV Cache at slot `pos`.
    let total_kv_pairs = rope_cfg.n_kv_heads * half_head;
    if (p < total_kv_pairs) {
        let k0 = rope_k[idx];
        let k1 = rope_k[idx + 1u];
        let cache_u32 = pos_kv_u32_idx(rope_pos.pos, rope_cfg.kv_dim, p);
        rope_k_cache[cache_u32] = pack2x16float(vec2<f32>(k0 * c - k1 * s, k0 * s + k1 * c));
        rope_v_cache[cache_u32] = pack2x16float(vec2<f32>(rope_v[idx], rope_v[idx + 1u]));
    }
}

fn pos_kv_u32_idx(pos: u32, kv_dim: u32, pair_idx: u32) -> u32 {
    return pos * (kv_dim >> 1u) + pair_idx;
}

// -----------------------------------------------------------------------------
// 4. Grouped-Query Multi-Head Attention (1 workgroup of 64 threads per Q head)
// -----------------------------------------------------------------------------
@group(0) @binding(0) var<uniform> attn_cfg: AttnConfig;
@group(0) @binding(1) var<uniform> attn_pos: PosUniform;
@group(0) @binding(2) var<storage, read> attn_q: array<f32>;
@group(0) @binding(3) var<storage, read> attn_k_cache: array<u32>;
@group(0) @binding(4) var<storage, read> attn_v_cache: array<u32>;
@group(0) @binding(5) var<storage, read_write> attn_out: array<f32>;

var<workgroup> s_q: array<f32, 256>;
var<workgroup> s_scores: array<f32, 64>;
var<workgroup> s_red: array<f32, 64>;
var<workgroup> s_out: array<f32, 256>;

// Online-Softmax Tiled FlashAttention (BC = 64):
// O(1) shared memory (2.5 KB total!), ZERO sequence-length cap (8K/16K/32K+!).
@compute @workgroup_size(64)
fn gqa_attention(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let h = wid.x;
    let lid = lid_v.x;
    let head_dim = attn_cfg.head_dim;
    let half_d = head_dim >> 1u;
    let kv_half = attn_cfg.kv_dim >> 1u;
    let kv_head = h / attn_cfg.kv_mul;
    let seq_len = attn_pos.pos + 1u;
    let q_base = h * head_dim;
    let kv_head_half = kv_head * half_d;

    for (var d = lid; d < head_dim; d += 64u) {
        s_q[d] = attn_q[q_base + d];
        s_out[d] = 0.0;
    }
    workgroupBarrier();

    var running_max: f32 = -3.402823e+38;
    var running_sum: f32 = 0.0;

    for (var tile_start = 0u; tile_start < seq_len; tile_start += 64u) {
        let t = tile_start + lid;
        var score: f32 = -3.402823e+38;
        if (t < seq_len) {
            let k_base = t * kv_half + kv_head_half;
            var dot_qk: f32 = 0.0;
            for (var d = 0u; d < half_d; d += 1u) {
                let kv = unpack2x16float(attn_k_cache[k_base + d]);
                dot_qk += s_q[d * 2u] * kv.x + s_q[d * 2u + 1u] * kv.y;
            }
            score = dot_qk * attn_cfg.inv_sqrt_d;
        }
        s_scores[lid] = score;
        s_red[lid] = score;
        workgroupBarrier();

        if (lid < 32u) { s_red[lid] = max(s_red[lid], s_red[lid + 32u]); }
        workgroupBarrier();
        if (lid < 16u) { s_red[lid] = max(s_red[lid], s_red[lid + 16u]); }
        workgroupBarrier();
        if (lid < 8u)  { s_red[lid] = max(s_red[lid], s_red[lid + 8u]); }
        workgroupBarrier();
        if (lid < 4u)  { s_red[lid] = max(s_red[lid], s_red[lid + 4u]); }
        workgroupBarrier();
        if (lid < 2u)  { s_red[lid] = max(s_red[lid], s_red[lid + 2u]); }
        workgroupBarrier();
        let tile_max = max(s_red[0], s_red[1]);
        let new_max = max(running_max, tile_max);
        let rescale = exp(running_max - new_max);
        workgroupBarrier();

        var p: f32 = 0.0;
        if (t < seq_len) {
            p = exp(s_scores[lid] - new_max);
        }
        s_scores[lid] = p;
        s_red[lid] = p;
        workgroupBarrier();

        if (lid < 32u) { s_red[lid] += s_red[lid + 32u]; }
        workgroupBarrier();
        if (lid < 16u) { s_red[lid] += s_red[lid + 16u]; }
        workgroupBarrier();
        if (lid < 8u)  { s_red[lid] += s_red[lid + 8u]; }
        workgroupBarrier();
        if (lid < 4u)  { s_red[lid] += s_red[lid + 4u]; }
        workgroupBarrier();
        if (lid < 2u)  { s_red[lid] += s_red[lid + 2u]; }
        workgroupBarrier();
        let tile_sum = s_red[0] + s_red[1];
        let tile_len = min(64u, seq_len - tile_start);

        for (var d = lid; d < half_d; d += 64u) {
            var acc = vec2<f32>(s_out[d * 2u], s_out[d * 2u + 1u]) * rescale;
            for (var k = 0u; k < tile_len; k += 1u) {
                let tk = tile_start + k;
                acc += s_scores[k] * unpack2x16float(attn_v_cache[tk * kv_half + kv_head_half + d]);
            }
            s_out[d * 2u] = acc.x;
            s_out[d * 2u + 1u] = acc.y;
        }
        workgroupBarrier();

        running_max = new_max;
        running_sum = running_sum * rescale + tile_sum;
    }

    let inv_sum = 1.0 / max(running_sum, 1e-12);
    for (var d = lid; d < head_dim; d += 64u) {
        attn_out[q_base + d] = s_out[d] * inv_sum;
    }
}

// -----------------------------------------------------------------------------
// 5. SwiGLU: gate[i] = silu(gate[i]) * up[i]
// -----------------------------------------------------------------------------
struct VecParams {
    len: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<uniform> vec_params: VecParams;
@group(0) @binding(1) var<storage, read_write> vec_a: array<f32>;
@group(0) @binding(2) var<storage, read> vec_b: array<f32>;

@compute @workgroup_size(256)
fn swiglu(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < vec_params.len) {
        let g = vec_a[i];
        vec_a[i] = (g / (1.0 + exp(-g))) * vec_b[i];
    }
}

// -----------------------------------------------------------------------------
// 6. Residual Vector Add: a[i] += b[i]
// -----------------------------------------------------------------------------
@compute @workgroup_size(256)
fn vec_add(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < vec_params.len) {
        vec_a[i] += vec_b[i];
    }
}

// =============================================================================
// Milestone 5 Additions — Q4_0 / Q4_1 / F32 MatVec, NeoX RoPE, Scaled Add
// =============================================================================

// -----------------------------------------------------------------------------
// 7. Coalesced SoA Q4_0 Matrix-Vector Multiply (32 weights per 4 u32 words)
// -----------------------------------------------------------------------------
// Memory layout in `mv_w`:
//   [0 .. out_dim * n_blocks)                   : f32 scales (1 per 32 weights)
//   [out_dim * n_blocks .. out_dim * n_blocks*5): u32 packed nibbles (8 weights/word)
// Each word `w` holds 4 bytes; low nibbles = elems 0..16, high nibbles = elems 16..32.
@compute @workgroup_size(64)
fn q4_0_matvec(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let row = wid.y * 32768u + wid.x;
    let lid = lid_v.x;
    if (row >= mv_params.out_dim) {
        return;
    }

    let n_blocks = mv_params.n_blocks;
    let n_words = n_blocks * 4u;
    let row_scale_words = n_blocks >> 1u;
    let row_scale_base = row * row_scale_words;
    let row_quant_base = mv_params.out_dim * row_scale_words + row * n_words;

    var acc: f32 = 0.0;
    for (var w = lid; w < n_words; w += 64u) {
        let b = w >> 2u;
        let sub = w & 3u;
        let packed = mv_w[row_quant_base + w];
        let s_pair = unpack2x16float(mv_w[row_scale_base + (b >> 1u)]);
        let scale = select(s_pair.x, s_pair.y, (b & 1u) != 0u);

        let lo = vec4<f32>(
            f32((packed & 0xFu)) - 8.0,
            f32(((packed >> 8u) & 0xFu)) - 8.0,
            f32(((packed >> 16u) & 0xFu)) - 8.0,
            f32(((packed >> 24u) & 0xFu)) - 8.0,
        );
        let hi = vec4<f32>(
            f32(((packed >> 4u) & 0xFu)) - 8.0,
            f32(((packed >> 12u) & 0xFu)) - 8.0,
            f32(((packed >> 20u) & 0xFu)) - 8.0,
            f32(((packed >> 28u) & 0xFu)) - 8.0,
        );

        let x_lo = mv_x[b * 8u + sub];
        let x_hi = mv_x[b * 8u + 4u + sub];
        acc += (dot(lo, x_lo) + dot(hi, x_hi)) * scale;
    }

    mv_shared[lid] = acc;
    workgroupBarrier();
    if (lid < 32u) { mv_shared[lid] += mv_shared[lid + 32u]; }
    workgroupBarrier();
    if (lid < 16u) { mv_shared[lid] += mv_shared[lid + 16u]; }
    workgroupBarrier();
    if (lid < 8u)  { mv_shared[lid] += mv_shared[lid + 8u]; }
    workgroupBarrier();
    if (lid < 4u)  { mv_shared[lid] += mv_shared[lid + 4u]; }
    workgroupBarrier();
    if (lid < 2u)  { mv_shared[lid] += mv_shared[lid + 2u]; }
    workgroupBarrier();
    if (lid == 0u) {
        mv_out[row] = mv_shared[0] + mv_shared[1];
    }
}

// -----------------------------------------------------------------------------
// 8. Coalesced SoA Q4_1 Matrix-Vector Multiply (f16 scale `d` + min `m` per block)
// -----------------------------------------------------------------------------
@compute @workgroup_size(64)
fn q4_1_matvec(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let row = wid.y * 32768u + wid.x;
    let lid = lid_v.x;
    if (row >= mv_params.out_dim) {
        return;
    }

    let n_blocks = mv_params.n_blocks;
    let n_words = n_blocks * 4u;
    let row_scale_base = row * n_blocks;
    let row_quant_base = mv_params.out_dim * n_blocks + row * n_words;

    var acc: f32 = 0.0;
    let ones = vec4<f32>(1.0, 1.0, 1.0, 1.0);
    for (var w = lid; w < n_words; w += 64u) {
        let b = w >> 2u;
        let sub = w & 3u;
        let packed = mv_w[row_quant_base + w];
        let dm = unpack2x16float(mv_w[row_scale_base + b]);
        let d = dm.x;
        let m = dm.y;

        let lo = vec4<f32>(
            f32((packed & 0xFu)),
            f32(((packed >> 8u) & 0xFu)),
            f32(((packed >> 16u) & 0xFu)),
            f32(((packed >> 24u) & 0xFu)),
        );
        let hi = vec4<f32>(
            f32(((packed >> 4u) & 0xFu)),
            f32(((packed >> 12u) & 0xFu)),
            f32(((packed >> 20u) & 0xFu)),
            f32(((packed >> 28u) & 0xFu)),
        );

        let x_lo = mv_x[b * 8u + sub];
        let x_hi = mv_x[b * 8u + 4u + sub];
        acc += (dot(lo, x_lo) + dot(hi, x_hi)) * d + (dot(ones, x_lo) + dot(ones, x_hi)) * m;
    }

    mv_shared[lid] = acc;
    workgroupBarrier();
    if (lid < 32u) { mv_shared[lid] += mv_shared[lid + 32u]; }
    workgroupBarrier();
    if (lid < 16u) { mv_shared[lid] += mv_shared[lid + 16u]; }
    workgroupBarrier();
    if (lid < 8u)  { mv_shared[lid] += mv_shared[lid + 8u]; }
    workgroupBarrier();
    if (lid < 4u)  { mv_shared[lid] += mv_shared[lid + 4u]; }
    workgroupBarrier();
    if (lid < 2u)  { mv_shared[lid] += mv_shared[lid + 2u]; }
    workgroupBarrier();
    if (lid == 0u) {
        mv_out[row] = mv_shared[0] + mv_shared[1];
    }
}

// -----------------------------------------------------------------------------
// 9. F32 Matrix-Vector Multiply (used for the tiny MoE Router `[64, 2048]`)
// -----------------------------------------------------------------------------
@compute @workgroup_size(128)
fn f32_matvec(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let row = wid.x;
    let lid = lid_v.x;
    if (row >= mv_params.out_dim) {
        return;
    }

    let n_vec4 = mv_params.in_dim / 4u;
    let row_base = row * mv_params.in_dim;
    var acc: f32 = 0.0;
    for (var w = lid; w < n_vec4; w += 128u) {
        let base = row_base + w * 4u;
        let wv = vec4<f32>(
            bitcast<f32>(mv_w[base]),
            bitcast<f32>(mv_w[base + 1u]),
            bitcast<f32>(mv_w[base + 2u]),
            bitcast<f32>(mv_w[base + 3u]),
        );
        acc += dot(wv, mv_x[w]);
    }

    mv_shared[lid] = acc;
    workgroupBarrier();
    if (lid < 64u) { mv_shared[lid] += mv_shared[lid + 64u]; }
    workgroupBarrier();
    if (lid < 32u) { mv_shared[lid] += mv_shared[lid + 32u]; }
    workgroupBarrier();
    if (lid < 16u) { mv_shared[lid] += mv_shared[lid + 16u]; }
    workgroupBarrier();
    if (lid < 8u)  { mv_shared[lid] += mv_shared[lid + 8u]; }
    workgroupBarrier();
    if (lid < 4u)  { mv_shared[lid] += mv_shared[lid + 4u]; }
    workgroupBarrier();
    if (lid < 2u)  { mv_shared[lid] += mv_shared[lid + 2u]; }
    workgroupBarrier();
    if (lid == 0u) {
        mv_out[row] = mv_shared[0] + mv_shared[1];
    }
}

// -----------------------------------------------------------------------------
// 10. NeoX / Half-Split RoPE + KV Cache Write (used by OLMoE / Qwen)
// -----------------------------------------------------------------------------
@compute @workgroup_size(256)
fn rope_neox_and_kv_write(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    let half_head = rope_cfg.head_dim >> 1u;
    let quarter_head = rope_cfg.head_dim >> 2u;
    let total_q_quads = rope_cfg.n_heads * quarter_head;
    if (p >= total_q_quads) {
        return;
    }

    let head_idx = p / quarter_head;
    let i = (p % quarter_head) * 2u;
    let f0 = 1.0 / pow(rope_cfg.freq_base, f32(2u * i) / f32(rope_cfg.head_dim));
    let f1 = 1.0 / pow(rope_cfg.freq_base, f32(2u * (i + 1u)) / f32(rope_cfg.head_dim));
    let a0 = f32(rope_pos.pos) * f0;
    let a1 = f32(rope_pos.pos) * f1;
    let c0 = cos(a0); let s0 = sin(a0);
    let c1 = cos(a1); let s1 = sin(a1);

    let idx0 = head_idx * rope_cfg.head_dim + i;
    let idx1 = idx0 + half_head;
    let q0a = rope_q[idx0];      let q1a = rope_q[idx1];
    let q0b = rope_q[idx0 + 1u]; let q1b = rope_q[idx1 + 1u];
    rope_q[idx0] = q0a * c0 - q1a * s0;
    rope_q[idx1] = q0a * s0 + q1a * c0;
    rope_q[idx0 + 1u] = q0b * c1 - q1b * s1;
    rope_q[idx1 + 1u] = q0b * s1 + q1b * c1;

    let total_kv_quads = rope_cfg.n_kv_heads * quarter_head;
    if (p < total_kv_quads) {
        let k0a = rope_k[idx0];      let k1a = rope_k[idx1];
        let k0b = rope_k[idx0 + 1u]; let k1b = rope_k[idx1 + 1u];
        let cache_base = rope_pos.pos * (rope_cfg.kv_dim >> 1u);
        rope_k_cache[cache_base + (idx0 >> 1u)] = pack2x16float(vec2<f32>(k0a * c0 - k1a * s0, k0b * c1 - k1b * s1));
        rope_k_cache[cache_base + (idx1 >> 1u)] = pack2x16float(vec2<f32>(k0a * s0 + k1a * c0, k0b * s1 + k1b * c1));
        rope_v_cache[cache_base + (idx0 >> 1u)] = pack2x16float(vec2<f32>(rope_v[idx0], rope_v[idx0 + 1u]));
        rope_v_cache[cache_base + (idx1 >> 1u)] = pack2x16float(vec2<f32>(rope_v[idx1], rope_v[idx1 + 1u]));
    }
}

// -----------------------------------------------------------------------------
// 11. Scaled Vector Accumulate: a[i] += scale * b[i] (for MoE expert blending)
// -----------------------------------------------------------------------------
struct ScaleVecParams {
    len: u32,
    scale: f32,
    zero_first: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> sv_params: ScaleVecParams;
@group(0) @binding(1) var<storage, read_write> sv_a: array<f32>;
@group(0) @binding(2) var<storage, read> sv_b: array<f32>;

@compute @workgroup_size(256)
fn vec_add_scaled(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < sv_params.len) {
        if (sv_params.zero_first != 0u) {
            sv_a[i] = sv_params.scale * sv_b[i];
        } else {
            sv_a[i] += sv_params.scale * sv_b[i];
        }
    }
}

// -----------------------------------------------------------------------------
// 12. Coalesced SoA Q6_K Matrix-Vector Multiply (16-element sub-blocks, 2D grid)
// -----------------------------------------------------------------------------
// Supports vocabularies > 65,535 (e.g. Qwen3's 151,936 tokens!) via 2D dispatch:
//   row = wid.y * 32768u + wid.x
@compute @workgroup_size(64)
fn q6_k_matvec(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let row = wid.y * 32768u + wid.x;
    let lid = lid_v.x;
    if (row >= mv_params.out_dim) {
        return;
    }

    let n_sub = mv_params.n_blocks;
    let n_words = n_sub * 4u;
    let row_scale_words = n_sub >> 1u;
    let row_scale_base = row * row_scale_words;
    let row_quant_base = mv_params.out_dim * row_scale_words + row * n_words;

    var acc: f32 = 0.0;
    for (var w = lid; w < n_words; w += 64u) {
        let sub = w >> 2u;
        let packed = bitcast<i32>(mv_w[row_quant_base + w]);
        let s_pair = unpack2x16float(mv_w[row_scale_base + (sub >> 1u)]);
        let scale = select(s_pair.x, s_pair.y, (sub & 1u) != 0u);
        let xv = mv_x[w];
        let qv = vec4<f32>(
            f32(extractBits(packed, 0u, 8u)),
            f32(extractBits(packed, 8u, 8u)),
            f32(extractBits(packed, 16u, 8u)),
            f32(extractBits(packed, 24u, 8u)),
        );
        acc += dot(qv, xv) * scale;
    }

    mv_shared[lid] = acc;
    workgroupBarrier();
    if (lid < 32u) { mv_shared[lid] += mv_shared[lid + 32u]; }
    workgroupBarrier();
    if (lid < 16u) { mv_shared[lid] += mv_shared[lid + 16u]; }
    workgroupBarrier();
    if (lid < 8u)  { mv_shared[lid] += mv_shared[lid + 8u]; }
    workgroupBarrier();
    if (lid < 4u)  { mv_shared[lid] += mv_shared[lid + 4u]; }
    workgroupBarrier();
    if (lid < 2u)  { mv_shared[lid] += mv_shared[lid + 2u]; }
    workgroupBarrier();
    if (lid == 0u) {
        mv_out[row] = mv_shared[0] + mv_shared[1];
    }
}

// -----------------------------------------------------------------------------
// 13. Per-Head RMSNorm (used by Qwen3-MoE QK-Norm: 1 workgroup per head)
// -----------------------------------------------------------------------------
@compute @workgroup_size(128)
fn rmsnorm_per_head(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let h = wid.x;
    let lid = lid_v.x;
    let head_dim = norm_params.dim;
    let base = h * head_dim;

    var ss: f32 = 0.0;
    for (var i = lid; i < head_dim; i += 128u) {
        let v = norm_x[base + i];
        ss += v * v;
    }
    norm_shared[lid] = ss;
    workgroupBarrier();

    if (lid < 64u) { norm_shared[lid] += norm_shared[lid + 64u]; }
    workgroupBarrier();
    if (lid < 32u) { norm_shared[lid] += norm_shared[lid + 32u]; }
    workgroupBarrier();
    if (lid < 16u) { norm_shared[lid] += norm_shared[lid + 16u]; }
    workgroupBarrier();
    if (lid < 8u)  { norm_shared[lid] += norm_shared[lid + 8u]; }
    workgroupBarrier();
    if (lid < 4u)  { norm_shared[lid] += norm_shared[lid + 4u]; }
    workgroupBarrier();
    if (lid < 2u)  { norm_shared[lid] += norm_shared[lid + 2u]; }
    workgroupBarrier();

    let inv_rms = inverseSqrt((norm_shared[0] + norm_shared[1]) / f32(head_dim) + norm_params.eps);
    for (var i = lid; i < head_dim; i += 128u) {
        norm_out[base + i] = norm_x[base + i] * inv_rms * norm_w[i];
    }
}

// =============================================================================
// v0.3 — Batched GPU Prefill Shaders (8 Prompt Tokens Per Weight Read!)
// =============================================================================
// Reads each quantized weight matrix ONCE from GDDR5 VRAM and multiplies it
// against up to 8 prompt tokens simultaneously (`u_pos._p0 = batch_size`).

@group(0) @binding(4) var<uniform> batch_pos: PosUniform;
var<workgroup> mv_batch_shared: array<f32, 512>;

// -----------------------------------------------------------------------------
// B1. Batched Q8_0 MatMul (up to 8 tokens per weight read, 6-barrier parallel reduction!)
// -----------------------------------------------------------------------------
@compute @workgroup_size(64)
fn q8_0_matmul_batch(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let row = wid.y * 32768u + wid.x;
    let lid = lid_v.x;
    if (row >= mv_params.out_dim) {
        return;
    }

    let bs = batch_pos._p0;
    let n_blocks = mv_params.n_blocks;
    let n_words = n_blocks * 8u;
    let row_scale_base = row * n_blocks;
    let row_quant_base = mv_params.out_dim * n_blocks + row * n_words;

    var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
    var a4: f32 = 0.0; var a5: f32 = 0.0; var a6: f32 = 0.0; var a7: f32 = 0.0;
    for (var w = lid; w < n_words; w += 64u) {
        let packed = bitcast<i32>(mv_w[row_quant_base + w]);
        let scale = bitcast<f32>(mv_w[row_scale_base + (w >> 3u)]);
        let qv = vec4<f32>(
            f32(extractBits(packed, 0u, 8u)),
            f32(extractBits(packed, 8u, 8u)),
            f32(extractBits(packed, 16u, 8u)),
            f32(extractBits(packed, 24u, 8u)),
        ) * scale;
        a0 += dot(qv, mv_x[w]);
        if (bs > 1u) { a1 += dot(qv, mv_x[n_words + w]); }
        if (bs > 2u) { a2 += dot(qv, mv_x[2u * n_words + w]); }
        if (bs > 3u) { a3 += dot(qv, mv_x[3u * n_words + w]); }
        if (bs > 4u) { a4 += dot(qv, mv_x[4u * n_words + w]); }
        if (bs > 5u) { a5 += dot(qv, mv_x[5u * n_words + w]); }
        if (bs > 6u) { a6 += dot(qv, mv_x[6u * n_words + w]); }
        if (bs > 7u) { a7 += dot(qv, mv_x[7u * n_words + w]); }
    }

    mv_batch_shared[lid] = a0;
    if (bs > 1u) { mv_batch_shared[64u + lid] = a1; }
    if (bs > 2u) { mv_batch_shared[128u + lid] = a2; }
    if (bs > 3u) { mv_batch_shared[192u + lid] = a3; }
    if (bs > 4u) { mv_batch_shared[256u + lid] = a4; }
    if (bs > 5u) { mv_batch_shared[320u + lid] = a5; }
    if (bs > 6u) { mv_batch_shared[384u + lid] = a6; }
    if (bs > 7u) { mv_batch_shared[448u + lid] = a7; }
    workgroupBarrier();
    if (lid < 32u) { for (var t = 0u; t < bs; t += 1u) { mv_batch_shared[t * 64u + lid] += mv_batch_shared[t * 64u + lid + 32u]; } }
    workgroupBarrier();
    if (lid < 16u) { for (var t = 0u; t < bs; t += 1u) { mv_batch_shared[t * 64u + lid] += mv_batch_shared[t * 64u + lid + 16u]; } }
    workgroupBarrier();
    if (lid < 8u)  { for (var t = 0u; t < bs; t += 1u) { mv_batch_shared[t * 64u + lid] += mv_batch_shared[t * 64u + lid + 8u]; } }
    workgroupBarrier();
    if (lid < 4u)  { for (var t = 0u; t < bs; t += 1u) { mv_batch_shared[t * 64u + lid] += mv_batch_shared[t * 64u + lid + 4u]; } }
    workgroupBarrier();
    if (lid < 2u)  { for (var t = 0u; t < bs; t += 1u) { mv_batch_shared[t * 64u + lid] += mv_batch_shared[t * 64u + lid + 2u]; } }
    workgroupBarrier();
    if (lid < bs) {
        mv_out[lid * mv_params.out_dim + row] = mv_batch_shared[lid * 64u] + mv_batch_shared[lid * 64u + 1u];
    }
}

// -----------------------------------------------------------------------------
// B2. Batched Q4_0 MatMul (up to 8 tokens per weight read, 6-barrier parallel reduction!)
// -----------------------------------------------------------------------------
@compute @workgroup_size(64)
fn q4_0_matmul_batch(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let row = wid.y * 32768u + wid.x;
    let lid = lid_v.x;
    if (row >= mv_params.out_dim) {
        return;
    }

    let bs = batch_pos._p0;
    let n_blocks = mv_params.n_blocks;
    let n_words = n_blocks * 4u;
    let x_stride = n_blocks * 8u;
    let row_scale_words = n_blocks >> 1u;
    let row_scale_base = row * row_scale_words;
    let row_quant_base = mv_params.out_dim * row_scale_words + row * n_words;

    var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
    var a4: f32 = 0.0; var a5: f32 = 0.0; var a6: f32 = 0.0; var a7: f32 = 0.0;
    for (var w = lid; w < n_words; w += 64u) {
        let b = w >> 2u;
        let sub = w & 3u;
        let packed = mv_w[row_quant_base + w];
        let s_pair = unpack2x16float(mv_w[row_scale_base + (b >> 1u)]);
        let scale = select(s_pair.x, s_pair.y, (b & 1u) != 0u);

        let lo = vec4<f32>(
            f32((packed & 0xFu)) - 8.0,
            f32(((packed >> 8u) & 0xFu)) - 8.0,
            f32(((packed >> 16u) & 0xFu)) - 8.0,
            f32(((packed >> 24u) & 0xFu)) - 8.0,
        ) * scale;
        let hi = vec4<f32>(
            f32(((packed >> 4u) & 0xFu)) - 8.0,
            f32(((packed >> 12u) & 0xFu)) - 8.0,
            f32(((packed >> 20u) & 0xFu)) - 8.0,
            f32(((packed >> 28u) & 0xFu)) - 8.0,
        ) * scale;

        let x_lo_off = b * 8u + sub;
        let x_hi_off = x_lo_off + 4u;
        a0 += dot(lo, mv_x[x_lo_off]) + dot(hi, mv_x[x_hi_off]);
        if (bs > 1u) { a1 += dot(lo, mv_x[x_stride + x_lo_off]) + dot(hi, mv_x[x_stride + x_hi_off]); }
        if (bs > 2u) { a2 += dot(lo, mv_x[2u * x_stride + x_lo_off]) + dot(hi, mv_x[2u * x_stride + x_hi_off]); }
        if (bs > 3u) { a3 += dot(lo, mv_x[3u * x_stride + x_lo_off]) + dot(hi, mv_x[3u * x_stride + x_hi_off]); }
        if (bs > 4u) { a4 += dot(lo, mv_x[4u * x_stride + x_lo_off]) + dot(hi, mv_x[4u * x_stride + x_hi_off]); }
        if (bs > 5u) { a5 += dot(lo, mv_x[5u * x_stride + x_lo_off]) + dot(hi, mv_x[5u * x_stride + x_hi_off]); }
        if (bs > 6u) { a6 += dot(lo, mv_x[6u * x_stride + x_lo_off]) + dot(hi, mv_x[6u * x_stride + x_hi_off]); }
        if (bs > 7u) { a7 += dot(lo, mv_x[7u * x_stride + x_lo_off]) + dot(hi, mv_x[7u * x_stride + x_hi_off]); }
    }

    mv_batch_shared[lid] = a0;
    if (bs > 1u) { mv_batch_shared[64u + lid] = a1; }
    if (bs > 2u) { mv_batch_shared[128u + lid] = a2; }
    if (bs > 3u) { mv_batch_shared[192u + lid] = a3; }
    if (bs > 4u) { mv_batch_shared[256u + lid] = a4; }
    if (bs > 5u) { mv_batch_shared[320u + lid] = a5; }
    if (bs > 6u) { mv_batch_shared[384u + lid] = a6; }
    if (bs > 7u) { mv_batch_shared[448u + lid] = a7; }
    workgroupBarrier();
    if (lid < 32u) { for (var t = 0u; t < bs; t += 1u) { mv_batch_shared[t * 64u + lid] += mv_batch_shared[t * 64u + lid + 32u]; } }
    workgroupBarrier();
    if (lid < 16u) { for (var t = 0u; t < bs; t += 1u) { mv_batch_shared[t * 64u + lid] += mv_batch_shared[t * 64u + lid + 16u]; } }
    workgroupBarrier();
    if (lid < 8u)  { for (var t = 0u; t < bs; t += 1u) { mv_batch_shared[t * 64u + lid] += mv_batch_shared[t * 64u + lid + 8u]; } }
    workgroupBarrier();
    if (lid < 4u)  { for (var t = 0u; t < bs; t += 1u) { mv_batch_shared[t * 64u + lid] += mv_batch_shared[t * 64u + lid + 4u]; } }
    workgroupBarrier();
    if (lid < 2u)  { for (var t = 0u; t < bs; t += 1u) { mv_batch_shared[t * 64u + lid] += mv_batch_shared[t * 64u + lid + 2u]; } }
    workgroupBarrier();
    if (lid < bs) {
        mv_out[lid * mv_params.out_dim + row] = mv_batch_shared[lid * 64u] + mv_batch_shared[lid * 64u + 1u];
    }
}

// -----------------------------------------------------------------------------
// B3. Batched Q4_1 / Q4_K MatMul (up to 8 tokens per weight read, 6-barrier parallel reduction!)
// -----------------------------------------------------------------------------
@compute @workgroup_size(64)
fn q4_1_matmul_batch(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let row = wid.y * 32768u + wid.x;
    let lid = lid_v.x;
    if (row >= mv_params.out_dim) {
        return;
    }

    let bs = batch_pos._p0;
    let n_blocks = mv_params.n_blocks;
    let n_words = n_blocks * 4u;
    let x_stride = n_blocks * 8u;
    let row_scale_base = row * n_blocks;
    let row_quant_base = mv_params.out_dim * n_blocks + row * n_words;

    var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
    var a4: f32 = 0.0; var a5: f32 = 0.0; var a6: f32 = 0.0; var a7: f32 = 0.0;
    let ones = vec4<f32>(1.0, 1.0, 1.0, 1.0);
    for (var w = lid; w < n_words; w += 64u) {
        let b = w >> 2u;
        let sub = w & 3u;
        let packed = mv_w[row_quant_base + w];
        let dm = unpack2x16float(mv_w[row_scale_base + b]);
        let d = dm.x;
        let m = dm.y;

        let lo = vec4<f32>(
            f32((packed & 0xFu)),
            f32(((packed >> 8u) & 0xFu)),
            f32(((packed >> 16u) & 0xFu)),
            f32(((packed >> 24u) & 0xFu)),
        ) * d + ones * m;
        let hi = vec4<f32>(
            f32(((packed >> 4u) & 0xFu)),
            f32(((packed >> 12u) & 0xFu)),
            f32(((packed >> 20u) & 0xFu)),
            f32(((packed >> 28u) & 0xFu)),
        ) * d + ones * m;

        let x_lo_off = b * 8u + sub;
        let x_hi_off = x_lo_off + 4u;
        a0 += dot(lo, mv_x[x_lo_off]) + dot(hi, mv_x[x_hi_off]);
        if (bs > 1u) { a1 += dot(lo, mv_x[x_stride + x_lo_off]) + dot(hi, mv_x[x_stride + x_hi_off]); }
        if (bs > 2u) { a2 += dot(lo, mv_x[2u * x_stride + x_lo_off]) + dot(hi, mv_x[2u * x_stride + x_hi_off]); }
        if (bs > 3u) { a3 += dot(lo, mv_x[3u * x_stride + x_lo_off]) + dot(hi, mv_x[3u * x_stride + x_hi_off]); }
        if (bs > 4u) { a4 += dot(lo, mv_x[4u * x_stride + x_lo_off]) + dot(hi, mv_x[4u * x_stride + x_hi_off]); }
        if (bs > 5u) { a5 += dot(lo, mv_x[5u * x_stride + x_lo_off]) + dot(hi, mv_x[5u * x_stride + x_hi_off]); }
        if (bs > 6u) { a6 += dot(lo, mv_x[6u * x_stride + x_lo_off]) + dot(hi, mv_x[6u * x_stride + x_hi_off]); }
        if (bs > 7u) { a7 += dot(lo, mv_x[7u * x_stride + x_lo_off]) + dot(hi, mv_x[7u * x_stride + x_hi_off]); }
    }

    mv_batch_shared[lid] = a0;
    if (bs > 1u) { mv_batch_shared[64u + lid] = a1; }
    if (bs > 2u) { mv_batch_shared[128u + lid] = a2; }
    if (bs > 3u) { mv_batch_shared[192u + lid] = a3; }
    if (bs > 4u) { mv_batch_shared[256u + lid] = a4; }
    if (bs > 5u) { mv_batch_shared[320u + lid] = a5; }
    if (bs > 6u) { mv_batch_shared[384u + lid] = a6; }
    if (bs > 7u) { mv_batch_shared[448u + lid] = a7; }
    workgroupBarrier();
    if (lid < 32u) { for (var t = 0u; t < bs; t += 1u) { mv_batch_shared[t * 64u + lid] += mv_batch_shared[t * 64u + lid + 32u]; } }
    workgroupBarrier();
    if (lid < 16u) { for (var t = 0u; t < bs; t += 1u) { mv_batch_shared[t * 64u + lid] += mv_batch_shared[t * 64u + lid + 16u]; } }
    workgroupBarrier();
    if (lid < 8u)  { for (var t = 0u; t < bs; t += 1u) { mv_batch_shared[t * 64u + lid] += mv_batch_shared[t * 64u + lid + 8u]; } }
    workgroupBarrier();
    if (lid < 4u)  { for (var t = 0u; t < bs; t += 1u) { mv_batch_shared[t * 64u + lid] += mv_batch_shared[t * 64u + lid + 4u]; } }
    workgroupBarrier();
    if (lid < 2u)  { for (var t = 0u; t < bs; t += 1u) { mv_batch_shared[t * 64u + lid] += mv_batch_shared[t * 64u + lid + 2u]; } }
    workgroupBarrier();
    if (lid < bs) {
        mv_out[lid * mv_params.out_dim + row] = mv_batch_shared[lid * 64u] + mv_batch_shared[lid * 64u + 1u];
    }
}

// -----------------------------------------------------------------------------
// B4. Batched Q6_K MatMul (up to 8 tokens per weight read, 6-barrier parallel reduction!)
// -----------------------------------------------------------------------------
@compute @workgroup_size(64)
fn q6_k_matmul_batch(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let row = wid.y * 32768u + wid.x;
    let lid = lid_v.x;
    if (row >= mv_params.out_dim) {
        return;
    }

    let bs = batch_pos._p0;
    let n_sub = mv_params.n_blocks;
    let n_words = n_sub * 4u;
    let row_scale_words = n_sub >> 1u;
    let row_scale_base = row * row_scale_words;
    let row_quant_base = mv_params.out_dim * row_scale_words + row * n_words;

    var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
    var a4: f32 = 0.0; var a5: f32 = 0.0; var a6: f32 = 0.0; var a7: f32 = 0.0;
    for (var w = lid; w < n_words; w += 64u) {
        let sub = w >> 2u;
        let packed = bitcast<i32>(mv_w[row_quant_base + w]);
        let s_pair = unpack2x16float(mv_w[row_scale_base + (sub >> 1u)]);
        let scale = select(s_pair.x, s_pair.y, (sub & 1u) != 0u);
        let qv = vec4<f32>(
            f32(extractBits(packed, 0u, 8u)),
            f32(extractBits(packed, 8u, 8u)),
            f32(extractBits(packed, 16u, 8u)),
            f32(extractBits(packed, 24u, 8u)),
        ) * scale;
        a0 += dot(qv, mv_x[w]);
        if (bs > 1u) { a1 += dot(qv, mv_x[n_words + w]); }
        if (bs > 2u) { a2 += dot(qv, mv_x[2u * n_words + w]); }
        if (bs > 3u) { a3 += dot(qv, mv_x[3u * n_words + w]); }
        if (bs > 4u) { a4 += dot(qv, mv_x[4u * n_words + w]); }
        if (bs > 5u) { a5 += dot(qv, mv_x[5u * n_words + w]); }
        if (bs > 6u) { a6 += dot(qv, mv_x[6u * n_words + w]); }
        if (bs > 7u) { a7 += dot(qv, mv_x[7u * n_words + w]); }
    }

    mv_batch_shared[lid] = a0;
    if (bs > 1u) { mv_batch_shared[64u + lid] = a1; }
    if (bs > 2u) { mv_batch_shared[128u + lid] = a2; }
    if (bs > 3u) { mv_batch_shared[192u + lid] = a3; }
    if (bs > 4u) { mv_batch_shared[256u + lid] = a4; }
    if (bs > 5u) { mv_batch_shared[320u + lid] = a5; }
    if (bs > 6u) { mv_batch_shared[384u + lid] = a6; }
    if (bs > 7u) { mv_batch_shared[448u + lid] = a7; }
    workgroupBarrier();
    if (lid < 32u) { for (var t = 0u; t < bs; t += 1u) { mv_batch_shared[t * 64u + lid] += mv_batch_shared[t * 64u + lid + 32u]; } }
    workgroupBarrier();
    if (lid < 16u) { for (var t = 0u; t < bs; t += 1u) { mv_batch_shared[t * 64u + lid] += mv_batch_shared[t * 64u + lid + 16u]; } }
    workgroupBarrier();
    if (lid < 8u)  { for (var t = 0u; t < bs; t += 1u) { mv_batch_shared[t * 64u + lid] += mv_batch_shared[t * 64u + lid + 8u]; } }
    workgroupBarrier();
    if (lid < 4u)  { for (var t = 0u; t < bs; t += 1u) { mv_batch_shared[t * 64u + lid] += mv_batch_shared[t * 64u + lid + 4u]; } }
    workgroupBarrier();
    if (lid < 2u)  { for (var t = 0u; t < bs; t += 1u) { mv_batch_shared[t * 64u + lid] += mv_batch_shared[t * 64u + lid + 2u]; } }
    workgroupBarrier();
    if (lid < bs) {
        mv_out[lid * mv_params.out_dim + row] = mv_batch_shared[lid * 64u] + mv_batch_shared[lid * 64u + 1u];
    }
}

// -----------------------------------------------------------------------------
// B5. Batched RMSNorm (1 workgroup per token `wid.x = 0..batch_size`)
// -----------------------------------------------------------------------------
@compute @workgroup_size(256)
fn rmsnorm_batch(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let t = wid.x;
    let lid = lid_v.x;
    let dim = norm_params.dim;
    let base = t * dim;

    var ss: f32 = 0.0;
    for (var i = lid; i < dim; i += 256u) {
        let v = norm_x[base + i];
        ss += v * v;
    }
    norm_shared[lid] = ss;
    workgroupBarrier();
    if (lid < 128u) { norm_shared[lid] += norm_shared[lid + 128u]; }
    workgroupBarrier();
    if (lid < 64u)  { norm_shared[lid] += norm_shared[lid + 64u]; }
    workgroupBarrier();
    if (lid < 32u)  { norm_shared[lid] += norm_shared[lid + 32u]; }
    workgroupBarrier();
    if (lid < 16u)  { norm_shared[lid] += norm_shared[lid + 16u]; }
    workgroupBarrier();
    if (lid < 8u)   { norm_shared[lid] += norm_shared[lid + 8u]; }
    workgroupBarrier();
    if (lid < 4u)   { norm_shared[lid] += norm_shared[lid + 4u]; }
    workgroupBarrier();
    if (lid < 2u)   { norm_shared[lid] += norm_shared[lid + 2u]; }
    workgroupBarrier();

    let inv_rms = inverseSqrt((norm_shared[0] + norm_shared[1]) / f32(dim) + norm_params.eps);
    for (var i = lid; i < dim; i += 256u) {
        norm_out[base + i] = norm_x[base + i] * inv_rms * norm_w[i];
    }
}

// -----------------------------------------------------------------------------
// B6. Batched RoPE + KV Cache Write (Llama interleaved & NeoX half-split)
// -----------------------------------------------------------------------------
@compute @workgroup_size(256)
fn rope_batch_and_kv_write(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let p = wid.x * 256u + lid_v.x;
    let t = wid.y;
    let half_head = rope_cfg.head_dim / 2u;
    let total_q_pairs = rope_cfg.n_heads * half_head;
    if (p >= total_q_pairs) {
        return;
    }

    let pos = rope_pos.pos + t;
    let pair_in_head = p % half_head;
    let i = pair_in_head * 2u;
    let freq = 1.0 / pow(rope_cfg.freq_base, f32(i) / f32(rope_cfg.head_dim));
    let angle = f32(pos) * freq;
    let c = cos(angle);
    let s = sin(angle);

    let q_dim = rope_cfg.n_heads * rope_cfg.head_dim;
    let q_idx = t * q_dim + p * 2u;
    let q0 = rope_q[q_idx];
    let q1 = rope_q[q_idx + 1u];
    rope_q[q_idx] = q0 * c - q1 * s;
    rope_q[q_idx + 1u] = q0 * s + q1 * c;

    let total_kv_pairs = rope_cfg.n_kv_heads * half_head;
    if (p < total_kv_pairs) {
        let kv_in_idx = t * rope_cfg.kv_dim + p * 2u;
        let k0 = rope_k[kv_in_idx];
        let k1 = rope_k[kv_in_idx + 1u];
        let cache_u32 = pos_kv_u32_idx(pos, rope_cfg.kv_dim, p);
        rope_k_cache[cache_u32] = pack2x16float(vec2<f32>(k0 * c - k1 * s, k0 * s + k1 * c));
        rope_v_cache[cache_u32] = pack2x16float(vec2<f32>(rope_v[kv_in_idx], rope_v[kv_in_idx + 1u]));
    }
}

@compute @workgroup_size(256)
fn rope_neox_batch_and_kv_write(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let p = wid.x * 256u + lid_v.x;
    let t = wid.y;
    let half_head = rope_cfg.head_dim >> 1u;
    let quarter_head = rope_cfg.head_dim >> 2u;
    let total_q_quads = rope_cfg.n_heads * quarter_head;
    if (p >= total_q_quads) {
        return;
    }

    let pos = rope_pos.pos + t;
    let head_idx = p / quarter_head;
    let i = (p % quarter_head) * 2u;
    let f0 = 1.0 / pow(rope_cfg.freq_base, f32(2u * i) / f32(rope_cfg.head_dim));
    let f1 = 1.0 / pow(rope_cfg.freq_base, f32(2u * (i + 1u)) / f32(rope_cfg.head_dim));
    let a0 = f32(pos) * f0;
    let a1 = f32(pos) * f1;
    let c0 = cos(a0); let s0 = sin(a0);
    let c1 = cos(a1); let s1 = sin(a1);

    let q_dim = rope_cfg.n_heads * rope_cfg.head_dim;
    let idx0 = head_idx * rope_cfg.head_dim + i;
    let idx1 = idx0 + half_head;
    let qb = t * q_dim;
    let q0a = rope_q[qb + idx0];      let q1a = rope_q[qb + idx1];
    let q0b = rope_q[qb + idx0 + 1u]; let q1b = rope_q[qb + idx1 + 1u];
    rope_q[qb + idx0] = q0a * c0 - q1a * s0;
    rope_q[qb + idx1] = q0a * s0 + q1a * c0;
    rope_q[qb + idx0 + 1u] = q0b * c1 - q1b * s1;
    rope_q[qb + idx1 + 1u] = q0b * s1 + q1b * c1;

    let total_kv_quads = rope_cfg.n_kv_heads * quarter_head;
    if (p < total_kv_quads) {
        let kv_base = t * rope_cfg.kv_dim;
        let k0a = rope_k[kv_base + idx0];      let k1a = rope_k[kv_base + idx1];
        let k0b = rope_k[kv_base + idx0 + 1u]; let k1b = rope_k[kv_base + idx1 + 1u];
        let cache_base = pos * (rope_cfg.kv_dim >> 1u);
        rope_k_cache[cache_base + (idx0 >> 1u)] = pack2x16float(vec2<f32>(k0a * c0 - k1a * s0, k0b * c1 - k1b * s1));
        rope_k_cache[cache_base + (idx1 >> 1u)] = pack2x16float(vec2<f32>(k0a * s0 + k1a * c0, k0b * s1 + k1b * c1));
        rope_v_cache[cache_base + (idx0 >> 1u)] = pack2x16float(vec2<f32>(rope_v[kv_base + idx0], rope_v[kv_base + idx0 + 1u]));
        rope_v_cache[cache_base + (idx1 >> 1u)] = pack2x16float(vec2<f32>(rope_v[kv_base + idx1], rope_v[kv_base + idx1 + 1u]));
    }
}

// -----------------------------------------------------------------------------
// B7. Batched Causal FlashAttention (`wid.x = head`, `wid.y = token t in batch`)
// -----------------------------------------------------------------------------
@compute @workgroup_size(64)
fn gqa_attention_batch(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let h = wid.x;
    let tok_t = wid.y;
    let lid = lid_v.x;
    let head_dim = attn_cfg.head_dim;
    let half_d = head_dim >> 1u;
    let kv_half = attn_cfg.kv_dim >> 1u;
    let q_dim = attn_cfg.n_heads * head_dim;
    let kv_head = h / attn_cfg.kv_mul;
    let seq_len = attn_pos.pos + tok_t + 1u;
    let q_base = tok_t * q_dim + h * head_dim;
    let kv_head_half = kv_head * half_d;

    for (var d = lid; d < head_dim; d += 64u) {
        s_q[d] = attn_q[q_base + d];
        s_out[d] = 0.0;
    }
    workgroupBarrier();

    var running_max: f32 = -3.402823e+38;
    var running_sum: f32 = 0.0;

    for (var tile_start = 0u; tile_start < seq_len; tile_start += 64u) {
        let t = tile_start + lid;
        var score: f32 = -3.402823e+38;
        if (t < seq_len) {
            let k_base = t * kv_half + kv_head_half;
            var dot_qk: f32 = 0.0;
            for (var d = 0u; d < half_d; d += 1u) {
                let kv = unpack2x16float(attn_k_cache[k_base + d]);
                dot_qk += s_q[d * 2u] * kv.x + s_q[d * 2u + 1u] * kv.y;
            }
            score = dot_qk * attn_cfg.inv_sqrt_d;
        }
        s_scores[lid] = score;
        s_red[lid] = score;
        workgroupBarrier();

        if (lid < 32u) { s_red[lid] = max(s_red[lid], s_red[lid + 32u]); }
        workgroupBarrier();
        if (lid < 16u) { s_red[lid] = max(s_red[lid], s_red[lid + 16u]); }
        workgroupBarrier();
        if (lid < 8u)  { s_red[lid] = max(s_red[lid], s_red[lid + 8u]); }
        workgroupBarrier();
        if (lid < 4u)  { s_red[lid] = max(s_red[lid], s_red[lid + 4u]); }
        workgroupBarrier();
        if (lid < 2u)  { s_red[lid] = max(s_red[lid], s_red[lid + 2u]); }
        workgroupBarrier();
        let tile_max = max(s_red[0], s_red[1]);
        let new_max = max(running_max, tile_max);
        let rescale = exp(running_max - new_max);
        workgroupBarrier();

        var p: f32 = 0.0;
        if (t < seq_len) {
            p = exp(s_scores[lid] - new_max);
        }
        s_scores[lid] = p;
        s_red[lid] = p;
        workgroupBarrier();

        if (lid < 32u) { s_red[lid] += s_red[lid + 32u]; }
        workgroupBarrier();
        if (lid < 16u) { s_red[lid] += s_red[lid + 16u]; }
        workgroupBarrier();
        if (lid < 8u)  { s_red[lid] += s_red[lid + 8u]; }
        workgroupBarrier();
        if (lid < 4u)  { s_red[lid] += s_red[lid + 4u]; }
        workgroupBarrier();
        if (lid < 2u)  { s_red[lid] += s_red[lid + 2u]; }
        workgroupBarrier();
        let tile_sum = s_red[0] + s_red[1];
        let tile_len = min(64u, seq_len - tile_start);

        for (var d = lid; d < half_d; d += 64u) {
            var acc = vec2<f32>(s_out[d * 2u], s_out[d * 2u + 1u]) * rescale;
            for (var k = 0u; k < tile_len; k += 1u) {
                let tk = tile_start + k;
                acc += s_scores[k] * unpack2x16float(attn_v_cache[tk * kv_half + kv_head_half + d]);
            }
            s_out[d * 2u] = acc.x;
            s_out[d * 2u + 1u] = acc.y;
        }
        workgroupBarrier();

        running_max = new_max;
        running_sum = running_sum * rescale + tile_sum;
    }

    let inv_sum = 1.0 / max(running_sum, 1e-12);
    for (var d = lid; d < head_dim; d += 64u) {
        attn_out[q_base + d] = s_out[d] * inv_sum;
    }
}

// -----------------------------------------------------------------------------
// B8. Batched Elementwise: SwiGLU, Residual Add, and Broadcast Bias Add
// -----------------------------------------------------------------------------
@compute @workgroup_size(256)
fn swiglu_batch(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let i = wid.x * 256u + lid_v.x;
    if (i < vec_params.len) {
        let idx = wid.y * vec_params.len + i;
        let g = vec_a[idx];
        vec_a[idx] = (g / (1.0 + exp(-g))) * vec_b[idx];
    }
}

@compute @workgroup_size(256)
fn vec_add_batch(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let i = wid.x * 256u + lid_v.x;
    if (i < vec_params.len) {
        let idx = wid.y * vec_params.len + i;
        vec_a[idx] += vec_b[idx];
    }
}

@compute @workgroup_size(256)
fn vec_add_bias_batch(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let i = wid.x * 256u + lid_v.x;
    if (i < vec_params.len) {
        let idx = wid.y * vec_params.len + i;
        vec_a[idx] += vec_b[i];
    }
}

// =============================================================================
// v0.3 — Full-VRAM GPU Top-K MoE Router & Indexed Expert Shaders (1 Submit/Tok!)
// =============================================================================
// Eliminates ALL per-layer GPU->CPU router readbacks when all experts fit in VRAM!

struct TopKParams {
    n_experts: u32,
    k: u32,
    normalize: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> tk_params: TopKParams;
@group(0) @binding(1) var<storage, read> tk_logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> tk_ids: array<u32>;
@group(0) @binding(3) var<storage, read_write> tk_weights: array<f32>;

var<workgroup> tk_probs: array<f32, 256>;
var<workgroup> tk_used: array<u32, 256>;

@compute @workgroup_size(1)
fn moe_topk_select() {
    let n = tk_params.n_experts;
    let k = tk_params.k;

    var max_v: f32 = -3.402823e+38;
    for (var i = 0u; i < n; i += 1u) {
        max_v = max(max_v, tk_logits[i]);
    }
    var sum_e: f32 = 0.0;
    for (var i = 0u; i < n; i += 1u) {
        let e = exp(tk_logits[i] - max_v);
        tk_probs[i] = e;
        tk_used[i] = 0u;
        sum_e += e;
    }
    let inv_sum = 1.0 / sum_e;
    for (var i = 0u; i < n; i += 1u) {
        tk_probs[i] *= inv_sum;
    }

    var w_sum: f32 = 0.0;
    for (var slot = 0u; slot < k; slot += 1u) {
        var best_id: u32 = 0u;
        var best_p: f32 = -1.0;
        for (var i = 0u; i < n; i += 1u) {
            if (tk_used[i] == 0u && tk_probs[i] > best_p) {
                best_p = tk_probs[i];
                best_id = i;
            }
        }
        tk_used[best_id] = 1u;
        tk_ids[slot] = best_id;
        tk_weights[slot] = best_p;
        w_sum += best_p;
    }

    if (tk_params.normalize != 0u && w_sum > 0.0) {
        for (var slot = 0u; slot < k; slot += 1u) {
            tk_weights[slot] /= w_sum;
        }
    }
}

// Indexed Q4_0 / Q4_1 expert matvec: reads `expert_id = exp_ids[mv_params._pad]`
// from a contiguous 3D expert buffer `[n_experts][expert_words]`.
@group(0) @binding(4) var<storage, read> exp_ids: array<u32>;

@compute @workgroup_size(128)
fn q4_0_matvec_exp(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let row = wid.x;
    let lid = lid_v.x;
    if (row >= mv_params.out_dim) {
        return;
    }

    let expert_id = exp_ids[mv_params._pad];
    let n_blocks = mv_params.n_blocks;
    let n_words = n_blocks * 4u;
    let row_scale_words = n_blocks >> 1u;
    let expert_words = mv_params.out_dim * (row_scale_words + n_words);
    let exp_base = expert_id * expert_words;
    let row_scale_base = exp_base + row * row_scale_words;
    let row_quant_base = exp_base + mv_params.out_dim * row_scale_words + row * n_words;

    var acc: f32 = 0.0;
    for (var w = lid; w < n_words; w += 128u) {
        let b = w >> 2u;
        let sub = w & 3u;
        let packed = mv_w[row_quant_base + w];
        let s_pair = unpack2x16float(mv_w[row_scale_base + (b >> 1u)]);
        let scale = select(s_pair.x, s_pair.y, (b & 1u) != 0u);

        let lo = vec4<f32>(
            f32((packed & 0xFu)) - 8.0,
            f32(((packed >> 8u) & 0xFu)) - 8.0,
            f32(((packed >> 16u) & 0xFu)) - 8.0,
            f32(((packed >> 24u) & 0xFu)) - 8.0,
        );
        let hi = vec4<f32>(
            f32(((packed >> 4u) & 0xFu)) - 8.0,
            f32(((packed >> 12u) & 0xFu)) - 8.0,
            f32(((packed >> 20u) & 0xFu)) - 8.0,
            f32(((packed >> 28u) & 0xFu)) - 8.0,
        );
        acc += (dot(lo, mv_x[b * 8u + sub]) + dot(hi, mv_x[b * 8u + 4u + sub])) * scale;
    }

    mv_shared[lid] = acc;
    workgroupBarrier();
    if (lid < 64u) { mv_shared[lid] += mv_shared[lid + 64u]; }
    workgroupBarrier();
    if (lid < 32u) { mv_shared[lid] += mv_shared[lid + 32u]; }
    workgroupBarrier();
    if (lid < 16u) { mv_shared[lid] += mv_shared[lid + 16u]; }
    workgroupBarrier();
    if (lid < 8u)  { mv_shared[lid] += mv_shared[lid + 8u]; }
    workgroupBarrier();
    if (lid < 4u)  { mv_shared[lid] += mv_shared[lid + 4u]; }
    workgroupBarrier();
    if (lid < 2u)  { mv_shared[lid] += mv_shared[lid + 2u]; }
    workgroupBarrier();
    if (lid == 0u) {
        mv_out[row] = mv_shared[0] + mv_shared[1];
    }
}

@compute @workgroup_size(128)
fn q4_1_matvec_exp(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let row = wid.x;
    let lid = lid_v.x;
    if (row >= mv_params.out_dim) {
        return;
    }

    let expert_id = exp_ids[mv_params._pad];
    let n_blocks = mv_params.n_blocks;
    let n_words = n_blocks * 4u;
    let expert_words = mv_params.out_dim * n_blocks * 5u;
    let exp_base = expert_id * expert_words;
    let row_scale_base = exp_base + row * n_blocks;
    let row_quant_base = exp_base + mv_params.out_dim * n_blocks + row * n_words;

    var acc: f32 = 0.0;
    let ones = vec4<f32>(1.0, 1.0, 1.0, 1.0);
    for (var w = lid; w < n_words; w += 128u) {
        let b = w >> 2u;
        let sub = w & 3u;
        let packed = mv_w[row_quant_base + w];
        let dm = unpack2x16float(mv_w[row_scale_base + b]);
        let d = dm.x;
        let m = dm.y;

        let lo = vec4<f32>(
            f32((packed & 0xFu)),
            f32(((packed >> 8u) & 0xFu)),
            f32(((packed >> 16u) & 0xFu)),
            f32(((packed >> 24u) & 0xFu)),
        );
        let hi = vec4<f32>(
            f32(((packed >> 4u) & 0xFu)),
            f32(((packed >> 12u) & 0xFu)),
            f32(((packed >> 20u) & 0xFu)),
            f32(((packed >> 28u) & 0xFu)),
        );
        let x_lo = mv_x[b * 8u + sub];
        let x_hi = mv_x[b * 8u + 4u + sub];
        acc += (dot(lo, x_lo) + dot(hi, x_hi)) * d + (dot(ones, x_lo) + dot(ones, x_hi)) * m;
    }

    mv_shared[lid] = acc;
    workgroupBarrier();
    if (lid < 64u) { mv_shared[lid] += mv_shared[lid + 64u]; }
    workgroupBarrier();
    if (lid < 32u) { mv_shared[lid] += mv_shared[lid + 32u]; }
    workgroupBarrier();
    if (lid < 16u) { mv_shared[lid] += mv_shared[lid + 16u]; }
    workgroupBarrier();
    if (lid < 8u)  { mv_shared[lid] += mv_shared[lid + 8u]; }
    workgroupBarrier();
    if (lid < 4u)  { mv_shared[lid] += mv_shared[lid + 4u]; }
    workgroupBarrier();
    if (lid < 2u)  { mv_shared[lid] += mv_shared[lid + 2u]; }
    workgroupBarrier();
    if (lid == 0u) {
        mv_out[row] = mv_shared[0] + mv_shared[1];
    }
}

// Weighted add reading `scale = tk_weights_in[sv_params._pad]` directly from VRAM!
@group(0) @binding(3) var<storage, read> sv_weights: array<f32>;

@compute @workgroup_size(256)
fn vec_add_topk(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < sv_params.len) {
        let scale = sv_weights[sv_params._pad];
        if (sv_params.zero_first != 0u) {
            sv_a[i] = scale * sv_b[i];
        } else {
            sv_a[i] += scale * sv_b[i];
        }
    }
}

// =============================================================================
// v0.4 — Fused Multi-Expert MoE & Dense Gate+Up+SwiGLU Shaders
// =============================================================================
// Replaces 40 MoE dispatches/layer (8x gate, 8x up, 8x swiglu, 8x down, 8x add)
// with just 2 FUSED dispatches/layer saturating all GPU SMs in parallel!

@group(0) @binding(2) var<storage, read> f_w_gate: array<u32>;
@group(0) @binding(3) var<storage, read> f_w_up: array<u32>;
@group(0) @binding(4) var<storage, read> f_exp_ids: array<u32>;
@group(0) @binding(5) var<storage, read_write> f_hb_out: array<f32>;

var<workgroup> f_sg: array<f32, 64>;
var<workgroup> f_su: array<f32, 64>;

// Fused MoE Gate + Up + SwiGLU across all K active experts in ONE 2D dispatch:
// Grid = (hidden_dim, top_k, 1). Reads `mv_x` ONCE for both gate & up!
@compute @workgroup_size(64)
fn moe_gate_up_swiglu_q4_0(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let row = wid.x;
    let k_slot = wid.y;
    let lid = lid_v.x;
    if (row >= mv_params.out_dim) {
        return;
    }

    let expert_id = f_exp_ids[k_slot];
    let n_blocks = mv_params.n_blocks;
    let n_words = n_blocks * 4u;
    let row_scale_words = n_blocks >> 1u;
    let expert_words = mv_params.out_dim * (row_scale_words + n_words);
    let exp_base = expert_id * expert_words;
    let row_scale_base = exp_base + row * row_scale_words;
    let row_quant_base = exp_base + mv_params.out_dim * row_scale_words + row * n_words;

    var acc_g: f32 = 0.0;
    var acc_u: f32 = 0.0;
    for (var w = lid; w < n_words; w += 64u) {
        let b = w >> 2u;
        let sub = w & 3u;
        let x_lo = mv_x[b * 8u + sub];
        let x_hi = mv_x[b * 8u + 4u + sub];

        let pg = f_w_gate[row_quant_base + w];
        let sg_pair = unpack2x16float(f_w_gate[row_scale_base + (b >> 1u)]);
        let sg = select(sg_pair.x, sg_pair.y, (b & 1u) != 0u);
        let lg = vec4<f32>(
            f32((pg & 0xFu)) - 8.0,
            f32(((pg >> 8u) & 0xFu)) - 8.0,
            f32(((pg >> 16u) & 0xFu)) - 8.0,
            f32(((pg >> 24u) & 0xFu)) - 8.0,
        );
        let hg = vec4<f32>(
            f32(((pg >> 4u) & 0xFu)) - 8.0,
            f32(((pg >> 12u) & 0xFu)) - 8.0,
            f32(((pg >> 20u) & 0xFu)) - 8.0,
            f32(((pg >> 28u) & 0xFu)) - 8.0,
        );
        acc_g += (dot(lg, x_lo) + dot(hg, x_hi)) * sg;

        let pu = f_w_up[row_quant_base + w];
        let su_pair = unpack2x16float(f_w_up[row_scale_base + (b >> 1u)]);
        let su = select(su_pair.x, su_pair.y, (b & 1u) != 0u);
        let lu = vec4<f32>(
            f32((pu & 0xFu)) - 8.0,
            f32(((pu >> 8u) & 0xFu)) - 8.0,
            f32(((pu >> 16u) & 0xFu)) - 8.0,
            f32(((pu >> 24u) & 0xFu)) - 8.0,
        );
        let hu = vec4<f32>(
            f32(((pu >> 4u) & 0xFu)) - 8.0,
            f32(((pu >> 12u) & 0xFu)) - 8.0,
            f32(((pu >> 20u) & 0xFu)) - 8.0,
            f32(((pu >> 28u) & 0xFu)) - 8.0,
        );
        acc_u += (dot(lu, x_lo) + dot(hu, x_hi)) * su;
    }

    f_sg[lid] = acc_g;
    f_su[lid] = acc_u;
    workgroupBarrier();
    if (lid < 32u) { f_sg[lid] += f_sg[lid + 32u]; f_su[lid] += f_su[lid + 32u]; }
    workgroupBarrier();
    if (lid < 16u) { f_sg[lid] += f_sg[lid + 16u]; f_su[lid] += f_su[lid + 16u]; }
    workgroupBarrier();
    if (lid < 8u)  { f_sg[lid] += f_sg[lid + 8u];  f_su[lid] += f_su[lid + 8u];  }
    workgroupBarrier();
    if (lid < 4u)  { f_sg[lid] += f_sg[lid + 4u];  f_su[lid] += f_su[lid + 4u];  }
    workgroupBarrier();
    if (lid < 2u)  { f_sg[lid] += f_sg[lid + 2u];  f_su[lid] += f_su[lid + 2u];  }
    workgroupBarrier();
    if (lid == 0u) {
        let g = f_sg[0] + f_sg[1];
        let u = f_su[0] + f_su[1];
        f_hb_out[k_slot * mv_params.out_dim + row] = (g / (1.0 + exp(-g))) * u;
    }
}

// Fused MoE Down-Projection + Weighted Top-K Reduction + Residual Add (`x[row] += sum_k w_k * down_k(hb_k)`):
// Grid = (dim, 1, 1). Replaces 16 dispatches (8x down + 8x vec_add_topk) with ONE dispatch!
@group(0) @binding(5) var<storage, read> exp_weights_in: array<f32>;

@compute @workgroup_size(64)
fn moe_down_reduce_q4_0(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let row = wid.x;
    let lid = lid_v.x;
    if (row >= mv_params.out_dim) {
        return;
    }

    let top_k = mv_params._pad;
    let n_blocks = mv_params.n_blocks;
    let n_words = n_blocks * 4u;
    let x_stride = n_blocks * 8u;
    let row_scale_words = n_blocks >> 1u;
    let expert_words = mv_params.out_dim * (row_scale_words + n_words);

    var total_acc: f32 = 0.0;
    for (var k = 0u; k < top_k; k += 1u) {
        let expert_id = exp_ids[k];
        let wk = exp_weights_in[k];
        let exp_base = expert_id * expert_words;
        let row_scale_base = exp_base + row * row_scale_words;
        let row_quant_base = exp_base + mv_params.out_dim * row_scale_words + row * n_words;
        let x_base = k * x_stride;

        var e_acc: f32 = 0.0;
        for (var w = lid; w < n_words; w += 64u) {
            let b = w >> 2u;
            let sub = w & 3u;
            let packed = mv_w[row_quant_base + w];
            let s_pair = unpack2x16float(mv_w[row_scale_base + (b >> 1u)]);
            let scale = select(s_pair.x, s_pair.y, (b & 1u) != 0u);
            let lo = vec4<f32>(
                f32((packed & 0xFu)) - 8.0,
                f32(((packed >> 8u) & 0xFu)) - 8.0,
                f32(((packed >> 16u) & 0xFu)) - 8.0,
                f32(((packed >> 24u) & 0xFu)) - 8.0,
            );
            let hi = vec4<f32>(
                f32(((packed >> 4u) & 0xFu)) - 8.0,
                f32(((packed >> 12u) & 0xFu)) - 8.0,
                f32(((packed >> 20u) & 0xFu)) - 8.0,
                f32(((packed >> 28u) & 0xFu)) - 8.0,
            );
            e_acc += (dot(lo, mv_x[x_base + b * 8u + sub]) + dot(hi, mv_x[x_base + b * 8u + 4u + sub])) * scale;
        }
        total_acc += e_acc * wk;
    }

    f_sg[lid] = total_acc;
    workgroupBarrier();
    if (lid < 32u) { f_sg[lid] += f_sg[lid + 32u]; }
    workgroupBarrier();
    if (lid < 16u) { f_sg[lid] += f_sg[lid + 16u]; }
    workgroupBarrier();
    if (lid < 8u)  { f_sg[lid] += f_sg[lid + 8u]; }
    workgroupBarrier();
    if (lid < 4u)  { f_sg[lid] += f_sg[lid + 4u]; }
    workgroupBarrier();
    if (lid < 2u)  { f_sg[lid] += f_sg[lid + 2u]; }
    workgroupBarrier();
    if (lid == 0u) {
        mv_out[row] += f_sg[0] + f_sg[1];
    }
}

@compute @workgroup_size(64)
fn moe_down_reduce_q4_1(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let row = wid.x;
    let lid = lid_v.x;
    if (row >= mv_params.out_dim) {
        return;
    }

    let top_k = mv_params._pad;
    let n_blocks = mv_params.n_blocks;
    let n_words = n_blocks * 4u;
    let x_stride = n_blocks * 8u;
    let expert_words = mv_params.out_dim * n_blocks * 5u;
    let ones = vec4<f32>(1.0, 1.0, 1.0, 1.0);

    var total_acc: f32 = 0.0;
    for (var k = 0u; k < top_k; k += 1u) {
        let expert_id = exp_ids[k];
        let wk = exp_weights_in[k];
        let exp_base = expert_id * expert_words;
        let row_scale_base = exp_base + row * n_blocks;
        let row_quant_base = exp_base + mv_params.out_dim * n_blocks + row * n_words;
        let x_base = k * x_stride;

        var e_acc: f32 = 0.0;
        for (var w = lid; w < n_words; w += 64u) {
            let b = w >> 2u;
            let sub = w & 3u;
            let packed = mv_w[row_quant_base + w];
            let dm = unpack2x16float(mv_w[row_scale_base + b]);
            let lo = vec4<f32>(
                f32((packed & 0xFu)),
                f32(((packed >> 8u) & 0xFu)),
                f32(((packed >> 16u) & 0xFu)),
                f32(((packed >> 24u) & 0xFu)),
            );
            let hi = vec4<f32>(
                f32(((packed >> 4u) & 0xFu)),
                f32(((packed >> 12u) & 0xFu)),
                f32(((packed >> 20u) & 0xFu)),
                f32(((packed >> 28u) & 0xFu)),
            );
            let x_lo = mv_x[x_base + b * 8u + sub];
            let x_hi = mv_x[x_base + b * 8u + 4u + sub];
            e_acc += (dot(lo, x_lo) + dot(hi, x_hi)) * dm.x + (dot(ones, x_lo) + dot(ones, x_hi)) * dm.y;
        }
        total_acc += e_acc * wk;
    }

    f_sg[lid] = total_acc;
    workgroupBarrier();
    if (lid < 32u) { f_sg[lid] += f_sg[lid + 32u]; }
    workgroupBarrier();
    if (lid < 16u) { f_sg[lid] += f_sg[lid + 16u]; }
    workgroupBarrier();
    if (lid < 8u)  { f_sg[lid] += f_sg[lid + 8u]; }
    workgroupBarrier();
    if (lid < 4u)  { f_sg[lid] += f_sg[lid + 4u]; }
    workgroupBarrier();
    if (lid < 2u)  { f_sg[lid] += f_sg[lid + 2u]; }
    workgroupBarrier();
    if (lid == 0u) {
        mv_out[row] += f_sg[0] + f_sg[1];
    }
}

// Fused Dense Gate + Up + SwiGLU for Q4_1/Q4_K & Q8_0 (Llama-3.2-3B, Qwen2.5-3B, TinyLlama!)
// Reads `mv_x` ONCE for both gate & up and eliminates the separate SwiGLU dispatch!
@group(0) @binding(4) var<storage, read_write> dense_hb_out: array<f32>;

@compute @workgroup_size(64)
fn dense_gate_up_swiglu_q4_1(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let row = wid.x;
    let lid = lid_v.x;
    if (row >= mv_params.out_dim) {
        return;
    }

    let n_blocks = mv_params.n_blocks;
    let n_words = n_blocks * 4u;
    let row_scale_base = row * n_blocks;
    let row_quant_base = mv_params.out_dim * n_blocks + row * n_words;
    let ones = vec4<f32>(1.0, 1.0, 1.0, 1.0);

    var acc_g: f32 = 0.0;
    var acc_u: f32 = 0.0;
    for (var w = lid; w < n_words; w += 64u) {
        let b = w >> 2u;
        let sub = w & 3u;
        let x_lo = mv_x[b * 8u + sub];
        let x_hi = mv_x[b * 8u + 4u + sub];
        let x_sum = dot(ones, x_lo) + dot(ones, x_hi);

        let pg = f_w_gate[row_quant_base + w];
        let dmg = unpack2x16float(f_w_gate[row_scale_base + b]);
        let lg = vec4<f32>(
            f32((pg & 0xFu)),
            f32(((pg >> 8u) & 0xFu)),
            f32(((pg >> 16u) & 0xFu)),
            f32(((pg >> 24u) & 0xFu)),
        );
        let hg = vec4<f32>(
            f32(((pg >> 4u) & 0xFu)),
            f32(((pg >> 12u) & 0xFu)),
            f32(((pg >> 20u) & 0xFu)),
            f32(((pg >> 28u) & 0xFu)),
        );
        acc_g += (dot(lg, x_lo) + dot(hg, x_hi)) * dmg.x + x_sum * dmg.y;

        let pu = f_w_up[row_quant_base + w];
        let dmu = unpack2x16float(f_w_up[row_scale_base + b]);
        let lu = vec4<f32>(
            f32((pu & 0xFu)),
            f32(((pu >> 8u) & 0xFu)),
            f32(((pu >> 16u) & 0xFu)),
            f32(((pu >> 24u) & 0xFu)),
        );
        let hu = vec4<f32>(
            f32(((pu >> 4u) & 0xFu)),
            f32(((pu >> 12u) & 0xFu)),
            f32(((pu >> 20u) & 0xFu)),
            f32(((pu >> 28u) & 0xFu)),
        );
        acc_u += (dot(lu, x_lo) + dot(hu, x_hi)) * dmu.x + x_sum * dmu.y;
    }

    f_sg[lid] = acc_g;
    f_su[lid] = acc_u;
    workgroupBarrier();
    if (lid < 32u) { f_sg[lid] += f_sg[lid + 32u]; f_su[lid] += f_su[lid + 32u]; }
    workgroupBarrier();
    if (lid < 16u) { f_sg[lid] += f_sg[lid + 16u]; f_su[lid] += f_su[lid + 16u]; }
    workgroupBarrier();
    if (lid < 8u)  { f_sg[lid] += f_sg[lid + 8u];  f_su[lid] += f_su[lid + 8u];  }
    workgroupBarrier();
    if (lid < 4u)  { f_sg[lid] += f_sg[lid + 4u];  f_su[lid] += f_su[lid + 4u];  }
    workgroupBarrier();
    if (lid < 2u)  { f_sg[lid] += f_sg[lid + 2u];  f_su[lid] += f_su[lid + 2u];  }
    workgroupBarrier();
    if (lid == 0u) {
        let g = f_sg[0] + f_sg[1];
        let u = f_su[0] + f_su[1];
        dense_hb_out[row] = (g / (1.0 + exp(-g))) * u;
    }
}

@compute @workgroup_size(64)
fn dense_gate_up_swiglu_q8_0(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let row = wid.x;
    let lid = lid_v.x;
    if (row >= mv_params.out_dim) {
        return;
    }

    let n_blocks = mv_params.n_blocks;
    let n_words = n_blocks * 8u;
    let row_scale_base = row * n_blocks;
    let row_quant_base = mv_params.out_dim * n_blocks + row * n_words;

    var acc_g: f32 = 0.0;
    var acc_u: f32 = 0.0;
    for (var w = lid; w < n_words; w += 64u) {
        let b = w >> 3u;
        let xv = mv_x[w];

        let pg = bitcast<i32>(f_w_gate[row_quant_base + w]);
        let sg = bitcast<f32>(f_w_gate[row_scale_base + b]);
        let qg = vec4<f32>(
            f32(extractBits(pg, 0u, 8u)),
            f32(extractBits(pg, 8u, 8u)),
            f32(extractBits(pg, 16u, 8u)),
            f32(extractBits(pg, 24u, 8u)),
        );
        acc_g += dot(qg, xv) * sg;

        let pu = bitcast<i32>(f_w_up[row_quant_base + w]);
        let su = bitcast<f32>(f_w_up[row_scale_base + b]);
        let qu = vec4<f32>(
            f32(extractBits(pu, 0u, 8u)),
            f32(extractBits(pu, 8u, 8u)),
            f32(extractBits(pu, 16u, 8u)),
            f32(extractBits(pu, 24u, 8u)),
        );
        acc_u += dot(qu, xv) * su;
    }

    f_sg[lid] = acc_g;
    f_su[lid] = acc_u;
    workgroupBarrier();
    if (lid < 32u) { f_sg[lid] += f_sg[lid + 32u]; f_su[lid] += f_su[lid + 32u]; }
    workgroupBarrier();
    if (lid < 16u) { f_sg[lid] += f_sg[lid + 16u]; f_su[lid] += f_su[lid + 16u]; }
    workgroupBarrier();
    if (lid < 8u)  { f_sg[lid] += f_sg[lid + 8u];  f_su[lid] += f_su[lid + 8u];  }
    workgroupBarrier();
    if (lid < 4u)  { f_sg[lid] += f_sg[lid + 4u];  f_su[lid] += f_su[lid + 4u];  }
    workgroupBarrier();
    if (lid < 2u)  { f_sg[lid] += f_sg[lid + 2u];  f_su[lid] += f_su[lid + 2u];  }
    workgroupBarrier();
    if (lid == 0u) {
        let g = f_sg[0] + f_sg[1];
        let u = f_su[0] + f_su[1];
        dense_hb_out[row] = (g / (1.0 + exp(-g))) * u;
    }
}

// =============================================================================
// v0.5 — Coalesced SoA Q5_K Matrix-Vector & Batched MatMul (Unlocks Q5_K_M/S!)
// =============================================================================
// Memory layout in `mv_w`:
//   Region 1 [0 .. out_dim * n_blocks)                     : u32 packed f16 (d, -min)
//   Region 2 [out_dim * n_blocks .. out_dim * n_blocks * 2): u32 32-bit high-bit mask
//   Region 3 [out_dim * n_blocks * 2 .. out_dim * n_blocks * 6): u32 packed 4-bit nibbles
@compute @workgroup_size(64)
fn q5_k_matvec(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let row = wid.y * 32768u + wid.x;
    let lid = lid_v.x;
    if (row >= mv_params.out_dim) {
        return;
    }

    let n_blocks = mv_params.n_blocks;
    let n_words = n_blocks * 4u;
    let row_scale_base = row * n_blocks;
    let row_qh_base = mv_params.out_dim * n_blocks + row * n_blocks;
    let row_quant_base = mv_params.out_dim * n_blocks * 2u + row * n_words;

    var acc: f32 = 0.0;
    let ones = vec4<f32>(1.0, 1.0, 1.0, 1.0);
    for (var w = lid; w < n_words; w += 64u) {
        let b = w >> 2u;
        let sub = w & 3u;
        let packed = mv_w[row_quant_base + w];
        let qh = mv_w[row_qh_base + b];
        let dm = unpack2x16float(mv_w[row_scale_base + b]);
        let sh = sub * 4u;

        let lo = vec4<f32>(
            f32((packed & 0xFu) | (((qh >> (sh + 0u)) & 1u) << 4u)),
            f32(((packed >> 8u) & 0xFu) | (((qh >> (sh + 1u)) & 1u) << 4u)),
            f32(((packed >> 16u) & 0xFu) | (((qh >> (sh + 2u)) & 1u) << 4u)),
            f32(((packed >> 24u) & 0xFu) | (((qh >> (sh + 3u)) & 1u) << 4u)),
        );
        let hi = vec4<f32>(
            f32(((packed >> 4u) & 0xFu) | (((qh >> (16u + sh + 0u)) & 1u) << 4u)),
            f32(((packed >> 12u) & 0xFu) | (((qh >> (16u + sh + 1u)) & 1u) << 4u)),
            f32(((packed >> 20u) & 0xFu) | (((qh >> (16u + sh + 2u)) & 1u) << 4u)),
            f32(((packed >> 28u) & 0xFu) | (((qh >> (16u + sh + 3u)) & 1u) << 4u)),
        );

        let x_lo = mv_x[b * 8u + sub];
        let x_hi = mv_x[b * 8u + 4u + sub];
        acc += (dot(lo, x_lo) + dot(hi, x_hi)) * dm.x + (dot(ones, x_lo) + dot(ones, x_hi)) * dm.y;
    }

    mv_shared[lid] = acc;
    workgroupBarrier();
    if (lid < 32u) { mv_shared[lid] += mv_shared[lid + 32u]; }
    workgroupBarrier();
    if (lid < 16u) { mv_shared[lid] += mv_shared[lid + 16u]; }
    workgroupBarrier();
    if (lid < 8u)  { mv_shared[lid] += mv_shared[lid + 8u]; }
    workgroupBarrier();
    if (lid < 4u)  { mv_shared[lid] += mv_shared[lid + 4u]; }
    workgroupBarrier();
    if (lid < 2u)  { mv_shared[lid] += mv_shared[lid + 2u]; }
    workgroupBarrier();
    if (lid == 0u) {
        mv_out[row] = mv_shared[0] + mv_shared[1];
    }
}

@compute @workgroup_size(64)
fn q5_k_matmul_batch(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let row = wid.y * 32768u + wid.x;
    let lid = lid_v.x;
    if (row >= mv_params.out_dim) {
        return;
    }

    let bs = batch_pos._p0;
    let n_blocks = mv_params.n_blocks;
    let n_words = n_blocks * 4u;
    let x_stride = n_blocks * 8u;
    let row_scale_base = row * n_blocks;
    let row_qh_base = mv_params.out_dim * n_blocks + row * n_blocks;
    let row_quant_base = mv_params.out_dim * n_blocks * 2u + row * n_words;

    var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
    var a4: f32 = 0.0; var a5: f32 = 0.0; var a6: f32 = 0.0; var a7: f32 = 0.0;
    let ones = vec4<f32>(1.0, 1.0, 1.0, 1.0);
    for (var w = lid; w < n_words; w += 64u) {
        let b = w >> 2u;
        let sub = w & 3u;
        let packed = mv_w[row_quant_base + w];
        let qh = mv_w[row_qh_base + b];
        let dm = unpack2x16float(mv_w[row_scale_base + b]);
        let sh = sub * 4u;

        let lo = vec4<f32>(
            f32((packed & 0xFu) | (((qh >> (sh + 0u)) & 1u) << 4u)),
            f32(((packed >> 8u) & 0xFu) | (((qh >> (sh + 1u)) & 1u) << 4u)),
            f32(((packed >> 16u) & 0xFu) | (((qh >> (sh + 2u)) & 1u) << 4u)),
            f32(((packed >> 24u) & 0xFu) | (((qh >> (sh + 3u)) & 1u) << 4u)),
        ) * dm.x + ones * dm.y;
        let hi = vec4<f32>(
            f32(((packed >> 4u) & 0xFu) | (((qh >> (16u + sh + 0u)) & 1u) << 4u)),
            f32(((packed >> 12u) & 0xFu) | (((qh >> (16u + sh + 1u)) & 1u) << 4u)),
            f32(((packed >> 20u) & 0xFu) | (((qh >> (16u + sh + 2u)) & 1u) << 4u)),
            f32(((packed >> 28u) & 0xFu) | (((qh >> (16u + sh + 3u)) & 1u) << 4u)),
        ) * dm.x + ones * dm.y;

        let x_lo_off = b * 8u + sub;
        let x_hi_off = x_lo_off + 4u;
        a0 += dot(lo, mv_x[x_lo_off]) + dot(hi, mv_x[x_hi_off]);
        if (bs > 1u) { a1 += dot(lo, mv_x[x_stride + x_lo_off]) + dot(hi, mv_x[x_stride + x_hi_off]); }
        if (bs > 2u) { a2 += dot(lo, mv_x[2u * x_stride + x_lo_off]) + dot(hi, mv_x[2u * x_stride + x_hi_off]); }
        if (bs > 3u) { a3 += dot(lo, mv_x[3u * x_stride + x_lo_off]) + dot(hi, mv_x[3u * x_stride + x_hi_off]); }
        if (bs > 4u) { a4 += dot(lo, mv_x[4u * x_stride + x_lo_off]) + dot(hi, mv_x[4u * x_stride + x_hi_off]); }
        if (bs > 5u) { a5 += dot(lo, mv_x[5u * x_stride + x_lo_off]) + dot(hi, mv_x[5u * x_stride + x_hi_off]); }
        if (bs > 6u) { a6 += dot(lo, mv_x[6u * x_stride + x_lo_off]) + dot(hi, mv_x[6u * x_stride + x_hi_off]); }
        if (bs > 7u) { a7 += dot(lo, mv_x[7u * x_stride + x_lo_off]) + dot(hi, mv_x[7u * x_stride + x_hi_off]); }
    }

    mv_batch_shared[lid] = a0;
    if (bs > 1u) { mv_batch_shared[64u + lid] = a1; }
    if (bs > 2u) { mv_batch_shared[128u + lid] = a2; }
    if (bs > 3u) { mv_batch_shared[192u + lid] = a3; }
    if (bs > 4u) { mv_batch_shared[256u + lid] = a4; }
    if (bs > 5u) { mv_batch_shared[320u + lid] = a5; }
    if (bs > 6u) { mv_batch_shared[384u + lid] = a6; }
    if (bs > 7u) { mv_batch_shared[448u + lid] = a7; }
    workgroupBarrier();
    if (lid < 32u) { for (var t = 0u; t < bs; t += 1u) { mv_batch_shared[t * 64u + lid] += mv_batch_shared[t * 64u + lid + 32u]; } }
    workgroupBarrier();
    if (lid < 16u) { for (var t = 0u; t < bs; t += 1u) { mv_batch_shared[t * 64u + lid] += mv_batch_shared[t * 64u + lid + 16u]; } }
    workgroupBarrier();
    if (lid < 8u)  { for (var t = 0u; t < bs; t += 1u) { mv_batch_shared[t * 64u + lid] += mv_batch_shared[t * 64u + lid + 8u]; } }
    workgroupBarrier();
    if (lid < 4u)  { for (var t = 0u; t < bs; t += 1u) { mv_batch_shared[t * 64u + lid] += mv_batch_shared[t * 64u + lid + 4u]; } }
    workgroupBarrier();
    if (lid < 2u)  { for (var t = 0u; t < bs; t += 1u) { mv_batch_shared[t * 64u + lid] += mv_batch_shared[t * 64u + lid + 2u]; } }
    workgroupBarrier();
    if (lid < bs) {
        mv_out[lid * mv_params.out_dim + row] = mv_batch_shared[lid * 64u] + mv_batch_shared[lid * 64u + 1u];
    }
}

// Fused Q4_0 Gate + Up + SwiGLU for Dynamic 3-Tier VRAM MoE Slots (Qwen3-30B-A3B!)
// Replaces 3 dispatches per expert (gate + up + swiglu) with ONE dispatch (saves 768 dispatches/tok!).
@compute @workgroup_size(64)
fn dense_gate_up_swiglu_q4_0(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let row = wid.x;
    let lid = lid_v.x;
    if (row >= mv_params.out_dim) {
        return;
    }

    let n_blocks = mv_params.n_blocks;
    let n_words = n_blocks * 4u;
    let row_scale_words = n_blocks >> 1u;
    let row_scale_base = row * row_scale_words;
    let row_quant_base = mv_params.out_dim * row_scale_words + row * n_words;

    var acc_g: f32 = 0.0;
    var acc_u: f32 = 0.0;
    for (var w = lid; w < n_words; w += 64u) {
        let b = w >> 2u;
        let sub = w & 3u;
        let x_lo = mv_x[b * 8u + sub];
        let x_hi = mv_x[b * 8u + 4u + sub];

        let pg = f_w_gate[row_quant_base + w];
        let sg_pair = unpack2x16float(f_w_gate[row_scale_base + (b >> 1u)]);
        let sg = select(sg_pair.x, sg_pair.y, (b & 1u) != 0u);
        let lg = vec4<f32>(
            f32((pg & 0xFu)) - 8.0,
            f32(((pg >> 8u) & 0xFu)) - 8.0,
            f32(((pg >> 16u) & 0xFu)) - 8.0,
            f32(((pg >> 24u) & 0xFu)) - 8.0,
        );
        let hg = vec4<f32>(
            f32(((pg >> 4u) & 0xFu)) - 8.0,
            f32(((pg >> 12u) & 0xFu)) - 8.0,
            f32(((pg >> 20u) & 0xFu)) - 8.0,
            f32(((pg >> 28u) & 0xFu)) - 8.0,
        );
        acc_g += (dot(lg, x_lo) + dot(hg, x_hi)) * sg;

        let pu = f_w_up[row_quant_base + w];
        let su_pair = unpack2x16float(f_w_up[row_scale_base + (b >> 1u)]);
        let su = select(su_pair.x, su_pair.y, (b & 1u) != 0u);
        let lu = vec4<f32>(
            f32((pu & 0xFu)) - 8.0,
            f32(((pu >> 8u) & 0xFu)) - 8.0,
            f32(((pu >> 16u) & 0xFu)) - 8.0,
            f32(((pu >> 24u) & 0xFu)) - 8.0,
        );
        let hu = vec4<f32>(
            f32(((pu >> 4u) & 0xFu)) - 8.0,
            f32(((pu >> 12u) & 0xFu)) - 8.0,
            f32(((pu >> 20u) & 0xFu)) - 8.0,
            f32(((pu >> 28u) & 0xFu)) - 8.0,
        );
        acc_u += (dot(lu, x_lo) + dot(hu, x_hi)) * su;
    }

    f_sg[lid] = acc_g;
    f_su[lid] = acc_u;
    workgroupBarrier();
    if (lid < 32u) { f_sg[lid] += f_sg[lid + 32u]; f_su[lid] += f_su[lid + 32u]; }
    workgroupBarrier();
    if (lid < 16u) { f_sg[lid] += f_sg[lid + 16u]; f_su[lid] += f_su[lid + 16u]; }
    workgroupBarrier();
    if (lid < 8u)  { f_sg[lid] += f_sg[lid + 8u];  f_su[lid] += f_su[lid + 8u];  }
    workgroupBarrier();
    if (lid < 4u)  { f_sg[lid] += f_sg[lid + 4u];  f_su[lid] += f_su[lid + 4u];  }
    workgroupBarrier();
    if (lid < 2u)  { f_sg[lid] += f_sg[lid + 2u];  f_su[lid] += f_su[lid + 2u];  }
    workgroupBarrier();
    if (lid == 0u) {
        let g = f_sg[0] + f_sg[1];
        let u = f_su[0] + f_su[1];
        dense_hb_out[row] = (g / (1.0 + exp(-g))) * u;
    }
}

// GeGLU activation for Gemma / Gemma 2: `gelu_tanh(gate) * up`
@compute @workgroup_size(256)
fn geglu(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < vec_params.len) {
        let g = vec_a[i];
        let gelu = 0.5 * g * (1.0 + tanh(0.7978845608 * (g + 0.044715 * g * g * g)));
        vec_a[i] = gelu * vec_b[i];
    }
}

@compute @workgroup_size(256)
fn geglu_batch(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let i = wid.x * 256u + lid_v.x;
    if (i < vec_params.len) {
        let idx = wid.y * vec_params.len + i;
        let g = vec_a[idx];
        let gelu = 0.5 * g * (1.0 + tanh(0.7978845608 * (g + 0.044715 * g * g * g)));
        vec_a[idx] = gelu * vec_b[idx];
    }
}

// =============================================================================
// v1.0 — Native 144-Byte Q4_K SoA Kernels (Exact 18 B / 32 Weights, -10% VRAM/BW!)
// =============================================================================
fn q4_k_scale_min(sc0: u32, sc1: u32, sc2: u32, s: u32) -> vec2<f32> {
    if (s < 4u) {
        let sh = s * 8u;
        return vec2<f32>(f32((sc0 >> sh) & 63u), f32((sc1 >> sh) & 63u));
    } else {
        let sh = (s - 4u) * 8u;
        let b_hi = (sc2 >> sh) & 0xFFu;
        let sc = (b_hi & 0xFu) | ((((sc0 >> sh) >> 6u) & 3u) << 4u);
        let m = (b_hi >> 4u) | ((((sc1 >> sh) >> 6u) & 3u) << 4u);
        return vec2<f32>(f32(sc), f32(m));
    }
}

@compute @workgroup_size(64)
fn q4_k_matvec(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let row = wid.x;
    let lid = lid_v.x;
    if (row >= mv_params.out_dim) {
        return;
    }

    let n_super = mv_params.n_blocks;
    let n_words = n_super * 32u;
    let row_hdr_base = row * n_super * 4u;
    let row_quant_base = mv_params.out_dim * n_super * 4u + row * n_words;

    var acc: f32 = 0.0;
    let ones = vec4<f32>(1.0, 1.0, 1.0, 1.0);
    for (var w = lid; w < n_words; w += 64u) {
        let sb = w >> 5u;
        let w_in = w & 31u;
        let j = w_in >> 3u;
        let sub = w_in & 7u;

        let hdr_off = row_hdr_base + sb * 4u;
        let ddm = unpack2x16float(mv_w[hdr_off]);
        let sc0 = mv_w[hdr_off + 1u];
        let sc1 = mv_w[hdr_off + 2u];
        let sc2 = mv_w[hdr_off + 3u];
        let sm1 = q4_k_scale_min(sc0, sc1, sc2, j * 2u);
        let sm2 = q4_k_scale_min(sc0, sc1, sc2, j * 2u + 1u);

        let packed = mv_w[row_quant_base + w];
        let lo = vec4<f32>(
            f32((packed & 0xFu)),
            f32(((packed >> 8u) & 0xFu)),
            f32(((packed >> 16u) & 0xFu)),
            f32(((packed >> 24u) & 0xFu)),
        );
        let hi = vec4<f32>(
            f32(((packed >> 4u) & 0xFu)),
            f32(((packed >> 12u) & 0xFu)),
            f32(((packed >> 20u) & 0xFu)),
            f32(((packed >> 28u) & 0xFu)),
        );

        let x_base = sb * 64u + j * 16u + sub;
        let x_lo = mv_x[x_base];
        let x_hi = mv_x[x_base + 8u];
        acc += dot(lo, x_lo) * (ddm.x * sm1.x) - dot(ones, x_lo) * (ddm.y * sm1.y)
             + dot(hi, x_hi) * (ddm.x * sm2.x) - dot(ones, x_hi) * (ddm.y * sm2.y);
    }

    mv_shared[lid] = acc;
    workgroupBarrier();
    if (lid < 32u) { mv_shared[lid] += mv_shared[lid + 32u]; }
    workgroupBarrier();
    if (lid < 16u) { mv_shared[lid] += mv_shared[lid + 16u]; }
    workgroupBarrier();
    if (lid < 8u)  { mv_shared[lid] += mv_shared[lid + 8u]; }
    workgroupBarrier();
    if (lid < 4u)  { mv_shared[lid] += mv_shared[lid + 4u]; }
    workgroupBarrier();
    if (lid < 2u)  { mv_shared[lid] += mv_shared[lid + 2u]; }
    workgroupBarrier();
    if (lid == 0u) {
        mv_out[row] = mv_shared[0] + mv_shared[1];
    }
}

@compute @workgroup_size(128)
fn q4_k_matmul_batch(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let row = wid.x;
    let lid = lid_v.x;
    if (row >= mv_params.out_dim) {
        return;
    }

    let bs = batch_pos._p0;
    let n_super = mv_params.n_blocks;
    let n_words = n_super * 32u;
    let x_stride = n_super * 64u;
    let row_hdr_base = row * n_super * 4u;
    let row_quant_base = mv_params.out_dim * n_super * 4u + row * n_words;

    var acc = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let ones = vec4<f32>(1.0, 1.0, 1.0, 1.0);
    for (var w = lid; w < n_words; w += 128u) {
        let sb = w >> 5u;
        let w_in = w & 31u;
        let j = w_in >> 3u;
        let sub = w_in & 7u;

        let hdr_off = row_hdr_base + sb * 4u;
        let ddm = unpack2x16float(mv_w[hdr_off]);
        let sc0 = mv_w[hdr_off + 1u];
        let sc1 = mv_w[hdr_off + 2u];
        let sc2 = mv_w[hdr_off + 3u];
        let sm1 = q4_k_scale_min(sc0, sc1, sc2, j * 2u);
        let sm2 = q4_k_scale_min(sc0, sc1, sc2, j * 2u + 1u);

        let packed = mv_w[row_quant_base + w];
        let lo = vec4<f32>(
            f32((packed & 0xFu)),
            f32(((packed >> 8u) & 0xFu)),
            f32(((packed >> 16u) & 0xFu)),
            f32(((packed >> 24u) & 0xFu)),
        ) * (ddm.x * sm1.x) - ones * (ddm.y * sm1.y);
        let hi = vec4<f32>(
            f32(((packed >> 4u) & 0xFu)),
            f32(((packed >> 12u) & 0xFu)),
            f32(((packed >> 20u) & 0xFu)),
            f32(((packed >> 28u) & 0xFu)),
        ) * (ddm.x * sm2.x) - ones * (ddm.y * sm2.y);

        let x_off = sb * 64u + j * 16u + sub;
        for (var t = 0u; t < bs; t += 1u) {
            let tb = t * x_stride;
            acc[t] += dot(lo, mv_x[tb + x_off]) + dot(hi, mv_x[tb + x_off + 8u]);
        }
    }

    for (var t = 0u; t < bs; t += 1u) {
        mv_shared[lid] = acc[t];
        workgroupBarrier();
        if (lid < 64u) { mv_shared[lid] += mv_shared[lid + 64u]; }
        workgroupBarrier();
        if (lid < 32u) { mv_shared[lid] += mv_shared[lid + 32u]; }
        workgroupBarrier();
        if (lid < 16u) { mv_shared[lid] += mv_shared[lid + 16u]; }
        workgroupBarrier();
        if (lid < 8u)  { mv_shared[lid] += mv_shared[lid + 8u]; }
        workgroupBarrier();
        if (lid < 4u)  { mv_shared[lid] += mv_shared[lid + 4u]; }
        workgroupBarrier();
        if (lid < 2u)  { mv_shared[lid] += mv_shared[lid + 2u]; }
        workgroupBarrier();
        if (lid == 0u) {
            mv_out[t * mv_params.out_dim + row] = mv_shared[0] + mv_shared[1];
        }
        workgroupBarrier();
    }
}

@compute @workgroup_size(64)
fn dense_gate_up_swiglu_q4_k(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let row = wid.x;
    let lid = lid_v.x;
    if (row >= mv_params.out_dim) {
        return;
    }

    let n_super = mv_params.n_blocks;
    let n_words = n_super * 32u;
    let row_hdr_base = row * n_super * 4u;
    let row_quant_base = mv_params.out_dim * n_super * 4u + row * n_words;
    let ones = vec4<f32>(1.0, 1.0, 1.0, 1.0);

    var acc_g: f32 = 0.0;
    var acc_u: f32 = 0.0;
    for (var w = lid; w < n_words; w += 64u) {
        let sb = w >> 5u;
        let w_in = w & 31u;
        let j = w_in >> 3u;
        let sub = w_in & 7u;
        let x_base = sb * 64u + j * 16u + sub;
        let x_lo = mv_x[x_base];
        let x_hi = mv_x[x_base + 8u];
        let x_lo_sum = dot(ones, x_lo);
        let x_hi_sum = dot(ones, x_hi);

        let hdr_off = row_hdr_base + sb * 4u;

        let ddmg = unpack2x16float(f_w_gate[hdr_off]);
        let sm1g = q4_k_scale_min(f_w_gate[hdr_off + 1u], f_w_gate[hdr_off + 2u], f_w_gate[hdr_off + 3u], j * 2u);
        let sm2g = q4_k_scale_min(f_w_gate[hdr_off + 1u], f_w_gate[hdr_off + 2u], f_w_gate[hdr_off + 3u], j * 2u + 1u);
        let pg = f_w_gate[row_quant_base + w];
        let lg = vec4<f32>(f32((pg & 0xFu)), f32(((pg >> 8u) & 0xFu)), f32(((pg >> 16u) & 0xFu)), f32(((pg >> 24u) & 0xFu)));
        let hg = vec4<f32>(f32(((pg >> 4u) & 0xFu)), f32(((pg >> 12u) & 0xFu)), f32(((pg >> 20u) & 0xFu)), f32(((pg >> 28u) & 0xFu)));
        acc_g += dot(lg, x_lo) * (ddmg.x * sm1g.x) - x_lo_sum * (ddmg.y * sm1g.y)
               + dot(hg, x_hi) * (ddmg.x * sm2g.x) - x_hi_sum * (ddmg.y * sm2g.y);

        let ddmu = unpack2x16float(f_w_up[hdr_off]);
        let sm1u = q4_k_scale_min(f_w_up[hdr_off + 1u], f_w_up[hdr_off + 2u], f_w_up[hdr_off + 3u], j * 2u);
        let sm2u = q4_k_scale_min(f_w_up[hdr_off + 1u], f_w_up[hdr_off + 2u], f_w_up[hdr_off + 3u], j * 2u + 1u);
        let pu = f_w_up[row_quant_base + w];
        let lu = vec4<f32>(f32((pu & 0xFu)), f32(((pu >> 8u) & 0xFu)), f32(((pu >> 16u) & 0xFu)), f32(((pu >> 24u) & 0xFu)));
        let hu = vec4<f32>(f32(((pu >> 4u) & 0xFu)), f32(((pu >> 12u) & 0xFu)), f32(((pu >> 20u) & 0xFu)), f32(((pu >> 28u) & 0xFu)));
        acc_u += dot(lu, x_lo) * (ddmu.x * sm1u.x) - x_lo_sum * (ddmu.y * sm1u.y)
               + dot(hu, x_hi) * (ddmu.x * sm2u.x) - x_hi_sum * (ddmu.y * sm2u.y);
    }

    f_sg[lid] = acc_g;
    f_su[lid] = acc_u;
    workgroupBarrier();
    if (lid < 32u) { f_sg[lid] += f_sg[lid + 32u]; f_su[lid] += f_su[lid + 32u]; }
    workgroupBarrier();
    if (lid < 16u) { f_sg[lid] += f_sg[lid + 16u]; f_su[lid] += f_su[lid + 16u]; }
    workgroupBarrier();
    if (lid < 8u)  { f_sg[lid] += f_sg[lid + 8u];  f_su[lid] += f_su[lid + 8u];  }
    workgroupBarrier();
    if (lid < 4u)  { f_sg[lid] += f_sg[lid + 4u];  f_su[lid] += f_su[lid + 4u];  }
    workgroupBarrier();
    if (lid < 2u)  { f_sg[lid] += f_sg[lid + 2u];  f_su[lid] += f_su[lid + 2u];  }
    workgroupBarrier();
    if (lid == 0u) {
        let g = f_sg[0] + f_sg[1];
        let u = f_su[0] + f_su[1];
        dense_hb_out[row] = (g / (1.0 + exp(-g))) * u;
    }
}


// =============================================================================
// v1.2 — GPU-Side 2-Stage Argmax (20-Byte Readback Instead of 3.04 MB Logits!)
// =============================================================================
struct ArgmaxParams {
    vocab_size: u32,
    num_groups: u32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<uniform> am_params: ArgmaxParams;
@group(0) @binding(1) var<storage, read> am_logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> am_part_val: array<f32>;
@group(0) @binding(3) var<storage, read_write> am_part_idx: array<u32>;
@group(0) @binding(4) var<storage, read_write> am_out_idx: array<u32>;

var<workgroup> am_sval: array<f32, 256>;
var<workgroup> am_sidx: array<u32, 256>;

@compute @workgroup_size(256)
fn argmax_stage1(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let g = wid.x;
    let tok = wid.y;
    let lid = lid_v.x;
    let vocab = am_params.vocab_size;
    let stride = am_params.num_groups * 256u;
    let base = tok * vocab;

    var best_v: f32 = -3.402823e+38;
    var best_i: u32 = 0u;
    for (var i = g * 256u + lid; i < vocab; i += stride) {
        let v = am_logits[base + i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    am_sval[lid] = best_v;
    am_sidx[lid] = best_i;
    workgroupBarrier();

    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid < s) {
            let rv = am_sval[lid + s];
            let ri = am_sidx[lid + s];
            let lv = am_sval[lid];
            let li = am_sidx[lid];
            if (rv > lv || (rv == lv && ri < li)) {
                am_sval[lid] = rv;
                am_sidx[lid] = ri;
            }
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        let out_off = tok * am_params.num_groups + g;
        am_part_val[out_off] = am_sval[0];
        am_part_idx[out_off] = am_sidx[0];
    }
}

@compute @workgroup_size(64)
fn argmax_stage2(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let tok = wid.y;
    let lid = lid_v.x;
    let ng = am_params.num_groups;
    let base = tok * ng;

    var best_v: f32 = -3.402823e+38;
    var best_i: u32 = 0u;
    if (lid < ng) {
        best_v = am_part_val[base + lid];
        best_i = am_part_idx[base + lid];
    }
    am_sval[lid] = best_v;
    am_sidx[lid] = best_i;
    workgroupBarrier();

    for (var s = 32u; s > 0u; s = s >> 1u) {
        if (lid < s) {
            let rv = am_sval[lid + s];
            let ri = am_sidx[lid + s];
            let lv = am_sval[lid];
            let li = am_sidx[lid];
            if (rv > lv || (rv == lv && ri < li)) {
                am_sval[lid] = rv;
                am_sidx[lid] = ri;
            }
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        am_out_idx[tok] = am_sidx[0];
    }
}
