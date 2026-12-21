//! # Core LLM Math Primitives (Dequantization, MatMul, Norms, RoPE, Softmax)
//!
//! Almost 95% of an LLM's runtime is spent in ONE operation:
//! **Matrix-Vector Multiplication** (`y = W * x`), where `W` is a huge
//! quantized weight matrix stored on disk/RAM and `x` is a small `f32` vector.
//!
//! Because we compile with `-C target-cpu=native` (see `.cargo/config.toml`),
//! the Rust/LLVM compiler automatically vectorizes our inner 32-element loops
//! into **AVX2 + FMA** instructions on your i7-4790K (processing 8 floats per
//! CPU cycle per core), and `rayon` splits the output rows across all CPU cores.

use crate::gguf::GgmlType;
use rayon::prelude::*;

/// Converts an IEEE-754 16-bit float (`f16`, stored as raw `u16` bits) to `f32`.
///
/// Layout of f16: `[1 sign bit | 5 exponent bits (bias 15) | 10 mantissa bits]`
/// Layout of f32: `[1 sign bit | 8 exponent bits (bias 127) | 23 mantissa bits]`
#[inline(always)]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits >> 10) & 0x1F;
    let frac = (bits & 0x03FF) as u32;

    if exp == 0 {
        if frac == 0 {
            // +/- 0.0
            f32::from_bits(sign)
        } else {
            // Subnormal f16: value = (-1)^sign * 2^-14 * (frac / 1024)
            let val = (frac as f32) * (1.0 / 16_777_216.0); // 2^-24
            if sign != 0 { -val } else { val }
        }
    } else if exp == 31 {
        // Infinity or NaN
        f32::from_bits(sign | 0x7F80_0000 | (frac << 13))
    } else {
        // Normal number: re-bias exponent from 15 to 127 (+112)
        let f32_exp = ((exp as u32) + 112) << 23;
        f32::from_bits(sign | f32_exp | (frac << 13))
    }
}

/// Converts an IEEE-754 `f32` to `f16` (`u16` bits) with round-to-nearest-even.
/// Used to pack GPU SoA quantization scales 2-per-`u32` (decoded in WGSL via `unpack2x16float`),
/// cutting VRAM & GDDR5 bandwidth by 10% (`Q4_0`/`Q6_K`) to 16.7% (`Q4_1`/`Q4_K`).
#[inline(always)]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 255 {
        // Inf or NaN
        return sign | 0x7C00 | if frac != 0 { ((frac >> 13) as u16).max(1) } else { 0 };
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        // Overflow -> Inf
        return sign | 0x7C00;
    }
    if unbiased < -24 {
        // Underflow -> +/- 0
        return sign;
    }
    if unbiased < -14 {
        // Subnormal f16
        let mant = frac | 0x0080_0000;
        let shift = (-14 - unbiased + 13) as u32;
        let half = 1u32 << (shift - 1);
        let rounded = (mant + half - 1 + ((mant >> shift) & 1)) >> shift;
        return sign | (rounded as u16);
    }

    // Normal f16 with round-to-nearest-even
    let f16_exp = ((unbiased + 15) as u32) << 10;
    let round_bit = (frac >> 12) & 1;
    let sticky = (frac & 0xFFF) != 0;
    let mut f16_frac = frac >> 13;
    if round_bit != 0 && (sticky || (f16_frac & 1) != 0) {
        f16_frac += 1;
    }
    let combined = f16_exp + f16_frac;
    if combined >= 0x7C00 {
        sign | 0x7C00
    } else {
        sign | (combined as u16)
    }
}

/// Root Mean Square Layer Normalization (RMSNorm).
///
/// Used before every Attention and Feed-Forward block in Llama models.
/// Unlike classic LayerNorm, RMSNorm skips subtracting the mean:
///
/// ```text
/// rms = sqrt( mean(x^2) + eps )
/// out[i] = (x[i] / rms) * weight[i]
/// ```
pub fn rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    debug_assert_eq!(out.len(), x.len());
    debug_assert_eq!(x.len(), weight.len());

    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv_rms = 1.0 / (ss / (x.len() as f32) + eps).sqrt();

    for ((o, &xi), &wi) in out.iter_mut().zip(x.iter()).zip(weight.iter()) {
        *o = xi * inv_rms * wi;
    }
}

/// Numerically stable Softmax in-place.
///
/// Turns arbitrary scores (e.g. attention scores or output logits) into a
/// probability distribution that sums to 1.0. Subtracting `max` first prevents
/// `exp()` from overflowing to `inf`.
pub fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv_sum = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv_sum;
    }
}

/// SiLU (Swish) activation: `x / (1 + e^-x)`.
/// Used in Llama's SwiGLU Feed-Forward Network.
#[inline(always)]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Rotary Position Embeddings (RoPE).
///
/// Instead of adding a learned position vector to each token, Llama **rotates**
/// pairs of dimensions `(x[2i], x[2i+1])` inside each attention head by an angle
/// proportional to the token's position `pos`.
///
/// Low-index pairs rotate fast (capturing nearby word order); high-index pairs
/// rotate slowly (capturing long-range context).
pub fn apply_rope(vec: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, freq_base: f32) {
    let pos_f = pos as f32;
    for h in 0..n_heads {
        let head = &mut vec[h * head_dim..(h + 1) * head_dim];
        for i in (0..head_dim).step_by(2) {
            let freq = 1.0 / freq_base.powf((i as f32) / (head_dim as f32));
            let angle = pos_f * freq;
            let (sin, cos) = angle.sin_cos();

            let x0 = head[i];
            let x1 = head[i + 1];
            head[i] = x0 * cos - x1 * sin;
            head[i + 1] = x0 * sin + x1 * cos;
        }
    }
}

/// Rotary Position Embeddings (RoPE) — NeoX / half-split style.
///
/// Used by OLMoE, Qwen, GPT-NeoX, etc.: pairs are `(head[i], head[i + half])`
/// instead of adjacent `(head[2i], head[2i+1])`.
pub fn apply_rope_neox(vec: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, freq_base: f32) {
    let pos_f = pos as f32;
    let half = head_dim / 2;
    for h in 0..n_heads {
        let head = &mut vec[h * head_dim..(h + 1) * head_dim];
        for i in 0..half {
            let freq = 1.0 / freq_base.powf(((2 * i) as f32) / (head_dim as f32));
            let angle = pos_f * freq;
            let (sin, cos) = angle.sin_cos();

            let x0 = head[i];
            let x1 = head[i + half];
            head[i] = x0 * cos - x1 * sin;
            head[i + half] = x0 * sin + x1 * cos;
        }
    }
}

/// Dequantizes a single row of `n` elements (used for token embedding lookup
/// and loading small 1D norm weight vectors).
pub fn dequantize_row(bytes: &[u8], dtype: GgmlType, out: &mut [f32]) {
    let n = out.len();
    match dtype {
        GgmlType::F32 => {
            for (o, chunk) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                *o = f32::from_le_bytes(chunk.try_into().unwrap());
            }
        }
        GgmlType::F16 => {
            for (o, chunk) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                *o = f16_to_f32(u16::from_le_bytes(chunk.try_into().unwrap()));
            }
        }
        GgmlType::Q8_0 => {
            // Each block = 2-byte f16 scale + 32 signed i8 weights = 34 bytes.
            debug_assert_eq!(n % 32, 0);
            for (block_idx, block) in bytes.chunks_exact(34).enumerate() {
                let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                let quants = &block[2..34];
                let dst = &mut out[block_idx * 32..(block_idx + 1) * 32];
                for j in 0..32 {
                    dst[j] = (quants[j] as i8 as f32) * scale;
                }
            }
        }
        GgmlType::Q4_0 => {
            // Each block = 2-byte f16 scale + 16 bytes (32 x 4-bit unsigned, offset by -8).
            // GGML Q4_0 layout: low nibbles are indices 0..16, high nibbles are 16..32.
            debug_assert_eq!(n % 32, 0);
            for (block_idx, block) in bytes.chunks_exact(18).enumerate() {
                let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                let qs = &block[2..18];
                let dst = &mut out[block_idx * 32..(block_idx + 1) * 32];
                for j in 0..16 {
                    let b = qs[j];
                    let lo = ((b & 0x0F) as i8) - 8;
                    let hi = ((b >> 4) as i8) - 8;
                    dst[j] = (lo as f32) * scale;
                    dst[j + 16] = (hi as f32) * scale;
                }
            }
        }
        GgmlType::Q4_K => {
            // 256 weights per 144-byte super-block.
            debug_assert_eq!(n % 256, 0);
            for (block_idx, block) in bytes.chunks_exact(144).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
                let scales = &block[4..16];
                let qs = &block[16..144];
                let dst = &mut out[block_idx * 256..(block_idx + 1) * 256];
                for j in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(2 * j, scales);
                    let (sc2, m2) = get_scale_min_k4(2 * j + 1, scales);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    let q = &qs[j * 32..(j + 1) * 32];
                    let base = j * 64;
                    for l in 0..32 {
                        dst[base + l] = d1 * ((q[l] & 0x0F) as f32) - min1;
                        dst[base + 32 + l] = d2 * ((q[l] >> 4) as f32) - min2;
                    }
                }
            }
        }
        GgmlType::Q5_0 => {
            // 32 weights per 22-byte block: f16 d (2B) + u32 qh (4B) + 16B low nibbles
            debug_assert_eq!(n % 32, 0);
            for (block_idx, block) in bytes.chunks_exact(22).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                let qh = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
                let qs = &block[6..22];
                let dst = &mut out[block_idx * 32..(block_idx + 1) * 32];
                for j in 0..16 {
                    let b = qs[j];
                    let hi0 = ((qh >> j) & 1) << 4;
                    let hi1 = ((qh >> (j + 16)) & 1) << 4;
                    let q0 = (((b & 0x0F) as u32 | hi0) as i32) - 16;
                    let q1 = (((b >> 4) as u32 | hi1) as i32) - 16;
                    dst[j] = d * (q0 as f32);
                    dst[j + 16] = d * (q1 as f32);
                }
            }
        }
        GgmlType::Q5_K => {
            // 256 weights per 176-byte super-block (used by Q5_K_M / Q5_K_S models!).
            debug_assert_eq!(n % 256, 0);
            for (block_idx, block) in bytes.chunks_exact(176).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
                let scales = &block[4..16];
                let qh = &block[16..48];
                let qs = &block[48..176];
                let dst = &mut out[block_idx * 256..(block_idx + 1) * 256];
                for j in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(2 * j, scales);
                    let (sc2, m2) = get_scale_min_k4(2 * j + 1, scales);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    let u1 = 1u8 << (2 * j);
                    let u2 = 1u8 << (2 * j + 1);
                    let q = &qs[j * 32..(j + 1) * 32];
                    let base = j * 64;
                    for l in 0..32 {
                        let q1 = (q[l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                        let q2 = (q[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                        dst[base + l] = d1 * (q1 as f32) - min1;
                        dst[base + 32 + l] = d2 * (q2 as f32) - min2;
                    }
                }
            }
        }
        GgmlType::Q3_K => {
            // 256 weights per 110-byte super-block (used by Q3_K_M / Q3_K_L / Q3_K_S models!).
            debug_assert_eq!(n % 256, 0);
            for (block_idx, block) in bytes.chunks_exact(110).enumerate() {
                let hmask = &block[0..32];
                let qs = &block[32..96];
                let sc_u8 = unpack_q3_k_scales(&block[96..108]);
                let d = f16_to_f32(u16::from_le_bytes([block[108], block[109]]));
                let dst = &mut out[block_idx * 256..(block_idx + 1) * 256];
                let mut out_idx = 0usize;
                let mut is = 0usize;
                for half in 0..2 {
                    let q = &qs[half * 32..(half + 1) * 32];
                    for s in 0..4 {
                        let shift = s * 2;
                        let m = 1u8 << (half * 4 + s);
                        for j in 0..2 {
                            let dl = d * ((sc_u8[is] as i32 - 32) as f32);
                            is += 1;
                            for l in 0..16 {
                                let idx = j * 16 + l;
                                let q2 = ((q[idx] >> shift) & 3) as i32;
                                let qv = q2 - if (hmask[idx] & m) != 0 { 0 } else { 4 };
                                dst[out_idx] = dl * (qv as f32);
                                out_idx += 1;
                            }
                        }
                    }
                }
            }
        }
        GgmlType::Q6_K => {
            // 256 weights per 210-byte super-block (used by Q4_K_M token_embd.weight!).
            debug_assert_eq!(n % 256, 0);
            for (block_idx, block) in bytes.chunks_exact(210).enumerate() {
                let ql_all = &block[0..128];
                let qh_all = &block[128..192];
                let sc_all = &block[192..208];
                let d = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));
                let dst_block = &mut out[block_idx * 256..(block_idx + 1) * 256];
                for half in 0..2 {
                    let ql = &ql_all[half * 64..(half + 1) * 64];
                    let qh = &qh_all[half * 32..(half + 1) * 32];
                    let sc = &sc_all[half * 8..(half + 1) * 8];
                    let dst = &mut dst_block[half * 128..(half + 1) * 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = (((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) as i32 - 32) as f32;
                        let q2 = (((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32) as f32;
                        let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32) as f32;
                        let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32) as f32;
                        dst[l] = d * (sc[is] as i8 as f32) * q1;
                        dst[l + 32] = d * (sc[is + 2] as i8 as f32) * q2;
                        dst[l + 64] = d * (sc[is + 4] as i8 as f32) * q3;
                        dst[l + 96] = d * (sc[is + 6] as i8 as f32) * q4;
                    }
                }
            }
        }
        other => panic!("Unsupported dtype for dequantize_row: {:?}", other),
    }
}

/// Matrix-vector multiplication: `out[out_dim] = W[out_dim, in_dim] * x[in_dim]`.
///
/// Each row of `W` is stored contiguously in `weight_bytes` in quantized form.
/// We compute the dot product of each row with `x` **on the fly** without ever
/// allocating a full `f32` copy of `W` in RAM!
pub fn matmul_vec(
    out: &mut [f32],
    x: &[f32],
    weight_bytes: &[u8],
    dtype: GgmlType,
    in_dim: usize,
) {
    let (block_elems, block_bytes) = dtype.block_layout();
    debug_assert_eq!(in_dim % block_elems, 0);
    let row_bytes = (in_dim / block_elems) * block_bytes;

    // Parallelize across output rows using Rayon.
    out.par_iter_mut().enumerate().for_each(|(row, out_val)| {
        let row_data = &weight_bytes[row * row_bytes..(row + 1) * row_bytes];
        *out_val = match dtype {
            GgmlType::Q8_0 => dot_q8_0(row_data, x),
            GgmlType::Q4_0 => dot_q4_0(row_data, x),
            GgmlType::Q4_1 => dot_q4_1(row_data, x),
            GgmlType::Q5_0 => dot_q5_0(row_data, x),
            GgmlType::Q4_K => dot_q4_k(row_data, x),
            GgmlType::Q5_K => dot_q5_k(row_data, x),
            GgmlType::Q3_K => dot_q3_k(row_data, x),
            GgmlType::Q6_K => dot_q6_k(row_data, x),
            GgmlType::F16 => dot_f16(row_data, x),
            GgmlType::F32 => dot_f32(row_data, x),
            other => panic!("Unsupported dtype for matmul_vec: {:?}", other),
        };
    });
}

/// Dot product of a Q8_0 quantized row with an `f32` vector.
///
/// Each 34-byte block holds:
/// - bytes `0..2`: `f16` scale factor `s`
/// - bytes `2..34`: 32 signed `i8` values `q[0..32]`
///
/// The contribution of one block is: `s * sum_{j=0..32}(q[j] * x[j])`.
#[inline]
fn dot_q8_0(row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (block, x_chunk) in row.chunks_exact(34).zip(x.chunks_exact(32)) {
        let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let q = &block[2..34];

        // Fixed-size 32-element inner loop: LLVM unrolls and vectorizes this
        // into AVX2 FMA instructions automatically.
        let mut sum = 0.0f32;
        for j in 0..32 {
            sum += (q[j] as i8 as f32) * x_chunk[j];
        }
        total += sum * scale;
    }
    total
}

/// Dot product of a Q4_0 quantized row with an `f32` vector.
#[inline]
fn dot_q4_0(row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (block, x_chunk) in row.chunks_exact(18).zip(x.chunks_exact(32)) {
        let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let qs = &block[2..18];

        let mut sum = 0.0f32;
        for j in 0..16 {
            let b = qs[j];
            let lo = ((b & 0x0F) as i8 - 8) as f32;
            let hi = ((b >> 4) as i8 - 8) as f32;
            sum += lo * x_chunk[j] + hi * x_chunk[j + 16];
        }
        total += sum * scale;
    }
    total
}

/// Dot product of a Q4_1 quantized row with an `f32` vector.
///
/// Each 20-byte block holds:
/// - bytes `0..2`: `f16` scale `d`
/// - bytes `2..4`: `f16` min offset `m`
/// - bytes `4..20`: 16 bytes (32 x 4-bit unsigned ints `0..15`, low nibbles 0..16, high 16..32)
///
/// Weight value: `w[j] = d * q[j] + m`.
#[inline]
fn dot_q4_1(row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (block, x_chunk) in row.chunks_exact(20).zip(x.chunks_exact(32)) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let m = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        let qs = &block[4..20];

        let mut sum_qx = 0.0f32;
        let mut sum_x = 0.0f32;
        for j in 0..16 {
            let b = qs[j];
            let lo = (b & 0x0F) as f32;
            let hi = (b >> 4) as f32;
            let x0 = x_chunk[j];
            let x1 = x_chunk[j + 16];
            sum_qx += lo * x0 + hi * x1;
            sum_x += x0 + x1;
        }
        total += d * sum_qx + m * sum_x;
    }
    total
}

#[inline]
fn dot_q5_0(row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (block, x_chunk) in row.chunks_exact(22).zip(x.chunks_exact(32)) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let qh = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
        let qs = &block[6..22];
        let mut sum = 0.0f32;
        for j in 0..16 {
            let b = qs[j];
            let hi0 = ((qh >> j) & 1) << 4;
            let hi1 = ((qh >> (j + 16)) & 1) << 4;
            let q0 = (((b & 0x0F) as u32 | hi0) as i32 - 16) as f32;
            let q1 = (((b >> 4) as u32 | hi1) as i32 - 16) as f32;
            sum += q0 * x_chunk[j] + q1 * x_chunk[j + 16];
        }
        total += d * sum;
    }
    total
}

/// Decodes the 6-bit packed `(scale, min)` pair for sub-block `j` (0..8) in `Q4_K`.
#[inline(always)]
fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let sc = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (sc, m)
    }
}

/// Dot product of a Q4_K super-block row (256 weights per 144-byte block) with `x`.
/// Unlocks `Q4_K_M` models (the most common quantization format on HuggingFace!).
#[inline]
fn dot_q4_k(row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (block, x_chunk) in row.chunks_exact(144).zip(x.chunks_exact(256)) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        let scales = &block[4..16];
        let qs = &block[16..144];

        let mut block_sum = 0.0f32;
        for j in 0..4 {
            let (sc1, m1) = get_scale_min_k4(2 * j, scales);
            let (sc2, m2) = get_scale_min_k4(2 * j + 1, scales);
            let d1 = d * (sc1 as f32);
            let min1 = dmin * (m1 as f32);
            let d2 = d * (sc2 as f32);
            let min2 = dmin * (m2 as f32);

            let q = &qs[j * 32..(j + 1) * 32];
            let x1 = &x_chunk[j * 64..j * 64 + 32];
            let x2 = &x_chunk[j * 64 + 32..j * 64 + 64];

            let mut s1 = 0.0f32;
            let mut sum_x1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut sum_x2 = 0.0f32;
            for l in 0..32 {
                let b = q[l];
                s1 += ((b & 0x0F) as f32) * x1[l];
                sum_x1 += x1[l];
                s2 += ((b >> 4) as f32) * x2[l];
                sum_x2 += x2[l];
            }
            block_sum += d1 * s1 - min1 * sum_x1 + d2 * s2 - min2 * sum_x2;
        }
        total += block_sum;
    }
    total
}

/// Unpacks the 16 6-bit scales from 12 bytes in `Q3_K` (`sc_u8[i] - 32` is signed scale).
#[inline(always)]
pub fn unpack_q3_k_scales(scales: &[u8]) -> [u8; 16] {
    let a0 = u32::from_le_bytes([scales[0], scales[1], scales[2], scales[3]]);
    let a1 = u32::from_le_bytes([scales[4], scales[5], scales[6], scales[7]]);
    let a2 = u32::from_le_bytes([scales[8], scales[9], scales[10], scales[11]]);
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0F0F_0F0F;
    let s0 = (a0 & KMASK2) | (((a2 >> 0) & KMASK1) << 4);
    let s1 = (a1 & KMASK2) | (((a2 >> 2) & KMASK1) << 4);
    let s2 = ((a0 >> 4) & KMASK2) | (((a2 >> 4) & KMASK1) << 4);
    let s3 = ((a1 >> 4) & KMASK2) | (((a2 >> 6) & KMASK1) << 4);
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&s0.to_le_bytes());
    out[4..8].copy_from_slice(&s1.to_le_bytes());
    out[8..12].copy_from_slice(&s2.to_le_bytes());
    out[12..16].copy_from_slice(&s3.to_le_bytes());
    out
}

/// Dot product of a Q5_K super-block row (256 weights per 176-byte block) with `x`.
#[inline]
fn dot_q5_k(row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (block, x_chunk) in row.chunks_exact(176).zip(x.chunks_exact(256)) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        let scales = &block[4..16];
        let qh = &block[16..48];
        let qs = &block[48..176];

        let mut block_sum = 0.0f32;
        for j in 0..4 {
            let (sc1, m1) = get_scale_min_k4(2 * j, scales);
            let (sc2, m2) = get_scale_min_k4(2 * j + 1, scales);
            let d1 = d * (sc1 as f32);
            let min1 = dmin * (m1 as f32);
            let d2 = d * (sc2 as f32);
            let min2 = dmin * (m2 as f32);
            let u1 = 1u8 << (2 * j);
            let u2 = 1u8 << (2 * j + 1);

            let q = &qs[j * 32..(j + 1) * 32];
            let x1 = &x_chunk[j * 64..j * 64 + 32];
            let x2 = &x_chunk[j * 64 + 32..j * 64 + 64];

            let mut s1 = 0.0f32;
            let mut sum_x1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut sum_x2 = 0.0f32;
            for l in 0..32 {
                let q1 = (q[l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                let q2 = (q[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                s1 += (q1 as f32) * x1[l];
                sum_x1 += x1[l];
                s2 += (q2 as f32) * x2[l];
                sum_x2 += x2[l];
            }
            block_sum += d1 * s1 - min1 * sum_x1 + d2 * s2 - min2 * sum_x2;
        }
        total += block_sum;
    }
    total
}

/// Dot product of a Q3_K super-block row (256 weights per 110-byte block) with `x`.
#[inline]
fn dot_q3_k(row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (block, x_chunk) in row.chunks_exact(110).zip(x.chunks_exact(256)) {
        let hmask = &block[0..32];
        let qs = &block[32..96];
        let sc_u8 = unpack_q3_k_scales(&block[96..108]);
        let d = f16_to_f32(u16::from_le_bytes([block[108], block[109]]));

        let mut x_off = 0usize;
        let mut is = 0usize;
        let mut block_sum = 0.0f32;
        for half in 0..2 {
            let q = &qs[half * 32..(half + 1) * 32];
            for s in 0..4 {
                let shift = s * 2;
                let m = 1u8 << (half * 4 + s);
                for j in 0..2 {
                    let dl = d * ((sc_u8[is] as i32 - 32) as f32);
                    is += 1;
                    let mut sub_sum = 0.0f32;
                    for l in 0..16 {
                        let idx = j * 16 + l;
                        let q2 = ((q[idx] >> shift) & 3) as i32;
                        let qv = q2 - if (hmask[idx] & m) != 0 { 0 } else { 4 };
                        sub_sum += (qv as f32) * x_chunk[x_off + l];
                    }
                    block_sum += dl * sub_sum;
                    x_off += 16;
                }
            }
        }
        total += block_sum;
    }
    total
}

/// Dot product of a Q6_K super-block row (256 weights per 210-byte block) with `x`.
///
/// Layout of each 210-byte `block_q6_K`:
/// - `ql[0..128]`    : lower 4 bits of each 6-bit quant
/// - `qh[128..192]`  : upper 2 bits of each 6-bit quant
/// - `scales[192..208]`: 16 signed `i8` sub-block scales (1 per 16 weights)
/// - `d[208..210]`   : `f16` super-block scale
#[inline]
fn dot_q6_k(row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (block, x_chunk) in row.chunks_exact(210).zip(x.chunks_exact(256)) {
        let ql_all = &block[0..128];
        let qh_all = &block[128..192];
        let sc_all = &block[192..208];
        let d = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));

        let mut block_sum = 0.0f32;
        for half in 0..2 {
            let ql = &ql_all[half * 64..(half + 1) * 64];
            let qh = &qh_all[half * 32..(half + 1) * 32];
            let sc = &sc_all[half * 8..(half + 1) * 8];
            let xh = &x_chunk[half * 128..(half + 1) * 128];

            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) as i32 - 32) as f32;
                let q2 = (((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32) as f32;
                let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32) as f32;
                let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32) as f32;

                block_sum += (sc[is] as i8 as f32) * q1 * xh[l]
                    + (sc[is + 2] as i8 as f32) * q2 * xh[l + 32]
                    + (sc[is + 4] as i8 as f32) * q3 * xh[l + 64]
                    + (sc[is + 6] as i8 as f32) * q4 * xh[l + 96];
            }
        }
        total += d * block_sum;
    }
    total
}

#[inline]
fn dot_f16(row: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (chunk, &xv) in row.chunks_exact(2).zip(x.iter()) {
        let w = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
        sum += w * xv;
    }
    sum
}

#[inline]
fn dot_f32(row: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (chunk, &xv) in row.chunks_exact(4).zip(x.iter()) {
        let w = f32::from_le_bytes(chunk.try_into().unwrap());
        sum += w * xv;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_f16_to_f32_special_and_normal() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xBC00), -1.0);
        assert_eq!(f16_to_f32(0x4000), 2.0);
        assert!((f16_to_f32(0x3800) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_rmsnorm_unit_weights() {
        let x = [3.0f32, 4.0]; // mean(x^2) = (9+16)/2 = 12.5, rms = sqrt(12.5)
        let w = [1.0f32, 1.0];
        let mut out = [0.0f32; 2];
        rmsnorm(&mut out, &x, &w, 0.0);
        let rms = 12.5f32.sqrt();
        assert!((out[0] - 3.0 / rms).abs() < 1e-5);
        assert!((out[1] - 4.0 / rms).abs() < 1e-5);
    }

    #[test]
    fn test_softmax_sums_to_one() {
        let mut v = [1.0f32, 2.0, 3.0, 4.0];
        softmax(&mut v);
        let sum: f32 = v.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(v[3] > v[2] && v[2] > v[1] && v[1] > v[0]);
    }

    #[test]
    fn test_q8_0_dot_matches_dequantized() {
        let mut block = [0u8; 34];
        block[0..2].copy_from_slice(&0x3800u16.to_le_bytes()); // scale = 0.5
        for j in 0..32 {
            block[2 + j] = ((j as i8) - 16) as u8;
        }
        let x: Vec<f32> = (0..32).map(|j| (j as f32) * 0.25).collect();
        let mut deq = [0.0f32; 32];
        dequantize_row(&block, GgmlType::Q8_0, &mut deq);
        let expected: f32 = deq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let actual = dot_q8_0(&block, &x);
        assert!((actual - expected).abs() < 1e-4);
    }

    #[test]
    fn test_q4_0_dot_matches_dequantized() {
        let mut block = [0u8; 18];
        block[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // scale = 1.0
        for j in 0..16 {
            block[2 + j] = ((j as u8) & 0x0F) | (((15 - j as u8) & 0x0F) << 4);
        }
        let x: Vec<f32> = (0..32).map(|j| (j as f32) * 0.1).collect();
        let mut deq = [0.0f32; 32];
        dequantize_row(&block, GgmlType::Q4_0, &mut deq);
        let expected: f32 = deq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let actual = dot_q4_0(&block, &x);
        assert!((actual - expected).abs() < 1e-4);
    }

    #[test]
    fn test_q4_k_dot_matches_dequantized() {
        let mut block = [0u8; 144];
        block[0..2].copy_from_slice(&0x3800u16.to_le_bytes()); // d = 0.5
        block[2..4].copy_from_slice(&0x3400u16.to_le_bytes()); // dmin = 0.25
        for i in 0..12 {
            block[4 + i] = ((i * 7 + 3) & 0xFF) as u8;
        }
        for i in 0..128 {
            block[16 + i] = ((i * 13 + 5) & 0xFF) as u8;
        }
        let x: Vec<f32> = (0..256).map(|j| ((j as f32) - 128.0) * 0.01).collect();
        let mut deq = [0.0f32; 256];
        dequantize_row(&block, GgmlType::Q4_K, &mut deq);
        let expected: f32 = deq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let actual = dot_q4_k(&block, &x);
        assert!((actual - expected).abs() < 1e-3);
    }

    #[test]
    fn test_f32_to_f16_roundtrip() {
        for &v in &[0.0f32, -0.0, 1.0, -1.0, 0.5, -2.25, 0.00012207031, 65504.0, -0.00390625] {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            assert!((back - v).abs() <= v.abs() * 1e-3 + 1e-7, "v={v} h={h:#06x} back={back}");
        }
    }

    #[test]
    fn test_q5_k_dot_matches_dequantized() {
        let mut block = [0u8; 176];
        block[0..2].copy_from_slice(&0x3800u16.to_le_bytes()); // d = 0.5
        block[2..4].copy_from_slice(&0x3400u16.to_le_bytes()); // dmin = 0.25
        for i in 0..12 {
            block[4 + i] = ((i * 7 + 3) & 0xFF) as u8;
        }
        for i in 0..32 {
            block[16 + i] = ((i * 19 + 1) & 0xFF) as u8;
        }
        for i in 0..128 {
            block[48 + i] = ((i * 13 + 5) & 0xFF) as u8;
        }
        let x: Vec<f32> = (0..256).map(|j| ((j as f32) - 128.0) * 0.01).collect();
        let mut deq = [0.0f32; 256];
        dequantize_row(&block, GgmlType::Q5_K, &mut deq);
        let expected: f32 = deq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let actual = dot_q5_k(&block, &x);
        assert!((actual - expected).abs() < 1e-3, "actual={actual} expected={expected}");
    }

    #[test]
    fn test_q3_k_dot_matches_dequantized() {
        let mut block = [0u8; 110];
        for i in 0..32 {
            block[i] = ((i * 17 + 5) & 0xFF) as u8;
        }
        for i in 0..64 {
            block[32 + i] = ((i * 23 + 11) & 0xFF) as u8;
        }
        for i in 0..12 {
            block[96 + i] = ((i * 13 + 7) & 0xFF) as u8;
        }
        block[108..110].copy_from_slice(&0x3800u16.to_le_bytes()); // d = 0.5
        let x: Vec<f32> = (0..256).map(|j| ((j as f32) - 128.0) * 0.01).collect();
        let mut deq = [0.0f32; 256];
        dequantize_row(&block, GgmlType::Q3_K, &mut deq);
        let expected: f32 = deq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let actual = dot_q3_k(&block, &x);
        assert!((actual - expected).abs() < 1e-3, "actual={actual} expected={expected}");
    }
}
