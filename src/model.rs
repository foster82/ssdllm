//! # Transformer Model & 3-Tier / MoE Forward Pass
//!
//! Supports BOTH:
//! - **Dense Llama-family models** (TinyLlama, Llama 1/2/3, Mistral) across all
//!   3 memory tiers: **Tier 1 GPU VRAM** → **Tier 2 CPU RAM** → **Tier 3 NVMe SSD**.
//! - **Mixture-of-Experts (MoE) models** (OLMoE-1B-7B, Mixtral, Qwen-MoE) with
//!   **Router + Top-K Expert Dispatch + LRU Hot-Expert Cache + Direct NVMe
//!   Expert Streaming** (Milestone 4).

use crate::gguf::{GgmlType, GgufFile};
use crate::gpu::GpuEngine;
use crate::math::{apply_rope, apply_rope_neox, dequantize_row, matmul_vec, rmsnorm, silu, softmax};
use crate::moe::{select_top_k_experts, ExpertCache, ExpertKey, MoeStats};
use crate::streamer::{LayerStreamer, StreamStats};
use std::time::Instant;

/// Model hyperparameters read straight from the GGUF metadata.
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub arch: String,
    pub dim: usize,
    pub hidden_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub rms_norm_eps: f32,
    pub rope_freq_base: f32,
    pub use_neox_rope: bool,
    /// Embedding multiplier (`sqrt(dim)` for Gemma / Gemma 2, `1.0` for Llama/Qwen/Phi).
    pub embed_scale: f32,
    /// True for Gemma / Gemma 2 (`gelu_tanh(gate) * up` instead of `silu(gate) * up`).
    pub use_geglu: bool,
    /// MoE fields (`0` for dense models).
    pub n_experts: usize,
    pub n_experts_used: usize,
    /// Whether to re-normalize Top-K router weights to sum to 1.0 (true for Qwen3-MoE).
    pub normalize_expert_weights: bool,
}

impl ModelConfig {
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    pub fn is_moe(&self) -> bool {
        self.n_experts > 0
    }
}

/// A zero-copy reference to a tensor (pointing into either `mmap` or a
/// streamed `AlignedBuffer`).
pub struct TensorView<'a> {
    pub bytes: &'a [u8],
    pub dtype: GgmlType,
}

/// Tiny 1D RMSNorm & optional attention bias vectors for a layer (kept in RAM).
pub struct LayerNorms {
    pub attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    /// Optional QK-Norm vectors (used by OLMoE / Qwen3).
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    /// Optional Q/K/V attention biases (used by Qwen2 / Qwen2.5!).
    pub bq: Option<Vec<f32>>,
    pub bk: Option<Vec<f32>>,
    pub bv: Option<Vec<f32>>,
}

/// All weights for one dense Transformer block (`blk.{i}.*`).
pub struct LayerWeights<'a> {
    pub attn_norm: &'a [f32],
    pub wq: TensorView<'a>,
    pub wk: TensorView<'a>,
    pub wv: TensorView<'a>,
    pub wo: TensorView<'a>,
    pub ffn_norm: &'a [f32],
    pub w_gate: TensorView<'a>,
    pub w_up: TensorView<'a>,
    pub w_down: TensorView<'a>,
}

/// Owned tensor views for a layer in `mmap` mode (supports both dense & MoE).
struct MmapLayer<'a> {
    wq: TensorView<'a>,
    wk: TensorView<'a>,
    wv: TensorView<'a>,
    wo: TensorView<'a>,
    // Dense FFN weights (Some for dense models)
    w_gate: Option<TensorView<'a>>,
    w_up: Option<TensorView<'a>>,
    w_down: Option<TensorView<'a>>,
    // MoE Router + 3D stacked expert weights (Some for MoE models)
    router: Option<TensorView<'a>>,
    exps_gate: Option<TensorView<'a>>,
    exps_up: Option<TensorView<'a>>,
    exps_down: Option<TensorView<'a>>,
}

impl<'a> MmapLayer<'a> {
    fn active_weight_bytes(&self, cfg: &ModelConfig) -> usize {
        let attn = self.wq.bytes.len()
            + self.wk.bytes.len()
            + self.wv.bytes.len()
            + self.wo.bytes.len();
        if cfg.is_moe() {
            let router = self.router.as_ref().map(|t| t.bytes.len()).unwrap_or(0);
            let exp_total = self.exps_gate.as_ref().map(|t| t.bytes.len()).unwrap_or(0)
                + self.exps_up.as_ref().map(|t| t.bytes.len()).unwrap_or(0)
                + self.exps_down.as_ref().map(|t| t.bytes.len()).unwrap_or(0);
            // Only `n_experts_used / n_experts` of the FFN weights are touched per token!
            let active_exps = (exp_total / cfg.n_experts) * cfg.n_experts_used;
            attn + router + active_exps
        } else {
            let ffn = self.w_gate.as_ref().map(|t| t.bytes.len()).unwrap_or(0)
                + self.w_up.as_ref().map(|t| t.bytes.len()).unwrap_or(0)
                + self.w_down.as_ref().map(|t| t.bytes.len()).unwrap_or(0);
            attn + ffn
        }
    }
}

/// The loaded Transformer model (dense or MoE).
pub struct LlamaModel<'a> {
    pub config: ModelConfig,
    pub token_embd: TensorView<'a>,
    pub layer_norms: Vec<LayerNorms>,
    mmap_layers: Vec<MmapLayer<'a>>,
    pub output_norm: Vec<f32>,
    pub output: TensorView<'a>,
}

/// Mutable scratchpad buffers & KV cache reused across tokens.
pub struct RunState {
    pub x: Vec<f32>,
    pub xb: Vec<f32>,
    pub xb2: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub expert_out: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub att: Vec<f32>,
    pub hb: Vec<f32>,
    pub hb2: Vec<f32>,
    pub router_logits: Vec<f32>,
    pub logits: Vec<f32>,
    pub key_cache: Vec<Vec<f32>>,
    pub value_cache: Vec<Vec<f32>>,
}

impl RunState {
    pub fn new(cfg: &ModelConfig) -> Self {
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        Self {
            x: vec![0.0; cfg.dim],
            xb: vec![0.0; cfg.dim],
            xb2: vec![0.0; cfg.dim],
            attn_out: vec![0.0; q_dim],
            expert_out: vec![0.0; cfg.dim],
            q: vec![0.0; q_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            att: vec![0.0; cfg.max_seq_len],
            hb: vec![0.0; cfg.hidden_dim],
            hb2: vec![0.0; cfg.hidden_dim],
            router_logits: vec![0.0; cfg.n_experts.max(1)],
            logits: vec![0.0; cfg.vocab_size],
            key_cache: (0..cfg.n_layers)
                .map(|_| vec![0.0; cfg.max_seq_len * kv_dim])
                .collect(),
            value_cache: (0..cfg.n_layers)
                .map(|_| vec![0.0; cfg.max_seq_len * kv_dim])
                .collect(),
        }
    }
}

impl<'a> LlamaModel<'a> {
    pub fn from_gguf(gguf: &'a GgufFile, max_seq_len_cap: usize) -> Result<Self, String> {
        let arch = gguf
            .get_str("general.architecture")
            .unwrap_or("llama")
            .to_string();
        let dim = gguf.get_u32(&format!("{arch}.embedding_length"))? as usize;
        let n_experts = gguf
            .get_u32(&format!("{arch}.expert_count"))
            .unwrap_or(0) as usize;
        let n_experts_used = gguf
            .get_u32(&format!("{arch}.expert_used_count"))
            .unwrap_or(0) as usize;
        // For Qwen3-MoE, each expert's hidden dim is in `expert_feed_forward_length`.
        let hidden_dim = if n_experts > 0 {
            gguf.get_u32(&format!("{arch}.expert_feed_forward_length"))
                .or_else(|_| gguf.get_u32(&format!("{arch}.feed_forward_length")))?
                as usize
        } else {
            gguf.get_u32(&format!("{arch}.feed_forward_length"))? as usize
        };
        let n_layers = gguf.get_u32(&format!("{arch}.block_count"))? as usize;
        let n_heads = gguf.get_u32(&format!("{arch}.attention.head_count"))? as usize;
        let n_kv_heads = gguf
            .get_u32(&format!("{arch}.attention.head_count_kv"))
            .unwrap_or(n_heads as u32) as usize;
        let head_dim = gguf
            .get_u32(&format!("{arch}.attention.key_length"))
            .map(|v| v as usize)
            .unwrap_or(dim / n_heads);
        let ctx_len = gguf
            .get_u32(&format!("{arch}.context_length"))
            .unwrap_or(2048) as usize;
        let rms_norm_eps = gguf
            .get_f32(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-5);
        let rope_freq_base = gguf
            .get_f32(&format!("{arch}.rope.freq_base"))
            .unwrap_or(10_000.0);
        let use_neox_rope = matches!(
            arch.as_str(),
            "olmoe" | "qwen2" | "qwen2moe" | "qwen3moe" | "phi3" | "gemma" | "gemma2"
        );
        let use_geglu = matches!(arch.as_str(), "gemma" | "gemma2");
        let embed_scale = if use_geglu { (dim as f32).sqrt() } else { 1.0 };
        let normalize_expert_weights = matches!(arch.as_str(), "qwen3moe" | "mixtral");

        let (embd_info, embd_bytes) = gguf.tensor_bytes("token_embd.weight")?;
        let vocab_size = embd_info.dims[1] as usize;

        let config = ModelConfig {
            arch,
            dim,
            hidden_dim,
            n_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab_size,
            max_seq_len: ctx_len.min(max_seq_len_cap),
            rms_norm_eps,
            rope_freq_base,
            use_neox_rope,
            embed_scale,
            use_geglu,
            n_experts,
            n_experts_used,
            normalize_expert_weights,
        };

        let token_embd = TensorView {
            bytes: embd_bytes,
            dtype: embd_info.dtype,
        };

        let load_norm = |name: &str| -> Result<Vec<f32>, String> {
            let (info, bytes) = gguf.tensor_bytes(name)?;
            let mut out = vec![0.0f32; info.n_elements()];
            dequantize_row(bytes, info.dtype, &mut out);
            Ok(out)
        };

        let load_view = |name: &str| -> Result<TensorView<'a>, String> {
            let (info, bytes) = gguf.tensor_bytes(name)?;
            Ok(TensorView {
                bytes,
                dtype: info.dtype,
            })
        };

        let mut layer_norms = Vec::with_capacity(n_layers);
        let mut mmap_layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            layer_norms.push(LayerNorms {
                attn_norm: load_norm(&format!("blk.{i}.attn_norm.weight"))?,
                ffn_norm: load_norm(&format!("blk.{i}.ffn_norm.weight"))?,
                q_norm: load_norm(&format!("blk.{i}.attn_q_norm.weight")).ok(),
                k_norm: load_norm(&format!("blk.{i}.attn_k_norm.weight")).ok(),
                bq: load_norm(&format!("blk.{i}.attn_q.bias")).ok(),
                bk: load_norm(&format!("blk.{i}.attn_k.bias")).ok(),
                bv: load_norm(&format!("blk.{i}.attn_v.bias")).ok(),
            });

            if config.is_moe() {
                mmap_layers.push(MmapLayer {
                    wq: load_view(&format!("blk.{i}.attn_q.weight"))?,
                    wk: load_view(&format!("blk.{i}.attn_k.weight"))?,
                    wv: load_view(&format!("blk.{i}.attn_v.weight"))?,
                    wo: load_view(&format!("blk.{i}.attn_output.weight"))?,
                    w_gate: None,
                    w_up: None,
                    w_down: None,
                    router: Some(load_view(&format!("blk.{i}.ffn_gate_inp.weight"))?),
                    exps_gate: Some(load_view(&format!("blk.{i}.ffn_gate_exps.weight"))?),
                    exps_up: Some(load_view(&format!("blk.{i}.ffn_up_exps.weight"))?),
                    exps_down: Some(load_view(&format!("blk.{i}.ffn_down_exps.weight"))?),
                });
            } else {
                // Support both standard split Q/K/V + Gate/Up AND Phi-3/4 fused `attn_qkv` / `ffn_up`!
                let (wq, wk, wv) = if let Ok(qkv) = load_view(&format!("blk.{i}.attn_qkv.weight")) {
                    let (be, bb) = qkv.dtype.block_layout();
                    let row_bytes = (dim / be) * bb;
                    let q_bytes = config.q_dim() * row_bytes;
                    let kv_bytes = config.kv_dim() * row_bytes;
                    (
                        TensorView { bytes: &qkv.bytes[0..q_bytes], dtype: qkv.dtype },
                        TensorView { bytes: &qkv.bytes[q_bytes..q_bytes + kv_bytes], dtype: qkv.dtype },
                        TensorView { bytes: &qkv.bytes[q_bytes + kv_bytes..q_bytes + 2 * kv_bytes], dtype: qkv.dtype },
                    )
                } else {
                    (
                        load_view(&format!("blk.{i}.attn_q.weight"))?,
                        load_view(&format!("blk.{i}.attn_k.weight"))?,
                        load_view(&format!("blk.{i}.attn_v.weight"))?,
                    )
                };
                let (w_gate, w_up) = if let Ok(wg) = load_view(&format!("blk.{i}.ffn_gate.weight")) {
                    (wg, load_view(&format!("blk.{i}.ffn_up.weight"))?)
                } else {
                    let fused = load_view(&format!("blk.{i}.ffn_up.weight"))?;
                    let half = fused.bytes.len() / 2;
                    (
                        TensorView { bytes: &fused.bytes[0..half], dtype: fused.dtype },
                        TensorView { bytes: &fused.bytes[half..], dtype: fused.dtype },
                    )
                };
                mmap_layers.push(MmapLayer {
                    wq,
                    wk,
                    wv,
                    wo: load_view(&format!("blk.{i}.attn_output.weight"))?,
                    w_gate: Some(w_gate),
                    w_up: Some(w_up),
                    w_down: Some(load_view(&format!("blk.{i}.ffn_down.weight"))?),
                    router: None,
                    exps_gate: None,
                    exps_up: None,
                    exps_down: None,
                });
            }
        }

        let output_norm = load_norm("output_norm.weight")?;
        let output = match load_view("output.weight") {
            Ok(v) => v,
            Err(_) => TensorView {
                bytes: token_embd.bytes,
                dtype: token_embd.dtype,
            },
        };

        Ok(Self {
            config,
            token_embd,
            layer_norms,
            mmap_layers,
            output_norm,
            output,
        })
    }

    #[allow(clippy::type_complexity)]
    pub fn mmap_layer_raw(
        &self,
        l: usize,
    ) -> (
        &[u8], GgmlType,
        &[u8], GgmlType,
        &[u8], GgmlType,
        &[u8], GgmlType,
        &[u8], GgmlType,
        &[u8], GgmlType,
        &[u8], GgmlType,
    ) {
        let ml = &self.mmap_layers[l];
        let wg = ml.w_gate.as_ref().expect("Dense layer required for GPU upload");
        let wu = ml.w_up.as_ref().expect("Dense layer required for GPU upload");
        let wd = ml.w_down.as_ref().expect("Dense layer required for GPU upload");
        (
            ml.wq.bytes, ml.wq.dtype,
            ml.wk.bytes, ml.wk.dtype,
            ml.wv.bytes, ml.wv.dtype,
            ml.wo.bytes, ml.wo.dtype,
            wg.bytes, wg.dtype,
            wu.bytes, wu.dtype,
            wd.bytes, wd.dtype,
        )
    }

    /// Exposes raw attention & router tensors for MoE layer `l` (used by `GpuMoeEngine`).
    #[allow(clippy::type_complexity)]
    pub fn moe_layer_raw(
        &self,
        l: usize,
    ) -> (
        &[u8], GgmlType,
        &[u8], GgmlType,
        &[u8], GgmlType,
        &[u8], GgmlType,
        &[u8], GgmlType,
    ) {
        let ml = &self.mmap_layers[l];
        let r = ml.router.as_ref().expect("MoE layer required");
        (
            ml.wq.bytes, ml.wq.dtype,
            ml.wk.bytes, ml.wk.dtype,
            ml.wv.bytes, ml.wv.dtype,
            ml.wo.bytes, ml.wo.dtype,
            r.bytes, r.dtype,
        )
    }

    /// Runs the final RMSNorm + Output Classifier Head on CPU (shared with `GpuMoeEngine`).
    pub fn compute_logits_only_cpu(&self, state: &mut RunState) {
        self.compute_logits_cpu(state);
    }

    /// Runs ONLY dense layers `layer_start..layer_end` on CPU (powers CPU-only cluster workers!).
    pub fn forward_layer_range_cpu(
        &self,
        layer_start: usize,
        layer_end: usize,
        pos: usize,
        state: &mut RunState,
    ) {
        let end = layer_end.min(self.config.n_layers);
        for l in layer_start..end {
            let ml = &self.mmap_layers[l];
            let wg = ml.w_gate.as_ref().unwrap();
            let wu = ml.w_up.as_ref().unwrap();
            let wd = ml.w_down.as_ref().unwrap();
            let weights = LayerWeights {
                attn_norm: &self.layer_norms[l].attn_norm,
                wq: TensorView { bytes: ml.wq.bytes, dtype: ml.wq.dtype },
                wk: TensorView { bytes: ml.wk.bytes, dtype: ml.wk.dtype },
                wv: TensorView { bytes: ml.wv.bytes, dtype: ml.wv.dtype },
                wo: TensorView { bytes: ml.wo.bytes, dtype: ml.wo.dtype },
                ffn_norm: &self.layer_norms[l].ffn_norm,
                w_gate: TensorView { bytes: wg.bytes, dtype: wg.dtype },
                w_up: TensorView { bytes: wu.bytes, dtype: wu.dtype },
                w_down: TensorView { bytes: wd.bytes, dtype: wd.dtype },
            };
            self.compute_layer_cpu(l, &weights, pos, state);
        }
    }

    /// Looks up the token embedding into `state.x` (shared with `GpuMoeEngine`).
    pub fn embed_token_only(&self, token: u32, state: &mut RunState) {
        self.embed_token(token, state);
    }

    /// Active weight bytes touched per generated token (for MoE, counts only
    /// the `n_experts_used` active experts per layer!).
    pub fn bytes_per_token(&self) -> usize {
        let layers_bytes: usize = self
            .mmap_layers
            .iter()
            .map(|l| l.active_weight_bytes(&self.config))
            .sum();
        layers_bytes + self.output.bytes.len()
    }

    fn embed_token(&self, token: u32, state: &mut RunState) {
        let dim = self.config.dim;
        let (block_elems, block_bytes) = self.token_embd.dtype.block_layout();
        let row_bytes = (dim / block_elems) * block_bytes;
        let row_start = (token as usize) * row_bytes;
        dequantize_row(
            &self.token_embd.bytes[row_start..row_start + row_bytes],
            self.token_embd.dtype,
            &mut state.x,
        );
        if self.config.embed_scale != 1.0 {
            let s = self.config.embed_scale;
            for v in &mut state.x {
                *v *= s;
            }
        }
    }

    fn compute_logits_cpu(&self, state: &mut RunState) {
        rmsnorm(
            &mut state.xb,
            &state.x,
            &self.output_norm,
            self.config.rms_norm_eps,
        );
        matmul_vec(
            &mut state.logits,
            &state.xb,
            self.output.bytes,
            self.output.dtype,
            self.config.dim,
        );
    }

    /// Shared QK-Norm + RoPE + KV Cache + Grouped-Query Attention on CPU.
    fn compute_attention_cpu(&self, l: usize, pos: usize, state: &mut RunState) {
        let cfg = &self.config;
        let kv_dim = cfg.kv_dim();
        let head_dim = cfg.head_dim();
        let kv_mul = cfg.n_heads / cfg.n_kv_heads;

        // Optional QK-Norm: supports both full-vector (OLMoE) and per-head (Qwen3-MoE)!
        if let Some(ref qn) = self.layer_norms[l].q_norm {
            if qn.len() == head_dim {
                let mut tmp = vec![0.0f32; head_dim];
                for h in 0..cfg.n_heads {
                    let slice = &mut state.q[h * head_dim..(h + 1) * head_dim];
                    tmp.copy_from_slice(slice);
                    rmsnorm(slice, &tmp, qn, cfg.rms_norm_eps);
                }
            } else {
                let tmp = state.q.clone();
                rmsnorm(&mut state.q, &tmp, qn, cfg.rms_norm_eps);
            }
        }
        if let Some(ref kn) = self.layer_norms[l].k_norm {
            if kn.len() == head_dim {
                let mut tmp = vec![0.0f32; head_dim];
                for h in 0..cfg.n_kv_heads {
                    let slice = &mut state.k[h * head_dim..(h + 1) * head_dim];
                    tmp.copy_from_slice(slice);
                    rmsnorm(slice, &tmp, kn, cfg.rms_norm_eps);
                }
            } else {
                let tmp = state.k.clone();
                rmsnorm(&mut state.k, &tmp, kn, cfg.rms_norm_eps);
            }
        }

        if cfg.use_neox_rope {
            apply_rope_neox(&mut state.q, cfg.n_heads, head_dim, pos, cfg.rope_freq_base);
            apply_rope_neox(&mut state.k, cfg.n_kv_heads, head_dim, pos, cfg.rope_freq_base);
        } else {
            apply_rope(&mut state.q, cfg.n_heads, head_dim, pos, cfg.rope_freq_base);
            apply_rope(&mut state.k, cfg.n_kv_heads, head_dim, pos, cfg.rope_freq_base);
        }

        let cache_offset = pos * kv_dim;
        state.key_cache[l][cache_offset..cache_offset + kv_dim].copy_from_slice(&state.k);
        state.value_cache[l][cache_offset..cache_offset + kv_dim].copy_from_slice(&state.v);

        let inv_sqrt_d = 1.0 / (head_dim as f32).sqrt();
        for h in 0..cfg.n_heads {
            let q_head = &state.q[h * head_dim..(h + 1) * head_dim];
            let kv_head = h / kv_mul;
            let att = &mut state.att[..=pos];

            for t in 0..=pos {
                let k_off = t * kv_dim + kv_head * head_dim;
                let k_head = &state.key_cache[l][k_off..k_off + head_dim];
                let mut score = 0.0f32;
                for i in 0..head_dim {
                    score += q_head[i] * k_head[i];
                }
                att[t] = score * inv_sqrt_d;
            }

            softmax(att);

            let out_head = &mut state.attn_out[h * head_dim..(h + 1) * head_dim];
            out_head.fill(0.0);
            for t in 0..=pos {
                let a = att[t];
                let v_off = t * kv_dim + kv_head * head_dim;
                let v_head = &state.value_cache[l][v_off..v_off + head_dim];
                for i in 0..head_dim {
                    out_head[i] += a * v_head[i];
                }
            }
        }
    }

    fn compute_layer_cpu(&self, l: usize, layer: &LayerWeights, pos: usize, state: &mut RunState) {
        let cfg = &self.config;
        let dim = cfg.dim;
        let q_dim = cfg.q_dim();

        rmsnorm(&mut state.xb, &state.x, layer.attn_norm, cfg.rms_norm_eps);
        matmul_vec(&mut state.q, &state.xb, layer.wq.bytes, layer.wq.dtype, dim);
        matmul_vec(&mut state.k, &state.xb, layer.wk.bytes, layer.wk.dtype, dim);
        matmul_vec(&mut state.v, &state.xb, layer.wv.bytes, layer.wv.dtype, dim);

        // Optional Q/K/V biases (used by Qwen2 / Qwen2.5)
        if let Some(ref bq) = self.layer_norms[l].bq {
            for (q, &b) in state.q.iter_mut().zip(bq.iter()) { *q += b; }
        }
        if let Some(ref bk) = self.layer_norms[l].bk {
            for (k, &b) in state.k.iter_mut().zip(bk.iter()) { *k += b; }
        }
        if let Some(ref bv) = self.layer_norms[l].bv {
            for (v, &b) in state.v.iter_mut().zip(bv.iter()) { *v += b; }
        }

        self.compute_attention_cpu(l, pos, state);

        matmul_vec(&mut state.xb2, &state.attn_out, layer.wo.bytes, layer.wo.dtype, q_dim);
        for i in 0..dim {
            state.x[i] += state.xb2[i];
        }

        rmsnorm(&mut state.xb, &state.x, layer.ffn_norm, cfg.rms_norm_eps);
        matmul_vec(&mut state.hb, &state.xb, layer.w_gate.bytes, layer.w_gate.dtype, dim);
        matmul_vec(&mut state.hb2, &state.xb, layer.w_up.bytes, layer.w_up.dtype, dim);
        for i in 0..cfg.hidden_dim {
            state.hb[i] = silu(state.hb[i]) * state.hb2[i];
        }
        matmul_vec(
            &mut state.xb,
            &state.hb,
            layer.w_down.bytes,
            layer.w_down.dtype,
            cfg.hidden_dim,
        );
        for i in 0..dim {
            state.x[i] += state.xb[i];
        }
    }

    /// Milestone 4 Forward Pass for Mixture-of-Experts (MoE) models!
    ///
    /// - Attention + Router stay pinned in RAM (~160 MB for OLMoE-1B-7B).
    /// - Only the `n_experts_used` (8 out of 64) experts chosen by the Router
    ///   are executed per layer — fetched from `ExpertCache` (LRU RAM cache +
    ///   on-demand Direct NVMe SSD streaming) or `mmap` if `expert_cache` is `None`.
    pub fn forward_moe(
        &self,
        token: u32,
        pos: usize,
        state: &mut RunState,
        mut expert_cache: Option<&mut ExpertCache>,
        moe_stats: &mut MoeStats,
    ) {
        self.embed_token(token, state);

        let cfg = &self.config;
        let dim = cfg.dim;
        let hidden_dim = cfg.hidden_dim;

        for l in 0..cfg.n_layers {
            let ml = &self.mmap_layers[l];
            let norms = &self.layer_norms[l];

            // 1. Attention block (pinned in RAM)
            rmsnorm(&mut state.xb, &state.x, &norms.attn_norm, cfg.rms_norm_eps);
            matmul_vec(&mut state.q, &state.xb, ml.wq.bytes, ml.wq.dtype, dim);
            matmul_vec(&mut state.k, &state.xb, ml.wk.bytes, ml.wk.dtype, dim);
            matmul_vec(&mut state.v, &state.xb, ml.wv.bytes, ml.wv.dtype, dim);

            self.compute_attention_cpu(l, pos, state);

            matmul_vec(&mut state.xb2, &state.attn_out, ml.wo.bytes, ml.wo.dtype, cfg.q_dim());
            for i in 0..dim {
                state.x[i] += state.xb2[i];
            }

            // 2. FFN RMSNorm + MoE Router
            rmsnorm(&mut state.xb, &state.x, &norms.ffn_norm, cfg.rms_norm_eps);
            let router = ml.router.as_ref().expect("Missing MoE router");
            matmul_vec(
                &mut state.router_logits,
                &state.xb,
                router.bytes,
                router.dtype,
                dim,
            );
            let mut selected = select_top_k_experts(&mut state.router_logits, cfg.n_experts_used);
            if cfg.normalize_expert_weights {
                let sum: f32 = selected.iter().map(|&(_, w)| w).sum();
                if sum > 0.0 {
                    for (_, w) in selected.iter_mut() {
                        *w /= sum;
                    }
                }
            }

            // 3. Execute ONLY the Top-K selected experts (e.g. 8 out of 64!)
            state.xb2.fill(0.0);
            if let Some(ref mut cache) = expert_cache {
                // HIT-FIRST SCHEDULING + ASYNC NVME PREFETCH:
                // 1) Partition the 8 selected experts into RAM `hits` vs SSD `misses`.
                // 2) IMMEDIATELY enqueue all `misses` on the background NVMe thread!
                // 3) Compute all RAM `hits` right now while the SSD reads Miss #1!
                // 4) As each cold miss arrives, compute it while the SSD reads the next miss!
                let mut hits: Vec<(ExpertKey, f32)> = Vec::with_capacity(selected.len());
                let mut n_misses = 0usize;
                for (expert_id, weight) in selected {
                    let key = ExpertKey {
                        layer: l,
                        expert: expert_id,
                    };
                    if cache.contains(key) {
                        hits.push((key, weight));
                    } else {
                        cache.enqueue_miss(key, weight);
                        n_misses += 1;
                    }
                }

                // Compute all RAM hits immediately while NVMe reads cold misses in parallel!
                for (key, weight) in hits {
                    let exp = cache.get_hit(key, moe_stats);
                    let t_comp = Instant::now();
                    matmul_vec(&mut state.hb, &state.xb, &exp.gate, exp.gate_dtype, dim);
                    matmul_vec(&mut state.hb2, &state.xb, &exp.up, exp.up_dtype, dim);
                    for i in 0..hidden_dim {
                        state.hb[i] = silu(state.hb[i]) * state.hb2[i];
                    }
                    matmul_vec(
                        &mut state.expert_out,
                        &state.hb,
                        &exp.down,
                        exp.down_dtype,
                        hidden_dim,
                    );
                    moe_stats.total_expert_compute_secs += t_comp.elapsed().as_secs_f64();
                    for i in 0..dim {
                        state.xb2[i] += weight * state.expert_out[i];
                    }
                }

                // Consume each cold miss as it finishes reading from the NVMe SSD!
                for _ in 0..n_misses {
                    let (key, weight, exp) = cache.recv_miss(moe_stats);
                    let t_comp = Instant::now();
                    matmul_vec(&mut state.hb, &state.xb, &exp.gate, exp.gate_dtype, dim);
                    matmul_vec(&mut state.hb2, &state.xb, &exp.up, exp.up_dtype, dim);
                    for i in 0..hidden_dim {
                        state.hb[i] = silu(state.hb[i]) * state.hb2[i];
                    }
                    matmul_vec(
                        &mut state.expert_out,
                        &state.hb,
                        &exp.down,
                        exp.down_dtype,
                        hidden_dim,
                    );
                    moe_stats.total_expert_compute_secs += t_comp.elapsed().as_secs_f64();
                    for i in 0..dim {
                        state.xb2[i] += weight * state.expert_out[i];
                    }
                    cache.insert(key, exp, moe_stats);
                }
            } else {
                // Passive mmap mode: slice directly into the 3D tensor
                let eg = ml.exps_gate.as_ref().unwrap();
                let eu = ml.exps_up.as_ref().unwrap();
                let ed = ml.exps_down.as_ref().unwrap();
                let g_sz = eg.bytes.len() / cfg.n_experts;
                let u_sz = eu.bytes.len() / cfg.n_experts;
                let d_sz = ed.bytes.len() / cfg.n_experts;

                for (expert_id, weight) in selected {
                    matmul_vec(
                        &mut state.hb,
                        &state.xb,
                        &eg.bytes[expert_id * g_sz..(expert_id + 1) * g_sz],
                        eg.dtype,
                        dim,
                    );
                    matmul_vec(
                        &mut state.hb2,
                        &state.xb,
                        &eu.bytes[expert_id * u_sz..(expert_id + 1) * u_sz],
                        eu.dtype,
                        dim,
                    );
                    for i in 0..hidden_dim {
                        state.hb[i] = silu(state.hb[i]) * state.hb2[i];
                    }
                    matmul_vec(
                        &mut state.expert_out,
                        &state.hb,
                        &ed.bytes[expert_id * d_sz..(expert_id + 1) * d_sz],
                        ed.dtype,
                        hidden_dim,
                    );
                    for i in 0..dim {
                        state.xb2[i] += weight * state.expert_out[i];
                    }
                }
            }

            // 4. Residual add
            for i in 0..dim {
                state.x[i] += state.xb2[i];
            }
        }

        self.compute_logits_cpu(state);
    }

    /// Unified 3-Tier Forward Pass for Dense Models (VRAM -> RAM -> NVMe).
    pub fn forward_tiered(
        &self,
        token: u32,
        pos: usize,
        state: &mut RunState,
        gpu: Option<&GpuEngine>,
        mut streamer: Option<&mut LayerStreamer>,
        stats: &mut StreamStats,
    ) {
        self.embed_token(token, state);

        let n_layers = self.config.n_layers;
        let n_gpu = gpu.map(|g| g.n_gpu_layers).unwrap_or(0);

        if let Some(g) = gpu {
            if n_gpu > 0 {
                if n_gpu < n_layers {
                    if let Some(ref mut s) = streamer {
                        s.prefetch(n_gpu);
                    }
                }
                let computed_logits =
                    g.run_forward(&state.x, pos, &mut state.xb, &mut state.logits);
                if computed_logits {
                    return;
                }
                state.x.copy_from_slice(&state.xb);
            }
        }

        if n_gpu < n_layers {
            if let Some(s) = streamer {
                if n_gpu == 0 {
                    s.prefetch(0);
                }
                for l in n_gpu..n_layers {
                    let (loaded, wait_secs) = s.recv_next().expect("SSD layer read failed");
                    debug_assert_eq!(loaded.layer_idx, l);

                    if l + 1 < n_layers {
                        s.prefetch(l + 1);
                    }

                    let t_comp = Instant::now();
                    let weights = s.layouts[l].bind_weights(
                        loaded.buf.as_slice(),
                        &self.layer_norms[l].attn_norm,
                        &self.layer_norms[l].ffn_norm,
                    );
                    self.compute_layer_cpu(l, &weights, pos, state);
                    let comp_secs = t_comp.elapsed().as_secs_f64();

                    stats.layers_streamed += 1;
                    stats.total_bytes_read += loaded.bytes_read as u64;
                    stats.total_io_secs += loaded.io_secs;
                    stats.total_wait_secs += wait_secs;
                    stats.total_compute_secs += comp_secs;

                    s.recycle(loaded.buf);
                }
            } else {
                for l in n_gpu..n_layers {
                    let ml = &self.mmap_layers[l];
                    let wg = ml.w_gate.as_ref().unwrap();
                    let wu = ml.w_up.as_ref().unwrap();
                    let wd = ml.w_down.as_ref().unwrap();
                    let weights = LayerWeights {
                        attn_norm: &self.layer_norms[l].attn_norm,
                        wq: TensorView { bytes: ml.wq.bytes, dtype: ml.wq.dtype },
                        wk: TensorView { bytes: ml.wk.bytes, dtype: ml.wk.dtype },
                        wv: TensorView { bytes: ml.wv.bytes, dtype: ml.wv.dtype },
                        wo: TensorView { bytes: ml.wo.bytes, dtype: ml.wo.dtype },
                        ffn_norm: &self.layer_norms[l].ffn_norm,
                        w_gate: TensorView { bytes: wg.bytes, dtype: wg.dtype },
                        w_up: TensorView { bytes: wu.bytes, dtype: wu.dtype },
                        w_down: TensorView { bytes: wd.bytes, dtype: wd.dtype },
                    };
                    self.compute_layer_cpu(l, &weights, pos, state);
                }
            }
        }

        self.compute_logits_cpu(state);
    }
}

/// Applies standard repetition penalty over the recent 64-token window.
/// Each unique token ID is penalized AT MOST ONCE (never compounded by occurrence count!).
pub fn apply_repeat_penalty(logits: &mut [f32], recent_tokens: &[u32], penalty: f32) {
    if (penalty - 1.0).abs() < 1e-4 || recent_tokens.is_empty() {
        return;
    }
    let window = &recent_tokens[recent_tokens.len().saturating_sub(64)..];
    let mut seen: Vec<u32> = Vec::with_capacity(window.len());
    for &tok in window {
        if !seen.contains(&tok) {
            seen.push(tok);
            let idx = tok as usize;
            if idx < logits.len() {
                if logits[idx] > 0.0 {
                    logits[idx] /= penalty;
                } else {
                    logits[idx] *= penalty;
                }
            }
        }
    }
}

pub fn sample_argmax(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx as u32
}

pub fn sample_top_p(
    logits: &mut [f32],
    temp: f32,
    top_p: f32,
    min_p: f32,
    rng_state: &mut u64,
) -> u32 {
    if temp <= 0.0 {
        return sample_argmax(logits);
    }

    for v in logits.iter_mut() {
        *v /= temp;
    }
    softmax(logits);

    let max_p = logits.iter().copied().fold(0.0f32, f32::max);
    let min_p_thresh = if min_p > 0.0 { max_p * min_p } else { 0.0 };
    let cutoff = ((1.0 - top_p) / (logits.len() as f32)).max(min_p_thresh);
    let mut candidates: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .filter(|&(_, &p)| p >= cutoff)
        .map(|(i, &p)| (i, p))
        .collect();
    if candidates.is_empty() {
        return sample_argmax(logits);
    }
    candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    let mut cum = 0.0f32;
    let mut last = candidates.len().saturating_sub(1);
    for (i, &(_, p)) in candidates.iter().enumerate() {
        cum += p;
        if cum >= top_p {
            last = i;
            break;
        }
    }

    let r = next_f32(rng_state) * cum;
    let mut acc = 0.0f32;
    for &(id, p) in &candidates[..=last] {
        acc += p;
        if r < acc {
            return id as u32;
        }
    }
    candidates[last].0 as u32
}

fn next_f32(state: &mut u64) -> f32 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    let val = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
    ((val >> 40) as f32) / 16_777_216.0
}
