//! # Dense GPU Compute Engine (`wgpu` / Vulkan / DX12) — v0.2 Multi-Quant + Fast Prefill!
//!
//! Supports ALL common GGUF quantization formats on your GTX 1060 6GB:
//! - `Q8_0` (8-bit SoA)
//! - `Q4_0` (4-bit SoA)
//! - `Q4_1` & `Q4_K` (4-bit scale+min SoA — unlocks `Q4_K_M` 7B/8B models!)
//! - `Q6_K` (6-bit 16-elem SoA with 2D dispatch for >65K vocabularies)
//!
//! Also includes **Zero-Readback Fast Prefill** (`run_prefill_token`), which
//! populates the VRAM KV cache for prompt tokens `0..N-2` without running the
//! expensive `output.weight` classifier head or stalling on a CPU readback!

use crate::gguf::GgmlType;
use crate::gpu_moe::pack_quant_into;
use crate::model::LlamaModel;
use std::borrow::Cow;
use wgpu::util::DeviceExt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types, dead_code)]
enum QuantPipe {
    Q8_0,
    Q4_0,
    Q4_1,
    Q4_K, // Native 144-byte Q4_K SoA (exact 18 B/32 weights!)
    Q5_K,
    Q6_K, // Also used for losslessly unpacked Q3_K!
}

impl QuantPipe {
    fn from_ggml(dt: GgmlType) -> Result<Self, String> {
        match dt {
            GgmlType::Q8_0 => Ok(Self::Q8_0),
            GgmlType::Q4_0 => Ok(Self::Q4_0),
            GgmlType::Q4_1 | GgmlType::Q4_K => Ok(Self::Q4_1),
            GgmlType::Q5_K | GgmlType::Q5_0 => Ok(Self::Q5_K),
            GgmlType::Q6_K | GgmlType::Q3_K => Ok(Self::Q6_K),
            other => Err(format!("Unsupported GPU dense dtype: {:?}", other)),
        }
    }

    fn block_elems(self) -> usize {
        match self {
            Self::Q6_K => 16,
            Self::Q4_K => 256,
            _ => 32,
        }
    }
}

/// Maximum prompt tokens processed simultaneously per weight read during GPU prefill.
pub const MAX_PREFILL_BATCH: usize = 8;

struct QuantBinding {
    bg: wgpu::BindGroup,
    bg_batch: wgpu::BindGroup,
    w_buf: wgpu::Buffer,
    u_mv: wgpu::Buffer,
    pipe: QuantPipe,
}

struct GpuLayer {
    bg_attn_norm: wgpu::BindGroup,
    bg_attn_norm_batch: wgpu::BindGroup,
    wq: QuantBinding,
    wk: QuantBinding,
    wv: QuantBinding,
    bg_add_bq: Option<wgpu::BindGroup>,
    bg_add_bk: Option<wgpu::BindGroup>,
    bg_add_bv: Option<wgpu::BindGroup>,
    bg_add_bq_batch: Option<wgpu::BindGroup>,
    bg_add_bk_batch: Option<wgpu::BindGroup>,
    bg_add_bv_batch: Option<wgpu::BindGroup>,
    bg_rope_kv: wgpu::BindGroup,
    bg_rope_kv_batch: wgpu::BindGroup,
    bg_gqa_attn: wgpu::BindGroup,
    bg_gqa_attn_batch: wgpu::BindGroup,
    wo: QuantBinding,
    bg_ffn_norm: wgpu::BindGroup,
    bg_ffn_norm_batch: wgpu::BindGroup,
    w_gate: QuantBinding,
    w_up: QuantBinding,
    bg_fused_gu: Option<(wgpu::BindGroup, QuantPipe)>,
    w_down: QuantBinding,
}

pub struct GpuEngine {
    pub adapter_name: String,
    pub backend_name: String,
    pub n_gpu_layers: usize,
    pub has_output_head: bool,
    pub vram_bytes: usize,
    pub max_kv_seq: usize,

    device: wgpu::Device,
    queue: wgpu::Queue,

    pipe_q8_0: wgpu::ComputePipeline,
    pipe_q4_0: wgpu::ComputePipeline,
    pipe_q4_1: wgpu::ComputePipeline,
    pipe_q4_k: wgpu::ComputePipeline,
    pipe_q5_k: wgpu::ComputePipeline,
    pipe_q6_k: wgpu::ComputePipeline,
    pipe_q8_0_batch: wgpu::ComputePipeline,
    pipe_q4_0_batch: wgpu::ComputePipeline,
    pipe_q4_1_batch: wgpu::ComputePipeline,
    pipe_q4_k_batch: wgpu::ComputePipeline,
    pipe_q5_k_batch: wgpu::ComputePipeline,
    pipe_q6_k_batch: wgpu::ComputePipeline,
    pipe_rmsnorm: wgpu::ComputePipeline,
    pipe_rmsnorm_batch: wgpu::ComputePipeline,
    pipe_rope_kv: wgpu::ComputePipeline,
    pipe_rope_kv_batch: wgpu::ComputePipeline,
    pipe_gqa_attn: wgpu::ComputePipeline,
    pipe_gqa_attn_batch: wgpu::ComputePipeline,
    pipe_swiglu: wgpu::ComputePipeline,
    pipe_swiglu_batch: wgpu::ComputePipeline,
    pipe_vec_add: wgpu::ComputePipeline,
    pipe_vec_add_batch: wgpu::ComputePipeline,
    pipe_vec_bias_batch: wgpu::ComputePipeline,
    pipe_dense_gu_q4_1: wgpu::ComputePipeline,
    pipe_dense_gu_q4_k: wgpu::ComputePipeline,
    pipe_dense_gu_q8_0: wgpu::ComputePipeline,
    pipe_argmax_s1: wgpu::ComputePipeline,
    pipe_argmax_s2: wgpu::ComputePipeline,

    buf_x: wgpu::Buffer,
    buf_xb: wgpu::Buffer,
    u_pos: wgpu::Buffer,
    buf_logits: Option<wgpu::Buffer>,
    buf_argmax_out: Option<wgpu::Buffer>,

    stage_x: wgpu::Buffer,
    stage_logits: Option<wgpu::Buffer>,
    stage_argmax: Option<wgpu::Buffer>,

    bg_add_xb2: wgpu::BindGroup,
    bg_add_xb: wgpu::BindGroup,
    bg_swiglu: wgpu::BindGroup,
    bg_add_xb2_batch: wgpu::BindGroup,
    bg_add_xb_batch: wgpu::BindGroup,
    bg_swiglu_batch: wgpu::BindGroup,

    layers: Vec<GpuLayer>,

    bg_out_norm: Option<wgpu::BindGroup>,
    bg_out_norm_batch: Option<wgpu::BindGroup>,
    out_proj: Option<QuantBinding>,
    bg_argmax_s1: Option<wgpu::BindGroup>,
    bg_argmax_s2: Option<wgpu::BindGroup>,

    dim: usize,
    kv_dim: usize,
    hidden_dim: usize,
    n_heads: usize,
    vocab_size: usize,
    n_total_layers: usize,
}

impl GpuEngine {
    pub fn new(
        model: &LlamaModel,
        n_gpu_layers: usize,
        offload_output_head: bool,
    ) -> Result<Self, String> {
        Self::new_range(model, 0, n_gpu_layers, offload_output_head)
    }

    /// Loads ONLY layers `layer_start..layer_end` into VRAM (powers Distributed Cluster Mode!).
    pub fn new_range(
        model: &LlamaModel,
        layer_start: usize,
        layer_end: usize,
        offload_output_head: bool,
    ) -> Result<Self, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY, // Vulkan (Win/Linux), DX12 (Win), Metal (macOS)
            ..Default::default()
        });

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok_or("No compatible Vulkan/DX12 GPU adapter found")?;

        let info = adapter.get_info();
        let adapter_name = info.name.clone();
        let backend_name = format!("{:?}", info.backend);

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("ssdllm-gpu"),
                required_features: wgpu::Features::empty(),
                required_limits: adapter.limits(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| format!("Failed to create GPU device: {e}"))?;

        Self::init_with_device(
            model,
            layer_start,
            layer_end,
            offload_output_head,
            device,
            queue,
            adapter_name,
            backend_name,
        )
    }

    /// Creates a second `GpuEngine` (e.g. a tiny Speculative Decoding Draft model)
    /// sharing this engine's `wgpu::Device` & `wgpu::Queue` — ZERO WDDM GPU context switches!
    pub fn new_on_shared_device(
        &self,
        model: &LlamaModel,
        n_gpu_layers: usize,
        offload_output_head: bool,
    ) -> Result<Self, String> {
        Self::init_with_device(
            model,
            0,
            n_gpu_layers,
            offload_output_head,
            self.device.clone(),
            self.queue.clone(),
            self.adapter_name.clone(),
            self.backend_name.clone(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn init_with_device(
        model: &LlamaModel,
        layer_start: usize,
        layer_end: usize,
        offload_output_head: bool,
        device: wgpu::Device,
        queue: wgpu::Queue,
        adapter_name: String,
        backend_name: String,
    ) -> Result<Self, String> {
        let cfg = &model.config;
        let layer_start = layer_start.min(cfg.n_layers);
        let layer_end = layer_end.min(cfg.n_layers).max(layer_start);
        let n_gpu_layers = layer_end - layer_start;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ssdllm-shaders"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("shaders.wgsl"))),
        });

        let make_pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let pipe_q8_0 = make_pipeline("q8_0_matvec");
        let pipe_q4_0 = make_pipeline("q4_0_matvec");
        let pipe_q4_1 = make_pipeline("q4_1_matvec");
        let pipe_q4_k = make_pipeline("q4_k_matvec");
        let pipe_q5_k = make_pipeline("q5_k_matvec");
        let pipe_q6_k = make_pipeline("q6_k_matvec");
        let pipe_q8_0_batch = make_pipeline("q8_0_matmul_batch");
        let pipe_q4_0_batch = make_pipeline("q4_0_matmul_batch");
        let pipe_q4_1_batch = make_pipeline("q4_1_matmul_batch");
        let pipe_q4_k_batch = make_pipeline("q4_k_matmul_batch");
        let pipe_q5_k_batch = make_pipeline("q5_k_matmul_batch");
        let pipe_q6_k_batch = make_pipeline("q6_k_matmul_batch");
        let pipe_rmsnorm = make_pipeline("rmsnorm");
        let pipe_rmsnorm_batch = make_pipeline("rmsnorm_batch");
        let pipe_rope_kv = make_pipeline(if cfg.use_neox_rope {
            "rope_neox_and_kv_write"
        } else {
            "rope_and_kv_write"
        });
        let pipe_rope_kv_batch = make_pipeline(if cfg.use_neox_rope {
            "rope_neox_batch_and_kv_write"
        } else {
            "rope_batch_and_kv_write"
        });
        let pipe_gqa_attn = make_pipeline("gqa_attention");
        let pipe_gqa_attn_batch = make_pipeline("gqa_attention_batch");
        let pipe_swiglu = make_pipeline(if cfg.use_geglu { "geglu" } else { "swiglu" });
        let pipe_swiglu_batch = make_pipeline(if cfg.use_geglu { "geglu_batch" } else { "swiglu_batch" });
        let pipe_vec_add = make_pipeline("vec_add");
        let pipe_vec_add_batch = make_pipeline("vec_add_batch");
        let pipe_vec_bias_batch = make_pipeline("vec_add_bias_batch");
        let pipe_dense_gu_q4_1 = make_pipeline("dense_gate_up_swiglu_q4_1");
        let pipe_dense_gu_q4_k = make_pipeline("dense_gate_up_swiglu_q4_k");
        let pipe_dense_gu_q8_0 = make_pipeline("dense_gate_up_swiglu_q8_0");
        let pipe_argmax_s1 = make_pipeline("argmax_stage1");
        let pipe_argmax_s2 = make_pipeline("argmax_stage2");
        let l_dense_gu_q4_1 = pipe_dense_gu_q4_1.get_bind_group_layout(0);
        let l_dense_gu_q4_k = pipe_dense_gu_q4_k.get_bind_group_layout(0);
        let l_dense_gu_q8_0 = pipe_dense_gu_q8_0.get_bind_group_layout(0);

        let dim = cfg.dim;
        let kv_dim = cfg.kv_dim();
        let head_dim = cfg.head_dim();
        let hidden_dim = cfg.hidden_dim;
        let n_heads = cfg.n_heads;
        let vocab_size = cfg.vocab_size;

        let rw_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;

        let make_f32_buf = |label: &str, len: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (len * 4) as u64,
                usage: rw_usage,
                mapped_at_creation: false,
            })
        };

        // Allocate scratchpad buffers sized for MAX_PREFILL_BATCH (8 tokens, <1 MB total!)
        let buf_x = make_f32_buf("x", dim * MAX_PREFILL_BATCH);
        let buf_xb = make_f32_buf("xb", dim * MAX_PREFILL_BATCH);
        let buf_xb2 = make_f32_buf("xb2", dim * MAX_PREFILL_BATCH);
        let buf_q = make_f32_buf("q", dim * MAX_PREFILL_BATCH);
        let buf_k = make_f32_buf("k", kv_dim * MAX_PREFILL_BATCH);
        let buf_v = make_f32_buf("v", kv_dim * MAX_PREFILL_BATCH);
        let buf_hb = make_f32_buf("hb", hidden_dim * MAX_PREFILL_BATCH);
        let buf_hb2 = make_f32_buf("hb2", hidden_dim * MAX_PREFILL_BATCH);

        let stage_x = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stage_x"),
            size: (dim * MAX_PREFILL_BATCH * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let u_norm = make_uniform_u32(
            &device,
            "u_norm",
            &[dim as u32, cfg.rms_norm_eps.to_bits(), 0, 0],
        );
        let u_add_dim = make_uniform_u32(&device, "u_add_dim", &[dim as u32, 0, 0, 0]);
        let u_add_kv = make_uniform_u32(&device, "u_add_kv", &[kv_dim as u32, 0, 0, 0]);
        let u_swiglu = make_uniform_u32(&device, "u_swiglu", &[hidden_dim as u32, 0, 0, 0]);

        let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
        let kv_mul = (cfg.n_heads / cfg.n_kv_heads) as u32;
        let u_attn_cfg = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("u_attn_cfg"),
            contents: u32_as_bytes(&[
                cfg.n_heads as u32,
                cfg.n_kv_heads as u32,
                head_dim as u32,
                kv_dim as u32,
                cfg.rope_freq_base.to_bits(),
                inv_sqrt_d.to_bits(),
                kv_mul,
                0,
            ]),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let u_pos = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("u_pos"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let vec_layout = pipe_vec_add.get_bind_group_layout(0);
        let vec_batch_layout = pipe_vec_add_batch.get_bind_group_layout(0);
        let vec_bias_batch_layout = pipe_vec_bias_batch.get_bind_group_layout(0);
        let swiglu_layout = pipe_swiglu.get_bind_group_layout(0);
        let swiglu_batch_layout = pipe_swiglu_batch.get_bind_group_layout(0);
        let norm_layout = pipe_rmsnorm.get_bind_group_layout(0);
        let norm_batch_layout = pipe_rmsnorm_batch.get_bind_group_layout(0);
        let l_q8_0 = pipe_q8_0.get_bind_group_layout(0);
        let l_q4_0 = pipe_q4_0.get_bind_group_layout(0);
        let l_q4_1 = pipe_q4_1.get_bind_group_layout(0);
        let l_q4_k = pipe_q4_k.get_bind_group_layout(0);
        let l_q5_k = pipe_q5_k.get_bind_group_layout(0);
        let l_q6_k = pipe_q6_k.get_bind_group_layout(0);
        let l_q8_0_b = pipe_q8_0_batch.get_bind_group_layout(0);
        let l_q4_0_b = pipe_q4_0_batch.get_bind_group_layout(0);
        let l_q4_1_b = pipe_q4_1_batch.get_bind_group_layout(0);
        let l_q4_k_b = pipe_q4_k_batch.get_bind_group_layout(0);
        let l_q5_k_b = pipe_q5_k_batch.get_bind_group_layout(0);
        let l_q6_k_b = pipe_q6_k_batch.get_bind_group_layout(0);
        let rope_layout = pipe_rope_kv.get_bind_group_layout(0);
        let rope_batch_layout = pipe_rope_kv_batch.get_bind_group_layout(0);
        let attn_layout = pipe_gqa_attn.get_bind_group_layout(0);
        let attn_batch_layout = pipe_gqa_attn_batch.get_bind_group_layout(0);

        let bg_add_xb2 = make_vec_bg(&device, &vec_layout, &u_add_dim, &buf_x, &buf_xb2);
        let bg_add_xb = make_vec_bg(&device, &vec_layout, &u_add_dim, &buf_x, &buf_xb);
        let bg_swiglu = make_vec_bg(&device, &swiglu_layout, &u_swiglu, &buf_hb, &buf_hb2);
        let bg_add_xb2_batch = make_vec_bg(&device, &vec_batch_layout, &u_add_dim, &buf_x, &buf_xb2);
        let bg_add_xb_batch = make_vec_bg(&device, &vec_batch_layout, &u_add_dim, &buf_x, &buf_xb);
        let bg_swiglu_batch = make_vec_bg(&device, &swiglu_batch_layout, &u_swiglu, &buf_hb, &buf_hb2);

        let mut vram_bytes = 0usize;
        let mut pack_scratch = Vec::new();

        let mut bind_matrix = |raw: &[u8],
                               dtype: GgmlType,
                               in_d: usize,
                               out_d: usize,
                               x_buf: &wgpu::Buffer,
                               out_buf: &wgpu::Buffer,
                               vram_acc: &mut usize|
         -> Result<QuantBinding, String> {
            let pipe = QuantPipe::from_ggml(dtype)?;
            pack_quant_into(raw, dtype, &mut pack_scratch);
            let bytes = u32_as_bytes(&pack_scratch);
            *vram_acc += bytes.len();
            let w_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("dense_quant_w"),
                contents: bytes,
                usage: wgpu::BufferUsages::STORAGE,
            });
            let u_mv = make_uniform_u32(
                &device,
                "u_mv",
                &[in_d as u32, out_d as u32, (in_d / pipe.block_elems()) as u32, 0],
            );
            let layout = match pipe {
                QuantPipe::Q8_0 => &l_q8_0,
                QuantPipe::Q4_0 => &l_q4_0,
                QuantPipe::Q4_1 => &l_q4_1,
                QuantPipe::Q4_K => &l_q4_k,
                QuantPipe::Q5_K => &l_q5_k,
                QuantPipe::Q6_K => &l_q6_k,
            };
            let layout_b = match pipe {
                QuantPipe::Q8_0 => &l_q8_0_b,
                QuantPipe::Q4_0 => &l_q4_0_b,
                QuantPipe::Q4_1 => &l_q4_1_b,
                QuantPipe::Q4_K => &l_q4_k_b,
                QuantPipe::Q5_K => &l_q5_k_b,
                QuantPipe::Q6_K => &l_q6_k_b,
            };
            let bg = make_4_bg(&device, layout, &u_mv, x_buf, &w_buf, out_buf);
            let bg_batch = make_5_bg(&device, layout_b, &u_mv, x_buf, &w_buf, out_buf, &u_pos);
            Ok(QuantBinding { bg, bg_batch, w_buf, u_mv, pipe })
        };

        // Packed f16 GPU KV cache + FlashAttention (O(1) shared mem -> up to 16K context!)
        let bytes_per_pos = n_gpu_layers.max(1) * kv_dim * 2 * 2;
        let max_kv_seq = (256 * 1024 * 1024 / bytes_per_pos.max(1))
            .clamp(512, cfg.max_seq_len)
            .min(16384);
        let kv_cache_u32s = (max_kv_seq * kv_dim) / 2;

        let mut layers = Vec::with_capacity(n_gpu_layers);
        for l in layer_start..layer_end {
            let norms = &model.layer_norms[l];
            let (wq_b, wq_t, wk_b, wk_t, wv_b, wv_t, wo_b, wo_t, wg_b, wg_t, wu_b, wu_t, wd_b, wd_t) =
                model.mmap_layer_raw(l);

            let b_anorm = upload_f32_buf(&device, &norms.attn_norm, &mut vram_bytes);
            let b_fnorm = upload_f32_buf(&device, &norms.ffn_norm, &mut vram_bytes);

            let wq = bind_matrix(wq_b, wq_t, dim, dim, &buf_xb, &buf_q, &mut vram_bytes)?;
            let wk = bind_matrix(wk_b, wk_t, dim, kv_dim, &buf_xb, &buf_k, &mut vram_bytes)?;
            let wv = bind_matrix(wv_b, wv_t, dim, kv_dim, &buf_xb, &buf_v, &mut vram_bytes)?;
            let wo = bind_matrix(wo_b, wo_t, dim, dim, &buf_xb, &buf_xb2, &mut vram_bytes)?;
            let w_gate = bind_matrix(wg_b, wg_t, dim, hidden_dim, &buf_xb, &buf_hb, &mut vram_bytes)?;
            let w_up = bind_matrix(wu_b, wu_t, dim, hidden_dim, &buf_xb, &buf_hb2, &mut vram_bytes)?;
            let bg_fused_gu = if !cfg.use_geglu && w_gate.pipe == w_up.pipe {
                match w_gate.pipe {
                    QuantPipe::Q4_1 => Some((
                        make_5_bg(&device, &l_dense_gu_q4_1, &w_gate.u_mv, &buf_xb, &w_gate.w_buf, &w_up.w_buf, &buf_hb),
                        QuantPipe::Q4_1,
                    )),
                    QuantPipe::Q4_K => Some((
                        make_5_bg(&device, &l_dense_gu_q4_k, &w_gate.u_mv, &buf_xb, &w_gate.w_buf, &w_up.w_buf, &buf_hb),
                        QuantPipe::Q4_K,
                    )),
                    QuantPipe::Q8_0 => Some((
                        make_5_bg(&device, &l_dense_gu_q8_0, &w_gate.u_mv, &buf_xb, &w_gate.w_buf, &w_up.w_buf, &buf_hb),
                        QuantPipe::Q8_0,
                    )),
                    _ => None,
                }
            } else {
                None
            };
            let w_down = bind_matrix(wd_b, wd_t, hidden_dim, dim, &buf_hb, &buf_xb, &mut vram_bytes)?;

            let b_k_cache = make_f32_buf("k_cache_f16", kv_cache_u32s);
            let b_v_cache = make_f32_buf("v_cache_f16", kv_cache_u32s);
            vram_bytes += kv_cache_u32s * 4 * 2;

            let bg_rope_kv = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &rope_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: u_attn_cfg.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: u_pos.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: buf_q.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: buf_k.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: buf_v.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: b_k_cache.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: b_v_cache.as_entire_binding() },
                ],
            });

            let bg_rope_kv_batch = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &rope_batch_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: u_attn_cfg.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: u_pos.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: buf_q.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: buf_k.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: buf_v.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: b_k_cache.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: b_v_cache.as_entire_binding() },
                ],
            });

            let bg_gqa_attn = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &attn_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: u_attn_cfg.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: u_pos.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: buf_q.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: b_k_cache.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: b_v_cache.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: buf_xb.as_entire_binding() },
                ],
            });

            let bg_gqa_attn_batch = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &attn_batch_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: u_attn_cfg.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: u_pos.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: buf_q.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: b_k_cache.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: b_v_cache.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: buf_xb.as_entire_binding() },
                ],
            });

            let mut bg_add_bq = None;
            let mut bg_add_bq_batch = None;
            if let Some(ref b) = norms.bq {
                let bb = upload_f32_buf(&device, b, &mut vram_bytes);
                bg_add_bq = Some(make_vec_bg(&device, &vec_layout, &u_add_dim, &buf_q, &bb));
                bg_add_bq_batch = Some(make_vec_bg(&device, &vec_bias_batch_layout, &u_add_dim, &buf_q, &bb));
            }
            let mut bg_add_bk = None;
            let mut bg_add_bk_batch = None;
            if let Some(ref b) = norms.bk {
                let bb = upload_f32_buf(&device, b, &mut vram_bytes);
                bg_add_bk = Some(make_vec_bg(&device, &vec_layout, &u_add_kv, &buf_k, &bb));
                bg_add_bk_batch = Some(make_vec_bg(&device, &vec_bias_batch_layout, &u_add_kv, &buf_k, &bb));
            }
            let mut bg_add_bv = None;
            let mut bg_add_bv_batch = None;
            if let Some(ref b) = norms.bv {
                let bb = upload_f32_buf(&device, b, &mut vram_bytes);
                bg_add_bv = Some(make_vec_bg(&device, &vec_layout, &u_add_kv, &buf_v, &bb));
                bg_add_bv_batch = Some(make_vec_bg(&device, &vec_bias_batch_layout, &u_add_kv, &buf_v, &bb));
            }

            layers.push(GpuLayer {
                bg_attn_norm: make_4_bg(&device, &norm_layout, &u_norm, &buf_x, &b_anorm, &buf_xb),
                bg_attn_norm_batch: make_4_bg(&device, &norm_batch_layout, &u_norm, &buf_x, &b_anorm, &buf_xb),
                wq,
                wk,
                wv,
                bg_add_bq,
                bg_add_bk,
                bg_add_bv,
                bg_add_bq_batch,
                bg_add_bk_batch,
                bg_add_bv_batch,
                bg_rope_kv,
                bg_rope_kv_batch,
                bg_gqa_attn,
                bg_gqa_attn_batch,
                wo,
                bg_ffn_norm: make_4_bg(&device, &norm_layout, &u_norm, &buf_x, &b_fnorm, &buf_xb),
                bg_ffn_norm_batch: make_4_bg(&device, &norm_batch_layout, &u_norm, &buf_x, &b_fnorm, &buf_xb),
                w_gate,
                w_up,
                bg_fused_gu,
                w_down,
            });
        }

        let mut buf_logits = None;
        let mut stage_logits = None;
        let mut buf_argmax_out = None;
        let mut stage_argmax = None;
        let mut bg_out_norm = None;
        let mut bg_out_norm_batch = None;
        let mut out_proj = None;
        let mut bg_argmax_s1 = None;
        let mut bg_argmax_s2 = None;
        let mut has_output_head = false;

        if offload_output_head && QuantPipe::from_ggml(model.output.dtype).is_ok() {
            let bl = make_f32_buf("logits", vocab_size * MAX_PREFILL_BATCH);
            let sl = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("stage_logits"),
                size: (vocab_size * MAX_PREFILL_BATCH * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let b_onorm = upload_f32_buf(&device, &model.output_norm, &mut vram_bytes);
            let op = bind_matrix(model.output.bytes, model.output.dtype, dim, vocab_size, &buf_xb, &bl, &mut vram_bytes)?;

            // GPU-side 2-stage Argmax buffers (64 groups × 8 tokens = 2 KB!)
            let am_groups = 64u32;
            let u_am = make_uniform_u32(&device, "u_argmax", &[vocab_size as u32, am_groups, 0, 0]);
            let b_am_pval = make_f32_buf("am_pval", am_groups as usize * MAX_PREFILL_BATCH);
            let b_am_pidx = make_f32_buf("am_pidx", am_groups as usize * MAX_PREFILL_BATCH);
            let b_am_out = make_f32_buf("am_out", MAX_PREFILL_BATCH);
            let s_am = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("stage_argmax"),
                size: (MAX_PREFILL_BATCH * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let l_am1 = pipe_argmax_s1.get_bind_group_layout(0);
            let l_am2 = pipe_argmax_s2.get_bind_group_layout(0);
            bg_argmax_s1 = Some(make_4_bg(&device, &l_am1, &u_am, &bl, &b_am_pval, &b_am_pidx));
            bg_argmax_s2 = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_argmax_s2"),
                layout: &l_am2,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: u_am.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: b_am_pval.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: b_am_pidx.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: b_am_out.as_entire_binding() },
                ],
            }));

            bg_out_norm = Some(make_4_bg(&device, &norm_layout, &u_norm, &buf_x, &b_onorm, &buf_xb));
            bg_out_norm_batch = Some(make_4_bg(&device, &norm_batch_layout, &u_norm, &buf_x, &b_onorm, &buf_xb));
            out_proj = Some(op);
            buf_logits = Some(bl);
            stage_logits = Some(sl);
            buf_argmax_out = Some(b_am_out);
            stage_argmax = Some(s_am);
            has_output_head = true;
        }

        Ok(Self {
            adapter_name,
            backend_name,
            n_gpu_layers,
            has_output_head,
            vram_bytes,
            max_kv_seq,
            device,
            queue,
            pipe_q8_0,
            pipe_q4_0,
            pipe_q4_1,
            pipe_q4_k,
            pipe_q5_k,
            pipe_q6_k,
            pipe_q8_0_batch,
            pipe_q4_0_batch,
            pipe_q4_1_batch,
            pipe_q4_k_batch,
            pipe_q5_k_batch,
            pipe_q6_k_batch,
            pipe_rmsnorm,
            pipe_rmsnorm_batch,
            pipe_rope_kv,
            pipe_rope_kv_batch,
            pipe_gqa_attn,
            pipe_gqa_attn_batch,
            pipe_swiglu,
            pipe_swiglu_batch,
            pipe_vec_add,
            pipe_vec_add_batch,
            pipe_vec_bias_batch,
            pipe_dense_gu_q4_1,
            pipe_dense_gu_q4_k,
            pipe_dense_gu_q8_0,
            pipe_argmax_s1,
            pipe_argmax_s2,
            buf_x,
            buf_xb,
            u_pos,
            buf_logits,
            buf_argmax_out,
            stage_x,
            stage_logits,
            stage_argmax,
            bg_add_xb2,
            bg_add_xb,
            bg_swiglu,
            bg_add_xb2_batch,
            bg_add_xb_batch,
            bg_swiglu_batch,
            layers,
            bg_out_norm,
            bg_out_norm_batch,
            out_proj,
            bg_argmax_s1,
            bg_argmax_s2,
            dim,
            kv_dim,
            hidden_dim,
            n_heads,
            vocab_size,
            n_total_layers: cfg.n_layers,
        })
    }

    fn dispatch_quant<'a>(
        &'a self,
        pass: &mut wgpu::ComputePass<'a>,
        qb: &'a QuantBinding,
        out_dim: usize,
    ) {
        match qb.pipe {
            QuantPipe::Q8_0 => {
                pass.set_pipeline(&self.pipe_q8_0);
                pass.set_bind_group(0, &qb.bg, &[]);
                let gx = out_dim.min(32_768) as u32;
                let gy = ((out_dim + 32_767) / 32_768) as u32;
                pass.dispatch_workgroups(gx, gy, 1);
            }
            QuantPipe::Q4_0 => {
                pass.set_pipeline(&self.pipe_q4_0);
                pass.set_bind_group(0, &qb.bg, &[]);
                let gx = out_dim.min(32_768) as u32;
                let gy = ((out_dim + 32_767) / 32_768) as u32;
                pass.dispatch_workgroups(gx, gy, 1);
            }
            QuantPipe::Q4_1 => {
                pass.set_pipeline(&self.pipe_q4_1);
                pass.set_bind_group(0, &qb.bg, &[]);
                let gx = out_dim.min(32_768) as u32;
                let gy = ((out_dim + 32_767) / 32_768) as u32;
                pass.dispatch_workgroups(gx, gy, 1);
            }
            QuantPipe::Q4_K => {
                pass.set_pipeline(&self.pipe_q4_k);
                pass.set_bind_group(0, &qb.bg, &[]);
                pass.dispatch_workgroups(out_dim as u32, 1, 1);
            }
            QuantPipe::Q5_K => {
                pass.set_pipeline(&self.pipe_q5_k);
                pass.set_bind_group(0, &qb.bg, &[]);
                let gx = out_dim.min(32_768) as u32;
                let gy = ((out_dim + 32_767) / 32_768) as u32;
                pass.dispatch_workgroups(gx, gy, 1);
            }
            QuantPipe::Q6_K => {
                pass.set_pipeline(&self.pipe_q6_k);
                pass.set_bind_group(0, &qb.bg, &[]);
                let gx = out_dim.min(32_768) as u32;
                let gy = ((out_dim + 32_767) / 32_768) as u32;
                pass.dispatch_workgroups(gx, gy, 1);
            }
        }
    }

    fn encode_all_layers<'a>(&'a self, pass: &mut wgpu::ComputePass<'a>) {
        let rope_groups = (((self.dim / 2) + 255) / 256) as u32;
        let dim_groups = ((self.dim + 255) / 256) as u32;
        let hid_groups = ((self.hidden_dim + 255) / 256) as u32;

        for layer in &self.layers {
            pass.set_pipeline(&self.pipe_rmsnorm);
            pass.set_bind_group(0, &layer.bg_attn_norm, &[]);
            pass.dispatch_workgroups(1, 1, 1);

            self.dispatch_quant(pass, &layer.wq, self.dim);
            self.dispatch_quant(pass, &layer.wk, self.kv_dim);
            self.dispatch_quant(pass, &layer.wv, self.kv_dim);

            // Optional Q/K/V biases (Qwen2 / Qwen2.5)
            let kv_groups = ((self.kv_dim + 255) / 256) as u32;
            if let Some(ref bg) = layer.bg_add_bq {
                pass.set_pipeline(&self.pipe_vec_add);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(dim_groups, 1, 1);
            }
            if let Some(ref bg) = layer.bg_add_bk {
                pass.set_pipeline(&self.pipe_vec_add);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(kv_groups, 1, 1);
            }
            if let Some(ref bg) = layer.bg_add_bv {
                pass.set_pipeline(&self.pipe_vec_add);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(kv_groups, 1, 1);
            }

            pass.set_pipeline(&self.pipe_rope_kv);
            pass.set_bind_group(0, &layer.bg_rope_kv, &[]);
            pass.dispatch_workgroups(rope_groups, 1, 1);

            pass.set_pipeline(&self.pipe_gqa_attn);
            pass.set_bind_group(0, &layer.bg_gqa_attn, &[]);
            pass.dispatch_workgroups(self.n_heads as u32, 1, 1);

            self.dispatch_quant(pass, &layer.wo, self.dim);

            pass.set_pipeline(&self.pipe_vec_add);
            pass.set_bind_group(0, &self.bg_add_xb2, &[]);
            pass.dispatch_workgroups(dim_groups, 1, 1);

            pass.set_pipeline(&self.pipe_rmsnorm);
            pass.set_bind_group(0, &layer.bg_ffn_norm, &[]);
            pass.dispatch_workgroups(1, 1, 1);

            if let Some((ref bg_gu, pipe)) = layer.bg_fused_gu {
                match pipe {
                    QuantPipe::Q4_1 => pass.set_pipeline(&self.pipe_dense_gu_q4_1),
                    QuantPipe::Q4_K => pass.set_pipeline(&self.pipe_dense_gu_q4_k),
                    QuantPipe::Q8_0 => pass.set_pipeline(&self.pipe_dense_gu_q8_0),
                    _ => unreachable!(),
                }
                pass.set_bind_group(0, bg_gu, &[]);
                pass.dispatch_workgroups(self.hidden_dim as u32, 1, 1);
            } else {
                self.dispatch_quant(pass, &layer.w_gate, self.hidden_dim);
                self.dispatch_quant(pass, &layer.w_up, self.hidden_dim);

                pass.set_pipeline(&self.pipe_swiglu);
                pass.set_bind_group(0, &self.bg_swiglu, &[]);
                pass.dispatch_workgroups(hid_groups, 1, 1);
            }

            self.dispatch_quant(pass, &layer.w_down, self.dim);

            pass.set_pipeline(&self.pipe_vec_add);
            pass.set_bind_group(0, &self.bg_add_xb, &[]);
            pass.dispatch_workgroups(dim_groups, 1, 1);
        }
    }

    fn dispatch_quant_batch<'a>(
        &'a self,
        pass: &mut wgpu::ComputePass<'a>,
        qb: &'a QuantBinding,
        out_dim: usize,
    ) {
        match qb.pipe {
            QuantPipe::Q8_0 => {
                pass.set_pipeline(&self.pipe_q8_0_batch);
                pass.set_bind_group(0, &qb.bg_batch, &[]);
                let gx = out_dim.min(32_768) as u32;
                let gy = ((out_dim + 32_767) / 32_768) as u32;
                pass.dispatch_workgroups(gx, gy, 1);
            }
            QuantPipe::Q4_0 => {
                pass.set_pipeline(&self.pipe_q4_0_batch);
                pass.set_bind_group(0, &qb.bg_batch, &[]);
                let gx = out_dim.min(32_768) as u32;
                let gy = ((out_dim + 32_767) / 32_768) as u32;
                pass.dispatch_workgroups(gx, gy, 1);
            }
            QuantPipe::Q4_1 => {
                pass.set_pipeline(&self.pipe_q4_1_batch);
                pass.set_bind_group(0, &qb.bg_batch, &[]);
                let gx = out_dim.min(32_768) as u32;
                let gy = ((out_dim + 32_767) / 32_768) as u32;
                pass.dispatch_workgroups(gx, gy, 1);
            }
            QuantPipe::Q4_K => {
                pass.set_pipeline(&self.pipe_q4_k_batch);
                pass.set_bind_group(0, &qb.bg_batch, &[]);
                pass.dispatch_workgroups(out_dim as u32, 1, 1);
            }
            QuantPipe::Q5_K => {
                pass.set_pipeline(&self.pipe_q5_k_batch);
                pass.set_bind_group(0, &qb.bg_batch, &[]);
                let gx = out_dim.min(32_768) as u32;
                let gy = ((out_dim + 32_767) / 32_768) as u32;
                pass.dispatch_workgroups(gx, gy, 1);
            }
            QuantPipe::Q6_K => {
                pass.set_pipeline(&self.pipe_q6_k_batch);
                pass.set_bind_group(0, &qb.bg_batch, &[]);
                let gx = out_dim.min(32_768) as u32;
                let gy = ((out_dim + 32_767) / 32_768) as u32;
                pass.dispatch_workgroups(gx, gy, 1);
            }
        }
    }

    /// Batched GPU Prefill (up to `MAX_PREFILL_BATCH = 8` tokens per weight read!).
    /// Reads each quantized weight matrix ONCE from GDDR5 VRAM for all `batch_size`
    /// prompt tokens simultaneously, populating the VRAM KV cache with causal attention!
    pub fn prefill_batch(&self, xs: &[f32], start_pos: usize, batch_size: usize) {
        debug_assert!(batch_size >= 1 && batch_size <= MAX_PREFILL_BATCH);
        debug_assert_eq!(xs.len(), batch_size * self.dim);

        self.queue.write_buffer(&self.buf_x, 0, f32_as_bytes(xs));
        self.queue.write_buffer(
            &self.u_pos,
            0,
            u32_as_bytes(&[start_pos as u32, batch_size as u32, 0, 0]),
        );

        let bs = batch_size as u32;
        let rope_groups = (((self.dim / 2) + 255) / 256) as u32;
        let dim_groups = ((self.dim + 255) / 256) as u32;
        let kv_groups = ((self.kv_dim + 255) / 256) as u32;
        let hid_groups = ((self.hidden_dim + 255) / 256) as u32;

        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for layer in &self.layers {
                pass.set_pipeline(&self.pipe_rmsnorm_batch);
                pass.set_bind_group(0, &layer.bg_attn_norm_batch, &[]);
                pass.dispatch_workgroups(bs, 1, 1);

                self.dispatch_quant_batch(&mut pass, &layer.wq, self.dim);
                self.dispatch_quant_batch(&mut pass, &layer.wk, self.kv_dim);
                self.dispatch_quant_batch(&mut pass, &layer.wv, self.kv_dim);

                if let Some(ref bg) = layer.bg_add_bq_batch {
                    pass.set_pipeline(&self.pipe_vec_bias_batch);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(dim_groups, bs, 1);
                }
                if let Some(ref bg) = layer.bg_add_bk_batch {
                    pass.set_pipeline(&self.pipe_vec_bias_batch);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(kv_groups, bs, 1);
                }
                if let Some(ref bg) = layer.bg_add_bv_batch {
                    pass.set_pipeline(&self.pipe_vec_bias_batch);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(kv_groups, bs, 1);
                }

                pass.set_pipeline(&self.pipe_rope_kv_batch);
                pass.set_bind_group(0, &layer.bg_rope_kv_batch, &[]);
                pass.dispatch_workgroups(rope_groups, bs, 1);

                pass.set_pipeline(&self.pipe_gqa_attn_batch);
                pass.set_bind_group(0, &layer.bg_gqa_attn_batch, &[]);
                pass.dispatch_workgroups(self.n_heads as u32, bs, 1);

                self.dispatch_quant_batch(&mut pass, &layer.wo, self.dim);

                pass.set_pipeline(&self.pipe_vec_add_batch);
                pass.set_bind_group(0, &self.bg_add_xb2_batch, &[]);
                pass.dispatch_workgroups(dim_groups, bs, 1);

                pass.set_pipeline(&self.pipe_rmsnorm_batch);
                pass.set_bind_group(0, &layer.bg_ffn_norm_batch, &[]);
                pass.dispatch_workgroups(bs, 1, 1);

                self.dispatch_quant_batch(&mut pass, &layer.w_gate, self.hidden_dim);
                self.dispatch_quant_batch(&mut pass, &layer.w_up, self.hidden_dim);

                pass.set_pipeline(&self.pipe_swiglu_batch);
                pass.set_bind_group(0, &self.bg_swiglu_batch, &[]);
                pass.dispatch_workgroups(hid_groups, bs, 1);

                self.dispatch_quant_batch(&mut pass, &layer.w_down, self.dim);

                pass.set_pipeline(&self.pipe_vec_add_batch);
                pass.set_bind_group(0, &self.bg_add_xb_batch, &[]);
                pass.dispatch_workgroups(dim_groups, bs, 1);
            }
        }
        self.queue.submit(Some(enc.finish()));
    }

    /// Batched forward pass returning logits for ALL `batch_size` tokens in ONE GPU submit!
    /// Powers **Lossless Speculative Decoding** (`--draft`): verifies `K + 1` tokens per weight read!
    #[allow(dead_code)]
    pub fn forward_batch_logits(
        &self,
        xs: &[f32],
        start_pos: usize,
        batch_size: usize,
        logits_batch_out: &mut [f32],
    ) -> bool {
        if !self.has_output_head || self.n_gpu_layers != self.n_total_layers {
            return false;
        }
        debug_assert!(batch_size >= 1 && batch_size <= MAX_PREFILL_BATCH);
        debug_assert_eq!(xs.len(), batch_size * self.dim);
        debug_assert_eq!(logits_batch_out.len(), batch_size * self.vocab_size);

        self.queue.write_buffer(&self.buf_x, 0, f32_as_bytes(xs));
        self.queue.write_buffer(
            &self.u_pos,
            0,
            u32_as_bytes(&[start_pos as u32, batch_size as u32, 0, 0]),
        );

        let bs = batch_size as u32;
        let rope_groups = (((self.dim / 2) + 255) / 256) as u32;
        let dim_groups = ((self.dim + 255) / 256) as u32;
        let kv_groups = ((self.kv_dim + 255) / 256) as u32;
        let hid_groups = ((self.hidden_dim + 255) / 256) as u32;

        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for layer in &self.layers {
                pass.set_pipeline(&self.pipe_rmsnorm_batch);
                pass.set_bind_group(0, &layer.bg_attn_norm_batch, &[]);
                pass.dispatch_workgroups(bs, 1, 1);

                self.dispatch_quant_batch(&mut pass, &layer.wq, self.dim);
                self.dispatch_quant_batch(&mut pass, &layer.wk, self.kv_dim);
                self.dispatch_quant_batch(&mut pass, &layer.wv, self.kv_dim);

                if let Some(ref bg) = layer.bg_add_bq_batch {
                    pass.set_pipeline(&self.pipe_vec_bias_batch);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(dim_groups, bs, 1);
                }
                if let Some(ref bg) = layer.bg_add_bk_batch {
                    pass.set_pipeline(&self.pipe_vec_bias_batch);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(kv_groups, bs, 1);
                }
                if let Some(ref bg) = layer.bg_add_bv_batch {
                    pass.set_pipeline(&self.pipe_vec_bias_batch);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(kv_groups, bs, 1);
                }

                pass.set_pipeline(&self.pipe_rope_kv_batch);
                pass.set_bind_group(0, &layer.bg_rope_kv_batch, &[]);
                pass.dispatch_workgroups(rope_groups, bs, 1);

                pass.set_pipeline(&self.pipe_gqa_attn_batch);
                pass.set_bind_group(0, &layer.bg_gqa_attn_batch, &[]);
                pass.dispatch_workgroups(self.n_heads as u32, bs, 1);

                self.dispatch_quant_batch(&mut pass, &layer.wo, self.dim);

                pass.set_pipeline(&self.pipe_vec_add_batch);
                pass.set_bind_group(0, &self.bg_add_xb2_batch, &[]);
                pass.dispatch_workgroups(dim_groups, bs, 1);

                pass.set_pipeline(&self.pipe_rmsnorm_batch);
                pass.set_bind_group(0, &layer.bg_ffn_norm_batch, &[]);
                pass.dispatch_workgroups(bs, 1, 1);

                self.dispatch_quant_batch(&mut pass, &layer.w_gate, self.hidden_dim);
                self.dispatch_quant_batch(&mut pass, &layer.w_up, self.hidden_dim);

                pass.set_pipeline(&self.pipe_swiglu_batch);
                pass.set_bind_group(0, &self.bg_swiglu_batch, &[]);
                pass.dispatch_workgroups(hid_groups, bs, 1);

                self.dispatch_quant_batch(&mut pass, &layer.w_down, self.dim);

                pass.set_pipeline(&self.pipe_vec_add_batch);
                pass.set_bind_group(0, &self.bg_add_xb_batch, &[]);
                pass.dispatch_workgroups(dim_groups, bs, 1);
            }

            // Batched Output Norm + Output Head for all `batch_size` tokens!
            pass.set_pipeline(&self.pipe_rmsnorm_batch);
            pass.set_bind_group(0, self.bg_out_norm_batch.as_ref().unwrap(), &[]);
            pass.dispatch_workgroups(bs, 1, 1);

            self.dispatch_quant_batch(&mut pass, self.out_proj.as_ref().unwrap(), self.vocab_size);
        }

        let bl = self.buf_logits.as_ref().unwrap();
        let sl = self.stage_logits.as_ref().unwrap();
        let copy_bytes = (batch_size * self.vocab_size * 4) as u64;
        enc.copy_buffer_to_buffer(bl, 0, sl, 0, copy_bytes);
        self.queue.submit(Some(enc.finish()));
        readback_staging(&self.device, sl, |bytes| {
            logits_batch_out.copy_from_slice(&bytes_as_f32(bytes)[..batch_size * self.vocab_size]);
        });
        true
    }

    /// Single-token forward + GPU-side Argmax: reads back just **4 bytes** (`u32`)
    /// instead of 608 KB of `f32` logits! Powers ultra-fast greedy decoding & Draft models.
    pub fn run_forward_argmax(&self, x_in: &[f32], pos: usize) -> Option<u32> {
        if !self.has_output_head || self.n_gpu_layers != self.n_total_layers {
            return None;
        }
        self.queue.write_buffer(&self.buf_x, 0, f32_as_bytes(x_in));
        self.queue
            .write_buffer(&self.u_pos, 0, u32_as_bytes(&[pos as u32, 1, 0, 0]));

        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            self.encode_all_layers(&mut pass);

            pass.set_pipeline(&self.pipe_rmsnorm);
            pass.set_bind_group(0, self.bg_out_norm.as_ref().unwrap(), &[]);
            pass.dispatch_workgroups(1, 1, 1);

            self.dispatch_quant(&mut pass, self.out_proj.as_ref().unwrap(), self.vocab_size);

            pass.set_pipeline(&self.pipe_argmax_s1);
            pass.set_bind_group(0, self.bg_argmax_s1.as_ref().unwrap(), &[]);
            pass.dispatch_workgroups(64, 1, 1);

            pass.set_pipeline(&self.pipe_argmax_s2);
            pass.set_bind_group(0, self.bg_argmax_s2.as_ref().unwrap(), &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }

        let bo = self.buf_argmax_out.as_ref().unwrap();
        let so = self.stage_argmax.as_ref().unwrap();
        enc.copy_buffer_to_buffer(bo, 0, so, 0, 4);
        self.queue.submit(Some(enc.finish()));
        let mut tok = 0u32;
        readback_staging(&self.device, so, |bytes| {
            tok = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        });
        Some(tok)
    }

    /// Batched forward + GPU-side Argmax: verifies `K + 1` tokens in ONE GPU submit
    /// and reads back only `4 * (K + 1)` bytes (**20 bytes** instead of 3.04 MB!).
    pub fn forward_batch_argmax(
        &self,
        xs: &[f32],
        start_pos: usize,
        batch_size: usize,
        out_tokens: &mut [u32],
    ) -> bool {
        if !self.has_output_head || self.n_gpu_layers != self.n_total_layers {
            return false;
        }
        debug_assert!(batch_size >= 1 && batch_size <= MAX_PREFILL_BATCH);
        debug_assert_eq!(xs.len(), batch_size * self.dim);
        debug_assert_eq!(out_tokens.len(), batch_size);

        self.queue.write_buffer(&self.buf_x, 0, f32_as_bytes(xs));
        self.queue.write_buffer(
            &self.u_pos,
            0,
            u32_as_bytes(&[start_pos as u32, batch_size as u32, 0, 0]),
        );

        let bs = batch_size as u32;
        let rope_groups = (((self.dim / 2) + 255) / 256) as u32;
        let dim_groups = ((self.dim + 255) / 256) as u32;
        let kv_groups = ((self.kv_dim + 255) / 256) as u32;
        let hid_groups = ((self.hidden_dim + 255) / 256) as u32;

        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for layer in &self.layers {
                pass.set_pipeline(&self.pipe_rmsnorm_batch);
                pass.set_bind_group(0, &layer.bg_attn_norm_batch, &[]);
                pass.dispatch_workgroups(bs, 1, 1);

                self.dispatch_quant_batch(&mut pass, &layer.wq, self.dim);
                self.dispatch_quant_batch(&mut pass, &layer.wk, self.kv_dim);
                self.dispatch_quant_batch(&mut pass, &layer.wv, self.kv_dim);

                if let Some(ref bg) = layer.bg_add_bq_batch {
                    pass.set_pipeline(&self.pipe_vec_bias_batch);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(dim_groups, bs, 1);
                }
                if let Some(ref bg) = layer.bg_add_bk_batch {
                    pass.set_pipeline(&self.pipe_vec_bias_batch);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(kv_groups, bs, 1);
                }
                if let Some(ref bg) = layer.bg_add_bv_batch {
                    pass.set_pipeline(&self.pipe_vec_bias_batch);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(kv_groups, bs, 1);
                }

                pass.set_pipeline(&self.pipe_rope_kv_batch);
                pass.set_bind_group(0, &layer.bg_rope_kv_batch, &[]);
                pass.dispatch_workgroups(rope_groups, bs, 1);

                pass.set_pipeline(&self.pipe_gqa_attn_batch);
                pass.set_bind_group(0, &layer.bg_gqa_attn_batch, &[]);
                pass.dispatch_workgroups(self.n_heads as u32, bs, 1);

                self.dispatch_quant_batch(&mut pass, &layer.wo, self.dim);

                pass.set_pipeline(&self.pipe_vec_add_batch);
                pass.set_bind_group(0, &self.bg_add_xb2_batch, &[]);
                pass.dispatch_workgroups(dim_groups, bs, 1);

                pass.set_pipeline(&self.pipe_rmsnorm_batch);
                pass.set_bind_group(0, &layer.bg_ffn_norm_batch, &[]);
                pass.dispatch_workgroups(bs, 1, 1);

                self.dispatch_quant_batch(&mut pass, &layer.w_gate, self.hidden_dim);
                self.dispatch_quant_batch(&mut pass, &layer.w_up, self.hidden_dim);

                pass.set_pipeline(&self.pipe_swiglu_batch);
                pass.set_bind_group(0, &self.bg_swiglu_batch, &[]);
                pass.dispatch_workgroups(hid_groups, bs, 1);

                self.dispatch_quant_batch(&mut pass, &layer.w_down, self.dim);

                pass.set_pipeline(&self.pipe_vec_add_batch);
                pass.set_bind_group(0, &self.bg_add_xb_batch, &[]);
                pass.dispatch_workgroups(dim_groups, bs, 1);
            }

            pass.set_pipeline(&self.pipe_rmsnorm_batch);
            pass.set_bind_group(0, self.bg_out_norm_batch.as_ref().unwrap(), &[]);
            pass.dispatch_workgroups(bs, 1, 1);

            self.dispatch_quant_batch(&mut pass, self.out_proj.as_ref().unwrap(), self.vocab_size);

            pass.set_pipeline(&self.pipe_argmax_s1);
            pass.set_bind_group(0, self.bg_argmax_s1.as_ref().unwrap(), &[]);
            pass.dispatch_workgroups(64, bs, 1);

            pass.set_pipeline(&self.pipe_argmax_s2);
            pass.set_bind_group(0, self.bg_argmax_s2.as_ref().unwrap(), &[]);
            pass.dispatch_workgroups(1, bs, 1);
        }

        let bo = self.buf_argmax_out.as_ref().unwrap();
        let so = self.stage_argmax.as_ref().unwrap();
        enc.copy_buffer_to_buffer(bo, 0, so, 0, (batch_size * 4) as u64);
        self.queue.submit(Some(enc.finish()));
        readback_staging(&self.device, so, |bytes| {
            for i in 0..batch_size {
                let o = i * 4;
                out_tokens[i] = u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
            }
        });
        true
    }

    /// Runs all layers + final output RMSNorm and returns the final hidden state (`dim` floats).
    /// Powers `/v1/embeddings`!
    pub fn run_hidden(&self, x_in: &[f32], pos: usize, out_hidden: &mut [f32]) {
        self.queue.write_buffer(&self.buf_x, 0, f32_as_bytes(x_in));
        self.queue
            .write_buffer(&self.u_pos, 0, u32_as_bytes(&[pos as u32, 0, 0, 0]));

        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            self.encode_all_layers(&mut pass);
            if let Some(ref bg) = self.bg_out_norm {
                pass.set_pipeline(&self.pipe_rmsnorm);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
        }
        let src = if self.bg_out_norm.is_some() { &self.buf_xb } else { &self.buf_x };
        enc.copy_buffer_to_buffer(src, 0, &self.stage_x, 0, (self.dim * 4) as u64);
        self.queue.submit(Some(enc.finish()));
        readback_staging(&self.device, &self.stage_x, |bytes| {
            out_hidden.copy_from_slice(&bytes_as_f32(bytes)[..self.dim]);
        });
    }

    /// Runs ONLY this engine's loaded layer slice (`layer_start..layer_end`) for 1 token
    /// and returns the updated hidden state `x_out` (powers Distributed Cluster workers!).
    pub fn run_slice(&self, x_in: &[f32], pos: usize, x_out: &mut [f32]) {
        self.queue.write_buffer(&self.buf_x, 0, f32_as_bytes(x_in));
        self.queue
            .write_buffer(&self.u_pos, 0, u32_as_bytes(&[pos as u32, 0, 0, 0]));
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            self.encode_all_layers(&mut pass);
        }
        enc.copy_buffer_to_buffer(&self.buf_x, 0, &self.stage_x, 0, (self.dim * 4) as u64);
        self.queue.submit(Some(enc.finish()));
        readback_staging(&self.device, &self.stage_x, |bytes| {
            x_out.copy_from_slice(&bytes_as_f32(bytes)[..self.dim]);
        });
    }

    /// Batched prefill for `layer_start..layer_end` that returns the updated hidden states
    /// (`batch_size * dim` floats) to forward to the next cluster node!
    pub fn prefill_batch_hidden(
        &self,
        xs: &[f32],
        start_pos: usize,
        batch_size: usize,
        xs_out: &mut [f32],
    ) {
        debug_assert!(batch_size >= 1 && batch_size <= MAX_PREFILL_BATCH);
        debug_assert_eq!(xs.len(), batch_size * self.dim);
        debug_assert_eq!(xs_out.len(), batch_size * self.dim);

        self.queue.write_buffer(&self.buf_x, 0, f32_as_bytes(xs));
        self.queue.write_buffer(
            &self.u_pos,
            0,
            u32_as_bytes(&[start_pos as u32, batch_size as u32, 0, 0]),
        );

        let bs = batch_size as u32;
        let rope_groups = (((self.dim / 2) + 255) / 256) as u32;
        let dim_groups = ((self.dim + 255) / 256) as u32;
        let kv_groups = ((self.kv_dim + 255) / 256) as u32;
        let hid_groups = ((self.hidden_dim + 255) / 256) as u32;

        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for layer in &self.layers {
                pass.set_pipeline(&self.pipe_rmsnorm_batch);
                pass.set_bind_group(0, &layer.bg_attn_norm_batch, &[]);
                pass.dispatch_workgroups(bs, 1, 1);

                self.dispatch_quant_batch(&mut pass, &layer.wq, self.dim);
                self.dispatch_quant_batch(&mut pass, &layer.wk, self.kv_dim);
                self.dispatch_quant_batch(&mut pass, &layer.wv, self.kv_dim);

                if let Some(ref bg) = layer.bg_add_bq_batch {
                    pass.set_pipeline(&self.pipe_vec_bias_batch);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(dim_groups, bs, 1);
                }
                if let Some(ref bg) = layer.bg_add_bk_batch {
                    pass.set_pipeline(&self.pipe_vec_bias_batch);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(kv_groups, bs, 1);
                }
                if let Some(ref bg) = layer.bg_add_bv_batch {
                    pass.set_pipeline(&self.pipe_vec_bias_batch);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(kv_groups, bs, 1);
                }

                pass.set_pipeline(&self.pipe_rope_kv_batch);
                pass.set_bind_group(0, &layer.bg_rope_kv_batch, &[]);
                pass.dispatch_workgroups(rope_groups, bs, 1);

                pass.set_pipeline(&self.pipe_gqa_attn_batch);
                pass.set_bind_group(0, &layer.bg_gqa_attn_batch, &[]);
                pass.dispatch_workgroups(self.n_heads as u32, bs, 1);

                self.dispatch_quant_batch(&mut pass, &layer.wo, self.dim);

                pass.set_pipeline(&self.pipe_vec_add_batch);
                pass.set_bind_group(0, &self.bg_add_xb2_batch, &[]);
                pass.dispatch_workgroups(dim_groups, bs, 1);

                pass.set_pipeline(&self.pipe_rmsnorm_batch);
                pass.set_bind_group(0, &layer.bg_ffn_norm_batch, &[]);
                pass.dispatch_workgroups(bs, 1, 1);

                self.dispatch_quant_batch(&mut pass, &layer.w_gate, self.hidden_dim);
                self.dispatch_quant_batch(&mut pass, &layer.w_up, self.hidden_dim);

                pass.set_pipeline(&self.pipe_swiglu_batch);
                pass.set_bind_group(0, &self.bg_swiglu_batch, &[]);
                pass.dispatch_workgroups(hid_groups, bs, 1);

                self.dispatch_quant_batch(&mut pass, &layer.w_down, self.dim);

                pass.set_pipeline(&self.pipe_vec_add_batch);
                pass.set_bind_group(0, &self.bg_add_xb_batch, &[]);
                pass.dispatch_workgroups(dim_groups, bs, 1);
            }
        }
        let copy_bytes = (batch_size * self.dim * 4) as u64;
        enc.copy_buffer_to_buffer(&self.buf_x, 0, &self.stage_x, 0, copy_bytes);
        self.queue.submit(Some(enc.finish()));
        readback_staging(&self.device, &self.stage_x, |bytes| {
            xs_out.copy_from_slice(&bytes_as_f32(bytes)[..batch_size * self.dim]);
        });
    }

    /// Runs ONLY the final output RMSNorm + Output Classifier Head on GPU (takes `x_in`
    /// returned from the last cluster worker and produces `logits_out` in ~1.9 ms!).
    pub fn run_output_head(&self, x_in: &[f32], logits_out: &mut [f32]) -> bool {
        if !self.has_output_head {
            return false;
        }
        self.queue.write_buffer(&self.buf_x, 0, f32_as_bytes(x_in));
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipe_rmsnorm);
            pass.set_bind_group(0, self.bg_out_norm.as_ref().unwrap(), &[]);
            pass.dispatch_workgroups(1, 1, 1);
            self.dispatch_quant(&mut pass, self.out_proj.as_ref().unwrap(), self.vocab_size);
        }
        let bl = self.buf_logits.as_ref().unwrap();
        let sl = self.stage_logits.as_ref().unwrap();
        enc.copy_buffer_to_buffer(bl, 0, sl, 0, (self.vocab_size * 4) as u64);
        self.queue.submit(Some(enc.finish()));
        readback_staging(&self.device, sl, |bytes| {
            logits_out.copy_from_slice(&bytes_as_f32(bytes)[..self.vocab_size]);
        });
        true
    }

    /// Fast Zero-Readback Prefill for prompt tokens `0..N-2` when ALL layers are
    /// on GPU! Skips the expensive `output.weight` head AND skips waiting for a
    /// CPU readback — pipelining prompt tokens back-to-back on the GPU!
    pub fn run_prefill_only(&self, x_in: &[f32], pos: usize) {
        self.queue.write_buffer(&self.buf_x, 0, f32_as_bytes(x_in));
        self.queue
            .write_buffer(&self.u_pos, 0, u32_as_bytes(&[pos as u32, 0, 0, 0]));

        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            self.encode_all_layers(&mut pass);
        }
        self.queue.submit(Some(enc.finish()));
    }

    /// Executes ALL `n_gpu_layers` (and optionally the output head) in ONE GPU submit.
    pub fn run_forward(
        &self,
        x_in: &[f32],
        pos: usize,
        x_out: &mut [f32],
        logits_out: &mut [f32],
    ) -> bool {
        self.queue.write_buffer(&self.buf_x, 0, f32_as_bytes(x_in));
        self.queue
            .write_buffer(&self.u_pos, 0, u32_as_bytes(&[pos as u32, 0, 0, 0]));

        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            self.encode_all_layers(&mut pass);

            if self.n_gpu_layers == self.n_total_layers && self.has_output_head {
                pass.set_pipeline(&self.pipe_rmsnorm);
                pass.set_bind_group(0, self.bg_out_norm.as_ref().unwrap(), &[]);
                pass.dispatch_workgroups(1, 1, 1);

                self.dispatch_quant(&mut pass, self.out_proj.as_ref().unwrap(), self.vocab_size);
            }
        }

        if self.n_gpu_layers == self.n_total_layers && self.has_output_head {
            let bl = self.buf_logits.as_ref().unwrap();
            let sl = self.stage_logits.as_ref().unwrap();
            enc.copy_buffer_to_buffer(bl, 0, sl, 0, (self.vocab_size * 4) as u64);
            self.queue.submit(Some(enc.finish()));
            readback_staging(&self.device, sl, |bytes| {
                logits_out.copy_from_slice(&bytes_as_f32(bytes)[..self.vocab_size]);
            });
            true
        } else {
            enc.copy_buffer_to_buffer(&self.buf_x, 0, &self.stage_x, 0, (self.dim * 4) as u64);
            self.queue.submit(Some(enc.finish()));
            readback_staging(&self.device, &self.stage_x, |bytes| {
                x_out.copy_from_slice(bytes_as_f32(bytes));
            });
            false
        }
    }
}

fn upload_f32_buf(device: &wgpu::Device, data: &[f32], vram_bytes: &mut usize) -> wgpu::Buffer {
    let bytes = f32_as_bytes(data);
    *vram_bytes += bytes.len();
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("norm_weight"),
        contents: bytes,
        usage: wgpu::BufferUsages::STORAGE,
    })
}

fn make_uniform_u32(device: &wgpu::Device, label: &str, vals: &[u32; 4]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: u32_as_bytes(vals),
        usage: wgpu::BufferUsages::UNIFORM,
    })
}

fn make_4_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    b0: &wgpu::Buffer,
    b1: &wgpu::Buffer,
    b2: &wgpu::Buffer,
    b3: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: b0.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: b1.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: b2.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: b3.as_entire_binding() },
        ],
    })
}

fn make_5_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    b0: &wgpu::Buffer,
    b1: &wgpu::Buffer,
    b2: &wgpu::Buffer,
    b3: &wgpu::Buffer,
    b4: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: b0.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: b1.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: b2.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: b3.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: b4.as_entire_binding() },
        ],
    })
}

fn make_vec_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    u: &wgpu::Buffer,
    a: &wgpu::Buffer,
    b: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: u.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: a.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: b.as_entire_binding() },
        ],
    })
}

fn readback_staging<F: FnOnce(&[u8])>(device: &wgpu::Device, staging: &wgpu::Buffer, f: F) {
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv().unwrap().expect("GPU buffer map failed");
    {
        let data = slice.get_mapped_range();
        f(&data);
    }
    staging.unmap();
}

#[inline]
fn f32_as_bytes(s: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}

#[inline]
fn u32_as_bytes(s: &[u32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}

#[inline]
fn bytes_as_f32(s: &[u8]) -> &[f32] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const f32, s.len() / 4) }
}
