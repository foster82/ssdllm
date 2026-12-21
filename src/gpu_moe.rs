//! # Milestone 5 + Upgrade 1: True 3-Tier GPU MoE Engine (`VRAM -> RAM -> NVMe`)
//!
//! Combines all three memory tiers of your PC for Mixture-of-Experts models:
//!
//! ```text
//! Tier 1 (GTX 1060 6GB VRAM, ~100 GB/s):
//!   - Attention, QK-Norm, Router, KV Cache, Output Head (Q6_K)
//!   - Pre-allocated VRAM Hot-Expert Slot Pool (`--expert-cache-mb`)
//!        │ (on VRAM miss)
//!        ▼
//! Tier 2 (32 GB System RAM, ~6–10 GB/s PCIe upload):
//!   - Pre-packed GPU SoA Hot-Expert Cache (`--ram-expert-cache-mb`)
//!   - Zero SSD I/O, zero CPU repacking on Tier 2 RAM hit!
//!        │ (on RAM miss)
//!        ▼
//! Tier 3 (Crucial P3 NVMe SSD, Direct I/O):
//!   - Async background `moe-nvme-loader` reads only the single 3.67 MB expert
//!     (or 1 single contiguous read when using an `.ssdexp` pack file!).
//! ```

use crate::gguf::{GgmlType, GgufFile};
use crate::math::{f16_to_f32, f32_to_f16};
use crate::model::LlamaModel;
use crate::moe::{select_top_k_experts, CachePolicy, CachedExpert, ExpertCache, ExpertKey, MoeStats};
use crate::pack::AsyncPackedExpertLoader;
use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;
use wgpu::util::DeviceExt;

/// Max prompt tokens processed together per layer during expert-grouped MoE prefill.
pub const MAX_MOE_PREFILL: usize = 16;

struct GpuMoeLayer {
    bg_attn_norm: wgpu::BindGroup,
    bg_wq: wgpu::BindGroup,
    bg_wk: wgpu::BindGroup,
    wk_dtype: GgmlType,
    bg_wv: wgpu::BindGroup,
    bg_q_norm: Option<wgpu::BindGroup>,
    bg_k_norm: Option<wgpu::BindGroup>,
    qk_norm_per_head: bool,
    bg_rope_kv: wgpu::BindGroup,
    bg_gqa_attn: wgpu::BindGroup,
    bg_wo: wgpu::BindGroup,
    bg_ffn_norm: wgpu::BindGroup,
    bg_router: wgpu::BindGroup,
}

/// One reusable VRAM slot capable of holding any single expert's `gate`, `up`, `down`.
struct VramExpertSlot {
    buf_gate: wgpu::Buffer,
    buf_up: wgpu::Buffer,
    buf_down: wgpu::Buffer,
    bg_gate: wgpu::BindGroup,
    bg_up: wgpu::BindGroup,
    bg_fused_gu_q4_0: Option<wgpu::BindGroup>,
    bg_down_q4_0: wgpu::BindGroup,
    bg_down_q4_1: wgpu::BindGroup,
    down_dtype: GgmlType,
    owner: Option<ExpertKey>,
    last_used: u64,
}

/// An expert already repacked into GPU SoA layout, kept warm in Tier 2 System RAM
/// so VRAM evictions can be re-uploaded over PCIe with ZERO SSD I/O and ZERO repacking!
struct RamSoaExpert {
    gate: Vec<u32>,
    up: Vec<u32>,
    down: Vec<u32>,
    down_dtype: GgmlType,
    last_used: u64,
}

struct StaticMoeLayer {
    bg_gate: Vec<wgpu::BindGroup>, // fallback if gate/up aren't both Q4_0
    bg_up: Vec<wgpu::BindGroup>,
    bg_down: Vec<wgpu::BindGroup>,
    bg_fused_gate_up: Option<wgpu::BindGroup>, // v0.4: 1 dispatch for all K experts gate+up+swiglu!
    bg_fused_down: wgpu::BindGroup,            // v0.4: 1 dispatch for all K experts down+reduce+residual!
    down_dtype: GgmlType,
}

pub struct GpuMoeEngine {
    pub adapter_name: String,
    pub backend_name: String,
    pub fixed_vram_bytes: usize,
    pub cache_vram_bytes: usize,
    pub max_vram_experts: usize,
    pub max_ram_experts: usize,
    pub total_experts_in_model: usize,
    pub has_gpu_output_head: bool,
    pub max_kv_seq: usize,
    pub is_static_full_vram: bool,

    device: wgpu::Device,
    queue: wgpu::Queue,

    pipe_q4_0: wgpu::ComputePipeline,
    pipe_q4_1: wgpu::ComputePipeline,
    pipe_q4_0_exp: wgpu::ComputePipeline,
    pipe_q4_1_exp: wgpu::ComputePipeline,
    pipe_q8_0: wgpu::ComputePipeline,
    pipe_q6_k: wgpu::ComputePipeline,
    pipe_f32: wgpu::ComputePipeline,
    pipe_rmsnorm: wgpu::ComputePipeline,
    pipe_rmsnorm_per_head: wgpu::ComputePipeline,
    pipe_rope_neox: wgpu::ComputePipeline,
    pipe_gqa_attn: wgpu::ComputePipeline,
    pipe_swiglu: wgpu::ComputePipeline,
    pipe_vec_add: wgpu::ComputePipeline,
    pipe_vec_add_scaled: wgpu::ComputePipeline,
    pipe_moe_topk: wgpu::ComputePipeline,
    pipe_vec_add_topk: wgpu::ComputePipeline,
    pipe_moe_gate_up_q4_0: wgpu::ComputePipeline,
    pipe_moe_down_q4_0: wgpu::ComputePipeline,
    pipe_moe_down_q4_1: wgpu::ComputePipeline,
    pipe_slot_gu_q4_0: wgpu::ComputePipeline,

    buf_x: wgpu::Buffer,
    buf_xb: wgpu::Buffer,
    buf_xb2: wgpu::Buffer,
    buf_prefill_x: wgpu::Buffer,
    buf_prefill_xb: wgpu::Buffer,
    u_pos: wgpu::Buffer,
    buf_router_out: wgpu::Buffer,
    buf_logits: Option<wgpu::Buffer>,
    stage_router: wgpu::Buffer,
    stage_prefill_router: wgpu::Buffer,
    stage_x: wgpu::Buffer,
    stage_logits: Option<wgpu::Buffer>,

    bg_add_xb2: wgpu::BindGroup,
    bg_swiglu: wgpu::BindGroup,
    bg_moe_topk: wgpu::BindGroup,
    bg_scales_topk: Vec<wgpu::BindGroup>,
    bg_out_norm: Option<wgpu::BindGroup>,
    bg_out_proj: Option<wgpu::BindGroup>,

    u_scales: Vec<wgpu::Buffer>,
    bg_scales: Vec<wgpu::BindGroup>,

    layers: Vec<GpuMoeLayer>,
    static_layers: Vec<StaticMoeLayer>,

    // Tier 1: VRAM Hot-Expert Slot Pool (LRU/LFU)
    slots: Vec<VramExpertSlot>,
    key_to_slot: HashMap<ExpertKey, usize>,

    // Tier 2: System RAM Pre-Packed SoA Expert Cache + frequency table
    ram_cache: HashMap<ExpertKey, RamSoaExpert>,
    freq: Vec<u32>,
    tick: u64,

    // Tier 3: Async NVMe background loader (GGUF) OR Async 1-read .ssdexp loader!
    nvme_loader: ExpertCache,
    packed_loader: Option<AsyncPackedExpertLoader>,
    pub using_ssd_pack: bool,
    pub ssd_pack_drives: usize,

    dim: usize,
    q_dim: usize,
    kv_dim: usize,
    hidden_dim: usize,
    n_heads: usize,
    n_kv_heads: usize,
    n_experts: usize,
    n_experts_used: usize,
    normalize_expert_weights: bool,
    vocab_size: usize,
    gate_dtype: GgmlType,
    up_dtype: GgmlType,
}

impl GpuMoeEngine {
    pub fn new<P: AsRef<Path>>(
        model_path: P,
        gguf: &GgufFile,
        model: &LlamaModel,
        vram_cache_mb: Option<usize>,
        ram_cache_mb: usize,
        direct_io: bool,
        expert_pack_path: Option<&Path>,
    ) -> Result<Self, String> {
        let cfg = &model.config;
        let dim = cfg.dim;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let head_dim = cfg.head_dim();
        let hidden_dim = cfg.hidden_dim;
        let n_heads = cfg.n_heads;
        let n_kv_heads = cfg.n_kv_heads;
        let n_experts = cfg.n_experts;
        let n_experts_used = cfg.n_experts_used;
        let normalize_expert_weights = cfg.normalize_expert_weights;
        let vocab_size = cfg.vocab_size;

        // 1. Initialize wgpu on GTX 1060 (Vulkan / DX12).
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
                label: Some("ssdllm-gpu-moe"),
                required_features: wgpu::Features::empty(),
                required_limits: adapter.limits(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| format!("Failed to create GPU device: {e}"))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ssdllm-moe-shaders"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("shaders.wgsl"))),
        });

        let make_pipe = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let pipe_q4_0 = make_pipe("q4_0_matvec");
        let pipe_q4_1 = make_pipe("q4_1_matvec");
        let pipe_q4_0_exp = make_pipe("q4_0_matvec_exp");
        let pipe_q4_1_exp = make_pipe("q4_1_matvec_exp");
        let pipe_q8_0 = make_pipe("q8_0_matvec");
        let pipe_q6_k = make_pipe("q6_k_matvec");
        let pipe_f32 = make_pipe("f32_matvec");
        let pipe_rmsnorm = make_pipe("rmsnorm");
        let pipe_rmsnorm_per_head = make_pipe("rmsnorm_per_head");
        let pipe_rope_neox = make_pipe("rope_neox_and_kv_write");
        let pipe_gqa_attn = make_pipe("gqa_attention");
        let pipe_swiglu = make_pipe("swiglu");
        let pipe_vec_add = make_pipe("vec_add");
        let pipe_vec_add_scaled = make_pipe("vec_add_scaled");
        let pipe_moe_topk = make_pipe("moe_topk_select");
        let pipe_vec_add_topk = make_pipe("vec_add_topk");
        let pipe_moe_gate_up_q4_0 = make_pipe("moe_gate_up_swiglu_q4_0");
        let pipe_moe_down_q4_0 = make_pipe("moe_down_reduce_q4_0");
        let pipe_moe_down_q4_1 = make_pipe("moe_down_reduce_q4_1");
        let pipe_slot_gu_q4_0 = make_pipe("dense_gate_up_swiglu_q4_0");

        let rw = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let make_f32_buf = |label: &str, len: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (len * 4) as u64,
                usage: rw,
                mapped_at_creation: false,
            })
        };

        let buf_x = make_f32_buf("x", dim);
        let buf_xb = make_f32_buf("xb", dim);
        let buf_xb2 = make_f32_buf("xb2", dim);
        let buf_prefill_x = make_f32_buf("prefill_x", MAX_MOE_PREFILL * dim);
        let buf_prefill_xb = make_f32_buf("prefill_xb", MAX_MOE_PREFILL * dim);
        let buf_topk_ids = make_f32_buf("topk_ids", n_experts_used.max(4));
        let buf_topk_weights = make_f32_buf("topk_weights", n_experts_used.max(4));
        let buf_attn_out = make_f32_buf("attn_out", q_dim);
        let buf_exp_out = make_f32_buf("exp_out", dim);
        let buf_q_raw = make_f32_buf("q_raw", q_dim);
        let buf_q = make_f32_buf("q", q_dim);
        let buf_k_raw = make_f32_buf("k_raw", kv_dim);
        let buf_k = make_f32_buf("k", kv_dim);
        let buf_v = make_f32_buf("v", kv_dim);
        let buf_hb = make_f32_buf("hb", hidden_dim);
        let buf_hb2 = make_f32_buf("hb2", hidden_dim);
        let buf_router_out = make_f32_buf("router_out", n_experts);

        let stage_router = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stage_router"),
            size: (n_experts * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stage_prefill_router = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stage_prefill_router"),
            size: (MAX_MOE_PREFILL * n_experts * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stage_x = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stage_x"),
            size: (dim * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let u_norm = make_u32_uniform(&device, &[dim as u32, cfg.rms_norm_eps.to_bits(), 0, 0]);
        let u_norm_head =
            make_u32_uniform(&device, &[head_dim as u32, cfg.rms_norm_eps.to_bits(), 0, 0]);
        let u_add_dim = make_u32_uniform(&device, &[dim as u32, 0, 0, 0]);
        let u_swiglu = make_u32_uniform(&device, &[hidden_dim as u32, 0, 0, 0]);
        let u_mv_dim_q = make_mv_uniform(&device, dim, q_dim, 32);
        let u_mv_q_dim = make_mv_uniform(&device, q_dim, dim, 32);
        let u_mv_dim_kv = make_mv_uniform(&device, dim, kv_dim, 32);
        let u_mv_dim_exp = make_mv_uniform(&device, dim, n_experts, 32);
        let u_mv_dim_hid = make_mv_uniform(&device, dim, hidden_dim, 32);
        let u_mv_hid_dim = make_mv_uniform(&device, hidden_dim, dim, 32);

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

        let norm_layout = pipe_rmsnorm.get_bind_group_layout(0);
        let norm_head_layout = pipe_rmsnorm_per_head.get_bind_group_layout(0);
        let q4_0_layout = pipe_q4_0.get_bind_group_layout(0);
        let q4_1_layout = pipe_q4_1.get_bind_group_layout(0);
        let q8_0_layout = pipe_q8_0.get_bind_group_layout(0);
        let q6_k_layout = pipe_q6_k.get_bind_group_layout(0);
        let f32_layout = pipe_f32.get_bind_group_layout(0);
        let rope_layout = pipe_rope_neox.get_bind_group_layout(0);
        let attn_layout = pipe_gqa_attn.get_bind_group_layout(0);
        let vec_layout = pipe_vec_add.get_bind_group_layout(0);
        let swiglu_layout = pipe_swiglu.get_bind_group_layout(0);
        let scale_layout = pipe_vec_add_scaled.get_bind_group_layout(0);

        let bg_add_xb2 = make_3_bg(&device, &vec_layout, &u_add_dim, &buf_x, &buf_xb2);
        let bg_swiglu = make_3_bg(&device, &swiglu_layout, &u_swiglu, &buf_hb, &buf_hb2);

        let topk_layout = pipe_moe_topk.get_bind_group_layout(0);
        let u_topk = make_u32_uniform(
            &device,
            &[
                n_experts as u32,
                n_experts_used as u32,
                if normalize_expert_weights { 1 } else { 0 },
                0,
            ],
        );
        let bg_moe_topk = make_4_bg(
            &device,
            &topk_layout,
            &u_topk,
            &buf_router_out,
            &buf_topk_ids,
            &buf_topk_weights,
        );

        let scale_topk_layout = pipe_vec_add_topk.get_bind_group_layout(0);
        let mut bg_scales_topk = Vec::with_capacity(n_experts_used);
        for k_idx in 0..n_experts_used {
            let us = make_u32_uniform(
                &device,
                &[dim as u32, 0, if k_idx == 0 { 1 } else { 0 }, k_idx as u32],
            );
            bg_scales_topk.push(make_4_bg(
                &device,
                &scale_topk_layout,
                &us,
                &buf_xb2,
                &buf_exp_out,
                &buf_topk_weights,
            ));
        }

        let mut u_scales = Vec::with_capacity(n_experts_used);
        let mut bg_scales = Vec::with_capacity(n_experts_used);
        for _ in 0..n_experts_used {
            let us = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("u_scale"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bgs = make_3_bg(&device, &scale_layout, &us, &buf_xb2, &buf_exp_out);
            u_scales.push(us);
            bg_scales.push(bgs);
        }

        // 2. Upload all 16 layers' Attention + QK-Norm + Router + KV Cache into VRAM.
        let mut fixed_vram_bytes = 0usize;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        // Packed f16 GPU KV cache (2 bytes/elem -> 2x longer context in same VRAM!)
        let bytes_per_pos = cfg.n_layers * kv_dim * 2 * 2;
        let max_kv_seq = (220 * 1024 * 1024 / bytes_per_pos.max(1))
            .clamp(256, cfg.max_seq_len)
            .min(3072);
        let kv_u32s = (max_kv_seq * kv_dim) / 2;

        for l in 0..cfg.n_layers {
            let norms = &model.layer_norms[l];
            let (wq_b, wq_t, wk_b, wk_t, wv_b, wv_t, wo_b, wo_t, rt_b, rt_t) =
                model.moe_layer_raw(l);

            let b_anorm = upload_f32(&device, &norms.attn_norm, &mut fixed_vram_bytes);
            let b_fnorm = upload_f32(&device, &norms.ffn_norm, &mut fixed_vram_bytes);
            let b_wq = upload_quant_matrix(&device, wq_b, wq_t, &mut fixed_vram_bytes)?;
            let b_wk = upload_quant_matrix(&device, wk_b, wk_t, &mut fixed_vram_bytes)?;
            let b_wv = upload_quant_matrix(&device, wv_b, wv_t, &mut fixed_vram_bytes)?;
            let b_wo = upload_quant_matrix(&device, wo_b, wo_t, &mut fixed_vram_bytes)?;
            let b_rt = upload_quant_matrix(&device, rt_b, rt_t, &mut fixed_vram_bytes)?;

            let has_qn = norms.q_norm.is_some();
            let has_kn = norms.k_norm.is_some();
            let qk_norm_per_head = norms
                .q_norm
                .as_ref()
                .map(|qn| qn.len() == head_dim)
                .unwrap_or(false);

            let bg_q_norm = norms.q_norm.as_ref().map(|qn| {
                let b_qn = upload_f32(&device, qn, &mut fixed_vram_bytes);
                if qk_norm_per_head {
                    make_4_bg(&device, &norm_head_layout, &u_norm_head, &buf_q_raw, &b_qn, &buf_q)
                } else {
                    make_4_bg(&device, &norm_layout, &u_norm, &buf_q_raw, &b_qn, &buf_q)
                }
            });
            let bg_k_norm = norms.k_norm.as_ref().map(|kn| {
                let b_kn = upload_f32(&device, kn, &mut fixed_vram_bytes);
                if qk_norm_per_head {
                    make_4_bg(&device, &norm_head_layout, &u_norm_head, &buf_k_raw, &b_kn, &buf_k)
                } else {
                    make_4_bg(&device, &norm_layout, &u_norm, &buf_k_raw, &b_kn, &buf_k)
                }
            });

            let b_k_cache = make_f32_buf("moe_k_cache_f16", kv_u32s);
            let b_v_cache = make_f32_buf("moe_v_cache_f16", kv_u32s);
            fixed_vram_bytes += kv_u32s * 4 * 2;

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

            let bg_gqa_attn = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &attn_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: u_attn_cfg.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: u_pos.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: buf_q.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: b_k_cache.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: b_v_cache.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: buf_attn_out.as_entire_binding() },
                ],
            });

            let wk_layout = match wk_t {
                GgmlType::Q8_0 => &q8_0_layout,
                _ => &q4_0_layout,
            };

            layers.push(GpuMoeLayer {
                bg_attn_norm: make_4_bg(&device, &norm_layout, &u_norm, &buf_x, &b_anorm, &buf_xb),
                bg_wq: make_4_bg(
                    &device,
                    &q4_0_layout,
                    &u_mv_dim_q,
                    &buf_xb,
                    &b_wq,
                    if has_qn { &buf_q_raw } else { &buf_q },
                ),
                bg_wk: make_4_bg(
                    &device,
                    wk_layout,
                    &u_mv_dim_kv,
                    &buf_xb,
                    &b_wk,
                    if has_kn { &buf_k_raw } else { &buf_k },
                ),
                wk_dtype: wk_t,
                bg_wv: make_4_bg(&device, &q4_0_layout, &u_mv_dim_kv, &buf_xb, &b_wv, &buf_v),
                bg_q_norm,
                bg_k_norm,
                qk_norm_per_head,
                bg_rope_kv,
                bg_gqa_attn,
                bg_wo: make_4_bg(&device, &q4_0_layout, &u_mv_q_dim, &buf_attn_out, &b_wo, &buf_xb2),
                bg_ffn_norm: make_4_bg(&device, &norm_layout, &u_norm, &buf_x, &b_fnorm, &buf_xb),
                bg_router: make_4_bg(
                    &device,
                    &f32_layout,
                    &u_mv_dim_exp,
                    &buf_xb,
                    &b_rt,
                    &buf_router_out,
                ),
            });
        }

        // 3. Upload Output Classifier Head (`Q6_K`!) directly to GTX 1060 VRAM!
        let mut buf_logits = None;
        let mut stage_logits = None;
        let mut bg_out_norm = None;
        let mut bg_out_proj = None;
        let mut has_gpu_output_head = false;

        if model.output.dtype == GgmlType::Q6_K {
            let bl = make_f32_buf("moe_logits", vocab_size);
            let sl = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("moe_stage_logits"),
                size: (vocab_size * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let u_mv_out = make_mv_uniform(&device, dim, vocab_size, 16);
            let b_onorm = upload_f32(&device, &model.output_norm, &mut fixed_vram_bytes);
            let b_out = upload_q6_k_soa(&device, model.output.bytes, &mut fixed_vram_bytes);

            bg_out_norm = Some(make_4_bg(&device, &norm_layout, &u_norm, &buf_x, &b_onorm, &buf_xb));
            bg_out_proj = Some(make_4_bg(&device, &q6_k_layout, &u_mv_out, &buf_xb, &b_out, &bl));
            buf_logits = Some(bl);
            stage_logits = Some(sl);
            has_gpu_output_head = true;
        }

        // 4. Pre-allocate Tier 1 VRAM Expert Slot Pool + Tier 2 RAM Cache budget!
        // When `vram_cache_mb` is `None` ("auto"), query free GPU VRAM and leave
        // ~650 MB WDDM safety headroom so Windows never spills buffers to Shared RAM.
        let effective_vram_mb = match vram_cache_mb {
            Some(mb) => mb,
            None => detect_safe_vram_cache_mb(fixed_vram_bytes),
        };

        let gate_dtype = gguf.tensors["blk.0.ffn_gate_exps.weight"].dtype;
        let up_dtype = gguf.tensors["blk.0.ffn_up_exps.weight"].dtype;

        let gate_vram_bytes = soa_packed_bytes(dim * hidden_dim, gate_dtype);
        let up_vram_bytes = soa_packed_bytes(dim * hidden_dim, up_dtype);
        let down_vram_bytes = soa_packed_bytes(hidden_dim * dim, GgmlType::Q4_1);
        let slot_bytes = gate_vram_bytes + up_vram_bytes + down_vram_bytes;

        let total_experts_in_model = cfg.n_layers * n_experts;
        let vram_budget_bytes = effective_vram_mb * 1024 * 1024;
        // Compute exact VRAM needed if all experts are uploaded statically per-layer
        // (avoids worst-case Q4_1 over-allocation on Q4_0 layers so full-VRAM models
        // like OLMoE automatically trigger the 1-submit fast path!).
        let exact_static_vram_bytes: usize = (0..cfg.n_layers)
            .map(|l| {
                let g_dt = gguf.tensors[&format!("blk.{}.ffn_gate_exps.weight", l)].dtype;
                let u_dt = gguf.tensors[&format!("blk.{}.ffn_up_exps.weight", l)].dtype;
                let d_dt = gguf.tensors[&format!("blk.{}.ffn_down_exps.weight", l)].dtype;
                n_experts
                    * (soa_packed_bytes(dim * hidden_dim, g_dt)
                        + soa_packed_bytes(dim * hidden_dim, u_dt)
                        + soa_packed_bytes(hidden_dim * dim, d_dt))
            })
            .sum();
        let is_static_full_vram = exact_static_vram_bytes <= vram_budget_bytes;
        let requested_vram_slots = vram_budget_bytes / slot_bytes;
        let max_vram_experts = if is_static_full_vram {
            total_experts_in_model
        } else {
            requested_vram_slots.clamp(n_experts_used, total_experts_in_model)
        };
        let max_ram_experts = ((ram_cache_mb * 1024 * 1024) / slot_bytes).min(total_experts_in_model);

        let layout_for = |dt: GgmlType| match dt {
            GgmlType::Q4_0 => &q4_0_layout,
            GgmlType::Q4_1 => &q4_1_layout,
            other => panic!("Unsupported GPU MoE expert dtype: {:?}", other),
        };

        // When ALL experts fit in the VRAM budget -> Static Full-VRAM GPU Top-K Fast Path!
        // Runs ALL layers + ALL Top-K experts + Output Head in 1 SINGLE GPU submit per token!
        let mut static_layers = Vec::new();
        let mut slots = Vec::new();
        let mut cache_vram_bytes = 0usize;

        if is_static_full_vram {
            let l_q4_0_exp = pipe_q4_0_exp.get_bind_group_layout(0);
            let l_q4_1_exp = pipe_q4_1_exp.get_bind_group_layout(0);
            let l_fused_gu_q4_0 = pipe_moe_gate_up_q4_0.get_bind_group_layout(0);
            let l_fused_down_q4_0 = pipe_moe_down_q4_0.get_bind_group_layout(0);
            let l_fused_down_q4_1 = pipe_moe_down_q4_1.get_bind_group_layout(0);
            let exp_layout_for = |dt: GgmlType| match dt {
                GgmlType::Q4_0 => &l_q4_0_exp,
                GgmlType::Q4_1 => &l_q4_1_exp,
                other => panic!("Unsupported static GPU MoE dtype: {:?}", other),
            };
            let buf_hb_all = make_f32_buf("hb_all", n_experts_used * hidden_dim);
            let u_fused_gu = make_u32_uniform(
                &device,
                &[dim as u32, hidden_dim as u32, (dim / 32) as u32, n_experts_used as u32],
            );
            let u_fused_down = make_u32_uniform(
                &device,
                &[hidden_dim as u32, dim as u32, (hidden_dim / 32) as u32, n_experts_used as u32],
            );
            let mut u_gate_k = Vec::with_capacity(n_experts_used);
            let mut u_down_k = Vec::with_capacity(n_experts_used);
            for k_idx in 0..n_experts_used {
                u_gate_k.push(make_u32_uniform(
                    &device,
                    &[dim as u32, hidden_dim as u32, (dim / 32) as u32, k_idx as u32],
                ));
                u_down_k.push(make_u32_uniform(
                    &device,
                    &[hidden_dim as u32, dim as u32, (hidden_dim / 32) as u32, k_idx as u32],
                ));
            }

            let mut scratch = Vec::new();
            for l in 0..cfg.n_layers {
                let mut upload_all_exps = |suffix: &str, acc: &mut usize| -> Result<(wgpu::Buffer, GgmlType), String> {
                    let (info, all_raw) = gguf.tensor_bytes(&format!("blk.{l}.{suffix}"))?;
                    let stride = all_raw.len() / n_experts;
                    let mut concat: Vec<u32> = Vec::new();
                    for e in 0..n_experts {
                        pack_quant_into(&all_raw[e * stride..(e + 1) * stride], info.dtype, &mut scratch);
                        concat.extend_from_slice(&scratch);
                    }
                    let bytes = u32_as_bytes(&concat);
                    *acc += bytes.len();
                    let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("static_moe_exps"),
                        contents: bytes,
                        usage: wgpu::BufferUsages::STORAGE,
                    });
                    Ok((buf, info.dtype))
                };

                let (b_g, dt_g) = upload_all_exps("ffn_gate_exps.weight", &mut cache_vram_bytes)?;
                let (b_u, dt_u) = upload_all_exps("ffn_up_exps.weight", &mut cache_vram_bytes)?;
                let (b_d, dt_d) = upload_all_exps("ffn_down_exps.weight", &mut cache_vram_bytes)?;

                let bg_fused_gate_up = if dt_g == GgmlType::Q4_0 && dt_u == GgmlType::Q4_0 {
                    Some(make_6_bg(
                        &device,
                        &l_fused_gu_q4_0,
                        &u_fused_gu,
                        &buf_xb,
                        &b_g,
                        &b_u,
                        &buf_topk_ids,
                        &buf_hb_all,
                    ))
                } else {
                    None
                };
                let down_fused_layout = match dt_d {
                    GgmlType::Q4_0 => &l_fused_down_q4_0,
                    GgmlType::Q4_1 => &l_fused_down_q4_1,
                    other => panic!("Unsupported static down dtype: {:?}", other),
                };
                let bg_fused_down = make_6_bg(
                    &device,
                    down_fused_layout,
                    &u_fused_down,
                    &buf_hb_all,
                    &b_d,
                    &buf_x,
                    &buf_topk_ids,
                    &buf_topk_weights,
                );

                let mut bg_gate = Vec::with_capacity(n_experts_used);
                let mut bg_up = Vec::with_capacity(n_experts_used);
                let mut bg_down = Vec::with_capacity(n_experts_used);
                if bg_fused_gate_up.is_none() {
                    for k_idx in 0..n_experts_used {
                        bg_gate.push(make_5_bg(&device, exp_layout_for(dt_g), &u_gate_k[k_idx], &buf_xb, &b_g, &buf_hb, &buf_topk_ids));
                        bg_up.push(make_5_bg(&device, exp_layout_for(dt_u), &u_gate_k[k_idx], &buf_xb, &b_u, &buf_hb2, &buf_topk_ids));
                        bg_down.push(make_5_bg(&device, exp_layout_for(dt_d), &u_down_k[k_idx], &buf_hb, &b_d, &buf_exp_out, &buf_topk_ids));
                    }
                }
                static_layers.push(StaticMoeLayer {
                    bg_gate,
                    bg_up,
                    bg_down,
                    bg_fused_gate_up,
                    bg_fused_down,
                    down_dtype: dt_d,
                });
            }
        } else {
            let l_slot_gu_q4_0 = pipe_slot_gu_q4_0.get_bind_group_layout(0);
            slots.reserve(max_vram_experts);
            for _ in 0..max_vram_experts {
                let make_slot_buf = |sz: usize| {
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("vram_expert_slot"),
                        size: sz as u64,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    })
                };
                let buf_gate = make_slot_buf(gate_vram_bytes);
                let buf_up = make_slot_buf(up_vram_bytes);
                let buf_down = make_slot_buf(down_vram_bytes);

                let bg_gate = make_4_bg(&device, layout_for(gate_dtype), &u_mv_dim_hid, &buf_xb, &buf_gate, &buf_hb);
                let bg_up = make_4_bg(&device, layout_for(up_dtype), &u_mv_dim_hid, &buf_xb, &buf_up, &buf_hb2);
                let bg_fused_gu_q4_0 = if gate_dtype == GgmlType::Q4_0 && up_dtype == GgmlType::Q4_0 {
                    Some(make_5_bg(&device, &l_slot_gu_q4_0, &u_mv_dim_hid, &buf_xb, &buf_gate, &buf_up, &buf_hb))
                } else {
                    None
                };
                let bg_down_q4_0 = make_4_bg(&device, &q4_0_layout, &u_mv_hid_dim, &buf_hb, &buf_down, &buf_exp_out);
                let bg_down_q4_1 = make_4_bg(&device, &q4_1_layout, &u_mv_hid_dim, &buf_hb, &buf_down, &buf_exp_out);

                slots.push(VramExpertSlot {
                    buf_gate,
                    buf_up,
                    buf_down,
                    bg_gate,
                    bg_up,
                    bg_fused_gu_q4_0,
                    bg_down_q4_0,
                    bg_down_q4_1,
                    down_dtype: GgmlType::Q4_1,
                    owner: None,
                    last_used: 0,
                });
            }
            cache_vram_bytes = max_vram_experts * slot_bytes;
        }

        // 5. Spawn Tier 3 async NVMe background loader + optional .ssdexp 1-read pack.
        let nvme_loader = ExpertCache::new(
            model_path,
            gguf,
            cfg.n_layers,
            n_experts,
            0,
            direct_io,
            CachePolicy::Lru,
        )?;
        let packed_loader = match expert_pack_path {
            Some(p) => Some(AsyncPackedExpertLoader::open(p, direct_io)?),
            None => None,
        };
        let using_ssd_pack = packed_loader.is_some();
        let ssd_pack_drives = packed_loader.as_ref().map(|p| p.num_drives()).unwrap_or(0);

        Ok(Self {
            adapter_name,
            backend_name,
            fixed_vram_bytes,
            cache_vram_bytes,
            max_vram_experts,
            max_ram_experts,
            total_experts_in_model,
            has_gpu_output_head,
            max_kv_seq,
            is_static_full_vram,
            device,
            queue,
            pipe_q4_0,
            pipe_q4_1,
            pipe_q4_0_exp,
            pipe_q4_1_exp,
            pipe_q8_0,
            pipe_q6_k,
            pipe_f32,
            pipe_rmsnorm,
            pipe_rmsnorm_per_head,
            pipe_rope_neox,
            pipe_gqa_attn,
            pipe_swiglu,
            pipe_vec_add,
            pipe_vec_add_scaled,
            pipe_moe_topk,
            pipe_vec_add_topk,
            pipe_moe_gate_up_q4_0,
            pipe_moe_down_q4_0,
            pipe_moe_down_q4_1,
            pipe_slot_gu_q4_0,
            buf_x,
            buf_xb,
            buf_xb2,
            buf_prefill_x,
            buf_prefill_xb,
            u_pos,
            buf_router_out,
            buf_logits,
            stage_router,
            stage_prefill_router,
            stage_x,
            stage_logits,
            bg_add_xb2,
            bg_swiglu,
            bg_moe_topk,
            bg_scales_topk,
            bg_out_norm,
            bg_out_proj,
            u_scales,
            bg_scales,
            layers,
            static_layers,
            slots,
            key_to_slot: HashMap::with_capacity(max_vram_experts),
            ram_cache: HashMap::with_capacity(max_ram_experts),
            freq: vec![0u32; total_experts_in_model],
            tick: 0,
            nvme_loader,
            packed_loader,
            using_ssd_pack,
            ssd_pack_drives,
            dim,
            q_dim,
            kv_dim,
            hidden_dim,
            n_heads,
            n_kv_heads,
            n_experts,
            n_experts_used,
            normalize_expert_weights,
            vocab_size,
            gate_dtype,
            up_dtype,
        })
    }

    /// Layer-by-Layer Expert-Grouped MoE Prefill for 3-Tier Dynamic Models (Qwen3-30B-A3B!).
    ///
    /// Processes `batch_size` (up to `MAX_MOE_PREFILL = 16`) prompt tokens **layer by layer**:
    /// 1. Runs Attention + KV write + Router for all `batch_size` tokens at Layer `l`
    ///    with ONE single GPU->CPU router readback per layer (instead of `B` readbacks!).
    /// 2. Groups all `(token, weight)` pairs by unique `expert_id` at Layer `l`.
    /// 3. Loads each unique expert **AT MOST ONCE** (queuing all NVMe misses in ONE burst
    ///    while GPU crunches all VRAM/RAM hits!) and applies it to EVERY prompt token in the
    ///    batch that selected it — eliminating cross-layer VRAM thrashing and cutting prefill
    ///    NVMe/PCIe traffic by 2-3x!
    pub fn prefill_batch_dynamic(
        &mut self,
        x_batch: &[f32],
        start_pos: usize,
        batch_size: usize,
        stats: &mut MoeStats,
    ) {
        debug_assert!(batch_size >= 1 && batch_size <= MAX_MOE_PREFILL);
        debug_assert_eq!(x_batch.len(), batch_size * self.dim);

        let dim_bytes = (self.dim * 4) as u64;
        let router_bytes = (self.n_experts * 4) as u64;
        let dim_groups = ((self.dim + 255) / 256) as u32;
        let hid_groups = ((self.hidden_dim + 255) / 256) as u32;
        let rope_groups = (((self.q_dim / 2) + 255) / 256) as u32;

        // Upload all `batch_size` token embeddings into `buf_prefill_x[0..batch_size]`
        self.queue.write_buffer(&self.buf_prefill_x, 0, f32_as_bytes(x_batch));
        let mut all_router_logits = vec![0.0f32; batch_size * self.n_experts];

        for l in 0..self.layers.len() {
            // --- Step A: Run Attention + KV Cache Write + Router for all B tokens at Layer `l` ---
            for t in 0..batch_size {
                let tok_off = (t as u64) * dim_bytes;
                let r_off = (t as u64) * router_bytes;
                self.queue.write_buffer(
                    &self.u_pos,
                    0,
                    u32_as_bytes(&[(start_pos + t) as u32, 0, 0, 0]),
                );

                let mut enc = self.device.create_command_encoder(&Default::default());
                enc.copy_buffer_to_buffer(&self.buf_prefill_x, tok_off, &self.buf_x, 0, dim_bytes);
                {
                    let layer = &self.layers[l];
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&self.pipe_rmsnorm);
                    pass.set_bind_group(0, &layer.bg_attn_norm, &[]);
                    pass.dispatch_workgroups(1, 1, 1);

                    pass.set_pipeline(&self.pipe_q4_0);
                    pass.set_bind_group(0, &layer.bg_wq, &[]);
                    pass.dispatch_workgroups(self.q_dim as u32, 1, 1);

                    if layer.wk_dtype == GgmlType::Q8_0 {
                        pass.set_pipeline(&self.pipe_q8_0);
                    } else {
                        pass.set_pipeline(&self.pipe_q4_0);
                    }
                    pass.set_bind_group(0, &layer.bg_wk, &[]);
                    pass.dispatch_workgroups(self.kv_dim as u32, 1, 1);

                    pass.set_pipeline(&self.pipe_q4_0);
                    pass.set_bind_group(0, &layer.bg_wv, &[]);
                    pass.dispatch_workgroups(self.kv_dim as u32, 1, 1);

                    if let Some(ref bq) = layer.bg_q_norm {
                        if layer.qk_norm_per_head {
                            pass.set_pipeline(&self.pipe_rmsnorm_per_head);
                            pass.set_bind_group(0, bq, &[]);
                            pass.dispatch_workgroups(self.n_heads as u32, 1, 1);
                        } else {
                            pass.set_pipeline(&self.pipe_rmsnorm);
                            pass.set_bind_group(0, bq, &[]);
                            pass.dispatch_workgroups(1, 1, 1);
                        }
                    }
                    if let Some(ref bk) = layer.bg_k_norm {
                        if layer.qk_norm_per_head {
                            pass.set_pipeline(&self.pipe_rmsnorm_per_head);
                            pass.set_bind_group(0, bk, &[]);
                            pass.dispatch_workgroups(self.n_kv_heads as u32, 1, 1);
                        } else {
                            pass.set_pipeline(&self.pipe_rmsnorm);
                            pass.set_bind_group(0, bk, &[]);
                            pass.dispatch_workgroups(1, 1, 1);
                        }
                    }

                    pass.set_pipeline(&self.pipe_rope_neox);
                    pass.set_bind_group(0, &layer.bg_rope_kv, &[]);
                    pass.dispatch_workgroups(rope_groups, 1, 1);

                    pass.set_pipeline(&self.pipe_gqa_attn);
                    pass.set_bind_group(0, &layer.bg_gqa_attn, &[]);
                    pass.dispatch_workgroups(self.n_heads as u32, 1, 1);

                    pass.set_pipeline(&self.pipe_q4_0);
                    pass.set_bind_group(0, &layer.bg_wo, &[]);
                    pass.dispatch_workgroups(self.dim as u32, 1, 1);

                    pass.set_pipeline(&self.pipe_vec_add);
                    pass.set_bind_group(0, &self.bg_add_xb2, &[]);
                    pass.dispatch_workgroups(dim_groups, 1, 1);

                    pass.set_pipeline(&self.pipe_rmsnorm);
                    pass.set_bind_group(0, &layer.bg_ffn_norm, &[]);
                    pass.dispatch_workgroups(1, 1, 1);

                    pass.set_pipeline(&self.pipe_f32);
                    pass.set_bind_group(0, &layer.bg_router, &[]);
                    pass.dispatch_workgroups(self.n_experts as u32, 1, 1);
                }
                // Save post-attn residual `x[t]`, normalized FFN input `xb[t]`, and router logits!
                enc.copy_buffer_to_buffer(&self.buf_x, 0, &self.buf_prefill_x, tok_off, dim_bytes);
                enc.copy_buffer_to_buffer(&self.buf_xb, 0, &self.buf_prefill_xb, tok_off, dim_bytes);
                enc.copy_buffer_to_buffer(&self.buf_router_out, 0, &self.stage_prefill_router, r_off, router_bytes);
                self.queue.submit(Some(enc.finish()));
            }

            // ONE single GPU->CPU readback for ALL `batch_size` tokens' router logits!
            readback_staging(&self.device, &self.stage_prefill_router, |bytes| {
                let src = bytes_as_f32(bytes);
                all_router_logits.copy_from_slice(&src[..batch_size * self.n_experts]);
            });

            // --- Step B: Group all (token_idx, weight) pairs by unique expert_id at Layer `l` ---
            let mut grouped: HashMap<usize, Vec<(usize, f32)>> = HashMap::new();
            for t in 0..batch_size {
                let r_slice = &mut all_router_logits[t * self.n_experts..(t + 1) * self.n_experts];
                let mut top_k = select_top_k_experts(r_slice, self.n_experts_used);
                if self.normalize_expert_weights {
                    let wsum: f32 = top_k.iter().map(|&(_, w)| w).sum();
                    if wsum > 0.0 {
                        for item in &mut top_k {
                            item.1 /= wsum;
                        }
                    }
                }
                for (exp_id, weight) in top_k {
                    grouped.entry(exp_id).or_default().push((t, weight));
                }
            }

            // --- Step C: Partition unique experts into Tier 1 VRAM, Tier 2 RAM, Tier 3 NVMe ---
            let mut vram_hits: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
            let mut ram_hits: Vec<(ExpertKey, Vec<(usize, f32)>)> = Vec::new();
            let mut nvme_map: HashMap<ExpertKey, Vec<(usize, f32)>> = HashMap::new();

            for (exp_id, tok_list) in grouped {
                let key = ExpertKey { layer: l, expert: exp_id };
                let fidx = l * self.n_experts + exp_id;
                self.freq[fidx] = self.freq[fidx].saturating_add(tok_list.len() as u32);

                if let Some(&slot_idx) = self.key_to_slot.get(&key) {
                    self.tick += 1;
                    self.slots[slot_idx].last_used = self.tick;
                    stats.total_expert_lookups += tok_list.len() as u64;
                    stats.cache_hits += tok_list.len() as u64;
                    stats.bytes_saved_by_cache += (self.nvme_loader.expert_bytes * tok_list.len()) as u64;
                    vram_hits.push((slot_idx, tok_list));
                } else if self.ram_cache.contains_key(&key) {
                    ram_hits.push((key, tok_list));
                } else {
                    // Queue ALL cold experts for Layer `l` to the background NVMe thread in ONE burst!
                    if let Some(ref pl) = self.packed_loader {
                        pl.enqueue(key, 1.0);
                    } else {
                        self.nvme_loader.enqueue_miss(key, 1.0);
                    }
                    nvme_map.insert(key, tok_list);
                }
            }
            let n_nvme_misses = nvme_map.len();

            // Helper: apply one ready VRAM expert slot to ALL prompt tokens that selected it!
            let apply_slot_to_tokens = |engine: &GpuMoeEngine, slot_idx: usize, tok_list: &[(usize, f32)]| {
                for &(t, weight) in tok_list {
                    let tok_off = (t as u64) * dim_bytes;
                    engine.queue.write_buffer(
                        &engine.u_scales[0],
                        0,
                        u32_as_bytes(&[engine.dim as u32, weight.to_bits(), 0u32, 0u32]),
                    );
                    let mut enc = engine.device.create_command_encoder(&Default::default());
                    enc.copy_buffer_to_buffer(&engine.buf_prefill_xb, tok_off, &engine.buf_xb, 0, dim_bytes);
                    enc.copy_buffer_to_buffer(&engine.buf_prefill_x, tok_off, &engine.buf_xb2, 0, dim_bytes);
                    {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        engine.encode_expert_pass(&mut pass, slot_idx, 0, hid_groups, dim_groups);
                    }
                    enc.copy_buffer_to_buffer(&engine.buf_xb2, 0, &engine.buf_prefill_x, tok_off, dim_bytes);
                    engine.queue.submit(Some(enc.finish()));
                }
            };

            // 1. Run ALL Tier 1 VRAM hits immediately (overlapping with background NVMe reads!)
            for (slot_idx, tok_list) in &vram_hits {
                apply_slot_to_tokens(self, *slot_idx, tok_list);
            }

            // 2. Promote Tier 2 RAM hits -> VRAM and apply to ALL their tokens!
            // (vram_hits already ran above, so no active slot is overwritten)
            for (key, tok_list) in ram_hits {
                let t_up = Instant::now();
                let slot_idx = self.alloc_vram_slot(key, &[], stats);
                self.tick += 1;
                if let Some(re) = self.ram_cache.get_mut(&key) {
                    re.last_used = self.tick;
                    self.slots[slot_idx].down_dtype = re.down_dtype;
                    self.queue.write_buffer(&self.slots[slot_idx].buf_gate, 0, u32_as_bytes(&re.gate));
                    self.queue.write_buffer(&self.slots[slot_idx].buf_up, 0, u32_as_bytes(&re.up));
                    self.queue.write_buffer(&self.slots[slot_idx].buf_down, 0, u32_as_bytes(&re.down));
                }
                stats.total_expert_lookups += tok_list.len() as u64;
                stats.ram_cache_hits += tok_list.len() as u64;
                stats.bytes_saved_by_cache += (self.nvme_loader.expert_bytes * tok_list.len()) as u64;
                stats.total_expert_compute_secs += t_up.elapsed().as_secs_f64();
                apply_slot_to_tokens(self, slot_idx, &tok_list);
            }

            // 3. Receive each Tier 3 NVMe miss ONCE and apply to ALL tokens that selected it!
            for _ in 0..n_nvme_misses {
                let (key, slot_idx) = if let Some(ref pl) = self.packed_loader {
                    let (msg, wait_secs) = pl.recv();
                    stats.total_expert_lookups += 1;
                    stats.cache_misses += 1;
                    stats.bytes_read_from_ssd += msg.bytes_read as u64;
                    stats.total_ssd_io_secs += msg.io_secs;
                    stats.total_cpu_wait_secs += wait_secs;

                    let t_up = Instant::now();
                    let sidx = self.alloc_vram_slot(msg.key, &[], stats);
                    self.upload_soa_and_cache_in_ram(
                        msg.key,
                        sidx,
                        msg.gate,
                        msg.up,
                        msg.down,
                        msg.down_dtype,
                    );
                    stats.total_expert_compute_secs += t_up.elapsed().as_secs_f64();
                    (msg.key, sidx)
                } else {
                    let (key, _w, exp) = self.nvme_loader.recv_miss(stats);
                    let t_up = Instant::now();
                    let sidx = self.alloc_vram_slot(key, &[], stats);
                    self.upload_and_cache_in_ram(key, sidx, &exp);
                    stats.total_expert_compute_secs += t_up.elapsed().as_secs_f64();
                    (key, sidx)
                };
                if let Some(tok_list) = nvme_map.remove(&key) {
                    apply_slot_to_tokens(self, slot_idx, &tok_list);
                }
            }
        }
    }

    /// Runs ALL 16 MoE layers (and the GPU `Q6_K` output head if resident!)
    /// across all 3 memory tiers: **Tier 1 VRAM → Tier 2 RAM → Tier 3 NVMe**.
    ///
    /// Returns `true` if `logits_out` was computed on GPU, `false` if `x_out`
    /// was downloaded for CPU output head.
    pub fn forward_all_layers(
        &mut self,
        x_in: &[f32],
        pos: usize,
        need_logits: bool,
        x_out: &mut [f32],
        logits_out: &mut [f32],
        router_buf: &mut [f32],
        stats: &mut MoeStats,
    ) -> bool {
        self.queue.write_buffer(&self.buf_x, 0, f32_as_bytes(x_in));
        self.queue
            .write_buffer(&self.u_pos, 0, u32_as_bytes(&[pos as u32, 0, 0, 0]));

        let rope_groups = (((self.q_dim / 2) + 255) / 256) as u32;
        let dim_groups = ((self.dim + 255) / 256) as u32;
        let hid_groups = ((self.hidden_dim + 255) / 256) as u32;

        // --- FAST PATH: Static Full-VRAM GPU Top-K MoE (1 SINGLE SUBMIT PER TOKEN!) ---
        if self.is_static_full_vram {
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                for (l, layer) in self.layers.iter().enumerate() {
                    pass.set_pipeline(&self.pipe_rmsnorm);
                    pass.set_bind_group(0, &layer.bg_attn_norm, &[]);
                    pass.dispatch_workgroups(1, 1, 1);

                    pass.set_pipeline(&self.pipe_q4_0);
                    pass.set_bind_group(0, &layer.bg_wq, &[]);
                    pass.dispatch_workgroups(self.q_dim as u32, 1, 1);

                    if layer.wk_dtype == GgmlType::Q8_0 {
                        pass.set_pipeline(&self.pipe_q8_0);
                    } else {
                        pass.set_pipeline(&self.pipe_q4_0);
                    }
                    pass.set_bind_group(0, &layer.bg_wk, &[]);
                    pass.dispatch_workgroups(self.kv_dim as u32, 1, 1);

                    pass.set_pipeline(&self.pipe_q4_0);
                    pass.set_bind_group(0, &layer.bg_wv, &[]);
                    pass.dispatch_workgroups(self.kv_dim as u32, 1, 1);

                    if let Some(ref bq) = layer.bg_q_norm {
                        if layer.qk_norm_per_head {
                            pass.set_pipeline(&self.pipe_rmsnorm_per_head);
                            pass.set_bind_group(0, bq, &[]);
                            pass.dispatch_workgroups(self.n_heads as u32, 1, 1);
                        } else {
                            pass.set_pipeline(&self.pipe_rmsnorm);
                            pass.set_bind_group(0, bq, &[]);
                            pass.dispatch_workgroups(1, 1, 1);
                        }
                    }
                    if let Some(ref bk) = layer.bg_k_norm {
                        if layer.qk_norm_per_head {
                            pass.set_pipeline(&self.pipe_rmsnorm_per_head);
                            pass.set_bind_group(0, bk, &[]);
                            pass.dispatch_workgroups(self.n_kv_heads as u32, 1, 1);
                        } else {
                            pass.set_pipeline(&self.pipe_rmsnorm);
                            pass.set_bind_group(0, bk, &[]);
                            pass.dispatch_workgroups(1, 1, 1);
                        }
                    }

                    pass.set_pipeline(&self.pipe_rope_neox);
                    pass.set_bind_group(0, &layer.bg_rope_kv, &[]);
                    pass.dispatch_workgroups(rope_groups, 1, 1);

                    pass.set_pipeline(&self.pipe_gqa_attn);
                    pass.set_bind_group(0, &layer.bg_gqa_attn, &[]);
                    pass.dispatch_workgroups(self.n_heads as u32, 1, 1);

                    pass.set_pipeline(&self.pipe_q4_0);
                    pass.set_bind_group(0, &layer.bg_wo, &[]);
                    pass.dispatch_workgroups(self.dim as u32, 1, 1);

                    pass.set_pipeline(&self.pipe_vec_add);
                    pass.set_bind_group(0, &self.bg_add_xb2, &[]);
                    pass.dispatch_workgroups(dim_groups, 1, 1);

                    pass.set_pipeline(&self.pipe_rmsnorm);
                    pass.set_bind_group(0, &layer.bg_ffn_norm, &[]);
                    pass.dispatch_workgroups(1, 1, 1);

                    // Router + GPU-side Top-K selection (ZERO CPU sync!)
                    pass.set_pipeline(&self.pipe_f32);
                    pass.set_bind_group(0, &layer.bg_router, &[]);
                    pass.dispatch_workgroups(self.n_experts as u32, 1, 1);

                    pass.set_pipeline(&self.pipe_moe_topk);
                    pass.set_bind_group(0, &self.bg_moe_topk, &[]);
                    pass.dispatch_workgroups(1, 1, 1);

                    // Dispatch ALL K active experts in just 2 FUSED GPU dispatches (20x fewer dispatches!)
                    let sl = &self.static_layers[l];
                    if let Some(ref bg_gu) = sl.bg_fused_gate_up {
                        pass.set_pipeline(&self.pipe_moe_gate_up_q4_0);
                        pass.set_bind_group(0, bg_gu, &[]);
                        pass.dispatch_workgroups(self.hidden_dim as u32, self.n_experts_used as u32, 1);

                        match sl.down_dtype {
                            GgmlType::Q4_0 => pass.set_pipeline(&self.pipe_moe_down_q4_0),
                            GgmlType::Q4_1 => pass.set_pipeline(&self.pipe_moe_down_q4_1),
                            other => panic!("Unsupported static down dtype: {:?}", other),
                        }
                        pass.set_bind_group(0, &sl.bg_fused_down, &[]);
                        pass.dispatch_workgroups(self.dim as u32, 1, 1);
                    } else {
                        let exp_pipe = |dt: GgmlType| match dt {
                            GgmlType::Q4_0 => &self.pipe_q4_0_exp,
                            GgmlType::Q4_1 => &self.pipe_q4_1_exp,
                            other => panic!("Unsupported static expert dtype: {:?}", other),
                        };
                        for k_idx in 0..self.n_experts_used {
                            pass.set_pipeline(exp_pipe(self.gate_dtype));
                            pass.set_bind_group(0, &sl.bg_gate[k_idx], &[]);
                            pass.dispatch_workgroups(self.hidden_dim as u32, 1, 1);

                            pass.set_pipeline(exp_pipe(self.up_dtype));
                            pass.set_bind_group(0, &sl.bg_up[k_idx], &[]);
                            pass.dispatch_workgroups(self.hidden_dim as u32, 1, 1);

                            pass.set_pipeline(&self.pipe_swiglu);
                            pass.set_bind_group(0, &self.bg_swiglu, &[]);
                            pass.dispatch_workgroups(hid_groups, 1, 1);

                            pass.set_pipeline(exp_pipe(sl.down_dtype));
                            pass.set_bind_group(0, &sl.bg_down[k_idx], &[]);
                            pass.dispatch_workgroups(self.dim as u32, 1, 1);

                            pass.set_pipeline(&self.pipe_vec_add_topk);
                            pass.set_bind_group(0, &self.bg_scales_topk[k_idx], &[]);
                            pass.dispatch_workgroups(dim_groups, 1, 1);
                        }

                        pass.set_pipeline(&self.pipe_vec_add);
                        pass.set_bind_group(0, &self.bg_add_xb2, &[]);
                        pass.dispatch_workgroups(dim_groups, 1, 1);
                    }
                }

                if need_logits && self.has_gpu_output_head {
                    pass.set_pipeline(&self.pipe_rmsnorm);
                    pass.set_bind_group(0, self.bg_out_norm.as_ref().unwrap(), &[]);
                    pass.dispatch_workgroups(1, 1, 1);

                    pass.set_pipeline(&self.pipe_q6_k);
                    pass.set_bind_group(0, self.bg_out_proj.as_ref().unwrap(), &[]);
                    let gx = self.vocab_size.min(32_768) as u32;
                    let gy = ((self.vocab_size + 32_767) / 32_768) as u32;
                    pass.dispatch_workgroups(gx, gy, 1);
                }
            }

            if !need_logits {
                self.queue.submit(Some(enc.finish()));
                return true;
            }
            if self.has_gpu_output_head {
                let bl = self.buf_logits.as_ref().unwrap();
                let sl = self.stage_logits.as_ref().unwrap();
                enc.copy_buffer_to_buffer(bl, 0, sl, 0, (self.vocab_size * 4) as u64);
                self.queue.submit(Some(enc.finish()));
                readback_staging(&self.device, sl, |bytes| {
                    logits_out.copy_from_slice(bytes_as_f32(bytes));
                });
                return true;
            }
            enc.copy_buffer_to_buffer(&self.buf_x, 0, &self.stage_x, 0, (self.dim * 4) as u64);
            self.queue.submit(Some(enc.finish()));
            readback_staging(&self.device, &self.stage_x, |bytes| {
                x_out.copy_from_slice(bytes_as_f32(bytes));
            });
            return false;
        }

        for l in 0..self.layers.len() {
            // --- Step A: Attention + Residual + FFN RMSNorm + Router on GPU ---
            {
                let layer = &self.layers[l];
                let mut enc = self.device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&self.pipe_rmsnorm);
                    pass.set_bind_group(0, &layer.bg_attn_norm, &[]);
                    pass.dispatch_workgroups(1, 1, 1);

                    pass.set_pipeline(&self.pipe_q4_0);
                    pass.set_bind_group(0, &layer.bg_wq, &[]);
                    pass.dispatch_workgroups(self.q_dim as u32, 1, 1);

                    if layer.wk_dtype == GgmlType::Q8_0 {
                        pass.set_pipeline(&self.pipe_q8_0);
                    } else {
                        pass.set_pipeline(&self.pipe_q4_0);
                    }
                    pass.set_bind_group(0, &layer.bg_wk, &[]);
                    pass.dispatch_workgroups(self.kv_dim as u32, 1, 1);

                    pass.set_pipeline(&self.pipe_q4_0);
                    pass.set_bind_group(0, &layer.bg_wv, &[]);
                    pass.dispatch_workgroups(self.kv_dim as u32, 1, 1);

                    if let Some(ref bq) = layer.bg_q_norm {
                        if layer.qk_norm_per_head {
                            pass.set_pipeline(&self.pipe_rmsnorm_per_head);
                            pass.set_bind_group(0, bq, &[]);
                            pass.dispatch_workgroups(self.n_heads as u32, 1, 1);
                        } else {
                            pass.set_pipeline(&self.pipe_rmsnorm);
                            pass.set_bind_group(0, bq, &[]);
                            pass.dispatch_workgroups(1, 1, 1);
                        }
                    }
                    if let Some(ref bk) = layer.bg_k_norm {
                        if layer.qk_norm_per_head {
                            pass.set_pipeline(&self.pipe_rmsnorm_per_head);
                            pass.set_bind_group(0, bk, &[]);
                            pass.dispatch_workgroups(self.n_kv_heads as u32, 1, 1);
                        } else {
                            pass.set_pipeline(&self.pipe_rmsnorm);
                            pass.set_bind_group(0, bk, &[]);
                            pass.dispatch_workgroups(1, 1, 1);
                        }
                    }

                    pass.set_pipeline(&self.pipe_rope_neox);
                    pass.set_bind_group(0, &layer.bg_rope_kv, &[]);
                    pass.dispatch_workgroups(rope_groups, 1, 1);

                    pass.set_pipeline(&self.pipe_gqa_attn);
                    pass.set_bind_group(0, &layer.bg_gqa_attn, &[]);
                    pass.dispatch_workgroups(self.n_heads as u32, 1, 1);

                    pass.set_pipeline(&self.pipe_q4_0);
                    pass.set_bind_group(0, &layer.bg_wo, &[]);
                    pass.dispatch_workgroups(self.dim as u32, 1, 1);

                    pass.set_pipeline(&self.pipe_vec_add);
                    pass.set_bind_group(0, &self.bg_add_xb2, &[]);
                    pass.dispatch_workgroups(dim_groups, 1, 1);

                    pass.set_pipeline(&self.pipe_rmsnorm);
                    pass.set_bind_group(0, &layer.bg_ffn_norm, &[]);
                    pass.dispatch_workgroups(1, 1, 1);

                    pass.set_pipeline(&self.pipe_f32);
                    pass.set_bind_group(0, &layer.bg_router, &[]);
                    pass.dispatch_workgroups(self.n_experts as u32, 1, 1);
                }
                enc.copy_buffer_to_buffer(
                    &self.buf_router_out,
                    0,
                    &self.stage_router,
                    0,
                    (self.n_experts * 4) as u64,
                );
                self.queue.submit(Some(enc.finish()));
            }

            readback_staging(&self.device, &self.stage_router, |bytes| {
                router_buf[..self.n_experts].copy_from_slice(bytes_as_f32(bytes));
            });

            // --- Step B: Partition Top-8 Experts across Tier 1 (VRAM), Tier 2 (RAM), Tier 3 (NVMe) ---
            let mut selected = select_top_k_experts(&mut router_buf[..self.n_experts], self.n_experts_used);
            if self.normalize_expert_weights {
                let sum: f32 = selected.iter().map(|&(_, w)| w).sum();
                if sum > 0.0 {
                    for (_, w) in selected.iter_mut() {
                        *w /= sum;
                    }
                }
            }

            let mut ready_slots: Vec<(usize, f32)> = Vec::with_capacity(self.n_experts_used);
            let mut ram_promote: Vec<(ExpertKey, f32)> = Vec::new();
            let mut n_nvme_misses = 0usize;

            for (expert_id, weight) in selected {
                let key = ExpertKey {
                    layer: l,
                    expert: expert_id,
                };
                let fidx = key.layer * self.n_experts + key.expert;
                self.freq[fidx] = self.freq[fidx].saturating_add(1);

                if let Some(&slot_idx) = self.key_to_slot.get(&key) {
                    self.tick += 1;
                    self.slots[slot_idx].last_used = self.tick;
                    if let Some(re) = self.ram_cache.get_mut(&key) {
                        re.last_used = self.tick;
                    }
                    stats.total_expert_lookups += 1;
                    stats.cache_hits += 1;
                    stats.bytes_saved_by_cache += self.nvme_loader.expert_bytes as u64;
                    ready_slots.push((slot_idx, weight));
                } else if self.ram_cache.contains_key(&key) {
                    ram_promote.push((key, weight));
                } else {
                    if let Some(ref pl) = self.packed_loader {
                        pl.enqueue(key, weight);
                    } else {
                        self.nvme_loader.enqueue_miss(key, weight);
                    }
                    n_nvme_misses += 1;
                }
            }

            // Promote Tier 2 RAM hits straight to VRAM slots — pinning all already-selected
            // `ready_slots` so LFU-LRU eviction NEVER overwrites an expert needed by this layer!
            for (key, weight) in ram_promote {
                let t_up = Instant::now();
                let pinned: Vec<usize> = ready_slots.iter().map(|&(s, _)| s).collect();
                let slot_idx = self.alloc_vram_slot(key, &pinned, stats);
                self.tick += 1;
                if let Some(re) = self.ram_cache.get_mut(&key) {
                    re.last_used = self.tick;
                    self.slots[slot_idx].down_dtype = re.down_dtype;
                    self.queue.write_buffer(&self.slots[slot_idx].buf_gate, 0, u32_as_bytes(&re.gate));
                    self.queue.write_buffer(&self.slots[slot_idx].buf_up, 0, u32_as_bytes(&re.up));
                    self.queue.write_buffer(&self.slots[slot_idx].buf_down, 0, u32_as_bytes(&re.down));
                }
                stats.total_expert_lookups += 1;
                stats.ram_cache_hits += 1;
                stats.bytes_saved_by_cache += self.nvme_loader.expert_bytes as u64;
                stats.total_expert_compute_secs += t_up.elapsed().as_secs_f64();
                ready_slots.push((slot_idx, weight));
            }

            // --- Step C: Dispatch ALL GPU Experts in ONE Submit (overlapping NVMe reads!) ---
            let mut dispatched = 0usize;
            if !ready_slots.is_empty() {
                for (i, &(_, weight)) in ready_slots.iter().enumerate() {
                    let zero_first = if i == 0 { 1u32 } else { 0u32 };
                    self.queue.write_buffer(
                        &self.u_scales[i],
                        0,
                        u32_as_bytes(&[self.dim as u32, weight.to_bits(), zero_first, 0]),
                    );
                }

                let mut enc = self.device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    for (i, &(slot_idx, _)) in ready_slots.iter().enumerate() {
                        self.encode_expert_pass(&mut pass, slot_idx, i, hid_groups, dim_groups);
                    }
                    if n_nvme_misses == 0 {
                        pass.set_pipeline(&self.pipe_vec_add);
                        pass.set_bind_group(0, &self.bg_add_xb2, &[]);
                        pass.dispatch_workgroups(dim_groups, 1, 1);
                    }
                }
                self.queue.submit(Some(enc.finish()));
                dispatched = ready_slots.len();
            }

            // --- Step D: Stream Tier 3 NVMe Misses (Async .ssdexp OR Async GGUF) -> VRAM + RAM ---
            if n_nvme_misses > 0 {
                for m in 0..n_nvme_misses {
                    let (key, weight, slot_idx) = if let Some(ref pl) = self.packed_loader {
                        let (msg, wait_secs) = pl.recv();
                        stats.total_expert_lookups += 1;
                        stats.cache_misses += 1;
                        stats.bytes_read_from_ssd += msg.bytes_read as u64;
                        stats.total_ssd_io_secs += msg.io_secs;
                        stats.total_cpu_wait_secs += wait_secs;

                        let t_up = Instant::now();
                        let sidx = self.alloc_vram_slot(msg.key, &[], stats);
                        self.upload_soa_and_cache_in_ram(
                            msg.key,
                            sidx,
                            msg.gate,
                            msg.up,
                            msg.down,
                            msg.down_dtype,
                        );
                        stats.total_expert_compute_secs += t_up.elapsed().as_secs_f64();
                        (msg.key, msg.weight, sidx)
                    } else {
                        let (key, weight, exp) = self.nvme_loader.recv_miss(stats);
                        let t_up = Instant::now();
                        let sidx = self.alloc_vram_slot(key, &[], stats);
                        self.upload_and_cache_in_ram(key, sidx, &exp);
                        stats.total_expert_compute_secs += t_up.elapsed().as_secs_f64();
                        (key, weight, sidx)
                    };
                    let _ = key;

                    let scale_slot = dispatched;
                    let zero_first = if dispatched == 0 { 1u32 } else { 0u32 };
                    self.queue.write_buffer(
                        &self.u_scales[scale_slot],
                        0,
                        u32_as_bytes(&[self.dim as u32, weight.to_bits(), zero_first, 0]),
                    );

                    let mut enc = self.device.create_command_encoder(&Default::default());
                    {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        self.encode_expert_pass(&mut pass, slot_idx, scale_slot, hid_groups, dim_groups);
                        if m + 1 == n_nvme_misses {
                            pass.set_pipeline(&self.pipe_vec_add);
                            pass.set_bind_group(0, &self.bg_add_xb2, &[]);
                            pass.dispatch_workgroups(dim_groups, 1, 1);
                        }
                    }
                    self.queue.submit(Some(enc.finish()));
                    dispatched += 1;
                }
            }
        }

        // --- Step E: Skip output head + readback during prompt prefill tokens 0..N-2! ---
        if !need_logits {
            return true;
        }
        if self.has_gpu_output_head {
            let bl = self.buf_logits.as_ref().unwrap();
            let sl = self.stage_logits.as_ref().unwrap();
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.pipe_rmsnorm);
                pass.set_bind_group(0, self.bg_out_norm.as_ref().unwrap(), &[]);
                pass.dispatch_workgroups(1, 1, 1);

                pass.set_pipeline(&self.pipe_q6_k);
                pass.set_bind_group(0, self.bg_out_proj.as_ref().unwrap(), &[]);
                // 2D workgroup dispatch supports vocabularies > 65,535 (e.g. Qwen3's 151,936!)
                let gx = self.vocab_size.min(32_768) as u32;
                let gy = ((self.vocab_size + 32_767) / 32_768) as u32;
                pass.dispatch_workgroups(gx, gy, 1);
            }
            enc.copy_buffer_to_buffer(bl, 0, sl, 0, (self.vocab_size * 4) as u64);
            self.queue.submit(Some(enc.finish()));

            readback_staging(&self.device, sl, |bytes| {
                logits_out.copy_from_slice(bytes_as_f32(bytes));
            });
            return true;
        }

        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.buf_x, 0, &self.stage_x, 0, (self.dim * 4) as u64);
        self.queue.submit(Some(enc.finish()));
        readback_staging(&self.device, &self.stage_x, |bytes| {
            x_out.copy_from_slice(bytes_as_f32(bytes));
        });
        false
    }

    fn encode_expert_pass<'a>(
        &'a self,
        pass: &mut wgpu::ComputePass<'a>,
        slot_idx: usize,
        scale_idx: usize,
        hid_groups: u32,
        dim_groups: u32,
    ) {
        let slot = &self.slots[slot_idx];
        if let Some(ref bg_gu) = slot.bg_fused_gu_q4_0 {
            pass.set_pipeline(&self.pipe_slot_gu_q4_0);
            pass.set_bind_group(0, bg_gu, &[]);
            pass.dispatch_workgroups(self.hidden_dim as u32, 1, 1);
        } else {
            let pipe_for = |dt: GgmlType| match dt {
                GgmlType::Q4_0 => &self.pipe_q4_0,
                GgmlType::Q4_1 => &self.pipe_q4_1,
                other => panic!("Unsupported expert dtype: {:?}", other),
            };

            pass.set_pipeline(pipe_for(self.gate_dtype));
            pass.set_bind_group(0, &slot.bg_gate, &[]);
            pass.dispatch_workgroups(self.hidden_dim as u32, 1, 1);

            pass.set_pipeline(pipe_for(self.up_dtype));
            pass.set_bind_group(0, &slot.bg_up, &[]);
            pass.dispatch_workgroups(self.hidden_dim as u32, 1, 1);

            pass.set_pipeline(&self.pipe_swiglu);
            pass.set_bind_group(0, &self.bg_swiglu, &[]);
            pass.dispatch_workgroups(hid_groups, 1, 1);
        }

        match slot.down_dtype {
            GgmlType::Q4_0 => {
                pass.set_pipeline(&self.pipe_q4_0);
                pass.set_bind_group(0, &slot.bg_down_q4_0, &[]);
            }
            GgmlType::Q4_1 => {
                pass.set_pipeline(&self.pipe_q4_1);
                pass.set_bind_group(0, &slot.bg_down_q4_1, &[]);
            }
            other => panic!("Unsupported down expert dtype: {:?}", other),
        }
        pass.dispatch_workgroups(self.dim as u32, 1, 1);

        pass.set_pipeline(&self.pipe_vec_add_scaled);
        pass.set_bind_group(0, &self.bg_scales[scale_idx], &[]);
        pass.dispatch_workgroups(dim_groups, 1, 1);
    }

    /// Allocates a VRAM slot for `key`, evicting the lowest `(freq, last_used)` slot
    /// while NEVER evicting any slot in `pinned` (slots still pending GPU execution!).
    fn alloc_vram_slot(&mut self, key: ExpertKey, pinned: &[usize], stats: &mut MoeStats) -> usize {
        self.tick += 1;
        if let Some((idx, _)) = self.slots.iter().enumerate().find(|(_, s)| s.owner.is_none()) {
            self.slots[idx].owner = Some(key);
            self.slots[idx].last_used = self.tick;
            self.key_to_slot.insert(key, idx);
            return idx;
        }
        let (victim_idx, _) = self
            .slots
            .iter()
            .enumerate()
            .filter(|(idx, _)| !pinned.contains(idx))
            .min_by_key(|(_, s)| {
                let f = s
                    .owner
                    .map(|k| self.freq[k.layer * self.n_experts + k.expert])
                    .unwrap_or(0);
                (f, s.last_used)
            })
            .unwrap();
        if let Some(old_key) = self.slots[victim_idx].owner.take() {
            self.key_to_slot.remove(&old_key);
            stats.evictions += 1;
        }
        self.slots[victim_idx].owner = Some(key);
        self.slots[victim_idx].last_used = self.tick;
        self.key_to_slot.insert(key, victim_idx);
        victim_idx
    }

    fn upload_and_cache_in_ram(&mut self, key: ExpertKey, slot_idx: usize, exp: &CachedExpert) {
        let mut gate = Vec::new();
        let mut up = Vec::new();
        let mut down = Vec::new();
        pack_quant_into(&exp.gate, exp.gate_dtype, &mut gate);
        pack_quant_into(&exp.up, exp.up_dtype, &mut up);
        pack_quant_into(&exp.down, exp.down_dtype, &mut down);
        self.upload_soa_and_cache_in_ram(key, slot_idx, gate, up, down, exp.down_dtype);
    }

    fn upload_soa_and_cache_in_ram(
        &mut self,
        key: ExpertKey,
        slot_idx: usize,
        gate: Vec<u32>,
        up: Vec<u32>,
        down: Vec<u32>,
        down_dtype: GgmlType,
    ) {
        self.slots[slot_idx].down_dtype = down_dtype;
        self.queue.write_buffer(&self.slots[slot_idx].buf_gate, 0, u32_as_bytes(&gate));
        self.queue.write_buffer(&self.slots[slot_idx].buf_up, 0, u32_as_bytes(&up));
        self.queue.write_buffer(&self.slots[slot_idx].buf_down, 0, u32_as_bytes(&down));

        // Keep a pre-packed SoA copy warm in Tier 2 System RAM!
        if self.max_ram_experts > 0 {
            if !self.ram_cache.contains_key(&key) && self.ram_cache.len() >= self.max_ram_experts {
                if let Some((&lru_key, _)) = self.ram_cache.iter().min_by_key(|(_, e)| e.last_used) {
                    self.ram_cache.remove(&lru_key);
                }
            }
            self.tick += 1;
            self.ram_cache.insert(
                key,
                RamSoaExpert {
                    gate,
                    up,
                    down,
                    down_dtype,
                    last_used: self.tick,
                },
            );
        }
    }
}

/// Packs a GGUF Q6_K matrix into coalesced GPU SoA layout (`f16` scales packed 2 per `u32`).
fn upload_q6_k_soa(device: &wgpu::Device, raw: &[u8], vram_bytes: &mut usize) -> wgpu::Buffer {
    upload_quant_matrix(device, raw, GgmlType::Q6_K, vram_bytes).expect("Q6_K upload failed")
}

pub fn soa_packed_bytes(n_elems: usize, dtype: GgmlType) -> usize {
    let n_blocks = n_elems / 32;
    match dtype {
        // v0.4: f16 scales packed 2-per-u32 (matches native Q4_0/Q4_1 byte sizes!)
        GgmlType::Q4_0 => n_blocks * 18,
        GgmlType::Q4_1 | GgmlType::Q4_K => n_blocks * 20, // f16 (d, m) SoA: 1 load, 0 branches -> 50.9 tok/s!
        GgmlType::Q5_K | GgmlType::Q5_0 => n_blocks * 24, // f16 (d, m) + u32 qh_mask + 4 u32 nibbles
        GgmlType::Q8_0 => n_blocks * 9 * 4,
        GgmlType::Q6_K | GgmlType::Q3_K => (n_elems / 16) * 18, // Q3_K unpacks losslessly into Q6_K SoA!
        other => panic!("Unsupported SoA dtype: {:?}", other),
    }
}

pub fn pack_quant_into(raw: &[u8], dtype: GgmlType, out: &mut Vec<u32>) {
    out.clear();
    match dtype {
        GgmlType::Q4_0 => {
            // Region 1: f16 scales packed 2-per-u32 (exact native 18 bytes / 32 weights!)
            let n_blocks = raw.len() / 18;
            debug_assert_eq!(n_blocks % 2, 0, "Q4_0 n_blocks must be even");
            out.reserve((n_blocks / 2) + n_blocks * 4);
            for pair in raw.chunks_exact(36) {
                let d0 = u16::from_le_bytes([pair[0], pair[1]]) as u32;
                let d1 = u16::from_le_bytes([pair[18], pair[19]]) as u32;
                out.push(d0 | (d1 << 16));
            }
            // Region 2: packed 4-bit nibbles (4 u32s per 32-weight block)
            for block in raw.chunks_exact(18) {
                let qs = &block[2..18];
                for j in 0..4 {
                    out.push(u32::from_le_bytes([
                        qs[j * 4],
                        qs[j * 4 + 1],
                        qs[j * 4 + 2],
                        qs[j * 4 + 3],
                    ]));
                }
            }
        }
        GgmlType::Q4_1 => {
            // Region 1: (d_f16, m_f16) packed in 1 u32 per block (exact native 20 bytes / 32 weights!)
            let n_blocks = raw.len() / 20;
            out.reserve(n_blocks * 5);
            for block in raw.chunks_exact(20) {
                out.push(u32::from_le_bytes([block[0], block[1], block[2], block[3]]));
            }
            for block in raw.chunks_exact(20) {
                let qs = &block[4..20];
                for j in 0..4 {
                    out.push(u32::from_le_bytes([
                        qs[j * 4],
                        qs[j * 4 + 1],
                        qs[j * 4 + 2],
                        qs[j * 4 + 3],
                    ]));
                }
            }
        }
        GgmlType::Q8_0 => {
            let n_blocks = raw.len() / 34;
            out.reserve(n_blocks * 9);
            for block in raw.chunks_exact(34) {
                let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                out.push(d.to_bits());
            }
            for block in raw.chunks_exact(34) {
                let qs = &block[2..34];
                for j in 0..8 {
                    out.push(u32::from_le_bytes([
                        qs[j * 4],
                        qs[j * 4 + 1],
                        qs[j * 4 + 2],
                        qs[j * 4 + 3],
                    ]));
                }
            }
        }
        GgmlType::Q4_K => {
            // Unpacks each 256-weight Q4_K super-block (144 bytes) into 8 Q4_1 SoA sub-blocks
            // with f16 (d_s, -min_s) packed into 1 u32 (1 load, 0 branches in WGSL -> 50.9 tok/s!).
            let n_super = raw.len() / 144;
            let n_blocks = n_super * 8;
            out.reserve(n_blocks * 5);
            for block in raw.chunks_exact(144) {
                let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
                let scales = &block[4..16];
                for s in 0..8 {
                    let (sc, m) = get_scale_min_k4_u8(s, scales);
                    let d_h = f32_to_f16(d * (sc as f32)) as u32;
                    let m_h = f32_to_f16(-dmin * (m as f32)) as u32;
                    out.push(d_h | (m_h << 16));
                }
            }
            for block in raw.chunks_exact(144) {
                let qs = &block[16..144];
                for j in 0..4 {
                    let q = &qs[j * 32..(j + 1) * 32];
                    let mut b_lo = [0u8; 16];
                    let mut b_hi = [0u8; 16];
                    for l in 0..16 {
                        b_lo[l] = (q[l] & 0x0F) | ((q[l + 16] & 0x0F) << 4);
                        b_hi[l] = (q[l] >> 4) | ((q[l + 16] >> 4) << 4);
                    }
                    for w in 0..4 {
                        out.push(u32::from_le_bytes([
                            b_lo[w * 4],
                            b_lo[w * 4 + 1],
                            b_lo[w * 4 + 2],
                            b_lo[w * 4 + 3],
                        ]));
                    }
                    for w in 0..4 {
                        out.push(u32::from_le_bytes([
                            b_hi[w * 4],
                            b_hi[w * 4 + 1],
                            b_hi[w * 4 + 2],
                            b_hi[w * 4 + 3],
                        ]));
                    }
                }
            }
        }
        GgmlType::Q5_0 => {
            // Unpacks Q5_0 (22 bytes/32 weights) losslessly into our Q5_K GPU SoA format!
            // w = d * (q - 16) = d * q + (-16 * d)
            let n_blocks = raw.len() / 22;
            out.reserve(n_blocks * 6);
            for block in raw.chunks_exact(22) {
                let d_bits = u16::from_le_bytes([block[0], block[1]]);
                let d = f16_to_f32(d_bits);
                let m_bits = f32_to_f16(-16.0 * d) as u32;
                out.push((d_bits as u32) | (m_bits << 16));
            }
            for block in raw.chunks_exact(22) {
                out.push(u32::from_le_bytes([block[2], block[3], block[4], block[5]]));
            }
            for block in raw.chunks_exact(22) {
                let qs = &block[6..22];
                for w in 0..4 {
                    out.push(u32::from_le_bytes([
                        qs[w * 4],
                        qs[w * 4 + 1],
                        qs[w * 4 + 2],
                        qs[w * 4 + 3],
                    ]));
                }
            }
        }
        GgmlType::Q5_K => {
            // Unpacks each 256-weight Q5_K super-block (176 bytes) into 8 32-weight SoA sub-blocks:
            //   Region 1: n_blocks u32s of packed f16 (d_s, -min_s)
            //   Region 2: n_blocks u32s of 32-bit high-bit masks (bit i = high bit of weight i)
            //   Region 3: n_blocks * 4 u32s of packed 4-bit low nibbles (low=0..16, high=16..32)
            let n_super = raw.len() / 176;
            let n_blocks = n_super * 8;
            out.reserve(n_blocks * 6);
            // Region 1: scales
            for block in raw.chunks_exact(176) {
                let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
                let scales = &block[4..16];
                for s in 0..8 {
                    let (sc, m) = get_scale_min_k4_u8(s, scales);
                    let d_h = f32_to_f16(d * (sc as f32)) as u32;
                    let m_h = f32_to_f16(-dmin * (m as f32)) as u32;
                    out.push(d_h | (m_h << 16));
                }
            }
            // Region 2: 32-bit high-bit masks per sub-block
            for block in raw.chunks_exact(176) {
                let qh = &block[16..48];
                for j in 0..4 {
                    let u1 = 1u8 << (2 * j);
                    let u2 = 1u8 << (2 * j + 1);
                    let mut m1 = 0u32;
                    let mut m2 = 0u32;
                    for l in 0..32 {
                        if (qh[l] & u1) != 0 {
                            m1 |= 1u32 << l;
                        }
                        if (qh[l] & u2) != 0 {
                            m2 |= 1u32 << l;
                        }
                    }
                    out.push(m1);
                    out.push(m2);
                }
            }
            // Region 3: low 4-bit nibbles in Q4_1 order
            for block in raw.chunks_exact(176) {
                let qs = &block[48..176];
                for j in 0..4 {
                    let q = &qs[j * 32..(j + 1) * 32];
                    let mut b_lo = [0u8; 16];
                    let mut b_hi = [0u8; 16];
                    for l in 0..16 {
                        b_lo[l] = (q[l] & 0x0F) | ((q[l + 16] & 0x0F) << 4);
                        b_hi[l] = (q[l] >> 4) | ((q[l + 16] >> 4) << 4);
                    }
                    for w in 0..4 {
                        out.push(u32::from_le_bytes([
                            b_lo[w * 4],
                            b_lo[w * 4 + 1],
                            b_lo[w * 4 + 2],
                            b_lo[w * 4 + 3],
                        ]));
                    }
                    for w in 0..4 {
                        out.push(u32::from_le_bytes([
                            b_hi[w * 4],
                            b_hi[w * 4 + 1],
                            b_hi[w * 4 + 2],
                            b_hi[w * 4 + 3],
                        ]));
                    }
                }
            }
        }
        GgmlType::Q3_K => {
            // Losslessly unpacks Q3_K (16-elem sub-blocks) into our existing Q6_K SoA format!
            let n_super = raw.len() / 110;
            out.reserve(n_super * (8 + 64));
            for block in raw.chunks_exact(110) {
                let sc_u8 = crate::math::unpack_q3_k_scales(&block[96..108]);
                let d = f16_to_f32(u16::from_le_bytes([block[108], block[109]]));
                for pair in sc_u8.chunks_exact(2) {
                    let s0 = f32_to_f16(d * ((pair[0] as i32 - 32) as f32)) as u32;
                    let s1 = f32_to_f16(d * ((pair[1] as i32 - 32) as f32)) as u32;
                    out.push(s0 | (s1 << 16));
                }
            }
            let mut q256 = [0u8; 256];
            for block in raw.chunks_exact(110) {
                let hmask = &block[0..32];
                let qs = &block[32..96];
                let mut out_idx = 0usize;
                for half in 0..2 {
                    let q = &qs[half * 32..(half + 1) * 32];
                    for s in 0..4 {
                        let shift = s * 2;
                        let m = 1u8 << (half * 4 + s);
                        for j in 0..2 {
                            for l in 0..16 {
                                let idx = j * 16 + l;
                                let q2 = ((q[idx] >> shift) & 3) as i32;
                                let qv = (q2 - if (hmask[idx] & m) != 0 { 0 } else { 4 }) as i8 as u8;
                                q256[out_idx] = qv;
                                out_idx += 1;
                            }
                        }
                    }
                }
                for chunk in q256.chunks_exact(4) {
                    out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
            }
        }
        GgmlType::Q6_K => {
            // Region 1: 16 f16 scales per super-block packed 2-per-u32 (8 u32s/super-block, -10% VRAM & BW!)
            let n_super = raw.len() / 210;
            out.reserve(n_super * (8 + 64));
            for block in raw.chunks_exact(210) {
                let sc_all = &block[192..208];
                let d = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));
                for pair in sc_all.chunks_exact(2) {
                    let s0 = f32_to_f16(d * (pair[0] as i8 as f32)) as u32;
                    let s1 = f32_to_f16(d * (pair[1] as i8 as f32)) as u32;
                    out.push(s0 | (s1 << 16));
                }
            }
            let mut q256 = [0u8; 256];
            for block in raw.chunks_exact(210) {
                let ql_all = &block[0..128];
                let qh_all = &block[128..192];
                for half in 0..2 {
                    let ql = &ql_all[half * 64..(half + 1) * 64];
                    let qh = &qh_all[half * 32..(half + 1) * 32];
                    let dst = &mut q256[half * 128..(half + 1) * 128];
                    for l in 0..32 {
                        dst[l] = (((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) as i32 - 32) as i8 as u8;
                        dst[l + 32] = (((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32) as i8 as u8;
                        dst[l + 64] = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32) as i8 as u8;
                        dst[l + 96] = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32) as i8 as u8;
                    }
                }
                for chunk in q256.chunks_exact(4) {
                    out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
            }
        }
        GgmlType::F32 => {
            for chunk in raw.chunks_exact(4) {
                out.push(u32::from_le_bytes(chunk.try_into().unwrap()));
            }
        }
        other => panic!("Unsupported GPU MoE dtype: {:?}", other),
    }
}

#[inline(always)]
fn get_scale_min_k4_u8(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let sc = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (sc, m)
    }
}

fn upload_quant_matrix(
    device: &wgpu::Device,
    raw: &[u8],
    dtype: GgmlType,
    vram_bytes: &mut usize,
) -> Result<wgpu::Buffer, String> {
    let mut packed = Vec::new();
    pack_quant_into(raw, dtype, &mut packed);
    let bytes = u32_as_bytes(&packed);
    *vram_bytes += bytes.len();
    Ok(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("moe_gpu_weight"),
        contents: bytes,
        usage: wgpu::BufferUsages::STORAGE,
    }))
}

fn upload_f32(device: &wgpu::Device, data: &[f32], vram_bytes: &mut usize) -> wgpu::Buffer {
    let bytes = f32_as_bytes(data);
    *vram_bytes += bytes.len();
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("moe_norm"),
        contents: bytes,
        usage: wgpu::BufferUsages::STORAGE,
    })
}

fn make_u32_uniform(device: &wgpu::Device, vals: &[u32; 4]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("u32_uniform"),
        contents: u32_as_bytes(vals),
        usage: wgpu::BufferUsages::UNIFORM,
    })
}

fn make_mv_uniform(device: &wgpu::Device, in_dim: usize, out_dim: usize, block_elems: usize) -> wgpu::Buffer {
    make_u32_uniform(
        device,
        &[in_dim as u32, out_dim as u32, (in_dim / block_elems) as u32, 0],
    )
}

fn make_3_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    b0: &wgpu::Buffer,
    b1: &wgpu::Buffer,
    b2: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: b0.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: b1.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: b2.as_entire_binding() },
        ],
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

fn make_6_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    b0: &wgpu::Buffer,
    b1: &wgpu::Buffer,
    b2: &wgpu::Buffer,
    b3: &wgpu::Buffer,
    b4: &wgpu::Buffer,
    b5: &wgpu::Buffer,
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
            wgpu::BindGroupEntry { binding: 5, resource: b5.as_entire_binding() },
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

/// Queries currently free GPU VRAM across NVIDIA (`nvidia-smi`), Linux AMD
/// (`amdgpu` sysfs), and macOS Apple Silicon (unified memory `sysctl`), reserving
/// safety headroom so the OS never spills VRAM buffers over PCIe.
fn detect_safe_vram_cache_mb(fixed_vram_bytes: usize) -> usize {
    let fixed_mb = fixed_vram_bytes / (1024 * 1024);

    // 1. NVIDIA (Windows / Linux) via `nvidia-smi` (reports free VRAM *after* fixed allocs)
    if let Some(free_mb) = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.free", "--format=csv,noheader,nounits"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .and_then(|s| s.lines().next()?.trim().parse::<usize>().ok())
    {
        return free_mb.saturating_sub(700).max(256);
    }

    // 2. Linux AMD (`amdgpu` sysfs)
    #[cfg(target_os = "linux")]
    {
        if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
            for entry in entries.flatten() {
                let dev = entry.path().join("device");
                let total = std::fs::read_to_string(dev.join("mem_info_vram_total"))
                    .ok()
                    .and_then(|s| s.trim().parse::<usize>().ok());
                let used = std::fs::read_to_string(dev.join("mem_info_vram_used"))
                    .ok()
                    .and_then(|s| s.trim().parse::<usize>().ok());
                if let (Some(t), Some(u)) = (total, used) {
                    let free_mb = t.saturating_sub(u) / (1024 * 1024);
                    if free_mb > 512 {
                        return free_mb.saturating_sub(512).max(256);
                    }
                }
            }
        }
    }

    // 3. macOS Apple Silicon unified memory (use up to ~60% of total RAM minus fixed allocs)
    #[cfg(target_os = "macos")]
    {
        if let Some(total_bytes) = std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|s| s.trim().parse::<usize>().ok())
        {
            let budget_mb = (total_bytes / (1024 * 1024)) * 60 / 100;
            return budget_mb.saturating_sub(fixed_mb).max(256);
        }
    }

    // 4. Safe fallback for Intel/other GPUs (override anytime with `--expert-cache-mb`)
    4200usize.saturating_sub(fixed_mb).max(256)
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
