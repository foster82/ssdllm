//! # Milestone 3.5: Full-GPU Compute Engine (1 Submission Per Token!)
//!
//! Upgrades Milestone 3 by moving **RoPE**, **KV Cache**, and **Grouped-Query
//! Attention** into GTX 1060 VRAM so ALL GPU layers (and the output classifier
//! head) execute in **ONE single Vulkan command buffer submission per token**!
//!
//! That eliminates 22 per-layer WDDM GPU→CPU fence waits per token down to **1**.

use crate::gguf::GgmlType;
use crate::math::f16_to_f32;
use crate::model::LlamaModel;
use std::borrow::Cow;
use wgpu::util::DeviceExt;

/// A pre-uploaded GPU layer with every bind group (including its own VRAM KV
/// cache) created once at startup — zero allocations during token generation.
struct GpuLayer {
    bg_attn_norm: wgpu::BindGroup,
    bg_wq: wgpu::BindGroup,
    bg_wk: wgpu::BindGroup,
    bg_wv: wgpu::BindGroup,
    bg_rope_kv: wgpu::BindGroup,
    bg_gqa_attn: wgpu::BindGroup,
    bg_wo: wgpu::BindGroup,
    bg_ffn_norm: wgpu::BindGroup,
    bg_w_gate: wgpu::BindGroup,
    bg_w_up: wgpu::BindGroup,
    bg_w_down: wgpu::BindGroup,
}

pub struct GpuEngine {
    pub adapter_name: String,
    pub backend_name: String,
    pub n_gpu_layers: usize,
    pub has_output_head: bool,
    pub vram_bytes: usize,

    device: wgpu::Device,
    queue: wgpu::Queue,

    // Compute pipelines
    pipe_matvec: wgpu::ComputePipeline,
    pipe_rmsnorm: wgpu::ComputePipeline,
    pipe_rope_kv: wgpu::ComputePipeline,
    pipe_gqa_attn: wgpu::ComputePipeline,
    pipe_swiglu: wgpu::ComputePipeline,
    pipe_vec_add: wgpu::ComputePipeline,

    // Scratchpad VRAM buffers
    buf_x: wgpu::Buffer,
    u_pos: wgpu::Buffer,
    buf_logits: Option<wgpu::Buffer>,

    // Staging readback buffers
    stage_x: wgpu::Buffer,
    stage_logits: Option<wgpu::Buffer>,

    // Cached bind groups for reusable elementwise ops
    bg_add_xb2: wgpu::BindGroup,
    bg_add_xb: wgpu::BindGroup,
    bg_swiglu: wgpu::BindGroup,

    // Per-layer cached bind groups
    layers: Vec<GpuLayer>,

    // Optional output classifier head on GPU
    bg_out_norm: Option<wgpu::BindGroup>,
    bg_out_proj: Option<wgpu::BindGroup>,

    // Dimensions for dispatch counts
    dim: usize,
    kv_dim: usize,
    hidden_dim: usize,
    n_heads: usize,
    vocab_size: usize,
    n_total_layers: usize,
}

impl GpuEngine {
    /// Initializes `wgpu`, selects the GTX 1060, compiles all 6 WGSL shaders,
    /// allocates per-layer VRAM KV caches, and uploads `n_gpu_layers` to VRAM.
    pub fn new(
        model: &LlamaModel,
        n_gpu_layers: usize,
        offload_output_head: bool,
    ) -> Result<Self, String> {
        let cfg = &model.config;
        let n_gpu_layers = n_gpu_layers.min(cfg.n_layers);

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12,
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

        let pipe_matvec = make_pipeline("q8_0_matvec");
        let pipe_rmsnorm = make_pipeline("rmsnorm");
        let pipe_rope_kv = make_pipeline("rope_and_kv_write");
        let pipe_gqa_attn = make_pipeline("gqa_attention");
        let pipe_swiglu = make_pipeline("swiglu");
        let pipe_vec_add = make_pipeline("vec_add");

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

        let buf_x = make_f32_buf("x", dim);
        let buf_xb = make_f32_buf("xb", dim);
        let buf_xb2 = make_f32_buf("xb2", dim);
        let buf_q = make_f32_buf("q", dim);
        let buf_k = make_f32_buf("k", kv_dim);
        let buf_v = make_f32_buf("v", kv_dim);
        let buf_hb = make_f32_buf("hb", hidden_dim);
        let buf_hb2 = make_f32_buf("hb2", hidden_dim);

        let stage_x = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stage_x"),
            size: (dim * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Uniform buffers
        let u_norm = make_uniform_u32(
            &device,
            "u_norm",
            &[dim as u32, cfg.rms_norm_eps.to_bits(), 0, 0],
        );
        let u_add_dim = make_uniform_u32(&device, "u_add_dim", &[dim as u32, 0, 0, 0]);
        let u_swiglu = make_uniform_u32(&device, "u_swiglu", &[hidden_dim as u32, 0, 0, 0]);
        let u_mv_dim_dim = make_matvec_uniform(&device, dim, dim);
        let u_mv_dim_kv = make_matvec_uniform(&device, dim, kv_dim);
        let u_mv_dim_hid = make_matvec_uniform(&device, dim, hidden_dim);
        let u_mv_hid_dim = make_matvec_uniform(&device, hidden_dim, dim);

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

        // Dynamic position uniform: updated once per token via `queue.write_buffer`.
        let u_pos = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("u_pos"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let vec_layout = pipe_vec_add.get_bind_group_layout(0);
        let swiglu_layout = pipe_swiglu.get_bind_group_layout(0);
        let norm_layout = pipe_rmsnorm.get_bind_group_layout(0);
        let mv_layout = pipe_matvec.get_bind_group_layout(0);
        let rope_layout = pipe_rope_kv.get_bind_group_layout(0);
        let attn_layout = pipe_gqa_attn.get_bind_group_layout(0);

        let bg_add_xb2 = make_vec_bg(&device, &vec_layout, &u_add_dim, &buf_x, &buf_xb2);
        let bg_add_xb = make_vec_bg(&device, &vec_layout, &u_add_dim, &buf_x, &buf_xb);
        let bg_swiglu = make_vec_bg(&device, &swiglu_layout, &u_swiglu, &buf_hb, &buf_hb2);

        // Upload layers + allocate VRAM KV caches.
        let mut vram_bytes = 0usize;
        let mut layers = Vec::with_capacity(n_gpu_layers);
        let kv_cache_elems = cfg.max_seq_len * kv_dim;

        for l in 0..n_gpu_layers {
            let norms = &model.layer_norms[l];
            let (wq_b, wq_t, wk_b, wk_t, wv_b, wv_t, wo_b, wo_t, wg_b, wg_t, wu_b, wu_t, wd_b, wd_t) =
                model.mmap_layer_raw(l);

            let b_anorm = upload_f32_buf(&device, &norms.attn_norm, &mut vram_bytes);
            let b_fnorm = upload_f32_buf(&device, &norms.ffn_norm, &mut vram_bytes);

            let b_wq = upload_q8_matrix(&device, wq_b, wq_t, &mut vram_bytes)?;
            let b_wk = upload_q8_matrix(&device, wk_b, wk_t, &mut vram_bytes)?;
            let b_wv = upload_q8_matrix(&device, wv_b, wv_t, &mut vram_bytes)?;
            let b_wo = upload_q8_matrix(&device, wo_b, wo_t, &mut vram_bytes)?;
            let b_wg = upload_q8_matrix(&device, wg_b, wg_t, &mut vram_bytes)?;
            let b_wu = upload_q8_matrix(&device, wu_b, wu_t, &mut vram_bytes)?;
            let b_wd = upload_q8_matrix(&device, wd_b, wd_t, &mut vram_bytes)?;

            // Per-layer VRAM KV cache (for TinyLlama: 2048 * 256 * 4B = 2.1 MB each).
            let b_k_cache = make_f32_buf("k_cache", kv_cache_elems);
            let b_v_cache = make_f32_buf("v_cache", kv_cache_elems);
            vram_bytes += kv_cache_elems * 4 * 2;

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
                    wgpu::BindGroupEntry { binding: 5, resource: buf_xb.as_entire_binding() },
                ],
            });

            layers.push(GpuLayer {
                bg_attn_norm: make_4_bg(&device, &norm_layout, &u_norm, &buf_x, &b_anorm, &buf_xb),
                bg_wq: make_4_bg(&device, &mv_layout, &u_mv_dim_dim, &buf_xb, &b_wq, &buf_q),
                bg_wk: make_4_bg(&device, &mv_layout, &u_mv_dim_kv, &buf_xb, &b_wk, &buf_k),
                bg_wv: make_4_bg(&device, &mv_layout, &u_mv_dim_kv, &buf_xb, &b_wv, &buf_v),
                bg_rope_kv,
                bg_gqa_attn,
                bg_wo: make_4_bg(&device, &mv_layout, &u_mv_dim_dim, &buf_xb, &b_wo, &buf_xb2),
                bg_ffn_norm: make_4_bg(&device, &norm_layout, &u_norm, &buf_x, &b_fnorm, &buf_xb),
                bg_w_gate: make_4_bg(&device, &mv_layout, &u_mv_dim_hid, &buf_xb, &b_wg, &buf_hb),
                bg_w_up: make_4_bg(&device, &mv_layout, &u_mv_dim_hid, &buf_xb, &b_wu, &buf_hb2),
                bg_w_down: make_4_bg(&device, &mv_layout, &u_mv_hid_dim, &buf_hb, &b_wd, &buf_xb),
            });
        }

        // Optional output classifier head on GPU.
        let mut buf_logits = None;
        let mut stage_logits = None;
        let mut bg_out_norm = None;
        let mut bg_out_proj = None;
        let mut has_output_head = false;

        if offload_output_head && model.output.dtype == GgmlType::Q8_0 {
            let bl = make_f32_buf("logits", vocab_size);
            let sl = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("stage_logits"),
                size: (vocab_size * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let u_mv_out = make_matvec_uniform(&device, dim, vocab_size);
            let b_onorm = upload_f32_buf(&device, &model.output_norm, &mut vram_bytes);
            let b_out = upload_q8_matrix(&device, model.output.bytes, model.output.dtype, &mut vram_bytes)?;

            bg_out_norm = Some(make_4_bg(&device, &norm_layout, &u_norm, &buf_x, &b_onorm, &buf_xb));
            bg_out_proj = Some(make_4_bg(&device, &mv_layout, &u_mv_out, &buf_xb, &b_out, &bl));
            buf_logits = Some(bl);
            stage_logits = Some(sl);
            has_output_head = true;
        }

        Ok(Self {
            adapter_name,
            backend_name,
            n_gpu_layers,
            has_output_head,
            vram_bytes,
            device,
            queue,
            pipe_matvec,
            pipe_rmsnorm,
            pipe_rope_kv,
            pipe_gqa_attn,
            pipe_swiglu,
            pipe_vec_add,
            buf_x,
            u_pos,
            buf_logits,
            stage_x,
            stage_logits,
            bg_add_xb2,
            bg_add_xb,
            bg_swiglu,
            layers,
            bg_out_norm,
            bg_out_proj,
            dim,
            kv_dim,
            hidden_dim,
            n_heads,
            vocab_size,
            n_total_layers: cfg.n_layers,
        })
    }

    /// Executes ALL `n_gpu_layers` (and optionally the output head) in **ONE
    /// single GPU command buffer submission**!
    ///
    /// Returns `true` if `logits_out` was populated directly on GPU (done with
    /// the entire token!), or `false` if `x_out` was downloaded so CPU/NVMe can
    /// finish the remaining layers.
    pub fn run_forward(
        &self,
        x_in: &[f32],
        pos: usize,
        x_out: &mut [f32],
        logits_out: &mut [f32],
    ) -> bool {
        // Upload token embedding (8 KB) and current position (16 B).
        self.queue.write_buffer(&self.buf_x, 0, f32_as_bytes(x_in));
        self.queue
            .write_buffer(&self.u_pos, 0, u32_as_bytes(&[pos as u32, 0, 0, 0]));

        let rope_groups = (((self.dim / 2) + 255) / 256) as u32;
        let dim_groups = ((self.dim + 255) / 256) as u32;
        let hid_groups = ((self.hidden_dim + 255) / 256) as u32;

        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());

            for layer in &self.layers {
                // 1. Attention RMSNorm
                pass.set_pipeline(&self.pipe_rmsnorm);
                pass.set_bind_group(0, &layer.bg_attn_norm, &[]);
                pass.dispatch_workgroups(1, 1, 1);

                // 2. Q, K, V projections
                pass.set_pipeline(&self.pipe_matvec);
                pass.set_bind_group(0, &layer.bg_wq, &[]);
                pass.dispatch_workgroups(self.dim as u32, 1, 1);
                pass.set_bind_group(0, &layer.bg_wk, &[]);
                pass.dispatch_workgroups(self.kv_dim as u32, 1, 1);
                pass.set_bind_group(0, &layer.bg_wv, &[]);
                pass.dispatch_workgroups(self.kv_dim as u32, 1, 1);

                // 3. RoPE + write K, V into VRAM KV cache
                pass.set_pipeline(&self.pipe_rope_kv);
                pass.set_bind_group(0, &layer.bg_rope_kv, &[]);
                pass.dispatch_workgroups(rope_groups, 1, 1);

                // 4. Grouped-Query Multi-Head Attention (all 32 heads in parallel!)
                pass.set_pipeline(&self.pipe_gqa_attn);
                pass.set_bind_group(0, &layer.bg_gqa_attn, &[]);
                pass.dispatch_workgroups(self.n_heads as u32, 1, 1);

                // 5. Wo projection + Residual add
                pass.set_pipeline(&self.pipe_matvec);
                pass.set_bind_group(0, &layer.bg_wo, &[]);
                pass.dispatch_workgroups(self.dim as u32, 1, 1);

                pass.set_pipeline(&self.pipe_vec_add);
                pass.set_bind_group(0, &self.bg_add_xb2, &[]);
                pass.dispatch_workgroups(dim_groups, 1, 1);

                // 6. FFN RMSNorm
                pass.set_pipeline(&self.pipe_rmsnorm);
                pass.set_bind_group(0, &layer.bg_ffn_norm, &[]);
                pass.dispatch_workgroups(1, 1, 1);

                // 7. SwiGLU Gate & Up projections + activation
                pass.set_pipeline(&self.pipe_matvec);
                pass.set_bind_group(0, &layer.bg_w_gate, &[]);
                pass.dispatch_workgroups(self.hidden_dim as u32, 1, 1);
                pass.set_bind_group(0, &layer.bg_w_up, &[]);
                pass.dispatch_workgroups(self.hidden_dim as u32, 1, 1);

                pass.set_pipeline(&self.pipe_swiglu);
                pass.set_bind_group(0, &self.bg_swiglu, &[]);
                pass.dispatch_workgroups(hid_groups, 1, 1);

                // 8. Down projection + Residual add
                pass.set_pipeline(&self.pipe_matvec);
                pass.set_bind_group(0, &layer.bg_w_down, &[]);
                pass.dispatch_workgroups(self.dim as u32, 1, 1);

                pass.set_pipeline(&self.pipe_vec_add);
                pass.set_bind_group(0, &self.bg_add_xb, &[]);
                pass.dispatch_workgroups(dim_groups, 1, 1);
            }

            // 9. Optional final RMSNorm + Output Classifier Head in the SAME pass!
            if self.n_gpu_layers == self.n_total_layers && self.has_output_head {
                pass.set_pipeline(&self.pipe_rmsnorm);
                pass.set_bind_group(0, self.bg_out_norm.as_ref().unwrap(), &[]);
                pass.dispatch_workgroups(1, 1, 1);

                pass.set_pipeline(&self.pipe_matvec);
                pass.set_bind_group(0, self.bg_out_proj.as_ref().unwrap(), &[]);
                pass.dispatch_workgroups(self.vocab_size as u32, 1, 1);
            }
        }

        if self.n_gpu_layers == self.n_total_layers && self.has_output_head {
            let bl = self.buf_logits.as_ref().unwrap();
            let sl = self.stage_logits.as_ref().unwrap();
            enc.copy_buffer_to_buffer(bl, 0, sl, 0, (self.vocab_size * 4) as u64);
            self.queue.submit(Some(enc.finish()));
            readback_staging(&self.device, sl, |bytes| {
                logits_out.copy_from_slice(bytes_as_f32(bytes));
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

/// Repacks a GGUF `Q8_0` tensor into Structure-of-Arrays (SoA) layout for 100%
/// coalesced GDDR5 warp reads:
///   - First `n_blocks` u32s: all `f32` block scales
///   - Next `n_blocks * 8` u32s: all packed `i8` quants (contiguous, no scale gaps!)
fn upload_q8_matrix(
    device: &wgpu::Device,
    raw: &[u8],
    dtype: GgmlType,
    vram_bytes: &mut usize,
) -> Result<wgpu::Buffer, String> {
    if dtype != GgmlType::Q8_0 {
        return Err(format!(
            "GPU shader currently supports Q8_0 weights (got {:?})",
            dtype
        ));
    }
    let n_blocks = raw.len() / 34;
    let mut packed: Vec<u32> = Vec::with_capacity(n_blocks * 9);
    // Region 1: all f32 scales
    for block in raw.chunks_exact(34) {
        let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        packed.push(scale.to_bits());
    }
    // Region 2: all packed i8 quants (8 contiguous u32 words per block)
    for block in raw.chunks_exact(34) {
        let q = &block[2..34];
        for j in 0..8 {
            let word = u32::from_le_bytes([q[j * 4], q[j * 4 + 1], q[j * 4 + 2], q[j * 4 + 3]]);
            packed.push(word);
        }
    }
    let byte_slice = u32_as_bytes(&packed);
    *vram_bytes += byte_slice.len();
    Ok(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("q8_matrix_soa"),
        contents: byte_slice,
        usage: wgpu::BufferUsages::STORAGE,
    }))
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

fn make_matvec_uniform(device: &wgpu::Device, in_dim: usize, out_dim: usize) -> wgpu::Buffer {
    make_uniform_u32(
        device,
        "u_matvec",
        &[in_dim as u32, out_dim as u32, (in_dim / 32) as u32, 0],
    )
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
