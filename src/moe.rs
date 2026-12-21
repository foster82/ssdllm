//! # Milestone 4 + 4.5: MoE Async Multi-Expert Prefetcher & LFU/LRU Hot-Expert Cache
//!
//! ## How Milestone 4.5 Speeds Up MoE SSD Streaming
//!
//! 1. **Hit-First Scheduling + Async Background NVMe Prefetcher:**
//!    When the MoE Router selects 8 experts for a layer, some are already in
//!    RAM (`hits`) and some are cold on the NVMe SSD (`misses`).
//!    Instead of blocking on misses one by one:
//!    - We **immediately enqueue all cold misses** to a dedicated background
//!      `moe-nvme-loader` OS thread.
//!    - **While the SSD is reading the cold misses**, the CPU computes all the
//!      RAM `hits` right away!
//!    - As each cold miss arrives, the CPU computes it *while* the background
//!      thread is already reading the next miss!
//!
//!    ```text
//!    Main Thread (CPU):      [Compute RAM Hits][wait][Compute Miss 1][wait][Compute Miss 2]
//!    I/O Thread (NVMe SSD):  [   Read Miss 1 from SSD   ][   Read Miss 2 from SSD   ]
//!    ```
//!
//! 2. **Frequency-Aware Eviction (`LFU-LRU` vs `LRU`):**
//!    Pure LRU can be thrashed when one rare token touches 8 cold experts and
//!    evicts 8 hot experts. `CachePolicy::Lfu` tracks each expert's lifetime
//!    access count and evicts the cached expert with the lowest `(freq, last_used)`.

use crate::gguf::{GgmlType, GgufFile};
use crate::streamer::{AlignedBuffer, SECTOR_SIZE};
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};
use std::time::Instant;

/// Eviction policy for the MoE hot-expert RAM cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CachePolicy {
    /// Evict the Least Recently Used expert.
    Lru,
    /// Evict the Least Frequently Used expert (ties broken by LRU).
    Lfu,
}

/// Identifies one specific expert `(layer, expert_id)` in the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExpertKey {
    pub layer: usize,
    pub expert: usize,
}

/// Owned quantized weight bytes for ONE single expert (gate, up, down).
pub struct CachedExpert {
    pub gate: Vec<u8>,
    pub up: Vec<u8>,
    pub down: Vec<u8>,
    pub gate_dtype: GgmlType,
    pub up_dtype: GgmlType,
    pub down_dtype: GgmlType,
}

impl CachedExpert {
    pub fn byte_size(&self) -> usize {
        self.gate.len() + self.up.len() + self.down.len()
    }
}

/// Disk locations of the 3 stacked 3D expert tensors for one layer.
#[derive(Debug, Clone)]
pub struct LayerExpertDiskMeta {
    pub gate_base_offset: u64,
    pub gate_expert_bytes: usize,
    pub gate_dtype: GgmlType,

    pub up_base_offset: u64,
    pub up_expert_bytes: usize,
    pub up_dtype: GgmlType,

    pub down_base_offset: u64,
    pub down_expert_bytes: usize,
    pub down_dtype: GgmlType,
}

impl LayerExpertDiskMeta {
    pub fn expert_total_bytes(&self) -> usize {
        self.gate_expert_bytes + self.up_expert_bytes + self.down_expert_bytes
    }
}

/// Cumulative telemetry for MoE expert caching & async NVMe streaming.
#[derive(Debug, Default, Clone)]
pub struct MoeStats {
    pub total_expert_lookups: u64,
    /// Tier 1 hits (VRAM in GPU MoE mode, or RAM in CPU MoE mode).
    pub cache_hits: u64,
    /// Tier 2 RAM hits in 3-tier GPU MoE mode (VRAM miss -> RAM hit, 0 SSD I/O!).
    pub ram_cache_hits: u64,
    pub cache_misses: u64,
    pub evictions: u64,
    pub bytes_read_from_ssd: u64,
    pub bytes_saved_by_cache: u64,
    /// Cumulative time the background I/O thread spent reading from NVMe.
    pub total_ssd_io_secs: f64,
    /// Cumulative time the CPU thread actually sat stalled waiting for a miss.
    pub total_cpu_wait_secs: f64,
    /// Cumulative time the CPU spent computing expert SwiGLU blocks.
    pub total_expert_compute_secs: f64,
}

impl MoeStats {
    pub fn hit_rate_pct(&self) -> f64 {
        if self.total_expert_lookups > 0 {
            ((self.cache_hits + self.ram_cache_hits) as f64 / self.total_expert_lookups as f64)
                * 100.0
        } else {
            0.0
        }
    }

    pub fn vram_hit_rate_pct(&self) -> f64 {
        if self.total_expert_lookups > 0 {
            (self.cache_hits as f64 / self.total_expert_lookups as f64) * 100.0
        } else {
            0.0
        }
    }

    pub fn ssd_gb_per_sec(&self) -> f64 {
        if self.total_ssd_io_secs > 0.0 {
            (self.bytes_read_from_ssd as f64 / 1e9) / self.total_ssd_io_secs
        } else {
            0.0
        }
    }

    /// Fraction of SSD I/O time hidden behind hit/miss CPU compute (0–100%).
    pub fn io_hidden_pct(&self) -> f64 {
        if self.total_ssd_io_secs > 0.0 {
            ((1.0 - self.total_cpu_wait_secs / self.total_ssd_io_secs) * 100.0).clamp(0.0, 100.0)
        } else {
            0.0
        }
    }
}

struct CacheEntry {
    weights: CachedExpert,
    last_used: u64,
}

struct LoadedExpertMsg {
    key: ExpertKey,
    weight: f32,
    weights: CachedExpert,
    bytes_read: usize,
    io_secs: f64,
}

/// Frequency-aware (LFU/LRU) Hot-Expert Cache with a dedicated async NVMe
/// background prefetcher thread!
pub struct ExpertCache {
    entries: HashMap<ExpertKey, CacheEntry>,
    /// Lifetime access frequency for every `(layer, expert)` (persists even
    /// across evictions so LFU remembers which experts are truly "hot").
    freq: Vec<u32>,
    n_experts_per_layer: usize,
    pub policy: CachePolicy,
    pub max_entries: usize,
    pub expert_bytes: usize,
    pub total_experts_in_model: usize,
    tick: u64,

    // Async background NVMe reader thread
    req_tx: Option<Sender<(ExpertKey, f32)>>,
    res_rx: Receiver<LoadedExpertMsg>,
    worker: Option<JoinHandle<()>>,
}

impl ExpertCache {
    pub fn new<P: AsRef<Path>>(
        model_path: P,
        gguf: &GgufFile,
        n_layers: usize,
        n_experts: usize,
        cache_budget_mb: usize,
        direct_io: bool,
        policy: CachePolicy,
    ) -> Result<Self, String> {
        let mut layer_meta = Vec::with_capacity(n_layers);
        let mut max_tensor_bytes = 0usize;

        for l in 0..n_layers {
            let get_3d = |suffix: &str| -> Result<(u64, usize, GgmlType), String> {
                let name = format!("blk.{l}.{suffix}");
                let info = gguf
                    .tensors
                    .get(&name)
                    .ok_or_else(|| format!("Missing MoE tensor: {name}"))?;
                let total_bytes = info.byte_size();
                let per_expert = total_bytes / n_experts;
                let abs_off = (gguf.tensor_data_offset + info.offset as usize) as u64;
                Ok((abs_off, per_expert, info.dtype))
            };

            let (gate_base_offset, gate_expert_bytes, gate_dtype) = get_3d("ffn_gate_exps.weight")?;
            let (up_base_offset, up_expert_bytes, up_dtype) = get_3d("ffn_up_exps.weight")?;
            let (down_base_offset, down_expert_bytes, down_dtype) = get_3d("ffn_down_exps.weight")?;

            max_tensor_bytes = max_tensor_bytes
                .max(gate_expert_bytes)
                .max(up_expert_bytes)
                .max(down_expert_bytes);

            layer_meta.push(LayerExpertDiskMeta {
                gate_base_offset,
                gate_expert_bytes,
                gate_dtype,
                up_base_offset,
                up_expert_bytes,
                up_dtype,
                down_base_offset,
                down_expert_bytes,
                down_dtype,
            });
        }

        let expert_bytes = layer_meta[0].expert_total_bytes();
        let budget_bytes = cache_budget_mb * 1024 * 1024;
        let max_entries = if expert_bytes > 0 {
            budget_bytes / expert_bytes
        } else {
            0
        };

        let file = open_moe_file(model_path.as_ref(), direct_io)?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("Failed to stat MoE model file: {e}"))?
            .len();

        let (req_tx, req_rx) = mpsc::channel::<(ExpertKey, f32)>();
        let (res_tx, res_rx) = mpsc::channel::<LoadedExpertMsg>();

        let worker = thread::Builder::new()
            .name("moe-nvme-loader".into())
            .spawn(move || {
                moe_io_worker(file, file_len, layer_meta, max_tensor_bytes, req_rx, res_tx);
            })
            .map_err(|e| format!("Failed to spawn MoE I/O thread: {e}"))?;

        let total_experts = n_layers * n_experts;
        Ok(Self {
            entries: HashMap::with_capacity(max_entries.min(total_experts)),
            freq: vec![0u32; total_experts],
            n_experts_per_layer: n_experts,
            policy,
            max_entries,
            expert_bytes,
            total_experts_in_model: total_experts,
            tick: 0,
            req_tx: Some(req_tx),
            res_rx,
            worker: Some(worker),
        })
    }

    #[inline]
    fn freq_idx(&self, key: ExpertKey) -> usize {
        key.layer * self.n_experts_per_layer + key.expert
    }

    #[inline]
    pub fn contains(&self, key: ExpertKey) -> bool {
        self.entries.contains_key(&key)
    }

    /// Accesses a cached expert (HIT): bumps LRU timestamp + LFU frequency.
    pub fn get_hit(&mut self, key: ExpertKey, stats: &mut MoeStats) -> &CachedExpert {
        self.tick += 1;
        let fidx = self.freq_idx(key);
        self.freq[fidx] = self.freq[fidx].saturating_add(1);

        let entry = self.entries.get_mut(&key).expect("Expected cache hit");
        entry.last_used = self.tick;

        stats.total_expert_lookups += 1;
        stats.cache_hits += 1;
        stats.bytes_saved_by_cache += entry.weights.byte_size() as u64;
        &entry.weights
    }

    /// Non-blocking: enqueues a cold expert miss on the background NVMe thread!
    pub fn enqueue_miss(&self, key: ExpertKey, weight: f32) {
        self.req_tx
            .as_ref()
            .unwrap()
            .send((key, weight))
            .expect("MoE I/O worker exited unexpectedly");
    }

    /// Waits for the next prefetched cold expert to arrive from the NVMe thread,
    /// recording both raw SSD I/O time and actual CPU stall/wait time.
    pub fn recv_miss(&mut self, stats: &mut MoeStats) -> (ExpertKey, f32, CachedExpert) {
        let t_wait = Instant::now();
        let msg = self
            .res_rx
            .recv()
            .expect("MoE I/O worker channel closed");
        let wait_secs = t_wait.elapsed().as_secs_f64();

        self.tick += 1;
        let fidx = self.freq_idx(msg.key);
        self.freq[fidx] = self.freq[fidx].saturating_add(1);

        stats.total_expert_lookups += 1;
        stats.cache_misses += 1;
        stats.bytes_read_from_ssd += msg.bytes_read as u64;
        stats.total_ssd_io_secs += msg.io_secs;
        stats.total_cpu_wait_secs += wait_secs;

        (msg.key, msg.weight, msg.weights)
    }

    /// Inserts a newly loaded expert into the RAM cache, evicting by `LRU` or
    /// `LFU` if the cache is at capacity.
    pub fn insert(&mut self, key: ExpertKey, weights: CachedExpert, stats: &mut MoeStats) {
        if self.max_entries == 0 {
            return;
        }
        if !self.entries.contains_key(&key) && self.entries.len() >= self.max_entries {
            let victim = match self.policy {
                CachePolicy::Lru => self
                    .entries
                    .iter()
                    .min_by_key(|(_, e)| e.last_used)
                    .map(|(&k, _)| k),
                CachePolicy::Lfu => {
                    // Only evict if the incoming expert is at least as frequent
                    // as the coldest cached expert, OR evict the lowest (freq, last_used).
                    self.entries
                        .iter()
                        .min_by_key(|(&k, e)| (self.freq[self.freq_idx(k)], e.last_used))
                        .map(|(&k, _)| k)
                }
            };
            if let Some(vkey) = victim {
                self.entries.remove(&vkey);
                stats.evictions += 1;
            }
        }
        self.entries.insert(
            key,
            CacheEntry {
                weights,
                last_used: self.tick,
            },
        );
    }
}

impl Drop for ExpertCache {
    fn drop(&mut self) {
        self.req_tx.take();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

/// Dedicated background OS thread that reads cold experts off the NVMe SSD
/// while the main CPU thread computes RAM hits and previously arrived misses.
fn moe_io_worker(
    mut file: File,
    file_len: u64,
    layer_meta: Vec<LayerExpertDiskMeta>,
    max_tensor_bytes: usize,
    req_rx: Receiver<(ExpertKey, f32)>,
    res_tx: Sender<LoadedExpertMsg>,
) {
    let mut io_buf = AlignedBuffer::new(max_tensor_bytes + SECTOR_SIZE * 2);

    while let Ok((key, weight)) = req_rx.recv() {
        let t0 = Instant::now();
        let meta = &layer_meta[key.layer];

        let gate_off = meta.gate_base_offset + (key.expert * meta.gate_expert_bytes) as u64;
        let up_off = meta.up_base_offset + (key.expert * meta.up_expert_bytes) as u64;
        let down_off = meta.down_base_offset + (key.expert * meta.down_expert_bytes) as u64;

        let (gate, b1) = read_aligned_slice(&mut file, file_len, &mut io_buf, gate_off, meta.gate_expert_bytes);
        let (up, b2) = read_aligned_slice(&mut file, file_len, &mut io_buf, up_off, meta.up_expert_bytes);
        let (down, b3) = read_aligned_slice(&mut file, file_len, &mut io_buf, down_off, meta.down_expert_bytes);

        let io_secs = t0.elapsed().as_secs_f64();
        let weights = CachedExpert {
            gate,
            up,
            down,
            gate_dtype: meta.gate_dtype,
            up_dtype: meta.up_dtype,
            down_dtype: meta.down_dtype,
        };

        if res_tx
            .send(LoadedExpertMsg {
                key,
                weight,
                weights,
                bytes_read: b1 + b2 + b3,
                io_secs,
            })
            .is_err()
        {
            break;
        }
    }
}

fn read_aligned_slice(
    file: &mut File,
    file_len: u64,
    io_buf: &mut AlignedBuffer,
    abs_offset: u64,
    len: usize,
) -> (Vec<u8>, usize) {
    let sector = SECTOR_SIZE as u64;
    let aligned_start = abs_offset & !(sector - 1);
    let head_pad = (abs_offset - aligned_start) as usize;
    let aligned_len = ((head_pad + len + SECTOR_SIZE - 1) / SECTOR_SIZE) * SECTOR_SIZE;

    file.seek(SeekFrom::Start(aligned_start))
        .expect("MoE expert seek failed");

    let dst = &mut io_buf.as_mut_slice()[..aligned_len];
    let mut total = 0usize;
    while total < aligned_len {
        let n = file.read(&mut dst[total..]).expect("MoE expert read failed");
        if n == 0 {
            if aligned_start + (total as u64) >= file_len {
                break;
            }
            panic!("Unexpected EOF reading MoE expert at offset {aligned_start}");
        }
        total += n;
        if aligned_start + (total as u64) >= file_len {
            break;
        }
    }

    let mut out = vec![0u8; len];
    out.copy_from_slice(&dst[head_pad..head_pad + len]);
    (out, total)
}

fn open_moe_file(path: &Path, direct_io: bool) -> Result<File, String> {
    let mut opts = OpenOptions::new();
    opts.read(true);

    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
        if direct_io {
            opts.custom_flags(FILE_FLAG_NO_BUFFERING);
        }
    }

    #[cfg(not(windows))]
    {
        let _ = direct_io;
    }

    opts.open(path)
        .map_err(|e| format!("Failed to open {} for MoE streaming: {e}", path.display()))
}

/// Runs the MoE Router: computes `softmax(W_router * x)` and returns the
/// top-`k` `(expert_id, weight)` pairs sorted by descending score.
pub fn select_top_k_experts(router_logits: &mut [f32], k: usize) -> Vec<(usize, f32)> {
    crate::math::softmax(router_logits);
    let mut indexed: Vec<(usize, f32)> = router_logits.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    indexed.truncate(k);
    indexed
}
