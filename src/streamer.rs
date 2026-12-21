//! # Milestone 2: Double-Buffered Async NVMe Layer Streamer
//!
//! ## Why `mmap` isn't enough for huge models
//!
//! In Milestone 1, we memory-mapped the `.gguf` file with `memmap2::Mmap`.
//! When a model fits in RAM, `mmap` is great because Windows caches the file in
//! memory. But when a model is **larger than RAM** (e.g., a 40 GB or 70 GB
//! model on a 32 GB PC), `mmap` falls apart:
//!
//! 1. **Reactive 4 KB page faults:** The CPU stalls on tiny page faults every
//!    time it touches a weight that isn't in RAM yet.
//! 2. **Zero overlap:** The compute threads sit idle while the OS waits for
//!    the SSD.
//! 3. **OS cache thrashing:** Streaming a 70 GB file evicts everything else
//!    from your Windows page cache.
//!
//! ## How `LayerStreamer` fixes this (Ping-Pong Double Buffering)
//!
//! Notice that a Transformer always executes layers in strict order:
//! `Layer 0 -> Layer 1 -> Layer 2 -> ... -> Layer N-1`.
//!
//! Because we know *ahead of time* which layer we need next, we only keep
//! **2 reusable layer buffers** in RAM (Buffer A and Buffer B — ~47 MB each
//! for TinyLlama, ~94 MB total instead of 1.17 GB!), and run a dedicated
//! background I/O thread:
//!
//! ```text
//! Main Thread (Compute):  [wait L0][ Compute Layer 0 ][wait][ Compute Layer 1 ][wait][ Compute Layer 2 ]
//! I/O Thread  (NVMe SSD): [ Read Layer 0 -> Buf A ][ Read Layer 1 -> Buf B ][ Read Layer 2 -> Buf A ]
//!                         └─────────────────────────┴────────────────────────┴─────────────────────────┘
//!                                  Compute and SSD I/O happen AT THE SAME TIME!
//! ```
//!
//! ## Direct I/O (`FILE_FLAG_NO_BUFFERING` on Windows)
//!
//! When `--direct-io` is enabled, we open the GGUF file with Windows'
//! `FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN`. This bypasses the
//! Windows OS file cache completely so:
//! - Every layer read comes straight off your NVMe SSD via DMA (even if the
//!   test model is smaller than 32 GB RAM — letting us benchmark *real* SSD
//!   streaming on TinyLlama!).
//! - Huge models never pollute or thrash the OS page cache.
//!
//! Windows enforces 3 strict alignment rules for `FILE_FLAG_NO_BUFFERING`:
//! 1. File seek offset must be a multiple of the disk sector size (`4096` bytes).
//! 2. Read length must be a multiple of `4096` bytes.
//! 3. Destination RAM buffer address must be aligned to `4096` bytes.
//!
//! `AlignedBuffer` and `LayerDiskLayout` handle all 3 rules automatically.

use crate::gguf::{GgmlType, GgufFile};
use crate::model::{LayerWeights, TensorView};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};
use std::time::Instant;

/// Disk sector / OS page alignment required by Windows `FILE_FLAG_NO_BUFFERING`.
pub const SECTOR_SIZE: usize = 4096;

/// Rounds `x` down to the nearest multiple of `SECTOR_SIZE`.
#[inline]
fn align_down(x: usize) -> usize {
    x & !(SECTOR_SIZE - 1)
}

/// Rounds `x` up to the nearest multiple of `SECTOR_SIZE`.
#[inline]
fn align_up(x: usize) -> usize {
    (x + SECTOR_SIZE - 1) & !(SECTOR_SIZE - 1)
}

/// A heap-allocated byte buffer guaranteed to be aligned to `4096` bytes.
///
/// Standard `Vec<u8>` only guarantees 1-byte alignment, which causes Windows
/// `ReadFile` with `FILE_FLAG_NO_BUFFERING` to fail with `ERROR_INVALID_PARAMETER`
/// (error 87). `AlignedBuffer` solves that cleanly.
pub struct AlignedBuffer {
    ptr: *mut u8,
    len: usize,
    layout: Layout,
}

// SAFETY: `AlignedBuffer` owns its unique heap allocation, just like `Box<[u8]>`.
unsafe impl Send for AlignedBuffer {}
unsafe impl Sync for AlignedBuffer {}

impl AlignedBuffer {
    pub fn new(min_size: usize) -> Self {
        let len = align_up(min_size.max(SECTOR_SIZE));
        let layout = Layout::from_size_align(len, SECTOR_SIZE).expect("Invalid AlignedBuffer layout");
        // SAFETY: `len` is non-zero and a multiple of `SECTOR_SIZE`.
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Self { ptr, len, layout }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` is valid for `len` initialized bytes for the lifetime of `self`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `ptr` is uniquely owned and valid for `len` bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        // SAFETY: `ptr` was allocated with `self.layout` in `AlignedBuffer::new`.
        unsafe {
            dealloc(self.ptr, self.layout);
        }
    }
}

/// Location of a single tensor inside a loaded layer's `AlignedBuffer`.
#[derive(Debug, Clone, Copy)]
pub struct TensorSliceSpec {
    pub offset_in_buf: usize,
    pub len: usize,
    pub dtype: GgmlType,
}

impl TensorSliceSpec {
    #[inline]
    pub fn view<'a>(&self, buf: &'a [u8]) -> TensorView<'a> {
        TensorView {
            bytes: &buf[self.offset_in_buf..self.offset_in_buf + self.len],
            dtype: self.dtype,
        }
    }
}

/// One 4096-byte-aligned disk read segment copied into a layer's `AlignedBuffer`.
#[derive(Debug, Clone)]
pub struct DiskReadSegment {
    pub aligned_file_offset: u64,
    pub aligned_read_len: usize,
    /// Where inside `AlignedBuffer` this segment should be read into (4096B-aligned).
    pub dst_buf_offset: usize,
}

/// Describes where one Transformer layer lives on disk.
///
/// - If all 7 tensors are contiguous on disk (e.g. TinyLlama), `segments` has
///   **1 single sequential read**.
/// - If a GGUF file has large gaps between tensors (e.g. Mistral-7B), `segments`
///   packs each tensor tightly into the buffer with up to 7 sector-aligned reads
///   — avoiding gigabytes of wasted gap I/O!
#[derive(Debug, Clone)]
pub struct LayerDiskLayout {
    pub segments: Vec<DiskReadSegment>,
    pub total_buf_bytes: usize,
    pub wq: TensorSliceSpec,
    pub wk: TensorSliceSpec,
    pub wv: TensorSliceSpec,
    pub wo: TensorSliceSpec,
    pub w_gate: TensorSliceSpec,
    pub w_up: TensorSliceSpec,
    pub w_down: TensorSliceSpec,
}

impl LayerDiskLayout {
    /// Inspects the GGUF tensor table for layer `layer_idx` and chooses either
    /// 1 contiguous read (when tensors are adjacent) or compact per-tensor
    /// aligned reads (when tensors have gaps between them in the GGUF file).
    pub fn from_gguf(gguf: &GgufFile, layer_idx: usize) -> Result<Self, String> {
        let names = [
            format!("blk.{layer_idx}.attn_q.weight"),
            format!("blk.{layer_idx}.attn_k.weight"),
            format!("blk.{layer_idx}.attn_v.weight"),
            format!("blk.{layer_idx}.attn_output.weight"),
            format!("blk.{layer_idx}.ffn_gate.weight"),
            format!("blk.{layer_idx}.ffn_up.weight"),
            format!("blk.{layer_idx}.ffn_down.weight"),
        ];

        let mut spans: Vec<(usize, usize, GgmlType)> = Vec::with_capacity(7);
        let mut min_start = usize::MAX;
        let mut max_end = 0usize;
        let mut sum_sizes = 0usize;

        for name in &names {
            let info = gguf
                .tensors
                .get(name)
                .ok_or_else(|| format!("Missing tensor: {name}"))?;
            let abs_start = gguf.tensor_data_offset + info.offset as usize;
            let size = info.byte_size();
            let abs_end = abs_start + size;
            min_start = min_start.min(abs_start);
            max_end = max_end.max(abs_end);
            sum_sizes += size;
            spans.push((abs_start, size, info.dtype));
        }

        let aligned_start = align_down(min_start);
        let aligned_end = align_up(max_end);
        let contiguous_len = aligned_end - aligned_start;

        let (segments, total_buf_bytes, specs) = if contiguous_len <= sum_sizes + 1024 * 1024 {
            // Fast path: all 7 tensors are contiguous -> 1 single sequential read!
            let seg = DiskReadSegment {
                aligned_file_offset: aligned_start as u64,
                aligned_read_len: contiguous_len,
                dst_buf_offset: 0,
            };
            let specs: Vec<TensorSliceSpec> = spans
                .iter()
                .map(|&(abs_start, len, dtype)| TensorSliceSpec {
                    offset_in_buf: abs_start - aligned_start,
                    len,
                    dtype,
                })
                .collect();
            (vec![seg], contiguous_len, specs)
        } else {
            // Compact path: tensors have gaps in the GGUF -> read each tensor's
            // own 4096-byte-aligned span tightly into the buffer!
            let mut segments = Vec::with_capacity(7);
            let mut specs = Vec::with_capacity(7);
            let mut dst_cursor = 0usize;
            for &(abs_start, len, dtype) in &spans {
                let a_start = align_down(abs_start);
                let a_end = align_up(abs_start + len);
                let a_len = a_end - a_start;
                let head_pad = abs_start - a_start;
                segments.push(DiskReadSegment {
                    aligned_file_offset: a_start as u64,
                    aligned_read_len: a_len,
                    dst_buf_offset: dst_cursor,
                });
                specs.push(TensorSliceSpec {
                    offset_in_buf: dst_cursor + head_pad,
                    len,
                    dtype,
                });
                dst_cursor += a_len;
            }
            (segments, dst_cursor, specs)
        };

        Ok(Self {
            segments,
            total_buf_bytes,
            wq: specs[0],
            wk: specs[1],
            wv: specs[2],
            wo: specs[3],
            w_gate: specs[4],
            w_up: specs[5],
            w_down: specs[6],
        })
    }

    /// Creates a zero-copy `LayerWeights` view pointing into `buf` (which holds
    /// the freshly read disk bytes for this layer).
    pub fn bind_weights<'a>(
        &self,
        buf: &'a [u8],
        attn_norm: &'a [f32],
        ffn_norm: &'a [f32],
    ) -> LayerWeights<'a> {
        LayerWeights {
            attn_norm,
            wq: self.wq.view(buf),
            wk: self.wk.view(buf),
            wv: self.wv.view(buf),
            wo: self.wo.view(buf),
            ffn_norm,
            w_gate: self.w_gate.view(buf),
            w_up: self.w_up.view(buf),
            w_down: self.w_down.view(buf),
        }
    }
}

/// Cumulative I/O & overlap telemetry collected while streaming layers.
#[derive(Debug, Default, Clone)]
pub struct StreamStats {
    pub layers_streamed: usize,
    pub total_bytes_read: u64,
    /// Total time the background I/O thread spent inside `read_exact`.
    pub total_io_secs: f64,
    /// Total time the main compute thread sat stalled waiting for the next layer.
    pub total_wait_secs: f64,
    /// Total time the main compute thread spent executing Transformer layers.
    pub total_compute_secs: f64,
}

impl StreamStats {
    /// Raw SSD read throughput achieved by the background I/O thread (GB/s).
    pub fn ssd_gb_per_sec(&self) -> f64 {
        if self.total_io_secs > 0.0 {
            (self.total_bytes_read as f64 / 1e9) / self.total_io_secs
        } else {
            0.0
        }
    }

    /// Fraction of disk I/O time successfully hidden behind CPU compute (0–100%).
    pub fn io_hidden_pct(&self) -> f64 {
        if self.total_io_secs > 0.0 {
            ((1.0 - self.total_wait_secs / self.total_io_secs) * 100.0).clamp(0.0, 100.0)
        } else {
            0.0
        }
    }
}

/// Message sent from main thread -> background I/O thread.
struct ReadRequest {
    layer_idx: usize,
    buf: AlignedBuffer,
}

/// Message sent from background I/O thread -> main thread.
pub struct LoadedLayer {
    pub layer_idx: usize,
    pub buf: AlignedBuffer,
    pub io_secs: f64,
    pub bytes_read: usize,
}

/// Background double-buffered SSD layer streamer.
pub struct LayerStreamer {
    pub layouts: Vec<LayerDiskLayout>,
    pub buffer_ram_bytes: usize,
    free_bufs: Vec<AlignedBuffer>,
    req_tx: Option<Sender<ReadRequest>>,
    res_rx: Receiver<Result<LoadedLayer, String>>,
    worker: Option<JoinHandle<()>>,
}

impl LayerStreamer {
    /// Spawns the background I/O thread and allocates exactly 2 `AlignedBuffer`s
    /// sized to the largest layer in the model.
    pub fn new<P: AsRef<Path>>(
        model_path: P,
        gguf: &GgufFile,
        n_layers: usize,
        direct_io: bool,
    ) -> Result<Self, String> {
        let mut layouts = Vec::with_capacity(n_layers);
        let mut max_layer_bytes = 0usize;
        for l in 0..n_layers {
            let layout = LayerDiskLayout::from_gguf(gguf, l)?;
            max_layer_bytes = max_layer_bytes.max(layout.total_buf_bytes);
            layouts.push(layout);
        }

        // Open the model file for the background I/O thread.
        let file = open_direct_file(model_path.as_ref(), direct_io, true)?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("Failed to stat model file: {e}"))?
            .len();

        // Allocate the 2 ping-pong buffers (Buffer A & Buffer B).
        let buf_a = AlignedBuffer::new(max_layer_bytes);
        let buf_b = AlignedBuffer::new(max_layer_bytes);
        let buffer_ram_bytes = buf_a.len() + buf_b.len();

        let (req_tx, req_rx) = mpsc::channel::<ReadRequest>();
        let (res_tx, res_rx) = mpsc::channel::<Result<LoadedLayer, String>>();

        let worker_layouts = layouts.clone();
        let worker = thread::Builder::new()
            .name("nvme-streamer".into())
            .spawn(move || {
                io_worker_loop(file, file_len, worker_layouts, req_rx, res_tx);
            })
            .map_err(|e| format!("Failed to spawn I/O thread: {e}"))?;

        Ok(Self {
            layouts,
            buffer_ram_bytes,
            free_bufs: vec![buf_a, buf_b],
            req_tx: Some(req_tx),
            res_rx,
            worker: Some(worker),
        })
    }

    /// Asks the background I/O thread to start reading `layer_idx` into one of
    /// our 2 reusable buffers right now (non-blocking!).
    pub fn prefetch(&mut self, layer_idx: usize) {
        let buf = self
            .free_bufs
            .pop()
            .expect("No free buffer available — did you forget to call recycle()?");
        self.req_tx
            .as_ref()
            .unwrap()
            .send(ReadRequest { layer_idx, buf })
            .expect("I/O worker thread exited unexpectedly");
    }

    /// Waits for the next prefetched layer to finish reading from disk,
    /// returning `(LoadedLayer, wait_secs)`.
    pub fn recv_next(&self) -> Result<(LoadedLayer, f64), String> {
        let t0 = Instant::now();
        let loaded = self
            .res_rx
            .recv()
            .map_err(|_| "I/O worker channel closed".to_string())??;
        let wait_secs = t0.elapsed().as_secs_f64();
        Ok((loaded, wait_secs))
    }

    /// Returns a buffer to the free pool once the compute thread is done with it.
    pub fn recycle(&mut self, buf: AlignedBuffer) {
        self.free_bufs.push(buf);
    }
}

impl Drop for LayerStreamer {
    fn drop(&mut self) {
        // Dropping `req_tx` closes the channel, signaling the I/O thread to exit.
        self.req_tx.take();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

/// Opens a file with optional cross-platform unbuffered Direct I/O:
/// - **Windows:** `FILE_FLAG_NO_BUFFERING` (plus optional `FILE_FLAG_SEQUENTIAL_SCAN`)
/// - **Linux:** `O_DIRECT` (architecture-aware: `0x4000` on x86_64, `0x10000` on ARM64; falls back cleanly on `tmpfs`)
/// - **macOS:** `fcntl(fd, F_NOCACHE, 1)`
pub fn open_direct_file(path: &Path, direct_io: bool, sequential: bool) -> Result<File, String> {
    let mut opts = OpenOptions::new();
    opts.read(true);

    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
        const FILE_FLAG_SEQUENTIAL_SCAN: u32 = 0x0800_0000;
        let mut flags = 0u32;
        if direct_io {
            flags |= FILE_FLAG_NO_BUFFERING;
        }
        if sequential {
            flags |= FILE_FLAG_SEQUENTIAL_SCAN;
        }
        if flags != 0 {
            opts.custom_flags(flags);
        }
        opts.open(path)
            .map_err(|e| format!("Failed to open {} for streaming: {e}", path.display()))
    }

    #[cfg(target_os = "linux")]
    {
        let _ = sequential;
        if direct_io {
            use std::os::unix::fs::OpenOptionsExt;
            #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
            const O_DIRECT: i32 = 0x10000;
            #[cfg(not(any(target_arch = "aarch64", target_arch = "arm")))]
            const O_DIRECT: i32 = 0x4000;
            let mut direct_opts = OpenOptions::new();
            direct_opts.read(true).custom_flags(O_DIRECT);
            if let Ok(f) = direct_opts.open(path) {
                return Ok(f);
            }
        }
        opts.open(path)
            .map_err(|e| format!("Failed to open {} for streaming: {e}", path.display()))
    }

    #[cfg(target_os = "macos")]
    {
        let _ = sequential;
        let file = opts
            .open(path)
            .map_err(|e| format!("Failed to open {} for streaming: {e}", path.display()))?;
        if direct_io {
            use std::os::unix::io::AsRawFd;
            extern "C" {
                fn fcntl(fd: i32, cmd: i32, ...) -> i32;
            }
            const F_NOCACHE: i32 = 48;
            unsafe {
                let _ = fcntl(file.as_raw_fd(), F_NOCACHE, 1i32);
            }
        }
        Ok(file)
    }

    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    {
        let _ = (direct_io, sequential);
        opts.open(path)
            .map_err(|e| format!("Failed to open {} for streaming: {e}", path.display()))
    }
}

/// The background I/O thread loop: receives `(layer_idx, buf)`, seeks to the
/// layer's 4096-aligned disk offset, reads the full ~47 MB block in one shot,
/// and sends the filled buffer back to the compute thread.
fn io_worker_loop(
    mut file: File,
    file_len: u64,
    layouts: Vec<LayerDiskLayout>,
    req_rx: Receiver<ReadRequest>,
    res_tx: Sender<Result<LoadedLayer, String>>,
) {
    while let Ok(mut req) = req_rx.recv() {
        let layout = &layouts[req.layer_idx];
        let t0 = Instant::now();

        let res = (|| -> Result<usize, String> {
            let mut layer_total = 0usize;
            for seg in &layout.segments {
                file.seek(SeekFrom::Start(seg.aligned_file_offset))
                    .map_err(|e| format!("seek failed for layer {}: {e}", req.layer_idx))?;

                let target_len = seg.aligned_read_len;
                let dst = &mut req.buf.as_mut_slice()
                    [seg.dst_buf_offset..seg.dst_buf_offset + target_len];

                let mut total = 0usize;
                while total < target_len {
                    let n = file
                        .read(&mut dst[total..])
                        .map_err(|e| format!("read failed for layer {}: {e}", req.layer_idx))?;
                    if n == 0 {
                        if seg.aligned_file_offset + (total as u64) >= file_len {
                            break;
                        }
                        return Err(format!("Unexpected EOF reading layer {}", req.layer_idx));
                    }
                    total += n;
                    if seg.aligned_file_offset + (total as u64) >= file_len {
                        break;
                    }
                }
                layer_total += total;
            }
            Ok(layer_total)
        })();

        let io_secs = t0.elapsed().as_secs_f64();
        let msg = res.map(|bytes_read| LoadedLayer {
            layer_idx: req.layer_idx,
            buf: req.buf,
            io_secs,
            bytes_read,
        });

        if res_tx.send(msg).is_err() {
            break;
        }
    }
}
