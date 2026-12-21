//! # Upgrade 3: Custom SSD-Optimized Contiguous Expert Pack (`.ssdexp`)
//!
//! ## Why Repack GGUF Experts for NVMe Streaming?
//!
//! In a standard `.gguf` file, an MoE expert's 3 weight matrices (`gate`, `up`,
//! `down`) live in **3 separate 3D tensors** tens of megabytes apart! That means
//! every cold-expert cache miss requires **3 separate disk seeks** + **CPU
//! repacking** into GPU SoA layout before uploading to VRAM.
//!
//! `ssdllm pack model.gguf model.ssdexp` creates a companion **SSD-optimized**
//! binary file where every expert `(layer, expert_id)` is stored:
//! 1. **Contiguously** (`[gate_soa | up_soa | down_soa]`) in ONE single block.
//! 2. **4096-byte sector-aligned** (ready for Windows `FILE_FLAG_NO_BUFFERING`).
//! 3. **Pre-packed in GPU SoA format** (ZERO CPU repacking on load!).
//!
//! Result: **1 single sequential NVMe read -> direct `queue.write_buffer` to GPU!**

use crate::gguf::{GgmlType, GgufFile};
use crate::gpu_moe::{pack_quant_into, soa_packed_bytes};
use crate::moe::ExpertKey;
use crate::streamer::{AlignedBuffer, SECTOR_SIZE};
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};
use std::time::Instant;

const MAGIC: &[u8; 8] = b"SSDEXP02";

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct PackHeader {
    pub n_layers: usize,
    pub n_experts: usize,
    pub gate_bytes: usize,
    pub up_bytes: usize,
    pub down_dtypes: Vec<GgmlType>,
    pub down_bytes: Vec<usize>,
    pub slot_aligned_bytes: usize,
    pub stripe_count: usize,
    pub stripe_idx: usize,
}

/// Packs all MoE experts from `gguf_path` into one or more comma-separated,
/// contiguous, 4096-byte-aligned GPU SoA `.ssdexp` files (Multi-SSD Striping!).
/// Example (2-drive stripe across C: NVMe + F: SATA SSD):
///   `ssdllm pack models/model.gguf models/m_p0.ssdexp,F:\m_p1.ssdexp`
pub fn pack_moe_experts<P1: AsRef<Path>>(
    gguf_path: P1,
    out_spec: &str,
) -> Result<(), String> {
    let t0 = Instant::now();
    let gguf = GgufFile::open(gguf_path.as_ref())?;
    let arch = gguf.get_str("general.architecture").unwrap_or("llama");
    let n_layers = gguf.get_u32(&format!("{arch}.block_count"))? as usize;
    let dim = gguf.get_u32(&format!("{arch}.embedding_length"))? as usize;
    let hidden_dim = gguf
        .get_u32(&format!("{arch}.expert_feed_forward_length"))
        .or_else(|_| gguf.get_u32(&format!("{arch}.feed_forward_length")))?
        as usize;
    let n_experts = gguf.get_u32(&format!("{arch}.expert_count")).unwrap_or(0) as usize;
    if n_experts == 0 {
        return Err("Model is not a Mixture-of-Experts (expert_count == 0)".to_string());
    }

    let gate_dtype = gguf.tensors["blk.0.ffn_gate_exps.weight"].dtype;
    let up_dtype = gguf.tensors["blk.0.ffn_up_exps.weight"].dtype;
    let gate_bytes = soa_packed_bytes(dim * hidden_dim, gate_dtype);
    let up_bytes = soa_packed_bytes(dim * hidden_dim, up_dtype);

    let mut down_dtypes = Vec::with_capacity(n_layers);
    let mut down_bytes = Vec::with_capacity(n_layers);
    let mut max_down_bytes = 0usize;
    for l in 0..n_layers {
        let dt = gguf.tensors[&format!("blk.{l}.ffn_down_exps.weight")].dtype;
        let db = soa_packed_bytes(hidden_dim * dim, dt);
        down_dtypes.push(dt);
        down_bytes.push(db);
        max_down_bytes = max_down_bytes.max(db);
    }

    let raw_slot = gate_bytes + up_bytes + max_down_bytes;
    let slot_aligned_bytes = ((raw_slot + SECTOR_SIZE - 1) / SECTOR_SIZE) * SECTOR_SIZE;

    let out_paths: Vec<&str> = out_spec
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    if out_paths.is_empty() {
        return Err("No output .ssdexp path provided".to_string());
    }
    let stripe_count = out_paths.len();

    println!(
        "Packing {} layers x {} experts ({} total) -> {} ({} drive{})",
        n_layers,
        n_experts,
        n_layers * n_experts,
        out_spec,
        stripe_count,
        if stripe_count > 1 { "s STRIPED!" } else { "" }
    );
    println!(
        "Each expert: gate={:.2} MB + up={:.2} MB + down<={:.2} MB => 4096B-aligned slot = {:.2} MB",
        gate_bytes as f64 / 1e6,
        up_bytes as f64 / 1e6,
        max_down_bytes as f64 / 1e6,
        slot_aligned_bytes as f64 / 1e6
    );

    let mut writers: Vec<BufWriter<File>> = Vec::with_capacity(stripe_count);
    for (s_idx, p) in out_paths.iter().enumerate() {
        let out_file = File::create(p).map_err(|e| format!("Failed to create {p}: {e}"))?;
        let mut w = BufWriter::with_capacity(4 * 1024 * 1024, out_file);
        let mut hdr = vec![0u8; SECTOR_SIZE];
        hdr[0..8].copy_from_slice(MAGIC);
        hdr[8..12].copy_from_slice(&(n_layers as u32).to_le_bytes());
        hdr[12..16].copy_from_slice(&(n_experts as u32).to_le_bytes());
        hdr[16..20].copy_from_slice(&(gate_bytes as u32).to_le_bytes());
        hdr[20..24].copy_from_slice(&(up_bytes as u32).to_le_bytes());
        hdr[24..32].copy_from_slice(&(slot_aligned_bytes as u64).to_le_bytes());
        for l in 0..n_layers {
            let base = 32 + l * 8;
            hdr[base..base + 4].copy_from_slice(&(down_dtypes[l] as u32).to_le_bytes());
            hdr[base + 4..base + 8].copy_from_slice(&(down_bytes[l] as u32).to_le_bytes());
        }
        // Store multi-SSD stripe metadata in reserved tail of the 4096B header (backward-compatible!)
        hdr[4088..4092].copy_from_slice(&(stripe_count as u32).to_le_bytes());
        hdr[4092..4096].copy_from_slice(&(s_idx as u32).to_le_bytes());
        w.write_all(&hdr).map_err(|e| format!("Header write failed: {e}"))?;
        writers.push(w);
    }

    // Stream and repack every expert round-robin across all stripe drives
    let mut g_buf = Vec::new();
    let mut u_buf = Vec::new();
    let mut d_buf = Vec::new();
    let pad_zeros = vec![0u8; slot_aligned_bytes];

    for l in 0..n_layers {
        let (gi, g_all) = gguf.tensor_bytes(&format!("blk.{l}.ffn_gate_exps.weight"))?;
        let (ui, u_all) = gguf.tensor_bytes(&format!("blk.{l}.ffn_up_exps.weight"))?;
        let (di, d_all) = gguf.tensor_bytes(&format!("blk.{l}.ffn_down_exps.weight"))?;
        let g_stride = g_all.len() / n_experts;
        let u_stride = u_all.len() / n_experts;
        let d_stride = d_all.len() / n_experts;

        for e in 0..n_experts {
            pack_quant_into(&g_all[e * g_stride..(e + 1) * g_stride], gi.dtype, &mut g_buf);
            pack_quant_into(&u_all[e * u_stride..(e + 1) * u_stride], ui.dtype, &mut u_buf);
            pack_quant_into(&d_all[e * d_stride..(e + 1) * d_stride], di.dtype, &mut d_buf);

            let gb = u32_as_bytes(&g_buf);
            let ub = u32_as_bytes(&u_buf);
            let db = u32_as_bytes(&d_buf);
            let written = gb.len() + ub.len() + db.len();
            let pad = slot_aligned_bytes - written;

            let global_idx = l * n_experts + e;
            let w = &mut writers[global_idx % stripe_count];
            w.write_all(gb).map_err(|e| e.to_string())?;
            w.write_all(ub).map_err(|e| e.to_string())?;
            w.write_all(db).map_err(|e| e.to_string())?;
            if pad > 0 {
                w.write_all(&pad_zeros[..pad]).map_err(|e| e.to_string())?;
            }
        }
    }
    for w in &mut writers {
        w.flush().map_err(|e| e.to_string())?;
    }

    let total_gb = (SECTOR_SIZE * stripe_count + n_layers * n_experts * slot_aligned_bytes) as f64 / 1e9;
    println!(
        "Done! Wrote {:.2} GB in {:.2} s ({:.2} GB/s)",
        total_gb,
        t0.elapsed().as_secs_f64(),
        total_gb / t0.elapsed().as_secs_f64().max(1e-6)
    );
    Ok(())
}

/// Fast 1-read-per-expert reader over an `.ssdexp` file (optional Direct I/O!).
pub struct PackedExpertReader {
    pub header: PackHeader,
    file: File,
    io_buf: AlignedBuffer,
}

impl PackedExpertReader {
    pub fn open<P: AsRef<Path>>(path: P, direct_io: bool) -> Result<Self, String> {
        let mut file = crate::streamer::open_direct_file(path.as_ref(), direct_io, false)?;

        let mut hdr_buf = AlignedBuffer::new(SECTOR_SIZE);
        file.read_exact(hdr_buf.as_mut_slice())
            .map_err(|e| format!("Failed to read .ssdexp header: {e}"))?;
        let hdr = hdr_buf.as_slice();
        if &hdr[0..8] != MAGIC {
            return Err("Invalid .ssdexp magic bytes".to_string());
        }

        let n_layers = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
        let n_experts = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
        let gate_bytes = u32::from_le_bytes(hdr[16..20].try_into().unwrap()) as usize;
        let up_bytes = u32::from_le_bytes(hdr[20..24].try_into().unwrap()) as usize;
        let slot_aligned_bytes = u64::from_le_bytes(hdr[24..32].try_into().unwrap()) as usize;

        let mut down_dtypes = Vec::with_capacity(n_layers);
        let mut down_bytes = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let base = 32 + l * 8;
            let dt = GgmlType::from_u32(u32::from_le_bytes(hdr[base..base + 4].try_into().unwrap()));
            let db = u32::from_le_bytes(hdr[base + 4..base + 8].try_into().unwrap()) as usize;
            down_dtypes.push(dt);
            down_bytes.push(db);
        }

        let raw_sc = u32::from_le_bytes(hdr[4088..4092].try_into().unwrap()) as usize;
        let stripe_count = if raw_sc == 0 { 1 } else { raw_sc };
        let stripe_idx = u32::from_le_bytes(hdr[4092..4096].try_into().unwrap()) as usize;

        let io_buf = AlignedBuffer::new(slot_aligned_bytes);
        Ok(Self {
            header: PackHeader {
                n_layers,
                n_experts,
                gate_bytes,
                up_bytes,
                down_dtypes,
                down_bytes,
                slot_aligned_bytes,
                stripe_count,
                stripe_idx,
            },
            file,
            io_buf,
        })
    }

    /// Reads an ENTIRE pre-packed GPU SoA expert in **ONE single 4096-byte-aligned
    /// sequential NVMe read** — returning `(gate_u32, up_u32, down_u32, down_dtype, bytes_read, io_secs)`.
    pub fn read_expert_soa(
        &mut self,
        key: ExpertKey,
    ) -> (Vec<u32>, Vec<u32>, Vec<u32>, GgmlType, usize, f64) {
        let t0 = Instant::now();
        let global_idx = key.layer * self.header.n_experts + key.expert;
        let local_slot = global_idx / self.header.stripe_count;
        let offset = (SECTOR_SIZE + local_slot * self.header.slot_aligned_bytes) as u64;
        self.file
            .seek(SeekFrom::Start(offset))
            .expect(".ssdexp seek failed");
        self.file
            .read_exact(self.io_buf.as_mut_slice())
            .expect(".ssdexp read failed");
        let io_secs = t0.elapsed().as_secs_f64();

        let data = self.io_buf.as_slice();
        let gb = self.header.gate_bytes;
        let ub = self.header.up_bytes;
        let db = self.header.down_bytes[key.layer];

        let gate = bytes_to_u32_vec(&data[0..gb]);
        let up = bytes_to_u32_vec(&data[gb..gb + ub]);
        let down = bytes_to_u32_vec(&data[gb + ub..gb + ub + db]);
        let dt = self.header.down_dtypes[key.layer];

        (gate, up, down, dt, self.header.slot_aligned_bytes, io_secs)
    }
}

#[inline]
fn u32_as_bytes(s: &[u32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}

#[inline]
fn bytes_to_u32_vec(b: &[u8]) -> Vec<u32> {
    let mut out = vec![0u32; b.len() / 4];
    unsafe {
        std::ptr::copy_nonoverlapping(b.as_ptr(), out.as_mut_ptr() as *mut u8, b.len());
    }
    out
}

/// Message returned by the async `.ssdexp` background I/O thread.
pub struct PackedLoadedMsg {
    pub key: ExpertKey,
    pub weight: f32,
    pub gate: Vec<u32>,
    pub up: Vec<u32>,
    pub down: Vec<u32>,
    pub down_dtype: GgmlType,
    pub bytes_read: usize,
    pub io_secs: f64,
}

/// Multi-SSD Striped Async Direct-I/O Loader!
/// Spawns **1 dedicated Direct-I/O worker thread per SSD** (e.g. `C:` NVMe + `F:` SATA SSD),
/// routing each expert `(layer, expert)` to `drive = (layer * n_experts + expert) % num_drives`
/// so multiple physical SSDs read cold experts simultaneously in parallel!
pub struct AsyncPackedExpertLoader {
    req_txs: Vec<Option<Sender<(ExpertKey, f32)>>>,
    res_rx: Receiver<PackedLoadedMsg>,
    workers: Vec<JoinHandle<()>>,
    n_experts: usize,
}

impl AsyncPackedExpertLoader {
    pub fn open<P: AsRef<Path>>(path_spec: P, direct_io: bool) -> Result<Self, String> {
        let spec_str = path_spec.as_ref().to_string_lossy();
        let paths: Vec<&str> = spec_str
            .split(',')
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect();
        if paths.is_empty() {
            return Err("Empty --expert-pack path".to_string());
        }

        let (res_tx, res_rx) = mpsc::channel::<PackedLoadedMsg>();
        let mut req_txs = Vec::with_capacity(paths.len());
        let mut workers = Vec::with_capacity(paths.len());
        let mut n_experts = 0usize;

        for (idx, p) in paths.iter().enumerate() {
            let mut reader = PackedExpertReader::open(p, direct_io)?;
            if reader.header.stripe_count != paths.len() {
                return Err(format!(
                    "{p} was packed for {} stripe(s), but {} path(s) were passed to --expert-pack",
                    reader.header.stripe_count,
                    paths.len()
                ));
            }
            if reader.header.stripe_idx != idx {
                return Err(format!(
                    "{p} is stripe #{}, expected stripe #{} (check path order!)",
                    reader.header.stripe_idx, idx
                ));
            }
            n_experts = reader.header.n_experts;

            let (req_tx, req_rx) = mpsc::channel::<(ExpertKey, f32)>();
            let tx_clone = res_tx.clone();
            let worker = thread::Builder::new()
                .name(format!("ssdexp-drive-{idx}"))
                .spawn(move || {
                    while let Ok((key, weight)) = req_rx.recv() {
                        let (gate, up, down, down_dtype, bytes_read, io_secs) =
                            reader.read_expert_soa(key);
                        if tx_clone
                            .send(PackedLoadedMsg {
                                key,
                                weight,
                                gate,
                                up,
                                down,
                                down_dtype,
                                bytes_read,
                                io_secs,
                            })
                            .is_err()
                        {
                            break;
                        }
                    }
                })
                .map_err(|e| format!("Failed to spawn .ssdexp I/O thread {idx}: {e}"))?;

            req_txs.push(Some(req_tx));
            workers.push(worker);
        }

        Ok(Self {
            req_txs,
            res_rx,
            workers,
            n_experts,
        })
    }

    pub fn num_drives(&self) -> usize {
        self.req_txs.len()
    }

    pub fn enqueue(&self, key: ExpertKey, weight: f32) {
        let drive = (key.layer * self.n_experts + key.expert) % self.req_txs.len();
        self.req_txs[drive]
            .as_ref()
            .unwrap()
            .send((key, weight))
            .expect(".ssdexp I/O thread exited unexpectedly");
    }

    pub fn recv(&self) -> (PackedLoadedMsg, f64) {
        let t0 = Instant::now();
        let msg = self
            .res_rx
            .recv()
            .expect(".ssdexp I/O thread channel closed");
        (msg, t0.elapsed().as_secs_f64())
    }
}

impl Drop for AsyncPackedExpertLoader {
    fn drop(&mut self) {
        for tx in &mut self.req_txs {
            tx.take();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}
