//! # Distributed LAN Cluster Engine (`ssdllm worker` + `--workers`) — v2.1.0!
//!
//! Pipeline-Parallel LLM execution across multiple PCs over regular home Ethernet/Wi-Fi
//! using pure `std::net::TcpStream` (`TCP_NODELAY`) and `f16`-compressed hidden states:
//! - Only **4–8 KB** crosses the LAN per token (~0.3 ms/hop on 1 Gbps Ethernet!).
//! - Works across mixed hardware (Windows NVIDIA + Linux AMD + macOS Apple Silicon + CPU PCs).
//! - Supports both single-token decode AND batched prompt prefill (`bs = 1..8`).

use crate::gpu::GpuEngine;
use crate::math::{f16_to_f32, f32_to_f16};
use crate::model::{LlamaModel, RunState};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::Instant;

const MAGIC: &[u8; 4] = b"SSDC";
const OP_FORWARD: u8 = 1;

/// Metadata reported by a remote `ssdllm worker` on connect.
#[derive(Debug, Clone)]
pub struct WorkerInfo {
    pub addr: String,
    pub layer_start: usize,
    pub layer_end: usize,
    #[allow(dead_code)]
    pub dim: usize,
}

/// Runs a blocking cluster worker server on `0.0.0.0:<port>`, serving layers `layer_start..layer_end`.
pub fn run_worker(
    port: u16,
    layer_start: usize,
    layer_end: usize,
    model: &LlamaModel,
    gpu: Option<&GpuEngine>,
    state: &mut RunState,
) -> Result<(), String> {
    let bind_addr = format!("0.0.0.0:{port}");
    let listener =
        TcpListener::bind(&bind_addr).map_err(|e| format!("Failed to bind worker {bind_addr}: {e}"))?;
    let dim = model.config.dim;

    println!(
        "=== ssdllm Cluster Worker listening on {bind_addr} | Layers {layer_start}..{layer_end} ({}) ===",
        if let Some(g) = gpu {
            format!("GPU {} ({:.2} GB VRAM)", g.adapter_name, g.vram_bytes as f64 / 1e9)
        } else {
            "CPU RAM".to_string()
        }
    );
    println!("Waiting for coordinator (`--workers <this-ip>:{port}`)... Press Ctrl+C to stop.");

    let mut in_f32: Vec<f32> = Vec::new();
    let mut out_f32: Vec<f32> = Vec::new();
    let mut wire_buf: Vec<u8> = Vec::new();

    for incoming in listener.incoming() {
        let mut stream = match incoming {
            Ok(s) => s,
            Err(e) => {
                eprintln!("Worker accept error: {e}");
                continue;
            }
        };
        let peer = stream
            .peer_addr()
            .map(|a| a.to_string())
            .unwrap_or_else(|_| "unknown".to_string());
        let _ = stream.set_nodelay(true);
        println!("[Worker] Coordinator connected from {peer}");

        // Send 16-byte greeting: [MAGIC(4), layer_start(u32), layer_end(u32), dim(u32)]
        let mut hello = [0u8; 16];
        hello[0..4].copy_from_slice(MAGIC);
        hello[4..8].copy_from_slice(&(layer_start as u32).to_le_bytes());
        hello[8..12].copy_from_slice(&(layer_end as u32).to_le_bytes());
        hello[12..16].copy_from_slice(&(dim as u32).to_le_bytes());
        if stream.write_all(&hello).is_err() {
            continue;
        }

        let mut reqs = 0u64;
        loop {
            let mut hdr = [0u8; 9];
            if stream.read_exact(&mut hdr).is_err() {
                break;
            }
            let op = hdr[0];
            let pos = u32::from_le_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize;
            let bs = u32::from_le_bytes([hdr[5], hdr[6], hdr[7], hdr[8]]) as usize;
            if op != OP_FORWARD || bs == 0 || bs > 8 {
                eprintln!("[Worker] Invalid request op={op} bs={bs}");
                break;
            }

            let n_elems = bs * dim;
            wire_buf.resize(n_elems * 2, 0);
            if stream.read_exact(&mut wire_buf).is_err() {
                break;
            }
            in_f32.resize(n_elems, 0.0);
            for i in 0..n_elems {
                let bits = u16::from_le_bytes([wire_buf[i * 2], wire_buf[i * 2 + 1]]);
                in_f32[i] = f16_to_f32(bits);
            }

            out_f32.resize(n_elems, 0.0);
            if let Some(g) = gpu {
                if bs == 1 {
                    g.run_slice(&in_f32, pos, &mut out_f32);
                } else {
                    g.prefill_batch_hidden(&in_f32, pos, bs, &mut out_f32);
                }
            } else {
                for b in 0..bs {
                    state.x.copy_from_slice(&in_f32[b * dim..(b + 1) * dim]);
                    model.forward_layer_range_cpu(layer_start, layer_end, pos + b, state);
                    out_f32[b * dim..(b + 1) * dim].copy_from_slice(&state.x);
                }
            }

            for i in 0..n_elems {
                let bits = f32_to_f16(out_f32[i]).to_le_bytes();
                wire_buf[i * 2] = bits[0];
                wire_buf[i * 2 + 1] = bits[1];
            }
            let status = [0u8; 1];
            if stream.write_all(&status).is_err() || stream.write_all(&wire_buf).is_err() {
                break;
            }
            reqs += 1;
        }
        println!("[Worker] Coordinator {peer} disconnected after {reqs} forward passes.");
    }
    Ok(())
}

/// Connected chain of remote workers managed by the Coordinator node.
pub struct ClusterClient {
    workers: Vec<(WorkerInfo, TcpStream)>,
    wire_buf: Vec<u8>,
    pub total_hops: u64,
    pub total_wire_bytes: u64,
    pub total_net_secs: f64,
}

impl ClusterClient {
    /// Connects to a comma-separated list of worker addresses (`ip:port,ip2:port2`)
    /// and validates that their layer slices form a contiguous chain up to `total_layers`.
    pub fn connect(
        addrs: &[String],
        local_layer_end: usize,
        total_layers: usize,
        expected_dim: usize,
    ) -> Result<Self, String> {
        let mut workers = Vec::with_capacity(addrs.len());
        let mut expected_start = local_layer_end;

        for addr in addrs {
            let mut stream = TcpStream::connect(addr)
                .map_err(|e| format!("Failed to connect to worker {addr}: {e}"))?;
            let _ = stream.set_nodelay(true);

            let mut hello = [0u8; 16];
            stream
                .read_exact(&mut hello)
                .map_err(|e| format!("Worker {addr} handshake failed: {e}"))?;
            if &hello[0..4] != MAGIC {
                return Err(format!("Worker {addr} returned invalid magic header"));
            }
            let layer_start = u32::from_le_bytes([hello[4], hello[5], hello[6], hello[7]]) as usize;
            let layer_end = u32::from_le_bytes([hello[8], hello[9], hello[10], hello[11]]) as usize;
            let dim = u32::from_le_bytes([hello[12], hello[13], hello[14], hello[15]]) as usize;

            if dim != expected_dim {
                return Err(format!(
                    "Worker {addr} dim mismatch: worker has {dim}, coordinator has {expected_dim}"
                ));
            }
            if layer_start != expected_start {
                return Err(format!(
                    "Cluster layer gap at {addr}: expected layer_start={expected_start}, worker serves {layer_start}..{layer_end}"
                ));
            }
            expected_start = layer_end;
            workers.push((
                WorkerInfo {
                    addr: addr.clone(),
                    layer_start,
                    layer_end,
                    dim,
                },
                stream,
            ));
        }

        if expected_start != total_layers {
            return Err(format!(
                "Cluster layers incomplete: covered 0..{expected_start}, but model has {total_layers} layers"
            ));
        }

        Ok(Self {
            workers,
            wire_buf: Vec::new(),
            total_hops: 0,
            total_wire_bytes: 0,
            total_net_secs: 0.0,
        })
    }

    pub fn summary(&self) -> String {
        self.workers
            .iter()
            .map(|(w, _)| format!("{} [{}..{}]", w.addr, w.layer_start, w.layer_end))
            .collect::<Vec<_>>()
            .join(" -> ")
    }

    /// Forwards `xs` (`bs * dim` floats) sequentially through all connected remote workers in-place!
    pub fn forward_workers(&mut self, xs: &mut [f32], pos: usize, bs: usize) -> Result<(), String> {
        let n_elems = xs.len();
        self.wire_buf.resize(n_elems * 2, 0);

        for (info, stream) in &mut self.workers {
            let t0 = Instant::now();
            for i in 0..n_elems {
                let bits = f32_to_f16(xs[i]).to_le_bytes();
                self.wire_buf[i * 2] = bits[0];
                self.wire_buf[i * 2 + 1] = bits[1];
            }
            let mut hdr = [0u8; 9];
            hdr[0] = OP_FORWARD;
            hdr[1..5].copy_from_slice(&(pos as u32).to_le_bytes());
            hdr[5..9].copy_from_slice(&(bs as u32).to_le_bytes());

            stream
                .write_all(&hdr)
                .and_then(|_| stream.write_all(&self.wire_buf))
                .map_err(|e| format!("Worker {} send failed: {e}", info.addr))?;

            let mut status = [0u8; 1];
            stream
                .read_exact(&mut status)
                .and_then(|_| stream.read_exact(&mut self.wire_buf))
                .map_err(|e| format!("Worker {} recv failed: {e}", info.addr))?;
            if status[0] != 0 {
                return Err(format!("Worker {} returned error status {}", info.addr, status[0]));
            }

            for i in 0..n_elems {
                let bits = u16::from_le_bytes([self.wire_buf[i * 2], self.wire_buf[i * 2 + 1]]);
                xs[i] = f16_to_f32(bits);
            }

            self.total_hops += 1;
            self.total_wire_bytes += (9 + 1 + n_elems * 4) as u64;
            self.total_net_secs += t0.elapsed().as_secs_f64();
        }
        Ok(())
    }
}
