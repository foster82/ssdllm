# ssdllm — Learning Guide & Roadmap

`ssdllm` is a from-scratch LLM inference engine written in Rust, designed to teach every single piece of how an LLM runs and to experiment with **SSD-streamed inference** for models larger than RAM/VRAM.

## Your Hardware Profile

Understanding your hardware is half of building a fast inference engine:

| Component | Spec | Bandwidth (approx) | Role in `ssdllm` |
|---|---|---|---|
| **GPU** | NVIDIA GTX 1060 6GB (Pascal) | ~192 GB/s VRAM | Hot layers / hot MoE experts / KV cache |
| **RAM** | 32 GB DDR3 | ~25–30 GB/s | Warm layer / expert cache, pinned DMA buffers |
| **SSD (C:)** | Crucial P3 500GB NVMe | ~3.5 GB/s seq read | Cold model weights (async prefetched) |
| **CPU** | Intel Core i7-4790K (4C/8T, AVX2 + FMA) | — | Orchestration, CPU fallback, baseline engine |

### Why Bandwidth Matters Most
Generating **1 token** in a dense LLM requires reading almost **every weight** in the model once:
- A 1.1B Q8_0 model is **~1.17 GB**.
- On 25 GB/s RAM, theoretical max speed is `25 / 1.17 ≈ 21 tok/s` (in practice ~10–18 tok/s with CPU overhead).
- On a 3.5 GB/s NVMe SSD, streaming a 1.17 GB model directly from disk tops out at `~3 tok/s`.
- On a 70B Q4 model (~40 GB), streaming *every* weight from NVMe would be `3.5 / 40 ≈ 0.09 tok/s` — **unless** you use **Mixture-of-Experts (MoE)** where only ~3–10% of weights are active per token, plus **smart caching + async prefetching**.

That is the core thesis of `ssdllm`.

---

## How an LLM Runs (The 4 Pieces We Build First)

```
Prompt text
   │
   ▼
[1. Tokenizer]  ("Hello world" -> [1, 15043, 3186])
   │
   ▼
[2. GGUF Reader] (Memory-maps weights on disk: embeddings, Q/K/V/O, FFN, norms)
   │
   ▼
[3. Transformer Forward Pass] (Repeated for each token)
   │   ├── Token Embedding lookup
   │   ├── For each layer 0..N:
   │   │     ├── RMSNorm
   │   │     ├── Multi-Head / Grouped-Query Attention + RoPE + KV Cache
   │   │     ├── Residual add
   │   │     ├── RMSNorm
   │   │     ├── SwiGLU Feed-Forward Network (Gate, Up, Down)
   │   │     └── Residual add
   │   ├── Final RMSNorm
   │   └── Output projection -> Logits (score for every word in vocabulary)
   │
   ▼
[4. Sampler] (Picks next token from logits: greedy / top-p / temperature)
   │
   ▼
Decoded text
```

---

## Roadmap

1. **Milestone 1 (Current):** Pure-Rust CPU engine for GGUF Llama-family models (starting with TinyLlama 1.1B Q8_0). Zero magic libraries — we write the GGUF parser, BPE tokenizer, Q8_0 dequantization + dot product, RoPE, GQA, KV cache, SwiGLU, and sampler ourselves.
2. **Milestone 2 (SSD Streaming):** Replace passive OS `mmap` with explicit async NVMe prefetcher (double-buffered layer streaming: read layer `L+1` from SSD while computing layer `L`), plus benchmarks comparing `mmap` vs async streaming.
3. **Milestone 3 (GPU Acceleration):** Offload matrix-vector products to your GTX 1060 6GB (via Vulkan/wgpu or CUDA) and split layers across VRAM + RAM + NVMe.
4. **Milestone 4 (MoE Expert Caching & Prediction):** Support MoE architectures (e.g. Mixtral / Qwen-MoE / DeepSeek), keep hot experts in VRAM/RAM, and prefetch cold experts from NVMe ahead of time.

---

## Milestone 2 Completed: Double-Buffered Async NVMe Layer Streamer

Implemented in [src/streamer.rs](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/streamer.rs) and wired into [src/model.rs](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/model.rs) and [src/main.rs](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/main.rs).

### What We Built
1. **Single-Read Contiguous Layer Layout (`LayerDiskLayout`):**
   - Inspecting TinyLlama's GGUF file showed that all 7 weight matrices of each Transformer block (`attn_q`, `attn_k`, `attn_v`, `attn_output`, `ffn_gate`, `ffn_up`, `ffn_down`) sit **contiguously on disk** (~46.8 MB per layer).
   - Instead of 7 separate seeks, `LayerStreamer` fetches an entire layer in **one sequential disk read**.
2. **4096-Byte Aligned Buffers (`AlignedBuffer`) + Windows Direct I/O (`--direct-io`):**
   - Windows `FILE_FLAG_NO_BUFFERING` bypasses the OS file cache so reads come straight off the NVMe SSD via DMA (preventing giant models from thrashing your 32 GB Windows page cache and letting us measure *true* SSD speed).
   - Enforces all 3 OS rules: 4096-byte aligned file offset, 4096-byte aligned read length, and 4096-byte aligned RAM buffer address.
3. **Ping-Pong Double Buffering (`LayerStreamer`):**
   - Allocates only **2 reusable layer buffers** in RAM (**93.6 MB** total instead of 1,171 MB — a **12.5× RAM reduction** that stays constant even on a 70 GB model).
   - Runs a background `nvme-streamer` OS thread: while the CPU computes Layer `L` from Buffer A, the I/O thread reads Layer `L+1` into Buffer B.
4. **Live Overlap Telemetry (`StreamStats`):**
   - Measures raw SSD read speed (GB/s), per-layer compute time, per-layer CPU stall time, and the exact percentage of disk I/O hidden behind compute.

### Real Benchmarks on Your PC (TinyLlama 1.1B Q8_0, 32 tokens)

| Mode | Weight RAM | Decode Speed | Effective BW | Raw I/O Speed | Compute / Layer | CPU Wait / Layer | I/O Hidden |
|---|---:|---:|---:|---:|---:|---:|---:|
| `--mode mmap` (warm RAM) | 1,171 MB | **8.81 tok/s** | 9.68 GB/s | — | ~5.5 ms | 0 ms | — |
| `--mode stream` (OS-buffered) | **93.6 MB** | **2.35 tok/s** | 2.58 GB/s | 2.42 GB/s | 5.51 ms | 14.15 ms | **26.8%** |
| `--mode stream --direct-io` (unbuffered NVMe) | **93.6 MB** | **0.68 tok/s** | 0.75 GB/s | 0.69 GB/s | 8.14 ms | 60.43 ms | **11.3%** |

### Key Engineering Takeaways From Our Numbers
- **Exact correctness:** All 3 modes generate bit-for-bit identical text because they share the exact same `compute_layer` math.
- **Why `--direct-io` measured 0.69 GB/s on your Crucial P3 NVMe:** Two real hardware factors:
  1. Single-request **Queue Depth 1 (QD1)** sequential reads leave the NVMe controller partially idle (higher queue depth / parallel chunk reads push NVMe speed higher).
  2. The **i7-4790K / Z97 platform (2014)** M.2 slot is typically wired at **PCIe 2.0 x2 (~1.0 GB/s theoretical, ~0.7–0.8 GB/s real-world)** rather than PCIe 3.0 x4.
- **Why this proves the hybrid + MoE architecture is essential:**
  - Computing a layer takes only **5.5–8.1 ms**, while streaming a full dense layer from unbuffered SSD takes **68 ms**.
  - Streaming *every* layer of a dense model from SSD will always be I/O-bound.
  - To get fast speed on huge models, the engine must **tier weights across VRAM (6 GB) + RAM (32 GB) + NVMe SSD** (keeping hot layers/experts pinned in VRAM/RAM, and only streaming cold layers or active MoE experts from SSD!).

---

## Milestone 3 Completed: GTX 1060 6GB GPU Compute (`wgpu` / Vulkan) + 3-Tier Engine

Implemented in [src/shaders.wgsl](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/shaders.wgsl) and [src/gpu.rs](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/gpu.rs), and unified into `forward_tiered` in [src/model.rs](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/model.rs).

### What We Built
1. **4 Custom WGSL Compute Shaders ([src/shaders.wgsl](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/shaders.wgsl)):**
   - `q8_0_matvec` — Assigns 1 workgroup (64 threads) per output row; each thread strides across 32-weight quantized blocks using hardware `extractBits` sign-extension, then reduces partial sums in on-chip workgroup shared memory.
   - `rmsnorm` — 256-thread workgroup reduction for RMSNorm directly in VRAM.
   - `swiglu` — `gate[i] = silu(gate[i]) * up[i]` in VRAM.
   - `vec_add` — Residual `x += delta` in VRAM.
2. **4-Byte-Aligned Q8_0 VRAM Packing ([src/gpu.rs](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/gpu.rs)):**
   - GGUF `Q8_0` blocks are 34 bytes (`2B f16 scale + 32B i8`), which isn't 4-byte aligned for GPU `u32` storage buffers.
   - At startup, `upload_q8_matrix` repacks each block to 36 bytes (`1 f32 scale + 8 u32 words`), adding only +5.8% VRAM (`1.16 GB` total for TinyLlama) while eliminating unaligned reads and `f16` conversion inside the inner GPU loop.
3. **True 3-Tier Execution (`VRAM → RAM → NVMe`):**
   - `--gpu-layers K` pins layers `0..K` in **GTX 1060 VRAM** (plus `output.weight` when `K >= n_layers`).
   - Remaining layers `K..N` automatically run on **CPU RAM** (`--mode mmap`) or stream from **NVMe SSD** (`--mode stream [--direct-io]`).
   - When transitioning from the last GPU layer to the first NVMe layer, `forward_tiered` starts prefetching layer `K` from disk *while* the GTX 1060 finishes layer `K-1`'s FFN.

### Complete Benchmark Comparison (TinyLlama 1.1B Q8_0 on Your PC)

| Configuration | VRAM | Weight RAM | Decode Speed | Effective BW | Speedup vs Direct NVMe |
|---|---:|---:|---:|---:|---:|
| `--gpu-layers 22` (Full GTX 1060 Vulkan) | 1.16 GB | ~0 MB | **26.60 tok/s** | **29.24 GB/s** | **39.1×** |
| `--gpu-layers 11 --mode mmap` (50% GPU + 50% RAM) | 0.55 GB | ~585 MB | **12.03 tok/s** | 13.22 GB/s | **17.7×** |
| `--mode mmap` (100% CPU RAM) | 0 MB | 1,171 MB | **8.81 tok/s** | 9.68 GB/s | **13.0×** |
| `--mode stream` (Async Ping-Pong, OS-buffered) | 0 MB | 93.6 MB | **2.35 tok/s** | 2.58 GB/s | **3.5×** |
| `--gpu-layers 11 --mode stream --direct-io` (50% GPU + 50% NVMe) | 0.55 GB | 93.6 MB | **1.26 tok/s** | 1.39 GB/s | **1.9×** |
| `--mode stream --direct-io` (100% Unbuffered NVMe) | 0 MB | 93.6 MB | **0.68 tok/s** | 0.75 GB/s | 1.0× |

### Why Full GPU Hit 26.6 tok/s (and How to Push It Past 80+ tok/s)
- Right now, RoPE + KV Cache + Attention still run on the CPU, which means `22` GPU→CPU synchronization round-trips per token (~1 ms each on Windows WDDM).
- Moving Attention + KV Cache into WGSL on the GPU drops that from **22 syncs/token down to 1 sync/token**, unlocking much more of the GTX 1060's 192 GB/s VRAM bandwidth.

---

## Milestone 3.5 Completed: Full-GPU Attention + KV Cache (1 Submit Per Token!)

Upgraded [src/shaders.wgsl](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/shaders.wgsl) and [src/gpu.rs](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/gpu.rs) so **RoPE**, **KV Cache**, and **Grouped-Query Multi-Head Attention** all execute directly in GTX 1060 VRAM.

### What Changed
1. **`rope_and_kv_write` shader:** Rotates all Q and K pairs in parallel and writes K and V directly into per-layer VRAM KV caches (`+92 MB` VRAM total for TinyLlama at `max_seq_len = 2048`).
2. **`gqa_attention` shader:** Launches 1 workgroup of 64 threads per Q head (`32` workgroups in parallel), computing Q·K scores, shared-memory softmax, and coalesced weighted V sums right inside VRAM.
3. **1 Single Vulkan Submission Per Token:** All 22 layers + output head are recorded into a single `CommandEncoder` and submitted once per token — eliminating 21 per-layer GPU→CPU fence waits.

### Results & A Textbook GPU Engineering Discovery
- **Full GPU (`--gpu-layers 22`, 128 tokens):** **29.00 tok/s** (**31.88 GB/s effective**), up from 26.60 tok/s, using `1.26 GB` VRAM — bit-for-bit identical output.
- **Hybrid 50/50 (`--gpu-layers 11 --mode mmap`):** **12.54 tok/s** (`13.78 GB/s effective`).

**Why did removing 21 CPU syncs only gain +2.4 tok/s (still ~32 GB/s out of 192 GB/s GDDR5)?**
That experiment just isolated the **true GPU bottleneck**: **non-coalesced stride-9 memory reads** in `q8_0_matvec`!
- In `q8_0_matvec`, thread `0` reads block `0` (word `0`), thread `1` reads block `1` (word `9`), thread `2` reads block `2` (word `18`), etc.
- Adjacent threads in a 32-thread NVIDIA warp jump **36 bytes apart** on every load instead of reading adjacent 4-byte words (`word 0, 1, 2, ...`).
- Fixing that memory coalescing (having 8 adjacent threads cooperatively read the 8 consecutive `u32` words of each block) is a classic GPU optimization that can multiply VRAM bandwidth by **3–4×** (toward ~100+ tok/s on a GTX 1060 6GB).

### Coalesced SoA Optimization — **3.14× Speedup (91.05 tok/s, 100.08 GB/s!)**
We repacked each GPU weight matrix from **Array-of-Structures (AoS)** (`[scale, q0..q7, scale, q0..q7, ...]`) into **Structure-of-Arrays (SoA)** (`[all scales..., all quants...]`) inside the exact same buffer (`0` extra VRAM bytes!), and updated `q8_0_matvec` to `@workgroup_size(128)` with `vec4<f32>` vector loads:

- **Before (AoS, stride-9 reads):** `29.00 tok/s` (`31.88 GB/s` effective)
- **After (SoA, 100% coalesced 128-byte warp bursts):** **`91.05 tok/s`** (**`100.08 GB/s`** effective!) — **10.3× faster than CPU `mmap`**, **134× faster than unbuffered NVMe**, bit-for-bit identical output, and already exceeding 52% of the GTX 1060's theoretical GDDR5 bandwidth peak in pure portable Vulkan/WGSL!

---

## Milestone 4 Completed: Mixture-of-Experts (MoE) Hot-Expert LRU Cache & Direct NVMe Streaming

Implemented in [src/moe.rs](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/moe.rs), [src/tokenizer.rs](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/tokenizer.rs), [src/math.rs](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/math.rs), and [src/model.rs](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/model.rs), and validated on **OLMoE-1B-7B-0924-Instruct (Q4_0, 3.94 GB, 64 experts / 8 active per layer)**.

### What We Built
1. **Dual Tokenizer ([src/tokenizer.rs](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/tokenizer.rs)):** Auto-detects `llama` (SentencePiece) vs `gpt2` (Byte-Level BPE with ranked merges — unlocking OLMoE, Llama 3, Qwen, and DeepSeek).
2. **Expanded Quantization & Attention Kernels ([src/math.rs](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/math.rs)):** Added `Q4_1`, `Q6_K` (256-weight super-blocks for `output.weight`), `apply_rope_neox` (half-split RoPE), and optional **QK-Norm** (`attn_q_norm` / `attn_k_norm`).
3. **MoE Router + Selective Expert Dispatch ([src/moe.rs](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/moe.rs)):** Keeps attention & router weights pinned in RAM (~160 MB total), runs `softmax(W_router * x)`, and executes only the **Top-8 out of 64 experts** (`12.5%` of FFN weights = `3.67 MB` per expert).
4. **LRU Hot-Expert Cache + Direct NVMe Streaming (`--expert-cache-mb`):**
   - On cache hit: serves the expert from RAM in `0 ms` SSD I/O.
   - On cache miss: reads ONLY that single expert's `gate`, `up`, and `down` slices (`3.67 MB`) via 4096-byte-aligned `FILE_FLAG_NO_BUFFERING` NVMe reads and evicts the least-recently-used expert when full.

### Real Benchmarks on Your PC (OLMoE-1B-7B Q4_0, 3.94 GB, Direct NVMe)

| Mode | Expert RAM Budget (% of 3.76 GB) | Cache Hit Rate | SSD Saved | Decode Speed |
|---|---:|---:|---:|---:|
| TinyLlama 1.1B **Dense** (`--direct-io`) | 93.6 MB (ping-pong) | — | 0 GB | 0.68 tok/s |
| **OLMoE 7B MoE** (`--direct-io --expert-cache-mb 0`) | **0 MB (0.0%)** | 0.0% | 0.00 GB | **1.00 tok/s** |
| **OLMoE 7B MoE** (`--direct-io --expert-cache-mb 512`) | **512 MB (14.3%)** | **35.0%** | **5.26 GB** | **1.40 tok/s** |
| **OLMoE 7B MoE** (`--direct-io --expert-cache-mb 1536`) | **1,536 MB (42.8%)** | **63.8%** | **9.57 GB** | **2.21 tok/s** |
| OLMoE 7B MoE (`--mode mmap`, full RAM) | 3,940 MB (100%) | 100% | — | 5.50 tok/s |

### The Proof of Your Core Idea
- Even with **0 MB of expert cache**, streaming a **3.94 GB 7B MoE model** straight off unbuffered NVMe (**1.00 tok/s**) is already **1.5× faster** than streaming a **1.17 GB 1.1B dense model** (**0.68 tok/s**) because only 12.5% of experts are active per token.
- Adding a **512 MB LRU cache** (just **14.3%** of the experts!) achieves a **35.0% hit rate** — **2.4× higher than random** — proving that real text heavily reuses a small set of "hot" experts!
- With **1.5 GB LRU cache** (42.8% of experts), hit rate climbs to **63.8%** and decode reaches **2.21 tok/s** — **3.25× faster** than streaming a 3.4× smaller dense model from the exact same SSD.

---

## Milestone 4.5 Completed: Async Hit-First Multi-Expert Prefetcher & LRU vs. LFU Study

Upgraded [src/moe.rs](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/moe.rs) and [src/model.rs](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/model.rs) with a dedicated background `moe-nvme-loader` OS thread, **Hit-First Scheduling**, and selectable `--cache-policy lru|lfu`.

### What Changed
1. **Hit-First Scheduling + Async Background Prefetch:**
   - As soon as the MoE Router selects 8 experts, we split them into RAM `hits` and SSD `misses`.
   - All `misses` are immediately queued to the background NVMe thread while the CPU computes all RAM `hits` in parallel.
   - As each cold miss finishes reading, the CPU computes it while the SSD is already reading the next miss.
2. **Selectable Eviction Policy (`--cache-policy lru|lfu`):** Lets us scientifically test recency (`LRU`) vs. frequency (`LFU`) on the exact same model and RAM budget.

### Real Benchmarks on Your PC (OLMoE-1B-7B Q4_0, Direct NVMe `--direct-io`)

| Config | Cache Hit Rate | SSD I/O | CPU Wait | Compute | I/O Hidden | Decode Speed |
|---|---:|---:|---:|---:|---:|---:|
| M4 (sync, 512 MB LRU) | 35.0% | 17.91 s | 17.91 s | 3.38 s | 0.0% | 1.40 tok/s |
| **M4.5 (async, 512 MB LRU)** | **35.0%** | 17.98 s | **14.51 s** | 3.29 s | **19.3%** | **1.65 tok/s (+18%)** |
| M4.5 (async, 512 MB LFU) | 26.5% | 20.24 s | 16.66 s | 3.26 s | 17.7% | 1.48 tok/s |
| **M4.5 (async, 1,536 MB)** | **61.7–63.8%** | 10.72 s | **7.72 s** | 3.31 s | **28.0%** | **2.49 tok/s (+13%)** |

### Two Classic Systems Lessons From Our Data
1. **Compute became virtually FREE:** On the 512 MB async run, `3.29 s` of expert compute overlapped cleanly with `17.98 s` of SSD reads, cutting CPU stall time by `3.47 s` (`19.3%` of I/O hidden) and boosting decode speed by **+18%** (`1.40 → 1.65 tok/s`).
2. **Why `LRU` beat naive `LFU` (`35.0%` vs `26.5%`):** Without an admission filter or aging decay, naive LFU pins experts that were popular during the *prompt* while thrashing newly arrived `freq = 1` experts. LLM token generation has strong **temporal locality** (adjacent tokens in the same sentence/topic reuse the same experts), making `LRU` the clear winner as our default policy!

---

## Milestone 5 Completed: GPU-Accelerated MoE on GTX 1060 6GB (VRAM Hot-Expert Pool + Direct NVMe)

Implemented in [src/gpu_moe.rs](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/gpu_moe.rs) and [src/shaders.wgsl](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/shaders.wgsl).

### What We Built
1. **5 New WGSL Compute Shaders ([src/shaders.wgsl](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/shaders.wgsl)):**
   - `q4_0_matvec` & `q4_1_matvec` — Coalesced SoA 4-bit quantized matrix-vector multiply (handles mixed `Q4_0`/`Q4_1` expert layers dynamically!).
   - `f32_matvec` — Coalesced F32 matvec for the MoE Router.
   - `rope_neox_and_kv_write` — Half-split NeoX RoPE + VRAM KV cache update.
   - `vec_add_scaled` — Weighted expert blending (`xb2 += weight * expert_out`) right inside VRAM.
2. **Pre-Allocated VRAM Hot-Expert Slot Pool ([src/gpu_moe.rs](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/gpu_moe.rs)):**
   - Pins all 16 layers' Attention + QK-Norm + Router + KV Cache permanently in GTX 1060 VRAM (`0.31 GB`).
   - Pre-allocates `N` reusable VRAM Expert Slots (`--expert-cache-mb`) managed by LRU:
     - **VRAM Hit:** Batches all hit experts in **one single GPU submit** while the background NVMe thread reads any cold misses in parallel.
     - **VRAM Miss:** Streams the cold expert (`3.67 MB`) from NVMe, repacks to SoA, overwrites the LRU VRAM slot via `queue.write_buffer` (zero GPU allocations!), and executes it on GPU.

### Real Benchmarks on Your GTX 1060 6GB (OLMoE-1B-7B Q4_0, 3.94 GB)

| Configuration | VRAM Used | Hit Rate | SSD Saved | I/O Hidden | Decode Speed |
|---|---:|---:|---:|---:|---:|
| CPU NVMe (`--direct-io --expert-cache-mb 0`) | 0 GB | 0.0% | 0.00 GB | 0.0% | 1.00 tok/s |
| **GPU + Direct NVMe (`--gpu-layers 16 --direct-io --expert-cache-mb 512`)** | **0.85 GB** | **35.0%** | **5.43 GB** | **20.9%** | **1.58 tok/s** |
| CPU Full RAM (`--mode mmap`) | 0 GB | 100% | — | — | 5.50 tok/s |
| **GPU VRAM Expert Pool (`--gpu-layers 16 --expert-cache-mb 3600`, 64 tok)** | **4.08 GB** | **96.3%** | **29.41 GB** | **26.4%** | **11.99 tok/s** |

- Every single mode above generates **bit-for-bit identical text**!
- With `3,600 MB` VRAM pool, **96.3%** of all expert lookups hit GTX 1060 GDDR5, saving **29.41 GB** of SSD reads and running a **7B MoE model at 12.0 tok/s** — more than **2× faster than full-RAM CPU**!

---

## Final Upgrades Completed (3-Tier GPU MoE + Q6_K Head + Q4_K + `.ssdexp` Pack + Chat/API)

1. **GPU `Q6_K` Output Head (`q6_k_matvec` in [src/shaders.wgsl](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/shaders.wgsl)):** Losslessly unpacked into 16-element SoA sub-blocks on GTX 1060 VRAM — **doubled OLMoE-1B-7B decode speed from `11.99 → 24.24 tok/s`** (`16.94 GB/s` effective active)!
2. **True 3-Tier MoE Cache (`VRAM -> RAM -> NVMe` in [src/gpu_moe.rs](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/gpu_moe.rs)):** Added `--ram-expert-cache-mb` holding pre-packed SoA experts in System RAM between GTX 1060 VRAM and NVMe SSD — achieving **68.4–72.5% combined hit rate** even with a tiny 512 MB VRAM pool!
3. **`Q4_K` Quantization Support ([src/math.rs](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/math.rs)):** Implemented exact 256-weight `Q4_K` super-block dot product and dequantization (verified by `cargo test`), unlocking `Q4_K_M` models across HuggingFace.
4. **Contiguous 1-Read `.ssdexp` Expert Format ([src/pack.rs](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/pack.rs)):**
   - `ssdllm pack models/OLMoE-1B-7B-0924-Instruct-Q4_0.gguf models/olmoe.ssdexp` repacks all 1,024 experts into 4096-byte-aligned GPU SoA slots.
   - On `512 MB VRAM + 2048 MB RAM + Direct NVMe`, switching from 3-seek GGUF to 1-read `.ssdexp` jumped NVMe throughput from **0.21 GB/s → 0.59 GB/s (2.8×)** and decode speed from **1.52 → 2.50 tok/s (+64%)**!
5. **Interactive `ssdllm chat`, OpenAI-Compatible `ssdllm serve` ([src/server.rs](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/server.rs)), Unit Tests (`cargo test`, 6/6 passing), [README.md](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/README.md), and MIT [LICENSE](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/LICENSE).**

---

## Large-Model Stress Tests (7.7 GB Dense + 17.63 GB / 30B MoE!)

### 1. Mistral-7B-Instruct-v0.3 (`Q8_0`, 7.70 GB — Larger Than 6 GB VRAM)
- **Bug Caught & Fixed:** Mistral-7B's GGUF has gaps between tensors inside `blk.i.*`, which originally made `LayerStreamer` allocate 4,171 MB for 2 ping-pong buffers. Auto-detecting gaps in `src/streamer.rs` cut ping-pong RAM **9×** (`4,171 MB → 463.5 MB`)!
- **16/32 layers in GTX 1060 VRAM (4.19 GB) + 16 layers in RAM (`--mode mmap`):** **1.74 tok/s** (`13.19 GB/s` effective).
- **16/32 layers in GTX 1060 VRAM (4.19 GB) + 16 layers Direct NVMe (`--direct-io`):** **0.18 tok/s** (`463.5 MB` RAM, `11.5%` I/O hidden).

### 2. Qwen3-30B-A3B (`Q4_0`, 17.63 GB — **30 Billion Parameters**, 48 Layers, 6,144 Experts!)
- **Architecture Upgrades Added:** Explicit `head_dim = 128` (`q_dim = 4096 != dim = 2048`), `expert_feed_forward_length = 768`, per-head QK-Norm (`rmsnorm_per_head` WGSL shader), Top-8 weight re-normalization, `Q8_0` `attn_k` on GPU, and Windows `FILE_FLAG_NO_BUFFERING` EOF partial-sector handling (`17,631,646,368 % 4096 = 672` bytes).
- **CPU `mmap` (`--mode mmap`):** **1.68 tok/s** (`3.15 GB/s` effective active).
- **3-Tier GTX 1060 6GB + 12 GB RAM + Direct NVMe (`--gpu-layers 48 --direct-io --expert-cache-mb 2500 --ram-expert-cache-mb 12000`):**
  - **Loaded in 1.77 seconds!**
  - **Decode:** **2.62 tok/s** (`4.91 GB/s` effective active — **56% faster than CPU `mmap`**, **14.5× faster than Mistral-7B Direct NVMe** despite being **4× larger**!).
  - **3-Tier Hit Rate:** **94.1%** (`57.3%` Tier 1 GTX 1060 VRAM + `36.8%` Tier 2 RAM, only `5.9%` Tier 3 Direct NVMe — saving **32.83 GB** of SSD reads in 33 tokens, with **29.2%** of remaining SSD I/O hidden!).

### Final Speedups (2D GPU Q6_K Head + Async `.ssdexp` + Model Chat Templates)
- **Qwen3-30B-A3B (30B MoE, 17.63 GB) with 2D GPU `Q6_K` Head (`151,936` vocab):**
  - Jumped from `2.62 tok/s →` **`4.69 tok/s (+79% faster — 2.8× faster than CPU mmap!)`** with **95.5% 3-tier hit rate** (`61.5%` Tier 1 GTX 1060 VRAM + `34.0%` Tier 2 RAM, **49.46 GB** SSD reads saved, **25.8%** I/O hidden)!
- **OLMoE-1B-7B with Async 1-Read `.ssdexp` Direct NVMe (`512 MB VRAM + 2048 MB RAM`):**
  - Jumped from `1.52 tok/s` (3-seek GGUF) → `2.50 tok/s` (sync `.ssdexp`) → **`3.19 tok/s (+2.1×!)`**, hitting **`0.70 GB/s`** raw Direct NVMe throughput (the physical PCIe 2.0 x2 ceiling of the Z97 M.2 slot).
- **Auto-Detected Chat Templates & Special Token Encoding ([src/tokenizer.rs](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/tokenizer.rs)):** `ChatML` (Qwen3), `OLMoE`, `Mistral`, and `Generic` with atomic special-token IDs and stop-token detection.

---

## Final Polish Completed (Auto-Safe WDDM VRAM + `--no-think` + SSE Streaming)

1. **Auto-Safe WDDM VRAM Budget (`--expert-cache-mb auto`, default for GPU MoE):**
   - Queries free VRAM via `nvidia-smi` at startup and reserves 700 MB for Windows WDDM desktop + driver headroom so VRAM buffers never spill into Shared System RAM over PCIe (which caused a 2.5× slowdown when overcommitting 4.9 GB on a 6 GB GPU).
2. **`--no-think` Flag ([src/tokenizer.rs](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/tokenizer.rs)):**
   - Prefills `<think>\n\n</think>\n\n` on ChatML/Qwen3 models for instant, direct replies in `chat` and `serve`.
3. **Token-by-Token SSE Streaming (`"stream": true` in [src/server.rs](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/server.rs)):**
   - Streams `chat.completion.chunk` Server-Sent Events live as each token is generated, compatible with Open WebUI, Continue, Cursor, and OpenAI SDKs.

---

## v0.2 Completed: Multi-Quant GPU (`Q4_K_M` Unlocked!) + Zero-Readback Fast Prefill

1. **Lossless `Q4_K → Q4_1` SoA GPU Packing ([src/gpu_moe.rs](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/gpu_moe.rs)):**
   - Unpacks each 256-weight `Q4_K` super-block into 8 exact 32-weight `Q4_1` SoA sub-blocks `(d_s, -min_s)` + packed nibbles, reusing our coalesced `q4_1_matvec` WGSL shader with **zero quantization loss**.
2. **Multi-Quant Dense GPU ([src/gpu.rs](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/gpu.rs)):**
   - Dense GPU layers now natively support `Q8_0`, `Q4_0`, `Q4_1`, `Q4_K`, and `Q6_K` (with 2D dispatch for >65K vocabularies) — unlocking `Q4_K_M` models across HuggingFace!
   - Verified **bit-for-bit identical output** on **Mistral-7B-Instruct-v0.3 (`Q4_K_M`, 4.37 GB)** between CPU `dot_q4_k` (`0.54 tok/s`) and GTX 1060 GPU `Q4_K → Q4_1` (`1.67 tok/s` with 24/32 layers in VRAM — **3.1× faster**).
3. **Zero-Readback Fast Prefill ([src/gpu.rs](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/gpu.rs) & [src/gpu_moe.rs](file:///C:/Users/Jonathan/.gemini/antigravity/scratch/ssdllm/src/gpu_moe.rs)):**
   - Skips unused `output.weight` classifier projections and CPU readbacks on prompt tokens `0..N-2`, boosting TinyLlama 61-token prefill from `48.7 → 64.65 tok/s (+33%)`!
4. **Dynamic GPU KV Cache Bounds (`max_kv_seq`):**
   - Automatically sizes GPU KV caches safely within VRAM (~1,120 tokens for Qwen3-30B, ~840 for OLMoE) and enforces exact bounds in `run`, `chat`, and `serve`.

---

## Milestone 7 (v0.3.0) — Closing the Gap with Native CUDA (`Ollama` / `llama.cpp`)

After benchmarking `ssdllm` v0.2 head-to-head against **Ollama v0.40.22** (native CUDA `llama.cpp`) on the exact same GGUF files on our GTX 1060 6GB, we found that `ssdllm` already **beat Ollama on TinyLlama 1.1B (`100.14` vs `94.80 tok/s`)**, and identified three concrete bottlenecks to close in v0.3:

### 1. Batched GPU Prefill (Up to 8 Prompt Tokens per Weight Read)
- **The Problem:** During prompt prefill, running 1 token at a time reads the entire multi-GB weight matrix from GDDR5 VRAM for every single prompt token (`O(prompt_len)` weight reads).
- **The Fix:** Added batched WGSL compute shaders (`q8_0_matmul_batch`, `q4_0_matmul_batch`, `q4_1_matmul_batch`, `q6_k_matmul_batch`, `rmsnorm_batch`, `rope_batch_and_kv_write`, `gqa_attention_batch`, `swiglu_batch`) that process up to `B = 8` prompt tokens simultaneously per weight read, amortizing GDDR5 bandwidth by up to 8× while keeping causal attention exact.
- **Measured Result:**
  - TinyLlama 1.1B prefill: `48.7 -> 79.18 tok/s` (**+63%**)
  - Llama-3.2-3B prefill: `17.9 -> 33.65 tok/s` (**+88%**)
  - Qwen2.5-3B prefill: `18.5 -> 31.34 tok/s` (**+70%**)

### 2. Static Full-VRAM 1-Submit GPU Top-K MoE Fast Path (`2.79×` Speedup on OLMoE!)
- **The Problem:** In 3-tier dynamic MoE mode, `ssdllm` has to stop the GPU after every layer's router, copy `router_logits` back to the CPU over WDDM, pick Top-K experts, check the VRAM/RAM/NVMe cache, and submit a second command buffer. For OLMoE-1B-7B (16 layers), that meant **32+ CPU-GPU WDDM round-trips per token**, capping decode at `25.76 tok/s` even when almost all experts were already in VRAM.
- **The Fix:** When all experts fit inside the auto-detected safe VRAM budget (computed using exact per-layer `Q4_0`/`Q4_1` byte sizes so `Q4_0` layers aren't over-allocated), `GpuMoeEngine` automatically activates `is_static_full_vram`:
  - Uploads each layer's `ffn_gate_exps`, `ffn_up_exps`, and `ffn_down_exps` into contiguous SoA VRAM buffers.
  - Runs a new `moe_topk_select` WGSL compute shader directly on the GPU to compute Top-K expert indices + softmax weights into a tiny GPU buffer (`buf_topk_idx`, `buf_topk_w`).
  - Indexed expert kernels (`q4_0_matvec_exp`, `q4_1_matvec_exp`, `vec_add_topk`) read `topk_idx[k]` and `topk_w[k]` directly in VRAM!
  - All 16 layers + all 128 active experts + `Q6_K` output head execute in **1 single Vulkan command-buffer submit per token** with **zero CPU router syncs**.
- **Measured Result:** OLMoE-1B-7B jumped from **`25.76 tok/s -> 71.98 tok/s`** (**`2.79×` faster**, bit-exact output, triggered automatically with zero extra flags!).

### 3. Frequency-Aware LFU-LRU Tier 1 VRAM Eviction (and a Key Hardware Lesson!)
- **The Experiment:** For 30B MoE models (`Qwen3-30B-A3B`) that exceed VRAM, we first tested running Tier 2 RAM hits on the CPU (`i7-4790K` AVX2) to avoid PCIe uploads and VRAM thrashing. **Result:** It actually slowed decode from `4.50 -> 3.05 tok/s`! Why? Because on PCIe 3.0 x16 + GTX 1060, uploading a 3 MB expert over PCIe (`~0.3 ms`) and executing it on the GPU (`~0.03 ms`) is **4× faster** than syncing the activation vector to CPU and running the matvec on a 4-core Haswell CPU (`~1.2 ms`).
- **The Keeper:** We reverted CPU execution and kept **frequency-aware `(freq, last_used)` LFU-LRU VRAM eviction**, which keeps genuinely hot "anchor" experts pinned in Tier 1 VRAM instead of letting one-off cold experts evict them. On Qwen3-30B-A3B, Tier 1 VRAM hit rate improved from `61.2% -> 62.7%` (`4.52 tok/s` on a cold 49-token run, `95.0%` 3-tier hit rate).

---

## Milestone 8 (v0.4.0) — Beating Native CUDA (`Ollama`) 4-for-4 in Pure Rust + WGSL!

In v0.4.0 we attacked the three remaining GPU hardware bottlenecks — **quantization scale bandwidth**, **kernel launch/barrier overhead**, and **Pascal SM occupancy** — allowing `ssdllm` (pure Vulkan/WGSL) to beat Ollama's native CUDA `llama.cpp` across **all four GPU models**!

### 1. Half-Precision (`f16`) Packed SoA Scales (`-10%` to `-16.7%` VRAM & GDDR5 Traffic)
- **The Problem:** Earlier SoA layouts expanded every 16-bit GGUF scale into a 32-bit `f32` (`Q4_0`: 20 B/32 weights instead of 18 B; `Q4_1`/`Q4_K`: 24 B/32 weights instead of 20 B; `Q6_K`: 20 B/16 weights instead of 18 B). Because LLM decode is 100% memory-bandwidth bound, that extra scale padding directly cost 10–17% of our decode speed and VRAM capacity.
- **The Fix:** Implemented IEEE-754 `f32_to_f16` in `src/math.rs` (with round-to-nearest-even) and packed scales 2-per-`u32` in `pack_quant_into`, decoded in a single instruction in WGSL via `unpack2x16float(...)`:
  - `Q4_0` & `Q6_K`: **-10% VRAM & GDDR5 traffic** (exact native `Q4_0` byte size: 18 B/32 weights!).
  - `Q4_1` & `Q4_K`: **-16.7% VRAM & GDDR5 traffic** (1 `u32` load gives both `d` and `m`!).
  - On **Qwen3-30B-A3B**, this automatically expanded Tier 1 VRAM capacity from `890 -> 978` experts and Tier 2 RAM from `4,000 -> 4,571` experts, lifting VRAM hit rate to `65.2%` and decode speed to `4.93 tok/s`.

### 2. Fused Multi-Expert MoE & Dense Gate+Up+SwiGLU Kernels (`20×` Fewer MoE Dispatches!)
- **Static MoE Fusion (`moe_gate_up_swiglu_q4_0` + `moe_down_reduce_q4_0`/`q4_1`):**
  - Previously, OLMoE launched **40 separate dispatches per layer** (`8 gate + 8 up + 8 swiglu + 8 down + 8 vec_add_topk` = 640 dispatches/token).
  - Now, **1 single 2D dispatch `(hidden_dim, top_k)`** computes Gate + Up + SwiGLU across all 8 active experts simultaneously (reading `xb` once and saturating all 10 GTX 1060 SMs with 8,192 workgroups), and **1 single dispatch `(dim)`** computes all 8 Down projections, applies Top-K router weights, reduces once, and adds directly into the residual stream `x`!
- **Dense FFN Fusion (`dense_gate_up_swiglu_q4_1` & `dense_gate_up_swiglu_q8_0`):**
  - Replaces `w_gate` + `w_up` + `swiglu` (3 dispatches + 2 reads of `xb` + writing/reading `hb2`) with **1 single fused dispatch** per layer (saving 56 dispatches/token on Llama-3.2-3B and 72 on Qwen2.5-3B).

### 3. Pascal SM Occupancy Tuning (`@workgroup_size(64)`)
- Switching `q4_0_matvec`, `q4_1_matvec`, and `q6_k_matvec` from 128 threads (7 barriers) to **64 threads (6 barriers)** doubled the number of concurrent workgroups per Pascal SM on the GTX 1060, hiding GDDR5 memory latency much more effectively and delivering the final push past Ollama:
  - **OLMoE-1B-7B (`Q4_0`):** `71.98 -> 112.25 -> 120.74 tok/s` (**beats Ollama `117.86 tok/s` by +2.4%!**)
  - **TinyLlama 1.1B (`Q8_0`):** `100.14 -> 101.17 tok/s` (**beats Ollama `94.80 tok/s` by +6.7%!**)
  - **Llama-3.2-3B (`Q4_K_M`):** `40.87 -> 47.99 -> 49.87 tok/s` (**beats Ollama `47.58 tok/s` by +4.8%!**)
  - **Qwen2.5-3B (`Q4_K_M`):** `38.96 -> 46.32 -> 50.27 tok/s` (**beats Ollama `45.73 tok/s` by +9.9%!**)

---

## Milestone 9 (v0.5.0) — Broad Quant/Architecture Support & 30B 1-Read `.ssdexp` Direct NVMe (`6.67 tok/s`!)

### 1. Full `Q5_K` & `Q3_K` CPU + GPU Support
- **`Q5_K` (5.5 bpw, unlocks `Q5_K_M` / `Q5_K_S`):** Added `dot_q5_k` + `dequantize_row` on CPU, coalesced SoA packing (`f16 (d, -min)` + 32-bit `qh` high-bit mask + 4-bit low nibbles = 24 B/32 weights), and dedicated `q5_k_matvec` + 8-token `q5_k_matmul_batch` WGSL kernels.
- **`Q3_K` (3.44 bpw, unlocks `Q3_K_M` / `Q3_K_L` / `Q3_K_S`):** Added `dot_q3_k` + `unpack_q3_k_scales` on CPU, and lossless unpacking into our existing 16-element `Q6_K` GPU SoA pipeline (works on both decode and batched prefill with zero extra shaders!).

### 2. Gemma / Gemma 2 & Phi-3 / Phi-4 Support
- **Phi-3 / Phi-4 (`arch = "phi3"`):** Zero-copy byte-slicing of fused `attn_qkv.weight` (into `wq`, `wk`, `wv`) and fused `ffn_up.weight` (into `w_gate`, `w_up`), NeoX RoPE, and native `<|user|>` / `<|end|>` / `<|assistant|>` chat template in both CLI `chat` and HTTP `serve`.
- **Gemma / Gemma 2 (`arch = "gemma"` / `"gemma2"`):** Automatic `sqrt(dim)` embedding scaling, GPU `geglu` / `geglu_batch` (`gelu_tanh(gate) * up`) shaders, NeoX RoPE, and `<start_of_turn>` / `<end_of_turn>` chat template.

### 3. Dynamic MoE VRAM Slot Fusion + 30B 1-Read `.ssdexp` Direct NVMe (`6.67 tok/s`!)
- Added `dense_gate_up_swiglu_q4_0` for dynamic 3-tier `VramExpertSlot`s, replacing 3 dispatches per expert (`gate + up + swiglu`) with 1 fused dispatch (**768 fewer dispatches per token** on 48-layer Qwen3-30B-A3B).
- Fixed `ssdllm pack` to read `expert_feed_forward_length` for Qwen3-MoE, packing all 6,144 experts of `Qwen3-30B-A3B` into a contiguous 4096-byte-aligned `16.91 GB` `.ssdexp` file (`2.75 MB/expert`).
- **Measured Result on 30B `Qwen3-30B-A3B` (`3.88 GB` VRAM + `12 GB` RAM + Direct NVMe, 96 tokens):**
  - Decode jumped to **`6.67 tok/s`** (**+48%** over v0.3's `4.50 tok/s`!)
  - **Tier 1 VRAM Hit Rate:** **`71.4%`** (`984` hot experts in VRAM) | **Total 3-Tier Hit Rate:** **`97.1%`** (`99.58 GB` of SSD reads saved!)
  - **Zero CPU repacking:** Expert compute dropped to `3.59 s` across 97 tokens (`27 tok/s` pure GPU+PCIe ceiling once warm!).

---

## Milestone 10 (v0.6.0) — Packed `f16` GPU KV Cache (2× Context) & Expert-Grouped MoE Prefill

### 1. Packed `f16` GPU KV Cache (`pack2x16float` / `unpack2x16float`)
- **How it works:** Instead of storing K & V vectors in VRAM as `f32` (4 bytes/elem), all 4 RoPE shaders (`rope_and_kv_write`, `rope_neox_and_kv_write`, and their `_batch` variants) pack pairs of `f16` values into `u32` words via `pack2x16float`, and `gqa_attention` / `gqa_attention_batch` unpack them on the fly via `unpack2x16float`.
- **Wins:**
  - **2× longer GPU context window** in the exact same VRAM budget (`OLMoE`: `840 -> 1,720` tokens; `Qwen3-30B`: `1,120 -> 2,240` tokens; Dense 3B models: up to `3,072` tokens!).
  - **2× less KV cache bandwidth** during attention (`Qwen2.5-3B` hit a new record **`50.93 tok/s`**, **+11.4% faster than Ollama**!).
  - **More VRAM for hot experts:** `Qwen3-30B-A3B` expanded to **`1,053` Tier 1 VRAM expert slots** (up from `890` in v0.3!).

### 2. Layer-by-Layer Expert-Grouped MoE Prefill (`prefill_batch_dynamic`)
- **The Problem:** Prefilling a 30B MoE prompt 1 token at a time forces 15 separate trips through all 48 layers, evicting and re-uploading experts across layers and doing 15 GPU→CPU router syncs per layer.
- **The Fix:** `GpuMoeEngine::prefill_batch_dynamic` processes up to `16` prompt tokens **layer by layer**:
  1. Runs Attention + KV cache write + Router for all `B` tokens at Layer `l` with **1 single GPU→CPU router readback per layer**.
  2. Groups all `(token, weight)` pairs by unique `expert_id` and queues all NVMe misses for Layer `l` in **one burst** while GPU crunches VRAM/RAM hits.
  3. Applies each loaded expert to **every prompt token in the batch** that selected it before moving to Layer `l + 1`.
- **Result:** Cut cold 15-token `Qwen3-30B-A3B` `.ssdexp` prefill from **`16.08 s -> 12.83 s` (+25.3% faster)**, lifted Direct NVMe throughput to **`0.65 GB/s`** (93% of our M.2 slot's hardware ceiling), and wired batched prefill into `chat` as well as `run`!

---

## Milestone 11 (v1.0.0) — Complete Local LLM Platform (Web UI, Prefix KV Caching, Sampling, Pull, CI/CD)

### 1. Built-in Browser Chat UI & Prefix KV Caching (`ssdllm serve`)
- **Zero-dependency Web UI (`src/webui.html`):** Embedded via `include_str!("webui.html")` and served on `GET /` with live SSE streaming, Markdown/code rendering, temperature/max-tokens/no-think controls, and a live telemetry bar (`tok/s`, KV prefix cache reuse, 3-tier VRAM/RAM/NVMe hit rates).
- **Prefix KV Caching:** `serve` tracks the exact token sequence currently resident in the GPU KV cache and computes the Longest Common Prefix (LCP) on every incoming request — reusing the cached KV states and running batched prefill on **only** the newly added turn tokens.

### 2. Sampling Quality & CLI Polish
- Added **repetition penalty (`--repeat-penalty`)** over a 64-token sliding window, **Min-P dynamic tail filtering (`--min-p`)**, **custom system prompts (`--system`)**, and one-command Hugging Face model downloading (**`ssdllm pull <repo> <file.gguf>`**).
- Added cross-platform **GitHub Actions CI/CD** (`.github/workflows/ci.yml`) running `cargo test` on Windows, Linux, and macOS and publishing portable release binaries on `v*` tags.

### 3. Hardware Engineering Lesson — Why Unpacked `f16` `Q4_1` SoA Beat Native `Q4_K` on GPU
- We implemented and benchmarked a native 144-byte `Q4_K` WGSL kernel (`18 B/32 weights` vs `20 B/32 weights` for `f16` `Q4_1` SoA). Although it saved ~150 MB VRAM, decoding the 6-bit packed scales inside the inner loop required 4 header loads + branching bit-unpacking per word, dropping `Qwen2.5-3B` from **`50.93 -> 35.13 tok/s`**. Keeping `f16` `Q4_1` SoA (1 single `unpack2x16float` load, 0 branches) gave **+45% higher real-world throughput**!

---

## Milestone 12 (v1.1.0) — Multi-SSD `.ssdexp` Striping & Lossless Speculative Decoding

### 1. Multi-SSD `.ssdexp` Striping (`C:` NVMe + `F:` SATA SSD in Parallel!)
- **How it works:** Passing comma-separated paths to `ssdllm pack` and `--expert-pack` (e.g. `models\m_p0.ssdexp,F:\m_p1.ssdexp`) stripes MoE experts round-robin (`drive = (layer * n_experts + expert) % num_drives`) across multiple physical SSDs.
- **Parallel Direct I/O:** `AsyncPackedExpertLoader` spawns **1 dedicated Direct-I/O reader thread per SSD** (`ssdexp-drive-0`, `ssdexp-drive-1`, ...), feeding a shared result channel so cold expert misses read from multiple physical drives simultaneously (backward-compatible with single-drive `SSDEXP02` files!).
- **Verified on `C:` Crucial P3 NVMe + `F:` EDILOCA SATA SSD:** Bit-exact OLMoE output with `32.9%` of I/O overlapped across drives even with `0 MB` Tier 2 RAM cache.

### 2. Lossless Speculative Decoding (`--draft <small.gguf> --draft-k 4`)
- **How it works:** Added `GpuEngine::forward_batch_logits` to verify `[cur_tok, draft_0..draft_{K-1}]` (`K + 1` tokens) in **ONE single batched GPU forward pass** of the target model (reading the target model's weights once for all `K + 1` tokens).
- **O(1) KV Cache Rollback:** Because our GPU KV cache is explicitly indexed by `pos`, rejecting mismatched draft tokens requires zero memory copying — the next step simply overwrites the rejected positions.
- **Verified:** Self-drafting `TinyLlama-1.1B` (`k = 4`) achieved **100.0% acceptance (`52/52` drafted)**, **`4.92` tokens per target pass** (64 bit-exact tokens from just 13 target passes!).


---

## Milestone 11 (v1.2.0): GPU-Side Argmax, Register-Pinned Batch MatMul, Embeddings & JSON Mode

### Why Speculative Decoding Needed GPU-Side Argmax
- On large-vocabulary models like Qwen2.5 (`vocab_size = 151,936`), copying `5 × 151,936 × 4 = 3.04 MB` of `f32` logits over PCIe per verification step (plus `4 × 608 KB` for the draft model) stalled the GPU pipeline.
- **2-Stage GPU Argmax (`argmax_stage1` + `argmax_stage2` in `src/shaders.wgsl`):** Reduces `vocab_size` → 64 partial `(val, idx)` pairs → 1 exact tie-broken `u32` token ID per batch item. Total PCIe readback dropped from **3.04 MB → 20 bytes**!
- **Eliminating NVIDIA Register Spills:** Replacing dynamically indexed `var acc = array<f32, 8>` with 8 explicit scalar registers (`a0..a7`) and a 6-barrier parallel reduction cut speculative decode time by **30.1%** (`8.69 s → 6.67 s`).
- **Agent & Developer APIs (`src/server.rs`):**
  - `POST /v1/embeddings`: Runs batched GPU prefill + final-layer RMSNorm (`GpuEngine::run_hidden`) and L2-normalizes the `dim`-element vector so cosine similarity is a dot product.
  - **JSON Mode (`response_format: { "type": "json_object" }`):** Constrains token 0 to `{`, tracks string/escape state & brace depth live, and halts at the exact closing `}`.

---

## Milestone 12 (v2.0.0): Online-Softmax FlashAttention, OpenAI Tool Calling & Live Model Switching

### 1. Online-Softmax Tiled FlashAttention (`BC = 64`)
- Previously, `gqa_attention` and `gqa_attention_batch` allocated `var<workgroup> s_att: array<f32, 3072>` (12 KB of workgroup shared memory), hard-capping context length at 3,072 tokens.
- In `v2.0.0`, both single-token and batched attention use **Online-Softmax Tiled FlashAttention** (`BC = 64` KV positions per tile), maintaining `(running_max, running_sum, s_out[head_dim])` across tiles:
  - Workgroup shared memory dropped from **13 KB → 2.5 KB** (`O(1)` memory regardless of sequence length!).
  - Supports **8K–16K+ token context** automatically on GPU models (clamped cleanly to available VRAM).

### 2. OpenAI-Compatible Tool / Function Calling
- `POST /v1/chat/completions` accepts standard `"tools": [...]` definitions, injects `<tool_call>` instructions, and parses model tool calls into OpenAI-spec `finish_reason: "tool_calls"` + `message.tool_calls` responses.

### 3. One-Click Live Model Switching (`POST /v1/models/switch`)
- `ssdllm serve` binds its `TcpListener` once outside a safe reload loop. Picking another `.gguf` in the Web UI header dropdown triggers `POST /v1/models/switch`, cleanly drops the previous model & VRAM buffers (zero `unsafe`, zero leaks), loads the new model, and resumes serving on the same port.
