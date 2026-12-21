# ssdllm

A from-scratch, zero-framework LLM inference engine in **Rust + WGSL (Vulkan / DX12 / Metal)** built around **3-tier memory (`VRAM -> RAM -> NVMe SSD`)** and **Mixture-of-Experts (MoE) SSD streaming**.

Every component — GGUF parser, SentencePiece & GPT-2 BPE tokenizers, quantized CPU/GPU kernels (`Q8_0`, `Q4_0`, `Q4_1`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`), ping-pong Direct-I/O NVMe layer streamer, 3-tier MoE hot-expert cache, custom `.ssdexp` contiguous SSD repacker, interactive chat (ChatML, Llama 3, Gemma, Phi-3/4, OLMoE, Mistral), and OpenAI-compatible HTTP API — is written from scratch with only **4 crates** (`memmap2`, `rayon`, `wgpu`, `pollster`).

## Cross-Platform Hardware Support
- **GPUs:** NVIDIA, AMD Radeon, Intel Arc/iGPU, and Apple Silicon (`wgpu` compiles WGSL natively to **Vulkan**, **DirectX 12**, and **Metal** — no CUDA Toolkit or ROCm required).
- **CPUs:** Any x86_64 (AVX2/AVX-512) or ARM64 (NEON / Apple Silicon) CPU.
- **Direct I/O (`--direct-io`):** Windows (`FILE_FLAG_NO_BUFFERING`), Linux (`O_DIRECT`), and macOS (`F_NOCACHE`).
- **Auto VRAM Detection:** Queries NVIDIA (`nvidia-smi`), Linux AMD (`amdgpu` sysfs), and macOS unified memory (`sysctl`), or override anytime with `--expert-cache-mb`.

## Architecture

```text
Tier 1 (GPU VRAM, ~100 GB/s GDDR5/Vulkan)
  ├── Dense models: Hot layers + KV Cache + Output Head (1 GPU submit/token!)
  └── MoE models:   Attention + Router + Q6_K Output Head + VRAM Expert Slot Pool
         │ (on VRAM miss)
         ▼
Tier 2 (System RAM, ~6–10 GB/s PCIe upload)
  └── Pre-packed GPU SoA Hot-Expert Cache (zero SSD I/O, zero CPU repacking)
         │ (on RAM miss)
         ▼
Tier 3 (NVMe SSD, Direct I/O `FILE_FLAG_NO_BUFFERING`)
  ├── Async ping-pong layer streamer (dense models)
  └── Async MoE cold-expert prefetcher + optional 1-read `.ssdexp` contiguous pack
```

## Real Hardware Benchmarks (GTX 1060 6GB + i7-4790K + 32 GB RAM + Crucial P3 NVMe)

### Head-to-Head vs. Ollama v0.40.22 (Native CUDA `llama.cpp`, Exact Same GGUF Files)

| Model | `ssdllm` v0.4 (Vulkan/WGSL) | Ollama (CUDA `llama.cpp`) | Result |
|---|---:|---:|---|
| **OLMoE-1B-7B (`Q4_0`, 7B MoE)** | **120.74 tok/s** (`4.15 GB` VRAM, Fused 1-Submit!) | 117.86 tok/s | **`ssdllm` wins (+2.4%)!** (`4.69×` vs v0.2) |
| **TinyLlama 1.1B (`Q8_0`)** | **101.17 tok/s** (`111.2 GB/s`) | 94.80 tok/s | **`ssdllm` wins (+6.7%)!** |
| **Qwen2.5-3B (`Q4_K_M`)** | **50.93 tok/s** (`97.9 GB/s`, `2.37 GB` VRAM) | 45.73 tok/s | **`ssdllm` wins (+11.4%)!** |
| **Llama-3.2-3B (`Q4_K_M`)** | **49.87 tok/s** (`100.3 GB/s`, `2.67 GB` VRAM) | 47.58 tok/s | **`ssdllm` wins (+4.8%)!** |
| **Qwen3-30B-A3B (`Q4_0`, 30B MoE, 17.63 GB)** | **6.67 tok/s** (3-Tier + 1-read `.ssdexp` NVMe) | 10.65 tok/s (Full RAM) | **3.88 GB VRAM + 12 GB RAM + NVMe** (`71.4%` VRAM / `97.1%` 3-tier hit!) |

### Additional Modes & Stress Tests

| Model & Mode | VRAM | Weight/Expert RAM | Decode Speed | Effective BW |
|---|---:|---:|---:|---:|
| **OLMoE 7B — Auto Static Fused 1-Submit GPU Top-K (`Q4_0`)** | **4.15 GB** | ~0 MB | **120.74 tok/s** | **84.39 GB/s** |
| **OLMoE 7B — 3-Tier + Async 1-Read `.ssdexp` Direct NVMe (`512 MB VRAM`)** | **0.98 GB** | 2,048 MB | **3.19 tok/s** | 68.4% hit rate |
| **Qwen3-30B-A3B (30B!) — 3-Tier GTX 1060 + 1-Read `.ssdexp` Direct NVMe** | **3.88 GB** | 12,000 MB | **6.67 tok/s** | 97.1% hit rate |
| Qwen3-30B-A3B (30B!) — CPU Full RAM (`--mode mmap`) | 0 GB | 17,630 MB | 1.68 tok/s | 3.15 GB/s |
| Mistral-7B-v0.3 (`Q4_K_M`, 4.37 GB) — 24 GPU + 8 RAM | 4.51 GB | ~1,100 MB | 1.67 tok/s | 7.19 GB/s |
| TinyLlama 1.1B (`Q8_0`) — Pure-Rust CPU (`--mode mmap`, AVX2) | 0 MB | 1,171 MB | 8.81 tok/s | 9.68 GB/s |
| TinyLlama 1.1B (`Q8_0`) — Unbuffered Direct NVMe (`--direct-io`) | 0 MB | 93.6 MB | 0.68 tok/s | 0.75 GB/s |

## Quickstart

```powershell
# Build in release mode (auto-enables AVX2+FMA via .cargo/config.toml)
cargo build --release

# Run unit tests
cargo test

# 1. Full GTX 1060 GPU inference (~100 tok/s on TinyLlama 1.1B, batched prefill!)
.\target\release\ssdllm.exe models\tinyllama-1.1b-chat-v1.0.Q8_0.gguf --gpu-layers 22 -n 128

# 2. Auto Static Fused 1-Submit GPU Top-K MoE (~120 tok/s on OLMoE 7B, zero extra flags!)
.\target\release\ssdllm.exe models\OLMoE-1B-7B-0924-Instruct-Q4_0.gguf --gpu-layers 16 -n 64

# 3. 3-Tier GPU + RAM + Direct NVMe MoE (Qwen3-30B-A3B 17.6 GB on a 6 GB GPU!)
.\target\release\ssdllm.exe models\Qwen3-30B-A3B-Q4_0.gguf --gpu-layers 48 --direct-io --ram-expert-cache-mb 12000 -n 64

# 4. Pack MoE experts into a contiguous 1-read .ssdexp file (or stripe across 2+ SSDs!)
.\target\release\ssdllm.exe pack models\OLMoE-1B-7B-0924-Instruct-Q4_0.gguf models\olmoe_p0.ssdexp,F:\olmoe_p1.ssdexp
.\target\release\ssdllm.exe models\OLMoE-1B-7B-0924-Instruct-Q4_0.gguf --gpu-layers 16 --direct-io --expert-cache-mb 512 --expert-pack models\olmoe_p0.ssdexp,F:\olmoe_p1.ssdexp

# 5. Lossless Speculative Decoding (`--draft <small.gguf> --draft-k 4`)
.\target\release\ssdllm.exe models\Qwen2.5-3B-Instruct-Q4_K_M.gguf --gpu-layers 36 --draft models\Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --draft-k 4 -n 128

# 6. Interactive multi-turn chat (persistent KV cache + batched prefill!)
.\target\release\ssdllm.exe chat models\OLMoE-1B-7B-0924-Instruct-Q4_0.gguf --gpu-layers 16

# 6. Built-in Pro Browser Chat UI + OpenAI-compatible HTTP server (v2.0.0!)
.\target\release\ssdllm.exe serve models\Qwen2.5-3B-Instruct-Q4_K_M.gguf --gpu-layers 36 --port 8080
# Open http://127.0.0.1:8080
# Features: Stop button (halts GPU!), Copy code blocks, collapsible <think>, saved chat history,
#           one-click Live Model Switching, JSON Mode toggle, Prefix KV Cache, and FlashAttention (8K+ ctx)!
# API Endpoints:
#   GET  /v1/models            (active model + auto-discovered local .gguf models)
#   POST /v1/models/switch     ({"model":"TinyLlama-1.1B.gguf"} — live VRAM hot-swap!)
#   POST /v1/chat/completions  (SSE streaming, JSON mode, OpenAI Tool/Function Calling!)
#   POST /v1/completions
#   POST /v1/embeddings        (L2-normalized GPU hidden-state embeddings!)

# 7. Distributed Multi-PC LAN Cluster (`ssdllm worker` + `--workers`, Pipeline Parallel!)
# On PC 2 (Worker): serves layers 18..36 over LAN (only 4-8 KB f16 per token!)
.\target\release\ssdllm.exe worker models\Qwen2.5-3B-Instruct-Q4_K_M.gguf --layers 18..36 --gpu-layers 18 --port 9001
# On PC 1 (Coordinator): serves layers 0..18 + output head + Web UI/API
.\target\release\ssdllm.exe serve models\Qwen2.5-3B-Instruct-Q4_K_M.gguf --layers 0..18 --gpu-layers 18 --workers 192.168.1.50:9001 --port 8080

# 8. Download any GGUF model from Hugging Face in one command
.\target\release\ssdllm.exe pull bartowski/Llama-3.2-3B-Instruct-GGUF Llama-3.2-3B-Instruct-Q4_K_M.gguf
```

## Learning Guide

See [GUIDE.md](GUIDE.md) for a milestone-by-milestone deep dive into every algorithm, memory layout, and benchmark discovery.

## License

MIT — see [LICENSE](LICENSE).
