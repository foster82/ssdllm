# ssdllm

A from-scratch, zero-framework LLM inference engine in **Rust + WGSL (Vulkan/DX12)** built around **3-tier memory (`VRAM -> RAM -> NVMe SSD`)** and **Mixture-of-Experts (MoE) SSD streaming**.

Every component — GGUF parser, SentencePiece & GPT-2 BPE tokenizers, quantized CPU/GPU kernels (`Q8_0`, `Q4_0`, `Q4_1`, `Q4_K`, `Q6_K`), ping-pong Direct-I/O NVMe layer streamer, 3-tier MoE hot-expert cache, custom `.ssdexp` contiguous SSD repacker, interactive chat, and OpenAI-compatible HTTP API — is written from scratch with only **4 crates** (`memmap2`, `rayon`, `wgpu`, `pollster`).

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

### Dense Models — TinyLlama 1.1B, Llama-3.2-3B, Qwen2.5-3B & Mistral-7B

| Model & Mode | VRAM | Weight RAM | Decode Speed | Effective BW |
|---|---:|---:|---:|---:|
| **TinyLlama 1.1B (`Q8_0`) — Full GTX 1060 Vulkan** | **1.26 GB** | ~0 MB | **91.05 tok/s** | **100.08 GB/s** |
| **Llama-3.2-3B-Instruct (`Q4_K_M`) — Full GTX 1060 Vulkan** | **3.07 GB** | ~0 MB | **40.87 tok/s** | **82.18 GB/s** |
| **Qwen2.5-3B-Instruct (`Q4_K_M`) — Full GTX 1060 Vulkan** | **2.83 GB** | ~0 MB | **38.96 tok/s** | **74.93 GB/s** |
| TinyLlama 1.1B (`Q8_0`) — Pure-Rust CPU (`--mode mmap`, AVX2) | 0 MB | 1,171 MB | 8.81 tok/s | 9.68 GB/s |
| Mistral-7B-v0.3 (`Q4_K_M`, 4.37 GB) — 24 GPU + 8 RAM | 4.51 GB | ~1,100 MB | 1.67 tok/s | 7.19 GB/s |
| TinyLlama 1.1B (`Q8_0`) — Unbuffered Direct NVMe (`--direct-io`) | 0 MB | 93.6 MB | 0.68 tok/s | 0.75 GB/s |

### Mixture-of-Experts — OLMoE-1B-7B (`Q4_0`, 3.94 GB) & Qwen3-30B-A3B (**30B**, `Q4_0`, 17.63 GB!)

| Model & Mode | VRAM | Expert RAM | Hit Rate | Decode Speed |
|---|---:|---:|---:|---:|
| **OLMoE 7B — GTX 1060 3-Tier + Q6_K Head (`--expert-cache-mb 3600`)** | **4.21 GB** | 1,024 MB | **96.3%** | **24.24 tok/s** |
| **OLMoE 7B — 3-Tier + Async 1-Read `.ssdexp` Direct NVMe (`512 MB VRAM`)** | **0.98 GB** | 2,048 MB | **68.4%** | **3.19 tok/s** |
| **Qwen3-30B-A3B (30B!) — 3-Tier GTX 1060 + 2D Q6_K Head + Direct NVMe** | **4.06 GB** | 12,000 MB | **95.5%** | **4.69 tok/s** |
| Qwen3-30B-A3B (30B!) — CPU Full RAM (`--mode mmap`) | 0 GB | 17,630 MB | 100% | 1.68 tok/s |
| Mistral-7B-v0.3 (7.7 GB Dense) — 16 GPU + 16 RAM (`--mode mmap`) | 4.19 GB | 3,510 MB | — | 1.74 tok/s |

## Quickstart

```powershell
# Build in release mode (auto-enables AVX2+FMA via .cargo/config.toml)
cargo build --release

# Run unit tests
cargo test

# 1. Full GTX 1060 GPU inference (91 tok/s on TinyLlama 1.1B!)
.\target\release\ssdllm.exe models\tinyllama-1.1b-chat-v1.0.Q8_0.gguf --gpu-layers 22 -n 128

# 2. 3-Tier GPU + RAM + NVMe MoE inference (24 tok/s on OLMoE 7B!)
.\target\release\ssdllm.exe models\OLMoE-1B-7B-0924-Instruct-Q4_0.gguf --gpu-layers 16 --expert-cache-mb 3600 --ram-expert-cache-mb 1024 -n 64

# 3. Pack MoE experts into a contiguous 1-read .ssdexp file for Direct NVMe
.\target\release\ssdllm.exe pack models\OLMoE-1B-7B-0924-Instruct-Q4_0.gguf models\olmoe.ssdexp
.\target\release\ssdllm.exe models\OLMoE-1B-7B-0924-Instruct-Q4_0.gguf --gpu-layers 16 --direct-io --expert-cache-mb 512 --expert-pack models\olmoe.ssdexp

# 4. Interactive multi-turn chat (persistent KV cache!)
.\target\release\ssdllm.exe chat models\OLMoE-1B-7B-0924-Instruct-Q4_0.gguf --gpu-layers 16 --expert-cache-mb 3600

# 5. OpenAI-compatible local HTTP server (drop-in for Ollama/OpenAI clients)
.\target\release\ssdllm.exe serve models\tinyllama-1.1b-chat-v1.0.Q8_0.gguf --gpu-layers 22 --port 8080
```

## Learning Guide

See [GUIDE.md](GUIDE.md) for a milestone-by-milestone deep dive into every algorithm, memory layout, and benchmark discovery.

## License

MIT — see [LICENSE](LICENSE).
