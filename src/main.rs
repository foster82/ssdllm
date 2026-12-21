//! # ssdllm — A From-Scratch 3-Tier & MoE SSD-Streamed LLM Inference Engine
//!
//! Subcommands:
//! - `ssdllm [run] <model.gguf> [options]`   Single-prompt generation & benchmark
//! - `ssdllm chat <model.gguf> [options]`    Interactive multi-turn chat (persistent KV cache)
//! - `ssdllm serve <model.gguf> [options]`   OpenAI-compatible HTTP server (`/v1/chat/completions`)
//! - `ssdllm pack <in.gguf> <out.ssdexp>`    Repack MoE experts into contiguous 4096B-aligned GPU SoA format

mod cluster;
mod gguf;
mod gpu;
mod gpu_moe;
mod math;
mod model;
mod moe;
mod pack;
mod server;
mod streamer;
mod tokenizer;

use gguf::GgufFile;
use gpu::{GpuEngine, MAX_PREFILL_BATCH};
use gpu_moe::GpuMoeEngine;
use model::{apply_repeat_penalty, sample_argmax, sample_top_p, LlamaModel, RunState};
use moe::{CachePolicy, ExpertCache, MoeStats};
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;
use streamer::{LayerStreamer, StreamStats};
use tokenizer::Tokenizer;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RunMode {
    Mmap,
    Stream,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Command {
    Run,
    Chat,
    Serve,
    Worker,
}

fn print_help() {
    println!("ssdllm — From-scratch 3-tier (VRAM -> RAM -> NVMe) LLM inference engine");
    println!();
    println!("Usage:");
    println!("  ssdllm [run] <model.gguf> [options]       Run single prompt & benchmark");
    println!("  ssdllm chat  <model.gguf> [options]       Interactive multi-turn chat");
    println!("  ssdllm serve <model.gguf> [options]       Web Chat UI + OpenAI HTTP API");
    println!("  ssdllm worker <model.gguf> [options]      Distributed LAN cluster worker node");
    println!("  ssdllm pack  <model.gguf> <out.ssdexp>    Pack MoE experts for 1-read NVMe");
    println!("  ssdllm pull  <hf-repo> <file.gguf>        Download a GGUF model from Hugging Face");
    println!();
    println!("Options:");
    println!("  -p, --prompt <text>           Input prompt (for run)");
    println!("  -n, --steps <N>               Max tokens to generate (default: 48)");
    println!("  -t, --temp <T>                Sampling temperature, 0 = greedy (default: 0)");
    println!("      --top-p <P>               Top-p nucleus threshold (default: 0.9)");
    println!("      --min-p <P>               Min-p dynamic tail filter (default: 0.05)");
    println!("      --repeat-penalty <R>      Repetition penalty (default: 1.1 chat/serve, 1.0 run)");
    println!("      --system <text>           System prompt for interactive chat");
    println!("  -m, --mode <mmap|stream>      Host loading mode (default: mmap)");
    println!("      --direct-io               Bypass Windows OS file cache (FILE_FLAG_NO_BUFFERING)");
    println!("  -ngl, --gpu-layers <K>        Offload K layers to GPU VRAM (or >0 for GPU MoE)");
    println!("      --expert-cache-mb <M|auto> Tier 1 MoE expert cache (default: auto for GPU, 512 for CPU)");
    println!("      --ram-expert-cache-mb <R>  Tier 2 RAM expert cache in GPU MoE mode (default: 2048)");
    println!("      --cache-policy <lru|lfu>   CPU MoE cache eviction policy (default: lru)");
    println!("      --expert-pack <f0[,f1..]>  Pre-packed .ssdexp file(s) (comma-separated for Multi-SSD Striping!)");
    println!("      --draft <small.gguf>       Draft model for lossless Speculative Decoding");
    println!("      --draft-k <K>              Draft tokens per speculative verify step (default: 4)");
    println!("      --no-think                 Skip <think> reasoning block on Qwen3 models");
    println!("      --layers <START..END>      Layer slice for cluster mode (e.g. 0..18 or 18..36)");
    println!("      --workers <ip:port,...>    Remote cluster worker(s) for pipeline parallelism");
    println!("      --port <P>                 Port for `serve` (8080) or `worker` (9001)");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();

    // Handle `ssdllm pull <hf-repo> <file.gguf>` immediately (zero extra crates!)
    if args.get(1).map(|s| s.as_str()) == Some("pull") {
        if args.len() < 4 {
            eprintln!("Usage: ssdllm pull <hf-repo> <file.gguf>");
            eprintln!("Example: ssdllm pull bartowski/Llama-3.2-3B-Instruct-GGUF Llama-3.2-3B-Instruct-Q4_K_M.gguf");
            std::process::exit(1);
        }
        let repo = &args[2];
        let file = &args[3];
        let _ = std::fs::create_dir_all("models");
        let dest = format!("models/{file}");
        let url = format!("https://huggingface.co/{repo}/resolve/main/{file}");
        println!("Downloading {url} -> {dest} ...");
        let status = std::process::Command::new("curl")
            .args(["-L", "-C", "-", "--progress-bar", "-o", &dest, &url])
            .status();
        match status {
            Ok(s) if s.success() => println!("Done! Saved to {dest}"),
            Ok(s) => {
                eprintln!("Download failed (exit code {:?})", s.code());
                std::process::exit(1);
            }
            Err(e) => {
                eprintln!("Failed to invoke curl: {e}");
                std::process::exit(1);
            }
        }
        return;
    }

    // Handle `ssdllm pack <in.gguf> <out.ssdexp>` immediately
    if args.get(1).map(|s| s.as_str()) == Some("pack") {
        if args.len() < 4 {
            eprintln!("Usage: ssdllm pack <model.gguf> <out.ssdexp>");
            std::process::exit(1);
        }
        if let Err(e) = pack::pack_moe_experts(&args[2], &args[3]) {
            eprintln!("Pack error: {e}");
            std::process::exit(1);
        }
        return;
    }

    let mut cmd = Command::Run;
    let mut i = 1usize;
    if let Some(first) = args.get(1) {
        match first.as_str() {
            "run" => {
                cmd = Command::Run;
                i = 2;
            }
            "chat" => {
                cmd = Command::Chat;
                i = 2;
            }
            "serve" => {
                cmd = Command::Serve;
                i = 2;
            }
            "worker" => {
                cmd = Command::Worker;
                i = 2;
            }
            "--help" | "-h" => {
                print_help();
                return;
            }
            _ => {}
        }
    }

    let mut model_path = "models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf".to_string();
    let mut prompt =
        "Once upon a time, a curious engineer built an AI engine from scratch.".to_string();
    let mut steps: usize = if cmd == Command::Chat { 160 } else { 48 };
    let mut temp: f32 = if cmd == Command::Chat { 0.7 } else { 0.0 };
    let mut top_p: f32 = 0.9;
    let mut min_p: f32 = 0.05;
    let mut repeat_penalty: f32 = if cmd == Command::Run { 1.0 } else { 1.1 };
    let mut system_prompt: Option<String> = None;
    let mut mode = RunMode::Mmap;
    let mut direct_io = false;
    let mut gpu_layers: usize = 0;
    let mut expert_cache_mb: Option<usize> = None; // None = "auto" on GPU, 512 on CPU
    let mut ram_expert_cache_mb: usize = 2048;
    let mut cache_policy = CachePolicy::Lru;
    let mut expert_pack: Option<PathBuf> = None;
    let mut draft_path: Option<String> = None;
    let mut draft_k: usize = 4;
    let mut no_think = false;
    let mut port: u16 = if cmd == Command::Worker { 9001 } else { 8080 };
    let mut layer_range: Option<(usize, usize)> = None;
    let mut worker_addrs: Vec<String> = Vec::new();

    while i < args.len() {
        match args[i].as_str() {
            "--prompt" | "-p" => {
                i += 1;
                if i < args.len() {
                    prompt = args[i].clone();
                }
            }
            "--steps" | "-n" => {
                i += 1;
                if i < args.len() {
                    steps = args[i].parse().expect("Invalid --steps");
                }
            }
            "--temp" | "-t" => {
                i += 1;
                if i < args.len() {
                    temp = args[i].parse().expect("Invalid --temp");
                }
            }
            "--top-p" => {
                i += 1;
                if i < args.len() {
                    top_p = args[i].parse().expect("Invalid --top-p");
                }
            }
            "--min-p" => {
                i += 1;
                if i < args.len() {
                    min_p = args[i].parse().expect("Invalid --min-p");
                }
            }
            "--repeat-penalty" => {
                i += 1;
                if i < args.len() {
                    repeat_penalty = args[i].parse().expect("Invalid --repeat-penalty");
                }
            }
            "--system" => {
                i += 1;
                if i < args.len() {
                    system_prompt = Some(args[i].clone());
                }
            }
            "--mode" | "-m" => {
                i += 1;
                if i < args.len() {
                    mode = match args[i].as_str() {
                        "mmap" => RunMode::Mmap,
                        "stream" => RunMode::Stream,
                        other => {
                            eprintln!("Unknown --mode '{other}'. Use 'mmap' or 'stream'.");
                            std::process::exit(1);
                        }
                    };
                }
            }
            "--direct-io" => direct_io = true,
            "--gpu-layers" | "-ngl" => {
                i += 1;
                if i < args.len() {
                    gpu_layers = args[i].parse().expect("Invalid --gpu-layers");
                }
            }
            "--expert-cache-mb" => {
                i += 1;
                if i < args.len() {
                    if args[i].eq_ignore_ascii_case("auto") {
                        expert_cache_mb = None;
                    } else {
                        expert_cache_mb = Some(args[i].parse().expect("Invalid --expert-cache-mb"));
                    }
                }
            }
            "--no-think" => no_think = true,
            "--ram-expert-cache-mb" => {
                i += 1;
                if i < args.len() {
                    ram_expert_cache_mb = args[i].parse().expect("Invalid --ram-expert-cache-mb");
                }
            }
            "--cache-policy" => {
                i += 1;
                if i < args.len() {
                    cache_policy = match args[i].as_str() {
                        "lru" => CachePolicy::Lru,
                        "lfu" => CachePolicy::Lfu,
                        other => {
                            eprintln!("Unknown --cache-policy '{other}'. Use 'lru' or 'lfu'.");
                            std::process::exit(1);
                        }
                    };
                }
            }
            "--expert-pack" => {
                i += 1;
                if i < args.len() {
                    expert_pack = Some(PathBuf::from(&args[i]));
                }
            }
            "--draft" => {
                i += 1;
                if i < args.len() {
                    draft_path = Some(args[i].clone());
                }
            }
            "--draft-k" => {
                i += 1;
                if i < args.len() {
                    draft_k = args[i].parse::<usize>().expect("Invalid --draft-k").clamp(1, MAX_PREFILL_BATCH - 1);
                }
            }
            "--layers" => {
                i += 1;
                if i < args.len() {
                    let s = &args[i];
                    let (a, b) = s.split_once("..").unwrap_or_else(|| {
                        eprintln!("Invalid --layers '{s}'. Expected START..END (e.g. 18..36)");
                        std::process::exit(1);
                    });
                    let start: usize = a.parse().expect("Invalid --layers start");
                    let end: usize = b.parse().expect("Invalid --layers end");
                    layer_range = Some((start, end));
                }
            }
            "--workers" => {
                i += 1;
                if i < args.len() {
                    worker_addrs = args[i]
                        .split(',')
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .collect();
                }
            }
            "--port" => {
                i += 1;
                if i < args.len() {
                    port = args[i].parse().expect("Invalid --port");
                }
            }
            "--help" | "-h" => {
                print_help();
                return;
            }
            arg if !arg.starts_with('-') => model_path = arg.to_string(),
            other => {
                eprintln!("Unknown argument: {other}");
                std::process::exit(1);
            }
        }
        i += 1;
    }

    // Bind HTTP listener ONCE before entering the reload loop (enables live model switching!)
    let serve_listener = if cmd == Command::Serve {
        let addr = format!("127.0.0.1:{port}");
        Some(std::net::TcpListener::bind(&addr).unwrap_or_else(|e| {
            eprintln!("Failed to bind {addr}: {e}");
            std::process::exit(1);
        }))
    } else {
        None
    };

    loop {
    // 1. Load model & tokenizer
    let t0 = Instant::now();
    let gguf = GgufFile::open(&model_path).unwrap_or_else(|e| {
        eprintln!("Error: {e}");
        std::process::exit(1);
    });
    let tok = Tokenizer::from_gguf(&gguf).expect("Failed to load tokenizer");
    let max_seq_cap = if gpu_layers > 0 { 8192 } else { 2048 };
    let model = LlamaModel::from_gguf(&gguf, max_seq_cap).expect("Failed to load model");
    let mut state = RunState::new(&model.config);
    let cfg = &model.config;

    let mut gpu_moe = if cfg.is_moe() && gpu_layers > 0 {
        Some(
            GpuMoeEngine::new(
                &model_path,
                &gguf,
                &model,
                expert_cache_mb,
                ram_expert_cache_mb,
                direct_io,
                expert_pack.as_deref(),
            )
            .unwrap_or_else(|e| {
                eprintln!("GPU MoE init failed: {e}");
                std::process::exit(1);
            }),
        )
    } else {
        None
    };

    let cpu_expert_cache_mb = expert_cache_mb.unwrap_or(512);
    let mut expert_cache = if cfg.is_moe() && gpu_moe.is_none() && mode == RunMode::Stream {
        Some(
            ExpertCache::new(
                &model_path,
                &gguf,
                cfg.n_layers,
                cfg.n_experts,
                cpu_expert_cache_mb,
                direct_io,
                cache_policy,
            )
            .expect("Failed to initialize MoE ExpertCache"),
        )
    } else {
        None
    };

    let (local_start, local_end) = if cmd == Command::Worker {
        layer_range.unwrap_or((cfg.n_layers / 2, cfg.n_layers))
    } else if !worker_addrs.is_empty() {
        let (_, end) = layer_range.unwrap_or((0, gpu_layers.min(cfg.n_layers)));
        (0, end.min(cfg.n_layers))
    } else {
        (0, cfg.n_layers)
    };

    let gpu = if !cfg.is_moe() && gpu_layers > 0 {
        if cmd == Command::Worker {
            Some(
                GpuEngine::new_range(&model, local_start, local_end, false).unwrap_or_else(|e| {
                    eprintln!("Worker GPU init failed: {e}");
                    std::process::exit(1);
                }),
            )
        } else if !worker_addrs.is_empty() {
            Some(
                GpuEngine::new_range(&model, 0, local_end, true).unwrap_or_else(|e| {
                    eprintln!("Coordinator GPU init failed: {e}");
                    std::process::exit(1);
                }),
            )
        } else {
            let offload_head = gpu_layers >= cfg.n_layers;
            Some(GpuEngine::new(&model, gpu_layers, offload_head).unwrap_or_else(|e| {
                eprintln!("GPU init failed: {e}");
                std::process::exit(1);
            }))
        }
    } else {
        None
    };

    if cmd == Command::Worker {
        if let Err(e) = cluster::run_worker(
            port,
            local_start,
            local_end,
            &model,
            gpu.as_ref(),
            &mut state,
        ) {
            eprintln!("Worker error: {e}");
            std::process::exit(1);
        }
        return;
    }

    let mut cluster_client = if !worker_addrs.is_empty() {
        let cl = cluster::ClusterClient::connect(&worker_addrs, local_end, cfg.n_layers, cfg.dim)
            .unwrap_or_else(|e| {
                eprintln!("Cluster init failed: {e}");
                std::process::exit(1);
            });
        println!(
            "Cluster:    Local [0..{local_end}] -> {} (f16 LAN Pipeline Parallel!)",
            cl.summary()
        );
        Some(cl)
    } else {
        None
    };

    let n_gpu = gpu.as_ref().map(|g| g.n_gpu_layers).unwrap_or(0);
    let mut streamer = if !cfg.is_moe() && mode == RunMode::Stream && n_gpu < cfg.n_layers {
        Some(
            LayerStreamer::new(&model_path, &gguf, cfg.n_layers, direct_io)
                .expect("Failed to initialize LayerStreamer"),
        )
    } else {
        None
    };

    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let bytes_per_tok = model.bytes_per_token();

    println!("=== ssdllm ===");
    println!(
        "Model:      {} ({:.2} GB, GGUF v{})",
        model_path,
        gguf.file_size() as f64 / 1e9,
        gguf.version
    );
    if cfg.is_moe() {
        println!(
            "Arch (MoE): {} | dim={} exp_hidden={} layers={} heads={} experts={}/{} active ({:.1}%) vocab={}",
            cfg.arch,
            cfg.dim,
            cfg.hidden_dim,
            cfg.n_layers,
            cfg.n_heads,
            cfg.n_experts_used,
            cfg.n_experts,
            (cfg.n_experts_used as f64 / cfg.n_experts as f64) * 100.0,
            cfg.vocab_size
        );
        if let Some(ref gm) = gpu_moe {
            if gm.is_static_full_vram {
                println!(
                    "GPU MoE:    {} ({}) | Fixed {:.2} GB{} | ALL {}/{} experts in VRAM ({:.2} GB, STATIC 1-SUBMIT!) | init {:.0} ms",
                    gm.adapter_name,
                    gm.backend_name,
                    gm.fixed_vram_bytes as f64 / 1e9,
                    if gm.has_gpu_output_head { " + Q6_K head" } else { "" },
                    gm.max_vram_experts,
                    gm.total_experts_in_model,
                    gm.cache_vram_bytes as f64 / 1e9,
                    load_ms
                );
            } else {
                println!(
                    "GPU MoE:    {} ({}) | Fixed {:.2} GB{} | Tier 1 VRAM {:.2} GB ({}/{} exp) | Tier 2 RAM {} MB ({} exp) | {}{} | init {:.0} ms",
                    gm.adapter_name,
                    gm.backend_name,
                    gm.fixed_vram_bytes as f64 / 1e9,
                    if gm.has_gpu_output_head { " + Q6_K head" } else { "" },
                    gm.cache_vram_bytes as f64 / 1e9,
                    gm.max_vram_experts,
                    gm.total_experts_in_model,
                    ram_expert_cache_mb,
                    gm.max_ram_experts,
                    if direct_io { "Tier 3 DIRECT NVMe" } else { "Tier 3 OS-buffered SSD" },
                    if gm.ssd_pack_drives > 1 {
                        format!(" (.ssdexp {}-SSD STRIPED!)", gm.ssd_pack_drives)
                    } else if gm.using_ssd_pack {
                        " (.ssdexp 1-read!)".to_string()
                    } else {
                        String::new()
                    },
                    load_ms
                );
            }
        } else if let Some(ref ec) = expert_cache {
            println!(
                "MoE Cache:  {} MB {:?} budget ({}/{} experts = {:.1}% of model) | {:.2} MB/expert | {} | init {:.1} ms",
                cpu_expert_cache_mb,
                ec.policy,
                ec.max_entries,
                ec.total_experts_in_model,
                (ec.max_entries as f64 / ec.total_experts_in_model as f64) * 100.0,
                ec.expert_bytes as f64 / 1e6,
                if direct_io { "DIRECT I/O unbuffered NVMe" } else { "OS-buffered SSD" },
                load_ms
            );
        } else {
            println!(
                "MoE Mode:   mmap (active weights {:.2} GB/tok out of {:.2} GB total) | init {:.1} ms",
                bytes_per_tok as f64 / 1e9,
                gguf.file_size() as f64 / 1e9,
                load_ms
            );
        }
    } else {
        println!(
            "Arch:       {} | dim={} hidden={} layers={} heads={} kv_heads={} vocab={}",
            cfg.arch, cfg.dim, cfg.hidden_dim, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads, cfg.vocab_size
        );
        if let Some(ref g) = gpu {
            println!(
                "Tier 1 GPU: {} ({}) | {}/{} layers{} in VRAM ({:.2} GB) | init {:.0} ms",
                g.adapter_name,
                g.backend_name,
                g.n_gpu_layers,
                cfg.n_layers,
                if g.has_output_head { " + output head" } else { "" },
                g.vram_bytes as f64 / 1e9,
                load_ms
            );
        }
        if n_gpu < cfg.n_layers {
            let host_layers = cfg.n_layers - n_gpu;
            if let Some(ref s) = streamer {
                println!(
                    "Tier 3 SSD: {} layers streamed ({}) | 2 ping-pong buffers = {:.1} MB RAM",
                    host_layers,
                    if direct_io { "DIRECT I/O unbuffered NVMe" } else { "OS-buffered" },
                    s.buffer_ram_bytes as f64 / 1e6
                );
            } else {
                println!(
                    "Tier 2 RAM: {} layers via mmap (loaded in {:.1} ms)",
                    host_layers, load_ms
                );
            }
        }
    }

    let effective_max_seq = gpu_moe
        .as_ref()
        .map(|gm| gm.max_kv_seq)
        .or_else(|| gpu.as_ref().map(|g| g.max_kv_seq))
        .unwrap_or(cfg.max_seq_len);

    // Helper closure to run 1 forward step across whichever backend is active.
    // When `need_logits` is false (prompt prefill tokens 0..N-2) and all dense
    // layers are on GPU, we skip the output head & CPU readback for 2-4x faster prefill!
    let mut rng_state: u64 = 0x1234_5678_9ABC_DEF0;

    let mut step_forward = |token: u32,
                            pos: usize,
                            need_logits: bool,
                            state: &mut RunState,
                            dstats: &mut StreamStats,
                            mstats: &mut MoeStats,
                            gpu_moe: &mut Option<GpuMoeEngine>| {
        if let Some(ref mut cl) = cluster_client {
            model.embed_token_only(token, state);
            if let Some(ref g) = gpu {
                g.run_slice(&state.x, pos, &mut state.xb);
                state.x.copy_from_slice(&state.xb);
            } else if local_end > 0 {
                model.forward_layer_range_cpu(0, local_end, pos, state);
            }
            cl.forward_workers(&mut state.x, pos, 1)
                .expect("Cluster worker forward failed");
            if need_logits {
                let ran_gpu_head = gpu
                    .as_ref()
                    .map(|g| g.run_output_head(&state.x, &mut state.logits))
                    .unwrap_or(false);
                if !ran_gpu_head {
                    model.compute_logits_only_cpu(state);
                }
            }
        } else if cfg.is_moe() {
            if let Some(ref mut gm) = gpu_moe {
                model.embed_token_only(token, state);
                let got_logits = gm.forward_all_layers(
                    &state.x,
                    pos,
                    need_logits,
                    &mut state.xb,
                    &mut state.logits,
                    &mut state.router_logits,
                    mstats,
                );
                if need_logits && !got_logits {
                    state.x.copy_from_slice(&state.xb);
                    model.compute_logits_only_cpu(state);
                }
            } else {
                model.forward_moe(token, pos, state, expert_cache.as_mut(), mstats);
            }
        } else if !need_logits
            && gpu
                .as_ref()
                .map(|g| g.n_gpu_layers == cfg.n_layers)
                .unwrap_or(false)
        {
            model.embed_token_only(token, state);
            gpu.as_ref().unwrap().run_prefill_only(&state.x, pos);
        } else {
            model.forward_tiered(token, pos, state, gpu.as_ref(), streamer.as_mut(), dstats);
        }
    };

    match cmd {
        Command::Worker => unreachable!(),
        Command::Serve => {
            let model_name = std::path::Path::new(&model_path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("ssdllm")
                .to_string();

            // Discover other local `.gguf` models in the same directory for `/v1/models`
            let mut available_models = vec![model_name.clone()];
            if let Some(parent) = std::path::Path::new(&model_path).parent() {
                let dir = if parent.as_os_str().is_empty() {
                    std::path::Path::new(".")
                } else {
                    parent
                };
                if let Ok(entries) = std::fs::read_dir(dir) {
                    let mut others: Vec<String> = entries
                        .flatten()
                        .filter_map(|e| {
                            let name = e.file_name().to_string_lossy().into_owned();
                            if name.ends_with(".gguf") && name != model_name {
                                Some(name)
                            } else {
                                None
                            }
                        })
                        .collect();
                    others.sort();
                    available_models.extend(others);
                }
            }

            // Precompute token IDs that start with '{' for fast JSON-mode opening guard
            let json_open_tokens: Vec<u32> = (0..cfg.vocab_size as u32)
                .filter(|&id| tok.decode_piece(id, None).trim_start().starts_with('{'))
                .collect();

            struct EngineBackend<'a, 'b, F> {
                model: &'b LlamaModel<'a>,
                cfg: &'b model::ModelConfig,
                tok: &'b Tokenizer,
                state: &'b mut RunState,
                gpu: &'b Option<GpuEngine>,
                gpu_moe: &'b mut Option<GpuMoeEngine>,
                step_forward: &'b mut F,
                cached_tokens: Vec<u32>,
                effective_max_seq: usize,
                repeat_penalty: f32,
                top_p: f32,
                min_p: f32,
                rng_state: &'b mut u64,
                json_open_tokens: &'b [u32],
            }

            impl<'a, 'b, F> server::ServeBackend for EngineBackend<'a, 'b, F>
            where
                F: FnMut(u32, usize, bool, &mut RunState, &mut StreamStats, &mut MoeStats, &mut Option<GpuMoeEngine>),
            {
                fn generate(
                    &mut self,
                    req_prompt: &str,
                    max_toks: usize,
                    req_temp: f32,
                    json_mode: bool,
                    on_token: &mut dyn FnMut(&str) -> bool,
                ) -> server::ServeResult {
                    let ptoks = self.tok.encode(req_prompt, self.tok.add_bos_default);
                    if ptoks.is_empty() {
                        return server::ServeResult {
                            reply: String::new(),
                            prompt_tokens: 0,
                            prefix_cached: 0,
                            gen_tokens: 0,
                            secs: 0.0,
                            cache_summary: String::new(),
                        };
                    }
                    // Prefix KV Caching: reuse matching prefix tokens already in VRAM KV cache!
                    let max_prefix = ptoks.len().saturating_sub(1).min(self.cached_tokens.len());
                    let mut prefix_len = 0usize;
                    while prefix_len < max_prefix && self.cached_tokens[prefix_len] == ptoks[prefix_len] {
                        prefix_len += 1;
                    }
                    self.cached_tokens.truncate(prefix_len);

                    let t_gen = Instant::now();
                    let mut dstats = StreamStats::default();
                    let mut mstats = MoeStats::default();
                    let mut out_text = String::new();
                    let mut generated = 0usize;
                    let total = (ptoks.len() + max_toks).min(self.effective_max_seq);

                    // Batched prefill for ONLY the uncached prompt suffix `prefix_len .. ptoks.len() - 1`!
                    let mut pos = prefix_len;
                    let n_last_prefill = ptoks.len().saturating_sub(1);
                    if !self.cfg.is_moe()
                        && n_last_prefill.saturating_sub(pos) >= 2
                        && self.gpu.as_ref().map(|g| g.n_gpu_layers == self.cfg.n_layers).unwrap_or(false)
                    {
                        let g = self.gpu.as_ref().unwrap();
                        let mut batch_buf = Vec::with_capacity(MAX_PREFILL_BATCH * self.cfg.dim);
                        while pos < n_last_prefill {
                            let bs = (n_last_prefill - pos).min(MAX_PREFILL_BATCH);
                            batch_buf.clear();
                            for k in 0..bs {
                                self.model.embed_token_only(ptoks[pos + k], self.state);
                                batch_buf.extend_from_slice(&self.state.x);
                                self.cached_tokens.push(ptoks[pos + k]);
                            }
                            g.prefill_batch(&batch_buf, pos, bs);
                            pos += bs;
                        }
                    } else if self.cfg.is_moe() && n_last_prefill.saturating_sub(pos) >= 2 {
                        if let Some(ref mut gm) = self.gpu_moe {
                            if !gm.is_static_full_vram {
                                let mut batch_buf = Vec::with_capacity(gpu_moe::MAX_MOE_PREFILL * self.cfg.dim);
                                while pos < n_last_prefill {
                                    let bs = (n_last_prefill - pos).min(gpu_moe::MAX_MOE_PREFILL);
                                    batch_buf.clear();
                                    for k in 0..bs {
                                        self.model.embed_token_only(ptoks[pos + k], self.state);
                                        batch_buf.extend_from_slice(&self.state.x);
                                        self.cached_tokens.push(ptoks[pos + k]);
                                    }
                                    gm.prefill_batch_dynamic(&batch_buf, pos, bs, &mut mstats);
                                    pos += bs;
                                }
                            }
                        }
                    }

                    let mut token = ptoks[pos];
                    let mut prev = if pos > 0 { Some(ptoks[pos - 1]) } else { None };
                    let mut recent: Vec<u32> = ptoks.clone();

                    // JSON-mode state machine: guarantees opening '{' & stops immediately at closing '}'
                    let mut json_started = false;
                    let mut json_depth: i32 = 0;
                    let mut json_in_str = false;
                    let mut json_esc = false;

                    for cur_pos in pos..total {
                        let need_logits = cur_pos + 1 >= ptoks.len();
                        (self.step_forward)(
                            token,
                            cur_pos,
                            need_logits,
                            self.state,
                            &mut dstats,
                            &mut mstats,
                            self.gpu_moe,
                        );
                        self.cached_tokens.push(token);
                        let next_tok = if cur_pos + 1 < ptoks.len() {
                            ptoks[cur_pos + 1]
                        } else {
                            generated += 1;
                            apply_repeat_penalty(&mut self.state.logits, &recent, self.repeat_penalty);
                            if json_mode && !json_started && !self.json_open_tokens.is_empty() {
                                // Constrain first token to start with '{'
                                *self
                                    .json_open_tokens
                                    .iter()
                                    .max_by(|&&a, &&b| {
                                        self.state.logits[a as usize]
                                            .total_cmp(&self.state.logits[b as usize])
                                    })
                                    .unwrap()
                            } else if req_temp <= 0.0 {
                                sample_argmax(&self.state.logits)
                            } else {
                                sample_top_p(
                                    &mut self.state.logits,
                                    req_temp,
                                    self.top_p,
                                    self.min_p,
                                    self.rng_state,
                                )
                            }
                        };
                        if cur_pos + 1 >= ptoks.len() {
                            if self.tok.is_stop_token(next_tok) {
                                break;
                            }
                            recent.push(next_tok);
                            let mut piece = self.tok.decode_piece(next_tok, prev);
                            let mut json_done = false;
                            if json_mode {
                                let mut cut_at = None;
                                for (idx, ch) in piece.char_indices() {
                                    if json_esc {
                                        json_esc = false;
                                        continue;
                                    }
                                    if json_in_str {
                                        if ch == '\\' {
                                            json_esc = true;
                                        } else if ch == '"' {
                                            json_in_str = false;
                                        }
                                        continue;
                                    }
                                    match ch {
                                        '"' => json_in_str = true,
                                        '{' => {
                                            json_started = true;
                                            json_depth += 1;
                                        }
                                        '}' => {
                                            json_depth -= 1;
                                            if json_started && json_depth <= 0 {
                                                cut_at = Some(idx + ch.len_utf8());
                                                json_done = true;
                                                break;
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                                if let Some(end) = cut_at {
                                    piece.truncate(end);
                                }
                            }
                            out_text.push_str(&piece);
                            if !on_token(&piece) {
                                // Client cancelled (Stop button clicked!) -> halt GPU immediately!
                                break;
                            }
                            if json_done {
                                break;
                            }
                            if out_text.ends_with("\nUser:") {
                                out_text.truncate(out_text.len() - 6);
                                break;
                            }
                        }
                        prev = Some(token);
                        token = next_tok;
                    }
                    let cache_summary = if mstats.total_expert_lookups > 0 {
                        format!(
                            "VRAM {:.0}% | 3-Tier {:.0}%",
                            mstats.vram_hit_rate_pct(),
                            mstats.hit_rate_pct()
                        )
                    } else if self.gpu_moe.as_ref().map(|g| g.is_static_full_vram).unwrap_or(false) {
                        "Static Full-VRAM 1-Submit".to_string()
                    } else {
                        "Tier 1 VRAM".to_string()
                    };
                    server::ServeResult {
                        reply: out_text,
                        prompt_tokens: ptoks.len(),
                        prefix_cached: prefix_len,
                        gen_tokens: generated,
                        secs: t_gen.elapsed().as_secs_f64(),
                        cache_summary,
                    }
                }

                fn embed(&mut self, text: &str) -> (Vec<f32>, usize) {
                    let toks = self.tok.encode(text, self.tok.add_bos_default);
                    if toks.is_empty() {
                        return (vec![0.0; self.cfg.dim], 0);
                    }
                    // Embedding overwrites KV cache slots 0..toks.len() -> reset prefix cache
                    self.cached_tokens.clear();
                    let n = toks.len().min(self.effective_max_seq);
                    let mut hidden = vec![0.0f32; self.cfg.dim];

                    if !self.cfg.is_moe()
                        && self.gpu.as_ref().map(|g| g.n_gpu_layers == self.cfg.n_layers).unwrap_or(false)
                    {
                        let g = self.gpu.as_ref().unwrap();
                        let n_pre = n.saturating_sub(1);
                        let mut pos = 0usize;
                        let mut batch_buf = Vec::with_capacity(MAX_PREFILL_BATCH * self.cfg.dim);
                        while pos < n_pre {
                            let bs = (n_pre - pos).min(MAX_PREFILL_BATCH);
                            batch_buf.clear();
                            for k in 0..bs {
                                self.model.embed_token_only(toks[pos + k], self.state);
                                batch_buf.extend_from_slice(&self.state.x);
                            }
                            g.prefill_batch(&batch_buf, pos, bs);
                            pos += bs;
                        }
                        self.model.embed_token_only(toks[n - 1], self.state);
                        g.run_hidden(&self.state.x, n - 1, &mut hidden);
                    } else {
                        // Mean-pooled token embeddings fallback for CPU/MoE
                        for &t in &toks[..n] {
                            self.model.embed_token_only(t, self.state);
                            for i in 0..self.cfg.dim {
                                hidden[i] += self.state.x[i];
                            }
                        }
                        let inv = 1.0 / n as f32;
                        for v in &mut hidden {
                            *v *= inv;
                        }
                    }

                    // L2-normalize so cosine similarity == dot product!
                    let norm = hidden.iter().map(|v| v * v).sum::<f32>().sqrt();
                    if norm > 1e-12 {
                        for v in &mut hidden {
                            *v /= norm;
                        }
                    }
                    (hidden, n)
                }
            }

            let mut backend = EngineBackend {
                model: &model,
                cfg: &cfg,
                tok: &tok,
                state: &mut state,
                gpu: &gpu,
                gpu_moe: &mut gpu_moe,
                step_forward: &mut step_forward,
                cached_tokens: Vec::new(),
                effective_max_seq,
                repeat_penalty,
                top_p,
                min_p,
                rng_state: &mut rng_state,
                json_open_tokens: &json_open_tokens,
            };

            let res = server::run_http_server(
                serve_listener.as_ref().unwrap(),
                &model_name,
                &available_models,
                tok.chat_template,
                no_think,
                &mut backend,
            );
            match res {
                Ok(Some(next_file)) => {
                    let parent = std::path::Path::new(&model_path)
                        .parent()
                        .unwrap_or_else(|| std::path::Path::new(""));
                    model_path = parent.join(&next_file).to_string_lossy().into_owned();
                    expert_pack = None;
                    continue;
                }
                Ok(None) => break,
                Err(e) => {
                    eprintln!("Server error: {e}");
                    std::process::exit(1);
                }
            }
        }
        Command::Chat => {
            println!(
                "=== Interactive Chat (Template: {:?} | Persistent KV cache | Type 'exit' to quit) ===",
                tok.chat_template
            );
            let stdin = io::stdin();
            let mut pos = 0usize;
            let mut prev_tok: Option<u32> = None;
            let mut dstats = StreamStats::default();
            let mut mstats = MoeStats::default();

            loop {
                print!("\nYou> ");
                let _ = io::stdout().flush();
                let mut line = String::new();
                if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
                    break;
                }
                let user_msg = line.trim();
                if user_msg.is_empty() {
                    continue;
                }
                if user_msg.eq_ignore_ascii_case("exit") || user_msg.eq_ignore_ascii_case("quit") {
                    break;
                }

                let turn_prompt = tok.format_chat_turn(
                    user_msg,
                    pos == 0,
                    no_think,
                    system_prompt.as_deref(),
                );
                let turn_tokens = tok.encode(&turn_prompt, pos == 0 && tok.add_bos_default);
                if pos + turn_tokens.len() + 8 >= effective_max_seq {
                    println!("[Context full ({effective_max_seq} tokens) — resetting KV cache]");
                    pos = 0;
                }

                // Prefill this turn's prompt tokens into the live KV cache (batched when possible!)
                let n_turn_prefill = turn_tokens.len().saturating_sub(1);
                let mut t_idx = 0usize;
                if !cfg.is_moe()
                    && n_turn_prefill >= 2
                    && gpu.as_ref().map(|g| g.n_gpu_layers == cfg.n_layers).unwrap_or(false)
                {
                    let g = gpu.as_ref().unwrap();
                    let mut batch_buf = Vec::with_capacity(MAX_PREFILL_BATCH * cfg.dim);
                    while t_idx < n_turn_prefill {
                        let bs = (n_turn_prefill - t_idx).min(MAX_PREFILL_BATCH);
                        batch_buf.clear();
                        for k in 0..bs {
                            model.embed_token_only(turn_tokens[t_idx + k], &mut state);
                            batch_buf.extend_from_slice(&state.x);
                        }
                        g.prefill_batch(&batch_buf, pos, bs);
                        prev_tok = Some(turn_tokens[t_idx + bs - 1]);
                        pos += bs;
                        t_idx += bs;
                    }
                } else if cfg.is_moe() && n_turn_prefill >= 2 {
                    if let Some(ref mut gm) = gpu_moe {
                        if !gm.is_static_full_vram {
                            let mut batch_buf = Vec::with_capacity(gpu_moe::MAX_MOE_PREFILL * cfg.dim);
                            while t_idx < n_turn_prefill {
                                let bs = (n_turn_prefill - t_idx).min(gpu_moe::MAX_MOE_PREFILL);
                                batch_buf.clear();
                                for k in 0..bs {
                                    model.embed_token_only(turn_tokens[t_idx + k], &mut state);
                                    batch_buf.extend_from_slice(&state.x);
                                }
                                gm.prefill_batch_dynamic(&batch_buf, pos, bs, &mut mstats);
                                prev_tok = Some(turn_tokens[t_idx + bs - 1]);
                                pos += bs;
                                t_idx += bs;
                            }
                        }
                    }
                }
                for &t in &turn_tokens[t_idx..n_turn_prefill] {
                    step_forward(t, pos, false, &mut state, &mut dstats, &mut mstats, &mut gpu_moe);
                    prev_tok = Some(t);
                    pos += 1;
                }

                print!("AI> ");
                let _ = io::stdout().flush();
                let t_dec = Instant::now();
                let mut cur_tok = *turn_tokens.last().unwrap();
                let mut reply = String::new();
                let mut gen = 0usize;

                let mut chat_recent: Vec<u32> = turn_tokens.clone();
                for _ in 0..steps {
                    if pos >= effective_max_seq {
                        break;
                    }
                    step_forward(cur_tok, pos, true, &mut state, &mut dstats, &mut mstats, &mut gpu_moe);
                    pos += 1;
                    apply_repeat_penalty(&mut state.logits, &chat_recent, repeat_penalty);
                    let next_tok = if temp <= 0.0 {
                        sample_argmax(&state.logits)
                    } else {
                        sample_top_p(&mut state.logits, temp, top_p, min_p, &mut rng_state)
                    };
                    if tok.is_stop_token(next_tok) {
                        break;
                    }
                    chat_recent.push(next_tok);
                    let piece = tok.decode_piece(next_tok, prev_tok);
                    print!("{piece}");
                    let _ = io::stdout().flush();
                    reply.push_str(&piece);
                    prev_tok = Some(cur_tok);
                    cur_tok = next_tok;
                    gen += 1;
                    if reply.ends_with("\nUser:") {
                        break;
                    }
                }
                let dt = t_dec.elapsed().as_secs_f64();
                println!(
                    "\n  [{gen} tokens in {:.2}s ({:.1} tok/s) | context {pos}/{effective_max_seq}]",
                    dt,
                    gen as f64 / dt.max(1e-6),
                );
            }
        }
        Command::Run => {
            let prompt_tokens = tok.encode(&prompt, tok.add_bos_default);
            println!("Prompt:     \"{}\" ({} tokens)", prompt, prompt_tokens.len());
            println!("--------------------------------------------------");

            print!("{}", prompt);
            let _ = io::stdout().flush();

            let mut token = prompt_tokens[0];
            let mut prev_token = None;
            let mut prefill_time = 0.0f64;
            let mut decode_start: Option<Instant> = None;
            let mut generated = 0usize;
            let mut decode_stats = StreamStats::default();
            let mut prefill_stats = StreamStats::default();
            let mut decode_moe_stats = MoeStats::default();
            let mut prefill_moe_stats = MoeStats::default();

            let prefill_t0 = Instant::now();
            let total_steps = (prompt_tokens.len() + steps).min(effective_max_seq);

            // --- SPECULATIVE DECODING PATH (`--draft <small.gguf>`) ---
            if let Some(ref dpath) = draft_path {
                if cfg.is_moe() || gpu.as_ref().map(|g| g.n_gpu_layers != cfg.n_layers || !g.has_output_head).unwrap_or(true) {
                    eprintln!("Speculative decoding requires a full-GPU dense target model (`--gpu-layers <all>`).");
                    std::process::exit(1);
                }
                let t_draft_load = Instant::now();
                let draft_gguf = GgufFile::open(dpath).unwrap_or_else(|e| {
                    eprintln!("Failed to open draft model {dpath}: {e}");
                    std::process::exit(1);
                });
                let draft_model = LlamaModel::from_gguf(&draft_gguf, 2048).expect("Failed to load draft model");
                let mut draft_state = RunState::new(&draft_model.config);
                let g = gpu.as_ref().unwrap();
                let draft_gpu = g
                    .new_on_shared_device(&draft_model, draft_model.config.n_layers, true)
                    .expect("Failed to initialize draft GPU engine");
                println!(
                    "Speculative: Draft {} ({:.2} GB VRAM, shared GPU device, k={}) loaded in {:.0} ms",
                    dpath,
                    draft_gpu.vram_bytes as f64 / 1e9,
                    draft_k,
                    t_draft_load.elapsed().as_secs_f64() * 1000.0
                );
                // 1. Batched prefill BOTH target & draft models on `prompt_tokens[0..N-1]`
                let n_pre = prompt_tokens.len().saturating_sub(1);
                let mut pos = 0usize;
                let mut t_batch = Vec::with_capacity(MAX_PREFILL_BATCH * cfg.dim);
                let mut d_batch = Vec::with_capacity(MAX_PREFILL_BATCH * draft_model.config.dim);
                while pos < n_pre {
                    let bs = (n_pre - pos).min(MAX_PREFILL_BATCH);
                    t_batch.clear();
                    d_batch.clear();
                    for k in 0..bs {
                        model.embed_token_only(prompt_tokens[pos + k], &mut state);
                        t_batch.extend_from_slice(&state.x);
                        draft_model.embed_token_only(prompt_tokens[pos + k], &mut draft_state);
                        d_batch.extend_from_slice(&draft_state.x);
                    }
                    g.prefill_batch(&t_batch, pos, bs);
                    draft_gpu.prefill_batch(&d_batch, pos, bs);
                    pos += bs;
                }
                prefill_time = prefill_t0.elapsed().as_secs_f64();
                let dec_t0 = Instant::now();

                // 2. Speculative Draft -> Batched Verify -> Exact Acceptance Loop (GPU-side Argmax: 20-byte readback!)
                let mut cur_tok = prompt_tokens[pos];
                let mut prev_tok = if pos > 0 { Some(prompt_tokens[pos - 1]) } else { None };
                let mut verify_tokens = vec![0u32; draft_k + 1];
                let mut total_drafted = 0usize;
                let mut total_accepted = 0usize;
                let mut verify_steps = 0usize;

                while pos < total_steps && generated < steps {
                    let k = draft_k.min(total_steps - pos - 1).min(steps - generated);
                    if k == 0 {
                        // Final single token
                        model.embed_token_only(cur_tok, &mut state);
                        let next_tok = g.run_forward_argmax(&state.x, pos).unwrap_or_else(|| {
                            g.run_forward(&state.x, pos, &mut state.xb, &mut state.logits);
                            sample_argmax(&state.logits)
                        });
                        if !tok.is_stop_token(next_tok) {
                            print!("{}", tok.decode_piece(next_tok, prev_tok));
                            let _ = io::stdout().flush();
                            generated += 1;
                        }
                        break;
                    }

                    // Draft K tokens on the tiny fast draft model (4-byte GPU argmax readback!)
                    let mut drafted = Vec::with_capacity(k);
                    let mut d_tok = cur_tok;
                    for d_i in 0..k {
                        draft_model.embed_token_only(d_tok, &mut draft_state);
                        let next_d = draft_gpu
                            .run_forward_argmax(&draft_state.x, pos + d_i)
                            .unwrap_or_else(|| {
                                draft_gpu.run_forward(
                                    &draft_state.x,
                                    pos + d_i,
                                    &mut draft_state.xb,
                                    &mut draft_state.logits,
                                );
                                sample_argmax(&draft_state.logits)
                            });
                        drafted.push(next_d);
                        d_tok = next_d;
                    }
                    total_drafted += k;

                    // Verify `[cur_tok, drafted[0..k]]` in ONE batched Target GPU pass (20-byte readback!)
                    let bs = k + 1;
                    t_batch.clear();
                    model.embed_token_only(cur_tok, &mut state);
                    t_batch.extend_from_slice(&state.x);
                    for &dt in &drafted {
                        model.embed_token_only(dt, &mut state);
                        t_batch.extend_from_slice(&state.x);
                    }
                    g.forward_batch_argmax(&t_batch, pos, bs, &mut verify_tokens[..bs]);
                    verify_steps += 1;

                    // Exact lossless greedy verification (100% bit-exact with target model!)
                    let mut all_accepted = true;
                    let mut stop_hit = false;
                    for i in 0..k {
                        let target_tok = verify_tokens[i];
                        if target_tok == drafted[i] {
                            total_accepted += 1;
                            if tok.is_stop_token(target_tok) {
                                stop_hit = true;
                                break;
                            }
                            print!("{}", tok.decode_piece(target_tok, prev_tok));
                            let _ = io::stdout().flush();
                            prev_tok = Some(cur_tok);
                            cur_tok = target_tok;
                            pos += 1;
                            generated += 1;
                        } else {
                            // Reject remaining draft tokens (O(1) KV cache rollback!) & emit exact target token!
                            all_accepted = false;
                            if tok.is_stop_token(target_tok) {
                                stop_hit = true;
                                break;
                            }
                            print!("{}", tok.decode_piece(target_tok, prev_tok));
                            let _ = io::stdout().flush();
                            prev_tok = Some(cur_tok);
                            cur_tok = target_tok;
                            pos += 1;
                            generated += 1;
                            break;
                        }
                    }
                    if stop_hit || generated >= steps || pos >= total_steps {
                        break;
                    }
                    if all_accepted {
                        // All K drafted tokens matched -> emit FREE BONUS token from slot `k`!
                        let bonus_tok = verify_tokens[k];
                        if tok.is_stop_token(bonus_tok) {
                            break;
                        }
                        // Sync draft KV cache at `pos` (which holds `drafted[k-1]`) before next step
                        draft_model.embed_token_only(cur_tok, &mut draft_state);
                        draft_gpu.run_prefill_only(&draft_state.x, pos);
                        print!("{}", tok.decode_piece(bonus_tok, prev_tok));
                        let _ = io::stdout().flush();
                        prev_tok = Some(cur_tok);
                        cur_tok = bonus_tok;
                        pos += 1;
                        generated += 1;
                    }
                }

                let decode_secs = dec_t0.elapsed().as_secs_f64();
                println!("\n--------------------------------------------------");
                println!(
                    "Prefill:     {} tokens in {:.2} s ({:.2} tok/s)",
                    prompt_tokens.len(),
                    prefill_time,
                    prompt_tokens.len() as f64 / prefill_time.max(1e-6)
                );
                println!(
                    "Decode:      {} tokens in {:.2} s ({:.2} tok/s)",
                    generated,
                    decode_secs,
                    generated as f64 / decode_secs.max(1e-6)
                );
                println!(
                    "Speculative: drafted {} | accepted {} ({:.1}% accept!) | {:.2} tok/verify ({} target passes)",
                    total_drafted,
                    total_accepted,
                    if total_drafted > 0 { (total_accepted as f64 / total_drafted as f64) * 100.0 } else { 0.0 },
                    generated as f64 / verify_steps.max(1) as f64,
                    verify_steps
                );
                return;
            }

            // Fast Batched GPU Prefill (Dense: up to 8 tokens/weight-read; 3-Tier MoE: expert-grouped!)
            let mut start_pos = 0usize;
            let n_prefill_batchable = prompt_tokens.len().saturating_sub(1);
            if !cfg.is_moe()
                && n_prefill_batchable >= 2
                && gpu
                    .as_ref()
                    .map(|g| g.n_gpu_layers == cfg.n_layers)
                    .unwrap_or(false)
            {
                let g = gpu.as_ref().unwrap();
                let mut batch_buf = Vec::with_capacity(MAX_PREFILL_BATCH * cfg.dim);
                while start_pos < n_prefill_batchable {
                    let bs = (n_prefill_batchable - start_pos).min(MAX_PREFILL_BATCH);
                    batch_buf.clear();
                    for k in 0..bs {
                        model.embed_token_only(prompt_tokens[start_pos + k], &mut state);
                        batch_buf.extend_from_slice(&state.x);
                    }
                    g.prefill_batch(&batch_buf, start_pos, bs);
                    prev_token = Some(prompt_tokens[start_pos + bs - 1]);
                    start_pos += bs;
                }
                token = prompt_tokens[start_pos];
            } else if cfg.is_moe() && n_prefill_batchable >= 2 {
                if let Some(ref mut gm) = gpu_moe {
                    if !gm.is_static_full_vram {
                        let mut batch_buf = Vec::with_capacity(gpu_moe::MAX_MOE_PREFILL * cfg.dim);
                        while start_pos < n_prefill_batchable {
                            let bs = (n_prefill_batchable - start_pos).min(gpu_moe::MAX_MOE_PREFILL);
                            batch_buf.clear();
                            for k in 0..bs {
                                model.embed_token_only(prompt_tokens[start_pos + k], &mut state);
                                batch_buf.extend_from_slice(&state.x);
                            }
                            gm.prefill_batch_dynamic(&batch_buf, start_pos, bs, &mut prefill_moe_stats);
                            prev_token = Some(prompt_tokens[start_pos + bs - 1]);
                            start_pos += bs;
                        }
                        token = prompt_tokens[start_pos];
                    }
                }
            }

            for pos in start_pos..total_steps {
                let in_decode = pos + 1 >= prompt_tokens.len();
                let (dstats, mstats) = if in_decode {
                    (&mut decode_stats, &mut decode_moe_stats)
                } else {
                    (&mut prefill_stats, &mut prefill_moe_stats)
                };
                step_forward(token, pos, in_decode, &mut state, dstats, mstats, &mut gpu_moe);

                let next_token = if pos + 1 < prompt_tokens.len() {
                    prompt_tokens[pos + 1]
                } else {
                    if decode_start.is_none() {
                        prefill_time = prefill_t0.elapsed().as_secs_f64();
                        decode_start = Some(Instant::now());
                    }
                    generated += 1;
                    if temp <= 0.0 {
                        sample_argmax(&state.logits)
                    } else {
                        sample_top_p(&mut state.logits, temp, top_p, min_p, &mut rng_state)
                    }
                };

                if pos + 1 >= prompt_tokens.len() {
                    if tok.is_stop_token(next_token) {
                        break;
                    }
                    let piece = tok.decode_piece(next_token, prev_token);
                    print!("{}", piece);
                    let _ = io::stdout().flush();
                }

                prev_token = Some(token);
                token = next_token;
            }

            println!("\n--------------------------------------------------");
            let decode_secs = decode_start.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
            if generated > 0 && decode_secs > 0.0 {
                let tok_per_sec = generated as f64 / decode_secs;
                let gb_per_sec = (bytes_per_tok as f64 * generated as f64 / 1e9) / decode_secs;
                println!(
                    "Prefill:    {} tokens in {:.2} s ({:.2} tok/s)",
                    prompt_tokens.len(),
                    prefill_time,
                    prompt_tokens.len() as f64 / prefill_time.max(1e-6)
                );
                println!(
                    "Decode:     {} tokens in {:.2} s ({:.2} tok/s | {:.2} GB/s effective active)",
                    generated, decode_secs, tok_per_sec, gb_per_sec
                );

                if decode_moe_stats.total_expert_lookups > 0 {
                    let ms = &decode_moe_stats;
                    println!("--- MoE Hot-Expert Cache & NVMe Telemetry (Decode Phase) ---");
                    if ms.ram_cache_hits > 0 {
                        println!(
                            "3-Tier Hit: {} total | Tier1 VRAM {} ({:.1}%) | Tier2 RAM {} | Tier3 NVMe {} | Total Hit {:.1}%",
                            ms.total_expert_lookups,
                            ms.cache_hits,
                            ms.vram_hit_rate_pct(),
                            ms.ram_cache_hits,
                            ms.cache_misses,
                            ms.hit_rate_pct()
                        );
                    } else {
                        println!(
                            "Lookups:    {} total | {} HITS ({:.1}% hit rate!) | {} misses | {} evictions",
                            ms.total_expert_lookups,
                            ms.cache_hits,
                            ms.hit_rate_pct(),
                            ms.cache_misses,
                            ms.evictions
                        );
                    }
                    println!(
                        "SSD Saved:  {:.2} GB served from cache | {:.2} GB read from SSD ({:.2} GB/s)",
                        ms.bytes_saved_by_cache as f64 / 1e9,
                        ms.bytes_read_from_ssd as f64 / 1e9,
                        ms.ssd_gb_per_sec()
                    );
                    println!(
                        "Time Split: {:.2} s SSD I/O | {:.2} s CPU Wait | {:.2} s Expert Compute ({:.1}% I/O hidden!)",
                        ms.total_ssd_io_secs,
                        ms.total_cpu_wait_secs,
                        ms.total_expert_compute_secs,
                        ms.io_hidden_pct()
                    );
                } else if decode_stats.layers_streamed > 0 {
                    let n = decode_stats.layers_streamed as f64;
                    println!("--- Async NVMe Streamer Telemetry (Decode Phase) ---");
                    println!(
                        "SSD Read:   {:.2} GB total | {:.2} GB/s raw read speed ({:.2} ms/layer)",
                        decode_stats.total_bytes_read as f64 / 1e9,
                        decode_stats.ssd_gb_per_sec(),
                        (decode_stats.total_io_secs / n) * 1000.0
                    );
                    println!(
                        "Compute:    {:.2} ms/layer avg | CPU Wait/Stall: {:.2} ms/layer avg",
                        (decode_stats.total_compute_secs / n) * 1000.0,
                        (decode_stats.total_wait_secs / n) * 1000.0
                    );
                    println!(
                        "Overlap:    {:.1}% of disk I/O time hidden behind compute!",
                        decode_stats.io_hidden_pct()
                    );
                }
            }
        }
    }
    break;
    }
}
