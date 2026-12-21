//! # OpenAI-Compatible Local HTTP Server (`ssdllm serve`) with SSE Streaming!
//!
//! Built purely on `std::net::TcpListener` — zero web framework crates!
//! Supports:
//! - `GET  /v1/models`
//! - `POST /v1/chat/completions` (both standard JSON AND `"stream": true` SSE!)
//! - `POST /v1/completions` (both standard JSON AND `"stream": true` SSE!)
//!
//! Compatible with `curl`, Open WebUI, Continue, Cursor, and OpenAI Python/JS SDKs.

use crate::tokenizer::ChatTemplate;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{SystemTime, UNIX_EPOCH};

const WEBUI_HTML: &str = include_str!("webui.html");

/// Telemetry returned by the inference callback for the Web UI & server logs.
pub struct ServeResult {
    pub reply: String,
    pub prompt_tokens: usize,
    pub prefix_cached: usize,
    pub gen_tokens: usize,
    pub secs: f64,
    pub cache_summary: String,
}

/// Starts a blocking HTTP/1.1 server on `127.0.0.1:<port>`.
///
/// Serves both the built-in Browser Chat UI (`GET /`) and OpenAI-compatible APIs!
pub fn run_http_server<F>(
    port: u16,
    model_name: &str,
    chat_template: ChatTemplate,
    no_think: bool,
    mut generate: F,
) -> Result<(), String>
where
    F: FnMut(&str, usize, f32, &mut dyn FnMut(&str)) -> ServeResult,
{
    let addr = format!("127.0.0.1:{port}");
    let listener =
        TcpListener::bind(&addr).map_err(|e| format!("Failed to bind {addr}: {e}"))?;
    println!("=== ssdllm Web UI + OpenAI API Server (Template: {chat_template:?} | Prefix KV Cache!) ===");
    println!("Web Chat UI: http://{addr}");
    println!("Endpoints:");
    println!("  GET  http://{addr}/                     (Built-in Browser Chat UI!)");
    println!("  GET  http://{addr}/v1/models");
    println!("  POST http://{addr}/v1/chat/completions  (supports \"stream\": true SSE!)");
    println!("  POST http://{addr}/v1/completions");
    println!("Press Ctrl+C to stop.");

    for stream in listener.incoming() {
        match stream {
            Ok(s) => handle_connection(s, model_name, chat_template, no_think, &mut generate),
            Err(e) => eprintln!("Connection error: {e}"),
        }
    }
    Ok(())
}

fn handle_connection<F>(
    mut stream: TcpStream,
    model_name: &str,
    chat_template: ChatTemplate,
    no_think: bool,
    generate: &mut F,
) where
    F: FnMut(&str, usize, f32, &mut dyn FnMut(&str)) -> ServeResult,
{
    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(c) => c,
        Err(_) => return,
    });

    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
        return;
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return;
    }
    let method = parts[0];
    let path = parts[1];

    let mut content_len = 0usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }

    let mut body_bytes = vec![0u8; content_len];
    if content_len > 0 && reader.read_exact(&mut body_bytes).is_err() {
        return;
    }
    let body = String::from_utf8_lossy(&body_bytes);

    if method == "OPTIONS" {
        send_response(&mut stream, "204 No Content", "");
        return;
    }

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    match (method, path) {
        ("GET", "/") | ("GET", "/index.html") => {
            let header = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                WEBUI_HTML.len()
            );
            let _ = stream.write_all(header.as_bytes());
            let _ = stream.write_all(WEBUI_HTML.as_bytes());
            let _ = stream.flush();
        }
        ("GET", "/v1/models") | ("GET", "/models") => {
            let resp = format!(
                r#"{{"object":"list","data":[{{"id":"{}","object":"model","created":{},"owned_by":"ssdllm"}}]}}"#,
                json_escape(model_name),
                now
            );
            send_response(&mut stream, "200 OK", &resp);
        }
        ("POST", "/v1/chat/completions") => {
            let req_no_think = extract_json_bool(&body, "no_think").unwrap_or(no_think);
            let prompt = extract_chat_prompt(&body, chat_template, req_no_think);
            let max_tokens = extract_json_usize(&body, "max_tokens").unwrap_or(256);
            let temp = extract_json_f32(&body, "temperature").unwrap_or(0.7);
            let is_stream = extract_json_bool(&body, "stream").unwrap_or(false);

            if is_stream {
                send_sse_headers(&mut stream);
                let esc_model = json_escape(model_name);
                let mut cb = |piece: &str| {
                    let chunk = format!(
                        "data: {{\"id\":\"chatcmpl-{now}\",\"object\":\"chat.completion.chunk\",\"created\":{now},\"model\":\"{esc_model}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                        json_escape(piece)
                    );
                    let _ = stream.write_all(chunk.as_bytes());
                    let _ = stream.flush();
                };
                let res = generate(&prompt, max_tokens, temp, &mut cb);
                let tps = res.gen_tokens as f64 / res.secs.max(1e-6);

                let final_chunk = format!(
                    "data: {{\"id\":\"chatcmpl-{now}\",\"object\":\"chat.completion.chunk\",\"created\":{now},\"model\":\"{esc_model}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}],\"ssdllm_stats\":{{\"tok_per_sec\":{tps:.2},\"prompt_tokens\":{},\"prefix_cached\":{},\"cache_summary\":\"{}\"}}}}\n\ndata: [DONE]\n\n",
                    res.prompt_tokens,
                    res.prefix_cached,
                    json_escape(&res.cache_summary)
                );
                let _ = stream.write_all(final_chunk.as_bytes());
                let _ = stream.flush();

                println!(
                    "[POST /v1/chat/completions SSE] {} prompt ({} cached!) + {} gen toks in {:.2}s ({:.1} tok/s)",
                    res.prompt_tokens, res.prefix_cached, res.gen_tokens, res.secs, tps
                );
            } else {
                let mut noop = |_: &str| {};
                let res = generate(&prompt, max_tokens, temp, &mut noop);
                println!(
                    "[POST /v1/chat/completions] {} prompt ({} cached!) + {} gen toks in {:.2}s ({:.1} tok/s)",
                    res.prompt_tokens,
                    res.prefix_cached,
                    res.gen_tokens,
                    res.secs,
                    res.gen_tokens as f64 / res.secs.max(1e-6)
                );

                let resp = format!(
                    r#"{{"id":"chatcmpl-{}","object":"chat.completion","created":{},"model":"{}","choices":[{{"index":0,"message":{{"role":"assistant","content":"{}"}},"finish_reason":"stop"}}],"usage":{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{}}}}}"#,
                    now,
                    now,
                    json_escape(model_name),
                    json_escape(res.reply.trim()),
                    res.prompt_tokens,
                    res.gen_tokens,
                    res.prompt_tokens + res.gen_tokens
                );
                send_response(&mut stream, "200 OK", &resp);
            }
        }
        ("POST", "/v1/completions") => {
            let prompt = extract_json_string(&body, "prompt").unwrap_or_default();
            let max_tokens = extract_json_usize(&body, "max_tokens").unwrap_or(128);
            let temp = extract_json_f32(&body, "temperature").unwrap_or(0.7);

            let mut noop = |_: &str| {};
            let res = generate(&prompt, max_tokens, temp, &mut noop);
            println!(
                "[POST /v1/completions] {} prompt ({} cached!) + {} gen toks in {:.2}s ({:.1} tok/s)",
                res.prompt_tokens,
                res.prefix_cached,
                res.gen_tokens,
                res.secs,
                res.gen_tokens as f64 / res.secs.max(1e-6)
            );

            let resp = format!(
                r#"{{"id":"cmpl-{}","object":"text_completion","created":{},"model":"{}","choices":[{{"text":"{}","index":0,"finish_reason":"stop"}}],"usage":{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{}}}}}"#,
                now,
                now,
                json_escape(model_name),
                json_escape(&res.reply),
                res.prompt_tokens,
                res.gen_tokens,
                res.prompt_tokens + res.gen_tokens
            );
            send_response(&mut stream, "200 OK", &resp);
        }
        _ => {
            send_response(
                &mut stream,
                "404 Not Found",
                r#"{"error":{"message":"Unknown endpoint. Use /v1/models, /v1/chat/completions, or /v1/completions."}}"#,
            );
        }
    }
}

fn send_sse_headers(stream: &mut TcpStream) {
    let header = "HTTP/1.1 200 OK\r\n\
         Content-Type: text/event-stream\r\n\
         Cache-Control: no-cache\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Connection: close\r\n\r\n";
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.flush();
}

fn send_response(stream: &mut TcpStream, status: &str, body: &str) {
    let header = format!(
        "HTTP/1.1 {status}\r\n\
         Content-Type: application/json\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body.as_bytes());
    let _ = stream.flush();
}

fn extract_json_string(json: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let pos = json.find(&pat)?;
    let rest = &json[pos + pat.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    if !after.starts_with('"') {
        return None;
    }
    let mut out = String::new();
    let mut chars = after[1..].chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some(other) => out.push(other),
                None => break,
            }
        } else if c == '"' {
            return Some(out);
        } else {
            out.push(c);
        }
    }
    None
}

fn extract_json_bool(json: &str, key: &str) -> Option<bool> {
    let pat = format!("\"{key}\"");
    let pos = json.find(&pat)?;
    let rest = &json[pos + pat.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    if after.starts_with("true") {
        Some(true)
    } else if after.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

fn extract_chat_prompt(json: &str, template: ChatTemplate, no_think: bool) -> String {
    let mut messages: Vec<(String, String)> = Vec::new();
    let mut slice = json;
    while let Some(c_idx) = slice.find("\"content\"") {
        let lookback_start = c_idx.saturating_sub(80);
        let role = extract_json_string(&slice[lookback_start..c_idx], "role")
            .unwrap_or_else(|| "user".to_string());
        if let Some(content) = extract_json_string(&slice[c_idx..], "content") {
            messages.push((role, content));
        }
        slice = &slice[c_idx + 9..];
    }
    if messages.is_empty() {
        messages.push(("user".to_string(), "Hello!".to_string()));
    }

    let mut prompt = String::new();
    match template {
        ChatTemplate::ChatMl => {
            for (role, content) in &messages {
                prompt.push_str(&format!("<|im_start|>{role}\n{content}<|im_end|>\n"));
            }
            prompt.push_str("<|im_start|>assistant\n");
            if no_think {
                prompt.push_str("<think>\n\n</think>\n\n");
            }
        }
        ChatTemplate::Llama3 => {
            for (role, content) in &messages {
                prompt.push_str(&format!(
                    "<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>"
                ));
            }
            prompt.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
        }
        ChatTemplate::Gemma => {
            for (role, content) in &messages {
                let tag = if role == "assistant" { "model" } else { "user" };
                prompt.push_str(&format!("<start_of_turn>{tag}\n{content}<end_of_turn>\n"));
            }
            prompt.push_str("<start_of_turn>model\n");
        }
        ChatTemplate::Phi3 => {
            for (role, content) in &messages {
                let tag = match role.as_str() {
                    "system" => "<|system|>",
                    "assistant" => "<|assistant|>",
                    _ => "<|user|>",
                };
                prompt.push_str(&format!("{tag}\n{content}<|end|>\n"));
            }
            prompt.push_str("<|assistant|>\n");
        }
        ChatTemplate::Olmoe => {
            for (role, content) in &messages {
                let tag = if role == "assistant" { "<|assistant|>" } else { "<|user|>" };
                prompt.push_str(&format!("{tag}\n{content}\n"));
            }
            prompt.push_str("<|assistant|>\n");
        }
        ChatTemplate::Mistral => {
            for (role, content) in &messages {
                if role == "assistant" {
                    prompt.push_str(&format!("{content} "));
                } else {
                    prompt.push_str(&format!("[INST] {content} [/INST]"));
                }
            }
        }
        ChatTemplate::Generic => {
            for (role, content) in &messages {
                let label = if role == "assistant" { "Assistant" } else { "User" };
                prompt.push_str(&format!("{label}: {content}\n"));
            }
            prompt.push_str("Assistant:");
        }
    }
    prompt
}

fn extract_json_usize(json: &str, key: &str) -> Option<usize> {
    let pat = format!("\"{key}\"");
    let pos = json.find(&pat)?;
    let rest = &json[pos + pat.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let end = after
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(after.len());
    after[..end].parse().ok()
}

fn extract_json_f32(json: &str, key: &str) -> Option<f32> {
    let pat = format!("\"{key}\"");
    let pos = json.find(&pat)?;
    let rest = &json[pos + pat.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let end = after
        .find(|c: char| !c.is_ascii_digit() && c != '.' && c != '-')
        .unwrap_or(after.len());
    after[..end].parse().ok()
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {}
            c => out.push(c),
        }
    }
    out
}
