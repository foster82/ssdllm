//! # OpenAI-Compatible Local HTTP Server (`ssdllm serve`) with SSE Streaming!
//!
//! Built purely on `std::net::TcpListener` — zero web framework crates!
//! Supports:
//! - `GET  /`                   (Built-in Pro Browser Chat UI!)
//! - `GET  /v1/models`          (Active model + discovered local `.gguf` models)
//! - `POST /v1/chat/completions`(Standard JSON, `"stream": true` SSE, & JSON mode!)
//! - `POST /v1/completions`     (Standard JSON & `"stream": true` SSE)
//! - `POST /v1/embeddings`      (OpenAI-compatible L2-normalized embeddings!)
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

/// Backend interface implemented by `ssdllm serve` for generation & embeddings.
pub trait ServeBackend {
    fn generate(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        temp: f32,
        json_mode: bool,
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> ServeResult;
    fn embed(&mut self, text: &str) -> (Vec<f32>, usize);
}

/// Serves HTTP/1.1 requests on an already-bound `TcpListener` until a
/// `POST /v1/models/switch` request arrives (returning `Ok(Some(new_model_name))`).
pub fn run_http_server<B: ServeBackend>(
    listener: &TcpListener,
    model_name: &str,
    available_models: &[String],
    chat_template: ChatTemplate,
    no_think: bool,
    backend: &mut B,
) -> Result<Option<String>, String> {
    let addr = listener
        .local_addr()
        .map(|a| a.to_string())
        .unwrap_or_else(|_| "127.0.0.1".to_string());
    println!("=== ssdllm Web UI + OpenAI API Server (Model: {model_name} | Template: {chat_template:?} | Prefix KV Cache!) ===");
    println!("Web Chat UI: http://{addr}");
    println!("Endpoints:");
    println!("  GET  http://{addr}/                     (Built-in Pro Browser Chat UI!)");
    println!("  GET  http://{addr}/v1/models");
    println!("  POST http://{addr}/v1/models/switch     (Live hot-swap to another local .gguf!)");
    println!("  POST http://{addr}/v1/chat/completions  (SSE + JSON mode + Tool Calling!)");
    println!("  POST http://{addr}/v1/completions");
    println!("  POST http://{addr}/v1/embeddings        (L2-normalized hidden-state embeddings!)");
    println!("Press Ctrl+C to stop.");

    for stream in listener.incoming() {
        match stream {
            Ok(s) => {
                if let Some(next_model) = handle_connection(
                    s,
                    model_name,
                    available_models,
                    chat_template,
                    no_think,
                    backend,
                ) {
                    return Ok(Some(next_model));
                }
            }
            Err(e) => eprintln!("Connection error: {e}"),
        }
    }
    Ok(None)
}

fn handle_connection<B: ServeBackend>(
    mut stream: TcpStream,
    model_name: &str,
    available_models: &[String],
    chat_template: ChatTemplate,
    no_think: bool,
    backend: &mut B,
) -> Option<String> {
    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(c) => c,
        Err(_) => return None,
    });

    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
        return None;
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return None;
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
        return None;
    }
    let body = String::from_utf8_lossy(&body_bytes);

    if method == "OPTIONS" {
        send_response(&mut stream, "204 No Content", "");
        return None;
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
            let mut items = vec![format!(
                r#"{{"id":"{}","object":"model","created":{},"owned_by":"ssdllm","active":true}}"#,
                json_escape(model_name),
                now
            )];
            for m in available_models {
                if m != model_name {
                    items.push(format!(
                        r#"{{"id":"{}","object":"model","created":{},"owned_by":"ssdllm","active":false}}"#,
                        json_escape(m),
                        now
                    ));
                }
            }
            let resp = format!(r#"{{"object":"list","data":[{}]}}"#, items.join(","));
            send_response(&mut stream, "200 OK", &resp);
        }
        ("POST", "/v1/models/switch") => {
            let requested = extract_json_string(&body, "model").unwrap_or_default();
            if requested.is_empty()
                || requested.contains('/')
                || requested.contains('\\')
                || requested.contains("..")
                || !available_models.iter().any(|m| m == &requested)
            {
                send_response(
                    &mut stream,
                    "400 Bad Request",
                    r#"{"error":{"message":"Requested model not found in local models directory."}}"#,
                );
                return None;
            }
            let resp = format!(
                r#"{{"status":"switching","model":"{}"}}"#,
                json_escape(&requested)
            );
            send_response(&mut stream, "200 OK", &resp);
            println!("[POST /v1/models/switch] Hot-swapping model -> {requested}");
            return Some(requested);
        }
        ("POST", "/v1/embeddings") => {
            let inputs = extract_embedding_inputs(&body);
            if inputs.is_empty() {
                send_response(
                    &mut stream,
                    "400 Bad Request",
                    r#"{"error":{"message":"Missing 'input' string or array in /v1/embeddings request."}}"#,
                );
                return None;
            }
            let t0 = std::time::Instant::now();
            let mut data_items = Vec::with_capacity(inputs.len());
            let mut total_toks = 0usize;
            for (idx, text) in inputs.iter().enumerate() {
                let (vec, ntoks) = backend.embed(text);
                total_toks += ntoks;
                let mut vec_str = String::with_capacity(vec.len() * 10);
                for (i, &v) in vec.iter().enumerate() {
                    if i > 0 {
                        vec_str.push(',');
                    }
                    use std::fmt::Write as _;
                    let _ = write!(vec_str, "{v:.6}");
                }
                data_items.push(format!(
                    r#"{{"object":"embedding","index":{idx},"embedding":[{vec_str}]}}"#
                ));
            }
            println!(
                "[POST /v1/embeddings] {} input(s), {} toks in {:.1} ms",
                inputs.len(),
                total_toks,
                t0.elapsed().as_secs_f64() * 1000.0
            );
            let resp = format!(
                r#"{{"object":"list","data":[{}],"model":"{}","usage":{{"prompt_tokens":{total_toks},"total_tokens":{total_toks}}}}}"#,
                data_items.join(","),
                json_escape(model_name)
            );
            send_response(&mut stream, "200 OK", &resp);
        }
        ("POST", "/v1/chat/completions") => {
            let req_no_think = extract_json_bool(&body, "no_think").unwrap_or(no_think);
            let json_mode = extract_json_bool(&body, "json_mode").unwrap_or(false)
                || body.contains("\"json_object\"");
            let tools_json = extract_json_array_raw(&body, "tools");
            let has_tools = tools_json.is_some();
            let prompt = extract_chat_prompt(
                &body,
                chat_template,
                req_no_think,
                json_mode,
                tools_json.as_deref(),
            );
            let max_tokens = extract_json_usize(&body, "max_tokens").unwrap_or(256);
            let temp = extract_json_f32(&body, "temperature").unwrap_or(0.7);
            let is_stream = extract_json_bool(&body, "stream").unwrap_or(false);

            if is_stream {
                send_sse_headers(&mut stream);
                let esc_model = json_escape(model_name);
                let mut cb = |piece: &str| -> bool {
                    let chunk = format!(
                        "data: {{\"id\":\"chatcmpl-{now}\",\"object\":\"chat.completion.chunk\",\"created\":{now},\"model\":\"{esc_model}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                        json_escape(piece)
                    );
                    if stream.write_all(chunk.as_bytes()).is_err() {
                        return false;
                    }
                    stream.flush().is_ok()
                };
                let res = backend.generate(&prompt, max_tokens, temp, json_mode, &mut cb);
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
                    "[POST /v1/chat/completions SSE{}] {} prompt ({} cached!) + {} gen toks in {:.2}s ({:.1} tok/s)",
                    if json_mode { " JSON" } else { "" },
                    res.prompt_tokens,
                    res.prefix_cached,
                    res.gen_tokens,
                    res.secs,
                    tps
                );
            } else {
                let mut noop = |_: &str| true;
                let res = backend.generate(&prompt, max_tokens, temp, json_mode, &mut noop);
                println!(
                    "[POST /v1/chat/completions{}{}] {} prompt ({} cached!) + {} gen toks in {:.2}s ({:.1} tok/s)",
                    if json_mode { " JSON" } else { "" },
                    if has_tools { " TOOLS" } else { "" },
                    res.prompt_tokens,
                    res.prefix_cached,
                    res.gen_tokens,
                    res.secs,
                    res.gen_tokens as f64 / res.secs.max(1e-6)
                );

                let resp = if has_tools {
                    if let Some((fn_name, fn_args)) = parse_tool_call(&res.reply) {
                        format!(
                            r#"{{"id":"chatcmpl-{now}","object":"chat.completion","created":{now},"model":"{}","choices":[{{"index":0,"message":{{"role":"assistant","content":null,"tool_calls":[{{"id":"call_{now}","type":"function","function":{{"name":"{}","arguments":"{}"}}}}]}},"finish_reason":"tool_calls"}}],"usage":{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{}}}}}"#,
                            json_escape(model_name),
                            json_escape(&fn_name),
                            json_escape(&fn_args),
                            res.prompt_tokens,
                            res.gen_tokens,
                            res.prompt_tokens + res.gen_tokens
                        )
                    } else {
                        format!(
                            r#"{{"id":"chatcmpl-{now}","object":"chat.completion","created":{now},"model":"{}","choices":[{{"index":0,"message":{{"role":"assistant","content":"{}"}},"finish_reason":"stop"}}],"usage":{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{}}}}}"#,
                            json_escape(model_name),
                            json_escape(res.reply.trim()),
                            res.prompt_tokens,
                            res.gen_tokens,
                            res.prompt_tokens + res.gen_tokens
                        )
                    }
                } else {
                    format!(
                        r#"{{"id":"chatcmpl-{now}","object":"chat.completion","created":{now},"model":"{}","choices":[{{"index":0,"message":{{"role":"assistant","content":"{}"}},"finish_reason":"stop"}}],"usage":{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{}}}}}"#,
                        json_escape(model_name),
                        json_escape(res.reply.trim()),
                        res.prompt_tokens,
                        res.gen_tokens,
                        res.prompt_tokens + res.gen_tokens
                    )
                };
                send_response(&mut stream, "200 OK", &resp);
            }
        }
        ("POST", "/v1/completions") => {
            let prompt = extract_json_string(&body, "prompt").unwrap_or_default();
            let max_tokens = extract_json_usize(&body, "max_tokens").unwrap_or(128);
            let temp = extract_json_f32(&body, "temperature").unwrap_or(0.7);
            let json_mode = extract_json_bool(&body, "json_mode").unwrap_or(false)
                || body.contains("\"json_object\"");

            let mut noop = |_: &str| true;
            let res = backend.generate(&prompt, max_tokens, temp, json_mode, &mut noop);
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
                r#"{"error":{"message":"Unknown endpoint. Use /, /v1/models, /v1/models/switch, /v1/chat/completions, /v1/completions, or /v1/embeddings."}}"#,
            );
        }
    }
    None
}

fn extract_embedding_inputs(json: &str) -> Vec<String> {
    if let Some(s) = extract_json_string(json, "input") {
        return vec![s];
    }
    let Some(pos) = json.find("\"input\"") else {
        return Vec::new();
    };
    let rest = &json[pos + 7..];
    let Some(colon) = rest.find(':') else {
        return Vec::new();
    };
    let after = rest[colon + 1..].trim_start();
    if !after.starts_with('[') {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut chars = after[1..].chars();
    while let Some(c) = chars.next() {
        if c == ']' {
            break;
        }
        if c == '"' {
            let mut s = String::new();
            while let Some(sc) = chars.next() {
                if sc == '\\' {
                    match chars.next() {
                        Some('n') => s.push('\n'),
                        Some('r') => s.push('\r'),
                        Some('t') => s.push('\t'),
                        Some('"') => s.push('"'),
                        Some('\\') => s.push('\\'),
                        Some(other) => s.push(other),
                        None => break,
                    }
                } else if sc == '"' {
                    out.push(s);
                    break;
                } else {
                    s.push(sc);
                }
            }
        }
    }
    out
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

fn extract_chat_prompt(
    json: &str,
    template: ChatTemplate,
    no_think: bool,
    json_mode: bool,
    tools_json: Option<&str>,
) -> String {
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
    if let Some(tools) = tools_json {
        let tool_instr = format!(
            "You have access to the following tools:\n{tools}\n\nTo call a tool, respond ONLY with:\n<tool_call>{{\"name\": \"<tool_name>\", \"arguments\": {{<args>}}}}</tool_call>\nIf no tool is needed, reply normally."
        );
        if messages.first().map(|(r, _)| r == "system").unwrap_or(false) {
            messages[0].1.push_str("\n\n");
            messages[0].1.push_str(&tool_instr);
        } else {
            messages.insert(0, ("system".to_string(), tool_instr));
        }
    }
    if json_mode {
        let json_instr = "Respond ONLY with a valid JSON object. Do not include markdown fences or any text outside the JSON object.";
        if messages.first().map(|(r, _)| r == "system").unwrap_or(false) {
            if !messages[0].1.to_lowercase().contains("json") {
                messages[0].1.push_str("\n");
                messages[0].1.push_str(json_instr);
            }
        } else {
            messages.insert(0, ("system".to_string(), json_instr.to_string()));
        }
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


/// Extracts a raw balanced JSON array `[...]` for `"key": [...]` (used for `"tools"`).
fn extract_json_array_raw(json: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let pos = json.find(&pat)?;
    let rest = &json[pos + pat.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    if !after.starts_with('[') {
        return None;
    }
    extract_balanced(after, '[', ']')
}

/// Extracts a balanced `{...}` or `[...]` slice respecting JSON string escapes.
fn extract_balanced(s: &str, open: char, close: char) -> Option<String> {
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    let mut start = None;
    for (idx, ch) in s.char_indices() {
        if esc {
            esc = false;
            continue;
        }
        if in_str {
            if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        if ch == '"' {
            in_str = true;
        } else if ch == open {
            if start.is_none() {
                start = Some(idx);
            }
            depth += 1;
        } else if ch == close {
            depth -= 1;
            if depth == 0 {
                if let Some(st) = start {
                    return Some(s[st..idx + ch.len_utf8()].to_string());
                }
            }
        }
    }
    None
}

/// Parses `<tool_call>{"name": "...", "arguments": {...}}</tool_call>` (or bare JSON tool call).
fn parse_tool_call(reply: &str) -> Option<(String, String)> {
    let body = if let Some(s) = reply.find("<tool_call>") {
        let rest = &reply[s + 11..];
        rest.find("</tool_call>").map(|e| &rest[..e]).unwrap_or(rest)
    } else {
        reply
    };
    let obj = extract_balanced(body, '{', '}')?;
    let name = extract_json_string(&obj, "name")?;
    let args = if let Some(pos) = obj.find("\"arguments\"") {
        let rest = &obj[pos + 11..];
        let colon = rest.find(':')?;
        let after = rest[colon + 1..].trim_start();
        if after.starts_with('{') {
            extract_balanced(after, '{', '}').unwrap_or_else(|| "{}".to_string())
        } else if let Some(s) = extract_json_string(&obj[pos..], "arguments") {
            s
        } else {
            "{}".to_string()
        }
    } else {
        "{}".to_string()
    };
    Some((name, args))
}
