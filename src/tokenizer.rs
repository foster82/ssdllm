//! # Dual Tokenizer (SentencePiece BPE + GPT-2 Byte-Level BPE)
//!
//! Automatically detects the model's tokenizer type from `tokenizer.ggml.model`:
//! - `"llama"` (TinyLlama, Llama 1/2, Mistral): SentencePiece BPE with `▁` spaces
//!   and merge scores.
//! - `"gpt2"` (OLMoE, Llama 3, Qwen 2/3, DeepSeek): Byte-level BPE with `Ġ`
//!   spaces and explicit ranked merge pairs (`tokenizer.ggml.merges`).

use crate::gguf::GgufFile;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerKind {
    SentencePiece,
    Gpt2Bpe,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatTemplate {
    ChatMl,  // Qwen2 / Qwen3 (<|im_start|>user ... <|im_end|>)
    Llama3,  // Llama 3 / 3.1 / 3.2 (<|start_header_id|>user<|end_header_id|>)
    Gemma,   // Gemma / Gemma 2 (<start_of_turn>user ... <end_of_turn>)
    Phi3,    // Phi-3 / Phi-4 (<|user|> ... <|end|><|assistant|>)
    Olmoe,   // OLMoE / Tulu (<|user|> ... <|assistant|>)
    Mistral, // Mistral ([INST] ... [/INST])
    Generic, // Fallback (User: ... Assistant:)
}

pub struct Tokenizer {
    pub kind: TokenizerKind,
    pub chat_template: ChatTemplate,
    pub stop_token_ids: Vec<u32>,
    pub vocab: Vec<String>,
    pub scores: Vec<f32>,
    pub token_to_id: HashMap<String, u32>,
    pub merge_ranks: HashMap<(String, String), usize>,
    pub bos_id: u32,
    pub eos_id: u32,
    pub add_bos_default: bool,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
}

impl Tokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let model_type = gguf.get_str("tokenizer.ggml.model").unwrap_or("llama");
        let kind = if model_type == "gpt2" {
            TokenizerKind::Gpt2Bpe
        } else {
            TokenizerKind::SentencePiece
        };

        let tokens_arr = gguf
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .ok_or("Missing tokenizer.ggml.tokens")?;

        let mut vocab = Vec::with_capacity(tokens_arr.len());
        let mut token_to_id = HashMap::with_capacity(tokens_arr.len());
        for (i, val) in tokens_arr.iter().enumerate() {
            let s = val
                .as_str()
                .ok_or("Non-string entry in tokenizer.ggml.tokens")?
                .to_string();
            token_to_id.insert(s.clone(), i as u32);
            vocab.push(s);
        }

        let scores: Vec<f32> = match gguf
            .metadata
            .get("tokenizer.ggml.scores")
            .and_then(|v| v.as_array())
        {
            Some(arr) => arr.iter().map(|v| v.as_f32().unwrap_or(0.0)).collect(),
            None => vec![0.0; vocab.len()],
        };

        let mut merge_ranks = HashMap::new();
        if let Some(merges_arr) = gguf
            .metadata
            .get("tokenizer.ggml.merges")
            .and_then(|v| v.as_array())
        {
            merge_ranks.reserve(merges_arr.len());
            for (rank, val) in merges_arr.iter().enumerate() {
                if let Some(s) = val.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        merge_ranks.insert((a.to_string(), b.to_string()), rank);
                    }
                }
            }
        }

        let bos_id = gguf.get_u32("tokenizer.ggml.bos_token_id").unwrap_or(1);
        let eos_id = gguf.get_u32("tokenizer.ggml.eos_token_id").unwrap_or(2);
        let add_bos_default = match gguf.metadata.get("tokenizer.ggml.add_bos_token") {
            Some(crate::gguf::MetadataValue::Bool(b)) => *b,
            Some(v) => v.as_u32().map(|x| x != 0).unwrap_or(kind == TokenizerKind::SentencePiece),
            None => kind == TokenizerKind::SentencePiece,
        };

        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();

        // Auto-detect native chat template & stop tokens from the model's vocabulary.
        let mut stop_token_ids = vec![eos_id];
        let chat_template = if token_to_id.contains_key("<|start_header_id|>")
            && token_to_id.contains_key("<|eot_id|>")
        {
            if let Some(&id) = token_to_id.get("<|eot_id|>") {
                if !stop_token_ids.contains(&id) {
                    stop_token_ids.push(id);
                }
            }
            ChatTemplate::Llama3
        } else if token_to_id.contains_key("<|im_start|>")
            && token_to_id.contains_key("<|im_end|>")
        {
            if let Some(&id) = token_to_id.get("<|im_end|>") {
                if !stop_token_ids.contains(&id) {
                    stop_token_ids.push(id);
                }
            }
            ChatTemplate::ChatMl
        } else if token_to_id.contains_key("<start_of_turn>")
            && token_to_id.contains_key("<end_of_turn>")
        {
            if let Some(&id) = token_to_id.get("<end_of_turn>") {
                if !stop_token_ids.contains(&id) {
                    stop_token_ids.push(id);
                }
            }
            ChatTemplate::Gemma
        } else if token_to_id.contains_key("<|user|>")
            && token_to_id.contains_key("<|end|>")
            && token_to_id.contains_key("<|assistant|>")
        {
            for tok_name in ["<|end|>", "<|endoftext|>"] {
                if let Some(&id) = token_to_id.get(tok_name) {
                    if !stop_token_ids.contains(&id) {
                        stop_token_ids.push(id);
                    }
                }
            }
            ChatTemplate::Phi3
        } else if token_to_id.contains_key("<|user|>")
            && token_to_id.contains_key("<|assistant|>")
        {
            for tok_name in ["<|endoftext|>", "<|user|>"] {
                if let Some(&id) = token_to_id.get(tok_name) {
                    if !stop_token_ids.contains(&id) {
                        stop_token_ids.push(id);
                    }
                }
            }
            ChatTemplate::Olmoe
        } else if token_to_id.contains_key("[INST]") && token_to_id.contains_key("[/INST]") {
            ChatTemplate::Mistral
        } else {
            ChatTemplate::Generic
        };

        Ok(Self {
            kind,
            chat_template,
            stop_token_ids,
            vocab,
            scores,
            token_to_id,
            merge_ranks,
            bos_id,
            eos_id,
            add_bos_default,
            byte_to_char,
            char_to_byte,
        })
    }

    pub fn is_stop_token(&self, id: u32) -> bool {
        self.stop_token_ids.contains(&id)
    }

    /// Formats a user turn using the model's native chat template (with optional system prompt on turn 0).
    pub fn format_chat_turn(
        &self,
        user_msg: &str,
        is_first_turn: bool,
        no_think: bool,
        system_prompt: Option<&str>,
    ) -> String {
        let sys = if is_first_turn { system_prompt } else { None };
        match self.chat_template {
            ChatTemplate::ChatMl => {
                let prefix = if is_first_turn {
                    sys.map(|s| format!("<|im_start|>system\n{s}<|im_end|>\n")).unwrap_or_default()
                } else {
                    "<|im_end|>\n".to_string()
                };
                let think_suffix = if no_think { "<think>\n\n</think>\n\n" } else { "" };
                format!(
                    "{prefix}<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n{think_suffix}"
                )
            }
            ChatTemplate::Llama3 => {
                let prefix = if is_first_turn {
                    sys.map(|s| format!("<|start_header_id|>system<|end_header_id|>\n\n{s}<|eot_id|>")).unwrap_or_default()
                } else {
                    "<|eot_id|>".to_string()
                };
                format!(
                    "{prefix}<|start_header_id|>user<|end_header_id|>\n\n{user_msg}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
                )
            }
            ChatTemplate::Gemma => {
                let prefix = if is_first_turn { "" } else { "<end_of_turn>\n" };
                let body = match sys {
                    Some(s) => format!("{s}\n\n{user_msg}"),
                    None => user_msg.to_string(),
                };
                format!("{prefix}<start_of_turn>user\n{body}<end_of_turn>\n<start_of_turn>model\n")
            }
            ChatTemplate::Phi3 => {
                let prefix = if is_first_turn {
                    sys.map(|s| format!("<|system|>\n{s}<|end|>\n")).unwrap_or_default()
                } else {
                    "<|end|>\n".to_string()
                };
                format!("{prefix}<|user|>\n{user_msg}<|end|>\n<|assistant|>\n")
            }
            ChatTemplate::Olmoe => {
                let prefix = if is_first_turn {
                    sys.map(|s| format!("{s}\n\n")).unwrap_or_default()
                } else {
                    "\n".to_string()
                };
                format!("{prefix}<|user|>\n{user_msg}\n<|assistant|>\n")
            }
            ChatTemplate::Mistral => {
                let body = match sys {
                    Some(s) => format!("{s}\n\n{user_msg}"),
                    None => user_msg.to_string(),
                };
                format!("[INST] {body} [/INST]")
            }
            ChatTemplate::Generic => {
                let prefix = if is_first_turn {
                    sys.map(|s| format!("System: {s}\n")).unwrap_or_default()
                } else {
                    "\n".to_string()
                };
                format!("{prefix}User: {user_msg}\nAssistant:")
            }
        }
    }

    /// Encodes text while recognizing special control tokens (e.g. `<|im_start|>`,
    /// `<|user|>`, `[INST]`) as single atomic token IDs!
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        const SPECIALS: &[&str] = &[
            "<|begin_of_text|>",
            "<|start_header_id|>",
            "<|end_header_id|>",
            "<|eot_id|>",
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            "<|user|>",
            "<|assistant|>",
            "<|system|>",
            "<|end|>",
            "<|endoftext|>",
            "<start_of_turn>",
            "<end_of_turn>",
            "[INST]",
            "[/INST]",
        ];

        let mut tokens = Vec::new();
        if add_bos {
            tokens.push(self.bos_id);
        }
        let mut rest = text;
        while !rest.is_empty() {
            // Find the earliest occurring special token that exists in this vocab
            let mut next_special: Option<(usize, &str, u32)> = None;
            for &sp in SPECIALS {
                if let Some(&id) = self.token_to_id.get(sp) {
                    if let Some(pos) = rest.find(sp) {
                        if next_special.map(|(p, _, _)| pos < p).unwrap_or(true) {
                            next_special = Some((pos, sp, id));
                        }
                    }
                }
            }
            if let Some((pos, sp, id)) = next_special {
                if pos > 0 {
                    tokens.extend(self.encode_plain(&rest[..pos]));
                }
                tokens.push(id);
                rest = &rest[pos + sp.len()..];
            } else {
                tokens.extend(self.encode_plain(rest));
                break;
            }
        }
        tokens
    }

    fn encode_plain(&self, text: &str) -> Vec<u32> {
        match self.kind {
            TokenizerKind::SentencePiece => self.encode_spm(text, false),
            TokenizerKind::Gpt2Bpe => self.encode_gpt2(text, false),
        }
    }

    fn encode_spm(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut tokens: Vec<u32> = Vec::new();
        if add_bos {
            tokens.push(self.bos_id);
        }
        if text.is_empty() {
            return tokens;
        }

        let normalized = format!("\u{2581}{}", text.replace(' ', "\u{2581}"));
        let mut work: Vec<u32> = Vec::with_capacity(normalized.len());
        let mut ch_buf = [0u8; 4];
        for ch in normalized.chars() {
            let s = ch.encode_utf8(&mut ch_buf);
            if let Some(&id) = self.token_to_id.get(s) {
                work.push(id);
            } else {
                for &b in s.as_bytes() {
                    let byte_tok = format!("<0x{:02X}>", b);
                    if let Some(&id) = self.token_to_id.get(&byte_tok) {
                        work.push(id);
                    }
                }
            }
        }

        let mut pair_buf = String::new();
        loop {
            let mut best_score = f32::NEG_INFINITY;
            let mut best_id = 0u32;
            let mut best_idx = usize::MAX;

            for i in 0..work.len().saturating_sub(1) {
                pair_buf.clear();
                pair_buf.push_str(&self.vocab[work[i] as usize]);
                pair_buf.push_str(&self.vocab[work[i + 1] as usize]);

                if let Some(&id) = self.token_to_id.get(&pair_buf) {
                    let score = self.scores[id as usize];
                    if score > best_score {
                        best_score = score;
                        best_id = id;
                        best_idx = i;
                    }
                }
            }

            if best_idx == usize::MAX {
                break;
            }
            work[best_idx] = best_id;
            work.remove(best_idx + 1);
        }

        tokens.extend(work);
        tokens
    }

    /// GPT-2 / OLMoE byte-level BPE encoding using ranked merge pairs.
    fn encode_gpt2(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut tokens: Vec<u32> = Vec::new();
        if add_bos {
            tokens.push(self.bos_id);
        }
        if text.is_empty() {
            return tokens;
        }

        // Split into simple whitespace-prefixed chunks (standard GPT-2 pre-tokenization
        // keeps leading spaces attached to the following word).
        let mut chunks: Vec<&str> = Vec::new();
        let bytes = text.as_bytes();
        let mut start = 0usize;
        let mut i = 0usize;
        while i < bytes.len() {
            if i > start && bytes[i] == b' ' {
                chunks.push(&text[start..i]);
                start = i;
            } else if i > start && bytes[i] == b'\n' {
                chunks.push(&text[start..i]);
                chunks.push(&text[i..i + 1]);
                start = i + 1;
            }
            i += 1;
        }
        if start < bytes.len() {
            chunks.push(&text[start..]);
        }

        for chunk in chunks {
            let mut pieces: Vec<String> = chunk
                .as_bytes()
                .iter()
                .map(|&b| self.byte_to_char[b as usize].to_string())
                .collect();

            loop {
                if pieces.len() < 2 {
                    break;
                }
                let mut best_rank = usize::MAX;
                let mut best_idx = usize::MAX;
                for j in 0..pieces.len() - 1 {
                    if let Some(&rank) = self
                        .merge_ranks
                        .get(&(pieces[j].clone(), pieces[j + 1].clone()))
                    {
                        if rank < best_rank {
                            best_rank = rank;
                            best_idx = j;
                        }
                    }
                }
                if best_idx == usize::MAX {
                    break;
                }
                let merged = format!("{}{}", pieces[best_idx], pieces[best_idx + 1]);
                pieces[best_idx] = merged;
                pieces.remove(best_idx + 1);
            }

            for p in pieces {
                if let Some(&id) = self.token_to_id.get(&p) {
                    tokens.push(id);
                }
            }
        }

        tokens
    }

    pub fn decode_piece(&self, id: u32, prev_id: Option<u32>) -> String {
        if id == self.eos_id || (self.kind == TokenizerKind::SentencePiece && id == self.bos_id) {
            return String::new();
        }
        let raw = match self.vocab.get(id as usize) {
            Some(s) => s.as_str(),
            None => return String::new(),
        };

        match self.kind {
            TokenizerKind::SentencePiece => {
                if raw.len() == 6 && raw.starts_with("<0x") && raw.ends_with('>') {
                    if let Ok(byte) = u8::from_str_radix(&raw[3..5], 16) {
                        return (byte as char).to_string();
                    }
                }
                let piece = raw.replace('\u{2581}', " ");
                if prev_id == Some(self.bos_id) {
                    piece.strip_prefix(' ').unwrap_or(&piece).to_string()
                } else {
                    piece
                }
            }
            TokenizerKind::Gpt2Bpe => {
                let mut bytes = Vec::with_capacity(raw.len());
                for ch in raw.chars() {
                    if let Some(&b) = self.char_to_byte.get(&ch) {
                        bytes.push(b);
                    } else {
                        let mut buf = [0u8; 4];
                        bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
                String::from_utf8_lossy(&bytes).into_owned()
            }
        }
    }
}

/// Builds OpenAI's classic GPT-2 byte <-> printable Unicode bijection table.
fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut is_direct = [false; 256];
    for b in 33..=126 {
        is_direct[b] = true;
    }
    for b in 161..=172 {
        is_direct[b] = true;
    }
    for b in 174..=255 {
        is_direct[b] = true;
    }

    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    let mut extra = 0u32;
    for b in 0..256usize {
        let ch = if is_direct[b] {
            char::from_u32(b as u32).unwrap()
        } else {
            let c = char::from_u32(256 + extra).unwrap();
            extra += 1;
            c
        };
        byte_to_char[b] = ch;
        char_to_byte.insert(ch, b as u8);
    }
    (byte_to_char, char_to_byte)
}
