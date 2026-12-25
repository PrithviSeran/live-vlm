//! Byte-level BPE tokenizer for `Qwen3-TTS` (`vocab.json` + `merges.txt` + `tokenizer_config.json`).

use anyhow::{Context, Result};
use fancy_regex::Regex;
use std::collections::HashMap;
use std::path::Path;

const QWEN_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub struct TtsTokenizer {
    vocab: HashMap<String, u32>,
    merges: HashMap<(String, String), usize>,
    special: HashMap<String, u32>,
    byte_encoder: [char; 256],
    words: Regex,
    newline_id: u32,
    user_id: u32,
}

#[derive(serde::Deserialize)]
struct TokConfig {
    #[serde(default)]
    added_tokens_decoder: HashMap<String, AddedTok>,
}

#[derive(serde::Deserialize)]
struct AddedTok {
    content: String,
}

impl TtsTokenizer {
    pub fn load(dir: &Path) -> Result<Self> {
        let vocab_path = dir.join("vocab.json");
        let vocab: HashMap<String, u32> = serde_json::from_str(
            &std::fs::read_to_string(&vocab_path).with_context(|| format!("reading {}", vocab_path.display()))?,
        )
        .with_context(|| format!("parsing {}", vocab_path.display()))?;

        let merges_path = dir.join("merges.txt");
        let merges_txt = std::fs::read_to_string(&merges_path).with_context(|| format!("reading {}", merges_path.display()))?;
        let mut merges = HashMap::new();
        for (rank, line) in merges_txt
            .lines()
            .filter(|l| !l.is_empty() && !l.starts_with("#version"))
            .enumerate()
        {
            if let Some((a, b)) = line.split_once(' ') {
                merges.insert((a.to_string(), b.to_string()), rank);
            }
        }

        let mut special = HashMap::new();
        let cfg_path = dir.join("tokenizer_config.json");
        if cfg_path.exists() {
            let cfg: TokConfig = serde_json::from_str(&std::fs::read_to_string(&cfg_path)?)?;
            for (id_str, added) in cfg.added_tokens_decoder {
                if let Ok(id) = id_str.parse::<u32>() {
                    special.insert(added.content, id);
                }
            }
        }

        let byte_encoder = gpt2_byte_encoder();
        let newline_key: String = [byte_encoder[b'\n' as usize]].into_iter().collect();
        let newline_id = *vocab.get(&newline_key).context("vocab.json missing newline token")?;
        let user_id = vocab
            .get("user")
            .copied()
            .or_else(|| vocab.get(&format!("{}user", byte_encoder[b' ' as usize])).copied())
            .unwrap_or(newline_id);

        Ok(Self {
            vocab,
            merges,
            special,
            byte_encoder,
            words: Regex::new(QWEN_PATTERN)?,
            newline_id,
            user_id,
        })
    }

    /// Role prefix `[<|im_start|>, assistant, \n]` used at the start of every Talker utterance.
    pub fn role_prefix(&self, im_start_id: u32, assistant_id: u32) -> [u32; 3] {
        [im_start_id, assistant_id, self.newline_id]
    }

    /// Encodes an optional natural-language style instruction as `<|im_start|>user\n{instruct}<|im_end|>\n`.
    pub fn encode_instruct(&self, instruct: &str, im_start_id: u32, im_end_id: u32) -> Vec<u32> {
        let mut out = vec![im_start_id, self.user_id, self.newline_id];
        out.extend(self.encode_text(instruct));
        out.push(im_end_id);
        out.push(self.newline_id);
        out
    }

    /// Encodes ordinary spoken text (control strings are treated as literal text).
    pub fn encode_text(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for m in self.words.find_iter(text) {
            let chunk = m.expect("regex cannot fail on valid UTF-8").as_str();
            let mapped: String = chunk.bytes().map(|b| self.byte_encoder[b as usize]).collect();
            if let Some(&id) = self.vocab.get(&mapped) {
                out.push(id);
                continue;
            }
            for piece in self.bpe(&mapped) {
                if let Some(&id) = self.vocab.get(&piece) {
                    out.push(id);
                } else {
                    for ch in piece.chars() {
                        let s = ch.to_string();
                        if let Some(&id) = self.vocab.get(&s) {
                            out.push(id);
                        }
                    }
                }
            }
        }
        out
    }

    pub fn special_id(&self, name: &str) -> Option<u32> {
        self.special.get(name).copied().or_else(|| self.vocab.get(name).copied())
    }

    fn bpe(&self, token: &str) -> Vec<String> {
        let mut word: Vec<String> = token.chars().map(|c| c.to_string()).collect();
        if word.len() <= 1 {
            return word;
        }
        loop {
            let mut best_rank = usize::MAX;
            let mut best_pair: Option<(String, String)> = None;
            for pair in word.windows(2) {
                if let Some(&rank) = self.merges.get(&(pair[0].clone(), pair[1].clone())) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pair = Some((pair[0].clone(), pair[1].clone()));
                    }
                }
            }
            let Some((first, second)) = best_pair else { break };
            let mut merged = Vec::with_capacity(word.len());
            let mut i = 0;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == first && word[i + 1] == second {
                    let mut combined = String::with_capacity(first.len() + second.len());
                    combined.push_str(&first);
                    combined.push_str(&second);
                    merged.push(combined);
                    i += 2;
                } else {
                    merged.push(word[i].clone());
                    i += 1;
                }
            }
            word = merged;
            if word.len() <= 1 {
                break;
            }
        }
        word
    }
}

/// Standard GPT-2 / Qwen byte-to-Unicode bijection.
fn gpt2_byte_encoder() -> [char; 256] {
    let mut is_direct = [false; 256];
    for b in b'!'..=b'~' {
        is_direct[b as usize] = true;
    }
    for b in 0xA1u8..=0xACu8 {
        is_direct[b as usize] = true;
    }
    for b in 0xAEu8..=0xFFu8 {
        is_direct[b as usize] = true;
    }
    let mut table = ['\0'; 256];
    let mut next_code = 256u32;
    for b in 0..256usize {
        if is_direct[b] {
            table[b] = char::from_u32(b as u32).unwrap();
        } else {
            table[b] = char::from_u32(next_code).unwrap();
            next_code += 1;
        }
    }
    table
}
