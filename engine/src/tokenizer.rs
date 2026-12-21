//! Qwen4's tokenizer. Control tokens are recognised only where the engine asks for them, so text from the user or
//! the screen can never turn into one.

use anyhow::{Context, Result};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use fancy_regex::Regex;
use std::collections::HashMap;
use std::path::Path;

const PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub struct Tokenizer {
    ranks: HashMap<Vec<u8>, u32>,
    bytes: Vec<Vec<u8>>,
    special: HashMap<String, u32>,
    words: Regex,
    controls: Regex,
}

#[derive(serde::Deserialize)]
struct Settings {
    added_tokens_decoder: HashMap<String, Added>,
}

#[derive(serde::Deserialize)]
struct Added {
    content: String,
}

impl Tokenizer {
    /// Loads `tiktoken.model` and `tokenizer_config.json`. `slots` is the number of ids after the ordinary tokens.
    pub fn load(dir: &Path) -> Result<Self> {
        const SLOTS: u32 = 276;
        let text = std::fs::read_to_string(dir.join("tiktoken.model")).context("reading tiktoken.model")?;
        let mut ranks = HashMap::new();
        let mut bytes = vec![];
        for line in text.lines().filter(|l| !l.is_empty()) {
            let (word, rank) = line.split_once(' ').context("bad line in tiktoken.model")?;
            let (word, rank) = (STANDARD.decode(word)?, rank.parse::<u32>()?);
            anyhow::ensure!(rank as usize == bytes.len(), "tiktoken.model is out of order");
            ranks.insert(word.clone(), rank);
            bytes.push(word);
        }
        let settings: Settings = serde_json::from_str(&std::fs::read_to_string(dir.join("tokenizer_config.json"))?)?;
        let first = bytes.len() as u32;
        let mut special = HashMap::new();
        for id in first..first + SLOTS {
            let name = settings.added_tokens_decoder.get(&id.to_string()).map(|a| a.content.clone());
            let name = name.unwrap_or_else(|| format!("<|reserved_token_{id}|>"));
            bytes.push(name.clone().into_bytes());
            special.insert(name, id);
        }
        let mut names: Vec<_> = special.keys().map(|n| fancy_regex::escape(n).into_owned()).collect();
        names.sort_by_key(|n| std::cmp::Reverse(n.len()));
        Ok(Self { ranks, bytes, special, words: Regex::new(PATTERN)?, controls: Regex::new(&names.join("|"))? })
    }

    pub fn control(&self, name: &str) -> Result<u32> {
        self.special.get(name).copied().with_context(|| format!("unknown control token {name}"))
    }

    pub fn is_control(&self, id: u32) -> bool {
        id as usize >= self.bytes.len() - self.special.len()
    }

    /// Ordinary text. Anything that looks like a control token stays text.
    pub fn text(&self, s: &str) -> Vec<u32> {
        let mut out = vec![];
        for word in self.words.find_iter(s) {
            self.merge(word.expect("the pattern cannot fail on valid text").as_str().as_bytes(), &mut out);
        }
        out
    }

    /// Text written by the engine itself, in which control tokens are recognised.
    pub fn scaffold(&self, s: &str) -> Vec<u32> {
        let (mut out, mut at) = (vec![], 0);
        for m in self.controls.find_iter(s) {
            let m = m.expect("the pattern cannot fail on valid text");
            out.extend(self.text(&s[at..m.start()]));
            out.push(self.special[m.as_str()]);
            at = m.end();
        }
        out.extend(self.text(&s[at..]));
        out
    }

    /// Byte-pair merging: repeatedly joins the neighbouring pair with the lowest rank.
    fn merge(&self, word: &[u8], out: &mut Vec<u32>) {
        if let Some(&id) = self.ranks.get(word) {
            out.push(id);
            return;
        }
        let mut cuts: Vec<usize> = (0..=word.len()).collect();
        loop {
            let best = cuts
                .windows(3)
                .enumerate()
                .filter_map(|(i, w)| Some((*self.ranks.get(&word[w[0]..w[2]])?, i)))
                .min();
            match best {
                Some((_, i)) => drop(cuts.remove(i + 1)),
                None => break,
            }
        }
        out.extend(cuts.windows(2).map(|w| self.ranks[&word[w[0]..w[1]]]));
    }

    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.bytes.get(id as usize).map_or(&[], |b| b)
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&i| self.token_bytes(i)).copied().collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}
