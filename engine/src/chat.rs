//! Qwen4's chat format, written one turn at a time so a session can keep adding to it.

use crate::tokenizer::Tokenizer;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effort {
    Off,
    Low,
    High,
    XHigh,
}

impl Effort {
    pub fn name(self) -> &'static str {
        match self {
            Effort::Off => "off",
            Effort::Low => "low",
            Effort::High => "high",
            Effort::XHigh => "xhigh",
        }
    }
}

/// Builds token ids, keeping the engine's own markers apart from text that came from outside.
pub struct Writer<'a> {
    tok: &'a Tokenizer,
    pub ids: Vec<u32>,
}

impl<'a> Writer<'a> {
    pub fn new(tok: &'a Tokenizer) -> Self {
        Self { tok, ids: vec![] }
    }

    pub fn effort(&mut self, effort: Effort) -> &mut Self {
        self.turn("system", &format!("Reasoning effort is set to {}.", effort.name()))
    }

    pub fn turn(&mut self, role: &str, text: &str) -> &mut Self {
        self.open(role).text(text).close()
    }

    pub fn open(&mut self, role: &str) -> &mut Self {
        self.mark(&format!("<|im_start|>{role}\n"))
    }

    pub fn close(&mut self) -> &mut Self {
        self.mark("<|im_end|>\n")
    }

    pub fn text(&mut self, s: &str) -> &mut Self {
        self.ids.extend(self.tok.text(s));
        self
    }

    pub fn mark(&mut self, s: &str) -> &mut Self {
        self.ids.extend(self.tok.scaffold(s));
        self
    }

    /// Opens the model's turn. Without thinking, the thought is already closed and empty.
    pub fn assistant(&mut self, think: bool) -> &mut Self {
        self.open("assistant").mark(if think { "<think>" } else { "<think></think>" })
    }
}
