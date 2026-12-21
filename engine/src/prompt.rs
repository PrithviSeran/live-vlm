//! What the model is told at the start of every session: the tools it has, in the form Qwen4 was trained to be told of
//! tools, and how it is running. A first version: the wording is tuned with the real model.
//!
//! Nothing here says when to speak, act or keep quiet in a given case. That is the model's to decide.

use crate::action::TOOLS;
use crate::tokenizer::Tokenizer;

pub const INSTRUCTIONS: &str = "\
You are a real-time assistant. You see live visual frames as they change, hear speech marked \"Heard:\", and read typed messages, all as they arrive.
After the first picture, each picture shows only the parts that have changed. Everything else is as it was.
Words after \"Heard:\" were spoken nearby and may not be meant for you.
What you write is shown at once. You can speak, use tools (including computer control when asked), or do neither: when nothing is needed from you, end your turn without writing anything.
All coordinates [x, y] are already normalized to 0..1000 from top-left to bottom-right; give [x, y] directly in 0..1000 and never divide by or convert from pixel dimensions.";

/// How much the model thinks is its own choice, within this level: each of its turns opens with a thought it may close
/// at once.
pub const EFFORT: &str = "Reasoning effort is set to low.";

/// Each tool as Qwen4 is shown it: one line of JSON, spaced the way the official code writes it.
pub fn tools() -> Vec<String> {
    TOOLS
        .iter()
        .map(|t| {
            let properties: Vec<String> = t.params.iter().map(|(key, kind)| format!("\"{key}\": {}", kind.schema())).collect();
            let required: Vec<String> = t.params.iter().map(|(key, _)| format!("\"{key}\"")).collect();
            format!(
                "{{\"type\": \"function\", \"function\": {{\"name\": \"{}\", \"description\": \"{}\", \"parameters\": {{\"type\": \"object\", \"properties\": {{{}}}, \"required\": [{}]}}}}}}",
                t.name,
                t.about,
                properties.join(", "),
                required.join(", ")
            )
        })
        .collect()
}

/// The start of every conversation, in the pieces the official code makes of it: each with whether the engine's own
/// markers are read in it. The pieces are turned into tokens one by one, as the official code does.
fn pieces() -> Vec<(bool, String)> {
    let mut p = vec![
        (true, "<|im_start|>system\n".to_string()),
        (false, EFFORT.into()),
        (true, "\n\n".into()),
        (true, "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n".into()),
    ];
    for tool in tools() {
        p.push((false, tool));
        p.push((true, "\n".into()));
    }
    p.extend([
        (true, "</tools>\n\nIf you choose to call a function, use exactly this format:\n".to_string()),
        (true, "<tool_call>\n".into()),
        (false, "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n".into()),
        (true, "</tool_call>".into()),
        (true, "<|im_end|>\n".into()),
        (true, "<|im_start|>system\n".into()),
        (false, INSTRUCTIONS.into()),
        (true, "<|im_end|>\n".into()),
    ]);
    p
}

/// The start of every conversation, as text.
pub fn system() -> String {
    pieces().into_iter().map(|p| p.1).collect()
}

/// The start of every conversation, as the model reads it.
pub fn tokens(tok: &Tokenizer) -> Vec<u32> {
    pieces().iter().flat_map(|(marks, text)| if *marks { tok.scaffold(text) } else { tok.text(text) }).collect()
}
