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
What you write is shown at once. You can speak, use tools (including computer control when asked), or do neither: when nothing is needed from you, end your turn without writing anything. To talk to the user, reply in plain text—never use the type tool to answer a question (only use type to enter text into a focused field on screen).
All coordinates [x, y] are already normalized to 0..1000 from top-left to bottom-right; give [x, y] directly in 0..1000 and never divide by or convert from pixel dimensions.";

pub const INSTRUCTIONS_REGIONS_ABSOLUTE: &str = "\
You are a real-time assistant. You see live visual frames as they change, hear speech marked \"Heard:\", and read typed messages, all as they arrive.
The initial frame is the full screen: Region 0 [0, 0, 1000, 1000]. Later screen updates arrive either as a fresh Full screen (region N [0, 0, 1000, 1000]) or as one or more cropped Changed region N [x0, y0, x1, y1] showing only the rectangular area of the screen that changed (with [x0, y0, x1, y1] giving that crop's top-left and bottom-right on the full 0..1000 screen); everything outside changed regions stays as before.
Words after \"Heard:\" were spoken nearby and may not be meant for you.
What you write is shown at once. You can speak, use tools (including computer control when asked), or do neither: when nothing is needed from you, end your turn without writing anything. To talk to the user, reply in plain text—never use the type tool to answer a question (only use type to enter text into a focused field on screen).
All coordinates [x, y] in tool calls are normalized to 0..1000 on the full screen from top-left to bottom-right; give [x, y] directly in 0..1000 and never divide by or convert from pixel dimensions. When clicking something inside Changed region N [x0, y0, x1, y1], map its position inside that crop onto [x0..x1, y0..y1] on the full 0..1000 screen.";

pub const INSTRUCTIONS_REGIONS_LOCAL: &str = "\
You are a real-time assistant. You see live visual frames as they change, hear speech marked \"Heard:\", and read typed messages, all as they arrive.
The initial frame is the full screen: Region 0 [0, 0, 1000, 1000]. Later screen updates arrive either as a fresh Full screen (region N [0, 0, 1000, 1000]) or as cropped Changed region N [x0, y0, x1, y1] showing only the rectangular area that changed; everything outside changed regions stays as before.
Words after \"Heard:\" were spoken nearby and may not be meant for you.
What you write is shown at once. You can speak, use tools (including computer control when asked), or do neither: when nothing is needed from you, end your turn without writing anything. To talk to the user, reply in plain text—never use the type tool to answer a question (only use type to enter text into a focused field on screen).
All coordinates [x, y] are already normalized to 0..1000 from top-left to bottom-right; never divide by or convert from pixel dimensions. Pointer tools require an integer `region` parameter (0 = full screen, N = Changed region N). Whenever you click something shown inside `Changed region N`, pass `region` = N and give [x, y] in 0..1000 directly within that cropped image (top-left [0, 0] to bottom-right [1000, 1000]). Whenever you click something unchanged on the full screen—or whenever you give full-screen [x, y] coordinates—always pass `region` = 0 (never pass full-screen coordinates with a non-zero `region`).";

/// Appended to the system instructions only when live voice output (`--voice`) is active so replies sound
/// like natural phone conversation rather than terminal narration.
pub const VOICE_INSTRUCTIONS: &str = "\
\nYour plain-text replies are spoken aloud in real time. Speak naturally and briefly like a helpful person on a phone call—usually one short, direct sentence. Never read aloud terminal logs, timestamps, file paths, coordinates, JSON, or markdown formatting, and do not narrate routine clicks or actions you are already doing unless the user asks or something fails.
When nothing is needed from you or you should stay silent while listening, end your turn with no text or reply with `[silent]` only.
To open or switch apps on macOS, prefer Spotlight (`cmd+space`, type the app name, press `return`) instead of clicking the Dock if the Dock is hidden or a click does not switch apps.
For games or continuous movement, prefer non-blocking `set_keys` (e.g. `set_keys([\"d\"])` or `set_keys([\"w\", \"d\"])` to keep moving while watching live frames, and `set_keys([])` to release all held keys), or pass `duration_ms` (50 to 3000 ms) to `key` for a timed hold.";

/// Which framing of screen updates and tools the prompt describes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PromptMode {
    #[default]
    Squares,
    /// Bbox-headed rectangular crops; model outputs full-screen `[x, y]` coordinates.
    RegionsAbsolute,
    /// Bbox-headed rectangular crops; model passes `region=N` with crop-local `[x, y]` coordinates.
    RegionsLocal,
}

/// How much the model thinks is its own choice, within this level: each of its turns opens with a thought it may close
/// at once.
pub const EFFORT: &str = "Reasoning effort is set to low.";
/// Official Qwen4 non-thinking reasoning effort instruction (matches `encoding_qwen4.py`).
pub const EFFORT_OFF: &str = "Reasoning effort is set to off.";

/// Each tool as Qwen4 is shown it: one line of JSON, spaced the way the official code writes it.
pub fn tools() -> Vec<String> {
    tools_for(PromptMode::Squares)
}

pub fn tools_for(mode: PromptMode) -> Vec<String> {
    let with_region = mode == PromptMode::RegionsLocal;
    let mut out: Vec<String> = TOOLS
        .iter()
        .map(|t| {
            let mut properties: Vec<String> = vec![];
            let mut required: Vec<String> = vec![];
            if with_region && t.uses_region {
                properties.push("\"region\": {\"type\": \"integer\", \"description\": \"Region ID containing the target (0 = full screen, N = Changed region N)\"}".into());
                required.push("\"region\"".into());
            }
            for (key, kind) in t.params {
                properties.push(format!("\"{key}\": {}", kind.schema()));
                required.push(format!("\"{key}\""));
            }
            if mode != PromptMode::Squares && t.name == "key" {
                properties.push("\"duration_ms\": {\"type\": \"integer\", \"description\": \"Optional hold duration in milliseconds (50..3000) to keep keys held down together, e.g. for game movement\"}".into());
            }
            format!(
                "{{\"type\": \"function\", \"function\": {{\"name\": \"{}\", \"description\": {}, \"parameters\": {{\"type\": \"object\", \"properties\": {{{}}}, \"required\": [{}]}}}}}}",
                t.name,
                serde_json::Value::from(t.about),
                properties.join(", "),
                required.join(", ")
            )
        })
        .collect();
    if mode != PromptMode::Squares {
        out.push(
            r#"{"type": "function", "function": {"name": "set_keys", "description": "Set the exact keys currently held down without blocking (e.g. [\"w\", \"d\"] to move continuously while watching live frames, or [] to release all held keys).", "parameters": {"type": "object", "properties": {"keys": {"type": "array", "items": {"type": "string"}}}, "required": ["keys"]}}}"#
                .into(),
        );
    }
    out
}

/// The start of every conversation, in the pieces the official code makes of it: each with whether the engine's own
/// markers are read in it. The pieces are turned into tokens one by one, as the official code does.
fn pieces_with_options(mode: PromptMode, effort: &str, voice: bool) -> Vec<(bool, String)> {
    let base = match mode {
        PromptMode::Squares => INSTRUCTIONS,
        PromptMode::RegionsAbsolute => INSTRUCTIONS_REGIONS_ABSOLUTE,
        PromptMode::RegionsLocal => INSTRUCTIONS_REGIONS_LOCAL,
    };
    let instructions = if voice {
        format!("{base}{VOICE_INSTRUCTIONS}")
    } else {
        base.to_string()
    };
    let mut p = vec![
        (true, "<|im_start|>system\n".to_string()),
        (false, effort.into()),
        (true, "\n\n".into()),
        (true, "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n".into()),
    ];
    for tool in tools_for(mode) {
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
        (false, instructions),
        (true, "<|im_end|>\n".into()),
    ]);
    p
}

/// The start of every conversation, as text.
pub fn system() -> String {
    system_for(PromptMode::Squares)
}

pub fn system_for(mode: PromptMode) -> String {
    system_with_effort(mode, EFFORT)
}

pub fn system_with_effort(mode: PromptMode, effort: &str) -> String {
    pieces_with_options(mode, effort, false).into_iter().map(|p| p.1).collect()
}

/// The start of every conversation, as the model reads it.
pub fn tokens(tok: &Tokenizer) -> Vec<u32> {
    tokens_for(tok, PromptMode::Squares)
}

pub fn tokens_for(tok: &Tokenizer, mode: PromptMode) -> Vec<u32> {
    tokens_with_effort(tok, mode, EFFORT)
}

pub fn tokens_with_effort(tok: &Tokenizer, mode: PromptMode, effort: &str) -> Vec<u32> {
    tokens_with_voice(tok, mode, effort, false)
}

pub fn tokens_with_voice(tok: &Tokenizer, mode: PromptMode, effort: &str, voice: bool) -> Vec<u32> {
    pieces_with_options(mode, effort, voice).iter().flat_map(|(marks, text)| if *marks { tok.scaffold(text) } else { tok.text(text) }).collect()
}
