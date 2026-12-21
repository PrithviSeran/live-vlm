//! Step 2: the text engine against the official Qwen4 code.

mod common;
use common::*;
use engine::chat::{Effort, Writer};
use engine::model::{Trace, text_positions};
use engine::tokenizer::Tokenizer;
use serde_json::Value;

fn list(v: &Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
}

#[test]
fn every_layer_matches() {
    let t = tiny();
    let ids = ids(&t.gold["text.ids"]);
    let mut trace = Trace::new();
    let mut state = t.model.start().unwrap();
    let h = t.model.read(&t.model.embed(&ids).unwrap(), &ids, &text_positions(0, ids.len()), &mut state, Some(&mut trace)).unwrap();
    trace.insert("logits".into(), t.model.logits(&h).unwrap());
    let mut checked = 0;
    for (name, want) in t.gold.iter().filter_map(|(k, v)| Some((k.strip_prefix("text.")?, v))).filter(|(k, _)| *k != "ids") {
        let (worst, relative) = gap(trace.get(name).unwrap_or_else(|| panic!("nothing recorded for {name}")), want);
        println!("{name:20} largest difference {worst:.1e}, relative {relative:.1e}");
        assert!(relative < 1e-4, "{name} is off by {relative}");
        checked += 1;
    }
    assert!(checked > 30, "only {checked} layers checked");
}

#[test]
fn writes_the_same_500_tokens() {
    let t = tiny();
    let prompt = ids(&t.gold["greedy.prompt"]);
    let want = ids(&t.gold["greedy.ids"]);
    let mut state = t.model.start().unwrap();
    let (mut input, mut got, mut at) = (prompt, vec![], 0);
    while got.len() < want.len() {
        let h = t.model.read(&t.model.embed(&input).unwrap(), &input, &text_positions(at, input.len()), &mut state, None).unwrap();
        at += input.len() as u32;
        let last = h.narrow(0, input.len() - 1, 1).unwrap();
        let next = t.model.logits(&last).unwrap().squeeze(0).unwrap().argmax(0).unwrap().to_scalar::<u32>().unwrap();
        got.push(next);
        input = vec![next];
    }
    assert_eq!(got, want);
}

#[test]
fn tokenizer_matches() {
    let tok = Tokenizer::load(&assets("qwen4")).unwrap();
    let gold: Value = serde_json::from_str(&std::fs::read_to_string(assets("tiny").join("tokens.json")).unwrap()).unwrap();
    for c in gold["texts"].as_array().unwrap() {
        let s = c["text"].as_str().unwrap();
        assert_eq!(tok.text(s), list(&c["plain"]), "as text: {s:?}");
        assert_eq!(tok.scaffold(s), list(&c["special"]), "with control tokens: {s:?}");
        assert_eq!(tok.decode(&tok.text(s)), s, "decoding {s:?}");
    }
}

#[test]
fn chat_format_matches() {
    let tok = Tokenizer::load(&assets("qwen4")).unwrap();
    let gold: Value = serde_json::from_str(&std::fs::read_to_string(assets("tiny").join("tokens.json")).unwrap()).unwrap();
    for c in gold["chats"].as_array().unwrap() {
        let effort = match c["reasoning_effort"].as_str().unwrap() {
            "off" => Effort::Off,
            "low" => Effort::Low,
            _ => Effort::High,
        };
        let mut w = Writer::new(&tok);
        w.effort(effort);
        for m in c["messages"].as_array().unwrap() {
            let (role, text) = (m["role"].as_str().unwrap(), m["content"].as_str().unwrap());
            if role == "assistant" {
                let thought = m["reasoning_content"].as_str().unwrap_or("");
                w.open(role).mark("<think>").text(thought).mark("</think>").text(text).close();
            } else {
                w.turn(role, text);
            }
        }
        w.assistant(effort != Effort::Off);
        assert_eq!(w.ids, list(&c["ids"]));
    }
}
