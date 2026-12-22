//! What the model can do on the computer: the tools it is told of, and its calls to them as Qwen4 writes tool calls.
//! Positions are on a 0 to 1000 grid over the whole screen.
//!
//! A call looks like this, between `<tool_call>` and `</tool_call>`:
//!
//! ```text
//! <function=click>
//! <parameter=coordinate>
//! [520, 310]
//! </parameter>
//! </function>
//! ```
//!
//! A position is one `[x, y]` pair and keys are a list of names, `["cmd", "s"]`. That is how Qwen's own computer
//! tool takes them, and how stock Qwen4 writes them whatever it is told.

use crate::patches::Rect;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub type Point = (u16, u16);

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Action {
    Click(Point),
    Double(Point),
    Right(Point),
    Drag(Point, Point),
    /// Positive scrolls down.
    Scroll(Point, i32),
    Type(String),
    /// The keys pressed together, in the order they go down: `["cmd", "s"]`. Names are kept in small letters.
    Key(Vec<String>),
}

/// What one parameter of a tool holds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
    /// A position, written `[x, y]`.
    Point,
    /// A whole number.
    Whole,
    /// Text, kept exactly as written.
    Text,
    /// Key names, written `["cmd", "s"]`.
    Keys,
}

impl Kind {
    /// How the model is told of it, as JSON.
    pub fn schema(self) -> &'static str {
        match self {
            Kind::Point => r#"{"type": "array", "items": {"type": "integer"}, "description": "[x, y] in 0..1000"}"#,
            Kind::Whole => r#"{"type": "integer"}"#,
            Kind::Text => r#"{"type": "string"}"#,
            Kind::Keys => r#"{"type": "array", "items": {"type": "string"}}"#,
        }
    }
}

/// One computer-control tool: its name, description, and typed parameters.
pub struct Tool {
    pub name: &'static str,
    pub about: &'static str,
    pub params: &'static [(&'static str, Kind)],
    /// Whether this tool accepts an optional `region` integer parameter (default 0 = full screen).
    pub uses_region: bool,
}

pub const TOOLS: [Tool; 7] = [
    Tool { name: "click", about: "Click at a position on the screen.", params: &[("coordinate", Kind::Point)], uses_region: true },
    Tool { name: "double_click", about: "Double-click at a position on the screen.", params: &[("coordinate", Kind::Point)], uses_region: true },
    Tool { name: "right_click", about: "Right-click at a position on the screen.", params: &[("coordinate", Kind::Point)], uses_region: true },
    Tool { name: "drag", about: "Press at one position, move to another and release.", params: &[("start_coordinate", Kind::Point), ("end_coordinate", Kind::Point)], uses_region: true },
    Tool { name: "scroll", about: "Scroll at a position on the screen. A positive amount scrolls down, a negative one up.", params: &[("coordinate", Kind::Point), ("amount", Kind::Whole)], uses_region: true },
    Tool { name: "type", about: "Type text with the keyboard, where the cursor is.", params: &[("text", Kind::Text)], uses_region: false },
    Tool { name: "key", about: "Press a key, or several keys held together such as cmd and s.", params: &[("keys", Kind::Keys)], uses_region: false },
];

impl Action {
    /// Reads one finished call: everything between `<tool_call>` and `</tool_call>`. Rejects calls with a non-zero
    /// `region` parameter; use [`Action::parse_with_region`] + [`Action::resolve`] when region crops are active.
    pub fn parse(call: &str) -> Option<Action> {
        Self::parse_with_region(call).and_then(|(action, region)| (region == 0).then_some(action))
    }

    /// Reads one finished call, returning `(action, region_id)` where `region_id` defaults to `0` (full screen).
    /// Accepts parameters in any order and rejects unknown, duplicate, or out-of-range values.
    pub fn parse_with_region(call: &str) -> Option<(Action, usize)> {
        let rest = call.trim_matches(['\r', '\n', ' ']).strip_prefix("<function=")?;
        let (name, rest) = rest.split_once(">\n")?;
        let mut rest = rest.strip_suffix("</function>")?;
        let tool = TOOLS.iter().find(|t| t.name == name)?;
        let mut seen: HashMap<&str, &str> = HashMap::new();
        while !rest.is_empty() {
            let after_open = rest.strip_prefix("<parameter=")?;
            let (key, after_key) = after_open.split_once(">\n")?;
            let (value, after_close) = after_key.split_once("\n</parameter>\n")?;
            if seen.insert(key, value).is_some() {
                return None;
            }
            rest = after_close;
        }
        let region = match seen.remove("region") {
            Some(v) if tool.uses_region => v.trim().parse::<usize>().ok()?,
            Some(_) => return None,
            None => 0,
        };
        if seen.len() != tool.params.len() {
            return None;
        }
        let mut values = Vec::with_capacity(tool.params.len());
        for &(key, _) in tool.params {
            values.push(*seen.get(key)?);
        }
        let number = |n: usize| values[n].trim().parse::<i32>().ok();
        let point = |n: usize| {
            let [x, y] = serde_json::from_str::<[i32; 2]>(values[n].trim()).ok()?;
            ((0..=1000).contains(&x) && (0..=1000).contains(&y)).then_some((x as u16, y as u16))
        };
        let keys = |n: usize| {
            let keys: Vec<String> = serde_json::from_str::<Vec<String>>(values[n].trim()).ok()?.iter().map(|k| k.trim().to_lowercase()).collect();
            (!keys.is_empty() && keys.iter().all(|k| !k.is_empty())).then_some(keys)
        };
        let action = match name {
            "click" => point(0).map(Action::Click),
            "double_click" => point(0).map(Action::Double),
            "right_click" => point(0).map(Action::Right),
            "drag" => Some(Action::Drag(point(0)?, point(1)?)),
            "scroll" => Some(Action::Scroll(point(0)?, number(1).filter(|n| *n != 0)?)),
            "type" if !values[0].is_empty() => Some(Action::Type(values[0].into())),
            "key" => keys(0).map(Action::Key),
            _ => None,
        }?;
        Some((action, region))
    }

    /// Maps crop-local coordinates in `region` onto full-screen `0..=1000` coordinates using the session's active
    /// region table. Returns `None` if `region` is out of range or superseded by a later full-screen refresh.
    pub fn resolve(&self, region: usize, regions: &[Option<Rect>]) -> Option<Action> {
        if region == 0 {
            return Some(self.clone());
        }
        let rect = (*regions.get(region)?)?;
        Some(match self {
            Action::Click(p) => Action::Click(rect.map(*p)),
            Action::Double(p) => Action::Double(rect.map(*p)),
            Action::Right(p) => Action::Right(rect.map(*p)),
            Action::Drag(a, b) => Action::Drag(rect.map(*a), rect.map(*b)),
            Action::Scroll(p, n) => Action::Scroll(rect.map(*p), *n),
            Action::Type(_) | Action::Key(_) => return None,
        })
    }

    /// The call as the model writes it, without the markers round it.
    pub fn call(&self) -> String {
        self.call_in(None)
    }

    /// Same as [`Action::call`], including `<parameter=region>` whenever `region` is `Some(id)`.
    pub fn call_in(&self, region: Option<usize>) -> String {
        // Lists are spaced the way the official code writes them.
        let point = |p: &Point| format!("[{}, {}]", p.0, p.1);
        let list = |keys: &[String]| format!("[{}]", keys.iter().map(|k| serde_json::Value::from(k.as_str()).to_string()).collect::<Vec<_>>().join(", "));
        let (name, values): (&str, Vec<String>) = match self {
            Action::Click(p) => ("click", vec![point(p)]),
            Action::Double(p) => ("double_click", vec![point(p)]),
            Action::Right(p) => ("right_click", vec![point(p)]),
            Action::Drag(a, b) => ("drag", vec![point(a), point(b)]),
            Action::Scroll(p, n) => ("scroll", vec![point(p), n.to_string()]),
            Action::Type(text) => ("type", vec![text.clone()]),
            Action::Key(keys) => ("key", vec![list(keys)]),
        };
        let tool = TOOLS.iter().find(|t| t.name == name).expect("every action has a tool");
        let mut parameters = String::new();
        if let Some(id) = region.filter(|_| tool.uses_region) {
            parameters.push_str(&format!("<parameter=region>\n{id}\n</parameter>\n"));
        }
        for ((key, _), value) in tool.params.iter().zip(values) {
            parameters.push_str(&format!("<parameter={key}>\n{value}\n</parameter>\n"));
        }
        format!("\n<function={name}>\n{parameters}</function>\n")
    }

    /// One short line for people to read, such as `click 520 310`.
    pub fn short(&self) -> String {
        match self {
            Action::Click(p) => format!("click {} {}", p.0, p.1),
            Action::Double(p) => format!("double-click {} {}", p.0, p.1),
            Action::Right(p) => format!("right-click {} {}", p.0, p.1),
            Action::Drag(a, b) => format!("drag {} {} to {} {}", a.0, a.1, b.0, b.1),
            Action::Scroll(p, n) => format!("scroll {} {} by {n}", p.0, p.1),
            Action::Type(text) => format!("type {text:?}"),
            Action::Key(keys) => format!("key {}", keys.join("+")),
        }
    }

    /// The call with its markers, as it stands in the model's turn.
    pub fn written(&self) -> String {
        format!("<tool_call>{}</tool_call>", self.call())
    }

    /// The same as tokens, cut where the official code cuts: the markers, a line break, and the call between them.
    pub fn tokens(&self, tok: &crate::tokenizer::Tokenizer) -> Vec<u32> {
        self.tokens_in(tok, None)
    }

    pub fn tokens_in(&self, tok: &crate::tokenizer::Tokenizer, region: Option<usize>) -> Vec<u32> {
        let call = self.call_in(region);
        [tok.scaffold("<tool_call>\n"), tok.text(&call[1..]), tok.scaffold("</tool_call>")].concat()
    }

    /// The places on screen that have to look the way they did when the model decided.
    pub fn targets(&self) -> Vec<Point> {
        match *self {
            Action::Click(p) | Action::Double(p) | Action::Right(p) => vec![p],
            Action::Drag(a, b) => vec![a, b],
            _ => vec![],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn good_calls() {
        for action in [
            Action::Click((520, 310)),
            Action::Double((0, 1000)),
            Action::Right((7, 7)),
            Action::Drag((0, 0), (1000, 1000)),
            Action::Scroll((5, 5), -3),
            Action::Type(" two  spaces \nand a second line".into()),
            Action::Key(vec!["cmd".into(), "s".into()]),
            Action::Key(vec!["enter".into()]),
        ] {
            assert_eq!(Action::parse(&action.call()), Some(action.clone()), "{action:?}");
        }
        // Without the line breaks round the call, which the model may leave out.
        assert_eq!(Action::parse("<function=click>\n<parameter=coordinate>\n[5, 6]\n</parameter>\n</function>"), Some(Action::Click((5, 6))));
        // As the real model wrote them on 2026-12-19: no space after the comma, and names with a capital.
        assert_eq!(Action::parse("<function=click>\n<parameter=coordinate>\n[304,264]\n</parameter>\n</function>"), Some(Action::Click((304, 264))));
        assert_eq!(Action::parse("<function=key>\n<parameter=keys>\n[\"Cmd\", \"Delete\"]\n</parameter>\n</function>"), Some(Action::Key(vec!["cmd".into(), "delete".into()])));
        assert_eq!(Action::Key(vec!["cmd".into(), "s".into()]).call(), "\n<function=key>\n<parameter=keys>\n[\"cmd\", \"s\"]\n</parameter>\n</function>\n");
        assert_eq!(Action::Key(vec!["cmd".into(), "s".into()]).short(), "key cmd+s");
    }

    #[test]
    fn bad_calls_are_refused() {
        let call = |name: &str, parameters: &[(&str, &str)]| {
            let p: String = parameters.iter().map(|(k, v)| format!("<parameter={k}>\n{v}\n</parameter>\n")).collect();
            format!("\n<function={name}>\n{p}</function>\n")
        };
        for bad in [
            String::new(),
            "click 520 310".into(),
            call("click", &[]),
            call("click", &[("coordinate", "[520]")]),
            call("click", &[("coordinate", "520, 310")]),
            call("click", &[("coordinate", "[520, 1001]")]),
            call("click", &[("coordinate", "[-1, 5]")]),
            call("click", &[("coordinate", "[5.5, 5]")]),
            call("click", &[("coordinate", "[5, 5, 5]")]),
            call("click", &[("x", "5"), ("y", "5")]),
            call("click", &[("coordinate", "[5, 5]"), ("z", "5")]),
            call("click", &[("coordinate", "[5, 5]"), ("region", "-1")]),
            call("click", &[("coordinate", "[5, 5]"), ("coordinate", "[5, 5]")]),
            call("type", &[("text", "hi"), ("region", "1")]),
            call("Click", &[("coordinate", "[5, 5]")]),
            call("drag", &[("start_coordinate", "[5, 5]")]),
            call("scroll", &[("coordinate", "[5, 5]"), ("amount", "0")]),
            call("type", &[("text", "")]),
            call("key", &[("keys", " ")]),
            call("key", &[("keys", "enter")]),
            call("key", &[("keys", "[]")]),
            call("key", &[("keys", "[\"cmd\", \"\"]")]),
            call("key", &[("keys", "[1]")]),
            call("shell", &[("command", "rm -rf /")]),
            format!("{}and more", call("click", &[("coordinate", "[5, 5]")])),
        ] {
            assert_eq!(Action::parse_with_region(&bad), None, "{bad:?}");
        }
    }

    #[test]
    fn region_calls_parse_and_resolve() {
        let regions = vec![Some(Rect::FULL), None, Some(Rect { box_1000: [266, 176, 716, 617] })];
        // Both parameter orders work.
        let a = Action::Click((955, 160)).call_in(Some(2));
        assert_eq!(Action::parse_with_region(&a), Some((Action::Click((955, 160)), 2)));
        let a0 = Action::Click((100, 200)).call_in(Some(0));
        assert_eq!(Action::parse_with_region(&a0), Some((Action::Click((100, 200)), 0)));
        let rev = "<function=click>\n<parameter=coordinate>\n[955, 160]\n</parameter>\n<parameter=region>\n2\n</parameter>\n</function>";
        assert_eq!(Action::parse_with_region(rev), Some((Action::Click((955, 160)), 2)));
        // Resolve maps to full screen, rejects superseded (None) and out-of-range regions.
        let (act, r) = Action::parse_with_region(&a).unwrap();
        assert_eq!(act.resolve(r, &regions), Some(Action::Click((696, 247))));
        assert_eq!(act.resolve(0, &regions), Some(Action::Click((955, 160))));
        assert_eq!(act.resolve(1, &regions), None);
        assert_eq!(act.resolve(9, &regions), None);
    }
}
