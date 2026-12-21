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

use serde::{Deserialize, Serialize};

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
}

pub const TOOLS: [Tool; 7] = [
    Tool { name: "click", about: "Click at a position on the screen.", params: &[("coordinate", Kind::Point)] },
    Tool { name: "double_click", about: "Double-click at a position on the screen.", params: &[("coordinate", Kind::Point)] },
    Tool { name: "right_click", about: "Right-click at a position on the screen.", params: &[("coordinate", Kind::Point)] },
    Tool { name: "drag", about: "Press at one position, move to another and release.", params: &[("start_coordinate", Kind::Point), ("end_coordinate", Kind::Point)] },
    Tool { name: "scroll", about: "Scroll at a position on the screen. A positive amount scrolls down, a negative one up.", params: &[("coordinate", Kind::Point), ("amount", Kind::Whole)] },
    Tool { name: "type", about: "Type text with the keyboard, where the cursor is.", params: &[("text", Kind::Text)] },
    Tool { name: "key", about: "Press a key, or several keys held together such as cmd and s.", params: &[("keys", Kind::Keys)] },
];

impl Action {
    /// Reads one finished call: everything between `<tool_call>` and `</tool_call>`. Anything not exactly right is
    /// refused: a guess would be a wrong click.
    pub fn parse(call: &str) -> Option<Action> {
        let rest = call.trim_matches(['\r', '\n', ' ']).strip_prefix("<function=")?;
        let (name, rest) = rest.split_once(">\n")?;
        let mut rest = rest.strip_suffix("</function>")?;
        let wanted = TOOLS.iter().find(|t| t.name == name)?.params;
        let mut values = vec![];
        for &(key, _) in wanted {
            rest = rest.strip_prefix("<parameter=")?.strip_prefix(key)?.strip_prefix(">\n")?;
            let (value, after) = rest.split_once("\n</parameter>\n")?;
            values.push(value);
            rest = after;
        }
        if !rest.is_empty() {
            return None;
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
        match name {
            "click" => point(0).map(Action::Click),
            "double_click" => point(0).map(Action::Double),
            "right_click" => point(0).map(Action::Right),
            "drag" => Some(Action::Drag(point(0)?, point(1)?)),
            "scroll" => Some(Action::Scroll(point(0)?, number(1).filter(|n| *n != 0)?)),
            "type" if !values[0].is_empty() => Some(Action::Type(values[0].into())),
            "key" => keys(0).map(Action::Key),
            _ => None,
        }
    }

    /// The call as the model writes it, without the markers round it.
    pub fn call(&self) -> String {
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
        let keys = TOOLS.iter().find(|t| t.name == name).expect("every action has a tool").params;
        let parameters: String = keys.iter().zip(values).map(|((key, _), value)| format!("<parameter={key}>\n{value}\n</parameter>\n")).collect();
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
        let call = self.call();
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
            assert_eq!(Action::parse(&bad), None, "{bad:?}");
        }
    }
}
