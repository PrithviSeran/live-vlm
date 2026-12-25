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
    /// Hold one or more keys down together for `duration_ms` (50..=3000 ms), e.g. game movement `["w", "d"]`.
    HoldKey(Vec<String>, u32),
    /// Non-blocking held-key state: sets the exact keys currently held down (`[]` releases all held keys).
    SetKeys(Vec<String>),
}

/// What one parameter of a tool holds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
    /// A position, written `[x, y]`.
    Point,
    /// A scroll direction, `"down"` or `"up"`.
    Direction,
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
            Kind::Direction => r#"{"type": "string", "enum": ["down", "up"], "description": "Scroll direction: \"down\" toward the bottom of the page, \"up\" toward the top"}"#,
            Kind::Whole => r#"{"type": "integer", "description": "Positive number of scroll steps (e.g. 5)"}"#,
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
    Tool { name: "scroll", about: "Scroll at a position on the screen in the given direction (\"down\" or \"up\") by a positive amount.", params: &[("coordinate", Kind::Point), ("direction", Kind::Direction), ("amount", Kind::Whole)], uses_region: true },
    Tool { name: "type", about: "Type text with the keyboard into the currently focused field on screen (never use this to reply to the user).", params: &[("text", Kind::Text)], uses_region: false },
    Tool { name: "key", about: "Press a key, or several keys held together such as cmd and s.", params: &[("keys", Kind::Keys)], uses_region: false },
];

/// Parses a coordinate pair in `[x, y]`, `(x, y)`, or bare `x, y` form with both integers in `0..=1000`.
fn parse_point(raw: &str) -> Option<Point> {
    let s = raw.trim();
    if let Ok([x, y]) = serde_json::from_str::<[i32; 2]>(s) {
        return ((0..=1000).contains(&x) && (0..=1000).contains(&y)).then_some((x as u16, y as u16));
    }
    // Accept `(x, y)` or bare `x, y` (models occasionally drop square brackets on second coordinate params).
    let inner = s.strip_prefix('(').and_then(|t| t.strip_suffix(')')).unwrap_or(s);
    let mut parts = inner.split(',');
    let (a, b) = (parts.next()?, parts.next()?);
    if parts.next().is_some() {
        return None;
    }
    let (x, y) = (a.trim().parse::<i32>().ok()?, b.trim().parse::<i32>().ok()?);
    ((0..=1000).contains(&x) && (0..=1000).contains(&y)).then_some((x as u16, y as u16))
}

impl Action {
    /// Reads one finished call: everything between `<tool_call>` and `</tool_call>`. Rejects calls with a non-zero
    /// `region` parameter; use [`Action::parse_with_region`] + [`Action::resolve`] when region crops are active.
    pub fn parse(call: &str) -> Option<Action> {
        Self::parse_with_region(call).and_then(|(action, region)| (region == 0).then_some(action))
    }

    /// Reads one finished call, returning `(action, region_id)` where `region_id` defaults to `0` (full screen).
    /// Accepts parameters in any order and rejects unknown, duplicate, or out-of-range values.
    pub fn parse_with_region(call: &str) -> Option<(Action, usize)> {
        Self::parse_with_region_err(call).ok()
    }

    /// Same as [`Action::parse_with_region`], returning a concise human/model-readable error reason on failure.
    pub fn parse_with_region_err(call: &str) -> Result<(Action, usize), String> {
        let rest = call
            .trim_matches(['\r', '\n', ' '])
            .strip_prefix("<function=")
            .ok_or_else(|| "expected <function=name> XML format".to_string())?;
        let (name, rest) = rest.split_once(">\n").ok_or_else(|| "malformed <function=...> header".to_string())?;
        let mut rest = rest.strip_suffix("</function>").ok_or_else(|| "missing </function> closing tag".to_string())?;
        let lookup_name = if name == "hold_key" || name == "set_keys" { "key" } else { name };
        let tool = TOOLS.iter().find(|t| t.name == lookup_name).ok_or_else(|| format!("unknown function {name:?}"))?;
        let mut seen: HashMap<&str, &str> = HashMap::new();
        while !rest.is_empty() {
            let after_open = rest.strip_prefix("<parameter=").ok_or_else(|| "malformed <parameter=...> block".to_string())?;
            let (key, after_key) = after_open.split_once(">\n").ok_or_else(|| "malformed <parameter=...> header".to_string())?;
            let (value, after_close) = after_key.split_once("\n</parameter>\n").ok_or_else(|| format!("missing </parameter> for {key:?}"))?;
            if seen.insert(key, value).is_some() {
                return Err(format!("duplicate parameter {key:?}"));
            }
            rest = after_close;
        }
        let region = match seen.remove("region") {
            Some(v) if tool.uses_region => v.trim().parse::<usize>().map_err(|_| format!("invalid region {:?}: expected non-negative integer", v.trim()))?,
            Some(_) => return Err(format!("function {name:?} does not accept a region parameter")),
            None => 0,
        };
        let point = |key: &str, raw: &str| {
            parse_point(raw).ok_or_else(|| format!("invalid {key}: expected [x, y] integers in 0..=1000, got {:?}", raw.trim()))
        };
        let keys = |raw: &str| -> Result<Vec<String>, String> {
            let parsed = serde_json::from_str::<Vec<String>>(raw.trim()).map_err(|_| format!("invalid keys: expected JSON array like [\"cmd\", \"s\"], got {:?}", raw.trim()))?;
            let keys: Vec<String> = parsed.iter().map(|k| k.trim().to_lowercase()).collect();
            if keys.is_empty() || keys.iter().any(|k| k.is_empty()) {
                return Err("keys must be a non-empty array of key names".into());
            }
            Ok(keys)
        };
        if name == "scroll" {
            let coord_raw = seen.remove("coordinate").ok_or_else(|| "missing parameter \"coordinate\"".to_string())?;
            let amount_raw = seen.remove("amount").ok_or_else(|| "missing parameter \"amount\"".to_string())?;
            let dir_raw = seen.remove("direction");
            if let Some(extra) = seen.keys().next() {
                return Err(format!("unknown parameter {extra:?} for scroll"));
            }
            let pt = point("coordinate", coord_raw)?;
            let raw_n = amount_raw.trim().parse::<i32>().map_err(|_| format!("invalid amount: expected non-zero integer, got {:?}", amount_raw.trim()))?;
            if raw_n == 0 {
                return Err("scroll amount must be non-zero".into());
            }
            let signed = match dir_raw {
                Some(d) => match d.trim().trim_matches('"').to_ascii_lowercase().as_str() {
                    "down" => raw_n.saturating_abs(),
                    "up" => -raw_n.saturating_abs(),
                    other => return Err(format!("invalid direction {other:?}: expected \"down\" or \"up\"")),
                },
                // Backwards-compatible fallback if a caller omits direction and passes signed amount.
                None => raw_n,
            };
            return Ok((Action::Scroll(pt, signed), region));
        }
        if name == "set_keys" {
            let keys_raw = seen.remove("keys").ok_or_else(|| "missing parameter \"keys\"".to_string())?;
            if let Some(extra) = seen.keys().next() {
                return Err(format!("unknown parameter {extra:?} for set_keys"));
            }
            let parsed = serde_json::from_str::<Vec<String>>(keys_raw.trim())
                .map_err(|_| format!("invalid keys: expected JSON array like [\"w\", \"d\"] or [], got {:?}", keys_raw.trim()))?;
            let mut dedup: Vec<String> = Vec::with_capacity(parsed.len());
            for k in parsed {
                let norm = k.trim().to_lowercase();
                if norm.is_empty() {
                    return Err("set_keys entries must be non-empty key names".into());
                }
                if !dedup.contains(&norm) {
                    dedup.push(norm);
                }
            }
            return Ok((Action::SetKeys(dedup), region));
        }
        if name == "key" || name == "hold_key" {
            let keys_raw = seen.remove("keys").ok_or_else(|| "missing parameter \"keys\"".to_string())?;
            let dur_raw = seen.remove("duration_ms").or_else(|| seen.remove("hold_ms"));
            if let Some(extra) = seen.keys().next() {
                return Err(format!("unknown parameter {extra:?} for {name}"));
            }
            let parsed_keys = keys(keys_raw)?;
            if let Some(d_str) = dur_raw {
                let ms = d_str
                    .trim()
                    .parse::<i64>()
                    .map_err(|_| format!("invalid duration_ms: expected integer milliseconds, got {:?}", d_str.trim()))?;
                if ms <= 0 {
                    return Err("duration_ms must be positive".into());
                }
                let clamped = ms.clamp(50, 3000) as u32;
                return Ok((Action::HoldKey(parsed_keys, clamped), region));
            }
            if name == "hold_key" {
                return Ok((Action::HoldKey(parsed_keys, 400), region));
            }
            return Ok((Action::Key(parsed_keys), region));
        }
        // Models occasionally emit a redundant `coordinate` alongside `start_coordinate` + `end_coordinate` on drag.
        if name == "drag" && seen.contains_key("start_coordinate") && seen.contains_key("end_coordinate") {
            seen.remove("coordinate");
        }
        if seen.len() != tool.params.len() {
            let expected: Vec<&str> = tool.params.iter().map(|(k, _)| *k).collect();
            return Err(format!("expected parameters {expected:?} for {name}"));
        }
        let mut values = Vec::with_capacity(tool.params.len());
        for &(key, _) in tool.params {
            let v = seen.get(key).ok_or_else(|| format!("missing parameter {key:?} for {name}"))?;
            values.push(*v);
        }
        let action = match name {
            "click" => Action::Click(point("coordinate", values[0])?),
            "double_click" => Action::Double(point("coordinate", values[0])?),
            "right_click" => Action::Right(point("coordinate", values[0])?),
            "drag" => {
                let (a, b) = (point("start_coordinate", values[0])?, point("end_coordinate", values[1])?);
                if a == b {
                    return Err("drag start_coordinate and end_coordinate must be different; use click to click in place".into());
                }
                Action::Drag(a, b)
            }
            "type" => {
                if values[0].is_empty() {
                    return Err("type text must not be empty".into());
                }
                Action::Type(values[0].into())
            }
            "key" => Action::Key(keys(values[0])?),
            _ => return Err(format!("unknown function {name:?}")),
        };
        Ok((action, region))
    }

    /// Maps crop-local coordinates in `region` onto full-screen `0..=1000` coordinates using the session's active
    /// region table. Returns `None` if `region` is out of range or superseded by a later full-screen refresh.
    pub fn resolve(&self, region: usize, regions: &[Option<Rect>]) -> Option<Action> {
        self.resolve_err(region, regions).ok()
    }

    /// Same as [`Action::resolve`], returning a concise error reason when `region` is stale or out of range.
    pub fn resolve_err(&self, region: usize, regions: &[Option<Rect>]) -> Result<Action, String> {
        self.resolve_err_with_prev(region, regions, None)
    }

    /// Resolves crop-local coordinates while guarding against `RegionsLocal` double-mapping mistakes
    /// (passing full-screen coordinates alongside a small edge crop `region = N`, which collapses clicks
    /// onto the screen bezel).
    pub fn resolve_err_with_prev(
        &self,
        region: usize,
        regions: &[Option<Rect>],
        prev_click: Option<Point>,
    ) -> Result<Action, String> {
        if region == 0 {
            return Ok(self.clone());
        }
        let rect = match regions.get(region) {
            Some(Some(r)) => *r,
            Some(None) => return Err(format!("region {region} was superseded by a newer Full screen; use region 0 or a newer region")),
            None => return Err(format!("region {region} does not exist; use region 0 for full screen")),
        };
        let [x0, y0, x1, y1] = rect.box_1000;
        let small_crop = (x1.saturating_sub(x0) <= 500) || (y1.saturating_sub(y0) <= 500);
        let check_double_map = |p: Point| -> Result<Point, String> {
            let mapped = rect.map(p);
            if small_crop && p.0 >= x0 && p.0 <= x1 && p.1 >= y0 && p.1 <= y1 {
                let collapsed_to_bezel = (mapped.0 >= 992 && p.0 < 992)
                    || (mapped.0 <= 8 && p.0 > 8)
                    || (mapped.1 <= 12 && p.1 > 12)
                    || (mapped.1 >= 992 && p.1 < 992);
                let matches_prev_global = prev_click.is_some_and(|prev| {
                    prev.0.abs_diff(p.0) <= 25 && prev.1.abs_diff(p.1) <= 25
                });
                if collapsed_to_bezel || matches_prev_global {
                    return Err(format!(
                        "coordinate [{}, {}] looks like full-screen coordinates inside region {region} [{x0}, {y0}, {x1}, {y1}], which would double-map to [{}, {}]; pass region 0 for full-screen coordinates, or 0..1000 coordinates relative to region {region}",
                        p.0, p.1, mapped.0, mapped.1
                    ));
                }
            }
            Ok(mapped)
        };
        Ok(match self {
            Action::Click(p) => Action::Click(check_double_map(*p)?),
            Action::Double(p) => Action::Double(check_double_map(*p)?),
            Action::Right(p) => Action::Right(check_double_map(*p)?),
            Action::Drag(a, b) => Action::Drag(rect.map(*a), rect.map(*b)),
            Action::Scroll(p, n) => Action::Scroll(rect.map(*p), *n),
            Action::Type(_) | Action::Key(_) | Action::HoldKey(..) | Action::SetKeys(_) => {
                return Err("type, key, and set_keys do not take a region parameter".into());
            }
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
            Action::Scroll(p, n) => ("scroll", vec![point(p), if *n >= 0 { "down" } else { "up" }.into(), n.saturating_abs().to_string()]),
            Action::Type(text) => ("type", vec![text.clone()]),
            Action::Key(keys) => ("key", vec![list(keys)]),
            Action::HoldKey(keys, ms) => {
                return format!(
                    "\n<function=key>\n<parameter=keys>\n{}\n</parameter>\n<parameter=duration_ms>\n{ms}\n</parameter>\n</function>\n",
                    list(keys)
                );
            }
            Action::SetKeys(keys) => {
                return format!("\n<function=set_keys>\n<parameter=keys>\n{}\n</parameter>\n</function>\n", list(keys));
            }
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
            Action::HoldKey(keys, ms) => format!("hold key {} for {ms}ms", keys.join("+")),
            Action::SetKeys(keys) => {
                if keys.is_empty() {
                    "release all keys".into()
                } else {
                    format!("set keys {}", keys.join("+"))
                }
            }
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
    /// For a drag, only the grab point `a` must stay intact; background pixels changing at the drop point `b`
    /// (such as a terminal or clock) should not cancel moving a window there.
    pub fn targets(&self) -> Vec<Point> {
        match *self {
            Action::Click(p) | Action::Double(p) | Action::Right(p) => vec![p],
            Action::Drag(a, _) => vec![a],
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
        // Bracketless or parenthesized coordinates (observed on drag end_coordinate in live traces).
        assert_eq!(
            Action::parse("<function=drag>\n<parameter=start_coordinate>\n[920, 42]\n</parameter>\n<parameter=end_coordinate>\n500, 400\n</parameter>\n</function>"),
            Some(Action::Drag((920, 42), (500, 400)))
        );
        // Redundant `coordinate` alongside start_coordinate + end_coordinate on drag is tolerated.
        assert_eq!(
            Action::parse("<function=drag>\n<parameter=coordinate>\n[966, 65]\n</parameter>\n<parameter=start_coordinate>\n[966, 65]\n</parameter>\n<parameter=end_coordinate>\n[250, 400]\n</parameter>\n</function>"),
            Some(Action::Drag((966, 65), (250, 400)))
        );
        assert_eq!(Action::parse("<function=click>\n<parameter=coordinate>\n(520, 310)\n</parameter>\n</function>"), Some(Action::Click((520, 310))));
        // Explicit scroll direction wins even if the model passes a negative amount; legacy 2-param scroll still parses.
        assert_eq!(
            Action::parse("<function=scroll>\n<parameter=coordinate>\n[500, 500]\n</parameter>\n<parameter=direction>\ndown\n</parameter>\n<parameter=amount>\n-5\n</parameter>\n</function>"),
            Some(Action::Scroll((500, 500), 5))
        );
        assert_eq!(
            Action::parse("<function=scroll>\n<parameter=coordinate>\n[500, 500]\n</parameter>\n<parameter=direction>\nup\n</parameter>\n<parameter=amount>\n5\n</parameter>\n</function>"),
            Some(Action::Scroll((500, 500), -5))
        );
        assert_eq!(
            Action::parse("<function=scroll>\n<parameter=coordinate>\n[500, 500]\n</parameter>\n<parameter=amount>\n-3\n</parameter>\n</function>"),
            Some(Action::Scroll((500, 500), -3))
        );
        assert_eq!(Action::Key(vec!["cmd".into(), "s".into()]).call(), "\n<function=key>\n<parameter=keys>\n[\"cmd\", \"s\"]\n</parameter>\n</function>\n");
        assert_eq!(Action::Key(vec!["cmd".into(), "s".into()]).short(), "key cmd+s");
        assert_eq!(Action::Drag((800, 155), (300, 155)).targets(), vec![(800, 155)]);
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
            call("click", &[("coordinate", "foo, bar")]),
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
            call("drag", &[("start_coordinate", "[350, 113]"), ("end_coordinate", "[350, 113]")]),
            call("scroll", &[("coordinate", "[5, 5]"), ("amount", "0")]),
            call("scroll", &[("coordinate", "[5, 5]"), ("direction", "left"), ("amount", "5")]),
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
        // Descriptive error mentions the failing parameter.
        let err = Action::parse_with_region_err(&call("click", &[("coordinate", "[5, 2000]")])).unwrap_err();
        assert!(err.contains("coordinate"), "{err}");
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

        // Double-mapping guard catches full-screen coords [984, 65] passed with edge crop [800, 0, 1000, 130]
        // (which would otherwise collapse onto [997, 8] in the top-right bezel), while allowing local [500, 500].
        let edge = vec![Some(Rect::FULL), Some(Rect { box_1000: [800, 0, 1000, 130] })];
        let err = Action::Click((984, 65)).resolve_err_with_prev(1, &edge, Some((979, 65))).unwrap_err();
        assert!(err.contains("pass region 0"), "{err}");
        assert_eq!(Action::Click((500, 500)).resolve_err_with_prev(1, &edge, Some((979, 65))), Ok(Action::Click((900, 65))));
    }

    #[test]
    fn hold_key_parses_and_clamps_duration() {
        let h = Action::HoldKey(vec!["w".into(), "d".into()], 500);
        assert_eq!(Action::parse(&h.call()), Some(h.clone()));
        assert_eq!(h.short(), "hold key w+d for 500ms");
        let hi = "<function=key>\n<parameter=keys>\n[\"D\"]\n</parameter>\n<parameter=duration_ms>\n9000\n</parameter>\n</function>";
        assert_eq!(Action::parse(hi), Some(Action::HoldKey(vec!["d".into()], 3000)));
        let alias = "<function=hold_key>\n<parameter=keys>\n[\"arrowright\"]\n</parameter>\n<parameter=duration_ms>\n250\n</parameter>\n</function>";
        assert_eq!(Action::parse(alias), Some(Action::HoldKey(vec!["arrowright".into()], 250)));
    }

    #[test]
    fn set_keys_parses_nonblocking_state_and_empty_release() {
        let move_right = Action::SetKeys(vec!["w".into(), "d".into()]);
        assert_eq!(Action::parse(&move_right.call()), Some(move_right.clone()));
        assert_eq!(move_right.short(), "set keys w+d");

        let release = Action::SetKeys(vec![]);
        assert_eq!(Action::parse(&release.call()), Some(release.clone()));
        assert_eq!(release.short(), "release all keys");

        let dup = "<function=set_keys>\n<parameter=keys>\n[\"D\", \"w\", \"d\"]\n</parameter>\n</function>";
        assert_eq!(Action::parse(dup), Some(Action::SetKeys(vec!["d".into(), "w".into()])));

        let bad_empty = "<function=set_keys>\n<parameter=keys>\n[\"\"]\n</parameter>\n</function>";
        assert_eq!(Action::parse(bad_empty), None);
        let bad_region = "<function=set_keys>\n<parameter=region>\n1\n</parameter>\n<parameter=keys>\n[\"d\"]\n</parameter>\n</function>";
        assert_eq!(Action::parse_with_region(bad_region), None);
    }
}
