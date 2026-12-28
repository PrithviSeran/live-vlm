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
pub type Box1000 = [u16; 4];

/// Fast-path on-screen drawing/annotation/text primitive in normalized `0..=1000` screen coordinates.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CanvasDraw {
    pub shape: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coordinate: Option<Point>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to: Option<Point>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub r#box: Option<Box1000>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub points: Option<Vec<Point>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bg: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stroke: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dash: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opacity: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub font_size: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttl_ms: Option<u32>,
}

/// Malleable HTML/CSS/SVG/Canvas/WebGL/JS operation executed inside the live on-screen canvas runtime.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanvasOp {
    pub action: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub r#box: Option<Box1000>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub html: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub css: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub js: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interactive: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draggable: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frameless: Option<bool>,
}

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
    /// Pause briefly (`300..=5000` ms) for a loading page, search, or animation without touching OS input or canvas.
    Wait(u32),
    /// Inspect a rectangular screen area (`[x0, y0, x1, y1]` in `0..=1000`) at magnified resolution before acting.
    Zoom(Box1000),
    /// Fast-path vector annotation / text overlay primitive on the transparent on-screen canvas.
    CanvasDraw(CanvasDraw),
    /// Malleable interactive HTML/CSS/SVG/Canvas/WebGL/JS surface operation on the on-screen canvas.
    Canvas(CanvasOp),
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

/// Parses a `[x0, y0, x1, y1]` normalized bounding box with `0 <= x0 < x1 <= 1000` and `0 <= y0 < y1 <= 1000`.
fn parse_box(raw: &str) -> Option<Box1000> {
    let s = raw.trim();
    let arr = if let Ok(v) = serde_json::from_str::<[i32; 4]>(s) {
        v
    } else {
        let inner = s.strip_prefix('(').and_then(|t| t.strip_suffix(')')).unwrap_or(s);
        let nums: Vec<i32> = inner.split(',').map(|p| p.trim().parse::<i32>().ok()).collect::<Option<_>>()?;
        if nums.len() != 4 {
            return None;
        }
        [nums[0], nums[1], nums[2], nums[3]]
    };
    if arr.iter().all(|&v| (0..=1000).contains(&v)) && arr[0] < arr[2] && arr[1] < arr[3] {
        Some([arr[0] as u16, arr[1] as u16, arr[2] as u16, arr[3] as u16])
    } else {
        None
    }
}

/// Parses a JSON array of `[x, y]` integer points in `0..=1000`.
fn parse_points(raw: &str) -> Option<Vec<Point>> {
    let arr = serde_json::from_str::<Vec<[i32; 2]>>(raw.trim()).ok()?;
    let mut out = Vec::with_capacity(arr.len());
    for [x, y] in arr {
        if !(0..=1000).contains(&x) || !(0..=1000).contains(&y) {
            return None;
        }
        out.push((x as u16, y as u16));
    }
    Some(out)
}

fn parse_bool(raw: &str) -> Option<bool> {
    match raw.trim().trim_matches('"').to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" => Some(true),
        "false" | "0" | "no" => Some(false),
        _ => None,
    }
}

fn unquote(raw: &str) -> String {
    let s = raw.trim();
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        serde_json::from_str::<String>(s).unwrap_or_else(|_| s[1..s.len() - 1].to_string())
    } else {
        s.to_string()
    }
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
        let is_canvas = name == "canvas_draw" || name == "canvas";
        let is_zoom = name == "zoom";
        let lookup_name = if name == "hold_key" || name == "set_keys" || name == "wait" { "key" } else { name };
        let tool = if is_canvas || is_zoom {
            None
        } else {
            Some(TOOLS.iter().find(|t| t.name == lookup_name).ok_or_else(|| format!("unknown function {name:?}"))?)
        };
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
        let accepts_region = is_canvas || is_zoom || tool.is_some_and(|t| t.uses_region);
        let region = match seen.remove("region") {
            Some(v) if accepts_region => v.trim().parse::<usize>().map_err(|_| format!("invalid region {:?}: expected non-negative integer", v.trim()))?,
            Some(_) => return Err(format!("function {name:?} does not accept a region parameter")),
            None => 0,
        };
        let point = |key: &str, raw: &str| {
            parse_point(raw).ok_or_else(|| format!("invalid {key}: expected [x, y] integers in 0..=1000, got {:?}", raw.trim()))
        };
        if name == "canvas_draw" {
            let shape_raw = seen.remove("shape").ok_or_else(|| "missing parameter \"shape\" for canvas_draw".to_string())?;
            let shape = unquote(shape_raw).to_ascii_lowercase();
            let valid_shape = matches!(
                shape.as_str(),
                "circle" | "ellipse" | "box" | "polygon" | "arrow" | "line" | "path" | "text" | "spotlight" | "remove" | "clear"
            );
            if !valid_shape {
                return Err(format!(
                    "invalid shape {shape:?}: expected circle, ellipse, box, polygon, arrow, line, path, text, spotlight, remove, or clear"
                ));
            }
            let id = seen.remove("id").map(unquote).filter(|s| !s.is_empty());
            let coord_raw = seen.remove("coordinate").or_else(|| seen.remove("start_coordinate"));
            let to_raw = seen.remove("to").or_else(|| seen.remove("end_coordinate"));
            let box_raw = seen.remove("box");
            let points_raw = seen.remove("points");
            let text = seen.remove("text").or_else(|| seen.remove("label")).map(|s| s.to_string()).filter(|s| !s.is_empty());
            let color = seen.remove("color").map(unquote).filter(|s| !s.is_empty());
            let bg = seen
                .remove("bg")
                .or_else(|| seen.remove("background"))
                .or_else(|| seen.remove("fill"))
                .map(unquote)
                .filter(|s| !s.is_empty());
            let size_raw = seen.remove("size");
            let radius_raw = seen.remove("radius").or_else(|| if shape == "circle" { size_raw } else { None });
            let font_size_raw = seen.remove("font_size").or_else(|| if shape == "text" { size_raw } else { None });
            let stroke_raw = seen.remove("stroke");
            let dash = seen
                .remove("dash")
                .or_else(|| seen.remove("dasharray"))
                .or_else(|| seen.remove("line_style"))
                .map(unquote)
                .filter(|s| !s.is_empty());
            let opacity_raw = seen.remove("opacity");
            let ttl_raw = seen.remove("ttl_ms");
            if let Some(extra) = seen.keys().next() {
                return Err(format!("unknown parameter {extra:?} for canvas_draw"));
            }
            let mut coordinate = coord_raw.map(|r| point("coordinate", r)).transpose()?;
            let to = to_raw.map(|r| point("to", r)).transpose()?;
            let r#box = box_raw
                .map(|r| parse_box(r).ok_or_else(|| format!("invalid box: expected [x0, y0, x1, y1] with x0<x1 and y0<y1 in 0..=1000, got {:?}", r.trim())))
                .transpose()?;
            let points = points_raw
                .map(|r| parse_points(r).ok_or_else(|| format!("invalid points: expected JSON array of [x, y] in 0..=1000, got {:?}", r.trim())))
                .transpose()?;
            let radius = radius_raw
                .map(|r| {
                    r.trim()
                        .parse::<i32>()
                        .ok()
                        .filter(|&v| v > 0)
                        .map(|v| v.clamp(2, 500) as u16)
                        .ok_or_else(|| format!("invalid radius: expected positive integer, got {:?}", r.trim()))
                })
                .transpose()?;
            let stroke = stroke_raw
                .map(|r| {
                    r.trim()
                        .parse::<i32>()
                        .ok()
                        .filter(|&v| v >= 0)
                        .map(|v| v.clamp(0, 24) as u16)
                        .ok_or_else(|| format!("invalid stroke: expected non-negative integer, got {:?}", r.trim()))
                })
                .transpose()?;
            let opacity = opacity_raw
                .map(|r| {
                    r.trim()
                        .parse::<f32>()
                        .ok()
                        .filter(|v| v.is_finite() && *v > 0.0)
                        .map(|v| v.clamp(0.05, 1.0))
                        .ok_or_else(|| format!("invalid opacity: expected float in 0.05..=1.0, got {:?}", r.trim()))
                })
                .transpose()?;
            let font_size = font_size_raw
                .map(|r| {
                    r.trim()
                        .parse::<i32>()
                        .ok()
                        .filter(|&v| v > 0)
                        .map(|v| v.clamp(10, 96) as u16)
                        .ok_or_else(|| format!("invalid font_size: expected positive integer, got {:?}", r.trim()))
                })
                .transpose()?;
            let ttl_ms = ttl_raw
                .map(|r| {
                    r.trim()
                        .parse::<i64>()
                        .ok()
                        .filter(|&v| v > 0)
                        .map(|v| v.clamp(200, 600_000) as u32)
                        .ok_or_else(|| format!("invalid ttl_ms: expected positive integer milliseconds, got {:?}", r.trim()))
                })
                .transpose()?;
            match shape.as_str() {
                "circle" if coordinate.is_none() => return Err("canvas_draw circle requires parameter \"coordinate\"".into()),
                "box" | "ellipse" | "spotlight" if r#box.is_none() => return Err(format!("canvas_draw {shape} requires parameter \"box\"")),
                "arrow" | "line" if coordinate.is_none() || to.is_none() => {
                    return Err(format!("canvas_draw {shape} requires parameters \"coordinate\" and \"to\""));
                }
                "path" if points.as_ref().is_none_or(|p| p.len() < 2) => {
                    return Err("canvas_draw path requires parameter \"points\" with at least 2 [x, y] pairs".into());
                }
                "polygon" if points.as_ref().is_none_or(|p| p.len() < 3) => {
                    return Err("canvas_draw polygon requires parameter \"points\" with at least 3 [x, y] pairs".into());
                }
                "text" => {
                    if text.is_none() {
                        return Err("canvas_draw text requires non-empty parameter \"text\"".into());
                    }
                    if coordinate.is_none() && r#box.is_none() {
                        coordinate = Some((500, 80));
                    }
                }
                "remove" if id.is_none() => return Err("canvas_draw remove requires parameter \"id\"".into()),
                _ => {}
            }
            return Ok((
                Action::CanvasDraw(CanvasDraw {
                    shape,
                    id,
                    coordinate,
                    to,
                    r#box,
                    points,
                    text,
                    color,
                    bg,
                    radius,
                    stroke,
                    dash,
                    opacity,
                    font_size,
                    ttl_ms,
                }),
                region,
            ));
        }
        if name == "canvas" {
            let act_raw = seen.remove("action").or_else(|| seen.remove("op")).ok_or_else(|| "missing parameter \"action\" for canvas".to_string())?;
            let action = unquote(act_raw).to_ascii_lowercase();
            let valid_act = matches!(action.as_str(), "mount" | "patch" | "eval" | "backdrop" | "remove" | "clear");
            if !valid_act {
                return Err(format!("invalid canvas action {action:?}: expected mount, patch, eval, backdrop, remove, or clear"));
            }
            let id = seen.remove("id").map(unquote).filter(|s| !s.is_empty());
            let box_raw = seen.remove("box");
            let title = seen.remove("title").map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
            let html = seen.remove("html").map(|s| s.to_string()).filter(|s| !s.is_empty());
            let css = seen.remove("css").or_else(|| if action == "backdrop" { seen.remove("bg").or_else(|| seen.remove("color")) } else { None }).map(|s| s.to_string()).filter(|s| !s.is_empty());
            let js = seen.remove("js").map(|s| s.to_string()).filter(|s| !s.is_empty());
            let interactive = seen
                .remove("interactive")
                .map(|r| parse_bool(r).ok_or_else(|| format!("invalid interactive: expected true or false, got {:?}", r.trim())))
                .transpose()?;
            let draggable = seen
                .remove("draggable")
                .map(|r| parse_bool(r).ok_or_else(|| format!("invalid draggable: expected true or false, got {:?}", r.trim())))
                .transpose()?;
            let frameless = seen
                .remove("frameless")
                .or_else(|| seen.remove("transparent"))
                .map(|r| parse_bool(r).ok_or_else(|| format!("invalid frameless: expected true or false, got {:?}", r.trim())))
                .transpose()?;
            if let Some(extra) = seen.keys().next() {
                return Err(format!("unknown parameter {extra:?} for canvas"));
            }
            let r#box = box_raw
                .map(|r| parse_box(r).ok_or_else(|| format!("invalid box: expected [x0, y0, x1, y1] with x0<x1 and y0<y1 in 0..=1000, got {:?}", r.trim())))
                .transpose()?;
            match action.as_str() {
                "mount" if html.is_none() && js.is_none() && css.is_none() => {
                    return Err("canvas mount requires at least one of \"html\", \"css\", or \"js\"".into());
                }
                "patch" if html.is_none() && css.is_none() && js.is_none() && r#box.is_none() && title.is_none() && interactive.is_none() && draggable.is_none() && frameless.is_none() => {
                    return Err("canvas patch requires at least one field to update".into());
                }
                "eval" if js.is_none() => return Err("canvas eval requires non-empty parameter \"js\"".into()),
                "backdrop" if css.is_none() => return Err("canvas backdrop requires parameter \"css\" (e.g. \"rgba(10,14,26,0.75)\" or \"none\")".into()),
                _ => {}
            }
            return Ok((
                Action::Canvas(CanvasOp {
                    action,
                    id,
                    r#box,
                    title,
                    html,
                    css,
                    js,
                    interactive,
                    draggable,
                    frameless,
                }),
                region,
            ));
        }
        if name == "zoom" {
            let box_raw = seen.remove("box").ok_or_else(|| "missing parameter \"box\" for zoom".to_string())?;
            if let Some(extra) = seen.keys().next() {
                return Err(format!("unknown parameter {extra:?} for zoom"));
            }
            let b = parse_box(box_raw).ok_or_else(|| {
                format!("invalid box: expected [x0, y0, x1, y1] with x0<x1 and y0<y1 in 0..=1000, got {:?}", box_raw.trim())
            })?;
            return Ok((Action::Zoom(b), region));
        }
        let tool = tool.expect("non-canvas/zoom tool verified above");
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
        if name == "wait" {
            let dur_raw = seen.remove("duration_ms").or_else(|| seen.remove("ms"));
            if let Some(extra) = seen.keys().next() {
                return Err(format!("unknown parameter {extra:?} for wait"));
            }
            let ms = match dur_raw {
                Some(raw) => {
                    let parsed = raw
                        .trim()
                        .parse::<i64>()
                        .map_err(|_| format!("invalid duration_ms: expected integer milliseconds, got {:?}", raw.trim()))?;
                    if parsed <= 0 {
                        return Err("duration_ms must be positive".into());
                    }
                    parsed.clamp(300, 5000) as u32
                }
                None => 1500,
            };
            return Ok((Action::Wait(ms), region));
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
            if !rect.zoomed && small_crop && p.0 >= x0 && p.0 <= x1 && p.1 >= y0 && p.1 <= y1 {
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
            Action::CanvasDraw(d) => {
                let mut mapped = d.clone();
                mapped.coordinate = d.coordinate.map(|p| rect.map(p));
                mapped.to = d.to.map(|p| rect.map(p));
                mapped.r#box = d.r#box.map(|[a, b, c, e]| {
                    let p0 = rect.map((a, b));
                    let p1 = rect.map((c, e));
                    [p0.0, p0.1, p1.0.max(p0.0.saturating_add(1)), p1.1.max(p0.1.saturating_add(1))]
                });
                mapped.points = d.points.as_ref().map(|pts| pts.iter().map(|&p| rect.map(p)).collect());
                if let Some(r) = d.radius {
                    let span = x1.saturating_sub(x0).max(1) as u32;
                    mapped.radius = Some(((r as u32 * span + 500) / 1000).clamp(2, 500) as u16);
                }
                Action::CanvasDraw(mapped)
            }
            Action::Canvas(c) => {
                let mut mapped = c.clone();
                mapped.r#box = c.r#box.map(|[a, b, c2, e]| {
                    let p0 = rect.map((a, b));
                    let p1 = rect.map((c2, e));
                    [p0.0, p0.1, p1.0.max(p0.0.saturating_add(1)), p1.1.max(p0.1.saturating_add(1))]
                });
                Action::Canvas(mapped)
            }
            Action::Zoom([a, b, c2, e]) => {
                let p0 = rect.map((*a, *b));
                let p1 = rect.map((*c2, *e));
                let nx0 = p0.0.min(999);
                let ny0 = p0.1.min(999);
                let nx1 = p1.0.max(nx0 + 1).min(1000);
                let ny1 = p1.1.max(ny0 + 1).min(1000);
                Action::Zoom([nx0, ny0, nx1, ny1])
            }
            Action::Type(_) | Action::Key(_) | Action::HoldKey(..) | Action::SetKeys(_) | Action::Wait(_) => {
                return Err("type, key, set_keys, and wait do not take a region parameter".into());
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
            Action::Wait(ms) => {
                return format!("\n<function=wait>\n<parameter=duration_ms>\n{ms}\n</parameter>\n</function>\n");
            }
            Action::Zoom([x0, y0, x1, y1]) => {
                let mut parameters = String::new();
                if let Some(id) = region {
                    parameters.push_str(&format!("<parameter=region>\n{id}\n</parameter>\n"));
                }
                parameters.push_str(&format!("<parameter=box>\n[{x0}, {y0}, {x1}, {y1}]\n</parameter>\n"));
                return format!("\n<function=zoom>\n{parameters}</function>\n");
            }
            Action::CanvasDraw(d) => {
                let mut parameters = String::new();
                if let Some(id) = region {
                    parameters.push_str(&format!("<parameter=region>\n{id}\n</parameter>\n"));
                }
                parameters.push_str(&format!("<parameter=shape>\n{}\n</parameter>\n", d.shape));
                if let Some(id) = &d.id {
                    parameters.push_str(&format!("<parameter=id>\n{id}\n</parameter>\n"));
                }
                if let Some(p) = &d.coordinate {
                    parameters.push_str(&format!("<parameter=coordinate>\n{}\n</parameter>\n", point(p)));
                }
                if let Some(p) = &d.to {
                    parameters.push_str(&format!("<parameter=to>\n{}\n</parameter>\n", point(p)));
                }
                if let Some([x0, y0, x1, y1]) = d.r#box {
                    parameters.push_str(&format!("<parameter=box>\n[{x0}, {y0}, {x1}, {y1}]\n</parameter>\n"));
                }
                if let Some(pts) = &d.points {
                    let s = pts.iter().map(point).collect::<Vec<_>>().join(", ");
                    parameters.push_str(&format!("<parameter=points>\n[{s}]\n</parameter>\n"));
                }
                if let Some(t) = &d.text {
                    parameters.push_str(&format!("<parameter=text>\n{t}\n</parameter>\n"));
                }
                if let Some(c) = &d.color {
                    parameters.push_str(&format!("<parameter=color>\n{c}\n</parameter>\n"));
                }
                if let Some(bg) = &d.bg {
                    parameters.push_str(&format!("<parameter=bg>\n{bg}\n</parameter>\n"));
                }
                if let Some(r) = d.radius {
                    parameters.push_str(&format!("<parameter=radius>\n{r}\n</parameter>\n"));
                }
                if let Some(s) = d.stroke {
                    parameters.push_str(&format!("<parameter=stroke>\n{s}\n</parameter>\n"));
                }
                if let Some(dash) = &d.dash {
                    parameters.push_str(&format!("<parameter=dash>\n{dash}\n</parameter>\n"));
                }
                if let Some(op) = d.opacity {
                    parameters.push_str(&format!("<parameter=opacity>\n{op}\n</parameter>\n"));
                }
                if let Some(fs) = d.font_size {
                    parameters.push_str(&format!("<parameter=font_size>\n{fs}\n</parameter>\n"));
                }
                if let Some(ttl) = d.ttl_ms {
                    parameters.push_str(&format!("<parameter=ttl_ms>\n{ttl}\n</parameter>\n"));
                }
                return format!("\n<function=canvas_draw>\n{parameters}</function>\n");
            }
            Action::Canvas(c) => {
                let mut parameters = String::new();
                if let Some(id) = region {
                    parameters.push_str(&format!("<parameter=region>\n{id}\n</parameter>\n"));
                }
                parameters.push_str(&format!("<parameter=action>\n{}\n</parameter>\n", c.action));
                if let Some(id) = &c.id {
                    parameters.push_str(&format!("<parameter=id>\n{id}\n</parameter>\n"));
                }
                if let Some([x0, y0, x1, y1]) = c.r#box {
                    parameters.push_str(&format!("<parameter=box>\n[{x0}, {y0}, {x1}, {y1}]\n</parameter>\n"));
                }
                if let Some(t) = &c.title {
                    parameters.push_str(&format!("<parameter=title>\n{t}\n</parameter>\n"));
                }
                if let Some(h) = &c.html {
                    parameters.push_str(&format!("<parameter=html>\n{h}\n</parameter>\n"));
                }
                if let Some(css) = &c.css {
                    parameters.push_str(&format!("<parameter=css>\n{css}\n</parameter>\n"));
                }
                if let Some(js) = &c.js {
                    parameters.push_str(&format!("<parameter=js>\n{js}\n</parameter>\n"));
                }
                if let Some(inter) = c.interactive {
                    parameters.push_str(&format!("<parameter=interactive>\n{inter}\n</parameter>\n"));
                }
                if let Some(drag) = c.draggable {
                    parameters.push_str(&format!("<parameter=draggable>\n{drag}\n</parameter>\n"));
                }
                if let Some(fl) = c.frameless {
                    parameters.push_str(&format!("<parameter=frameless>\n{fl}\n</parameter>\n"));
                }
                return format!("\n<function=canvas>\n{parameters}</function>\n");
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
            Action::Wait(ms) => format!("wait {ms}ms"),
            Action::Zoom([x0, y0, x1, y1]) => format!("zoom [{x0}, {y0}, {x1}, {y1}]"),
            Action::CanvasDraw(d) => {
                let id = d.id.as_deref().map(|s| format!(" #{s}")).unwrap_or_default();
                let loc = if let Some((x, y)) = d.coordinate {
                    format!(" at {x} {y}")
                } else if let Some([x0, y0, x1, y1]) = d.r#box {
                    format!(" [{x0},{y0},{x1},{y1}]")
                } else {
                    String::new()
                };
                format!("canvas_draw {}{id}{loc}", d.shape)
            }
            Action::Canvas(c) => {
                let id = c.id.as_deref().map(|s| format!(" #{s}")).unwrap_or_default();
                format!("canvas {}{id}", c.action)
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
        let regions = vec![Some(Rect::FULL), None, Some(Rect { box_1000: [266, 176, 716, 617], zoomed: false })];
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
        let edge = vec![Some(Rect::FULL), Some(Rect { box_1000: [800, 0, 1000, 130], zoomed: false })];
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

    #[test]
    fn wait_parses_defaults_and_clamps_duration() {
        let w = Action::Wait(1500);
        assert_eq!(Action::parse(&w.call()), Some(Action::Wait(1500)));
        assert_eq!(w.short(), "wait 1500ms");
        assert_eq!(Action::parse("<function=wait>\n</function>"), Some(Action::Wait(1500)));
        assert_eq!(
            Action::parse("<function=wait>\n<parameter=duration_ms>\n50\n</parameter>\n</function>"),
            Some(Action::Wait(300))
        );
        assert_eq!(
            Action::parse("<function=wait>\n<parameter=duration_ms>\n99999\n</parameter>\n</function>"),
            Some(Action::Wait(5000))
        );
        assert!(Action::parse_with_region_err("<function=wait>\n<parameter=duration_ms>\n0\n</parameter>\n</function>").is_err());
        assert!(Action::parse_with_region_err("<function=wait>\n<parameter=region>\n1\n</parameter>\n</function>").is_err());
    }

    #[test]
    fn zoom_parses_roundtrips_and_resolves_nested_regions() {
        let z = Action::Zoom([120, 40, 480, 320]);
        assert_eq!(Action::parse(&z.call()), Some(z.clone()));
        assert_eq!(z.short(), "zoom [120, 40, 480, 320]");
        assert!(z.targets().is_empty());

        // Nested zoom inside region 1 maps cleanly onto full-screen 0..=1000, including extreme right/bottom edge.
        let regions = vec![Some(Rect::FULL), Some(Rect { box_1000: [200, 100, 700, 600], zoomed: true })];
        let nested = Action::Zoom([200, 200, 800, 800]).call_in(Some(1));
        let (parsed, rid) = Action::parse_with_region(&nested).unwrap();
        assert_eq!(rid, 1);
        assert_eq!(parsed.resolve(rid, &regions), Some(Action::Zoom([300, 200, 600, 500])));

        let right_edge = vec![Some(Rect::FULL), Some(Rect { box_1000: [840, 0, 1000, 160], zoomed: true })];
        let edge_nested = Action::Zoom([999, 0, 1000, 100]).resolve(1, &right_edge).unwrap();
        assert_eq!(edge_nested, Action::Zoom([999, 0, 1000, 16]));
        // Valid bezel/menu-bar click inside a zoomed corner region must NOT be falsely rejected by double-map guard.
        let corner_zoom = vec![Some(Rect::FULL), Some(Rect { box_1000: [0, 0, 200, 160], zoomed: true })];
        assert_eq!(Action::Click((100, 75)).resolve_err_with_prev(1, &corner_zoom, Some((100, 75))), Ok(Action::Click((20, 12))));

        // Invalid boxes (inverted or missing) fail with clear errors.
        assert!(Action::parse_with_region_err("<function=zoom>\n</function>").is_err());
        assert!(Action::parse_with_region_err("<function=zoom>\n<parameter=box>\n[500, 500, 200, 600]\n</parameter>\n</function>").is_err());
    }

    #[test]
    fn canvas_draw_and_canvas_ops_parse_roundtrip_and_resolve_regions() {
        let circle = Action::CanvasDraw(CanvasDraw {
            shape: "circle".into(),
            id: Some("mask".into()),
            coordinate: Some((500, 500)),
            text: Some("Layer Mask".into()),
            color: Some("#38BDF8".into()),
            bg: Some("rgba(15,23,42,0.85)".into()),
            radius: Some(40),
            stroke: Some(4),
            ttl_ms: Some(5000),
            ..Default::default()
        });
        assert_eq!(Action::parse(&circle.call()), Some(circle.clone()));
        assert!(circle.targets().is_empty());

        let arrow = Action::CanvasDraw(CanvasDraw {
            shape: "arrow".into(),
            id: Some("ptr".into()),
            coordinate: Some((200, 300)),
            to: Some((800, 700)),
            text: Some("Click here".into()),
            dash: Some("dashed".into()),
            opacity: Some(0.85),
            ..Default::default()
        });
        assert_eq!(Action::parse(&arrow.call()), Some(arrow));

        let path = Action::CanvasDraw(CanvasDraw {
            shape: "path".into(),
            id: Some("curve".into()),
            points: Some(vec![(100, 100), (200, 150), (350, 90)]),
            color: Some("#F472B6".into()),
            stroke: Some(3),
            ..Default::default()
        });
        assert_eq!(Action::parse(&path.call()), Some(path));

        let poly = Action::CanvasDraw(CanvasDraw {
            shape: "polygon".into(),
            id: Some("tri".into()),
            points: Some(vec![(400, 200), (500, 400), (300, 400)]),
            color: Some("#DC2626".into()),
            bg: Some("rgba(220, 38, 38, 0.18)".into()),
            stroke: Some(2),
            ..Default::default()
        });
        assert_eq!(Action::parse(&poly.call()), Some(poly));

        let ellipse = Action::CanvasDraw(CanvasDraw {
            shape: "ellipse".into(),
            id: Some("oval".into()),
            r#box: Some([200, 200, 600, 400]),
            color: Some("#16A34A".into()),
            dash: Some("dotted".into()),
            ..Default::default()
        });
        assert_eq!(Action::parse(&ellipse.call()), Some(ellipse));

        // Text without explicit coordinate/box defaults cleanly to top-center banner.
        let bare_text = "<function=canvas_draw>\n<parameter=shape>\ntext\n</parameter>\n<parameter=text>\nStep 1: open layers\n</parameter>\n</function>";
        let (parsed_text, r) = Action::parse_with_region(bare_text).unwrap();
        assert_eq!(r, 0);
        match parsed_text {
            Action::CanvasDraw(d) => {
                assert_eq!(d.coordinate, Some((500, 80)));
                assert_eq!(d.text.as_deref(), Some("Step 1: open layers"));
            }
            other => panic!("expected CanvasDraw, got {other:?}"),
        }

        // Region resolution maps coordinates, boxes, and radius proportionally onto full screen.
        let regions = vec![Some(Rect::FULL), Some(Rect { box_1000: [200, 100, 700, 600], zoomed: false })];
        let reg_call = circle.call_in(Some(1));
        let (act, rid) = Action::parse_with_region(&reg_call).unwrap();
        assert_eq!(rid, 1);
        let Action::CanvasDraw(resolved) = act.resolve(rid, &regions).unwrap() else {
            panic!("expected resolved CanvasDraw");
        };
        assert_eq!(resolved.coordinate, Some((450, 350)));
        assert_eq!(resolved.radius, Some(20));

        // Malleable HTML/CSS/JS canvas mount + eval round-trip.
        let mount = Action::Canvas(CanvasOp {
            action: "mount".into(),
            id: Some("math".into()),
            r#box: Some([500, 50, 960, 900]),
            title: Some("Math Tutor".into()),
            html: Some("<div id=\"eq\">x^2 - 5x + 6 = 0</div>".into()),
            css: Some("#eq { color: gold; }".into()),
            js: Some("emit('loaded', {ok: true}); return 'mounted';".into()),
            interactive: Some(true),
            draggable: Some(true),
            frameless: None,
        });
        assert_eq!(Action::parse(&mount.call()), Some(mount));

        let eval = Action::Canvas(CanvasOp {
            action: "eval".into(),
            id: Some("math".into()),
            r#box: None,
            title: None,
            html: None,
            css: None,
            js: Some("canvas.style('math', {bg: 'navy'})".into()),
            interactive: None,
            draggable: None,
            frameless: None,
        });
        assert_eq!(Action::parse(&eval.call()), Some(eval));

        // Invalid canvas calls are rejected with descriptive errors.
        assert!(Action::parse_with_region_err("<function=canvas_draw>\n<parameter=shape>\ncircle\n</parameter>\n</function>").is_err());
        assert!(Action::parse_with_region_err("<function=canvas_draw>\n<parameter=shape>\nbox\n</parameter>\n<parameter=box>\n[500, 500, 100, 600]\n</parameter>\n</function>").is_err());
        assert!(Action::parse_with_region_err("<function=canvas>\n<parameter=action>\neval\n</parameter>\n</function>").is_err());
    }
}
