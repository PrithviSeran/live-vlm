//! Manages the native macOS transparent `WKWebView` canvas overlay sidecar (`canvas-overlay`).
//!
//! The overlay runs as a dedicated AppKit/WebKit subprocess so its `NSApplication` run loop lives on its own
//! main thread while `mac-client` stays on its synchronous capture/TCP loop. Commands travel over stdin as JSON
//! lines; post-render acknowledgements (awaited across 2× `requestAnimationFrame`) and structured user widget
//! events (`window.canvas.emit(...)`) come back over stdout as JSON lines.

use anyhow::{Context, Result, bail};
use engine::action::{CanvasDraw, CanvasOp};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

const CMD_TIMEOUT: Duration = Duration::from_secs(5);

type PendingMap = Arc<Mutex<HashMap<u64, mpsc::Sender<Result<Option<String>>>>>>;
type DimsTriple = ((usize, usize), (usize, usize), (usize, usize));

pub struct CanvasOverlay {
    stdin: Mutex<ChildStdin>,
    next_req: AtomicU64,
    pending: PendingMap,
    child: Mutex<Option<Child>>,
    last_dims: Mutex<Option<DimsTriple>>,
}

impl CanvasOverlay {
    /// Launches `canvas-overlay` targeting `display_index`. Pass `headless = true` for automated tests without
    /// ordering a visible desktop window.
    pub fn start(
        display_index: usize,
        headless: bool,
        start: Instant,
        on_event: impl Fn(f64, String, String, String) + Send + 'static,
    ) -> Result<Self> {
        let bin = find_binary()?;
        let mut cmd = Command::new(&bin);
        cmd.arg("--display-index")
            .arg(display_index.to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if headless {
            cmd.arg("--headless");
        }
        let mut child = cmd
            .spawn()
            .with_context(|| format!("spawning canvas overlay sidecar ({})", bin.display()))?;

        let stdin = child.stdin.take().context("missing canvas-overlay stdin")?;
        let stdout = child.stdout.take().context("missing canvas-overlay stdout")?;
        let stderr = child.stderr.take().context("missing canvas-overlay stderr")?;

        std::thread::spawn(move || {
            let mut r = BufReader::new(stderr);
            let mut line = String::new();
            while r.read_line(&mut line).unwrap_or(0) > 0 {
                eprint!("[canvas-overlay] {line}");
                line.clear();
            }
        });

        let pending: PendingMap = Arc::new(Mutex::new(HashMap::new()));
        let (ready_tx, ready_rx) = mpsc::channel::<Result<()>>();
        let pend_rx = pending.clone();
        std::thread::spawn(move || {
            let mut r = BufReader::new(stdout);
            let mut line = String::new();
            let mut ready_sent = false;
            while r.read_line(&mut line).unwrap_or(0) > 0 {
                let trimmed = line.trim();
                if !trimmed.is_empty()
                    && let Ok(v) = serde_json::from_str::<Value>(trimmed)
                {
                        match v.get("type").and_then(Value::as_str) {
                            Some("ready") => {
                                if !ready_sent {
                                    ready_sent = true;
                                    let _ = ready_tx.send(Ok(()));
                                }
                            }
                            Some("ack") => {
                                let req = v.get("req").and_then(Value::as_u64).unwrap_or(0);
                                let ok = v.get("ok").and_then(Value::as_bool).unwrap_or(false);
                                let res = if ok {
                                    Ok(v.get("output").and_then(Value::as_str).map(String::from))
                                } else {
                                    let err = v
                                        .get("error")
                                        .and_then(Value::as_str)
                                        .unwrap_or("canvas command failed");
                                    Err(anyhow::anyhow!("{err}"))
                                };
                                if let Some(tx) = pend_rx.lock().unwrap().remove(&req) {
                                    let _ = tx.send(res);
                                }
                            }
                            Some("event") => {
                                let id = v.get("id").and_then(Value::as_str).unwrap_or("main").to_string();
                                let event = v.get("event").and_then(Value::as_str).unwrap_or("event").to_string();
                                let data = v.get("data").and_then(Value::as_str).unwrap_or("").to_string();
                                on_event(start.elapsed().as_secs_f64(), id, event, data);
                            }
                            Some("error") => {
                                eprintln!("[canvas-overlay] error: {}", v.get("error").and_then(Value::as_str).unwrap_or("unknown"));
                            }
                            _ => {}
                        }
                }
                line.clear();
            }
            if !ready_sent {
                let _ = ready_tx.send(Err(anyhow::anyhow!("canvas-overlay exited before ready")));
            }
            for (_, tx) in pend_rx.lock().unwrap().drain() {
                let _ = tx.send(Err(anyhow::anyhow!("canvas-overlay disconnected")));
            }
        });

        if let Err(e) = ready_rx
            .recv_timeout(Duration::from_secs(10))
            .context("timed out waiting for canvas-overlay ready")
            .and_then(|r| r)
        {
            let _ = child.kill();
            let _ = child.wait();
            return Err(e);
        }

        Ok(Self {
            stdin: Mutex::new(stdin),
            next_req: AtomicU64::new(1),
            pending,
            child: Mutex::new(Some(child)),
            last_dims: Mutex::new(None),
        })
    }

    fn call(&self, mut payload: Value) -> Result<Option<String>> {
        let req = self.next_req.fetch_add(1, Ordering::Relaxed);
        payload["req"] = json!(req);
        let (tx, rx) = mpsc::channel();
        self.pending.lock().unwrap().insert(req, tx);
        {
            let mut w = self.stdin.lock().unwrap();
            let write_res = writeln!(w, "{payload}").and_then(|_| w.flush());
            if let Err(e) = write_res {
                self.pending.lock().unwrap().remove(&req);
                return Err(e.into());
            }
        }
        match rx.recv_timeout(CMD_TIMEOUT) {
            Ok(res) => res,
            Err(_) => {
                self.pending.lock().unwrap().remove(&req);
                bail!("canvas-overlay command timed out after {} s", CMD_TIMEOUT.as_secs());
            }
        }
    }

    /// Syncs the exact `(picture, capture, logical)` transform so normalized `0..1000` canvas coordinates align
    /// pixel-for-pixel with `act::map_point`.
    pub fn update_dims(&self, picture: (usize, usize), capture: (usize, usize), logical: (usize, usize)) -> Result<()> {
        let dims = (picture, capture, logical);
        {
            let mut last = self.last_dims.lock().unwrap();
            if *last == Some(dims) {
                return Ok(());
            }
            *last = Some(dims);
        }
        let _ = self.call(json!({
            "cmd": "dims",
            "pic_w": picture.0,
            "pic_h": picture.1,
            "cap_w": capture.0,
            "cap_h": capture.1,
            "log_w": logical.0,
            "log_h": logical.1,
        }))?;
        Ok(())
    }

    pub fn draw(&self, spec: &CanvasDraw) -> Result<Option<String>> {
        self.call(json!({ "cmd": "draw", "spec": spec }))
    }

    pub fn exec(&self, spec: &CanvasOp) -> Result<Option<String>> {
        self.call(json!({ "cmd": "canvas", "spec": spec }))
    }

    #[allow(dead_code)]
    pub fn clear(&self) -> Result<Option<String>> {
        self.call(json!({ "cmd": "clear" }))
    }
}

impl Drop for CanvasOverlay {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.lock().unwrap().take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn find_binary() -> Result<PathBuf> {
    // Prefer sibling binary next to `mac-client` first so signed `.app` bundles (`Helpers/canvas-overlay`)
    // always execute their own signed sidecar rather than a developer build-dir path.
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join("canvas-overlay");
        if sibling.exists() {
            return Ok(sibling);
        }
    }
    if let Some(p) = option_env!("CANVAS_OVERLAY_BIN") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return Ok(pb);
        }
    }
    bail!("canvas-overlay binary not found (rebuild mac-client with cargo build)");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headless_overlay_roundtrips_draw_mount_eval_and_events() {
        let (ev_tx, ev_rx) = mpsc::channel();
        let overlay = CanvasOverlay::start(0, true, Instant::now(), move |_at, id, event, data| {
            let _ = ev_tx.send((id, event, data));
        })
        .expect("canvas-overlay starts headless");
        overlay.update_dims((1280, 736), (1280, 720), (1440, 900)).unwrap();

        let out = overlay
            .draw(&CanvasDraw {
                shape: "circle".into(),
                id: Some("c1".into()),
                coordinate: Some((500, 500)),
                text: Some("Mask".into()),
                color: Some("#0A0A0A".into()),
                radius: Some(30),
                stroke: Some(3),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(out.as_deref(), Some("drew circle #c1"));

        let out = overlay
            .exec(&CanvasOp {
                action: "mount".into(),
                id: Some("calc".into()),
                r#box: Some([550, 100, 950, 700]),
                title: Some("Calculator".into()),
                html: Some("<div id='v'>42</div>".into()),
                css: Some("#v { font-size: 24px; }".into()),
                js: Some("emit('ready_widget', {val: 42}); return el.querySelector('#v').textContent;".into()),
                interactive: Some(true),
                draggable: Some(true),
                frameless: None,
            })
            .unwrap();
        assert_eq!(out.as_deref(), Some("42"));

        let (id, ev, data) = ev_rx.recv_timeout(Duration::from_secs(3)).expect("widget event arrived");
        assert_eq!((id.as_str(), ev.as_str(), data.as_str()), ("calc", "ready_widget", "{\"val\":42}"));

        let eval_out = overlay
            .exec(&CanvasOp {
                action: "eval".into(),
                id: Some("calc".into()),
                r#box: None,
                title: None,
                html: None,
                css: None,
                js: Some("el.querySelector('#v').textContent = '99'; return canvas.toPx(500, 500).map(Math.round).join(',');".into()),
                interactive: None,
                draggable: None,
                frameless: None,
            })
            .unwrap();
        assert!(eval_out.as_deref().is_some_and(|s| s.contains(',')), "{eval_out:?}");

        // `const el = document.getElementById(id)` must work without parameter-shadowing SyntaxError
        // and must resolve the mounted card element by its `id`.
        let shadow_eval = overlay
            .exec(&CanvasOp {
                action: "eval".into(),
                id: Some("calc".into()),
                r#box: None,
                title: None,
                html: None,
                css: None,
                js: Some("const el = document.getElementById('calc'); return el ? el.querySelector('#v').textContent : 'missing';".into()),
                interactive: None,
                draggable: None,
                frameless: None,
            })
            .unwrap();
        assert_eq!(shadow_eval.as_deref(), Some("99"));

        // Frameless transparent SVG drawing (e.g. drawing directly over a live camera/app with no card box).
        let cat_out = overlay
            .exec(&CanvasOp {
                action: "mount".into(),
                id: Some("cat".into()),
                r#box: Some([350, 250, 650, 550]),
                title: None,
                html: Some("<svg viewBox='0 0 100 100'><polygon points='15,40 30,10 45,35' fill='none' stroke='#F472B6' stroke-width='4'/></svg>".into()),
                css: None,
                js: Some("return el.parentElement.classList.contains('frameless') ? 'frameless:ok' : 'framed';".into()),
                interactive: Some(false),
                draggable: None,
                frameless: None,
            })
            .unwrap();
        assert_eq!(cat_out.as_deref(), Some("frameless:ok"));

        let err = overlay
            .exec(&CanvasOp {
                action: "eval".into(),
                id: Some("calc".into()),
                r#box: None,
                title: None,
                html: None,
                css: None,
                js: Some("throw new Error('boom')".into()),
                interactive: None,
                draggable: None,
                frameless: None,
            })
            .unwrap_err();
        assert!(err.to_string().contains("boom"), "{err:#}");

        assert_eq!(overlay.clear().unwrap().as_deref(), Some("cleared canvas"));
    }
}
