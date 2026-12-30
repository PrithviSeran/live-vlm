import AppKit
import Foundation
import WebKit

// Native macOS full-screen transparent WKWebView overlay for `live-vlm`.
// Communicates with `mac-client` via JSON lines on stdin/stdout:
//   stdin  -> {"req": 1, "cmd": "draw"|"canvas"|"dims"|"clear"|"ping", ...}
//   stdout -> {"type": "ready"}
//          -> {"type": "ack", "req": 1, "ok": true, "output": "..."}
//          -> {"type": "event", "id": "...", "event": "...", "data": "..."}

final class OverlayPanel: NSPanel {
    var allowKeyWindow: Bool = false

    override var canBecomeKey: Bool { allowKeyWindow }
    override var canBecomeMain: Bool { false }
}

final class OverlayController: NSObject, NSApplicationDelegate, WKScriptMessageHandler, WKNavigationDelegate {
    private var panel: OverlayPanel!
    private var webView: WKWebView!
    private var interactiveRects: [CGRect] = []
    private var hudRect: CGRect = .zero
    private var passthroughLocked: Bool = false
    private var textInputFocused: Bool = false
    private var hitTimer: Timer?
    private let displayIndex: Int
    private let headless: Bool
    private let stdoutLock = NSLock()

    init(displayIndex: Int, headless: Bool) {
        self.displayIndex = displayIndex
        self.headless = headless
        super.init()
    }

    func emitJSON(_ obj: [String: Any]) {
        guard let data = try? JSONSerialization.data(withJSONObject: obj, options: []),
              var line = String(data: data, encoding: .utf8) else { return }
        line.append("\n")
        stdoutLock.lock()
        if let bytes = line.data(using: .utf8) {
            FileHandle.standardOutput.write(bytes)
        }
        stdoutLock.unlock()
    }

    private func targetScreen() -> NSScreen {
        let screens = NSScreen.screens
        if displayIndex >= 0 && displayIndex < screens.count {
            return screens[displayIndex]
        }
        return NSScreen.main ?? screens[0]
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        let screen = targetScreen()
        let frame = screen.frame

        panel = OverlayPanel(
            contentRect: frame,
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = false
        panel.level = NSWindow.Level(rawValue: Int(CGWindowLevelForKey(.floatingWindow)))
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]
        panel.hidesOnDeactivate = false
        panel.isReleasedWhenClosed = false
        panel.ignoresMouseEvents = true
        panel.isMovable = false

        let ucc = WKUserContentController()
        ucc.add(self, name: "canvas")

        let cfg = WKWebViewConfiguration()
        cfg.userContentController = ucc
        if CommandLine.arguments.contains("--debug-inspector") {
            cfg.preferences.setValue(true, forKey: "developerExtrasEnabled")
        }

        webView = WKWebView(frame: NSRect(origin: .zero, size: frame.size), configuration: cfg)
        webView.autoresizingMask = [.width, .height]
        webView.navigationDelegate = self
        webView.setValue(false, forKey: "drawsBackground")

        panel.contentView = webView
        if !headless {
            panel.orderFrontRegardless()
        }

        webView.loadHTMLString(Self.runtimeHTML, baseURL: nil)

        if !headless {
            hitTimer = Timer.scheduledTimer(withTimeInterval: 1.0 / 30.0, repeats: true) { [weak self] _ in
                self?.updateHitTesting()
            }
            NotificationCenter.default.addObserver(
                self,
                selector: #selector(handleScreenParametersChanged),
                name: NSApplication.didChangeScreenParametersNotification,
                object: nil
            )
        }

        startStdinLoop()
    }

    @objc private func handleScreenParametersChanged() {
        let screen = targetScreen()
        panel.setFrame(screen.frame, display: true)
        webView.frame = NSRect(origin: .zero, size: screen.frame.size)
    }

    private func updateHitTesting() {
        let mouse = NSEvent.mouseLocation
        let f = panel.frame
        guard f.contains(mouse) else {
            setInteractive(false)
            return
        }
        let wx = mouse.x - f.minX
        let wy = f.maxY - mouse.y
        let pt = CGPoint(x: wx, y: wy)

        var hit = hudRect.width > 0 && hudRect.contains(pt)
        if !hit && !passthroughLocked {
            for r in interactiveRects {
                if r.contains(pt) {
                    hit = true
                    break
                }
            }
        }
        setInteractive(hit)
    }

    private func setInteractive(_ interactive: Bool) {
        if interactive {
            if panel.ignoresMouseEvents {
                panel.ignoresMouseEvents = false
                panel.allowKeyWindow = true
            }
        } else {
            if !panel.ignoresMouseEvents {
                panel.ignoresMouseEvents = true
                if !textInputFocused {
                    panel.allowKeyWindow = false
                    if panel.isKeyWindow {
                        panel.resignKey()
                    }
                }
            }
        }
    }

    private func startStdinLoop() {
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            while let line = readLine(strippingNewline: true) {
                let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
                if trimmed.isEmpty { continue }
                DispatchQueue.main.async {
                    self?.dispatchCommandJSON(trimmed)
                }
            }
            DispatchQueue.main.async {
                NSApp.terminate(nil)
            }
        }
    }

    private func dispatchCommandJSON(_ raw: String) {
        guard let webView = webView else { return }
        webView.callAsyncJavaScript(
            "if (window.__hostDispatch) { window.__hostDispatch(raw); }",
            arguments: ["raw": raw],
            in: nil,
            in: .page
        ) { [weak self] result in
            if case .failure(let err) = result {
                self?.emitJSON([
                    "type": "error",
                    "error": err.localizedDescription
                ])
            }
        }
    }

    // MARK: - WKNavigationDelegate

    func webView(_ webView: WKWebView, decidePolicyFor navigationAction: WKNavigationAction, decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        if let url = navigationAction.request.url {
            if url.absoluteString == "about:blank" {
                decisionHandler(.allow)
                return
            }
        }
        decisionHandler(.cancel)
    }

    // MARK: - WKScriptMessageHandler

    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        guard message.name == "canvas", let body = message.body as? [String: Any],
              let type = body["type"] as? String else { return }
        switch type {
        case "ready":
            emitJSON(["type": "ready"])
        case "ack":
            emitJSON(body)
        case "event":
            emitJSON(body)
        case "rects":
            passthroughLocked = (body["passthrough"] as? Bool) ?? false
            if let arr = body["rects"] as? [[Double]] {
                interactiveRects = arr.compactMap { a in
                    guard a.count == 4 else { return nil }
                    return CGRect(x: a[0], y: a[1], width: a[2], height: a[3])
                }
            } else {
                interactiveRects = []
            }
            if let h = body["hud"] as? [Double], h.count == 4 {
                hudRect = CGRect(x: h[0], y: h[1], width: h[2], height: h[3])
            } else {
                hudRect = .zero
            }
        case "focus":
            if !headless {
                panel.allowKeyWindow = true
                panel.makeKey()
            }
        case "input_focus":
            textInputFocused = (body["focused"] as? Bool) ?? false
            if !textInputFocused && panel.ignoresMouseEvents {
                panel.allowKeyWindow = false
                if panel.isKeyWindow {
                    panel.resignKey()
                }
            }
        default:
            break
        }
    }

    // MARK: - Embedded Malleable Canvas Web Runtime

    static let runtimeHTML: String = #"""
<!DOCTYPE html>
<html>
<head>
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline' 'unsafe-eval'; img-src data: blob:;">
<meta charset="utf-8">
<style>
  :root {
    --canvas-accent: #0A0A0A;
    --canvas-ink: #0A0A0A;
    --canvas-fg: #1F1F1F;
    --canvas-muted: #6B6B6B;
    --canvas-bg: rgba(252, 252, 250, 0.94);
    --canvas-surface: rgba(10, 10, 10, 0.035);
    --canvas-border: rgba(10, 10, 10, 0.14);
    --canvas-radius: 6px;
    --canvas-serif: "Iowan Old Style", "New York", Georgia, "Times New Roman", serif;
    --canvas-sans: -apple-system, BlinkMacSystemFont, "Helvetica Neue", "SF Pro Text", sans-serif;
    --canvas-font: var(--canvas-serif);
    --canvas-mono: ui-monospace, "SF Mono", Menlo, monospace;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    width: 100%;
    height: 100%;
    overflow: hidden;
    background: transparent;
    font-family: var(--canvas-font);
    color: var(--canvas-fg);
    -webkit-font-smoothing: antialiased;
    user-select: none;
  }
  button, input, textarea, select {
    font-family: var(--canvas-sans);
  }
  #backdrop {
    position: fixed;
    inset: 0;
    pointer-events: none;
    background: transparent;
    transition: background 150ms ease, backdrop-filter 150ms ease;
    z-index: 1;
  }
  #draw-layer {
    position: fixed;
    inset: 0;
    width: 100vw;
    height: 100vh;
    pointer-events: none;
    z-index: 10;
    overflow: visible;
  }
  #text-layer {
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 15;
  }
  #stage {
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 20;
  }
  .draw-text-card {
    position: fixed;
    pointer-events: none;
    background: var(--canvas-bg);
    color: var(--canvas-fg);
    border: 1px solid var(--canvas-border);
    border-radius: var(--canvas-radius);
    padding: 12px 16px;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.11), 0 1px 3px rgba(0, 0, 0, 0.07);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    line-height: 1.54;
    max-width: 540px;
    word-wrap: break-word;
    animation: fadeIn 140ms ease-out;
  }
  .draw-text-card h1, .draw-text-card h2, .draw-text-card h3 {
    margin: 0 0 6px 0;
    font-family: var(--canvas-sans);
    font-weight: 600;
    letter-spacing: -0.015em;
    color: var(--canvas-ink);
  }
  .draw-text-card p { margin: 0 0 6px 0; }
  .draw-text-card p:last-child { margin-bottom: 0; }
  .draw-text-card ul, .draw-text-card ol { margin: 4px 0; padding-left: 18px; }
  .draw-text-card code {
    font-family: var(--canvas-mono);
    background: rgba(10, 10, 10, 0.06);
    border: 1px solid rgba(10, 10, 10, 0.08);
    padding: 1px 5px;
    border-radius: 3px;
    font-size: 0.86em;
    color: var(--canvas-ink);
  }
  .draw-text-card pre {
    font-family: var(--canvas-mono);
    background: rgba(10, 10, 10, 0.045);
    border: 1px solid var(--canvas-border);
    padding: 9px 11px;
    border-radius: 4px;
    overflow-x: auto;
    margin: 8px 0;
    font-size: 0.85em;
    color: var(--canvas-ink);
  }
  .canvas-card {
    position: fixed;
    background: var(--canvas-bg);
    color: var(--canvas-fg);
    border: 1px solid var(--canvas-border);
    border-radius: var(--canvas-radius);
    box-shadow: 0 16px 44px rgba(0, 0, 0, 0.13), 0 1px 4px rgba(0, 0, 0, 0.07);
    backdrop-filter: blur(22px);
    -webkit-backdrop-filter: blur(22px);
    display: flex;
    flex-direction: column;
    overflow: hidden;
    animation: fadeIn 150ms ease-out;
  }
  .canvas-card[data-interactive="true"] {
    pointer-events: auto;
    user-select: text;
  }
  .canvas-card[data-interactive="false"] {
    pointer-events: none;
  }
  .canvas-card.frameless {
    background: transparent;
    border: none;
    box-shadow: none;
    backdrop-filter: none;
    -webkit-backdrop-filter: none;
    overflow: visible;
  }
  .canvas-card-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 9px 14px;
    background: var(--canvas-surface);
    border-bottom: 1px solid var(--canvas-border);
    font-family: var(--canvas-sans);
    font-size: 12px;
    font-weight: 550;
    letter-spacing: -0.01em;
    color: var(--canvas-ink);
    user-select: none;
    cursor: grab;
  }
  .canvas-card-header:active { cursor: grabbing; }
  .canvas-card-title {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .canvas-card-btns {
    display: flex;
    gap: 6px;
  }
  .canvas-card-btn {
    border: 1px solid transparent;
    background: transparent;
    color: var(--canvas-muted);
    width: 22px;
    height: 22px;
    border-radius: 4px;
    cursor: pointer;
    font-size: 14px;
    line-height: 20px;
    padding: 0;
    transition: background 120ms ease, color 120ms ease;
  }
  .canvas-card-btn:hover { background: rgba(10, 10, 10, 0.08); color: var(--canvas-ink); }
  .canvas-card-body {
    flex: 1;
    padding: 14px 16px;
    overflow: auto;
    position: relative;
  }
  .canvas-card.frameless .canvas-card-body { padding: 0; overflow: visible; }
  .canvas-math {
    font-family: "STIX Two Math", "Iowan Old Style", Georgia, serif;
    font-size: 1.14em;
    letter-spacing: 0.01em;
    color: var(--canvas-ink);
  }
  .canvas-frac {
    display: inline-flex;
    flex-direction: column;
    vertical-align: middle;
    text-align: center;
    margin: 0 3px;
    font-size: 0.9em;
  }
  .canvas-frac > span:first-child {
    border-bottom: 1px solid currentColor;
    padding: 0 3px;
  }
  .canvas-frac > span:last-child { padding: 0 3px; }
  .sketchpad-wrap {
    display: flex;
    flex-direction: column;
    width: 100%;
    height: 100%;
    background: #FFFFFF;
    border: 1px solid var(--canvas-border);
    border-radius: 4px;
    overflow: hidden;
  }
  .sketchpad-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    padding: 7px 10px;
    background: var(--canvas-surface);
    border-bottom: 1px solid var(--canvas-border);
    font-family: var(--canvas-sans);
  }
  .sketchpad-group {
    display: inline-flex;
    align-items: center;
    gap: 4px;
  }
  .sketchpad-sep {
    width: 1px;
    height: 16px;
    background: var(--canvas-border);
    margin: 0 2px;
  }
  .sketchpad-swatch {
    width: 15px;
    height: 15px;
    border-radius: 50%;
    border: 1.5px solid rgba(10, 10, 10, 0.2);
    cursor: pointer;
    padding: 0;
    transition: transform 110ms ease, box-shadow 110ms ease;
  }
  .sketchpad-swatch.active { box-shadow: 0 0 0 2px #FFFFFF, 0 0 0 3.5px #0A0A0A; transform: scale(1.06); }
  .sketchpad-color-picker {
    width: 22px;
    height: 20px;
    padding: 0;
    border: 1px solid var(--canvas-border);
    border-radius: 4px;
    background: #FFFFFF;
    cursor: pointer;
  }
  .sketchpad-size {
    width: 56px;
    accent-color: #0A0A0A;
    cursor: pointer;
  }
  .sketchpad-size-lbl {
    font-family: var(--canvas-mono);
    font-size: 10.5px;
    color: var(--canvas-muted);
    min-width: 24px;
  }
  .sketchpad-mode {
    border: 1px solid transparent;
    background: transparent;
    color: var(--canvas-fg);
    border-radius: 4px;
    padding: 3px 7px;
    font-size: 11px;
    font-weight: 500;
    cursor: pointer;
  }
  .sketchpad-mode:hover { background: rgba(10, 10, 10, 0.06); }
  .sketchpad-mode.active { background: #0A0A0A; color: #FAFAFA; }
  .sketchpad-tool {
    margin-left: auto;
    display: flex;
    gap: 4px;
  }
  .sketchpad-tool button {
    border: 1px solid var(--canvas-border);
    background: #FFFFFF;
    color: var(--canvas-ink);
    border-radius: 4px;
    padding: 3px 8px;
    font-size: 11px;
    font-weight: 500;
    cursor: pointer;
  }
  .sketchpad-tool button:hover { background: rgba(10, 10, 10, 0.06); }
  .sketchpad-canvas {
    flex: 1;
    width: 100%;
    height: 100%;
    display: block;
    cursor: crosshair;
    touch-action: none;
  }
  #canvas-hud {
    position: fixed;
    right: 16px;
    bottom: 16px;
    z-index: 9999;
    display: none;
    align-items: center;
    gap: 4px;
    padding: 4px 5px;
    border-radius: 999px;
    background: rgba(252, 252, 250, 0.94);
    border: 1px solid rgba(10, 10, 10, 0.16);
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.12), 0 1px 2px rgba(0, 0, 0, 0.06);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    pointer-events: auto;
    font-family: var(--canvas-sans);
    font-size: 11px;
  }
  #canvas-hud button {
    border: 1px solid transparent;
    background: transparent;
    color: #0A0A0A;
    border-radius: 999px;
    padding: 4px 11px;
    font-size: 11px;
    font-weight: 500;
    letter-spacing: -0.005em;
    cursor: pointer;
    transition: background 120ms ease, color 120ms ease;
  }
  #canvas-hud button:hover { background: rgba(10, 10, 10, 0.07); }
  #canvas-hud button.locked { background: #0A0A0A; color: #FAFAFA; }
  @keyframes fadeIn {
    from { opacity: 0; transform: scale(0.985); }
    to { opacity: 1; transform: scale(1); }
  }
</style>
</head>
<body>
  <div id="backdrop"></div>
  <svg id="draw-layer" xmlns="http://www.w3.org/2000/svg">
    <defs id="draw-defs">
      <filter id="canvas-glow" x="-30%" y="-30%" width="160%" height="160%">
        <feDropShadow dx="0" dy="0" stdDeviation="1.6" flood-color="rgba(255,255,255,0.72)" />
        <feDropShadow dx="0" dy="1.5" stdDeviation="2.5" flood-color="rgba(0,0,0,0.22)" />
      </filter>
    </defs>
    <g id="draw-root"></g>
  </svg>
  <div id="text-layer"></div>
  <div id="stage"></div>
  <div id="canvas-hud">
    <button id="hud-pass">Pass-through</button>
    <button id="hud-clear">Clear</button>
  </div>

<script>
(() => {
  const post = (msg) => {
    try { window.webkit.messageHandlers.canvas.postMessage(msg); } catch (_) {}
  };

  const SVG_NS = "http://www.w3.org/2000/svg";
  const drawDefs = document.getElementById("draw-defs");
  const drawRoot = document.getElementById("draw-root");
  const textLayer = document.getElementById("text-layer");
  const stage = document.getElementById("stage");
  const backdrop = document.getElementById("backdrop");
  const hud = document.getElementById("canvas-hud");
  const hudPass = document.getElementById("hud-pass");
  const hudClear = document.getElementById("hud-clear");

  let dims = {
    picW: window.innerWidth,
    picH: window.innerHeight,
    capW: window.innerWidth,
    capH: window.innerHeight,
    logW: window.innerWidth,
    logH: window.innerHeight
  };
  let autoId = 1;
  let passthroughLocked = false;
  let hasBackdrop = false;
  const timers = new Map();
  const drawItems = new Map();
  const cards = new Map();

  function mapAxis(p, pic, cap, log) {
    if (log <= 0) return 0;
    const px = (Number(p) / 1000.0) * Math.max(pic, 1) - (Number(p) / 1000.0);
    const pt = px * (log / Math.max(cap, 1));
    return Math.max(0, Math.min(log - 1, pt));
  }

  function toPx(x, y) {
    return [
      mapAxis(x, dims.picW, dims.capW, dims.logW),
      mapAxis(y, dims.picH, dims.capH, dims.logH)
    ];
  }

  function boxToPx(box) {
    const [x0, y0] = toPx(box[0], box[1]);
    const [x1, y1] = toPx(box[2], box[3]);
    return { x: x0, y: y0, w: Math.max(12, x1 - x0), h: Math.max(12, y1 - y0) };
  }

  function escHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function markdown(md) {
    const lines = String(md || "").replace(/\r\n/g, "\n").split("\n");
    let out = [];
    let inCode = false;
    let inList = false;
    for (let raw of lines) {
      if (raw.trim().startsWith("```")) {
        if (inList) { out.push("</ul>"); inList = false; }
        out.push(inCode ? "</code></pre>" : "<pre><code>");
        inCode = !inCode;
        continue;
      }
      if (inCode) {
        out.push(escHtml(raw) + "\n");
        continue;
      }
      const inline = (t) => escHtml(t)
        .replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
        .replace(/\*([^*]+)\*/g, "<em>$1</em>");
      if (/^###\s+/.test(raw)) {
        if (inList) { out.push("</ul>"); inList = false; }
        out.push("<h3>" + inline(raw.replace(/^###\s+/, "")) + "</h3>");
      } else if (/^##\s+/.test(raw)) {
        if (inList) { out.push("</ul>"); inList = false; }
        out.push("<h2>" + inline(raw.replace(/^##\s+/, "")) + "</h2>");
      } else if (/^#\s+/.test(raw)) {
        if (inList) { out.push("</ul>"); inList = false; }
        out.push("<h1>" + inline(raw.replace(/^#\s+/, "")) + "</h1>");
      } else if (/^\s*[-*]\s+/.test(raw)) {
        if (!inList) { out.push("<ul>"); inList = true; }
        let item = raw.replace(/^\s*[-*]\s+/, "");
        item = item.replace(/^\[x\]\s+/i, "&#9745; ").replace(/^\[\s?\]\s+/, "&#9744; ");
        out.push("<li>" + inline(item) + "</li>");
      } else if (raw.trim() === "") {
        if (inList) { out.push("</ul>"); inList = false; }
      } else {
        if (inList) { out.push("</ul>"); inList = false; }
        out.push("<p>" + inline(raw) + "</p>");
      }
    }
    if (inList) out.push("</ul>");
    if (inCode) out.push("</code></pre>");
    return out.join("");
  }

  function renderMath(tex) {
    let s = escHtml(String(tex || ""));
    const sym = {
      "\\alpha": "&alpha;", "\\beta": "&beta;", "\\gamma": "&gamma;", "\\delta": "&delta;",
      "\\Delta": "&Delta;", "\\theta": "&theta;", "\\lambda": "&lambda;", "\\mu": "&mu;",
      "\\pi": "&pi;", "\\sigma": "&sigma;", "\\Sigma": "&Sigma;", "\\omega": "&omega;",
      "\\Omega": "&Omega;", "\\phi": "&phi;", "\\pm": "&plusmn;", "\\times": "&times;",
      "\\cdot": "&middot;", "\\div": "&divide;", "\\le": "&le;", "\\ge": "&ge;",
      "\\neq": "&ne;", "\\ne": "&ne;", "\\approx": "&approx;", "\\infty": "&infin;",
      "\\int": "&int;", "\\sum": "&sum;", "\\prod": "&prod;", "\\partial": "&part;",
      "\\nabla": "&nabla;", "\\to": "&rarr;", "\\rightarrow": "&rarr;", "\\Rightarrow": "&rArr;",
      "\\iff": "&hArr;", "\\in": "&isin;", "\\subset": "&sub;", "\\cup": "&cup;", "\\cap": "&cap;"
    };
    for (const [k, v] of Object.entries(sym)) {
      s = s.split(k).join(v);
    }
    s = s.replace(/\\frac\{([^}]+)\}\{([^}]+)\}/g, '<span class="canvas-frac"><span>$1</span><span>$2</span></span>');
    s = s.replace(/\\sqrt\{([^}]+)\}/g, '&radic;<span style="text-decoration:overline;padding:0 2px">$1</span>');
    s = s.replace(/\^\{([^}]+)\}/g, "<sup>$1</sup>").replace(/\^([A-Za-z0-9+-])/g, "<sup>$1</sup>");
    s = s.replace(/_\{([^}]+)\}/g, "<sub>$1</sub>").replace(/_([A-Za-z0-9+-])/g, "<sub>$1</sub>");
    return '<span class="canvas-math">' + s + "</span>";
  }

  function svgEl(tag, attrs = {}) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      el.setAttribute(k, String(v));
    }
    return el;
  }

  function ensureArrowMarker(color) {
    const key = "arrow-" + color.replace(/[^a-zA-Z0-9]/g, "_");
    if (!document.getElementById(key)) {
      const m = svgEl("marker", {
        id: key,
        markerWidth: 10,
        markerHeight: 10,
        refX: 8,
        refY: 3.5,
        orient: "auto",
        markerUnits: "strokeWidth"
      });
      m.appendChild(svgEl("path", { d: "M0,0 L0,7 L9,3.5 z", fill: color }));
      drawDefs.appendChild(m);
    }
    return "url(#" + key + ")";
  }

  function makeLabelGroup(x, y, text, color, bg) {
    const g = svgEl("g");
    const padX = 10, padY = 5, fontSize = 12;
    const estW = Math.max(40, Math.min(360, text.length * 7.2 + padX * 2));
    const h = fontSize + padY * 2 + 2;
    const lx = Math.max(8, Math.min(dims.logW - estW - 8, x - estW / 2));
    const ly = Math.max(8, Math.min(dims.logH - h - 8, y));
    g.appendChild(svgEl("rect", {
      x: lx, y: ly, width: estW, height: h, rx: 4, ry: 4,
      fill: bg || "rgba(10, 10, 10, 0.92)",
      stroke: "rgba(255, 255, 255, 0.22)", "stroke-width": 1
    }));
    const t = svgEl("text", {
      x: lx + estW / 2, y: ly + h / 2 + 4,
      fill: "#FAFAFA", "font-size": fontSize, "font-weight": 500,
      "letter-spacing": "-0.01em",
      "text-anchor": "middle", "font-family": "-apple-system, BlinkMacSystemFont, 'Helvetica Neue', sans-serif"
    });
    t.textContent = text;
    g.appendChild(t);
    return g;
  }

  function removeItem(id) {
    if (timers.has(id)) {
      clearTimeout(timers.get(id));
      timers.delete(id);
    }
    if (drawItems.has(id)) {
      const el = drawItems.get(id);
      if (el && el.parentNode) el.parentNode.removeChild(el);
      drawItems.delete(id);
      const mask = document.getElementById("mask-" + id);
      if (mask && mask.parentNode) mask.parentNode.removeChild(mask);
    }
    if (cards.has(id)) {
      const rec = cards.get(id);
      if (rec.el && rec.el.parentNode) rec.el.parentNode.removeChild(rec.el);
      if (rec.styleEl && rec.styleEl.parentNode) rec.styleEl.parentNode.removeChild(rec.styleEl);
      cards.delete(id);
    }
    syncHUDAndRects();
  }

  function clearAll() {
    for (const t of timers.values()) clearTimeout(t);
    timers.clear();
    drawRoot.innerHTML = "";
    textLayer.innerHTML = "";
    stage.innerHTML = "";
    drawItems.clear();
    for (const rec of cards.values()) {
      if (rec.styleEl && rec.styleEl.parentNode) rec.styleEl.parentNode.removeChild(rec.styleEl);
    }
    cards.clear();
    backdrop.style.background = "transparent";
    backdrop.style.backdropFilter = "none";
    backdrop.style.webkitBackdropFilter = "none";
    hasBackdrop = false;
    post({ type: "input_focus", focused: false });
    syncHUDAndRects();
  }

  function draw(spec) {
    const shape = String(spec.shape || "").toLowerCase();
    if (shape === "clear") {
      clearAll();
      return "cleared canvas";
    }
    if (shape === "remove") {
      if (spec.id) removeItem(spec.id);
      return "removed " + (spec.id || "");
    }
    const id = spec.id || ("draw-" + (autoId++));
    removeItem(id);

    const color = spec.color || (shape === "spotlight" ? "#FAFAFA" : "#0A0A0A");
    const stroke = spec.stroke !== undefined && spec.stroke !== null ? Number(spec.stroke) : 2.5;
    const bg = spec.bg || null;
    const opacity = spec.opacity !== undefined && spec.opacity !== null ? Math.max(0.05, Math.min(1, Number(spec.opacity))) : null;
    const dashRaw = spec.dash ? String(spec.dash).trim().toLowerCase() : null;
    const dashArray = !dashRaw ? null
      : dashRaw === "dashed" ? "8 6"
      : dashRaw === "dotted" ? "2 5"
      : String(spec.dash).trim();
    const withStrokeStyle = (attrs) => {
      if (dashArray) attrs["stroke-dasharray"] = dashArray;
      return attrs;
    };

    if (shape === "text") {
      const div = document.createElement("div");
      div.className = "draw-text-card";
      div.dataset.id = id;
      div.innerHTML = markdown(spec.text || "");
      if (spec.color) div.style.color = spec.color;
      if (bg) div.style.background = bg;
      if (opacity !== null) div.style.opacity = String(opacity);
      if (spec.font_size) div.style.fontSize = Number(spec.font_size) + "px";
      if (spec.box) {
        const r = boxToPx(spec.box);
        div.style.left = r.x + "px";
        div.style.top = r.y + "px";
        div.style.width = r.w + "px";
        div.style.maxWidth = r.w + "px";
        div.style.minHeight = Math.min(r.h, 48) + "px";
      } else {
        const [px, py] = toPx(spec.coordinate ? spec.coordinate[0] : 500, spec.coordinate ? spec.coordinate[1] : 80);
        div.style.left = Math.max(12, Math.min(dims.logW - 12, px)) + "px";
        div.style.top = Math.max(12, Math.min(dims.logH - 12, py)) + "px";
        div.style.transform = "translate(-50%, -10%)";
      }
      textLayer.appendChild(div);
      drawItems.set(id, div);
    } else {
      const gAttrs = { "data-id": id, filter: "url(#canvas-glow)" };
      if (opacity !== null) gAttrs.opacity = opacity;
      const g = svgEl("g", gAttrs);
      if (shape === "circle") {
        const [cx, cy] = toPx(spec.coordinate[0], spec.coordinate[1]);
        const r = Math.max(8, (Number(spec.radius || 24) / 1000.0) * dims.logW);
        g.appendChild(svgEl("circle", withStrokeStyle({
          cx, cy, r,
          fill: bg || "rgba(10, 10, 10, 0.05)",
          stroke: color, "stroke-width": stroke
        })));
        if (spec.text) {
          g.appendChild(makeLabelGroup(cx, cy - r - 34 > 8 ? cy - r - 34 : cy + r + 10, spec.text, color, null));
        }
      } else if (shape === "ellipse") {
        const r = boxToPx(spec.box);
        const cx = r.x + r.w / 2, cy = r.y + r.h / 2;
        g.appendChild(svgEl("ellipse", withStrokeStyle({
          cx, cy, rx: r.w / 2, ry: r.h / 2,
          fill: bg || "rgba(10, 10, 10, 0.05)",
          stroke: color, "stroke-width": stroke
        })));
        if (spec.text) {
          g.appendChild(makeLabelGroup(cx, r.y - 32 > 8 ? r.y - 32 : r.y + r.h + 8, spec.text, color, null));
        }
      } else if (shape === "box") {
        const r = boxToPx(spec.box);
        g.appendChild(svgEl("rect", withStrokeStyle({
          x: r.x, y: r.y, width: r.w, height: r.h, rx: 5, ry: 5,
          fill: bg || "rgba(10, 10, 10, 0.04)",
          stroke: color, "stroke-width": stroke
        })));
        if (spec.text) {
          g.appendChild(makeLabelGroup(r.x + r.w / 2, r.y - 32 > 8 ? r.y - 32 : r.y + r.h + 8, spec.text, color, null));
        }
      } else if (shape === "spotlight") {
        const r = boxToPx(spec.box);
        const maskId = "mask-" + id;
        const mask = svgEl("mask", { id: maskId });
        mask.appendChild(svgEl("rect", { x: 0, y: 0, width: dims.logW, height: dims.logH, fill: "white" }));
        mask.appendChild(svgEl("rect", { x: r.x, y: r.y, width: r.w, height: r.h, rx: 6, ry: 6, fill: "black" }));
        drawDefs.appendChild(mask);
        g.appendChild(svgEl("rect", {
          x: 0, y: 0, width: dims.logW, height: dims.logH,
          fill: bg || "rgba(0, 0, 0, 0.54)",
          mask: "url(#" + maskId + ")"
        }));
        g.appendChild(svgEl("rect", withStrokeStyle({
          x: r.x, y: r.y, width: r.w, height: r.h, rx: 6, ry: 6,
          fill: "none", stroke: color, "stroke-width": stroke
        })));
        if (spec.text) {
          g.appendChild(makeLabelGroup(r.x + r.w / 2, r.y + r.h + 12 < dims.logH - 36 ? r.y + r.h + 12 : r.y - 34, spec.text, color, null));
        }
      } else if (shape === "arrow" || shape === "line") {
        const [x1, y1] = toPx(spec.coordinate[0], spec.coordinate[1]);
        const [x2, y2] = toPx(spec.to[0], spec.to[1]);
        const attrs = withStrokeStyle({
          x1, y1, x2, y2,
          stroke: color, "stroke-width": stroke, "stroke-linecap": "round"
        });
        if (shape === "arrow") attrs["marker-end"] = ensureArrowMarker(color);
        g.appendChild(svgEl("line", attrs));
        if (spec.text) {
          g.appendChild(makeLabelGroup((x1 + x2) / 2, (y1 + y2) / 2 - 28, spec.text, color, null));
        }
      } else if (shape === "polygon") {
        const pts = (spec.points || []).map((p) => toPx(p[0], p[1]));
        if (pts.length >= 3) {
          const ptsAttr = pts.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");
          g.appendChild(svgEl("polygon", withStrokeStyle({
            points: ptsAttr,
            fill: bg || "rgba(10, 10, 10, 0.06)",
            stroke: color, "stroke-width": stroke,
            "stroke-linejoin": "round"
          })));
          if (spec.text) {
            const cx = pts.reduce((s, p) => s + p[0], 0) / pts.length;
            const minY = Math.min(...pts.map((p) => p[1]));
            g.appendChild(makeLabelGroup(cx, minY - 32 > 8 ? minY - 32 : minY + 12, spec.text, color, null));
          }
        }
      } else if (shape === "path") {
        const pts = (spec.points || []).map((p) => toPx(p[0], p[1]));
        if (pts.length >= 2) {
          let d = `M ${pts[0][0].toFixed(1)} ${pts[0][1].toFixed(1)}`;
          for (let i = 1; i < pts.length; i++) {
            d += ` L ${pts[i][0].toFixed(1)} ${pts[i][1].toFixed(1)}`;
          }
          g.appendChild(svgEl("path", withStrokeStyle({
            d, fill: bg || "none", stroke: color, "stroke-width": stroke,
            "stroke-linecap": "round", "stroke-linejoin": "round"
          })));
          if (spec.text) {
            const last = pts[pts.length - 1];
            g.appendChild(makeLabelGroup(last[0], last[1] - 32, spec.text, color, null));
          }
        }
      }
      drawRoot.appendChild(g);
      drawItems.set(id, g);
    }

    if (spec.ttl_ms && Number(spec.ttl_ms) > 0) {
      timers.set(id, setTimeout(() => removeItem(id), Number(spec.ttl_ms)));
    }
    syncHUDAndRects();
    return `drew ${shape} #${id}`;
  }

  function makeDraggable(card, handle) {
    let dragging = false, startX = 0, startY = 0, origL = 0, origT = 0;
    handle.addEventListener("pointerdown", (e) => {
      if (e.target.closest("button")) return;
      dragging = true;
      startX = e.clientX;
      startY = e.clientY;
      origL = parseFloat(card.style.left) || 0;
      origT = parseFloat(card.style.top) || 0;
      handle.setPointerCapture(e.pointerId);
    });
    handle.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      card.style.left = (origL + e.clientX - startX) + "px";
      card.style.top = (origT + e.clientY - startY) + "px";
      syncHUDAndRects();
    });
    handle.addEventListener("pointerup", (e) => {
      if (!dragging) return;
      dragging = false;
      try { handle.releasePointerCapture(e.pointerId); } catch (_) {}
      syncHUDAndRects();
    });
  }

  function emit(id, event, data) {
    const payload = typeof data === "string" ? data : JSON.stringify(data ?? {});
    post({ type: "event", id: String(id || "main"), event: String(event || "event"), data: payload });
  }

  function makeSketchpad(container, opts = {}) {
    const padId = opts.id || container.closest(".canvas-card")?.dataset.id || "sketchpad";
    const wrap = document.createElement("div");
    wrap.className = "sketchpad-wrap";
    const colors = opts.colors || ["#0A0A0A", "#6B6B6B", "#DC2626", "#EA580C", "#CA8A04", "#16A34A", "#2563EB", "#7C3AED"];
    const bar = document.createElement("div");
    bar.className = "sketchpad-bar";
    let penColor = colors[0];
    let penWidth = Number(opts.strokeWidth || 3);
    let tool = "pen";
    let fillShape = false;

    const toolGroup = document.createElement("div");
    toolGroup.className = "sketchpad-group";
    const modeBtns = [];
    const modeDefs = [
      ["pen", "Pen"],
      ["highlight", "Marker"],
      ["line", "Line"],
      ["arrow", "Arrow"],
      ["rect", "Rect"],
      ["circle", "Oval"],
      ["eraser", "Eraser"]
    ];
    modeDefs.forEach(([id, label]) => {
      const b = document.createElement("button");
      b.className = "sketchpad-mode" + (id === tool ? " active" : "");
      b.textContent = label;
      b.onclick = () => {
        tool = id;
        modeBtns.forEach((m) => m.classList.remove("active"));
        b.classList.add("active");
      };
      modeBtns.push(b);
      toolGroup.appendChild(b);
    });
    const fillBtn = document.createElement("button");
    fillBtn.className = "sketchpad-mode";
    fillBtn.textContent = "Fill";
    fillBtn.title = "Fill closed shapes";
    fillBtn.onclick = () => {
      fillShape = !fillShape;
      fillBtn.classList.toggle("active", fillShape);
    };
    toolGroup.appendChild(fillBtn);
    bar.appendChild(toolGroup);

    const sep1 = document.createElement("div");
    sep1.className = "sketchpad-sep";
    bar.appendChild(sep1);

    const colorGroup = document.createElement("div");
    colorGroup.className = "sketchpad-group";
    const swatches = [];
    const colorPicker = document.createElement("input");
    colorPicker.type = "color";
    colorPicker.value = penColor;
    colorPicker.title = "Pick any color";
    colorPicker.className = "sketchpad-color-picker";

    colors.forEach((col, idx) => {
      const b = document.createElement("button");
      b.className = "sketchpad-swatch" + (idx === 0 ? " active" : "");
      b.style.background = col;
      b.onclick = () => {
        penColor = col;
        colorPicker.value = col;
        if (tool === "eraser") {
          tool = "pen";
          modeBtns.forEach((m, i) => m.classList.toggle("active", i === 0));
        }
        swatches.forEach((s) => s.classList.remove("active"));
        b.classList.add("active");
      };
      swatches.push(b);
      colorGroup.appendChild(b);
    });
    colorPicker.addEventListener("input", () => {
      penColor = colorPicker.value;
      if (tool === "eraser") {
        tool = "pen";
        modeBtns.forEach((m, i) => m.classList.toggle("active", i === 0));
      }
      swatches.forEach((s) => s.classList.remove("active"));
    });
    colorGroup.appendChild(colorPicker);
    bar.appendChild(colorGroup);

    const sep2 = document.createElement("div");
    sep2.className = "sketchpad-sep";
    bar.appendChild(sep2);

    const sizeGroup = document.createElement("div");
    sizeGroup.className = "sketchpad-group";
    const sizeSlider = document.createElement("input");
    sizeSlider.type = "range";
    sizeSlider.min = "1";
    sizeSlider.max = "24";
    sizeSlider.value = String(penWidth);
    sizeSlider.className = "sketchpad-size";
    sizeSlider.title = "Stroke width";
    const sizeLbl = document.createElement("span");
    sizeLbl.className = "sketchpad-size-lbl";
    sizeLbl.textContent = `${penWidth}px`;
    sizeSlider.addEventListener("input", () => {
      penWidth = Number(sizeSlider.value);
      sizeLbl.textContent = `${penWidth}px`;
    });
    sizeGroup.appendChild(sizeSlider);
    sizeGroup.appendChild(sizeLbl);
    bar.appendChild(sizeGroup);

    const tools = document.createElement("div");
    tools.className = "sketchpad-tool";
    const undoBtn = document.createElement("button");
    undoBtn.textContent = "Undo";
    const redoBtn = document.createElement("button");
    redoBtn.textContent = "Redo";
    const clearBtn = document.createElement("button");
    clearBtn.textContent = "Clear";
    tools.appendChild(undoBtn);
    tools.appendChild(redoBtn);
    tools.appendChild(clearBtn);
    bar.appendChild(tools);

    const c = document.createElement("canvas");
    c.className = "sketchpad-canvas";
    wrap.appendChild(bar);
    wrap.appendChild(c);
    container.innerHTML = "";
    container.appendChild(wrap);

    const ctx = c.getContext("2d");
    const strokes = [];
    const redoStack = [];
    let current = null;
    let strokeEmitTimer = null;
    const debounceMs = opts.emitDebounceMs !== undefined ? Number(opts.emitDebounceMs) : 1200;

    function cancelPendingStrokeEmit() {
      if (strokeEmitTimer !== null) {
        clearTimeout(strokeEmitTimer);
        strokeEmitTimer = null;
      }
    }

    function resize() {
      const rect = c.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const w = Math.max(100, Math.round(rect.width));
      const h = Math.max(100, Math.round(rect.height));
      if (c.width === w * dpr && c.height === h * dpr) return;
      c.width = w * dpr;
      c.height = h * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      redraw();
    }

    function renderItem(st) {
      if (!st.pts || st.pts.length < 2) return;
      ctx.save();
      ctx.globalAlpha = st.alpha !== undefined ? st.alpha : 1;
      ctx.strokeStyle = st.color;
      ctx.fillStyle = st.color;
      ctx.lineWidth = st.width;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";

      if (st.kind === "pen" || st.kind === "highlight" || st.kind === "eraser") {
        ctx.beginPath();
        ctx.moveTo(st.pts[0][0], st.pts[0][1]);
        for (let i = 1; i < st.pts.length; i++) {
          ctx.lineTo(st.pts[i][0], st.pts[i][1]);
        }
        ctx.stroke();
      } else {
        const [x0, y0] = st.pts[0];
        const [x1, y1] = st.pts[st.pts.length - 1];
        if (st.kind === "line" || st.kind === "arrow") {
          ctx.beginPath();
          ctx.moveTo(x0, y0);
          ctx.lineTo(x1, y1);
          ctx.stroke();
          if (st.kind === "arrow") {
            const ang = Math.atan2(y1 - y0, x1 - x0);
            const head = Math.max(10, st.width * 3.2);
            ctx.beginPath();
            ctx.moveTo(x1, y1);
            ctx.lineTo(x1 - head * Math.cos(ang - 0.45), y1 - head * Math.sin(ang - 0.45));
            ctx.moveTo(x1, y1);
            ctx.lineTo(x1 - head * Math.cos(ang + 0.45), y1 - head * Math.sin(ang + 0.45));
            ctx.stroke();
          }
        } else if (st.kind === "rect") {
          const rx = Math.min(x0, x1), ry = Math.min(y0, y1);
          const rw = Math.abs(x1 - x0), rh = Math.abs(y1 - y0);
          if (st.fill) {
            ctx.globalAlpha = 0.18;
            ctx.fillRect(rx, ry, rw, rh);
            ctx.globalAlpha = 1;
          }
          ctx.strokeRect(rx, ry, rw, rh);
        } else if (st.kind === "circle") {
          const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
          const rx = Math.max(1, Math.abs(x1 - x0) / 2), ry = Math.max(1, Math.abs(y1 - y0) / 2);
          ctx.beginPath();
          ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
          if (st.fill) {
            ctx.globalAlpha = 0.18;
            ctx.fill();
            ctx.globalAlpha = 1;
          }
          ctx.stroke();
        }
      }
      ctx.restore();
    }

    function redraw() {
      ctx.clearRect(0, 0, c.width, c.height);
      for (const st of strokes) renderItem(st);
    }

    c.addEventListener("pointerdown", (e) => {
      cancelPendingStrokeEmit();
      const rect = c.getBoundingClientRect();
      const pt = [e.clientX - rect.left, e.clientY - rect.top];
      const isEraser = tool === "eraser";
      const isHl = tool === "highlight";
      current = {
        kind: tool,
        color: isEraser ? "#FFFFFF" : penColor,
        width: isEraser ? Math.max(14, penWidth * 2.5) : isHl ? Math.max(12, penWidth * 3.5) : penWidth,
        alpha: isHl ? 0.3 : 1,
        fill: fillShape,
        pts: [pt, pt]
      };
      redoStack.length = 0;
      strokes.push(current);
      c.setPointerCapture(e.pointerId);
    });
    c.addEventListener("pointermove", (e) => {
      if (!current) return;
      const rect = c.getBoundingClientRect();
      const pt = [e.clientX - rect.left, e.clientY - rect.top];
      if (current.kind === "pen" || current.kind === "highlight" || current.kind === "eraser") {
        current.pts.push(pt);
      } else {
        current.pts[1] = pt;
      }
      redraw();
    });
    c.addEventListener("pointerup", (e) => {
      if (!current) return;
      current = null;
      try { c.releasePointerCapture(e.pointerId); } catch (_) {}
      if (opts.emitOnStroke !== false) {
        cancelPendingStrokeEmit();
        if (debounceMs <= 0) {
          emit(padId, "stroke_end", { strokes: strokes.length });
        } else {
          strokeEmitTimer = setTimeout(() => {
            strokeEmitTimer = null;
            emit(padId, "stroke_end", { strokes: strokes.length });
          }, debounceMs);
        }
      }
    });
    undoBtn.onclick = () => {
      cancelPendingStrokeEmit();
      if (strokes.length > 0) {
        redoStack.push(strokes.pop());
        redraw();
      }
    };
    redoBtn.onclick = () => {
      cancelPendingStrokeEmit();
      if (redoStack.length > 0) {
        strokes.push(redoStack.pop());
        redraw();
      }
    };
    clearBtn.onclick = () => {
      cancelPendingStrokeEmit();
      strokes.length = 0;
      redoStack.length = 0;
      redraw();
      emit(padId, "sketchpad_cleared", {});
    };
    requestAnimationFrame(resize);
    new ResizeObserver(resize).observe(wrap);
    return { canvas: c, ctx, strokes, clear: () => { strokes.length = 0; redoStack.length = 0; redraw(); } };
  }

  function applyStyle(id, styles) {
    const rec = cards.get(id);
    const target = rec ? rec.el : drawItems.get(id);
    if (!target || !styles) return false;
    for (const [k, v] of Object.entries(styles)) {
      if (k === "bg" || k === "background") target.style.background = v;
      else if (k === "color") target.style.color = v;
      else target.style[k] = v;
    }
    return true;
  }

  function setBackdrop(css) {
    const val = String(css || "").trim();
    if (!val || val === "none" || val === "transparent") {
      backdrop.style.background = "transparent";
      backdrop.style.backdropFilter = "none";
      backdrop.style.webkitBackdropFilter = "none";
      hasBackdrop = false;
    } else {
      backdrop.style.background = val;
      hasBackdrop = true;
    }
    syncHUDAndRects();
    return "backdrop updated";
  }

  const canvasAPI = {
    get width() { return dims.logW; },
    get height() { return dims.logH; },
    toPx,
    boxToPx,
    draw,
    remove: removeItem,
    clear: clearAll,
    emit,
    markdown,
    renderMath,
    makeSketchpad,
    style: applyStyle,
    setBackdrop,
    mount: (spec) => runCanvasOp({ action: "mount", ...spec }),
    patch: (id, spec) => runCanvasOp({ action: "patch", id, ...spec })
  };
  window.canvas = canvasAPI;

  async function runJS(code, el, id) {
    // Wrap user code in an inner lexical block so `const el = ...` / `let canvas = ...`
    // safely shadows parameters instead of throwing `SyntaxError: Cannot declare a const variable twice`.
    const fn = new Function("el", "canvas", "emit", `{\n${code}\n}`);
    const res = fn(el, canvasAPI, (ev, data) => emit(id, ev, data));
    const awaited = res && typeof res.then === "function" ? await res : res;
    if (awaited === undefined || awaited === null) return null;
    return typeof awaited === "string" ? awaited : JSON.stringify(awaited);
  }

  async function runCanvasOp(spec) {
    const action = String(spec.action || "").toLowerCase();
    const id = spec.id || "main";
    if (action === "clear") {
      clearAll();
      return "cleared canvas";
    }
    if (action === "remove") {
      removeItem(id);
      return `removed #${id}`;
    }
    if (action === "backdrop") {
      return setBackdrop(spec.css);
    }
    if (action === "eval") {
      const rec = cards.get(id);
      const target = rec ? rec.body : (drawItems.get(id) || stage);
      const out = await runJS(spec.js || "", target, id);
      syncHUDAndRects();
      return out || `eval ok (#${id})`;
    }
    if (action === "mount" || action === "patch") {
      let rec = cards.get(id);
      if (action === "mount" || !rec) {
        removeItem(id);
        const card = document.createElement("div");
        card.className = "canvas-card";
        card.dataset.id = id;
        if (id && !document.getElementById(id)) {
          card.id = id;
        }
        const interactive = spec.interactive !== undefined && spec.interactive !== null ? !!spec.interactive : true;
        const frameless = spec.frameless !== undefined && spec.frameless !== null
          ? !!spec.frameless
          : (!interactive && !spec.title);
        if (frameless) card.classList.add("frameless");
        card.dataset.interactive = interactive ? "true" : "false";
        const box = spec.box || (frameless ? [0, 0, 1000, 1000] : [560, 60, 970, 900]);
        const r = boxToPx(box);
        card.style.left = r.x + "px";
        card.style.top = r.y + "px";
        card.style.width = r.w + "px";
        card.style.height = r.h + "px";

        const draggable = spec.draggable !== undefined && spec.draggable !== null ? !!spec.draggable : (!frameless && !!spec.title);
        if (!frameless && (spec.title || draggable)) {
          const header = document.createElement("div");
          header.className = "canvas-card-header";
          const titleSpan = document.createElement("span");
          titleSpan.className = "canvas-card-title";
          titleSpan.textContent = spec.title || id;
          const btns = document.createElement("div");
          btns.className = "canvas-card-btns";
          const closeBtn = document.createElement("button");
          closeBtn.className = "canvas-card-btn";
          closeBtn.innerHTML = "&times;";
          closeBtn.title = "Close";
          closeBtn.onclick = () => {
            removeItem(id);
            emit(id, "closed", {});
          };
          btns.appendChild(closeBtn);
          header.appendChild(titleSpan);
          header.appendChild(btns);
          card.appendChild(header);
          if (draggable) makeDraggable(card, header);
        }

        const body = document.createElement("div");
        body.className = "canvas-card-body";
        card.appendChild(body);
        card.addEventListener("pointerdown", () => {
          if (card.dataset.interactive === "true") post({ type: "focus" });
        });
        stage.appendChild(card);

        let styleEl = null;
        if (spec.css) {
          styleEl = document.createElement("style");
          styleEl.textContent = spec.css;
          document.head.appendChild(styleEl);
        }
        rec = { el: card, body, styleEl };
        cards.set(id, rec);
      } else {
        if (spec.box) {
          const r = boxToPx(spec.box);
          rec.el.style.left = r.x + "px";
          rec.el.style.top = r.y + "px";
          rec.el.style.width = r.w + "px";
          rec.el.style.height = r.h + "px";
        }
        if (spec.interactive !== undefined && spec.interactive !== null) {
          rec.el.dataset.interactive = spec.interactive ? "true" : "false";
        }
        if (spec.frameless !== undefined && spec.frameless !== null) {
          rec.el.classList.toggle("frameless", !!spec.frameless);
        }
        if (spec.title) {
          const t = rec.el.querySelector(".canvas-card-title");
          if (t) t.textContent = spec.title;
        }
        if (spec.css) {
          if (!rec.styleEl) {
            rec.styleEl = document.createElement("style");
            document.head.appendChild(rec.styleEl);
          }
          rec.styleEl.textContent = spec.css;
        }
      }
      if (spec.html !== undefined && spec.html !== null) {
        rec.body.innerHTML = spec.html;
      }
      let out = null;
      if (spec.js) {
        out = await runJS(spec.js, rec.body, id);
      }
      syncHUDAndRects();
      return out || `${action}ed #${id}`;
    }
    throw new Error("unknown canvas action: " + action);
  }

  function syncHUDAndRects() {
    const any = drawItems.size > 0 || cards.size > 0 || hasBackdrop;
    hud.style.display = any ? "flex" : "none";
    const rects = [];
    for (const rec of cards.values()) {
      if (rec.el.dataset.interactive === "true") {
        const b = rec.el.getBoundingClientRect();
        if (b.width > 0 && b.height > 0) {
          rects.push([b.left, b.top, b.width, b.height]);
        }
      }
    }
    let hudRect = [0, 0, 0, 0];
    if (any) {
      const hb = hud.getBoundingClientRect();
      hudRect = [hb.left, hb.top, hb.width, hb.height];
    }
    post({ type: "rects", rects, hud: hudRect, passthrough: passthroughLocked });
  }

  hudPass.onclick = () => {
    passthroughLocked = !passthroughLocked;
    hudPass.classList.toggle("locked", passthroughLocked);
    hudPass.textContent = passthroughLocked ? "Pass-through ON" : "Pass-through";
    syncHUDAndRects();
  };
  hudClear.onclick = () => {
    clearAll();
    emit("canvas", "user_cleared", {});
  };

  window.addEventListener("resize", () => {
    dims.logW = window.innerWidth;
    dims.logH = window.innerHeight;
    syncHUDAndRects();
  });

  const isTextField = (el) =>
    !!el && (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.isContentEditable);
  document.addEventListener("focusin", (e) => {
    if (isTextField(e.target)) post({ type: "input_focus", focused: true });
  });
  document.addEventListener("focusout", (e) => {
    if (isTextField(e.target)) {
      setTimeout(() => {
        post({ type: "input_focus", focused: isTextField(document.activeElement) });
      }, 0);
    }
  });
  window.addEventListener("blur", () => post({ type: "input_focus", focused: false }));

  function waitTwoFrames() {
    return new Promise((resolve) => {
      let done = false;
      const finish = () => { if (!done) { done = true; resolve(); } };
      setTimeout(finish, 40);
      requestAnimationFrame(() => requestAnimationFrame(finish));
    });
  }

  window.__hostDispatch = async (raw) => {
    let msg;
    try {
      msg = JSON.parse(raw);
    } catch (e) {
      post({ type: "ack", req: 0, ok: false, error: "bad json: " + String(e) });
      return;
    }
    const req = msg.req || 0;
    try {
      let output = null;
      if (msg.cmd === "ping") {
        output = "pong";
      } else if (msg.cmd === "dims") {
        dims = {
          picW: Number(msg.pic_w || window.innerWidth),
          picH: Number(msg.pic_h || window.innerHeight),
          capW: Number(msg.cap_w || window.innerWidth),
          capH: Number(msg.cap_h || window.innerHeight),
          logW: Number(msg.log_w || window.innerWidth),
          logH: Number(msg.log_h || window.innerHeight)
        };
        syncHUDAndRects();
      } else if (msg.cmd === "clear") {
        clearAll();
        output = "cleared canvas";
      } else if (msg.cmd === "draw") {
        output = draw(msg.spec || {});
      } else if (msg.cmd === "canvas") {
        output = await runCanvasOp(msg.spec || {});
      } else {
        throw new Error("unknown cmd: " + msg.cmd);
      }
      await waitTwoFrames();
      syncHUDAndRects();
      const ack = { type: "ack", req, ok: true };
      if (output !== null && output !== undefined && String(output).length > 0) {
        ack.output = String(output);
      }
      post(ack);
    } catch (e) {
      post({ type: "ack", req, ok: false, error: String(e && e.message ? e.message : e) });
    }
  };

  setTimeout(() => {
    syncHUDAndRects();
    post({ type: "ready" });
  }, 0);
})();
</script>
</body>
</html>
"""#
}

// Parse simple CLI args: [--display-index N] [--headless]
var displayIndex = 0
var headless = false
let args = CommandLine.arguments
var i = 1
while i < args.count {
    if args[i] == "--display-index", i + 1 < args.count {
        displayIndex = Int(args[i + 1]) ?? 0
        i += 2
    } else if args[i] == "--headless" {
        headless = true
        i += 1
    } else {
        i += 1
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let controller = OverlayController(displayIndex: displayIndex, headless: headless)
app.delegate = controller
app.run()
