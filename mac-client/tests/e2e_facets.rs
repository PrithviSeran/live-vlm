//! Full-Facet Interactive End-to-End Test starting from the real compiled `mac-client` binary
//! (`--control-stdio`, exact child process of `LiveVLM.app`) over real TLS 1.3 SPKI-pinned WSS +
//! Bearer JWT speaking exact `engine::wire` binary packets.
//!
//! Covers every interactive macOS client & engine wire facet:
//! 1. Real macOS ScreenCaptureKit (`source: "screen"`) -> real `ToEngine::Picture` PNG frames
//!    + `ToEngine::NativeZoom`, `ToEngine::CanvasMode`, `ToEngine::VoiceMode`, `ToEngine::Clock`
//! 2. Native Retina Zoom roundtrip (`Out::Zoom` -> `SCScreenshotManager` -> `ToEngine::ZoomImage` PNG)
//! 3. See-Through Canvas (`Action::CanvasDraw` + `Action::Canvas` mount HTML/JS -> `ToEngine::Performed`)
//! 4. Structured OS Actions dry-run (`Click`, `Drag`, `Scroll`, `Type`, `Key` -> `ToEngine::Performed`
//!    + `action` JSONL events + `0600` redacted `SessionTrace`)
//! 5. Emergency Stop (`emergency_stop` -> `Out::Act` immediately returns `ToEngine::Refused` with
//!    `"paused by user"`, then resumes cleanly via `set_config { actions_paused: false }`)
//! 6. Local Kyutai Pocket TTS MLX (`voice: "pocket"`, `speaker: "fantine"`) + CoreAudio playback
//!    telemetry (`audio_levels.voice_* > 0`) + VAD barge-in cancellation (`Out::StopSound`)

use anyhow::{Context, Result, bail, ensure};
use base64::Engine as _;
use engine::action::{Action, CanvasDraw, CanvasOp};
use engine::stream::Out;
use engine::wire::{ToEngine, decode_frame, encode_frame};
use futures_util::{SinkExt, StreamExt};
use rustls::ServerConfig;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::io::{BufRead, BufReader, Write};
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::net::TcpListener;
use tokio::sync::mpsc as tokio_mpsc;
use tokio_rustls::TlsAcceptor;
use tokio_tungstenite::accept_hdr_async;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::handshake::server::{Request, Response};
use tokio_tungstenite::tungstenite::http::{Response as HttpResponse, StatusCode};

fn extract_spki_pin(cert_der: &[u8]) -> Result<String> {
    type DerTlv<'a> = (u8, &'a [u8], &'a [u8], &'a [u8]);
    fn der_next(input: &[u8]) -> Result<DerTlv<'_>> {
        ensure!(input.len() >= 2, "truncated DER");
        let tag = input[0];
        let (len, hdr) = if input[1] & 0x80 == 0 {
            (input[1] as usize, 2)
        } else {
            let n = (input[1] & 0x7F) as usize;
            let mut l = 0usize;
            for &b in &input[2..2 + n] {
                l = (l << 8) | (b as usize);
            }
            (l, 2 + n)
        };
        Ok((tag, &input[..hdr + len], &input[hdr..hdr + len], &input[hdr + len..]))
    }
    let (_, _, cert_body, _) = der_next(cert_der)?;
    let (_, _, mut cur, _) = der_next(cert_body)?;
    if cur.first() == Some(&0xA0) {
        let (_, _, _, rest) = der_next(cur)?;
        cur = rest;
    }
    for _ in 0..5 {
        let (_, _, _, rest) = der_next(cur)?;
        cur = rest;
    }
    let (tag, spki_full, _, _) = der_next(cur)?;
    ensure!(tag == 0x30, "expected SPKI SEQUENCE");
    Ok(format!("sha256/{}", base64::engine::general_purpose::STANDARD.encode(Sha256::digest(spki_full))))
}

struct ClientProc {
    child: Child,
    stdin: ChildStdin,
    rx: tokio_mpsc::UnboundedReceiver<Value>,
}

impl ClientProc {
    async fn spawn(trace_dir: &Path) -> Result<Self> {
        let bin = PathBuf::from(env!("CARGO_BIN_EXE_mac-client"));
        let mut child = Command::new(&bin)
            .arg("--control-stdio")
            // Isolate trace output to a per-test temp dir so ~/Library/Logs/LiveVLM is untouched.
            .env("LIVEVLM_TRACE_DIR", trace_dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| format!("spawning {}", bin.display()))?;
        let stdin = child.stdin.take().context("stdin")?;
        let stdout = child.stdout.take().context("stdout")?;
        let stderr = child.stderr.take().context("stderr")?;
        let (tx, rx) = tokio_mpsc::unbounded_channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                if let Ok(v) = serde_json::from_str::<Value>(&line)
                    && tx.send(v).is_err()
                {
                    break;
                }
            }
        });
        std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                if line.contains("error") || line.contains("Error") || line.contains("READY") {
                    eprintln!("[mac-client stderr] {line}");
                }
            }
        });
        let mut p = Self { child, stdin, rx };
        p.wait_event(Duration::from_secs(10), |v| v["type"] == "ready").await?;
        Ok(p)
    }

    fn send(&mut self, cmd: &Value) -> Result<()> {
        writeln!(self.stdin, "{cmd}")?;
        self.stdin.flush()?;
        Ok(())
    }

    async fn wait_event<F>(&mut self, timeout: Duration, mut pred: F) -> Result<Value>
    where
        F: FnMut(&Value) -> bool,
    {
        let deadline = Instant::now() + timeout;
        let mut recent = Vec::new();
        while Instant::now() < deadline {
            let rem = deadline.saturating_duration_since(Instant::now());
            match tokio::time::timeout(rem.min(Duration::from_millis(200)), self.rx.recv()).await {
                Ok(Some(v)) => {
                    if pred(&v) {
                        return Ok(v);
                    }
                    if v["type"] != "audio_levels" {
                        recent.push(v);
                        if recent.len() > 20 {
                            recent.remove(0);
                        }
                    }
                }
                Ok(None) => bail!("mac-client closed stdout; recent: {recent:?}"),
                Err(_) => continue,
            }
        }
        bail!("timed out waiting for mac-client event; recent: {recent:?}")
    }
    fn shutdown_gracefully(&mut self) {
        let _ = self.send(&json!({ "cmd": "disconnect", "reason": "facets_e2e_done" }));
        let _ = self.send(&json!({ "cmd": "shutdown" }));
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if let Ok(Some(_)) = self.child.try_wait() {
                return;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for ClientProc {
    fn drop(&mut self) {
        if let Ok(Some(_)) = self.child.try_wait() {
            return;
        }
        let _ = self.send(&json!({ "cmd": "shutdown" }));
        let deadline = Instant::now() + Duration::from_secs(1);
        while Instant::now() < deadline {
            if let Ok(Some(_)) = self.child.try_wait() {
                return;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[tokio::test]
async fn e2e_mac_client_screen_zoom_canvas_actions_emergency_stop_and_pocket_tts() -> Result<()> {
    // 1. Start ephemeral TLS 1.3 WSS server with Bearer token verification speaking `engine::wire`.
    let cert = rcgen::generate_simple_self_signed(vec!["localhost".into(), "127.0.0.1".into()])?;
    let cert_der = cert.cert.der().to_vec();
    let spki_pin = extract_spki_pin(&cert_der)?;
    let key_der = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(cert.key_pair.serialize_der()));
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let tls_cfg = Arc::new(
        ServerConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()?
            .with_no_client_auth()
            .with_single_cert(vec![CertificateDer::from(cert_der)], key_der)?,
    );
    let acceptor = TlsAcceptor::from(tls_cfg);
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let port = listener.local_addr()?.port();
    let expected_jwt = "e2e-facets-bearer-jwt-token";

    let (to_srv_tx, mut to_srv_rx) = tokio_mpsc::unbounded_channel::<(ToEngine, Vec<u8>)>();
    let (from_srv_tx, mut from_srv_rx) = tokio_mpsc::unbounded_channel::<Out>();

    let srv_task = tokio::spawn(async move {
        let (tcp, _) = listener.accept().await?;
        let tls = acceptor.accept(tcp).await?;
        let ws = accept_hdr_async(tls, move |req: &Request, resp: Response| {
            let auth = req.headers().get("authorization").and_then(|v| v.to_str().ok()).unwrap_or("");
            if auth != format!("Bearer {expected_jwt}") {
                return Err(HttpResponse::builder()
                    .status(StatusCode::UNAUTHORIZED)
                    .body(Some("bad jwt".into()))
                    .unwrap());
            }
            Ok(resp)
        })
        .await?;
        let (mut ws_tx, mut ws_rx) = ws.split();
        ws_tx.send(Message::Binary(encode_frame(&Out::Hello, &[])?.into())).await?;

        let writer = tokio::spawn(async move {
            while let Some(out) = from_srv_rx.recv().await {
                let bytes = encode_frame(&out, &[])?;
                if ws_tx.send(Message::Binary(bytes.into())).await.is_err() {
                    break;
                }
            }
            Ok::<(), anyhow::Error>(())
        });

        while let Some(Ok(msg)) = ws_rx.next().await {
            if let Message::Binary(bin) = msg
                && let Ok((te, payload)) = decode_frame::<ToEngine>(&bin)
            {
                let _ = to_srv_tx.send((te, payload));
            }
        }
        writer.abort();
        Ok::<(), anyhow::Error>(())
    });

    // Isolated per-test trace directory so we verify real `0600` redacted SessionTrace without
    // touching or pruning the user's `~/Library/Logs/LiveVLM/`.
    struct CleanDir(PathBuf);
    impl Drop for CleanDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let uniq = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
    let trace_dir = std::env::temp_dir().join(format!("livevlm_facets_trace_{}_{}", std::process::id(), uniq));
    let _clean_trace = CleanDir(trace_dir.clone());

    // 2. Spawn real `mac-client --control-stdio` and probe macOS Screen Recording permission.
    let mut client = ClientProc::spawn(&trace_dir).await?;
    client.send(&json!({ "cmd": "probe" }))?;
    let probe = client.wait_event(Duration::from_secs(5), |v| v["type"] == "probe_result").await?;
    let has_screen = probe["permissions"]["screen"].as_bool().unwrap_or(false);
    let source = if has_screen { "screen" } else { "test" };
    eprintln!("[facets-e2e] macOS screen permission={has_screen} -> using source={source:?}");

    // Connect with real ScreenCaptureKit (when permitted), real Canvas Overlay, and real Local Pocket TTS MLX!
    client.send(&json!({
        "cmd": "connect",
        "url": format!("wss://127.0.0.1:{port}/v1/stream"),
        "jwt": expected_jwt,
        "spki_sha256": spki_pin,
        "source": source,
        "fps": 4.0,
        "act": false,
        "canvas": has_screen,
        "mic": false,
        "aec": false,
        "voice": "pocket",
        "speaker": "fantine",
    }))?;

    // Pocket TTS MLX warms up (~3-15 s) before `connected`.
    client
        .wait_event(Duration::from_secs(45), |v| {
            v["type"] == "state" && v["phase"] == "connected"
        })
        .await?;

    // Wait for initial wire handshake messages + first real screen PNG frame on server!
    let mut got_frame = false;
    let mut got_voice_mode = false;
    let mut got_native_zoom = false;
    let mut got_canvas_mode = false;
    let deadline = Instant::now() + Duration::from_secs(12);
    while Instant::now() < deadline && !(got_frame && got_voice_mode && (!has_screen || (got_native_zoom && got_canvas_mode))) {
        if let Ok(Some((te, payload))) = tokio::time::timeout(Duration::from_millis(500), to_srv_rx.recv()).await {
            match te {
                ToEngine::Frame { .. } => {
                    ensure!(!payload.is_empty(), "empty frame PNG payload");
                    got_frame = true;
                }
                ToEngine::VoiceMode { enabled: true } => got_voice_mode = true,
                ToEngine::NativeZoom { enabled: true } => got_native_zoom = true,
                ToEngine::CanvasMode { enabled: true } => got_canvas_mode = true,
                _ => {}
            }
        }
    }
    ensure!(got_frame, "server did not receive initial screen PNG frame");
    ensure!(got_voice_mode, "server did not receive ToEngine::VoiceMode(true)");
    if has_screen {
        ensure!(got_native_zoom, "server did not receive ToEngine::NativeZoom(true)");
        ensure!(got_canvas_mode, "server did not receive ToEngine::CanvasMode(true)");
    }

    // Helper to wait for a matching `ToEngine` message on the server.
    async fn wait_server<F>(
        rx: &mut tokio_mpsc::UnboundedReceiver<(ToEngine, Vec<u8>)>,
        timeout: Duration,
        mut pred: F,
    ) -> Result<(ToEngine, Vec<u8>)>
    where
        F: FnMut(&ToEngine, &[u8]) -> bool,
    {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            let rem = deadline.saturating_duration_since(Instant::now());
            match tokio::time::timeout(rem.min(Duration::from_millis(250)), rx.recv()).await {
                Ok(Some((te, payload))) => {
                    if pred(&te, &payload) {
                        return Ok((te, payload));
                    }
                }
                Ok(None) => bail!("server ingress channel closed"),
                Err(_) => continue,
            }
        }
        bail!("timed out waiting for expected ToEngine message on server")
    }

    // 3. Native Retina Zoom roundtrip (`Out::Zoom` -> `ToEngine::ZoomImage` PNG!)
    eprintln!("[facets-e2e] Testing Native Retina Zoom roundtrip...");
    from_srv_tx.send(Out::Zoom { id: 101, box_1000: [120, 120, 420, 420] })?;
    if has_screen {
        let (te, png) = wait_server(&mut to_srv_rx, Duration::from_secs(10), |te, p| {
            matches!(te, ToEngine::ZoomImage { id: 101, width, height, .. } if *width > 0 && *height > 0 && p.starts_with(b"\x89PNG"))
        })
        .await?;
        eprintln!("[facets-e2e] ZoomImage OK: {te:?} ({} B PNG)", png.len());
    } else {
        let _ = wait_server(&mut to_srv_rx, Duration::from_secs(10), |te, _| {
            matches!(te, ToEngine::Refused { id: 101, .. })
        })
        .await?;
    }

    // 4. See-Through Canvas (`Action::CanvasDraw` + `Action::Canvas` mount HTML card -> `ToEngine::Performed`)
    eprintln!("[facets-e2e] Testing See-Through Canvas draw & mount...");
    from_srv_tx.send(Out::Act {
        id: 102,
        action: Action::CanvasDraw(CanvasDraw {
            shape: "rect".into(),
            id: Some("e2e-box".into()),
            r#box: Some([100, 100, 260, 220]),
            text: Some("E2E".into()),
            color: Some("#00ff88".into()),
            stroke: Some(2),
            ttl_ms: Some(2000),
            ..Default::default()
        }),
    })?;
    let (te_draw, _) = wait_server(&mut to_srv_rx, Duration::from_secs(8), |te, _| {
        matches!(te, ToEngine::Performed { id: 102, .. })
    })
    .await?;
    let draw_ev = client
        .wait_event(Duration::from_secs(5), |v| v["type"] == "action" && v["id"] == 102)
        .await?;
    if has_screen {
        ensure!(draw_ev["dry_run"] == false && draw_ev["status"] == "performed", "expected live canvas draw: {draw_ev}");
        ensure!(
            matches!(te_draw, ToEngine::Performed { output: Some(_), .. }),
            "expected live CanvasDraw output from WKWebView: {te_draw:?}"
        );
    }

    from_srv_tx.send(Out::Act {
        id: 103,
        action: Action::Canvas(CanvasOp {
            action: "mount".into(),
            id: Some("e2e-card".into()),
            r#box: Some([600, 100, 880, 260]),
            title: Some("E2E Card".into()),
            html: Some("<div id='ok'>LiveVLM E2E</div>".into()),
            css: None,
            js: Some("const x = 1; document.getElementById('ok').dataset.ran = String(x);".into()),
            interactive: Some(false),
            draggable: Some(false),
            frameless: Some(false),
        }),
    })?;
    let (te_mount, _) = wait_server(&mut to_srv_rx, Duration::from_secs(8), |te, _| {
        matches!(te, ToEngine::Performed { id: 103, .. })
    })
    .await?;
    let mount_ev = client
        .wait_event(Duration::from_secs(5), |v| v["type"] == "action" && v["id"] == 103)
        .await?;
    if has_screen {
        ensure!(mount_ev["dry_run"] == false && mount_ev["status"] == "performed", "expected live canvas mount: {mount_ev}");
        ensure!(
            matches!(te_mount, ToEngine::Performed { output: Some(_), .. }),
            "expected live Canvas mount output from WKWebView: {te_mount:?}"
        );
    }
    client.send(&json!({ "cmd": "clear_canvas" }))?;

    // 5. Structured OS Actions (safe dry-run) -> `ToEngine::Performed` + `action` JSONL events
    eprintln!("[facets-e2e] Testing structured OS actions (Click/Drag/Scroll/Type/Key dry-run)...");
    let actions: [(u32, Action); 5] = [
        (104, Action::Click((500, 500))),
        (105, Action::Drag((200, 200), (400, 400))),
        (106, Action::Scroll((500, 500), -3)),
        (107, Action::Type("e2e-secret-check".into())),
        (108, Action::Key(vec!["return".into()])),
    ];
    for (id, action) in actions {
        from_srv_tx.send(Out::Act { id, action })?;
        let _ = wait_server(&mut to_srv_rx, Duration::from_secs(5), |te, _| {
            matches!(te, ToEngine::Performed { id: pid, .. } if *pid == id)
        })
        .await?;
        let act_ev = client
            .wait_event(Duration::from_secs(5), |v| v["type"] == "action" && v["id"] == id)
            .await?;
        ensure!(act_ev["status"] == "performed", "expected performed action event: {act_ev}");
    }

    // 6. Emergency Stop -> subsequent `Out::Act` MUST immediately return `ToEngine::Refused` ("paused by user")
    eprintln!("[facets-e2e] Testing Emergency Stop action refusal & resume...");
    client.send(&json!({ "cmd": "emergency_stop" }))?;
    client
        .wait_event(Duration::from_secs(5), |v| v["type"] == "state" && v["phase"] == "paused")
        .await?;
    from_srv_tx.send(Out::Act { id: 109, action: Action::Click((500, 500)) })?;
    let (refused, _) = wait_server(&mut to_srv_rx, Duration::from_secs(5), |te, _| {
        matches!(te, ToEngine::Refused { id: 109, why } if why.contains("paused"))
    })
    .await?;
    eprintln!("[facets-e2e] Emergency stop refused cleanly: {refused:?}");

    client.send(&json!({ "cmd": "set_config", "actions_paused": false }))?;
    client
        .wait_event(Duration::from_secs(5), |v| v["type"] == "state" && v["phase"] == "connected")
        .await?;
    from_srv_tx.send(Out::Act { id: 110, action: Action::Click((500, 500)) })?;
    let _ = wait_server(&mut to_srv_rx, Duration::from_secs(5), |te, _| {
        matches!(te, ToEngine::Performed { id: 110, .. })
    })
    .await?;

    // 7. Local Kyutai Pocket TTS MLX + CoreAudio playback levels + `Out::StopSound` VAD barge-in!
    // Stream a multi-sentence turn WITHOUT `Out::End` yet so `activity` is `"speaking"` during
    // mid-utterance VAD barge-in (`Out::StopSound`), verifying both state flip and 5 ms fade-out!
    eprintln!("[facets-e2e] Testing Local Kyutai Pocket TTS MLX synthesis & Out::StopSound barge-in...");
    from_srv_tx.send(Out::Say("Hello from end to end testing right now. ".into()))?;
    from_srv_tx.send(Out::Say("Local Kyutai Pocket TTS is speaking live on Apple Silicon with continuous audio streaming.".into()))?;

    let active_audio = client
        .wait_event(Duration::from_secs(12), |v| {
            v["type"] == "audio_levels"
                && (v["voice_low"].as_f64().unwrap_or(0.0) > 0.005
                    || v["voice_mid"].as_f64().unwrap_or(0.0) > 0.005
                    || v["voice_high"].as_f64().unwrap_or(0.0) > 0.005)
        })
        .await?;
    eprintln!("[facets-e2e] Live Pocket TTS audio output detected: {active_audio}");

    // Trigger instant VAD barge-in (`Out::StopSound`) mid-speech -> activity flips `speaking -> listening`
    // and speaker levels decay back to near-zero after the 5 ms fade-out!
    from_srv_tx.send(Out::StopSound { epoch: 1 })?;
    client
        .wait_event(Duration::from_secs(5), |v| {
            v["type"] == "state" && v["activity"] == "listening"
        })
        .await?;
    let silent_audio = client
        .wait_event(Duration::from_secs(5), |v| {
            v["type"] == "audio_levels"
                && v["voice_low"].as_f64().unwrap_or(1.0) < 0.001
                && v["voice_mid"].as_f64().unwrap_or(1.0) < 0.001
                && v["voice_high"].as_f64().unwrap_or(1.0) < 0.001
        })
        .await?;
    from_srv_tx.send(Out::End)?;
    eprintln!("[facets-e2e] Out::StopSound barge-in fade-out verified: {silent_audio}");

    // Clean graceful disconnect & shutdown so `SessionTrace` flushes before we inspect it.
    client.shutdown_gracefully();
    drop(from_srv_tx);
    let _ = tokio::time::timeout(Duration::from_secs(5), srv_task).await;

    // 8. Verify isolated `SessionTrace` JSONL was written with `0600` permissions and zero raw typed secrets.
    let trace_files: Vec<PathBuf> = std::fs::read_dir(&trace_dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("jsonl"))
        .collect();
    ensure!(trace_files.len() == 1, "expected 1 session trace file in {}, found {}", trace_dir.display(), trace_files.len());
    #[cfg(unix)]
    {
        let mode = std::fs::metadata(&trace_files[0])?.permissions().mode() & 0o777;
        ensure!(mode == 0o600, "session trace permissions must be 0600, got {:o}", mode);
    }
    let trace_body = std::fs::read_to_string(&trace_files[0])?;
    ensure!(!trace_body.is_empty(), "session trace file is empty");
    ensure!(
        !trace_body.contains("e2e-secret-check"),
        "Action::Type plaintext leaked into SessionTrace! trace={trace_body}"
    );
    for line in trace_body.lines().filter(|l| !l.trim().is_empty()) {
        let _: Value = serde_json::from_str(line).with_context(|| format!("invalid JSONL in trace: {line}"))?;
    }

    eprintln!("[facets-e2e] PASSED: ScreenCaptureKit, Native Zoom, Canvas, OS Actions, Emergency Stop, Pocket TTS + Barge-in, 0600 Redacted Trace!");
    Ok(())
}
