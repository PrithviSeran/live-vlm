//! End-to-end TLS 1.3 WSS `/v1/stream` + Ed25519 JWT + Sticky Reconnect + Heartbeat tests (Stage M5).
#![cfg(feature = "server")]

mod common;

use ed25519_dalek::SigningKey;
use engine::health::{BootProgress, BootStage};
use engine::server::auth::{JwtClaims, JwtVerifier, sign_jwt};
use engine::server::heartbeat::spawn_heartbeat_task;
use engine::server::scheduler::{AttachError, AttachOutcome, MultiUserScheduler, SchedulerConfig};
use engine::server::stt_pool::SttOutput;
use engine::server::ws::{WssServerConfig, spawn_wss_server};
use engine::stream::{Event, Out, Settings};
use engine::tokenizer::Tokenizer;
use engine::vision::Vision;
use engine::wire::{ToEngine, decode_frame, encode_frame};
use futures_util::{SinkExt, StreamExt};
use rustls::pki_types::{CertificateDer, ServerName};
use rustls::{ClientConfig, RootCertStore};
use std::io::BufReader;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio_rustls::TlsConnector;
use tokio_tungstenite::client_async;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue;

fn now_unix() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs()
}

fn make_claims(sub: &str, sid: &str, pod_id: &str, jti: &str, resume: bool, ttl: u64) -> JwtClaims {
    let now = now_unix();
    JwtClaims {
        iss: "https://api.test.local".into(),
        sub: sub.into(),
        sid: sid.into(),
        pod_id: pod_id.into(),
        jti: jti.into(),
        iat: now,
        exp: now + ttl,
        tier: "pro".into(),
        resume,
        trace_opt_in: false,
        max_idle_s: 120,
    }
}

#[test]
fn ed25519_jwt_validation_replay_and_ttl_enforcement() {
    let sk = SigningKey::from_bytes(&[7u8; 32]);
    let verifier = JwtVerifier::from_verifying_key(
        sk.verifying_key(),
        Some("https://api.test.local".into()),
        Some("pod-abc".into()),
    );

    // 1. Valid token passes once, then replay of same `jti` is rejected.
    let c = make_claims("u1", "s1", "pod-abc", "jti-1", false, 120);
    let tok = sign_jwt(&sk, &c).unwrap();
    let verified = verifier.verify(&tok).unwrap();
    assert_eq!(verified.sub, "u1");
    assert!(verifier.verify(&tok).is_err(), "replayed jti must be rejected");

    // 2. Wrong pod_id rejected.
    let wrong_pod = sign_jwt(&sk, &make_claims("u1", "s1", "pod-other", "jti-2", false, 120)).unwrap();
    assert!(verifier.verify(&wrong_pod).is_err());

    // 3. TTL > 300 s rejected.
    let long_ttl = sign_jwt(&sk, &make_claims("u1", "s1", "pod-abc", "jti-3", false, 600)).unwrap();
    assert!(verifier.verify(&long_ttl).is_err());

    // 4. Expired token rejected.
    let mut exp_c = make_claims("u1", "s1", "pod-abc", "jti-4", false, 60);
    exp_c.iat -= 120;
    exp_c.exp -= 120;
    let expired = sign_jwt(&sk, &exp_c).unwrap();
    assert!(verifier.verify(&expired).is_err());

    // 5. Tampered signature rejected.
    let other_sk = SigningKey::from_bytes(&[9u8; 32]);
    let forged = sign_jwt(&other_sk, &make_claims("u1", "s1", "pod-abc", "jti-5", false, 60)).unwrap();
    assert!(verifier.verify(&forged).is_err());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn wss_tls_two_concurrent_users_auth_503_sticky_reconnect_and_heartbeat() {
    // Generate self-signed cert for localhost.
    let cert_key = rcgen::generate_simple_self_signed(vec!["localhost".into(), "127.0.0.1".into()]).unwrap();
    let cert_pem = cert_key.cert.pem();
    let key_pem = cert_key.key_pair.serialize_pem();
    let tmp = std::env::temp_dir().join(format!("engine_wss_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let cert_path = tmp.join("cert.pem");
    let key_path = tmp.join("key.pem");
    std::fs::write(&cert_path, &cert_pem).unwrap();
    std::fs::write(&key_path, &key_pem).unwrap();

    // Build client TLS connector trusting the generated cert.
    let mut roots = RootCertStore::empty();
    let certs: Vec<CertificateDer<'static>> = rustls_pemfile::certs(&mut BufReader::new(cert_pem.as_bytes()))
        .collect::<Result<_, _>>()
        .unwrap();
    for c in certs {
        roots.add(c).unwrap();
    }
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let client_tls = Arc::new(
        ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_root_certificates(roots)
            .with_no_client_auth(),
    );
    let connector = TlsConnector::from(client_tls);

    // Load tiny model + 2-slot MultiUserScheduler.
    let t = common::tiny();
    let vision = Arc::new(Vision::load(&t.config, &t.weights).unwrap());
    let model = Arc::new(t.model);
    let tok = Arc::new(Tokenizer::load(&common::assets("qwen4")).unwrap());
    let system = tok.text("System.");
    let settings = Settings { max_thought: 2, quiet_when_idle: true, ..Settings::default() };
    let mut scfg = SchedulerConfig::with_defaults(system, t.config.image_token_id, settings);
    scfg.max_slots = 2;
    scfg.slot_kv_cap = 512;
    scfg.snapshot_keep = 4;
    scfg.prefill_chunk = 16;
    scfg.reconnect_grace_s = 30;
    let scheduler = MultiUserScheduler::new(model, Some(vision), tok, scfg).unwrap();

    let sk = SigningKey::from_bytes(&[42u8; 32]);
    let verifier = Arc::new(JwtVerifier::from_verifying_key(
        sk.verifying_key(),
        Some("https://api.test.local".into()),
        Some("pod-test".into()),
    ));
    let progress = Arc::new(BootProgress::new("pod-test".into(), "test-sha".into(), 2));
    progress.set_stage(BootStage::Ready);

    let handle = spawn_wss_server(
        WssServerConfig {
            bind: "127.0.0.1:0".parse().unwrap(),
            tls_cert: cert_path.clone(),
            tls_key: key_path.clone(),
            verifier,
            progress: progress.clone(),
            drain_timeout: Duration::from_secs(2),
        },
        scheduler,
        None,
        None,
    )
    .await
    .unwrap();
    let addr = handle.local_addr;

    // Helper to connect a TLS WSS client with an optional Bearer JWT.
    let connect = |token: Option<String>| {
        let connector = connector.clone();
        async move {
            let tcp = TcpStream::connect(addr).await.unwrap();
            let tls = connector
                .connect(ServerName::try_from("localhost").unwrap(), tcp)
                .await
                .unwrap();
            let mut req = format!("wss://localhost:{}/v1/stream", addr.port())
                .into_client_request()
                .unwrap();
            if let Some(t) = token {
                req.headers_mut()
                    .insert("Authorization", HeaderValue::from_str(&format!("Bearer {t}")).unwrap());
            }
            client_async(req, tls).await
        }
    };

    // 1. Missing JWT -> HTTP 401.
    assert!(connect(None).await.is_err(), "unauthenticated upgrade must fail with 401");

    // 2. Connect 2 simultaneous authenticated clients.
    let tok1 = sign_jwt(&sk, &make_claims("alice", "sid-a", "pod-test", "jti-a1", false, 120)).unwrap();
    let tok2 = sign_jwt(&sk, &make_claims("bob", "sid-b", "pod-test", "jti-b1", false, 120)).unwrap();
    let (mut ws1, _) = connect(Some(tok1)).await.unwrap();
    let (mut ws2, _) = connect(Some(tok2)).await.unwrap();

    // Both receive `Out::Hello` immediately.
    let msg1 = ws1.next().await.unwrap().unwrap();
    let (out1, _) = decode_frame::<Out>(&msg1.into_data()).unwrap();
    assert_eq!(out1, Out::Hello);
    let msg2 = ws2.next().await.unwrap().unwrap();
    let (out2, _) = decode_frame::<Out>(&msg2.into_data()).unwrap();
    assert_eq!(out2, Out::Hello);

    // 3. 3rd client while both slots are active -> rejected with HTTP 503.
    let tok3 = sign_jwt(&sk, &make_claims("charlie", "sid-c", "pod-test", "jti-c1", false, 120)).unwrap();
    assert!(connect(Some(tok3)).await.is_err(), "3rd concurrent user must be rejected when max_slots=2");

    // 4. Both users send `ToEngine::Typed` and receive model output simultaneously!
    ws1.send(Message::Binary(encode_frame(&ToEngine::Typed("Hi from Alice".into()), &[]).unwrap().into()))
        .await
        .unwrap();
    ws2.send(Message::Binary(encode_frame(&ToEngine::Typed("Hi from Bob".into()), &[]).unwrap().into()))
        .await
        .unwrap();

    let mut got1 = false;
    let mut got2 = false;
    for _ in 0..40 {
        if !got1
            && let Ok(Some(Ok(Message::Binary(b)))) = tokio::time::timeout(Duration::from_millis(500), ws1.next()).await
            && let Ok((o, _)) = decode_frame::<Out>(&b)
            && !matches!(o, Out::Hello)
        {
            got1 = true;
        }
        if !got2
            && let Ok(Some(Ok(Message::Binary(b)))) = tokio::time::timeout(Duration::from_millis(500), ws2.next()).await
            && let Ok((o, _)) = decode_frame::<Out>(&b)
            && !matches!(o, Out::Hello)
        {
            got2 = true;
        }
        if got1 && got2 {
            break;
        }
    }
    assert!(got1 && got2, "both simultaneous WSS clients must receive model outputs (got1={got1}, got2={got2})");

    // 5. Sticky reconnect: Alice drops connection, reconnects with `resume: true` + fresh `jti` -> succeeds even with 0 free slots!
    drop(ws1);
    tokio::time::sleep(Duration::from_millis(120)).await;
    let snap_detached = progress.snapshot();
    assert_eq!(snap_detached.capacity.held_slots, 1, "Alice's slot must be held in Detached grace window");

    let tok1_resume = sign_jwt(&sk, &make_claims("alice", "sid-a", "pod-test", "jti-a2", true, 120)).unwrap();
    let (mut ws1_re, _) = connect(Some(tok1_resume)).await.unwrap();
    let msg1_re = ws1_re.next().await.unwrap().unwrap();
    let (out1_re, _) = decode_frame::<Out>(&msg1_re.into_data()).unwrap();
    assert_eq!(out1_re, Out::Hello);

    // 6. Control Plane heartbeat task posts valid unified JSON snapshot.
    let hb_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let hb_addr = hb_listener.local_addr().unwrap();
    let hb_stop = Arc::new(AtomicBool::new(false));
    let hb_task = spawn_heartbeat_task(
        format!("http://{hb_addr}/internal/pods/pod-test/heartbeat"),
        progress.clone(),
        Some("secret-tok".into()),
        Duration::from_millis(100),
        hb_stop.clone(),
    )
    .unwrap();

    let (mut hb_conn, _) = tokio::time::timeout(Duration::from_secs(2), hb_listener.accept())
        .await
        .unwrap()
        .unwrap();
    let mut buf = Vec::new();
    let mut tmp_b = [0u8; 4096];
    for _ in 0..8 {
        let n = tokio::time::timeout(Duration::from_millis(500), hb_conn.read(&mut tmp_b))
            .await
            .unwrap()
            .unwrap();
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp_b[..n]);
        if String::from_utf8_lossy(&buf).contains("\"status\":\"ready\"") {
            break;
        }
    }
    let req_txt = String::from_utf8_lossy(&buf);
    assert!(req_txt.starts_with("POST /internal/pods/pod-test/heartbeat HTTP/1.1"));
    assert!(req_txt.contains("Authorization: Bearer secret-tok"));
    assert!(req_txt.contains("\"status\":\"ready\""), "got heartbeat request:\n{req_txt}");
    let _ = hb_conn.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n").await;
    hb_stop.store(true, Ordering::Release);
    hb_task.abort();

    // Clean disconnect + drain shutdown.
    drop(ws1_re);
    drop(ws2);
    handle.drain_and_shutdown(Duration::from_millis(300), &progress).await;
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn scheduler_solo_unchunked_prefill_tiny_bypass_and_resume_not_found() {
    let t = common::tiny();
    let vision = Arc::new(Vision::load(&t.config, &t.weights).unwrap());
    let model = Arc::new(t.model);
    let tok = Arc::new(Tokenizer::load(&common::assets("qwen4")).unwrap());
    let system = tok.text("System.");
    let settings = Settings { max_thought: 4, quiet_when_idle: true, ..Settings::default() };

    let mut scfg = SchedulerConfig::with_defaults(system, t.config.image_token_id, settings);
    scfg.max_slots = 2;
    scfg.slot_kv_cap = 512;
    scfg.snapshot_keep = 4;
    scfg.prefill_chunk = 8; // small chunk (larger than 5-tok open() scaffold, smaller than 25-tok prompt)
    scfg.decode_burst = 8;
    scfg.reconnect_grace_s = 10;

    let mut sched = MultiUserScheduler::new(model, Some(vision), tok, scfg).unwrap();
    let t0 = std::time::Instant::now();

    // 1. `resume: true` on non-existent session must return `AttachError::ResumeNotFound` (never silently claim fresh slot!).
    let err = sched
        .attach("ghost".into(), "sid-missing".into(), true, Some(60), false, t0)
        .unwrap_err();
    assert_eq!(err.downcast_ref::<AttachError>(), Some(&AttachError::ResumeNotFound));
    assert_eq!(sched.free_slots(), 2);

    // 2. Solo user (`active_slots == 1`): bypasses `prefill_chunk = 4` and prefills a >20-token prompt in 1 tick!
    let AttachOutcome::Fresh { slot_id: s0 } = sched
        .attach("alice".into(), "sid-a".into(), false, Some(120), false, t0)
        .unwrap()
    else {
        panic!("expected Fresh slot");
    };
    let long_prompt = "This is a much longer user message with well over twenty tokens to verify solo unchunked prefill bypass.";
    sched.deliver(s0, Event::Typed(long_prompt.into()), t0, 0.1, None).unwrap();
    let (worked, _) = sched.tick(t0, 0.1).unwrap();
    assert!(worked);
    assert!(
        !sched.slot_stream(s0).unwrap().mind().has_pending_prefill(),
        "solo active_slots == 1 must bypass prefill_chunk and finish prefill in 1 pass"
    );

    // 3. Attach 2nd user (`active_slots == 2`): long prompt MUST chunk, while tiny `Event::Word` bypasses `decode_burst`!
    let AttachOutcome::Fresh { slot_id: s1 } = sched
        .attach("bob".into(), "sid-b".into(), false, Some(120), false, t0)
        .unwrap()
    else {
        panic!("expected Fresh slot");
    };
    // Advance s0 into active decoding (`is_decoding_next() == true`, `has_pending_prefill() == false`).
    let (w_open, _) = sched.tick(t0, 0.12).unwrap();
    assert!(w_open);
    assert!(!sched.slot_stream(s0).unwrap().mind().has_pending_prefill());
    assert!(sched.slot_stream(s0).unwrap().is_decoding_next());

    // Deliver a single spoken word to s1: tiny text prefill must bypass `decode_burst = 8` immediately on next tick!
    let s1_toks_before = sched.slot_stream(s1).unwrap().mind().session().tokens();
    let s0_gen_before = sched.slot_tokens_generated(s0);
    sched.deliver(s1, Event::Word("hello".into()), t0, 0.13, None).unwrap();
    let (w_tiny, _) = sched.tick(t0, 0.13).unwrap();
    assert!(w_tiny);
    assert_eq!(
        sched.slot_tokens_generated(s0),
        s0_gen_before,
        "sibling decode must yield immediately to tiny Event::Word prefill"
    );
    assert!(
        sched.slot_stream(s1).unwrap().mind().session().tokens() > s1_toks_before,
        "tiny Event::Word prefill must bypass decode_burst ahead of sibling decode"
    );

    // Deliver a long typed prompt to s1 while `active_slots == 2`: MUST use `prefill_chunk = 4`!
    sched.deliver(s1, Event::Typed(long_prompt.into()), t0, 0.15, None).unwrap();
    // Run ticks until s1 starts prefilling its long prompt (at most `decode_burst + 2` ticks).
    let mut saw_chunked = false;
    for step in 0..16 {
        let _ = sched.tick(t0, 0.16 + step as f64 * 0.01).unwrap();
        if sched.slot_stream(s1).unwrap().mind().has_pending_prefill() {
            saw_chunked = true;
            break;
        }
    }
    assert!(saw_chunked, "multi-user long prefill must remain chunked at prefill_chunk");

    // 4. Detach s1 and expire past `reconnect_grace_s = 10` -> `resume: true` must return `ResumeNotFound`!
    let t_det = t0 + Duration::from_secs(1);
    sched.detach(s1, t_det).unwrap();
    let err_exp = sched
        .attach("bob".into(), "sid-b".into(), true, Some(120), false, t_det + Duration::from_secs(15))
        .unwrap_err();
    assert_eq!(err_exp.downcast_ref::<AttachError>(), Some(&AttachError::ResumeNotFound));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn wss_503_preserves_jti_forwards_controls_passive_frame_and_instant_stt() {
    let cert_key = rcgen::generate_simple_self_signed(vec!["localhost".into(), "127.0.0.1".into()]).unwrap();
    let cert_pem = cert_key.cert.pem();
    let key_pem = cert_key.key_pair.serialize_pem();
    let tmp = std::env::temp_dir().join(format!("engine_wss_fixes_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let cert_path = tmp.join("cert.pem");
    let key_path = tmp.join("key.pem");
    std::fs::write(&cert_path, &cert_pem).unwrap();
    std::fs::write(&key_path, &key_pem).unwrap();

    let mut roots = RootCertStore::empty();
    let certs: Vec<CertificateDer<'static>> = rustls_pemfile::certs(&mut BufReader::new(cert_pem.as_bytes()))
        .collect::<Result<_, _>>()
        .unwrap();
    for c in certs {
        roots.add(c).unwrap();
    }
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let client_tls = Arc::new(
        ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_root_certificates(roots)
            .with_no_client_auth(),
    );
    let connector = TlsConnector::from(client_tls);

    let t = common::tiny();
    let vision = Arc::new(Vision::load(&t.config, &t.weights).unwrap());
    let unit = vision.unit();
    let model = Arc::new(t.model);
    let tok = Arc::new(Tokenizer::load(&common::assets("qwen4")).unwrap());
    let system = tok.text("System.");
    let settings = Settings {
        max_thought: 2,
        quiet_when_idle: false,
        allow_zoom: true,
        frame_mode: engine::stream::FrameMode::Regions,
        ..Settings::default()
    };
    let mut scfg = SchedulerConfig::with_defaults(system, t.config.image_token_id, settings);
    scfg.max_slots = 1;
    scfg.slot_kv_cap = 512;
    scfg.snapshot_keep = 4;
    scfg.reconnect_grace_s = 1; // short grace window so slot expires quickly after disconnect
    let scheduler = MultiUserScheduler::new(model, Some(vision), tok, scfg).unwrap();

    let sk = SigningKey::from_bytes(&[77u8; 32]);
    let verifier = Arc::new(JwtVerifier::from_verifying_key(
        sk.verifying_key(),
        Some("https://api.test.local".into()),
        Some("pod-fix".into()),
    ));
    let progress = Arc::new(BootProgress::new("pod-fix".into(), "test-sha".into(), 1));
    progress.set_stage(BootStage::Ready);

    let (stt_tx, stt_rx) = std::sync::mpsc::channel::<SttOutput>();
    let handle = spawn_wss_server(
        WssServerConfig {
            bind: "127.0.0.1:0".parse().unwrap(),
            tls_cert: cert_path.clone(),
            tls_key: key_path.clone(),
            verifier,
            progress: progress.clone(),
            drain_timeout: Duration::from_secs(2),
        },
        scheduler,
        None,
        Some(stt_rx),
    )
    .await
    .unwrap();
    let addr = handle.local_addr;

    let connect = |token: String| {
        let connector = connector.clone();
        async move {
            let tcp = TcpStream::connect(addr).await.unwrap();
            let tls = connector
                .connect(ServerName::try_from("localhost").unwrap(), tcp)
                .await
                .unwrap();
            let mut req = format!("wss://localhost:{}/v1/stream", addr.port())
                .into_client_request()
                .unwrap();
            req.headers_mut()
                .insert("Authorization", HeaderValue::from_str(&format!("Bearer {token}")).unwrap());
            client_async(req, tls).await
        }
    };

    // 1. Client 1 claims the sole slot (`slot_id = 0, conn_id = 1`).
    let tok1 = sign_jwt(&sk, &make_claims("alice", "sid-1", "pod-fix", "jti-1", false, 120)).unwrap();
    let (mut ws1, _) = connect(tok1).await.unwrap();
    let msg = ws1.next().await.unwrap().unwrap();
    assert_eq!(decode_frame::<Out>(&msg.into_data()).unwrap().0, Out::Hello);

    // 2. Client 2 gets HTTP 503 while slot 0 is occupied — MUST NOT burn `jti-2`!
    let tok2 = sign_jwt(&sk, &make_claims("bob", "sid-2", "pod-fix", "jti-2", false, 120)).unwrap();
    assert!(connect(tok2.clone()).await.is_err(), "expected 503 while sole slot is full");

    // 3. Forward `NativeZoom`, `CanvasMode`, `UserInput`, and a `PassiveFrame` cleanly:
    //    PassiveFrame must ingest via `ingest_video_frame` WITHOUT triggering an assistant opening!
    ws1.send(Message::Binary(encode_frame(&ToEngine::NativeZoom { enabled: true }, &[]).unwrap().into()))
        .await
        .unwrap();
    ws1.send(Message::Binary(encode_frame(&ToEngine::CanvasMode { enabled: true }, &[]).unwrap().into()))
        .await
        .unwrap();
    ws1.send(Message::Binary(encode_frame(&ToEngine::UserInput { at: 0.1, kind: "mouse".into() }, &[]).unwrap().into()))
        .await
        .unwrap();

    let passive_img = engine::vision::Image::new(unit, unit, vec![90u8; unit * unit * 3]).unwrap();
    let passive_png = engine::recorder::encode_png(&passive_img).unwrap();
    ws1.send(Message::Binary(
        encode_frame(
            &ToEngine::Frame {
                at: 0.2,
                width: unit,
                height: unit,
                moved: None,
                squares: vec![0],
                passive: true,
                active_app: None,
            },
            &passive_png,
        )
        .unwrap()
        .into(),
    ))
    .await
    .unwrap();

    // No assistant opening (`Say`/`Think`/`End`/`Quiet`) should be emitted for a passive video frame!
    let unexpected = tokio::time::timeout(Duration::from_millis(200), ws1.next()).await;
    assert!(
        unexpected.is_err(),
        "passive frame must NOT trigger an assistant opening, got {unexpected:?}"
    );

    // 4. Direct STT wakeup (`stt-forward`): emitting `SttOutput::Word` must reach ws1 immediately!
    stt_tx
        .send(SttOutput::Word { slot_id: 0, conn_id: 1, word: "testing".into() })
        .unwrap();
    let stt_msg = tokio::time::timeout(Duration::from_millis(250), ws1.next())
        .await
        .expect("STT word should wake scheduler immediately")
        .unwrap()
        .unwrap();
    assert_eq!(decode_frame::<Out>(&stt_msg.into_data()).unwrap().0, Out::Word("testing".into()));

    // 5. Disconnect client 1, wait past `reconnect_grace_s = 1`, then reconnect with the EXACT SAME `tok2`
    //    that was transiently rejected with 503 -> MUST SUCCEED (proving `jti-2` was NOT burned)!
    drop(ws1);
    tokio::time::sleep(Duration::from_millis(1400)).await;
    let snap_free = progress.snapshot();
    assert_eq!(snap_free.capacity.used_slots, 0);
    assert_eq!(snap_free.capacity.held_slots, 0);

    let (mut ws2, _) = connect(tok2).await.expect("retrying same JWT after transient 503 must succeed");
    let msg2 = ws2.next().await.unwrap().unwrap();
    assert_eq!(decode_frame::<Out>(&msg2.into_data()).unwrap().0, Out::Hello);

    drop(ws2);
    drop(stt_tx);
    // Give Detach a moment to move slot 0 into `held_slots == 1, used_slots == 0`.
    tokio::time::sleep(Duration::from_millis(100)).await;
    let snap_held = progress.snapshot();
    assert_eq!(snap_held.capacity.used_slots, 0);
    assert_eq!(snap_held.capacity.held_slots, 1);
    // `drain_and_shutdown` must respect `held_slots` rather than exiting immediately when `used_slots == 0`.
    let t_drain = std::time::Instant::now();
    handle.drain_and_shutdown(Duration::from_millis(1600), &progress).await;
    assert!(
        t_drain.elapsed() >= Duration::from_millis(700),
        "drain_and_shutdown must respect held_slots rather than exiting immediately"
    );
    let _ = std::fs::remove_dir_all(&tmp);
}
