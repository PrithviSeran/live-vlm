//! End-to-end TLS 1.3 WSS `/v1/stream` + Ed25519 JWT + Sticky Reconnect + Heartbeat tests (Stage M5).
#![cfg(feature = "server")]

mod common;

use ed25519_dalek::SigningKey;
use engine::health::{BootProgress, BootStage};
use engine::server::auth::{JwtClaims, JwtVerifier, sign_jwt};
use engine::server::heartbeat::spawn_heartbeat_task;
use engine::server::scheduler::{MultiUserScheduler, SchedulerConfig};
use engine::server::ws::{WssServerConfig, spawn_wss_server};
use engine::stream::{Out, Settings};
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
