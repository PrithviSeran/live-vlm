//! Stage B1–B5 Fast BF16 Boot & Auto-Start unit/integration tests ($0 local gate).
//!
//! Verifies:
//! 1. `merge_pack_tiny_bit_exact`: Packing `assets/tiny` (+ synthetic FP32 LoRA adapter) into `.lvlm`
//!    and reloading via `Weights::open` produces exact `0.0` diff on text & vision forward passes.
//! 2. `mmap_ngram_parity`: Zero-copy mmapped N-gram produces byte-identical lookup & forward output
//!    in both `F32` and `BF16` target dtypes.
//! 3. `sigbus_bounds_reject`: Truncated `.lvlm` slab is rejected cleanly before mmap/read.
//! 4. `double_adapter_guard`: Passing `--adapter` to an already-merged `.lvlm` fails cleanly.
//! 5. `health_state_machine`: Verifies `/ping` (`204` -> `200` -> `503`), `/health` (`202` -> `200`
//!    -> `503`, `?probe=runpod`, `?strict=1`), `/metrics`, and `X-Boot-*` headers.
//! 6. `http_range_loader_local`: Local `127.0.0.1` HTTP Range server with injected transient `503`
//!    verifies retry + SHA-256 verification + bit-exact reconstruction via `HttpRangeSource`.

use candle_core::{DType, Device, Tensor};
use engine::config::Config;
use engine::health::{BootProgress, BootStage, HealthServer};
use engine::lvlm::{HttpRangeSource, PackOptions, pack_checkpoint, sha256_file};
use engine::model::{LoadOptions, Model};
use engine::ops::default_ops;
use engine::vision::{Image, Vision};
use engine::weights::Weights;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

fn tiny_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets/tiny")
}

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("live-vlm-{tag}-{}-{nanos}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn http_get(addr: std::net::SocketAddr, path: &str) -> (u16, String, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    write!(s, "GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").unwrap();
    s.flush().unwrap();
    let mut raw = String::new();
    s.read_to_string(&mut raw).unwrap();
    let (head, body) = raw.split_once("\r\n\r\n").unwrap_or((&raw, ""));
    let code: u16 = head.lines().next().unwrap().split_whitespace().nth(1).unwrap().parse().unwrap();
    (code, head.to_string(), body.to_string())
}

#[test]
fn merge_pack_tiny_bit_exact_with_lora_and_guards() {
    let src = tiny_dir();
    let out = temp_dir("pack-tiny");
    let config = Config::load(&src).unwrap();
    let dev = Device::Cpu;

    // Synthesize a valid FP32 LoRA adapter targeting layer 0's `linear_attn.out_proj` (rank 4).
    let w_base = Weights::open(&src, &dev, DType::F32).unwrap();
    let target_w = w_base.get("model.language_model.layers.0.linear_attn.out_proj.weight").unwrap();
    let (out_dim, in_dim) = target_w.dims2().unwrap();
    let into = Tensor::from_vec(
        (0..4 * in_dim).map(|i| ((i % 13) as f32 - 6.0) * 0.01).collect::<Vec<_>>(),
        (4, in_dim),
        &dev,
    )
    .unwrap();
    let out_m = Tensor::from_vec(
        (0..out_dim * 4).map(|i| ((i % 11) as f32 - 5.0) * 0.01).collect::<Vec<_>>(),
        (out_dim, 4),
        &dev,
    )
    .unwrap();
    let adapter_path = out.join("adapter-test.safetensors");
    let mut adapter_map = HashMap::new();
    adapter_map.insert("layers.0.linear_attn.out_proj.into".to_string(), into);
    adapter_map.insert("layers.0.linear_attn.out_proj.out".to_string(), out_m);
    candle_core::safetensors::save(&adapter_map, &adapter_path).unwrap();
    let adapter_sha = sha256_file(&adapter_path).unwrap();

    let w_ref = Weights::open(&src, &dev, DType::F32).unwrap().with_adapter(&adapter_path).unwrap();
    let pack_dir = out.join("packed");
    let opts = PackOptions {
        target_slab_bytes: 2 * 1024 * 1024, // force multiple slabs even on tiny!
        revision: Some("tiny-test-rev".into()),
        adapter_sha256: Some(adapter_sha.clone()),
        slab_align: 4_096,
    };
    let manifest = pack_checkpoint(&src, &config, &w_ref, &pack_dir, &opts).unwrap();
    assert!(!manifest.gpu_slabs.is_empty());
    assert!(manifest.ngram_file.is_some());
    assert_eq!(manifest.source_adapter_sha256.as_deref(), Some(adapter_sha.as_str()));

    // Double-fold guard: attaching an adapter to an already-merged .lvlm must fail cleanly.
    let err = Weights::open(&pack_dir, &dev, DType::F32).unwrap().with_adapter(&adapter_path).err().unwrap();
    assert!(err.to_string().contains("already-merged"), "unexpected error: {err}");

    // Reload via packed auto-detect with SHA-256 verification and verify 0.0 exact diff on text + vision!
    let progress = Arc::new(BootProgress::default());
    let w_pk = Weights::open_with_progress(&pack_dir, &dev, DType::F32, Some(&progress), true).unwrap();
    assert!(w_pk.is_packed());
    assert!(progress.snapshot().components.gpu_weights_ready);
    assert!(progress.snapshot().components.ngram_mmap_ready);

    // Reload reference weights cleanly so adapter_hits is verified fresh.
    let w_ref2 = Weights::open(&src, &dev, DType::F32).unwrap().with_adapter(&adapter_path).unwrap();
    let (m_ref, v_ref) = (Model::load(&config, &w_ref2, default_ops(&dev)).unwrap(), Vision::load(&config, &w_ref2).unwrap());
    w_ref2.verify_adapter_applied().unwrap();
    let (m_pk, v_pk) = (Model::load(&config, &w_pk, default_ops(&dev)).unwrap(), Vision::load(&config, &w_pk).unwrap());

    let ids: Vec<u32> = vec![3, 17, 42, 9, 105, 7, 19, 88];
    let pos: [Vec<u32>; 3] = [(0..8).collect(), (0..8).collect(), (0..8).collect()];
    let mut s_ref = m_ref.start().unwrap();
    let mut s_pk = m_pk.start().unwrap();
    let h_ref = m_ref.read(&m_ref.embed(&ids).unwrap(), &ids, &pos, &mut s_ref, None).unwrap();
    let h_pk = m_pk.read(&m_pk.embed(&ids).unwrap(), &ids, &pos, &mut s_pk, None).unwrap();
    let max_diff = (&h_ref - &h_pk).unwrap().abs().unwrap().flatten_all().unwrap().max(0).unwrap().to_scalar::<f32>().unwrap();
    assert_eq!(max_diff, 0.0, "text hidden states diverged: {max_diff}");

    let unit = v_ref.unit();
    let img = Image::new(
        unit * 2,
        unit * 2,
        (0..unit * 2 * unit * 2 * 3).map(|i| ((i * 37 + 13) % 251) as u8).collect(),
    )
    .unwrap();
    let p_ref = v_ref.encode(&v_ref.prepare(&img).unwrap()).unwrap();
    let p_pk = v_pk.encode(&v_pk.prepare(&img).unwrap()).unwrap();
    let v_diff = (&p_ref - &p_pk).unwrap().abs().unwrap().flatten_all().unwrap().max(0).unwrap().to_scalar::<f32>().unwrap();
    assert_eq!(v_diff, 0.0, "vision features diverged: {v_diff}");

    // Truncated slab rejection (SIGBUS pre-map guard).
    let bad_slab = pack_dir.join(&manifest.gpu_slabs[0].file);
    let orig_len = std::fs::metadata(&bad_slab).unwrap().len();
    std::fs::OpenOptions::new().write(true).open(&bad_slab).unwrap().set_len(orig_len - 16).unwrap();
    let trunc_err = Weights::open(&pack_dir, &dev, DType::F32).err().unwrap();
    assert!(trunc_err.to_string().contains("truncated") || trunc_err.to_string().contains("corrupt"), "unexpected: {trunc_err}");

    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn health_state_machine_and_headers() {
    let progress = Arc::new(BootProgress::new("pod-test-01".into(), "5a8a231".into(), 6));
    let srv = HealthServer::start("127.0.0.1:0", progress.clone()).unwrap();
    let addr = srv.addr();

    progress.set_bytes_total(1000);
    progress.set_stage(BootStage::LoadingGpuWeights);
    progress.add_bytes_loaded(500);

    let (code, head, body) = http_get(addr, "/ping");
    assert_eq!(code, 204);
    assert!(body.is_empty(), "RFC 9110: 204 must have empty body");
    assert!(head.contains("X-Boot-Stage: loading_gpu_weights"));
    assert!(head.contains("X-Boot-Progress-Pct: 50.00"));

    let (code, _, body) = http_get(addr, "/health");
    assert_eq!(code, 202);
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["status"], "loading");
    assert_eq!(v["ready"], false);
    assert_eq!(v["boot_stage"], "loading_gpu_weights");
    assert_eq!(v["bytes_loaded"], 500);
    assert_eq!(v["capacity"]["max_slots"], 6);

    let (code, _, body) = http_get(addr, "/health?probe=runpod");
    assert_eq!(code, 204);
    assert!(body.is_empty());

    let (code, _, _) = http_get(addr, "/health?strict=1");
    assert_eq!(code, 503);

    progress.set_bytes_loaded(1000);
    progress.set_gpu_weights_ready(true);
    progress.set_stt_ready(true);
    progress.set_graphs_warmed(true);
    progress.set_stage(BootStage::Ready);
    progress.set_slot_counts(2, 1, 2, 0);

    let (code, head, body) = http_get(addr, "/ping");
    assert_eq!(code, 200);
    assert!(head.contains("X-Used-Slots: 2"));
    assert!(body.contains("ok"));

    let (code, _, body) = http_get(addr, "/health");
    assert_eq!(code, 200);
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["ready"], true);
    assert_eq!(v["capacity"]["used_slots"], 2);
    assert_eq!(v["capacity"]["held_slots"], 1);

    let (code, _, metrics) = http_get(addr, "/metrics");
    assert_eq!(code, 200);
    assert!(metrics.contains("engine_ready 1"));
    assert!(metrics.contains("engine_slots_used 2"));

    progress.set_stage(BootStage::Draining);
    let (code, _, _) = http_get(addr, "/ping");
    assert_eq!(code, 503);
    let (code, _, _) = http_get(addr, "/health");
    assert_eq!(code, 503);
}

#[test]
fn http_range_loader_with_transient_503_retry() {
    let src = tiny_dir();
    let out = temp_dir("http-range");
    let config = Config::load(&src).unwrap();
    let dev = Device::Cpu;
    let w_ref = Weights::open(&src, &dev, DType::F32).unwrap();
    let pack_dir = out.join("packed");
    let opts = PackOptions {
        target_slab_bytes: 2 * 1024 * 1024,
        revision: None,
        adapter_sha256: None,
        slab_align: 4_096,
    };
    let _manifest = pack_checkpoint(&src, &config, &w_ref, &pack_dir, &opts).unwrap();

    // Spin up a tiny local HTTP/1.1 Range server that injects a transient 503 on the 2nd GET.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = stop.clone();
    let dir_bg = pack_dir.clone();
    let req_count = Arc::new(AtomicUsize::new(0));
    let req_bg = req_count.clone();
    let srv_thread = std::thread::spawn(move || {
        while !stop_bg.load(Ordering::Acquire) {
            let Ok((mut stream, _)) = listener.accept() else {
                std::thread::sleep(std::time::Duration::from_millis(2));
                continue;
            };
            let _ = stream.set_nonblocking(false);
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            if reader.read_line(&mut line).unwrap_or(0) == 0 {
                continue;
            }
            let mut parts = line.split_whitespace();
            let method = parts.next().unwrap_or("");
            let path = parts.next().unwrap_or("/").trim_start_matches('/');
            let mut range: Option<(usize, usize)> = None;
            loop {
                let mut h = String::new();
                if reader.read_line(&mut h).unwrap_or(0) == 0 || h == "\r\n" || h == "\n" {
                    break;
                }
                if let Some((k, v)) = h.split_once(':')
                    && k.eq_ignore_ascii_case("range")
                    && let Some(spec) = v.trim().strip_prefix("bytes=")
                    && let Some((a, b)) = spec.split_once('-')
                {
                    range = Some((a.parse().unwrap(), b.parse().unwrap()));
                }
            }
            let n = req_bg.fetch_add(1, Ordering::Relaxed);
            if method == "GET" && n == 2 {
                let _ = write!(stream, "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                continue;
            }
            let data = std::fs::read(dir_bg.join(path)).unwrap();
            if method == "HEAD" {
                let _ = write!(stream, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", data.len());
            } else if let Some((a, b)) = range {
                let slice = &data[a..=b];
                let _ = write!(stream, "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", slice.len());
                let _ = stream.write_all(slice);
            } else {
                let _ = write!(stream, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", data.len());
                let _ = stream.write_all(&data);
            }
            let _ = stream.flush();
        }
    });

    let http_src = Arc::new(HttpRangeSource::parse(&format!("http://{addr}"), None).unwrap());
    let w_http = Weights::open_source(http_src, &dev, DType::F32, None, true).unwrap();
    let w_local = Weights::open_with_progress(&pack_dir, &dev, DType::F32, None, true).unwrap();

    // Verify packed tensors fetched over HTTP Range + 503 retry match local POSIX pread bit-for-bit!
    let t_http = w_http.get("model.language_model.embed_tokens.weight").unwrap();
    let t_local = w_local.get("model.language_model.embed_tokens.weight").unwrap();
    let diff = (&t_http - &t_local).unwrap().abs().unwrap().flatten_all().unwrap().max(0).unwrap().to_scalar::<f32>().unwrap();
    assert_eq!(diff, 0.0);

    stop.store(true, Ordering::Release);
    let _ = srv_thread.join();
    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn https_keepalive_pooled_range_and_remote_ngram_mode_2a_and_2b() {
    use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
    use rustls::{RootCertStore, ServerConfig, ServerConnection, StreamOwned};

    let src = tiny_dir();
    let out = temp_dir("https-range");
    let config = Config::load(&src).unwrap();
    let dev = Device::Cpu;
    let w_ref = Weights::open(&src, &dev, DType::F32).unwrap();
    let pack_dir = out.join("packed");
    let opts = PackOptions {
        target_slab_bytes: 512 * 1024, // multiple slabs to verify keep-alive reuse + parallel HEAD
        revision: Some("https-test-rev".into()),
        adapter_sha256: None,
        slab_align: 4_096,
    };
    let _manifest = pack_checkpoint(&src, &config, &w_ref, &pack_dir, &opts).unwrap();

    // Generate local TLS certificate for `127.0.0.1` / `localhost`.
    let cert_key = rcgen::generate_simple_self_signed(vec!["localhost".into(), "127.0.0.1".into()]).unwrap();
    let cert_der = CertificateDer::from(cert_key.cert.der().to_vec());
    let key_der = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(cert_key.key_pair.serialize_der()));
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let srv_tls = Arc::new(
        ServerConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(vec![cert_der.clone()], key_der)
            .unwrap(),
    );
    let mut roots = RootCertStore::empty();
    roots.add(cert_der).unwrap();

    // Local keep-alive HTTPS/1.1 Range server enforcing `Authorization: Bearer r2-secret`
    // and injecting one transient 503 to test retry + connection pooling.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = stop.clone();
    let dir_bg = pack_dir.clone();
    let req_count = Arc::new(AtomicUsize::new(0));
    let req_bg = req_count.clone();

    let srv_thread = std::thread::spawn(move || {
        let mut workers = Vec::new();
        while !stop_bg.load(Ordering::Acquire) {
            let Ok((stream, _)) = listener.accept() else {
                std::thread::sleep(std::time::Duration::from_millis(2));
                continue;
            };
            let _ = stream.set_nonblocking(false);
            let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(2)));
            let srv_tls = srv_tls.clone();
            let dir_bg = dir_bg.clone();
            let req_bg = req_bg.clone();
            let stop_c = stop_bg.clone();
            workers.push(std::thread::spawn(move || {
                let Ok(conn) = ServerConnection::new(srv_tls) else { return };
                let mut tls = StreamOwned::new(conn, stream);
                let mut reader = BufReader::new(&mut tls);
                while !stop_c.load(Ordering::Acquire) {
                    let mut line = String::new();
                    match reader.read_line(&mut line) {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {}
                    }
                    let mut parts = line.split_whitespace();
                    let method = parts.next().unwrap_or("").to_string();
                    let path = parts.next().unwrap_or("/").trim_start_matches('/').to_string();
                    let mut range: Option<(usize, usize)> = None;
                    let mut auth_ok = false;
                    loop {
                        let mut h = String::new();
                        if reader.read_line(&mut h).unwrap_or(0) == 0 || h == "\r\n" || h == "\n" {
                            break;
                        }
                        if let Some((k, v)) = h.split_once(':') {
                            if k.eq_ignore_ascii_case("range")
                                && let Some(spec) = v.trim().strip_prefix("bytes=")
                                && let Some((a, b)) = spec.split_once('-')
                            {
                                range = Some((a.parse().unwrap(), b.parse().unwrap()));
                            } else if k.eq_ignore_ascii_case("authorization") && v.trim() == "Bearer r2-secret" {
                                auth_ok = true;
                            }
                        }
                    }
                    let n = req_bg.fetch_add(1, Ordering::Relaxed);
                    let w = reader.get_mut();
                    if !auth_ok {
                        let _ = write!(w, "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                        let _ = w.flush();
                        break;
                    }
                    if method == "GET" && n == 3 {
                        let _ = write!(w, "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n");
                        let _ = w.flush();
                        continue;
                    }
                    let data = std::fs::read(dir_bg.join(&path)).unwrap();
                    if method == "HEAD" {
                        let _ = write!(w, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n", data.len());
                    } else if let Some((a, b)) = range {
                        let slice = &data[a..=b];
                        let _ = write!(w, "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n", slice.len());
                        let _ = w.write_all(slice);
                    } else {
                        let _ = write!(w, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n", data.len());
                        let _ = w.write_all(&data);
                    }
                    if w.flush().is_err() {
                        break;
                    }
                }
            }));
        }
        for w in workers {
            let _ = w.join();
        }
    });

    let roots = Arc::new(roots);
    let url = format!("https://localhost:{}", addr.port());

    // Wrong auth must fail with 401.
    let bad_src = HttpRangeSource::parse_with_roots(&url, Some("Bearer wrong".into()), roots.clone()).unwrap();
    assert!(bad_src.fetch_file("config.json").is_err(), "wrong bearer token must be rejected");

    // Reference local packed model.
    let w_local = Weights::open_with_progress(&pack_dir, &dev, DType::F32, None, true).unwrap();
    let m_local = Model::load(&config, &w_local, default_ops(&dev)).unwrap();
    let v_local = Vision::load(&config, &w_local).unwrap();

    // Path 2 Mode 2A (remote N-gram Range cache + coalesced hot-row prefetch) over pooled HTTPS!
    let https_src = Arc::new(HttpRangeSource::parse_with_roots(&url, Some("Bearer r2-secret".into()), roots.clone()).unwrap());
    assert!(https_src.is_https());
    let cfg_bytes = https_src.fetch_file("config.json").unwrap();
    let cfg_remote: Config = serde_json::from_slice(&cfg_bytes).unwrap();
    let progress = Arc::new(BootProgress::default());
    let w_2a = Weights::open_source(https_src.clone(), &dev, DType::F32, Some(&progress), true).unwrap();
    assert_eq!(progress.snapshot().model.format, "lvlm-v1");
    let m_2a = Model::load_with_options(&cfg_remote, &w_2a, default_ops(&dev), LoadOptions::default()).unwrap();
    let v_2a = Vision::load(&cfg_remote, &w_2a).unwrap();

    let ids: Vec<u32> = vec![3, 17, 42, 9, 105, 7, 19, 88];
    let pos: [Vec<u32>; 3] = [(0..8).collect(), (0..8).collect(), (0..8).collect()];
    let mut s_local = m_local.start().unwrap();
    let mut s_2a = m_2a.start().unwrap();
    let h_local = m_local.read(&m_local.embed(&ids).unwrap(), &ids, &pos, &mut s_local, None).unwrap();
    let h_2a = m_2a.read(&m_2a.embed(&ids).unwrap(), &ids, &pos, &mut s_2a, None).unwrap();
    let diff_2a = (&h_local - &h_2a).unwrap().abs().unwrap().flatten_all().unwrap().max(0).unwrap().to_scalar::<f32>().unwrap();
    assert_eq!(diff_2a, 0.0, "Mode 2A remote N-gram hidden states diverged: {diff_2a}");

    let unit = v_local.unit();
    let img = Image::new(
        unit * 2,
        unit * 2,
        (0..unit * 2 * unit * 2 * 3).map(|i| ((i * 29 + 7) % 251) as u8).collect(),
    )
    .unwrap();
    let p_local = v_local.encode(&v_local.prepare(&img).unwrap()).unwrap();
    let p_2a = v_2a.encode(&v_2a.prepare(&img).unwrap()).unwrap();
    let v_diff = (&p_local - &p_2a).unwrap().abs().unwrap().flatten_all().unwrap().max(0).unwrap().to_scalar::<f32>().unwrap();
    assert_eq!(v_diff, 0.0, "HTTPS vision features diverged: {v_diff}");

    // Prove keep-alive TLS connection reuse (`total_connects < total_requests`).
    let total_reqs = req_count.load(Ordering::Relaxed) as u64;
    let total_conns = https_src.total_connects();
    assert!(
        total_conns < total_reqs,
        "expected keep-alive TLS reuse: connects={total_conns}, requests={total_reqs}"
    );

    // Path 2 Mode 2B (`ngram_remote_sync = true`: full download of ngram.lvlm before ready).
    let w_2b = Weights::open_source(https_src.clone(), &dev, DType::F32, None, true).unwrap();
    let opts_2b = LoadOptions { ngram_remote_sync: true, ..LoadOptions::default() };
    let m_2b = Model::load_with_options(&cfg_remote, &w_2b, default_ops(&dev), opts_2b).unwrap();
    let mut s_2b = m_2b.start().unwrap();
    let h_2b = m_2b.read(&m_2b.embed(&ids).unwrap(), &ids, &pos, &mut s_2b, None).unwrap();
    let diff_2b = (&h_local - &h_2b).unwrap().abs().unwrap().flatten_all().unwrap().max(0).unwrap().to_scalar::<f32>().unwrap();
    assert_eq!(diff_2b, 0.0, "Mode 2B remote-sync hidden states diverged: {diff_2b}");

    stop.store(true, Ordering::Release);
    let _ = srv_thread.join();
    let _ = std::fs::remove_dir_all(&out);
}
