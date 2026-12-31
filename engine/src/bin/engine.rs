//! The engine as a program: it waits for a client, takes the screen and the user's words from it, and sends back
//! what the model says and does, as it writes it.
//!
//!     engine [--speed 1.0] [--ears DIR] [--answers CASES [--once]] [--record FOLDER] [--port 7878]
//!     engine --model DIR [--ears DIR] [--device cuda] [--dtype bf16] [--max-thought 2048] [--record FOLDER] [--port 7878]
//!     engine replay FOLDER
//!
//! Without `--model` it runs a stand-in: scripted answers at assumed speeds. With `--answers` the stand-in knows the
//! cases in that folder and gets them right, taking each client in turn to play the next case: see the `play`
//! program. With `--model` the model in that folder stays loaded. Either way each client that connects starts a new
//! conversation, and with the real model everything it is given and writes is printed here as it happens.
//!
//! With `--ears` the speech model in that folder is loaded too, and sound the client sends from its microphone is
//! turned into words here, while it is being spoken. Each word goes to the model the moment it is made out.
//!
//! It listens on this machine only. To reach it from another one, forward the port over SSH:
//!
//!     ssh -N -L 7878:127.0.0.1:7878 root@HOST -p PORT

use anyhow::{Context, Result, bail};
use engine::config::Config;
use engine::health::{BootProgress, BootStage, HealthModelInfo, HealthServer};
use engine::hear::Ears;
use engine::meter::Meter;
use engine::model::{LoadOptions, Model};
use engine::ops::default_ops;
use engine::prompt::{self, PromptMode, PromptOptions};
use engine::recorder::{Recorder, replay};
use engine::session::{Pick, Session};
use engine::standin::{Real, Script, Scripted, Speeds};
use engine::stream::{Event, Frame, FrameMode, Hold, Mind, Out, Part, Settings, Stream, ThinkMode, Timing};
use engine::tokenizer::Tokenizer;
use engine::vision::{Image, Vision};
use engine::weights::{Weights, install_sigbus_handler, place};
use engine::wire::{Arrived, Receiver, ToEngine, receive, send};
use std::io::{BufWriter, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

fn main() -> Result<()> {
    install_sigbus_handler();
    let mut args = std::env::args().skip(1);
    let (mut speed, mut record, mut trace_dir, mut port, mut again) = (1.0, None, None, 7878, None);
    let (mut model, mut adapter, mut device, mut dtype) = (None, None::<PathBuf>, "cpu".to_string(), "f32".to_string());
    let (mut ears, mut stt_pause_frames, mut answers, mut once, mut live, mut quiet_idle, mut regions, mut full_frames, mut measure_quiet, mut ngram_gpu) =
        (None, None::<usize>, None, false, false, false, false, false, false, false);
    let (mut ngram_gpu_async, mut ngram_prefetch, mut ngram_remote_sync, mut allow_second_adapter, mut prewarm, mut tcp_loopback) =
        (false, false, false, false, false, false);
    let (mut health_port, mut tokenizer_dir) = (None::<u16>, None::<PathBuf>);
    let (mut max_slots, mut slot_kv_cap, mut snapshot_keep, mut prefill_chunk, mut decode_burst) =
        (None::<usize>, 32_768usize, 4usize, 256usize, 8usize);
    let (mut wss_bind, mut tls_cert, mut tls_key, mut tls_ephemeral, mut jwt_pubkey, mut jwt_iss, mut heartbeat_url) =
        (None::<String>, None::<PathBuf>, None::<PathBuf>, false, None::<PathBuf>, None::<String>, None::<String>);
    let (mut reconnect_grace_s, mut drain_timeout_s) = (30u64, 60u64);
    let (mut voice_mode, mut canvas_mode, mut macos_prompt, mut zoom_mode) =
        (false, false, false, false);
    let (mut max_thought, mut diff_threshold, mut compact_idle, mut compact_hard, mut compact_upper, mut think, mut peek_words) =
        (None, None, None, None, None, None, None);
    while let Some(a) = args.next() {
        if a == "--once" {
            once = true;
            continue;
        }
        if a == "--regions" {
            regions = true;
            continue;
        }
        if a == "--full-frames" {
            full_frames = true;
            regions = true;
            continue;
        }
        if a == "--live" {
            live = true;
            continue;
        }
        if a == "--measure-quiet" {
            measure_quiet = true;
            continue;
        }
        if a == "--ngram-gpu" {
            ngram_gpu = true;
            continue;
        }
        if a == "--ngram-gpu-async" {
            ngram_gpu = true;
            ngram_gpu_async = true;
            continue;
        }
        if a == "--ngram-prefetch" {
            ngram_prefetch = true;
            continue;
        }
        if a == "--ngram-remote-sync" {
            ngram_remote_sync = true;
            continue;
        }
        if a == "--tls-ephemeral" {
            tls_ephemeral = true;
            continue;
        }
        if a == "--allow-second-adapter" {
            allow_second_adapter = true;
            continue;
        }
        if a == "--prewarm" {
            prewarm = true;
            continue;
        }
        if a == "--tcp-loopback" {
            tcp_loopback = true;
            continue;
        }
        if a == "--quiet-idle" {
            quiet_idle = true;
            continue;
        }
        if a == "--voice-mode" {
            voice_mode = true;
            continue;
        }
        if a == "--canvas" {
            canvas_mode = true;
            continue;
        }
        if a == "--macos-prompt" {
            macos_prompt = true;
            continue;
        }
        if a == "--zoom" {
            zoom_mode = true;
            continue;
        }
        let mut value = || args.next().with_context(|| format!("{a} needs a value"));
        match a.as_str() {
            "--speed" => speed = value()?.parse()?,
            "--record" => record = Some(PathBuf::from(value()?)),
            "--trace-dir" => trace_dir = Some(PathBuf::from(value()?)),
            "--port" => port = value()?.parse()?,
            "--health-port" => health_port = Some(value()?.parse()?),
            "--tokenizer" => tokenizer_dir = Some(PathBuf::from(value()?)),
            "replay" => again = Some(PathBuf::from(value()?)),
            "--model" => model = Some(PathBuf::from(value()?)),
            "--adapter" => adapter = Some(PathBuf::from(value()?)),
            "--ears" => ears = Some(PathBuf::from(value()?)),
            "--stt-pause-frames" => stt_pause_frames = Some(value()?.parse()?),
            "--answers" => answers = Some(PathBuf::from(value()?)),
            "--device" => device = value()?,
            "--dtype" => dtype = value()?,
            "--max-thought" => max_thought = Some(value()?.parse()?),
            "--diff-threshold" => diff_threshold = Some(value()?.parse()?),
            "--compact-idle" => compact_idle = Some(value()?.parse()?),
            "--compact-hard" => compact_hard = Some(value()?.parse()?),
            "--compact-upper" => compact_upper = Some(value()?.parse()?),
            "--think" => think = Some(parse_think(&value()?)?),
            "--peek-words" => peek_words = Some(value()?.parse()?),
            "--max-slots" => max_slots = Some(value()?.parse()?),
            "--slot-kv-cap" => slot_kv_cap = value()?.parse()?,
            "--snapshot-keep" => snapshot_keep = value()?.parse()?,
            "--prefill-chunk" => prefill_chunk = value()?.parse()?,
            "--decode-burst" => decode_burst = value()?.parse()?,
            "--wss-bind" => wss_bind = Some(value()?),
            "--tls-cert" => tls_cert = Some(PathBuf::from(value()?)),
            "--tls-key" => tls_key = Some(PathBuf::from(value()?)),
            "--jwt-pubkey" => jwt_pubkey = Some(PathBuf::from(value()?)),
            "--jwt-iss" => jwt_iss = Some(value()?),
            "--heartbeat-url" => heartbeat_url = Some(value()?),
            "--reconnect-grace-s" => reconnect_grace_s = value()?.parse()?,
            "--drain-timeout-s" => drain_timeout_s = value()?.parse()?,
            _ => bail!("unknown option {a}"),
        }
    }
    let _ = tcp_loopback;
    if let Some(td) = &trace_dir
        && td.starts_with("/workspace")
    {
        eprintln!(
            "[warn] --trace-dir {} is under /workspace (RunPod MooseFS network volume); \
             concurrent multi-pod writes to MooseFS can corrupt files — prefer /tmp/traces.",
            td.display()
        );
    }

    let eff_max_slots = max_slots.unwrap_or(if wss_bind.is_some() { 6 } else { 1 }).max(1);
    let pod_id = std::env::var("ENGINE_POD_ID")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            std::env::var("RUNPOD_POD_ID")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_else(|| "local".into());
    let progress = Arc::new(BootProgress::new(
        pod_id.clone(),
        option_env!("LIVE_VLM_COMMIT").unwrap_or("dev").to_string(),
        eff_max_slots,
    ));
    let _health_server = if let Some(hp) = health_port {
        let srv = HealthServer::start(&format!("0.0.0.0:{hp}"), progress.clone())?;
        println!("health server listening on http://0.0.0.0:{hp} (/ping, /health, /metrics)");
        Some(srv)
    } else {
        None
    };

    // In cloud WSS server mode, initialize ephemeral TLS (computing `spki_sha256` upfront) and start
    // the background tokio runtime + HTTPS heartbeat *before* loading weights so the Control Plane
    // receives live `LOADING` progress every 2 s and never trips its 20 s stale-heartbeat timeout.
    #[cfg(feature = "server")]
    let mut early_server_state = if wss_bind.is_some() {
        let ephemeral_tls = if tls_ephemeral || (tls_cert.is_none() && tls_key.is_none()) {
            let extra_sans: Vec<String> = std::env::var("ENGINE_TLS_SANS")
                .ok()
                .map(|s| s.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect())
                .unwrap_or_default();
            let (tls_cfg, spki_pin) = engine::server::ws::generate_ephemeral_tls(&extra_sans)?;
            progress.set_spki_sha256(spki_pin.clone());
            println!("ephemeral TLS ready (spki_sha256={spki_pin})");
            Some(tls_cfg)
        } else {
            None
        };
        let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
        let hb_stop = Arc::new(AtomicBool::new(false));
        let (hb_cmd_tx, hb_cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let hb_handle = if let Some(url) = heartbeat_url.clone() {
            let token = std::env::var("ENGINE_HEARTBEAT_TOKEN").ok();
            let _guard = rt.enter();
            Some(engine::server::heartbeat::spawn_heartbeat_task_ex(
                url,
                progress.clone(),
                token,
                Duration::from_secs(2),
                Duration::from_secs(5),
                hb_stop.clone(),
                Some(hb_cmd_tx),
                None,
            )?)
        } else {
            None
        };
        Some((rt, ephemeral_tls, hb_stop, hb_handle, Some(hb_cmd_rx)))
    } else {
        None
    };
    #[cfg(feature = "server")]
    let early_hb_stop = early_server_state.as_ref().map(|s| s.2.clone());
    #[cfg(feature = "server")]
    let hb_url_for_err = heartbeat_url.clone();
    let progress_for_err = progress.clone();

    let run_result: Result<()> = (|| {
    let mut set = if live { Settings::default().with_live() } else { Settings::default() };
    if measure_quiet {
        set.measure_quiet = true;
    }
    if quiet_idle {
        set.quiet_when_idle = true;
    }
    if regions {
        set.frame_mode = FrameMode::Regions;
    }
    if full_frames {
        set.frame_mode = FrameMode::Regions;
        set.full_frames = true;
    }
    if let Some(v) = max_thought {
        set.max_thought = v;
    }
    if let Some(v) = diff_threshold {
        set.diff_threshold = v;
    }
    if let Some(v) = compact_idle {
        set.compact_idle_tokens = v;
    }
    if let Some(v) = compact_hard {
        set.compact_hard_tokens = v;
    }
    if let Some(v) = compact_upper {
        set.compact_upper_tokens = v;
    }
    if let Some(v) = think {
        set.think_mode = v;
    }
    if let Some(v) = peek_words {
        set.peek_words = v;
    }
    let default_tok_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets/qwen4");
    let tok_path = tokenizer_dir
        .or_else(|| model.as_ref().filter(|m| m.join("tiktoken.model").exists()).cloned())
        .unwrap_or(default_tok_dir);
    let tok = Arc::new(Tokenizer::load(&tok_path)?);
    if let Some(folder) = again {
        let pmode = if set.frame_mode == FrameMode::Regions { PromptMode::RegionsLocal } else { PromptMode::Squares };
        let effort = if set.think_mode == ThinkMode::Off { prompt::EFFORT_OFF } else { prompt::EFFORT };
        let effective_zoom = zoom_mode && pmode == PromptMode::RegionsLocal;
        set.allow_zoom = set.allow_zoom || effective_zoom;
        let system = prompt::tokens_with_options(&tok, pmode, effort, PromptOptions { voice: voice_mode, canvas: canvas_mode, macos: macos_prompt, zoom: effective_zoom });
        println!("identical: {} log lines", replay(&folder, tok.clone(), &system, set)?);
        return Ok(());
    }

    // Candle-backed Kyutai STT uses Metal when LLM is on MLX.
    // In single-user TCP mode, overlap Ears::load with Model::load immediately.
    let audio_device = if device == "mlx" { "metal" } else { device.as_str() };
    let pending_ears = if wss_bind.is_none() {
        ears.as_ref().map(|folder| spawn_ears(folder, audio_device, stt_pause_frames))
    } else {
        None
    };
    let Some(dir) = model else {
        let listener = TcpListener::bind(("127.0.0.1", port))?;
        let ears = pending_ears.map(PendingEars::wait).transpose()?;
        progress.set_stage(BootStage::Ready);
        let cases = answers.as_deref().map(engine::behave::load).transpose()?;
        let speeds = Speeds::TARGET.times(speed);
        println!("stand-in model at {speed} x the target speed, waiting on port {port}");
        let _ = std::io::stdout().flush();
        for visit in 1.. {
            let known: Script = match &cases {
                Some(cases) => {
                    let (case, screens) = &cases[(visit - 1) % cases.len()];
                    engine::behave::knows(case, screens)
                }
                None => Box::new(script),
            };
            let recorder = record.as_deref().map(|p| Recorder::folder(&p.join(visit.to_string()))).transpose()?;
            let wait = Box::new(|s: f64| std::thread::sleep(Duration::from_secs_f64(s)));
            let mind = Scripted::new(tok.clone(), known, speeds, wait)?;
            if let Err(e) = serve(mind, tok.clone(), set.clone(), recorder, trace_dir.as_deref(), visit, &listener, Some(speeds), ears.as_ref(), voice_mode, canvas_mode, macos_prompt, zoom_mode) {
                println!("\nthat session ended with an error: {e:#}");
            }
            if once {
                break;
            }
        }
        return Ok(());
    };
    let loading = Instant::now();
    if device == "mlx" {
        #[cfg(feature = "mlx")]
        {
            let listener = TcpListener::bind(("127.0.0.1", port))?;
            let mlx_dtype = engine::mlx::ffi::DType::parse(&dtype)?;
            let (config, mlx_model, mlx_vision) = engine::mlx::MlxMind::load_shared(&dir, mlx_dtype)?;
            println!("{} loaded in {:.1} s, {mlx_dtype:?} on MLX", dir.display(), loading.elapsed().as_secs_f64());
            let ears = pending_ears.map(PendingEars::wait).transpose()?;
            progress.set_stage(BootStage::Ready);
            for visit in 1.. {
                println!("\nwaiting on port {port}");
                let _ = std::io::stdout().flush();
                let inner = engine::mlx::MlxMind::from_loaded(
                    mlx_model.clone(),
                    mlx_vision.clone(),
                    config.image_token_id,
                    engine::session::Pick::Best,
                    0,
                )?;
                let mind = Shown { inner, tok: tok.clone(), vocab: config.text_config.vocab_size as u32, encode: (0, 0.0), read: (0, 0.0), wrote: (0, 0.0) };
                let recorder = record.as_deref().map(|p| Recorder::folder(&p.join(visit.to_string()))).transpose()?;
                if let Err(e) = serve(mind, tok.clone(), set.clone(), recorder, trace_dir.as_deref(), visit, &listener, None, ears.as_ref(), voice_mode, canvas_mode, macos_prompt, zoom_mode) {
                    println!("\nthat session ended with an error: {e:#}");
                }
                if once {
                    break;
                }
            }
            return Ok(());
        }
        #[cfg(not(feature = "mlx"))]
        bail!("--device mlx requires compiling with `--features mlx`");
    }
    let (dev_obj, dtype_obj) = place(&device, &dtype)?;
    progress.set_stage(BootStage::LoadingGpuWeights);
    let verify_sha = std::env::var("ENGINE_VERIFY_SHA256").as_deref() == Ok("1");
    let dir_str = dir.to_string_lossy();
    let (config, mut weights) = if dir_str.starts_with("http://") || dir_str.starts_with("https://") {
        let auth = std::env::var("ENGINE_MODEL_AUTH").ok();
        let src = Arc::new(engine::lvlm::HttpRangeSource::parse(&dir_str, auth)?);
        let cfg_bytes = src.fetch_file("config.json")?;
        let cfg: Config = serde_json::from_slice(&cfg_bytes).context("parsing remote config.json")?;
        let w = Weights::open_source(src, &dev_obj, dtype_obj, Some(&progress), verify_sha)?;
        (cfg, w)
    } else {
        let cfg = Config::load(&dir)?;
        let w = Weights::open_with_progress(&dir, &dev_obj, dtype_obj, Some(&progress), verify_sha)?;
        (cfg, w)
    };
    if let Some(ap) = adapter.as_deref() {
        weights = weights.allow_second_adapter(allow_second_adapter).with_adapter(ap)?;
    }
    let mut load_opts = LoadOptions::from_env();
    if ngram_gpu {
        load_opts.ngram_gpu = true;
    }
    if ngram_gpu_async {
        load_opts.ngram_gpu_async = true;
    }
    if ngram_prefetch {
        load_opts.ngram_prefetch = true;
    }
    if ngram_remote_sync {
        load_opts.ngram_remote_sync = true;
    }
    // Reserve ~1.30 GiB per multi-user slot (KV + snapshots + STT state) before allowing `--ngram-gpu`.
    if eff_max_slots > 1 {
        load_opts.reserved_slot_vram_bytes = eff_max_slots * 1_400_000_000;
    }
    load_opts.progress = Some(progress.clone());

    let (model, vision) = (
        Arc::new(Model::load_with_options(&config, &weights, default_ops(&dev_obj), load_opts)?),
        Arc::new(Vision::load(&config, &weights)?),
    );
    weights.verify_adapter_applied()?;
    progress.set_gpu_weights_ready(true);
    progress.set_ngram_mmap_ready(true);
    let (rev, adapter_sha) = weights.packed_meta();
    progress.set_model_info(HealthModelInfo {
        format: if weights.is_packed() { "lvlm-v1".into() } else { "safetensors".into() },
        revision: rev,
        adapter_sha256: adapter_sha,
        dtype: format!("{dtype_obj:?}").to_ascii_lowercase(),
        mtp_k: model.mtp_k(),
    });
    let atag = adapter.as_ref().map(|p| format!(" + adapter {}", p.display())).unwrap_or_default();
    println!("{}{atag} loaded in {:.1} s, {dtype_obj:?} on {dev_obj:?}", dir.display(), loading.elapsed().as_secs_f64());

    // Multi-user TLS 1.3 WSS `/v1/stream` server mode (`--wss-bind`).
    if let Some(bind_str) = wss_bind {
        #[cfg(feature = "server")]
        {
            use engine::server::auth::JwtVerifier;
            use engine::server::scheduler::{MultiUserScheduler, SchedulerConfig};
            use engine::server::stt_pool::{SttOutput, SttWorker};
            use engine::server::ws::{WssServerConfig, spawn_wss_server};

            let bind: std::net::SocketAddr = bind_str.parse().with_context(|| format!("invalid --wss-bind {bind_str:?}"))?;
            let has_ephemeral_tls = early_server_state.as_ref().is_some_and(|s| s.1.is_some());
            let (cert, key) = if has_ephemeral_tls {
                (PathBuf::new(), PathBuf::new())
            } else {
                (
                    tls_cert.context("--wss-bind requires --tls-ephemeral or --tls-cert <PATH>")?,
                    tls_key.context("--wss-bind requires --tls-ephemeral or --tls-key <PATH>")?,
                )
            };
            let pubkey = jwt_pubkey.context("--wss-bind requires --jwt-pubkey <PATH>")?;
            let verifier = Arc::new(JwtVerifier::from_file(&pubkey, jwt_iss, Some(pod_id))?);

            let pmode = if set.frame_mode == FrameMode::Regions { PromptMode::RegionsLocal } else { PromptMode::Squares };
            let effort = if set.think_mode == ThinkMode::Off { prompt::EFFORT_OFF } else { prompt::EFFORT };
            let effective_zoom = zoom_mode && pmode == PromptMode::RegionsLocal;
            let mut set = set;
            set.allow_zoom = set.allow_zoom || effective_zoom;
            let system = prompt::tokens_with_options(
                &tok,
                pmode,
                effort,
                PromptOptions { voice: voice_mode, canvas: canvas_mode, macos: macos_prompt, zoom: effective_zoom },
            );

            let mut scfg = SchedulerConfig::with_defaults(system, config.image_token_id, set);
            scfg.max_slots = eff_max_slots;
            scfg.slot_kv_cap = slot_kv_cap;
            scfg.snapshot_keep = snapshot_keep;
            scfg.prefill_chunk = prefill_chunk;
            scfg.decode_burst = decode_burst;
            scfg.reconnect_grace_s = reconnect_grace_s;

            let prewarm_sys = prewarm.then(|| scfg.system_tokens.clone());
            let mut scheduler = MultiUserScheduler::new(model.clone(), Some(vision.clone()), tok.clone(), scfg)?;
            let (stt_worker, stt_rx) = if let Some(ears_dir) = ears.as_deref() {
                progress.set_stage(BootStage::WaitingStt);
                let (stx, srx) = mpsc::channel::<SttOutput>();
                let worker = Arc::new(SttWorker::spawn(ears_dir, audio_device, eff_max_slots, stt_pause_frames, stx)?);
                progress.set_stt_ready(true);
                (Some(worker), Some(srx))
            } else {
                progress.set_stt_ready(true);
                (None, None)
            };

            if prewarm {
                progress.set_stage(BootStage::WarmingGraphs);
                if let Some(sys) = &prewarm_sys {
                    model.prefault_ngram_ids(sys);
                }
                prewarm_vision(&vision)?;
                scheduler.prewarm_batch_plans()?;
                let mut warm = Session::new_with_cap_and_keep(model.clone(), Some(vision.clone()), config.image_token_id, 1, 256, 2)?;
                warm.add_text(&[1, 2])?;
                let _ = warm.write(Pick::Best)?;
                progress.set_graphs_warmed(true);
            }

            let (rt, ephemeral_tls_opt, hb_stop, _hb_handle, hb_cmd_rx_opt) =
                early_server_state.as_mut().expect("early_server_state initialized for --wss-bind");
            let ephemeral_tls = ephemeral_tls_opt.take();
            let mut hb_cmd_rx = hb_cmd_rx_opt.take().expect("hb_cmd_rx initialized");
            let hb_stop_run = hb_stop.clone();
            rt.block_on(async move {
                let handle = spawn_wss_server(
                    WssServerConfig {
                        bind,
                        tls_cert: cert,
                        tls_key: key,
                        tls_config: ephemeral_tls,
                        verifier,
                        progress: progress.clone(),
                        drain_timeout: Duration::from_secs(drain_timeout_s),
                    },
                    scheduler,
                    stt_worker,
                    stt_rx,
                )
                .await?;
                progress.set_stage(BootStage::Ready);
                println!("WSS server ready on wss://{}/v1/stream (max_slots={eff_max_slots})", handle.local_addr);

                #[cfg(unix)]
                let mut sigterm = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
                loop {
                    #[cfg(unix)]
                    let should_drain = tokio::select! {
                        _ = tokio::signal::ctrl_c() => true,
                        _ = sigterm.recv() => true,
                        Some(cmd) = hb_cmd_rx.recv() => {
                            for sid in cmd.evict_session_ids {
                                handle.evict_session(sid, 4002, "Payment Required");
                            }
                            cmd.drain
                        }
                    };
                    #[cfg(not(unix))]
                    let should_drain = tokio::select! {
                        _ = tokio::signal::ctrl_c() => true,
                        Some(cmd) = hb_cmd_rx.recv() => {
                            for sid in cmd.evict_session_ids {
                                handle.evict_session(sid, 4002, "Payment Required");
                            }
                            cmd.drain
                        }
                    };
                    if should_drain {
                        break;
                    }
                }
                println!("drain signal received — draining active sessions (timeout {drain_timeout_s}s)...");
                handle.drain_and_shutdown(Duration::from_secs(drain_timeout_s), &progress).await;
                hb_stop_run.store(true, Ordering::Release);
                Ok::<(), anyhow::Error>(())
            })?;
            return Ok(());
        }
        #[cfg(not(feature = "server"))]
        {
            let _ = (bind_str, tls_cert, tls_key, tls_ephemeral, jwt_pubkey, jwt_iss, heartbeat_url, reconnect_grace_s, drain_timeout_s, slot_kv_cap, snapshot_keep, prefill_chunk, decode_burst);
            bail!("--wss-bind requires compiling with `--features server`");
        }
    }

    let listener = TcpListener::bind(("127.0.0.1", port))?;
    let ears = pending_ears.map(PendingEars::wait).transpose()?;
    progress.set_stt_ready(true);
    if prewarm {
        progress.set_stage(BootStage::WarmingGraphs);
        let pmode = if set.frame_mode == FrameMode::Regions { PromptMode::RegionsLocal } else { PromptMode::Squares };
        let effort = if set.think_mode == ThinkMode::Off { prompt::EFFORT_OFF } else { prompt::EFFORT };
        let effective_zoom = zoom_mode && pmode == PromptMode::RegionsLocal;
        let prewarm_sys = prompt::tokens_with_options(
            &tok,
            pmode,
            effort,
            PromptOptions { voice: voice_mode, canvas: canvas_mode, macos: macos_prompt, zoom: effective_zoom },
        );
        model.prefault_ngram_ids(&prewarm_sys);
        prewarm_vision(&vision)?;
        let mut warm = Session::new_with_cap_and_keep(model.clone(), Some(vision.clone()), config.image_token_id, 1, 256, 2)?;
        warm.add_text(&[1, 2])?;
        let _ = warm.write(Pick::Best)?;
        progress.set_graphs_warmed(true);
    }
    progress.set_stage(BootStage::Ready);
    // The model stays loaded. Each client that connects gets a conversation of its own, from the start.
    for visit in 1.. {
        println!("\nwaiting on port {port}");
        let _ = std::io::stdout().flush();
        let inner = engine::behave::real(&model, &vision, config.image_token_id)?;
        let mind = Shown { inner, tok: tok.clone(), vocab: config.text_config.vocab_size as u32, encode: (0, 0.0), read: (0, 0.0), wrote: (0, 0.0) };
        let recorder = record.as_deref().map(|p| Recorder::folder(&p.join(visit.to_string()))).transpose()?;
        progress.inc_used_slots();
        let res = serve(mind, tok.clone(), set.clone(), recorder, trace_dir.as_deref(), visit, &listener, None, ears.as_ref(), voice_mode, canvas_mode, macos_prompt, zoom_mode);
        progress.dec_used_slots();
        if let Err(e) = res {
            println!("\nthat session ended with an error: {e:#}");
        }
        if once {
            break;
        }
    }
    Ok(())
    })();

    if let Err(err) = run_result {
        progress_for_err.set_error(format!("{err:#}"));
        #[cfg(feature = "server")]
        if let Some(url) = hb_url_for_err {
            eprintln!("fatal boot/server error: {err:#} — sending error heartbeat before exit");
            if let Some(stop) = early_hb_stop {
                stop.store(true, Ordering::Release);
            }
            if let Some((rt, _, _, _, _)) = early_server_state.as_ref() {
                let token = std::env::var("ENGINE_HEARTBEAT_TOKEN").ok();
                let _ = rt.block_on(engine::server::heartbeat::send_heartbeat_once(
                    &url,
                    &progress_for_err,
                    token.as_deref(),
                ));
            }
            drop(early_server_state);
        }
        return Err(err);
    }
    Ok(())
}

/// Warms `Vision::encode_image` (cuBLASLt ViT heuristics + cached `(place, cos, sin)` geometry)
/// once on a dummy `1280x736` frame (aligned to `vision.unit()`) during `--prewarm`.
fn prewarm_vision(vision: &Vision) -> Result<()> {
    let unit = vision.unit().max(1);
    let w = (1280 / unit).max(1) * unit;
    let h = (736 / unit).max(1) * unit;
    let dummy = Image::new(w, h, vec![0u8; w * h * 3])?;
    let _ = vision.encode_image(&dummy, None)?;
    Ok(())
}

/// The real model, with everything it is given and writes printed as it happens, and the time each took.
struct Shown<M: Mind = Real> {
    inner: M,
    tok: Arc<Tokenizer>,
    vocab: u32,
    /// Squares encoded, tokens read and tokens written so far, each with the seconds they took.
    encode: (usize, f64),
    read: (usize, f64),
    wrote: (usize, f64),
}

impl<M: Mind> Mind for Shown<M> {
    type Mark = M::Mark;
    type Picture = M::Picture;

    fn encode(&mut self, image: &Image, squares: &[usize]) -> Result<Self::Picture> {
        let start = Instant::now();
        let picture = self.inner.encode(image, squares)?;
        self.inner.sync_picture(&picture)?;
        let took = start.elapsed().as_secs_f64();
        self.encode = (self.encode.0 + squares.len(), self.encode.1 + took);
        print!("\n[{} squares, encoded in {:.0} ms] ", squares.len(), took * 1000.0);
        Ok(picture)
    }

    fn encode_full(&mut self, image: &Image) -> Result<Self::Picture> {
        let start = Instant::now();
        let picture = self.inner.encode_full(image)?;
        self.inner.sync_picture(&picture)?;
        let took = start.elapsed().as_secs_f64();
        let n = (image.width / engine::patches::UNIT) * (image.height / engine::patches::UNIT);
        self.encode = (self.encode.0 + n, self.encode.1 + took);
        print!("\n[{} squares crop, encoded in {:.0} ms] ", n, took * 1000.0);
        Ok(picture)
    }

    fn sync_picture(&self, picture: &Self::Picture) -> Result<()> {
        self.inner.sync_picture(picture)
    }

    fn read(&mut self, parts: &[Part<Self::Picture>]) -> Result<()> {
        // The tiny model, used only to try this program, knows 1,000 tokens: fold what it is given into that range.
        let vocab = self.vocab;
        let fold = |t: u32| if t < vocab { t } else { 2 + t % (vocab - 100) };
        let mut tokens = 0;
        let given: Vec<Part<Self::Picture>> = parts
            .iter()
            .map(|p| match p {
                Part::Text(ids) => {
                    tokens += ids.len();
                    // The instructions are long and always the same.
                    let text = self.tok.decode(ids);
                    print!("{}", if ids.len() > 150 { format!("[{} tokens of instructions]\n", ids.len()) } else { text });
                    Part::Text(ids.iter().map(|&t| fold(t)).collect())
                }
                Part::Picture(e) => Part::Picture(*e),
            })
            .collect();
        let start = Instant::now();
        self.inner.read(&given)?;
        let took = start.elapsed().as_secs_f64();
        if given.iter().any(|p| matches!(p, Part::Picture(_))) {
            print!(" [read in {:.0} ms] ", took * 1000.0);
        }
        self.read = (self.read.0 + tokens, self.read.1 + took);
        std::io::stdout().flush()?;
        Ok(())
    }

    fn write(&mut self) -> Result<u32> {
        let start = Instant::now();
        let t = self.inner.write()?;
        self.wrote = (self.wrote.0 + 1, self.wrote.1 + start.elapsed().as_secs_f64());
        print!("{}", self.tok.decode(&[t]));
        std::io::stdout().flush()?;
        Ok(t)
    }

    fn chance(&mut self, token: u32) -> Result<f32> {
        let chance = self.inner.chance(token)?;
        print!(" [{:.0}% for ending here] ", chance * 100.0);
        Ok(chance)
    }

    fn mark(&mut self) -> Self::Mark {
        self.inner.mark()
    }

    fn unmark(&mut self, mark: Self::Mark) {
        self.inner.unmark(mark);
    }

    fn supports_deferred_unread(&self) -> bool {
        self.inner.supports_deferred_unread()
    }

    fn discard_unread(&mut self) {
        self.inner.discard_unread();
    }

    fn mark_before_unread(&mut self) -> Self::Mark {
        self.inner.mark_before_unread()
    }

    fn back(&mut self, to: Self::Mark) -> Result<()> {
        print!(" [taken back] ");
        self.inner.back(to)
    }

    fn context_tokens(&self) -> usize {
        self.inner.context_tokens()
    }

    fn episode_tokens(&self) -> usize {
        self.inner.episode_tokens()
    }

    fn set_base(&mut self) -> Result<()> {
        self.inner.set_base()
    }

    fn restart(&mut self) -> Result<()> {
        let before = self.inner.context_tokens();
        self.inner.restart()?;
        let after = self.inner.context_tokens();
        print!("\n[full context compacted: {before} -> {after} tokens]\n");
        std::io::stdout().flush()?;
        Ok(())
    }

    fn set_episode(&mut self) -> Result<()> {
        self.inner.set_episode()
    }

    fn restart_episode(&mut self) -> Result<()> {
        let before = self.inner.context_tokens();
        self.inner.restart_episode()?;
        let after = self.inner.context_tokens();
        print!("\n[episode compacted: {before} -> {after} tokens]\n");
        std::io::stdout().flush()?;
        Ok(())
    }
}

impl<M: Mind> Drop for Shown<M> {
    fn drop(&mut self) {
        let rate = |(n, s): (usize, f64)| n as f64 / s.max(1e-9);
        println!("\nthe model: {} squares encoded at {:.0} a second, {} tokens of text read, {} tokens written at {:.1} a second", self.encode.0, rate(self.encode), self.read.0, self.wrote.0, rate(self.wrote));
    }
}

/// One item delivered from the client or ears into the engine's FIFO queue.
enum Incoming {
    Event(Event),
    EventWithApp(Event, Option<String>),
    PassiveFrame(Frame),
    UserInput { at: f64, kind: String },
}

/// Work for the ears.
enum Sound {
    /// A client has connected. What is heard from now on is theirs: words go to their conversation, and straight back
    /// to them as well.
    Client {
        visit: usize,
        events: mpsc::Sender<Incoming>,
        back: Arc<Mutex<TcpStream>>,
        start: Instant,
        epoch: Arc<AtomicU64>,
        interject_until_ms: Arc<AtomicU64>,
        local_voice: Arc<AtomicBool>,
    },
    Heard {
        visit: usize,
        samples: Vec<f32>,
    },
    /// The client for `visit` disconnected; drop its handles immediately so no stale audio or writes linger.
    Disconnect {
        visit: usize,
    },
}

/// Background STT loader handle so `Ears::load` runs concurrently with `Model::load`.
struct PendingEars {
    tx: mpsc::Sender<Sound>,
    loaded: mpsc::Receiver<Result<()>>,
}

impl PendingEars {
    fn wait(self) -> Result<mpsc::Sender<Sound>> {
        self.loaded.recv().context("the ears stopped while loading")??;
        Ok(self.tx)
    }
}

/// Spawns the speech model loader and listener thread immediately without blocking the caller:
/// it never waits for Qwen, and Qwen never waits for it during startup or inference.
fn spawn_ears(folder: &Path, device: &str, pause_frames: Option<usize>) -> PendingEars {
    let (to_ears, sounds) = mpsc::channel::<Sound>();
    let (ready, loaded) = mpsc::channel();
    let (folder, device) = (folder.to_path_buf(), device.to_string());
    std::thread::spawn(move || {
        let start = Instant::now();
        let mut ears = match Ears::load(&folder, &device) {
            Ok(ears) => ears,
            Err(e) => {
                let _ = ready.send(Err(e));
                return;
            }
        };
        if let Some(n) = pause_frames {
            ears.set_pause_frames(n);
        }
        println!(
            "ears from {} loaded in {:.0} s on {device}; words come out {:.1} s after they are said (pause={} ms)",
            folder.display(),
            start.elapsed().as_secs_f64(),
            ears.delay,
            ears.pause_frames() * 80
        );
        let _ = ready.send(Ok(()));
        let mut client = None;
        // Sound taken in and seconds of work, to say how the ears kept up.
        let (mut heard, mut worked) = (0usize, 0.0);
        // Tracks continuous exact-zero microphone audio so a silently muted/dropped mic is immediately visible.
        let (mut zero_samples, mut warned_muted) = (0usize, false);
        for sound in sounds {
            match sound {
                Sound::Client { visit, events, back, start, epoch, interject_until_ms, local_voice } => {
                    if let Err(e) = ears.fresh() {
                        println!("the ears could not start afresh: {e:#}");
                    }
                    if heard > 0 {
                        println!("the ears: {:.0} s of sound, {:.0} ms of work for each 80 ms", heard as f64 / engine::hear::RATE as f64, 80.0 * worked * engine::hear::RATE as f64 / heard as f64);
                    }
                    (client, heard, worked, zero_samples, warned_muted) =
                        (Some((visit, events, back, start, epoch, interject_until_ms, local_voice)), 0, 0.0, 0, false);
                }
                Sound::Disconnect { visit } => {
                    if client.as_ref().is_some_and(|c| c.0 == visit) {
                        if heard > 0 {
                            println!("the ears: {:.0} s of sound, {:.0} ms of work for each 80 ms", heard as f64 / engine::hear::RATE as f64, 80.0 * worked * engine::hear::RATE as f64 / heard as f64);
                        }
                        (client, heard, worked, zero_samples, warned_muted) = (None, 0, 0.0, 0, false);
                    }
                }
                Sound::Heard { visit, samples } => {
                    let Some((cur_visit, events, back, start, epoch, interject_until_ms, local_voice)) = &client else { continue };
                    if visit != *cur_visit {
                        continue;
                    }
                    let peak = samples.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
                    if peak == 0.0 {
                        zero_samples += samples.len();
                        if !warned_muted && zero_samples >= 5 * engine::hear::RATE {
                            println!("\n[{:7.2}] [ears warning] 5 s of exact-zero audio received (mic muted or capture dropped)", start.elapsed().as_secs_f64());
                            warned_muted = true;
                        }
                    } else {
                        if warned_muted {
                            println!("\n[{:7.2}] [ears] non-zero microphone audio resumed", start.elapsed().as_secs_f64());
                            warned_muted = false;
                        }
                        zero_samples = 0;
                    }
                    let before = Instant::now();
                    let (made_out, speech_onset_rms) = match ears.hear_with_vad(&samples) {
                        Ok(res) => res,
                        Err(e) => {
                            println!("the ears failed on a piece of sound: {e:#}");
                            continue;
                        }
                    };
                    (heard, worked) = (heard + samples.len(), worked + before.elapsed().as_secs_f64());
                    // Sustained ~240 ms VAD speech-onset barge-in: cuts speaker playback ahead of `Event::Word`
                    // (suppressed during a brief proactive interjection overlap grace window so trailing user
                    // syllables don't immediately clip the model's interjection).
                    let now_ms = start.elapsed().as_millis() as u64;
                    let in_interject_grace = now_ms < interject_until_ms.load(Ordering::Acquire);
                    if let Some(rms) = speech_onset_rms
                        && !in_interject_grace
                        && local_voice.load(Ordering::Acquire)
                    {
                        println!("\n[{:7.2}] [barge-in: vad rms={rms:.3}]", start.elapsed().as_secs_f64());
                        let new_epoch = epoch.fetch_add(1, Ordering::SeqCst) + 1;
                        let _ = send(&mut *back.lock().unwrap(), &Out::StopSound { epoch: new_epoch }, &[]);
                    }
                    for event in made_out {
                        match &event {
                            Event::Word(word) => {
                                println!("\n[{:7.2}] heard: {word}", start.elapsed().as_secs_f64());
                                // Immediately cancel any in-flight TTS playback unless inside interjection grace.
                                if !in_interject_grace && local_voice.load(Ordering::Acquire) {
                                    let new_epoch = epoch.fetch_add(1, Ordering::SeqCst) + 1;
                                    let _ = send(&mut *back.lock().unwrap(), &Out::StopSound { epoch: new_epoch }, &[]);
                                }
                                let _ = send(&mut *back.lock().unwrap(), &Out::Word(word.clone()), &[]);
                            }
                            Event::Pause => {
                                interject_until_ms.store(0, Ordering::Release);
                                let _ = send(&mut *back.lock().unwrap(), &Out::Pause, &[]);
                            }
                            _ => {}
                        }
                        let _ = events.send(Incoming::Event(event));
                    }
                }
            }
        }
    });
    PendingEars { tx: to_ears, loaded }
}

/// Structured JSONL trace writer for live sessions (`--trace-dir`), flushed after every event so failure patterns
/// can be inspected even after Ctrl+C or mid-session disconnect.
struct LiveTrace {
    file: BufWriter<std::fs::File>,
    heard_buf: String,
    thought_buf: String,
    said_buf: String,
    actions_buf: Vec<serde_json::Value>,
    cancelled_buf: Vec<String>,
    turn_start: Option<f64>,
}

impl LiveTrace {
    fn open(dir: &Path, visit: usize) -> Result<Self> {
        std::fs::create_dir_all(dir)?;
        let ts = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let path = dir.join(format!("session-{ts}-v{visit}.jsonl"));
        println!("saving live trace to {}", path.display());
        let file = BufWriter::new(std::fs::File::create(&path)?);
        Ok(Self {
            file,
            heard_buf: String::new(),
            thought_buf: String::new(),
            said_buf: String::new(),
            actions_buf: vec![],
            cancelled_buf: vec![],
            turn_start: None,
        })
    }

    fn write(&mut self, v: serde_json::Value) {
        if writeln!(self.file, "{v}").is_ok() {
            let _ = self.file.flush();
        }
    }

    fn on_event(&mut self, e: &Event, t_s: f64) {
        match e {
            Event::Typed(text) => {
                // Mirror Stream::read_words: typed input closes any in-progress spoken utterance first.
                let partial = std::mem::take(&mut self.heard_buf);
                if !partial.trim().is_empty() {
                    self.write(serde_json::json!({ "event": "user", "t_s": t_s, "kind": "heard", "text": partial.trim(), "partial": true }));
                }
                self.write(serde_json::json!({ "event": "user", "t_s": t_s, "kind": "typed", "text": text }));
            }
            Event::Heard(text) => self.write(serde_json::json!({ "event": "user", "t_s": t_s, "kind": "heard", "text": text })),
            Event::Word(w) => {
                if !self.heard_buf.is_empty() {
                    self.heard_buf.push(' ');
                }
                self.heard_buf.push_str(w);
            }
            Event::Pause => {
                let text = std::mem::take(&mut self.heard_buf);
                if !text.trim().is_empty() {
                    self.write(serde_json::json!({ "event": "user", "t_s": t_s, "kind": "heard", "text": text.trim() }));
                }
            }
            Event::Performed { id, at } => self.write(serde_json::json!({ "event": "action_result", "t_s": t_s, "id": id, "status": "performed", "at": at })),
            Event::PerformedOutput { id, at, output } => self.write(serde_json::json!({ "event": "action_result", "t_s": t_s, "id": id, "status": "performed", "at": at, "output": output })),
            Event::Refused { id, why } => self.write(serde_json::json!({ "event": "action_result", "t_s": t_s, "id": id, "status": "refused", "why": why })),
            Event::Held { id } => self.write(serde_json::json!({ "event": "action_result", "t_s": t_s, "id": id, "status": "held" })),
            Event::ZoomImage { id, rect, image } => self.write(serde_json::json!({
                "event": "zoom_image",
                "t_s": t_s,
                "id": id,
                "box_1000": rect.box_1000,
                "width": image.width,
                "height": image.height,
            })),
            Event::CanvasEvent { id, event, data } => self.write(serde_json::json!({ "event": "canvas_event", "t_s": t_s, "id": id, "name": event, "data": data })),
            Event::Frame(_) => {}
        }
    }

    fn on_out(&mut self, o: &Out, t_s: f64, openings: &[engine::stream::Opening], compactions: usize, context_tokens: usize) {
        match o {
            Out::Think(s) => {
                self.turn_start.get_or_insert(t_s);
                self.thought_buf.push_str(s);
            }
            Out::Say(s) => {
                self.turn_start.get_or_insert(t_s);
                self.said_buf.push_str(s);
            }
            Out::Act { id, action } => {
                self.turn_start.get_or_insert(t_s);
                self.actions_buf.push(serde_json::json!({ "id": id, "short": action.short(), "action": action }));
            }
            Out::Zoom { id, box_1000 } => {
                self.turn_start.get_or_insert(t_s);
                self.actions_buf.push(serde_json::json!({ "id": id, "short": format!("zoom {box_1000:?}"), "zoom": box_1000 }));
            }
            Out::Cancelled(why) => {
                self.cancelled_buf.push(why.clone());
            }
            Out::End | Out::Quiet => {
                let said = std::mem::take(&mut self.said_buf);
                let thought = std::mem::take(&mut self.thought_buf);
                let actions = std::mem::take(&mut self.actions_buf);
                let cancelled = std::mem::take(&mut self.cancelled_buf);
                let opening = openings.last();
                let fallback_start = self.turn_start.take();
                // Prefer true opening duration (`until - at`) so tool-only turns under adaptive:0 aren't under-reported.
                let duration_s = opening
                    .map(|op| (op.until - op.at).max(0.0))
                    .unwrap_or_else(|| fallback_start.map_or(0.0, |s| (t_s - s).max(0.0)));
                let tts_issues = engine::behave::detect_tts_issues(&said);
                let spoken_words = said.split_whitespace().count();
                self.write(serde_json::json!({
                    "event": "turn",
                    "t_s": t_s,
                    "duration_s": duration_s,
                    "quiet": matches!(o, Out::Quiet),
                    "thought": thought,
                    "said": said,
                    "spoken_words": spoken_words,
                    "tts_issues": tts_issues,
                    "actions": actions,
                    "cancelled": cancelled,
                    "opening": opening,
                    "compactions": compactions,
                    "context_tokens": context_tokens,
                }));
            }
            _ => {}
        }
    }

    fn flush_pending(&mut self, t_s: f64, compactions: usize, context_tokens: usize) {
        let partial = std::mem::take(&mut self.heard_buf);
        if !partial.trim().is_empty() {
            self.write(serde_json::json!({ "event": "user", "t_s": t_s, "kind": "heard", "text": partial.trim(), "partial": true }));
        }
        let has_turn = self.turn_start.is_some()
            || !self.said_buf.is_empty()
            || !self.thought_buf.is_empty()
            || !self.actions_buf.is_empty()
            || !self.cancelled_buf.is_empty();
        if has_turn {
            let said = std::mem::take(&mut self.said_buf);
            let thought = std::mem::take(&mut self.thought_buf);
            let actions = std::mem::take(&mut self.actions_buf);
            let cancelled = std::mem::take(&mut self.cancelled_buf);
            let duration_s = self.turn_start.take().map_or(0.0, |s| (t_s - s).max(0.0));
            let tts_issues = engine::behave::detect_tts_issues(&said);
            let spoken_words = said.split_whitespace().count();
            self.write(serde_json::json!({
                "event": "turn",
                "t_s": t_s,
                "duration_s": duration_s,
                "quiet": false,
                "incomplete": true,
                "thought": thought,
                "said": said,
                "spoken_words": spoken_words,
                "tts_issues": tts_issues,
                "actions": actions,
                "cancelled": cancelled,
                "compactions": compactions,
                "context_tokens": context_tokens,
            }));
        }
    }
}

/// One client, from when it connects until it leaves. `speeds` are the stand-in's, for its report.
#[allow(clippy::too_many_arguments)]
fn serve<M: Mind>(
    mind: M,
    tok: Arc<Tokenizer>,
    set: Settings,
    recorder: Option<Recorder>,
    trace_dir: Option<&Path>,
    visit: usize,
    listener: &TcpListener,
    speeds: Option<Speeds>,
    ears: Option<&mpsc::Sender<Sound>>,
    voice_mode: bool,
    canvas_mode: bool,
    macos_prompt: bool,
    zoom_mode: bool,
) -> Result<()> {
    let (client, _) = listener.accept()?;
    client.set_nodelay(true)?;
    let mut tracer = trace_dir.map(|d| LiveTrace::open(d, visit)).transpose()?;
    let start = Instant::now();
    send(&mut &client, &Out::Hello, &[])?;
    let mut from_client = std::io::BufReader::new(client.try_clone()?);
    let mut receiver = Receiver::default();
    let mut ahead = 0.0;
    let mut client_voice = false;
    let mut client_canvas = false;
    let mut client_native_zoom = false;
    let mut first_arrived: Option<Arrived> = None;
    // Read optional client mode announcements (`VoiceMode`, `CanvasMode`, `NativeZoom`) sent ahead of `Clock`
    // so the session's system prompt and zoom transport match the client's capabilities automatically.
    let _ = from_client.get_ref().set_read_timeout(Some(Duration::from_millis(1000)));
    for _ in 0..8 {
        match receiver.arrived(&mut from_client) {
            Ok(Arrived::VoiceMode(enabled)) => client_voice = enabled,
            Ok(Arrived::CanvasMode(enabled)) => client_canvas = enabled,
            Ok(Arrived::NativeZoom(enabled)) => client_native_zoom = enabled,
            Ok(Arrived::Clock(at)) => {
                ahead = start.elapsed().as_secs_f64() - at;
                break;
            }
            Ok(other) => {
                first_arrived = Some(other);
                break;
            }
            Err(_) => break,
        }
    }
    let _ = from_client.get_ref().set_read_timeout(None);
    let effective_voice = voice_mode || client_voice;
    let effective_canvas = canvas_mode || client_canvas;
    if client_voice || client_canvas || client_native_zoom {
        println!(
            "[session {visit}: negotiated voice={}, canvas={}, native_zoom={}]",
            effective_voice, effective_canvas, client_native_zoom
        );
    }
    // The ears write to the client as well, so each message goes out whole.
    let to_client = Arc::new(Mutex::new(client));
    let active_epoch = Arc::new(AtomicU64::new(1));
    let interject_until_ms = Arc::new(AtomicU64::new(0));
    let local_voice = Arc::new(AtomicBool::new(voice_mode || client_voice));
    let gone = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel::<Incoming>();
    if let Some(ears) = ears {
        ears.send(Sound::Client {
            visit,
            events: tx.clone(),
            back: to_client.clone(),
            start,
            epoch: active_epoch.clone(),
            interject_until_ms: interject_until_ms.clone(),
            local_voice: local_voice.clone(),
        })?;
    }
    /// Ensures the TCP reader thread unblocks and `ears` detaches from this session on any exit path.
    struct SessionGuard {
        visit: usize,
        gone: Arc<AtomicBool>,
        to_client: Arc<Mutex<TcpStream>>,
        ears: Option<mpsc::Sender<Sound>>,
    }
    impl Drop for SessionGuard {
        fn drop(&mut self) {
            self.gone.store(true, Ordering::Release);
            let _ = self.to_client.lock().unwrap().shutdown(std::net::Shutdown::Both);
            if let Some(ears) = &self.ears {
                let _ = ears.send(Sound::Disconnect { visit: self.visit });
            }
        }
    }
    let _session_guard = SessionGuard {
        visit,
        gone: gone.clone(),
        to_client: to_client.clone(),
        ears: ears.cloned(),
    };

    let dispatch_non_sound = |arrived: Arrived, ahead: &mut f64, recv_at: f64, tx: &mpsc::Sender<Incoming>| -> bool {
        match arrived {
            Arrived::Clock(at) => {
                *ahead = recv_at - at;
                true
            }
            Arrived::CanvasMode(enabled) => {
                println!("\n[client canvas overlay: {}]", if enabled { "enabled" } else { "disabled" });
                true
            }
            Arrived::NativeZoom(_) | Arrived::VoiceMode(_) | Arrived::Sound(_) => true,
            Arrived::CanvasEvent { id, event, data, .. } => {
                tx.send(Incoming::Event(Event::CanvasEvent { id, event, data })).is_ok()
            }
            Arrived::FrameWithApp { frame: f, active_app } => tx
                .send(Incoming::EventWithApp(Event::Frame(Frame { at: f.at + *ahead, image: f.image }), active_app))
                .is_ok(),
            Arrived::PerformedWithApp { id, at, active_app, output } => {
                let ev = match output {
                    Some(out) => Event::PerformedOutput { id, at: at + *ahead, output: out },
                    None => Event::Performed { id, at: at + *ahead },
                };
                tx.send(Incoming::EventWithApp(ev, active_app)).is_ok()
            }
            Arrived::Event(Event::Frame(f)) => tx.send(Incoming::Event(Event::Frame(Frame { at: f.at + *ahead, image: f.image }))).is_ok(),
            Arrived::PassiveFrame(f) => tx.send(Incoming::PassiveFrame(Frame { at: f.at + *ahead, image: f.image })).is_ok(),
            Arrived::Event(Event::Performed { id, at }) => tx.send(Incoming::Event(Event::Performed { id, at: at + *ahead })).is_ok(),
            Arrived::UserInput { at, kind } => tx.send(Incoming::UserInput { at: at + *ahead, kind }).is_ok(),
            Arrived::Event(e) => tx.send(Incoming::Event(e)).is_ok(),
        }
    };

    // Handle any non-handshake `first_arrived` packet synchronously BEFORE spawning the reader/decode
    // threads so an opening `Sound` or `Frame` packet can never be reordered behind packet #2.
    let mut told_no_ears = false;
    if let Some(first) = first_arrived {
        match first {
            Arrived::Sound(samples) => {
                if let Some(ears) = ears {
                    let _ = ears.send(Sound::Heard { visit, samples });
                } else {
                    told_no_ears = true;
                    println!("the client is sending sound, and this engine was started without --ears, so nobody is listening");
                }
            }
            Arrived::VoiceMode(enabled) => local_voice.store(enabled, Ordering::Release),
            other => {
                if !dispatch_non_sound(other, &mut ahead, start.elapsed().as_secs_f64(), &tx) {
                    gone.store(true, Ordering::Release);
                }
            }
        }
    }

    let ears = ears.cloned();
    // Split TCP reading from PNG decoding so `ToEngine::Sound` goes straight to `ears` without waiting
    // behind full-screen or Retina zoom `decode_png` work, while preserving exact FIFO ordering across
    // all non-sound events (`Frame`, `Performed`, `Refused`, `Typed`, `ZoomImage`, etc.).
    let (raw_tx, raw_rx) = mpsc::channel::<(ToEngine, Vec<u8>, f64)>();

    let left_decode = gone.clone();
    let to_client_decode = to_client.clone();
    std::thread::spawn(move || {
        while let Ok((message, picture, recv_at)) = raw_rx.recv() {
            let Ok(arrived) = receiver.decode(message, picture) else {
                left_decode.store(true, Ordering::Release);
                let _ = to_client_decode.lock().unwrap().shutdown(std::net::Shutdown::Both);
                return;
            };
            if !dispatch_non_sound(arrived, &mut ahead, recv_at, &tx) {
                left_decode.store(true, Ordering::Release);
                let _ = to_client_decode.lock().unwrap().shutdown(std::net::Shutdown::Both);
                return;
            }
        }
        left_decode.store(true, Ordering::Release);
    });

    let left_reader = gone.clone();
    let lv_reader = local_voice.clone();
    std::thread::spawn(move || {
        let mut told = told_no_ears;
        while !left_reader.load(Ordering::Acquire) {
            let Ok((message, picture)) = receive::<ToEngine>(&mut from_client) else {
                break;
            };
            match message {
                ToEngine::Sound => {
                    if let Some(ears) = &ears {
                        if ears.send(Sound::Heard { visit, samples: engine::hear::from_bytes(&picture) }).is_err() {
                            break;
                        }
                    } else if !std::mem::replace(&mut told, true) {
                        println!("the client is sending sound, and this engine was started without --ears, so nobody is listening");
                    }
                }
                ToEngine::VoiceMode { enabled } => {
                    lv_reader.store(enabled, Ordering::Release);
                }
                other => {
                    let recv_at = start.elapsed().as_secs_f64();
                    if raw_tx.send((other, picture, recv_at)).is_err() {
                        break;
                    }
                }
            }
        }
        // Dropping `raw_tx` lets the decode worker drain any buffered non-sound frames and then mark `gone = true`.
    });

    let pmode = if set.frame_mode == FrameMode::Regions { PromptMode::RegionsLocal } else { PromptMode::Squares };
    let effort = if set.think_mode == ThinkMode::Off { prompt::EFFORT_OFF } else { prompt::EFFORT };
    let effective_zoom = zoom_mode && pmode == PromptMode::RegionsLocal;
    let mut set = set;
    set.allow_zoom = set.allow_zoom || effective_zoom;
    set.client_native_zoom = client_native_zoom && set.allow_zoom;
    let system = prompt::tokens_with_options(&tok, pmode, effort, PromptOptions { voice: effective_voice, canvas: effective_canvas, macos: macos_prompt, zoom: effective_zoom });
    if let Some(tr) = &mut tracer {
        tr.write(serde_json::json!({
            "event": "session_start",
            "frame_mode": format!("{:?}", set.frame_mode),
            "think_mode": format!("{:?}", set.think_mode),
            "diff_threshold": set.diff_threshold,
            "compact_idle_tokens": set.compact_idle_tokens,
            "compact_hard_tokens": set.compact_hard_tokens,
            "compact_upper_tokens": set.compact_upper_tokens,
            "quiet_when_idle": set.quiet_when_idle,
            "peek_words": set.peek_words,
            "silent_sentinel": set.silent_sentinel,
            "voice": effective_voice,
            "canvas": effective_canvas,
            "macos_prompt": macos_prompt,
            "zoom": effective_zoom,
            "client_native_zoom": set.client_native_zoom,
        }));
    }
    let mut stream = Stream::new(mind, tok, &system, set, recorder)?;
    let mut meter = Meter::default();
    let mut reads: Vec<(f64, Timing)> = vec![];
    let (mut received, mut last_frames_read, mut last_compactions) = (0usize, 0usize, 0usize);
    let now = || start.elapsed().as_secs_f64();
    let mut next = None;
    let mut broken = false;
    while !gone.load(Ordering::Acquire) && !broken {
        // Take in everything that has arrived, then do one piece of work.
        let waiting = match next.take() {
            Some(t) => match rx.recv_timeout(t) {
                Ok(e) => Some(e),
                Err(mpsc::RecvTimeoutError::Timeout) => None,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            },
            None => None,
        };
        for item in waiting.into_iter().chain(rx.try_iter()) {
            let t = now();
            match item {
                Incoming::Event(e) | Incoming::EventWithApp(e, None) => {
                    if matches!(e, Event::Typed(_) | Event::Heard(_))
                        && local_voice.load(Ordering::Acquire)
                    {
                        let new_epoch = active_epoch.fetch_add(1, Ordering::SeqCst) + 1;
                        let _ = send(&mut *to_client.lock().unwrap(), &Out::StopSound { epoch: new_epoch }, &[]);
                    }
                    received += matches!(e, Event::Frame(_)) as usize;
                    if let Some(tr) = &mut tracer {
                        tr.on_event(&e, t);
                    }
                    meter.arrived(&e, t, stream.writing());
                    stream.deliver(e, t)?;
                }
                Incoming::EventWithApp(e, Some(app)) => {
                    stream.set_active_app(Some(app));
                    received += matches!(e, Event::Frame(_)) as usize;
                    if let Some(tr) = &mut tracer {
                        tr.on_event(&e, t);
                    }
                    meter.arrived(&e, t, stream.writing());
                    stream.deliver(e, t)?;
                }
                Incoming::PassiveFrame(f) => {
                    received += 1;
                    stream.ingest_video_frame(f, t)?;
                }
                Incoming::UserInput { at, kind } => {
                    stream.notify_user_input(&kind, t);
                    println!("\n[{t:7.2}] [user takeover: {kind}]");
                    if let Some(tr) = &mut tracer {
                        tr.write(serde_json::json!({
                            "event": "user_takeover",
                            "t_s": t,
                            "at": at,
                            "kind": kind,
                        }));
                    }
                }
            }
        }
        let began = now();
        let (worked, out) = stream.step(began)?;
        let after = now();
        if worked {
            meter.stepped(after - began, &out, after, stream.seen(), stream.writing(), &stream.openings);
        }
        if stream.compactions > last_compactions {
            last_compactions = stream.compactions;
            if let Some(tr) = &mut tracer {
                tr.write(serde_json::json!({
                    "event": "compaction",
                    "t_s": after,
                    "count": stream.compactions,
                    "episode_compactions": stream.episode_compactions,
                    "full_compactions": stream.full_compactions,
                    "episode_tokens": stream.mind.episode_tokens(),
                    "context_tokens_after": stream.mind.context_tokens(),
                }));
            }
        }
        for o in &out {
            if matches!(o, Out::Interject) {
                let until = start.elapsed().as_millis() as u64 + 1800;
                interject_until_ms.store(until, Ordering::Release);
            }
            if let Some(tr) = &mut tracer {
                tr.on_out(o, after, &stream.openings, stream.compactions, stream.mind.context_tokens());
            }
            if send(&mut *to_client.lock().unwrap(), o, &[]).is_err() {
                broken = true;
                break;
            }
        }
        if stream.frames_read != last_frames_read {
            last_frames_read = stream.frames_read;
            if let Some(seen) = stream.seen() {
                if let Some(tr) = &mut tracer {
                    let latest = stream.regions().iter().enumerate().rev().find_map(|(id, r)| r.map(|rect| (id, rect.box_1000)));
                    tr.write(serde_json::json!({
                        "event": "frame_read",
                        "t_s": after,
                        "frame_at": seen.at,
                        "squares": seen.squares,
                        "held": seen.held.map(|h| format!("{h:?}")),
                        "regions_len": stream.regions().len(),
                        "latest_region": latest,
                        "context_tokens": stream.mind.context_tokens(),
                    }));
                }
                reads.push((after, seen));
            }
            if reads.len().is_multiple_of(100) {
                println!("frames {} to {}: {}", reads.len() - 99, reads.len(), lag(&reads[reads.len() - 100..]));
            }
        }
        if !worked && !broken {
            next = Some(stream.wake().map_or(Duration::from_millis(500), |w| Duration::from_secs_f64((w - now()).clamp(0.0005, 0.5))));
        }
    }
    let seconds = now();
    if let Some(tr) = &mut tracer {
        tr.flush_pending(seconds, stream.compactions, stream.mind.context_tokens());
        tr.write(serde_json::json!({
            "event": "session_end",
            "t_s": seconds,
            "frames_received": received,
            "frames_read": reads.len(),
            "dropped_frames": stream.dropped_frames,
            "actions": meter.acts,
            "compactions": stream.compactions,
            "episode_compactions": stream.episode_compactions,
            "full_compactions": stream.full_compactions,
            "final_context_tokens": stream.mind.context_tokens(),
        }));
    }
    println!(
        "\nran {seconds:.0} s: {received} frames received, {} read, {} skipped because a newer one came first, {} actions, {} compactions ({} episode, {} full; final context {} tokens)",
        reads.len(), stream.dropped_frames, meter.acts, stream.compactions, stream.episode_compactions, stream.full_compactions, stream.mind.context_tokens()
    );
    print!("{}", meter.report(&stream.openings));
    if reads.is_empty() {
        return Ok(());
    }
    // The first frame is the whole screen, and is reported by itself.
    let (whole, v) = (reads[0], &reads[1..]);
    match speeds {
        Some(s) => println!("the first frame was the whole screen: {} squares, about {:.0} ms to encode and read", whole.1.squares, whole.1.squares as f64 * (1.0 / s.encode + 1.0 / s.read) * 1000.0),
        None => println!("the first frame was the whole screen: {} squares", whole.1.squares),
    }
    if v.is_empty() {
        return Ok(());
    }
    let mut squares: Vec<usize> = v.iter().map(|r| r.1.squares).collect();
    squares.sort_unstable();
    let at = |p: usize| squares[(squares.len() - 1) * p / 10];
    println!(
        "after that, squares given to the model per frame read: median {}, 90% {}, most {}; {:.0} tokens a second over {} frames",
        at(5), at(9), at(10), squares.iter().sum::<usize>() as f64 / seconds, v.len()
    );
    let part = |a: f64, b: f64| v.iter().filter(|x| x.0 >= a * seconds && x.0 < b * seconds).copied().collect::<Vec<_>>();
    println!("  from capture to arriving at the engine: {}", spread(v.iter().map(|r| r.1.arrived - r.1.at)));
    println!("  waiting for the engine, encoding and reading: {}", lag(v));
    println!("  from capture to having been read, when not held on purpose: {}", spread(v.iter().filter(|r| r.1.held.is_none()).map(|r| r.0 - r.1.at)));
    for (when, v) in [("first tenth of the run", part(0.0, 0.1)), ("last tenth of the run", part(0.9, 1.1))] {
        if !v.is_empty() {
            println!("    {when}: {}", lag(&v));
        }
    }
    for (why, name) in [
        (Hold::Writing, "while the model was writing"),
        (Hold::AfterAction, "until the last action had happened"),
        (Hold::Hearing, "while the user was speaking"),
        (Hold::Idle, "while idle waiting for the user"),
    ] {
        let held: Vec<f64> = v.iter().filter(|r| r.1.held == Some(why)).map(|r| r.1.free - r.1.arrived).collect();
        if !held.is_empty() {
            println!("  held on purpose {name}: {} frames, for {}", held.len(), spread(held.into_iter()));
        }
    }
    Ok(())
}

/// Time a frame spent on the engine's side that was not on purpose: from when it could be read until it had been.
fn lag(v: &[(f64, Timing)]) -> String {
    spread(v.iter().map(|(done, t)| done - t.free))
}

fn spread(seconds: impl Iterator<Item = f64>) -> String {
    let mut a: Vec<f64> = seconds.map(|s| s * 1000.0).collect();
    a.sort_by(f64::total_cmp);
    if a.is_empty() {
        return "no frames".into();
    }
    let at = |p: f64| a[((a.len() - 1) as f64 * p) as usize];
    format!("median {:.0} ms, 90% {:.0} ms, longest {:.0} ms", at(0.5), at(0.9), at(1.0))
}

fn parse_think(s: &str) -> Result<ThinkMode> {
    match s {
        "auto" => Ok(ThinkMode::Auto),
        "off" => Ok(ThinkMode::Off),
        other => {
            if let Some(n) = other.strip_prefix("adaptive:") {
                Ok(ThinkMode::Adaptive { followup_max: n.parse().with_context(|| format!("bad --think value {s:?}"))? })
            } else {
                bail!("unknown --think {s:?} (use auto, off, or adaptive:N)")
            }
        }
    }
}

/// Extracts genuine user-typed/spoken/canvas-event lines from `<|im_start|>user\n` blocks, ignoring
/// `<|im_start|>tool\n` outputs, vision tokens, and engine-injected metadata headers (`Active app:`, `Region N`, etc.).
fn user_words_in(given: &str) -> String {
    let mut out = Vec::new();
    for block in given.split("<|im_start|>user\n").skip(1) {
        let body = block.split_once("<|im_end|>").map_or(block, |(b, _)| b);
        let no_vision: String = body
            .split("<|vision_start|>")
            .map(|p| p.split_once("<|vision_end|>").map_or(p, |q| q.1))
            .collect();
        for line in no_vision.lines() {
            let t = line.trim();
            if t.is_empty()
                || t.starts_with("Active app:")
                || t.starts_with("Held keys:")
                || t.starts_with("Region ")
                || t.starts_with("Full screen (region ")
                || t.starts_with("Changed region ")
                || t.starts_with("Context compacted")
            {
                continue;
            }
            out.push(t.to_string());
        }
    }
    out.join(" ")
}

/// Stands in for the model with no case to follow. It answers whatever is typed, spoken, or emitted by a canvas
/// widget, and stays quiet on screen-only or post-tool frames so live terminal capture never feeds back into itself.
fn script(context: &str) -> String {
    // What it has been given since its last turn.
    let closed = context.ends_with("<|im_start|>assistant\n<think></think>");
    let context = context
        .strip_suffix("<|im_start|>assistant\n<think></think>")
        .or_else(|| context.strip_suffix("<|im_start|>assistant\n<think>"))
        .unwrap_or(context);
    let given = match context.rsplit_once("<|im_start|>assistant") {
        Some((_, last)) => last.split_once("<|im_end|>\n").map_or("", |g| g.1),
        None => context.find("<|im_start|>user\n").map_or("", |from| &context[from..]),
    };
    let words = user_words_in(given);
    let pre = if closed { "" } else { "</think>" };
    if !words.trim().is_empty() {
        let lower = words.to_ascii_lowercase();
        let thought = if closed { "" } else { "This is a stand-in for the model, so there is nothing to think about.</think>" };
        if words.starts_with("[Canvas #") {
            return format!("{thought}Got your canvas interaction: {}<|im_end|>", words.trim());
        }
        if lower.contains("clear canvas") {
            let clear = engine::action::Action::Canvas(engine::action::CanvasOp {
                action: "clear".into(),
                id: None,
                r#box: None,
                title: None,
                html: None,
                css: None,
                js: None,
                interactive: None,
                draggable: None,
                frameless: None,
            })
            .written();
            return format!("{thought}Cleared the canvas.{clear}<|im_end|>");
        }
        if lower.contains("whiteboard") || lower.contains("sketchpad") || lower.contains("canvas demo") {
            let mount = engine::action::Action::Canvas(engine::action::CanvasOp {
                action: "mount".into(),
                id: Some("demo".into()),
                r#box: Some([560, 80, 960, 860]),
                title: Some("Interactive Whiteboard".into()),
                html: Some("<div style=\"display:flex;flex-direction:column;gap:12px;height:100%\"><div id=\"math-box\" style=\"font-size:19px;padding:12px 14px;border-radius:4px;background:rgba(10,10,10,0.035);border:1px solid rgba(10,10,10,0.12)\"></div><div id=\"pad\" style=\"flex:1;min-height:220px\"></div><button id=\"done-btn\" style=\"padding:9px 16px;border-radius:4px;border:none;background:#0A0A0A;color:#FAFAFA;font-weight:500;cursor:pointer\">Check my work</button></div>".into()),
                css: None,
                js: Some("el.querySelector('#math-box').innerHTML = canvas.renderMath('Solve: x^2 - 5x + 6 = 0'); canvas.makeSketchpad(el.querySelector('#pad'), {id: 'demo'}); el.querySelector('#done-btn').onclick = () => emit('check', {status: 'clicked'}); return 'mounted demo whiteboard';".into()),
                interactive: Some(true),
                draggable: Some(true),
                frameless: None,
            })
            .written();
            return format!("{thought}Opening an interactive whiteboard on your screen.{mount}<|im_end|>");
        }
        if lower.contains("cat") {
            let cat = engine::action::Action::Canvas(engine::action::CanvasOp {
                action: "mount".into(),
                id: Some("cat".into()),
                r#box: Some([360, 220, 640, 620]),
                title: None,
                html: Some("<svg viewBox=\"0 0 240 240\" style=\"width:100%;height:100%;overflow:visible;filter:drop-shadow(0 0 2px rgba(255,255,255,0.8))\"><polygon points=\"42,95 62,25 104,72\" fill=\"rgba(10,10,10,0.08)\" stroke=\"#0A0A0A\" stroke-width=\"3.5\" stroke-linejoin=\"round\"/><polygon points=\"198,95 178,25 136,72\" fill=\"rgba(10,10,10,0.08)\" stroke=\"#0A0A0A\" stroke-width=\"3.5\" stroke-linejoin=\"round\"/><polygon points=\"112,132 128,132 120,144\" fill=\"#0A0A0A\"/><path d=\"M 120 144 Q 108 158 96 150 M 120 144 Q 132 158 144 150\" fill=\"none\" stroke=\"#0A0A0A\" stroke-width=\"3\" stroke-linecap=\"round\"/><path d=\"M 30 132 L 88 136 M 24 148 L 88 146 M 34 164 L 90 156 M 210 132 L 152 136 M 216 148 L 152 146 M 206 164 L 150 156\" stroke=\"#0A0A0A\" stroke-width=\"2.5\" stroke-linecap=\"round\"/></svg>".into()),
                css: None,
                js: None,
                interactive: Some(false),
                draggable: None,
                frameless: Some(true),
            })
            .written();
            return format!("{thought}Drew transparent cat ears and whiskers right on screen.{cat}<|im_end|>");
        }
        if lower.contains("circle") || lower.contains("draw") {
            let draw = engine::action::Action::CanvasDraw(engine::action::CanvasDraw {
                shape: "circle".into(),
                id: Some("hint".into()),
                coordinate: Some((500, 500)),
                text: Some("Right here".into()),
                color: Some("#0A0A0A".into()),
                radius: Some(42),
                stroke: Some(3),
                font_size: Some(15),
                ..Default::default()
            })
            .written();
            return format!("{thought}Pointing it out on your screen.{draw}<|im_end|>");
        }
        return format!("{thought}I am only a stand-in. I was given: {}<|im_end|>", words.trim().replace('\n', " "));
    }
    format!("{pre}<|im_end|>")
}
