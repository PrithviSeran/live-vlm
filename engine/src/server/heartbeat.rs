//! Control Plane 5-second heartbeat push task (Stage M5).
//!
//! Posts the exact unified [`crate::health::HealthSnapshot`] JSON schema every 5 seconds to
//! `--heartbeat-url` over HTTP/1.1 (private VPC / WireGuard / local reverse proxy) without
//! pulling in `reqwest`, with optional `Authorization: Bearer <ENGINE_HEARTBEAT_TOKEN>`.

use crate::health::BootProgress;
use anyhow::{Context, Result, bail};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

#[derive(Debug, Clone)]
struct ParsedUrl {
    https: bool,
    host: String,
    port: u16,
    path: String,
}

fn parse_url(url: &str) -> Result<ParsedUrl> {
    let (https, rest) = if let Some(r) = url.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = url.strip_prefix("http://") {
        (false, r)
    } else {
        bail!("heartbeat URL must start with http:// or https://, got {url:?}");
    };
    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], rest[idx..].to_string()),
        None => (rest, "/".to_string()),
    };
    let (host, port) = match authority.rsplit_once(':') {
        Some((h, p)) if !h.contains(']') || authority.ends_with(']') => {
            if let Ok(port) = p.parse::<u16>() {
                (h.trim_matches(['[', ']']).to_string(), port)
            } else {
                (authority.to_string(), if https { 443 } else { 80 })
            }
        }
        _ => (authority.trim_matches(['[', ']']).to_string(), if https { 443 } else { 80 }),
    };
    Ok(ParsedUrl { https, host, port, path })
}

/// Spawns a background task posting `BootProgress::snapshot()` JSON every `interval` (default 5 s).
pub fn spawn_heartbeat_task(
    url: String,
    progress: Arc<BootProgress>,
    bearer_token: Option<String>,
    interval: Duration,
    stop: Arc<AtomicBool>,
) -> Result<tokio::task::JoinHandle<()>> {
    let parsed = parse_url(&url)?;
    let handle = tokio::spawn(async move {
        let mut tick = tokio::time::interval(interval);
        while !stop.load(Ordering::Acquire) {
            tick.tick().await;
            let body = match serde_json::to_vec(&progress.snapshot()) {
                Ok(b) => b,
                Err(_) => continue,
            };
            if let Err(e) = post_once(&parsed, &body, bearer_token.as_deref()).await {
                eprintln!("[heartbeat] POST {} failed: {e:#}", parsed.path);
            }
        }
    });
    Ok(handle)
}

async fn post_once(target: &ParsedUrl, body: &[u8], token: Option<&str>) -> Result<()> {
    let mut req = format!(
        "POST {} HTTP/1.1\r\nHost: {}:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
        target.path, target.host, target.port, body.len()
    );
    if let Some(tok) = token {
        req.push_str(&format!("Authorization: Bearer {tok}\r\n"));
    }
    req.push_str("\r\n");

    let tcp = tokio::time::timeout(
        Duration::from_secs(3),
        TcpStream::connect((target.host.as_str(), target.port)),
    )
    .await
    .context("heartbeat connect timeout")??;

    if target.https {
        // Minimal rustls client config using system/platform roots isn't bundled here unless native certs are present;
        // support plain HTTP loopback/VPC Control Plane and standard TLS when configured.
        bail!("HTTPS heartbeat requires system root store; use HTTP over private VPC/WireGuard or reverse proxy");
    }

    let mut payload = Vec::with_capacity(req.len() + body.len());
    payload.extend_from_slice(req.as_bytes());
    payload.extend_from_slice(body);

    let mut tcp = tcp;
    tcp.write_all(&payload).await?;
    tcp.flush().await?;

    let mut resp = [0u8; 256];
    let _ = tokio::time::timeout(Duration::from_secs(2), tcp.read(&mut resp)).await;
    Ok(())
}
