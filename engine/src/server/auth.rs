//! Offline Ed25519 JWT verifier for `/v1/stream` WebSocket upgrades (Stage M5).
//!
//! Enforces the unified token schema across all 3 design docs:
//! `{ iss, sub, sid, pod_id, jti, iat, exp (<= iat + 300s), tier, resume, trace_opt_in, max_idle_s }`
//! with zero network round-trips (< 50 us per verification) and an in-memory `jti` replay cache.

use anyhow::{Context, Result, bail, ensure};
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_TOKEN_TTL_SECS: u64 = 300;
const CLOCK_SKEW_SECS: u64 = 30;

fn default_tier() -> String {
    "pro".to_string()
}

fn default_max_idle_s() -> u64 {
    300
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JwtClaims {
    pub iss: String,
    pub sub: String,
    pub sid: String,
    pub pod_id: String,
    pub jti: String,
    pub iat: u64,
    pub exp: u64,
    #[serde(default = "default_tier")]
    pub tier: String,
    #[serde(default)]
    pub resume: bool,
    #[serde(default)]
    pub trace_opt_in: bool,
    #[serde(default = "default_max_idle_s")]
    pub max_idle_s: u64,
}

#[derive(Debug, Deserialize)]
struct JwtHeader {
    alg: String,
    #[serde(default)]
    typ: Option<String>,
}

pub struct JwtVerifier {
    key: VerifyingKey,
    expected_iss: Option<String>,
    expected_pod_id: Option<String>,
    seen_jti: Mutex<HashMap<String, u64>>,
}

impl JwtVerifier {
    pub fn from_verifying_key(
        key: VerifyingKey,
        expected_iss: Option<String>,
        expected_pod_id: Option<String>,
    ) -> Self {
        Self {
            key,
            expected_iss,
            expected_pod_id,
            seen_jti: Mutex::new(HashMap::new()),
        }
    }

    /// Loads an Ed25519 public key from a file containing either:
    /// - SubjectPublicKeyInfo PEM (`-----BEGIN PUBLIC KEY-----`),
    /// - 32 raw bytes, or
    /// - base64 / base64url / hex encoded 32-byte key (optional `ed25519:` prefix).
    pub fn from_file(
        path: &Path,
        expected_iss: Option<String>,
        expected_pod_id: Option<String>,
    ) -> Result<Self> {
        let raw = std::fs::read(path).with_context(|| format!("reading JWT pubkey {}", path.display()))?;
        let key = parse_ed25519_pubkey(&raw)?;
        Ok(Self::from_verifying_key(key, expected_iss, expected_pod_id))
    }

    pub fn verify(&self, token: &str) -> Result<JwtClaims> {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        self.verify_at(token, now)
    }

    pub fn verify_at(&self, token: &str, now_unix: u64) -> Result<JwtClaims> {
        let mut parts = token.split('.');
        let (Some(h_b64), Some(p_b64), Some(s_b64), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            bail!("malformed JWT: expected 3 dot-separated segments");
        };

        let header_bytes = URL_SAFE_NO_PAD.decode(h_b64).context("invalid JWT header base64url")?;
        let header: JwtHeader = serde_json::from_slice(&header_bytes).context("invalid JWT header JSON")?;
        ensure!(header.alg == "EdDSA", "unsupported JWT alg {:?}, expected EdDSA", header.alg);
        ensure!(
            header.typ.as_deref().is_none_or(|t| t == "JWT"),
            "unsupported JWT typ {:?}, expected JWT",
            header.typ
        );

        let sig_bytes = URL_SAFE_NO_PAD.decode(s_b64).context("invalid JWT signature base64url")?;
        ensure!(sig_bytes.len() == 64, "invalid Ed25519 signature length {}", sig_bytes.len());
        let sig = Signature::from_slice(&sig_bytes).context("invalid Ed25519 signature bytes")?;

        let signing_input = format!("{h_b64}.{p_b64}");
        self.key
            .verify_strict(signing_input.as_bytes(), &sig)
            .context("JWT Ed25519 signature verification failed")?;

        let payload_bytes = URL_SAFE_NO_PAD.decode(p_b64).context("invalid JWT payload base64url")?;
        let claims: JwtClaims = serde_json::from_slice(&payload_bytes).context("invalid JWT claims JSON")?;

        ensure!(!claims.sub.is_empty() && !claims.sid.is_empty() && !claims.jti.is_empty(), "empty required JWT claim");
        ensure!(claims.exp > now_unix, "JWT expired (exp={} <= now={now_unix})", claims.exp);
        ensure!(
            claims.iat <= now_unix.saturating_add(CLOCK_SKEW_SECS),
            "JWT issued in the future (iat={} > now={now_unix})",
            claims.iat
        );
        ensure!(
            claims.exp >= claims.iat && claims.exp - claims.iat <= MAX_TOKEN_TTL_SECS,
            "JWT TTL {}s exceeds maximum {MAX_TOKEN_TTL_SECS}s",
            claims.exp.saturating_sub(claims.iat)
        );
        if let Some(expected) = &self.expected_iss {
            ensure!(&claims.iss == expected, "JWT issuer {:?} != expected {:?}", claims.iss, expected);
        }
        if let Some(expected_pod) = &self.expected_pod_id
            && expected_pod != "*"
        {
            ensure!(
                &claims.pod_id == expected_pod,
                "JWT pod_id {:?} != this pod {:?}",
                claims.pod_id,
                expected_pod
            );
        }

        // Single-use JTI replay check (prunes expired entries on every call).
        let mut seen = self.seen_jti.lock().unwrap_or_else(|e| e.into_inner());
        seen.retain(|_, &mut exp| exp > now_unix);
        if seen.contains_key(&claims.jti) {
            bail!("replayed JWT jti {:?}", claims.jti);
        }
        seen.insert(claims.jti.clone(), claims.exp);
        Ok(claims)
    }
}

/// Signs `JwtClaims` into a compact `EdDSA` JWS (`header.payload.signature`).
pub fn sign_jwt(signing_key: &SigningKey, claims: &JwtClaims) -> Result<String> {
    let header_b64 = URL_SAFE_NO_PAD.encode(br#"{"alg":"EdDSA","typ":"JWT"}"#);
    let payload_b64 = URL_SAFE_NO_PAD.encode(serde_json::to_vec(claims)?);
    let signing_input = format!("{header_b64}.{payload_b64}");
    let sig = signing_key.sign(signing_input.as_bytes());
    let sig_b64 = URL_SAFE_NO_PAD.encode(sig.to_bytes());
    Ok(format!("{signing_input}.{sig_b64}"))
}

fn parse_ed25519_pubkey(raw: &[u8]) -> Result<VerifyingKey> {
    if raw.len() == 32 {
        let arr: [u8; 32] = raw.try_into().unwrap();
        return VerifyingKey::from_bytes(&arr).context("invalid raw 32-byte Ed25519 public key");
    }
    let text = std::str::from_utf8(raw).context("JWT public key is neither 32 raw bytes nor UTF-8")?;
    let trimmed = text.trim();

    // PEM SubjectPublicKeyInfo (OID 1.3.101.112 -> 12-byte DER header + 32-byte key = 44 bytes).
    if trimmed.contains("-----BEGIN PUBLIC KEY-----") {
        let b64: String = trimmed
            .lines()
            .filter(|l| !l.starts_with("-----"))
            .collect();
        let der = base64::engine::general_purpose::STANDARD
            .decode(b64.trim())
            .context("invalid PEM base64")?;
        ensure!(der.len() >= 32, "Ed25519 SPKI DER too short ({} bytes)", der.len());
        let key_bytes: [u8; 32] = der[der.len() - 32..].try_into().unwrap();
        return VerifyingKey::from_bytes(&key_bytes).context("invalid Ed25519 SPKI key");
    }

    let body = trimmed.strip_prefix("ed25519:").unwrap_or(trimmed);
    if body.len() == 64 && body.bytes().all(|b| b.is_ascii_hexdigit()) {
        let mut out = [0u8; 32];
        for (i, pair) in body.as_bytes().as_chunks::<2>().0.iter().enumerate() {
            let s = std::str::from_utf8(pair).unwrap();
            out[i] = u8::from_str_radix(s, 16)?;
        }
        return VerifyingKey::from_bytes(&out).context("invalid hex Ed25519 public key");
    }
    let decoded = URL_SAFE_NO_PAD
        .decode(body)
        .or_else(|_| base64::engine::general_purpose::STANDARD.decode(body))
        .context("could not decode Ed25519 public key as PEM, hex, or base64")?;
    ensure!(decoded.len() == 32, "decoded Ed25519 public key must be 32 bytes, got {}", decoded.len());
    let arr: [u8; 32] = decoded.try_into().unwrap();
    VerifyingKey::from_bytes(&arr).context("invalid base64 Ed25519 public key")
}
