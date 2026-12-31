# Repository Agent Guidelines (`local-streaming-computer-use`)

Always follow [`CONTRIBUTING.md`](CONTRIBUTING.md) (provenance labels, Group A vs. B rules, local-first verification ladder, fresh adversarial subagent review before spend/deploy, and zero-warning `cargo clippy --all-targets -- -D warnings && cargo test --release`).

---

## 1. Core Engineering Principles

1. **Diagnose From Real Traces Before Theorizing (`$0` First):**
   - For any live bug, inspect **both** the client trace (`~/Library/Logs/LiveVLM/session-*.jsonl`) and the engine logs (`/tmp/livevlm-engine.log` + `/tmp/traces/session-*.jsonl`) side by side before proposing fixes.
   - Separate **model limitations** from **engine/client bugs** mathematically using timestamps, frame counts, region IDs, and audio durations (e.g., frozen `frame_at` timestamps prove a capture stall; `audio_dur > MAX_QUEUED` proves ring-buffer truncation; literature + pixel audits distinguish base-model spatial blind spots from coordinate bugs).
2. **Design & De-Risk Before Coding:**
   - For multi-file systems, write a focused design doc (`* design.md`, local-only per `.gitignore`) with explicit invariants, failure recovery matrices, and unit economics *before* implementing.
   - Test the riskiest external assumption cheaply ($0.50–$2) before building infrastructure around it (e.g., benchmark actual H200 ↔ Cloudflare R2 bandwidth before committing the cloud provisioner to R2-only).
   - **Prefer radical simplicity over premature infra:** e.g., ephemeral per-pod SPKI certificate pinning already works in `mac-client` and beats dynamic DNS + wildcard ACME cert distribution for v1.
3. **Product & UX Restraint (`LiveVLM.app`):**
   - Keep consumer UI ultra-minimal (3D Metal orb + single session action + floating active-session orb + right-click `Quit` only + `Quit`/`Cancel` confirmation only).
   - Never expose internal developer controls, RunPod API keys, or pod-termination options in end-user UI. Never ship provider API keys to client devices — keep them strictly server-side behind an authenticated Control Plane.
4. **Shared Predicates for State Machines:**
   - When modifying decode/stopping/compaction logic in `engine/src/stream.rs`, route `write_token`, `is_decoding_next`, and `needs_pre_write_mark` through a **single shared helper** so `MultiUserScheduler` and `Stream` can never desync.

---

## 2. Subagents vs. Swarms

### When to Use Subagents (`invoke_subagent`) — Default
Use `invoke_subagent` proactively for parallel work and independent verification:
- **Parallel design / research tracks:** Fan out independent design docs or deep codebase investigations simultaneously (e.g., 3 design agents for Fast Boot, Multi-User Batching, and Cloud Orchestration).
- **Mandatory Fresh Adversarial Review (Before GPU Spend, Packaging, or Deploy):**
  - Spawn a read-only `research` subagent with a focused adversarial reviewer role (`Adversarial CUDA & Systems Reviewer`, `Adversarial Capture & Compaction Reviewer`, etc.) to audit `git diff` specifically for lock-ordering/deadlocks, OS API traps, KV/scheduler desync, secret hygiene, and subtle edge cases.
  - Fix every confirmed P0/P1 finding before deploying or spending GPU credits.
- **Parallel Verification & Build:** Run `Engine Verifier` (`self`), `Mac Client & App Builder` (`self`), and `Adversarial Reviewer` (`research`) concurrently in the same turn.
- **Reuse & Reactive Wakeup:** Send follow-up re-verification requests to existing subagents via `send_message` rather than spawning duplicates. Never poll subagents in a loop — stop calling tools and let the system wake you when they finish.

### When to Use a Swarm (`swarm`)
- **NEVER start or inspect a swarm unprompted.** Only use the `swarm` tool when the user explicitly invokes `/swarm` or a conversation already has an active swarm.
- Best suited for large, multi-subsystem builds where multiple autonomous workers coordinate on a shared board using isolated `workspace: "share"` working copies (e.g., building `cloud/`, `engine` fast-boot, and `LiveVLM.app` `CloudClient` in parallel).

### Concurrent-Agent Git Hygiene (CRITICAL)
Another agent may be working in the same repository concurrently:
- Always inspect `git status -s` before staging or committing.
- **Never** run `git add -A`, `git add .`, or `git commit -a`.
- Always commit with explicit paths: `git commit --only <file1> <file2> ...`.
- Never commit `engine/results/*`, `/* design.md` (intentionally gitignored), weights, `.venv/`, or secrets.

---

## 3. Local-First Verification Checklist (`$0` Gate)

Run the relevant full checks **before** committing, packaging, or renting GPU time:

### Engine (`engine/`)
```bash
cd engine \
  && cargo clippy --all-targets -- -D warnings \
  && cargo clippy --all-targets --features server -- -D warnings \
  && cargo test --release --test stream \
  && cargo test --release --features server --lib \
  && cargo test --release --features server --test server_ws
```

### Mac Client & Signed App (`mac-client/`)
```bash
cd mac-client \
  && cargo clippy --all-targets -- -D warnings \
  && cargo test --release \
  && ./app/build_app.sh --dmg
```
- Verify signatures: `codesign --verify --deep --strict mac-client/target/LiveVLM.app` and `codesign --verify mac-client/target/LiveVLM-0.1.0-arm64.dmg`.
- **Relaunch gotcha:** `open LiveVLM.app` focuses an already-running instance instead of restarting it — always `pkill -x LiveVLM` first, and remember `/Applications/LiveVLM.app` is a separate copy from `mac-client/target/LiveVLM.app`.

### Sensory / Artifact Verification
- **TTS / Audio changes:** Synthesize real WAVs from actual session trace turns through `mac-client/pocket_mlx.py` and listen/inspect directly — never rely on unit tests alone for neural TTS phrasing or alignment.
- **Canvas / UI changes:** Verify JS execution and DOM IDs via the headless WebKit test in `mac-client/src/canvas.rs` (`cargo test --release`).

---

## 4. Hard-Won Platform & Engine Gotchas

- **macOS 15+ ScreenCaptureKit Window Exclusion (`mac-client/src/source.rs`):**
  - `NSWindow.sharingType = .none` is **ignored** by ScreenCaptureKit (`SCStream` and `SCScreenshotManager`) on macOS 15+.
  - Exclude `LiveVLM.app` once at stream creation via `SCContentFilter::with_excluding_applications` (using `LiveVLM.app`'s PID passed on `connect`). Because `canvas-overlay` runs in a separate helper process, this hides all current and future `LiveVLM.app` panels (`stagePanel`, `floatingOrbPanel`, `floatingMenuPanel`) with **zero** live `update_content_filter` mutations while keeping `canvas-overlay` visible.
  - Always attach an `SCStreamDelegateTrait` (`SCStream::new_with_delegate`) with an isolated per-stream `Arc<AtomicBool>` stop flag, stop and drop the old `SCStream` completely before starting a replacement, and keep the `SCScreenshotManager` liveness watchdog (`450 ms` post-action / `2.5 s` idle) active so silent OS stalls never blind the engine.
- **Local Pocket TTS & CoreAudio (`play.rs`, `local_tts.rs`, `pocket_mlx.py`):**
  - Pocket TTS synthesizes at `14–16×` real time. **Never** drain from the front of `PlaybackQueue` on overflow (ripping chunks off the live playhead turns speech into fast-forward gibberish). Keep condvar backpressure in the stdout reader (`PACE_HIGH_WATER = 20 s`), cap `MAX_QUEUED = 120 s` dropping excess incoming tail only, and keep chunks `<= ~24` words (splitting on `;`, `—`, `,`, `:`) so Pocket TTS stays within its `~50`-token alignment sweet spot.
- **Engine N-gram & BPE Details (`engine/src/model.rs`, `engine/src/stream.rs`):**
  - `Ngram::forward_cuda()` (`T > 1` prefill) reads CPU mmap, while `upload_gpu_inner()` calls `advise_dontneed()` on CPU shards — prefault system-prompt N-gram IDs during `--prewarm` (`Model::prefault_ngram_ids`) and keep any GPU upload chunked (`64 MiB` low-priority copy stream).
  - BPE attaches spaces to the *following* token (`"675."` + `" Extra"`), so never test `.ends_with(". ")` for sentence endings.
- **Canvas Overlay (`CanvasOverlay.swift`):**
  - Wrap `runJS` evaluations in a lexical block `{\n${code}\n}` so repeated `const`/`let` declarations never throw `SyntaxError`, and always set `card.id = id` on mounted cards.

---

## 5. RunPod Access, Sync & Cost Hygiene

### Do NOT Rely on `runpodctl` REST Calls
`runpodctl` hits `https://rest.runpod.io`, which frequently fails DNS resolution (`dial tcp: lookup rest.runpod.io: no such host`) in this environment. **Never conclude that RunPod is unreachable just because `runpodctl` fails.**

- **GraphQL API (verified working for balance, pods, volumes, lifecycle):** `https://api.runpod.io/graphql?api_key=<KEY>`
- **REST v2 Catalog API (verified working for live multi-DC GPU availability):** `https://v2-rest.runpod.io/v2/catalog/gpus?include=AVAILABILITY&product=POD` (`Authorization: Bearer <KEY>`)
- **API Key:** Read `apikey` from `~/.runpod/config.toml` (never hardcode or log the key).
- **Required Header:** Always send a non-empty `User-Agent` (e.g. `"User-Agent": "runpod-check/1.0"`) along with `"Content-Type": "application/json"` so Cloudflare does not block Python `urllib`.

#### Quick Read-Only Balance / Pod / Volume Check (`$0`)
```bash
python3 - <<'PY'
import json, tomllib, urllib.request
from pathlib import Path

key = tomllib.loads(Path("~/.runpod/config.toml").expanduser().read_text())["apikey"]
q = {"query": "{ myself { clientBalance pods { id name desiredStatus runtime { ports { ip isIpPublic privatePort publicPort type } } machine { gpuDisplayName } networkVolumeId } networkVolumes { id name size dataCenterId } } }"}
req = urllib.request.Request(
    f"https://api.runpod.io/graphql?api_key={key}",
    data=json.dumps(q).encode(),
    headers={"Content-Type": "application/json", "User-Agent": "runpod-check/1.0"},
)
print(json.dumps(json.loads(urllib.request.urlopen(req, timeout=15).read()), indent=2))
PY
```

### Pod Lifecycle Mutations (`api.runpod.io/graphql`)
- **Deploy H200 SXM on persistent volume:**
  - Mutation: `podFindAndDeployOnDemand(input: $input) { id name desiredStatus imageName }`
  - Persistent volume: `networkVolumeId: "qs2mtdp4bu"` (`qwen4-model`, `150 GB`, `dataCenterId: "US-NC-1"`), `volumeMountPath: "/workspace"`, `volumeInGb: 0`, `gpuTypeId: "NVIDIA H200"`, `gpuCount: 1`, `imageName: "runpod/pytorch:3.1.0-cu1281-torch280-ubuntu2404"`, `ports: "22/tcp"`, `startSsh: true`.
  - Contents on `qs2mtdp4bu`: `/workspace/qwen4`, `/workspace/e8-clean-sft/adapter-e8-clean.safetensors`, `/workspace/engine`, `/workspace/cargo`, `/workspace/rustup`.
- **Resume / Stop / Terminate:**
  - `mutation { podResume(input: { podId: "<ID>", gpuCount: 1 }) { id desiredStatus } }`
  - `mutation { podStop(input: { podId: "<ID>" }) { id desiredStatus } }`
  - `mutation { podTerminate(input: { podId: "<ID>" }) }`
- **Poll SSH readiness:** Query `pod(input: { podId: "<ID>" }) { runtime { ports { ip isIpPublic privatePort publicPort type } } }` until `privatePort == 22 && isIpPublic == true`.

### SSH, Sync & Cost Hygiene
- **SSH key:** `~/.runpod/ssh/runpodctl-ssh-key` (or pass `~/.ssh/id_ed25519.pub` via `env: [{ key: "PUBLIC_KEY", value: "..." }]`).
- **Syncing code to `/workspace` (MooseFS):** Always use `rsync -az --no-owner --no-group --exclude 'assets/' --exclude 'target/' --exclude 'results/'` (MooseFS rejects `chown`/`chgrp`, and syncing `engine/assets/` wastes ~5 min copying STT weights).
- **Binary precedence:** Prefer `/workspace/engine/target/release/engine` before `/usr/local/bin/engine` when running freshly built code on the volume.
- **Never write multi-pod traces to `/workspace`:** Concurrent MooseFS writes can corrupt files; always write runtime logs/traces to `/tmp/traces`.
- **Cost hygiene:** Always check `clientBalance` before deploying, attach a hard timeout/watchdog, and **always** `podStop` or `podTerminate` pods immediately after tests finish.
