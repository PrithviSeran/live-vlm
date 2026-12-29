# Repository Agent Guidelines (`local-streaming-computer-use`)

Always follow [`CONTRIBUTING.md`](CONTRIBUTING.md) (Group A vs. B rules, local-first verification ladder, fresh adversarial subagent review before spend/deploy, and zero-warning `cargo clippy --all-targets -- -D warnings && cargo test --release`).

---

## RunPod Access (IMPORTANT — Do NOT Rely on `runpodctl` REST Calls)

`runpodctl` hits `https://rest.runpod.io`, which frequently fails DNS resolution (`dial tcp: lookup rest.runpod.io: no such host`) in this environment. **Never conclude that RunPod is unreachable just because `runpodctl` fails.**

### Always Use the RunPod GraphQL Endpoint Directly

- **Endpoint:** `https://api.runpod.io/graphql?api_key=<KEY>`
- **API Key:** Read `apikey` from `~/.runpod/config.toml` (never hardcode or log the key).
- **Required Header:** Always send a non-empty `User-Agent` (e.g. `"User-Agent": "curl/8.0"` or `"runpod-check/1.0"`) along with `"Content-Type": "application/json"` so Cloudflare does not block Python `urllib`.

#### Quick Read-Only Balance / Pod / Volume Check ($0)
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

### SSH & Sync Rules
- **SSH key:** `~/.runpod/ssh/runpodctl-ssh-key` (or pass `~/.ssh/id_ed25519.pub` via `env: [{ key: "PUBLIC_KEY", value: "..." }]`).
- **Syncing code to `/workspace` (MooseFS):** Always use `rsync -az --no-owner --no-group` (MooseFS rejects `chown`/`chgrp`).
- **Never write multi-pod traces to `/workspace`:** Concurrent MooseFS writes can corrupt files; write runtime logs/traces to `/tmp/traces`.
- **Cost hygiene:** Always check `clientBalance` before deploying and ALWAYS `podStop` or `podTerminate` pods immediately after tests finish.
