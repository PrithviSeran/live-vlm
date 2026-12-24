# mac-client

Native macOS streaming client for [`live-vlm`](../README.md). Captures logical desktop pixels via **ScreenCaptureKit** and microphone audio in real time, compresses updates with lossless 2D motion + 32×32 square diffing (`engine::wire`), and streams them over TCP to the engine.

## Features

- **Lossless logical capture:** Captures crisp, unscaled display frames with zero pixel loss (`threshold = 0`) and 2D translation detection for smooth scrolling.
- **Live speech & text input:** Streams microphone audio (`--sound mic`) or WAV fixtures (`--sound FILE.wav`) alongside typed commands for testing voice barge-in and interruptions.
- **Dry-run safety:** Logs proposed actions without touching the mouse or keyboard unless explicitly wired to an executor.
- **Standalone diff profiler (`--measure`):** Benchmarks screen diff/motion token rates without running the engine.

## Usage

Requires macOS 15+ and **Screen Recording** permission when using `--source screen`.

```bash
# Build
cargo build --release

# Stream synthetic test frames to a local engine on port 7878
cargo run --release -- --source test --seconds 60 --say "Turn on Dark Mode."

# Stream live screen + microphone (e.g., to a remote GPU engine over SSH tunnel)
cargo run --release -- --source screen --sound mic --say "Turn on Dark Mode."

# Profile screen diffing standalone (no engine needed)
target/release/mac-client --measure counts.txt --source screen --seconds 120
```

See the module header in [`src/main.rs`](src/main.rs) for all CLI flags (`--source`, `--sound`, `--sound-at`, `--fps`, `--port`, `--display`, `--counts`, `--measure`).
