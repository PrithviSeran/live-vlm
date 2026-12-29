# mac-client

Native macOS full-duplex streaming client for [`live-vlm`](../README.md). Captures the desktop via **ScreenCaptureKit**, runs hardware-AEC microphone capture and speaker playback via **CoreAudio `VoiceProcessingIO`**, synthesizes speech locally via **Kyutai Pocket TTS MLX**, renders a transparent interactive **on-screen Canvas overlay**, and optionally executes mouse/keyboard actions via **CGEvent**.

## Features

- **Lossless diff capture & Native Retina `2×` Zoom:** Captures logical display frames (`--max-width 1280` recommended for live sessions), streams only changed 32×32 squares + 2D scroll moves (`engine::wire`), and answers `Out::Zoom` requests with true `2×` Retina crops via `SCScreenshotManager` off the TCP reader thread.
- **Local Apple Silicon Kyutai Pocket TTS MLX (`--voice pocket`):** Runs `mlx-community/pocket-tts` locally via `pocket_mlx.py` (default speaker `fantine`), keeping the remote GPU 100% dedicated to Qwen4 + Kyutai STT with instant 5 ms fade-out barge-in.
- **Hardware AEC Microphone (`--sound mic`):** When combined with `--voice` / `--speak` (unless `--no-aec` is set), CoreAudio `VoiceProcessingIO` provides hardware acoustic echo cancellation so you can interrupt the assistant mid-sentence cleanly. Also supports WAV replay (`--sound FILE.wav --sound-at 2`) for repeatable testing.
- **See-Through Interactive Canvas (`--canvas`):** Transparent full-screen floating overlay supporting click-through shapes/annotations (`canvas_draw`) and interactive HTML/CSS/SVG/Canvas2D/JS widgets (`canvas`) with bidirectional `emit` events back to the engine.
- **Opt-in OS Control (`--act`):** Dry-run by default (logs proposed actions); pass `--act` (requires macOS Accessibility permission) to execute real clicks, drags, scrolls, typing, shortcuts, and non-blocking `set_keys` holds (with automatic 4 s stale-key watchdog and exit release).
- **Standalone diff profiler (`--measure`):** Benchmarks screen diff/motion token rates without running the engine.

## Usage

Requires macOS 15+, **Screen Recording** permission (`--source screen`), **Microphone** permission (`--sound mic`), and **Accessibility** permission (`--act`). For `--voice pocket`, install `mlx-audio` in `mac-client/.venv`.

```bash
# Build
cargo build --release

# Full live session against a local or SSH-tunneled engine on port 7878
target/release/mac-client \
  --source screen --sound mic --act --canvas \
  --voice pocket --speaker fantine --max-width 1280

# Dry-run test stream against a stand-in engine (no OS control, no mic)
cargo run --release -- --source test --seconds 60 --say "Turn on Dark Mode."

# Profile screen diffing standalone (no engine needed)
target/release/mac-client --measure counts.txt --source screen --seconds 120
```

See the module header in [`src/main.rs`](src/main.rs) for all CLI flags (`--source`, `--sound`, `--sound-at`, `--act`, `--canvas`, `--voice`, `--speaker`, `--speak`, `--no-aec`, `--record-audio`, `--max-width`, `--fps`, `--port`, `--display`, `--stdin`, `--counts`, `--measure`).
