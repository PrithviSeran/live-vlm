#!/usr/bin/env bash
set -euo pipefail

# Builds and bundles the standalone `LiveVLM.app` macOS application:
#   LiveVLM.app/Contents/
#     Info.plist
#     MacOS/LiveVLM                (SwiftUI + AppKit menu-bar & floating pill shell)
#     Helpers/mac-client           (Rust core: ScreenCaptureKit, CoreAudio VPIO, CGEvent, WSS/TCP)
#     Helpers/canvas-overlay       (Swift WKWebView transparent canvas sidecar)
#     Resources/pocket_mlx.py      (Local Kyutai Pocket TTS MLX worker script)
#
# Usage:
#   ./mac-client/app/build_app.sh [--sign "Developer ID Application: ..."]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MAC_CLIENT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_APP="${MAC_CLIENT_DIR}/target/LiveVLM.app"
SIGN_ID="${LIVEVLM_SIGN_IDENTITY:-}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --sign) SIGN_ID="$2"; shift 2 ;;
        *) echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done

# Auto-detect a persistent Developer ID / Apple Development signing identity so macOS TCC
# (Screen Recording + Accessibility) survives rebuilds instead of breaking on ad-hoc CDHash drift.
if [[ -z "${SIGN_ID}" ]]; then
    SIGN_ID="$(security find-identity -v -p codesigning 2>/dev/null \
        | sed -n 's/.*"Developer ID Application: \([^"]*\)".*/Developer ID Application: \1/p' \
        | head -n 1 || true)"
fi
if [[ -z "${SIGN_ID}" ]]; then
    SIGN_ID="$(security find-identity -v -p codesigning 2>/dev/null \
        | sed -n 's/.*"Apple Development: \([^"]*\)".*/Apple Development: \1/p' \
        | head -n 1 || true)"
fi
if [[ -z "${SIGN_ID}" ]]; then
    SIGN_ID="-"
fi

echo "[1/4] Building Rust mac-client (--release)..."
(cd "${MAC_CLIENT_DIR}" && cargo build --release)

echo "[2/4] Compiling SwiftUI LiveVLM host binary..."
LIVEVLM_BIN="${MAC_CLIENT_DIR}/target/LiveVLM"
swiftc \
    -O \
    -parse-as-library \
    -target arm64-apple-macosx15.0 \
    -framework AppKit \
    -framework ApplicationServices \
    -framework Security \
    -framework Carbon \
    -framework AVFoundation \
    -framework CoreGraphics \
    -framework Metal \
    -framework MetalKit \
    -framework QuartzCore \
    "${SCRIPT_DIR}/Sources/OrbMetalView.swift" \
    "${SCRIPT_DIR}/Sources/Keychain.swift" \
    "${SCRIPT_DIR}/Sources/HotKeyManager.swift" \
    "${SCRIPT_DIR}/Sources/CoreBridge.swift" \
    "${SCRIPT_DIR}/Sources/RunPodClient.swift" \
    "${SCRIPT_DIR}/Sources/AppState.swift" \
    "${SCRIPT_DIR}/Sources/LiveVLMApp.swift" \
    -o "${LIVEVLM_BIN}"

echo "[3/4] Assembling ${OUT_APP}..."
rm -rf "${OUT_APP}"
mkdir -p "${OUT_APP}/Contents/MacOS" "${OUT_APP}/Contents/Helpers" "${OUT_APP}/Contents/Resources"
cp "${SCRIPT_DIR}/Info.plist" "${OUT_APP}/Contents/Info.plist"
printf 'APPL????' > "${OUT_APP}/Contents/PkgInfo"
cp "${LIVEVLM_BIN}" "${OUT_APP}/Contents/MacOS/LiveVLM"
cp "${MAC_CLIENT_DIR}/target/release/mac-client" "${OUT_APP}/Contents/Helpers/mac-client"

# Locate freshly built canvas-overlay from cargo OUT_DIR or compile directly into Helpers/
swiftc \
    -O \
    -framework AppKit \
    -framework WebKit \
    "${MAC_CLIENT_DIR}/canvas/CanvasOverlay.swift" \
    -o "${OUT_APP}/Contents/Helpers/canvas-overlay"

cp "${MAC_CLIENT_DIR}/pocket_mlx.py" "${OUT_APP}/Contents/Resources/pocket_mlx.py"

echo "[4/4] Signing LiveVLM.app (identity: ${SIGN_ID})..."
SIGN_FLAGS=(--force --sign "${SIGN_ID}")
if [[ "${SIGN_ID}" != "-" ]]; then
    SIGN_FLAGS+=(--timestamp --options runtime --entitlements "${SCRIPT_DIR}/Entitlements.plist")
fi
codesign "${SIGN_FLAGS[@]}" "${OUT_APP}/Contents/Helpers/canvas-overlay"
codesign "${SIGN_FLAGS[@]}" "${OUT_APP}/Contents/Helpers/mac-client"
codesign "${SIGN_FLAGS[@]}" "${OUT_APP}"

echo "Built: ${OUT_APP}"
echo "Launch with: open \"${OUT_APP}\""
