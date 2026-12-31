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
#   ./mac-client/app/build_app.sh [--sign "Developer ID Application: ..."] [--dmg]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MAC_CLIENT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_APP="${MAC_CLIENT_DIR}/target/LiveVLM.app"
SIGN_ID="${LIVEVLM_SIGN_IDENTITY:-}"
BUILD_DMG=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --sign) SIGN_ID="$2"; shift 2 ;;
        --dmg) BUILD_DMG=1; shift ;;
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
    -framework AuthenticationServices \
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
    "${SCRIPT_DIR}/Sources/CloudClient.swift" \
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

ICON_ICNS="${SCRIPT_DIR}/Resources/AppIcon.icns"
if [[ ! -f "${ICON_ICNS}" && -f "${SCRIPT_DIR}/generate_icon.swift" ]]; then
    mkdir -p "${SCRIPT_DIR}/Resources"
    TMP_ICONSET="${MAC_CLIENT_DIR}/target/AppIcon.iconset"
    TMP_PNG="${MAC_CLIENT_DIR}/target/AppIcon-1024.png"
    rm -rf "${TMP_ICONSET}" && mkdir -p "${TMP_ICONSET}"
    swift "${SCRIPT_DIR}/generate_icon.swift" "${TMP_PNG}"
    for sz in 16 32 128 256 512; do
        sips -z "${sz}" "${sz}" "${TMP_PNG}" --out "${TMP_ICONSET}/icon_${sz}x${sz}.png" >/dev/null
        sips -z "$((sz * 2))" "$((sz * 2))" "${TMP_PNG}" --out "${TMP_ICONSET}/icon_${sz}x${sz}@2x.png" >/dev/null
    done
    iconutil -c icns "${TMP_ICONSET}" -o "${ICON_ICNS}"
    rm -rf "${TMP_ICONSET}"
fi
if [[ -f "${ICON_ICNS}" ]]; then
    cp "${ICON_ICNS}" "${OUT_APP}/Contents/Resources/AppIcon.icns"
fi

echo "[4/4] Signing LiveVLM.app (identity: ${SIGN_ID})..."
SIGN_FLAGS=(--force --sign "${SIGN_ID}")
if [[ "${SIGN_ID}" != "-" ]]; then
    SIGN_FLAGS+=(--timestamp --options runtime --entitlements "${SCRIPT_DIR}/Entitlements.plist")
fi
codesign "${SIGN_FLAGS[@]}" "${OUT_APP}/Contents/Helpers/canvas-overlay"
codesign "${SIGN_FLAGS[@]}" "${OUT_APP}/Contents/Helpers/mac-client"
codesign "${SIGN_FLAGS[@]}" "${OUT_APP}"
touch "${OUT_APP}"

echo "Built: ${OUT_APP}"
if [[ "${BUILD_DMG}" -eq 1 ]]; then
    VERSION="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "${SCRIPT_DIR}/Info.plist" 2>/dev/null || echo '0.1.0')"
    OUT_DMG="${MAC_CLIENT_DIR}/target/LiveVLM-${VERSION}-arm64.dmg"
    DMG_STAGE="${MAC_CLIENT_DIR}/target/dmg-stage"
    rm -rf "${DMG_STAGE}" "${OUT_DMG}"
    mkdir -p "${DMG_STAGE}"
    cp -R "${OUT_APP}" "${DMG_STAGE}/LiveVLM.app"
    ln -s /Applications "${DMG_STAGE}/Applications"
    hdiutil create -volname "LiveVLM" -srcfolder "${DMG_STAGE}" -ov -format UDZO "${OUT_DMG}" >/dev/null
    rm -rf "${DMG_STAGE}"
    if [[ "${SIGN_ID}" != "-" ]]; then
        codesign --force --sign "${SIGN_ID}" --timestamp "${OUT_DMG}"
    fi
    echo "Packaged DMG: ${OUT_DMG}"
fi
echo "Launch with: open \"${OUT_APP}\""
