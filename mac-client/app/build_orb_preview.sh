#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MAC_CLIENT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_BIN="${MAC_CLIENT_DIR}/target/orb-preview"

mkdir -p "${MAC_CLIENT_DIR}/target"
echo "Compiling 120 Hz Metal 3D Particle Orb preview..."
swiftc \
    -O \
    -parse-as-library \
    -target arm64-apple-macosx15.0 \
    -framework AppKit \
    -framework Metal \
    -framework MetalKit \
    -framework QuartzCore \
    "${SCRIPT_DIR}/Sources/OrbMetalView.swift" \
    "${SCRIPT_DIR}/Sources/OrbPreviewMain.swift" \
    -o "${OUT_BIN}"

echo "Built: ${OUT_BIN}"
echo "Run with: ${OUT_BIN}"
