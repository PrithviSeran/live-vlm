//! The capture library looks for Apple's Swift libraries where full Xcode keeps them. With only the Command Line Tools
//! installed they are elsewhere, so that folder is added too. Also builds the native Swift `canvas-overlay` sidecar.

use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=canvas/CanvasOverlay.swift");
    let tools = Command::new("xcode-select").arg("-p").output().ok().and_then(|o| String::from_utf8(o.stdout).ok());
    if let Some(dir) = tools {
        println!("cargo:rustc-link-search=native={}/usr/lib/swift/macosx", dir.trim());
    }
    println!("cargo:rustc-link-arg=-Wl,-rpath,/usr/lib/swift");

    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR set"));
    let overlay_bin = out_dir.join("canvas-overlay");
    let status = Command::new("swiftc")
        .args([
            "-O",
            "-framework",
            "AppKit",
            "-framework",
            "WebKit",
            "canvas/CanvasOverlay.swift",
            "-o",
        ])
        .arg(&overlay_bin)
        .status()
        .expect("failed to invoke swiftc to compile canvas/CanvasOverlay.swift");
    assert!(status.success(), "swiftc failed compiling canvas/CanvasOverlay.swift");
    println!("cargo:rustc-env=CANVAS_OVERLAY_BIN={}", overlay_bin.display());
}
