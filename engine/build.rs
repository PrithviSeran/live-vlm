//! Compiles custom CUDA kernels (`engine/cuda/*.cu`) into `libqwen4_cuda.a` when `--features cuda` is enabled.
//! Complete no-op on CPU / Metal / macOS builds.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if env::var_os("CARGO_FEATURE_MLX").is_some() {
        link_mlx();
    }
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }

    println!("cargo:rerun-if-changed=cuda");
    println!("cargo:rerun-if-env-changed=QWEN4_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let cuda_dir = manifest_dir.join("cuda");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));

    // Single pass: track every non-hidden file in cuda/ (including .cuh headers) and collect .cu sources.
    let mut cu_files: Vec<PathBuf> = Vec::new();
    for entry in std::fs::read_dir(&cuda_dir).unwrap_or_else(|e| panic!("failed to read {}: {e}", cuda_dir.display())) {
        let path = entry.expect("read_dir entry").path();
        if path.file_name().is_some_and(|n| !n.to_string_lossy().starts_with('.')) {
            println!("cargo:rerun-if-changed={}", path.display());
            if path.extension().is_some_and(|ext| ext == "cu") {
                cu_files.push(path);
            }
        }
    }
    cu_files.sort();
    assert!(!cu_files.is_empty(), "no .cu files found in {}", cuda_dir.display());

    let cuda_home = find_cuda_home();
    let nvcc = find_nvcc(&cuda_home);
    let arch = detect_cuda_arch();

    let mut objs = Vec::with_capacity(cu_files.len());
    for cu in &cu_files {
        let stem = cu.file_stem().expect("cu file stem").to_string_lossy();
        let obj = out_dir.join(format!("{stem}.o"));
        // Strict IEEE math (-O3, NO --use_fast_math): Qwen4 relies on accurate small-tail exp/sigmoid.
        let status = Command::new(&nvcc)
            .args([
                "-O3",
                "-std=c++17",
                "--compiler-options",
                "-fPIC",
                "-lineinfo",
                &format!("-arch=sm_{arch}"),
                "-I",
            ])
            .arg(&cuda_dir)
            .arg("-c")
            .arg(cu)
            .arg("-o")
            .arg(&obj)
            .status()
            .unwrap_or_else(|e| panic!("failed to invoke {} for {}: {e}", nvcc.display(), cu.display()));
        assert!(status.success(), "nvcc failed compiling {} (arch sm_{arch})", cu.display());
        objs.push(obj);
    }

    let archive = out_dir.join("libqwen4_cuda.a");
    let _ = std::fs::remove_file(&archive);
    let status = Command::new("ar")
        .arg("crs")
        .arg(&archive)
        .args(&objs)
        .status()
        .expect("failed to invoke ar");
    assert!(status.success(), "ar failed creating {}", archive.display());

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=qwen4_cuda");

    let lib64 = cuda_home.join("lib64");
    if lib64.exists() {
        println!("cargo:rustc-link-search=native={}", lib64.display());
    }
    let lib64_stubs = cuda_home.join("targets/x86_64-linux/lib");
    if lib64_stubs.exists() {
        println!("cargo:rustc-link-search=native={}", lib64_stubs.display());
    }

    // Link static CUDA runtime + cuBLAS so binaries work over SSH without LD_LIBRARY_PATH gymnastics.
    println!("cargo:rustc-link-lib=static=cudart_static");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rustc-link-lib=dylib=dl");
        println!("cargo:rustc-link-lib=dylib=pthread");
        println!("cargo:rustc-link-lib=dylib=rt");
    }
}

fn find_cuda_home() -> PathBuf {
    for var in ["CUDA_HOME", "CUDA_PATH"] {
        if let Ok(val) = env::var(var)
            && !val.is_empty()
        {
            return PathBuf::from(val);
        }
    }
    PathBuf::from("/usr/local/cuda")
}

fn find_nvcc(cuda_home: &Path) -> PathBuf {
    let candidate = cuda_home.join("bin/nvcc");
    if candidate.exists() {
        candidate
    } else {
        PathBuf::from("nvcc")
    }
}

fn detect_cuda_arch() -> String {
    if let Ok(val) = env::var("QWEN4_CUDA_ARCH") {
        let trimmed = val.trim().trim_start_matches("sm_").to_string();
        if !trimmed.is_empty() {
            return trimmed;
        }
    }
    if let Ok(out) = Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .output()
        && out.status.success()
        && let Ok(text) = String::from_utf8(out.stdout)
        && let Some(first) = text.lines().next()
    {
        let cap = first.trim();
        let digits: String = cap.chars().filter(|c| c.is_ascii_digit()).collect();
        if digits == "90" {
            return "90a".to_string();
        }
        if digits.len() >= 2 {
            return digits;
        }
    }
    // Default to Hopper H200 if nvidia-smi is unavailable at build time.
    "90a".to_string()
}

fn link_mlx() {
    println!("cargo:rerun-if-env-changed=MLX_C_DIR");
    let lib_dir = find_mlx_lib_dir().unwrap_or_else(|| {
        panic!(
            "libmlxc.dylib not found. Install via `brew install mlx mlx-c` or set MLX_C_DIR=/path/to/prefix"
        )
    });
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=mlxc");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path");
    println!("cargo:rustc-link-framework=Metal");
    println!("cargo:rustc-link-framework=Foundation");
    println!("cargo:rustc-link-framework=Accelerate");
}

fn find_mlx_lib_dir() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(dir) = env::var("MLX_C_DIR")
        && !dir.is_empty()
    {
        let p = PathBuf::from(dir);
        candidates.push(p.join("lib"));
        candidates.push(p);
    }
    candidates.push(PathBuf::from("/opt/homebrew/lib"));
    candidates.push(PathBuf::from("/usr/local/lib"));
    candidates.into_iter().find(|d| d.join("libmlxc.dylib").exists() || d.join("libmlxc.a").exists())
}
