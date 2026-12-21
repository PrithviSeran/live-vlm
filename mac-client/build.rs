//! The capture library looks for Apple's Swift libraries where full Xcode keeps them. With only the Command Line Tools
//! installed they are elsewhere, so that folder is added too.

use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let tools = Command::new("xcode-select").arg("-p").output().ok().and_then(|o| String::from_utf8(o.stdout).ok());
    if let Some(dir) = tools {
        println!("cargo:rustc-link-search=native={}/usr/lib/swift/macosx", dir.trim());
    }
    println!("cargo:rustc-link-arg=-Wl,-rpath,/usr/lib/swift");
}
