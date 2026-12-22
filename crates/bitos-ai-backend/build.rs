use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=src/metal_bridge.m");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let has_metal = env::var("CARGO_FEATURE_METAL").is_ok();
    if target_os != "macos" || !has_metal {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let obj_path = out_dir.join("metal_bridge.o");
    let lib_path = out_dir.join("libbitos_metal_bridge.a");

    let status = Command::new("xcrun")
        .args([
            "clang",
            "-c",
            "-O2",
            "-fobjc-arc",
            "-Wall",
            "-Wextra",
            "src/metal_bridge.m",
            "-o",
        ])
        .arg(&obj_path)
        .status()
        .expect("failed to invoke xcrun clang for Metal bridge");
    assert!(
        status.success(),
        "xcrun clang failed compiling metal_bridge.m"
    );

    let ar_status = Command::new("ar")
        .args(["rcs"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("failed to invoke ar for Metal bridge");
    assert!(
        ar_status.success(),
        "ar failed archiving libbitos_metal_bridge.a"
    );

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=bitos_metal_bridge");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
}
