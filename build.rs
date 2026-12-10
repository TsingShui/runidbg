fn main() {
    println!("cargo:rerun-if-changed=third_party/zlib");
    println!("cargo:rerun-if-env-changed=MACOSX_DEPLOYMENT_TARGET");

    let target = std::env::var("TARGET").unwrap_or_default();
    let mut cfg = cc::Build::new();
    cfg.warnings(false)
        .include("third_party/zlib")
        .define("Z_PREFIX", None)
        .define("STDC", None)
        .file("third_party/zlib/adler32.c")
        .file("third_party/zlib/compress.c")
        .file("third_party/zlib/crc32.c")
        .file("third_party/zlib/deflate.c")
        .file("third_party/zlib/inffast.c")
        .file("third_party/zlib/inflate.c")
        .file("third_party/zlib/inftrees.c")
        .file("third_party/zlib/trees.c")
        .file("third_party/zlib/uncompr.c")
        .file("third_party/zlib/zutil.c");

    if !target.contains("windows") {
        cfg.define("_LARGEFILE64_SOURCE", None);
        cfg.flag_if_supported("-fvisibility=hidden");
    }

    cfg.compile("runidbg_stock_zlib");

    // On newer GCC (15+/16+ on openSUSE/Fedora/Arch), Unicorn's 128-bit atomic helpers in
    // cputlb.c reference `__atomic_compare_exchange_16` from libatomic when built without -mcx16.
    if target.contains("linux") && !target.contains("android") {
        let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
        if let Ok(out) = std::process::Command::new(&cc)
            .arg("-print-file-name=libatomic.so")
            .output()
        {
            let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !p.is_empty() && p != "libatomic.so" && std::path::Path::new(&p).exists() {
                if let Some(dir) = std::path::Path::new(&p).parent() {
                    println!("cargo:rustc-link-search=native={}", dir.display());
                }
                println!("cargo:rustc-link-lib=atomic");
            }
        }
    }

    // Work around upstream dynarmic-rs only emitting `out/lib` while CMake GNUInstallDirs
    // installs static archives into `out/lib64` on openSUSE/Fedora/RHEL Linux hosts.
    if std::env::var_os("CARGO_FEATURE_DYNARMIC").is_some() && target.contains("linux") {
        if let Ok(out_dir) = std::env::var("OUT_DIR") {
            let mut cur = std::path::Path::new(&out_dir);
            while let Some(parent) = cur.parent() {
                if parent.file_name().is_some_and(|n| n == "build") {
                    let dyn_dir = parent.join("dynarmic");
                    if let Ok(entries) = std::fs::read_dir(&dyn_dir) {
                        for entry in entries.flatten() {
                            let lib64 = entry.path().join("out").join("lib64");
                            if lib64.join("libdynarmic.a").is_file() {
                                println!("cargo:rustc-link-search=native={}", lib64.display());
                            }
                        }
                    }
                    // Also handle classic Cargo flat build/<pkg>-<hash>/out/lib64 layout
                    if let Ok(entries) = std::fs::read_dir(parent) {
                        for entry in entries.flatten() {
                            let name = entry.file_name();
                            if name.to_string_lossy().starts_with("dynarmic-") {
                                let lib64 = entry.path().join("out").join("lib64");
                                if lib64.join("libdynarmic.a").is_file() {
                                    println!("cargo:rustc-link-search=native={}", lib64.display());
                                }
                            }
                        }
                    }
                    break;
                }
                cur = parent;
            }
        }
    }
}
