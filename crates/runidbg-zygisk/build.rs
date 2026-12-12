//! Android NDK 兼容构建脚本 + 可选 QBDI 静态后端编译链接：
//! 1. 生成 8 字节空归档 `libpthread.a`（Android Bionic 已内置 pthread 于 `libc.so`，NDK r23+ 无 `libpthread.a`）；
//! 2. 为 `cdylib` 注入精确的链接器版本脚本（仅导出 `zygisk_module_entry` 与 `zygisk_companion_entry`，
//!    彻底隐藏 `__clear_cache`、`runidbg_hook_dispatch` 与可选 QBDI/LLVM/libc++ 内部符号）；
//! 3. 显式启用 `-Wl,-Bsymbolic` 与 `-Wl,-z,max-page-size=16384`（满足 Android 15 16KB 页对齐要求）；
//! 4. 开启 `qbdi` feature 时，编译 `csrc/qbdi_shim.cpp` 并静态隔离链接预编译 `libQBDI.a`（`static:-bundle`
//!    避免 `.rlib` 重复拷贝 390 MB 静态库，Android 端同步静态链接 `c++_static`/`c++abi` + `--wrap=mmap/munmap`）。

use std::path::Path;
#[cfg(feature = "qbdi")]
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=CARGO_CFG_TARGET_OS");
    println!("cargo:rerun-if-env-changed=QBDI_DIR");
    println!("cargo:rerun-if-changed=csrc/qbdi_shim.cpp");

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "android" {
        let out_dir = std::env::var("OUT_DIR").expect("OUT_DIR not set");
        let stub_dir = Path::new(&out_dir).join("android_stubs");
        std::fs::create_dir_all(&stub_dir).expect("create android_stubs dir");

        // 1. 空 libpthread.a 归档（8 字节标准 ar 魔数）
        std::fs::write(stub_dir.join("libpthread.a"), b"!<arch>\n")
            .expect("write stub libpthread.a");
        println!("cargo:rustc-link-search=native={}", stub_dir.display());

        // 2. 版本脚本：
        //    - 默认 Zygisk 构建：仅公开两个 Zygisk API v4 标准入口符号，隐藏其余内部符号；
        //    - `--features agent` 独立 Agent 构建：仅公开 7 个 `runidbg_agent_*` C ABI 符号，供 Frida Module.load() 调用。
        #[cfg(feature = "agent")]
        let version_script = {
            let path = stub_dir.join("agent.map");
            std::fs::write(
                &path,
                "{\n  global:\n    runidbg_agent_version;\n    runidbg_agent_init;\n    runidbg_agent_init_with_env;\n    runidbg_agent_control;\n    runidbg_agent_hook_addr;\n    runidbg_agent_scan_hooks;\n    runidbg_agent_status_json;\n  local:\n    *;\n};\n",
            )
            .expect("write agent.map");
            path
        };
        #[cfg(not(feature = "agent"))]
        let version_script = {
            let path = stub_dir.join("zygisk.map");
            std::fs::write(
                &path,
                "{\n  global:\n    zygisk_module_entry;\n    zygisk_companion_entry;\n  local:\n    *;\n};\n",
            )
            .expect("write zygisk.map");
            path
        };
        println!(
            "cargo:rustc-cdylib-link-arg=-Wl,--version-script={}",
            version_script.display()
        );
        println!("cargo:rustc-cdylib-link-arg=-Wl,-Bsymbolic");

        // 3. 显式 16KB PT_LOAD 对齐（兼容 Android 15 16KB 页设备，不依赖 NDK r28+ 默认行为）
        println!("cargo:rustc-cdylib-link-arg=-Wl,-z,max-page-size=16384");
    }

    #[cfg(feature = "qbdi")]
    build_qbdi_shim(&target_os);
}

#[cfg(feature = "qbdi")]
fn build_qbdi_shim(target_os: &str) {
    let target = std::env::var("TARGET").unwrap_or_default();
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let workspace_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .unwrap_or(&manifest_dir)
        .to_path_buf();

    let qbdi_dir = std::env::var("QBDI_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| workspace_root.join("target").join("qbdi").join(&target));

    let inc_dir = qbdi_dir.join("include");
    let lib_dir = qbdi_dir.join("lib");
    let header_path = inc_dir.join("QBDI.h");
    let static_lib = lib_dir.join("libQBDI.a");

    if !header_path.is_file() || !static_lib.is_file() {
        panic!(
            "启用了 `qbdi` feature，但未找到预编译 QBDI 头文件或静态库！\n\
             期望路径:\n  {}\n  {}\n\
             请设置环境变量 QBDI_DIR 指向解压后的 QBDI v0.12.x 预编译目录（或运行 ./scripts/build-zygisk.sh --with-qbdi）。",
            header_path.display(),
            static_lib.display()
        );
    }

    // 规范化为绝对路径，避免用户传入相对 QBDI_DIR 时在 OUT_DIR 中生成悬空符号链接
    let canonical_static_lib = std::fs::canonicalize(&static_lib).expect("canonicalize libQBDI.a");
    println!("cargo:rerun-if-changed={}", header_path.display());
    println!("cargo:rerun-if-changed={}", canonical_static_lib.display());

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++17")
        .include(&inc_dir)
        .file("csrc/qbdi_shim.cpp")
        .flag_if_supported("-fvisibility=hidden")
        .flag_if_supported("-fvisibility-inlines-hidden")
        // 统一禁用 cc 自动追加的 C++ 标准库（会在 libQBDI.a 之前发射导致顺序/重复问题），
        // 下方在 libQBDI.a 之后按平台精确链接一次
        .cpp_link_stdlib(None);

    build.compile("runidbg_qbdi_shim");

    // 隔离 libQBDI.a 到独立目录，避免 QBDI_DIR/lib 中并存的 libQBDI.so / libQBDI.dylib
    // 在 macOS ld64 或 Android lld 下被优先选中导致产生外部动态库依赖。
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR not set"));
    let isolated_lib_dir = out_dir.join("qbdi_static_lib");
    std::fs::create_dir_all(&isolated_lib_dir).expect("create qbdi_static_lib dir");
    let isolated_a = isolated_lib_dir.join("libQBDI.a");
    let _ = std::fs::remove_file(&isolated_a);
    #[cfg(unix)]
    std::os::unix::fs::symlink(&canonical_static_lib, &isolated_a).expect("symlink libQBDI.a");
    #[cfg(not(unix))]
    std::fs::copy(&canonical_static_lib, &isolated_a).expect("copy libQBDI.a");

    println!(
        "cargo:rustc-link-search=native={}",
        isolated_lib_dir.display()
    );
    // 使用 `static:-bundle`：交由最终链接器静态链接，避免把 390 MB `libQBDI.a` 重复打包进 `.rlib`
    println!("cargo:rustc-link-lib=static:-bundle=QBDI");

    if target_os == "android" {
        // 静态链接 NDK sysroot 内 libc++_static 与 libc++abi（`static:-bundle` 让 clang 直接解析 sysroot），
        // 配合 --exclude-libs,ALL 严守 DT_NEEDED 仅 {libc.so, libdl.so, liblog.so, libm.so}！
        // 同时用 --wrap=mmap/munmap 自动追踪本 cdylib 内 libQBDI.a 分配的匿名 ExecBlock JIT 页以供 Stealth 隐藏。
        println!("cargo:rustc-link-lib=static:-bundle=c++_static");
        println!("cargo:rustc-link-lib=static:-bundle=c++abi");
        println!("cargo:rustc-cdylib-link-arg=-Wl,--exclude-libs,ALL");
        println!("cargo:rustc-cdylib-link-arg=-Wl,--wrap=mmap");
        println!("cargo:rustc-cdylib-link-arg=-Wl,--wrap=munmap");
    } else if target_os == "macos" {
        println!("cargo:rustc-link-lib=c++");
    } else {
        println!("cargo:rustc-link-lib=stdc++");
    }
}
