//! v0.5.1 离线 Trace 多模块地址表、原始机器码、字符串自动扫描与函数识别全链路集成测试

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use runidbg_arm64_emu_tracer::good64::assemble;
use runidbg_arm64_emu_tracer::loader::trampoline::HleBuiltin;
use runidbg_arm64_emu_tracer::tracer::{
    decode_instruction_with_options, decode_modules_meta, encode_modules_meta,
    jni_method_name_by_offset, BinaryTracer, FuncIdentifyOptions, FuncSortBy, StringScanOptions,
    StringSortBy, TraceArchive, TraceArchivePackOptions, TraceLevel, TraceModuleInfo, TraceReader,
};
use runidbg_arm64_emu_tracer::{AndroidEmulator, CpuBackend};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

fn make_temp_dir(tag: &str) -> PathBuf {
    let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("runidbg_v051_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// 构造一段真实 ARM64 机器码并在 Unicorn 中完整录制（含双模块、BL/BLR、JNIEnv 样式调用、HLE memcpy、临时覆写字符串、UTF-16LE 与 SHA-1 常量）
fn record_rich_analysis_trace(tag: &str) -> (PathBuf, PathBuf, PathBuf, PathBuf) {
    let dir = make_temp_dir(tag);
    let idx_path = dir.join("rich.idx");
    let ext_path = dir.join("rich.ext");
    let rtrace_path = dir.join("rich.rtrace");

    let mut emu = AndroidEmulator::builder().build().unwrap();

    // 两个独立模拟模块区域：libalpha.so @ 0x4000_0000 (0x4000B) 与 libbeta.so @ 0x4100_0000 (0x4000B)
    let mod_alpha = 0x4000_0000u64;
    let mod_beta = 0x4100_0000u64;
    let data_buf = 0x4200_0000u64;
    let copy_buf = 0x4200_1000u64;
    let utf16_buf = 0x4200_2000u64;
    let jni_env_ptr = 0x4200_3000u64;
    let jni_vtable_ptr = 0x4200_3100u64;
    let jni_stub_pc = 0x4200_4000u64;

    emu.cpu_mut()
        .mem_map(mod_alpha, 0x4000, unicorn_engine::unicorn_const::Prot::ALL)
        .unwrap();
    emu.cpu_mut()
        .mem_map(mod_beta, 0x4000, unicorn_engine::unicorn_const::Prot::ALL)
        .unwrap();
    emu.cpu_mut()
        .mem_map(data_buf, 0x8000, unicorn_engine::unicorn_const::Prot::ALL)
        .unwrap();

    // 注册一个真实 HLE memcpy 跳板
    let memcpy_pc = emu
        .register_hle_builtin("memcpy", HleBuiltin::Memcpy)
        .unwrap();

    // 布置一个模拟 JNIEnv 虚表（slot 167 = 0x538 = NewStringUTF 指向未追踪区的简单 ret 桩）
    emu.cpu_mut()
        .mem_write(jni_env_ptr, &jni_vtable_ptr.to_le_bytes())
        .unwrap();
    emu.cpu_mut()
        .mem_write(jni_vtable_ptr + 0x538, &jni_stub_pc.to_le_bytes())
        .unwrap();
    let stub_code = assemble("mov x0, #0x1234; ret", jni_stub_pc).unwrap();
    emu.cpu_mut().mem_write(jni_stub_pc, &stub_code).unwrap();

    // libbeta.so+0x200: 带标准序言 + SHA-1 常量 0x67452301 / 0xEFCDAB89 的子函数（通过 BLR 调用）
    let beta_fn_pc = mod_beta + 0x200;
    let beta_asm = "\
        paciasp;\n\
        stp x29, x30, [sp, #-16]!;\n\
        mov x29, sp;\n\
        movz w9, #0x2301;\n\
        movk w9, #0x6745, lsl #16;\n\
        movz w10, #0xab89;\n\
        movk w10, #0xefcd, lsl #16;\n\
        eor w0, w0, w9;\n\
        add w0, w0, w10;\n\
        ldp x29, x30, [sp], #16;\n\
        autiasp;\n\
        ret;\n";
    let beta_bytes = assemble(beta_asm, beta_fn_pc).unwrap();
    emu.cpu_mut().mem_write(beta_fn_pc, &beta_bytes).unwrap();

    // libalpha.so+0x300: 被 BL 直接调用的辅助函数，往 data_buf 写入两个前后覆写的字符串与 UTF-16LE 字符串
    let helper_pc = mod_alpha + 0x300;
    let helper_asm = "\
        stp x29, x30, [sp, #-16]!;\n\
        mov x29, sp;\n\
        mov x1, x0;\n\
        // 先写入 'TEMP_KEY' (0x59454b5f504d4554) + NUL，稍后会被 'LIVE_URL' 覆写，验证抢救机制！\n\
        mov x2, #0x59454b5f504d4554;\n\
        str x2, [x1];\n\
        strb wzr, [x1, #8];\n\
        // 再覆盖为 'https://api.runidbg.dev\\0'\n\
        mov x2, #0x2f2f3a7370747468;\n\
        str x2, [x1];\n\
        mov x2, #0x696e75722e697061;\n\
        str x2, [x1, #8];\n\
        mov x2, #0x007665642e676264;\n\
        str x2, [x1, #16];\n\
        mov x0, #0x42;\n\
        ldp x29, x30, [sp], #16;\n\
        ret;\n";
    let helper_bytes = assemble(helper_asm, helper_pc).unwrap();
    emu.cpu_mut().mem_write(helper_pc, &helper_bytes).unwrap();

    // libalpha.so+0x100: 主入口函数
    let entry_pc = mod_alpha + 0x100;
    let main_asm = format!(
        "\
        stp x29, x30, [sp, #-16]!;\n\
        mov x29, sp;\n\
        // 1. BL helper(data_buf): stp(0) + mov(4) + movz(8) -> bl 在 +0xc, 目标 +0x200 => 偏移 0x1f4
        movz x0, #0x4200, lsl #16;\n\
        bl #0x1f4;\n\
        // 2. HLE memcpy(copy_buf, data_buf, 24)\n\
        mov x0, #0x{copy_buf:x};\n\
        mov x1, #0x{data_buf:x};\n\
        mov x2, #24;\n\
        mov x16, #0x{memcpy_pc:x};\n\
        blr x16;\n\
        // 3. 写入 UTF-16LE 'HELLO' 到 utf16_buf\n\
        mov x3, #0x{utf16_buf:x};\n\
        mov x4, #0x004c004c00450048;\n\
        str x4, [x3];\n\
        mov w5, #0x004f;\n\
        strh w5, [x3, #8];\n\
        // 4. BLR libbeta.so+0x200 (带 SHA-1 常量)\n\
        mov x0, #0x1122;\n\
        mov x16, #0x{beta_fn_pc:x};\n\
        blr x16;\n\
        // 5. JNIEnv->NewStringUTF (offset 0x538) 双次解引用调用\n\
        mov x0, #0x{jni_env_ptr:x};\n\
        mov x1, #0x{data_buf:x};\n\
        ldr x8, [x0];\n\
        ldr x8, [x8, #0x538];\n\
        blr x8;\n\
        ldp x29, x30, [sp], #16;\n\
        ret;\n"
    );
    let main_bytes = assemble(&main_asm, entry_pc).unwrap();
    emu.cpu_mut().mem_write(entry_pc, &main_bytes).unwrap();

    // 仅追踪 libalpha.so 与 libbeta.so 代码段（跳过 jni_stub_pc，使其模拟真实未追踪 ART 运行时）
    let mut tracer =
        BinaryTracer::new_dual_mmap(&idx_path, &ext_path, 4096, 8192, TraceLevel::Full).unwrap();
    tracer
        .filter_mut()
        .allow_range(mod_alpha, mod_alpha + 0x4000);
    tracer.filter_mut().allow_range(mod_beta, mod_beta + 0x4000);
    tracer.set_record_entry_regs(true);
    let modules = vec![
        TraceModuleInfo {
            name: "libalpha.so".to_string(),
            base: mod_alpha,
            size: 0x4000,
        },
        TraceModuleInfo {
            name: "libbeta.so".to_string(),
            base: mod_beta,
            size: 0x4000,
        },
    ];
    tracer.set_modules(modules.clone());
    emu.set_tracer(tracer).unwrap();
    // set_tracer 调用了 attach_tracer（linker 无 ELF 模块会覆盖为空），显式再注入测试双模块表
    emu.tracer_mut().set_modules(modules.clone());

    let ret = emu.call_address(entry_pc, &[0xAA, 0xBB]).unwrap();
    assert_eq!(ret, 0x1234);
    emu.tracer_mut().set_modules(modules.clone());
    emu.detach_tracer().unwrap();

    // 打包 .rtrace（自动吸收同级 .modules 伴生表）
    let info = TraceArchive::pack(
        &idx_path,
        Some(&ext_path),
        &rtrace_path,
        &TraceArchivePackOptions {
            base_addr: mod_alpha,
            note: Some("v051-rich-test".to_string()),
            compression_level: 6,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(info.modules.len(), 2);
    assert!(info.format_summary().contains("libalpha.so@0x40000000"));
    assert!(info.format_summary().contains("libbeta.so@0x41000000"));

    (dir, idx_path, ext_path, rtrace_path)
}

#[test]
fn test_module_map_opcode_strings_and_funcs_e2e() {
    // 1. 模块表编解码与 JNI 1.6 虚表名称校验
    let mods = vec![
        TraceModuleInfo {
            name: "/data/app/x/lib/arm64/libalpha.so".to_string(),
            base: 0x4000_0000,
            size: 0x4000,
        },
        TraceModuleInfo {
            name: "libbeta.so".to_string(),
            base: 0x4100_0000,
            size: 0x4000,
        },
    ];
    let encoded = encode_modules_meta(&mods);
    let decoded = decode_modules_meta(&encoded);
    assert_eq!(decoded.len(), 2);
    assert_eq!(decoded[0].name, "libalpha.so");
    assert_eq!(jni_method_name_by_offset(0x538), Some("NewStringUTF"));
    assert_eq!(jni_method_name_by_offset(215 * 8), Some("RegisterNatives"));
    assert_eq!(jni_method_name_by_offset(0x539), None);

    // 2. 指令原始机器码格式化校验
    let with_op = decode_instruction_with_options(0x4000_0100, 0xD65F_03C0, None, true);
    assert!(
        with_op.contains("0x0000000040000100 [d65f03c0]: ret"),
        "{with_op}"
    );
    let without_op = decode_instruction_with_options(0x4000_0100, 0xD65F_03C0, None, false);
    assert!(!without_op.contains("[d65f03c0]"), "{without_op}");

    // 3. 录制完整双模块 Trace 并验证 .idx + .modules 与 .rtrace 透明加载
    let (dir, idx_path, ext_path, rtrace_path) = record_rich_analysis_trace("core");
    let reader = TraceReader::open(&rtrace_path, None).unwrap();
    assert_eq!(reader.modules().len(), 2);
    assert_eq!(
        reader.format_addr_tag(0x4000_0300, 0).as_deref(),
        Some("libalpha.so+0x300")
    );
    assert_eq!(
        reader.format_addr_tag(0x4100_0200, 0).as_deref(),
        Some("libbeta.so+0x200")
    );

    // .idx 路径也能自动从同级 .modules 加载多模块表
    let idx_reader = TraceReader::open(&idx_path, Some(&ext_path)).unwrap();
    assert_eq!(idx_reader.modules().len(), 2);
    assert_eq!(
        idx_reader.format_addr_tag(0x4100_0204, 0).as_deref(),
        Some("libbeta.so+0x204")
    );

    // unpack 也能还原 .modules
    let unpack_dir = dir.join("unp");
    let unp = TraceArchive::unpack(&rtrace_path, &unpack_dir, Some("out"), false).unwrap();
    let unp_reader = TraceReader::open(&unp.idx_path, unp.ext_path.as_deref()).unwrap();
    assert_eq!(unp_reader.modules().len(), 2);

    // 4. 离线字符串扫描验证：必须同时捕获覆写前的瞬态串 TEMP_KEY、最终串 https://api.runidbg.dev、以及 UTF-16LE HELLO
    let strings = reader.scan_strings(&StringScanOptions {
        min_len: 4,
        include_utf16: true,
        sort_by: StringSortBy::FirstSeq,
        limit: 100,
        ..Default::default()
    });
    let values: Vec<&str> = strings.iter().map(|s| s.value.as_str()).collect();
    assert!(
        values.iter().any(|v| v.contains("TEMP_KEY")),
        "应抢救出被覆写前的瞬态字符串 TEMP_KEY，实际: {values:?}"
    );
    assert!(
        values.iter().any(|v| v.contains("https://api.runidbg.dev")),
        "应检出 https://api.runidbg.dev，实际: {values:?}"
    );
    assert!(
        !values.iter().any(|v| v.contains("hEMP_KEY")),
        "整条写指令前抢救不应产生半截拼缝噪声，实际: {values:?}"
    );
    assert!(
        strings
            .iter()
            .any(|s| s.encoding == "utf16le" && s.value == "HELLO"),
        "应检出 UTF-16LE 字符串 HELLO，实际: {strings:?}"
    );

    // filter 过滤验证
    let filtered = reader.scan_strings(&StringScanOptions {
        filter: Some("RUNIDBG".to_string()),
        ..Default::default()
    });
    assert!(!filtered.is_empty());
    assert!(filtered
        .iter()
        .all(|s| s.value.to_ascii_lowercase().contains("runidbg")));

    // 5. 离线函数识别验证：BL(0x4000_0300)、BLR(0x4100_0200 + prologue + SHA-1)、JNIEnv::NewStringUTF、HLE::memcpy
    let (report, resolver) = reader
        .identify_functions(&FuncIdentifyOptions {
            sort_by: FuncSortBy::FirstSeq,
            ..Default::default()
        })
        .unwrap();
    let summary = report.format_summary(&resolver);
    assert!(
        report
            .functions
            .iter()
            .any(|f| f.entry_pc == 0x4000_0300 && f.source == "bl" && f.has_prologue),
        "应识别 BL 函数 libalpha.so+0x300:\n{summary}"
    );
    let beta_fn = report
        .functions
        .iter()
        .find(|f| f.entry_pc == 0x4100_0200)
        .unwrap_or_else(|| panic!("应识别 BLR 函数 libbeta.so+0x200:\n{summary}"));
    assert_eq!(beta_fn.source, "blr");
    assert_eq!(beta_fn.module_name.as_deref(), Some("libbeta.so"));
    assert_eq!(beta_fn.module_offset, Some(0x200));
    assert!(beta_fn.has_prologue);
    assert!(
        beta_fn
            .crypto_tags
            .iter()
            .any(|t| t.contains("MD5") || t.contains("SHA-1")),
        "应自动联动 MD5/SHA-1 密码学标签:\n{summary}"
    );
    assert!(
        report
            .external_calls
            .iter()
            .any(|e| e.kind == "jni" && e.name == "JNIEnv::NewStringUTF"),
        "应自动识别 JNIEnv::NewStringUTF:\n{summary}"
    );
    assert!(
        report
            .external_calls
            .iter()
            .any(|e| e.kind == "hle" && e.name == "HLE::memcpy"),
        "应自动识别 HLE::memcpy:\n{summary}"
    );
    // SymbolResolver 能正确格式化跨模块位置
    assert_eq!(
        resolver.format_rel_bracket(0x4100_0200),
        " [libbeta.so+0x200]"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(feature = "js")]
#[test]
fn test_js_trace_modules_strings_and_funcs() {
    use runidbg_arm64_emu_tracer::script::JsSession;

    let (dir, _, _, rtrace_path) = record_rich_analysis_trace("js");
    let sess = JsSession::new(&[], &dir, true).unwrap();
    let escaped_path = rtrace_path
        .to_str()
        .unwrap()
        .replace('\\', "\\\\")
        .replace('"', "\\\"");
    let code = format!(
        r#"(() => {{
            const tr = Trace.open("{escaped_path}");
            const mods = tr.modules();
            const loc = tr.resolveAddr("0x41000200");
            const strs = tr.scanStrings({{ minLen: 4, utf16: true }});
            const fnRep = tr.identifyFunctions({{ sort: "seq" }});
            tr.close();
            if (mods.length !== 2) throw new Error("bad modCount=" + mods.length);
            if (!loc || loc.label !== "libbeta.so+0x200") throw new Error("bad label");
            if (!strs.some(s => s.value.includes("https://api.runidbg.dev"))) throw new Error("missing url");
            if (!strs.some(s => s.encoding === "utf16le" && s.value === "HELLO")) throw new Error("missing utf16");
            if (!fnRep.functions.some(f => f.module === "libbeta.so" && f.offsetHex === "0x200")) throw new Error("missing beta fn");
            if (!fnRep.externalCalls.some(e => e.name === "JNIEnv::NewStringUTF")) throw new Error("missing jni");
            return "OK";
        }})()"#
    );
    let out = sess.eval_json_string(&code).unwrap();
    assert_eq!(out, "\"OK\"");
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(feature = "mcp")]
#[test]
fn test_mcp_trace_strings_funcs_and_show_opcode() {
    use runidbg_arm64_emu_tracer::script::mcp::McpServer;
    use serde_json::json;

    let (dir, _, _, rtrace_path) = record_rich_analysis_trace("mcp");
    let mut mcp = McpServer::new(&dir, None).unwrap();
    let rtrace_lit = serde_json::to_string(rtrace_path.to_str().unwrap()).unwrap();

    // 1. Code Mode `execute`: tr.dump({ showOpcode: true, limit: 10 }) + 自动多模块偏移
    let req1 = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "execute",
            "arguments": {
                "code": format!(
                    "S.tr = Trace.open({rtrace_lit}); return S.tr.dump({{ showOpcode: true, limit: 10 }});"
                )
            }
        }
    });
    let r1: serde_json::Value =
        serde_json::from_str(&mcp.handle_message(&req1.to_string()).unwrap()).unwrap();
    assert_eq!(r1["result"]["isError"], false, "{r1}");
    let env1: serde_json::Value =
        serde_json::from_str(r1["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(env1["ok"], true);
    let lines1 = env1["result"]["lines"].as_array().unwrap();
    let first_line = lines1[0].as_str().unwrap();
    assert!(first_line.contains("[libalpha.so+0x100]"), "{first_line}");
    assert!(first_line.contains("[a9bf7bfd]"), "{first_line}");

    // 2. Code Mode `execute`: tr.scanStrings({ utf16: true })
    let req2 = json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "execute",
            "arguments": {
                "code": "S.tr.scanStrings({ utf16: true })"
            }
        }
    });
    let r2: serde_json::Value =
        serde_json::from_str(&mcp.handle_message(&req2.to_string()).unwrap()).unwrap();
    assert_eq!(r2["result"]["isError"], false, "{r2}");
    let env2: serde_json::Value =
        serde_json::from_str(r2["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(env2["ok"], true);
    let hits2 = env2["result"].as_array().unwrap();
    assert!(
        hits2.iter().any(|h| h["value"]
            .as_str()
            .unwrap_or("")
            .contains("https://api.runidbg.dev")),
        "missing https://api.runidbg.dev in {hits2:?}"
    );

    // 3. Code Mode `execute`: tr.identifyFunctions()
    let req3 = json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "execute",
            "arguments": {
                "code": "const rep = S.tr.identifyFunctions(); S.tr.close(); return rep;"
            }
        }
    });
    let r3: serde_json::Value =
        serde_json::from_str(&mcp.handle_message(&req3.to_string()).unwrap()).unwrap();
    assert_eq!(r3["result"]["isError"], false, "{r3}");
    let env3: serde_json::Value =
        serde_json::from_str(r3["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(env3["ok"], true);
    let sum3 = env3["result"]["summary"].as_str().unwrap();
    assert!(sum3.contains("libbeta.so+0x200"), "{sum3}");
    assert!(sum3.contains("JNIEnv::NewStringUTF"), "{sum3}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_hle_memcpy_memmove_memset_emits_mem_write_with_caller_pc() {
    use runidbg_arm64_emu_tracer::tracer::{ExtKind, EXT_MEM_FLAG_FROM_HLE};
    use unicorn_engine::unicorn_const::Prot;

    let mut emu = AndroidEmulator::builder().build().unwrap();

    let code_base = 0x4000_0000u64;
    let rodata_src = 0x4210_0000u64;
    let dst_buf = 0x4210_1000u64;
    let fill_buf = 0x4210_2000u64;
    emu.cpu_mut().mem_map(code_base, 0x4000, Prot::ALL).unwrap();
    emu.cpu_mut()
        .mem_map(rodata_src, 0x4000, Prot::ALL)
        .unwrap();

    // 源串直接写入 .rodata（在 Trace 启动前写入，模拟从未被 Guest 指令读过的常量表/宿主内存）
    let secret = b"RODATA_HLE_SECRET_TOKEN_2026\0";
    emu.cpu_mut().mem_write(rodata_src, secret).unwrap();

    let memcpy_va = emu
        .register_hle_builtin("memcpy", HleBuiltin::Memcpy)
        .unwrap();
    let memmove_va = emu
        .register_hle_builtin("memmove", HleBuiltin::Memmove)
        .unwrap();
    let memset_va = emu
        .register_hle_builtin("memset", HleBuiltin::Memset)
        .unwrap();

    let entry_pc = code_base + 0x100;
    let asm = format!(
        r#"
        stp x29, x30, [sp, #-16]!
        mov x29, sp

        // 1) memcpy(dst_buf, rodata_src, 29)
        mov x0, #0x{dst_buf:x}
        mov x1, #0x{rodata_src:x}
        mov x2, #29
        mov x9, #0x{memcpy_va:x}
        blr x9

        // 2) memmove(dst_buf + 4, dst_buf, 10)  (重叠移动)
        mov x0, #0x{mv_dst:x}
        mov x1, #0x{dst_buf:x}
        mov x2, #10
        mov x9, #0x{memmove_va:x}
        blr x9

        // 3) memset(fill_buf, 'Z', 13)
        mov x0, #0x{fill_buf:x}
        mov x1, #0x5A
        mov x2, #13
        mov x9, #0x{memset_va:x}
        blr x9

        ldp x29, x30, [sp], #16
        ret
        "#,
        mv_dst = dst_buf + 4,
    );
    let code = assemble(&asm, entry_pc).unwrap();
    emu.cpu_mut().mem_write(entry_pc, &code).unwrap();

    let dir = make_temp_dir("hle_memwrite");
    let idx_path = dir.join("hle.idx");
    let ext_path = dir.join("hle.ext");
    let mut tracer =
        BinaryTracer::new_dual_mmap(&idx_path, &ext_path, 4096, 8192, TraceLevel::Full).unwrap();
    let modules = vec![TraceModuleInfo {
        name: "libhle.so".to_string(),
        base: code_base,
        size: 0x4000,
    }];
    tracer
        .filter_mut()
        .allow_range(code_base, code_base + 0x4000);
    emu.set_tracer(tracer).unwrap();
    emu.tracer_mut().set_modules(modules.clone());
    emu.call_address(entry_pc, &[]).unwrap();
    emu.tracer_mut().set_modules(modules);
    emu.detach_tracer().unwrap();

    let reader = TraceReader::open(&idx_path, Some(&ext_path)).unwrap();

    // 1. 检查 .ext 中确有带 caller_pc（位于 code_base..code_base+0x4000）的合成 MemWrite 记录
    let hle_writes: Vec<_> = (0..reader.ext_len())
        .filter_map(|i| reader.get_ext(i))
        .filter(|e| e.kind == ExtKind::MemWrite as u8 && e._pad[0] == EXT_MEM_FLAG_FROM_HLE)
        .collect();
    assert!(
        !hle_writes.is_empty(),
        "HLE memcpy/memmove/memset 必须产出合成 MemWrite 记录"
    );
    for w in &hle_writes {
        let wpc = w.pc;
        assert!(
            wpc >= code_base && wpc < code_base + 0x4000,
            "合成 MemWrite 必须携带调用点 caller_pc，实际: 0x{wpc:x}"
        );
    }

    // 2. 离线字符串扫描无需读过 rodata_src 即可直接识别出 memcpy 拷入的串！
    let strs = reader.scan_strings(&StringScanOptions {
        min_len: 4,
        ..Default::default()
    });
    assert!(
        strs.iter()
            .any(|s| s.value.contains("RODATA_HLE_SECRET_TOKEN_2026")),
        "离线 strings 应直接检出 HLE memcpy 拷入的常量串，实际: {strs:?}"
    );

    // 3. 离线内存重建：dst_buf 应反映 memmove 重叠移动后的精确字节，fill_buf 应为 13 个 'Z'
    let mut expected_dst = secret.to_vec();
    expected_dst.copy_within(0..10, 4);
    let rec_dst: Vec<u8> = reader
        .reconstruct_mem_at(dst_buf, secret.len(), u32::MAX)
        .into_iter()
        .map(|b| b.expect("reconstructed byte should be known"))
        .collect();
    assert_eq!(rec_dst, expected_dst);

    let rec_fill: Vec<u8> = reader
        .reconstruct_mem_at(fill_buf, 13, u32::MAX)
        .into_iter()
        .map(|b| b.expect("reconstructed memset byte should be known"))
        .collect();
    assert_eq!(rec_fill, vec![b'Z'; 13]);

    // 4. --no-hle (include_hle = false) 应同时过滤 HLE 合成 MemWrite
    let no_hle_hits = reader.query_addr_history_filtered(
        fill_buf,
        13,
        None,
        Some(u32::MAX),
        false,
        true,
        false,
        100,
    );
    assert!(
        no_hle_hits.is_empty(),
        "include_hle=false 时不应返回 HLE 合成的 MemWrite: {no_hle_hits:?}"
    );
    let with_hle_hits = reader.query_addr_history_filtered(
        fill_buf,
        13,
        None,
        Some(u32::MAX),
        false,
        true,
        true,
        100,
    );
    assert!(!with_hle_hits.is_empty());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_desktop_trace_pause_resume_switch_resets_delta_baseline() {
    use unicorn_engine::unicorn_const::Prot;

    let dir = make_temp_dir("desktop_pause_resume");
    let idx_path = dir.join("switch.idx");
    let ext_path = dir.join("switch.ext");

    // main:
    //   +0x00: stp x29, x30, [sp, #-16]!  (paused)
    //   +0x04: mov x0, #1                 (paused)
    //   +0x08: mov x1, #2                 (paused)
    //   +0x0c: bl  target_fn              (+0x20, paused)
    //   +0x10: mov x2, #99                (paused again after return)
    //   +0x14: ldp x29, x30, [sp], #16    (paused)
    //   +0x18: ret                        (paused)
    //   +0x1c: nop
    // target_fn (+0x20):
    //   +0x20: add x0, x0, x1             (recorded!)
    //   +0x24: add x0, x0, #40            (recorded!)
    //   +0x28: ret                        (recorded!)
    let mut emu = AndroidEmulator::builder().build().unwrap();
    let code_base = 0x4100_0000u64;
    let code = assemble(
        r#"
        stp x29, x30, [sp, #-16]!
        mov x0, #1
        mov x1, #2
        bl target_fn
        mov x2, #99
        ldp x29, x30, [sp], #16
        ret
        nop
    target_fn:
        add x0, x0, x1
        add x0, x0, #40
        ret
        "#,
        code_base,
    )
    .unwrap();
    emu.cpu_mut().mem_map(code_base, 0x4000, Prot::ALL).unwrap();
    emu.cpu_mut().mem_write(code_base, &code).unwrap();

    let tracer =
        BinaryTracer::new_dual_mmap(&idx_path, &ext_path, 4096, 8192, TraceLevel::Full).unwrap();
    // 在挂载 Tracer 之前注册开关 Hook（Unicorn 按注册顺序 FIFO 执行同地址 Hook），
    // 确保 target_entry 首条指令即被录制且返回点立即停录！
    let sw = tracer.switch_handle();
    let target_entry = code_base + 0x20;
    let target_ret = code_base + 0x28;
    let sw_on = sw.clone();
    emu.try_uc_mut()
        .unwrap()
        .add_code_hook(target_entry, target_entry, move |_uc, _addr, _size| {
            sw_on.resume();
        })
        .unwrap();
    let sw_off = sw.clone();
    emu.try_uc_mut()
        .unwrap()
        .add_code_hook(
            code_base + 0x10,
            code_base + 0x10,
            move |_uc, _addr, _size| {
                sw_off.pause();
            },
        )
        .unwrap();

    // 以暂停态挂载 Tracer
    emu.set_tracer_with_active(tracer, false).unwrap();
    assert!(!emu.is_tracing_active());

    let ret = emu.call_address(code_base, &[]).unwrap();
    assert_eq!(ret, 43);
    assert!(!emu.is_tracing_active());
    emu.detach_tracer().unwrap();

    let reader = TraceReader::open(&idx_path, Some(&ext_path)).unwrap();
    let pcs: Vec<u64> = (0..reader.len())
        .map(|i| reader.get(i).unwrap().pc)
        .collect();
    assert!(
        pcs.contains(&target_entry) && pcs.contains(&target_ret),
        "target_fn 区间指令必须被录制，实际 pcs={pcs:#x?}"
    );
    assert!(
        !pcs.contains(&code_base) && !pcs.contains(&(code_base + 0x10)),
        "暂停区间指令不得被录制，实际 pcs={pcs:#x?}"
    );
    // 恢复后的第一条录制指令不应携带暂停期间对 X0/X1 的陈旧 delta
    let first_rec = reader.get(0).unwrap();
    let first_mask = first_rec.reg_diff_mask;
    assert_eq!(
        first_mask, 0,
        "恢复录制后的首条指令必须重置寄存器基线（diff_mask 应为 0），实际: 0x{first_mask:x}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(feature = "js")]
#[test]
fn test_js_trace_pause_resume_reentrant_inside_hook_attach() {
    use runidbg_arm64_emu_tracer::script::JsSession;

    let dir = make_temp_dir("js_trace_pause_resume");
    let idx_path = dir.join("js_switch.idx");
    let idx_str = idx_path.to_string_lossy().replace('\\', "/");

    let script = format!(
        r#"
        const emu = Emu.create();
        const mod = emu.load("samples/libcrypto_sign.so");
        const base = mod.symbol("JNI_OnLoad");
        if (!base) throw new Error("JNI_OnLoad not found");
        emu.mem.patchAsm(base, `
            stp x29, x30, [sp, #-16]!
            mov x0, #10
            mov x1, #20
            bl target_fn
            mov x2, #77
            ldp x29, x30, [sp], #16
            ret
            nop
        target_fn:
            add x0, x0, x1
            add x0, x0, #5
            ret
        `);

        let enterSeen = false;
        let leaveSeen = false;
        emu.hook.attach(base + 0x20, {{
            onEnter() {{
                enterSeen = true;
                emu.trace.resume();
                if (!emu.trace.isActive()) throw new Error("expected active after resume");
            }},
            onLeave() {{
                leaveSeen = true;
                emu.trace.pause();
                if (emu.trace.isActive()) throw new Error("expected paused after pause");
            }},
        }});

        emu.trace.start({{ output: "{idx_str}", level: "full", paused: true }});
        if (emu.trace.isActive() !== false) throw new Error("expected paused at start");

        const ret = emu.call(base);
        if (ret !== 35) throw new Error("unexpected ret: " + ret);
        if (!enterSeen || !leaveSeen) throw new Error("hooks did not fire");

        const stats = emu.trace.stop();
        if (stats.records < 3 || stats.records > 5) {{
            throw new Error("unexpected recorded insns: " + JSON.stringify(stats));
        }}
        if (emu.trace.isActive() !== false) throw new Error("expected inactive after stop");
        "#
    );

    let session = JsSession::new(&[], &dir, true).unwrap();
    session
        .eval_source(&script)
        .expect("JS trace pause/resume script should succeed");

    let reader = TraceReader::open(&idx_path, None).unwrap();
    let pcs: Vec<u64> = (0..reader.len())
        .map(|i| reader.get(i).unwrap().pc)
        .collect();
    assert!(pcs.len() >= 3 && pcs.len() <= 5, "pcs={pcs:#x?}");
    // 第一条录制指令必须是 target_fn (+0x20)，而非 main (+0x00)，且基线已重置
    let base = pcs[0] - 0x20;
    assert!(pcs.contains(&(base + 0x20)), "pcs={pcs:#x?}");
    assert!(pcs.contains(&(base + 0x28)), "pcs={pcs:#x?}");
    assert!(!pcs.contains(&base), "pcs={pcs:#x?}");
    assert!(!pcs.contains(&(base + 0x14)), "pcs={pcs:#x?}");
    let first_mask = reader.get(0).unwrap().reg_diff_mask;
    assert_eq!(first_mask, 0, "first_mask=0x{first_mask:x}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_crypto_scan_suppresses_jni_onload_8b_xor_false_positives() {
    let dir = make_temp_dir("crypto_scan_xor_fp");
    let idx_path = dir.join("xor.idx");
    let ext_path = dir.join("xor.ext");

    let mut emu = AndroidEmulator::builder()
        .package_name("com.test.cryptoscan")
        .build()
        .expect("build emu");

    let code_base = 0x5200_0000u64;
    let data_base = 0x5210_0000u64;
    emu.uc_mut()
        .mem_map(
            code_base,
            0x4000,
            unicorn_engine::unicorn_const::Prot::READ | unicorn_engine::unicorn_const::Prot::EXEC,
        )
        .unwrap();
    emu.uc_mut()
        .mem_map(
            data_base,
            0x4000,
            unicorn_engine::unicorn_const::Prot::READ | unicorn_engine::unicorn_const::Prot::WRITE,
        )
        .unwrap();

    // 构造模拟 JNI_OnLoad 的 8B-key 字符串原地 XOR 解密：
    // 故意让密文里包含 AES_SBOX_HEAD 的 7 个字节 (0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f) 并混入其它非 S-Box 字节，
    // 且原地写回解密后的 ASCII 串——旧逻辑会误报 AES (S-Box)（甚至长循环时误报 RC4），新逻辑必须 0 误报！
    let enc_buf = data_base;
    let key_buf = data_base + 0x200;
    let key: [u8; 8] = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
    let mut cipher = vec![0u8; 32];
    cipher[0..7].copy_from_slice(&[0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f]);
    for (i, slot) in cipher[7..].iter_mut().enumerate() {
        let plain = b'a' + ((i as u8) % 26);
        *slot = plain ^ key[(i + 7) % 8];
    }
    emu.uc_mut().mem_write(enc_buf, &cipher).unwrap();
    emu.uc_mut().mem_write(key_buf, &key).unwrap();

    let asm = r#"
        mov x3, #0
    loop:
        cmp x3, #32
        b.ge done
        ldrb w4, [x0, x3]
        and x5, x3, #7
        ldrb w6, [x1, x5]
        eor w4, w4, w6
        strb w4, [x0, x3]
        add x3, x3, #1
        b loop
    done:
        ret
    "#;
    let bytes = assemble(asm, code_base).expect("assemble xor loop");
    emu.uc_mut().mem_write(code_base, &bytes).unwrap();

    let tracer =
        BinaryTracer::new_dual_mmap(&idx_path, &ext_path, 4096, 8192, TraceLevel::Full).unwrap();
    emu.set_tracer(tracer).unwrap();
    let _ = emu.call_address(code_base, &[enc_buf, key_buf]).unwrap();
    emu.detach_tracer().unwrap();

    let reader = TraceReader::open(&idx_path, Some(&ext_path)).unwrap();
    let groups = reader.scan_crypto();
    assert!(
        !groups.iter().any(|g| g.algorithm.contains("AES")),
        "8B-key 字符串原地 XOR 解密不应误报 AES (S-Box): {groups:?}"
    );
    assert!(
        !groups.iter().any(|g| g.algorithm.contains("RC4")),
        "短字符串原地 XOR 解密不应误报 RC4: {groups:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_crypto_scan_detects_unaligned_rc4_and_high_offset_aes_sbox() {
    let dir = make_temp_dir("crypto_scan_unaligned_rc4_sbox");
    let idx_path = dir.join("crypto.idx");
    let ext_path = dir.join("crypto.ext");

    let mut emu = AndroidEmulator::builder()
        .package_name("com.test.cryptoscan2")
        .build()
        .expect("build emu");

    let code_base = 0x5300_0000u64;
    let data_base = 0x5310_0000u64;
    emu.uc_mut()
        .mem_map(
            code_base,
            0x4000,
            unicorn_engine::unicorn_const::Prot::READ | unicorn_engine::unicorn_const::Prot::EXEC,
        )
        .unwrap();
    emu.uc_mut()
        .mem_map(
            data_base,
            0x4000,
            unicorn_engine::unicorn_const::Prot::READ | unicorn_engine::unicorn_const::Prot::WRITE,
        )
        .unwrap();

    // 1) 在 data_base + 0x1000 放置完整 FIPS-197 AES S-Box，但仅访问偏移 20..40（覆盖旧版 16B HEAD 之外的高偏移）
    const FIPS_AES_SBOX: [u8; 256] = [
        0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab,
        0x76, 0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4,
        0x72, 0xc0, 0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71,
        0xd8, 0x31, 0x15, 0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2,
        0xeb, 0x27, 0xb2, 0x75, 0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6,
        0xb3, 0x29, 0xe3, 0x2f, 0x84, 0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb,
        0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf, 0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45,
        0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8, 0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5,
        0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2, 0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44,
        0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73, 0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a,
        0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb, 0xe0, 0x32, 0x3a, 0x0a, 0x49,
        0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79, 0xe7, 0xc8, 0x37, 0x6d,
        0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08, 0xba, 0x78, 0x25,
        0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a, 0x70, 0x3e,
        0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e, 0xe1,
        0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
        0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb,
        0x16,
    ];
    let sbox_addr = data_base + 0x1000;
    emu.uc_mut().mem_write(sbox_addr, &FIPS_AES_SBOX).unwrap();

    // 2) 在非 256B 对齐地址 data_base + 0x80 执行标准 RC4 KSA（256 次初始化写 + 256 次交换写 = 768 次写）
    let rc4_addr = data_base + 0x80;

    let asm = r#"
        // Part A: 读 AES S-Box[20..40]
        mov x2, #20
    sbox_loop:
        cmp x2, #40
        b.ge rc4_init
        ldrb w3, [x0, x2]
        add x2, x2, #1
        b sbox_loop

    rc4_init:
        mov x2, #0
    init_loop:
        cmp x2, #256
        b.ge rc4_ksa
        strb w2, [x1, x2]
        add x2, x2, #1
        b init_loop

    rc4_ksa:
        mov x2, #0
        mov x3, #0
    ksa_loop:
        cmp x2, #256
        b.ge done
        ldrb w4, [x1, x2]
        add w3, w3, w4
        add w3, w3, #37
        and w3, w3, #255
        mov x5, x3
        ldrb w6, [x1, x5]
        strb w6, [x1, x2]
        strb w4, [x1, x5]
        add x2, x2, #1
        b ksa_loop
    done:
        ret
    "#;
    let bytes = assemble(asm, code_base).expect("assemble sbox + unaligned rc4");
    emu.uc_mut().mem_write(code_base, &bytes).unwrap();

    let tracer =
        BinaryTracer::new_dual_mmap(&idx_path, &ext_path, 32768, 65536, TraceLevel::Full).unwrap();
    emu.set_tracer(tracer).unwrap();
    let _ = emu.call_address(code_base, &[sbox_addr, rc4_addr]).unwrap();
    emu.detach_tracer().unwrap();

    let reader = TraceReader::open(&idx_path, Some(&ext_path)).unwrap();
    let groups = reader.scan_crypto();
    assert!(
        groups.iter().any(|g| g.algorithm == "AES (S-Box)"),
        "仅查表偏移 20..40 的 AES S-Box 必须检出: {groups:?}"
    );
    assert!(
        groups.iter().any(|g| g.algorithm == "RC4 (256B-State)"),
        "跨 256B 页边界的非对齐 RC4 S[256] 必须检出: {groups:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_desktop_single_insn_jni_stub_funcs_detection() {
    use runidbg_arm64_emu_tracer::loader::trampoline::HleBuiltin;
    use runidbg_arm64_emu_tracer::tracer::TraceModuleInfo;

    let dir = make_temp_dir("desktop_jni_stub");
    let idx_path = dir.join("trace.idx");
    let ext_path = dir.join("trace.ext");

    let mut emu = AndroidEmulator::builder()
        .package_name("com.test.jni.stub")
        .build()
        .unwrap();

    let code_base = 0x4000_0000u64;
    let data_base = 0x4010_0000u64;
    let vm_ptr = emu.jni().java_vm_ptr();
    emu.uc_mut()
        .mem_map(
            code_base,
            0x4000,
            unicorn_engine::unicorn_const::Prot::READ | unicorn_engine::unicorn_const::Prot::EXEC,
        )
        .unwrap();
    emu.uc_mut()
        .mem_map(
            data_base,
            0x4000,
            unicorn_engine::unicorn_const::Prot::READ | unicorn_engine::unicorn_const::Prot::WRITE,
        )
        .unwrap();
    // data_base + 0x00: "java/lang/String\0"
    // data_base + 0x20: "foo\0"
    // data_base + 0x30: "()V\0"
    // data_base + 0x40: JNINativeMethod { name, sig, fnPtr }
    // data_base + 0x80: 2 级虚表（测试负例：指向用户 1-insn 虚函数与 HLE memset 跳板）
    emu.uc_mut()
        .mem_write(data_base, b"java/lang/String\0")
        .unwrap();
    emu.uc_mut().mem_write(data_base + 0x20, b"foo\0").unwrap();
    emu.uc_mut().mem_write(data_base + 0x30, b"()V\0").unwrap();
    let method_struct = data_base + 0x40;
    emu.uc_mut()
        .mem_write(method_struct, &(data_base + 0x20).to_le_bytes())
        .unwrap();
    emu.uc_mut()
        .mem_write(method_struct + 8, &(data_base + 0x30).to_le_bytes())
        .unwrap();
    emu.uc_mut()
        .mem_write(method_struct + 16, &(code_base + 0x1000).to_le_bytes())
        .unwrap();

    let memset_addr = emu
        .register_hle_builtin("memset", HleBuiltin::Memset)
        .expect("register memset");
    // 构造对象 obj @ data_base+0x80 -> vtable @ data_base+0x90:
    //   vtable[+0x30] = user_noop_virtual (1-insn ret 在 code_base+0x200)
    //   vtable[+0x38] = HLE memset 跳板 (TRAMPOLINE_BASE，且 +0x38 恰好对应 JNIEnv::DefineClass 槽位)
    let fake_obj = data_base + 0x80;
    let fake_vtable = data_base + 0x90;
    let user_noop_pc = code_base + 0x200;
    emu.uc_mut()
        .mem_write(fake_obj, &fake_vtable.to_le_bytes())
        .unwrap();
    emu.uc_mut()
        .mem_write(fake_vtable + 0x30, &user_noop_pc.to_le_bytes())
        .unwrap();
    emu.uc_mut()
        .mem_write(fake_vtable + 0x38, &memset_addr.to_le_bytes())
        .unwrap();
    // 在 code_base + 0x200 放置用户 1-insn 虚函数 `ret`
    emu.uc_mut()
        .mem_write(user_noop_pc, &0xD65F_03C0u32.to_le_bytes())
        .unwrap();

    // 覆盖 6 个场景：
    // 1. `BL get_env_helper` 透传 X2=0x10006 -> JavaVM::GetEnv (+0x30)
    // 2. 间隔 >32 条不写 X2 的指令后，保持 X2=0x10006 不变直接调用 JNIEnv::FindClass (+0x30, 栈槽重载 X0)，真正触发 x2_fresh==false
    // 3. 在 nested_jni 内部继续调用 JNIEnv::GetJavaVM (+0x6d8) 与 JNIEnv::RegisterNatives (+0x6b8) 并返回 jclass，验证 skip_stub_ret_idx 不误弹子函数栈帧
    // 4. 负例 A：通过 2 级虚表 +0x30 调用用户 1-insn 虚函数 `user_noop_pc`（不得误判为 JNIEnv::FindClass）
    // 5. 负例 B：通过 2 级虚表 +0x38 调用 HLE `memset` 跳板（不得误判为 JNIEnv::DefineClass 或丢弃 HLE::memset）
    let asm = r#"
        stp x29, x30, [sp, #-0x50]!
        mov x29, sp
        mov x19, x0
        mov x20, x1
        mov x21, x2
        mov x22, x3

        // 1. 经由 wrapper `BL get_env_helper` 透传 X2=0x10006 调用 JavaVM::GetEnv
        add x1, sp, #0x28
        mov w2, #6
        movk w2, #1, lsl #16
        bl get_env_helper

        // 2. 插入 45 条不写 X2 的算术指令后，在 X2 仍等于 0x10006 且无任何中间调用的情况下直接调用 JNIEnv::FindClass (+0x30)
        //    （验证 >32 条指令回溯跨越 pad_loop 命中 get_env_helper 的 RET -> x2_fresh = false -> 准确识别为 JNIEnv::FindClass！）
        mov w9, #0
    pad_loop:
        add w9, w9, #1
        cmp w9, #15
        b.lt pad_loop

        ldr x8, [sp, #0x28]
        ldr x8, [x8]
        ldr x8, [x8, #0x30]
        ldr x0, [sp, #0x28]
        mov x1, x20
        blr x8
        mov x23, x0

        // 3. 嵌套子函数调用 GetJavaVM / RegisterNatives，并返回 FindClass 得到的 jclass
        ldr x0, [sp, #0x28]
        mov x1, x23
        mov x2, x21
        bl nested_jni
        mov x23, x0

        // 4. 负例 A：2 级虚表 +0x30 调用用户 1-insn `ret` 虚函数（X0 == obj）
        mov x0, x22
        ldr x8, [x0]
        ldr x8, [x8, #0x30]
        blr x8

        // 5. 负例 B：2 级虚表 +0x38 调用 HLE memset(fake_obj, 0, 8) 跳板（X0 == fake_obj 满足 env==X0，验证不会被误判为 JNIEnv::DefineClass 且保留 HLE::memset）
        mov x0, x22
        mov x1, #0
        mov x2, #8
        ldr x8, [x0]
        ldr x8, [x8, #0x38]
        blr x8

        mov x0, x23
        ldp x29, x30, [sp], #0x50
        ret

    get_env_helper:
        stp x29, x30, [sp, #-0x20]!
        mov x29, sp
        // 不改写 X2，直接透传调用者设置的 version=0x10006
        ldr x8, [x0]
        ldr x8, [x8, #0x30]
        blr x8
        ldp x29, x30, [sp], #0x20
        ret

    nested_jni:
        stp x29, x30, [sp, #-0x40]!
        mov x29, sp
        str x0, [sp, #0x10]
        str x1, [sp, #0x18]
        str x2, [sp, #0x20]

        // 3a. JNIEnv::GetJavaVM(env, &vm_out)
        add x1, sp, #0x28
        ldr x8, [x0]
        ldr x8, [x8, #0x6d8]
        blr x8

        // 3b. JNIEnv::RegisterNatives(env, jclass, methods, 1)
        ldr x8, [sp, #0x10]
        ldr x8, [x8]
        ldr x8, [x8, #0x6b8]
        ldr x0, [sp, #0x10]
        ldr x1, [sp, #0x18]
        ldr x2, [sp, #0x20]
        mov w3, #1
        blr x8

        // 返回 FindClass 得到的 jclass（校验 skip_stub_ret_idx 完整保留帧与返回值）
        ldr x0, [sp, #0x18]
        ldp x29, x30, [sp], #0x40
        ret
    "#;
    let bytes = assemble(asm, code_base).expect("assemble desktop jni stub test");
    emu.uc_mut().mem_write(code_base, &bytes).unwrap();

    let mut tracer =
        BinaryTracer::new_dual_mmap(&idx_path, &ext_path, 4096, 8192, TraceLevel::Full).unwrap();
    tracer.set_modules(vec![TraceModuleInfo {
        name: "libdummy.so".to_string(),
        base: code_base,
        size: 0x4000,
    }]);
    emu.set_tracer(tracer).unwrap();
    let jclass_ret = emu
        .call_address(code_base, &[vm_ptr, data_base, method_struct, fake_obj])
        .expect("call desktop jni sequence");
    emu.detach_tracer().unwrap();
    assert_ne!(jclass_ret, 0, "FindClass 应返回非空 jclass");

    let reader = TraceReader::open(&idx_path, Some(&ext_path)).unwrap();
    let (report, resolver) = reader
        .identify_functions(&FuncIdentifyOptions {
            sort_by: FuncSortBy::FirstSeq,
            ..Default::default()
        })
        .unwrap();
    let summary = report.format_summary(&resolver);

    for expected_jni in [
        "JavaVM::GetEnv",
        "JNIEnv::GetJavaVM",
        "JNIEnv::FindClass",
        "JNIEnv::RegisterNatives",
    ] {
        let hit = report
            .external_calls
            .iter()
            .find(|e| e.kind == "jni" && e.name == expected_jni);
        assert!(
            hit.is_some_and(|e| e.call_count == 1),
            "桌面端 1-insn JNI 桩应精确检出 1 次 {expected_jni}:\n{summary}"
        );
    }
    assert!(
        report
            .external_calls
            .iter()
            .any(|e| e.kind == "hle" && e.name == "HLE::memset" && e.call_count == 1),
        "通过 2 级虚表调用的 HLE::memset 不得被吞掉或误判为 JNI:\n{summary}"
    );
    assert!(
        !report
            .external_calls
            .iter()
            .any(|e| e.kind == "jni" && e.name == "JNIEnv::DefineClass"),
        "HLE::memset (+0x38) 不得被误判为 JNIEnv::DefineClass:\n{summary}"
    );
    assert!(
        report
            .functions
            .iter()
            .any(|f| f.entry_pc == user_noop_pc && f.source == "blr" && f.total_insns == 1),
        "用户模块内 1-insn 虚函数 user_noop_pc 必须保留为内部函数:\n{summary}"
    );
    assert!(
        !report
            .functions
            .iter()
            .any(|f| (0x1801_0000..0x1802_0000).contains(&f.entry_pc)),
        "0x1801_xxxx 单指令 JNI 桩不应污染内部函数列表:\n{summary}"
    );
    // 验证 nested_jni 子函数未被 skip_stub_ret_idx 误弹，且其返回值与代码跨度未被 0x1801_xxxx 污染
    let nested_fn = report
        .functions
        .iter()
        .find(|f| f.source == "bl" && f.sample_ret == Some(jclass_ret))
        .unwrap_or_else(|| panic!("应保留 nested_jni 子函数及其 jclass 返回值:\n{summary}"));
    assert!(
        nested_fn.code_min_pc >= code_base && nested_fn.code_max_pc < code_base + 0x4000,
        "nested_jni 代码跨度不得被 0x1801_xxxx 污染: {nested_fn:?}"
    );

    // 回归测试：同时存在 `.modules` 且传入低于 0x1801_0000 的 `--base 0x1000_0000` 时，
    // 0x1801_xxxx JNI 桩不得被无上界的 fallback_base 误判为已知模块内地址
    let (report_low_base, resolver_low_base) = reader
        .identify_functions(&FuncIdentifyOptions {
            base_addr: 0x1000_0000,
            sort_by: FuncSortBy::FirstSeq,
            ..Default::default()
        })
        .unwrap();
    let summary_low_base = report_low_base.format_summary(&resolver_low_base);
    for expected_jni in [
        "JavaVM::GetEnv",
        "JNIEnv::GetJavaVM",
        "JNIEnv::FindClass",
        "JNIEnv::RegisterNatives",
    ] {
        assert!(
            report_low_base
                .external_calls
                .iter()
                .any(|e| e.kind == "jni" && e.name == expected_jni && e.call_count == 1),
            "含 .modules 且 --base 低于 0x1801_0000 时仍应识别 {expected_jni}:\n{summary_low_base}"
        );
    }

    // 负例校验：无 `.modules` 仅传 `--base` 时，用户 1-insn 虚函数依然不得被误判为 JNI，而 0x1801_xxxx JNI 桩仍可识别
    let mod_sidecar = dir.join("trace.modules");
    let _ = fs::remove_file(&mod_sidecar);
    let reader_no_mod = TraceReader::open(&idx_path, Some(&ext_path)).unwrap();
    let (report_no_mod, resolver_no_mod) = reader_no_mod
        .identify_functions(&FuncIdentifyOptions {
            base_addr: code_base,
            sort_by: FuncSortBy::FirstSeq,
            ..Default::default()
        })
        .unwrap();
    let summary_no_mod = report_no_mod.format_summary(&resolver_no_mod);
    assert!(
        report_no_mod
            .functions
            .iter()
            .any(|f| f.entry_pc == user_noop_pc && f.source == "blr"),
        "无 .modules 仅传 --base 时用户 1-insn 虚函数不得被误吞为 JNI:\n{summary_no_mod}"
    );
    for expected_jni in [
        "JavaVM::GetEnv",
        "JNIEnv::GetJavaVM",
        "JNIEnv::FindClass",
        "JNIEnv::RegisterNatives",
    ] {
        assert!(
            report_no_mod
                .external_calls
                .iter()
                .any(|e| e.kind == "jni" && e.name == expected_jni && e.call_count == 1),
            "无 .modules 时 0x1801_xxxx JNI 桩仍应识别 {expected_jni}:\n{summary_no_mod}"
        );
    }

    // 截断边界测试：--max-seq 恰好截断在首个 JNI 桩 RET（GetEnv）上，仍应归类为 JavaVM::GetEnv 而非泄漏内部函数
    let getenv_blr_seq = report
        .external_calls
        .iter()
        .find(|e| e.name == "JavaVM::GetEnv")
        .unwrap()
        .first_idx as u32;
    let (report_trunc, resolver_trunc) = reader
        .identify_functions(&FuncIdentifyOptions {
            max_seq: Some(getenv_blr_seq + 1),
            ..Default::default()
        })
        .unwrap();
    let summary_trunc = report_trunc.format_summary(&resolver_trunc);
    assert!(
        report_trunc
            .external_calls
            .iter()
            .any(|e| e.kind == "jni" && e.name == "JavaVM::GetEnv"),
        "截断在 JNI 桩 RET 上时仍应识别 JavaVM::GetEnv:\n{summary_trunc}"
    );
    assert!(
        !report_trunc
            .functions
            .iter()
            .any(|f| (0x1801_0000..0x1802_0000).contains(&f.entry_pc)),
        "截断在 JNI 桩 RET 上时不得泄漏 0x1801_xxxx 内部函数:\n{summary_trunc}"
    );

    let _ = fs::remove_dir_all(&dir);
}
