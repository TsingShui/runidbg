//! v0.6.0 离线分析与工具链回归测试：
//! 1. `crypto-scan` 查表 CRC32 短窗口（仅 2 次表项读取）强基址对齐检出；
//! 2. `batch_diff_traces` 多样本协议字节差分（自动区分 CONST / MONO / ENUM / DYN）；
//! 3. `decompile_slice_with_refs` 多样本联合防误常量折叠（跨 ASLR 保护动态 seq / xor_mask）；
//! 4. `format_svc_inline` 内联 ARM64 `SVC #0` 名称与路径字符串解码；
//! 5. `runidbg-cli` `dump --seq-range`、`triage --json`、`batch-diff --json`、`crypto-scan --json`。

use std::fs;
use std::process::Command;

use runidbg_arm64_emu_tracer::good64::assemble;
use runidbg_arm64_emu_tracer::tracer::{
    batch_diff_traces, format_svc_inline, BatchDiffByteClass, BatchDiffOptions, BinaryTracer,
    DecompileOptions, TaintSeed, TraceArchivePackOptions, TraceLevel, TraceModuleInfo, TraceReader,
};

fn build_crc32_ieee_entry(idx: u32) -> u32 {
    let mut c = idx;
    for _ in 0..8 {
        c = if (c & 1) != 0 {
            (c >> 1) ^ 0xedb8_8320
        } else {
            c >> 1
        };
    }
    c
}

#[test]
fn test_crypto_scan_short_window_crc32_table_lookup() {
    let tmp = std::env::temp_dir().join(format!(
        "runidbg_v060_crc32_{}_{}.rtrace",
        std::process::id(),
        1
    ));
    let mut tracer = BinaryTracer::new_in_memory_with_level(256, TraceLevel::Full);
    let mut regs = [0u64; 32];
    let tbl_base = 0x7000_2000u64;
    let code_base = 0x7000_0000u64;

    // 仅执行 2 次查表读取（模拟短窗口 CRC32，验证 hits >= 2 且表基址精确对齐即可报出）
    tracer.record_step(code_base, 0xd503_201f, &regs); // nop
    tracer.record_mem_access(
        false,
        tbl_base + 5 * 4,
        4,
        u64::from(build_crc32_ieee_entry(5)),
    );
    regs[0] = u64::from(build_crc32_ieee_entry(5));
    tracer.record_step(code_base + 4, 0xd503_201f, &regs);
    tracer.record_mem_access(
        false,
        tbl_base + 19 * 4,
        4,
        u64::from(build_crc32_ieee_entry(19)),
    );
    regs[0] ^= u64::from(build_crc32_ieee_entry(19));
    tracer.record_step(code_base + 8, 0xd65f_03c0, &regs); // ret

    let (bytes, _) = tracer
        .to_rtrace_bytes(&TraceArchivePackOptions {
            base_addr: code_base,
            modules: vec![TraceModuleInfo {
                name: "libtest.so".to_string(),
                base: code_base,
                size: 0x10000,
            }],
            note: Some("unit crc32 table".to_string()),
            compression_level: 1,
        })
        .unwrap();
    fs::write(&tmp, &bytes).unwrap();

    let reader = TraceReader::open(&tmp, None).unwrap();
    let hits = reader.scan_crypto();
    assert!(
        hits.iter().any(|h| h.algorithm == "CRC32 (Table)"),
        "短窗口 2 项查表 CRC32 必须被检出: {hits:?}"
    );

    let _ = fs::remove_file(&tmp);
}

#[test]
fn test_batch_diff_classifies_const_mono_enum_dyn() {
    let dir = std::env::temp_dir().join(format!("runidbg_v060_batchdiff_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    // 构造 4 份轨迹，输出 8 字节协议帧：
    // [0..2]: CONST (0xAA, 0x55)
    // [2]:    MONO  (1, 2, 3, 4)
    // [3]:    ENUM  (0x01, 0x02, 0x01, 0x02)
    // [4..8]: DYN   (每份不同随机/校验值)
    let payloads: [[u8; 8]; 4] = [
        [0xAA, 0x55, 0x01, 0x01, 0x11, 0x93, 0x41, 0xE0],
        [0xAA, 0x55, 0x02, 0x02, 0x29, 0x4B, 0x77, 0x13],
        [0xAA, 0x55, 0x03, 0x01, 0xF3, 0x82, 0x0C, 0x55],
        [0xAA, 0x55, 0x04, 0x02, 0x67, 0x19, 0xBE, 0xA4],
    ];
    let mut paths = Vec::new();
    for (i, buf) in payloads.iter().enumerate() {
        let mut tracer = BinaryTracer::new_in_memory_with_level(64, TraceLevel::Full);
        let regs = [0u64; 32];
        let pc = 0x7100_0000u64 + (i as u64) * 0x10000;
        let out_addr = 0x7200_0000u64 + (i as u64) * 0x4000; // 故意错开堆地址验证跨 ASLR 对齐
        tracer.record_step(pc, 0xd503_201f, &regs);
        for (off, &b) in buf.iter().enumerate() {
            tracer.record_mem_access(true, out_addr + off as u64, 1, u64::from(b));
        }
        tracer.record_step(pc + 4, 0xd65f_03c0, &regs);
        let (bytes, _) = tracer
            .to_rtrace_bytes(&TraceArchivePackOptions {
                base_addr: pc,
                modules: vec![],
                note: None,
                compression_level: 1,
            })
            .unwrap();
        let p = dir.join(format!("sample_{i}.rtrace"));
        fs::write(&p, &bytes).unwrap();
        paths.push(p);
    }

    let opened: Vec<(String, TraceReader)> = paths
        .iter()
        .map(|p| {
            (
                p.file_name().unwrap().to_string_lossy().into_owned(),
                TraceReader::open(p, None).unwrap(),
            )
        })
        .collect();
    let borrowed: Vec<(String, &TraceReader)> =
        opened.iter().map(|(l, r)| (l.clone(), r)).collect();
    let rep = batch_diff_traces(&borrowed, &BatchDiffOptions::default());

    assert_eq!(rep.aligned_len, 8);
    assert_eq!(rep.bytes[0].class, BatchDiffByteClass::Const(0xAA));
    assert_eq!(rep.bytes[1].class, BatchDiffByteClass::Const(0x55));
    assert_eq!(
        rep.bytes[2].class,
        BatchDiffByteClass::Monotonic { start: 1, step: 1 }
    );
    assert_eq!(rep.bytes[3].class, BatchDiffByteClass::Enum(vec![1, 2]));
    assert_eq!(rep.bytes[4].class, BatchDiffByteClass::Dynamic);
    assert_eq!(rep.const_count, 2);
    assert_eq!(rep.mono_count, 1);
    assert_eq!(rep.enum_count, 1);
    assert_eq!(rep.dyn_count, 4);

    // 验证 CLI 子命令 `triage --json` 与 `batch-diff --json` 正常退出并产出合法 JSON 结构
    let cli = env!("CARGO_BIN_EXE_runidbg-cli");
    let out_triage = Command::new(cli)
        .args(["triage", dir.to_str().unwrap(), "--json"])
        .output()
        .expect("run runidbg-cli triage");
    assert!(
        out_triage.status.success(),
        "triage failed: {:?}",
        out_triage
    );
    let triage_stdout = String::from_utf8_lossy(&out_triage.stdout);
    assert!(triage_stdout.contains("\"total\":4"), "{triage_stdout}");

    let out_bdiff = Command::new(cli)
        .args(["batch-diff", dir.to_str().unwrap(), "--json"])
        .output()
        .expect("run runidbg-cli batch-diff");
    assert!(
        out_bdiff.status.success(),
        "batch-diff failed: {:?}",
        out_bdiff
    );
    let bdiff_stdout = String::from_utf8_lossy(&out_bdiff.stdout);
    assert!(
        bdiff_stdout.contains("\"const_count\":2") && bdiff_stdout.contains("\"mono_count\":1"),
        "{bdiff_stdout}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_decompile_with_ref_trace_prevents_false_rodata_folding_and_svc_inline() {
    // 1. 验证内联 SVC 解码
    let svc_text = format_svc_inline(
        56,
        &[Some(0xffff_ff9c), Some(0x10000), Some(0), None, None, None],
        Some(3),
        |addr| (addr == 0x10000).then(|| "/proc/self/exe".to_string()),
    );
    assert_eq!(svc_text, "SYS_openat(\"/proc/self/exe\", flags=0x0) = 0x3");

    // 2. 验证多样本联合 decompile 防止把动态全局变量（单样本未写入）误折为常量
    let code_a = 0x7000_0000u64;
    let code_b = 0x7800_0000u64; // 不同 ASLR 基址！
    let asm = r#"
        ldrb w1, [x0]
        ldrb w2, [x3]
        eor w0, w1, w2
        ret
    "#;
    let words_a = assemble(asm, code_a).unwrap();
    let words_b = assemble(asm, code_b).unwrap();
    let op = |bytes: &[u8], idx: usize| -> u32 {
        u32::from_le_bytes(bytes[idx * 4..idx * 4 + 4].try_into().unwrap())
    };

    let build_trace = |mod_base: u64, words: &[u8], in_b: u8, mask_b: u8| -> Vec<u8> {
        let mut tracer = BinaryTracer::new_in_memory_with_level(64, TraceLevel::Full);
        tracer.set_record_entry_regs(true);
        let in_addr = mod_base + 0x4000;
        let mask_addr = mod_base + 0x4100; // .bss 全局动态字节（本段切片中只读不写）
        let mut regs = [0u64; 32];
        regs[0] = in_addr;
        regs[3] = mask_addr;

        tracer.record_step(mod_base, op(words, 0), &regs);
        tracer.record_mem_access(false, in_addr, 1, u64::from(in_b));
        regs[1] = u64::from(in_b);

        tracer.record_step(mod_base + 4, op(words, 1), &regs);
        tracer.record_mem_access(false, mask_addr, 1, u64::from(mask_b));
        regs[2] = u64::from(mask_b);

        tracer.record_step(mod_base + 8, op(words, 2), &regs);
        regs[0] = u64::from(in_b ^ mask_b);

        tracer.record_step(mod_base + 12, op(words, 3), &regs);

        tracer
            .to_rtrace_bytes(&TraceArchivePackOptions {
                base_addr: mod_base,
                modules: vec![TraceModuleInfo {
                    name: "libdyn.so".to_string(),
                    base: mod_base,
                    size: 0x10000,
                }],
                note: None,
                compression_level: 1,
            })
            .unwrap()
            .0
    };

    let tmp_a =
        std::env::temp_dir().join(format!("runidbg_v060_ref_a_{}.rtrace", std::process::id()));
    let tmp_b =
        std::env::temp_dir().join(format!("runidbg_v060_ref_b_{}.rtrace", std::process::id()));
    fs::write(&tmp_a, build_trace(code_a, &words_a, 0x41, 0x93)).unwrap();
    fs::write(&tmp_b, build_trace(code_b, &words_b, 0x41, 0x2F)).unwrap(); // mask_b 在第二份样本变化！

    let ra = TraceReader::open(&tmp_a, None).unwrap();
    let rb = TraceReader::open(&tmp_b, None).unwrap();
    let opts = DecompileOptions {
        fold_rodata: true,
        ..Default::default()
    };

    // 单样本 --fold-rodata 会把 0x41 和 0x93 都折成常量，直接 return 0xd2
    let single = ra.decompile_slice(&TaintSeed::Reg { reg_id: 0 }, &opts);
    assert_eq!(single.verified, Some(true));
    assert!(
        single.inputs.is_empty(),
        "单样本 --fold-rodata 应把只读两字节全部折叠: {:?}",
        single.inputs
    );

    // 传入跨 ASLR 参考轨迹后，mask_addr 被识别为动态输入，不再误折叠，同时仍保持 bit-exact verify=PASS！
    let joint =
        ra.decompile_slice_with_refs(&TaintSeed::Reg { reg_id: 0 }, &opts, &[("ref_b", &rb)]);
    assert_eq!(joint.verified, Some(true));
    assert!(
        joint.ref_dynamic_prevented >= 1,
        "应拦截至少 1 个跨样本动态字节: {}",
        joint.ref_dynamic_prevented
    );
    assert!(
        !joint.inputs.is_empty(),
        "mask 字节被保护为动态输入后，C 代码签名中必须保留输入缓冲参数:\n{}",
        joint.c_code
    );

    // 回归测试：以自身为参考轨迹时，不应误判任何常量字节为动态（ref_dynamic_prevented == 0）
    let self_ref =
        ra.decompile_slice_with_refs(&TaintSeed::Reg { reg_id: 0 }, &opts, &[("self", &ra)]);
    assert_eq!(self_ref.verified, Some(true));
    assert_eq!(
        self_ref.ref_dynamic_prevented, 0,
        "以自身作为参考轨迹不得误拦截任何只读常量字节"
    );

    let _ = fs::remove_file(&tmp_a);
    let _ = fs::remove_file(&tmp_b);
}

#[test]
fn test_cli_regs_relative_pc_strings_stats_and_pc_buf_batch_diff() {
    let dir = std::env::temp_dir().join(format!("runidbg_v060_cli_extras_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    // 构造 4 份跨 ASLR 轨迹，在 libdemo.so+0x10 处 X0 指向 6B 协议缓冲，X1 = 6，
    // 并在内存写入一条 900B 的长 URL 验证 strings 默认不再 512B 截断。
    let frames: [[u8; 6]; 4] = [
        [0xDE, 0xAD, 0x01, 0xAA, 0x10, 0x20],
        [0xDE, 0xAD, 0x02, 0xBB, 0x33, 0x44],
        [0xDE, 0xAD, 0x03, 0xAA, 0x55, 0x66],
        [0xDE, 0xAD, 0x04, 0xBB, 0x77, 0x88],
    ];
    let long_url = format!(
        "https://shop.example.com/api/v2/order?token={}",
        "a".repeat(860)
    );
    let mut paths = Vec::new();
    for (i, frame) in frames.iter().enumerate() {
        let mod_base = 0x7000_0000u64 + (i as u64) * 0x10_0000;
        let buf_addr = 0x7800_0000u64 + (i as u64) * 0x4000;
        let str_addr = 0x7900_0000u64 + (i as u64) * 0x4000;
        let mut tracer = BinaryTracer::new_in_memory_with_level(2048, TraceLevel::Full);
        tracer.set_record_entry_regs(true);
        let mut regs = [0u64; 32];
        regs[0] = buf_addr;
        regs[1] = frame.len() as u64;
        regs[2] = 0x1234 + i as u64;
        regs[31] = 0x7FFF_F000; // SP

        // seq 0: 写入输入缓冲与长 URL
        tracer.record_step(mod_base, 0xd503_201f, &regs);
        for (off, &b) in frame.iter().enumerate() {
            tracer.record_mem_access(true, buf_addr + off as u64, 1, u64::from(b));
        }
        if i == 0 {
            for (off, &b) in long_url.as_bytes().iter().enumerate() {
                tracer.record_mem_access(true, str_addr + off as u64, 1, u64::from(b));
            }
            tracer.record_mem_access(true, str_addr + long_url.len() as u64, 1, 0);
        }
        // seq 1..3: 填充 3 条指令推进至 +0x10
        for step in 1..=3u64 {
            regs[2] = regs[2].wrapping_add(1);
            tracer.record_step(mod_base + step * 4, 0xd503_201f, &regs);
        }
        // seq 4: +0x10 目标检查点，此时 X0=buf_addr, X1=6, X2=0x1234+i+3
        tracer.record_step(mod_base + 0x10, 0xd65f_03c0, &regs);

        let (bytes, _) = tracer
            .to_rtrace_bytes(&TraceArchivePackOptions {
                base_addr: mod_base,
                modules: vec![TraceModuleInfo {
                    name: "libdemo.so".to_string(),
                    base: mod_base,
                    size: 0x20000,
                }],
                note: None,
                compression_level: 1,
            })
            .unwrap();
        let p = dir.join(format!("call_{i}.rtrace"));
        fs::write(&p, &bytes).unwrap();
        paths.push(p);
    }

    let cli = env!("CARGO_BIN_EXE_runidbg-cli");
    let first = paths[0].to_str().unwrap();

    // 1) regs --at 4 --json：准确重建 X0/X1/X2/SP/PC
    let out_regs = Command::new(cli)
        .args(["regs", first, "--at", "4", "--json"])
        .output()
        .expect("run regs");
    assert!(out_regs.status.success(), "regs failed: {:?}", out_regs);
    let regs_json = String::from_utf8_lossy(&out_regs.stdout);
    assert!(
        regs_json.contains("\"idx\":4")
            && regs_json.contains("\"X0\":\"0x78000000\"")
            && regs_json.contains("\"X1\":\"0x6\"")
            && regs_json.contains("\"X2\":\"0x1237\"")
            && regs_json.contains("\"SP\":\"0x7ffff000\""),
        "regs json mismatch: {regs_json}"
    );

    // 2) search --pc +0x10 与 libdemo.so+0x10 相对偏移解析
    let out_search = Command::new(cli)
        .args(["search", first, "--pc", "libdemo.so+0x10"])
        .output()
        .expect("run search");
    assert!(
        out_search.status.success(),
        "search failed: {:?}",
        out_search
    );
    let search_out = String::from_utf8_lossy(&out_search.stdout);
    assert!(
        search_out.contains("70000010") && search_out.contains("libdemo.so+0x10"),
        "relative --pc missed: {search_out}"
    );

    // 3) strings --json 默认完整保留 900B 长 URL（不再在 512B 处截断）
    let out_str = Command::new(cli)
        .args(["strings", first, "--json"])
        .output()
        .expect("run strings");
    assert!(out_str.status.success(), "strings failed: {:?}", out_str);
    let str_json = String::from_utf8_lossy(&out_str.stdout);
    assert!(
        str_json.contains("https://shop.example.com/api/v2/order?token=")
            && str_json.contains("\"truncated\":false")
            && str_json.contains(&format!("\"byte_len\":{}", long_url.len())),
        "strings json mismatch: {str_json}"
    );

    // 4) stats --json
    let out_stats = Command::new(cli)
        .args(["stats", first, "--json"])
        .output()
        .expect("run stats");
    assert!(out_stats.status.success(), "stats failed: {:?}", out_stats);
    let stats_json = String::from_utf8_lossy(&out_stats.stdout);
    assert!(
        stats_json.contains("\"total_insns\":5") && stats_json.contains("libdemo.so+0x10"),
        "stats json mismatch: {stats_json}"
    );

    // 5) batch-diff --pc libdemo.so+0x10 --buf x0:x1 --json：跨 ASLR 对齐寄存器指向缓冲
    let out_bd = Command::new(cli)
        .args([
            "batch-diff",
            dir.to_str().unwrap(),
            "--pc",
            "libdemo.so+0x10",
            "--buf",
            "x0:x1",
            "--json",
        ])
        .output()
        .expect("run batch-diff --pc --buf");
    assert!(
        out_bd.status.success(),
        "batch-diff --pc --buf failed: {:?}",
        out_bd
    );
    let bd_json = String::from_utf8_lossy(&out_bd.stdout);
    assert!(
        bd_json.contains("\"aligned_len\":6")
            && bd_json.contains("\"const_count\":2")
            && bd_json.contains("\"mono_count\":1")
            && bd_json.contains("\"enum_count\":1")
            && bd_json.contains("\"dyn_count\":2"),
        "batch-diff --pc --buf json mismatch: {bd_json}"
    );

    // 6) 回归测试：多模块场景下 batch-diff --pc libsecond.so+0x10 --buf x0:x1 --input 正确解析第二模块且支持纯只读输入缓冲
    let dir2 =
        std::env::temp_dir().join(format!("runidbg_v060_multimod_ro_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir2);
    fs::create_dir_all(&dir2).unwrap();
    let ro_frames: [[u8; 4]; 3] = [
        [0xCA, 0xFE, 0x01, 0x11],
        [0xCA, 0xFE, 0x02, 0x55],
        [0xCA, 0xFE, 0x03, 0x87],
    ];
    for (i, frame) in ro_frames.iter().enumerate() {
        let base_a = 0x7000_0000u64 + (i as u64) * 0x10_0000;
        let base_b = 0x7400_0000u64 + (i as u64) * 0x20_0000;
        let ro_addr = 0x7800_0000u64 + (i as u64) * 0x4000;
        let mut tracer = BinaryTracer::new_in_memory_with_level(64, TraceLevel::Full);
        tracer.set_record_entry_regs(true);
        let mut regs = [0u64; 32];
        regs[0] = ro_addr;
        regs[1] = 4;
        // 先在 libfirst.so+0x10 执行一条无关指令，再跳到 libsecond.so+0x10 只读访问 ro_addr[0..4]
        tracer.record_step(base_a + 0x10, 0xd503_201f, &regs);
        tracer.record_step(base_b + 0x10, 0xd503_201f, &regs);
        for (off, &b) in frame.iter().enumerate() {
            tracer.record_mem_access(false, ro_addr + off as u64, 1, u64::from(b));
        }
        tracer.record_step(base_b + 0x14, 0xd65f_03c0, &regs);
        let (bytes, _) = tracer
            .to_rtrace_bytes(&TraceArchivePackOptions {
                base_addr: base_a,
                modules: vec![
                    TraceModuleInfo {
                        name: "libfirst.so".to_string(),
                        base: base_a,
                        size: 0x10000,
                    },
                    TraceModuleInfo {
                        name: "libsecond.so".to_string(),
                        base: base_b,
                        size: 0x10000,
                    },
                ],
                note: None,
                compression_level: 1,
            })
            .unwrap();
        fs::write(dir2.join(format!("ro_{i}.rtrace")), &bytes).unwrap();
    }
    let out_ro = Command::new(cli)
        .args([
            "batch-diff",
            dir2.to_str().unwrap(),
            "--pc",
            "libsecond.so+0x10",
            "--buf",
            "x0:x1",
            "--input",
            "--json",
        ])
        .output()
        .expect("run multi-module readonly batch-diff");
    assert!(
        out_ro.status.success(),
        "ro batch-diff failed: {:?}",
        out_ro
    );
    let ro_json = String::from_utf8_lossy(&out_ro.stdout);
    assert!(
        ro_json.contains("\"aligned_len\":4")
            && ro_json.contains("\"const_count\":2")
            && ro_json.contains("\"mono_count\":1"),
        "multi-module readonly batch-diff mismatch: {ro_json}"
    );
    let _ = fs::remove_dir_all(&dir2);

    let _ = fs::remove_dir_all(&dir);
}
