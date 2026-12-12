use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use runidbg_arm64_emu_tracer::jni::handler::default_call_static_object_method;
use runidbg_arm64_emu_tracer::jni::{
    JObject, JObjectRef, JValue, JniContext, JniHandler, MethodDesc,
};
use runidbg_arm64_emu_tracer::memory::{read_guest_cstr, PAGE_SIZE};
use runidbg_arm64_emu_tracer::os::DeviceProfile;
use runidbg_arm64_emu_tracer::tracer::{BinaryTracer, TraceLevel, TraceReader};
use runidbg_arm64_emu_tracer::AndroidEmulator;
use unicorn_engine::unicorn_const::Prot;
use unicorn_engine::RegisterARM64;

const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0100_0000_01b3;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[inline]
fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV1A_PRIME);
    }
    hash
}

struct TempTraceFiles {
    idx_path: PathBuf,
    ext_path: PathBuf,
    modules_path: PathBuf,
}

impl TempTraceFiles {
    fn new(label: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let dir = std::env::temp_dir();
        let stem = format!("runidbg_trace_perf_{pid}_{seq}_{label}");
        let idx_path = dir.join(format!("{stem}.idx"));
        let ext_path = dir.join(format!("{stem}.ext"));
        let modules_path = dir.join(format!("{stem}.modules"));
        Self {
            idx_path,
            ext_path,
            modules_path,
        }
    }
}

impl Drop for TempTraceFiles {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.idx_path);
        let _ = fs::remove_file(&self.ext_path);
        let _ = fs::remove_file(&self.modules_path);
    }
}

#[derive(Debug, Clone)]
struct BenchReport {
    case_name: &'static str,
    level: TraceLevel,
    total_insns: u64,
    recorded_insns: u64,
    ext_records: u64,
    elapsed_ms: f64,
    m_insns_per_sec: f64,
    trace_hash: u64,
    ext_hash: u64,
}

impl BenchReport {
    fn print_row(&self) {
        let level_str = match self.level {
            TraceLevel::Fast => "Fast",
            TraceLevel::RegDelta => "RegDelta",
            TraceLevel::Full => "Full",
        };
        println!(
            "BENCH | {:<28} | {:<8} | total={:>9} | rec={:>9} | ext={:>10} | {:>8.2} ms | {:>6.3} M/s | trace=0x{:016x} | ext=0x{:016x}",
            self.case_name,
            level_str,
            self.total_insns,
            self.recorded_insns,
            self.ext_records,
            self.elapsed_ms,
            self.m_insns_per_sec,
            self.trace_hash,
            self.ext_hash,
        );
    }
}

fn finalize_and_digest(
    emu: &mut AndroidEmulator,
    files: &TempTraceFiles,
    case_name: &'static str,
    level: TraceLevel,
    elapsed_secs: f64,
    throughput_basis_insns: Option<u64>,
) -> BenchReport {
    let stats = emu.tracer().stats;
    emu.detach_tracer().expect("detach & finalize tracer");

    assert_eq!(
        stats.dropped_insns, 0,
        "{case_name}: trace idx buffer overflowed (dropped_insns={})",
        stats.dropped_insns
    );
    assert_eq!(
        stats.dropped_ext, 0,
        "{case_name}: trace ext buffer overflowed (dropped_ext={})",
        stats.dropped_ext
    );
    assert!(
        stats.recorded_insns > 0,
        "{case_name}: expected >0 recorded instructions"
    );

    let reader = TraceReader::open(&files.idx_path, Some(&files.ext_path))
        .expect("open finalized dual-mmap trace");
    assert_eq!(
        reader.len() as u64,
        stats.recorded_insns,
        "{case_name}: reader.len() mismatch"
    );
    assert_eq!(
        reader.ext_len() as u64,
        stats.recorded_ext,
        "{case_name}: reader.ext_len() mismatch"
    );

    let mut trace_hash = FNV1A_OFFSET_BASIS;
    for i in 0..reader.len() {
        let rec = reader.get(i).expect("trace record");
        let pc = rec.pc;
        let opcode = rec.opcode;
        let reg_diff_mask = rec.reg_diff_mask;
        let primary_reg_id = rec.primary_reg_id;
        let primary_reg_val = rec.primary_reg_val;
        let seq_low32 = rec.seq_low32;
        let has_ext_flag = rec._reserved[0] & 1;

        assert_eq!(
            seq_low32, i as u32,
            "{case_name}: non-contiguous seq_low32 at index {i}"
        );
        if level == TraceLevel::Fast {
            assert_eq!(
                reg_diff_mask, 0,
                "{case_name}: Fast mode reg_diff_mask != 0"
            );
            assert_eq!(
                primary_reg_id, 0xFF,
                "{case_name}: Fast mode primary_reg_id != 0xFF"
            );
        } else {
            let expected_has_ext = u8::from(reg_diff_mask.count_ones() >= 2);
            assert_eq!(
                has_ext_flag, expected_has_ext,
                "{case_name}: _reserved[0] has_ext flag mismatch at idx={i} mask=0x{reg_diff_mask:08x}"
            );
        }

        trace_hash = fnv1a_update(trace_hash, &pc.to_le_bytes());
        trace_hash = fnv1a_update(trace_hash, &opcode.to_le_bytes());
        trace_hash = fnv1a_update(trace_hash, &reg_diff_mask.to_le_bytes());
        trace_hash = fnv1a_update(trace_hash, &[primary_reg_id]);
        trace_hash = fnv1a_update(trace_hash, &primary_reg_val.to_le_bytes());
    }

    let mut ext_hash = FNV1A_OFFSET_BASIS;
    for i in 0..reader.ext_len() {
        let ext = reader.get_ext(i).expect("ext record");
        let seq_low32 = ext.seq_low32;
        let kind = ext.kind;
        let size_or_reg = ext.size_or_reg;
        let addr = ext.addr;
        let value = ext.value;
        let pc = ext.pc;

        ext_hash = fnv1a_update(ext_hash, &seq_low32.to_le_bytes());
        ext_hash = fnv1a_update(ext_hash, &[kind]);
        ext_hash = fnv1a_update(ext_hash, &[size_or_reg]);
        ext_hash = fnv1a_update(ext_hash, &addr.to_le_bytes());
        ext_hash = fnv1a_update(ext_hash, &value.to_le_bytes());
        ext_hash = fnv1a_update(ext_hash, &pc.to_le_bytes());
    }

    let basis = throughput_basis_insns.unwrap_or(stats.total_insns);
    let m_insns_per_sec = if elapsed_secs > 0.0 {
        (basis as f64) / elapsed_secs / 1_000_000.0
    } else {
        0.0
    };

    BenchReport {
        case_name,
        level,
        total_insns: stats.total_insns,
        recorded_insns: stats.recorded_insns,
        ext_records: stats.recorded_ext,
        elapsed_ms: elapsed_secs * 1000.0,
        m_insns_per_sec,
        trace_hash,
        ext_hash,
    }
}

/// 生成确定性半可压缩结构化数据（混合结构化日志字段、周期性模板与伪随机二进制载荷），
/// 让 Zstd 完整走哈希链匹配、序列编码、FSE/Huffman 熵编码、XXH64 校验与完整解压路径。
fn build_semi_compressible_payload(target_len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(target_len);
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || -> u64 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    let kinds = ["AUTH", "SYNC", "TELEMETRY", "HEARTBEAT", "EVENT", "METRICS"];
    let regions = ["us-east", "eu-west", "ap-south", "ap-east"];
    let mut seq = 0u32;

    while out.len() < target_len {
        let r1 = next_u64();
        let r2 = next_u64();
        let kind = kinds[(r1 as usize) % kinds.len()];
        let region = regions[((r1 >> 8) as usize) % regions.len()];
        let line = format!(
            "{{\"seq\":{seq},\"kind\":\"{kind}\",\"region\":\"{region}\",\"uid\":{},\"lat_us\":{},\"tok\":\"{:016x}\"}}\n",
            (r1 >> 16) & 0xFFFF,
            (r2 & 0x0FFF) + 40,
            r2 ^ (u64::from(seq) << 32),
        );
        out.extend_from_slice(line.as_bytes());
        // 每 8 条插入一小段高熵二进制块，避免压缩率极端化
        if seq % 8 == 7 {
            let chunk = next_u64().to_le_bytes();
            let chunk2 = next_u64().to_le_bytes();
            out.extend_from_slice(&chunk);
            out.extend_from_slice(&chunk2);
        }
        seq = seq.wrapping_add(1);
    }
    out.truncate(target_len);
    out
}

enum ZstdTraceMode {
    /// 显式限定代码钩子范围至目标模块镜像 `[mod_base, mod_end)`
    ModuleScoped(TraceLevel),
    /// 全地址空间 `(0, u64::MAX)` + `TraceFilter::allow_range` 仅追踪解压代码段，基准测试窄钩子优化收益
    FullRangeNarrowFilter,
}

fn run_zstd_case(
    case_name: &'static str,
    payload: &[u8],
    mode: ZstdTraceMode,
    throughput_basis_insns: Option<u64>,
) -> BenchReport {
    let so_path = Path::new("samples/libzstd-jni-1.5.7-28.so");
    let mut emu = AndroidEmulator::builder()
        .package_name("com.bench.zstd")
        .build()
        .expect("build zstd emulator");
    emu.set_execution_limits(120_000_000, 0);

    let module = emu.load_library(so_path).expect("load libzstd");
    let ver_ptr = emu
        .call_symbol(&module, "ZSTD_versionString", &[])
        .expect("ZSTD_versionString");
    assert!(read_guest_cstr(emu.uc(), ver_ptr, 64).starts_with("1.5."));

    let bound = emu
        .call_symbol(&module, "ZSTD_compressBound", &[payload.len() as u64])
        .expect("ZSTD_compressBound");
    let src = emu
        .uc_mut()
        .get_data_mut()
        .mem
        .alloc_heap(payload.len() as u64)
        .expect("alloc src");
    let dst = emu
        .uc_mut()
        .get_data_mut()
        .mem
        .alloc_heap(bound)
        .expect("alloc dst");
    let out = emu
        .uc_mut()
        .get_data_mut()
        .mem
        .alloc_heap(payload.len() as u64)
        .expect("alloc out");
    emu.uc_mut().mem_write(src, payload).expect("write payload");

    let mod_start = module.base_addr;
    let mod_end = module.base_addr + module.image_size;

    let (level, max_idx, max_ext, narrow_filter) = match mode {
        ZstdTraceMode::ModuleScoped(lvl) => {
            #[cfg(not(debug_assertions))]
            let (mi, me) = match lvl {
                TraceLevel::Fast => (16_000_000usize, 1024usize),
                TraceLevel::RegDelta => (16_000_000usize, 8_000_000usize),
                TraceLevel::Full => (16_000_000usize, 24_000_000usize),
            };
            #[cfg(debug_assertions)]
            let (mi, me) = match lvl {
                TraceLevel::Fast => (3_000_000usize, 1024usize),
                TraceLevel::RegDelta => (3_000_000usize, 2_000_000usize),
                TraceLevel::Full => (3_000_000usize, 6_000_000usize),
            };
            (lvl, mi, me, false)
        }
        ZstdTraceMode::FullRangeNarrowFilter => {
            #[cfg(not(debug_assertions))]
            let (mi, me) = (8_000_000usize, 4_000_000usize);
            #[cfg(debug_assertions)]
            let (mi, me) = (2_000_000usize, 1_000_000usize);
            (TraceLevel::RegDelta, mi, me, true)
        }
    };

    let files = TempTraceFiles::new(case_name);
    let mut tracer =
        BinaryTracer::new_dual_mmap(&files.idx_path, &files.ext_path, max_idx, max_ext, level)
            .expect("create dual mmap tracer");

    if narrow_filter {
        // 仅追踪 libzstd 解压代码段 [0x60000, 0x72000)，压缩代码段（约占 80%+ 指令）位于过滤区间之外；
        // 同时解压阶段会跨区间调用 FSE/XXH64 与 HLE 并返回到 BL+4，兼测窄钩子加速与跨边界寄存器语义一致性。
        let decomp_start = mod_start + 0x60000;
        let decomp_end = (mod_start + 0x72000).min(mod_end);
        tracer.filter_mut().allow_range(decomp_start, decomp_end);
        // 通过 set_tracer 走默认的 (0, u64::MAX) 挂载路径以触发自动窄钩子优化
        emu.set_tracer(tracer).expect("set narrow-filter tracer");
    } else {
        tracer.filter_mut().allow_range(mod_start, mod_end);
        emu.set_tracer_with_active(tracer, false)
            .expect("install tracer inactive");
        emu.attach_tracer(mod_start, mod_end - 1)
            .expect("attach module-scoped code hook");
    }

    let t0 = Instant::now();
    let comp_sz = emu
        .call_symbol(
            &module,
            "ZSTD_compress",
            &[dst, bound, src, payload.len() as u64, 3],
        )
        .expect("ZSTD_compress");
    assert!(
        comp_sz > 0 && comp_sz < payload.len() as u64,
        "{case_name}: unexpected compressed size {comp_sz} vs {}",
        payload.len()
    );

    let decomp_sz = emu
        .call_symbol(
            &module,
            "ZSTD_decompress",
            &[out, payload.len() as u64, dst, comp_sz],
        )
        .expect("ZSTD_decompress");
    let elapsed_secs = t0.elapsed().as_secs_f64();

    assert_eq!(
        decomp_sz,
        payload.len() as u64,
        "{case_name}: decompressed length mismatch"
    );

    let mut out_buf = vec![0u8; payload.len()];
    emu.uc().mem_read(out, &mut out_buf).expect("read out_buf");
    assert_eq!(
        out_buf, payload,
        "{case_name}: decompression roundtrip mismatch"
    );

    let report = finalize_and_digest(
        &mut emu,
        &files,
        case_name,
        level,
        elapsed_secs,
        throughput_basis_insns,
    );
    report.print_row();
    report
}

#[test]
#[ignore = "heavy perf benchmark; run with cargo test -- --ignored"]
fn workload_a_zstd_compress_decompress_trace_perf() {
    if !Path::new("samples/libzstd-jni-1.5.7-28.so").exists() {
        return;
    }

    #[cfg(not(debug_assertions))]
    let payload_len = 96 * 1024;
    #[cfg(debug_assertions)]
    let payload_len = 8 * 1024;

    let payload = build_semi_compressible_payload(payload_len);

    let fast = run_zstd_case(
        "zstd_fast_scoped",
        &payload,
        ZstdTraceMode::ModuleScoped(TraceLevel::Fast),
        None,
    );
    let reg_delta = run_zstd_case(
        "zstd_regdelta_scoped",
        &payload,
        ZstdTraceMode::ModuleScoped(TraceLevel::RegDelta),
        None,
    );
    let full = run_zstd_case(
        "zstd_full_scoped",
        &payload,
        ZstdTraceMode::ModuleScoped(TraceLevel::Full),
        None,
    );
    let narrow = run_zstd_case(
        "zstd_regdelta_narrow_filter",
        &payload,
        ZstdTraceMode::FullRangeNarrowFilter,
        Some(reg_delta.total_insns),
    );

    // 同一载荷下三种全模块级别的执行指令数必须完全一致；RegDelta 与 Full 的 TraceRecord 主流哈希必须完全一致
    assert_eq!(fast.recorded_insns, reg_delta.recorded_insns);
    assert_eq!(reg_delta.recorded_insns, full.recorded_insns);
    assert_eq!(
        reg_delta.trace_hash, full.trace_hash,
        "zstd RegDelta and Full must produce bit-exact identical TraceRecord streams"
    );
    assert!(
        full.ext_records > reg_delta.ext_records,
        "Full mode must record memory access ext records"
    );
    assert!(
        narrow.recorded_insns > 0 && narrow.recorded_insns < reg_delta.recorded_insns,
        "narrow filter should record a strict non-empty subset of instructions (got {} vs {})",
        narrow.recorded_insns,
        reg_delta.recorded_insns
    );
}

fn run_mmkv_case(case_name: &'static str, level: TraceLevel, rounds: usize) -> BenchReport {
    let so_path = Path::new("samples/libmmkv.so");
    let mut emu = AndroidEmulator::builder()
        .package_name("com.bench.mmkv")
        .build()
        .expect("build mmkv emulator");
    emu.set_execution_limits(120_000_000, 0);

    let module = emu.load_library(so_path).expect("load libmmkv.so");
    let jni_ver = emu
        .call_jni_onload(&module)
        .expect("call JNI_OnLoad")
        .expect("JNI_OnLoad symbol");
    assert_eq!(jni_ver, 0x0001_0006);

    const CLS: &str = "com/tencent/mmkv/MMKV";
    let root_dir = emu.new_jstring("/data/user/0/com.bench.mmkv/files/mmkv");
    let cache_dir = emu.new_jstring("/data/user/0/com.bench.mmkv/cache");
    emu.call_registered_native(CLS, "jniInitialize", &[root_dir.0, cache_dir.0, 2, 0])
        .expect("jniInitialize");

    let crypt_key = emu.new_jstring("my_aes_128_key!!");
    let handle = emu
        .call_registered_native(CLS, "getDefaultMMKV", &[1, crypt_key.0])
        .expect("getDefaultMMKV");
    assert_ne!(handle, 0);

    let fallback = emu.new_jstring("fallback");

    // 预先构建确定性测试键值，使被追踪区间聚焦在 MMKV AES-CFB 编解码、CRC32 与内存重映射热路径
    let mut entries: Vec<(JObjectRef, String, JObjectRef, Vec<u8>)> = Vec::with_capacity(rounds);
    for i in 0..rounds {
        let key_str = format!("aes_bench_key_{i:03}");
        let val_str = format!("MMKV_AES_CFB_PAYLOAD_{i:03}_").repeat(48 + (i % 5) * 16);
        let key_bytes = format!("aes_bin_key_{i:03}");
        let mut raw_bytes = vec![0u8; 1024 + (i % 4) * 512];
        let mut x = 0x1234_5678_9ABC_DEF0u64 ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        for b in &mut raw_bytes {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *b = (x & 0xFF) as u8;
        }
        let k_s = emu.new_jstring(key_str);
        let k_b = emu.new_jstring(key_bytes);
        entries.push((k_s, val_str, k_b, raw_bytes));
    }

    let mod_start = module.base_addr;
    let mod_end = module.base_addr + module.image_size;

    #[cfg(not(debug_assertions))]
    let (max_idx, max_ext) = match level {
        TraceLevel::Full => (10_000_000usize, 18_000_000usize),
        _ => (10_000_000usize, 4_000_000usize),
    };
    #[cfg(debug_assertions)]
    let (max_idx, max_ext) = match level {
        TraceLevel::Full => (2_000_000usize, 4_000_000usize),
        _ => (2_000_000usize, 1_000_000usize),
    };

    let files = TempTraceFiles::new(case_name);
    let mut tracer =
        BinaryTracer::new_dual_mmap(&files.idx_path, &files.ext_path, max_idx, max_ext, level)
            .expect("create mmkv dual mmap tracer");
    tracer.filter_mut().allow_range(mod_start, mod_end);
    emu.set_tracer(tracer).expect("set mmkv tracer");

    let t0 = Instant::now();
    for (k_s, val_str, k_b, raw_bytes) in &entries {
        let v_s = emu.new_jstring(val_str.clone());
        let ok_s = emu
            .call_registered_native(CLS, "encodeString", &[handle, k_s.0, v_s.0])
            .expect("encodeString");
        assert_ne!(ok_s, 0);

        let dec_s = JObjectRef(
            emu.call_registered_native(CLS, "decodeString", &[handle, k_s.0, fallback.0])
                .expect("decodeString"),
        );
        assert_eq!(emu.read_jstring(dec_s), Some(val_str.as_str()));

        let v_b = emu.new_jbyte_array(raw_bytes.clone());
        let ok_b = emu
            .call_registered_native(CLS, "encodeBytes", &[handle, k_b.0, v_b.0])
            .expect("encodeBytes");
        assert_ne!(ok_b, 0);

        let dec_b = JObjectRef(
            emu.call_registered_native(CLS, "decodeBytes", &[handle, k_b.0])
                .expect("decodeBytes"),
        );
        assert!(matches!(
            emu.jni().objects.get(dec_b),
            Some(JObject::ByteArray(b)) if b == raw_bytes
        ));
    }
    let elapsed_secs = t0.elapsed().as_secs_f64();

    let count = emu
        .call_registered_native(CLS, "count", &[handle, 0])
        .expect("count");
    assert_eq!(count, (rounds * 2) as u64);

    let report = finalize_and_digest(&mut emu, &files, case_name, level, elapsed_secs, None);
    report.print_row();
    report
}

#[test]
#[ignore = "heavy perf benchmark; run with cargo test -- --ignored"]
fn workload_b1_mmkv_aes_cfb_trace_perf() {
    if !Path::new("samples/libmmkv.so").exists() {
        return;
    }

    #[cfg(not(debug_assertions))]
    let rounds = 12usize;
    #[cfg(debug_assertions)]
    let rounds = 1usize;

    let reg_delta = run_mmkv_case("mmkv_aes_regdelta", TraceLevel::RegDelta, rounds);
    let full = run_mmkv_case("mmkv_aes_full", TraceLevel::Full, rounds);

    assert_eq!(reg_delta.recorded_insns, full.recorded_insns);
    assert_eq!(
        reg_delta.trace_hash, full.trace_hash,
        "mmkv RegDelta and Full must produce bit-exact identical TraceRecord streams"
    );
    assert!(full.ext_records > reg_delta.ext_records);
}

struct MetasecJniHandler;

impl JniHandler for MetasecJniHandler {
    fn call_static_object_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> JObjectRef {
        if class_name == "com/bytedance/mobsec/metasec/ov/MS" && method.name == "b" {
            let op = match args.first() {
                Some(JValue::Int(v)) => *v,
                Some(JValue::Long(v)) => *v as i32,
                _ => 0,
            };
            if op == 65539 {
                return ctx.objects.add_local(JObject::String(
                    "/data/user/0/com.zhiliaoapp.musically/files/.msdata".to_string(),
                ));
            }
            if op == 16777233 {
                return ctx.objects.add_local(JObject::String("47.6.3".to_string()));
            }
            return JObjectRef::NULL;
        }
        default_call_static_object_method(ctx, class_name, method, args).unwrap_or(JObjectRef::NULL)
    }
}

fn new_jstring_array(emu: &mut AndroidEmulator, items: &[&str]) -> JObjectRef {
    let refs: Vec<JObjectRef> = items.iter().map(|s| emu.new_jstring(*s)).collect();
    emu.jni_mut().objects.add_local(JObject::ObjectArray(refs))
}

fn read_jstring_array(emu: &AndroidEmulator, arr_ref: JObjectRef) -> Vec<String> {
    let refs = match emu.jni().objects.get(arr_ref) {
        Some(JObject::ObjectArray(v)) => v.clone(),
        _ => return Vec::new(),
    };
    refs.into_iter()
        .map(|r| emu.read_jstring(r).unwrap_or_default().to_string())
        .collect()
}

fn pairs_to_map(items: &[String]) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let mut i = 0;
    while i + 1 < items.len() {
        map.insert(items[i].clone(), items[i + 1].clone());
        i += 2;
    }
    map
}

fn run_metasec_case(
    case_name: &'static str,
    level: TraceLevel,
    include_gorgon_family: bool,
) -> BenchReport {
    let so_path = Path::new("samples/metasec/libmetasec_ov.so");
    let mut emu = AndroidEmulator::builder()
        .package_name("com.zhiliaoapp.musically")
        .add_search_path("samples/metasec")
        .device_profile(DeviceProfile::pixel_8_pro())
        .use_real_clock(false)
        .jni_handler(Box::new(MetasecJniHandler))
        .build()
        .expect("build metasec emulator");
    emu.set_execution_limits(180_000_000, 0);

    let module = emu.load_library(so_path).expect("load libmetasec_ov.so");
    let ver = emu
        .call_jni_onload(&module)
        .expect("metasec JNI_OnLoad")
        .expect("JNI_OnLoad symbol");
    assert_eq!(ver, 0x10006);

    let env_ptr = emu.jni().jni_env_ptr();
    let a0_cls = emu.jni_mut().objects.find_or_create_class("ms/bd/o/a0");
    let str_cls = emu
        .jni_mut()
        .objects
        .find_or_create_class("java/lang/String");
    emu.uc_mut()
        .mem_write(module.base_addr + 0x209198, &str_cls.0.to_le_bytes())
        .expect("patch strCls slot");

    let call_k_addr = module.base_addr + 0x120be0;
    let call_k = |emu: &mut AndroidEmulator, op: u64, s: Option<&str>, obj_ref: u64| -> u64 {
        let s_ref = s.map(|v| emu.new_jstring(v).0).unwrap_or(0);
        emu.call_address(call_k_addr, &[env_ptr, a0_cls.0, op, 0, 0, s_ref, obj_ref])
            .expect("callK")
    };

    const LICENSE: &str = "Zs81WLZ0TYDnPHhokfrih9f2UVKMYsD6ygiN+al3YbsQTM5dSPr+VANPNr2yt/6QZ3JuYhSmDYBLiuwMS3cvrr+1/8cAwLDSGF69eSzBCn1V3+2mBLMP7NPqp1q3bRDYgEewnEm4DNlPCPW5U2nedHmDVvrEKzBMl8RWBPCnBmvNXNMcPonBLsZYQk+XnBO5ZUm5rFr56W5sezAigX8gmCIS9kaPMASRFaEb65F/f8pFvVlEWoxkWkVeUf8Z9pPT0ZaRrezEtk4JvuNwLu0lL1UHdxpc+feECCxfrESn8hKSFDyzg1zQ0YNT+ILxVw34ElmJ30SP74RN/dhjNJ5pDBtlu+RNtU1ebPwnGxtu79WacDkiCJjsmdrzGrGwbQ4nBl8bugOKsWV4FF/60FPwpZ8iZ+M=";
    let cfg = format!(
        r#"["1233","","","{LICENSE}","v04.04.06-ov-android","googleplay","7000000000000000001","","7000000000000000002","","0","0","5",[],[]]"#
    );
    call_k(&mut emu, 67108865, Some(&cfg), 0);

    let headers_arr =
        new_jstring_array(&mut emu, &["cookie", "sessionid=demo", "user-agent", "ua"]);

    let mod_start = module.base_addr;
    let mod_end = module.base_addr + module.image_size;

    let (max_idx, max_ext) = if include_gorgon_family {
        match level {
            TraceLevel::Full => (10_000_000usize, 24_000_000usize),
            _ => (10_000_000usize, 4_000_000usize),
        }
    } else {
        match level {
            TraceLevel::Full => (4_000_000usize, 8_000_000usize),
            _ => (4_000_000usize, 2_000_000usize),
        }
    };

    let files = TempTraceFiles::new(case_name);
    let mut tracer =
        BinaryTracer::new_dual_mmap(&files.idx_path, &files.ext_path, max_idx, max_ext, level)
            .expect("create metasec dual mmap tracer");
    // 仅追踪 libmetasec_ov.so 本体（过滤 libc++_shared.so 及外部跳板），测试多模块真实窄钩子过滤
    tracer.filter_mut().allow_range(mod_start, mod_end);
    emu.set_tracer(tracer).expect("set metasec tracer");

    let t0 = Instant::now();
    let c_ref = JObjectRef(call_k(
        &mut emu,
        100663297,
        Some("https://x/y"),
        headers_arr.0,
    ));
    let g_ref = if include_gorgon_family {
        Some(JObjectRef(call_k(
            &mut emu,
            50331649,
            Some("https://api16-normal-no1a.tiktokv.eu/aweme/v2/comment/list/?aweme_id=1&aid=1233&device_id=7000000000000000001"),
            headers_arr.0,
        )))
    } else {
        None
    };
    let elapsed_secs = t0.elapsed().as_secs_f64();

    let c_map = pairs_to_map(&read_jstring_array(&emu, c_ref));
    assert!(
        c_map.get("X-Cylons").map_or(0, String::len) >= 16,
        "{case_name}: X-Cylons too short"
    );
    if let Some(g_ref) = g_ref {
        let g_map = pairs_to_map(&read_jstring_array(&emu, g_ref));
        assert!(
            g_map.get("X-Argus").map_or(0, String::len) >= 300,
            "{case_name}: X-Argus too short"
        );
        let gorgon = g_map.get("X-Gorgon").map(String::as_str).unwrap_or("");
        assert_eq!(gorgon.len(), 52, "{case_name}: X-Gorgon len");
        assert!(gorgon.starts_with("8404"), "{case_name}: X-Gorgon prefix");
        assert_eq!(
            g_map.get("X-Khronos").map_or(0, String::len),
            10,
            "{case_name}: X-Khronos len"
        );
        assert_eq!(
            g_map.get("X-Ladon").map_or(0, String::len),
            48,
            "{case_name}: X-Ladon len"
        );
    }

    let report = finalize_and_digest(&mut emu, &files, case_name, level, elapsed_secs, None);
    report.print_row();
    report
}

#[test]
#[ignore = "heavy perf benchmark; run with cargo test -- --ignored"]
fn workload_b2_metasec_obfuscated_sign_trace_perf() {
    if !Path::new("samples/metasec/libmetasec_ov.so").exists() {
        return;
    }

    // Release 完整追踪 X-Cylons + X-Argus/Gorgon/Khronos/Ladon (~5.8M 混淆 ARM64 指令)；
    // Debug 仅追踪 X-Cylons 保持默认 cargo test 在数秒内完成。
    #[cfg(not(debug_assertions))]
    let include_gorgon_family = true;
    #[cfg(debug_assertions)]
    let include_gorgon_family = false;

    let reg_delta = run_metasec_case(
        "metasec_sign_regdelta",
        TraceLevel::RegDelta,
        include_gorgon_family,
    );
    let full = run_metasec_case("metasec_sign_full", TraceLevel::Full, include_gorgon_family);

    assert_eq!(reg_delta.recorded_insns, full.recorded_insns);
    assert_eq!(
        reg_delta.trace_hash, full.trace_hash,
        "metasec RegDelta and Full must produce bit-exact identical TraceRecord streams"
    );
    assert!(full.ext_records > reg_delta.ext_records);
}

#[test]
fn tracer_soundness_regressions_advsimd_smc_dynamic_filter() {
    // 1. AdvSIMD post-index writeback (immediate, register, and SP base) under RegDelta
    {
        let mut emu = AndroidEmulator::builder()
            .package_name("com.bench.soundness.advsimd")
            .build()
            .expect("build advsimd emulator");

        let code_base = 0x4200_0000u64;
        let data_base = 0x4201_0000u64;
        emu.uc_mut()
            .mem_map(code_base, PAGE_SIZE, Prot::ALL)
            .expect("map code");
        emu.uc_mut()
            .mem_map(data_base, PAGE_SIZE, Prot::READ | Prot::WRITE)
            .expect("map data");

        // 覆盖 4 条 bad64 MemReg+Imm 形态的 AdvSIMD 后自增访存，以及寄存器步长与 SP 基址后自增，
        // 并在最后把 X1 / SP 还原回初始值，确保一旦漏采任何一条写回都会暴露为后续增量缺失。
        let insns: [u32; 10] = [
            0x4cdf_7020, // ld1  {v0.16b}, [x1], #16        (x1 += 16)
            0x4c9f_7020, // st1  {v0.16b}, [x1], #16        (x1 += 16)
            0x4ddf_c820, // ld1r {v0.4s}, [x1], #4          (x1 += 4)
            0x0ddf_6020, // ld3  {v0.h-v2.h}[0], [x1], #6   (x1 += 6)
            0x4cc2_7020, // ld1  {v0.16b}, [x1], x2         (x1 += 24)
            0xd101_0821, // sub  x1, x1, #66                (x1 == data_base)
            0xd100_83ff, // sub  sp, sp, #32                (sp -= 32)
            0x4cdf_73e0, // ld1  {v0.16b}, [sp], #16        (sp += 16)
            0x9100_43ff, // add  sp, sp, #16                (sp == init_sp)
            0xd65f_03c0, // ret
        ];
        let mut code = Vec::with_capacity(insns.len() * 4);
        for w in insns {
            code.extend_from_slice(&w.to_le_bytes());
        }
        emu.uc_mut()
            .mem_write(code_base, &code)
            .expect("write code");
        emu.uc_mut()
            .mem_write(data_base, &[0x5Au8; 128])
            .expect("init data");

        let init_sp = emu.uc().reg_read(RegisterARM64::SP).expect("read SP");
        let files = TempTraceFiles::new("soundness_advsimd");
        let mut tracer = BinaryTracer::new_dual_mmap(
            &files.idx_path,
            &files.ext_path,
            256,
            256,
            TraceLevel::RegDelta,
        )
        .expect("create advsimd tracer");
        tracer
            .filter_mut()
            .allow_range(code_base, code_base + (insns.len() as u64) * 4);
        emu.set_tracer(tracer).expect("set advsimd tracer");

        emu.call_address(code_base, &[0, data_base, 24])
            .expect("exec advsimd sequence");
        emu.detach_tracer().expect("finalize advsimd tracer");

        let reader =
            TraceReader::open(&files.idx_path, Some(&files.ext_path)).expect("open advsimd trace");
        assert_eq!(reader.len(), insns.len(), "expected exact 10 traced insns");

        let expected: [(usize, u8, u64); 9] = [
            (0, 1, data_base + 16),
            (1, 1, data_base + 32),
            (2, 1, data_base + 36),
            (3, 1, data_base + 42),
            (4, 1, data_base + 66),
            (5, 1, data_base),
            (6, 31, init_sp - 32),
            (7, 31, init_sp - 16),
            (8, 31, init_sp),
        ];
        for (idx, reg, val) in expected {
            let deltas = reader.reg_deltas_for(idx);
            assert!(
                deltas.contains(&(reg, val)),
                "insn #{idx} (0x{:08x}) missing expected writeback delta (reg={reg}, val=0x{val:x}); got {deltas:?}",
                insns[idx]
            );
        }
    }

    // 2. Host mem_write code patch between calls under RegDelta refreshes cached opcode & write-mask
    {
        let mut emu = AndroidEmulator::builder()
            .package_name("com.bench.soundness.smc")
            .build()
            .expect("build smc emulator");

        let code_base = 0x4210_0000u64;
        emu.uc_mut()
            .mem_map(code_base, PAGE_SIZE, Prot::ALL)
            .expect("map smc code");
        let movz_x0: u32 = 0xd282_2220; // movz x0, #0x1111
        let movz_x3: u32 = 0xd284_4443; // movz x3, #0x2222
        let ret: u32 = 0xd65f_03c0;

        let mut code = Vec::new();
        code.extend_from_slice(&movz_x0.to_le_bytes());
        code.extend_from_slice(&ret.to_le_bytes());
        emu.uc_mut().mem_write(code_base, &code).expect("write v1");

        let files = TempTraceFiles::new("soundness_smc");
        let mut tracer = BinaryTracer::new_dual_mmap(
            &files.idx_path,
            &files.ext_path,
            256,
            256,
            TraceLevel::RegDelta,
        )
        .expect("create smc tracer");
        tracer.filter_mut().allow_range(code_base, code_base + 8);
        emu.set_tracer(tracer).expect("set smc tracer");

        assert_eq!(emu.call_address(code_base, &[]).expect("call v1"), 0x1111);

        // 宿主直接改写同一 PC 的指令（目标寄存器从 X0 变为 X3），验证指令与写掩码缓存自动失效
        emu.uc_mut()
            .mem_write(code_base, &movz_x3.to_le_bytes())
            .expect("patch v2");
        let _ = emu.uc_mut().ctl_remove_cache(code_base, code_base + 8);

        let _ = emu.call_address(code_base, &[0, 0, 0, 0]).expect("call v2");
        assert_eq!(emu.uc().reg_read(RegisterARM64::X3).unwrap(), 0x2222);
        emu.detach_tracer().expect("finalize smc tracer");

        let reader =
            TraceReader::open(&files.idx_path, Some(&files.ext_path)).expect("open smc trace");
        assert_eq!(reader.len(), 4);
        let op0 = reader.get(0).unwrap().opcode;
        let op2 = reader.get(2).unwrap().opcode;
        assert_eq!(op0, movz_x0);
        assert_eq!(
            op2, movz_x3,
            "cached opcode must refresh after host mem_write"
        );
        assert!(reader.reg_deltas_for(0).contains(&(0, 0x1111)));
        assert!(
            reader.reg_deltas_for(2).contains(&(3, 0x2222)),
            "cached write-mask must refresh to capture X3 write: got {:?}",
            reader.reg_deltas_for(2)
        );
    }

    // 3. Dynamic allow_range() added after set_tracer automatically syncs narrowed Unicorn hooks
    {
        let mut emu = AndroidEmulator::builder()
            .package_name("com.bench.soundness.dynfilter")
            .build()
            .expect("build dynfilter emulator");

        let page_a = 0x4220_0000u64;
        let page_b = 0x4221_0000u64;
        emu.uc_mut()
            .mem_map(page_a, PAGE_SIZE, Prot::ALL)
            .expect("map page_a");
        emu.uc_mut()
            .mem_map(page_b, PAGE_SIZE, Prot::ALL)
            .expect("map page_b");

        let write_fn = |emu: &mut AndroidEmulator, addr: u64, movz: u32| {
            let mut buf = Vec::with_capacity(8);
            buf.extend_from_slice(&movz.to_le_bytes());
            buf.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
            emu.uc_mut().mem_write(addr, &buf).expect("write fn");
        };
        write_fn(&mut emu, page_a, 0xd280_0020); // movz x0, #1; ret
        write_fn(&mut emu, page_b, 0xd280_0040); // movz x0, #2; ret

        let files = TempTraceFiles::new("soundness_dynfilter");
        let mut tracer = BinaryTracer::new_dual_mmap(
            &files.idx_path,
            &files.ext_path,
            256,
            256,
            TraceLevel::RegDelta,
        )
        .expect("create dynfilter tracer");
        tracer.filter_mut().allow_range(page_a, page_a + 8);
        emu.set_tracer(tracer).expect("set dynfilter tracer");

        assert_eq!(emu.call_address(page_a, &[]).expect("call page_a"), 1);
        assert_eq!(
            emu.call_address(page_b, &[]).expect("call page_b before"),
            2
        );
        assert_eq!(emu.tracer().stats.recorded_insns, 2);

        // 动态追加 page_b 过滤区间后再次调用，必须自动同步窄钩子并录制 page_b 指令
        emu.tracer_mut()
            .filter_mut()
            .allow_range(page_b, page_b + 8);
        assert_eq!(
            emu.call_address(page_b, &[0]).expect("call page_b after"),
            2
        );
        assert_eq!(
            emu.tracer().stats.recorded_insns,
            4,
            "dynamically added allow_range must be hooked & traced"
        );
        emu.detach_tracer().expect("finalize dynfilter tracer");

        let reader = TraceReader::open(&files.idx_path, Some(&files.ext_path))
            .expect("open dynfilter trace");
        assert_eq!(reader.len(), 4);
        let pc2 = reader.get(2).unwrap().pc;
        assert_eq!(pc2, page_b);
        assert!(reader.reg_deltas_for(2).contains(&(0, 2)));
    }
}
