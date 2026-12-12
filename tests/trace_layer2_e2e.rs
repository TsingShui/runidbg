use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use runidbg_arm64_emu_tracer::backend::{BackendWithData, CpuBackend};
use runidbg_arm64_emu_tracer::good64::assemble;
use runidbg_arm64_emu_tracer::jni::handler::default_call_static_object_method;
use runidbg_arm64_emu_tracer::jni::{
    JObject, JObjectRef, JValue, JniContext, JniHandler, MethodDesc,
};
use runidbg_arm64_emu_tracer::loader::HleBuiltin;
use runidbg_arm64_emu_tracer::memory::{read_guest_cstr, PAGE_SIZE};
use runidbg_arm64_emu_tracer::os::DeviceProfile;
use runidbg_arm64_emu_tracer::timetravel::{RecordConfig, TimeTravelPlayer, TimeTravelStop};
use runidbg_arm64_emu_tracer::tracer::{
    resolve_sibling_modules_path, BinaryTracer, ExtKind, ThreadTraceMode, TraceFilter, TraceLevel,
    TraceReader,
};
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
        let stem = format!("runidbg_l2_{pid}_{seq}_{label}");
        Self {
            idx_path: dir.join(format!("{stem}.idx")),
            ext_path: dir.join(format!("{stem}.ext")),
            modules_path: dir.join(format!("{stem}.modules")),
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

struct TempTapeFile {
    path: PathBuf,
}

impl TempTapeFile {
    fn new(label: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("runidbg_l2_{pid}_{seq}_{label}.rtape"));
        let _ = fs::remove_file(&path);
        Self { path }
    }
}

impl Drop for TempTapeFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("runidbg_l2_dir_{pid}_{seq}_{label}"));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn reg_hle(emu: &mut AndroidEmulator, name: &str) -> u64 {
    let builtin = HleBuiltin::from_symbol(name).unwrap_or_else(|| panic!("unknown HLE: {name}"));
    emu.register_hle_builtin(name, builtin)
        .expect("register HLE")
}

fn alloc_heap(emu: &mut AndroidEmulator, size: u64) -> u64 {
    emu.cpu_mut()
        .get_data_mut()
        .mem
        .alloc_heap(size)
        .expect("alloc_heap")
}

fn map_rwx(emu: &mut AndroidEmulator, addr: u64, size: u64) {
    emu.cpu_mut()
        .mem_map(addr, size, Prot::READ | Prot::WRITE | Prot::EXEC)
        .expect("mem_map rwx");
}

fn map_rwx_tracked(emu: &mut AndroidEmulator, addr: u64, size: u64, label: &str) {
    let mut mem = std::mem::replace(
        &mut emu.cpu_mut().get_data_mut().mem,
        runidbg_arm64_emu_tracer::memory::MemoryManager::new(0, 0),
    );
    let res = mem.map_labeled(
        emu.cpu_mut(),
        addr,
        size,
        Prot::READ | Prot::WRITE | Prot::EXEC,
        label,
        0,
    );
    emu.cpu_mut().get_data_mut().mem = mem;
    res.expect("map_labeled rwx");
}

fn emit_asm_with_ptrs(emu: &mut AndroidEmulator, addr: u64, src: &str, ptrs: &[u64]) -> usize {
    let mut code = assemble(src, addr).expect("good64 assemble");
    while (code.len() & 7) != 0 {
        code.extend_from_slice(&0xD503_201Fu32.to_le_bytes()); // nop
    }
    let code_bytes = code.len();
    for p in ptrs {
        code.extend_from_slice(&p.to_le_bytes());
    }
    emu.cpu_mut().mem_write(addr, &code).expect("write code");
    code_bytes
}

fn read_u64(emu: &AndroidEmulator, addr: u64) -> u64 {
    let b = emu.cpu().mem_read_as_vec(addr, 8).expect("read_u64");
    u64::from_le_bytes(b.try_into().unwrap())
}

fn read_u32(emu: &AndroidEmulator, addr: u64) -> u32 {
    let b = emu.cpu().mem_read_as_vec(addr, 4).expect("read_u32");
    u32::from_le_bytes(b.try_into().unwrap())
}

fn write_u32(emu: &mut AndroidEmulator, addr: u64, val: u32) {
    emu.cpu_mut()
        .mem_write(addr, &val.to_le_bytes())
        .expect("write_u32");
}

fn collect_pc_opcode_pairs(reader: &TraceReader) -> Vec<(u64, u32)> {
    (0..reader.len())
        .map(|i| {
            let r = reader.get(i).expect("trace record");
            (r.pc, r.opcode)
        })
        .collect()
}

fn collect_tracer_pc_opcodes(tracer: &BinaryTracer) -> Vec<(u64, u32)> {
    tracer
        .records()
        .iter()
        .map(|r| {
            let pc = r.pc;
            let op = r.opcode;
            (pc, op)
        })
        .collect()
}

#[derive(Debug, Clone)]
struct FastBenchReport {
    case_name: &'static str,
    total_insns: u64,
    recorded_insns: u64,
    ext_records: u64,
    elapsed_ms: f64,
    m_insns_per_sec: f64,
    trace_hash: u64,
    ext_hash: u64,
}

impl FastBenchReport {
    fn print_row(&self) {
        println!(
            "L2_FAST | {:<24} | total={:>9} | rec={:>9} | ext={:>6} | {:>8.2} ms | {:>7.3} M/s | trace=0x{:016x} | ext=0x{:016x}",
            self.case_name,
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

fn finalize_fast_and_digest(
    emu: &mut AndroidEmulator,
    files: &TempTraceFiles,
    case_name: &'static str,
    elapsed_secs: f64,
) -> FastBenchReport {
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

        assert_eq!(
            seq_low32, i as u32,
            "{case_name}: non-contiguous seq_low32 at index {i}"
        );
        assert_eq!(
            reg_diff_mask, 0,
            "{case_name}: Fast mode reg_diff_mask != 0"
        );
        assert_eq!(
            primary_reg_id, 0xFF,
            "{case_name}: Fast mode primary_reg_id != 0xFF"
        );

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

    let m_insns_per_sec = if elapsed_secs > 0.0 {
        (stats.recorded_insns as f64) / elapsed_secs / 1_000_000.0
    } else {
        0.0
    };

    FastBenchReport {
        case_name,
        total_insns: stats.total_insns,
        recorded_insns: stats.recorded_insns,
        ext_records: stats.recorded_ext,
        elapsed_ms: elapsed_secs * 1000.0,
        m_insns_per_sec,
        trace_hash,
        ext_hash,
    }
}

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

fn run_zstd_fast_bench(payload: &[u8]) -> FastBenchReport {
    let so_path = Path::new("samples/libzstd-jni-1.5.7-28.so");
    let mut emu = AndroidEmulator::builder()
        .package_name("com.bench.zstd")
        .build()
        .expect("build zstd emulator");

    let module = emu.load_library(so_path).expect("load libzstd");
    let ver_ptr = emu
        .call_symbol(&module, "ZSTD_versionString", &[])
        .expect("ZSTD_versionString");
    assert!(read_guest_cstr(emu.uc(), ver_ptr, 64).starts_with("1.5."));

    let bound = emu
        .call_symbol(&module, "ZSTD_compressBound", &[payload.len() as u64])
        .expect("ZSTD_compressBound");
    let src = alloc_heap(&mut emu, payload.len() as u64);
    let dst = alloc_heap(&mut emu, bound);
    let out = alloc_heap(&mut emu, payload.len() as u64);
    emu.uc_mut().mem_write(src, payload).expect("write payload");

    let mod_start = module.base_addr;
    let mod_end = module.base_addr + module.image_size;

    #[cfg(not(debug_assertions))]
    let max_idx = 16_000_000usize;
    #[cfg(debug_assertions)]
    let max_idx = 3_000_000usize;

    let files = TempTraceFiles::new("zstd_fast_scoped");
    let mut tracer = BinaryTracer::new_dual_mmap(
        &files.idx_path,
        &files.ext_path,
        max_idx,
        1024,
        TraceLevel::Fast,
    )
    .expect("create zstd fast dual mmap tracer");
    tracer.filter_mut().allow_range(mod_start, mod_end);
    emu.set_tracer_with_active(tracer, false)
        .expect("install tracer inactive");
    emu.attach_tracer(mod_start, mod_end - 1)
        .expect("attach module-scoped hook");

    let t0 = Instant::now();
    let comp_sz = emu
        .call_symbol(
            &module,
            "ZSTD_compress",
            &[dst, bound, src, payload.len() as u64, 3],
        )
        .expect("ZSTD_compress");
    assert!(comp_sz > 0 && comp_sz < payload.len() as u64);

    let decomp_sz = emu
        .call_symbol(
            &module,
            "ZSTD_decompress",
            &[out, payload.len() as u64, dst, comp_sz],
        )
        .expect("ZSTD_decompress");
    let elapsed_secs = t0.elapsed().as_secs_f64();

    assert_eq!(decomp_sz, payload.len() as u64);
    let mut out_buf = vec![0u8; payload.len()];
    emu.uc().mem_read(out, &mut out_buf).expect("read out_buf");
    assert_eq!(out_buf, payload, "zstd decompression roundtrip mismatch");

    let report = finalize_fast_and_digest(&mut emu, &files, "zstd_fast_scoped", elapsed_secs);
    report.print_row();
    report
}

fn run_mmkv_fast_bench(rounds: usize) -> FastBenchReport {
    let so_path = Path::new("samples/libmmkv.so");
    let mut emu = AndroidEmulator::builder()
        .package_name("com.bench.mmkv")
        .build()
        .expect("build mmkv emulator");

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
    let max_idx = 10_000_000usize;
    #[cfg(debug_assertions)]
    let max_idx = 2_000_000usize;

    let files = TempTraceFiles::new("mmkv_aes_fast");
    let mut tracer = BinaryTracer::new_dual_mmap(
        &files.idx_path,
        &files.ext_path,
        max_idx,
        1024,
        TraceLevel::Fast,
    )
    .expect("create mmkv fast dual mmap tracer");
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

    let report = finalize_fast_and_digest(&mut emu, &files, "mmkv_aes_fast", elapsed_secs);
    report.print_row();
    report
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

fn run_metasec_fast_bench(include_gorgon_family: bool) -> FastBenchReport {
    let so_path = Path::new("samples/metasec/libmetasec_ov.so");
    let mut emu = AndroidEmulator::builder()
        .package_name("com.zhiliaoapp.musically")
        .add_search_path("samples/metasec")
        .device_profile(DeviceProfile::pixel_8_pro())
        .use_real_clock(false)
        .jni_handler(Box::new(MetasecJniHandler))
        .build()
        .expect("build metasec emulator");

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

    let max_idx = if include_gorgon_family {
        10_000_000usize
    } else {
        4_000_000usize
    };

    let files = TempTraceFiles::new("metasec_sign_fast");
    let mut tracer = BinaryTracer::new_dual_mmap(
        &files.idx_path,
        &files.ext_path,
        max_idx,
        1024,
        TraceLevel::Fast,
    )
    .expect("create metasec fast dual mmap tracer");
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
    assert!(c_map.get("X-Cylons").map_or(0, String::len) >= 16);
    if let Some(g_ref) = g_ref {
        let g_map = pairs_to_map(&read_jstring_array(&emu, g_ref));
        assert!(g_map.get("X-Argus").map_or(0, String::len) >= 300);
        let gorgon = g_map.get("X-Gorgon").map(String::as_str).unwrap_or("");
        assert_eq!(gorgon.len(), 52);
        assert!(gorgon.starts_with("8404"));
        assert_eq!(g_map.get("X-Khronos").map_or(0, String::len), 10);
        assert_eq!(g_map.get("X-Ladon").map_or(0, String::len), 48);
    }

    let report = finalize_fast_and_digest(&mut emu, &files, "metasec_sign_fast", elapsed_secs);
    report.print_row();
    report
}

fn hash_core_regs(emu: &AndroidEmulator) -> (u64, u64, u64, u64) {
    let regs = [
        RegisterARM64::X0,
        RegisterARM64::X1,
        RegisterARM64::X2,
        RegisterARM64::X3,
        RegisterARM64::X4,
        RegisterARM64::X5,
        RegisterARM64::X6,
        RegisterARM64::X7,
        RegisterARM64::X8,
        RegisterARM64::X9,
        RegisterARM64::X10,
        RegisterARM64::X11,
        RegisterARM64::X12,
        RegisterARM64::X13,
        RegisterARM64::X14,
        RegisterARM64::X15,
        RegisterARM64::X16,
        RegisterARM64::X17,
        RegisterARM64::X18,
        RegisterARM64::X19,
        RegisterARM64::X20,
        RegisterARM64::X21,
        RegisterARM64::X22,
        RegisterARM64::X23,
        RegisterARM64::X24,
        RegisterARM64::X25,
        RegisterARM64::X26,
        RegisterARM64::X27,
        RegisterARM64::X28,
        RegisterARM64::X29,
        RegisterARM64::X30,
        RegisterARM64::SP,
        RegisterARM64::PC,
    ];
    let mut h = FNV1A_OFFSET_BASIS;
    for r in regs {
        let v = emu.cpu().reg_read(r).expect("read reg");
        h = fnv1a_update(h, &v.to_le_bytes());
    }
    let pc = emu.cpu().reg_read(RegisterARM64::PC).expect("read PC");
    let sp = emu.cpu().reg_read(RegisterARM64::SP).expect("read SP");
    let x0 = emu.cpu().reg_read(RegisterARM64::X0).expect("read X0");
    (h, pc, sp, x0)
}

// ============================================================================
// Layer 2A: TraceLevel::Fast UC_HOOK_BLOCK benchmarks & edge-case soundness
// ============================================================================

#[test]
#[ignore = "heavy perf benchmark; run with cargo test -- --ignored"]
fn l2a_fast_benchmarks_and_hash_parity() {
    if Path::new("samples/libzstd-jni-1.5.7-28.so").exists() {
        #[cfg(not(debug_assertions))]
        let payload_len = 96 * 1024;
        #[cfg(debug_assertions)]
        let payload_len = 8 * 1024;
        let payload = build_semi_compressible_payload(payload_len);
        let zstd = run_zstd_fast_bench(&payload);
        assert!(zstd.recorded_insns > 0);
        #[cfg(not(debug_assertions))]
        {
            assert_eq!(
                zstd.recorded_insns, 4_435_516,
                "zstd Fast insn count mismatch"
            );
            assert_eq!(
                zstd.trace_hash, 0xeafe_5bbb_25ac_a6e8,
                "zstd_fast_scoped release hash mismatch vs Phase-1 baseline"
            );
            assert_eq!(zstd.ext_hash, FNV1A_OFFSET_BASIS);
        }
    }

    if Path::new("samples/libmmkv.so").exists() {
        #[cfg(not(debug_assertions))]
        let rounds = 12usize;
        #[cfg(debug_assertions)]
        let rounds = 1usize;
        let mmkv = run_mmkv_fast_bench(rounds);
        assert!(mmkv.recorded_insns > 0);
        #[cfg(not(debug_assertions))]
        {
            assert_eq!(
                mmkv.recorded_insns, 4_857_544,
                "mmkv Fast insn count mismatch"
            );
            assert_eq!(
                mmkv.trace_hash, 0x7634_8201_34ff_9929,
                "mmkv_aes_fast release hash mismatch vs Phase-1 baseline"
            );
            assert_eq!(mmkv.ext_hash, FNV1A_OFFSET_BASIS);
        }
    }

    if Path::new("samples/metasec/libmetasec_ov.so").exists() {
        #[cfg(not(debug_assertions))]
        let include_gorgon_family = true;
        #[cfg(debug_assertions)]
        let include_gorgon_family = false;
        let metasec = run_metasec_fast_bench(include_gorgon_family);
        assert!(metasec.recorded_insns > 0);
        #[cfg(not(debug_assertions))]
        {
            assert_eq!(
                metasec.recorded_insns, 5_786_904,
                "metasec Fast insn count mismatch"
            );
            assert_eq!(
                metasec.trace_hash, 0x2e84_a693_2277_890e,
                "metasec_sign_fast release hash mismatch vs Phase-1 baseline"
            );
            assert_eq!(metasec.ext_hash, FNV1A_OFFSET_BASIS);
        }
    }
}

#[test]
fn l2a_fast_block_edge_cases_parity_vs_regdelta() {
    // 1. Mid-TB SVC #0 (getpid) + HLE trampoline (memcpy) call & return (both module-scoped and full-range)
    for scoped_filter in [true, false] {
        let run_case = |level: TraceLevel| -> (u64, Vec<(u64, u32)>) {
            let mut emu = AndroidEmulator::builder()
                .package_name("com.l2a.svc.hle")
                .build()
                .expect("build emu");
            let code_base = 0x4500_0000u64;
            map_rwx(&mut emu, code_base, PAGE_SIZE);
            let p_memcpy = reg_hle(&mut emu, "memcpy");
            let src = alloc_heap(&mut emu, 64);
            let dst = alloc_heap(&mut emu, 64);
            let pattern = b"LAYER2A_SVC_AND_HLE_PARITY_CHECK";
            emu.cpu_mut().mem_write(src, pattern).expect("write src");

            // stp x29, x30, [sp, #-32]!
            // stp x19, x20, [sp, #16]
            // mov x19, x0           ; dst
            // mov x20, x1           ; src
            // mov x8, #172          ; SYS_getpid
            // svc #0
            // add x21, x0, #7       ; post-SVC instruction in next TB
            // mov x0, x19
            // mov x1, x20
            // mov x2, #32
            // mov x9, x2            ; keep len in x2, ptr in x3
            // blr x3                ; memcpy(dst, src, 32)
            // ldr w0, [x19]
            // add x0, x0, x21
            // ldp x19, x20, [sp, #16]
            // ldp x29, x30, [sp], #32
            // ret
            let asm = "\
                stp x29, x30, [sp, #-32]!\n\
                stp x19, x20, [sp, #16]\n\
                mov x19, x0\n\
                mov x20, x1\n\
                mov x8, #172\n\
                svc #0\n\
                add x21, x0, #7\n\
                mov x0, x19\n\
                mov x1, x20\n\
                mov x2, #32\n\
                blr x3\n\
                ldr w0, [x19]\n\
                add x0, x0, x21\n\
                ldp x19, x20, [sp, #16]\n\
                ldp x29, x30, [sp], #32\n\
                ret";
            let code_len = emit_asm_with_ptrs(&mut emu, code_base, asm, &[]);

            let mut tracer = BinaryTracer::new_in_memory_with_level(4096, level);
            if scoped_filter {
                tracer
                    .filter_mut()
                    .allow_range(code_base, code_base + code_len as u64);
            }
            emu.set_tracer(tracer).expect("set tracer");
            let ret = emu
                .call_address(code_base, &[dst, src, 0, p_memcpy])
                .expect("call svc+hle");
            let mut copied = vec![0u8; pattern.len()];
            emu.cpu().mem_read(dst, &mut copied).expect("read dst");
            assert_eq!(copied.as_slice(), pattern);
            emu.detach_tracer().expect("detach");
            (ret, collect_tracer_pc_opcodes(emu.tracer()))
        };

        let (ret_fast, stream_fast) = run_case(TraceLevel::Fast);
        let (ret_rd, stream_rd) = run_case(TraceLevel::RegDelta);
        assert_eq!(ret_fast, ret_rd);
        assert!(!stream_fast.is_empty());
        assert_eq!(
            stream_fast, stream_rd,
            "SVC + HLE Fast vs RegDelta parity mismatch (scoped_filter={scoped_filter})"
        );
    }

    // 2. Non-page-aligned allow_range straight-line entry/exit + mid-TB exclude_ranges hole
    {
        let run_filter_case = |level: TraceLevel| -> Vec<(u64, u32)> {
            let mut emu = AndroidEmulator::builder()
                .package_name("com.l2a.filter.boundary")
                .build()
                .expect("build emu");
            let code_base = 0x4510_0000u64;
            map_rwx(&mut emu, code_base, PAGE_SIZE);
            // 16 straight-line instructions inside ONE TB (starts at +0x00, no branch until ret at +0x3c)
            let asm = "\
                mov x0, #1\n\
                add x0, x0, #1\n\
                add x0, x0, #2\n\
                add x0, x0, #3\n\
                add x0, x0, #4\n\
                add x0, x0, #5\n\
                add x0, x0, #6\n\
                add x0, x0, #7\n\
                add x0, x0, #8\n\
                add x0, x0, #9\n\
                add x0, x0, #10\n\
                add x0, x0, #11\n\
                add x0, x0, #12\n\
                add x0, x0, #13\n\
                add x0, x0, #14\n\
                ret";
            emit_asm_with_ptrs(&mut emu, code_base, asm, &[]);

            let mut tracer = BinaryTracer::new_in_memory_with_level(4096, level);
            // Non-page-aligned entry (+0x0c) and exit (+0x34) with a mid-TB hole [+0x18, +0x24)
            // expressed as two disjoint allow_ranges inside the SAME TB!
            tracer
                .filter_mut()
                .allow_range(code_base + 0x0c, code_base + 0x18);
            tracer
                .filter_mut()
                .allow_range(code_base + 0x24, code_base + 0x34);
            emu.set_tracer(tracer).expect("set tracer");
            let ret = emu.call_address(code_base, &[]).expect("call filter fn");
            assert_eq!(ret, 106);
            emu.detach_tracer().expect("detach");
            collect_tracer_pc_opcodes(emu.tracer())
        };

        let fast = run_filter_case(TraceLevel::Fast);
        let rd = run_filter_case(TraceLevel::RegDelta);
        assert_eq!(
            fast.len(),
            7,
            "expected exact 7 insns in [0x0c,0x34)\\[0x18,0x24)"
        );
        assert_eq!(
            fast, rd,
            "straight-line allow_range + mid-TB exclude_range parity mismatch"
        );
    }

    // 3. max_insns cutoff mid-TB & across loop back-edge
    for limit in [1usize, 2, 3, 5, 7, 13] {
        let run_limit_case = |level: TraceLevel| -> Vec<(u64, u32)> {
            let mut emu = AndroidEmulator::builder()
                .package_name("com.l2a.maxinsns")
                .build()
                .expect("build emu");
            emu.set_execution_limits(0, limit);
            let code_base = 0x4520_0000u64;
            map_rwx(&mut emu, code_base, PAGE_SIZE);
            // Tight 4-insn loop body + prologue
            let asm = "\
                mov x0, #0\n\
                mov x1, #20\n\
                add x0, x0, #3\n\
                add x0, x0, #1\n\
                subs x1, x1, #1\n\
                b.ne #-12\n\
                ret";
            emit_asm_with_ptrs(&mut emu, code_base, asm, &[]);

            let mut tracer = BinaryTracer::new_in_memory_with_level(4096, level);
            tracer
                .filter_mut()
                .allow_range(code_base, code_base + 0x100);
            emu.set_tracer(tracer).expect("set tracer");
            let _ = emu.call_address(code_base, &[]);
            emu.detach_tracer().expect("detach");
            collect_tracer_pc_opcodes(emu.tracer())
        };

        let fast = run_limit_case(TraceLevel::Fast);
        let rd = run_limit_case(TraceLevel::RegDelta);
        assert_eq!(fast.len(), limit, "max_insns={limit} count mismatch");
        assert_eq!(
            fast, rd,
            "max_insns={limit} Fast vs RegDelta parity mismatch"
        );
    }

    // 4. pause_tracing() / resume_tracing() between calls + mid-TB fault
    {
        let run_pause_and_fault = |level: TraceLevel| -> Vec<(u64, u32)> {
            let mut emu = AndroidEmulator::builder()
                .package_name("com.l2a.pause.fault")
                .build()
                .expect("build emu");
            let code_base = 0x4530_0000u64;
            map_rwx(&mut emu, code_base, PAGE_SIZE);

            // fn_ok @ +0x00: add x0, x0, #10; add x0, x0, #5; ret
            let fn_ok = code_base;
            emit_asm_with_ptrs(&mut emu, fn_ok, "add x0, x0, #10\nadd x0, x0, #5\nret", &[]);

            // fn_fault @ +0x40: mov x0, #1; mov x1, #2; ldr x2, [x3]; mov x4, #5; ret
            let fn_fault = code_base + 0x40;
            emit_asm_with_ptrs(
                &mut emu,
                fn_fault,
                "mov x0, #1\nmov x1, #2\nldr x2, [x3]\nmov x4, #5\nret",
                &[],
            );

            let mut tracer = BinaryTracer::new_in_memory_with_level(4096, level);
            tracer
                .filter_mut()
                .allow_range(code_base, code_base + 0x100);
            emu.set_tracer(tracer).expect("set tracer");

            assert_eq!(emu.call_address(fn_ok, &[1]).expect("call1"), 16);
            emu.pause_tracing();
            assert_eq!(emu.call_address(fn_ok, &[2]).expect("call2 paused"), 17);
            emu.resume_tracing();
            assert_eq!(emu.call_address(fn_ok, &[3]).expect("call3 resumed"), 18);

            // Trigger mid-TB unmapped memory read fault (x3 = 0x1230)
            let fault_res = emu.call_address(fn_fault, &[0, 0, 0, 0x1230]);
            assert!(fault_res.is_err(), "expected unmapped read fault");

            emu.detach_tracer().expect("detach");
            collect_tracer_pc_opcodes(emu.tracer())
        };

        let fast = run_pause_and_fault(TraceLevel::Fast);
        let rd = run_pause_and_fault(TraceLevel::RegDelta);
        // 3 insns (call1) + 0 insns (call2 paused) + 3 insns (call3) + 3 insns up to faulting ldr
        assert_eq!(fast.len(), 9);
        assert_eq!(
            fast, rd,
            "pause/resume + mid-TB fault Fast vs RegDelta parity mismatch"
        );
    }

    // 5. Mid-TB JS hook pause() / resume() parity (when `js` feature is enabled)
    #[cfg(feature = "js")]
    if Path::new("samples/libzstd-jni-1.5.7-28.so").exists() {
        use runidbg_arm64_emu_tracer::script::JsRunner;

        let fast_files = TempTraceFiles::new("l2a_js_midtb_fast");
        let rd_files = TempTraceFiles::new("l2a_js_midtb_rd");
        let asm = "\
            mov x0, #1\n\
            add x0, x0, #1\n\
            add x0, x0, #2\n\
            add x0, x0, #3\n\
            add x0, x0, #4\n\
            add x0, x0, #5\n\
            add x0, x0, #6\n\
            ret";
        let bytes = assemble(asm, 0x4000_0000).expect("assemble js pause fn");
        let bytes_js: String = bytes
            .iter()
            .map(|b| format!("0x{b:02x}"))
            .collect::<Vec<_>>()
            .join(", ");

        let run_js_case = |level_str: &str, idx_path: &Path| {
            let escaped = idx_path
                .to_string_lossy()
                .replace('\\', "\\\\")
                .replace('"', "\\\"");
            let script = format!(
                r#"
                const emu = Emu.create({{ packageName: "com.l2a.js.pause" }});
                const mod = emu.load("samples/libzstd-jni-1.5.7-28.so");
                const fnAddr = mod.symbol("ZSTD_versionNumber");
                emu.mem.patch(fnAddr, new Uint8Array([{bytes_js}]));
                emu.hook.code(fnAddr + 0x08, () => {{ emu.trace.pause(); }});
                emu.hook.code(fnAddr + 0x14, () => {{ emu.trace.resume(); }});
                emu.trace.start({{
                    level: "{level_str}",
                    output: "{escaped}",
                    start: fnAddr,
                    end: fnAddr + 0x40,
                    capacity: 4096
                }});
                const ret = mod.call("ZSTD_versionNumber");
                if (ret !== 22) throw new Error("unexpected ret: " + ret);
                emu.trace.stop();
                "#
            );
            JsRunner::run_source(&script).expect("JsRunner mid-TB pause/resume failed");
        };

        run_js_case("fast", &fast_files.idx_path);
        run_js_case("reg_delta", &rd_files.idx_path);
        let fast_reader = TraceReader::open(&fast_files.idx_path, None).expect("open js fast");
        let rd_reader = TraceReader::open(&rd_files.idx_path, None).expect("open js rd");
        let fast = collect_pc_opcode_pairs(&fast_reader);
        let rd = collect_pc_opcode_pairs(&rd_reader);
        assert_eq!(fast.len(), 5, "expected +0x00,+0x04 and +0x14,+0x18,+0x1c");
        assert_eq!(
            fast, rd,
            "mid-TB JS pause/resume Fast vs RegDelta parity mismatch"
        );
    }
}

// ============================================================================
// Layer 2B: Per-thread independent BinaryTracer (InMemory & Directory)
// ============================================================================

struct MultiThreadHarness {
    emu: AndroidEmulator,
    page_main: u64,
    page_a: u64,
    page_b: u64,
    driver_pc: u64,
    worker_a_pc: u64,
    shared_counter_addr: u64,
    tid_a_slot: u64,
    tid_b_slot: u64,
    p_create: u64,
}

fn build_multi_thread_harness(pkg: &str) -> MultiThreadHarness {
    let mut emu = AndroidEmulator::builder()
        .package_name(pkg)
        .build()
        .expect("build pthread emu");

    let p_create = reg_hle(&mut emu, "pthread_create");
    let p_join = reg_hle(&mut emu, "pthread_join");
    let p_mutex_init = reg_hle(&mut emu, "pthread_mutex_init");
    let p_mutex_lock = reg_hle(&mut emu, "pthread_mutex_lock");
    let p_mutex_unlock = reg_hle(&mut emu, "pthread_mutex_unlock");
    let p_yield = reg_hle(&mut emu, "sched_yield");

    let mutex_addr = alloc_heap(&mut emu, 64);
    let shared_counter_addr = alloc_heap(&mut emu, 64);
    write_u32(&mut emu, shared_counter_addr, 0);
    let tid_a_slot = alloc_heap(&mut emu, 8);
    let tid_b_slot = alloc_heap(&mut emu, 8);
    assert_eq!(emu.call_address(p_mutex_init, &[mutex_addr, 0]).unwrap(), 0);

    let page_main = 0x4900_0000u64;
    let page_a = 0x4901_0000u64;
    let page_b = 0x4902_0000u64;
    map_rwx(&mut emu, page_main, PAGE_SIZE);
    map_rwx(&mut emu, page_a, PAGE_SIZE);
    map_rwx(&mut emu, page_b, PAGE_SIZE);

    // Emit worker(arg_delta) on its own page:
    //   - Callee-saved sentinels x19 (distinct per worker!) and x20 (ptr table) are set once in prologue
    //     and NEVER modified inside the loop -> any cross-thread prev_regs leak immediately triggers fake
    //     register deltas on x19/x20 across mutex/sched_yield switches!
    //   - x21 counts 0 -> 1 -> 2 -> 3 -> 4 (real register deltas verified per thread).
    //   - Shared counter at [shared_counter_addr] is incremented by arg_delta under mutex each iteration
    //     (real memory read/write ExtRecords verified under TraceLevel::Full).
    let emit_worker = |emu: &mut AndroidEmulator, page: u64, sentinel_hi: u16, add_imm: u16| {
        // 0:  stp x29, x30, [sp, #-48]!
        // 1:  stp x19, x20, [sp, #16]
        // 2:  stp x21, x22, [sp, #32]
        // 3:  mov x22, x0                  ; arg_delta
        // 4:  movz x19, #0x1337
        // 5:  movk x19, #sentinel_hi, lsl #16
        // 6:  adr x20, #100                ; tbl at insn 31 (byte 124), 124 - 24 = 100
        // 7:  mov x21, #0                  ; loop_idx = 0
        // 8 (loop):
        //     ldr x0, [x20, #0]            ; mutex_addr
        // 9:  ldr x9, [x20, #16]           ; p_mutex_lock
        // 10: blr x9
        // 11: ldr x10, [x20, #8]           ; shared_counter_addr
        // 12: ldr w11, [x10]
        // 13: add w11, w11, w22
        // 14: str w11, [x10]
        // 15: ldr x0, [x20, #0]            ; mutex_addr
        // 16: ldr x9, [x20, #24]           ; p_mutex_unlock
        // 17: blr x9
        // 18: ldr x9, [x20, #32]           ; p_yield
        // 19: blr x9
        // 20: add x21, x21, #1
        // 21: cmp x21, #4
        // 22: b.lt #-56                    ; back to insn 8: (8 - 22)*4 = -56
        // 23: add x0, x19, x21
        // 24: add x0, x0, #add_imm
        // 25: ldp x21, x22, [sp, #32]
        // 26: ldp x19, x20, [sp, #16]
        // 27: ldp x29, x30, [sp], #48
        // 28: ret
        // 29: nop                          ; 30 insns = 120 bytes (8-byte aligned) -> tbl @ +120, adr at +24 -> imm = 96!
        let asm = format!(
            "\
            stp x29, x30, [sp, #-48]!\n\
            stp x19, x20, [sp, #16]\n\
            stp x21, x22, [sp, #32]\n\
            mov x22, x0\n\
            movz x19, #0x1337\n\
            movk x19, #0x{sentinel_hi:x}, lsl #16\n\
            adr x20, #96\n\
            mov x21, #0\n\
            ldr x0, [x20, #0]\n\
            ldr x9, [x20, #16]\n\
            blr x9\n\
            ldr x10, [x20, #8]\n\
            ldr w11, [x10]\n\
            add w11, w11, w22\n\
            str w11, [x10]\n\
            ldr x0, [x20, #0]\n\
            ldr x9, [x20, #24]\n\
            blr x9\n\
            ldr x9, [x20, #32]\n\
            blr x9\n\
            add x21, x21, #1\n\
            cmp x21, #4\n\
            b.lt #-56\n\
            add x0, x19, x21\n\
            add x0, x0, #{add_imm}\n\
            ldp x21, x22, [sp, #32]\n\
            ldp x19, x20, [sp, #16]\n\
            ldp x29, x30, [sp], #48\n\
            ret"
        );
        let code_bytes = emit_asm_with_ptrs(
            emu,
            page,
            &asm,
            &[
                mutex_addr,
                shared_counter_addr,
                p_mutex_lock,
                p_mutex_unlock,
                p_yield,
            ],
        );
        assert_eq!(code_bytes, 120, "worker table offset mismatch");
    };

    emit_worker(&mut emu, page_a, 0xA1A1, 10);
    emit_worker(&mut emu, page_b, 0xB2B2, 20);

    // Main driver on page_main:
    //   Sets its own distinct sentinel x19 = 0xCCCC_1337, spawns Worker A (arg=3) and Worker B (arg=5),
    //   yields twice while incrementing x21 (0 -> 1 -> 2), joins both workers, and returns shared counter.
    // 0:  stp x29, x30, [sp, #-48]!
    // 1:  stp x19, x20, [sp, #16]
    // 2:  stp x21, x22, [sp, #32]
    // 3:  movz x19, #0x1337
    // 4:  movk x19, #0xCCCC, lsl #16
    // 5:  adr x20, #140                ; let's compute exact offset below
    // ...
    let main_asm_body = "\
        stp x29, x30, [sp, #-48]!\n\
        stp x19, x20, [sp, #16]\n\
        stp x21, x22, [sp, #32]\n\
        movz x19, #0x1337\n\
        movk x19, #0xCCCC, lsl #16\n\
        adr x20, #128\n\
        mov x21, #0\n\
        ldr x0, [x20, #0]\n\
        mov x1, #0\n\
        ldr x2, [x20, #16]\n\
        mov x3, #3\n\
        ldr x9, [x20, #32]\n\
        blr x9\n\
        ldr x0, [x20, #8]\n\
        mov x1, #0\n\
        ldr x2, [x20, #24]\n\
        mov x3, #5\n\
        ldr x9, [x20, #32]\n\
        blr x9\n\
        ldr x9, [x20, #48]\n\
        blr x9\n\
        add x21, x21, #1\n\
        ldr x9, [x20, #48]\n\
        blr x9\n\
        add x21, x21, #1\n\
        ldr x10, [x20, #0]\n\
        ldr x0, [x10]\n\
        mov x1, #0\n\
        ldr x9, [x20, #40]\n\
        blr x9\n\
        ldr x10, [x20, #8]\n\
        ldr x0, [x10]\n\
        mov x1, #0\n\
        ldr x9, [x20, #40]\n\
        blr x9\n\
        ldr x10, [x20, #56]\n\
        ldr w0, [x10]\n\
        ldp x21, x22, [sp, #32]\n\
        ldp x19, x20, [sp, #16]\n\
        ldp x29, x30, [sp], #48\n\
        ret";
    // 41 instructions -> padded to 42 insns = 168 bytes; adr is at insn 5 (byte 20) -> 168 - 20 = 148!
    let main_asm = main_asm_body.replace("adr x20, #128", "adr x20, #148");
    let main_bytes = emit_asm_with_ptrs(
        &mut emu,
        page_main,
        &main_asm,
        &[
            tid_a_slot,          // +0
            tid_b_slot,          // +8
            page_a,              // +16
            page_b,              // +24
            p_create,            // +32
            p_join,              // +40
            p_yield,             // +48
            shared_counter_addr, // +56
        ],
    );
    assert_eq!(main_bytes, 168, "main driver table offset mismatch");

    MultiThreadHarness {
        emu,
        page_main,
        page_a,
        page_b,
        driver_pc: page_main,
        worker_a_pc: page_a,
        shared_counter_addr,
        tid_a_slot,
        tid_b_slot,
        p_create,
    }
}

fn make_mt_filter(h: &MultiThreadHarness) -> TraceFilter {
    let mut filter = TraceFilter::default();
    filter.allow_range(h.page_main, h.page_main + PAGE_SIZE);
    filter.allow_range(h.page_a, h.page_a + PAGE_SIZE);
    filter.allow_range(h.page_b, h.page_b + PAGE_SIZE);
    filter
}

fn assert_thread_reader_isolation_and_deltas(
    reader: &TraceReader,
    label: &str,
    expected_page: u64,
    expected_x21_values: &[u64],
    level: TraceLevel,
    expected_mem_addr: Option<u64>,
) {
    assert!(reader.len() > 10, "{label}: expected >10 records");
    for i in 0..reader.len() {
        let rec = reader.get(i).expect("rec");
        let pc = rec.pc;
        assert!(
            pc >= expected_page && pc < expected_page + PAGE_SIZE,
            "{label}: leaked PC 0x{pc:x} outside page [0x{expected_page:x}, 0x{:x}) at idx={i}",
            expected_page + PAGE_SIZE
        );
    }

    if level == TraceLevel::Fast {
        assert_eq!(reader.ext_len(), 0);
        return;
    }

    // After prologue finishes initializing x19 & x20 (indices >= 7) and before epilogue restores x19 & x20
    // (indices < len - 4), NO instruction in the loop/yield/mutex body may emit a fake delta on x19 or x20!
    let loop_end = reader.len().saturating_sub(4);
    let mut observed_x21: Vec<u64> = Vec::new();
    for i in 7..loop_end {
        let deltas = reader.reg_deltas_for(i);
        let rec_pc = reader.get(i).unwrap().pc;
        for &(reg, val) in &deltas {
            assert!(
                reg != 19 && reg != 20,
                "{label}: cross-thread fake register delta detected on x{reg}=0x{val:x} at idx={i} (pc=0x{rec_pc:x})",
            );
            if reg == 21 {
                observed_x21.push(val);
            }
        }
    }
    assert_eq!(
        observed_x21, expected_x21_values,
        "{label}: real x21 loop deltas mismatch"
    );

    if level == TraceLevel::Full {
        if let Some(mem_addr) = expected_mem_addr {
            let mut saw_read = false;
            let mut saw_write = false;
            for i in 0..reader.ext_len() {
                let ext = reader.get_ext(i).expect("ext");
                if ext.addr == mem_addr {
                    if ext.kind == ExtKind::MemRead as u8 {
                        saw_read = true;
                    } else if ext.kind == ExtKind::MemWrite as u8 {
                        saw_write = true;
                    }
                }
            }
            assert!(
                saw_read && saw_write,
                "{label}: Full mode must record MemRead & MemWrite on shared counter 0x{mem_addr:x}"
            );
        }
    }
}

#[test]
fn l2b_per_thread_independent_tracers_in_memory_and_directory() {
    // 1. InMemory mode across RegDelta, Full, and Fast (cross-feature Layer 2A + 2B!)
    let mut regdelta_streams: BTreeMap<u64, Vec<(u64, u32)>> = BTreeMap::new();
    for level in [TraceLevel::RegDelta, TraceLevel::Full, TraceLevel::Fast] {
        let mut h = build_multi_thread_harness("com.l2b.inmem");
        let filter = make_mt_filter(&h);
        let main_tid = h.emu.current_tid();

        h.emu
            .enable_per_thread_tracer(ThreadTraceMode::in_memory(65_536), level, filter)
            .expect("enable_per_thread_tracer InMemory");
        assert!(h.emu.is_per_thread_tracing_enabled());

        let total = h
            .emu
            .call_address(h.driver_pc, &[])
            .expect("run pthread driver");
        // Worker A: 4 * 3 = 12, Worker B: 4 * 5 = 20 -> total = 32
        assert_eq!(total, 32);
        assert_eq!(read_u32(&h.emu, h.shared_counter_addr), 32);

        let tid_a = read_u64(&h.emu, h.tid_a_slot);
        let tid_b = read_u64(&h.emu, h.tid_b_slot);
        assert_ne!(tid_a, main_tid);
        assert_ne!(tid_b, main_tid);
        assert_ne!(tid_a, tid_b);

        let tids = h.emu.per_thread_tids();
        assert_eq!(tids.len(), 3, "expected 3 traced tids, got {tids:?}");
        assert!(tids.contains(&main_tid) && tids.contains(&tid_a) && tids.contains(&tid_b));

        let summaries = h
            .emu
            .flush_per_thread_tracers()
            .expect("flush_per_thread_tracers");
        assert_eq!(summaries.len(), 3);
        for s in &summaries {
            assert_eq!(s.dropped_insns, 0);
            assert_eq!(s.dropped_ext, 0);
            assert!(s.recorded_insns > 10);
            assert!(s.idx_path.is_none());
            assert!(s.ext_path.is_none());
        }

        let r_main = h
            .emu
            .open_thread_reader(main_tid)
            .expect("open main reader");
        let r_a = h
            .emu
            .open_thread_reader(tid_a)
            .expect("open worker A reader");
        let r_b = h
            .emu
            .open_thread_reader(tid_b)
            .expect("open worker B reader");

        assert_thread_reader_isolation_and_deltas(
            &r_main,
            "inmem_main",
            h.page_main,
            &[1, 2],
            level,
            None,
        );
        assert_thread_reader_isolation_and_deltas(
            &r_a,
            "inmem_worker_a",
            h.page_a,
            &[1, 2, 3, 4],
            level,
            Some(h.shared_counter_addr),
        );
        assert_thread_reader_isolation_and_deltas(
            &r_b,
            "inmem_worker_b",
            h.page_b,
            &[1, 2, 3, 4],
            level,
            Some(h.shared_counter_addr),
        );

        let mut cur_streams = BTreeMap::new();
        cur_streams.insert(0u64, collect_pc_opcode_pairs(&r_main));
        cur_streams.insert(1u64, collect_pc_opcode_pairs(&r_a));
        cur_streams.insert(2u64, collect_pc_opcode_pairs(&r_b));
        if level == TraceLevel::RegDelta {
            regdelta_streams = cur_streams;
        } else {
            // Both Full and Fast (UC_HOOK_BLOCK!) must match RegDelta 100% bit-exactly on every thread!
            assert_eq!(
                cur_streams, regdelta_streams,
                "per-thread {level:?} (pc, opcode) stream mismatch vs RegDelta"
            );
        }

        let taken = h.emu.take_per_thread_tracers();
        assert_eq!(taken.len(), 3);
        assert!(!h.emu.is_per_thread_tracing_enabled());
        assert_eq!(taken[&main_tid].records().len(), r_main.len());
        assert_eq!(taken[&tid_a].records().len(), r_a.len());
        assert_eq!(taken[&tid_b].records().len(), r_b.len());
    }

    // 2. Directory mode (`tid_<tid>.idx` + `tid_<tid>.ext` + `threads.json`) for RegDelta & Fast,
    //    plus unstarted worker check & exact file truncation after detach_tracer()
    for level in [TraceLevel::RegDelta, TraceLevel::Fast] {
        let dir = TempDir::new(if level == TraceLevel::Fast {
            "mt_fast"
        } else {
            "mt_regdelta"
        });
        let mut h = build_multi_thread_harness("com.l2b.dir");
        let filter = make_mt_filter(&h);
        let main_tid = h.emu.current_tid();

        h.emu
            .enable_per_thread_tracer(
                ThreadTraceMode::directory_with_capacity(&dir.path, 65_536),
                level,
                filter,
            )
            .expect("enable_per_thread_tracer Directory");

        let total = h
            .emu
            .call_address(h.driver_pc, &[])
            .expect("run dir pthread driver");
        assert_eq!(total, 32);

        let tid_a = read_u64(&h.emu, h.tid_a_slot);
        let tid_b = read_u64(&h.emu, h.tid_b_slot);

        // Spawn an extra worker that is NEVER scheduled before detach -> must not create spurious file
        let unstarted_slot = alloc_heap(&mut h.emu, 8);
        assert_eq!(
            h.emu
                .call_address(h.p_create, &[unstarted_slot, 0, h.worker_a_pc, 1])
                .expect("spawn unstarted worker"),
            0
        );
        let unstarted_tid = read_u64(&h.emu, unstarted_slot);
        assert!(!h.emu.per_thread_tids().contains(&unstarted_tid));

        let summaries = h
            .emu
            .flush_per_thread_tracers()
            .expect("flush dir per-thread tracers");
        assert_eq!(summaries.len(), 3);
        h.emu
            .detach_tracer()
            .expect("detach dir per-thread tracers");
        assert!(!h.emu.is_per_thread_tracing_enabled());

        // Unstarted worker must NOT have created a trace file on disk
        assert!(
            !dir.path.join(format!("tid_{unstarted_tid}.idx")).exists(),
            "unstarted worker tid={unstarted_tid} must not create spurious trace file"
        );

        let manifest_path = dir.path.join("threads.json");
        assert!(manifest_path.exists(), "threads.json manifest missing");
        let manifest_text = fs::read_to_string(&manifest_path).expect("read threads.json");
        let expected_level = if level == TraceLevel::Fast {
            "\"level\": \"fast\""
        } else {
            "\"level\": \"reg_delta\""
        };
        assert!(manifest_text.contains(expected_level));
        #[cfg(any(feature = "rpc", feature = "mcp"))]
        {
            let parsed: serde_json::Value =
                serde_json::from_str(&manifest_text).expect("threads.json must be valid JSON");
            assert_eq!(parsed["version"].as_u64(), Some(1));
            assert_eq!(parsed["threads"].as_array().map(Vec::len), Some(3));
        }

        for s in &summaries {
            let idx_path = s.idx_path.as_ref().expect("dir idx_path");
            assert!(idx_path.exists(), "missing idx file {:?}", idx_path);
            assert_eq!(
                fs::metadata(idx_path).expect("idx meta").len(),
                s.recorded_insns * 32,
                "tid={} idx file not truncated to exact recorded_insns*32",
                s.tid
            );
            if level == TraceLevel::Fast {
                assert!(s.ext_path.is_none());
            } else {
                let ext_path = s.ext_path.as_ref().expect("dir ext_path");
                assert!(ext_path.exists(), "missing ext file {:?}", ext_path);
                assert_eq!(
                    fs::metadata(ext_path).expect("ext meta").len(),
                    s.ext_records * 32,
                    "tid={} ext file not truncated to exact ext_records*32",
                    s.tid
                );
            }
            assert!(manifest_text.contains(&format!("\"tid\": {}", s.tid)));

            let reader = TraceReader::open(idx_path, s.ext_path.as_deref())
                .expect("open per-thread disk trace");
            assert_eq!(reader.len() as u64, s.recorded_insns);
            assert_eq!(reader.ext_len() as u64, s.ext_records);

            if s.tid == main_tid {
                assert_thread_reader_isolation_and_deltas(
                    &reader,
                    "dir_main",
                    h.page_main,
                    &[1, 2],
                    level,
                    None,
                );
                assert_eq!(collect_pc_opcode_pairs(&reader), regdelta_streams[&0]);
            } else if s.tid == tid_a {
                assert_thread_reader_isolation_and_deltas(
                    &reader,
                    "dir_worker_a",
                    h.page_a,
                    &[1, 2, 3, 4],
                    level,
                    None,
                );
                assert_eq!(collect_pc_opcode_pairs(&reader), regdelta_streams[&1]);
            } else if s.tid == tid_b {
                assert_thread_reader_isolation_and_deltas(
                    &reader,
                    "dir_worker_b",
                    h.page_b,
                    &[1, 2, 3, 4],
                    level,
                    None,
                );
                assert_eq!(collect_pc_opcode_pairs(&reader), regdelta_streams[&2]);
            } else {
                panic!("unexpected tid {} in summaries", s.tid);
            }
        }
    }

    // 3. Drop auto-finalization truncates files cleanly even without explicit flush/detach
    {
        let dir = TempDir::new("mt_drop_finalize");
        let (main_tid, tid_a, tid_b) = {
            let mut h = build_multi_thread_harness("com.l2b.drop");
            let filter = make_mt_filter(&h);
            let main_tid = h.emu.current_tid();
            h.emu
                .enable_per_thread_tracer(
                    ThreadTraceMode::directory_with_capacity(&dir.path, 65_536),
                    TraceLevel::Fast,
                    filter,
                )
                .expect("enable drop test");
            assert_eq!(h.emu.call_address(h.driver_pc, &[]).expect("run"), 32);
            (
                main_tid,
                read_u64(&h.emu, h.tid_a_slot),
                read_u64(&h.emu, h.tid_b_slot),
            )
            // `h` drops here without calling flush_per_thread_tracers / detach_tracer
        };
        assert!(dir.path.join("threads.json").exists());
        for (slot_idx, tid) in [main_tid, tid_a, tid_b].into_iter().enumerate() {
            let idx_path = dir.path.join(format!("tid_{tid}.idx"));
            let reader = TraceReader::open(&idx_path, None).expect("open drop-finalized idx");
            assert_eq!(
                collect_pc_opcode_pairs(&reader),
                regdelta_streams[&(slot_idx as u64)],
                "drop auto-finalize Fast trace mismatch for tid={tid}"
            );
        }
    }
}

// ============================================================================
// Layer 2C: TTD UC_HOOK_BLOCK acceleration & TimeTravelPlayer::trace_slice
// ============================================================================

#[test]
#[ignore = "heavy perf benchmark; run with cargo test -- --ignored"]
fn l2c_ttd_zstd_record_seek_and_slice_benchmark() {
    let so_path = Path::new("samples/libzstd-jni-1.5.7-28.so");
    if !so_path.exists() {
        return;
    }

    #[cfg(not(debug_assertions))]
    let payload_len = 96 * 1024;
    #[cfg(debug_assertions)]
    let payload_len = 8 * 1024;
    let payload = build_semi_compressible_payload(payload_len);
    let tape = TempTapeFile::new("zstd_ttd");

    let (
        out_addr,
        mod_start,
        mod_end,
        rec_insns,
        rec_exec_ms,
        rec_save_ms,
        kf_count,
        live_end_regs,
    ) = {
        let mut emu = AndroidEmulator::builder()
            .package_name("com.bench.zstd.ttd")
            .build()
            .expect("build zstd ttd emulator");

        let module = emu.load_library(so_path).expect("load libzstd");
        let ver_ptr = emu
            .call_symbol(&module, "ZSTD_versionString", &[])
            .expect("ZSTD_versionString");
        assert!(read_guest_cstr(emu.uc(), ver_ptr, 64).starts_with("1.5."));

        let bound = emu
            .call_symbol(&module, "ZSTD_compressBound", &[payload.len() as u64])
            .expect("ZSTD_compressBound");
        let src = alloc_heap(&mut emu, payload.len() as u64);
        let dst = alloc_heap(&mut emu, bound);
        let out = alloc_heap(&mut emu, payload.len() as u64);
        emu.uc_mut()
            .mem_write(src, &payload)
            .expect("write payload");

        emu.start_time_travel_record(RecordConfig {
            keyframe_interval: 1_000_000,
            max_insns: 0,
            capture_jni: true,
        })
        .expect("start_time_travel_record");

        let t_rec = Instant::now();
        let comp_sz = emu
            .call_symbol(
                &module,
                "ZSTD_compress",
                &[dst, bound, src, payload.len() as u64, 3],
            )
            .expect("ZSTD_compress");
        assert!(comp_sz > 0 && comp_sz < payload.len() as u64);

        let decomp_sz = emu
            .call_symbol(
                &module,
                "ZSTD_decompress",
                &[out, payload.len() as u64, dst, comp_sz],
            )
            .expect("ZSTD_decompress");
        let rec_exec_ms = t_rec.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(decomp_sz, payload.len() as u64);

        let mut out_buf = vec![0u8; payload.len()];
        emu.uc().mem_read(out, &mut out_buf).expect("read out_buf");
        assert_eq!(out_buf, payload, "ttd zstd roundtrip mismatch");

        let live_end_regs = hash_core_regs(&emu);

        let t_save = Instant::now();
        let summary = emu
            .stop_time_travel_record(&tape.path)
            .expect("stop_time_travel_record");
        let rec_save_ms = t_save.elapsed().as_secs_f64() * 1000.0;
        let tl = summary.timeline.expect("timeline");
        (
            out,
            module.base_addr,
            module.base_addr + module.image_size,
            tl.end_insn,
            rec_exec_ms,
            rec_save_ms,
            summary.checkpoints.len(),
            live_end_regs,
        )
    };

    let rec_m_per_sec = (rec_insns as f64) / (rec_exec_ms / 1000.0) / 1_000_000.0;
    println!(
        "L2_TTD_REC  | zstd_ttd_record  | insns={:>9} | kf={:>2} | exec={:>8.2} ms ({:>6.3} M/s) | save={:>7.2} ms | end_regs=0x{:016x} pc=0x{:x} sp=0x{:x} x0=0x{:x}",
        rec_insns,
        kf_count,
        rec_exec_ms,
        rec_m_per_sec,
        rec_save_ms,
        live_end_regs.0,
        live_end_regs.1,
        live_end_regs.2,
        live_end_regs.3,
    );

    #[cfg(not(debug_assertions))]
    {
        assert_eq!(
            rec_insns, 4_435_543,
            "TTD recorded_insns mismatch vs Phase-1 baseline"
        );
        assert_eq!(
            live_end_regs,
            (0xc9c8_94da_e6b3_d7ff, 0xdead_0000, 0x707f_ff00, 0x18000),
            "TTD live end_regs mismatch vs Phase-1 baseline"
        );
    }

    let t_open = Instant::now();
    let mut player = TimeTravelPlayer::open(&tape.path).expect("TimeTravelPlayer::open");
    let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(player.total_insns(), rec_insns);

    let verified_kfs = player
        .verify_determinism()
        .expect("verify_determinism on zstd tape");
    assert!(verified_kfs >= 2);

    let mid_insn = rec_insns / 2;
    let t_seek_mid = Instant::now();
    player.seek_insn(mid_insn).expect("seek_insn(mid)");
    let seek_mid_ms = t_seek_mid.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(player.current_insn(), mid_insn);
    let mid_regs = hash_core_regs(player.emu());

    let t_seek_end = Instant::now();
    player.seek_insn(rec_insns).expect("seek_insn(end)");
    let seek_end_ms = t_seek_end.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(player.current_insn(), rec_insns);
    let end_regs = hash_core_regs(player.emu());

    assert_eq!(end_regs, live_end_regs, "seek_end regs mismatch vs live");
    #[cfg(not(debug_assertions))]
    assert_eq!(
        mid_regs,
        (0xc75d_3520_3557_8973, 0x4002_6828, 0x707f_e4d0, 0x5001_98c4),
        "seek_mid regs mismatch vs Phase-1 baseline"
    );

    let mut replayed_out = vec![0u8; payload.len()];
    player
        .emu()
        .cpu()
        .mem_read(out_addr, &mut replayed_out)
        .expect("read replayed out");
    assert_eq!(
        replayed_out, payload,
        "replayed zstd output at end_insn mismatch"
    );

    println!(
        "L2_TTD_SEEK | open={:>6.2} ms | seek_mid({})={:>7.2} ms regs=0x{:016x} pc=0x{:x} sp=0x{:x} x0=0x{:x} | seek_end({})={:>7.2} ms regs=0x{:016x} pc=0x{:x} sp=0x{:x} x0=0x{:x}",
        open_ms,
        mid_insn,
        seek_mid_ms,
        mid_regs.0,
        mid_regs.1,
        mid_regs.2,
        mid_regs.3,
        rec_insns,
        seek_end_ms,
        end_regs.0,
        end_regs.1,
        end_regs.2,
        end_regs.3,
    );

    // Measure on-demand mid-run slice extraction speed (50k insns on release, 10k insns on debug)
    #[cfg(not(debug_assertions))]
    let slice_len = 50_000u64;
    #[cfg(debug_assertions)]
    let slice_len = 10_000u64;
    let s0 = mid_insn;
    let s1 = (mid_insn + slice_len).min(rec_insns);
    let mut mod_filter = TraceFilter::default();
    mod_filter.allow_range(mod_start, mod_end);

    let t_rd = Instant::now();
    let tr_rd = player
        .trace_slice_in_memory(s0, s1, TraceLevel::RegDelta, Some(mod_filter.clone()))
        .expect("trace_slice RegDelta");
    let rd_ms = t_rd.elapsed().as_secs_f64() * 1000.0;

    let t_full = Instant::now();
    let tr_full = player
        .trace_slice_in_memory(s0, s1, TraceLevel::Full, Some(mod_filter.clone()))
        .expect("trace_slice Full");
    let full_ms = t_full.elapsed().as_secs_f64() * 1000.0;

    let t_fast = Instant::now();
    let tr_fast = player
        .trace_slice_in_memory(s0, s1, TraceLevel::Fast, Some(mod_filter))
        .expect("trace_slice Fast");
    let fast_ms = t_fast.elapsed().as_secs_f64() * 1000.0;

    assert_eq!(tr_rd.records().len(), tr_full.records().len());
    assert_eq!(tr_fast.records().len(), tr_rd.records().len());
    assert!(tr_full.ext_records().len() > tr_rd.ext_records().len());
    println!(
        "L2_TTD_SLICE | window=[{}, {}) ({} insns) | Fast={:>6.2} ms | RegDelta={:>6.2} ms (ext={}) | Full={:>6.2} ms (ext={})",
        s0,
        s1,
        s1 - s0,
        fast_ms,
        rd_ms,
        tr_rd.ext_records().len(),
        full_ms,
        tr_full.ext_records().len(),
    );
}

fn assert_slice_matches_ground_truth(
    gt: &TraceReader,
    slice: &TraceReader,
    start_insn: u64,
    end_insn: u64,
    level: TraceLevel,
    label: &str,
) {
    let expected_len = (end_insn - start_insn) as usize;
    assert_eq!(
        slice.len(),
        expected_len,
        "{label}: slice len mismatch (got {}, expected {})",
        slice.len(),
        expected_len
    );

    for k in 0..expected_len {
        let g = gt.get(start_insn as usize + k).expect("gt rec");
        let s = slice.get(k).expect("slice rec");
        let g_pc = g.pc;
        let g_op = g.opcode;
        let s_pc = s.pc;
        let s_op = s.opcode;
        let s_seq = s.seq_low32;
        assert_eq!(
            s_seq, k as u32,
            "{label}: non-contiguous seq_low32 at k={k}"
        );
        assert_eq!(
            s_pc,
            g_pc,
            "{label}: PC mismatch at k={k} (global {})",
            start_insn + k as u64
        );
        assert_eq!(
            s_op,
            g_op,
            "{label}: opcode mismatch at k={k} (global {})",
            start_insn + k as u64
        );

        // Register deltas: for k == 0 when start_insn > 0, the slice's fresh tracer has no prior
        // prev_regs baseline; for k >= 1 (and k == 0 when start_insn == 0), every delta bit & value
        // MUST match ground truth 100% bit-exactly!
        if level != TraceLevel::Fast && (k > 0 || start_insn == 0) {
            let g_mask = g.reg_diff_mask;
            let s_mask = s.reg_diff_mask;
            let g_pid = g.primary_reg_id;
            let s_pid = s.primary_reg_id;
            let g_pval = g.primary_reg_val;
            let s_pval = s.primary_reg_val;
            assert_eq!(
                s_mask,
                g_mask,
                "{label}: reg_diff_mask mismatch at k={k} (global {} pc=0x{s_pc:x})",
                start_insn + k as u64
            );
            assert_eq!(
                s_pid,
                g_pid,
                "{label}: primary_reg_id mismatch at k={k} (global {} pc=0x{s_pc:x})",
                start_insn + k as u64
            );
            assert_eq!(
                s_pval,
                g_pval,
                "{label}: primary_reg_val mismatch at k={k} (global {} pc=0x{s_pc:x})",
                start_insn + k as u64
            );
            assert_eq!(
                s._reserved[0] & 1,
                g._reserved[0] & 1,
                "{label}: has_ext flag mismatch at k={k}"
            );
        }
    }

    if level == TraceLevel::Fast {
        assert_eq!(slice.ext_len(), 0);
        return;
    }

    // Compare ExtRecords (both RegWrite and Full-mode MemRead/MemWrite/HLE) bit-exactly across
    // the entire window (excluding only RegWrite at k == 0 when start_insn > 0).
    let collect_norm_exts = |reader: &TraceReader, seq_lo: u32, seq_hi: u32, skip_k0_reg: bool| {
        let mut out = Vec::new();
        for i in 0..reader.ext_len() {
            let e = reader.get_ext(i).expect("ext");
            let seq = e.seq_low32;
            if seq < seq_lo || seq >= seq_hi {
                continue;
            }
            let rel_seq = seq - seq_lo;
            let kind = e.kind;
            if skip_k0_reg && rel_seq == 0 && kind == ExtKind::RegDeltaExtra as u8 {
                continue;
            }
            let size_or_reg = e.size_or_reg;
            let addr = e.addr;
            let value = e.value;
            let pc = e.pc;
            out.push((rel_seq, kind, size_or_reg, addr, value, pc));
        }
        out
    };

    let skip_k0 = start_insn > 0;
    let gt_exts = collect_norm_exts(gt, start_insn as u32, end_insn as u32, skip_k0);
    let sl_exts = collect_norm_exts(slice, 0, expected_len as u32, skip_k0);
    assert_eq!(
        sl_exts,
        gt_exts,
        "{label}: ExtRecord stream mismatch vs ground truth (slice={} vs gt={})",
        sl_exts.len(),
        gt_exts.len()
    );
}

#[test]
fn l2c_ttd_trace_slice_parity_and_soundness() {
    let so_path = Path::new("samples/libzstd-jni-1.5.7-28.so");
    if !so_path.exists() {
        return;
    }

    let payload = build_semi_compressible_payload(8 * 1024);

    // Helper: execute identical libzstd compress + decompress workload and return (mod_start, mod_end, call1_end_insn)
    let run_ground_truth = |level: TraceLevel, files: &TempTraceFiles| -> (u64, u64, u64) {
        let mut emu = AndroidEmulator::builder()
            .package_name("com.l2c.slice.parity")
            .build()
            .expect("build gt emu");
        let module = emu.load_library(so_path).expect("load libzstd");
        let bound = emu
            .call_symbol(&module, "ZSTD_compressBound", &[payload.len() as u64])
            .expect("bound");
        let src = alloc_heap(&mut emu, payload.len() as u64);
        let dst = alloc_heap(&mut emu, bound);
        let out = alloc_heap(&mut emu, payload.len() as u64);
        emu.uc_mut().mem_write(src, &payload).expect("write src");

        let tracer = BinaryTracer::new_dual_mmap(
            &files.idx_path,
            &files.ext_path,
            2_000_000,
            6_000_000,
            level,
        )
        .expect("create gt tracer");
        emu.set_tracer(tracer).expect("set gt tracer");

        let comp_sz = emu
            .call_symbol(
                &module,
                "ZSTD_compress",
                &[dst, bound, src, payload.len() as u64, 3],
            )
            .expect("ZSTD_compress");
        let call1_insns = emu.tracer().stats.recorded_insns;
        let decomp_sz = emu
            .call_symbol(
                &module,
                "ZSTD_decompress",
                &[out, payload.len() as u64, dst, comp_sz],
            )
            .expect("ZSTD_decompress");
        assert_eq!(decomp_sz, payload.len() as u64);
        emu.detach_tracer().expect("detach gt tracer");
        (
            module.base_addr,
            module.base_addr + module.image_size,
            call1_insns,
        )
    };

    let gt_rd_files = TempTraceFiles::new("l2c_gt_regdelta");
    let gt_full_files = TempTraceFiles::new("l2c_gt_full");
    let (mod_start, mod_end, call1_insns) = run_ground_truth(TraceLevel::RegDelta, &gt_rd_files);
    let (_, _, call1_insns_full) = run_ground_truth(TraceLevel::Full, &gt_full_files);
    assert_eq!(call1_insns, call1_insns_full);

    let gt_rd =
        TraceReader::open(&gt_rd_files.idx_path, Some(&gt_rd_files.ext_path)).expect("open gt_rd");
    let gt_full = TraceReader::open(&gt_full_files.idx_path, Some(&gt_full_files.ext_path))
        .expect("open gt_full");
    assert_eq!(gt_rd.len(), gt_full.len());
    let total_insns = gt_rd.len() as u64;
    assert!(call1_insns > 10_000 && total_insns > call1_insns + 5_000);

    // Record the exact same multi-call workload with ActiveTimeTravelRecorder
    let tape = TempTapeFile::new("l2c_slice_parity");
    {
        let mut emu = AndroidEmulator::builder()
            .package_name("com.l2c.slice.parity")
            .build()
            .expect("build ttd emu");
        let module = emu.load_library(so_path).expect("load libzstd");
        let bound = emu
            .call_symbol(&module, "ZSTD_compressBound", &[payload.len() as u64])
            .expect("bound");
        let src = alloc_heap(&mut emu, payload.len() as u64);
        let dst = alloc_heap(&mut emu, bound);
        let out = alloc_heap(&mut emu, payload.len() as u64);
        emu.uc_mut().mem_write(src, &payload).expect("write src");

        emu.start_time_travel_record(RecordConfig {
            keyframe_interval: 50_000,
            max_insns: 0,
            capture_jni: true,
        })
        .expect("start_time_travel_record");
        let comp_sz = emu
            .call_symbol(
                &module,
                "ZSTD_compress",
                &[dst, bound, src, payload.len() as u64, 3],
            )
            .expect("ZSTD_compress");
        let decomp_sz = emu
            .call_symbol(
                &module,
                "ZSTD_decompress",
                &[out, payload.len() as u64, dst, comp_sz],
            )
            .expect("ZSTD_decompress");
        assert_eq!(decomp_sz, payload.len() as u64);
        let summary = emu
            .stop_time_travel_record(&tape.path)
            .expect("stop_time_travel_record");
        assert_eq!(summary.timeline.unwrap().end_insn, total_insns);
    }

    let mut player = TimeTravelPlayer::open(&tape.path).expect("open player");
    assert_eq!(player.total_insns(), total_insns);

    // Pick a non-keyframe-aligned mid-run window inside call #1 (ensuring start PC is normal module code)
    let mut mid_start = call1_insns / 3;
    while {
        let pc = gt_rd.get(mid_start as usize).unwrap().pc;
        pc < mod_start || pc >= mod_end
    } {
        mid_start += 1;
    }
    let mid_end = (mid_start + 15_000).min(call1_insns - 100);

    // Also pick a cross-call_boundary window spanning ZSTD_compress -> ZSTD_decompress!
    let mut cross_start = call1_insns - 3_000;
    while {
        let pc = gt_rd.get(cross_start as usize).unwrap().pc;
        pc < mod_start || pc >= mod_end
    } {
        cross_start += 1;
    }
    let cross_end = (call1_insns + 3_000).min(total_insns);

    // 1. trace_slice_in_memory: RegDelta, Full, Fast on both mid-run & cross-call_boundary windows
    for &(label, s0, s1) in &[
        ("mid_run", mid_start, mid_end),
        ("cross_call_boundary", cross_start, cross_end),
    ] {
        let tr_rd = player
            .trace_slice_in_memory(s0, s1, TraceLevel::RegDelta, None)
            .expect("slice in_memory RegDelta");
        let r_rd =
            TraceReader::from_records(tr_rd.records(), Some(tr_rd.ext_records()), Vec::new());
        assert_slice_matches_ground_truth(
            &gt_rd,
            &r_rd,
            s0,
            s1,
            TraceLevel::RegDelta,
            &format!("inmem_regdelta_{label}"),
        );

        let tr_full = player
            .trace_slice_in_memory(s0, s1, TraceLevel::Full, None)
            .expect("slice in_memory Full");
        let r_full =
            TraceReader::from_records(tr_full.records(), Some(tr_full.ext_records()), Vec::new());
        assert!(r_full.ext_len() > r_rd.ext_len());
        assert_slice_matches_ground_truth(
            &gt_full,
            &r_full,
            s0,
            s1,
            TraceLevel::Full,
            &format!("inmem_full_{label}"),
        );

        // Cross-feature Layer 2A + 2C: TraceLevel::Fast (UC_HOOK_BLOCK) inside trace_slice!
        let tr_fast = player
            .trace_slice_in_memory(s0, s1, TraceLevel::Fast, None)
            .expect("slice in_memory Fast");
        let r_fast = TraceReader::from_records(tr_fast.records(), None, Vec::new());
        assert_slice_matches_ground_truth(
            &gt_rd,
            &r_fast,
            s0,
            s1,
            TraceLevel::Fast,
            &format!("inmem_fast_{label}"),
        );
    }

    // 2. trace_slice_to_dir: RegDelta, Full, Fast + module-filtered check + sidecars
    let slice_dir = TempDir::new("l2c_slice_dir");
    for level in [TraceLevel::RegDelta, TraceLevel::Full, TraceLevel::Fast] {
        let sub = slice_dir.path.join(format!("{level:?}"));
        let summary = player
            .trace_slice_to_dir(mid_start, mid_end, level, None, &sub)
            .expect("trace_slice_to_dir");
        assert_eq!(summary.start_insn, mid_start);
        assert_eq!(summary.end_insn, mid_end);
        assert_eq!(summary.recorded_insns, mid_end - mid_start);
        assert!(summary.idx_path.exists());
        assert!(
            resolve_sibling_modules_path(&summary.idx_path).is_some_and(|p| p.exists()),
            "missing .modules sidecar for {level:?}"
        );
        if level == TraceLevel::Fast {
            assert!(summary.ext_path.is_none());
            assert_eq!(summary.ext_records, 0);
        } else {
            let ep = summary.ext_path.as_ref().expect("ext_path");
            assert!(ep.exists());
        }
        let disk_reader = TraceReader::open(&summary.idx_path, summary.ext_path.as_deref())
            .expect("open disk slice trace");
        let gt_ref = if level == TraceLevel::Full {
            &gt_full
        } else {
            &gt_rd
        };
        assert_slice_matches_ground_truth(
            gt_ref,
            &disk_reader,
            mid_start,
            mid_end,
            level,
            &format!("todir_{level:?}"),
        );
    }

    // 3. Error / empty / clamped edge cases + post-slice TimeTravelPlayer reusability
    assert!(player
        .trace_slice_in_memory(mid_end, mid_start, TraceLevel::RegDelta, None)
        .is_err());
    let empty_tr = player
        .trace_slice_in_memory(mid_start, mid_start, TraceLevel::Full, None)
        .expect("empty slice");
    assert_eq!(empty_tr.records().len(), 0);

    // Verify player is completely clean and reusable after all slices & error cases
    player.seek_insn(mid_start + 100).expect("post-slice seek");
    let expected_pc = gt_rd.get((mid_start + 100) as usize).unwrap().pc;
    assert_eq!(
        player.emu().cpu().reg_read(RegisterARM64::PC).unwrap(),
        expected_pc
    );
    for step in 1..=5u64 {
        let stop = player.step_backward(1).expect("post-slice step_backward");
        match stop {
            TimeTravelStop::Step { insn, pc } => {
                assert_eq!(insn, mid_start + 100 - step);
                let gt_pc = gt_rd.get(insn as usize).unwrap().pc;
                assert_eq!(pc, gt_pc);
            }
            other => panic!("unexpected stop: {other:?}"),
        }
    }
    for _ in 0..5 {
        player.step_forward(1).expect("post-slice step_forward");
    }
    assert_eq!(player.current_insn(), mid_start + 100);
    assert_eq!(
        player.emu().cpu().reg_read(RegisterARM64::PC).unwrap(),
        expected_pc
    );

    // 4. ActiveTimeTravelRecorder UC_HOOK_BLOCK soundness: exact max_insns (zstd + 1-TB self-loop) & mid-TB crash
    {
        // 4a. zstd max_insns = 25_003 (mid-TB cutoff > 1024)
        let tape_max = TempTapeFile::new("l2c_max_insns_zstd");
        let mut emu = AndroidEmulator::builder()
            .package_name("com.l2c.maxinsns")
            .build()
            .expect("build emu");
        let module = emu.load_library(so_path).expect("load libzstd");
        let bound = emu
            .call_symbol(&module, "ZSTD_compressBound", &[payload.len() as u64])
            .expect("bound");
        let src = alloc_heap(&mut emu, payload.len() as u64);
        let dst = alloc_heap(&mut emu, bound);
        emu.uc_mut().mem_write(src, &payload).expect("write src");
        emu.start_time_travel_record(RecordConfig {
            keyframe_interval: 10_000,
            max_insns: 25_003,
            capture_jni: true,
        })
        .expect("start record max_insns");
        let _ = emu.call_symbol(
            &module,
            "ZSTD_compress",
            &[dst, bound, src, payload.len() as u64, 3],
        );
        let summary = emu
            .stop_time_travel_record(&tape_max.path)
            .expect("stop record max_insns");
        assert_eq!(summary.timeline.unwrap().end_insn, 25_003);
        let mut p = TimeTravelPlayer::open(&tape_max.path).expect("open max_insns tape");
        assert_eq!(p.total_insns(), 25_003);
        p.seek_insn(25_003).expect("seek to exact max_insns");
        assert_eq!(p.current_insn(), 25_003);
    }
    {
        // 4b. 1-TB self-loop mid-TB max_insns = 777
        let tape_loop = TempTapeFile::new("l2c_max_insns_loop");
        let mut emu = AndroidEmulator::builder()
            .package_name("com.l2c.selfloop")
            .build()
            .expect("build emu");
        let code_base = 0x4560_0000u64;
        map_rwx_tracked(&mut emu, code_base, PAGE_SIZE, "[l2:selfloop]");
        // 4-insn self-loop TB: add x0, x0, #1; add x1, x1, #2; nop; b #-12
        emit_asm_with_ptrs(
            &mut emu,
            code_base,
            "add x0, x0, #1\nadd x1, x1, #2\nnop\nb #-12",
            &[],
        );
        emu.start_time_travel_record(RecordConfig {
            keyframe_interval: 0,
            max_insns: 777,
            capture_jni: false,
        })
        .expect("start self-loop record");
        let _ = emu.call_address(code_base, &[0, 0]);
        let summary = emu
            .stop_time_travel_record(&tape_loop.path)
            .expect("stop self-loop record");
        assert_eq!(summary.timeline.unwrap().end_insn, 777);
        // 777 = 194 full iterations (776 insns) + 1 insn (`add x0, x0, #1`) -> x0 = 195, x1 = 388
        let mut p = TimeTravelPlayer::open(&tape_loop.path).expect("open loop tape");
        p.seek_insn(777).expect("seek 777");
        assert_eq!(p.emu().cpu().reg_read(RegisterARM64::X0).unwrap(), 195);
        assert_eq!(p.emu().cpu().reg_read(RegisterARM64::X1).unwrap(), 388);
    }
    {
        // 4c. Mid-TB guest data-abort crash exact recorded_insns
        let tape_crash = TempTapeFile::new("l2c_mid_tb_crash");
        let mut emu = AndroidEmulator::builder()
            .package_name("com.l2c.crash")
            .build()
            .expect("build emu");
        let code_base = 0x4570_0000u64;
        map_rwx_tracked(&mut emu, code_base, PAGE_SIZE, "[l2:crash]");
        // 0: mov x0, #10; 1: mov x1, #20; 2: ldr x2, [x3] (faults!); 3: mov x4, #30; 4: ret
        emit_asm_with_ptrs(
            &mut emu,
            code_base,
            "mov x0, #10\nmov x1, #20\nldr x2, [x3]\nmov x4, #30\nret",
            &[],
        );
        emu.start_time_travel_record(RecordConfig {
            keyframe_interval: 0,
            max_insns: 0,
            capture_jni: false,
        })
        .expect("start crash record");
        let crash_res = emu.call_address(code_base, &[0, 0, 0, 0x1230]);
        assert!(crash_res.is_err());
        let summary = emu
            .stop_time_travel_record(&tape_crash.path)
            .expect("stop crash record");
        // 2 committed instructions before faulting ldr (matching on_guest_crash pre-fault count)
        assert_eq!(summary.timeline.unwrap().end_insn, 2);
    }
}

// ============================================================================
// Audit Regression Tests (Verifier Findings #1 - #5)
// ============================================================================

#[test]
fn l2_audit_regressions_fixes_1_to_5() {
    // Finding #1 (2C): Ok(()) mid-TB emu_start exit (manual_stop) must flush EventLogBus pending TB
    // so subsequent call_address does not over-commit unexecuted tail instructions (both >0 and 0 insns).
    for stop_offset in [8u64, 0u64] {
        let tape = TempTapeFile::new(if stop_offset == 0 {
            "audit1_stop0"
        } else {
            "audit1_stop8"
        });
        let expected_call1_insns = stop_offset / 4;
        let fn1 = 0x4600_0000u64;
        let fn2 = 0x4600_1000u64;
        {
            let mut emu = AndroidEmulator::builder()
                .package_name("com.l2.audit1")
                .build()
                .expect("build audit1 emu");
            map_rwx_tracked(&mut emu, fn1, PAGE_SIZE, "[audit1:fn1]");
            map_rwx_tracked(&mut emu, fn2, PAGE_SIZE, "[audit1:fn2]");

            // fn1: 6-insn straight-line TB
            emit_asm_with_ptrs(
                &mut emu,
                fn1,
                "mov x0, #1\nadd x0, x0, #2\nadd x0, x0, #3\nadd x0, x0, #4\nadd x0, x0, #5\nret",
                &[],
            );
            // fn2: 3-insn straight-line TB returning 43
            emit_asm_with_ptrs(&mut emu, fn2, "mov x0, #42\nadd x0, x0, #1\nret", &[]);

            emu.start_time_travel_record(RecordConfig {
                keyframe_interval: 0,
                max_insns: 0,
                capture_jni: false,
            })
            .expect("start record");

            // Stop Call #1 mid-TB via manual_stop (emu_start returns Ok(()))
            let stop_pc = fn1 + stop_offset;
            let stop_hook = emu
                .uc_mut()
                .add_code_hook(stop_pc, stop_pc, move |uc, _addr, _sz| {
                    uc.get_data_mut().manual_stop = true;
                    let _ = uc.emu_stop();
                })
                .expect("add manual stop hook");
            let _ = emu.call_address(fn1, &[]).expect("call1 manual_stop Ok");
            let _ = emu.uc_mut().remove_hook(stop_hook);

            // Call #2 executes 3 instructions normally
            let ret2 = emu.call_address(fn2, &[]).expect("call2");
            assert_eq!(ret2, 43);

            let summary = emu
                .stop_time_travel_record(&tape.path)
                .expect("stop record");
            assert_eq!(
                summary.timeline.unwrap().end_insn,
                expected_call1_insns + 3,
                "Finding #1 regression: stop_offset={stop_offset} over-committed unexecuted Call #1 tail"
            );
        }

        let mut player = TimeTravelPlayer::open(&tape.path).expect("open audit1 tape");
        assert_eq!(player.total_insns(), expected_call1_insns + 3);
        player
            .seek_insn(expected_call1_insns + 3)
            .expect("seek end");
        assert_eq!(player.emu().cpu().reg_read(RegisterARM64::X0).unwrap(), 43);
        if stop_offset == 8 {
            player.seek_insn(1).expect("seek call1 insn 1");
            assert_eq!(
                player.emu().cpu().reg_read(RegisterARM64::PC).unwrap(),
                fn1 + 4
            );
            assert_eq!(player.emu().cpu().reg_read(RegisterARM64::X0).unwrap(), 1);
            // insn 2 is the call_boundary_2 keyframe (entry of fn2)
            player.seek_insn(2).expect("seek call_boundary_2");
            assert_eq!(player.emu().cpu().reg_read(RegisterARM64::PC).unwrap(), fn2);
        }
    }

    // Finding #2a (2C): Dynamic tail_code_hook active while executing single-insn HLE trampoline
    // (clock_gettime with use_real_clock(true)) must run strictly BEFORE HLE hook and replay deterministically.
    {
        let tape = TempTapeFile::new("audit2a_tail_hle");
        let fn1 = 0x4610_0000u64;
        let fn2 = 0x4610_1000u64;
        let (ts_addr, live_sec, live_nsec) = {
            let mut emu = AndroidEmulator::builder()
                .package_name("com.l2.audit2a")
                .use_real_clock(true)
                .build()
                .expect("build audit2a emu");
            map_rwx_tracked(&mut emu, fn1, PAGE_SIZE, "[audit2a:fn1]");
            map_rwx_tracked(&mut emu, fn2, PAGE_SIZE, "[audit2a:fn2]");
            let p_clock = reg_hle(&mut emu, "clock_gettime");
            let ts_addr = alloc_heap(&mut emu, 16);

            // fn1: 12-insn TB; max_insns = 10 -> triggers tail_code_hook immediately on entry to fn1!
            // We stop Call #1 via manual_stop at +0x10 (4 insns executed, tail_active_h is now TRUE, cur=4 < 10).
            emit_asm_with_ptrs(
                &mut emu,
                fn1,
                "nop\nnop\nnop\nnop\nnop\nnop\nnop\nnop\nnop\nnop\nnop\nret",
                &[],
            );
            // fn2: calls clock_gettime(0, ts_addr) at insn 7 (cur < 10 with tail_active_h == true!),
            // then continues until max_insns=10 cuts it off cleanly.
            emit_asm_with_ptrs(
                &mut emu,
                fn2,
                "stp x29, x30, [sp, #-16]!\nmov x0, #0\nmov x1, x19\nblr x20\nnop\nnop\nnop\nnop\nldp x29, x30, [sp], #16\nret",
                &[],
            );

            emu.start_time_travel_record(RecordConfig {
                keyframe_interval: 0,
                max_insns: 10,
                capture_jni: false,
            })
            .expect("start audit2a record");

            let stop_pc = fn1 + 16;
            let stop_hook = emu
                .uc_mut()
                .add_code_hook(stop_pc, stop_pc, move |uc, _addr, _sz| {
                    uc.get_data_mut().manual_stop = true;
                    let _ = uc.emu_stop();
                })
                .expect("add stop hook");
            let _ = emu.call_address(fn1, &[]).expect("call1");
            let _ = emu.uc_mut().remove_hook(stop_hook);

            emu.uc_mut().reg_write(RegisterARM64::X19, ts_addr).unwrap();
            emu.uc_mut().reg_write(RegisterARM64::X20, p_clock).unwrap();
            let _ = emu.call_address(fn2, &[]).expect("call2");

            let live_sec = read_u64(&emu, ts_addr);
            let live_nsec = read_u64(&emu, ts_addr + 8);
            assert!(live_sec > 0, "expected real clock_gettime timestamp");
            let summary = emu
                .stop_time_travel_record(&tape.path)
                .expect("stop audit2a record");
            assert_eq!(
                summary.timeline.unwrap().end_insn,
                10,
                "Finding #2a regression: tail_code_hook HLE trampoline double-counted or skipped"
            );
            (ts_addr, live_sec, live_nsec)
        };

        let mut player = TimeTravelPlayer::open(&tape.path).expect("open audit2a tape");
        assert_eq!(player.total_insns(), 10);
        player.seek_insn(10).expect("seek 10");
        assert_eq!(read_u64(player.emu(), ts_addr), live_sec);
        assert_eq!(read_u64(player.emu(), ts_addr + 8), live_nsec);
    }

    // Finding #2b (2C + 2A): Simultaneous ActiveTimeTravelRecorder (max_insns) + TraceLevel::Fast
    // in BOTH hook registration orders (Fast-before-TTD and TTD-before-Fast) on a 1-TB self-loop!
    {
        let code_base = 0x4620_0000u64;
        let loop_asm = "add x0, x0, #1\nadd x1, x1, #2\nnop\nb #-12";
        let loop_bytes = assemble(loop_asm, code_base).expect("assemble self-loop");
        let loop_insns: Vec<(u64, u32)> = loop_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .map(|(i, c)| (code_base + (i as u64) * 4, u32::from_le_bytes(*c)))
            .collect();
        let expected_777: Vec<(u64, u32)> = (0..777usize).map(|i| loop_insns[i % 4]).collect();

        for fast_first in [true, false] {
            let tape = TempTapeFile::new("audit2b_combo");
            let mut emu = AndroidEmulator::builder()
                .package_name("com.l2.audit2b")
                .build()
                .expect("build audit2b emu");
            map_rwx_tracked(&mut emu, code_base, PAGE_SIZE, "[audit2b:loop]");
            emit_asm_with_ptrs(&mut emu, code_base, loop_asm, &[]);

            let mut fast_tracer = BinaryTracer::new_in_memory_with_level(4096, TraceLevel::Fast);
            fast_tracer
                .filter_mut()
                .allow_range(code_base, code_base + 0x100);
            let rec_cfg = RecordConfig {
                keyframe_interval: 0,
                max_insns: 777,
                capture_jni: false,
            };

            if fast_first {
                emu.set_tracer(fast_tracer).expect("set fast tracer first");
                emu.start_time_travel_record(rec_cfg)
                    .expect("start ttd second");
            } else {
                emu.start_time_travel_record(rec_cfg)
                    .expect("start ttd first");
                emu.set_tracer(fast_tracer).expect("set fast tracer second");
            }

            let _ = emu.call_address(code_base, &[0, 0]);
            let summary = emu
                .stop_time_travel_record(&tape.path)
                .expect("stop ttd combo");
            assert_eq!(summary.timeline.unwrap().end_insn, 777);
            emu.detach_tracer().expect("detach combo tracer");
            let fast = collect_tracer_pc_opcodes(emu.tracer());
            assert_eq!(
                fast.len(),
                777,
                "Finding #2b regression (fast_first={fast_first}): Fast double-committed or dropped self-loop TB"
            );
            assert_eq!(
                fast, expected_777,
                "Finding #2b regression (fast_first={fast_first}): Fast stream mismatch under simultaneous TTD max_insns"
            );
        }
    }

    // Finding #4 (2A): JS hook.mem on multi-access STP mid-TB calling emu.stop() / trace.pause()
    // on the 2nd write callback must NOT prematurely commit unexecuted TB tail instructions.
    #[cfg(feature = "js")]
    if Path::new("samples/libzstd-jni-1.5.7-28.so").exists() {
        use runidbg_arm64_emu_tracer::script::JsRunner;

        for action in ["stop", "pause"] {
            let fast_files = TempTraceFiles::new(&format!("audit4_{action}_fast"));
            let rd_files = TempTraceFiles::new(&format!("audit4_{action}_rd"));
            // 6-insn TB: stp x1, x2, [x0] triggers TWO 8-byte write callbacks at the SAME pc (+0x04)!
            let asm = "\
                mov x3, #1\n\
                stp x1, x2, [x0]\n\
                add x3, x3, #1\n\
                add x3, x3, #2\n\
                add x3, x3, #3\n\
                ret";
            let bytes = assemble(asm, 0x4000_0000).expect("assemble stp fn");
            let bytes_js: String = bytes
                .iter()
                .map(|b| format!("0x{b:02x}"))
                .collect::<Vec<_>>()
                .join(", ");

            let js_action = if action == "stop" {
                "emu.stop();"
            } else {
                "emu.trace.pause();"
            };

            let run_js_mem = |level_str: &str, idx_path: &Path| {
                let escaped = idx_path
                    .to_string_lossy()
                    .replace('\\', "\\\\")
                    .replace('"', "\\\"");
                let script = format!(
                    r#"
                    const emu = Emu.create({{ packageName: "com.l2.audit4" }});
                    const mod = emu.load("samples/libzstd-jni-1.5.7-28.so");
                    const fnAddr = mod.symbol("ZSTD_versionNumber");
                    emu.mem.patch(fnAddr, new Uint8Array([{bytes_js}]));
                    const buf = emu.mem.alloc(32);
                    let hits = 0;
                    emu.hook.mem([buf, buf + 15], {{ write: true }}, () => {{
                        hits++;
                        if (hits === 2) {{
                            {js_action}
                        }}
                    }});
                    emu.trace.start({{
                        level: "{level_str}",
                        output: "{escaped}",
                        start: fnAddr,
                        end: fnAddr + 0x40,
                        capacity: 4096
                    }});
                    mod.call("ZSTD_versionNumber", buf, 0x1111, 0x2222);
                    if (hits < 2) throw new Error("expected >=2 STP write callbacks, got " + hits);
                    emu.trace.stop();
                    "#
                );
                JsRunner::run_source(&script).expect("audit4 js hook.mem script failed");
            };

            run_js_mem("fast", &fast_files.idx_path);
            run_js_mem("reg_delta", &rd_files.idx_path);
            let fast_r = TraceReader::open(&fast_files.idx_path, None).expect("open fast");
            let rd_r = TraceReader::open(&rd_files.idx_path, None).expect("open rd");
            let fast = collect_pc_opcode_pairs(&fast_r);
            let rd = collect_pc_opcode_pairs(&rd_r);
            assert_eq!(
                fast.len(),
                2,
                "Finding #4 regression ({action}): expected exactly 2 insns (mov + stp), got {}",
                fast.len()
            );
            assert_eq!(
                fast, rd,
                "Finding #4 regression ({action}): Fast vs RegDelta mismatch on multi-access STP hook.mem"
            );
        }
    }

    // Finding #5 (2B): Per-thread dynamic set_level() Fast -> RegDelta propagates across pool &
    // flushes manually mapped RWX pages, AND finalize_all is idempotent after output dir removal.
    {
        let mut h = build_multi_thread_harness("com.l2.audit5.setlevel");
        let filter = make_mt_filter(&h);
        let main_tid = h.emu.current_tid();
        h.emu
            .enable_per_thread_tracer(ThreadTraceMode::in_memory(65_536), TraceLevel::Fast, filter)
            .expect("enable Fast per-thread");
        assert_eq!(h.emu.call_address(h.driver_pc, &[]).expect("run Fast"), 32);

        // Dynamically switch level Fast -> RegDelta and run a 2nd multi-thread batch!
        h.emu.tracer_mut().set_level(TraceLevel::RegDelta);
        assert_eq!(
            h.emu.call_address(h.driver_pc, &[]).expect("run RegDelta"),
            64
        );

        let tid_a = read_u64(&h.emu, h.tid_a_slot);
        let tid_b = read_u64(&h.emu, h.tid_b_slot);
        assert_eq!(
            h.emu.per_thread_tracer(main_tid).unwrap().level(),
            TraceLevel::RegDelta
        );
        assert_eq!(
            h.emu.per_thread_tracer(tid_a).unwrap().level(),
            TraceLevel::RegDelta
        );
        assert_eq!(
            h.emu.per_thread_tracer(tid_b).unwrap().level(),
            TraceLevel::RegDelta
        );

        let r_a = h.emu.open_thread_reader(tid_a).expect("open worker A");
        let saw_reg_delta = (0..r_a.len()).any(|i| !r_a.reg_deltas_for(i).is_empty());
        assert!(
            saw_reg_delta,
            "Finding #5 regression: newly spawned worker after dynamic Fast->RegDelta must record register deltas"
        );
        h.emu.detach_tracer().expect("detach");
    }
    {
        let dir = TempDir::new("audit5_idempotent");
        let mut h = build_multi_thread_harness("com.l2.audit5.idempotent");
        let filter = make_mt_filter(&h);
        h.emu
            .enable_per_thread_tracer(
                ThreadTraceMode::directory_with_capacity(&dir.path, 65_536),
                TraceLevel::Fast,
                filter,
            )
            .expect("enable dir");
        assert_eq!(h.emu.call_address(h.driver_pc, &[]).expect("run"), 32);
        h.emu.detach_tracer().expect("first detach");

        // Remove directory after detach_tracer(), then call disable_per_thread_tracer() -> must be Ok (idempotent)!
        fs::remove_dir_all(&dir.path).expect("remove dir after detach");
        h.emu.disable_per_thread_tracer().expect(
            "Finding #5 regression: disable_per_thread_tracer after detach must be idempotent",
        );
    }
}
