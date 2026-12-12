//! Core Kernel Regressions (zero external `.so` dependencies, fast & deterministic):
//! 1. Cooperative `SYS_futex` (`FUTEX_WAIT`/`WAKE`, `-EAGAIN`, `FUTEX_WAIT_BITSET`/`WAKE_BITSET` + `-ETIMEDOUT`,
//!    `FUTEX_CMP_REQUEUE`) + cooperative `SYS_sched_yield` & `SYS_nanosleep`
//! 2. POSIX sync primitives (`RECURSIVE`/`ERRORCHECK` mutex, `pthread_rwlock`, `sem_*`, reusable `pthread_barrier`,
//!    and `pthread_key` guest ARM64 destructors preserving `pthread_join` return value)
//! 3. `.rtape` v3 `ThreadManager` persistence & Unicorn / Dynarmic->Unicorn cross-backend relay
//! 4. Optional NEON/SIMD (`Q0..=Q31`) & `NZCV` tracing + ARM64 write-mask edge cases (AdvSIMD post-index, LSE atomics,
//!    `ldp`/`stp` pre/post-index, `sp` vs `xzr`)
//! 5. `ThreadTracePool` (`SharedCodeCache`) + `.rtrace` v2 multi-thread archive pack/inspect/list/open_with_tid/unpack round-trip
//! 6. QuickJS end-to-end coverage for new per-thread/SIMD/rtrace-v2/`tt.traceSlice` APIs (`#[cfg(feature = "js")]`)

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use runidbg_arm64_emu_tracer::backend::{BackendKind, BackendWithData, CpuBackend};
use runidbg_arm64_emu_tracer::good64::assemble;
use runidbg_arm64_emu_tracer::loader::HleBuiltin;
use runidbg_arm64_emu_tracer::memory::MemoryManager;
use runidbg_arm64_emu_tracer::os::syscall::{
    SYS_CLOCK_GETTIME, SYS_FUTEX, SYS_NANOSLEEP, SYS_SCHED_YIELD,
};
use runidbg_arm64_emu_tracer::os::task::{PTHREAD_MUTEX_ERRORCHECK, PTHREAD_MUTEX_RECURSIVE};
use runidbg_arm64_emu_tracer::os::{
    PTHREAD_BARRIER_SERIAL_THREAD, PTHREAD_EBUSY, PTHREAD_EDEADLK, PTHREAD_EPERM,
};
use runidbg_arm64_emu_tracer::tape::Tape;
use runidbg_arm64_emu_tracer::tracer::archive::RTRACE_VERSION_MULTI;
use runidbg_arm64_emu_tracer::tracer::{
    attach_code_hook, attach_mem_trace_hook, BinaryTracer, ExtKind, ThreadTraceMode, TraceArchive,
    TraceArchivePackOptions, TraceFilter, TraceLevel, TraceReader,
};
use runidbg_arm64_emu_tracer::AndroidEmulator;
use unicorn_engine::unicorn_const::{Arch, Mode, Prot};
use unicorn_engine::{Arm64CpuModel, RegisterARM64, Unicorn};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("runidbg_core_reg_{pid}_{seq}_{label}"));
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

fn alloc(emu: &mut AndroidEmulator, size: u64) -> u64 {
    emu.cpu_mut()
        .get_data_mut()
        .mem
        .alloc_heap(size)
        .expect("alloc_heap")
}

fn map_rwx_tracked(emu: &mut AndroidEmulator, addr: u64, size: u64, label: &str) {
    let mut mem = std::mem::replace(
        &mut emu.cpu_mut().get_data_mut().mem,
        MemoryManager::new(0, 0),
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

fn emit_asm(emu: &mut AndroidEmulator, addr: u64, src: &str) -> usize {
    let code = assemble(src, addr).expect("good64 assemble");
    emu.cpu_mut().mem_write(addr, &code).expect("write code");
    code.len()
}

fn write_u32(emu: &mut AndroidEmulator, addr: u64, val: u32) {
    emu.cpu_mut()
        .mem_write(addr, &val.to_le_bytes())
        .expect("write_u32");
}

fn read_u32(emu: &AndroidEmulator, addr: u64) -> u32 {
    let b = emu.cpu().mem_read_as_vec(addr, 4).expect("read_u32");
    u32::from_le_bytes(b.try_into().unwrap())
}

fn write_u64(emu: &mut AndroidEmulator, addr: u64, val: u64) {
    emu.cpu_mut()
        .mem_write(addr, &val.to_le_bytes())
        .expect("write_u64");
}

fn read_u64(emu: &AndroidEmulator, addr: u64) -> u64 {
    let b = emu.cpu().mem_read_as_vec(addr, 8).expect("read_u64");
    u64::from_le_bytes(b.try_into().unwrap())
}

// ============================================================================
// Test 1: Cooperative SYS_futex + SYS_sched_yield + SYS_nanosleep
// ============================================================================

#[test]
fn test_cooperative_sys_futex_sched_yield_and_nanosleep() {
    let mut emu = AndroidEmulator::builder().build().unwrap();
    emu.set_execution_limits(5_000_000, 0);

    let p_create = reg_hle(&mut emu, "pthread_create");
    let p_join = reg_hle(&mut emu, "pthread_join");

    let code_base = 0x4200_0000u64;
    map_rwx_tracked(&mut emu, code_base, 0x2000, "[test-futex]");

    // Raw syscall wrappers:
    //   do_futex(x0=uaddr, x1=op, x2=val, x3=timeout_or_val2, x4=uaddr2, x5=val3) -> x0
    //   do_sched_yield() -> x0
    //   do_nanosleep(x0=req, x1=rem) -> x0
    //   do_clock_gettime(x0=clk, x1=ts) -> x0
    let fn_futex = code_base;
    emit_asm(
        &mut emu,
        fn_futex,
        &format!(
            "mov x8, #{SYS_FUTEX}\n\
             svc #0\n\
             ret"
        ),
    );
    let fn_yield = code_base + 0x20;
    emit_asm(
        &mut emu,
        fn_yield,
        &format!(
            "mov x8, #{SYS_SCHED_YIELD}\n\
             svc #0\n\
             ret"
        ),
    );
    let fn_nanosleep = code_base + 0x40;
    emit_asm(
        &mut emu,
        fn_nanosleep,
        &format!(
            "mov x8, #{SYS_NANOSLEEP}\n\
             svc #0\n\
             ret"
        ),
    );
    let fn_clock_gettime = code_base + 0x60;
    emit_asm(
        &mut emu,
        fn_clock_gettime,
        &format!(
            "mov x8, #{SYS_CLOCK_GETTIME}\n\
             svc #0\n\
             ret"
        ),
    );

    const FUTEX_WAIT_PRIV: u64 = 128; // FUTEX_WAIT (0) | FUTEX_PRIVATE_FLAG (128)
    const FUTEX_WAKE_PRIV: u64 = 128 | 1;
    const FUTEX_CMP_REQUEUE_PRIV: u64 = 128 | 4;
    const FUTEX_WAIT_BITSET_PRIV: u64 = 128 | 9;
    const FUTEX_WAKE_BITSET_PRIV: u64 = 128 | 10;
    const EAGAIN_NEG: u64 = (-11i64) as u64;
    const ETIMEDOUT_NEG: u64 = (-110i64) as u64;

    // ---- 1a. -EAGAIN on value mismatch ----
    let mismatch_word = alloc(&mut emu, 4);
    write_u32(&mut emu, mismatch_word, 7);
    let rc_mismatch = emu
        .call_address(fn_futex, &[mismatch_word, FUTEX_WAIT_PRIV, 99, 0, 0, 0])
        .unwrap();
    assert_eq!(
        rc_mismatch, EAGAIN_NEG,
        "FUTEX_WAIT mismatch must return -EAGAIN"
    );

    // ---- 1b. FUTEX_WAIT + FUTEX_WAKE across main & worker + cooperative SYS_sched_yield ----
    // Shared block: +0=futex_word(u32), +4=entered(u32), +8=woken(u32), +16=tid(u64), +24=retval(u64)
    let sb1 = alloc(&mut emu, 64);
    write_u32(&mut emu, sb1, 0);
    write_u32(&mut emu, sb1 + 4, 0);
    write_u32(&mut emu, sb1 + 8, 0);

    // Worker 1 (x0 = sb1):
    //   entered = 1
    //   futex(sb1, FUTEX_WAIT_PRIV, 0, NULL)
    //   woken = 1
    //   return 0xBEEF
    let worker1_pc = code_base + 0x100;
    emit_asm(
        &mut emu,
        worker1_pc,
        &format!(
            "stp x29, x30, [sp, #-32]!\n\
             str x19, [sp, #16]\n\
             mov x19, x0\n\
             mov w1, #1\n\
             str w1, [x19, #4]\n\
             mov x0, x19\n\
             mov x1, #{FUTEX_WAIT_PRIV}\n\
             mov x2, #0\n\
             mov x3, #0\n\
             mov x4, #0\n\
             mov x5, #0\n\
             mov x8, #{SYS_FUTEX}\n\
             svc #0\n\
             cbnz x0, fail1\n\
             mov w1, #1\n\
             str w1, [x19, #8]\n\
             mov x0, #0xBEEF\n\
             b done1\n\
            fail1:\n\
             mov x0, #0xBAD1\n\
            done1:\n\
             ldr x19, [sp, #16]\n\
             ldp x29, x30, [sp], #32\n\
             ret"
        ),
    );

    // Driver 1 (runs inside cooperative scheduler via call_address):
    //   pthread_create(&sb1[16], 0, worker1_pc, sb1)
    //   SYS_sched_yield -> worker1 runs, sets entered=1, blocks in FUTEX_WAIT
    //   verify entered == 1 && woken == 0
    //   futex_word = 1; woken_cnt = FUTEX_WAKE_PRIV(sb1, 1)
    //   pthread_join(tid, &sb1[24])
    //   return woken_cnt
    let driver1_pc = code_base + 0x200;
    emit_asm(
        &mut emu,
        driver1_pc,
        &format!(
            "stp x29, x30, [sp, #-32]!\n\
             stp x19, x20, [sp, #16]\n\
             ldr x19, d1_sb\n\
             add x0, x19, #16\n\
             mov x1, #0\n\
             ldr x2, d1_worker\n\
             mov x3, x19\n\
             ldr x9, d1_create\n\
             blr x9\n\
             mov x8, #{SYS_SCHED_YIELD}\n\
             svc #0\n\
             ldr w10, [x19, #4]\n\
             cmp w10, #1\n\
             b.ne d1_fail\n\
             ldr w11, [x19, #8]\n\
             cbnz w11, d1_fail\n\
             mov w12, #1\n\
             str w12, [x19, #0]\n\
             mov x0, x19\n\
             mov x1, #{FUTEX_WAKE_PRIV}\n\
             mov x2, #1\n\
             mov x3, #0\n\
             mov x4, #0\n\
             mov x5, #0\n\
             mov x8, #{SYS_FUTEX}\n\
             svc #0\n\
             mov x20, x0\n\
             ldr x0, [x19, #16]\n\
             add x1, x19, #24\n\
             ldr x9, d1_join\n\
             blr x9\n\
             mov x0, x20\n\
             b d1_done\n\
            d1_fail:\n\
             mov x0, #0xDEAD\n\
            d1_done:\n\
             ldp x19, x20, [sp, #16]\n\
             ldp x29, x30, [sp], #32\n\
             ret\n\
            d1_sb: .quad {sb1}\n\
            d1_worker: .quad {worker1_pc}\n\
            d1_create: .quad {p_create}\n\
            d1_join: .quad {p_join}"
        ),
    );
    let woke1 = emu.call_address(driver1_pc, &[]).unwrap();
    assert_eq!(woke1, 1, "FUTEX_WAKE should wake exactly 1 worker");
    assert_eq!(read_u32(&emu, sb1 + 4), 1);
    assert_eq!(read_u32(&emu, sb1 + 8), 1);
    assert_eq!(read_u64(&emu, sb1 + 24), 0xBEEF);

    // ---- 1c. FUTEX_WAIT_BITSET / FUTEX_WAKE_BITSET + cooperative SYS_nanosleep + timeout -ETIMEDOUT ----
    // Shared block sb2: +0=futex_word, +4=stage(0->1->2), +8=wrong_wake_cnt, +12=right_wake_cnt, +16=tid, +24=retval, +32=req_ts(16B)
    let sb2 = alloc(&mut emu, 64);
    write_u32(&mut emu, sb2, 0);
    write_u32(&mut emu, sb2 + 4, 0);
    write_u64(&mut emu, sb2 + 32, 0); // tv_sec = 0
    write_u64(&mut emu, sb2 + 40, 5_000_000); // tv_nsec = 5ms

    let worker2_pc = code_base + 0x380;
    emit_asm(
        &mut emu,
        worker2_pc,
        &format!(
            "stp x29, x30, [sp, #-32]!\n\
             str x19, [sp, #16]\n\
             mov x19, x0\n\
             mov w1, #1\n\
             str w1, [x19, #4]\n\
             mov x0, x19\n\
             mov x1, #{FUTEX_WAIT_BITSET_PRIV}\n\
             mov x2, #0\n\
             mov x3, #0\n\
             mov x4, #0\n\
             mov x5, #0x04\n\
             mov x8, #{SYS_FUTEX}\n\
             svc #0\n\
             cbnz x0, w2_fail\n\
             mov w1, #2\n\
             str w1, [x19, #4]\n\
             mov x0, #0x2222\n\
             b w2_done\n\
            w2_fail:\n\
             mov x0, #0xBAD2\n\
            w2_done:\n\
             ldr x19, [sp, #16]\n\
             ldp x29, x30, [sp], #32\n\
             ret"
        ),
    );

    let driver2_pc = code_base + 0x480;
    emit_asm(
        &mut emu,
        driver2_pc,
        &format!(
            "stp x29, x30, [sp, #-32]!\n\
             stp x19, x20, [sp, #16]\n\
             ldr x19, d2_sb\n\
             add x0, x19, #16\n\
             mov x1, #0\n\
             ldr x2, d2_worker\n\
             mov x3, x19\n\
             ldr x9, d2_create\n\
             blr x9\n\
             // Cooperative nanosleep(5ms) yields to worker2 so it enters FUTEX_WAIT_BITSET(0x04)\n\
             add x0, x19, #32\n\
             mov x1, #0\n\
             mov x8, #{SYS_NANOSLEEP}\n\
             svc #0\n\
             ldr w10, [x19, #4]\n\
             cmp w10, #1\n\
             b.ne d2_fail\n\
             // Non-matching bitset (0x01) must wake 0\n\
             mov x0, x19\n\
             mov x1, #{FUTEX_WAKE_BITSET_PRIV}\n\
             mov x2, #1\n\
             mov x3, #0\n\
             mov x4, #0\n\
             mov x5, #0x01\n\
             mov x8, #{SYS_FUTEX}\n\
             svc #0\n\
             str w0, [x19, #8]\n\
             mov x8, #{SYS_SCHED_YIELD}\n\
             svc #0\n\
             ldr w10, [x19, #4]\n\
             cmp w10, #1\n\
             b.ne d2_fail\n\
             // Matching bitset (0x04) must wake 1\n\
             mov x0, x19\n\
             mov x1, #{FUTEX_WAKE_BITSET_PRIV}\n\
             mov x2, #1\n\
             mov x3, #0\n\
             mov x4, #0\n\
             mov x5, #0x04\n\
             mov x8, #{SYS_FUTEX}\n\
             svc #0\n\
             str w0, [x19, #12]\n\
             ldr x0, [x19, #16]\n\
             add x1, x19, #24\n\
             ldr x9, d2_join\n\
             blr x9\n\
             mov x0, #0\n\
             b d2_done\n\
            d2_fail:\n\
             mov x0, #0xDEAD\n\
            d2_done:\n\
             ldp x19, x20, [sp, #16]\n\
             ldp x29, x30, [sp], #32\n\
             ret\n\
            d2_sb: .quad {sb2}\n\
            d2_worker: .quad {worker2_pc}\n\
            d2_create: .quad {p_create}\n\
            d2_join: .quad {p_join}"
        ),
    );
    assert_eq!(emu.call_address(driver2_pc, &[]).unwrap(), 0);
    assert_eq!(
        read_u32(&emu, sb2 + 8),
        0,
        "non-matching bitset must wake 0"
    );
    assert_eq!(read_u32(&emu, sb2 + 12), 1, "matching bitset must wake 1");
    assert_eq!(read_u32(&emu, sb2 + 4), 2);
    assert_eq!(read_u64(&emu, sb2 + 24), 0x2222);

    // Timeout on FUTEX_WAIT_BITSET (absolute CLOCK_MONOTONIC deadline = now + 2s) -> -ETIMEDOUT (-110)
    let ts_to = alloc(&mut emu, 16);
    let f_to = alloc(&mut emu, 4);
    write_u32(&mut emu, f_to, 0);
    assert_eq!(emu.call_address(fn_clock_gettime, &[1, ts_to]).unwrap(), 0);
    let now_sec = read_u64(&emu, ts_to);
    write_u64(&mut emu, ts_to, now_sec + 2);
    write_u64(&mut emu, ts_to + 8, 0);
    let rc_to = emu
        .call_address(fn_futex, &[f_to, FUTEX_WAIT_BITSET_PRIV, 0, ts_to, 0, 0xFF])
        .unwrap();
    assert_eq!(
        rc_to, ETIMEDOUT_NEG,
        "unsignaled FUTEX_WAIT_BITSET must return -ETIMEDOUT (-110)"
    );

    // Also sanity-check direct single-thread SYS_nanosleep + SYS_sched_yield wrappers return 0
    let ts_single = alloc(&mut emu, 16);
    write_u64(&mut emu, ts_single, 0);
    write_u64(&mut emu, ts_single + 8, 1_000_000);
    assert_eq!(emu.call_address(fn_nanosleep, &[ts_single, 0]).unwrap(), 0);
    assert_eq!(emu.call_address(fn_yield, &[]).unwrap(), 0);

    // ---- 1d. FUTEX_CMP_REQUEUE moving waiter from uaddr1 to uaddr2 ----
    // sb3: +0=uaddr1(u32=10), +4=uaddr2(u32=0), +8=entered, +12=done,
    //      +16=tid, +24=retval, +32=mismatch_rc(u64), +40=requeue_rc(u64), +48=wake1_rc(u64), +56=wake2_rc(u64)
    let sb3 = alloc(&mut emu, 64);
    write_u32(&mut emu, sb3, 10);
    write_u32(&mut emu, sb3 + 4, 0);
    write_u32(&mut emu, sb3 + 8, 0);
    write_u32(&mut emu, sb3 + 12, 0);

    let worker3_pc = code_base + 0x700;
    emit_asm(
        &mut emu,
        worker3_pc,
        &format!(
            "stp x29, x30, [sp, #-32]!\n\
             str x19, [sp, #16]\n\
             mov x19, x0\n\
             mov w1, #1\n\
             str w1, [x19, #8]\n\
             mov x0, x19\n\
             mov x1, #{FUTEX_WAIT_PRIV}\n\
             mov x2, #10\n\
             mov x3, #0\n\
             mov x4, #0\n\
             mov x5, #0\n\
             mov x8, #{SYS_FUTEX}\n\
             svc #0\n\
             cbnz x0, w3_fail\n\
             mov w1, #1\n\
             str w1, [x19, #12]\n\
             mov x0, #0x3333\n\
             b w3_done\n\
            w3_fail:\n\
             mov x0, #0xBAD3\n\
            w3_done:\n\
             ldr x19, [sp, #16]\n\
             ldp x29, x30, [sp], #32\n\
             ret"
        ),
    );

    let driver3_pc = code_base + 0x800;
    emit_asm(
        &mut emu,
        driver3_pc,
        &format!(
            "stp x29, x30, [sp, #-32]!\n\
             stp x19, x20, [sp, #16]\n\
             ldr x19, d3_sb\n\
             add x0, x19, #16\n\
             mov x1, #0\n\
             ldr x2, d3_worker\n\
             mov x3, x19\n\
             ldr x9, d3_create\n\
             blr x9\n\
             mov x8, #{SYS_SCHED_YIELD}\n\
             svc #0\n\
             ldr w10, [x19, #8]\n\
             cmp w10, #1\n\
             b.ne d3_fail\n\
             // Mismatched val3=999 must fail with -EAGAIN (-11)\n\
             mov x0, x19\n\
             mov x1, #{FUTEX_CMP_REQUEUE_PRIV}\n\
             mov x2, #0\n\
             mov x3, #1\n\
             add x4, x19, #4\n\
             mov x5, #999\n\
             mov x8, #{SYS_FUTEX}\n\
             svc #0\n\
             str x0, [x19, #32]\n\
             // Matching val3=10 requeues 1 waiter from uaddr1 to uaddr2\n\
             mov x0, x19\n\
             mov x1, #{FUTEX_CMP_REQUEUE_PRIV}\n\
             mov x2, #0\n\
             mov x3, #1\n\
             add x4, x19, #4\n\
             mov x5, #10\n\
             mov x8, #{SYS_FUTEX}\n\
             svc #0\n\
             str x0, [x19, #40]\n\
             // Wake on uaddr1 must now wake 0\n\
             mov x0, x19\n\
             mov x1, #{FUTEX_WAKE_PRIV}\n\
             mov x2, #1\n\
             mov x3, #0\n\
             mov x4, #0\n\
             mov x5, #0\n\
             mov x8, #{SYS_FUTEX}\n\
             svc #0\n\
             str x0, [x19, #48]\n\
             // Wake on uaddr2 must wake the requeued worker\n\
             add x0, x19, #4\n\
             mov x1, #{FUTEX_WAKE_PRIV}\n\
             mov x2, #1\n\
             mov x3, #0\n\
             mov x4, #0\n\
             mov x5, #0\n\
             mov x8, #{SYS_FUTEX}\n\
             svc #0\n\
             str x0, [x19, #56]\n\
             ldr x0, [x19, #16]\n\
             add x1, x19, #24\n\
             ldr x9, d3_join\n\
             blr x9\n\
             mov x0, #0\n\
             b d3_done\n\
            d3_fail:\n\
             mov x0, #0xDEAD\n\
            d3_done:\n\
             ldp x19, x20, [sp, #16]\n\
             ldp x29, x30, [sp], #32\n\
             ret\n\
            d3_sb: .quad {sb3}\n\
            d3_worker: .quad {worker3_pc}\n\
            d3_create: .quad {p_create}\n\
            d3_join: .quad {p_join}"
        ),
    );
    assert_eq!(emu.call_address(driver3_pc, &[]).unwrap(), 0);
    assert_eq!(read_u64(&emu, sb3 + 32), EAGAIN_NEG);
    assert_eq!(read_u64(&emu, sb3 + 40), 1);
    assert_eq!(read_u64(&emu, sb3 + 48), 0);
    assert_eq!(read_u64(&emu, sb3 + 56), 1);
    assert_eq!(read_u32(&emu, sb3 + 12), 1);
    assert_eq!(read_u64(&emu, sb3 + 24), 0x3333);
}

// ============================================================================
// Test 2: POSIX sync primitives & pthread_key destructors
// ============================================================================

#[test]
fn test_posix_sync_primitives_and_pthread_key_destructors() {
    let mut emu = AndroidEmulator::builder().build().unwrap();
    emu.set_execution_limits(8_000_000, 0);

    let p_create = reg_hle(&mut emu, "pthread_create");
    let p_join = reg_hle(&mut emu, "pthread_join");
    let p_yield = reg_hle(&mut emu, "sched_yield");
    let p_errno = reg_hle(&mut emu, "__errno");
    let p_clock = reg_hle(&mut emu, "clock_gettime");

    let p_mattr_init = reg_hle(&mut emu, "pthread_mutexattr_init");
    let p_mattr_settype = reg_hle(&mut emu, "pthread_mutexattr_settype");
    let p_mattr_destroy = reg_hle(&mut emu, "pthread_mutexattr_destroy");
    let p_mutex_init = reg_hle(&mut emu, "pthread_mutex_init");
    let p_mutex_lock = reg_hle(&mut emu, "pthread_mutex_lock");
    let p_mutex_trylock = reg_hle(&mut emu, "pthread_mutex_trylock");
    let p_mutex_unlock = reg_hle(&mut emu, "pthread_mutex_unlock");

    let p_rw_init = reg_hle(&mut emu, "pthread_rwlock_init");
    let p_rw_rdlock = reg_hle(&mut emu, "pthread_rwlock_rdlock");
    let p_rw_tryrdlock = reg_hle(&mut emu, "pthread_rwlock_tryrdlock");
    let p_rw_wrlock = reg_hle(&mut emu, "pthread_rwlock_wrlock");
    let p_rw_trywrlock = reg_hle(&mut emu, "pthread_rwlock_trywrlock");
    let p_rw_unlock = reg_hle(&mut emu, "pthread_rwlock_unlock");

    let p_sem_init = reg_hle(&mut emu, "sem_init");
    let p_sem_wait = reg_hle(&mut emu, "sem_wait");
    let p_sem_trywait = reg_hle(&mut emu, "sem_trywait");
    let p_sem_timedwait = reg_hle(&mut emu, "sem_timedwait");
    let p_sem_post = reg_hle(&mut emu, "sem_post");
    let p_sem_getvalue = reg_hle(&mut emu, "sem_getvalue");

    let p_bar_init = reg_hle(&mut emu, "pthread_barrier_init");
    let p_bar_wait = reg_hle(&mut emu, "pthread_barrier_wait");

    let p_key_create = reg_hle(&mut emu, "pthread_key_create");
    let p_setspec = reg_hle(&mut emu, "pthread_setspecific");
    let p_pthread_exit = reg_hle(&mut emu, "pthread_exit");

    let code_base = 0x4300_0000u64;
    map_rwx_tracked(&mut emu, code_base, 0x3000, "[test-posix-sync]");

    // ---- 2a. RECURSIVE & ERRORCHECK mutexes ----
    let mattr = alloc(&mut emu, 16);
    let rec_mtx = alloc(&mut emu, 64);
    assert_eq!(emu.call_address(p_mattr_init, &[mattr]).unwrap(), 0);
    assert_eq!(
        emu.call_address(p_mattr_settype, &[mattr, PTHREAD_MUTEX_RECURSIVE as u64])
            .unwrap(),
        0
    );
    assert_eq!(
        emu.call_address(p_mutex_init, &[rec_mtx, mattr]).unwrap(),
        0
    );
    assert_eq!(emu.call_address(p_mutex_lock, &[rec_mtx]).unwrap(), 0);
    assert_eq!(emu.call_address(p_mutex_lock, &[rec_mtx]).unwrap(), 0);

    // Worker attempting trylock on rec_mtx -> EBUSY while main holds recursion depth 2 or 1
    let trylock_worker_pc = code_base;
    emit_asm(
        &mut emu,
        trylock_worker_pc,
        &format!(
            "stp x29, x30, [sp, #-16]!\n\
             ldr x9, tl_fn\n\
             blr x9\n\
             ldp x29, x30, [sp], #16\n\
             ret\n\
            tl_fn: .quad {p_mutex_trylock}"
        ),
    );
    let tid_slot = alloc(&mut emu, 8);
    let ret_slot = alloc(&mut emu, 8);
    // Depth 2 -> worker gets EBUSY
    assert_eq!(
        emu.call_address(p_create, &[tid_slot, 0, trylock_worker_pc, rec_mtx])
            .unwrap(),
        0
    );
    let wtid = read_u64(&emu, tid_slot);
    assert_eq!(emu.call_address(p_join, &[wtid, ret_slot]).unwrap(), 0);
    assert_eq!(read_u64(&emu, ret_slot), PTHREAD_EBUSY);
    // Unlock once (depth 1) -> worker STILL gets EBUSY
    assert_eq!(emu.call_address(p_mutex_unlock, &[rec_mtx]).unwrap(), 0);
    assert_eq!(
        emu.call_address(p_create, &[tid_slot, 0, trylock_worker_pc, rec_mtx])
            .unwrap(),
        0
    );
    let wtid = read_u64(&emu, tid_slot);
    assert_eq!(emu.call_address(p_join, &[wtid, ret_slot]).unwrap(), 0);
    assert_eq!(read_u64(&emu, ret_slot), PTHREAD_EBUSY);
    // Unlock second time (depth 0) -> worker acquires (0) and unlocks on exit
    assert_eq!(emu.call_address(p_mutex_unlock, &[rec_mtx]).unwrap(), 0);
    assert_eq!(
        emu.call_address(p_create, &[tid_slot, 0, trylock_worker_pc, rec_mtx])
            .unwrap(),
        0
    );
    let wtid = read_u64(&emu, tid_slot);
    assert_eq!(emu.call_address(p_join, &[wtid, ret_slot]).unwrap(), 0);
    assert_eq!(read_u64(&emu, ret_slot), 0);

    // ERRORCHECK mutex: self-relock -> EDEADLK (35); unlock by non-owner -> EPERM (1)
    let err_mtx = alloc(&mut emu, 64);
    assert_eq!(
        emu.call_address(p_mattr_settype, &[mattr, PTHREAD_MUTEX_ERRORCHECK as u64])
            .unwrap(),
        0
    );
    assert_eq!(
        emu.call_address(p_mutex_init, &[err_mtx, mattr]).unwrap(),
        0
    );
    assert_eq!(emu.call_address(p_mattr_destroy, &[mattr]).unwrap(), 0);
    assert_eq!(emu.call_address(p_mutex_lock, &[err_mtx]).unwrap(), 0);
    assert_eq!(
        emu.call_address(p_mutex_lock, &[err_mtx]).unwrap(),
        PTHREAD_EDEADLK,
        "ERRORCHECK self-relock must return EDEADLK (35)"
    );

    let unlock_worker_pc = code_base + 0x40;
    emit_asm(
        &mut emu,
        unlock_worker_pc,
        &format!(
            "stp x29, x30, [sp, #-16]!\n\
             ldr x9, ul_fn\n\
             blr x9\n\
             ldp x29, x30, [sp], #16\n\
             ret\n\
            ul_fn: .quad {p_mutex_unlock}"
        ),
    );
    assert_eq!(
        emu.call_address(p_create, &[tid_slot, 0, unlock_worker_pc, err_mtx])
            .unwrap(),
        0
    );
    let wtid = read_u64(&emu, tid_slot);
    assert_eq!(emu.call_address(p_join, &[wtid, ret_slot]).unwrap(), 0);
    assert_eq!(
        read_u64(&emu, ret_slot),
        PTHREAD_EPERM,
        "ERRORCHECK unlock by non-owner must return EPERM (1)"
    );
    assert_eq!(emu.call_address(p_mutex_unlock, &[err_mtx]).unwrap(), 0);
    assert_eq!(
        emu.call_address(p_mutex_unlock, &[err_mtx]).unwrap(),
        PTHREAD_EPERM,
        "ERRORCHECK double unlock must return EPERM (1)"
    );

    // ---- 2b. pthread_rwlock: multiple readers + writer blocking + tryrdlock/trywrlock EBUSY ----
    // rw_sb: +0=rwlock(64B), +64=reader_ok(u32), +68=trywrlock_rc(u32), +72=writer_acquired(u32),
    //        +76=tryrdlock_rc(u32), +80=tid_r(u64), +88=tid_w(u64), +96=tid_r2(u64)
    let rw_sb = alloc(&mut emu, 128);
    assert_eq!(emu.call_address(p_rw_init, &[rw_sb, 0]).unwrap(), 0);

    // Reader 1: tryrdlock (must succeed while main holds rdlock), reader_ok=1, yield, unlock
    let rw_reader_pc = code_base + 0x100;
    emit_asm(
        &mut emu,
        rw_reader_pc,
        &format!(
            "stp x29, x30, [sp, #-32]!\n\
             str x19, [sp, #16]\n\
             mov x19, x0\n\
             mov x0, x19\n\
             ldr x9, rwr_tryrd\n\
             blr x9\n\
             cbnz x0, rwr_done\n\
             mov w1, #1\n\
             str w1, [x19, #64]\n\
             ldr x9, rwr_yield\n\
             blr x9\n\
             mov x0, x19\n\
             ldr x9, rwr_unlock\n\
             blr x9\n\
             mov x0, #0\n\
            rwr_done:\n\
             ldr x19, [sp, #16]\n\
             ldp x29, x30, [sp], #32\n\
             ret\n\
            rwr_tryrd: .quad {p_rw_tryrdlock}\n\
            rwr_yield: .quad {p_yield}\n\
            rwr_unlock: .quad {p_rw_unlock}"
        ),
    );

    // Writer: trywrlock (must get EBUSY while readers hold lock) -> store rc -> blocking wrlock -> writer_acquired=1 -> unlock
    let rw_writer_pc = code_base + 0x200;
    emit_asm(
        &mut emu,
        rw_writer_pc,
        &format!(
            "stp x29, x30, [sp, #-32]!\n\
             str x19, [sp, #16]\n\
             mov x19, x0\n\
             mov x0, x19\n\
             ldr x9, rww_trywr\n\
             blr x9\n\
             str w0, [x19, #68]\n\
             mov x0, x19\n\
             ldr x9, rww_wrlock\n\
             blr x9\n\
             mov w1, #1\n\
             str w1, [x19, #72]\n\
             mov x0, x19\n\
             ldr x9, rww_unlock\n\
             blr x9\n\
             mov x0, #0\n\
             ldr x19, [sp, #16]\n\
             ldp x29, x30, [sp], #32\n\
             ret\n\
            rww_trywr: .quad {p_rw_trywrlock}\n\
            rww_wrlock: .quad {p_rw_wrlock}\n\
            rww_unlock: .quad {p_rw_unlock}"
        ),
    );

    // Reader 2 (called while main holds wrlock): tryrdlock -> store rc at +76
    let rw_tryrd_pc = code_base + 0x300;
    emit_asm(
        &mut emu,
        rw_tryrd_pc,
        &format!(
            "stp x29, x30, [sp, #-32]!\n\
             str x19, [sp, #16]\n\
             mov x19, x0\n\
             mov x0, x19\n\
             ldr x9, rw2_tryrd\n\
             blr x9\n\
             str w0, [x19, #76]\n\
             ldr x19, [sp, #16]\n\
             ldp x29, x30, [sp], #32\n\
             ret\n\
            rw2_tryrd: .quad {p_rw_tryrdlock}"
        ),
    );

    let rw_driver_pc = code_base + 0x380;
    emit_asm(
        &mut emu,
        rw_driver_pc,
        &format!(
            "stp x29, x30, [sp, #-32]!\n\
             str x19, [sp, #16]\n\
             ldr x19, rwd_sb\n\
             // Main acquires rdlock\n\
             mov x0, x19\n\
             ldr x9, rwd_rdlock\n\
             blr x9\n\
             // Spawn second reader + writer\n\
             add x0, x19, #80\n\
             mov x1, #0\n\
             ldr x2, rwd_reader\n\
             mov x3, x19\n\
             ldr x9, rwd_create\n\
             blr x9\n\
             add x0, x19, #88\n\
             mov x1, #0\n\
             ldr x2, rwd_writer\n\
             mov x3, x19\n\
             ldr x9, rwd_create\n\
             blr x9\n\
             // Yield twice so reader runs & finishes while writer blocks on wrlock\n\
             ldr x9, rwd_yield\n\
             blr x9\n\
             ldr x9, rwd_yield\n\
             blr x9\n\
             // Writer MUST still be blocked while main holds rdlock\n\
             ldr w10, [x19, #72]\n\
             cbnz w10, rwd_fail\n\
             // Join reader (already finished)\n\
             ldr x0, [x19, #80]\n\
             mov x1, #0\n\
             ldr x9, rwd_join\n\
             blr x9\n\
             // Unlock main rdlock -> unblocks writer\n\
             mov x0, x19\n\
             ldr x9, rwd_unlock\n\
             blr x9\n\
             ldr x0, [x19, #88]\n\
             mov x1, #0\n\
             ldr x9, rwd_join\n\
             blr x9\n\
             // Now main acquires wrlock and spawns reader2 to check tryrdlock == EBUSY\n\
             mov x0, x19\n\
             ldr x9, rwd_wrlock\n\
             blr x9\n\
             add x0, x19, #96\n\
             mov x1, #0\n\
             ldr x2, rwd_r2\n\
             mov x3, x19\n\
             ldr x9, rwd_create\n\
             blr x9\n\
             ldr x0, [x19, #96]\n\
             mov x1, #0\n\
             ldr x9, rwd_join\n\
             blr x9\n\
             mov x0, x19\n\
             ldr x9, rwd_unlock\n\
             blr x9\n\
             mov x0, #0\n\
             b rwd_done\n\
            rwd_fail:\n\
             mov x0, #0xDEAD\n\
            rwd_done:\n\
             ldr x19, [sp, #16]\n\
             ldp x29, x30, [sp], #32\n\
             ret\n\
            rwd_sb: .quad {rw_sb}\n\
            rwd_rdlock: .quad {p_rw_rdlock}\n\
            rwd_wrlock: .quad {p_rw_wrlock}\n\
            rwd_unlock: .quad {p_rw_unlock}\n\
            rwd_create: .quad {p_create}\n\
            rwd_join: .quad {p_join}\n\
            rwd_yield: .quad {p_yield}\n\
            rwd_reader: .quad {rw_reader_pc}\n\
            rwd_writer: .quad {rw_writer_pc}\n\
            rwd_r2: .quad {rw_tryrd_pc}"
        ),
    );
    assert_eq!(emu.call_address(rw_driver_pc, &[]).unwrap(), 0);
    assert_eq!(
        read_u32(&emu, rw_sb + 64),
        1,
        "concurrent reader must succeed"
    );
    assert_eq!(
        read_u32(&emu, rw_sb + 68) as u64,
        PTHREAD_EBUSY,
        "trywrlock under rdlock must return EBUSY"
    );
    assert_eq!(
        read_u32(&emu, rw_sb + 72),
        1,
        "writer must acquire after all readers unlock"
    );
    assert_eq!(
        read_u32(&emu, rw_sb + 76) as u64,
        PTHREAD_EBUSY,
        "tryrdlock under wrlock must return EBUSY"
    );

    // ---- 2c. POSIX semaphore (sem_init/getvalue/trywait/timedwait/wait/post) ----
    let sem = alloc(&mut emu, 32);
    let sval = alloc(&mut emu, 4);
    let ts_sem = alloc(&mut emu, 16);
    assert_eq!(emu.call_address(p_sem_init, &[sem, 0, 1]).unwrap(), 0);
    assert_eq!(emu.call_address(p_sem_getvalue, &[sem, sval]).unwrap(), 0);
    assert_eq!(read_u32(&emu, sval), 1);
    assert_eq!(emu.call_address(p_sem_trywait, &[sem]).unwrap(), 0);
    assert_eq!(emu.call_address(p_sem_getvalue, &[sem, sval]).unwrap(), 0);
    assert_eq!(read_u32(&emu, sval), 0);

    // sem_trywait on 0 -> -1 and errno == EAGAIN (11)
    assert_eq!(
        emu.call_address(p_sem_trywait, &[sem]).unwrap(),
        (-1i64) as u64
    );
    let errno_ptr = emu.call_address(p_errno, &[]).unwrap();
    assert_eq!(
        read_u32(&emu, errno_ptr),
        11,
        "sem_trywait must set errno=EAGAIN"
    );

    // sem_timedwait on 0 with unsignaled deadline -> -1 and errno == ETIMEDOUT (110)
    assert_eq!(emu.call_address(p_clock, &[0, ts_sem]).unwrap(), 0);
    let cur_sec = read_u64(&emu, ts_sem);
    write_u64(&mut emu, ts_sem, cur_sec + 2);
    write_u64(&mut emu, ts_sem + 8, 0);
    assert_eq!(
        emu.call_address(p_sem_timedwait, &[sem, ts_sem]).unwrap(),
        (-1i64) as u64
    );
    assert_eq!(
        read_u32(&emu, errno_ptr),
        110,
        "sem_timedwait must set errno=ETIMEDOUT"
    );

    // Blocking sem_wait woken by sem_post
    let sem_done = alloc(&mut emu, 8);
    write_u32(&mut emu, sem_done, 0);
    let sem_worker_pc = code_base + 0x600;
    emit_asm(
        &mut emu,
        sem_worker_pc,
        &format!(
            "stp x29, x30, [sp, #-16]!\n\
             ldr x9, sw_wait\n\
             blr x9\n\
             ldr x10, sw_done_ptr\n\
             mov w1, #1\n\
             str w1, [x10]\n\
             mov x0, #0x5555\n\
             ldp x29, x30, [sp], #16\n\
             ret\n\
            sw_wait: .quad {p_sem_wait}\n\
            sw_done_ptr: .quad {sem_done}"
        ),
    );
    let sem_driver_pc = code_base + 0x680;
    emit_asm(
        &mut emu,
        sem_driver_pc,
        &format!(
            "stp x29, x30, [sp, #-16]!\n\
             ldr x0, sd_tid\n\
             mov x1, #0\n\
             ldr x2, sd_worker\n\
             ldr x3, sd_sem\n\
             ldr x9, sd_create\n\
             blr x9\n\
             ldr x9, sd_yield\n\
             blr x9\n\
             // Worker must still be blocked on sem_wait\n\
             ldr x10, sd_done\n\
             ldr w11, [x10]\n\
             cbnz w11, sd_fail\n\
             ldr x0, sd_sem\n\
             ldr x9, sd_post\n\
             blr x9\n\
             ldr x10, sd_tid\n\
             ldr x0, [x10]\n\
             ldr x1, sd_ret\n\
             ldr x9, sd_join\n\
             blr x9\n\
             mov x0, #0\n\
             b sd_end\n\
            sd_fail:\n\
             mov x0, #0xDEAD\n\
            sd_end:\n\
             ldp x29, x30, [sp], #16\n\
             ret\n\
            sd_tid: .quad {tid_slot}\n\
            sd_ret: .quad {ret_slot}\n\
            sd_sem: .quad {sem}\n\
            sd_done: .quad {sem_done}\n\
            sd_worker: .quad {sem_worker_pc}\n\
            sd_create: .quad {p_create}\n\
            sd_yield: .quad {p_yield}\n\
            sd_post: .quad {p_sem_post}\n\
            sd_join: .quad {p_join}"
        ),
    );
    assert_eq!(emu.call_address(sem_driver_pc, &[]).unwrap(), 0);
    assert_eq!(read_u32(&emu, sem_done), 1);
    assert_eq!(read_u64(&emu, ret_slot), 0x5555);
    assert_eq!(emu.call_address(p_sem_getvalue, &[sem, sval]).unwrap(), 0);
    assert_eq!(read_u32(&emu, sval), 0);

    // ---- 2d. Reusable pthread_barrier across 3 threads × 2 generations ----
    // bar_sb: +0=barrier(64B), +64=gen0_rc[3] (3×u64), +88=gen1_rc[3] (3×u64), +112=tid1, +120=tid2
    let bar_sb = alloc(&mut emu, 144);
    assert_eq!(emu.call_address(p_bar_init, &[bar_sb, 0, 3]).unwrap(), 0);

    // Barrier worker (x0 = thread_index 1 or 2): waits gen0, stores rc at +64+idx*8, waits gen1, stores rc at +88+idx*8
    let bar_worker_pc = code_base + 0x800;
    emit_asm(
        &mut emu,
        bar_worker_pc,
        &format!(
            "stp x29, x30, [sp, #-32]!\n\
             stp x19, x20, [sp, #16]\n\
             mov x19, x0\n\
             ldr x20, bw_sb\n\
             mov x0, x20\n\
             ldr x9, bw_wait\n\
             blr x9\n\
             add x10, x20, #64\n\
             str x0, [x10, x19, lsl #3]\n\
             mov x0, x20\n\
             ldr x9, bw_wait\n\
             blr x9\n\
             add x10, x20, #88\n\
             str x0, [x10, x19, lsl #3]\n\
             mov x0, #0\n\
             ldp x19, x20, [sp, #16]\n\
             ldp x29, x30, [sp], #32\n\
             ret\n\
            bw_sb: .quad {bar_sb}\n\
            bw_wait: .quad {p_bar_wait}"
        ),
    );

    let bar_driver_pc = code_base + 0x900;
    emit_asm(
        &mut emu,
        bar_driver_pc,
        &format!(
            "stp x29, x30, [sp, #-32]!\n\
             str x19, [sp, #16]\n\
             ldr x19, bd_sb\n\
             // Spawn worker idx=1 and idx=2\n\
             add x0, x19, #112\n\
             mov x1, #0\n\
             ldr x2, bd_worker\n\
             mov x3, #1\n\
             ldr x9, bd_create\n\
             blr x9\n\
             add x0, x19, #120\n\
             mov x1, #0\n\
             ldr x2, bd_worker\n\
             mov x3, #2\n\
             ldr x9, bd_create\n\
             blr x9\n\
             // Main (idx=0) enters gen 0\n\
             mov x0, x19\n\
             ldr x9, bd_wait\n\
             blr x9\n\
             str x0, [x19, #64]\n\
             // Main (idx=0) enters gen 1\n\
             mov x0, x19\n\
             ldr x9, bd_wait\n\
             blr x9\n\
             str x0, [x19, #88]\n\
             // Join both workers\n\
             ldr x0, [x19, #112]\n\
             mov x1, #0\n\
             ldr x9, bd_join\n\
             blr x9\n\
             ldr x0, [x19, #120]\n\
             mov x1, #0\n\
             ldr x9, bd_join\n\
             blr x9\n\
             mov x0, #0\n\
             ldr x19, [sp, #16]\n\
             ldp x29, x30, [sp], #32\n\
             ret\n\
            bd_sb: .quad {bar_sb}\n\
            bd_worker: .quad {bar_worker_pc}\n\
            bd_create: .quad {p_create}\n\
            bd_wait: .quad {p_bar_wait}\n\
            bd_join: .quad {p_join}"
        ),
    );
    assert_eq!(emu.call_address(bar_driver_pc, &[]).unwrap(), 0);
    for (gen_idx, base_off) in [(0usize, 64u64), (1usize, 88u64)] {
        let rcs = [
            read_u64(&emu, bar_sb + base_off),
            read_u64(&emu, bar_sb + base_off + 8),
            read_u64(&emu, bar_sb + base_off + 16),
        ];
        let serial_cnt = rcs
            .iter()
            .filter(|&&r| r == PTHREAD_BARRIER_SERIAL_THREAD)
            .count();
        let zero_cnt = rcs.iter().filter(|&&r| r == 0).count();
        assert_eq!(
            (serial_cnt, zero_cnt),
            (1, 2),
            "barrier gen {gen_idx} must produce exactly 1 SERIAL_THREAD and 2 zeros, got {rcs:?}"
        );
    }

    // ---- 2e. pthread_key_create + destructor on worker exit (normal return & pthread_exit) ----
    // dtor_log: +0=count(u64), +8=arg0(u64), +16=arg1(u64), +24=sentinel(u64)
    let dtor_log = alloc(&mut emu, 64);
    for off in [0u64, 8, 16, 24] {
        write_u64(&mut emu, dtor_log + off, 0);
    }
    let key_ptr = alloc(&mut emu, 4);

    // Guest ARM64 destructor(void *val): records val into dtor_log[8 + count*8], increments count, writes sentinel
    let dtor_pc = code_base + 0xB00;
    emit_asm(
        &mut emu,
        dtor_pc,
        &format!(
            "ldr x9, dt_log\n\
             ldr x10, [x9, #0]\n\
             add x11, x9, #8\n\
             str x0, [x11, x10, lsl #3]\n\
             add x10, x10, #1\n\
             str x10, [x9, #0]\n\
             ldr x12, dt_sentinel\n\
             str x12, [x9, #24]\n\
             mov x0, #0x9999\n\
             ret\n\
            dt_log: .quad {dtor_log}\n\
            dt_sentinel: .quad 0xD702CAFE12345678"
        ),
    );
    assert_eq!(
        emu.call_address(p_key_create, &[key_ptr, dtor_pc]).unwrap(),
        0
    );
    let key = read_u32(&emu, key_ptr) as u64;

    // Worker A: pthread_setspecific(key, 0xCAFE_BABE_1111_2222); return 0x7777_8888
    let tls_worker_ret_pc = code_base + 0xB80;
    emit_asm(
        &mut emu,
        tls_worker_ret_pc,
        &format!(
            "stp x29, x30, [sp, #-16]!\n\
             mov x0, #{key}\n\
             ldr x1, tw1_val\n\
             ldr x9, tw1_set\n\
             blr x9\n\
             ldr x0, tw1_ret\n\
             ldp x29, x30, [sp], #16\n\
             ret\n\
            tw1_val: .quad 0xCAFEBABE11112222\n\
            tw1_ret: .quad 0x0000000077778888\n\
            tw1_set: .quad {p_setspec}"
        ),
    );
    // Worker B: pthread_setspecific(key, 0xFEED_FACE_3333_4444); pthread_exit(0x9999_AAAA)
    let tls_worker_exit_pc = code_base + 0xC00;
    emit_asm(
        &mut emu,
        tls_worker_exit_pc,
        &format!(
            "stp x29, x30, [sp, #-16]!\n\
             mov x0, #{key}\n\
             ldr x1, tw2_val\n\
             ldr x9, tw2_set\n\
             blr x9\n\
             ldr x0, tw2_ret\n\
             ldr x9, tw2_exit\n\
             blr x9\n\
             ldp x29, x30, [sp], #16\n\
             ret\n\
            tw2_val: .quad 0xFEEDFACE33334444\n\
            tw2_ret: .quad 0x000000009999AAAA\n\
            tw2_set: .quad {p_setspec}\n\
            tw2_exit: .quad {p_pthread_exit}"
        ),
    );

    assert_eq!(
        emu.call_address(p_create, &[tid_slot, 0, tls_worker_ret_pc, 0])
            .unwrap(),
        0
    );
    let tid_a = read_u64(&emu, tid_slot);
    assert_eq!(emu.call_address(p_join, &[tid_a, ret_slot]).unwrap(), 0);
    assert_eq!(
        read_u64(&emu, ret_slot),
        0x7777_8888,
        "pthread_join must receive original worker return value despite destructor running"
    );

    assert_eq!(
        emu.call_address(p_create, &[tid_slot, 0, tls_worker_exit_pc, 0])
            .unwrap(),
        0
    );
    let tid_b = read_u64(&emu, tid_slot);
    assert_eq!(emu.call_address(p_join, &[tid_b, ret_slot]).unwrap(), 0);
    assert_eq!(
        read_u64(&emu, ret_slot),
        0x9999_AAAA,
        "pthread_join must receive original pthread_exit value despite destructor running"
    );

    assert_eq!(
        read_u64(&emu, dtor_log),
        2,
        "destructor must run for both workers"
    );
    assert_eq!(read_u64(&emu, dtor_log + 8), 0xCAFE_BABE_1111_2222);
    assert_eq!(read_u64(&emu, dtor_log + 16), 0xFEED_FACE_3333_4444);
    assert_eq!(read_u64(&emu, dtor_log + 24), 0xD702_CAFE_1234_5678);
}

// ============================================================================
// Test 3: .rtape v3 ThreadManager persistence & cross-backend relay
// ============================================================================

fn run_rtape_v3_thread_relay_case(source_backend: BackendKind, target_backend: BackendKind) {
    let dir = TempDir::new("rtape_v3_threads");
    let tape_path = dir.path.join("live_worker.rtape");

    let mut emu = AndroidEmulator::builder()
        .backend(source_backend)
        .build()
        .expect("build source emu");
    emu.set_execution_limits(5_000_000, 0);

    let p_create = reg_hle(&mut emu, "pthread_create");
    let p_join = reg_hle(&mut emu, "pthread_join");
    let p_mutex_init = reg_hle(&mut emu, "pthread_mutex_init");
    let p_mutex_lock = reg_hle(&mut emu, "pthread_mutex_lock");
    let p_mutex_unlock = reg_hle(&mut emu, "pthread_mutex_unlock");
    let p_key_create = reg_hle(&mut emu, "pthread_key_create");
    let p_setspec = reg_hle(&mut emu, "pthread_setspecific");
    let p_getspec = reg_hle(&mut emu, "pthread_getspecific");

    let code_base = 0x4400_0000u64;
    map_rwx_tracked(&mut emu, code_base, 0x2000, "[test-rtape-threads]");

    // Shared memory: +0=mutex(64B), +64=shared_result(u64), +72=dtor_val(u64), +80=tid(u64), +88=retval(u64), +96=key(u32)
    let sb = alloc(&mut emu, 128);
    write_u64(&mut emu, sb + 64, 0);
    write_u64(&mut emu, sb + 72, 0);
    assert_eq!(emu.call_address(p_mutex_init, &[sb, 0]).unwrap(), 0);

    // Guest destructor: stores X0 into sb+72
    let dtor_pc = code_base;
    emit_asm(
        &mut emu,
        dtor_pc,
        &format!(
            "ldr x9, rt_dt_dst\n\
             str x0, [x9]\n\
             ret\n\
            rt_dt_dst: .quad {}",
            sb + 72
        ),
    );
    assert_eq!(
        emu.call_address(p_key_create, &[sb + 96, dtor_pc]).unwrap(),
        0
    );
    let key = read_u32(&emu, sb + 96) as u64;
    // Set a main-thread TLS value to verify main TLS map persistence across .rtape v3
    assert_eq!(
        emu.call_address(p_setspec, &[key, 0x1234_ABCD_5678])
            .unwrap(),
        0
    );

    // Worker(arg): lock(mutex); setspecific(key, 0xDEAD_BEEF_CAFE); write arg^0x5555 to sb+64; unlock(mutex); return 0x4242_1337
    let worker_pc = code_base + 0x100;
    emit_asm(
        &mut emu,
        worker_pc,
        &format!(
            "stp x29, x30, [sp, #-32]!\n\
             stp x19, x20, [sp, #16]\n\
             mov x19, x0\n\
             ldr x20, rtw_sb\n\
             mov x0, x20\n\
             ldr x9, rtw_lock\n\
             blr x9\n\
             mov x0, #{key}\n\
             ldr x1, rtw_tls\n\
             ldr x9, rtw_set\n\
             blr x9\n\
             ldr x10, rtw_mask\n\
             eor x11, x19, x10\n\
             str x11, [x20, #64]\n\
             mov x0, x20\n\
             ldr x9, rtw_unlock\n\
             blr x9\n\
             ldr x0, rtw_ret\n\
             ldp x19, x20, [sp, #16]\n\
             ldp x29, x30, [sp], #32\n\
             ret\n\
            rtw_sb: .quad {sb}\n\
            rtw_lock: .quad {p_mutex_lock}\n\
            rtw_unlock: .quad {p_mutex_unlock}\n\
            rtw_set: .quad {p_setspec}\n\
            rtw_tls: .quad 0x0000DEADBEEFCAFE\n\
            rtw_mask: .quad 0x5555555555555555\n\
            rtw_ret: .quad 0x0000000042421337"
        ),
    );

    let worker_arg = 0xABCD_EF01_2345_6789u64;
    // Create worker thread WITHOUT running it yet so it is live/ready in ThreadManager
    assert_eq!(
        emu.call_address(p_create, &[sb + 80, 0, worker_pc, worker_arg])
            .unwrap(),
        0
    );
    let wtid = read_u64(&emu, sb + 80);
    assert_eq!(
        read_u64(&emu, sb + 64),
        0,
        "worker must not have executed before checkpoint"
    );

    // Save .rtape v3 checkpoint while worker is live/ready
    let summary = emu.save_tape(&tape_path, "live_worker_cp").unwrap();
    assert_eq!(summary.checkpoints.len(), 1);
    let inspected = Tape::inspect_file(&tape_path).unwrap();
    assert_eq!(inspected.checkpoints[0].label, "live_worker_cp");

    // Restore into a fresh target emulator (same or cross backend)
    let (mut restored, cp_info) =
        AndroidEmulator::from_tape(&tape_path, target_backend).expect("restore from .rtape");
    assert_eq!(cp_info.label, "live_worker_cp");
    restored.set_execution_limits(5_000_000, 0);

    // Verify main thread's pthread_key TLS value survived .rtape v3 persistence
    assert_eq!(
        restored.call_address(p_getspec, &[key]).unwrap(),
        0x1234_ABCD_5678
    );

    // Drive the restored ready worker to completion
    let slices = restored.run_threads(2_000).expect("run_threads");
    assert!(
        slices >= 1,
        "restored ready worker must execute at least 1 slice"
    );

    // Verify shared memory mutation, destructor execution, and pthread_join return value
    assert_eq!(
        read_u64(&restored, sb + 64),
        worker_arg ^ 0x5555_5555_5555_5555
    );
    assert_eq!(
        read_u64(&restored, sb + 72),
        0x0000_DEAD_BEEF_CAFE,
        "persisted pthread_key destructor must run when restored worker exits"
    );
    assert_eq!(restored.call_address(p_join, &[wtid, sb + 88]).unwrap(), 0);
    assert_eq!(read_u64(&restored, sb + 88), 0x4242_1337);
}

#[test]
fn test_rtape_v3_thread_manager_persistence_and_cross_backend_relay() {
    run_rtape_v3_thread_relay_case(BackendKind::Unicorn, BackendKind::Unicorn);

    #[cfg(feature = "dynarmic")]
    {
        run_rtape_v3_thread_relay_case(BackendKind::Dynarmic, BackendKind::Unicorn);
    }
}

// ============================================================================
// Test 4: Optional NEON/SIMD (Q0..=Q31) & NZCV tracing + ARM64 write-mask edge cases
// ============================================================================

#[test]
fn test_optional_simd_nzcv_tracing_and_arm64_write_mask_edge_cases() {
    let dir = TempDir::new("simd_nzcv_edges");
    let code_base = 0x4500_0000u64;

    // Part A: AndroidEmulator full trace covering NEON, AdvSIMD post-index, flag-setting,
    //         ldp/stp pre/post-index, SP vs XZR.
    let asm_src = "\
        movi v0.16b, #0x42\n\
        movi v1.16b, #0x11\n\
        add v2.4s, v0.4s, v1.4s\n\
        eor v3.16b, v2.16b, v0.16b\n\
        str q2, [x0]\n\
        ldr q4, [x0]\n\
        .word 0x4CDF7005\n\
        .word 0x4C9F7025\n\
        mov x5, #10\n\
        subs x6, x5, #10\n\
        subs x7, x5, #20\n\
        adds x8, x5, #5\n\
        cmp x5, #10\n\
        stp x19, x20, [sp, #-32]!\n\
        ldp x21, x22, [sp], #32\n\
        sub sp, sp, #16\n\
        add sp, sp, #16\n\
        .word 0xAA0503FF\n\
        mov x0, #0x1234\n\
        ret";

    let run_once = |trace_simd: bool, tag: &str| -> (PathBuf, PathBuf, u64, [u8; 16]) {
        let idx = dir.path.join(format!("{tag}.idx"));
        let ext = dir.path.join(format!("{tag}.ext"));

        let mut emu = AndroidEmulator::builder().build().unwrap();
        emu.set_execution_limits(10_000, 0);
        map_rwx_tracked(&mut emu, code_base, 0x1000, "[test-simd-edges]");
        let code_len = emit_asm(&mut emu, code_base, asm_src);

        let buf_src = alloc(&mut emu, 64);
        let buf_dst = alloc(&mut emu, 64);

        let mut tracer =
            BinaryTracer::new_dual_mmap(&idx, &ext, 4096, 16384, TraceLevel::Full).unwrap();
        tracer.set_trace_simd(trace_simd);
        emu.set_tracer(tracer).unwrap();
        emu.attach_tracer(code_base, code_base + code_len as u64)
            .unwrap();

        let ret = emu.call_address(code_base, &[buf_src, buf_dst]).unwrap();
        emu.detach_tracer().unwrap();

        let dst_bytes: [u8; 16] = emu
            .cpu()
            .mem_read_as_vec(buf_dst, 16)
            .unwrap()
            .try_into()
            .unwrap();
        (idx, ext, ret, dst_bytes)
    };

    let (idx_off, ext_off, ret_off, dst_off) = run_once(false, "simd_off");
    let (idx_on, ext_on, ret_on, dst_on) = run_once(true, "simd_on");

    assert_eq!(ret_off, 0x1234);
    assert_eq!(ret_on, 0x1234);
    assert_eq!(dst_off, [0x53u8; 16]);
    assert_eq!(dst_on, [0x53u8; 16]);

    let r_off = TraceReader::open(&idx_off, Some(&ext_off)).unwrap();
    let r_on = TraceReader::open(&idx_on, Some(&ext_on)).unwrap();

    // 1. With trace_simd=false: 0 SimdRegDelta / NzcvDelta ext records
    for i in 0..r_off.ext_len() {
        let e = r_off.get_ext(i).unwrap();
        assert_ne!(e.kind, ExtKind::SimdRegDelta as u8);
        assert_ne!(e.kind, ExtKind::NzcvDelta as u8);
    }

    // 2. 100% bit-exact GPR trace parity between trace_simd=false and trace_simd=true
    assert_eq!(r_off.len(), r_on.len());
    assert_eq!(r_on.len(), 20, "expected all 20 instructions traced");
    for i in 0..r_off.len() {
        let a = r_off.get(i).unwrap();
        let b = r_on.get(i).unwrap();
        assert_eq!({ a.pc }, { b.pc }, "pc mismatch at idx {i}");
        assert_eq!({ a.opcode }, { b.opcode }, "opcode mismatch at idx {i}");
        assert_eq!(
            { a.reg_diff_mask },
            { b.reg_diff_mask },
            "reg_diff_mask mismatch at idx {i}"
        );
        assert_eq!(
            { a.primary_reg_id },
            { b.primary_reg_id },
            "primary_reg_id mismatch at idx {i}"
        );
        assert_eq!(
            { a.primary_reg_val },
            { b.primary_reg_val },
            "primary_reg_val mismatch at idx {i}"
        );
    }

    // 3. Verify specific write-mask edge cases in GPR trace:
    // Note: GPR reg_diff_mask on TraceRecord[k+1] reflects the GPRs mutated by instruction k
    // (sampled on entry to k+1 by Unicorn UC_HOOK_CODE), while SIMD/NZCV deltas are attributed to k.
    // idx 6: ld1 {v5.16b}, [x0], #16 -> X0 (bit 0) writeback observed at idx 7
    let after_ld1 = r_on.get(7).unwrap();
    assert_ne!(
        { after_ld1.reg_diff_mask } & (1 << 0),
        0,
        "ld1 post-index must track X0 writeback"
    );
    // idx 7: st1 {v5.16b}, [x1], #16 -> X1 (bit 1) writeback observed at idx 8
    let after_st1 = r_on.get(8).unwrap();
    assert_ne!(
        { after_st1.reg_diff_mask } & (1 << 1),
        0,
        "st1 post-index must track X1 writeback"
    );
    // idx 12: cmp x5, #10 -> must NOT report GPR diff at idx 13 (XZR != SP)
    let after_cmp = r_on.get(13).unwrap();
    assert_eq!(
        { after_cmp.reg_diff_mask },
        0,
        "cmp (subs xzr) must not report GPR delta"
    );
    // idx 13: stp x19, x20, [sp, #-32]! -> SP (bit 31) updated at idx 14
    let after_stp = r_on.get(14).unwrap();
    assert_ne!(
        { after_stp.reg_diff_mask } & (1 << 31),
        0,
        "stp pre-index must track SP"
    );
    // idx 14: ldp x21, x22, [sp], #32 -> SP (bit 31) updated at idx 15
    let after_ldp = r_on.get(15).unwrap();
    assert_ne!(
        { after_ldp.reg_diff_mask } & (1 << 31),
        0,
        "ldp post-index must track SP"
    );
    // idx 15 & 16: sub/add sp -> SP (bit 31) updated at idx 16 & 17
    assert_ne!({ r_on.get(16).unwrap().reg_diff_mask } & (1 << 31), 0);
    assert_ne!({ r_on.get(17).unwrap().reg_diff_mask } & (1 << 31), 0);
    // idx 17: orr xzr, xzr, x5 (0xAA0503FF) -> XZR discard must NOT report SP (bit 31) at idx 18!
    let after_xzr = r_on.get(18).unwrap();
    assert_eq!(
        { after_xzr.reg_diff_mask },
        0,
        "writing XZR must never alias SP (bit 31)"
    );

    // 4. Verify exact 128-bit Q register deltas via TraceReader::simd_deltas_for
    let q0_expected = u128::from_le_bytes([0x42u8; 16]);
    let q1_expected = u128::from_le_bytes([0x11u8; 16]);
    let q2_expected = u128::from_le_bytes([0x53u8; 16]);
    let q3_expected = u128::from_le_bytes([0x11u8; 16]);

    assert_eq!(
        r_on.simd_deltas_for(&r_on.get(0).unwrap()),
        vec![(0, q0_expected)]
    );
    assert_eq!(
        r_on.simd_deltas_for(&r_on.get(1).unwrap()),
        vec![(1, q1_expected)]
    );
    assert_eq!(
        r_on.simd_deltas_for(&r_on.get(2).unwrap()),
        vec![(2, q2_expected)]
    );
    assert_eq!(
        r_on.simd_deltas_for(&r_on.get(3).unwrap()),
        vec![(3, q3_expected)]
    );
    assert_eq!(
        r_on.simd_deltas_for(&r_on.get(5).unwrap()),
        vec![(4, q2_expected)]
    );
    assert_eq!(
        r_on.simd_deltas_for(&r_on.get(6).unwrap()),
        vec![(5, q2_expected)]
    );

    // 5. Verify exact NZCV deltas via TraceReader::nzcv_delta_for
    // idx 9: subs x6, x5, #10 -> Z=1, C=1 (0x6000_0000)
    assert_eq!(
        r_on.nzcv_delta_for(&r_on.get(9).unwrap()),
        Some(0x6000_0000)
    );
    // idx 10: subs x7, x5, #20 -> N=1 (0x8000_0000)
    assert_eq!(
        r_on.nzcv_delta_for(&r_on.get(10).unwrap()),
        Some(0x8000_0000)
    );
    // idx 11: adds x8, x5, #5 -> all clear (0x0000_0000)
    assert_eq!(
        r_on.nzcv_delta_for(&r_on.get(11).unwrap()),
        Some(0x0000_0000)
    );
    // idx 12: cmp x5, #10 -> Z=1, C=1 (0x6000_0000)
    assert_eq!(
        r_on.nzcv_delta_for(&r_on.get(12).unwrap()),
        Some(0x6000_0000)
    );

    // 6. Verify formatted dump output includes both [SIMD] and [NZCV] lines
    let dumped = r_on.dump(0, 15, false);
    assert!(
        dumped.contains("[SIMD]") && dumped.contains("q2=") && dumped.contains("53535353"),
        "expected formatted [SIMD] output in dump:\n{dumped}"
    );
    assert!(
        dumped.contains("[NZCV]"),
        "expected formatted [NZCV] output in dump:\n{dumped}"
    );

    // Part B: ARMv8.1 LSE atomics (ldaddal / swpal / casal) live traced on Unicorn UC_CPU_ARM64_MAX
    // (Note: AndroidEmulator currently uses Unicorn's default Cortex-A72 ARMv8.0 CPU without FEAT_LSE.)
    let lse_base = 0x4510_0000u64;
    let lse_data = 0x4511_0000u64;
    let lse_asm = "\
        mov x9, #7\n\
        ldaddal x9, x10, [x2]\n\
        mov x11, #100\n\
        swpal x11, x12, [x2]\n\
        mov x13, #100\n\
        mov x14, #250\n\
        casal x13, x14, [x2]\n\
        mov x15, #999\n\
        casal x15, x14, [x2]\n\
        nop";
    let lse_bytes = assemble(lse_asm, lse_base).expect("assemble LSE");
    let lse_end = lse_base + lse_bytes.len() as u64;

    let run_lse = |trace_simd: bool| -> (BinaryTracer, u64) {
        let mut tracer = BinaryTracer::new_in_memory_with_level(256, TraceLevel::Full);
        tracer.set_trace_simd(trace_simd);
        let mut uc = Unicorn::new_with_data(Arch::ARM64, Mode::LITTLE_ENDIAN, tracer).unwrap();
        uc.ctl_set_cpu_model(Arm64CpuModel::MAX as i32)
            .expect("enable Arm64CpuModel::MAX for FEAT_LSE");
        uc.mem_map(lse_base, 0x1000, Prot::ALL).unwrap();
        uc.mem_map(lse_data, 0x1000, Prot::READ | Prot::WRITE)
            .unwrap();
        uc.mem_write(lse_base, &lse_bytes).unwrap();
        uc.mem_write(lse_data, &40u64.to_le_bytes()).unwrap();
        uc.reg_write(RegisterARM64::X2, lse_data).unwrap();
        attach_code_hook(&mut uc, lse_base, lse_end - 1, |t| t).unwrap();
        attach_mem_trace_hook(&mut uc, 0, u64::MAX, |t| t).unwrap();
        uc.emu_start(lse_base, lse_end, 0, 0).unwrap();
        let mut mem_out = [0u8; 8];
        uc.mem_read(lse_data, &mut mem_out).unwrap();
        let mut out = BinaryTracer::new_in_memory(0);
        std::mem::swap(uc.get_data_mut(), &mut out);
        (out, u64::from_le_bytes(mem_out))
    };

    let (lse_off, mem_off) = run_lse(false);
    let (lse_on, mem_on) = run_lse(true);
    // 40 -> ldaddal(+7) => x10=40, mem=47 -> swpal(100) => x12=47, mem=100 -> casal(100->250) => mem=250 -> casal(999->250 fails) => x15=250
    assert_eq!(mem_off, 250);
    assert_eq!(mem_on, 250);
    assert_eq!(lse_off.records().len(), 10);
    assert_eq!(lse_on.records().len(), 10);

    // idx 1: ldaddal x9, x10, [x2] -> X10 = 40 observed on entry to idx 2
    let after_ldaddal = lse_on.records()[2];
    assert_ne!(
        { after_ldaddal.reg_diff_mask } & (1 << 10),
        0,
        "ldaddal must track X10"
    );
    assert_eq!({ after_ldaddal.primary_reg_id }, 10);
    assert_eq!({ after_ldaddal.primary_reg_val }, 40);
    // idx 3: swpal x11, x12, [x2] -> X12 = 47 observed on entry to idx 4
    let after_swpal = lse_on.records()[4];
    assert_ne!(
        { after_swpal.reg_diff_mask } & (1 << 12),
        0,
        "swpal must track X12"
    );
    assert_eq!({ after_swpal.primary_reg_id }, 12);
    assert_eq!({ after_swpal.primary_reg_val }, 47);
    // idx 8: casal x15, x14, [x2] (mismatch: x15=999 != 250 -> x15 overwritten with old mem value 250!) observed at idx 9
    let after_casal_fail = lse_on.records()[9];
    assert_ne!(
        { after_casal_fail.reg_diff_mask } & (1 << 15),
        0,
        "casal must track Rs=X15"
    );
    assert_eq!({ after_casal_fail.primary_reg_id }, 15);
    assert_eq!({ after_casal_fail.primary_reg_val }, 250);

    // GPR parity between trace_simd=false and trace_simd=true on LSE sequence
    for i in 0..lse_off.records().len() {
        let a = lse_off.records()[i];
        let b = lse_on.records()[i];
        assert_eq!({ a.reg_diff_mask }, { b.reg_diff_mask });
        assert_eq!({ a.primary_reg_id }, { b.primary_reg_id });
        assert_eq!({ a.primary_reg_val }, { b.primary_reg_val });
    }
}

// ============================================================================
// Test 5: ThreadTracePool (SharedCodeCache) + .rtrace v2 multi-thread archive round-trip
// ============================================================================

#[test]
fn test_thread_trace_pool_shared_code_cache_and_rtrace_v2_roundtrip() {
    let dir = TempDir::new("thread_pool_rtrace_v2");
    let pt_dir = dir.path.join("per_thread");
    let rtrace_path = dir.path.join("multi.rtrace");
    let unpack_dir = dir.path.join("unpacked");

    let mut emu = AndroidEmulator::builder().build().unwrap();
    emu.set_execution_limits(5_000_000, 0);

    let p_create = reg_hle(&mut emu, "pthread_create");
    let p_join = reg_hle(&mut emu, "pthread_join");
    let p_yield = reg_hle(&mut emu, "sched_yield");

    let code_base = 0x4600_0000u64;
    map_rwx_tracked(&mut emu, code_base, 0x1000, "[test-mt-rtrace]");

    // Shared worker code (exercises SharedCodeCache across 2 workers + interleaved yields):
    // Worker(tag): movi v0.16b, #0x33; movi v1.16b, #0x12; eor v2.16b, v0.16b, v1.16b;
    //              subs x1, x0, #1; sched_yield(); add x0, x0, #100; ret
    let worker_pc = code_base;
    emit_asm(
        &mut emu,
        worker_pc,
        &format!(
            "stp x29, x30, [sp, #-32]!\n\
             str x19, [sp, #16]\n\
             mov x19, x0\n\
             movi v0.16b, #0x33\n\
             movi v1.16b, #0x12\n\
             eor v2.16b, v0.16b, v1.16b\n\
             subs x1, x19, #1\n\
             ldr x9, mtw_yield\n\
             blr x9\n\
             add x0, x19, #100\n\
             ldr x19, [sp, #16]\n\
             ldp x29, x30, [sp], #32\n\
             ret\n\
            mtw_yield: .quad {p_yield}"
        ),
    );

    let sb = alloc(&mut emu, 64); // +0=tid1, +8=tid2, +16=ret1, +24=ret2
    let main_pc = code_base + 0x100;
    emit_asm(
        &mut emu,
        main_pc,
        &format!(
            "stp x29, x30, [sp, #-32]!\n\
             str x19, [sp, #16]\n\
             ldr x19, mtm_sb\n\
             movi v0.16b, #0x77\n\
             subs x2, xzr, xzr\n\
             add x0, x19, #0\n\
             mov x1, #0\n\
             ldr x2, mtm_worker\n\
             mov x3, #1\n\
             ldr x9, mtm_create\n\
             blr x9\n\
             add x0, x19, #8\n\
             mov x1, #0\n\
             ldr x2, mtm_worker\n\
             mov x3, #2\n\
             ldr x9, mtm_create\n\
             blr x9\n\
             ldr x9, mtm_yield\n\
             blr x9\n\
             ldr x0, [x19, #0]\n\
             add x1, x19, #16\n\
             ldr x9, mtm_join\n\
             blr x9\n\
             ldr x0, [x19, #8]\n\
             add x1, x19, #24\n\
             ldr x9, mtm_join\n\
             blr x9\n\
             mov x0, #0xAA\n\
             ldr x19, [sp, #16]\n\
             ldp x29, x30, [sp], #32\n\
             ret\n\
            mtm_sb: .quad {sb}\n\
            mtm_worker: .quad {worker_pc}\n\
            mtm_create: .quad {p_create}\n\
            mtm_yield: .quad {p_yield}\n\
            mtm_join: .quad {p_join}"
        ),
    );

    let mut filter = TraceFilter::default();
    filter.allow_range(code_base, code_base + 0x400);
    emu.enable_per_thread_tracer(
        ThreadTraceMode::directory_with_capacity(&pt_dir, 4096),
        TraceLevel::Full,
        filter,
    )
    .unwrap();
    emu.set_trace_simd(true);

    assert_eq!(emu.call_address(main_pc, &[]).unwrap(), 0xAA);
    assert_eq!(read_u64(&emu, sb + 16), 101);
    assert_eq!(read_u64(&emu, sb + 24), 102);

    let summaries = emu.flush_per_thread_tracers().unwrap();
    assert_eq!(
        summaries.len(),
        3,
        "expected main + 2 workers in ThreadTracePool"
    );
    let tids: Vec<u64> = summaries.iter().map(|s| s.tid).collect();
    emu.disable_per_thread_tracer().unwrap();

    assert!(pt_dir.join("threads.json").is_file());
    for &tid in &tids {
        assert!(pt_dir.join(format!("tid_{tid}.idx")).is_file());
        assert!(pt_dir.join(format!("tid_{tid}.ext")).is_file());
    }

    // Pack per-thread directory -> .rtrace v2 multi-thread archive
    let pack_info = TraceArchive::pack_thread_dir(
        &pt_dir,
        &rtrace_path,
        &TraceArchivePackOptions {
            base_addr: code_base,
            note: Some("core-kernel-v2-roundtrip".to_string()),
            compression_level: 6,
            ..Default::default()
        },
    )
    .expect("pack_thread_dir");

    assert!(pack_info.is_multi_thread);
    assert_eq!(pack_info.version, RTRACE_VERSION_MULTI);
    assert!(pack_info.has_ext);
    assert_eq!(pack_info.threads.len(), 3);

    // Inspect .rtrace v2 archive
    let inspected = TraceArchive::inspect(&rtrace_path).expect("inspect v2 archive");
    assert!(inspected.is_multi_thread);
    assert_eq!(inspected.version, RTRACE_VERSION_MULTI);
    assert_eq!(
        inspected.threads.iter().map(|t| t.tid).collect::<Vec<_>>(),
        tids
    );

    // TraceReader::list_threads matches on both directory and .rtrace v2
    let listed_dir = TraceReader::list_threads(&pt_dir).unwrap();
    let listed_arc = TraceReader::list_threads(&rtrace_path).unwrap();
    assert_eq!(listed_dir.len(), 3);
    assert_eq!(listed_arc.len(), 3);
    assert_eq!(
        listed_dir.iter().map(|t| t.tid).collect::<Vec<_>>(),
        listed_arc.iter().map(|t| t.tid).collect::<Vec<_>>()
    );

    // Per-thread parity between directory and .rtrace v2 + SIMD/NZCV presence in every thread
    for &tid in &tids {
        let r_dir = TraceReader::open_with_tid(&pt_dir, None, Some(tid)).unwrap();
        let r_arc = TraceReader::open_with_tid(&rtrace_path, None, Some(tid)).unwrap();
        assert!(!r_dir.is_empty());
        assert_eq!(r_arc.len(), r_dir.len());
        assert_eq!(r_arc.ext_len(), r_dir.ext_len());

        let mut saw_simd = false;
        let mut saw_nzcv = false;
        for i in 0..r_dir.len() {
            let a = r_dir.get(i).unwrap();
            let b = r_arc.get(i).unwrap();
            assert_eq!({ a.pc }, { b.pc });
            assert_eq!({ a.opcode }, { b.opcode });
            assert_eq!({ a.reg_diff_mask }, { b.reg_diff_mask });
            let sa = r_dir.simd_deltas_for(&a);
            let sb_d = r_arc.simd_deltas_for(&b);
            assert_eq!(sa, sb_d);
            if !sa.is_empty() {
                saw_simd = true;
            }
            let na = r_dir.nzcv_delta_for(&a);
            let nb = r_arc.nzcv_delta_for(&b);
            assert_eq!(na, nb);
            if na.is_some() {
                saw_nzcv = true;
            }
        }
        assert!(saw_simd, "thread tid={tid} should contain SIMD deltas");
        assert!(saw_nzcv, "thread tid={tid} should contain NZCV deltas");
    }

    // Unpack .rtrace v2 -> directory and verify round-trip integrity
    let unpacked = TraceArchive::unpack(&rtrace_path, &unpack_dir, None, false).unwrap();
    assert!(unpacked.info.is_multi_thread);
    assert!(unpack_dir.join("threads.json").is_file());
    let listed_unpacked = TraceReader::list_threads(&unpack_dir).unwrap();
    assert_eq!(
        listed_unpacked.iter().map(|t| t.tid).collect::<Vec<_>>(),
        tids
    );
    for &tid in &tids {
        let r_orig = TraceReader::open_with_tid(&pt_dir, None, Some(tid)).unwrap();
        let r_unp = TraceReader::open_with_tid(&unpack_dir, None, Some(tid)).unwrap();
        assert_eq!(r_unp.len(), r_orig.len());
        assert_eq!(r_unp.ext_len(), r_orig.ext_len());
    }
}

// ============================================================================
// Test 6: QuickJS end-to-end for new per-thread / SIMD / rtrace v2 / tt.traceSlice APIs
// ============================================================================

#[cfg(feature = "js")]
#[test]
fn test_quickjs_per_thread_simd_rtrace_v2_and_tt_trace_slice() {
    use runidbg_arm64_emu_tracer::script::JsRunner;

    let dir = TempDir::new("quickjs_new_apis");
    let pt_dir = dir.path.join("js_pt");
    let rtrace_v2 = dir.path.join("js_pt.rtrace");
    let tt_tape = dir.path.join("js_tt.rtape");
    let tt_slice_rtrace = dir.path.join("js_tt_slice.rtrace");

    let script = r#"
        const [ptDir, rtraceV2, ttTape, ttSliceRtrace] = args;
        const emu = Emu.create({ packageName: "com.test.kernel_reg" });
        // Use free executable space inside the pre-mapped cpu_init page (zero external .so)
        const codeBase = 0xdead1100;
        const scratch = emu.mem.alloc(64);
        emu.mem.patchAsm(codeBase, [
            "movi v0.16b, #0x42",
            "movi v1.16b, #0x11",
            "eor v2.16b, v0.16b, v1.16b",
            "str q2, [x0]",
            "ldr q3, [x0]",
            "subs x1, x0, x0",
            "mov x0, #0x2468",
            "ret",
        ].join("\n"));

        // 1. Per-thread + SIMD live tracing
        emu.trace.start({
            perThread: true,
            dir: ptDir,
            traceSimd: true,
            level: "full",
            start: codeBase,
            end: codeBase + 0x100,
            capacity: 4096,
        });
        if (!emu.trace.isPerThread()) throw new Error("expected isPerThread() === true");
        if (!emu.trace.isSimd()) throw new Error("expected isSimd() === true");

        const ret = emu.call(codeBase, scratch);
        if (ret !== 0x2468) throw new Error("unexpected ret: " + ret);

        const tids = emu.trace.tids();
        if (!Array.isArray(tids) || tids.length < 1) {
            throw new Error("expected non-empty emu.trace.tids()");
        }
        const mainTid = tids[0];

        const flushed = emu.trace.flushThreads();
        if (!Array.isArray(flushed) || flushed.length !== tids.length) {
            throw new Error("flushThreads() length mismatch");
        }
        if (flushed[0].recordedInsns < 8 || flushed[0].extRecords < 4) {
            throw new Error("unexpected flushThreads stats: " + JSON.stringify(flushed[0]));
        }

        // Open active thread trace reader directly via emu.trace.openThread(tid)
        const liveReader = emu.trace.openThread(mainTid);
        let sawQ2 = false;
        let sawQ3 = false;
        let sawZc = false;
        for (let i = 0; i < liveReader.totalInsns; i++) {
            for (const s of liveReader.simdDeltas(i)) {
                if (s.reg === 2 && s.hex128 === "0x53535353535353535353535353535353") sawQ2 = true;
                if (s.reg === 3 && s.hex128 === "0x53535353535353535353535353535353") sawQ3 = true;
            }
            const nz = liveReader.nzcvDelta(i);
            if (nz && nz.z && nz.c && !nz.n) sawZc = true;
        }
        liveReader.close();
        if (!sawQ2 || !sawQ3 || !sawZc) {
            throw new Error(`openThread missing deltas: sawQ2=${sawQ2} sawQ3=${sawQ3} sawZc=${sawZc}`);
        }

        const stopStats = emu.trace.stop();
        if (!stopStats.perThread) throw new Error("stop() should report perThread=true");

        // 2. Trace.listThreads + Trace.packThreadDir + Trace.open(rtrace, { tid })
        const dirThreads = Trace.listThreads(ptDir);
        if (dirThreads.length !== 1 || dirThreads[0].tid !== mainTid || !dirThreads[0].hasExt) {
            throw new Error("Trace.listThreads(ptDir) mismatch: " + JSON.stringify(dirThreads));
        }

        const arcInfo = Trace.packThreadDir(ptDir, rtraceV2, { note: "js-v2-e2e" });
        if (!arcInfo.isMultiThread) throw new Error("expected isMultiThread=true on v2 archive");

        const arcThreads = Trace.listThreads(rtraceV2);
        if (arcThreads.length !== 1 || arcThreads[0].tid !== mainTid) {
            throw new Error("Trace.listThreads(rtraceV2) mismatch: " + JSON.stringify(arcThreads));
        }

        const arcReader = Trace.open(rtraceV2, { tid: mainTid });
        let arcSawQ2 = false;
        let arcSawZc = false;
        for (let i = 0; i < arcReader.totalInsns; i++) {
            for (const s of arcReader.simdDeltas(i)) {
                if (s.reg === 2 && s.hex128 === "0x53535353535353535353535353535353") arcSawQ2 = true;
            }
            const nz = arcReader.nzcvDelta(i);
            if (nz && nz.z && nz.c) arcSawZc = true;
        }
        arcReader.close();
        if (!arcSawQ2 || !arcSawZc) {
            throw new Error(`rtrace v2 reader missing deltas: arcSawQ2=${arcSawQ2} arcSawZc=${arcSawZc}`);
        }

        // 3. Time-Travel recording on fresh emulator (so Q0..Q3 & NZCV start at 0)
        //    + tt.traceSlice({ startInsn, endInsn, level: "full", traceSimd: true, outRtrace })
        const emu2 = Emu.create({ packageName: "com.test.kernel_reg_tt" });
        const scratch2 = emu2.mem.alloc(64);
        emu2.mem.patchAsm(codeBase, [
            "movi v0.16b, #0x42",
            "movi v1.16b, #0x11",
            "eor v2.16b, v0.16b, v1.16b",
            "str q2, [x0]",
            "ldr q3, [x0]",
            "subs x1, x0, x0",
            "mov x0, #0x2468",
            "ret",
        ].join("\n"));
        emu2.record.start();
        const ttRet = emu2.call(codeBase, scratch2);
        if (ttRet !== 0x2468) throw new Error("tt call ret mismatch: " + ttRet);
        emu2.record.stop(ttTape);

        const tt = Emu.openTimeTravel(ttTape);
        if (tt.totalInsns < 8) throw new Error("unexpected tt.totalInsns: " + tt.totalInsns);
        const sliceRes = tt.traceSlice({
            startInsn: 0,
            endInsn: tt.totalInsns,
            level: "full",
            traceSimd: true,
            outRtrace: ttSliceRtrace,
        });
        if (!sliceRes.rtracePath) throw new Error("expected sliceRes.rtracePath");
        tt.close();

        const sliceReader = Trace.open(ttSliceRtrace);
        let slSawQ2 = false;
        let slSawZc = false;
        for (let i = 0; i < sliceReader.totalInsns; i++) {
            for (const s of sliceReader.simdDeltas(i)) {
                if (s.reg === 2 && s.hex128 === "0x53535353535353535353535353535353") slSawQ2 = true;
            }
            const nz = sliceReader.nzcvDelta(i);
            if (nz && nz.z && nz.c) slSawZc = true;
        }
        sliceReader.close();
        if (!slSawQ2 || !slSawZc) {
            throw new Error(`tt.traceSlice missing deltas: slSawQ2=${slSawQ2} slSawZc=${slSawZc}`);
        }
    "#;

    let arg_strings = [
        pt_dir.to_string_lossy().into_owned(),
        rtrace_v2.to_string_lossy().into_owned(),
        tt_tape.to_string_lossy().into_owned(),
        tt_slice_rtrace.to_string_lossy().into_owned(),
    ];
    JsRunner::run_source_with_args(script, &arg_strings)
        .expect("QuickJS end-to-end test for new APIs failed");
}

#[test]
fn test_unicorn_lse_atomics_and_unhandled_udef_fast_crash() {
    use runidbg_arm64_emu_tracer::error::EmuError;

    // 1. Default AndroidEmulator (Unicorn Arm64CpuModel::MAX) executes ARMv8.1 LSE atomics cleanly
    let mut emu = AndroidEmulator::builder().build().expect("build emu");
    let code_base = 0x4700_0000u64;
    let data_base = 0x4701_0000u64;
    map_rwx_tracked(&mut emu, code_base, 0x4000, "lse_code");
    map_rwx_tracked(&mut emu, data_base, 0x4000, "lse_data");
    write_u64(&mut emu, data_base, 10);

    // ldaddal x1, x2, [x0] (0xf8e1_0002), add x0, x2, #0, ret
    let words: [u32; 3] = [0xf8e1_0002, 0xaa02_03e0, 0xd65f_03c0];
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    emu.cpu_mut().mem_write(code_base, &bytes).unwrap();
    let old_val = emu
        .call_address(code_base, &[data_base, 32])
        .expect("LSE ldaddal");
    assert_eq!(old_val, 10);
    assert_eq!(read_u64(&emu, data_base), 42);

    // 2. Undefined instruction (UDF #0 = 0x0000_0000) fails fast with GuestCrash instead of spinning
    let udef_pc = code_base + 0x100;
    emu.cpu_mut()
        .mem_write(udef_pc, &0u32.to_le_bytes())
        .unwrap();
    let err = emu
        .call_address(udef_pc, &[])
        .expect_err("UDF #0 must fail fast with GuestCrash");
    match err {
        EmuError::GuestCrash(report) => {
            assert!(
                report.reason.contains("UNHANDLED_EXCP") || report.reason.contains("INSN_INVALID"),
                "unexpected crash reason: {}",
                report.reason
            );
            assert_eq!(report.pc, udef_pc);
        }
        other => panic!("expected GuestCrash for UDF #0, got {other:?}"),
    }
}
