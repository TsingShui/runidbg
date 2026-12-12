//! Milestone 1 真机 ARM64 端到端集成测试（在 Apple Silicon / ARM64 Linux 上真实执行）
//!
//! 覆盖 4 大核心契约：
//! 1. 1:1 零拷贝 `uc_mem_map_ptr` + 真实 `libc`（`malloc`/`memcpy`/`gettimeofday`/`free`）原生逃逸
//!    + 自动 `dladdr` HLE + `.rtrace` 直出 + 离线 `TraceReader::open` & `decompile_slice` `verified == Some(true)`；
//! 2. Shadow Pristine Page 绕过 `.text` 自校验反篡改 + `max_hits` 耗尽后经 `good64` 重定位回退跳板零开销直通；
//! 3. 嵌套重入（Depth 2：模拟 -> 原生回调 -> 再次进入 Hook 模拟）+ 4 线程并发执行；
//! 4. 超过 8 个参数（栈传参 `a8`/`a9`）与 128-bit NEON `Q0`/`Q1` 跨逃逸桥位精确传递。

#![cfg(target_arch = "aarch64")]

use std::ffi::c_void;
use std::ptr;
use std::sync::{Arc, Mutex};

use runidbg_arm64_emu_tracer::good64::assemble;
use runidbg_arm64_emu_tracer::tracer::{DecompileOptions, TaintSeed, TraceLevel, TraceReader};
use runidbg_zygisk::config::HybridConfig;
use runidbg_zygisk::hybrid::{HybridRuntime, TraceOutputEvent};
use runidbg_zygisk::inline_hook::{flush_icache, macos_jit_write_protect};
use runidbg_zygisk::mem_map::os_page_size;

/// 串行化共享全局 `HybridRuntime::global()` 的集成测试锁
static TEST_SERIAL: Mutex<()> = Mutex::new(());

/// 分配独立的可执行代码页（模拟真实加载的 `.so` `.text` 段）并写入 `good64` 汇编机器码
struct JitCodePage {
    base: *mut u8,
    len: usize,
    is_jit: bool,
}

impl JitCodePage {
    fn from_asm(asm_src: &str) -> Self {
        let page = os_page_size().max(4096);
        let len = page * 2;
        #[cfg(target_os = "macos")]
        let (flags, is_jit) = (libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT, true);
        #[cfg(not(target_os = "macos"))]
        let (flags, is_jit) = (libc::MAP_PRIVATE | libc::MAP_ANON, false);

        // SAFETY: 匿名可执行映射用于装载测试机器码
        let ptr = unsafe {
            libc::mmap(
                ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                flags,
                -1,
                0,
            )
        };
        assert!(
            ptr != libc::MAP_FAILED && !ptr.is_null(),
            "mmap code page failed"
        );
        let base = ptr as *mut u8;
        let base_va = base as usize as u64;
        let code = assemble(asm_src, base_va).expect("good64::assemble failed");
        assert!(code.len() <= len);

        // SAFETY: 写入新分配的代码页并刷新指令缓存
        unsafe {
            if is_jit {
                macos_jit_write_protect(false);
            }
            ptr::write_bytes(base, 0, len);
            ptr::copy_nonoverlapping(code.as_ptr(), base, code.len());
            if is_jit {
                macos_jit_write_protect(true);
            }
            flush_icache(base, code.len());
        }

        Self { base, len, is_jit }
    }

    fn base_va(&self) -> u64 {
        self.base as usize as u64
    }

    fn end_va(&self) -> u64 {
        self.base_va() + self.len as u64
    }
}

impl Drop for JitCodePage {
    fn drop(&mut self) {
        // SAFETY: 释放由 mmap 分配的测试代码页
        unsafe {
            libc::munmap(self.base as *mut c_void, self.len);
        }
    }
}

#[test]
fn test_hybrid_e2e_escape_hle_and_decompile() {
    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let rt = HybridRuntime::global();
    rt.reset_for_tests().unwrap();

    // 汇编一段调用真实 libc::malloc / memcpy / gettimeofday / free 并完成确定性算术变换的 ARM64 函数：
    // uint64_t target(u64 a, u64 b, void* malloc_fn, void* memcpy_fn, void* free_fn, void* gtod_fn)
    // 返回：((a ^ 0x1234) + (b * 5)) ^ 0x99
    // 同时经由真实 malloc + memcpy 往返堆内存，并调用真实 gettimeofday 写入独立模拟栈局部 timeval！
    let code_page = JitCodePage::from_asm(
        r#"
        stp x29, x30, [sp, #-80]!
        mov x29, sp
        stp x19, x20, [sp, #16]
        stp x21, x22, [sp, #32]
        stp x23, x24, [sp, #48]

        mov x19, x0              // a
        mov x20, x1              // b
        mov x21, x3              // memcpy
        mov x22, x4              // free
        mov x23, x5              // gettimeofday

        // 1. 逃逸调用真实 libc::malloc(64)
        mov x0, #64
        blr x2
        mov x24, x0              // heap_ptr

        // 2. 在模拟栈局部槽 [sp, #64] 写入 (a ^ 0x1234) 与 (b * 5)
        mov x9, #0x1234
        eor x10, x19, x9
        add x11, x20, x20, lsl #2   // b * 5
        str x10, [sp, #64]
        str x11, [sp, #72]

        // 3. 逃逸调用真实 libc::memcpy(heap_ptr, sp + 64, 16)
        mov x0, x24
        add x1, sp, #64
        mov x2, #16
        blr x21

        // 4. 逃逸调用真实 libc::gettimeofday(sp + 64, NULL)（直接写入 1:1 模拟栈！）
        add x0, sp, #64
        mov x1, #0
        blr x23

        // 5. 从真实堆内存回读 memcpy 后的两个值并计算最终输出
        ldr x12, [x24, #0]
        ldr x13, [x24, #8]
        add x19, x12, x13
        mov x14, #0x99
        eor x19, x19, x14

        // 6. 逃逸调用真实 libc::free(heap_ptr)
        mov x0, x24
        blr x22

        mov x0, x19
        ldp x23, x24, [sp, #48]
        ldp x21, x22, [sp, #32]
        ldp x19, x20, [sp, #16]
        ldp x29, x30, [sp], #80
        ret
        "#,
    );

    let captured: Arc<Mutex<Vec<TraceOutputEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let cap_clone = Arc::clone(&captured);
    rt.set_config(HybridConfig {
        trace_level: TraceLevel::Full,
        max_insns: 100_000,
        max_hits: 4,
        ..Default::default()
    });
    rt.set_trace_sink(Some(Arc::new(move |ev| {
        cap_clone.lock().unwrap().push(ev);
    })));
    rt.register_emulated_module(
        "libdemo_test.so",
        code_page.base_va(),
        code_page.end_va(),
        vec![(code_page.base_va(), code_page.end_va())],
    );
    let hook_id = rt
        .install_hook(
            "demo_compute",
            code_page.base_va(),
            code_page.base_va(),
            Some(4),
            code_page.is_jit,
        )
        .expect("install_hook failed");

    type TargetFn =
        extern "C" fn(u64, u64, *const c_void, *const c_void, *const c_void, *const c_void) -> u64;

    // SAFETY: code_page 包含合法 AAPCS64 函数且已被 InlineHook 接管
    let f: TargetFn = unsafe { std::mem::transmute(code_page.base_va() as usize) };
    let a = 0x1000_2000u64;
    let b = 0x0000_0042u64;
    let expected = ((a ^ 0x1234).wrapping_add(b.wrapping_mul(5))) ^ 0x99;

    let actual = f(
        a,
        b,
        libc::malloc as *const c_void,
        libc::memcpy as *const c_void,
        libc::free as *const c_void,
        libc::gettimeofday as *const c_void,
    );
    assert_eq!(actual, expected, "混合模拟结果必须与原生语义完全一致");

    let events = captured.lock().unwrap();
    assert_eq!(events.len(), 1, "应产出 1 份 .rtrace");
    let ev = &events[0];
    assert_eq!(
        ev.escapes, 4,
        "应捕获 malloc/memcpy/gettimeofday/free 共 4 次逃逸"
    );
    assert!(
        ev.info.idx_insns >= 25,
        "应录制完整指令流，实测 {}",
        ev.info.idx_insns
    );
    assert!(
        ev.info.has_ext && ev.info.ext_events > 0,
        "Full 级别应含扩展访存与 HLE 流"
    );

    // 将内存直出的 .rtrace 落盘并用 runidbg 离线 TraceReader 完整校验（含 HLE + decompile 位精确自校验！）
    let tmp_path =
        std::env::temp_dir().join(format!("runidbg_zygisk_e2e_{}.rtrace", std::process::id()));
    std::fs::write(&tmp_path, &ev.rtrace_bytes).expect("write temp .rtrace");
    let reader = TraceReader::open(&tmp_path, None).expect("TraceReader::open(.rtrace) failed");
    let _ = std::fs::remove_file(&tmp_path);

    let hles = reader.hle_events();
    let hle_ops: Vec<&str> = hles.iter().map(|h| h.op).collect();
    assert!(
        hle_ops.contains(&"malloc"),
        "HLE 列表应包含 malloc，实际: {hle_ops:?}"
    );
    assert!(
        hle_ops.contains(&"memcpy") || hle_ops.contains(&"memmove"),
        "HLE 列表应包含 memcpy/memmove，实际: {hle_ops:?}"
    );
    assert!(
        hle_ops.contains(&"gettimeofday"),
        "HLE 列表应包含 gettimeofday，实际: {hle_ops:?}"
    );
    assert!(
        hle_ops.contains(&"free"),
        "HLE 列表应包含 free，实际: {hle_ops:?}"
    );

    // 对最终 RET 指令前的 X0 执行离线反向切片反编译，验证与离线分析工具链 100% 兼容且位精确！
    let last_seq = reader.len() - 1;
    let report = reader.decompile_slice(
        &TaintSeed::Reg { reg_id: 0 },
        &DecompileOptions {
            anchor_idx: Some(last_seq),
            ..Default::default()
        },
    );
    assert_eq!(
        report.verified,
        Some(true),
        "混合引擎产出的 .rtrace 经离线反编译自校验必须 PASS！report:\n{:?}",
        report
    );

    rt.uninstall_hook(hook_id).unwrap();
    rt.reset_for_tests().unwrap();
}

#[test]
fn test_hybrid_shadow_pristine_page_and_max_hits_fallback() {
    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let rt = HybridRuntime::global();
    rt.reset_for_tests().unwrap();

    // 目标函数主动读取自身入口首条指令字（模拟 .text CRC 防篡改自校验）并组合参数返回：
    // uint64_t self_check(uint64_t self_addr, uint64_t x) -> ((*(uint32_t*)self_addr) << 32) | (x + 42)
    let code_page = JitCodePage::from_asm(
        r#"
        stp x29, x30, [sp, #-16]!
        mov x29, sp
        ldr w9, [x0]
        add x10, x1, #42
        lsl x9, x9, #32
        orr x0, x9, x10
        ldp x29, x30, [sp], #16
        ret
        "#,
    );

    // 记录打 Inline Hook 之前原始的首条指令字（stp x29, x30, [sp, #-16]! = 0xA9BF7BFD）
    let orig_word0 = unsafe { ptr::read_unaligned(code_page.base as *const u32) };
    assert_eq!(orig_word0, 0xA9BF_7BFD);

    let trace_count = Arc::new(Mutex::new(0usize));
    let tc_clone = Arc::clone(&trace_count);
    rt.set_config(HybridConfig {
        trace_level: TraceLevel::RegDelta,
        max_hits: 2,
        ..Default::default()
    });
    rt.set_trace_sink(Some(Arc::new(move |_| {
        *tc_clone.lock().unwrap() += 1;
    })));
    rt.register_emulated_module(
        "libanti_tamper.so",
        code_page.base_va(),
        code_page.end_va(),
        vec![(code_page.base_va(), code_page.end_va())],
    );
    let hook_id = rt
        .install_hook(
            "self_check",
            code_page.base_va(),
            code_page.base_va(),
            Some(2),
            code_page.is_jit,
        )
        .expect("install_hook failed");

    // 确认宿主内存中入口确实已被写为 16B Inline Hook（ldr x16, #8 = 0x58000050）
    let patched_word0 = unsafe { ptr::read_unaligned(code_page.base as *const u32) };
    assert_eq!(patched_word0, 0x5800_0050);

    type CheckFn = extern "C" fn(u64, u64) -> u64;
    let f: CheckFn = unsafe { std::mem::transmute(code_page.base_va() as usize) };

    // 第 1、2 次调用走 Unicorn 模拟：必须看到 Shadow Pristine Page 里的原始字节 orig_word0！
    let r1 = f(code_page.base_va(), 100);
    assert_eq!(
        r1 >> 32,
        u64::from(orig_word0),
        "Unicorn 内读取自身 .text 必须命中 Shadow Pristine Page"
    );
    assert_eq!(r1 & 0xFFFF_FFFF, 142);

    let r2 = f(code_page.base_va(), 200);
    assert_eq!(r2 >> 32, u64::from(orig_word0));
    assert_eq!(r2 & 0xFFFF_FFFF, 242);
    assert_eq!(*trace_count.lock().unwrap(), 2);

    // 第 3 次调用超过 max_hits=2：必须零开销尾跳转至 good64 重定位回退跳板（原生执行，不产出新 trace）！
    let r3 = f(code_page.base_va(), 300);
    assert_eq!(r3 & 0xFFFF_FFFF, 342, "回退跳板原生执行算术逻辑必须正确");
    assert_eq!(
        r3 >> 32,
        u64::from(patched_word0),
        "回退路径在真实 CPU 上执行，应读到已打补丁的实时内存字，证明确实跳过了 Unicorn"
    );
    assert_eq!(
        *trace_count.lock().unwrap(),
        2,
        "超出 max_hits 不应再产生 Trace"
    );

    rt.uninstall_hook(hook_id).unwrap();
    // 卸载后原字节恢复
    let restored_word0 = unsafe { ptr::read_unaligned(code_page.base as *const u32) };
    assert_eq!(restored_word0, orig_word0);
    rt.reset_for_tests().unwrap();
}

extern "C" fn native_reenter_callback(val: u64, self_fn_va: u64) -> u64 {
    if val == 0 {
        return 1;
    }
    type RecFn = extern "C" fn(u64, *const c_void, u64) -> u64;
    let f: RecFn = unsafe { std::mem::transmute(self_fn_va as usize) };
    // 再次进入同一个被 Hook 的函数（Depth 2 重入！）
    f(
        val - 1,
        native_reenter_callback as *const c_void,
        self_fn_va,
    )
}

#[test]
fn test_hybrid_reentrancy_and_multithreading() {
    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let rt = HybridRuntime::global();
    rt.reset_for_tests().unwrap();

    // 递归函数：rec(n, cb, self_va) -> if n == 0 { 10 } else { n + cb(n, self_va) }
    // 其中 cb 是原生 Rust 函数，又会重入调用 rec(n - 1, cb, self_va) -> 验证 Depth 1..4 嵌套重入！
    let code_page = JitCodePage::from_asm(
        r#"
        stp x29, x30, [sp, #-32]!
        mov x29, sp
        stp x19, x20, [sp, #16]

        mov x19, x0          // n
        cbnz x19, recurse
        mov x0, #10
        b done
    recurse:
        mov x0, x19          // arg0 = n
        mov x20, x1          // cb
        mov x1, x2           // arg1 = self_va
        blr x20              // 逃逸调用原生回调 -> 原生回调重入本 Hook！
        add x0, x0, x19
    done:
        ldp x19, x20, [sp, #16]
        ldp x29, x30, [sp], #32
        ret
        "#,
    );

    let total_traces = Arc::new(Mutex::new(0usize));
    let tt_clone = Arc::clone(&total_traces);
    rt.set_config(HybridConfig {
        trace_level: TraceLevel::Fast,
        max_hits: 0,           // 不限次
        skip_reentrant: false, // 显式开启同 Hook 嵌套模拟以验证多线程重入池
        max_reentry_depth: 8,
        ..Default::default()
    });
    rt.set_trace_sink(Some(Arc::new(move |_| {
        *tt_clone.lock().unwrap() += 1;
    })));
    rt.register_emulated_module(
        "libreentry.so",
        code_page.base_va(),
        code_page.end_va(),
        vec![(code_page.base_va(), code_page.end_va())],
    );
    let hook_id = rt
        .install_hook(
            "recursive_fn",
            code_page.base_va(),
            code_page.base_va(),
            Some(0),
            code_page.is_jit,
        )
        .expect("install_hook failed");

    type RecFn = extern "C" fn(u64, *const c_void, u64) -> u64;
    let fn_va = code_page.base_va();
    let f: RecFn = unsafe { std::mem::transmute(fn_va as usize) };

    // 1. 单线程 3 层重入验证：rec(3) = 3 + 2 + 1 + 10 = 16
    assert_eq!(f(3, native_reenter_callback as *const c_void, fn_va), 16);

    // 2. 4 线程并发 + 每线程内含嵌套重入验证
    let mut handles = Vec::new();
    for t in 0..4u64 {
        handles.push(std::thread::spawn(move || {
            let f_local: RecFn = unsafe { std::mem::transmute(fn_va as usize) };
            for iter in 0..5u64 {
                let n = (t + iter) % 4; // 0..3
                let expected = 10 + n * (n + 1) / 2;
                let got = f_local(n, native_reenter_callback as *const c_void, fn_va);
                assert_eq!(got, expected, "thread={t} iter={iter} n={n}");
            }
        }));
    }
    for h in handles {
        h.join().expect("worker thread panicked");
    }

    assert!(*total_traces.lock().unwrap() >= 24);
    rt.uninstall_hook(hook_id).unwrap();
    rt.reset_for_tests().unwrap();
}

extern "C" fn native_ten_arg_helper(
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    a6: u64,
    a7: u64,
    a8: u64,
    a9: u64,
) -> u64 {
    a0.wrapping_add(a1)
        .wrapping_add(a2)
        .wrapping_add(a3)
        .wrapping_add(a4)
        .wrapping_add(a5)
        .wrapping_add(a6)
        .wrapping_add(a7)
        .wrapping_add(a8.wrapping_mul(10))
        .wrapping_add(a9.wrapping_mul(100))
}

#[allow(improper_ctypes_definitions)]
extern "C" fn native_neon_xor_helper(
    a: std::arch::aarch64::uint64x2_t,
    b: std::arch::aarch64::uint64x2_t,
) -> std::arch::aarch64::uint64x2_t {
    // SAFETY: ARM64 硬件必支持 NEON veorq_u64
    unsafe { std::arch::aarch64::veorq_u64(a, b) }
}

#[test]
fn test_hybrid_stack_args_and_neon_escape() {
    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let rt = HybridRuntime::global();
    rt.reset_for_tests().unwrap();

    // 1) 测试超过 8 个参数（a8, a9 在入口栈上），同时再通过栈参数逃逸调用 10 参数原生函数！
    // uint64_t forward_10(a0..a7, a8, a9, helper_ptr) -> helper(a0..a7, a8, a9)
    // 注意：入口处 [orig_sp, #0]=a8, [orig_sp, #8]=a9, [orig_sp, #16]=helper_ptr
    // 将 FP/LR 保存在 [sp, #32..48]，空出 [sp, #0..32] 放置出参栈参数！
    let code_page = JitCodePage::from_asm(
        r#"
        sub sp, sp, #48
        stp x29, x30, [sp, #32]
        add x29, sp, #32

        // 入口栈参数在 [sp, #48 + 0/8/16]
        ldr x9,  [sp, #48]     // a8
        ldr x10, [sp, #56]     // a9
        ldr x11, [sp, #64]     // helper_ptr

        // 为逃逸调用原生 10 参数函数准备本帧栈参数 [sp, #0]=a8, [sp, #8]=a9
        str x9,  [sp, #0]
        str x10, [sp, #8]
        blr x11

        ldp x29, x30, [sp, #32]
        add sp, sp, #48
        ret
        "#,
    );

    rt.set_config(HybridConfig {
        trace_level: TraceLevel::RegDelta,
        max_hits: 4,
        ..Default::default()
    });
    rt.register_emulated_module(
        "libstack_args.so",
        code_page.base_va(),
        code_page.end_va(),
        vec![(code_page.base_va(), code_page.end_va())],
    );
    let hook_id = rt
        .install_hook(
            "forward_10",
            code_page.base_va(),
            code_page.base_va(),
            Some(4),
            code_page.is_jit,
        )
        .expect("install_hook failed");

    type TenArgPlusFn =
        extern "C" fn(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, *const c_void) -> u64;
    let f: TenArgPlusFn = unsafe { std::mem::transmute(code_page.base_va() as usize) };

    let got = f(
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        native_ten_arg_helper as *const c_void,
    );
    let expected = native_ten_arg_helper(1, 2, 3, 4, 5, 6, 7, 8, 9, 10);
    assert_eq!(
        got, expected,
        "超过 8 个栈参数的入口传入与原生逃逸透传必须完全一致"
    );
    rt.uninstall_hook(hook_id).unwrap();

    // 2) 测试 128-bit NEON Q0/Q1 入参 -> 逃逸原生 NEON 函数 -> Q0 返回值全链路位精确！
    // uint64x2_t neon_bridge(uint64x2_t a, uint64x2_t b, void* helper_ptr)
    let neon_page = JitCodePage::from_asm(
        r#"
        stp x29, x30, [sp, #-16]!
        mov x29, sp
        blr x0
        ldp x29, x30, [sp], #16
        ret
        "#,
    );
    rt.register_emulated_module(
        "libneon_test.so",
        neon_page.base_va(),
        neon_page.end_va(),
        vec![(neon_page.base_va(), neon_page.end_va())],
    );
    let neon_hook = rt
        .install_hook(
            "neon_bridge",
            neon_page.base_va(),
            neon_page.base_va(),
            Some(4),
            neon_page.is_jit,
        )
        .expect("install neon hook failed");

    #[allow(improper_ctypes_definitions)]
    type NeonBridgeFn = extern "C" fn(
        *const c_void,
        std::arch::aarch64::uint64x2_t,
        std::arch::aarch64::uint64x2_t,
    ) -> std::arch::aarch64::uint64x2_t;
    let nf: NeonBridgeFn = unsafe { std::mem::transmute(neon_page.base_va() as usize) };
    // SAFETY: ARM64 硬件构造 128-bit NEON 向量
    unsafe {
        let a_arr = [0x0123_4567_89AB_CDEFu64, 0xFEDC_BA98_7654_3210u64];
        let b_arr = [0x1111_2222_3333_4444u64, 0x5555_6666_7777_8888u64];
        let va = std::arch::aarch64::vld1q_u64(a_arr.as_ptr());
        let vb = std::arch::aarch64::vld1q_u64(b_arr.as_ptr());
        let out = nf(native_neon_xor_helper as *const c_void, va, vb);
        let mut out_arr = [0u64; 2];
        std::arch::aarch64::vst1q_u64(out_arr.as_mut_ptr(), out);
        assert_eq!(out_arr[0], a_arr[0] ^ b_arr[0], "NEON Q0 低 64 位位精确");
        assert_eq!(out_arr[1], a_arr[1] ^ b_arr[1], "NEON Q0 高 64 位位精确");
    }

    rt.uninstall_hook(neon_hook).unwrap();
    rt.reset_for_tests().unwrap();
}

#[test]
fn test_hybrid_svc_passthrough_tail_call_and_max_insns_continuation() {
    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let rt = HybridRuntime::global();
    rt.reset_for_tests().unwrap();

    // 1) SVC #0 透传测试：svc #0 后紧跟 `add x0, x0, #7; ret` —— 严禁跳过 svc+4 指令！
    let svc_page = JitCodePage::from_asm(
        r#"
        stp x29, x30, [sp, #-16]!
        mov x29, sp
        mov x8, #172          // __NR_getpid (Linux arm64)
        svc #0
        add x0, x0, #7        // 若错误跳转到 svc+8 则此指令会被跳过！
        ldp x29, x30, [sp], #16
        ret
        "#,
    );

    let saw_caller_pc = Arc::new(Mutex::new(0u64));
    let saw_clone = Arc::clone(&saw_caller_pc);
    rt.set_svc_handler(Some(Arc::new(move |args| {
        *saw_clone.lock().unwrap() = args.caller_pc;
        assert_eq!(args.nr, 172);
        Ok(runidbg_zygisk::hybrid::SvcResult {
            ret_x0: 4200,
            hle_event: None,
            memory_mutated: false,
            terminate_emulation: false,
        })
    })));
    rt.set_config(HybridConfig {
        trace_level: TraceLevel::RegDelta,
        max_insns: 1000,
        max_hits: 4,
        ..Default::default()
    });
    rt.register_emulated_module(
        "libsvc_test.so",
        svc_page.base_va(),
        svc_page.end_va(),
        vec![(svc_page.base_va(), svc_page.end_va())],
    );
    let svc_hook = rt
        .install_hook(
            "svc_fn",
            svc_page.base_va(),
            svc_page.base_va(),
            Some(4),
            svc_page.is_jit,
        )
        .expect("install svc hook");

    type SvcFn = extern "C" fn() -> u64;
    let f_svc: SvcFn = unsafe { std::mem::transmute(svc_page.base_va() as usize) };
    assert_eq!(
        f_svc(),
        4207,
        "SVC #0 返回 4200 后必须执行紧随其后的 add x0, x0, #7"
    );
    assert_eq!(
        *saw_caller_pc.lock().unwrap(),
        svc_page.base_va() + 12,
        "SvcArgs::caller_pc 应精确指向 svc #0 指令本身"
    );
    rt.uninstall_hook(svc_hook).unwrap();

    // 2) max_insns 录制截断但函数完整执行至 RET（严禁半途返回损坏寄存器！）
    // 循环累加 1..=50 -> 1275（约 160 条指令），设 max_insns = 20
    let loop_page = JitCodePage::from_asm(
        r#"
        stp x29, x30, [sp, #-16]!
        mov x29, sp
        mov x9, #0            // sum
        mov x10, #1           // i
    loop_head:
        cmp x10, #50
        b.gt loop_done
        add x9, x9, x10
        add x10, x10, #1
        b loop_head
    loop_done:
        mov x0, x9
        ldp x29, x30, [sp], #16
        ret
        "#,
    );
    let captured_insns = Arc::new(Mutex::new(0usize));
    let ci_clone = Arc::clone(&captured_insns);
    rt.set_config(HybridConfig {
        trace_level: TraceLevel::Fast,
        max_insns: 20,
        max_hits: 4,
        ..Default::default()
    });
    rt.set_trace_sink(Some(Arc::new(move |ev| {
        *ci_clone.lock().unwrap() = ev.info.idx_insns;
    })));
    rt.register_emulated_module(
        "libloop_test.so",
        loop_page.base_va(),
        loop_page.end_va(),
        vec![(loop_page.base_va(), loop_page.end_va())],
    );
    let loop_hook = rt
        .install_hook(
            "sum50",
            loop_page.base_va(),
            loop_page.base_va(),
            Some(4),
            loop_page.is_jit,
        )
        .expect("install loop hook");
    let f_loop: SvcFn = unsafe { std::mem::transmute(loop_page.base_va() as usize) };
    assert_eq!(
        f_loop(),
        1275,
        "触达 max_insns=20 后仅停录，函数仍须完整算完并返回 1275"
    );
    assert_eq!(
        *captured_insns.lock().unwrap(),
        20,
        "录制指令数应精确截断在 max_insns=20"
    );

    // 3) 地址重叠 Hook 必须被拒绝
    assert!(
        rt.install_hook(
            "overlap",
            loop_page.base_va() + 8,
            loop_page.base_va(),
            Some(4),
            loop_page.is_jit
        )
        .is_err(),
        "重叠地址安装第二个 Hook 必须报错拒绝"
    );

    rt.uninstall_hook(loop_hook).unwrap();
    rt.reset_for_tests().unwrap();
}

#[test]
fn test_hybrid_reentry_guard_and_skip_hits() {
    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let rt = HybridRuntime::global();
    rt.reset_for_tests().unwrap();

    // 1) 默认 skip_reentrant=true：外层模拟执行 -> 回调原生 -> 重入同一 Hook 时必须直通原生回退，
    //    仅产出 1 份 Trace 且结果与原生递归完全一致！
    let code_page = JitCodePage::from_asm(
        r#"
        stp x29, x30, [sp, #-32]!
        mov x29, sp
        stp x19, x20, [sp, #16]

        mov x19, x0
        cbnz x19, recurse
        mov x0, #10
        b done
    recurse:
        mov x0, x19
        mov x20, x1
        mov x1, x2
        blr x20
        add x0, x0, x19
    done:
        ldp x19, x20, [sp, #16]
        ldp x29, x30, [sp], #32
        ret
        "#,
    );

    let trace_hits = Arc::new(Mutex::new(Vec::<u64>::new()));
    let th_clone = Arc::clone(&trace_hits);
    rt.set_config(HybridConfig {
        trace_level: TraceLevel::Fast,
        skip_hits: 1, // 跳过首次调用（模拟绕开一次性的 C++ 静态初始化）
        max_hits: 2,  // 仅录制第 2、3 次顶层调用
        skip_reentrant: true,
        ..Default::default()
    });
    rt.set_trace_sink(Some(Arc::new(move |ev| {
        th_clone.lock().unwrap().push(ev.hit_index);
    })));
    rt.register_emulated_module(
        "libguard_test.so",
        code_page.base_va(),
        code_page.end_va(),
        vec![(code_page.base_va(), code_page.end_va())],
    );
    let hook_id = rt
        .install_hook(
            "guarded_rec",
            code_page.base_va(),
            code_page.base_va(),
            Some(2),
            code_page.is_jit,
        )
        .expect("install guarded hook");

    type RecFn = extern "C" fn(u64, *const c_void, u64) -> u64;
    let fn_va = code_page.base_va();
    let f: RecFn = unsafe { std::mem::transmute(fn_va as usize) };

    // 第 1 次顶层调用：命中 skip_hits=1，全程原生执行（0 份 trace）
    assert_eq!(f(3, native_reenter_callback as *const c_void, fn_va), 16);
    assert_eq!(trace_hits.lock().unwrap().len(), 0);

    // 第 2 次顶层调用：进入模拟（hit_index=1），内部 3 层同 Hook 重入全部自动直通原生回退
    assert_eq!(f(3, native_reenter_callback as *const c_void, fn_va), 16);
    assert_eq!(*trace_hits.lock().unwrap(), vec![1]);

    // 第 3 次顶层调用：进入模拟（hit_index=2）
    assert_eq!(f(2, native_reenter_callback as *const c_void, fn_va), 13);
    assert_eq!(*trace_hits.lock().unwrap(), vec![1, 2]);

    // 第 4 次顶层调用：超过 max_hits=2，自动原生回退
    assert_eq!(f(3, native_reenter_callback as *const c_void, fn_va), 16);
    assert_eq!(*trace_hits.lock().unwrap(), vec![1, 2]);

    rt.uninstall_hook(hook_id).unwrap();
    rt.reset_for_tests().unwrap();
}

#[test]
fn test_recording_switch_start_paused_stop_and_reset_via_control_file() {
    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let rt = HybridRuntime::global();
    rt.reset_for_tests().unwrap();

    let tmp_dir =
        std::env::temp_dir().join(format!("runidbg_ctrl_switch_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let ctrl_path = tmp_dir.join("control");

    let code_page = JitCodePage::from_asm(
        r#"
        add x0, x0, x1
        add x0, x0, #7
        ret
        "#,
    );

    let trace_hits = Arc::new(Mutex::new(Vec::<u64>::new()));
    let th_clone = Arc::clone(&trace_hits);
    rt.set_config(HybridConfig {
        trace_level: TraceLevel::Fast,
        skip_hits: 1,
        max_hits: 2,
        start_paused: true,
        control_file: ctrl_path.to_string_lossy().into_owned(),
        ..Default::default()
    });
    rt.set_trace_sink(Some(Arc::new(move |ev| {
        th_clone.lock().unwrap().push(ev.hit_index);
    })));
    rt.register_emulated_module(
        "libswitch_test.so",
        code_page.base_va(),
        code_page.end_va(),
        vec![(code_page.base_va(), code_page.end_va())],
    );
    let hook_id = rt
        .install_hook(
            "add_seven",
            code_page.base_va(),
            code_page.base_va(),
            Some(2),
            code_page.is_jit,
        )
        .expect("install switch hook");

    type AddFn = extern "C" fn(u64, u64) -> u64;
    let f: AddFn = unsafe { std::mem::transmute(code_page.base_va() as usize) };

    // 1. start_paused=true：调用全部走原生，不消耗 skip_hits/max_hits，0 份 trace
    assert!(!rt.is_recording());
    assert_eq!(f(10, 20), 37);
    assert_eq!(f(1, 2), 10);
    assert!(trace_hits.lock().unwrap().is_empty());

    // 2. 写入 `start`：立即开始录制（第 1 次触发 skip_hits=1 走原生，第 2 次开始产出 hit 1）
    std::fs::write(&ctrl_path, "start\n").unwrap();
    rt.poll_recording_switch_now();
    assert!(rt.is_recording());
    assert_eq!(f(10, 20), 37); // skip_hits=1
    assert!(trace_hits.lock().unwrap().is_empty());
    assert_eq!(f(10, 20), 37); // hit 1
    assert_eq!(*trace_hits.lock().unwrap(), vec![1]);

    // 3. 写入 `stop`：暂停录制，不消耗剩余的 max_hits
    std::fs::write(&ctrl_path, "stop\n").unwrap();
    rt.poll_recording_switch_now();
    assert!(!rt.is_recording());
    assert_eq!(f(5, 6), 18);
    assert_eq!(*trace_hits.lock().unwrap(), vec![1]);

    // 4. 再次 `start`：恢复录制并耗尽剩余 max_hits（hit 2），随后自动停录
    std::fs::write(&ctrl_path, "start\n").unwrap();
    rt.poll_recording_switch_now();
    assert_eq!(f(5, 6), 18); // hit 2
    assert_eq!(f(5, 6), 18); // 已达 max_hits=2，走原生
    assert_eq!(*trace_hits.lock().unwrap(), vec![1, 2]);

    // 5. 写入 `reset`：重置计数（保留已越过的 skip_hits）并重新开启录制，下一次立即产出 hit 1
    std::fs::write(&ctrl_path, "reset\n").unwrap();
    rt.poll_recording_switch_now();
    assert!(rt.is_recording());
    assert_eq!(f(3, 4), 14); // 立即产出新一轮 hit 1
    assert_eq!(*trace_hits.lock().unwrap(), vec![1, 2, 1]);

    // 6. 删除控制文件：回退到 start_paused=true 默认态（OFF）
    std::fs::remove_file(&ctrl_path).unwrap();
    rt.poll_recording_switch_now();
    assert!(!rt.is_recording());
    assert_eq!(f(3, 4), 14);
    assert_eq!(*trace_hits.lock().unwrap(), vec![1, 2, 1]);

    rt.uninstall_hook(hook_id).unwrap();
    rt.reset_for_tests().unwrap();
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_mid_emulation_error_flushes_partial_trace_and_never_returns_incoming_x0() {
    use runidbg_zygisk::config::ErrorFallbackPolicy;
    use std::sync::atomic::{AtomicU64, Ordering};

    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let rt = HybridRuntime::global();
    rt.reset_for_tests().unwrap();

    // 计数辅助函数：第 1 次调用返回 1（触发模拟内的 svc #0 故意失败），第 2 次调用返回 0（原生回退正常返回 0xCAFEBABE）
    static CALL_SEQ: AtomicU64 = AtomicU64::new(0);
    extern "C" fn step_counter_helper() -> u64 {
        CALL_SEQ.fetch_add(1, Ordering::SeqCst)
    }

    // uint64_t target(uint64_t fake_jni_env, void *helper_fn)
    // - 模拟中第 1 次调 helper_fn 返回 0 -> 走 svc #0（svc_handler 故意返回 Err 模拟中途失败）
    // - 原生回退第 2 次调 helper_fn 返回 1 -> 返回合法值 0xCAFEBABE（绝不把 X0=fake_jni_env 冒充返回值！）
    let code_page = JitCodePage::from_asm(
        r#"
        stp x29, x30, [sp, #-32]!
        mov x29, sp
        stp x19, x20, [sp, #16]

        mov x19, x0
        mov x20, x1
        blr x20
        cbnz x0, native_ok

        mov x8, #9999
        svc #0

    native_ok:
        movz x0, #0xbabe
        movk x0, #0xcafe, lsl #16
        ldp x19, x20, [sp, #16]
        ldp x29, x30, [sp], #32
        ret
        "#,
    );

    let captured_notes = Arc::new(Mutex::new(Vec::<String>::new()));
    let notes_c = Arc::clone(&captured_notes);
    let setup_common = |error_fallback: ErrorFallbackPolicy, shadow_return: bool| {
        rt.reset_for_tests().unwrap();
        notes_c.lock().unwrap().clear();
        CALL_SEQ.store(0, Ordering::SeqCst);
        rt.set_config(HybridConfig {
            trace_level: TraceLevel::RegDelta,
            max_hits: 4,
            error_fallback,
            shadow_return,
            ..Default::default()
        });
        rt.set_svc_handler(Some(Arc::new(|_args| {
            Err("simulated mid-call unicorn failure".to_string())
        })));
        let notes_sink = Arc::clone(&captured_notes);
        rt.set_trace_sink(Some(Arc::new(move |ev| {
            let note = ev.info.note.clone().unwrap_or_default();
            notes_sink.lock().unwrap().push(note);
        })));
        rt.register_emulated_module(
            "libjni_err_test.so",
            code_page.base_va(),
            code_page.end_va(),
            vec![(code_page.base_va(), code_page.end_va())],
        );
        rt.install_hook(
            "MS_a",
            code_page.base_va(),
            code_page.base_va(),
            Some(4),
            code_page.is_jit,
        )
        .expect("install MS_a hook")
    };

    type FakeJniFn = extern "C" fn(u64, *const c_void) -> u64;
    let f: FakeJniFn = unsafe { std::mem::transmute(code_page.base_va() as usize) };
    let fake_jni_env = 0xDEAD_BEEF_1234_5678u64;

    // 1. ErrorFallbackPolicy::Native（默认）：中途失败必须刷出部分 .rtrace（带 status=ERROR）且尾跳原生返回 0xCAFEBABE
    let h1 = setup_common(ErrorFallbackPolicy::Native, false);
    let ret1 = f(fake_jni_env, step_counter_helper as *const c_void);
    assert_eq!(
        ret1, 0xCAFE_BABE,
        "Native 回退策略必须重跑原生返回 0xCAFEBABE，绝不能返回入口 JNIEnv* (0x{fake_jni_env:x})"
    );
    {
        let notes = captured_notes.lock().unwrap();
        assert_eq!(notes.len(), 1, "中途失败也必须刷出已录制的部分 .rtrace");
        assert!(
            notes[0].contains("status=ERROR"),
            "部分 .rtrace note 应标记 status=ERROR: {}",
            notes[0]
        );
    }
    rt.uninstall_hook(h1).unwrap();

    // 2. ErrorFallbackPolicy::Null：不重跑原函数，显式清零 X0 返回 0（绝不返回 fake_jni_env）
    let h2 = setup_common(ErrorFallbackPolicy::Null, false);
    let ret2 = f(fake_jni_env, step_counter_helper as *const c_void);
    assert_eq!(
        ret2, 0,
        "Null 回退策略必须显式清零 X0，绝不能返回入口 JNIEnv*"
    );
    assert_eq!(CALL_SEQ.load(Ordering::SeqCst), 1, "Null 策略不应重跑原生");
    assert_eq!(captured_notes.lock().unwrap().len(), 1);
    rt.uninstall_hook(h2).unwrap();

    // 3. shadow_return=true 调试模式：正常模拟仅落盘 .rtrace，返回值始终由原生重跑产生
    let h3 = setup_common(ErrorFallbackPolicy::Native, true);
    CALL_SEQ.store(1, Ordering::SeqCst); // 让模拟和原生均走 native_ok 分支
    let ret3 = f(fake_jni_env, step_counter_helper as *const c_void);
    assert_eq!(ret3, 0xCAFE_BABE);
    assert_eq!(
        CALL_SEQ.load(Ordering::SeqCst),
        3,
        "shadow_return=true 应先模拟执行一次（+1）再原生重跑一次（+1）"
    );
    {
        let notes = captured_notes.lock().unwrap();
        assert_eq!(notes.len(), 1);
        assert!(!notes[0].contains("status=ERROR"));
    }
    rt.uninstall_hook(h3).unwrap();
    rt.reset_for_tests().unwrap();
}

#[cfg(not(feature = "qbdi"))]
#[test]
fn test_qbdi_config_graceful_fallback_without_feature() {
    use runidbg_zygisk::config::TraceBackend;

    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let rt = HybridRuntime::global();
    rt.reset_for_tests().unwrap();

    let code_page = JitCodePage::from_asm(
        r#"
        add x0, x0, x1
        add x0, x0, #13
        ret
        "#,
    );

    let captured: Arc<Mutex<Vec<TraceOutputEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let cap_clone = Arc::clone(&captured);
    rt.set_config(HybridConfig {
        backend: TraceBackend::Qbdi,
        trace_level: TraceLevel::Fast,
        max_insns: 1000,
        max_hits: 2,
        ..Default::default()
    });
    rt.set_trace_sink(Some(Arc::new(move |ev| {
        cap_clone.lock().unwrap().push(ev);
    })));
    rt.register_emulated_module(
        "libfallback_qbdi.so",
        code_page.base_va(),
        code_page.end_va(),
        vec![(code_page.base_va(), code_page.end_va())],
    );
    let hook_id = rt
        .install_hook(
            "add13",
            code_page.base_va(),
            code_page.base_va(),
            Some(2),
            code_page.is_jit,
        )
        .expect("install add13 hook");

    type AddFn = extern "C" fn(u64, u64) -> u64;
    let f: AddFn = unsafe { std::mem::transmute(code_page.base_va() as usize) };
    assert_eq!(f(10, 20), 43);
    {
        let evs = captured.lock().unwrap();
        assert_eq!(evs.len(), 1);
        assert!(
            evs[0]
                .info
                .note
                .as_deref()
                .unwrap_or("")
                .contains("backend=unicorn"),
            "未编入 qbdi feature 时应自动降级至 unicorn 后端: {:?}",
            evs[0].info.note
        );
    }

    rt.uninstall_hook(hook_id).unwrap();
    rt.reset_for_tests().unwrap();
}

#[cfg(feature = "qbdi")]
#[test]
fn test_qbdi_e2e_trace_mem_hle_and_decompile_parity() {
    use runidbg_zygisk::config::TraceBackend;

    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let rt = HybridRuntime::global();
    rt.reset_for_tests().unwrap();

    // 与 Unicorn E2E 完全相同的 ARM64 目标函数：调用真实 malloc/memcpy/gettimeofday/free + 算术变换
    let code_page = JitCodePage::from_asm(
        r#"
        stp x29, x30, [sp, #-80]!
        mov x29, sp
        stp x19, x20, [sp, #16]
        stp x21, x22, [sp, #32]
        stp x23, x24, [sp, #48]

        mov x19, x0              // a
        mov x20, x1              // b
        mov x21, x3              // memcpy
        mov x22, x4              // free
        mov x23, x5              // gettimeofday

        mov x0, #64
        blr x2
        mov x24, x0              // heap_ptr

        mov x9, #0x1234
        eor x10, x19, x9
        add x11, x20, x20, lsl #2   // b * 5
        str x10, [sp, #64]
        str x11, [sp, #72]

        mov x0, x24
        add x1, sp, #64
        mov x2, #16
        blr x21

        add x0, sp, #64
        mov x1, #0
        blr x23

        ldr x12, [x24, #0]
        ldr x13, [x24, #8]
        add x19, x12, x13
        mov x14, #0x99
        eor x19, x19, x14

        mov x0, x24
        blr x22

        mov x0, x19
        ldp x23, x24, [sp, #48]
        ldp x21, x22, [sp, #32]
        ldp x19, x20, [sp, #16]
        ldp x29, x30, [sp], #80
        ret
        "#,
    );

    let captured: Arc<Mutex<Vec<TraceOutputEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let cap_clone = Arc::clone(&captured);
    rt.set_config(HybridConfig {
        backend: TraceBackend::Qbdi,
        trace_level: TraceLevel::Full,
        max_insns: 100_000,
        max_hits: 4,
        ..Default::default()
    });
    rt.set_trace_sink(Some(Arc::new(move |ev| {
        cap_clone.lock().unwrap().push(ev);
    })));
    rt.register_emulated_module(
        "libqbdi_demo.so",
        code_page.base_va(),
        code_page.end_va(),
        vec![(code_page.base_va(), code_page.end_va())],
    );
    let hook_id = rt
        .install_hook(
            "qbdi_demo_compute",
            code_page.base_va(),
            code_page.base_va(),
            Some(4),
            code_page.is_jit,
        )
        .expect("install_hook failed");

    type TargetFn =
        extern "C" fn(u64, u64, *const c_void, *const c_void, *const c_void, *const c_void) -> u64;
    let f: TargetFn = unsafe { std::mem::transmute(code_page.base_va() as usize) };
    let a = 0x1000_2000u64;
    let b = 0x0000_0042u64;
    let expected = ((a ^ 0x1234).wrapping_add(b.wrapping_mul(5))) ^ 0x99;

    // 连续调用 2 次：验证首次冷编译 + 二次热代码缓存复用均返回完全一致的结果
    for _ in 0..2 {
        let ret = f(
            a,
            b,
            libc::malloc as *const c_void,
            libc::memcpy as *const c_void,
            libc::free as *const c_void,
            libc::gettimeofday as *const c_void,
        );
        assert_eq!(ret, expected, "QBDI 执行结果必须与原生完全一致");
    }

    let events = captured.lock().unwrap().clone();
    assert_eq!(events.len(), 2);
    let ev = &events[0];
    assert!(
        ev.info
            .note
            .as_deref()
            .unwrap_or("")
            .contains("backend=qbdi"),
        "note 必须标明 backend=qbdi: {:?}",
        ev.info.note
    );
    assert!(
        ev.info.idx_insns >= 25,
        "应录到完整指令序列: {}",
        ev.info.idx_insns
    );
    assert!(
        ev.info.has_ext && ev.info.ext_events > 0,
        "Full 模式必须产出访存与 HLE 扩展流"
    );
    assert!(
        ev.escapes >= 4,
        "应捕获 malloc/memcpy/gettimeofday/free 至少 4 次外部转移"
    );

    // 落盘验证下游 TraceReader + HLE + decompile v2 全链路无缝兼容
    let rtrace_path =
        std::env::temp_dir().join(format!("runidbg_qbdi_e2e_{}.rtrace", std::process::id()));
    std::fs::write(&rtrace_path, &ev.rtrace_bytes).unwrap();
    let reader = TraceReader::open(&rtrace_path, None).expect("TraceReader::open QBDI .rtrace");
    let _ = std::fs::remove_file(&rtrace_path);

    assert!(reader.len() >= 25);
    // 验证所有录制 PC 均落在目标函数真实地址区间内（序言精确还原至 base_va，零 fallback_addr 泄漏）
    let first_pc = { reader.get(0).expect("first trace record").pc };
    assert_eq!(
        first_pc,
        code_page.base_va(),
        "首条录制指令必须精确映射回目标函数入口 PC"
    );
    for idx in 0..reader.len() {
        let rec_pc = { reader.get(idx).expect("trace record").pc };
        assert!(
            rec_pc >= code_page.base_va() && rec_pc < code_page.end_va(),
            "不允许回退跳板 PC 泄漏进 .rtrace: idx={idx} pc=0x{:x}",
            rec_pc
        );
    }
    // 校验二次热代码缓存复用结果一致
    assert_eq!(events[1].info.idx_insns, ev.info.idx_insns);
    assert!(events[1]
        .info
        .note
        .as_deref()
        .unwrap_or("")
        .contains("backend=qbdi"));

    let hles = reader.hle_events();
    let hle_ops: Vec<&str> = hles.iter().map(|h| h.op).collect();
    assert!(
        hle_ops.contains(&"malloc"),
        "QBDI HLE 列表应包含 malloc，实际: {hle_ops:?}"
    );
    assert!(
        hle_ops.contains(&"memcpy") || hle_ops.contains(&"memmove"),
        "QBDI HLE 列表应包含 memcpy/memmove，实际: {hle_ops:?}"
    );
    assert!(
        hle_ops.contains(&"gettimeofday"),
        "QBDI HLE 列表应包含 gettimeofday，实际: {hle_ops:?}"
    );
    assert!(
        hle_ops.contains(&"free"),
        "QBDI HLE 列表应包含 free，实际: {hle_ops:?}"
    );

    let last_idx = reader.len() - 1;
    let decomp = reader.decompile_slice(
        &TaintSeed::Reg { reg_id: 0 },
        &DecompileOptions {
            anchor_idx: Some(last_idx),
            ..Default::default()
        },
    );
    assert_eq!(
        decomp.verified,
        Some(true),
        "QBDI 录制的 .rtrace 必须通过 decompile v2 动态等价校验: {:?}",
        decomp
    );

    rt.uninstall_hook(hook_id).unwrap();
    rt.reset_for_tests().unwrap();
}

#[cfg(feature = "qbdi")]
#[test]
fn test_qbdi_stack_args_neon_and_max_insns_lossless() {
    use runidbg_zygisk::config::TraceBackend;

    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let rt = HybridRuntime::global();
    rt.reset_for_tests().unwrap();

    // 1) 10 个整型参数（后 2 个经栈传递）求和验证
    let stack_neon_page = JitCodePage::from_asm(
        r#"
        ldr x9, [sp, #0]
        ldr x10, [sp, #8]
        add x0, x0, x1
        add x0, x0, x2
        add x0, x0, x3
        add x0, x0, x4
        add x0, x0, x5
        add x0, x0, x6
        add x0, x0, x7
        add x0, x0, x9
        add x0, x0, x10
        ret
        "#,
    );
    let captured: Arc<Mutex<Vec<TraceOutputEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let cap_clone = Arc::clone(&captured);
    rt.set_config(HybridConfig {
        backend: TraceBackend::Qbdi,
        trace_level: TraceLevel::Full,
        max_insns: 1000,
        max_hits: 2,
        ..Default::default()
    });
    rt.set_trace_sink(Some(Arc::new(move |ev| {
        cap_clone.lock().unwrap().push(ev);
    })));
    rt.register_emulated_module(
        "libqbdi_stack.so",
        stack_neon_page.base_va(),
        stack_neon_page.end_va(),
        vec![(stack_neon_page.base_va(), stack_neon_page.end_va())],
    );
    let h1 = rt
        .install_hook(
            "sum10",
            stack_neon_page.base_va(),
            stack_neon_page.base_va(),
            Some(2),
            stack_neon_page.is_jit,
        )
        .expect("install sum10");
    type Sum10Fn = extern "C" fn(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64) -> u64;
    let f10: Sum10Fn = unsafe { std::mem::transmute(stack_neon_page.base_va() as usize) };
    assert_eq!(f10(1, 2, 3, 4, 5, 6, 7, 8, 9, 10), 55);
    assert_eq!(captured.lock().unwrap().len(), 1);
    rt.uninstall_hook(h1).unwrap();

    // 2) 128-bit NEON Q0/Q1 入参 -> 逃逸原生 NEON 函数 -> Q0 返回值位精确
    let neon_page = JitCodePage::from_asm(
        r#"
        stp x29, x30, [sp, #-16]!
        mov x29, sp
        blr x0
        ldp x29, x30, [sp], #16
        ret
        "#,
    );
    rt.register_emulated_module(
        "libqbdi_neon.so",
        neon_page.base_va(),
        neon_page.end_va(),
        vec![(neon_page.base_va(), neon_page.end_va())],
    );
    let h_neon = rt
        .install_hook(
            "qbdi_neon_bridge",
            neon_page.base_va(),
            neon_page.base_va(),
            Some(4),
            neon_page.is_jit,
        )
        .expect("install qbdi neon hook");
    #[allow(improper_ctypes_definitions)]
    type NeonBridgeFn = extern "C" fn(
        *const c_void,
        std::arch::aarch64::uint64x2_t,
        std::arch::aarch64::uint64x2_t,
    ) -> std::arch::aarch64::uint64x2_t;
    let nf: NeonBridgeFn = unsafe { std::mem::transmute(neon_page.base_va() as usize) };
    unsafe {
        let a_arr = [0x0123_4567_89AB_CDEFu64, 0xFEDC_BA98_7654_3210u64];
        let b_arr = [0x1111_2222_3333_4444u64, 0x5555_6666_7777_8888u64];
        let va = std::arch::aarch64::vld1q_u64(a_arr.as_ptr());
        let vb = std::arch::aarch64::vld1q_u64(b_arr.as_ptr());
        let out = nf(native_neon_xor_helper as *const c_void, va, vb);
        let mut out_arr = [0u64; 2];
        std::arch::aarch64::vst1q_u64(out_arr.as_mut_ptr(), out);
        assert_eq!(
            out_arr[0],
            a_arr[0] ^ b_arr[0],
            "QBDI NEON Q0 低 64 位位精确"
        );
        assert_eq!(
            out_arr[1],
            a_arr[1] ^ b_arr[1],
            "QBDI NEON Q0 高 64 位位精确"
        );
    }
    rt.uninstall_hook(h_neon).unwrap();

    // 3) max_insns=20 无损停录：停录后函数仍完整算完 1..=50 = 1275
    rt.reset_for_tests().unwrap();
    let loop_page = JitCodePage::from_asm(
        r#"
        stp x29, x30, [sp, #-16]!
        mov x29, sp
        mov x9, #0
        mov x10, #1
    loop_top:
        add x9, x9, x10
        add x10, x10, #1
        cmp x10, #51
        b.lt loop_top
        mov x0, x9
        ldp x29, x30, [sp], #16
        ret
        "#,
    );
    let captured_insns = Arc::new(Mutex::new(0usize));
    let ci_clone = Arc::clone(&captured_insns);
    rt.set_config(HybridConfig {
        backend: TraceBackend::Qbdi,
        trace_level: TraceLevel::Fast,
        max_insns: 20,
        max_hits: 4,
        ..Default::default()
    });
    rt.set_trace_sink(Some(Arc::new(move |ev| {
        *ci_clone.lock().unwrap() = ev.info.idx_insns;
    })));
    rt.register_emulated_module(
        "libqbdi_loop.so",
        loop_page.base_va(),
        loop_page.end_va(),
        vec![(loop_page.base_va(), loop_page.end_va())],
    );
    let h2 = rt
        .install_hook(
            "qbdi_sum50",
            loop_page.base_va(),
            loop_page.base_va(),
            Some(4),
            loop_page.is_jit,
        )
        .expect("install qbdi_sum50");
    type NoArgFn = extern "C" fn() -> u64;
    let f_loop: NoArgFn = unsafe { std::mem::transmute(loop_page.base_va() as usize) };
    assert_eq!(f_loop(), 1275);
    assert_eq!(*captured_insns.lock().unwrap(), 20);
    rt.uninstall_hook(h2).unwrap();
    rt.reset_for_tests().unwrap();
}

#[cfg(feature = "qbdi")]
#[test]
fn test_qbdi_multithreading_and_reentrancy() {
    use runidbg_zygisk::config::TraceBackend;

    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let rt = HybridRuntime::global();
    rt.reset_for_tests().unwrap();

    // 4 线程并发命中同一 QBDI Hook（验证 thread_local! QBDI::VM 池零竞争）
    let code_page = JitCodePage::from_asm(
        r#"
        stp x29, x30, [sp, #-16]!
        mov x29, sp
        mul x9, x0, x0
        add x0, x9, x1
        ldp x29, x30, [sp], #16
        ret
        "#,
    );
    let count = Arc::new(Mutex::new(0usize));
    let cnt_clone = Arc::clone(&count);
    rt.set_config(HybridConfig {
        backend: TraceBackend::Qbdi,
        trace_level: TraceLevel::RegDelta,
        max_insns: 10_000,
        max_hits: 16,
        ..Default::default()
    });
    rt.set_trace_sink(Some(Arc::new(move |_| {
        *cnt_clone.lock().unwrap() += 1;
    })));
    rt.register_emulated_module(
        "libqbdi_mt.so",
        code_page.base_va(),
        code_page.end_va(),
        vec![(code_page.base_va(), code_page.end_va())],
    );
    let h = rt
        .install_hook(
            "qbdi_mt_fn",
            code_page.base_va(),
            code_page.base_va(),
            Some(16),
            code_page.is_jit,
        )
        .expect("install mt hook");

    let fn_va = code_page.base_va();
    let handles: Vec<_> = (0u64..4)
        .map(|tid| {
            std::thread::spawn(move || {
                type MtFn = extern "C" fn(u64, u64) -> u64;
                let f: MtFn = unsafe { std::mem::transmute(fn_va as usize) };
                for iter in 0u64..4 {
                    let x = tid * 10 + iter;
                    let y = iter + 3;
                    assert_eq!(f(x, y), x * x + y);
                }
            })
        })
        .collect();
    for th in handles {
        th.join().unwrap();
    }
    assert_eq!(*count.lock().unwrap(), 16);

    rt.uninstall_hook(h).unwrap();
    rt.reset_for_tests().unwrap();

    // 2) 嵌套重入（skip_reentrant=false）：通过 native_reenter_callback 递归命中同一 QBDI Hook
    let rec_page = JitCodePage::from_asm(
        r#"
        stp x29, x30, [sp, #-32]!
        mov x29, sp
        stp x19, x20, [sp, #16]

        mov x19, x0
        cbnz x19, rec_go
        mov x0, #10
        b rec_done
    rec_go:
        mov x0, x19
        mov x20, x1
        mov x1, x2
        blr x20
        add x0, x0, x19
    rec_done:
        ldp x19, x20, [sp, #16]
        ldp x29, x30, [sp], #32
        ret
        "#,
    );
    let rec_traces = Arc::new(Mutex::new(0usize));
    let rt_clone = Arc::clone(&rec_traces);
    rt.set_config(HybridConfig {
        backend: TraceBackend::Qbdi,
        trace_level: TraceLevel::Fast,
        max_hits: 0,
        skip_reentrant: false,
        max_reentry_depth: 8,
        ..Default::default()
    });
    rt.set_trace_sink(Some(Arc::new(move |_| {
        *rt_clone.lock().unwrap() += 1;
    })));
    rt.register_emulated_module(
        "libqbdi_rec.so",
        rec_page.base_va(),
        rec_page.end_va(),
        vec![(rec_page.base_va(), rec_page.end_va())],
    );
    let h_rec = rt
        .install_hook(
            "qbdi_recursive_fn",
            rec_page.base_va(),
            rec_page.base_va(),
            Some(0),
            rec_page.is_jit,
        )
        .expect("install rec hook");
    type RecFn = extern "C" fn(u64, *const c_void, u64) -> u64;
    let f_rec: RecFn = unsafe { std::mem::transmute(rec_page.base_va() as usize) };
    // rec(3) = 3 + rec(2) = 3 + 2 + rec(1) = 3 + 2 + 1 + rec(0) = 3 + 2 + 1 + 10 = 16
    assert_eq!(
        f_rec(
            3,
            native_reenter_callback as *const c_void,
            rec_page.base_va()
        ),
        16
    );
    assert_eq!(
        *rec_traces.lock().unwrap(),
        4,
        "4 层递归调用应各自租借独立 QBDI VM 并产出 4 份 trace"
    );

    rt.uninstall_hook(h_rec).unwrap();
    rt.reset_for_tests().unwrap();
}

#[cfg(feature = "qbdi")]
#[test]
fn test_qbdi_svc_interception_exit_and_error_fallback() {
    use runidbg_zygisk::config::{ErrorFallbackPolicy, TraceBackend};
    use runidbg_zygisk::hybrid::SvcResult;

    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let rt = HybridRuntime::global();
    rt.reset_for_tests().unwrap();

    // 1) SVC #0 在 stealth=false 下也必须走 svc_handler：
    //    返回 0x100 并精确推进至 svc+4（执行 add x0, x0, #7 -> 0x107）
    let svc_page = JitCodePage::from_asm(
        r#"
        stp x29, x30, [sp, #-16]!
        mov x29, sp
        mov x8, #172
        svc #0
        add x0, x0, #7
        ldp x29, x30, [sp], #16
        ret
        "#,
    );
    let svc_hits = Arc::new(Mutex::new(0u64));
    let sh_clone = Arc::clone(&svc_hits);
    rt.set_svc_handler(Some(Arc::new(move |args| {
        *sh_clone.lock().unwrap() += 1;
        assert_eq!(args.nr, 172);
        Ok(SvcResult {
            ret_x0: 0x100,
            hle_event: None,
            memory_mutated: false,
            terminate_emulation: false,
        })
    })));
    rt.set_config(HybridConfig {
        backend: TraceBackend::Qbdi,
        trace_level: TraceLevel::RegDelta,
        stealth: false, // 显式关闭 stealth，验证 svc_handler 仍正常生效
        max_hits: 4,
        ..Default::default()
    });
    rt.register_emulated_module(
        "libqbdi_svc.so",
        svc_page.base_va(),
        svc_page.end_va(),
        vec![(svc_page.base_va(), svc_page.end_va())],
    );
    let h1 = rt
        .install_hook(
            "qbdi_svc_fn",
            svc_page.base_va(),
            svc_page.base_va(),
            Some(4),
            svc_page.is_jit,
        )
        .expect("install qbdi svc hook");
    type NoArgFn = extern "C" fn() -> u64;
    let f1: NoArgFn = unsafe { std::mem::transmute(svc_page.base_va() as usize) };
    assert_eq!(
        f1(),
        0x107,
        "QBDI BREAK_TO_VM 必须推进至 svc+4 而不跳过后续指令"
    );
    assert_eq!(*svc_hits.lock().unwrap(), 1);
    rt.uninstall_hook(h1).unwrap();

    // 2) SYS_EXIT 优雅终止 + shadow_return=true：刷出 .rtrace 且绝不重跑原生杀进程
    rt.reset_for_tests().unwrap();
    let exit_events = Arc::new(Mutex::new(Vec::<TraceOutputEvent>::new()));
    let ee_clone = Arc::clone(&exit_events);
    rt.set_trace_sink(Some(Arc::new(move |ev| {
        ee_clone.lock().unwrap().push(ev);
    })));
    rt.set_svc_handler(Some(Arc::new(|_| {
        Ok(SvcResult {
            ret_x0: 0x42,
            hle_event: None,
            memory_mutated: false,
            terminate_emulation: true,
        })
    })));
    rt.set_config(HybridConfig {
        backend: TraceBackend::Qbdi,
        trace_level: TraceLevel::Fast,
        shadow_return: true,
        stealth: false,
        max_hits: 2,
        ..Default::default()
    });
    rt.register_emulated_module(
        "libqbdi_exit.so",
        svc_page.base_va(),
        svc_page.end_va(),
        vec![(svc_page.base_va(), svc_page.end_va())],
    );
    let h2 = rt
        .install_hook(
            "qbdi_exit_fn",
            svc_page.base_va(),
            svc_page.base_va(),
            Some(2),
            svc_page.is_jit,
        )
        .expect("install qbdi exit hook");
    assert_eq!(
        f1(),
        0,
        "TerminatedByExit + shadow_return 应安全返回 0 而不重跑原生"
    );
    assert_eq!(exit_events.lock().unwrap().len(), 1);
    rt.uninstall_hook(h2).unwrap();

    // 3) 中途 svc_handler 返回 Err + ErrorFallbackPolicy::Null：刷出 status=ERROR 部分 trace 并返回 0
    rt.reset_for_tests().unwrap();
    let err_events = Arc::new(Mutex::new(Vec::<TraceOutputEvent>::new()));
    let er_clone = Arc::clone(&err_events);
    rt.set_trace_sink(Some(Arc::new(move |ev| {
        er_clone.lock().unwrap().push(ev);
    })));
    rt.set_svc_handler(Some(Arc::new(|_| {
        Err("simulated qbdi svc failure".to_string())
    })));
    rt.set_config(HybridConfig {
        backend: TraceBackend::Qbdi,
        trace_level: TraceLevel::RegDelta,
        error_fallback: ErrorFallbackPolicy::Null,
        stealth: false,
        max_hits: 2,
        ..Default::default()
    });
    rt.register_emulated_module(
        "libqbdi_err.so",
        svc_page.base_va(),
        svc_page.end_va(),
        vec![(svc_page.base_va(), svc_page.end_va())],
    );
    let h3 = rt
        .install_hook(
            "qbdi_err_fn",
            svc_page.base_va(),
            svc_page.base_va(),
            Some(2),
            svc_page.is_jit,
        )
        .expect("install qbdi err hook");
    type OneArgFn = extern "C" fn(u64) -> u64;
    let f3: OneArgFn = unsafe { std::mem::transmute(svc_page.base_va() as usize) };
    assert_eq!(
        f3(0xDEAD_BEEF),
        0,
        "ErrorFallbackPolicy::Null 严禁将入参 X0 冒充返回值"
    );
    let errs = err_events.lock().unwrap();
    assert_eq!(errs.len(), 1);
    assert!(
        errs[0]
            .info
            .note
            .as_deref()
            .unwrap_or("")
            .contains("status=ERROR"),
        "中途出错必须落盘带 status=ERROR 的部分 trace: {:?}",
        errs[0].info.note
    );

    rt.uninstall_hook(h3).unwrap();
    rt.reset_for_tests().unwrap();
}

#[cfg(feature = "qbdi")]
#[test]
fn test_qbdi_pc_relative_prologue_self_recursion_and_cache_invalidation() {
    use runidbg_zygisk::config::TraceBackend;

    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let rt = HybridRuntime::global();
    rt.reset_for_tests().unwrap();

    // 1) 前 16B 序言包含 PC 相对指令（cbz + adrp）且会直接自递归 `bl self_rec`：
    //    sum_rec(n): if n == 0 { 0 } else { n + sum_rec(n - 1) }
    //    验证：
    //    a) good64 展开 cbz/adrp 后，.rtrace 中所有 PC 仍精确位于 [base_va, end_va) 且无合成跳板泄漏；
    //    b) 默认 skip_reentrant=true 下模块内自递归通过 BREAK_TO_VM 无缝走 fallback_addr，完整录制全部递归帧！
    let rec_page = JitCodePage::from_asm(
        r#"
    self_rec:
        cbz x0, base_case
        adrp x9, #0
        stp x29, x30, [sp, #-32]!
        mov x29, sp
        str x0, [sp, #16]
        sub x0, x0, #1
        bl self_rec
        ldr x1, [sp, #16]
        add x0, x0, x1
        ldp x29, x30, [sp], #32
        ret
    base_case:
        mov x0, #0
        ret
        "#,
    );

    let captured = Arc::new(Mutex::new(Vec::<TraceOutputEvent>::new()));
    let cap_clone = Arc::clone(&captured);
    rt.set_config(HybridConfig {
        backend: TraceBackend::Qbdi,
        trace_level: TraceLevel::Full,
        skip_reentrant: true, // 默认开启，验证模块内自递归仍完整录进同一份 trace
        skip_hits: 1,         // 跳过第 1 次命中，录制第 2、3 次，第 4 次超出 max_hits 回退原生
        max_hits: 2,
        ..Default::default()
    });
    rt.set_trace_sink(Some(Arc::new(move |ev| {
        cap_clone.lock().unwrap().push(ev);
    })));
    rt.register_emulated_module(
        "libqbdi_reloc_rec.so",
        rec_page.base_va(),
        rec_page.end_va(),
        vec![(rec_page.base_va(), rec_page.end_va())],
    );
    let h_rec = rt
        .install_hook(
            "self_rec",
            rec_page.base_va(),
            rec_page.base_va(),
            Some(2),
            rec_page.is_jit,
        )
        .expect("install self_rec");

    type OneArgFn = extern "C" fn(u64) -> u64;
    let f_rec: OneArgFn = unsafe { std::mem::transmute(rec_page.base_va() as usize) };
    // Hit #1 被 skip_hits=1 跳过（原生执行），不产生 trace
    assert_eq!(f_rec(4), 10);
    assert_eq!(captured.lock().unwrap().len(), 0);
    // Hit #2、#3 走 QBDI 录制
    assert_eq!(f_rec(4), 10);
    assert_eq!(f_rec(5), 15);
    assert_eq!(captured.lock().unwrap().len(), 2);
    // Hit #4 超出 max_hits=2，回退原生不产生新 trace
    assert_eq!(f_rec(6), 21);
    assert_eq!(captured.lock().unwrap().len(), 2);

    let ev0 = captured.lock().unwrap()[0].clone();
    let rtrace_path =
        std::env::temp_dir().join(format!("runidbg_qbdi_reloc_{}.rtrace", std::process::id()));
    std::fs::write(&rtrace_path, &ev0.rtrace_bytes).unwrap();
    let reader = TraceReader::open(&rtrace_path, None).expect("open reloc rtrace");
    let _ = std::fs::remove_file(&rtrace_path);

    // 5 层递归（4->3->2->1->0），每层 10+ 条指令，必须完整录下且每条 PC 均严格落在原函数范围内
    assert!(
        reader.len() >= 35,
        "模块内自递归应完整录制全部递归帧，实测仅 {} 条",
        reader.len()
    );
    assert_eq!({ reader.get(0).unwrap().pc }, rec_page.base_va());
    assert_eq!({ reader.get(1).unwrap().pc }, rec_page.base_va() + 4);
    assert_eq!({ reader.get(2).unwrap().pc }, rec_page.base_va() + 8);
    for idx in 0..reader.len() {
        let rec_pc = { reader.get(idx).unwrap().pc };
        assert!(
            rec_pc >= rec_page.base_va() && rec_pc < rec_page.end_va(),
            "重定位展开后不允许出现回退跳板 PC: idx={idx} pc=0x{:x}",
            rec_pc
        );
    }
    rt.uninstall_hook(h_rec).unwrap();

    // 2) `uninstall_hook` 触发 router.epoch 递增 -> 清空 QBDI JIT 缓存，
    //    验证在同线程复用的 PooledQbdiVm 上：A 调用已 Hook 的 B，卸载 B 后再调 A，
    //    B 绝不会命中缓存中已失效的旧 InlineHook 跳板（否则会误返回 0）！
    rt.reset_for_tests().unwrap();
    let pair_page = JitCodePage::from_asm(
        r#"
    caller_a:
        stp x29, x30, [sp, #-16]!
        mov x29, sp
        bl callee_b
        add x0, x0, #100
        ldp x29, x30, [sp], #16
        ret
        nop
        nop
    callee_b:
        add x0, x0, #7
        add x0, x0, #3
        add x0, x0, #2
        add x0, x0, #1
        ret
        "#,
    );
    let caller_va = pair_page.base_va();
    let callee_va = pair_page.base_va() + 8 * 4;
    rt.set_config(HybridConfig {
        backend: TraceBackend::Qbdi,
        trace_level: TraceLevel::Fast,
        max_hits: 0,
        ..Default::default()
    });
    rt.register_emulated_module(
        "libqbdi_pair.so",
        pair_page.base_va(),
        pair_page.end_va(),
        vec![(pair_page.base_va(), pair_page.end_va())],
    );
    let h_a = rt
        .install_hook(
            "caller_a",
            caller_va,
            pair_page.base_va(),
            Some(0),
            pair_page.is_jit,
        )
        .expect("install caller_a");
    let h_b = rt
        .install_hook(
            "callee_b",
            callee_va,
            pair_page.base_va(),
            Some(0),
            pair_page.is_jit,
        )
        .expect("install callee_b");

    let f_a: OneArgFn = unsafe { std::mem::transmute(caller_va as usize) };
    assert_eq!(f_a(5), 5 + 13 + 100);

    // 卸载 callee_b：router.epoch 递增，触发同线程 QBDI VM 清空 JIT 缓存并执行恢复后的原生 callee_b
    rt.uninstall_hook(h_b).unwrap();
    assert_eq!(
        f_a(9),
        9 + 13 + 100,
        "卸载兄弟 Hook 后 QBDI 必须失效旧 JIT 缓存并正确执行恢复后的目标函数"
    );

    // shadow_return=true 验证（正常返回结果与原生一致）
    rt.set_config(HybridConfig {
        backend: TraceBackend::Qbdi,
        trace_level: TraceLevel::Fast,
        shadow_return: true,
        max_hits: 0,
        ..Default::default()
    });
    assert_eq!(f_a(11), 11 + 13 + 100);

    rt.uninstall_hook(h_a).unwrap();
    rt.reset_for_tests().unwrap();
}

#[cfg(feature = "qbdi")]
#[test]
fn test_qbdi_per_hook_mixed_backend_override() {
    use runidbg_zygisk::config::TraceBackend;

    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let rt = HybridRuntime::global();
    rt.reset_for_tests().unwrap();

    // 同一模块内两个导出函数：fn_uni 覆写走 Unicorn（适合冷启动 JNI_OnLoad），fn_qbdi 覆写走 QBDI（适合热算法）
    let page = JitCodePage::from_asm(
        r#"
    fn_uni:
        stp x29, x30, [sp, #-16]!
        mov x29, sp
        add x0, x0, #11
        ldp x29, x30, [sp], #16
        ret
        nop
        nop
        nop
    fn_qbdi:
        stp x29, x30, [sp, #-16]!
        mov x29, sp
        add x0, x0, #22
        ldp x29, x30, [sp], #16
        ret
        "#,
    );
    let va_uni = page.base_va();
    let va_qbdi = page.base_va() + 8 * 4;

    let notes = Arc::new(Mutex::new(Vec::<String>::new()));
    let n_clone = Arc::clone(&notes);
    rt.set_config(HybridConfig {
        backend: TraceBackend::Unicorn, // 全局默认 Unicorn
        trace_level: TraceLevel::Full,
        max_hits: 4,
        ..Default::default()
    });
    rt.set_trace_sink(Some(Arc::new(move |ev| {
        n_clone
            .lock()
            .unwrap()
            .push(ev.info.note.unwrap_or_default());
    })));
    rt.register_emulated_module(
        "libmixed.so",
        page.base_va(),
        page.end_va(),
        vec![(page.base_va(), page.end_va())],
    );

    let h_uni = rt
        .install_hook_with_backend(
            "fn_uni",
            va_uni,
            page.base_va(),
            Some(4),
            page.is_jit,
            Some(TraceBackend::Unicorn),
        )
        .expect("install fn_uni");
    let h_qbdi = rt
        .install_hook_with_backend(
            "fn_qbdi",
            va_qbdi,
            page.base_va(),
            Some(4),
            page.is_jit,
            Some(TraceBackend::Qbdi),
        )
        .expect("install fn_qbdi");

    type OneArgFn = extern "C" fn(u64) -> u64;
    let f_uni: OneArgFn = unsafe { std::mem::transmute(va_uni as usize) };
    let f_qbdi: OneArgFn = unsafe { std::mem::transmute(va_qbdi as usize) };

    assert_eq!(f_uni(100), 111);
    assert_eq!(f_qbdi(100), 122);

    {
        let got_notes = notes.lock().unwrap();
        assert_eq!(got_notes.len(), 2);
        assert!(
            got_notes[0].contains("backend=unicorn"),
            "fn_uni 应走 Unicorn: {}",
            got_notes[0]
        );
        assert!(
            got_notes[1].contains("backend=qbdi"),
            "fn_qbdi 应走单 Hook 覆写的 QBDI: {}",
            got_notes[1]
        );
    }

    // 反向覆写验证：全局默认 QBDI，fn_uni 覆写 Unicorn，fn_inherit(None) 继承全局 QBDI
    rt.uninstall_hook(h_uni).unwrap();
    rt.uninstall_hook(h_qbdi).unwrap();
    notes.lock().unwrap().clear();
    rt.set_config(HybridConfig {
        backend: TraceBackend::Qbdi,
        trace_level: TraceLevel::Fast,
        max_hits: 4,
        ..Default::default()
    });
    let h_uni2 = rt
        .install_hook_with_backend(
            "fn_uni_rev",
            va_uni,
            page.base_va(),
            Some(4),
            page.is_jit,
            Some(TraceBackend::Unicorn),
        )
        .expect("install fn_uni_rev");
    let h_inherit = rt
        .install_hook_with_backend(
            "fn_qbdi_inherit",
            va_qbdi,
            page.base_va(),
            Some(4),
            page.is_jit,
            None,
        )
        .expect("install fn_qbdi_inherit");
    assert_eq!(f_uni(200), 211);
    assert_eq!(f_qbdi(200), 222);
    {
        let rev_notes = notes.lock().unwrap();
        assert_eq!(rev_notes.len(), 2);
        assert!(rev_notes[0].contains("backend=unicorn"), "{}", rev_notes[0]);
        assert!(rev_notes[1].contains("backend=qbdi"), "{}", rev_notes[1]);
    }
    rt.uninstall_hook(h_uni2).unwrap();
    rt.uninstall_hook(h_inherit).unwrap();

    // 验证 max_insns 截断进入 C++ `!tracing_active` 快路径后，后续 `SVC #0` 依然能穿透到 svc_handler 并推进至 svc+4！
    rt.reset_for_tests().unwrap();
    let post_cutoff_svc = JitCodePage::from_asm(
        r#"
        stp x29, x30, [sp, #-16]!
        mov x29, sp
        mov x9, #0
        mov x10, #25
    spin:
        add x9, x9, #1
        cmp x9, x10
        b.lt spin
        mov x8, #172
        svc #0
        add x0, x0, x9
        ldp x29, x30, [sp], #16
        ret
        "#,
    );
    let post_svc_hits = Arc::new(Mutex::new(0u64));
    let psh_clone = Arc::clone(&post_svc_hits);
    let post_insns = Arc::new(Mutex::new(0usize));
    let pi_clone = Arc::clone(&post_insns);
    rt.set_config(HybridConfig {
        backend: TraceBackend::Qbdi,
        trace_level: TraceLevel::Full,
        max_insns: 10, // 循环中第 10 条指令即截断进入 C++ 快路径，SVC #0 在第 ~80 条指令处
        max_hits: 2,
        stealth: false,
        ..Default::default()
    });
    rt.set_svc_handler(Some(Arc::new(move |args| {
        *psh_clone.lock().unwrap() += 1;
        assert_eq!(args.nr, 172);
        Ok(runidbg_zygisk::hybrid::SvcResult {
            ret_x0: 0x300,
            hle_event: None,
            memory_mutated: false,
            terminate_emulation: false,
        })
    })));
    rt.set_trace_sink(Some(Arc::new(move |ev| {
        *pi_clone.lock().unwrap() = ev.info.idx_insns;
    })));
    rt.register_emulated_module(
        "libpost_cutoff_svc.so",
        post_cutoff_svc.base_va(),
        post_cutoff_svc.end_va(),
        vec![(post_cutoff_svc.base_va(), post_cutoff_svc.end_va())],
    );
    let h_post = rt
        .install_hook(
            "post_cutoff_svc",
            post_cutoff_svc.base_va(),
            post_cutoff_svc.base_va(),
            Some(2),
            post_cutoff_svc.is_jit,
        )
        .expect("install post_cutoff_svc");
    type NoArgFn = extern "C" fn() -> u64;
    let f_post: NoArgFn = unsafe { std::mem::transmute(post_cutoff_svc.base_va() as usize) };
    // svc 返回 0x300 + x9(=25) = 0x319
    assert_eq!(
        f_post(),
        0x300 + 25,
        "max_insns 截断进入 C++ 快路径后 SVC #0 仍须完整拦截"
    );
    assert_eq!(*post_svc_hits.lock().unwrap(), 1);
    assert_eq!(*post_insns.lock().unwrap(), 10);

    rt.uninstall_hook(h_post).unwrap();
    rt.reset_for_tests().unwrap();
}

/// 公共回归用例：复现 TikTok `liboecsec_ov.so!JNI_OnLoad` 的非局部跳转反调试模式：
/// 目标函数在模拟栈上执行内联 `sigsetjmp`，随后经由原生逃逸 (`BLR`) 或 `SVC #0` 触发原生 `siglongjmp`，
/// 直接脱离模拟器回到虚拟栈原生跑完剩余指令并 `RET` 命中可执行返回哨兵。
/// 验证：
/// 1. `BLR` 原生逃逸路径和 `SVC #0` 路径均无崩溃，返回值与 callee-saved 寄存器完全位精确；
/// 2. 逃逸前已录制的指令照常刷出，且 `note` 标注 `"status=NONLOCAL_NATIVE_RETURN"`；
/// 3. 锚点栈与 VM 池（QBDI poisoned lease 丢弃重建）状态完全干净，紧接着的常规调用继续正常录制并返回精确结果。
fn run_nonlocal_native_return_case(backend: runidbg_zygisk::config::TraceBackend) {
    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let rt = HybridRuntime::global();
    rt.reset_for_tests().unwrap();

    // 原生辅助函数（不注册为模拟模块），模拟 libc/内联 `siglongjmp(jmpbuf, val)`：
    // jmpbuf[0]=sp, [1]=x29, [2]=resume_pc, [3]=x19, [4]=x20
    let native_longjmp_page = JitCodePage::from_asm(
        r#"
        ldp x9, x29, [x0, #0]
        mov sp, x9
        ldr x10, [x0, #16]
        ldp x19, x20, [x0, #24]
        mov x0, x1
        br x10
        "#,
    );
    let longjmp_va = native_longjmp_page.base_va();

    // 被 Hook 的模拟目标函数：
    // u64 target(u64 mode, u64 addend, u64 *jmpbuf, u64 longjmp_va)
    // mode == 0: 常规返回 0x10000 + addend
    // mode == 1: 内联 setjmp -> BLR 原生逃逸 longjmp(jmpbuf, 0x10006) -> 原生返回 0x10006 + addend
    // mode == 2: 内联 setjmp -> SVC #0(131) -> svc_handler 调用 native longjmp(jmpbuf, 0x20006) -> 原生返回 0x20006 + addend
    let target_page = JitCodePage::from_asm(
        r#"
        stp x29, x30, [sp, #-32]!
        mov x29, sp
        stp x19, x20, [sp, #16]
        mov x19, x1
        mov x20, x0
        cbz x20, normal_path

        // 内联 setjmp：保存当前虚拟栈 sp/x29/resume_here/x19/x20 到 jmpbuf (x2)
        mov x9, sp
        stp x9, x29, [x2, #0]
        adr x10, resume_here
        str x10, [x2, #16]
        stp x19, x20, [x2, #24]

        cmp x20, #1
        b.eq via_native_escape

        // mode == 2: 模拟 liboecsec_ov.so 的 SVC #0 tgkill(64) -> 信号处理器内联 siglongjmp
        mov x0, x2
        mov x1, x3
        mov x8, #131
        svc #0
        movz x0, #0xdead
        b epilogue

    via_native_escape:
        // mode == 1: 经由原生逃逸直接触发 longjmp
        mov x0, x2
        movz x1, #6
        movk x1, #1, lsl #16
        blr x3
        movz x0, #0xbeef
        b epilogue

    normal_path:
        movz x0, #1, lsl #16
        add x0, x0, x19
        b epilogue

    resume_here:
        // 由原生 longjmp 直接跳入，在虚拟栈上由真机 CPU 执行并返回至可执行哨兵；
        // 故意破坏宿主 callee-saved 寄存器 x21..x28 与 d8..d15，验证 ReturnSentinelAnchor 完整恢复！
        movz x21, #0x1111
        movz x22, #0x2222
        movz x23, #0x3333
        movz x24, #0x4444
        movz x25, #0x5555
        movz x26, #0x6666
        movz x27, #0x7777
        movz x28, #0x8888
        fmov d8, x21
        fmov d9, x22
        fmov d10, x23
        fmov d11, x24
        fmov d12, x25
        fmov d13, x26
        fmov d14, x27
        fmov d15, x28
        add x0, x0, x19

    epilogue:
        ldp x19, x20, [sp, #16]
        ldp x29, x30, [sp], #32
        ret
        "#,
    );

    let captured = Arc::new(Mutex::new(Vec::<(usize, String)>::new()));
    let cap_clone = Arc::clone(&captured);

    rt.set_config(HybridConfig {
        backend,
        trace_level: TraceLevel::Full,
        max_insns: 100_000,
        max_hits: 8,
        stealth: false,
        ..Default::default()
    });
    rt.set_svc_handler(Some(Arc::new(move |args| {
        assert_eq!(args.nr, 131);
        type LongjmpFn = extern "C" fn(u64, u64) -> !;
        let lj: LongjmpFn = unsafe { std::mem::transmute(args.x[1] as usize) };
        lj(args.x[0], 0x20006);
    })));
    rt.set_trace_sink(Some(Arc::new(move |ev| {
        cap_clone
            .lock()
            .unwrap()
            .push((ev.info.idx_insns, ev.info.note.unwrap_or_default()));
    })));
    rt.register_emulated_module(
        "libnonlocal_test.so",
        target_page.base_va(),
        target_page.end_va(),
        vec![(target_page.base_va(), target_page.end_va())],
    );
    let hook_id = rt
        .install_hook(
            "nonlocal_fn",
            target_page.base_va(),
            target_page.base_va(),
            Some(8),
            target_page.is_jit,
        )
        .expect("install nonlocal hook");

    type NonlocalFn = extern "C" fn(u64, u64, *mut u64, u64) -> u64;
    let f: NonlocalFn = unsafe { std::mem::transmute(target_page.base_va() as usize) };
    let mut jmpbuf = [0u64; 8];

    // 1) SVC #0 -> 原生 siglongjmp 逃逸（精确复现 liboecsec_ov.so!JNI_OnLoad）
    let r_svc = f(2, 0x33, jmpbuf.as_mut_ptr(), longjmp_va);
    assert_eq!(
        r_svc,
        0x20006 + 0x33,
        "SVC #0 非局部原生返回应保留返回值与 callee-saved 寄存器 ({backend:?})"
    );

    // 2) 原生逃逸 BLR -> 原生 longjmp 逃逸
    let r_esc = f(1, 0x44, jmpbuf.as_mut_ptr(), longjmp_va);
    assert_eq!(
        r_esc,
        0x10006 + 0x44,
        "原生逃逸 BLR 非局部返回应保留返回值与 callee-saved 寄存器 ({backend:?})"
    );

    // 3) 紧接着执行常规调用：验证锚点栈已弹空且 VM 池（含 QBDI poisoned lease 重建）完全健康
    let r_norm = f(0, 0x55, jmpbuf.as_mut_ptr(), longjmp_va);
    assert_eq!(
        r_norm,
        0x10000 + 0x55,
        "非局部原生返回后的后续常规调用必须继续正常工作 ({backend:?})"
    );

    {
        let evs = captured.lock().unwrap();
        assert_eq!(evs.len(), 3, "3 次调用都必须产出完整 trace ({backend:?})");
        assert!(evs[0].0 >= 10, "SVC 逃逸前指令数应完整刷出: {}", evs[0].0);
        assert!(
            evs[0].1.contains("status=NONLOCAL_NATIVE_RETURN")
                && !evs[0].1.contains("status=ERROR"),
            "SVC 非局部返回应标注 status=NONLOCAL_NATIVE_RETURN 且不得误标 status=ERROR: {}",
            evs[0].1
        );
        assert!(evs[1].0 >= 10, "BLR 逃逸前指令数应完整刷出: {}", evs[1].0);
        assert!(
            evs[1].1.contains("status=NONLOCAL_NATIVE_RETURN")
                && !evs[1].1.contains("status=ERROR"),
            "BLR 非局部返回应标注 status=NONLOCAL_NATIVE_RETURN 且不得误标 status=ERROR: {}",
            evs[1].1
        );
        assert!(evs[2].0 >= 8, "后续常规调用指令数应正常: {}", evs[2].0);
        assert!(
            !evs[2].1.contains("NONLOCAL_NATIVE_RETURN") && !evs[2].1.contains("status=ERROR"),
            "后续常规调用不应误标 NONLOCAL_NATIVE_RETURN 或 status=ERROR: {}",
            evs[2].1
        );
    }

    // 4) 验证即使 trace_sink 在非局部返回刷盘时 panic（由调度器 catch_unwind 接住），
    //    受损的 QBDI VM 也会在第一时间标记 poisoned 并销毁，后续常规调用依然完全健康！
    rt.set_trace_sink(Some(Arc::new(|_ev| {
        panic!("simulated trace_sink panic during nonlocal_native_return flush");
    })));
    let _ = f(2, 0x66, jmpbuf.as_mut_ptr(), longjmp_va);
    rt.set_trace_sink(None);
    assert_eq!(
        f(0, 0x77, jmpbuf.as_mut_ptr(), longjmp_va),
        0x10000 + 0x77,
        "trace_sink panic 后的后续常规调用必须继续正常工作（poisoned VM 已销毁）({backend:?})"
    );

    rt.uninstall_hook(hook_id).unwrap();
    rt.reset_for_tests().unwrap();
}

#[test]
fn test_hybrid_nonlocal_native_return_via_svc_and_escape() {
    run_nonlocal_native_return_case(runidbg_zygisk::config::TraceBackend::Unicorn);
}

#[cfg(feature = "qbdi")]
#[test]
fn test_qbdi_nonlocal_native_return_via_svc_and_escape() {
    run_nonlocal_native_return_case(runidbg_zygisk::config::TraceBackend::Qbdi);
}

fn run_hook_filter_dedup_and_nested_absorption_case(backend: runidbg_zygisk::config::TraceBackend) {
    use runidbg_zygisk::config::{parse_filter_expr, parse_reg_spec, HookFilterSpec};

    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let rt = HybridRuntime::global();
    rt.reset_for_tests().unwrap();

    // 同一页放置 outer(x0, x1, w2) 与 inner(x0)：outer 内部直接调用 inner 两次！
    let page = JitCodePage::from_asm(
        r#"
    outer:
        stp x29, x30, [sp, #-32]!
        mov x29, sp
        stp x19, x20, [sp, #16]
        mov x19, x0
        mov x20, x2
        bl inner
        add x0, x0, x20
        bl inner
        ldp x19, x20, [sp, #16]
        ldp x29, x30, [sp], #32
        ret
        nop
        nop
        nop
    inner:
        stp x29, x30, [sp, #-16]!
        mov x29, sp
        add x0, x0, #5
        ldp x29, x30, [sp], #16
        ret
        "#,
    );
    let outer_va = page.base_va();
    let inner_va = page.base_va() + 14 * 4;

    let events = Arc::new(Mutex::new(
        Vec::<(String, Vec<(String, u64)>, String)>::new(),
    ));
    let ev_clone = Arc::clone(&events);
    rt.set_config(HybridConfig {
        backend,
        trace_level: TraceLevel::Fast,
        max_insns: 100_000,
        max_hits: 8,
        stealth: false,
        ..Default::default()
    });
    rt.set_trace_sink(Some(Arc::new(move |ev| {
        ev_clone.lock().unwrap().push((
            ev.hook_name,
            ev.absorbed_hooks,
            ev.info.note.unwrap_or_default(),
        ));
    })));
    rt.register_emulated_module(
        "libfilter_nested.so",
        page.base_va(),
        page.end_va(),
        vec![(page.base_va(), page.end_va())],
    );

    let filter = HookFilterSpec {
        clauses: parse_filter_expr("w2 != 0x01000003").unwrap(),
        unique_reg: Some(parse_reg_spec("w2").unwrap()),
        max_hits: Some(8),
        ..Default::default()
    };
    let h_outer = rt
        .install_hook_with_options(
            "outer",
            outer_va,
            page.base_va(),
            Some(8),
            page.is_jit,
            Some(backend),
            filter,
        )
        .expect("install outer");
    let h_inner = rt
        .install_hook_with_backend(
            "inner",
            inner_va,
            page.base_va(),
            Some(8),
            page.is_jit,
            Some(backend),
        )
        .expect("install inner");

    type OuterFn = extern "C" fn(u64, u64, u64) -> u64;
    let f_outer: OuterFn = unsafe { std::mem::transmute(outer_va as usize) };

    // 1) w2 == 0x01000003 被 filter 直接放行原生执行：不产 outer trace（原生 outer 调用的 inner 自身独立命中 2 次）
    assert_eq!(f_outer(10, 0, 0x01000003), 10 + 5 + 0x01000003 + 5);
    {
        let mut evs = events.lock().unwrap();
        assert_eq!(
            evs.iter().filter(|(n, _, _)| n == "outer").count(),
            0,
            "filter 拦截时不得产出 outer trace"
        );
        assert_eq!(
            evs.iter().filter(|(n, _, _)| n == "inner").count(),
            2,
            "outer 原生直通时 inner 应正常独立命中 2 次"
        );
        evs.clear();
    }

    // 2) w2 == 0x20 首次命中 -> 录制 1 份 outer trace，且记录吸收 inner 2 次（不单独产出 inner trace）！
    assert_eq!(f_outer(10, 0, 0x20), 10 + 5 + 0x20 + 5);
    // 3) w2 == 0x20 第二次命中 -> 被 unique_reg 去重直接放行（不产 outer trace）
    assert_eq!(f_outer(10, 0, 0x20), 10 + 5 + 0x20 + 5);
    // 4) w2 == 0x21 新取值 -> 录制第 2 份 outer trace
    assert_eq!(f_outer(10, 0, 0x21), 10 + 5 + 0x21 + 5);

    // 5) reset_hit_counts() 清空去重集合后，w2 == 0x20 可再次录制
    rt.reset_hit_counts();
    assert_eq!(f_outer(10, 0, 0x20), 10 + 5 + 0x20 + 5);

    {
        let evs = events.lock().unwrap();
        let outer_evs: Vec<_> = evs.iter().filter(|(n, _, _)| n == "outer").collect();
        assert_eq!(
            outer_evs.len(),
            3,
            "outer 应精确录制 3 份 trace ({backend:?})"
        );
        for (_, absorbed, note) in outer_evs {
            assert_eq!(
                absorbed,
                &vec![("inner".to_string(), 2u64)],
                "外层 trace 必须透明记录内层 Hook 被吸收 2 次 ({backend:?})"
            );
            assert!(
                note.contains("absorbed=inner:2"),
                "note 元数据必须包含 absorbed=inner:2: {note}"
            );
        }
    }

    rt.uninstall_hook(h_outer).unwrap();
    rt.uninstall_hook(h_inner).unwrap();
    rt.reset_for_tests().unwrap();
}

#[test]
fn test_hybrid_filter_dedup_and_nested_absorption() {
    run_hook_filter_dedup_and_nested_absorption_case(runidbg_zygisk::config::TraceBackend::Unicorn);
}

#[cfg(feature = "qbdi")]
#[test]
fn test_qbdi_filter_dedup_and_nested_absorption() {
    run_hook_filter_dedup_and_nested_absorption_case(runidbg_zygisk::config::TraceBackend::Qbdi);
}

#[test]
fn test_hybrid_probe_mode_str_mem_filter_and_hot_control() {
    use runidbg_zygisk::config::{
        parse_mem_filter_expr, parse_str_filter_expr, HookFilterSpec, TraceBackend,
    };

    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let rt = HybridRuntime::global();
    rt.reset_for_tests().unwrap();

    // 简单函数：f(ptr_x0, buf_x1) -> ldrb w2, [x1]; add x0, x2, #7; ret
    let page = JitCodePage::from_asm(
        r#"
            ldrb w2, [x1]
            add x0, x2, #7
            nop
            nop
            ret
        "#,
    );

    let events = Arc::new(Mutex::new(Vec::<String>::new()));
    let ev_clone = Arc::clone(&events);
    let ctrl_path =
        std::env::temp_dir().join(format!("runidbg_hot_ctrl_{}.txt", std::process::id()));
    let _ = std::fs::remove_file(&ctrl_path);

    rt.set_config(HybridConfig {
        backend: TraceBackend::Unicorn,
        trace_level: TraceLevel::Fast,
        max_insns: 100_000,
        max_hits: 8,
        stealth: false,
        control_file: ctrl_path.to_string_lossy().into_owned(),
        ..Default::default()
    });
    rt.set_trace_sink(Some(Arc::new(move |ev| {
        ev_clone.lock().unwrap().push(ev.hook_name);
    })));
    rt.register_emulated_module(
        "libprobe_test.so",
        page.base_va(),
        page.end_va(),
        vec![(page.base_va(), page.end_va())],
    );

    // 初始以 probe 模式挂载，带字符串子串与内存字节触发过滤
    let filter = HookFilterSpec {
        probe_only: true,
        str_contains: Some(parse_str_filter_expr("x0 contains /api/order").unwrap()),
        mem_clauses: parse_mem_filter_expr("[x1+0] != 0x30").unwrap(),
        max_hits: Some(4),
        ..Default::default()
    };
    let h = rt
        .install_hook_with_options(
            "libprobe_test.so+0x0",
            page.base_va(),
            page.base_va(),
            Some(4),
            page.is_jit,
            Some(TraceBackend::Unicorn),
            filter,
        )
        .expect("install probe hook");

    type CheckFn = extern "C" fn(*const u8, *const u8) -> u64;
    let f: CheckFn = unsafe { std::mem::transmute(page.base_va() as usize) };

    let url_other = b"/api/feed\0";
    let url_order = b"/api/order/create\0";
    let flag_zero = [0x30u8; 4]; // '0' -> 被 mem_filter 拦截
    let flag_one = [0x31u8; 4]; // '1' -> 放行

    // 1) 不满足 str_contains 或 mem_filter 或非法指针：均安全原生返回且不触发 probe/trace
    assert_eq!(f(url_other.as_ptr(), flag_one.as_ptr()), 0x31 + 7);
    assert_eq!(f(url_order.as_ptr(), flag_zero.as_ptr()), 0x30 + 7);
    assert_eq!(f(0x10 as *const u8, flag_one.as_ptr()), 0x31 + 7);
    assert_eq!(rt.hook_probe_hits(h), 0);
    assert_eq!(events.lock().unwrap().len(), 0);

    // 2) 同时满足 str_contains 与 mem_filter，但处于 probe 模式：仅递增 probe_hits，不产 .rtrace！
    assert_eq!(f(url_order.as_ptr(), flag_one.as_ptr()), 0x31 + 7);
    assert_eq!(rt.hook_probe_hits(h), 1);
    assert_eq!(events.lock().unwrap().len(), 0);

    // 3) 通过控制文件热切换为 trace 模式（无需卸载/重启）：立刻产出完整 .rtrace
    std::fs::write(&ctrl_path, "trace +0x0\n").unwrap();
    rt.poll_recording_switch_now();
    assert_eq!(f(url_order.as_ptr(), flag_one.as_ptr()), 0x31 + 7);
    assert_eq!(rt.hook_probe_hits(h), 1);
    assert_eq!(events.lock().unwrap().len(), 1);

    // 4) 通过控制文件热停用该 Hook：直接原生返回不再录制
    std::fs::write(&ctrl_path, "disable libprobe_test\n").unwrap();
    rt.poll_recording_switch_now();
    assert_eq!(f(url_order.as_ptr(), flag_one.as_ptr()), 0x31 + 7);
    assert_eq!(events.lock().unwrap().len(), 1);

    // 5) 通过控制文件热重新启用该 Hook：恢复录制
    std::fs::write(&ctrl_path, "enable *\n").unwrap();
    rt.poll_recording_switch_now();
    assert_eq!(f(url_order.as_ptr(), flag_one.as_ptr()), 0x31 + 7);
    assert_eq!(events.lock().unwrap().len(), 2);

    // 6) 回归测试：活跃的 `probe *` 热控制指令必须自动重放给之后延迟挂载（如 dlopen/RegisterNatives）的新 Hook，
    //    且未显式设置单 Hook max_hits 时不受全局 max_hits=4 截断！
    std::fs::write(&ctrl_path, "probe *\n").unwrap();
    rt.poll_recording_switch_now();
    let page2 = JitCodePage::from_asm(
        r#"
            add x0, x0, #1
            nop
            nop
            nop
            ret
        "#,
    );
    rt.register_emulated_module(
        "liblate_dlopen.so",
        page2.base_va(),
        page2.end_va(),
        vec![(page2.base_va(), page2.end_va())],
    );
    let h_late = rt
        .install_hook_with_options(
            "liblate_dlopen.so+0x0",
            page2.base_va(),
            page2.base_va(),
            None,
            page2.is_jit,
            Some(TraceBackend::Unicorn),
            HookFilterSpec::default(),
        )
        .expect("install late hook");
    type IncFn = extern "C" fn(u64) -> u64;
    let f2: IncFn = unsafe { std::mem::transmute(page2.base_va() as usize) };
    for i in 0..10u64 {
        assert_eq!(f2(i), i + 1);
    }
    assert_eq!(
        rt.hook_probe_hits(h_late),
        10,
        "延迟挂载 Hook 必须继承活跃 `probe *` 且不受默认 max_hits 截断"
    );
    assert_eq!(
        events.lock().unwrap().len(),
        2,
        "probe 模式不得产出新 trace"
    );

    let _ = std::fs::remove_file(&ctrl_path);
    rt.uninstall_hook(h_late).unwrap();
    rt.uninstall_hook(h).unwrap();
    rt.reset_for_tests().unwrap();
}

/// 方案 A 端到端测试：验证 4KB `ctrl.shm` Seqlock 0ms 零延迟控制页（绕过 200ms 轮询节流），
/// 且陈旧未修改的 `control` 文件绝不回滚较新的 `ctrl.shm` 指令，而后续新写入的 `control` 文件仍可生效。
#[test]
fn test_control_shm_zero_latency_and_stale_file_non_clobbering() {
    use runidbg_zygisk::config::TraceBackend;
    use runidbg_zygisk::hybrid::ControlShm;

    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let rt = HybridRuntime::global();
    rt.reset_for_tests().unwrap();

    let tmp_dir = std::env::temp_dir().join(format!(
        "runidbg_shm_e2e_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let ctrl_path = tmp_dir.join("control");
    let shm_path = tmp_dir.join("ctrl.shm");

    // 预置一个陈旧的 control 文件（stop）
    std::fs::write(&ctrl_path, "stop\n").unwrap();

    let page = JitCodePage::from_asm(
        r#"
            add x0, x0, #11
            nop
            nop
            nop
            ret
        "#,
    );

    let events: Arc<Mutex<Vec<u64>>> = Arc::new(Mutex::new(Vec::new()));
    let ev_c = Arc::clone(&events);
    rt.set_config(HybridConfig {
        backend: TraceBackend::Unicorn,
        trace_level: TraceLevel::Fast,
        max_insns: 1000,
        max_hits: 1,
        start_paused: true,
        ..Default::default()
    });
    rt.set_control_file(Some(ctrl_path.clone()));
    rt.attach_control_shm(&shm_path).expect("attach ctrl.shm");
    rt.poll_recording_switch_now();
    assert!(!rt.is_recording(), "初始应处于暂停状态");

    rt.set_trace_sink(Some(Arc::new(move |ev| {
        ev_c.lock().unwrap().push(ev.hit_index);
    })));
    rt.register_emulated_module(
        "libshm_test.so",
        page.base_va(),
        page.end_va(),
        vec![(page.base_va(), page.end_va())],
    );
    let h = rt
        .install_hook(
            "libshm_test.so+0x0",
            page.base_va(),
            page.base_va(),
            Some(1),
            page.is_jit,
        )
        .expect("install hook");

    type AddFn = extern "C" fn(u64) -> u64;
    let f: AddFn = unsafe { std::mem::transmute(page.base_va() as usize) };

    // 模拟 Frida JS 在同进程内独立打开同一份 ctrl.shm 共享页
    let writer_shm = ControlShm::open_or_create(&shm_path).expect("open writer ctrl.shm");

    // 1) 暂停态调用：零录制
    assert_eq!(f(10), 21);
    assert_eq!(events.lock().unwrap().len(), 0);

    // 2) 通过 ctrl.shm 0ms 写入 start（不等待 200ms 轮询间隔！），随后即使显式 poll_recording_switch_now
    //    陈旧未变更的 control="stop" 也绝不能覆盖较新的 shm start！
    writer_shm.write_command("start");
    rt.poll_recording_switch_now();
    assert!(
        rt.is_recording(),
        "未变更的陈旧 control 文件不得覆盖较新的 ctrl.shm start"
    );
    assert_eq!(f(20), 31);
    assert_eq!(events.lock().unwrap().len(), 1);

    // 3) 命中配额 max_hits=1 已用完，立即通过 ctrl.shm 写 stop -> 再写 reset（0ms 紧连调用）
    writer_shm.write_command("stop");
    assert_eq!(f(30), 41);
    assert_eq!(events.lock().unwrap().len(), 1, "shm stop 应 0ms 生效");

    writer_shm.write_command("reset");
    assert_eq!(f(40), 51);
    assert_eq!(
        events.lock().unwrap().len(),
        2,
        "shm reset 应 0ms 清零配额并立即录制第二次"
    );

    // 4) 通过 ctrl.shm 切换 probe 模式并验证 0ms 生效
    writer_shm.write_command("probe *\nreset");
    assert_eq!(f(50), 61);
    assert_eq!(rt.hook_probe_hits(h), 1, "shm probe * 应 0ms 切入探针模式");
    assert_eq!(events.lock().unwrap().len(), 2);

    // 5) 删除陈旧的 control 文件：因当前最近控制源为 ctrl.shm，删除旧 control 文件绝不得破坏活跃 Frida 状态！
    writer_shm.write_command("start");
    rt.poll_recording_switch_now();
    assert!(rt.is_recording());
    std::fs::remove_file(&ctrl_path).unwrap();
    rt.poll_recording_switch_now();
    assert!(
        rt.is_recording(),
        "删除陈旧 control 文件不得覆盖较新的 ctrl.shm start 状态"
    );

    // 6) 重新写入全新内容的 control 文件：文件更新后仍可覆盖生效
    std::fs::write(&ctrl_path, "stop\n# updated\n").unwrap();
    rt.poll_recording_switch_now();
    assert!(!rt.is_recording(), "更新后的 control 文件应生效");

    drop(writer_shm);
    rt.uninstall_hook(h).unwrap();
    rt.reset_for_tests().unwrap();
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

/// 方案 B 端到端测试：验证免 Zygisk 独立 Agent 初始化、自动注册 `MemoryRouter` 动态地址挂钩、
/// 0ms `control` 开关、真实 `.rtrace` 落盘可读以及状态 JSON 汇报（启用 `--features agent` 时覆盖全部 7 个 C ABI 导出）。
#[test]
fn test_standalone_agent_lifecycle_hook_addr_and_rtrace() {
    use runidbg_arm64_emu_tracer::tracer::TraceReader;
    use runidbg_zygisk::android::agent::reset_agent_state_for_tests;
    #[cfg(not(feature = "agent"))]
    use runidbg_zygisk::android::agent::{
        agent_control, agent_hook_addr, agent_init, agent_status_json,
    };

    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let rt = HybridRuntime::global();
    rt.reset_for_tests().unwrap();
    reset_agent_state_for_tests();

    let tmp_dir = std::env::temp_dir().join(format!(
        "runidbg_agent_e2e_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let cfg_json = format!(
        r#"{{"package_name":"com.demo.agent","output_dir":"{}","start_paused":true,"trace_level":"fast","max_insns":2000,"max_hits":4}}"#,
        tmp_dir.display()
    );

    let page = JitCodePage::from_asm(
        r#"
            mov x9, #0x5a
            eor x0, x0, x9
            add x0, x0, x1
            nop
            ret
        "#,
    );
    type MixFn = extern "C" fn(u64, u64) -> u64;
    let f: MixFn = unsafe { std::mem::transmute(page.base_va() as usize) };

    #[cfg(feature = "agent")]
    {
        use runidbg_zygisk::android::agent::{
            runidbg_agent_control, runidbg_agent_hook_addr, runidbg_agent_init,
            runidbg_agent_init_with_env, runidbg_agent_scan_hooks, runidbg_agent_status_json,
            runidbg_agent_version,
        };
        use std::ffi::{CStr, CString};

        let ver = unsafe { CStr::from_ptr(runidbg_agent_version()) }
            .to_str()
            .unwrap();
        assert!(!ver.is_empty());

        // 校验非法 JSON 与非法非空 JNIEnv* 均安全返回 -EINVAL
        let bad_json = CString::new("{invalid").unwrap();
        assert_eq!(
            unsafe { runidbg_agent_init(bad_json.as_ptr()) },
            -libc::EINVAL
        );
        let c_cfg = CString::new(cfg_json.clone()).unwrap();
        assert_eq!(
            unsafe { runidbg_agent_init_with_env(c_cfg.as_ptr(), 0x123 as *mut c_void) },
            -libc::EINVAL
        );
        assert_eq!(
            unsafe { runidbg_agent_init_with_env(c_cfg.as_ptr(), std::ptr::null_mut()) },
            0
        );
        assert_eq!(unsafe { runidbg_agent_init(c_cfg.as_ptr()) }, 0);
        assert!(runidbg_agent_scan_hooks() >= 0);

        // 边界错误路径：空/非法控制指令、非法地址、极小缓冲均须安全返回负错误码
        assert_eq!(
            unsafe { runidbg_agent_control(std::ptr::null()) },
            -libc::EINVAL
        );
        let bad_cmd = CString::new("not_a_real_directive").unwrap();
        assert_eq!(
            unsafe { runidbg_agent_control(bad_cmd.as_ptr()) },
            -libc::EINVAL
        );
        let c_name = CString::new("agent_mix").unwrap();
        assert_eq!(
            unsafe { runidbg_agent_hook_addr(c_name.as_ptr(), 0x100, 0) },
            -libc::EINVAL
        );
        assert_eq!(
            unsafe { runidbg_agent_hook_addr(c_name.as_ptr(), page.base_va() + 1, 0) },
            -libc::EINVAL
        );

        // 不手动注册 MemoryRouter：验证 runidbg_agent_hook_addr 自动补齐可执行区白名单
        assert_eq!(
            unsafe { runidbg_agent_hook_addr(c_name.as_ptr(), page.base_va(), 0) },
            0
        );
        // 重复挂钩同一地址必须返回 -EEXIST
        assert_eq!(
            unsafe { runidbg_agent_hook_addr(c_name.as_ptr(), page.base_va(), 0) },
            -libc::EEXIST
        );

        // 暂停态调用：正确返回但零 .rtrace 落盘
        assert_eq!(f(0x10, 5), (0x10 ^ 0x5a) + 5);
        assert_eq!(rt.emitted_trace_count(), 0);

        // 开启录制 -> 调用 -> 暂停 -> 再次调用
        let c_start = CString::new("start").unwrap();
        let c_stop = CString::new("stop").unwrap();
        assert_eq!(unsafe { runidbg_agent_control(c_start.as_ptr()) }, 0);
        assert_eq!(f(0x20, 7), (0x20 ^ 0x5a) + 7);
        assert_eq!(unsafe { runidbg_agent_control(c_stop.as_ptr()) }, 0);
        assert_eq!(f(0x30, 9), (0x30 ^ 0x5a) + 9);

        // 状态 JSON 查询（含 NULL/0 探长与 ENOSPC 保护）
        let need_len = unsafe { runidbg_agent_status_json(std::ptr::null_mut(), 0) };
        assert!(need_len > 20);
        let mut tiny = [0 as std::ffi::c_char; 8];
        assert_eq!(
            unsafe { runidbg_agent_status_json(tiny.as_mut_ptr(), tiny.len()) },
            -(libc::ENOSPC as isize)
        );
        let mut buf = vec![0 as std::ffi::c_char; (need_len as usize) + 64];
        let written = unsafe { runidbg_agent_status_json(buf.as_mut_ptr(), buf.len()) };
        assert_eq!(written, need_len);
        let status_str = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_str().unwrap();
        assert!(status_str.contains("\"initialized\":true"));
        assert!(status_str.contains("\"recording\":false"));
        assert!(status_str.contains("\"armed_hooks\":1"));
        assert!(status_str.contains("\"trace_count\":1"));
    }

    #[cfg(not(feature = "agent"))]
    {
        unsafe { agent_init(Some(&cfg_json), std::ptr::null_mut()) }.expect("agent_init");
        agent_hook_addr("agent_mix", page.base_va(), false).expect("agent_hook_addr");
        assert_eq!(f(0x10, 5), (0x10 ^ 0x5a) + 5);
        assert_eq!(rt.emitted_trace_count(), 0);

        agent_control("start").unwrap();
        assert_eq!(f(0x20, 7), (0x20 ^ 0x5a) + 7);
        agent_control("stop").unwrap();
        assert_eq!(f(0x30, 9), (0x30 ^ 0x5a) + 9);

        let status_str = agent_status_json();
        assert!(status_str.contains("\"initialized\":true"));
        assert!(status_str.contains("\"armed_hooks\":1"));
        assert!(status_str.contains("\"trace_count\":1"));
    }

    // 验证 latest_dir.txt、ctrl.shm 及真实 .rtrace 落盘且可被离线 TraceReader 解析
    assert!(tmp_dir.join("latest_dir.txt").is_file());
    assert!(tmp_dir.join("ctrl.shm").is_file());
    let rtraces: Vec<_> = std::fs::read_dir(&tmp_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("rtrace"))
        .collect();
    assert_eq!(rtraces.len(), 1, "应恰好落盘 1 份 .rtrace: {rtraces:?}");
    let reader = TraceReader::open(&rtraces[0], None).expect("parse agent .rtrace");
    assert!(reader.len() >= 3, "应包含目标函数的完整指令记录");

    rt.reset_for_tests().unwrap();
    reset_agent_state_for_tests();
    let _ = std::fs::remove_dir_all(&tmp_dir);
}
