//! QBDI (QuarkslaB Dynamic Binary Instrumentation) AArch64 第二真机 Trace 后端
//!
//! 关键工程与性能优化：
//! 1. **零拷贝薄 C++17 Shim (`csrc/qbdi_shim.cpp`)**：零结构体偏移漂移，`PREINST` 直接零拷贝透传
//!    `&gpr->x0`（32×u64），`EXEC_TRANSFER` 仅传 `(x0, x1, x2, lr)`，且在 C++ 侧前置短路
//!    `shim_mem_cb`（跳过 `getInstMemoryAccess()` vector 分配）与 `max_insns` 截断后的非 SVC 指令；
//! 2. **零堆分配高频逃逸热路径**：`symbol_cache` 在未命中时一次性预分类为 `Copy` 结构
//!    `CachedNativeSym`（`CxaGuardOp` + `NativeHleKind`）并配 16 槽直接映射快速表，HLE 构造走栈上 3 槽数组；
//!    `Full` 模式下针对 QBDI 私有虚拟栈的 `LDP`/`STP` 直接内存拷贝，消除 80%+ `process_vm_readv` 系统调用；
//! 3. **稳态零区间抖动 + 双 64-bit Bloom 剪枝**：活跃 Hook 的 `fallback_addr` 跳板区间随 `router_epoch` 一并同步进
//!    `QBDI::VM` 缓存，配合 `fb_min..fb_max` 包围盒、128-bit `target_bloom` 位图与扁平 `(target_pc, fallback_addr)` 跳转表，
//!    多分散 Hook 下普通指令 4 条位运算即可拦截 >93% 无关 PC 且避免 `Arc` 解引用；
//! 4. **Android 12–15 硬件能力自适应与 `.rtrace` 同构**：经 `getauxval(AT_HWCAP/AT_HWCAP2)` 动态门控
//!    `OPT_BYPASS_PAUTH` / `OPT_ENABLE_BTI`（避免无硬件 PAC 的 ARMv8.2 机型被 `XPACI` 触发 `SIGILL`），
//!    并配首尾双警戒页虚拟栈 + 独立匿名 `mmap` ShadowCallStack (`X18`)、`RelocatedSpan` 精确序言映射、
//!    模块内已 Hook 目标无缝重定向、`SVC #0` 统一处理与 `CxaGuardTracker`。

#[cfg(feature = "qbdi")]
use std::cell::RefCell;
#[cfg(feature = "qbdi")]
use std::collections::HashMap;
#[cfg(feature = "qbdi")]
use std::ffi::{c_void, CStr};
#[cfg(feature = "qbdi")]
use std::ptr;
#[cfg(feature = "qbdi")]
use std::sync::{Arc, RwLock};

#[cfg(feature = "qbdi")]
use runidbg_arm64_emu_tracer::tracer::{
    BinaryTracer, ExtKind, TraceLevel, MAX_HLE_MEM_WRITE_PAYLOAD_BYTES,
};

#[cfg(feature = "qbdi")]
use crate::android::svc::{
    register_stealth_hidden_range, unregister_stealth_hidden_range, SYS_MPROTECT, SYS_MUNMAP,
};
use crate::config::HybridConfig;
#[cfg(feature = "qbdi")]
use crate::hybrid::TraceFlushStatus;
#[cfg(feature = "qbdi")]
use crate::hybrid::{
    classify_symbol_name, current_thread_active_hook_depth, emit_native_hle_events,
    emulation_return_sentinel, for_each_libc_ifunc_symbol, is_process_mte_enabled,
    resolve_cxa_guard_abort_in_dso, safe_read_host_bytes, CxaGuardOp, CxaGuardTracker,
    NativeHleKind, SvcArgs, SvcHandler, INCOMING_STACK_ARG_WINDOW, MAX_SYMBOL_CACHE_ENTRIES,
};
use crate::hybrid::{EmulateError, EmulateOutcome, HookEntry, HybridRuntime};
#[cfg(feature = "qbdi")]
use crate::mem_map::{query_host_region, untag_tbi, MemoryRouter};
use crate::trampoline::SavedNativeContext;
#[cfg(feature = "qbdi")]
use crate::trampoline::{runidbg_with_return_sentinel, ReturnSentinelAnchor};

/// 当前二进制是否已编入 QBDI 后端支持（`--features qbdi`）
#[inline]
pub const fn is_qbdi_compiled() -> bool {
    cfg!(feature = "qbdi")
}

/// Linux/Android ARM64 `AT_HWCAP`：`HWCAP_PACA` (ARMv8.3 Pointer Authentication 地址签名)
#[cfg(all(
    feature = "qbdi",
    target_arch = "aarch64",
    any(target_os = "android", target_os = "linux")
))]
const HWCAP_PACA: u64 = 1u64 << 30;
/// Linux/Android ARM64 `AT_HWCAP2`：`HWCAP2_BTI` (ARMv8.5 Branch Target Identification)
#[cfg(all(
    feature = "qbdi",
    target_arch = "aarch64",
    any(target_os = "android", target_os = "linux")
))]
const HWCAP2_BTI: u64 = 1u64 << 17;
/// 16 槽直接映射高频逃逸符号缓存大小（必须为 2 的幂）
#[cfg(feature = "qbdi")]
const FAST_SYM_SLOTS: usize = 16;

/// 根据 ARM64 硬件能力位掩码计算 `(enable_bti, bypass_pauth)`：
/// - `bypass_pauth` 仅在硬件支持 `HWCAP_PACA` 时启用：在 ARMv8.0–8.2（如 Pixel 7 / Tensor G2）上
///   `paciasp`/`autiasp` 是安全 HINT NOP，但 QBDI `OPT_BYPASS_PAUTH` 会将其重写为非 HINT 的 `XPACI`，
///   导致无硬件 PAC 的 CPU 触发 `SIGILL (ILL_ILLOPC)`！
/// - `enable_bti` 仅在硬件支持 `HWCAP2_BTI` 时启用。
#[cfg(all(
    feature = "qbdi",
    target_arch = "aarch64",
    any(target_os = "android", target_os = "linux")
))]
#[inline]
const fn qbdi_hwcap_flags(hwcap: u64, hwcap2: u64) -> (bool, bool) {
    let enable_bti = (hwcap2 & HWCAP2_BTI) != 0;
    let bypass_pauth = (hwcap & HWCAP_PACA) != 0;
    (enable_bti, bypass_pauth)
}

/// 运行时查询并缓存当前进程 CPU 的 BTI / PAC 硬件能力（与 `qbdi_hwcap_flags` 解耦便于跨平台单测）
#[cfg(feature = "qbdi")]
fn detect_qbdi_hwcap_flags() -> (bool, bool) {
    #[cfg(all(
        target_arch = "aarch64",
        any(target_os = "android", target_os = "linux")
    ))]
    {
        static HWCAP_FLAGS: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
        *HWCAP_FLAGS.get_or_init(|| {
            // SAFETY: getauxval 仅读取只读内核 auxv 向量，无副作用且线程安全
            let hwcap = u64::from(unsafe { libc::getauxval(libc::AT_HWCAP) });
            let hwcap2 = u64::from(unsafe { libc::getauxval(libc::AT_HWCAP2) });
            qbdi_hwcap_flags(hwcap, hwcap2)
        })
    }
    #[cfg(not(all(
        target_arch = "aarch64",
        any(target_os = "android", target_os = "linux")
    )))]
    {
        (false, false)
    }
}

/// 计算 `target_pc`（canonical，已去 TBI）对应的双 64-bit（128-bit）Bloom 位掩码。
/// 与 `csrc/qbdi_shim.cpp` 中 `shim_preinst_cb` 的位运算公式保持严格逐位一致！
#[cfg(feature = "qbdi")]
#[inline]
const fn target_bloom_bits(canonical: u64) -> (u64, u64) {
    let b0 = 1u64 << ((canonical >> 2) & 63);
    let b1 = 1u64 << (((canonical >> 8) ^ (canonical >> 14)) & 63);
    (b0, b1)
}

/// 计算 16 槽直接映射高频符号缓存索引：
/// 对 16 字节对齐函数入口在 256B 窗口内构成满射（利用全部 16 槽），同时保留 4B/8B 对齐差异并混入高位页地址。
#[cfg(feature = "qbdi")]
#[inline]
const fn fast_sym_slot(canonical: u64) -> usize {
    (((canonical >> 2) ^ (canonical >> 4) ^ (canonical >> 10)) as usize) & (FAST_SYM_SLOTS - 1)
}

// ============================================================================
// 启用 `qbdi` Feature 时的真实 QBDI 后端实现
// ============================================================================

#[cfg(feature = "qbdi")]
mod ffi {
    use std::ffi::c_void;

    #[repr(C)]
    pub struct RunidbgQbdiVm {
        _private: [u8; 0],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct RunidbgQbdiContext {
        pub x: [u64; 31],
        pub sp: u64,
        pub nzcv: u64,
        pub q: [[u64; 2]; 32],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct RunidbgQbdiVmInfo {
        pub stack_mmap_base: u64,
        pub stack_mmap_end: u64,
        pub stack_usable_start: u64,
        pub stack_usable_top: u64,
        pub scs_mmap_base: u64,
        pub scs_mmap_end: u64,
        pub scs_usable_base: u64,
    }

    pub type PreInstFn = extern "C" fn(
        pc: u64,
        opcode: u32,
        regs32: *const u64,
        inout_pc: *mut u64,
        inout_x0: *mut u64,
        user_data: *mut c_void,
    ) -> i32;

    pub type MemAccessFn = extern "C" fn(
        access_type: u8,
        addr: u64,
        size: u16,
        value: u64,
        unknown_val: u8,
        user_data: *mut c_void,
    );

    pub type ExecTransferFn = extern "C" fn(
        is_call: u8,
        target_pc: u64,
        x0: u64,
        x1: u64,
        x2: u64,
        lr: u64,
        user_data: *mut c_void,
    );

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct RunidbgQbdiCallbacks {
        pub on_preinst: Option<PreInstFn>,
        pub on_mem_access: Option<MemAccessFn>,
        pub on_exec_transfer: Option<ExecTransferFn>,
        pub user_data: *mut c_void,
        pub fb_min: u64,
        pub fb_max: u64,
        pub target_bloom0: u64,
        pub target_bloom1: u64,
        pub has_svc_handler: u8,
    }

    extern "C" {
        #[cfg(target_os = "android")]
        pub fn runidbg_qbdi_set_mmap_tracker(
            on_mmap: extern "C" fn(u64, usize),
            on_munmap: extern "C" fn(u64, usize),
        );

        pub fn runidbg_qbdi_vm_create(
            stack_size: u32,
            scs_size: u32,
            record_mem: u8,
            hook_transfers: u8,
            enable_bti: u8,
            bypass_pauth: u8,
            out_info: *mut RunidbgQbdiVmInfo,
        ) -> *mut RunidbgQbdiVm;

        pub fn runidbg_qbdi_vm_destroy(wrap: *mut RunidbgQbdiVm);

        pub fn runidbg_qbdi_vm_set_ranges(
            wrap: *mut RunidbgQbdiVm,
            starts: *const u64,
            ends: *const u64,
            count: usize,
        );

        pub fn runidbg_qbdi_vm_clear_cache(wrap: *mut RunidbgQbdiVm, start: u64, end: u64);

        pub fn runidbg_qbdi_vm_run(
            wrap: *mut RunidbgQbdiVm,
            start_pc: u64,
            stop_pc: u64,
            io_ctx: *mut RunidbgQbdiContext,
            cbs: *const RunidbgQbdiCallbacks,
        ) -> u8;
    }
}

#[cfg(feature = "qbdi")]
const QBDI_ACTION_CONTINUE: i32 = 0;
#[cfg(feature = "qbdi")]
const QBDI_ACTION_BREAK_TO_VM: i32 = 1;
#[cfg(feature = "qbdi")]
const QBDI_ACTION_STOP: i32 = 2;
/// 位标志：跳过本条指令的 `shim_mem_cb`（在 C++ 侧短路，避免 `getInstMemoryAccess()` 堆分配）
#[cfg(feature = "qbdi")]
const QBDI_FLAG_SKIP_MEM: i32 = 1 << 2;
/// 位标志：通知 C++ 侧关闭 `tracing_active`，后续非 SVC/非包围盒指令零 FFI 直接放行
#[cfg(feature = "qbdi")]
const QBDI_FLAG_STOP_TRACING: i32 = 1 << 3;
/// Android/Linux 独立 ShadowCallStack (`X18`) 缓冲区大小（32 KiB，配合首尾警戒页）
#[cfg(feature = "qbdi")]
const QBDI_SCS_SIZE: u32 = 32 * 1024;
/// 单次调用最大挂起原生外部调用追踪栈深度（防止尾调用不配对导致无限增长）
#[cfg(feature = "qbdi")]
const MAX_PENDING_HLE_TRANSFERS: usize = 64;
/// ARM64 `svc #0` 指令机器码
#[cfg(feature = "qbdi")]
const ARM64_SVC_0_OPCODE: u32 = 0xD400_0001;

/// 预分类后的原生外部函数缓存项（纯 `Copy`，零 `String` 分配与零字符串匹配）
#[cfg(feature = "qbdi")]
#[derive(Clone, Copy)]
struct CachedNativeSym {
    cxa: CxaGuardOp,
    hle: Option<NativeHleKind>,
    fbase: u64,
}

#[cfg(feature = "qbdi")]
impl CachedNativeSym {
    const EMPTY: Self = Self {
        cxa: CxaGuardOp::None,
        hle: None,
        fbase: 0,
    };
}

#[cfg(feature = "qbdi")]
fn seed_classified_libc_symbols(cache: &mut HashMap<u64, CachedNativeSym>) {
    for_each_libc_ifunc_symbol(|va, name| {
        let (cxa, hle) = classify_symbol_name(name);
        cache
            .entry(va)
            .or_insert(CachedNativeSym { cxa, hle, fbase: 0 });
    });
}

#[cfg(feature = "qbdi")]
struct PendingTransfer {
    target_pc: u64,
    arg0: u64,
    arg1: u64,
    arg2: u64,
    caller_pc: u64,
}

#[cfg(feature = "qbdi")]
struct PooledQbdiVm {
    raw: *mut ffi::RunidbgQbdiVm,
    stack_stealth_token: u64,
    scs_stealth_token: u64,
    stack_usable_start: u64,
    stack_usable_top: u64,
    scs_usable_base: u64,
    stack_size: usize,
    trace_level: TraceLevel,
    trace_capacity: usize,
    tracer: BinaryTracer,
    router_epoch: u64,
    /// 与 `router_epoch` 同步的活跃 Hook 快照、回退跳板包围盒、双 64-bit Bloom 位图与扁平跳转表 `(target_pc, fallback_addr, hook_idx)`
    cached_active_hooks: Vec<Arc<HookEntry>>,
    cached_target_redirects: Vec<(u64, u64, usize)>,
    fb_min: u64,
    fb_max: u64,
    target_bloom0: u64,
    target_bloom1: u64,
    /// 16 槽直接映射快速缓存 + 预分类符号表（高频交替逃逸 0 哈希、0 堆分配、0 字符串解析）
    fast_sym_table: [(u64, CachedNativeSym); FAST_SYM_SLOTS],
    symbol_cache: HashMap<u64, CachedNativeSym>,
    cxa_abort_cache: HashMap<u64, u64>,
    /// 若本 VM 在 `vm->run()` 期间被目标 `siglongjmp` 非局部脱离，立即置 `true`，
    /// 保证 `QbdiLease::drop`（即使在提前返回或 `trace_sink` panic 展开路径下）直接销毁而不归还池中。
    poisoned: bool,
}

#[cfg(feature = "qbdi")]
#[allow(clippy::type_complexity)]
fn compute_hook_filters(hooks: &[Arc<HookEntry>]) -> (u64, u64, u64, u64, Vec<(u64, u64, usize)>) {
    let mut fb_min = u64::MAX;
    let mut fb_max = 0u64;
    let mut target_bloom0 = 0u64;
    let mut target_bloom1 = 0u64;
    let mut target_redirects = Vec::with_capacity(hooks.len());
    for (idx, h) in hooks.iter().enumerate() {
        let s = h.fallback_addr;
        let e = s.saturating_add(h.fallback_len as u64);
        if s < e {
            fb_min = fb_min.min(s);
            fb_max = fb_max.max(e);
        }
        let t = untag_tbi(h.target_pc);
        if t != 0 {
            let (b0, b1) = target_bloom_bits(t);
            target_bloom0 |= b0;
            target_bloom1 |= b1;
            target_redirects.push((t, h.fallback_addr, idx));
        }
    }
    if fb_min == u64::MAX {
        fb_min = 0;
    }
    (
        fb_min,
        fb_max,
        target_bloom0,
        target_bloom1,
        target_redirects,
    )
}

#[cfg(feature = "qbdi")]
impl PooledQbdiVm {
    fn create(level: TraceLevel, capacity: usize, stack_size: usize) -> Result<Self, String> {
        #[cfg(target_os = "android")]
        {
            static INIT_TRACKER: std::sync::Once = std::sync::Once::new();
            INIT_TRACKER.call_once(|| {
                // SAFETY: 在首次创建 QBDI::VM 前注册匿名 mmap/munmap Stealth 追踪回调
                unsafe {
                    ffi::runidbg_qbdi_set_mmap_tracker(
                        crate::android::svc::stealth_track_anon_mmap,
                        crate::android::svc::stealth_track_anon_munmap,
                    );
                }
            });
        }

        let record_mem = u8::from(level == TraceLevel::Full);
        let hook_transfers = 1u8;
        let (hw_bti, hw_paca) = detect_qbdi_hwcap_flags();
        let enable_bti = u8::from(hw_bti);
        let bypass_pauth = u8::from(hw_paca);
        let scs_size = if cfg!(any(target_os = "android", target_os = "linux")) {
            QBDI_SCS_SIZE
        } else {
            0
        };

        let mut info = ffi::RunidbgQbdiVmInfo::default();
        // SAFETY: 调用本 crate 静态编译的 C++ shim 分配 QBDI::VM、双警戒页虚拟栈与独立 SCS
        let raw = unsafe {
            ffi::runidbg_qbdi_vm_create(
                stack_size.clamp(256 * 1024, 8 * 1024 * 1024) as u32,
                scs_size,
                record_mem,
                hook_transfers,
                enable_bti,
                bypass_pauth,
                &mut info,
            )
        };
        if raw.is_null()
            || info.stack_mmap_base == 0
            || info.stack_mmap_end <= info.stack_mmap_base
            || info.stack_usable_top <= info.stack_usable_start
        {
            return Err("初始化 QBDI::VM 或分配虚拟栈/SCS 失败".to_string());
        }

        let stack_stealth_token =
            register_stealth_hidden_range(info.stack_mmap_base, info.stack_mmap_end);
        let scs_stealth_token = if info.scs_mmap_base != 0 && info.scs_mmap_end > info.scs_mmap_base
        {
            register_stealth_hidden_range(info.scs_mmap_base, info.scs_mmap_end)
        } else {
            0
        };

        let mut symbol_cache = HashMap::with_capacity(64);
        seed_classified_libc_symbols(&mut symbol_cache);

        Ok(Self {
            raw,
            stack_stealth_token,
            scs_stealth_token,
            stack_usable_start: info.stack_usable_start,
            stack_usable_top: info.stack_usable_top,
            scs_usable_base: info.scs_usable_base,
            stack_size,
            trace_level: level,
            trace_capacity: capacity,
            tracer: BinaryTracer::new_in_memory_with_level(capacity, level),
            router_epoch: u64::MAX,
            cached_active_hooks: Vec::new(),
            cached_target_redirects: Vec::new(),
            fb_min: 0,
            fb_max: 0,
            target_bloom0: 0,
            target_bloom1: 0,
            fast_sym_table: [(0, CachedNativeSym::EMPTY); FAST_SYM_SLOTS],
            symbol_cache,
            cxa_abort_cache: HashMap::new(),
            poisoned: false,
        })
    }

    /// 随 `router_epoch` 一次性同步：模块可执行区间 + 全部活跃 Hook 回退跳板区间 + 包围盒 + 符号缓存。
    /// 先在单把 `router.read()` 下获取 `ep_before` 与模块区间，再快照 `hooks`，最后复验 `ep_after == ep_before`
    /// 且未合成推入已卸载的 `current_entry` 才提交 `self.router_epoch`，彻底消除撕裂快照与幽灵 Hook 钉死风险！
    fn sync_instrumented_state(
        &mut self,
        router: &Arc<RwLock<MemoryRouter>>,
        rt: &HybridRuntime,
        current_entry: &Arc<HookEntry>,
    ) {
        let cur_epoch_fast = router.read().map(|r| r.epoch()).unwrap_or(0);
        if cur_epoch_fast == self.router_epoch
            && self
                .cached_active_hooks
                .iter()
                .any(|h| h.hook_id == current_entry.hook_id)
        {
            return;
        }

        // 1. 先读 ep_before 与模块区间（所有 mutator 均先改 hooks 后 bump_epoch，故后续快照必包含 <= ep_before 的全部变更）
        let (ep_before, mut starts, mut ends) = {
            let Ok(r) = router.read() else {
                return;
            };
            let ep = r.epoch();
            let mut starts = Vec::with_capacity(r.emulated_modules().len() + 8);
            let mut ends = Vec::with_capacity(starts.capacity());
            for m in r.emulated_modules() {
                if m.rx_ranges.is_empty() {
                    if m.base < m.end {
                        starts.push(m.base);
                        ends.push(m.end);
                    }
                } else {
                    for &(s, e) in &m.rx_ranges {
                        if s < e {
                            starts.push(s);
                            ends.push(e);
                        }
                    }
                }
            }
            (ep, starts, ends)
        };

        // 2. 读取活跃 Hook 快照；若在途调用的 current_entry 刚被并发卸载，仅临时补入本次调用并拒绝提交 epoch
        let mut active_hooks = rt.snapshot_active_hooks();
        let pushed_synthetic = !active_hooks
            .iter()
            .any(|h| h.hook_id == current_entry.hook_id);
        if pushed_synthetic {
            active_hooks.push(Arc::clone(current_entry));
        }

        for h in &active_hooks {
            let s = h.fallback_addr;
            let e = s.saturating_add(h.fallback_len as u64);
            if s < e {
                starts.push(s);
                ends.push(e);
            }
        }

        // SAFETY: raw 有效且 starts/ends 等长；C++ 端会同步 clearAllCache() 防止执行过期 JIT 块
        unsafe {
            ffi::runidbg_qbdi_vm_set_ranges(self.raw, starts.as_ptr(), ends.as_ptr(), starts.len());
        }

        let (fb_min, fb_max, target_bloom0, target_bloom1, target_redirects) =
            compute_hook_filters(&active_hooks);
        self.cached_active_hooks = active_hooks;
        self.cached_target_redirects = target_redirects;
        self.fb_min = fb_min;
        self.fb_max = fb_max;
        self.target_bloom0 = target_bloom0;
        self.target_bloom1 = target_bloom1;

        self.symbol_cache.clear();
        seed_classified_libc_symbols(&mut self.symbol_cache);
        self.fast_sym_table = [(0, CachedNativeSym::EMPTY); FAST_SYM_SLOTS];
        self.cxa_abort_cache.clear();

        // 3. 仅当快照期间未发生并发 epoch 变更且未合成推入已卸载 Hook 时才锁定 self.router_epoch；
        //    否则保持 u64::MAX，下一次调用自动重同步并驱逐临时/过期条目。
        let ep_after = router.read().map(|r| r.epoch()).unwrap_or(u64::MAX);
        self.router_epoch = if !pushed_synthetic && ep_after == ep_before {
            ep_before
        } else {
            u64::MAX
        };
    }

    #[inline]
    fn resolve_native_sym_classified(&mut self, addr: u64) -> CachedNativeSym {
        let canonical = untag_tbi(addr);
        if canonical == 0 {
            return CachedNativeSym::EMPTY;
        }
        // 16 槽直接映射快路径：覆盖高频交替调用（malloc/free、lock/unlock 等），O(1) 零哈希、零堆分配
        let slot = fast_sym_slot(canonical);
        let cached_slot = self.fast_sym_table[slot];
        if cached_slot.0 == canonical {
            return cached_slot.1;
        }
        if let Some(&cached) = self.symbol_cache.get(&canonical) {
            self.fast_sym_table[slot] = (canonical, cached);
            return cached;
        }
        // Cache miss：仅首次执行 dladdr + 字符串预分类
        // SAFETY: dladdr 为只读符号查询
        let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
        let ok = unsafe { libc::dladdr(canonical as *const c_void, &mut info) };
        let fbase = if ok != 0 && !info.dli_fbase.is_null() {
            untag_tbi(info.dli_fbase as usize as u64)
        } else {
            0
        };
        let (cxa, hle) =
            if ok != 0 && !info.dli_sname.is_null() && info.dli_saddr == canonical as *mut c_void {
                // SAFETY: dladdr 返回有效 NUL 结尾 C 字符串
                unsafe { CStr::from_ptr(info.dli_sname) }
                    .to_str()
                    .ok()
                    .map(classify_symbol_name)
                    .unwrap_or((CxaGuardOp::None, None))
            } else {
                (CxaGuardOp::None, None)
            };
        let entry = CachedNativeSym { cxa, hle, fbase };
        if self.symbol_cache.len() >= MAX_SYMBOL_CACHE_ENTRIES {
            self.symbol_cache.clear();
            seed_classified_libc_symbols(&mut self.symbol_cache);
            self.fast_sym_table = [(0, CachedNativeSym::EMPTY); FAST_SYM_SLOTS];
        }
        self.symbol_cache.insert(canonical, entry);
        self.fast_sym_table[slot] = (canonical, entry);
        entry
    }

    fn resolve_cxa_guard_abort(&mut self, fbase: u64) -> u64 {
        if let Some(&cached) = self.cxa_abort_cache.get(&fbase) {
            return cached;
        }
        let va = resolve_cxa_guard_abort_in_dso(fbase);
        self.cxa_abort_cache.insert(fbase, va);
        va
    }
}

#[cfg(feature = "qbdi")]
impl Drop for PooledQbdiVm {
    fn drop(&mut self) {
        // 先销毁 VM 并完成 munmap，再按唯一 token 注销 Stealth 隐藏区间，彻底消除暴露窗口
        // SAFETY: 独占释放 C++ shim 持有的 QBDI::VM、虚拟栈与 SCS
        unsafe {
            ffi::runidbg_qbdi_vm_destroy(self.raw);
        }
        self.raw = ptr::null_mut();
        unregister_stealth_hidden_range(self.stack_stealth_token);
        unregister_stealth_hidden_range(self.scs_stealth_token);
    }
}

#[cfg(feature = "qbdi")]
struct QbdiPoolState {
    vms: Vec<PooledQbdiVm>,
    active_depth: usize,
}

#[cfg(feature = "qbdi")]
thread_local! {
    static QBDI_THREAD_POOL: RefCell<QbdiPoolState> = const {
        RefCell::new(QbdiPoolState {
            vms: Vec::new(),
            active_depth: 0,
        })
    };
}

#[cfg(feature = "qbdi")]
struct QbdiLease {
    vm: Option<PooledQbdiVm>,
}

#[cfg(feature = "qbdi")]
impl QbdiLease {
    fn acquire(
        level: TraceLevel,
        capacity: usize,
        stack_size: usize,
        max_depth: usize,
    ) -> Result<Option<Self>, String> {
        let popped = QBDI_THREAD_POOL
            .try_with(|cell| {
                let Ok(mut st) = cell.try_borrow_mut() else {
                    return None;
                };
                if st.active_depth >= max_depth || current_thread_active_hook_depth() > max_depth {
                    return None;
                }
                st.active_depth += 1;
                let found = st
                    .vms
                    .iter()
                    .rposition(|v| {
                        v.trace_level == level
                            && v.trace_capacity == capacity
                            && v.stack_size == stack_size
                    })
                    .map(|idx| st.vms.swap_remove(idx));
                Some(found)
            })
            .ok()
            .flatten();

        let Some(maybe_vm) = popped else {
            return Ok(None);
        };

        let vm = match maybe_vm {
            Some(v) => v,
            None => match PooledQbdiVm::create(level, capacity, stack_size) {
                Ok(v) => v,
                Err(err) => {
                    let _ = QBDI_THREAD_POOL.try_with(|cell| {
                        if let Ok(mut st) = cell.try_borrow_mut() {
                            st.active_depth = st.active_depth.saturating_sub(1);
                        }
                    });
                    return Err(err);
                }
            },
        };
        Ok(Some(Self { vm: Some(vm) }))
    }

    fn as_mut(&mut self) -> &mut PooledQbdiVm {
        self.vm.as_mut().expect("QbdiLease already released")
    }
}

#[cfg(feature = "qbdi")]
impl Drop for QbdiLease {
    fn drop(&mut self) {
        if let Some(vm) = self.vm.take() {
            let poisoned = vm.poisoned;
            let unreturned = QBDI_THREAD_POOL
                .try_with(|cell| {
                    if let Ok(mut st) = cell.try_borrow_mut() {
                        st.active_depth = st.active_depth.saturating_sub(1);
                        if !poisoned && st.vms.len() < 4 {
                            st.vms.push(vm);
                            return None;
                        }
                    }
                    Some(vm)
                })
                .ok()
                .flatten();
            drop(unreturned);
        }
    }
}

#[cfg(feature = "qbdi")]
struct ActiveCallState<'a> {
    pooled: &'a mut PooledQbdiVm,
    vm_raw: *mut ffi::RunidbgQbdiVm,
    stack_usable_start: u64,
    stack_usable_top: u64,
    fb_min: u64,
    fb_max: u64,
    target_bloom0: u64,
    target_bloom1: u64,
    trace_level: TraceLevel,
    trace_limit: u64,
    svc_handler: Option<SvcHandler>,
    entry_target_pc: u64,
    last_recorded_pc: u64,
    escapes: u64,
    svc_count: u64,
    terminated_by_exit: bool,
    fatal_error: Option<String>,
    pending_transfers: Vec<PendingTransfer>,
    cxa_guards: CxaGuardTracker,
    /// 按 `pooled.cached_active_hooks` 下标统计被外层 QBDI 执行吸收的内层兄弟 Hook 命中次数
    absorbed_counts: Vec<u64>,
}

#[cfg(feature = "qbdi")]
impl ActiveCallState<'_> {
    #[inline]
    fn flush_hle_transfer(&mut self, tr: PendingTransfer, ret0: u64) {
        let sym = self.pooled.resolve_native_sym_classified(tr.target_pc);

        // C++ 静态初始化守卫必须跨所有录制级别（含 Fast 与 max_insns 截断后）持续追踪
        match sym.cxa {
            CxaGuardOp::Acquire if (ret0 as i32) != 0 => {
                let abort_fn_pc = self.pooled.resolve_cxa_guard_abort(sym.fbase);
                self.cxa_guards.on_acquire(tr.arg0, abort_fn_pc);
            }
            CxaGuardOp::ReleaseOrAbort => {
                self.cxa_guards.on_finish(tr.arg0);
            }
            _ => {}
        }

        if self.trace_level == TraceLevel::Fast || !self.pooled.tracer.is_active() {
            return;
        }
        let Some(hle_kind) = sym.hle else {
            return;
        };

        let mut ev_buf = [None, None, None];
        let count = emit_native_hle_events(
            hle_kind,
            tr.arg0,
            tr.arg1,
            tr.arg2,
            ret0,
            tr.caller_pc,
            &mut ev_buf,
        );
        if count == 0 {
            return;
        }
        let record_payload = self.trace_level == TraceLevel::Full;
        for ev in ev_buf[..count].iter().flatten().copied() {
            if record_payload && ev.kind == ExtKind::HleMemcpy && ev.dst != 0 && ev.len > 0 {
                let mut copy_buf = [0u8; MAX_HLE_MEM_WRITE_PAYLOAD_BYTES];
                let want = (ev.len as usize).min(MAX_HLE_MEM_WRITE_PAYLOAD_BYTES);
                let copy_len = safe_read_mem_for_trace(
                    ev.dst,
                    &mut copy_buf[..want],
                    self.stack_usable_start,
                    self.stack_usable_top,
                );
                self.pooled.tracer.record_hle_event(ev);
                if copy_len > 0 {
                    self.pooled.tracer.record_mem_write_slice(
                        ev.dst,
                        &copy_buf[..copy_len],
                        ev.caller_pc,
                    );
                }
            } else {
                self.pooled.tracer.record_hle_event(ev);
                if record_payload && ev.kind == ExtKind::HleMemset && ev.dst != 0 && ev.len > 0 {
                    self.pooled.tracer.record_mem_fill_bytes(
                        ev.dst,
                        ev.subop_or_byte,
                        ev.len as usize,
                        ev.caller_pc,
                    );
                }
            }
        }
    }
}

/// 在不引发 SIGSEGV / MTE SEGV_MTESERR 的前提下安全读取宿主内存：
/// - 若地址完全落在当前 QBDI VM 私有双警戒页虚拟栈内，直接内存拷贝（消除 80%+ `LDP`/`STP` 系统调用）；
/// - 其余堆/外部内存走 `safe_read_host_bytes`（支持跨 VMA 与非缓存 `process_vm_readv` fault-safe 读取）。
#[cfg(feature = "qbdi")]
#[inline]
fn safe_read_mem_for_trace(
    addr: u64,
    dst: &mut [u8],
    stack_usable_start: u64,
    stack_usable_top: u64,
) -> usize {
    if dst.is_empty() {
        return 0;
    }
    let canonical = untag_tbi(addr);
    if canonical == 0 {
        return 0;
    }
    if canonical >= stack_usable_start {
        if let Some(end) = canonical.checked_add(dst.len() as u64) {
            if end <= stack_usable_top {
                // SAFETY: [canonical, end) 完全位于当前线程独占的 QBDI 匿名可读可写虚拟栈可用区内
                // （非 MTE 堆、无并发 munmap，两端有 PROT_NONE 警戒页保护）
                unsafe {
                    ptr::copy_nonoverlapping(canonical as *const u8, dst.as_mut_ptr(), dst.len());
                }
                return dst.len();
            }
        }
    }
    safe_read_host_bytes(addr, dst)
}

#[cfg(feature = "qbdi")]
#[inline]
fn mask_mem_value(value: u64, size: u16) -> u64 {
    match size {
        0 => 0,
        1..=7 => value & ((1u64 << (size * 8)) - 1),
        _ => value,
    }
}

#[cfg(feature = "qbdi")]
extern "C" fn qbdi_on_preinst(
    pc: u64,
    opcode: u32,
    regs32_ptr: *const u64,
    inout_pc: *mut u64,
    inout_x0: *mut u64,
    user_data: *mut c_void,
) -> i32 {
    if user_data.is_null() || regs32_ptr.is_null() {
        return QBDI_ACTION_CONTINUE | QBDI_FLAG_SKIP_MEM;
    }
    // SAFETY: user_data 在 runidbg_qbdi_vm_run 同步调用期间独占指向 ActiveCallState
    let state = unsafe { &mut *(user_data as *mut ActiveCallState<'_>) };
    // SAFETY: shim 零拷贝传入连续 32 个 u64 (X0..X30, SP)
    let regs = unsafe { &*(regs32_ptr as *const [u64; 32]) };

    let mut skip_mem = false;
    let mut effective_pc = pc;
    let mut effective_opcode = opcode;
    let mut in_fallback = false;

    // 1. 包围盒快速剪枝：99.9% 普通指令只需 1–2 次整数比较即可跳过全部 Hook 回退跳板扫描
    if pc >= state.fb_min && pc < state.fb_max {
        for hook in &state.pooled.cached_active_hooks {
            let fb_start = hook.fallback_addr;
            let fb_end = fb_start.saturating_add(hook.fallback_len as u64);
            if pc >= fb_start && pc < fb_end {
                in_fallback = true;
                let body_start = fb_start.saturating_add(4);
                if pc < body_start || pc >= hook.fallback_body_end {
                    return QBDI_ACTION_CONTINUE | QBDI_FLAG_SKIP_MEM;
                }
                let reloc_off = (pc - body_start) as u16;
                if let Some(span) = hook
                    .reloc_spans
                    .iter()
                    .find(|s| reloc_off >= s.reloc_start && reloc_off < s.reloc_end)
                {
                    if reloc_off == span.reloc_start {
                        effective_pc = hook.target_pc.wrapping_add(u64::from(span.orig_off));
                        effective_opcode = span.orig_word;
                        if span.reloc_end.saturating_sub(span.reloc_start) > 4 {
                            skip_mem = true;
                        }
                    } else {
                        let allow_mem = span.last_insn_has_real_mem
                            && reloc_off.saturating_add(4) == span.reloc_end;
                        return if allow_mem {
                            QBDI_ACTION_CONTINUE
                        } else {
                            QBDI_ACTION_CONTINUE | QBDI_FLAG_SKIP_MEM
                        };
                    }
                } else {
                    return QBDI_ACTION_CONTINUE | QBDI_FLAG_SKIP_MEM;
                }
                break;
            }
        }
    }

    // 2. 双 64-bit Bloom 快速剪枝 + 扁平跳转表：模块内直接调用任意已 Hook `target_pc`（自递归或兄弟 Hook）
    //    原地切至 `fallback_addr`；即使 20 个分散全 SO 的 Hook 也能用 4 条位运算拦截 >93% 无关指令，
    //    且偶发误报时仅扫描紧凑 `[(u64, u64)]`，零 `Arc<HookEntry>` 指针追踪。
    if !in_fallback {
        let canonical_pc = untag_tbi(pc);
        let (b0, b1) = target_bloom_bits(canonical_pc);
        if (state.target_bloom0 & b0) != 0 && (state.target_bloom1 & b1) != 0 {
            if let Some(&(_, fallback_addr, hook_idx)) = state
                .pooled
                .cached_target_redirects
                .iter()
                .find(|&&(t, _, _)| t == canonical_pc)
            {
                if canonical_pc != untag_tbi(state.entry_target_pc) {
                    if let Some(slot) = state.absorbed_counts.get_mut(hook_idx) {
                        *slot = slot.saturating_add(1);
                    }
                }
                // SAFETY: inout_pc 由 shim 传入有效栈指针
                unsafe {
                    if !inout_pc.is_null() {
                        *inout_pc = fallback_addr;
                    }
                }
                return QBDI_ACTION_BREAK_TO_VM | QBDI_FLAG_SKIP_MEM;
            }
        }
    }

    // 3. 记录当前指令（若已达 max_insns 则置 STOP_TRACING 通知 C++ 侧后续极速短路）
    let mut stop_tracing_flag = 0i32;
    if state.pooled.tracer.is_active() {
        if state.trace_limit > 0 && state.pooled.tracer.stats.total_insns >= state.trace_limit {
            state.pooled.tracer.set_active(false);
            skip_mem = true;
            stop_tracing_flag = QBDI_FLAG_STOP_TRACING;
        } else {
            match state.trace_level {
                TraceLevel::Fast => state
                    .pooled
                    .tracer
                    .record_fast(effective_pc, effective_opcode),
                TraceLevel::RegDelta | TraceLevel::Full => {
                    state
                        .pooled
                        .tracer
                        .record_step(effective_pc, effective_opcode, regs);
                }
            }
            state.last_recorded_pc = effective_pc;
        }
    } else {
        skip_mem = true;
        stop_tracing_flag = QBDI_FLAG_STOP_TRACING;
    }

    let flags = stop_tracing_flag | if skip_mem { QBDI_FLAG_SKIP_MEM } else { 0 };

    // 4. `SVC #0` 统一处理（不误受 `stealth` 门控，且响应 `memory_mutated` 清缓存）
    if effective_opcode == ARM64_SVC_0_OPCODE {
        if let Some(ref handler) = state.svc_handler {
            state.svc_count += 1;
            let args = SvcArgs {
                nr: regs[8],
                x: [regs[0], regs[1], regs[2], regs[3], regs[4], regs[5]],
                caller_pc: effective_pc,
            };
            match handler(&args) {
                Ok(res) => {
                    if let Some(hle) = res.hle_event {
                        if state.trace_level != TraceLevel::Fast && state.pooled.tracer.is_active()
                        {
                            state.pooled.tracer.record_hle_event(hle);
                        }
                    }
                    if res.memory_mutated {
                        let (flush_start, flush_end) = match args.nr {
                            SYS_MUNMAP | SYS_MPROTECT => {
                                let s = untag_tbi(args.x[0]);
                                (s, s.saturating_add(args.x[1]))
                            }
                            _ => (0, 0),
                        };
                        // SAFETY: vm_raw 在当前 run 期间有效
                        unsafe {
                            ffi::runidbg_qbdi_vm_clear_cache(state.vm_raw, flush_start, flush_end);
                        }
                    }
                    // SAFETY: inout_x0 / inout_pc 由 shim 传入有效栈指针
                    unsafe {
                        if !inout_x0.is_null() {
                            *inout_x0 = res.ret_x0;
                        }
                        if !inout_pc.is_null() {
                            *inout_pc = pc.wrapping_add(4);
                        }
                    }
                    if res.terminate_emulation {
                        state.terminated_by_exit = true;
                        return QBDI_ACTION_STOP | QBDI_FLAG_SKIP_MEM | stop_tracing_flag;
                    }
                    return QBDI_ACTION_BREAK_TO_VM | QBDI_FLAG_SKIP_MEM | stop_tracing_flag;
                }
                Err(msg) => {
                    state.fatal_error = Some(msg);
                    return QBDI_ACTION_STOP | QBDI_FLAG_SKIP_MEM | stop_tracing_flag;
                }
            }
        }
    }

    QBDI_ACTION_CONTINUE | flags
}

#[cfg(feature = "qbdi")]
extern "C" fn qbdi_on_mem_access(
    access_type: u8,
    addr: u64,
    size: u16,
    value: u64,
    unknown_val: u8,
    user_data: *mut c_void,
) {
    if user_data.is_null() || size == 0 {
        return;
    }
    // SAFETY: user_data 在 runidbg_qbdi_vm_run 同步调用期间独占指向 ActiveCallState
    let state = unsafe { &mut *(user_data as *mut ActiveCallState<'_>) };

    let is_read = (access_type & 1) != 0;
    let is_write = (access_type & 2) != 0;
    let is_rmw = is_read && is_write;
    let is_unknown = unknown_val != 0;

    if size <= 8 && !is_unknown {
        let masked = mask_mem_value(value, size);
        // `QBDI::MemoryAccess` 仅含单个 `value` 字段；POSTINST 触发的 RMW（`is_rmw`）避免将写后值重复冒充为 MemRead
        if is_read && !is_rmw {
            state
                .pooled
                .tracer
                .record_mem_access(false, addr, size as usize, masked);
        }
        if is_write {
            state
                .pooled
                .tracer
                .record_mem_access(true, addr, size as usize, masked);
        }
        return;
    }

    // 多字访存（LDP/STP/NEON Q）或 MEMORY_UNKNOWN_VALUE：
    // 私有虚拟栈区间直读零系统调用，外部/堆地址走 fault-safe `safe_read_host_bytes`。
    let capped = (size as usize).min(64);
    let mut buf = [0u8; 64];
    let got = safe_read_mem_for_trace(
        addr,
        &mut buf[..capped],
        state.stack_usable_start,
        state.stack_usable_top,
    );
    if got == 0 {
        return;
    }

    let emit_chunks = |tracer: &mut BinaryTracer, write_flag: bool| {
        let mut off = 0usize;
        while off < got {
            let rem = got - off;
            let chunk = if rem >= 8 {
                8
            } else if rem >= 4 {
                4
            } else if rem >= 2 {
                2
            } else {
                1
            };
            let mut raw = [0u8; 8];
            raw[..chunk].copy_from_slice(&buf[off..off + chunk]);
            let val = u64::from_le_bytes(raw);
            tracer.record_mem_access(write_flag, addr.wrapping_add(off as u64), chunk, val);
            off += chunk;
        }
    };

    if is_read && !is_rmw {
        emit_chunks(&mut state.pooled.tracer, false);
    }
    if is_write {
        emit_chunks(&mut state.pooled.tracer, true);
    }
}

#[cfg(feature = "qbdi")]
extern "C" fn qbdi_on_exec_transfer(
    is_call: u8,
    target_pc: u64,
    x0: u64,
    x1: u64,
    x2: u64,
    lr_raw: u64,
    user_data: *mut c_void,
) {
    if user_data.is_null() {
        return;
    }
    // SAFETY: user_data 在回调期间有效
    let state = unsafe { &mut *(user_data as *mut ActiveCallState<'_>) };

    if is_call != 0 {
        state.escapes += 1;
        // Fast 模式不产出 HLE 扩展事件，直接跳过 caller_pc 与 fallback 扫描
        let caller_pc = if state.trace_level == TraceLevel::Fast {
            0
        } else {
            let lr = untag_tbi(lr_raw);
            let lr_in_fallback = lr >= state.fb_min
                && lr < state.fb_max
                && state.pooled.cached_active_hooks.iter().any(|h| {
                    let s = h.fallback_addr;
                    let e = s.saturating_add(h.fallback_len as u64);
                    lr >= s && lr < e
                });
            if !lr_in_fallback && lr != emulation_return_sentinel() && lr >= 4 {
                lr_raw.wrapping_sub(4)
            } else if state.last_recorded_pc != 0 {
                state.last_recorded_pc
            } else {
                state.entry_target_pc
            }
        };
        if state.pending_transfers.len() >= MAX_PENDING_HLE_TRANSFERS {
            state.pending_transfers.remove(0);
        }
        state.pending_transfers.push(PendingTransfer {
            target_pc,
            arg0: x0,
            arg1: x1,
            arg2: x2,
            caller_pc,
        });
    } else if let Some(tr) = state.pending_transfers.pop() {
        state.flush_hle_transfer(tr, x0);
    }
}

/// 使用 QBDI 后端执行一次被 Hook 的目标函数并刷出 `.rtrace`
#[cfg(feature = "qbdi")]
pub(crate) fn run_qbdi_call(
    rt: &HybridRuntime,
    ctx: &mut SavedNativeContext,
    entry: &Arc<HookEntry>,
    hit_index: u64,
    cfg: &HybridConfig,
    trace_capacity: usize,
) -> Result<EmulateOutcome, EmulateError> {
    let make_setup_err = |msg: String| EmulateError {
        message: msg,
        can_fallback_natively: true,
        pc: entry.target_pc,
        lr: ctx.x[30],
        sp: ctx.sp,
        emu_x0: ctx.x[0],
        insns: 0,
        escapes: 0,
        svc_count: 0,
    };

    let Some(mut lease) = QbdiLease::acquire(
        cfg.trace_level,
        trace_capacity,
        cfg.qbdi_stack_size,
        cfg.max_reentry_depth.max(1),
    )
    .map_err(make_setup_err)?
    else {
        return Ok(EmulateOutcome::SkippedFallback);
    };

    let pooled = lease.as_mut();
    let router = rt.router();
    pooled.sync_instrumented_state(&router, rt, entry);

    // 1. 重置内存态 BinaryTracer（零重新分配，自动采集入口寄存器供 decompile v2 使用）
    pooled.tracer.reset_in_memory();
    pooled.tracer.set_record_entry_regs(true);
    pooled.tracer.set_active(true);

    // 2. 拷贝入口栈参数窗口（256B，16B 对齐）到双警戒页虚拟栈顶
    let vsp = (pooled.stack_usable_top & !15u64).saturating_sub(INCOMING_STACK_ARG_WINDOW as u64);
    let orig_sp_tagged = ctx.sp;
    // SAFETY: vsp..vsp + 256 位于 QBDI 虚拟栈可用区内且 16 字节对齐
    let dst_slice =
        unsafe { std::slice::from_raw_parts_mut(vsp as *mut u8, INCOMING_STACK_ARG_WINDOW) };
    dst_slice.fill(0);
    if is_process_mte_enabled() {
        let _ = safe_read_host_bytes(orig_sp_tagged, dst_slice);
    } else {
        let orig_sp = untag_tbi(orig_sp_tagged);
        let copy_len = query_host_region(orig_sp)
            .filter(|r| r.readable)
            .map(|r| (r.end.saturating_sub(orig_sp) as usize).min(INCOMING_STACK_ARG_WINDOW))
            .unwrap_or(0);
        if copy_len > 0 {
            // SAFETY: 非 MTE 进程且已通过宿主 VMA 校验可读
            unsafe {
                ptr::copy_nonoverlapping(
                    orig_sp_tagged as *const u8,
                    dst_slice.as_mut_ptr(),
                    copy_len,
                );
            }
        }
    }

    // 3. 构造完整 AAPCS64 输入现场；Android/Linux 上将 X18 切换至独立 SCS，杜绝宿主回调踩坏返回地址
    let mut io_ctx = ffi::RunidbgQbdiContext {
        x: ctx.x,
        sp: vsp,
        nzcv: ctx.nzcv,
        q: ctx.q,
    };
    let return_sentinel = emulation_return_sentinel();
    if pooled.scs_usable_base != 0 {
        io_ctx.x[18] = pooled.scs_usable_base;
    }
    io_ctx.x[30] = return_sentinel;

    // 4. 稳态热调用：所有活跃 Hook 跳板区间、双 64-bit Bloom 与扁平跳转表已由 sync_instrumented_state 缓存，零区间变更！
    let vm_raw = pooled.raw;
    let stack_usable_start = pooled.stack_usable_start;
    let stack_usable_top = pooled.stack_usable_top;
    let fb_min = pooled.fb_min;
    let fb_max = pooled.fb_max;
    let target_bloom0 = pooled.target_bloom0;
    let target_bloom1 = pooled.target_bloom1;

    let svc_handler = rt.svc_handler();
    let absorbed_len = pooled.cached_active_hooks.len();
    let has_svc_handler = u8::from(svc_handler.is_some());
    let mut call_state = ActiveCallState {
        pooled,
        vm_raw,
        stack_usable_start,
        stack_usable_top,
        fb_min,
        fb_max,
        target_bloom0,
        target_bloom1,
        trace_level: cfg.trace_level,
        trace_limit: cfg.max_insns as u64,
        svc_handler,
        entry_target_pc: entry.target_pc,
        last_recorded_pc: 0,
        escapes: 0,
        svc_count: 0,
        terminated_by_exit: false,
        fatal_error: None,
        pending_transfers: Vec::with_capacity(8),
        cxa_guards: CxaGuardTracker::new(),
        absorbed_counts: vec![0; absorbed_len],
    };

    let cbs = ffi::RunidbgQbdiCallbacks {
        on_preinst: Some(qbdi_on_preinst),
        on_mem_access: if cfg.trace_level == TraceLevel::Full {
            Some(qbdi_on_mem_access)
        } else {
            None
        },
        on_exec_transfer: Some(qbdi_on_exec_transfer),
        user_data: &mut call_state as *mut ActiveCallState<'_> as *mut c_void,
        fb_min,
        fb_max,
        target_bloom0,
        target_bloom1,
        has_svc_handler,
    };

    struct QbdiRunThunk {
        vm_raw: *mut ffi::RunidbgQbdiVm,
        start_pc: u64,
        stop_pc: u64,
        io_ctx: *mut ffi::RunidbgQbdiContext,
        cbs: *const ffi::RunidbgQbdiCallbacks,
        ok: u8,
    }
    extern "C" fn qbdi_run_body(raw: *mut c_void) {
        // SAFETY: raw 指向调用方栈帧上独占的 QbdiRunThunk
        let t = unsafe { &mut *(raw as *mut QbdiRunThunk) };
        t.ok =
            unsafe { ffi::runidbg_qbdi_vm_run(t.vm_raw, t.start_pc, t.stop_pc, t.io_ctx, t.cbs) };
    }
    let mut thunk = QbdiRunThunk {
        vm_raw,
        start_pc: entry.fallback_addr,
        stop_pc: return_sentinel,
        io_ctx: &mut io_ctx,
        cbs: &cbs,
        ok: 0,
    };
    let mut anchor = ReturnSentinelAnchor::with_emu_stack(
        call_state.stack_usable_start,
        call_state.stack_usable_top,
    );
    // SAFETY: 若目标通过信号处理器 siglongjmp 脱离 QBDI 并在真机完成原函数返回至哨兵，
    // runidbg_with_return_sentinel 返回 1 并无损恢复宿主调用栈与 X18！
    let jumped = unsafe {
        runidbg_with_return_sentinel(
            &mut anchor,
            qbdi_run_body,
            &mut thunk as *mut QbdiRunThunk as *mut c_void,
        )
    };
    let nonlocal_native_return = jumped != 0;
    let ok = if nonlocal_native_return {
        // 立即标记底层 VM 已污染，确保即使后续任何提前返回或 trace_sink panic 也不会把受损 VM 归还池中
        call_state.pooled.poisoned = true;
        io_ctx.x[..9].copy_from_slice(&anchor.ret_x);
        io_ctx.q[..8].copy_from_slice(&anchor.ret_q);
        io_ctx.nzcv = anchor.ret_nzcv;
        1u8
    } else {
        thunk.ok
    };

    // 仅当正常返回且恰好剩余 1 条挂起外部调用时才视作合法尾调用并刷出 HLE
    if ok != 0
        && !nonlocal_native_return
        && !call_state.terminated_by_exit
        && call_state.fatal_error.is_none()
        && call_state.pending_transfers.len() == 1
    {
        if let Some(tr) = call_state.pending_transfers.pop() {
            call_state.flush_hle_transfer(tr, io_ctx.x[0]);
        }
    }

    let escapes = call_state.escapes;
    let svc_count = call_state.svc_count;
    let terminated_by_exit = call_state.terminated_by_exit;
    let fatal_error = call_state.fatal_error.take();
    let recorded_insns = call_state.pooled.tracer.stats.recorded_insns;
    let total_insns = call_state.pooled.tracer.stats.total_insns;
    let absorbed_hooks: Vec<(String, u64)> = call_state
        .pooled
        .cached_active_hooks
        .iter()
        .zip(call_state.absorbed_counts.iter())
        .filter(|(_, &cnt)| cnt > 0)
        .map(|(h, &cnt)| (h.name.clone(), cnt))
        .collect();

    if let Some(err_msg) = fatal_error {
        if recorded_insns > 0 {
            rt.flush_tracer_to_sink(
                &call_state.pooled.tracer,
                "qbdi",
                entry,
                hit_index,
                escapes,
                svc_count,
                TraceFlushStatus::Error(&err_msg),
                &absorbed_hooks,
            );
        }
        return Err(EmulateError {
            message: err_msg,
            can_fallback_natively: total_insns == 0 && escapes == 0 && svc_count == 0,
            pc: call_state.last_recorded_pc,
            lr: io_ctx.x[30],
            sp: io_ctx.sp,
            emu_x0: io_ctx.x[0],
            insns: recorded_insns,
            escapes,
            svc_count,
        });
    }

    if ok == 0 && !terminated_by_exit {
        let msg = format!(
            "QBDI 执行异常终止 (last_pc=0x{:016x}, insns={recorded_insns})",
            call_state.last_recorded_pc
        );
        if recorded_insns > 0 {
            rt.flush_tracer_to_sink(
                &call_state.pooled.tracer,
                "qbdi",
                entry,
                hit_index,
                escapes,
                svc_count,
                TraceFlushStatus::Error(&msg),
                &absorbed_hooks,
            );
        }
        return Err(EmulateError {
            message: msg,
            can_fallback_natively: total_insns == 0 && escapes == 0 && svc_count == 0,
            pc: call_state.last_recorded_pc,
            lr: io_ctx.x[30],
            sp: io_ctx.sp,
            emu_x0: io_ctx.x[0],
            insns: recorded_insns,
            escapes,
            svc_count,
        });
    }

    // 正常返回（非异常中断）：解除 CxaGuardTracker 回滚触发器
    if !terminated_by_exit {
        call_state.cxa_guards.disarm();
    }

    // 5. 回写最终返回值（遵循 shadow_return 契约）
    if !cfg.shadow_return {
        ctx.x[..9].copy_from_slice(&io_ctx.x[..9]);
        ctx.q[..8].copy_from_slice(&io_ctx.q[..8]);
        ctx.nzcv = io_ctx.nzcv;
    }

    // 6. 打包压缩为标准 `.rtrace` 并投递至输出回调
    let flush_status = if nonlocal_native_return {
        TraceFlushStatus::NonlocalNativeReturn
    } else {
        TraceFlushStatus::Ok
    };
    rt.flush_tracer_to_sink(
        &call_state.pooled.tracer,
        "qbdi",
        entry,
        hit_index,
        escapes,
        svc_count,
        flush_status,
        &absorbed_hooks,
    );

    if terminated_by_exit {
        Ok(EmulateOutcome::TerminatedByExit)
    } else {
        Ok(EmulateOutcome::Completed)
    }
}

// ============================================================================
// 未启用 `qbdi` Feature 时的零依赖占位桩
// ============================================================================

#[cfg(not(feature = "qbdi"))]
pub(crate) fn run_qbdi_call(
    _rt: &HybridRuntime,
    ctx: &mut SavedNativeContext,
    entry: &std::sync::Arc<HookEntry>,
    _hit_index: u64,
    _cfg: &HybridConfig,
    _trace_capacity: usize,
) -> Result<EmulateOutcome, EmulateError> {
    Err(EmulateError {
        message: "当前二进制未开启 `qbdi` Cargo feature".to_string(),
        can_fallback_natively: true,
        pc: entry.target_pc,
        lr: ctx.x[30],
        sp: ctx.sp,
        emu_x0: ctx.x[0],
        insns: 0,
        escapes: 0,
        svc_count: 0,
    })
}
