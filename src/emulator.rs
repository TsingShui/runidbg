use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use unicorn_engine::unicorn_const::{Arch, Mode, Prot};
use unicorn_engine::{RegisterARM64, UcHookId, Unicorn};

#[cfg(feature = "dynarmic")]
use crate::backend::dynarmic_backend::DynarmicCpu;
#[cfg(all(feature = "hypervisor", target_os = "macos"))]
use crate::backend::hypervisor_backend::HypervisorCpu;
#[cfg(all(feature = "kvm", target_os = "linux"))]
use crate::backend::kvm_backend::KvmCpu;
#[cfg(any(
    feature = "dynarmic",
    all(feature = "kvm", target_os = "linux"),
    all(feature = "hypervisor", target_os = "macos")
))]
use crate::backend::ExternalBackend;
use crate::backend::{
    capture_generic_context, restore_generic_context, BackendKind, BackendWithData, CpuBackend,
    CpuEngine, RunStopReason, SVC_IMM_HLE_TRAMPOLINE, SVC_IMM_JNI_TRAMPOLINE, SVC_IMM_RET_MAGIC,
    SVC_IMM_SYSCALL,
};
use crate::cpu::{
    CpuContext, DEFAULT_STACK_GUARD, RET_MAGIC_ADDR, TLS_SLOT_ERRNO, TLS_SLOT_SELF,
    TLS_SLOT_STACK_GUARD, TLS_SLOT_THREAD_ID,
};
use crate::crash::{BreadcrumbRing, CrashReport};
use crate::diag::EnvDiag;
use crate::error::{EmuError, EmuResult};
use crate::jni::env::{JNI_TRAMPOLINE_BASE, JNI_TRAMPOLINE_SIZE};
use crate::jni::{DefaultJniHandler, JObjectRef, JniHandler, JniVm};
use crate::loader::trampoline::{PendingDlopen, TRAMPOLINE_BASE, TRAMPOLINE_SIZE};
#[cfg(feature = "apk")]
use crate::loader::ApkPackage;
use crate::loader::{
    dispatch_trampoline_slot, DynamicLibraryCapture, DynamicLinker, LoadedModule, TrampolineTable,
};
use crate::memory::{MemoryManager, PAGE_SIZE};
use crate::native_hooks::{
    NativeHookInfo, NativeHookManager, NativeHookSpec, NativeHookStateSnapshot,
};
use crate::os::syscall::{attach_syscall_hook_with_tables, dispatch_syscall_with_tables};
use crate::os::task::{WORKER_STACK_SIZE, WORKER_TLS_SIZE};
use crate::os::{DeviceProfile, ThreadBlockState, ThreadYieldRequest, VirtualFs, MAIN_THREAD_TID};
use crate::snapshot::EmuSnapshot;
use crate::tape::{
    is_zero_page, Tape, TapeCheckpointInfo, TapeFullState, TapeMeta, TapeSelector, TapeSummary,
};
use crate::tracer::{
    BinaryTracer, ThreadTraceMode, ThreadTracePool, ThreadTraceSummary, TraceFilter, TraceLevel,
    TraceReader, TraceSwitch,
};

/// 默认模拟堆基址与大小（32MB）
pub const DEFAULT_HEAP_BASE: u64 = 0x5000_0000;
pub const DEFAULT_HEAP_SIZE: u64 = 0x0200_0000;

/// 可选的自定义 Syscall 前置拦截回调
pub type SyscallInterceptor =
    Box<dyn FnMut(&mut Unicorn<'_, EmuState>, u64, &[u64; 6]) -> Option<u64>>;

/// 挂载在 Unicorn UserData 中的统一运行时状态
pub struct EmuState {
    pub mem: MemoryManager,
    pub vfs: VirtualFs,
    pub trampolines: TrampolineTable,
    pub jni: JniVm,
    pub tracer: BinaryTracer,
    pub(crate) thread_trace_pool: Option<ThreadTracePool>,
    pub syscall_interceptor: Option<SyscallInterceptor>,
    pub manual_stop: bool,
    /// 二期时间旅行 Hook 触发 `emu_stop()` 时置位，防止同一 PC 后续的 HLE/JNI Code Hook 二次执行
    pub(crate) tt_stopped_at_pc: bool,
    /// 指示当前 `TraceLevel::Fast` 的 `UC_HOOK_BLOCK` 是否晚于 `ActiveTimeTravelRecorder` 注册，
    /// 用于录制器在 `max_insns` 边界改写 `PC` 触发重译时精确避免 `Fast` 双重提交（含自循环 TB）
    pub(crate) fast_block_after_ttd_recorder: bool,
    pub(crate) active_call_depth: usize,
}

impl EmuState {
    #[inline]
    pub(crate) fn invalidate_all_tracer_insn_caches(&mut self) {
        if let Some(pool) = self.thread_trace_pool.as_mut() {
            pool.invalidate_all_insn_caches();
        } else {
            self.tracer.invalidate_insn_cache();
        }
    }

    #[inline]
    pub(crate) fn invalidate_all_tracer_insn_range(&mut self, addr: u64, size: usize) {
        if let Some(pool) = self.thread_trace_pool.as_mut() {
            pool.invalidate_all_insn_range(addr, size);
        } else {
            self.tracer.invalidate_insn_range(addr, size);
        }
    }

    #[inline]
    pub(crate) fn mark_all_tracers_regs_dirty(&mut self) {
        self.tracer.mark_regs_dirty();
        if let Some(pool) = self.thread_trace_pool.as_mut() {
            pool.mark_all_regs_dirty();
        }
    }
}

struct ExtDebugHook {
    trace_limit: u32,
    breakpoints: Vec<(u64, u64)>,
    on_pause: Box<dyn FnMut(u64, u64, &mut dyn CpuBackend)>,
}

struct OuterCallState {
    outer_ctx: crate::backend::GenericCpuContext,
    outer_tid: u64,
    outer_errno_addr: u64,
    outer_vfs_tid: u32,
    outer_pending_yield: Option<ThreadYieldRequest>,
    outer_manual_stop: bool,
    outer_vfs_stop: bool,
    outer_tt_stopped: bool,
    outer_in_scheduler_loop: bool,
    outer_yield_on_jni: bool,
}

struct ExtCallDepthGuard(std::rc::Rc<std::cell::Cell<usize>>);

impl Drop for ExtCallDepthGuard {
    fn drop(&mut self) {
        let cur = self.0.get();
        if cur > 0 {
            self.0.set(cur - 1);
        }
    }
}

pub struct SuspendedExtCall {
    saved_ctx: crate::backend::GenericCpuContext,
    outer: Option<Box<OuterCallState>>,
    active_tid: u64,
    switches: usize,
    remaining_us: Option<u64>,
    trace_limit: u32,
    breakpoints: Vec<(u64, u64)>,
    next_bp_idx: usize,
    insn_count: u64,
    is_reentrant: bool,
    prev_yield_on_jni: bool,
    trace_insn: Option<usize>,
    lr: u64,
    meta: crate::jni::env::JniYieldMeta,
    depth_guard: Option<ExtCallDepthGuard>,
}

impl SuspendedExtCall {
    pub fn trace_insn(&self) -> Option<usize> {
        self.trace_insn
    }

    pub fn lr(&self) -> u64 {
        self.lr
    }

    pub fn insn_count(&self) -> u64 {
        self.insn_count
    }
}

pub enum CallExtStep {
    Done {
        x0: u64,
        insn_count: u64,
    },
    YieldJni {
        request: crate::jni::env::JniYieldRequest,
        frame: SuspendedExtCall,
    },
}

enum SchedStepResult {
    RetMagic,
    Yield(ThreadYieldRequest),
    JniYield,
    ManualStop,
    EndWithoutRetMagic { end_pc: u64 },
    ExternalTimeout { pc: u64 },
    Crash(EmuError),
}

fn attach_builtin_code_hooks(
    uc: &mut Unicorn<'static, EmuState>,
) -> EmuResult<(UcHookId, UcHookId)> {
    let tramp_id = uc.add_code_hook(
        TRAMPOLINE_BASE,
        TRAMPOLINE_BASE + TRAMPOLINE_SIZE,
        |uc, addr, _size| {
            if uc.get_data().tt_stopped_at_pc {
                return;
            }
            {
                let handle = uc.get_handle();
                let d = uc.get_data_mut();
                d.tracer.flush_pending_before_pc(handle, addr);
                d.vfs.active_trace_insn = if d.vfs.has_buffer_observer() && d.tracer.is_active() {
                    Some(d.tracer.records().len())
                } else {
                    None
                };
            }
            let before_epoch = uc.get_data().mem.layout_epoch();
            dispatch_trampoline_slot(uc, addr, &mut |s| {
                (&mut s.trampolines, &mut s.mem, &mut s.vfs)
            });
            uc.get_data_mut().vfs.active_trace_insn = None;
            {
                let d = uc.get_data_mut();
                d.tracer.mark_regs_dirty();
                if d.mem.layout_epoch() != before_epoch {
                    d.invalidate_all_tracer_insn_caches();
                }
            }
            let (evs, len) = uc.get_data_mut().trampolines.drain_hle_events();
            if len > 0 {
                for ev in evs.iter().take(len).flatten() {
                    if matches!(
                        ev.kind,
                        crate::tracer::ExtKind::HleMemcpy | crate::tracer::ExtKind::HleMemset
                    ) && ev.dst != 0
                        && ev.len > 0
                    {
                        uc.get_data_mut()
                            .invalidate_all_tracer_insn_range(ev.dst, ev.len as usize);
                    }
                }
            }
            if len > 0 && uc.get_data().tracer.is_active() {
                let record_payload = uc.get_data().tracer.level() == TraceLevel::Full;
                for ev in evs.into_iter().take(len).flatten() {
                    if record_payload
                        && ev.kind == crate::tracer::ExtKind::HleMemcpy
                        && ev.dst != 0
                        && ev.len > 0
                    {
                        let mut copy_buf = [0u8; crate::tracer::MAX_HLE_MEM_WRITE_PAYLOAD_BYTES];
                        let n =
                            (ev.len as usize).min(crate::tracer::MAX_HLE_MEM_WRITE_PAYLOAD_BYTES);
                        let copy_len = if uc.mem_read(ev.dst, &mut copy_buf[..n]).is_ok() {
                            n
                        } else {
                            0
                        };
                        let tracer = &mut uc.get_data_mut().tracer;
                        tracer.record_hle_event(ev);
                        if copy_len > 0 {
                            tracer.record_mem_write_slice(
                                ev.dst,
                                &copy_buf[..copy_len],
                                ev.caller_pc,
                            );
                        }
                    } else {
                        let tracer = &mut uc.get_data_mut().tracer;
                        tracer.record_hle_event(ev);
                        if record_payload
                            && ev.kind == crate::tracer::ExtKind::HleMemset
                            && ev.dst != 0
                            && ev.len > 0
                        {
                            tracer.record_mem_fill_bytes(
                                ev.dst,
                                ev.subop_or_byte,
                                ev.len as usize,
                                ev.caller_pc,
                            );
                        }
                    }
                }
            }
            let dlopen_pending = uc.get_data().trampolines.pending_dlopen.is_some();
            if dlopen_pending {
                let _ = uc.emu_stop();
            }
        },
    )?;
    let jni_id = uc.add_code_hook(
        JNI_TRAMPOLINE_BASE,
        JNI_TRAMPOLINE_BASE + JNI_TRAMPOLINE_SIZE,
        |uc, addr, _size| {
            if uc.get_data().tt_stopped_at_pc {
                return;
            }
            {
                let handle = uc.get_handle();
                let d = uc.get_data_mut();
                d.tracer.flush_pending_before_pc(handle, addr);
                d.vfs.active_trace_insn = if (d.vfs.has_buffer_observer() || d.jni.yield_on_jni)
                    && d.tracer.is_active()
                {
                    Some(d.tracer.records().len())
                } else {
                    None
                };
            }
            crate::jni::env::dispatch_jni_slot_with_clock(uc, addr, &mut |s| {
                (&mut s.jni, &mut s.mem, &mut s.vfs)
            });
            let yielded = uc.get_data().jni.pending_yield.is_some();
            {
                let d = uc.get_data_mut();
                d.vfs.active_trace_insn = None;
                d.tracer.mark_regs_dirty();
            }
            if yielded {
                let _ = uc.emu_stop();
            }
            let dlopen_pending = uc.get_data().trampolines.pending_dlopen.is_some();
            if dlopen_pending {
                let _ = uc.emu_stop();
            }
        },
    )?;
    Ok((tramp_id, jni_id))
}

/// 开箱即用的 Android ARM64 模拟器构建器
pub struct AndroidEmulatorBuilder {
    backend: BackendKind,
    package_name: String,
    heap_base: u64,
    heap_size: u64,
    sysroot_dirs: Vec<PathBuf>,
    enable_hle_accel: bool,
    jni_handler: Box<dyn JniHandler>,
    device_profile: Option<DeviceProfile>,
    initial_time_ns: Option<u64>,
    clock_step_ns: Option<u64>,
    realtime_offset_ns: Option<i64>,
    boot_time_ns: Option<u64>,
    use_real_clock: Option<bool>,
    trace_capacity: usize,
    trace_level: TraceLevel,
    auto_attach_trace: bool,
}

impl Default for AndroidEmulatorBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl AndroidEmulatorBuilder {
    pub fn new() -> Self {
        Self {
            backend: BackendKind::Unicorn,
            package_name: "com.example.app".to_string(),
            heap_base: DEFAULT_HEAP_BASE,
            heap_size: DEFAULT_HEAP_SIZE,
            sysroot_dirs: Vec::new(),
            enable_hle_accel: true,
            jni_handler: Box::new(DefaultJniHandler),
            device_profile: None,
            initial_time_ns: None,
            clock_step_ns: None,
            realtime_offset_ns: None,
            boot_time_ns: None,
            use_real_clock: None,
            trace_capacity: 65_536,
            trace_level: TraceLevel::RegDelta,
            auto_attach_trace: false,
        }
    }

    /// 指定底层 CPU 执行后端（默认 `BackendKind::Unicorn`，可选 `Dynarmic` / `Kvm` / `Hypervisor`）
    pub fn backend(mut self, kind: BackendKind) -> Self {
        self.backend = kind;
        self
    }

    /// 设置模拟进程包名（同步生效于 `/proc/self/cmdline` 与 `JniVm`）
    pub fn package_name(mut self, pkg: impl Into<String>) -> Self {
        self.package_name = pkg.into();
        self
    }

    /// 配置模拟堆基址与容量
    pub fn heap(mut self, base: u64, size: u64) -> Self {
        self.heap_base = base;
        self.heap_size = size;
        self
    }

    /// 添加 Android ARM64 Sysroot / `.so` 搜索目录（如 `/system/lib64`）
    pub fn add_search_path(mut self, dir: impl AsRef<Path>) -> Self {
        self.sysroot_dirs.push(dir.as_ref().to_path_buf());
        self
    }

    /// 是否启用高频 libc 热点函数原生 Rust HLE 加速（默认开启）
    pub fn hle_accel(mut self, enabled: bool) -> Self {
        self.enable_hle_accel = enabled;
        self
    }

    /// 注入自定义业务 `JniHandler`
    pub fn jni_handler(mut self, handler: Box<dyn JniHandler>) -> Self {
        self.jni_handler = handler;
        self
    }

    /// 配置模拟设备参数画像（自动同步系统属性、`/proc/*` 与 `uname`）
    pub fn device_profile(mut self, profile: DeviceProfile) -> Self {
        self.device_profile = Some(profile);
        self
    }

    /// 设置初始虚拟时间（Unix 纳秒），并切回确定性虚拟时钟模式
    pub fn time_nanos(mut self, unix_ns: u64) -> Self {
        self.initial_time_ns = Some(unix_ns);
        self.use_real_clock = Some(false);
        self
    }

    /// 设置初始虚拟时间（Unix 秒），并切回确定性虚拟时钟模式
    pub fn time_secs(self, unix_secs: u64) -> Self {
        self.time_nanos(unix_secs.saturating_mul(1_000_000_000))
    }

    /// 设置确定性虚拟时钟每次读取的纳秒步进（`0` 为冻结精确时间，`1` 为每读 +1ns，默认 `1_000_000`）
    pub fn clock_step_nanos(mut self, step_ns: u64) -> Self {
        self.clock_step_ns = Some(step_ns);
        self
    }

    /// 设置 `CLOCK_REALTIME` 相对单调时钟的有符号纳秒偏移
    pub fn realtime_offset_nanos(mut self, offset_ns: i64) -> Self {
        self.realtime_offset_ns = Some(offset_ns);
        self
    }

    /// 单独设置虚拟开机时间戳（Unix 纳秒）
    pub fn boot_time_nanos(mut self, boot_ns: u64) -> Self {
        self.boot_time_ns = Some(boot_ns);
        self
    }

    /// 切换是否使用宿主机真实纳秒时钟
    pub fn use_real_clock(mut self, enabled: bool) -> Self {
        self.use_real_clock = Some(enabled);
        if enabled {
            self.initial_time_ns = None;
        }
        self
    }

    /// 启用内存模式 Trace（指定预分配条数与分层级别）
    pub fn with_memory_trace(mut self, capacity: usize, level: TraceLevel) -> Self {
        self.trace_capacity = capacity;
        self.trace_level = level;
        self.auto_attach_trace = true;
        self
    }

    /// 构建并初始化完整的 `AndroidEmulator` 实例
    pub fn build(self) -> EmuResult<AndroidEmulator> {
        if self.auto_attach_trace && !self.backend.supports_trace() {
            return Err(EmuError::Backend(format!(
                "当前后端 `{}` 仅支持仿真模式，不支持 Trace 模式（Trace 仅支持 `unicorn` 后端）",
                self.backend
            )));
        }
        let mut mem = MemoryManager::new(self.heap_base, self.heap_size);
        let mut vfs = VirtualFs::new(&self.package_name);
        let mut trampolines = TrampolineTable::new();
        let mut jni = JniVm::new(self.jni_handler).with_package_name(&self.package_name);
        jni.diag = vfs.diag().clone();
        jni.breadcrumbs = vfs.breadcrumbs().clone();
        if let Some(profile) = self.device_profile {
            vfs.apply_device_profile(profile.clone());
            jni.set_device_profile(profile);
        }
        if let Some(real) = self.use_real_clock {
            vfs.set_use_real_clock(real);
        }
        if let Some(ns) = self.initial_time_ns {
            vfs.set_clock_nanos(ns);
        }
        if let Some(step) = self.clock_step_ns {
            vfs.set_clock_step_nanos(step);
        }
        if let Some(off) = self.realtime_offset_ns {
            vfs.set_realtime_offset_nanos(off);
        }
        if let Some(boot_ns) = self.boot_time_ns {
            vfs.set_boot_clock_nanos(boot_ns);
        }
        let tracer = BinaryTracer::new_in_memory_with_level(self.trace_capacity, self.trace_level);

        for dir in &self.sysroot_dirs {
            vfs.mount_readonly("/system", dir);
        }

        let placeholder = EmuState {
            mem: MemoryManager::new(0, 0),
            vfs: VirtualFs::new(&self.package_name),
            trampolines: TrampolineTable::new(),
            jni: JniVm::default(),
            tracer: BinaryTracer::new_in_memory(0),
            thread_trace_pool: None,
            syscall_interceptor: None,
            manual_stop: false,
            tt_stopped_at_pc: false,
            fast_block_after_ttd_recorder: false,
            active_call_depth: 0,
        };
        let mut engine: CpuEngine<EmuState> = match self.backend {
            BackendKind::Unicorn => {
                let mut uc = Unicorn::new_with_data(Arch::ARM64, Mode::LITTLE_ENDIAN, placeholder)?;
                // 启用 ARMv8.x MAX CPU 模型（支持 FEAT_LSE 原子指令等），与 Dynarmic 及 /proc/cpuinfo 对齐
                let _ = uc.ctl_set_cpu_model(unicorn_engine::Arm64CpuModel::MAX as i32);
                CpuEngine::Unicorn(uc)
            }
            BackendKind::Dynarmic => {
                #[cfg(feature = "dynarmic")]
                {
                    CpuEngine::Dynarmic(Box::new(ExternalBackend::new(
                        DynarmicCpu::new()?,
                        placeholder,
                    )))
                }
                #[cfg(not(feature = "dynarmic"))]
                {
                    return Err(EmuError::Backend(
                        "当前构建未启用 `dynarmic` feature".to_string(),
                    ));
                }
            }
            BackendKind::Kvm => {
                #[cfg(all(feature = "kvm", target_os = "linux"))]
                {
                    CpuEngine::Kvm(Box::new(ExternalBackend::new(KvmCpu::new()?, placeholder)))
                }
                #[cfg(not(all(feature = "kvm", target_os = "linux")))]
                {
                    #[cfg(not(target_os = "linux"))]
                    return Err(EmuError::Backend(format!(
                        "KVM 后端仅在 Linux 平台编译与支持（当前平台已编译后端: {}）",
                        BackendKind::compiled_names()
                    )));
                    #[cfg(target_os = "linux")]
                    return Err(EmuError::Backend(
                        "当前构建未启用 `kvm` feature".to_string(),
                    ));
                }
            }
            BackendKind::Hypervisor => {
                #[cfg(all(feature = "hypervisor", target_os = "macos"))]
                {
                    CpuEngine::Hypervisor(Box::new(ExternalBackend::new(
                        HypervisorCpu::new()?,
                        placeholder,
                    )))
                }
                #[cfg(not(all(feature = "hypervisor", target_os = "macos")))]
                {
                    #[cfg(not(target_os = "macos"))]
                    return Err(EmuError::Backend(format!(
                        "Hypervisor.framework 后端仅在 macOS 平台编译与支持（当前平台已编译后端: {}）",
                        BackendKind::compiled_names()
                    )));
                    #[cfg(target_os = "macos")]
                    return Err(EmuError::Backend(
                        "当前构建未启用 `hypervisor` feature".to_string(),
                    ));
                }
            }
        };

        // 1. 初始化堆、CPU(NEON + TLS)、HLE 跳板区与 JNI 虚函数表
        mem.init_heap(&mut engine)?;
        let cpu = CpuContext::init(&mut engine, &mut mem)?;
        trampolines.errno_addr = cpu.errno_addr;
        trampolines.init(&mut engine, &mut mem)?;
        trampolines.threads.ensure_main_thread(
            cpu.stack_base,
            cpu.stack_top,
            cpu.tls_base,
            cpu.errno_addr,
        );
        jni.init(&mut engine, &mut mem)?;

        // 2. 注入完整状态到后端 UserData
        let state = engine.get_data_mut();
        state.mem = mem;
        state.vfs = vfs;
        state.trampolines = trampolines;
        state.jni = jni;
        state.tracer = tracer;
        state.thread_trace_pool = None;
        state.syscall_interceptor = None;
        state.manual_stop = false;
        state.tt_stopped_at_pc = false;
        state.fast_block_after_ttd_recorder = false;
        state.active_call_depth = 0;

        // 3. Unicorn 后端挂载 Syscall / HLE / JNI Hook；非 Unicorn 后端通过 SVC #imm16 统一外部循环分派
        let (trampoline_hook_id, jni_hook_id) = if let Some(uc) = engine.as_unicorn_mut() {
            attach_syscall_hook_with_tables(
                uc,
                |s| {
                    (
                        &mut s.mem,
                        &mut s.vfs,
                        &mut s.trampolines.threads,
                        Some(&mut s.trampolines.mmap_backings),
                    )
                },
                |uc, nr, args| {
                    {
                        let handle = uc.get_handle();
                        let d = uc.get_data_mut();
                        d.tracer.flush_pending_at_interrupt(handle);
                        d.tracer.mark_regs_dirty();
                    }
                    let mut cb = uc.get_data_mut().syscall_interceptor.take()?;
                    let res = cb(uc, nr, args);
                    if uc.get_data().syscall_interceptor.is_none() {
                        uc.get_data_mut().syscall_interceptor = Some(cb);
                    }
                    res
                },
                |uc, nr, args| match nr {
                    63 | 67 => {
                        let ret = uc.reg_read(RegisterARM64::X0).unwrap_or(0) as i64;
                        if ret > 0 {
                            let flush_exec = {
                                let d = uc.get_data_mut();
                                d.invalidate_all_tracer_insn_range(args[1], ret as usize);
                                d.mem.has_exec_page_in(args[1], ret as u64)
                            };
                            if flush_exec {
                                let _ = uc.flush_cache(args[1], args[1].saturating_add(ret as u64));
                            }
                        }
                    }
                    215 | 216 | 222 | 226 => {
                        uc.get_data_mut().invalidate_all_tracer_insn_caches();
                    }
                    _ => {}
                },
            )?;
            let (t_id, j_id) = attach_builtin_code_hooks(uc)?;
            (Some(t_id), Some(j_id))
        } else {
            (None, None)
        };

        let mut linker = DynamicLinker::new(self.enable_hle_accel);
        for dir in &self.sysroot_dirs {
            linker.add_search_path(dir);
        }

        let mut emu = AndroidEmulator {
            engine,
            cpu,
            linker,
            trampoline_hook_id,
            jni_hook_id,
            trace_code_hooks: Vec::new(),
            trace_mem_hook: None,
            trace_hook_base_range: None,
            trace_hook_filter_gen: 0,
            trace_hook_level: None,
            tt_recorder: None,
            exec_timeout_us: 0,
            max_instructions: 0,
            last_crash: None,
            active_ext_call_depth: std::rc::Rc::new(std::cell::Cell::new(0)),
            native_hooks: NativeHookManager::new(),
        };

        if self.auto_attach_trace {
            emu.attach_tracer(0, u64::MAX)?;
        }

        Ok(emu)
    }
}

/// 统一高层 Android ARM64 模拟器门面
///
/// 封装了多执行后端（Unicorn / Dynarmic / KVM / Hypervisor）、MMU、Overlay VFS、动态链接器、
/// HLE 跳板、JNI 桥接与 Trace 引擎，提供开箱即用的 `.so` 加载、`JNI_OnLoad` 引导、函数调用与快照回放接口。
pub struct AndroidEmulator {
    engine: CpuEngine<EmuState>,
    cpu: CpuContext,
    linker: DynamicLinker,
    trampoline_hook_id: Option<UcHookId>,
    jni_hook_id: Option<UcHookId>,
    trace_code_hooks: Vec<UcHookId>,
    trace_mem_hook: Option<UcHookId>,
    /// 记录最近一次 `attach_tracer_with_active` 的 `(begin, end)`、`TraceFilter::generation` 与 `TraceLevel`，
    /// 当用户在 `set_tracer` 之后动态调用 `filter_mut().allow_range(...)` 或 `set_level(...)` 时自动重同步 Unicorn 钩子
    trace_hook_base_range: Option<(u64, u64)>,
    trace_hook_filter_gen: u64,
    trace_hook_level: Option<TraceLevel>,
    tt_recorder: Option<crate::timetravel::ActiveTimeTravelRecorder>,
    exec_timeout_us: u64,
    max_instructions: usize,
    last_crash: Option<CrashReport>,
    active_ext_call_depth: std::rc::Rc<std::cell::Cell<usize>>,
    native_hooks: NativeHookManager,
}

impl AndroidEmulator {
    /// 将内建 HLE/JNI 跳板 `UC_HOOK_CODE` 移至 Unicorn FIFO 链表尾部，确保时间旅行 Hook 严格先于跳板分派执行
    pub(crate) fn move_builtin_code_hooks_to_tail(&mut self) -> EmuResult<()> {
        let old_tramp = self.trampoline_hook_id.take();
        let old_jni = self.jni_hook_id.take();
        if let Some(uc) = self.engine.as_unicorn_mut() {
            if let Some(id) = old_tramp {
                let _ = uc.remove_hook(id);
            }
            if let Some(id) = old_jni {
                let _ = uc.remove_hook(id);
            }
            let (t_id, j_id) = attach_builtin_code_hooks(uc)?;
            self.trampoline_hook_id = Some(t_id);
            self.jni_hook_id = Some(j_id);
        }
        Ok(())
    }
    pub fn builder() -> AndroidEmulatorBuilder {
        AndroidEmulatorBuilder::new()
    }

    /// 从文件路径加载目标 `.so`（自动解析 `DT_NEEDED`、执行重定位与 `.init_array`）
    pub fn load_library(&mut self, path: impl AsRef<Path>) -> EmuResult<LoadedModule> {
        self.load_library_with_init(path, true)
    }

    /// 从文件路径加载目标 `.so`（可选是否立即执行 `.init_array`，便于在构造器运行前挂 Hook）
    pub fn load_library_with_init(
        &mut self,
        path: impl AsRef<Path>,
        run_init_array: bool,
    ) -> EmuResult<LoadedModule> {
        let path_ref = path.as_ref();
        let name = path_ref
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "target.so".to_string());
        let bytes = std::fs::read(path_ref)?;
        self.load_library_bytes(&name, &bytes, run_init_array)
    }

    /// 手动执行指定模块的 `DT_INIT` / `.init_array` 构造器（配合 `load_library_with_init(..., false)` 使用）
    pub fn run_module_init_array(&mut self, module: &LoadedModule) -> EmuResult<()> {
        for &init_fn in &module.init_array {
            if init_fn != 0 {
                let _ = self.call_address(init_fn, &[]);
            }
        }
        Ok(())
    }

    /// 从内存字节流加载目标 `.so`（可选是否立即执行 `.init_array`）
    pub fn load_library_bytes(
        &mut self,
        name: &str,
        bytes: &[u8],
        run_init_array: bool,
    ) -> EmuResult<LoadedModule> {
        if self.tt_recorder.is_some() {
            return Err(EmuError::Backend(
                "时间旅行录制进行中禁止调用 load_library（请在开始录制前完成 .so 加载）"
                    .to_string(),
            ));
        }
        let prev_loaded = self.linker.load_order().len();

        // 暂移 mem 与 trampolines 进行静态映射与重定位（避免同时借用 &mut engine 与 UserData）
        let mut mem = std::mem::replace(
            &mut self.engine.get_data_mut().mem,
            MemoryManager::new(0, 0),
        );
        let mut trampolines = std::mem::take(&mut self.engine.get_data_mut().trampolines);

        let load_res = self.linker.load_bytes(
            &mut self.engine,
            &mut mem,
            &self.cpu,
            &mut trampolines,
            bytes,
            name.to_string(),
            false,
            false,
        );

        // 归还 mem 与 trampolines，确保后续执行 .init_array 时 Syscall/HLE Hook 可正常访问
        {
            let d = self.engine.get_data_mut();
            d.mem = mem;
            d.trampolines = trampolines;
            d.invalidate_all_tracer_insn_caches();
        }

        let module = load_res?;

        // 将所有新加载模块元数据同步到 TrampolineTable（供 dlopen/dlsym/dladdr/dl_iterate_phdr 使用）
        {
            let new_mods: Vec<crate::loader::trampoline::DlModuleEntry> = self.linker.load_order()
                [prev_loaded..]
                .iter()
                .filter_map(|m| self.linker.get_module(m))
                .map(|m| crate::loader::trampoline::DlModuleEntry {
                    name: m.name.clone(),
                    aliases: Vec::new(),
                    base_addr: m.base_addr,
                    image_size: m.image_size,
                    phdr_addr: m.phdr_addr,
                    phnum: m.phnum,
                    symbols: m.symbols.clone(),
                })
                .collect();
            let tramp = &mut self.engine.get_data_mut().trampolines;
            for entry in new_mods {
                tramp.register_loaded_module(entry);
            }
        }
        self.native_hooks
            .resolve_pending_for_linker(&mut self.engine, &self.linker)?;

        if run_init_array {
            // 按依赖拓扑顺序依次执行所有新加载模块（含 DT_NEEDED 依赖）的 .init_array
            let init_fns: Vec<u64> = self.linker.load_order()[prev_loaded..]
                .iter()
                .filter_map(|m| self.linker.get_module(m))
                .flat_map(|m| m.init_array.iter().copied())
                .filter(|&addr| addr != 0)
                .collect();
            for init_fn in init_fns {
                let _ = self.call_address(init_fn, &[]);
            }
        }

        Ok(module)
    }

    /// 若模块导出了 `JNI_OnLoad`，自动传入 `(JavaVM*, NULL)` 执行并返回 JNI 版本号
    pub fn call_jni_onload(&mut self, module: &LoadedModule) -> EmuResult<Option<i32>> {
        let Ok(addr) = module.find_symbol("JNI_OnLoad") else {
            return Ok(None);
        };
        let vm_ptr = self.engine.get_data().jni.java_vm_ptr();
        let ret = self.call_address(addr, &[vm_ptr, 0])?;
        Ok(Some(ret as i32))
    }

    /// 按导出符号名调用目标函数（最多 8 个寄存器参数 `X0..X7`），返回 `X0`
    pub fn call_symbol(
        &mut self,
        module: &LoadedModule,
        symbol: &str,
        args: &[u64],
    ) -> EmuResult<u64> {
        let addr = module.find_symbol(symbol)?;
        self.call_address(addr, args)
    }

    /// 调用通过 `RegisterNatives` 动态注册的 JNI 本地方法
    ///
    /// 自动在参数列表前拼装 `(JNIEnv*, jclass)`，`extra_args` 从 `X2` 开始传入。
    pub fn call_registered_native(
        &mut self,
        class_name: &str,
        method_name: &str,
        extra_args: &[u64],
    ) -> EmuResult<u64> {
        self.call_registered_native_with_this(class_name, method_name, None, extra_args)
    }

    /// 调用通过 `RegisterNatives` 动态注册的 JNI 本地方法，支持显式传入实例 `this`（`jobject`）
    ///
    /// - `this_obj = Some(obj)` 时，`X1` 传入 `obj`（用于实例方法 `GetObjectField(this, ...)`）；
    /// - `this_obj = None` 时，`X1` 传入 `FindClass(class_name)`（用于静态方法）。
    pub fn call_registered_native_with_this(
        &mut self,
        class_name: &str,
        method_name: &str,
        this_obj: Option<JObjectRef>,
        extra_args: &[u64],
    ) -> EmuResult<u64> {
        let fn_ptr = self
            .engine
            .get_data()
            .jni
            .find_registered_native(class_name, method_name)
            .map(|r| r.fn_ptr)
            .ok_or_else(|| {
                EmuError::SymbolNotFound(format!("{class_name}.{method_name} (RegisterNatives)"))
            })?;

        let env_ptr = self.engine.get_data().jni.jni_env_ptr();
        let second_arg = match this_obj {
            Some(obj) if !obj.is_null() => obj.0,
            _ => {
                self.engine
                    .get_data_mut()
                    .jni
                    .objects
                    .find_or_create_class(class_name)
                    .0
            }
        };

        let mut all_args = Vec::with_capacity(2 + extra_args.len());
        all_args.push(env_ptr);
        all_args.push(second_arg);
        all_args.extend_from_slice(extra_args);

        self.call_address(fn_ptr, &all_args)
    }

    /// 设置单次执行的硬超时（微秒，0 表示不限）与最大指令数（0 表示不限）
    pub fn set_execution_limits(&mut self, timeout_us: u64, max_instructions: usize) {
        self.exec_timeout_us = timeout_us;
        self.max_instructions = max_instructions;
    }

    /// 获取当前执行限制 `(timeout_us, max_instructions)`
    pub fn execution_limits(&self) -> (u64, usize) {
        (self.exec_timeout_us, self.max_instructions)
    }

    /// 主动请求中止当前执行（与超时强杀区分）
    pub fn request_stop(&mut self) -> EmuResult<()> {
        self.engine.get_data_mut().manual_stop = true;
        self.engine.stop()?;
        Ok(())
    }

    /// 获取最近一次 Guest 崩溃或超时的完整现场报告
    pub fn last_crash(&self) -> Option<&CrashReport> {
        self.last_crash.as_ref()
    }

    /// 获取最近外部事件环形缓冲（供 HLE/JNI/Syscall 写入前因轨迹）
    pub fn breadcrumbs(&self) -> &BreadcrumbRing {
        self.engine.get_data().vfs.breadcrumbs()
    }

    /// 查询当前活跃（未结束）的托管线程数（含主线程）
    pub fn active_thread_count(&self) -> usize {
        self.engine
            .get_data()
            .trampolines
            .threads
            .live_thread_count()
    }

    /// 查询当前正在执行（或最近调度）的逻辑线程 TID
    pub fn current_tid(&self) -> u64 {
        self.engine.get_data().trampolines.threads.current_tid
    }

    /// 显式驱动就绪的协作式工作线程运行直至全部阻塞/结束或超时，返回累计执行的时间片数
    pub fn run_threads(&mut self, timeout_ms: u64) -> EmuResult<u64> {
        if self.engine.get_data().trampolines.threads.in_scheduler_loop {
            return Ok(0);
        }
        let has_work = {
            let t = &self.engine.get_data().trampolines.threads;
            t.has_ready_workers() || t.has_pending_timers(true)
        };
        if !has_work {
            return Ok(0);
        }

        let main_ctx = capture_generic_context(&self.engine)?;
        let prev_tid = {
            let d = self.engine.get_data();
            d.trampolines.threads.current_tid
        };
        let deadline = if timeout_ms > 0 {
            Some(Instant::now() + Duration::from_millis(timeout_ms))
        } else {
            None
        };
        let max_switches = self.engine.get_data().trampolines.threads.max_switches;
        {
            let d = self.engine.get_data_mut();
            d.trampolines.threads.in_scheduler_loop = true;
            d.manual_stop = false;
            d.vfs.stop_requested = false;
            // 外层调度入口失效一次指令缓存，捕获调用间隙的宿主 mem_write 补丁，内层时间片切换保持热缓存
            d.invalidate_all_tracer_insn_caches();
        }

        let mut total_slices = 0u64;
        let run_res = (|| -> EmuResult<u64> {
            while total_slices < max_switches as u64 {
                if deadline.is_some_and(|dl| Instant::now() >= dl) {
                    break;
                }
                let Some(next_tid) = self.pick_next_runnable_thread(true) else {
                    break;
                };
                let cur_pc = self.switch_to_thread(next_tid)?;
                let remaining_us = deadline
                    .map(|dl| {
                        dl.saturating_duration_since(Instant::now())
                            .as_micros()
                            .max(1) as u64
                    })
                    .unwrap_or(0);
                let slice_insns = self.engine.get_data().trampolines.threads.slice_insns;
                let step_res = self.run_scheduled_step(cur_pc, remaining_us, slice_insns)?;
                total_slices += 1;
                if let Some(t) = self
                    .engine
                    .get_data_mut()
                    .trampolines
                    .threads
                    .thread_mut(next_tid)
                {
                    t.executed_slices += 1;
                }
                match step_res {
                    SchedStepResult::Yield(req) => {
                        self.handle_thread_yield(next_tid, req)?;
                    }
                    SchedStepResult::RetMagic => {
                        let retval = self.engine.reg_read(RegisterARM64::X0)?;
                        self.handle_worker_exit(next_tid, retval)?;
                    }
                    SchedStepResult::ManualStop | SchedStepResult::JniYield => {
                        let d = self.engine.get_data_mut();
                        d.manual_stop = false;
                        d.vfs.stop_requested = false;
                        break;
                    }
                    SchedStepResult::EndWithoutRetMagic { end_pc }
                    | SchedStepResult::ExternalTimeout { pc: end_pc } => {
                        let mut ctx = capture_generic_context(&self.engine)?;
                        ctx.pc = end_pc;
                        let threads = &mut self.engine.get_data_mut().trampolines.threads;
                        if let Some(t) = threads.thread_mut(next_tid) {
                            t.saved_ctx = Some(ctx);
                        }
                        threads.push_ready(next_tid);
                    }
                    SchedStepResult::Crash(err) => return Err(err),
                }
            }
            Ok(total_slices)
        })();

        // 无论正常退出还是报错，均恢复主线程寄存器上下文与 TLS/errno 环境
        self.flush_pending_fast_block();
        {
            let d = self.engine.get_data_mut();
            d.trampolines.threads.in_scheduler_loop = false;
            d.trampolines.threads.pending_yield = None;
            d.manual_stop = false;
            d.vfs.stop_requested = false;
            d.trampolines.threads.current_tid = prev_tid;
            d.vfs.tid = prev_tid as u32;
            d.trampolines.errno_addr = d
                .trampolines
                .threads
                .thread(prev_tid)
                .map(|t| t.errno_addr)
                .unwrap_or(self.cpu.errno_addr);
        }
        let _ = self.swap_active_thread_tracer(prev_tid);
        let _ = restore_generic_context(&mut self.engine, &main_ctx);
        self.engine.get_data_mut().tracer.mark_regs_dirty();
        run_res
    }

    fn ensure_worker_mapped(&mut self, tid: u64) -> EmuResult<()> {
        let info = {
            let t = self
                .engine
                .get_data()
                .trampolines
                .threads
                .thread(tid)
                .map(|m| (m.mapped, m.stack_base, m.tls_base, m.errno_addr));
            match t {
                Some((true, ..)) | None => return Ok(()),
                Some((false, sb, tb, ea)) => (sb, tb, ea),
            }
        };
        let (stack_base, tls_base, errno_addr) = info;
        const MIN_WORKER_VA: u64 = 0x1_0000;
        const MAX_WORKER_VA: u64 = 0x0001_0000_0000_0000;
        let stack_end = stack_base.checked_add(WORKER_STACK_SIZE).ok_or_else(|| {
            EmuError::Backend(format!(
                "worker(tid={tid}) stack_base 溢出: 0x{stack_base:x}"
            ))
        })?;
        let tls_end = tls_base.checked_add(WORKER_TLS_SIZE).ok_or_else(|| {
            EmuError::Backend(format!("worker(tid={tid}) tls_base 溢出: 0x{tls_base:x}"))
        })?;
        let pthread_struct_addr = tls_base.checked_add(0x1000).ok_or_else(|| {
            EmuError::Backend(format!(
                "worker(tid={tid}) pthread_struct_addr 溢出: 0x{tls_base:x}"
            ))
        })?;
        let pthread_tid_addr = pthread_struct_addr.checked_add(0x10).ok_or_else(|| {
            EmuError::Backend(format!(
                "worker(tid={tid}) pthread_tid_addr 溢出: 0x{pthread_struct_addr:x}"
            ))
        })?;
        let errno_end = errno_addr.checked_add(4).ok_or_else(|| {
            EmuError::Backend(format!(
                "worker(tid={tid}) errno_addr 溢出: 0x{errno_addr:x}"
            ))
        })?;
        if (stack_base & (PAGE_SIZE - 1)) != 0
            || (tls_base & (PAGE_SIZE - 1)) != 0
            || !(MIN_WORKER_VA..MAX_WORKER_VA).contains(&stack_base)
            || stack_end > MAX_WORKER_VA
            || !(MIN_WORKER_VA..MAX_WORKER_VA).contains(&tls_base)
            || tls_end > MAX_WORKER_VA
            || !(tls_base..tls_end).contains(&pthread_tid_addr)
            || !(MIN_WORKER_VA..MAX_WORKER_VA).contains(&errno_addr)
            || errno_end > MAX_WORKER_VA
        {
            return Err(EmuError::Backend(format!(
                "worker(tid={tid}) 栈/TLS/errno 地址非法: stack=0x{stack_base:x}, tls=0x{tls_base:x}, errno=0x{errno_addr:x}"
            )));
        }
        let mut mem = std::mem::replace(
            &mut self.engine.get_data_mut().mem,
            MemoryManager::new(0, 0),
        );
        let map_res = (|| -> EmuResult<()> {
            mem.map_labeled(
                &mut self.engine,
                stack_base,
                WORKER_STACK_SIZE,
                Prot::READ | Prot::WRITE,
                format!("[stack:tid={tid}]"),
                0,
            )?;
            mem.map_labeled(
                &mut self.engine,
                tls_base,
                WORKER_TLS_SIZE,
                Prot::READ | Prot::WRITE,
                format!("[tls:tid={tid}]"),
                0,
            )?;
            mem.write_u64(&mut self.engine, tls_base + TLS_SLOT_SELF * 8, tls_base)?;
            mem.write_u64(
                &mut self.engine,
                tls_base + TLS_SLOT_THREAD_ID * 8,
                pthread_struct_addr,
            )?;
            mem.write_u64(&mut self.engine, tls_base + TLS_SLOT_ERRNO * 8, errno_addr)?;
            mem.write_u64(
                &mut self.engine,
                tls_base + TLS_SLOT_STACK_GUARD * 8,
                DEFAULT_STACK_GUARD,
            )?;
            mem.write_u32(&mut self.engine, pthread_tid_addr, tid as u32)?;
            mem.write_u32(&mut self.engine, errno_addr, 0)?;
            Ok(())
        })();
        self.engine.get_data_mut().mem = mem;
        map_res?;
        if let Some(t) = self
            .engine
            .get_data_mut()
            .trampolines
            .threads
            .thread_mut(tid)
        {
            t.mapped = true;
        }
        Ok(())
    }

    fn flush_pending_fast_block(&mut self) {
        if let Some(uc) = self.engine.as_unicorn_mut() {
            let handle = uc.get_handle();
            uc.get_data_mut().tracer.flush_pending_block(handle);
        }
    }

    /// 若已启用每线程独立 Tracer 模式，按 O(1) 交换当前活跃线程的 `EmuState.tracer`
    fn swap_active_thread_tracer(&mut self, target_tid: u64) -> EmuResult<()> {
        let needs_swap = self
            .engine
            .get_data()
            .thread_trace_pool
            .as_ref()
            .is_some_and(|p| !p.is_detached() && p.active_tid() != target_tid);
        if !needs_swap {
            return Ok(());
        }
        // 切出当前线程前先提交挂起的 Fast 基本块，再完成动态过滤器/级别重同步与池切换
        self.flush_pending_fast_block();
        self.sync_tracer_hooks_if_filter_changed()?;
        let d = self.engine.get_data_mut();
        if let Some(pool) = d.thread_trace_pool.as_mut() {
            pool.switch_active_tracer(&mut d.tracer, target_tid)?;
        }
        Ok(())
    }

    fn switch_to_thread(&mut self, tid: u64) -> EmuResult<u64> {
        self.flush_pending_fast_block();
        self.ensure_worker_mapped(tid)?;
        if self
            .engine
            .get_data()
            .trampolines
            .threads
            .thread(tid)
            .is_none()
        {
            return Err(EmuError::Backend(format!("未知的托管线程 tid={tid}")));
        }
        self.swap_active_thread_tracer(tid)?;
        let (
            errno_addr,
            saved_ctx,
            pending_ret,
            pending_errno,
            entry_pc,
            arg_x0,
            stack_top,
            tls_base,
        ) = {
            let d = self.engine.get_data_mut();
            let t = d
                .trampolines
                .threads
                .thread_mut(tid)
                .ok_or_else(|| EmuError::Backend(format!("未知的托管线程 tid={tid}")))?;
            t.state = ThreadBlockState::Running;
            let info = (
                t.errno_addr,
                t.saved_ctx.clone(),
                t.pending_resume_ret.take(),
                t.pending_resume_errno.take(),
                t.entry_pc,
                t.arg_x0,
                t.stack_top,
                t.tls_base,
            );
            d.trampolines.threads.current_tid = tid;
            d.trampolines.errno_addr = info.0;
            d.vfs.tid = tid as u32;
            info
        };
        self.engine.get_data_mut().tracer.mark_regs_dirty();
        if let Some(errno_val) = pending_errno {
            let _ = self.engine.mem_write(errno_addr, &errno_val.to_le_bytes());
        }
        if let Some(ctx) = saved_ctx {
            restore_generic_context(&mut self.engine, &ctx)?;
            if let Some(ret) = pending_ret {
                self.engine.reg_write(RegisterARM64::X0, ret)?;
            }
            Ok(ctx.pc)
        } else {
            let init_ctx = crate::backend::GenericCpuContext {
                x: {
                    let mut x = [0u64; 31];
                    x[0] = arg_x0;
                    x[30] = RET_MAGIC_ADDR;
                    x
                },
                sp: stack_top,
                pc: entry_pc,
                pstate: 0,
                tpidr_el0: tls_base,
                q: [0u128; 32],
                fpcr: 0,
                fpsr: 0,
            };
            restore_generic_context(&mut self.engine, &init_ctx)?;
            Ok(entry_pc)
        }
    }

    fn handle_worker_exit(&mut self, worker_tid: u64, raw_retval: u64) -> EmuResult<()> {
        let (next_dtor, final_retval) = {
            let threads = &mut self.engine.get_data_mut().trampolines.threads;
            let saved = if let Some(t) = threads.thread_mut(worker_tid) {
                *t.exit_retval.get_or_insert(raw_retval)
            } else {
                raw_retval
            };
            (threads.pop_next_key_destructor(worker_tid), saved)
        };
        if let Some((dtor_pc, val)) = next_dtor {
            let (stack_base, stack_top, tls_base) = {
                let threads = &self.engine.get_data().trampolines.threads;
                threads
                    .thread(worker_tid)
                    .map(|t| (t.stack_base, t.stack_top, t.tls_base))
                    .unwrap_or((self.cpu.stack_base, self.cpu.stack_top, self.cpu.tls_base))
            };
            let cur_sp = self.engine.reg_read(RegisterARM64::SP).unwrap_or(stack_top);
            let dtor_sp = if cur_sp >= stack_base.saturating_add(0x1000) && cur_sp <= stack_top {
                cur_sp & !0xFu64
            } else {
                stack_top
            };
            let dtor_ctx = crate::backend::GenericCpuContext {
                x: {
                    let mut x = [0u64; 31];
                    x[0] = val;
                    x[30] = RET_MAGIC_ADDR;
                    x
                },
                sp: dtor_sp,
                pc: dtor_pc,
                pstate: 0,
                tpidr_el0: tls_base,
                q: [0u128; 32],
                fpcr: 0,
                fpsr: 0,
            };
            let threads = &mut self.engine.get_data_mut().trampolines.threads;
            if let Some(t) = threads.thread_mut(worker_tid) {
                t.saved_ctx = Some(dtor_ctx);
                t.pending_resume_ret = None;
                t.pending_resume_errno = None;
            }
            threads.push_ready(worker_tid);
            return Ok(());
        }
        let ptrs = self
            .engine
            .get_data_mut()
            .trampolines
            .threads
            .finish_thread_collect_join_ptrs(worker_tid, final_retval);
        for p in ptrs {
            let _ = self.engine.mem_write(p, &final_retval.to_le_bytes());
        }
        self.engine.get_data_mut().jni.detach_thread(worker_tid);
        Ok(())
    }

    fn handle_thread_yield(&mut self, active_tid: u64, req: ThreadYieldRequest) -> EmuResult<()> {
        if let ThreadYieldRequest::ExitWorker { retval } = req {
            return self.handle_worker_exit(active_tid, retval);
        }
        let mut ctx = capture_generic_context(&self.engine)?;
        // HLE 跳板槽位内让出时恢复点为调用方 LR (`X30`)；Syscall (`svc #0`) 让出时保持 PC 在 `svc + 4`
        if !req.is_from_syscall() {
            ctx.pc = ctx.x[30];
        }
        let threads = &mut self.engine.get_data_mut().trampolines.threads;
        if let Some(t) = threads.thread_mut(active_tid) {
            t.saved_ctx = Some(ctx);
        }
        match req {
            ThreadYieldRequest::BlockMutex { mutex, resume_ret } => {
                threads.enqueue_mutex_waiter(mutex, active_tid, resume_ret);
            }
            ThreadYieldRequest::BlockCond {
                cond,
                mutex,
                clk_id,
                deadline_ns,
            } => {
                threads.enqueue_cond_waiter(cond, mutex, clk_id, active_tid, deadline_ns);
            }
            ThreadYieldRequest::BlockJoin {
                target_tid,
                retval_ptr,
            } => {
                if let Some(t) = threads.thread_mut(active_tid) {
                    t.state = ThreadBlockState::BlockedJoin {
                        target_tid,
                        retval_ptr,
                    };
                }
            }
            ThreadYieldRequest::BlockFutex {
                uaddr,
                bitset,
                clk_id,
                deadline_ns,
            } => {
                threads.enqueue_futex_waiter(uaddr, bitset, clk_id, active_tid, deadline_ns);
            }
            ThreadYieldRequest::BlockRwLock { rwlock, is_write } => {
                threads.enqueue_rwlock_waiter(rwlock, active_tid, is_write);
            }
            ThreadYieldRequest::BlockSem {
                sem,
                clk_id,
                deadline_ns,
            } => {
                threads.enqueue_sem_waiter(sem, clk_id, active_tid, deadline_ns);
            }
            ThreadYieldRequest::BlockBarrier {
                barrier,
                generation,
            } => {
                threads.enqueue_barrier_waiter(barrier, generation, active_tid);
            }
            ThreadYieldRequest::YieldNow {
                resume_ret,
                wake_ns,
                ..
            } => {
                if let Some(wn) = wake_ns {
                    if let Some(t) = threads.thread_mut(active_tid) {
                        t.state = ThreadBlockState::Sleeping { wake_ns: wn };
                        t.pending_resume_ret = Some(resume_ret);
                    }
                } else {
                    if let Some(t) = threads.thread_mut(active_tid) {
                        t.pending_resume_ret = Some(resume_ret);
                    }
                    threads.push_ready(active_tid);
                }
            }
            ThreadYieldRequest::ExitWorker { .. } => unreachable!(),
        }
        Ok(())
    }

    fn pick_next_runnable_thread(&mut self, worker_only: bool) -> Option<u64> {
        let d = self.engine.get_data_mut();
        let pop = |threads: &mut crate::os::ThreadManager| {
            if worker_only {
                threads.pop_next_ready_worker()
            } else {
                threads.pop_next_ready()
            }
        };
        if let Some(tid) = pop(&mut d.trampolines.threads) {
            return Some(tid);
        }
        let max_hops = d.trampolines.threads.live_thread_count().max(1);
        for _ in 0..max_hops {
            let delta_ns = {
                let vfs = &d.vfs;
                d.trampolines
                    .threads
                    .next_timer_delta_ns(worker_only, |clk| vfs.peek_clock_ns_for_id(clk))
            };
            let Some(delta_ns) = delta_ns else {
                break;
            };
            if delta_ns > 0 {
                d.vfs.advance_clock_nanos(delta_ns);
            }
            let woken = {
                let vfs = &d.vfs;
                d.trampolines
                    .threads
                    .wake_expired_timers(|clk| vfs.peek_clock_ns_for_id(clk))
            };
            if let Some(tid) = pop(&mut d.trampolines.threads) {
                return Some(tid);
            }
            if woken == 0 {
                break;
            }
        }
        if !worker_only
            && d.trampolines.threads.has_blocked_main()
            && d.trampolines.threads.force_wake_main_on_deadlock()
        {
            return pop(&mut d.trampolines.threads);
        }
        None
    }

    fn sync_tracer_hooks_if_filter_changed(&mut self) -> EmuResult<()> {
        if let Some((begin, end)) = self.trace_hook_base_range {
            let (cur_gen, cur_level) = {
                let t = &self.engine.get_data().tracer;
                (t.filter().generation(), t.level())
            };
            if cur_gen != self.trace_hook_filter_gen || self.trace_hook_level != Some(cur_level) {
                let active = self.engine.get_data().tracer.is_active();
                self.attach_tracer_with_active(begin, end, active)?;
            }
        }
        Ok(())
    }

    fn run_scheduled_step(
        &mut self,
        cur_pc: u64,
        remaining_us: u64,
        max_insns: usize,
    ) -> EmuResult<SchedStepResult> {
        let cur_depth = self.active_ext_call_depth.get();
        self.engine.get_data_mut().active_call_depth = cur_depth;

        if !self.engine.uses_svc_trampolines() {
            self.sync_tracer_hooks_if_filter_changed()?;
            let step_deadline =
                (remaining_us > 0).then(|| Instant::now() + Duration::from_micros(remaining_us));
            let mut step_pc = cur_pc;
            loop {
                let iter_timeout_us = if let Some(dl) = step_deadline {
                    let now = Instant::now();
                    if now >= dl {
                        let fault_pc = self.engine.reg_read(RegisterARM64::PC).unwrap_or(step_pc);
                        return Ok(SchedStepResult::ExternalTimeout { pc: fault_pc });
                    }
                    dl.saturating_duration_since(now).as_micros().max(1) as u64
                } else {
                    0
                };
                let exec_res = {
                    let uc = self.engine.as_unicorn_mut().expect("Unicorn backend");
                    {
                        let d = uc.get_data_mut();
                        d.tracer.clear_pending_fast_block();
                        d.tracer.mark_regs_dirty();
                        d.vfs.unhandled_intr = None;
                        d.trampolines.pending_dlopen = None;
                    }
                    let res = uc.emu_start(step_pc, RET_MAGIC_ADDR, iter_timeout_us, max_insns);
                    {
                        let handle = uc.get_handle();
                        let d = uc.get_data_mut();
                        let is_fault = res.is_err() || d.vfs.unhandled_intr.is_some();
                        d.tracer.flush_pending_at_emu_exit(handle, is_fault);
                        d.tracer.mark_regs_dirty();
                    }
                    res
                };
                if let Some((intno, fault_pc)) = self.engine.get_data_mut().vfs.unhandled_intr.take()
                {
                    if let Some(ref rec) = self.tt_recorder {
                        rec.on_guest_crash();
                    }
                    let report = CrashReport::capture(
                        &self.engine,
                        &self.linker,
                        &self.engine.get_data().mem,
                        self.engine.get_data().vfs.breadcrumbs(),
                        format!("Unicorn(UNHANDLED_EXCP intno={intno} at 0x{fault_pc:016x})"),
                    );
                    tracing::error!(
                        target: "runidbg::crash",
                        pc = format_args!("0x{:016x}", report.pc),
                        location = %report.pc_location,
                        reason = %report.reason,
                        "\n{report}"
                    );
                    self.last_crash = Some(report.clone());
                    return Ok(SchedStepResult::Crash(EmuError::GuestCrash(Box::new(
                        report,
                    ))));
                }
                if let Err(uc_err) = exec_res {
                    if let Some(ref rec) = self.tt_recorder {
                        rec.on_guest_crash();
                    }
                    let report = CrashReport::capture(
                        &self.engine,
                        &self.linker,
                        &self.engine.get_data().mem,
                        self.engine.get_data().vfs.breadcrumbs(),
                        format!("Unicorn({uc_err:?})"),
                    );
                    tracing::error!(
                        target: "runidbg::crash",
                        pc = format_args!("0x{:016x}", report.pc),
                        location = %report.pc_location,
                        reason = %report.reason,
                        "\n{report}"
                    );
                    self.last_crash = Some(report.clone());
                    return Ok(SchedStepResult::Crash(EmuError::GuestCrash(Box::new(
                        report,
                    ))));
                } else if let Some(ref rec) = self.tt_recorder {
                    rec.on_emu_exit();
                }
                if let Some(req) = self.engine.get_data_mut().trampolines.pending_dlopen.take() {
                    let next_pc = self.handle_pending_dlopen(req)?;
                    self.engine.get_data_mut().active_call_depth = cur_depth;
                    if next_pc == RET_MAGIC_ADDR {
                        return Ok(SchedStepResult::RetMagic);
                    }
                    step_pc = next_pc;
                    continue;
                }
                if self.engine.get_data().jni.pending_yield.is_some() {
                    return Ok(SchedStepResult::JniYield);
                }
                let pending_yield = self
                    .engine
                    .get_data_mut()
                    .trampolines
                    .threads
                    .pending_yield
                    .take();
                if let Some(req) = pending_yield {
                    return Ok(SchedStepResult::Yield(req));
                }
                if self.engine.get_data().manual_stop || self.engine.get_data().vfs.stop_requested {
                    return Ok(SchedStepResult::ManualStop);
                }
                let end_pc = self.engine.reg_read(RegisterARM64::PC)?;
                if end_pc == RET_MAGIC_ADDR {
                    return Ok(SchedStepResult::RetMagic);
                }
                return Ok(SchedStepResult::EndWithoutRetMagic { end_pc });
            }
        }

        let step_deadline =
            (remaining_us > 0).then(|| Instant::now() + Duration::from_micros(remaining_us));
        let mut step_pc = cur_pc;
        loop {
            let iter_timeout_us = if let Some(dl) = step_deadline {
                let now = Instant::now();
                if now >= dl {
                    return Ok(SchedStepResult::ExternalTimeout { pc: step_pc });
                }
                dl.saturating_duration_since(now).as_micros().max(1) as u64
            } else {
                0
            };
            match self
                .engine
                .run_external_step(step_pc, iter_timeout_us, max_insns)?
            {
                RunStopReason::Svc { imm, next_pc } => match imm {
                    SVC_IMM_RET_MAGIC => return Ok(SchedStepResult::RetMagic),
                    SVC_IMM_SYSCALL => {
                        let nr = self.engine.reg_read(RegisterARM64::X8)?;
                        let args = [
                            self.engine.reg_read(RegisterARM64::X0)?,
                            self.engine.reg_read(RegisterARM64::X1)?,
                            self.engine.reg_read(RegisterARM64::X2)?,
                            self.engine.reg_read(RegisterARM64::X3)?,
                            self.engine.reg_read(RegisterARM64::X4)?,
                            self.engine.reg_read(RegisterARM64::X5)?,
                        ];
                        let ret = dispatch_syscall_with_tables(&mut self.engine, nr, args, &mut |s| {
                            (
                                &mut s.mem,
                                &mut s.vfs,
                                &mut s.trampolines.threads,
                                Some(&mut s.trampolines.mmap_backings),
                            )
                        });
                        let pending_yield = self
                            .engine
                            .get_data_mut()
                            .trampolines
                            .threads
                            .pending_yield
                            .take();
                        if let Some(req) = pending_yield {
                            self.engine.reg_write(RegisterARM64::PC, next_pc)?;
                            return Ok(SchedStepResult::Yield(req));
                        }
                        self.engine.reg_write(RegisterARM64::X0, ret as u64)?;
                        if self.engine.get_data().manual_stop
                            || self.engine.get_data().vfs.stop_requested
                            || self.engine.is_stop_requested()
                        {
                            return Ok(SchedStepResult::ManualStop);
                        }
                        step_pc = next_pc;
                    }
                    SVC_IMM_HLE_TRAMPOLINE => {
                        let slot_addr = next_pc.wrapping_sub(4);
                        self.engine.reg_write(RegisterARM64::PC, slot_addr)?;
                        dispatch_trampoline_slot(&mut self.engine, slot_addr, &mut |s| {
                            (&mut s.trampolines, &mut s.mem, &mut s.vfs)
                        });
                        let _ = self.engine.get_data_mut().trampolines.drain_hle_events();
                        if let Some(req) =
                            self.engine.get_data_mut().trampolines.pending_dlopen.take()
                        {
                            let ret_pc = self.handle_pending_dlopen(req)?;
                            self.engine.get_data_mut().active_call_depth = cur_depth;
                            if ret_pc == RET_MAGIC_ADDR {
                                return Ok(SchedStepResult::RetMagic);
                            }
                            step_pc = ret_pc;
                            continue;
                        }
                        let pending_yield = self
                            .engine
                            .get_data_mut()
                            .trampolines
                            .threads
                            .pending_yield
                            .take();
                        if let Some(req) = pending_yield {
                            return Ok(SchedStepResult::Yield(req));
                        }
                        if self.engine.get_data().manual_stop
                            || self.engine.get_data().vfs.stop_requested
                            || self.engine.is_stop_requested()
                        {
                            return Ok(SchedStepResult::ManualStop);
                        }
                        let pc_after = self.engine.reg_read(RegisterARM64::PC)?;
                        step_pc = if pc_after != slot_addr && pc_after != next_pc {
                            pc_after
                        } else {
                            self.engine.reg_read(RegisterARM64::LR)?
                        };
                    }
                    SVC_IMM_JNI_TRAMPOLINE => {
                        let slot_addr = next_pc.wrapping_sub(4);
                        {
                            let d = self.engine.get_data_mut();
                            d.vfs.active_trace_insn = if (d.vfs.has_buffer_observer()
                                || d.jni.yield_on_jni)
                                && d.tracer.is_active()
                            {
                                Some(d.tracer.records().len())
                            } else {
                                None
                            };
                        }
                        crate::jni::env::dispatch_jni_slot_with_clock(
                            &mut self.engine,
                            slot_addr,
                            &mut |s| (&mut s.jni, &mut s.mem, &mut s.vfs),
                        );
                        self.engine.get_data_mut().vfs.active_trace_insn = None;
                        if self.engine.get_data().jni.pending_yield.is_some() {
                            return Ok(SchedStepResult::JniYield);
                        }
                        if self.engine.get_data().manual_stop
                            || self.engine.get_data().vfs.stop_requested
                            || self.engine.is_stop_requested()
                        {
                            return Ok(SchedStepResult::ManualStop);
                        }
                        step_pc = self.engine.reg_read(RegisterARM64::LR)?;
                    }
                    other => {
                        let fault_pc = next_pc.wrapping_sub(4);
                        let _ = self.engine.reg_write(RegisterARM64::PC, fault_pc);
                        let report = CrashReport::capture(
                            &self.engine,
                            &self.linker,
                            &self.engine.get_data().mem,
                            self.engine.get_data().vfs.breadcrumbs(),
                            format!("UnknownSvc(imm=0x{other:04x})"),
                        );
                        self.last_crash = Some(report.clone());
                        return Ok(SchedStepResult::Crash(EmuError::GuestCrash(Box::new(
                            report,
                        ))));
                    }
                },
                RunStopReason::MemoryFault { pc, detail, .. }
                | RunStopReason::IllegalInstruction { pc, detail } => {
                    let _ = self.engine.reg_write(RegisterARM64::PC, pc);
                    let report = CrashReport::capture(
                        &self.engine,
                        &self.linker,
                        &self.engine.get_data().mem,
                        self.engine.get_data().vfs.breadcrumbs(),
                        detail,
                    );
                    tracing::error!(
                        target: "runidbg::crash",
                        pc = format_args!("0x{:016x}", report.pc),
                        location = %report.pc_location,
                        reason = %report.reason,
                        "\n{report}"
                    );
                    self.last_crash = Some(report.clone());
                    return Ok(SchedStepResult::Crash(EmuError::GuestCrash(Box::new(
                        report,
                    ))));
                }
                RunStopReason::Timeout { pc } => {
                    return Ok(SchedStepResult::ExternalTimeout { pc });
                }
                RunStopReason::Stopped => {
                    return Ok(SchedStepResult::ManualStop);
                }
            }
        }
    }

    fn capture_timeout_error(&mut self, pc: u64) -> EmuError {
        let _ = self.engine.reg_write(RegisterARM64::PC, pc);
        let report = CrashReport::capture(
            &self.engine,
            &self.linker,
            &self.engine.get_data().mem,
            self.engine.get_data().vfs.breadcrumbs(),
            format!(
                "ExecutionTimeout(timeout_us={}, max_instructions={})",
                self.exec_timeout_us, self.max_instructions
            ),
        );
        tracing::warn!(
            target: "runidbg::crash",
            pc = format_args!("0x{:016x}", report.pc),
            location = %report.pc_location,
            reason = %report.reason,
            "\n{report}"
        );
        self.last_crash = Some(report);
        EmuError::ExecutionTimeout {
            pc,
            timeout_us: self.exec_timeout_us,
            max_instructions: self.max_instructions,
        }
    }

    fn prepare_call_ext_at(
        &mut self,
        base_sp: u64,
        gp: &[u64],
        fp: &[u64],
        stack: &[u8],
    ) -> EmuResult<()> {
        const ARG_REGS: [RegisterARM64; 8] = [
            RegisterARM64::X0,
            RegisterARM64::X1,
            RegisterARM64::X2,
            RegisterARM64::X3,
            RegisterARM64::X4,
            RegisterARM64::X5,
            RegisterARM64::X6,
            RegisterARM64::X7,
        ];
        let overflow = gp.get(8..).unwrap_or(&[]);
        let total_stack_len = overflow.len() * 8 + stack.len();
        let sp = if total_stack_len > 0 {
            let mut buf = Vec::with_capacity(total_stack_len);
            for &w in overflow {
                buf.extend_from_slice(&w.to_le_bytes());
            }
            buf.extend_from_slice(stack);
            let aligned_sp = (base_sp.saturating_sub(buf.len() as u64)) & !0xFu64;
            self.engine.mem_write(aligned_sp, &buf)?;
            aligned_sp
        } else {
            base_sp
        };
        self.engine.reg_write(RegisterARM64::SP, sp)?;
        self.engine.reg_write(RegisterARM64::LR, RET_MAGIC_ADDR)?;
        for (reg, &val) in ARG_REGS.iter().zip(gp.iter()) {
            self.engine.reg_write(*reg, val)?;
        }
        for (idx, &val) in fp.iter().take(8).enumerate() {
            self.engine.reg_write_q(idx as u8, u128::from(val))?;
        }
        Ok(())
    }

    fn install_ext_insn_counter(
        &mut self,
        count_insns: bool,
        initial_count: u64,
        initial_bp_idx: usize,
        debug: Option<ExtDebugHook>,
    ) -> EmuResult<
        Option<(
            UcHookId,
            std::rc::Rc<std::cell::Cell<u64>>,
            std::rc::Rc<std::cell::Cell<usize>>,
        )>,
    > {
        if !count_insns && debug.is_none() {
            return Ok(None);
        }
        let Some(uc) = self.engine.as_unicorn_mut() else {
            if debug.as_ref().is_some_and(|d| !d.breakpoints.is_empty()) {
                return Err(EmuError::Backend(
                    "call_address_ext_debug breakpoints require Unicorn backend".to_string(),
                ));
            }
            return Ok(None);
        };
        let count = std::rc::Rc::new(std::cell::Cell::new(initial_count));
        let bp_idx = std::rc::Rc::new(std::cell::Cell::new(initial_bp_idx));
        let c = count.clone();
        let b = bp_idx.clone();
        let hook = if let Some(dbg) = debug {
            let switch = uc.get_data().tracer.switch_handle();
            let breakpoints = dbg.breakpoints;
            let trace_limit = dbg.trace_limit;
            let mut on_pause = dbg.on_pause;
            uc.add_code_hook(1, 0, move |uc, pc, _| {
                if uc.get_data().jni.pending_yield.is_some() {
                    return;
                }
                let n = c.get();
                let idx = b.get();
                if let Some(&bp) = breakpoints.get(idx) {
                    if bp == (n, pc) {
                        b.set(idx + 1);
                        on_pause(n, pc, uc);
                    }
                }
                let next_n = n + 1;
                c.set(next_n);
                if trace_limit != 0 && next_n == u64::from(trace_limit) {
                    switch.set_active(false);
                }
            })?
        } else {
            uc.add_code_hook(1, 0, move |uc, _, _| {
                if uc.get_data().jni.pending_yield.is_some() {
                    return;
                }
                c.set(c.get() + 1);
            })?
        };
        Ok(Some((hook, count, bp_idx)))
    }

    fn finish_ext_insn_counter(
        &mut self,
        counter: Option<(
            UcHookId,
            std::rc::Rc<std::cell::Cell<u64>>,
            std::rc::Rc<std::cell::Cell<usize>>,
        )>,
    ) -> (u64, usize) {
        if let Some((hook, count, bp_idx)) = counter {
            if let Some(uc) = self.engine.as_unicorn_mut() {
                let _ = uc.remove_hook(hook);
            }
            (count.get(), bp_idx.get())
        } else {
            (0, 0)
        }
    }

    fn call_address_reentrant(
        &mut self,
        pc: u64,
        gp: &[u64],
        fp: &[u64],
        stack: &[u8],
        count_insns: bool,
        debug: Option<ExtDebugHook>,
    ) -> EmuResult<(u64, u64)> {
        self.flush_pending_fast_block();
        let outer_ctx = capture_generic_context(&self.engine)?;
        let (
            outer_tid,
            outer_errno_addr,
            outer_vfs_tid,
            outer_pending_yield,
            outer_manual_stop,
            outer_vfs_stop,
            outer_tt_stopped,
        ) = {
            let d = self.engine.get_data_mut();
            let state = (
                d.trampolines.threads.current_tid,
                d.trampolines.errno_addr,
                d.vfs.tid,
                d.trampolines.threads.pending_yield.take(),
                d.manual_stop,
                d.vfs.stop_requested,
                d.tt_stopped_at_pc,
            );
            d.trampolines.threads.in_scheduler_loop = false;
            d.manual_stop = false;
            d.vfs.stop_requested = false;
            d.tt_stopped_at_pc = false;
            state
        };

        let depth_cur = self.active_ext_call_depth.get();
        self.active_ext_call_depth.set(depth_cur + 1);
        let _depth_guard = ExtCallDepthGuard(self.active_ext_call_depth.clone());
        let call_depth = depth_cur + 1;

        let mut insn_count = 0u64;
        let nested_res = (|| -> EmuResult<u64> {
            let nested_sp = if outer_ctx.sp > 0x4000 {
                (outer_ctx.sp - 0x200) & !0xFu64
            } else {
                self.cpu.stack_top
            };
            self.prepare_call_ext_at(nested_sp, gp, fp, stack)?;
            let counter = self.install_ext_insn_counter(count_insns, 0, 0, debug)?;
            let step_res = self.run_scheduled_step(pc, self.exec_timeout_us, self.max_instructions);
            insn_count = self.finish_ext_insn_counter(counter).0;
            match step_res? {
                SchedStepResult::RetMagic => {
                    self.native_hooks
                        .flush_ret_magic_leaves(&mut self.engine, call_depth);
                    self.engine.reg_read(RegisterARM64::X0)
                }
                SchedStepResult::ManualStop
                | SchedStepResult::Yield(_)
                | SchedStepResult::JniYield => self.engine.reg_read(RegisterARM64::X0),
                SchedStepResult::EndWithoutRetMagic { end_pc } => {
                    let stopped = {
                        let d = self.engine.get_data();
                        d.manual_stop || d.vfs.stop_requested
                    };
                    if (self.exec_timeout_us > 0 || self.max_instructions > 0) && !stopped {
                        Err(self.capture_timeout_error(end_pc))
                    } else {
                        self.engine.reg_read(RegisterARM64::X0)
                    }
                }
                SchedStepResult::ExternalTimeout { pc: fault_pc } => {
                    Err(self.capture_timeout_error(fault_pc))
                }
                SchedStepResult::Crash(err) => Err(err),
            }
        })();

        let _ = restore_generic_context(&mut self.engine, &outer_ctx);
        let _ = self.swap_active_thread_tracer(outer_tid);
        {
            let d = self.engine.get_data_mut();
            d.tracer.mark_regs_dirty();
            d.trampolines.threads.in_scheduler_loop = true;
            d.trampolines.threads.current_tid = outer_tid;
            d.trampolines.threads.pending_yield = outer_pending_yield;
            d.trampolines.errno_addr = outer_errno_addr;
            d.vfs.tid = outer_vfs_tid;
            d.manual_stop = outer_manual_stop;
            d.vfs.stop_requested = outer_vfs_stop;
            d.tt_stopped_at_pc = outer_tt_stopped;
        }
        nested_res.map(|x0| (x0, insn_count))
    }

    /// 调用任意指定地址的函数（重置 `LR = RET_MAGIC_ADDR`），支持全后端协作式多线程调度，返回 `X0`
    pub fn call_address(&mut self, pc: u64, args: &[u64]) -> EmuResult<u64> {
        self.call_address_inner(pc, args, &[], &[], false, None)
            .map(|(x0, _)| x0)
    }

    /// 扩展调用接口：支持 >8 参数（16 字节对齐栈）、浮点寄存器 `Q0..Q7`、返回 `(x0, insn_count)`，并在已处于调用内时自动走可重入路径
    pub fn call_address_ext(
        &mut self,
        pc: u64,
        gp: &[u64],
        fp: &[u64],
        stack: &[u8],
    ) -> EmuResult<(u64, u64)> {
        self.call_address_inner(pc, gp, fp, stack, true, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn call_address_ext_debug(
        &mut self,
        pc: u64,
        gp: &[u64],
        fp: &[u64],
        stack: &[u8],
        trace_limit: u32,
        breakpoints: &[(u64, u64)],
        on_pause: impl FnMut(u64, u64, &mut dyn CpuBackend) + 'static,
    ) -> EmuResult<(u64, u64)> {
        if trace_limit == 0 && breakpoints.is_empty() {
            return self.call_address_ext(pc, gp, fp, stack);
        }
        let debug = ExtDebugHook {
            trace_limit,
            breakpoints: breakpoints.to_vec(),
            on_pause: Box::new(on_pause),
        };
        self.call_address_inner(pc, gp, fp, stack, true, Some(debug))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn start_call_ext_debug(
        &mut self,
        pc: u64,
        gp: &[u64],
        fp: &[u64],
        stack: &[u8],
        trace_limit: u32,
        breakpoints: &[(u64, u64)],
        on_pause: impl FnMut(u64, u64, &mut dyn CpuBackend) + 'static,
    ) -> EmuResult<CallExtStep> {
        self.flush_pending_fast_block();
        let depth_cur = self.active_ext_call_depth.get();
        self.active_ext_call_depth.set(depth_cur + 1);
        let depth_guard = ExtCallDepthGuard(self.active_ext_call_depth.clone());

        let is_reentrant =
            self.engine.get_data().trampolines.threads.in_scheduler_loop || depth_cur > 0;
        let breakpoints_vec = breakpoints.to_vec();
        let on_pause_box: Box<dyn FnMut(u64, u64, &mut dyn CpuBackend)> = Box::new(on_pause);

        if is_reentrant {
            let outer_ctx = capture_generic_context(&self.engine)?;
            let outer = {
                let d = self.engine.get_data_mut();
                let outer = Box::new(OuterCallState {
                    outer_ctx,
                    outer_tid: d.trampolines.threads.current_tid,
                    outer_errno_addr: d.trampolines.errno_addr,
                    outer_vfs_tid: d.vfs.tid,
                    outer_pending_yield: d.trampolines.threads.pending_yield.take(),
                    outer_manual_stop: d.manual_stop,
                    outer_vfs_stop: d.vfs.stop_requested,
                    outer_tt_stopped: d.tt_stopped_at_pc,
                    outer_in_scheduler_loop: d.trampolines.threads.in_scheduler_loop,
                    outer_yield_on_jni: d.jni.yield_on_jni,
                });
                d.trampolines.threads.in_scheduler_loop = false;
                d.manual_stop = false;
                d.vfs.stop_requested = false;
                d.tt_stopped_at_pc = false;
                d.jni.pending_yield = None;
                d.jni.yield_on_jni = true;
                outer
            };
            let nested_sp = if outer.outer_ctx.sp > 0x4000 {
                (outer.outer_ctx.sp - 0x200) & !0xFu64
            } else {
                self.cpu.stack_top
            };
            if let Err(err) = self.prepare_call_ext_at(nested_sp, gp, fp, stack) {
                self.restore_outer_call_state(&outer);
                return Err(err);
            }
            let remaining_us = (self.exec_timeout_us > 0).then_some(self.exec_timeout_us);
            let active_tid = outer.outer_tid;
            let prev_yield = outer.outer_yield_on_jni;
            return self.run_ext_debug_loop(
                pc,
                true,
                prev_yield,
                Some(outer),
                depth_guard,
                active_tid,
                0,
                remaining_us,
                trace_limit,
                breakpoints_vec,
                0,
                0,
                on_pause_box,
            );
        }

        let prev_yield_on_jni = {
            let d = self.engine.get_data_mut();
            let prev = d.jni.yield_on_jni;
            d.trampolines.threads.ensure_main_thread(
                self.cpu.stack_base,
                self.cpu.stack_top,
                self.cpu.tls_base,
                self.cpu.errno_addr,
            );
            d.trampolines.threads.current_tid = MAIN_THREAD_TID;
            d.trampolines.threads.pending_yield = None;
            d.trampolines.errno_addr = self.cpu.errno_addr;
            d.vfs.tid = MAIN_THREAD_TID as u32;
            d.jni.attach_thread(MAIN_THREAD_TID);
            if let Some(mt) = d.trampolines.threads.thread_mut(MAIN_THREAD_TID) {
                mt.state = ThreadBlockState::Running;
                mt.saved_ctx = None;
                mt.pending_resume_ret = None;
                mt.pending_resume_errno = None;
            }
            d.manual_stop = false;
            d.vfs.stop_requested = false;
            d.tt_stopped_at_pc = false;
            d.jni.pending_yield = None;
            d.jni.yield_on_jni = true;
            d.invalidate_all_tracer_insn_caches();
            prev
        };
        if let Err(err) = self.swap_active_thread_tracer(MAIN_THREAD_TID) {
            self.engine.get_data_mut().jni.yield_on_jni = prev_yield_on_jni;
            return Err(err);
        }
        if let Err(err) = self.prepare_call_ext_at(self.cpu.stack_top, gp, fp, stack) {
            self.engine.get_data_mut().jni.yield_on_jni = prev_yield_on_jni;
            return Err(err);
        }
        self.last_crash = None;

        if let Some(ref rec) = self.tt_recorder {
            if rec.recorded_insns() > 0 {
                self.engine.reg_write(RegisterARM64::PC, pc)?;
                rec.record_call_boundary(&self.engine, &self.cpu, &self.linker)?;
            }
        }
        self.engine
            .get_data_mut()
            .trampolines
            .threads
            .in_scheduler_loop = true;

        let remaining_us = (self.exec_timeout_us > 0).then_some(self.exec_timeout_us);
        self.run_ext_debug_loop(
            pc,
            false,
            prev_yield_on_jni,
            None,
            depth_guard,
            MAIN_THREAD_TID,
            0,
            remaining_us,
            trace_limit,
            breakpoints_vec,
            0,
            0,
            on_pause_box,
        )
    }

    pub fn resume_call_ext_debug(
        &mut self,
        mut frame: SuspendedExtCall,
        reply: crate::jni::env::JniYieldReply,
        on_pause: impl FnMut(u64, u64, &mut dyn CpuBackend) + 'static,
    ) -> EmuResult<CallExtStep> {
        self.flush_pending_fast_block();
        let depth_guard = frame
            .depth_guard
            .take()
            .unwrap_or_else(|| ExtCallDepthGuard(self.active_ext_call_depth.clone()));

        if let Err(err) = restore_generic_context(&mut self.engine, &frame.saved_ctx) {
            if let Some(ref outer) = frame.outer {
                self.restore_outer_call_state(outer);
            } else {
                self.engine.get_data_mut().jni.yield_on_jni = frame.prev_yield_on_jni;
            }
            return Err(err);
        }
        let _ = self.swap_active_thread_tracer(frame.active_tid);
        {
            let d = self.engine.get_data_mut();
            d.invalidate_all_tracer_insn_caches();
            d.mark_all_tracers_regs_dirty();
            d.trampolines.threads.in_scheduler_loop = !frame.is_reentrant;
            d.trampolines.threads.current_tid = frame.active_tid;
            d.trampolines.threads.pending_yield = None;
            d.vfs.tid = frame.active_tid as u32;
            if let Some(t) = d.trampolines.threads.thread(frame.active_tid) {
                d.trampolines.errno_addr = t.errno_addr;
            }
            d.manual_stop = false;
            d.vfs.stop_requested = false;
            d.tt_stopped_at_pc = false;
            d.jni.pending_yield = None;
            d.jni.yield_on_jni = true;
        }
        if let Err(err) =
            crate::jni::env::apply_jni_yield_reply(&mut self.engine, &frame.meta, reply, &mut |s| {
                (&mut s.jni, &mut s.mem, Some(&mut s.vfs))
            })
        {
            if let Some(ref outer) = frame.outer {
                self.restore_outer_call_state(outer);
            } else {
                let d = self.engine.get_data_mut();
                d.trampolines.threads.in_scheduler_loop = false;
                d.jni.yield_on_jni = frame.prev_yield_on_jni;
            }
            return Err(err);
        }
        self.engine.reg_write(RegisterARM64::PC, frame.lr)?;

        self.run_ext_debug_loop(
            frame.lr,
            frame.is_reentrant,
            frame.prev_yield_on_jni,
            frame.outer.take(),
            depth_guard,
            frame.active_tid,
            frame.switches,
            frame.remaining_us,
            frame.trace_limit,
            frame.breakpoints,
            frame.next_bp_idx,
            frame.insn_count,
            Box::new(on_pause),
        )
    }

    fn restore_outer_call_state(&mut self, outer: &OuterCallState) {
        let _ = restore_generic_context(&mut self.engine, &outer.outer_ctx);
        let _ = self.swap_active_thread_tracer(outer.outer_tid);
        let d = self.engine.get_data_mut();
        d.tracer.mark_regs_dirty();
        d.trampolines.threads.in_scheduler_loop = outer.outer_in_scheduler_loop;
        d.trampolines.threads.current_tid = outer.outer_tid;
        d.trampolines.threads.pending_yield = outer.outer_pending_yield.clone();
        d.trampolines.errno_addr = outer.outer_errno_addr;
        d.vfs.tid = outer.outer_vfs_tid;
        d.manual_stop = outer.outer_manual_stop;
        d.vfs.stop_requested = outer.outer_vfs_stop;
        d.tt_stopped_at_pc = outer.outer_tt_stopped;
        d.jni.pending_yield = None;
        d.jni.yield_on_jni = outer.outer_yield_on_jni;
    }

    #[allow(clippy::too_many_arguments)]
    fn run_ext_debug_loop(
        &mut self,
        start_pc: u64,
        is_reentrant: bool,
        prev_yield_on_jni: bool,
        outer: Option<Box<OuterCallState>>,
        depth_guard: ExtCallDepthGuard,
        mut active_tid: u64,
        mut switches: usize,
        remaining_us: Option<u64>,
        trace_limit: u32,
        breakpoints: Vec<(u64, u64)>,
        initial_bp_idx: usize,
        initial_count: u64,
        on_pause: Box<dyn FnMut(u64, u64, &mut dyn CpuBackend)>,
    ) -> EmuResult<CallExtStep> {
        let debug = (trace_limit != 0 || !breakpoints.is_empty()).then(|| ExtDebugHook {
            trace_limit,
            breakpoints: breakpoints.clone(),
            on_pause,
        });
        let counter = self.install_ext_insn_counter(true, initial_count, initial_bp_idx, debug)?;
        let deadline = remaining_us.map(|us| Instant::now() + Duration::from_micros(us));
        let max_switches = self.engine.get_data().trampolines.threads.max_switches;
        let mut cur_pc = start_pc;

        enum LoopOutcome {
            Done(u64),
            YieldJni,
        }

        let outcome: EmuResult<LoopOutcome> = if is_reentrant {
            let step_us = remaining_us.unwrap_or(0);
            match self.run_scheduled_step(cur_pc, step_us, self.max_instructions) {
                Ok(SchedStepResult::JniYield) => Ok(LoopOutcome::YieldJni),
                Ok(SchedStepResult::RetMagic) => {
                    let depth = self.active_ext_call_depth.get();
                    self.native_hooks
                        .flush_ret_magic_leaves(&mut self.engine, depth);
                    self.engine
                        .reg_read(RegisterARM64::X0)
                        .map(LoopOutcome::Done)
                }
                Ok(SchedStepResult::ManualStop | SchedStepResult::Yield(_)) => self
                    .engine
                    .reg_read(RegisterARM64::X0)
                    .map(LoopOutcome::Done),
                Ok(SchedStepResult::EndWithoutRetMagic { end_pc }) => {
                    let stopped = {
                        let d = self.engine.get_data();
                        d.manual_stop || d.vfs.stop_requested
                    };
                    if (self.exec_timeout_us > 0 || self.max_instructions > 0) && !stopped {
                        Err(self.capture_timeout_error(end_pc))
                    } else {
                        self.engine
                            .reg_read(RegisterARM64::X0)
                            .map(LoopOutcome::Done)
                    }
                }
                Ok(SchedStepResult::ExternalTimeout { pc: fault_pc }) => {
                    Err(self.capture_timeout_error(fault_pc))
                }
                Ok(SchedStepResult::Crash(err)) | Err(err) => Err(err),
            }
        } else {
            (|| -> EmuResult<LoopOutcome> {
                loop {
                    let rem_us = match deadline {
                        Some(dl) => {
                            let now = Instant::now();
                            if now >= dl {
                                let fault_pc =
                                    self.engine.reg_read(RegisterARM64::PC).unwrap_or(cur_pc);
                                return Err(self.capture_timeout_error(fault_pc));
                            }
                            dl.duration_since(now).as_micros().max(1) as u64
                        }
                        None => 0,
                    };
                    let step_insns = if active_tid == MAIN_THREAD_TID {
                        self.max_instructions
                    } else {
                        let slice = self.engine.get_data().trampolines.threads.slice_insns;
                        if self.max_instructions > 0 {
                            slice.min(self.max_instructions)
                        } else {
                            slice
                        }
                    };

                    match self.run_scheduled_step(cur_pc, rem_us, step_insns)? {
                        SchedStepResult::JniYield => return Ok(LoopOutcome::YieldJni),
                        SchedStepResult::RetMagic => {
                            if active_tid == MAIN_THREAD_TID {
                                let depth = self.active_ext_call_depth.get();
                                self.native_hooks
                                    .flush_ret_magic_leaves(&mut self.engine, depth);
                                let retval = self.engine.reg_read(RegisterARM64::X0)?;
                                return Ok(LoopOutcome::Done(retval));
                            }
                            let retval = self.engine.reg_read(RegisterARM64::X0)?;
                            self.handle_worker_exit(active_tid, retval)?;
                        }
                        SchedStepResult::Yield(req) => {
                            self.handle_thread_yield(active_tid, req)?;
                        }
                        SchedStepResult::ManualStop => {
                            return self
                                .engine
                                .reg_read(RegisterARM64::X0)
                                .map(LoopOutcome::Done);
                        }
                        SchedStepResult::EndWithoutRetMagic { end_pc } => {
                            if active_tid == MAIN_THREAD_TID {
                                if (self.exec_timeout_us > 0 || self.max_instructions > 0)
                                    && !self.engine.get_data().manual_stop
                                    && !self.engine.get_data().vfs.stop_requested
                                {
                                    return Err(self.capture_timeout_error(end_pc));
                                }
                                return self
                                    .engine
                                    .reg_read(RegisterARM64::X0)
                                    .map(LoopOutcome::Done);
                            }
                            if deadline.is_some_and(|dl| Instant::now() >= dl) {
                                return Err(self.capture_timeout_error(end_pc));
                            }
                            let mut ctx = capture_generic_context(&self.engine)?;
                            ctx.pc = end_pc;
                            let threads = &mut self.engine.get_data_mut().trampolines.threads;
                            if let Some(t) = threads.thread_mut(active_tid) {
                                t.saved_ctx = Some(ctx);
                                t.executed_slices += 1;
                            }
                            threads.push_ready(active_tid);
                        }
                        SchedStepResult::ExternalTimeout { pc: fault_pc } => {
                            if active_tid != MAIN_THREAD_TID
                                && deadline.is_none_or(|dl| Instant::now() < dl)
                                && self.max_instructions == 0
                            {
                                let mut ctx = capture_generic_context(&self.engine)?;
                                ctx.pc = fault_pc;
                                let threads = &mut self.engine.get_data_mut().trampolines.threads;
                                if let Some(t) = threads.thread_mut(active_tid) {
                                    t.saved_ctx = Some(ctx);
                                    t.executed_slices += 1;
                                }
                                threads.push_ready(active_tid);
                            } else {
                                return Err(self.capture_timeout_error(fault_pc));
                            }
                        }
                        SchedStepResult::Crash(err) => return Err(err),
                    }

                    switches += 1;
                    if switches >= max_switches {
                        let fault_pc = self.engine.reg_read(RegisterARM64::PC).unwrap_or(cur_pc);
                        return Err(self.capture_timeout_error(fault_pc));
                    }
                    let Some(next_tid) = self.pick_next_runnable_thread(false) else {
                        let fault_pc = self.engine.reg_read(RegisterARM64::PC).unwrap_or(cur_pc);
                        return Err(self.capture_timeout_error(fault_pc));
                    };
                    active_tid = next_tid;
                    cur_pc = self.switch_to_thread(next_tid)?;
                }
            })()
        };

        let (insn_count, next_bp_idx) = self.finish_ext_insn_counter(counter);

        if let Ok(LoopOutcome::YieldJni) = outcome {
            let pending = self
                .engine
                .get_data_mut()
                .jni
                .pending_yield
                .take()
                .expect("pending JNI yield");
            let saved_ctx = capture_generic_context(&self.engine)?;
            let rem_us =
                deadline.map(|dl| dl.saturating_duration_since(Instant::now()).as_micros() as u64);
            {
                let d = self.engine.get_data_mut();
                d.trampolines.threads.in_scheduler_loop = false;
                d.jni.yield_on_jni = prev_yield_on_jni;
                d.manual_stop = false;
                d.vfs.stop_requested = false;
                d.tt_stopped_at_pc = false;
            }
            return Ok(CallExtStep::YieldJni {
                request: pending.request,
                frame: SuspendedExtCall {
                    saved_ctx,
                    outer,
                    active_tid,
                    switches,
                    remaining_us: rem_us,
                    trace_limit,
                    breakpoints,
                    next_bp_idx,
                    insn_count,
                    is_reentrant,
                    prev_yield_on_jni,
                    trace_insn: pending.trace_insn,
                    lr: pending.lr,
                    meta: pending.meta,
                    depth_guard: Some(depth_guard),
                },
            });
        }

        if let Some(ref outer_state) = outer {
            self.restore_outer_call_state(outer_state);
        } else {
            {
                let d = self.engine.get_data_mut();
                d.trampolines.threads.in_scheduler_loop = false;
                d.trampolines.threads.pending_yield = None;
                d.trampolines.threads.current_tid = MAIN_THREAD_TID;
                d.trampolines.errno_addr = self.cpu.errno_addr;
                d.vfs.tid = MAIN_THREAD_TID as u32;
                d.manual_stop = false;
                d.vfs.stop_requested = false;
                d.jni.pending_yield = None;
                d.jni.yield_on_jni = prev_yield_on_jni;
            }
            let _ = self.swap_active_thread_tracer(MAIN_THREAD_TID);
        }
        drop(depth_guard);

        match outcome {
            Ok(LoopOutcome::Done(x0)) => Ok(CallExtStep::Done { x0, insn_count }),
            Ok(LoopOutcome::YieldJni) => unreachable!(),
            Err(err) => Err(err),
        }
    }

    fn call_address_inner(
        &mut self,
        pc: u64,
        gp: &[u64],
        fp: &[u64],
        stack: &[u8],
        count_insns: bool,
        debug: Option<ExtDebugHook>,
    ) -> EmuResult<(u64, u64)> {
        if self.engine.get_data().trampolines.threads.in_scheduler_loop
            || self.active_ext_call_depth.get() > 0
        {
            return self.call_address_reentrant(pc, gp, fp, stack, count_insns, debug);
        }
        let depth_cur = self.active_ext_call_depth.get();
        self.active_ext_call_depth.set(depth_cur + 1);
        let _depth_guard = ExtCallDepthGuard(self.active_ext_call_depth.clone());
        let call_depth = depth_cur + 1;
        {
            let d = self.engine.get_data_mut();
            d.trampolines.threads.ensure_main_thread(
                self.cpu.stack_base,
                self.cpu.stack_top,
                self.cpu.tls_base,
                self.cpu.errno_addr,
            );
            d.trampolines.threads.current_tid = MAIN_THREAD_TID;
            d.trampolines.threads.pending_yield = None;
            d.trampolines.errno_addr = self.cpu.errno_addr;
            d.vfs.tid = MAIN_THREAD_TID as u32;
            d.jni.attach_thread(MAIN_THREAD_TID);
            if let Some(mt) = d.trampolines.threads.thread_mut(MAIN_THREAD_TID) {
                mt.state = ThreadBlockState::Running;
                mt.saved_ctx = None;
                mt.pending_resume_ret = None;
                mt.pending_resume_errno = None;
            }
            d.manual_stop = false;
            d.vfs.stop_requested = false;
            d.tt_stopped_at_pc = false;
            // 外层调用入口失效一次指令缓存，确保两次 call_* 之间宿主直接 mem_write 打补丁不会读到陈旧 opcode，
            // 同时避免内层协作式线程时间片切换重复清空热缓存
            d.invalidate_all_tracer_insn_caches();
        }
        self.swap_active_thread_tracer(MAIN_THREAD_TID)?;
        self.prepare_call_ext_at(self.cpu.stack_top, gp, fp, stack)?;
        self.last_crash = None;

        // 若处于时间旅行录制且已执行过先前调用，为本次新调用入口打边界关键帧（无缝支持多调用录制回放）
        if let Some(ref rec) = self.tt_recorder {
            if rec.recorded_insns() > 0 {
                self.engine.reg_write(RegisterARM64::PC, pc)?;
                rec.record_call_boundary(&self.engine, &self.cpu, &self.linker)?;
            }
        }

        let deadline = if self.exec_timeout_us > 0 {
            Some(Instant::now() + Duration::from_micros(self.exec_timeout_us))
        } else {
            None
        };
        let max_switches = self.engine.get_data().trampolines.threads.max_switches;
        self.engine
            .get_data_mut()
            .trampolines
            .threads
            .in_scheduler_loop = true;

        let mut active_tid = MAIN_THREAD_TID;
        let mut cur_pc = pc;
        let mut switches = 0usize;
        let counter = self.install_ext_insn_counter(count_insns, 0, 0, debug)?;

        let call_res = (|| -> EmuResult<u64> {
            loop {
                let remaining_us = match deadline {
                    Some(dl) => {
                        let now = Instant::now();
                        if now >= dl {
                            let fault_pc =
                                self.engine.reg_read(RegisterARM64::PC).unwrap_or(cur_pc);
                            return Err(self.capture_timeout_error(fault_pc));
                        }
                        dl.duration_since(now).as_micros().max(1) as u64
                    }
                    None => 0,
                };
                let step_insns = if active_tid == MAIN_THREAD_TID {
                    self.max_instructions
                } else {
                    let slice = self.engine.get_data().trampolines.threads.slice_insns;
                    if self.max_instructions > 0 {
                        slice.min(self.max_instructions)
                    } else {
                        slice
                    }
                };

                match self.run_scheduled_step(cur_pc, remaining_us, step_insns)? {
                    SchedStepResult::RetMagic => {
                        if active_tid == MAIN_THREAD_TID {
                            self.native_hooks
                                .flush_ret_magic_leaves(&mut self.engine, call_depth);
                            return self.engine.reg_read(RegisterARM64::X0);
                        }
                        let retval = self.engine.reg_read(RegisterARM64::X0)?;
                        self.handle_worker_exit(active_tid, retval)?;
                    }
                    SchedStepResult::Yield(req) => {
                        self.handle_thread_yield(active_tid, req)?;
                    }
                    SchedStepResult::ManualStop | SchedStepResult::JniYield => {
                        return self.engine.reg_read(RegisterARM64::X0);
                    }
                    SchedStepResult::EndWithoutRetMagic { end_pc } => {
                        if active_tid == MAIN_THREAD_TID {
                            if (self.exec_timeout_us > 0 || self.max_instructions > 0)
                                && !self.engine.get_data().manual_stop
                                && !self.engine.get_data().vfs.stop_requested
                            {
                                return Err(self.capture_timeout_error(end_pc));
                            }
                            return self.engine.reg_read(RegisterARM64::X0);
                        }
                        if deadline.is_some_and(|dl| Instant::now() >= dl) {
                            return Err(self.capture_timeout_error(end_pc));
                        }
                        let mut ctx = capture_generic_context(&self.engine)?;
                        ctx.pc = end_pc;
                        let threads = &mut self.engine.get_data_mut().trampolines.threads;
                        if let Some(t) = threads.thread_mut(active_tid) {
                            t.saved_ctx = Some(ctx);
                            t.executed_slices += 1;
                        }
                        threads.push_ready(active_tid);
                    }
                    SchedStepResult::ExternalTimeout { pc: fault_pc } => {
                        if active_tid != MAIN_THREAD_TID
                            && deadline.is_none_or(|dl| Instant::now() < dl)
                            && self.max_instructions == 0
                        {
                            let mut ctx = capture_generic_context(&self.engine)?;
                            ctx.pc = fault_pc;
                            let threads = &mut self.engine.get_data_mut().trampolines.threads;
                            if let Some(t) = threads.thread_mut(active_tid) {
                                t.saved_ctx = Some(ctx);
                                t.executed_slices += 1;
                            }
                            threads.push_ready(active_tid);
                        } else {
                            return Err(self.capture_timeout_error(fault_pc));
                        }
                    }
                    SchedStepResult::Crash(err) => return Err(err),
                }

                switches += 1;
                if switches >= max_switches {
                    let fault_pc = self.engine.reg_read(RegisterARM64::PC).unwrap_or(cur_pc);
                    return Err(self.capture_timeout_error(fault_pc));
                }
                let Some(next_tid) = self.pick_next_runnable_thread(false) else {
                    let fault_pc = self.engine.reg_read(RegisterARM64::PC).unwrap_or(cur_pc);
                    return Err(self.capture_timeout_error(fault_pc));
                };
                active_tid = next_tid;
                cur_pc = self.switch_to_thread(next_tid)?;
            }
        })();

        let insn_count = self.finish_ext_insn_counter(counter).0;
        {
            let d = self.engine.get_data_mut();
            d.trampolines.threads.in_scheduler_loop = false;
            d.trampolines.threads.pending_yield = None;
            d.trampolines.threads.current_tid = MAIN_THREAD_TID;
            d.trampolines.errno_addr = self.cpu.errno_addr;
            d.vfs.tid = MAIN_THREAD_TID as u32;
            d.manual_stop = false;
            d.vfs.stop_requested = false;
        }
        let _ = self.swap_active_thread_tracer(MAIN_THREAD_TID);
        call_res.map(|x0| (x0, insn_count))
    }

    pub fn set_buffer_transfer_observer(
        &mut self,
        observer: Option<crate::os::vfs::BufferTransferObserver>,
    ) {
        self.vfs_mut().set_buffer_observer(observer);
    }

    pub fn add_search_path(&mut self, dir: impl AsRef<Path>) {
        self.linker.add_search_path(dir);
    }

    pub fn add_memory_library(&mut self, name: impl Into<String>, bytes: Vec<u8>) {
        self.linker.add_memory_library(name, bytes);
    }

    pub fn alloc_heap(&mut self, size: u64) -> EmuResult<u64> {
        self.engine.get_data_mut().mem.alloc_heap(size)
    }

    pub fn free_heap(&mut self, ptr: u64) -> bool {
        self.engine.get_data_mut().mem.free_heap(ptr)
    }

    /// 注册一个内置 HLE 跳板符号并返回其可调用地址（适用于无 ELF 重定位的裸代码片段测试与定制 Harness）
    pub fn register_hle_builtin(
        &mut self,
        name: &str,
        action: crate::loader::trampoline::HleBuiltin,
    ) -> EmuResult<u64> {
        let mut mem = std::mem::replace(
            &mut self.engine.get_data_mut().mem,
            MemoryManager::new(0, 0),
        );
        let mut trampolines = std::mem::take(&mut self.engine.get_data_mut().trampolines);
        let res = trampolines.register(&mut self.engine, &mut mem, name, action);
        self.engine.get_data_mut().mem = mem;
        self.engine.get_data_mut().trampolines = trampolines;
        res
    }

    fn collect_loaded_trace_modules(&self) -> Vec<crate::tracer::TraceModuleInfo> {
        self.linker
            .all_modules()
            .into_iter()
            .map(|m| crate::tracer::TraceModuleInfo {
                name: m.name,
                base: m.base_addr,
                size: m.image_size,
            })
            .collect()
    }

    /// 挂载指令级（及 `Full` 模式下的内存级）Trace Hook（仅 Unicorn 后端支持）
    pub fn attach_tracer(&mut self, begin: u64, end: u64) -> EmuResult<()> {
        self.attach_tracer_with_active(begin, end, true)
    }

    fn attach_tracer_with_active(
        &mut self,
        begin: u64,
        end: u64,
        initial_active: bool,
    ) -> EmuResult<()> {
        if !self.backend_kind().supports_trace() {
            return Err(EmuError::Backend(format!(
                "当前后端 `{}` 仅支持仿真模式，不支持 Trace 模式（Trace 仅支持 `unicorn` 后端）",
                self.backend_kind()
            )));
        }
        let mods = self.collect_loaded_trace_modules();
        let uc = self.engine.as_unicorn_mut().expect("Unicorn backend");
        {
            let handle = uc.get_handle();
            uc.get_data_mut().tracer.flush_pending_block(handle);
        }
        if !mods.is_empty() {
            let mut merged = uc.get_data().tracer.modules().to_vec();
            for m in mods {
                if !merged.iter().any(|e| e.base == m.base) {
                    merged.push(m);
                }
            }
            uc.get_data_mut().tracer.set_modules(merged);
        }
        for old_h in self.trace_code_hooks.drain(..) {
            let _ = uc.remove_hook(old_h);
        }
        let merged_filter_ranges = if begin == 0 && end == u64::MAX {
            crate::tracer::engine::merge_allow_ranges_for_unicorn(
                uc.get_data().tracer.filter().allow_ranges(),
            )
        } else {
            Vec::new()
        };
        let (hook_ranges, stored_ranges) = if !merged_filter_ranges.is_empty() {
            (merged_filter_ranges.clone(), merged_filter_ranges)
        } else if (begin == 0 && end == u64::MAX) || begin > end {
            (vec![(begin, end)], Vec::new())
        } else {
            (vec![(begin, end)], vec![(begin, end)])
        };
        let level = uc.get_data().tracer.level();
        let level_changed = self.trace_hook_level != Some(level);
        {
            let d = uc.get_data_mut();
            d.tracer
                .reset_hook_state_for_attach(initial_active, stored_ranges.clone());
            if let Some(pool) = d.thread_trace_pool.as_mut() {
                if !pool.is_detached() {
                    let filter_snapshot = d.tracer.filter().clone();
                    let mods_snapshot = d.tracer.modules().to_vec();
                    let rec_entry = d.tracer.record_entry_regs();
                    pool.sync_attach_config(
                        level,
                        &filter_snapshot,
                        &stored_ranges,
                        &mods_snapshot,
                        rec_entry,
                    );
                }
            }
        }
        let effective_hook_ranges = if level == TraceLevel::Fast {
            let block_ranges =
                crate::tracer::engine::widen_ranges_to_page_start_for_block_hook(&hook_ranges);
            for &(hb, he) in &block_ranges {
                let h = crate::tracer::engine::attach_block_hook_range_raw(uc, hb, he, |s| {
                    &mut s.tracer
                })?;
                self.trace_code_hooks.push(h);
            }
            uc.get_data_mut().fast_block_after_ttd_recorder = true;
            block_ranges
        } else {
            for &(hb, he) in &hook_ranges {
                let h = crate::tracer::engine::attach_code_hook_range_raw(uc, hb, he, |s| {
                    &mut s.tracer
                })?;
                self.trace_code_hooks.push(h);
            }
            uc.get_data_mut().fast_block_after_ttd_recorder = false;
            hook_ranges
        };
        self.trace_hook_base_range = Some((begin, end));
        self.trace_hook_filter_gen = uc.get_data().tracer.filter().generation();
        self.trace_hook_level = Some(level);
        for name in self.linker.load_order() {
            if let Some(m) = self.linker.get_module(name) {
                let _ = uc.ctl_remove_cache(m.base_addr, m.base_addr.saturating_add(m.image_size));
            }
        }
        for &(hb, he) in &effective_hook_ranges {
            if hb <= he && he.saturating_sub(hb) < 0x4000_0000 {
                let _ = uc.ctl_remove_cache(hb, he.saturating_add(1));
            }
        }
        if level == TraceLevel::Fast || level_changed {
            if let Ok(regions) = uc.mem_regions() {
                for r in regions {
                    if (r.perms & Prot::EXEC.0) != 0 {
                        let _ = uc.ctl_remove_cache(r.begin, r.end.saturating_add(1));
                    }
                }
            }
        }
        if level == TraceLevel::Full {
            if self.trace_mem_hook.is_none() {
                let mh = crate::tracer::engine::attach_mem_trace_hook_with_active(
                    uc,
                    0,
                    u64::MAX,
                    initial_active,
                    |s| &mut s.tracer,
                )?;
                self.trace_mem_hook = Some(mh);
            }
        } else if let Some(mh) = self.trace_mem_hook.take() {
            let _ = uc.remove_hook(mh);
        }
        Ok(())
    }

    /// 替换底层 Tracer（例如切换为双流 `memmap2` 落盘）并自动挂载 Hook（仅 Unicorn 后端支持）
    pub fn set_tracer(&mut self, tracer: BinaryTracer) -> EmuResult<()> {
        self.set_tracer_with_active(tracer, true)
    }

    /// 替换底层 Tracer、自动挂载 Hook 并设置初始录制开关状态（`initial_active = false` 表示以暂停态待命）
    pub fn set_tracer_with_active(
        &mut self,
        tracer: BinaryTracer,
        initial_active: bool,
    ) -> EmuResult<()> {
        if !self.backend_kind().supports_trace() {
            return Err(EmuError::Backend(format!(
                "当前后端 `{}` 仅支持仿真模式，不支持 Trace 模式（Trace 仅支持 `unicorn` 后端）",
                self.backend_kind()
            )));
        }
        // 先卸载并 finalize 旧 Tracer，防止重复挂载同一 mmap 文件时旧 Drop 截断新映射触发 SIGBUS
        self.detach_tracer()?;
        {
            let d = self.engine.get_data_mut();
            d.thread_trace_pool = None;
            d.tracer = tracer;
        }
        self.attach_tracer_with_active(0, u64::MAX, initial_active)
    }

    /// 启用每线程独立 `BinaryTracer` 录制模式（仅 Unicorn 后端支持）
    ///
    /// - 当前活跃线程（默认主线程 `current_tid()`）的 `BinaryTracer` 直接驻留在 `EmuState.tracer` 中，
    ///   所有 Unicorn 热路径 Hook 零额外间接或分支开销；
    /// - 后续由 `pthread_create` 派生并调度的每个工作线程在首次切入时自动分配独立 `BinaryTracer`，
    ///   继承相同的 `TraceLevel`、`TraceFilter`、共享 `TraceSwitch`、已加载模块表与输出模式；
    /// - 上下文切换时仅执行 O(1) 交换，保留各自独立的 `prev_regs[32]` 基线，彻底消除跨线程假寄存器增量。
    pub fn enable_per_thread_tracer(
        &mut self,
        mode: ThreadTraceMode,
        level: TraceLevel,
        filter: TraceFilter,
    ) -> EmuResult<()> {
        self.enable_per_thread_tracer_with_active(mode, level, filter, true)
    }

    /// 启用每线程独立 `BinaryTracer` 录制模式，并指定初始激活状态（`initial_active = false` 表示以暂停态待命）
    pub fn enable_per_thread_tracer_with_active(
        &mut self,
        mode: ThreadTraceMode,
        level: TraceLevel,
        filter: TraceFilter,
        initial_active: bool,
    ) -> EmuResult<()> {
        if !self.backend_kind().supports_trace() {
            return Err(EmuError::Backend(format!(
                "当前后端 `{}` 仅支持仿真模式，不支持 Trace 模式（Trace 仅支持 `unicorn` 后端）",
                self.backend_kind()
            )));
        }
        self.detach_tracer()?;
        self.engine.get_data_mut().thread_trace_pool = None;

        let mods = self.collect_loaded_trace_modules();
        let initial_tid = self.current_tid();
        let switch = TraceSwitch::new(false);
        let (pool, initial_tracer) =
            ThreadTracePool::new(mode, level, filter, switch, mods, initial_tid)?;

        {
            let d = self.engine.get_data_mut();
            d.tracer = initial_tracer;
            d.thread_trace_pool = Some(pool);
        }
        if let Err(err) = self.attach_tracer_with_active(0, u64::MAX, initial_active) {
            let _ = self.detach_tracer();
            self.engine.get_data_mut().thread_trace_pool = None;
            return Err(err);
        }
        Ok(())
    }

    /// 查询当前是否处于活跃的每线程独立 Trace 模式
    pub fn is_per_thread_tracing_enabled(&self) -> bool {
        self.engine
            .get_data()
            .thread_trace_pool
            .as_ref()
            .is_some_and(|p| !p.is_detached())
    }

    /// 卸载每线程 Trace、落盘截断全部线程文件并清空每线程池（恢复默认单 Tracer 状态）
    pub fn disable_per_thread_tracer(&mut self) -> EmuResult<()> {
        let res = self.detach_tracer();
        self.engine.get_data_mut().thread_trace_pool = None;
        res
    }

    /// 非破坏性刷新全部线程（活跃 + 池内）的 Trace 缓冲与 `threads.json` 清单，返回按 `tid` 升序排列的汇总列表
    pub fn flush_per_thread_tracers(&mut self) -> EmuResult<Vec<ThreadTraceSummary>> {
        self.flush_pending_fast_block();
        let mods = self.collect_loaded_trace_modules();
        let d = self.engine.get_data_mut();
        let Some(pool) = d.thread_trace_pool.as_mut() else {
            return Ok(Vec::new());
        };
        pool.flush_all(&mut d.tracer, &mods)
    }

    /// 返回每线程 Trace 模式中已记录过的全部线程 TID（按升序排列）
    pub fn per_thread_tids(&self) -> Vec<u64> {
        self.engine
            .get_data()
            .thread_trace_pool
            .as_ref()
            .map(ThreadTracePool::tids)
            .unwrap_or_default()
    }

    /// 按 `tid` 获取对应线程的只读 `BinaryTracer` 引用（支持活跃线程与池内挂起/已结束线程）
    pub fn per_thread_tracer(&self, tid: u64) -> Option<&BinaryTracer> {
        let d = self.engine.get_data();
        let pool = d.thread_trace_pool.as_ref()?;
        if tid == pool.active_tid() {
            Some(&d.tracer)
        } else {
            pool.get_inactive(tid)
        }
    }

    /// 直接打开指定线程 `tid` 的 `TraceReader`（同时支持 `InMemory` 零临时文件与 `Directory` 磁盘模式）
    pub fn open_thread_reader(&self, tid: u64) -> EmuResult<TraceReader> {
        let mods = self.collect_loaded_trace_modules();
        let d = self.engine.get_data();
        let pool = d
            .thread_trace_pool
            .as_ref()
            .ok_or_else(|| EmuError::Backend("当前未启用每线程独立 Trace 模式".to_string()))?;
        pool.open_reader(&d.tracer, tid, &mods)
    }

    /// 卸载每线程 Hook、落盘截断并取出所有线程的 `BinaryTracer`（按 `tid` 有序返回，同时退出每线程模式）
    pub fn take_per_thread_tracers(&mut self) -> BTreeMap<u64, BinaryTracer> {
        if self.engine.get_data().thread_trace_pool.is_none() {
            return BTreeMap::new();
        }
        let _ = self.detach_tracer();
        let d = self.engine.get_data_mut();
        let Some(pool) = d.thread_trace_pool.take() else {
            return BTreeMap::new();
        };
        let active_tracer = std::mem::replace(&mut d.tracer, BinaryTracer::new_in_memory(0));
        pool.into_map(active_tracer)
    }

    /// 启用或关闭 NEON/SIMD (`Q0..=Q31`) 与 `NZCV` 扩展追踪（默认关闭，零开销）
    ///
    /// 若当前处于每线程独立 Trace 模式，自动同步至池内全部线程。
    pub fn set_trace_simd(&mut self, enable: bool) {
        let d = self.engine.get_data_mut();
        if let Some(pool) = d.thread_trace_pool.as_mut() {
            pool.set_trace_simd(&mut d.tracer, enable);
        } else {
            d.tracer.set_trace_simd(enable);
        }
    }

    /// 查询当前 Tracer 是否启用 NEON/SIMD (`Q0..=Q31`) 与 `NZCV` 追踪
    pub fn trace_simd(&self) -> bool {
        let d = self.engine.get_data();
        if let Some(pool) = d.thread_trace_pool.as_ref() {
            pool.trace_simd()
        } else {
            d.tracer.trace_simd()
        }
    }

    /// 暂停当前 Trace 录制（保留已录数据与 Hook，可随时 `resume_tracing()` 继续）
    pub fn pause_tracing(&mut self) {
        self.flush_pending_fast_block();
        self.engine.get_data_mut().tracer.pause();
    }

    /// 恢复当前 Trace 录制（自动重置寄存器基线，不产生暂停期间假 delta）
    pub fn resume_tracing(&mut self) {
        self.flush_pending_fast_block();
        self.engine.get_data_mut().tracer.resume();
    }

    /// 显式设置当前 Trace 录制开关
    pub fn set_tracing_active(&mut self, active: bool) {
        self.flush_pending_fast_block();
        self.engine.get_data_mut().tracer.set_active(active);
    }

    /// 查询当前 Trace 是否处于录制开启状态
    pub fn is_tracing_active(&self) -> bool {
        self.engine.get_data().tracer.is_active()
    }

    /// 获取当前 Tracer 的无锁启停开关句柄（支持在回调或跨线程中实时开关录制）
    pub fn tracer_switch(&self) -> crate::tracer::TraceSwitch {
        self.engine.get_data().tracer.switch_handle()
    }

    /// 卸载 Trace Hook 并刷盘（若启用每线程模式则同步落盘截断全部线程并写出 `threads.json` 清单）
    pub fn detach_tracer(&mut self) -> EmuResult<()> {
        if let Some(uc) = self.engine.as_unicorn_mut() {
            let handle = uc.get_handle();
            uc.get_data_mut().tracer.flush_pending_block(handle);
            for h in self.trace_code_hooks.drain(..) {
                let _ = uc.remove_hook(h);
            }
            if let Some(mh) = self.trace_mem_hook.take() {
                let _ = uc.remove_hook(mh);
            }
        }
        self.trace_hook_base_range = None;
        self.trace_hook_filter_gen = 0;
        self.trace_hook_level = None;
        let mods = self.collect_loaded_trace_modules();
        let d = self.engine.get_data_mut();
        if let Some(pool) = d.thread_trace_pool.as_mut() {
            pool.finalize_all(&mut d.tracer, &mods)?;
            return Ok(());
        }
        let tracer = &mut d.tracer;
        if !mods.is_empty() {
            let mut merged = tracer.modules().to_vec();
            for m in mods {
                if !merged.iter().any(|e| e.base == m.base) {
                    merged.push(m);
                }
            }
            tracer.set_modules(merged);
        }
        tracer.set_active(false);
        tracer.finalize()
    }

    /// 捕获完整 CPU + 可写内存 + 模拟堆分配器 + JNI 引用表 + HLE 句柄表 + VFS FD 表快照（供批量回放或常驻重置）
    pub fn capture_snapshot(&self) -> EmuResult<EmuSnapshot> {
        let data = self.engine.get_data();
        let mut snap = EmuSnapshot::capture_full_with_trampolines(
            &self.engine,
            &data.mem,
            &data.jni,
            &data.trampolines,
            &data.vfs,
        )?;
        snap.set_native_hooks(self.native_hooks.capture_state());
        Ok(snap)
    }

    /// 完整回滚至指定快照状态（同步恢复 CPU、可写内存、堆指针/空闲链表、JNI 引用表、HLE 句柄表与 VFS FD 表）
    pub fn restore_snapshot(&mut self, snapshot: &EmuSnapshot) -> EmuResult<()> {
        if self.tt_recorder.is_some() {
            return Err(EmuError::Backend(
                "时间旅行录制进行中禁止调用 restore_snapshot".to_string(),
            ));
        }
        self.flush_pending_fast_block();
        let res = snapshot.restore_full_with_trampolines(&mut self.engine, |d| {
            (&mut d.mem, &mut d.jni, &mut d.trampolines, &mut d.vfs)
        });
        if res.is_ok() {
            let restored_tid = {
                let d = self.engine.get_data_mut();
                let tid = d.trampolines.threads.current_tid;
                d.vfs.tid = tid as u32;
                if let Some(t) = d.trampolines.threads.thread(tid) {
                    d.trampolines.errno_addr = t.errno_addr;
                }
                tid
            };
            let _ = self.swap_active_thread_tracer(restored_tid);
            self.native_hooks
                .rebind_after_restore(&mut self.engine, &self.linker)?;
            if let Some(hook_snap) = snapshot.native_hooks() {
                self.native_hooks
                    .restore_state(&mut self.engine, hook_snap)?;
            }
        }
        {
            let d = self.engine.get_data_mut();
            d.tracer.clear_pending_fast_block();
            d.invalidate_all_tracer_insn_caches();
            d.mark_all_tracers_regs_dirty();
        }
        res
    }

    /// 捕获完整可持久化磁带状态（稀疏 4KB 非零页 + 通用 ARM64 寄存器 + 全子系统元数据）
    pub(crate) fn capture_tape_state(&self) -> EmuResult<TapeFullState> {
        let regs = capture_generic_context(&self.engine)?;
        let data = self.engine.get_data();
        let vmas = data.mem.regions().cloned().collect();
        let mut nonzero_pages = BTreeMap::new();
        let mut page_buf = [0u8; 4096];
        for &page_addr in data.mem.mapped_pages() {
            self.engine.mem_read(page_addr, &mut page_buf)?;
            if !is_zero_page(&page_buf) {
                nonzero_pages.insert(page_addr, page_buf);
            }
        }
        Ok(TapeFullState {
            regs,
            cpu_layout: self.cpu,
            vmas,
            heap: data.mem.heap_ref().clone(),
            brk_cursor: data.mem.brk_cursor(),
            mmap_cursor: data.mem.mmap_cursor(),
            host_scratch: data.mem.host_scratch_ref().clone(),
            freeze_layout: data.mem.is_layout_frozen(),
            nonzero_pages,
            linker: self.linker.export_tape_state(),
            trampolines: data.trampolines.export_tape_state(),
            jni: data.jni.export_tape_state(),
            vfs: data.vfs.export_tape_state(),
        })
    }

    /// 将物化后的磁带检查点完整应用到当前模拟器实例（自动按目标后端重写 HLE/JNI/RET 跳板并刷清缓存）
    pub(crate) fn apply_tape_state(&mut self, state: TapeFullState) -> EmuResult<()> {
        // 先按旧 PC 刷新挂起 Fast 基本块（确保 `trace_slice` 跨越 `call_boundary` 前提交上一调用末尾 TB）
        self.flush_pending_fast_block();
        let target_vmas = state.vmas;
        let target_pages = state.nonzero_pages;
        let target_heap = state.heap;
        let brk_cursor = state.brk_cursor;
        let mmap_cursor = state.mmap_cursor;
        let target_host_scratch = state.host_scratch;
        let target_freeze_layout = state.freeze_layout;
        let regs = state.regs;
        let cpu_layout = state.cpu_layout;
        let linker_state = state.linker;
        let tramp_state = state.trampolines;
        let jni_state = state.jni;
        let vfs_state = state.vfs;

        // 1. 取出 EmuState 中需要与 self.engine 同时可变借用的子系统
        let (mut mem, mut trampolines, mut jni) = {
            let d = self.engine.get_data_mut();
            let mem = std::mem::replace(&mut d.mem, MemoryManager::new(0, 0));
            let trampolines = std::mem::take(&mut d.trampolines);
            let jni = std::mem::take(&mut d.jni);
            (mem, trampolines, jni)
        };

        // 2. 恢复全部 VMA、4KB 内存页镜像与堆分配器元数据
        let res = (|| -> EmuResult<()> {
            mem.restore_from_tape(
                &mut self.engine,
                &target_vmas,
                &target_pages,
                target_heap,
                brk_cursor,
                mmap_cursor,
                target_host_scratch,
                target_freeze_layout,
            )?;
            // 3. 跨后端跳板重写：RET_MAGIC + HLE 槽位 + JNI 槽位
            CpuContext::rewrite_ret_magic(&mut self.engine, &mem)?;
            trampolines.restore_tape_state_and_rewrite(&mut self.engine, &mem, tramp_state)?;
            jni.restore_tape_state_and_rewrite(&mut self.engine, &mem, jni_state)?;
            Ok(())
        })();

        // 4. 归还子系统；仅当上述步骤全部成功时才提交 VFS/Linker/CPU 状态，防止半失败状态撕裂
        {
            let d = self.engine.get_data_mut();
            d.mem = mem;
            d.trampolines = trampolines;
            d.jni = jni;
            if res.is_ok() {
                d.vfs.restore_tape_state(vfs_state);
                d.manual_stop = false;
            }
        }
        res?;

        self.linker.restore_tape_state(linker_state);
        self.native_hooks
            .rebind_after_restore(&mut self.engine, &self.linker)?;
        self.cpu = cpu_layout;
        self.engine
            .get_data_mut()
            .trampolines
            .threads
            .ensure_main_thread(
                self.cpu.stack_base,
                self.cpu.stack_top,
                self.cpu.tls_base,
                self.cpu.errno_addr,
            );
        self.last_crash = None;

        // 5. 刷清指令缓存 / JIT 翻译块缓存（Unicorn 按区间刷 TB；非 Unicorn 一次全局刷清含独占监视器）
        if self.engine.uses_svc_trampolines() {
            let _ = self.engine.flush_cache(0, 0);
        } else {
            for vma in &target_vmas {
                let _ = self.engine.flush_cache(vma.start, vma.end);
            }
        }

        // 6. 恢复完整通用 ARM64 寄存器（含 TPIDR_EL0 / NZCV / FPCR / FPSR / X0..X30 / Q0..Q31）
        restore_generic_context(&mut self.engine, &regs)?;
        let restored_tid = {
            let d = self.engine.get_data_mut();
            let tid = d.trampolines.threads.current_tid;
            d.vfs.tid = tid as u32;
            if let Some(t) = d.trampolines.threads.thread(tid) {
                d.trampolines.errno_addr = t.errno_addr;
            }
            tid
        };
        self.swap_active_thread_tracer(restored_tid)?;
        {
            let d = self.engine.get_data_mut();
            d.tracer.clear_pending_fast_block();
            d.invalidate_all_tracer_insn_caches();
            d.mark_all_tracers_regs_dirty();
        }
        Ok(())
    }

    /// 捕获纯内存 `.rtape` 运行快照磁带（不写临时文件）
    pub fn capture_tape(&self, label: impl Into<String>) -> EmuResult<Tape> {
        let state = self.capture_tape_state()?;
        let label_str = label.into();
        let mut meta = TapeMeta::new(
            0,
            if label_str.is_empty() {
                "base".to_string()
            } else {
                label_str
            },
            self.backend_kind().as_str(),
        );
        meta.insn_count = self.tracer().stats.recorded_insns;
        Ok(Tape::from_base(meta, state))
    }

    /// 创建并保存新的 `.rtape` 磁盘运行快照磁带（首个全量稀疏基线检查点）
    pub fn save_tape(
        &self,
        path: impl AsRef<Path>,
        label: impl Into<String>,
    ) -> EmuResult<TapeSummary> {
        let mut tape = self.capture_tape(label)?;
        tape.save_file(path)
    }

    /// 向已有 `.rtape` 磁带追加一个 4KB 增量脏页检查点（若文件不存在或为空文件则自动创建基线磁带）
    pub fn append_tape_checkpoint(
        &self,
        path: impl AsRef<Path>,
        label: impl Into<String>,
    ) -> EmuResult<TapeCheckpointInfo> {
        let path = path.as_ref();
        let state = self.capture_tape_state()?;
        let label_str = label.into();
        let has_existing_tape = std::fs::metadata(path)
            .map(|m| m.len() > 0)
            .unwrap_or(false);
        let mut tape = if has_existing_tape {
            Tape::load_file(path)?
        } else {
            let mut meta = TapeMeta::new(
                0,
                if label_str.is_empty() {
                    "base".to_string()
                } else {
                    label_str
                },
                self.backend_kind().as_str(),
            );
            meta.insn_count = self.tracer().stats.recorded_insns;
            let mut t = Tape::from_base(meta, state);
            let summary = t.save_file(path)?;
            return Ok(summary.checkpoints.into_iter().next().unwrap());
        };
        let next_idx = tape.len() as u32;
        let final_label = if label_str.is_empty() {
            format!("cp_{next_idx}")
        } else {
            label_str
        };
        let mut meta = TapeMeta::new(next_idx, final_label, self.backend_kind().as_str());
        meta.insn_count = self.tracer().stats.recorded_insns;
        tape.push_delta(meta, state)?;
        let summary = tape.save_file(path)?;
        Ok(summary.checkpoints.into_iter().last().unwrap())
    }

    /// 将当前模拟器实例快进或倒带到内存磁带 `tape` 中的指定检查点（支持序号、书签名或 Latest）
    pub fn seek_tape(
        &mut self,
        tape: &Tape,
        selector: &TapeSelector,
    ) -> EmuResult<TapeCheckpointInfo> {
        if self.tt_recorder.is_some() {
            return Err(EmuError::Backend(
                "时间旅行录制进行中禁止调用 seek_tape".to_string(),
            ));
        }
        let (info, state) = tape.materialize(selector)?;
        self.apply_tape_state(state)?;
        Ok(info)
    }

    /// 从磁盘 `.rtape` 文件快进或倒带当前模拟器实例到指定检查点
    pub fn seek_tape_file(
        &mut self,
        path: impl AsRef<Path>,
        selector: &TapeSelector,
    ) -> EmuResult<TapeCheckpointInfo> {
        if self.tt_recorder.is_some() {
            return Err(EmuError::Backend(
                "时间旅行录制进行中禁止调用 seek_tape_file".to_string(),
            ));
        }
        let tape = Tape::load_file(path)?;
        self.seek_tape(&tape, selector)
    }

    /// 从磁盘 `.rtape` 磁带直接拉起一个新模拟器实例（支持跨后端无缝接力，默认恢复最新检查点）
    pub fn from_tape(
        path: impl AsRef<Path>,
        backend: BackendKind,
    ) -> EmuResult<(Self, TapeCheckpointInfo)> {
        Self::from_tape_with_builder(
            path,
            &TapeSelector::Latest,
            AndroidEmulatorBuilder::new().backend(backend),
        )
    }

    /// 使用自定义 Builder（可指定目标后端、`JniHandler` 等）从 `.rtape` 指定检查点拉起新实例
    pub fn from_tape_with_builder(
        path: impl AsRef<Path>,
        selector: &TapeSelector,
        builder: AndroidEmulatorBuilder,
    ) -> EmuResult<(Self, TapeCheckpointInfo)> {
        let tape = Tape::load_file(path)?;
        Self::from_loaded_tape_with_builder(&tape, selector, builder)
    }

    /// 从已加载到内存的 `Tape` 指定检查点拉起新实例（避免重复磁盘解析）
    pub fn from_loaded_tape_with_builder(
        tape: &Tape,
        selector: &TapeSelector,
        builder: AndroidEmulatorBuilder,
    ) -> EmuResult<(Self, TapeCheckpointInfo)> {
        let (info, state) = tape.materialize(selector)?;
        let mut emu = builder.build()?;
        emu.apply_tape_state(state)?;
        Ok((emu, info))
    }

    pub(crate) fn cpu_layout(&self) -> &CpuContext {
        &self.cpu
    }

    /// 开启二期时间旅行确定性录制（仅 Unicorn 后端支持；自动在首条指令捕获 BASE、周期打增量关键帧并记录外部时钟/JNI/宿主文件事件）
    pub fn start_time_travel_record(
        &mut self,
        config: crate::timetravel::RecordConfig,
    ) -> EmuResult<()> {
        if self.tt_recorder.is_some() {
            return Err(EmuError::Backend(
                "当前模拟器已在时间旅行录制中，请先调用 stop_time_travel_record 完成落盘"
                    .to_string(),
            ));
        }
        let rec = crate::timetravel::ActiveTimeTravelRecorder::start(self, config)?;
        self.tt_recorder = Some(rec);
        Ok(())
    }

    /// 在活跃时间旅行录制会话中打一个命名书签，返回当前指令计数
    pub fn record_bookmark(&self, label: impl Into<String>) -> EmuResult<u64> {
        let rec = self
            .tt_recorder
            .as_ref()
            .ok_or_else(|| EmuError::Backend("当前未处于时间旅行录制状态".to_string()))?;
        Ok(rec.bookmark(label))
    }

    /// 查询当前是否处于时间旅行录制中
    pub fn is_time_travel_recording(&self) -> bool {
        self.tt_recorder.is_some()
    }

    /// 查询当前时间旅行录制已累计记录的指令数
    pub fn recorded_insns(&self) -> u64 {
        self.tt_recorder
            .as_ref()
            .map(crate::timetravel::ActiveTimeTravelRecorder::recorded_insns)
            .unwrap_or(0)
    }

    /// 结束时间旅行录制并将完整 `.rtape`（含周期增量关键帧与 `CHUNK_EVENT_LOG`）写入磁盘
    pub fn stop_time_travel_record(&mut self, path: impl AsRef<Path>) -> EmuResult<TapeSummary> {
        let rec = self
            .tt_recorder
            .take()
            .ok_or_else(|| EmuError::Backend("当前未处于时间旅行录制状态".to_string()))?;
        rec.refresh_linker(&self.linker.export_tape_state());
        rec.finish(self, path)
    }

    /// 便捷创建 `jstring`
    pub fn new_jstring(&mut self, s: impl Into<String>) -> JObjectRef {
        self.engine.get_data_mut().jni.objects.add_string(s)
    }

    /// 便捷读取 `jstring` 内容
    pub fn read_jstring(&self, r: JObjectRef) -> Option<&str> {
        self.engine.get_data().jni.objects.get_string(r)
    }

    /// 便捷创建 `jbyteArray`
    pub fn new_jbyte_array(&mut self, bytes: impl Into<Vec<u8>>) -> JObjectRef {
        self.engine.get_data_mut().jni.objects.add_byte_array(bytes)
    }

    pub fn jni(&self) -> &JniVm {
        &self.engine.get_data().jni
    }

    pub fn jni_mut(&mut self) -> &mut JniVm {
        &mut self.engine.get_data_mut().jni
    }

    pub fn vfs(&self) -> &VirtualFs {
        &self.engine.get_data().vfs
    }

    pub fn vfs_mut(&mut self) -> &mut VirtualFs {
        &mut self.engine.get_data_mut().vfs
    }

    /// 设置虚拟时钟基准（Unix 纳秒），自动关闭 `use_real_clock`
    pub fn set_time_nanos(&mut self, unix_ns: u64) {
        self.vfs_mut().set_clock_nanos(unix_ns);
    }

    /// 设置虚拟时钟基准（Unix 毫秒），自动关闭 `use_real_clock`
    pub fn set_time_millis(&mut self, unix_ms: u64) {
        self.vfs_mut().set_clock_millis(unix_ms);
    }

    /// 设置虚拟时钟基准（Unix 秒），自动关闭 `use_real_clock`
    pub fn set_time_secs(&mut self, unix_secs: u64) {
        self.vfs_mut().set_clock_secs(unix_secs);
    }

    /// 按 `(secs, nanos)` 精确设置虚拟时钟基准（无浮点精度损失）
    pub fn set_time_spec(&mut self, secs: u64, nanos: u32) {
        self.vfs_mut().set_clock_timespec(secs, nanos);
    }

    /// 设置确定性虚拟时钟每次读取的纳秒步进（`0` = 冻结精确纳秒，`1` = +1ns，默认 `1_000_000`）
    pub fn set_clock_step_nanos(&mut self, step_ns: u64) {
        self.vfs_mut().set_clock_step_nanos(step_ns);
    }

    /// 单独设置虚拟开机时间戳（纳秒）
    pub fn set_boot_time_nanos(&mut self, boot_ns: u64) {
        self.vfs_mut().set_boot_clock_nanos(boot_ns);
    }

    /// 设置 `CLOCK_REALTIME` 相对单调时钟的有符号纳秒偏移
    pub fn set_realtime_offset_nanos(&mut self, offset_ns: i64) {
        self.vfs_mut().set_realtime_offset_nanos(offset_ns);
    }

    /// 切换是否使用宿主机真实纳秒时钟
    pub fn set_use_real_clock(&mut self, enabled: bool) {
        self.vfs_mut().set_use_real_clock(enabled);
    }

    /// 将虚拟时钟向前推进精确 `delta_ns` 纳秒，返回推进后的当前时间戳（纳秒）
    pub fn advance_time_nanos(&mut self, delta_ns: u64) -> u64 {
        self.vfs_mut().advance_clock_nanos(delta_ns)
    }

    /// 非破坏性查看当前虚拟/真实时间戳（纳秒）
    pub fn time_nanos(&self) -> u64 {
        self.vfs().clock_nanos()
    }

    /// 统一应用设备画像，同步更新 VFS（系统属性、`/proc/*`、`uname`）与 JNI（`android/os/Build`）
    pub fn apply_device_profile(&mut self, profile: DeviceProfile) {
        let data = self.engine.get_data_mut();
        data.vfs.apply_device_profile(profile.clone());
        data.jni.set_device_profile(profile);
        data.trampolines.clear_transient_caches();
    }

    /// 获取缺环境自动诊断器（共享引用，可动态开启/关闭/导出补环境脚本）
    pub fn diag(&self) -> &EnvDiag {
        self.engine.get_data().vfs.diag()
    }

    /// 从磁盘加载单个 `.dex` 文件（或 `.apk`/`.zip` 内全部 `classes*.dex`）到轻量元数据索引并挂载到 VFS，返回解析出的类数量
    pub fn load_dex(&mut self, path: impl AsRef<Path>) -> EmuResult<usize> {
        let path_ref = path.as_ref();
        let bytes = std::fs::read(path_ref)?;
        let is_zip = bytes.starts_with(b"PK\x03\x04")
            || bytes.starts_with(b"PK\x05\x06")
            || path_ref
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("apk") || e.eq_ignore_ascii_case("zip"));
        if is_zip {
            #[cfg(feature = "apk")]
            {
                let entries = crate::loader::extract_dex_entries_from_apk_bytes(&bytes)?;
                if entries.is_empty() {
                    return Err(EmuError::Backend(format!(
                        "APK/ZIP 中未找到任何 classes*.dex: {}",
                        path_ref.display()
                    )));
                }
                let mut total = 0usize;
                for (dex_name, dex_bytes) in entries {
                    total += self.load_dex_bytes(&dex_name, &dex_bytes)?;
                }
                return Ok(total);
            }
            #[cfg(not(feature = "apk"))]
            {
                return Err(EmuError::Backend(format!(
                    "当前构建未启用 apk 特性，无法直接从 APK/ZIP 解压 classes*.dex: {}",
                    path_ref.display()
                )));
            }
        }
        let name = path_ref
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "classes.dex".to_string());
        self.load_dex_bytes(&name, &bytes)
    }

    /// 从字节流加载 `.dex` 到轻量元数据索引并挂载到 VFS，返回解析出的类数量
    pub fn load_dex_bytes(&mut self, name: &str, bytes: &[u8]) -> EmuResult<usize> {
        let data = self.engine.get_data_mut();
        let pkg = data.vfs.package_name.clone();
        data.vfs
            .add_overlay_file(format!("/data/app/{pkg}/{name}"), bytes.to_vec());
        data.jni.dex_index.add_dex_bytes(bytes)
    }

    /// 一键加载 Android APK
    #[cfg(feature = "apk")]
    pub fn load_apk(&mut self, path: impl AsRef<Path>) -> EmuResult<ApkPackage> {
        let apk = ApkPackage::from_path(path)?;
        self.install_apk(&apk);
        Ok(apk)
    }

    /// 从已解析的 `ApkPackage` 注入运行环境（包名、内存 `.so` 库、VFS `assets/`、`classes*.dex` 与 `base.apk`）
    #[cfg(feature = "apk")]
    pub fn install_apk(&mut self, apk: &ApkPackage) {
        let pkg_name = apk
            .package_name
            .clone()
            .unwrap_or_else(|| self.engine.get_data().vfs.package_name.clone());
        {
            let data = self.engine.get_data_mut();
            data.vfs.package_name = pkg_name.clone();
            data.vfs.add_overlay_file(
                format!("/data/app/{pkg_name}/base.apk"),
                apk.raw_apk.clone(),
            );
            for (rel, bytes) in &apk.assets {
                data.vfs
                    .add_overlay_file(format!("/assets/{rel}"), bytes.clone());
                data.vfs
                    .add_overlay_file(format!("/data/app/{pkg_name}/assets/{rel}"), bytes.clone());
            }
            for (dex_name, dex_bytes) in &apk.dex_files {
                data.vfs.add_overlay_file(
                    format!("/data/app/{pkg_name}/{dex_name}"),
                    dex_bytes.clone(),
                );
                if let Err(e) = data.jni.dex_index.add_dex_bytes(dex_bytes) {
                    tracing::warn!(target: "runidbg::dex", "解析 APK 内 {dex_name} 失败（已跳过）: {e}");
                }
            }
            if let Some(cert) = &apk.signature_cert {
                data.vfs.add_overlay_file(
                    format!("/data/app/{pkg_name}/META-INF/CERT.RSA"),
                    cert.clone(),
                );
            }
        }
        for (lib_name, bytes) in &apk.native_libs {
            self.linker
                .add_memory_library(lib_name.clone(), bytes.clone());
        }
    }

    /// 加载先前通过 `load_apk` 注册到内存中的 `lib/arm64-v8a/<lib_name>`
    #[cfg(feature = "apk")]
    pub fn load_apk_library(&mut self, lib_name: &str) -> EmuResult<LoadedModule> {
        self.load_apk_library_with_init(lib_name, true)
    }

    pub fn load_apk_library_with_init(
        &mut self,
        lib_name: &str,
        run_init_array: bool,
    ) -> EmuResult<LoadedModule> {
        let bytes = self
            .linker
            .get_memory_library(lib_name)
            .ok_or_else(|| EmuError::InvalidElf(format!("APK 中未找到 arm64-v8a 库: {lib_name}")))?
            .to_vec();
        self.load_library_bytes(lib_name, &bytes, run_init_array)
    }

    pub fn tracer(&self) -> &BinaryTracer {
        &self.engine.get_data().tracer
    }

    pub fn tracer_mut(&mut self) -> &mut BinaryTracer {
        &mut self.engine.get_data_mut().tracer
    }

    /// 返回当前使用的底层 CPU 执行后端类型
    pub fn backend_kind(&self) -> BackendKind {
        self.engine.kind()
    }

    /// 获取跨后端统一的 `CpuEngine` 只读引用（实现 `CpuBackend + BackendWithData<EmuState>`）
    pub fn cpu(&self) -> &CpuEngine<EmuState> {
        &self.engine
    }

    /// 获取跨后端统一的 `CpuEngine` 可变引用（实现 `CpuBackend + BackendWithData<EmuState>`）
    pub fn cpu_mut(&mut self) -> &mut CpuEngine<EmuState> {
        &mut self.engine
    }

    /// 若当前为 Unicorn 后端，返回底层 `Unicorn` 引用；否则返回 `None`
    pub fn try_uc(&self) -> Option<&Unicorn<'static, EmuState>> {
        self.engine.as_unicorn()
    }

    /// 若当前为 Unicorn 后端，返回底层 `Unicorn` 可变引用；否则返回 `None`
    pub fn try_uc_mut(&mut self) -> Option<&mut Unicorn<'static, EmuState>> {
        self.engine.as_unicorn_mut()
    }

    /// 获取底层 `Unicorn` 只读引用（仅 Unicorn 后端可用；非 Unicorn 后端请改用 `cpu()` / `try_uc()`）
    pub fn uc(&self) -> &Unicorn<'static, EmuState> {
        self.engine.as_unicorn().unwrap_or_else(|| {
            panic!(
                "当前后端 `{}` 不是 Unicorn，请改用 `emu.cpu()` 或 `emu.try_uc()`",
                self.engine.kind()
            )
        })
    }

    /// 获取底层 `Unicorn` 可变引用（仅 Unicorn 后端可用；非 Unicorn 后端请改用 `cpu_mut()` / `try_uc_mut()`）
    pub fn uc_mut(&mut self) -> &mut Unicorn<'static, EmuState> {
        let kind = self.engine.kind();
        self.engine.as_unicorn_mut().unwrap_or_else(|| {
            panic!("当前后端 `{kind}` 不是 Unicorn，请改用 `emu.cpu_mut()` 或 `emu.try_uc_mut()`")
        })
    }

    pub fn linker(&self) -> &DynamicLinker {
        &self.linker
    }

    pub fn dynamic_captures(&self) -> &[DynamicLibraryCapture] {
        self.linker.dynamic_captures()
    }

    pub fn add_native_hook(&mut self, spec: NativeHookSpec) -> EmuResult<u64> {
        self.native_hooks
            .add_hook(&mut self.engine, &self.linker, spec)
    }

    pub fn remove_native_hook(&mut self, id: u64) -> bool {
        self.native_hooks.remove_hook(&mut self.engine, id)
    }

    pub fn clear_native_hooks(&mut self) {
        self.native_hooks.clear(&mut self.engine);
    }

    pub fn list_native_hooks(&self) -> Vec<NativeHookInfo> {
        self.native_hooks.list()
    }

    pub fn native_hook_hits(&self, id: u64) -> Option<u64> {
        self.native_hooks.hook_hits(id)
    }

    pub fn capture_native_hook_state(&self) -> NativeHookStateSnapshot {
        self.native_hooks.capture_state()
    }

    pub fn restore_native_hook_state(&mut self, snap: &NativeHookStateSnapshot) -> EmuResult<()> {
        self.native_hooks.restore_state(&mut self.engine, snap)
    }

    fn handle_pending_dlopen(&mut self, req: PendingDlopen) -> EmuResult<u64> {
        const DL_HANDLE_MAIN: u64 = 0xD100_0000;
        const DL_HANDLE_SYS: u64 = 0xD1FF_0001;

        self.sync_dirty_mmap_backings();

        let base = req
            .raw_path
            .rsplit('/')
            .next()
            .unwrap_or(&req.raw_path)
            .to_string();

        let resolved: Option<(String, Vec<u8>)> = if req.ext_fd >= 0 {
            self.engine
                .get_data()
                .vfs
                .read_fd_bytes(req.ext_fd, req.ext_offset.max(0) as usize)
        } else {
            let vfs_hit = self
                .engine
                .get_data_mut()
                .vfs
                .read_file_bytes_with_name(&req.raw_path);
            if vfs_hit.is_some() {
                vfs_hit
            } else if let Some(mem_bytes) = self.linker.get_memory_library(&base) {
                Some((base.clone(), mem_bytes.to_vec()))
            } else if let Some(path) = self.linker.find_in_search_paths(&base) {
                std::fs::read(&path)
                    .ok()
                    .map(|b| (path.to_string_lossy().into_owned(), b))
            } else {
                None
            }
        };

        let Some((source_path, bytes)) = resolved else {
            let is_sys_stub = req.ext_fd < 0
                && matches!(
                    base.as_str(),
                    "libc.so"
                        | "libm.so"
                        | "libdl.so"
                        | "liblog.so"
                        | "libz.so"
                        | "libandroid.so"
                        | "libc++.so"
                        | "libc++_shared.so"
                        | "libstdc++.so"
                        | "libnativewindow.so"
                        | "libEGL.so"
                        | "libGLESv2.so"
                        | "libGLESv3.so"
                        | "libGLESv1_CM.so"
                );
            let handle = if is_sys_stub {
                self.engine.get_data_mut().trampolines.set_last_dlerror(None);
                DL_HANDLE_SYS
            } else {
                self.engine
                    .get_data_mut()
                    .trampolines
                    .set_last_dlerror(Some(format!("library \"{}\" not found", req.raw_path)));
                0
            };
            self.engine.reg_write(RegisterARM64::X0, handle)?;
            return Ok(req.lr);
        };

        let prepared = crate::loader::elf::prepare_elf_bytes(&bytes);
        let soname = goblin::elf::Elf::parse(&prepared)
            .ok()
            .and_then(|e| e.soname.map(str::to_owned))
            .filter(|s| !s.is_empty());

        let mod_name = if req.ext_fd >= 0 || req.raw_path.starts_with("/proc/") || req.raw_path.is_empty() {
            soname.unwrap_or_else(|| {
                let cleaned = source_path.trim_start_matches('/');
                if cleaned.is_empty() {
                    format!("dlopen_mem_{}", self.linker.load_order().len())
                } else {
                    cleaned.to_string()
                }
            })
        } else if !base.is_empty() {
            base.clone()
        } else {
            soname.unwrap_or_else(|| req.raw_path.clone())
        };

        if let Some(existing) = self.linker.get_module(&mod_name).cloned() {
            let tramp = &mut self.engine.get_data_mut().trampolines;
            let idx = tramp.module_index_by_name(&existing.name);
            if let Some(i) = idx {
                tramp.add_module_alias(i, req.raw_path);
                tramp.add_module_alias(i, source_path);
                tramp.set_last_dlerror(None);
                self.engine
                    .reg_write(RegisterARM64::X0, DL_HANDLE_MAIN + 1 + (i as u64))?;
            } else {
                tramp.set_last_dlerror(Some(format!("module `{}` missing in table", existing.name)));
                self.engine.reg_write(RegisterARM64::X0, 0)?;
            }
            return Ok(req.lr);
        }

        let prev_loaded = self.linker.load_order().len();
        let mut mem = std::mem::replace(
            &mut self.engine.get_data_mut().mem,
            MemoryManager::new(0, 0),
        );
        let mut trampolines = std::mem::take(&mut self.engine.get_data_mut().trampolines);
        let load_res = self.linker.load_bytes(
            &mut self.engine,
            &mut mem,
            &self.cpu,
            &mut trampolines,
            &bytes,
            mod_name.clone(),
            false,
            false,
        );
        {
            let d = self.engine.get_data_mut();
            d.mem = mem;
            d.trampolines = trampolines;
            d.invalidate_all_tracer_insn_caches();
        }
        let loaded_mod = match load_res {
            Ok(m) => m,
            Err(err) => {
                self.engine
                    .get_data_mut()
                    .trampolines
                    .set_last_dlerror(Some(err.to_string()));
                self.engine.reg_write(RegisterARM64::X0, 0)?;
                return Ok(req.lr);
            }
        };

        let mut init_fns = Vec::new();
        let mut cache_ranges = Vec::new();
        {
            let new_mods: Vec<LoadedModule> = self.linker.load_order()[prev_loaded..]
                .iter()
                .filter_map(|m| self.linker.get_module(m).cloned())
                .collect();
            for m in &new_mods {
                let mut aliases = Vec::new();
                if m.name == loaded_mod.name {
                    if !req.raw_path.is_empty() && req.raw_path != m.name {
                        aliases.push(req.raw_path.clone());
                    }
                    if !source_path.is_empty()
                        && source_path != m.name
                        && !aliases.contains(&source_path)
                    {
                        aliases.push(source_path.clone());
                    }
                }
                self.engine
                    .get_data_mut()
                    .trampolines
                    .register_loaded_module(crate::loader::trampoline::DlModuleEntry {
                        name: m.name.clone(),
                        aliases,
                        base_addr: m.base_addr,
                        image_size: m.image_size,
                        phdr_addr: m.phdr_addr,
                        phnum: m.phnum,
                        symbols: m.symbols.clone(),
                    });
                cache_ranges.push((m.base_addr, m.base_addr.saturating_add(m.image_size)));
                init_fns.extend(m.init_array.iter().copied().filter(|&a| a != 0));
            }
        }
        self.linker.record_dynamic_capture(DynamicLibraryCapture {
            name: loaded_mod.name.clone(),
            path: source_path,
            base_addr: loaded_mod.base_addr,
            image_size: loaded_mod.image_size,
            bytes,
        });
        for (start, end) in cache_ranges {
            let _ = self.engine.flush_cache(start, end);
        }
        self.native_hooks
            .resolve_pending_for_linker(&mut self.engine, &self.linker)?;

        for init_fn in init_fns {
            let _ = self.call_address(init_fn, &[]);
        }

        let handle = {
            let tramp = &mut self.engine.get_data_mut().trampolines;
            tramp.set_last_dlerror(None);
            tramp
                .module_index_by_name(&loaded_mod.name)
                .map(|i| DL_HANDLE_MAIN + 1 + (i as u64))
                .unwrap_or(0)
        };
        self.engine.reg_write(RegisterARM64::X0, handle)?;
        Ok(req.lr)
    }

    pub fn sync_dirty_mmap_backings(&mut self) {
        let slices = crate::loader::trampoline::hle_dl_vfs::collect_shared_backings_all(
            &self.engine.get_data().trampolines.mmap_backings,
        );
        if slices.is_empty() {
            return;
        }
        let writes = crate::loader::trampoline::hle_dl_vfs::read_mmap_slices(&mut self.engine, slices);
        let vfs = &mut self.engine.get_data_mut().vfs;
        for (path, off, buf) in writes {
            vfs.write_at_path(&path, off, &buf);
        }
    }
}

impl Drop for AndroidEmulator {
    fn drop(&mut self) {
        if self.is_per_thread_tracing_enabled() {
            let _ = self.detach_tracer();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_call_address_ext_reentrant_preserves_outer_context() {
        let mut emu = AndroidEmulator::builder().build().unwrap();
        let code_base = 0x4510_0000u64;
        emu.uc_mut()
            .mem_map(code_base, PAGE_SIZE, Prot::READ | Prot::EXEC)
            .unwrap();
        let insns: [u32; 5] = [
            0x9E66_0029, // fmov x9, d1
            0xF940_03EA, // ldr x10, [sp, #0]
            0x8B09_0000, // add x0, x0, x9
            0x8B0A_0000, // add x0, x0, x10
            0xD65F_03C0, // ret
        ];
        let mut bytes = Vec::new();
        for insn in insns {
            bytes.extend_from_slice(&insn.to_le_bytes());
        }
        emu.cpu_mut().mem_write(code_base, &bytes).unwrap();
        let outer_sp = emu.cpu().reg_read(RegisterARM64::SP).unwrap();
        emu.cpu_mut().reg_write(RegisterARM64::X0, 0xDEAD).unwrap();
        emu.cpu_mut().reg_write_q(1, 0xBEEFu128).unwrap();
        emu.engine
            .get_data_mut()
            .trampolines
            .threads
            .in_scheduler_loop = true;

        let (rx0, rinsns) = emu
            .call_address_ext(code_base, &[10], &[0, 20], &30u64.to_le_bytes())
            .unwrap();
        assert_eq!(rx0, 60);
        assert!(rinsns >= 5);
        assert_eq!(emu.cpu().reg_read(RegisterARM64::X0).unwrap(), 0xDEAD);
        assert_eq!(emu.cpu().reg_read_q(1).unwrap(), 0xBEEF);
        assert_eq!(emu.cpu().reg_read(RegisterARM64::SP).unwrap(), outer_sp);

        emu.engine
            .get_data_mut()
            .trampolines
            .threads
            .in_scheduler_loop = false;
    }
}
