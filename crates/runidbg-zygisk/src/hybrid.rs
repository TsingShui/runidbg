//! 进程内混合执行核心引擎：1:1 零拷贝 Unicorn + 原生逃逸外层循环 + 线程本地重入池 + 自动 HLE Trace
//!
//! 关键工程不变量：
//! 1. **两阶段 Hook 提交**：安装前先注册 Shadow Page 与 `HookEntry` 再写补丁，卸载前先置 `disabled` 再还原字节，杜绝竞态；
//! 2. **独立 1:1 模拟栈 + `PROT_NONE` Guard Page + 独立 1:1 ShadowCallStack (`X18`)**：
//!    彻底隔离模拟栈与宿主 `SavedNativeContext`/Rust 栈，并隔离 Android 15 `-fsanitize=shadow-call-stack` 的 `X18`；
//! 3. **Unicorn 2.x `TCR_EL1.TBI0|TBI1` + 规范去标签页映射 + `Arc` Shadow Page 防 UAF**：
//!    原生兼容 Android 11+ Scudo 指针标签，并在每次 `EngineLease` 释放时清理非栈映射防止悬垂指针；
//! 4. **无损录制上限与安全回退**：`max_insns` 仅作为 Trace 录制上限（到达后停录并继续把函数跑完至 `RET`），
//!    若在产生副作用前发生错误/Panic 则无损尾跳回 `fallback_addr`；
//! 5. **精确 `SVC #0` PC 对齐**：Unicorn `add_intr_hook(intno == 2)` 触发时 `PC` 已前进至 `svc_pc + 4`，
//!    直接透传 `caller_pc = next_pc - 4` 并从 `next_pc` 恢复，绝不跳过 `svc #0` 后的 `ret`。

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::ffi::{c_void, CStr};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use runidbg_arm64_emu_tracer::tracer::{
    attach_code_hook, attach_mem_trace_hook, BinaryTracer, ExtKind, HleOpEvent, TraceArchiveInfo,
    TraceArchivePackOptions, TraceLevel, MAX_HLE_MEM_WRITE_PAYLOAD_BYTES,
};
use unicorn_engine::unicorn_const::{uc_error, Arch, HookType, MemType, Mode, Prot};
use unicorn_engine::{Arm64CpuModel, RegisterARM64, UcHookId, Unicorn};

use crate::config::{ErrorFallbackPolicy, HookFilterSpec, HybridConfig, TraceBackend};
use crate::inline_hook::InlineHookManager;
use crate::mem_map::{
    invalidate_host_region_cache, os_page_size, query_host_region, query_host_region_uncached,
    untag_tbi, MemoryRouter, PageMapDecision, UC_PAGE_SIZE,
};
use crate::trampoline::{
    emulation_return_sentinel_addr, runidbg_native_escape_call, runidbg_with_return_sentinel,
    NativeCallFrame, ReturnSentinelAnchor, SavedNativeContext,
};

/// 获取可执行模拟返回哨兵地址（正常模拟在到达前停机；若目标通过信号处理器 `siglongjmp`
/// 等非局部控制流切至真机执行并最终 `RET` 至此，由着陆桩捕获返回值并无损恢复宿主调用栈！）
#[inline]
pub fn emulation_return_sentinel() -> u64 {
    emulation_return_sentinel_addr()
}
/// `CPACR_EL1` FPEN[21:20] = 0b11，启用 ARM64 FP/NEON/SIMD 指令
const CPACR_EL1_FPEN_ALL: u64 = 0x3 << 20;
/// 每个池化引擎的独立 1:1 模拟栈大小（256 KiB）
const EMU_STACK_SIZE: usize = 256 * 1024;
/// 每个池化引擎的独立 1:1 Android ShadowCallStack (`X18`) 缓冲大小（16 KiB）
const EMU_SCS_SIZE: usize = 16 * 1024;
/// 入口拷贝到模拟栈顶的最大栈参数窗口（256 字节）
pub(crate) const INCOMING_STACK_ARG_WINDOW: usize = 256;
/// `max_insns == 0` 时的默认内存态 Trace 缓冲容量
const DEFAULT_UNLIMITED_TRACE_CAPACITY: usize = 500_000;
/// 连续零进展逃逸上限（防止 `LR` 损坏导致无限逃逸死循环）
const MAX_ZERO_PROGRESS_ESCAPES: u32 = 64;
/// 符号缓存最大条目数
pub(crate) const MAX_SYMBOL_CACHE_ENTRIES: usize = 2048;

const GPR_REGS: [RegisterARM64; 31] = [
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
];

const Q_REGS: [RegisterARM64; 32] = [
    RegisterARM64::Q0,
    RegisterARM64::Q1,
    RegisterARM64::Q2,
    RegisterARM64::Q3,
    RegisterARM64::Q4,
    RegisterARM64::Q5,
    RegisterARM64::Q6,
    RegisterARM64::Q7,
    RegisterARM64::Q8,
    RegisterARM64::Q9,
    RegisterARM64::Q10,
    RegisterARM64::Q11,
    RegisterARM64::Q12,
    RegisterARM64::Q13,
    RegisterARM64::Q14,
    RegisterARM64::Q15,
    RegisterARM64::Q16,
    RegisterARM64::Q17,
    RegisterARM64::Q18,
    RegisterARM64::Q19,
    RegisterARM64::Q20,
    RegisterARM64::Q21,
    RegisterARM64::Q22,
    RegisterARM64::Q23,
    RegisterARM64::Q24,
    RegisterARM64::Q25,
    RegisterARM64::Q26,
    RegisterARM64::Q27,
    RegisterARM64::Q28,
    RegisterARM64::Q29,
    RegisterARM64::Q30,
    RegisterARM64::Q31,
];

/// `.rtrace` 落盘元数据状态分类（区分正常完成、非局部原生返回与真实执行错误）
#[derive(Debug, Clone, Copy)]
pub(crate) enum TraceFlushStatus<'a> {
    Ok,
    NonlocalNativeReturn,
    Error(&'a str),
}

/// 单次模拟调用产出的 `.rtrace` 事件
#[derive(Debug, Clone)]
pub struct TraceOutputEvent {
    pub hook_id: u64,
    pub hook_name: String,
    pub hit_index: u64,
    pub target_pc: u64,
    pub module_base: u64,
    pub tid: u64,
    pub rtrace_bytes: Vec<u8>,
    pub info: TraceArchiveInfo,
    pub escapes: u64,
    pub svc_count: u64,
    /// 本次外层轨迹执行期间被内部吸收（未单独产出内层 `.rtrace`）的兄弟 Hook 命中计数
    pub absorbed_hooks: Vec<(String, u64)>,
}

/// 可插拔 `.rtrace` 输出回调
pub type TraceSinkCallback = Arc<dyn Fn(TraceOutputEvent) + Send + Sync>;

/// 录制开关控制文件的轮询结果
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ControlPollState {
    /// 控制文件存在，携带单调修改戳 `stamp`（mtime 纳秒，0 表示不可用）与文本内容
    Present { stamp: u64, content: String },
    /// 控制文件确认不存在
    Absent,
    /// 控制通道暂时忙（如 Companion 正在落盘 `.rtrace`），保持现有开关状态不变
    Busy,
}

/// 可插拔远端录制开关轮询回调（由 Android Zygisk Companion IPC 提供）
pub type ControlPoller = Arc<dyn Fn() -> ControlPollState + Send + Sync>;

/// 热路径控制开关轮询节流间隔（毫秒）：避免高频 Hook 每次触发文件/IPC 访问
const CONTROL_POLL_INTERVAL_MS: u64 = 200;
/// 控制文件单次读取最大字节数（支持 `start`/`stop`/`reset` 及按 Hook 热切换 `probe`/`trace`/`enable`/`disable` 指令）
const MAX_CONTROL_FILE_BYTES: usize = 256;

/// 零导出共享内存控制页协议常量（供 Frida / 同进程脚本 0ms 原子热切换，无需向 `.dynsym` 导出任何额外符号）
pub const CONTROL_SHM_MAGIC: [u8; 4] = *b"RSHM";
pub const CONTROL_SHM_VERSION: u32 = 1;
pub const CONTROL_SHM_PAGE_SIZE: usize = 4096;
pub const CONTROL_SHM_MAX_CMD_LEN: usize = 236;
const CONTROL_SHM_MAGIC_U32: u32 = u32::from_le_bytes(CONTROL_SHM_MAGIC);

const CTRL_SRC_NONE: u8 = 0;
const CTRL_SRC_FILE: u8 = 1;
const CTRL_SRC_SHM: u8 = 2;
const CTRL_SRC_DIRECT: u8 = 3;

/// 共享内存控制页页首布局（Seqlock 全原子无锁协议，杜绝 Rust aliasing UB 与数据竞争）：
/// - `magic` (`+0x00`): `b"RSHM"` (`0x4D48_5352` LE)
/// - `version` (`+0x04`): `1`
/// - `seq` (`+0x08`): 偶数 = 已提交快照，奇数 = 写端正在更新；读端校验 `seq1 == seq2 && (seq1 & 1) == 0`
/// - `len` (`+0x10`): 有效指令字节数 (`0..=236`)
/// - `cmd` (`+0x14`): UTF-8 控制指令文本（236B，至 `+0x100`，与 `scripts/frida-runidbg.js` 精确对齐）
/// - `owner_pid` (`+0x100`): 当前进程 PID（用于跨 App 重启自动识别并清理上次进程遗留的陈旧 `ctrl.shm`）
#[repr(C)]
struct ControlShmHeader {
    magic: AtomicU32,
    version: AtomicU32,
    seq: AtomicU64,
    len: AtomicU32,
    cmd: [AtomicU8; CONTROL_SHM_MAX_CMD_LEN],
    owner_pid: AtomicU32,
}

const _: () = assert!(std::mem::offset_of!(ControlShmHeader, seq) == 8);
const _: () = assert!(std::mem::offset_of!(ControlShmHeader, len) == 16);
const _: () = assert!(std::mem::offset_of!(ControlShmHeader, cmd) == 20);
const _: () = assert!(std::mem::offset_of!(ControlShmHeader, owner_pid) == 256);

/// 进程内 4KB `MAP_SHARED` 控制页（由 `<app_cache>/runidbg/ctrl.shm` 支撑，Drop 时自动 `munmap`）
pub struct ControlShm {
    ptr: *mut ControlShmHeader,
    path: PathBuf,
    write_lock: Mutex<()>,
}

// SAFETY: `ptr` 指向本进程内 `MAP_SHARED` 文件页且全部字段均为 `Atomic*`，写操作受 `write_lock` 串行化
unsafe impl Send for ControlShm {}
unsafe impl Sync for ControlShm {}

impl Drop for ControlShm {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` 由 `libc::mmap(..., CONTROL_SHM_PAGE_SIZE, ...)` 返回
            unsafe {
                libc::munmap(self.ptr as *mut c_void, CONTROL_SHM_PAGE_SIZE);
            }
        }
    }
}

impl ControlShm {
    /// 打开或创建 `<path>`（`O_NOFOLLOW | O_CREAT | O_RDWR`，权限 `0600`），并映射 4KB `MAP_SHARED` 控制页
    pub fn open_or_create(path: &Path) -> std::io::Result<Self> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let c_path = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "ctrl.shm 路径含 NUL")
        })?;
        // SAFETY: `c_path` 合法 NUL 结尾，`O_NOFOLLOW` 拒绝符号链接
        let fd = unsafe {
            libc::open(
                c_path.as_ptr(),
                libc::O_RDWR | libc::O_CREAT | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                0o600 as libc::c_uint,
            )
        };
        if fd < 0 {
            return Err(std::io::Error::last_os_error());
        }
        // SAFETY: `fd` 为刚打开的有效文件描述符
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe { libc::fstat(fd, &mut st) } != 0 {
            let err = std::io::Error::last_os_error();
            unsafe { libc::close(fd) };
            return Err(err);
        }
        if (st.st_mode & libc::S_IFMT) != libc::S_IFREG {
            unsafe { libc::close(fd) };
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "ctrl.shm 目标不是普通文件",
            ));
        }
        if (st.st_size as usize) < CONTROL_SHM_PAGE_SIZE {
            // SAFETY: 扩展常规文件到完整 4KB 页
            if unsafe { libc::ftruncate(fd, CONTROL_SHM_PAGE_SIZE as libc::off_t) } != 0 {
                let err = std::io::Error::last_os_error();
                unsafe { libc::close(fd) };
                return Err(err);
            }
        }
        // SAFETY: 映射 4KB 共享读写页
        let mapped = unsafe {
            libc::mmap(
                ptr::null_mut(),
                CONTROL_SHM_PAGE_SIZE,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        unsafe { libc::close(fd) };
        if mapped == libc::MAP_FAILED || mapped.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        let ptr = mapped as *mut ControlShmHeader;
        let my_pid = std::process::id();
        // 若首次初始化、版本不符或来自已退出的旧进程（owner_pid != 0 && owner_pid != my_pid），
        // 按安全顺序清零 seq/len 并最后发布 magic（避免跨 App 重启遗留的 `stop`/`disable` 静默破坏新会话）；
        // 若同进程 Frida 在 spawn 早期已预置合法头（owner_pid == 0 或 == my_pid），保留其 seq 立即消费！
        // SAFETY: `ptr` 指向已映射的 4KB 有效读写页，且全部字段均为原子类型（零 aliasing UB）
        let hdr = unsafe { &*ptr };
        let cur_magic = hdr.magic.load(Ordering::Acquire);
        let cur_ver = hdr.version.load(Ordering::Acquire);
        let cur_owner = hdr.owner_pid.load(Ordering::Acquire);
        let needs_reset = cur_magic != CONTROL_SHM_MAGIC_U32
            || cur_ver != CONTROL_SHM_VERSION
            || (cur_owner != 0 && cur_owner != my_pid);
        if needs_reset {
            hdr.len.store(0, Ordering::Relaxed);
            hdr.seq.store(0, Ordering::Relaxed);
            hdr.owner_pid.store(my_pid, Ordering::Relaxed);
            hdr.version.store(CONTROL_SHM_VERSION, Ordering::Relaxed);
            std::sync::atomic::fence(Ordering::Release);
            hdr.magic.store(CONTROL_SHM_MAGIC_U32, Ordering::Release);
        } else if cur_owner == 0 {
            hdr.owner_pid.store(my_pid, Ordering::Release);
        }
        Ok(Self {
            ptr,
            path: path.to_path_buf(),
            write_lock: Mutex::new(()),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// 读取当前已提交的最新偶数序列号（未写入或正在写入时返回最近已提交偶数）
    #[inline]
    pub fn current_committed_seq(&self) -> u64 {
        // SAFETY: `self.ptr` 在 `self` 存活期间有效且全部字段均为原子类型
        let hdr = unsafe { &*self.ptr };
        let seq = hdr.seq.load(Ordering::Acquire);
        if (seq & 1) == 0 {
            seq
        } else {
            seq.saturating_sub(1)
        }
    }

    /// 原子快路径读取最新已提交的 `(seq, command)`（无变更时仅 1 次 `AtomicU64::load`、零 syscall；
    /// 若恰逢并发写端提交中，自旋重试最多 8 次避免单次调用漏消费指令）
    #[inline]
    pub fn try_read_if_newer(&self, last_seq: u64) -> Option<(u64, String)> {
        // SAFETY: `self.ptr` 在 `self` 存活期间始终指向有效 4KB 映射页且全原子布局
        let hdr = unsafe { &*self.ptr };
        for _ in 0..8 {
            let seq1 = hdr.seq.load(Ordering::Acquire);
            if (seq1 & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            if seq1 == 0 || seq1 <= last_seq {
                return None;
            }
            let raw_len = hdr.len.load(Ordering::Relaxed) as usize;
            let len = raw_len.min(CONTROL_SHM_MAX_CMD_LEN);
            let mut buf = [0u8; CONTROL_SHM_MAX_CMD_LEN];
            for (slot, atom) in buf[..len].iter_mut().zip(hdr.cmd[..len].iter()) {
                *slot = atom.load(Ordering::Relaxed);
            }
            std::sync::atomic::fence(Ordering::Acquire);
            let seq2 = hdr.seq.load(Ordering::Acquire);
            if seq1 == seq2 {
                let text = String::from_utf8_lossy(&buf[..len]).into_owned();
                return Some((seq1, text));
            }
            std::hint::spin_loop();
        }
        None
    }

    /// 按 Seqlock 协议写入一条新指令（持有内部 `write_lock` 串行化并发写端，杜绝奇数/偶数撕裂）
    pub fn write_command(&self, directive: &str) {
        let Ok(_guard) = self.write_lock.lock() else {
            return;
        };
        let bytes = directive.as_bytes();
        let len = bytes.len().min(CONTROL_SHM_MAX_CMD_LEN);
        // SAFETY: `self.ptr` 有效且全原子布局，Seqlock 协议按 odd -> payload -> even 顺序提交
        let hdr = unsafe { &*self.ptr };
        let mut cur = hdr.seq.load(Ordering::Acquire);
        if (cur & 1) != 0 {
            cur = cur.wrapping_add(1);
        }
        let writing = cur.wrapping_add(1);
        hdr.seq.store(writing, Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::Release);
        for (&b, atom) in bytes[..len].iter().zip(hdr.cmd[..len].iter()) {
            atom.store(b, Ordering::Relaxed);
        }
        hdr.len.store(len as u32, Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::Release);
        hdr.seq.store(writing.wrapping_add(1), Ordering::Release);
    }
}

/// `SVC #0` 系统调用透传上下文（由 Milestone 2 `android::svc` 实现具体处理器）
#[derive(Debug, Clone, Copy)]
pub struct SvcArgs {
    pub nr: u64,
    pub x: [u64; 6],
    pub caller_pc: u64,
}

/// `SVC #0` 系统调用透传结果
#[derive(Debug, Clone, Copy)]
pub struct SvcResult {
    pub ret_x0: u64,
    pub hle_event: Option<HleOpEvent>,
    /// 若系统调用改变了进程内存映射（`mmap`/`munmap`/`mprotect`/`mremap`/`brk`），
    /// 置 `true` 以通知混合引擎立即刷新 Unicorn 页映射，防止 QEMU TLB 残留陈旧指针。
    pub memory_mutated: bool,
    /// 若模拟代码显式调用 `exit`/`exit_group`，置 `true` 以优雅结束当前模拟并先刷出 `.rtrace`。
    pub terminate_emulation: bool,
}

/// 可插拔 `SVC #0` 透传处理器
pub type SvcHandler = Arc<dyn Fn(&SvcArgs) -> Result<SvcResult, String> + Send + Sync>;

/// 已注册 Hook 的运行时元数据
pub(crate) struct HookEntry {
    pub(crate) hook_id: u64,
    pub(crate) name: String,
    pub(crate) target_pc: u64,
    pub(crate) module_base: u64,
    pub(crate) fallback_addr: u64,
    #[allow(dead_code)]
    pub(crate) fallback_body_end: u64,
    #[allow(dead_code)]
    pub(crate) fallback_len: usize,
    #[allow(dead_code)]
    pub(crate) reloc_spans: Vec<runidbg_arm64_emu_tracer::good64::RelocatedSpan>,
    /// 单 Hook 覆盖执行后端（`None` 时继承全局 `HybridConfig::backend`）
    pub(crate) backend_override: Option<TraceBackend>,
    /// 轻量级入口条件过滤与寄存器去重配置
    pub(crate) filter: HookFilterSpec,
    /// `unique_reg` 已见值集合（上限 4096 防内存无限增长，收到 `reset` 控制指令时清空）
    seen_unique: Mutex<HashSet<u64>>,
    skip_hits: u64,
    max_hits: u64,
    hit_count: AtomicU64,
    /// 轻量探针模式命中计数（`probe_only == true` 时递增，供状态查询与测试验证）
    probe_hits: AtomicU64,
    /// 轻量命中探针模式（支持通过控制文件 `probe <pat>` / `trace <pat>` 运行期热切换）
    probe_only: AtomicBool,
    /// 运行期用户热停用标志（支持通过控制文件 `disable <pat>` / `enable <pat>` 切换，独立于卸载用 `disabled`）
    user_disabled: AtomicBool,
    /// 卸载阶段先置 `true`，令并发在途调用方直接尾跳转回退跳板，彻底消除卸载竞态
    disabled: AtomicBool,
}

/// Unicorn 回调记录的待处理逃逸请求（严禁在 C 回调栈内直接执行原生调用）
#[derive(Debug, Clone, Copy)]
enum EscapeRequest {
    ExternalCall {
        target_pc: u64,
    },
    /// Unicorn ARM64 `add_intr_hook(intno == 2)` 触发时 `PC` 已指向 `svc #0` 之后的下一条指令
    Svc {
        next_pc: u64,
    },
}

/// 单个 `Unicorn` 实例的已映射页信息（追踪真实后备指针与是否 Shadow Page）
#[derive(Debug, Clone, Copy)]
struct MappedPageMeta {
    host_ptr: *mut c_void,
    is_shadow: bool,
}

/// 单个 `Unicorn` 实例的附加状态
struct EngineState {
    router: Arc<RwLock<MemoryRouter>>,
    tracer: BinaryTracer,
    mapped_pages: HashMap<u64, MappedPageMeta>,
    /// 持有所有仍在 Unicorn 中映射的 Shadow Page `Arc`，直至对应页 unmap，彻底杜绝 UAF
    shadow_refs: HashMap<u64, Arc<[u8; 4096]>>,
    /// 永久映射的私有缓冲页集合（独立模拟栈与独立 ShadowCallStack），不随调用结束卸载
    pinned_pages: HashSet<u64>,
    router_epoch: u64,
    pending_escape: Option<EscapeRequest>,
    fatal_error: Option<String>,
    /// 当前外层模拟入口 PC（canonical），用于在 Unicorn 中区分自递归与内层兄弟 Hook 吸收
    current_entry_pc: u64,
    /// 活跃 Hook 吸收追踪表：`(canonical_target_pc, hook_name)` 与对应命中计数
    absorbed_targets: Vec<(u64, String)>,
    absorbed_counts: Vec<u64>,
}

/// 带底部 `PROT_NONE` Guard Page 的独立 1:1 模拟缓冲（用于模拟栈与 ShadowCallStack）
struct GuardedBuffer {
    alloc_base: *mut u8,
    alloc_len: usize,
    usable_base: *mut u8,
    usable_len: usize,
}

impl GuardedBuffer {
    fn new(usable_len: usize, with_bottom_guard: bool) -> Result<Self, String> {
        let page = os_page_size().max(4096);
        let aligned_usable = usable_len.div_ceil(page) * page;
        let guard_len = if with_bottom_guard { page } else { 0 };
        let alloc_len = aligned_usable + guard_len;

        // SAFETY: 匿名 RW 映射
        let ptr = unsafe {
            libc::mmap(
                ptr::null_mut(),
                alloc_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED || ptr.is_null() {
            return Err(format!(
                "分配 1:1 模拟缓冲失败 ({alloc_len} B): {}",
                std::io::Error::last_os_error()
            ));
        }
        let alloc_base = ptr as *mut u8;
        if guard_len > 0 {
            // SAFETY: 将最低一页设为 PROT_NONE，拦截栈溢出防止越界映射相邻宿主 VMA
            let rc =
                unsafe { libc::mprotect(alloc_base as *mut c_void, guard_len, libc::PROT_NONE) };
            if rc != 0 {
                let err = std::io::Error::last_os_error();
                unsafe {
                    libc::munmap(alloc_base as *mut c_void, alloc_len);
                }
                return Err(format!("设置模拟栈 Guard Page 失败: {err}"));
            }
        }
        // SAFETY: alloc_base + guard_len 位于已映射范围内
        let usable_base = unsafe { alloc_base.add(guard_len) };
        Ok(Self {
            alloc_base,
            alloc_len,
            usable_base,
            usable_len: aligned_usable,
        })
    }

    #[inline]
    fn base_addr(&self) -> u64 {
        self.usable_base as usize as u64
    }

    #[inline]
    fn top_addr(&self) -> u64 {
        self.base_addr() + self.usable_len as u64
    }

    #[inline]
    fn contains(&self, addr: u64) -> bool {
        addr >= self.base_addr() && addr < self.top_addr()
    }
}

impl Drop for GuardedBuffer {
    fn drop(&mut self) {
        // SAFETY: 释放由 mmap 分配的整块区域（含 Guard Page）
        unsafe {
            libc::munmap(self.alloc_base as *mut c_void, self.alloc_len);
        }
    }
}

/// 池化的单线程 Unicorn 实例（支持重入复用与零重建）
struct PooledEngine {
    uc: Unicorn<'static, EngineState>,
    stack: GuardedBuffer,
    scs: GuardedBuffer,
    trace_level: TraceLevel,
    trace_capacity: usize,
    symbol_cache: HashMap<u64, (Option<String>, u64)>,
    cxa_abort_cache: HashMap<u64, u64>,
    absorbed_hooks_epoch: u64,
    absorbed_uc_hooks: Vec<UcHookId>,
}

impl PooledEngine {
    fn create(
        router: Arc<RwLock<MemoryRouter>>,
        level: TraceLevel,
        capacity: usize,
    ) -> Result<Self, String> {
        let stack = GuardedBuffer::new(EMU_STACK_SIZE, true)?;
        let scs = GuardedBuffer::new(EMU_SCS_SIZE, false)?;
        let epoch = router.read().map(|r| r.epoch()).unwrap_or(0);
        let state = EngineState {
            router,
            tracer: BinaryTracer::new_in_memory_with_level(capacity, level),
            mapped_pages: HashMap::with_capacity(256),
            shadow_refs: HashMap::with_capacity(16),
            pinned_pages: HashSet::with_capacity(96),
            router_epoch: epoch,
            pending_escape: None,
            fatal_error: None,
            current_entry_pc: 0,
            absorbed_targets: Vec::new(),
            absorbed_counts: Vec::new(),
        };

        let mut uc = Unicorn::new_with_data(Arch::ARM64, Mode::LITTLE_ENDIAN, state)
            .map_err(|e| format!("创建 Unicorn ARM64 实例失败: {e:?}"))?;

        // 1. 切换至 ARM64 MAX CPU 模型（启用 ARMv8.1+ LSE 原子指令如 ldaddal/casal/swpal、SHA3/SM3/SM4/DOTPROD）
        let _ = uc.ctl_set_cpu_model(Arm64CpuModel::MAX as i32);

        // 2. 启用 ARM64 FP/NEON/SIMD
        uc.reg_write(RegisterARM64::CPACR_EL1, CPACR_EL1_FPEN_ALL)
            .map_err(|e| format!("设置 CPACR_EL1 失败: {e:?}"))?;

        // 3. 1:1 映射独立模拟栈与独立 ShadowCallStack 缓冲
        for buf in [&stack, &scs] {
            // SAFETY: buf.usable_base 在 PooledEngine 生命周期内有效且按 OS 页对齐
            unsafe {
                uc.mem_map_ptr(
                    buf.base_addr(),
                    buf.usable_len as u64,
                    Prot::READ | Prot::WRITE,
                    buf.usable_base as *mut c_void,
                )
                .map_err(|e| format!("映射 1:1 私有模拟缓冲失败: {e:?}"))?;
            }
            let st = uc.get_data_mut();
            let mut p = buf.base_addr();
            while p < buf.top_addr() {
                st.mapped_pages.insert(
                    p,
                    MappedPageMeta {
                        host_ptr: p as *mut c_void,
                        is_shadow: false,
                    },
                );
                st.pinned_pages.insert(p);
                p += UC_PAGE_SIZE;
            }
        }

        // 4. 挂载缺页、中断与 BinaryTracer Hooks
        install_memory_hooks(&mut uc)?;
        install_intr_hook(&mut uc)?;
        attach_code_hook(&mut uc, 1, 0, |st| &mut st.tracer)
            .map_err(|e| format!("挂载 BinaryTracer code hook 失败: {e}"))?;
        if level == TraceLevel::Full {
            attach_mem_trace_hook(&mut uc, 1, 0, |st| &mut st.tracer)
                .map_err(|e| format!("挂载 BinaryTracer mem hook 失败: {e}"))?;
        }

        let mut symbol_cache: HashMap<u64, (Option<String>, u64)> = HashMap::with_capacity(64);
        seed_libc_ifunc_symbols(&mut symbol_cache);

        Ok(Self {
            uc,
            stack,
            scs,
            trace_level: level,
            trace_capacity: capacity,
            symbol_cache,
            cxa_abort_cache: HashMap::with_capacity(8),
            absorbed_hooks_epoch: u64::MAX,
            absorbed_uc_hooks: Vec::new(),
        })
    }

    /// 按 `router_epoch` 同步单点 Unicorn Code Hook，统计外层模拟吸收的兄弟 Hook 命中次数
    /// （单点区间 `[pc, pc]` 对其余基本块零 TCG 开销，且在 `max_insns` 截断后依然精确计数）。
    fn sync_absorbed_hooks(&mut self, active_hooks: &[Arc<HookEntry>], cur_epoch: u64) {
        if self.absorbed_hooks_epoch == cur_epoch {
            return;
        }
        for hid in self.absorbed_uc_hooks.drain(..) {
            let _ = self.uc.remove_hook(hid);
        }
        let mut targets: Vec<(u64, String)> = active_hooks
            .iter()
            .filter(|h| !h.disabled.load(Ordering::Acquire))
            .map(|h| (untag_tbi(h.target_pc), h.name.clone()))
            .collect();
        targets.sort_by_key(|(pc, _)| *pc);
        targets.dedup_by_key(|(pc, _)| *pc);
        let counts_len = targets.len();
        {
            let st = self.uc.get_data_mut();
            st.absorbed_targets = targets.clone();
            st.absorbed_counts = vec![0; counts_len];
        }
        for (idx, (pc, _)) in targets.into_iter().enumerate() {
            if let Ok(hid) = self.uc.add_code_hook(pc, pc, move |uc, addr, _sz| {
                let st = uc.get_data_mut();
                if untag_tbi(addr) != st.current_entry_pc {
                    if let Some(slot) = st.absorbed_counts.get_mut(idx) {
                        *slot = slot.saturating_add(1);
                    }
                }
            }) {
                self.absorbed_uc_hooks.push(hid);
            }
        }
        self.absorbed_hooks_epoch = cur_epoch;
    }

    fn collect_absorbed_hooks(&self) -> Vec<(String, u64)> {
        let st = self.uc.get_data();
        st.absorbed_targets
            .iter()
            .zip(st.absorbed_counts.iter())
            .filter(|(_, &cnt)| cnt > 0)
            .map(|((_, name), &cnt)| (name.clone(), cnt))
            .collect()
    }

    /// 卸载除永久私有缓冲（模拟栈 / SCS）外的全部动态页映射与 Shadow Page `Arc` 引用，
    /// 彻底杜绝跨调用悬垂指针（`munmap`/`dlclose` 后 VA 复用）与内存泄漏。
    fn unmap_ephemeral_pages(&mut self) {
        let to_unmap: Vec<u64> = {
            let st = self.uc.get_data();
            st.mapped_pages
                .keys()
                .copied()
                .filter(|p| !st.pinned_pages.contains(p))
                .collect()
        };
        for p in to_unmap {
            let _ = self.uc.mem_unmap(p, UC_PAGE_SIZE);
            let st = self.uc.get_data_mut();
            st.mapped_pages.remove(&p);
            st.shadow_refs.remove(&p);
        }
        let prev_epoch = self.uc.get_data().router_epoch;
        let cur_epoch = self
            .uc
            .get_data()
            .router
            .read()
            .map(|r| r.epoch())
            .unwrap_or(prev_epoch);
        self.uc.get_data_mut().router_epoch = cur_epoch;
        if cur_epoch != prev_epoch {
            // Router 版本变更（dlopen/dlclose/新 Hook）时顺带清缓存，避免后续 sync_router_epoch 漏清陈旧符号/基址
            self.symbol_cache.clear();
            self.cxa_abort_cache.clear();
            seed_libc_ifunc_symbols(&mut self.symbol_cache);
        }
    }

    /// 若全局 `MemoryRouter` 版本变化（例如原生逃逸期间发生 `dlopen` 或安装新 Hook），
    /// 立即刷新非栈映射并清空符号缓存。
    fn sync_router_epoch(&mut self) {
        let cur_epoch = {
            let st = self.uc.get_data();
            st.router
                .read()
                .map(|r| r.epoch())
                .unwrap_or(st.router_epoch)
        };
        if cur_epoch == self.uc.get_data().router_epoch {
            return;
        }
        self.unmap_ephemeral_pages();
        // Router 版本变更（dlopen/dlclose/新 Hook）时始终清缓存，避免 dlclose+VA 复用返回陈旧符号/基址
        self.symbol_cache.clear();
        self.cxa_abort_cache.clear();
        seed_libc_ifunc_symbols(&mut self.symbol_cache);
    }

    /// 缓存同 DSO 基址到 `__cxa_guard_abort` 地址的映射，避免每次 acquire 重扫 `/proc/self/maps`
    fn resolve_cxa_guard_abort(&mut self, fbase: u64) -> u64 {
        let key = untag_tbi(fbase);
        if let Some(&cached) = self.cxa_abort_cache.get(&key) {
            return cached;
        }
        let va = resolve_cxa_guard_abort_in_dso(key);
        if self.cxa_abort_cache.len() < 64 {
            self.cxa_abort_cache.insert(key, va);
        }
        va
    }

    /// 使用 `dladdr` 精确查询宿主原生函数符号名与所属 DSO 基址 `dli_fbase`
    /// （要求 `dli_saddr == canonical_pc`，防止非导出内部函数误判）
    fn resolve_native_symbol(&mut self, target_pc: u64) -> (Option<String>, u64) {
        let canonical = untag_tbi(target_pc);
        if let Some(cached) = self.symbol_cache.get(&canonical) {
            return cached.clone();
        }
        let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
        // SAFETY: dladdr 只读查询动态符号表
        let ok = unsafe { libc::dladdr(canonical as *const c_void, &mut info) };
        let fbase = if ok != 0 {
            untag_tbi(info.dli_fbase as usize as u64)
        } else {
            0
        };
        let sym =
            if ok != 0 && !info.dli_sname.is_null() && info.dli_saddr == canonical as *mut c_void {
                // SAFETY: dladdr 返回有效 NUL 结尾 C 字符串
                unsafe { CStr::from_ptr(info.dli_sname) }
                    .to_str()
                    .ok()
                    .map(str::to_string)
            } else {
                None
            };
        if self.symbol_cache.len() >= MAX_SYMBOL_CACHE_ENTRIES {
            self.symbol_cache.clear();
            seed_libc_ifunc_symbols(&mut self.symbol_cache);
        }
        let val = (sym, fbase);
        self.symbol_cache.insert(canonical, val.clone());
        val
    }
}

/// 预分类后的高频原生 HLE 符号种类（`Copy`，供 QBDI 零分配逃逸热路径直接派发）
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NativeHleKind {
    Malloc,
    Calloc,
    Realloc,
    Free,
    Memcpy,
    Memmove,
    Memset,
    Bzero,
    Rand,
    Srand,
    Arc4Random,
    Arc4RandomBuf,
    Lrand48,
    Time,
    Getrandom,
    Gettimeofday,
    ClockGettime,
}

/// 预分类后的 C++ 静态初始化守卫操作（`Copy`）
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CxaGuardOp {
    None,
    Acquire,
    ReleaseOrAbort,
}

/// 在符号缓存未命中时一次性完成符号规范化与分类（后续命中零字符串分配、零字符串匹配）
#[allow(dead_code)]
pub(crate) fn classify_symbol_name(raw_sym: &str) -> (CxaGuardOp, Option<NativeHleKind>) {
    let stripped = raw_sym.trim_start_matches('_');
    let base = stripped.split('$').next().unwrap_or(stripped);
    let cxa = match base {
        "cxa_guard_acquire" => CxaGuardOp::Acquire,
        "cxa_guard_release" | "cxa_guard_abort" => CxaGuardOp::ReleaseOrAbort,
        _ => CxaGuardOp::None,
    };
    let hle = match base {
        "malloc" => Some(NativeHleKind::Malloc),
        "calloc" => Some(NativeHleKind::Calloc),
        "realloc" => Some(NativeHleKind::Realloc),
        "free" => Some(NativeHleKind::Free),
        "memcpy" | "memcpy_chk" => Some(NativeHleKind::Memcpy),
        "platform_memmove" | "memmove" | "memmove_chk" => Some(NativeHleKind::Memmove),
        "memset" | "memset_chk" | "platform_memset" => Some(NativeHleKind::Memset),
        "bzero" | "platform_bzero" => Some(NativeHleKind::Bzero),
        "rand" | "random" => Some(NativeHleKind::Rand),
        "srand" | "srandom" | "srand48" => Some(NativeHleKind::Srand),
        "arc4random" => Some(NativeHleKind::Arc4Random),
        "arc4random_buf" => Some(NativeHleKind::Arc4RandomBuf),
        "lrand48" => Some(NativeHleKind::Lrand48),
        "time" => Some(NativeHleKind::Time),
        "getrandom" => Some(NativeHleKind::Getrandom),
        "gettimeofday" => Some(NativeHleKind::Gettimeofday),
        "clock_gettime" => Some(NativeHleKind::ClockGettime),
        _ => None,
    };
    (cxa, hle)
}

/// 枚举常见 libc IFUNC / FORTIFY 符号地址与规范名称（供 Unicorn 与 QBDI 共用）
pub(crate) fn for_each_libc_ifunc_symbol(mut f: impl FnMut(u64, &'static str)) {
    let preseeded: [(*const c_void, &'static str); 10] = [
        (libc::malloc as *const c_void, "malloc"),
        (libc::calloc as *const c_void, "calloc"),
        (libc::realloc as *const c_void, "realloc"),
        (libc::free as *const c_void, "free"),
        (libc::memcpy as *const c_void, "memcpy"),
        (libc::memmove as *const c_void, "memmove"),
        (libc::memset as *const c_void, "memset"),
        (libc::gettimeofday as *const c_void, "gettimeofday"),
        (libc::clock_gettime as *const c_void, "clock_gettime"),
        (libc::time as *const c_void, "time"),
    ];
    for (ptr, name) in preseeded {
        let va = untag_tbi(ptr as usize as u64);
        if va != 0 {
            f(va, name);
        }
    }
    // 动态查询 Android FORTIFY 与熵源符号（不查 __cxa_guard_*，避免误触 platform libc++.so 或污染 dlerror）
    let dyn_syms: [(&std::ffi::CStr, &'static str); 6] = [
        (c"__memcpy_chk", "memcpy"),
        (c"__memmove_chk", "memmove"),
        (c"__memset_chk", "memset"),
        (c"getrandom", "getrandom"),
        (c"arc4random", "arc4random"),
        (c"arc4random_buf", "arc4random_buf"),
    ];
    for (csym, name) in dyn_syms {
        // SAFETY: dlsym(RTLD_DEFAULT, ...) 仅只读查询当前进程已加载符号
        let ptr = unsafe { libc::dlsym(libc::RTLD_DEFAULT, csym.as_ptr()) };
        if !ptr.is_null() {
            let va = untag_tbi(ptr as usize as u64);
            if va != 0 {
                f(va, name);
            }
        }
    }
}

/// 预装高频 libc 函数真实运行时地址（穿透 Android Bionic `STT_GNU_IFUNC` 隐藏实现如 `__memcpy_aarch64_simd` /
/// `__memcpy_chk` / `__memset_chk` 与熵源函数，并用 `or_insert` 防止别名覆盖 `memcpy`）
pub(crate) fn seed_libc_ifunc_symbols(cache: &mut HashMap<u64, (Option<String>, u64)>) {
    for_each_libc_ifunc_symbol(|va, name| {
        cache
            .entry(va)
            .or_insert_with(|| (Some(name.to_string()), 0));
    });
}

/// 线程本地引擎池、零分配活跃 Hook 深度与 C++ 静态初始化守卫深度
struct ThreadPoolState {
    engines: Vec<PooledEngine>,
    active_depth: usize,
    active_hook_depth: usize,
    active_cxa_guard_depth: usize,
}

thread_local! {
    static THREAD_ENGINE_POOL: RefCell<ThreadPoolState> = const {
        RefCell::new(ThreadPoolState {
            engines: Vec::new(),
            active_depth: 0,
            active_hook_depth: 0,
            active_cxa_guard_depth: 0,
        })
    };
}

/// 判断当前线程是否处于嵌套 Hook 重入（任意外层 Hook 尚未退出，覆盖静态链接 `libc++abi` 的场景）
/// 或处于未完成的 C++ `__cxa_guard_acquire` 静态初始化中。
/// 使用 `try_borrow()`：若当前线程正持有 `THREAD_ENGINE_POOL` 借用（如分配器 Hook 或信号处理器重入），
/// 直接视为重入返回 `true`，杜绝 `RefCell` BorrowError panic。
fn is_thread_reentrant_or_in_cxa_init() -> bool {
    THREAD_ENGINE_POOL
        .try_with(|cell| match cell.try_borrow() {
            Ok(st) => st.active_cxa_guard_depth > 0 || st.active_hook_depth > 0,
            Err(_) => true,
        })
        .unwrap_or(false)
}

/// 返回当前线程跨后端（Unicorn + QBDI）的总活跃 Hook 嵌套深度（供两端统一校验 `max_reentry_depth`）
#[allow(dead_code)]
pub(crate) fn current_thread_active_hook_depth() -> usize {
    THREAD_ENGINE_POOL
        .try_with(|cell| {
            cell.try_borrow()
                .map(|st| st.active_hook_depth)
                .unwrap_or(usize::MAX)
        })
        .unwrap_or(usize::MAX)
}

/// RAII 活跃 Hook 守卫（零堆分配）：确保 panic / 错误返回时必定平衡 `active_hook_depth`
struct ActiveHookGuard {
    entered: bool,
}

impl ActiveHookGuard {
    fn enter() -> Self {
        let entered = THREAD_ENGINE_POOL
            .try_with(|cell| {
                if let Ok(mut st) = cell.try_borrow_mut() {
                    st.active_hook_depth = st.active_hook_depth.saturating_add(1);
                    true
                } else {
                    false
                }
            })
            .unwrap_or(false);
        Self { entered }
    }
}

impl Drop for ActiveHookGuard {
    fn drop(&mut self) {
        if !self.entered {
            return;
        }
        let _ = THREAD_ENGINE_POOL.try_with(|cell| {
            if let Ok(mut st) = cell.try_borrow_mut() {
                st.active_hook_depth = st.active_hook_depth.saturating_sub(1);
            }
        });
    }
}

/// RAII C++ 静态初始化守卫跟踪器：
/// 追踪本次模拟执行期间逃逸获取但尚未释放的 `__cxa_guard_acquire(guard_ptr)`，
/// 若模拟半途异常退出则自动调用对应 DSO 的 `__cxa_guard_abort(guard_ptr)` 回滚锁态，
/// 彻底杜绝下一次调用触发 `__cxa_guard_acquire detected recursive initialization` 崩溃！
/// 注：若目标库采用 `ANDROID_STL=c++_static` 静态内联 `libc++abi`，`__cxa_guard_acquire` 不走外部逃逸，
/// 此时需搭配 `skip_hits >= 1` 跳过首调静态初始化。
pub(crate) struct CxaGuardTracker {
    acquired: Vec<(u64, u64)>, // (guard_ptr, abort_fn_pc)
    disarmed: bool,
}

impl CxaGuardTracker {
    pub(crate) fn new() -> Self {
        Self {
            acquired: Vec::new(),
            disarmed: false,
        }
    }

    pub(crate) fn on_acquire(&mut self, guard_ptr: u64, abort_fn_pc: u64) {
        if untag_tbi(guard_ptr) == 0 {
            return;
        }
        self.acquired.push((guard_ptr, abort_fn_pc));
        let _ = THREAD_ENGINE_POOL.try_with(|cell| {
            if let Ok(mut st) = cell.try_borrow_mut() {
                st.active_cxa_guard_depth = st.active_cxa_guard_depth.saturating_add(1);
            }
        });
    }

    pub(crate) fn on_finish(&mut self, guard_ptr: u64) {
        let canonical = untag_tbi(guard_ptr);
        if let Some(pos) = self
            .acquired
            .iter()
            .rposition(|&(g, _)| untag_tbi(g) == canonical)
        {
            self.acquired.remove(pos);
            let _ = THREAD_ENGINE_POOL.try_with(|cell| {
                if let Ok(mut st) = cell.try_borrow_mut() {
                    st.active_cxa_guard_depth = st.active_cxa_guard_depth.saturating_sub(1);
                }
            });
        }
    }

    /// 模拟正常完成时解除回滚触发器（若函数有意未释放守卫则仅平衡线程计数，不误调 abort）
    pub(crate) fn disarm(&mut self) {
        self.disarmed = true;
        let rem = self.acquired.len();
        if rem > 0 {
            self.acquired.clear();
            let _ = THREAD_ENGINE_POOL.try_with(|cell| {
                if let Ok(mut st) = cell.try_borrow_mut() {
                    st.active_cxa_guard_depth = st.active_cxa_guard_depth.saturating_sub(rem);
                }
            });
        }
    }
}

impl Drop for CxaGuardTracker {
    fn drop(&mut self) {
        if self.acquired.is_empty() {
            return;
        }
        let pending = std::mem::take(&mut self.acquired);
        let count = pending.len();
        let _ = THREAD_ENGINE_POOL.try_with(|cell| {
            if let Ok(mut st) = cell.try_borrow_mut() {
                st.active_cxa_guard_depth = st.active_cxa_guard_depth.saturating_sub(count);
            }
        });
        if !self.disarmed {
            for (guard_ptr, abort_fn_pc) in pending.into_iter().rev() {
                let canonical = untag_tbi(guard_ptr);
                // 绕过 VMA_CACHE 二次校验：要求 8B 对齐、完整 8 字节 RW 且 abort_fn_pc 仍位于可执行 VMA（防 dlclose 后悬垂跳转）
                let rw_ok = (canonical & 7) == 0
                    && query_host_region_uncached(canonical).is_some_and(|r| {
                        r.readable && r.writable && r.end.saturating_sub(canonical) >= 8
                    });
                let exec_ok = abort_fn_pc != 0
                    && query_host_region_uncached(untag_tbi(abort_fn_pc))
                        .is_some_and(|r| r.executable);
                if rw_ok && exec_ok {
                    // SAFETY: abort_fn_pc 来自同 DSO 内存态 ELF64 解析并刚经无缓存 VMA 校验可执行，
                    // 保留原始带 MTE 标签的 guard_ptr 以兼容 Android 15 硬件 MTE
                    unsafe {
                        let abort_fn: extern "C" fn(u64) =
                            std::mem::transmute(abort_fn_pc as usize);
                        abort_fn(guard_ptr);
                    }
                } else {
                    crate::android::log_error(&format!(
                        "unable to rollback unreleased __cxa_guard 0x{guard_ptr:016x} (abort_fn=0x{abort_fn_pc:x}, rw={rw_ok}, exec={exec_ok})"
                    ));
                }
            }
        }
    }
}

/// 严格在持有 `__cxa_guard_acquire` 的同一个 DSO 内定位 `__cxa_guard_abort`：
/// - Android/Linux：走纯 Rust 内存态 ELF64 解析（零 `dlopen`/`g_dl_mutex`/linker namespace 冲突，严禁跨 DSO 回退 `RTLD_DEFAULT`）；
/// - macOS 桌面单测：回退 `dlsym(RTLD_DEFAULT, "__cxa_guard_abort")`。
pub(crate) fn resolve_cxa_guard_abort_in_dso(fbase: u64) -> u64 {
    #[cfg(any(target_os = "android", target_os = "linux"))]
    {
        if fbase != 0 {
            if let Some(va) = crate::android::linker::runtime::lookup_symbol_in_elf_at_fbase(
                fbase,
                "__cxa_guard_abort",
            ) {
                return untag_tbi(va);
            }
        }
        0
    }
    #[cfg(not(any(target_os = "android", target_os = "linux")))]
    {
        let _ = fbase;
        // SAFETY: macOS 单测环境只读符号查询
        let global = unsafe { libc::dlsym(libc::RTLD_DEFAULT, c"__cxa_guard_abort".as_ptr()) };
        if global.is_null() {
            0
        } else {
            untag_tbi(global as usize as u64)
        }
    }
}

/// RAII 借用守卫：归还前清理全部动态页映射，并使用 `try_with` 兼容线程析构阶段
struct EngineLease {
    engine: Option<PooledEngine>,
}

impl EngineLease {
    fn acquire(
        router: Arc<RwLock<MemoryRouter>>,
        level: TraceLevel,
        capacity: usize,
        max_depth: usize,
    ) -> Result<Option<Self>, String> {
        let popped = THREAD_ENGINE_POOL
            .try_with(|cell| {
                let Ok(mut st) = cell.try_borrow_mut() else {
                    return None;
                };
                if st.active_depth >= max_depth || st.active_hook_depth > max_depth {
                    return None;
                }
                st.active_depth += 1;
                let found = st
                    .engines
                    .iter()
                    .rposition(|e| e.trace_level == level && e.trace_capacity == capacity)
                    .map(|idx| st.engines.swap_remove(idx));
                Some(found)
            })
            .ok()
            .flatten();

        let Some(maybe_engine) = popped else {
            return Ok(None);
        };

        let engine = match maybe_engine {
            Some(e) => e,
            None => match PooledEngine::create(router, level, capacity) {
                Ok(e) => e,
                Err(err) => {
                    let _ = THREAD_ENGINE_POOL.try_with(|cell| {
                        if let Ok(mut st) = cell.try_borrow_mut() {
                            st.active_depth = st.active_depth.saturating_sub(1);
                        }
                    });
                    return Err(err);
                }
            },
        };

        Ok(Some(Self {
            engine: Some(engine),
        }))
    }

    fn as_mut(&mut self) -> &mut PooledEngine {
        self.engine.as_mut().expect("EngineLease already dropped")
    }
}

impl Drop for EngineLease {
    fn drop(&mut self) {
        let mut overflow_to_drop: Option<PooledEngine> = None;
        if let Some(mut eng) = self.engine.take() {
            // 调用结束后立即卸载非栈页映射，消除跨调用的悬垂 host_ptr 风险
            eng.unmap_ephemeral_pages();
            let _ = THREAD_ENGINE_POOL.try_with(|cell| {
                if let Ok(mut st) = cell.try_borrow_mut() {
                    st.active_depth = st.active_depth.saturating_sub(1);
                    if st.engines.len() < 8 {
                        if st.engines.capacity() < 8 {
                            let need = 8 - st.engines.len();
                            st.engines.reserve(need);
                        }
                        st.engines.push(eng);
                    } else {
                        overflow_to_drop = Some(eng);
                    }
                } else {
                    overflow_to_drop = Some(eng);
                }
            });
        } else {
            let _ = THREAD_ENGINE_POOL.try_with(|cell| {
                if let Ok(mut st) = cell.try_borrow_mut() {
                    st.active_depth = st.active_depth.saturating_sub(1);
                }
            });
        }
        // 在释放 RefCell 借用之后再销毁溢出的 Unicorn 实例
        drop(overflow_to_drop);
    }
}

/// 为 `Unicorn` 挂载 1:1 零拷贝按需缺页与原生逃逸拦截 Hook
fn install_memory_hooks(uc: &mut Unicorn<'static, EngineState>) -> Result<(), String> {
    uc.add_mem_hook(
        HookType::MEM_UNMAPPED | HookType::MEM_PROT,
        1,
        0,
        |uc, mem_type, addr, _size, _value| {
            let is_fetch = matches!(
                mem_type,
                MemType::FETCH_UNMAPPED | MemType::FETCH_PROT
            );
            let is_write = matches!(
                mem_type,
                MemType::WRITE_UNMAPPED | MemType::WRITE_PROT
            );

            if is_fetch && untag_tbi(addr) == emulation_return_sentinel() {
                let _ = uc.emu_stop();
                return false;
            }

            let decision = {
                let st = uc.get_data();
                let Ok(router) = st.router.read() else {
                    return false;
                };
                router.resolve_page(addr, is_fetch, is_write)
            };

            match decision {
                Ok(PageMapDecision::ExternalEscape { target_pc }) => {
                    uc.get_data_mut().pending_escape =
                        Some(EscapeRequest::ExternalCall { target_pc });
                    let _ = uc.emu_stop();
                    false
                }
                Ok(PageMapDecision::MapPtr {
                    uc_page,
                    host_ptr,
                    perms,
                    shadow_arc,
                }) => {
                    let is_shadow = shadow_arc.is_some();
                    let existing = uc.get_data().mapped_pages.get(&uc_page).copied();

                    if let Some(meta) = existing {
                        // 绝对禁止将只读 Shadow Page 设为可写
                        if meta.is_shadow && (perms & Prot::WRITE) != Prot::NONE {
                            uc.get_data_mut().fatal_error = Some(format!(
                                "拒绝向只读 Shadow Page 0x{uc_page:016x} 授予写权限"
                            ));
                            let _ = uc.emu_stop();
                            return false;
                        }
                        // 若后备 host_ptr 未变，仅升级页权限
                        if meta.host_ptr == host_ptr && meta.is_shadow == is_shadow {
                            if uc.mem_protect(uc_page, UC_PAGE_SIZE, perms).is_ok() {
                                return true;
                            }
                            uc.get_data_mut().fatal_error = Some(format!(
                                "mem_protect 0x{uc_page:016x} ({perms:?}) 失败"
                            ));
                            let _ = uc.emu_stop();
                            return false;
                        }
                        // 后备指针变化（如实时页切换为 Shadow Page）：先彻底 unmap 再重新映射
                        let _ = uc.mem_unmap(uc_page, UC_PAGE_SIZE);
                        let st = uc.get_data_mut();
                        st.mapped_pages.remove(&uc_page);
                        st.shadow_refs.remove(&uc_page);
                    }

                    // 先持有 Arc 再调用 mem_map_ptr，保证整个映射期间后备缓冲绝不释放
                    if let Some(arc) = shadow_arc {
                        uc.get_data_mut().shadow_refs.insert(uc_page, arc);
                    }

                    // SAFETY: host_ptr 经 query_host_region 或 shadow_refs Arc 保证有效且 4KB 对齐
                    match unsafe { uc.mem_map_ptr(uc_page, UC_PAGE_SIZE, perms, host_ptr) } {
                        Ok(()) => {
                            uc.get_data_mut().mapped_pages.insert(
                                uc_page,
                                MappedPageMeta {
                                    host_ptr,
                                    is_shadow,
                                },
                            );
                            true
                        }
                        Err(uc_error::MAP) => {
                            if !is_shadow && uc.mem_protect(uc_page, UC_PAGE_SIZE, perms).is_ok() {
                                uc.get_data_mut().mapped_pages.insert(
                                    uc_page,
                                    MappedPageMeta {
                                        host_ptr,
                                        is_shadow: false,
                                    },
                                );
                                true
                            } else {
                                uc.get_data_mut().shadow_refs.remove(&uc_page);
                                uc.get_data_mut().fatal_error = Some(format!(
                                    "uc_mem_map_ptr 映射冲突 0x{uc_page:016x} ({perms:?})"
                                ));
                                let _ = uc.emu_stop();
                                false
                            }
                        }
                        Err(e) => {
                            uc.get_data_mut().shadow_refs.remove(&uc_page);
                            uc.get_data_mut().fatal_error = Some(format!(
                                "uc_mem_map_ptr 0x{uc_page:016x} -> {host_ptr:?} ({perms:?}) 失败: {e:?}"
                            ));
                            let _ = uc.emu_stop();
                            false
                        }
                    }
                }
                Err(msg) => {
                    uc.get_data_mut().fatal_error = Some(msg);
                    let _ = uc.emu_stop();
                    false
                }
            }
        },
    )
    .map_err(|e| format!("挂载 Unicorn 内存缺页 Hook 失败: {e:?}"))?;

    Ok(())
}

/// 为 `Unicorn` 挂载 `SVC #0` 中断拦截 Hook
///
/// 注意：Unicorn/QEMU ARM64 触发 `EXCP_SWI (intno == 2)` 时，`PC` **已经前进到 `svc_pc + 4`**。
fn install_intr_hook(uc: &mut Unicorn<'static, EngineState>) -> Result<(), String> {
    uc.add_intr_hook(|uc, intno| {
        if intno == 2 {
            let next_pc = uc.reg_read(RegisterARM64::PC).unwrap_or(0);
            uc.get_data_mut().pending_escape = Some(EscapeRequest::Svc { next_pc });
            let _ = uc.emu_stop();
        } else {
            let pc = uc.reg_read(RegisterARM64::PC).unwrap_or(0);
            uc.get_data_mut().fatal_error = Some(format!(
                "未处理的 ARM64 异常中断 intno={intno} at PC=0x{pc:016x}"
            ));
            let _ = uc.emu_stop();
        }
    })
    .map_err(|e| format!("挂载 Unicorn 中断 Hook 失败: {e:?}"))?;
    Ok(())
}

/// 模拟调用正常返回结果分类
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EmulateOutcome {
    /// 函数正常返回至 `EMULATION_RETURN_SENTINEL`
    Completed,
    /// 因拦截 `SYS_EXIT`/`SYS_EXIT_GROUP` 提前优雅终止（严禁触发 `shadow_return` 原生重跑 `exit_group`）
    TerminatedByExit,
    /// 达到最大重入深度或处于 TLS 析构期：零副作用静默回退至原生函数（不记错误日志）
    #[allow(dead_code)]
    SkippedFallback,
}

/// 模拟调用错误（区分“零副作用可无损回退原生”与“已产生副作用”，并携带完整现场诊断信息）
pub(crate) struct EmulateError {
    pub(crate) message: String,
    pub(crate) can_fallback_natively: bool,
    pub(crate) pc: u64,
    pub(crate) lr: u64,
    pub(crate) sp: u64,
    pub(crate) emu_x0: u64,
    pub(crate) insns: u64,
    pub(crate) escapes: u64,
    pub(crate) svc_count: u64,
}

/// 全局混合执行运行时
pub struct HybridRuntime {
    config: RwLock<HybridConfig>,
    router: Arc<RwLock<MemoryRouter>>,
    hook_mgr: Mutex<InlineHookManager>,
    hooks: RwLock<HashMap<u64, Arc<HookEntry>>>,
    next_hook_id: AtomicU64,
    trace_sink: RwLock<Option<TraceSinkCallback>>,
    svc_handler: RwLock<Option<SvcHandler>>,
    /// 实时录制总开关（`false` 时 `dispatch_hook` 零帧直通原函数且不消耗 `hit_count`）
    recording_enabled: AtomicBool,
    /// 本地控制开关文件路径（例如 `<app_cache>/runidbg/control` 或 `config.control_file`）
    control_file_path: RwLock<Option<PathBuf>>,
    /// 远端 Companion 控制开关轮询器（如 `/data/adb/runidbg/control`）
    control_poller: RwLock<Option<ControlPoller>>,
    /// 快路径标志：是否存在任意已配置的控制源（为 `false` 时热路径 1 次原子读即跳过轮询）
    has_control_source: AtomicBool,
    /// 上一次执行控制轮询的单调时钟毫秒数（0 表示尚未轮询）
    last_control_poll_ms: AtomicU64,
    /// 并发轮询序列化锁（防止两个线程同时进入 `poll_recording_switch_now` 导致旧快照覆盖新状态）
    control_poll_in_flight: AtomicBool,
    /// 是否曾经观测到本地控制文件存在
    saw_local_control: AtomicBool,
    /// 是否曾经观测到远端 Companion 控制文件存在
    saw_remote_control: AtomicBool,
    /// 上一次执行 `reset` 指令时的文件修改戳+内容指纹（防止同一份 `reset` 文件每 200ms 反复清零计数）
    last_reset_stamp: AtomicU64,
    /// 上一次应用单 Hook 热控制指令（`probe`/`trace`/`enable`/`disable`）时的文件戳+内容指纹
    last_hook_ctrl_sig: AtomicU64,
    /// 上一次已消费的 `control` 文件指纹（防止未变更的旧 `control` 文件覆盖更新的 `ctrl.shm` / 直接控制指令）
    last_file_ctrl_sig: AtomicU64,
    /// 当前生效的单 Hook 热控制规则快照（用于重放到稍后 `dlopen` / `RegisterNatives` 延迟挂载的 Hook）
    active_hook_overrides: RwLock<Vec<ControlDirective>>,
    /// 进程内 0ms 零延迟共享内存控制页（`<app_cache>/runidbg/ctrl.shm`，供 Frida 等同进程脚本免导出符号联动）
    control_shm: RwLock<Option<Arc<ControlShm>>>,
    /// 快路径标志：是否已挂载 `ctrl.shm`
    has_shm_control: AtomicBool,
    /// 上一次已消费的 `ctrl.shm` 序列号
    last_shm_seq: AtomicU64,
    /// 直接编程控制指令单调序列号（供 `apply_control_directive_now` / `runidbg_agent_control`）
    direct_ctrl_seq: AtomicU64,
    /// 最近一次生效的控制源（`CTRL_SRC_*`），用于防止删除旧 `control` 文件误覆盖活跃 `ctrl.shm`/直接控制态
    last_control_source: AtomicU8,
    /// 串行化跨通道控制指令应用（仅在真正存在新指令的慢路径加锁，热路径完全无锁）
    control_apply_lock: Mutex<()>,
    /// 累计已通过 `trace_sink` 输出的 `.rtrace` 份数（供状态观测）
    emitted_trace_count: AtomicU64,
}

static GLOBAL_RUNTIME: OnceLock<HybridRuntime> = OnceLock::new();

impl HybridRuntime {
    pub fn global() -> &'static HybridRuntime {
        GLOBAL_RUNTIME.get_or_init(HybridRuntime::new)
    }

    fn new() -> Self {
        Self {
            config: RwLock::new(HybridConfig::default()),
            router: Arc::new(RwLock::new(MemoryRouter::new())),
            hook_mgr: Mutex::new(InlineHookManager::new()),
            hooks: RwLock::new(HashMap::new()),
            next_hook_id: AtomicU64::new(1),
            trace_sink: RwLock::new(None),
            svc_handler: RwLock::new(None),
            recording_enabled: AtomicBool::new(true),
            control_file_path: RwLock::new(None),
            control_poller: RwLock::new(None),
            has_control_source: AtomicBool::new(false),
            last_control_poll_ms: AtomicU64::new(0),
            control_poll_in_flight: AtomicBool::new(false),
            saw_local_control: AtomicBool::new(false),
            saw_remote_control: AtomicBool::new(false),
            last_reset_stamp: AtomicU64::new(0),
            last_hook_ctrl_sig: AtomicU64::new(0),
            last_file_ctrl_sig: AtomicU64::new(0),
            active_hook_overrides: RwLock::new(Vec::new()),
            control_shm: RwLock::new(None),
            has_shm_control: AtomicBool::new(false),
            last_shm_seq: AtomicU64::new(0),
            direct_ctrl_seq: AtomicU64::new(0),
            last_control_source: AtomicU8::new(CTRL_SRC_NONE),
            control_apply_lock: Mutex::new(()),
            emitted_trace_count: AtomicU64::new(0),
        }
    }

    pub fn set_config(&self, cfg: HybridConfig) {
        let initial_recording = !cfg.start_paused;
        let custom_ctrl = if cfg.control_file.trim().is_empty() {
            None
        } else {
            Some(PathBuf::from(cfg.control_file.trim()))
        };
        if let Ok(mut guard) = self.config.write() {
            *guard = cfg;
        }
        self.recording_enabled
            .store(initial_recording, Ordering::Release);
        self.saw_local_control.store(false, Ordering::Release);
        self.saw_remote_control.store(false, Ordering::Release);
        self.last_reset_stamp.store(0, Ordering::Release);
        self.last_hook_ctrl_sig.store(0, Ordering::Release);
        self.last_file_ctrl_sig.store(0, Ordering::Release);
        self.last_control_source
            .store(CTRL_SRC_NONE, Ordering::Release);
        if let Ok(mut ov) = self.active_hook_overrides.write() {
            ov.clear();
        }
        self.last_control_poll_ms.store(0, Ordering::Release);
        self.set_control_file(custom_ctrl);
    }

    pub fn config(&self) -> HybridConfig {
        self.config.read().map(|c| c.clone()).unwrap_or_default()
    }

    /// 设置/读取当前录制开关状态（支持编程式启停）
    #[inline]
    pub fn set_recording(&self, enabled: bool) -> bool {
        let prev = self.recording_enabled.swap(enabled, Ordering::AcqRel);
        if prev != enabled {
            crate::android::log_info(&format!(
                "recording switch -> {}",
                if enabled { "ON" } else { "OFF" }
            ));
        }
        prev
    }

    #[inline]
    pub fn start_recording(&self) {
        self.set_recording(true);
    }

    #[inline]
    pub fn stop_recording(&self) {
        self.set_recording(false);
    }

    #[inline(always)]
    pub fn is_recording(&self) -> bool {
        self.recording_enabled.load(Ordering::Acquire)
    }

    /// 重置全部 Hook 的命中配额计数器：
    /// 使用原子 `fetch_min(skip_hits)`，无 TOCTOU 竞态地保留已越过的 `skip_hits` 并立即恢复下一轮 `max_hits` 配额。
    pub fn reset_hit_counts(&self) {
        if let Ok(map) = self.hooks.read() {
            for entry in map.values() {
                entry.hit_count.fetch_min(entry.skip_hits, Ordering::AcqRel);
                entry.probe_hits.store(0, Ordering::Release);
                if let Ok(mut seen) = entry.seen_unique.lock() {
                    seen.clear();
                }
            }
        }
    }

    /// 读取指定 Hook 在轻量探针模式下的命中次数（主要用于状态观测与单元测试）
    pub fn hook_probe_hits(&self, hook_id: u64) -> u64 {
        self.hooks
            .read()
            .ok()
            .and_then(|m| {
                m.get(&hook_id)
                    .map(|e| e.probe_hits.load(Ordering::Acquire))
            })
            .unwrap_or(0)
    }

    /// 运行期按名称子串（或 `"*"` 匹配全部）热切换 Hook 模式（`probe_only = true` 为仅探针，`false` 为全量录制）
    pub fn set_hooks_probe_mode(&self, pattern: &str, probe_only: bool) -> usize {
        let mut matched = 0usize;
        if let Ok(map) = self.hooks.read() {
            for entry in map.values() {
                if hook_name_matches_pattern(&entry.name, pattern) {
                    let prev = entry.probe_only.swap(probe_only, Ordering::AcqRel);
                    if prev && !probe_only {
                        // 从 probe 切回 trace 时顺手重置该 Hook 命中计数与去重集合，确保立刻产出轨迹
                        entry.hit_count.fetch_min(entry.skip_hits, Ordering::AcqRel);
                        if let Ok(mut seen) = entry.seen_unique.lock() {
                            seen.clear();
                        }
                    } else if !prev && probe_only {
                        // 从 trace 切回 probe 时顺手清零 probe_hits，避免显式 max_hits 探针被旧计数静默拦截
                        entry.probe_hits.store(0, Ordering::Release);
                    }
                    matched += 1;
                }
            }
        }
        matched
    }

    /// 运行期按名称子串（或 `"*"` 匹配全部）热启用/停用 Hook
    pub fn set_hooks_enabled(&self, pattern: &str, enabled: bool) -> usize {
        let mut matched = 0usize;
        if let Ok(map) = self.hooks.read() {
            for entry in map.values() {
                if hook_name_matches_pattern(&entry.name, pattern) {
                    entry.user_disabled.store(!enabled, Ordering::Release);
                    matched += 1;
                }
            }
        }
        matched
    }

    /// 设置本地控制开关文件路径（例如 `<app_cache>/runidbg/control`）
    pub fn set_control_file(&self, path: Option<PathBuf>) {
        if let Ok(mut guard) = self.control_file_path.write() {
            *guard = path;
        }
        self.refresh_control_source_flag();
    }

    /// 设置远端控制开关轮询回调（如 Root Companion `CMD_POLL_CONTROL`）
    pub fn set_control_poller(&self, poller: Option<ControlPoller>) {
        if let Ok(mut guard) = self.control_poller.write() {
            *guard = poller;
        }
        self.refresh_control_source_flag();
    }

    fn refresh_control_source_flag(&self) {
        let has_file = self
            .control_file_path
            .read()
            .map(|g| g.is_some())
            .unwrap_or(false);
        let has_poller = self
            .control_poller
            .read()
            .map(|g| g.is_some())
            .unwrap_or(false);
        self.has_control_source
            .store(has_file || has_poller, Ordering::Release);
    }

    /// 挂载进程内 0ms 零延迟共享内存控制页（如 `<app_cache>/runidbg/ctrl.shm`）
    pub fn attach_control_shm(&self, path: &Path) -> std::io::Result<Arc<ControlShm>> {
        self.attach_control_shm_with_mode(path, true)
    }

    /// 挂载进程内共享内存控制页；`consume_existing == false` 时跳过已提交历史 seq（用于 `agent_init` 重配置）
    pub fn attach_control_shm_with_mode(
        &self,
        path: &Path,
        consume_existing: bool,
    ) -> std::io::Result<Arc<ControlShm>> {
        let shm = Arc::new(ControlShm::open_or_create(path)?);
        let init_seq = if consume_existing {
            0
        } else {
            shm.current_committed_seq()
        };
        if let Ok(mut guard) = self.control_shm.write() {
            self.last_shm_seq.store(init_seq, Ordering::Release);
            *guard = Some(Arc::clone(&shm));
            self.has_shm_control.store(true, Ordering::Release);
        }
        if consume_existing {
            self.poll_shm_control();
        }
        Ok(shm)
    }

    /// 卸载进程内共享内存控制页
    pub fn detach_control_shm(&self) {
        self.has_shm_control.store(false, Ordering::Release);
        if let Ok(mut guard) = self.control_shm.write() {
            *guard = None;
            self.last_shm_seq.store(0, Ordering::Release);
        }
    }

    /// 0ms 原子检查共享内存控制页是否有新指令（无变更时仅 1 次原子读、零 syscall；
    /// 有变更时在 `control_apply_lock` 下严格单调递增 `last_shm_seq` 并串行应用指令，杜绝乱序回退）
    #[inline]
    pub fn poll_shm_control(&self) {
        if !self.has_shm_control.load(Ordering::Acquire) {
            return;
        }
        let has_newer = {
            let Ok(guard) = self.control_shm.try_read() else {
                return;
            };
            let Some(shm) = guard.as_ref() else {
                return;
            };
            let last = self.last_shm_seq.load(Ordering::Acquire);
            shm.current_committed_seq() > last
        };
        if !has_newer {
            return;
        }
        let Ok(_apply_guard) = self.control_apply_lock.lock() else {
            return;
        };
        let Some((seq, cmd)) = ({
            let Ok(guard) = self.control_shm.read() else {
                return;
            };
            let Some(shm) = guard.as_ref() else {
                return;
            };
            let last = self.last_shm_seq.load(Ordering::Acquire);
            shm.try_read_if_newer(last)
        }) else {
            return;
        };
        let prev = self.last_shm_seq.load(Ordering::Acquire);
        if seq <= prev {
            return;
        }
        self.last_shm_seq.store(seq, Ordering::Release);
        self.last_control_source
            .store(CTRL_SRC_SHM, Ordering::Release);
        // 用高位区分 shm seq 与文件 mtime，确保跨通道绝不撞指纹
        self.apply_present_directive(seq | (1u64 << 62), &cmd);
    }

    /// 立即同步应用一条控制指令文本（供 Frida Agent C ABI `runidbg_agent_control` 与编程式调用）
    pub fn apply_control_directive_now(&self, content: &str) -> bool {
        if parse_control_directives(content).is_empty() {
            return false;
        }
        let Ok(_apply_guard) = self.control_apply_lock.lock() else {
            return false;
        };
        let seq = self.direct_ctrl_seq.fetch_add(1, Ordering::AcqRel) + 1;
        self.last_control_source
            .store(CTRL_SRC_DIRECT, Ordering::Release);
        self.apply_present_directive(seq | (1u64 << 63), content);
        true
    }

    /// 返回当前已挂载的活跃 Hook 数量
    pub fn armed_hook_count(&self) -> usize {
        self.hooks.read().map(|m| m.len()).unwrap_or(0)
    }

    /// 返回累计已输出的 `.rtrace` 份数
    pub fn emitted_trace_count(&self) -> u64 {
        self.emitted_trace_count.load(Ordering::Acquire)
    }

    /// 检查某个规范 PC 上是否已挂载活跃 Inline Hook（跨平台防重复挂钩）
    pub fn has_hook_at_pc(&self, target_pc: u64) -> bool {
        let canonical = untag_tbi(target_pc);
        self.hooks
            .read()
            .map(|m| {
                m.values().any(|e| {
                    !e.disabled.load(Ordering::Acquire) && untag_tbi(e.target_pc) == canonical
                })
            })
            .unwrap_or(false)
    }

    /// 节流轮询录制控制开关（先 0ms 无锁检查 `ctrl.shm`，再按 `CONTROL_POLL_INTERVAL_MS` 节流检查文件/IPC）
    #[inline]
    pub fn poll_recording_switch(&self) {
        self.poll_shm_control();
        if !self.has_control_source.load(Ordering::Acquire) {
            return;
        }
        let now = monotonic_millis();
        if now != 0 {
            let last = self.last_control_poll_ms.load(Ordering::Acquire);
            if last != 0 && now.saturating_sub(last) < CONTROL_POLL_INTERVAL_MS {
                return;
            }
        }
        if self
            .control_poll_in_flight
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        self.poll_recording_switch_inner();
        let finished_now = monotonic_millis();
        if finished_now != 0 {
            self.last_control_poll_ms
                .store(finished_now, Ordering::Release);
        }
        self.control_poll_in_flight.store(false, Ordering::Release);
    }

    /// 立即同步轮询一次录制控制开关（绕过 200ms 节流，适用于初始化与单元测试）
    pub fn poll_recording_switch_now(&self) {
        self.poll_shm_control();
        if !self.has_control_source.load(Ordering::Acquire) {
            return;
        }
        if self
            .control_poll_in_flight
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        self.poll_recording_switch_inner();
        let finished_now = monotonic_millis();
        if finished_now != 0 {
            self.last_control_poll_ms
                .store(finished_now, Ordering::Release);
        }
        self.control_poll_in_flight.store(false, Ordering::Release);
    }

    fn apply_file_control_if_changed(&self, stamp: u64, content: &str) {
        let Ok(_apply_guard) = self.control_apply_lock.lock() else {
            return;
        };
        let sig = compute_control_sig(stamp, content);
        let prev = self.last_file_ctrl_sig.swap(sig, Ordering::AcqRel);
        if prev != sig {
            self.last_control_source
                .store(CTRL_SRC_FILE, Ordering::Release);
            self.apply_present_directive(stamp, content);
        }
    }

    fn poll_recording_switch_inner(&self) {
        let local_path = self.control_file_path.read().ok().and_then(|g| g.clone());
        let local_snap = local_path.as_deref().and_then(read_local_control_file);
        let poller = self.control_poller.read().ok().and_then(|g| g.clone());
        let remote_state = poller.map(|f| f());

        match (local_snap, remote_state) {
            (
                Some((ls, lc)),
                Some(ControlPollState::Present {
                    stamp: rs,
                    content: rc,
                }),
            ) => {
                self.saw_local_control.store(true, Ordering::Release);
                self.saw_remote_control.store(true, Ordering::Release);
                // 两端控制文件均存在时按较新 mtime 择优，避免旧的 app_cache/control 永久遮蔽 Root control
                if rs != 0 && (ls == 0 || rs > ls) {
                    self.apply_file_control_if_changed(rs, &rc);
                } else {
                    self.apply_file_control_if_changed(ls, &lc);
                }
            }
            (Some((ls, lc)), remote_other) => {
                self.saw_local_control.store(true, Ordering::Release);
                if matches!(remote_other, Some(ControlPollState::Absent) | None) {
                    self.saw_remote_control.store(false, Ordering::Release);
                }
                self.apply_file_control_if_changed(ls, &lc);
            }
            (
                None,
                Some(ControlPollState::Present {
                    stamp: rs,
                    content: rc,
                }),
            ) => {
                self.saw_local_control.store(false, Ordering::Release);
                self.saw_remote_control.store(true, Ordering::Release);
                self.apply_file_control_if_changed(rs, &rc);
            }
            (None, Some(ControlPollState::Busy)) => {
                let local_was_seen = self.saw_local_control.swap(false, Ordering::AcqRel);
                if local_was_seen && !self.saw_remote_control.load(Ordering::Acquire) {
                    self.clear_control_file_state();
                }
            }
            (None, Some(ControlPollState::Absent) | None) => {
                let local_was_seen = self.saw_local_control.swap(false, Ordering::AcqRel);
                let remote_was_seen = self.saw_remote_control.swap(false, Ordering::AcqRel);
                if local_was_seen || remote_was_seen {
                    self.clear_control_file_state();
                }
            }
        }
    }

    fn clear_control_file_state(&self) {
        let Ok(_apply_guard) = self.control_apply_lock.lock() else {
            return;
        };
        self.last_file_ctrl_sig.store(0, Ordering::Release);
        // 仅当最近一次生效的控制源来自 `control` 文件时才还原默认值；
        // 若用户已通过 `ctrl.shm` 或 `runidbg_agent_control` 接管控制，清理旧 `control` 文件绝不破坏活跃 Frida 会话！
        let prev_src = self.last_control_source.load(Ordering::Acquire);
        if prev_src != CTRL_SRC_FILE && prev_src != CTRL_SRC_NONE {
            return;
        }
        self.last_control_source
            .store(CTRL_SRC_NONE, Ordering::Release);
        self.last_reset_stamp.store(0, Ordering::Release);
        self.last_hook_ctrl_sig.store(0, Ordering::Release);
        if let Ok(mut ov) = self.active_hook_overrides.write() {
            ov.clear();
        }
        // 同步还原全部已挂载 Hook 的 probe_only / user_disabled 到 config.json 默认值，避免控制文件删除后脑裂
        if let Ok(map) = self.hooks.read() {
            for entry in map.values() {
                entry
                    .probe_only
                    .store(entry.filter.probe_only, Ordering::Release);
                entry.user_disabled.store(false, Ordering::Release);
            }
        }
        self.set_recording(!self.config().start_paused);
    }

    fn apply_present_directive(&self, stamp: u64, content: &str) {
        let directives = parse_control_directives(content);
        if directives.is_empty() {
            return;
        }
        let sig = compute_control_sig(stamp, content);
        let hook_ctrl_is_new = self.last_hook_ctrl_sig.load(Ordering::Acquire) != sig;
        let new_hook_overrides: Vec<ControlDirective> = directives
            .iter()
            .filter(|d| {
                matches!(
                    d,
                    ControlDirective::SetHookMode { .. } | ControlDirective::SetHookEnabled { .. }
                )
            })
            .cloned()
            .collect();
        let saw_hook_ctrl = !new_hook_overrides.is_empty();
        // 先写入 active_hook_overrides 再遍历 self.hooks，关闭与并发 install_hook_with_options 的竞态窗口
        if saw_hook_ctrl && hook_ctrl_is_new {
            if let Ok(mut ov) = self.active_hook_overrides.write() {
                if ov.len() + new_hook_overrides.len() > 32 {
                    let drop_n = ((ov.len() + new_hook_overrides.len()) - 32).min(ov.len());
                    ov.drain(0..drop_n);
                }
                ov.extend(new_hook_overrides);
            }
            self.last_hook_ctrl_sig.store(sig, Ordering::Release);
        } else if !saw_hook_ctrl {
            self.last_hook_ctrl_sig.store(0, Ordering::Release);
        }

        let mut saw_reset = false;
        for dir in directives {
            match dir {
                ControlDirective::Start => {
                    self.set_recording(true);
                }
                ControlDirective::Stop => {
                    self.set_recording(false);
                }
                ControlDirective::ResetAndStart => {
                    saw_reset = true;
                    let prev = self.last_reset_stamp.swap(sig, Ordering::AcqRel);
                    if prev != sig {
                        self.reset_hit_counts();
                        crate::android::log_info(
                            "recording switch -> RESET hit_counts + ON (control)",
                        );
                    }
                    self.set_recording(true);
                }
                ControlDirective::SetHookMode {
                    pattern,
                    probe_only,
                } => {
                    if hook_ctrl_is_new {
                        let n = self.set_hooks_probe_mode(&pattern, probe_only);
                        crate::android::log_info(&format!(
                            "hook control -> mode={} pattern=`{pattern}` matched={n}",
                            if probe_only { "probe" } else { "trace" }
                        ));
                    }
                }
                ControlDirective::SetHookEnabled { pattern, enabled } => {
                    if hook_ctrl_is_new {
                        let n = self.set_hooks_enabled(&pattern, enabled);
                        crate::android::log_info(&format!(
                            "hook control -> enabled={enabled} pattern=`{pattern}` matched={n}"
                        ));
                    }
                }
            }
        }
        if !saw_reset {
            self.last_reset_stamp.store(0, Ordering::Release);
        }
    }

    pub fn set_trace_sink(&self, sink: Option<TraceSinkCallback>) {
        if let Ok(mut guard) = self.trace_sink.write() {
            *guard = sink;
        }
    }

    pub fn set_svc_handler(&self, handler: Option<SvcHandler>) {
        if let Ok(mut guard) = self.svc_handler.write() {
            *guard = handler;
        }
    }

    #[allow(dead_code)]
    pub(crate) fn svc_handler(&self) -> Option<SvcHandler> {
        self.svc_handler.read().ok().and_then(|g| g.clone())
    }

    pub fn router(&self) -> Arc<RwLock<MemoryRouter>> {
        Arc::clone(&self.router)
    }

    pub fn register_emulated_module(
        &self,
        name: impl Into<String>,
        base: u64,
        end: u64,
        rx_ranges: Vec<(u64, u64)>,
    ) {
        if let Ok(mut r) = self.router.write() {
            r.register_emulated_module(name, base, end, rx_ranges);
        }
        invalidate_host_region_cache();
    }

    /// 两阶段无竞态安装混合模拟 Inline Hook：
    /// 1. `prepare_install` 构造干净 Shadow Page 与跳板（暂不改写目标代码）；
    /// 2. 先注册 Shadow Page 与 `HookEntry`；
    /// 3. `commit_install` 写入实时 16B 跳转（失败则自动回滚 `HookEntry`）。
    pub fn install_hook(
        &self,
        name: impl Into<String>,
        target_pc: u64,
        module_base: u64,
        max_hits: Option<u64>,
        target_is_jit: bool,
    ) -> Result<u64, String> {
        self.install_hook_with_backend(name, target_pc, module_base, max_hits, target_is_jit, None)
    }

    /// 安装单个目标函数 Inline Hook，并允许按 Hook 覆写执行后端（例如 `JNI_OnLoad` 走 `Unicorn`、核心算法走 `Qbdi`）
    pub fn install_hook_with_backend(
        &self,
        name: impl Into<String>,
        target_pc: u64,
        module_base: u64,
        max_hits: Option<u64>,
        target_is_jit: bool,
        backend_override: Option<TraceBackend>,
    ) -> Result<u64, String> {
        self.install_hook_with_options(
            name,
            target_pc,
            module_base,
            max_hits,
            target_is_jit,
            backend_override,
            HookFilterSpec::default(),
        )
    }

    /// 安装单个目标函数 Inline Hook（完整选项：单 Hook 后端覆写 + 轻量级寄存器过滤/去重）
    #[allow(clippy::too_many_arguments)]
    pub fn install_hook_with_options(
        &self,
        name: impl Into<String>,
        target_pc: u64,
        module_base: u64,
        max_hits: Option<u64>,
        target_is_jit: bool,
        backend_override: Option<TraceBackend>,
        filter: HookFilterSpec,
    ) -> Result<u64, String> {
        let hook_id = self.next_hook_id.fetch_add(1, Ordering::Relaxed);
        let cfg_snap = self.config();
        let effective_max_hits = max_hits
            .or_else(|| filter.max_hits.map(|m| m as u64))
            .unwrap_or(cfg_snap.max_hits as u64);
        let effective_skip_hits = cfg_snap.skip_hits as u64;

        let mut mgr = self
            .hook_mgr
            .lock()
            .map_err(|_| "InlineHookManager 锁中毒".to_string())?;

        // Phase 1: 准备跳板与干净 Shadow Page
        let prepared = mgr.prepare_install(hook_id, target_pc, target_is_jit)?;

        // Phase 2: 在写入实时代码补丁之前，先注册 Shadow Page 与 HookEntry
        if let Ok(mut router) = self.router.write() {
            for (page, pristine) in &prepared.shadow_pages {
                router.register_shadow_page(*page, Arc::clone(pristine));
            }
        }
        let hook_name = name.into();
        let mut initial_probe_only = filter.probe_only;
        let mut initial_user_disabled = false;
        // 重放当前生效的热控制规则，确保预置控制文件与延迟 `dlopen` / `RegisterNatives` 挂载的 Hook 立即生效
        if let Ok(ov) = self.active_hook_overrides.read() {
            for dir in ov.iter() {
                match dir {
                    ControlDirective::SetHookMode {
                        pattern,
                        probe_only,
                    } if hook_name_matches_pattern(&hook_name, pattern) => {
                        initial_probe_only = *probe_only;
                    }
                    ControlDirective::SetHookEnabled { pattern, enabled }
                        if hook_name_matches_pattern(&hook_name, pattern) =>
                    {
                        initial_user_disabled = !*enabled;
                    }
                    _ => {}
                }
            }
        }
        let entry = Arc::new(HookEntry {
            hook_id,
            name: hook_name,
            target_pc: prepared.target_pc,
            module_base,
            fallback_addr: prepared.fallback_addr,
            fallback_body_end: prepared.fallback_body_end,
            fallback_len: prepared.fallback_len,
            reloc_spans: prepared.reloc_spans.clone(),
            backend_override,
            filter,
            seen_unique: Mutex::new(HashSet::new()),
            skip_hits: effective_skip_hits,
            max_hits: effective_max_hits,
            hit_count: AtomicU64::new(0),
            probe_hits: AtomicU64::new(0),
            probe_only: AtomicBool::new(initial_probe_only),
            user_disabled: AtomicBool::new(initial_user_disabled),
            disabled: AtomicBool::new(false),
        });
        if let Ok(mut map) = self.hooks.write() {
            map.insert(hook_id, entry);
        }
        // 在写入 hooks 表后再递增一次 router.epoch，确保所有缓存活跃 Hook 集合的 QBDI VM 同步纳入新跳板区间
        if let Ok(mut router) = self.router.write() {
            router.bump_epoch();
        }

        // Phase 3: 写入实时 16B 跳转（若失败则回滚 hooks 表）
        if let Err(err) = mgr.commit_install(prepared) {
            if let Ok(mut map) = self.hooks.write() {
                map.remove(&hook_id);
            }
            if let Ok(mut router) = self.router.write() {
                router.bump_epoch();
            }
            return Err(err);
        }

        Ok(hook_id)
    }

    /// 无竞态卸载单个 Hook：先置 `disabled` 让在途调用尾跳回退 -> 恢复原始字节 -> 移除表项
    pub fn uninstall_hook(&self, hook_id: u64) -> Result<(), String> {
        let mut target_pc_to_release: Option<u64> = None;
        if let Ok(map) = self.hooks.read() {
            if let Some(entry) = map.get(&hook_id) {
                entry.disabled.store(true, Ordering::Release);
                target_pc_to_release = Some(entry.target_pc);
            }
        }
        let res = {
            let mut mgr = self
                .hook_mgr
                .lock()
                .map_err(|_| "InlineHookManager 锁中毒".to_string())?;
            mgr.uninstall(hook_id)
        };
        if res.is_ok() {
            // 双重纪元屏障：移除前 bump 阻止旧缓存跳转已卸载 hook_id，移除后再次 bump 确保
            // 任何并发观测到最新 epoch 的 QBDI 线程绝不会在快照中残留已被移除的 Hook！
            if let Ok(mut router) = self.router.write() {
                router.bump_epoch();
            }
            if let Ok(mut map) = self.hooks.write() {
                map.remove(&hook_id);
            }
            if let Ok(mut router) = self.router.write() {
                router.bump_epoch();
            }
            #[cfg(any(target_os = "android", target_os = "linux"))]
            if let Some(pc) = target_pc_to_release {
                crate::android::linker::runtime::release_armed_pc(pc);
            }
            #[cfg(not(any(target_os = "android", target_os = "linux")))]
            let _ = target_pc_to_release;
        }
        res
    }

    /// 快照当前全部已登记 Hook（含卸载进行中尚未移除的项，因 `fallback_addr` 在 `ExecutableArena` 中
    /// 始终有效，可彻底消除 `uninstall_hook` 并发卸载窗口内的 QBDI 重定向空洞）
    #[allow(dead_code)]
    pub(crate) fn snapshot_active_hooks(&self) -> Vec<Arc<HookEntry>> {
        self.hooks
            .read()
            .map(|map| map.values().cloned().collect())
            .unwrap_or_default()
    }

    /// 卸载全部 Hook 并清空路由状态（供测试隔离清理）
    pub fn reset_for_tests(&self) -> Result<(), String> {
        if let Ok(map) = self.hooks.read() {
            for entry in map.values() {
                entry.disabled.store(true, Ordering::Release);
            }
        }
        {
            let mut mgr = self
                .hook_mgr
                .lock()
                .map_err(|_| "InlineHookManager 锁中毒".to_string())?;
            mgr.uninstall_all()?;
        }
        if let Ok(mut map) = self.hooks.write() {
            map.clear();
        }
        #[cfg(any(target_os = "android", target_os = "linux"))]
        crate::android::linker::runtime::clear_armed_pcs();
        if let Ok(mut r) = self.router.write() {
            r.clear_emulated_modules();
            r.clear_shadow_pages();
        }
        invalidate_host_region_cache();
        self.set_trace_sink(None);
        self.set_svc_handler(None);
        self.set_control_file(None);
        self.set_control_poller(None);
        self.detach_control_shm();
        self.emitted_trace_count.store(0, Ordering::Release);
        self.set_config(HybridConfig::default());
        Ok(())
    }

    /// 汇编跳板统一分发入口：返回 `0` 表示已完成模拟，返回非 `0` 表示零开销尾跳转至回退地址
    fn dispatch_hook(&self, ctx: &mut SavedNativeContext) -> u64 {
        let entry = {
            let Ok(map) = self.hooks.read() else {
                // 绝不把入口 X0 (JNIEnv*) 当返回值泄露给调用方
                ctx.x[..9].fill(0);
                ctx.q[..8].fill([0, 0]);
                return 0;
            };
            map.get(&ctx.hook_id).cloned()
        };
        let Some(entry) = entry else {
            ctx.x[..9].fill(0);
            ctx.q[..8].fill([0, 0]);
            return 0;
        };

        if entry.disabled.load(Ordering::Acquire) {
            return entry.fallback_addr;
        }

        // 在外层非重入上下文下节流轮询控制开关（以 ActiveHookGuard 防护 poller 内触发同线程 Hook 死锁）
        if !is_thread_reentrant_or_in_cxa_init() {
            let _poll_guard = ActiveHookGuard::enter();
            self.poll_recording_switch();
        }
        if !self.is_recording() || entry.user_disabled.load(Ordering::Acquire) {
            return entry.fallback_addr;
        }

        // 无状态寄存器过滤（纯寄存器运算，零重入风险）
        if !entry.filter.matches_clauses(&ctx.x) {
            return entry.fallback_addr;
        }
        // 内存/字符串入口触发过滤（需访问宿主页/pipe2，加 ActiveHookGuard 重入防护避免 Hook libc/malloc 时无限递归）
        if !entry.filter.mem_clauses.is_empty() || entry.filter.str_contains.is_some() {
            if is_thread_reentrant_or_in_cxa_init() {
                return entry.fallback_addr;
            }
            let _filter_guard = ActiveHookGuard::enter();
            if !matches_host_memory_filters(&entry.filter, &ctx.x) {
                return entry.fallback_addr;
            }
        }

        // 轻量命中探针模式（`"mode": "probe"` 或运行期控制指令 `probe <pat>`）：
        // 在 trace 配额之前独立处理，既不消耗 `hit_count`，也不受默认 `max_hits=4` 静默截断；
        // 仅当单 Hook 显式配置了 `filter.max_hits > 0` 时对 `probe_hits` 做上限保护，并全程持有 ActiveHookGuard 防递归重入。
        if entry.probe_only.load(Ordering::Acquire) {
            if is_thread_reentrant_or_in_cxa_init() {
                return entry.fallback_addr;
            }
            let _probe_guard = ActiveHookGuard::enter();
            if let Some(probe_cap) = entry.filter.max_hits.filter(|&m| m > 0) {
                let mut cur = entry.probe_hits.load(Ordering::Relaxed);
                loop {
                    if cur >= probe_cap as u64 {
                        return entry.fallback_addr;
                    }
                    match entry.probe_hits.compare_exchange_weak(
                        cur,
                        cur + 1,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    ) {
                        Ok(_) => {
                            let probe_seq = cur + 1;
                            emit_probe_log(&entry, ctx, probe_seq);
                            return entry.fallback_addr;
                        }
                        Err(actual) => cur = actual,
                    }
                }
            } else {
                let probe_seq = entry.probe_hits.fetch_add(1, Ordering::Relaxed) + 1;
                emit_probe_log(&entry, ctx, probe_seq);
                return entry.fallback_addr;
            }
        }

        // 无锁热路径快退：超出 skip_hits + max_hits 配额后不再克隆 HybridConfig 或做原子 RMW
        let total_budget = if entry.max_hits > 0 {
            entry.skip_hits.saturating_add(entry.max_hits)
        } else {
            0
        };
        if total_budget > 0 && entry.hit_count.load(Ordering::Relaxed) >= total_budget {
            return entry.fallback_addr;
        }

        let cfg = self.config();

        // 重入与静态初始化期防护：若当前线程已存在未退出的外层 Hook 或正处于未完成的
        // C++ `__cxa_guard_acquire` 静态初始化中，直接走原生回退，不消耗命中配额，
        // 彻底避免破坏静态初始化一次性保证触发 recursive initialization abort！
        if cfg.skip_reentrant && is_thread_reentrant_or_in_cxa_init() {
            return entry.fallback_addr;
        }

        // 先处理 `skip_hits` 阶段（在 `unique_reg` 去重登记之前，避免被跳过的首次调用污染 `seen_unique` 导致后续永远不录）
        if entry.skip_hits > 0 {
            let mut cur = entry.hit_count.load(Ordering::Relaxed);
            while cur < entry.skip_hits {
                match entry.hit_count.compare_exchange_weak(
                    cur,
                    cur + 1,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        if !cfg.skip_reentrant || is_process_mte_enabled() {
                            return entry.fallback_addr;
                        }
                        let _active_guard = ActiveHookGuard::enter();
                        execute_native_fallback_call(ctx, entry.fallback_addr);
                        return 0;
                    }
                    Err(actual) => cur = actual,
                }
            }
        }

        // 有状态寄存器取值去重（如 `unique_reg: "w2"` 仅录未见过的 cmd_id）：
        // 若该取值已录制过或达到 4096 槽位上限，直接原生回退且不消耗 hit_count 配额。
        let unique_inserted = if let Some(ureg) = entry.filter.unique_reg {
            let key_val = ureg.read_from(&ctx.x);
            let is_new = entry
                .seen_unique
                .lock()
                .map(|mut seen| seen.len() < 4096 && seen.insert(key_val))
                .unwrap_or(false);
            if !is_new {
                return entry.fallback_addr;
            }
            Some(key_val)
        } else {
            None
        };

        // 原子申请配额（CAS 避免超出配额时无效递增；若并发抢占配额失败则回滚 `seen_unique` 避免永久吞掉该键值）
        let prev_hits = if total_budget > 0 {
            let mut cur = entry.hit_count.load(Ordering::Relaxed);
            loop {
                if cur >= total_budget {
                    if let Some(kv) = unique_inserted {
                        if let Ok(mut seen) = entry.seen_unique.lock() {
                            seen.remove(&kv);
                        }
                    }
                    return entry.fallback_addr;
                }
                match entry.hit_count.compare_exchange_weak(
                    cur,
                    cur + 1,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => break cur,
                    Err(actual) => cur = actual,
                }
            }
        } else {
            entry.hit_count.fetch_add(1, Ordering::Relaxed)
        };
        let hit_index = prev_hits.saturating_sub(entry.skip_hits) + 1;

        let trace_level = cfg.trace_level;
        let trace_capacity = if cfg.max_insns == 0 {
            DEFAULT_UNLIMITED_TRACE_CAPACITY
        } else {
            cfg.max_insns.max(1024)
        };

        let _active_guard = ActiveHookGuard::enter();
        ctx.target_pc = entry.target_pc;
        let orig_x0 = ctx.x[0];

        // 双后端调度：支持全局配置 + 单 Hook 覆写（例如 JNI_OnLoad 走 Unicorn、热点导出走 QBDI）；
        // 若配置为 `qbdi` 但未编入 `qbdi` feature，打印一次性错误日志并自动降级为 `unicorn`。
        let effective_backend = entry.backend_override.unwrap_or(cfg.backend);
        let use_qbdi = match effective_backend {
            TraceBackend::Unicorn => false,
            TraceBackend::Qbdi => {
                if crate::qbdi::is_qbdi_compiled() {
                    true
                } else {
                    static WARNED_NO_QBDI: AtomicBool = AtomicBool::new(false);
                    if !WARNED_NO_QBDI.swap(true, Ordering::Relaxed) {
                        crate::android::log_error(
                            "config.backend=qbdi requested, but this build does not include the `qbdi` feature; falling back to `unicorn` backend",
                        );
                    }
                    false
                }
            }
        };

        let run_result = if use_qbdi {
            crate::qbdi::run_qbdi_call(self, ctx, &entry, hit_index, &cfg, trace_capacity)
        } else {
            let lease = match EngineLease::acquire(
                Arc::clone(&self.router),
                trace_level,
                trace_capacity,
                cfg.max_reentry_depth.max(1),
            ) {
                Ok(Some(lease)) => lease,
                Ok(None) | Err(_) => {
                    // 超过最大重入深度、TLS 析构期或 Unicorn 初始化失败：无损回退原生函数！
                    return entry.fallback_addr;
                }
            };
            self.run_emulated_call(ctx, &entry, hit_index, &cfg, lease)
        };

        match run_result {
            Ok(EmulateOutcome::Completed) => {
                if cfg.shadow_return {
                    // 调试模式「返回值不写回」：ctx 未被改写，优先在持有 _active_guard 下执行原生回退（防递归重入）
                    if cfg.skip_reentrant && !is_process_mte_enabled() {
                        execute_native_fallback_call(ctx, entry.fallback_addr);
                        0
                    } else {
                        entry.fallback_addr
                    }
                } else {
                    0
                }
            }
            Ok(EmulateOutcome::TerminatedByExit) => {
                // 因 SYS_EXIT/SYS_EXIT_GROUP 优雅中断：严禁触发 shadow_return 重跑原函数真正杀进程
                if cfg.shadow_return {
                    ctx.x[..9].fill(0);
                    ctx.q[..8].fill([0, 0]);
                }
                0
            }
            Ok(EmulateOutcome::SkippedFallback) => entry.fallback_addr,
            Err(err) => {
                let use_native_fallback =
                    err.can_fallback_natively || cfg.error_fallback == ErrorFallbackPolicy::Native;
                crate::android::log_error(&format!(
                    "emulate error hook={} hit={} pc=0x{:x} lr=0x{:x} sp=0x{:x} orig_x0=0x{:x} emu_x0=0x{:x} insns={} escapes={} svcs={} no_side_effects={} action={}: {}",
                    entry.name,
                    hit_index,
                    err.pc,
                    err.lr,
                    err.sp,
                    orig_x0,
                    err.emu_x0,
                    err.insns,
                    err.escapes,
                    err.svc_count,
                    err.can_fallback_natively,
                    if use_native_fallback {
                        "fallback_native"
                    } else {
                        "return_null"
                    },
                    err.message
                ));
                if use_native_fallback {
                    // 严禁把未修改的入口 X0（例如 JNIEnv*）冒充 jobject 返回给 ART！
                    // CxaGuardTracker 已在 Err 路径自动回滚未完成守卫；
                    // 若启用 skip_reentrant 且非硬件 MTE，在持有 _active_guard 下原地执行原生回退以防递归重入死循环。
                    if !err.can_fallback_natively && cfg.skip_reentrant && !is_process_mte_enabled()
                    {
                        execute_native_fallback_call(ctx, entry.fallback_addr);
                        0
                    } else {
                        entry.fallback_addr
                    }
                } else {
                    // error_fallback == Null：显式清零返回值寄存器，绝不泄露入口参数 X0（JNIEnv*）
                    ctx.x[..9].fill(0);
                    ctx.q[..8].fill([0, 0]);
                    0
                }
            }
        }
    }

    fn flush_trace_to_sink(
        &self,
        pooled: &PooledEngine,
        entry: &HookEntry,
        hit_index: u64,
        escapes: u64,
        svc_count: u64,
        status: TraceFlushStatus<'_>,
    ) {
        let absorbed = pooled.collect_absorbed_hooks();
        self.flush_tracer_to_sink(
            &pooled.uc.get_data().tracer,
            "unicorn",
            entry,
            hit_index,
            escapes,
            svc_count,
            status,
            &absorbed,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn flush_tracer_to_sink(
        &self,
        tracer: &BinaryTracer,
        backend_name: &str,
        entry: &HookEntry,
        hit_index: u64,
        escapes: u64,
        svc_count: u64,
        status: TraceFlushStatus<'_>,
        absorbed_hooks: &[(String, u64)],
    ) {
        let sink = self.trace_sink.read().ok().and_then(|g| g.clone());
        let Some(sink) = sink else {
            return;
        };
        let absorbed_suffix = if absorbed_hooks.is_empty() {
            String::new()
        } else {
            let joined = absorbed_hooks
                .iter()
                .map(|(n, c)| format!("{n}:{c}"))
                .collect::<Vec<_>>()
                .join(",");
            format!(" absorbed={joined}")
        };
        let note = match status {
            TraceFlushStatus::Ok => format!(
                "hybrid backend={backend_name} hook={} hit={} pc=0x{:x} escapes={} svcs={}{absorbed_suffix}",
                entry.name, hit_index, entry.target_pc, escapes, svc_count
            ),
            TraceFlushStatus::NonlocalNativeReturn => format!(
                "hybrid backend={backend_name} hook={} hit={} pc=0x{:x} escapes={} svcs={} status=NONLOCAL_NATIVE_RETURN{absorbed_suffix}",
                entry.name, hit_index, entry.target_pc, escapes, svc_count
            ),
            TraceFlushStatus::Error(err_msg) => format!(
                "hybrid backend={backend_name} hook={} hit={} pc=0x{:x} escapes={} svcs={} status=ERROR err={}{absorbed_suffix}",
                entry.name, hit_index, entry.target_pc, escapes, svc_count, err_msg
            ),
        };
        let modules: Vec<runidbg_arm64_emu_tracer::tracer::TraceModuleInfo> = self
            .router
            .read()
            .map(|r| {
                r.emulated_modules()
                    .iter()
                    .map(|m| runidbg_arm64_emu_tracer::tracer::TraceModuleInfo {
                        name: m.name.clone(),
                        base: m.base,
                        size: m.end.saturating_sub(m.base),
                    })
                    .collect()
            })
            .unwrap_or_default();
        let opts = TraceArchivePackOptions {
            base_addr: entry.module_base,
            modules,
            note: Some(note.clone()),
            compression_level: 6,
        };
        let packed = match tracer.to_rtrace_bytes(&opts) {
            Ok(v) => Ok(v),
            Err(first_err) => {
                // 若因模块列表过大触发 64 KiB 元数据上限，仅保留命中目标模块重试，绝不静默丢弃 Trace
                crate::android::log_error(&format!(
                    "to_rtrace_bytes failed with full module list ({first_err}); retrying with target module only"
                ));
                let target_only: Vec<_> = opts
                    .modules
                    .into_iter()
                    .filter(|m| m.base == entry.module_base)
                    .take(1)
                    .collect();
                let minimal = TraceArchivePackOptions {
                    base_addr: entry.module_base,
                    modules: target_only,
                    note: Some(note),
                    compression_level: 6,
                };
                tracer.to_rtrace_bytes(&minimal)
            }
        };
        match packed {
            Ok((rtrace_bytes, info)) => {
                self.emitted_trace_count.fetch_add(1, Ordering::AcqRel);
                sink(TraceOutputEvent {
                    hook_id: entry.hook_id,
                    hook_name: entry.name.clone(),
                    hit_index,
                    target_pc: entry.target_pc,
                    module_base: entry.module_base,
                    tid: current_tid(),
                    rtrace_bytes,
                    info,
                    escapes,
                    svc_count,
                    absorbed_hooks: absorbed_hooks.to_vec(),
                });
            }
            Err(err) => {
                crate::android::log_error(&format!(
                    "failed to pack .rtrace for hook={} hit={}: {err}",
                    entry.name, hit_index
                ));
            }
        }
    }

    fn run_emulated_call(
        &self,
        ctx: &mut SavedNativeContext,
        entry: &HookEntry,
        hit_index: u64,
        cfg: &HybridConfig,
        mut lease: EngineLease,
    ) -> Result<EmulateOutcome, EmulateError> {
        let pooled = lease.as_mut();
        pooled.sync_router_epoch();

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

        // 1. 重置内存态 BinaryTracer（零重新分配，并启用入口 X0..X7/SP 快照以便离线 decompile 自动 PASS）
        {
            let cur_epoch = self.router.read().map(|r| r.epoch()).unwrap_or(0);
            if pooled.absorbed_hooks_epoch != cur_epoch {
                let active_hooks = self.snapshot_active_hooks();
                pooled.sync_absorbed_hooks(&active_hooks, cur_epoch);
            }
            let st = pooled.uc.get_data_mut();
            st.tracer.reset_in_memory();
            st.tracer.set_record_entry_regs(true);
            st.tracer.set_active(true);
            st.pending_escape = None;
            st.fatal_error = None;
            st.current_entry_pc = untag_tbi(entry.target_pc);
            st.absorbed_counts.fill(0);
        }

        // 2. 将入口栈参数窗口安全拷贝至独立 1:1 模拟栈顶（硬件 MTE 下经 process_vm_readv 规避跨栈变量颗粒标签 SIGSEGV）
        let emu_sp = pooled.stack.top_addr() - (INCOMING_STACK_ARG_WINDOW as u64);
        let orig_sp_tagged = ctx.sp;
        // SAFETY: emu_sp 位于已分配的 256 KiB 模拟栈内且对齐有效
        let dst_slice =
            unsafe { std::slice::from_raw_parts_mut(emu_sp as *mut u8, INCOMING_STACK_ARG_WINDOW) };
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
                // SAFETY: 非 MTE 进程且 [orig_sp, orig_sp + copy_len) 经宿主 VMA 校验可读
                unsafe {
                    ptr::copy_nonoverlapping(
                        orig_sp_tagged as *const u8,
                        dst_slice.as_mut_ptr(),
                        copy_len,
                    );
                }
            }
        }

        // 3. 将 SavedNativeContext 装填到 Unicorn 寄存器
        // 关键隔离：在 Android/Linux 上将 X18 指向独立 1:1 ShadowCallStack 缓冲，
        // 防止模拟函数内的 `str x30, [x18], #8` 覆盖当前线程真实的 SCS 返回栈！
        let return_sentinel = emulation_return_sentinel();
        let emu_scs_base = pooled.scs.base_addr();
        for (i, &reg) in GPR_REGS.iter().enumerate() {
            let val = if i == 30 {
                return_sentinel
            } else if i == 18 && cfg!(any(target_os = "android", target_os = "linux")) {
                emu_scs_base
            } else {
                ctx.x[i]
            };
            pooled
                .uc
                .reg_write(reg, val)
                .map_err(|e| make_setup_err(format!("写入寄存器 X{i} 失败: {e:?}")))?;
        }
        pooled
            .uc
            .reg_write(RegisterARM64::SP, emu_sp)
            .map_err(|e| make_setup_err(format!("写入 SP 失败: {e:?}")))?;
        pooled
            .uc
            .reg_write(RegisterARM64::NZCV, ctx.nzcv)
            .map_err(|e| make_setup_err(format!("写入 NZCV 失败: {e:?}")))?;
        let _ = pooled.uc.reg_write(RegisterARM64::TPIDR_EL0, ctx.tpidr_el0);
        if ctx.tpidrro_el0 != 0 {
            let _ = pooled
                .uc
                .reg_write(RegisterARM64::TPIDRRO_EL0, ctx.tpidrro_el0);
        }
        for (i, &qreg) in Q_REGS.iter().enumerate() {
            let mut raw = [0u8; 16];
            raw[0..8].copy_from_slice(&ctx.q[i][0].to_le_bytes());
            raw[8..16].copy_from_slice(&ctx.q[i][1].to_le_bytes());
            pooled
                .uc
                .reg_write_long(qreg, &raw)
                .map_err(|e| make_setup_err(format!("写入寄存器 Q{i} 失败: {e:?}")))?;
        }

        // 4. 外层驱动循环：模拟执行 <-> 原生函数逃逸 / SVC 透传
        // `max_insns` 仅作为 Trace 录制上限：超出后关闭 Tracer 录制并继续把函数完整跑完至 RET，
        // 绝不在函数半途强行截断导致锁泄漏或调用方收到损坏寄存器！
        let trace_limit = cfg.max_insns as u64;
        let hard_runaway_limit: u64 = if trace_limit == 0 {
            50_000_000
        } else {
            trace_limit.saturating_mul(20).max(50_000_000)
        };
        let mut cur_pc = entry.target_pc;
        let mut escapes: u64 = 0;
        let mut svc_count: u64 = 0;
        let mut post_trace_insns: u64 = 0;
        let mut zero_progress_escapes: u32 = 0;
        let mut last_recorded_insns: u64 = 0;
        let mut cxa_guards = CxaGuardTracker::new();
        let mut exited_normally = false;
        let mut nonlocal_return: Option<ReturnSentinelAnchor> = None;

        let abort_with_err = |pooled: &PooledEngine,
                              cxa_guards: CxaGuardTracker,
                              cur_pc: u64,
                              escapes: u64,
                              svc_count: u64,
                              can_fallback_natively: bool,
                              message: String|
         -> EmulateError {
            // 先回滚未释放的 C++ 静态初始化守卫，再尽力把已录制的半截 Trace 落盘供定位崩溃 PC！
            drop(cxa_guards);
            let insns = pooled.uc.get_data().tracer.stats.recorded_insns;
            if insns > 0 {
                self.flush_trace_to_sink(
                    pooled,
                    entry,
                    hit_index,
                    escapes,
                    svc_count,
                    TraceFlushStatus::Error(&message),
                );
            }
            EmulateError {
                message,
                can_fallback_natively,
                pc: pooled.uc.reg_read(RegisterARM64::PC).unwrap_or(cur_pc),
                lr: pooled.uc.reg_read(RegisterARM64::X30).unwrap_or(0),
                sp: pooled.uc.reg_read(RegisterARM64::SP).unwrap_or(0),
                emu_x0: pooled.uc.reg_read(RegisterARM64::X0).unwrap_or(0),
                insns,
                escapes,
                svc_count,
            }
        };

        let mut last_escape_sig: (u64, u64) = (u64::MAX, 0);
        loop {
            let recorded = pooled.uc.get_data().tracer.stats.total_insns;
            let mut tracing_active = pooled.uc.get_data().tracer.is_active();

            let step_budget: usize = if tracing_active && trace_limit > 0 {
                if recorded >= trace_limit {
                    pooled.uc.get_data_mut().tracer.set_active(false);
                    tracing_active = false;
                    let rem = hard_runaway_limit.saturating_sub(post_trace_insns);
                    if rem == 0 {
                        return Err(abort_with_err(
                            pooled,
                            cxa_guards,
                            cur_pc,
                            escapes,
                            svc_count,
                            false,
                            format!(
                                "触发防失控执行上限 ({hard_runaway_limit} 条指令) at PC=0x{cur_pc:016x}"
                            ),
                        ));
                    }
                    rem.min(1_000_000) as usize
                } else {
                    (trace_limit - recorded).min(usize::MAX as u64) as usize
                }
            } else {
                let rem = hard_runaway_limit.saturating_sub(post_trace_insns);
                if rem == 0 {
                    return Err(abort_with_err(
                        pooled,
                        cxa_guards,
                        cur_pc,
                        escapes,
                        svc_count,
                        false,
                        format!(
                            "触发防失控执行上限 ({hard_runaway_limit} 条指令) at PC=0x{cur_pc:016x}"
                        ),
                    ));
                }
                rem.min(1_000_000) as usize
            };

            pooled.uc.get_data_mut().pending_escape = None;
            let emu_res = pooled.uc.emu_start(cur_pc, return_sentinel, 0, step_budget);

            let pc_after = pooled.uc.reg_read(RegisterARM64::PC).unwrap_or(0);
            if untag_tbi(pc_after) == return_sentinel {
                exited_normally = true;
                break;
            }

            if let Some(escape) = pooled.uc.get_data_mut().pending_escape.take() {
                let now_recorded = pooled.uc.get_data().tracer.stats.total_insns;
                // 无论是否在录制态，均检测连续零进展逃逸，并在非录制/无限录制态累计防失控配额
                let stalled = if tracing_active {
                    now_recorded == last_recorded_insns
                } else {
                    last_escape_sig == (cur_pc, pc_after)
                };
                if stalled {
                    zero_progress_escapes += 1;
                    if zero_progress_escapes > MAX_ZERO_PROGRESS_ESCAPES {
                        return Err(abort_with_err(
                            pooled,
                            cxa_guards,
                            pc_after,
                            escapes,
                            svc_count,
                            escapes == 0 && svc_count == 0 && now_recorded == 0,
                            format!(
                                "检测到连续 {MAX_ZERO_PROGRESS_ESCAPES} 次零进展逃逸（疑似 LR/目标地址异常）at PC=0x{pc_after:016x}"
                            ),
                        ));
                    }
                } else {
                    zero_progress_escapes = 0;
                    last_recorded_insns = now_recorded;
                    last_escape_sig = (cur_pc, pc_after);
                }
                if !tracing_active || trace_limit == 0 {
                    post_trace_insns = post_trace_insns.saturating_add(1);
                }

                match escape {
                    EscapeRequest::ExternalCall { target_pc } => {
                        escapes += 1;
                        let lr = pooled.uc.reg_read(RegisterARM64::X30).unwrap_or(0);
                        match execute_native_escape(pooled, target_pc, lr, &mut cxa_guards) {
                            Ok(Some(anchor)) => {
                                nonlocal_return = Some(anchor);
                                exited_normally = true;
                                break;
                            }
                            Ok(None) => {}
                            Err(msg) => {
                                return Err(abort_with_err(
                                    pooled, cxa_guards, target_pc, escapes, svc_count, false, msg,
                                ));
                            }
                        }
                        // 原生调用期间可能触发 dlopen / 新 Hook 安装，立即同步 Router 版本
                        pooled.sync_router_epoch();

                        if untag_tbi(lr) == return_sentinel {
                            exited_normally = true;
                            break;
                        }
                        cur_pc = lr;
                        continue;
                    }
                    EscapeRequest::Svc { next_pc } => {
                        svc_count += 1;
                        let nr = pooled.uc.reg_read(RegisterARM64::X8).unwrap_or(0);
                        let mut x = [0u64; 6];
                        for (i, slot) in x.iter_mut().enumerate() {
                            *slot = pooled.uc.reg_read(GPR_REGS[i]).unwrap_or(0);
                        }
                        let args = SvcArgs {
                            nr,
                            x,
                            caller_pc: next_pc.wrapping_sub(4),
                        };
                        let handler = self.svc_handler.read().ok().and_then(|g| g.clone());
                        if let Some(h) = handler {
                            struct SvcInvoke<'a> {
                                handler: &'a SvcHandler,
                                args: &'a SvcArgs,
                                out: Option<Result<SvcResult, String>>,
                            }
                            extern "C" fn svc_invoke_body(raw: *mut c_void) {
                                // SAFETY: raw 指向当前帧上独占的 SvcInvoke
                                let ctx = unsafe { &mut *(raw as *mut SvcInvoke<'_>) };
                                ctx.out = Some((ctx.handler)(ctx.args));
                            }
                            let mut invoke = SvcInvoke {
                                handler: &h,
                                args: &args,
                                out: None,
                            };
                            let mut anchor = ReturnSentinelAnchor::with_emu_stack(
                                pooled.stack.base_addr(),
                                pooled.stack.top_addr(),
                            );
                            // SAFETY: 若 SVC（如 tgkill(64)）触发目标信号处理器 siglongjmp 脱离 Unicorn
                            // 并在真机完成函数后 RET 至返回哨兵，runidbg_with_return_sentinel 返回 1 并无损恢复宿主栈！
                            let jumped = unsafe {
                                runidbg_with_return_sentinel(
                                    &mut anchor,
                                    svc_invoke_body,
                                    &mut invoke as *mut SvcInvoke<'_> as *mut c_void,
                                )
                            };
                            if jumped != 0 {
                                nonlocal_return = Some(anchor);
                                exited_normally = true;
                                break;
                            }
                            let res = match invoke.out.expect("svc_invoke_body must populate out") {
                                Ok(r) => r,
                                Err(msg) => {
                                    return Err(abort_with_err(
                                        pooled,
                                        cxa_guards,
                                        next_pc.wrapping_sub(4),
                                        escapes,
                                        svc_count,
                                        false,
                                        msg,
                                    ));
                                }
                            };
                            let _ = pooled.uc.reg_write(RegisterARM64::X0, res.ret_x0);
                            if let Some(hle) = res.hle_event {
                                pooled.uc.get_data_mut().tracer.record_hle_event(hle);
                            }
                            if res.memory_mutated {
                                invalidate_host_region_cache();
                                pooled.unmap_ephemeral_pages();
                            }
                            if res.terminate_emulation {
                                break;
                            }
                        } else {
                            let _ = pooled
                                .uc
                                .reg_write(RegisterARM64::X0, (-libc::ENOSYS as i64) as u64);
                        }
                        // Unicorn ARM64 在 EXCP_SWI 回调时 PC 已指向 svc_pc + 4，直接从 next_pc 继续！
                        cur_pc = next_pc;
                        continue;
                    }
                }
            }

            if let Some(err) = pooled.uc.get_data_mut().fatal_error.take() {
                let no_side_effects = pooled.uc.get_data().tracer.stats.total_insns == 0
                    && escapes == 0
                    && svc_count == 0;
                return Err(abort_with_err(
                    pooled,
                    cxa_guards,
                    pc_after,
                    escapes,
                    svc_count,
                    no_side_effects,
                    err,
                ));
            }

            if emu_res.is_ok() {
                // 到达单轮 budget：在非录制态或 trace_limit == 0（无限录制）下均累计防失控预算，
                // 防止 `max_insns == 0` 时绕过 hard_runaway_limit！
                if !tracing_active || trace_limit == 0 {
                    post_trace_insns = post_trace_insns.saturating_add(step_budget as u64);
                } else if pooled.uc.get_data().tracer.stats.total_insns >= trace_limit {
                    pooled.uc.get_data_mut().tracer.set_active(false);
                }
                cur_pc = pc_after;
                continue;
            }

            let no_side_effects = pooled.uc.get_data().tracer.stats.total_insns == 0
                && escapes == 0
                && svc_count == 0;
            return Err(abort_with_err(
                pooled,
                cxa_guards,
                pc_after,
                escapes,
                svc_count,
                no_side_effects,
                format!("Unicorn 执行异常终止 at PC=0x{pc_after:016x}: {emu_res:?}"),
            ));
        }

        // 仅当函数正常返回至 EMULATION_RETURN_SENTINEL 时才解除 C++ 静态守卫回滚触发器；
        // 若因 SYS_EXIT / SYS_EXIT_GROUP 提前中断循环（宿主线程未退出），Drop 仍自动回滚未释放守卫！
        if exited_normally {
            cxa_guards.disarm();
        } else {
            drop(cxa_guards);
        }

        // 5. 将最终返回值回写到 SavedNativeContext（shadow_return 调试模式下保持原入口 ctx 不变，交由原生重跑返回）
        if !cfg.shadow_return {
            if let Some(anchor) = nonlocal_return {
                ctx.x[..9].copy_from_slice(&anchor.ret_x);
                ctx.q[..8].copy_from_slice(&anchor.ret_q);
                ctx.nzcv = anchor.ret_nzcv;
            } else {
                for i in 0..9 {
                    if let Ok(val) = pooled.uc.reg_read(GPR_REGS[i]) {
                        ctx.x[i] = val;
                    }
                }
                for i in 0..8 {
                    if let Ok(bytes) = pooled.uc.reg_read_long(Q_REGS[i]) {
                        let mut raw = [0u8; 16];
                        let n = bytes.len().min(16);
                        raw[..n].copy_from_slice(&bytes[..n]);
                        ctx.q[i][0] = u64::from_le_bytes(raw[0..8].try_into().unwrap());
                        ctx.q[i][1] = u64::from_le_bytes(raw[8..16].try_into().unwrap());
                    }
                }
                if let Ok(nzcv) = pooled.uc.reg_read(RegisterARM64::NZCV) {
                    ctx.nzcv = nzcv;
                }
            }
        }

        // 非局部原生返回期间目标代码可能执行了 mmap/munmap/dlopen/dlclose，主动刷新 VMA 缓存与 Router 版本
        if nonlocal_return.is_some() {
            invalidate_host_region_cache();
            pooled.sync_router_epoch();
        }

        // 6. 直接从内存打包压缩为 `.rtrace` 并投递至输出回调
        let flush_status = if nonlocal_return.is_some() {
            TraceFlushStatus::NonlocalNativeReturn
        } else {
            TraceFlushStatus::Ok
        };
        self.flush_trace_to_sink(pooled, entry, hit_index, escapes, svc_count, flush_status);

        Ok(if exited_normally {
            EmulateOutcome::Completed
        } else {
            EmulateOutcome::TerminatedByExit
        })
    }
}

/// 在持有 `ActiveHookGuard` 时于当前宿主栈直接调用 `fallback_addr`（专用于 `skip_hits`/防重入回退路径）
fn execute_native_fallback_call(ctx: &mut SavedNativeContext, fallback_addr: u64) {
    let mut frame = NativeCallFrame {
        target_pc: untag_tbi(fallback_addr),
        ..Default::default()
    };
    frame.x[..9].copy_from_slice(&ctx.x[..9]);
    frame.q[..8].copy_from_slice(&ctx.q[..8]);

    let orig_sp_tagged = ctx.sp;
    let copy_len = if is_process_mte_enabled() {
        safe_read_host_bytes(orig_sp_tagged, &mut frame.stack_args)
    } else {
        let orig_sp = untag_tbi(orig_sp_tagged);
        let n = query_host_region(orig_sp)
            .filter(|r| r.readable)
            .map(|r| (r.end.saturating_sub(orig_sp) as usize).min(256))
            .unwrap_or(0);
        if n > 0 {
            // SAFETY: 非 MTE 进程且 orig_sp..orig_sp+n 经宿主映射校验可读
            unsafe {
                ptr::copy_nonoverlapping(
                    orig_sp_tagged as *const u8,
                    frame.stack_args.as_mut_ptr(),
                    n,
                );
            }
        }
        n
    };
    frame.stack_arg_bytes = copy_len as u64;

    // SAFETY: fallback_addr 指向已验证的重定位原生函数跳板
    unsafe {
        runidbg_native_escape_call(&mut frame as *mut NativeCallFrame);
    }

    ctx.x[..9].copy_from_slice(&frame.x[..9]);
    ctx.q[..8].copy_from_slice(&frame.q[..8]);
    ctx.nzcv = frame.nzcv;
}

/// 在真实宿主 CPU 上执行单次外部原生函数调用，并自动通过 `dladdr` 注入 HLE Trace 事件与 C++ 静态守卫追踪。
/// 若原生调用触发 `siglongjmp` / 非局部展开脱离模拟并在真机完成原函数返回至哨兵，则返回 `Ok(Some(anchor))`。
fn execute_native_escape(
    pooled: &mut PooledEngine,
    target_pc: u64,
    lr: u64,
    cxa_guards: &mut CxaGuardTracker,
) -> Result<Option<ReturnSentinelAnchor>, String> {
    let mut frame = NativeCallFrame {
        target_pc: untag_tbi(target_pc),
        ..Default::default()
    };

    for i in 0..9 {
        frame.x[i] = pooled.uc.reg_read(GPR_REGS[i]).unwrap_or(0);
    }
    for i in 0..8 {
        if let Ok(bytes) = pooled.uc.reg_read_long(Q_REGS[i]) {
            let mut raw = [0u8; 16];
            let n = bytes.len().min(16);
            raw[..n].copy_from_slice(&bytes[..n]);
            frame.q[i][0] = u64::from_le_bytes(raw[0..8].try_into().unwrap());
            frame.q[i][1] = u64::from_le_bytes(raw[8..16].try_into().unwrap());
        }
    }

    // O(1) 快速路径：绝大多数情况下 uc_sp 位于 pooled.stack 内，无需扫描宿主 VMA 表；外部栈在 MTE 下走非故障读取
    let uc_sp_tagged = pooled.uc.reg_read(RegisterARM64::SP).unwrap_or(0);
    let uc_sp = untag_tbi(uc_sp_tagged);
    let copy_len = if pooled.stack.contains(uc_sp) {
        let n = (pooled.stack.top_addr().saturating_sub(uc_sp) as usize).min(256);
        if n > 0 {
            // SAFETY: uc_sp..uc_sp+n 位于自管非 MTE 模拟栈内
            unsafe {
                ptr::copy_nonoverlapping(uc_sp as *const u8, frame.stack_args.as_mut_ptr(), n);
            }
        }
        n
    } else if is_process_mte_enabled() {
        safe_read_host_bytes(uc_sp_tagged, &mut frame.stack_args)
    } else {
        let n = query_host_region(uc_sp)
            .filter(|r| r.readable)
            .map(|r| (r.end.saturating_sub(uc_sp) as usize).min(256))
            .unwrap_or(0);
        if n > 0 {
            // SAFETY: 非 MTE 进程且 uc_sp..uc_sp+n 经宿主 VMA 校验可读
            unsafe {
                ptr::copy_nonoverlapping(
                    uc_sp_tagged as *const u8,
                    frame.stack_args.as_mut_ptr(),
                    n,
                );
            }
        }
        n
    };
    frame.stack_arg_bytes = copy_len as u64;

    let arg0 = frame.x[0];
    let arg1 = frame.x[1];
    let arg2 = frame.x[2];

    extern "C" fn escape_call_body(raw: *mut c_void) {
        // SAFETY: raw 指向调用方栈帧上独占的 NativeCallFrame
        unsafe {
            runidbg_native_escape_call(raw as *mut NativeCallFrame);
        }
    }
    let mut anchor =
        ReturnSentinelAnchor::with_emu_stack(pooled.stack.base_addr(), pooled.stack.top_addr());
    // SAFETY: target_pc 指向宿主进程内有效函数入口，受 ReturnSentinelAnchor 保护以防 siglongjmp 非局部脱离
    let jumped = unsafe {
        runidbg_with_return_sentinel(
            &mut anchor,
            escape_call_body,
            &mut frame as *mut NativeCallFrame as *mut c_void,
        )
    };
    if jumped != 0 {
        return Ok(Some(anchor));
    }

    for i in 0..9 {
        let _ = pooled.uc.reg_write(GPR_REGS[i], frame.x[i]);
    }
    for i in 0..8 {
        let mut raw = [0u8; 16];
        raw[0..8].copy_from_slice(&frame.q[i][0].to_le_bytes());
        raw[8..16].copy_from_slice(&frame.q[i][1].to_le_bytes());
        let _ = pooled.uc.reg_write_long(Q_REGS[i], &raw);
    }
    let _ = pooled.uc.reg_write(RegisterARM64::NZCV, frame.nzcv);

    // 仅在精确符号匹配时记录 HLE 扩展事件与 C++ 静态初始化守卫状态
    let (resolved_sym, resolved_fbase) = pooled.resolve_native_symbol(target_pc);
    if let Some(sym) = resolved_sym {
        let stripped = sym.trim_start_matches('_');
        let base_sym = stripped.split('$').next().unwrap_or(stripped);
        match base_sym {
            // AAPCS64: __cxa_guard_acquire 返回 32-bit C `int` (W0)，高 32 位未定义
            "cxa_guard_acquire" if (frame.x[0] as i32) != 0 => {
                let abort_fn_pc = pooled.resolve_cxa_guard_abort(resolved_fbase);
                cxa_guards.on_acquire(arg0, abort_fn_pc);
            }
            "cxa_guard_release" | "cxa_guard_abort" => {
                cxa_guards.on_finish(arg0);
            }
            _ => {}
        }
        let caller_pc = if untag_tbi(lr) == emulation_return_sentinel() {
            pooled
                .uc
                .get_data()
                .tracer
                .records()
                .last()
                .map(|r| r.pc)
                .unwrap_or(target_pc)
        } else {
            lr.wrapping_sub(4)
        };
        let events = classify_native_hle(&sym, arg0, arg1, arg2, frame.x[0], caller_pc);
        if !events.is_empty() && pooled.uc.get_data().tracer.is_active() {
            let record_payload = pooled.trace_level == TraceLevel::Full;
            for ev in events {
                if record_payload && ev.kind == ExtKind::HleMemcpy && ev.dst != 0 && ev.len > 0 {
                    let mut copy_buf = [0u8; MAX_HLE_MEM_WRITE_PAYLOAD_BYTES];
                    let want = (ev.len as usize).min(MAX_HLE_MEM_WRITE_PAYLOAD_BYTES);
                    let copy_len = safe_read_host_bytes(ev.dst, &mut copy_buf[..want]);
                    let tracer = &mut pooled.uc.get_data_mut().tracer;
                    tracer.record_hle_event(ev);
                    if copy_len > 0 {
                        tracer.record_mem_write_slice(ev.dst, &copy_buf[..copy_len], ev.caller_pc);
                    }
                } else {
                    let tracer = &mut pooled.uc.get_data_mut().tracer;
                    tracer.record_hle_event(ev);
                    if record_payload && ev.kind == ExtKind::HleMemset && ev.dst != 0 && ev.len > 0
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
    }

    Ok(None)
}

/// 检测当前 Android/Linux 进程是否启用了硬件 ARM64 MTE（`PR_GET_TAGGED_ADDR_CTRL` 的 `PR_MTE_TCF_MASK` 非零）
pub(crate) fn is_process_mte_enabled() -> bool {
    #[cfg(any(target_os = "android", target_os = "linux"))]
    {
        static MTE_ENABLED: OnceLock<bool> = OnceLock::new();
        *MTE_ENABLED.get_or_init(|| {
            const PR_GET_TAGGED_ADDR_CTRL: libc::c_int = 56;
            const PR_MTE_TCF_MASK: libc::c_long = 0x3 << 1;
            // SAFETY: 只读 prctl 查询当前进程的 tagged-addr/MTE 控制位
            let rc = unsafe { libc::prctl(PR_GET_TAGGED_ADDR_CTRL, 0, 0, 0, 0) };
            rc >= 0 && ((rc as libc::c_long) & PR_MTE_TCF_MASK) != 0
        })
    }
    #[cfg(not(any(target_os = "android", target_os = "linux")))]
    {
        false
    }
}

/// 安全从宿主进程内存读取最多 `dst_buf.len()` 字节：
/// - Android 上严禁调用 `SYS_process_vm_readv`（#270 不在 Android 8–15 `untrusted_app` Bionic seccomp 白名单内，
///   默认 `SECCOMP_RET_TRAP` 会直接投递 `SIGSYS` 致死），改用白名单内的 `pipe2(O_CLOEXEC|O_NONBLOCK)` +
///   按页切块 `write`/`read` 内核拷贝：非法页/已 `munmap` 页/MTE 标签错配由内核安全返回 `EFAULT` 且绝不触发 `SIGSEGV`/`SIGSYS`；
/// - 非 Android Linux 上优先使用 `SYS_process_vm_readv(getpid(), ...)`；
/// - 若系统调用不可用（如 `EMFILE`）或其他平台（macOS），回退至无缓存 VMA 校验读取。
pub(crate) fn safe_read_host_bytes(ptr_va: u64, dst_buf: &mut [u8]) -> usize {
    if untag_tbi(ptr_va) == 0 || dst_buf.is_empty() {
        return 0;
    }
    #[cfg(target_os = "android")]
    {
        if let Some(n) = safe_read_host_bytes_via_pipe(ptr_va, dst_buf) {
            return n;
        }
    }
    #[cfg(all(target_os = "linux", not(target_os = "android")))]
    {
        let local = libc::iovec {
            iov_base: dst_buf.as_mut_ptr() as *mut c_void,
            iov_len: dst_buf.len(),
        };
        let remote = libc::iovec {
            iov_base: untag_tbi(ptr_va) as usize as *mut c_void,
            iov_len: dst_buf.len(),
        };
        // SAFETY: 对自身 PID 发起只读内核拷贝，无效页返回 EFAULT 而不向进程投递 SIGSEGV
        let n = unsafe {
            libc::syscall(
                libc::SYS_process_vm_readv,
                libc::getpid() as libc::c_long,
                &local as *const libc::iovec,
                1usize,
                &remote as *const libc::iovec,
                1usize,
                0usize,
            )
        };
        if n >= 0 {
            return (n as usize).min(dst_buf.len());
        }
        // EFAULT/ESRCH 说明源区不可读，直接安全返回 0；仅在 ENOSYS/EPERM（seccomp 禁调）时降级
        let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
        if err != libc::ENOSYS && err != libc::EPERM {
            return 0;
        }
    }
    let mut copied = 0usize;
    while copied < dst_buf.len() {
        let cur_tagged = ptr_va.wrapping_add(copied as u64);
        let cur_canon = untag_tbi(cur_tagged);
        let Some(reg) = query_host_region_uncached(cur_canon) else {
            break;
        };
        if !reg.readable {
            break;
        }
        let avail = reg.end.saturating_sub(cur_canon) as usize;
        if avail == 0 {
            break;
        }
        let step = (dst_buf.len() - copied).min(avail);
        // SAFETY: 已逐段经无缓存 VMA 校验可读，保留 MTE 标签解引用
        unsafe {
            ptr::copy_nonoverlapping(
                cur_tagged as *const u8,
                dst_buf.as_mut_ptr().add(copied),
                step,
            );
        }
        copied += step;
    }
    copied
}

/// Android Seccomp 安全的非故障内核读：`pipe2(O_CLOEXEC | O_NONBLOCK)` + 按 4KB 页界分块 `write`/`read`
/// - `pipe2`/`write`/`read`/`close` 均在 Android 8–15 `untrusted_app` seccomp 白名单内，绝不触发 `SIGSYS`；
/// - 内核 `copy_from_user` 在遇到未映射页、不可读页或 MTE 标签错配时返回 `EFAULT` 而非 `SIGSEGV`；
/// - 返回 `None` 仅当 `pipe2` 失败（如 `EMFILE`），调用方可按需降级至 VMA 校验路径。
#[cfg(target_os = "android")]
fn safe_read_host_bytes_via_pipe(ptr_va: u64, dst_buf: &mut [u8]) -> Option<usize> {
    struct PipeGuard([libc::c_int; 2]);
    impl Drop for PipeGuard {
        fn drop(&mut self) {
            // SAFETY: 仅关闭当前函数新创建的有效 pipe fd
            unsafe {
                if self.0[0] >= 0 {
                    libc::close(self.0[0]);
                }
                if self.0[1] >= 0 {
                    libc::close(self.0[1]);
                }
            }
        }
    }

    let mut fds = [-1 as libc::c_int; 2];
    // SAFETY: 写入栈上 2 元素数组
    if unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC | libc::O_NONBLOCK) } != 0 {
        return None;
    }
    let _guard = PipeGuard(fds);
    let rd = fds[0];
    let wr = fds[1];

    let mut copied = 0usize;
    while copied < dst_buf.len() {
        let cur_tagged = ptr_va.wrapping_add(copied as u64);
        let cur_canon = untag_tbi(cur_tagged);
        // 按 4KB 页界切块：即使紧邻未映射警戒页也能安全读出当前页内的有效前缀，且单块 <= 4096B 永不塞满 64KB 管道
        let page_rem = (4096usize) - ((cur_canon as usize) & 0xFFF);
        let step = (dst_buf.len() - copied).min(page_rem);
        let written = loop {
            // SAFETY: 内核 write 从用户态安全拷贝，非法地址返回 -1 (EFAULT) 而绝不发 SIGSEGV
            let n = unsafe { libc::write(wr, cur_tagged as usize as *const c_void, step) };
            if n < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            break n;
        };
        if written <= 0 {
            break;
        }
        let want = (written as usize).min(step);
        let mut got_chunk = 0usize;
        while got_chunk < want {
            // SAFETY: 写入调用方 dst_buf 有效切片范围内
            let n = unsafe {
                libc::read(
                    rd,
                    dst_buf.as_mut_ptr().add(copied + got_chunk) as *mut c_void,
                    want - got_chunk,
                )
            };
            if n < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            if n <= 0 {
                return Some(copied + got_chunk);
            }
            got_chunk += n as usize;
        }
        copied += got_chunk;
        if want < step {
            break;
        }
    }
    Some(copied)
}

/// 安全从宿主进程内存读取最多 8 字节并转为小端 `u64`（走 `safe_read_host_bytes` 兼容硬件 MTE 与并发 munmap）
fn safe_read_host_u64_prefix(ptr_va: u64, byte_len: usize) -> Option<u64> {
    if untag_tbi(ptr_va) == 0 || byte_len == 0 {
        return None;
    }
    let n = byte_len.min(8);
    let mut buf = [0u8; 8];
    let got = safe_read_host_bytes(ptr_va, &mut buf[..n]);
    if got < n {
        return None;
    }
    Some(u64::from_le_bytes(buf))
}

/// 将 `dladdr` 精确解析出的宿主函数名归一化并映射为 `BinaryTracer` 的 `HleOpEvent`
/// 零堆分配版 HLE 构造器：按预分类的 `NativeHleKind` 写入栈上 3 槽数组并返回实际条数（供 QBDI 热路径直用）
pub(crate) fn emit_native_hle_events(
    kind: NativeHleKind,
    arg0: u64,
    arg1: u64,
    arg2: u64,
    ret0: u64,
    caller_pc: u64,
    out: &mut [Option<HleOpEvent>; 3],
) -> usize {
    let mut n = 0usize;
    let mut push = |ev: HleOpEvent| {
        if n < out.len() {
            out[n] = Some(ev);
            n += 1;
        }
    };

    match kind {
        NativeHleKind::Malloc => {
            if ret0 != 0 {
                push(HleOpEvent {
                    kind: ExtKind::HleMalloc,
                    subop_or_byte: 0,
                    aux_subop: 0,
                    dst: ret0,
                    src: 0,
                    len: arg0,
                    caller_pc,
                });
            }
        }
        NativeHleKind::Calloc => {
            let total = arg0.saturating_mul(arg1);
            if ret0 != 0 {
                push(HleOpEvent {
                    kind: ExtKind::HleMalloc,
                    subop_or_byte: 1,
                    aux_subop: 0,
                    dst: ret0,
                    src: 0,
                    len: total,
                    caller_pc,
                });
                if total > 0 {
                    push(HleOpEvent {
                        kind: ExtKind::HleMemset,
                        subop_or_byte: 0,
                        aux_subop: 2, // calloc_zero
                        dst: ret0,
                        src: 0,
                        len: total,
                        caller_pc,
                    });
                }
            }
        }
        NativeHleKind::Realloc => {
            if ret0 != 0 {
                push(HleOpEvent {
                    kind: ExtKind::HleMalloc,
                    subop_or_byte: 2,
                    aux_subop: 0,
                    dst: ret0,
                    src: arg0,
                    len: arg1,
                    caller_pc,
                });
                if arg0 != 0 && arg0 != ret0 && arg1 > 0 {
                    push(HleOpEvent {
                        kind: ExtKind::HleMemcpy,
                        subop_or_byte: 2, // realloc_copy
                        aux_subop: 0,
                        dst: ret0,
                        src: arg0,
                        len: arg1,
                        caller_pc,
                    });
                    push(HleOpEvent {
                        kind: ExtKind::HleFree,
                        subop_or_byte: 0,
                        aux_subop: 0,
                        dst: arg0,
                        src: 0,
                        len: 0,
                        caller_pc,
                    });
                }
            }
        }
        NativeHleKind::Free => {
            if arg0 != 0 {
                push(HleOpEvent {
                    kind: ExtKind::HleFree,
                    subop_or_byte: 0,
                    aux_subop: 0,
                    dst: arg0,
                    src: 0,
                    len: 0,
                    caller_pc,
                });
            }
        }
        NativeHleKind::Memcpy | NativeHleKind::Memmove => {
            if arg0 != 0 && arg1 != 0 && arg2 > 0 {
                let subop = if kind == NativeHleKind::Memmove { 1 } else { 0 };
                push(HleOpEvent {
                    kind: ExtKind::HleMemcpy,
                    subop_or_byte: subop,
                    aux_subop: 0,
                    dst: arg0,
                    src: arg1,
                    len: arg2,
                    caller_pc,
                });
            }
        }
        NativeHleKind::Memset => {
            if arg0 != 0 && arg2 > 0 {
                push(HleOpEvent {
                    kind: ExtKind::HleMemset,
                    subop_or_byte: (arg1 & 0xFF) as u8,
                    aux_subop: 0,
                    dst: arg0,
                    src: 0,
                    len: arg2,
                    caller_pc,
                });
            }
        }
        NativeHleKind::Bzero => {
            if arg0 != 0 && arg1 > 0 {
                push(HleOpEvent {
                    kind: ExtKind::HleMemset,
                    subop_or_byte: 0,
                    aux_subop: 1,
                    dst: arg0,
                    src: 0,
                    len: arg1,
                    caller_pc,
                });
            }
        }
        NativeHleKind::Rand => {
            push(HleOpEvent {
                kind: ExtKind::HleSource,
                subop_or_byte: 0,
                aux_subop: 0,
                dst: 0,
                src: ret0,
                len: 0,
                caller_pc,
            });
        }
        NativeHleKind::Srand => {
            push(HleOpEvent {
                kind: ExtKind::HleSource,
                subop_or_byte: 7,
                aux_subop: 0,
                dst: 0,
                src: arg0 & 0xFFFF_FFFF,
                len: 4,
                caller_pc,
            });
        }
        NativeHleKind::Arc4Random => {
            push(HleOpEvent {
                kind: ExtKind::HleSource,
                subop_or_byte: 1,
                aux_subop: 0,
                dst: 0,
                src: ret0,
                len: 0,
                caller_pc,
            });
        }
        NativeHleKind::Arc4RandomBuf => {
            if arg0 != 0 && arg1 > 0 {
                let first8 = safe_read_host_u64_prefix(arg0, arg1 as usize).unwrap_or(0);
                push(HleOpEvent {
                    kind: ExtKind::HleSource,
                    subop_or_byte: 4, // 按内存熵源（同 getrandom）记录前 8 字节，供离线重建与反编译
                    aux_subop: 0,
                    dst: arg0,
                    src: first8,
                    len: arg1,
                    caller_pc,
                });
            }
        }
        NativeHleKind::Lrand48 => {
            push(HleOpEvent {
                kind: ExtKind::HleSource,
                subop_or_byte: 2,
                aux_subop: 0,
                dst: 0,
                src: ret0,
                len: 0,
                caller_pc,
            });
        }
        NativeHleKind::Time => {
            push(HleOpEvent {
                kind: ExtKind::HleSource,
                subop_or_byte: 3,
                aux_subop: 0,
                dst: arg0,
                src: ret0,
                len: if arg0 != 0 { 8 } else { 0 },
                caller_pc,
            });
        }
        NativeHleKind::Getrandom => {
            let rlen = ret0 as isize;
            if arg0 != 0 && rlen > 0 {
                let len = rlen as u64;
                let first8 = safe_read_host_u64_prefix(arg0, len as usize).unwrap_or(0);
                push(HleOpEvent {
                    kind: ExtKind::HleSource,
                    subop_or_byte: 4,
                    aux_subop: 0,
                    dst: arg0,
                    src: first8,
                    len,
                    caller_pc,
                });
            }
        }
        NativeHleKind::Gettimeofday => {
            // AAPCS64 返回 int (W0)，仅检查低 32 位是否为 0，且先校验指针可读性
            if arg0 != 0 && (ret0 as i32) == 0 {
                if let Some(tv_sec) = safe_read_host_u64_prefix(arg0, 8) {
                    push(HleOpEvent {
                        kind: ExtKind::HleSource,
                        subop_or_byte: 5,
                        aux_subop: 0,
                        dst: arg0,
                        src: tv_sec,
                        len: 16,
                        caller_pc,
                    });
                }
            }
        }
        NativeHleKind::ClockGettime => {
            if arg1 != 0 && (ret0 as i32) == 0 {
                if let Some(tv_sec) = safe_read_host_u64_prefix(arg1, 8) {
                    push(HleOpEvent {
                        kind: ExtKind::HleSource,
                        subop_or_byte: 6,
                        aux_subop: 0,
                        dst: arg1,
                        src: tv_sec,
                        len: 16,
                        caller_pc,
                    });
                }
            }
        }
    }

    n
}

pub fn classify_native_hle(
    raw_sym: &str,
    arg0: u64,
    arg1: u64,
    arg2: u64,
    ret0: u64,
    caller_pc: u64,
) -> Vec<HleOpEvent> {
    let (_, Some(kind)) = classify_symbol_name(raw_sym) else {
        return Vec::new();
    };
    let mut buf = [None, None, None];
    let n = emit_native_hle_events(kind, arg0, arg1, arg2, ret0, caller_pc, &mut buf);
    buf[..n].iter().flatten().copied().collect()
}

/// 获取当前线程 OS TID
fn current_tid() -> u64 {
    #[cfg(target_os = "macos")]
    {
        let mut tid: u64 = 0;
        // SAFETY: pthread_threadid_np 写入当前线程 ID 到局部变量
        unsafe {
            libc::pthread_threadid_np(0, &mut tid);
        }
        tid
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        // SAFETY: SYS_gettid 无副作用
        unsafe { libc::syscall(libc::SYS_gettid) as u64 }
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "android")))]
    {
        0
    }
}

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "android", target_os = "linux")
))]
core::arch::global_asm!(".hidden runidbg_hook_dispatch");

/// 供 ARM64 汇编跳板 `runidbg_hook_common_trampoline` 调用的 C ABI 分发符号
///
/// # Safety
/// `ctx` 必须是由 `runidbg_hook_common_trampoline` 在当前线程栈上构造的、16 字节对齐且有效可写的
/// `SavedNativeContext` 指针（允许为空，空指针时安全返回 0）。
#[no_mangle]
pub unsafe extern "C" fn runidbg_hook_dispatch(ctx: *mut SavedNativeContext) -> u64 {
    if ctx.is_null() {
        return 0;
    }
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: 汇编跳板在栈上构造了 16B 对齐的有效 SavedNativeContext
        let ctx_ref = unsafe { &mut *ctx };
        HybridRuntime::global().dispatch_hook(ctx_ref)
    }));
    match res {
        Ok(ret) => ret,
        Err(_) => {
            crate::android::log_error("panic caught in runidbg_hook_dispatch");
            // 严禁把入口参数 X0 (JNIEnv*) 冒充返回值交还 ART；显式清零返回寄存器
            // SAFETY: ctx 非空且指向当前栈帧内的 SavedNativeContext
            let ctx_ref = unsafe { &mut *ctx };
            ctx_ref.x[..9].fill(0);
            ctx_ref.q[..8].fill([0, 0]);
            0
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ControlDirective {
    Start,
    Stop,
    ResetAndStart,
    SetHookMode { pattern: String, probe_only: bool },
    SetHookEnabled { pattern: String, enabled: bool },
}

fn hook_name_matches_pattern(hook_name: &str, pattern: &str) -> bool {
    let p = pattern.trim();
    if p.is_empty() || p == "*" || p.eq_ignore_ascii_case("all") {
        return true;
    }
    // 兼容 `.rtrace` 文件名清洗格式（`+` 与 `_` 等价，如 `_0x1264b0` / `+0x1264b0` / `0x1264b0` 均可匹配 `lib.so+0x1264b0`）
    let norm = |s: &str| s.to_ascii_lowercase().replace('+', "_");
    norm(hook_name).contains(&norm(p))
}

fn parse_control_directives(raw: &str) -> Vec<ControlDirective> {
    let mut out = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let cmd = parts.next().unwrap_or("").to_ascii_lowercase();
        let arg = parts.next().unwrap_or("*").to_string();
        match cmd.as_str() {
            "start" | "1" | "on" | "true" | "resume" | "record" => {
                out.push(ControlDirective::Start)
            }
            "stop" | "0" | "off" | "false" | "pause" => out.push(ControlDirective::Stop),
            "reset" | "start_reset" | "restart" => out.push(ControlDirective::ResetAndStart),
            "probe" | "hit_only" | "hit-only" => out.push(ControlDirective::SetHookMode {
                pattern: arg,
                probe_only: true,
            }),
            "trace" | "full" => out.push(ControlDirective::SetHookMode {
                pattern: arg,
                probe_only: false,
            }),
            "enable" => out.push(ControlDirective::SetHookEnabled {
                pattern: arg,
                enabled: true,
            }),
            "disable" | "mute" => out.push(ControlDirective::SetHookEnabled {
                pattern: arg,
                enabled: false,
            }),
            _ => {}
        }
    }
    out
}

/// 评估入口内存单字节过滤（`mem_clauses`）与字符串包含过滤（`str_contains`），全程使用 `safe_read_host_bytes` 避免 SIGSEGV
fn matches_host_memory_filters(filter: &HookFilterSpec, x: &[u64; 31]) -> bool {
    for mc in &filter.mem_clauses {
        let addr = mc.reg.read_from(x).wrapping_add(mc.offset);
        let mut b = [0u8; 1];
        if safe_read_host_bytes(addr, &mut b) < 1 || !mc.matches_byte(b[0]) {
            return false;
        }
    }
    if let Some((reg, ref needle)) = filter.str_contains {
        let ptr = reg.read_from(x);
        if untag_tbi(ptr) < 0x1000 {
            return false;
        }
        let mut buf = [0u8; 2048];
        let got = safe_read_host_bytes(ptr, &mut buf);
        if got < needle.len() {
            return false;
        }
        let slice = &buf[..got];
        let end = slice.iter().position(|&c| c == 0).unwrap_or(got);
        let hay = &slice[..end];
        let nb = needle.as_bytes();
        if nb.is_empty() {
            return true;
        }
        if !hay.windows(nb.len()).any(|w| w == nb) {
            return false;
        }
    }
    true
}

/// 轻量安全提取寄存器指向的可打印 ASCII C 字符串前缀（用于 `[PROBE]` 摘要日志，绝不触发段错误）
fn safe_read_ascii_preview(ptr_va: u64) -> Option<String> {
    if untag_tbi(ptr_va) < 0x10000 {
        return None;
    }
    let mut buf = [0u8; 64];
    let got = safe_read_host_bytes(ptr_va, &mut buf);
    if got < 4 {
        return None;
    }
    let slice = &buf[..got];
    let end = slice.iter().position(|&b| b == 0).unwrap_or(got);
    if end < 4 {
        return None;
    }
    let prefix = &slice[..end];
    if !prefix.iter().all(|&b| (0x20..=0x7E).contains(&b)) {
        return None;
    }
    let mut s = String::with_capacity(prefix.len().min(60) + 3);
    for &b in prefix.iter().take(60) {
        if b == b'"' || b == b'\\' {
            s.push('\\');
        }
        s.push(b as char);
    }
    if end == buf.len() {
        s.push_str("...");
    }
    Some(s)
}

fn fnv1a_u64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[inline]
fn compute_control_sig(stamp: u64, content: &str) -> u64 {
    let content_hash = fnv1a_u64(content.as_bytes()).max(1);
    if stamp != 0 {
        stamp ^ content_hash.rotate_left(17)
    } else {
        content_hash
    }
    .max(1)
}

fn monotonic_millis() -> u64 {
    #[cfg(unix)]
    {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: clock_gettime(CLOCK_MONOTONIC) 仅写入有效栈结构体
        if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) } == 0 {
            let secs = (ts.tv_sec.max(0) as u64).saturating_mul(1000);
            let ms = (ts.tv_nsec.max(0) as u64) / 1_000_000;
            return secs.saturating_add(ms);
        }
    }
    0
}

fn emit_probe_log(entry: &HookEntry, ctx: &SavedNativeContext, probe_seq: u64) {
    let tid = current_tid();
    let lr = ctx.x[30];
    let lr_str = if entry.module_base != 0 && lr >= entry.module_base {
        format!("+0x{:x} (0x{:x})", lr - entry.module_base, lr)
    } else {
        format!("0x{lr:x}")
    };
    let mut str_notes = String::new();
    for (idx, reg_name) in [(0usize, "x0"), (1usize, "x1")] {
        if let Some(preview) = safe_read_ascii_preview(ctx.x[idx]) {
            str_notes.push_str(&format!(" {reg_name}=\"{preview}\""));
        }
    }
    crate::android::log_info(&format!(
        "[PROBE] hook={} probe=#{probe_seq} tid={tid} lr={lr_str} x0=0x{:x} x1=0x{:x} x2=0x{:x} x3=0x{:x}{str_notes}",
        entry.name, ctx.x[0], ctx.x[1], ctx.x[2], ctx.x[3]
    ));
}

/// 安全读取控制文件（防符号链接 `O_NOFOLLOW`、仅限普通文件、上限 256 字节），返回 `(mtime_ns, content)`
pub(crate) fn read_local_control_file(path: &Path) -> Option<(u64, String)> {
    use std::io::Read;
    use std::time::UNIX_EPOCH;

    let mut opts = std::fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // O_NOFOLLOW 拒符号链接；O_NONBLOCK 杜绝 FIFO 命名管道阻塞宿主页/Companion 线程；O_CLOEXEC 防 FD 继承
        opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC);
    }
    let mut file = opts.open(path).ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() {
        return None;
    }
    let mut stamp = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        // 混入 inode 与 ctime 纳秒，确保在内核粗粒度时钟 tick 内删后重建控制文件也能触发指纹变更
        let ino_mix = meta.ino().wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let ctime_mix = (meta.ctime() as u64)
            .wrapping_mul(1_000_000_000)
            .wrapping_add(meta.ctime_nsec() as u64);
        stamp = stamp.wrapping_add(ino_mix ^ ctime_mix.rotate_left(17));
    }
    let mut buf = [0u8; MAX_CONTROL_FILE_BYTES];
    let n = file.read(&mut buf).ok()?;
    let text = String::from_utf8_lossy(&buf[..n]).into_owned();
    Some((stamp, text))
}
