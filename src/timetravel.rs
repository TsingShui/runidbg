//! `.rtape` 二期时间旅行引擎（Time-Travel Debugging）
//!
//! 架构组成：
//! - `EventLogBus`：轻量共享总线，原子维护 `cur_insn`，在录制/回放期间零侵入拦截
//!   `VirtualFs::current_clock_ns`、宿主机 `sysroot_mounts` 读取以及 `JniHandler` 外部回调；
//! - `RecordJniHandler` / `ReplayJniHandler`：自动包装任意业务 `JniHandler`（含 `JsJniHandler`），
//!   录制紧凑 `ObjectTableDelta` + `JValue`，回放时 **无需原 JS 运行时** 即可 bit-exact 还原所有对象句柄；
//! - `TimeTravelRecorder`：挂在 Unicorn `block_hook`（小间隔/小上限回退精确 `code_hook`）上，首条指令自动捕获
//!   `BASE` 关键帧（完整保留 `prepare_call` 后的 `PC`/`SP`/`LR`/`X0..X7`），每隔 `keyframe_interval` 指令自动打增量
//!   4KB 脏页关键帧并记录精确 `keyframe_event_offsets`；
//! - `TimeTravelPlayer`：加载含 `EVENT_LOG` 的 `.rtape` 文件，内置 **LRU 关键帧缓存 + 微快照环（Micro-Snapshot Ring）**
//!   支持块级快进与毫秒级 `seek_insn`、按需窗口切片追踪 `trace_slice_in_memory` / `trace_slice_to_dir`、亚毫秒级连续
//!   `step_backward(1)`、以及基于关键帧窗口倒序扫描的 `continue_backward` 与反向内存观察点（`WatchKind::Write / Read / Access`）。

use std::cell::RefCell;
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use unicorn_engine::unicorn_const::{MemType, Prot};
use unicorn_engine::{RegisterARM64, UcHookId, Unicorn};

use crate::backend::{capture_generic_context, BackendKind, BackendWithData, CpuBackend, CpuEngine};
use crate::cpu::{CpuContext, RET_MAGIC_ADDR};
use crate::emulator::{AndroidEmulator, EmuState};
use crate::error::{EmuError, EmuResult};
use crate::jni::env::{JNI_TRAMPOLINE_BASE, JNI_TRAMPOLINE_SIZE};
use crate::jni::handler::{DefaultJniHandler, JniContext, JniHandler};
use crate::jni::types::{FieldDesc, JObjectRef, JValue, MethodDesc, ObjectTableDelta};
use crate::loader::linker::{DynamicLinker, LinkerTapeState};
use crate::loader::trampoline::{TrampolineTapeState, TRAMPOLINE_BASE, TRAMPOLINE_SIZE};
use crate::os::vfs::VfsTapeState;
use crate::snapshot::EmuSnapshot;
use crate::tape::{is_zero_page, ReplayEvent, Tape, TapeEventLog, TapeFullState, TapeMeta, TapeSummary};
use crate::tracer::{
    BinaryTracer, ThreadTraceMode, ThreadTraceSummary, TraceFilter, TraceLevel, TraceModuleInfo,
};

/// 录制标志位
pub const TT_FLAG_CAPTURE_CLOCK: u32 = 1 << 0;
pub const TT_FLAG_CAPTURE_JNI: u32 = 1 << 1;
pub const TT_FLAG_CAPTURE_HOST_FS: u32 = 1 << 2;

/// 时间旅行录制配置
#[derive(Debug, Clone)]
pub struct RecordConfig {
    /// 自动插入增量关键帧的指令间隔（默认 100,000 条指令；0 表示仅存首尾两帧）
    pub keyframe_interval: u64,
    /// 最大允许录制指令数（0 表示不限）
    pub max_insns: u64,
    /// 是否捕获外部 `JniHandler` 回调（默认 true，实现离线脱离 JS 回放）
    pub capture_jni: bool,
}

impl Default for RecordConfig {
    fn default() -> Self {
        Self {
            keyframe_interval: 100_000,
            max_insns: 0,
            capture_jni: true,
        }
    }
}

/// 内存观察点类型（与 GDB RSP `Z2`/`Z3`/`Z4` 一一对应）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WatchKind {
    /// 写观察点（GDB `Z2`）
    Write,
    /// 读观察点（GDB `Z3`）
    Read,
    /// 读写访问观察点（GDB `Z4`）
    Access,
}

/// 内存观察点定义
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Watchpoint {
    pub addr: u64,
    pub len: u64,
    pub kind: WatchKind,
}

impl Watchpoint {
    #[inline]
    pub fn matches(&self, access_addr: u64, access_size: usize, is_write: bool) -> bool {
        let kind_ok = match self.kind {
            WatchKind::Write => is_write,
            WatchKind::Read => !is_write,
            WatchKind::Access => true,
        };
        if !kind_ok {
            return false;
        }
        let wp_end = self.addr.saturating_add(self.len.max(1));
        let acc_end = access_addr.saturating_add((access_size.max(1)) as u64);
        access_addr < wp_end && acc_end > self.addr
    }
}

/// 时间旅行单步/继续/反向搜索停止原因
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TimeTravelStop {
    /// 到达目标指令计数（单步 / seek 完成）
    Step { insn: u64, pc: u64 },
    /// 命中执行断点
    Breakpoint { insn: u64, pc: u64 },
    /// 命中内存观察点（附带观察点命中地址、真实访存地址、类型与值）
    Watchpoint {
        insn: u64,
        pc: u64,
        /// 保证落在被触发观察点 `[wp.addr, wp.addr + wp.len)` 内的上报地址（供 GDB RSP 使用）
        addr: u64,
        /// 指令实际访问的起始地址
        access_addr: u64,
        size: usize,
        /// 被触发观察点的类型（`Write`/`Read`/`Access`，供 GDB 上报 `watch`/`rwatch`/`awatch`）
        kind: WatchKind,
        /// 该次访存的实际方向（`true` 为写，`false` 为读）
        is_write: bool,
        value: i64,
    },
    /// 到达录制历史起点（GDB 对应 `T05replaylog:begin;`）
    LogBegin { insn: u64, pc: u64 },
    /// 到达录制历史终点（GDB 对应 `T05replaylog:end;`）
    LogEnd { insn: u64, pc: u64 },
}

/// 内存观察点命中详情（供 JS / MCP / CLI / Web UI 结构化返回）
#[derive(Debug, Clone)]
pub struct WatchHit {
    pub insn: u64,
    pub pc: u64,
    pub addr: u64,
    pub size: usize,
    pub kind: WatchKind,
    pub is_write: bool,
    pub value: i64,
}

/// 时间旅行按需切片 Trace 配置选项
#[derive(Debug, Clone)]
pub struct TraceSliceOptions {
    pub level: TraceLevel,
    pub filter: Option<TraceFilter>,
    /// 是否启用可选 NEON/SIMD (`Q0..=Q31`) 与 `NZCV` 增量追踪（默认 `false`）
    pub trace_simd: bool,
}

impl Default for TraceSliceOptions {
    fn default() -> Self {
        Self {
            level: TraceLevel::Full,
            filter: None,
            trace_simd: false,
        }
    }
}

/// 时间旅行按需切片 Trace 落盘摘要（由 `TimeTravelPlayer::trace_slice_to_dir` 返回）
#[derive(Debug, Clone)]
pub struct TraceSliceSummary {
    pub idx_path: PathBuf,
    pub ext_path: Option<PathBuf>,
    pub start_insn: u64,
    pub end_insn: u64,
    pub recorded_insns: u64,
    pub ext_records: u64,
}

/// 时间旅行按需每线程切片 Trace 落盘摘要（由 `TimeTravelPlayer::trace_slice_per_thread_to_dir` 返回）
#[derive(Debug, Clone)]
pub struct PerThreadTraceSliceSummary {
    pub out_dir: PathBuf,
    pub start_insn: u64,
    pub end_insn: u64,
    pub threads: Vec<ThreadTraceSummary>,
}

/// Unicorn ARM64 单翻译块指令数上限（`TCG_MAX_INSNS = 512`），用作小周期关键帧回退与块级快进阈值
const BLOCK_HOOK_MAX_TB_INSNS: u64 = 512;

/// 判断 `addr` 是否为单指令 HLE / JNI 跳板槽位（排除 `TRAMPOLINE_BASE` 区域内的多指令桩代码，如 `pthread_once` 桩）
#[inline(always)]
fn is_single_insn_trampoline_slot(uc: &Unicorn<'_, EmuState>, addr: u64) -> bool {
    if (JNI_TRAMPOLINE_BASE..JNI_TRAMPOLINE_BASE + JNI_TRAMPOLINE_SIZE).contains(&addr) {
        return true;
    }
    if (TRAMPOLINE_BASE..TRAMPOLINE_BASE + TRAMPOLINE_SIZE).contains(&addr) {
        return uc.get_data().trampolines.lookup(addr).is_some();
    }
    false
}

/// 刷清所有可执行 Unicorn `MemoryRegion` 的 TB 缓存：
/// 必须按 `uc.mem_regions()`（真实底层 `MemoryRegion` 边界，每段物理 `ram_addr` 连续）逐段调用
/// `ctl_remove_cache`，避免 ELF 相邻段共享边界页导致逻辑 VMA 跨越多个 `MemoryRegion` 而漏刷代码页。
fn flush_exec_vma_caches(uc: &mut Unicorn<'_, EmuState>) {
    if let Ok(regions) = uc.mem_regions() {
        for r in regions {
            if (r.perms & Prot::EXEC.0) != 0 {
                let end_excl = r.end.saturating_add(1);
                if end_excl > r.begin {
                    let _ = uc.ctl_remove_cache(r.begin, end_excl);
                }
            }
        }
        return;
    }
    let exec_ranges: Vec<(u64, u64)> = uc
        .get_data()
        .mem
        .regions()
        .filter(|r| (r.perms.0 & Prot::EXEC.0) != 0)
        .map(|r| (r.start, r.end))
        .collect();
    for (start, end) in exec_ranges {
        let _ = uc.ctl_remove_cache(start, end);
    }
}

// ============================================================================
// 共享确定性事件总线（Record / Replay 双模式）
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BusMode {
    Record,
    Replay,
    /// Live Fork：脱离录制历史继续自由运行
    LiveFork,
}

struct EventBusInner {
    mode: BusMode,
    seq: u64,
    /// 录制模式使用的可变事件数组
    events: Vec<ReplayEvent>,
    /// 回放模式共享的只读事件日志（零拷贝共享，避免 3x RAM 放大）
    replay_log: Option<Arc<TapeEventLog>>,
    /// 重放期间指向事件数组的下一个待消费游标
    replay_cursor: usize,
    /// 录制期间缓存的只读宿主机文件（按虚拟路径去重）
    host_files: BTreeMap<String, Vec<u8>>,
    /// 录制期间记录的关键帧事件游标 `(kf_insn, events.len())`
    keyframe_event_offsets: Vec<(u64, u32)>,
    /// 录制期间命名的书签 `(insn, label)`
    bookmarks: Vec<(u64, String)>,
}

impl EventBusInner {
    #[inline]
    fn replay_events(&self) -> &[ReplayEvent] {
        if let Some(ref log) = self.replay_log {
            &log.events
        } else {
            &self.events
        }
    }

    #[inline]
    fn replay_kf_offsets(&self) -> &[(u64, u32)] {
        if let Some(ref log) = self.replay_log {
            &log.keyframe_event_offsets
        } else {
            &self.keyframe_event_offsets
        }
    }
}

/// 线程安全的时间旅行事件总线（块级/指令级低开销维护 `cur_insn`，极低频事件才加锁）
pub(crate) struct EventLogBus {
    cur_insn: AtomicU64,
    /// 当前活跃但尚未提交的基本块地址区间 `[pending_start, pending_end)`（`0` 表示无待提交块）
    pending_start: AtomicU64,
    pending_end: AtomicU64,
    /// 活跃录制期关联的 `uc_engine*` 只读查询句柄（`finish`/`Drop` 卸载前立即清零）
    record_uc_handle: AtomicUsize,
    inner: Mutex<EventBusInner>,
}

impl EventLogBus {
    pub fn new_record() -> Self {
        Self {
            cur_insn: AtomicU64::new(0),
            pending_start: AtomicU64::new(0),
            pending_end: AtomicU64::new(0),
            record_uc_handle: AtomicUsize::new(0),
            inner: Mutex::new(EventBusInner {
                mode: BusMode::Record,
                seq: 0,
                events: Vec::new(),
                replay_log: None,
                replay_cursor: 0,
                host_files: BTreeMap::new(),
                keyframe_event_offsets: Vec::new(),
                bookmarks: Vec::new(),
            }),
        }
    }

    pub fn new_replay(log: Arc<TapeEventLog>) -> Self {
        let start_insn = log.start_insn;
        Self {
            cur_insn: AtomicU64::new(start_insn),
            pending_start: AtomicU64::new(0),
            pending_end: AtomicU64::new(0),
            record_uc_handle: AtomicUsize::new(0),
            inner: Mutex::new(EventBusInner {
                mode: BusMode::Replay,
                seq: 0,
                events: Vec::new(),
                replay_log: Some(log),
                replay_cursor: 0,
                host_files: BTreeMap::new(),
                keyframe_event_offsets: Vec::new(),
                bookmarks: Vec::new(),
            }),
        }
    }

    #[inline]
    pub fn set_record_uc_handle(&self, handle: *mut unicorn_engine::hook::sys::uc_engine) {
        self.record_uc_handle.store(handle as usize, Ordering::Release);
    }

    #[inline]
    pub fn clear_record_uc_handle(&self) {
        self.record_uc_handle.store(0, Ordering::Release);
    }

    #[inline(always)]
    pub fn set_pending_block(&self, start_pc: u64, end_pc: u64) {
        self.pending_end.store(end_pc, Ordering::Relaxed);
        self.pending_start.store(start_pc, Ordering::Relaxed);
    }

    #[inline(always)]
    pub fn clear_pending(&self) {
        self.pending_start.store(0, Ordering::Relaxed);
        self.pending_end.store(0, Ordering::Relaxed);
    }

    /// 完整提交当前待提交的基本块，返回最新已提交指令数（热路径无锁无 RMW）
    #[inline(always)]
    pub fn commit_full_pending(&self) -> u64 {
        let p_start = self.pending_start.load(Ordering::Relaxed);
        let cur = self.cur_insn.load(Ordering::Relaxed);
        if p_start != 0 {
            let p_end = self.pending_end.load(Ordering::Relaxed);
            let next = cur + (p_end.saturating_sub(p_start) >> 2);
            self.cur_insn.store(next, Ordering::Relaxed);
            self.pending_start.store(0, Ordering::Relaxed);
            self.pending_end.store(0, Ordering::Relaxed);
            next
        } else {
            cur
        }
    }

    /// 根据实时 `pc` 精准冲刷/截断当前待提交基本块：
    /// - 若 `pc` 落在 `[p_start, p_end)` 内（如 mid-TB 崩溃、用户钩子或停止），仅提交 `[p_start, pc)`；
    ///   `on_exit == false` 时将 `pending_start` 推进至 `pc`，避免块尾二次计数或遗漏；
    /// - 若 `pc` 已离开 `[p_start, p_end)`（如 `RET_MAGIC_ADDR`、`SVC` 后 `p_end` 或跳转后取指异常），提交整块并清空。
    #[inline]
    pub fn sync_pending_with_pc(&self, pc: u64, on_exit: bool) -> u64 {
        let p_start = self.pending_start.load(Ordering::Relaxed);
        let cur = self.cur_insn.load(Ordering::Relaxed);
        if p_start == 0 {
            return cur;
        }
        let p_end = self.pending_end.load(Ordering::Relaxed);
        if pc >= p_start && pc < p_end && ((pc - p_start) & 3) == 0 {
            let done = (pc - p_start) >> 2;
            let next = cur + done;
            if done > 0 {
                self.cur_insn.store(next, Ordering::Relaxed);
            }
            if on_exit {
                self.pending_start.store(0, Ordering::Relaxed);
                self.pending_end.store(0, Ordering::Relaxed);
            } else {
                self.pending_start.store(pc, Ordering::Relaxed);
            }
            next
        } else {
            let next = cur + (p_end.saturating_sub(p_start) >> 2);
            self.cur_insn.store(next, Ordering::Relaxed);
            self.pending_start.store(0, Ordering::Relaxed);
            self.pending_end.store(0, Ordering::Relaxed);
            next
        }
    }

    /// 通过活跃录制期关联的 `uc_engine*` 读取当前 PC 并精准冲刷 pending TB（无 pending 时零 FFI 短路）
    pub fn flush_pending_via_uc_handle(&self, on_exit: bool) -> u64 {
        if self.pending_start.load(Ordering::Relaxed) == 0 {
            return self.cur_insn.load(Ordering::Relaxed);
        }
        let raw = self.record_uc_handle.load(Ordering::Acquire);
        if raw == 0 {
            return self.cur_insn.load(Ordering::Relaxed);
        }
        let mut pc = 0u64;
        // SAFETY: `record_uc_handle` 仅在 `ActiveTimeTravelRecorder` 挂载期间指向活跃 `Unicorn`，
        // 在 `finish`/`Drop` 中立即清零；`uc_reg_read` 为纯只读查询，不访问 Rust UserData。
        let err = unsafe {
            unicorn_engine::hook::sys::uc_reg_read(
                raw as *mut unicorn_engine::hook::sys::uc_engine,
                RegisterARM64::PC as i32,
                (&raw mut pc).cast::<std::ffi::c_void>(),
            )
        };
        if err == unicorn_engine::unicorn_const::uc_error::OK {
            self.sync_pending_with_pc(pc, on_exit)
        } else {
            self.cur_insn.load(Ordering::Relaxed)
        }
    }

    #[inline]
    pub fn is_replaying(&self) -> bool {
        self.inner
            .lock()
            .map(|g| g.mode == BusMode::Replay)
            .unwrap_or(false)
    }

    #[inline]
    pub fn cur_insn(&self) -> u64 {
        self.cur_insn.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn set_cur_insn(&self, insn: u64) {
        self.cur_insn.store(insn, Ordering::Relaxed);
        self.clear_pending();
    }

    #[inline(always)]
    pub fn fetch_add_insn(&self) -> u64 {
        let cur = self.cur_insn.load(Ordering::Relaxed);
        self.cur_insn.store(cur + 1, Ordering::Relaxed);
        cur
    }

    #[inline]
    pub fn dec_insn_on_crash(&self) {
        let cur = self.cur_insn.load(Ordering::Relaxed);
        self.cur_insn.store(cur.saturating_sub(1), Ordering::Relaxed);
    }

    pub fn set_live_fork(&self, live: bool) {
        if let Ok(mut g) = self.inner.lock() {
            g.mode = if live { BusMode::LiveFork } else { BusMode::Replay };
        }
    }

    /// 录制模式下记录一次实时时钟读取
    pub fn record_clock_read(&self, ns: u64) {
        let insn = self.flush_pending_via_uc_handle(false);
        if let Ok(mut g) = self.inner.lock() {
            if g.mode != BusMode::Record {
                return;
            }
            let seq = g.seq;
            g.seq += 1;
            g.events.push(ReplayEvent::ClockRead { insn, seq, ns });
        }
    }

    /// 回放模式下严格按 `replay_cursor` 消费下一条 `ClockRead` 事件（绝不越界跳过其他类型事件）
    pub fn replay_clock_read(&self) -> Option<u64> {
        let mut g = self.inner.lock().ok()?;
        if g.mode != BusMode::Replay {
            return None;
        }
        let idx = g.replay_cursor;
        if let Some(ReplayEvent::ClockRead { ns, .. }) = g.replay_events().get(idx) {
            let val = *ns;
            g.replay_cursor = idx + 1;
            return Some(val);
        }
        None
    }

    /// 录制模式下缓存命中只读宿主机 `sysroot_mounts` 的文件内容
    pub fn record_host_file(&self, guest_path: &str, data: &[u8]) {
        if let Ok(mut g) = self.inner.lock() {
            if g.mode != BusMode::Record {
                return;
            }
            g.host_files
                .entry(guest_path.to_string())
                .or_insert_with(|| data.to_vec());
        }
    }

    /// 录制模式下记录一次 JNI 回调返回值与 `ObjectTableDelta`
    pub fn record_jni_callback(&self, ret: JValue, delta: ObjectTableDelta) {
        let insn = self.flush_pending_via_uc_handle(false);
        if let Ok(mut g) = self.inner.lock() {
            if g.mode != BusMode::Record {
                return;
            }
            let seq = g.seq;
            g.seq += 1;
            g.events.push(ReplayEvent::JniCallback {
                insn,
                seq,
                ret,
                delta,
            });
        }
    }

    /// 回放模式下严格按 `replay_cursor` 消费下一条 `JniCallback` 事件（绝不跳过其他类型事件）
    pub fn replay_jni_callback(&self) -> Option<(JValue, ObjectTableDelta)> {
        let mut g = self.inner.lock().ok()?;
        if g.mode != BusMode::Replay {
            return None;
        }
        let idx = g.replay_cursor;
        if let Some(ReplayEvent::JniCallback { ret, delta, .. }) = g.replay_events().get(idx) {
            let out = (*ret, delta.clone());
            g.replay_cursor = idx + 1;
            return Some(out);
        }
        None
    }

    /// 关键帧捕获时记录精确的 `(kf_insn, events.len())` 锚点
    pub fn mark_keyframe_event_offset(&self, kf_insn: u64) {
        if let Ok(mut g) = self.inner.lock() {
            let ev_idx = u32::try_from(g.events.len()).unwrap_or(u32::MAX);
            g.keyframe_event_offsets.push((kf_insn, ev_idx));
        }
    }

    /// 录制模式下记录时间轴书签
    pub fn add_bookmark(&self, label: String) -> u64 {
        let insn = self.flush_pending_via_uc_handle(false);
        if let Ok(mut g) = self.inner.lock() {
            g.bookmarks.push((insn, label));
        }
        insn
    }

    /// 获取当前重放事件游标（供微快照环保存）
    pub fn replay_cursor(&self) -> usize {
        self.inner.lock().map(|g| g.replay_cursor).unwrap_or(0)
    }

    /// 设置重放事件游标（从关键帧或微快照恢复时调用）
    pub fn set_replay_cursor(&self, cursor: usize) {
        if let Ok(mut g) = self.inner.lock() {
            let max_len = g.replay_events().len();
            g.replay_cursor = cursor.min(max_len);
        }
    }

    /// 按关键帧 `kf_insn` 查找该帧对应的精确起始事件游标
    pub fn event_cursor_for_keyframe(&self, kf_insn: u64) -> usize {
        let Ok(g) = self.inner.lock() else {
            return 0;
        };
        let events = g.replay_events();
        if let Some(&(_, ev_idx)) = g
            .replay_kf_offsets()
            .iter()
            .rev()
            .find(|&&(ins, _)| ins == kf_insn)
        {
            return (ev_idx as usize).min(events.len());
        }
        // 回退：查找第一条 insn > kf_insn 的事件
        events.partition_point(|ev| {
            let ins = match ev {
                ReplayEvent::ClockRead { insn, .. }
                | ReplayEvent::JniCallback { insn, .. }
                | ReplayEvent::ExternalMemWrite { insn, .. } => *insn,
            };
            ins <= kf_insn
        })
    }

    /// 导出完整 `TapeEventLog`（录制结束时调用）
    pub fn export_event_log(&self, config: &RecordConfig) -> TapeEventLog {
        let g = self.inner.lock().expect("EventLogBus lock poisoned");
        let mut flags = TT_FLAG_CAPTURE_CLOCK | TT_FLAG_CAPTURE_HOST_FS;
        if config.capture_jni {
            flags |= TT_FLAG_CAPTURE_JNI;
        }
        TapeEventLog {
            timeline_version: crate::tape::EVENT_LOG_VERSION,
            start_insn: 0,
            end_insn: self.cur_insn(),
            keyframe_interval: config.keyframe_interval,
            record_flags: flags,
            bookmarks: g.bookmarks.clone(),
            keyframe_event_offsets: g.keyframe_event_offsets.clone(),
            host_files: g
                .host_files
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            events: g.events.clone(),
        }
    }
}

// ============================================================================
// JNI 录制 / 离线确定性回放包装器
// ============================================================================

pub(crate) type SharedJniHandlerSlot = Rc<RefCell<Option<Box<dyn JniHandler>>>>;

/// 录制模式 `JniHandler` 包装器：透传调用原业务 Handler，同时把返回值与 `ObjectTableDelta` 写入事件总线
pub(crate) struct RecordJniHandler {
    inner: SharedJniHandlerSlot,
    bus: Arc<EventLogBus>,
}

impl RecordJniHandler {
    pub fn new(inner: SharedJniHandlerSlot, bus: Arc<EventLogBus>) -> Self {
        Self { inner, bus }
    }

    fn record_call<R>(
        &mut self,
        ctx: &mut JniContext<'_>,
        to_jval: impl FnOnce(&R) -> JValue,
        default_val: R,
        f: impl FnOnce(&mut dyn JniHandler, &mut JniContext<'_>) -> R,
    ) -> R {
        let before = ctx.objects.clone();
        let ret = {
            let mut slot = self.inner.borrow_mut();
            if let Some(h) = slot.as_deref_mut() {
                f(h, ctx)
            } else {
                default_val
            }
        };
        let delta = ctx.objects.diff_since(&before);
        self.bus.record_jni_callback(to_jval(&ret), delta);
        ret
    }

    /// 静态字段读取专用录制：当未命中显式 Hook 且返回零/默认空值时录为 `JValue::Void`，
    /// 供离线回放区分“显式返回 0/false/null”与“未命中需跌落 DEX/Build/onUnhandled”。
    fn record_static_field_call<R>(
        &mut self,
        ctx: &mut JniContext<'_>,
        to_jval: impl FnOnce(&R) -> JValue,
        is_default: impl FnOnce(&R) -> bool,
        default_val: R,
        f: impl FnOnce(&mut dyn JniHandler, &mut JniContext<'_>) -> R,
    ) -> R {
        let before = ctx.objects.clone();
        let ret = {
            let mut slot = self.inner.borrow_mut();
            if let Some(h) = slot.as_deref_mut() {
                f(h, ctx)
            } else {
                default_val
            }
        };
        let explicit_hit = crate::jni::env::peek_last_jni_hook_id().is_some();
        let recorded = if !explicit_hit && is_default(&ret) {
            JValue::Void
        } else {
            to_jval(&ret)
        };
        let delta = ctx.objects.diff_since(&before);
        self.bus.record_jni_callback(recorded, delta);
        ret
    }
}

impl JniHandler for RecordJniHandler {
    fn find_class(&mut self, ctx: &mut JniContext<'_>, name: &str) -> JObjectRef {
        self.record_call(ctx, |&r| JValue::Object(r), JObjectRef::NULL, |h, c| {
            h.find_class(c, name)
        })
    }
    fn call_object_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> JObjectRef {
        self.record_call(ctx, |&r| JValue::Object(r), JObjectRef::NULL, |h, c| {
            h.call_object_method(c, obj, method, args)
        })
    }
    fn call_static_object_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> JObjectRef {
        self.record_call(ctx, |&r| JValue::Object(r), JObjectRef::NULL, |h, c| {
            h.call_static_object_method(c, class_name, method, args)
        })
    }
    fn call_int_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i32 {
        self.record_call(ctx, |&v| JValue::Int(v), 0, |h, c| {
            h.call_int_method(c, obj, method, args)
        })
    }
    fn call_long_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i64 {
        self.record_call(ctx, |&v| JValue::Long(v), 0, |h, c| {
            h.call_long_method(c, obj, method, args)
        })
    }
    fn call_boolean_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> bool {
        self.record_call(ctx, |&v| JValue::Boolean(v), false, |h, c| {
            h.call_boolean_method(c, obj, method, args)
        })
    }
    fn call_void_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) {
        self.record_call(ctx, |_| JValue::Void, (), |h, c| {
            h.call_void_method(c, obj, method, args)
        })
    }
    fn get_object_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> JObjectRef {
        self.record_call(ctx, |&r| JValue::Object(r), JObjectRef::NULL, |h, c| {
            h.get_object_field(c, obj, field)
        })
    }
    fn get_static_object_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> JObjectRef {
        self.record_static_field_call(
            ctx,
            |&r| JValue::Object(r),
            |r| r.is_null(),
            JObjectRef::NULL,
            |h, c| h.get_static_object_field(c, class_name, field),
        )
    }
    fn new_object(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> JObjectRef {
        self.record_call(ctx, |&r| JValue::Object(r), JObjectRef::NULL, |h, c| {
            h.new_object(c, class_name, method, args)
        })
    }
    fn call_static_boolean_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> bool {
        self.record_call(ctx, |&v| JValue::Boolean(v), false, |h, c| {
            h.call_static_boolean_method(c, class_name, method, args)
        })
    }
    fn call_static_int_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i32 {
        self.record_call(ctx, |&v| JValue::Int(v), 0, |h, c| {
            h.call_static_int_method(c, class_name, method, args)
        })
    }
    fn call_static_long_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i64 {
        self.record_call(ctx, |&v| JValue::Long(v), 0, |h, c| {
            h.call_static_long_method(c, class_name, method, args)
        })
    }
    fn call_static_void_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) {
        self.record_call(ctx, |_| JValue::Void, (), |h, c| {
            h.call_static_void_method(c, class_name, method, args)
        })
    }
    fn get_boolean_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> bool {
        self.record_call(ctx, |&v| JValue::Boolean(v), false, |h, c| {
            h.get_boolean_field(c, obj, field)
        })
    }
    fn get_int_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> i32 {
        self.record_call(ctx, |&v| JValue::Int(v), 0, |h, c| {
            h.get_int_field(c, obj, field)
        })
    }
    fn get_long_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> i64 {
        self.record_call(ctx, |&v| JValue::Long(v), 0, |h, c| {
            h.get_long_field(c, obj, field)
        })
    }
    fn get_static_boolean_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> bool {
        self.record_static_field_call(
            ctx,
            |&v| JValue::Boolean(v),
            |&v| !v,
            false,
            |h, c| h.get_static_boolean_field(c, class_name, field),
        )
    }
    fn get_static_int_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> i32 {
        self.record_static_field_call(
            ctx,
            |&v| JValue::Int(v),
            |&v| v == 0,
            0,
            |h, c| h.get_static_int_field(c, class_name, field),
        )
    }
    fn get_static_long_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> i64 {
        self.record_static_field_call(
            ctx,
            |&v| JValue::Long(v),
            |&v| v == 0,
            0,
            |h, c| h.get_static_long_field(c, class_name, field),
        )
    }
    fn call_byte_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i8 {
        self.record_call(ctx, |&v| JValue::Byte(v), 0, |h, c| {
            h.call_byte_method(c, obj, method, args)
        })
    }
    fn call_char_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> u16 {
        self.record_call(ctx, |&v| JValue::Char(v), 0, |h, c| {
            h.call_char_method(c, obj, method, args)
        })
    }
    fn call_short_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i16 {
        self.record_call(ctx, |&v| JValue::Short(v), 0, |h, c| {
            h.call_short_method(c, obj, method, args)
        })
    }
    fn call_float_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> f32 {
        self.record_call(ctx, |&v| JValue::Float(v), 0.0, |h, c| {
            h.call_float_method(c, obj, method, args)
        })
    }
    fn call_double_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> f64 {
        self.record_call(ctx, |&v| JValue::Double(v), 0.0, |h, c| {
            h.call_double_method(c, obj, method, args)
        })
    }
    fn call_static_byte_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i8 {
        self.record_call(ctx, |&v| JValue::Byte(v), 0, |h, c| {
            h.call_static_byte_method(c, class_name, method, args)
        })
    }
    fn call_static_char_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> u16 {
        self.record_call(ctx, |&v| JValue::Char(v), 0, |h, c| {
            h.call_static_char_method(c, class_name, method, args)
        })
    }
    fn call_static_short_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i16 {
        self.record_call(ctx, |&v| JValue::Short(v), 0, |h, c| {
            h.call_static_short_method(c, class_name, method, args)
        })
    }
    fn call_static_float_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> f32 {
        self.record_call(ctx, |&v| JValue::Float(v), 0.0, |h, c| {
            h.call_static_float_method(c, class_name, method, args)
        })
    }
    fn call_static_double_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> f64 {
        self.record_call(ctx, |&v| JValue::Double(v), 0.0, |h, c| {
            h.call_static_double_method(c, class_name, method, args)
        })
    }
    fn get_byte_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> i8 {
        self.record_call(ctx, |&v| JValue::Byte(v), 0, |h, c| {
            h.get_byte_field(c, obj, field)
        })
    }
    fn get_char_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> u16 {
        self.record_call(ctx, |&v| JValue::Char(v), 0, |h, c| {
            h.get_char_field(c, obj, field)
        })
    }
    fn get_short_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> i16 {
        self.record_call(ctx, |&v| JValue::Short(v), 0, |h, c| {
            h.get_short_field(c, obj, field)
        })
    }
    fn get_float_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> f32 {
        self.record_call(ctx, |&v| JValue::Float(v), 0.0, |h, c| {
            h.get_float_field(c, obj, field)
        })
    }
    fn get_double_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> f64 {
        self.record_call(ctx, |&v| JValue::Double(v), 0.0, |h, c| {
            h.get_double_field(c, obj, field)
        })
    }
    fn set_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: JValue,
    ) {
        self.record_call(ctx, |_| JValue::Void, (), |h, c| {
            h.set_field(c, obj, field, value)
        })
    }
    fn get_static_byte_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> i8 {
        self.record_static_field_call(
            ctx,
            |&v| JValue::Byte(v),
            |&v| v == 0,
            0,
            |h, c| h.get_static_byte_field(c, class_name, field),
        )
    }
    fn get_static_char_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> u16 {
        self.record_static_field_call(
            ctx,
            |&v| JValue::Char(v),
            |&v| v == 0,
            0,
            |h, c| h.get_static_char_field(c, class_name, field),
        )
    }
    fn get_static_short_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> i16 {
        self.record_static_field_call(
            ctx,
            |&v| JValue::Short(v),
            |&v| v == 0,
            0,
            |h, c| h.get_static_short_field(c, class_name, field),
        )
    }
    fn get_static_float_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> f32 {
        self.record_static_field_call(
            ctx,
            |&v| JValue::Float(v),
            |&v| v.to_bits() == 0,
            0.0,
            |h, c| h.get_static_float_field(c, class_name, field),
        )
    }
    fn get_static_double_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> f64 {
        self.record_static_field_call(
            ctx,
            |&v| JValue::Double(v),
            |&v| v.to_bits() == 0,
            0.0,
            |h, c| h.get_static_double_field(c, class_name, field),
        )
    }
    fn set_static_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: JValue,
    ) {
        self.record_call(ctx, |_| JValue::Void, (), |h, c| {
            h.set_static_field(c, class_name, field, value)
        })
    }
    fn on_unhandled_static_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        kind: &str,
        class_name: &str,
        field: &FieldDesc,
    ) -> Option<JValue> {
        self.record_call(
            ctx,
            |opt| opt.unwrap_or(JValue::Void),
            None,
            |h, c| h.on_unhandled_static_field(c, kind, class_name, field),
        )
    }
}

/// 离线回放模式 `JniHandler`：从 `EventLogBus` 按序弹出录制到的 `ObjectTableDelta` 与返回值；
/// 当切换到 Live Fork 模式时自动回退至 `DefaultJniHandler`。
struct ReplayJniHandler {
    bus: Arc<EventLogBus>,
    fallback: DefaultJniHandler,
}

impl ReplayJniHandler {
    fn new(bus: Arc<EventLogBus>) -> Self {
        Self {
            bus,
            fallback: DefaultJniHandler,
        }
    }

    fn replay_or<R>(
        &mut self,
        ctx: &mut JniContext<'_>,
        extract: impl FnOnce(JValue) -> R,
        fallback_fn: impl FnOnce(&mut DefaultJniHandler, &mut JniContext<'_>) -> R,
    ) -> R {
        if let Some((ret, delta)) = self.bus.replay_jni_callback() {
            ctx.objects.apply_delta(&delta);
            extract(ret)
        } else {
            fallback_fn(&mut self.fallback, ctx)
        }
    }

    /// 静态字段读取专用回放：若录制值为 `JValue::Void` 表示录制期未命中显式 Hook，
    /// 清空 `LAST_JNI_HOOK_ID` 并返默认值以走相同的 DEX/Build/onUnhandled 分支；
    /// 否则恢复 `LAST_JNI_HOOK_ID = Some(u64::MAX)`，确保显式返回 `0/false/null` 时不发生事件流偏移。
    fn replay_static_field_or<R>(
        &mut self,
        ctx: &mut JniContext<'_>,
        default_val: R,
        extract: impl FnOnce(JValue) -> R,
        fallback_fn: impl FnOnce(&mut DefaultJniHandler, &mut JniContext<'_>) -> R,
    ) -> R {
        if let Some((ret, delta)) = self.bus.replay_jni_callback() {
            ctx.objects.apply_delta(&delta);
            if matches!(ret, JValue::Void) {
                crate::jni::env::set_last_jni_hook_id(None);
                default_val
            } else {
                crate::jni::env::set_last_jni_hook_id(Some(u64::MAX));
                extract(ret)
            }
        } else {
            fallback_fn(&mut self.fallback, ctx)
        }
    }
}

impl JniHandler for ReplayJniHandler {
    fn find_class(&mut self, ctx: &mut JniContext<'_>, name: &str) -> JObjectRef {
        self.replay_or(
            ctx,
            |v| v.as_object().unwrap_or(JObjectRef::NULL),
            |f, c| f.find_class(c, name),
        )
    }
    fn call_object_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> JObjectRef {
        self.replay_or(
            ctx,
            |v| v.as_object().unwrap_or(JObjectRef::NULL),
            |f, c| f.call_object_method(c, obj, method, args),
        )
    }
    fn call_static_object_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> JObjectRef {
        self.replay_or(
            ctx,
            |v| v.as_object().unwrap_or(JObjectRef::NULL),
            |f, c| f.call_static_object_method(c, class_name, method, args),
        )
    }
    fn call_int_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i32 {
        self.replay_or(ctx, |v| v.as_int().unwrap_or(0), |f, c| {
            f.call_int_method(c, obj, method, args)
        })
    }
    fn call_long_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i64 {
        self.replay_or(ctx, |v| v.as_long().unwrap_or(0), |f, c| {
            f.call_long_method(c, obj, method, args)
        })
    }
    fn call_boolean_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> bool {
        self.replay_or(
            ctx,
            |v| matches!(v, JValue::Boolean(true)),
            |f, c| f.call_boolean_method(c, obj, method, args),
        )
    }
    fn call_void_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) {
        self.replay_or(ctx, |_| (), |f, c| {
            f.call_void_method(c, obj, method, args)
        })
    }
    fn get_object_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> JObjectRef {
        self.replay_or(
            ctx,
            |v| v.as_object().unwrap_or(JObjectRef::NULL),
            |f, c| f.get_object_field(c, obj, field),
        )
    }
    fn get_static_object_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> JObjectRef {
        self.replay_static_field_or(
            ctx,
            JObjectRef::NULL,
            |v| v.as_object().unwrap_or(JObjectRef::NULL),
            |f, c| f.get_static_object_field(c, class_name, field),
        )
    }
    fn new_object(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> JObjectRef {
        self.replay_or(
            ctx,
            |v| v.as_object().unwrap_or(JObjectRef::NULL),
            |f, c| f.new_object(c, class_name, method, args),
        )
    }
    fn call_static_boolean_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> bool {
        self.replay_or(
            ctx,
            |v| matches!(v, JValue::Boolean(true)),
            |f, c| f.call_static_boolean_method(c, class_name, method, args),
        )
    }
    fn call_static_int_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i32 {
        self.replay_or(ctx, |v| v.as_int().unwrap_or(0), |f, c| {
            f.call_static_int_method(c, class_name, method, args)
        })
    }
    fn call_static_long_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i64 {
        self.replay_or(ctx, |v| v.as_long().unwrap_or(0), |f, c| {
            f.call_static_long_method(c, class_name, method, args)
        })
    }
    fn call_static_void_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) {
        self.replay_or(ctx, |_| (), |f, c| {
            f.call_static_void_method(c, class_name, method, args)
        })
    }
    fn get_boolean_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> bool {
        self.replay_or(
            ctx,
            |v| matches!(v, JValue::Boolean(true)),
            |f, c| f.get_boolean_field(c, obj, field),
        )
    }
    fn get_int_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> i32 {
        self.replay_or(ctx, |v| v.as_int().unwrap_or(0), |f, c| {
            f.get_int_field(c, obj, field)
        })
    }
    fn get_long_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> i64 {
        self.replay_or(ctx, |v| v.as_long().unwrap_or(0), |f, c| {
            f.get_long_field(c, obj, field)
        })
    }
    fn get_static_boolean_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> bool {
        self.replay_static_field_or(
            ctx,
            false,
            |v| matches!(v, JValue::Boolean(true)),
            |f, c| f.get_static_boolean_field(c, class_name, field),
        )
    }
    fn get_static_int_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> i32 {
        self.replay_static_field_or(
            ctx,
            0,
            |v| v.as_int().unwrap_or(0),
            |f, c| f.get_static_int_field(c, class_name, field),
        )
    }
    fn get_static_long_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> i64 {
        self.replay_static_field_or(
            ctx,
            0,
            |v| v.as_long().unwrap_or(0),
            |f, c| f.get_static_long_field(c, class_name, field),
        )
    }
    fn call_byte_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i8 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Byte(b) => b,
                _ => 0,
            },
            |f, c| f.call_byte_method(c, obj, method, args),
        )
    }
    fn call_char_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> u16 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Char(ch) => ch,
                _ => 0,
            },
            |f, c| f.call_char_method(c, obj, method, args),
        )
    }
    fn call_short_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i16 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Short(s) => s,
                _ => 0,
            },
            |f, c| f.call_short_method(c, obj, method, args),
        )
    }
    fn call_float_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> f32 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Float(fv) => fv,
                _ => 0.0,
            },
            |f, c| f.call_float_method(c, obj, method, args),
        )
    }
    fn call_double_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> f64 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Double(dv) => dv,
                _ => 0.0,
            },
            |f, c| f.call_double_method(c, obj, method, args),
        )
    }
    fn call_static_byte_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i8 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Byte(b) => b,
                _ => 0,
            },
            |f, c| f.call_static_byte_method(c, class_name, method, args),
        )
    }
    fn call_static_char_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> u16 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Char(ch) => ch,
                _ => 0,
            },
            |f, c| f.call_static_char_method(c, class_name, method, args),
        )
    }
    fn call_static_short_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i16 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Short(s) => s,
                _ => 0,
            },
            |f, c| f.call_static_short_method(c, class_name, method, args),
        )
    }
    fn call_static_float_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> f32 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Float(fv) => fv,
                _ => 0.0,
            },
            |f, c| f.call_static_float_method(c, class_name, method, args),
        )
    }
    fn call_static_double_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> f64 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Double(dv) => dv,
                _ => 0.0,
            },
            |f, c| f.call_static_double_method(c, class_name, method, args),
        )
    }
    fn get_byte_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> i8 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Byte(b) => b,
                _ => 0,
            },
            |f, c| f.get_byte_field(c, obj, field),
        )
    }
    fn get_char_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> u16 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Char(ch) => ch,
                _ => 0,
            },
            |f, c| f.get_char_field(c, obj, field),
        )
    }
    fn get_short_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> i16 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Short(s) => s,
                _ => 0,
            },
            |f, c| f.get_short_field(c, obj, field),
        )
    }
    fn get_float_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> f32 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Float(fv) => fv,
                _ => 0.0,
            },
            |f, c| f.get_float_field(c, obj, field),
        )
    }
    fn get_double_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> f64 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Double(dv) => dv,
                _ => 0.0,
            },
            |f, c| f.get_double_field(c, obj, field),
        )
    }
    fn set_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: JValue,
    ) {
        self.replay_or(ctx, |_| (), |f, c| f.set_field(c, obj, field, value))
    }
    fn get_static_byte_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> i8 {
        self.replay_static_field_or(
            ctx,
            0,
            |v| match v {
                JValue::Byte(b) => b,
                _ => 0,
            },
            |f, c| f.get_static_byte_field(c, class_name, field),
        )
    }
    fn get_static_char_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> u16 {
        self.replay_static_field_or(
            ctx,
            0,
            |v| match v {
                JValue::Char(ch) => ch,
                _ => 0,
            },
            |f, c| f.get_static_char_field(c, class_name, field),
        )
    }
    fn get_static_short_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> i16 {
        self.replay_static_field_or(
            ctx,
            0,
            |v| match v {
                JValue::Short(s) => s,
                _ => 0,
            },
            |f, c| f.get_static_short_field(c, class_name, field),
        )
    }
    fn get_static_float_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> f32 {
        self.replay_static_field_or(
            ctx,
            0.0,
            |v| match v {
                JValue::Float(fv) => fv,
                _ => 0.0,
            },
            |f, c| f.get_static_float_field(c, class_name, field),
        )
    }
    fn get_static_double_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> f64 {
        self.replay_static_field_or(
            ctx,
            0.0,
            |v| match v {
                JValue::Double(dv) => dv,
                _ => 0.0,
            },
            |f, c| f.get_static_double_field(c, class_name, field),
        )
    }
    fn set_static_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: JValue,
    ) {
        self.replay_or(ctx, |_| (), |f, c| {
            f.set_static_field(c, class_name, field, value)
        })
    }
    fn on_unhandled_static_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        kind: &str,
        class_name: &str,
        field: &FieldDesc,
    ) -> Option<JValue> {
        self.replay_or(
            ctx,
            |v| if matches!(v, JValue::Void) { None } else { Some(v) },
            |f, c| f.on_unhandled_static_field(c, kind, class_name, field),
        )
    }
}

// ============================================================================
// 活跃录制会话（挂载在 AndroidEmulator 上）
// ============================================================================

/// 在 Unicorn `code_hook` 内直接捕获 `TapeFullState`（避免外层借用冲突）
fn capture_state_from_uc(
    uc: &Unicorn<'_, EmuState>,
    linker: &LinkerTapeState,
    cpu_layout: CpuContext,
) -> EmuResult<TapeFullState> {
    let regs = capture_generic_context(uc)?;
    let data = uc.get_data();
    let vmas = data.mem.regions().cloned().collect();
    let mut nonzero_pages = BTreeMap::new();
    let mut page_buf = [0u8; 4096];
    for &page_addr in data.mem.mapped_pages() {
        uc.mem_read(page_addr, &mut page_buf)?;
        if !is_zero_page(&page_buf) {
            nonzero_pages.insert(page_addr, page_buf);
        }
    }
    Ok(TapeFullState {
        regs,
        cpu_layout,
        vmas,
        heap: data.mem.heap_ref().clone(),
        brk_cursor: data.mem.brk_cursor(),
        mmap_cursor: data.mem.mmap_cursor(),
        host_scratch: data.mem.host_scratch_ref().clone(),
        freeze_layout: data.mem.is_layout_frozen(),
        nonzero_pages,
        linker: linker.clone(),
        trampolines: data.trampolines.export_tape_state(),
        jni: data.jni.export_tape_state(),
        vfs: data.vfs.export_tape_state(),
    })
}

#[derive(Clone)]
struct RecorderKeyframeCtx {
    bus: Arc<EventLogBus>,
    tape: Arc<Mutex<Option<Tape>>>,
    linker_snapshot: Arc<Mutex<LinkerTapeState>>,
    last_kf_insn: Arc<AtomicU64>,
    next_kf_insn: Arc<AtomicU64>,
    base_captured: Arc<AtomicBool>,
    kf_interval: u64,
    cpu_layout: CpuContext,
}

impl RecorderKeyframeCtx {
    #[cold]
    fn capture_base(&self, uc: &Unicorn<'_, EmuState>) {
        if let Ok(lk) = self.linker_snapshot.lock() {
            if let Ok(state) = capture_state_from_uc(uc, &lk, self.cpu_layout) {
                let mut meta = TapeMeta::new(0, "tt_base", "unicorn");
                meta.insn_count = 0;
                let t = Tape::from_base(meta, state);
                if let Ok(mut tg) = self.tape.lock() {
                    *tg = Some(t);
                }
                self.bus.mark_keyframe_event_offset(0);
                self.last_kf_insn.store(0, Ordering::Relaxed);
                self.base_captured.store(true, Ordering::Relaxed);
            }
        }
    }

    #[cold]
    fn capture_periodic(&self, uc: &Unicorn<'_, EmuState>, cur: u64) {
        if self.last_kf_insn.load(Ordering::Relaxed) == cur {
            return;
        }
        if let Ok(lk) = self.linker_snapshot.lock() {
            if let Ok(state) = capture_state_from_uc(uc, &lk, self.cpu_layout) {
                if let Ok(mut tg) = self.tape.lock() {
                    if let Some(t) = tg.as_mut() {
                        let idx = t.len() as u32;
                        let mut meta = TapeMeta::new(idx, format!("kf_{cur}"), "unicorn");
                        meta.insn_count = cur;
                        if t.push_delta(meta, state).is_ok() {
                            self.bus.mark_keyframe_event_offset(cur);
                            self.last_kf_insn.store(cur, Ordering::Relaxed);
                            self.next_kf_insn
                                .store(cur.saturating_add(self.kf_interval), Ordering::Relaxed);
                        }
                    }
                }
            }
        }
    }
}

pub(crate) struct ActiveTimeTravelRecorder {
    pub config: RecordConfig,
    pub bus: Arc<EventLogBus>,
    pub tape: Arc<Mutex<Option<Tape>>>,
    pub linker_snapshot: Arc<Mutex<LinkerTapeState>>,
    pub last_kf_insn: Arc<AtomicU64>,
    pub next_kf_insn: Arc<AtomicU64>,
    pub primary_hook: UcHookId,
    pub tail_code_hook: Arc<Mutex<Option<UcHookId>>>,
    pub use_code_hook: bool,
    pub tail_code_active: Arc<AtomicBool>,
    pub wrapped_jni_slot: Option<SharedJniHandlerSlot>,
}

impl Drop for ActiveTimeTravelRecorder {
    fn drop(&mut self) {
        self.bus.clear_record_uc_handle();
    }
}

impl ActiveTimeTravelRecorder {
    pub fn start(emu: &mut AndroidEmulator, config: RecordConfig) -> EmuResult<Self> {
        if emu.backend_kind() != BackendKind::Unicorn {
            return Err(EmuError::Backend(format!(
                "时间旅行录制仅支持 `unicorn` 后端（当前为 `{}`；可先用当前后端保存一期 .rtape，再通过 from_tape 切入 unicorn 开启时间旅行精录）",
                emu.backend_kind()
            )));
        }

        let bus = Arc::new(EventLogBus::new_record());
        let tape: Arc<Mutex<Option<Tape>>> = Arc::new(Mutex::new(None));
        let base_captured = Arc::new(AtomicBool::new(false));
        let linker_snapshot = Arc::new(Mutex::new(emu.linker().export_tape_state()));
        let cpu_layout = *emu.cpu_layout();

        // 1. 挂载 VFS 确定性事件总线（实时时钟 & 只读宿主机文件捕获）
        emu.vfs_mut().set_tt_bus(Some(Arc::clone(&bus)));

        // 2. 包装 JNI Handler（默认开启，实现离线脱离 JS 回放）
        let wrapped_jni_slot = if config.capture_jni {
            let slot: SharedJniHandlerSlot = Rc::new(RefCell::new(None));
            let prev = emu
                .jni_mut()
                .swap_handler(Box::new(RecordJniHandler::new(
                    Rc::clone(&slot),
                    Arc::clone(&bus),
                )));
            *slot.borrow_mut() = Some(prev);
            Some(slot)
        } else {
            None
        };

        // 3. 挂载全局 Unicorn 录制 Hook：
        //    - 默认采用 `UC_HOOK_BLOCK` 基本块级计数 + pending-block 精准提交模型（吞吐大幅提升）；
        //    - 若 `0 < keyframe_interval < TCG_MAX_INSNS(512)`（测试/超密关键帧），回退精确逐指令 `UC_HOOK_CODE`；
        //    - 当 `max_insns > 0` 且当前 TB 即将跨过 `max_insns`（`cur + n_insns > max_insns`）时，动态挂载精确尾部
        //      `UC_HOOK_CODE`、失效可执行缓存并通过 `uc.reg_write(PC, addr)` 触发 Unicorn `quit_request` 重译当前 TB，
        //      在零提前退出 `emu_start` 的前提下精准停靠于 `max_insns`（含单 TB 自循环与跳板边界）。
        let kf_interval = config.keyframe_interval;
        let max_insns = config.max_insns;
        let last_kf_insn = Arc::new(AtomicU64::new(u64::MAX));
        let next_kf_insn = Arc::new(AtomicU64::new(if kf_interval > 0 {
            kf_interval
        } else {
            u64::MAX
        }));
        let tail_code_hook: Arc<Mutex<Option<UcHookId>>> = Arc::new(Mutex::new(None));
        let tail_code_active = Arc::new(AtomicBool::new(false));

        let use_code_hook = kf_interval > 0 && kf_interval < BLOCK_HOOK_MAX_TB_INSNS;

        let kf_ctx = RecorderKeyframeCtx {
            bus: Arc::clone(&bus),
            tape: Arc::clone(&tape),
            linker_snapshot: Arc::clone(&linker_snapshot),
            last_kf_insn: Arc::clone(&last_kf_insn),
            next_kf_insn: Arc::clone(&next_kf_insn),
            base_captured: Arc::clone(&base_captured),
            kf_interval,
            cpu_layout,
        };

        let hook_res = {
            let uc = emu.try_uc_mut().expect("Unicorn backend verified");
            bus.set_record_uc_handle(uc.get_handle());
            if use_code_hook {
                let ctx = kf_ctx.clone();
                uc.add_code_hook(0, u64::MAX, move |uc, addr, _size| {
                    if addr == RET_MAGIC_ADDR {
                        return;
                    }
                    let cur = ctx.bus.cur_insn();
                    if max_insns > 0 && cur >= max_insns {
                        let st = uc.get_data_mut();
                        st.manual_stop = true;
                        st.tt_stopped_at_pc = true;
                        let _ = uc.emu_stop();
                        return;
                    }
                    if !ctx.base_captured.load(Ordering::Relaxed) {
                        ctx.capture_base(uc);
                    } else if kf_interval > 0
                        && cur >= ctx.next_kf_insn.load(Ordering::Relaxed)
                    {
                        ctx.capture_periodic(uc, cur);
                    }
                    ctx.bus.fetch_add_insn();
                })
                .map_err(|e| EmuError::Backend(format!("挂载时间旅行录制 Hook 失败: {e:?}")))
            } else {
                let ctx = kf_ctx.clone();
                let tail_active_h = Arc::clone(&tail_code_active);
                let tail_hook_slot = Arc::clone(&tail_code_hook);
                uc.get_data_mut().fast_block_after_ttd_recorder = false;
                uc.add_block_hook(0, u64::MAX, move |uc, addr, size| {
                    if addr == RET_MAGIC_ADDR {
                        ctx.bus.commit_full_pending();
                        return;
                    }
                    let cur = ctx.bus.commit_full_pending();
                    if size == 0 {
                        return;
                    }

                    // 已切换至精确尾部 `UC_HOOK_CODE`：
                    // 1. 在 TB 入口先行检查 `cur >= max_insns`（保证在跳板前精准刹停）；
                    // 2. 单指令 HLE/JNI 跳板必须先于内建跳板 Code Hook 完成基线/关键帧捕获与 `+1` 计数
                    //    （动态追加的 `tail_code_hook` 排在跳板 Hook 之后），并由 `tail_code_hook` 跳过同一槽位。
                    if max_insns > 0 && tail_active_h.load(Ordering::Relaxed) {
                        if cur >= max_insns {
                            let st = uc.get_data_mut();
                            st.manual_stop = true;
                            st.tt_stopped_at_pc = true;
                            let _ = uc.emu_stop();
                            return;
                        }
                        let n_insns = (size as u64) >> 2;
                        if n_insns == 1 && is_single_insn_trampoline_slot(uc, addr) {
                            if !ctx.base_captured.load(Ordering::Relaxed) {
                                ctx.capture_base(uc);
                            } else if kf_interval > 0
                                && cur >= ctx.next_kf_insn.load(Ordering::Relaxed)
                            {
                                ctx.capture_periodic(uc, cur);
                            }
                            ctx.bus.fetch_add_insn();
                        }
                        return;
                    }

                    if max_insns > 0 && cur >= max_insns {
                        let st = uc.get_data_mut();
                        st.manual_stop = true;
                        st.tt_stopped_at_pc = true;
                        let _ = uc.emu_stop();
                        return;
                    }

                    if !ctx.base_captured.load(Ordering::Relaxed) {
                        ctx.capture_base(uc);
                    } else if kf_interval > 0
                        && cur >= ctx.next_kf_insn.load(Ordering::Relaxed)
                    {
                        ctx.capture_periodic(uc, cur);
                    }

                    let n_insns = (size as u64) >> 2;
                    // 若执行完本 TB 将超过 `max_insns`，动态挂载精确尾部 `UC_HOOK_CODE`、失效所有可执行缓存，
                    // 并写入 `PC = addr` 触发 Unicorn `quit_request` 立即中止当前未带 code_hook 的旧 TB、
                    // 重译带 `UC_HOOK_CODE` 的新 TB 并精准停在 `max_insns`！
                    if max_insns > 0 && cur.saturating_add(n_insns) > max_insns {
                        let tctx = ctx.clone();
                        if let Ok(cid) = uc.add_code_hook(0, u64::MAX, move |uc, caddr, _csize| {
                            if caddr == RET_MAGIC_ADDR
                                || is_single_insn_trampoline_slot(uc, caddr)
                            {
                                return;
                            }
                            let ccur = tctx.bus.cur_insn();
                            if ccur >= max_insns {
                                let st = uc.get_data_mut();
                                st.manual_stop = true;
                                st.tt_stopped_at_pc = true;
                                let _ = uc.emu_stop();
                                return;
                            }
                            if !tctx.base_captured.load(Ordering::Relaxed) {
                                tctx.capture_base(uc);
                            } else if kf_interval > 0
                                && ccur >= tctx.next_kf_insn.load(Ordering::Relaxed)
                            {
                                tctx.capture_periodic(uc, ccur);
                            }
                            tctx.bus.fetch_add_insn();
                        }) {
                            if let Ok(mut slot) = tail_hook_slot.lock() {
                                *slot = Some(cid);
                            }
                            tail_active_h.store(true, Ordering::Relaxed);
                            {
                                let d = uc.get_data_mut();
                                let fast_after = d.fast_block_after_ttd_recorder;
                                d.tracer.abort_fast_block_for_retranslate(addr, fast_after);
                            }
                            flush_exec_vma_caches(uc);
                            let _ = uc.reg_write(RegisterARM64::PC, addr);
                            return;
                        }
                    }

                    if n_insns == 1 && is_single_insn_trampoline_slot(uc, addr) {
                        // 单指令 HLE/JNI 跳板立即提交 +1，使跳板内时钟/JNI 事件计数与旧逐指令模型完全一致
                        ctx.bus.fetch_add_insn();
                    } else if n_insns > 0 {
                        ctx.bus
                            .set_pending_block(addr, addr.saturating_add(size as u64));
                    }
                })
                .map_err(|e| EmuError::Backend(format!("挂载时间旅行块级录制 Hook 失败: {e:?}")))
            }
        };

        let primary_hook = match hook_res {
            Ok(id) => id,
            Err(err) => {
                // 失败回滚：避免把模拟器永久留在 Record 总线/包装器状态
                bus.clear_record_uc_handle();
                emu.vfs_mut().set_tt_bus(None);
                if let Some(slot) = wrapped_jni_slot {
                    if let Some(orig) = slot.borrow_mut().take() {
                        emu.jni_mut().swap_handler(orig);
                    }
                }
                return Err(err);
            }
        };

        // 精确 `code_hook` 模式下确保录制 Hook 严格位于 HLE/JNI 跳板 Hook 之前执行；
        // `UC_HOOK_BLOCK` 模式在 Unicorn 中天然先于所有 `UC_HOOK_CODE`（含跳板）执行。
        if use_code_hook {
            if let Err(err) = emu.move_builtin_code_hooks_to_tail() {
                bus.clear_record_uc_handle();
                if let Some(uc) = emu.try_uc_mut() {
                    let _ = uc.remove_hook(primary_hook);
                }
                emu.vfs_mut().set_tt_bus(None);
                if let Some(slot) = wrapped_jni_slot {
                    if let Some(orig) = slot.borrow_mut().take() {
                        emu.jni_mut().swap_handler(orig);
                    }
                }
                return Err(err);
            }
        }

        // 刷清全部可执行 VMA（含手动映射/JIT 页）的 TB 缓存，确保新挂载的录制 Hook 立即生效
        if let Some(uc) = emu.try_uc_mut() {
            flush_exec_vma_caches(uc);
        }

        Ok(Self {
            config,
            bus,
            tape,
            linker_snapshot,
            last_kf_insn,
            next_kf_insn,
            primary_hook,
            tail_code_hook,
            use_code_hook,
            tail_code_active,
            wrapped_jni_slot,
        })
    }

    pub fn refresh_linker(&self, linker: &LinkerTapeState) {
        if let Ok(mut lk) = self.linker_snapshot.lock() {
            *lk = linker.clone();
        }
    }

    /// 连续多次 `call_address` 间自动捕获调用边界关键帧（保留新的 `PC`/`SP`/`LR`/`X0..X7` 与宿主侧写入）
    pub fn record_call_boundary(
        &self,
        engine: &CpuEngine<EmuState>,
        cpu_layout: &CpuContext,
        linker: &DynamicLinker,
    ) -> EmuResult<()> {
        let cur = self.bus.flush_pending_via_uc_handle(true);
        let lk = linker.export_tape_state();
        self.refresh_linker(&lk);
        let regs = capture_generic_context(engine)?;
        let data = engine.get_data();
        let vmas = data.mem.regions().cloned().collect();
        let mut nonzero_pages = BTreeMap::new();
        let mut page_buf = [0u8; 4096];
        for &page_addr in data.mem.mapped_pages() {
            engine.mem_read(page_addr, &mut page_buf)?;
            if !is_zero_page(&page_buf) {
                nonzero_pages.insert(page_addr, page_buf);
            }
        }
        let state = TapeFullState {
            regs,
            cpu_layout: *cpu_layout,
            vmas,
            heap: data.mem.heap_ref().clone(),
            brk_cursor: data.mem.brk_cursor(),
            mmap_cursor: data.mem.mmap_cursor(),
            host_scratch: data.mem.host_scratch_ref().clone(),
            freeze_layout: data.mem.is_layout_frozen(),
            nonzero_pages,
            linker: lk,
            trampolines: data.trampolines.export_tape_state(),
            jni: data.jni.export_tape_state(),
            vfs: data.vfs.export_tape_state(),
        };
        let mut tg = self
            .tape
            .lock()
            .map_err(|_| EmuError::Backend("时间旅行录制磁带锁损坏".to_string()))?;
        if let Some(t) = tg.as_mut() {
            let idx = t.len() as u32;
            let mut meta = TapeMeta::new(idx, format!("call_boundary_{cur}"), "unicorn");
            meta.insn_count = cur;
            t.push_delta(meta, state)?;
            self.bus.mark_keyframe_event_offset(cur);
            self.last_kf_insn.store(cur, Ordering::Relaxed);
            if self.config.keyframe_interval > 0 {
                self.next_kf_insn.store(
                    cur.saturating_add(self.config.keyframe_interval),
                    Ordering::Relaxed,
                );
            }
        }
        Ok(())
    }

    /// `emu_start` 正常返回（`RET_MAGIC_ADDR` / `ManualStop` / `max_instructions` / 协程让出）时
    /// 立即按当前 `PC` 冲刷并清空待决 TB，避免后续调用覆写 `PC` 后将上一调用未执行的尾部指令误提交。
    pub fn on_emu_exit(&self) {
        self.bus.flush_pending_via_uc_handle(true);
    }

    /// Guest 指令执行过程中发生异常（崩溃）时精准校正指令计数，消除幽灵 `end_insn`
    pub fn on_guest_crash(&self) {
        if self.use_code_hook || self.tail_code_active.load(Ordering::Relaxed) {
            self.bus.dec_insn_on_crash();
        } else {
            self.bus.flush_pending_via_uc_handle(true);
        }
    }

    pub fn bookmark(&self, label: impl Into<String>) -> u64 {
        self.bus.add_bookmark(label.into())
    }

    pub fn recorded_insns(&self) -> u64 {
        self.bus.flush_pending_via_uc_handle(false)
    }

    /// 结束录制、卸载 Hook、还原原 `JniHandler` 并写入完整 `.rtape` 时间旅行磁带文件
    pub fn finish(self, emu: &mut AndroidEmulator, path: impl AsRef<Path>) -> EmuResult<TapeSummary> {
        // 0. 精准冲刷尚未提交的末尾 TB（根据当前 PC 决定完整提交或 mid-TB 截断）
        if let Ok(pc) = emu.cpu().reg_read(RegisterARM64::PC) {
            self.bus.sync_pending_with_pc(pc, true);
        } else {
            self.bus.commit_full_pending();
        }
        self.bus.clear_record_uc_handle();

        // 1. 卸载录制 Hook 与 VFS 总线，仅当 RecordJniHandler 仍挂载时还原原 JniHandler
        if let Some(uc) = emu.try_uc_mut() {
            let _ = uc.remove_hook(self.primary_hook);
            if let Some(tail_id) = self.tail_code_hook.lock().ok().and_then(|mut g| g.take()) {
                let _ = uc.remove_hook(tail_id);
            }
        }
        emu.vfs_mut().set_tt_bus(None);
        if let Some(slot) = self.wrapped_jni_slot.as_ref() {
            if Rc::strong_count(slot) > 1 {
                if let Some(orig) = slot.borrow_mut().take() {
                    emu.jni_mut().swap_handler(orig);
                }
            }
        }

        // 2. 取出内存磁带（若期间未执行任何指令，直接以当前态作为 0 指令 BASE）
        let end_insn = self.bus.cur_insn();
        let maybe_tape = self
            .tape
            .lock()
            .map_err(|_| EmuError::Backend("时间旅行录制磁带锁损坏".to_string()))?
            .take();
        let mut tape = match maybe_tape {
            Some(t) => t,
            None => {
                let state = emu.capture_tape_state()?;
                let mut meta = TapeMeta::new(0, "tt_base", "unicorn");
                meta.insn_count = 0;
                self.bus.mark_keyframe_event_offset(0);
                Tape::from_base(meta, state)
            }
        };

        // 3. 若终点指令数大于最后一帧关键帧，追加终点增量关键帧（加速跳到末尾与反向追踪！）
        let last_kf = tape
            .keyframe_insn(tape.len().saturating_sub(1))
            .unwrap_or(0);
        if end_insn > last_kf {
            let end_state = emu.capture_tape_state()?;
            let idx = tape.len() as u32;
            let mut meta = TapeMeta::new(idx, format!("tt_end_{end_insn}"), "unicorn");
            meta.insn_count = end_insn;
            tape.push_delta(meta, end_state)?;
            self.bus.mark_keyframe_event_offset(end_insn);
        }

        // 4. 写入 CHUNK_EVENT_LOG (Tag=3) 并原子落盘
        let ev_log = self.bus.export_event_log(&self.config);
        tape.set_event_log(Some(ev_log));
        tape.save_file(path)
    }
}

// ============================================================================
// 时间旅行离线回放与反向调试引擎（TimeTravelPlayer）
// ============================================================================

struct MicroSnapshot {
    insn: u64,
    event_cursor: usize,
    layout_epoch: u64,
    emu_snap: EmuSnapshot,
    vfs: VfsTapeState,
    trampolines: TrampolineTapeState,
}

const MAX_KEYFRAME_CACHE: usize = 8;
const MAX_MICRO_SNAPSHOTS: usize = 32;

/// `.rtape` 二期时间旅行播放器（支持精确 `seek_insn`、单步前进/回退、`continue_backward` 与反向观察点）
pub struct TimeTravelPlayer {
    tape: Tape,
    event_log: Arc<TapeEventLog>,
    bus: Arc<EventLogBus>,
    emu: AndroidEmulator,
    cur_insn: u64,
    /// LRU 物化关键帧缓存：`(keyframe_idx, TapeFullState)`
    kf_cache: VecDeque<(usize, TapeFullState)>,
    /// 轻量微快照环：让连续 `step_backward(1)` / GDB `rs` 降至 <0.1ms
    micro_ring: VecDeque<MicroSnapshot>,
    /// 是否已切出录制轨道进入实时分叉执行
    live_forked: bool,
}

impl TimeTravelPlayer {
    /// 从磁盘 `.rtape` 文件打开时间旅行会话（自动恢复至 `insn = start_insn`）
    pub fn open(path: impl AsRef<Path>) -> EmuResult<Self> {
        let tape = Tape::load_file(path)?;
        Self::from_tape(tape)
    }

    /// 从已加载的 `Tape` 构建时间旅行会话
    pub fn from_tape(tape: Tape) -> EmuResult<Self> {
        let event_log = tape.event_log_arc().ok_or_else(|| {
            EmuError::Backend(
                "该 .rtape 文件不包含二期时间旅行事件日志（CHUNK_EVENT_LOG），请先使用 start_time_travel_record / emu.record.start 录制"
                    .to_string(),
            )
        })?;
        let bus = Arc::new(EventLogBus::new_replay(Arc::clone(&event_log)));
        let mut emu = AndroidEmulator::builder()
            .backend(BackendKind::Unicorn)
            .jni_handler(Box::new(ReplayJniHandler::new(Arc::clone(&bus))))
            .build()?;
        emu.vfs_mut().set_tt_bus(Some(Arc::clone(&bus)));
        // 离线只读宿主机文件映射直接挂载到专用只读区（不污染 overlay_files / overlay_dirs）
        emu.vfs_mut()
            .set_replay_host_files(event_log.host_files.iter().cloned().collect());

        let start_insn = event_log.start_insn;
        let mut player = Self {
            tape,
            event_log,
            bus,
            emu,
            cur_insn: start_insn,
            kf_cache: VecDeque::with_capacity(MAX_KEYFRAME_CACHE),
            micro_ring: VecDeque::with_capacity(MAX_MICRO_SNAPSHOTS),
            live_forked: false,
        };
        player.restore_keyframe(0)?;
        Ok(player)
    }

    pub fn tape(&self) -> &Tape {
        &self.tape
    }

    pub fn event_log(&self) -> &TapeEventLog {
        &self.event_log
    }

    pub fn emu(&self) -> &AndroidEmulator {
        &self.emu
    }

    pub fn emu_mut(&mut self) -> &mut AndroidEmulator {
        &mut self.emu
    }

    pub fn current_insn(&self) -> u64 {
        self.cur_insn
    }

    pub fn start_insn(&self) -> u64 {
        self.event_log.start_insn
    }

    pub fn total_insns(&self) -> u64 {
        self.event_log.end_insn
    }

    pub fn bookmarks(&self) -> &[(u64, String)] {
        &self.event_log.bookmarks
    }

    pub fn is_live_forked(&self) -> bool {
        self.live_forked
    }

    /// 显式切换为实时分叉模式（允许修改寄存器/内存并脱离录制历史继续探索）
    pub fn enter_live_fork(&mut self) {
        self.live_forked = true;
        self.bus.set_live_fork(true);
        self.micro_ring.clear();
    }

    /// 从 LRU 缓存获取或物化指定关键帧 `kf_idx`
    fn get_keyframe_state(&mut self, kf_idx: usize) -> EmuResult<TapeFullState> {
        if let Some(pos) = self.kf_cache.iter().position(|(i, _)| *i == kf_idx) {
            let entry = self.kf_cache.remove(pos).unwrap();
            let cloned = entry.1.clone();
            self.kf_cache.push_back(entry);
            return Ok(cloned);
        }
        let (_, state) = self.tape.materialize_index(kf_idx)?;
        if self.kf_cache.len() >= MAX_KEYFRAME_CACHE {
            self.kf_cache.pop_front();
        }
        self.kf_cache.push_back((kf_idx, state.clone()));
        Ok(state)
    }

    /// 恢复至关键帧 `kf_idx`，并同步精确事件游标（自动清空旧窗口微快照环）
    fn restore_keyframe(&mut self, kf_idx: usize) -> EmuResult<()> {
        let kf_insn = self.tape.keyframe_insn(kf_idx).unwrap_or(0);
        let state = self.get_keyframe_state(kf_idx)?;
        // 必须先退出 LiveFork 再调用 apply_tape_state，确保 restore_tape_state 按确定性回放路径保留 BCLK 与离线 sysroot 语义
        let was_forked = self.live_forked;
        self.bus.set_live_fork(false);
        if let Err(e) = self.emu.apply_tape_state(state) {
            self.bus.set_live_fork(was_forked);
            return Err(e);
        }
        let ev_cursor = self.bus.event_cursor_for_keyframe(kf_insn);
        self.bus.set_cur_insn(kf_insn);
        self.bus.set_replay_cursor(ev_cursor);
        self.live_forked = false;
        self.cur_insn = kf_insn;
        self.micro_ring.clear();
        Ok(())
    }

    /// 尝试从微快照环恢复最接近且 `<= target_insn` 的内存微快照（严格校验 `layout_epoch`，失败安全回退关键帧）
    fn try_restore_micro_snapshot(&mut self, target_insn: u64, min_insn: u64) -> EmuResult<bool> {
        let best_pos = self
            .micro_ring
            .iter()
            .enumerate()
            .filter(|(_, m)| m.insn >= min_insn && m.insn <= target_insn)
            .max_by_key(|(_, m)| m.insn)
            .map(|(i, _)| i);
        let Some(idx) = best_pos else {
            return Ok(false);
        };
        let cur_epoch = self.emu.cpu().get_data().mem.layout_epoch();
        if self.micro_ring[idx].layout_epoch != cur_epoch {
            return Ok(false);
        }
        let vfs_state = self.micro_ring[idx].vfs.clone();
        let tramp_state = self.micro_ring[idx].trampolines.clone();
        let insn = self.micro_ring[idx].insn;
        let ev_cursor = self.micro_ring[idx].event_cursor;

        if self.emu.restore_snapshot(&self.micro_ring[idx].emu_snap).is_err() {
            return Ok(false);
        }
        // 先退出 LiveFork 再调用 restore_tape_state，避免 is_tt_replaying() 返回 false 导致 boot_clock_ns/sysroot_mounts 误走实钟分支
        let was_forked = self.live_forked;
        self.bus.set_live_fork(false);
        {
            let d = self.emu.cpu_mut().get_data_mut();
            d.vfs.restore_tape_state(vfs_state);
            d.manual_stop = false;
            d.tt_stopped_at_pc = false;
        }
        {
            let mem = std::mem::replace(
                &mut self.emu.cpu_mut().get_data_mut().mem,
                crate::memory::MemoryManager::new(0, 0),
            );
            let mut tramps = std::mem::take(&mut self.emu.cpu_mut().get_data_mut().trampolines);
            let res = tramps.restore_tape_state_and_rewrite(self.emu.cpu_mut(), &mem, tramp_state);
            let d = self.emu.cpu_mut().get_data_mut();
            d.mem = mem;
            d.trampolines = tramps;
            if res.is_err() {
                self.bus.set_live_fork(was_forked);
                return Ok(false);
            }
        }
        self.bus.set_cur_insn(insn);
        self.bus.set_replay_cursor(ev_cursor);
        self.live_forked = false;
        self.cur_insn = insn;
        Ok(true)
    }

    fn capture_micro_snapshot(&mut self) {
        if let Ok(emu_snap) = self.emu.capture_snapshot() {
            let d = self.emu.cpu().get_data();
            let ms = MicroSnapshot {
                insn: self.cur_insn,
                event_cursor: self.bus.replay_cursor(),
                layout_epoch: d.mem.layout_epoch(),
                emu_snap,
                vfs: d.vfs.export_tape_state(),
                trampolines: d.trampolines.export_tape_state(),
            };
            // 按 insn 去重，防止重复 seek 用同指令快照挤占微快照环
            if let Some(pos) = self.micro_ring.iter().position(|m| m.insn == self.cur_insn) {
                self.micro_ring[pos] = ms;
                return;
            }
            if self.micro_ring.len() >= MAX_MICRO_SNAPSHOTS {
                self.micro_ring.pop_front();
            }
            self.micro_ring.push_back(ms);
        }
    }

    /// 精确前向确定性重放到 `target_insn`（要求 `target_insn >= self.cur_insn`）
    fn replay_forward_to(
        &mut self,
        target_insn: u64,
        capture_micro_at: &[u64],
    ) -> EmuResult<()> {
        if target_insn <= self.cur_insn {
            return Ok(());
        }
        // 分段在指定的微快照锚点处停下留档，加速后续连续 rs 单步回退
        let mut stops: Vec<u64> = capture_micro_at
            .iter()
            .copied()
            .filter(|&s| s > self.cur_insn && s < target_insn)
            .collect();
        stops.sort_unstable();
        stops.dedup();
        stops.push(target_insn);

        for stop_at in stops {
            self.run_replay_until(stop_at)?;
            if stop_at < target_insn {
                self.capture_micro_snapshot();
            }
        }
        Ok(())
    }

    /// 底层 Unicorn 确定性重放循环：从当前 `cur_insn` 精准执行到 `stop_insn`（自动跨越多次调用边界）
    ///
    /// 当剩余步距大于 `BLOCK_HOOK_MAX_TB_INSNS` (512) 且无活跃 Tracer 时，先以 `UC_HOOK_BLOCK` 块级快进，
    /// 遇可能跨越 `stop_insn` 的边界块提前刹停并交由精确 `UC_HOOK_CODE` 补齐最后 `< 512` 条指令。
    fn run_replay_until(&mut self, stop_insn: u64) -> EmuResult<()> {
        while self.cur_insn < stop_insn {
            let mut pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
            if pc == RET_MAGIC_ADDR {
                if let Some(cb_idx) = self.tape.call_boundary_keyframe_at(self.cur_insn) {
                    self.restore_keyframe(cb_idx)?;
                    pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
                    if pc == RET_MAGIC_ADDR {
                        return Err(EmuError::Backend(format!(
                            "时间旅行调用边界关键帧 #{cb_idx} (insn={}) 仍位于 RET_MAGIC_ADDR",
                            self.cur_insn
                        )));
                    }
                } else {
                    return Err(EmuError::Backend(format!(
                        "时间旅行重放提前返回到 RET_MAGIC_ADDR @ insn={} (target={stop_insn})",
                        self.cur_insn
                    )));
                }
            }

            let remaining = stop_insn - self.cur_insn;
            if remaining > BLOCK_HOOK_MAX_TB_INSNS && !self.emu.is_tracing_active() {
                let before_insn = self.cur_insn;
                let reached = self.run_replay_block_sprint(pc, stop_insn)?;
                if reached || self.cur_insn >= stop_insn {
                    break;
                }
                if self.cur_insn > before_insn {
                    continue;
                }
                // 防御性兜底：若块级快进未推进指令计数（不可能于正常 TCG_MAX_INSNS<=512 发生），立即退回精确单步
                pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
                if pc == RET_MAGIC_ADDR {
                    continue;
                }
            }

            if self.run_replay_exact_code(pc, stop_insn)? || self.cur_insn >= stop_insn {
                break;
            }
        }
        Ok(())
    }

    /// 块级快速确定性重放（`UC_HOOK_BLOCK`）：永不越过 `stop_insn`，在边界块入口前精准刹停
    fn run_replay_block_sprint(&mut self, pc: u64, stop_insn: u64) -> EmuResult<bool> {
        self.bus.clear_pending();
        let bus_h = Arc::clone(&self.bus);
        let stopped_by_hook = Arc::new(AtomicBool::new(false));
        let stopped_h = Arc::clone(&stopped_by_hook);
        let hook_id = {
            let uc = self.emu.try_uc_mut().ok_or_else(|| {
                EmuError::Backend("时间旅行回放仅支持 Unicorn 后端".to_string())
            })?;
            uc.get_data_mut().tt_stopped_at_pc = false;
            let id = uc
                .add_block_hook(0, u64::MAX, move |uc, addr, size| {
                    if addr == RET_MAGIC_ADDR {
                        bus_h.commit_full_pending();
                        return;
                    }
                    let cur = bus_h.commit_full_pending();
                    if size == 0 {
                        return;
                    }
                    let n_insns = (size as u64) >> 2;
                    if cur >= stop_insn || cur.saturating_add(n_insns) > stop_insn {
                        stopped_h.store(true, Ordering::Relaxed);
                        uc.get_data_mut().tt_stopped_at_pc = true;
                        let _ = uc.emu_stop();
                        return;
                    }
                    if n_insns == 1 && is_single_insn_trampoline_slot(uc, addr) {
                        bus_h.fetch_add_insn();
                    } else if n_insns > 0 {
                        bus_h.set_pending_block(addr, addr.saturating_add(size as u64));
                    }
                })
                .map_err(|e| EmuError::Backend(format!("挂载时间旅行块级回放 Hook 失败: {e:?}")))?;
            flush_exec_vma_caches(uc);
            id
        };

        let res = {
            let uc = self.emu.try_uc_mut().expect("Unicorn backend");
            {
                let tracer = &mut uc.get_data_mut().tracer;
                tracer.clear_pending_fast_block();
                tracer.mark_regs_dirty();
                tracer.invalidate_insn_cache();
            }
            let r = uc.emu_start(pc, RET_MAGIC_ADDR, 0, 0);
            let handle = uc.get_handle();
            if let Ok(end_pc) = uc.reg_read(RegisterARM64::PC) {
                self.bus.sync_pending_with_pc(end_pc, true);
            } else {
                self.bus.commit_full_pending();
            }
            let _ = uc.remove_hook(hook_id);
            let d = uc.get_data_mut();
            d.tt_stopped_at_pc = false;
            let is_fault = r.is_err() && !stopped_by_hook.load(Ordering::Relaxed);
            d.tracer.flush_pending_at_emu_exit(handle, is_fault);
            d.tracer.mark_regs_dirty();
            r
        };
        self.cur_insn = self.bus.cur_insn();
        if let Err(err) = res {
            if !stopped_by_hook.load(Ordering::Relaxed) {
                return Err(EmuError::Backend(format!(
                    "时间旅行块级重放异常 @ insn={} (target={stop_insn}): {err:?}",
                    self.cur_insn
                )));
            }
        }
        Ok(self.cur_insn >= stop_insn)
    }

    /// 精确逐指令确定性重放（`UC_HOOK_CODE`）：用于小步距及块级快进后的尾部精确停靠
    fn run_replay_exact_code(&mut self, pc: u64, stop_insn: u64) -> EmuResult<bool> {
        self.bus.clear_pending();
        let bus_h = Arc::clone(&self.bus);
        let stopped_by_hook = Arc::new(AtomicBool::new(false));
        let stopped_h = Arc::clone(&stopped_by_hook);
        let hook_id = {
            let uc = self.emu.try_uc_mut().ok_or_else(|| {
                EmuError::Backend("时间旅行回放仅支持 Unicorn 后端".to_string())
            })?;
            uc.get_data_mut().tt_stopped_at_pc = false;
            uc.add_code_hook(0, u64::MAX, move |uc, addr, _size| {
                if addr == RET_MAGIC_ADDR {
                    return;
                }
                let cur = bus_h.cur_insn();
                if cur >= stop_insn {
                    stopped_h.store(true, Ordering::Relaxed);
                    uc.get_data_mut().tt_stopped_at_pc = true;
                    let _ = uc.emu_stop();
                    return;
                }
                bus_h.fetch_add_insn();
            })
            .map_err(|e| EmuError::Backend(format!("挂载时间旅行回放 Hook 失败: {e:?}")))?
        };

        // 保证回放 code_hook 严格先于 HLE/JNI 跳板 Hook 执行，防止在跳板边界停驻时双重执行
        if let Err(err) = self.emu.move_builtin_code_hooks_to_tail() {
            if let Some(uc) = self.emu.try_uc_mut() {
                let _ = uc.remove_hook(hook_id);
            }
            return Err(err);
        }

        let res = {
            let uc = self.emu.try_uc_mut().expect("Unicorn backend");
            {
                let tracer = &mut uc.get_data_mut().tracer;
                tracer.clear_pending_fast_block();
                tracer.mark_regs_dirty();
                tracer.invalidate_insn_cache();
            }
            let r = uc.emu_start(pc, RET_MAGIC_ADDR, 0, 0);
            let handle = uc.get_handle();
            let _ = uc.remove_hook(hook_id);
            let d = uc.get_data_mut();
            d.tt_stopped_at_pc = false;
            let is_fault = r.is_err() && !stopped_by_hook.load(Ordering::Relaxed);
            d.tracer.flush_pending_at_emu_exit(handle, is_fault);
            d.tracer.mark_regs_dirty();
            r
        };
        self.cur_insn = self.bus.cur_insn();
        if let Err(err) = res {
            if !stopped_by_hook.load(Ordering::Relaxed) {
                return Err(EmuError::Backend(format!(
                    "时间旅行重放异常 @ insn={} (target={stop_insn}): {err:?}",
                    self.cur_insn
                )));
            }
        }
        Ok(stopped_by_hook.load(Ordering::Relaxed) || self.cur_insn >= stop_insn)
    }

    fn validate_and_clamp_slice(&self, start_insn: u64, end_insn: u64) -> EmuResult<(u64, u64)> {
        if start_insn > end_insn {
            return Err(EmuError::Backend(format!(
                "trace_slice 区间非法: start_insn({start_insn}) > end_insn({end_insn})"
            )));
        }
        let tape_start = self.event_log.start_insn;
        let tape_end = self.event_log.end_insn;
        Ok((
            start_insn.clamp(tape_start, tape_end),
            end_insn.clamp(tape_start, tape_end),
        ))
    }

    /// 在 `[clamped_start, clamped_end)` 窗口上执行确定性切片追踪并安全回收 `BinaryTracer`
    fn run_trace_slice(
        &mut self,
        clamped_start: u64,
        clamped_end: u64,
        mut tracer: BinaryTracer,
    ) -> EmuResult<BinaryTracer> {
        // 1. 精准定位到切片起点（利用最近关键帧 + 块级快进，跳过不必要的末尾微快照留档，且自动退出 LiveFork）
        self.seek_insn_internal(clamped_start, false)?;

        let collect_modules = |emu: &AndroidEmulator| -> Vec<TraceModuleInfo> {
            emu.linker()
                .all_modules()
                .into_iter()
                .map(|m| TraceModuleInfo {
                    name: m.name,
                    base: m.base_addr,
                    size: m.image_size,
                })
                .collect()
        };

        // 空切片快路径：写入模块元数据并完成截断刷盘，无需挂载任何 Hook
        if clamped_start == clamped_end {
            let mods = collect_modules(&self.emu);
            if !mods.is_empty() {
                tracer.set_modules(mods);
            }
            tracer.set_active(false);
            tracer.finalize()?;
            return Ok(tracer);
        }

        // 2. 先卸载可能残留的旧 Tracer，挂载临时 stop_hook，再把内建 HLE/JNI 跳板移到 stop_hook 之后，
        //    最后挂载切片 BinaryTracer；最终 Unicorn UC_HOOK_CODE FIFO 顺序严格为：
        //    [stop_hook -> HLE/JNI trampolines -> tracer_code_hooks]
        //    - 在 `end_insn` 边界 stop_hook 最先触发 `emu_stop()`，阻断跳板与 tracer；
        //    - 在 `[start_insn, end_insn)` 内跳板先于 tracer 执行，保证 HLE 事件归属与寄存器增量与全量录制 100% 一致！
        self.emu.detach_tracer()?;
        self.bus.clear_pending();

        let bus_h = Arc::clone(&self.bus);
        let stopped_by_hook = Arc::new(AtomicBool::new(false));
        let stopped_h = Arc::clone(&stopped_by_hook);
        let stop_hook = {
            let uc = self.emu.try_uc_mut().ok_or_else(|| {
                EmuError::Backend("时间旅行切片追踪仅支持 Unicorn 后端".to_string())
            })?;
            uc.get_data_mut().tt_stopped_at_pc = false;
            uc.add_code_hook(0, u64::MAX, move |uc, addr, _size| {
                if addr == RET_MAGIC_ADDR {
                    return;
                }
                let cur = bus_h.cur_insn();
                if cur >= clamped_end {
                    stopped_h.store(true, Ordering::Relaxed);
                    uc.get_data_mut().tt_stopped_at_pc = true;
                    let _ = uc.emu_stop();
                    return;
                }
                bus_h.fetch_add_insn();
            })
            .map_err(|e| EmuError::Backend(format!("挂载切片停止 Hook 失败: {e:?}")))?
        };

        // 3. 将内建 HLE/JNI 跳板移至 stop_hook 之后
        if let Err(err) = self.emu.move_builtin_code_hooks_to_tail() {
            if let Some(uc) = self.emu.try_uc_mut() {
                let _ = uc.remove_hook(stop_hook);
                uc.get_data_mut().tt_stopped_at_pc = false;
            }
            return Err(err);
        }

        // 4. 挂载切片 BinaryTracer 到尾部（紧随 HLE/JNI 跳板之后，与全量录制完全同序）
        if let Err(err) = self.emu.set_tracer(tracer) {
            if let Some(uc) = self.emu.try_uc_mut() {
                let _ = uc.remove_hook(stop_hook);
                uc.get_data_mut().tt_stopped_at_pc = false;
            }
            return Err(err);
        }

        // 刷清全部可执行 VMA（含手工映射代码页）的 TB 缓存，确保 stop_hook 与 tracer 立即生效
        if let Some(uc) = self.emu.try_uc_mut() {
            flush_exec_vma_caches(uc);
        }

        // 5. 在 [clamped_start, clamped_end) 上前向确定性重放（支持跨越多次 call_address 边界）
        let loop_res = (|| -> EmuResult<()> {
            while self.cur_insn < clamped_end {
                let mut pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
                if pc == RET_MAGIC_ADDR {
                    if let Some(cb_idx) = self.tape.call_boundary_keyframe_at(self.cur_insn) {
                        self.restore_keyframe(cb_idx)?;
                        pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
                        if pc == RET_MAGIC_ADDR {
                            return Err(EmuError::Backend(format!(
                                "时间旅行调用边界关键帧 #{cb_idx} (insn={}) 仍位于 RET_MAGIC_ADDR",
                                self.cur_insn
                            )));
                        }
                    } else {
                        return Err(EmuError::Backend(format!(
                            "时间旅行切片重放提前返回到 RET_MAGIC_ADDR @ insn={} (target={clamped_end})",
                            self.cur_insn
                        )));
                    }
                }

                stopped_by_hook.store(false, Ordering::Relaxed);
                let res = {
                    let uc = self.emu.try_uc_mut().expect("Unicorn backend");
                    {
                        let d = uc.get_data_mut();
                        d.tt_stopped_at_pc = false;
                        d.tracer.clear_pending_fast_block();
                        d.tracer.mark_regs_dirty();
                        d.tracer.invalidate_insn_cache();
                    }
                    let r = uc.emu_start(pc, RET_MAGIC_ADDR, 0, 0);
                    let handle = uc.get_handle();
                    let d = uc.get_data_mut();
                    d.tt_stopped_at_pc = false;
                    let is_fault = r.is_err() && !stopped_by_hook.load(Ordering::Relaxed);
                    d.tracer.flush_pending_at_emu_exit(handle, is_fault);
                    d.tracer.mark_regs_dirty();
                    r
                };
                self.cur_insn = self.bus.cur_insn();
                if let Err(err) = res {
                    if !stopped_by_hook.load(Ordering::Relaxed) {
                        return Err(EmuError::Backend(format!(
                            "时间旅行切片重放异常 @ insn={} ([{clamped_start}, {clamped_end})): {err:?}",
                            self.cur_insn
                        )));
                    }
                }
                if stopped_by_hook.load(Ordering::Relaxed) || self.cur_insn >= clamped_end {
                    break;
                }
            }
            Ok(())
        })();

        // 6. 无条件卸载 stop_hook 与切片 Tracer，确保出错或正常结束均不泄漏 Hook、不污染 TimeTravelPlayer
        if let Some(uc) = self.emu.try_uc_mut() {
            let _ = uc.remove_hook(stop_hook);
            let d = uc.get_data_mut();
            d.tt_stopped_at_pc = false;
            d.tracer.mark_regs_dirty();
        }
        let detach_res = self.emu.detach_tracer();
        let finished_tracer =
            std::mem::replace(self.emu.tracer_mut(), BinaryTracer::new_in_memory(0));
        self.cur_insn = self.bus.cur_insn();

        loop_res?;
        detach_res?;
        Ok(finished_tracer)
    }

    /// 在 `[clamped_start, clamped_end)` 窗口上以每线程独立 `ThreadTracePool` 执行确定性切片追踪
    fn run_per_thread_trace_slice(
        &mut self,
        clamped_start: u64,
        clamped_end: u64,
        mode: ThreadTraceMode,
        opts: &TraceSliceOptions,
    ) -> EmuResult<(BTreeMap<u64, BinaryTracer>, Vec<ThreadTraceSummary>)> {
        self.seek_insn_internal(clamped_start, false)?;
        self.emu.detach_tracer()?;
        self.bus.clear_pending();

        if clamped_start == clamped_end {
            self.emu.enable_per_thread_tracer_with_active(
                mode,
                opts.level,
                opts.filter.clone().unwrap_or_default(),
                false,
            )?;
            self.emu.set_trace_simd(opts.trace_simd);
            let summaries = self.emu.flush_per_thread_tracers()?;
            let map = self.emu.take_per_thread_tracers();
            return Ok((map, summaries));
        }

        let bus_h = Arc::clone(&self.bus);
        let stopped_by_hook = Arc::new(AtomicBool::new(false));
        let stopped_h = Arc::clone(&stopped_by_hook);
        let stop_hook = {
            let uc = self.emu.try_uc_mut().ok_or_else(|| {
                EmuError::Backend("时间旅行切片追踪仅支持 Unicorn 后端".to_string())
            })?;
            uc.get_data_mut().tt_stopped_at_pc = false;
            uc.add_code_hook(0, u64::MAX, move |uc, addr, _size| {
                if addr == RET_MAGIC_ADDR {
                    return;
                }
                let cur = bus_h.cur_insn();
                if cur >= clamped_end {
                    stopped_h.store(true, Ordering::Relaxed);
                    uc.get_data_mut().tt_stopped_at_pc = true;
                    let _ = uc.emu_stop();
                    return;
                }
                bus_h.fetch_add_insn();
            })
            .map_err(|e| EmuError::Backend(format!("挂载切片停止 Hook 失败: {e:?}")))?
        };

        if let Err(err) = self.emu.move_builtin_code_hooks_to_tail() {
            if let Some(uc) = self.emu.try_uc_mut() {
                let _ = uc.remove_hook(stop_hook);
                uc.get_data_mut().tt_stopped_at_pc = false;
            }
            return Err(err);
        }

        if let Err(err) = self.emu.enable_per_thread_tracer_with_active(
            mode,
            opts.level,
            opts.filter.clone().unwrap_or_default(),
            true,
        ) {
            if let Some(uc) = self.emu.try_uc_mut() {
                let _ = uc.remove_hook(stop_hook);
                uc.get_data_mut().tt_stopped_at_pc = false;
            }
            return Err(err);
        }
        self.emu.set_trace_simd(opts.trace_simd);

        if let Some(uc) = self.emu.try_uc_mut() {
            flush_exec_vma_caches(uc);
        }

        let loop_res = (|| -> EmuResult<()> {
            while self.cur_insn < clamped_end {
                let mut pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
                if pc == RET_MAGIC_ADDR {
                    if let Some(cb_idx) = self.tape.call_boundary_keyframe_at(self.cur_insn) {
                        self.restore_keyframe(cb_idx)?;
                        pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
                        if pc == RET_MAGIC_ADDR {
                            return Err(EmuError::Backend(format!(
                                "时间旅行调用边界关键帧 #{cb_idx} (insn={}) 仍位于 RET_MAGIC_ADDR",
                                self.cur_insn
                            )));
                        }
                    } else {
                        return Err(EmuError::Backend(format!(
                            "时间旅行切片重放提前返回到 RET_MAGIC_ADDR @ insn={} (target={clamped_end})",
                            self.cur_insn
                        )));
                    }
                }

                stopped_by_hook.store(false, Ordering::Relaxed);
                let res = {
                    let uc = self.emu.try_uc_mut().expect("Unicorn backend");
                    {
                        let d = uc.get_data_mut();
                        d.tt_stopped_at_pc = false;
                        d.tracer.clear_pending_fast_block();
                        d.tracer.mark_regs_dirty();
                        d.invalidate_all_tracer_insn_caches();
                    }
                    let r = uc.emu_start(pc, RET_MAGIC_ADDR, 0, 0);
                    let handle = uc.get_handle();
                    let d = uc.get_data_mut();
                    d.tt_stopped_at_pc = false;
                    let is_fault = r.is_err() && !stopped_by_hook.load(Ordering::Relaxed);
                    d.tracer.flush_pending_at_emu_exit(handle, is_fault);
                    d.tracer.mark_regs_dirty();
                    r
                };
                self.cur_insn = self.bus.cur_insn();
                if let Err(err) = res {
                    if !stopped_by_hook.load(Ordering::Relaxed) {
                        return Err(EmuError::Backend(format!(
                            "时间旅行每线程切片重放异常 @ insn={} ([{clamped_start}, {clamped_end})): {err:?}",
                            self.cur_insn
                        )));
                    }
                }
                if stopped_by_hook.load(Ordering::Relaxed) || self.cur_insn >= clamped_end {
                    break;
                }
            }
            Ok(())
        })();

        if let Some(uc) = self.emu.try_uc_mut() {
            let _ = uc.remove_hook(stop_hook);
            let d = uc.get_data_mut();
            d.tt_stopped_at_pc = false;
            d.mark_all_tracers_regs_dirty();
        }
        let summaries = self.emu.flush_per_thread_tracers()?;
        let map = self.emu.take_per_thread_tracers();
        self.cur_insn = self.bus.cur_insn();

        loop_res?;
        Ok((map, summaries))
    }

    /// 按需在内存中提取 `[start_insn, end_insn)` 时间旅行窗口的精确指令/寄存器/访存 Trace
    ///
    /// - 区间自动夹紧到 `[self.start_insn(), self.total_insns()]`；要求 `start_insn <= end_insn`。
    /// - 自动通过 `seek_insn` 跳转至起点，仅对窗口内执行挂载 `BinaryTracer`，结束后无条件清理 Hook 与 Tracer。
    pub fn trace_slice_in_memory(
        &mut self,
        start_insn: u64,
        end_insn: u64,
        level: TraceLevel,
        filter: Option<TraceFilter>,
    ) -> EmuResult<BinaryTracer> {
        self.trace_slice_in_memory_with_options(
            start_insn,
            end_insn,
            &TraceSliceOptions {
                level,
                filter,
                trace_simd: false,
            },
        )
    }

    /// 按需在内存中提取 `[start_insn, end_insn)` 时间旅行窗口（支持 `trace_simd` 等完整选项）
    pub fn trace_slice_in_memory_with_options(
        &mut self,
        start_insn: u64,
        end_insn: u64,
        opts: &TraceSliceOptions,
    ) -> EmuResult<BinaryTracer> {
        let (clamped_start, clamped_end) = self.validate_and_clamp_slice(start_insn, end_insn)?;
        let slice_len = usize::try_from(clamped_end - clamped_start).map_err(|_| {
            EmuError::Backend(format!(
                "trace_slice 窗口过大超出内存寻址范围: [{clamped_start}, {clamped_end})"
            ))
        })?;
        // 为 Full / SIMD 模式及短切片 HLE memcpy / 多寄存器变更预留充足扩展流余量，防止截断
        let cap = if slice_len == 0 {
            0
        } else if opts.level == TraceLevel::Full || opts.trace_simd {
            slice_len.saturating_mul(2).saturating_add(4096)
        } else {
            slice_len.saturating_add(4096)
        };
        let mut tracer = BinaryTracer::new_in_memory_with_level(cap, opts.level);
        tracer.set_trace_simd(opts.trace_simd);
        if let Some(ref f) = opts.filter {
            *tracer.filter_mut() = f.clone();
        }
        self.run_trace_slice(clamped_start, clamped_end, tracer)
    }

    /// 按需将 `[start_insn, end_insn)` 时间旅行窗口的精确 Trace 零拷贝落盘到 `out_dir`
    ///
    /// 输出文件遵循标准命名约定（`slice_<start>_<end>.idx`，以及 `RegDelta`/`Full` 下的
    /// `slice_<start>_<end>.ext` 与伴生 `.modules`），可直接交由 `TraceReader::open` 离线分析。
    pub fn trace_slice_to_dir(
        &mut self,
        start_insn: u64,
        end_insn: u64,
        level: TraceLevel,
        filter: Option<TraceFilter>,
        out_dir: impl AsRef<Path>,
    ) -> EmuResult<TraceSliceSummary> {
        self.trace_slice_to_dir_with_options(
            start_insn,
            end_insn,
            &TraceSliceOptions {
                level,
                filter,
                trace_simd: false,
            },
            out_dir,
        )
    }

    /// 按需将 `[start_insn, end_insn)` 时间旅行窗口落盘到 `out_dir`（支持 `trace_simd` 等完整选项）
    pub fn trace_slice_to_dir_with_options(
        &mut self,
        start_insn: u64,
        end_insn: u64,
        opts: &TraceSliceOptions,
        out_dir: impl AsRef<Path>,
    ) -> EmuResult<TraceSliceSummary> {
        let (clamped_start, clamped_end) = self.validate_and_clamp_slice(start_insn, end_insn)?;
        let out_dir = out_dir.as_ref();
        std::fs::create_dir_all(out_dir)?;

        let slice_len = usize::try_from(clamped_end - clamped_start).map_err(|_| {
            EmuError::Backend(format!(
                "trace_slice 窗口过大超出内存映射范围: [{clamped_start}, {clamped_end})"
            ))
        })?;
        let idx_path = out_dir.join(format!("slice_{clamped_start}_{clamped_end}.idx"));
        let (mut tracer, ext_path) = match opts.level {
            TraceLevel::Fast => {
                let mut t = BinaryTracer::new_mmap(&idx_path, slice_len.max(1))?;
                t.set_level(TraceLevel::Fast);
                (t, None)
            }
            TraceLevel::RegDelta | TraceLevel::Full => {
                let ext_path = out_dir.join(format!("slice_{clamped_start}_{clamped_end}.ext"));
                let idx_cap = slice_len.max(1);
                let ext_cap = slice_len.saturating_mul(4).max(8192);
                let t = BinaryTracer::new_dual_mmap(&idx_path, &ext_path, idx_cap, ext_cap, opts.level)?;
                (t, Some(ext_path))
            }
        };
        tracer.set_trace_simd(opts.trace_simd);
        if let Some(ref f) = opts.filter {
            *tracer.filter_mut() = f.clone();
        }
        let finished = self.run_trace_slice(clamped_start, clamped_end, tracer)?;
        Ok(TraceSliceSummary {
            idx_path,
            ext_path,
            start_insn: clamped_start,
            end_insn: clamped_end,
            recorded_insns: finished.stats.recorded_insns,
            ext_records: finished.stats.recorded_ext,
        })
    }

    /// 按需在内存中以每线程独立 `ThreadTracePool` 提取 `[start_insn, end_insn)` 时间旅行窗口
    pub fn trace_slice_per_thread_in_memory(
        &mut self,
        start_insn: u64,
        end_insn: u64,
        opts: &TraceSliceOptions,
    ) -> EmuResult<BTreeMap<u64, BinaryTracer>> {
        let (clamped_start, clamped_end) = self.validate_and_clamp_slice(start_insn, end_insn)?;
        let slice_len = usize::try_from(clamped_end - clamped_start).map_err(|_| {
            EmuError::Backend(format!(
                "trace_slice 窗口过大超出内存寻址范围: [{clamped_start}, {clamped_end})"
            ))
        })?;
        let cap = if slice_len == 0 {
            0
        } else if opts.level == TraceLevel::Full || opts.trace_simd {
            slice_len.saturating_mul(2).saturating_add(4096)
        } else {
            slice_len.saturating_add(4096)
        };
        let (map, _) = self.run_per_thread_trace_slice(
            clamped_start,
            clamped_end,
            ThreadTraceMode::in_memory(cap),
            opts,
        )?;
        Ok(map)
    }

    /// 按需以每线程独立 `ThreadTracePool` 将 `[start_insn, end_insn)` 落盘到 `out_dir`
    /// （生成 `threads.json` + `tid_<tid>.idx`/`.ext` + 伴生 `.modules`）
    pub fn trace_slice_per_thread_to_dir(
        &mut self,
        start_insn: u64,
        end_insn: u64,
        opts: &TraceSliceOptions,
        out_dir: impl AsRef<Path>,
    ) -> EmuResult<PerThreadTraceSliceSummary> {
        let (clamped_start, clamped_end) = self.validate_and_clamp_slice(start_insn, end_insn)?;
        let out_dir = out_dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&out_dir)?;
        let slice_len = usize::try_from(clamped_end - clamped_start).map_err(|_| {
            EmuError::Backend(format!(
                "trace_slice 窗口过大超出内存映射范围: [{clamped_start}, {clamped_end})"
            ))
        })?;
        let cap = slice_len.saturating_add(4096).max(1);
        let (_, threads) = self.run_per_thread_trace_slice(
            clamped_start,
            clamped_end,
            ThreadTraceMode::directory_with_capacity(&out_dir, cap),
            opts,
        )?;
        Ok(PerThreadTraceSliceSummary {
            out_dir,
            start_insn: clamped_start,
            end_insn: clamped_end,
            threads,
        })
    }

    /// 瞬间定位到任意目标指令 `target_insn`（自动选取最佳关键帧/微快照/增量前向路径）
    pub fn seek_insn(&mut self, target_insn: u64) -> EmuResult<TimeTravelStop> {
        self.seek_insn_internal(target_insn, true)
    }

    fn seek_insn_internal(
        &mut self,
        target_insn: u64,
        capture_micro_anchors: bool,
    ) -> EmuResult<TimeTravelStop> {
        let clamped = target_insn.clamp(self.event_log.start_insn, self.event_log.end_insn);
        if !self.live_forked && clamped == self.cur_insn {
            let pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
            return Ok(TimeTravelStop::Step {
                insn: self.cur_insn,
                pc,
            });
        }

        let kf_idx = self.tape.nearest_keyframe_index(clamped);
        let kf_insn = self.tape.keyframe_insn(kf_idx).unwrap_or(0);

        // 判断是否可以直接从当前状态小幅前向重放
        let can_continue_from_cur = !self.live_forked && clamped > self.cur_insn && self.cur_insn >= kf_insn;

        if !can_continue_from_cur {
            // 若在微快照环中找到比关键帧更近的状态，优先用微快照 (<0.1ms!)
            let used_micro = if !self.live_forked && clamped > kf_insn {
                self.try_restore_micro_snapshot(clamped, kf_insn)?
            } else {
                false
            };
            if !used_micro {
                self.restore_keyframe(kf_idx)?;
            }
        }

        // 若目标距离当前大于 8 条指令且需要微快照，在末尾留下密集锚点，让接下来的连续 `rs` 几乎零延迟
        let anchors: Vec<u64> = if capture_micro_anchors && clamped.saturating_sub(self.cur_insn) > 8 {
            [64u64, 32, 16, 8, 4, 2]
                .iter()
                .filter_map(|&off| clamped.checked_sub(off))
                .filter(|&a| a > self.cur_insn)
                .collect()
        } else {
            Vec::new()
        };
        self.replay_forward_to(clamped, &anchors)?;

        let pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
        Ok(TimeTravelStop::Step {
            insn: self.cur_insn,
            pc,
        })
    }

    /// 跳转到命名书签
    pub fn seek_bookmark(&mut self, label: &str) -> EmuResult<TimeTravelStop> {
        let target = self
            .event_log
            .bookmarks
            .iter()
            .rev()
            .find(|(_, l)| l == label)
            .map(|(ins, _)| *ins)
            .ok_or_else(|| {
                EmuError::Backend(format!("时间轴中未找到书签 `{label}`"))
            })?;
        self.seek_insn(target)
    }

    /// 单步前向执行 `steps` 条指令（`steps == 0` 返回当前位置，不移动）
    pub fn step_forward(&mut self, steps: u64) -> EmuResult<TimeTravelStop> {
        if steps == 0 {
            return self.seek_insn(self.cur_insn);
        }
        if self.cur_insn >= self.event_log.end_insn {
            let pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
            return Ok(TimeTravelStop::LogEnd {
                insn: self.cur_insn,
                pc,
            });
        }
        let target = self.cur_insn.saturating_add(steps);
        if target >= self.event_log.end_insn {
            self.seek_insn(self.event_log.end_insn)?;
            let pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
            return Ok(TimeTravelStop::Step {
                insn: self.cur_insn,
                pc,
            });
        }
        self.seek_insn(target)
    }

    /// 单步回退 `steps` 条指令（对应 GDB `bs` / `rsi`；`steps == 0` 返回当前位置）
    pub fn step_backward(&mut self, steps: u64) -> EmuResult<TimeTravelStop> {
        if steps == 0 {
            return self.seek_insn(self.cur_insn);
        }
        if self.cur_insn <= self.event_log.start_insn {
            if self.live_forked {
                self.seek_insn(self.event_log.start_insn)?;
            }
            let pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
            return Ok(TimeTravelStop::LogBegin {
                insn: self.cur_insn,
                pc,
            });
        }
        let target = self
            .cur_insn
            .saturating_sub(steps)
            .max(self.event_log.start_insn);
        self.seek_insn(target)
    }

    /// 前向继续执行直到命中下一个断点、内存观察点或录制历史终点
    ///
    /// 符合 GDB RSP 正向语义：
    /// - 断点停在命中指令执行前（`insn`）；
    /// - 观察点停在命中指令执行后（`insn + 1`），此时新值已写入内存便于 GDB 对比 Old/New value。
    pub fn continue_forward(
        &mut self,
        breakpoints: &HashSet<u64>,
        watchpoints: &[Watchpoint],
    ) -> EmuResult<TimeTravelStop> {
        if self.live_forked {
            return Err(EmuError::Backend(
                "当前处于 Live Fork 模式，请先 seek/step_backward 回到录制轨道或使用实时继续"
                    .to_string(),
            ));
        }
        if self.cur_insn >= self.event_log.end_insn {
            let pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
            return Ok(TimeTravelStop::LogEnd {
                insn: self.cur_insn,
                pc,
            });
        }
        if breakpoints.is_empty() && watchpoints.is_empty() {
            self.seek_insn(self.event_log.end_insn)?;
            let pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
            return Ok(TimeTravelStop::LogEnd {
                insn: self.cur_insn,
                pc,
            });
        }
        let start_insn = self.cur_insn;
        let end_insn = self.event_log.end_insn;
        let hit = self.scan_window(start_insn, end_insn, breakpoints, watchpoints, true)?;
        match hit {
            Some(stop) => {
                match stop {
                    TimeTravelStop::Breakpoint { insn, .. } => {
                        self.seek_insn(insn)?;
                    }
                    TimeTravelStop::Watchpoint { insn, .. } => {
                        // 正向观察点停在执行完该访存指令后的边界（insn + 1），使 GDB 读内存立即看到新值
                        let post_insn = insn.saturating_add(1).min(end_insn);
                        self.seek_insn(post_insn)?;
                    }
                    _ => {}
                }
                Ok(stop)
            }
            None => {
                self.seek_insn(end_insn)?;
                let pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
                Ok(TimeTravelStop::LogEnd {
                    insn: self.cur_insn,
                    pc,
                })
            }
        }
    }

    /// 反向继续执行（对应 GDB `bc` / `rc`）：按关键帧窗口倒序扫描，精准停在 `< cur_insn` 的最后一次断点或观察点命中处
    pub fn continue_backward(
        &mut self,
        breakpoints: &HashSet<u64>,
        watchpoints: &[Watchpoint],
    ) -> EmuResult<TimeTravelStop> {
        if self.cur_insn <= self.event_log.start_insn {
            if self.live_forked {
                self.seek_insn(self.event_log.start_insn)?;
            }
            let pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
            return Ok(TimeTravelStop::LogBegin {
                insn: self.cur_insn,
                pc,
            });
        }
        if breakpoints.is_empty() && watchpoints.is_empty() {
            self.seek_insn(self.event_log.start_insn)?;
            let pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
            return Ok(TimeTravelStop::LogBegin {
                insn: self.cur_insn,
                pc,
            });
        }

        let mut window_end = self.cur_insn; // 搜索区间 [kf_insn, window_end)
        let mut kf_idx = self.tape.nearest_keyframe_index(window_end.saturating_sub(1));

        loop {
            let kf_insn = self.tape.keyframe_insn(kf_idx).unwrap_or(0);
            self.restore_keyframe(kf_idx)?;
            let last_hit = self.scan_window(kf_insn, window_end, breakpoints, watchpoints, false)?;
            if let Some(stop) = last_hit {
                let target_insn = match stop {
                    TimeTravelStop::Breakpoint { insn, .. }
                    | TimeTravelStop::Watchpoint { insn, .. } => insn,
                    _ => kf_insn,
                };
                self.seek_insn(target_insn)?;
                return Ok(stop);
            }
            if kf_idx == 0 || kf_insn <= self.event_log.start_insn {
                self.seek_insn(self.event_log.start_insn)?;
                let pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
                return Ok(TimeTravelStop::LogBegin {
                    insn: self.cur_insn,
                    pc,
                });
            }
            window_end = kf_insn;
            kf_idx -= 1;
        }
    }

    /// 在当前状态（要求 `self.cur_insn == win_start`）上扫描 `[win_start, win_end)` 区间内的断点/观察点命中。
    /// - `stop_at_first = true`（前向 `continue`）：跳过 `win_start` 自身断点（不跳过观察点），命中观察点后待该指令执行完在下一条指令边界停下；
    /// - `stop_at_first = false`（反向 `continue`）：扫完整段区间并保留最后一次命中（`insn < win_end`）。
    fn scan_window(
        &mut self,
        win_start: u64,
        win_end: u64,
        breakpoints: &HashSet<u64>,
        watchpoints: &[Watchpoint],
        stop_at_first: bool,
    ) -> EmuResult<Option<TimeTravelStop>> {
        if win_end <= win_start {
            return Ok(None);
        }
        let hit_slot: Arc<Mutex<Option<TimeTravelStop>>> = Arc::new(Mutex::new(None));
        let hit_found = Arc::new(AtomicBool::new(false));
        let stop_before_next_insn = Arc::new(AtomicBool::new(false));

        while self.cur_insn < win_end {
            if stop_at_first && hit_found.load(Ordering::Relaxed) {
                break;
            }
            let mut pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
            if pc == RET_MAGIC_ADDR {
                if let Some(cb_idx) = self.tape.call_boundary_keyframe_at(self.cur_insn) {
                    self.restore_keyframe(cb_idx)?;
                    pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
                    if pc == RET_MAGIC_ADDR {
                        break;
                    }
                } else {
                    break;
                }
            }

            let bus_h = Arc::clone(&self.bus);
            let bps = breakpoints.clone();
            let wps = watchpoints.to_vec();
            let hit_code = Arc::clone(&hit_slot);
            let hit_mem = Arc::clone(&hit_slot);
            let found_code = Arc::clone(&hit_found);
            let found_mem = Arc::clone(&hit_found);
            let stop_next_code = Arc::clone(&stop_before_next_insn);
            let stop_next_mem = Arc::clone(&stop_before_next_insn);
            let stopped_by_hook = Arc::new(AtomicBool::new(false));
            let stopped_code = Arc::clone(&stopped_by_hook);
            let cur_pc_slot = Arc::new(AtomicU64::new(0));
            let cur_pc_code = Arc::clone(&cur_pc_slot);
            let cur_pc_mem = Arc::clone(&cur_pc_slot);

            let (code_hook, mem_hook) = {
                let uc = self.emu.try_uc_mut().ok_or_else(|| {
                    EmuError::Backend("时间旅行扫描仅支持 Unicorn 后端".to_string())
                })?;
                uc.get_data_mut().tt_stopped_at_pc = false;

                let code_hook = uc
                    .add_code_hook(0, u64::MAX, move |uc, addr, _size| {
                        if addr == RET_MAGIC_ADDR {
                            return;
                        }
                        if stop_at_first && stop_next_code.load(Ordering::Relaxed) {
                            stopped_code.store(true, Ordering::Relaxed);
                            uc.get_data_mut().tt_stopped_at_pc = true;
                            let _ = uc.emu_stop();
                            return;
                        }
                        let cur = bus_h.cur_insn();
                        if cur >= win_end {
                            stopped_code.store(true, Ordering::Relaxed);
                            uc.get_data_mut().tt_stopped_at_pc = true;
                            let _ = uc.emu_stop();
                            return;
                        }
                        cur_pc_code.store(addr, Ordering::Relaxed);
                        let skip_start_bp = stop_at_first && cur == win_start;
                        if !skip_start_bp && bps.contains(&addr) {
                            if !stop_at_first || !found_code.swap(true, Ordering::Relaxed) {
                                if let Ok(mut g) = hit_code.lock() {
                                    *g = Some(TimeTravelStop::Breakpoint { insn: cur, pc: addr });
                                }
                            }
                            if stop_at_first {
                                stopped_code.store(true, Ordering::Relaxed);
                                uc.get_data_mut().tt_stopped_at_pc = true;
                                let _ = uc.emu_stop();
                                return;
                            }
                        }
                        bus_h.fetch_add_insn();
                    })
                    .map_err(|e| EmuError::Backend(format!("挂载窗口扫描 code_hook 失败: {e:?}")))?;

                let mem_hook = if !wps.is_empty() {
                    let bus_m = Arc::clone(&self.bus);
                    match uc.add_mem_hook(
                        unicorn_engine::unicorn_const::HookType::MEM_READ
                            | unicorn_engine::unicorn_const::HookType::MEM_WRITE,
                        0,
                        u64::MAX,
                        move |_uc, mem_type, access_addr, size, value| {
                            let is_write = matches!(mem_type, MemType::WRITE);
                            // cur_insn 已在 code_hook 中 +1，因此当前正在执行的指令索引是 cur_insn - 1
                            let insn = bus_m.cur_insn().saturating_sub(1);
                            if insn >= win_end {
                                return true;
                            }
                            for wp in &wps {
                                if wp.matches(access_addr, size, is_write) {
                                    if stop_at_first && found_mem.swap(true, Ordering::Relaxed) {
                                        return true;
                                    }
                                    let pc = cur_pc_mem.load(Ordering::Relaxed);
                                    // 上报给 GDB 的地址必须落在 [wp.addr, wp.addr + wp.len) 内
                                    let reported_addr = access_addr.max(wp.addr);
                                    if let Ok(mut g) = hit_mem.lock() {
                                        *g = Some(TimeTravelStop::Watchpoint {
                                            insn,
                                            pc,
                                            addr: reported_addr,
                                            access_addr,
                                            size,
                                            kind: wp.kind,
                                            is_write,
                                            value,
                                        });
                                    }
                                    if stop_at_first {
                                        // 不在 mem_hook 中途强停（避免撕裂 stp/ldp/post-index），在下一条指令边界停下
                                        stop_next_mem.store(true, Ordering::Relaxed);
                                    }
                                    break;
                                }
                            }
                            true
                        },
                    ) {
                        Ok(h) => Some(h),
                        Err(e) => {
                            let _ = uc.remove_hook(code_hook);
                            return Err(EmuError::Backend(format!(
                                "挂载观察点 mem_hook 失败: {e:?}"
                            )));
                        }
                    }
                } else {
                    None
                };
                (code_hook, mem_hook)
            };

            // 保证扫描 code_hook 严格先于 HLE/JNI 跳板 Hook 执行
            if let Err(err) = self.emu.move_builtin_code_hooks_to_tail() {
                if let Some(uc) = self.emu.try_uc_mut() {
                    let _ = uc.remove_hook(code_hook);
                    if let Some(mh) = mem_hook {
                        let _ = uc.remove_hook(mh);
                    }
                }
                return Err(err);
            }

            let res = {
                let uc = self.emu.try_uc_mut().expect("Unicorn backend");
                {
                    let tracer = &mut uc.get_data_mut().tracer;
                    tracer.clear_pending_fast_block();
                    tracer.mark_regs_dirty();
                    tracer.invalidate_insn_cache();
                }
                let r = uc.emu_start(pc, RET_MAGIC_ADDR, 0, 0);
                let handle = uc.get_handle();
                let _ = uc.remove_hook(code_hook);
                if let Some(mh) = mem_hook {
                    let _ = uc.remove_hook(mh);
                }
                let d = uc.get_data_mut();
                d.tt_stopped_at_pc = false;
                let is_fault = r.is_err() && !stopped_by_hook.load(Ordering::Relaxed);
                d.tracer.flush_pending_at_emu_exit(handle, is_fault);
                d.tracer.mark_regs_dirty();
                r
            };
            self.cur_insn = self.bus.cur_insn();
            if let Err(err) = res {
                if !stopped_by_hook.load(Ordering::Relaxed) {
                    return Err(EmuError::Backend(format!(
                        "时间旅行窗口扫描异常 @ insn={} ([{win_start}, {win_end})): {err:?}",
                        self.cur_insn
                    )));
                }
            }
            if stopped_by_hook.load(Ordering::Relaxed)
                || (stop_at_first && hit_found.load(Ordering::Relaxed))
                || self.cur_insn >= win_end
            {
                break;
            }
        }
        let res = hit_slot.lock().ok().and_then(|g| g.clone());
        Ok(res)
    }

    /// 便捷反向污点溯源：从当前指令向回查找最近一次写/读 `[addr, addr+len)` 的指令并自动跳转过去；
    /// 若未命中则保持原 `cur_insn` 不变（不静默跳回 0）。
    pub fn find_prev_mem_access(
        &mut self,
        addr: u64,
        len: u64,
        kind: WatchKind,
    ) -> EmuResult<Option<WatchHit>> {
        let orig_insn = self.cur_insn;
        let wp = [Watchpoint { addr, len, kind }];
        let empty = HashSet::new();
        match self.continue_backward(&empty, &wp)? {
            TimeTravelStop::Watchpoint {
                insn,
                pc,
                access_addr,
                size,
                kind,
                is_write,
                value,
                ..
            } => Ok(Some(WatchHit {
                insn,
                pc,
                addr: access_addr,
                size,
                kind,
                is_write,
                value,
            })),
            _ => {
                self.seek_insn(orig_insn)?;
                Ok(None)
            }
        }
    }

    /// 便捷前向查找下一次写/读 `[addr, addr+len)` 的指令并自动跳转至该指令执行前（与 `find_prev_mem_access` 对称）；
    /// 若未命中则保持原 `cur_insn` 不变。
    pub fn find_next_mem_access(
        &mut self,
        addr: u64,
        len: u64,
        kind: WatchKind,
    ) -> EmuResult<Option<WatchHit>> {
        let orig_insn = self.cur_insn;
        let end_insn = self.event_log.end_insn;
        if orig_insn >= end_insn {
            return Ok(None);
        }
        let scan_start = orig_insn.saturating_add(1);
        if scan_start >= end_insn {
            return Ok(None);
        }
        self.seek_insn(scan_start)?;
        let wp = [Watchpoint { addr, len, kind }];
        let empty = HashSet::new();
        // scan_window 在 stop_at_first=true 时不会跳过 win_start 的观察点，故严格覆盖 [orig_insn+1, end_insn)
        let hit = self.scan_window(scan_start, end_insn, &empty, &wp, true)?;
        match hit {
            Some(TimeTravelStop::Watchpoint {
                insn,
                pc,
                access_addr,
                size,
                kind,
                is_write,
                value,
                ..
            }) => {
                self.seek_insn(insn)?;
                Ok(Some(WatchHit {
                    insn,
                    pc,
                    addr: access_addr,
                    size,
                    kind,
                    is_write,
                    value,
                }))
            }
            _ => {
                self.seek_insn(orig_insn)?;
                Ok(None)
            }
        }
    }

    /// 确定性逐位自检：从关键帧 `0` 全程前向重放经过每个关键帧 `K_i`，逐寄存器（含 NEON `Q0..Q31`/`FPCR`/`FPSR`）校验与录制快照 100% bit-exact 一致
    pub fn verify_determinism(&mut self) -> EmuResult<usize> {
        let kf_count = self.tape.len();
        if kf_count <= 1 {
            return Ok(kf_count);
        }
        self.restore_keyframe(0)?;
        for kf_idx in 1..kf_count {
            let expected_state = self.get_keyframe_state(kf_idx)?;
            let target_insn = self.tape.keyframe_insn(kf_idx).unwrap_or(0);
            self.run_replay_until(target_insn)?;
            if self.cur_insn != target_insn {
                return Err(EmuError::Backend(format!(
                    "时间旅行确定性校验指令数漂移 @ keyframe #{kf_idx}: actual={} expected={target_insn}",
                    self.cur_insn
                )));
            }
            // 多调用边界关键帧的 PC/X0..X7 由宿主 `prepare_call` 注入，校验完前序指令数后直接切换进入下一调用
            if self
                .tape
                .keyframe_label(kf_idx)
                .is_some_and(|l| l.starts_with("call_boundary_"))
            {
                self.restore_keyframe(kf_idx)?;
                continue;
            }
            let actual = capture_generic_context(self.emu.cpu())?;
            let exp = &expected_state.regs;
            if actual.pc != exp.pc
                || actual.sp != exp.sp
                || actual.x != exp.x
                || (actual.pstate & 0xF000_0000) != (exp.pstate & 0xF000_0000)
                || actual.tpidr_el0 != exp.tpidr_el0
                || actual.q != exp.q
                || actual.fpcr != exp.fpcr
                || actual.fpsr != exp.fpsr
            {
                return Err(EmuError::Backend(format!(
                    "时间旅行确定性校验漂移 @ keyframe #{kf_idx} (insn={target_insn}): \
                     PC actual=0x{:x} expected=0x{:x}, SP actual=0x{:x} expected=0x{:x}",
                    actual.pc, exp.pc, actual.sp, exp.sp
                )));
            }
        }
        Ok(kf_count)
    }

    /// 格式化当前 PC 附近的模块+偏移与寄存器摘要（供 MCP / GDB monitor / Web UI 使用）
    pub fn describe_location(&self, pc: u64) -> String {
        for m in self.emu.linker().all_modules() {
            if pc >= m.base_addr && pc < m.base_addr.saturating_add(m.image_size) {
                return format!("{}+0x{:x}", m.name, pc - m.base_addr);
            }
        }
        format!("0x{pc:016x}")
    }

    /// 按固定顺序读取全部 31 个 GPR + SP + PC + NZCV + TPIDR_EL0（供 JS / MCP / Web UI 确定性输出）
    pub fn snapshot_regs_ordered(&self) -> EmuResult<Vec<(String, u64)>> {
        let g = capture_generic_context(self.emu.cpu())?;
        let mut out = Vec::with_capacity(35);
        for (i, &val) in g.x.iter().enumerate() {
            out.push((format!("x{i}"), val));
        }
        out.push(("sp".to_string(), g.sp));
        out.push(("pc".to_string(), g.pc));
        out.push(("nzcv".to_string(), g.pstate));
        out.push(("tpidr_el0".to_string(), g.tpidr_el0));
        Ok(out)
    }

    /// 读取当前所有 31 个 GPR + SP + PC + NZCV + TPIDR_EL0 有序映射
    pub fn snapshot_regs_map(&self) -> EmuResult<BTreeMap<String, u64>> {
        Ok(self.snapshot_regs_ordered()?.into_iter().collect())
    }
}
