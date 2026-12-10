use std::path::PathBuf;

use unicorn_engine::unicorn_const::Prot;
use unicorn_engine::Unicorn;

use crate::emulator::EmuState;
use crate::jni::env::{JNI_TRAMPOLINE_BASE, JNI_TRAMPOLINE_SIZE};
use crate::loader::trampoline::{TRAMPOLINE_BASE, TRAMPOLINE_SIZE};
use crate::tracer::{ThreadTraceSummary, TraceFilter, TraceLevel};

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
pub(super) const BLOCK_HOOK_MAX_TB_INSNS: u64 = 512;

/// 判断 `addr` 是否为单指令 HLE / JNI 跳板槽位（排除 `TRAMPOLINE_BASE` 区域内的多指令桩代码，如 `pthread_once` 桩）
#[inline(always)]
pub(super) fn is_single_insn_trampoline_slot(uc: &Unicorn<'_, EmuState>, addr: u64) -> bool {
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
pub(super) fn flush_exec_vma_caches(uc: &mut Unicorn<'_, EmuState>) {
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
