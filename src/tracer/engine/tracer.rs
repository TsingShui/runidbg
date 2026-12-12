use std::ffi::c_void;
use std::fs::OpenOptions;
use std::mem::size_of;
use std::path::Path;
use std::ptr;

use unicorn_engine::hook::sys::{uc_engine, uc_error, uc_mem_read, uc_reg_read, uc_reg_read_batch};
use unicorn_engine::RegisterARM64;

use crate::error::EmuResult;
use crate::tracer::analysis::{write_modules_sidecar, TraceModuleInfo};
use crate::tracer::archive::{TraceArchive, TraceArchiveInfo, TraceArchivePackOptions};
use crate::tracer::record::{
    decode_trace_record, format_ext_record, ExtKind, ExtRecord, HleOpEvent, TraceFilter,
    TraceLevel, TraceRecord, TraceStats, EXT_MEM_FLAG_FROM_HLE,
};

use super::arm64_write_mask::{decode_arm64_write_masks, is_cache_sync_insn, MemCheckMode};
use super::fast_cache::{
    clamp_block_to_single_range, push_fast_records_bulk, FastBlockEntry, FastRangeSet,
    InsnCacheEntry, SharedCodeCacheHandle, FAST_BLOCK_CACHE_MASK, FAST_BLOCK_FLAG_CACHE_SYNC,
    FAST_BLOCK_FLAG_FAST_COMMIT, FAST_BLOCK_FLAG_WHOLE_ACCEPTED, FAST_BLOCK_LEN_MASK,
    FULL_REG_MASK, INSN_CACHE_MASK, INSN_FLAG_WRITES_NZCV, MAX_FAST_OPCODE_SLAB,
};
use super::sink_switch::{checked_mmap_bytes, create_mmap_file, ExtSink, TraceSink, TraceSwitch};
use super::MAX_HLE_MEM_WRITE_PAYLOAD_BYTES;

/// 追踪的 32 个核心 64 位寄存器 Unicorn 原始 ID：X0..=X30 + SP
/// 供零分配直接 FFI `uc_reg_read` / `uc_reg_read_batch` 使用
const TRACKED_REG_IDS: [i32; 32] = [
    RegisterARM64::X0 as i32,
    RegisterARM64::X1 as i32,
    RegisterARM64::X2 as i32,
    RegisterARM64::X3 as i32,
    RegisterARM64::X4 as i32,
    RegisterARM64::X5 as i32,
    RegisterARM64::X6 as i32,
    RegisterARM64::X7 as i32,
    RegisterARM64::X8 as i32,
    RegisterARM64::X9 as i32,
    RegisterARM64::X10 as i32,
    RegisterARM64::X11 as i32,
    RegisterARM64::X12 as i32,
    RegisterARM64::X13 as i32,
    RegisterARM64::X14 as i32,
    RegisterARM64::X15 as i32,
    RegisterARM64::X16 as i32,
    RegisterARM64::X17 as i32,
    RegisterARM64::X18 as i32,
    RegisterARM64::X19 as i32,
    RegisterARM64::X20 as i32,
    RegisterARM64::X21 as i32,
    RegisterARM64::X22 as i32,
    RegisterARM64::X23 as i32,
    RegisterARM64::X24 as i32,
    RegisterARM64::X25 as i32,
    RegisterARM64::X26 as i32,
    RegisterARM64::X27 as i32,
    RegisterARM64::X28 as i32,
    RegisterARM64::X29 as i32,
    RegisterARM64::X30 as i32,
    RegisterARM64::SP as i32,
];

const PC_REG_ID: i32 = RegisterARM64::PC as i32;
const NZCV_REG_ID: i32 = RegisterARM64::NZCV as i32;

/// 追踪的 32 个 128-bit NEON/SIMD 寄存器 Unicorn 原始 ID：Q0..=Q31
const TRACKED_SIMD_REG_IDS: [i32; 32] = [
    RegisterARM64::Q0 as i32,
    RegisterARM64::Q1 as i32,
    RegisterARM64::Q2 as i32,
    RegisterARM64::Q3 as i32,
    RegisterARM64::Q4 as i32,
    RegisterARM64::Q5 as i32,
    RegisterARM64::Q6 as i32,
    RegisterARM64::Q7 as i32,
    RegisterARM64::Q8 as i32,
    RegisterARM64::Q9 as i32,
    RegisterARM64::Q10 as i32,
    RegisterARM64::Q11 as i32,
    RegisterARM64::Q12 as i32,
    RegisterARM64::Q13 as i32,
    RegisterARM64::Q14 as i32,
    RegisterARM64::Q15 as i32,
    RegisterARM64::Q16 as i32,
    RegisterARM64::Q17 as i32,
    RegisterARM64::Q18 as i32,
    RegisterARM64::Q19 as i32,
    RegisterARM64::Q20 as i32,
    RegisterARM64::Q21 as i32,
    RegisterARM64::Q22 as i32,
    RegisterARM64::Q23 as i32,
    RegisterARM64::Q24 as i32,
    RegisterARM64::Q25 as i32,
    RegisterARM64::Q26 as i32,
    RegisterARM64::Q27 as i32,
    RegisterARM64::Q28 as i32,
    RegisterARM64::Q29 as i32,
    RegisterARM64::Q30 as i32,
    RegisterARM64::Q31 as i32,
];

#[inline(always)]
unsafe fn uc_read_all_32_regs(handle: *mut uc_engine, out: &mut [u64; 32]) {
    let mut ptrs = [ptr::null_mut::<c_void>(); 32];
    let base = out.as_mut_ptr();
    let mut i = 0usize;
    while i < 32 {
        *ptrs.get_unchecked_mut(i) = base.add(i).cast::<c_void>();
        i += 1;
    }
    let _ = uc_reg_read_batch(handle, TRACKED_REG_IDS.as_ptr(), ptrs.as_mut_ptr(), 32);
}

#[inline(always)]
unsafe fn uc_read_one_reg(handle: *mut uc_engine, reg_idx: usize) -> u64 {
    let mut val = 0u64;
    let _ = uc_reg_read(
        handle,
        *TRACKED_REG_IDS.get_unchecked(reg_idx),
        (&raw mut val).cast::<c_void>(),
    );
    val
}

#[inline(always)]
unsafe fn uc_read_masked_small(
    handle: *mut uc_engine,
    mut mask: u32,
    vals_out: &mut [u64; 4],
    idxs_out: &mut [u8; 4],
) -> usize {
    let mut reg_ids = [0i32; 4];
    let mut ptrs = [ptr::null_mut::<c_void>(); 4];
    let base = vals_out.as_mut_ptr();
    let mut count = 0usize;
    while mask != 0 {
        let r = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        *idxs_out.get_unchecked_mut(count) = r as u8;
        *reg_ids.get_unchecked_mut(count) = *TRACKED_REG_IDS.get_unchecked(r);
        *ptrs.get_unchecked_mut(count) = base.add(count).cast::<c_void>();
        count += 1;
    }
    let _ = uc_reg_read_batch(handle, reg_ids.as_ptr(), ptrs.as_mut_ptr(), count as i32);
    count
}

#[inline(always)]
pub(super) unsafe fn uc_read_pc(handle: *mut uc_engine) -> u64 {
    let mut pc = 0u64;
    let _ = uc_reg_read(handle, PC_REG_ID, (&raw mut pc).cast::<c_void>());
    pc
}

#[inline(always)]
unsafe fn uc_read_nzcv(handle: *mut uc_engine) -> u32 {
    let mut nzcv = 0u64;
    let _ = uc_reg_read(handle, NZCV_REG_ID, (&raw mut nzcv).cast::<c_void>());
    (nzcv & 0xF000_0000) as u32
}

/// 16 字节对齐栈缓冲，供 Unicorn 128-bit `Q0..=Q31` FFI 读写，避免 1 字节对齐 `[u8; 16]` 引发未对齐访问 UB
#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
struct AlignedQ([u64; 2]);

impl AlignedQ {
    #[inline(always)]
    const fn to_u128(self) -> u128 {
        (self.0[0] as u128) | ((self.0[1] as u128) << 64)
    }
}

#[inline(always)]
unsafe fn uc_read_all_32_simd(handle: *mut uc_engine, out: &mut [AlignedQ; 32]) {
    let mut ptrs = [ptr::null_mut::<c_void>(); 32];
    let base = out.as_mut_ptr();
    let mut i = 0usize;
    while i < 32 {
        *ptrs.get_unchecked_mut(i) = base.add(i).cast::<c_void>();
        i += 1;
    }
    let _ = uc_reg_read_batch(handle, TRACKED_SIMD_REG_IDS.as_ptr(), ptrs.as_mut_ptr(), 32);
}

#[inline(always)]
unsafe fn uc_read_one_simd(handle: *mut uc_engine, reg_idx: usize) -> u128 {
    let mut buf = AlignedQ::default();
    let _ = uc_reg_read(
        handle,
        *TRACKED_SIMD_REG_IDS.get_unchecked(reg_idx),
        (&raw mut buf).cast::<c_void>(),
    );
    buf.to_u128()
}

#[inline(always)]
unsafe fn uc_read_masked_simd_small(
    handle: *mut uc_engine,
    mut mask: u32,
    vals_out: &mut [AlignedQ; 4],
    idxs_out: &mut [u8; 4],
) -> usize {
    let mut reg_ids = [0i32; 4];
    let mut ptrs = [ptr::null_mut::<c_void>(); 4];
    let base = vals_out.as_mut_ptr();
    let mut count = 0usize;
    while mask != 0 {
        let r = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        *idxs_out.get_unchecked_mut(count) = r as u8;
        *reg_ids.get_unchecked_mut(count) = *TRACKED_SIMD_REG_IDS.get_unchecked(r);
        *ptrs.get_unchecked_mut(count) = base.add(count).cast::<c_void>();
        count += 1;
    }
    let _ = uc_reg_read_batch(handle, reg_ids.as_ptr(), ptrs.as_mut_ptr(), count as i32);
    count
}

#[inline(always)]
unsafe fn uc_read_insn_u32(handle: *mut uc_engine, addr: u64) -> Option<u32> {
    let mut buf = [0u8; 4];
    let err = uc_mem_read(handle, addr, buf.as_mut_ptr().cast::<c_void>(), 4);
    if err == uc_error::OK {
        Some(u32::from_le_bytes(buf))
    } else {
        None
    }
}

/// 高性能分层双流二进制 Trace 引擎
pub struct BinaryTracer {
    sink: TraceSink,
    ext_sink: ExtSink,
    pub(super) level: TraceLevel,
    filter: TraceFilter,
    /// 无锁录制启停开关（支持在原生/JNI Hook 回调或跨线程中安全暂停/恢复）
    pub(super) switch: TraceSwitch,
    /// 上一次 `record_step` 观察到的恢复代际号（用于检测跨暂停恢复并重置寄存器基线）
    pub(super) last_active_epoch: u64,
    /// 上一条指令执行前的寄存器快照，用于 O(1) 计算增量变化
    prev_regs: [u64; 32],
    /// 是否已完成首次快照初始化
    initialized: bool,
    /// 是否在首条指令 (`seq == 0`) 主动记录入口参数寄存器 (`X0..X7` + `SP`)，供进程内 Hook 场景直接支持反编译位精确自校验
    record_entry_regs: bool,
    /// 最近一条已记录指令的 `seq_low32` 与 `pc`（供内存 R/W Hook 关联）
    last_seq_low32: u32,
    pub(super) last_pc: u64,
    /// 防止 `finalize()` 与 `Drop` 重复输出截断告警
    truncation_warned: bool,
    /// 已加载模块基址表（落盘 `.idx` 时写出同级 `.modules`，直出 `.rtrace` 时自动嵌入 `meta`）
    modules: Vec<TraceModuleInfo>,
    /// 零锁共享指令与基本块解码缓存句柄（单 Tracer 私有，每线程 `ThreadTracePool` 共享）
    code_cache: SharedCodeCacheHandle,
    /// 外部事件（HLE / JNI / Syscall / 用户 Hook / 线程切换 / 恢复录制）可能改写 GPR 时置位，强制下次全量 32-reg 批量采样
    regs_dirty: bool,
    /// 上一条已记录指令的保守 GPR 写掩码
    prev_write_mask: u32,
    /// 是否启用可选 NEON/SIMD (`Q0..=Q31`) 与 `NZCV` 标志位追踪（默认 `false`，关闭时零 FFI 零开销）
    trace_simd: bool,
    /// 懒分配的 32 个 128-bit NEON/SIMD 寄存器快照（仅在 `trace_simd == true` 时分配）
    prev_simd: Option<Box<[u128; 32]>>,
    /// 上一次采样到的 `PSTATE.NZCV` 值（仅保留高 4 位 `& 0xF000_0000`）
    prev_nzcv: u32,
    /// SIMD/NZCV 快照基线是否已初始化
    simd_initialized: bool,
    /// 外部事件或不连续跳转发生时置位，强制下次采样全量 32-Q + NZCV
    simd_dirty: bool,
    /// 上一条已记录指令的保守 SIMD 写掩码
    prev_simd_write_mask: u32,
    /// 上一条已记录指令是否可能写入 NZCV
    prev_writes_nzcv: bool,
    /// 上一条已记录指令的合法后继 PC（最多 2 个：顺序后继与条件分支目标）；若当前 PC 均不匹配则触发全量 32-reg 批量采样
    expected_next_pc0: u64,
    expected_next_pc1: u64,
    /// `TraceLevel::Full` 内存回调的 PC 快速判定模式
    pub(super) last_pc_mem_mode: MemCheckMode,
    /// 当前挂载在 Unicorn 上的 `UC_HOOK_CODE` / `UC_HOOK_BLOCK` 精确追踪闭区间 `[begin, end]` 列表（空表示覆盖全地址空间）
    hook_ranges: Vec<(u64, u64)>,
    /// `TraceLevel::Fast` 挂起待提交基本块（`len_and_flags == 0` 表示空）
    pending_fast_block: FastBlockEntry,
    /// 若外部块钩子在 `UC_HOOK_BLOCK` 链中改写 `PC` 中止当前未执行 TB 并触发重译（且 `Fast` 钩子排在其后），
    /// 跳过本轮将 `addr` 入队，避免重译后双重提交该未执行 TB（`u64::MAX` 表示无）
    skip_queue_once_pc: u64,
    /// 预计算的 `filter ∩ hook_ranges` 快速区间集
    fast_range_set: FastRangeSet,
    /// `fast_range_set` 对应的 `TraceFilter::generation`
    fast_range_filter_gen: u64,
    pub stats: TraceStats,
}

impl BinaryTracer {
    /// 创建纯内存预分配模式的 Tracer（默认 `RegDelta` 级别）
    pub fn new_in_memory(capacity: usize) -> Self {
        Self::new_in_memory_with_level(capacity, TraceLevel::RegDelta)
    }

    /// 创建指定分层级别的纯内存预分配 Tracer（`Full`/`RegDelta` 自动预分配扩展流缓冲）
    pub fn new_in_memory_with_level(capacity: usize, level: TraceLevel) -> Self {
        let ext_sink = match level {
            TraceLevel::Fast => ExtSink::Disabled,
            TraceLevel::RegDelta | TraceLevel::Full => {
                ExtSink::Memory(Vec::with_capacity(capacity.saturating_mul(2)))
            }
        };
        Self {
            sink: TraceSink::Memory(Vec::with_capacity(capacity)),
            ext_sink,
            level,
            filter: TraceFilter::new(),
            switch: TraceSwitch::new(false),
            last_active_epoch: 0,
            prev_regs: [0u64; 32],
            initialized: false,
            record_entry_regs: false,
            last_seq_low32: 0,
            last_pc: 0,
            truncation_warned: false,
            modules: Vec::new(),
            code_cache: SharedCodeCacheHandle::new(),
            regs_dirty: true,
            prev_write_mask: FULL_REG_MASK,
            trace_simd: false,
            prev_simd: None,
            prev_nzcv: 0,
            simd_initialized: false,
            simd_dirty: true,
            prev_simd_write_mask: FULL_REG_MASK,
            prev_writes_nzcv: true,
            expected_next_pc0: u64::MAX,
            expected_next_pc1: u64::MAX,
            last_pc_mem_mode: MemCheckMode::CheckPc,
            hook_ranges: Vec::new(),
            pending_fast_block: FastBlockEntry::EMPTY,
            skip_queue_once_pc: u64::MAX,
            fast_range_set: FastRangeSet::All,
            fast_range_filter_gen: 0,
            stats: TraceStats::default(),
        }
    }

    /// 创建基于 `memmap2` 的单流零拷贝落盘 Tracer（`trace.idx`）
    pub fn new_mmap(path: impl AsRef<Path>, max_records: usize) -> EmuResult<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let total_bytes = checked_mmap_bytes(max_records, size_of::<TraceRecord>())?;
        let mmap = create_mmap_file(&path_buf, total_bytes)?;
        Ok(Self {
            sink: TraceSink::Mmap {
                path: path_buf,
                mmap,
                max_records,
                written: 0,
            },
            ext_sink: ExtSink::Disabled,
            level: TraceLevel::RegDelta,
            filter: TraceFilter::new(),
            switch: TraceSwitch::new(false),
            last_active_epoch: 0,
            prev_regs: [0u64; 32],
            initialized: false,
            record_entry_regs: false,
            last_seq_low32: 0,
            last_pc: 0,
            truncation_warned: false,
            modules: Vec::new(),
            code_cache: SharedCodeCacheHandle::new(),
            regs_dirty: true,
            prev_write_mask: FULL_REG_MASK,
            trace_simd: false,
            prev_simd: None,
            prev_nzcv: 0,
            simd_initialized: false,
            simd_dirty: true,
            prev_simd_write_mask: FULL_REG_MASK,
            prev_writes_nzcv: true,
            expected_next_pc0: u64::MAX,
            expected_next_pc1: u64::MAX,
            last_pc_mem_mode: MemCheckMode::CheckPc,
            hook_ranges: Vec::new(),
            pending_fast_block: FastBlockEntry::EMPTY,
            skip_queue_once_pc: u64::MAX,
            fast_range_set: FastRangeSet::All,
            fast_range_filter_gen: 0,
            stats: TraceStats::default(),
        })
    }

    /// 创建双流零拷贝落盘 Tracer（`trace.idx` + `trace.ext`）
    pub fn new_dual_mmap(
        idx_path: impl AsRef<Path>,
        ext_path: impl AsRef<Path>,
        max_idx_records: usize,
        max_ext_records: usize,
        level: TraceLevel,
    ) -> EmuResult<Self> {
        let idx_buf = idx_path.as_ref().to_path_buf();
        let ext_buf = ext_path.as_ref().to_path_buf();
        let idx_bytes = checked_mmap_bytes(max_idx_records, size_of::<TraceRecord>())?;
        let ext_bytes = checked_mmap_bytes(max_ext_records, size_of::<ExtRecord>())?;
        let idx_mmap = create_mmap_file(&idx_buf, idx_bytes)?;
        let ext_mmap = create_mmap_file(&ext_buf, ext_bytes)?;

        Ok(Self {
            sink: TraceSink::Mmap {
                path: idx_buf,
                mmap: idx_mmap,
                max_records: max_idx_records,
                written: 0,
            },
            ext_sink: ExtSink::Mmap {
                path: ext_buf,
                mmap: ext_mmap,
                max_records: max_ext_records,
                written: 0,
            },
            level,
            filter: TraceFilter::new(),
            switch: TraceSwitch::new(false),
            last_active_epoch: 0,
            prev_regs: [0u64; 32],
            initialized: false,
            record_entry_regs: false,
            last_seq_low32: 0,
            last_pc: 0,
            truncation_warned: false,
            modules: Vec::new(),
            code_cache: SharedCodeCacheHandle::new(),
            regs_dirty: true,
            prev_write_mask: FULL_REG_MASK,
            trace_simd: false,
            prev_simd: None,
            prev_nzcv: 0,
            simd_initialized: false,
            simd_dirty: true,
            prev_simd_write_mask: FULL_REG_MASK,
            prev_writes_nzcv: true,
            expected_next_pc0: u64::MAX,
            expected_next_pc1: u64::MAX,
            last_pc_mem_mode: MemCheckMode::CheckPc,
            hook_ranges: Vec::new(),
            pending_fast_block: FastBlockEntry::EMPTY,
            skip_queue_once_pc: u64::MAX,
            fast_range_set: FastRangeSet::All,
            fast_range_filter_gen: 0,
            stats: TraceStats::default(),
        })
    }

    #[inline(always)]
    pub fn is_active(&self) -> bool {
        self.switch.is_active()
    }

    #[inline]
    pub fn set_active(&mut self, active: bool) {
        self.switch.set_active(active);
    }

    /// 暂停录制（保留已录数据与 Hook，可随时 `resume()` 继续录制）
    #[inline]
    pub fn pause(&mut self) {
        self.switch.pause();
    }

    /// 恢复录制（首条恢复指令自动重置寄存器基线，不产生暂停期间假 delta）
    #[inline]
    pub fn resume(&mut self) {
        self.switch.resume();
    }

    /// 获取可克隆的无锁开关句柄（供回调内重入或跨线程实时启停录制）
    #[inline]
    pub fn switch_handle(&self) -> TraceSwitch {
        self.switch.clone()
    }

    /// 注入共享的无锁开关句柄（供每线程 `ThreadTracePool` 让所有线程共享同一启停开关与恢复代际）
    #[inline]
    pub(crate) fn set_switch(&mut self, switch: TraceSwitch) {
        self.switch = switch;
    }

    /// 绑定共享指令/基本块解码缓存句柄（供 `ThreadTracePool` 跨线程零锁共享热缓存）
    #[inline]
    pub(crate) fn set_shared_code_cache(&mut self, cache: SharedCodeCacheHandle) {
        if !self.pending_fast_block.is_empty() {
            self.pending_fast_block = FastBlockEntry::EMPTY;
            self.code_cache.dec_pending_blocks();
            self.code_cache.get_mut().finish_deferred_slab_reset();
        }
        self.code_cache = cache;
    }

    /// 脱离共享代码缓存并替换为全新私有的空缓存句柄（在 `ThreadTracePool` 卸载/拆出独立 Tracer 时调用）
    #[inline]
    pub(crate) fn detach_shared_code_cache(&mut self) {
        if !self.pending_fast_block.is_empty() {
            self.pending_fast_block = FastBlockEntry::EMPTY;
            self.code_cache.dec_pending_blocks();
            self.code_cache.get_mut().finish_deferred_slab_reset();
        }
        self.code_cache = SharedCodeCacheHandle::new();
    }

    /// 启用或关闭可选 NEON/SIMD (`Q0..=Q31`) 与 `NZCV` 增量追踪（默认 `false`；关闭时零 FFI 零开销）
    #[inline]
    pub fn set_trace_simd(&mut self, enable: bool) {
        if self.trace_simd != enable {
            self.trace_simd = enable;
            self.simd_initialized = false;
            self.simd_dirty = true;
            self.prev_simd_write_mask = FULL_REG_MASK;
            self.prev_writes_nzcv = true;
        }
    }

    /// 查询当前是否启用 NEON/SIMD (`Q0..=Q31`) 与 `NZCV` 增量追踪
    #[inline(always)]
    pub fn trace_simd(&self) -> bool {
        self.trace_simd
    }

    #[cfg(test)]
    pub(crate) fn code_cache_handle(&self) -> &SharedCodeCacheHandle {
        &self.code_cache
    }

    #[cfg(test)]
    pub(crate) fn test_set_pending_fast_block_for_slab(&mut self, pc: u64, ops: &[u32]) {
        self.ensure_fast_block_cache();
        let slab_off = {
            let cache = self.code_cache.get_mut();
            let off = cache.fast_opcode_slab.len() as u32;
            cache.fast_opcode_slab.extend_from_slice(ops);
            if pc < cache.cached_pc_min {
                cache.cached_pc_min = pc;
            }
            let last_pc = pc.wrapping_add(((ops.len().saturating_sub(1)) as u64) << 2);
            if last_pc > cache.cached_pc_max {
                cache.cached_pc_max = last_pc;
            }
            off
        };
        self.set_pending_fast_block(FastBlockEntry {
            pc,
            slab_off,
            len_and_flags: ops.len() as u32,
        });
    }

    #[cfg(test)]
    pub(crate) fn test_cache_slab_state(&self) -> (usize, bool, u32) {
        let c = self.code_cache.get();
        (
            c.fast_opcode_slab.len(),
            c.slab_reset_pending,
            c.pending_block_count,
        )
    }

    #[inline(always)]
    fn take_pending_fast_block(&mut self) -> FastBlockEntry {
        let prev = self.pending_fast_block;
        if !prev.is_empty() {
            self.pending_fast_block = FastBlockEntry::EMPTY;
            self.code_cache.dec_pending_blocks();
        }
        prev
    }

    /// 取出挂起基本块但暂不递减 `pending_block_count`：
    /// 保证在随后 `commit_fast_range` 读取 `fast_opcode_slab` 期间，即使 `TraceFilter::generation` 变化触发
    /// `invalidate_fast_blocks_only()` 也不会提前清空 Slab；调用方在提交完毕后必须配对调用 `release_pending_fast_block()`。
    #[inline(always)]
    fn take_pending_fast_block_unreleased(&mut self) -> FastBlockEntry {
        let prev = self.pending_fast_block;
        if !prev.is_empty() {
            self.pending_fast_block = FastBlockEntry::EMPTY;
        }
        prev
    }

    #[inline(always)]
    fn release_pending_fast_block(&mut self) {
        self.code_cache.dec_pending_blocks();
        self.finish_deferred_slab_reset();
    }

    #[inline(always)]
    fn set_pending_fast_block(&mut self, entry: FastBlockEntry) {
        let was_empty = self.pending_fast_block.is_empty();
        let now_empty = entry.is_empty();
        self.pending_fast_block = entry;
        if was_empty && !now_empty {
            self.code_cache.inc_pending_blocks();
        } else if !was_empty && now_empty {
            self.code_cache.dec_pending_blocks();
        }
    }

    /// 设置当前录制关联的多模块基址表（用于离线自动解析 `libxxx.so+0xoffset`）
    pub fn set_modules(&mut self, modules: Vec<TraceModuleInfo>) {
        self.modules = modules;
    }

    /// 获取当前关联的多模块基址表
    pub fn modules(&self) -> &[TraceModuleInfo] {
        &self.modules
    }

    /// 启用后，在首条指令 (`seq == 0`) 自动把入口参数寄存器 `X0..X7` 与 `SP` 写入初始快照，
    /// 使离线 `decompile` 可直接获得全部 `arg_x0..arg_x7` 样本值并完成 bit-exact 自校验
    #[inline]
    pub fn set_record_entry_regs(&mut self, enable: bool) {
        self.record_entry_regs = enable;
    }

    #[inline]
    pub fn record_entry_regs(&self) -> bool {
        self.record_entry_regs
    }

    /// 更新当前挂载在 Unicorn 上的 `UC_HOOK_CODE` 闭区间元数据（供每线程池同步窄钩子边界）
    pub(crate) fn set_hook_ranges(&mut self, hook_ranges: Vec<(u64, u64)>) {
        self.hook_ranges = hook_ranges;
        self.rebuild_fast_range_set();
    }

    #[inline]
    fn ext_remaining_capacity(&self) -> usize {
        match &self.ext_sink {
            ExtSink::Disabled => 0,
            ExtSink::Memory(buf) => buf.capacity().saturating_sub(buf.len()),
            ExtSink::Mmap {
                max_records,
                written,
                ..
            } => max_records.saturating_sub(*written),
        }
    }

    #[inline]
    pub const fn level(&self) -> TraceLevel {
        self.level
    }

    pub fn set_level(&mut self, level: TraceLevel) {
        if self.level != level {
            self.level = level;
            if level != TraceLevel::Fast && matches!(self.ext_sink, ExtSink::Disabled) {
                if let TraceSink::Memory(ref buf) = self.sink {
                    self.ext_sink =
                        ExtSink::Memory(Vec::with_capacity(buf.capacity().saturating_mul(2)));
                }
            }
            self.take_pending_fast_block();
            self.finish_deferred_slab_reset();
            self.skip_queue_once_pc = u64::MAX;
            self.initialized = false;
            self.simd_initialized = false;
            // Fast <-> RegDelta/Full 切换时刷新指令与基本块缓存以便按需计算精确写掩码
            self.invalidate_insn_cache();
            self.mark_regs_dirty();
        }
    }

    #[inline(always)]
    pub fn filter(&self) -> &TraceFilter {
        &self.filter
    }

    pub fn filter_mut(&mut self) -> &mut TraceFilter {
        &mut self.filter
    }

    #[inline(always)]
    pub fn should_trace(&self, pc: u64) -> bool {
        self.filter.matches(pc)
    }

    /// 判断 `pc` 是否同时满足过滤器与当前 Unicorn `UC_HOOK_CODE` 挂载区间
    #[inline(always)]
    fn is_pc_traced(&self, pc: u64) -> bool {
        if !self.filter.matches(pc) {
            return false;
        }
        if self.hook_ranges.is_empty() {
            return true;
        }
        self.hook_ranges.iter().any(|&(b, e)| pc >= b && pc <= e)
    }

    /// 标记寄存器增量预测状态为脏（HLE / JNI / Syscall / 用户 Hook / 线程切换 / 快照恢复等外部事件调用），
    /// 强制下一条被追踪指令执行单次零分配全量 32-reg `uc_reg_read_batch` 并保守校验内存 Hook PC。
    #[inline(always)]
    pub fn mark_regs_dirty(&mut self) {
        self.regs_dirty = true;
        self.prev_write_mask = FULL_REG_MASK;
        self.simd_dirty = true;
        self.prev_simd_write_mask = FULL_REG_MASK;
        self.prev_writes_nzcv = true;
        self.expected_next_pc0 = u64::MAX;
        self.expected_next_pc1 = u64::MAX;
        if self.last_pc_mem_mode == MemCheckMode::DirectAllow {
            self.last_pc_mem_mode = MemCheckMode::CheckPc;
        }
    }

    /// 懒分配直接映射指令缓存（仅在实际挂载/执行非 `Fast` Tracer 时分配，占位实例零内存开销）
    #[inline]
    pub(crate) fn ensure_insn_cache(&mut self) {
        self.code_cache.get_mut().ensure_insn_cache();
    }

    /// 懒分配 `TraceLevel::Fast` 基本块直接映射缓存（256 KiB）
    #[inline]
    pub(crate) fn ensure_fast_block_cache(&mut self) {
        self.code_cache.get_mut().ensure_fast_block_cache();
    }

    /// 重建 `FastRangeSet`（当挂载或 `TraceFilter` 代际变化时调用；同步清除基本块缓存以刷新 `WHOLE_ACCEPTED` 标记）
    #[cold]
    fn rebuild_fast_range_set(&mut self) {
        self.fast_range_set = FastRangeSet::build(&self.filter, &self.hook_ranges);
        self.fast_range_filter_gen = self.filter.generation();
        self.code_cache.get_mut().invalidate_fast_blocks_only();
    }

    /// 全量失效指令缓存与基本块缓存（O(1) 空表快速跳过；代码段加载 / unmap / 快照或磁带恢复 / `ISB` / `IC` / `DC` 时调用）
    #[inline]
    pub fn invalidate_insn_cache(&mut self) {
        self.code_cache.invalidate_all();
    }

    /// 按字节区间 `[addr, addr + size)` 精确失效可能重叠的缓存槽位；
    /// 99.9999% 的数据/栈/堆写入仅做 2 次热字段边界比较即零开销返回，绝不污染指令缓存行。
    #[inline(always)]
    pub fn invalidate_insn_range(&mut self, addr: u64, size: usize) {
        self.code_cache.invalidate_range(addr, size);
    }

    /// 挂载 Hook 前统一初始化开关状态、指令缓存与挂载区间元数据
    pub(crate) fn reset_hook_state_for_attach(
        &mut self,
        initial_active: bool,
        hook_ranges: Vec<(u64, u64)>,
    ) {
        self.take_pending_fast_block();
        self.finish_deferred_slab_reset();
        self.skip_queue_once_pc = u64::MAX;
        if self.level == TraceLevel::Fast {
            self.ensure_fast_block_cache();
        } else {
            self.ensure_insn_cache();
        }
        self.invalidate_insn_cache();
        self.mark_regs_dirty();
        self.last_pc_mem_mode = MemCheckMode::CheckPc;
        self.hook_ranges = hook_ranges;
        self.rebuild_fast_range_set();
        self.set_active(initial_active);
    }

    /// 查询或填充 `TraceLevel::Fast` 基本块机器码缓存（命中零 FFI，未命中单次 `uc_mem_read` 批量读入 Slab）
    #[inline(always)]
    fn lookup_or_fill_fast_block_entry(
        &mut self,
        handle: *mut uc_engine,
        addr: u64,
        size: u32,
    ) -> FastBlockEntry {
        let n_insns = size >> 2;
        let idx = (((addr >> 2) ^ (addr >> 15)) as usize) & FAST_BLOCK_CACHE_MASK;
        {
            let cache = self.code_cache.get_mut();
            if cache.fast_block_cache.is_empty() {
                cache.ensure_fast_block_cache();
            }
            // SAFETY: `fast_block_cache.len() == FAST_BLOCK_CACHE_SIZE` 且 `idx <= FAST_BLOCK_CACHE_MASK`
            let entry = unsafe { *cache.fast_block_cache.get_unchecked(idx) };
            if entry.pc == addr && (entry.len_and_flags & FAST_BLOCK_LEN_MASK) == n_insns {
                return entry;
            }
        }
        self.fill_fast_block_cache_miss(handle, addr, size, idx)
    }

    #[cold]
    fn fill_fast_block_cache_miss(
        &mut self,
        handle: *mut uc_engine,
        addr: u64,
        size: u32,
        idx: usize,
    ) -> FastBlockEntry {
        let n_insns = (size >> 2) as usize;
        let byte_len = size as usize;
        if n_insns == 0 {
            return FastBlockEntry::EMPTY;
        }
        let Some(end_pc) = addr.checked_add(u64::from(size)) else {
            return FastBlockEntry::EMPTY;
        };
        if self.filter.generation() != self.fast_range_filter_gen {
            self.rebuild_fast_range_set();
        }
        let whole_accepted = self.fast_range_set.contains_whole(addr, end_pc);
        let cache = self.code_cache.get_mut();
        if cache.fast_block_cache.is_empty() {
            cache.ensure_fast_block_cache();
        }
        // Slab 达上限时仅在无挂起块时清空复用，绝不破坏尚未提交的 `pending_fast_block`
        if cache.fast_opcode_slab.len().saturating_add(n_insns) > MAX_FAST_OPCODE_SLAB
            && cache.pending_block_count == 0
        {
            cache.fast_block_cache.fill(FastBlockEntry::EMPTY);
            cache.fast_opcode_slab.clear();
            cache.slab_reset_pending = false;
        }
        let slab_off = cache.fast_opcode_slab.len() as u32;
        let mut has_cache_sync = false;

        let mut stack_buf = [0u8; 4096];
        let mut heap_buf: Vec<u8>;
        let raw_buf: &mut [u8] = if byte_len <= stack_buf.len() {
            &mut stack_buf[..byte_len]
        } else {
            heap_buf = vec![0u8; byte_len];
            heap_buf.as_mut_slice()
        };

        // SAFETY: `handle` 为当前回调有效 `uc_engine*`，`uc_mem_read` 仅读取客体 RAM
        let bulk_ok = unsafe {
            uc_mem_read(
                handle,
                addr,
                raw_buf.as_mut_ptr().cast::<c_void>(),
                byte_len as u64,
            ) == uc_error::OK
        };

        if bulk_ok {
            cache.fast_opcode_slab.reserve(n_insns);
            for &chunk in raw_buf.as_chunks::<4>().0 {
                let op = u32::from_le_bytes(chunk);
                if is_cache_sync_insn(op) {
                    has_cache_sync = true;
                }
                cache.fast_opcode_slab.push(op);
            }
        } else {
            cache.fast_opcode_slab.reserve(n_insns);
            for i in 0..n_insns {
                let pc = addr.wrapping_add((i as u64) << 2);
                // SAFETY: `handle` 有效
                let op = unsafe { uc_read_insn_u32(handle, pc) }.unwrap_or(0);
                if is_cache_sync_insn(op) {
                    has_cache_sync = true;
                }
                cache.fast_opcode_slab.push(op);
            }
        }

        let len_and_flags = (n_insns as u32)
            | if whole_accepted {
                FAST_BLOCK_FLAG_WHOLE_ACCEPTED
            } else {
                0
            }
            | if has_cache_sync {
                FAST_BLOCK_FLAG_CACHE_SYNC
            } else {
                0
            };
        let entry = FastBlockEntry {
            pc: addr,
            slab_off,
            len_and_flags,
        };
        cache.fast_block_cache[idx] = entry;
        if addr < cache.cached_pc_min {
            cache.cached_pc_min = addr;
        }
        let last_pc = addr.wrapping_add(((n_insns - 1) as u64) << 2);
        if last_pc > cache.cached_pc_max {
            cache.cached_pc_max = last_pc;
        }
        entry
    }

    /// 将 `[start_pc, commit_end_pc)` 对应的 `Fast` 基本块指令批量提交到主索引流（通用/边界路径）
    #[cold]
    fn commit_fast_range(
        &mut self,
        handle: *mut uc_engine,
        start_pc: u64,
        commit_end_pc: u64,
        mut slab_off: u32,
        mut has_cache_sync: bool,
        cur_epoch: u64,
    ) {
        if commit_end_pc <= start_pc {
            return;
        }
        let byte_len = commit_end_pc - start_pc;
        let n_insns = (byte_len >> 2) as usize;
        if n_insns == 0 {
            return;
        }
        if self.filter.generation() != self.fast_range_filter_gen {
            self.rebuild_fast_range_set();
        }
        if self.fast_range_set.is_disjoint(start_pc, commit_end_pc) {
            if has_cache_sync {
                self.invalidate_insn_cache();
            }
            return;
        }

        if cur_epoch != self.last_active_epoch {
            self.initialized = false;
            self.simd_initialized = false;
            self.last_active_epoch = cur_epoch;
            self.regs_dirty = true;
            self.simd_dirty = true;
        }

        // 若此前在暂停态进入该块（未填缓存）或 Slab 失效，则按需补读一次
        let slab_len = self.code_cache.get().fast_opcode_slab.len();
        if slab_off == u32::MAX || (slab_off as usize).saturating_add(n_insns) > slab_len {
            if handle.is_null() {
                return;
            }
            let filled =
                self.lookup_or_fill_fast_block_entry(handle, start_pc, (n_insns as u32) << 2);
            slab_off = filled.slab_off;
            has_cache_sync |= filled.has_cache_sync();
            let slab_len_after = self.code_cache.get().fast_opcode_slab.len();
            if slab_off == u32::MAX || (slab_off as usize).saturating_add(n_insns) > slab_len_after
            {
                return;
            }
        }

        let base_off = slab_off as usize;
        {
            let slab = &self.code_cache.get().fast_opcode_slab;
            match &self.fast_range_set {
                FastRangeSet::All => {
                    let ops = &slab[base_off..base_off + n_insns];
                    push_fast_records_bulk(
                        &mut self.sink,
                        &mut self.stats,
                        &mut self.last_seq_low32,
                        &mut self.last_pc,
                        start_pc,
                        ops,
                    );
                }
                FastRangeSet::Empty => {}
                FastRangeSet::Single(lo, hi) => {
                    let (lo, hi) = (*lo, *hi);
                    if let Some((sub_start, skip, count)) =
                        clamp_block_to_single_range(start_pc, commit_end_pc, lo, hi)
                    {
                        let ops = &slab[base_off + skip..base_off + skip + count];
                        push_fast_records_bulk(
                            &mut self.sink,
                            &mut self.stats,
                            &mut self.last_seq_low32,
                            &mut self.last_pc,
                            sub_start,
                            ops,
                        );
                    }
                }
                FastRangeSet::Multi(ranges) => {
                    let last_pc = commit_end_pc - 4;
                    if ranges
                        .iter()
                        .any(|&(lo, hi)| start_pc >= lo && last_pc <= hi)
                    {
                        let ops = &slab[base_off..base_off + n_insns];
                        push_fast_records_bulk(
                            &mut self.sink,
                            &mut self.stats,
                            &mut self.last_seq_low32,
                            &mut self.last_pc,
                            start_pc,
                            ops,
                        );
                    } else {
                        for &(lo, hi) in ranges {
                            if lo > last_pc {
                                break;
                            }
                            if hi < start_pc {
                                continue;
                            }
                            if let Some((sub_start, skip, count)) =
                                clamp_block_to_single_range(start_pc, commit_end_pc, lo, hi)
                            {
                                let ops = &slab[base_off + skip..base_off + skip + count];
                                push_fast_records_bulk(
                                    &mut self.sink,
                                    &mut self.stats,
                                    &mut self.last_seq_low32,
                                    &mut self.last_pc,
                                    sub_start,
                                    ops,
                                );
                            }
                        }
                    }
                }
            }
        }

        if has_cache_sync {
            self.invalidate_insn_cache();
        }
    }

    #[inline(always)]
    fn finish_deferred_slab_reset(&mut self) {
        self.code_cache.get_mut().finish_deferred_slab_reset();
    }

    #[cold]
    fn queue_fast_block_slow(
        &mut self,
        handle: *mut uc_engine,
        addr: u64,
        size: u32,
        active: bool,
        idx: usize,
    ) {
        let Some(end_pc) = addr.checked_add(u64::from(size)) else {
            return;
        };
        if self.filter.generation() != self.fast_range_filter_gen {
            self.rebuild_fast_range_set();
        }
        if self.fast_range_set.is_disjoint(addr, end_pc) {
            return;
        }
        if !active {
            // 暂停态零缓存开销：仅记录当前 TB 区间以支持在 TB 入口 `TraceSwitch::resume()` 精确恢复
            self.set_pending_fast_block(FastBlockEntry {
                pc: addr,
                slab_off: u32::MAX,
                len_and_flags: size >> 2,
            });
            return;
        }
        if self.code_cache.get().fast_block_cache.is_empty() {
            self.ensure_fast_block_cache();
        }
        let filled = self.fill_fast_block_cache_miss(handle, addr, size, idx);
        self.set_pending_fast_block(filled);
    }

    /// 热路径：Unicorn `UC_HOOK_BLOCK` 回调入口（仅用于 `TraceLevel::Fast` 基本块批量录制）
    ///
    /// 采用延迟提交（pending-block commit）模型：
    /// 1. 下一 TB 入口提交上一完整 TB（零 FFI 缓存命中 + 单次 4×u64 批量写 `TraceRecord`）；
    /// 2. 任意提前退出边界（`emu_start` 返回、异常/故障、`SVC`、HLE/JNI、JS Hook、线程切换、`detach`）
    ///    均按真实 `PC` 精确截断并提交挂起块，保证与 `UC_HOOK_CODE` 100% 位精确一致。
    #[inline(always)]
    pub(crate) fn on_unicorn_block(&mut self, handle: *mut uc_engine, addr: u64, size: u32) {
        let cur_sw_state = self.switch.load_state_relaxed();
        let active = (cur_sw_state & 1) != 0;

        let prev = self.take_pending_fast_block_unreleased();
        if !prev.is_empty() {
            if active {
                let cur_epoch = cur_sw_state >> 1;
                if (prev.len_and_flags & FAST_BLOCK_FLAG_FAST_COMMIT)
                    == FAST_BLOCK_FLAG_WHOLE_ACCEPTED
                    && cur_epoch == self.last_active_epoch
                    && self.filter.generation() == self.fast_range_filter_gen
                    && !self.code_cache.get().slab_reset_pending
                {
                    let n_insns = prev.insn_count();
                    let off = prev.slab_off as usize;
                    {
                        let ops = &self.code_cache.get().fast_opcode_slab[off..off + n_insns];
                        push_fast_records_bulk(
                            &mut self.sink,
                            &mut self.stats,
                            &mut self.last_seq_low32,
                            &mut self.last_pc,
                            prev.pc,
                            ops,
                        );
                    }
                    self.code_cache.dec_pending_blocks();
                } else {
                    self.commit_fast_range(
                        handle,
                        prev.pc,
                        prev.end_pc(),
                        prev.slab_off,
                        prev.has_cache_sync(),
                        cur_epoch,
                    );
                    self.release_pending_fast_block();
                }
            } else {
                self.release_pending_fast_block();
            }
        }

        if size < 4 || (size & 3) != 0 {
            return;
        }
        if self.skip_queue_once_pc != u64::MAX {
            let skip_pc = self.skip_queue_once_pc;
            self.skip_queue_once_pc = u64::MAX;
            if skip_pc == addr {
                return;
            }
        }
        let n_insns = size >> 2;
        let idx = (((addr >> 2) ^ (addr >> 15)) as usize) & FAST_BLOCK_CACHE_MASK;
        if active {
            let hit = {
                let cache = self.code_cache.get();
                if !cache.fast_block_cache.is_empty() {
                    // SAFETY: `fast_block_cache.len() == FAST_BLOCK_CACHE_SIZE` 且 `idx <= FAST_BLOCK_CACHE_MASK`
                    let entry = unsafe { *cache.fast_block_cache.get_unchecked(idx) };
                    if entry.pc == addr && (entry.len_and_flags & FAST_BLOCK_LEN_MASK) == n_insns {
                        Some(entry)
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            if let Some(entry) = hit {
                self.set_pending_fast_block(entry);
                return;
            }
        }
        self.queue_fast_block_slow(handle, addr, size, active, idx);
    }

    /// `emu_start` 退出边界刷新挂起基本块：
    /// - `is_fault == true`（访存/非法指令等同步异常）：`UC_HOOK_CODE` 在故障指令执行前已触发 -> 截断至 `fault_pc + 4`（含故障指令）；
    /// - `is_fault == false`（`RET_MAGIC_ADDR` / `max_insns` / `emu_stop`）：`end_pc` 为下一条未执行指令 -> 截断至 `end_pc`（不含 `end_pc`）。
    #[inline]
    pub(crate) fn flush_pending_at_emu_exit(&mut self, handle: *mut uc_engine, is_fault: bool) {
        let prev = self.take_pending_fast_block_unreleased();
        if prev.is_empty() {
            return;
        }
        let cur_sw_state = self.switch.load_state_relaxed();
        if (cur_sw_state & 1) != 0 {
            let prev_end = prev.end_pc();
            // SAFETY: `handle` 为当前有效 `uc_engine*`
            let end_pc = unsafe { uc_read_pc(handle) };
            let commit_end = if end_pc >= prev.pc && end_pc < prev_end {
                let aligned = end_pc & !3u64;
                if is_fault {
                    aligned.saturating_add(4).min(prev_end)
                } else {
                    aligned
                }
            } else {
                prev_end
            };
            self.commit_fast_range(
                handle,
                prev.pc,
                commit_end,
                prev.slab_off,
                prev.has_cache_sync(),
                cur_sw_state >> 1,
            );
        }
        self.release_pending_fast_block();
    }

    /// `UC_HOOK_INTR`（ARM64 `SVC #0`）边界刷新挂起基本块：
    /// Unicorn 在触发 `EXCP_SWI` 前已将 `PC` 更新为 `svc_pc + 4`（即 TB 尾部），可完整精确提交至含 `SVC` 本身。
    #[inline]
    pub(crate) fn flush_pending_at_interrupt(&mut self, handle: *mut uc_engine) {
        let prev = self.take_pending_fast_block_unreleased();
        if prev.is_empty() {
            return;
        }
        let cur_sw_state = self.switch.load_state_relaxed();
        if (cur_sw_state & 1) != 0 {
            let prev_end = prev.end_pc();
            // SAFETY: `handle` 为当前回调有效 `uc_engine*`
            let cur_pc = unsafe { uc_read_pc(handle) };
            let commit_end = if cur_pc >= prev.pc && cur_pc < prev_end {
                cur_pc & !3u64
            } else {
                prev_end
            };
            self.commit_fast_range(
                handle,
                prev.pc,
                commit_end,
                prev.slab_off,
                prev.has_cache_sync(),
                cur_sw_state >> 1,
            );
        }
        self.release_pending_fast_block();
    }

    /// 在指令级回调（HLE / JNI 跳板）入口处按 `pc` 刷新挂起基本块：
    /// - 若 `pc` 落在挂起块之外（跳板未被追踪）：立即完整提交调用方 TB（在 HLE 改写内存/让出线程/重设 PC 前）；
    /// - 若 `pc` 落在挂起块内部：仅提交 `[start_pc, pc)`，保留 `[pc, end_pc)` 供后续继续执行或停机截断。
    #[inline]
    pub(crate) fn flush_pending_before_pc(&mut self, handle: *mut uc_engine, pc: u64) {
        let prev = self.pending_fast_block;
        if prev.is_empty() {
            return;
        }
        let prev_end = prev.end_pc();
        if pc >= prev.pc && pc < prev_end {
            let aligned = pc & !3u64;
            if aligned > prev.pc {
                let cur_sw_state = self.switch.load_state_relaxed();
                if (cur_sw_state & 1) != 0 {
                    self.commit_fast_range(
                        handle,
                        prev.pc,
                        aligned,
                        prev.slab_off,
                        prev.has_cache_sync(),
                        cur_sw_state >> 1,
                    );
                }
                let advance = ((aligned - prev.pc) >> 2) as u32;
                let rem_insns = ((prev_end - aligned) >> 2) as u32;
                let next_slab_off = if prev.slab_off != u32::MAX {
                    prev.slab_off.saturating_add(advance)
                } else {
                    u32::MAX
                };
                self.set_pending_fast_block(FastBlockEntry {
                    pc: aligned,
                    slab_off: next_slab_off,
                    len_and_flags: rem_insns | (prev.len_and_flags & FAST_BLOCK_FLAG_FAST_COMMIT),
                });
            }
            return;
        }
        // `pc` 在挂起块外：上一 TB 已完整执行完毕，立即提交
        let prev = self.take_pending_fast_block_unreleased();
        let cur_sw_state = self.switch.load_state_relaxed();
        if (cur_sw_state & 1) != 0 {
            self.commit_fast_range(
                handle,
                prev.pc,
                prev_end,
                prev.slab_off,
                prev.has_cache_sync(),
                cur_sw_state >> 1,
            );
        }
        self.release_pending_fast_block();
    }

    /// 供 `switch_to_thread` / `pause_tracing` / `resume_tracing` / `detach_tracer` 等边界调用：
    /// 若存在挂起基本块则按当前 `PC` 精确刷新提交。
    #[inline]
    pub(crate) fn flush_pending_block(&mut self, handle: *mut uc_engine) {
        if self.pending_fast_block.is_empty() {
            return;
        }
        self.flush_pending_at_emu_exit(handle, false);
    }

    /// 丢弃挂起基本块（快照/磁带恢复或新一轮 `emu_start` 前防御性清理）
    #[inline(always)]
    pub(crate) fn clear_pending_fast_block(&mut self) {
        self.take_pending_fast_block();
        self.skip_queue_once_pc = u64::MAX;
        self.finish_deferred_slab_reset();
    }

    /// 供时间旅行录制器在 `UC_HOOK_BLOCK` 中通过写 `PC = addr` 强制重译边界 TB 时调用，
    /// 根据两者 `UC_HOOK_BLOCK` 的注册先后精确消除 `TraceLevel::Fast` 双重提交（含自循环 TB）。
    #[inline]
    pub(crate) fn abort_fast_block_for_retranslate(
        &mut self,
        addr: u64,
        fast_after_recorder: bool,
    ) {
        if self.level != TraceLevel::Fast {
            return;
        }
        if fast_after_recorder {
            self.skip_queue_once_pc = addr;
        } else if !self.pending_fast_block.is_empty() && self.pending_fast_block.pc == addr {
            self.take_pending_fast_block();
            self.finish_deferred_slab_reset();
        }
    }

    /// 指令级 Hook 回调前拆分挂起块：
    /// 提交 `addr` 之前的全部已执行指令，返回当前 TB 的排他尾部供回调后按需恢复。
    #[inline]
    pub(crate) fn pause_pending_at_code_hook(
        &mut self,
        handle: *mut uc_engine,
        addr: u64,
    ) -> Option<u64> {
        let prev = self.take_pending_fast_block_unreleased();
        if prev.is_empty() {
            return None;
        }
        let prev_end = prev.end_pc();
        let cur_sw_state = self.switch.load_state_relaxed();
        let res = if addr >= prev.pc && addr < prev_end {
            let aligned = addr & !3u64;
            if aligned > prev.pc && (cur_sw_state & 1) != 0 {
                self.commit_fast_range(
                    handle,
                    prev.pc,
                    aligned,
                    prev.slab_off,
                    prev.has_cache_sync(),
                    cur_sw_state >> 1,
                );
            }
            Some(prev_end)
        } else {
            if (cur_sw_state & 1) != 0 {
                self.commit_fast_range(
                    handle,
                    prev.pc,
                    prev_end,
                    prev.slab_off,
                    prev.has_cache_sync(),
                    cur_sw_state >> 1,
                );
            }
            None
        };
        self.release_pending_fast_block();
        res
    }

    /// 指令级 Hook 回调返回后恢复挂起块后半段 `[addr, tb_end)`：
    /// 若回调内调用了 `emu.stop()` 或改写了 `PC` 则不恢复；若切换了 `trace.pause()/resume()` 则按新状态生效。
    #[inline]
    pub(crate) fn resume_pending_after_code_hook(
        &mut self,
        handle: *mut uc_engine,
        addr: u64,
        split_tb_end: Option<u64>,
        stopped: bool,
    ) {
        let Some(tb_end) = split_tb_end else {
            return;
        };
        if stopped || addr >= tb_end {
            return;
        }
        // SAFETY: `handle` 为当前回调有效 `uc_engine*`
        let cur_pc = unsafe { uc_read_pc(handle) };
        if cur_pc != addr {
            return;
        }
        let cur_sw_state = self.switch.load_state_relaxed();
        let rem_size = tb_end.saturating_sub(addr);
        if rem_size < 4 || (rem_size & 3) != 0 || rem_size > u32::MAX as u64 {
            return;
        }
        if (cur_sw_state & 1) == 0 {
            self.set_pending_fast_block(FastBlockEntry {
                pc: addr,
                slab_off: u32::MAX,
                len_and_flags: (rem_size >> 2) as u32,
            });
            return;
        }
        let entry = self.lookup_or_fill_fast_block_entry(handle, addr, rem_size as u32);
        self.set_pending_fast_block(entry);
    }

    /// JS 内存 Hook（`hook.mem`）回调前拆分挂起块：
    /// 访存指令本身已经开始执行（`UC_HOOK_CODE` 已对其触发），故包含 `cur_pc` 本身（提交至 `cur_pc + 4`）。
    #[cfg(feature = "js")]
    #[inline]
    pub(crate) fn pause_pending_after_mem_hook(
        &mut self,
        handle: *mut uc_engine,
    ) -> Option<(u64, u64, u64)> {
        let prev = self.take_pending_fast_block_unreleased();
        if prev.is_empty() {
            return None;
        }
        let prev_end = prev.end_pc();
        let cur_sw_state = self.switch.load_state_relaxed();
        // SAFETY: `handle` 为当前回调有效 `uc_engine*`
        let cur_pc = unsafe { uc_read_pc(handle) };
        let aligned = cur_pc & !3u64;
        // 同一访存指令的第 2+ 次内存回调（如 STP/LDP 双次访存、非对齐跨界访存或叠加多个 hook.mem）：
        // 第 1 次回调已提交 [start, cur_pc + 4) 并把 pending 推进至 [cur_pc + 4, prev_end)，
        // 此处仅透传未执行尾部 [prev.pc, prev_end) 供回调返回后按需恢复，绝不提前提交！
        let res = if aligned.saturating_add(4) == prev.pc {
            (prev.pc < prev_end).then_some((cur_pc, prev.pc, prev_end))
        } else if cur_pc >= prev.pc && cur_pc < prev_end {
            let commit_end = aligned.saturating_add(4).min(prev_end);
            if (cur_sw_state & 1) != 0 {
                self.commit_fast_range(
                    handle,
                    prev.pc,
                    commit_end,
                    prev.slab_off,
                    prev.has_cache_sync(),
                    cur_sw_state >> 1,
                );
            }
            (commit_end < prev_end).then_some((cur_pc, commit_end, prev_end))
        } else {
            if (cur_sw_state & 1) != 0 {
                self.commit_fast_range(
                    handle,
                    prev.pc,
                    prev_end,
                    prev.slab_off,
                    prev.has_cache_sync(),
                    cur_sw_state >> 1,
                );
            }
            None
        };
        self.release_pending_fast_block();
        res
    }

    /// JS 内存 Hook 回调返回后恢复 `[next_pc, tb_end)`
    #[cfg(feature = "js")]
    #[inline]
    pub(crate) fn resume_pending_after_mem_hook(
        &mut self,
        handle: *mut uc_engine,
        split: Option<(u64, u64, u64)>,
        stopped: bool,
    ) {
        let Some((hook_pc, next_pc, tb_end)) = split else {
            return;
        };
        if stopped || next_pc >= tb_end {
            return;
        }
        // SAFETY: `handle` 为当前回调有效 `uc_engine*`
        let cur_pc = unsafe { uc_read_pc(handle) };
        if cur_pc != hook_pc {
            return;
        }
        let cur_sw_state = self.switch.load_state_relaxed();
        let rem_size = tb_end.saturating_sub(next_pc);
        if rem_size < 4 || (rem_size & 3) != 0 || rem_size > u32::MAX as u64 {
            return;
        }
        if (cur_sw_state & 1) == 0 {
            self.set_pending_fast_block(FastBlockEntry {
                pc: next_pc,
                slab_off: u32::MAX,
                len_and_flags: (rem_size >> 2) as u32,
            });
            return;
        }
        let entry = self.lookup_or_fill_fast_block_entry(handle, next_pc, rem_size as u32);
        self.set_pending_fast_block(entry);
    }

    #[inline(always)]
    fn has_current_epoch_step(&self) -> bool {
        self.stats.recorded_insns > 0 && self.switch.epoch() == self.last_active_epoch
    }

    /// 缓存查询（命中零 FFI；未命中通过单次 `uc_mem_read` 读取 4B 机器码并在非 `Fast` 模式下解码 Sound 写掩码）
    #[inline(always)]
    fn lookup_or_fill_insn(
        &mut self,
        handle: *mut uc_engine,
        addr: u64,
        size: u32,
        need_write_mask: bool,
    ) -> (u32, u32, u32, bool) {
        if size != 4 {
            return (0, FULL_REG_MASK, FULL_REG_MASK, true);
        }
        let idx = ((addr >> 2) as usize) & INSN_CACHE_MASK;
        {
            let cache = self.code_cache.get_mut();
            if cache.insn_cache.is_empty() {
                cache.ensure_insn_cache();
            }
            // SAFETY: `insn_cache.len() == INSN_CACHE_SIZE` 且 `idx <= INSN_CACHE_MASK`
            let entry = unsafe { *cache.insn_cache.get_unchecked(idx) };
            if entry.pc == addr {
                return (
                    entry.opcode,
                    entry.write_mask,
                    entry.simd_write_mask,
                    entry.writes_nzcv(),
                );
            }
        }
        self.fill_insn_cache_miss(handle, addr, idx, need_write_mask)
    }

    #[cold]
    fn fill_insn_cache_miss(
        &mut self,
        handle: *mut uc_engine,
        addr: u64,
        idx: usize,
        need_write_mask: bool,
    ) -> (u32, u32, u32, bool) {
        // SAFETY: `handle` 为当前回调有效 `uc_engine*`，`uc_mem_read` 仅读取客体 RAM，不触碰 Rust UserData
        let Some(opcode) = (unsafe { uc_read_insn_u32(handle, addr) }) else {
            return (0, FULL_REG_MASK, FULL_REG_MASK, true);
        };
        let (write_mask, simd_write_mask, writes_nzcv) = if need_write_mask {
            decode_arm64_write_masks(opcode, addr)
        } else {
            (FULL_REG_MASK, FULL_REG_MASK, true)
        };
        let flags = if writes_nzcv {
            INSN_FLAG_WRITES_NZCV
        } else {
            0
        };
        let cache = self.code_cache.get_mut();
        cache.insn_cache[idx] = InsnCacheEntry {
            pc: addr,
            opcode,
            write_mask,
            simd_write_mask,
            flags,
        };
        if addr < cache.cached_pc_min {
            cache.cached_pc_min = addr;
        }
        if addr > cache.cached_pc_max {
            cache.cached_pc_max = addr;
        }
        (opcode, write_mask, simd_write_mask, writes_nzcv)
    }

    /// 将上一条已落盘的 `TraceRecord`（匹配 `prev_seq32`）的 `_reserved[0]` bit 0 置 1
    #[inline(always)]
    fn mark_last_idx_has_ext(&mut self, prev_seq32: u32) {
        match &mut self.sink {
            TraceSink::Memory(buf) => {
                if let Some(last) = buf.last_mut() {
                    if last.seq_low32 == prev_seq32 {
                        last._reserved[0] |= 1;
                    }
                }
            }
            TraceSink::Mmap { mmap, written, .. } => {
                if *written > 0 {
                    let offset = (*written - 1) * size_of::<TraceRecord>();
                    // SAFETY: `offset + size_of::<TraceRecord>() <= mmap.len()`，packed 结构按 unaligned 读写
                    unsafe {
                        let p = mmap.as_mut_ptr().add(offset) as *mut TraceRecord;
                        let mut rec = ptr::read_unaligned(p);
                        if rec.seq_low32 == prev_seq32 {
                            rec._reserved[0] |= 1;
                            ptr::write_unaligned(p, rec);
                        }
                    }
                }
            }
        }
    }

    /// 可选 NEON/SIMD (`Q0..=Q31`) 与 `NZCV` 增量采样（仅当 `trace_simd == true` 且存在 `ext_sink` 时调用）：
    /// - 归属给刚刚执行完毕的上一条指令 (`prev_seq32`, `prev_pc`)，并在值变化时标记上一条 `TraceRecord._reserved[0] |= 1`；
    /// - 零堆分配 16 字节对齐栈上 `AlignedQ` 缓冲采样，仅按 `prev_simd_write_mask` / `prev_writes_nzcv` 靶向读取。
    #[inline(never)]
    fn sample_simd_and_nzcv(
        &mut self,
        handle: *mut uc_engine,
        prev_seq32: u32,
        prev_pc: u64,
        pc_matches: bool,
    ) {
        if !self.simd_initialized {
            let mut raw_q = [AlignedQ::default(); 32];
            // SAFETY: `handle` 为当前回调有效 `uc_engine*`
            unsafe { uc_read_all_32_simd(handle, &mut raw_q) };
            let prev_simd = self.prev_simd.get_or_insert_with(|| Box::new([0u128; 32]));
            for (slot, q) in prev_simd.iter_mut().zip(raw_q.iter()) {
                *slot = q.to_u128();
            }
            // SAFETY: `handle` 为当前回调有效 `uc_engine*`
            self.prev_nzcv = unsafe { uc_read_nzcv(handle) };
            self.simd_initialized = true;
            self.simd_dirty = false;
            return;
        }

        let simd_mask = if !self.simd_dirty && pc_matches {
            self.prev_simd_write_mask
        } else {
            FULL_REG_MASK
        };
        let check_nzcv = self.prev_writes_nzcv || self.simd_dirty || !pc_matches;
        self.simd_dirty = false;

        let mut emitted = false;

        if simd_mask == 0 {
            // 上条指令绝不写 SIMD/FP 寄存器：零 FFI！
        } else if simd_mask.is_power_of_two() {
            let r = simd_mask.trailing_zeros() as usize;
            // SAFETY: `handle` 有效且 `r < 32`
            let cur = unsafe { uc_read_one_simd(handle, r) };
            let changed = {
                let prev_simd = self.prev_simd.get_or_insert_with(|| Box::new([0u128; 32]));
                if cur != prev_simd[r] {
                    prev_simd[r] = cur;
                    true
                } else {
                    false
                }
            };
            if changed {
                self.push_ext(ExtRecord {
                    seq_low32: prev_seq32,
                    kind: ExtKind::SimdRegDelta as u8,
                    size_or_reg: r as u8,
                    _pad: [0; 2],
                    addr: cur as u64,
                    value: (cur >> 64) as u64,
                    pc: prev_pc,
                });
                emitted = true;
            }
        } else if simd_mask != FULL_REG_MASK && simd_mask.count_ones() <= 4 {
            let mut vals = [AlignedQ::default(); 4];
            let mut idxs = [0u8; 4];
            // SAFETY: `handle` 有效且 `simd_mask.count_ones() <= 4`
            let count =
                unsafe { uc_read_masked_simd_small(handle, simd_mask, &mut vals, &mut idxs) };
            let mut deltas = [(0u8, 0u128); 4];
            let mut n_deltas = 0usize;
            {
                let prev_simd = self.prev_simd.get_or_insert_with(|| Box::new([0u128; 32]));
                for k in 0..count {
                    let r = idxs[k] as usize;
                    let cur = vals[k].to_u128();
                    if cur != prev_simd[r] {
                        prev_simd[r] = cur;
                        deltas[n_deltas] = (r as u8, cur);
                        n_deltas += 1;
                    }
                }
            }
            for &(r, cur) in &deltas[..n_deltas] {
                self.push_ext(ExtRecord {
                    seq_low32: prev_seq32,
                    kind: ExtKind::SimdRegDelta as u8,
                    size_or_reg: r,
                    _pad: [0; 2],
                    addr: cur as u64,
                    value: (cur >> 64) as u64,
                    pc: prev_pc,
                });
                emitted = true;
            }
        } else {
            let mut raw_q = [AlignedQ::default(); 32];
            // SAFETY: `handle` 有效
            unsafe { uc_read_all_32_simd(handle, &mut raw_q) };
            let mut deltas = [(0u8, 0u128); 32];
            let mut n_deltas = 0usize;
            {
                let prev_simd = self.prev_simd.get_or_insert_with(|| Box::new([0u128; 32]));
                for (i, q) in raw_q.iter().enumerate() {
                    let cur = q.to_u128();
                    if cur != prev_simd[i] {
                        prev_simd[i] = cur;
                        deltas[n_deltas] = (i as u8, cur);
                        n_deltas += 1;
                    }
                }
            }
            for &(r, cur) in &deltas[..n_deltas] {
                self.push_ext(ExtRecord {
                    seq_low32: prev_seq32,
                    kind: ExtKind::SimdRegDelta as u8,
                    size_or_reg: r,
                    _pad: [0; 2],
                    addr: cur as u64,
                    value: (cur >> 64) as u64,
                    pc: prev_pc,
                });
                emitted = true;
            }
        }

        if check_nzcv {
            // SAFETY: `handle` 有效
            let cur_nzcv = unsafe { uc_read_nzcv(handle) };
            if cur_nzcv != self.prev_nzcv {
                self.prev_nzcv = cur_nzcv;
                self.push_ext(ExtRecord {
                    seq_low32: prev_seq32,
                    kind: ExtKind::NzcvDelta as u8,
                    size_or_reg: 0,
                    _pad: [0; 2],
                    addr: 0,
                    value: u64::from(cur_nzcv),
                    pc: prev_pc,
                });
                emitted = true;
            }
        }

        if emitted {
            self.mark_last_idx_has_ext(prev_seq32);
        }
    }

    /// 根据刚记录的指令更新下一条指令的合法后继 PC、`prev_write_mask`/`prev_simd_write_mask`/`prev_writes_nzcv` 与内存 Hook 快速判定模式
    #[inline(always)]
    fn update_flow_prediction(
        &mut self,
        addr: u64,
        opcode: u32,
        write_mask: u32,
        simd_write_mask: u32,
        writes_nzcv: bool,
    ) {
        if (opcode & 0x1C00_0000) != 0x1400_0000 {
            // 非分支/系统/异常指令（占 85%+）：必然顺序落到 addr + 4
            let next = addr.wrapping_add(4);
            self.prev_write_mask = write_mask;
            self.prev_simd_write_mask = simd_write_mask;
            self.prev_writes_nzcv = writes_nzcv;
            self.expected_next_pc0 = next;
            self.expected_next_pc1 = next;
            if self.level == TraceLevel::Full {
                if (opcode & 0x0A00_0000) == 0x0800_0000 {
                    // Load / Store 指令（op0 = x1x0）
                    self.last_pc_mem_mode = if self.is_pc_traced(next) {
                        MemCheckMode::DirectAllow
                    } else {
                        MemCheckMode::CheckPc
                    };
                } else if (opcode & 0x1800_0000) == 0 {
                    // op0 = 00xx（UDF / SVE / SME / 未分配）-> 保守回退 PC 校验
                    self.last_pc_mem_mode = MemCheckMode::CheckPc;
                } else {
                    // DP-Imm / DP-Reg / Scalar FP & AdvSIMD -> 绝不访存
                    self.last_pc_mem_mode = MemCheckMode::Deny;
                }
            }
            return;
        }
        self.update_branch_or_sys_prediction(
            addr,
            opcode,
            write_mask,
            simd_write_mask,
            writes_nzcv,
        );
    }

    #[inline]
    fn update_branch_or_sys_prediction(
        &mut self,
        addr: u64,
        opcode: u32,
        write_mask: u32,
        simd_write_mask: u32,
        writes_nzcv: bool,
    ) {
        if (opcode & 0x7C00_0000) == 0x1400_0000 {
            // B / BL: imm26 * 4
            let imm = ((opcode & 0x03FF_FFFF) as i32) << 6 >> 4;
            let target = addr.wrapping_add(imm as i64 as u64);
            self.prev_write_mask = write_mask;
            self.prev_simd_write_mask = 0;
            self.prev_writes_nzcv = false;
            self.expected_next_pc0 = target;
            self.expected_next_pc1 = target;
            self.last_pc_mem_mode = MemCheckMode::Deny;
        } else if (opcode & 0x7E00_0000) == 0x3400_0000 {
            // CBZ / CBNZ: imm19 * 4
            let imm = (((opcode >> 5) & 0x7_FFFF) as i32) << 13 >> 11;
            let target = addr.wrapping_add(imm as i64 as u64);
            let fallthrough = addr.wrapping_add(4);
            if self.is_pc_traced(fallthrough) && self.is_pc_traced(target) {
                self.prev_write_mask = 0;
                self.prev_simd_write_mask = 0;
                self.prev_writes_nzcv = false;
                self.expected_next_pc0 = fallthrough;
                self.expected_next_pc1 = target;
            } else {
                self.prev_write_mask = FULL_REG_MASK;
                self.prev_simd_write_mask = FULL_REG_MASK;
                self.prev_writes_nzcv = true;
                self.expected_next_pc0 = u64::MAX;
                self.expected_next_pc1 = u64::MAX;
            }
            self.last_pc_mem_mode = MemCheckMode::Deny;
        } else if (opcode & 0x7E00_0000) == 0x3600_0000 {
            // TBZ / TBNZ: imm14 * 4
            let imm = (((opcode >> 5) & 0x3FFF) as i32) << 18 >> 16;
            let target = addr.wrapping_add(imm as i64 as u64);
            let fallthrough = addr.wrapping_add(4);
            if self.is_pc_traced(fallthrough) && self.is_pc_traced(target) {
                self.prev_write_mask = 0;
                self.prev_simd_write_mask = 0;
                self.prev_writes_nzcv = false;
                self.expected_next_pc0 = fallthrough;
                self.expected_next_pc1 = target;
            } else {
                self.prev_write_mask = FULL_REG_MASK;
                self.prev_simd_write_mask = FULL_REG_MASK;
                self.prev_writes_nzcv = true;
                self.expected_next_pc0 = u64::MAX;
                self.expected_next_pc1 = u64::MAX;
            }
            self.last_pc_mem_mode = MemCheckMode::Deny;
        } else if (opcode & 0xFF00_0010) == 0x5400_0000 {
            // B.cond: imm19 * 4
            let imm = (((opcode >> 5) & 0x7_FFFF) as i32) << 13 >> 11;
            let target = addr.wrapping_add(imm as i64 as u64);
            let fallthrough = addr.wrapping_add(4);
            if self.is_pc_traced(fallthrough) && self.is_pc_traced(target) {
                self.prev_write_mask = 0;
                self.prev_simd_write_mask = 0;
                self.prev_writes_nzcv = false;
                self.expected_next_pc0 = fallthrough;
                self.expected_next_pc1 = target;
            } else {
                self.prev_write_mask = FULL_REG_MASK;
                self.prev_simd_write_mask = FULL_REG_MASK;
                self.prev_writes_nzcv = true;
                self.expected_next_pc0 = u64::MAX;
                self.expected_next_pc1 = u64::MAX;
            }
            self.last_pc_mem_mode = MemCheckMode::Deny;
        } else if (opcode & 0xFFFF_FC1F) == 0xD61F_0000
            || (opcode & 0xFFFF_FC1F) == 0xD63F_0000
            || (opcode & 0xFFFF_FC1F) == 0xD65F_0000
        {
            // 标准 BR Xn / BLR Xn / RET [Xn]：利用已同步的 `self.prev_regs[rn]` 精确预测目标 PC；
            // 若跳转到未追踪区/跳板再返回，则实际恢复 PC != target 自动回退全量 32-reg 批量采样！
            let rn = ((opcode >> 5) & 0x1F) as usize;
            if rn < 31 {
                let target = self.prev_regs[rn];
                self.prev_write_mask = write_mask;
                self.prev_simd_write_mask = 0;
                self.prev_writes_nzcv = false;
                self.expected_next_pc0 = target;
                self.expected_next_pc1 = target;
            } else {
                self.prev_write_mask = FULL_REG_MASK;
                self.prev_simd_write_mask = FULL_REG_MASK;
                self.prev_writes_nzcv = true;
                self.expected_next_pc0 = u64::MAX;
                self.expected_next_pc1 = u64::MAX;
            }
            self.last_pc_mem_mode = MemCheckMode::Deny;
        } else if (opcode & 0xFFC0_0000) == 0xD500_0000 {
            // 系统指令（NOP / DMB / DSB / ISB / MRS / MSR / SYS / PAC Hint 等）
            let next = addr.wrapping_add(4);
            self.prev_write_mask = write_mask;
            self.prev_simd_write_mask = simd_write_mask;
            self.prev_writes_nzcv = writes_nzcv;
            self.expected_next_pc0 = next;
            self.expected_next_pc1 = next;
            self.last_pc_mem_mode = MemCheckMode::CheckPc;
            if is_cache_sync_insn(opcode) {
                self.invalidate_insn_cache();
            }
        } else {
            // SVC / HVC / SMC / BRK / HLT / ERET / PAC 间接分支 / 未知分支编码 -> 保守全量采样
            self.prev_write_mask = FULL_REG_MASK;
            self.prev_simd_write_mask = FULL_REG_MASK;
            self.prev_writes_nzcv = true;
            self.expected_next_pc0 = u64::MAX;
            self.expected_next_pc1 = u64::MAX;
            self.last_pc_mem_mode = MemCheckMode::CheckPc;
        }
    }

    /// 热路径：Unicorn `UC_HOOK_CODE` 回调统一入口（零堆分配、单次原子读、指令缓存 + 靶向寄存器写掩码采样）
    #[inline(always)]
    pub(super) fn on_unicorn_code(&mut self, handle: *mut uc_engine, addr: u64, size: u32) {
        let sw_state = self.switch.load_state_relaxed();
        if (sw_state & 1) == 0 || !self.filter.matches(addr) {
            return;
        }
        let cur_epoch = sw_state >> 1;

        if self.level == TraceLevel::Fast {
            let (opcode, _, _, _) = self.lookup_or_fill_insn(handle, addr, size, false);
            if cur_epoch != self.last_active_epoch {
                self.initialized = false;
                self.simd_initialized = false;
                self.last_active_epoch = cur_epoch;
                self.regs_dirty = true;
                self.simd_dirty = true;
            }
            let seq = self.stats.total_insns;
            self.stats.total_insns += 1;
            self.last_seq_low32 = seq as u32;
            self.last_pc = addr;
            let level_tag = if self.stats.recorded_insns == 0 {
                1u8
            } else {
                0u8
            };
            self.push_idx(TraceRecord {
                pc: addr,
                opcode,
                reg_diff_mask: 0,
                primary_reg_id: 0xFF,
                _reserved: [0, level_tag, 0],
                primary_reg_val: 0,
                seq_low32: seq as u32,
            });
            if is_cache_sync_insn(opcode) {
                self.invalidate_insn_cache();
            }
            return;
        }

        let (opcode, write_mask, simd_write_mask, writes_nzcv) =
            self.lookup_or_fill_insn(handle, addr, size, true);

        if cur_epoch != self.last_active_epoch {
            self.initialized = false;
            self.simd_initialized = false;
            self.last_active_epoch = cur_epoch;
            self.regs_dirty = true;
            self.simd_dirty = true;
        }

        let prev_seq32 = self.last_seq_low32;
        let prev_pc = self.last_pc;
        let pc_matches = addr == self.expected_next_pc0 || addr == self.expected_next_pc1;

        // 可选 NEON/SIMD + NZCV 采样：必须在 GPR RegDeltaExtra（seq32）之前写入 prev_seq32，
        // 严格保持 `.ext` 流按 `seq_low32` 单调递增并归属给刚刚执行完毕的上一条指令；
        // 当 `trace_simd == false` 时单次冷分支跳过，零 FFI 零扩展记录！
        if self.trace_simd && !matches!(self.ext_sink, ExtSink::Disabled) {
            self.sample_simd_and_nzcv(handle, prev_seq32, prev_pc, pc_matches);
        }

        let seq = self.stats.total_insns;
        self.stats.total_insns += 1;
        let seq32 = seq as u32;
        self.last_seq_low32 = seq32;
        self.last_pc = addr;

        let mut diff_mask: u32 = 0;
        let mut primary_reg_id: u8 = 0xFF;
        let mut primary_reg_val: u64 = 0;
        let mut has_ext: u8 = 0;

        if self.initialized {
            let sample_mask = if !self.regs_dirty && pc_matches {
                self.prev_write_mask
            } else {
                FULL_REG_MASK
            };
            self.regs_dirty = false;

            if sample_mask == 0 {
                // 上条指令绝不写 GPR（分支 / 比较 / 非回写存储 / 纯 SIMD），零 FFI！
            } else if sample_mask.is_power_of_two() {
                // 最高频热路径（单目标 ALU / LDR / BL / 回写 STR）：仅 1 次 `uc_reg_read` + 1 次比较，绝不产生 RegDeltaExtra
                let r = sample_mask.trailing_zeros() as usize;
                // SAFETY: `handle` 有效且 `r < 32`
                let cur = unsafe { uc_read_one_reg(handle, r) };
                if cur != self.prev_regs[r] {
                    diff_mask = sample_mask;
                    primary_reg_id = r as u8;
                    primary_reg_val = cur;
                    self.prev_regs[r] = cur;
                }
            } else if sample_mask != FULL_REG_MASK && sample_mask.count_ones() <= 4 {
                // 2..=4 寄存器（LDP / 回写 LDR / 回写 LDP / LDXP / CASP）：单次栈上小批量 `uc_reg_read_batch`
                let mut vals = [0u64; 4];
                let mut idxs = [0u8; 4];
                // SAFETY: `handle` 有效且 `sample_mask.count_ones() <= 4`
                let count =
                    unsafe { uc_read_masked_small(handle, sample_mask, &mut vals, &mut idxs) };
                for k in 0..count {
                    let r = idxs[k] as usize;
                    let cur = vals[k];
                    if cur != self.prev_regs[r] {
                        diff_mask |= 1u32 << r;
                        if primary_reg_id == 0xFF {
                            primary_reg_id = r as u8;
                            primary_reg_val = cur;
                        } else {
                            if !matches!(self.ext_sink, ExtSink::Disabled) {
                                has_ext = 1;
                            }
                            self.push_ext(ExtRecord {
                                seq_low32: seq32,
                                kind: ExtKind::RegDeltaExtra as u8,
                                size_or_reg: r as u8,
                                _pad: [0; 2],
                                addr: 0,
                                value: cur,
                                pc: addr,
                            });
                        }
                        self.prev_regs[r] = cur;
                    }
                }
            } else {
                // 外部事件/跳板返回/跨区跳转/未知指令：单次零分配 32-reg `uc_reg_read_batch`
                let mut cur_regs = [0u64; 32];
                // SAFETY: `handle` 有效
                unsafe { uc_read_all_32_regs(handle, &mut cur_regs) };
                for (i, &cur) in cur_regs.iter().enumerate() {
                    if cur != self.prev_regs[i] {
                        diff_mask |= 1u32 << i;
                        if primary_reg_id == 0xFF {
                            primary_reg_id = i as u8;
                            primary_reg_val = cur;
                        } else {
                            if !matches!(self.ext_sink, ExtSink::Disabled) {
                                has_ext = 1;
                            }
                            self.push_ext(ExtRecord {
                                seq_low32: seq32,
                                kind: ExtKind::RegDeltaExtra as u8,
                                size_or_reg: i as u8,
                                _pad: [0; 2],
                                addr: 0,
                                value: cur,
                                pc: addr,
                            });
                        }
                        self.prev_regs[i] = cur;
                    }
                }
            }
        } else {
            // 首次录制或 `pause -> resume` 恢复首条指令：必须执行全量 32-reg 批量采样以建立完整基线
            let mut cur_regs = [0u64; 32];
            // SAFETY: `handle` 有效
            unsafe { uc_read_all_32_regs(handle, &mut cur_regs) };
            self.prev_regs = cur_regs;
            self.initialized = true;
            self.regs_dirty = false;
            if self.record_entry_regs && self.stats.recorded_insns == 0 {
                for i in [0usize, 1, 2, 3, 4, 5, 6, 7, 31] {
                    let cur = cur_regs[i];
                    diff_mask |= 1u32 << i;
                    if primary_reg_id == 0xFF {
                        primary_reg_id = i as u8;
                        primary_reg_val = cur;
                    } else {
                        if !matches!(self.ext_sink, ExtSink::Disabled) {
                            has_ext = 1;
                        }
                        self.push_ext(ExtRecord {
                            seq_low32: seq32,
                            kind: ExtKind::RegDeltaExtra as u8,
                            size_or_reg: i as u8,
                            _pad: [0; 2],
                            addr: 0,
                            value: cur,
                            pc: addr,
                        });
                    }
                }
            }
        }

        let level_tag = if self.stats.recorded_insns == 0 {
            match self.level {
                TraceLevel::Fast => 1u8,
                TraceLevel::RegDelta => 2u8,
                TraceLevel::Full => 3u8,
            }
        } else {
            0u8
        };

        self.push_idx(TraceRecord {
            pc: addr,
            opcode,
            reg_diff_mask: diff_mask,
            primary_reg_id,
            _reserved: [has_ext, level_tag, 0],
            primary_reg_val,
            seq_low32: seq32,
        });

        self.update_flow_prediction(addr, opcode, write_mask, simd_write_mask, writes_nzcv);
    }

    /// 热路径：极速记录（仅 PC + Opcode，无寄存器采样）
    #[inline(always)]
    pub fn record_fast(&mut self, pc: u64, opcode: u32) {
        let cur_epoch = self.switch.epoch();
        if cur_epoch != self.last_active_epoch {
            self.initialized = false;
            self.last_active_epoch = cur_epoch;
        }

        let seq = self.stats.total_insns;
        self.stats.total_insns += 1;
        self.last_seq_low32 = seq as u32;
        self.last_pc = pc;

        let level_tag = if self.stats.recorded_insns == 0 {
            match self.level {
                TraceLevel::Fast => 1u8,
                TraceLevel::RegDelta => 2u8,
                TraceLevel::Full => 3u8,
            }
        } else {
            0u8
        };

        self.push_idx(TraceRecord {
            pc,
            opcode,
            reg_diff_mask: 0,
            primary_reg_id: 0xFF,
            _reserved: [0, level_tag, 0],
            primary_reg_val: 0,
            seq_low32: seq as u32,
        });
    }

    /// 热路径：增量寄存器记录（零堆分配、零字符串格式化）
    #[inline(always)]
    pub fn record_step(&mut self, pc: u64, opcode: u32, cur_regs: &[u64; 32]) {
        // 若经历过暂停 -> 恢复，则重置寄存器增量基线，避免暂停期间的变化冒充本条指令的增量
        let cur_epoch = self.switch.epoch();
        if cur_epoch != self.last_active_epoch {
            self.initialized = false;
            self.last_active_epoch = cur_epoch;
        }

        let seq = self.stats.total_insns;
        self.stats.total_insns += 1;
        let seq32 = seq as u32;
        self.last_seq_low32 = seq32;
        self.last_pc = pc;

        let mut diff_mask: u32 = 0;
        let mut primary_reg_id: u8 = 0xFF;
        let mut primary_reg_val: u64 = 0;
        let mut has_ext: u8 = 0;

        if self.initialized {
            for (i, &cur) in cur_regs.iter().enumerate() {
                if cur != self.prev_regs[i] {
                    diff_mask |= 1u32 << i;
                    if primary_reg_id == 0xFF {
                        primary_reg_id = i as u8;
                        primary_reg_val = cur;
                    } else {
                        if !matches!(self.ext_sink, ExtSink::Disabled) {
                            has_ext = 1;
                        }
                        self.push_ext(ExtRecord {
                            seq_low32: seq32,
                            kind: ExtKind::RegDeltaExtra as u8,
                            size_or_reg: i as u8,
                            _pad: [0; 2],
                            addr: 0,
                            value: cur,
                            pc,
                        });
                    }
                    self.prev_regs[i] = cur;
                }
            }
        } else {
            self.prev_regs = *cur_regs;
            self.initialized = true;
            // 仅在整条 Trace 的首条指令（recorded_insns == 0）写出入口参数寄存器快照，
            // 避免 pause -> resume 后向暂停前一条指令注入 9 个假增量
            if self.record_entry_regs && self.stats.recorded_insns == 0 {
                for i in [0usize, 1, 2, 3, 4, 5, 6, 7, 31] {
                    let cur = cur_regs[i];
                    diff_mask |= 1u32 << i;
                    if primary_reg_id == 0xFF {
                        primary_reg_id = i as u8;
                        primary_reg_val = cur;
                    } else {
                        if !matches!(self.ext_sink, ExtSink::Disabled) {
                            has_ext = 1;
                        }
                        self.push_ext(ExtRecord {
                            seq_low32: seq32,
                            kind: ExtKind::RegDeltaExtra as u8,
                            size_or_reg: i as u8,
                            _pad: [0; 2],
                            addr: 0,
                            value: cur,
                            pc,
                        });
                    }
                }
            }
        }

        // 记录首条指令的录制级别标记到 `_reserved[1]`（1=Fast, 2=RegDelta, 3=Full），用于离线检测缺失 `.ext`
        let level_tag = if self.stats.recorded_insns == 0 {
            match self.level {
                TraceLevel::Fast => 1u8,
                TraceLevel::RegDelta => 2u8,
                TraceLevel::Full => 3u8,
            }
        } else {
            0u8
        };

        self.push_idx(TraceRecord {
            pc,
            opcode,
            reg_diff_mask: diff_mask,
            primary_reg_id,
            _reserved: [has_ext, level_tag, 0],
            primary_reg_val,
            seq_low32: seq32,
        });
    }

    /// 热路径：记录内存读写事件到扩展流（零堆分配）
    #[inline(always)]
    pub fn record_mem_access(&mut self, is_write: bool, addr: u64, size: usize, value: u64) {
        let kind = if is_write {
            ExtKind::MemWrite
        } else {
            ExtKind::MemRead
        };
        self.push_ext(ExtRecord {
            seq_low32: self.last_seq_low32,
            kind: kind as u8,
            size_or_reg: size.min(255) as u8,
            _pad: [0; 2],
            addr,
            value,
            pc: self.last_pc,
        });
    }

    #[inline(always)]
    fn push_idx(&mut self, record: TraceRecord) {
        match &mut self.sink {
            TraceSink::Memory(buf) => {
                if buf.len() < buf.capacity() {
                    buf.push(record);
                    self.stats.recorded_insns += 1;
                } else {
                    self.stats.dropped_insns += 1;
                }
            }
            TraceSink::Mmap {
                mmap,
                max_records,
                written,
                ..
            } => {
                if *written < *max_records {
                    let offset = *written * size_of::<TraceRecord>();
                    // SAFETY: offset + size_of::<TraceRecord>() <= mmap.len()，unaligned 写入 packed 结构
                    unsafe {
                        let dst = mmap.as_mut_ptr().add(offset) as *mut TraceRecord;
                        ptr::write_unaligned(dst, record);
                    }
                    *written += 1;
                    self.stats.recorded_insns += 1;
                } else {
                    self.stats.dropped_insns += 1;
                }
            }
        }
    }

    #[inline(always)]
    fn push_ext(&mut self, record: ExtRecord) {
        match &mut self.ext_sink {
            ExtSink::Disabled => {}
            ExtSink::Memory(buf) => {
                if buf.len() < buf.capacity() {
                    buf.push(record);
                    self.stats.recorded_ext += 1;
                } else {
                    self.stats.dropped_ext += 1;
                }
            }
            ExtSink::Mmap {
                mmap,
                max_records,
                written,
                ..
            } => {
                if *written < *max_records {
                    let offset = *written * size_of::<ExtRecord>();
                    // SAFETY: offset + size_of::<ExtRecord>() <= mmap.len()
                    unsafe {
                        let dst = mmap.as_mut_ptr().add(offset) as *mut ExtRecord;
                        ptr::write_unaligned(dst, record);
                    }
                    *written += 1;
                    self.stats.recorded_ext += 1;
                } else {
                    self.stats.dropped_ext += 1;
                }
            }
        }
    }

    /// 记录 HLE 跳板内存/分配事件到 `trace.ext`（未激活、`Disabled`、`Fast` 级或尚无已记录指令时零开销短路）
    #[inline]
    pub fn record_hle_event(&mut self, ev: HleOpEvent) {
        if !self.is_active()
            || self.level == TraceLevel::Fast
            || matches!(self.ext_sink, ExtSink::Disabled)
            || !self.has_current_epoch_step()
        {
            return;
        }
        let seq = self.last_seq_low32;
        let pc = if ev.caller_pc != 0 {
            ev.caller_pc
        } else {
            self.last_pc
        };
        match ev.kind {
            ExtKind::HleMemcpy => {
                // 原子保证 HleMemcpy + HleMeta 成对落盘，避免仅写半条留下孤儿记录
                if self.ext_remaining_capacity() < 2 {
                    self.stats.dropped_ext += 2;
                    return;
                }
                self.push_ext(ExtRecord {
                    seq_low32: seq,
                    kind: ExtKind::HleMemcpy as u8,
                    size_or_reg: ev.subop_or_byte,
                    _pad: [0; 2],
                    addr: ev.dst,
                    value: ev.src,
                    pc,
                });
                self.push_ext(ExtRecord {
                    seq_low32: seq,
                    kind: ExtKind::HleMeta as u8,
                    size_or_reg: ev.subop_or_byte,
                    _pad: [0; 2],
                    addr: ev.dst,
                    value: ev.len,
                    pc,
                });
            }
            ExtKind::HleMemset => {
                self.push_ext(ExtRecord {
                    seq_low32: seq,
                    kind: ExtKind::HleMemset as u8,
                    size_or_reg: ev.subop_or_byte,
                    _pad: [ev.aux_subop, 0],
                    addr: ev.dst,
                    value: ev.len,
                    pc,
                });
            }
            ExtKind::HleMalloc => {
                self.push_ext(ExtRecord {
                    seq_low32: seq,
                    kind: ExtKind::HleMalloc as u8,
                    size_or_reg: ev.subop_or_byte,
                    _pad: [0; 2],
                    addr: ev.dst,
                    value: ev.len,
                    pc,
                });
            }
            ExtKind::HleFree => {
                self.push_ext(ExtRecord {
                    seq_low32: seq,
                    kind: ExtKind::HleFree as u8,
                    size_or_reg: 0,
                    _pad: [0; 2],
                    addr: ev.dst,
                    value: 0,
                    pc,
                });
            }
            ExtKind::HleSource => {
                let need_meta = ev.dst != 0 && ev.len > 255;
                if need_meta && self.ext_remaining_capacity() < 2 {
                    self.stats.dropped_ext += 2;
                    return;
                }
                self.push_ext(ExtRecord {
                    seq_low32: seq,
                    kind: ExtKind::HleSource as u8,
                    size_or_reg: ev.subop_or_byte,
                    _pad: [ev.len.min(255) as u8, ev.aux_subop],
                    addr: ev.dst,
                    value: ev.src,
                    pc,
                });
                if need_meta {
                    self.push_ext(ExtRecord {
                        seq_low32: seq,
                        kind: ExtKind::HleMeta as u8,
                        size_or_reg: 0,
                        _pad: [0; 2],
                        addr: ev.dst,
                        value: ev.len,
                        pc,
                    });
                }
            }
            _ => {}
        }
    }

    /// 将 HLE `memcpy`/`memmove`/`realloc_copy` 写入目标地址的真实字节内容按 8/4/2/1 字节粒度
    /// 同步记为 `ExtKind::MemWrite`（仅 `TraceLevel::Full` 生效，带 `caller_pc` 与 `EXT_MEM_FLAG_FROM_HLE` 标记），
    /// 使离线 `strings`/`mem`/`find`/`decompile` 均能直接看到 `.rodata` 或宿主原生源缓冲的真实内容。
    pub fn record_mem_write_slice(&mut self, dst: u64, data: &[u8], caller_pc: u64) {
        if !self.is_active()
            || self.level != TraceLevel::Full
            || matches!(self.ext_sink, ExtSink::Disabled)
            || !self.has_current_epoch_step()
            || data.is_empty()
        {
            return;
        }
        let seq = self.last_seq_low32;
        let pc = if caller_pc != 0 {
            caller_pc
        } else {
            self.last_pc
        };
        let total = data.len().min(MAX_HLE_MEM_WRITE_PAYLOAD_BYTES);
        let mut off = 0usize;
        while off < total {
            let rem = total - off;
            let chunk = if rem >= 8 {
                8
            } else if rem >= 4 {
                4
            } else if rem >= 2 {
                2
            } else {
                1
            };
            if self.ext_remaining_capacity() == 0 {
                self.stats.dropped_ext += rem.div_ceil(8) as u64;
                break;
            }
            let mut raw = [0u8; 8];
            raw[..chunk].copy_from_slice(&data[off..off + chunk]);
            self.push_ext(ExtRecord {
                seq_low32: seq,
                kind: ExtKind::MemWrite as u8,
                size_or_reg: chunk as u8,
                _pad: [EXT_MEM_FLAG_FROM_HLE, 0],
                addr: dst.wrapping_add(off as u64),
                value: u64::from_le_bytes(raw),
                pc,
            });
            off += chunk;
        }
    }

    /// 将 HLE `memset`/`bzero`/`calloc_zero` 的填充内容按 8/4/2/1 字节粒度同步记为 `ExtKind::MemWrite`（仅 `TraceLevel::Full` 生效，带 `caller_pc`）
    pub fn record_mem_fill_bytes(&mut self, dst: u64, fill: u8, len: usize, caller_pc: u64) {
        if !self.is_active()
            || self.level != TraceLevel::Full
            || matches!(self.ext_sink, ExtSink::Disabled)
            || !self.has_current_epoch_step()
            || len == 0
        {
            return;
        }
        let seq = self.last_seq_low32;
        let pc = if caller_pc != 0 {
            caller_pc
        } else {
            self.last_pc
        };
        let total = len.min(MAX_HLE_MEM_WRITE_PAYLOAD_BYTES);
        let fill8 = u64::from_le_bytes([fill; 8]);
        let mut off = 0usize;
        while off < total {
            let rem = total - off;
            let chunk = if rem >= 8 {
                8
            } else if rem >= 4 {
                4
            } else if rem >= 2 {
                2
            } else {
                1
            };
            if self.ext_remaining_capacity() == 0 {
                self.stats.dropped_ext += rem.div_ceil(8) as u64;
                break;
            }
            let val = if chunk == 8 {
                fill8
            } else {
                fill8 & ((1u64 << (chunk * 8)) - 1)
            };
            self.push_ext(ExtRecord {
                seq_low32: seq,
                kind: ExtKind::MemWrite as u8,
                size_or_reg: chunk as u8,
                _pad: [EXT_MEM_FLAG_FROM_HLE, 0],
                addr: dst.wrapping_add(off as u64),
                value: val,
                pc,
            });
            off += chunk;
        }
    }

    /// 若使用 mmap 后端，主动刷新脏页到磁盘
    pub fn flush(&self) -> EmuResult<()> {
        if let TraceSink::Mmap { mmap, .. } = &self.sink {
            mmap.flush()?;
        }
        if let ExtSink::Mmap { mmap, .. } = &self.ext_sink {
            mmap.flush()?;
        }
        Ok(())
    }

    /// 刷盘、解除内存映射并将 `.idx` / `.ext` 文件精确截断至实际写入字节数（消除尾部零填充）
    pub fn finalize(&mut self) -> EmuResult<()> {
        let prev = self.take_pending_fast_block_unreleased();
        if !prev.is_empty() {
            let cur_sw_state = self.switch.load_state_relaxed();
            if (cur_sw_state & 1) != 0 && prev.slab_off != u32::MAX {
                self.commit_fast_range(
                    ptr::null_mut(),
                    prev.pc,
                    prev.end_pc(),
                    prev.slab_off,
                    false,
                    cur_sw_state >> 1,
                );
            }
            self.release_pending_fast_block();
        }
        if !self.truncation_warned && (self.stats.dropped_insns > 0 || self.stats.dropped_ext > 0) {
            self.truncation_warned = true;
            tracing::warn!(
                target: "runidbg::trace",
                recorded_insns = self.stats.recorded_insns,
                dropped_insns = self.stats.dropped_insns,
                recorded_ext = self.stats.recorded_ext,
                dropped_ext = self.stats.dropped_ext,
                "Trace 缓冲区容量耗尽并发生截断！请增大 trace.start({{ capacity }}) 后重抓"
            );
        }
        self.flush()?;
        if matches!(self.sink, TraceSink::Mmap { .. }) {
            let old = std::mem::replace(&mut self.sink, TraceSink::Memory(Vec::new()));
            if let TraceSink::Mmap {
                path,
                mmap,
                written,
                ..
            } = old
            {
                drop(mmap);
                let exact_len = (written * size_of::<TraceRecord>()) as u64;
                let file = OpenOptions::new().write(true).open(&path)?;
                file.set_len(exact_len)?;
                if !self.modules.is_empty() {
                    if let Err(e) = write_modules_sidecar(&path, &self.modules) {
                        tracing::warn!(
                            target: "runidbg::trace",
                            path = %path.display(),
                            error = %e,
                            "写出伴生 .modules 模块表失败"
                        );
                    }
                }
            }
        }
        if matches!(self.ext_sink, ExtSink::Mmap { .. }) {
            let old = std::mem::replace(&mut self.ext_sink, ExtSink::Disabled);
            if let ExtSink::Mmap {
                path,
                mmap,
                written,
                ..
            } = old
            {
                drop(mmap);
                let exact_len = (written * size_of::<ExtRecord>()) as u64;
                let file = OpenOptions::new().write(true).open(&path)?;
                file.set_len(exact_len)?;
            }
        }
        Ok(())
    }

    /// 获取已记录的内存主索引切片（仅 Memory 后端有效）
    pub fn records(&self) -> &[TraceRecord] {
        match &self.sink {
            TraceSink::Memory(buf) => buf.as_slice(),
            TraceSink::Mmap { .. } => &[],
        }
    }

    /// 获取已记录的内存扩展事件切片（仅 Memory 后端有效）
    pub fn ext_records(&self) -> &[ExtRecord] {
        match &self.ext_sink {
            ExtSink::Memory(buf) => buf.as_slice(),
            _ => &[],
        }
    }

    /// 重置内存模式 Tracer 状态以便在池化引擎中复用到下一次调用（保留已分配容量，零重新分配）
    pub fn reset_in_memory(&mut self) {
        if let TraceSink::Memory(buf) = &mut self.sink {
            buf.clear();
        }
        if let ExtSink::Memory(buf) = &mut self.ext_sink {
            buf.clear();
        }
        self.prev_regs = [0u64; 32];
        self.initialized = false;
        self.last_active_epoch = self.switch.epoch();
        self.last_seq_low32 = 0;
        self.last_pc = 0;
        self.truncation_warned = false;
        self.regs_dirty = true;
        self.prev_write_mask = FULL_REG_MASK;
        self.simd_initialized = false;
        self.simd_dirty = true;
        self.prev_simd_write_mask = FULL_REG_MASK;
        self.prev_writes_nzcv = true;
        self.prev_nzcv = 0;
        self.expected_next_pc0 = u64::MAX;
        self.expected_next_pc1 = u64::MAX;
        self.last_pc_mem_mode = MemCheckMode::CheckPc;
        self.take_pending_fast_block();
        self.finish_deferred_slab_reset();
        self.stats = TraceStats::default();
    }

    /// 直接将当前已录制的 `.idx` / `.ext` 缓冲打包压缩为 `.rtrace` 单文件归档字节流
    /// （供进程内混合执行引擎 / Zygisk Companion 直接通过内存或 FD 落盘，无需临时文件）
    pub fn to_rtrace_bytes(
        &self,
        opts: &TraceArchivePackOptions,
    ) -> EmuResult<(Vec<u8>, TraceArchiveInfo)> {
        let idx_bytes: &[u8] = match &self.sink {
            TraceSink::Memory(buf) => {
                // SAFETY: TraceRecord 为 #[repr(C, packed)] 定长 POD 结构，无填充字节，切片生命周期与 self 绑定
                unsafe {
                    std::slice::from_raw_parts(
                        buf.as_ptr() as *const u8,
                        buf.len() * size_of::<TraceRecord>(),
                    )
                }
            }
            TraceSink::Mmap { mmap, written, .. } => {
                &mmap[..(*written * size_of::<TraceRecord>()).min(mmap.len())]
            }
        };
        let ext_bytes: Option<&[u8]> = match &self.ext_sink {
            ExtSink::Disabled => None,
            ExtSink::Memory(buf) => {
                // SAFETY: ExtRecord 为 #[repr(C, packed)] 定长 POD 结构，无填充字节
                Some(unsafe {
                    std::slice::from_raw_parts(
                        buf.as_ptr() as *const u8,
                        buf.len() * size_of::<ExtRecord>(),
                    )
                })
            }
            ExtSink::Mmap { mmap, written, .. } => {
                Some(&mmap[..(*written * size_of::<ExtRecord>()).min(mmap.len())])
            }
        };
        if opts.modules.is_empty() && !self.modules.is_empty() {
            let mut merged = opts.clone();
            merged.modules = self.modules.clone();
            return TraceArchive::pack_slices_to_vec(idx_bytes, ext_bytes, None, &merged);
        }
        TraceArchive::pack_slices_to_vec(idx_bytes, ext_bytes, None, opts)
    }

    pub fn decode_record(record: &TraceRecord) -> String {
        decode_trace_record(record)
    }

    pub fn format_ext_record(ext: &ExtRecord) -> String {
        format_ext_record(ext)
    }
}

impl Drop for BinaryTracer {
    fn drop(&mut self) {
        let _ = self.finalize();
    }
}
