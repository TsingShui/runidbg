use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::fs::OpenOptions;
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use memmap2::MmapMut;
use unicorn_engine::hook::sys::{
    uc_engine, uc_error, uc_mem_read, uc_reg_read, uc_reg_read_batch,
};
use unicorn_engine::unicorn_const::{HookType, MemType};
use unicorn_engine::{RegisterARM64, UcHookId, Unicorn};

use crate::error::EmuResult;
use crate::tracer::analysis::{write_modules_sidecar, TraceModuleInfo};
use crate::tracer::archive::{TraceArchive, TraceArchiveInfo, TraceArchivePackOptions};
use crate::tracer::record::{
    decode_trace_record, format_ext_record, ExtKind, ExtRecord, HleOpEvent, TraceFilter,
    TraceLevel, TraceRecord, TraceStats, EXT_MEM_FLAG_FROM_HLE,
};

/// 单次 HLE `memcpy`/`memmove`/`memset` 拆分为 `ExtKind::MemWrite` 载荷记录的最大字节数（4 KiB = 最多 512 条 ExtRecord），
/// 完整覆盖字符串/密钥/结构体/协议载荷，同时防止超大 `memset`/`memcpy` 冲爆 `.ext` 缓冲。
pub const MAX_HLE_MEM_WRITE_PAYLOAD_BYTES: usize = 4096;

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

/// 直接映射指令缓存槽位数（65,536 × 24B = 1.5 MiB，按需懒分配；覆盖 256 KiB 连续 ARM64 代码零冲突）
const INSN_CACHE_SIZE: usize = 65_536;
const INSN_CACHE_MASK: usize = INSN_CACHE_SIZE - 1;

/// `InsnCacheEntry.flags` bit 0：该指令可能改写 `PSTATE.NZCV` 条件标志位
const INSN_FLAG_WRITES_NZCV: u32 = 1 << 0;

/// `TraceLevel::Fast` 基本块缓存槽位数（16,384 × 16B = 256 KiB，按需懒分配；单次查表命中整块连续机器码）
const FAST_BLOCK_CACHE_SIZE: usize = 16_384;
const FAST_BLOCK_CACHE_MASK: usize = FAST_BLOCK_CACHE_SIZE - 1;
/// `TraceLevel::Fast` 机器码连续 Slab 上限（524,288 × 4B = 2 MiB，超出后安全重置）
const MAX_FAST_OPCODE_SLAB: usize = 524_288;
const FAST_BLOCK_FLAG_CACHE_SYNC: u32 = 1u32 << 31;
const FAST_BLOCK_FLAG_WHOLE_ACCEPTED: u32 = 1u32 << 30;
const FAST_BLOCK_FLAG_FAST_COMMIT: u32 =
    FAST_BLOCK_FLAG_CACHE_SYNC | FAST_BLOCK_FLAG_WHOLE_ACCEPTED;
const FAST_BLOCK_LEN_MASK: u32 = 0x3FFF_FFFF;

#[cfg(target_endian = "little")]
const _: () = {
    assert!(std::mem::size_of::<TraceRecord>() == 32);
    assert!(std::mem::offset_of!(TraceRecord, pc) == 0);
    assert!(std::mem::offset_of!(TraceRecord, opcode) == 8);
    assert!(std::mem::offset_of!(TraceRecord, reg_diff_mask) == 12);
    assert!(std::mem::offset_of!(TraceRecord, primary_reg_id) == 16);
    assert!(std::mem::offset_of!(TraceRecord, _reserved) == 17);
    assert!(std::mem::offset_of!(TraceRecord, primary_reg_val) == 20);
    assert!(std::mem::offset_of!(TraceRecord, seq_low32) == 28);
};

/// 保守全量寄存器写掩码：强制下一步执行单次零分配 32-reg `uc_reg_read_batch`
const FULL_REG_MASK: u32 = u32::MAX;

/// 24 字节紧凑直接映射指令缓存槽
#[derive(Clone, Copy)]
#[repr(C)]
struct InsnCacheEntry {
    /// 已缓存指令地址（`u64::MAX` 表示空槽位）
    pc: u64,
    /// ARM64 32-bit 小端机器码
    opcode: u32,
    /// Sound GPR 写掩码：bit `0..=30` = X0..=X30，bit `31` = SP；`FULL_REG_MASK` = 保守全量采样
    write_mask: u32,
    /// Sound NEON/SIMD 写掩码：bit `0..=31` = Q0..=Q31；`FULL_REG_MASK` = 保守全量采样
    simd_write_mask: u32,
    /// 指令标志位：bit 0 = `INSN_FLAG_WRITES_NZCV`
    flags: u32,
}

impl InsnCacheEntry {
    const EMPTY: Self = Self {
        pc: u64::MAX,
        opcode: 0,
        write_mask: FULL_REG_MASK,
        simd_write_mask: FULL_REG_MASK,
        flags: INSN_FLAG_WRITES_NZCV,
    };

    #[inline(always)]
    const fn writes_nzcv(self) -> bool {
        (self.flags & INSN_FLAG_WRITES_NZCV) != 0
    }
}

/// `TraceLevel::Fast` 基本块直接映射缓存槽与挂起待提交槽（紧凑 16 字节，零每指令 tag 校验）
///
/// - `len_and_flags == 0` 表示空槽位 / 无挂起块；
/// - bits `0..30`: TB 指令数（`size >> 2`）；
/// - bit `30` (`FAST_BLOCK_FLAG_WHOLE_ACCEPTED`): 整块完全落在 `FastRangeSet` 内，无需逐条/区间裁剪；
/// - bit `31` (`FAST_BLOCK_FLAG_CACHE_SYNC`): 块内包含 `ISB`/`IC`/`DC` 缓存同步指令。
#[derive(Clone, Copy, Debug)]
#[repr(C)]
struct FastBlockEntry {
    /// TB / 子段起始地址（`u64::MAX` 表示空槽位）
    pc: u64,
    /// 在 `fast_opcode_slab` 中的起始索引（`u32::MAX` 表示暂停态未填充）
    slab_off: u32,
    /// 低 30 位指令数 + bit30 整块放行标记 + bit31 缓存同步标记
    len_and_flags: u32,
}

impl FastBlockEntry {
    const EMPTY: Self = Self {
        pc: u64::MAX,
        slab_off: u32::MAX,
        len_and_flags: 0,
    };

    #[inline(always)]
    const fn is_empty(self) -> bool {
        self.len_and_flags == 0
    }

    #[inline(always)]
    const fn insn_count(self) -> usize {
        (self.len_and_flags & FAST_BLOCK_LEN_MASK) as usize
    }

    #[inline(always)]
    const fn end_pc(self) -> u64 {
        self.pc.wrapping_add(((self.len_and_flags & FAST_BLOCK_LEN_MASK) as u64) << 2)
    }

    #[inline(always)]
    const fn has_cache_sync(self) -> bool {
        (self.len_and_flags & FAST_BLOCK_FLAG_CACHE_SYNC) != 0
    }
}

/// 可在同进程单线程 `ThreadTracePool` 全部每线程 `BinaryTracer` 间零锁共享的指令/基本块解码缓存。
///
/// 避免多线程场景下每个线程各自重复分配 1.5 MiB `insn_cache` / 256 KiB `fast_block_cache`，
/// 并使 `ThreadTracePool::invalidate_all_insn_caches` / `invalidate_all_insn_range` 降至 O(1)。
pub(crate) struct SharedCodeCache {
    insn_cache: Box<[InsnCacheEntry]>,
    cached_pc_min: u64,
    cached_pc_max: u64,
    fast_block_cache: Box<[FastBlockEntry]>,
    fast_opcode_slab: Vec<u32>,
    slab_reset_pending: bool,
    /// 共享此缓存的 Tracer 中当前持有非空 `pending_fast_block` 的计数（维护 `slab_reset_pending` 不变量）
    pending_block_count: u32,
}

impl SharedCodeCache {
    fn new() -> Self {
        Self {
            insn_cache: Box::new([]),
            cached_pc_min: u64::MAX,
            cached_pc_max: 0,
            fast_block_cache: Box::new([]),
            fast_opcode_slab: Vec::new(),
            slab_reset_pending: false,
            pending_block_count: 0,
        }
    }

    #[inline]
    fn ensure_insn_cache(&mut self) {
        if self.insn_cache.is_empty() {
            self.insn_cache = vec![InsnCacheEntry::EMPTY; INSN_CACHE_SIZE].into_boxed_slice();
            self.cached_pc_min = u64::MAX;
            self.cached_pc_max = 0;
        }
    }

    #[inline]
    fn ensure_fast_block_cache(&mut self) {
        if self.fast_block_cache.is_empty() {
            self.fast_block_cache =
                vec![FastBlockEntry::EMPTY; FAST_BLOCK_CACHE_SIZE].into_boxed_slice();
            if self.fast_opcode_slab.capacity() < 4096 {
                self.fast_opcode_slab.reserve(4096);
            }
        }
    }

    #[inline]
    fn invalidate_fast_blocks_only(&mut self) {
        if !self.fast_block_cache.is_empty() {
            self.fast_block_cache.fill(FastBlockEntry::EMPTY);
            if self.pending_block_count == 0 {
                self.fast_opcode_slab.clear();
                self.slab_reset_pending = false;
            } else {
                self.slab_reset_pending = true;
            }
        }
    }

    #[inline]
    pub(crate) fn invalidate_all(&mut self) {
        if (self.insn_cache.is_empty() && self.fast_block_cache.is_empty())
            || self.cached_pc_min > self.cached_pc_max
        {
            return;
        }
        if !self.insn_cache.is_empty() {
            self.insn_cache.fill(InsnCacheEntry::EMPTY);
        }
        if !self.fast_block_cache.is_empty() {
            self.fast_block_cache.fill(FastBlockEntry::EMPTY);
            if self.pending_block_count == 0 {
                self.fast_opcode_slab.clear();
                self.slab_reset_pending = false;
            } else {
                // 延迟到当前挂起块提交后再清空 Slab，确保正在执行的 TB 保留 SMC 前的真实指令码
                self.slab_reset_pending = true;
            }
        }
        self.cached_pc_min = u64::MAX;
        self.cached_pc_max = 0;
    }

    #[inline(always)]
    pub(crate) fn invalidate_range(&mut self, addr: u64, size: usize) {
        if size == 0 {
            return;
        }
        let end = addr.saturating_add(size as u64);
        if end <= self.cached_pc_min || addr > self.cached_pc_max.saturating_add(3) {
            return;
        }
        self.invalidate_range_slow(addr, size);
    }

    #[cold]
    fn invalidate_range_slow(&mut self, addr: u64, size: usize) {
        if self.insn_cache.is_empty() && self.fast_block_cache.is_empty() {
            return;
        }
        if size > 4096 {
            self.invalidate_all();
            return;
        }
        // 基本块缓存按 TB 起始 PC 索引，区间写入可能命中 TB 中部 -> 整表保守失效（仅 SMC/热补丁冷路径触发）
        if !self.fast_block_cache.is_empty() {
            self.fast_block_cache.fill(FastBlockEntry::EMPTY);
            if self.pending_block_count == 0 {
                self.fast_opcode_slab.clear();
                self.slab_reset_pending = false;
            } else {
                self.slab_reset_pending = true;
            }
        }
        if !self.insn_cache.is_empty() {
            let end = addr.saturating_add(size as u64);
            let mut p = addr & !3u64;
            let last = end.saturating_sub(1) & !3u64;
            while p <= last {
                let idx = ((p >> 2) as usize) & INSN_CACHE_MASK;
                if self.insn_cache[idx].pc == p {
                    self.insn_cache[idx].pc = u64::MAX;
                }
                match p.checked_add(4) {
                    Some(next) => p = next,
                    None => break,
                }
            }
        }
    }

    #[inline(always)]
    fn finish_deferred_slab_reset(&mut self) {
        if self.slab_reset_pending && self.pending_block_count == 0 {
            self.slab_reset_pending = false;
            if !self.fast_block_cache.is_empty() {
                self.fast_block_cache.fill(FastBlockEntry::EMPTY);
            }
            self.fast_opcode_slab.clear();
        }
    }
}

/// 零锁、零热路径原子开销的共享指令缓存句柄。
///
/// 安全性不变量：
/// - 共享同一 `SharedCodeCacheHandle` 的全部 `BinaryTracer` 均隶属于单个单线程 `AndroidEmulator` /
///   `ThreadTracePool`，在执行回调及管理调用中严格顺序访问；
/// - 任何从 `ThreadTracePool` 卸载或拆出独立所有权的 `BinaryTracer`（如 `finalize_all` / `into_map`）
///   都会调用 `BinaryTracer::detach_shared_code_cache()` 替换为全新私有的空 `SharedCodeCacheHandle`，
///   确保绝不会有两个独立拥有的 `BinaryTracer` 在不同线程间共享同一 `UnsafeCell`。
#[derive(Clone)]
pub(crate) struct SharedCodeCacheHandle {
    inner: Arc<UnsafeCell<SharedCodeCache>>,
}

// SAFETY: 见上方安全性不变量说明。
unsafe impl Send for SharedCodeCacheHandle {}
// SAFETY: 见上方安全性不变量说明。
unsafe impl Sync for SharedCodeCacheHandle {}

impl SharedCodeCacheHandle {
    #[allow(clippy::arc_with_non_send_sync)]
    pub(crate) fn new() -> Self {
        Self {
            inner: Arc::new(UnsafeCell::new(SharedCodeCache::new())),
        }
    }

    #[inline(always)]
    pub(crate) fn get(&self) -> &SharedCodeCache {
        // SAFETY: 同一句柄下的所有访问均单线程顺序执行，且 `&self` 仅提供只读视图。
        unsafe { &*self.inner.get() }
    }

    #[inline(always)]
    pub(crate) fn get_mut(&mut self) -> &mut SharedCodeCache {
        // SAFETY: 同一句柄下的所有访问均单线程顺序执行，`&mut self` 保证当前独占可变访问。
        unsafe { &mut *self.inner.get() }
    }

    #[inline(always)]
    fn inc_pending_blocks(&mut self) {
        let c = self.get_mut();
        c.pending_block_count = c.pending_block_count.saturating_add(1);
    }

    #[inline(always)]
    fn dec_pending_blocks(&mut self) {
        let c = self.get_mut();
        c.pending_block_count = c.pending_block_count.saturating_sub(1);
    }

    #[inline(always)]
    pub(crate) fn invalidate_all(&mut self) {
        self.get_mut().invalidate_all();
    }

    #[inline(always)]
    pub(crate) fn invalidate_range(&mut self, addr: u64, size: usize) {
        self.get_mut().invalidate_range(addr, size);
    }

    #[cfg(test)]
    pub(crate) fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}

/// 预计算的 `filter ∩ hook_ranges` 闭区间集合，支持 O(1) 整块 TB 放行与非对齐边界精确裁剪
#[derive(Clone, Debug)]
enum FastRangeSet {
    All,
    Empty,
    Single(u64, u64),
    Multi(Vec<(u64, u64)>),
}

impl FastRangeSet {
    fn build(filter: &TraceFilter, hook_ranges: &[(u64, u64)]) -> Self {
        let filter_raw = filter.allow_ranges();
        let filter_all = filter_raw.is_empty();
        let hook_all = hook_ranges.is_empty();

        if filter_all && hook_all {
            return Self::All;
        }

        let f_merged: Vec<(u64, u64)> = if filter_all {
            vec![(0, u64::MAX)]
        } else {
            let m = merge_allow_ranges_for_unicorn(filter_raw);
            if m.is_empty() {
                return Self::Empty;
            }
            m
        };

        let h_merged: Vec<(u64, u64)> = if hook_all {
            vec![(0, u64::MAX)]
        } else {
            let mut valid: Vec<(u64, u64)> = hook_ranges
                .iter()
                .copied()
                .filter(|&(b, e)| b <= e)
                .collect();
            if valid.is_empty() {
                vec![(0, u64::MAX)]
            } else {
                valid.sort_unstable();
                let mut out: Vec<(u64, u64)> = Vec::with_capacity(valid.len());
                let (mut cs, mut ce) = valid[0];
                for (s, e) in valid.into_iter().skip(1) {
                    if s <= ce.saturating_add(1) {
                        ce = ce.max(e);
                    } else {
                        out.push((cs, ce));
                        cs = s;
                        ce = e;
                    }
                }
                out.push((cs, ce));
                out
            }
        };

        let mut out: Vec<(u64, u64)> = Vec::new();
        let (mut i, mut j) = (0usize, 0usize);
        while i < f_merged.len() && j < h_merged.len() {
            let (fs, fe) = f_merged[i];
            let (hs, he) = h_merged[j];
            let lo = fs.max(hs);
            let hi = fe.min(he);
            if lo <= hi {
                out.push((lo, hi));
            }
            if fe < he {
                i += 1;
            } else {
                j += 1;
            }
        }

        match out.len() {
            0 => Self::Empty,
            1 => {
                let (lo, hi) = out[0];
                if lo == 0 && hi == u64::MAX {
                    Self::All
                } else {
                    Self::Single(lo, hi)
                }
            }
            _ => Self::Multi(out),
        }
    }

    #[inline(always)]
    fn is_disjoint(&self, start_pc: u64, end_pc: u64) -> bool {
        let last_pc = end_pc.wrapping_sub(4);
        match self {
            Self::All => false,
            Self::Empty => true,
            Self::Single(lo, hi) => last_pc < *lo || start_pc > *hi,
            Self::Multi(ranges) => !ranges.iter().any(|&(lo, hi)| last_pc >= lo && start_pc <= hi),
        }
    }

    #[inline(always)]
    fn contains_whole(&self, start_pc: u64, end_pc: u64) -> bool {
        let last_pc = end_pc.wrapping_sub(4);
        match self {
            Self::All => true,
            Self::Empty => false,
            Self::Single(lo, hi) => start_pc >= *lo && last_pc <= *hi,
            Self::Multi(ranges) => ranges.iter().any(|&(lo, hi)| start_pc >= lo && last_pc <= hi),
        }
    }
}

/// 将半开 ARM64 指令段 `[start_pc, end_pc)` 裁剪到闭区间 `[lo, hi]`，返回 `(sub_start, skip_insns, count)`
#[inline(always)]
fn clamp_block_to_single_range(
    start_pc: u64,
    end_pc: u64,
    lo: u64,
    hi: u64,
) -> Option<(u64, usize, usize)> {
    let n_insns = ((end_pc - start_pc) >> 2) as usize;
    if n_insns == 0 {
        return None;
    }
    let last_pc = end_pc - 4;
    if start_pc >= lo && last_pc <= hi {
        return Some((start_pc, 0, n_insns));
    }
    if last_pc < lo || start_pc > hi {
        return None;
    }
    let skip = if start_pc < lo {
        (lo - start_pc).div_ceil(4) as usize
    } else {
        0
    };
    let max_idx = (((hi - start_pc) >> 2) as usize).min(n_insns - 1);
    if skip > max_idx {
        return None;
    }
    let count = max_idx - skip + 1;
    let sub_start = start_pc.wrapping_add((skip as u64) << 2);
    Some((sub_start, skip, count))
}

/// 按 4×u64 宽存储批量写出 `TraceLevel::Fast` 记录（AArch64 上编译为每条记录 2 条 `STP` 指令）
#[inline(always)]
unsafe fn write_fast_records_raw(
    dst: *mut TraceRecord,
    src: *const u32,
    start_pc: u64,
    seq_base: u32,
    to_write: usize,
    is_first_record: bool,
) {
    #[cfg(target_endian = "little")]
    {
        let out = dst.cast::<[u64; 4]>();
        let mut pc = start_pc;
        let mut seq = seq_base;
        let mut i = 0usize;
        while i < to_write {
            let opcode = *src.add(i);
            let words = [pc, u64::from(opcode), 0xFFu64, u64::from(seq) << 32];
            ptr::write_unaligned(out.add(i), words);
            pc = pc.wrapping_add(4);
            seq = seq.wrapping_add(1);
            i += 1;
        }
        if is_first_record {
            ptr::write_unaligned(dst.cast::<u64>().add(2), 0x0001_00FFu64);
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut pc = start_pc;
        let mut seq = seq_base;
        let mut i = 0usize;
        while i < to_write {
            let opcode = *src.add(i);
            ptr::write_unaligned(
                dst.add(i),
                TraceRecord {
                    pc,
                    opcode,
                    reg_diff_mask: 0,
                    primary_reg_id: 0xFF,
                    _reserved: [0, 0, 0],
                    primary_reg_val: 0,
                    seq_low32: seq,
                },
            );
            pc = pc.wrapping_add(4);
            seq = seq.wrapping_add(1);
            i += 1;
        }
        if is_first_record {
            let mut first = ptr::read_unaligned(dst);
            first._reserved[1] = 1u8;
            ptr::write_unaligned(dst, first);
        }
    }
}

/// 批量零分支向主索引流写入 `TraceLevel::Fast` 连续指令记录
#[inline(always)]
fn push_fast_records_bulk(
    sink: &mut TraceSink,
    stats: &mut TraceStats,
    last_seq_low32: &mut u32,
    last_pc: &mut u64,
    start_pc: u64,
    opcodes: &[u32],
) {
    let n = opcodes.len();
    if n == 0 {
        return;
    }
    let seq_base = stats.total_insns;
    stats.total_insns += n as u64;
    *last_seq_low32 = seq_base.wrapping_add((n - 1) as u64) as u32;
    *last_pc = start_pc.wrapping_add(((n - 1) as u64) << 2);

    let is_first_record = stats.recorded_insns == 0;
    match sink {
        TraceSink::Mmap {
            mmap,
            max_records,
            written,
            ..
        } => {
            let avail = max_records.saturating_sub(*written);
            let to_write = n.min(avail);
            let dropped = n - to_write;
            if to_write > 0 {
                let offset = *written * size_of::<TraceRecord>();
                // SAFETY: `(*written + to_write) * size_of::<TraceRecord>() <= mmap.len()`，
                // `opcodes.len() >= to_write`，通过 `write_unaligned` 安全批量写入 packed 结构。
                unsafe {
                    let dst = mmap.as_mut_ptr().add(offset) as *mut TraceRecord;
                    write_fast_records_raw(
                        dst,
                        opcodes.as_ptr(),
                        start_pc,
                        seq_base as u32,
                        to_write,
                        is_first_record,
                    );
                }
                *written += to_write;
                stats.recorded_insns += to_write as u64;
            }
            if dropped > 0 {
                stats.dropped_insns += dropped as u64;
            }
        }
        TraceSink::Memory(buf) => {
            let avail = buf.capacity().saturating_sub(buf.len());
            let to_write = n.min(avail);
            let dropped = n - to_write;
            if to_write > 0 {
                let old_len = buf.len();
                // SAFETY: `old_len + to_write <= buf.capacity()`，`TraceRecord` 为 POD `Copy` 类型。
                unsafe {
                    let dst = buf.as_mut_ptr().add(old_len);
                    write_fast_records_raw(
                        dst,
                        opcodes.as_ptr(),
                        start_pc,
                        seq_base as u32,
                        to_write,
                        is_first_record,
                    );
                    buf.set_len(old_len + to_write);
                }
                stats.recorded_insns += to_write as u64;
            }
            if dropped > 0 {
                stats.dropped_insns += dropped as u64;
            }
        }
    }
}

/// `TraceLevel::Full` 内存回调的 PC 归属快速判定模式
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum MemCheckMode {
    /// 上一条已记录指令为纯分支 / 纯 ALU / 纯 FP-SIMD（绝不触发访存），任意内存回调必来自未追踪代码 -> 零 FFI 短路拒绝
    Deny = 0,
    /// 上一条已记录指令为访存指令，且顺序后继 `last_pc + 4` 同样受追踪、未发生外部状态变更 -> 零 FFI 直接放行
    DirectAllow = 1,
    /// 保守模式：读取 `PC` 并严格比对 `cur_pc == last_pc`
    CheckPc = 2,
}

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
unsafe fn uc_read_pc(handle: *mut uc_engine) -> u64 {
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

#[inline(always)]
unsafe fn uc_read_all_32_simd(handle: *mut uc_engine, out: &mut [[u8; 16]; 32]) {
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
    let mut buf = [0u8; 16];
    let _ = uc_reg_read(
        handle,
        *TRACKED_SIMD_REG_IDS.get_unchecked(reg_idx),
        buf.as_mut_ptr().cast::<c_void>(),
    );
    u128::from_le_bytes(buf)
}

#[inline(always)]
unsafe fn uc_read_masked_simd_small(
    handle: *mut uc_engine,
    mut mask: u32,
    vals_out: &mut [[u8; 16]; 4],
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

#[inline]
fn reg_to_gpr_bit(reg: bad64::Reg) -> u32 {
    use bad64::Reg;
    match reg {
        Reg::X0 | Reg::W0 => 1 << 0,
        Reg::X1 | Reg::W1 => 1 << 1,
        Reg::X2 | Reg::W2 => 1 << 2,
        Reg::X3 | Reg::W3 => 1 << 3,
        Reg::X4 | Reg::W4 => 1 << 4,
        Reg::X5 | Reg::W5 => 1 << 5,
        Reg::X6 | Reg::W6 => 1 << 6,
        Reg::X7 | Reg::W7 => 1 << 7,
        Reg::X8 | Reg::W8 => 1 << 8,
        Reg::X9 | Reg::W9 => 1 << 9,
        Reg::X10 | Reg::W10 => 1 << 10,
        Reg::X11 | Reg::W11 => 1 << 11,
        Reg::X12 | Reg::W12 => 1 << 12,
        Reg::X13 | Reg::W13 => 1 << 13,
        Reg::X14 | Reg::W14 => 1 << 14,
        Reg::X15 | Reg::W15 => 1 << 15,
        Reg::X16 | Reg::W16 => 1 << 16,
        Reg::X17 | Reg::W17 => 1 << 17,
        Reg::X18 | Reg::W18 => 1 << 18,
        Reg::X19 | Reg::W19 => 1 << 19,
        Reg::X20 | Reg::W20 => 1 << 20,
        Reg::X21 | Reg::W21 => 1 << 21,
        Reg::X22 | Reg::W22 => 1 << 22,
        Reg::X23 | Reg::W23 => 1 << 23,
        Reg::X24 | Reg::W24 => 1 << 24,
        Reg::X25 | Reg::W25 => 1 << 25,
        Reg::X26 | Reg::W26 => 1 << 26,
        Reg::X27 | Reg::W27 => 1 << 27,
        Reg::X28 | Reg::W28 => 1 << 28,
        Reg::X29 | Reg::W29 => 1 << 29,
        Reg::X30 | Reg::W30 => 1 << 30,
        Reg::SP | Reg::WSP => 1 << 31,
        // XZR / WZR 及所有 SIMD/FP/SVE/Pred 寄存器不修改 X0..=X30 或 SP
        _ => 0,
    }
}

#[inline]
fn operand_gpr_bit(op: &bad64::Operand) -> u32 {
    match op {
        bad64::Operand::Reg { reg, .. }
        | bad64::Operand::ShiftReg { reg, .. }
        | bad64::Operand::QualReg { reg, .. } => reg_to_gpr_bit(*reg),
        _ => 0,
    }
}

/// 将 NEON/FP 寄存器（`V`/`Q`/`D`/`S`/`H`/`B` `0..=31`）映射为位掩码 `1 << idx`
#[inline]
fn reg_to_simd_bit(reg: bad64::Reg) -> u32 {
    let name = reg.name().as_bytes();
    if name.len() < 2 || name.len() > 3 {
        return 0;
    }
    match name[0] {
        b'v' | b'V' | b'q' | b'Q' | b'd' | b'D' | b's' | b'S' | b'h' | b'H' | b'b' | b'B' => {
            let num = match name.len() {
                2 => {
                    let d0 = name[1].wrapping_sub(b'0');
                    if d0 < 10 {
                        d0
                    } else {
                        return 0;
                    }
                }
                3 => {
                    let d0 = name[1].wrapping_sub(b'0');
                    let d1 = name[2].wrapping_sub(b'0');
                    if d0 < 10 && d1 < 10 {
                        d0 * 10 + d1
                    } else {
                        return 0;
                    }
                }
                _ => return 0,
            };
            if num < 32 {
                1u32 << num
            } else {
                0
            }
        }
        _ => 0,
    }
}

#[inline]
fn operand_simd_mask(op: &bad64::Operand) -> u32 {
    match op {
        bad64::Operand::Reg { reg, .. }
        | bad64::Operand::ShiftReg { reg, .. }
        | bad64::Operand::QualReg { reg, .. } => reg_to_simd_bit(*reg),
        bad64::Operand::MultiReg { regs, .. } => {
            let mut m = 0u32;
            for r in regs.iter().flatten() {
                m |= reg_to_simd_bit(*r);
            }
            m
        }
        _ => 0,
    }
}

#[inline]
fn operand_mentions_any_gpr(op: &bad64::Operand) -> bool {
    match op {
        bad64::Operand::Reg { reg, .. }
        | bad64::Operand::ShiftReg { reg, .. }
        | bad64::Operand::QualReg { reg, .. }
        | bad64::Operand::MemReg(reg)
        | bad64::Operand::MemOffset { reg, .. }
        | bad64::Operand::MemPreIdx { reg, .. }
        | bad64::Operand::MemPostIdxImm { reg, .. }
        | bad64::Operand::AccumArray { reg, .. } => reg_to_gpr_bit(*reg) != 0,
        bad64::Operand::MemPostIdxReg([r0, r1])
        | bad64::Operand::MemExt { regs: [r0, r1], .. }
        | bad64::Operand::IndexedElement { regs: [r0, r1], .. } => {
            reg_to_gpr_bit(*r0) != 0 || reg_to_gpr_bit(*r1) != 0
        }
        bad64::Operand::MultiReg { regs, .. } => regs
            .iter()
            .flatten()
            .any(|r| reg_to_gpr_bit(*r) != 0),
        bad64::Operand::SmeTile { reg: Some(r), .. } => reg_to_gpr_bit(*r) != 0,
        _ => false,
    }
}

#[inline]
fn writeback_gpr_mask(ops: &[bad64::Operand]) -> u32 {
    let mut mask = 0u32;
    for (i, op) in ops.iter().enumerate() {
        match op {
            bad64::Operand::MemPreIdx { reg, .. }
            | bad64::Operand::MemPostIdxImm { reg, .. } => {
                mask |= reg_to_gpr_bit(*reg);
            }
            bad64::Operand::MemPostIdxReg([base, _]) => {
                mask |= reg_to_gpr_bit(*base);
            }
            // `bad64 0.13` 将部分 AdvSIMD 后变址指令（如 `ld1/st1/ld1r/ld3 {..}, [xn], #imm`）
            // 解码为 `[..., MemReg(xn), Imm32/Imm64/Reg]` 而非 `MemPostIdxImm`/`MemPostIdxReg`
            bad64::Operand::MemReg(reg) if i + 1 < ops.len() => {
                mask |= reg_to_gpr_bit(*reg);
            }
            _ => {}
        }
    }
    mask
}

/// 直接从 ARM64 AdvSIMD 结构加载/存储原始编码提取后变址回写基址寄存器掩码：
/// - 多结构后变址：`0 Q 001100 1 L 0 Rm opcode size Rn Rt`
/// - 单结构后变址：`0 Q 001101 1 L R Rm opcode S size Rn Rt`
///
/// 两者均满足 `(opcode & 0xBE80_0000) == 0x0C80_0000`，`Rn = bits[9:5]`（`31` 表示 `SP`，恰好对应 bit 31）。
#[inline]
fn advsimd_ldst_postidx_mask(opcode: u32) -> u32 {
    if (opcode & 0xBE80_0000) == 0x0C80_0000 {
        let rn = (opcode >> 5) & 0x1F;
        1u32 << rn
    } else {
        0
    }
}

/// 指令缓存未命中时调用（冷路径）：基于 `bad64` 解码单条 ARM64 指令的
/// **Sound（保守）GPR 写掩码、SIMD/FP 写掩码与 NZCV 标志位写入标记** `(gpr_write_mask, simd_write_mask, writes_nzcv)`。
///
/// 完备性规则：
/// - `gpr_write_mask` 覆盖所有目标通用寄存器（`Rd`/`Rt`/`Rt2`/`Ws` 状态寄存器、`BL`/`BLR` 隐式 `X30`、
///   以及 `[Xn, #imm]!` / `[Xn], #imm` / `[Xn], Xm` 前/后变址回写基址寄存器）；`WZR`/`XZR` 映射为 0，`SP`/`WSP` 为 bit 31；
/// - `simd_write_mask` 保守覆盖所有写入 `V0..=V31`/`Q`/`D`/`S`/`H`/`B` 的指令（AdvSIMD ALU、Crypto AES/SHA/PMULL、
///   标量 FP、FP/SIMD `LDR`/`LDP`/`LDUR`/`LDNP`、`LD1..LD4`/`LD1R..LD4R`、`FMOV`/`INS`/`DUP`/`MOVI`/`MVNI`/`TBL`/`TBX`/`UZP`/`ZIP`/`TRN`/`EXT` 等）；
/// - `writes_nzcv` 覆盖所有标志位写入指令（`ADDS`/`SUBS`/`ADCS`/`SBCS`/`NEGS`/`NGCS`/`ANDS`/`ORRS`/`BICS`、`CMP`/`CMN`/`TST`/`CCMP`/`CCMN`、
///   `FCMP`/`FCMPE`/`FCCMP`/`FCCMPE`、`RMIF`/`SETF8`/`SETF16`/`CFINV`/`AXFLAG`/`XAFLAG`/`MSR` 等）；
/// - 任何异常/陷阱/系统/未知/未显式列入白名单的指令均返回 `(FULL_REG_MASK, FULL_REG_MASK, true)`。
#[cold]
pub(crate) fn decode_arm64_write_masks(opcode: u32, pc: u64) -> (u32, u32, bool) {
    use bad64::Op;

    let Ok(insn) = bad64::decode(opcode, pc) else {
        return (FULL_REG_MASK, FULL_REG_MASK, true);
    };
    let ops = insn.operands();

    match insn.op() {
        // 1a. 纯分支 / 内存屏障 / 预取（绝不写 GPR、SIMD 或 NZCV）
        Op::B
        | Op::B_AL
        | Op::B_CC
        | Op::B_CS
        | Op::B_EQ
        | Op::B_GE
        | Op::B_GT
        | Op::B_HI
        | Op::B_LE
        | Op::B_LS
        | Op::B_LT
        | Op::B_MI
        | Op::B_NE
        | Op::B_NV
        | Op::B_PL
        | Op::B_VC
        | Op::B_VS
        | Op::BC
        | Op::CBZ
        | Op::CBNZ
        | Op::TBZ
        | Op::TBNZ
        | Op::BR
        | Op::RET
        | Op::NOP
        | Op::YIELD
        | Op::WFE
        | Op::WFI
        | Op::SEV
        | Op::SEVL
        | Op::DMB
        | Op::DSB
        | Op::ISB
        | Op::CLREX
        | Op::PRFM
        | Op::PRFUM
        | Op::BTI
        | Op::CSDB
        | Op::SB
        | Op::SSBB
        | Op::PSSBB => (0, 0, false),

        // 1b. 纯比较 / 标志位操作指令（不写 GPR/SIMD，但改写 NZCV）
        Op::CMP
        | Op::CMN
        | Op::TST
        | Op::CCMP
        | Op::CCMN
        | Op::FCMP
        | Op::FCMPE
        | Op::FCCMP
        | Op::FCCMPE
        | Op::CFINV
        | Op::RMIF
        | Op::SETF8
        | Op::SETF16
        | Op::AXFLAG
        | Op::XAFLAG => (0, 0, true),

        // 2. 带链接分支 & 隐式修改 X30/X17 的 PAC Hint
        Op::BL
        | Op::BLR
        | Op::PACIASP
        | Op::PACIBSP
        | Op::PACIAZ
        | Op::PACIBZ
        | Op::AUTIASP
        | Op::AUTIBSP
        | Op::AUTIAZ
        | Op::AUTIBZ
        | Op::XPACLRI => (1u32 << 30, 0, false),

        Op::PACIA1716 | Op::PACIB1716 | Op::AUTIA1716 | Op::AUTIB1716 => (1u32 << 17, 0, false),

        // 3a. 普通存储 & SIMD 结构存储 & 无返回 LSE 原子存储：仅可能写前/后变址基址寄存器，绝不写 SIMD/NZCV
        Op::STR
        | Op::STRB
        | Op::STRH
        | Op::STUR
        | Op::STURB
        | Op::STURH
        | Op::STP
        | Op::STNP
        | Op::STLR
        | Op::STLRB
        | Op::STLRH
        | Op::STLLR
        | Op::STLLRB
        | Op::STLLRH
        | Op::STLUR
        | Op::STLURB
        | Op::STLURH
        | Op::STTR
        | Op::STTRB
        | Op::STTRH
        | Op::ST1
        | Op::ST2
        | Op::ST3
        | Op::ST4
        | Op::STADD
        | Op::STADDB
        | Op::STADDH
        | Op::STADDL
        | Op::STADDLB
        | Op::STADDLH
        | Op::STCLR
        | Op::STCLRB
        | Op::STCLRH
        | Op::STCLRL
        | Op::STCLRLB
        | Op::STCLRLH
        | Op::STEOR
        | Op::STEORB
        | Op::STEORH
        | Op::STEORL
        | Op::STEORLB
        | Op::STEORLH
        | Op::STSET
        | Op::STSETB
        | Op::STSETH
        | Op::STSETL
        | Op::STSETLB
        | Op::STSETLH
        | Op::STSMAX
        | Op::STSMAXB
        | Op::STSMAXH
        | Op::STSMAXL
        | Op::STSMAXLB
        | Op::STSMAXLH
        | Op::STSMIN
        | Op::STSMINB
        | Op::STSMINH
        | Op::STSMINL
        | Op::STSMINLB
        | Op::STSMINLH
        | Op::STUMAX
        | Op::STUMAXB
        | Op::STUMAXH
        | Op::STUMAXL
        | Op::STUMAXLB
        | Op::STUMAXLH
        | Op::STUMIN
        | Op::STUMINB
        | Op::STUMINH
        | Op::STUMINL
        | Op::STUMINLB
        | Op::STUMINLH => (
            writeback_gpr_mask(ops) | advsimd_ldst_postidx_mask(opcode),
            0,
            false,
        ),

        // 3b. SIMD 多结构加载（LD1..LD4 / LD1R..LD4R）：写入 ops[0] 列表内全部向量寄存器 + 可选后变址 GPR 基址
        Op::LD1
        | Op::LD2
        | Op::LD3
        | Op::LD4
        | Op::LD1R
        | Op::LD2R
        | Op::LD3R
        | Op::LD4R => {
            let simd_m = ops
                .first()
                .map(operand_simd_mask)
                .filter(|&m| m != 0)
                .unwrap_or(FULL_REG_MASK);
            (
                writeback_gpr_mask(ops) | advsimd_ldst_postidx_mask(opcode),
                simd_m,
                false,
            )
        }

        // 4. 独占存储（写状态寄存器 Ws = ops[0]）& 单目标加载（写 Rt = ops[0] GPR 或 FP/SIMD + 可选回写基址）
        Op::STXR
        | Op::STXRB
        | Op::STXRH
        | Op::STLXR
        | Op::STLXRB
        | Op::STLXRH
        | Op::STXP
        | Op::STLXP
        | Op::LDR
        | Op::LDRB
        | Op::LDRH
        | Op::LDRSB
        | Op::LDRSH
        | Op::LDRSW
        | Op::LDUR
        | Op::LDURB
        | Op::LDURH
        | Op::LDURSB
        | Op::LDURSH
        | Op::LDURSW
        | Op::LDAR
        | Op::LDARB
        | Op::LDARH
        | Op::LDLAR
        | Op::LDLARB
        | Op::LDLARH
        | Op::LDAPR
        | Op::LDAPRB
        | Op::LDAPRH
        | Op::LDAPUR
        | Op::LDAPURB
        | Op::LDAPURH
        | Op::LDAPURSB
        | Op::LDAPURSH
        | Op::LDAPURSW
        | Op::LDXR
        | Op::LDXRB
        | Op::LDXRH
        | Op::LDAXR
        | Op::LDAXRB
        | Op::LDAXRH
        | Op::LDTR
        | Op::LDTRB
        | Op::LDTRH
        | Op::LDTRSB
        | Op::LDTRSH
        | Op::LDTRSW
        | Op::LDRAA
        | Op::LDRAB => {
            if let Some(op0) = ops.first() {
                (
                    operand_gpr_bit(op0) | writeback_gpr_mask(ops),
                    operand_simd_mask(op0),
                    false,
                )
            } else {
                (FULL_REG_MASK, FULL_REG_MASK, false)
            }
        }

        // 5. 双目标加载（LDP / LDNP / LDPSW / LDXP / LDAXP）：写 ops[0] | ops[1]（GPR 或 FP/SIMD）+ 可选回写基址
        Op::LDP | Op::LDNP | Op::LDPSW | Op::LDXP | Op::LDAXP => {
            if ops.len() >= 2 {
                (
                    operand_gpr_bit(&ops[0]) | operand_gpr_bit(&ops[1]) | writeback_gpr_mask(ops),
                    operand_simd_mask(&ops[0]) | operand_simd_mask(&ops[1]),
                    false,
                )
            } else {
                (FULL_REG_MASK, FULL_REG_MASK, false)
            }
        }

        // 6. LSE 原子 RMW（CAS 写 ops[0]；CASP 写 ops[0]|ops[1]；LDADD/SWP 等保守覆盖 ops[0]|ops[1]）
        Op::CAS
        | Op::CASA
        | Op::CASAL
        | Op::CASL
        | Op::CASB
        | Op::CASAB
        | Op::CASALB
        | Op::CASLB
        | Op::CASH
        | Op::CASAH
        | Op::CASALH
        | Op::CASLH => {
            if let Some(op0) = ops.first() {
                (operand_gpr_bit(op0), 0, false)
            } else {
                (FULL_REG_MASK, 0, false)
            }
        }

        Op::CASP
        | Op::CASPA
        | Op::CASPAL
        | Op::CASPL
        | Op::LDADD
        | Op::LDADDA
        | Op::LDADDAB
        | Op::LDADDAH
        | Op::LDADDAL
        | Op::LDADDALB
        | Op::LDADDALH
        | Op::LDADDB
        | Op::LDADDH
        | Op::LDADDL
        | Op::LDADDLB
        | Op::LDADDLH
        | Op::LDCLR
        | Op::LDCLRA
        | Op::LDCLRAB
        | Op::LDCLRAH
        | Op::LDCLRAL
        | Op::LDCLRALB
        | Op::LDCLRALH
        | Op::LDCLRB
        | Op::LDCLRH
        | Op::LDCLRL
        | Op::LDCLRLB
        | Op::LDCLRLH
        | Op::LDEOR
        | Op::LDEORA
        | Op::LDEORAB
        | Op::LDEORAH
        | Op::LDEORAL
        | Op::LDEORALB
        | Op::LDEORALH
        | Op::LDEORB
        | Op::LDEORH
        | Op::LDEORL
        | Op::LDEORLB
        | Op::LDEORLH
        | Op::LDSET
        | Op::LDSETA
        | Op::LDSETAB
        | Op::LDSETAH
        | Op::LDSETAL
        | Op::LDSETALB
        | Op::LDSETALH
        | Op::LDSETB
        | Op::LDSETH
        | Op::LDSETL
        | Op::LDSETLB
        | Op::LDSETLH
        | Op::LDSMAX
        | Op::LDSMAXA
        | Op::LDSMAXAB
        | Op::LDSMAXAH
        | Op::LDSMAXAL
        | Op::LDSMAXALB
        | Op::LDSMAXALH
        | Op::LDSMAXB
        | Op::LDSMAXH
        | Op::LDSMAXL
        | Op::LDSMAXLB
        | Op::LDSMAXLH
        | Op::LDSMIN
        | Op::LDSMINA
        | Op::LDSMINAB
        | Op::LDSMINAH
        | Op::LDSMINAL
        | Op::LDSMINALB
        | Op::LDSMINALH
        | Op::LDSMINB
        | Op::LDSMINH
        | Op::LDSMINL
        | Op::LDSMINLB
        | Op::LDSMINLH
        | Op::LDUMAX
        | Op::LDUMAXA
        | Op::LDUMAXAB
        | Op::LDUMAXAH
        | Op::LDUMAXAL
        | Op::LDUMAXALB
        | Op::LDUMAXALH
        | Op::LDUMAXB
        | Op::LDUMAXH
        | Op::LDUMAXL
        | Op::LDUMAXLB
        | Op::LDUMAXLH
        | Op::LDUMIN
        | Op::LDUMINA
        | Op::LDUMINAB
        | Op::LDUMINAH
        | Op::LDUMINAL
        | Op::LDUMINALB
        | Op::LDUMINALH
        | Op::LDUMINB
        | Op::LDUMINH
        | Op::LDUMINL
        | Op::LDUMINLB
        | Op::LDUMINLH
        | Op::SWP
        | Op::SWPA
        | Op::SWPAB
        | Op::SWPAH
        | Op::SWPAL
        | Op::SWPALB
        | Op::SWPALH
        | Op::SWPB
        | Op::SWPH
        | Op::SWPL
        | Op::SWPLB
        | Op::SWPLH => {
            if ops.len() >= 2 {
                (operand_gpr_bit(&ops[0]) | operand_gpr_bit(&ops[1]), 0, false)
            } else {
                (FULL_REG_MASK, 0, false)
            }
        }

        // 7a. 设标志位单目标数据处理指令（改写 GPR + NZCV）
        Op::ADDS
        | Op::SUBS
        | Op::ADCS
        | Op::SBCS
        | Op::NEGS
        | Op::NGCS
        | Op::ANDS
        | Op::ORRS
        | Op::BICS => {
            if let Some(op0) = ops.first() {
                (operand_gpr_bit(op0), 0, true)
            } else {
                (FULL_REG_MASK, 0, true)
            }
        }

        // 7b. 标准单目标数据处理（ALU / 移位 / 位域 / 乘除 / 条件选择 / 地址计算 / MRS / FP-SIMD-GPR 互转 / PAC）
        Op::ADD
        | Op::SUB
        | Op::ADC
        | Op::SBC
        | Op::NEG
        | Op::NGC
        | Op::AND
        | Op::ORR
        | Op::ORN
        | Op::EOR
        | Op::EON
        | Op::BIC
        | Op::MVN
        | Op::NOT
        | Op::MOV
        | Op::MOVZ
        | Op::MOVN
        | Op::MOVK
        | Op::MOVI
        | Op::MVNI
        | Op::ADR
        | Op::ADRP
        | Op::LSL
        | Op::LSLV
        | Op::LSR
        | Op::LSRV
        | Op::ASR
        | Op::ASRV
        | Op::ROR
        | Op::RORV
        | Op::EXTR
        | Op::BFM
        | Op::SBFM
        | Op::UBFM
        | Op::BFI
        | Op::BFXIL
        | Op::BFC
        | Op::SBFIZ
        | Op::SBFX
        | Op::UBFIZ
        | Op::UBFX
        | Op::SXTB
        | Op::SXTH
        | Op::SXTW
        | Op::UXTB
        | Op::UXTH
        | Op::UXTW
        | Op::CLS
        | Op::CLZ
        | Op::CTZ
        | Op::RBIT
        | Op::REV
        | Op::REV16
        | Op::REV32
        | Op::REV64
        | Op::ABS
        | Op::CNT
        | Op::CRC32B
        | Op::CRC32H
        | Op::CRC32W
        | Op::CRC32X
        | Op::CRC32CB
        | Op::CRC32CH
        | Op::CRC32CW
        | Op::CRC32CX
        | Op::MUL
        | Op::MNEG
        | Op::MADD
        | Op::MSUB
        | Op::SMULL
        | Op::SMNEGL
        | Op::SMADDL
        | Op::SMSUBL
        | Op::SMULH
        | Op::UMULL
        | Op::UMNEGL
        | Op::UMADDL
        | Op::UMSUBL
        | Op::UMULH
        | Op::SDIV
        | Op::UDIV
        | Op::CSEL
        | Op::CSINC
        | Op::CSINV
        | Op::CSNEG
        | Op::CSET
        | Op::CSETM
        | Op::CINC
        | Op::CINV
        | Op::CNEG
        | Op::MRS
        | Op::FMOV
        | Op::FCVTZS
        | Op::FCVTZU
        | Op::FCVTAS
        | Op::FCVTAU
        | Op::FCVTMS
        | Op::FCVTMU
        | Op::FCVTNS
        | Op::FCVTNU
        | Op::FCVTPS
        | Op::FCVTPU
        | Op::FJCVTZS
        | Op::SCVTF
        | Op::UCVTF
        | Op::UMOV
        | Op::SMOV
        | Op::DUP
        | Op::INS
        | Op::PACIA
        | Op::PACIB
        | Op::PACDA
        | Op::PACDB
        | Op::PACIZA
        | Op::PACIZB
        | Op::PACDZA
        | Op::PACDZB
        | Op::PACGA
        | Op::AUTIA
        | Op::AUTIB
        | Op::AUTDA
        | Op::AUTDB
        | Op::AUTIZA
        | Op::AUTIZB
        | Op::AUTDZA
        | Op::AUTDZB
        | Op::XPACI
        | Op::XPACD => {
            if let Some(op0) = ops.first() {
                (operand_gpr_bit(op0), operand_simd_mask(op0), false)
            } else {
                (FULL_REG_MASK, FULL_REG_MASK, false)
            }
        }

        // 8. 其余所有 Scalar FP / AdvSIMD / Crypto 指令（op0 = x111）：若所有操作数均不含 GPR，绝不修改 GPR；
        //    目标 SIMD 寄存器位于 ops[0]（含 AESE/AESD/AESMC/AESIMC/SHA*/PMULL/TBL/TBX/UZP/ZIP/TRN/EXT/FADD 等）
        _ if (opcode & 0x0E00_0000) == 0x0E00_0000
            && !ops.iter().any(operand_mentions_any_gpr) =>
        {
            let simd_m = ops
                .first()
                .map(operand_simd_mask)
                .filter(|&m| m != 0)
                .unwrap_or(FULL_REG_MASK);
            (0, simd_m, false)
        }

        // 9. SVC / HVC / SMC / BRK / HLT / UDF / ERET / MSR / SYS / SYSL / LD64B / MOPS / 任意未分类指令 -> 保守全量采样
        _ => (FULL_REG_MASK, FULL_REG_MASK, true),
    }
}

/// 判断指令是否为可能刷新自修改代码指令流的系统指令（`ISB` / `IC` / `DC`）
#[inline(always)]
fn is_cache_sync_insn(opcode: u32) -> bool {
    // ISB: 1101 0101 0000 0011 0011 CRm 110 11111
    (opcode & 0xFFFF_F0FF) == 0xD503_30DF
        // SYS (含 IC / DC / AT / TLBI): 1101 0101 0000 1...
        || (opcode & 0xFFF8_0000) == 0xD508_0000
}

/// 主索引流存储后端
enum TraceSink {
    Memory(Vec<TraceRecord>),
    Mmap {
        path: PathBuf,
        mmap: MmapMut,
        max_records: usize,
        written: usize,
    },
}

/// 扩展事件流存储后端
enum ExtSink {
    Disabled,
    Memory(Vec<ExtRecord>),
    Mmap {
        path: PathBuf,
        mmap: MmapMut,
        max_records: usize,
        written: usize,
    },
}

/// 轻量、无锁、线程安全且支持回调内重入的 Trace 录制启停开关句柄
///
/// 内部以单个 `AtomicU64` 打包：
/// - `bit 0`: 当前是否处于录制开启态（`1 = active`, `0 = paused`）
/// - `bits 1..64`: 恢复代际号（每次 `false -> true` 恢复录制时递增，自动重置寄存器增量基线，避免暂停期间产生陈旧假 delta）
#[derive(Clone, Debug)]
pub struct TraceSwitch {
    state: Arc<AtomicU64>,
}

impl TraceSwitch {
    pub fn new(active: bool) -> Self {
        let init = if active { (1u64 << 1) | 1 } else { 0 };
        Self {
            state: Arc::new(AtomicU64::new(init)),
        }
    }

    #[inline(always)]
    pub fn is_active(&self) -> bool {
        (self.state.load(Ordering::Acquire) & 1) != 0
    }

    #[inline(always)]
    pub(crate) fn epoch(&self) -> u64 {
        self.state.load(Ordering::Acquire) >> 1
    }

    /// 热路径单次 Relaxed 原子读，同时取得 `active` (bit 0) 与 `epoch` (bits 1..64)
    #[inline(always)]
    pub(crate) fn load_state_relaxed(&self) -> u64 {
        self.state.load(Ordering::Relaxed)
    }

    /// 设置录制开关并返回切换前的状态；仅在 `false -> true` 恢复时递增代际号以重置寄存器增量基线
    #[inline]
    pub fn set_active(&self, active: bool) -> bool {
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            let prev_active = (cur & 1) != 0;
            if prev_active == active {
                return prev_active;
            }
            let next = if active {
                let next_epoch = (cur >> 1).wrapping_add(1);
                (next_epoch << 1) | 1
            } else {
                cur & !1
            };
            match self
                .state
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return prev_active,
                Err(actual) => cur = actual,
            }
        }
    }

    /// 暂停录制（保留已录制内容与 Hook，不刷盘、不截断）
    #[inline]
    pub fn pause(&self) {
        self.set_active(false);
    }

    /// 恢复录制（自动递增代际号，首条恢复指令重新建立寄存器快照基线）
    #[inline]
    pub fn resume(&self) {
        self.set_active(true);
    }
}

/// 高性能分层双流二进制 Trace 引擎
pub struct BinaryTracer {
    sink: TraceSink,
    ext_sink: ExtSink,
    level: TraceLevel,
    filter: TraceFilter,
    /// 无锁录制启停开关（支持在原生/JNI Hook 回调或跨线程中安全暂停/恢复）
    switch: TraceSwitch,
    /// 上一次 `record_step` 观察到的恢复代际号（用于检测跨暂停恢复并重置寄存器基线）
    last_active_epoch: u64,
    /// 上一条指令执行前的寄存器快照，用于 O(1) 计算增量变化
    prev_regs: [u64; 32],
    /// 是否已完成首次快照初始化
    initialized: bool,
    /// 是否在首条指令 (`seq == 0`) 主动记录入口参数寄存器 (`X0..X7` + `SP`)，供进程内 Hook 场景直接支持反编译位精确自校验
    record_entry_regs: bool,
    /// 最近一条已记录指令的 `seq_low32` 与 `pc`（供内存 R/W Hook 关联）
    last_seq_low32: u32,
    last_pc: u64,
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
    last_pc_mem_mode: MemCheckMode,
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
            self.code_cache.dec_pending_blocks();
            self.pending_fast_block = FastBlockEntry::EMPTY;
        }
        self.code_cache = cache;
    }

    /// 脱离共享代码缓存并替换为全新私有的空缓存句柄（在 `ThreadTracePool` 卸载/拆出独立 Tracer 时调用，
    /// 保证不存在两个独立拥有的 `BinaryTracer` 跨线程共享底层 `UnsafeCell`）
    #[inline]
    pub(crate) fn detach_shared_code_cache(&mut self) {
        if !self.pending_fast_block.is_empty() {
            self.code_cache.dec_pending_blocks();
            self.pending_fast_block = FastBlockEntry::EMPTY;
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
            self.code_cache.get_mut().slab_reset_pending = false;
            self.skip_queue_once_pc = u64::MAX;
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
        self.code_cache.get_mut().slab_reset_pending = false;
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
            if slab_off == u32::MAX
                || (slab_off as usize).saturating_add(n_insns) > slab_len_after
            {
                return;
            }
        }

        let base_off = slab_off as usize;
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
                if ranges.iter().any(|&(lo, hi)| start_pc >= lo && last_pc <= hi) {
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

        let prev = self.take_pending_fast_block();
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
                    let ops = &self.code_cache.get().fast_opcode_slab[off..off + n_insns];
                    push_fast_records_bulk(
                        &mut self.sink,
                        &mut self.stats,
                        &mut self.last_seq_low32,
                        &mut self.last_pc,
                        prev.pc,
                        ops,
                    );
                } else {
                    self.commit_fast_range(
                        handle,
                        prev.pc,
                        prev.end_pc(),
                        prev.slab_off,
                        prev.has_cache_sync(),
                        cur_epoch,
                    );
                    self.finish_deferred_slab_reset();
                }
            } else {
                self.finish_deferred_slab_reset();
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
            let cache = self.code_cache.get();
            if !cache.fast_block_cache.is_empty() {
                // SAFETY: `fast_block_cache.len() == FAST_BLOCK_CACHE_SIZE` 且 `idx <= FAST_BLOCK_CACHE_MASK`
                let entry = unsafe { *cache.fast_block_cache.get_unchecked(idx) };
                if entry.pc == addr && (entry.len_and_flags & FAST_BLOCK_LEN_MASK) == n_insns {
                    self.set_pending_fast_block(entry);
                    return;
                }
            }
        }
        self.queue_fast_block_slow(handle, addr, size, active, idx);
    }

    /// `emu_start` 退出边界刷新挂起基本块：
    /// - `is_fault == true`（访存/非法指令等同步异常）：`UC_HOOK_CODE` 在故障指令执行前已触发 -> 截断至 `fault_pc + 4`（含故障指令）；
    /// - `is_fault == false`（`RET_MAGIC_ADDR` / `max_insns` / `emu_stop`）：`end_pc` 为下一条未执行指令 -> 截断至 `end_pc`（不含 `end_pc`）。
    #[inline]
    pub(crate) fn flush_pending_at_emu_exit(&mut self, handle: *mut uc_engine, is_fault: bool) {
        let prev = self.take_pending_fast_block();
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
        self.finish_deferred_slab_reset();
    }

    /// `UC_HOOK_INTR`（ARM64 `SVC #0`）边界刷新挂起基本块：
    /// Unicorn 在触发 `EXCP_SWI` 前已将 `PC` 更新为 `svc_pc + 4`（即 TB 尾部），可完整精确提交至含 `SVC` 本身。
    #[inline]
    pub(crate) fn flush_pending_at_interrupt(&mut self, handle: *mut uc_engine) {
        let prev = self.take_pending_fast_block();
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
        self.finish_deferred_slab_reset();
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
        self.take_pending_fast_block();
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
        self.finish_deferred_slab_reset();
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
    pub(crate) fn abort_fast_block_for_retranslate(&mut self, addr: u64, fast_after_recorder: bool) {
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

    /// JS 指令级 Hook（`hook.code` / `hook.replace` / `hook.attach`）回调前拆分挂起块：
    /// 提交 `addr` 之前的全部已执行指令，返回当前 TB 的排他尾部供回调后按需恢复。
    #[cfg(feature = "js")]
    #[inline]
    pub(crate) fn pause_pending_at_code_hook(
        &mut self,
        handle: *mut uc_engine,
        addr: u64,
    ) -> Option<u64> {
        let prev = self.take_pending_fast_block();
        if prev.is_empty() {
            return None;
        }
        let prev_end = prev.end_pc();
        let cur_sw_state = self.switch.load_state_relaxed();
        if addr >= prev.pc && addr < prev_end {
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
            self.finish_deferred_slab_reset();
            return Some(prev_end);
        }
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
        self.finish_deferred_slab_reset();
        None
    }

    /// JS 指令级 Hook 回调返回后恢复挂起块后半段 `[addr, tb_end)`：
    /// 若回调内调用了 `emu.stop()` 或改写了 `PC` 则不恢复；若切换了 `trace.pause()/resume()` 则按新状态生效。
    #[cfg(feature = "js")]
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
        let prev = self.take_pending_fast_block();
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
        if aligned.saturating_add(4) == prev.pc {
            self.finish_deferred_slab_reset();
            return (prev.pc < prev_end).then_some((cur_pc, prev.pc, prev_end));
        }
        if cur_pc >= prev.pc && cur_pc < prev_end {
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
            self.finish_deferred_slab_reset();
            return (commit_end < prev_end).then_some((cur_pc, commit_end, prev_end));
        }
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
        self.finish_deferred_slab_reset();
        None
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
        let flags = if writes_nzcv { INSN_FLAG_WRITES_NZCV } else { 0 };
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
    /// - 零堆分配栈上 `[u8; 16]` 缓冲采样，仅按 `prev_simd_write_mask` / `prev_writes_nzcv` 靶向读取。
    #[inline(never)]
    fn sample_simd_and_nzcv(
        &mut self,
        handle: *mut uc_engine,
        prev_seq32: u32,
        prev_pc: u64,
        pc_matches: bool,
    ) {
        if !self.simd_initialized {
            let mut raw_q = [[0u8; 16]; 32];
            // SAFETY: `handle` 为当前回调有效 `uc_engine*`
            unsafe { uc_read_all_32_simd(handle, &mut raw_q) };
            let prev_simd = self.prev_simd.get_or_insert_with(|| Box::new([0u128; 32]));
            for (slot, bytes) in prev_simd.iter_mut().zip(raw_q.iter()) {
                *slot = u128::from_le_bytes(*bytes);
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
            let mut vals = [[0u8; 16]; 4];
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
                    let cur = u128::from_le_bytes(vals[k]);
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
            let mut raw_q = [[0u8; 16]; 32];
            // SAFETY: `handle` 有效
            unsafe { uc_read_all_32_simd(handle, &mut raw_q) };
            let mut deltas = [(0u8, 0u128); 32];
            let mut n_deltas = 0usize;
            {
                let prev_simd = self.prev_simd.get_or_insert_with(|| Box::new([0u128; 32]));
                for (i, bytes) in raw_q.iter().enumerate() {
                    let cur = u128::from_le_bytes(*bytes);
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
    fn on_unicorn_code(&mut self, handle: *mut uc_engine, addr: u64, size: u32) {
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
            let level_tag = if self.stats.recorded_insns == 0 { 1u8 } else { 0u8 };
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
                let count = unsafe { uc_read_masked_small(handle, sample_mask, &mut vals, &mut idxs) };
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
        let prev = self.take_pending_fast_block();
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
            self.finish_deferred_slab_reset();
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

fn checked_mmap_bytes(max_records: usize, elem_size: usize) -> EmuResult<usize> {
    let total = max_records.checked_mul(elem_size).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("Trace 容量过大导致字节数溢出: max_records={max_records}"),
        )
    })?;
    if total > isize::MAX as usize {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("Trace mmap 大小超出平台寻址上限: {total} bytes"),
        )
        .into());
    }
    Ok(total)
}

fn create_mmap_file(path: impl AsRef<Path>, total_bytes: usize) -> EmuResult<MmapMut> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)?;
    let map_len = total_bytes.max(32);
    file.set_len(map_len as u64)?;
    // SAFETY: 文件已创建并扩展到固定长度，且当前进程独占写入该映射区
    let mmap = unsafe { MmapMut::map_mut(&file)? };
    if mmap.len() < total_bytes {
        return Err(std::io::Error::other(format!(
            "mmap 实际长度 ({}) 小于请求大小 ({total_bytes})",
            mmap.len()
        ))
        .into());
    }
    Ok(mmap)
}

/// 将 BinaryTracer 挂载为 Unicorn 指令级 Code Hook
pub fn attach_code_hook<'a, D, F>(
    uc: &mut Unicorn<'a, D>,
    begin: u64,
    end: u64,
    get_tracer: F,
) -> EmuResult<UcHookId>
where
    F: FnMut(&mut D) -> &mut BinaryTracer + 'a,
{
    attach_code_hook_with_active(uc, begin, end, true, get_tracer)
}

/// 内部挂载函数：允许指定初始激活态，避免 `set_tracer_with_active(..., false)` 瞬态闪现 `active = true`
pub(crate) fn attach_code_hook_with_active<'a, D, F>(
    uc: &mut Unicorn<'a, D>,
    begin: u64,
    end: u64,
    initial_active: bool,
    mut get_tracer: F,
) -> EmuResult<UcHookId>
where
    F: FnMut(&mut D) -> &mut BinaryTracer + 'a,
{
    let hook_ranges = if (begin == 0 && end == u64::MAX) || begin > end {
        Vec::new()
    } else {
        vec![(begin, end)]
    };
    get_tracer(uc.get_data_mut()).reset_hook_state_for_attach(initial_active, hook_ranges);
    attach_code_hook_range_raw(uc, begin, end, get_tracer)
}

/// 内部辅助：在不重置 Tracer 状态/代际的前提下挂载单个 `[begin, end]` Unicorn Code Hook
/// （供多区间窄化挂载使用）
pub(crate) fn attach_code_hook_range_raw<'a, D, F>(
    uc: &mut Unicorn<'a, D>,
    begin: u64,
    end: u64,
    mut get_tracer: F,
) -> EmuResult<UcHookId>
where
    F: FnMut(&mut D) -> &mut BinaryTracer + 'a,
{
    let hook_id = uc.add_code_hook(begin, end, move |uc, addr, size| {
        let handle = uc.get_handle();
        let tracer = get_tracer(uc.get_data_mut());
        tracer.on_unicorn_code(handle, addr, size);
    })?;

    Ok(hook_id)
}

/// 内部辅助：为 `TraceLevel::Fast` 挂载单个 `[begin, end]` Unicorn 基本块 Hook (`UC_HOOK_BLOCK`)
pub(crate) fn attach_block_hook_range_raw<'a, D, F>(
    uc: &mut Unicorn<'a, D>,
    begin: u64,
    end: u64,
    mut get_tracer: F,
) -> EmuResult<UcHookId>
where
    F: FnMut(&mut D) -> &mut BinaryTracer + 'a,
{
    get_tracer(uc.get_data_mut()).ensure_fast_block_cache();
    let hook_id = uc.add_block_hook(begin, end, move |uc, addr, size| {
        let handle = uc.get_handle();
        let tracer = get_tracer(uc.get_data_mut());
        tracer.on_unicorn_block(handle, addr, size);
    })?;

    Ok(hook_id)
}

/// 将精确追踪闭区间列表的起点向下对齐至 4KiB 页边界并合并，确保 `UC_HOOK_BLOCK`
/// （仅检查 `tb->pc`）绝不会漏掉从页首顺序落入非页对齐 `allow_range` 的基本块。
pub(crate) fn widen_ranges_to_page_start_for_block_hook(
    ranges: &[(u64, u64)],
) -> Vec<(u64, u64)> {
    const PAGE_MASK: u64 = !0xFFFu64;
    if ranges.is_empty() {
        return vec![(0, u64::MAX)];
    }
    let mut widened: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for &(b, e) in ranges {
        if (b == 0 && e == u64::MAX) || b > e {
            return vec![(0, u64::MAX)];
        }
        widened.push((b & PAGE_MASK, e));
    }
    widened.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(widened.len());
    let (mut cs, mut ce) = widened[0];
    for (s, e) in widened.into_iter().skip(1) {
        if s <= ce.saturating_add(1) {
            ce = ce.max(e);
        } else {
            merged.push((cs, ce));
            cs = s;
            ce = e;
        }
    }
    merged.push((cs, ce));
    merged
}

/// 将 `TraceFilter::allow_ranges`（半开区间 `[start, end)`）排序合并为互不重叠的 Unicorn 闭区间 `[begin, end - 1]`
pub(crate) fn merge_allow_ranges_for_unicorn(allow_ranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut valid: Vec<(u64, u64)> = allow_ranges
        .iter()
        .copied()
        .filter(|&(s, e)| s < e)
        .collect();
    if valid.is_empty() {
        return Vec::new();
    }
    valid.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(valid.len());
    let (mut cur_s, mut cur_e) = valid[0];
    for (s, e) in valid.into_iter().skip(1) {
        if s <= cur_e {
            cur_e = cur_e.max(e);
        } else {
            merged.push((cur_s, cur_e - 1));
            cur_s = s;
            cur_e = e;
        }
    }
    merged.push((cur_s, cur_e - 1));
    merged
}

/// 为 `TraceLevel::Full` 挂载内存读写 Hook，将访存事件实时写入扩展流 `trace.ext`
pub fn attach_mem_trace_hook<'a, D, F>(
    uc: &mut Unicorn<'a, D>,
    begin: u64,
    end: u64,
    get_tracer: F,
) -> EmuResult<UcHookId>
where
    F: FnMut(&mut D) -> &mut BinaryTracer + 'a,
{
    attach_mem_trace_hook_with_active(uc, begin, end, true, get_tracer)
}

pub(crate) fn attach_mem_trace_hook_with_active<'a, D, F>(
    uc: &mut Unicorn<'a, D>,
    begin: u64,
    end: u64,
    initial_active: bool,
    mut get_tracer: F,
) -> EmuResult<UcHookId>
where
    F: FnMut(&mut D) -> &mut BinaryTracer + 'a,
{
    get_tracer(uc.get_data_mut()).set_active(initial_active);
    let hook_id = uc.add_mem_hook(
        HookType::MEM_READ_AFTER | HookType::MEM_WRITE,
        begin,
        end,
        move |uc, mem_type, addr, size, value| {
            let handle = uc.get_handle();
            let tracer = get_tracer(uc.get_data_mut());
            let is_write = matches!(mem_type, MemType::WRITE);
            // 自修改代码完备性：任意客体写命中已缓存代码边界时 O(1) 失效对应指令槽位
            if is_write {
                tracer.invalidate_insn_range(addr, size);
            }
            let sw_state = tracer.switch.load_state_relaxed();
            if (sw_state & 1) == 0
                || tracer.level != TraceLevel::Full
                || tracer.stats.recorded_insns == 0
                || (sw_state >> 1) != tracer.last_active_epoch
            {
                return true;
            }
            match tracer.last_pc_mem_mode {
                MemCheckMode::Deny => return true,
                MemCheckMode::DirectAllow => {}
                MemCheckMode::CheckPc => {
                    // SAFETY: `handle` 为当前回调有效 `uc_engine*`
                    let cur_pc = unsafe { uc_read_pc(handle) };
                    if cur_pc != tracer.last_pc {
                        return true;
                    }
                }
            }

            if !is_write && size > 8 {
                // Unicorn 偶发单次 16B 读回调时拆分为多条 8B 记录，避免丢失高 8 字节样本；读取失败则中止避免写入假 0
                let capped = size.min(64);
                let mut off = 0usize;
                while off < capped {
                    let chunk = (capped - off).min(8);
                    let mut buf = [0u8; 8];
                    // SAFETY: `handle` 有效，`uc_mem_read` 仅读取客体 RAM
                    let err = unsafe {
                        uc_mem_read(
                            handle,
                            addr.wrapping_add(off as u64),
                            buf.as_mut_ptr().cast::<c_void>(),
                            chunk as u64,
                        )
                    };
                    if err != uc_error::OK {
                        break;
                    }
                    let val = u64::from_le_bytes(buf);
                    tracer.record_mem_access(false, addr.wrapping_add(off as u64), chunk, val);
                    off += chunk;
                }
                return true;
            }
            let mask = match size {
                1 => 0xFFu64,
                2 => 0xFFFFu64,
                4 => 0xFFFF_FFFFu64,
                _ => u64::MAX,
            };
            // `HookType::MEM_READ_AFTER` 直接在 `value` 中传入 `load_memop` 读回结果，
            // 与 `HookType::MEM_WRITE` 统一零 FFI 掩码提取！
            let actual_val = (value as u64) & mask;
            tracer.record_mem_access(is_write, addr, size, actual_val);
            true
        },
    )?;

    Ok(hook_id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tracer::reader::TraceReader;
    use unicorn_engine::unicorn_const::{Arch, Mode, Prot};

    #[test]
    fn test_decode_arm64_write_masks_simd_and_nzcv() {
        let pc = 0x1000u64;
        // MOVI v0.16b, #0x42 => 0x4F02_E440
        assert_eq!(decode_arm64_write_masks(0x4F02_E440, pc), (0, 1 << 0, false));
        // ADD v3.16b, v1.16b, v2.16b => 0x4E22_8423
        assert_eq!(decode_arm64_write_masks(0x4E22_8423, pc), (0, 1 << 3, false));
        // AESE v4.16b, v5.16b => 0x4E28_48A4
        assert_eq!(decode_arm64_write_masks(0x4E28_48A4, pc), (0, 1 << 4, false));
        // LDR q7, [x0] => 0x3DC0_0007
        assert_eq!(decode_arm64_write_masks(0x3DC0_0007, pc), (0, 1 << 7, false));
        // LDR q7, [x0], #16 => 0x3CC1_0407
        assert_eq!(
            decode_arm64_write_masks(0x3CC1_0407, pc),
            (1 << 0, 1 << 7, false)
        );
        // LDP q2, q3, [x1] => 0xAD40_0C22
        assert_eq!(
            decode_arm64_write_masks(0xAD40_0C22, pc),
            (0, (1 << 2) | (1 << 3), false)
        );
        // LD1 {v0.16b, v1.16b}, [x2], #32 => 0x4CDF_A040
        assert_eq!(
            decode_arm64_write_masks(0x4CDF_A040, pc),
            (1 << 2, (1 << 0) | (1 << 1), false)
        );
        // FMOV d5, x1 => 0x9E67_0025
        assert_eq!(decode_arm64_write_masks(0x9E67_0025, pc), (0, 1 << 5, false));
        // FMOV x1, d5 => 0x9E66_00A1
        assert_eq!(decode_arm64_write_masks(0x9E66_00A1, pc), (1 << 1, 0, false));
        // INS v6.d[1], x3 => 0x4E18_1C66
        assert_eq!(decode_arm64_write_masks(0x4E18_1C66, pc), (0, 1 << 6, false));
        // DUP v8.2d, x4 => 0x4E08_0C88
        assert_eq!(decode_arm64_write_masks(0x4E08_0C88, pc), (0, 1 << 8, false));
        // EXT v9.16b, v1.16b, v2.16b, #4 => 0x6E02_2029
        assert_eq!(decode_arm64_write_masks(0x6E02_2029, pc), (0, 1 << 9, false));
        // ZIP1 v10.16b, v1.16b, v2.16b => 0x4E02_382A
        assert_eq!(decode_arm64_write_masks(0x4E02_382A, pc), (0, 1 << 10, false));
        // TBL v11.16b, {v0.16b}, v1.16b => 0x4E01_000B
        assert_eq!(decode_arm64_write_masks(0x4E01_000B, pc), (0, 1 << 11, false));
        // ADDS x0, x1, x2 => 0xAB02_0020
        assert_eq!(decode_arm64_write_masks(0xAB02_0020, pc), (1 << 0, 0, true));
        // CMP x1, x2 (SUBS xzr, x1, x2) => 0xEB02_003F
        assert_eq!(decode_arm64_write_masks(0xEB02_003F, pc), (0, 0, true));
        // ANDS x3, x1, x2 => 0xEA02_0023
        assert_eq!(decode_arm64_write_masks(0xEA02_0023, pc), (1 << 3, 0, true));
        // FCMP d0, d1 => 0x1E61_2000
        assert_eq!(decode_arm64_write_masks(0x1E61_2000, pc), (0, 0, true));
        // CFINV => 0xD500_401F
        assert_eq!(decode_arm64_write_masks(0xD500_401F, pc), (0, 0, true));
        // MSR NZCV, x0 => 0xD51B_4200
        assert_eq!(
            decode_arm64_write_masks(0xD51B_4200, pc),
            (FULL_REG_MASK, FULL_REG_MASK, true)
        );
        // SVC #0 => 0xD400_0001
        assert_eq!(
            decode_arm64_write_masks(0xD400_0001, pc),
            (FULL_REG_MASK, FULL_REG_MASK, true)
        );
        // Unknown / invalid encoding 0x0000_0000
        assert_eq!(
            decode_arm64_write_masks(0x0000_0000, pc),
            (FULL_REG_MASK, FULL_REG_MASK, true)
        );
    }

    #[test]
    fn test_live_unicorn_trace_simd_and_nzcv_vs_disabled() {
        let code_base = 0x10_0000u64;
        let code_words: [u32; 8] = [
            0x4F02_E440, // 0: movi v0.16b, #0x42
            0xD282_4680, // 1: movz x0, #0x1234
            0x9E67_0001, // 2: fmov d1, x0
            0x4E18_1C01, // 3: ins v1.d[1], x0
            0x4E21_8402, // 4: add v2.16b, v0.16b, v1.16b
            0xEB00_0001, // 5: subs x1, x0, x0 (Z=1, C=1 -> 0x6000_0000)
            0xB100_0422, // 6: adds x2, x1, #1 (Z=0, C=0 -> 0x0000_0000)
            0xD503_201F, // 7: nop
        ];
        let mut code_bytes = Vec::with_capacity(code_words.len() * 4);
        for w in code_words {
            code_bytes.extend_from_slice(&w.to_le_bytes());
        }
        let code_end = code_base + code_bytes.len() as u64;

        let run_once = |enable_simd: bool| -> BinaryTracer {
            let mut tracer = BinaryTracer::new_in_memory_with_level(256, TraceLevel::RegDelta);
            tracer.set_trace_simd(enable_simd);
            assert_eq!(tracer.trace_simd(), enable_simd);
            let mut uc = Unicorn::new_with_data(Arch::ARM64, Mode::ARM, tracer).unwrap();
            uc.mem_map(code_base, 0x1000, Prot::ALL).unwrap();
            uc.mem_write(code_base, &code_bytes).unwrap();
            attach_code_hook(&mut uc, code_base, code_end - 1, |t| t).unwrap();
            uc.emu_start(code_base, code_end, 0, 0).unwrap();
            let mut out = BinaryTracer::new_in_memory(0);
            std::mem::swap(uc.get_data_mut(), &mut out);
            out
        };

        // 1. Default disabled mode: ZERO SIMD/NZCV records emitted
        let disabled = run_once(false);
        assert_eq!(disabled.records().len(), code_words.len());
        assert!(disabled.ext_records().iter().all(|e| {
            e.kind != ExtKind::SimdRegDelta as u8 && e.kind != ExtKind::NzcvDelta as u8
        }));

        // 2. Enabled mode: exact Q0/Q1/Q2 + NZCV deltas attributed to the exact writing instruction
        let enabled = run_once(true);
        assert_eq!(enabled.records().len(), code_words.len());
        // Verify ext stream remains monotonically non-decreasing in seq_low32
        let mut prev_seq = 0u32;
        for (i, ext) in enabled.ext_records().iter().enumerate() {
            let seq = ext.seq_low32;
            if i > 0 {
                assert!(seq >= prev_seq, "ext stream must stay monotonic in seq_low32");
            }
            prev_seq = seq;
        }

        let reader =
            TraceReader::from_records(enabled.records(), Some(enabled.ext_records()), Vec::new());

        let r0 = reader.get(0).unwrap();
        let expected_q0 = u128::from_le_bytes([0x42u8; 16]);
        assert_eq!(reader.simd_deltas_for(&r0), vec![(0, expected_q0)]);
        assert_eq!(reader.nzcv_delta_for(&r0), None);

        let r2 = reader.get(2).unwrap();
        assert_eq!(reader.simd_deltas_for(&r2), vec![(1, 0x1234u128)]);

        let r3 = reader.get(3).unwrap();
        let expected_q1 = 0x1234u128 | (0x1234u128 << 64);
        assert_eq!(reader.simd_deltas_for(&r3), vec![(1, expected_q1)]);

        let r4 = reader.get(4).unwrap();
        let mut expected_q2_bytes = [0x42u8; 16];
        expected_q2_bytes[0] = 0x42u8.wrapping_add(0x34);
        expected_q2_bytes[1] = 0x42u8.wrapping_add(0x12);
        expected_q2_bytes[8] = 0x42u8.wrapping_add(0x34);
        expected_q2_bytes[9] = 0x42u8.wrapping_add(0x12);
        let expected_q2 = u128::from_le_bytes(expected_q2_bytes);
        assert_eq!(reader.simd_deltas_for(&r4), vec![(2, expected_q2)]);

        let r5 = reader.get(5).unwrap();
        assert_eq!(reader.nzcv_delta_for(&r5), Some(0x6000_0000));

        let r6 = reader.get(6).unwrap();
        assert_eq!(reader.nzcv_delta_for(&r6), Some(0x0000_0000));

        let dump = reader.dump(0, reader.len(), true);
        assert!(
            dump.contains("[SIMD] q0=0x4242424242424242_4242424242424242"),
            "dump missing SIMD line:\n{dump}"
        );
        assert!(
            dump.contains("[NZCV] 0x60000000 (-ZC-)"),
            "dump missing NZCV line:\n{dump}"
        );
    }
}
