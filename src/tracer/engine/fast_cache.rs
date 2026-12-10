use std::cell::UnsafeCell;
use std::mem::size_of;
use std::ptr;
use std::sync::Arc;

use crate::tracer::record::{TraceFilter, TraceRecord, TraceStats};

use super::hooks::merge_allow_ranges_for_unicorn;
use super::sink_switch::TraceSink;

/// 直接映射指令缓存槽位数（65,536 × 24B = 1.5 MiB，按需懒分配；覆盖 256 KiB 连续 ARM64 代码零冲突）
pub(super) const INSN_CACHE_SIZE: usize = 65_536;
pub(super) const INSN_CACHE_MASK: usize = INSN_CACHE_SIZE - 1;

/// `InsnCacheEntry.flags` bit 0：该指令可能改写 `PSTATE.NZCV` 条件标志位
pub(super) const INSN_FLAG_WRITES_NZCV: u32 = 1 << 0;

/// `TraceLevel::Fast` 基本块缓存槽位数（16,384 × 16B = 256 KiB，按需懒分配；单次查表命中整块连续机器码）
pub(super) const FAST_BLOCK_CACHE_SIZE: usize = 16_384;
pub(super) const FAST_BLOCK_CACHE_MASK: usize = FAST_BLOCK_CACHE_SIZE - 1;
/// `TraceLevel::Fast` 机器码连续 Slab 上限（524,288 × 4B = 2 MiB，超出后安全重置）
pub(super) const MAX_FAST_OPCODE_SLAB: usize = 524_288;
pub(super) const FAST_BLOCK_FLAG_CACHE_SYNC: u32 = 1u32 << 31;
pub(super) const FAST_BLOCK_FLAG_WHOLE_ACCEPTED: u32 = 1u32 << 30;
pub(super) const FAST_BLOCK_FLAG_FAST_COMMIT: u32 =
    FAST_BLOCK_FLAG_CACHE_SYNC | FAST_BLOCK_FLAG_WHOLE_ACCEPTED;
pub(super) const FAST_BLOCK_LEN_MASK: u32 = 0x3FFF_FFFF;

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
pub(super) const FULL_REG_MASK: u32 = u32::MAX;

/// 24 字节紧凑直接映射指令缓存槽
#[derive(Clone, Copy)]
#[repr(C)]
pub(super) struct InsnCacheEntry {
    /// 已缓存指令地址（`u64::MAX` 表示空槽位）
    pub(super) pc: u64,
    /// ARM64 32-bit 小端机器码
    pub(super) opcode: u32,
    /// Sound GPR 写掩码：bit `0..=30` = X0..=X30，bit `31` = SP；`FULL_REG_MASK` = 保守全量采样
    pub(super) write_mask: u32,
    /// Sound NEON/SIMD 写掩码：bit `0..=31` = Q0..=Q31；`FULL_REG_MASK` = 保守全量采样
    pub(super) simd_write_mask: u32,
    /// 指令标志位：bit 0 = `INSN_FLAG_WRITES_NZCV`
    pub(super) flags: u32,
}

impl InsnCacheEntry {
    pub(super) const EMPTY: Self = Self {
        pc: u64::MAX,
        opcode: 0,
        write_mask: FULL_REG_MASK,
        simd_write_mask: FULL_REG_MASK,
        flags: INSN_FLAG_WRITES_NZCV,
    };

    #[inline(always)]
    pub(super) const fn writes_nzcv(self) -> bool {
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
pub(super) struct FastBlockEntry {
    /// TB / 子段起始地址（`u64::MAX` 表示空槽位）
    pub(super) pc: u64,
    /// 在 `fast_opcode_slab` 中的起始索引（`u32::MAX` 表示暂停态未填充）
    pub(super) slab_off: u32,
    /// 低 30 位指令数 + bit30 整块放行标记 + bit31 缓存同步标记
    pub(super) len_and_flags: u32,
}

impl FastBlockEntry {
    pub(super) const EMPTY: Self = Self {
        pc: u64::MAX,
        slab_off: u32::MAX,
        len_and_flags: 0,
    };

    #[inline(always)]
    pub(super) const fn is_empty(self) -> bool {
        self.len_and_flags == 0
    }

    #[inline(always)]
    pub(super) const fn insn_count(self) -> usize {
        (self.len_and_flags & FAST_BLOCK_LEN_MASK) as usize
    }

    #[inline(always)]
    pub(super) const fn end_pc(self) -> u64 {
        self.pc.wrapping_add(((self.len_and_flags & FAST_BLOCK_LEN_MASK) as u64) << 2)
    }

    #[inline(always)]
    pub(super) const fn has_cache_sync(self) -> bool {
        (self.len_and_flags & FAST_BLOCK_FLAG_CACHE_SYNC) != 0
    }
}

/// 可在同进程单线程 `ThreadTracePool` 全部每线程 `BinaryTracer` 间零锁共享的指令/基本块解码缓存。
///
/// 避免多线程场景下每个线程各自重复分配 1.5 MiB `insn_cache` / 256 KiB `fast_block_cache`，
/// 并使 `ThreadTracePool::invalidate_all_insn_caches` / `invalidate_all_insn_range` 降至 O(1)。
pub(crate) struct SharedCodeCache {
    pub(super) insn_cache: Box<[InsnCacheEntry]>,
    pub(super) cached_pc_min: u64,
    pub(super) cached_pc_max: u64,
    pub(super) fast_block_cache: Box<[FastBlockEntry]>,
    pub(super) fast_opcode_slab: Vec<u32>,
    pub(super) slab_reset_pending: bool,
    /// 共享此缓存的 Tracer 中当前持有非空 `pending_fast_block` 的计数（维护 `slab_reset_pending` 不变量）
    pub(super) pending_block_count: u32,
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
    pub(super) fn ensure_insn_cache(&mut self) {
        if self.insn_cache.is_empty() {
            self.insn_cache = vec![InsnCacheEntry::EMPTY; INSN_CACHE_SIZE].into_boxed_slice();
            self.cached_pc_min = u64::MAX;
            self.cached_pc_max = 0;
        }
    }

    #[inline]
    pub(super) fn ensure_fast_block_cache(&mut self) {
        if self.fast_block_cache.is_empty() {
            self.fast_block_cache =
                vec![FastBlockEntry::EMPTY; FAST_BLOCK_CACHE_SIZE].into_boxed_slice();
            if self.fast_opcode_slab.capacity() < 4096 {
                self.fast_opcode_slab.reserve(4096);
            }
        }
    }

    #[inline]
    pub(super) fn invalidate_fast_blocks_only(&mut self) {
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
    pub(super) fn finish_deferred_slab_reset(&mut self) {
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
    pub(super) fn inc_pending_blocks(&mut self) {
        let c = self.get_mut();
        c.pending_block_count = c.pending_block_count.saturating_add(1);
    }

    #[inline(always)]
    pub(super) fn dec_pending_blocks(&mut self) {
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
pub(super) enum FastRangeSet {
    All,
    Empty,
    Single(u64, u64),
    Multi(Vec<(u64, u64)>),
}

impl FastRangeSet {
    pub(super) fn build(filter: &TraceFilter, hook_ranges: &[(u64, u64)]) -> Self {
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
    pub(super) fn is_disjoint(&self, start_pc: u64, end_pc: u64) -> bool {
        let last_pc = end_pc.wrapping_sub(4);
        match self {
            Self::All => false,
            Self::Empty => true,
            Self::Single(lo, hi) => last_pc < *lo || start_pc > *hi,
            Self::Multi(ranges) => !ranges.iter().any(|&(lo, hi)| last_pc >= lo && start_pc <= hi),
        }
    }

    #[inline(always)]
    pub(super) fn contains_whole(&self, start_pc: u64, end_pc: u64) -> bool {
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
pub(super) fn clamp_block_to_single_range(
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
pub(super) fn push_fast_records_bulk(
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
