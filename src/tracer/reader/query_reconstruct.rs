use std::collections::{HashMap, HashSet};

use crate::tracer::record::{ExtKind, ExtRecord, TraceRecord};

use super::types::{MemPatternHit, TraceQueryHit};
use super::{is_matching_hle_meta, range_overlaps_u128, read_packed, TraceReader};

impl TraceReader {
    /// 搜索主索引寄存器值匹配的指令记录（原始未偏移接口，保留兼容性）
    pub fn search_value(&self, target: u64) -> Vec<(usize, TraceRecord)> {
        let mut hits = Vec::new();
        for i in 0..self.idx_count {
            let rec = read_packed::<TraceRecord>(&self.idx_buf, i);
            let reg_id = rec.primary_reg_id;
            let reg_val = rec.primary_reg_val;
            if reg_id != 0xFF && reg_val == target {
                hits.push((i, rec));
            }
        }
        hits
    }

    /// 搜索产生目标寄存器值的指令（覆盖 `primary_reg` 与 `RegDeltaExtra`，并归属到实际执行该写入的指令）
    pub fn search_value_attributed(&self, target: u64) -> Vec<(usize, TraceRecord, u8)> {
        let mut hits = Vec::new();
        let mut seq_to_idx: Option<HashMap<u32, usize>> = None;

        for i in 1..self.idx_count {
            let rec = read_packed::<TraceRecord>(&self.idx_buf, i);
            let reg_id = rec.primary_reg_id;
            let reg_val = rec.primary_reg_val;
            if reg_id != 0xFF && reg_val == target {
                let (attr_idx, attr_rec) = self.attribute_pre_exec(i, rec);
                hits.push((attr_idx, attr_rec, reg_id));
            }
        }

        if let Some(mmap) = self.ext_buf.as_ref() {
            for i in 0..self.ext_count {
                let ext = read_packed::<ExtRecord>(mmap, i);
                if ext.kind == ExtKind::RegDeltaExtra as u8 && ext.value == target {
                    let seq = ext.seq_low32;
                    let map = seq_to_idx.get_or_insert_with(|| self.build_seq_index_map());
                    if let Some(&raw_idx) = map.get(&seq) {
                        if raw_idx == 0 {
                            continue;
                        }
                        if let Some(raw_rec) = self.get(raw_idx) {
                            let (attr_idx, attr_rec) = self.attribute_pre_exec(raw_idx, raw_rec);
                            hits.push((attr_idx, attr_rec, ext.size_or_reg));
                        }
                    }
                }
            }
        }

        hits.sort_by_key(|(idx, _, reg)| (*idx, *reg));
        hits
    }

    /// 搜索扩展流中读写值匹配 `target` 的内存事件
    pub fn search_mem_value(&self, target: u64) -> Vec<ExtRecord> {
        let Some(mmap) = self.ext_buf.as_ref() else {
            return Vec::new();
        };
        let mut hits = Vec::new();
        for i in 0..self.ext_count {
            let rec = read_packed::<ExtRecord>(mmap, i);
            if rec.kind == ExtKind::MemRead as u8 || rec.kind == ExtKind::MemWrite as u8 {
                let val = rec.value;
                if val == target {
                    hits.push(rec);
                }
            }
        }
        hits
    }

    /// 返回第一个 `seq_low32 > at_seq`（或回绕纪元边界）的扩展流上界索引
    pub(super) fn ext_end_index_for_seq(&self, at_seq: u32) -> usize {
        let Some(mmap) = self.ext_buf.as_ref() else {
            return 0;
        };
        if self.ext_count == 0 {
            return 0;
        }
        if self.ext_monotonic {
            let mut lo = 0usize;
            let mut hi = self.ext_count;
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                let s = read_packed::<ExtRecord>(mmap, mid).seq_low32;
                if s <= at_seq {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            return lo;
        }
        // 非单调（32 位 seq 回绕）：停在回绕发生前首次超过 at_seq 的位置，防止未来纪元混入
        let mut prev_seq = read_packed::<ExtRecord>(mmap, 0).seq_low32;
        for i in 0..self.ext_count {
            let seq = read_packed::<ExtRecord>(mmap, i).seq_low32;
            if i > 0 && seq < prev_seq {
                // 已发生 2^32 回绕，说明之前纪元全在 at_seq 之前或已结束
                return i;
            }
            if seq > at_seq {
                return i;
            }
            prev_seq = seq;
        }
        self.ext_count
    }

    /// 搜索扩展流中访问了目标内存地址的事件（同时覆盖 Guest 指令访存与 HLE 区间拷贝/填充/分配）
    pub fn search_mem_addr(&self, target_addr: u64) -> Vec<ExtRecord> {
        let Some(mmap) = self.ext_buf.as_ref() else {
            return Vec::new();
        };
        let mut hits = Vec::new();
        let mut i = 0usize;
        while i < self.ext_count {
            let rec = read_packed::<ExtRecord>(mmap, i);
            match ExtKind::from_u8(rec.kind) {
                Some(ExtKind::MemRead) | Some(ExtKind::MemWrite)
                    if rec._pad[0] != crate::tracer::record::EXT_MEM_FLAG_FROM_HLE =>
                {
                    let sz = (rec.size_or_reg as u64).max(1);
                    if range_overlaps_u128(rec.addr, sz, target_addr, 1) {
                        hits.push(rec);
                    }
                }
                Some(ExtKind::HleMemcpy) => {
                    let dst = rec.addr;
                    let src = rec.value;
                    let len = if i + 1 < self.ext_count {
                        let next = read_packed::<ExtRecord>(mmap, i + 1);
                        if is_matching_hle_meta(rec, next) {
                            i += 1;
                            next.value
                        } else {
                            0
                        }
                    } else {
                        0
                    };
                    let in_dst = len > 0 && range_overlaps_u128(dst, len, target_addr, 1);
                    let in_src = len > 0 && range_overlaps_u128(src, len, target_addr, 1);
                    if in_dst || in_src || target_addr == dst || target_addr == src {
                        hits.push(rec);
                    }
                }
                Some(ExtKind::HleMemset) | Some(ExtKind::HleMalloc) => {
                    let dst = rec.addr;
                    let len = rec.value;
                    if target_addr == dst
                        || (len > 0 && range_overlaps_u128(dst, len, target_addr, 1))
                    {
                        hits.push(rec);
                    }
                }
                Some(ExtKind::HleFree) if rec.addr == target_addr => {
                    hits.push(rec);
                }
                _ => {}
            }
            i += 1;
        }
        hits
    }

    /// 回放 `.ext` 中的 `MemWrite` 与 HLE `memcpy`/`memset` 字节流，搜索连续内存写入拼出的目标字节序列
    pub fn search_mem_bytes(&self, pattern: &[u8]) -> Vec<MemPatternHit> {
        self.search_mem_bytes_bounded(pattern, None, None, 0)
    }

    /// 带 `min_seq` / `max_seq` / `limit` 提前终止的字节流匹配
    ///
    /// 采用 4KB 页块影子内存（`PagedShadowMem`）+ 256-bit 字节集合 O(1) 剪枝 +
    /// `HleMemset` 边界数学剪枝 + 页内连续切片 SIMD 锚点扫描（`WildcardMatcher`）。
    pub fn search_mem_bytes_bounded(
        &self,
        pattern: &[u8],
        min_seq: Option<u32>,
        max_seq: Option<u32>,
        limit: usize,
    ) -> Vec<MemPatternHit> {
        if pattern.is_empty() {
            return Vec::new();
        }
        let Some(mmap) = self.ext_buf.as_ref() else {
            return Vec::new();
        };
        let end_idx = max_seq
            .map(|hi| self.ext_end_index_for_seq(hi))
            .unwrap_or(self.ext_count);
        let pat_len = pattern.len();
        let matcher = crate::mem_match::WildcardMatcher::from_exact(pattern);
        let mut mem = crate::mem_match::PagedShadowMem::new();
        let mut hits = Vec::new();
        // 按 `seq_low32` 追踪同指令已命中地址集合，避免 `STP` 等同 seq 多写指令重复上报
        let mut dedup_seq: Option<u32> = None;
        let mut dedup_addrs: HashSet<u64> = HashSet::new();

        let check_range = |mem: &crate::mem_match::PagedShadowMem,
                           start_lo: u64,
                           start_hi: u64,
                           seq: u32,
                           pc: u64,
                           hits: &mut Vec<MemPatternHit>,
                           dedup_seq: &mut Option<u32>,
                           dedup_addrs: &mut HashSet<u64>|
         -> bool {
            if *dedup_seq != Some(seq) {
                if !dedup_addrs.is_empty() {
                    dedup_addrs.clear();
                }
                *dedup_seq = Some(seq);
            }
            let mut stopped = false;
            let _ = mem.scan_candidates(start_lo, start_hi, pattern, &matcher, |candidate| {
                if dedup_addrs.insert(candidate) {
                    hits.push(MemPatternHit {
                        seq_low32: seq,
                        pc,
                        addr: candidate,
                        matched_len: pat_len,
                    });
                    if limit > 0 && hits.len() >= limit {
                        stopped = true;
                        return std::ops::ControlFlow::Break(());
                    }
                }
                std::ops::ControlFlow::Continue(())
            });
            stopped
        };

        let check_window = |mem: &crate::mem_match::PagedShadowMem,
                            start_addr: u64,
                            write_len: usize,
                            seq: u32,
                            pc: u64,
                            hits: &mut Vec<MemPatternHit>,
                            dedup_seq: &mut Option<u32>,
                            dedup_addrs: &mut HashSet<u64>|
         -> bool {
            if let Some(lo) = min_seq {
                if seq < lo {
                    return false;
                }
            }
            let start_lo = start_addr.saturating_sub((pat_len - 1) as u64);
            let start_hi = start_addr.saturating_add((write_len.saturating_sub(1)) as u64);
            check_range(
                mem,
                start_lo,
                start_hi,
                seq,
                pc,
                hits,
                dedup_seq,
                dedup_addrs,
            )
        };

        let mut i = 0usize;
        while i < end_idx {
            let rec = read_packed::<ExtRecord>(mmap, i);
            match ExtKind::from_u8(rec.kind) {
                Some(ExtKind::MemWrite) => {
                    let sz = (rec.size_or_reg as usize).clamp(1, 8);
                    let addr = rec.addr;
                    let bytes = rec.value.to_le_bytes();
                    let written = &bytes[..sz];
                    mem.write_bytes(addr, written);
                    // O(1) 字节集合剪枝：若本次写入的字节无一出现在 pattern 中，则覆盖区间内不可能匹配
                    if matcher.contains_any_byte(written)
                        && check_window(
                            &mem,
                            addr,
                            sz,
                            rec.seq_low32,
                            rec.pc,
                            &mut hits,
                            &mut dedup_seq,
                            &mut dedup_addrs,
                        )
                    {
                        break;
                    }
                }
                Some(ExtKind::HleMemcpy) => {
                    let dst = rec.addr;
                    let src = rec.value;
                    let hle_seq = rec.seq_low32;
                    let mut len = 0usize;
                    if i + 1 < end_idx {
                        let next = read_packed::<ExtRecord>(mmap, i + 1);
                        if is_matching_hle_meta(rec, next) {
                            len = next.value.min(1 << 20) as usize;
                            i += 1;
                        }
                    }
                    // 原子吸收紧随其后的同 seq HLE 合成 MemWrite（防止 stale src 与 8B 分块写产生半新半旧拼缝）
                    let mut synth_chunks: Vec<(u64, usize, [u8; 8])> = Vec::new();
                    while i + 1 < end_idx {
                        let peek = read_packed::<ExtRecord>(mmap, i + 1);
                        if peek.seq_low32 == hle_seq
                            && peek.kind == ExtKind::MemWrite as u8
                            && peek._pad[0] == crate::tracer::record::EXT_MEM_FLAG_FROM_HLE
                        {
                            let sz = (peek.size_or_reg as usize).clamp(1, 8);
                            synth_chunks.push((peek.addr, sz, peek.value.to_le_bytes()));
                            i += 1;
                        } else {
                            break;
                        }
                    }
                    if len > 0 {
                        mem.copy_range(dst, src, len);
                        for &(w_addr, sz, ref bytes) in &synth_chunks {
                            mem.write_bytes(w_addr, &bytes[..sz]);
                        }
                        if check_window(
                            &mem,
                            dst,
                            len,
                            rec.seq_low32,
                            rec.pc,
                            &mut hits,
                            &mut dedup_seq,
                            &mut dedup_addrs,
                        ) {
                            break;
                        }
                    }
                }
                Some(ExtKind::HleMemset) => {
                    let dst = rec.addr;
                    let fill = rec.size_or_reg;
                    let len = rec.value.min(1 << 20) as usize;
                    let hle_seq = rec.seq_low32;
                    // 跳过紧随其后的冗余 HLE 合成 MemWrite，完整保留大块 memset 的 O(1) 数学边界剪枝性能！
                    while i + 1 < end_idx {
                        let peek = read_packed::<ExtRecord>(mmap, i + 1);
                        if peek.seq_low32 == hle_seq
                            && peek.kind == ExtKind::MemWrite as u8
                            && peek._pad[0] == crate::tracer::record::EXT_MEM_FLAG_FROM_HLE
                        {
                            i += 1;
                        } else {
                            break;
                        }
                    }
                    if len > 0 {
                        mem.fill_bytes(dst, fill, len);
                        if min_seq.is_none_or(|lo| rec.seq_low32 >= lo) {
                            if !matcher.contains_byte(fill) {
                                // fill 不在 pattern 中：任何覆盖 [dst, dst+len) 的窗口都不可能匹配
                            } else if matcher.all_same_exact() != Some(fill)
                                && len > pat_len.saturating_mul(2)
                                && dst.checked_add(len as u64).is_some()
                            {
                                // 大块 memset 数学剪枝：内部全为 fill 绝不可匹配，仅检查左右两个 pat_len-1 拼接边界
                                let mut stop = false;
                                if pat_len > 1 && dst > 0 {
                                    let left_lo = dst.saturating_sub((pat_len - 1) as u64);
                                    let left_hi = dst - 1;
                                    stop = check_range(
                                        &mem,
                                        left_lo,
                                        left_hi,
                                        rec.seq_low32,
                                        rec.pc,
                                        &mut hits,
                                        &mut dedup_seq,
                                        &mut dedup_addrs,
                                    );
                                }
                                if !stop && pat_len > 1 {
                                    let right_end = dst + len as u64 - 1;
                                    let right_lo = dst + len as u64 - (pat_len - 1) as u64;
                                    stop = check_range(
                                        &mem,
                                        right_lo,
                                        right_end,
                                        rec.seq_low32,
                                        rec.pc,
                                        &mut hits,
                                        &mut dedup_seq,
                                        &mut dedup_addrs,
                                    );
                                }
                                if stop {
                                    break;
                                }
                            } else if check_window(
                                &mem,
                                dst,
                                len,
                                rec.seq_low32,
                                rec.pc,
                                &mut hits,
                                &mut dedup_seq,
                                &mut dedup_addrs,
                            ) {
                                break;
                            }
                        }
                    }
                }
                _ => {}
            }
            i += 1;
        }
        hits
    }

    /// Omniscient 按值查询写入事件（支持按宽度 1..=8 小端匹配直接写或拼字节写，带 `min_seq`/`max_seq`/`limit` 提前终止）
    pub fn query_writes_by_value(
        &self,
        value: u64,
        width: u8,
        min_seq: Option<u32>,
        max_seq: Option<u32>,
        limit: usize,
    ) -> Vec<TraceQueryHit> {
        let w = width.clamp(1, 8) as usize;
        let masked_val = if w == 8 {
            value
        } else {
            value & ((1u64 << (w * 8)) - 1)
        };
        let pat = &masked_val.to_le_bytes()[..w];
        let hits = self.search_mem_bytes_bounded(pat, min_seq, max_seq, limit);
        hits.into_iter()
            .map(|h| TraceQueryHit {
                seq_low32: h.seq_low32,
                pc: h.pc,
                addr: h.addr,
                size: w as u64,
                kind: "write",
                value: masked_val,
                src: 0,
            })
            .collect()
    }

    /// Omniscient 地址历史查询：列出访问 `[addr, addr+len)` 的全部事件（支持 `at_seq` 截断上限与 `u64::MAX` 安全区间比较）
    pub fn query_addr_history(
        &self,
        addr: u64,
        len: u64,
        at_seq: Option<u32>,
        writes_only: bool,
        limit: usize,
    ) -> Vec<TraceQueryHit> {
        self.query_addr_history_in_range(addr, len, None, at_seq, writes_only, limit)
    }

    /// Omniscient 地址历史查询（支持 `min_seq`..=`max_seq` 闭区间过滤）
    pub fn query_addr_history_in_range(
        &self,
        addr: u64,
        len: u64,
        min_seq: Option<u32>,
        max_seq: Option<u32>,
        writes_only: bool,
        limit: usize,
    ) -> Vec<TraceQueryHit> {
        self.query_addr_history_filtered(
            addr,
            len,
            min_seq,
            max_seq,
            !writes_only,
            true,
            true,
            limit,
        )
    }

    /// Omniscient 地址历史精细查询（支持 `min_seq`..=`max_seq`、读/写独立过滤与 `--no-hle` 开关）
    #[allow(clippy::too_many_arguments)]
    pub fn query_addr_history_filtered(
        &self,
        addr: u64,
        len: u64,
        min_seq: Option<u32>,
        max_seq: Option<u32>,
        include_reads: bool,
        include_writes: bool,
        include_hle: bool,
        limit: usize,
    ) -> Vec<TraceQueryHit> {
        let Some(mmap) = self.ext_buf.as_ref() else {
            return Vec::new();
        };
        let q_len = len.max(1);
        let end_idx = max_seq
            .map(|hi| self.ext_end_index_for_seq(hi))
            .unwrap_or(self.ext_count);
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < end_idx {
            let rec = read_packed::<ExtRecord>(mmap, i);
            let seq = rec.seq_low32;
            let seq_ok = min_seq.is_none_or(|lo| seq >= lo);
            match ExtKind::from_u8(rec.kind) {
                Some(ExtKind::MemWrite)
                    if seq_ok
                        && include_writes
                        && rec._pad[0] != crate::tracer::record::EXT_MEM_FLAG_FROM_HLE =>
                {
                    let sz = (rec.size_or_reg as u64).max(1);
                    if range_overlaps_u128(rec.addr, sz, addr, q_len) {
                        out.push(TraceQueryHit {
                            seq_low32: seq,
                            pc: rec.pc,
                            addr: rec.addr,
                            size: sz,
                            kind: "write",
                            value: rec.value,
                            src: 0,
                        });
                    }
                }
                Some(ExtKind::MemRead) if seq_ok && include_reads => {
                    let sz = (rec.size_or_reg as u64).max(1);
                    if range_overlaps_u128(rec.addr, sz, addr, q_len) {
                        out.push(TraceQueryHit {
                            seq_low32: seq,
                            pc: rec.pc,
                            addr: rec.addr,
                            size: sz,
                            kind: "read",
                            value: rec.value,
                            src: 0,
                        });
                    }
                }
                Some(ExtKind::HleMemcpy) => {
                    let dst = rec.addr;
                    let src = rec.value;
                    let mut hlen = 0u64;
                    if i + 1 < end_idx {
                        let next = read_packed::<ExtRecord>(mmap, i + 1);
                        if is_matching_hle_meta(rec, next) {
                            hlen = next.value;
                            i += 1;
                        }
                    }
                    if seq_ok && include_hle {
                        let dst_hit = include_writes
                            && hlen > 0
                            && range_overlaps_u128(dst, hlen, addr, q_len);
                        let src_hit = include_reads
                            && hlen > 0
                            && range_overlaps_u128(src, hlen, addr, q_len);
                        if dst_hit || src_hit {
                            let kind = match rec.size_or_reg {
                                1 => "hle_memmove",
                                2 => "hle_realloc_copy",
                                _ => "hle_memcpy",
                            };
                            out.push(TraceQueryHit {
                                seq_low32: seq,
                                pc: rec.pc,
                                addr: dst,
                                size: hlen,
                                kind,
                                value: hlen,
                                src,
                            });
                        }
                    }
                }
                Some(ExtKind::HleMemset) if seq_ok && include_hle && include_writes => {
                    let dst = rec.addr;
                    let hlen = rec.value;
                    if hlen > 0 && range_overlaps_u128(dst, hlen, addr, q_len) {
                        let kind = match rec._pad[0] {
                            1 => "hle_bzero",
                            2 => "hle_calloc_zero",
                            _ => "hle_memset",
                        };
                        out.push(TraceQueryHit {
                            seq_low32: seq,
                            pc: rec.pc,
                            addr: dst,
                            size: hlen,
                            kind,
                            value: rec.size_or_reg as u64,
                            src: 0,
                        });
                    }
                }
                Some(ExtKind::HleSource) if seq_ok && include_hle && include_writes => {
                    let dst = rec.addr;
                    let mut hlen = u64::from(rec._pad[0]);
                    if i + 1 < end_idx {
                        let next = read_packed::<ExtRecord>(mmap, i + 1);
                        if next.kind == ExtKind::HleMeta as u8 && is_matching_hle_meta(rec, next) {
                            hlen = next.value;
                            i += 1;
                        }
                    }
                    if dst != 0 && hlen > 0 && range_overlaps_u128(dst, hlen, addr, q_len) {
                        let kind = match rec.size_or_reg {
                            3 => "hle_time",
                            4 => "hle_getrandom",
                            5 => "hle_gettimeofday",
                            6 => "hle_clock_gettime",
                            _ => "hle_source",
                        };
                        out.push(TraceQueryHit {
                            seq_low32: seq,
                            pc: rec.pc,
                            addr: dst,
                            size: hlen,
                            kind,
                            value: rec.value,
                            src: 0,
                        });
                    }
                }
                _ => {}
            }
            if limit > 0 && out.len() >= limit {
                break;
            }
            i += 1;
        }
        out
    }

    /// 重建任意指令下标 `target_idx` **执行前**的完整寄存器快照 `(regs[0..32], pc)`（基于入口快照 + 增量前向回放）
    ///
    /// - 索引 `0` 的 `initial_reg_snapshot()` 保存入口初始寄存器快照（如 `X0..X7` / `SP`）；
    /// - 之后对 `idx in 0..end` 累加 `reg_deltas_for(idx)`（指令 `idx` 执行后的变更，存于记录 `idx+1`）；
    /// - 因此回放到 `target_idx` 得到的正是进入 `target_idx` 该条指令执行前的精确寄存器值（如函数入口 `X0/X1`）。
    pub fn reconstruct_regs_at(&self, target_idx: usize) -> ([Option<u64>; 32], Option<u64>) {
        let mut regs: [Option<u64>; 32] = [None; 32];
        if self.is_empty() {
            return (regs, None);
        }
        for (rid, val) in self.initial_reg_snapshot() {
            if (rid as usize) < 32 {
                regs[rid as usize] = Some(val);
            }
        }
        let end = target_idx.min(self.len() - 1);
        for idx in 0..end {
            // 若出现 seq_low32 断层（中间缺失未录制指令），清空已知寄存器避免沿用陈旧值；
            // 同时先按 next.reg_diff_mask 清空被修改但因缺失 `.ext`（如 TraceLevel::RegDelta）未能读到新值的寄存器。
            if let (Some(cur), Some(next)) = (self.get(idx), self.get(idx + 1)) {
                if next.seq_low32 != cur.seq_low32.wrapping_add(1) {
                    regs = [None; 32];
                    continue;
                }
                let mask = next.reg_diff_mask;
                if mask != 0 {
                    for (r, slot) in regs.iter_mut().enumerate() {
                        if (mask & (1u32 << r)) != 0 {
                            *slot = None;
                        }
                    }
                }
            }
            for (rid, val) in self.reg_deltas_for(idx) {
                if (rid as usize) < 32 {
                    regs[rid as usize] = Some(val);
                }
            }
        }
        let pc = self.get(end).map(|r| r.pc);
        (regs, pc)
    }

    /// 组合重建指定时刻 `at_seq` 的内存缓冲：优先回放 `<= at_seq` 的写入快照，
    /// 对仍为 `None`（未在轨迹中写入的只读输入/常量区）的字节槽位，按需补充 `<= at_seq` 未被覆盖的 `MemRead` 或 `> at_seq` 首次写入前的 `MemRead`。
    pub fn reconstruct_mem_with_reads_at(
        &self,
        addr: u64,
        len: usize,
        at_seq: u32,
        include_later_reads: bool,
    ) -> Vec<Option<u8>> {
        let mut out = self.reconstruct_mem_at(addr, len, at_seq);
        if len == 0 || !out.iter().any(Option::is_none) {
            return out;
        }
        let Some(mmap) = self.ext_buf.as_ref() else {
            return out;
        };
        let end_u128 = (addr as u128).saturating_add(len as u128);
        let start_u128 = addr as u128;

        // 辅助：解析写入类扩展记录（MemWrite/HleMemset/HleMemcpy/HleSource）的覆盖字节区间，并推进配套 HleMeta 下标
        let decode_write_span = |rec: ExtRecord,
                                 i: &mut usize,
                                 limit: usize|
         -> Option<(u64, u64)> {
            match ExtKind::from_u8(rec.kind) {
                Some(ExtKind::MemWrite) => Some((rec.addr, (rec.size_or_reg as u64).clamp(1, 8))),
                Some(ExtKind::HleMemset) => {
                    (rec.addr != 0 && rec.value > 0).then_some((rec.addr, rec.value))
                }
                Some(ExtKind::HleMemcpy) => {
                    let hlen = if *i + 1 < limit {
                        let next = read_packed::<ExtRecord>(mmap, *i + 1);
                        if is_matching_hle_meta(rec, next) {
                            *i += 1;
                            next.value
                        } else {
                            0
                        }
                    } else {
                        0
                    };
                    (rec.addr != 0 && hlen > 0).then_some((rec.addr, hlen))
                }
                Some(ExtKind::HleSource) => {
                    let hlen = if *i + 1 < limit {
                        let next = read_packed::<ExtRecord>(mmap, *i + 1);
                        if is_matching_hle_meta(rec, next) {
                            *i += 1;
                            next.value
                        } else {
                            u64::from(rec._pad[0])
                        }
                    } else {
                        u64::from(rec._pad[0])
                    };
                    (rec.addr != 0 && hlen > 0).then_some((rec.addr, hlen))
                }
                _ => None,
            }
        };

        // 1) 顺序扫描 <= at_seq 的 MemRead，同时遇到任意覆盖写事件（含 HLE）即清空对应 pre_reads 防止旧值穿透
        let end_idx = self.ext_end_index_for_seq(at_seq);
        let mut pre_reads: Vec<Option<u8>> = vec![None; len];
        let mut i = 0usize;
        while i < end_idx {
            let rec = read_packed::<ExtRecord>(mmap, i);
            if rec.seq_low32 > at_seq {
                i += 1;
                continue;
            }
            if rec.kind == ExtKind::MemRead as u8 {
                let sz = (rec.size_or_reg as usize).clamp(1, 8) as u64;
                if range_overlaps_u128(rec.addr, sz, addr, len as u64) {
                    let raw = rec.value.to_le_bytes();
                    for (off, &bv) in raw[..sz as usize].iter().enumerate() {
                        let a128 = (rec.addr as u128) + (off as u128);
                        if a128 >= start_u128 && a128 < end_u128 {
                            pre_reads[(a128 - start_u128) as usize] = Some(bv);
                        }
                    }
                }
            } else if let Some((w_addr, w_len)) = decode_write_span(rec, &mut i, end_idx) {
                if range_overlaps_u128(w_addr, w_len, addr, len as u64) {
                    let lo = (w_addr as u128).max(start_u128);
                    let hi = (w_addr as u128).saturating_add(w_len as u128).min(end_u128);
                    for a128 in lo..hi {
                        pre_reads[(a128 - start_u128) as usize] = None;
                    }
                }
            }
            i += 1;
        }
        for (slot, pre) in out.iter_mut().zip(pre_reads) {
            if slot.is_none() {
                *slot = pre;
            }
        }
        if !include_later_reads || !out.iter().any(Option::is_none) {
            return out;
        }

        // 2) 对仍未知的槽位，从 `> at_seq` 顺序扫描首次 MemRead（遇任意普通写或 HLE 写即锁死该槽位）
        let mut written_after = vec![false; len];
        let mut remaining = out.iter().filter(|b| b.is_none()).count();
        let scan_start = if self.ext_monotonic { end_idx } else { 0 };
        let mut j = scan_start;
        while j < self.ext_count && remaining > 0 {
            let rec = read_packed::<ExtRecord>(mmap, j);
            if rec.seq_low32 <= at_seq {
                j += 1;
                continue;
            }
            if rec.kind == ExtKind::MemRead as u8 {
                let sz = (rec.size_or_reg as usize).clamp(1, 8) as u64;
                if range_overlaps_u128(rec.addr, sz, addr, len as u64) {
                    let raw = rec.value.to_le_bytes();
                    for (off, &bv) in raw[..sz as usize].iter().enumerate() {
                        let a128 = (rec.addr as u128) + (off as u128);
                        if a128 >= start_u128 && a128 < end_u128 {
                            let slot_idx = (a128 - start_u128) as usize;
                            if out[slot_idx].is_none() && !written_after[slot_idx] {
                                out[slot_idx] = Some(bv);
                                remaining = remaining.saturating_sub(1);
                            }
                        }
                    }
                }
            } else if let Some((w_addr, w_len)) = decode_write_span(rec, &mut j, self.ext_count) {
                if range_overlaps_u128(w_addr, w_len, addr, len as u64) {
                    let lo = (w_addr as u128).max(start_u128);
                    let hi = (w_addr as u128).saturating_add(w_len as u128).min(end_u128);
                    for a128 in lo..hi {
                        let slot_idx = (a128 - start_u128) as usize;
                        if out[slot_idx].is_none() && !written_after[slot_idx] {
                            written_after[slot_idx] = true;
                            remaining = remaining.saturating_sub(1);
                        }
                    }
                }
            }
            j += 1;
        }
        out
    }

    /// 重建任意时刻 `at_seq` 时内存区间 `[addr, addr + len)` 的最近写入字节快照（逆向 O(len) 内存、无 1MiB 截断、全部槽位解出即早停）
    pub fn reconstruct_mem_at(&self, addr: u64, len: usize, at_seq: u32) -> Vec<Option<u8>> {
        let mut out = vec![None; len];
        let Some(mmap) = self.ext_buf.as_ref() else {
            return out;
        };
        if len == 0 {
            return out;
        }
        let end_idx = self.ext_end_index_for_seq(at_seq);
        if end_idx == 0 {
            return out;
        }
        // 每个目标字节槽位当前追寻的物理地址（None 表示已解出具体字节值或超出 u64 边界）
        let mut cur_addr: Vec<Option<u64>> =
            (0..len).map(|off| addr.checked_add(off as u64)).collect();
        let mut remaining = cur_addr.iter().filter(|a| a.is_some()).count();

        let mut i = end_idx;
        while i > 0 && remaining > 0 {
            i -= 1;
            let rec = read_packed::<ExtRecord>(mmap, i);
            match ExtKind::from_u8(rec.kind) {
                Some(ExtKind::MemWrite) => {
                    let sz = (rec.size_or_reg as usize).clamp(1, 8) as u64;
                    let w_start = rec.addr as u128;
                    let w_end = w_start + sz as u128;
                    let bytes = rec.value.to_le_bytes();
                    for (slot, slot_addr) in cur_addr.iter_mut().enumerate() {
                        if let Some(a) = *slot_addr {
                            let a128 = a as u128;
                            if a128 >= w_start && a128 < w_end {
                                let off = (a128 - w_start) as usize;
                                out[slot] = Some(bytes[off]);
                                *slot_addr = None;
                                remaining -= 1;
                            }
                        }
                    }
                }
                Some(ExtKind::HleMemset) => {
                    let hlen = rec.value;
                    if hlen > 0 {
                        let d_start = rec.addr as u128;
                        let d_end = d_start + hlen as u128;
                        let fill = rec.size_or_reg;
                        for (slot, slot_addr) in cur_addr.iter_mut().enumerate() {
                            if let Some(a) = *slot_addr {
                                let a128 = a as u128;
                                if a128 >= d_start && a128 < d_end {
                                    out[slot] = Some(fill);
                                    *slot_addr = None;
                                    remaining -= 1;
                                }
                            }
                        }
                    }
                }
                Some(ExtKind::HleSource) => {
                    let dst = rec.addr;
                    let hlen = u64::from(rec._pad[0]);
                    if dst != 0 && hlen > 0 {
                        let d_start = dst as u128;
                        let d_end = d_start + hlen as u128;
                        let first8 = rec.value.to_le_bytes();
                        for (slot, slot_addr) in cur_addr.iter_mut().enumerate() {
                            if let Some(a) = *slot_addr {
                                let a128 = a as u128;
                                if a128 >= d_start && a128 < d_end {
                                    let off = (a128 - d_start) as usize;
                                    if off < 8 {
                                        out[slot] = Some(first8[off]);
                                    } else {
                                        // 8..hlen 的精确字节未内联于 HleSource，置为 None 防止穿透到更早的 memset 脏值
                                        out[slot] = None;
                                    }
                                    *slot_addr = None;
                                    remaining -= 1;
                                }
                            }
                        }
                    }
                }
                Some(ExtKind::HleMeta) if i > 0 => {
                    // 逆向扫描遇到 HleMeta 时与前一条 HleMemcpy 或 HleSource 精确配对
                    let prev = read_packed::<ExtRecord>(mmap, i - 1);
                    if prev.kind == ExtKind::HleMemcpy as u8 && is_matching_hle_meta(prev, rec) {
                        i -= 1;
                        let hlen = rec.value;
                        if hlen > 0 {
                            let d_start = prev.addr as u128;
                            let d_end = d_start + hlen as u128;
                            let s_start = prev.value;
                            for slot_addr in cur_addr.iter_mut() {
                                if let Some(a) = *slot_addr {
                                    let a128 = a as u128;
                                    if a128 >= d_start && a128 < d_end {
                                        let off = (a128 - d_start) as u64;
                                        *slot_addr = s_start.checked_add(off);
                                        if slot_addr.is_none() {
                                            remaining -= 1;
                                        }
                                    }
                                }
                            }
                        }
                    } else if prev.kind == ExtKind::HleSource as u8
                        && is_matching_hle_meta(prev, rec)
                    {
                        i -= 1;
                        let dst = prev.addr;
                        let hlen = rec.value;
                        if dst != 0 && hlen > 0 {
                            let d_start = dst as u128;
                            let d_end = d_start + hlen as u128;
                            let first8 = prev.value.to_le_bytes();
                            for (slot, slot_addr) in cur_addr.iter_mut().enumerate() {
                                if let Some(a) = *slot_addr {
                                    let a128 = a as u128;
                                    if a128 >= d_start && a128 < d_end {
                                        let off = (a128 - d_start) as usize;
                                        out[slot] = if off < 8 { Some(first8[off]) } else { None };
                                        *slot_addr = None;
                                        remaining -= 1;
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        out
    }
}
