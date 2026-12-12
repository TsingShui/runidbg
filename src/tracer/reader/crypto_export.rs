use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::tracer::record::{ExtKind, ExtRecord, TraceRecord};

use super::types::CryptoHitGroup;
use super::{is_matching_hle_meta, read_packed, TraceReader};

impl TraceReader {
    /// 自动扫描 Trace 中出现的常见密码学算法常量（MD5/SHA1/SHA256/SM3/SM4/AES/ChaCha/CRC32/TEA/MurmurHash3）
    pub fn scan_crypto(&self) -> Vec<CryptoHitGroup> {
        const SIGNATURES: &[(&str, u32)] = &[
            // MD5 IV & round constants
            ("MD5", 0x6745_2301),
            ("MD5", 0xefcd_ab89),
            ("MD5", 0x98ba_dcfe),
            ("MD5", 0x1032_5476),
            ("MD5", 0xd76a_a478),
            ("MD5", 0xe8c7_b756),
            // SHA-1 unique H4 & round constants
            ("SHA-1", 0xc3d2_e1f0),
            ("SHA-1", 0x5a82_7999),
            ("SHA-1", 0x6ed9_eba1),
            ("SHA-1", 0x8f1b_bcdc),
            ("SHA-1", 0xca62_c1d6),
            // SHA-256 IV & K0
            ("SHA-256", 0x6a09_e667),
            ("SHA-256", 0xbb67_ae85),
            ("SHA-256", 0x3c6e_f372),
            ("SHA-256", 0xa54f_f53a),
            ("SHA-256", 0x428a_2f98),
            // SM3 IV & Tj
            ("SM3", 0x7380_166f),
            ("SM3", 0x4914_b2b9),
            ("SM3", 0x1724_42d7),
            ("SM3", 0xda8a_0600),
            ("SM3", 0x79cc_4519),
            ("SM3", 0x7a87_9d8a),
            // SM4 FK
            ("SM4", 0xa3b1_bac6),
            ("SM4", 0x56aa_3350),
            ("SM4", 0x677d_9197),
            ("SM4", 0xb270_22dc),
            // AES S-box / T-table / Rcon words
            ("AES", 0x637c_777b),
            ("AES", 0x7b77_7c63),
            ("AES", 0xc663_63a5),
            ("AES", 0xa563_63c6),
            ("AES", 0xf87c_7c84),
            ("AES", 0xee77_7799),
            ("AES", 0xf67b_7b8d),
            // Simon-128/256 z-sequence & key schedule constants
            ("Simon", 0xffff_fffc),
            ("Simon", 0x3369_f885),
            ("Simon", 0x192c_0ef5),
            ("Simon", 0x3dc9_4c3a),
            ("Simon", 0x046d_678b),
            // ChaCha20 / Salsa20 "expand 32-byte k"
            ("ChaCha20/Salsa20", 0x6170_7865),
            ("ChaCha20/Salsa20", 0x3320_646e),
            ("ChaCha20/Salsa20", 0x7962_2d32),
            ("ChaCha20/Salsa20", 0x6b20_6574),
            // CRC32
            ("CRC32", 0xedb8_8320),
            ("CRC32", 0x04c1_1db7),
            // TEA / XTEA / XXTEA
            ("TEA/XTEA", 0x9e37_79b9),
            ("TEA/XTEA", 0x61c8_8647),
            ("TEA/XTEA", 0xc6ef_3720),
            // MurmurHash3
            ("MurmurHash3", 0xcc9e_2d51),
            ("MurmurHash3", 0x1b87_3593),
            ("MurmurHash3", 0x85eb_ca6b),
        ];
        const SIGNATURES_64: &[(&str, u64)] = &[
            // 仅保留高熵 64-bit z 序列 / AES S-Box 常量（避免 -4i64 即 0xfffffffffffffffc 在普通代码中误报）
            ("Simon-128", 0x3369_f885_192c_0ef5),
            ("Simon-128", 0x3dc9_4c3a_046d_678b),
            ("AES", 0x76ab_d7fe_2b67_0130),
            ("AES", 0xc56f_6bf2_7b77_7c63),
        ];

        let mut const_map: HashMap<u32, Vec<&'static str>> = HashMap::new();
        for &(algo, val) in SIGNATURES {
            const_map.entry(val).or_default().push(algo);
        }
        let mut const_map64: HashMap<u64, Vec<&'static str>> = HashMap::new();
        for &(algo, val) in SIGNATURES_64 {
            const_map64.entry(val).or_default().push(algo);
        }

        // algo -> Vec<(idx, pc, constant)>
        let mut raw_hits: BTreeMap<&'static str, Vec<(usize, u64, u32)>> = BTreeMap::new();

        for i in 0..self.idx_count {
            let rec = read_packed::<TraceRecord>(&self.idx_buf, i);
            let op = rec.opcode;
            // 检测 ARMv8 硬件 AES 指令（AESE / AESD / AESMC / AESIMC）
            if matches!(
                op & 0xFFFF_FC00,
                0x4E28_4800 | 0x4E28_5800 | 0x4E28_6800 | 0x4E28_7800
            ) {
                let pc = rec.pc;
                raw_hits
                    .entry("AES (ARMv8-CE)")
                    .or_default()
                    .push((i, pc, op & 0xFFFF_FC00));
            }
            let reg_id = rec.primary_reg_id;
            if i > 0 && reg_id != 0xFF {
                let val = rec.primary_reg_val;
                if let Some(algos) = const_map64.get(&val) {
                    let (attr_idx, attr_rec) = self.attribute_pre_exec(i, rec);
                    let pc = attr_rec.pc;
                    for &algo in algos {
                        raw_hits
                            .entry(algo)
                            .or_default()
                            .push((attr_idx, pc, val as u32));
                    }
                }
                if val <= u32::MAX as u64 {
                    let v32 = val as u32;
                    if let Some(algos) = const_map.get(&v32) {
                        let (attr_idx, attr_rec) = self.attribute_pre_exec(i, rec);
                        let pc = attr_rec.pc;
                        for &algo in algos {
                            raw_hits.entry(algo).or_default().push((attr_idx, pc, v32));
                        }
                    }
                }
            }
        }

        let mut direct_groups: Vec<CryptoHitGroup> = Vec::new();
        if let Some(mmap) = self.ext_buf.as_ref() {
            use crate::tracer::decompile::{AES_INV_SBOX, AES_SBOX};
            let mut seq_to_idx: Option<HashMap<u32, usize>> = None;
            // 检测软件 AES S-Box / Inv-S-Box 字节查表（Pass 1 用 64 项 O(1) 逆表收集候选基址 ->
            // Pass 2 按读簇窗口做全 256B 零错配 + 只读性 + 非 ASCII 分布校验，兼容动态初始化/栈复用 S-Box）
            // 与 RC4 256B 状态写（支持时间分窗与跨 256B 页非对齐 S[256] 拼接，要求 write_cnt >= 400）
            let mut aes_sbox_inv = [255u8; 256];
            for (idx, &v) in AES_SBOX.iter().enumerate() {
                aes_sbox_inv[v as usize] = idx as u8;
            }
            let mut aes_inv_sbox_inv = [255u8; 256];
            for (idx, &v) in AES_INV_SBOX.iter().enumerate() {
                aes_inv_sbox_inv[v as usize] = idx as u8;
            }

            #[derive(Clone)]
            struct Rc4PageWindow {
                page: u64,
                off_bits: [u64; 4],
                val_bits: [u64; 4],
                first_seq: u32,
                last_seq: u32,
                first_pc: u64,
                write_cnt: usize,
                /// 重复覆写同一偏移的次数（单遍 memcpy/解压缩为 0；RC4 初始化+KSA 置换 >= 256）
                overwrite_cnt: usize,
            }
            const RC4_WINDOW_GAP: u32 = 10_000;
            let mut aes_sbox_cands: HashMap<(u64, bool), u64> = HashMap::new();
            let mut rc4_active: HashMap<u64, Rc4PageWindow> = HashMap::new();
            let mut rc4_finished: Vec<Rc4PageWindow> = Vec::new();
            // 标准 IEEE CRC32 (0xedb88320) 与 Castagnoli CRC32C (0x82f63b78) 256 项 4B 查找表反查映射
            // 利用 `addr - table_idx * 4 == table_base` 强基址对齐校验，hits >= 2 即可近零误报识别短窗查表 CRC32！
            let build_crc32_inv = |poly: u32| -> HashMap<u32, u8> {
                let mut map = HashMap::with_capacity(255);
                for i in 1u32..256 {
                    let mut c = i;
                    for _ in 0..8 {
                        c = if (c & 1) != 0 {
                            (c >> 1) ^ poly
                        } else {
                            c >> 1
                        };
                    }
                    map.insert(c, i as u8);
                }
                map
            };
            let crc32_ieee_inv = build_crc32_inv(0xedb8_8320);
            let crc32c_inv = build_crc32_inv(0x82f6_3b78);
            // (algo, table_base) -> Vec<(seq_low32, pc, table_val)>
            type Crc32TblHitsMap = HashMap<(&'static str, u64), Vec<(u32, u64, u32)>>;
            let mut crc32_tbl_hits: Crc32TblHitsMap = HashMap::new();

            for i in 0..self.ext_count {
                let ext = read_packed::<ExtRecord>(mmap, i);
                let val = ext.value;
                if let Some(algos) = const_map64.get(&val) {
                    let seq = ext.seq_low32;
                    let map = seq_to_idx.get_or_insert_with(|| self.build_seq_index_map());
                    if let Some(&idx) = map.get(&seq) {
                        if ext.kind == ExtKind::RegDeltaExtra as u8 && idx == 0 {
                            continue;
                        }
                        let (attr_idx, pc) = if ext.kind == ExtKind::RegDeltaExtra as u8 {
                            if let Some(raw_rec) = self.get(idx) {
                                let (ai, ar) = self.attribute_pre_exec(idx, raw_rec);
                                (ai, ar.pc)
                            } else {
                                (idx, ext.pc)
                            }
                        } else {
                            (idx, ext.pc)
                        };
                        for &algo in algos {
                            raw_hits
                                .entry(algo)
                                .or_default()
                                .push((attr_idx, pc, val as u32));
                        }
                    }
                }
                if ext.kind == ExtKind::MemRead as u8 && ext.size_or_reg == 4 && (ext.addr & 3) == 0
                {
                    let v32 = (val & 0xFFFF_FFFF) as u32;
                    if v32 != 0 {
                        if let Some(&tidx) = crc32_ieee_inv.get(&v32) {
                            if let Some(base) = ext.addr.checked_sub(u64::from(tidx) * 4) {
                                crc32_tbl_hits
                                    .entry(("CRC32 (Table)", base))
                                    .or_default()
                                    .push((ext.seq_low32, ext.pc, v32));
                            }
                        } else if let Some(&tidx) = crc32c_inv.get(&v32) {
                            if let Some(base) = ext.addr.checked_sub(u64::from(tidx) * 4) {
                                crc32_tbl_hits
                                    .entry(("CRC32C (Table)", base))
                                    .or_default()
                                    .push((ext.seq_low32, ext.pc, v32));
                            }
                        }
                    }
                } else if ext.kind == ExtKind::MemRead as u8 && ext.size_or_reg == 1 {
                    let b = (val & 0xFF) as usize;
                    let off_s = aes_sbox_inv[b];
                    if off_s < 64 {
                        let base = ext.addr.wrapping_sub(u64::from(off_s));
                        *aes_sbox_cands.entry((base, false)).or_insert(0) |= 1u64 << off_s;
                    }
                    let off_i = aes_inv_sbox_inv[b];
                    if off_i < 64 {
                        let base = ext.addr.wrapping_sub(u64::from(off_i));
                        *aes_sbox_cands.entry((base, true)).or_insert(0) |= 1u64 << off_i;
                    }
                } else if ext.kind == ExtKind::MemWrite as u8 && ext.size_or_reg == 1 {
                    let page = ext.addr & !0xFF;
                    let off = (ext.addr & 0xFF) as u8;
                    let b = (val & 0xFF) as usize;
                    let need_split = rc4_active.get(&page).is_some_and(|cur| {
                        ext.seq_low32.saturating_sub(cur.last_seq) > RC4_WINDOW_GAP
                    });
                    if need_split {
                        if let Some(old) = rc4_active.remove(&page) {
                            rc4_finished.push(old);
                        }
                    }
                    let ent = rc4_active.entry(page).or_insert(Rc4PageWindow {
                        page,
                        off_bits: [0u64; 4],
                        val_bits: [0u64; 4],
                        first_seq: ext.seq_low32,
                        last_seq: ext.seq_low32,
                        first_pc: ext.pc,
                        write_cnt: 0,
                        overwrite_cnt: 0,
                    });
                    let off_word = (off as usize) >> 6;
                    let off_mask = 1u64 << (off & 63);
                    if (ent.off_bits[off_word] & off_mask) != 0 {
                        ent.overwrite_cnt += 1;
                    }
                    ent.off_bits[off_word] |= off_mask;
                    ent.val_bits[b >> 6] |= 1u64 << (b & 63);
                    if ext.seq_low32 < ent.first_seq {
                        ent.first_seq = ext.seq_low32;
                        ent.first_pc = ext.pc;
                    }
                    if ext.seq_low32 > ent.last_seq {
                        ent.last_seq = ext.seq_low32;
                    }
                    ent.write_cnt += 1;
                }
                if val <= u32::MAX as u64 {
                    let v32 = val as u32;
                    if let Some(algos) = const_map.get(&v32) {
                        let seq = ext.seq_low32;
                        let map = seq_to_idx.get_or_insert_with(|| self.build_seq_index_map());
                        if let Some(&idx) = map.get(&seq) {
                            let (attr_idx, pc) = if ext.kind == ExtKind::RegDeltaExtra as u8 {
                                if let Some(raw_rec) = self.get(idx) {
                                    let (ai, ar) = self.attribute_pre_exec(idx, raw_rec);
                                    (ai, ar.pc)
                                } else {
                                    (idx, ext.pc)
                                }
                            } else {
                                (idx, ext.pc)
                            };
                            for &algo in algos {
                                raw_hits.entry(algo).or_default().push((attr_idx, pc, v32));
                            }
                        }
                    }
                }
            }
            rc4_finished.extend(rc4_active.into_values());

            // Pass 2: 对候选 AES S-Box / Inv-S-Box 基址执行全 256B 分簇精确校验
            struct SboxCandState {
                base: u64,
                is_inv: bool,
                /// 匹配读事件：(seq, pc, off)
                reads: Vec<(u32, u64, u8)>,
                /// 错配读或非 S-Box 写入的 seq（按读簇局部判定，兼容栈复用与动态初始化 S-Box）
                bad_seqs: Vec<u32>,
            }
            let mut verify_cands: Vec<SboxCandState> = aes_sbox_cands
                .into_iter()
                .filter(|&(_, mask)| mask.count_ones() >= 4)
                .map(|((base, is_inv), _)| SboxCandState {
                    base,
                    is_inv,
                    reads: Vec::new(),
                    bad_seqs: Vec::new(),
                })
                .collect();

            if !verify_cands.is_empty() {
                for i in 0..self.ext_count {
                    let ext = read_packed::<ExtRecord>(mmap, i);
                    let is_read = ext.kind == ExtKind::MemRead as u8;
                    let is_write = ext.kind == ExtKind::MemWrite as u8;
                    if !is_read && !is_write {
                        continue;
                    }
                    let sz = (ext.size_or_reg as usize).clamp(1, 8);
                    let access_end = ext.addr.saturating_add(sz as u64);
                    let bytes = ext.value.to_le_bytes();
                    for cand in &mut verify_cands {
                        let cand_end = cand.base.saturating_add(256);
                        if access_end <= cand.base || ext.addr >= cand_end {
                            continue;
                        }
                        let table = if cand.is_inv {
                            &AES_INV_SBOX
                        } else {
                            &AES_SBOX
                        };
                        let mut bad_hit = false;
                        for (bi, &b) in bytes.iter().take(sz).enumerate() {
                            let a = ext.addr.wrapping_add(bi as u64);
                            if a < cand.base || a >= cand_end {
                                continue;
                            }
                            let off = (a - cand.base) as usize;
                            if is_read {
                                if b == table[off] {
                                    cand.reads.push((ext.seq_low32, ext.pc, off as u8));
                                } else {
                                    bad_hit = true;
                                }
                            } else if b != table[off] {
                                bad_hit = true;
                            }
                        }
                        let seq_val = ext.seq_low32;
                        if bad_hit && cand.bad_seqs.last().copied() != Some(seq_val) {
                            cand.bad_seqs.push(seq_val);
                        }
                    }
                }

                const SBOX_WINDOW_GAP: usize = 2500;
                for cand in verify_cands {
                    if cand.reads.is_empty() {
                        continue;
                    }
                    let table = if cand.is_inv {
                        &AES_INV_SBOX
                    } else {
                        &AES_SBOX
                    };
                    let map = seq_to_idx.get_or_insert_with(|| self.build_seq_index_map());
                    let mut idx_reads: Vec<(usize, u64, u8)> = cand
                        .reads
                        .iter()
                        .filter_map(|&(seq, pc, off)| map.get(&seq).map(|&idx| (idx, pc, off)))
                        .collect();
                    if idx_reads.is_empty() {
                        continue;
                    }
                    idx_reads.sort_by_key(|&(idx, _, _)| idx);
                    let mut bad_idxs: Vec<usize> = cand
                        .bad_seqs
                        .iter()
                        .filter_map(|seq| map.get(seq).copied())
                        .collect();
                    bad_idxs.sort_unstable();
                    bad_idxs.dedup();

                    let algo = if cand.is_inv {
                        "AES (Inv-S-Box)"
                    } else {
                        "AES (S-Box)"
                    };

                    let emit_cluster =
                        |groups: &mut Vec<CryptoHitGroup>,
                         s: usize,
                         e: usize,
                         pc: u64,
                         hits: usize,
                         offs: &[u64; 4],
                         non_ascii: &[u64; 4]| {
                            let matched_distinct: u32 = offs.iter().map(|w| w.count_ones()).sum();
                            let non_ascii_distinct: u32 =
                                non_ascii.iter().map(|w| w.count_ones()).sum();
                            let min_non_ascii = if matched_distinct >= 8 { 2 } else { 1 };
                            if matched_distinct < 6 || non_ascii_distinct < min_non_ascii {
                                return;
                            }
                            let pos = bad_idxs.partition_point(|&b| b < s);
                            if pos < bad_idxs.len() && bad_idxs[pos] <= e {
                                return;
                            }
                            let (in_addrs, out_addrs) = self.infer_window_io_buffers(s, e);
                            groups.push(CryptoHitGroup {
                                algorithm: algo,
                                start_idx: s,
                                end_idx: e,
                                first_pc: pc,
                                hit_count: hits,
                                distinct_constants: vec![matched_distinct, non_ascii_distinct],
                                input_addrs: in_addrs,
                                output_addrs: out_addrs,
                            });
                        };

                    let mut cur_start = idx_reads[0].0;
                    let mut cur_end = idx_reads[0].0;
                    let mut cur_pc = idx_reads[0].1;
                    let mut cur_hits = 0usize;
                    let mut cur_offs = [0u64; 4];
                    let mut cur_non_ascii = [0u64; 4];
                    for &(idx, pc, off) in &idx_reads {
                        if cur_hits > 0 && idx.saturating_sub(cur_end) > SBOX_WINDOW_GAP {
                            emit_cluster(
                                &mut direct_groups,
                                cur_start,
                                cur_end,
                                cur_pc,
                                cur_hits,
                                &cur_offs,
                                &cur_non_ascii,
                            );
                            cur_start = idx;
                            cur_pc = pc;
                            cur_hits = 0;
                            cur_offs = [0u64; 4];
                            cur_non_ascii = [0u64; 4];
                        }
                        cur_end = idx;
                        cur_hits += 1;
                        let o = off as usize;
                        cur_offs[o >> 6] |= 1u64 << (o & 63);
                        let b = table[o];
                        if !(0x20..=0x7E).contains(&b) {
                            cur_non_ascii[o >> 6] |= 1u64 << (o & 63);
                        }
                    }
                    if cur_hits > 0 {
                        emit_cluster(
                            &mut direct_groups,
                            cur_start,
                            cur_end,
                            cur_pc,
                            cur_hits,
                            &cur_offs,
                            &cur_non_ascii,
                        );
                    }
                }
            }

            let count_non_ascii_bits = |val_bits: &[u64; 4]| -> u32 {
                (0u8..=255)
                    .filter(|&b| !(0x20..=0x7E).contains(&b))
                    .filter(|&b| (val_bits[(b as usize) >> 6] & (1u64 << (b & 63))) != 0)
                    .count() as u32
            };
            rc4_finished.sort_by_key(|w| (w.page, w.first_seq));
            let mut rc4_consumed = vec![false; rc4_finished.len()];
            // 1) 先检查单个 256B 对齐页窗口
            for (wi, st) in rc4_finished.iter().enumerate() {
                let distinct_offs: u32 = st.off_bits.iter().map(|w| w.count_ones()).sum();
                let distinct_vals: u32 = st.val_bits.iter().map(|w| w.count_ones()).sum();
                let non_ascii_vals = count_non_ascii_bits(&st.val_bits);
                if st.write_cnt >= 400
                    && st.overwrite_cnt >= 144
                    && distinct_offs >= 192
                    && distinct_vals >= 96
                    && non_ascii_vals >= 48
                    && st.last_seq.saturating_sub(st.first_seq) <= 40_000
                {
                    rc4_consumed[wi] = true;
                    let map = seq_to_idx.get_or_insert_with(|| self.build_seq_index_map());
                    if let (Some(&start_i), Some(&end_i)) =
                        (map.get(&st.first_seq), map.get(&st.last_seq))
                    {
                        let (lo, hi) = if start_i <= end_i {
                            (start_i, end_i)
                        } else {
                            (end_i, start_i)
                        };
                        let (in_addrs, out_addrs) = self.infer_window_io_buffers(lo, hi);
                        direct_groups.push(CryptoHitGroup {
                            algorithm: "RC4 (256B-State)",
                            start_idx: lo,
                            end_idx: hi,
                            first_pc: st.first_pc,
                            hit_count: st.write_cnt,
                            distinct_constants: vec![distinct_offs, distinct_vals],
                            input_addrs: in_addrs,
                            output_addrs: out_addrs,
                        });
                    }
                }
            }
            // 2) 再检查跨两个相邻 256B 页的非对齐 S[256] 滑动窗口
            let mut page_to_win_idxs: HashMap<u64, Vec<usize>> = HashMap::new();
            for (wi, st) in rc4_finished.iter().enumerate() {
                if !rc4_consumed[wi] {
                    page_to_win_idxs.entry(st.page).or_default().push(wi);
                }
            }
            for wi in 0..rc4_finished.len() {
                if rc4_consumed[wi] {
                    continue;
                }
                let p1 = &rc4_finished[wi];
                let Some(next_page) = p1.page.checked_add(256) else {
                    continue;
                };
                let Some(cands_p2) = page_to_win_idxs.get(&next_page) else {
                    continue;
                };
                let mut matched_wj: Option<usize> = None;
                for &wj in cands_p2 {
                    if rc4_consumed[wj] {
                        continue;
                    }
                    let p2 = &rc4_finished[wj];
                    let first_seq = p1.first_seq.min(p2.first_seq);
                    let last_seq = p1.last_seq.max(p2.last_seq);
                    if last_seq.saturating_sub(first_seq) > 40_000 {
                        continue;
                    }
                    let overlap = p1.first_seq <= p2.last_seq.saturating_add(RC4_WINDOW_GAP)
                        && p2.first_seq <= p1.last_seq.saturating_add(RC4_WINDOW_GAP);
                    if !overlap {
                        continue;
                    }
                    // 在 512 字节相邻页联合位图上滑动 256 字节窗口，容忍紧邻 S[256] 的 x/y 状态字段写入
                    let bits512 = [
                        p1.off_bits[0],
                        p1.off_bits[1],
                        p1.off_bits[2],
                        p1.off_bits[3],
                        p2.off_bits[0],
                        p2.off_bits[1],
                        p2.off_bits[2],
                        p2.off_bits[3],
                    ];
                    let mut prefix = [0u16; 513];
                    for k in 0..512usize {
                        let bit = ((bits512[k >> 6] >> (k & 63)) & 1) as u16;
                        prefix[k + 1] = prefix[k] + bit;
                    }
                    let mut distinct_offs: u32 = 0;
                    for start in 1..256usize {
                        let lo = u32::from(prefix[256] - prefix[start]);
                        let hi = u32::from(prefix[start + 256] - prefix[256]);
                        if lo > 0 && hi > 0 {
                            let win_offs = lo + hi;
                            if win_offs > distinct_offs {
                                distinct_offs = win_offs;
                            }
                        }
                    }
                    if distinct_offs < 192 {
                        continue;
                    }
                    let total_writes = p1.write_cnt + p2.write_cnt;
                    let total_overwrites = p1.overwrite_cnt + p2.overwrite_cnt;
                    let merged_vals = [
                        p1.val_bits[0] | p2.val_bits[0],
                        p1.val_bits[1] | p2.val_bits[1],
                        p1.val_bits[2] | p2.val_bits[2],
                        p1.val_bits[3] | p2.val_bits[3],
                    ];
                    let distinct_vals: u32 = merged_vals.iter().map(|w| w.count_ones()).sum();
                    let non_ascii_vals = count_non_ascii_bits(&merged_vals);
                    if total_writes >= 400
                        && total_overwrites >= 144
                        && distinct_offs >= 192
                        && distinct_vals >= 96
                        && non_ascii_vals >= 48
                    {
                        matched_wj = Some(wj);
                        let first_pc = if p1.first_seq <= p2.first_seq {
                            p1.first_pc
                        } else {
                            p2.first_pc
                        };
                        let map = seq_to_idx.get_or_insert_with(|| self.build_seq_index_map());
                        if let (Some(&start_i), Some(&end_i)) =
                            (map.get(&first_seq), map.get(&last_seq))
                        {
                            let (lo, hi) = if start_i <= end_i {
                                (start_i, end_i)
                            } else {
                                (end_i, start_i)
                            };
                            let (in_addrs, out_addrs) = self.infer_window_io_buffers(lo, hi);
                            direct_groups.push(CryptoHitGroup {
                                algorithm: "RC4 (256B-State)",
                                start_idx: lo,
                                end_idx: hi,
                                first_pc,
                                hit_count: total_writes,
                                distinct_constants: vec![distinct_offs, distinct_vals],
                                input_addrs: in_addrs,
                                output_addrs: out_addrs,
                            });
                        }
                        break;
                    }
                }
                if let Some(wj) = matched_wj {
                    rc4_consumed[wi] = true;
                    rc4_consumed[wj] = true;
                }
            }

            // 聚合按精确表基址对齐的 4B CRC32 / CRC32C 查表命中（阈值放宽至 distinct >= 2 覆盖 86B 等短缓冲）
            for ((algo, _base), hits) in crc32_tbl_hits {
                if hits.len() < 2 {
                    continue;
                }
                let map = seq_to_idx.get_or_insert_with(|| self.build_seq_index_map());
                let mut resolved: Vec<(usize, u64, u32)> = Vec::with_capacity(hits.len());
                for (seq, pc, v32) in hits {
                    if let Some(&idx) = map.get(&seq) {
                        resolved.push((idx, pc, v32));
                    }
                }
                resolved.sort_by_key(|&(idx, _, _)| idx);
                let mut w_start = 0usize;
                let mut w_end = 0usize;
                let mut w_pc = 0u64;
                let mut w_hits = 0usize;
                let mut w_vals: BTreeSet<u32> = BTreeSet::new();
                for (idx, pc, v32) in resolved {
                    if w_hits == 0 {
                        w_start = idx;
                        w_end = idx;
                        w_pc = pc;
                        w_hits = 1;
                        w_vals.insert(v32);
                    } else if idx.saturating_sub(w_end) <= 2500 {
                        w_end = idx;
                        w_hits += 1;
                        w_vals.insert(v32);
                    } else {
                        if w_vals.len() >= 2 {
                            let (in_addrs, out_addrs) =
                                self.infer_window_io_buffers(w_start, w_end);
                            direct_groups.push(CryptoHitGroup {
                                algorithm: algo,
                                start_idx: w_start,
                                end_idx: w_end,
                                first_pc: w_pc,
                                hit_count: w_hits,
                                distinct_constants: w_vals.iter().copied().take(8).collect(),
                                input_addrs: in_addrs,
                                output_addrs: out_addrs,
                            });
                        }
                        w_start = idx;
                        w_end = idx;
                        w_pc = pc;
                        w_hits = 1;
                        w_vals.clear();
                        w_vals.insert(v32);
                    }
                }
                if w_hits >= 2 && w_vals.len() >= 2 {
                    let (in_addrs, out_addrs) = self.infer_window_io_buffers(w_start, w_end);
                    direct_groups.push(CryptoHitGroup {
                        algorithm: algo,
                        start_idx: w_start,
                        end_idx: w_end,
                        first_pc: w_pc,
                        hit_count: w_hits,
                        distinct_constants: w_vals.iter().copied().take(8).collect(),
                        input_addrs: in_addrs,
                        output_addrs: out_addrs,
                    });
                }
            }
        }

        // 将同一算法在 2500 条指令窗口内的命中聚合成一次调用实例
        const WINDOW_GAP: usize = 2500;
        let mut groups = direct_groups;
        for (algo, mut events) in raw_hits {
            events.sort_by_key(|&(idx, _, _)| idx);
            let mut cur_start = 0usize;
            let mut cur_end = 0usize;
            let mut cur_pc = 0u64;
            let mut cur_hits = 0usize;
            let mut cur_consts: BTreeSet<u32> = BTreeSet::new();
            let min_consts =
                if matches!(algo, "CRC32" | "AES (ARMv8-CE)" | "Simon-128" | "TEA/XTEA") {
                    1
                } else {
                    2
                };

            for (idx, pc, c) in events {
                if cur_hits == 0 {
                    cur_start = idx;
                    cur_end = idx;
                    cur_pc = pc;
                    cur_hits = 1;
                    cur_consts.insert(c);
                } else if idx.saturating_sub(cur_end) <= WINDOW_GAP {
                    cur_end = idx;
                    cur_hits += 1;
                    cur_consts.insert(c);
                } else {
                    if cur_consts.len() >= min_consts {
                        let (in_addrs, out_addrs) =
                            self.infer_window_io_buffers(cur_start, cur_end);
                        groups.push(CryptoHitGroup {
                            algorithm: algo,
                            start_idx: cur_start,
                            end_idx: cur_end,
                            first_pc: cur_pc,
                            hit_count: cur_hits,
                            distinct_constants: cur_consts.iter().copied().collect(),
                            input_addrs: in_addrs,
                            output_addrs: out_addrs,
                        });
                    }
                    cur_start = idx;
                    cur_end = idx;
                    cur_pc = pc;
                    cur_hits = 1;
                    cur_consts.clear();
                    cur_consts.insert(c);
                }
            }
            if cur_hits > 0 && cur_consts.len() >= min_consts {
                let (in_addrs, out_addrs) = self.infer_window_io_buffers(cur_start, cur_end);
                groups.push(CryptoHitGroup {
                    algorithm: algo,
                    start_idx: cur_start,
                    end_idx: cur_end,
                    first_pc: cur_pc,
                    hit_count: cur_hits,
                    distinct_constants: cur_consts.iter().copied().collect(),
                    input_addrs: in_addrs,
                    output_addrs: out_addrs,
                });
            }
        }

        // 如果某窗口同时命中 SHA-1 与 MD5（因为共享前 4 个 IV），保留 SHA-1 并过滤掉重叠的 MD5 误报
        let sha1_ranges: Vec<(usize, usize)> = groups
            .iter()
            .filter(|g| g.algorithm == "SHA-1")
            .map(|g| {
                (
                    g.start_idx.saturating_sub(500),
                    g.end_idx.saturating_add(500),
                )
            })
            .collect();
        // 如果某窗口同时命中查表 CRC32 与单常量 CRC32（如 table[0x80] == 0xedb88320），保留查表命中避免重复报出
        let crc_tbl_ranges: Vec<(usize, usize)> = groups
            .iter()
            .filter(|g| matches!(g.algorithm, "CRC32 (Table)" | "CRC32C (Table)"))
            .map(|g| {
                (
                    g.start_idx.saturating_sub(256),
                    g.end_idx.saturating_add(256),
                )
            })
            .collect();
        groups.retain(|g| {
            if g.algorithm == "MD5" {
                return !sha1_ranges
                    .iter()
                    .any(|&(s, e)| g.start_idx >= s && g.end_idx <= e);
            }
            if g.algorithm == "CRC32" {
                return !crc_tbl_ranges
                    .iter()
                    .any(|&(s, e)| g.start_idx >= s && g.end_idx <= e);
            }
            true
        });

        groups.sort_by_key(|g| g.start_idx);
        groups
    }

    /// 结合 `.ext` 推断某算法执行窗口 `[start_idx..=end_idx]` 内的 Top 候选输入（先读/只读）与输出（写入）内存缓冲区
    #[allow(clippy::type_complexity)]
    fn infer_window_io_buffers(
        &self,
        start_idx: usize,
        end_idx: usize,
    ) -> (Vec<(u64, usize)>, Vec<(u64, usize)>) {
        if self.ext_buf.is_none() || self.idx_count == 0 {
            return (Vec::new(), Vec::new());
        }
        // 按调用深度在当前函数边界内最多向外扩展 ±512 条指令：跳过子函数调用对 (BL/BLR <-> RET/RETAA/RETAB)，
        // 在到达当前函数入口（depth==0 的 BL）或出口（depth==0 的 RET）时截断，避免串入相邻 JNI 封装函数
        let is_call = |op: u32| -> bool {
            (op & 0xFC00_0000) == 0x9400_0000 // BL
                || (op & 0xFFFF_FC1F) == 0xD63F_0000 // BLR
                || (op & 0xFEFF_F800) == 0xD63F_0800 // BLRAA / BLRAB / BLRAAZ / BLRABZ
        };
        let is_ret = |op: u32| -> bool {
            (op & 0xFFFF_FC1F) == 0xD65F_0000 // RET
                || op == 0xD65F_0BFF // RETAA
                || op == 0xD65F_0FFF // RETAB
        };
        let min_bound = start_idx.saturating_sub(512);
        let mut s_idx = start_idx;
        let mut back_depth = 0u32;
        while s_idx > min_bound {
            let prev = s_idx - 1;
            if let Some(r) = self.get(prev) {
                if is_ret(r.opcode) {
                    back_depth = back_depth.saturating_add(1);
                } else if is_call(r.opcode) {
                    // 跳过无录制的 HLE `BL memcpy` 与 `BL .+4`（下条 PC 直接落回 r.pc+4），避免截断函数内 HLE 搬运
                    let is_inline_call = self
                        .get(prev + 1)
                        .is_some_and(|n| n.pc == r.pc.wrapping_add(4));
                    if !is_inline_call {
                        if back_depth == 0 {
                            break;
                        }
                        back_depth -= 1;
                    }
                }
            }
            s_idx = prev;
        }
        let max_bound = end_idx.saturating_add(512).min(self.idx_count - 1);
        let mut e_idx = end_idx.min(self.idx_count - 1);
        let mut fwd_ret_stack: Vec<u64> = Vec::new();
        while e_idx < max_bound {
            if let Some(r) = self.get(e_idx) {
                if let Some(pos) = fwd_ret_stack.iter().rposition(|&ra| ra == r.pc) {
                    fwd_ret_stack.truncate(pos);
                }
                if is_call(r.opcode) {
                    let is_inline_call = self
                        .get(e_idx + 1)
                        .is_some_and(|n| n.pc == r.pc.wrapping_add(4));
                    if !is_inline_call {
                        fwd_ret_stack.push(r.pc.wrapping_add(4));
                    }
                } else if is_ret(r.opcode) {
                    if fwd_ret_stack.is_empty() {
                        break;
                    }
                    if let Some(n) = self.get(e_idx + 1) {
                        if let Some(pos) = fwd_ret_stack.iter().rposition(|&ra| ra == n.pc) {
                            fwd_ret_stack.truncate(pos);
                        } else {
                            fwd_ret_stack.pop();
                        }
                    } else {
                        fwd_ret_stack.pop();
                    }
                }
            }
            e_idx += 1;
        }
        let Some(rec_s) = self.get(s_idx) else {
            return (Vec::new(), Vec::new());
        };
        let Some(rec_e) = self.get(e_idx) else {
            return (Vec::new(), Vec::new());
        };
        let min_seq = rec_s.seq_low32;
        let max_seq = rec_e.seq_low32;
        let Some(mmap) = self.ext_buf.as_ref() else {
            return (Vec::new(), Vec::new());
        };
        let ext_end = self.ext_end_index_for_seq(max_seq);
        let ext_start = if self.ext_monotonic && min_seq > 0 {
            self.ext_end_index_for_seq(min_seq.saturating_sub(1))
                .min(ext_end)
        } else {
            0
        };
        let mut read_bytes: BTreeSet<u64> = BTreeSet::new();
        let mut written_bytes: BTreeSet<u64> = BTreeSet::new();
        let mut i = ext_start;
        while i < ext_end {
            let ext = read_packed::<ExtRecord>(mmap, i);
            let seq = ext.seq_low32;
            if seq < min_seq || seq > max_seq {
                i += 1;
                continue;
            }
            let sz = (ext.size_or_reg as usize).clamp(1, 8);
            match ExtKind::from_u8(ext.kind) {
                Some(ExtKind::MemRead) => {
                    for off in 0..sz {
                        let a = ext.addr.wrapping_add(off as u64);
                        if !written_bytes.contains(&a) {
                            read_bytes.insert(a);
                        }
                    }
                }
                Some(ExtKind::MemWrite) => {
                    for off in 0..sz {
                        written_bytes.insert(ext.addr.wrapping_add(off as u64));
                    }
                }
                Some(ExtKind::HleMemcpy) => {
                    // SHA-256/MD5 Update/Final 常通过 memcpy 搬运明文或摘要，补全源/目的缓冲地址
                    let dst = ext.addr;
                    let src = ext.value;
                    let len = if i + 1 < ext_end {
                        let next = read_packed::<ExtRecord>(mmap, i + 1);
                        if is_matching_hle_meta(ext, next) {
                            i += 1;
                            next.value.min(4096) as usize
                        } else {
                            0
                        }
                    } else {
                        0
                    };
                    if len >= 4 {
                        // 分两遍：先收集源区间只读字节，再标记目的区间已写（避免右移重叠 memmove 误伤 read_bytes）
                        for off in 0..len {
                            let sa = src.wrapping_add(off as u64);
                            if !written_bytes.contains(&sa) {
                                read_bytes.insert(sa);
                            }
                        }
                        for off in 0..len {
                            written_bytes.insert(dst.wrapping_add(off as u64));
                        }
                    }
                }
                _ => {}
            }
            i += 1;
        }
        let coalesce = |set: &BTreeSet<u64>| -> Vec<(u64, usize)> {
            let mut spans: Vec<(u64, usize)> = Vec::new();
            for &a in set {
                if let Some(last) = spans.last_mut() {
                    if a == last.0.wrapping_add(last.1 as u64) {
                        last.1 += 1;
                        continue;
                    }
                }
                spans.push((a, 1));
            }
            // 过滤掉单字节碎片，按长度降序保留 Top-4 候选缓冲
            spans.retain(|&(_, l)| l >= 4);
            spans.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            spans.truncate(4);
            spans
        };
        (coalesce(&read_bytes), coalesce(&written_bytes))
    }

    pub(super) fn attribute_pre_exec(
        &self,
        raw_idx: usize,
        raw_rec: TraceRecord,
    ) -> (usize, TraceRecord) {
        if raw_idx > 0 {
            if let Some(prev) = self.get(raw_idx - 1) {
                if raw_rec.seq_low32 == prev.seq_low32.wrapping_add(1) {
                    return (raw_idx - 1, prev);
                }
            }
        }
        (raw_idx, raw_rec)
    }

    pub(super) fn build_seq_index_map(&self) -> HashMap<u32, usize> {
        let mut map = HashMap::with_capacity(self.idx_count);
        for i in 0..self.idx_count {
            let seq = read_packed::<TraceRecord>(&self.idx_buf, i).seq_low32;
            map.insert(seq, i);
        }
        map
    }

    /// 导出 IDAPython 覆盖率染色脚本
    pub fn export_ida_python(&self, runtime_base: u64) -> String {
        let offsets = self.collect_relative_offsets(runtime_base);
        let mut script = String::from(
            "# Auto-generated by runidbg-arm64-emu-tracer runidbg-cli\n\
             import ida_nalt, idc\n\
             base = ida_nalt.get_imagebase()\n\
             offsets = [\n",
        );
        for off in &offsets {
            script.push_str(&format!("    0x{off:x},\n"));
        }
        script.push_str(
            "]\n\
             for off in offsets:\n\
                 idc.set_color(base + off, idc.CIC_ITEM, 0xCCFFCC)\n\
             print(f'[runidbg-arm64-emu-tracer] Highlighted {len(offsets)} instructions.')\n",
        );
        script
    }

    /// 导出 Binary Ninja 覆盖率高亮脚本
    pub fn export_binja_python(&self, runtime_base: u64) -> String {
        let offsets = self.collect_relative_offsets(runtime_base);
        let mut script = String::from(
            "# Auto-generated by runidbg-arm64-emu-tracer runidbg-cli\n\
             from binaryninja import HighlightStandardColor\n\
             base = bv.start\n\
             offsets = [\n",
        );
        for off in &offsets {
            script.push_str(&format!("    0x{off:x},\n"));
        }
        script.push_str(
            "]\n\
             for off in offsets:\n\
                 ea = base + off\n\
                 for f in bv.get_functions_containing(ea):\n\
                     f.set_user_instr_highlight(ea, HighlightStandardColor.GreenHighlightColor)\n\
             print(f'[runidbg-arm64-emu-tracer] Highlighted {len(offsets)} instructions.')\n",
        );
        script
    }

    fn collect_relative_offsets(&self, runtime_base: u64) -> BTreeSet<u64> {
        let mut offsets = BTreeSet::new();
        for i in 0..self.idx_count {
            let pc = read_packed::<TraceRecord>(&self.idx_buf, i).pc;
            if pc >= runtime_base {
                offsets.insert(pc - runtime_base);
            }
        }
        offsets
    }
}
