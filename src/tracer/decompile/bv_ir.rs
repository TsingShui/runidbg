use std::collections::{BTreeMap, HashMap, HashSet};

use crate::tracer::taint::format_reg_slot;

use super::types::DecompiledTable;

// ============================================================================
// 2. Bit-Vector SSA 表达式 DAG（Arena + 哈希去重 + 代数/MBA 化简 + 求值器）
// ============================================================================

pub(super) type NodeId = usize;

#[inline]
pub(super) fn width_mask(width: u8) -> u64 {
    match width {
        0 => 0,
        64.. => u64::MAX,
        w => (1u64 << w) - 1,
    }
}

#[inline]
pub(super) fn sign_extend_u64(val: u64, from_width: u8, to_width: u8) -> u64 {
    let m = width_mask(from_width);
    let v = val & m;
    if from_width == 0 || from_width >= 64 {
        return v & width_mask(to_width);
    }
    let shift = 64 - from_width;
    let signed = ((v << shift) as i64) >> shift;
    (signed as u64) & width_mask(to_width)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum BvUnOp {
    Not,
    Neg,
    Bswap,
    Rbit,
    Clz,
    ZExt,
    SExt,
    Trunc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum BvBinOp {
    Add,
    Sub,
    Mul,
    UMulh,
    SMulh,
    UDiv,
    SDiv,
    And,
    Or,
    Xor,
    Shl,
    Lshr,
    Ashr,
    Ror,
}

impl BvBinOp {
    pub(super) fn is_commutative(self) -> bool {
        matches!(
            self,
            Self::Add | Self::Mul | Self::UMulh | Self::SMulh | Self::And | Self::Or | Self::Xor
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum AesOpKind {
    Aese,
    Aesd,
    Aesmc,
    Aesimc,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) enum BvNode {
    Const {
        val: u64,
        width: u8,
    },
    SymReg {
        reg_slot: u8,
        name: String,
        width: u8,
        sample: Option<u64>,
    },
    SymMemByte {
        addr: u64,
        epoch: u32,
        sample: Option<u8>,
    },
    UnOp {
        op: BvUnOp,
        x: NodeId,
        width: u8,
    },
    BinOp {
        op: BvBinOp,
        a: NodeId,
        b: NodeId,
        width: u8,
    },
    Extract {
        x: NodeId,
        lsb: u8,
        width: u8,
    },
    TableLoad {
        table_id: usize,
        idx: NodeId,
        elem_bytes: u8,
        width: u8,
        sample_idx: Option<u64>,
        sample_out: u64,
    },
    /// ARMv8 硬件 AES 原语（128-bit 状态拆分为 lo/hi 两个 64-bit 输出节点）
    AesOp {
        kind: AesOpKind,
        state_lo: NodeId,
        state_hi: NodeId,
        key_lo: Option<NodeId>,
        key_hi: Option<NodeId>,
        hi_half: bool,
    },
    Opaque {
        asm: String,
        args: Vec<NodeId>,
        width: u8,
        sample: Option<u64>,
    },
}

impl BvNode {
    pub(super) fn width(&self) -> u8 {
        match self {
            Self::Const { width, .. }
            | Self::SymReg { width, .. }
            | Self::UnOp { width, .. }
            | Self::BinOp { width, .. }
            | Self::Extract { width, .. }
            | Self::TableLoad { width, .. }
            | Self::Opaque { width, .. } => *width,
            Self::AesOp { .. } => 64,
            Self::SymMemByte { .. } => 8,
        }
    }
}

/// 位级 Known-Bits（已知零位 / 已知一位）抽象域
///
/// 不变量（宽度 `w`、`m = width_mask(w)`）：
/// - `zero` 的第 `i` 位为 1 表示该位恒为 0（且所有 `>= w` 的高位恒置 1）；
/// - `one` 的第 `i` 位为 1 表示该位恒为 1（且所有 `>= w` 的高位恒置 0）；
/// - `zero & one == 0`。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct KnownBits {
    zero: u64,
    one: u64,
}

impl KnownBits {
    #[inline]
    fn unknown(width: u8) -> Self {
        Self {
            zero: !width_mask(width),
            one: 0,
        }
    }

    #[inline]
    fn constant(val: u64, width: u8) -> Self {
        let m = width_mask(width);
        let v = val & m;
        Self {
            zero: (!v) | !m,
            one: v,
        }
    }

    #[inline]
    pub(super) fn as_const(self, width: u8) -> Option<u64> {
        let m = width_mask(width);
        (((self.zero | self.one) & m) == m).then_some(self.one & m)
    }

    #[inline]
    fn is_zero_in_range(self, lsb: u8, width: u8) -> bool {
        if width == 0 || lsb >= 64 {
            return true;
        }
        let eff_w = width.min(64 - lsb);
        let rmask = width_mask(eff_w) << lsb;
        (self.zero & rmask) == rmask
    }

    #[inline]
    fn is_one_in_range(self, lsb: u8, width: u8) -> bool {
        if width == 0 || lsb >= 64 {
            return true;
        }
        let eff_w = width.min(64 - lsb);
        let rmask = width_mask(eff_w) << lsb;
        (self.one & rmask) == rmask
    }

    /// 若每一位至少在 `self` 或 `other` 之一恒为 0，则无进位/无位冲突（`a + b == a | b == a ^ b`）
    #[inline]
    fn is_disjoint_nonzero(self, other: Self) -> bool {
        (self.zero | other.zero) == u64::MAX
    }
}

fn bswap_within_width(v: u64, width: u8) -> u64 {
    match width {
        16 => (v as u16).swap_bytes() as u64,
        32 => (v as u32).swap_bytes() as u64,
        64 => v.swap_bytes(),
        _ => v & width_mask(width),
    }
}

fn ror_within_width(v: u64, k: u64, width: u8) -> u64 {
    let w = u32::from(width.max(1));
    let m = width_mask(width);
    let x = v & m;
    let r = (k % u64::from(w)) as u32;
    if r == 0 {
        x
    } else {
        ((x >> r) | (x << (w - r))) & m
    }
}

#[derive(Default)]
pub(super) struct BvArena {
    pub(super) nodes: Vec<BvNode>,
    pub(super) intern: HashMap<BvNode, NodeId>,
    pub(super) tables: Vec<DecompiledTable>,
    pub(super) table_by_key: HashMap<(u64, u8), usize>,
}

impl BvArena {
    pub(super) fn intern_node(&mut self, node: BvNode) -> NodeId {
        if let Some(&id) = self.intern.get(&node) {
            return id;
        }
        let id = self.nodes.len();
        self.intern.insert(node.clone(), id);
        self.nodes.push(node);
        id
    }

    pub(super) fn get(&self, id: NodeId) -> &BvNode {
        &self.nodes[id]
    }

    pub(super) fn width(&self, id: NodeId) -> u8 {
        self.nodes[id].width()
    }

    pub(super) fn as_const(&self, id: NodeId) -> Option<u64> {
        match self.nodes[id] {
            BvNode::Const { val, .. } => Some(val),
            _ => None,
        }
    }

    pub(super) fn c(&mut self, val: u64, width: u8) -> NodeId {
        let w = width.clamp(1, 64);
        self.intern_node(BvNode::Const {
            val: val & width_mask(w),
            width: w,
        })
    }

    pub(super) fn sym_reg(&mut self, reg_slot: u8, width: u8, sample: Option<u64>) -> NodeId {
        let name = format!("arg_{}", format_reg_slot(reg_slot).to_ascii_lowercase());
        self.intern_node(BvNode::SymReg {
            reg_slot,
            name,
            width,
            sample: sample.map(|v| v & width_mask(width)),
        })
    }

    pub(super) fn sym_mem_byte_epoch(
        &mut self,
        addr: u64,
        epoch: u32,
        sample: Option<u8>,
    ) -> NodeId {
        // 仅复用相同 `(addr, epoch)` 的 SymMemByte；跨越内存写版本必须分配新节点，防止写前/写后别名化与样本污染
        for (i, n) in self.nodes.iter_mut().enumerate() {
            if let BvNode::SymMemByte {
                addr: a,
                epoch: ep,
                sample: s,
            } = n
            {
                if *a == addr && *ep == epoch {
                    if s.is_none() && sample.is_some() {
                        *s = sample;
                    }
                    return i;
                }
            }
        }
        self.intern_node(BvNode::SymMemByte {
            addr,
            epoch,
            sample,
        })
    }

    pub(super) fn backfill_sym_mem_sample(&mut self, id: NodeId, bval: u8) {
        if let Some(BvNode::SymMemByte { sample, .. }) = self.nodes.get_mut(id) {
            if sample.is_none() {
                *sample = Some(bval);
            }
        }
    }

    pub(super) fn get_or_create_table(
        &mut self,
        base_addr: u64,
        elem_bytes: u8,
        sample_idx: Option<u64>,
        sample_out: u64,
    ) -> usize {
        let key = (base_addr, elem_bytes);
        let id = if let Some(&existing) = self.table_by_key.get(&key) {
            existing
        } else {
            let new_id = self.tables.len();
            self.tables.push(DecompiledTable {
                name: format!("sbox_{new_id}"),
                base_addr,
                elem_bytes,
                observed_entries: BTreeMap::new(),
            });
            self.table_by_key.insert(key, new_id);
            new_id
        };
        if let Some(idx) = sample_idx {
            self.tables[id].observed_entries.insert(idx, sample_out);
        }
        id
    }

    pub(super) fn table_load(
        &mut self,
        base_addr: u64,
        elem_bytes: u8,
        idx: NodeId,
        width: u8,
        sample_idx: Option<u64>,
        sample_out: u64,
    ) -> NodeId {
        let table_id = self.get_or_create_table(base_addr, elem_bytes, sample_idx, sample_out);
        self.intern_node(BvNode::TableLoad {
            table_id,
            idx,
            elem_bytes,
            width,
            sample_idx,
            sample_out: sample_out & width_mask(width),
        })
    }

    pub(super) fn adapt_width(&mut self, x: NodeId, target_width: u8, signed: bool) -> NodeId {
        let cur = self.width(x);
        if cur == target_width {
            return x;
        }
        if target_width < cur {
            self.unop(BvUnOp::Trunc, x, target_width)
        } else if signed {
            self.unop(BvUnOp::SExt, x, target_width)
        } else {
            self.unop(BvUnOp::ZExt, x, target_width)
        }
    }

    pub(super) fn extract(&mut self, x: NodeId, lsb: u8, width: u8) -> NodeId {
        let xw = self.width(x);
        if lsb == 0 && width == xw {
            return x;
        }
        if let Some(v) = self.as_const(x) {
            let shifted = if lsb >= 64 { 0 } else { v >> lsb };
            return self.c(shifted & width_mask(width), width);
        }
        if lsb == 0 && width < xw {
            return self.unop(BvUnOp::Trunc, x, width);
        }
        // Extract(ZExt(x), lsb, w) 当切片完全落在原始窄宽度内 -> 直接穿透 ZExt
        if let BvNode::UnOp {
            op: BvUnOp::ZExt,
            x: inner,
            ..
        } = self.get(x).clone()
        {
            let iw = self.width(inner);
            if u16::from(lsb) + u16::from(width) <= u16::from(iw) {
                return self.extract(inner, lsb, width);
            }
        }
        self.intern_node(BvNode::Extract { x, lsb, width })
    }

    pub(super) fn unop(&mut self, op: BvUnOp, x: NodeId, width: u8) -> NodeId {
        if let Some(v) = self.as_const(x) {
            let xw = self.width(x);
            let res = eval_unop(op, v, xw, width);
            return self.c(res, width);
        }
        match (op, self.get(x).clone()) {
            (
                BvUnOp::Trunc,
                BvNode::BinOp {
                    op: BvBinOp::Lshr,
                    a: base,
                    b: sh_id,
                    ..
                },
            ) => {
                if let Some(sh) = self.as_const(sh_id) {
                    let bw = self.width(base);
                    if sh <= 64 && (sh as u16) + u16::from(width) <= u16::from(bw) {
                        return self.extract(base, sh as u8, width);
                    }
                }
            }
            (
                BvUnOp::Not,
                BvNode::UnOp {
                    op: BvUnOp::Not,
                    x: inner,
                    ..
                },
            )
            | (
                BvUnOp::Neg,
                BvNode::UnOp {
                    op: BvUnOp::Neg,
                    x: inner,
                    ..
                },
            )
            | (
                BvUnOp::Bswap,
                BvNode::UnOp {
                    op: BvUnOp::Bswap,
                    x: inner,
                    ..
                },
            )
            | (
                BvUnOp::Rbit,
                BvNode::UnOp {
                    op: BvUnOp::Rbit,
                    x: inner,
                    ..
                },
            ) if self.width(inner) == width => {
                return inner;
            }
            (
                BvUnOp::Trunc,
                BvNode::UnOp {
                    op: BvUnOp::ZExt | BvUnOp::SExt,
                    x: inner,
                    ..
                },
            ) if self.width(inner) == width => {
                return inner;
            }
            (
                BvUnOp::Trunc,
                BvNode::UnOp {
                    op: BvUnOp::ZExt | BvUnOp::SExt,
                    x: inner,
                    ..
                },
            ) if self.width(inner) > width => {
                return self.unop(BvUnOp::Trunc, inner, width);
            }
            (
                BvUnOp::ZExt,
                BvNode::UnOp {
                    op: BvUnOp::ZExt,
                    x: inner,
                    ..
                },
            ) => {
                return self.unop(BvUnOp::ZExt, inner, width);
            }
            _ => {}
        }
        self.intern_node(BvNode::UnOp { op, x, width })
    }

    pub(super) fn binop(&mut self, op: BvBinOp, mut a: NodeId, mut b: NodeId, width: u8) -> NodeId {
        a = self.adapt_width(a, width, false);
        b = self.adapt_width(b, width, false);
        if op.is_commutative() {
            // 规范化：常量放右侧；若都不是常量，较小 NodeId 放左侧，大幅提升公共子表达式与 MBA 规则命中率
            let swap = match (self.as_const(a), self.as_const(b)) {
                (Some(_), None) => true,
                (None, Some(_)) => false,
                _ => a > b,
            };
            if swap {
                std::mem::swap(&mut a, &mut b);
            }
        }
        if let (Some(va), Some(vb)) = (self.as_const(a), self.as_const(b)) {
            if let Some(res) = eval_binop(op, va, vb, width) {
                return self.c(res, width);
            }
        }
        let all_ones = width_mask(width);
        // 移位/旋转常量右操作数按 ARM64 语义规约为 mod width（防止 C shift-count-overflow UB）
        if matches!(
            op,
            BvBinOp::Shl | BvBinOp::Lshr | BvBinOp::Ashr | BvBinOp::Ror
        ) {
            if let Some(vb) = self.as_const(b) {
                let w = u64::from(width.max(1));
                let rem = vb % w;
                if rem != vb {
                    b = self.c(rem, width);
                }
            }
        }
        // 基础恒等/吸收律（构造期即化简，防止 DAG 膨胀）
        match (op, self.as_const(b)) {
            (
                BvBinOp::Add
                | BvBinOp::Sub
                | BvBinOp::Or
                | BvBinOp::Xor
                | BvBinOp::Shl
                | BvBinOp::Lshr
                | BvBinOp::Ashr
                | BvBinOp::Ror,
                Some(0),
            ) => {
                return a;
            }
            (BvBinOp::And | BvBinOp::Mul | BvBinOp::UMulh | BvBinOp::SMulh, Some(0)) => {
                return self.c(0, width)
            }
            (BvBinOp::Mul | BvBinOp::UDiv | BvBinOp::SDiv, Some(1)) => return a,
            (BvBinOp::And, Some(v)) if v == all_ones => return a,
            (BvBinOp::And, Some(v)) => {
                // 消除对窄 ZExt 节点的冗余高位掩码（例如 `((uint64_t)(uint8_t)x) & 0xff` -> `(uint64_t)(uint8_t)x`）
                if let BvNode::UnOp {
                    op: BvUnOp::ZExt,
                    x: inner,
                    ..
                } = self.get(a)
                {
                    let imask = width_mask(self.width(*inner));
                    if (v & imask) == imask {
                        return a;
                    }
                }
            }
            (BvBinOp::Or, Some(v)) if v == all_ones => return self.c(all_ones, width),
            _ => {}
        }
        if a == b {
            match op {
                BvBinOp::Sub | BvBinOp::Xor => return self.c(0, width),
                BvBinOp::And | BvBinOp::Or => return a,
                _ => {}
            }
        }
        if op == BvBinOp::Sub && self.as_const(a) == Some(0) {
            return self.unop(BvUnOp::Neg, b, width);
        }
        if op == BvBinOp::Xor && self.as_const(b) == Some(all_ones) {
            return self.unop(BvUnOp::Not, a, width);
        }
        self.intern_node(BvNode::BinOp { op, a, b, width })
    }

    /// 尝试把小端字节序列合并回原始节点（完美消除栈 spill `str w0, [sp, #8]; ldr w1, [sp, #8]`）
    pub(super) fn concat_le_bytes(&mut self, bytes: &[NodeId]) -> NodeId {
        debug_assert!(matches!(bytes.len(), 1 | 2 | 4 | 8));
        let total_w = (bytes.len() * 8) as u8;
        if bytes.len() == 1 {
            return bytes[0];
        }
        // 快路径 1：全部来自同一个底层节点的连续低位 Extract（栈 spill 零损耗还原！）
        if let Some(orig) = self.detect_contiguous_extract_source(bytes) {
            return self.adapt_width(orig, total_w, false);
        }
        // 快路径 2：全部是常量字节 -> 折叠为单个常量
        if bytes.iter().all(|&b| self.as_const(b).is_some()) {
            let mut acc = 0u64;
            for (i, &b) in bytes.iter().enumerate() {
                acc |= (self.as_const(b).unwrap() & 0xFF) << (i * 8);
            }
            return self.c(acc, total_w);
        }
        // 常规拼装：b[0] | (b[1] << 8) | ...
        let mut acc = self.adapt_width(bytes[0], total_w, false);
        for (i, &b) in bytes.iter().enumerate().skip(1) {
            let ext = self.adapt_width(b, total_w, false);
            let sh = self.c((i * 8) as u64, total_w);
            let shifted = self.binop(BvBinOp::Shl, ext, sh, total_w);
            acc = self.binop(BvBinOp::Or, acc, shifted, total_w);
        }
        acc
    }

    fn detect_contiguous_extract_source(&self, bytes: &[NodeId]) -> Option<NodeId> {
        let (base, base_lsb) = match self.get(bytes[0]) {
            BvNode::Extract { x, lsb, width: 8 } => (*x, *lsb),
            BvNode::UnOp {
                op: BvUnOp::Trunc,
                x,
                width: 8,
            } => (*x, 0),
            _ => return None,
        };
        if base_lsb != 0 || self.width(base) < (bytes.len() * 8) as u8 {
            return None;
        }
        for (i, &bid) in bytes.iter().enumerate().skip(1) {
            let expect_lsb = (i * 8) as u8;
            match self.get(bid) {
                BvNode::Extract { x, lsb, width: 8 } if *x == base && *lsb == expect_lsb => {}
                _ => return None,
            }
        }
        Some(base)
    }

    /// 递归计算并缓存节点的 Known-Bits（已知零位 / 已知一位）
    fn known_bits(&self, id: NodeId, cache: &mut HashMap<NodeId, KnownBits>) -> KnownBits {
        if let Some(&kb) = cache.get(&id) {
            return kb;
        }
        let kb = match self.get(id) {
            BvNode::Const { val, width } => KnownBits::constant(*val, *width),
            BvNode::SymReg { width, .. }
            | BvNode::TableLoad { width, .. }
            | BvNode::Opaque { width, .. } => KnownBits::unknown(*width),
            BvNode::SymMemByte { .. } => KnownBits::unknown(8),
            BvNode::AesOp { .. } => KnownBits::unknown(64),
            BvNode::Extract { x, lsb, width } => {
                let xkb = self.known_bits(*x, cache);
                let l = *lsb;
                let w = *width;
                let m = width_mask(w);
                if l >= 64 {
                    KnownBits::constant(0, w)
                } else {
                    let hi_z = if l == 0 { 0 } else { !((1u64 << (64 - l)) - 1) };
                    KnownBits {
                        zero: ((xkb.zero >> l) | hi_z) | !m,
                        one: (xkb.one >> l) & m,
                    }
                }
            }
            BvNode::UnOp { op, x, width } => {
                let xw = self.width(*x);
                let xkb = self.known_bits(*x, cache);
                let w = *width;
                let m = width_mask(w);
                match op {
                    BvUnOp::Not => KnownBits {
                        zero: xkb.one | !m,
                        one: xkb.zero & m,
                    },
                    BvUnOp::ZExt | BvUnOp::Trunc => KnownBits {
                        zero: xkb.zero | !m,
                        one: xkb.one & m,
                    },
                    BvUnOp::SExt => {
                        let am = width_mask(xw);
                        let sb = 1u64 << xw.saturating_sub(1);
                        let ext = m & !am;
                        let mut z = xkb.zero & am;
                        let mut o = xkb.one & am;
                        if (xkb.zero & sb) != 0 {
                            z |= ext;
                        } else if (xkb.one & sb) != 0 {
                            o |= ext;
                        }
                        KnownBits {
                            zero: z | !m,
                            one: o & m,
                        }
                    }
                    BvUnOp::Bswap => KnownBits {
                        zero: bswap_within_width(xkb.zero & m, w) | !m,
                        one: bswap_within_width(xkb.one & m, w) & m,
                    },
                    BvUnOp::Rbit => {
                        if w == 0 || w > 64 {
                            KnownBits::unknown(w)
                        } else {
                            let rev_z = (xkb.zero & m).reverse_bits() >> (64 - u32::from(w));
                            let rev_o = (xkb.one & m).reverse_bits() >> (64 - u32::from(w));
                            KnownBits {
                                zero: rev_z | !m,
                                one: rev_o & m,
                            }
                        }
                    }
                    BvUnOp::Neg => {
                        // 低位连续已知 0 位在取负后仍恒为 0
                        let tz = xkb.zero.trailing_ones().min(u32::from(w));
                        let low_z = if tz >= 64 { u64::MAX } else { (1u64 << tz) - 1 };
                        KnownBits {
                            zero: low_z | !m,
                            one: 0,
                        }
                    }
                    BvUnOp::Clz => {
                        // 结果范围为 0..=w（与 eval_unop / CCodeEmitter / SMT2 一致）
                        let max_val = u64::from(w);
                        let keep_bits = (64 - max_val.leading_zeros()).min(u32::from(w));
                        let keep_mask = if keep_bits >= 64 {
                            u64::MAX
                        } else {
                            (1u64 << keep_bits) - 1
                        };
                        KnownBits {
                            zero: (!keep_mask) | !m,
                            one: 0,
                        }
                    }
                }
            }
            BvNode::BinOp { op, a, b, width } => {
                let akb = self.known_bits(*a, cache);
                let bkb = self.known_bits(*b, cache);
                let w = *width;
                let m = width_mask(w);
                match op {
                    BvBinOp::And => KnownBits {
                        zero: akb.zero | bkb.zero | !m,
                        one: (akb.one & bkb.one) & m,
                    },
                    BvBinOp::Or => KnownBits {
                        zero: (akb.zero & bkb.zero) | !m,
                        one: (akb.one | bkb.one) & m,
                    },
                    BvBinOp::Xor => KnownBits {
                        zero: ((akb.zero & bkb.zero) | (akb.one & bkb.one)) | !m,
                        one: ((akb.zero & bkb.one) | (akb.one & bkb.zero)) & m,
                    },
                    BvBinOp::Shl => {
                        if let Some(k) = self.as_const(*b) {
                            let eff = k % u64::from(w.max(1));
                            let low_z = if eff == 0 {
                                0
                            } else if eff >= 64 {
                                u64::MAX
                            } else {
                                (1u64 << eff) - 1
                            };
                            KnownBits {
                                zero: ((akb.zero << eff) | low_z) | !m,
                                one: (akb.one << eff) & m,
                            }
                        } else {
                            KnownBits::unknown(w)
                        }
                    }
                    BvBinOp::Lshr => {
                        if let Some(k) = self.as_const(*b) {
                            let eff = k % u64::from(w.max(1));
                            let hi_z = if eff == 0 {
                                0
                            } else if eff >= 64 {
                                u64::MAX
                            } else {
                                !((1u64 << (64 - eff)) - 1)
                            };
                            KnownBits {
                                zero: ((akb.zero >> eff) | hi_z) | !m,
                                one: (akb.one >> eff) & m,
                            }
                        } else {
                            KnownBits::unknown(w)
                        }
                    }
                    BvBinOp::Ashr => {
                        if let Some(k) = self.as_const(*b) {
                            let eff = (k % u64::from(w.max(1))) as u8;
                            let sb = 1u64 << w.saturating_sub(1);
                            let mut z = (akb.zero & m) >> eff;
                            let mut o = (akb.one & m) >> eff;
                            if eff > 0 {
                                let fill = m & !width_mask(w.saturating_sub(eff));
                                if (akb.zero & sb) != 0 {
                                    z |= fill;
                                } else if (akb.one & sb) != 0 {
                                    o |= fill;
                                }
                            }
                            KnownBits {
                                zero: z | !m,
                                one: o & m,
                            }
                        } else {
                            KnownBits::unknown(w)
                        }
                    }
                    BvBinOp::Ror => {
                        if let Some(k) = self.as_const(*b) {
                            KnownBits {
                                zero: ror_within_width(akb.zero & m, k, w) | !m,
                                one: ror_within_width(akb.one & m, k, w) & m,
                            }
                        } else {
                            KnownBits::unknown(w)
                        }
                    }
                    BvBinOp::Add => {
                        if akb.is_disjoint_nonzero(bkb) {
                            KnownBits {
                                zero: (akb.zero & bkb.zero) | !m,
                                one: (akb.one | bkb.one) & m,
                            }
                        } else {
                            let tz = akb
                                .zero
                                .trailing_ones()
                                .min(bkb.zero.trailing_ones())
                                .min(u32::from(w));
                            let low_z = if tz >= 64 { u64::MAX } else { (1u64 << tz) - 1 };
                            KnownBits {
                                zero: low_z | !m,
                                one: 0,
                            }
                        }
                    }
                    BvBinOp::Sub => {
                        let tz = akb
                            .zero
                            .trailing_ones()
                            .min(bkb.zero.trailing_ones())
                            .min(u32::from(w));
                        let low_z = if tz >= 64 { u64::MAX } else { (1u64 << tz) - 1 };
                        KnownBits {
                            zero: low_z | !m,
                            one: 0,
                        }
                    }
                    BvBinOp::Mul => {
                        let tz = akb
                            .zero
                            .trailing_ones()
                            .saturating_add(bkb.zero.trailing_ones())
                            .min(u32::from(w));
                        let low_z = if tz >= 64 { u64::MAX } else { (1u64 << tz) - 1 };
                        KnownBits {
                            zero: low_z | !m,
                            one: 0,
                        }
                    }
                    _ => KnownBits::unknown(w),
                }
            }
        };
        cache.insert(id, kb);
        kb
    }

    /// 执行不动点代数 / Known-Bits / 密码模式 / MBA 反混淆化简，返回化简后的新根节点
    pub(super) fn simplify_root(&mut self, root: NodeId) -> NodeId {
        let mut cur = root;
        for _ in 0..8 {
            let mut memo = HashMap::new();
            let mut kb_cache = HashMap::new();
            let next = self.simplify_rec(cur, &mut memo, &mut kb_cache);
            if next == cur {
                break;
            }
            cur = next;
        }
        cur
    }

    /// 使用 Known-Bits 尝试穿透 `Extract(x, lsb, width)`（涵盖 `Trunc` = `Extract(..., 0, width)`）
    fn simplify_extract_with_kb(
        &mut self,
        x: NodeId,
        lsb: u8,
        width: u8,
        kb_cache: &mut HashMap<NodeId, KnownBits>,
    ) -> NodeId {
        let xkb = self.known_bits(x, kb_cache);
        if xkb.is_zero_in_range(lsb, width) {
            return self.c(0, width);
        }
        let extracted = self.extract(x, lsb, width);
        if let Some(c) = self.known_bits(extracted, kb_cache).as_const(width) {
            return self.c(c, width);
        }
        match self.get(x).clone() {
            // 穿透 Or / Xor：若某一分支在 [lsb, lsb+width) 已知全为 0，直接提取另一分支
            BvNode::BinOp {
                op: BvBinOp::Or | BvBinOp::Xor,
                a,
                b,
                ..
            } => {
                if self.known_bits(b, kb_cache).is_zero_in_range(lsb, width) {
                    return self.simplify_extract_with_kb(a, lsb, width, kb_cache);
                }
                if self.known_bits(a, kb_cache).is_zero_in_range(lsb, width) {
                    return self.simplify_extract_with_kb(b, lsb, width, kb_cache);
                }
            }
            // 穿透无进位 Add：若两操作数位不重叠且其一在目标片区已知为 0，直接提取另一侧
            BvNode::BinOp {
                op: BvBinOp::Add,
                a,
                b,
                ..
            } => {
                let akb = self.known_bits(a, kb_cache);
                let bkb = self.known_bits(b, kb_cache);
                if akb.is_disjoint_nonzero(bkb) {
                    if bkb.is_zero_in_range(lsb, width) {
                        return self.simplify_extract_with_kb(a, lsb, width, kb_cache);
                    }
                    if akb.is_zero_in_range(lsb, width) {
                        return self.simplify_extract_with_kb(b, lsb, width, kb_cache);
                    }
                } else if lsb == 0 {
                    // 若一侧在 [0, width) 全为 0，不可能对低 width 位产生任何和/进位影响
                    if bkb.is_zero_in_range(0, width) {
                        return self.simplify_extract_with_kb(a, 0, width, kb_cache);
                    }
                    if akb.is_zero_in_range(0, width) {
                        return self.simplify_extract_with_kb(b, 0, width, kb_cache);
                    }
                }
            }
            // 穿透常量左移：`Extract(a << k, lsb, w)`
            BvNode::BinOp {
                op: BvBinOp::Shl,
                a,
                b,
                width: bw,
            } => {
                if let Some(k_raw) = self.as_const(b) {
                    let k = (k_raw % u64::from(bw.max(1))) as u8;
                    if u16::from(lsb) + u16::from(width) <= u16::from(k) {
                        return self.c(0, width);
                    }
                    if lsb >= k && u16::from(lsb) + u16::from(width) <= u16::from(bw) {
                        return self.simplify_extract_with_kb(a, lsb - k, width, kb_cache);
                    }
                }
            }
            // 穿透常量逻辑右移：`Extract(a >> k, lsb, w)` -> `Extract(a, lsb + k, w)`
            BvNode::BinOp {
                op: BvBinOp::Lshr,
                a,
                b,
                width: bw,
            } => {
                if let Some(k_raw) = self.as_const(b) {
                    let k = (k_raw % u64::from(bw.max(1))) as u8;
                    if u16::from(lsb) + u16::from(k) + u16::from(width) <= u16::from(self.width(a))
                    {
                        return self.simplify_extract_with_kb(a, lsb + k, width, kb_cache);
                    }
                }
            }
            // 穿透常量掩码：`Extract(a & mask, lsb, w)` 若 mask 覆盖了整个目标片区 -> `Extract(a, lsb, w)`
            BvNode::BinOp {
                op: BvBinOp::And,
                a,
                b,
                ..
            } => {
                if let Some(m) = self.as_const(b) {
                    let sm = width_mask(width);
                    let shifted_m = if lsb >= 64 { 0 } else { (m >> lsb) & sm };
                    if shifted_m == sm {
                        return self.simplify_extract_with_kb(a, lsb, width, kb_cache);
                    }
                    if shifted_m == 0 {
                        return self.c(0, width);
                    }
                }
            }
            // 穿透嵌套 Extract
            BvNode::Extract {
                x: inner,
                lsb: ilsb,
                width: iw,
            } if u16::from(lsb) + u16::from(width) <= u16::from(iw) => {
                return self.simplify_extract_with_kb(inner, ilsb + lsb, width, kb_cache);
            }
            _ => {}
        }
        extracted
    }

    fn simplify_rec(
        &mut self,
        id: NodeId,
        memo: &mut HashMap<NodeId, NodeId>,
        kb_cache: &mut HashMap<NodeId, KnownBits>,
    ) -> NodeId {
        if let Some(&res) = memo.get(&id) {
            return res;
        }
        let node = self.get(id).clone();
        let out = match node {
            BvNode::Const { .. } | BvNode::SymReg { .. } | BvNode::SymMemByte { .. } => id,
            BvNode::Extract { x, lsb, width } => {
                let sx = self.simplify_rec(x, memo, kb_cache);
                self.simplify_extract_with_kb(sx, lsb, width, kb_cache)
            }
            BvNode::TableLoad {
                table_id,
                idx,
                elem_bytes,
                width,
                sample_idx,
                sample_out,
            } => {
                let sidx = self.simplify_rec(idx, memo, kb_cache);
                self.intern_node(BvNode::TableLoad {
                    table_id,
                    idx: sidx,
                    elem_bytes,
                    width,
                    sample_idx,
                    sample_out,
                })
            }
            BvNode::AesOp {
                kind,
                state_lo,
                state_hi,
                key_lo,
                key_hi,
                hi_half,
            } => {
                let slo = self.simplify_rec(state_lo, memo, kb_cache);
                let shi = self.simplify_rec(state_hi, memo, kb_cache);
                let klo = key_lo.map(|k| self.simplify_rec(k, memo, kb_cache));
                let khi = key_hi.map(|k| self.simplify_rec(k, memo, kb_cache));
                // 若全部输入为编译期常量，直接常量折叠为精确 64-bit 结果
                if let (Some(vslo), Some(vshi)) = (self.as_const(slo), self.as_const(shi)) {
                    let key_consts = match (klo, khi) {
                        (Some(a), Some(b)) => match (self.as_const(a), self.as_const(b)) {
                            (Some(va), Some(vb)) => Some(Some((va, vb))),
                            _ => None,
                        },
                        (None, None) => Some(None),
                        _ => None,
                    };
                    if let Some(kc) = key_consts {
                        let (rlo, rhi) = eval_aes_op_128(kind, (vslo, vshi), kc);
                        let v = if hi_half { rhi } else { rlo };
                        let out = self.c(v, 64);
                        memo.insert(id, out);
                        return out;
                    }
                }
                self.intern_node(BvNode::AesOp {
                    kind,
                    state_lo: slo,
                    state_hi: shi,
                    key_lo: klo,
                    key_hi: khi,
                    hi_half,
                })
            }
            BvNode::Opaque {
                asm,
                args,
                width,
                sample,
            } => {
                let sargs = args
                    .into_iter()
                    .map(|a| self.simplify_rec(a, memo, kb_cache))
                    .collect();
                self.intern_node(BvNode::Opaque {
                    asm,
                    args: sargs,
                    width,
                    sample,
                })
            }
            BvNode::UnOp { op, x, width } => {
                let sx = self.simplify_rec(x, memo, kb_cache);
                if op == BvUnOp::Trunc {
                    let out = self.simplify_extract_with_kb(sx, 0, width, kb_cache);
                    memo.insert(id, out);
                    return out;
                }
                // De Morgan 化简：~(~a & ~b) -> a | b；~(~a | ~b) -> a & b
                if op == BvUnOp::Not {
                    if let BvNode::BinOp {
                        op: bop @ (BvBinOp::And | BvBinOp::Or),
                        a,
                        b,
                        width: bw,
                    } = self.get(sx).clone()
                    {
                        if let (
                            BvNode::UnOp {
                                op: BvUnOp::Not,
                                x: na,
                                ..
                            },
                            BvNode::UnOp {
                                op: BvUnOp::Not,
                                x: nb,
                                ..
                            },
                        ) = (self.get(a).clone(), self.get(b).clone())
                        {
                            let dual = if bop == BvBinOp::And {
                                BvBinOp::Or
                            } else {
                                BvBinOp::And
                            };
                            let simplified = self.binop(dual, na, nb, bw);
                            memo.insert(id, simplified);
                            return simplified;
                        }
                    }
                }
                let rebuilt = self.unop(op, sx, width);
                if let Some(c) = self.known_bits(rebuilt, kb_cache).as_const(width) {
                    self.c(c, width)
                } else {
                    rebuilt
                }
            }
            BvNode::BinOp { op, a, b, width } => {
                let sa = self.simplify_rec(a, memo, kb_cache);
                let sb = self.simplify_rec(b, memo, kb_cache);
                let rebuilt = self.binop(op, sa, sb, width);
                let after_kb = self.simplify_binop_known_bits(rebuilt, kb_cache);
                self.simplify_binop_rules(after_kb, kb_cache)
            }
        };
        memo.insert(id, out);
        out
    }

    /// 基于 Known-Bits 的二元运算化简（消除 VMP 零位右移、多跳冗余掩码、零位字节槽拼接噪声）
    fn simplify_binop_known_bits(
        &mut self,
        id: NodeId,
        kb_cache: &mut HashMap<NodeId, KnownBits>,
    ) -> NodeId {
        let BvNode::BinOp { op, a, b, width } = self.get(id).clone() else {
            return id;
        };
        let kb_self = self.known_bits(id, kb_cache);
        if let Some(c) = kb_self.as_const(width) {
            return self.c(c, width);
        }
        match op {
            BvBinOp::And => {
                if let Some(mask) = self.as_const(b) {
                    let akb = self.known_bits(a, kb_cache);
                    // 多跳冗余掩码消除：若 mask 清除的所有位在 a 中已恒为 0 -> 直接返回 a
                    if (akb.zero | mask) == u64::MAX {
                        return a;
                    }
                    // 穿透 Or / Xor 过滤无交集分支：`(x | y) & mask` 若 `y & mask == 0` -> `x & mask`
                    if let BvNode::BinOp {
                        op: BvBinOp::Or | BvBinOp::Xor,
                        a: x,
                        b: y,
                        ..
                    } = self.get(a).clone()
                    {
                        let xkb = self.known_bits(x, kb_cache);
                        let ykb = self.known_bits(y, kb_cache);
                        if (ykb.zero | !mask) == u64::MAX {
                            let next = self.binop(BvBinOp::And, x, b, width);
                            return self.simplify_binop_known_bits(next, kb_cache);
                        }
                        if (xkb.zero | !mask) == u64::MAX {
                            let next = self.binop(BvBinOp::And, y, b, width);
                            return self.simplify_binop_known_bits(next, kb_cache);
                        }
                    }
                    // 穿透 Lshr + (Or / Xor)：`((x | y) >> k) & mask`
                    // 若一侧在 `eff_mask = (mask << k)` 覆盖的位区间上已知全为 0，直接剔除该侧（解开 VMP 64-bit 中间字节提取）
                    if let BvNode::BinOp {
                        op: BvBinOp::Lshr,
                        a: inner,
                        b: sh_id,
                        ..
                    } = self.get(a).clone()
                    {
                        if let Some(k_raw) = self.as_const(sh_id) {
                            let k = (k_raw % u64::from(width.max(1))) as u8;
                            let wm = width_mask(width);
                            let eff_mask = if k >= 64 {
                                0
                            } else {
                                (mask & wm).wrapping_shl(u32::from(k)) & wm
                            };
                            if eff_mask == 0 {
                                return self.c(0, width);
                            }
                            if let BvNode::BinOp {
                                op: BvBinOp::Or | BvBinOp::Xor,
                                a: x,
                                b: y,
                                ..
                            } = self.get(inner).clone()
                            {
                                let xkb = self.known_bits(x, kb_cache);
                                let ykb = self.known_bits(y, kb_cache);
                                if (ykb.zero | !eff_mask) == u64::MAX {
                                    let shifted = self.binop(BvBinOp::Lshr, x, sh_id, width);
                                    let shifted = self.simplify_binop_known_bits(shifted, kb_cache);
                                    let next = self.binop(BvBinOp::And, shifted, b, width);
                                    return self.simplify_binop_known_bits(next, kb_cache);
                                }
                                if (xkb.zero | !eff_mask) == u64::MAX {
                                    let shifted = self.binop(BvBinOp::Lshr, y, sh_id, width);
                                    let shifted = self.simplify_binop_known_bits(shifted, kb_cache);
                                    let next = self.binop(BvBinOp::And, shifted, b, width);
                                    return self.simplify_binop_known_bits(next, kb_cache);
                                }
                            }
                        }
                    }
                }
            }
            BvBinOp::Lshr => {
                if let Some(k_raw) = self.as_const(b) {
                    let k = (k_raw % u64::from(width.max(1))) as u8;
                    if k > 0 {
                        match self.get(a).clone() {
                            // `((x | y) >> k)` 当一侧高 [k, width) 位恒为 0 -> 丢弃该侧
                            BvNode::BinOp {
                                op: BvBinOp::Or | BvBinOp::Xor,
                                a: x,
                                b: y,
                                ..
                            } => {
                                let rem = width.saturating_sub(k);
                                if self.known_bits(x, kb_cache).is_zero_in_range(k, rem) {
                                    return self.binop(BvBinOp::Lshr, y, b, width);
                                }
                                if self.known_bits(y, kb_cache).is_zero_in_range(k, rem) {
                                    return self.binop(BvBinOp::Lshr, x, b, width);
                                }
                            }
                            // `(x << k) >> k` -> `x & mask(width - k)`（若 x 高 k 位已为 0 则再直接消掩码成 x）
                            BvNode::BinOp {
                                op: BvBinOp::Shl,
                                a: x,
                                b: sh2,
                                ..
                            } if self.as_const(sh2) == Some(u64::from(k)) => {
                                let keep = self.c(width_mask(width.saturating_sub(k)), width);
                                let masked = self.binop(BvBinOp::And, x, keep, width);
                                return self.simplify_binop_known_bits(masked, kb_cache);
                            }
                            _ => {}
                        }
                    }
                }
            }
            BvBinOp::Add => {
                // 当无进位字节槽加法出现 `lo + (hi << 8*k)` 时规范为 `Or`，解锁字节重装与 Extract 穿透
                let is_byte_shift = |n: NodeId| {
                    matches!(
                        self.get(n),
                        BvNode::BinOp { op: BvBinOp::Shl, b: sh, .. }
                            if self.as_const(*sh).is_some_and(|v| v > 0 && v % 8 == 0)
                    )
                };
                if (is_byte_shift(a) || is_byte_shift(b))
                    && self
                        .known_bits(a, kb_cache)
                        .is_disjoint_nonzero(self.known_bits(b, kb_cache))
                {
                    return self.binop(BvBinOp::Or, a, b, width);
                }
            }
            _ => {}
        }
        id
    }

    /// 识别是否是 `2 * t`（覆盖 `t << 1`、`t * 2`、`t + t`）
    fn match_twice(&self, id: NodeId) -> Option<NodeId> {
        match self.get(id) {
            BvNode::BinOp {
                op: BvBinOp::Shl,
                a,
                b,
                ..
            } if self.as_const(*b) == Some(1) => Some(*a),
            BvNode::BinOp {
                op: BvBinOp::Mul,
                a,
                b,
                ..
            } if self.as_const(*b) == Some(2) => Some(*a),
            BvNode::BinOp {
                op: BvBinOp::Add,
                a,
                b,
                ..
            } if a == b => Some(*a),
            _ => None,
        }
    }

    /// 判断节点是否为「多字节按 8-bit 槽位左移 `|` 拼装而成的打包字」（排除纯连续 `SymMemByte` 载荷 `LOAD_LE`），
    /// 若命中则适合展开为逐字节 `out[i] = ...` 赋值以消除 VMP 字节拼装噪声。
    pub(super) fn is_byte_packed_or_tree(&self, root: NodeId, byte_len: usize) -> bool {
        if !matches!(byte_len, 2 | 4 | 8) {
            return false;
        }
        let width = (byte_len * 8) as u8;
        if self.width(root) != width {
            return false;
        }
        let mut terms = Vec::with_capacity(byte_len);
        let mut stack = vec![root];
        while let Some(cur) = stack.pop() {
            if let BvNode::BinOp {
                op: BvBinOp::Or,
                a,
                b,
                width: w,
            } = self.get(cur)
            {
                if *w == width {
                    stack.push(*b);
                    stack.push(*a);
                    continue;
                }
            }
            terms.push(cur);
            if terms.len() > byte_len {
                return false;
            }
        }
        if terms.len() < 2 {
            return false;
        }
        // 排除纯连续 SymMemByte（已有更紧凑的 LOAD16/32/64_LE 表达式）
        let mut mem_addrs: Vec<Option<(u64, u32)>> = vec![None; byte_len];
        let mut all_sym_mem = terms.len() == byte_len;
        let mut kb_cache = HashMap::new();
        let mut used_lanes = 0u16;
        for &t in &terms {
            if self.as_const(t).is_some() {
                all_sym_mem = false;
                continue;
            }
            let kb = self.known_bits(t, &mut kb_cache);
            let mut matched_lane = None;
            for lane in 0..byte_len {
                let lane_mask = 0xFFu64 << (lane * 8);
                if (kb.zero | lane_mask) == u64::MAX {
                    matched_lane = Some(lane);
                    break;
                }
            }
            let Some(lane) = matched_lane else {
                return false;
            };
            if (used_lanes & (1u16 << lane)) != 0 {
                return false;
            }
            used_lanes |= 1u16 << lane;
            if all_sym_mem {
                // 检查是否为单纯的 `ZExt(SymMemByte) << (lane*8)`
                let inner = match self.get(t) {
                    BvNode::BinOp {
                        op: BvBinOp::Shl,
                        a,
                        b,
                        ..
                    } if self.as_const(*b) == Some((lane * 8) as u64) => *a,
                    _ if lane == 0 => t,
                    _ => {
                        all_sym_mem = false;
                        continue;
                    }
                };
                let leaf = match self.get(inner) {
                    BvNode::UnOp {
                        op: BvUnOp::ZExt,
                        x,
                        ..
                    } => *x,
                    _ => inner,
                };
                if let BvNode::SymMemByte { addr, epoch, .. } = self.get(leaf) {
                    mem_addrs[lane] = Some((*addr, *epoch));
                } else {
                    all_sym_mem = false;
                }
            }
        }
        if all_sym_mem {
            if let Some((base, epoch0)) = mem_addrs[0] {
                if (0..byte_len)
                    .all(|i| mem_addrs[i] == Some((base.wrapping_add(i as u64), epoch0)))
                {
                    return false;
                }
            }
        }
        used_lanes.count_ones() >= 2
    }

    fn simplify_binop_rules(
        &mut self,
        id: NodeId,
        kb_cache: &mut HashMap<NodeId, KnownBits>,
    ) -> NodeId {
        let BvNode::BinOp { op, a, b, width } = self.get(id).clone() else {
            return id;
        };
        let na = self.get(a).clone();
        let nb = self.get(b).clone();

        // 1. 结合律常数合并：((x op c1) op c2) -> x op (c1 op c2)
        if let Some(c2) = self.as_const(b) {
            if let BvNode::BinOp {
                op: inner_op,
                a: x,
                b: c1_id,
                ..
            } = na
            {
                if let Some(c1) = self.as_const(c1_id) {
                    match (op, inner_op) {
                        (BvBinOp::Add, BvBinOp::Add) => {
                            let c = self.c(c1.wrapping_add(c2), width);
                            return self.binop(BvBinOp::Add, x, c, width);
                        }
                        (BvBinOp::Add, BvBinOp::Sub) => {
                            let c = self.c(c2.wrapping_sub(c1), width);
                            return self.binop(BvBinOp::Add, x, c, width);
                        }
                        (BvBinOp::Sub, BvBinOp::Add) => {
                            let c = self.c(c1.wrapping_sub(c2), width);
                            return self.binop(BvBinOp::Add, x, c, width);
                        }
                        (BvBinOp::Sub, BvBinOp::Sub) => {
                            let c = self.c(c1.wrapping_add(c2), width);
                            return self.binop(BvBinOp::Sub, x, c, width);
                        }
                        (BvBinOp::Xor, BvBinOp::Xor) => {
                            let c = self.c(c1 ^ c2, width);
                            return self.binop(BvBinOp::Xor, x, c, width);
                        }
                        (BvBinOp::And, BvBinOp::And) => {
                            let c = self.c(c1 & c2, width);
                            return self.binop(BvBinOp::And, x, c, width);
                        }
                        (BvBinOp::Or, BvBinOp::Or) => {
                            let c = self.c(c1 | c2, width);
                            return self.binop(BvBinOp::Or, x, c, width);
                        }
                        (BvBinOp::Shl, BvBinOp::Shl) | (BvBinOp::Lshr, BvBinOp::Lshr)
                            if c1.saturating_add(c2) < u64::from(width) =>
                        {
                            let c = self.c(c1 + c2, width);
                            return self.binop(op, x, c, width);
                        }
                        (BvBinOp::Ror, BvBinOp::Ror) => {
                            let w = u64::from(width.max(1));
                            let c = self.c(((c1 % w) + (c2 % w)) % w, width);
                            return self.binop(BvBinOp::Ror, x, c, width);
                        }
                        _ => {}
                    }
                }
            }
            // (~a) + 1 -> -a ; (-a) - 1 -> ~a
            if op == BvBinOp::Add && c2 == 1 {
                if let BvNode::UnOp {
                    op: BvUnOp::Not, x, ..
                } = na
                {
                    return self.unop(BvUnOp::Neg, x, width);
                }
            }
            if op == BvBinOp::Sub && c2 == 1 {
                if let BvNode::UnOp {
                    op: BvUnOp::Neg, x, ..
                } = na
                {
                    return self.unop(BvUnOp::Not, x, width);
                }
            }
        }

        // 2. XOR 自消去：(x ^ y) ^ y -> x ；a + (-b) -> a - b ；a - (-b) -> a + b
        if op == BvBinOp::Xor {
            if let BvNode::BinOp {
                op: BvBinOp::Xor,
                a: x,
                b: y,
                ..
            } = na
            {
                if y == b {
                    return x;
                }
                if x == b {
                    return y;
                }
            }
            if let BvNode::BinOp {
                op: BvBinOp::Xor,
                a: x,
                b: y,
                ..
            } = nb
            {
                if y == a {
                    return x;
                }
                if x == a {
                    return y;
                }
            }
        }
        if op == BvBinOp::Add {
            if let BvNode::UnOp {
                op: BvUnOp::Neg, x, ..
            } = nb
            {
                return self.binop(BvBinOp::Sub, a, x, width);
            }
            if let BvNode::UnOp {
                op: BvUnOp::Neg, x, ..
            } = na
            {
                return self.binop(BvBinOp::Sub, b, x, width);
            }
        }
        if op == BvBinOp::Sub {
            if let BvNode::UnOp {
                op: BvUnOp::Neg, x, ..
            } = nb
            {
                return self.binop(BvBinOp::Add, a, x, width);
            }
        }

        // 3. 循环移位识别（密码学核心模式）：(x >> k) | (x << (w - k)) 或 ^ -> ROTR(x, k)
        if matches!(op, BvBinOp::Or | BvBinOp::Xor) && matches!(width, 32 | 64) {
            if let Some((x, rot)) = self
                .match_rotate(&na, &nb, width, kb_cache)
                .or_else(|| self.match_rotate(&nb, &na, width, kb_cache))
            {
                let c = self.c(rot, width);
                return self.binop(BvBinOp::Ror, x, c, width);
            }
        }

        // 4. 经典 MBA (Mixed Boolean-Arithmetic) 反混淆恒等式（支持双向交换匹配）
        match op {
            BvBinOp::Add => {
                // MBA-1: (x ^ y) + 2*(x & y) -> x + y
                for (lhs, rhs) in [(a, b), (b, a)] {
                    if let (
                        BvNode::BinOp {
                            op: BvBinOp::Xor,
                            a: x1,
                            b: y1,
                            ..
                        },
                        Some(twice_inner),
                    ) = (self.get(lhs).clone(), self.match_twice(rhs))
                    {
                        if let BvNode::BinOp {
                            op: BvBinOp::And,
                            a: x2,
                            b: y2,
                            ..
                        } = self.get(twice_inner).clone()
                        {
                            if (x1 == x2 && y1 == y2) || (x1 == y2 && y1 == x2) {
                                return self.binop(BvBinOp::Add, x1, y1, width);
                            }
                        }
                    }
                    // MBA-2: (x | y) + (x & y) -> x + y
                    if let (
                        BvNode::BinOp {
                            op: BvBinOp::Or,
                            a: x1,
                            b: y1,
                            ..
                        },
                        BvNode::BinOp {
                            op: BvBinOp::And,
                            a: x2,
                            b: y2,
                            ..
                        },
                    ) = (self.get(lhs).clone(), self.get(rhs).clone())
                    {
                        if (x1 == x2 && y1 == y2) || (x1 == y2 && y1 == x2) {
                            return self.binop(BvBinOp::Add, x1, y1, width);
                        }
                    }
                }
            }
            BvBinOp::Sub => {
                // MBA-3: 2*(x | y) - (x ^ y) -> x + y
                if let (
                    Some(twice_inner),
                    BvNode::BinOp {
                        op: BvBinOp::Xor,
                        a: x2,
                        b: y2,
                        ..
                    },
                ) = (self.match_twice(a), nb.clone())
                {
                    if let BvNode::BinOp {
                        op: BvBinOp::Or,
                        a: x1,
                        b: y1,
                        ..
                    } = self.get(twice_inner).clone()
                    {
                        if (x1 == x2 && y1 == y2) || (x1 == y2 && y1 == x2) {
                            return self.binop(BvBinOp::Add, x1, y1, width);
                        }
                    }
                }
                // MBA-4: (x | y) - (x & y) -> x ^ y
                if let (
                    BvNode::BinOp {
                        op: BvBinOp::Or,
                        a: x1,
                        b: y1,
                        ..
                    },
                    BvNode::BinOp {
                        op: BvBinOp::And,
                        a: x2,
                        b: y2,
                        ..
                    },
                ) = (na.clone(), nb.clone())
                {
                    if (x1 == x2 && y1 == y2) || (x1 == y2 && y1 == x2) {
                        return self.binop(BvBinOp::Xor, x1, y1, width);
                    }
                }
                // MBA-5: (x + y) - 2*(x & y) -> x ^ y
                if let (
                    BvNode::BinOp {
                        op: BvBinOp::Add,
                        a: x1,
                        b: y1,
                        ..
                    },
                    Some(twice_inner),
                ) = (na.clone(), self.match_twice(b))
                {
                    if let BvNode::BinOp {
                        op: BvBinOp::And,
                        a: x2,
                        b: y2,
                        ..
                    } = self.get(twice_inner).clone()
                    {
                        if (x1 == x2 && y1 == y2) || (x1 == y2 && y1 == x2) {
                            return self.binop(BvBinOp::Xor, x1, y1, width);
                        }
                    }
                }
                // MBA-6: (x ^ y) - 2*(~x & y) -> x - y
                if let (
                    BvNode::BinOp {
                        op: BvBinOp::Xor,
                        a: x1,
                        b: y1,
                        ..
                    },
                    Some(twice_inner),
                ) = (na.clone(), self.match_twice(b))
                {
                    if let Some((not_arg, other)) = self.match_and_not(twice_inner) {
                        if not_arg == x1 && other == y1 {
                            return self.binop(BvBinOp::Sub, x1, y1, width);
                        }
                        if not_arg == y1 && other == x1 {
                            return self.binop(BvBinOp::Sub, y1, x1, width);
                        }
                    }
                }
                // MBA-7: (x & ~y) - (~x & y) -> x - y
                if let (Some((ny, x1)), Some((nx, y1))) =
                    (self.match_and_not(a), self.match_and_not(b))
                {
                    if nx == x1 && ny == y1 {
                        return self.binop(BvBinOp::Sub, x1, y1, width);
                    }
                }
                // MBA-8: (x | y) - y -> x & ~y
                if let BvNode::BinOp {
                    op: BvBinOp::Or,
                    a: x1,
                    b: y1,
                    ..
                } = na.clone()
                {
                    if y1 == b {
                        let nb_not = self.unop(BvUnOp::Not, y1, width);
                        return self.binop(BvBinOp::And, x1, nb_not, width);
                    }
                    if x1 == b {
                        let nb_not = self.unop(BvUnOp::Not, x1, width);
                        return self.binop(BvBinOp::And, y1, nb_not, width);
                    }
                }
            }
            BvBinOp::Or => {
                // 0. 字节重装恒等式（消除 VM/按字节拆装噪声）：
                //    (uint64_t)(uint8_t)x | ((uint64_t)(uint8_t)(x>>8) << 8) | ... -> x（反序 -> BSWAP(x)）
                if matches!(width, 16 | 32 | 64) {
                    if let Some(collapsed) = self.try_collapse_byte_reassembly(id, width) {
                        return collapsed;
                    }
                }
                // 分配吸收：(a & b) | (a & ~b) -> a
                if let (
                    BvNode::BinOp {
                        op: BvBinOp::And,
                        a: x1,
                        b: y1,
                        ..
                    },
                    Some((not_part, keep_part)),
                ) = (na.clone(), self.match_and_not(b))
                {
                    if (keep_part == x1 && not_part == y1) || (keep_part == y1 && not_part == x1) {
                        return keep_part;
                    }
                }
                if let (
                    BvNode::BinOp {
                        op: BvBinOp::And,
                        a: x1,
                        b: y1,
                        ..
                    },
                    Some((not_part, keep_part)),
                ) = (nb.clone(), self.match_and_not(a))
                {
                    if (keep_part == x1 && not_part == y1) || (keep_part == y1 && not_part == x1) {
                        return keep_part;
                    }
                }
            }
            _ => {}
        }

        id
    }

    /// 扁平化 `Or` 树并识别「把同一标量按字节拆开再左移拼回」的字节重装模式（顺序 -> `base`，逆序 -> `Bswap(base)`）
    fn try_collapse_byte_reassembly(&mut self, root_or: NodeId, width: u8) -> Option<NodeId> {
        let num_bytes = (width / 8) as usize;
        let mut terms = Vec::with_capacity(num_bytes);
        let mut stack = vec![root_or];
        while let Some(cur) = stack.pop() {
            if let BvNode::BinOp {
                op: BvBinOp::Or,
                a,
                b,
                width: w,
            } = self.get(cur)
            {
                if *w == width {
                    stack.push(*b);
                    stack.push(*a);
                    continue;
                }
            }
            terms.push(cur);
            if terms.len() > num_bytes {
                return None;
            }
        }
        if terms.len() != num_bytes {
            return None;
        }

        // 解析每一项提取出的 `(base, src_byte_lane, dst_byte_lane)`
        let mut base_id: Option<NodeId> = None;
        let mut lane_map: Vec<Option<usize>> = vec![None; num_bytes];
        for term in terms {
            let (base, src_lane, dst_lane) = self.match_byte_lane_term(term, width)?;
            if src_lane >= num_bytes || dst_lane >= num_bytes || lane_map[dst_lane].is_some() {
                return None;
            }
            match base_id {
                None => base_id = Some(base),
                Some(b) if b != base => return None,
                Some(_) => {}
            }
            lane_map[dst_lane] = Some(src_lane);
        }
        let base = base_id?;
        if self.width(base) < width {
            return None;
        }
        let is_identity = (0..num_bytes).all(|i| lane_map[i] == Some(i));
        if is_identity {
            return Some(self.adapt_width(base, width, false));
        }
        let is_reverse = (0..num_bytes).all(|i| lane_map[i] == Some(num_bytes - 1 - i));
        if is_reverse {
            let adapted = self.adapt_width(base, width, false);
            return Some(self.unop(BvUnOp::Bswap, adapted, width));
        }
        None
    }

    /// 匹配单个字节重装项，返回 `(base, src_byte_lane, dst_byte_lane)`
    fn match_byte_lane_term(&self, id: NodeId, width: u8) -> Option<(NodeId, usize, usize)> {
        // 情况 A：`base & (0xff << (8*k))`（原位掩码，k >= 1；k == 0 即 `& 0xff` 留给情况 B 以便解开 `(x >> 24) & 0xff` 这类 BSWAP）
        if let BvNode::BinOp {
            op: BvBinOp::And,
            a,
            b,
            ..
        } = self.get(id)
        {
            if let Some(mask) = self.as_const(*b) {
                for k in 1..(usize::from(width) / 8) {
                    if mask == (0xFFu64 << (k * 8)) {
                        return Some((*a, k, k));
                    }
                }
            }
        }
        // 情况 B：`Shl(inner, 8*dst_lane)` 或直接 `dst_lane = 0` 的 `inner`
        let (inner, dst_lane) = match self.get(id) {
            BvNode::BinOp {
                op: BvBinOp::Shl,
                a,
                b,
                ..
            } => {
                let sh = self.as_const(*b)?;
                if !sh.is_multiple_of(8) || sh >= u64::from(width) {
                    return None;
                }
                (*a, (sh / 8) as usize)
            }
            _ => (id, 0usize),
        };
        let (base, src_lane) = self.extract_byte_lane_source(inner)?;
        Some((base, src_lane, dst_lane))
    }

    fn extract_byte_lane_source(&self, id: NodeId) -> Option<(NodeId, usize)> {
        match self.get(id) {
            BvNode::UnOp {
                op: BvUnOp::ZExt,
                x,
                ..
            } => self.extract_byte_lane_source(*x),
            BvNode::Extract { x, lsb, width: 8 } if lsb.is_multiple_of(8) => {
                Some((*x, (*lsb / 8) as usize))
            }
            BvNode::UnOp {
                op: BvUnOp::Trunc,
                x,
                width: 8,
            } => {
                if let BvNode::BinOp {
                    op: BvBinOp::Lshr,
                    a,
                    b,
                    ..
                } = self.get(*x)
                {
                    let sh = self.as_const(*b)?;
                    if sh.is_multiple_of(8) {
                        return Some((*a, (sh / 8) as usize));
                    }
                }
                Some((*x, 0))
            }
            BvNode::BinOp {
                op: BvBinOp::And,
                a,
                b,
                ..
            } if self.as_const(*b) == Some(0xFF) => {
                if let BvNode::BinOp {
                    op: BvBinOp::Lshr,
                    a: base,
                    b: sh_id,
                    ..
                } = self.get(*a)
                {
                    let sh = self.as_const(*sh_id)?;
                    if sh.is_multiple_of(8) {
                        return Some((*base, (sh / 8) as usize));
                    }
                }
                Some((*a, 0))
            }
            _ => None,
        }
    }

    /// 判断 `sup` 在位区间 `[lsb, lsb + len)` 上是否与 `sub` 恒等（支持穿透 Known-Bits 无关的 Or/Xor/And）。
    fn equiv_on_bit_range(
        &self,
        sub: NodeId,
        sup: NodeId,
        lsb: u8,
        len: u8,
        depth: u8,
        kb_cache: &mut HashMap<NodeId, KnownBits>,
    ) -> bool {
        if sub == sup {
            return true;
        }
        if depth == 0 || self.width(sub) != self.width(sup) {
            return false;
        }
        match self.get(sup) {
            BvNode::BinOp {
                op: BvBinOp::Or | BvBinOp::Xor,
                a,
                b,
                ..
            } => {
                (self.known_bits(*b, kb_cache).is_zero_in_range(lsb, len)
                    && self.equiv_on_bit_range(sub, *a, lsb, len, depth - 1, kb_cache))
                    || (self.known_bits(*a, kb_cache).is_zero_in_range(lsb, len)
                        && self.equiv_on_bit_range(sub, *b, lsb, len, depth - 1, kb_cache))
            }
            BvNode::BinOp {
                op: BvBinOp::And,
                a,
                b,
                ..
            } => {
                (self.known_bits(*b, kb_cache).is_one_in_range(lsb, len)
                    && self.equiv_on_bit_range(sub, *a, lsb, len, depth - 1, kb_cache))
                    || (self.known_bits(*a, kb_cache).is_one_in_range(lsb, len)
                        && self.equiv_on_bit_range(sub, *b, lsb, len, depth - 1, kb_cache))
            }
            _ => false,
        }
    }

    fn match_rotate(
        &self,
        rshift: &BvNode,
        lshift: &BvNode,
        width: u8,
        kb_cache: &mut HashMap<NodeId, KnownBits>,
    ) -> Option<(NodeId, u64)> {
        if let (
            BvNode::BinOp {
                op: BvBinOp::Lshr,
                a: x1,
                b: k1,
                ..
            },
            BvNode::BinOp {
                op: BvBinOp::Shl,
                a: x2,
                b: k2,
                ..
            },
        ) = (rshift, lshift)
        {
            if let (Some(rk), Some(lk)) = (self.as_const(*k1), self.as_const(*k2)) {
                let w = u64::from(width);
                if rk > 0 && lk > 0 && rk < w && lk < w && rk + lk == w {
                    if x1 == x2 {
                        return Some((*x1, rk));
                    }
                    // 若 Known-Bits 将 (x2 >> rk) 化简成了 (x1 >> rk)（x2 与 x1 在高 [rk, w) 位恒等），仍可还原 ROTR(x2, rk)
                    if self.equiv_on_bit_range(*x1, *x2, rk as u8, lk as u8, 4, kb_cache) {
                        return Some((*x2, rk));
                    }
                    // 对称情况：若 (x1 << lk) 化简成了 (x2 << lk)（x1 与 x2 在低 [0, rk) 位恒等），仍可还原 ROTR(x1, rk)
                    if self.equiv_on_bit_range(*x2, *x1, 0, rk as u8, 4, kb_cache) {
                        return Some((*x1, rk));
                    }
                }
            }
        }
        None
    }

    /// 匹配 `(~not_arg) & other` 或 `other & (~not_arg)`，返回 `(not_arg, other)`
    fn match_and_not(&self, id: NodeId) -> Option<(NodeId, NodeId)> {
        let BvNode::BinOp {
            op: BvBinOp::And,
            a,
            b,
            ..
        } = self.get(id)
        else {
            return None;
        };
        if let BvNode::UnOp {
            op: BvUnOp::Not, x, ..
        } = self.get(*a)
        {
            return Some((*x, *b));
        }
        if let BvNode::UnOp {
            op: BvUnOp::Not, x, ..
        } = self.get(*b)
        {
            return Some((*x, *a));
        }
        None
    }

    /// 统计从一组 `roots` 可达的节点并集数
    pub(super) fn count_reachable_many(&self, roots: &[NodeId]) -> usize {
        let mut vis = HashSet::new();
        for &r in roots {
            self.visit_reachable(r, &mut vis);
        }
        vis.len()
    }

    pub(super) fn visit_reachable(&self, id: NodeId, vis: &mut HashSet<NodeId>) {
        if !vis.insert(id) {
            return;
        }
        match self.get(id) {
            BvNode::Const { .. } | BvNode::SymReg { .. } | BvNode::SymMemByte { .. } => {}
            BvNode::UnOp { x, .. } | BvNode::Extract { x, .. } => self.visit_reachable(*x, vis),
            BvNode::BinOp { a, b, .. } => {
                self.visit_reachable(*a, vis);
                self.visit_reachable(*b, vis);
            }
            BvNode::TableLoad { idx, .. } => self.visit_reachable(*idx, vis),
            BvNode::AesOp {
                state_lo,
                state_hi,
                key_lo,
                key_hi,
                ..
            } => {
                self.visit_reachable(*state_lo, vis);
                self.visit_reachable(*state_hi, vis);
                if let Some(k) = key_lo {
                    self.visit_reachable(*k, vis);
                }
                if let Some(k) = key_hi {
                    self.visit_reachable(*k, vis);
                }
            }
            BvNode::Opaque { args, .. } => {
                for &a in args {
                    self.visit_reachable(a, vis);
                }
            }
        }
    }

    /// 用 Trace 中录制的具体样本值对 DAG 求值（用于 `verified` 逐 bit 自校验）
    pub(super) fn eval_sample(&self, root: NodeId) -> Option<u64> {
        let mut memo = HashMap::new();
        self.eval_sample_rec(root, &mut memo)
    }

    fn eval_sample_rec(&self, id: NodeId, memo: &mut HashMap<NodeId, Option<u64>>) -> Option<u64> {
        if let Some(&res) = memo.get(&id) {
            return res;
        }
        let res = match self.get(id) {
            BvNode::Const { val, .. } => Some(*val),
            BvNode::SymReg { sample, .. } => *sample,
            BvNode::SymMemByte { sample, .. } => sample.map(u64::from),
            BvNode::UnOp { op, x, width } => {
                let vx = self.eval_sample_rec(*x, memo)?;
                Some(eval_unop(*op, vx, self.width(*x), *width))
            }
            BvNode::BinOp { op, a, b, width } => {
                let va = self.eval_sample_rec(*a, memo)?;
                let vb = self.eval_sample_rec(*b, memo)?;
                eval_binop(*op, va, vb, *width)
            }
            BvNode::Extract { x, lsb, width } => {
                let vx = self.eval_sample_rec(*x, memo)?;
                let shifted = if *lsb >= 64 { 0 } else { vx >> *lsb };
                Some(shifted & width_mask(*width))
            }
            BvNode::TableLoad {
                table_id,
                idx,
                width,
                ..
            } => {
                let vidx = self.eval_sample_rec(*idx, memo)?;
                // 严禁回退到 sample_out 掩盖索引错误：必须在已观测表项中精确命中
                let v = self.tables[*table_id]
                    .observed_entries
                    .get(&vidx)
                    .copied()?;
                Some(v & width_mask(*width))
            }
            BvNode::AesOp {
                kind,
                state_lo,
                state_hi,
                key_lo,
                key_hi,
                hi_half,
            } => {
                let vslo = self.eval_sample_rec(*state_lo, memo)?;
                let vshi = self.eval_sample_rec(*state_hi, memo)?;
                let kv = match (key_lo, key_hi) {
                    (Some(kl), Some(kh)) => Some((
                        self.eval_sample_rec(*kl, memo)?,
                        self.eval_sample_rec(*kh, memo)?,
                    )),
                    _ => None,
                };
                let (rlo, rhi) = eval_aes_op_128(*kind, (vslo, vshi), kv);
                Some(if *hi_half { rhi } else { rlo })
            }
            // 含未建模 Opaque 指令时绝不可返回 Some(sample) 制造假阳性 verified == Some(true)
            BvNode::Opaque { .. } => None,
        };
        memo.insert(id, res);
        res
    }
}

fn eval_unop(op: BvUnOp, v: u64, from_w: u8, to_w: u8) -> u64 {
    let m = width_mask(to_w);
    match op {
        BvUnOp::Not => (!v) & m,
        BvUnOp::Neg => v.wrapping_neg() & m,
        BvUnOp::Bswap => match to_w {
            16 => u64::from((v as u16).swap_bytes()),
            32 => u64::from((v as u32).swap_bytes()),
            64 => v.swap_bytes(),
            _ => v & m,
        },
        BvUnOp::Rbit => match to_w {
            0 => 0,
            32 => u64::from((v as u32).reverse_bits()),
            64 => v.reverse_bits(),
            _ => (v.reverse_bits() >> (64 - to_w)) & m,
        },
        BvUnOp::Clz => match to_w {
            0 => 0,
            32 => u64::from((v as u32).leading_zeros()),
            64 => u64::from(v.leading_zeros()),
            _ => u64::from(
                ((v & m) << (64 - to_w))
                    .leading_zeros()
                    .min(u32::from(to_w)),
            ),
        },
        BvUnOp::ZExt | BvUnOp::Trunc => (v & width_mask(from_w)) & m,
        BvUnOp::SExt => sign_extend_u64(v, from_w, to_w),
    }
}

fn eval_binop(op: BvBinOp, a: u64, b: u64, width: u8) -> Option<u64> {
    let m = width_mask(width);
    let a = a & m;
    let b = b & m;
    let sh = (b as u32) % u32::from(width.max(1));
    let res = match op {
        BvBinOp::Add => a.wrapping_add(b) & m,
        BvBinOp::Sub => a.wrapping_sub(b) & m,
        BvBinOp::Mul => a.wrapping_mul(b) & m,
        BvBinOp::UMulh => ((u128::from(a) * u128::from(b)) >> 64) as u64 & m,
        BvBinOp::SMulh => {
            let sa = i128::from(a as i64);
            let sb = i128::from(b as i64);
            ((sa * sb) >> 64) as u64 & m
        }
        BvBinOp::UDiv => a.checked_div(b).unwrap_or(0) & m,
        BvBinOp::SDiv => {
            if width == 32 {
                let sa = a as u32 as i32;
                let sb = b as u32 as i32;
                if sb == 0 {
                    0
                } else {
                    (sa.wrapping_div(sb) as u32) as u64
                }
            } else {
                let sa = a as i64;
                let sb = b as i64;
                if sb == 0 {
                    0
                } else {
                    sa.wrapping_div(sb) as u64
                }
            }
        }
        BvBinOp::And => (a & b) & m,
        BvBinOp::Or => (a | b) & m,
        BvBinOp::Xor => (a ^ b) & m,
        BvBinOp::Shl => a.wrapping_shl(sh) & m,
        BvBinOp::Lshr => a.wrapping_shr(sh) & m,
        BvBinOp::Ashr => {
            if width == 32 {
                (((a as u32 as i32).wrapping_shr(sh)) as u32) as u64
            } else if width == 64 {
                ((a as i64).wrapping_shr(sh)) as u64
            } else {
                let s = sign_extend_u64(a, width, 64) as i64;
                (s.wrapping_shr(sh) as u64) & m
            }
        }
        BvBinOp::Ror => {
            if width == 32 {
                u64::from((a as u32).rotate_right(sh))
            } else if width == 64 {
                a.rotate_right(sh)
            } else if sh == 0 {
                a
            } else {
                ((a >> sh) | (a << (u32::from(width) - sh))) & m
            }
        }
    };
    Some(res)
}

// ── FIPS-197 AES-128 单轮原语求值（严格匹配 ARMv8-CE AESE/AESD/AESMC/AESIMC 语义） ──

pub(crate) const AES_SBOX: [u8; 256] = [
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
];

pub(crate) const AES_INV_SBOX: [u8; 256] = [
    0x52, 0x09, 0x6a, 0xd5, 0x30, 0x36, 0xa5, 0x38, 0xbf, 0x40, 0xa3, 0x9e, 0x81, 0xf3, 0xd7, 0xfb,
    0x7c, 0xe3, 0x39, 0x82, 0x9b, 0x2f, 0xff, 0x87, 0x34, 0x8e, 0x43, 0x44, 0xc4, 0xde, 0xe9, 0xcb,
    0x54, 0x7b, 0x94, 0x32, 0xa6, 0xc2, 0x23, 0x3d, 0xee, 0x4c, 0x95, 0x0b, 0x42, 0xfa, 0xc3, 0x4e,
    0x08, 0x2e, 0xa1, 0x66, 0x28, 0xd9, 0x24, 0xb2, 0x76, 0x5b, 0xa2, 0x49, 0x6d, 0x8b, 0xd1, 0x25,
    0x72, 0xf8, 0xf6, 0x64, 0x86, 0x68, 0x98, 0x16, 0xd4, 0xa4, 0x5c, 0xcc, 0x5d, 0x65, 0xb6, 0x92,
    0x6c, 0x70, 0x48, 0x50, 0xfd, 0xed, 0xb9, 0xda, 0x5e, 0x15, 0x46, 0x57, 0xa7, 0x8d, 0x9d, 0x84,
    0x90, 0xd8, 0xab, 0x00, 0x8c, 0xbc, 0xd3, 0x0a, 0xf7, 0xe4, 0x58, 0x05, 0xb8, 0xb3, 0x45, 0x06,
    0xd0, 0x2c, 0x1e, 0x8f, 0xca, 0x3f, 0x0f, 0x02, 0xc1, 0xaf, 0xbd, 0x03, 0x01, 0x13, 0x8a, 0x6b,
    0x3a, 0x91, 0x11, 0x41, 0x4f, 0x67, 0xdc, 0xea, 0x97, 0xf2, 0xcf, 0xce, 0xf0, 0xb4, 0xe6, 0x73,
    0x96, 0xac, 0x74, 0x22, 0xe7, 0xad, 0x35, 0x85, 0xe2, 0xf9, 0x37, 0xe8, 0x1c, 0x75, 0xdf, 0x6e,
    0x47, 0xf1, 0x1a, 0x71, 0x1d, 0x29, 0xc5, 0x89, 0x6f, 0xb7, 0x62, 0x0e, 0xaa, 0x18, 0xbe, 0x1b,
    0xfc, 0x56, 0x3e, 0x4b, 0xc6, 0xd2, 0x79, 0x20, 0x9a, 0xdb, 0xc0, 0xfe, 0x78, 0xcd, 0x5a, 0xf4,
    0x1f, 0xdd, 0xa8, 0x33, 0x88, 0x07, 0xc7, 0x31, 0xb1, 0x12, 0x10, 0x59, 0x27, 0x80, 0xec, 0x5f,
    0x60, 0x51, 0x7f, 0xa9, 0x19, 0xb5, 0x4a, 0x0d, 0x2d, 0xe5, 0x7a, 0x9f, 0x93, 0xc9, 0x9c, 0xef,
    0xa0, 0xe0, 0x3b, 0x4d, 0xae, 0x2a, 0xf5, 0xb0, 0xc8, 0xeb, 0xbb, 0x3c, 0x83, 0x53, 0x99, 0x61,
    0x17, 0x2b, 0x04, 0x7e, 0xba, 0x77, 0xd6, 0x26, 0xe1, 0x69, 0x14, 0x63, 0x55, 0x21, 0x0c, 0x7d,
];

#[inline]
fn aes_xtime(x: u8) -> u8 {
    (x << 1) ^ if (x & 0x80) != 0 { 0x1b } else { 0 }
}

#[inline]
fn aes_gmul(mut a: u8, mut b: u8) -> u8 {
    let mut p = 0u8;
    for _ in 0..8 {
        if (b & 1) != 0 {
            p ^= a;
        }
        a = aes_xtime(a);
        b >>= 1;
    }
    p
}

fn eval_aes_op_128(kind: AesOpKind, state: (u64, u64), key: Option<(u64, u64)>) -> (u64, u64) {
    let mut s = [0u8; 16];
    s[0..8].copy_from_slice(&state.0.to_le_bytes());
    s[8..16].copy_from_slice(&state.1.to_le_bytes());
    let mut out = [0u8; 16];
    match kind {
        AesOpKind::Aese => {
            if let Some((klo, khi)) = key {
                let mut k = [0u8; 16];
                k[0..8].copy_from_slice(&klo.to_le_bytes());
                k[8..16].copy_from_slice(&khi.to_le_bytes());
                for i in 0..16 {
                    s[i] ^= k[i];
                }
            }
            for c in 0..4 {
                for r in 0..4 {
                    out[c * 4 + r] = AES_SBOX[s[((c + r) % 4) * 4 + r] as usize];
                }
            }
        }
        AesOpKind::Aesd => {
            if let Some((klo, khi)) = key {
                let mut k = [0u8; 16];
                k[0..8].copy_from_slice(&klo.to_le_bytes());
                k[8..16].copy_from_slice(&khi.to_le_bytes());
                for i in 0..16 {
                    s[i] ^= k[i];
                }
            }
            for c in 0..4 {
                for r in 0..4 {
                    out[c * 4 + r] = AES_INV_SBOX[s[((c + 4 - r) % 4) * 4 + r] as usize];
                }
            }
        }
        AesOpKind::Aesmc => {
            for c in 0..4 {
                let b = [s[c * 4], s[c * 4 + 1], s[c * 4 + 2], s[c * 4 + 3]];
                out[c * 4] = aes_gmul(b[0], 2) ^ aes_gmul(b[1], 3) ^ b[2] ^ b[3];
                out[c * 4 + 1] = b[0] ^ aes_gmul(b[1], 2) ^ aes_gmul(b[2], 3) ^ b[3];
                out[c * 4 + 2] = b[0] ^ b[1] ^ aes_gmul(b[2], 2) ^ aes_gmul(b[3], 3);
                out[c * 4 + 3] = aes_gmul(b[0], 3) ^ b[1] ^ b[2] ^ aes_gmul(b[3], 2);
            }
        }
        AesOpKind::Aesimc => {
            for c in 0..4 {
                let b = [s[c * 4], s[c * 4 + 1], s[c * 4 + 2], s[c * 4 + 3]];
                out[c * 4] = aes_gmul(b[0], 0x0e)
                    ^ aes_gmul(b[1], 0x0b)
                    ^ aes_gmul(b[2], 0x0d)
                    ^ aes_gmul(b[3], 0x09);
                out[c * 4 + 1] = aes_gmul(b[0], 0x09)
                    ^ aes_gmul(b[1], 0x0e)
                    ^ aes_gmul(b[2], 0x0b)
                    ^ aes_gmul(b[3], 0x0d);
                out[c * 4 + 2] = aes_gmul(b[0], 0x0d)
                    ^ aes_gmul(b[1], 0x09)
                    ^ aes_gmul(b[2], 0x0e)
                    ^ aes_gmul(b[3], 0x0b);
                out[c * 4 + 3] = aes_gmul(b[0], 0x0b)
                    ^ aes_gmul(b[1], 0x0d)
                    ^ aes_gmul(b[2], 0x09)
                    ^ aes_gmul(b[3], 0x0e);
            }
        }
    }
    let lo = u64::from_le_bytes(out[0..8].try_into().unwrap());
    let hi = u64::from_le_bytes(out[8..16].try_into().unwrap());
    (lo, hi)
}
