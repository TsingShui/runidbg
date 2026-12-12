use std::collections::{HashMap, HashSet};

use bad64::{ArrSpec, Imm, Instruction, Operand, Reg, Shift};

use crate::tracer::reader::TraceReader;
use crate::tracer::record::{ExtKind, ExtRecord, HleTraceEvent};
use crate::tracer::taint::parse_reg_slot;

use super::bv_ir::{
    sign_extend_u64, width_mask, AesOpKind, BvArena, BvBinOp, BvNode, BvUnOp, NodeId,
};
use super::types::RodataSegment;

// ============================================================================
// 3. 单路径符号提升引擎（Trace + TaintSlice -> BvArena）
// ============================================================================

pub(super) struct SliceLifter<'a> {
    reader: &'a TraceReader,
    pub(super) arena: BvArena,
    /// 当前各寄存器槽位的符号表达式（0..32 为 GPR X0..SP，32..64 为向量寄存器 V0..V31 低 64 位）
    pub(super) sym_regs: [Option<NodeId>; 64],
    /// 向量寄存器 V0..V31 的高 64 位符号表达式（用于 128-bit NEON / ARMv8-CE AES 精确提升）
    pub(super) sym_vec_hi: [Option<NodeId>; 32],
    /// 当前各寄存器槽位的最新具体值（来自 `initial_regs` 与前向 `reg_deltas`）
    pub(super) concrete_regs: [Option<u64>; 64],
    /// 字节粒度符号内存（`addr -> 8-bit NodeId`）
    pub(super) sym_mem: HashMap<u64, NodeId>,
    /// 切片起始点处受污点的输入寄存器集合（从 `taint_backward` 溯源得出）
    origin_regs: HashSet<u8>,
    /// 切片起始点处受污点的输入内存地址集合
    pub(super) origin_mem_addrs: HashSet<u64>,
    /// 整个 Trace 中曾被写入过的内存字节集合（用于 `--fold-rodata` 区分只读 `.rodata`/字节码 与可写缓冲）
    pub(super) ever_written_mem: HashSet<u64>,
    /// 截至当前前向指令为止每个内存字节被覆写的版本号（0 表示尚未被写过；用于严格隔离写前/写后 `SymMemByte` 节点并保证回填时序正确）
    mem_write_epoch: HashMap<u64, u32>,
    /// 随前向仿真实时更新的字节级内存具体值镜像（融合 `MemRead` / `MemWrite` / HLE 合成写）
    pub(super) live_mem_bytes: HashMap<u64, u8>,
    /// 可选 ELF 只读段镜像（用于 `--fold-rodata` / 自校验回填）
    pub(super) rodata_segments: Vec<RodataSegment>,
    /// 用户显式钉死为符号输入的内存区间（优先级高于 `fold_rodata`）
    stop_mem_ranges: Vec<(u64, usize)>,
    fold_rodata: bool,
    track_sp: bool,
    entropy_counter: usize,
}

impl<'a> SliceLifter<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        reader: &'a TraceReader,
        origin_regs: HashSet<u8>,
        origin_mem_addrs: HashSet<u64>,
        stop_mem_ranges: Vec<(u64, usize)>,
        rodata_segments: Vec<RodataSegment>,
        fold_rodata: bool,
        initial_regs: &HashMap<u8, u64>,
        track_sp: bool,
    ) -> Self {
        let mut concrete_regs = [None; 64];
        for (&slot, &val) in initial_regs {
            if (slot as usize) < 64 {
                concrete_regs[slot as usize] = Some(val);
            }
        }
        Self {
            reader,
            arena: BvArena::default(),
            sym_regs: [None; 64],
            sym_vec_hi: [None; 32],
            concrete_regs,
            sym_mem: HashMap::new(),
            origin_regs,
            origin_mem_addrs,
            ever_written_mem: HashSet::new(),
            mem_write_epoch: HashMap::new(),
            live_mem_bytes: HashMap::new(),
            rodata_segments,
            stop_mem_ranges,
            fold_rodata,
            track_sp,
            entropy_counter: 0,
        }
    }

    #[inline]
    pub(super) fn is_written_so_far(&self, addr: u64) -> bool {
        self.mem_write_epoch.get(&addr).copied().unwrap_or(0) > 0
    }

    #[inline]
    pub(super) fn bump_write_epoch(&mut self, addr: u64) {
        let entry = self.mem_write_epoch.entry(addr).or_insert(0);
        *entry = entry.saturating_add(1);
    }

    pub(super) fn new_sym_mem_byte(&mut self, addr: u64, sample: Option<u8>) -> NodeId {
        let epoch = self.mem_write_epoch.get(&addr).copied().unwrap_or(0);
        self.arena.sym_mem_byte_epoch(addr, epoch, sample)
    }

    pub(super) fn lookup_rodata_byte(&self, addr: u64) -> Option<u8> {
        for seg in &self.rodata_segments {
            if addr >= seg.start {
                if let Ok(off) = usize::try_from(addr - seg.start) {
                    if off < seg.data.len() {
                        return Some(seg.data[off]);
                    }
                }
            }
        }
        None
    }

    fn is_stop_mem(&self, addr: u64) -> bool {
        self.stop_mem_ranges
            .iter()
            .any(|&(s, l)| addr >= s && addr < s.saturating_add(l as u64))
    }

    pub(super) fn alloc_entropy_sym(&mut self, op: &str, width: u8, sample: Option<u64>) -> NodeId {
        let idx = self.entropy_counter;
        self.entropy_counter += 1;
        let prefix = match op {
            "rand" | "random" | "lrand48" | "arc4random" | "getrandom" => "rand",
            "gettimeofday" | "clock_gettime" | "time" => "time",
            _ => "ext",
        };
        // 64..96 保留给向量高 64 位寄存器 arg_vN_hi，96..255 分配给外部熵源/时钟源 HLE 符号
        let pseudo_slot = (96 + (idx % 159)) as u8;
        self.arena.intern_node(BvNode::SymReg {
            reg_slot: pseudo_slot,
            name: format!("{prefix}_{idx}"),
            width,
            sample: sample.map(|v| v & width_mask(width)),
        })
    }

    pub(super) fn update_concrete_from_step(&mut self, idx: usize) {
        for (reg_id, val) in self.reader.reg_deltas_for(idx) {
            if (reg_id as usize) < 64 {
                self.concrete_regs[reg_id as usize] = Some(val);
            }
        }
    }

    fn reg_expr(&mut self, reg: Reg, req_width: u8) -> NodeId {
        let name = reg.name();
        if matches!(name, "xzr" | "wzr") {
            return self.arena.c(0, req_width);
        }
        let Some(slot) = parse_reg_slot(name) else {
            return self.arena.c(0, req_width);
        };
        if slot == 31 && !self.track_sp {
            let v = self.concrete_regs[31].unwrap_or(0);
            return self.arena.c(v, req_width);
        }
        if let Some(sym) = self.sym_regs[slot as usize] {
            return self.arena.adapt_width(sym, req_width, false);
        }
        if self.origin_regs.contains(&slot) {
            let sample = self.concrete_regs[slot as usize];
            // 统一以 64 位架构全宽建立初始符号寄存器，防止先读 W0 后读 X0 丢失高 32 位
            let node64 = self.arena.sym_reg(slot, 64, sample);
            self.sym_regs[slot as usize] = Some(node64);
            return self.arena.adapt_width(node64, req_width, false);
        }
        // 非污点寄存器 -> 代入精确具体值；若尚未观测到则退化为 64 位符号寄存器参数避免静默变 0
        if let Some(v) = self.concrete_regs[slot as usize] {
            self.arena.c(v, req_width)
        } else {
            let node64 = self.arena.sym_reg(slot, 64, None);
            self.sym_regs[slot as usize] = Some(node64);
            self.arena.adapt_width(node64, req_width, false)
        }
    }

    fn apply_shift_or_extend(&mut self, val: NodeId, shift: Shift, width: u8) -> NodeId {
        match shift {
            Shift::LSL(amt) => {
                if amt == 0 {
                    val
                } else {
                    let c = self.arena.c(u64::from(amt), width);
                    self.arena.binop(BvBinOp::Shl, val, c, width)
                }
            }
            Shift::LSR(amt) => {
                if amt == 0 {
                    val
                } else {
                    let c = self.arena.c(u64::from(amt), width);
                    self.arena.binop(BvBinOp::Lshr, val, c, width)
                }
            }
            Shift::ASR(amt) => {
                if amt == 0 {
                    val
                } else {
                    let c = self.arena.c(u64::from(amt), width);
                    self.arena.binop(BvBinOp::Ashr, val, c, width)
                }
            }
            Shift::ROR(amt) => {
                if amt == 0 {
                    val
                } else {
                    let c = self.arena.c(u64::from(amt), width);
                    self.arena.binop(BvBinOp::Ror, val, c, width)
                }
            }
            Shift::UXTB(amt) => {
                let t = self.arena.adapt_width(val, 8, false);
                let e = self.arena.adapt_width(t, width, false);
                self.apply_shift_or_extend(e, Shift::LSL(amt), width)
            }
            Shift::UXTH(amt) => {
                let t = self.arena.adapt_width(val, 16, false);
                let e = self.arena.adapt_width(t, width, false);
                self.apply_shift_or_extend(e, Shift::LSL(amt), width)
            }
            Shift::UXTW(amt) => {
                let t = self.arena.adapt_width(val, 32, false);
                let e = self.arena.adapt_width(t, width, false);
                self.apply_shift_or_extend(e, Shift::LSL(amt), width)
            }
            Shift::UXTX(amt) => self.apply_shift_or_extend(val, Shift::LSL(amt), width),
            Shift::SXTB(amt) => {
                let t = self.arena.adapt_width(val, 8, false);
                let e = self.arena.adapt_width(t, width, true);
                self.apply_shift_or_extend(e, Shift::LSL(amt), width)
            }
            Shift::SXTH(amt) => {
                let t = self.arena.adapt_width(val, 16, false);
                let e = self.arena.adapt_width(t, width, true);
                self.apply_shift_or_extend(e, Shift::LSL(amt), width)
            }
            Shift::SXTW(amt) => {
                let t = self.arena.adapt_width(val, 32, false);
                let e = self.arena.adapt_width(t, width, true);
                self.apply_shift_or_extend(e, Shift::LSL(amt), width)
            }
            Shift::SXTX(amt) => self.apply_shift_or_extend(val, Shift::LSL(amt), width),
            Shift::MSL(amt) => {
                let c = self.arena.c(u64::from(amt), width);
                let sh = self.arena.binop(BvBinOp::Shl, val, c, width);
                let ones = self.arena.c(width_mask(amt as u8), width);
                self.arena.binop(BvBinOp::Or, sh, ones, width)
            }
        }
    }

    fn operand_expr(&mut self, op: &Operand, width: u8) -> Option<NodeId> {
        match op {
            Operand::Reg { reg, .. } => Some(self.reg_expr(*reg, width)),
            Operand::ShiftReg { reg, shift } => {
                let base_w = (reg.size() * 8).clamp(32, 64) as u8;
                let v = self.reg_expr(*reg, base_w);
                let v = self.arena.adapt_width(v, width, false);
                Some(self.apply_shift_or_extend(v, *shift, width))
            }
            Operand::Imm32 { imm, shift } | Operand::Imm64 { imm, shift } => {
                let raw = imm_to_u64(*imm);
                let val = match shift {
                    Some(Shift::LSL(s)) => raw.wrapping_shl(*s),
                    _ => raw,
                };
                Some(self.arena.c(val, width))
            }
            Operand::Label(imm) => Some(self.arena.c(imm_to_u64(*imm), width)),
            _ => None,
        }
    }

    fn operand_imm_u64(op: &Operand) -> Option<u64> {
        match op {
            Operand::Imm32 { imm, shift } | Operand::Imm64 { imm, shift } => {
                let raw = imm_to_u64(*imm);
                Some(match shift {
                    Some(Shift::LSL(s)) => raw.wrapping_shl(*s),
                    _ => raw,
                })
            }
            Operand::Label(imm) => Some(imm_to_u64(*imm)),
            _ => None,
        }
    }

    fn set_reg(&mut self, reg: Reg, expr: NodeId) {
        if matches!(reg.name(), "xzr" | "wzr") {
            return;
        }
        let Some(slot) = parse_reg_slot(reg.name()) else {
            return;
        };
        if slot == 31 && !self.track_sp {
            return;
        }
        let reg_w = (reg.size() * 8).clamp(32, 64) as u8;
        let adapted = self.arena.adapt_width(expr, reg_w, false);
        // 写 Wd 自动零扩展到 64 位，但保留 32 位自然宽度便于后续 32 位运算保持干净
        self.sym_regs[slot as usize] = Some(adapted);
        // ARM64 语义：写标量 FP/SIMD 寄存器 (Dn/Sn/Hn/Bn) 自动清零 Vn 高 64 位
        if let Some(v_idx) = vec_slot_index(reg) {
            if reg.size() <= 8 {
                self.sym_vec_hi[v_idx] = Some(self.arena.c(0, 64));
            }
        }
    }

    fn store_sym_bytes(&mut self, addr: u64, expr: NodeId, byte_len: usize) {
        for i in 0..byte_len {
            let b = self.arena.extract(expr, (i * 8) as u8, 8);
            self.sym_mem.insert(addr.wrapping_add(i as u64), b);
        }
    }

    fn load_sym_bytes(&mut self, addr: u64, byte_len: usize, sample_val: Option<u64>) -> NodeId {
        self.load_sym_bytes_ex(addr, byte_len, sample_val, true)
    }

    pub(super) fn load_sym_bytes_ex(
        &mut self,
        addr: u64,
        byte_len: usize,
        sample_val: Option<u64>,
        honor_stop_mem: bool,
    ) -> NodeId {
        let mut bytes = Vec::with_capacity(byte_len);
        for i in 0..byte_len {
            let a = addr.wrapping_add(i as u64);
            let sb = sample_val
                .map(|v| ((v >> (i * 8)) & 0xFF) as u8)
                .or_else(|| self.live_mem_bytes.get(&a).copied())
                .or_else(|| {
                    (!self.ever_written_mem.contains(&a))
                        .then(|| self.lookup_rodata_byte(a))
                        .flatten()
                });
            if honor_stop_mem && self.is_stop_mem(a) {
                // --stop-mem 钉死的内存边界优先于窗口内历史写入/HLE 填充，直接作为符号输入
                let node = self.new_sym_mem_byte(a, sb);
                self.sym_mem.insert(a, node);
                bytes.push(node);
            } else if let Some(&existing) = self.sym_mem.get(&a) {
                // 若先前由 HLE memcpy 或缺失样本的加载遗留了 SymMemByte(sample=None)，立即按最新具体读值/rodata 回填或折叠
                if let BvNode::SymMemByte {
                    addr: orig_a,
                    epoch: orig_epoch,
                    sample: existing_s,
                } = *self.arena.get(existing)
                {
                    let eff_b = existing_s.or(sb).or_else(|| {
                        (orig_epoch == 0 && !self.ever_written_mem.contains(&orig_a))
                            .then(|| self.lookup_rodata_byte(orig_a))
                            .flatten()
                    });
                    if existing_s.is_none() {
                        if let Some(bval) = eff_b {
                            self.arena.backfill_sym_mem_sample(existing, bval);
                        }
                    }
                    if self.fold_rodata
                        && orig_epoch == 0
                        && !self.ever_written_mem.contains(&orig_a)
                        && !self.is_stop_mem(orig_a)
                    {
                        if let Some(bval) = eff_b {
                            let cnode = self.arena.c(u64::from(bval), 8);
                            self.sym_mem.insert(a, cnode);
                            bytes.push(cnode);
                            continue;
                        }
                    }
                }
                bytes.push(existing);
            } else if self.fold_rodata
                && !self.ever_written_mem.contains(&a)
                && !self.is_stop_mem(a)
            {
                if let Some(bval) = sb {
                    // --fold-rodata：Trace 中从未被写入过的只读内存（.rodata / VM 字节码）直接折叠为常量！
                    bytes.push(self.arena.c(u64::from(bval), 8));
                } else {
                    let node = self.new_sym_mem_byte(a, None);
                    self.sym_mem.insert(a, node);
                    bytes.push(node);
                }
            } else if self.origin_mem_addrs.contains(&a) {
                let node = self.new_sym_mem_byte(a, sb);
                self.sym_mem.insert(a, node);
                bytes.push(node);
            } else if let Some(bval) = sb {
                bytes.push(self.arena.c(u64::from(bval), 8));
            } else {
                let node = self.new_sym_mem_byte(a, None);
                self.sym_mem.insert(a, node);
                bytes.push(node);
            }
        }
        self.arena.concat_le_bytes(&bytes)
    }

    pub(super) fn apply_single_hle_event(
        &mut self,
        ev: &HleTraceEvent,
        synth_writes: &[ExtRecord],
    ) {
        match ev.op {
            "memcpy" | "memmove" | "realloc_copy" => {
                let len = ev.len.min(64 * 1024);
                // HLE 合成写载荷直接携带了 memcpy 从 src（含 .rodata）拷入 dst 的精确具体字节
                let mut synth_by_dst: HashMap<u64, u8> = HashMap::new();
                for hw in synth_writes {
                    let sz = (hw.size_or_reg as usize).clamp(1, 8);
                    let bytes = hw.value.to_le_bytes();
                    for (b, &byte) in bytes[..sz].iter().enumerate() {
                        synth_by_dst.insert(hw.addr.wrapping_add(b as u64), byte);
                    }
                }
                let snapshot: Vec<(u64, Option<NodeId>)> = (0..len)
                    .map(|i| {
                        let s = ev.src.wrapping_add(i);
                        let d = ev.dst.wrapping_add(i);
                        let concrete_b = synth_by_dst
                            .get(&d)
                            .copied()
                            .or_else(|| self.live_mem_bytes.get(&s).copied())
                            .or_else(|| {
                                (!self.ever_written_mem.contains(&s))
                                    .then(|| self.lookup_rodata_byte(s))
                                    .flatten()
                            });
                        let sym = if self.is_stop_mem(s) {
                            Some(self.new_sym_mem_byte(s, concrete_b))
                        } else if let Some(&existing) = self.sym_mem.get(&s) {
                            if let BvNode::SymMemByte {
                                addr: orig_a,
                                epoch: orig_epoch,
                                sample: existing_s,
                            } = *self.arena.get(existing)
                            {
                                let eff_b = existing_s.or(concrete_b).or_else(|| {
                                    (orig_epoch == 0 && !self.ever_written_mem.contains(&orig_a))
                                        .then(|| self.lookup_rodata_byte(orig_a))
                                        .flatten()
                                });
                                if existing_s.is_none() {
                                    if let Some(bval) = eff_b {
                                        self.arena.backfill_sym_mem_sample(existing, bval);
                                    }
                                }
                                if self.fold_rodata
                                    && orig_epoch == 0
                                    && !self.ever_written_mem.contains(&orig_a)
                                    && !self.is_stop_mem(orig_a)
                                {
                                    if let Some(bval) = eff_b {
                                        Some(self.arena.c(u64::from(bval), 8))
                                    } else {
                                        Some(existing)
                                    }
                                } else {
                                    Some(existing)
                                }
                            } else {
                                Some(existing)
                            }
                        } else if self.fold_rodata
                            && !self.ever_written_mem.contains(&s)
                            && !self.is_stop_mem(s)
                        {
                            if let Some(bval) = concrete_b {
                                Some(self.arena.c(u64::from(bval), 8))
                            } else {
                                self.origin_mem_addrs
                                    .contains(&s)
                                    .then(|| self.new_sym_mem_byte(s, None))
                            }
                        } else {
                            self.origin_mem_addrs
                                .contains(&s)
                                .then(|| self.new_sym_mem_byte(s, concrete_b))
                        };
                        (d, sym)
                    })
                    .collect();
                for (d, sym) in snapshot {
                    if let Some(n) = sym {
                        self.sym_mem.insert(d, n);
                    } else {
                        self.sym_mem.remove(&d);
                    }
                }
            }
            "memset" | "bzero" | "calloc_zero" => {
                let len = ev.len.min(64 * 1024);
                let fill = self.arena.c(ev.src & 0xFF, 8);
                for i in 0..len {
                    self.sym_mem.insert(ev.dst.wrapping_add(i), fill);
                }
            }
            _ => {}
        }
    }

    /// 提升切片中的单条 ARM64 指令
    pub(super) fn lift_insn(
        &mut self,
        idx: usize,
        insn: &Instruction,
        mem_events: &[ExtRecord],
        post_deltas: &[(u8, u64)],
    ) {
        let mnem = insn.op().to_string().to_ascii_lowercase();
        let ops = insn.operands();
        if ops.is_empty() {
            return;
        }

        // 1. 存储类指令（STR / STUR / STRB / STRH / STP / STNP / ST1）
        if matches!(
            mnem.as_str(),
            "str" | "stur" | "strb" | "sturb" | "strh" | "sturh" | "stlr" | "stlrb" | "stlrh"
        ) {
            let Some(Operand::Reg { reg: rt, .. }) = ops.first() else {
                return;
            };
            let mut writes: Vec<&ExtRecord> = mem_events
                .iter()
                .filter(|e| e.kind == ExtKind::MemWrite as u8)
                .collect();
            if writes.is_empty() {
                return;
            }
            writes.sort_by_key(|e| e.addr);
            self.clear_mem_writeback_base(ops.get(1));
            let total_w: usize = writes.iter().map(|e| e.size_or_reg as usize).sum();
            if rt.size() == 16 || total_w == 16 {
                let base_addr = writes[0].addr;
                let (lo, hi) = self.vec_read_pair(*rt);
                self.store_sym_bytes(base_addr, lo, 8);
                self.store_sym_bytes(base_addr.wrapping_add(8), hi, 8);
                return;
            }
            let sz = total_w.clamp(1, 8);
            let expr = self.reg_expr(*rt, (sz * 8) as u8);
            self.store_sym_bytes(writes[0].addr, expr, sz);
            return;
        }
        if matches!(mnem.as_str(), "stp" | "stnp") {
            let mut writes: Vec<&ExtRecord> = mem_events
                .iter()
                .filter(|e| e.kind == ExtKind::MemWrite as u8)
                .collect();
            writes.sort_by_key(|e| e.addr);
            self.clear_mem_writeback_base(ops.get(2));
            let is_q_pair =
                matches!(ops.first(), Some(Operand::Reg { reg, .. }) if reg.size() == 16);
            if is_q_pair {
                if let Some(first_w) = writes.first() {
                    let base = first_w.addr;
                    for slot_i in 0..2 {
                        if let Some(Operand::Reg { reg: rt, .. }) = ops.get(slot_i) {
                            let (lo, hi) = self.vec_read_pair(*rt);
                            let off = (slot_i as u64) * 16;
                            self.store_sym_bytes(base.wrapping_add(off), lo, 8);
                            self.store_sym_bytes(base.wrapping_add(off + 8), hi, 8);
                        }
                    }
                }
                return;
            }
            if let Some(first_w) = writes.first() {
                let base = first_w.addr;
                for slot_i in 0..2 {
                    if let Some(Operand::Reg { reg: rt, .. }) = ops.get(slot_i) {
                        let sz = rt.size().clamp(4, 8);
                        let expr = self.reg_expr(*rt, (sz * 8) as u8);
                        self.store_sym_bytes(base.wrapping_add((slot_i * sz) as u64), expr, sz);
                    }
                }
            }
            return;
        }
        if mnem == "st1" {
            let mut writes: Vec<&ExtRecord> = mem_events
                .iter()
                .filter(|e| e.kind == ExtKind::MemWrite as u8)
                .collect();
            writes.sort_by_key(|e| e.addr);
            self.clear_mem_writeback_base(ops.get(1));
            if let (Some(first_w), Some(Operand::MultiReg { regs, arrspec })) =
                (writes.first(), ops.first())
            {
                let (total_bytes, elem_bytes, lane_opt) = vec_arr_info_opt(*arrspec, 16);
                let mut cur_addr = first_w.addr;
                if let Some(lane) = lane_opt {
                    if elem_bytes > 0 && elem_bytes <= 8 {
                        for r in regs.iter().flatten() {
                            let need_total = if (lane + 1) * elem_bytes > 8 { 16 } else { 8 };
                            let lanes = self.vec_read_lanes(*r, need_total, elem_bytes);
                            if let Some(&lv) = lanes.get(lane) {
                                self.store_sym_bytes(cur_addr, lv, elem_bytes);
                            }
                            cur_addr = cur_addr.wrapping_add(elem_bytes as u64);
                        }
                    }
                } else {
                    for r in regs.iter().flatten() {
                        let lo = self.vec_read_lo(*r);
                        self.store_sym_bytes(cur_addr, lo, 8);
                        if total_bytes >= 16 {
                            let hi = self.vec_read_hi(*r);
                            self.store_sym_bytes(cur_addr.wrapping_add(8), hi, 8);
                        }
                        cur_addr = cur_addr.wrapping_add(total_bytes as u64);
                    }
                }
            }
            return;
        }

        // 2. 加载类指令（LDR / LDUR / LDRB / LDRH / LDRSB / LDRSH / LDRSW / LDP / LDNP / LD1）
        if matches!(
            mnem.as_str(),
            "ldr"
                | "ldur"
                | "ldrb"
                | "ldurb"
                | "ldrh"
                | "ldurh"
                | "ldrsb"
                | "ldursb"
                | "ldrsh"
                | "ldursh"
                | "ldrsw"
                | "ldursw"
                | "ldar"
                | "ldarb"
                | "ldarh"
        ) {
            let Some(Operand::Reg { reg: rt, .. }) = ops.first() else {
                return;
            };
            let mut reads: Vec<&ExtRecord> = mem_events
                .iter()
                .filter(|e| e.kind == ExtKind::MemRead as u8)
                .collect();
            if reads.is_empty() {
                return;
            }
            reads.sort_by_key(|e| e.addr);
            self.clear_mem_writeback_base(ops.get(1));
            let total_r: usize = reads.iter().map(|e| e.size_or_reg as usize).sum();
            if rt.size() == 16 || total_r == 16 {
                let base_addr = reads[0].addr;
                let (lo_s, hi_s) = sample_16b_from_reads(&reads, base_addr);
                let lo = self.load_sym_bytes(base_addr, 8, lo_s);
                let hi = self.load_sym_bytes(base_addr.wrapping_add(8), 8, hi_s);
                self.vec_write_pair(*rt, lo, hi);
                return;
            }
            let base_addr = reads[0].addr;
            let elem_bytes = total_r.clamp(1, 8);
            let sample_val = sample_bytes_from_reads(&reads, base_addr, elem_bytes);
            let reg_w = (rt.size() * 8).clamp(32, 64) as u8;
            let is_signed = matches!(
                mnem.as_str(),
                "ldrsb" | "ldursb" | "ldrsh" | "ldursh" | "ldrsw" | "ldursw"
            );

            // 检查是否是 S-Box / 常量查找表访问（索引寄存器受污点影响，且表地址非污点）
            if let Some(sv) = sample_val {
                if let Some(table_node) = self.try_lift_table_load(
                    ops.get(1),
                    base_addr,
                    elem_bytes as u8,
                    sv,
                    reg_w,
                    is_signed,
                ) {
                    self.set_reg(*rt, table_node);
                    return;
                }
            }

            let loaded = self.load_sym_bytes(base_addr, elem_bytes, sample_val);
            let final_expr = self.arena.adapt_width(loaded, reg_w, is_signed);
            self.set_reg(*rt, final_expr);
            return;
        }
        if matches!(mnem.as_str(), "ldp" | "ldnp" | "ldpsw") {
            let mut reads: Vec<&ExtRecord> = mem_events
                .iter()
                .filter(|e| e.kind == ExtKind::MemRead as u8)
                .collect();
            reads.sort_by_key(|e| e.addr);
            self.clear_mem_writeback_base(ops.get(2));
            let is_q_pair =
                matches!(ops.first(), Some(Operand::Reg { reg, .. }) if reg.size() == 16);
            if is_q_pair {
                if let Some(first_r) = reads.first() {
                    let base = first_r.addr;
                    for slot_i in 0..2 {
                        if let Some(Operand::Reg { reg: rt, .. }) = ops.get(slot_i) {
                            let off = (slot_i as u64) * 16;
                            let addr_q = base.wrapping_add(off);
                            let (lo_s, hi_s) = sample_16b_from_reads(&reads, addr_q);
                            let lo = self.load_sym_bytes(addr_q, 8, lo_s);
                            let hi = self.load_sym_bytes(addr_q.wrapping_add(8), 8, hi_s);
                            self.vec_write_pair(*rt, lo, hi);
                        }
                    }
                }
                return;
            }
            let is_signed = mnem == "ldpsw";
            if let Some(first_r) = reads.first() {
                let base = first_r.addr;
                for slot_i in 0..2 {
                    if let Some(Operand::Reg { reg: rt, .. }) = ops.get(slot_i) {
                        let elem_bytes = if is_signed { 4 } else { rt.size().clamp(4, 8) };
                        let addr_i = base.wrapping_add((slot_i * elem_bytes) as u64);
                        let sample_val = sample_bytes_from_reads(&reads, addr_i, elem_bytes);
                        let reg_w = (rt.size() * 8).clamp(32, 64) as u8;
                        let loaded = self.load_sym_bytes(addr_i, elem_bytes, sample_val);
                        let final_expr = self.arena.adapt_width(loaded, reg_w, is_signed);
                        self.set_reg(*rt, final_expr);
                    }
                }
            }
            return;
        }
        if mnem == "ld1" {
            let mut reads: Vec<&ExtRecord> = mem_events
                .iter()
                .filter(|e| e.kind == ExtKind::MemRead as u8)
                .collect();
            reads.sort_by_key(|e| e.addr);
            self.clear_mem_writeback_base(ops.get(1));
            if let (Some(first_r), Some(Operand::MultiReg { regs, arrspec })) =
                (reads.first(), ops.first())
            {
                let (total_bytes, elem_bytes, lane_opt) = vec_arr_info_opt(*arrspec, 16);
                let mut cur_addr = first_r.addr;
                if let Some(lane) = lane_opt {
                    if elem_bytes > 0 && elem_bytes <= 8 {
                        for r in regs.iter().flatten() {
                            let sample_val = sample_bytes_from_reads(&reads, cur_addr, elem_bytes);
                            let loaded = self.load_sym_bytes(cur_addr, elem_bytes, sample_val);
                            let mut lanes = self.vec_read_lanes(*r, 16, elem_bytes);
                            if lane < lanes.len() {
                                lanes[lane] =
                                    self.arena
                                        .adapt_width(loaded, (elem_bytes * 8) as u8, false);
                                self.vec_write_lanes(*r, &lanes, elem_bytes);
                            }
                            cur_addr = cur_addr.wrapping_add(elem_bytes as u64);
                        }
                    }
                } else {
                    for r in regs.iter().flatten() {
                        let (lo_s, hi_s) = sample_16b_from_reads(&reads, cur_addr);
                        let lo = self.load_sym_bytes(cur_addr, 8, lo_s);
                        let hi = if total_bytes >= 16 {
                            self.load_sym_bytes(cur_addr.wrapping_add(8), 8, hi_s)
                        } else {
                            self.arena.c(0, 64)
                        };
                        self.vec_write_pair(*r, lo, hi);
                        cur_addr = cur_addr.wrapping_add(total_bytes as u64);
                    }
                }
            }
            return;
        }

        // 未建模的多寄存器向量访存（LD1R/LD2..4/ST2..4）：不可静默 no-op 泄漏旧符号状态
        if let Some(Operand::MultiReg { regs, .. }) = ops.first() {
            self.clear_mem_writeback_base(ops.get(1));
            if mnem.starts_with("st") {
                for ev in mem_events {
                    if ev.kind == ExtKind::MemWrite as u8 {
                        let sz = (ev.size_or_reg as usize).clamp(1, 16);
                        for b in 0..sz {
                            self.sym_mem.remove(&ev.addr.wrapping_add(b as u64));
                        }
                    }
                }
            } else {
                let opq = self.arena.intern_node(BvNode::Opaque {
                    asm: format!("#{idx}: {insn}"),
                    args: Vec::new(),
                    width: 64,
                    sample: None,
                });
                for r in regs.iter().flatten() {
                    self.vec_write_pair(*r, opq, opq);
                }
            }
            return;
        }

        // 2.5 NEON / SIMD 向量与 ARMv8-CE AES 硬件指令（64-bit / 128-bit 通道精确提升）
        if self.try_lift_neon_insn(&mnem, ops) {
            return;
        }

        // 未建模但产生了内存写的指令（如原子指令 STXR/STLXR/CAS/SWP/LDADD 或 STTR）：
        // 必须清除被写地址上的旧符号内存，防止后续读取沿用过期 SymMemByte 并通过 Priority 2 误回填出伪 verify=PASS
        for ev in mem_events {
            if ev.kind == ExtKind::MemWrite as u8 {
                let sz = (ev.size_or_reg as usize).clamp(1, 16);
                for b in 0..sz {
                    self.sym_mem.remove(&ev.addr.wrapping_add(b as u64));
                }
            }
        }

        // 3. 通用数据处理指令（op[0] 为目的寄存器 Rd）
        let Some(Operand::Reg { reg: rd, .. }) = ops.first() else {
            return;
        };
        let dst_w = (rd.size() * 8).clamp(32, 64) as u8;
        let dst_slot = parse_reg_slot(rd.name());
        let post_val = dst_slot.and_then(|s| {
            post_deltas
                .iter()
                .find(|&&(id, _)| id == s)
                .map(|&(_, v)| v)
                .or(self.concrete_regs[s as usize])
        });

        // 凡涉及向量/浮点寄存器且未被 try_lift_neon_insn 建模的指令（如 mul/neg/rbit/clz/umull 向量版），
        // 绝不可落入标量 GPR lift_data_insn 造成按 64-bit 标量误提升或泄漏旧 sym_vec_hi！
        let touches_vec = ops
            .iter()
            .any(|o| matches!(o, Operand::Reg { reg, .. } if vec_slot_index(*reg).is_some()));
        let lifted = if touches_vec {
            None
        } else {
            self.lift_data_insn(&mnem, ops, *rd, dst_w, post_val)
        };

        let final_node = lifted.unwrap_or_else(|| {
            let mut args = Vec::new();
            for o in ops.iter().skip(1) {
                if let Some(e) = self.operand_expr(o, dst_w) {
                    args.push(e);
                }
            }
            self.arena.intern_node(BvNode::Opaque {
                asm: format!("#{idx}: {insn}"),
                args,
                width: dst_w,
                sample: post_val.map(|v| v & width_mask(dst_w)),
            })
        });
        self.set_reg(*rd, final_node);
        if let Some(v_idx) = vec_slot_index(*rd) {
            // 若是未建模的向量指令落入 Opaque，高 64 位同步标记为 Opaque 防止残留旧符号或误清零
            if matches!(self.arena.get(final_node), BvNode::Opaque { .. }) {
                self.sym_vec_hi[v_idx] = Some(final_node);
            }
        }
    }

    fn clear_mem_writeback_base(&mut self, mem_op: Option<&Operand>) {
        let base_reg = match mem_op {
            Some(Operand::MemPreIdx { reg, .. } | Operand::MemPostIdxImm { reg, .. }) => Some(*reg),
            Some(Operand::MemPostIdxReg(regs)) => Some(regs[0]),
            _ => None,
        };
        if let Some(r) = base_reg {
            if let Some(slot) = parse_reg_slot(r.name()) {
                if (slot as usize) < 64 {
                    self.sym_regs[slot as usize] = None;
                }
            }
        }
    }

    fn vec_read_lo(&mut self, reg: Reg) -> NodeId {
        let Some(v_idx) = vec_slot_index(reg) else {
            return self.arena.c(0, 64);
        };
        let slot = (32 + v_idx) as u8;
        if let Some(sym) = self.sym_regs[slot as usize] {
            return self.arena.adapt_width(sym, 64, false);
        }
        if self.origin_regs.contains(&slot) {
            let sample = self.concrete_regs[slot as usize];
            let n = self.arena.sym_reg(slot, 64, sample);
            self.sym_regs[slot as usize] = Some(n);
            return n;
        }
        if let Some(v) = self.concrete_regs[slot as usize] {
            self.arena.c(v, 64)
        } else {
            let n = self.arena.sym_reg(slot, 64, None);
            self.sym_regs[slot as usize] = Some(n);
            n
        }
    }

    fn vec_read_hi(&mut self, reg: Reg) -> NodeId {
        let Some(v_idx) = vec_slot_index(reg) else {
            return self.arena.c(0, 64);
        };
        if let Some(sym) = self.sym_vec_hi[v_idx] {
            return self.arena.adapt_width(sym, 64, false);
        }
        // 64..96 专用于向量高 64 位寄存器 arg_vN_hi（避免与 HLE 熵源 96..255 冲突）
        let pseudo_hi = (64 + v_idx) as u8;
        let n = self.arena.intern_node(BvNode::SymReg {
            reg_slot: pseudo_hi,
            name: format!("arg_v{v_idx}_hi"),
            width: 64,
            sample: None,
        });
        self.sym_vec_hi[v_idx] = Some(n);
        n
    }

    fn vec_read_pair(&mut self, reg: Reg) -> (NodeId, NodeId) {
        (self.vec_read_lo(reg), self.vec_read_hi(reg))
    }

    fn vec_write_pair(&mut self, reg: Reg, lo: NodeId, hi: NodeId) {
        let Some(v_idx) = vec_slot_index(reg) else {
            return;
        };
        let slot = 32 + v_idx;
        self.sym_regs[slot] = Some(self.arena.adapt_width(lo, 64, false));
        self.sym_vec_hi[v_idx] = Some(self.arena.adapt_width(hi, 64, false));
    }

    fn vec_read_lanes(&mut self, reg: Reg, total_bytes: usize, elem_bytes: usize) -> Vec<NodeId> {
        if elem_bytes == 0 || elem_bytes > 8 || total_bytes == 0 {
            return Vec::new();
        }
        let lo = self.vec_read_lo(reg);
        let hi = if total_bytes > 8 {
            Some(self.vec_read_hi(reg))
        } else {
            None
        };
        let elem_bits = (elem_bytes * 8) as u8;
        let count = total_bytes / elem_bytes;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let bit_off = i * elem_bytes * 8;
            let src = if bit_off < 64 { lo } else { hi.unwrap_or(lo) };
            let local_lsb = (bit_off % 64) as u8;
            let lane = if elem_bits == 64 {
                src
            } else {
                self.arena.extract(src, local_lsb, elem_bits)
            };
            out.push(lane);
        }
        out
    }

    fn vec_write_lanes(&mut self, reg: Reg, lanes: &[NodeId], elem_bytes: usize) {
        if elem_bytes == 0 || elem_bytes > 8 {
            return;
        }
        let elem_bits = (elem_bytes * 8) as u8;
        let lanes_per_half = 8 / elem_bytes;
        let build_half = |arena: &mut BvArena, slice: &[NodeId]| -> NodeId {
            if slice.is_empty() {
                return arena.c(0, 64);
            }
            if elem_bytes == 8 {
                return arena.adapt_width(slice[0], 64, false);
            }
            let mut acc = arena.adapt_width(slice[0], 64, false);
            for (i, &ln) in slice.iter().enumerate().skip(1) {
                let z = arena.adapt_width(ln, 64, false);
                let sh = arena.c((i * usize::from(elem_bits)) as u64, 64);
                let shifted = arena.binop(BvBinOp::Shl, z, sh, 64);
                acc = arena.binop(BvBinOp::Or, acc, shifted, 64);
            }
            acc
        };
        let lo_end = lanes.len().min(lanes_per_half);
        let lo = build_half(&mut self.arena, &lanes[..lo_end]);
        let hi = if lanes.len() > lanes_per_half {
            build_half(
                &mut self.arena,
                &lanes[lanes_per_half..lanes.len().min(lanes_per_half * 2)],
            )
        } else {
            self.arena.c(0, 64)
        };
        self.vec_write_pair(reg, lo, hi);
    }

    /// 尝试以 64/128-bit NEON 通道或 ARMv8-CE AES 原语提升向量指令；命中返回 `true`
    fn try_lift_neon_insn(&mut self, mnem: &str, ops: &[Operand]) -> bool {
        let Some(Operand::Reg {
            reg: rd,
            arrspec: rd_arr,
        }) = ops.first()
        else {
            return false;
        };
        let dst_is_vec = vec_slot_index(*rd).is_some();
        let src_is_vec = ops.get(1).is_some_and(
            |o| matches!(o, Operand::Reg { reg, .. } if vec_slot_index(*reg).is_some()),
        );

        if !dst_is_vec && !src_is_vec {
            return false;
        }

        // 1. 标量 <-> 向量桥接指令（UMOV / SMOV / bad64 别名的 MOV Xd/Wd, Vn.<T>[lane] / FMOV / INS / DUP）
        let is_umov_alias = mnem == "mov"
            && !dst_is_vec
            && src_is_vec
            && matches!(ops.get(1), Some(Operand::Reg { arrspec: Some(a), .. }) if arr_lane(*a).is_some());
        if matches!(mnem, "umov" | "smov") || is_umov_alias {
            if let Some(Operand::Reg {
                reg: rn,
                arrspec: Some(arr),
            }) = ops.get(1)
            {
                let (_, elem_b, lane_opt) = vec_arr_info_opt(Some(*arr), 16);
                let lane = lane_opt.unwrap_or(0);
                if elem_b == 0 || elem_b > 8 {
                    return false;
                }
                let need_total = if (lane + 1) * elem_b > 8 { 16 } else { 8 };
                let lanes = self.vec_read_lanes(*rn, need_total, elem_b);
                if let Some(&ln) = lanes.get(lane) {
                    let dst_w = (rd.size() * 8).clamp(32, 64) as u8;
                    let expr = self.arena.adapt_width(ln, dst_w, mnem == "smov");
                    self.set_reg(*rd, expr);
                    return true;
                }
            }
            return false;
        }
        if mnem == "fmov" {
            if let Some(Operand::Reg {
                reg: rn,
                arrspec: src_arr,
            }) = ops.get(1)
            {
                // 高 64 位专用传输：`fmov x4, v28.d[1]` 与 `fmov v28.d[1], x4`
                if !dst_is_vec && src_is_vec && src_arr.and_then(arr_lane) == Some(1) {
                    let hi = self.vec_read_hi(*rn);
                    let dst_w = (rd.size() * 8).clamp(32, 64) as u8;
                    let expr = self.arena.adapt_width(hi, dst_w, false);
                    self.set_reg(*rd, expr);
                    return true;
                }
                if dst_is_vec && !src_is_vec && rd_arr.and_then(arr_lane) == Some(1) {
                    let lo = self.vec_read_lo(*rd);
                    let hi = self.reg_expr(*rn, 64);
                    self.vec_write_pair(*rd, lo, hi);
                    return true;
                }
                if dst_is_vec && !src_is_vec {
                    let exact_w = (rd.size().min(8) * 8).max(8) as u8;
                    let src = self.reg_expr(*rn, exact_w);
                    let lo = self.arena.adapt_width(src, 64, false);
                    let zero = self.arena.c(0, 64);
                    self.vec_write_pair(*rd, lo, zero);
                    return true;
                } else if !dst_is_vec && src_is_vec {
                    let lo = self.vec_read_lo(*rn);
                    let src_w = (rn.size().min(8) * 8).max(8) as u8;
                    let masked = self.arena.adapt_width(lo, src_w, false);
                    let dst_w = (rd.size() * 8).clamp(32, 64) as u8;
                    let expr = self.arena.adapt_width(masked, dst_w, false);
                    self.set_reg(*rd, expr);
                    return true;
                } else if dst_is_vec && src_is_vec {
                    let lo = self.vec_read_lo(*rn);
                    let exact_w = (rd.size().min(rn.size()).min(8) * 8).max(8) as u8;
                    let trunc = self.arena.adapt_width(lo, exact_w, false);
                    let zext = self.arena.adapt_width(trunc, 64, false);
                    let zero = self.arena.c(0, 64);
                    self.vec_write_pair(*rd, zext, zero);
                    return true;
                }
            }
            return false;
        }
        if mnem == "ins" || (mnem == "mov" && dst_is_vec && rd_arr.and_then(arr_lane).is_some()) {
            let (_, elem_b, lane_opt) = vec_arr_info_opt(*rd_arr, 16);
            if elem_b == 0 || elem_b > 8 {
                return false;
            }
            let dst_lane = lane_opt.unwrap_or(0);
            let mut lanes = self.vec_read_lanes(*rd, 16, elem_b);
            if dst_lane >= lanes.len() {
                return false;
            }
            let new_val = match ops.get(1) {
                Some(Operand::Reg {
                    reg: rn,
                    arrspec: Some(src_arr),
                }) if vec_slot_index(*rn).is_some() => {
                    let (_, s_eb, s_lane) = vec_arr_info_opt(Some(*src_arr), 16);
                    let sl_idx = s_lane.unwrap_or(0);
                    let need_total = if (sl_idx + 1) * s_eb > 8 { 16 } else { 8 };
                    let src_lanes = self.vec_read_lanes(*rn, need_total, s_eb);
                    let Some(&sl) = src_lanes.get(sl_idx) else {
                        return false;
                    };
                    self.arena.adapt_width(sl, (elem_b * 8) as u8, false)
                }
                Some(Operand::Reg { reg: rn, .. }) => self.reg_expr(*rn, (elem_b * 8) as u8),
                _ => return false,
            };
            lanes[dst_lane] = new_val;
            self.vec_write_lanes(*rd, &lanes, elem_b);
            return true;
        }
        if !dst_is_vec {
            return false;
        }

        // bad64 将标量 `DUP Bd/Hd/Sd/Dd, Vn.<T>[lane]` 反汇编为 `mov b1, v4.b[9]` / `mov s8, v14.s[3]`
        if mnem == "mov" && rd_arr.is_none() {
            if let Some(Operand::Reg {
                reg: rn,
                arrspec: Some(src_arr),
            }) = ops.get(1)
            {
                if vec_slot_index(*rn).is_some() && arr_lane(*src_arr).is_some() {
                    let (_, s_eb, s_lane) = vec_arr_info_opt(Some(*src_arr), 16);
                    let sl_idx = s_lane.unwrap_or(0);
                    if s_eb == 0 || s_eb > 8 {
                        return false;
                    }
                    let need_total = if (sl_idx + 1) * s_eb > 8 { 16 } else { 8 };
                    let src_lanes = self.vec_read_lanes(*rn, need_total, s_eb);
                    let Some(&sl) = src_lanes.get(sl_idx) else {
                        return false;
                    };
                    let lo = self.arena.adapt_width(sl, 64, false);
                    let zero = self.arena.c(0, 64);
                    self.vec_write_pair(*rd, lo, zero);
                    return true;
                }
            }
        }

        // 当无 arrspec 且为标量 B/H/S/D 寄存器时（如 `movi d11` / `add d0, d1, d2` / `shl d0, d1, #k`），
        // 元素宽度必须等于寄存器标量字节宽，而非退化成 1 字节！
        let (total_b, elem_b, _) = if rd_arr.is_none() && rd.size() <= 8 {
            let sz = rd.size().clamp(1, 8);
            (sz, sz, None)
        } else {
            vec_arr_info_opt(*rd_arr, rd.size().clamp(8, 16))
        };
        let is_128 = total_b >= 16;

        // 2. ARMv8-CE 硬件 AES 原语（AESE / AESD / AESMC / AESIMC）
        if matches!(mnem, "aese" | "aesd" | "aesmc" | "aesimc") {
            let Some(Operand::Reg { reg: rn, .. }) = ops.get(1) else {
                return false;
            };
            let (kind, s_lo, s_hi, k_lo, k_hi) = match mnem {
                "aese" => {
                    let (dlo, dhi) = self.vec_read_pair(*rd);
                    let (nlo, nhi) = self.vec_read_pair(*rn);
                    (AesOpKind::Aese, dlo, dhi, Some(nlo), Some(nhi))
                }
                "aesd" => {
                    let (dlo, dhi) = self.vec_read_pair(*rd);
                    let (nlo, nhi) = self.vec_read_pair(*rn);
                    (AesOpKind::Aesd, dlo, dhi, Some(nlo), Some(nhi))
                }
                "aesmc" => {
                    let (nlo, nhi) = self.vec_read_pair(*rn);
                    (AesOpKind::Aesmc, nlo, nhi, None, None)
                }
                _ => {
                    let (nlo, nhi) = self.vec_read_pair(*rn);
                    (AesOpKind::Aesimc, nlo, nhi, None, None)
                }
            };
            let out_lo = self.arena.intern_node(BvNode::AesOp {
                kind,
                state_lo: s_lo,
                state_hi: s_hi,
                key_lo: k_lo,
                key_hi: k_hi,
                hi_half: false,
            });
            let out_hi = self.arena.intern_node(BvNode::AesOp {
                kind,
                state_lo: s_lo,
                state_hi: s_hi,
                key_lo: k_lo,
                key_hi: k_hi,
                hi_half: true,
            });
            self.vec_write_pair(*rd, out_lo, out_hi);
            return true;
        }

        // 3. 向量常量 MOVI / MVNI（支持 LSL 与 MSL 移位）& 广播 DUP
        if matches!(mnem, "movi" | "mvni") {
            if elem_b == 0 || elem_b > 8 {
                return false;
            }
            let imm_u64 = match ops.get(1) {
                Some(Operand::Imm32 { imm, shift } | Operand::Imm64 { imm, shift }) => {
                    let v = imm_to_u64(*imm);
                    match shift {
                        Some(Shift::LSL(s)) => v.wrapping_shl(*s),
                        Some(Shift::MSL(s)) => v.wrapping_shl(*s) | width_mask(*s as u8),
                        _ => v,
                    }
                }
                _ => return false,
            };
            let val = if mnem == "mvni" { !imm_u64 } else { imm_u64 };
            let lane_val = self.arena.c(val, (elem_b * 8) as u8);
            let count = total_b / elem_b;
            let lanes = vec![lane_val; count];
            self.vec_write_lanes(*rd, &lanes, elem_b);
            return true;
        }
        if mnem == "dup" {
            if elem_b == 0 || elem_b > 8 {
                return false;
            }
            let count = total_b / elem_b;
            let elem_val = match ops.get(1) {
                Some(Operand::Reg {
                    reg: rn,
                    arrspec: Some(src_arr),
                }) if vec_slot_index(*rn).is_some() => {
                    let (_, s_eb, s_lane) = vec_arr_info_opt(Some(*src_arr), 16);
                    let sl_idx = s_lane.unwrap_or(0);
                    let need_total = if (sl_idx + 1) * s_eb > 8 { 16 } else { 8 };
                    let src_lanes = self.vec_read_lanes(*rn, need_total, s_eb);
                    let Some(&sl) = src_lanes.get(sl_idx) else {
                        return false;
                    };
                    self.arena.adapt_width(sl, (elem_b * 8) as u8, false)
                }
                Some(Operand::Reg { reg: rn, .. }) => self.reg_expr(*rn, (elem_b * 8) as u8),
                _ => return false,
            };
            let lanes = vec![elem_val; count];
            self.vec_write_lanes(*rd, &lanes, elem_b);
            return true;
        }

        // 4. 64/128-bit 按位逻辑指令（64-bit 模式不读取高 64 位，避免无端引入 arg_vN_hi）
        if mnem == "mov" {
            if let Some(Operand::Reg { reg: rn, .. }) = ops.get(1) {
                if vec_slot_index(*rn).is_some() {
                    let nlo = self.vec_read_lo(*rn);
                    let out_hi = if is_128 {
                        self.vec_read_hi(*rn)
                    } else {
                        self.arena.c(0, 64)
                    };
                    self.vec_write_pair(*rd, nlo, out_hi);
                    return true;
                }
            }
            return false;
        }
        if matches!(mnem, "not" | "mvn") {
            let Some(Operand::Reg { reg: rn, .. }) = ops.get(1) else {
                return false;
            };
            let nlo = self.vec_read_lo(*rn);
            let out_lo = self.arena.unop(BvUnOp::Not, nlo, 64);
            let out_hi = if is_128 {
                let nhi = self.vec_read_hi(*rn);
                self.arena.unop(BvUnOp::Not, nhi, 64)
            } else {
                self.arena.c(0, 64)
            };
            self.vec_write_pair(*rd, out_lo, out_hi);
            return true;
        }
        if matches!(mnem, "eor" | "orr" | "and" | "bic" | "orn") {
            let (Some(Operand::Reg { reg: rn, .. }), Some(Operand::Reg { reg: rm, .. })) =
                (ops.get(1), ops.get(2))
            else {
                return false;
            };
            let nlo = self.vec_read_lo(*rn);
            let mlo = self.vec_read_lo(*rm);
            let apply_bit = |arena: &mut BvArena, a: NodeId, b: NodeId| -> NodeId {
                match mnem {
                    "eor" => arena.binop(BvBinOp::Xor, a, b, 64),
                    "orr" => arena.binop(BvBinOp::Or, a, b, 64),
                    "and" => arena.binop(BvBinOp::And, a, b, 64),
                    "bic" => {
                        let nb = arena.unop(BvUnOp::Not, b, 64);
                        arena.binop(BvBinOp::And, a, nb, 64)
                    }
                    _ => {
                        let nb = arena.unop(BvUnOp::Not, b, 64);
                        arena.binop(BvBinOp::Or, a, nb, 64)
                    }
                }
            };
            let out_lo = apply_bit(&mut self.arena, nlo, mlo);
            let out_hi = if is_128 {
                let nhi = self.vec_read_hi(*rn);
                let mhi = self.vec_read_hi(*rm);
                apply_bit(&mut self.arena, nhi, mhi)
            } else {
                self.arena.c(0, 64)
            };
            self.vec_write_pair(*rd, out_lo, out_hi);
            return true;
        }
        if mnem == "eor3" {
            let (
                Some(Operand::Reg { reg: rn, .. }),
                Some(Operand::Reg { reg: rm, .. }),
                Some(Operand::Reg { reg: ra, .. }),
            ) = (ops.get(1), ops.get(2), ops.get(3))
            else {
                return false;
            };
            let (nlo, nhi) = self.vec_read_pair(*rn);
            let (mlo, mhi) = self.vec_read_pair(*rm);
            let (alo, ahi) = self.vec_read_pair(*ra);
            let tlo = self.arena.binop(BvBinOp::Xor, nlo, mlo, 64);
            let out_lo = self.arena.binop(BvBinOp::Xor, tlo, alo, 64);
            let thi = self.arena.binop(BvBinOp::Xor, nhi, mhi, 64);
            let out_hi = self.arena.binop(BvBinOp::Xor, thi, ahi, 64);
            self.vec_write_pair(*rd, out_lo, out_hi);
            return true;
        }
        if matches!(mnem, "bsl" | "bit" | "bif") {
            let (Some(Operand::Reg { reg: rn, .. }), Some(Operand::Reg { reg: rm, .. })) =
                (ops.get(1), ops.get(2))
            else {
                return false;
            };
            let dlo = self.vec_read_lo(*rd);
            let nlo = self.vec_read_lo(*rn);
            let mlo = self.vec_read_lo(*rm);
            let mux = |arena: &mut BvArena, sel: NodeId, t_val: NodeId, f_val: NodeId| -> NodeId {
                // (sel & t_val) | (~sel & f_val)
                let a = arena.binop(BvBinOp::And, sel, t_val, 64);
                let nsel = arena.unop(BvUnOp::Not, sel, 64);
                let b = arena.binop(BvBinOp::And, nsel, f_val, 64);
                arena.binop(BvBinOp::Or, a, b, 64)
            };
            let out_lo = match mnem {
                "bsl" => mux(&mut self.arena, dlo, nlo, mlo),
                "bit" => mux(&mut self.arena, mlo, nlo, dlo),
                _ => mux(&mut self.arena, mlo, dlo, nlo),
            };
            let out_hi = if is_128 {
                let dhi = self.vec_read_hi(*rd);
                let nhi = self.vec_read_hi(*rn);
                let mhi = self.vec_read_hi(*rm);
                match mnem {
                    "bsl" => mux(&mut self.arena, dhi, nhi, mhi),
                    "bit" => mux(&mut self.arena, mhi, nhi, dhi),
                    _ => mux(&mut self.arena, mhi, dhi, nhi),
                }
            } else {
                self.arena.c(0, 64)
            };
            self.vec_write_pair(*rd, out_lo, out_hi);
            return true;
        }

        // 5. 通道级整型运算（ADD / SUB / SHL / USHR / SSHR / SLI / SRI）
        if matches!(mnem, "add" | "sub") {
            if elem_b == 0 || elem_b > 8 {
                return false;
            }
            let (Some(Operand::Reg { reg: rn, .. }), Some(Operand::Reg { reg: rm, .. })) =
                (ops.get(1), ops.get(2))
            else {
                return false;
            };
            let a_lanes = self.vec_read_lanes(*rn, total_b, elem_b);
            let b_lanes = self.vec_read_lanes(*rm, total_b, elem_b);
            let op = if mnem == "add" {
                BvBinOp::Add
            } else {
                BvBinOp::Sub
            };
            let bits = (elem_b * 8) as u8;
            let out: Vec<NodeId> = a_lanes
                .into_iter()
                .zip(b_lanes)
                .map(|(a, b)| self.arena.binop(op, a, b, bits))
                .collect();
            self.vec_write_lanes(*rd, &out, elem_b);
            return true;
        }
        if matches!(mnem, "shl" | "ushr" | "sshr" | "sli" | "sri") {
            if elem_b == 0 || elem_b > 8 {
                return false;
            }
            let (Some(Operand::Reg { reg: rn, .. }), Some(sh_op)) = (ops.get(1), ops.get(2)) else {
                return false;
            };
            let sh_amt = match sh_op {
                Operand::Imm32 { imm, .. } | Operand::Imm64 { imm, .. } => imm_to_u64(*imm),
                _ => return false,
            };
            let bits = (elem_b * 8) as u8;
            let src_lanes = self.vec_read_lanes(*rn, total_b, elem_b);
            let dst_lanes = if matches!(mnem, "sli" | "sri") {
                Some(self.vec_read_lanes(*rd, total_b, elem_b))
            } else {
                None
            };
            let mut out = Vec::with_capacity(src_lanes.len());
            for (i, s) in src_lanes.into_iter().enumerate() {
                let res = if sh_amt >= u64::from(bits) {
                    // ARMv8-A 合法右移范围 1..=elem_bits（如 `sshr .4s, #32` 提取符号掩码，`ushr #bits` -> 0）
                    match mnem {
                        "shl" | "ushr" => self.arena.c(0, bits),
                        "sshr" => {
                            let max_sh = self.arena.c(u64::from(bits - 1), bits);
                            self.arena.binop(BvBinOp::Ashr, s, max_sh, bits)
                        }
                        _ => dst_lanes.as_ref().unwrap()[i],
                    }
                } else if sh_amt == 0 {
                    s
                } else {
                    let sh_node = self.arena.c(sh_amt, bits);
                    match mnem {
                        "shl" => self.arena.binop(BvBinOp::Shl, s, sh_node, bits),
                        "ushr" => self.arena.binop(BvBinOp::Lshr, s, sh_node, bits),
                        "sshr" => self.arena.binop(BvBinOp::Ashr, s, sh_node, bits),
                        "sli" => {
                            let d = dst_lanes.as_ref().unwrap()[i];
                            let mask = self.arena.c(width_mask(sh_amt as u8), bits);
                            let keep = self.arena.binop(BvBinOp::And, d, mask, bits);
                            let shifted = self.arena.binop(BvBinOp::Shl, s, sh_node, bits);
                            self.arena.binop(BvBinOp::Or, keep, shifted, bits)
                        }
                        _ => {
                            let d = dst_lanes.as_ref().unwrap()[i];
                            let top_mask = !width_mask(bits - (sh_amt as u8)) & width_mask(bits);
                            let top_mask_c = self.arena.c(top_mask, bits);
                            let keep = self.arena.binop(BvBinOp::And, d, top_mask_c, bits);
                            let shifted = self.arena.binop(BvBinOp::Lshr, s, sh_node, bits);
                            self.arena.binop(BvBinOp::Or, keep, shifted, bits)
                        }
                    }
                };
                out.push(res);
            }
            self.vec_write_lanes(*rd, &out, elem_b);
            return true;
        }

        // 6. 字节/通道重排（EXT / REV64 / REV32 / REV16 / UZP1 / UZP2 / ZIP1 / ZIP2 / TRN1 / TRN2）
        if mnem == "ext" {
            let (
                Some(Operand::Reg { reg: rn, .. }),
                Some(Operand::Reg { reg: rm, .. }),
                Some(Operand::Imm32 { imm, .. } | Operand::Imm64 { imm, .. }),
            ) = (ops.get(1), ops.get(2), ops.get(3))
            else {
                return false;
            };
            let idx = (imm_to_u64(*imm) as usize) % total_b;
            let a = self.vec_read_lanes(*rn, total_b, 1);
            let b = self.vec_read_lanes(*rm, total_b, 1);
            let mut out = Vec::with_capacity(total_b);
            out.extend_from_slice(&a[idx..]);
            out.extend_from_slice(&b[..idx]);
            self.vec_write_lanes(*rd, &out, 1);
            return true;
        }
        if matches!(mnem, "rev64" | "rev32" | "rev16") {
            let Some(Operand::Reg { reg: rn, .. }) = ops.get(1) else {
                return false;
            };
            let container_b = match mnem {
                "rev64" => 8usize,
                "rev32" => 4usize,
                _ => 2usize,
            };
            if elem_b >= container_b {
                return false;
            }
            let mut lanes = self.vec_read_lanes(*rn, total_b, elem_b);
            let group = container_b / elem_b;
            for chunk in lanes.chunks_mut(group) {
                chunk.reverse();
            }
            self.vec_write_lanes(*rd, &lanes, elem_b);
            return true;
        }
        if matches!(mnem, "uzp1" | "uzp2" | "zip1" | "zip2" | "trn1" | "trn2") {
            let (Some(Operand::Reg { reg: rn, .. }), Some(Operand::Reg { reg: rm, .. })) =
                (ops.get(1), ops.get(2))
            else {
                return false;
            };
            let a = self.vec_read_lanes(*rn, total_b, elem_b);
            let b = self.vec_read_lanes(*rm, total_b, elem_b);
            let n = a.len();
            let half = n / 2;
            let mut out = Vec::with_capacity(n);
            match mnem {
                "uzp1" => {
                    for i in (0..n).step_by(2) {
                        out.push(a[i]);
                    }
                    for i in (0..n).step_by(2) {
                        out.push(b[i]);
                    }
                }
                "uzp2" => {
                    for i in (1..n).step_by(2) {
                        out.push(a[i]);
                    }
                    for i in (1..n).step_by(2) {
                        out.push(b[i]);
                    }
                }
                "zip1" => {
                    for i in 0..half {
                        out.push(a[i]);
                        out.push(b[i]);
                    }
                }
                "zip2" => {
                    for i in half..n {
                        out.push(a[i]);
                        out.push(b[i]);
                    }
                }
                "trn1" => {
                    for i in (0..n).step_by(2) {
                        out.push(a[i]);
                        out.push(b[i]);
                    }
                }
                _ => {
                    for i in (1..n).step_by(2) {
                        out.push(a[i]);
                        out.push(b[i]);
                    }
                }
            }
            self.vec_write_lanes(*rd, &out, elem_b);
            return true;
        }

        false
    }

    fn lift_data_insn(
        &mut self,
        mnem: &str,
        ops: &[Operand],
        rd: Reg,
        dst_w: u8,
        post_val: Option<u64>,
    ) -> Option<NodeId> {
        match mnem {
            "mov" | "movz" | "adr" | "adrp" => {
                if let Some(op1) = ops.get(1) {
                    self.operand_expr(op1, dst_w)
                } else {
                    None
                }
            }
            "movn" | "mvn" => {
                let src = ops.get(1).and_then(|o| self.operand_expr(o, dst_w))?;
                Some(self.arena.unop(BvUnOp::Not, src, dst_w))
            }
            "movk" => {
                let cur = self.reg_expr(rd, dst_w);
                let (imm16, shift_bits) = match ops.get(1) {
                    Some(Operand::Imm32 { imm, shift } | Operand::Imm64 { imm, shift }) => {
                        let sh = match shift {
                            Some(Shift::LSL(s)) => *s as u8,
                            _ => 0,
                        };
                        (imm_to_u64(*imm) & 0xFFFF, sh)
                    }
                    _ => return None,
                };
                if shift_bits >= dst_w {
                    return None;
                }
                let clear_mask =
                    !(0xFFFFu64.wrapping_shl(u32::from(shift_bits))) & width_mask(dst_w);
                let m = self.arena.c(clear_mask, dst_w);
                let cleared = self.arena.binop(BvBinOp::And, cur, m, dst_w);
                let ins = self
                    .arena
                    .c(imm16.wrapping_shl(u32::from(shift_bits)), dst_w);
                Some(self.arena.binop(BvBinOp::Or, cleared, ins, dst_w))
            }
            "neg" | "negs" => {
                let src = ops.get(1).and_then(|o| self.operand_expr(o, dst_w))?;
                Some(self.arena.unop(BvUnOp::Neg, src, dst_w))
            }
            "add" | "adds" => self.lift_bin(ops, BvBinOp::Add, dst_w),
            "sub" | "subs" => self.lift_bin(ops, BvBinOp::Sub, dst_w),
            "mul" => self.lift_bin(ops, BvBinOp::Mul, dst_w),
            "mneg" => {
                let prod = self.lift_bin(ops, BvBinOp::Mul, dst_w)?;
                Some(self.arena.unop(BvUnOp::Neg, prod, dst_w))
            }
            "madd" | "msub" => {
                let rn = ops.get(1).and_then(|o| self.operand_expr(o, dst_w))?;
                let rm = ops.get(2).and_then(|o| self.operand_expr(o, dst_w))?;
                let ra = ops.get(3).and_then(|o| self.operand_expr(o, dst_w))?;
                let prod = self.arena.binop(BvBinOp::Mul, rn, rm, dst_w);
                let op = if mnem == "madd" {
                    BvBinOp::Add
                } else {
                    BvBinOp::Sub
                };
                Some(self.arena.binop(op, ra, prod, dst_w))
            }
            "smull" | "umull" | "smaddl" | "umaddl" | "smsubl" | "umsubl" => {
                let signed = mnem.starts_with('s');
                let rn = ops.get(1).and_then(|o| self.operand_expr(o, 32))?;
                let rm = ops.get(2).and_then(|o| self.operand_expr(o, 32))?;
                let rn64 = self.arena.adapt_width(rn, 64, signed);
                let rm64 = self.arena.adapt_width(rm, 64, signed);
                let prod = self.arena.binop(BvBinOp::Mul, rn64, rm64, 64);
                if mnem.ends_with("addl") {
                    let ra = ops.get(3).and_then(|o| self.operand_expr(o, 64))?;
                    Some(self.arena.binop(BvBinOp::Add, ra, prod, 64))
                } else if mnem.ends_with("subl") {
                    let ra = ops.get(3).and_then(|o| self.operand_expr(o, 64))?;
                    Some(self.arena.binop(BvBinOp::Sub, ra, prod, 64))
                } else {
                    Some(prod)
                }
            }
            "umulh" => self.lift_bin(ops, BvBinOp::UMulh, 64),
            "smulh" => self.lift_bin(ops, BvBinOp::SMulh, 64),
            "udiv" => self.lift_bin(ops, BvBinOp::UDiv, dst_w),
            "sdiv" => self.lift_bin(ops, BvBinOp::SDiv, dst_w),
            "and" | "ands" => self.lift_bin(ops, BvBinOp::And, dst_w),
            "orr" => self.lift_bin(ops, BvBinOp::Or, dst_w),
            "eor" => self.lift_bin(ops, BvBinOp::Xor, dst_w),
            "bic" | "bics" => {
                let a = ops.get(1).and_then(|o| self.operand_expr(o, dst_w))?;
                let b = ops.get(2).and_then(|o| self.operand_expr(o, dst_w))?;
                let nb = self.arena.unop(BvUnOp::Not, b, dst_w);
                Some(self.arena.binop(BvBinOp::And, a, nb, dst_w))
            }
            "orn" => {
                let a = ops.get(1).and_then(|o| self.operand_expr(o, dst_w))?;
                let b = ops.get(2).and_then(|o| self.operand_expr(o, dst_w))?;
                let nb = self.arena.unop(BvUnOp::Not, b, dst_w);
                Some(self.arena.binop(BvBinOp::Or, a, nb, dst_w))
            }
            "eon" => {
                let a = ops.get(1).and_then(|o| self.operand_expr(o, dst_w))?;
                let b = ops.get(2).and_then(|o| self.operand_expr(o, dst_w))?;
                let nb = self.arena.unop(BvUnOp::Not, b, dst_w);
                Some(self.arena.binop(BvBinOp::Xor, a, nb, dst_w))
            }
            "lsl" | "lslv" => self.lift_bin(ops, BvBinOp::Shl, dst_w),
            "lsr" | "lsrv" => self.lift_bin(ops, BvBinOp::Lshr, dst_w),
            "asr" | "asrv" => self.lift_bin(ops, BvBinOp::Ashr, dst_w),
            "ror" | "rorv" => self.lift_bin(ops, BvBinOp::Ror, dst_w),
            "extr" => {
                let rn = ops.get(1).and_then(|o| self.operand_expr(o, dst_w))?;
                let rm = ops.get(2).and_then(|o| self.operand_expr(o, dst_w))?;
                let lsb = ops.get(3).and_then(Self::operand_imm_u64)?;
                if lsb >= u64::from(dst_w) {
                    return None;
                }
                if rn == rm {
                    let c = self.arena.c(lsb, dst_w);
                    Some(self.arena.binop(BvBinOp::Ror, rn, c, dst_w))
                } else if lsb == 0 {
                    Some(rm)
                } else {
                    let c_lsb = self.arena.c(lsb, dst_w);
                    let lo = self.arena.binop(BvBinOp::Lshr, rm, c_lsb, dst_w);
                    let c_hi = self.arena.c(u64::from(dst_w) - lsb, dst_w);
                    let hi = self.arena.binop(BvBinOp::Shl, rn, c_hi, dst_w);
                    Some(self.arena.binop(BvBinOp::Or, lo, hi, dst_w))
                }
            }
            "sxtb" | "sxth" | "sxtw" | "uxtb" | "uxth" => {
                let (src_w, signed) = match mnem {
                    "sxtb" => (8u8, true),
                    "sxth" => (16u8, true),
                    "sxtw" => (32u8, true),
                    "uxtb" => (8u8, false),
                    "uxth" => (16u8, false),
                    _ => unreachable!(),
                };
                let src = ops.get(1).and_then(|o| self.operand_expr(o, dst_w))?;
                let trunc = self.arena.adapt_width(src, src_w, false);
                Some(self.arena.adapt_width(trunc, dst_w, signed))
            }
            "ubfx" | "sbfx" => {
                let rn = ops.get(1).and_then(|o| self.operand_expr(o, dst_w))?;
                let lsb = ops.get(2).and_then(Self::operand_imm_u64)? as u8;
                let w = ops.get(3).and_then(Self::operand_imm_u64)? as u8;
                if w == 0 || u16::from(lsb) + u16::from(w) > u16::from(dst_w) {
                    return None;
                }
                let c_lsb = self.arena.c(u64::from(lsb), dst_w);
                let sh = self.arena.binop(BvBinOp::Lshr, rn, c_lsb, dst_w);
                if mnem == "ubfx" {
                    let mask = self.arena.c(width_mask(w), dst_w);
                    Some(self.arena.binop(BvBinOp::And, sh, mask, dst_w))
                } else {
                    let shl_amt = dst_w - (lsb + w);
                    let c_up = self.arena.c(u64::from(shl_amt), dst_w);
                    let up = self.arena.binop(BvBinOp::Shl, rn, c_up, dst_w);
                    let dn_amt = dst_w - w;
                    let c_dn = self.arena.c(u64::from(dn_amt), dst_w);
                    Some(self.arena.binop(BvBinOp::Ashr, up, c_dn, dst_w))
                }
            }
            "bfi" => {
                let dst = self.reg_expr(rd, dst_w);
                let src = ops.get(1).and_then(|o| self.operand_expr(o, dst_w))?;
                let lsb = ops.get(2).and_then(Self::operand_imm_u64)? as u8;
                let w = ops.get(3).and_then(Self::operand_imm_u64)? as u8;
                if w == 0 || u16::from(lsb) + u16::from(w) > u16::from(dst_w) {
                    return None;
                }
                let wmask = width_mask(w);
                let field_mask = wmask.wrapping_shl(u32::from(lsb)) & width_mask(dst_w);
                let c_clear = self.arena.c((!field_mask) & width_mask(dst_w), dst_w);
                let cleared = self.arena.binop(BvBinOp::And, dst, c_clear, dst_w);
                let c_wmask = self.arena.c(wmask, dst_w);
                let masked_src = self.arena.binop(BvBinOp::And, src, c_wmask, dst_w);
                let c_lsb = self.arena.c(u64::from(lsb), dst_w);
                let shifted_src = self.arena.binop(BvBinOp::Shl, masked_src, c_lsb, dst_w);
                Some(self.arena.binop(BvBinOp::Or, cleared, shifted_src, dst_w))
            }
            "bfxil" => {
                let dst = self.reg_expr(rd, dst_w);
                let src = ops.get(1).and_then(|o| self.operand_expr(o, dst_w))?;
                let lsb = ops.get(2).and_then(Self::operand_imm_u64)? as u8;
                let w = ops.get(3).and_then(Self::operand_imm_u64)? as u8;
                if w == 0 || u16::from(lsb) + u16::from(w) > u16::from(dst_w) {
                    return None;
                }
                let wmask = width_mask(w);
                let c_clear = self.arena.c((!wmask) & width_mask(dst_w), dst_w);
                let cleared = self.arena.binop(BvBinOp::And, dst, c_clear, dst_w);
                let c_lsb = self.arena.c(u64::from(lsb), dst_w);
                let shifted = self.arena.binop(BvBinOp::Lshr, src, c_lsb, dst_w);
                let c_wmask = self.arena.c(wmask, dst_w);
                let extracted = self.arena.binop(BvBinOp::And, shifted, c_wmask, dst_w);
                Some(self.arena.binop(BvBinOp::Or, cleared, extracted, dst_w))
            }
            "ubfiz" | "sbfiz" => {
                let rn = ops.get(1).and_then(|o| self.operand_expr(o, dst_w))?;
                let lsb = ops.get(2).and_then(Self::operand_imm_u64)? as u8;
                let w = ops.get(3).and_then(Self::operand_imm_u64)? as u8;
                if w == 0 || u16::from(lsb) + u16::from(w) > u16::from(dst_w) {
                    return None;
                }
                if mnem == "ubfiz" {
                    let mask = self.arena.c(width_mask(w), dst_w);
                    let masked = self.arena.binop(BvBinOp::And, rn, mask, dst_w);
                    let c_lsb = self.arena.c(u64::from(lsb), dst_w);
                    Some(self.arena.binop(BvBinOp::Shl, masked, c_lsb, dst_w))
                } else {
                    let up_amt = dst_w - w;
                    let c_up = self.arena.c(u64::from(up_amt), dst_w);
                    let up = self.arena.binop(BvBinOp::Shl, rn, c_up, dst_w);
                    let dn_amt = dst_w - (lsb + w);
                    let c_dn = self.arena.c(u64::from(dn_amt), dst_w);
                    let dn = self.arena.binop(BvBinOp::Ashr, up, c_dn, dst_w);
                    let c_clear = self.arena.c((!width_mask(lsb)) & width_mask(dst_w), dst_w);
                    Some(self.arena.binop(BvBinOp::And, dn, c_clear, dst_w))
                }
            }
            "ubfm" | "sbfm" => {
                let rn = ops.get(1).and_then(|o| self.operand_expr(o, dst_w))?;
                let immr = ops.get(2).and_then(Self::operand_imm_u64)? as u8;
                let imms = ops.get(3).and_then(Self::operand_imm_u64)? as u8;
                if immr >= dst_w || imms >= dst_w {
                    return None;
                }
                if imms >= immr {
                    // 等价 ubfx / sbfx(lsb=immr, width=imms-immr+1)
                    let lsb = immr;
                    let w = imms - immr + 1;
                    if mnem == "ubfm" {
                        let c_lsb = self.arena.c(u64::from(lsb), dst_w);
                        let sh = self.arena.binop(BvBinOp::Lshr, rn, c_lsb, dst_w);
                        let mask = self.arena.c(width_mask(w), dst_w);
                        Some(self.arena.binop(BvBinOp::And, sh, mask, dst_w))
                    } else {
                        let c_up = self.arena.c(u64::from(dst_w - (lsb + w)), dst_w);
                        let up = self.arena.binop(BvBinOp::Shl, rn, c_up, dst_w);
                        let c_dn = self.arena.c(u64::from(dst_w - w), dst_w);
                        Some(self.arena.binop(BvBinOp::Ashr, up, c_dn, dst_w))
                    }
                } else {
                    // 等价 ubfiz / sbfiz(lsb=dst_w-immr, width=imms+1)
                    let lsb = dst_w - immr;
                    let w = imms + 1;
                    if u16::from(lsb) + u16::from(w) > u16::from(dst_w) {
                        return None;
                    }
                    if mnem == "ubfm" {
                        let mask = self.arena.c(width_mask(w), dst_w);
                        let masked = self.arena.binop(BvBinOp::And, rn, mask, dst_w);
                        let c_lsb = self.arena.c(u64::from(lsb), dst_w);
                        Some(self.arena.binop(BvBinOp::Shl, masked, c_lsb, dst_w))
                    } else {
                        let c_up = self.arena.c(u64::from(dst_w - w), dst_w);
                        let up = self.arena.binop(BvBinOp::Shl, rn, c_up, dst_w);
                        let c_dn = self.arena.c(u64::from(dst_w - (lsb + w)), dst_w);
                        let dn = self.arena.binop(BvBinOp::Ashr, up, c_dn, dst_w);
                        let c_clear = self.arena.c((!width_mask(lsb)) & width_mask(dst_w), dst_w);
                        Some(self.arena.binop(BvBinOp::And, dn, c_clear, dst_w))
                    }
                }
            }
            "bfc" => {
                let dst = self.reg_expr(rd, dst_w);
                let lsb = ops.get(1).and_then(Self::operand_imm_u64)? as u8;
                let w = ops.get(2).and_then(Self::operand_imm_u64)? as u8;
                if w == 0 || u16::from(lsb) + u16::from(w) > u16::from(dst_w) {
                    return None;
                }
                let field_mask = width_mask(w).wrapping_shl(u32::from(lsb)) & width_mask(dst_w);
                let c_clear = self.arena.c((!field_mask) & width_mask(dst_w), dst_w);
                Some(self.arena.binop(BvBinOp::And, dst, c_clear, dst_w))
            }
            "rev" => {
                let src = ops.get(1).and_then(|o| self.operand_expr(o, dst_w))?;
                Some(self.arena.unop(BvUnOp::Bswap, src, dst_w))
            }
            "rev16" => {
                let src = ops.get(1).and_then(|o| self.operand_expr(o, dst_w))?;
                let (m_lo, m_hi) = if dst_w == 32 {
                    (0x00FF_00FFu64, 0xFF00_FF00u64)
                } else {
                    (0x00FF_00FF_00FF_00FFu64, 0xFF00_FF00_FF00_FF00u64)
                };
                let c_lo = self.arena.c(m_lo, dst_w);
                let c_hi = self.arena.c(m_hi, dst_w);
                let c8 = self.arena.c(8, dst_w);
                let lo = self.arena.binop(BvBinOp::And, src, c_lo, dst_w);
                let hi = self.arena.binop(BvBinOp::And, src, c_hi, dst_w);
                let lo_sh = self.arena.binop(BvBinOp::Shl, lo, c8, dst_w);
                let hi_sh = self.arena.binop(BvBinOp::Lshr, hi, c8, dst_w);
                Some(self.arena.binop(BvBinOp::Or, lo_sh, hi_sh, dst_w))
            }
            "rev32" => {
                let src = ops.get(1).and_then(|o| self.operand_expr(o, 64))?;
                let lo = self.arena.extract(src, 0, 32);
                let hi = self.arena.extract(src, 32, 32);
                let blo = self.arena.unop(BvUnOp::Bswap, lo, 32);
                let bhi = self.arena.unop(BvUnOp::Bswap, hi, 32);
                let blo64 = self.arena.adapt_width(blo, 64, false);
                let bhi64 = self.arena.adapt_width(bhi, 64, false);
                let c32 = self.arena.c(32, 64);
                let bhi_sh = self.arena.binop(BvBinOp::Shl, bhi64, c32, 64);
                Some(self.arena.binop(BvBinOp::Or, blo64, bhi_sh, 64))
            }
            "rbit" => {
                let src = ops.get(1).and_then(|o| self.operand_expr(o, dst_w))?;
                Some(self.arena.unop(BvUnOp::Rbit, src, dst_w))
            }
            "clz" => {
                let src = ops.get(1).and_then(|o| self.operand_expr(o, dst_w))?;
                Some(self.arena.unop(BvUnOp::Clz, src, dst_w))
            }
            "cset" | "csetm" => post_val.map(|v| self.arena.c(v, dst_w)),
            "csel" | "csinc" | "csinv" | "csneg" | "cinc" | "cinv" | "cneg" => {
                // 单路径 Concolic 精选：对比指令执行后的具体结果决定沿本条 Trace 究竟命中哪一分支！
                let n_expr = ops.get(1).and_then(|o| self.operand_expr(o, dst_w))?;
                let m_raw = match mnem {
                    "cinc" | "cinv" | "cneg" => n_expr,
                    _ => ops.get(2).and_then(|o| self.operand_expr(o, dst_w))?,
                };
                let alt_expr = match mnem {
                    "csel" => m_raw,
                    "csinc" | "cinc" => {
                        let one = self.arena.c(1, dst_w);
                        self.arena.binop(BvBinOp::Add, m_raw, one, dst_w)
                    }
                    "csinv" | "cinv" => self.arena.unop(BvUnOp::Not, m_raw, dst_w),
                    "csneg" | "cneg" => self.arena.unop(BvUnOp::Neg, m_raw, dst_w),
                    _ => unreachable!(),
                };
                if n_expr == alt_expr {
                    return Some(n_expr);
                }
                let pv = post_val?;
                let pv_m = pv & width_mask(dst_w);
                let vn = self.arena.eval_sample(n_expr);
                let va = self.arena.eval_sample(alt_expr);
                if vn == Some(pv_m) && va != Some(pv_m) {
                    Some(n_expr)
                } else if va == Some(pv_m) && vn != Some(pv_m) {
                    Some(alt_expr)
                } else {
                    // 两个分支样本值相同或无法求值时绝不盲猜，降级为 Opaque
                    None
                }
            }
            _ => None,
        }
    }

    fn lift_bin(&mut self, ops: &[Operand], op: BvBinOp, width: u8) -> Option<NodeId> {
        let a = ops.get(1).and_then(|o| self.operand_expr(o, width))?;
        let b = ops.get(2).and_then(|o| self.operand_expr(o, width))?;
        Some(self.arena.binop(op, a, b, width))
    }

    /// 识别 S-Box / 常量表查找：`ldrb w5, [xtable, xidx{, lsl #s}]`（当 `xidx` 为符号表达式而 `xtable` 为非污点地址时）
    fn try_lift_table_load(
        &mut self,
        mem_op: Option<&Operand>,
        eff_addr: u64,
        elem_bytes: u8,
        sample_out: u64,
        reg_w: u8,
        is_signed: bool,
    ) -> Option<NodeId> {
        let Operand::MemExt { regs, shift, .. } = mem_op? else {
            return None;
        };
        let base_slot = parse_reg_slot(regs[0].name())?;
        let idx_slot = parse_reg_slot(regs[1].name())?;
        let idx_is_sym =
            self.sym_regs[idx_slot as usize].is_some() || self.origin_regs.contains(&idx_slot);
        let base_is_sym =
            self.sym_regs[base_slot as usize].is_some() || self.origin_regs.contains(&base_slot);
        if !idx_is_sym || base_is_sym {
            return None;
        }
        // 若被访问的表字节本身曾被当前切片写入（动态缓冲区而非只读表），不误判为只读 S-Box
        if (0..u64::from(elem_bytes))
            .any(|off| self.sym_mem.contains_key(&eff_addr.wrapping_add(off)))
        {
            return None;
        }

        let idx_reg_w = (regs[1].size() * 8).clamp(32, 64) as u8;
        let raw_idx = self.reg_expr(regs[1], idx_reg_w);
        let idx_expr = match shift {
            Some(Shift::UXTW(_)) => self.arena.adapt_width(raw_idx, 32, false),
            Some(Shift::SXTW(_)) => self.arena.adapt_width(raw_idx, 64, true),
            _ => raw_idx,
        };
        let scale_shift = match shift {
            Some(Shift::LSL(s) | Shift::UXTW(s) | Shift::SXTW(s) | Shift::SXTX(s)) => *s,
            _ => 0,
        };
        // C 数组下标 `sbox_N[idx]` 按 `sizeof(elem)` 步进，仅当移位步长严格等于元素字节宽度时提升为 TableLoad
        if (1u64.checked_shl(scale_shift)) != Some(u64::from(elem_bytes)) {
            return None;
        }
        // 有符号扩展可能产生负索引（C 无符号下标 UB），仅接受非负索引
        if matches!(shift, Some(Shift::SXTW(_))) {
            let raw_c = self.concrete_regs[idx_slot as usize].map(|v| sign_extend_u64(v, 32, 64));
            if raw_c.is_some_and(|v| (v as i64) < 0) {
                return None;
            }
        }
        let sample_idx = self.arena.eval_sample(idx_expr).or_else(|| {
            self.concrete_regs[idx_slot as usize].map(|v| match shift {
                Some(Shift::SXTW(_)) => sign_extend_u64(v, 32, 64),
                _ => v & width_mask(idx_reg_w),
            })
        });
        let base_addr = self.concrete_regs[base_slot as usize]
            .or_else(|| sample_idx.map(|iv| eff_addr.wrapping_sub(iv.wrapping_shl(scale_shift))))?;
        // 校验基址 + 索引 * scale == eff_addr
        if let Some(iv) = sample_idx {
            if base_addr.wrapping_add(iv.wrapping_shl(scale_shift)) != eff_addr {
                return None;
            }
        }
        let load_w = (elem_bytes * 8).clamp(8, 64);
        let tnode = self.arena.table_load(
            base_addr, elem_bytes, idx_expr, load_w, sample_idx, sample_out,
        );
        Some(self.arena.adapt_width(tnode, reg_w, is_signed))
    }
}

fn imm_to_u64(imm: Imm) -> u64 {
    match imm {
        Imm::Signed(v) => v as u64,
        Imm::Unsigned(v) => v,
    }
}

fn vec_slot_index(reg: Reg) -> Option<usize> {
    let slot = parse_reg_slot(reg.name())?;
    if (32..64).contains(&slot) {
        Some((slot - 32) as usize)
    } else {
        None
    }
}

fn arr_lane(arr: ArrSpec) -> Option<usize> {
    let opt = match arr {
        ArrSpec::Full(l)
        | ArrSpec::TwoDoubles(l)
        | ArrSpec::FourSingles(l)
        | ArrSpec::EightHalves(l)
        | ArrSpec::SixteenBytes(l)
        | ArrSpec::OneDouble(l)
        | ArrSpec::TwoSingles(l)
        | ArrSpec::FourHalves(l)
        | ArrSpec::EightBytes(l)
        | ArrSpec::OneSingle(l)
        | ArrSpec::TwoHalves(l)
        | ArrSpec::FourBytes(l)
        | ArrSpec::OneHalf(l)
        | ArrSpec::OneByte(l) => l,
    };
    opt.map(|v| v as usize)
}

/// 解析向量排列规格，返回 `(total_bytes, elem_bytes, lane_opt)`
fn vec_arr_info_opt(arr: Option<ArrSpec>, default_total: usize) -> (usize, usize, Option<usize>) {
    match arr {
        Some(ArrSpec::SixteenBytes(l)) => (16, 1, l.map(|v| v as usize)),
        Some(ArrSpec::EightHalves(l)) => (16, 2, l.map(|v| v as usize)),
        Some(ArrSpec::FourSingles(l)) => (16, 4, l.map(|v| v as usize)),
        Some(ArrSpec::TwoDoubles(l)) => (16, 8, l.map(|v| v as usize)),
        Some(ArrSpec::EightBytes(l)) => (8, 1, l.map(|v| v as usize)),
        Some(ArrSpec::FourHalves(l)) => (8, 2, l.map(|v| v as usize)),
        Some(ArrSpec::TwoSingles(l)) => (8, 4, l.map(|v| v as usize)),
        Some(ArrSpec::OneDouble(l)) => (8, 8, l.map(|v| v as usize)),
        Some(ArrSpec::FourBytes(l)) => (4, 1, l.map(|v| v as usize)),
        Some(ArrSpec::TwoHalves(l)) => (4, 2, l.map(|v| v as usize)),
        Some(ArrSpec::OneSingle(l)) => (4, 4, l.map(|v| v as usize)),
        Some(ArrSpec::OneHalf(l)) => (2, 2, l.map(|v| v as usize)),
        Some(ArrSpec::OneByte(l)) => (1, 1, l.map(|v| v as usize)),
        Some(ArrSpec::Full(l)) => (16, 16, l.map(|v| v as usize)),
        None => (default_total.clamp(8, 16), 1, None),
    }
}

/// 从单条指令的 `MemRead` 事件切片中重组 `[base_addr, base_addr + byte_len)`（`1..=8` 字节，兼容跨页拆分读）
fn sample_bytes_from_reads(reads: &[&ExtRecord], base_addr: u64, byte_len: usize) -> Option<u64> {
    let n = byte_len.clamp(1, 8);
    let mut bytes = [None::<u8>; 8];
    for ev in reads {
        let sz = (ev.size_or_reg as usize).clamp(1, 8);
        for b in 0..sz {
            let a = ev.addr.wrapping_add(b as u64);
            let off = a.wrapping_sub(base_addr);
            if (off as usize) < n {
                bytes[off as usize] = Some(((ev.value >> (b * 8)) & 0xFF) as u8);
            }
        }
    }
    if !bytes[..n].iter().all(Option::is_some) {
        return None;
    }
    let mut acc = 0u64;
    for (i, b) in bytes[..n].iter().enumerate() {
        acc |= u64::from(b.unwrap()) << (i * 8);
    }
    Some(acc)
}

/// 从单条指令的 `MemRead` 事件切片中重组 `[base_addr, base_addr + 16)` 的低/高 64 位具体样本值
fn sample_16b_from_reads(reads: &[&ExtRecord], base_addr: u64) -> (Option<u64>, Option<u64>) {
    (
        sample_bytes_from_reads(reads, base_addr, 8),
        sample_bytes_from_reads(reads, base_addr.wrapping_add(8), 8),
    )
}
