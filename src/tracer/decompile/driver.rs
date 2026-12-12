use std::collections::{HashMap, HashSet};

use bad64::Operand;

use crate::tracer::reader::TraceReader;
use crate::tracer::record::{ExtKind, HleTraceEvent};
use crate::tracer::taint::{
    is_hle_entropy_or_time_mem, is_hle_entropy_or_time_reg, parse_reg_slot, TaintOptions, TaintSeed,
};

use super::bv_ir::{width_mask, BvNode, NodeId};
use super::codegen::{emit_smt2_multi, CCodeEmitter, EmitMeta, OutputChunkSpec};
use super::lifter::SliceLifter;
use super::types::{DecompileOptions, DecompileReport};

// ============================================================================
// 5. TraceReader 入口方法
// ============================================================================

impl TraceReader {
    /// 动态污点切片 → 单路径符号提升 → 代数/MBA/Known-Bits 化简 → 自校验精简伪 C（及可选 SMT-LIB2）
    pub fn decompile_slice(&self, seed: &TaintSeed, opts: &DecompileOptions) -> DecompileReport {
        self.decompile_slice_with_refs(seed, opts, &[])
    }

    /// 多样本联合反编译：传入一份或多份同入口参考轨迹，跨 ASLR 对比模块相对地址与指令 PC 读值，
    /// 防止单样本中未写入的动态变量（如自增 `seq` 或 `xor_mask`）被 `--fold-rodata` 误折为常量。
    pub fn decompile_slice_with_refs(
        &self,
        seed: &TaintSeed,
        opts: &DecompileOptions,
        ref_traces: &[(&str, &TraceReader)],
    ) -> DecompileReport {
        // 内部使用 max_steps: usize::MAX 避免截断因果链导致中段指令静默常量折叠；返回前再按 opts.max_steps 截取展示步数
        let taint_opts = TaintOptions {
            anchor_idx: opts.anchor_idx,
            min_idx: opts.from_idx,
            stop_at_pcs: opts.stop_at_pcs.clone(),
            stop_mem_ranges: opts.stop_mem_ranges.clone(),
            max_insns: opts.max_insns,
            max_steps: usize::MAX,
            track_mem_index: opts.track_mem_index,
            track_sp: opts.track_sp,
        };
        let bwd = self.taint_backward(seed, &taint_opts);

        let anchor_idx = bwd.anchor_idx;
        let stop_idx = bwd.stop_idx;
        let slice_idxs: HashSet<usize> = bwd.steps.iter().map(|s| s.idx).collect();

        // 收集反向切片给出的「输入起源」寄存器与内存字节
        let mut origin_regs = HashSet::new();
        for (rname, _) in &bwd.tainted_regs {
            if let Some(slot) = parse_reg_slot(rname) {
                origin_regs.insert(slot);
            }
        }
        let mut origin_mem_addrs = HashSet::new();
        for &(base, len, _) in &bwd.tainted_mem_ranges {
            for off in 0..len {
                origin_mem_addrs.insert(base.wrapping_add(off as u64));
            }
        }

        // 若扫描起点大于 0，仍从 `0` 开始跟踪具体寄存器值与写集合，以捕获边界寄存器初始值及可写内存集合（供 --fold-rodata 判断）
        let hle_events = self.hle_events();
        let mut hle_by_seq: HashMap<u32, Vec<HleTraceEvent>> = HashMap::new();
        for ev in hle_events {
            hle_by_seq.entry(ev.seq_low32).or_default().push(ev);
        }

        let mut lifter = SliceLifter::new(
            self,
            origin_regs,
            origin_mem_addrs,
            opts.stop_mem_ranges.clone(),
            opts.rodata_segments.clone(),
            opts.fold_rodata,
            &opts.initial_regs,
            opts.track_sp,
        );

        let mut first_unread_init_bytes: HashMap<u64, u8> = HashMap::new();

        // P1-3: 当开启 --fold-rodata 时，单遍线性 O(E) 预扫描整个 Trace 的 .ext 写事件（含全部 HLE），
        // 避免逐条指令二分/分配开销，并防止「先读后写」（含 --at 之后才写入）的可变内存被误折成常量。
        if opts.fold_rodata {
            for i in 0..self.ext_len() {
                if let Some(ev) = self.get_ext(i) {
                    if ev.kind == ExtKind::MemWrite as u8 {
                        let sz = (ev.size_or_reg as usize).clamp(1, 16);
                        let base = ev.addr;
                        for b in 0..sz {
                            lifter.ever_written_mem.insert(base.wrapping_add(b as u64));
                        }
                    }
                }
            }
            for ev in hle_by_seq.values().flatten() {
                let is_mem_writer = matches!(
                    ev.op,
                    "memcpy" | "memmove" | "realloc_copy" | "memset" | "bzero" | "calloc_zero"
                ) || (is_hle_entropy_or_time_mem(ev.op) && ev.dst != 0)
                    || (ev.op == "time" && ev.dst != 0);
                if is_mem_writer && ev.dst != 0 {
                    let len = ev.len.min(64 * 1024);
                    for i in 0..len {
                        lifter.ever_written_mem.insert(ev.dst.wrapping_add(i));
                    }
                }
            }
        }

        // 多样本参考轨迹交叉对比（跨 ASLR）：仅在启用 `--fold-rodata` 时识别单样本只读但在参考轨迹中
        // 发生变化的字节，将其加入 ever_written_mem 防止被误折成编译期常量。
        let mut ref_dynamic_prevented = 0usize;
        let mut ref_trace_notes: Vec<String> = Vec::new();
        if opts.fold_rodata && !ref_traces.is_empty() {
            let resolve_mod_rel = |r: &TraceReader, addr: u64| -> Option<(String, u64)> {
                for m in r.modules() {
                    if addr >= m.base && addr < m.base.saturating_add(m.size) {
                        return Some((m.basename().to_string(), addr - m.base));
                    }
                }
                None
            };
            let mut ref_mod_bytes: HashMap<(String, u64), HashSet<u8>> = HashMap::new();
            let mut ref_pc_vals: HashMap<(String, u64), HashSet<u64>> = HashMap::new();
            let mut ref_abs_bytes: HashMap<u64, HashSet<u8>> = HashMap::new();
            for &(_, rr) in ref_traces {
                for i in 0..rr.ext_len() {
                    let Some(ev) = rr.get_ext(i) else {
                        break;
                    };
                    if ev.kind == ExtKind::MemRead as u8 {
                        let sz = (ev.size_or_reg as usize).clamp(1, 8);
                        let masked_val = ev.value & width_mask((sz * 8) as u8);
                        let raw = ev.value.to_le_bytes();
                        // 仅对非模块（堆/栈）读取记录 (module, rel_pc) 值集合，防止共享读指令上的 .rodata 常量污染堆动态判定
                        if resolve_mod_rel(rr, ev.addr).is_none() {
                            if let Some((mname, rel_pc)) = resolve_mod_rel(rr, ev.pc) {
                                ref_pc_vals
                                    .entry((mname, rel_pc))
                                    .or_default()
                                    .insert(masked_val);
                            }
                        }
                        for (b, &bv) in raw[..sz].iter().enumerate() {
                            let a = ev.addr.wrapping_add(b as u64);
                            if let Some((mname, rel_a)) = resolve_mod_rel(rr, a) {
                                ref_mod_bytes.entry((mname, rel_a)).or_default().insert(bv);
                            } else if rr.modules().is_empty() {
                                ref_abs_bytes.entry(a).or_default().insert(bv);
                            }
                        }
                    }
                }
            }

            let mut rescued_addrs: HashSet<u64> = HashSet::new();
            for i in 0..self.ext_len() {
                let Some(ev) = self.get_ext(i) else {
                    break;
                };
                if ev.kind != ExtKind::MemRead as u8 {
                    continue;
                }
                let sz = (ev.size_or_reg as usize).clamp(1, 8);
                let masked_val = ev.value & width_mask((sz * 8) as u8);
                let raw = ev.value.to_le_bytes();
                // 仅对无法映射到固定模块偏移的堆/栈动态地址回退使用 (module, rel_pc) 集合包含检查，
                // 避免循环/查表读取多个 .rodata 常量值时误伤常量折叠！
                let pc_val_unseen = resolve_mod_rel(self, ev.pc)
                    .and_then(|k| ref_pc_vals.get(&k))
                    .is_some_and(|vals| !vals.contains(&masked_val));
                for (b, &bv) in raw[..sz].iter().enumerate() {
                    let a = ev.addr.wrapping_add(b as u64);
                    if lifter.ever_written_mem.contains(&a) {
                        continue;
                    }
                    let mod_key = resolve_mod_rel(self, a);
                    let is_dynamic = if let Some(ref k) = mod_key {
                        ref_mod_bytes
                            .get(k)
                            .is_some_and(|vals| vals.iter().any(|&v| v != bv))
                    } else {
                        let abs_differs = self.modules().is_empty()
                            && ref_abs_bytes
                                .get(&a)
                                .is_some_and(|vals| vals.iter().any(|&v| v != bv));
                        abs_differs || pc_val_unseen
                    };
                    if is_dynamic {
                        lifter.ever_written_mem.insert(a);
                        rescued_addrs.insert(a);
                    }
                }
            }
            ref_dynamic_prevented = rescued_addrs.len();
            let labels: Vec<&str> = ref_traces.iter().map(|&(l, _)| l).collect();
            ref_trace_notes.push(format!(
                "refs=[{}] | prevented {} dynamic byte(s) from constant folding",
                labels.join(", "),
                ref_dynamic_prevented
            ));
        }

        if !self.is_empty() {
            // 若 Trace 头部记录了入口初始寄存器快照（如进程内混合引擎 `runidbg-zygisk`），先预装具体值，
            // 使符号提升后的 `arg_x0..arg_x7` 自动带有真实入口样本并可直接通过 bit-exact 自校验。
            for (reg_id, val) in self.initial_reg_snapshot() {
                if (reg_id as usize) < lifter.concrete_regs.len() {
                    lifter.concrete_regs[reg_id as usize].get_or_insert(val);
                }
            }
            let end_idx = anchor_idx.min(self.len() - 1);
            for idx in 0..=end_idx {
                let Some(rec) = self.get(idx) else {
                    break;
                };
                let seq = rec.seq_low32;
                let mem_evs = self.mem_events_for(idx);
                let post_deltas = self.reg_deltas_for(idx);

                // 先记录本条指令的 MemRead 具体值到 live_mem_bytes（及首次未写前的初始镜像 first_unread_init_bytes），
                // 使 lift_insn / load_sym_bytes_ex 即使遇到跨页/局部读也能逐字节拿到观测到的真实值。
                for ev in &mem_evs {
                    if ev.kind == ExtKind::MemRead as u8 {
                        let sz = (ev.size_or_reg as usize).clamp(1, 8);
                        let bytes = ev.value.to_le_bytes();
                        for (b, &byte) in bytes[..sz].iter().enumerate() {
                            let a = ev.addr.wrapping_add(b as u64);
                            lifter.live_mem_bytes.insert(a, byte);
                            if !lifter.is_written_so_far(a) {
                                first_unread_init_bytes.entry(a).or_insert(byte);
                            }
                        }
                    }
                }

                // 记录指令自身内存写具体值与曾被写入的地址集合（mem_events_for 已排除 HLE 合成写，
                // 避免在 hle_by_seq 之前提前改写 live_mem_bytes 导致重叠 memmove 双重移位！）
                for ev in &mem_evs {
                    if ev.kind == ExtKind::MemWrite as u8 {
                        let sz = (ev.size_or_reg as usize).clamp(1, 16);
                        for b in 0..sz {
                            let a = ev.addr.wrapping_add(b as u64);
                            lifter.ever_written_mem.insert(a);
                            if b < 8 {
                                let byte = ((ev.value >> (b * 8)) & 0xFF) as u8;
                                lifter.live_mem_bytes.insert(a, byte);
                            } else {
                                lifter.live_mem_bytes.remove(&a);
                            }
                        }
                    }
                }

                if idx >= stop_idx && slice_idxs.contains(&idx) {
                    if let Ok(insn) = bad64::decode(rec.opcode, rec.pc) {
                        lifter.lift_insn(idx, &insn, &mem_evs, &post_deltas);
                    }
                } else if idx >= stop_idx {
                    // 非切片指令覆写了曾经带符号的寄存器或内存时，必须清除脏符号状态！
                    for &(reg_id, _) in &post_deltas {
                        if (reg_id as usize) < 64 {
                            lifter.sym_regs[reg_id as usize] = None;
                            if reg_id >= 32 {
                                lifter.sym_vec_hi[(reg_id - 32) as usize] = None;
                            }
                        }
                    }
                    if let Ok(insn) = bad64::decode(rec.opcode, rec.pc) {
                        let mnem = insn.op().to_string().to_ascii_lowercase();
                        if !matches!(
                            mnem.as_str(),
                            "str"
                                | "stur"
                                | "strb"
                                | "sturb"
                                | "strh"
                                | "sturh"
                                | "stp"
                                | "stnp"
                                | "stlr"
                                | "stlrb"
                                | "stlrh"
                                | "st1"
                                | "cmp"
                                | "cmn"
                                | "tst"
                                | "cbz"
                                | "cbnz"
                                | "tbz"
                                | "tbnz"
                                | "b"
                                | "br"
                                | "ret"
                        ) && !mnem.starts_with("b.")
                        {
                            match insn.operands().first() {
                                Some(Operand::Reg { reg, .. }) => {
                                    if let Some(slot) = parse_reg_slot(reg.name()) {
                                        if (slot as usize) < 64 {
                                            lifter.sym_regs[slot as usize] = None;
                                            if slot >= 32 {
                                                lifter.sym_vec_hi[(slot - 32) as usize] = None;
                                            }
                                        }
                                    }
                                    // LDP/LDNP/LDPSW/LDXP/LDAXP 同时覆写 ops[1]
                                    if matches!(
                                        mnem.as_str(),
                                        "ldp" | "ldnp" | "ldpsw" | "ldxp" | "ldaxp"
                                    ) {
                                        if let Some(Operand::Reg { reg: r2, .. }) =
                                            insn.operands().get(1)
                                        {
                                            if let Some(slot2) = parse_reg_slot(r2.name()) {
                                                if (slot2 as usize) < 64 {
                                                    lifter.sym_regs[slot2 as usize] = None;
                                                    if slot2 >= 32 {
                                                        lifter.sym_vec_hi[(slot2 - 32) as usize] =
                                                            None;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                Some(Operand::MultiReg { regs, .. }) => {
                                    for r in regs.iter().flatten() {
                                        if let Some(slot) = parse_reg_slot(r.name()) {
                                            if (slot as usize) < 64 {
                                                lifter.sym_regs[slot as usize] = None;
                                                if slot >= 32 {
                                                    lifter.sym_vec_hi[(slot - 32) as usize] = None;
                                                }
                                            }
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    for ev in &mem_evs {
                        if ev.kind == ExtKind::MemWrite as u8 {
                            let sz = (ev.size_or_reg as usize).clamp(1, 16);
                            for b in 0..sz {
                                lifter.sym_mem.remove(&ev.addr.wrapping_add(b as u64));
                            }
                        }
                    }
                }
                // 本条指令执行完毕后递增被写字节的版本号（使后续写后读与写前符号严格隔离）
                for ev in &mem_evs {
                    if ev.kind == ExtKind::MemWrite as u8 {
                        let sz = (ev.size_or_reg as usize).clamp(1, 16);
                        for b in 0..sz {
                            lifter.bump_write_epoch(ev.addr.wrapping_add(b as u64));
                        }
                    }
                }
                if hle_by_seq.contains_key(&seq) {
                    // 按同 seq 内精确流顺序逐条同步符号态与具体内存镜像（确保链式 HLE 与重叠 memmove 严格顺序一致）
                    for (ev, synth_writes) in self.hle_events_with_writes_for(idx) {
                        if idx >= stop_idx {
                            lifter.apply_single_hle_event(&ev, &synth_writes);
                            // 外部熵源/时钟源 HLE：直接将 X0 提升为具名符号（如 rand_0 / time_0），并保留真实样本值！
                            if is_hle_entropy_or_time_reg(ev.op) && slice_idxs.contains(&idx) {
                                let sample = post_deltas
                                    .iter()
                                    .find(|&&(r, _)| r == 0)
                                    .map(|&(_, v)| v)
                                    .or(Some(ev.src));
                                let sym = lifter.alloc_entropy_sym(ev.op, 64, sample);
                                lifter.sym_regs[0] = Some(sym);
                            }
                        }
                        // 在推进 dst 写版本之前，先从 synth_writes 记录重叠 memmove/memcpy 的未写源初始字节
                        if matches!(ev.op, "memcpy" | "memmove" | "realloc_copy") {
                            for hw in &synth_writes {
                                let sz = (hw.size_or_reg as usize).clamp(1, 8);
                                let bytes = hw.value.to_le_bytes();
                                for (b, &byte) in bytes[..sz].iter().enumerate() {
                                    let a = hw.addr.wrapping_add(b as u64);
                                    if a >= ev.dst && a < ev.dst.saturating_add(ev.len) {
                                        let src_a = ev.src.wrapping_add(a - ev.dst);
                                        if !lifter.is_written_so_far(src_a) {
                                            first_unread_init_bytes.entry(src_a).or_insert(byte);
                                        }
                                    }
                                }
                            }
                        }
                        let mut hle_bumped_range: Option<(u64, u64)> = None;
                        match ev.op {
                            "memcpy" | "memmove" | "realloc_copy" => {
                                let len = ev.len.min(64 * 1024);
                                let snap: Vec<(u64, Option<u8>)> = (0..len)
                                    .map(|i| {
                                        let s = ev.src.wrapping_add(i);
                                        let val =
                                            lifter.live_mem_bytes.get(&s).copied().or_else(|| {
                                                (!lifter.ever_written_mem.contains(&s))
                                                    .then(|| lifter.lookup_rodata_byte(s))
                                                    .flatten()
                                            });
                                        (ev.dst.wrapping_add(i), val)
                                    })
                                    .collect();
                                for (d, v) in snap {
                                    lifter.bump_write_epoch(d);
                                    lifter.ever_written_mem.insert(d);
                                    if let Some(b) = v {
                                        lifter.live_mem_bytes.insert(d, b);
                                    } else {
                                        lifter.live_mem_bytes.remove(&d);
                                    }
                                }
                                if len > 0 {
                                    hle_bumped_range = Some((ev.dst, ev.dst.saturating_add(len)));
                                }
                            }
                            "memset" | "bzero" | "calloc_zero" => {
                                let len = ev.len.min(64 * 1024);
                                let fill = (ev.src & 0xFF) as u8;
                                for i in 0..len {
                                    let d = ev.dst.wrapping_add(i);
                                    lifter.bump_write_epoch(d);
                                    lifter.ever_written_mem.insert(d);
                                    lifter.live_mem_bytes.insert(d, fill);
                                }
                                if len > 0 {
                                    hle_bumped_range = Some((ev.dst, ev.dst.saturating_add(len)));
                                }
                            }
                            op if (is_hle_entropy_or_time_mem(op) || op == "time")
                                && ev.dst != 0
                                && ev.len > 0 =>
                            {
                                let len = ev.len.min(64 * 1024);
                                let first8 = ev.src.to_le_bytes();
                                for i in 0..len {
                                    let d = ev.dst.wrapping_add(i);
                                    // 先推进写版本再创建新 SymMemByte，确保同地址二次 gettimeofday/getrandom 绝不别名化
                                    lifter.bump_write_epoch(d);
                                    lifter.ever_written_mem.insert(d);
                                    if i < 8 {
                                        lifter.live_mem_bytes.insert(d, first8[i as usize]);
                                    } else {
                                        lifter.live_mem_bytes.remove(&d);
                                    }
                                    if idx >= stop_idx {
                                        if i < 8 && slice_idxs.contains(&idx) {
                                            let node = lifter
                                                .new_sym_mem_byte(d, Some(first8[i as usize]));
                                            lifter.sym_mem.insert(d, node);
                                        } else {
                                            // bytes >= 8（如 tv_usec/tv_nsec/getrandom[8..]）：清除旧 sym_mem 并标记为起源地址，
                                            // 令后续 LDR 从真实 MemRead 样本中以当前写版本延迟构造精确 SymMemByte！
                                            lifter.sym_mem.remove(&d);
                                            if slice_idxs.contains(&idx) {
                                                lifter.origin_mem_addrs.insert(d);
                                            }
                                        }
                                    }
                                }
                                hle_bumped_range = Some((ev.dst, ev.dst.saturating_add(len)));
                            }
                            _ => {}
                        }
                        for hw in synth_writes {
                            let sz = (hw.size_or_reg as usize).clamp(1, 8);
                            let bytes = hw.value.to_le_bytes();
                            for (b, &byte) in bytes[..sz].iter().enumerate() {
                                let a = hw.addr.wrapping_add(b as u64);
                                if hle_bumped_range.is_none_or(|(s, e)| a < s || a >= e) {
                                    lifter.bump_write_epoch(a);
                                }
                                lifter.ever_written_mem.insert(a);
                                lifter.live_mem_bytes.insert(a, byte);
                            }
                        }
                    }
                }
                lifter.update_concrete_from_step(idx);
            }
        }

        // 取出目标 Seed 对应的最终符号表达式（标量 1..8B 或多输出缓冲区 9..64B）与真实输出期望值
        let mut is_multi_buf = false;
        let output_len: usize;
        let mut chunks: Vec<OutputChunkSpec> = Vec::new();
        let mut expected_bytes_opt: Option<Vec<Option<u8>>> = None;

        match *seed {
            TaintSeed::Reg { reg_id } => {
                let sample = if (reg_id as usize) < 64 {
                    lifter.concrete_regs[reg_id as usize]
                } else {
                    None
                };
                let expr = if (reg_id as usize) < 64 {
                    lifter.sym_regs[reg_id as usize].unwrap_or_else(|| {
                        if let Some(v) = sample {
                            lifter.arena.c(v, 64)
                        } else {
                            lifter.arena.sym_reg(reg_id, 64, None)
                        }
                    })
                } else {
                    lifter.arena.c(0, 64)
                };
                let w = lifter.arena.width(expr);
                output_len = (w as usize).div_ceil(8).clamp(1, 8);
                let exp = sample.map(|v| v & width_mask(w));
                chunks.push(OutputChunkSpec {
                    byte_offset: 0,
                    byte_len: output_len,
                    root: expr,
                    expected: exp,
                    evaluated: None,
                });
            }
            TaintSeed::Mem { addr, len } => {
                let len = len.max(1);
                // 仅 1/2/4/8 字节走标量返回；3/5/6/7 及 >8 字节均走精确长度缓冲模式，避免向上取整多读未写尾字节产生伪 `in_k=[??]`
                if matches!(len, 1 | 2 | 4 | 8) {
                    let eff_len = len;
                    output_len = eff_len;
                    let mut exp_acc = 0u64;
                    let mut all_known = true;
                    for i in 0..eff_len {
                        let a = addr.wrapping_add(i as u64);
                        if let Some(b) = lifter.live_mem_bytes.get(&a).copied() {
                            exp_acc |= u64::from(b) << (i * 8);
                        } else {
                            all_known = false;
                        }
                    }
                    let exp = all_known.then_some(exp_acc);
                    let expr = lifter.load_sym_bytes_ex(addr, eff_len, exp, false);
                    chunks.push(OutputChunkSpec {
                        byte_offset: 0,
                        byte_len: eff_len,
                        root: expr,
                        expected: exp,
                        evaluated: None,
                    });
                } else {
                    is_multi_buf = true;
                    let eff_len = len.min(64);
                    output_len = eff_len;
                    let mut raw_exp_bytes = Vec::with_capacity(eff_len);
                    for i in 0..eff_len {
                        let a = addr.wrapping_add(i as u64);
                        raw_exp_bytes.push(lifter.live_mem_bytes.get(&a).copied());
                    }
                    expected_bytes_opt = Some(raw_exp_bytes);

                    let mut off = 0usize;
                    while off < eff_len {
                        let rem = eff_len - off;
                        let clen = if rem >= 8 {
                            8
                        } else if rem >= 4 {
                            4
                        } else if rem >= 2 {
                            2
                        } else {
                            1
                        };
                        let mut exp_acc = 0u64;
                        let mut all_known = true;
                        for b in 0..clen {
                            let a = addr.wrapping_add((off + b) as u64);
                            if let Some(val_b) = lifter.live_mem_bytes.get(&a).copied() {
                                exp_acc |= u64::from(val_b) << (b * 8);
                            } else {
                                all_known = false;
                            }
                        }
                        let exp = all_known.then_some(exp_acc);
                        let expr = lifter.load_sym_bytes_ex(
                            addr.wrapping_add(off as u64),
                            clen,
                            exp,
                            false,
                        );
                        chunks.push(OutputChunkSpec {
                            byte_offset: off,
                            byte_len: clen,
                            root: expr,
                            expected: exp,
                            evaluated: None,
                        });
                        off += clen;
                    }
                }
            }
        }

        // 提升结束后兜底回填仍为 `sample=None` 的符号内存字节：
        // 严格仅对「首次写入前创建（epoch == 0）」的节点回填 `first_unread_init_bytes`，防止写前旧值污染写后新建符号；
        // 对全 Trace 未曾写过的只读地址则回退只读 ELF `.rodata` 段。
        let rodata_segs = &lifter.rodata_segments;
        let ever_written = &lifter.ever_written_mem;
        let lookup_ro = |addr: u64| -> Option<u8> {
            for seg in rodata_segs {
                if addr >= seg.start {
                    if let Ok(off) = usize::try_from(addr - seg.start) {
                        if off < seg.data.len() {
                            return Some(seg.data[off]);
                        }
                    }
                }
            }
            None
        };
        for node in &mut lifter.arena.nodes {
            if let BvNode::SymMemByte {
                addr,
                epoch,
                sample,
            } = node
            {
                if sample.is_none() && *epoch == 0 {
                    if let Some(&b) = first_unread_init_bytes.get(addr) {
                        *sample = Some(b);
                        continue;
                    }
                    if !ever_written.contains(addr) {
                        if let Some(b) = lookup_ro(*addr) {
                            *sample = Some(b);
                        }
                    }
                }
            }
        }

        let raw_roots: Vec<NodeId> = chunks.iter().map(|c| c.root).collect();
        let raw_nodes = lifter.arena.count_reachable_many(&raw_roots);
        if opts.simplify {
            for ch in &mut chunks {
                ch.root = lifter.arena.simplify_root(ch.root);
            }
            // 将多字节打包的 `Or` 字节拼装块拆成逐字节 `out[off + i] = ...`（在 CSE 与 verify 之前完成，保持 100% 位精确）
            if is_multi_buf {
                let mut expanded = Vec::with_capacity(chunks.len() * 2);
                for ch in chunks {
                    if lifter.arena.is_byte_packed_or_tree(ch.root, ch.byte_len) {
                        for b in 0..ch.byte_len {
                            let byte_node = lifter.arena.extract(ch.root, (b * 8) as u8, 8);
                            let simp_byte = lifter.arena.simplify_root(byte_node);
                            let exp_b = ch.expected.map(|v| (v >> (b * 8)) & 0xFF);
                            expanded.push(OutputChunkSpec {
                                byte_offset: ch.byte_offset + b,
                                byte_len: 1,
                                root: simp_byte,
                                expected: exp_b,
                                evaluated: None,
                            });
                        }
                    } else {
                        expanded.push(ch);
                    }
                }
                chunks = expanded;
            }
        }
        // 标量模式下若是字节拼装 Or 树，同样在统计 simplified_nodes 与 verify 之前展开并逐字节自校验，
        // 确保最终输出的 `out[i] = ...` 表达式 100% 经过 bit-exact 验证。
        let single_packed_bytes: Option<Vec<NodeId>> = if !is_multi_buf
            && opts.simplify
            && chunks.len() == 1
            && lifter
                .arena
                .is_byte_packed_or_tree(chunks[0].root, chunks[0].byte_len)
        {
            let root = chunks[0].root;
            let n = chunks[0].byte_len;
            let mut bytes = Vec::with_capacity(n);
            for b in 0..n {
                let bn = lifter.arena.extract(root, (b * 8) as u8, 8);
                bytes.push(lifter.arena.simplify_root(bn));
            }
            Some(bytes)
        } else {
            None
        };

        let final_roots: Vec<NodeId> = if let Some(ref sb) = single_packed_bytes {
            sb.clone()
        } else {
            chunks.iter().map(|c| c.root).collect()
        };
        let simplified_nodes = lifter.arena.count_reachable_many(&final_roots);

        let mut any_mismatch = false;
        let mut all_verified = !chunks.is_empty();
        if let Some(ref sb) = single_packed_bytes {
            // 标量字节拼装展开模式：直接由逐字节 sb 驱动 evaluated_output / verified / smt2，保证 C 代码、自校验与 SMT2 严格一致
            let exp_opt = chunks.first().and_then(|c| c.expected);
            let mut packed_val = 0u64;
            let mut all_bytes_eval = !sb.is_empty();
            for (b, &bn) in sb.iter().enumerate() {
                match (exp_opt, lifter.arena.eval_sample(bn)) {
                    (Some(exp), Some(ev)) => {
                        let eb = ev & 0xFF;
                        packed_val |= eb << (b * 8);
                        if ((exp >> (b * 8)) & 0xFF) != eb {
                            any_mismatch = true;
                        }
                    }
                    (None, Some(ev)) => {
                        packed_val |= (ev & 0xFF) << (b * 8);
                        all_verified = false;
                    }
                    _ => {
                        all_bytes_eval = false;
                        all_verified = false;
                    }
                }
            }
            if let Some(ch0) = chunks.first_mut() {
                ch0.evaluated = all_bytes_eval.then_some(packed_val);
            }
        } else {
            for ch in &mut chunks {
                ch.evaluated = lifter.arena.eval_sample(ch.root);
                match (ch.expected, ch.evaluated) {
                    (Some(exp), Some(ev)) => {
                        let m = width_mask(lifter.arena.width(ch.root));
                        if (exp & m) != (ev & m) {
                            any_mismatch = true;
                        }
                    }
                    _ => {
                        all_verified = false;
                    }
                }
            }
        }
        let verified = if any_mismatch {
            Some(false)
        } else if all_verified {
            Some(true)
        } else {
            None
        };

        let expected_output = if is_multi_buf {
            None
        } else {
            chunks.first().and_then(|c| c.expected)
        };
        let evaluated_output = if is_multi_buf {
            None
        } else {
            chunks.first().and_then(|c| c.evaluated)
        };

        let expected_output_bytes_hex = if let Some(ref bytes) = expected_bytes_opt {
            if bytes.iter().any(Option::is_some) {
                let mut s = String::with_capacity(bytes.len() * 2);
                for b in bytes {
                    match b {
                        Some(v) => s.push_str(&format!("{v:02x}")),
                        None => s.push_str("??"),
                    }
                }
                Some(s)
            } else {
                None
            }
        } else {
            expected_output.map(|v| {
                let le = v.to_le_bytes();
                le[..output_len]
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>()
            })
        };

        let evaluated_output_bytes_hex = if chunks.iter().all(|c| c.evaluated.is_some()) {
            let mut s = String::with_capacity(output_len * 2);
            for ch in &chunks {
                let le = ch.evaluated.unwrap().to_le_bytes();
                for b in &le[..ch.byte_len] {
                    s.push_str(&format!("{b:02x}"));
                }
            }
            Some(s)
        } else {
            None
        };

        let (c_code, inputs, tables) = CCodeEmitter::emit_multi(
            &lifter.arena,
            &chunks,
            &EmitMeta {
                is_multi_buf,
                fn_name: &opts.function_name,
                expected_out: expected_output,
                eval_out: evaluated_output,
                expected_bytes_hex: expected_output_bytes_hex.as_deref(),
                eval_bytes_hex: evaluated_output_bytes_hex.as_deref(),
                verified,
                single_packed_bytes: single_packed_bytes.as_deref(),
            },
        );
        let smt2 = opts.emit_smt2.then(|| {
            if let Some(ref sb) = single_packed_bytes {
                let exp0 = chunks.first().and_then(|c| c.expected);
                let byte_chunks: Vec<OutputChunkSpec> = sb
                    .iter()
                    .enumerate()
                    .map(|(b, &bn)| OutputChunkSpec {
                        byte_offset: b,
                        byte_len: 1,
                        root: bn,
                        expected: exp0.map(|v| (v >> (b * 8)) & 0xFF),
                        evaluated: lifter.arena.eval_sample(bn),
                    })
                    .collect();
                emit_smt2_multi(&lifter.arena, &byte_chunks)
            } else {
                emit_smt2_multi(&lifter.arena, &chunks)
            }
        });

        let slice_insns = bwd.steps.len();
        let taint_steps = if opts.max_steps > 0 && bwd.steps.len() > opts.max_steps {
            bwd.steps[bwd.steps.len() - opts.max_steps..].to_vec()
        } else {
            bwd.steps
        };

        DecompileReport {
            seed_desc: bwd.seed_desc,
            anchor_idx: bwd.anchor_idx,
            stop_idx,
            scanned_insns: bwd.scanned_insns,
            slice_insns,
            raw_nodes,
            simplified_nodes,
            inputs,
            tables,
            origin_annotations: bwd.origin_annotations,
            output_len,
            expected_output,
            evaluated_output,
            expected_output_bytes_hex,
            evaluated_output_bytes_hex,
            verified,
            ref_dynamic_prevented,
            ref_trace_notes,
            c_code,
            smt2,
            taint_steps,
        }
    }
}
