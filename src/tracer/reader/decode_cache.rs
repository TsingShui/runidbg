use crate::tracer::record::{format_ascii_hint, format_reg_name};


const DECODED_INSN_CACHE_SIZE: usize = 16_384;
const DECODED_INSN_CACHE_MASK: usize = DECODED_INSN_CACHE_SIZE - 1;

#[derive(Clone)]
struct DecodedInsnSlot {
    pc: u64,
    opcode: u32,
    valid: bool,
    decoded: Option<bad64::Instruction>,
    disasm: Option<String>,
    gpr_write_mask: Option<u32>,
}

impl DecodedInsnSlot {
    const EMPTY: Self = Self {
        pc: 0,
        opcode: 0,
        valid: false,
        decoded: None,
        disasm: None,
        gpr_write_mask: None,
    };
}

/// 离线分析热循环专用的直接映射 `(pc, opcode) -> bad64::Instruction` 解码缓存（16,384 槽，堆分配、函数局部持有）。
///
/// 避免在 `dump` / `identify_trace_functions` / `insn_writes_gpr` 等热点循环中对相同循环体反复调用 `bad64::decode`，
/// 同时不在 `TraceReader` 上引入 `RefCell`，保持 `TraceReader` 严格 `Send + Sync`。
pub(crate) struct DecodedInsnCache {
    slots: Box<[DecodedInsnSlot]>,
}

impl DecodedInsnCache {
    pub(crate) fn new() -> Self {
        Self {
            slots: vec![DecodedInsnSlot::EMPTY; DECODED_INSN_CACHE_SIZE].into_boxed_slice(),
        }
    }

    #[inline(always)]
    fn slot_index(pc: u64) -> usize {
        (((pc >> 2) ^ (pc >> 16)) as usize) & DECODED_INSN_CACHE_MASK
    }

    #[inline]
    fn ensure_slot(&mut self, opcode: u32, pc: u64) -> &mut DecodedInsnSlot {
        let idx = Self::slot_index(pc);
        let slot = &mut self.slots[idx];
        if !slot.valid || slot.pc != pc || slot.opcode != opcode {
            slot.pc = pc;
            slot.opcode = opcode;
            slot.valid = true;
            slot.decoded = bad64::decode(opcode, pc).ok();
            slot.disasm = None;
            slot.gpr_write_mask = None;
        }
        slot
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn decode(&mut self, opcode: u32, pc: u64) -> Option<&bad64::Instruction> {
        self.ensure_slot(opcode, pc).decoded.as_ref()
    }

    #[inline]
    pub(crate) fn disasm(&mut self, opcode: u32, pc: u64) -> &str {
        let slot = self.ensure_slot(opcode, pc);
        slot.disasm.get_or_insert_with(|| match &slot.decoded {
            Some(insn) => insn.to_string(),
            None => format!(".word 0x{opcode:08x}"),
        })
    }

    /// 格式化单条离线反汇编行（复用缓存的 `bad64` 反汇编结果）
    pub(crate) fn format_instruction_with_options(
        &mut self,
        pc: u64,
        opcode: u32,
        reg_delta: Option<(u8, u64)>,
        show_opcode: bool,
    ) -> String {
        let disasm = self.disasm(opcode, pc);
        let op_part = if show_opcode {
            format!(" [{opcode:08x}]")
        } else {
            String::new()
        };
        if let Some((reg_id, reg_val)) = reg_delta {
            let reg_name = format_reg_name(reg_id);
            let hint = format_ascii_hint(reg_val, 8).unwrap_or_default();
            format!("0x{pc:016x}{op_part}: {disasm:<32} ; {reg_name} <- 0x{reg_val:016x}{hint}")
        } else {
            format!("0x{pc:016x}{op_part}: {disasm}")
        }
    }

    /// 缓存计算通用寄存器写掩码（bit 0..=30 = X0..=X30），供 `analysis.rs` 的 `insn_writes_gpr` 热循环复用
    #[inline]
    pub(crate) fn gpr_write_mask_x0_30(&mut self, opcode: u32, pc: u64) -> u32 {
        let slot = self.ensure_slot(opcode, pc);
        if let Some(mask) = slot.gpr_write_mask {
            return mask;
        }
        let mask = compute_cached_gpr_write_mask(slot.decoded.as_ref());
        slot.gpr_write_mask = Some(mask);
        mask
    }
}

#[inline]
fn cached_bad64_gpr_index(r: bad64::Reg) -> Option<u8> {
    let name = r.name();
    let bytes = name.as_bytes();
    if bytes.len() < 2 {
        return None;
    }
    match bytes[0] {
        b'x' | b'X' | b'w' | b'W' => {
            let num: u8 = name[1..].parse().ok()?;
            (num < 31).then_some(num)
        }
        _ => None,
    }
}

fn compute_cached_gpr_write_mask(decoded: Option<&bad64::Instruction>) -> u32 {
    let Some(insn) = decoded else {
        return 0x7FFF_FFFF;
    };
    let mnem = insn.op().mnem();
    let ops = insn.operands();
    if ops.is_empty() {
        return 0;
    }
    let is_store_exclusive = mnem.starts_with("stxr")
        || mnem.starts_with("stlxr")
        || mnem.starts_with("stxp")
        || mnem.starts_with("stlxp");
    let is_plain_store = mnem.starts_with("st") && !is_store_exclusive;
    let is_no_dest = matches!(
        mnem,
        "cmp"
            | "cmn"
            | "tst"
            | "ccmp"
            | "ccmn"
            | "cbz"
            | "cbnz"
            | "tbz"
            | "tbnz"
            | "prfm"
            | "b"
            | "br"
            | "blr"
            | "ret"
            | "bl"
            | "braa"
            | "brab"
            | "braaz"
            | "brabz"
            | "blraa"
            | "blrab"
            | "blraaz"
            | "blrabz"
            | "retaa"
            | "retab"
    ) || mnem.starts_with("b.");

    let mut mask = 0u32;
    for o in ops {
        match o {
            bad64::Operand::MemPreIdx { reg: mr, .. }
            | bad64::Operand::MemPostIdxImm { reg: mr, .. } => {
                if let Some(r) = cached_bad64_gpr_index(*mr) {
                    mask |= 1u32 << r;
                }
            }
            bad64::Operand::MemPostIdxReg(regs) => {
                if let Some(r) = cached_bad64_gpr_index(regs[0]) {
                    mask |= 1u32 << r;
                }
            }
            _ => {}
        }
    }
    if is_plain_store || is_no_dest {
        return mask;
    }
    let is_lse_rmw = mnem.starts_with("swp")
        || mnem.starts_with("ldadd")
        || mnem.starts_with("ldclr")
        || mnem.starts_with("ldeor")
        || mnem.starts_with("ldset")
        || mnem.starts_with("ldsmax")
        || mnem.starts_with("ldsmin")
        || mnem.starts_with("ldumax")
        || mnem.starts_with("ldumin");
    if is_lse_rmw {
        if let Some(bad64::Operand::Reg { reg: r, .. }) = ops.get(1) {
            if let Some(idx) = cached_bad64_gpr_index(*r) {
                mask |= 1u32 << idx;
            }
        }
        return mask;
    }
    let dest_count = if mnem.starts_with("ldp")
        || mnem.starts_with("ldnp")
        || mnem.starts_with("ldxp")
        || mnem.starts_with("ldaxp")
        || mnem.starts_with("casp")
    {
        2.min(ops.len())
    } else {
        1
    };
    for o in &ops[..dest_count] {
        if let bad64::Operand::Reg { reg: r, .. } = o {
            if let Some(idx) = cached_bad64_gpr_index(*r) {
                mask |= 1u32 << idx;
            }
        }
    }
    mask
}
