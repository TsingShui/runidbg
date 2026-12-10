//! `good64` — 轻量、零依赖纯 Rust ARM64 (AArch64) 汇编器与 Inline Hook 重定位器
//!
//! 与反汇编器 `bad64` 互补，覆盖 Android ARM64 逆向 Patch、Shellcode 与 Inline Hook 实战中
//! 99% 高频 A64 指令（整数/位域/位反转/进位/长乘/条件选择与比较/扩展寄存器/完整与原子访存/
//! 系统寄存器与 PAC·BTI/标量 FP 与 S·D·Q 访存/高频 128-bit NEON 与 AES），并内置
//! PC 相对指令重定位器（[`relocate_instruction`] / [`relocate_instructions`]）。
//!
//! # 示例
//! ```
//! use runidbg_arm64_emu_tracer::good64::{assemble, encode_branch_trampoline};
//!
//! let code = assemble(
//!     "
//!     stp x29, x30, [sp, #-16]!
//!     mov x0, #0x12345678
//!     cbz x1, done
//!     add x0, x0, x1
//! done:
//!     ldp x29, x30, [sp], #16
//!     ret
//!     ",
//!     0x4000_1000,
//! ).unwrap();
//! assert_eq!(code.len() % 4, 0);
//!
//! let jmp = encode_branch_trampoline(0x4000_0000, 0x4000_1000);
//! assert_eq!(jmp.len(), 4);
//! ```

mod int;
mod parse;
mod reloc;
mod simd;

use std::collections::HashMap;

use anyhow::{anyhow, bail, Result};

use self::parse::{parse_expr, parse_imm, parse_reg, split_operands, Expr};

pub use self::reloc::{
    relocate_instruction, relocate_instructions, relocate_instructions_with_spans, RelocatedSpan,
};

// ============================================================================
// 1. 公共便捷 API 与 Inline Hook 跳板辅助
// ============================================================================

/// 将 ARM64 汇编文本汇编为小端字节流（`pc` 为首条指令所在虚拟地址）
pub fn assemble(source: &str, pc: u64) -> Result<Vec<u8>> {
    Assembler::assemble(source, pc)
}

/// 将 ARM64 汇编文本汇编为 32-bit 指令字序列（若含非 4 字节对齐的数据伪指令则报错）
pub fn assemble_words(source: &str, pc: u64) -> Result<Vec<u32>> {
    let bytes = assemble(source, pc)?;
    if !bytes.len().is_multiple_of(4) {
        bail!("汇编输出长度 {} 不是 4 字节对齐", bytes.len());
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect())
}

/// 经典 16 字节绝对跳转跳板：`ldr x16, #8; br x16; .quad target`（使用 IP0 寄存器 `x16`，符合 AAPCS64）
pub fn encode_abs_jump(target: u64) -> [u8; 16] {
    let mut out = [0u8; 16];
    // ldr x16, #8 (PC + 8 -> imm19 = 2): 0x5800_0050
    out[0..4].copy_from_slice(&0x5800_0050u32.to_le_bytes());
    // br x16: 0xD61F_0200
    out[4..8].copy_from_slice(&0xD61F_0200u32.to_le_bytes());
    out[8..16].copy_from_slice(&target.to_le_bytes());
    out
}

/// Inline Hook 跳转跳板生成器：
/// - `from_pc` 与 `target_pc` 4 字节对齐且距离在 `±128 MiB` 内 → 生成 **4 字节** `b target`
/// - 否则 → 生成 **16 字节** 绝对跳板 `ldr x16, #8; br x16; .quad target`
pub fn encode_branch_trampoline(from_pc: u64, target_pc: u64) -> Vec<u8> {
    if (from_pc & 3) == 0 && (target_pc & 3) == 0 {
        let delta = (target_pc as i128) - (from_pc as i128);
        if (-0x0800_0000..=0x07FF_FFFC).contains(&delta) {
            let imm26 = ((delta >> 2) as u32) & 0x03FF_FFFF;
            return (0x1400_0000u32 | imm26).to_le_bytes().to_vec();
        }
    }
    encode_abs_jump(target_pc).to_vec()
}

/// Inline Hook 调用跳板生成器：
/// - `from_pc` 与 `target_pc` 4 字节对齐且距离在 `±128 MiB` 内 → 生成 **4 字节** `bl target`
/// - 否则 → 生成 **20 字节** 自包含调用跳板：`ldr x16, #12; blr x16; b #12; .quad target`
pub fn encode_call_trampoline(from_pc: u64, target_pc: u64) -> Vec<u8> {
    if (from_pc & 3) == 0 && (target_pc & 3) == 0 {
        let delta = (target_pc as i128) - (from_pc as i128);
        if (-0x0800_0000..=0x07FF_FFFC).contains(&delta) {
            let imm26 = ((delta >> 2) as u32) & 0x03FF_FFFF;
            return (0x9400_0000u32 | imm26).to_le_bytes().to_vec();
        }
    }
    let mut out = Vec::with_capacity(20);
    out.extend_from_slice(&0x5800_0070u32.to_le_bytes());
    out.extend_from_slice(&0xD63F_0200u32.to_le_bytes());
    out.extend_from_slice(&0x1400_0003u32.to_le_bytes());
    out.extend_from_slice(&target_pc.to_le_bytes());
    out
}

/// 将任意 64-bit 立即数最优编码为 1–4 条 `MOVZ`/`MOVN`/`ORR`/`MOVK` 指令（用于 `Rd` = 0..=30）
pub fn encode_mov_imm64(rd: u8, imm: u64) -> Vec<u32> {
    encode_mov_imm(rd & 31, true, imm)
}

/// 将任意 32-bit 立即数最优编码为 1–2 条 `MOVZ`/`MOVN`/`ORR`/`MOVK` 指令（用于 `Wd` = 0..=30）
pub fn encode_mov_imm32(rd: u8, imm: u32) -> Vec<u32> {
    encode_mov_imm(rd & 31, false, u64::from(imm))
}

pub(crate) fn encode_mov_imm(rd: u8, is_64: bool, val: u64) -> Vec<u32> {
    let sf = u32::from(is_64) << 31;
    let rd32 = u32::from(rd & 31);
    let masked = if is_64 { val } else { val & 0xFFFF_FFFF };

    let chunks = if is_64 { 4usize } else { 2usize };
    let mut nonzero = Vec::with_capacity(chunks);
    let mut nonffff = Vec::with_capacity(chunks);
    for hw in 0..chunks {
        let part = ((masked >> (hw * 16)) & 0xFFFF) as u32;
        if part != 0 {
            nonzero.push((hw as u32, part));
        }
        if part != 0xFFFF {
            nonffff.push((hw as u32, part));
        }
    }

    if nonzero.is_empty() {
        return vec![sf | 0x5280_0000 | rd32];
    }
    if nonzero.len() == 1 {
        let (hw, part) = nonzero[0];
        return vec![sf | 0x5280_0000 | (hw << 21) | (part << 5) | rd32];
    }
    if nonffff.is_empty() {
        return vec![sf | 0x1280_0000 | rd32];
    }
    if nonffff.len() == 1 {
        let (hw, part) = nonffff[0];
        let inv = (!part) & 0xFFFF;
        return vec![sf | 0x1280_0000 | (hw << 21) | (inv << 5) | rd32];
    }
    // 注意：ORR (immediate) 的 Rd=31 编码为 SP/WSP 而非 XZR/WZR，必须排除 rd32 == 31 以免破坏栈指针！
    if rd32 != 31 {
        if let Some((n, immr, imms)) = encode_logical_imm(masked, is_64) {
            return vec![
                sf | 0x3200_03E0
                    | (u32::from(n) << 22)
                    | (u32::from(immr) << 16)
                    | (u32::from(imms) << 10)
                    | rd32,
            ];
        }
    }

    if nonffff.len() < nonzero.len() {
        let mut out = Vec::with_capacity(nonffff.len());
        let (hw0, part0) = nonffff[0];
        let inv0 = (!part0) & 0xFFFF;
        out.push(sf | 0x1280_0000 | (hw0 << 21) | (inv0 << 5) | rd32);
        for &(hw, part) in &nonffff[1..] {
            out.push(sf | 0x7280_0000 | (hw << 21) | (part << 5) | rd32);
        }
        out
    } else {
        let mut out = Vec::with_capacity(nonzero.len());
        let (hw0, part0) = nonzero[0];
        out.push(sf | 0x5280_0000 | (hw0 << 21) | (part0 << 5) | rd32);
        for &(hw, part) in &nonzero[1..] {
            out.push(sf | 0x7280_0000 | (hw << 21) | (part << 5) | rd32);
        }
        out
    }
}

/// 将 32/64 位整数编码为 ARM64 逻辑立即数 `(N, immr, imms)`（不符合位掩码规则则返回 `None`）
pub fn encode_logical_imm(val: u64, is_64: bool) -> Option<(u8, u8, u8)> {
    let reg_size = if is_64 { 64u32 } else { 32u32 };
    let val = if is_64 { val } else { val & 0xFFFF_FFFF };
    let all_ones = if is_64 { u64::MAX } else { 0xFFFF_FFFF };
    if val == 0 || val == all_ones {
        return None;
    }

    let mut esize = reg_size;
    let mut pattern = val;
    while esize > 2 {
        let half = esize / 2;
        let mask = (1u64 << half) - 1;
        let lo = pattern & mask;
        let hi = (pattern >> half) & mask;
        if lo == hi {
            esize = half;
            pattern = lo;
        } else {
            break;
        }
    }

    let elem_mask = if esize == 64 {
        u64::MAX
    } else {
        (1u64 << esize) - 1
    };
    let p = pattern & elem_mask;
    let ones = p.count_ones();
    if ones == 0 || ones == esize {
        return None;
    }

    let mut rot = 0u32;
    let target = (1u64 << ones) - 1;
    let mut found = false;
    for r in 0..esize {
        let rotated = if r == 0 {
            target
        } else {
            ((target << r) | (target >> (esize - r))) & elem_mask
        };
        if rotated == p {
            rot = if r == 0 { 0 } else { esize - r };
            found = true;
            break;
        }
    }
    if !found {
        return None;
    }

    let n = u8::from(esize == 64);
    let immr = rot as u8;
    let size_prefix = if esize == 64 {
        0u8
    } else {
        ((!(esize * 2 - 1)) & 0x3F) as u8
    };
    let imms = size_prefix | ((ones - 1) as u8);
    Some((n, immr, imms))
}

// ============================================================================
// 2. 编程式流式编码器 Arm64Emitter
// ============================================================================

/// 轻量编程式 ARM64 指令发射器（直接输出小端机器码）
#[derive(Debug, Clone)]
pub struct Arm64Emitter {
    base_pc: u64,
    bytes: Vec<u8>,
}

impl Arm64Emitter {
    pub fn new(base_pc: u64) -> Self {
        Self {
            base_pc,
            bytes: Vec::new(),
        }
    }

    #[inline]
    pub fn pc(&self) -> u64 {
        self.base_pc.wrapping_add(self.bytes.len() as u64)
    }

    #[inline]
    pub fn emit_u32(&mut self, word: u32) -> &mut Self {
        self.bytes.extend_from_slice(&word.to_le_bytes());
        self
    }

    #[inline]
    pub fn emit_u64(&mut self, val: u64) -> &mut Self {
        self.bytes.extend_from_slice(&val.to_le_bytes());
        self
    }

    #[inline]
    pub fn nop(&mut self) -> &mut Self {
        self.emit_u32(0xD503_201F)
    }

    #[inline]
    pub fn ret(&mut self) -> &mut Self {
        self.emit_u32(0xD65F_03C0)
    }

    #[inline]
    pub fn br(&mut self, rn: u8) -> &mut Self {
        self.emit_u32(0xD61F_0000 | (u32::from(rn & 31) << 5))
    }

    #[inline]
    pub fn blr(&mut self, rn: u8) -> &mut Self {
        self.emit_u32(0xD63F_0000 | (u32::from(rn & 31) << 5))
    }

    #[inline]
    pub fn svc(&mut self, imm16: u16) -> &mut Self {
        self.emit_u32(0xD400_0001 | (u32::from(imm16) << 5))
    }

    #[inline]
    pub fn brk(&mut self, imm16: u16) -> &mut Self {
        self.emit_u32(0xD420_0000 | (u32::from(imm16) << 5))
    }

    pub fn mov_imm64(&mut self, rd: u8, imm: u64) -> &mut Self {
        for w in encode_mov_imm64(rd, imm) {
            self.emit_u32(w);
        }
        self
    }

    pub fn branch_to(&mut self, target: u64) -> &mut Self {
        let code = encode_branch_trampoline(self.pc(), target);
        self.bytes.extend_from_slice(&code);
        self
    }

    pub fn call_to(&mut self, target: u64) -> &mut Self {
        let code = encode_call_trampoline(self.pc(), target);
        self.bytes.extend_from_slice(&code);
        self
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }
}

// ============================================================================
// 3. 两遍汇编驱动
// ============================================================================

#[derive(Debug, Clone)]
enum Statement {
    Insn {
        mnemonic: String,
        operands: Vec<String>,
        line: usize,
    },
    Data {
        elem_size: usize,
        items: Vec<Expr>,
        line: usize,
    },
}

struct Assembler;

impl Assembler {
    fn assemble(source: &str, base_pc: u64) -> Result<Vec<u8>> {
        let mut stmts: Vec<(u64, usize, Statement)> = Vec::new();
        let mut labels: HashMap<String, u64> = HashMap::new();
        let mut cur_pc = base_pc;

        for (line_idx, raw_line) in source.lines().enumerate() {
            let line_no = line_idx + 1;
            let stripped = strip_line_comment(raw_line);
            for raw_stmt in stripped.split(';') {
                let mut part = raw_stmt.trim();
                if part.is_empty() {
                    continue;
                }
                while let Some((lbl, rest)) = split_leading_label(part) {
                    if labels.insert(lbl.to_string(), cur_pc).is_some() {
                        bail!("第 {line_no} 行: 重复定义的标签 '{lbl}'");
                    }
                    part = rest.trim();
                    if part.is_empty() {
                        break;
                    }
                }
                if part.is_empty() {
                    continue;
                }

                let stmt = parse_statement(part, line_no)?;
                let sz = measure_statement(&stmt)
                    .map_err(|e| anyhow!("第 {line_no} 行长度计算失败: {e}"))?;
                stmts.push((cur_pc, sz, stmt));
                cur_pc = cur_pc.wrapping_add(sz as u64);
            }
        }

        let mut out = Vec::with_capacity((cur_pc.wrapping_sub(base_pc)) as usize);
        for (pc, expected_sz, stmt) in &stmts {
            match stmt {
                Statement::Data {
                    elem_size,
                    items,
                    line,
                } => {
                    for expr in items {
                        let val = expr
                            .eval_addr(&labels)
                            .map_err(|e| anyhow!("第 {line} 行数据伪指令错误: {e}"))?;
                        match elem_size {
                            1 => out.push(val as u8),
                            2 => out.extend_from_slice(&(val as u16).to_le_bytes()),
                            4 => out.extend_from_slice(&(val as u32).to_le_bytes()),
                            8 => out.extend_from_slice(&val.to_le_bytes()),
                            _ => unreachable!(),
                        }
                    }
                }
                Statement::Insn {
                    mnemonic,
                    operands,
                    line,
                } => {
                    let words = encode_instruction(mnemonic, operands, *pc, &labels)
                        .map_err(|e| anyhow!("第 {line} 行 `{mnemonic}` 汇编失败: {e}"))?;
                    if words.len() * 4 != *expected_sz {
                        bail!(
                            "内部一致性错误：第 {line} 行 `{mnemonic}` 两遍长度不一致（预测 {}B，实际 {}B）",
                            expected_sz,
                            words.len() * 4
                        );
                    }
                    for w in words {
                        out.extend_from_slice(&w.to_le_bytes());
                    }
                }
            }
        }
        Ok(out)
    }
}

fn strip_line_comment(line: &str) -> &str {
    let s = line.split("//").next().unwrap_or(line);
    let trimmed = s.trim_start();
    if trimmed.starts_with('@') {
        ""
    } else {
        s
    }
}

fn split_leading_label(s: &str) -> Option<(&str, &str)> {
    let colon = s.find(':')?;
    let head = &s[..colon];
    if head.is_empty()
        || head.as_bytes()[0].is_ascii_digit()
        || head.contains(char::is_whitespace)
        || head.contains('[')
    {
        return None;
    }
    if head
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.' || b == b'$')
    {
        Some((head, &s[colon + 1..]))
    } else {
        None
    }
}

fn parse_statement(text: &str, line: usize) -> Result<Statement> {
    let (mnem_raw, rest) = match text.find(char::is_whitespace) {
        Some(idx) => (&text[..idx], text[idx..].trim()),
        None => (text, ""),
    };
    let mnemonic = mnem_raw.to_ascii_lowercase();
    let operands = split_operands(rest)?;

    let elem_size = match mnemonic.as_str() {
        ".byte" | ".1byte" => Some(1),
        ".hword" | ".short" | ".2byte" => Some(2),
        ".word" | ".4byte" | ".long" => Some(4),
        ".quad" | ".8byte" | ".xword" => Some(8),
        _ => None,
    };
    if let Some(elem_size) = elem_size {
        if operands.is_empty() {
            bail!("第 {line} 行: `{mnemonic}` 至少需要一个数据项");
        }
        let mut items = Vec::with_capacity(operands.len());
        for op in &operands {
            items.push(parse_expr(op)?);
        }
        return Ok(Statement::Data {
            elem_size,
            items,
            line,
        });
    }

    Ok(Statement::Insn {
        mnemonic,
        operands,
        line,
    })
}

fn measure_statement(stmt: &Statement) -> Result<usize> {
    match stmt {
        Statement::Data {
            elem_size, items, ..
        } => Ok(elem_size * items.len()),
        Statement::Insn {
            mnemonic, operands, ..
        } => {
            if mnemonic == "mov" && operands.len() == 2 {
                if let Some(rd) = parse_reg(&operands[0]) {
                    if parse_reg(&operands[1]).is_none()
                        && parse::parse_vec_elem(&operands[1]).is_none()
                    {
                        let imm = parse_imm(&operands[1])?;
                        let val = parse::check_int_range(imm, rd.is_64, "mov #imm")?;
                        let words = encode_mov_imm(rd.num, rd.is_64, val);
                        return Ok(words.len() * 4);
                    }
                }
            }
            Ok(4)
        }
    }
}

fn encode_instruction(
    mnemonic: &str,
    ops: &[String],
    pc: u64,
    labels: &HashMap<String, u64>,
) -> Result<Vec<u32>> {
    if let Some(words) = int::encode_int_instruction(mnemonic, ops, pc, labels)? {
        return Ok(words);
    }
    if let Some(words) = simd::encode_simd_instruction(mnemonic, ops)? {
        return Ok(words);
    }
    bail!("good64 暂不支持指令 '{mnemonic}'")
}
