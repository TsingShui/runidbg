use super::fast_cache::FULL_REG_MASK;

/// `TraceLevel::Full` 内存回调的 PC 归属快速判定模式
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum MemCheckMode {
    /// 上一条已记录指令为纯分支 / 纯 ALU / 纯 FP-SIMD（绝不触发访存），任意内存回调必来自未追踪代码 -> 零 FFI 短路拒绝
    Deny = 0,
    /// 上一条已记录指令为访存指令，且顺序后继 `last_pc + 4` 同样受追踪、未发生外部状态变更 -> 零 FFI 直接放行
    DirectAllow = 1,
    /// 保守模式：读取 `PC` 并严格比对 `cur_pc == last_pc`
    CheckPc = 2,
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
pub(super) fn is_cache_sync_insn(opcode: u32) -> bool {
    // ISB: 1101 0101 0000 0011 0011 CRm 110 11111
    (opcode & 0xFFFF_F0FF) == 0xD503_30DF
        // SYS (含 IC / DC / AT / TLBI): 1101 0101 0000 1...
        || (opcode & 0xFFF8_0000) == 0xD508_0000
}
