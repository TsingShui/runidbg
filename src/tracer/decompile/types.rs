use std::collections::{BTreeMap, HashMap};

use crate::loader::elf::prepare_elf_bytes;
use crate::tracer::reader::TraceReader;
use crate::tracer::taint::TaintStep;

// ============================================================================
// 1. 公共配置与输出报告类型
// ============================================================================

/// 只读 ELF 内存段镜像（供 `decompile --fold-rodata --elf` 直接读取只读段字节参与常量折叠与自校验回填）
#[derive(Debug, Clone)]
pub struct RodataSegment {
    pub start: u64,
    pub data: Vec<u8>,
}

/// 从 ELF 文件加载所有不可写 (`PF_W == 0`) 的 `PT_LOAD` 只读段映射到运行时 `base_addr`
pub fn load_elf_rodata_segments(
    elf_path: &std::path::Path,
    base_addr: u64,
) -> crate::error::EmuResult<Vec<RodataSegment>> {
    const MAX_RODATA_SEG_BYTES: usize = 64 * 1024 * 1024;
    let bytes = std::fs::read(elf_path)?;
    let prepared = prepare_elf_bytes(&bytes);
    let elf = goblin::elf::Elf::parse(&prepared)
        .map_err(|e| crate::error::EmuError::InvalidElf(format!("解析 ELF 失败: {e}")))?;
    let min_vaddr = elf
        .program_headers
        .iter()
        .filter(|ph| ph.p_type == goblin::elf::program_header::PT_LOAD && ph.p_memsz > 0)
        .map(|ph| ph.p_vaddr & !0xFFF)
        .min()
        .unwrap_or(0);
    let mut segs = Vec::new();
    for ph in &elf.program_headers {
        if ph.p_type != goblin::elf::program_header::PT_LOAD {
            continue;
        }
        if (ph.p_flags & goblin::elf::program_header::PF_W) != 0 || ph.p_memsz == 0 {
            continue;
        }
        let Ok(f_off) = usize::try_from(ph.p_offset) else {
            continue;
        };
        let mem_sz = usize::try_from(ph.p_memsz)
            .unwrap_or(usize::MAX)
            .min(MAX_RODATA_SEG_BYTES);
        let f_sz = usize::try_from(ph.p_filesz)
            .unwrap_or(usize::MAX)
            .min(mem_sz);
        let mut data = if f_sz > 0 && f_off < bytes.len() {
            let end = f_off.saturating_add(f_sz).min(bytes.len());
            bytes[f_off..end].to_vec()
        } else {
            Vec::new()
        };
        if data.len() < mem_sz {
            data.resize(mem_sz, 0);
        }
        if !data.is_empty() {
            let start = base_addr.wrapping_add(ph.p_vaddr.wrapping_sub(min_vaddr));
            segs.push(RodataSegment { start, data });
        }
    }
    Ok(segs)
}

/// 为给定 ELF 文件解析运行时加载基址（优先显式 `@base` -> 按模块 basename 精确匹配 -> 子串匹配 -> 显式 `--base` -> 非 PIE `ET_EXEC` `min_vaddr` -> 单模块回退 -> 无模块表时的归档基址）
pub fn resolve_elf_rodata_base(
    elf_path: &std::path::Path,
    base_override: Option<u64>,
    explicit_base: Option<u64>,
    reader: &TraceReader,
) -> Option<u64> {
    base_override
        .or_else(|| {
            let fname = elf_path.file_name()?.to_str()?;
            reader
                .modules()
                .iter()
                .find(|m| m.basename().eq_ignore_ascii_case(fname))
                .or_else(|| {
                    let lo = fname.to_ascii_lowercase();
                    reader
                        .modules()
                        .iter()
                        .find(|m| m.basename().to_ascii_lowercase().contains(&lo))
                })
                .map(|m| m.base)
        })
        .or(explicit_base)
        .or_else(|| {
            let bytes = std::fs::read(elf_path).ok()?;
            let prepared = prepare_elf_bytes(&bytes);
            let elf = goblin::elf::Elf::parse(&prepared).ok()?;
            if elf.header.e_type == goblin::elf::header::ET_EXEC {
                elf.program_headers
                    .iter()
                    .filter(|ph| {
                        ph.p_type == goblin::elf::program_header::PT_LOAD && ph.p_memsz > 0
                    })
                    .map(|ph| ph.p_vaddr & !0xFFF)
                    .min()
                    .filter(|&v| v != 0)
            } else {
                None
            }
        })
        .or_else(|| (reader.modules().len() == 1).then(|| reader.modules()[0].base))
        .or_else(|| {
            reader
                .modules()
                .is_empty()
                .then(|| reader.archive_base_addr())
                .flatten()
        })
}

/// 动态污点切片反编译（伪 C / SMT-LIB2）选项
#[derive(Debug, Clone)]
pub struct DecompileOptions {
    /// 观测点指令下标（默认最后一条指令）
    pub anchor_idx: Option<usize>,
    /// 切片起点下界（含该指令；等价 CLI `--from-seq`），可将任意单轮循环/子阶段边界提升为符号输入
    pub from_idx: Option<usize>,
    /// 命中这些 PC 时停止反向回溯（把该边界处的寄存器/内存直接提升为符号输入参数）
    pub stop_at_pcs: Vec<u64>,
    /// 命中读取这些内存区间 `(addr, len)` 时直接钉死为符号输入参数，不再追寻更早写入
    pub stop_mem_ranges: Vec<(u64, usize)>,
    /// 将整个 Trace 中从未被写入过的只读内存（如 `.rodata` / VM 字节码）直接折叠为常量（默认 false）
    pub fold_rodata: bool,
    /// 最大反向扫描指令数（0 表示不限）
    pub max_insns: usize,
    /// 最大切片步数（默认 4096）
    pub max_steps: usize,
    /// 是否追踪访存变址（如 S-Box 查表 `LDRB Wd, [Xtable, Xidx]`，默认 true）
    pub track_mem_index: bool,
    /// 是否追踪 SP 本身（默认 false）
    pub track_sp: bool,
    /// 生成的 C 函数名称（默认 `"decompiled_slice"`）
    pub function_name: String,
    /// 是否执行代数/旋转/MBA/字节重装化简（默认 true）
    pub simplify: bool,
    /// 是否额外导出标准 `QF_BV` SMT-LIB2 文本（默认 false）
    pub emit_smt2: bool,
    /// 可选初始寄存器具体值（用于在 `idx == 0` 即读未改写参数寄存器时启用数值自校验）
    pub initial_regs: HashMap<u8, u64>,
    /// 可选只读段镜像（配合 `--fold-rodata` 与 `--elf`，自动读取只读段字节参与常量折叠与自校验回填）
    pub rodata_segments: Vec<RodataSegment>,
}

impl Default for DecompileOptions {
    fn default() -> Self {
        Self {
            anchor_idx: None,
            from_idx: None,
            stop_at_pcs: Vec::new(),
            stop_mem_ranges: Vec::new(),
            fold_rodata: false,
            max_insns: 0,
            max_steps: 4096,
            track_mem_index: true,
            track_sp: false,
            function_name: "decompiled_slice".to_string(),
            simplify: true,
            emit_smt2: false,
            initial_regs: HashMap::new(),
            rodata_segments: Vec::new(),
        }
    }
}

/// 切片识别出的符号输入参数
#[derive(Debug, Clone)]
pub struct DecompiledInput {
    pub name: String,
    /// `"reg"` 或 `"mem"`
    pub kind: &'static str,
    pub addr: Option<u64>,
    pub width_bytes: usize,
    pub sample_hex: Option<String>,
}

/// 切片识别出的只读查找表（如 S-Box / 常量表）
#[derive(Debug, Clone)]
pub struct DecompiledTable {
    pub name: String,
    pub base_addr: u64,
    pub elem_bytes: u8,
    /// 本次 Trace 中观测到的 `(index -> value)` 查表样本
    pub observed_entries: BTreeMap<u64, u64>,
}

/// 动态污点切片反编译结果报告
#[derive(Debug, Clone)]
pub struct DecompileReport {
    pub seed_desc: String,
    pub anchor_idx: usize,
    pub stop_idx: usize,
    pub scanned_insns: usize,
    pub slice_insns: usize,
    pub raw_nodes: usize,
    pub simplified_nodes: usize,
    pub inputs: Vec<DecompiledInput>,
    pub tables: Vec<DecompiledTable>,
    pub origin_annotations: Vec<String>,
    /// 目标输出字节宽（标量 1/2/4/8B，多输出缓冲区模式为 `9..=64`B）
    pub output_len: usize,
    pub expected_output: Option<u64>,
    pub evaluated_output: Option<u64>,
    /// 多输出缓冲区模式下的完整十六进制期望字节串（按地址升序）
    pub expected_output_bytes_hex: Option<String>,
    /// 多输出缓冲区模式下的完整十六进制求值字节串（按地址升序）
    pub evaluated_output_bytes_hex: Option<String>,
    /// `Some(true)` = 化简后表达式在 Trace 真实输入上与真实输出逐 bit 一致
    pub verified: Option<bool>,
    /// 经由多样本参考轨迹拦截而避免被 `--fold-rodata` 误折成常量的动态字节数
    pub ref_dynamic_prevented: usize,
    /// 多样本参考轨迹交叉校验说明
    pub ref_trace_notes: Vec<String>,
    pub c_code: String,
    pub smt2: Option<String>,
    pub taint_steps: Vec<TaintStep>,
}

impl DecompileReport {
    pub fn format_summary(&self) -> String {
        let mut out = String::new();
        let verify_str = match self.verified {
            Some(true) => "PASS (bit-exact)",
            Some(false) => "MISMATCH",
            None => "UNCHECKED (部分符号输入未在 Trace 中观测到具体初始值或含 Opaque 指令)",
        };
        out.push_str(&format!(
            "/* runidbg dynamic slice decompiler | seed={} | range=#{}..#{} | slice_insns={} | dag={} -> {} nodes | verify={} */\n",
            self.seed_desc,
            self.stop_idx,
            self.anchor_idx,
            self.slice_insns,
            self.raw_nodes,
            self.simplified_nodes,
            verify_str
        ));
        if !self.ref_trace_notes.is_empty() {
            out.push_str("/* Multi-sample reference trace validation:\n");
            for note in &self.ref_trace_notes {
                out.push_str(&format!(" *   {note}\n"));
            }
            out.push_str(" */\n");
        }
        if !self.origin_annotations.is_empty() {
            out.push_str("/* External entropy/time origins:\n");
            for note in &self.origin_annotations {
                out.push_str(&format!(" *   {note}\n"));
            }
            out.push_str(" */\n");
        }
        out.push_str(&self.c_code);
        if let Some(ref smt) = self.smt2 {
            out.push_str("\n/* --- SMT-LIB2 (QF_BV) ---\n");
            out.push_str(smt);
            out.push_str("*/\n");
        }
        out
    }
}
