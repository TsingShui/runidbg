use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::File;
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::ptr;

use memmap2::Mmap;

use crate::error::{EmuError, EmuResult};
use crate::tracer::analysis::{
    decode_modules_meta, identify_trace_functions, resolve_addr_in_modules,
    resolve_sibling_modules_path, scan_trace_strings, FuncIdentifyOptions, FuncIdentifyReport,
    ResolvedAddr, StringScanOptions, SymbolResolver, TraceModuleInfo, TraceStringHit,
};
use crate::tracer::archive::{discover_thread_dir, thread_entry_has_ext, TraceArchive};
use crate::tracer::record::{
    format_ascii_hint, format_ext_record, format_reg_name, ExtKind, ExtRecord, HleTraceEvent,
    TraceRecord,
};

/// 按约定自动定位与 raw `.idx` 轨迹同目录伴生的 `.ext` 扩展流文件：
/// 严格按文件头魔数 (`RTRC`) 判断是否为 `.rtrace` 压缩归档（而非仅看扩展名，兼容 `emu.trace.start({ output: "foo.rtrace" })` 产出的 raw `.idx` + `foo.rtrace.ext`）。
/// 若为 `.idx` 扩展名，优先匹配 `<stem>.ext` 再回退 `<path>.ext`；其他扩展名（如 `.trace` / raw `.rtrace`）优先匹配 `<path>.ext` 再回退 `<stem>.ext`。
pub fn resolve_sibling_ext_path(idx_path: &Path) -> Option<PathBuf> {
    if TraceArchive::is_rtrace_file(idx_path) {
        return None;
    }
    let is_idx_ext = idx_path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("idx"));
    let replaced = idx_path.with_extension("ext");
    let mut appended = idx_path.as_os_str().to_os_string();
    appended.push(".ext");
    let appended_path = PathBuf::from(appended);

    let candidates = if is_idx_ext {
        [Some(replaced), Some(appended_path)]
    } else {
        // 若同目录已存在 `<stem>.idx`，则 `<stem>.ext` 属于该 `.idx`，不应错配给无伴生 `.ext` 的 `.trace`/raw `.rtrace`
        let fallback_replaced = (!idx_path.with_extension("idx").is_file()).then_some(replaced);
        [Some(appended_path), fallback_replaced]
    };
    candidates
        .into_iter()
        .flatten()
        .find(|cand| cand != idx_path && cand.is_file())
}

/// 内存写入字节流匹配命中项
#[derive(Debug, Clone)]
pub struct MemPatternHit {
    pub seq_low32: u32,
    pub pc: u64,
    pub addr: u64,
    pub matched_len: usize,
}

/// 离线全知查询命中项（供 `TraceReader::query_*` / JS `Trace.open().query(...)` 使用）
#[derive(Debug, Clone)]
pub struct TraceQueryHit {
    pub seq_low32: u32,
    pub pc: u64,
    pub addr: u64,
    pub size: u64,
    pub kind: &'static str,
    pub value: u64,
    pub src: u64,
}

/// 双跑 Trace 差分条目（供 `runidbg-cli diff a.idx b.idx` 与 JS/MCP 使用）
#[derive(Debug, Clone)]
pub struct TraceDiffEntry {
    pub idx: usize,
    pub kind: &'static str,
    pub pc_a: u64,
    pub pc_b: u64,
    pub detail: String,
}

/// 双跑 Trace 差分汇总结果
#[derive(Debug, Clone)]
pub struct TraceDiffSummary {
    pub total_a: usize,
    pub total_b: usize,
    pub common_prefix_insns: usize,
    pub first_control_divergence_idx: Option<usize>,
    pub first_data_divergence_idx: Option<usize>,
    pub diffs: Vec<TraceDiffEntry>,
}

/// 基于 `BL`/`BLR`/`RET` 构建的时间轴调用树节点
#[derive(Debug, Clone)]
pub struct CallTreeNode {
    pub target_pc: u64,
    pub caller_pc: u64,
    pub start_idx: usize,
    pub end_idx: usize,
    pub depth: usize,
}

impl CallTreeNode {
    pub const fn insn_count(&self) -> usize {
        self.end_idx.saturating_sub(self.start_idx) + 1
    }
}

/// 密码学常量/结构扫描归并后的算法调用窗口（附候选输入/输出缓冲地址）
#[derive(Debug, Clone)]
pub struct CryptoHitGroup {
    pub algorithm: &'static str,
    pub start_idx: usize,
    pub end_idx: usize,
    pub first_pc: u64,
    pub hit_count: usize,
    pub distinct_constants: Vec<u32>,
    /// 该算法窗口内推断的候选输入内存区间 `(addr, len)`（窗口内先读后写/只读缓冲）
    pub input_addrs: Vec<(u64, usize)>,
    /// 该算法窗口内推断的候选输出内存区间 `(addr, len)`（窗口内写入缓冲）
    pub output_addrs: Vec<(u64, usize)>,
}

/// 双跑差分 + 自动反向污点联动：单个差异字节段在 A/B 两侧的溯源对比
#[derive(Debug, Clone)]
pub struct DiffTaintByteSpan {
    pub offset: usize,
    pub addr: u64,
    pub len: usize,
    pub bytes_a: Vec<Option<u8>>,
    pub bytes_b: Vec<Option<u8>>,
    pub origins_a_regs: Vec<String>,
    pub origins_a_mem: Vec<(u64, usize)>,
    pub origins_a_hle: Vec<String>,
    pub origins_b_regs: Vec<String>,
    pub origins_b_mem: Vec<(u64, usize)>,
    pub origins_b_hle: Vec<String>,
}

/// 双跑差分 + 污点联动完整报告
#[derive(Debug, Clone)]
pub struct DiffTaintReport {
    pub target_addr: u64,
    pub len: usize,
    pub identical_bytes: usize,
    pub differing_bytes: usize,
    pub spans: Vec<DiffTaintByteSpan>,
}

impl DiffTaintReport {
    pub fn format_summary(&self) -> String {
        let mut out = format!(
            "# 双跑差分污点联动 | 目标: 0x{:016x}+{}B | 相同字节={} | 差异字节={} | 差异段={}\n",
            self.target_addr,
            self.len,
            self.identical_bytes,
            self.differing_bytes,
            self.spans.len()
        );
        for (i, sp) in self.spans.iter().enumerate() {
            let fmt_hex = |bs: &[Option<u8>]| -> String {
                bs.iter()
                    .map(|b| b.map(|v| format!("{v:02x}")).unwrap_or_else(|| "??".to_string()))
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            let fmt_mem = |ms: &[(u64, usize)]| -> String {
                ms.iter()
                    .take(6)
                    .map(|(a, l)| format!("0x{a:x}+{l}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            out.push_str(&format!(
                "  [Span #{i}] +0x{:x} (0x{:016x}, {}B): A=[{}] vs B=[{}]\n",
                sp.offset,
                sp.addr,
                sp.len,
                fmt_hex(&sp.bytes_a),
                fmt_hex(&sp.bytes_b)
            ));
            if !sp.origins_a_regs.is_empty() || !sp.origins_b_regs.is_empty() {
                out.push_str(&format!(
                    "      Regs : A=[{}] | B=[{}]\n",
                    sp.origins_a_regs.join(", "),
                    sp.origins_b_regs.join(", ")
                ));
            }
            if !sp.origins_a_mem.is_empty() || !sp.origins_b_mem.is_empty() {
                out.push_str(&format!(
                    "      Mem  : A=[{}] | B=[{}]\n",
                    fmt_mem(&sp.origins_a_mem),
                    fmt_mem(&sp.origins_b_mem)
                ));
            }
            if !sp.origins_a_hle.is_empty() || !sp.origins_b_hle.is_empty() {
                out.push_str(&format!(
                    "      HLE  : A=[{}] | B=[{}]\n",
                    sp.origins_a_hle.join("; "),
                    sp.origins_b_hle.join("; ")
                ));
            }
        }
        out
    }
}

/// Trace 底层只读字节存储：普通 `.idx`/`.ext` 零拷贝 mmap，单文件 `.rtrace` 解压到自有内存缓冲
enum TraceBuffer {
    Mmap(Mmap),
    Owned(Vec<u8>),
}

impl std::ops::Deref for TraceBuffer {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        match self {
            Self::Mmap(m) => m,
            Self::Owned(v) => v,
        }
    }
}

/// 离线多线程 Trace 列表条目（供 `TraceReader::list_threads` 返回）
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceThreadEntry {
    pub tid: u64,
    pub total_insns: u64,
    pub has_ext: bool,
    pub idx_path: Option<PathBuf>,
    pub ext_path: Option<PathBuf>,
}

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

/// 离线零拷贝 Trace 读取器（同时透明支持 `.idx`/`.ext`、多线程目录与单文件压缩 `.rtrace` v1/v2 归档）
pub struct TraceReader {
    idx_buf: TraceBuffer,
    idx_count: usize,
    ext_buf: Option<TraceBuffer>,
    ext_count: usize,
    ext_monotonic: bool,
    recorded_level_tag: u8,
    missing_ext: bool,
    from_archive: bool,
    archive_base_addr: Option<u64>,
    archive_note: Option<String>,
    modules: Vec<TraceModuleInfo>,
}

const fn assert_reader_send_sync<T: Send + Sync>() {}
const _: () = assert_reader_send_sync::<TraceReader>();

fn map_file_or_empty(path: &Path) -> EmuResult<TraceBuffer> {
    let file = File::open(path)?;
    if file.metadata()?.len() == 0 {
        return Ok(TraceBuffer::Owned(Vec::new()));
    }
    // SAFETY: 离线只读映射
    Ok(TraceBuffer::Mmap(unsafe { Mmap::map(&file)? }))
}

impl TraceReader {
    /// 打开 `trace.idx`（及可选 `trace.ext`）、多线程 Trace 目录或单文件压缩 `.rtrace` v1/v2 归档（按 `RTRC` 魔数自动识别）
    pub fn open(idx_path: impl AsRef<Path>, ext_path: Option<&Path>) -> EmuResult<Self> {
        let idx_path = idx_path.as_ref();
        if idx_path.is_dir() {
            return Self::open_with_tid(idx_path, ext_path, None);
        }
        let (idx_buf, ext_buf, from_archive, archive_base_addr, archive_note, modules) =
            if TraceArchive::is_rtrace_file(idx_path) {
                let (idx_bytes, ext_bytes_opt, info) = TraceArchive::load_buffers(idx_path)?;
                // 若调用方显式指定了外部 ext_path，则允许其覆盖归档内置 .ext（并严格校验文件可读）
                let ext_buf = if let Some(ep) = ext_path {
                    Some(map_file_or_empty(ep)?)
                } else {
                    ext_bytes_opt.map(TraceBuffer::Owned)
                };
                let base_opt = (info.base_addr != 0).then_some(info.base_addr);
                (
                    TraceBuffer::Owned(idx_bytes),
                    ext_buf,
                    true,
                    base_opt,
                    info.note,
                    info.modules,
                )
            } else {
                let idx_buf = map_file_or_empty(idx_path)?;
                let ext_buf = match ext_path {
                    Some(ep) => Some(map_file_or_empty(ep)?),
                    None => None,
                };
                let modules = resolve_sibling_modules_path(idx_path)
                    .and_then(|mp| std::fs::read_to_string(mp).ok())
                    .map(|s| decode_modules_meta(&s))
                    .unwrap_or_default();
                (idx_buf, ext_buf, false, None, None, modules)
            };

        Ok(Self::from_buffers(
            idx_buf,
            ext_buf,
            from_archive,
            archive_base_addr,
            archive_note,
            modules,
        ))
    }

    /// 打开多线程目录（含 `threads.json`）、`.rtrace` v2 多线程归档、`.rtrace` v1 归档或裸 `.idx` 文件中的指定线程
    pub fn open_with_tid(
        path: impl AsRef<Path>,
        ext_path: Option<&Path>,
        tid: Option<u64>,
    ) -> EmuResult<Self> {
        let path = path.as_ref();
        if path.is_dir() {
            let (_, discovered) = discover_thread_dir(path)?;
            if discovered.is_empty() {
                return Err(EmuError::Io(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("目录 {} 中未找到任何线程 Trace 文件", path.display()),
                )));
            }
            let target = match tid {
                None => &discovered[0],
                Some(want) => discovered.iter().find(|d| d.tid == want).ok_or_else(|| {
                    EmuError::Io(std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        format!("目录 {} 中未找到线程 tid={want}", path.display()),
                    ))
                })?,
            };
            let chosen_ext = ext_path.or(target.ext_path.as_deref());
            return Self::open(&target.idx_path, chosen_ext);
        }

        if TraceArchive::is_rtrace_file(path) {
            let (idx_bytes, ext_bytes_opt, info) = TraceArchive::load_thread_buffers(path, tid)?;
            let ext_buf = if let Some(ep) = ext_path {
                Some(map_file_or_empty(ep)?)
            } else {
                ext_bytes_opt.map(TraceBuffer::Owned)
            };
            let base_opt = (info.base_addr != 0).then_some(info.base_addr);
            return Ok(Self::from_buffers(
                TraceBuffer::Owned(idx_bytes),
                ext_buf,
                true,
                base_opt,
                info.note,
                info.modules,
            ));
        }

        if let Some(want) = tid {
            if want != 0 {
                return Err(EmuError::Io(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("单线程 .idx 文件仅包含主线程 tid=0，未找到 tid={want}"),
                )));
            }
        }
        Self::open(path, ext_path)
    }

    /// 列出多线程目录、`.rtrace` v2/v1 归档或单文件 `.idx` 中的全部可用线程列表
    pub fn list_threads(path: impl AsRef<Path>) -> EmuResult<Vec<TraceThreadEntry>> {
        let path = path.as_ref();
        if path.is_dir() {
            let (_, discovered) = discover_thread_dir(path)?;
            let mut out = Vec::with_capacity(discovered.len());
            for d in discovered {
                let total_insns = match d.total_insns_hint {
                    Some(v) => v,
                    None => {
                        let buf = map_file_or_empty(&d.idx_path)?;
                        let slots = buf.len() / size_of::<TraceRecord>();
                        let mut cnt = 0u64;
                        for i in 0..slots {
                            let rec = read_packed::<TraceRecord>(&buf, i);
                            if rec.pc == 0 && rec.opcode == 0 {
                                break;
                            }
                            cnt += 1;
                        }
                        cnt
                    }
                };
                out.push(TraceThreadEntry {
                    tid: d.tid,
                    total_insns,
                    has_ext: d.ext_path.is_some(),
                    idx_path: Some(d.idx_path),
                    ext_path: d.ext_path,
                });
            }
            return Ok(out);
        }

        if TraceArchive::is_rtrace_file(path) {
            let info = TraceArchive::inspect(path)?;
            if info.is_multi_thread {
                return Ok(info
                    .threads
                    .iter()
                    .map(|t| TraceThreadEntry {
                        tid: t.tid,
                        total_insns: t.total_insns,
                        has_ext: thread_entry_has_ext(t, info.has_ext, info.compressed),
                        idx_path: None,
                        ext_path: None,
                    })
                    .collect());
            }
            return Ok(vec![TraceThreadEntry {
                tid: 0,
                total_insns: info.idx_insns as u64,
                has_ext: info.has_ext,
                idx_path: None,
                ext_path: None,
            }]);
        }

        let buf = map_file_or_empty(path)?;
        let slots = buf.len() / size_of::<TraceRecord>();
        let mut cnt = 0u64;
        for i in 0..slots {
            let rec = read_packed::<TraceRecord>(&buf, i);
            if rec.pc == 0 && rec.opcode == 0 {
                break;
            }
            cnt += 1;
        }
        let ext_path = resolve_sibling_ext_path(path);
        Ok(vec![TraceThreadEntry {
            tid: 0,
            total_insns: cnt,
            has_ext: ext_path.is_some(),
            idx_path: Some(path.to_path_buf()),
            ext_path,
        }])
    }

    /// 直接从内存 `TraceRecord` / `ExtRecord` 切片构造离线读取器（零临时文件，适用于 `InMemory` 单线程或每线程追踪）
    pub fn from_records(
        records: &[TraceRecord],
        ext_records: Option<&[ExtRecord]>,
        modules: Vec<TraceModuleInfo>,
    ) -> Self {
        let idx_bytes = if records.is_empty() {
            Vec::new()
        } else {
            // SAFETY: TraceRecord 为 #[repr(C, packed)] 定长 POD 结构，无填充字节
            unsafe {
                std::slice::from_raw_parts(
                    records.as_ptr() as *const u8,
                    std::mem::size_of_val(records),
                )
            }
            .to_vec()
        };
        let ext_buf = ext_records.map(|exts| {
            if exts.is_empty() {
                TraceBuffer::Owned(Vec::new())
            } else {
                // SAFETY: ExtRecord 为 #[repr(C, packed)] 定长 POD 结构，无填充字节
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        exts.as_ptr() as *const u8,
                        std::mem::size_of_val(exts),
                    )
                }
                .to_vec();
                TraceBuffer::Owned(bytes)
            }
        });
        Self::from_buffers(
            TraceBuffer::Owned(idx_bytes),
            ext_buf,
            false,
            None,
            None,
            modules,
        )
    }

    fn from_buffers(
        idx_buf: TraceBuffer,
        ext_buf: Option<TraceBuffer>,
        from_archive: bool,
        archive_base_addr: Option<u64>,
        archive_note: Option<String>,
        modules: Vec<TraceModuleInfo>,
    ) -> Self {
        let total_idx_slots = idx_buf.len() / size_of::<TraceRecord>();

        let mut idx_count = 0usize;
        for i in 0..total_idx_slots {
            let rec = read_packed::<TraceRecord>(&idx_buf, i);
            let pc = rec.pc;
            let op = rec.opcode;
            if pc == 0 && op == 0 {
                break;
            }
            idx_count += 1;
        }

        let (ext_count, ext_monotonic) = if let Some(ref eb) = ext_buf {
            let total_ext_slots = eb.len() / size_of::<ExtRecord>();
            let mut count = 0usize;
            let mut monotonic = true;
            let mut prev_seq = 0u32;
            for i in 0..total_ext_slots {
                let rec = read_packed::<ExtRecord>(eb, i);
                if rec.kind == 0 {
                    break;
                }
                let seq = rec.seq_low32;
                if count > 0 && seq < prev_seq {
                    monotonic = false;
                }
                prev_seq = seq;
                count += 1;
            }
            (count, monotonic)
        } else {
            (0, true)
        };

        let recorded_level_tag = if idx_count > 0 {
            read_packed::<TraceRecord>(&idx_buf, 0)._reserved[1]
        } else {
            0
        };
        let has_any_ext_flag = ext_buf.is_none()
            && matches!(recorded_level_tag, 0 | 3)
            && (0..idx_count.min(4096))
                .any(|i| (read_packed::<TraceRecord>(&idx_buf, i)._reserved[0] & 1) != 0);
        let missing_ext = ext_buf.is_none() && (recorded_level_tag == 3 || has_any_ext_flag);

        Self {
            idx_buf,
            idx_count,
            ext_buf,
            ext_count,
            ext_monotonic,
            recorded_level_tag,
            missing_ext,
            from_archive,
            archive_base_addr,
            archive_note,
            modules,
        }
    }

    pub(crate) fn set_modules_if_empty(&mut self, modules: Vec<TraceModuleInfo>) {
        if self.modules.is_empty() && !modules.is_empty() {
            self.modules = modules;
        }
    }

    /// 返回 `.rtrace` 归档内置的 `note` 元信息（普通 `.idx` 返回 `None`）
    pub fn archive_note(&self) -> Option<&str> {
        self.archive_note.as_deref()
    }

    /// 返回录制时捕获的多模块基址表（来自 `.rtrace` 元数据或同级 `.modules` 伴生文件）
    pub fn modules(&self) -> &[TraceModuleInfo] {
        &self.modules
    }

    /// 解析指令地址对应的模块与偏移（优先多模块表，未命中时回退 `fallback_base` / 归档 `base_addr`）
    pub fn resolve_addr(&self, pc: u64, fallback_base: u64) -> Option<ResolvedAddr> {
        let base = if fallback_base != 0 {
            fallback_base
        } else {
            self.archive_base_addr.unwrap_or(0)
        };
        resolve_addr_in_modules(&self.modules, pc, base)
    }

    /// 格式化为紧凑位置标签（如 `libfoo.so+0x1234` 或 `+0x1234`）
    pub fn format_addr_tag(&self, pc: u64, fallback_base: u64) -> Option<String> {
        self.resolve_addr(pc, fallback_base).map(|r| r.format_short())
    }

    /// 返回 `seq_low32 <= max_seq` 的扩展流记录条数上界（供流式扫描零分配遍历 `.ext`）
    pub fn ext_len_up_to(&self, max_seq: Option<u32>) -> usize {
        if self.ext_buf.is_none() {
            return 0;
        }
        max_seq
            .map(|hi| self.ext_end_index_for_seq(hi))
            .unwrap_or(self.ext_count)
    }

    /// 自动重放 `.ext` 访存/HLE 影子内存，扫描 Trace 生命周期内出现的所有可读字符串
    pub fn scan_strings(&self, opts: &StringScanOptions) -> Vec<TraceStringHit> {
        scan_trace_strings(self, opts)
    }

    /// 识别 Trace 中的函数边界、调用统计、ELF 符号、JNIEnv/HLE 外部接口与密码学标签
    pub fn identify_functions(
        &self,
        opts: &FuncIdentifyOptions,
    ) -> EmuResult<(FuncIdentifyReport, SymbolResolver)> {
        identify_trace_functions(self, opts)
    }

    /// 是否已加载 `.ext` 扩展流（包括外部 `.ext` 文件或 `.rtrace` 归档内嵌 `.ext`）
    pub const fn has_ext(&self) -> bool {
        self.ext_buf.is_some()
    }

    /// 是否来自单文件 `.rtrace` 压缩归档
    pub const fn is_archive(&self) -> bool {
        self.from_archive
    }

    /// 若打开的是打包时记录了 `--base` 的 `.rtrace` 归档，返回其保存的模块基址
    pub const fn archive_base_addr(&self) -> Option<u64> {
        self.archive_base_addr
    }

    /// 若 `.idx` 录制于 `Full` 级别（或带扩展流标记）但未加载到伴生 `.ext` 文件，返回 `true`
    pub const fn missing_ext_warning(&self) -> bool {
        self.missing_ext
    }

    /// 返回 `.idx` 首条记录写入的录制级别名称（兼容旧版 `.idx` 时返回 `None`）
    pub const fn recorded_level_name(&self) -> Option<&'static str> {
        match self.recorded_level_tag {
            1 => Some("fast"),
            2 => Some("reg_delta"),
            3 => Some("full"),
            _ => None,
        }
    }

    pub const fn len(&self) -> usize {
        self.idx_count
    }

    pub const fn is_empty(&self) -> bool {
        self.idx_count == 0
    }

    pub const fn ext_len(&self) -> usize {
        self.ext_count
    }

    pub fn get(&self, index: usize) -> Option<TraceRecord> {
        if index < self.idx_count {
            Some(read_packed::<TraceRecord>(&self.idx_buf, index))
        } else {
            None
        }
    }

    pub fn get_ext(&self, index: usize) -> Option<ExtRecord> {
        let buf = self.ext_buf.as_ref()?;
        if index < self.ext_count {
            Some(read_packed::<ExtRecord>(buf, index))
        } else {
            None
        }
    }

    /// 按指令序号查找所有关联的扩展事件（单调序列自动走二分查找）
    pub fn ext_for_seq(&self, seq_low32: u32) -> Vec<ExtRecord> {
        let Some(mmap) = self.ext_buf.as_ref() else {
            return Vec::new();
        };
        if self.ext_count == 0 {
            return Vec::new();
        }
        if self.ext_monotonic {
            let mut lo = 0usize;
            let mut hi = self.ext_count;
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                let s = read_packed::<ExtRecord>(mmap, mid).seq_low32;
                if s < seq_low32 {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            let mut out = Vec::new();
            let mut i = lo;
            while i < self.ext_count {
                let rec = read_packed::<ExtRecord>(mmap, i);
                if rec.seq_low32 != seq_low32 {
                    break;
                }
                out.push(rec);
                i += 1;
            }
            return out;
        }
        let mut out = Vec::new();
        for i in 0..self.ext_count {
            let rec = read_packed::<ExtRecord>(mmap, i);
            if rec.seq_low32 == seq_low32 {
                out.push(rec);
            }
        }
        out
    }

    /// 获取指令 `idx` **执行后**产生的寄存器变更列表（修正 Unicorn pre-exec hook 1 条指令偏移）
    ///
    /// Unicorn 的 `hook_code` 在指令执行前触发，因此第 `idx+1` 条记录中的 `reg_delta`
    /// （以及 `ext` 中 `seq == rec[idx+1].seq_low32` 的 `RegDeltaExtra`）才是指令 `idx` 的执行结果。
    pub fn reg_deltas_for(&self, idx: usize) -> Vec<(u8, u64)> {
        let Some(cur) = self.get(idx) else {
            return Vec::new();
        };
        let Some(next) = self.get(idx + 1) else {
            return Vec::new();
        };
        if next.seq_low32 != cur.seq_low32.wrapping_add(1) {
            return Vec::new();
        }
        let mut out = Vec::new();
        let pid = next.primary_reg_id;
        let pval = next.primary_reg_val;
        if pid != 0xFF {
            out.push((pid, pval));
        }
        if (next._reserved[0] & 1) != 0 {
            for ext in self.ext_for_seq(next.seq_low32) {
                if ext.kind == ExtKind::RegDeltaExtra as u8 {
                    out.push((ext.size_or_reg, ext.value));
                }
            }
        }
        out
    }

    /// 读取首条指令（`idx == 0`）记录的入口初始寄存器快照（仅当录制器启用了 `set_record_entry_regs(true)` 时非空）
    pub fn initial_reg_snapshot(&self) -> Vec<(u8, u64)> {
        let Some(first) = self.get(0) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        let pid = first.primary_reg_id;
        let pval = first.primary_reg_val;
        if pid != 0xFF {
            out.push((pid, pval));
        }
        if (first._reserved[0] & 1) != 0 {
            for ext in self.ext_for_seq(first.seq_low32) {
                if ext.kind == ExtKind::RegDeltaExtra as u8 {
                    out.push((ext.size_or_reg, ext.value));
                }
            }
        }
        out
    }

    /// 获取指令 `idx` 自身产生的内存读写事件（过滤掉 `RegDeltaExtra`、HLE 伴随记录及 HLE 合成载荷写）
    pub fn mem_events_for(&self, idx: usize) -> Vec<ExtRecord> {
        let Some(rec) = self.get(idx) else {
            return Vec::new();
        };
        self.ext_for_seq(rec.seq_low32)
            .into_iter()
            .filter(|e| {
                e.kind == ExtKind::MemRead as u8
                    || (e.kind == ExtKind::MemWrite as u8
                        && e._pad[0] != crate::tracer::record::EXT_MEM_FLAG_FROM_HLE)
            })
            .collect()
    }

    /// 获取指令 `idx` 关联的 HLE 合成 `MemWrite` 载荷记录（`memcpy`/`memmove`/`memset` 写入的真实字节）
    pub fn hle_mem_writes_for(&self, idx: usize) -> Vec<ExtRecord> {
        let Some(rec) = self.get(idx) else {
            return Vec::new();
        };
        self.ext_for_seq(rec.seq_low32)
            .into_iter()
            .filter(|e| {
                e.kind == ExtKind::MemWrite as u8
                    && e._pad[0] == crate::tracer::record::EXT_MEM_FLAG_FROM_HLE
            })
            .collect()
    }

    /// 解码一组连续 `ExtRecord` 中的全部 HLE 内存/分配事件（严格校验 `HleMemcpy + HleMeta` 的 `seq` 与 `addr` 配对）
    fn decode_hle_slice(recs: &[ExtRecord]) -> Vec<HleTraceEvent> {
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < recs.len() {
            let rec = recs[i];
            let seq = rec.seq_low32;
            let pc = rec.pc;
            let addr = rec.addr;
            let val = rec.value;
            let sr = rec.size_or_reg;
            match ExtKind::from_u8(rec.kind) {
                Some(ExtKind::HleMemcpy) => {
                    let op = match sr {
                        1 => "memmove",
                        2 => "realloc_copy",
                        _ => "memcpy",
                    };
                    let mut len = 0u64;
                    if i + 1 < recs.len() && is_matching_hle_meta(rec, recs[i + 1]) {
                        len = recs[i + 1].value;
                        i += 1;
                    }
                    out.push(HleTraceEvent {
                        seq_low32: seq,
                        op,
                        dst: addr,
                        src: val,
                        len,
                        pc,
                    });
                }
                Some(ExtKind::HleMemset) => {
                    let op = match rec._pad[0] {
                        1 => "bzero",
                        2 => "calloc_zero",
                        _ => "memset",
                    };
                    out.push(HleTraceEvent {
                        seq_low32: seq,
                        op,
                        dst: addr,
                        src: sr as u64,
                        len: val,
                        pc,
                    });
                }
                Some(ExtKind::HleMalloc) => {
                    let op = match sr {
                        1 => "calloc",
                        2 => "realloc",
                        3 => "posix_memalign",
                        _ => "malloc",
                    };
                    out.push(HleTraceEvent {
                        seq_low32: seq,
                        op,
                        dst: addr,
                        src: 0,
                        len: val,
                        pc,
                    });
                }
                Some(ExtKind::HleFree) => {
                    out.push(HleTraceEvent {
                        seq_low32: seq,
                        op: "free",
                        dst: addr,
                        src: 0,
                        len: 0,
                        pc,
                    });
                }
                Some(ExtKind::HleSource) => {
                    let op = match sr {
                        0 => "rand",
                        1 => "arc4random",
                        2 => "lrand48",
                        3 => "time",
                        4 => "getrandom",
                        5 => "gettimeofday",
                        6 => "clock_gettime",
                        7 => "srand",
                        _ => "hle_source",
                    };
                    let mut hlen = u64::from(rec._pad[0]);
                    if i + 1 < recs.len()
                        && recs[i + 1].kind == ExtKind::HleMeta as u8
                        && is_matching_hle_meta(rec, recs[i + 1])
                    {
                        hlen = recs[i + 1].value;
                        i += 1;
                    }
                    out.push(HleTraceEvent {
                        seq_low32: seq,
                        op,
                        dst: addr,
                        src: val,
                        len: hlen,
                        pc,
                    });
                }
                _ => {}
            }
            i += 1;
        }
        out
    }

    /// 枚举 `trace.ext` 中全部结构化 HLE 内存/分配事件（`memcpy`/`memmove`/`memset`/`malloc`/`free`）
    pub fn hle_events(&self) -> Vec<HleTraceEvent> {
        let Some(mmap) = self.ext_buf.as_ref() else {
            return Vec::new();
        };
        let mut raw = Vec::new();
        for i in 0..self.ext_count {
            let rec = read_packed::<ExtRecord>(mmap, i);
            if matches!(
                ExtKind::from_u8(rec.kind),
                Some(
                    ExtKind::HleMemcpy
                        | ExtKind::HleMemset
                        | ExtKind::HleMalloc
                        | ExtKind::HleFree
                        | ExtKind::HleMeta
                        | ExtKind::HleSource
                )
            ) {
                raw.push(rec);
            }
        }
        Self::decode_hle_slice(&raw)
    }

    /// 获取指令 `idx` 关联的全部 HLE 事件及其紧随其后的合成 `MemWrite` 载荷（严格保留同 `seq` 内多 HLE 时序）
    pub(crate) fn hle_events_with_writes_for(&self, idx: usize) -> Vec<(HleTraceEvent, Vec<ExtRecord>)> {
        let Some(rec) = self.get(idx) else {
            return Vec::new();
        };
        let recs = self.ext_for_seq(rec.seq_low32);
        let mut out: Vec<(HleTraceEvent, Vec<ExtRecord>)> = Vec::new();
        let mut i = 0usize;
        while i < recs.len() {
            let r = recs[i];
            let kind = ExtKind::from_u8(r.kind);
            if matches!(
                kind,
                Some(
                    ExtKind::HleMemcpy
                        | ExtKind::HleMemset
                        | ExtKind::HleMalloc
                        | ExtKind::HleFree
                        | ExtKind::HleSource
                )
            ) {
                let mut end = i + 1;
                if matches!(kind, Some(ExtKind::HleMemcpy | ExtKind::HleSource))
                    && end < recs.len()
                    && recs[end].kind == ExtKind::HleMeta as u8
                    && recs[end].seq_low32 == r.seq_low32
                    && recs[end].addr == r.addr
                {
                    end += 1;
                }
                let decoded = Self::decode_hle_slice(&recs[i..end]);
                let mut synth = Vec::new();
                while end < recs.len()
                    && recs[end].kind == ExtKind::MemWrite as u8
                    && recs[end]._pad[0] == crate::tracer::record::EXT_MEM_FLAG_FROM_HLE
                    && recs[end].seq_low32 == r.seq_low32
                {
                    synth.push(recs[end]);
                    end += 1;
                }
                if let Some(ev) = decoded.into_iter().next() {
                    out.push((ev, synth));
                }
                i = end;
            } else {
                i += 1;
            }
        }
        out
    }

    /// 获取指令 `idx` 关联的全部 HLE 内存/分配事件
    pub fn hle_events_for(&self, idx: usize) -> Vec<HleTraceEvent> {
        let Some(rec) = self.get(idx) else {
            return Vec::new();
        };
        let exts = self.ext_for_seq(rec.seq_low32);
        Self::decode_hle_slice(&exts)
    }

    /// 获取指令记录 `rec` 产生的 NEON/SIMD (`Q0..=Q31`) 寄存器增量列表 `(reg_idx, value_u128)`
    pub fn simd_deltas_for(&self, rec: &TraceRecord) -> Vec<(u8, u128)> {
        if (rec._reserved[0] & 1) == 0 {
            return Vec::new();
        }
        let seq = rec.seq_low32;
        let mut out = Vec::new();
        for ext in self.ext_for_seq(seq) {
            if ext.kind == ExtKind::SimdRegDelta as u8 {
                let lo = ext.addr;
                let hi = ext.value;
                let val = u128::from(lo) | (u128::from(hi) << 64);
                out.push((ext.size_or_reg, val));
            }
        }
        out
    }

    /// 获取指令记录 `rec` 产生的 `PSTATE.NZCV` 条件标志位增量值（高 4 位 `val & 0xF000_0000`）
    pub fn nzcv_delta_for(&self, rec: &TraceRecord) -> Option<u32> {
        if (rec._reserved[0] & 1) == 0 {
            return None;
        }
        let seq = rec.seq_low32;
        for ext in self.ext_for_seq(seq) {
            if ext.kind == ExtKind::NzcvDelta as u8 {
                return Some((ext.value & 0xF000_0000) as u32);
            }
        }
        None
    }

    /// 获取指令 `idx` 关联的全部格式化扩展行（含 `[MEM R/W]`、`[SIMD]`、`[NZCV]` 与合并后的 `[HLE ...]`）
    pub fn mem_and_hle_lines_for(&self, idx: usize) -> Vec<String> {
        let mut lines: Vec<String> = self
            .mem_events_for(idx)
            .into_iter()
            .map(|e| format_ext_record(&e))
            .collect();
        if let Some(rec) = self.get(idx) {
            if (rec._reserved[0] & 1) != 0 {
                for ext in self.ext_for_seq(rec.seq_low32) {
                    if ext.kind == ExtKind::SimdRegDelta as u8
                        || ext.kind == ExtKind::NzcvDelta as u8
                    {
                        lines.push(format_ext_record(&ext));
                    }
                }
            }
        }
        for h in self.hle_events_for(idx) {
            lines.push(h.format_line());
        }
        lines
    }

    /// 使用函数局部 `DecodedInsnCache` 离线反汇编并格式化 `[start, start + limit)` 区间（含 GPR/SIMD/NZCV/MEM/HLE 扩展行）
    pub fn dump(&self, start: usize, limit: usize, show_opcode: bool) -> String {
        use std::fmt::Write as _;
        if start >= self.idx_count || limit == 0 {
            return String::new();
        }
        let end = start.saturating_add(limit).min(self.idx_count);
        let mut cache = DecodedInsnCache::new();
        let mut out = String::with_capacity((end - start).min(4096) * 80);
        for idx in start..end {
            let Some(rec) = self.get(idx) else {
                break;
            };
            let pc = rec.pc;
            let op = rec.opcode;
            let deltas = self.reg_deltas_for(idx);
            let primary = deltas.first().copied();
            let line = cache.format_instruction_with_options(pc, op, primary, show_opcode);
            let _ = writeln!(out, "#{idx:06} {line}");
            for &(reg_id, reg_val) in deltas.iter().skip(1) {
                let name = format_reg_name(reg_id);
                let hint = format_ascii_hint(reg_val, 8).unwrap_or_default();
                let _ = writeln!(out, "    [REG] {name} <- 0x{reg_val:016x}{hint}");
            }
            if self.has_ext() {
                for ext_line in self.mem_and_hle_lines_for(idx) {
                    let _ = writeln!(out, "{ext_line}");
                }
            }
        }
        out
    }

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
    fn ext_end_index_for_seq(&self, at_seq: u32) -> usize {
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
            check_range(mem, start_lo, start_hi, seq, pc, hits, dedup_seq, dedup_addrs)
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
        let decode_write_span = |rec: ExtRecord, i: &mut usize, limit: usize| -> Option<(u64, u64)> {
            match ExtKind::from_u8(rec.kind) {
                Some(ExtKind::MemWrite) => Some((rec.addr, (rec.size_or_reg as u64).clamp(1, 8))),
                Some(ExtKind::HleMemset) => (rec.addr != 0 && rec.value > 0)
                    .then_some((rec.addr, rec.value)),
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
        let mut cur_addr: Vec<Option<u64>> = (0..len)
            .map(|off| addr.checked_add(off as u64))
            .collect();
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

    /// 双跑 Trace 差分对比（`runidbg-cli diff a.idx b.idx`）：
    /// 定位首次控制流分叉（PC/Opcode/长度）与同 PC 寄存器/内存写/HLE 事件差异
    pub fn diff_traces(a: &TraceReader, b: &TraceReader, max_diffs: usize) -> TraceDiffSummary {
        let min_len = a.len().min(b.len());
        let cap = if max_diffs == 0 { 100 } else { max_diffs };
        let mut diffs = Vec::new();
        let mut common_prefix_insns = 0usize;
        let mut prefix_broken = false;
        let mut first_control_divergence_idx = None;
        let mut first_data_divergence_idx = None;

        for idx in 0..min_len {
            let ra = read_packed::<TraceRecord>(&a.idx_buf, idx);
            let rb = read_packed::<TraceRecord>(&b.idx_buf, idx);
            let pc_a = ra.pc;
            let pc_b = rb.pc;
            let op_a = ra.opcode;
            let op_b = rb.opcode;

            if pc_a != pc_b || op_a != op_b {
                first_control_divergence_idx = Some(idx);
                if diffs.len() < cap {
                    let detail = if pc_a != pc_b {
                        format!("PC diverged: 0x{pc_a:016x} vs 0x{pc_b:016x}")
                    } else {
                        format!("opcode diverged @ 0x{pc_a:016x}: 0x{op_a:08x} vs 0x{op_b:08x}")
                    };
                    diffs.push(TraceDiffEntry {
                        idx,
                        kind: "control",
                        pc_a,
                        pc_b,
                        detail,
                    });
                }
                // 控制流一旦分叉，后续下标已失步，立即停止避免噪音洪泛
                break;
            }

            let mut step_diverged = false;

            // 1. 仅在双方均存在 idx + 1 记录时比对寄存器增量，避免不等长末尾误报
            if idx + 1 < min_len {
                let reg_a = a.reg_deltas_for(idx);
                let reg_b = b.reg_deltas_for(idx);
                if reg_a != reg_b {
                    step_diverged = true;
                    if first_data_divergence_idx.is_none() {
                        first_data_divergence_idx = Some(idx);
                    }
                    if diffs.len() < cap {
                        let fmt = |v: &[(u8, u64)]| -> String {
                            v.iter()
                                .map(|(r, val)| {
                                    if *r == 31 {
                                        format!("SP=0x{val:x}")
                                    } else {
                                        format!("X{r}=0x{val:x}")
                                    }
                                })
                                .collect::<Vec<_>>()
                                .join(",")
                        };
                        diffs.push(TraceDiffEntry {
                            idx,
                            kind: "reg",
                            pc_a,
                            pc_b,
                            detail: format!("reg delta: [{}] vs [{}]", fmt(&reg_a), fmt(&reg_b)),
                        });
                    }
                }
            }

            // 2. 比对同 PC 内存写入事件差异
            let mw_a: Vec<(u64, u8, u64)> = a
                .mem_events_for(idx)
                .into_iter()
                .filter(|e| e.kind == ExtKind::MemWrite as u8)
                .map(|e| (e.addr, e.size_or_reg, e.value))
                .collect();
            let mw_b: Vec<(u64, u8, u64)> = b
                .mem_events_for(idx)
                .into_iter()
                .filter(|e| e.kind == ExtKind::MemWrite as u8)
                .map(|e| (e.addr, e.size_or_reg, e.value))
                .collect();
            if mw_a != mw_b {
                step_diverged = true;
                if first_data_divergence_idx.is_none() {
                    first_data_divergence_idx = Some(idx);
                }
                if diffs.len() < cap {
                    let fmt_mw = |v: &[(u64, u8, u64)]| -> String {
                        v.iter()
                            .map(|(ad, sz, val)| format!("0x{ad:x}({sz}B)=0x{val:x}"))
                            .collect::<Vec<_>>()
                            .join(",")
                    };
                    diffs.push(TraceDiffEntry {
                        idx,
                        kind: "mem",
                        pc_a,
                        pc_b,
                        detail: format!("mem write: [{}] vs [{}]", fmt_mw(&mw_a), fmt_mw(&mw_b)),
                    });
                }
            }

            // 3. 比对同 PC HLE 事件差异
            let hle_a: Vec<(&'static str, u64, u64, u64)> = a
                .hle_events_for(idx)
                .into_iter()
                .map(|e| (e.op, e.dst, e.src, e.len))
                .collect();
            let hle_b: Vec<(&'static str, u64, u64, u64)> = b
                .hle_events_for(idx)
                .into_iter()
                .map(|e| (e.op, e.dst, e.src, e.len))
                .collect();
            if hle_a != hle_b {
                step_diverged = true;
                if first_data_divergence_idx.is_none() {
                    first_data_divergence_idx = Some(idx);
                }
                if diffs.len() < cap {
                    diffs.push(TraceDiffEntry {
                        idx,
                        kind: "hle",
                        pc_a,
                        pc_b,
                        detail: format!("HLE events: {hle_a:?} vs {hle_b:?}"),
                    });
                }
            }

            if step_diverged {
                prefix_broken = true;
            } else if !prefix_broken {
                common_prefix_insns += 1;
            }
        }

        // 若前缀控制流未分叉但长度不同，补充一条 length 截断差异
        if first_control_divergence_idx.is_none() && a.len() != b.len() {
            let pc_a = a.get(min_len).map(|r| r.pc).unwrap_or(0);
            let pc_b = b.get(min_len).map(|r| r.pc).unwrap_or(0);
            if diffs.len() < cap {
                diffs.push(TraceDiffEntry {
                    idx: min_len,
                    kind: "length",
                    pc_a,
                    pc_b,
                    detail: format!(
                        "trace length diverged: A={} insns vs B={} insns",
                        a.len(),
                        b.len()
                    ),
                });
            }
        }

        TraceDiffSummary {
            total_a: a.len(),
            total_b: b.len(),
            common_prefix_insns,
            first_control_divergence_idx,
            first_data_divergence_idx,
            diffs,
        }
    }

    /// 双跑差分 + 自动反向污点联动：比较 A/B 两次 Trace 在 `[target_addr, target_addr + len)` 上的最终字节差异，
    /// 并对每个连续差异段在 A/B 两侧自动执行反向污点切片，直接定位导致每个协议字段不同的起源输入！
    pub fn diff_taint_bytes(
        a: &TraceReader,
        b: &TraceReader,
        target_addr: u64,
        len: usize,
        max_insns: usize,
    ) -> DiffTaintReport {
        use crate::tracer::taint::{TaintOptions, TaintSeed};

        let capped_len = len.min(4096);
        let bytes_a = a.reconstruct_mem_at(target_addr, capped_len, u32::MAX);
        let bytes_b = b.reconstruct_mem_at(target_addr, capped_len, u32::MAX);

        let mut identical = 0usize;
        let mut differing = 0usize;
        let mut spans: Vec<DiffTaintByteSpan> = Vec::new();
        const MAX_TAINT_SPANS: usize = 64;
        let mut i = 0usize;
        while i < capped_len {
            if bytes_a[i] == bytes_b[i] {
                if bytes_a[i].is_some() {
                    identical += 1;
                }
                i += 1;
                continue;
            }
            let start = i;
            while i < capped_len && bytes_a[i] != bytes_b[i] {
                differing += 1;
                i += 1;
            }
            if spans.len() >= MAX_TAINT_SPANS {
                continue;
            }
            let span_len = i - start;
            let span_addr = target_addr.wrapping_add(start as u64);
            let seed = TaintSeed::Mem {
                addr: span_addr,
                len: span_len,
            };
            let opts = TaintOptions {
                max_insns,
                max_steps: 256,
                ..Default::default()
            };
            let rep_a = a.taint_backward(&seed, &opts);
            let rep_b = b.taint_backward(&seed, &opts);
            spans.push(DiffTaintByteSpan {
                offset: start,
                addr: span_addr,
                len: span_len,
                bytes_a: bytes_a[start..i].to_vec(),
                bytes_b: bytes_b[start..i].to_vec(),
                origins_a_regs: rep_a.tainted_regs.into_iter().map(|(n, _)| n).collect(),
                origins_a_mem: rep_a
                    .tainted_mem_ranges
                    .into_iter()
                    .map(|(ad, l, _)| (ad, l))
                    .collect(),
                origins_a_hle: rep_a.origin_annotations,
                origins_b_regs: rep_b.tainted_regs.into_iter().map(|(n, _)| n).collect(),
                origins_b_mem: rep_b
                    .tainted_mem_ranges
                    .into_iter()
                    .map(|(ad, l, _)| (ad, l))
                    .collect(),
                origins_b_hle: rep_b.origin_annotations,
            });
        }

        DiffTaintReport {
            target_addr,
            len: capped_len,
            identical_bytes: identical,
            differing_bytes: differing,
            spans,
        }
    }

    /// 构建基于 `BL` / `BLR` / `RET` 的时间轴调用树（自动忽略未落入 Trace 过滤范围的外部调用）
    pub fn build_calltree(&self) -> Vec<CallTreeNode> {
        struct ActiveFrame {
            node_idx: usize,
            return_addr: u64,
        }

        let mut nodes: Vec<CallTreeNode> = Vec::new();
        let mut stack: Vec<ActiveFrame> = Vec::new();
        let total = self.idx_count;
        if total == 0 {
            return nodes;
        }

        // 根节点代表整个 Trace 入口函数
        let root_pc = read_packed::<TraceRecord>(&self.idx_buf, 0).pc;
        nodes.push(CallTreeNode {
            target_pc: root_pc,
            caller_pc: 0,
            start_idx: 0,
            end_idx: total - 1,
            depth: 0,
        });

        for idx in 0..total.saturating_sub(1) {
            let cur = read_packed::<TraceRecord>(&self.idx_buf, idx);
            let next = read_packed::<TraceRecord>(&self.idx_buf, idx + 1);
            let pc = cur.pc;
            let op = cur.opcode;
            let next_pc = next.pc;

            // 若当前 PC 已回到调用栈上某帧的 return_addr（例如经 .plt 调外部 HLE 返回，未经过模块内 RET）
            if let Some(pos) = stack.iter().rposition(|f| f.return_addr == pc) {
                while stack.len() > pos {
                    if let Some(frame) = stack.pop() {
                        nodes[frame.node_idx].end_idx = idx.saturating_sub(1);
                    }
                }
            }

            let is_bl = (op & 0xFC00_0000) == 0x9400_0000;
            let is_blr = (op & 0xFFFF_FC1F) == 0xD63F_0000;
            let is_ret = (op & 0xFFFF_FC1F) == 0xD65F_0000;

            if (is_bl || is_blr) && next_pc != pc.wrapping_add(4) {
                let depth = stack.len() + 1;
                let node_idx = nodes.len();
                nodes.push(CallTreeNode {
                    target_pc: next_pc,
                    caller_pc: pc,
                    start_idx: idx + 1,
                    end_idx: total - 1,
                    depth,
                });
                stack.push(ActiveFrame {
                    node_idx,
                    return_addr: pc.wrapping_add(4),
                });
            } else if is_ret {
                if let Some(pos) = stack.iter().rposition(|f| f.return_addr == next_pc) {
                    while stack.len() > pos {
                        if let Some(frame) = stack.pop() {
                            nodes[frame.node_idx].end_idx = idx;
                        }
                    }
                }
            }
        }

        nodes
    }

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
                if ext.kind == ExtKind::MemRead as u8 && ext.size_or_reg == 4 && (ext.addr & 3) == 0 {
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
                    let need_split = rc4_active
                        .get(&page)
                        .is_some_and(|cur| ext.seq_low32.saturating_sub(cur.last_seq) > RC4_WINDOW_GAP);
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
                        let table = if cand.is_inv { &AES_INV_SBOX } else { &AES_SBOX };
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
                    let table = if cand.is_inv { &AES_INV_SBOX } else { &AES_SBOX };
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

                    let emit_cluster = |groups: &mut Vec<CryptoHitGroup>,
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
            let min_consts = if matches!(algo, "CRC32" | "AES (ARMv8-CE)" | "Simon-128" | "TEA/XTEA")
            {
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
            .map(|g| (g.start_idx.saturating_sub(500), g.end_idx.saturating_add(500)))
            .collect();
        // 如果某窗口同时命中查表 CRC32 与单常量 CRC32（如 table[0x80] == 0xedb88320），保留查表命中避免重复报出
        let crc_tbl_ranges: Vec<(usize, usize)> = groups
            .iter()
            .filter(|g| matches!(g.algorithm, "CRC32 (Table)" | "CRC32C (Table)"))
            .map(|g| (g.start_idx.saturating_sub(256), g.end_idx.saturating_add(256)))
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

    fn attribute_pre_exec(&self, raw_idx: usize, raw_rec: TraceRecord) -> (usize, TraceRecord) {
        if raw_idx > 0 {
            if let Some(prev) = self.get(raw_idx - 1) {
                if raw_rec.seq_low32 == prev.seq_low32.wrapping_add(1) {
                    return (raw_idx - 1, prev);
                }
            }
        }
        (raw_idx, raw_rec)
    }

    fn build_seq_index_map(&self) -> HashMap<u32, usize> {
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

#[inline]
fn is_matching_hle_meta(rec: ExtRecord, next: ExtRecord) -> bool {
    let rec_seq = rec.seq_low32;
    let next_seq = next.seq_low32;
    let rec_addr = rec.addr;
    let next_addr = next.addr;
    next.kind == ExtKind::HleMeta as u8 && next_seq == rec_seq && next_addr == rec_addr
}

#[inline]
fn range_overlaps_u128(a_start: u64, a_len: u64, b_start: u64, b_len: u64) -> bool {
    let a0 = a_start as u128;
    let a1 = a0 + a_len as u128;
    let b0 = b_start as u128;
    let b1 = b0 + b_len as u128;
    a0 < b1 && b0 < a1
}

#[inline]
fn read_packed<T: Copy>(buf: &[u8], index: usize) -> T {
    let offset = index
        .checked_mul(size_of::<T>())
        .expect("trace record index overflow");
    let end = offset
        .checked_add(size_of::<T>())
        .expect("trace record offset overflow");
    assert!(end <= buf.len(), "trace record read out of bounds");
    // SAFETY: 已在 release 与 debug 模式下显式校验 end <= buf.len()
    unsafe { ptr::read_unaligned(buf.as_ptr().add(offset) as *const T) }
}

// ============================================================================
// 多 Trace 协议差分（batch-diff）：跨 N 份轨迹自动对齐输入/输出缓冲并分类每字节动态性
// ============================================================================

/// 跨多样本同一偏移字节的变化类别
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BatchDiffByteClass {
    /// 所有样本完全恒定
    Const(u8),
    /// 跨样本按固定非零步长单调变化（如自增序列号 `seq`）
    Monotonic { start: u8, step: i16 },
    /// 仅取少量离散值（例如开关标志/协议枚举）
    Enum(Vec<u8>),
    /// 动态变化（随机 nonce / 时间戳 / 密文 / CRC 校验字节）
    Dynamic,
}

impl BatchDiffByteClass {
    pub fn tag(&self) -> &'static str {
        match self {
            Self::Const(_) => "CONST",
            Self::Monotonic { .. } => "MONO",
            Self::Enum(_) => "ENUM",
            Self::Dynamic => "DYN",
        }
    }
}

/// 单个相对字节偏移的跨样本差分画像
#[derive(Debug, Clone)]
pub struct BatchDiffByteStat {
    pub offset: usize,
    pub class: BatchDiffByteClass,
    pub values: Vec<Option<u8>>,
}

/// 多 Trace 协议差分选项
#[derive(Debug, Clone)]
pub struct BatchDiffOptions {
    /// 可选：对齐到指定 PC（绝对地址或模块相对偏移）的首次调用窗口
    pub align_pc: Option<u64>,
    /// 可选：当 `--pc` 形如 `libfoo.so+0x100` 时保留目标模块名，按每份轨迹自身模块表独立解析（跨 ASLR）
    pub align_module: Option<String>,
    /// 可选：当 `--pc` 为 `+0x100` 或 `libfoo.so+0x100` 相对偏移时置 `true`
    pub align_is_relative: bool,
    /// 可选：从对齐 PC 入口（未指定 `--pc` 时默认 `idx=0`）时的指定寄存器读取缓冲区首地址（如 `X0` = 0）
    pub buf_ptr_reg: Option<u8>,
    /// 可选：配合 `buf_ptr_reg`，从指定寄存器读取缓冲区长度（如 `X1` = 1，类似 `X0[0..X1]`）
    pub buf_len_reg: Option<u8>,
    /// 若为 `true` 则对齐输入缓冲（先读/只读），否则对齐输出缓冲（写入，默认 `false`）
    pub align_input: bool,
    /// 最大比对字节数（默认 256）
    pub max_len: usize,
    /// 仅取指定精确长度的候选缓冲（`None` 时自动按多样本公共长度择优）
    pub exact_len: Option<usize>,
}

impl Default for BatchDiffOptions {
    fn default() -> Self {
        Self {
            align_pc: None,
            align_module: None,
            align_is_relative: false,
            buf_ptr_reg: None,
            buf_len_reg: None,
            align_input: false,
            max_len: 256,
            exact_len: None,
        }
    }
}

/// 多 Trace 协议差分报告
#[derive(Debug, Clone)]
pub struct BatchDiffReport {
    pub trace_labels: Vec<String>,
    pub aligned_pc: Option<u64>,
    pub align_kind: &'static str,
    pub aligned_len: usize,
    /// 每份轨迹实际提取到的 `(label, buf_base_addr, bytes)`（`None` 表示该偏移字节未知，绝不伪造 0x00）
    pub per_trace_buffers: Vec<(String, u64, Vec<Option<u8>>)>,
    pub bytes: Vec<BatchDiffByteStat>,
    pub const_count: usize,
    pub mono_count: usize,
    pub enum_count: usize,
    pub dyn_count: usize,
}

impl BatchDiffReport {
    pub fn format_summary(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "# 多 Trace 协议差分: 样本数={} | 对齐类型={} | 对齐长度={}B | CONST={} | MONO={} | ENUM={} | DYN={}\n",
            self.trace_labels.len(),
            self.align_kind,
            self.aligned_len,
            self.const_count,
            self.mono_count,
            self.enum_count,
            self.dyn_count
        ));
        if let Some(pc) = self.aligned_pc {
            out.push_str(&format!("# 对齐 PC: 0x{pc:016x}\n"));
        }
        out.push_str("\n## 1. 各样本对齐缓冲区\n");
        for (i, (label, addr, buf)) in self.per_trace_buffers.iter().enumerate() {
            let preview_n = buf.len().min(64);
            let hex: String = buf[..preview_n]
                .iter()
                .map(|b| b.map(|v| format!("{v:02x}")).unwrap_or_else(|| "??".into()))
                .collect::<Vec<_>>()
                .join(" ");
            let ellipsis = if buf.len() > preview_n { " ..." } else { "" };
            out.push_str(&format!(
                "  [#{i}] {label} @ 0x{addr:016x} ({}B): {hex}{ellipsis}\n",
                buf.len()
            ));
        }

        if !self.bytes.is_empty() {
            // 按连续类别区间汇总（一眼看清报文头/序号/随机数/密文/校验位结构）
            out.push_str("\n## 2. 协议字节结构分段\n");
            let mut seg_start = 0usize;
            while seg_start < self.bytes.len() {
                let tag = self.bytes[seg_start].class.tag();
                let mut seg_end = seg_start + 1;
                while seg_end < self.bytes.len() && self.bytes[seg_end].class.tag() == tag {
                    seg_end += 1;
                }
                let span_len = seg_end - seg_start;
                let detail = match &self.bytes[seg_start].class {
                    BatchDiffByteClass::Const(_) => {
                        let hex: String = self.bytes[seg_start..seg_end]
                            .iter()
                            .take(16)
                            .map(|b| match b.class {
                                BatchDiffByteClass::Const(v) => format!("{v:02x}"),
                                _ => "??".to_string(),
                            })
                            .collect::<Vec<_>>()
                            .join(" ");
                        format!("固定值=[{hex}{}]", if span_len > 16 { " ..." } else { "" })
                    }
                    BatchDiffByteClass::Monotonic { start, step } => {
                        format!("单调步进 start=0x{start:02x}, step={step:+}")
                    }
                    BatchDiffByteClass::Enum(vals) => {
                        let vs: Vec<String> = vals.iter().map(|v| format!("0x{v:02x}")).collect();
                        format!("离散枚举=[{}]", vs.join(", "))
                    }
                    BatchDiffByteClass::Dynamic => "动态/随机/密文/校验".to_string(),
                };
                out.push_str(&format!(
                    "  +0x{:02x}..+0x{:02x} ({:>3}B) [{:<5}] {detail}\n",
                    seg_start, seg_end, span_len, tag
                ));
                seg_start = seg_end;
            }

            // 列出所有非恒定字节的逐样本取值（前 64 个差异偏移）
            let non_const: Vec<&BatchDiffByteStat> = self
                .bytes
                .iter()
                .filter(|b| !matches!(b.class, BatchDiffByteClass::Const(_)))
                .collect();
            if !non_const.is_empty() {
                out.push_str("\n## 3. 差异字节明细（前 64 处）\n");
                for b in non_const.into_iter().take(64) {
                    let vs: Vec<String> = b
                        .values
                        .iter()
                        .map(|v| v.map(|x| format!("{x:02x}")).unwrap_or_else(|| "??".into()))
                        .collect();
                    out.push_str(&format!(
                        "  +0x{:02x} [{:<5}]: [{}]\n",
                        b.offset,
                        b.class.tag(),
                        vs.join(", ")
                    ));
                }
            }
        }
        out
    }
}

/// 从单份轨迹提取候选 `(base_addr, bytes)` 连续缓冲列表（按 `align_input` 选读或写）
fn extract_trace_io_buffers(
    reader: &TraceReader,
    start_idx: usize,
    end_idx: usize,
    align_input: bool,
    max_len: usize,
) -> Vec<(u64, Vec<u8>)> {
    if reader.ext_len() == 0 || reader.is_empty() || start_idx > end_idx {
        return Vec::new();
    }
    let min_seq = reader.get(start_idx).map(|r| r.seq_low32).unwrap_or(0);
    let max_seq = reader
        .get(end_idx.min(reader.len() - 1))
        .map(|r| r.seq_low32)
        .unwrap_or(u32::MAX);
    // 记录窗口内每个字节地址的首次读值与最终写值
    let mut first_read: BTreeMap<u64, u8> = BTreeMap::new();
    let mut last_write: BTreeMap<u64, u8> = BTreeMap::new();
    let mut written_addrs: HashSet<u64> = HashSet::new();

    let ext_end = reader.ext_end_index_for_seq(max_seq);
    let ext_start = if reader.ext_monotonic && min_seq > 0 {
        reader
            .ext_end_index_for_seq(min_seq.saturating_sub(1))
            .min(ext_end)
    } else {
        0
    };
    let mut i = ext_start;
    while i < ext_end {
        let Some(ext) = reader.get_ext(i) else {
            break;
        };
        if ext.seq_low32 < min_seq || ext.seq_low32 > max_seq {
            i += 1;
            continue;
        }
        let kind = ExtKind::from_u8(ext.kind);
        match kind {
            Some(ExtKind::MemRead) => {
                let sz = (ext.size_or_reg as usize).clamp(1, 8);
                let raw = ext.value.to_le_bytes();
                for (b, &bv) in raw[..sz].iter().enumerate() {
                    let a = ext.addr.wrapping_add(b as u64);
                    if !written_addrs.contains(&a) {
                        first_read.entry(a).or_insert(bv);
                    }
                }
            }
            Some(ExtKind::MemWrite) => {
                let sz = (ext.size_or_reg as usize).clamp(1, 8);
                let raw = ext.value.to_le_bytes();
                for (b, &bv) in raw[..sz].iter().enumerate() {
                    let a = ext.addr.wrapping_add(b as u64);
                    written_addrs.insert(a);
                    last_write.insert(a, bv);
                }
            }
            Some(ExtKind::HleMemset) => {
                // 补齐不含合成 MemWrite 切片的 HLE memset/bzero 写入
                let fill = ext.size_or_reg;
                let len = ext.value.min(4096) as usize;
                for off in 0..len {
                    let a = ext.addr.wrapping_add(off as u64);
                    written_addrs.insert(a);
                    last_write.insert(a, fill);
                }
            }
            Some(ExtKind::HleMemcpy) => {
                // 补齐不含合成 MemWrite 切片的 HLE memcpy/memmove 载荷搬运
                let dst = ext.addr;
                let src = ext.value;
                let len = if i + 1 < ext_end {
                    if let Some(next) = reader.get_ext(i + 1) {
                        if is_matching_hle_meta(ext, next) {
                            i += 1;
                            next.value.min(4096) as usize
                        } else {
                            0
                        }
                    } else {
                        0
                    }
                } else {
                    0
                };
                if len > 0 {
                    let snapshot: Vec<Option<u8>> = (0..len)
                        .map(|off| {
                            let sa = src.wrapping_add(off as u64);
                            last_write.get(&sa).or_else(|| first_read.get(&sa)).copied()
                        })
                        .collect();
                    for (off, mb) in snapshot.into_iter().enumerate() {
                        let da = dst.wrapping_add(off as u64);
                        written_addrs.insert(da);
                        if let Some(bv) = mb {
                            last_write.insert(da, bv);
                        } else {
                            last_write.remove(&da);
                        }
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }

    let source = if align_input { &first_read } else { &last_write };
    let mut runs: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut cur_base: Option<u64> = None;
    let mut cur_prev = 0u64;
    let mut cur_bytes: Vec<u8> = Vec::new();

    for (&addr, &bv) in source {
        match cur_base {
            None => {
                cur_base = Some(addr);
                cur_prev = addr;
                cur_bytes.push(bv);
            }
            Some(_b) if addr == cur_prev.wrapping_add(1) => {
                cur_prev = addr;
                // 同一连续缓冲超过 max_len 时丢弃尾部而非另起一段，避免 rfind 选中缓冲尾部而非头部
                if cur_bytes.len() < max_len {
                    cur_bytes.push(bv);
                }
            }
            Some(b) => {
                if cur_bytes.len() >= 4 {
                    runs.push((b, std::mem::take(&mut cur_bytes)));
                } else {
                    cur_bytes.clear();
                }
                cur_base = Some(addr);
                cur_prev = addr;
                cur_bytes.push(bv);
            }
        }
    }
    if let Some(b) = cur_base {
        if cur_bytes.len() >= 4 {
            runs.push((b, cur_bytes));
        }
    }
    runs
}

/// 从函数入口 `start_idx` 前向追踪返回地址栈（镜像 `build_calltree`），定位匹配该次调用的 `RET` 指令下标；
/// 使用返回地址栈可在 `.plt -> HLE` 无录制 `RET` 直接跳回 `bl_pc+4` 时自动退栈，避免深度泄漏越过目标函数边界。
fn find_function_return_idx(reader: &TraceReader, start_idx: usize) -> usize {
    let last_idx = reader.len().saturating_sub(1);
    if start_idx >= last_idx {
        return last_idx;
    }
    let mut ret_stack: Vec<u64> = Vec::new();
    for idx in start_idx..=last_idx {
        let Some(rec) = reader.get(idx) else {
            break;
        };
        if let Some(pos) = ret_stack.iter().rposition(|&ra| ra == rec.pc) {
            ret_stack.truncate(pos);
        }
        let op = rec.opcode;
        let is_call = (op & 0xFC00_0000) == 0x9400_0000 // BL
            || (op & 0xFFFF_FC1F) == 0xD63F_0000 // BLR
            || (op & 0xFEFF_F800) == 0xD63F_0800; // BLRAA/BLRAB/BLRAAZ/BLRABZ
        let is_ret = (op & 0xFFFF_FC1F) == 0xD65F_0000 // RET
            || op == 0xD65F_0BFF // RETAA
            || op == 0xD65F_0FFF; // RETAB
        if is_call {
            // 排除 ARM64 `BL .+4` 与内联 HLE 桩（下条 PC 直接落回 bl_pc + 4）
            let is_inline = reader
                .get(idx + 1)
                .is_some_and(|n| n.pc == rec.pc.wrapping_add(4));
            if !is_inline {
                ret_stack.push(rec.pc.wrapping_add(4));
            }
        } else if is_ret {
            if ret_stack.is_empty() {
                return idx;
            }
            if let Some(n) = reader.get(idx + 1) {
                if let Some(pos) = ret_stack.iter().rposition(|&ra| ra == n.pc) {
                    ret_stack.truncate(pos);
                } else {
                    ret_stack.pop();
                }
            } else {
                ret_stack.pop();
            }
        }
    }
    last_idx
}

/// 在单份轨迹模块表中解析 `align_pc`（两遍匹配：精确名/basename 优先，其次子串）
fn resolve_align_pc_in_trace(reader: &TraceReader, opts: &BatchDiffOptions) -> Option<u64> {
    let target = opts.align_pc?;
    if let Some(ref lib) = opts.align_module {
        let m = reader
            .modules()
            .iter()
            .find(|m| m.name == *lib || m.basename() == lib.as_str())
            .or_else(|| reader.modules().iter().find(|m| m.name.contains(lib.as_str())))?;
        return Some(m.base.wrapping_add(target));
    }
    if opts.align_is_relative {
        let base = reader
            .archive_base_addr()
            .or_else(|| reader.modules().first().map(|m| m.base))?;
        return Some(base.wrapping_add(target));
    }
    Some(target)
}

/// 对 N 份同入口轨迹执行多样本协议字节差分，自动分类 `CONST` / `MONO` / `ENUM` / `DYN`
pub fn batch_diff_traces(
    traces: &[(String, &TraceReader)],
    opts: &BatchDiffOptions,
) -> BatchDiffReport {
    let align_kind = if opts.align_input { "input" } else { "output" };
    let trace_labels: Vec<String> = traces.iter().map(|(l, _)| l.clone()).collect();
    if traces.is_empty() {
        return BatchDiffReport {
            trace_labels,
            aligned_pc: opts.align_pc,
            align_kind,
            aligned_len: 0,
            per_trace_buffers: Vec::new(),
            bytes: Vec::new(),
            const_count: 0,
            mono_count: 0,
            enum_count: 0,
            dyn_count: 0,
        };
    }

    // 若调用方显式指定 `--buf x0:512` 或 `--exact-len 512` 且大于默认 max_len=256，自动放宽 max_len 防止静默截断
    let max_len = opts.max_len.max(opts.exact_len.unwrap_or(0)).max(1);
    let mut all_cands: Vec<Vec<(u64, Vec<Option<u8>>)>> = Vec::with_capacity(traces.len());
    for (_, reader) in traces {
        let resolved_pc = resolve_align_pc_in_trace(reader, opts);
        let found_idx = if opts.align_pc.is_some() {
            let Some(tpc) = resolved_pc else {
                // 指定了 --pc 但在当前轨迹中无法解析目标模块/基址：严禁静默回退全轨迹
                all_cands.push(Vec::new());
                continue;
            };
            let mut hit = None;
            for i in 0..reader.len() {
                if let Some(rec) = reader.get(i) {
                    if rec.pc == tpc {
                        hit = Some(i);
                        break;
                    }
                }
            }
            if hit.is_none() {
                all_cands.push(Vec::new());
                continue;
            }
            hit
        } else {
            None
        };

        // 若显式指定 `--buf ptr_reg[:len_reg]`，在对齐 PC（无 --pc 时默认 idx=0）重建寄存器并抓取 `ptr[0..len]`！
        if let Some(ptr_reg) = opts.buf_ptr_reg {
            let fi = found_idx.unwrap_or(0);
            let (regs, _) = reader.reconstruct_regs_at(fi);
            if let Some(ptr_addr) = regs.get(ptr_reg as usize).copied().flatten() {
                let raw_len_opt = opts
                    .exact_len
                    .or_else(|| {
                        opts.buf_len_reg
                            .and_then(|lr| regs.get(lr as usize).copied().flatten())
                            .map(|v| usize::try_from(v).unwrap_or(max_len))
                    })
                    .or(Some(max_len));
                let raw_len = raw_len_opt.unwrap_or(0).min(max_len);
                if raw_len == 0 {
                    all_cands.push(Vec::new());
                    continue;
                }
                let fi_seq = reader.get(fi).map(|r| r.seq_low32).unwrap_or(0);
                // `--output` 且指定了 `--pc` 时精确截止至该函数匹配的 `RET`（避免函数返回后堆/栈复用覆写脏数据）
                let out_end_idx = if found_idx.is_some() {
                    find_function_return_idx(reader, fi)
                } else {
                    reader.len().saturating_sub(1)
                };
                let out_seq = reader
                    .get(out_end_idx)
                    .map(|r| r.seq_low32)
                    .unwrap_or(u32::MAX);
                let snap = if opts.align_input {
                    reader.reconstruct_mem_with_reads_at(ptr_addr, raw_len, fi_seq, true)
                } else {
                    let wr = reader.reconstruct_mem_at(ptr_addr, raw_len, out_seq);
                    if wr.iter().any(Option::is_some) {
                        wr
                    } else {
                        // 目标缓冲全程未被写入（调用方传的是只读输入缓冲），自动补充读取值
                        reader.reconstruct_mem_with_reads_at(ptr_addr, raw_len, fi_seq, true)
                    }
                };
                if snap.iter().any(Option::is_some) {
                    all_cands.push(vec![(ptr_addr, snap)]);
                    continue;
                }
            }
            all_cands.push(Vec::new());
            continue;
        }

        let (s_idx, e_idx) = if let Some(fi) = found_idx {
            (fi, find_function_return_idx(reader, fi))
        } else {
            (0, reader.len().saturating_sub(1))
        };
        let extracted: Vec<(u64, Vec<Option<u8>>)> =
            extract_trace_io_buffers(reader, s_idx, e_idx, opts.align_input, max_len)
                .into_iter()
                .map(|(a, bs)| (a, bs.into_iter().map(Some).collect()))
                .collect();
        all_cands.push(extracted);
    }

    // 选择在所有轨迹中共同出现频率最高且长度最大的缓冲长度（若指定 exact_len 则优先精确长度）
    let mut len_presence: HashMap<usize, usize> = HashMap::new();
    for cands in &all_cands {
        let uniq: HashSet<usize> = cands.iter().map(|(_, b)| b.len()).collect();
        for l in uniq {
            *len_presence.entry(l).or_insert(0) += 1;
        }
    }
    let target_len = opts.exact_len.or_else(|| {
        len_presence
            .into_iter()
            .max_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)))
            .map(|(l, _)| l)
    });

    let mut per_trace_buffers: Vec<(String, u64, Vec<Option<u8>>)> = Vec::with_capacity(traces.len());
    for ((label, _), cands) in traces.iter().zip(all_cands) {
        let picked = target_len
            .and_then(|tl| cands.iter().rfind(|(_, b)| b.len() == tl).cloned())
            .or_else(|| cands.into_iter().max_by_key(|(_, b)| b.len()));
        if let Some((addr, buf)) = picked {
            per_trace_buffers.push((label.clone(), addr, buf));
        } else {
            per_trace_buffers.push((label.clone(), 0, Vec::new()));
        }
    }

    let aligned_len = per_trace_buffers
        .iter()
        .map(|(_, _, b)| b.len())
        .filter(|&l| l > 0)
        .min()
        .unwrap_or(0)
        .min(max_len);

    let mut bytes = Vec::with_capacity(aligned_len);
    let mut const_count = 0usize;
    let mut mono_count = 0usize;
    let mut enum_count = 0usize;
    let mut dyn_count = 0usize;

    for off in 0..aligned_len {
        let values: Vec<Option<u8>> = per_trace_buffers
            .iter()
            .map(|(_, _, b)| b.get(off).copied().flatten())
            .collect();
        let present: Vec<u8> = values.iter().filter_map(|&v| v).collect();
        let class = classify_byte_series(&present);
        match class {
            BatchDiffByteClass::Const(_) => const_count += 1,
            BatchDiffByteClass::Monotonic { .. } => mono_count += 1,
            BatchDiffByteClass::Enum(_) => enum_count += 1,
            BatchDiffByteClass::Dynamic => dyn_count += 1,
        }
        bytes.push(BatchDiffByteStat {
            offset: off,
            class,
            values,
        });
    }

    BatchDiffReport {
        trace_labels,
        aligned_pc: opts.align_pc,
        align_kind,
        aligned_len,
        per_trace_buffers,
        bytes,
        const_count,
        mono_count,
        enum_count,
        dyn_count,
    }
}

fn classify_byte_series(vals: &[u8]) -> BatchDiffByteClass {
    if vals.len() < 2 {
        return BatchDiffByteClass::Dynamic;
    }
    let first = vals[0];
    if vals.iter().all(|&v| v == first) {
        return BatchDiffByteClass::Const(first);
    }
    if vals.len() >= 3 {
        // 使用有符号 8-bit 模差：正确处理 0xFF -> 0x00 -> 0x01 (+1) 与 0x00 -> 0xFF -> 0xFE (-1)，
        // 并排除 step == -128（0x00/0x80 两值交替震荡）误判为单调。
        let step = (vals[1].wrapping_sub(vals[0]) as i8) as i16;
        if step != 0
            && step != -128
            && vals
                .windows(2)
                .all(|w| w[1] == w[0].wrapping_add(step as u8))
        {
            return BatchDiffByteClass::Monotonic { start: first, step };
        }
    }
    let mut uniq: Vec<u8> = vals.to_vec();
    uniq.sort_unstable();
    uniq.dedup();
    if vals.len() >= 4 && uniq.len() <= 3 && uniq.len() * 2 <= vals.len() {
        return BatchDiffByteClass::Enum(uniq);
    }
    BatchDiffByteClass::Dynamic
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_decoded_insn_cache_hits_misses_and_smc_overwrite() {
        let mut cache = DecodedInsnCache::new();
        let pc = 0x40_1000u64;
        // ADD x0, x1, x2 => 0x8B02_0020
        let add_op = 0x8B02_0020u32;
        assert!(cache.decode(add_op, pc).is_some());
        let d1 = cache.disasm(add_op, pc).to_string();
        assert!(d1.starts_with("add"), "unexpected disasm: {d1}");
        // Repeated call hits cache
        assert_eq!(cache.disasm(add_op, pc), d1);
        assert_eq!(cache.gpr_write_mask_x0_30(add_op, pc), 1u32 << 0);

        // Same PC with different opcode (SMC): cache must invalidate slot and decode new insn
        // SUB x5, x6, x7 => 0xCB07_00C5
        let sub_op = 0xCB07_00C5u32;
        let d2 = cache.disasm(sub_op, pc).to_string();
        assert!(d2.starts_with("sub"), "unexpected SMC disasm: {d2}");
        assert_eq!(cache.gpr_write_mask_x0_30(sub_op, pc), 1u32 << 5);

        let line = cache.format_instruction_with_options(pc, sub_op, Some((5, 0x1234)), true);
        assert!(line.contains("[cb0700c5]"));
        assert!(line.contains("X5 <- 0x0000000000001234"));
    }
}
