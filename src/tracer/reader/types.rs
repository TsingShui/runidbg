use std::path::{Path, PathBuf};

use memmap2::Mmap;

use crate::tracer::archive::TraceArchive;

/// 按约定自动定位与 raw `.idx` 轨迹同目录伴生的 `.ext` 扩展流文件：
/// 严格按文件头魔数 (`RTRC`) 判断是否为 `.rtrace` 压缩归档（而非仅看扩展名，兼容 `emu.trace.start({ output: "foo.rtrace" })` 产出的 raw `.idx` + `foo.rtrace.ext`）。
/// 若为 `.idx` 扩展名，优先匹配 `<stem>.ext` 再回退 `<path>.ext`；其他扩展名（如 `.trace` / raw `.rtrace`）优先匹配 `<path>.ext` 再回退 `<stem>.ext`。
pub fn resolve_sibling_ext_path(idx_path: &Path) -> Option<PathBuf> {
    if idx_path.is_dir() || TraceArchive::is_rtrace_file(idx_path) {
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
                    .map(|b| {
                        b.map(|v| format!("{v:02x}"))
                            .unwrap_or_else(|| "??".to_string())
                    })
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
pub(super) enum TraceBuffer {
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
