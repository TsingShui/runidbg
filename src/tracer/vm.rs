//! ARM64 定制字节码虚拟机（VM / OLLVM 控制流平坦化）离线专项分析引擎
//!
//! 直接基于 `trace.idx` + `trace.ext` 实现零插桩开销的离线分析：
//! 1. **自动识别调度循环（Dispatch Loop）与跳转表（Jump Table）**：统计热间接分支 `BR Xn` / `BLR Xn`
//!    的分发目标集合，语义校验 8B 绝对表与 4B 相对偏移表（彻底免疫 4B 字节码取指误判），
//!    并用 `bad64` 反推加载指令基址寄存器得到精确跳转表基址；
//! 2. **自动推断字节码 PC 寄存器 / 内存槽位与指令步长**：识别每次分发单调步进的寄存器（如 `X23`）
//!    或内存单元（如 `[X23]`），统计每类 Handler 实际消费的字节数直方图（4/8/12/… 字节）；
//! 3. **自定义指令字位域解码器**：支持声明 `op=[lsb, width]` 与多个操作数字段，自动输出 `op=49 f=[1,5,0,7]`；
//! 4. **字节级虚拟寄存器堆符号化差分（即时感知基址搬家 + 跨帧分桶 + HLE 同步）**：
//!    给定 `baseReg`（如 `X25`）、`count`、`size`，即时响应 Handler 内 `baseReg` 搬家并按基址分桶保存影子帧，
//!    完整兼容窄写/高半写/宽写与 `HleMemcpy`/`HleMemset`。

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::tracer::analysis::{format_svc_inline, SymbolResolver};
use crate::tracer::reader::TraceReader;
use crate::tracer::record::{ExtKind, ExtRecord};
use crate::tracer::taint::{format_reg_slot, parse_reg_slot};

/// 位域定义：`[lsb, lsb + width - 1]`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VmBitField {
    pub lsb: u8,
    pub width: u8,
}

impl VmBitField {
    pub fn new(lsb: u8, width: u8) -> Option<Self> {
        if lsb >= 64 || width == 0 || (lsb as u16 + width as u16) > 64 {
            return None;
        }
        Some(Self { lsb, width })
    }

    #[inline]
    pub fn extract(&self, word: u64) -> u64 {
        let shifted = word >> self.lsb;
        if self.width >= 64 {
            shifted
        } else {
            shifted & ((1u64 << self.width) - 1)
        }
    }
}

/// 字节码指令字位域布局（如 `op=[6,6], fields=[[12,5],[17,5],[22,5],[27,5]]`）
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VmWordLayout {
    pub op: VmBitField,
    pub fields: Vec<VmBitField>,
}

/// 解码后的单条字节码指令字
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VmDecodedWord {
    pub raw: u64,
    pub op: u64,
    pub fields: Vec<u64>,
}

impl VmDecodedWord {
    pub fn format_compact(&self) -> String {
        if self.fields.is_empty() {
            format!("op={}", self.op)
        } else {
            let fs: Vec<String> = self.fields.iter().map(|v| v.to_string()).collect();
            format!("op={} f=[{}]", self.op, fs.join(","))
        }
    }
}

impl VmWordLayout {
    pub fn decode(&self, word: u64) -> VmDecodedWord {
        let op = self.op.extract(word);
        let fields = self.fields.iter().map(|f| f.extract(word)).collect();
        VmDecodedWord {
            raw: word,
            op,
            fields,
        }
    }

    /// 解析 CLI 布局字符串，格式：`[name:]<op_lsb>:<op_width>[,[name:]<f0_lsb>[:<f0_width>],...]`
    /// 例如 `"6:6,12:5,17:5,22:5,27:5"`、`"op:0:8,dst:8:4,src1:12:4"` 或省略字段宽度 `"6:6,12,17,22,27"`
    pub fn parse_spec(spec: &str) -> Result<Self, String> {
        let parts: Vec<&str> = spec
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if parts.is_empty() {
            return Err("layout 不能为空，示例: 6:6,12:5,17:5,22:5,27:5".to_string());
        }
        let is_ident = |s: &str| {
            s.bytes()
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic() || c == b'_')
        };
        let parse_pair = |s: &str| -> Result<(u8, Option<u8>), String> {
            let segs: Vec<&str> = s.split(':').map(str::trim).collect();
            let (a_str, b_opt) = match segs.as_slice() {
                [lsb] => (*lsb, None),
                [a, b] => {
                    // 仅当首段为合法标识符（字母/下划线开头）时视作 `name:lsb`，否则按 `lsb:width` 严格校验数值
                    if is_ident(a) {
                        (*b, None)
                    } else {
                        (*a, Some(*b))
                    }
                }
                [name, lsb, width] => {
                    if !is_ident(name) {
                        return Err(format!(
                            "无效的位域名称 `{name}`（期望标识符如 op/dst/src1）"
                        ));
                    }
                    (*lsb, Some(*width))
                }
                _ => {
                    return Err(format!(
                        "无效的位域段 `{s}`（支持 `<lsb>:<width>` 或 `<name>:<lsb>:<width>`）"
                    ))
                }
            };
            let lsb = a_str
                .parse::<u8>()
                .map_err(|_| format!("无效位偏移: {a_str}"))?;
            let width = match b_opt {
                Some(b) => Some(b.parse::<u8>().map_err(|_| format!("无效位宽: {b}"))?),
                None => None,
            };
            Ok((lsb, width))
        };

        let (op_lsb, op_w_opt) = parse_pair(parts[0])?;
        let op_w = op_w_opt.ok_or_else(|| "首项 op 必须指定宽度 <lsb>:<width>".to_string())?;
        let op = VmBitField::new(op_lsb, op_w)
            .ok_or_else(|| format!("op 位域越界: lsb={op_lsb}, width={op_w}"))?;

        let raw_fields: Vec<(u8, Option<u8>)> = parts[1..]
            .iter()
            .map(|p| parse_pair(p))
            .collect::<Result<_, _>>()?;
        let mut fields = Vec::with_capacity(raw_fields.len());
        for (i, &(lsb, w_opt)) in raw_fields.iter().enumerate() {
            let width = match w_opt {
                Some(w) => w,
                None => {
                    if let Some(&(next_lsb, _)) = raw_fields.get(i + 1) {
                        if next_lsb > lsb && (next_lsb - lsb) <= 16 {
                            next_lsb - lsb
                        } else {
                            5u8.min(64u8.saturating_sub(lsb))
                        }
                    } else {
                        5u8.min(64u8.saturating_sub(lsb))
                    }
                }
            };
            let bf = VmBitField::new(lsb, width)
                .ok_or_else(|| format!("字段位域越界: lsb={lsb}, width={width}"))?;
            fields.push(bf);
        }
        Ok(Self { op, fields })
    }
}

/// 离线虚拟寄存器堆追踪配置
#[derive(Debug, Clone)]
pub struct VmRegfileConfig {
    /// 基址寄存器槽位（0..=31，如 X25 = 25）
    pub base_reg: u8,
    /// 虚拟寄存器数量（默认 32，范围 1..=256）
    pub count: usize,
    /// 单个虚拟寄存器字节宽（4 或 8，默认 8）
    pub size: u8,
}

/// 离线 VM 分析配置
#[derive(Debug, Clone)]
pub struct VmAnalysisOptions {
    /// 手动指定调度点 PC（`None` 时自动选取最高分热间接分支）
    pub dispatcher_pc: Option<u64>,
    /// 手动指定字节码指针寄存器槽位（如 `X23` = 23；`None` 时自动推断）
    pub bc_reg: Option<u8>,
    /// 字节码指针是否存放在 `[bc_reg]` 内存中（即一级间接指针，须配合 `bc_reg` 使用）
    pub bc_deref: bool,
    /// 可选：直接指定存放字节码指针的内存地址（`bc_deref` 的定址形式，与 `bc_reg` 互斥）
    pub bc_ptr_addr: Option<u64>,
    /// 可选：虚拟寄存器堆符号化差分配置
    pub regfile: Option<VmRegfileConfig>,
    /// 可选：字节码指令字位域解码器
    pub layout: Option<VmWordLayout>,
    /// 识别调度点所需最少不同 handler 目标数（默认 3）
    pub min_handlers: usize,
    /// 识别调度点所需最少执行次数（默认 4）
    pub min_dispatches: usize,
    /// 是否合并共享同一 `bc_mem`（或 `bc_reg`）的分布式多派发点（如多个 `br` 共享同一字节码槽位）
    pub merge_by_bcmem: bool,
    /// 可选：起始指令下标（含；等价 `--seq-range <start>..<end>`）
    pub min_idx: Option<usize>,
    /// 可选：结束指令下标（含；等价 `--seq-range <start>..<end>`）
    pub max_idx: Option<usize>,
    /// 最多扫描的原生指令条数（0 = 全部）
    pub max_insns: usize,
    /// 报告中最多保留的详细 VM 步数（0 = 全部，默认 256）
    pub max_steps: usize,
}

impl Default for VmAnalysisOptions {
    fn default() -> Self {
        Self {
            dispatcher_pc: None,
            bc_reg: None,
            bc_deref: false,
            bc_ptr_addr: None,
            regfile: None,
            layout: None,
            min_handlers: 3,
            min_dispatches: 4,
            merge_by_bcmem: false,
            min_idx: None,
            max_idx: None,
            max_insns: 0,
            max_steps: 256,
        }
    }
}

/// 自动发现的 VM 调度循环候选点
#[derive(Debug, Clone)]
pub struct VmDispatcherCandidate {
    pub pc: u64,
    pub kind: &'static str, // "br" | "blr"
    pub target_reg: u8,
    pub total_dispatches: usize,
    pub unique_handlers: usize,
    pub jump_table_base: Option<u64>,
    pub jump_table_entry_size: Option<u8>,
    pub jump_table_load_pc: Option<u64>,
    pub detected_bc_reg: Option<u8>,
    pub detected_bc_mem_addr: Option<u64>,
    pub score: u64,
}

/// 单个 VM Handler 的聚合画像（对应自动化生成的 `vm_opmap`）
#[derive(Debug, Clone)]
pub struct VmHandlerStat {
    pub handler_pc: u64,
    pub opcodes: Vec<u64>,
    pub hit_count: usize,
    pub min_arm64_insns: usize,
    pub max_arm64_insns: usize,
    pub total_arm64_insns: u64,
    /// 字节码指针步长直方图：`step_bytes -> 出现次数`（如 `{4: 80, 8: 12}`）
    pub bc_step_hist: BTreeMap<i64, usize>,
    pub first_step: usize,
    pub first_trace_idx: usize,
}

impl VmHandlerStat {
    pub fn avg_arm64_insns(&self) -> f64 {
        if self.hit_count == 0 {
            0.0
        } else {
            self.total_arm64_insns as f64 / self.hit_count as f64
        }
    }
}

/// 单步 VM 虚拟寄存器差分
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VmRegDiff {
    pub reg_index: usize,
    pub old_val: Option<u64>,
    pub new_val: u64,
}

impl VmRegDiff {
    pub fn format_compact(&self) -> String {
        match self.old_val {
            Some(o) => format!("R[{}]: 0x{:x}->0x{:x}", self.reg_index, o, self.new_val),
            None => format!("R[{}]: ?->0x{:x}", self.reg_index, self.new_val),
        }
    }
}

/// VM 单步内发生的外部原生调用 / HLE / `SVC #0` 退出事件（VM-Exit 内联标注）
#[derive(Debug, Clone)]
pub struct VmExitCall {
    pub trace_idx: usize,
    pub call_pc: u64,
    pub target_pc: u64,
    /// `"call"`（外部 `BL`/`BLR`）、`"hle"`（HLE 摘要）或 `"svc"`（`SVC #0`）
    pub kind: &'static str,
    pub detail: Option<String>,
    pub args: [Option<u64>; 4],
    pub ret_x0: Option<u64>,
    /// 若该 VM-Exit 外部调用期间命中了已知 VM 派发器（嵌套 VMP 或同解释器重入），记录命中的派发器 PC 列表
    pub nested_vmp_dispatchers: Vec<u64>,
    /// 是否重入当前已选/已合并的同一套 VMP 解释器
    pub nested_vmp_reentrant: bool,
}

/// 单条恢复出的 VM 字节码执行步
#[derive(Debug, Clone)]
pub struct VmStep {
    pub step: usize,
    pub trace_idx: usize,
    pub seq: u32,
    pub dispatcher_pc: u64,
    pub handler_pc: u64,
    pub arm64_insns: usize,
    pub bc_pc: Option<u64>,
    pub bc_step: Option<i64>,
    pub raw_word: Option<u64>,
    pub decoded: Option<VmDecodedWord>,
    pub table_opcode: Option<u64>,
    pub regfile_base: Option<u64>,
    pub base_relocated: bool,
    pub reg_diffs: Vec<VmRegDiff>,
    /// 本步内触发的外部原生调用 / HLE / `SVC #0` 列表
    pub vm_exits: Vec<VmExitCall>,
}

/// 完整离线 VM 分析报告
#[derive(Debug, Clone)]
pub struct VmAnalysisReport {
    pub scanned_insns: usize,
    pub dispatchers: Vec<VmDispatcherCandidate>,
    pub selected_dispatcher: Option<u64>,
    /// 当开启 `--merge-by-bcmem` 时合并的分布式派发点列表
    pub merged_dispatchers: Vec<u64>,
    pub detected_bc_reg: Option<String>,
    pub detected_bc_mem_addr: Option<u64>,
    /// 自动扫描 Handler `[x_base, w_idx, uxtw #scale]` 推荐的 `(base_reg_name, reg_size_bytes, hit_count)`
    pub recommended_base_reg: Option<(String, u8, usize)>,
    /// 自动扫描 Handler `UBFX`/`LSR` 位域提取推荐的 `--layout` 规格串
    pub recommended_layout: Option<String>,
    pub total_vm_steps: usize,
    pub handlers: Vec<VmHandlerStat>,
    pub steps: Vec<VmStep>,
    /// 全量 VM 步（不受 `max_steps` 截断影响）的 VM-Exit 去重聚合：`(代表样本, 命中次数)`
    pub vm_exit_totals: Vec<(VmExitCall, usize)>,
}

impl VmAnalysisReport {
    /// 格式化为人类与 AI Agent 一眼可读的 VM 逆向画像与 `vm_opmap` 表格
    pub fn format_summary(&self, base_addr: u64) -> String {
        self.format_summary_with_resolver(base_addr, None)
    }

    /// 带可选 `SymbolResolver` 的 VM 分析报告格式化（自动标注 VM-Exit 目标符号）
    pub fn format_summary_with_resolver(
        &self,
        base_addr: u64,
        resolver: Option<&SymbolResolver>,
    ) -> String {
        let fmt_pc = |pc: u64| -> String {
            if let Some(res) = resolver {
                let sym = res.format_rel_and_sym(pc);
                if !sym.is_empty() {
                    return format!("0x{pc:016x} {sym}");
                }
            }
            if base_addr != 0 && pc >= base_addr {
                format!("0x{pc:016x} (+0x{:x})", pc - base_addr)
            } else {
                format!("0x{pc:016x}")
            }
        };

        let mut out = String::new();
        out.push_str(&format!(
            "# VM 离线专项分析: 扫描原生指令={} | 候选调度点={} | 选中调度点={} | 总 VM 步数={} | 唯一 Handler={}\n",
            self.scanned_insns,
            self.dispatchers.len(),
            self.selected_dispatcher
                .map(&fmt_pc)
                .unwrap_or_else(|| "无".to_string()),
            self.total_vm_steps,
            self.handlers.len()
        ));
        if self.merged_dispatchers.len() > 1 {
            let mlist: Vec<String> = self.merged_dispatchers.iter().map(|&p| fmt_pc(p)).collect();
            out.push_str(&format!(
                "# 分布式派发器已合并 ({} 个): {}\n",
                self.merged_dispatchers.len(),
                mlist.join(", ")
            ));
        }
        if let Some(ref reg) = self.detected_bc_reg {
            out.push_str(&format!("# 字节码 PC 寄存器: {reg}\n"));
        } else if let Some(addr) = self.detected_bc_mem_addr {
            out.push_str(&format!("# 字节码 PC 内存槽位: 0x{addr:016x}\n"));
        }
        if let Some((ref breg, rsz, hits)) = self.recommended_base_reg {
            out.push_str(&format!(
                "# 自动推荐 regfile: --base-reg {breg} --reg-size {rsz} (handler 索引访存命中 {hits} 次)\n"
            ));
        }
        if let Some(ref lay) = self.recommended_layout {
            out.push_str(&format!("# 自动推荐位域布局: --layout {lay}\n"));
        }

        if !self.dispatchers.is_empty() {
            out.push_str("\n## 1. 候选调度循环（Dispatch Loop & Jump Table）\n");
            for (i, d) in self.dispatchers.iter().take(8).enumerate() {
                let tbl = match (d.jump_table_base, d.jump_table_entry_size) {
                    (Some(b), Some(sz)) => format!(" table=0x{b:x} (entry={}B)", sz),
                    (Some(b), None) => format!(" table=0x{b:x}"),
                    _ => String::new(),
                };
                let bc = if let Some(r) = d.detected_bc_reg {
                    format!(" bc_reg={}", format_reg_slot(r))
                } else if let Some(a) = d.detected_bc_mem_addr {
                    format!(" bc_mem=0x{a:x}")
                } else {
                    String::new()
                };
                out.push_str(&format!(
                    "  [{}] {} ({} {}) | hits={} | handlers={} | score={}{}{}\n",
                    i,
                    fmt_pc(d.pc),
                    d.kind,
                    format_reg_slot(d.target_reg),
                    d.total_dispatches,
                    d.unique_handlers,
                    d.score,
                    tbl,
                    bc
                ));
            }
        }

        if !self.handlers.is_empty() {
            out.push_str("\n## 2. Handler 分布图（vm_opmap & 字节码步长统计）\n");
            for h in &self.handlers {
                let ops = if h.opcodes.is_empty() {
                    "-".to_string()
                } else {
                    let s: Vec<String> = h.opcodes.iter().take(6).map(|v| v.to_string()).collect();
                    if h.opcodes.len() > 6 {
                        format!("[{},..+{}]", s.join(","), h.opcodes.len() - 6)
                    } else {
                        format!("[{}]", s.join(","))
                    }
                };
                let steps_str = if h.bc_step_hist.is_empty() {
                    "-".to_string()
                } else {
                    let parts: Vec<String> = h
                        .bc_step_hist
                        .iter()
                        .map(|(st, cnt)| format!("{st:+}B×{cnt}"))
                        .collect();
                    parts.join(", ")
                };
                out.push_str(&format!(
                    "  handler={} | op={} | hits={:<5} | arm64={:.1} ({}..{}) | bc_step=[{}] | first=#{}\n",
                    fmt_pc(h.handler_pc),
                    ops,
                    h.hit_count,
                    h.avg_arm64_insns(),
                    h.min_arm64_insns,
                    h.max_arm64_insns,
                    steps_str,
                    h.first_trace_idx
                ));
            }
        }

        if !self.steps.is_empty() {
            out.push_str(&format!(
                "\n## 3. VM 执行轨迹（前 {} / {} 步）\n",
                self.steps.len(),
                self.total_vm_steps
            ));
            for st in &self.steps {
                let bc_part = match (st.bc_pc, st.bc_step) {
                    (Some(p), Some(d)) => format!(" bc=0x{p:x}({d:+}B)"),
                    (Some(p), None) => format!(" bc=0x{p:x}"),
                    _ => String::new(),
                };
                let op_part = if let Some(ref dec) = st.decoded {
                    format!(" {}", dec.format_compact())
                } else if let Some(op) = st.table_opcode {
                    format!(" op={op}")
                } else if let Some(w) = st.raw_word {
                    format!(" word=0x{w:x}")
                } else {
                    String::new()
                };
                let reloc = if st.base_relocated {
                    format!(" [REGFILE->0x{:x}]", st.regfile_base.unwrap_or(0))
                } else {
                    String::new()
                };
                let diffs = if st.reg_diffs.is_empty() {
                    String::new()
                } else {
                    let ds: Vec<String> =
                        st.reg_diffs.iter().map(VmRegDiff::format_compact).collect();
                    format!(" | {}", ds.join(", "))
                };
                let disp_tag = if self.merged_dispatchers.len() > 1 {
                    if base_addr != 0 && st.dispatcher_pc >= base_addr {
                        format!(" [d=+0x{:x}]", st.dispatcher_pc - base_addr)
                    } else {
                        format!(" [d=0x{:x}]", st.dispatcher_pc)
                    }
                } else {
                    String::new()
                };
                out.push_str(&format!(
                    "  step#{:04} idx=#{:06}{} h={} ({} insns){}{}{}{}\n",
                    st.step,
                    st.trace_idx,
                    disp_tag,
                    fmt_pc(st.handler_pc),
                    st.arm64_insns,
                    bc_part,
                    op_part,
                    reloc,
                    diffs
                ));
                for ex in &st.vm_exits {
                    match ex.kind {
                        "hle" | "svc" => {
                            if let Some(ref desc) = ex.detail {
                                out.push_str(&format!(
                                    "      VM_EXIT(#{}) -> {desc}\n",
                                    ex.trace_idx
                                ));
                            }
                        }
                        _ => {
                            let arg_s: Vec<String> = ex
                                .args
                                .iter()
                                .take(3)
                                .map(|a| {
                                    a.map(|v| format!("0x{v:x}"))
                                        .unwrap_or_else(|| "?".to_string())
                                })
                                .collect();
                            let ret_s =
                                ex.ret_x0.map(|v| format!(" = 0x{v:x}")).unwrap_or_default();
                            let tgt = fmt_pc(ex.target_pc);
                            let nested_tag = if ex.nested_vmp_dispatchers.is_empty() {
                                String::new()
                            } else {
                                let label = if ex.nested_vmp_reentrant {
                                    "re-entrant VMP"
                                } else {
                                    "nested VMP"
                                };
                                let ds: Vec<String> = ex
                                    .nested_vmp_dispatchers
                                    .iter()
                                    .take(4)
                                    .map(|&d| fmt_pc(d))
                                    .collect();
                                format!(" [{label}: {}]", ds.join(", "))
                            };
                            out.push_str(&format!(
                                "      VM_EXIT(#{}) -> {}({}){ret_s}{nested_tag}\n",
                                ex.trace_idx,
                                tgt,
                                arg_s.join(", ")
                            ));
                        }
                    }
                }
            }
        }

        // Section 4: 汇总全量 VM 轨迹（覆盖全部 total_vm_steps，不受 --limit 截断）触发的外部原生调用 / HLE / SVC
        if !self.vm_exit_totals.is_empty() {
            let mut exit_summary: BTreeMap<String, (usize, Option<String>, bool, BTreeSet<u64>)> =
                BTreeMap::new();
            for (ex, cnt) in &self.vm_exit_totals {
                let key = match ex.kind {
                    "hle" | "svc" => ex
                        .detail
                        .as_deref()
                        .and_then(|d| d.split('(').next())
                        .unwrap_or(ex.kind)
                        .to_string(),
                    _ => fmt_pc(ex.target_pc),
                };
                let sample = match ex.kind {
                    "hle" | "svc" => ex.detail.clone(),
                    _ => {
                        let args_s: Vec<String> = ex
                            .args
                            .iter()
                            .take(3)
                            .map(|a| a.map(|v| format!("0x{v:x}")).unwrap_or_else(|| "?".into()))
                            .collect();
                        let ret_s = ex.ret_x0.map(|v| format!(" = 0x{v:x}")).unwrap_or_default();
                        Some(format!("({}){ret_s}", args_s.join(", ")))
                    }
                };
                let ent = exit_summary
                    .entry(key)
                    .or_insert_with(|| (0, None, false, BTreeSet::new()));
                ent.0 += *cnt;
                if ent.1.is_none() {
                    ent.1 = sample;
                }
                ent.2 |= ex.nested_vmp_reentrant;
                ent.3.extend(ex.nested_vmp_dispatchers.iter().copied());
            }
            out.push_str(&format!(
                "\n## 4. VM-Exit 外部原生调用汇总（共 {} 类目标，覆盖全部 {} 步）\n",
                exit_summary.len(),
                self.total_vm_steps
            ));
            let mut rows: Vec<_> = exit_summary.into_iter().collect();
            rows.sort_by(|a, b| b.1 .0.cmp(&a.1 .0).then_with(|| a.0.cmp(&b.0)));
            for (target, (cnt, sample, is_reentrant, nested_disps)) in rows {
                let s = sample
                    .map(|x| format!(" | sample: {x}"))
                    .unwrap_or_default();
                let nested_tag = if nested_disps.is_empty() {
                    String::new()
                } else {
                    let label = if is_reentrant {
                        "re-entrant VMP"
                    } else {
                        "nested VMP"
                    };
                    let ds: Vec<String> = nested_disps.iter().take(4).map(|&d| fmt_pc(d)).collect();
                    format!(" [{label}: {}]", ds.join(", "))
                };
                out.push_str(&format!("  {target}  x{cnt}{nested_tag}{s}\n"));
            }
        }

        out
    }
}

/// 字节级虚拟寄存器影子槽（完整支持 1B/2B/4B/8B 窄写、高半写、宽写与 HLE memset/memcpy）
#[derive(Debug, Clone, Copy, Default)]
struct ShadowSlot {
    bytes: [u8; 8],
    known_mask: u8,
}

impl ShadowSlot {
    #[inline]
    fn value_opt(&self, slot_size: u8) -> Option<u64> {
        let valid_bits = if slot_size == 4 { 0x0Fu8 } else { 0xFFu8 };
        if (self.known_mask & valid_bits) == 0 {
            return None;
        }
        let raw = u64::from_le_bytes(self.bytes);
        Some(if slot_size == 4 {
            raw & 0xFFFF_FFFF
        } else {
            raw
        })
    }

    #[inline]
    fn write_byte(&mut self, idx: usize, val: u8) {
        if idx < 8 {
            self.bytes[idx] = val;
            self.known_mask |= 1u8 << idx;
        }
    }

    #[inline]
    fn clear_byte(&mut self, idx: usize) {
        if idx < 8 {
            self.bytes[idx] = 0;
            self.known_mask &= !(1u8 << idx);
        }
    }
}

/// 快速识别 ARM64 间接跳转指令：`BR Xn` 或 `BLR Xn`
#[inline]
fn decode_indirect_branch(opcode: u32) -> Option<(&'static str, u8)> {
    // BR Xn:  1101 0110 0001 1111 0000 00nn nnn0 0000 -> 0xD61F_0000, mask 0xFFFF_FC1F
    // BLR Xn: 1101 0110 0011 1111 0000 00nn nnn0 0000 -> 0xD63F_0000, mask 0xFFFF_FC1F
    let masked = opcode & 0xFFFF_FC1F;
    let rn = ((opcode >> 5) & 0x1F) as u8;
    if masked == 0xD61F_0000 {
        Some(("br", rn))
    } else if masked == 0xD63F_0000 {
        Some(("blr", rn))
    } else {
        None
    }
}

/// 用 `bad64` 提取加载指令的基址寄存器槽位（用于定位真实跳转表基址寄存器 `Rn`）
fn extract_load_base_reg(opcode: u32, pc: u64) -> Option<u8> {
    let insn = bad64::decode(opcode, pc).ok()?;
    for op in insn.operands() {
        let reg = match *op {
            bad64::Operand::MemReg(r)
            | bad64::Operand::MemOffset { reg: r, .. }
            | bad64::Operand::MemPreIdx { reg: r, .. }
            | bad64::Operand::MemPostIdxReg([r, _])
            | bad64::Operand::MemPostIdxImm { reg: r, .. }
            | bad64::Operand::MemExt { regs: [r, _], .. } => Some(r),
            _ => None,
        };
        if let Some(r) = reg {
            let name = format!("{r}");
            if let Some(slot) = parse_gpr_slot(&name) {
                return Some(slot);
            }
        }
    }
    None
}

/// 便捷解析寄存器名（复用 taint 模块映射，仅允许通用寄存器 X0..X30 / SP）
pub fn parse_gpr_slot(name: &str) -> Option<u8> {
    parse_reg_slot(name).filter(|&slot| slot <= 31)
}

/// 应用字节级写入区间到指定基址的影子寄存器堆，并记录本步 `(old_val, new_val)` 差分
#[allow(clippy::too_many_arguments)]
fn apply_regfile_bytes_write(
    shadow_rfs: &mut HashMap<u64, Vec<ShadowSlot>>,
    base: u64,
    cfg: &VmRegfileConfig,
    write_addr: u64,
    data: &[u8],
    record_diff: bool,
    cur_step_rf_writes: &mut BTreeMap<usize, (Option<u64>, u64)>,
) {
    let span = (cfg.count as u64).saturating_mul(cfg.size as u64);
    let rf_end = base.saturating_add(span);
    let w_end = write_addr.saturating_add(data.len() as u64);
    let ov_start = write_addr.max(base);
    let ov_end = w_end.min(rf_end);
    if ov_start >= ov_end {
        return;
    }

    let slots = shadow_rfs
        .entry(base)
        .or_insert_with(|| vec![ShadowSlot::default(); cfg.count]);
    let slot_sz = cfg.size as u64;
    let first_slot = ((ov_start - base) / slot_sz) as usize;
    let last_slot = (((ov_end - 1) - base) / slot_sz) as usize;

    for (slot_idx, slot) in slots
        .iter_mut()
        .enumerate()
        .take(last_slot.min(cfg.count - 1) + 1)
        .skip(first_slot)
    {
        let old_val = slot.value_opt(cfg.size);
        let slot_start = base + (slot_idx as u64) * slot_sz;
        let slot_end = slot_start + slot_sz;
        let b_start = ov_start.max(slot_start);
        let b_end = ov_end.min(slot_end);
        for a in b_start..b_end {
            let src_i = (a - write_addr) as usize;
            let dst_b = (a - slot_start) as usize;
            slot.write_byte(dst_b, data[src_i]);
        }
        if record_diff {
            if let Some(new_val) = slot.value_opt(cfg.size) {
                cur_step_rf_writes
                    .entry(slot_idx)
                    .and_modify(|e| e.1 = new_val)
                    .or_insert((old_val, new_val));
            }
        }
    }
}

/// 应用 HLE `memset`/`bzero`/`calloc_zero` 到当前影子寄存器堆
#[allow(clippy::too_many_arguments)]
fn apply_regfile_memset(
    shadow_rfs: &mut HashMap<u64, Vec<ShadowSlot>>,
    base: u64,
    cfg: &VmRegfileConfig,
    dst: u64,
    len: u64,
    fill_byte: u8,
    record_diff: bool,
    cur_step_rf_writes: &mut BTreeMap<usize, (Option<u64>, u64)>,
) {
    if len == 0 {
        return;
    }
    let span = (cfg.count as u64).saturating_mul(cfg.size as u64);
    let rf_end = base.saturating_add(span);
    let w_end = dst.saturating_add(len);
    let ov_start = dst.max(base);
    let ov_end = w_end.min(rf_end);
    if ov_start >= ov_end {
        return;
    }

    let slots = shadow_rfs
        .entry(base)
        .or_insert_with(|| vec![ShadowSlot::default(); cfg.count]);
    let slot_sz = cfg.size as u64;
    let first_slot = ((ov_start - base) / slot_sz) as usize;
    let last_slot = (((ov_end - 1) - base) / slot_sz) as usize;

    for (slot_idx, slot) in slots
        .iter_mut()
        .enumerate()
        .take(last_slot.min(cfg.count - 1) + 1)
        .skip(first_slot)
    {
        let old_val = slot.value_opt(cfg.size);
        let slot_start = base + (slot_idx as u64) * slot_sz;
        let slot_end = slot_start + slot_sz;
        let b_start = ov_start.max(slot_start);
        let b_end = ov_end.min(slot_end);
        for a in b_start..b_end {
            slot.write_byte((a - slot_start) as usize, fill_byte);
        }
        if record_diff {
            if let Some(new_val) = slot.value_opt(cfg.size) {
                cur_step_rf_writes
                    .entry(slot_idx)
                    .and_modify(|e| e.1 = new_val)
                    .or_insert((old_val, new_val));
            }
        }
    }
}

/// 应用 HLE `memcpy`/`memmove`/`realloc_copy` 到当前影子寄存器堆（跨帧/帧内拷贝保留已知字节，外部源置未知）
#[allow(clippy::too_many_arguments)]
fn apply_regfile_memcpy(
    shadow_rfs: &mut HashMap<u64, Vec<ShadowSlot>>,
    base: u64,
    cfg: &VmRegfileConfig,
    dst: u64,
    src: u64,
    len: u64,
    record_diff: bool,
    cur_step_rf_writes: &mut BTreeMap<usize, (Option<u64>, u64)>,
) {
    if len == 0 {
        return;
    }
    let span = (cfg.count as u64).saturating_mul(cfg.size as u64);
    let rf_end = base.saturating_add(span);
    let w_end = dst.saturating_add(len);
    let ov_start = dst.max(base);
    let ov_end = w_end.min(rf_end);
    if ov_start >= ov_end {
        return;
    }
    let copy_n = (ov_end - ov_start) as usize;
    let slot_sz = cfg.size as u64;

    // 先从已有影子帧快照源字节（支持重叠 memmove 与跨帧拷贝！）
    let mut src_snapshot: Vec<Option<u8>> = vec![None; copy_n];
    for (i, out_b) in src_snapshot.iter_mut().enumerate() {
        let src_a = src.wrapping_add(ov_start - dst).wrapping_add(i as u64);
        for (&fb, fslots) in shadow_rfs.iter() {
            if src_a >= fb && src_a < fb.saturating_add(span) {
                let s_idx = ((src_a - fb) / slot_sz) as usize;
                let b_idx = ((src_a - fb) % slot_sz) as usize;
                if let Some(sl) = fslots.get(s_idx) {
                    if (sl.known_mask & (1u8 << b_idx)) != 0 {
                        *out_b = Some(sl.bytes[b_idx]);
                    }
                }
                break;
            }
        }
    }

    let slots = shadow_rfs
        .entry(base)
        .or_insert_with(|| vec![ShadowSlot::default(); cfg.count]);
    let first_slot = ((ov_start - base) / slot_sz) as usize;
    let last_slot = (((ov_end - 1) - base) / slot_sz) as usize;
    for (slot_idx, slot) in slots
        .iter_mut()
        .enumerate()
        .take(last_slot.min(cfg.count - 1) + 1)
        .skip(first_slot)
    {
        let old_val = slot.value_opt(cfg.size);
        let slot_start = base + (slot_idx as u64) * slot_sz;
        let slot_end = slot_start + slot_sz;
        let b_start = ov_start.max(slot_start);
        let b_end = ov_end.min(slot_end);
        for a in b_start..b_end {
            let snap_i = (a - ov_start) as usize;
            let dst_b = (a - slot_start) as usize;
            match src_snapshot[snap_i] {
                Some(v) => slot.write_byte(dst_b, v),
                None => slot.clear_byte(dst_b),
            }
        }
        if record_diff {
            if let Some(new_val) = slot.value_opt(cfg.size) {
                cur_step_rf_writes
                    .entry(slot_idx)
                    .and_modify(|e| e.1 = new_val)
                    .or_insert((old_val, new_val));
            }
        }
    }
}

/// 跳转表探测结果
struct JumpTableInfo {
    base: u64,
    entry_size: u8,
    load_pc: u64,
    /// 若通过 `bad64` 解出加载基址寄存器，Phase 2 可直接读取其运行时值作为真实表基址
    base_reg: Option<u8>,
}

impl TraceReader {
    /// 离线执行 VM 专项分析（自动识别调度循环、跳转表、Handler 分布、字节码步长与虚拟寄存器堆差分）
    pub fn analyze_vm(&self, opts: &VmAnalysisOptions) -> VmAnalysisReport {
        let total = self.len();
        let scan_start = opts.min_idx.unwrap_or(0).min(total);
        let mut scan_end = opts
            .max_idx
            .map(|m| m.saturating_add(1).min(total))
            .unwrap_or(total);
        if opts.max_insns > 0 {
            scan_end = scan_end.min(scan_start.saturating_add(opts.max_insns));
        }
        let scan_len = scan_end;
        let window_insns = scan_end.saturating_sub(scan_start);
        let safe_bc_reg = opts.bc_reg.filter(|&r| r < 32);
        let safe_regfile = opts
            .regfile
            .clone()
            .filter(|c| c.base_reg < 32)
            .map(|mut c| {
                c.count = c.count.clamp(1, 256);
                c.size = if c.size == 4 { 4 } else { 8 };
                c
            });

        if window_insns < 2 {
            return VmAnalysisReport {
                scanned_insns: window_insns,
                dispatchers: Vec::new(),
                selected_dispatcher: opts.dispatcher_pc,
                merged_dispatchers: Vec::new(),
                detected_bc_reg: safe_bc_reg.map(format_reg_slot),
                detected_bc_mem_addr: opts.bc_ptr_addr,
                recommended_base_reg: None,
                recommended_layout: None,
                total_vm_steps: 0,
                handlers: Vec::new(),
                steps: Vec::new(),
                vm_exit_totals: Vec::new(),
            };
        }

        // ── Phase 1: 单遍扫描窗口内所有间接分支 BR / BLR，按分数初筛 Top-8 候选再做深度探测 ──
        struct RawDisp {
            kind: &'static str,
            target_reg: u8,
            hit_indices: Vec<usize>,
            targets: BTreeSet<u64>,
        }
        let mut raw_disps: HashMap<u64, RawDisp> = HashMap::new();
        for idx in scan_start..scan_end.saturating_sub(1) {
            let Some(rec) = self.get(idx) else { continue };
            let Some((kind, rn)) = decode_indirect_branch(rec.opcode) else {
                continue;
            };
            let Some(next) = self.get(idx + 1) else {
                continue;
            };
            // 校验 seq_low32 连续性，防止因 mmap 丢帧把断层后的无关指令 PC 误当跳转目标
            if next.seq_low32 != rec.seq_low32.wrapping_add(1) {
                continue;
            }
            let pc = rec.pc;
            let next_pc = next.pc;
            let entry = raw_disps.entry(pc).or_insert_with(|| RawDisp {
                kind,
                target_reg: rn,
                hit_indices: Vec::new(),
                targets: BTreeSet::new(),
            });
            entry.hit_indices.push(idx);
            entry.targets.insert(next_pc);
        }

        let min_h = opts.min_handlers.max(1);
        let min_d = opts.min_dispatches.max(1);
        let mut scored_pcs: Vec<(u64, u64)> = Vec::new();
        for (&pc, rd) in &raw_disps {
            let forced = opts.dispatcher_pc == Some(pc);
            if !forced && (rd.targets.len() < min_h || rd.hit_indices.len() < min_d) {
                continue;
            }
            let kind_bonus: u64 = if rd.kind == "br" { 2 } else { 1 };
            let score = (rd.hit_indices.len() as u64)
                .saturating_mul(rd.targets.len() as u64)
                .saturating_mul(kind_bonus);
            scored_pcs.push((score, pc));
        }
        scored_pcs.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        // 仅对 Top-8（启用 --merge-by-bcmem 时扩至 Top-24 以覆盖分布式 8+ br 派发点）候选执行跳转表与字节码 PC 深度启发式；
        // 同时保留全量达标 `br` 派发点（不受 top_k 截断），供嵌套 VMP 标注使用。
        let all_scored_br_pcs: Vec<u64> = scored_pcs
            .iter()
            .filter_map(|&(_, pc)| {
                raw_disps
                    .get(&pc)
                    .filter(|rd| rd.kind == "br" && rd.targets.len() >= min_h)
                    .map(|_| pc)
            })
            .collect();
        let top_k = if opts.merge_by_bcmem { 24 } else { 8 };
        let mut top_pcs: Vec<(u64, u64)> = scored_pcs.into_iter().take(top_k).collect();
        if let Some(forced_pc) = opts.dispatcher_pc {
            if let Some(rd) = raw_disps.get(&forced_pc) {
                if !top_pcs.iter().any(|&(_, p)| p == forced_pc) {
                    let kind_bonus: u64 = if rd.kind == "br" { 2 } else { 1 };
                    let score = (rd.hit_indices.len() as u64)
                        .saturating_mul(rd.targets.len() as u64)
                        .saturating_mul(kind_bonus);
                    top_pcs.push((score, forced_pc));
                }
            }
        }

        let mut candidates: Vec<VmDispatcherCandidate> = Vec::with_capacity(top_pcs.len());
        let mut jtbl_map: HashMap<u64, JumpTableInfo> = HashMap::new();
        for (score, pc) in top_pcs {
            let rd = &raw_disps[&pc];
            let jtbl = self.detect_jump_table(&rd.hit_indices, &rd.targets);
            let (det_bc_reg, det_bc_mem) = self.detect_bytecode_pc(&rd.hit_indices);
            candidates.push(VmDispatcherCandidate {
                pc,
                kind: rd.kind,
                target_reg: rd.target_reg,
                total_dispatches: rd.hit_indices.len(),
                unique_handlers: rd.targets.len(),
                jump_table_base: jtbl.as_ref().map(|j| j.base),
                jump_table_entry_size: jtbl.as_ref().map(|j| j.entry_size),
                jump_table_load_pc: jtbl.as_ref().map(|j| j.load_pc),
                detected_bc_reg: det_bc_reg,
                detected_bc_mem_addr: det_bc_mem,
                score,
            });
            if let Some(j) = jtbl {
                jtbl_map.insert(pc, j);
            }
        }

        let selected_pc = opts
            .dispatcher_pc
            .or_else(|| candidates.first().map(|c| c.pc));

        let Some(disp_pc) = selected_pc else {
            return VmAnalysisReport {
                scanned_insns: window_insns,
                dispatchers: candidates,
                selected_dispatcher: None,
                merged_dispatchers: Vec::new(),
                detected_bc_reg: safe_bc_reg.map(format_reg_slot),
                detected_bc_mem_addr: opts.bc_ptr_addr,
                recommended_base_reg: None,
                recommended_layout: None,
                total_vm_steps: 0,
                handlers: Vec::new(),
                steps: Vec::new(),
                vm_exit_totals: Vec::new(),
            };
        };

        let selected_cand = candidates.iter().find(|c| c.pc == disp_pc).cloned();

        // 确定字节码 PC 来源（显式参数优先；bc_deref 仅在显式提供 bc_reg 时生效）
        let effective_bc_deref = opts.bc_deref && safe_bc_reg.is_some();
        let (mut active_bc_reg, mut active_bc_mem) = if opts.bc_ptr_addr.is_some() {
            (None, opts.bc_ptr_addr)
        } else if let Some(r) = safe_bc_reg {
            (Some(r), None)
        } else if let Some(ref c) = selected_cand {
            (c.detected_bc_reg, c.detected_bc_mem_addr)
        } else {
            (None, None)
        };

        // 收集选中调度点（及 `--merge-by-bcmem` 下共享同一 bc_mem/bc_reg 的分布式派发点）的全部命中 `(idx, disp_pc)`
        let mut merged_dispatchers: Vec<u64> = vec![disp_pc];
        let mut hit_entries: Vec<(usize, u64)> = Vec::new();
        if opts.merge_by_bcmem && (active_bc_mem.is_some() || active_bc_reg.is_some()) {
            for c in &candidates {
                let shares = match (active_bc_mem, active_bc_reg) {
                    (Some(bm), _) => c.detected_bc_mem_addr == Some(bm),
                    (None, Some(br)) => c.detected_bc_reg == Some(br),
                    _ => false,
                };
                if shares || c.pc == disp_pc {
                    merged_dispatchers.push(c.pc);
                    if let Some(rd) = raw_disps.get(&c.pc) {
                        for &hidx in &rd.hit_indices {
                            hit_entries.push((hidx, c.pc));
                        }
                    }
                }
            }
            // 若用户显式指定的 --dispatcher 非 BR 候选（不在 raw_disps 中），补充线性扫描避免被静默丢弃
            if !raw_disps.contains_key(&disp_pc) {
                for idx in scan_start..scan_end.saturating_sub(1) {
                    if let (Some(rec), Some(next)) = (self.get(idx), self.get(idx + 1)) {
                        if rec.pc == disp_pc && next.seq_low32 == rec.seq_low32.wrapping_add(1) {
                            hit_entries.push((idx, disp_pc));
                        }
                    }
                }
            }
            merged_dispatchers.sort_unstable();
            merged_dispatchers.dedup();
            hit_entries.sort_unstable_by_key(|&(hidx, _)| hidx);
            hit_entries.dedup_by_key(|e| e.0);
        } else if let Some(rd) = raw_disps.get(&disp_pc) {
            hit_entries.extend(rd.hit_indices.iter().map(|&hidx| (hidx, disp_pc)));
        } else {
            for idx in scan_start..scan_end.saturating_sub(1) {
                if let (Some(rec), Some(next)) = (self.get(idx), self.get(idx + 1)) {
                    if rec.pc == disp_pc && next.seq_low32 == rec.seq_low32.wrapping_add(1) {
                        hit_entries.push((idx, disp_pc));
                    }
                }
            }
        }

        if hit_entries.is_empty() {
            return VmAnalysisReport {
                scanned_insns: window_insns,
                dispatchers: candidates,
                selected_dispatcher: Some(disp_pc),
                merged_dispatchers,
                detected_bc_reg: active_bc_reg.map(format_reg_slot),
                detected_bc_mem_addr: active_bc_mem,
                recommended_base_reg: None,
                recommended_layout: None,
                total_vm_steps: 0,
                handlers: Vec::new(),
                steps: Vec::new(),
                vm_exit_totals: Vec::new(),
            };
        }

        let hit_indices: Vec<usize> = hit_entries.iter().map(|&(i, _)| i).collect();
        if active_bc_reg.is_none() && active_bc_mem.is_none() {
            let (r, m) = self.detect_bytecode_pc(&hit_indices);
            active_bc_reg = r;
            active_bc_mem = m;
        }

        // 收集已知 VM 内部 PC 集合（派发点 + 全部跳转目标），用于区分 VM 内部调用与外部 VM-Exit 调用；
        // 同时构建高置信度嵌套 VMP 派发器集合：
        // - 若轨迹中已有候选具备真实解释器特征（bc_reg / bc_mem / jump_table），非合并候选仅保留同样具备这些特征的派发点，
        //   避免普通间接跳转跳板（如 `adrp; add; br x2` 尾调用桩）被误标为 `[nested VMP]`；
        // - 若整份轨迹不含寄存器/内存扩展信息（如精简合成轨迹），则回退到全量达标 `br` 候选（不受 top_k 截断）。
        let mut known_vm_pcs: HashSet<u64> = HashSet::new();
        let merged_disp_set: HashSet<u64> = merged_dispatchers.iter().copied().collect();
        let any_rich_vm_candidate = candidates.iter().any(|c| {
            c.kind == "br"
                && (c.detected_bc_mem_addr.is_some()
                    || c.detected_bc_reg.is_some()
                    || c.jump_table_base.is_some())
        });
        let mut all_disp_pcs: HashSet<u64> = merged_disp_set.iter().copied().collect();
        if any_rich_vm_candidate {
            for c in &candidates {
                if c.kind == "br"
                    && (c.detected_bc_mem_addr.is_some()
                        || c.detected_bc_reg.is_some()
                        || c.jump_table_base.is_some())
                {
                    all_disp_pcs.insert(c.pc);
                }
            }
        } else {
            all_disp_pcs.extend(all_scored_br_pcs.iter().copied());
        }
        for &dpc in &merged_dispatchers {
            known_vm_pcs.insert(dpc);
            if let Some(rd) = raw_disps.get(&dpc) {
                known_vm_pcs.extend(rd.targets.iter().copied());
            }
        }
        // 仅保留已选中/已合并派发点对应的跳转表信息，避免无关 BR 污染 --base-reg 过滤与 Phase 2 热循环
        let active_jtbl_map: HashMap<u64, JumpTableInfo> = jtbl_map
            .into_iter()
            .filter(|(pc, _)| merged_disp_set.contains(pc))
            .collect();
        let jtbl_base_regs: HashSet<u8> = active_jtbl_map
            .values()
            .filter_map(|j| j.base_reg)
            .collect();
        let mut refined_jtbl_bases: HashMap<u64, u64> = active_jtbl_map
            .iter()
            .map(|(&pc, j)| (pc, j.base))
            .collect();

        // ── Phase 2: 单遍时间轴前向追踪寄存器状态 + 字节码指针 + 字节级分桶虚拟寄存器堆差分 + VM-Exit 标注 ──
        let mut live_regs: [Option<u64>; 32] = [None; 32];
        for (reg_id, val) in self.initial_reg_snapshot() {
            if (reg_id as usize) < 32 {
                live_regs[reg_id as usize] = Some(val);
            }
        }
        let mut live_bc_mem_val: Option<u64> = None;
        let mut live_mem_bytes: HashMap<u64, u8> = HashMap::new();

        // 按基址分桶的虚拟寄存器堆影子状态（完美隔离跨帧写入并支持嵌套 CALL/RET 返回原帧！）
        let mut shadow_rfs: HashMap<u64, Vec<ShadowSlot>> = HashMap::new();
        let mut current_rf_base: Option<u64> = safe_regfile.as_ref().and_then(|cfg| {
            live_regs
                .get(cfg.base_reg as usize)
                .copied()
                .flatten()
                .filter(|&v| v >= 0x1000)
        });

        let num_steps = hit_indices.len();
        let mut step_bc_pcs: Vec<Option<u64>> = vec![None; num_steps];
        let mut step_raw_words: Vec<Option<u64>> = vec![None; num_steps];
        let mut step_table_ops: Vec<Option<u64>> = vec![None; num_steps];
        let mut step_rf_bases: Vec<Option<u64>> = vec![None; num_steps];
        let mut step_rf_relocs: Vec<bool> = vec![false; num_steps];
        let mut step_rf_diffs: Vec<Vec<VmRegDiff>> = vec![Vec::new(); num_steps];
        let mut step_vm_exits: Vec<Vec<VmExitCall>> = vec![Vec::new(); num_steps];
        let step_disp_pcs: Vec<u64> = hit_entries.iter().map(|&(_, d)| d).collect();
        let mut step_handler_pcs: Vec<u64> = vec![0; num_steps];
        let mut step_seqs: Vec<u32> = vec![0; num_steps];
        let mut step_arm_counts: Vec<usize> = vec![0; num_steps];

        // 自动推断所需的 Handler 统计：`(base_reg, elem_size) -> hits` 与 `(lsb, width) -> hits`
        let mut indexed_mem_hist: HashMap<(u8, u8), usize> = HashMap::new();
        let mut bitfield_hist: HashMap<(u8, u8), usize> = HashMap::new();
        // 待匹配返回值的挂起外部调用栈 `(expected_ret_pc, caller_sp, step_idx, exit_vec_idx)`
        let mut pending_exit_calls: Vec<(u64, Option<u64>, usize, usize)> = Vec::new();
        // 已重入主 VMP 的外层 VM-Exit 观察栈：既不阻塞内层 VM 步统计，也能在返回 ret_pc 时准确回填 ret_x0
        let mut reentrant_exit_watch: Vec<(u64, Option<u64>, usize, usize)> = Vec::new();

        let mut disp_cursor = 0usize;
        let mut recent_reads: Vec<(usize, ExtRecord)> = Vec::with_capacity(64);
        let mut active_step: Option<usize> = None;
        let mut cur_step_rf_writes: BTreeMap<usize, (Option<u64>, u64)> = BTreeMap::new();
        let mut cur_step_relocated = false;
        let mut cur_step_end_rf_base: Option<u64> = None;

        let last_needed_idx = scan_len.saturating_sub(1);
        for idx in 0..=last_needed_idx {
            // 1. 先处理当前指令的内存事件（取指、bc_mem 8B 指针读写、字节级 regfile 写）
            let mems = self.mem_events_for(idx);
            for m in &mems {
                let kind = ExtKind::from_u8(m.kind);
                let m_addr = m.addr;
                let m_val = m.value;
                let m_sz = m.size_or_reg;
                if matches!(kind, Some(ExtKind::MemRead)) {
                    let n = (m_sz as usize).clamp(1, 8);
                    let raw_b = m_val.to_le_bytes();
                    for (bi, &bv) in raw_b[..n].iter().enumerate() {
                        let a = m_addr.wrapping_add(bi as u64);
                        if live_mem_bytes.len() < 131_072 || live_mem_bytes.contains_key(&a) {
                            live_mem_bytes.insert(a, bv);
                        }
                    }
                    recent_reads.push((idx, *m));
                    if recent_reads.len() > 64 {
                        recent_reads.drain(0..32);
                    }
                    // 若开启 bc_deref 且读取 8B 指针命中 [bc_reg]，更新字节码 PC
                    if m_sz == 8 {
                        if effective_bc_deref {
                            if let Some(br) = active_bc_reg {
                                if live_regs.get(br as usize).copied().flatten() == Some(m_addr) {
                                    live_bc_mem_val = Some(m_val);
                                }
                            }
                        }
                        if active_bc_mem == Some(m_addr) {
                            live_bc_mem_val = Some(m_val);
                        }
                    }
                } else if matches!(kind, Some(ExtKind::MemWrite)) {
                    let n = (m_sz as usize).clamp(1, 8);
                    let raw_b = m_val.to_le_bytes();
                    for (bi, &bv) in raw_b[..n].iter().enumerate() {
                        let a = m_addr.wrapping_add(bi as u64);
                        if live_mem_bytes.len() < 131_072 || live_mem_bytes.contains_key(&a) {
                            live_mem_bytes.insert(a, bv);
                        }
                    }
                    if m_sz == 8 {
                        if effective_bc_deref {
                            if let Some(br) = active_bc_reg {
                                if live_regs.get(br as usize).copied().flatten() == Some(m_addr) {
                                    live_bc_mem_val = Some(m_val);
                                }
                            }
                        }
                        if active_bc_mem == Some(m_addr) {
                            live_bc_mem_val = Some(m_val);
                        }
                    }
                    // 字节级追踪虚拟寄存器堆写（支持 1/2/4/8B 窄写、高半偏移与双槽宽写）
                    if let (Some(cfg), Some(base)) = (safe_regfile.as_ref(), current_rf_base) {
                        let n = (m_sz as usize).clamp(1, 8);
                        let raw_bytes = m_val.to_le_bytes();
                        apply_regfile_bytes_write(
                            &mut shadow_rfs,
                            base,
                            cfg,
                            m_addr,
                            &raw_bytes[..n],
                            active_step.is_some(),
                            &mut cur_step_rf_writes,
                        );
                    }
                }
            }

            // 2. 处理附着在当前指令上的 HLE 批量内存事件（memcpy/memmove/memset/bzero）并记录 VM-Exit
            let hles = self.hle_events_for(idx);
            if !hles.is_empty() {
                for hle in &hles {
                    if let Some(cur_s) = active_step {
                        if step_vm_exits[cur_s].len() < 16 {
                            let desc = match hle.op {
                                "memcpy" | "memmove" | "realloc_copy" => format!(
                                    "HLE::{}(dst=0x{:x}, src=0x{:x}, len={})",
                                    hle.op, hle.dst, hle.src, hle.len
                                ),
                                "memset" | "bzero" | "calloc_zero" => format!(
                                    "HLE::{}(dst=0x{:x}, fill=0x{:02x}, len={})",
                                    hle.op,
                                    hle.dst,
                                    hle.src & 0xFF,
                                    hle.len
                                ),
                                "malloc" | "calloc" | "realloc" => {
                                    format!("HLE::{}(len={}) = 0x{:x}", hle.op, hle.len, hle.dst)
                                }
                                "free" => format!("HLE::free(0x{:x})", hle.dst),
                                "rand" | "arc4random" | "lrand48" | "time" => {
                                    format!("HLE::{}() = 0x{:x}", hle.op, hle.src)
                                }
                                "srand" => format!("HLE::srand(seed=0x{:x})", hle.src),
                                "getrandom" | "gettimeofday" | "clock_gettime" => format!(
                                    "HLE::{}(buf=0x{:x}, len={}) -> 0x{:x}",
                                    hle.op, hle.dst, hle.len, hle.src
                                ),
                                _ => format!(
                                    "HLE::{}(dst=0x{:x}, src=0x{:x}, len={})",
                                    hle.op, hle.dst, hle.src, hle.len
                                ),
                            };
                            let hle_ret = match hle.op {
                                "rand" | "arc4random" | "lrand48" | "time" => Some(hle.src),
                                "free" | "srand" => None,
                                _ => Some(hle.dst),
                            };
                            step_vm_exits[cur_s].push(VmExitCall {
                                trace_idx: idx,
                                call_pc: self.get(idx).map(|r| r.pc).unwrap_or(0),
                                target_pc: 0,
                                kind: "hle",
                                detail: Some(desc),
                                args: [Some(hle.dst), Some(hle.src), Some(hle.len), None],
                                ret_x0: hle_ret,
                                nested_vmp_dispatchers: Vec::new(),
                                nested_vmp_reentrant: false,
                            });
                        }
                    }
                    match hle.op {
                        "memset" | "bzero" | "calloc_zero" => {
                            let fill = (hle.src & 0xFF) as u8;
                            if let Some(baddr) = active_bc_mem {
                                if hle.len > 0
                                    && baddr >= hle.dst
                                    && baddr < hle.dst.saturating_add(hle.len)
                                {
                                    live_bc_mem_val = Some(u64::from_le_bytes([fill; 8]));
                                }
                            }
                            if let (Some(cfg), Some(base)) =
                                (safe_regfile.as_ref(), current_rf_base)
                            {
                                apply_regfile_memset(
                                    &mut shadow_rfs,
                                    base,
                                    cfg,
                                    hle.dst,
                                    hle.len,
                                    fill,
                                    active_step.is_some(),
                                    &mut cur_step_rf_writes,
                                );
                            }
                        }
                        "memcpy" | "memmove" | "realloc_copy" => {
                            if let Some(baddr) = active_bc_mem {
                                if hle.len > 0
                                    && baddr >= hle.dst
                                    && baddr < hle.dst.saturating_add(hle.len)
                                {
                                    live_bc_mem_val = None;
                                }
                            }
                            if let (Some(cfg), Some(base)) =
                                (safe_regfile.as_ref(), current_rf_base)
                            {
                                apply_regfile_memcpy(
                                    &mut shadow_rfs,
                                    base,
                                    cfg,
                                    hle.dst,
                                    hle.src,
                                    hle.len,
                                    active_step.is_some(),
                                    &mut cur_step_rf_writes,
                                );
                            }
                        }
                        _ => {}
                    }
                }
            }

            // 2.5. 在活跃 VM 步内：统计 Handler 索引访存/位域指令，并捕获外部 BL/BLR 与 SVC #0 VM-Exit
            if let Some(rec) = self.get(idx) {
                let op = rec.opcode;
                let rec_pc = rec.pc;
                let cur_sp = live_regs[31];
                // 判断是否为目标函数首部短跳板（如 `[target_pc, target_pc + 0x20]` 内的尾跳转 `br x2`），避免误标 [nested VMP]
                let is_short_trampoline_br = |target_pc: u64, pc: u64, is_merged: bool| -> bool {
                    !is_merged
                        && target_pc != 0
                        && pc >= target_pc
                        && pc <= target_pc.saturating_add(0x20)
                };

                // 先回填最内层挂起 BL/BLR 返回值，并在挂起期间检测是否命中已知 VM 派发器（嵌套 VMP / 同解释器重入）
                let mut ret_consumed = false;
                if let Some(&(ret_pc, caller_sp, s_idx, ex_idx)) = pending_exit_calls.last() {
                    if rec_pc == ret_pc && caller_sp.zip(cur_sp).is_none_or(|(csp, sp)| sp >= csp) {
                        pending_exit_calls.pop();
                        ret_consumed = true;
                        if let Some(ex) =
                            step_vm_exits.get_mut(s_idx).and_then(|v| v.get_mut(ex_idx))
                        {
                            ex.ret_x0 = live_regs[0];
                        }
                    } else if merged_disp_set.contains(&rec_pc)
                        && caller_sp.zip(cur_sp).is_some_and(|(csp, sp)| sp >= csp)
                    {
                        // 非标准尾调用/异常跳回外层解释器且栈帧已退回外层：兜底清理，避免卡死 pending_exit_calls
                        pending_exit_calls.pop();
                    } else if all_disp_pcs.contains(&rec_pc) {
                        if let Some(ex) =
                            step_vm_exits.get_mut(s_idx).and_then(|v| v.get_mut(ex_idx))
                        {
                            let is_merged = merged_disp_set.contains(&rec_pc);
                            if !is_short_trampoline_br(ex.target_pc, rec_pc, is_merged) {
                                if is_merged {
                                    ex.nested_vmp_reentrant = true;
                                }
                                if !ex.nested_vmp_dispatchers.contains(&rec_pc) {
                                    ex.nested_vmp_dispatchers.push(rec_pc);
                                }
                            }
                        }
                    }
                }

                // 再检查已重入外层 VM-Exit 的观察栈（从最内层向外层）：
                // 仅在未消费返回且 SP 精确回到 caller_sp 时回填 ret_x0，防止共享 BLR 的内层叶调用或深层重入返回误覆写外层 ret_x0
                let mut w_idx = reentrant_exit_watch.len();
                while w_idx > 0 {
                    w_idx -= 1;
                    let (ret_pc, caller_sp, s_idx, ex_idx) = reentrant_exit_watch[w_idx];
                    if caller_sp.zip(cur_sp).is_some_and(|(csp, sp)| sp > csp) {
                        reentrant_exit_watch.remove(w_idx);
                    } else if !ret_consumed
                        && rec_pc == ret_pc
                        && caller_sp.zip(cur_sp).is_none_or(|(csp, sp)| sp == csp)
                    {
                        reentrant_exit_watch.remove(w_idx);
                        ret_consumed = true;
                        if let Some(ex) =
                            step_vm_exits.get_mut(s_idx).and_then(|v| v.get_mut(ex_idx))
                        {
                            ex.ret_x0 = live_regs[0];
                        }
                    } else if merged_disp_set.contains(&rec_pc)
                        && caller_sp.zip(cur_sp).is_some_and(|(csp, sp)| sp >= csp)
                    {
                        reentrant_exit_watch.remove(w_idx);
                    } else if all_disp_pcs.contains(&rec_pc) {
                        if let Some(ex) =
                            step_vm_exits.get_mut(s_idx).and_then(|v| v.get_mut(ex_idx))
                        {
                            let is_merged = merged_disp_set.contains(&rec_pc);
                            if !is_short_trampoline_br(ex.target_pc, rec_pc, is_merged) {
                                ex.nested_vmp_reentrant |= is_merged;
                                if !ex.nested_vmp_dispatchers.contains(&rec_pc) {
                                    ex.nested_vmp_dispatchers.push(rec_pc);
                                }
                            }
                        }
                    }
                }
                if let Some(cur_s) = active_step {
                    // 仅在尚未跳出外部函数时统计 Handler 内部寄存器堆访存与位域指令
                    if pending_exit_calls.is_empty() {
                        if let Some((base_r, elem_sz)) = decode_reg_indexed_mem(op) {
                            if base_r != 31 && !jtbl_base_regs.contains(&base_r) {
                                *indexed_mem_hist.entry((base_r, elem_sz)).or_insert(0) += 1;
                            }
                        }
                        if let Some((lsb, w)) = decode_bitfield_extract(op) {
                            if (1..=16).contains(&w) {
                                *bitfield_hist.entry((lsb, w)).or_insert(0) += 1;
                            }
                        }
                    }
                    // 捕获外部 BL / BLR VM-Exit（仅顶层调用，排除 `BL .+4` 取 PC 惯用法与 VM 内部调用）
                    let is_bl = (op & 0xfc00_0000) == 0x9400_0000;
                    let is_blr = (op & 0xffff_fc1f) == 0xd63f_0000;
                    if (is_bl || is_blr) && pending_exit_calls.is_empty() {
                        if let Some(next_rec) = self.get(idx + 1) {
                            let next_pc = next_rec.pc;
                            if next_rec.seq_low32 == rec.seq_low32.wrapping_add(1)
                                && next_pc != rec_pc.wrapping_add(4)
                                && !known_vm_pcs.contains(&next_pc)
                                && step_vm_exits[cur_s].len() < 16
                            {
                                let ex_idx = step_vm_exits[cur_s].len();
                                step_vm_exits[cur_s].push(VmExitCall {
                                    trace_idx: idx,
                                    call_pc: rec_pc,
                                    target_pc: next_pc,
                                    kind: "call",
                                    detail: None,
                                    args: [live_regs[0], live_regs[1], live_regs[2], live_regs[3]],
                                    ret_x0: None,
                                    nested_vmp_dispatchers: Vec::new(),
                                    nested_vmp_reentrant: false,
                                });
                                pending_exit_calls.push((
                                    rec_pc.wrapping_add(4),
                                    cur_sp,
                                    cur_s,
                                    ex_idx,
                                ));
                            }
                        }
                    }
                    // 捕获内联 SVC #0 系统调用（当场从 reg_deltas_for(idx) 拿执行后 X0，避免尾指令丢失返回值）
                    if op == 0xd400_0001 && step_vm_exits[cur_s].len() < 16 {
                        if let Some(nr) = live_regs[8] {
                            let sargs = [
                                live_regs[0],
                                live_regs[1],
                                live_regs[2],
                                live_regs[3],
                                live_regs[4],
                                live_regs[5],
                            ];
                            let svc_deltas = self.reg_deltas_for(idx);
                            let ret_x0 = svc_deltas
                                .iter()
                                .find(|&&(r, _)| r == 0)
                                .map(|&(_, v)| v)
                                .or_else(|| {
                                    self.get(idx + 1)
                                        .filter(|n| n.seq_low32 == rec.seq_low32.wrapping_add(1))
                                        .and(live_regs[0])
                                });
                            let desc = format_svc_inline(nr, &sargs, ret_x0, |addr| {
                                read_cstr_from_map(&live_mem_bytes, addr)
                            });
                            step_vm_exits[cur_s].push(VmExitCall {
                                trace_idx: idx,
                                call_pc: rec.pc,
                                target_pc: 0,
                                kind: "svc",
                                detail: Some(desc),
                                args: [live_regs[0], live_regs[1], live_regs[2], Some(nr)],
                                ret_x0,
                                nested_vmp_dispatchers: Vec::new(),
                                nested_vmp_reentrant: false,
                            });
                        }
                    }
                }
            }

            // 3. 若命中任意已合并调度点的跳转表加载指令且已解出基址寄存器，细化真实跳转表基址
            if let Some(rec) = self.get(idx) {
                for (&dpc, jt) in &active_jtbl_map {
                    if rec.pc == jt.load_pc {
                        if let Some(br) = jt.base_reg {
                            if let Some(real_base) = live_regs.get(br as usize).copied().flatten() {
                                if real_base >= 0x1000 && real_base <= jt.base {
                                    refined_jtbl_bases.insert(dpc, real_base);
                                }
                            }
                        }
                    }
                }
            }

            // 4. 检查是否到达下一个 dispatch 点
            if disp_cursor < num_steps && hit_indices[disp_cursor] == idx {
                // 若外层 VM-Exit 刚重入主解释器，将其迁入 reentrant_exit_watch 以便返回 ret_pc 时准确回填 ret_x0，
                // 同时清空 pending_exit_calls 防止尾调用/混淆 BL/longjmp 永久锁死内层步统计
                for (ret_pc, caller_sp, s_idx, ex_idx) in pending_exit_calls.drain(..) {
                    if step_vm_exits
                        .get(s_idx)
                        .and_then(|v| v.get(ex_idx))
                        .is_some_and(|ex| ex.nested_vmp_reentrant)
                        && reentrant_exit_watch.len() < 8
                    {
                        reentrant_exit_watch.push((ret_pc, caller_sp, s_idx, ex_idx));
                    }
                }
                // 结算上一步的 regfile diff 与基址搬家标记
                if let Some(prev_s) = active_step {
                    let diffs: Vec<VmRegDiff> = cur_step_rf_writes
                        .iter()
                        .filter(|(_, (o, n))| *o != Some(*n))
                        .map(|(&reg_index, &(old_val, new_val))| VmRegDiff {
                            reg_index,
                            old_val,
                            new_val,
                        })
                        .collect();
                    step_rf_diffs[prev_s] = diffs;
                    if cur_step_relocated {
                        step_rf_relocs[prev_s] = true;
                        if let Some(nb) = cur_step_end_rf_base {
                            step_rf_bases[prev_s] = Some(nb);
                        }
                    }
                    cur_step_rf_writes.clear();
                    cur_step_relocated = false;
                    cur_step_end_rf_base = None;
                }

                let cur_s = disp_cursor;
                disp_cursor += 1;
                active_step = Some(cur_s);

                if let Some(rec) = self.get(idx) {
                    step_seqs[cur_s] = rec.seq_low32;
                    if let Some(next_rec) = self.get(idx + 1) {
                        if next_rec.seq_low32 == rec.seq_low32.wrapping_add(1) {
                            step_handler_pcs[cur_s] = next_rec.pc;
                        }
                    }
                }
                let next_disp_idx = if cur_s + 1 < num_steps {
                    hit_indices[cur_s + 1]
                } else {
                    scan_len
                };
                step_arm_counts[cur_s] = next_disp_idx.saturating_sub(idx);

                // 记录当前步的字节码 PC 与虚拟寄存器堆基址
                let cur_bc = if effective_bc_deref || active_bc_mem.is_some() {
                    live_bc_mem_val
                } else {
                    active_bc_reg.and_then(|r| live_regs.get(r as usize).copied().flatten())
                };
                step_bc_pcs[cur_s] = cur_bc;
                step_rf_bases[cur_s] = current_rf_base;

                // 取指与跳转表匹配窗口严格截断在上一次 dispatch 之后，避免紧凑循环+后增 PC 误取上一步旧字！
                let prev_disp_bound = if cur_s > 0 {
                    hit_indices[cur_s - 1].saturating_add(1)
                } else {
                    0
                };
                let win_start = idx.saturating_sub(16).max(prev_disp_bound);

                if let Some(bc) = cur_bc {
                    let mut best_word: Option<(u64, u64)> = None; // (distance, value)
                    for &(r_idx, r_ext) in recent_reads.iter().rev() {
                        if r_idx < win_start {
                            break;
                        }
                        let ra = r_ext.addr;
                        let rv = r_ext.value;
                        if ra == bc {
                            best_word = Some((0, rv));
                            break;
                        }
                        if bc >= ra && bc - ra <= 8 {
                            let dist = bc - ra;
                            if best_word.is_none_or(|(d, _)| dist < d) {
                                best_word = Some((dist, rv));
                            }
                        }
                    }
                    step_raw_words[cur_s] = best_word.map(|(_, v)| v);
                }

                // 仅接受 load_pc 精确匹配的跳转表读取事件，彻底杜绝误匹配同段数据读
                let cur_disp_pc = step_disp_pcs[cur_s];
                if let (Some(jt), Some(&tb)) = (
                    active_jtbl_map.get(&cur_disp_pc),
                    refined_jtbl_bases.get(&cur_disp_pc),
                ) {
                    let esz = jt.entry_size;
                    let esz_u64 = esz as u64;
                    for &(r_idx, r_ext) in recent_reads.iter().rev() {
                        if r_idx < win_start {
                            break;
                        }
                        if r_ext.pc == jt.load_pc
                            && r_ext.size_or_reg == esz
                            && r_ext.addr >= tb
                            && (r_ext.addr - tb).is_multiple_of(esz_u64)
                        {
                            let op_idx = (r_ext.addr - tb) / esz_u64;
                            if op_idx < 4096 {
                                step_table_ops[cur_s] = Some(op_idx);
                                break;
                            }
                        }
                    }
                }
            }

            // 5. 应用当前指令执行后的寄存器增量，并即时响应虚拟寄存器堆基址搬家！
            for (rid, val) in self.reg_deltas_for(idx) {
                if (rid as usize) < 32 {
                    live_regs[rid as usize] = Some(val);
                    if let Some(ref cfg) = safe_regfile {
                        if rid == cfg.base_reg {
                            if let Some(old_base) = current_rf_base {
                                if old_base != val && active_step.is_some() {
                                    // 即时切换至新基址桶并标记本步搬家，彻底隔离旧帧写入与新帧写入！
                                    cur_step_relocated = true;
                                    cur_step_end_rf_base = Some(val);
                                    cur_step_rf_writes.clear();
                                }
                            }
                            current_rf_base = Some(val);
                        }
                    }
                }
            }
        }

        // 结算最后一步的 regfile diff 与基址搬家标记
        if let Some(last_s) = active_step {
            let diffs: Vec<VmRegDiff> = cur_step_rf_writes
                .iter()
                .filter(|(_, (o, n))| *o != Some(*n))
                .map(|(&reg_index, &(old_val, new_val))| VmRegDiff {
                    reg_index,
                    old_val,
                    new_val,
                })
                .collect();
            step_rf_diffs[last_s] = diffs;
            if cur_step_relocated {
                step_rf_relocs[last_s] = true;
                if let Some(nb) = cur_step_end_rf_base {
                    step_rf_bases[last_s] = Some(nb);
                }
            }
        }

        // 若通过基址寄存器细化了真实跳转表基址，同步回 candidates 展示
        for (&dpc, &rb) in &refined_jtbl_bases {
            if let Some(c) = candidates.iter_mut().find(|c| c.pc == dpc) {
                c.jump_table_base = Some(rb);
            }
        }

        // 自动推断推荐的 `--base-reg` 与 `--layout`
        let recommended_base_reg = indexed_mem_hist
            .into_iter()
            .filter(|&((r, _), hits)| hits >= 4 && Some(r) != active_bc_reg)
            .max_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)))
            .map(|((r, sz), hits)| (format_reg_slot(r), sz, hits));

        let recommended_layout =
            infer_recommended_layout(&bitfield_hist, &step_raw_words, &step_handler_pcs);

        // ── Phase 3: 组装每步 VmStep（计算 bc_step 与指令字解码）、聚合 Handler 分布图及全量 VM-Exit 汇总 ──
        let mut handler_map: BTreeMap<u64, VmHandlerStat> = BTreeMap::new();
        let mut handler_ops: HashMap<u64, BTreeSet<u64>> = HashMap::new();
        let mut exit_agg: BTreeMap<(&'static str, u64, String), (VmExitCall, usize)> =
            BTreeMap::new();
        let max_steps = if opts.max_steps == 0 {
            usize::MAX
        } else {
            opts.max_steps
        };
        let mut steps = Vec::with_capacity(num_steps.min(max_steps));

        for s in 0..num_steps {
            // 先把本步全部 VM-Exit 计入全量聚合（不受 max_steps 截断影响）
            for ex in &step_vm_exits[s] {
                let tag = match ex.kind {
                    "hle" | "svc" => ex
                        .detail
                        .as_deref()
                        .and_then(|d| d.split('(').next())
                        .unwrap_or(ex.kind)
                        .to_string(),
                    _ => String::new(),
                };
                let key = (ex.kind, ex.target_pc, tag);
                exit_agg
                    .entry(key)
                    .and_modify(|(rep, c)| {
                        *c += 1;
                        rep.nested_vmp_reentrant |= ex.nested_vmp_reentrant;
                        for &d in &ex.nested_vmp_dispatchers {
                            if !rep.nested_vmp_dispatchers.contains(&d) {
                                rep.nested_vmp_dispatchers.push(d);
                            }
                        }
                    })
                    .or_insert_with(|| (ex.clone(), 1));
            }
            let bc_pc = step_bc_pcs[s];
            let bc_step = match (bc_pc, step_bc_pcs.get(s + 1).copied().flatten()) {
                (Some(a), Some(b)) => {
                    let diff = (b as i128) - (a as i128);
                    if (-4096..=4096).contains(&diff) {
                        Some(diff as i64)
                    } else {
                        None
                    }
                }
                _ => None,
            };
            let raw_word = step_raw_words[s];
            let decoded = match (raw_word, opts.layout.as_ref()) {
                (Some(w), Some(lay)) => Some(lay.decode(w)),
                _ => None,
            };
            let table_opcode = step_table_ops[s];
            let handler_pc = step_handler_pcs[s];
            let arm_insns = step_arm_counts[s];

            let hstat = handler_map
                .entry(handler_pc)
                .or_insert_with(|| VmHandlerStat {
                    handler_pc,
                    opcodes: Vec::new(),
                    hit_count: 0,
                    min_arm64_insns: usize::MAX,
                    max_arm64_insns: 0,
                    total_arm64_insns: 0,
                    bc_step_hist: BTreeMap::new(),
                    first_step: s,
                    first_trace_idx: hit_indices[s],
                });
            hstat.hit_count += 1;
            hstat.min_arm64_insns = hstat.min_arm64_insns.min(arm_insns);
            hstat.max_arm64_insns = hstat.max_arm64_insns.max(arm_insns);
            hstat.total_arm64_insns = hstat.total_arm64_insns.saturating_add(arm_insns as u64);
            if let Some(st) = bc_step {
                *hstat.bc_step_hist.entry(st).or_insert(0) += 1;
            }
            if let Some(ref d) = decoded {
                handler_ops.entry(handler_pc).or_default().insert(d.op);
            } else if let Some(op) = table_opcode {
                handler_ops.entry(handler_pc).or_default().insert(op);
            }

            if steps.len() < max_steps {
                steps.push(VmStep {
                    step: s,
                    trace_idx: hit_indices[s],
                    seq: step_seqs[s],
                    dispatcher_pc: step_disp_pcs[s],
                    handler_pc,
                    arm64_insns: arm_insns,
                    bc_pc,
                    bc_step,
                    raw_word,
                    decoded,
                    table_opcode,
                    regfile_base: step_rf_bases[s],
                    base_relocated: step_rf_relocs[s],
                    reg_diffs: std::mem::take(&mut step_rf_diffs[s]),
                    vm_exits: std::mem::take(&mut step_vm_exits[s]),
                });
            }
        }

        let mut handlers: Vec<VmHandlerStat> = handler_map
            .into_values()
            .map(|mut h| {
                if let Some(ops) = handler_ops.remove(&h.handler_pc) {
                    h.opcodes = ops.into_iter().collect();
                }
                if h.min_arm64_insns == usize::MAX {
                    h.min_arm64_insns = 0;
                }
                h
            })
            .collect();
        handlers.sort_by(|a, b| {
            b.hit_count
                .cmp(&a.hit_count)
                .then_with(|| a.handler_pc.cmp(&b.handler_pc))
        });

        let mut vm_exit_totals: Vec<(VmExitCall, usize)> = exit_agg.into_values().collect();
        vm_exit_totals.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| a.0.target_pc.cmp(&b.0.target_pc))
        });

        VmAnalysisReport {
            scanned_insns: window_insns,
            dispatchers: candidates,
            selected_dispatcher: Some(disp_pc),
            merged_dispatchers,
            detected_bc_reg: active_bc_reg.map(format_reg_slot),
            detected_bc_mem_addr: active_bc_mem,
            recommended_base_reg,
            recommended_layout,
            total_vm_steps: num_steps,
            handlers,
            steps,
            vm_exit_totals,
        }
    }

    /// 语义级定位跳转表（严格校验 8B 绝对目标匹配或 4B 常量基址相对偏移关系，绝不把 4B 字节码取指误判为跳转表）
    fn detect_jump_table(
        &self,
        hit_indices: &[usize],
        targets: &BTreeSet<u64>,
    ) -> Option<JumpTableInfo> {
        if self.ext_len() == 0 || hit_indices.is_empty() {
            return None;
        }
        let sample_n = hit_indices.len().min(64);
        // (entry_addr, loaded_val, target_pc, load_opcode)
        type JumpTableSample = (u64, u64, u64, u32);
        let mut by_pc_size: HashMap<(u64, u8), Vec<JumpTableSample>> = HashMap::new();
        for &h_idx in &hit_indices[..sample_n] {
            let Some(cur) = self.get(h_idx) else { continue };
            let Some(next) = self.get(h_idx + 1) else {
                continue;
            };
            if next.seq_low32 != cur.seq_low32.wrapping_add(1) {
                continue;
            }
            let target_pc = next.pc;
            let win_lo = h_idx.saturating_sub(8);
            for j in (win_lo..h_idx).rev() {
                let load_op = self.get(j).map(|r| r.opcode).unwrap_or(0);
                for m in self.mem_events_for(j) {
                    if m.kind != ExtKind::MemRead as u8 {
                        continue;
                    }
                    let sz = m.size_or_reg;
                    if sz != 4 && sz != 8 {
                        continue;
                    }
                    let m_addr = m.addr;
                    let m_val = m.value;
                    let m_pc = m.pc;
                    if sz == 8 && (m_val == target_pc || targets.contains(&m_val)) {
                        by_pc_size
                            .entry((m_pc, 8))
                            .or_default()
                            .push((m_addr, m_val, target_pc, load_op));
                        break;
                    }
                    if sz == 4 && (m_addr & 3) == 0 {
                        by_pc_size
                            .entry((m_pc, 4))
                            .or_default()
                            .push((m_addr, m_val, target_pc, load_op));
                        break;
                    }
                }
            }
        }

        let mut best: Option<(usize, JumpTableInfo)> = None;
        for ((load_pc, sz), samples) in by_pc_size {
            if samples.len() < 3 {
                continue;
            }
            // 1. 同一表项地址必须始终映射到同一 target_pc（同一地址对应不同目标说明不是静态跳转表）
            let mut addr_to_target: HashMap<u64, u64> = HashMap::new();
            let mut consistent = true;
            for &(addr, _, tpc, _) in &samples {
                if let Some(&prev_tpc) = addr_to_target.get(&addr) {
                    if prev_tpc != tpc {
                        consistent = false;
                        break;
                    }
                } else {
                    addr_to_target.insert(addr, tpc);
                }
            }
            if !consistent || addr_to_target.len() < 2 {
                continue;
            }

            // 2. 4B 候选必须满足常量相对基址语义（排除 4B 字节码取指 `ldr w8, [x23]`！）
            if sz == 4 {
                let first = samples[0];
                let rel_s1 = |v: u64, t: u64| t.wrapping_sub((v as u32 as i32 as i64) as u64);
                let rel_s4 =
                    |v: u64, t: u64| t.wrapping_sub(((v as u32 as i32 as i64) << 2) as u64);
                let rel_u1 = |v: u64, t: u64| t.wrapping_sub(v & 0xFFFF_FFFF);

                let b_s1 = rel_s1(first.1, first.2);
                let b_s4 = rel_s4(first.1, first.2);
                let b_u1 = rel_u1(first.1, first.2);

                let valid_rel = samples.iter().all(|&(_, v, t, _)| rel_s1(v, t) == b_s1)
                    || samples.iter().all(|&(_, v, t, _)| rel_s4(v, t) == b_s4)
                    || samples.iter().all(|&(_, v, t, _)| rel_u1(v, t) == b_u1);
                if !valid_rel {
                    continue;
                }
            }

            let mut addrs: Vec<u64> = addr_to_target.keys().copied().collect();
            addrs.sort_unstable();
            let min_a = addrs[0];
            let max_a = *addrs.last().unwrap();
            if max_a.saturating_sub(min_a) <= 32768
                && addrs.iter().all(|&a| (a - min_a).is_multiple_of(sz as u64))
            {
                let base_reg = extract_load_base_reg(samples[0].3, load_pc);
                let score = samples.len() * if sz == 8 { 2 } else { 1 };
                if best.as_ref().is_none_or(|(bs, _)| score > *bs) {
                    best = Some((
                        score,
                        JumpTableInfo {
                            base: min_a,
                            entry_size: sz,
                            load_pc,
                            base_reg,
                        },
                    ));
                }
            }
        }
        best.map(|(_, info)| info)
    }

    /// 启发式推断字节码 PC 所在寄存器（如 `X23`）或内存槽位（如 `[sp+0x18]`）
    fn detect_bytecode_pc(&self, hit_indices: &[usize]) -> (Option<u8>, Option<u64>) {
        if hit_indices.len() < 3 {
            return (None, None);
        }
        let sample_n = hit_indices.len().min(64);
        let first_hit = hit_indices[0];
        let max_scan = hit_indices[sample_n - 1];
        let mut live_regs: [Option<u64>; 32] = [None; 32];
        let mut reg_samples: [Vec<u64>; 32] = std::array::from_fn(|_| Vec::new());
        let mut reg_fetch_hits: [usize; 32] = [0; 32];
        let mut mem_write_vals: HashMap<u64, Vec<u64>> = HashMap::new();

        let mut cur_hit = 0usize;
        for idx in 0..=max_scan {
            // 仅在进入 VM 调度之后采集 8B 内存写，防止 VM 初始化前的无关写占满 128 槽
            if idx >= first_hit {
                for m in self.mem_events_for(idx) {
                    if m.kind == ExtKind::MemWrite as u8 && m.size_or_reg == 8 && m.value >= 0x10000
                    {
                        let v = mem_write_vals.entry(m.addr).or_default();
                        if v.len() < 128 {
                            v.push(m.value);
                        }
                    } else if m.kind == ExtKind::MemRead as u8 && m.addr >= 0x10000 {
                        // 记录哪些寄存器恰好被用作取指读地址（平局时强优先于临时寄存器）
                        for r in 0..29usize {
                            if live_regs[r] == Some(m.addr) {
                                reg_fetch_hits[r] += 1;
                            }
                        }
                    }
                }
            }
            if cur_hit < sample_n && hit_indices[cur_hit] == idx {
                for r in 0..29usize {
                    if let Some(val) = live_regs[r] {
                        if val >= 0x10000 {
                            reg_samples[r].push(val);
                        }
                    }
                }
                cur_hit += 1;
            }
            for (rid, val) in self.reg_deltas_for(idx) {
                if (rid as usize) < 32 {
                    live_regs[rid as usize] = Some(val);
                }
            }
        }

        let score_seq = |vals: &[u64]| -> usize {
            if vals.len() < 3 {
                return 0;
            }
            let mut small_pos = 0usize;
            let mut changes = 0usize;
            for w in vals.windows(2) {
                if w[1] != w[0] {
                    changes += 1;
                    if w[1] > w[0] && (w[1] - w[0]) <= 64 {
                        small_pos += 1;
                    }
                }
            }
            if changes == 0 || small_pos * 2 < changes {
                return 0;
            }
            small_pos
        };

        // 综合评分：(步进得分, 作为读地址命中次数, 是否 callee-saved X19..X28)
        let mut best_reg: Option<((usize, usize, u8), u8)> = None;
        for (r, samples) in reg_samples.iter().enumerate().take(29) {
            let sc = score_seq(samples);
            if sc >= 2 {
                let callee_saved = u8::from((19..=28).contains(&r));
                let key = (sc, reg_fetch_hits[r], callee_saved);
                if best_reg.is_none_or(|(bk, _)| key > bk) {
                    best_reg = Some((key, r as u8));
                }
            }
        }
        if let Some((_, r)) = best_reg {
            return (Some(r), None);
        }

        let mut best_mem: Option<(usize, u64)> = None;
        for (addr, vals) in &mem_write_vals {
            let sc = score_seq(vals);
            if sc >= 2 && best_mem.is_none_or(|(bs, _)| sc > bs) {
                best_mem = Some((sc, *addr));
            }
        }
        (None, best_mem.map(|(_, a)| a))
    }
}

/// 识别 ARM64 寄存器变址访存（如 `LDR/STR Xt/Wt, [Xn, Wm, UXTW #3]` / `[Xn, Xm, LSL #3]`），
/// 返回 `(base_reg, elem_size_bytes)`，用于自动推荐 VM `--base-reg` 与 `--reg-size`。
fn decode_reg_indexed_mem(op: u32) -> Option<(u8, u8)> {
    // Load/store register (register offset): bits [29:27]=111, [26]=0 (GPR, 非 FP/SIMD), [25:24]=00, [21]=1, [11:10]=10
    if (op & 0x3f20_0c00) != 0x3820_0800 {
        return None;
    }
    let size_bits = (op >> 30) & 3;
    let opc = (op >> 22) & 3;
    // 排除未分配 opc=11 与 PRFM (size=11, V=0, opc=10)
    if opc == 3 || (size_bits == 3 && opc == 2) {
        return None;
    }
    let elem_sz = 1u8 << size_bits;
    if elem_sz != 4 && elem_sz != 8 {
        return None;
    }
    let option = (op >> 13) & 7;
    // 0b010=UXTW, 0b011=LSL, 0b110=SXTW, 0b111=SXTX
    if !matches!(option, 0b010 | 0b011 | 0b110 | 0b111) {
        return None;
    }
    let rn = ((op >> 5) & 0x1f) as u8;
    Some((rn, elem_sz))
}

/// 识别 ARM64 位域提取指令 `UBFX` 与高位 `LSR` 别名（`UBFM` 中 `imms >= immr`），返回 `(lsb, width)`。
fn decode_bitfield_extract(op: u32) -> Option<(u8, u8)> {
    // UBFM 32-bit: 0101 0011 00... (0x5300_0000); 64-bit: 1101 0011 01... (0xd340_0000)
    let is_32 = (op & 0xffc0_0000) == 0x5300_0000;
    let is_64 = (op & 0xffc0_0000) == 0xd340_0000;
    if !is_32 && !is_64 {
        return None;
    }
    let immr = ((op >> 16) & 0x3f) as u8;
    let imms = ((op >> 10) & 0x3f) as u8;
    let max_bit = if is_64 { 63 } else { 31 };
    if imms >= immr && imms <= max_bit && !(immr == 0 && imms == max_bit) {
        let width = imms - immr + 1;
        return Some((immr, width));
    }
    None
}

/// 从已观测到的追踪内存字节表中读取 NUL 结尾可打印 ASCII C 字符串（用于内联 `SYS_openat` 等标注）
fn read_cstr_from_map(mem: &HashMap<u64, u8>, addr: u64) -> Option<String> {
    if addr < 0x1000 {
        return None;
    }
    let mut bytes = Vec::with_capacity(64);
    for i in 0..128u64 {
        let Some(&b) = mem.get(&addr.wrapping_add(i)) else {
            break;
        };
        if b == 0 {
            break;
        }
        if !(0x20..=0x7e).contains(&b) {
            return None;
        }
        bytes.push(b);
    }
    if bytes.is_empty() {
        None
    } else {
        String::from_utf8(bytes).ok()
    }
}

/// 结合 Handler 内 `UBFX` 位域频次与 `step_raw_words -> step_handler_pcs` 纯度相关性，自动推荐 `--layout` 规格串
fn infer_recommended_layout(
    bitfield_hist: &HashMap<(u8, u8), usize>,
    step_raw_words: &[Option<u64>],
    step_handler_pcs: &[u64],
) -> Option<String> {
    let mut slices: Vec<((u8, u8), usize)> = bitfield_hist
        .iter()
        .filter(|&(_, &cnt)| cnt >= 3)
        .map(|(&k, &v)| (k, v))
        .collect();
    if slices.is_empty() {
        return None;
    }
    slices.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    slices.truncate(8);

    // 评估每个候选切片作为 `op` 时对 `handler_pc` 的预测纯度（兼顾纯度比例与不同取值数贴近 Handler 数量，防止高基数立即数压过操作码）
    let unique_handlers = step_handler_pcs
        .iter()
        .copied()
        .filter(|&h| h != 0)
        .collect::<HashSet<_>>()
        .len()
        .max(1) as i64;
    let mut best_op_idx = 0usize;
    let mut best_op_score = i64::MIN;
    for (idx, &((lsb, w), hits)) in slices.iter().enumerate() {
        let mask = if w >= 64 { u64::MAX } else { (1u64 << w) - 1 };
        let mut by_val: HashMap<u64, HashSet<u64>> = HashMap::new();
        let mut total_samples = 0usize;
        for (rw, &hpc) in step_raw_words.iter().zip(step_handler_pcs.iter()) {
            if let Some(word) = *rw {
                if hpc != 0 {
                    let v = (word >> lsb) & mask;
                    by_val.entry(v).or_default().insert(hpc);
                    total_samples += 1;
                }
            }
        }
        let score = if total_samples >= 4 {
            if by_val.len() >= 2 {
                let pure = by_val.values().filter(|hs| hs.len() == 1).count() as i64;
                let n_vals = by_val.len() as i64;
                let pure_ratio = (pure * 1000) / n_vals;
                let excess_penalty = (n_vals - unique_handlers).max(0) * 150;
                pure_ratio * 10 - excess_penalty + (hits as i64).min(500)
            } else {
                // 在 >=4 样本上始终恒定不变的位域无法区分 Handler，施加负分惩罚避免凭高命中次数压过真实 opcode
                -1_000_000 + (hits as i64).min(500)
            }
        } else {
            hits as i64
        };
        if score > best_op_score {
            best_op_score = score;
            best_op_idx = idx;
        }
    }

    let (op_lsb, op_w) = slices[best_op_idx].0;
    let mut parts = vec![format!("op:{op_lsb}:{op_w}")];
    let mut rest: Vec<(u8, u8)> = slices
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != best_op_idx)
        .map(|(_, &(slice, _))| slice)
        .collect();
    rest.sort_by_key(|&(lsb, _)| lsb);
    let field_names = ["dst", "src1", "src2", "imm"];
    for (i, (lsb, w)) in rest.into_iter().take(field_names.len()).enumerate() {
        parts.push(format!("{}:{lsb}:{w}", field_names[i]));
    }
    Some(parts.join(","))
}
