use std::collections::{BTreeMap, HashMap, HashSet};

use crate::tracer::record::ExtKind;

use super::{is_matching_hle_meta, TraceReader};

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

    let source = if align_input {
        &first_read
    } else {
        &last_write
    };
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
            .or_else(|| {
                reader
                    .modules()
                    .iter()
                    .find(|m| m.name.contains(lib.as_str()))
            })?;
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

    let mut per_trace_buffers: Vec<(String, u64, Vec<Option<u8>>)> =
        Vec::with_capacity(traces.len());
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
