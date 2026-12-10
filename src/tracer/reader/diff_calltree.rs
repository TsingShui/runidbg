use crate::tracer::record::{ExtKind, TraceRecord};

use super::types::{
    CallTreeNode, DiffTaintByteSpan, DiffTaintReport, TraceDiffEntry, TraceDiffSummary,
};
use super::{read_packed, TraceReader};

impl TraceReader {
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

}
