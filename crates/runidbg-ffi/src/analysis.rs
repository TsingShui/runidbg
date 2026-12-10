use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};

use runidbg_arm64_emu_tracer::tracer::{
    format_reg_slot, parse_reg_slot, DecompileOptions, FuncIdentifyOptions, FuncSortBy,
    StringScanOptions, StringSortBy, SymbolResolver, TaintOptions, TaintSeed,
};
use serde_json::{json, Value};

use crate::RunidbgSession;

fn fmt_loc(resolver: &SymbolResolver, pc: u64) -> String {
    if let Some(sym) = resolver.resolve_symbol(pc) {
        sym
    } else if let Some(addr) = resolver.resolve_addr(pc) {
        addr.format_short()
    } else {
        format!("0x{pc:x}")
    }
}

pub(crate) fn session_info_json(sess: &RunidbgSession) -> Value {
    let reader = &sess.reader;
    let total = reader.len();
    let mut unique_pcs = HashSet::new();
    let mut bl_counts: HashMap<u64, usize> = HashMap::new();
    let sample_cap = total.min(2_000_000);
    for i in 0..sample_cap {
        if let Some(rec) = reader.get(i) {
            unique_pcs.insert(rec.pc);
            let op = rec.opcode;
            if (op & 0xFC00_0000) == 0x9400_0000 {
                let imm26 = ((op & 0x03FF_FFFF) as i32) << 6 >> 6;
                let target = rec.pc.wrapping_add((imm26 as i64 * 4) as u64);
                *bl_counts.entry(target).or_insert(0) += 1;
            }
        }
    }

    let elf_sources = sess.snapshot_elf_sources();
    let resolver = sess.snapshot_resolver();

    let mut top_bl: Vec<(u64, usize)> = bl_counts.into_iter().collect();
    top_bl.sort_by_key(|a| std::cmp::Reverse(a.1));
    top_bl.truncate(15);

    let modules: Vec<Value> = reader
        .modules()
        .iter()
        .map(|m| {
            json!({
                "name": m.basename(),
                "full_name": m.name,
                "base": m.base,
                "size": m.size,
            })
        })
        .collect();

    let attached_elfs: Vec<Value> = elf_sources
        .iter()
        .map(|e| {
            json!({
                "path": e.path.display().to_string(),
                "name": e.path.file_name().and_then(|s| s.to_str()).unwrap_or(""),
                "base_override": e.base_override,
            })
        })
        .collect();

    json!({
        "path": sess.path,
        "total_insns": total,
        "unique_pcs": unique_pcs.len(),
        "has_ext": reader.has_ext(),
        "ext_len": reader.ext_len(),
        "is_archive": reader.is_archive(),
        "level": reader.recorded_level_name().unwrap_or("unknown"),
        "archive_note": reader.archive_note(),
        "archive_base": reader.archive_base_addr(),
        "fallback_base": sess.fallback_base,
        "missing_ext_warning": reader.missing_ext_warning(),
        "modules": modules,
        "attached_elfs": attached_elfs,
        "rodata_segment_count": sess.snapshot_rodata_segments().len(),
        "top_bl": top_bl.into_iter().map(|(pc, count)| json!({
            "pc": pc,
            "loc": fmt_loc(&resolver, pc),
            "count": count,
        })).collect::<Vec<_>>(),
    })
}

pub(crate) fn analyze_funcs_json(sess: &RunidbgSession, top_n: usize) -> Result<Value, String> {
    let reader = &sess.reader;
    let elf_sources = sess.snapshot_elf_sources();
    let opts = FuncIdentifyOptions {
        base_addr: sess.fallback_base,
        elf_sources,
        sort_by: FuncSortBy::TotalInsns,
        limit: if top_n == 0 { 200 } else { top_n },
        ..Default::default()
    };
    let (report, resolver) = reader
        .identify_functions(&opts)
        .map_err(|e| e.to_string())?;

    let functions: Vec<Value> = report
        .functions
        .iter()
        .map(|f| {
            let pct = if report.scanned_insns > 0 {
                (f.total_insns as f64) * 100.0 / (report.scanned_insns as f64)
            } else {
                0.0
            };
            json!({
                "entry_pc": f.entry_pc,
                "loc": fmt_loc(&resolver, f.entry_pc),
                "module_name": f.module_name,
                "module_offset": f.module_offset,
                "symbol_name": f.symbol_name,
                "source": f.source,
                "call_count": f.call_count,
                "total_insns": f.total_insns,
                "min_insns": f.min_insns,
                "max_insns": f.max_insns,
                "pct": pct,
                "first_idx": f.first_idx,
                "last_idx": f.last_idx,
                "span_bytes": f.code_max_pc.saturating_sub(f.code_min_pc).saturating_add(4),
                "has_prologue": f.has_prologue,
                "crypto_tags": f.crypto_tags,
                "sample_args": f.sample_args.iter().map(|(k, v)| json!({"name": k, "value": v})).collect::<Vec<_>>(),
                "sample_ret": f.sample_ret,
            })
        })
        .collect();

    let external_calls: Vec<Value> = report
        .external_calls
        .iter()
        .map(|e| {
            json!({
                "name": e.name,
                "kind": e.kind,
                "call_count": e.call_count,
                "first_idx": e.first_idx,
                "callers": e.callers.iter().map(|&pc| json!({
                    "pc": pc,
                    "loc": fmt_loc(&resolver, pc),
                })).collect::<Vec<_>>(),
            })
        })
        .collect();

    Ok(json!({
        "scanned_insns": report.scanned_insns,
        "total_identified": report.total_identified,
        "loaded_elf_symbols": report.loaded_elf_symbols,
        "functions": functions,
        "external_calls": external_calls,
    }))
}

pub(crate) fn analyze_calltree_json(
    sess: &RunidbgSession,
    max_depth: usize,
    min_insns: usize,
) -> Value {
    let reader = &sess.reader;
    let total = reader.len().max(1);
    let resolver = sess.snapshot_resolver();

    let nodes = reader.build_calltree();
    let depth_limit = if max_depth == 0 { 16 } else { max_depth };
    let filtered: Vec<Value> = nodes
        .into_iter()
        .enumerate()
        .filter(|(_, n)| n.depth <= depth_limit && n.insn_count() >= min_insns)
        .take(4096)
        .map(|(id, n)| {
            let insns = n.insn_count();
            let pct = (insns as f64) * 100.0 / (total as f64);
            json!({
                "id": id,
                "target_pc": n.target_pc,
                "caller_pc": n.caller_pc,
                "loc": fmt_loc(&resolver, n.target_pc),
                "caller_loc": if n.caller_pc != 0 { Some(fmt_loc(&resolver, n.caller_pc)) } else { None },
                "start_idx": n.start_idx,
                "end_idx": n.end_idx,
                "insns": insns,
                "depth": n.depth,
                "pct": pct,
            })
        })
        .collect();

    json!({
        "total_insns": reader.len(),
        "nodes": filtered,
    })
}

pub(crate) fn scan_strings_json(
    sess: &RunidbgSession,
    min_len: usize,
    only_writes: bool,
    final_only: bool,
    dedup_addr: bool,
    filter: Option<String>,
    limit: usize,
) -> Value {
    let reader = &sess.reader;
    let resolver = sess.snapshot_resolver();

    let opts = StringScanOptions {
        min_len: min_len.max(1),
        max_len: 512,
        include_writes: true,
        include_reads: !only_writes,
        final_only,
        dedup_addr,
        include_hle: true,
        include_utf16: true,
        filter,
        sort_by: StringSortBy::FirstSeq,
        limit: if limit == 0 { 500 } else { limit },
        ..Default::default()
    };
    let hits = reader.scan_strings(&opts);

    // Map seq_low32 to nearest idx via simple scan/helper? In TraceReader, first_seq is seq_low32;
    // when traces are contiguous (starting at 0), idx == first_seq. Let's resolve accurately if needed.
    let items: Vec<Value> = hits
        .into_iter()
        .map(|h| {
            let resolved_idx = idx_for_seq(reader, h.first_seq);
            json!({
                "value": h.value,
                "encoding": h.encoding,
                "byte_len": h.byte_len,
                "truncated": h.truncated,
                "addr": h.addr,
                "first_seq": h.first_seq,
                "last_seq": h.last_seq,
                "idx": resolved_idx,
                "first_pc": h.first_pc,
                "loc": fmt_loc(&resolver, h.first_pc),
                "source": h.source,
                "hit_count": h.hit_count,
            })
        })
        .collect();

    json!({
        "count": items.len(),
        "strings": items,
    })
}

pub(crate) fn scan_crypto_json(sess: &RunidbgSession) -> Value {
    let reader = &sess.reader;
    let resolver = sess.snapshot_resolver();

    let groups = reader.scan_crypto();
    let items: Vec<Value> = groups
        .into_iter()
        .map(|g| {
            json!({
                "algorithm": g.algorithm,
                "start_idx": g.start_idx,
                "end_idx": g.end_idx,
                "first_pc": g.first_pc,
                "loc": fmt_loc(&resolver, g.first_pc),
                "hit_count": g.hit_count,
                "distinct_constants": g.distinct_constants,
                "input_addrs": g.input_addrs.into_iter().map(|(a, l)| json!({"addr": a, "len": l})).collect::<Vec<_>>(),
                "output_addrs": g.output_addrs.into_iter().map(|(a, l)| json!({"addr": a, "len": l})).collect::<Vec<_>>(),
            })
        })
        .collect();

    json!({
        "count": items.len(),
        "groups": items,
    })
}

fn parse_u64_flex(v: &Value) -> Option<u64> {
    if let Some(n) = v.as_u64() {
        return Some(n);
    }
    let s = v.as_str()?.trim();
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()
    } else {
        s.parse::<u64>().ok()
    }
}

/// 在可能跨越 2^32 回绕的单调 `seq_low32` 序列中定位目标下标，返回 `(idx, is_exact)`。
fn idx_for_seq_with<F>(len: usize, get_seq: F, seq: u32) -> (usize, bool)
where
    F: Fn(usize) -> Option<u32>,
{
    if len == 0 {
        return (0, false);
    }
    let last = len - 1;
    let direct = seq as usize;
    if direct <= last && get_seq(direct) == Some(seq) {
        return (direct, true);
    }

    let first_seq = get_seq(0).unwrap_or(0);
    let last_seq = get_seq(last).unwrap_or(0);

    let bin_search = |mut lo: usize, mut hi: usize| -> (usize, bool) {
        let range_hi = hi;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let s = get_seq(mid).unwrap_or(0);
            if s < seq {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let clamped = lo.min(range_hi.saturating_sub(1)).min(last);
        let exact = get_seq(clamped) == Some(seq);
        (clamped, exact)
    };

    if first_seq <= last_seq {
        return bin_search(0, len);
    }

    // 发生 32-bit 回绕：先 O(log N) 找到首个 seq < first_seq 的回绕拐点 pivot
    let mut lo = 1usize;
    let mut hi = len;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if get_seq(mid).unwrap_or(0) >= first_seq {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let pivot = lo.min(len);
    if seq >= first_seq {
        bin_search(0, pivot.max(1))
    } else if pivot < len {
        bin_search(pivot, len)
    } else {
        (last, get_seq(last) == Some(seq))
    }
}

fn idx_for_seq_checked(
    reader: &runidbg_arm64_emu_tracer::tracer::TraceReader,
    seq: u32,
) -> (usize, bool) {
    idx_for_seq_with(reader.len(), |i| reader.get(i).map(|r| r.seq_low32), seq)
}

fn idx_for_seq(reader: &runidbg_arm64_emu_tracer::tracer::TraceReader, seq: u32) -> usize {
    idx_for_seq_checked(reader, seq).0
}

fn parse_hex_bytes(s: &str) -> Result<Vec<u8>, String> {
    let trimmed = s.trim();
    let stripped = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    let clean: String = stripped.chars().filter(|c| !c.is_whitespace()).collect();
    if clean.is_empty()
        || !clean.len().is_multiple_of(2)
        || !clean.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Err("无效的十六进制字节串（须为非空偶数长度 ASCII 十六进制）".to_string());
    }
    let mut out = Vec::with_capacity(clean.len() / 2);
    for chunk in clean.as_bytes().as_chunks::<2>().0 {
        let pair = std::str::from_utf8(chunk).map_err(|_| "非法十六进制字符".to_string())?;
        let byte =
            u8::from_str_radix(pair, 16).map_err(|_| format!("非法十六进制字节: {pair}"))?;
        out.push(byte);
    }
    Ok(out)
}

pub(crate) fn search_json(
    sess: &RunidbgSession,
    query_str: &str,
    cancel: Option<&AtomicBool>,
) -> Result<Value, String> {
    let q: Value = serde_json::from_str(query_str).map_err(|e| format!("无效查询 JSON: {e}"))?;
    let kind = q.get("kind").and_then(|v| v.as_str()).unwrap_or("ascii");
    let limit = q
        .get("limit")
        .and_then(|v| v.as_u64())
        .unwrap_or(200)
        .clamp(1, 2000) as usize;

    let reader = &sess.reader;
    let resolver = sess.snapshot_resolver();

    let mut hits: Vec<Value> = Vec::new();
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Ok(json!({ "cancelled": true, "hits": hits }));
    }
    match kind {
        "pc" => {
            let target_pc = q
                .get("pc")
                .and_then(parse_u64_flex)
                .ok_or_else(|| "缺少有效 pc 参数".to_string())?;
            for i in 0..reader.len() {
                if i.is_multiple_of(8192) && cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    return Ok(json!({ "cancelled": true, "hits": hits }));
                }
                if let Some(rec) = reader.get(i) {
                    let r_pc = rec.pc;
                    if r_pc == target_pc {
                        let r_seq = rec.seq_low32;
                        let r_op = rec.opcode;
                        let asm = bad64::decode(r_op, r_pc)
                            .map(|d| d.to_string())
                            .unwrap_or_else(|_| format!(".word {r_op:#010x}"));
                        hits.push(json!({
                            "idx": i,
                            "seq": r_seq,
                            "pc": r_pc,
                            "loc": fmt_loc(&resolver, r_pc),
                            "kind": "pc",
                            "summary": asm,
                        }));
                        if hits.len() >= limit {
                            break;
                        }
                    }
                }
            }
        }
        "val" => {
            let val = q
                .get("val")
                .and_then(parse_u64_flex)
                .ok_or_else(|| "缺少有效 val 参数".to_string())?;
            let found = reader.search_value_attributed(val);
            for (idx, rec, rid) in found.into_iter().take(limit) {
                let r_pc = rec.pc;
                let r_seq = rec.seq_low32;
                let rname = if rid < 32 {
                    format_reg_slot(rid)
                } else {
                    "REG".to_string()
                };
                hits.push(json!({
                    "idx": idx,
                    "seq": r_seq,
                    "pc": r_pc,
                    "loc": fmt_loc(&resolver, r_pc),
                    "kind": "reg_val",
                    "summary": format!("{rname} = 0x{val:x}"),
                }));
            }
        }
        "addr" => {
            let addr = q
                .get("addr")
                .and_then(parse_u64_flex)
                .ok_or_else(|| "缺少有效 addr 参数".to_string())?;
            let len = q.get("len").and_then(|v| v.as_u64()).unwrap_or(8).max(1);
            let only_writes = q
                .get("only_writes")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let only_reads = q
                .get("only_reads")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if only_writes && only_reads {
                return Err("only_writes 与 only_reads 不能同时为 true".to_string());
            }
            let include_reads = !only_writes;
            let include_writes = !only_reads;
            let found = reader.query_addr_history_filtered(
                addr,
                len,
                None,
                None,
                include_reads,
                include_writes,
                true,
                limit,
            );
            for h in found {
                let is_write = h.kind != "read";
                let rw = if is_write { "W" } else { "R" };
                hits.push(json!({
                    "idx": idx_for_seq(reader, h.seq_low32),
                    "seq": h.seq_low32,
                    "pc": h.pc,
                    "loc": fmt_loc(&resolver, h.pc),
                    "kind": h.kind,
                    "addr": h.addr,
                    "size": h.size,
                    "value": h.value,
                    "summary": format!("[{}{}] 0x{:x} = 0x{:x}", rw, h.size, h.addr, h.value),
                }));
            }
        }
        "ascii" | "bytes" => {
            let pat = if kind == "ascii" {
                let text = q
                    .get("text")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| "缺少 text 参数".to_string())?;
                if text.is_empty() {
                    return Err("搜索文本不能为空".to_string());
                }
                text.as_bytes().to_vec()
            } else {
                let hex = q
                    .get("hex")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| "缺少 hex 参数".to_string())?;
                parse_hex_bytes(hex)?
            };
            let found = reader.search_mem_bytes_bounded(&pat, None, None, limit);
            for m in found {
                let (idx, exact) = idx_for_seq_checked(reader, m.seq_low32);
                let pc = if exact {
                    reader.get(idx).map(|r| r.pc).unwrap_or(m.pc)
                } else if m.pc != 0 {
                    m.pc
                } else {
                    reader.get(idx).map(|r| r.pc).unwrap_or(0)
                };
                hits.push(json!({
                    "idx": idx,
                    "seq": m.seq_low32,
                    "pc": pc,
                    "loc": fmt_loc(&resolver, pc),
                    "kind": kind,
                    "addr": m.addr,
                    "summary": format!("mem[0x{:x}] 命中 {}B 模式", m.addr, pat.len()),
                }));
            }
        }
        other => return Err(format!("不支持的搜索类型: {other}")),
    }

    Ok(json!({
        "cancelled": false,
        "count": hits.len(),
        "hits": hits,
    }))
}

pub(crate) fn regs_at_json(sess: &RunidbgSession, idx: u64) -> Result<Value, String> {
    let reader = &sess.reader;
    if reader.is_empty() {
        return Err("Trace 为空".to_string());
    }
    let idx_u = usize::try_from(idx).unwrap_or(usize::MAX).min(reader.len() - 1);
    let rec = reader
        .get(idx_u)
        .ok_or_else(|| format!("无效指令下标: {idx_u}"))?;
    let rec_seq = rec.seq_low32;
    let rec_pc = rec.pc;
    let resolver = sess.snapshot_resolver();

    let (pre_regs, _pre_pc) = reader.reconstruct_regs_at(idx_u);
    let mut post_regs = pre_regs;
    let mut changed_ids = HashSet::new();
    let mut has_contiguous_next = false;

    // 若下一条指令紧邻当前指令，先依据 next.reg_diff_mask 标记变更并清除旧值（避免缺少 .ext 时 post 残留旧 pre）
    if let Some(next_rec) = reader.get(idx_u + 1) {
        if next_rec.seq_low32 == rec_seq.wrapping_add(1) {
            has_contiguous_next = true;
            let mask = next_rec.reg_diff_mask;
            for r in 0..32u8 {
                if (mask & (1u32 << r)) != 0 {
                    changed_ids.insert(r);
                    post_regs[r as usize] = None;
                }
            }
        }
    }

    let deltas = reader.reg_deltas_for(idx_u);
    let post_available = has_contiguous_next || !deltas.is_empty();
    if !post_available {
        post_regs = [None; 32];
    }
    for (rid, val) in deltas {
        changed_ids.insert(rid);
        if (rid as usize) < post_regs.len() {
            post_regs[rid as usize] = Some(val);
        }
    }

    let mut regs_json = Vec::with_capacity(32);
    for r in 0..31u8 {
        regs_json.push(json!({
            "id": r,
            "name": format!("X{r}"),
            "pre": pre_regs[r as usize],
            "post": post_regs[r as usize],
            "changed": changed_ids.contains(&r),
        }));
    }
    regs_json.push(json!({
        "id": 31,
        "name": "SP",
        "pre": pre_regs[31],
        "post": post_regs[31],
        "changed": changed_ids.contains(&31),
    }));

    Ok(json!({
        "idx": idx_u,
        "seq": rec_seq,
        "pc": rec_pc,
        "loc": fmt_loc(&resolver, rec_pc),
        "post_available": post_available,
        "regs": regs_json,
    }))
}

pub(crate) fn mem_at_json(
    sess: &RunidbgSession,
    addr: u64,
    len: usize,
    idx: u64,
) -> Result<Value, String> {
    let reader = &sess.reader;
    if reader.is_empty() {
        return Err("Trace 为空".to_string());
    }
    let clamped_len = len.clamp(1, 4096);
    let idx_u = usize::try_from(idx).unwrap_or(usize::MAX).min(reader.len() - 1);
    let seq = reader
        .get(idx_u)
        .map(|r| r.seq_low32)
        .unwrap_or(idx_u as u32);

    let bytes = reader.reconstruct_mem_at(addr, clamped_len, seq);
    let known = bytes.iter().filter(|b| b.is_some()).count();
    let json_bytes: Vec<Value> = bytes
        .iter()
        .map(|b| match b {
            Some(v) => Value::from(*v),
            None => Value::Null,
        })
        .collect();

    Ok(json!({
        "addr": addr,
        "len": clamped_len,
        "idx": idx_u,
        "seq": seq,
        "known": known,
        "bytes": json_bytes,
    }))
}

fn parse_seed(req: &Value) -> Result<TaintSeed, String> {
    let seed_type = req
        .get("seed_type")
        .and_then(|v| v.as_str())
        .unwrap_or("mem");
    match seed_type {
        "mem" => {
            let addr = req
                .get("addr")
                .and_then(parse_u64_flex)
                .ok_or_else(|| "缺少有效 addr".to_string())?;
            let len = req
                .get("len")
                .and_then(|v| v.as_u64())
                .unwrap_or(8)
                .clamp(1, 4096) as usize;
            Ok(TaintSeed::Mem { addr, len })
        }
        "reg" => {
            let reg_name = req
                .get("reg")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "缺少 reg 参数".to_string())?;
            let reg_id = parse_reg_slot(reg_name)
                .ok_or_else(|| format!("无法识别寄存器名: {reg_name}"))?;
            Ok(TaintSeed::Reg { reg_id })
        }
        other => Err(format!("未知 seed_type: {other}")),
    }
}

pub(crate) fn run_taint_json(
    sess: &RunidbgSession,
    req_str: &str,
    cancel: Option<&AtomicBool>,
) -> Result<Value, String> {
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Ok(json!({ "cancelled": true }));
    }
    let req: Value = serde_json::from_str(req_str).map_err(|e| format!("无效污点请求 JSON: {e}"))?;
    let mode = req
        .get("mode")
        .and_then(|v| v.as_str())
        .unwrap_or("backward");
    let seed = parse_seed(&req)?;
    let opts = TaintOptions {
        anchor_idx: req.get("anchor_idx").and_then(|v| v.as_u64()).map(|n| n as usize),
        min_idx: req.get("from_idx").and_then(|v| v.as_u64()).map(|n| n as usize),
        max_insns: req
            .get("max_insns")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize,
        max_steps: req
            .get("max_steps")
            .and_then(|v| v.as_u64())
            .unwrap_or(1024)
            .clamp(1, 8192) as usize,
        track_mem_index: req
            .get("track_mem_index")
            .and_then(|v| v.as_bool())
            .unwrap_or(true),
        track_sp: req
            .get("track_sp")
            .and_then(|v| v.as_bool())
            .unwrap_or(false),
        ..Default::default()
    };

    let reader = &sess.reader;
    let report = match mode {
        "forward" => reader.taint_forward(&seed, &opts),
        "backward" => reader.taint_backward(&seed, &opts),
        other => return Err(format!("不支持的污点模式: {other}（仅支持 forward / backward）")),
    };

    let resolver = sess.snapshot_resolver();

    let steps: Vec<Value> = report
        .steps
        .iter()
        .map(|s| {
            json!({
                "idx": s.idx,
                "seq": s.seq,
                "pc": s.pc,
                "loc": fmt_loc(&resolver, s.pc),
                "asm": s.asm,
                "kind": s.kind,
                "sources": s.sources,
                "dests": s.dests,
                "value": s.value,
            })
        })
        .collect();
    let hit_indices: Vec<usize> = report.steps.iter().map(|s| s.idx).collect();

    Ok(json!({
        "cancelled": false,
        "mode": report.mode,
        "seed_desc": report.seed_desc,
        "anchor_idx": report.anchor_idx,
        "stop_idx": report.stop_idx,
        "scanned_insns": report.scanned_insns,
        "total_matching_steps": report.total_matching_steps,
        "hit_indices": hit_indices,
        "steps": steps,
        "tainted_regs": report.tainted_regs.iter().map(|(n, m)| json!({"name": n, "mask": m})).collect::<Vec<_>>(),
        "tainted_mem_ranges": report.tainted_mem_ranges.iter().map(|(a, l, m)| json!({"addr": a, "len": l, "mask": m})).collect::<Vec<_>>(),
        "origin_annotations": report.origin_annotations,
    }))
}

pub(crate) fn run_decompile_json(
    sess: &RunidbgSession,
    req_str: &str,
    cancel: Option<&AtomicBool>,
) -> Result<Value, String> {
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Ok(json!({ "cancelled": true }));
    }
    let req: Value =
        serde_json::from_str(req_str).map_err(|e| format!("无效反编译请求 JSON: {e}"))?;
    let seed = parse_seed(&req)?;
    let fold_rodata = req
        .get("fold_rodata")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let rodata_segments = if fold_rodata {
        sess.snapshot_rodata_segments()
    } else {
        Vec::new()
    };

    let opts = DecompileOptions {
        anchor_idx: req.get("anchor_idx").and_then(|v| v.as_u64()).map(|n| n as usize),
        from_idx: req.get("from_idx").and_then(|v| v.as_u64()).map(|n| n as usize),
        fold_rodata,
        max_insns: req
            .get("max_insns")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize,
        max_steps: req
            .get("max_steps")
            .and_then(|v| v.as_u64())
            .unwrap_or(4096)
            .clamp(1, 50_000) as usize,
        track_mem_index: req
            .get("track_mem_index")
            .and_then(|v| v.as_bool())
            .unwrap_or(true),
        track_sp: req
            .get("track_sp")
            .and_then(|v| v.as_bool())
            .unwrap_or(false),
        function_name: req
            .get("fn_name")
            .and_then(|v| v.as_str())
            .unwrap_or("decompiled_slice")
            .to_string(),
        simplify: req
            .get("simplify")
            .and_then(|v| v.as_bool())
            .unwrap_or(true),
        emit_smt2: req
            .get("emit_smt2")
            .and_then(|v| v.as_bool())
            .unwrap_or(false),
        rodata_segments,
        ..Default::default()
    };

    let report = sess.reader.decompile_slice(&seed, &opts);
    Ok(json!({
        "cancelled": false,
        "seed_desc": report.seed_desc,
        "anchor_idx": report.anchor_idx,
        "stop_idx": report.stop_idx,
        "scanned_insns": report.scanned_insns,
        "slice_insns": report.slice_insns,
        "raw_nodes": report.raw_nodes,
        "simplified_nodes": report.simplified_nodes,
        "output_len": report.output_len,
        "expected_output": report.expected_output,
        "evaluated_output": report.evaluated_output,
        "expected_output_bytes_hex": report.expected_output_bytes_hex,
        "evaluated_output_bytes_hex": report.evaluated_output_bytes_hex,
        "verified": report.verified,
        "origin_annotations": report.origin_annotations,
        "c_code": report.c_code,
        "smt2": report.smt2,
        "fold_rodata": fold_rodata,
    }))
}
