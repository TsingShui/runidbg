use std::rc::Rc;

use rquickjs::{Array, BigInt, Ctx, Function, Object, TypedArray, Value};

use crate::tracer::{
    decode_instruction_with_options, format_ascii_hint, MemPatternHit, TraceArchive, TraceReader,
};

use super::super::SharedHost;
use super::helpers::{
    archive_info_to_js, default_thread_dir_rtrace_path, js_addr_to_u64_strict,
    js_bytes_or_hex_to_vec, opt_addr_u64, opt_bool_strict, opt_nonneg_usize, parse_pack_options,
    register_trace_reader, require_nonneg_int, throw_err,
};

fn trace_lines_result_to_js<'js>(
    ctx: &Ctx<'js>,
    reader: &TraceReader,
    lines: Vec<String>,
) -> rquickjs::Result<Object<'js>> {
    let out = Object::new(ctx.clone())?;
    out.set("totalRecords", reader.len() as f64)?;
    out.set("totalExtRecords", reader.ext_len() as f64)?;
    out.set("missingExtWarning", reader.missing_ext_warning())?;
    out.set("returned", lines.len() as f64)?;
    let arr = Array::new(ctx.clone())?;
    for (i, line) in lines.into_iter().enumerate() {
        arr.set(i, line)?;
    }
    out.set("lines", arr)?;
    Ok(out)
}

fn trace_mem_hits_to_js<'js>(
    ctx: &Ctx<'js>,
    reader: &TraceReader,
    base_addr: u64,
    lines: Vec<String>,
    hits: Vec<MemPatternHit>,
) -> rquickjs::Result<Object<'js>> {
    let out = trace_lines_result_to_js(ctx, reader, lines)?;
    let hits_arr = Array::new(ctx.clone())?;
    for (i, hit) in hits.into_iter().enumerate() {
        let ho = Object::new(ctx.clone())?;
        ho.set("seq", hit.seq_low32 as f64)?;
        ho.set("pc", hit.pc as f64)?;
        ho.set("pcHex", format!("0x{:016x}", hit.pc))?;
        if let Some(loc) = reader.format_addr_tag(hit.pc, base_addr) {
            ho.set("location", loc)?;
        } else {
            ho.set("location", Value::new_null(ctx.clone()))?;
        }
        ho.set("addr", hit.addr as f64)?;
        ho.set("addrHex", format!("0x{:016x}", hit.addr))?;
        ho.set("len", hit.matched_len as f64)?;
        hits_arr.set(i, ho)?;
    }
    out.set("hits", hits_arr)?;
    Ok(out)
}

pub(super) fn register_offline_analysis<'js>(
    ctx: &Ctx<'js>,
    native: &Object<'js>,
    host: &SharedHost,
) -> rquickjs::Result<()> {
    // ---- Phase 2: EnvDiag (缺环境自动诊断与模板生成) ----
    {
        let host = Rc::clone(host);
        native.set(
            "diagSetEnabled",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize, enabled: bool| -> rquickjs::Result<()> {
                    let h = host.borrow();
                    let entry = h
                        .emus
                        .get(emu_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                    if enabled {
                        entry.emu.diag().enable();
                    } else {
                        entry.emu.diag().disable();
                    }
                    Ok(())
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "diagClear",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize| -> rquickjs::Result<()> {
                    let h = host.borrow();
                    let entry = h
                        .emus
                        .get(emu_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                    entry.emu.diag().clear();
                    Ok(())
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "diagReport",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize| -> rquickjs::Result<Object<'js>> {
                    let snap = {
                        let h = host.borrow();
                        let entry = h
                            .emus
                            .get(emu_id)
                            .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                        entry.emu.diag().snapshot()
                    };
                    let out = Object::new(ctx.clone())?;
                    let files = Object::new(ctx.clone())?;
                    for (k, v) in snap.missing_files {
                        files.set(k, v as f64)?;
                    }
                    let props = Object::new(ctx.clone())?;
                    for (k, v) in snap.missing_properties {
                        props.set(k, v as f64)?;
                    }
                    let syscalls = Object::new(ctx.clone())?;
                    for (k, v) in snap.missing_syscalls {
                        syscalls.set(k.to_string(), v as f64)?;
                    }
                    let jni = Object::new(ctx.clone())?;
                    for (k, v) in snap.missing_jni {
                        jni.set(k, v as f64)?;
                    }
                    let hle = Object::new(ctx.clone())?;
                    for (k, v) in snap.missing_hle {
                        hle.set(k, v as f64)?;
                    }
                    let jni_fields = Object::new(ctx.clone())?;
                    for (k, v) in snap.missing_jni_fields {
                        jni_fields.set(k, v as f64)?;
                    }
                    let auxv = Object::new(ctx.clone())?;
                    for (k, v) in snap.missing_auxv {
                        auxv.set(k.to_string(), v as f64)?;
                    }
                    out.set("missingFiles", files)?;
                    out.set("missingProperties", props)?;
                    out.set("missingSyscalls", syscalls)?;
                    out.set("missingJni", jni)?;
                    out.set("missingHle", hle)?;
                    out.set("missingJniFields", jni_fields)?;
                    out.set("missingAuxv", auxv)?;
                    Ok(out)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "diagGeneratePatchJs",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize| -> rquickjs::Result<String> {
                    let h = host.borrow();
                    let entry = h
                        .emus
                        .get(emu_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                    Ok(entry.emu.diag().generate_patch_js())
                },
            )?,
        )?;
    }

    // ---- 离线 Trace 查询与双跑差分（Trace.open / Trace.listThreads / Trace.diff）----
    {
        let host = Rc::clone(host);
        native.set(
            "traceOpen",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      idx_path: String,
                      ext_opt: Option<String>,
                      tid_opt: Option<f64>|
                      -> rquickjs::Result<Object<'js>> {
                    let tid = match tid_opt {
                        Some(v) => Some(require_nonneg_int(&ctx, v, "tid")?),
                        None => None,
                    };
                    let idx_p = std::path::PathBuf::from(&idx_path);
                    let resolved_ext = if let Some(ep) = ext_opt {
                        Some(std::path::PathBuf::from(ep))
                    } else if !idx_p.is_dir() && !TraceArchive::is_rtrace_file(&idx_p) {
                        crate::tracer::resolve_sibling_ext_path(&idx_p)
                    } else {
                        None
                    };
                    let reader = TraceReader::open_with_tid(&idx_p, resolved_ext.as_deref(), tid)
                        .map_err(|e| throw_err(&ctx, e))?;
                    let mut h = host
                        .try_borrow_mut()
                        .map_err(|_| throw_err(&ctx, "不可重入"))?;
                    register_trace_reader(&ctx, &mut h, reader)
                },
            )?,
        )?;
    }

    {
        native.set(
            "traceListThreads",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, path: String| -> rquickjs::Result<Array<'js>> {
                    let entries =
                        TraceReader::list_threads(&path).map_err(|e| throw_err(&ctx, e))?;
                    let arr = Array::new(ctx.clone())?;
                    for (i, e) in entries.into_iter().enumerate() {
                        let o = Object::new(ctx.clone())?;
                        o.set("tid", e.tid as f64)?;
                        o.set("totalInsns", e.total_insns as f64)?;
                        o.set("hasExt", e.has_ext)?;
                        if let Some(p) = e.idx_path {
                            o.set("idxPath", p.to_string_lossy().as_ref())?;
                        } else {
                            o.set("idxPath", Value::new_null(ctx.clone()))?;
                        }
                        if let Some(p) = e.ext_path {
                            o.set("extPath", p.to_string_lossy().as_ref())?;
                        } else {
                            o.set("extPath", Value::new_null(ctx.clone()))?;
                        }
                        arr.set(i, o)?;
                    }
                    Ok(arr)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "traceSimdDeltas",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      trace_id: usize,
                      seq_index: f64|
                      -> rquickjs::Result<Array<'js>> {
                    let idx_u64 = require_nonneg_int(&ctx, seq_index, "seqIndex")?;
                    let idx = usize::try_from(idx_u64)
                        .map_err(|_| throw_err(&ctx, "seqIndex 超出平台范围"))?;
                    let h = host.try_borrow().map_err(|_| throw_err(&ctx, "不可重入"))?;
                    let reader = h
                        .trace_readers
                        .get(trace_id)
                        .and_then(Option::as_ref)
                        .ok_or_else(|| throw_err(&ctx, "无效或已关闭的 traceId"))?;
                    let arr = Array::new(ctx.clone())?;
                    let Some(rec) = reader.get(idx) else {
                        return Ok(arr);
                    };
                    for (i, (reg_idx, val)) in reader.simd_deltas_for(&rec).into_iter().enumerate()
                    {
                        let lo = val as u64;
                        let hi = (val >> 64) as u64;
                        let o = Object::new(ctx.clone())?;
                        o.set("reg", reg_idx as f64)?;
                        o.set("regName", format!("q{reg_idx}"))?;
                        o.set("loHex", format!("0x{lo:016x}"))?;
                        o.set("hiHex", format!("0x{hi:016x}"))?;
                        o.set("hex128", format!("0x{val:032x}"))?;
                        arr.set(i, o)?;
                    }
                    Ok(arr)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "traceNzcvDelta",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      trace_id: usize,
                      seq_index: f64|
                      -> rquickjs::Result<Value<'js>> {
                    let idx_u64 = require_nonneg_int(&ctx, seq_index, "seqIndex")?;
                    let idx = usize::try_from(idx_u64)
                        .map_err(|_| throw_err(&ctx, "seqIndex 超出平台范围"))?;
                    let h = host.try_borrow().map_err(|_| throw_err(&ctx, "不可重入"))?;
                    let reader = h
                        .trace_readers
                        .get(trace_id)
                        .and_then(Option::as_ref)
                        .ok_or_else(|| throw_err(&ctx, "无效或已关闭的 traceId"))?;
                    let Some(rec) = reader.get(idx) else {
                        return Ok(Value::new_null(ctx.clone()));
                    };
                    let Some(val32) = reader.nzcv_delta_for(&rec) else {
                        return Ok(Value::new_null(ctx.clone()));
                    };
                    let o = Object::new(ctx.clone())?;
                    o.set("value", val32 as f64)?;
                    o.set("hex", format!("0x{val32:08x}"))?;
                    o.set("n", (val32 & (1 << 31)) != 0)?;
                    o.set("z", (val32 & (1 << 30)) != 0)?;
                    o.set("c", (val32 & (1 << 29)) != 0)?;
                    o.set("v", (val32 & (1 << 28)) != 0)?;
                    Ok(o.into_value())
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "traceClose",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, trace_id: usize| -> rquickjs::Result<bool> {
                    let mut h = host
                        .try_borrow_mut()
                        .map_err(|_| throw_err(&ctx, "不可重入"))?;
                    Ok(h.trace_readers
                        .get_mut(trace_id)
                        .and_then(Option::take)
                        .is_some())
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "traceQuery",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, trace_id: usize, opts: Object<'js>| -> rquickjs::Result<Array<'js>> {
                    let h = host.try_borrow().map_err(|_| throw_err(&ctx, "不可重入"))?;
                    let reader = h
                        .trace_readers
                        .get(trace_id)
                        .and_then(Option::as_ref)
                        .ok_or_else(|| throw_err(&ctx, "无效或已关闭的 traceId"))?;
                    let limit: usize = match opts.get::<_, f64>("limit") {
                        Ok(v) if v.is_finite() && v > 0.0 => v as usize,
                        _ => 200,
                    };
                    let parse_opt_seq = |key: &str| -> rquickjs::Result<Option<u32>> {
                        match opts.get::<_, Value<'js>>(key) {
                            Ok(v) if !v.is_undefined() && !v.is_null() => {
                                let n = js_addr_to_u64_strict(&ctx, &v)?;
                                Ok(Some(n.min(u32::MAX as u64) as u32))
                            }
                            _ => Ok(None),
                        }
                    };
                    let at_seq = parse_opt_seq("at")?;
                    let min_seq = parse_opt_seq("minSeq")?;
                    let max_seq = parse_opt_seq("maxSeq")?;

                    let val_opt = opts
                        .get::<_, Value<'js>>("value")
                        .ok()
                        .filter(|v| !v.is_undefined() && !v.is_null());
                    let addr_opt = opts
                        .get::<_, Value<'js>>("addr")
                        .ok()
                        .filter(|v| !v.is_undefined() && !v.is_null());
                    if val_opt.is_some() && addr_opt.is_some() {
                        return Err(throw_err(&ctx, "trace.query 的 value 与 addr 参数互斥，请只提供其中一个"));
                    }
                    let upper_seq = max_seq.or(at_seq);

                    let hits = if let Some(v) = val_opt {
                        let target = js_addr_to_u64_strict(&ctx, &v)?;
                        let width = opts
                            .get::<_, f64>("width")
                            .ok()
                            .filter(|w| w.is_finite())
                            .or_else(|| {
                                opts.get::<_, f64>("align")
                                    .ok()
                                    .filter(|w| w.is_finite())
                            })
                            .map(|w| (w.clamp(1.0, 8.0)) as u8)
                            .unwrap_or_else(|| if target > u32::MAX as u64 { 8 } else { 4 });
                        reader.query_writes_by_value(target, width, min_seq, upper_seq, limit)
                    } else if let Some(av) = addr_opt {
                        let addr = js_addr_to_u64_strict(&ctx, &av)?;
                        let len = match opts.get::<_, Value<'js>>("len") {
                            Ok(v) if !v.is_undefined() && !v.is_null() => {
                                let n = v.as_number().ok_or_else(|| {
                                    throw_err(&ctx, "trace.query 参数 len 必须为正整数")
                                })?;
                                let u = require_nonneg_int(&ctx, n, "len")?;
                                if u == 0 {
                                    return Err(throw_err(&ctx, "trace.query 参数 len 必须 >= 1"));
                                }
                                u
                            }
                            _ => 1,
                        };
                        let writes_only: Option<bool> = match opts.get::<_, Value<'js>>("writesOnly") {
                            Ok(v) if !v.is_undefined() && !v.is_null() => Some(
                                v.as_bool().ok_or_else(|| {
                                    throw_err(&ctx, "trace.query 参数 writesOnly 必须为布尔值")
                                })?,
                            ),
                            _ => None,
                        };
                        let kind_str: Option<String> = match opts.get::<_, Value<'js>>("kind") {
                            Ok(v) if !v.is_undefined() && !v.is_null() => Some(
                                v.as_string()
                                    .and_then(|s| s.to_string().ok())
                                    .ok_or_else(|| {
                                        throw_err(&ctx, "trace.query 参数 kind 必须为字符串 (\"r\" | \"w\" | \"rw\")")
                                    })?
                                    .to_ascii_lowercase(),
                            ),
                            _ => None,
                        };
                        let (include_reads, include_writes) = match (kind_str.as_deref(), writes_only) {
                            (Some("r" | "read" | "reads"), Some(true)) => {
                                return Err(throw_err(
                                    &ctx,
                                    "trace.query 参数 kind=\"r\" 与 writesOnly=true 互斥",
                                ));
                            }
                            (Some("r" | "read" | "reads"), _) => (true, false),
                            (Some("w" | "write" | "writes"), _) => (false, true),
                            (Some("rw" | "all"), Some(true)) => {
                                return Err(throw_err(
                                    &ctx,
                                    "trace.query 参数 kind=\"rw\" 与 writesOnly=true 互斥",
                                ));
                            }
                            (Some("rw" | "all"), _) => (true, true),
                            (None, Some(true)) => (false, true),
                            (None, _) => (true, true),
                            (Some(other), _) => {
                                return Err(throw_err(
                                    &ctx,
                                    format!("无效的 trace.query kind `{other}`（支持 \"r\" | \"w\" | \"rw\"）"),
                                ));
                            }
                        };
                        let include_hle: bool = match opts.get::<_, Value<'js>>("includeHle") {
                            Ok(v) if !v.is_undefined() && !v.is_null() => v.as_bool().ok_or_else(|| {
                                throw_err(&ctx, "trace.query 参数 includeHle 必须为布尔值")
                            })?,
                            _ => true,
                        };
                        reader.query_addr_history_filtered(
                            addr,
                            len,
                            min_seq,
                            upper_seq,
                            include_reads,
                            include_writes,
                            include_hle,
                            limit,
                        )
                    } else {
                        return Err(throw_err(&ctx, "trace.query 需要提供 value 或 addr 参数"));
                    };

                    let arr = Array::new(ctx.clone())?;
                    for (i, hit) in hits.iter().enumerate() {
                        let o = Object::new(ctx.clone())?;
                        o.set("seq", hit.seq_low32 as f64)?;
                        o.set("pc", hit.pc as f64)?;
                        o.set("pcHex", format!("0x{:016x}", hit.pc))?;
                        o.set("addr", hit.addr as f64)?;
                        o.set("addrHex", format!("0x{:016x}", hit.addr))?;
                        o.set("size", hit.size as f64)?;
                        o.set("kind", hit.kind)?;
                        o.set("value", hit.value as f64)?;
                        o.set("value64", BigInt::from_u64(ctx.clone(), hit.value)?)?;
                        o.set("valueHex", format!("0x{:x}", hit.value))?;
                        if hit.src != 0 {
                            o.set("src", hit.src as f64)?;
                            o.set("srcHex", format!("0x{:016x}", hit.src))?;
                        }
                        arr.set(i, o)?;
                    }
                    Ok(arr)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "traceHleEvents",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, trace_id: usize, limit: f64| -> rquickjs::Result<Array<'js>> {
                    let h = host.try_borrow().map_err(|_| throw_err(&ctx, "不可重入"))?;
                    let reader = h
                        .trace_readers
                        .get(trace_id)
                        .and_then(Option::as_ref)
                        .ok_or_else(|| throw_err(&ctx, "无效或已关闭的 traceId"))?;
                    let cap = if limit.is_finite() && limit > 0.0 {
                        limit as usize
                    } else {
                        500
                    };
                    let evs = reader.hle_events();
                    let arr = Array::new(ctx.clone())?;
                    for (i, ev) in evs.into_iter().take(cap).enumerate() {
                        let o = Object::new(ctx.clone())?;
                        o.set("seq", ev.seq_low32 as f64)?;
                        o.set("op", ev.op)?;
                        o.set("dst", ev.dst as f64)?;
                        o.set("dstHex", format!("0x{:016x}", ev.dst))?;
                        o.set("src", ev.src as f64)?;
                        o.set("srcHex", format!("0x{:016x}", ev.src))?;
                        o.set("len", ev.len as f64)?;
                        o.set("pc", ev.pc as f64)?;
                        o.set("pcHex", format!("0x{:016x}", ev.pc))?;
                        arr.set(i, o)?;
                    }
                    Ok(arr)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "traceReconstructMem",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      trace_id: usize,
                      addr_val: Value<'js>,
                      len: f64,
                      at_seq_val: Value<'js>|
                      -> rquickjs::Result<Object<'js>> {
                    let addr = js_addr_to_u64_strict(&ctx, &addr_val)?;
                    let byte_len_u64 = require_nonneg_int(&ctx, len, "len")?;
                    if byte_len_u64 > 65536 {
                        return Err(throw_err(
                            &ctx,
                            format!("reconstructMem 参数 len 超出上限 65536: {byte_len_u64}"),
                        ));
                    }
                    let byte_len = byte_len_u64 as usize;
                    let seq = if at_seq_val.is_undefined() || at_seq_val.is_null() {
                        u32::MAX
                    } else {
                        js_addr_to_u64_strict(&ctx, &at_seq_val)?.min(u32::MAX as u64) as u32
                    };
                    let h = host.try_borrow().map_err(|_| throw_err(&ctx, "不可重入"))?;
                    let reader = h
                        .trace_readers
                        .get(trace_id)
                        .and_then(Option::as_ref)
                        .ok_or_else(|| throw_err(&ctx, "无效或已关闭的 traceId"))?;
                    if byte_len == 0 {
                        let out = Object::new(ctx.clone())?;
                        out.set("addrHex", format!("0x{addr:016x}"))?;
                        out.set("atSeq", seq as f64)?;
                        out.set("knownBytes", 0.0f64)?;
                        out.set("hex", "")?;
                        out.set("bytes", TypedArray::new(ctx.clone(), Vec::<u8>::new())?)?;
                        return Ok(out);
                    }
                    let bytes = reader.reconstruct_mem_at(addr, byte_len, seq);
                    let mut hex = String::with_capacity(byte_len * 2);
                    let mut known = 0usize;
                    let raw: Vec<u8> = bytes
                        .iter()
                        .map(|mb| match mb {
                            Some(b) => {
                                known += 1;
                                hex.push_str(&format!("{b:02x}"));
                                *b
                            }
                            None => {
                                hex.push_str("??");
                                0
                            }
                        })
                        .collect();
                    let out = Object::new(ctx.clone())?;
                    out.set("addrHex", format!("0x{addr:016x}"))?;
                    out.set("atSeq", seq as f64)?;
                    out.set("knownBytes", known as f64)?;
                    out.set("hex", hex)?;
                    out.set("bytes", TypedArray::new(ctx.clone(), raw)?)?;
                    Ok(out)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "traceModules",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, trace_id: usize| -> rquickjs::Result<Array<'js>> {
                    let h = host.try_borrow().map_err(|_| throw_err(&ctx, "不可重入"))?;
                    let reader = h
                        .trace_readers
                        .get(trace_id)
                        .and_then(|o| o.as_ref())
                        .ok_or_else(|| throw_err(&ctx, format!("无效的 traceId: {trace_id}")))?;
                    let arr = Array::new(ctx.clone())?;
                    for (i, m) in reader.modules().iter().enumerate() {
                        let o = Object::new(ctx.clone())?;
                        o.set("name", m.name.as_str())?;
                        o.set("base", m.base as f64)?;
                        o.set("base64", BigInt::from_u64(ctx.clone(), m.base)?)?;
                        o.set("baseHex", format!("0x{:016x}", m.base))?;
                        o.set("size", m.size as f64)?;
                        o.set("sizeHex", format!("0x{:x}", m.size))?;
                        arr.set(i, o)?;
                    }
                    Ok(arr)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "traceResolveAddr",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      trace_id: usize,
                      pc_val: Value<'js>,
                      fallback_base_val: Value<'js>|
                      -> rquickjs::Result<Value<'js>> {
                    let pc = js_addr_to_u64_strict(&ctx, &pc_val)?;
                    let fallback_base =
                        if fallback_base_val.is_undefined() || fallback_base_val.is_null() {
                            0
                        } else {
                            js_addr_to_u64_strict(&ctx, &fallback_base_val)?
                        };
                    let h = host.try_borrow().map_err(|_| throw_err(&ctx, "不可重入"))?;
                    let reader = h
                        .trace_readers
                        .get(trace_id)
                        .and_then(|o| o.as_ref())
                        .ok_or_else(|| throw_err(&ctx, format!("无效的 traceId: {trace_id}")))?;
                    let Some(res) = reader.resolve_addr(pc, fallback_base) else {
                        return Ok(Value::new_null(ctx.clone()));
                    };
                    let o = Object::new(ctx.clone())?;
                    if let Some(ref m) = res.module_name {
                        o.set("module", m.as_str())?;
                    } else {
                        o.set("module", Value::new_null(ctx.clone()))?;
                    }
                    o.set("offset", res.offset as f64)?;
                    o.set("offsetHex", format!("0x{:x}", res.offset))?;
                    o.set("label", res.format_short())?;
                    Ok(o.into_value())
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "traceScanStrings",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      trace_id: usize,
                      opts: Object<'js>|
                      -> rquickjs::Result<Array<'js>> {
                    let mut scan_opts = crate::tracer::StringScanOptions::default();
                    if let Ok(v) = opts.get::<_, Value<'js>>("minLen") {
                        if !v.is_undefined() && !v.is_null() {
                            let n = v.as_number().ok_or_else(|| {
                                throw_err(&ctx, "scanStrings 参数 minLen 必须为 2..=64 的整数")
                            })?;
                            if !n.is_finite() || n.fract() != 0.0 || !(2.0..=64.0).contains(&n) {
                                return Err(throw_err(
                                    &ctx,
                                    "scanStrings 参数 minLen 必须为 2..=64 的整数",
                                ));
                            }
                            scan_opts.min_len = n as usize;
                        }
                    }
                    if let Ok(v) = opts.get::<_, Value<'js>>("maxLen") {
                        if !v.is_undefined() && !v.is_null() {
                            let n = v.as_number().ok_or_else(|| {
                                throw_err(&ctx, "scanStrings 参数 maxLen 必须为 2..=4096 的整数")
                            })?;
                            if !n.is_finite() || n.fract() != 0.0 || !(2.0..=4096.0).contains(&n) {
                                return Err(throw_err(
                                    &ctx,
                                    "scanStrings 参数 maxLen 必须为 2..=4096 的整数",
                                ));
                            }
                            scan_opts.max_len = n as usize;
                        }
                    }
                    if let Ok(v) = opts.get::<_, f64>("minSeq") {
                        if v.is_finite() && v >= 0.0 {
                            scan_opts.min_seq = Some((v as u64).min(u32::MAX as u64) as u32);
                        }
                    }
                    if let Ok(v) = opts.get::<_, f64>("maxSeq") {
                        if v.is_finite() && v >= 0.0 {
                            scan_opts.max_seq = Some((v as u64).min(u32::MAX as u64) as u32);
                        }
                    }
                    let only_writes = opts.get::<_, bool>("onlyWrites").unwrap_or(false);
                    let only_reads = opts.get::<_, bool>("onlyReads").unwrap_or(false);
                    if only_writes && only_reads {
                        return Err(throw_err(
                            &ctx,
                            "scanStrings 参数 onlyWrites 与 onlyReads 互斥，请只提供其中一个",
                        ));
                    }
                    if only_writes {
                        scan_opts.include_reads = false;
                    }
                    if only_reads {
                        scan_opts.include_writes = false;
                    }
                    if let Ok(v) = opts.get::<_, bool>("includeHle") {
                        scan_opts.include_hle = v;
                    }
                    if let Ok(v) = opts.get::<_, bool>("utf16") {
                        scan_opts.include_utf16 = v;
                    }
                    if let Ok(v) = opts.get::<_, bool>("finalOnly") {
                        scan_opts.final_only = v;
                    }
                    if let Ok(v) = opts.get::<_, bool>("dedupAddr") {
                        scan_opts.dedup_addr = v;
                    }
                    if let Ok(s) = opts.get::<_, String>("filter") {
                        if !s.trim().is_empty() {
                            scan_opts.filter = Some(s);
                        }
                    }
                    if let Ok(s) = opts.get::<_, String>("sort") {
                        scan_opts.sort_by = match s.as_str() {
                            "seq" | "first" => crate::tracer::StringSortBy::FirstSeq,
                            "hits" | "count" => crate::tracer::StringSortBy::Hits,
                            "len" | "length" => crate::tracer::StringSortBy::Length,
                            other => {
                                return Err(throw_err(
                                    &ctx,
                                    format!(
                                        "scanStrings 无效 sort 值: {other}（支持 seq|hits|len）"
                                    ),
                                ));
                            }
                        };
                    }
                    if let Ok(v) = opts.get::<_, Value<'js>>("limit") {
                        if !v.is_undefined() && !v.is_null() {
                            let n = v.as_number().ok_or_else(|| {
                                throw_err(&ctx, "scanStrings 参数 limit 必须为 >= 1 的整数")
                            })?;
                            if !n.is_finite() || n.fract() != 0.0 || n < 1.0 {
                                return Err(throw_err(
                                    &ctx,
                                    "scanStrings 参数 limit 必须为 >= 1 的整数",
                                ));
                            }
                            scan_opts.limit = (n as usize).clamp(1, 5000);
                        }
                    }
                    let base = opts
                        .get::<_, Value<'js>>("base")
                        .ok()
                        .filter(|v| !v.is_undefined() && !v.is_null())
                        .map(|v| js_addr_to_u64_strict(&ctx, &v))
                        .transpose()?
                        .unwrap_or(0);
                    let mut elf_sources = Vec::new();
                    if let Ok(v) = opts.get::<_, Value<'js>>("elfPaths") {
                        if !v.is_undefined() && !v.is_null() {
                            let arr = v.into_array().ok_or_else(|| {
                                throw_err(&ctx, "scanStrings 参数 elfPaths 必须为字符串数组")
                            })?;
                            for item in arr.iter::<String>() {
                                let spec = item.map_err(|_| {
                                    throw_err(&ctx, "scanStrings elfPaths 元素必须为字符串")
                                })?;
                                let src = crate::tracer::parse_elf_source_spec(&spec)
                                    .map_err(|e| throw_err(&ctx, e))?;
                                elf_sources.push(src);
                            }
                        }
                    }

                    let h = host.try_borrow().map_err(|_| throw_err(&ctx, "不可重入"))?;
                    let reader = h
                        .trace_readers
                        .get(trace_id)
                        .and_then(|o| o.as_ref())
                        .ok_or_else(|| throw_err(&ctx, format!("无效的 traceId: {trace_id}")))?;
                    let mut resolver = crate::tracer::SymbolResolver::from_reader(reader, base);
                    for src in &elf_sources {
                        resolver
                            .load_elf(&src.path, src.base_override)
                            .map_err(|e| throw_err(&ctx, format!("加载 ELF 符号失败: {e}")))?;
                    }
                    let hits = reader.scan_strings(&scan_opts);
                    let arr = Array::new(ctx.clone())?;
                    for (i, hit) in hits.into_iter().enumerate() {
                        let o = Object::new(ctx.clone())?;
                        o.set("value", hit.value)?;
                        o.set("encoding", hit.encoding)?;
                        o.set("byteLen", hit.byte_len as f64)?;
                        o.set("addr", hit.addr as f64)?;
                        o.set("addr64", BigInt::from_u64(ctx.clone(), hit.addr)?)?;
                        o.set("addrHex", format!("0x{:016x}", hit.addr))?;
                        o.set("firstSeq", hit.first_seq as f64)?;
                        o.set("lastSeq", hit.last_seq as f64)?;
                        o.set("firstPcHex", format!("0x{:016x}", hit.first_pc))?;
                        o.set("lastPcHex", format!("0x{:016x}", hit.last_pc))?;
                        if let Some(loc) = resolver
                            .resolve_addr(hit.first_pc)
                            .map(|r| r.format_short())
                        {
                            o.set("location", loc)?;
                        } else {
                            o.set("location", Value::new_null(ctx.clone()))?;
                        }
                        if let Some(sym) = resolver.resolve_symbol(hit.first_pc) {
                            o.set("symbol", sym)?;
                        } else {
                            o.set("symbol", Value::new_null(ctx.clone()))?;
                        }
                        o.set("source", hit.source)?;
                        o.set("hitCount", hit.hit_count as f64)?;
                        arr.set(i, o)?;
                    }
                    Ok(arr)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "traceIdentifyFunctions",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, trace_id: usize, opts: Object<'js>| -> rquickjs::Result<Object<'js>> {
                    let mut fopts = crate::tracer::FuncIdentifyOptions::default();
                    if let Ok(v) = opts.get::<_, Value<'js>>("base") {
                        if !v.is_undefined() && !v.is_null() {
                            fopts.base_addr = js_addr_to_u64_strict(&ctx, &v)?;
                        }
                    }
                    if let Ok(v) = opts.get::<_, Value<'js>>("elfPaths") {
                        if !v.is_undefined() && !v.is_null() {
                            let arr = v.into_array().ok_or_else(|| {
                                throw_err(&ctx, "identifyFunctions 参数 elfPaths 必须为字符串数组")
                            })?;
                            for item in arr.iter::<String>() {
                                let spec = item.map_err(|_| {
                                    throw_err(&ctx, "identifyFunctions elfPaths 元素必须为字符串")
                                })?;
                                let src = crate::tracer::parse_elf_source_spec(&spec)
                                    .map_err(|e| throw_err(&ctx, e))?;
                                fopts.elf_sources.push(src);
                            }
                        }
                    }
                    if let Ok(v) = opts.get::<_, f64>("minSeq") {
                        if v.is_finite() && v >= 0.0 {
                            fopts.min_seq = Some((v as u64).min(u32::MAX as u64) as u32);
                        }
                    }
                    if let Ok(v) = opts.get::<_, f64>("maxSeq") {
                        if v.is_finite() && v >= 0.0 {
                            fopts.max_seq = Some((v as u64).min(u32::MAX as u64) as u32);
                        }
                    }
                    if let Ok(v) = opts.get::<_, Value<'js>>("minCalls") {
                        if !v.is_undefined() && !v.is_null() {
                            let n = v.as_number().ok_or_else(|| {
                                throw_err(&ctx, "identifyFunctions 参数 minCalls 必须为 >= 1 的整数")
                            })?;
                            if !n.is_finite() || n.fract() != 0.0 || n < 1.0 {
                                return Err(throw_err(
                                    &ctx,
                                    "identifyFunctions 参数 minCalls 必须为 >= 1 的整数",
                                ));
                            }
                            fopts.min_calls = n as usize;
                        }
                    }
                    if let Ok(v) = opts.get::<_, Value<'js>>("minInsns") {
                        if !v.is_undefined() && !v.is_null() {
                            let n = v.as_number().ok_or_else(|| {
                                throw_err(&ctx, "identifyFunctions 参数 minInsns 必须为 >= 0 的整数")
                            })?;
                            if !n.is_finite() || n.fract() != 0.0 || n < 0.0 {
                                return Err(throw_err(
                                    &ctx,
                                    "identifyFunctions 参数 minInsns 必须为 >= 0 的整数",
                                ));
                            }
                            fopts.min_insns = n as usize;
                        }
                    }
                    if let Ok(s) = opts.get::<_, String>("sort") {
                        fopts.sort_by = match s.as_str() {
                            "insns" | "hot" => crate::tracer::FuncSortBy::TotalInsns,
                            "calls" | "count" => crate::tracer::FuncSortBy::Calls,
                            "seq" | "first" => crate::tracer::FuncSortBy::FirstSeq,
                            "addr" | "pc" => crate::tracer::FuncSortBy::Addr,
                            other => {
                                return Err(throw_err(
                                    &ctx,
                                    format!(
                                        "identifyFunctions 无效 sort 值: {other}（支持 insns|calls|seq|addr）"
                                    ),
                                ));
                            }
                        };
                    }
                    if let Ok(v) = opts.get::<_, Value<'js>>("limit") {
                        if !v.is_undefined() && !v.is_null() {
                            let n = v.as_number().ok_or_else(|| {
                                throw_err(&ctx, "identifyFunctions 参数 limit 必须为 >= 1 的整数")
                            })?;
                            if !n.is_finite() || n.fract() != 0.0 || n < 1.0 {
                                return Err(throw_err(
                                    &ctx,
                                    "identifyFunctions 参数 limit 必须为 >= 1 的整数",
                                ));
                            }
                            fopts.limit = (n as usize).clamp(1, 2000);
                        }
                    }

                    let h = host.try_borrow().map_err(|_| throw_err(&ctx, "不可重入"))?;
                    let reader = h
                        .trace_readers
                        .get(trace_id)
                        .and_then(|o| o.as_ref())
                        .ok_or_else(|| throw_err(&ctx, format!("无效的 traceId: {trace_id}")))?;
                    let (report, resolver) = reader
                        .identify_functions(&fopts)
                        .map_err(|e| throw_err(&ctx, format!("函数识别失败: {e}")))?;

                    let out = Object::new(ctx.clone())?;
                    out.set("scannedInsns", report.scanned_insns as f64)?;
                    out.set("loadedElfSymbols", report.loaded_elf_symbols as f64)?;
                    out.set("totalIdentified", report.total_identified as f64)?;
                    out.set("summary", report.format_summary(&resolver))?;

                    let fn_arr = Array::new(ctx.clone())?;
                    for (i, f) in report.functions.iter().enumerate() {
                        let o = Object::new(ctx.clone())?;
                        o.set("entryPc64", BigInt::from_u64(ctx.clone(), f.entry_pc)?)?;
                        o.set("entryPcHex", format!("0x{:016x}", f.entry_pc))?;
                        if let Some(ref m) = f.module_name {
                            o.set("module", m.as_str())?;
                        } else {
                            o.set("module", Value::new_null(ctx.clone()))?;
                        }
                        if let Some(off) = f.module_offset {
                            o.set("offsetHex", format!("0x{off:x}"))?;
                        } else {
                            o.set("offsetHex", Value::new_null(ctx.clone()))?;
                        }
                        if let Some(ref s) = f.symbol_name {
                            o.set("symbol", s.as_str())?;
                        } else {
                            o.set("symbol", Value::new_null(ctx.clone()))?;
                        }
                        o.set("source", f.source)?;
                        o.set("hasPrologue", f.has_prologue)?;
                        o.set("callCount", f.call_count as f64)?;
                        o.set("totalInsns", f.total_insns as f64)?;
                        o.set("minInsns", f.min_insns as f64)?;
                        o.set("maxInsns", f.max_insns as f64)?;
                        o.set("firstIdx", f.first_idx as f64)?;
                        o.set("lastIdx", f.last_idx as f64)?;
                        let tags = Array::new(ctx.clone())?;
                        for (ti, &tag) in f.crypto_tags.iter().enumerate() {
                            tags.set(ti, tag)?;
                        }
                        o.set("cryptoTags", tags)?;
                        fn_arr.set(i, o)?;
                    }
                    out.set("functions", fn_arr)?;

                    let ext_arr = Array::new(ctx.clone())?;
                    for (i, e) in report.external_calls.iter().enumerate() {
                        let o = Object::new(ctx.clone())?;
                        o.set("name", e.name.as_str())?;
                        o.set("kind", e.kind)?;
                        o.set("callCount", e.call_count as f64)?;
                        o.set("firstIdx", e.first_idx as f64)?;
                        ext_arr.set(i, o)?;
                    }
                    out.set("externalCalls", ext_arr)?;
                    Ok(out)
                },
            )?,
        )?;
    }

    // traceDump(traceId, opts) -> { totalRecords, totalExtRecords, missingExtWarning, returned, lines, simdDeltas?, nzcv? }
    {
        let host = Rc::clone(host);
        native.set(
            "traceDump",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      trace_id: usize,
                      opts: Object<'js>|
                      -> rquickjs::Result<Object<'js>> {
                    let skip = opt_nonneg_usize(&ctx, &opts, "skip", 0)?;
                    let limit = opt_nonneg_usize(&ctx, &opts, "limit", 50)?;
                    let mut base_addr = opt_addr_u64(&ctx, &opts, "base")?;
                    let show_opcode = opt_bool_strict(&ctx, &opts, "showOpcode", false)?;

                    let h = host.try_borrow().map_err(|_| throw_err(&ctx, "不可重入"))?;
                    let reader = h
                        .trace_readers
                        .get(trace_id)
                        .and_then(|o| o.as_ref())
                        .ok_or_else(|| {
                            throw_err(&ctx, format!("无效或已关闭的 traceId: {trace_id}"))
                        })?;
                    if base_addr == 0 {
                        base_addr = reader.archive_base_addr().unwrap_or(0);
                    }
                    let fmt_rel = |pc: u64| -> String {
                        reader
                            .format_addr_tag(pc, base_addr)
                            .map(|t| format!(" [{t}]"))
                            .unwrap_or_default()
                    };

                    let mut lines = Vec::new();
                    let mut simd_entries: Vec<(usize, u8, u128)> = Vec::new();
                    let mut nzcv_entries: Vec<(usize, u32)> = Vec::new();
                    let end = reader.len().min(skip.saturating_add(limit));
                    for idx in skip..end {
                        if let Some(rec) = reader.get(idx) {
                            let pc = rec.pc;
                            let op = rec.opcode;
                            let deltas = reader.reg_deltas_for(idx);
                            let primary = deltas.first().copied();
                            lines.push(format!(
                                "#{idx:06}{} {}",
                                fmt_rel(pc),
                                decode_instruction_with_options(pc, op, primary, show_opcode)
                            ));
                            for &(reg_id, reg_val) in deltas.iter().skip(1) {
                                let name = if reg_id == 31 {
                                    "SP".to_string()
                                } else {
                                    format!("X{reg_id}")
                                };
                                let hint = format_ascii_hint(reg_val, 8).unwrap_or_default();
                                lines.push(format!("    [REG] {name} <- 0x{reg_val:016x}{hint}"));
                            }
                            if reader.has_ext() {
                                for (reg_id, val) in reader.simd_deltas_for(&rec) {
                                    simd_entries.push((idx, reg_id, val));
                                }
                                if let Some(nzcv) = reader.nzcv_delta_for(&rec) {
                                    nzcv_entries.push((idx, nzcv));
                                }
                                for line in reader.mem_and_hle_lines_for(idx) {
                                    lines.push(line);
                                }
                            }
                        }
                    }

                    let out = trace_lines_result_to_js(&ctx, reader, lines)?;
                    if !simd_entries.is_empty() {
                        let arr = Array::new(ctx.clone())?;
                        for (i, (idx, reg_id, val)) in simd_entries.into_iter().enumerate() {
                            let hi = (val >> 64) as u64;
                            let lo = val as u64;
                            let o = Object::new(ctx.clone())?;
                            o.set("idx", idx as f64)?;
                            o.set("reg", format!("q{reg_id}"))?;
                            o.set("regId", reg_id as f64)?;
                            o.set("valueHex", format!("0x{hi:016x}_{lo:016x}"))?;
                            arr.set(i, o)?;
                        }
                        out.set("simdDeltas", arr)?;
                    }
                    if !nzcv_entries.is_empty() {
                        let arr = Array::new(ctx.clone())?;
                        for (i, (idx, nzcv)) in nzcv_entries.into_iter().enumerate() {
                            let n = if (nzcv & (1 << 31)) != 0 { 'N' } else { '-' };
                            let z = if (nzcv & (1 << 30)) != 0 { 'Z' } else { '-' };
                            let c = if (nzcv & (1 << 29)) != 0 { 'C' } else { '-' };
                            let v = if (nzcv & (1 << 28)) != 0 { 'V' } else { '-' };
                            let o = Object::new(ctx.clone())?;
                            o.set("idx", idx as f64)?;
                            o.set("nzcv", nzcv as f64)?;
                            o.set("nzcvHex", format!("0x{nzcv:08x}"))?;
                            o.set("flags", format!("{n}{z}{c}{v}"))?;
                            arr.set(i, o)?;
                        }
                        out.set("nzcv", arr)?;
                    }
                    Ok(out)
                },
            )?,
        )?;
    }

    // traceSearchVal(traceId, value, opts) -> { totalRecords, totalExtRecords, missingExtWarning, returned, lines }
    {
        let host = Rc::clone(host);
        native.set(
            "traceSearchVal",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      trace_id: usize,
                      value: Value<'js>,
                      opts: Object<'js>|
                      -> rquickjs::Result<Object<'js>> {
                    let target = js_addr_to_u64_strict(&ctx, &value)?;
                    let skip = opt_nonneg_usize(&ctx, &opts, "skip", 0)?;
                    let limit = opt_nonneg_usize(&ctx, &opts, "limit", 50)?;
                    let mut base_addr = opt_addr_u64(&ctx, &opts, "base")?;
                    let show_opcode = opt_bool_strict(&ctx, &opts, "showOpcode", false)?;

                    let h = host.try_borrow().map_err(|_| throw_err(&ctx, "不可重入"))?;
                    let reader = h
                        .trace_readers
                        .get(trace_id)
                        .and_then(|o| o.as_ref())
                        .ok_or_else(|| {
                            throw_err(&ctx, format!("无效或已关闭的 traceId: {trace_id}"))
                        })?;
                    if base_addr == 0 {
                        base_addr = reader.archive_base_addr().unwrap_or(0);
                    }
                    let fmt_rel = |pc: u64| -> String {
                        reader
                            .format_addr_tag(pc, base_addr)
                            .map(|t| format!(" [{t}]"))
                            .unwrap_or_default()
                    };

                    let mut lines = Vec::new();
                    for (idx, rec, reg_id) in reader
                        .search_value_attributed(target)
                        .into_iter()
                        .skip(skip)
                        .take(limit)
                    {
                        let pc = rec.pc;
                        let op = rec.opcode;
                        lines.push(format!(
                            "#{idx:06}{} {}",
                            fmt_rel(pc),
                            decode_instruction_with_options(
                                pc,
                                op,
                                Some((reg_id, target)),
                                show_opcode
                            )
                        ));
                    }

                    trace_lines_result_to_js(&ctx, reader, lines)
                },
            )?,
        )?;
    }

    // traceSearchAscii(traceId, ascii, opts) -> { totalRecords, totalExtRecords, missingExtWarning, returned, lines, hits }
    {
        let host = Rc::clone(host);
        native.set(
            "traceSearchAscii",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      trace_id: usize,
                      ascii: String,
                      opts: Object<'js>|
                      -> rquickjs::Result<Object<'js>> {
                    let skip = opt_nonneg_usize(&ctx, &opts, "skip", 0)?;
                    let limit = opt_nonneg_usize(&ctx, &opts, "limit", 50)?;
                    let mut base_addr = opt_addr_u64(&ctx, &opts, "base")?;

                    let h = host.try_borrow().map_err(|_| throw_err(&ctx, "不可重入"))?;
                    let reader = h
                        .trace_readers
                        .get(trace_id)
                        .and_then(|o| o.as_ref())
                        .ok_or_else(|| {
                            throw_err(&ctx, format!("无效或已关闭的 traceId: {trace_id}"))
                        })?;
                    if base_addr == 0 {
                        base_addr = reader.archive_base_addr().unwrap_or(0);
                    }
                    let fmt_rel = |pc: u64| -> String {
                        reader
                            .format_addr_tag(pc, base_addr)
                            .map(|t| format!(" [{t}]"))
                            .unwrap_or_default()
                    };

                    let mut lines = Vec::new();
                    let mut hits = Vec::new();
                    if limit > 0 {
                        let cap = skip.saturating_add(limit);
                        for hit in reader
                            .search_mem_bytes_bounded(ascii.as_bytes(), None, None, cap)
                            .into_iter()
                            .skip(skip)
                            .take(limit)
                        {
                            lines.push(format!(
                                "seq={} pc=0x{:016x}{} [MEM W] addr=0x{:016x} len={} (\"{ascii}\")",
                                hit.seq_low32,
                                hit.pc,
                                fmt_rel(hit.pc),
                                hit.addr,
                                hit.matched_len
                            ));
                            hits.push(hit);
                        }
                    }

                    trace_mem_hits_to_js(&ctx, reader, base_addr, lines, hits)
                },
            )?,
        )?;
    }

    // traceSearchBytes(traceId, pattern, opts) -> { totalRecords, totalExtRecords, missingExtWarning, returned, lines, hits }
    {
        let host = Rc::clone(host);
        native.set(
            "traceSearchBytes",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      trace_id: usize,
                      pattern: Value<'js>,
                      opts: Object<'js>|
                      -> rquickjs::Result<Object<'js>> {
                    let pat = js_bytes_or_hex_to_vec(&ctx, &pattern, "trace.searchBytes")?;
                    let skip = opt_nonneg_usize(&ctx, &opts, "skip", 0)?;
                    let limit = opt_nonneg_usize(&ctx, &opts, "limit", 50)?;
                    let mut base_addr = opt_addr_u64(&ctx, &opts, "base")?;

                    let h = host.try_borrow().map_err(|_| throw_err(&ctx, "不可重入"))?;
                    let reader = h
                        .trace_readers
                        .get(trace_id)
                        .and_then(|o| o.as_ref())
                        .ok_or_else(|| {
                            throw_err(&ctx, format!("无效或已关闭的 traceId: {trace_id}"))
                        })?;
                    if base_addr == 0 {
                        base_addr = reader.archive_base_addr().unwrap_or(0);
                    }
                    let fmt_rel = |pc: u64| -> String {
                        reader
                            .format_addr_tag(pc, base_addr)
                            .map(|t| format!(" [{t}]"))
                            .unwrap_or_default()
                    };

                    let mut lines = Vec::new();
                    let mut hits = Vec::new();
                    if limit > 0 {
                        let cap = skip.saturating_add(limit);
                        for hit in reader
                            .search_mem_bytes_bounded(&pat, None, None, cap)
                            .into_iter()
                            .skip(skip)
                            .take(limit)
                        {
                            lines.push(format!(
                                "seq={} pc=0x{:016x}{} [MEM W] addr=0x{:016x} len={}",
                                hit.seq_low32,
                                hit.pc,
                                fmt_rel(hit.pc),
                                hit.addr,
                                hit.matched_len
                            ));
                            hits.push(hit);
                        }
                    }

                    trace_mem_hits_to_js(&ctx, reader, base_addr, lines, hits)
                },
            )?,
        )?;
    }

    // traceCalltree(traceId, opts) -> { totalRecords, totalNodes, returned, nodes }
    {
        let host = Rc::clone(host);
        native.set(
            "traceCalltree",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      trace_id: usize,
                      opts: Object<'js>|
                      -> rquickjs::Result<Object<'js>> {
                    let mut base_addr = opt_addr_u64(&ctx, &opts, "base")?;
                    let max_depth = opt_nonneg_usize(&ctx, &opts, "maxDepth", 4)?;
                    let min_insns = opt_nonneg_usize(&ctx, &opts, "minInsns", 1000)?;
                    let limit = opt_nonneg_usize(&ctx, &opts, "limit", 200)?;

                    let h = host.try_borrow().map_err(|_| throw_err(&ctx, "不可重入"))?;
                    let reader = h
                        .trace_readers
                        .get(trace_id)
                        .and_then(|o| o.as_ref())
                        .ok_or_else(|| {
                            throw_err(&ctx, format!("无效或已关闭的 traceId: {trace_id}"))
                        })?;
                    if base_addr == 0 {
                        base_addr = reader.archive_base_addr().unwrap_or(0);
                    }

                    let total = reader.len().max(1);
                    let all_nodes = reader.build_calltree();
                    let total_nodes = all_nodes.len();
                    let nodes_arr = Array::new(ctx.clone())?;
                    let mut returned = 0usize;
                    for n in all_nodes
                        .iter()
                        .filter(|n| {
                            n.depth <= max_depth && (n.depth == 0 || n.insn_count() >= min_insns)
                        })
                        .take(limit)
                    {
                        let cnt = n.insn_count();
                        let pct = ((cnt as f64) * 1000.0 / (total as f64)).round() / 10.0;
                        let target_off = (base_addr != 0 && n.target_pc >= base_addr)
                            .then(|| format!("+0x{:x}", n.target_pc - base_addr));
                        let caller_off = (base_addr != 0 && n.caller_pc >= base_addr)
                            .then(|| format!("+0x{:x}", n.caller_pc - base_addr));

                        let o = Object::new(ctx.clone())?;
                        o.set("depth", n.depth as f64)?;
                        o.set("startIdx", n.start_idx as f64)?;
                        o.set("endIdx", n.end_idx as f64)?;
                        o.set("insnCount", cnt as f64)?;
                        o.set("percent", pct)?;
                        o.set("targetPc", n.target_pc as f64)?;
                        o.set("targetHex", format!("0x{:016x}", n.target_pc))?;
                        if let Some(off) = target_off {
                            o.set("targetOffset", off)?;
                        } else {
                            o.set("targetOffset", Value::new_null(ctx.clone()))?;
                        }
                        o.set("callerPc", n.caller_pc as f64)?;
                        o.set("callerHex", format!("0x{:016x}", n.caller_pc))?;
                        if let Some(off) = caller_off {
                            o.set("callerOffset", off)?;
                        } else {
                            o.set("callerOffset", Value::new_null(ctx.clone()))?;
                        }
                        nodes_arr.set(returned, o)?;
                        returned += 1;
                    }

                    let out = Object::new(ctx.clone())?;
                    out.set("totalRecords", reader.len() as f64)?;
                    out.set("totalNodes", total_nodes as f64)?;
                    out.set("returned", returned as f64)?;
                    out.set("nodes", nodes_arr)?;
                    Ok(out)
                },
            )?,
        )?;
    }

    // traceCryptoScan(traceId, opts) -> { totalRecords, totalExtRecords, missingExtWarning, hitGroupCount, groups }
    {
        let host = Rc::clone(host);
        native.set(
            "traceCryptoScan",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      trace_id: usize,
                      opts: Object<'js>|
                      -> rquickjs::Result<Object<'js>> {
                    let mut base_addr = opt_addr_u64(&ctx, &opts, "base")?;

                    let h = host.try_borrow().map_err(|_| throw_err(&ctx, "不可重入"))?;
                    let reader = h
                        .trace_readers
                        .get(trace_id)
                        .and_then(|o| o.as_ref())
                        .ok_or_else(|| {
                            throw_err(&ctx, format!("无效或已关闭的 traceId: {trace_id}"))
                        })?;
                    if base_addr == 0 {
                        base_addr = reader.archive_base_addr().unwrap_or(0);
                    }

                    let scanned = reader.scan_crypto();
                    let hit_group_count = scanned.len();
                    let groups_arr = Array::new(ctx.clone())?;
                    for (i, g) in scanned.into_iter().enumerate() {
                        let first_off = (base_addr != 0 && g.first_pc >= base_addr)
                            .then(|| format!("+0x{:x}", g.first_pc - base_addr));
                        let o = Object::new(ctx.clone())?;
                        o.set("algorithm", g.algorithm)?;
                        o.set("startIdx", g.start_idx as f64)?;
                        o.set("endIdx", g.end_idx as f64)?;
                        o.set("firstPc", g.first_pc as f64)?;
                        o.set("firstPcHex", format!("0x{:016x}", g.first_pc))?;
                        if let Some(off) = first_off {
                            o.set("firstPcOffset", off)?;
                        } else {
                            o.set("firstPcOffset", Value::new_null(ctx.clone()))?;
                        }
                        o.set("hitCount", g.hit_count as f64)?;

                        let consts_arr = Array::new(ctx.clone())?;
                        for (ci, c) in g.distinct_constants.iter().enumerate() {
                            consts_arr.set(ci, format!("0x{c:08x}"))?;
                        }
                        o.set("distinctConstants", consts_arr)?;

                        let in_arr = Array::new(ctx.clone())?;
                        for (ai, (a, l)) in g.input_addrs.iter().enumerate() {
                            let ao = Object::new(ctx.clone())?;
                            ao.set("addrHex", format!("0x{a:016x}"))?;
                            ao.set("len", *l as f64)?;
                            in_arr.set(ai, ao)?;
                        }
                        o.set("inputAddrs", in_arr)?;

                        let out_arr = Array::new(ctx.clone())?;
                        for (ai, (a, l)) in g.output_addrs.iter().enumerate() {
                            let ao = Object::new(ctx.clone())?;
                            ao.set("addrHex", format!("0x{a:016x}"))?;
                            ao.set("len", *l as f64)?;
                            out_arr.set(ai, ao)?;
                        }
                        o.set("outputAddrs", out_arr)?;

                        groups_arr.set(i, o)?;
                    }

                    let out = Object::new(ctx.clone())?;
                    out.set("totalRecords", reader.len() as f64)?;
                    out.set("totalExtRecords", reader.ext_len() as f64)?;
                    out.set("missingExtWarning", reader.missing_ext_warning())?;
                    out.set("hitGroupCount", hit_group_count as f64)?;
                    out.set("groups", groups_arr)?;
                    Ok(out)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "traceTaint",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      trace_id: usize,
                      mode: String,
                      opts: Object<'js>|
                      -> rquickjs::Result<Object<'js>> {
                    let reg_val = opts
                        .get::<_, Value<'js>>("reg")
                        .ok()
                        .filter(|v| !v.is_undefined() && !v.is_null());
                    let addr_val = opts
                        .get::<_, Value<'js>>("addr")
                        .ok()
                        .filter(|v| !v.is_undefined() && !v.is_null());
                    if reg_val.is_some() && addr_val.is_some() {
                        return Err(throw_err(
                            &ctx,
                            "taint 的 addr 与 reg 参数互斥，请只提供其中一个",
                        ));
                    }
                    let seed = if let Some(rv) = reg_val {
                        let reg_name = rv
                            .as_string()
                            .and_then(|s| s.to_string().ok())
                            .ok_or_else(|| throw_err(&ctx, "taint 参数 reg 必须为字符串"))?;
                        let slot = crate::tracer::parse_reg_slot(&reg_name).ok_or_else(|| {
                            throw_err(&ctx, format!("无效的寄存器名: {reg_name}"))
                        })?;
                        crate::tracer::TaintSeed::Reg { reg_id: slot }
                    } else if let Some(av) = addr_val {
                        let addr = js_addr_to_u64_strict(&ctx, &av)?;
                        let len = opts
                            .get::<_, f64>("len")
                            .ok()
                            .filter(|l| l.is_finite() && *l >= 1.0)
                            .map(|l| (l as usize).clamp(1, 65536))
                            .unwrap_or(8);
                        crate::tracer::TaintSeed::Mem { addr, len }
                    } else {
                        return Err(throw_err(&ctx, "taint 需要提供 addr 或 reg 参数"));
                    };

                    let anchor_idx: Option<usize> = opts
                        .get::<_, Value<'js>>("atIdx")
                        .ok()
                        .filter(|v| !v.is_undefined() && !v.is_null())
                        .or_else(|| {
                            opts.get::<_, Value<'js>>("startIdx")
                                .ok()
                                .filter(|v| !v.is_undefined() && !v.is_null())
                        })
                        .or_else(|| {
                            opts.get::<_, Value<'js>>("at")
                                .ok()
                                .filter(|v| !v.is_undefined() && !v.is_null())
                        })
                        .map(|v| js_addr_to_u64_strict(&ctx, &v).map(|n| n as usize))
                        .transpose()?;

                    let min_idx: Option<usize> = opts
                        .get::<_, Value<'js>>("fromIdx")
                        .ok()
                        .filter(|v| !v.is_undefined() && !v.is_null())
                        .or_else(|| {
                            opts.get::<_, Value<'js>>("minIdx")
                                .ok()
                                .filter(|v| !v.is_undefined() && !v.is_null())
                        })
                        .map(|v| js_addr_to_u64_strict(&ctx, &v).map(|n| n as usize))
                        .transpose()?;

                    let mut stop_at_pcs: Vec<u64> = Vec::new();
                    if let Ok(pcs_val) = opts.get::<_, Value<'js>>("stopAtPcs") {
                        if !pcs_val.is_undefined() && !pcs_val.is_null() {
                            let arr = pcs_val.as_array().ok_or_else(|| {
                                throw_err(&ctx, "taint 参数 stopAtPcs 必须为地址数组")
                            })?;
                            for idx_i in 0..arr.len() {
                                let v: Value<'js> = arr.get(idx_i)?;
                                stop_at_pcs.push(js_addr_to_u64_strict(&ctx, &v)?);
                            }
                        }
                    }
                    let mut stop_mem_ranges: Vec<(u64, usize)> = Vec::new();
                    if let Ok(sm_val) = opts.get::<_, Value<'js>>("stopMem") {
                        if !sm_val.is_undefined() && !sm_val.is_null() {
                            let arr = sm_val.as_array().ok_or_else(|| {
                                throw_err(&ctx, "taint 参数 stopMem 必须为 { addr, len? } 对象数组")
                            })?;
                            for idx_i in 0..arr.len() {
                                let item: Value<'js> = arr.get(idx_i)?;
                                let obj = item.as_object().ok_or_else(|| {
                                    throw_err(&ctx, "taint 参数 stopMem 数组元素必须为对象")
                                })?;
                                let av: Value<'js> = obj.get("addr")?;
                                let a = js_addr_to_u64_strict(&ctx, &av)?;
                                let l = match obj.get::<_, Value<'js>>("len") {
                                    Ok(lv) if !lv.is_undefined() && !lv.is_null() => {
                                        let n = lv.as_number().ok_or_else(|| {
                                            throw_err(&ctx, "stopMem[].len 必须为正整数")
                                        })?;
                                        let u = require_nonneg_int(&ctx, n, "stopMem[].len")?;
                                        if u == 0 || u > 65536 {
                                            return Err(throw_err(
                                                &ctx,
                                                format!(
                                                    "stopMem[].len 必须在 1..=65536 之间，收到 {u}"
                                                ),
                                            ));
                                        }
                                        u as usize
                                    }
                                    _ => 8,
                                };
                                stop_mem_ranges.push((a, l));
                            }
                        }
                    }

                    let max_insns = opts
                        .get::<_, f64>("maxInsns")
                        .ok()
                        .filter(|v| v.is_finite() && *v >= 0.0)
                        .map(|v| v as usize)
                        .unwrap_or(0);
                    let max_steps = opts
                        .get::<_, f64>("maxSteps")
                        .ok()
                        .filter(|v| v.is_finite() && *v > 0.0)
                        .map(|v| v as usize)
                        .unwrap_or(512);
                    let track_mem_index: bool = opts.get("trackMemIndex").unwrap_or(true);
                    let track_sp: bool = opts.get("trackSp").unwrap_or(false);

                    let taint_opts = crate::tracer::TaintOptions {
                        anchor_idx,
                        min_idx,
                        stop_at_pcs,
                        stop_mem_ranges,
                        max_insns,
                        max_steps,
                        track_mem_index,
                        track_sp,
                    };

                    let h = host.try_borrow().map_err(|_| throw_err(&ctx, "不可重入"))?;
                    let reader = h
                        .trace_readers
                        .get(trace_id)
                        .and_then(Option::as_ref)
                        .ok_or_else(|| throw_err(&ctx, "无效或已关闭的 traceId"))?;

                    let report = match mode.to_ascii_lowercase().as_str() {
                        "forward" | "fwd" => reader.taint_forward(&seed, &taint_opts),
                        "backward" | "bwd" | "slice" => reader.taint_backward(&seed, &taint_opts),
                        other => {
                            return Err(throw_err(
                                &ctx,
                                format!("无效的 taint mode `{other}`（支持 forward / backward）"),
                            ));
                        }
                    };

                    let out = Object::new(ctx.clone())?;
                    out.set("mode", report.mode)?;
                    out.set("seed", report.seed_desc)?;
                    out.set("anchorIdx", report.anchor_idx as f64)?;
                    out.set("stopIdx", report.stop_idx as f64)?;
                    out.set("scannedInsns", report.scanned_insns as f64)?;
                    out.set("totalMatchingSteps", report.total_matching_steps as f64)?;
                    let orig_arr = Array::new(ctx.clone())?;
                    for (i, o_str) in report.origin_annotations.iter().enumerate() {
                        orig_arr.set(i, o_str.as_str())?;
                    }
                    out.set("originAnnotations", orig_arr)?;

                    let steps_arr = Array::new(ctx.clone())?;
                    for (i, s) in report.steps.iter().enumerate() {
                        let o = Object::new(ctx.clone())?;
                        o.set("idx", s.idx as f64)?;
                        o.set("seq", s.seq as f64)?;
                        o.set("pc", s.pc as f64)?;
                        o.set("pcHex", format!("0x{:016x}", s.pc))?;
                        o.set("asm", s.asm.as_str())?;
                        o.set("kind", s.kind)?;
                        let src_arr = Array::new(ctx.clone())?;
                        for (j, src) in s.sources.iter().enumerate() {
                            src_arr.set(j, src.as_str())?;
                        }
                        o.set("sources", src_arr)?;
                        let dst_arr = Array::new(ctx.clone())?;
                        for (j, dst) in s.dests.iter().enumerate() {
                            dst_arr.set(j, dst.as_str())?;
                        }
                        o.set("dests", dst_arr)?;
                        o.set("tagMaskHex", format!("0x{:x}", s.tag_mask))?;
                        if let Some(v) = s.value {
                            o.set("value", v as f64)?;
                            o.set("valueHex", format!("0x{v:x}"))?;
                        }
                        steps_arr.set(i, o)?;
                    }
                    out.set("steps", steps_arr)?;

                    let regs_arr = Array::new(ctx.clone())?;
                    for (i, (name, mask)) in report.tainted_regs.iter().enumerate() {
                        let o = Object::new(ctx.clone())?;
                        o.set("name", name.as_str())?;
                        o.set("tagMaskHex", format!("0x{mask:x}"))?;
                        regs_arr.set(i, o)?;
                    }
                    out.set("taintedRegs", regs_arr)?;

                    let mem_arr = Array::new(ctx.clone())?;
                    for (i, &(addr, len, mask)) in report.tainted_mem_ranges.iter().enumerate() {
                        let o = Object::new(ctx.clone())?;
                        o.set("addr", addr as f64)?;
                        o.set("addrHex", format!("0x{addr:016x}"))?;
                        o.set("len", len as f64)?;
                        o.set("tagMaskHex", format!("0x{mask:x}"))?;
                        mem_arr.set(i, o)?;
                    }
                    out.set("taintedMemRanges", mem_arr)?;
                    Ok(out)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "traceDecompileSlice",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      trace_id: usize,
                      opts: Object<'js>|
                      -> rquickjs::Result<Object<'js>> {
                    let has_reg = match opts.get::<_, Value<'js>>("reg") {
                        Ok(v) if !v.is_undefined() && !v.is_null() => Some(v),
                        _ => None,
                    };
                    let has_addr = match opts.get::<_, Value<'js>>("addr") {
                        Ok(v) if !v.is_undefined() && !v.is_null() => Some(v),
                        _ => None,
                    };
                    if has_reg.is_some() && has_addr.is_some() {
                        return Err(throw_err(
                            &ctx,
                            "decompileSlice 的 reg 与 addr 参数互斥，请只提供其中一个",
                        ));
                    }
                    let seed = if let Some(rv) = has_reg {
                        let reg_name = rv
                            .as_string()
                            .and_then(|s| s.to_string().ok())
                            .ok_or_else(|| throw_err(&ctx, "decompileSlice 参数 reg 必须为字符串"))?;
                        let slot = crate::tracer::parse_reg_slot(&reg_name)
                            .ok_or_else(|| throw_err(&ctx, format!("无效的寄存器名: {reg_name}")))?;
                        crate::tracer::TaintSeed::Reg { reg_id: slot }
                    } else if let Some(av) = has_addr {
                        let addr = js_addr_to_u64_strict(&ctx, &av)?;
                        let len: usize = match opts.get::<_, Value<'js>>("len") {
                            Ok(lv) if !lv.is_undefined() && !lv.is_null() => {
                                let n = lv.as_number().ok_or_else(|| {
                                    throw_err(&ctx, "decompileSlice 参数 len 必须为正整数")
                                })?;
                                let u = require_nonneg_int(&ctx, n, "len")?;
                                if u == 0 || u > 64 {
                                    return Err(throw_err(
                                        &ctx,
                                        format!("decompileSlice 参数 len 必须在 1..=64 之间，收到 {u}"),
                                    ));
                                }
                                u as usize
                            }
                            _ => 4,
                        };
                        crate::tracer::TaintSeed::Mem { addr, len }
                    } else {
                        return Err(throw_err(&ctx, "decompileSlice 需要提供 addr 或 reg 参数"));
                    };

                    let anchor_idx: Option<usize> = opts
                        .get::<_, Value<'js>>("atIdx")
                        .ok()
                        .filter(|v| !v.is_undefined() && !v.is_null())
                        .map(|v| js_addr_to_u64_strict(&ctx, &v).map(|n| n as usize))
                        .transpose()?;
                    let from_idx: Option<usize> = opts
                        .get::<_, Value<'js>>("fromIdx")
                        .ok()
                        .filter(|v| !v.is_undefined() && !v.is_null())
                        .or_else(|| {
                            opts.get::<_, Value<'js>>("minIdx")
                                .ok()
                                .filter(|v| !v.is_undefined() && !v.is_null())
                        })
                        .map(|v| js_addr_to_u64_strict(&ctx, &v).map(|n| n as usize))
                        .transpose()?;
                    let mut stop_at_pcs: Vec<u64> = Vec::new();
                    if let Ok(pcs_val) = opts.get::<_, Value<'js>>("stopAtPcs") {
                        if !pcs_val.is_undefined() && !pcs_val.is_null() {
                            let arr = pcs_val.as_array().ok_or_else(|| {
                                throw_err(&ctx, "taint 参数 stopAtPcs 必须为地址数组")
                            })?;
                            for idx_i in 0..arr.len() {
                                let v: Value<'js> = arr.get(idx_i)?;
                                stop_at_pcs.push(js_addr_to_u64_strict(&ctx, &v)?);
                            }
                        }
                    }
                    let mut stop_mem_ranges: Vec<(u64, usize)> = Vec::new();
                    if let Ok(sm_val) = opts.get::<_, Value<'js>>("stopMem") {
                        if !sm_val.is_undefined() && !sm_val.is_null() {
                            let arr = sm_val.as_array().ok_or_else(|| {
                                throw_err(&ctx, "taint 参数 stopMem 必须为 { addr, len? } 对象数组")
                            })?;
                            for idx_i in 0..arr.len() {
                                let item: Value<'js> = arr.get(idx_i)?;
                                let obj = item.as_object().ok_or_else(|| {
                                    throw_err(&ctx, "taint 参数 stopMem 数组元素必须为对象")
                                })?;
                                let av: Value<'js> = obj.get("addr")?;
                                let a = js_addr_to_u64_strict(&ctx, &av)?;
                                let l = match obj.get::<_, Value<'js>>("len") {
                                    Ok(lv) if !lv.is_undefined() && !lv.is_null() => {
                                        let n = lv.as_number().ok_or_else(|| {
                                            throw_err(&ctx, "stopMem[].len 必须为正整数")
                                        })?;
                                        let u = require_nonneg_int(&ctx, n, "stopMem[].len")?;
                                        if u == 0 || u > 65536 {
                                            return Err(throw_err(
                                                &ctx,
                                                format!("stopMem[].len 必须在 1..=65536 之间，收到 {u}"),
                                            ));
                                        }
                                        u as usize
                                    }
                                    _ => 8,
                                };
                                stop_mem_ranges.push((a, l));
                            }
                        }
                    }
                    let fold_rodata: bool = opts.get("foldRodata").unwrap_or(false);
                    let max_insns: usize = opts
                        .get::<_, f64>("maxInsns")
                        .ok()
                        .filter(|v| v.is_finite() && *v >= 0.0)
                        .map(|v| v as usize)
                        .unwrap_or(0);
                    let max_steps: usize = opts
                        .get::<_, f64>("maxSteps")
                        .ok()
                        .filter(|v| v.is_finite() && *v >= 1.0)
                        .map(|v| v as usize)
                        .unwrap_or(4096);
                    let track_mem_index: bool = opts.get("trackMemIndex").unwrap_or(true);
                    let track_sp: bool = opts.get("trackSp").unwrap_or(false);
                    let simplify: bool = opts.get("simplify").unwrap_or(true);
                    let emit_smt2: bool = opts.get("emitSmt2").unwrap_or(false);
                    let function_name: String = opts
                        .get::<_, String>("functionName")
                        .ok()
                        .filter(|s| !s.trim().is_empty())
                        .unwrap_or_else(|| "decompiled_slice".to_string());

                    let mut initial_regs = std::collections::HashMap::new();
                    if let Ok(ir_val) = opts.get::<_, Value<'js>>("initialRegs") {
                        if let Some(ir_obj) = ir_val.as_object() {
                            for (k, v) in ir_obj.props::<String, Value<'js>>().flatten() {
                                if let Some(slot) = crate::tracer::parse_reg_slot(&k) {
                                    let val = js_addr_to_u64_strict(&ctx, &v)?;
                                    initial_regs.insert(slot, val);
                                }
                            }
                        }
                    }

                    let explicit_base: Option<u64> =
                        if let Ok(bv) = opts.get::<_, Value<'js>>("base") {
                            if !bv.is_undefined() && !bv.is_null() {
                                Some(js_addr_to_u64_strict(&ctx, &bv)?)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                    let mut elf_specs: Vec<String> = Vec::new();
                    if let Ok(ev) = opts.get::<_, Value<'js>>("elf") {
                        if !ev.is_undefined() && !ev.is_null() {
                            if let Some(s) = ev.as_string().and_then(|s| s.to_string().ok()) {
                                if !s.trim().is_empty() {
                                    elf_specs.push(s);
                                }
                            } else if let Some(arr) = ev.as_array() {
                                for item in arr.iter::<String>() {
                                    let s = item.map_err(|_| {
                                        throw_err(&ctx, "taintToC elf 数组元素必须为字符串")
                                    })?;
                                    if !s.trim().is_empty() {
                                        elf_specs.push(s);
                                    }
                                }
                            } else {
                                return Err(throw_err(
                                    &ctx,
                                    "taintToC 参数 elf 必须为字符串或字符串数组",
                                ));
                            }
                        }
                    }

                    let mut decomp_opts = crate::tracer::DecompileOptions {
                        anchor_idx,
                        from_idx,
                        stop_at_pcs,
                        stop_mem_ranges,
                        fold_rodata,
                        max_insns,
                        max_steps,
                        track_mem_index,
                        track_sp,
                        function_name,
                        simplify,
                        emit_smt2,
                        initial_regs,
                        rodata_segments: Vec::new(),
                    };

                    let h = host.try_borrow().map_err(|_| throw_err(&ctx, "不可重入"))?;
                    let reader = h
                        .trace_readers
                        .get(trace_id)
                        .and_then(Option::as_ref)
                        .ok_or_else(|| throw_err(&ctx, "无效或已关闭的 traceId"))?;
                    for spec in &elf_specs {
                        let parsed = crate::tracer::parse_elf_source_spec(spec)
                            .map_err(|e| throw_err(&ctx, e))?;
                        let base = crate::tracer::resolve_elf_rodata_base(
                            &parsed.path,
                            parsed.base_override,
                            explicit_base,
                            reader,
                        )
                        .ok_or_else(|| {
                            throw_err(
                                &ctx,
                                format!(
                                    "taintToC 无法确定 elf `{}` 的运行时基址，请附加 @0x<base> 或传入 base",
                                    parsed.path.display()
                                ),
                            )
                        })?;
                        let segs = crate::tracer::load_elf_rodata_segments(&parsed.path, base)
                            .map_err(|e| throw_err(&ctx, format!("读取 ELF 只读段失败: {e}")))?;
                        decomp_opts.rodata_segments.extend(segs);
                    }
                    let report = reader.decompile_slice(&seed, &decomp_opts);

                    let out = Object::new(ctx.clone())?;
                    out.set("seed", report.seed_desc)?;
                    out.set("anchorIdx", report.anchor_idx as f64)?;
                    out.set("stopIdx", report.stop_idx as f64)?;
                    out.set("scannedInsns", report.scanned_insns as f64)?;
                    let orig_arr = Array::new(ctx.clone())?;
                    for (i, o_str) in report.origin_annotations.iter().enumerate() {
                        orig_arr.set(i, o_str.as_str())?;
                    }
                    out.set("originAnnotations", orig_arr)?;
                    out.set("sliceInsns", report.slice_insns as f64)?;
                    out.set("rawNodes", report.raw_nodes as f64)?;
                    out.set("simplifiedNodes", report.simplified_nodes as f64)?;
                    out.set("outputLen", report.output_len as f64)?;
                    if let Some(exp) = report.expected_output {
                        out.set("expectedOutputHex", format!("0x{exp:x}"))?;
                    }
                    if let Some(ev) = report.evaluated_output {
                        out.set("evaluatedOutputHex", format!("0x{ev:x}"))?;
                    }
                    if let Some(ref exp_b) = report.expected_output_bytes_hex {
                        out.set("expectedOutputBytesHex", exp_b.as_str())?;
                    }
                    if let Some(ref ev_b) = report.evaluated_output_bytes_hex {
                        out.set("evaluatedOutputBytesHex", ev_b.as_str())?;
                    }
                    if let Some(v) = report.verified {
                        out.set("verified", v)?;
                    } else {
                        out.set("verified", rquickjs::Null)?;
                    }
                    out.set("cCode", report.c_code)?;
                    if let Some(smt) = report.smt2 {
                        out.set("smt2", smt)?;
                    } else {
                        out.set("smt2", rquickjs::Null)?;
                    }

                    let inputs_arr = Array::new(ctx.clone())?;
                    for (i, inp) in report.inputs.iter().enumerate() {
                        let o = Object::new(ctx.clone())?;
                        o.set("name", inp.name.as_str())?;
                        o.set("kind", inp.kind)?;
                        if let Some(a) = inp.addr {
                            o.set("addrHex", format!("0x{a:016x}"))?;
                        }
                        o.set("widthBytes", inp.width_bytes as f64)?;
                        if let Some(ref sh) = inp.sample_hex {
                            o.set("sampleHex", sh.as_str())?;
                        }
                        inputs_arr.set(i, o)?;
                    }
                    out.set("inputs", inputs_arr)?;

                    let tables_arr = Array::new(ctx.clone())?;
                    for (i, tbl) in report.tables.iter().enumerate() {
                        let o = Object::new(ctx.clone())?;
                        o.set("name", tbl.name.as_str())?;
                        o.set("baseAddrHex", format!("0x{:016x}", tbl.base_addr))?;
                        o.set("elemBytes", tbl.elem_bytes as f64)?;
                        o.set("observedCount", tbl.observed_entries.len() as f64)?;
                        tables_arr.set(i, o)?;
                    }
                    out.set("tables", tables_arr)?;
                    Ok(out)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "traceVmAnalyze",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      trace_id: usize,
                      opts: Object<'js>|
                      -> rquickjs::Result<Object<'js>> {
                    let mut cfg = crate::tracer::VmAnalysisOptions::default();

                    let parse_opt_u64 = |key: &str| -> rquickjs::Result<Option<u64>> {
                        match opts.get::<_, Value<'js>>(key) {
                            Ok(v) if !v.is_undefined() && !v.is_null() => {
                                let n = v.as_number().ok_or_else(|| {
                                    throw_err(&ctx, format!("vmAnalyze 参数 {key} 必须为非负整数"))
                                })?;
                                Ok(Some(require_nonneg_int(&ctx, n, key)?))
                            }
                            _ => Ok(None),
                        }
                    };
                    let parse_bit_u8 = |v: Value<'js>, label: &str| -> rquickjs::Result<u8> {
                        let n = v.as_number().ok_or_else(|| {
                            throw_err(&ctx, format!("{label} 必须为非负整数"))
                        })?;
                        let u = require_nonneg_int(&ctx, n, label)?;
                        if u > 64 {
                            return Err(throw_err(
                                &ctx,
                                format!("{label} 超出合法位域范围 [0, 64]: {u}"),
                            ));
                        }
                        Ok(u as u8)
                    };

                    if let Some(v) = opts
                        .get::<_, Value<'js>>("dispatcherPc")
                        .ok()
                        .filter(|v| !v.is_undefined() && !v.is_null())
                    {
                        cfg.dispatcher_pc = Some(js_addr_to_u64_strict(&ctx, &v)?);
                    }
                    if let Some(v) = opts
                        .get::<_, Value<'js>>("bcReg")
                        .ok()
                        .filter(|v| !v.is_undefined() && !v.is_null())
                    {
                        let s = v
                            .as_string()
                            .and_then(|js| js.to_string().ok())
                            .ok_or_else(|| throw_err(&ctx, "vmAnalyze 参数 bcReg 必须为字符串"))?;
                        let slot = crate::tracer::parse_gpr_slot(&s).ok_or_else(|| {
                            throw_err(&ctx, format!("无效的 bcReg 寄存器名: {s}"))
                        })?;
                        cfg.bc_reg = Some(slot);
                    }
                    if let Some(v) = opts
                        .get::<_, Value<'js>>("bcDeref")
                        .ok()
                        .filter(|v| !v.is_undefined() && !v.is_null())
                    {
                        cfg.bc_deref = v
                            .as_bool()
                            .ok_or_else(|| throw_err(&ctx, "vmAnalyze 参数 bcDeref 必须为布尔值"))?;
                    }
                    if let Some(v) = opts
                        .get::<_, Value<'js>>("bcPtrAddr")
                        .ok()
                        .filter(|v| !v.is_undefined() && !v.is_null())
                    {
                        cfg.bc_ptr_addr = Some(js_addr_to_u64_strict(&ctx, &v)?);
                    }
                    if cfg.bc_reg.is_some() && cfg.bc_ptr_addr.is_some() {
                        return Err(throw_err(
                            &ctx,
                            "vmAnalyze 参数 bcReg 与 bcPtrAddr 互斥，请只提供其中一个",
                        ));
                    }
                    if cfg.bc_deref && cfg.bc_reg.is_none() {
                        return Err(throw_err(
                            &ctx,
                            "vmAnalyze 参数 bcDeref: true 必须配合 bcReg 使用",
                        ));
                    }

                    // 无论是否传 baseReg，都严格校验 regCount / regSize 合法性
                    let reg_count = match parse_opt_u64("regCount")? {
                        Some(n) => {
                            if !(1..=256).contains(&n) {
                                return Err(throw_err(&ctx, format!("regCount 必须在 [1, 256] 之间，收到 {n}")));
                            }
                            n as usize
                        }
                        None => 32,
                    };
                    let reg_size = match parse_opt_u64("regSize")? {
                        Some(4) => 4u8,
                        Some(8) => 8u8,
                        Some(other) => {
                            return Err(throw_err(&ctx, format!("regSize 仅支持 4 或 8，收到 {other}")));
                        }
                        None => 8u8,
                    };
                    if let Some(v) = opts
                        .get::<_, Value<'js>>("baseReg")
                        .ok()
                        .filter(|v| !v.is_undefined() && !v.is_null())
                    {
                        let s = v
                            .as_string()
                            .and_then(|js| js.to_string().ok())
                            .ok_or_else(|| throw_err(&ctx, "vmAnalyze 参数 baseReg 必须为字符串"))?;
                        let base_reg = crate::tracer::parse_gpr_slot(&s).ok_or_else(|| {
                            throw_err(&ctx, format!("无效的 baseReg 寄存器名: {s}"))
                        })?;
                        cfg.regfile = Some(crate::tracer::VmRegfileConfig {
                            base_reg,
                            count: reg_count,
                            size: reg_size,
                        });
                    }
                    if let Some(lv) = opts
                        .get::<_, Value<'js>>("layout")
                        .ok()
                        .filter(|v| !v.is_undefined() && !v.is_null())
                    {
                        if let Some(s) = lv.as_string().and_then(|js| js.to_string().ok()) {
                            cfg.layout = Some(
                                crate::tracer::VmWordLayout::parse_spec(&s)
                                    .map_err(|e| throw_err(&ctx, e))?,
                            );
                        } else if let Some(lo) = lv.as_object() {
                            if lv.is_array() {
                                return Err(throw_err(&ctx, "layout 必须为字符串或 { op, fields } 对象"));
                            }
                            let op_val = lo
                                .get::<_, Value<'js>>("op")
                                .map_err(|_| throw_err(&ctx, "layout.op 必须为 [lsb, width] 数组"))?;
                            let op_arr = op_val
                                .as_array()
                                .ok_or_else(|| throw_err(&ctx, "layout.op 必须为 [lsb, width] 数组"))?;
                            if op_arr.len() != 2 {
                                return Err(throw_err(&ctx, "layout.op 必须为 2 元素数组 [lsb, width]"));
                            }
                            let op_lsb = parse_bit_u8(op_arr.get::<Value<'js>>(0)?, "layout.op[0]")?;
                            let op_w = parse_bit_u8(op_arr.get::<Value<'js>>(1)?, "layout.op[1]")?;
                            let op_bf = crate::tracer::VmBitField::new(op_lsb, op_w)
                                .ok_or_else(|| throw_err(&ctx, format!("layout.op 位域越界: lsb={op_lsb}, width={op_w}")))?;
                            let mut raw_fields: Vec<(u8, Option<u8>)> = Vec::new();
                            if let Ok(fv_prop) = lo.get::<_, Value<'js>>("fields") {
                                if !fv_prop.is_undefined() && !fv_prop.is_null() {
                                    let f_arr = fv_prop.as_array().ok_or_else(|| {
                                        throw_err(&ctx, "layout.fields 必须为数组")
                                    })?;
                                    for i in 0..f_arr.len() {
                                        let fv: Value<'js> = f_arr.get(i)?;
                                        if let Some(sub) = fv.as_array() {
                                            if sub.len() != 2 {
                                                return Err(throw_err(&ctx, "layout.fields 元素若为数组则必须为 [lsb, width]"));
                                            }
                                            let lsb = parse_bit_u8(sub.get::<Value<'js>>(0)?, "field lsb")?;
                                            let w = parse_bit_u8(sub.get::<Value<'js>>(1)?, "field width")?;
                                            raw_fields.push((lsb, Some(w)));
                                        } else if fv.is_number() {
                                            let lsb = parse_bit_u8(fv, "field lsb")?;
                                            raw_fields.push((lsb, None));
                                        } else {
                                            return Err(throw_err(&ctx, "layout.fields 元素必须为整数或 [lsb, width]"));
                                        }
                                    }
                                }
                            }
                            let mut fields = Vec::with_capacity(raw_fields.len());
                            for (i, &(lsb, w_opt)) in raw_fields.iter().enumerate() {
                                let w = match w_opt {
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
                                let bf = crate::tracer::VmBitField::new(lsb, w)
                                    .ok_or_else(|| throw_err(&ctx, format!("layout.fields 位域越界: lsb={lsb}, width={w}")))?;
                                fields.push(bf);
                            }
                            cfg.layout = Some(crate::tracer::VmWordLayout { op: op_bf, fields });
                        } else {
                            return Err(throw_err(&ctx, "layout 必须为字符串或 { op, fields } 对象"));
                        }
                    }
                    if let Some(n) = parse_opt_u64("minHandlers")? {
                        if n == 0 {
                            return Err(throw_err(&ctx, "minHandlers 必须 >= 1"));
                        }
                        cfg.min_handlers = n as usize;
                    }
                    if let Some(n) = parse_opt_u64("minDispatches")? {
                        if n == 0 {
                            return Err(throw_err(&ctx, "minDispatches 必须 >= 1"));
                        }
                        cfg.min_dispatches = n as usize;
                    }
                    if let Some(n) = parse_opt_u64("minIdx")? {
                        cfg.min_idx = Some(n as usize);
                    }
                    if let Some(n) = parse_opt_u64("maxIdx")? {
                        cfg.max_idx = Some(n as usize);
                    }
                    if let (Some(lo), Some(hi)) = (cfg.min_idx, cfg.max_idx) {
                        if lo > hi {
                            return Err(throw_err(
                                &ctx,
                                format!("vmAnalyze 参数 minIdx ({lo}) 不能大于 maxIdx ({hi})"),
                            ));
                        }
                    }
                    if let Some(n) = parse_opt_u64("maxInsns")? {
                        cfg.max_insns = n as usize;
                    }
                    if let Some(n) = parse_opt_u64("maxSteps")? {
                        cfg.max_steps = n as usize;
                    }
                    let base_addr = opts
                        .get::<_, Value<'js>>("baseAddr")
                        .ok()
                        .filter(|v| !v.is_undefined() && !v.is_null())
                        .map(|v| js_addr_to_u64_strict(&ctx, &v))
                        .transpose()?
                        .unwrap_or(0);

                    let h = host.try_borrow().map_err(|_| throw_err(&ctx, "不可重入"))?;
                    let reader = h
                        .trace_readers
                        .get(trace_id)
                        .and_then(Option::as_ref)
                        .ok_or_else(|| throw_err(&ctx, "无效或已关闭的 traceId"))?;
                    let report = reader.analyze_vm(&cfg);

                    let out = Object::new(ctx.clone())?;
                    out.set("scannedInsns", report.scanned_insns as f64)?;
                    out.set("totalVmSteps", report.total_vm_steps as f64)?;
                    if let Some(pc) = report.selected_dispatcher {
                        out.set("selectedDispatcher", pc as f64)?;
                        out.set("selectedDispatcherHex", format!("0x{pc:016x}"))?;
                    } else {
                        out.set("selectedDispatcher", Value::new_null(ctx.clone()))?;
                        out.set("selectedDispatcherHex", Value::new_null(ctx.clone()))?;
                    }
                    if let Some(ref r) = report.detected_bc_reg {
                        out.set("detectedBcReg", r.as_str())?;
                    } else {
                        out.set("detectedBcReg", Value::new_null(ctx.clone()))?;
                    }
                    if let Some(a) = report.detected_bc_mem_addr {
                        out.set("detectedBcMemAddr", a as f64)?;
                        out.set("detectedBcMemAddrHex", format!("0x{a:016x}"))?;
                    } else {
                        out.set("detectedBcMemAddr", Value::new_null(ctx.clone()))?;
                        out.set("detectedBcMemAddrHex", Value::new_null(ctx.clone()))?;
                    }

                    let disp_arr = Array::new(ctx.clone())?;
                    for (i, d) in report.dispatchers.iter().enumerate() {
                        let o = Object::new(ctx.clone())?;
                        o.set("pc", d.pc as f64)?;
                        o.set("pcHex", format!("0x{:016x}", d.pc))?;
                        o.set("kind", d.kind)?;
                        o.set("targetReg", crate::tracer::format_reg_slot(d.target_reg))?;
                        o.set("totalDispatches", d.total_dispatches as f64)?;
                        o.set("uniqueHandlers", d.unique_handlers as f64)?;
                        o.set("score", d.score as f64)?;
                        if let Some(tb) = d.jump_table_base {
                            o.set("jumpTableBase", tb as f64)?;
                            o.set("jumpTableBaseHex", format!("0x{tb:016x}"))?;
                        }
                        if let Some(esz) = d.jump_table_entry_size {
                            o.set("jumpTableEntrySize", esz as f64)?;
                        }
                        if let Some(r) = d.detected_bc_reg {
                            o.set("detectedBcReg", crate::tracer::format_reg_slot(r))?;
                        }
                        if let Some(a) = d.detected_bc_mem_addr {
                            o.set("detectedBcMemAddrHex", format!("0x{a:016x}"))?;
                        }
                        disp_arr.set(i, o)?;
                    }
                    out.set("dispatchers", disp_arr)?;

                    let h_arr = Array::new(ctx.clone())?;
                    for (i, hs) in report.handlers.iter().enumerate() {
                        let o = Object::new(ctx.clone())?;
                        o.set("handlerPc", hs.handler_pc as f64)?;
                        o.set("handlerPcHex", format!("0x{:016x}", hs.handler_pc))?;
                        let op_arr = Array::new(ctx.clone())?;
                        let op_hex_arr = Array::new(ctx.clone())?;
                        for (j, &op) in hs.opcodes.iter().enumerate() {
                            op_arr.set(j, op as f64)?;
                            op_hex_arr.set(j, format!("0x{op:x}"))?;
                        }
                        o.set("opcodes", op_arr)?;
                        o.set("opcodeHexes", op_hex_arr)?;
                        o.set("hitCount", hs.hit_count as f64)?;
                        o.set("minArm64Insns", hs.min_arm64_insns as f64)?;
                        o.set("maxArm64Insns", hs.max_arm64_insns as f64)?;
                        o.set("avgArm64Insns", hs.avg_arm64_insns())?;
                        o.set("firstStep", hs.first_step as f64)?;
                        o.set("firstTraceIdx", hs.first_trace_idx as f64)?;
                        let hist_obj = Object::new(ctx.clone())?;
                        for (&st, &cnt) in &hs.bc_step_hist {
                            hist_obj.set(st.to_string(), cnt as f64)?;
                        }
                        o.set("bcStepHist", hist_obj)?;
                        h_arr.set(i, o)?;
                    }
                    out.set("handlers", h_arr)?;

                    let s_arr = Array::new(ctx.clone())?;
                    for (i, st) in report.steps.iter().enumerate() {
                        let o = Object::new(ctx.clone())?;
                        o.set("step", st.step as f64)?;
                        o.set("traceIdx", st.trace_idx as f64)?;
                        o.set("seq", st.seq as f64)?;
                        o.set("dispatcherPcHex", format!("0x{:016x}", st.dispatcher_pc))?;
                        o.set("handlerPc", st.handler_pc as f64)?;
                        o.set("handlerPcHex", format!("0x{:016x}", st.handler_pc))?;
                        o.set("arm64Insns", st.arm64_insns as f64)?;
                        if let Some(bp) = st.bc_pc {
                            o.set("bcPc", bp as f64)?;
                            o.set("bcPcHex", format!("0x{bp:016x}"))?;
                        }
                        if let Some(bs) = st.bc_step {
                            o.set("bcStep", bs as f64)?;
                        }
                        if let Some(w) = st.raw_word {
                            o.set("rawWord", w as f64)?;
                            o.set("rawWordHex", format!("0x{w:x}"))?;
                        }
                        if let Some(ref dec) = st.decoded {
                            o.set("op", dec.op as f64)?;
                            o.set("opHex", format!("0x{:x}", dec.op))?;
                            let fa = Array::new(ctx.clone())?;
                            let fha = Array::new(ctx.clone())?;
                            for (j, &fv) in dec.fields.iter().enumerate() {
                                fa.set(j, fv as f64)?;
                                fha.set(j, format!("0x{fv:x}"))?;
                            }
                            o.set("fields", fa)?;
                            o.set("fieldsHex", fha)?;
                            o.set("decodedText", dec.format_compact())?;
                        } else if let Some(top) = st.table_opcode {
                            o.set("op", top as f64)?;
                            o.set("opHex", format!("0x{top:x}"))?;
                        }
                        if let Some(rfb) = st.regfile_base {
                            o.set("regfileBaseHex", format!("0x{rfb:016x}"))?;
                        }
                        o.set("baseRelocated", st.base_relocated)?;
                        let da = Array::new(ctx.clone())?;
                        for (j, d) in st.reg_diffs.iter().enumerate() {
                            let do_ = Object::new(ctx.clone())?;
                            do_.set("reg", d.reg_index as f64)?;
                            do_.set("name", format!("R[{}]", d.reg_index))?;
                            if let Some(ov) = d.old_val {
                                do_.set("oldHex", format!("0x{ov:x}"))?;
                            } else {
                                do_.set("oldHex", Value::new_null(ctx.clone()))?;
                            }
                            do_.set("newHex", format!("0x{:x}", d.new_val))?;
                            do_.set("text", d.format_compact())?;
                            da.set(j, do_)?;
                        }
                        o.set("regDiffs", da)?;
                        s_arr.set(i, o)?;
                    }
                    out.set("steps", s_arr)?;
                    out.set("summaryText", report.format_summary(base_addr))?;
                    Ok(out)
                },
            )?,
        )?;
    }

    {
        native.set(
            "traceDiff",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      idx_a: String,
                      idx_b: String,
                      max_diffs: f64|
                      -> rquickjs::Result<Object<'js>> {
                    let pa = std::path::PathBuf::from(&idx_a);
                    let pb = std::path::PathBuf::from(&idx_b);
                    let ea = crate::tracer::resolve_sibling_ext_path(&pa);
                    let eb = crate::tracer::resolve_sibling_ext_path(&pb);
                    let ra = crate::tracer::TraceReader::open(&pa, ea.as_deref())
                        .map_err(|e| throw_err(&ctx, e))?;
                    let rb = crate::tracer::TraceReader::open(&pb, eb.as_deref())
                        .map_err(|e| throw_err(&ctx, e))?;
                    let cap = if max_diffs.is_finite() && max_diffs > 0.0 {
                        max_diffs as usize
                    } else {
                        100
                    };
                    let sum = crate::tracer::TraceReader::diff_traces(&ra, &rb, cap);
                    let out = Object::new(ctx.clone())?;
                    out.set("totalA", sum.total_a as f64)?;
                    out.set("totalB", sum.total_b as f64)?;
                    out.set("commonPrefixInsns", sum.common_prefix_insns as f64)?;
                    if let Some(i) = sum.first_control_divergence_idx {
                        out.set("firstControlDivergenceIdx", i as f64)?;
                    } else {
                        out.set("firstControlDivergenceIdx", Value::new_null(ctx.clone()))?;
                    }
                    if let Some(i) = sum.first_data_divergence_idx {
                        out.set("firstDataDivergenceIdx", i as f64)?;
                    } else {
                        out.set("firstDataDivergenceIdx", Value::new_null(ctx.clone()))?;
                    }
                    let arr = Array::new(ctx.clone())?;
                    for (i, d) in sum.diffs.iter().enumerate() {
                        let o = Object::new(ctx.clone())?;
                        o.set("idx", d.idx as f64)?;
                        o.set("kind", d.kind)?;
                        o.set("pcA", d.pc_a as f64)?;
                        o.set("pcAHex", format!("0x{:016x}", d.pc_a))?;
                        o.set("pcB", d.pc_b as f64)?;
                        o.set("pcBHex", format!("0x{:016x}", d.pc_b))?;
                        o.set("detail", d.detail.as_str())?;
                        arr.set(i, o)?;
                    }
                    out.set("diffs", arr)?;
                    Ok(out)
                },
            )?,
        )?;
    }

    {
        native.set(
            "traceDiffTaint",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      idx_a: String,
                      idx_b: String,
                      addr_val: Value<'js>,
                      len: f64,
                      max_insns: f64|
                      -> rquickjs::Result<Object<'js>> {
                    let target_addr = js_addr_to_u64_strict(&ctx, &addr_val)?;
                    let byte_len_u64 = require_nonneg_int(&ctx, len, "len")?;
                    if byte_len_u64 == 0 || byte_len_u64 > 4096 {
                        return Err(throw_err(
                            &ctx,
                            format!("Trace.diffTaint 参数 len 必须在 1..=4096 之间，收到 {byte_len_u64}"),
                        ));
                    }
                    let byte_len = byte_len_u64 as usize;
                    let mi = require_nonneg_int(&ctx, max_insns, "maxInsns")? as usize;
                    let pa = std::path::PathBuf::from(&idx_a);
                    let pb = std::path::PathBuf::from(&idx_b);
                    let ea = crate::tracer::resolve_sibling_ext_path(&pa);
                    let eb = crate::tracer::resolve_sibling_ext_path(&pb);
                    let ra = crate::tracer::TraceReader::open(&pa, ea.as_deref())
                        .map_err(|e| throw_err(&ctx, e))?;
                    let rb = crate::tracer::TraceReader::open(&pb, eb.as_deref())
                        .map_err(|e| throw_err(&ctx, e))?;
                    let report = crate::tracer::TraceReader::diff_taint_bytes(
                        &ra,
                        &rb,
                        target_addr,
                        byte_len,
                        mi,
                    );
                    let out = Object::new(ctx.clone())?;
                    out.set("targetAddrHex", format!("0x{:016x}", report.target_addr))?;
                    out.set("len", report.len as f64)?;
                    out.set("identicalBytes", report.identical_bytes as f64)?;
                    out.set("differingBytes", report.differing_bytes as f64)?;
                    out.set("summaryText", report.format_summary())?;
                    let spans_arr = Array::new(ctx.clone())?;
                    let fmt_opt_bytes = |bs: &[Option<u8>]| -> String {
                        let mut s = String::with_capacity(bs.len() * 2);
                        for b in bs {
                            match b {
                                Some(v) => s.push_str(&format!("{v:02x}")),
                                None => s.push_str("??"),
                            }
                        }
                        s
                    };
                    for (i, sp) in report.spans.iter().enumerate() {
                        let o = Object::new(ctx.clone())?;
                        o.set("offset", sp.offset as f64)?;
                        o.set("addrHex", format!("0x{:016x}", sp.addr))?;
                        o.set("len", sp.len as f64)?;
                        o.set("bytesAHex", fmt_opt_bytes(&sp.bytes_a))?;
                        o.set("bytesBHex", fmt_opt_bytes(&sp.bytes_b))?;
                        let to_str_arr = |items: &[String]| -> rquickjs::Result<Array<'js>> {
                            let a = Array::new(ctx.clone())?;
                            for (j, it) in items.iter().enumerate() {
                                a.set(j, it.as_str())?;
                            }
                            Ok(a)
                        };
                        let to_mem_arr = |items: &[(u64, usize)]| -> rquickjs::Result<Array<'js>> {
                            let a = Array::new(ctx.clone())?;
                            for (j, &(addr, l)) in items.iter().enumerate() {
                                a.set(j, format!("0x{addr:x}[{l}]"))?;
                            }
                            Ok(a)
                        };
                        o.set("originsARegs", to_str_arr(&sp.origins_a_regs)?)?;
                        o.set("originsAMem", to_mem_arr(&sp.origins_a_mem)?)?;
                        o.set("originsAHle", to_str_arr(&sp.origins_a_hle)?)?;
                        o.set("originsBRegs", to_str_arr(&sp.origins_b_regs)?)?;
                        o.set("originsBMem", to_mem_arr(&sp.origins_b_mem)?)?;
                        o.set("originsBHle", to_str_arr(&sp.origins_b_hle)?)?;
                        spans_arr.set(i, o)?;
                    }
                    out.set("spans", spans_arr)?;
                    Ok(out)
                },
            )?,
        )?;
    }

    native.set(
        "tracePack",
        Function::new(
            ctx.clone(),
            move |ctx: Ctx<'js>,
                  idx_path: String,
                  out_opt: Option<String>,
                  opts: Object<'js>|
                  -> rquickjs::Result<Object<'js>> {
                let idx_p = std::path::PathBuf::from(&idx_path);
                let no_ext: bool = match opts.get::<_, Value<'js>>("noExt") {
                    Ok(v) if !v.is_undefined() && !v.is_null() => v.as_bool().ok_or_else(|| {
                        throw_err(&ctx, "Trace.pack 参数 noExt 必须为布尔值")
                    })?,
                    _ => false,
                };
                let explicit_ext = match opts.get::<_, Value<'js>>("extPath") {
                    Ok(v) if !v.is_undefined() && !v.is_null() => {
                        let s = v
                            .as_string()
                            .and_then(|js| js.to_string().ok())
                            .ok_or_else(|| throw_err(&ctx, "Trace.pack 参数 extPath 必须为非空字符串"))?;
                        if s.trim().is_empty() {
                            return Err(throw_err(&ctx, "Trace.pack 参数 extPath 不能为空字符串"));
                        }
                        Some(std::path::PathBuf::from(s))
                    }
                    _ => None,
                };
                if idx_p.is_dir() {
                    if no_ext || explicit_ext.is_some() {
                        return Err(throw_err(
                            &ctx,
                            "Trace.pack 多线程目录模式会自动收集各线程伴生 .ext，不支持 noExt=true 或 extPath",
                        ));
                    }
                    let out_p = match out_opt {
                        Some(s) => {
                            if s.trim().is_empty() {
                                return Err(throw_err(
                                    &ctx,
                                    "Trace.pack 参数 outPath 不能为空字符串",
                                ));
                            }
                            std::path::PathBuf::from(s)
                        }
                        None => default_thread_dir_rtrace_path(&idx_p),
                    };
                    let pack_opts = parse_pack_options(&ctx, &opts, "Trace.pack")?;
                    let info = TraceArchive::pack_thread_dir(&idx_p, &out_p, &pack_opts)
                        .map_err(|e| throw_err(&ctx, e))?;
                    let obj = archive_info_to_js(&ctx, &info)?;
                    obj.set("outPath", out_p.to_string_lossy().as_ref())?;
                    return Ok(obj);
                }
                if no_ext && explicit_ext.is_some() {
                    return Err(throw_err(&ctx, "Trace.pack 参数 extPath 与 noExt=true 互斥"));
                }
                let ext_p = if no_ext {
                    None
                } else if explicit_ext.is_some() {
                    explicit_ext
                } else {
                    crate::tracer::resolve_sibling_ext_path(&idx_p)
                };
                let out_p = match out_opt {
                    Some(s) => {
                        if s.trim().is_empty() {
                            return Err(throw_err(&ctx, "Trace.pack 参数 outPath 不能为空字符串"));
                        }
                        std::path::PathBuf::from(s)
                    }
                    None => idx_p.with_extension("rtrace"),
                };
                let pack_opts = parse_pack_options(&ctx, &opts, "Trace.pack")?;
                let info = TraceArchive::pack(
                    &idx_p,
                    ext_p.as_deref(),
                    &out_p,
                    &pack_opts,
                )
                .map_err(|e| throw_err(&ctx, e))?;
                let obj = archive_info_to_js(&ctx, &info)?;
                obj.set("outPath", out_p.to_string_lossy().as_ref())?;
                Ok(obj)
            },
        )?,
    )?;

    native.set(
        "tracePackThreadDir",
        Function::new(
            ctx.clone(),
            move |ctx: Ctx<'js>,
                  dir_path: String,
                  out_opt: Option<String>,
                  opts: Object<'js>|
                  -> rquickjs::Result<Object<'js>> {
                let dir_p = std::path::PathBuf::from(&dir_path);
                let out_p = match out_opt {
                    Some(s) => {
                        if s.trim().is_empty() {
                            return Err(throw_err(
                                &ctx,
                                "Trace.packThreadDir 参数 outPath 不能为空字符串",
                            ));
                        }
                        std::path::PathBuf::from(s)
                    }
                    None => default_thread_dir_rtrace_path(&dir_p),
                };
                let pack_opts = parse_pack_options(&ctx, &opts, "Trace.packThreadDir")?;
                let info = TraceArchive::pack_thread_dir(&dir_p, &out_p, &pack_opts)
                    .map_err(|e| throw_err(&ctx, e))?;
                let obj = archive_info_to_js(&ctx, &info)?;
                obj.set("outPath", out_p.to_string_lossy().as_ref())?;
                Ok(obj)
            },
        )?,
    )?;

    native.set(
        "traceInspectArchive",
        Function::new(
            ctx.clone(),
            move |ctx: Ctx<'js>, rtrace_path: String| -> rquickjs::Result<Object<'js>> {
                let info = TraceArchive::inspect(&rtrace_path).map_err(|e| throw_err(&ctx, e))?;
                archive_info_to_js(&ctx, &info)
            },
        )?,
    )?;

    native.set(
        "traceUnpack",
        Function::new(
            ctx.clone(),
            move |ctx: Ctx<'js>,
                  rtrace_path: String,
                  out_dir_opt: Option<String>,
                  opts: Object<'js>|
                  -> rquickjs::Result<Object<'js>> {
                let rp = std::path::PathBuf::from(&rtrace_path);
                let dir = match out_dir_opt {
                    Some(s) => std::path::PathBuf::from(s),
                    None => {
                        let parent = rp
                            .parent()
                            .filter(|p| !p.as_os_str().is_empty())
                            .map(std::path::PathBuf::from)
                            .unwrap_or_else(|| std::path::PathBuf::from("."));
                        if TraceArchive::inspect(&rp)
                            .map_err(|e| throw_err(&ctx, e))?
                            .is_multi_thread
                        {
                            let dir_name = rp
                                .file_stem()
                                .and_then(|s| s.to_str())
                                .filter(|s| !matches!(*s, "" | "." | ".."))
                                .unwrap_or("unpacked_trace");
                            parent.join(dir_name)
                        } else {
                            parent
                        }
                    }
                };
                let stem = match opts.get::<_, Value<'js>>("stem") {
                    Ok(v) if !v.is_undefined() && !v.is_null() => Some(
                        v.as_string()
                            .and_then(|js| js.to_string().ok())
                            .ok_or_else(|| {
                                throw_err(&ctx, "Trace.unpack 参数 stem 必须为字符串")
                            })?,
                    ),
                    _ => None,
                };
                let overwrite: bool = match opts.get::<_, Value<'js>>("overwrite") {
                    Ok(v) if !v.is_undefined() && !v.is_null() => v.as_bool().ok_or_else(|| {
                        throw_err(&ctx, "Trace.unpack 参数 overwrite 必须为布尔值")
                    })?,
                    _ => false,
                };
                let res =
                    crate::tracer::TraceArchive::unpack(&rp, &dir, stem.as_deref(), overwrite)
                        .map_err(|e| throw_err(&ctx, e))?;
                let o = Object::new(ctx.clone())?;
                o.set("idxPath", res.idx_path.to_string_lossy().as_ref())?;
                if let Some(ref ep) = res.ext_path {
                    o.set("extPath", ep.to_string_lossy().as_ref())?;
                } else {
                    o.set("extPath", Value::new_null(ctx.clone()))?;
                }
                o.set("info", archive_info_to_js(&ctx, &res.info)?)?;
                Ok(o)
            },
        )?,
    )?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::script::JsSession;
    use crate::tracer::{BinaryTracer, TraceArchive};

    #[test]
    fn test_js_trace_pack_bare_dir_and_unpack_v2_default_dir() {
        let work = std::env::temp_dir().join(format!(
            "runidbg_js_pack_unpack_unit_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let bare_dir = work.join("bare_threads");
        std::fs::create_dir_all(&bare_dir).unwrap();

        // Create two bare tid_*.idx files WITHOUT threads.json
        for (tid, pc_base) in [(1001u64, 0x4000_0000u64), (1002u64, 0x4000_1000u64)] {
            let idx_path = bare_dir.join(format!("tid_{tid}.idx"));
            let mut tracer = BinaryTracer::new_mmap(&idx_path, 16).unwrap();
            tracer.record_fast(pc_base, 0xd503_201f);
            tracer.flush().unwrap();
        }
        assert!(!bare_dir.join("threads.json").exists());

        let session = JsSession::new(&[], &work, true).expect("JsSession::new");
        let bare_json = format!("{:?}", bare_dir.to_string_lossy().as_ref());
        let ext_dummy_json = format!(
            "{:?}",
            bare_dir.join("tid_1001.ext").to_string_lossy().as_ref()
        );
        let script = format!(
            r#"
            function assertThrows(fn, label) {{
                let threw = false;
                try {{ fn(); }} catch (e) {{ threw = true; }}
                if (!threw) throw new Error("expected throw: " + label);
            }}
            const dir = {bare_json};
            assertThrows(() => Trace.pack(dir, null, {{ noExt: true }}), "pack dir with noExt");
            assertThrows(() => Trace.pack(dir, null, {{ extPath: {ext_dummy_json} }}), "pack dir with extPath");

            const packed = Trace.pack(dir);
            if (!packed.isMultiThread) throw new Error("expected multi-thread v2 archive");
            if (packed.threads.length !== 2) throw new Error("expected 2 threads, got " + packed.threads.length);
            "#
        );
        session.eval_source(&script).expect("js pack assertions");

        let packed_path = work.join("bare_threads.rtrace");
        assert!(packed_path.is_file());
        assert!(TraceArchive::inspect(&packed_path).unwrap().is_multi_thread);

        // When outDir is omitted, v2 unpack must unpack into <parent>/<stem>/, NOT directly into <parent>/
        let unpack_host = work.join("unpack_host");
        std::fs::create_dir_all(&unpack_host).unwrap();
        let renamed_arc = unpack_host.join("my_bundle.rtrace");
        std::fs::copy(&packed_path, &renamed_arc).unwrap();
        let renamed_json = format!("{:?}", renamed_arc.to_string_lossy().as_ref());
        session
            .eval_source(&format!(
                r#"
                const unpacked = Trace.unpack({renamed_json});
                if (!unpacked.info.isMultiThread) throw new Error("expected multi-thread unpack");
                "#
            ))
            .expect("unpack v2 with default outDir");
        assert!(!unpack_host.join("threads.json").exists());
        assert!(unpack_host.join("my_bundle").join("threads.json").is_file());
        assert!(unpack_host.join("my_bundle").join("tid_1001.idx").is_file());
        assert!(unpack_host.join("my_bundle").join("tid_1002.idx").is_file());

        let _ = std::fs::remove_dir_all(&work);
    }
}
