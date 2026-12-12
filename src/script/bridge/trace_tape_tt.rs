use std::cell::RefCell;
use std::collections::HashMap;
use std::path::PathBuf;
use std::rc::Rc;

use rquickjs::{Array, Ctx, Function, Object, TypedArray, Value};

use crate::backend::{BackendKind, CpuBackend};
use crate::loader::LoadedModule;
use crate::tape::{Tape, TapeSelector};
use crate::timetravel::{RecordConfig, TimeTravelPlayer, TraceSliceOptions};
use crate::tracer::{
    BinaryTracer, ThreadTraceMode, ThreadTraceSummary, TraceArchive, TraceArchivePackOptions,
    TraceFilter, TraceLevel, TraceReader, TraceSwitch,
};
use crate::AndroidEmulator;

use super::super::hooks::JsNativeHookTable;
use super::super::jni_bridge::{JsHookTable, JsJniHandler};
use super::super::{EmuEntry, SharedHost};
use super::helpers::{
    get_tt, get_tt_mut, js_addr_to_u64_strict, make_temp_slice_dir, parse_trace_level,
    parse_watch_kind, register_trace_reader, require_nonneg_int, resolve_script_path,
    tape_checkpoint_to_js, tape_summary_to_js, thread_summary_to_js, throw_err, tt_stop_to_js,
    tt_watch_hit_to_js, with_uc, TempDirGuard,
};
use super::{EmuSharedHandles, SharedHandlesTable};

pub(super) fn register_trace_tape_tt<'js>(
    ctx: &Ctx<'js>,
    native: &Object<'js>,
    host: &SharedHost,
    handles_table: &SharedHandlesTable,
) -> rquickjs::Result<()> {
    let trace_switches: Rc<RefCell<HashMap<usize, TraceSwitch>>> =
        Rc::new(RefCell::new(HashMap::new()));

    // ---- Trace & Snapshot APIs ----
    {
        let host = Rc::clone(host);
        let trace_switches = Rc::clone(&trace_switches);
        native.set(
            "traceStart",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize, opts: Object<'js>| -> rquickjs::Result<()> {
                    let output: String = match opts.get::<_, Value>("output")? {
                        v if v.is_undefined() || v.is_null() => String::new(),
                        v => v
                            .as_string()
                            .and_then(|s| s.to_string().ok())
                            .ok_or_else(|| throw_err(&ctx, "trace.start({ output }) 必须为字符串"))?,
                    };
                    let dir_str: String = match opts.get::<_, Value>("dir")? {
                        v if v.is_undefined() || v.is_null() => String::new(),
                        v => v
                            .as_string()
                            .and_then(|s| s.to_string().ok())
                            .ok_or_else(|| throw_err(&ctx, "trace.start({ dir }) 必须为字符串"))?,
                    };
                    let per_thread: bool = match opts.get::<_, Value>("perThread")? {
                        v if v.is_undefined() || v.is_null() => false,
                        v => v
                            .as_bool()
                            .ok_or_else(|| throw_err(&ctx, "trace.start({ perThread }) 必须为布尔值"))?,
                    };
                    let trace_simd: bool = match opts.get::<_, Value>("traceSimd")? {
                        v if v.is_undefined() || v.is_null() => false,
                        v => v
                            .as_bool()
                            .ok_or_else(|| throw_err(&ctx, "trace.start({ traceSimd }) 必须为布尔值"))?,
                    };
                    let level_str: String = match opts.get::<_, Value>("level")? {
                        v if v.is_undefined() || v.is_null() => "reg_delta".to_string(),
                        v => v
                            .as_string()
                            .and_then(|s| s.to_string().ok())
                            .ok_or_else(|| throw_err(&ctx, "trace.start({ level }) 必须为字符串"))?,
                    };
                    let level = parse_trace_level(&ctx, &level_str)?;
                    let begin: u64 = match opts.get::<_, Value>("start")? {
                        v if v.is_undefined() || v.is_null() => 0,
                        v => js_addr_to_u64_strict(&ctx, &v)?,
                    };
                    let finish: u64 = match opts.get::<_, Value>("end")? {
                        v if v.is_undefined() || v.is_null() => u64::MAX,
                        v => js_addr_to_u64_strict(&ctx, &v)?,
                    };
                    if begin >= finish {
                        return Err(throw_err(
                            &ctx,
                            format!("trace.start 地址范围无效: start (0x{begin:x}) >= end (0x{finish:x})"),
                        ));
                    }
                    const MAX_JS_TRACE_CAPACITY: u64 = 100_000_000;
                    const MAX_IN_MEM_CAPACITY: usize = 8_000_000;
                    let capacity_opt: Option<u64> = match opts.get::<_, Value>("capacity")? {
                        v if v.is_undefined() || v.is_null() => None,
                        v => {
                            let n = v.as_number().ok_or_else(|| {
                                throw_err(&ctx, "trace.start({ capacity }) 必须为非负整数")
                            })?;
                            let cap_u64 = require_nonneg_int(&ctx, n, "capacity")?;
                            if cap_u64 > MAX_JS_TRACE_CAPACITY {
                                return Err(throw_err(
                                    &ctx,
                                    format!(
                                        "trace capacity 超过上限 ({MAX_JS_TRACE_CAPACITY}): {cap_u64}"
                                    ),
                                ));
                            }
                            Some(cap_u64)
                        }
                    };
                    let paused: bool = match opts.get::<_, Value>("paused")? {
                        v if v.is_undefined() || v.is_null() => false,
                        v => v
                            .as_bool()
                            .ok_or_else(|| throw_err(&ctx, "trace.start({ paused }) 必须为布尔值"))?,
                    };
                    let mut h = host.try_borrow_mut().map_err(|_| {
        throw_err(
            &ctx,
            "当前处于原生/JNI 回调重入上下文，此 API 不可重入调用（请改用支持重入的 getString/getField/setField/getByteArray/newString/describeObject 等接口）",
        )
    })?;
                    let resolved_per_thread_dir = if per_thread {
                        let raw_dir = if !dir_str.is_empty() {
                            dir_str.as_str()
                        } else {
                            output.as_str()
                        };
                        if !raw_dir.is_empty() {
                            Some(resolve_script_path(&h, raw_dir))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let resolved_output_path = if !per_thread && !output.is_empty() {
                        Some(resolve_script_path(&h, &output))
                    } else {
                        None
                    };
                    let entry = h
                        .emus
                        .get_mut(emu_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                    if !entry.emu.backend_kind().supports_trace() {
                        return Err(throw_err(
                            &ctx,
                            format!(
                                "当前后端 `{}` 仅支持仿真模式，不支持 Trace 模式（Trace 仅支持 `unicorn` 后端）",
                                entry.emu.backend_kind()
                            ),
                        ));
                    }
                    // 先卸载并 finalize 旧 Tracer（兼容单线程与每线程模式），防止同一路径重复 trace.start() 时旧 Drop 截断新 mmap 触发 SIGBUS
                    trace_switches.borrow_mut().remove(&emu_id);
                    entry
                        .emu
                        .disable_per_thread_tracer()
                        .map_err(|e| throw_err(&ctx, e))?;

                    if per_thread {
                        let mode = if let Some(dir) = resolved_per_thread_dir {
                            match capacity_opt {
                                Some(c) if c > 0 => {
                                    ThreadTraceMode::directory_with_capacity(dir, c as usize)
                                }
                                _ => ThreadTraceMode::directory(dir),
                            }
                        } else {
                            let cap = capacity_opt.map(|c| c as usize).unwrap_or(262144);
                            if cap > MAX_IN_MEM_CAPACITY {
                                return Err(throw_err(
                                    &ctx,
                                    format!("纯内存模式 trace capacity 超过上限 ({MAX_IN_MEM_CAPACITY})，请指定 dir/output 目录路径"),
                                ));
                            }
                            ThreadTraceMode::in_memory(cap.max(65536))
                        };
                        let mut filter = TraceFilter::new();
                        if begin > 0 || finish < u64::MAX {
                            filter.allow_range(begin, finish);
                        }
                        entry
                            .emu
                            .enable_per_thread_tracer_with_active(mode, level, filter, !paused)
                            .map_err(|e| throw_err(&ctx, e))?;
                        entry.emu.set_trace_simd(trace_simd);
                        let switch = entry.emu.tracer_switch();
                        trace_switches.borrow_mut().insert(emu_id, switch);
                        return Ok(());
                    }

                    let cap = (capacity_opt.unwrap_or(262144) as usize).max(1024);
                    let mut tracer = if let Some(output_path) = resolved_output_path {
                        if level == TraceLevel::Full || (trace_simd && level != TraceLevel::Fast) {
                            let ext = if output_path.extension().and_then(|s| s.to_str())
                                == Some("idx")
                            {
                                output_path.with_extension("ext")
                            } else {
                                let mut os = output_path.as_os_str().to_os_string();
                                os.push(".ext");
                                PathBuf::from(os)
                            };
                            BinaryTracer::new_dual_mmap(
                                &output_path,
                                &ext,
                                cap,
                                cap.saturating_mul(2),
                                level,
                            )
                            .map_err(|e| throw_err(&ctx, e))?
                        } else {
                            let mut t = BinaryTracer::new_mmap(&output_path, cap)
                                .map_err(|e| throw_err(&ctx, e))?;
                            t.set_level(level);
                            t
                        }
                    } else {
                        if cap > MAX_IN_MEM_CAPACITY {
                            return Err(throw_err(
                                &ctx,
                                format!("纯内存模式 trace capacity 超过上限 ({MAX_IN_MEM_CAPACITY})，请指定 output 文件路径"),
                            ));
                        }
                        BinaryTracer::new_in_memory_with_level(cap, level)
                    };
                    if begin > 0 || finish < u64::MAX {
                        tracer.filter_mut().allow_range(begin, finish);
                    }
                    let switch = tracer.switch_handle();
                    entry
                        .emu
                        .set_tracer_with_active(tracer, !paused)
                        .map_err(|e| throw_err(&ctx, e))?;
                    entry.emu.set_trace_simd(trace_simd);
                    trace_switches.borrow_mut().insert(emu_id, switch);
                    Ok(())
                },
            )?,
        )?;
    }

    // traceSetSimd(emuId, enabled) -> void（支持回调内重入调用）
    {
        let host = Rc::clone(host);
        native.set(
            "traceSetSimd",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize, enabled: bool| -> rquickjs::Result<()> {
                    with_uc(&ctx, &host, emu_id, |uc| {
                        let d = uc.get_data_mut();
                        if let Some(pool) = d.thread_trace_pool.as_mut() {
                            pool.set_trace_simd(&mut d.tracer, enabled);
                        } else {
                            d.tracer.set_trace_simd(enabled);
                        }
                        Ok(())
                    })
                },
            )?,
        )?;
    }

    // traceIsSimd(emuId) -> boolean（支持回调内重入调用）
    {
        let host = Rc::clone(host);
        native.set(
            "traceIsSimd",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize| -> rquickjs::Result<bool> {
                    with_uc(&ctx, &host, emu_id, |uc| {
                        let d = uc.get_data();
                        Ok(if let Some(pool) = d.thread_trace_pool.as_ref() {
                            pool.trace_simd()
                        } else {
                            d.tracer.trace_simd()
                        })
                    })
                },
            )?,
        )?;
    }

    // traceIsPerThread(emuId) -> boolean（支持回调内重入调用）
    {
        let host = Rc::clone(host);
        native.set(
            "traceIsPerThread",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize| -> rquickjs::Result<bool> {
                    with_uc(&ctx, &host, emu_id, |uc| {
                        Ok(uc
                            .get_data()
                            .thread_trace_pool
                            .as_ref()
                            .is_some_and(|p| !p.is_detached()))
                    })
                },
            )?,
        )?;
    }

    // traceTids(emuId) -> number[]（支持回调内重入调用）
    {
        let host = Rc::clone(host);
        native.set(
            "traceTids",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize| -> rquickjs::Result<Array<'js>> {
                    let tids = with_uc(&ctx, &host, emu_id, |uc| {
                        Ok(uc
                            .get_data()
                            .thread_trace_pool
                            .as_ref()
                            .map(|p| p.tids())
                            .unwrap_or_default())
                    })?;
                    let arr = Array::new(ctx.clone())?;
                    for (i, tid) in tids.into_iter().enumerate() {
                        arr.set(i, tid as f64)?;
                    }
                    Ok(arr)
                },
            )?,
        )?;
    }

    // traceFlushThreads(emuId) -> ThreadTraceSummary[]
    {
        let host = Rc::clone(host);
        native.set(
            "traceFlushThreads",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize| -> rquickjs::Result<Array<'js>> {
                    let mut h = host.try_borrow_mut().map_err(|_| {
                        throw_err(&ctx, "当前处于原生/JNI 回调重入上下文，此 API 不可重入调用")
                    })?;
                    let entry = h
                        .emus
                        .get_mut(emu_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                    let summaries = entry
                        .emu
                        .flush_per_thread_tracers()
                        .map_err(|e| throw_err(&ctx, e))?;
                    let arr = Array::new(ctx.clone())?;
                    for (i, s) in summaries.iter().enumerate() {
                        arr.set(i, thread_summary_to_js(&ctx, s)?)?;
                    }
                    Ok(arr)
                },
            )?,
        )?;
    }

    // traceOpenThread(emuId, tid) -> TraceOpenInfo
    {
        let host = Rc::clone(host);
        native.set(
            "traceOpenThread",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize, tid_f: f64| -> rquickjs::Result<Object<'js>> {
                    let tid = require_nonneg_int(&ctx, tid_f, "tid")?;
                    let mut h = host.try_borrow_mut().map_err(|_| {
                        throw_err(&ctx, "当前处于原生/JNI 回调重入上下文，此 API 不可重入调用")
                    })?;
                    let reader = {
                        let entry = h
                            .emus
                            .get(emu_id)
                            .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                        entry
                            .emu
                            .open_thread_reader(tid)
                            .map_err(|e| throw_err(&ctx, e))?
                    };
                    register_trace_reader(&ctx, &mut h, reader)
                },
            )?,
        )?;
    }

    // traceSetActive(emuId, active) -> bool（无锁，支持在任意原生/JNI Hook 回调内安全重入）
    {
        let trace_switches = Rc::clone(&trace_switches);
        native.set(
            "traceSetActive",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize, active: bool| -> rquickjs::Result<bool> {
                    let sw = trace_switches.borrow().get(&emu_id).cloned();
                    match sw {
                        Some(switch) => Ok(switch.set_active(active)),
                        None if !active => Ok(false),
                        None => Err(throw_err(
                            &ctx,
                            "Trace 尚未启动，请先调用 emu.trace.start()（可传 { paused: true } 以暂停态待命）",
                        )),
                    }
                },
            )?,
        )?;
    }

    // traceIsActive(emuId) -> bool（无锁，支持在任意原生/JNI Hook 回调内安全重入）
    {
        let trace_switches = Rc::clone(&trace_switches);
        native.set(
            "traceIsActive",
            Function::new(ctx.clone(), move |emu_id: usize| -> bool {
                trace_switches
                    .borrow()
                    .get(&emu_id)
                    .is_some_and(|sw| sw.is_active())
            })?,
        )?;
    }

    {
        let host = Rc::clone(host);
        let trace_switches = Rc::clone(&trace_switches);
        native.set(
            "traceStop",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize| -> rquickjs::Result<Object<'js>> {
                    let mut h = host.try_borrow_mut().map_err(|_| {
        throw_err(
            &ctx,
            "当前处于原生/JNI 回调重入上下文，此 API 不可重入调用（请改用支持重入的 getString/getField/setField/getByteArray/newString/describeObject 等接口）",
        )
    })?;
                    let entry = h
                        .emus
                        .get_mut(emu_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                    if !entry.emu.backend_kind().supports_trace() {
                        return Err(throw_err(
                            &ctx,
                            format!(
                                "当前后端 `{}` 仅支持仿真模式，不支持 Trace 模式（Trace 仅支持 `unicorn` 后端）",
                                entry.emu.backend_kind()
                            ),
                        ));
                    }
                    trace_switches.borrow_mut().remove(&emu_id);
                    if entry.emu.is_per_thread_tracing_enabled() {
                        let summaries = entry
                            .emu
                            .flush_per_thread_tracers()
                            .map_err(|e| throw_err(&ctx, e))?;
                        entry
                            .emu
                            .disable_per_thread_tracer()
                            .map_err(|e| throw_err(&ctx, e))?;
                        let mut records: u64 = 0;
                        let mut ext_records: u64 = 0;
                        let mut total_insns: u64 = 0;
                        let mut dropped_insns: u64 = 0;
                        let mut dropped_ext: u64 = 0;
                        let threads_arr = Array::new(ctx.clone())?;
                        for (i, s) in summaries.iter().enumerate() {
                            records = records.saturating_add(s.recorded_insns);
                            ext_records = ext_records.saturating_add(s.ext_records);
                            total_insns = total_insns.saturating_add(s.total_insns);
                            dropped_insns = dropped_insns.saturating_add(s.dropped_insns);
                            dropped_ext = dropped_ext.saturating_add(s.dropped_ext);
                            threads_arr.set(i, thread_summary_to_js(&ctx, s)?)?;
                        }
                        let obj = Object::new(ctx.clone())?;
                        obj.set("records", records as f64)?;
                        obj.set("extRecords", ext_records as f64)?;
                        obj.set("totalInsns", total_insns as f64)?;
                        obj.set("droppedInsns", dropped_insns as f64)?;
                        obj.set("droppedExt", dropped_ext as f64)?;
                        obj.set("perThread", true)?;
                        obj.set("threads", threads_arr)?;
                        return Ok(obj);
                    }
                    entry.emu.detach_tracer().map_err(|e| throw_err(&ctx, e))?;
                    let stats = entry.emu.tracer().stats;
                    let obj = Object::new(ctx.clone())?;
                    obj.set("records", stats.recorded_insns as f64)?;
                    obj.set("extRecords", stats.recorded_ext as f64)?;
                    obj.set("totalInsns", stats.total_insns as f64)?;
                    obj.set("droppedInsns", stats.dropped_insns as f64)?;
                    obj.set("droppedExt", stats.dropped_ext as f64)?;
                    obj.set("perThread", false)?;
                    Ok(obj)
                },
            )?,
        )?;
    }

    // ---- .rtape 持久化多检查点磁带 API ----
    {
        let host = Rc::clone(host);
        native.set(
            "emuSaveTape",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      path: String,
                      label: Option<String>|
                      -> rquickjs::Result<Object<'js>> {
                    let mut h = host.try_borrow_mut().map_err(|_| {
                        throw_err(&ctx, "当前处于原生/JNI 回调重入上下文，不可执行磁带录制")
                    })?;
                    let entry = h
                        .emus
                        .get_mut(emu_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                    let nh = Rc::clone(&entry.native_hooks);
                    if let Some(uc) = entry.emu.try_uc_mut() {
                        nh.borrow().temporarily_restore_replace_insns(uc);
                    }
                    let res = entry
                        .emu
                        .save_tape(&path, label.unwrap_or_else(|| "base".to_string()));
                    if let Some(uc) = entry.emu.try_uc_mut() {
                        nh.borrow().reapply_replace_ret_insns(uc);
                    }
                    let summary = res.map_err(|e| throw_err(&ctx, e))?;
                    tape_summary_to_js(&ctx, &summary)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "emuCheckpointTape",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      path: String,
                      label: Option<String>|
                      -> rquickjs::Result<Object<'js>> {
                    let mut h = host.try_borrow_mut().map_err(|_| {
                        throw_err(&ctx, "当前处于原生/JNI 回调重入上下文，不可追加磁带检查点")
                    })?;
                    let entry = h
                        .emus
                        .get_mut(emu_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                    let nh = Rc::clone(&entry.native_hooks);
                    if let Some(uc) = entry.emu.try_uc_mut() {
                        nh.borrow().temporarily_restore_replace_insns(uc);
                    }
                    let res = entry
                        .emu
                        .append_tape_checkpoint(&path, label.unwrap_or_default());
                    if let Some(uc) = entry.emu.try_uc_mut() {
                        nh.borrow().reapply_replace_ret_insns(uc);
                    }
                    let info = res.map_err(|e| throw_err(&ctx, e))?;
                    tape_checkpoint_to_js(&ctx, &info)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        let handles_table = Rc::clone(handles_table);
        native.set(
            "emuLoadTape",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      path: String,
                      checkpoint: Option<String>,
                      backend_name: Option<String>,
                      search_paths: Option<Vec<String>>|
                      -> rquickjs::Result<Object<'js>> {
                    let backend_kind: BackendKind = match backend_name.as_deref() {
                        Some(s) if !s.trim().is_empty() => {
                            s.parse().map_err(|e| throw_err(&ctx, e))?
                        }
                        _ => BackendKind::Unicorn,
                    };
                    let selector = match checkpoint.as_deref() {
                        Some(s) => TapeSelector::parse(s),
                        None => TapeSelector::Latest,
                    };
                    let hooks = Rc::new(RefCell::new(JsHookTable::default()));
                    let native_hooks = Rc::new(RefCell::new(JsNativeHookTable::default()));
                    let mut builder = AndroidEmulator::builder()
                        .backend(backend_kind)
                        .jni_handler(Box::new(JsJniHandler::new(Rc::clone(&hooks))));
                    if let Some(paths) = search_paths {
                        for p in paths {
                            builder = builder.add_search_path(p);
                        }
                    }
                    let (emu, info) =
                        AndroidEmulator::from_tape_with_builder(&path, &selector, builder)
                            .map_err(|e| throw_err(&ctx, e))?;
                    {
                        let mut hb = hooks.borrow_mut();
                        hb.diag = emu.diag().clone();
                        hb.breadcrumbs = emu.breadcrumbs().clone();
                    }
                    let loaded_mods: Vec<Option<LoadedModule>> =
                        emu.linker().all_modules().into_iter().map(Some).collect();
                    let modules = Rc::new(RefCell::new(loaded_mods));
                    let mut h = host.try_borrow_mut().map_err(|_| {
                        throw_err(&ctx, "当前处于重入回调上下文，不可创建新模拟器实例")
                    })?;
                    let id = h.emus.len();
                    handles_table.borrow_mut().push(EmuSharedHandles {
                        jni_hooks: Rc::clone(&hooks),
                        native_hooks: Rc::clone(&native_hooks),
                        modules: Rc::clone(&modules),
                    });
                    h.emus.push(EmuEntry {
                        emu,
                        hooks,
                        native_hooks,
                        modules,
                        snapshots: Vec::new(),
                    });
                    let out = Object::new(ctx.clone())?;
                    out.set("emuId", id)?;
                    out.set("checkpoint", tape_checkpoint_to_js(&ctx, &info)?)?;
                    Ok(out)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "emuSeekTape",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      path: String,
                      checkpoint: Option<String>|
                      -> rquickjs::Result<Object<'js>> {
                    let selector = match checkpoint.as_deref() {
                        Some(s) => TapeSelector::parse(s),
                        None => TapeSelector::Latest,
                    };
                    let mut h = host.try_borrow_mut().map_err(|_| {
                        throw_err(&ctx, "当前处于重入回调上下文，不可执行磁带倒带/快进")
                    })?;
                    let entry = h
                        .emus
                        .get_mut(emu_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                    let info = entry
                        .emu
                        .seek_tape_file(&path, &selector)
                        .map_err(|e| throw_err(&ctx, e))?;
                    let nh = Rc::clone(&entry.native_hooks);
                    if let Some(uc) = entry.emu.try_uc_mut() {
                        nh.borrow().sync_after_tape_seek(uc);
                    }
                    // 就地同步已存在 mod._id 槽位（保留句柄稳定性），卸载的置 None，新增的追加到末尾
                    let synced = entry.emu.linker().all_modules();
                    let mut mods = entry.modules.borrow_mut();
                    for slot in mods.iter_mut() {
                        if let Some(existing) = slot.as_ref() {
                            if let Some(fresh) = synced.iter().find(|m| {
                                m.name == existing.name && m.base_addr == existing.base_addr
                            }) {
                                *slot = Some(fresh.clone());
                            } else {
                                *slot = None;
                            }
                        }
                    }
                    for lm in synced {
                        if !mods.iter().any(|slot| {
                            slot.as_ref()
                                .is_some_and(|m| m.name == lm.name && m.base_addr == lm.base_addr)
                        }) {
                            mods.push(Some(lm));
                        }
                    }
                    tape_checkpoint_to_js(&ctx, &info)
                },
            )?,
        )?;
    }

    native.set(
        "emuInspectTape",
        Function::new(
            ctx.clone(),
            move |ctx: Ctx<'js>, path: String| -> rquickjs::Result<Object<'js>> {
                let summary = Tape::inspect_file(&path).map_err(|e| throw_err(&ctx, e))?;
                tape_summary_to_js(&ctx, &summary)
            },
        )?,
    )?;

    // ---- 二期 .rtape 确定性时间旅行录制与回放 API ----
    {
        let host = Rc::clone(host);
        native.set(
            "emuRecordStart",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>,
                      emu_id: usize,
                      kf_interval: f64,
                      max_insns: f64,
                      capture_jni: bool|
                      -> rquickjs::Result<()> {
                    let keyframe_interval = require_nonneg_int(&ctx, kf_interval, "keyframeInterval")?;
                    let max_insns = require_nonneg_int(&ctx, max_insns, "maxInsns")?;
                    let mut h = host.try_borrow_mut().map_err(|_| {
                        throw_err(&ctx, "当前处于重入回调上下文，不可启动时间旅行录制")
                    })?;
                    let entry = h
                        .emus
                        .get_mut(emu_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                    if entry.native_hooks.borrow().has_mutating_hooks() {
                        return Err(throw_err(
                            &ctx,
                            "当前存在活跃的 JS Native Hook（replace/attach/code/syscall），离线回放无法复现其副作用且 replace 补丁会写入代码页；请先移除相关 Hook 再开启时间旅行录制",
                        ));
                    }
                    let cfg = RecordConfig {
                        keyframe_interval,
                        max_insns,
                        capture_jni,
                    };
                    entry
                        .emu
                        .start_time_travel_record(cfg)
                        .map_err(|e| throw_err(&ctx, e))
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "emuRecordBookmark",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize, label: String| -> rquickjs::Result<f64> {
                    let h = host.try_borrow().map_err(|_| {
                        throw_err(&ctx, "当前处于重入回调上下文，不可打时间旅行书签")
                    })?;
                    let entry = h
                        .emus
                        .get(emu_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                    let insn = entry
                        .emu
                        .record_bookmark(label)
                        .map_err(|e| throw_err(&ctx, e))?;
                    Ok(insn as f64)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "emuRecordInsns",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize| -> rquickjs::Result<f64> {
                    let h = host.try_borrow().map_err(|_| {
                        throw_err(&ctx, "当前处于重入回调上下文，不可查询录制指令数")
                    })?;
                    let entry = h
                        .emus
                        .get(emu_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                    Ok(entry.emu.recorded_insns() as f64)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "emuRecordIsRecording",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize| -> rquickjs::Result<bool> {
                    let h = host
                        .try_borrow()
                        .map_err(|_| throw_err(&ctx, "当前处于重入回调上下文，不可查询录制状态"))?;
                    let entry = h
                        .emus
                        .get(emu_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                    Ok(entry.emu.is_time_travel_recording())
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "emuRecordStop",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      path: String|
                      -> rquickjs::Result<Object<'js>> {
                    let mut h = host.try_borrow_mut().map_err(|_| {
                        throw_err(&ctx, "当前处于重入回调上下文，不可停止时间旅行录制")
                    })?;
                    let entry = h
                        .emus
                        .get_mut(emu_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                    let summary = entry
                        .emu
                        .stop_time_travel_record(&path)
                        .map_err(|e| throw_err(&ctx, e))?;
                    tape_summary_to_js(&ctx, &summary)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "ttOpen",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, path: String| -> rquickjs::Result<Object<'js>> {
                    let player = TimeTravelPlayer::open(&path).map_err(|e| throw_err(&ctx, e))?;
                    let start_insn = player.start_insn();
                    let total_insns = player.total_insns();
                    let keyframes = player.tape().len();
                    let bms_vec = player.bookmarks().to_vec();
                    let mods_vec = player.emu().linker().all_modules();
                    let mut h = host.try_borrow_mut().map_err(|_| {
                        throw_err(&ctx, "当前处于重入回调上下文，不可打开时间旅行会话")
                    })?;
                    let tt_id = h.time_travels.len();
                    h.time_travels.push(Some(player));

                    let out = Object::new(ctx.clone())?;
                    out.set("ttId", tt_id)?;
                    out.set("startInsn", start_insn as f64)?;
                    out.set("totalInsns", total_insns as f64)?;
                    out.set("keyframes", keyframes as f64)?;
                    let bms = Array::new(ctx.clone())?;
                    for (i, (ins, lbl)) in bms_vec.iter().enumerate() {
                        let b = Object::new(ctx.clone())?;
                        b.set("insn", *ins as f64)?;
                        b.set("label", lbl.as_str())?;
                        bms.set(i, b)?;
                    }
                    out.set("bookmarks", bms)?;
                    let mods = Array::new(ctx.clone())?;
                    for (i, m) in mods_vec.iter().enumerate() {
                        let mo = Object::new(ctx.clone())?;
                        mo.set("name", m.name.as_str())?;
                        mo.set("base", m.base_addr as f64)?;
                        mo.set("baseHex", format!("0x{:x}", m.base_addr))?;
                        mo.set("size", m.image_size as f64)?;
                        mods.set(i, mo)?;
                    }
                    out.set("modules", mods)?;
                    Ok(out)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "ttClose",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, tt_id: usize| -> rquickjs::Result<bool> {
                    let mut h = host
                        .try_borrow_mut()
                        .map_err(|_| throw_err(&ctx, "不可重入"))?;
                    if let Some(slot) = h.time_travels.get_mut(tt_id) {
                        Ok(slot.take().is_some())
                    } else {
                        Ok(false)
                    }
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "ttCurrentInsn",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, tt_id: usize| -> rquickjs::Result<f64> {
                    let h = host.try_borrow().map_err(|_| throw_err(&ctx, "不可重入"))?;
                    let p = get_tt(&ctx, &h, tt_id)?;
                    Ok(p.current_insn() as f64)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "ttIsLiveForked",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, tt_id: usize| -> rquickjs::Result<bool> {
                    let h = host.try_borrow().map_err(|_| throw_err(&ctx, "不可重入"))?;
                    let p = get_tt(&ctx, &h, tt_id)?;
                    Ok(p.is_live_forked())
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "ttSeekInsn",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, tt_id: usize, insn: f64| -> rquickjs::Result<Object<'js>> {
                    let target = require_nonneg_int(&ctx, insn, "target insn")?;
                    let mut h = host
                        .try_borrow_mut()
                        .map_err(|_| throw_err(&ctx, "不可重入"))?;
                    let p = get_tt_mut(&ctx, &mut h, tt_id)?;
                    let stop = p.seek_insn(target).map_err(|e| throw_err(&ctx, e))?;
                    tt_stop_to_js(&ctx, p, &stop)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "ttSeekBookmark",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      tt_id: usize,
                      label: String|
                      -> rquickjs::Result<Object<'js>> {
                    let mut h = host
                        .try_borrow_mut()
                        .map_err(|_| throw_err(&ctx, "不可重入"))?;
                    let p = get_tt_mut(&ctx, &mut h, tt_id)?;
                    let stop = p.seek_bookmark(&label).map_err(|e| throw_err(&ctx, e))?;
                    tt_stop_to_js(&ctx, p, &stop)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "ttStep",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, tt_id: usize, delta: f64| -> rquickjs::Result<Object<'js>> {
                    if !delta.is_finite() || delta.fract() != 0.0 {
                        return Err(throw_err(&ctx, "delta 必须为有限整数"));
                    }
                    let mut h = host
                        .try_borrow_mut()
                        .map_err(|_| throw_err(&ctx, "不可重入"))?;
                    let p = get_tt_mut(&ctx, &mut h, tt_id)?;
                    let stop = if delta == 0.0 {
                        p.seek_insn(p.current_insn())
                    } else if delta < 0.0 {
                        p.step_backward((-delta) as u64)
                    } else {
                        p.step_forward(delta as u64)
                    }
                    .map_err(|e| throw_err(&ctx, e))?;
                    tt_stop_to_js(&ctx, p, &stop)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "ttFindMemAccess",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      tt_id: usize,
                      addr_val: Value<'js>,
                      len: f64,
                      kind: String,
                      backward: bool|
                      -> rquickjs::Result<Value<'js>> {
                    let addr = js_addr_to_u64_strict(&ctx, &addr_val)?;
                    let len_u64 = require_nonneg_int(&ctx, len, "len")?;
                    if len_u64 == 0 {
                        return Err(throw_err(&ctx, "len 必须为正整数 (>= 1)"));
                    }
                    let wk = parse_watch_kind(&ctx, &kind)?;
                    let mut h = host
                        .try_borrow_mut()
                        .map_err(|_| throw_err(&ctx, "不可重入"))?;
                    let p = get_tt_mut(&ctx, &mut h, tt_id)?;
                    let res = if backward {
                        p.find_prev_mem_access(addr, len_u64, wk)
                    } else {
                        p.find_next_mem_access(addr, len_u64, wk)
                    }
                    .map_err(|e| throw_err(&ctx, e))?;
                    match res {
                        Some(hit) => Ok(tt_watch_hit_to_js(&ctx, p, &hit)?.into_value()),
                        None => Ok(Value::new_null(ctx.clone())),
                    }
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "ttRegs",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, tt_id: usize| -> rquickjs::Result<Object<'js>> {
                    let h = host.try_borrow().map_err(|_| throw_err(&ctx, "不可重入"))?;
                    let p = get_tt(&ctx, &h, tt_id)?;
                    let ordered = p.snapshot_regs_ordered().map_err(|e| throw_err(&ctx, e))?;
                    let obj = Object::new(ctx.clone())?;
                    for (k, v) in ordered {
                        obj.set(k.as_str(), v as f64)?;
                    }
                    Ok(obj)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "ttMemReadBytes",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      tt_id: usize,
                      addr_val: Value<'js>,
                      len_f: f64|
                      -> rquickjs::Result<TypedArray<'js, u8>> {
                    let addr = js_addr_to_u64_strict(&ctx, &addr_val)?;
                    let len_u64 = require_nonneg_int(&ctx, len_f, "len")?;
                    let len = usize::try_from(len_u64)
                        .map_err(|_| throw_err(&ctx, "len 超出平台范围"))?;
                    let h = host.try_borrow().map_err(|_| throw_err(&ctx, "不可重入"))?;
                    let p = get_tt(&ctx, &h, tt_id)?;
                    let bytes = p
                        .emu()
                        .cpu()
                        .mem_read_as_vec(addr, len)
                        .map_err(|e| throw_err(&ctx, e))?;
                    TypedArray::new(ctx.clone(), bytes)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "ttVerifyDeterminism",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, tt_id: usize| -> rquickjs::Result<Object<'js>> {
                    let mut h = host
                        .try_borrow_mut()
                        .map_err(|_| throw_err(&ctx, "不可重入"))?;
                    let p = get_tt_mut(&ctx, &mut h, tt_id)?;
                    let verified = p.verify_determinism().map_err(|e| throw_err(&ctx, e))?;
                    let out = Object::new(ctx.clone())?;
                    out.set("verifiedKeyframes", verified as f64)?;
                    Ok(out)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "ttTraceSlice",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, tt_id: usize, opts: Object<'js>| -> rquickjs::Result<Object<'js>> {
                    let start_val = opts.get::<_, Value<'js>>("startInsn")?;
                    if start_val.is_undefined() || start_val.is_null() {
                        return Err(throw_err(&ctx, "tt.traceSlice 缺少必需参数 startInsn"));
                    }
                    let start_insn = js_addr_to_u64_strict(&ctx, &start_val)?;
                    let end_val = opts.get::<_, Value<'js>>("endInsn")?;
                    if end_val.is_undefined() || end_val.is_null() {
                        return Err(throw_err(&ctx, "tt.traceSlice 缺少必需参数 endInsn"));
                    }
                    let end_insn = js_addr_to_u64_strict(&ctx, &end_val)?;

                    let level_str: String = match opts.get::<_, Value<'js>>("level")? {
                        v if v.is_undefined() || v.is_null() => "full".to_string(),
                        v => v
                            .as_string()
                            .and_then(|s| s.to_string().ok())
                            .ok_or_else(|| {
                                throw_err(&ctx, "tt.traceSlice({ level }) 必须为字符串")
                            })?,
                    };
                    let level = parse_trace_level(&ctx, &level_str)?;

                    let trace_simd: bool = match opts.get::<_, Value<'js>>("traceSimd")? {
                        v if v.is_undefined() || v.is_null() => false,
                        v => v.as_bool().ok_or_else(|| {
                            throw_err(&ctx, "tt.traceSlice({ traceSimd }) 必须为布尔值")
                        })?,
                    };
                    let per_thread: bool = match opts.get::<_, Value<'js>>("perThread")? {
                        v if v.is_undefined() || v.is_null() => false,
                        v => v.as_bool().ok_or_else(|| {
                            throw_err(&ctx, "tt.traceSlice({ perThread }) 必须为布尔值")
                        })?,
                    };
                    let open_opt: Option<bool> = match opts.get::<_, Value<'js>>("open")? {
                        v if v.is_undefined() || v.is_null() => None,
                        v => Some(v.as_bool().ok_or_else(|| {
                            throw_err(&ctx, "tt.traceSlice({ open }) 必须为布尔值")
                        })?),
                    };

                    let out_dir_raw: Option<String> = match opts.get::<_, Value<'js>>("outDir")? {
                        v if v.is_undefined() || v.is_null() => None,
                        v => {
                            let s = v
                                .as_string()
                                .and_then(|js| js.to_string().ok())
                                .ok_or_else(|| {
                                    throw_err(&ctx, "tt.traceSlice({ outDir }) 必须为非空字符串")
                                })?;
                            if s.trim().is_empty() {
                                return Err(throw_err(
                                    &ctx,
                                    "tt.traceSlice({ outDir }) 不能为空字符串",
                                ));
                            }
                            Some(s)
                        }
                    };
                    let out_rtrace_raw: Option<String> =
                        match opts.get::<_, Value<'js>>("outRtrace")? {
                            v if v.is_undefined() || v.is_null() => None,
                            v => {
                                let s = v
                                    .as_string()
                                    .and_then(|js| js.to_string().ok())
                                    .ok_or_else(|| {
                                        throw_err(
                                            &ctx,
                                            "tt.traceSlice({ outRtrace }) 必须为非空字符串",
                                        )
                                    })?;
                                if s.trim().is_empty() {
                                    return Err(throw_err(
                                        &ctx,
                                        "tt.traceSlice({ outRtrace }) 不能为空字符串",
                                    ));
                                }
                                Some(s)
                            }
                        };

                    let mut filter = TraceFilter::new();
                    let start_addr_v = opts.get::<_, Value<'js>>("start")?;
                    let end_addr_v = opts.get::<_, Value<'js>>("end")?;
                    let has_start = !start_addr_v.is_undefined() && !start_addr_v.is_null();
                    let has_end = !end_addr_v.is_undefined() && !end_addr_v.is_null();
                    if has_start || has_end {
                        let lo = if has_start {
                            js_addr_to_u64_strict(&ctx, &start_addr_v)?
                        } else {
                            0
                        };
                        let hi = if has_end {
                            js_addr_to_u64_strict(&ctx, &end_addr_v)?
                        } else {
                            u64::MAX
                        };
                        if lo >= hi {
                            return Err(throw_err(
                                &ctx,
                                format!("tt.traceSlice 地址范围无效: start (0x{lo:x}) >= end (0x{hi:x})"),
                            ));
                        }
                        filter.allow_range(lo, hi);
                    }
                    let allow_ranges_v = opts.get::<_, Value<'js>>("allowRanges")?;
                    if !allow_ranges_v.is_undefined() && !allow_ranges_v.is_null() {
                        let arr = allow_ranges_v.into_array().ok_or_else(|| {
                            throw_err(
                                &ctx,
                                "tt.traceSlice({ allowRanges }) 必须为 [start, end] 二元组数组",
                            )
                        })?;
                        for i in 0..arr.len() {
                            let item: Value<'js> = arr.get(i)?;
                            let pair = item.into_array().ok_or_else(|| {
                                throw_err(
                                    &ctx,
                                    "tt.traceSlice allowRanges 每个元素必须为 [start, end] 数组",
                                )
                            })?;
                            if pair.len() < 2 {
                                return Err(throw_err(
                                    &ctx,
                                    "tt.traceSlice allowRanges 每个元素必须包含 2 个地址 [start, end]",
                                ));
                            }
                            let lo_v: Value<'js> = pair.get(0)?;
                            let hi_v: Value<'js> = pair.get(1)?;
                            let lo = js_addr_to_u64_strict(&ctx, &lo_v)?;
                            let hi = js_addr_to_u64_strict(&ctx, &hi_v)?;
                            if lo >= hi {
                                return Err(throw_err(
                                    &ctx,
                                    format!(
                                        "tt.traceSlice allowRanges[{i}] 无效: start (0x{lo:x}) >= end (0x{hi:x})"
                                    ),
                                ));
                            }
                            filter.allow_range(lo, hi);
                        }
                    }

                    let slice_opts = TraceSliceOptions {
                        level,
                        filter: (!filter.is_empty()).then_some(filter),
                        trace_simd,
                    };

                    let mut h = host.try_borrow_mut().map_err(|_| throw_err(&ctx, "不可重入"))?;
                    let out_dir_path = out_dir_raw.as_deref().map(|s| resolve_script_path(&h, s));
                    let out_rtrace_path =
                        out_rtrace_raw.as_deref().map(|s| resolve_script_path(&h, s));

                    if per_thread {
                        if out_dir_path.is_some() || out_rtrace_path.is_some() {
                            let mut temp_guard = TempDirGuard(None);
                            let target_dir = if let Some(ref d) = out_dir_path {
                                d.clone()
                            } else {
                                let tmp = make_temp_slice_dir();
                                temp_guard.0 = Some(tmp.clone());
                                tmp
                            };
                            let summary = {
                                let p = get_tt_mut(&ctx, &mut h, tt_id)?;
                                p.trace_slice_per_thread_to_dir(
                                    start_insn,
                                    end_insn,
                                    &slice_opts,
                                    &target_dir,
                                )
                                .map_err(|e| throw_err(&ctx, e))?
                            };
                            if let Some(ref rp) = out_rtrace_path {
                                TraceArchive::pack_thread_dir(
                                    &summary.out_dir,
                                    rp,
                                    &TraceArchivePackOptions::default(),
                                )
                                .map_err(|e| throw_err(&ctx, e))?;
                            }
                            let removed_temp = temp_guard.0.is_some();
                            drop(temp_guard);

                            let out = Object::new(ctx.clone())?;
                            out.set("startInsn", summary.start_insn as f64)?;
                            out.set("endInsn", summary.end_insn as f64)?;
                            out.set("perThread", true)?;
                            if !removed_temp {
                                out.set("outDir", summary.out_dir.to_string_lossy().as_ref())?;
                            } else {
                                out.set("outDir", Value::new_null(ctx.clone()))?;
                            }
                            if let Some(ref rp) = out_rtrace_path {
                                out.set("rtracePath", rp.to_string_lossy().as_ref())?;
                            } else {
                                out.set("rtracePath", Value::new_null(ctx.clone()))?;
                            }
                            let threads_arr = Array::new(ctx.clone())?;
                            for (i, t) in summary.threads.iter().enumerate() {
                                let mut t_clean = t.clone();
                                if removed_temp {
                                    t_clean.idx_path = None;
                                    t_clean.ext_path = None;
                                }
                                threads_arr.set(i, thread_summary_to_js(&ctx, &t_clean)?)?;
                            }
                            out.set("threads", threads_arr)?;

                            if open_opt.unwrap_or(false) {
                                let open_source = if !removed_temp {
                                    summary.out_dir.as_path()
                                } else {
                                    out_rtrace_path
                                        .as_deref()
                                        .expect("outRtrace must exist when temp dir used")
                                };
                                let open_infos = Array::new(ctx.clone())?;
                                for (i, t) in summary.threads.iter().enumerate() {
                                    let reader = TraceReader::open_with_tid(
                                        open_source,
                                        None,
                                        Some(t.tid),
                                    )
                                    .map_err(|e| throw_err(&ctx, e))?;
                                    let info_obj = register_trace_reader(&ctx, &mut h, reader)?;
                                    let entry = Object::new(ctx.clone())?;
                                    entry.set("tid", t.tid as f64)?;
                                    entry.set("info", info_obj)?;
                                    open_infos.set(i, entry)?;
                                }
                                out.set("_threadOpenInfos", open_infos)?;
                            }
                            return Ok(out);
                        }

                        // Per-thread in-memory mode
                        let (clamped_start, clamped_end, map) = {
                            let p = get_tt_mut(&ctx, &mut h, tt_id)?;
                            let tape_start = p.start_insn();
                            let tape_end = p.event_log().end_insn;
                            let map = p
                                .trace_slice_per_thread_in_memory(
                                    start_insn,
                                    end_insn,
                                    &slice_opts,
                                )
                                .map_err(|e| throw_err(&ctx, e))?;
                            (
                                start_insn.clamp(tape_start, tape_end),
                                end_insn.clamp(tape_start, tape_end),
                                map,
                            )
                        };
                        let out = Object::new(ctx.clone())?;
                        out.set("startInsn", clamped_start as f64)?;
                        out.set("endInsn", clamped_end as f64)?;
                        out.set("perThread", true)?;
                        out.set("outDir", Value::new_null(ctx.clone()))?;
                        out.set("rtracePath", Value::new_null(ctx.clone()))?;

                        let threads_arr = Array::new(ctx.clone())?;
                        let should_open = open_opt.unwrap_or(true);
                        let open_infos = if should_open {
                            Some(Array::new(ctx.clone())?)
                        } else {
                            None
                        };
                        for (i, (tid, tracer)) in map.into_iter().enumerate() {
                            let summary = ThreadTraceSummary {
                                tid,
                                idx_path: None,
                                ext_path: None,
                                total_insns: tracer.stats.total_insns,
                                recorded_insns: tracer.stats.recorded_insns,
                                dropped_insns: tracer.stats.dropped_insns,
                                ext_records: tracer.stats.recorded_ext,
                                dropped_ext: tracer.stats.dropped_ext,
                            };
                            threads_arr.set(i, thread_summary_to_js(&ctx, &summary)?)?;
                            if let Some(ref infos_arr) = open_infos {
                                let ext_opt = (tracer.level() != TraceLevel::Fast)
                                    .then_some(tracer.ext_records());
                                let reader = TraceReader::from_records(
                                    tracer.records(),
                                    ext_opt,
                                    tracer.modules().to_vec(),
                                );
                                let info_obj = register_trace_reader(&ctx, &mut h, reader)?;
                                let entry = Object::new(ctx.clone())?;
                                entry.set("tid", tid as f64)?;
                                entry.set("info", info_obj)?;
                                infos_arr.set(i, entry)?;
                            }
                        }
                        out.set("threads", threads_arr)?;
                        if let Some(infos_arr) = open_infos {
                            out.set("_threadOpenInfos", infos_arr)?;
                        }
                        return Ok(out);
                    }

                    // Single-thread mode (b): outDir or outRtrace
                    if out_dir_path.is_some() || out_rtrace_path.is_some() {
                        let mut temp_guard = TempDirGuard(None);
                        let target_dir = if let Some(ref d) = out_dir_path {
                            d.clone()
                        } else {
                            let tmp = make_temp_slice_dir();
                            temp_guard.0 = Some(tmp.clone());
                            tmp
                        };
                        let summary = {
                            let p = get_tt_mut(&ctx, &mut h, tt_id)?;
                            p.trace_slice_to_dir_with_options(
                                start_insn,
                                end_insn,
                                &slice_opts,
                                &target_dir,
                            )
                            .map_err(|e| throw_err(&ctx, e))?
                        };
                        if let Some(ref rp) = out_rtrace_path {
                            TraceArchive::pack(
                                &summary.idx_path,
                                summary.ext_path.as_deref(),
                                rp,
                                &TraceArchivePackOptions::default(),
                            )
                            .map_err(|e| throw_err(&ctx, e))?;
                        }
                        let removed_temp = temp_guard.0.is_some();
                        drop(temp_guard);

                        let out = Object::new(ctx.clone())?;
                        out.set("startInsn", summary.start_insn as f64)?;
                        out.set("endInsn", summary.end_insn as f64)?;
                        out.set("perThread", false)?;
                        if !removed_temp {
                            out.set("outDir", target_dir.to_string_lossy().as_ref())?;
                            out.set("idxPath", summary.idx_path.to_string_lossy().as_ref())?;
                            if let Some(ref ep) = summary.ext_path {
                                out.set("extPath", ep.to_string_lossy().as_ref())?;
                            } else {
                                out.set("extPath", Value::new_null(ctx.clone()))?;
                            }
                        } else {
                            out.set("outDir", Value::new_null(ctx.clone()))?;
                            out.set("idxPath", Value::new_null(ctx.clone()))?;
                            out.set("extPath", Value::new_null(ctx.clone()))?;
                        }
                        if let Some(ref rp) = out_rtrace_path {
                            out.set("rtracePath", rp.to_string_lossy().as_ref())?;
                        } else {
                            out.set("rtracePath", Value::new_null(ctx.clone()))?;
                        }
                        out.set("recordedInsns", summary.recorded_insns as f64)?;
                        out.set("extRecords", summary.ext_records as f64)?;

                        if open_opt.unwrap_or(false) {
                            let reader = if !removed_temp {
                                TraceReader::open(&summary.idx_path, summary.ext_path.as_deref())
                            } else {
                                let rp = out_rtrace_path
                                    .as_deref()
                                    .expect("outRtrace must exist when temp dir used");
                                TraceReader::open(rp, None)
                            }
                            .map_err(|e| throw_err(&ctx, e))?;
                            let info_obj = register_trace_reader(&ctx, &mut h, reader)?;
                            out.set("_traceOpenInfo", info_obj)?;
                        }
                        return Ok(out);
                    }

                    // Single-thread mode (c): in-memory
                    let (clamped_start, clamped_end, tracer) = {
                        let p = get_tt_mut(&ctx, &mut h, tt_id)?;
                        let tape_start = p.start_insn();
                        let tape_end = p.event_log().end_insn;
                        let tracer = p
                            .trace_slice_in_memory_with_options(start_insn, end_insn, &slice_opts)
                            .map_err(|e| throw_err(&ctx, e))?;
                        (
                            start_insn.clamp(tape_start, tape_end),
                            end_insn.clamp(tape_start, tape_end),
                            tracer,
                        )
                    };
                    let recorded_insns = tracer.stats.recorded_insns;
                    let ext_records = tracer.stats.recorded_ext;
                    let out = Object::new(ctx.clone())?;
                    out.set("startInsn", clamped_start as f64)?;
                    out.set("endInsn", clamped_end as f64)?;
                    out.set("perThread", false)?;
                    out.set("recordedInsns", recorded_insns as f64)?;
                    out.set("extRecords", ext_records as f64)?;
                    if open_opt.unwrap_or(true) {
                        let ext_opt = (tracer.level() != TraceLevel::Fast)
                            .then_some(tracer.ext_records());
                        let reader = TraceReader::from_records(
                            tracer.records(),
                            ext_opt,
                            tracer.modules().to_vec(),
                        );
                        let info_obj = register_trace_reader(&ctx, &mut h, reader)?;
                        out.set("_traceOpenInfo", info_obj)?;
                    }
                    Ok(out)
                },
            )?,
        )?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::backend::BackendWithData;
    use crate::script::JsSession;
    use crate::{AndroidEmulator, CpuBackend, RecordConfig};
    use unicorn_engine::unicorn_const::Prot;

    #[test]
    fn test_js_empty_half_open_filter_ranges_rejected() {
        let work = std::env::temp_dir().join(format!(
            "runidbg_js_range_unit_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&work).unwrap();
        let tape_path = work.join("tiny.rtape");

        // Record a tiny tape for tt.traceSlice validation
        {
            let mut emu = AndroidEmulator::builder().build().expect("build emu");
            let code_base = 0x4000_0000u64;
            {
                let mut mem = std::mem::replace(
                    &mut emu.cpu_mut().get_data_mut().mem,
                    crate::memory::MemoryManager::new(0, 0),
                );
                mem.map_labeled(
                    emu.cpu_mut(),
                    code_base,
                    0x1000,
                    Prot::READ | Prot::EXEC,
                    "[test:code]",
                    0,
                )
                .unwrap();
                emu.cpu_mut().get_data_mut().mem = mem;
            }
            let code = crate::good64::assemble("mov x0, #7\nret", code_base).unwrap();
            emu.cpu_mut().mem_write(code_base, &code).unwrap();
            emu.start_time_travel_record(RecordConfig {
                keyframe_interval: 16,
                max_insns: 0,
                capture_jni: false,
            })
            .unwrap();
            assert_eq!(emu.call_address(code_base, &[]).unwrap(), 7);
            emu.stop_time_travel_record(&tape_path).unwrap();
        }

        let session = JsSession::new(&[], &work, true).expect("JsSession::new");
        let tape_json = format!("{:?}", tape_path.to_string_lossy().as_ref());
        let script = format!(
            r#"
            function assertThrows(fn, label) {{
                let threw = false;
                try {{ fn(); }} catch (e) {{ threw = true; }}
                if (!threw) throw new Error("expected throw: " + label);
            }}
            const emu = Emu.create();
            assertThrows(() => emu.trace.start({{ start: 0x1000, end: 0x1000 }}), "trace.start start==end");
            assertThrows(() => emu.trace.start({{ start: 0x2000, end: 0x1000 }}), "trace.start start>end");

            const tt = Emu.openTimeTravel({tape_json});
            assertThrows(() => tt.traceSlice({{ startInsn: 0, endInsn: 2, start: 0x1000, end: 0x1000 }}), "tt.traceSlice start==end");
            assertThrows(() => tt.traceSlice({{ startInsn: 0, endInsn: 2, allowRanges: [[0x1000, 0x1000]] }}), "tt.traceSlice allowRanges start==end");
            tt.close();
            "#
        );
        session.eval_source(&script).expect("js range assertions");
        let _ = std::fs::remove_dir_all(&work);
    }
}
