use std::cell::RefCell;
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use rquickjs::{Array, Ctx, Function, Object, Persistent, TypedArray, Value};

use crate::backend::{BackendKind, CpuBackend};
use crate::emulator::DEFAULT_HEAP_BASE;
use crate::AndroidEmulator;

use super::super::hooks::JsNativeHookTable;
use super::super::jni_bridge::{JsCtxGuard, JsHookTable, JsJniHandler};
use super::super::{EmuEntry, SharedHost, SharedLogSink};
use super::helpers::{throw_err, with_uc};
use super::{get_emu_handles, EmuSharedHandles, SharedHandlesTable};

pub(super) fn register_emu_core<'js>(
    ctx: &Ctx<'js>,
    globals: &Object<'js>,
    native: &Object<'js>,
    host: &SharedHost,
    handles_table: &SharedHandlesTable,
    log_sink: &SharedLogSink,
    cli_args: &[String],
) -> rquickjs::Result<()> {
    // 全局 args 数组
    let js_args = Array::new(ctx.clone())?;
    for (i, a) in cli_args.iter().enumerate() {
        js_args.set(i, a.as_str())?;
    }
    globals.set("args", js_args)?;

    // print(level, msg)
    {
        let sink = Rc::clone(log_sink);
        native.set(
            "print",
            Function::new(ctx.clone(), move |level: String, msg: String| {
                if sink.capture {
                    sink.buf.borrow_mut().push(format!("[{level}] {msg}"));
                } else {
                    match level.as_str() {
                        "warn" | "error" => eprintln!("{msg}"),
                        _ => println!("{msg}"),
                    }
                }
            })?,
        )?;
    }

    // emuCompiledBackends() -> string[]
    native.set(
        "emuCompiledBackends",
        Function::new(ctx.clone(), move || -> rquickjs::Result<Vec<String>> {
            Ok(BackendKind::compiled_backends()
                .iter()
                .map(|b| b.as_str().to_string())
                .collect())
        })?,
    )?;

    // emuBackend(emuId) -> string
    {
        let host = Rc::clone(host);
        native.set(
            "emuBackend",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize| -> rquickjs::Result<String> {
                    let h = host.borrow();
                    let entry = h
                        .emus
                        .get(emu_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                    Ok(entry.emu.backend_kind().as_str().to_string())
                },
            )?,
        )?;
    }

    // emuCreate(packageName, searchPaths, hleAccel, heapSize, backendName?) -> emuId
    {
        let host = Rc::clone(host);
        let handles_table = Rc::clone(handles_table);
        native.set(
            "emuCreate",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>,
                      pkg: String,
                      search_paths: Vec<String>,
                      hle_accel: bool,
                      heap_size: f64,
                      backend_name: Option<String>|
                      -> rquickjs::Result<usize> {
                    let backend_kind: BackendKind = match backend_name.as_deref() {
                        Some(s) if !s.trim().is_empty() => {
                            s.parse().map_err(|e| throw_err(&ctx, e))?
                        }
                        _ => BackendKind::Unicorn,
                    };
                    let hooks = Rc::new(RefCell::new(JsHookTable::default()));
                    let native_hooks = Rc::new(RefCell::new(JsNativeHookTable::default()));
                    let modules = Rc::new(RefCell::new(Vec::new()));
                    let mut builder = AndroidEmulator::builder()
                        .backend(backend_kind)
                        .package_name(pkg)
                        .hle_accel(hle_accel)
                        .heap(DEFAULT_HEAP_BASE, (heap_size as u64).max(4 * 1024 * 1024))
                        .jni_handler(Box::new(JsJniHandler::new(Rc::clone(&hooks))));
                    for p in search_paths {
                        builder = builder.add_search_path(p);
                    }
                    let emu = builder.build().map_err(|e| throw_err(&ctx, e))?;
                    {
                        let mut hb = hooks.borrow_mut();
                        hb.diag = emu.diag().clone();
                        hb.breadcrumbs = emu.breadcrumbs().clone();
                    }
                    let mut h = host.try_borrow_mut().map_err(|_| {
        throw_err(
            &ctx,
            "当前处于原生/JNI 回调重入上下文，此 API 不可重入调用（请改用支持重入的 getString/getField/setField/getByteArray/newString/describeObject 等接口）",
        )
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
                    Ok(id)
                },
            )?,
        )?;
    }

    // emuLoad(emuId, path, runInit) -> { id, name, base, size }
    {
        let host = Rc::clone(host);
        native.set(
            "emuLoad",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      path: String,
                      run_init: bool|
                      -> rquickjs::Result<Object<'js>> {
                    let _guard = JsCtxGuard::enter(&ctx);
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
                    let module = entry
                        .emu
                        .load_library_with_init(&path, run_init)
                        .map_err(|e| throw_err(&ctx, e))?;
                    let mut mods = entry.modules.borrow_mut();
                    let mod_id = mods.len();
                    let obj = Object::new(ctx.clone())?;
                    obj.set("id", mod_id)?;
                    obj.set("name", module.name.as_str())?;
                    obj.set("base", module.base_addr as f64)?;
                    obj.set("size", module.image_size as f64)?;
                    mods.push(Some(module));
                    Ok(obj)
                },
            )?,
        )?;
    }

    // modRunInit(emuId, modId) -> void
    {
        let host = Rc::clone(host);
        native.set(
            "modRunInit",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize, mod_id: usize| -> rquickjs::Result<()> {
                    let _guard = JsCtxGuard::enter(&ctx);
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
                    let module = entry
                        .modules
                        .borrow()
                        .get(mod_id)
                        .and_then(|m| m.clone())
                        .ok_or_else(|| throw_err(&ctx, "无效或已随磁带倒带失效的 modId"))?;
                    entry
                        .emu
                        .run_module_init_array(&module)
                        .map_err(|e| throw_err(&ctx, e))?;
                    if let Some(uc) = entry.emu.try_uc_mut() {
                        let nh = Rc::clone(&entry.native_hooks);
                        JsNativeHookTable::flush_ret_magic_leaves(&nh, emu_id, uc);
                    }
                    Ok(())
                },
            )?,
        )?;
    }

    // emuJniOnLoad(emuId, modId) -> version or -1
    {
        let host = Rc::clone(host);
        native.set(
            "emuJniOnLoad",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize, mod_id: usize| -> rquickjs::Result<i32> {
                    let _guard = JsCtxGuard::enter(&ctx);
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
                    let module = entry
                        .modules
                        .borrow()
                        .get(mod_id)
                        .and_then(|m| m.clone())
                        .ok_or_else(|| throw_err(&ctx, "无效或已随磁带倒带失效的 modId"))?;
                    let ver = entry
                        .emu
                        .call_jni_onload(&module)
                        .map_err(|e| throw_err(&ctx, e))?;
                    Ok(ver.unwrap_or(-1))
                },
            )?,
        )?;
    }

    // modSymbol(emuId, modId, name) -> addr or 0
    {
        let handles_table = Rc::clone(handles_table);
        native.set(
            "modSymbol",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>,
                      emu_id: usize,
                      mod_id: usize,
                      name: String|
                      -> rquickjs::Result<f64> {
                    let handles = get_emu_handles(&ctx, &handles_table, emu_id)?;
                    let mods = handles.modules.borrow();
                    let module = mods
                        .get(mod_id)
                        .and_then(|m| m.as_ref())
                        .ok_or_else(|| throw_err(&ctx, "无效或已随磁带倒带失效的 modId"))?;
                    Ok(module.find_symbol(&name).unwrap_or(0) as f64)
                },
            )?,
        )?;
    }

    // modExports(emuId, modId) -> string[]
    {
        let handles_table = Rc::clone(handles_table);
        native.set(
            "modExports",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize, mod_id: usize| -> rquickjs::Result<Vec<String>> {
                    let handles = get_emu_handles(&ctx, &handles_table, emu_id)?;
                    let mods = handles.modules.borrow();
                    let module = mods
                        .get(mod_id)
                        .and_then(|m| m.as_ref())
                        .ok_or_else(|| throw_err(&ctx, "无效或已随磁带倒带失效的 modId"))?;
                    let mut names: Vec<String> = module.symbols.keys().cloned().collect();
                    names.sort();
                    Ok(names)
                },
            )?,
        )?;
    }

    // modCallSymbol(emuId, modId, sym, args[]) -> f64
    {
        let host = Rc::clone(host);
        native.set(
            "modCallSymbol",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>,
                      emu_id: usize,
                      mod_id: usize,
                      sym: String,
                      raw_args: Vec<f64>|
                      -> rquickjs::Result<f64> {
                    let _guard = JsCtxGuard::enter(&ctx);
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
                    let module = entry
                        .modules
                        .borrow()
                        .get(mod_id)
                        .and_then(|m| m.clone())
                        .ok_or_else(|| throw_err(&ctx, "无效或已随磁带倒带失效的 modId"))?;
                    let args_u64: Vec<u64> = raw_args.into_iter().map(|v| v as u64).collect();
                    let _ret = entry
                        .emu
                        .call_symbol(&module, &sym, &args_u64)
                        .map_err(|e| throw_err(&ctx, e))?;
                    if let Some(uc) = entry.emu.try_uc_mut() {
                        let nh = Rc::clone(&entry.native_hooks);
                        JsNativeHookTable::flush_ret_magic_leaves(&nh, emu_id, uc);
                    }
                    let final_ret = entry
                        .emu
                        .cpu()
                        .reg_read(unicorn_engine::RegisterARM64::X0)
                        .unwrap_or(_ret);
                    Ok(final_ret as f64)
                },
            )?,
        )?;
    }

    // emuCallAddr(emuId, addr, args[]) -> f64
    {
        let host = Rc::clone(host);
        native.set(
            "emuCallAddr",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>,
                      emu_id: usize,
                      addr: f64,
                      raw_args: Vec<f64>|
                      -> rquickjs::Result<f64> {
                    let _guard = JsCtxGuard::enter(&ctx);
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
                    let args_u64: Vec<u64> = raw_args.into_iter().map(|v| v as u64).collect();
                    let _ret = entry
                        .emu
                        .call_address(addr as u64, &args_u64)
                        .map_err(|e| throw_err(&ctx, e))?;
                    if let Some(uc) = entry.emu.try_uc_mut() {
                        let nh = Rc::clone(&entry.native_hooks);
                        JsNativeHookTable::flush_ret_magic_leaves(&nh, emu_id, uc);
                    }
                    let final_ret = entry
                        .emu
                        .cpu()
                        .reg_read(unicorn_engine::RegisterARM64::X0)
                        .unwrap_or(_ret);
                    Ok(final_ret as f64)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "emuSnapshot",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize| -> rquickjs::Result<usize> {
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
                    let snap = entry
                        .emu
                        .capture_snapshot()
                        .map_err(|e| throw_err(&ctx, e))?;
                    let id = entry.snapshots.len();
                    entry.snapshots.push(snap);
                    Ok(id)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "emuRestore",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize, snap_id: usize| -> rquickjs::Result<()> {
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
                    let snap = entry
                        .snapshots
                        .get(snap_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 snapshotId"))?;
                    entry
                        .emu
                        .restore_snapshot(snap)
                        .map_err(|e| throw_err(&ctx, e))?;
                    Ok(())
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        let handles_table = Rc::clone(handles_table);
        native.set(
            "emuModules",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize| -> rquickjs::Result<Array<'js>> {
                    if let Ok(h) = host.try_borrow() {
                        let entry = h
                            .emus
                            .get(emu_id)
                            .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                        let mut mods = entry.modules.borrow_mut();
                        let linker_mods = entry.emu.linker().all_modules();
                        for lm in linker_mods {
                            if !mods.iter().any(|slot| {
                                slot.as_ref().is_some_and(|m| {
                                    m.name == lm.name && m.base_addr == lm.base_addr
                                })
                            }) {
                                mods.push(Some(lm));
                            }
                        }
                    }
                    let handles = get_emu_handles(&ctx, &handles_table, emu_id)?;
                    let mods = handles.modules.borrow();
                    let arr = Array::new(ctx.clone())?;
                    let mut out_idx = 0usize;
                    for (idx, slot) in mods.iter().enumerate() {
                        if let Some(m) = slot.as_ref() {
                            let obj = Object::new(ctx.clone())?;
                            obj.set("id", idx)?;
                            obj.set("name", m.name.as_str())?;
                            obj.set("base", m.base_addr as f64)?;
                            obj.set("size", m.image_size as f64)?;
                            arr.set(out_idx, obj)?;
                            out_idx += 1;
                        }
                    }
                    Ok(arr)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "emuStop",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize| -> rquickjs::Result<()> {
                    with_uc(&ctx, &host, emu_id, |uc| {
                        uc.get_data_mut().manual_stop = true;
                        uc.stop()
                            .map_err(|e| throw_err(&ctx, format!("emu_stop 失败: {e:?}")))?;
                        Ok(())
                    })
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "emuSetLimits",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>,
                      emu_id: usize,
                      timeout_ms: f64,
                      max_insns: f64|
                      -> rquickjs::Result<()> {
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
                    let timeout_us = if timeout_ms > 0.0 {
                        (timeout_ms * 1000.0) as u64
                    } else {
                        0
                    };
                    let max_instructions = if max_insns > 0.0 {
                        max_insns as usize
                    } else {
                        0
                    };
                    entry.emu.set_execution_limits(timeout_us, max_instructions);
                    Ok(())
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "emuRunThreads",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize, timeout_ms: f64| -> rquickjs::Result<f64> {
                    let mut h = host.try_borrow_mut().map_err(|_| {
                        throw_err(
                            &ctx,
                            "当前处于原生/JNI 回调重入上下文，此 API 不可重入调用",
                        )
                    })?;
                    let entry = h
                        .emus
                        .get_mut(emu_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                    let ms = if timeout_ms > 0.0 {
                        timeout_ms as u64
                    } else {
                        0
                    };
                    let slices = entry
                        .emu
                        .run_threads(ms)
                        .map_err(|e| throw_err(&ctx, format!("run_threads 失败: {e}")))?;
                    Ok(slices as f64)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "emuLastCrash",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize| -> rquickjs::Result<Value<'js>> {
                    let report = {
                        let h = host.borrow();
                        let entry = h
                            .emus
                            .get(emu_id)
                            .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                        entry.emu.last_crash().cloned()
                    };
                    let Some(r) = report else {
                        return Ok(Value::new_null(ctx.clone()));
                    };
                    let obj = Object::new(ctx.clone())?;
                    obj.set("reason", r.reason.as_str())?;
                    obj.set("pc", r.pc as f64)?;
                    obj.set("pcHex", format!("0x{:016x}", r.pc))?;
                    obj.set("pcLocation", r.pc_location.as_str())?;
                    obj.set("lr", r.lr as f64)?;
                    obj.set("lrLocation", r.lr_location.as_str())?;
                    obj.set("sp", r.sp as f64)?;
                    obj.set("fp", r.fp as f64)?;

                    let disasm_arr = Array::new(ctx.clone())?;
                    for (i, d) in r.disasm.iter().enumerate() {
                        let item = Object::new(ctx.clone())?;
                        item.set("addr", format!("0x{:016x}", d.addr))?;
                        item.set("word", format!("0x{:08x}", d.word))?;
                        item.set("asm", d.asm.as_str())?;
                        item.set("isPc", d.is_pc)?;
                        disasm_arr.set(i, item)?;
                    }
                    obj.set("disasm", disasm_arr)?;

                    let bt_arr = Array::new(ctx.clone())?;
                    for (i, f) in r.backtrace.iter().enumerate() {
                        let item = Object::new(ctx.clone())?;
                        item.set("index", f.index as f64)?;
                        item.set("addr", format!("0x{:016x}", f.addr))?;
                        item.set("location", f.location.as_str())?;
                        bt_arr.set(i, item)?;
                    }
                    obj.set("backtrace", bt_arr)?;

                    let bc_arr = Array::new(ctx.clone())?;
                    for (i, b) in r.breadcrumbs.iter().enumerate() {
                        bc_arr.set(i, b.as_str())?;
                    }
                    obj.set("breadcrumbs", bc_arr)?;
                    obj.set("formatted", r.format_pretty())?;
                    Ok(obj.into_value())
                },
            )?,
        )?;
    }

    // ---- Phase 2: APK 一键加载 ----
    {
        let host = Rc::clone(host);
        native.set(
            "emuLoadApk",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize, path: String| -> rquickjs::Result<Object<'js>> {
                    #[cfg(feature = "apk")]
                    {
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
                        let apk = entry
                            .emu
                            .load_apk(&path)
                            .map_err(|e| throw_err(&ctx, e))?;
                        let obj = Object::new(ctx.clone())?;
                        if let Some(pkg) = apk.package_name {
                            obj.set("packageName", pkg)?;
                        } else {
                            obj.set("packageName", Value::new_null(ctx.clone()))?;
                        }
                        obj.set("abi", apk.abi)?;
                        let libs = Array::new(ctx.clone())?;
                        for (i, name) in apk.native_libs.keys().enumerate() {
                            libs.set(i, name.as_str())?;
                        }
                        obj.set("libs", libs)?;
                        let assets = Array::new(ctx.clone())?;
                        for (i, name) in apk.assets.keys().enumerate() {
                            assets.set(i, name.as_str())?;
                        }
                        obj.set("assets", assets)?;
                        obj.set(
                            "signatureSize",
                            apk.signature_cert.as_ref().map_or(0usize, Vec::len) as f64,
                        )?;
                        Ok(obj)
                    }
                    #[cfg(not(feature = "apk"))]
                    {
                        let _ = (&host, emu_id, path);
                        Err(throw_err(
                            &ctx,
                            "当前构建未启用 `apk` feature，无法调用 loadApk",
                        ))
                    }
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "emuLoadApkLib",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      lib_name: String,
                      run_init: bool|
                      -> rquickjs::Result<Object<'js>> {
                    #[cfg(feature = "apk")]
                    {
                        let _guard = JsCtxGuard::enter(&ctx);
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
                        let module = entry
                            .emu
                            .load_apk_library_with_init(&lib_name, run_init)
                            .map_err(|e| throw_err(&ctx, e))?;
                        let mut mods = entry.modules.borrow_mut();
                        let mod_id = mods.len();
                        let name = module.name.clone();
                        let base = module.base_addr;
                        let size = module.image_size;
                        mods.push(Some(module));
                        let obj = Object::new(ctx.clone())?;
                        obj.set("id", mod_id)?;
                        obj.set("name", name)?;
                        obj.set("base", base as f64)?;
                        obj.set("size", size as f64)?;
                        Ok(obj)
                    }
                    #[cfg(not(feature = "apk"))]
                    {
                        let _ = (&host, emu_id, lib_name, run_init);
                        Err(throw_err(
                            &ctx,
                            "当前构建未启用 `apk` feature，无法调用 loadApkLib",
                        ))
                    }
                },
            )?,
        )?;
    }

    // ---- V2: 宿主机文件 I/O (fs) ----
    native.set(
        "fsReadBytes",
        Function::new(
            ctx.clone(),
            move |ctx: Ctx<'js>, path: String| -> rquickjs::Result<TypedArray<'js, u8>> {
                let data = fs::read(&path)
                    .map_err(|e| throw_err(&ctx, format!("读取文件失败 {path}: {e}")))?;
                TypedArray::new(ctx.clone(), data)
            },
        )?,
    )?;

    native.set(
        "fsReadText",
        Function::new(
            ctx.clone(),
            move |ctx: Ctx<'_>, path: String| -> rquickjs::Result<String> {
                fs::read_to_string(&path)
                    .map_err(|e| throw_err(&ctx, format!("读取文本失败 {path}: {e}")))
            },
        )?,
    )?;

    native.set(
        "fsWriteBytes",
        Function::new(
            ctx.clone(),
            move |ctx: Ctx<'js>, path: String, bytes: TypedArray<'js, u8>| -> rquickjs::Result<()> {
                let slice = bytes.as_bytes().unwrap_or(&[]);
                fs::write(&path, slice)
                    .map_err(|e| throw_err(&ctx, format!("写入文件失败 {path}: {e}")))
            },
        )?,
    )?;

    native.set(
        "fsWriteText",
        Function::new(
            ctx.clone(),
            move |ctx: Ctx<'_>, path: String, text: String| -> rquickjs::Result<()> {
                fs::write(&path, text)
                    .map_err(|e| throw_err(&ctx, format!("写入文本失败 {path}: {e}")))
            },
        )?,
    )?;

    native.set(
        "fsExists",
        Function::new(ctx.clone(), move |path: String| -> bool {
            Path::new(&path).exists()
        })?,
    )?;

    // ---- V2: CommonJS require(specifier) ----
    {
        let host = Rc::clone(host);
        native.set(
            "requireModule",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, specifier: String| -> rquickjs::Result<Value<'js>> {
                    let base_dir = host
                        .borrow()
                        .script_dir_stack
                        .last()
                        .cloned()
                        .unwrap_or_else(|| PathBuf::from("."));
                    let raw_path = Path::new(&specifier);
                    let mut candidate = if raw_path.is_absolute() {
                        raw_path.to_path_buf()
                    } else {
                        base_dir.join(raw_path)
                    };
                    if !candidate.exists() && candidate.extension().is_none() {
                        let with_js = candidate.with_extension("js");
                        if with_js.exists() {
                            candidate = with_js;
                        }
                    }
                    let canonical = fs::canonicalize(&candidate).map_err(|e| {
                        throw_err(&ctx, format!("require(\"{specifier}\") 找不到模块: {e}"))
                    })?;

                    if let Some(cached) = host.borrow().module_cache.get(&canonical).cloned() {
                        return cached.restore(&ctx);
                    }

                    let src = fs::read_to_string(&canonical).map_err(|e| {
                        throw_err(
                            &ctx,
                            format!("读取模块失败 {}: {e}", canonical.display()),
                        )
                    })?;
                    let mod_dir = canonical
                        .parent()
                        .map(Path::to_path_buf)
                        .unwrap_or_else(|| PathBuf::from("."));

                    let exports_obj = Object::new(ctx.clone())?;
                    let module_obj = Object::new(ctx.clone())?;
                    module_obj.set("exports", exports_obj.clone())?;
                    module_obj.set("filename", canonical.to_string_lossy().as_ref())?;

                    let wrapped = format!(
                        "(function(exports, require, module, __filename, __dirname) {{\n{src}\n}})"
                    );
                    let factory: Function<'js> = ctx.eval(wrapped)?;
                    let require_fn: Function<'js> = ctx.globals().get("require")?;

                    host.borrow_mut().script_dir_stack.push(mod_dir.clone());
                    let call_res = factory.call::<_, Value<'js>>((
                        exports_obj,
                        require_fn,
                        module_obj.clone(),
                        canonical.to_string_lossy().as_ref(),
                        mod_dir.to_string_lossy().as_ref(),
                    ));
                    host.borrow_mut().script_dir_stack.pop();
                    call_res?;

                    let final_exports: Value<'js> = module_obj.get("exports")?;
                    let persistent = Persistent::save(&ctx, final_exports.clone());
                    host.borrow_mut().module_cache.insert(canonical, persistent);
                    Ok(final_exports)
                },
            )?,
        )?;
    }

    Ok(())
}
