use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::rc::Rc;

use rquickjs::{Array, Ctx, Function, Object, Persistent, TypedArray, Value};

use crate::backend::CpuBackend;
use crate::jni::{JObject, JObjectRef, JValue};

use super::super::hooks::JsNativeHookTable;
use super::super::jni_bridge::{current_js_ctx, with_active_objects, JsCtxGuard};
use super::super::SharedHost;
use super::helpers::{
    dex_value_to_js, jni_trace_event_to_js, js_field_val_to_jvalue, js_val_to_jvalue,
    jvalue_opt_to_js, object_kind_str, throw_err, with_uc,
};
use super::{get_emu_handles, SharedHandlesTable};

pub(super) fn register_jni_dex<'js>(
    ctx: &Ctx<'js>,
    native: &Object<'js>,
    host: &SharedHost,
    handles_table: &SharedHandlesTable,
) -> rquickjs::Result<()> {
    // jniHook(emuId, className, methodName, fn)
    {
        let handles_table = Rc::clone(handles_table);
        native.set(
            "jniHook",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      cls: String,
                      method: String,
                      func: Function<'js>|
                      -> rquickjs::Result<()> {
                    let handles = get_emu_handles(&ctx, &handles_table, emu_id)?;
                    let pfn = Persistent::save(&ctx, func);
                    handles
                        .jni_hooks
                        .borrow_mut()
                        .insert_hook(&cls, &method, pfn);
                    Ok(())
                },
            )?,
        )?;
    }

    // jniHookField(emuId, className, fieldKey, fn)
    {
        let handles_table = Rc::clone(handles_table);
        native.set(
            "jniHookField",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      cls: String,
                      field_key: String,
                      func: Function<'js>|
                      -> rquickjs::Result<()> {
                    let handles = get_emu_handles(&ctx, &handles_table, emu_id)?;
                    let pfn = Persistent::save(&ctx, func);
                    handles
                        .jni_hooks
                        .borrow_mut()
                        .insert_field_hook(&cls, &field_key, pfn);
                    Ok(())
                },
            )?,
        )?;
    }

    // jniHookMethod(emuId, className, methodKey, fn)
    {
        let handles_table = Rc::clone(handles_table);
        native.set(
            "jniHookMethod",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      cls: String,
                      method_key: String,
                      func: Function<'js>|
                      -> rquickjs::Result<()> {
                    let handles = get_emu_handles(&ctx, &handles_table, emu_id)?;
                    let pfn = Persistent::save(&ctx, func);
                    handles
                        .jni_hooks
                        .borrow_mut()
                        .insert_method_hook(&cls, &method_key, pfn);
                    Ok(())
                },
            )?,
        )?;
    }

    // jniListHooks(emuId) -> Array<{ id, kind, className, name, sig, hits }>
    {
        let handles_table = Rc::clone(handles_table);
        native.set(
            "jniListHooks",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize| -> rquickjs::Result<Array<'js>> {
                    let handles = get_emu_handles(&ctx, &handles_table, emu_id)?;
                    let list = handles.jni_hooks.borrow().list_hooks();
                    let arr = Array::new(ctx.clone())?;
                    for (i, info) in list.into_iter().enumerate() {
                        let obj = Object::new(ctx.clone())?;
                        obj.set("id", info.id as f64)?;
                        obj.set("kind", info.kind)?;
                        obj.set("className", info.class_name)?;
                        obj.set("name", info.name)?;
                        match info.sig {
                            Some(s) => obj.set("sig", s)?,
                            None => obj.set("sig", Value::new_null(ctx.clone()))?,
                        }
                        obj.set("hits", info.hits as f64)?;
                        arr.set(i, obj)?;
                    }
                    Ok(arr)
                },
            )?,
        )?;
    }

    // jniOnUnhandled(emuId, fn)
    {
        let handles_table = Rc::clone(handles_table);
        native.set(
            "jniOnUnhandled",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize, func: Function<'js>| -> rquickjs::Result<()> {
                    let handles = get_emu_handles(&ctx, &handles_table, emu_id)?;
                    let pfn = Persistent::save(&ctx, func);
                    handles.jni_hooks.borrow_mut().set_unhandled(pfn);
                    Ok(())
                },
            )?,
        )?;
    }

    // jniRegisteredNatives(emuId) -> [{ className, name, sig, fnPtr, module, offset }]
    {
        let host = Rc::clone(host);
        native.set(
            "jniRegisteredNatives",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize| -> rquickjs::Result<Array<'js>> {
                    let h = host.try_borrow().map_err(|_| {
                        throw_err(
                            &ctx,
                            "重入调用受限：请在回调外查询 emu.jni.registeredNatives()",
                        )
                    })?;
                    let entry = h
                        .emus
                        .get(emu_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                    let modules = entry.emu.linker().all_modules();
                    let arr = Array::new(ctx.clone())?;
                    for (i, reg) in entry.emu.jni().registered_natives.iter().enumerate() {
                        let o = Object::new(ctx.clone())?;
                        o.set("className", reg.class_name.as_str())?;
                        o.set("name", reg.name.as_str())?;
                        o.set("sig", reg.sig.as_str())?;
                        o.set("fnPtr", reg.fn_ptr as f64)?;
                        if let Some(m) = modules.iter().find(|m| {
                            reg.fn_ptr >= m.base_addr
                                && reg.fn_ptr < m.base_addr.saturating_add(m.image_size)
                        }) {
                            o.set("module", m.name.as_str())?;
                            o.set("offset", (reg.fn_ptr - m.base_addr) as f64)?;
                        } else {
                            o.set("module", rquickjs::Null)?;
                            o.set("offset", rquickjs::Null)?;
                        }
                        arr.set(i, o)?;
                    }
                    Ok(arr)
                },
            )?,
        )?;
    }

    // jniCallNative(emuId, className, methodName, extraArgs[]) -> f64
    {
        let host = Rc::clone(host);
        native.set(
            "jniCallNative",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>,
                      emu_id: usize,
                      cls: String,
                      method: String,
                      raw_args: Vec<f64>,
                      this_obj: f64|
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
                    let this_ref = if this_obj > 0.0 {
                        Some(JObjectRef(this_obj as u64))
                    } else {
                        None
                    };
                    let _ret = entry
                        .emu
                        .call_registered_native_with_this(&cls, &method, this_ref, &args_u64)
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

    // jniNewString(emuId, str) -> handle (支持在 JNI 回调内部重入调用)
    {
        let host = Rc::clone(host);
        native.set(
            "jniNewString",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize, s: String| -> rquickjs::Result<f64> {
                    if let Some(r) = with_active_objects(|objs| objs.add_string(s.clone())) {
                        return Ok(r.0 as f64);
                    }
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
                    Ok(entry.emu.new_jstring(s).0 as f64)
                },
            )?,
        )?;
    }

    // jniNewByteArray(emuId, Uint8Array) -> handle
    {
        let host = Rc::clone(host);
        native.set(
            "jniNewByteArray",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      bytes: TypedArray<'js, u8>|
                      -> rquickjs::Result<f64> {
                    let vec = bytes.as_bytes().unwrap_or(&[]).to_vec();
                    if let Some(r) = with_active_objects(|objs| objs.add_byte_array(vec.clone())) {
                        return Ok(r.0 as f64);
                    }
                    with_uc(&ctx, &host, emu_id, |uc| {
                        Ok(uc.get_data_mut().jni.objects.add_byte_array(vec).0 as f64)
                    })
                },
            )?,
        )?;
    }

    // jniNewCharArray(emuId, string | Uint16Array | number[]) -> handle
    {
        let host = Rc::clone(host);
        native.set(
            "jniNewCharArray",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize, input: Value<'js>| -> rquickjs::Result<f64> {
                    let chars: Vec<u16> = if let Some(s) = input.as_string() {
                        s.to_string()?.encode_utf16().collect()
                    } else if let Ok(ta) = TypedArray::<u16>::from_value(input.clone()) {
                        ta.as_bytes()
                            .unwrap_or(&[])
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|&c| u16::from_le_bytes(c))
                            .collect()
                    } else if let Some(arr) = input.as_array() {
                        let mut v = Vec::with_capacity(arr.len());
                        for i in 0..arr.len() {
                            let n = arr.get::<f64>(i).unwrap_or(0.0);
                            v.push(n as u16);
                        }
                        v
                    } else {
                        return Err(throw_err(
                            &ctx,
                            "newCharArray 需要 string、Uint16Array 或 number[]",
                        ));
                    };
                    if let Some(r) = with_active_objects(|objs| objs.add_char_array(chars.clone()))
                    {
                        return Ok(r.0 as f64);
                    }
                    with_uc(&ctx, &host, emu_id, |uc| {
                        Ok(uc.get_data_mut().jni.objects.add_char_array(chars).0 as f64)
                    })
                },
            )?,
        )?;
    }

    // jniNewIntArray(emuId, Int32Array | number[]) -> handle
    {
        let host = Rc::clone(host);
        native.set(
            "jniNewIntArray",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize, input: Value<'js>| -> rquickjs::Result<f64> {
                    let ints: Vec<i32> =
                        if let Ok(ta) = TypedArray::<i32>::from_value(input.clone()) {
                            ta.as_bytes()
                                .unwrap_or(&[])
                                .as_chunks::<4>()
                                .0
                                .iter()
                                .map(|&c| i32::from_le_bytes(c))
                                .collect()
                        } else if let Some(arr) = input.as_array() {
                            let mut v = Vec::with_capacity(arr.len());
                            for i in 0..arr.len() {
                                v.push(arr.get::<f64>(i).unwrap_or(0.0) as i32);
                            }
                            v
                        } else {
                            return Err(throw_err(&ctx, "newIntArray 需要 Int32Array 或 number[]"));
                        };
                    if let Some(r) = with_active_objects(|objs| objs.add_int_array(ints.clone())) {
                        return Ok(r.0 as f64);
                    }
                    with_uc(&ctx, &host, emu_id, |uc| {
                        Ok(uc.get_data_mut().jni.objects.add_int_array(ints).0 as f64)
                    })
                },
            )?,
        )?;
    }

    // jniNewLongArray(emuId, BigInt64Array | Array<number | bigint>) -> handle
    {
        let host = Rc::clone(host);
        native.set(
            "jniNewLongArray",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize, input: Value<'js>| -> rquickjs::Result<f64> {
                    let longs: Vec<i64> =
                        if let Ok(ta) = TypedArray::<i64>::from_value(input.clone()) {
                            ta.as_bytes()
                                .unwrap_or(&[])
                                .as_chunks::<8>()
                                .0
                                .iter()
                                .map(|&c| i64::from_le_bytes(c))
                                .collect()
                        } else if let Some(arr) = input.as_array() {
                            let mut v = Vec::with_capacity(arr.len());
                            for i in 0..arr.len() {
                                let item = arr.get::<Value<'js>>(i)?;
                                let n = if let Some(bi) = item.as_big_int() {
                                    bi.clone().to_i64().unwrap_or(0)
                                } else {
                                    item.as_number().unwrap_or(0.0) as i64
                                };
                                v.push(n);
                            }
                            v
                        } else {
                            return Err(throw_err(
                                &ctx,
                                "newLongArray 需要 BigInt64Array 或 Array<number|bigint>",
                            ));
                        };
                    if let Some(r) = with_active_objects(|objs| objs.add_long_array(longs.clone()))
                    {
                        return Ok(r.0 as f64);
                    }
                    with_uc(&ctx, &host, emu_id, |uc| {
                        Ok(uc.get_data_mut().jni.objects.add_long_array(longs).0 as f64)
                    })
                },
            )?,
        )?;
    }

    // jniNewObject(emuId, className, fieldsObj?) -> handle
    {
        let host = Rc::clone(host);
        native.set(
            "jniNewObject",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      cls: String,
                      fields_val: Value<'js>|
                      -> rquickjs::Result<f64> {
                    let mut fields = HashMap::new();
                    if let Some(obj) = fields_val.as_object() {
                        for (k, v) in obj.props::<String, Value<'js>>().flatten() {
                            fields.insert(k, js_val_to_jvalue(&v));
                        }
                    }
                    let jobj = JObject::Custom {
                        class_name: cls.replace('.', "/"),
                        fields,
                    };
                    if let Some(r) = with_active_objects(|objs| objs.add_local(jobj.clone())) {
                        return Ok(r.0 as f64);
                    }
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
                    Ok(entry.emu.jni_mut().objects.add_local(jobj).0 as f64)
                },
            )?,
        )?;
    }

    // jniGetString(emuId, ref) -> string | null
    {
        let host = Rc::clone(host);
        native.set(
            "jniGetString",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize, r: f64| -> rquickjs::Result<Option<String>> {
                    let jref = JObjectRef(r as u64);
                    if let Some(res) =
                        with_active_objects(|objs| objs.get_string(jref).map(str::to_string))
                    {
                        return Ok(res);
                    }
                    let h = host.borrow();
                    let entry = h
                        .emus
                        .get(emu_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                    Ok(entry.emu.read_jstring(jref).map(str::to_string))
                },
            )?,
        )?;
    }

    // jniFindClass(emuId, className) -> jclass handle
    {
        let host = Rc::clone(host);
        native.set(
            "jniFindClass",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize, cls: String| -> rquickjs::Result<f64> {
                    let norm = cls.replace('.', "/");
                    if let Some(r) = with_active_objects(|objs| objs.find_or_create_class(&norm)) {
                        return Ok(r.0 as f64);
                    }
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
                    Ok(entry.emu.jni_mut().objects.find_or_create_class(&norm).0 as f64)
                },
            )?,
        )?;
    }

    // jniNewStringArray(emuId, string[]) -> jobjectArray handle
    {
        let host = Rc::clone(host);
        native.set(
            "jniNewStringArray",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize, items: Vec<String>| -> rquickjs::Result<f64> {
                    let build = |objs: &mut crate::jni::ObjectTable| {
                        let refs: Vec<JObjectRef> =
                            items.iter().map(|s| objs.add_string(s.as_str())).collect();
                        objs.add_local(JObject::ObjectArray(refs))
                    };
                    if let Some(r) = with_active_objects(build) {
                        return Ok(r.0 as f64);
                    }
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
                    let refs: Vec<JObjectRef> = items
                        .into_iter()
                        .map(|s| entry.emu.jni_mut().objects.add_string(s))
                        .collect();
                    let arr = entry
                        .emu
                        .jni_mut()
                        .objects
                        .add_local(JObject::ObjectArray(refs));
                    Ok(arr.0 as f64)
                },
            )?,
        )?;
    }

    // jniGetStringArray(emuId, ref) -> (string | null)[] | null
    {
        let host = Rc::clone(host);
        native.set(
            "jniGetStringArray",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>,
                      emu_id: usize,
                      r: f64|
                      -> rquickjs::Result<Option<Vec<Option<String>>>> {
                    let jref = JObjectRef(r as u64);
                    let read = |objs: &crate::jni::ObjectTable| match objs.get(jref) {
                        Some(JObject::ObjectArray(elems)) => Some(
                            elems
                                .iter()
                                .map(|&e| objs.get_string(e).map(str::to_string))
                                .collect::<Vec<_>>(),
                        ),
                        _ => None,
                    };
                    if let Some(res) = with_active_objects(|objs| read(objs)) {
                        return Ok(res);
                    }
                    let h = host.borrow();
                    let entry = h
                        .emus
                        .get(emu_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                    Ok(read(&entry.emu.jni().objects))
                },
            )?,
        )?;
    }

    // jniNewObjectArray(emuId, refs[]) -> jobjectArray handle
    {
        let host = Rc::clone(host);
        native.set(
            "jniNewObjectArray",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize, refs: Vec<f64>| -> rquickjs::Result<f64> {
                    let jrefs: Vec<JObjectRef> = refs.into_iter().map(|v| JObjectRef(v as u64)).collect();
                    if let Some(r) =
                        with_active_objects(|objs| objs.add_local(JObject::ObjectArray(jrefs.clone())))
                    {
                        return Ok(r.0 as f64);
                    }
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
                    Ok(entry
                        .emu
                        .jni_mut()
                        .objects
                        .add_local(JObject::ObjectArray(jrefs))
                        .0 as f64)
                },
            )?,
        )?;
    }

    // jniGetObjectArray(emuId, ref) -> number[] | null
    {
        let host = Rc::clone(host);
        native.set(
            "jniGetObjectArray",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize, r: f64| -> rquickjs::Result<Option<Vec<f64>>> {
                    let jref = JObjectRef(r as u64);
                    let read = |objs: &crate::jni::ObjectTable| match objs.get(jref) {
                        Some(JObject::ObjectArray(elems)) => {
                            Some(elems.iter().map(|e| e.0 as f64).collect::<Vec<_>>())
                        }
                        _ => None,
                    };
                    if let Some(res) = with_active_objects(|objs| read(objs)) {
                        return Ok(res);
                    }
                    let h = host.borrow();
                    let entry = h
                        .emus
                        .get(emu_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                    Ok(read(&entry.emu.jni().objects))
                },
            )?,
        )?;
    }

    // jniGetBytes(emuId, ref) -> Uint8Array | null
    {
        let host = Rc::clone(host);
        native.set(
            "jniGetBytes",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      r: f64|
                      -> rquickjs::Result<Option<TypedArray<'js, u8>>> {
                    let jref = JObjectRef(r as u64);
                    let bytes = if let Some(res) =
                        with_active_objects(|objs| objs.get_bytes(jref).map(|b| b.to_vec()))
                    {
                        res
                    } else {
                        with_uc(&ctx, &host, emu_id, |uc| {
                            Ok(uc
                                .get_data()
                                .jni
                                .objects
                                .get_bytes(jref)
                                .map(|b| b.to_vec()))
                        })?
                    };
                    match bytes {
                        Some(v) => Ok(Some(TypedArray::new(ctx.clone(), v)?)),
                        None => Ok(None),
                    }
                },
            )?,
        )?;
    }

    // jniGetChars(emuId, ref) -> Uint16Array | null
    {
        let host = Rc::clone(host);
        native.set(
            "jniGetChars",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      r: f64|
                      -> rquickjs::Result<Option<TypedArray<'js, u16>>> {
                    let jref = JObjectRef(r as u64);
                    let chars = if let Some(res) =
                        with_active_objects(|objs| objs.get_chars(jref).map(|c| c.to_vec()))
                    {
                        res
                    } else {
                        with_uc(&ctx, &host, emu_id, |uc| {
                            Ok(uc
                                .get_data()
                                .jni
                                .objects
                                .get_chars(jref)
                                .map(|c| c.to_vec()))
                        })?
                    };
                    match chars {
                        Some(v) => Ok(Some(TypedArray::new(ctx.clone(), v)?)),
                        None => Ok(None),
                    }
                },
            )?,
        )?;
    }

    // jniGetInts(emuId, ref) -> Int32Array | null
    {
        let host = Rc::clone(host);
        native.set(
            "jniGetInts",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      r: f64|
                      -> rquickjs::Result<Option<TypedArray<'js, i32>>> {
                    let jref = JObjectRef(r as u64);
                    let ints = if let Some(res) =
                        with_active_objects(|objs| objs.get_ints(jref).map(|v| v.to_vec()))
                    {
                        res
                    } else {
                        with_uc(&ctx, &host, emu_id, |uc| {
                            Ok(uc.get_data().jni.objects.get_ints(jref).map(|v| v.to_vec()))
                        })?
                    };
                    match ints {
                        Some(v) => Ok(Some(TypedArray::new(ctx.clone(), v)?)),
                        None => Ok(None),
                    }
                },
            )?,
        )?;
    }

    // jniGetLongs(emuId, ref) -> BigInt64Array | null
    {
        let host = Rc::clone(host);
        native.set(
            "jniGetLongs",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      r: f64|
                      -> rquickjs::Result<Option<TypedArray<'js, i64>>> {
                    let jref = JObjectRef(r as u64);
                    let longs = if let Some(res) =
                        with_active_objects(|objs| objs.get_longs(jref).map(|v| v.to_vec()))
                    {
                        res
                    } else {
                        with_uc(&ctx, &host, emu_id, |uc| {
                            Ok(uc
                                .get_data()
                                .jni
                                .objects
                                .get_longs(jref)
                                .map(|v| v.to_vec()))
                        })?
                    };
                    match longs {
                        Some(v) => Ok(Some(TypedArray::new(ctx.clone(), v)?)),
                        None => Ok(None),
                    }
                },
            )?,
        )?;
    }

    // jniSetField(emuId, objRef, fieldName, val, sig?) -> void（支持在 JNI 回调内重入调用）
    {
        let host = Rc::clone(host);
        native.set(
            "jniSetField",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      obj_ref: f64,
                      field_name: String,
                      val: Value<'js>,
                      sig: Option<String>|
                      -> rquickjs::Result<()> {
                    let jref = JObjectRef(obj_ref as u64);
                    let sig_str = sig.as_deref().unwrap_or("");
                    let mut val_opt = Some(val);
                    if let Some(res) = with_active_objects(|objs| {
                        let jval = js_field_val_to_jvalue(val_opt.take().unwrap(), sig_str, objs)?;
                        if let JValue::Object(r) = jval {
                            if !r.is_null() {
                                objs.new_global(r);
                            }
                        }
                        if let Some(JObject::Custom { fields, .. }) = objs.get_mut(jref) {
                            fields.insert(field_name.clone(), jval);
                        }
                        Ok(())
                    }) {
                        return res;
                    }
                    with_uc(&ctx, &host, emu_id, |uc| {
                        let vm = &mut uc.get_data_mut().jni;
                        let jval = js_field_val_to_jvalue(
                            val_opt.take().unwrap(),
                            sig_str,
                            &mut vm.objects,
                        )?;
                        vm.set_instance_field(jref, &field_name, jval);
                        Ok(())
                    })
                },
            )?,
        )?;
    }

    // jniGetField(emuId, objRef, fieldName) -> Value（支持在 JNI 回调内重入调用）
    {
        let host = Rc::clone(host);
        native.set(
            "jniGetField",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      obj_ref: f64,
                      field_name: String|
                      -> rquickjs::Result<Value<'js>> {
                    let jref = JObjectRef(obj_ref as u64);
                    let stored = if let Some(res) = with_active_objects(|objs| {
                        if let Some(JObject::Custom { fields, .. }) = objs.get(jref) {
                            fields.get(&field_name).copied()
                        } else {
                            None
                        }
                    }) {
                        res
                    } else {
                        with_uc(&ctx, &host, emu_id, |uc| {
                            Ok(uc.get_data().jni.get_instance_field(jref, &field_name))
                        })?
                    };
                    jvalue_opt_to_js(&ctx, stored)
                },
            )?,
        )?;
    }

    // jniSetStaticField(emuId, className, fieldName, val, sig?) -> void
    {
        let host = Rc::clone(host);
        native.set(
            "jniSetStaticField",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      cls: String,
                      field_name: String,
                      val: Value<'js>,
                      sig: Option<String>|
                      -> rquickjs::Result<()> {
                    with_uc(&ctx, &host, emu_id, |uc| {
                        let vm = &mut uc.get_data_mut().jni;
                        let jval = js_field_val_to_jvalue(
                            val,
                            sig.as_deref().unwrap_or(""),
                            &mut vm.objects,
                        )?;
                        vm.set_static_field(&cls, &field_name, jval);
                        Ok(())
                    })
                },
            )?,
        )?;
    }

    // jniGetStaticField(emuId, className, fieldName) -> Value
    {
        let host = Rc::clone(host);
        native.set(
            "jniGetStaticField",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      cls: String,
                      field_name: String|
                      -> rquickjs::Result<Value<'js>> {
                    let stored = with_uc(&ctx, &host, emu_id, |uc| {
                        Ok(uc
                            .get_data()
                            .jni
                            .get_static_field(&cls, &field_name)
                            .copied())
                    })?;
                    jvalue_opt_to_js(&ctx, stored)
                },
            )?,
        )?;
    }

    // jniSetStrictFindClass(emuId, enabled) -> void
    {
        let host = Rc::clone(host);
        native.set(
            "jniSetStrictFindClass",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize, enabled: bool| -> rquickjs::Result<()> {
                    with_uc(&ctx, &host, emu_id, |uc| {
                        uc.get_data_mut().jni.strict_find_class = enabled;
                        Ok(())
                    })
                },
            )?,
        )?;
    }

    // jniDescribeField(emuId, fieldId) -> { id, className, name, sig, isStatic } | null
    {
        let host = Rc::clone(host);
        native.set(
            "jniDescribeField",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize, fid: f64| -> rquickjs::Result<Value<'js>> {
                    let fid_u64 = fid as u64;
                    let info = with_uc(&ctx, &host, emu_id, |uc| {
                        Ok(uc.get_data().jni.describe_field(fid_u64).cloned())
                    })?;
                    let Some(f) = info else {
                        return Ok(Value::new_null(ctx.clone()));
                    };
                    let obj = Object::new(ctx.clone())?;
                    obj.set("id", fid_u64 as f64)?;
                    obj.set("className", f.class_name)?;
                    obj.set("name", f.name)?;
                    obj.set("sig", f.sig)?;
                    obj.set("isStatic", f.is_static)?;
                    Ok(obj.into_value())
                },
            )?,
        )?;
    }

    // jniListFields(emuId) -> Array<{ id, className, name, sig, isStatic }>
    {
        let host = Rc::clone(host);
        native.set(
            "jniListFields",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize| -> rquickjs::Result<Array<'js>> {
                    let items = with_uc(&ctx, &host, emu_id, |uc| {
                        Ok(uc
                            .get_data()
                            .jni
                            .list_fields()
                            .into_iter()
                            .map(|(id, f)| (id, f.clone()))
                            .collect::<Vec<_>>())
                    })?;
                    let arr = Array::new(ctx.clone())?;
                    for (i, (id, f)) in items.into_iter().enumerate() {
                        let obj = Object::new(ctx.clone())?;
                        obj.set("id", id as f64)?;
                        obj.set("className", f.class_name)?;
                        obj.set("name", f.name)?;
                        obj.set("sig", f.sig)?;
                        obj.set("isStatic", f.is_static)?;
                        arr.set(i, obj)?;
                    }
                    Ok(arr)
                },
            )?,
        )?;
    }

    // jniDescribeMethod(emuId, methodId) -> { id, className, name, sig, isStatic } | null
    {
        let host = Rc::clone(host);
        native.set(
            "jniDescribeMethod",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize, mid: f64| -> rquickjs::Result<Value<'js>> {
                    let mid_u64 = mid as u64;
                    let info = with_uc(&ctx, &host, emu_id, |uc| {
                        Ok(uc.get_data().jni.describe_method(mid_u64).cloned())
                    })?;
                    let Some(m) = info else {
                        return Ok(Value::new_null(ctx.clone()));
                    };
                    let obj = Object::new(ctx.clone())?;
                    obj.set("id", mid_u64 as f64)?;
                    obj.set("className", m.class_name)?;
                    obj.set("name", m.name)?;
                    obj.set("sig", m.sig)?;
                    obj.set("isStatic", m.is_static)?;
                    Ok(obj.into_value())
                },
            )?,
        )?;
    }

    // jniListMethods(emuId) -> Array<{ id, className, name, sig, isStatic }>
    {
        let host = Rc::clone(host);
        native.set(
            "jniListMethods",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize| -> rquickjs::Result<Array<'js>> {
                    let items = with_uc(&ctx, &host, emu_id, |uc| {
                        Ok(uc
                            .get_data()
                            .jni
                            .list_methods()
                            .into_iter()
                            .map(|(id, m)| (id, m.clone()))
                            .collect::<Vec<_>>())
                    })?;
                    let arr = Array::new(ctx.clone())?;
                    for (i, (id, m)) in items.into_iter().enumerate() {
                        let obj = Object::new(ctx.clone())?;
                        obj.set("id", id as f64)?;
                        obj.set("className", m.class_name)?;
                        obj.set("name", m.name)?;
                        obj.set("sig", m.sig)?;
                        obj.set("isStatic", m.is_static)?;
                        arr.set(i, obj)?;
                    }
                    Ok(arr)
                },
            )?,
        )?;
    }

    // jniDescribeObject(emuId, objRef) -> { ref, className, kind } | null
    {
        let host = Rc::clone(host);
        native.set(
            "jniDescribeObject",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize, obj_ref: f64| -> rquickjs::Result<Value<'js>> {
                    let r = JObjectRef(obj_ref as u64);
                    let info = if let Some(res) = with_active_objects(|objs| {
                        objs.get(r)
                            .map(|o| (o.class_name().to_string(), object_kind_str(o)))
                    }) {
                        res
                    } else {
                        with_uc(&ctx, &host, emu_id, |uc| {
                            Ok(uc.get_data().jni.describe_object(r))
                        })?
                    };
                    let Some((class_name, kind)) = info else {
                        return Ok(Value::new_null(ctx.clone()));
                    };
                    let obj = Object::new(ctx.clone())?;
                    obj.set("ref", r.0 as f64)?;
                    obj.set("className", class_name)?;
                    obj.set("kind", kind)?;
                    Ok(obj.into_value())
                },
            )?,
        )?;
    }

    // jniTraceStart(emuId, maxStrLen, maxEvents)
    {
        let host = Rc::clone(host);
        native.set(
            "jniTraceStart",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>,
                      emu_id: usize,
                      max_str_len: usize,
                      max_events: usize|
                      -> rquickjs::Result<()> {
                    with_uc(&ctx, &host, emu_id, |uc| {
                        uc.get_data_mut()
                            .jni
                            .jni_tracer
                            .start(max_str_len, max_events);
                        Ok(())
                    })
                },
            )?,
        )?;
    }

    // jniTraceStop(emuId)
    {
        let host = Rc::clone(host);
        native.set(
            "jniTraceStop",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize| -> rquickjs::Result<()> {
                    with_uc(&ctx, &host, emu_id, |uc| {
                        uc.get_data_mut().jni.jni_tracer.stop();
                        Ok(())
                    })
                },
            )?,
        )?;
    }

    // jniTraceClear(emuId)
    {
        let host = Rc::clone(host);
        native.set(
            "jniTraceClear",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize| -> rquickjs::Result<()> {
                    with_uc(&ctx, &host, emu_id, |uc| {
                        uc.get_data_mut().jni.jni_tracer.clear();
                        Ok(())
                    })
                },
            )?,
        )?;
    }

    // jniTraceEvents(emuId) -> JniTraceEvent[]
    {
        let host = Rc::clone(host);
        native.set(
            "jniTraceEvents",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize| -> rquickjs::Result<Array<'js>> {
                    let events = with_uc(&ctx, &host, emu_id, |uc| {
                        Ok(uc.get_data().jni.jni_tracer.events().to_vec())
                    })?;
                    let arr = Array::new(ctx.clone())?;
                    for (i, ev) in events.iter().enumerate() {
                        arr.set(i, jni_trace_event_to_js(&ctx, ev)?)?;
                    }
                    Ok(arr)
                },
            )?,
        )?;
    }

    // jniTraceOnEvent(emuId, fn | null)
    {
        let host = Rc::clone(host);
        native.set(
            "jniTraceOnEvent",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize, cb: Value<'js>| -> rquickjs::Result<()> {
                    if cb.is_null() || cb.is_undefined() {
                        return with_uc(&ctx, &host, emu_id, |uc| {
                            uc.get_data_mut().jni.jni_tracer.set_listener(None);
                            Ok(())
                        });
                    }
                    let func = cb
                        .into_function()
                        .ok_or_else(|| throw_err(&ctx, "jni.trace.onEvent 需要函数或 null"))?;
                    let persistent = Persistent::save(&ctx, func);
                    with_uc(&ctx, &host, emu_id, |uc| {
                        uc.get_data_mut()
                            .jni
                            .jni_tracer
                            .set_listener(Some(Box::new(move |ev| {
                                let Some(raw_ctx) = current_js_ctx() else {
                                    return;
                                };
                                // SAFETY: `JsCtxGuard` 保证 `raw_ctx` 有效
                                let js_ctx = unsafe { Ctx::from_raw(raw_ctx) };
                                if let (Ok(f), Ok(js_ev)) = (
                                    persistent.clone().restore(&js_ctx),
                                    jni_trace_event_to_js(&js_ctx, ev),
                                ) {
                                    if let Err(err) = f.call::<_, Value<'_>>((js_ev,)) {
                                        let detail =
                                            crate::script::hooks::format_js_error(&js_ctx, err);
                                        eprintln!("[JS JNI EVENT ERROR] {}: {detail}", ev.op);
                                    }
                                }
                            })));
                        Ok(())
                    })
                },
            )?,
        )?;
    }

    // emuLoadDex(emuId, pathOrPaths) -> { classes, addedClasses, totalClasses, dexCount }
    {
        let host = Rc::clone(host);
        native.set(
            "emuLoadDex",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      paths: Vec<String>|
                      -> rquickjs::Result<Object<'js>> {
                    let mut dex_files: Vec<PathBuf> = Vec::new();
                    for raw in paths {
                        let p = PathBuf::from(&raw);
                        if p.is_dir() {
                            let mut dir_entries: Vec<PathBuf> = fs::read_dir(&p)
                                .map_err(|e| {
                                    throw_err(&ctx, format!("读取 DEX 目录失败 {raw}: {e}"))
                                })?
                                .filter_map(|e| e.ok().map(|ent| ent.path()))
                                .filter(|fp| {
                                    fp.is_file()
                                        && fp
                                            .extension()
                                            .and_then(|s| s.to_str())
                                            .is_some_and(|ext| ext.eq_ignore_ascii_case("dex"))
                                })
                                .collect();
                            // 自然排序：classes.dex < classes2.dex < classes10.dex
                            dir_entries.sort_by(|a, b| {
                                let na = a.file_name().and_then(|s| s.to_str()).unwrap_or("");
                                let nb = b.file_name().and_then(|s| s.to_str()).unwrap_or("");
                                (na.len(), na).cmp(&(nb.len(), nb))
                            });
                            dex_files.extend(dir_entries);
                        } else {
                            dex_files.push(p);
                        }
                    }

                    let (added_total, total_classes, dex_count) =
                        with_uc(&ctx, &host, emu_id, |uc| {
                            let mut added_sum = 0usize;
                            for p in &dex_files {
                                let bytes = fs::read(p).map_err(|e| {
                                    throw_err(&ctx, format!("读取 DEX 失败 {}: {e}", p.display()))
                                })?;
                                #[cfg(feature = "apk")]
                                {
                                    let is_zip = bytes.starts_with(b"PK\x03\x04")
                                        || bytes.starts_with(b"PK\x05\x06")
                                        || p.extension().and_then(|s| s.to_str()).is_some_and(
                                            |e| {
                                                e.eq_ignore_ascii_case("apk")
                                                    || e.eq_ignore_ascii_case("zip")
                                            },
                                        );
                                    if is_zip {
                                        let entries =
                                            crate::loader::extract_dex_entries_from_apk_bytes(
                                                &bytes,
                                            )
                                            .map_err(|e| throw_err(&ctx, e))?;
                                        if entries.is_empty() {
                                            return Err(throw_err(
                                                &ctx,
                                                format!(
                                                    "APK/ZIP 中未找到 classes*.dex: {}",
                                                    p.display()
                                                ),
                                            ));
                                        }
                                        let data = uc.get_data_mut();
                                        let pkg = data.vfs.package_name.clone();
                                        for (dex_name, dex_bytes) in entries {
                                            data.vfs.add_overlay_file(
                                                format!("/data/app/{pkg}/{dex_name}"),
                                                dex_bytes.clone(),
                                            );
                                            added_sum += data
                                                .jni
                                                .dex_index
                                                .add_dex_bytes(&dex_bytes)
                                                .map_err(|e| throw_err(&ctx, e))?;
                                        }
                                        continue;
                                    }
                                }
                                let name = p
                                    .file_name()
                                    .map(|n| n.to_string_lossy().into_owned())
                                    .unwrap_or_else(|| "classes.dex".to_string());
                                let data = uc.get_data_mut();
                                let pkg = data.vfs.package_name.clone();
                                data.vfs.add_overlay_file(
                                    format!("/data/app/{pkg}/{name}"),
                                    bytes.clone(),
                                );
                                added_sum += data
                                    .jni
                                    .dex_index
                                    .add_dex_bytes(&bytes)
                                    .map_err(|e| throw_err(&ctx, e))?;
                            }
                            let idx = &uc.get_data().jni.dex_index;
                            Ok((added_sum, idx.class_count(), idx.dex_count()))
                        })?;
                    let obj = Object::new(ctx.clone())?;
                    obj.set("classes", added_total)?;
                    obj.set("addedClasses", added_total)?;
                    obj.set("totalClasses", total_classes)?;
                    obj.set("dexCount", dex_count)?;
                    Ok(obj)
                },
            )?,
        )?;
    }

    // dexClasses(emuId, prefix?) -> string[]
    {
        let host = Rc::clone(host);
        native.set(
            "dexClasses",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>,
                      emu_id: usize,
                      prefix: Option<String>|
                      -> rquickjs::Result<Vec<String>> {
                    with_uc(&ctx, &host, emu_id, |uc| {
                        Ok(uc.get_data().jni.dex_index.list_classes(prefix.as_deref()))
                    })
                },
            )?,
        )?;
    }

    // dexClassInfo(emuId, className) -> { name, superClass, interfaces, fields, methods, staticValues } | null
    {
        let host = Rc::clone(host);
        native.set(
            "dexClassInfo",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      class_name: String|
                      -> rquickjs::Result<Value<'js>> {
                    let info = with_uc(&ctx, &host, emu_id, |uc| {
                        Ok(uc.get_data().jni.dex_index.get_class(&class_name).cloned())
                    })?;
                    let Some(info) = info else {
                        return Ok(Value::new_null(ctx.clone()));
                    };
                    let obj = Object::new(ctx.clone())?;
                    obj.set("name", info.name)?;
                    match info.super_class {
                        Some(sc) => obj.set("superClass", sc)?,
                        None => obj.set("superClass", Value::new_null(ctx.clone()))?,
                    }
                    let ifaces = Array::new(ctx.clone())?;
                    for (i, iface) in info.interfaces.iter().enumerate() {
                        ifaces.set(i, iface.as_str())?;
                    }
                    obj.set("interfaces", ifaces)?;

                    let fields = Array::new(ctx.clone())?;
                    for (i, f) in info.fields.iter().enumerate() {
                        let fo = Object::new(ctx.clone())?;
                        fo.set("name", f.name.as_str())?;
                        fo.set("sig", f.sig.as_str())?;
                        fo.set("isStatic", f.is_static)?;
                        fields.set(i, fo)?;
                    }
                    obj.set("fields", fields)?;

                    let methods = Array::new(ctx.clone())?;
                    for (i, m) in info.methods.iter().enumerate() {
                        let mo = Object::new(ctx.clone())?;
                        mo.set("name", m.name.as_str())?;
                        mo.set("sig", m.sig.as_str())?;
                        mo.set("isDirect", m.is_direct)?;
                        methods.set(i, mo)?;
                    }
                    obj.set("methods", methods)?;

                    let sv_obj = Object::new(ctx.clone())?;
                    for (k, v) in &info.static_values {
                        sv_obj.set(k.as_str(), dex_value_to_js(&ctx, v)?)?;
                    }
                    obj.set("staticValues", sv_obj)?;
                    Ok(obj.into_value())
                },
            )?,
        )?;
    }

    // jniPushLocalFrame(emuId) -> void
    {
        let host = Rc::clone(host);
        native.set(
            "jniPushLocalFrame",
            Function::new(ctx.clone(), move |ctx: Ctx<'_>, emu_id: usize| -> rquickjs::Result<()> {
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
                entry.emu.jni_mut().objects.push_local_frame();
                Ok(())
            })?,
        )?;
    }

    // jniPopLocalFrame(emuId, keepRef) -> number (removed count)
    {
        let host = Rc::clone(host);
        native.set(
            "jniPopLocalFrame",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize, keep_ref: f64| -> rquickjs::Result<usize> {
                    with_uc(&ctx, &host, emu_id, |uc| {
                        let d = uc.get_data_mut();
                        Ok(d.jni
                            .pop_local_frame(&mut d.mem, JObjectRef(keep_ref as u64)))
                    })
                },
            )?,
        )?;
    }

    // jniObjectCount(emuId) -> number
    {
        let host = Rc::clone(host);
        native.set(
            "jniObjectCount",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize| -> rquickjs::Result<usize> {
                    let h = host.borrow();
                    let entry = h
                        .emus
                        .get(emu_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                    Ok(entry.emu.jni().objects.len())
                },
            )?,
        )?;
    }

    Ok(())
}
