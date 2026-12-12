use std::rc::Rc;

use rquickjs::{Array, BigInt, Ctx, Function, Object, Persistent, TypedArray, Value};

use crate::backend::BackendWithData;

use super::super::jni_bridge::CURRENT_JS_CTX;
use super::super::SharedHost;
use super::helpers::{
    apply_nic_js_obj, js_addr_to_u64_strict, js_val_to_i64_strict, throw_err, with_uc,
};

pub(super) fn register_vfs_device<'js>(
    ctx: &Ctx<'js>,
    native: &Object<'js>,
    host: &SharedHost,
) -> rquickjs::Result<()> {
    // ---- VFS APIs ----
    {
        let host = Rc::clone(host);
        native.set(
            "vfsSetAuxv",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      at_type: Value<'js>,
                      val: Value<'js>|
                      -> rquickjs::Result<()> {
                    let key = js_addr_to_u64_strict(&ctx, &at_type)?;
                    let v = js_addr_to_u64_strict(&ctx, &val)?;
                    with_uc(&ctx, &host, emu_id, |uc| {
                        uc.get_data_mut().vfs.set_auxv(key, v);
                        Ok(())
                    })
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "vfsSetPopenOutput",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>,
                      emu_id: usize,
                      cmd: String,
                      data: Value<'_>|
                      -> rquickjs::Result<()> {
                    let bytes = if let Some(s) = data.as_string() {
                        s.to_string()?.into_bytes()
                    } else if let Ok(ta) = TypedArray::<u8>::from_value(data) {
                        ta.as_bytes().map(|b| b.to_vec()).unwrap_or_default()
                    } else {
                        return Err(throw_err(
                            &ctx,
                            "vfs.setPopenOutput expects string or Uint8Array",
                        ));
                    };
                    with_uc(&ctx, &host, emu_id, |uc| {
                        uc.get_data_mut().vfs.set_popen_output(cmd, bytes);
                        Ok(())
                    })
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "vfsSetProperty",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize, k: String, v: String| -> rquickjs::Result<()> {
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
                    entry.emu.vfs_mut().set_property(k, v);
                    Ok(())
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "vfsWriteText",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>,
                      emu_id: usize,
                      path: String,
                      text: String|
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
                    entry.emu.vfs_mut().add_overlay_file(path, text.into_bytes());
                    Ok(())
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "vfsWriteBytes",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      path: String,
                      bytes: TypedArray<'js, u8>|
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
                    entry
                        .emu
                        .vfs_mut()
                        .add_overlay_file(path, bytes.as_bytes().unwrap_or(&[]).to_vec());
                    Ok(())
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "vfsReadFile",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      path: String|
                      -> rquickjs::Result<Option<TypedArray<'js, u8>>> {
                    let h = host.borrow();
                    let entry = h
                        .emus
                        .get(emu_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                    match entry.emu.cpu().get_data().vfs.get_overlay_file(&path) {
                        Some(data) => Ok(Some(TypedArray::new(ctx.clone(), data.to_vec())?)),
                        None => Ok(None),
                    }
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "vfsMountOverlay",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>,
                      emu_id: usize,
                      guest_dir: String,
                      host_dir: String|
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
                    entry.emu.vfs_mut().mount_readonly(guest_dir, host_dir);
                    Ok(())
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "vfsSetTime",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize, unix_secs: f64| -> rquickjs::Result<()> {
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
                    if !unix_secs.is_finite() || unix_secs < 0.0 {
                        return Err(throw_err(&ctx, "unixSecs 必须为非负有限数"));
                    }
                    let max_whole_secs = u64::MAX / 1_000_000_000;
                    let whole_f = unix_secs.trunc();
                    if whole_f > max_whole_secs as f64 {
                        return Err(throw_err(&ctx, "unixSecs 超出 64 位纳秒时间戳上限"));
                    }
                    let mut whole_secs = whole_f as u64;
                    let mut rounded_ns = (unix_secs.fract() * 1_000_000_000.0).round() as u64;
                    if rounded_ns >= 1_000_000_000 {
                        whole_secs = whole_secs
                            .checked_add(1)
                            .ok_or_else(|| throw_err(&ctx, "unixSecs 进位后超出 u64 上限"))?;
                        rounded_ns -= 1_000_000_000;
                    }
                    let total_ns = whole_secs
                        .checked_mul(1_000_000_000)
                        .and_then(|s| s.checked_add(rounded_ns))
                        .ok_or_else(|| throw_err(&ctx, "unixSecs 转换为纳秒后超出 u64 上限"))?;
                    entry.emu.vfs_mut().set_clock_nanos(total_ns);
                    Ok(())
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "vfsSetTimeNanos",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize, unix_ns: Value<'js>| -> rquickjs::Result<()> {
                    let ns = js_addr_to_u64_strict(&ctx, &unix_ns)?;
                    let mut h = host.try_borrow_mut().map_err(|_| {
                        throw_err(&ctx, "当前处于原生/JNI 回调重入上下文，此 API 不可重入调用")
                    })?;
                    let entry = h
                        .emus
                        .get_mut(emu_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                    entry.emu.vfs_mut().set_clock_nanos(ns);
                    Ok(())
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "vfsSetTimeMillis",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize, unix_ms: Value<'js>| -> rquickjs::Result<()> {
                    let ms = js_addr_to_u64_strict(&ctx, &unix_ms)?;
                    let ns = ms
                        .checked_mul(1_000_000)
                        .ok_or_else(|| throw_err(&ctx, "unixMs 转换为纳秒后超出 u64 上限"))?;
                    let mut h = host.try_borrow_mut().map_err(|_| {
                        throw_err(&ctx, "当前处于原生/JNI 回调重入上下文，此 API 不可重入调用")
                    })?;
                    let entry = h
                        .emus
                        .get_mut(emu_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                    entry.emu.vfs_mut().set_clock_nanos(ns);
                    Ok(())
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "vfsSetTimeSpec",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      secs: Value<'js>,
                      nanos: Value<'js>|
                      -> rquickjs::Result<()> {
                    let sec = js_addr_to_u64_strict(&ctx, &secs)?;
                    let nsec = js_addr_to_u64_strict(&ctx, &nanos)?;
                    if nsec >= 1_000_000_000 {
                        return Err(throw_err(&ctx, "nanos 必须在 [0, 999_999_999] 范围内"));
                    }
                    let ns = sec
                        .checked_mul(1_000_000_000)
                        .and_then(|s| s.checked_add(nsec))
                        .ok_or_else(|| {
                            throw_err(&ctx, "timespec (secs, nanos) 转换为纳秒后超出 u64 上限")
                        })?;
                    let mut h = host.try_borrow_mut().map_err(|_| {
                        throw_err(&ctx, "当前处于原生/JNI 回调重入上下文，此 API 不可重入调用")
                    })?;
                    let entry = h
                        .emus
                        .get_mut(emu_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                    entry.emu.vfs_mut().set_clock_nanos(ns);
                    Ok(())
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "vfsGetTimeNanos",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize| -> rquickjs::Result<BigInt<'js>> {
                    let h = host.try_borrow().map_err(|_| {
                        throw_err(&ctx, "当前处于原生/JNI 回调重入上下文，此 API 不可重入调用")
                    })?;
                    let entry = h
                        .emus
                        .get(emu_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                    let ns = entry.emu.vfs().clock_nanos();
                    BigInt::from_u64(ctx.clone(), ns)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "vfsGetTimeInfo",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize| -> rquickjs::Result<Object<'js>> {
                    let h = host.try_borrow().map_err(|_| {
                        throw_err(&ctx, "当前处于原生/JNI 回调重入上下文，此 API 不可重入调用")
                    })?;
                    let entry = h
                        .emus
                        .get(emu_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                    let vfs = entry.emu.vfs();
                    let (now_ns, realtime_ns, uptime_ns) = vfs.clock_snapshot();
                    let obj = Object::new(ctx.clone())?;
                    obj.set("unixNs", BigInt::from_u64(ctx.clone(), now_ns)?)?;
                    obj.set("realtimeNs", BigInt::from_u64(ctx.clone(), realtime_ns)?)?;
                    obj.set("unixSecs", (now_ns / 1_000_000_000) as f64)?;
                    obj.set("subsecNanos", (now_ns % 1_000_000_000) as u32)?;
                    obj.set(
                        "clockStepNs",
                        BigInt::from_u64(ctx.clone(), vfs.clock_step_nanos())?,
                    )?;
                    obj.set("bootNs", BigInt::from_u64(ctx.clone(), vfs.boot_clock_ns)?)?;
                    obj.set("uptimeNs", BigInt::from_u64(ctx.clone(), uptime_ns)?)?;
                    obj.set(
                        "realtimeOffsetNs",
                        BigInt::from_i64(ctx.clone(), vfs.realtime_offset_ns)?,
                    )?;
                    obj.set("useRealClock", vfs.use_real_clock)?;
                    Ok(obj)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "vfsAdvanceTimeNanos",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      delta_ns: Value<'js>|
                      -> rquickjs::Result<BigInt<'js>> {
                    let delta = js_addr_to_u64_strict(&ctx, &delta_ns)?;
                    let mut h = host.try_borrow_mut().map_err(|_| {
                        throw_err(&ctx, "当前处于原生/JNI 回调重入上下文，此 API 不可重入调用")
                    })?;
                    let entry = h
                        .emus
                        .get_mut(emu_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                    let now = entry.emu.vfs_mut().advance_clock_nanos(delta);
                    BigInt::from_u64(ctx.clone(), now)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "vfsSetClockStepNanos",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize, step_ns: Value<'js>| -> rquickjs::Result<()> {
                    let step = js_addr_to_u64_strict(&ctx, &step_ns)?;
                    let mut h = host.try_borrow_mut().map_err(|_| {
                        throw_err(&ctx, "当前处于原生/JNI 回调重入上下文，此 API 不可重入调用")
                    })?;
                    let entry = h
                        .emus
                        .get_mut(emu_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                    entry.emu.vfs_mut().set_clock_step_nanos(step);
                    Ok(())
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "vfsSetBootTimeNanos",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize, boot_ns: Value<'js>| -> rquickjs::Result<()> {
                    let ns = js_addr_to_u64_strict(&ctx, &boot_ns)?;
                    let mut h = host.try_borrow_mut().map_err(|_| {
                        throw_err(&ctx, "当前处于原生/JNI 回调重入上下文，此 API 不可重入调用")
                    })?;
                    let entry = h
                        .emus
                        .get_mut(emu_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                    entry.emu.vfs_mut().set_boot_clock_nanos(ns);
                    Ok(())
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "vfsSetRealtimeOffsetNanos",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      offset_ns: Value<'js>|
                      -> rquickjs::Result<()> {
                    let off = js_val_to_i64_strict(&ctx, &offset_ns)?;
                    let mut h = host.try_borrow_mut().map_err(|_| {
                        throw_err(&ctx, "当前处于原生/JNI 回调重入上下文，此 API 不可重入调用")
                    })?;
                    let entry = h
                        .emus
                        .get_mut(emu_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                    entry.emu.vfs_mut().set_realtime_offset_nanos(off);
                    Ok(())
                },
            )?,
        )?;
    }

    // ---- Network / Virtual NIC / Packet Capture APIs ----
    {
        let host = Rc::clone(host);
        native.set(
            "netConfigure",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize, opts: Value<'js>| -> rquickjs::Result<()> {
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
                    let cfg = &mut entry.emu.vfs_mut().net.config;
                    if let Some(b) = opts.as_bool() {
                        cfg.enabled = b;
                        if b {
                            cfg.capture_packets = true;
                        }
                        return Ok(());
                    }
                    if let Some(obj) = opts.as_object() {
                        if let Ok(en) = obj.get::<_, bool>("enabled") {
                            cfg.enabled = en;
                        }
                        if let Ok(cap) = obj.get::<_, bool>("capture") {
                            cfg.capture_packets = cap;
                        }
                        if let Ok(hosts) = obj.get::<_, Vec<String>>("allowHosts") {
                            cfg.allow_hosts = hosts;
                        }
                        if let Ok(nic_obj) = obj.get::<_, Object<'js>>("nic") {
                            apply_nic_js_obj(&mut cfg.nic, &nic_obj);
                        }
                    }
                    Ok(())
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "netSetNic",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize, obj: Object<'js>| -> rquickjs::Result<()> {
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
                    apply_nic_js_obj(&mut entry.emu.vfs_mut().net.config.nic, &obj);
                    Ok(())
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "netNic",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize| -> rquickjs::Result<Object<'js>> {
                    let h = host.borrow();
                    let entry = h
                        .emus
                        .get(emu_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                    let nic = &entry.emu.cpu().get_data().vfs.net.config.nic;
                    let out = Object::new(ctx.clone())?;
                    out.set("name", nic.name.as_str())?;
                    out.set("ipv4", nic.ipv4_string())?;
                    out.set("gateway", nic.gateway_string())?;
                    out.set("mac", nic.mac_string())?;
                    out.set("ipv6", nic.ipv6.as_str())?;
                    Ok(out)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "netPackets",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize| -> rquickjs::Result<Array<'js>> {
                    let h = host.borrow();
                    let entry = h
                        .emus
                        .get(emu_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                    let pkts = entry.emu.cpu().get_data().vfs.net.packets();
                    let arr = Array::new(ctx.clone())?;
                    for (i, p) in pkts.iter().enumerate() {
                        let o = Object::new(ctx.clone())?;
                        o.set("fd", p.fd)?;
                        o.set("dir", p.dir)?;
                        o.set("peer", p.peer.as_str())?;
                        o.set("len", p.data.len())?;
                        let hex: String = p.data.iter().map(|b| format!("{b:02x}")).collect();
                        o.set("hex", hex)?;
                        o.set("text", String::from_utf8_lossy(&p.data).into_owned())?;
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
            "netClearPackets",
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
                entry.emu.vfs_mut().net.clear_packets();
                Ok(())
            })?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "netSetInterceptor",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      is_send: bool,
                      cb: Option<Function<'js>>|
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
                    let interceptor = cb.map(|func| {
                        let persisted = Persistent::save(&ctx, func);
                        let closure: crate::os::net::PacketInterceptor =
                            Box::new(move |fd: i32, peer: &str, data: &[u8]| -> Option<Vec<u8>> {
                                let raw_ctx = CURRENT_JS_CTX.with(|c| c.get())?;
                                // SAFETY: `JsCtxGuard` 保证 `raw_ctx` 有效
                                let js_ctx: Ctx<'_> = unsafe { Ctx::from_raw(raw_ctx) };
                                let f = persisted.clone().restore(&js_ctx).ok()?;
                                let pkt = Object::new(js_ctx.clone()).ok()?;
                                let _ = pkt.set("fd", fd);
                                let _ = pkt.set("peer", peer);
                                if let Ok(ta) = TypedArray::new(js_ctx.clone(), data.to_vec()) {
                                    let _ = pkt.set("data", ta);
                                }
                                let _ = pkt.set("text", String::from_utf8_lossy(data).into_owned());
                                let ret: Value<'_> = match f.call((pkt,)) {
                                    Ok(v) => v,
                                    Err(err) => {
                                        let detail =
                                            crate::script::hooks::format_js_error(&js_ctx, err);
                                        eprintln!("[JS NET INTERCEPTOR ERROR] peer={peer}: {detail}");
                                        return None;
                                    }
                                };
                                if ret.is_undefined() || ret.is_null() {
                                    return None;
                                }
                                if let Some(s) = ret.as_string().and_then(|s| s.to_string().ok()) {
                                    return Some(s.into_bytes());
                                }
                                if let Some(obj) = ret.as_object() {
                                    if let Some(ta) = obj.as_typed_array::<u8>() {
                                        if let Some(bytes) = ta.as_bytes() {
                                            return Some(bytes.to_vec());
                                        }
                                    }
                                }
                                None
                            });
                        closure
                    });
                    if is_send {
                        entry.emu.vfs_mut().net.set_on_send(interceptor);
                    } else {
                        entry.emu.vfs_mut().net.set_on_recv(interceptor);
                    }
                    Ok(())
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "vfsUseRealClock",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize, enabled: bool| -> rquickjs::Result<()> {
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
                    entry.emu.vfs_mut().set_use_real_clock(enabled);
                    Ok(())
                },
            )?,
        )?;
    }

    // vfsSetDevice(emuId, presetOrObj)
    {
        let host = Rc::clone(host);
        native.set(
            "vfsSetDevice",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize, val: Value<'js>| -> rquickjs::Result<()> {
                    let mut profile = if let Some(s) = val.as_string() {
                        let name = s.to_string()?;
                        crate::os::DeviceProfile::from_preset(&name).ok_or_else(|| {
                            throw_err(
                                &ctx,
                                format!("未知的设备预设: {name}（支持 pixel5 / pixel8pro / s24ultra / xiaomi14）"),
                            )
                        })?
                    } else if let Some(obj) = val.as_object() {
                        let mut base = if let Ok(Some(preset)) = obj.get::<_, Option<String>>("preset") {
                            crate::os::DeviceProfile::from_preset(&preset).ok_or_else(|| {
                                throw_err(&ctx, format!("未知的设备预设: {preset}"))
                            })?
                        } else {
                            let h = host.borrow();
                            let entry = h
                                .emus
                                .get(emu_id)
                                .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                            entry.emu.vfs().device_profile().clone()
                        };
                        if let Ok(Some(v)) = obj.get::<_, Option<String>>("brand") { base.brand = v; }
                        if let Ok(Some(v)) = obj.get::<_, Option<String>>("manufacturer") { base.manufacturer = v; }
                        if let Ok(Some(v)) = obj.get::<_, Option<String>>("model") { base.model = v; }
                        if let Ok(Some(v)) = obj.get::<_, Option<String>>("device") { base.device = v; }
                        if let Ok(Some(v)) = obj.get::<_, Option<String>>("product") { base.product = v; }
                        if let Ok(Some(v)) = obj.get::<_, Option<String>>("board") { base.board = v; }
                        if let Ok(Some(v)) = obj.get::<_, Option<String>>("hardware") { base.hardware = v; }
                        if let Ok(Some(v)) = obj.get::<_, Option<String>>("socPlatform") { base.soc_platform = v; }
                        if let Ok(Some(v)) = obj.get::<_, Option<String>>("fingerprint") { base.fingerprint = v; }
                        if let Ok(Some(v)) = obj.get::<_, Option<String>>("buildId") { base.build_id = v; }
                        if let Ok(Some(v)) = obj.get::<_, Option<String>>("buildDisplay") { base.build_display = v; }
                        if let Ok(Some(v)) = obj.get::<_, Option<String>>("incremental") { base.incremental = v; }
                        if let Ok(Some(v)) = obj.get::<_, Option<String>>("securityPatch") { base.security_patch = v; }
                        if let Ok(Some(v)) = obj.get::<_, Option<String>>("androidRelease") { base.android_release = v; }
                        if let Ok(Some(v)) = obj.get::<_, Option<u32>>("sdkInt") { base.sdk_int = v; }
                        if let Ok(Some(v)) = obj.get::<_, Option<String>>("abi") { base.abi = v; }
                        if let Ok(Some(v)) = obj.get::<_, Option<String>>("abiList") { base.abi_list = v; }
                        if let Ok(Some(v)) = obj.get::<_, Option<u32>>("cpuCores") { base.cpu_cores = v; }
                        if let Ok(Some(v)) = obj.get::<_, Option<f64>>("ramTotalKb") { base.ram_total_kb = v.max(0.0) as u64; }
                        if let Ok(Some(v)) = obj.get::<_, Option<String>>("kernelRelease") { base.kernel_release = v; }
                        if let Ok(Some(v)) = obj.get::<_, Option<String>>("kernelVersion") { base.kernel_version = v; }
                        if let Ok(Some(v)) = obj.get::<_, Option<u32>>("screenWidth") { base.screen_width = v; }
                        if let Ok(Some(v)) = obj.get::<_, Option<u32>>("screenHeight") { base.screen_height = v; }
                        if let Ok(Some(v)) = obj.get::<_, Option<u32>>("screenDpi") { base.screen_dpi = v; }
                        if let Ok(Some(v)) = obj.get::<_, Option<String>>("locale") { base.locale = v; }
                        if let Ok(Some(v)) = obj.get::<_, Option<String>>("timezone") { base.timezone = v; }
                        if let Ok(Some(v)) = obj.get::<_, Option<String>>("carrierName") { base.carrier_name = v; }
                        if let Ok(Some(v)) = obj.get::<_, Option<String>>("carrierMccMnc") { base.carrier_mcc_mnc = v; }
                        if let Ok(Some(v)) = obj.get::<_, Option<String>>("serialNo") { base.serial_no = v; }
                        if let Ok(Some(v)) = obj.get::<_, Option<String>>("androidId") { base.android_id = v; }
                        base
                    } else {
                        return Err(throw_err(&ctx, "vfs.setDevice 参数必须为预设名称字符串或配置对象"));
                    };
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
                    // 同步更新 VFS 与 JNI Build 字段
                    let _ = &mut profile;
                    entry.emu.apply_device_profile(profile);
                    Ok(())
                },
            )?,
        )?;
    }

    // vfsDeviceProfile(emuId) -> DeviceProfile object
    {
        let host = Rc::clone(host);
        native.set(
            "vfsDeviceProfile",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize| -> rquickjs::Result<Object<'js>> {
                    let h = host.borrow();
                    let entry = h
                        .emus
                        .get(emu_id)
                        .ok_or_else(|| throw_err(&ctx, "无效的 emuId"))?;
                    let dp = entry.emu.vfs().device_profile();
                    let obj = Object::new(ctx.clone())?;
                    obj.set("brand", dp.brand.as_str())?;
                    obj.set("manufacturer", dp.manufacturer.as_str())?;
                    obj.set("model", dp.model.as_str())?;
                    obj.set("device", dp.device.as_str())?;
                    obj.set("product", dp.product.as_str())?;
                    obj.set("board", dp.board.as_str())?;
                    obj.set("hardware", dp.hardware.as_str())?;
                    obj.set("socPlatform", dp.soc_platform.as_str())?;
                    obj.set("fingerprint", dp.fingerprint.as_str())?;
                    obj.set("buildId", dp.build_id.as_str())?;
                    obj.set("buildDisplay", dp.build_display.as_str())?;
                    obj.set("incremental", dp.incremental.as_str())?;
                    obj.set("securityPatch", dp.security_patch.as_str())?;
                    obj.set("androidRelease", dp.android_release.as_str())?;
                    obj.set("sdkInt", dp.sdk_int)?;
                    obj.set("abi", dp.abi.as_str())?;
                    obj.set("abiList", dp.abi_list.as_str())?;
                    obj.set("cpuCores", dp.cpu_cores)?;
                    obj.set("ramTotalKb", dp.ram_total_kb as f64)?;
                    obj.set("kernelRelease", dp.kernel_release.as_str())?;
                    obj.set("kernelVersion", dp.kernel_version.as_str())?;
                    obj.set("screenWidth", dp.screen_width)?;
                    obj.set("screenHeight", dp.screen_height)?;
                    obj.set("screenDpi", dp.screen_dpi)?;
                    obj.set("locale", dp.locale.as_str())?;
                    obj.set("timezone", dp.timezone.as_str())?;
                    obj.set("carrierName", dp.carrier_name.as_str())?;
                    obj.set("carrierMccMnc", dp.carrier_mcc_mnc.as_str())?;
                    obj.set("serialNo", dp.serial_no.as_str())?;
                    obj.set("androidId", dp.android_id.as_str())?;
                    Ok(obj)
                },
            )?,
        )?;
    }

    Ok(())
}
