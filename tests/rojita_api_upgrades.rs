use std::cell::RefCell;
use std::rc::Rc;

use runidbg_arm64_emu_tracer::jni::{
    decode_mutf8, FieldDesc, JObject, JObjectRef, JValue, JniContext, JniHandler, MethodDesc,
    JNI_ABORT, JNI_FALSE, JNI_OK, JNI_TRUE,
};
use runidbg_arm64_emu_tracer::loader::HleBuiltin;
use runidbg_arm64_emu_tracer::memory::{read_guest_cstr, PAGE_SIZE};
use runidbg_arm64_emu_tracer::{AndroidEmulator, BufferTransferKind, CpuBackend, TapeSelector};
use unicorn_engine::unicorn_const::Prot;

fn alloc_rw(emu: &mut AndroidEmulator, size: usize) -> u64 {
    let mut mem = std::mem::replace(
        &mut emu.uc_mut().get_data_mut().mem,
        runidbg_arm64_emu_tracer::memory::MemoryManager::new(0, 0),
    );
    let addr = mem.alloc_heap(size as u64).unwrap();
    emu.uc_mut().get_data_mut().mem = mem;
    addr
}

fn write_cstr(emu: &mut AndroidEmulator, s: &str) -> u64 {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    let addr = alloc_rw(emu, bytes.len());
    emu.cpu_mut().mem_write(addr, &bytes).unwrap();
    addr
}

fn mem_read_u64(emu: &AndroidEmulator, addr: u64) -> u64 {
    let mut buf = [0u8; 8];
    emu.cpu().mem_read(addr, &mut buf).unwrap();
    u64::from_le_bytes(buf)
}

fn jni_slot_addr(emu: &AndroidEmulator, slot: u64) -> u64 {
    let env_ptr = emu.jni().jni_env_ptr();
    let vtable = mem_read_u64(emu, env_ptr);
    mem_read_u64(emu, vtable + slot * 8)
}

#[test]
fn test_capture_tape_and_ndk_log_prop_strict_assets() {
    let mut emu = AndroidEmulator::builder()
        .package_name("com.test.ndk")
        .build()
        .unwrap();

    let p_log_print = emu
        .register_hle_builtin("__android_log_print", HleBuiltin::AndroidLogPrint)
        .unwrap();
    let p_log_write = emu
        .register_hle_builtin("__android_log_write", HleBuiltin::AndroidLogWrite)
        .unwrap();
    let p_log_vprint = emu
        .register_hle_builtin("__android_log_vprint", HleBuiltin::AndroidLogVprint)
        .unwrap();
    let p_prop_get = emu
        .register_hle_builtin("__system_property_get", HleBuiltin::SystemPropertyGet)
        .unwrap();
    let p_am_from_java = emu
        .register_hle_builtin("AAssetManager_fromJava", HleBuiltin::AAssetManagerFromJava)
        .unwrap();
    let p_am_open = emu
        .register_hle_builtin("AAssetManager_open", HleBuiltin::AAssetManagerOpen)
        .unwrap();
    let p_asset_read = emu
        .register_hle_builtin("AAsset_read", HleBuiltin::AAssetRead)
        .unwrap();
    let p_asset_get_buf = emu
        .register_hle_builtin("AAsset_getBuffer", HleBuiltin::AAssetGetBuffer)
        .unwrap();
    let p_asset_seek = emu
        .register_hle_builtin("AAsset_seek", HleBuiltin::AAssetSeek)
        .unwrap();
    let p_asset_close = emu
        .register_hle_builtin("AAsset_close", HleBuiltin::AAssetClose)
        .unwrap();

    let observed: Rc<RefCell<Vec<(BufferTransferKind, String, usize, bool)>>> =
        Rc::new(RefCell::new(Vec::new()));
    {
        let obs = observed.clone();
        emu.set_buffer_transfer_observer(Some(Box::new(move |ev| {
            obs.borrow_mut()
                .push((ev.kind, ev.name.to_string(), ev.bytes.len(), ev.is_write));
        })));
    }

    let tag = write_cstr(&mut emu, "Tag");
    let fmt = write_cstr(&mut emu, "%+05d %.2f %-4s %#x %*d %hhd %llx");
    let s_arg = write_cstr(&mut emu, "hi");
    let fp_bits = 3.25f64.to_bits();
    // GP args: X0=prio(4), X1=tag, X2=fmt, X3=-7, X4=s_arg, X5=0x2a, X6=width(4), X7=9;
    // stack: 0x1ff (for %hhd -> -1), 0x1122334455667788u64 (for %llx)
    let mut stack = Vec::new();
    stack.extend_from_slice(&0x1ffu64.to_le_bytes());
    stack.extend_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());

    let (ret, _) = emu
        .call_address_ext(
            p_log_print,
            &[4, tag, fmt, (-7i64) as u64, s_arg, 0x2a, 4, 9],
            &[fp_bits],
            &stack,
        )
        .unwrap();
    assert!(ret > 0);

    let write_literal = write_cstr(&mut emu, "raw %s %d");
    emu.call_address(p_log_write, &[5, tag, write_literal])
        .unwrap();

    // va_list test with FP register in __vr_top + __vr_offs and GP on __gr_top + __gr_offs
    let gr_area = alloc_rw(&mut emu, 16);
    emu.cpu_mut()
        .mem_write(gr_area, &(-42i64).to_le_bytes())
        .unwrap();
    let vr_area = alloc_rw(&mut emu, 32);
    emu.cpu_mut()
        .mem_write(vr_area, &1.5f64.to_bits().to_le_bytes())
        .unwrap();
    let stack_area = alloc_rw(&mut emu, 16);
    let vs = write_cstr(&mut emu, "ok");
    emu.cpu_mut()
        .mem_write(stack_area, &vs.to_le_bytes())
        .unwrap();
    let va_list = alloc_rw(&mut emu, 32);
    emu.cpu_mut()
        .mem_write(va_list, &stack_area.to_le_bytes())
        .unwrap();
    emu.cpu_mut()
        .mem_write(va_list + 8, &(gr_area + 8).to_le_bytes())
        .unwrap();
    emu.cpu_mut()
        .mem_write(va_list + 16, &(vr_area + 16).to_le_bytes())
        .unwrap();
    emu.cpu_mut()
        .mem_write(va_list + 24, &(-8i32).to_le_bytes())
        .unwrap();
    emu.cpu_mut()
        .mem_write(va_list + 28, &(-16i32).to_le_bytes())
        .unwrap();
    let vfmt = write_cstr(&mut emu, "%d/%.1f/%s");
    emu.call_address(p_log_vprint, &[6, tag, vfmt, va_list])
        .unwrap();

    assert_eq!(emu.vfs().android_logs().len(), 3);
    let snap_tape = emu.capture_tape("with_3_logs").unwrap();

    let drained = emu.vfs_mut().drain_android_logs();
    assert_eq!(drained.len(), 3);
    assert_eq!(
        drained[0],
        (
            4,
            "Tag".to_string(),
            "-0007 3.25 hi   0x2a    9 -1 1122334455667788".to_string()
        )
    );
    assert_eq!(drained[1], (5, "Tag".to_string(), "raw %s %d".to_string()));
    assert_eq!(drained[2], (6, "Tag".to_string(), "-42/1.5/ok".to_string()));
    assert!(emu.vfs().android_logs().is_empty());

    // Rewinding via in-memory tape restores android_logs!
    emu.seek_tape(&snap_tape, &TapeSelector::Latest).unwrap();
    assert_eq!(emu.vfs().android_logs().len(), 3);
    emu.vfs_mut().drain_android_logs();

    // PROP_VALUE_MAX (92-byte NUL-terminated) truncation safety
    let long_val = "A".repeat(120);
    emu.vfs_mut().set_property("ro.long.prop", &long_val);
    let key_ptr = write_cstr(&mut emu, "ro.long.prop");
    let out_prop = alloc_rw(&mut emu, 128);
    emu.cpu_mut().mem_write(out_prop, &[0x55u8; 128]).unwrap();
    let plen = emu.call_address(p_prop_get, &[key_ptr, out_prop]).unwrap();
    assert_eq!(plen, 91);
    let raw_prop = emu.cpu().mem_read_as_vec(out_prop, 93).unwrap();
    assert!(raw_prop[..91].iter().all(|&b| b == b'A'));
    assert_eq!(raw_prop[91], 0);
    assert_eq!(raw_prop[92], 0x55);

    // Strict assets mode
    emu.vfs_mut()
        .add_overlay_file("/assets/cfg.bin", b"HELLO_ASSET".to_vec());
    emu.vfs_mut()
        .add_overlay_file("/outside.bin", b"SECRET".to_vec());

    // Default strict_assets = false
    assert!(!emu.vfs().strict_assets);
    assert_ne!(emu.call_address(p_am_from_java, &[0, 0]).unwrap(), 0);
    let outside_name = write_cstr(&mut emu, "outside.bin");
    let h_loose = emu
        .call_address(p_am_open, &[0xAA55_0001, outside_name, 0])
        .unwrap();
    assert_ne!(h_loose, 0);
    emu.call_address(p_asset_close, &[h_loose]).unwrap();

    // Strict mode ON
    emu.vfs_mut().set_strict_assets(true);
    assert_eq!(emu.call_address(p_am_from_java, &[0, 1]).unwrap(), 0);
    assert_eq!(emu.call_address(p_am_from_java, &[1, 0]).unwrap(), 0);
    let mgr = emu.call_address(p_am_from_java, &[1, 1]).unwrap();
    assert_eq!(mgr, 0xAA55_0001);

    let empty_name = write_cstr(&mut emu, "");
    let slash_name = write_cstr(&mut emu, "/cfg.bin");
    let dotdot_name = write_cstr(&mut emu, "../outside.bin");
    assert_eq!(
        emu.call_address(p_am_open, &[mgr, empty_name, 0]).unwrap(),
        0
    );
    assert_eq!(
        emu.call_address(p_am_open, &[mgr, slash_name, 0]).unwrap(),
        0
    );
    assert_eq!(
        emu.call_address(p_am_open, &[mgr, dotdot_name, 0]).unwrap(),
        0
    );
    assert_eq!(
        emu.call_address(p_am_open, &[mgr, outside_name, 0])
            .unwrap(),
        0
    );

    let valid_name = write_cstr(&mut emu, "cfg.bin");
    let asset = emu.call_address(p_am_open, &[mgr, valid_name, 0]).unwrap();
    assert_ne!(asset, 0);

    let read_buf = alloc_rw(&mut emu, 16);
    assert_eq!(
        emu.call_address(p_asset_read, &[asset, read_buf, 5])
            .unwrap(),
        5
    );
    assert_eq!(emu.cpu().mem_read_as_vec(read_buf, 5).unwrap(), b"HELLO");
    assert_eq!(
        emu.call_address(p_asset_seek, &[asset, (-2i64) as u64, 1])
            .unwrap(),
        3
    );
    assert_eq!(
        emu.call_address(p_asset_seek, &[asset, (-10i64) as u64, 0])
            .unwrap(),
        u64::MAX
    );
    let gbuf = emu.call_address(p_asset_get_buf, &[asset]).unwrap();
    assert_ne!(gbuf, 0);
    assert_eq!(emu.cpu().mem_read_as_vec(gbuf, 11).unwrap(), b"HELLO_ASSET");

    // Verify capture_tape + seek_tape preserves asset_streams.path & strict_assets
    let tape2 = emu.capture_tape("asset_open").unwrap();
    emu.call_address(p_asset_close, &[asset]).unwrap();
    emu.seek_tape(&tape2, &TapeSelector::Latest).unwrap();
    assert!(emu.vfs().strict_assets);
    assert_eq!(
        emu.call_address(p_asset_read, &[asset, read_buf, 8])
            .unwrap(),
        8
    );
    assert_eq!(emu.cpu().mem_read_as_vec(read_buf, 8).unwrap(), b"LO_ASSET");

    let obs = observed.borrow();
    assert!(obs.iter().any(|(k, n, l, w)| {
        *k == BufferTransferKind::NdkSystemPropertyGet && n == "ro.long.prop" && *l == 91 && !w
    }));
    assert!(obs.iter().any(|(k, n, l, w)| {
        *k == BufferTransferKind::NdkAssetRead && n == "/assets/cfg.bin" && *l == 5 && !w
    }));
    assert!(obs.iter().any(|(k, n, l, w)| {
        *k == BufferTransferKind::NdkAssetGetBuffer && n == "/assets/cfg.bin" && *l == 11 && !w
    }));
}

#[derive(Default)]
struct RecordedHandlerState {
    calls: Vec<String>,
    modified_arrays: Vec<JObjectRef>,
    transfers: Vec<(BufferTransferKind, String, usize, bool)>,
    throw_on_next: bool,
}

struct TestJniHandler {
    state: Rc<RefCell<RecordedHandlerState>>,
}

impl JniHandler for TestJniHandler {
    fn set_int_field(
        &mut self,
        _ctx: &mut JniContext<'_>,
        _obj: JObjectRef,
        field: &FieldDesc,
        value: i32,
    ) {
        self.state
            .borrow_mut()
            .calls
            .push(format!("set_int_field:{}={value}", field.name));
    }

    fn set_static_object_field(
        &mut self,
        _ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: JObjectRef,
    ) {
        self.state.borrow_mut().calls.push(format!(
            "set_static_object_field:{class_name}.{}=0x{:x}",
            field.name, value.0
        ));
    }

    fn call_nonvirtual_int_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        _obj: JObjectRef,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i32 {
        if let Some(vfs) = ctx.vfs.as_deref_mut() {
            vfs.add_overlay_file("/from_jni.txt", b"synced".to_vec());
        }
        let mut st = self.state.borrow_mut();
        st.calls
            .push(format!("nonvirtual:{class_name}.{}", method.name));
        if st.throw_on_next {
            st.throw_on_next = false;
            let exc = ctx.objects.add_local(JObject::Custom {
                class_name: "java/lang/IllegalStateException".into(),
                fields: Default::default(),
            });
            assert!(ctx.throw_exception(exc));
            ctx.objects.delete_local(exc);
        }
        args.first().and_then(JValue::as_int).unwrap_or(0) + 10
    }

    fn is_instance_of(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        class_name: &str,
    ) -> Option<bool> {
        let obj_cls = ctx.objects.get(obj)?.class_name();
        if obj_cls == "com/app/Sub" && class_name == "com/app/Base" {
            Some(true)
        } else {
            None
        }
    }

    fn get_superclass(&mut self, ctx: &mut JniContext<'_>, class_name: &str) -> Option<JObjectRef> {
        if class_name == "com/app/Sub" {
            Some(ctx.objects.find_or_create_class("com/app/Base"))
        } else {
            None
        }
    }

    fn on_array_modified(&mut self, _ctx: &mut JniContext<'_>, arr: JObjectRef) {
        self.state.borrow_mut().modified_arrays.push(arr);
    }

    fn on_buffer_transfer(
        &mut self,
        _ctx: &mut JniContext<'_>,
        transfer: &runidbg_arm64_emu_tracer::BufferTransfer<'_>,
    ) {
        self.state.borrow_mut().transfers.push((
            transfer.kind,
            transfer.name.to_string(),
            transfer.bytes.len(),
            transfer.is_write,
        ));
    }
}

#[test]
fn test_jni_upgrades_throw_new_context_handlers_and_buffers() {
    let state = Rc::new(RefCell::new(RecordedHandlerState::default()));
    let mut emu = AndroidEmulator::builder()
        .jni_handler(Box::new(TestJniHandler {
            state: state.clone(),
        }))
        .build()
        .unwrap();

    let env_ptr = emu.jni().jni_env_ptr();
    let throw_new_addr = jni_slot_addr(&emu, 14);
    let exc_desc_addr = jni_slot_addr(&emu, 16);
    let get_super_addr = jni_slot_addr(&emu, 10);
    let is_inst_addr = jni_slot_addr(&emu, 32);
    let get_mid_addr = jni_slot_addr(&emu, 33);
    let call_nv_int_addr = jni_slot_addr(&emu, 79);
    let get_fid_addr = jni_slot_addr(&emu, 94);
    let set_int_field_addr = jni_slot_addr(&emu, 109);
    let get_sfid_addr = jni_slot_addr(&emu, 144);
    let set_sobj_field_addr = jni_slot_addr(&emu, 154);
    let get_utf_addr = jni_slot_addr(&emu, 169);
    let set_obj_arr_addr = jni_slot_addr(&emu, 174);
    let get_bytes_elems_addr = jni_slot_addr(&emu, 184);
    let rel_bytes_elems_addr = jni_slot_addr(&emu, 192);
    let get_bytes_reg_addr = jni_slot_addr(&emu, 200);
    let set_bytes_reg_addr = jni_slot_addr(&emu, 208);

    // 1. ThrowNew MUTF-8 (CESU-8 surrogate pair + 0xC0 0x80 NUL) -> Custom { class_name, fields: { detailMessage } }
    let exc_cls = emu
        .jni_mut()
        .objects
        .find_or_create_class("java/lang/RuntimeException");
    let mutf8_bytes = [
        b'h', b'i', 0xC0, 0x80, 0xED, 0xA0, 0xBD, 0xED, 0xB8, 0x80, 0u8,
    ];
    assert_eq!(
        decode_mutf8(&mutf8_bytes[..mutf8_bytes.len() - 1]),
        "hi\0😀"
    );
    let mutf8_ptr = alloc_rw(&mut emu, mutf8_bytes.len());
    emu.cpu_mut().mem_write(mutf8_ptr, &mutf8_bytes).unwrap();
    assert_eq!(
        emu.call_address(throw_new_addr, &[env_ptr, exc_cls.0, mutf8_ptr])
            .unwrap(),
        JNI_OK as u64
    );
    emu.call_address(exc_desc_addr, &[env_ptr]).unwrap();

    let exc = emu.jni_mut().take_pending_exception().unwrap();
    match emu.jni().objects.get(exc) {
        Some(JObject::Custom { class_name, fields }) => {
            assert_eq!(class_name, "java/lang/RuntimeException");
            let msg_ref = fields.get("detailMessage").unwrap().as_object().unwrap();
            assert_eq!(emu.jni().objects.get_string(msg_ref), Some("hi\0😀"));
        }
        other => panic!("unexpected ThrowNew object: {other:?}"),
    }
    emu.jni_mut().objects.delete_local(exc);
    assert!(emu.jni().pending_exception().is_null());

    // 2. get_superclass & is_instance_of
    let sub_cls = emu.jni_mut().objects.find_or_create_class("com/app/Sub");
    let base_cls = emu.jni_mut().objects.find_or_create_class("com/app/Base");
    let other_cls = emu.jni_mut().objects.find_or_create_class("com/app/Other");
    assert_eq!(
        emu.call_address(get_super_addr, &[env_ptr, sub_cls.0])
            .unwrap(),
        base_cls.0
    );
    let sub_obj = emu.jni_mut().objects.add_local(JObject::Custom {
        class_name: "com/app/Sub".into(),
        fields: Default::default(),
    });
    assert_eq!(
        emu.call_address(is_inst_addr, &[env_ptr, sub_obj.0, base_cls.0])
            .unwrap(),
        JNI_TRUE
    );
    assert_eq!(
        emu.call_address(is_inst_addr, &[env_ptr, sub_obj.0, other_cls.0])
            .unwrap(),
        JNI_FALSE
    );

    // 3. CallNonvirtualIntMethod + JniContext.vfs + JniContext.throw_exception
    let mname = write_cstr(&mut emu, "calc");
    let msig = write_cstr(&mut emu, "(I)I");
    let mid = emu
        .call_address(get_mid_addr, &[env_ptr, base_cls.0, mname, msig])
        .unwrap();
    state.borrow_mut().throw_on_next = true;
    let nv_ret = emu
        .call_address(call_nv_int_addr, &[env_ptr, sub_obj.0, base_cls.0, mid, 32])
        .unwrap();
    assert_eq!(nv_ret, 42);
    assert_eq!(
        emu.vfs().get_overlay_file("/from_jni.txt"),
        Some(b"synced".as_slice())
    );
    let thrown = emu.jni_mut().take_pending_exception().unwrap();
    assert_eq!(
        emu.jni().objects.get(thrown).map(JObject::class_name),
        Some("java/lang/IllegalStateException")
    );
    emu.jni_mut().objects.delete_local(thrown);

    // 4. set_int_field & set_static_object_field
    let fname = write_cstr(&mut emu, "count");
    let fsig = write_cstr(&mut emu, "I");
    let fid = emu
        .call_address(get_fid_addr, &[env_ptr, sub_cls.0, fname, fsig])
        .unwrap();
    emu.call_address(set_int_field_addr, &[env_ptr, sub_obj.0, fid, 77])
        .unwrap();

    let sfname = write_cstr(&mut emu, "TAG");
    let sfsig = write_cstr(&mut emu, "Ljava/lang/String;");
    let sfid = emu
        .call_address(get_sfid_addr, &[env_ptr, sub_cls.0, sfname, sfsig])
        .unwrap();
    let jstr = emu.jni_mut().objects.add_string("hello");
    emu.call_address(set_sobj_field_addr, &[env_ptr, sub_cls.0, sfid, jstr.0])
        .unwrap();

    // 5. Buffer transfers & on_array_modified
    let uptr = emu
        .call_address(get_utf_addr, &[env_ptr, jstr.0, 0])
        .unwrap();
    assert_eq!(read_guest_cstr(emu.cpu(), uptr, 32), "hello");

    let barr = emu.jni_mut().objects.add_byte_array(vec![1, 2, 3, 4]);
    let elems = emu
        .call_address(get_bytes_elems_addr, &[env_ptr, barr.0, 0])
        .unwrap();
    emu.cpu_mut().mem_write(elems, &[9, 8]).unwrap();
    // JNI_ABORT -> must NOT modify or trigger on_array_modified
    emu.call_address(
        rel_bytes_elems_addr,
        &[env_ptr, barr.0, elems, JNI_ABORT as u64],
    )
    .unwrap();
    assert_eq!(emu.jni().objects.get_bytes(barr), Some(&[1, 2, 3, 4][..]));
    assert!(state.borrow().modified_arrays.is_empty());

    let elems2 = emu
        .call_address(get_bytes_elems_addr, &[env_ptr, barr.0, 0])
        .unwrap();
    emu.cpu_mut().mem_write(elems2, &[9, 8, 7, 6]).unwrap();
    emu.call_address(rel_bytes_elems_addr, &[env_ptr, barr.0, elems2, 0])
        .unwrap();
    assert_eq!(emu.jni().objects.get_bytes(barr), Some(&[9, 8, 7, 6][..]));

    let reg_buf = alloc_rw(&mut emu, 16);
    emu.call_address(get_bytes_reg_addr, &[env_ptr, barr.0, 1, 2, reg_buf])
        .unwrap();
    assert_eq!(emu.cpu().mem_read_as_vec(reg_buf, 2).unwrap(), &[8, 7]);
    emu.cpu_mut().mem_write(reg_buf, &[42, 43]).unwrap();
    emu.call_address(set_bytes_reg_addr, &[env_ptr, barr.0, 1, 2, reg_buf])
        .unwrap();
    assert_eq!(emu.jni().objects.get_bytes(barr), Some(&[9, 42, 43, 6][..]));

    let oarr = emu
        .jni_mut()
        .objects
        .add_local(JObject::ObjectArray(vec![JObjectRef::NULL; 2]));
    emu.call_address(set_obj_arr_addr, &[env_ptr, oarr.0, 1, jstr.0])
        .unwrap();

    let st = state.borrow();
    assert!(st
        .calls
        .contains(&"nonvirtual:com/app/Base.calc".to_string()));
    assert!(st.calls.contains(&"set_int_field:count=77".to_string()));
    assert!(st.calls.contains(&format!(
        "set_static_object_field:com/app/Sub.TAG=0x{:x}",
        jstr.0
    )));
    assert_eq!(st.modified_arrays, vec![barr, barr, oarr]);
    assert!(st.transfers.iter().any(|(k, n, l, w)| {
        *k == BufferTransferKind::JniGetStringUtfChars && n == "GetStringUTFChars" && *l == 5 && !w
    }));
    assert!(st.transfers.iter().any(|(k, n, l, w)| {
        *k == BufferTransferKind::JniReleaseArrayElements
            && n == "ReleaseByteArrayElements"
            && *l == 4
            && *w
    }));
    assert!(st.transfers.iter().any(|(k, n, l, w)| {
        *k == BufferTransferKind::JniGetArrayRegion && n == "GetByteArrayRegion" && *l == 2 && !w
    }));
    assert!(st.transfers.iter().any(|(k, n, l, w)| {
        *k == BufferTransferKind::JniSetArrayRegion && n == "SetByteArrayRegion" && *l == 2 && *w
    }));
}

#[test]
fn test_call_address_ext_fp_stack_and_reentrant() {
    let mut emu = AndroidEmulator::builder().build().unwrap();
    let code_base = 0x4500_0000u64;
    emu.uc_mut()
        .mem_map(code_base, PAGE_SIZE, Prot::READ | Prot::EXEC)
        .unwrap();

    // Function 1 at code_base:
    //   fmov x9, d0        ; 0x9E660009
    //   ldr x10, [sp, #0]  ; 0xF94003EA (9th GP arg on stack)
    //   ldr x11, [sp, #8]  ; 0xF94007EB (10th arg from stack slice)
    //   add x0, x0, x7     ; 0x8B070000
    //   add x0, x0, x9     ; 0x8B090000
    //   add x0, x0, x10    ; 0x8B0A0000
    //   add x0, x0, x11    ; 0x8B0B0000
    //   ret                ; 0xD65F03C0
    let fn1: [u32; 8] = [
        0x9E66_0009,
        0xF940_03EA,
        0xF940_07EB,
        0x8B07_0000,
        0x8B09_0000,
        0x8B0A_0000,
        0x8B0B_0000,
        0xD65F_03C0,
    ];
    let mut bytes = Vec::new();
    for insn in fn1 {
        bytes.extend_from_slice(&insn.to_le_bytes());
    }
    emu.cpu_mut().mem_write(code_base, &bytes).unwrap();

    let (x0, insns) = emu
        .call_address_ext(
            code_base,
            &[1, 0, 0, 0, 0, 0, 0, 2, 3],
            &[4],
            &5u64.to_le_bytes(),
        )
        .unwrap();
    assert_eq!(x0, 1 + 2 + 3 + 4 + 5);
    assert!(insns >= 8);
}

#[derive(Default)]
struct DeferFieldHandler {
    log: Rc<RefCell<Vec<String>>>,
}

impl JniHandler for DeferFieldHandler {
    fn get_object_field(
        &mut self,
        _ctx: &mut JniContext<'_>,
        _obj: JObjectRef,
        field: &FieldDesc,
    ) -> JObjectRef {
        self.log
            .borrow_mut()
            .push(format!("get_obj:{}", field.name));
        JObjectRef::NULL
    }

    fn get_int_field(
        &mut self,
        _ctx: &mut JniContext<'_>,
        _obj: JObjectRef,
        field: &FieldDesc,
    ) -> i32 {
        self.log
            .borrow_mut()
            .push(format!("get_int:{}", field.name));
        123
    }

    fn set_int_field(
        &mut self,
        _ctx: &mut JniContext<'_>,
        _obj: JObjectRef,
        field: &FieldDesc,
        value: i32,
    ) {
        self.log
            .borrow_mut()
            .push(format!("set_int:{}={value}", field.name));
    }

    fn get_static_object_field(
        &mut self,
        _ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> JObjectRef {
        self.log
            .borrow_mut()
            .push(format!("get_sobj:{class_name}.{}", field.name));
        JObjectRef::NULL
    }

    fn get_static_int_field(
        &mut self,
        _ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> i32 {
        self.log
            .borrow_mut()
            .push(format!("get_sint:{class_name}.{}", field.name));
        456
    }

    fn set_static_int_field(
        &mut self,
        _ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: i32,
    ) {
        self.log
            .borrow_mut()
            .push(format!("set_sint:{class_name}.{}={value}", field.name));
    }

    fn is_assignable_from(
        &mut self,
        _ctx: &mut JniContext<'_>,
        sub: &str,
        sup: &str,
    ) -> Option<bool> {
        if sub == "com/app/Sub" && sup == "com/app/Base" {
            Some(true)
        } else if sub == "com/app/Base" && sup == "com/app/Sub" {
            Some(false)
        } else {
            None
        }
    }
}

#[test]
fn test_debug_hook_linker_heap_and_defer_fields() {
    let log = Rc::new(RefCell::new(Vec::new()));
    let mut emu = AndroidEmulator::builder()
        .jni_handler(Box::new(DeferFieldHandler { log: log.clone() }))
        .build()
        .unwrap();

    emu.cpu_mut().reg_write_gpr(5, 0x1234_5678).unwrap();
    assert_eq!(emu.cpu().reg_read_gpr(5).unwrap(), 0x1234_5678);
    let saved_sp = emu.cpu().reg_read_gpr(31).unwrap();
    emu.cpu_mut().reg_write_gpr(31, saved_sp - 16).unwrap();
    assert_eq!(emu.cpu().reg_read_gpr(31).unwrap(), saved_sp - 16);
    emu.cpu_mut().reg_write_gpr(31, saved_sp).unwrap();
    assert!(emu.cpu().reg_read_gpr(32).is_err());
    assert!(emu.cpu_mut().reg_write_gpr(32, 0).is_err());

    let ptr = emu.alloc_heap(128).unwrap();
    assert_ne!(ptr, 0);
    emu.cpu_mut().mem_write(ptr, b"heap_ok\0").unwrap();
    assert_eq!(read_guest_cstr(emu.cpu(), ptr, 16), "heap_ok");
    assert!(emu.free_heap(ptr));
    assert!(!emu.free_heap(0xDEAD_BEEF));

    emu.add_search_path(std::env::temp_dir());
    emu.add_memory_library("libmemdummy.so", vec![0x7f, b'E', b'L', b'F']);

    let code_base = 0x4600_0000u64;
    emu.uc_mut()
        .mem_map(code_base, PAGE_SIZE, Prot::READ | Prot::EXEC)
        .unwrap();
    let insns: [u32; 4] = [0x9100_0400, 0x9100_0800, 0x9100_0C00, 0xD65F_03C0];
    let mut code = Vec::new();
    for insn in insns {
        code.extend_from_slice(&insn.to_le_bytes());
    }
    emu.cpu_mut().mem_write(code_base, &code).unwrap();

    let (fast_x0, _) = emu
        .call_address_ext_debug(code_base, &[10], &[], &[], 0, &[], |_, _, _| {})
        .unwrap();
    assert_eq!(fast_x0, 16);

    let hits = Rc::new(RefCell::new(Vec::new()));
    let hits_c = hits.clone();
    let (dbg_x0, dbg_insns) = emu
        .call_address_ext_debug(
            code_base,
            &[10],
            &[],
            &[],
            3,
            &[(1, code_base + 4), (3, code_base + 12)],
            move |n, pc, uc| {
                let cur = uc.reg_read_gpr(0).unwrap();
                hits_c.borrow_mut().push((n, pc, cur));
                if n == 1 {
                    uc.reg_write_gpr(0, cur + 100).unwrap();
                }
            },
        )
        .unwrap();
    assert_eq!(dbg_x0, 10 + 1 + 100 + 2 + 3);
    assert!(dbg_insns >= 4);
    assert_eq!(
        *hits.borrow(),
        vec![(1, code_base + 4, 11), (3, code_base + 12, 116)]
    );

    assert!(!emu.jni().defer_fields_to_handler);

    let mut fields = std::collections::HashMap::new();
    fields.insert("x".to_string(), JValue::Int(999));
    fields.insert("tag".to_string(), JValue::Object(JObjectRef(0x77)));
    let obj = emu.jni_mut().objects.add_local(JObject::Custom {
        class_name: "com/app/Model".into(),
        fields,
    });
    let model_cls = emu.jni_mut().objects.find_or_create_class("com/app/Model");

    let env_ptr = emu.jni().jni_env_ptr();
    let get_fid = jni_slot_addr(&emu, 94);
    let get_obj_f = jni_slot_addr(&emu, 95);
    let get_int_f = jni_slot_addr(&emu, 100);
    let set_int_f = jni_slot_addr(&emu, 109);
    let get_sfid = jni_slot_addr(&emu, 144);
    let get_sobj_f = jni_slot_addr(&emu, 145);
    let get_sint_f = jni_slot_addr(&emu, 150);
    let set_sint_f = jni_slot_addr(&emu, 159);
    let is_assign = jni_slot_addr(&emu, 11);

    let x_name = write_cstr(&mut emu, "x");
    let i_sig = write_cstr(&mut emu, "I");
    let fid_x = emu
        .call_address(get_fid, &[env_ptr, model_cls.0, x_name, i_sig])
        .unwrap();
    let tag_name = write_cstr(&mut emu, "tag");
    let str_sig = write_cstr(&mut emu, "Ljava/lang/String;");
    let fid_tag = emu
        .call_address(get_fid, &[env_ptr, model_cls.0, tag_name, str_sig])
        .unwrap();
    let s_name = write_cstr(&mut emu, "S");
    let sfid_s = emu
        .call_address(get_sfid, &[env_ptr, model_cls.0, s_name, i_sig])
        .unwrap();
    let stag_name = write_cstr(&mut emu, "STAG");
    let sfid_stag = emu
        .call_address(get_sfid, &[env_ptr, model_cls.0, stag_name, str_sig])
        .unwrap();

    emu.call_address(set_sint_f, &[env_ptr, model_cls.0, sfid_s, 888])
        .unwrap();
    assert_eq!(
        emu.call_address(get_sint_f, &[env_ptr, model_cls.0, sfid_s])
            .unwrap(),
        888
    );
    log.borrow_mut().clear();

    emu.jni_mut().defer_fields_to_handler = true;

    assert_eq!(
        emu.call_address(get_int_f, &[env_ptr, obj.0, fid_x])
            .unwrap(),
        123
    );
    assert_eq!(
        emu.call_address(get_obj_f, &[env_ptr, obj.0, fid_tag])
            .unwrap(),
        0
    );
    emu.call_address(set_int_f, &[env_ptr, obj.0, fid_x, 321])
        .unwrap();

    assert_eq!(
        emu.call_address(get_sint_f, &[env_ptr, model_cls.0, sfid_s])
            .unwrap(),
        456
    );
    assert_eq!(
        emu.call_address(get_sobj_f, &[env_ptr, model_cls.0, sfid_stag])
            .unwrap(),
        0
    );
    emu.call_address(set_sint_f, &[env_ptr, model_cls.0, sfid_s, 654])
        .unwrap();

    if let Some(JObject::Custom { fields, .. }) = emu.jni().objects.get(obj) {
        assert_eq!(fields.get("x").and_then(JValue::as_int), Some(999));
    } else {
        panic!("expected Custom object");
    }

    emu.jni_mut().defer_fields_to_handler = false;
    assert_eq!(
        emu.call_address(get_sint_f, &[env_ptr, model_cls.0, sfid_s])
            .unwrap(),
        888
    );
    emu.jni_mut().defer_fields_to_handler = true;

    assert_eq!(
        *log.borrow(),
        vec![
            "get_int:x",
            "get_obj:tag",
            "set_int:x=321",
            "get_sint:com/app/Model.S",
            "get_sobj:com/app/Model.STAG",
            "set_sint:com/app/Model.S=654",
        ]
    );

    let sub_cls = emu.jni_mut().objects.find_or_create_class("com/app/Sub");
    let base_cls = emu.jni_mut().objects.find_or_create_class("com/app/Base");
    let other_cls = emu.jni_mut().objects.find_or_create_class("com/app/Other");
    assert_eq!(
        emu.call_address(is_assign, &[env_ptr, sub_cls.0, base_cls.0])
            .unwrap(),
        JNI_TRUE as u64
    );
    assert_eq!(
        emu.call_address(is_assign, &[env_ptr, base_cls.0, sub_cls.0])
            .unwrap(),
        JNI_FALSE as u64
    );
    assert_eq!(
        emu.call_address(is_assign, &[env_ptr, sub_cls.0, other_cls.0])
            .unwrap(),
        JNI_FALSE as u64
    );

    let tape = emu.capture_tape("defer_true").unwrap();
    emu.jni_mut().defer_fields_to_handler = false;
    emu.seek_tape(&tape, &TapeSelector::Latest).unwrap();
    assert!(emu.jni().defer_fields_to_handler);
}
