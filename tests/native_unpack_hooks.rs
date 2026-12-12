use std::sync::{Arc, Mutex};

use runidbg_arm64_emu_tracer::jni::{JObjectRef, JValue};
use runidbg_arm64_emu_tracer::loader::HleBuiltin;
use runidbg_arm64_emu_tracer::memory::PAGE_SIZE;
use runidbg_arm64_emu_tracer::tracer::{BinaryTracer, TraceLevel};
use runidbg_arm64_emu_tracer::{
    AndroidEmulator, CallExtStep, CpuBackend, JniYieldReply, JniYieldRequest, NativeHookSpec,
    NativeHookTarget, TapeSelector,
};
use unicorn_engine::unicorn_const::Prot;

struct ElfExport<'a> {
    name: &'a str,
    code: &'a [u32],
}

fn build_aarch64_so(soname: &str, exports: &[ElfExport<'_>], init_code: Option<&[u32]>) -> Vec<u8> {
    const CODE_OFF: usize = 0x0200;
    const DYN_OFF: usize = 0x0600;
    const DYNSYM_OFF: usize = 0x0700;
    const DYNSTR_OFF: usize = 0x0800;
    const HASH_OFF: usize = 0x0900;
    const INIT_ARRAY_OFF: usize = 0x0A00;
    const RELA_OFF: usize = 0x0A80;
    const FILE_SIZE: usize = 0x1000;

    let mut img = vec![0u8; FILE_SIZE];
    let put_u16 = |buf: &mut [u8], off: usize, v: u16| {
        buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
    };
    let put_u32 = |buf: &mut [u8], off: usize, v: u32| {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    };
    let put_u64 = |buf: &mut [u8], off: usize, v: u64| {
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    };
    let put_i64 = |buf: &mut [u8], off: usize, v: i64| {
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    };

    let mut code_cursor = CODE_OFF;
    let mut export_offsets = Vec::with_capacity(exports.len());
    for exp in exports {
        export_offsets.push((exp.name, code_cursor, exp.code.len() * 4));
        for &insn in exp.code {
            put_u32(&mut img, code_cursor, insn);
            code_cursor += 4;
        }
    }
    let init_offset = init_code.map(|insns| {
        let off = code_cursor;
        for &insn in insns {
            put_u32(&mut img, code_cursor, insn);
            code_cursor += 4;
        }
        off
    });
    assert!(code_cursor <= DYN_OFF);

    let mut strtab = Vec::new();
    strtab.push(0);
    let soname_off = strtab.len() as u32;
    strtab.extend_from_slice(soname.as_bytes());
    strtab.push(0);
    let mut sym_str_offs = Vec::with_capacity(exports.len());
    for exp in exports {
        let o = strtab.len() as u32;
        strtab.extend_from_slice(exp.name.as_bytes());
        strtab.push(0);
        sym_str_offs.push(o);
    }
    assert!(strtab.len() <= INIT_ARRAY_OFF - DYNSTR_OFF);
    img[DYNSTR_OFF..DYNSTR_OFF + strtab.len()].copy_from_slice(&strtab);

    for (i, &(_, code_off, code_sz)) in export_offsets.iter().enumerate() {
        let sym_off = DYNSYM_OFF + (i + 1) * 24;
        put_u32(&mut img, sym_off, sym_str_offs[i]);
        img[sym_off + 4] = (1 << 4) | 2;
        put_u16(&mut img, sym_off + 6, 1);
        put_u64(&mut img, sym_off + 8, code_off as u64);
        put_u64(&mut img, sym_off + 16, code_sz as u64);
    }

    let nchain = (exports.len() + 1) as u32;
    put_u32(&mut img, HASH_OFF, 1);
    put_u32(&mut img, HASH_OFF + 4, nchain);
    put_u32(&mut img, HASH_OFF + 8, 1);
    for i in 1..exports.len() {
        put_u32(&mut img, HASH_OFF + 12 + i * 4, (i + 1) as u32);
    }

    let mut dyn_entries: Vec<(i64, u64)> = vec![
        (14, soname_off as u64), // DT_SONAME
        (4, HASH_OFF as u64),    // DT_HASH
        (5, DYNSTR_OFF as u64),  // DT_STRTAB
        (6, DYNSYM_OFF as u64),  // DT_SYMTAB
        (10, strtab.len() as u64),
        (11, 24),
    ];
    if let Some(init_off) = init_offset {
        put_u64(&mut img, INIT_ARRAY_OFF, 0);
        put_u64(&mut img, RELA_OFF, INIT_ARRAY_OFF as u64);
        put_u64(&mut img, RELA_OFF + 8, 1027); // R_AARCH64_RELATIVE
        put_i64(&mut img, RELA_OFF + 16, init_off as i64);
        dyn_entries.push((25, INIT_ARRAY_OFF as u64)); // DT_INIT_ARRAY
        dyn_entries.push((27, 8));                      // DT_INIT_ARRAYSZ
        dyn_entries.push((7, RELA_OFF as u64));         // DT_RELA
        dyn_entries.push((8, 24));                      // DT_RELASZ
        dyn_entries.push((9, 24));                      // DT_RELAENT
    }
    dyn_entries.push((0, 0));

    for (i, &(tag, val)) in dyn_entries.iter().enumerate() {
        let off = DYN_OFF + i * 16;
        put_i64(&mut img, off, tag);
        put_u64(&mut img, off + 8, val);
    }

    img[0..4].copy_from_slice(b"\x7fELF");
    img[4] = 2;
    img[5] = 1;
    img[6] = 1;
    put_u16(&mut img, 16, 3);
    put_u16(&mut img, 18, 183);
    put_u32(&mut img, 20, 1);
    put_u64(&mut img, 24, CODE_OFF as u64);
    put_u64(&mut img, 32, 0x40);
    put_u16(&mut img, 52, 64);
    put_u16(&mut img, 54, 56);
    put_u16(&mut img, 56, 2);

    let ph0 = 0x40;
    put_u32(&mut img, ph0, 1);
    put_u32(&mut img, ph0 + 4, 7);
    put_u64(&mut img, ph0 + 8, 0);
    put_u64(&mut img, ph0 + 16, 0);
    put_u64(&mut img, ph0 + 24, 0);
    put_u64(&mut img, ph0 + 32, FILE_SIZE as u64);
    put_u64(&mut img, ph0 + 40, FILE_SIZE as u64);
    put_u64(&mut img, ph0 + 48, PAGE_SIZE);

    let ph1 = 0x40 + 56;
    put_u32(&mut img, ph1, 2);
    put_u32(&mut img, ph1 + 4, 6);
    put_u64(&mut img, ph1 + 8, DYN_OFF as u64);
    put_u64(&mut img, ph1 + 16, DYN_OFF as u64);
    put_u64(&mut img, ph1 + 24, DYN_OFF as u64);
    put_u64(&mut img, ph1 + 32, (dyn_entries.len() * 16) as u64);
    put_u64(&mut img, ph1 + 40, (dyn_entries.len() * 16) as u64);
    put_u64(&mut img, ph1 + 48, 8);

    img
}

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

#[test]
fn test_memfd_dlopen_dlsym_dliterate_and_captures() {
    let mut emu = AndroidEmulator::builder().build().unwrap();

    // stage2: .init_array marks /tmp/s2_init via SVC or writes to an exported global?
    // Even simpler: stage2 exports `stage2_fn(x0) -> x0 * 3 + 7` (add + add + add)
    // and `.init_array` writes 0xCAFEBABE to X0 (no side effects needed, or writes a VFS file via SVC!).
    // Wait: let's have `.init_array` write a sentinel at offset 0x0C00 inside stage2's own RWX image:
    //   adr x0, #0x100 (or adr x0, sentinel) -> actually easier: export `get_init_flag()` reading from 0x0C00!
    //   Let's compute exact PC-relative ADR/STR:
    //   Put `stage2_fn` at 0x200:
    //     add x1, x0, x0      ; 0x8B000001
    //     add x0, x1, x0      ; 0x8B000020 (x0 * 3)
    //     add x0, x0, #7      ; 0x91001C00
    //     ret                 ; 0xD65F03C0
    //   Put `get_flag` at 0x210:
    //     adr x0, .+0x9F0     ; 0x0210 + 0x9F0 = 0xC00!
    //     ldr w0, [x0]        ; 0xB9400000
    //     ret                 ; 0xD65F03C0
    //   Put `.init_array` fn at 0x21C:
    //     adr x0, .+0x9E4     ; 0x021C + 0x9E4 = 0xC00!
    //     movz w1, #0x1337    ; 0x528266E1
    //     str w1, [x0]        ; 0xB9000001
    //     ret                 ; 0xD65F03C0
    let adr = |imm: i32, rd: u32| -> u32 {
        let uimm = (imm as u32) & 0x1F_FFFF;
        let immlo = uimm & 0x3;
        let immhi = (uimm >> 2) & 0x7_FFFF;
        0x1000_0000 | (immlo << 29) | (immhi << 5) | (rd & 0x1F)
    };
    let stage2_bytes = build_aarch64_so(
        "libstage2.so",
        &[
            ElfExport {
                name: "stage2_fn",
                code: &[0x8B00_0001, 0x8B00_0020, 0x9100_1C00, 0xD65F_03C0],
            },
            ElfExport {
                name: "get_flag",
                code: &[adr(0x9F0, 0), 0xB940_0000, 0xD65F_03C0],
            },
        ],
        Some(&[adr(0x9E4, 0), 0x5282_66E1, 0xB900_0001, 0xD65F_03C0]),
    );

    // Register deferred hook on libstage2.so BEFORE dlopen!
    let hook_log: Arc<Mutex<Vec<(u64, u64)>>> = Arc::new(Mutex::new(Vec::new()));
    let log_enter = Arc::clone(&hook_log);
    let log_leave = Arc::clone(&hook_log);
    let hook_id = emu
        .add_native_hook(NativeHookSpec {
            target: NativeHookTarget::Symbol {
                library: Some("libstage2.so".to_string()),
                symbol: "stage2_fn".to_string(),
            },
            on_enter: Some(Box::new(move |ctx| {
                let x0 = ctx.x(0).unwrap();
                log_enter.lock().unwrap().push((1, x0));
                ctx.set_slot(1, x0);
                ctx.set_x(0, x0 + 1).unwrap();
            })),
            on_leave: Some(Box::new(move |ctx| {
                let ret = ctx.ret_val().unwrap();
                let orig = ctx.get_slot(1).unwrap();
                log_leave.lock().unwrap().push((2, ret));
                ctx.set_ret_val(ret + orig * 10).unwrap();
            })),
        })
        .unwrap();

    // Hook should show up as pending (resolved_addr = None)
    let listed = emu.list_native_hooks();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].resolved_addr, None);

    // 1. Create memfd via direct ARM64 SVC #0 (SYS_memfd_create = 279)
    let svc_page = 0x4500_0000u64;
    emu.cpu_mut()
        .mem_map(svc_page, PAGE_SIZE, Prot::READ | Prot::EXEC)
        .unwrap();
    let svc_insns: [u32; 2] = [0xD400_0001, 0xD65F_03C0]; // svc #0; ret
    for (i, insn) in svc_insns.iter().enumerate() {
        emu.cpu_mut()
            .mem_write(svc_page + (i as u64) * 4, &insn.to_le_bytes())
            .unwrap();
    }
    let mname = write_cstr(&mut emu, "stage2_memfd");
    emu.cpu_mut()
        .reg_write(unicorn_engine::RegisterARM64::X8, 279)
        .unwrap();
    let fd = emu.call_address(svc_page, &[mname, 1]).unwrap() as i32;
    assert!(fd >= 3, "memfd_create must return valid fd, got {fd}");

    // Write stage2_bytes via HLE write()
    let p_write = emu
        .register_hle_builtin("write", HleBuiltin::Write)
        .unwrap();
    let stage2_buf = alloc_rw(&mut emu, stage2_bytes.len());
    emu.cpu_mut().mem_write(stage2_buf, &stage2_bytes).unwrap();
    let written = emu
        .call_address(p_write, &[fd as u64, stage2_buf, stage2_bytes.len() as u64])
        .unwrap();
    assert_eq!(written as usize, stage2_bytes.len());

    // Verify /proc/self/fd/<fd> readlink & open
    let proc_fd_path = format!("/proc/self/fd/{fd}");
    assert!(emu
        .uc()
        .get_data()
        .vfs
        .readlink(&proc_fd_path)
        .unwrap()
        .starts_with("/memfd:stage2_memfd#"));
    let p_open = emu.register_hle_builtin("open", HleBuiltin::Open).unwrap();
    let p_read = emu.register_hle_builtin("read", HleBuiltin::Read).unwrap();
    let p_close = emu
        .register_hle_builtin("close", HleBuiltin::Close)
        .unwrap();
    let proc_fd_cstr = write_cstr(&mut emu, &proc_fd_path);
    let ro_fd = emu.call_address(p_open, &[proc_fd_cstr, 0, 0]).unwrap() as i32;
    assert!(ro_fd >= 3 && ro_fd != fd);
    let check_buf = alloc_rw(&mut emu, 16);
    assert_eq!(emu.call_address(p_read, &[ro_fd as u64, check_buf, 4]).unwrap(), 4);
    assert_eq!(emu.cpu().mem_read_as_vec(check_buf, 4).unwrap(), b"\x7fELF");
    emu.call_address(p_close, &[ro_fd as u64]).unwrap();

    let p_dlopen = emu
        .register_hle_builtin("dlopen", HleBuiltin::Dlopen)
        .unwrap();
    let p_dlsym = emu
        .register_hle_builtin("dlsym", HleBuiltin::Dlsym)
        .unwrap();

    // 2. Snapshot tape BEFORE dlopen
    let pre_dlopen_tape = emu.capture_tape("pre_dlopen").unwrap();

    // 3. Call HLE dlopen("/proc/self/fd/<fd>", RTLD_NOW=2)
    let handle = emu.call_address(p_dlopen, &[proc_fd_cstr, 2]).unwrap();
    assert_ne!(handle, 0, "dlopen on memfd /proc/self/fd/<N> must succeed");

    // Verify dynamic_captures recorded libstage2.so
    assert_eq!(emu.dynamic_captures().len(), 1);
    assert_eq!(emu.dynamic_captures()[0].name, "libstage2.so");
    assert_eq!(emu.dynamic_captures()[0].bytes, stage2_bytes);

    // Verify deferred hook was automatically bound when dlopen loaded libstage2.so!
    let listed_after = emu.list_native_hooks();
    assert!(listed_after[0].resolved_addr.is_some());

    // Verify .init_array ran!
    let sym_flag = write_cstr(&mut emu, "get_flag");
    let flag_fn = emu.call_address(p_dlsym, &[handle, sym_flag]).unwrap();
    assert_ne!(flag_fn, 0);
    assert_eq!(emu.call_address(flag_fn, &[]).unwrap(), 0x1337);

    // Verify dlsym + hooked stage2_fn(5):
    // on_enter sets x0 = 5 + 1 = 6; body computes 6*3+7 = 25; on_leave sets x0 = 25 + 5*10 = 75!
    let post_dlopen_snap = emu.capture_snapshot().unwrap();
    let sym_fn = write_cstr(&mut emu, "stage2_fn");
    let fn_addr = emu.call_address(p_dlsym, &[handle, sym_fn]).unwrap();
    assert_ne!(fn_addr, 0);
    let out = emu.call_address(fn_addr, &[5]).unwrap();
    assert_eq!(out, 75);
    assert_eq!(emu.native_hook_hits(hook_id), Some(1));
    assert_eq!(*hook_log.lock().unwrap(), vec![(1, 5), (2, 25)]);

    // Verify dl_iterate_phdr sees libstage2.so
    let p_dl_iter = emu
        .register_hle_builtin("dl_iterate_phdr", HleBuiltin::DlIteratePhdr)
        .unwrap();
    // Callback at 0x4500_0100: count calls in [x2] and return 0:
    //   ldr w9, [x2]        ; 0xB9400049
    //   add w9, w9, #1      ; 0x11000529
    //   str w9, [x2]        ; 0xB9000049
    //   mov x0, #0          ; 0xD2800000
    //   ret                 ; 0xD65F03C0
    let cb_addr = svc_page + 0x100;
    let cb_insns: [u32; 5] = [
        0xB940_0049,
        0x1100_0529,
        0xB900_0049,
        0xD280_0000,
        0xD65F_03C0,
    ];
    for (i, insn) in cb_insns.iter().enumerate() {
        emu.cpu_mut()
            .mem_write(cb_addr + (i as u64) * 4, &insn.to_le_bytes())
            .unwrap();
    }
    let cnt_ptr = alloc_rw(&mut emu, 8);
    emu.cpu_mut().mem_write(cnt_ptr, &0u32.to_le_bytes()).unwrap();
    emu.call_address(p_dl_iter, &[cb_addr, cnt_ptr]).unwrap();
    let seen_mods = u32::from_le_bytes(emu.cpu().mem_read_as_vec(cnt_ptr, 4).unwrap().try_into().unwrap());
    assert!(seen_mods >= 1);

    // 4. Test android_dlopen_ext with ANDROID_DLEXT_USE_LIBRARY_FD
    let stage2_ext_bytes = build_aarch64_so(
        "libstage2_ext.so",
        &[ElfExport {
            name: "ext_fn",
            code: &[0x9100_A800, 0xD65F_03C0], // add x0, x0, #42; ret
        }],
        None,
    );
    let mname2 = write_cstr(&mut emu, "stage2_ext");
    emu.cpu_mut()
        .reg_write(unicorn_engine::RegisterARM64::X8, 279)
        .unwrap();
    let fd2 = emu.call_address(svc_page, &[mname2, 1]).unwrap() as i32;
    let ext_buf = alloc_rw(&mut emu, stage2_ext_bytes.len());
    emu.cpu_mut().mem_write(ext_buf, &stage2_ext_bytes).unwrap();
    emu.call_address(p_write, &[fd2 as u64, ext_buf, stage2_ext_bytes.len() as u64])
        .unwrap();
    let extinfo = alloc_rw(&mut emu, 48);
    let mut info_bytes = [0u8; 48];
    info_bytes[0..8].copy_from_slice(&0x10u64.to_le_bytes()); // ANDROID_DLEXT_USE_LIBRARY_FD
    info_bytes[28..32].copy_from_slice(&fd2.to_le_bytes());
    emu.cpu_mut().mem_write(extinfo, &info_bytes).unwrap();
    let p_dlopen_ext = emu
        .register_hle_builtin("android_dlopen_ext", HleBuiltin::AndroidDlopenExt)
        .unwrap();
    let ext_handle = emu.call_address(p_dlopen_ext, &[0, 2, extinfo]).unwrap();
    assert_ne!(ext_handle, 0);
    let ext_sym = write_cstr(&mut emu, "ext_fn");
    let ext_fn_addr = emu.call_address(p_dlsym, &[ext_handle, ext_sym]).unwrap();
    assert_eq!(emu.call_address(ext_fn_addr, &[8]).unwrap(), 50);

    // 5. Restore post-dlopen EmuSnapshot (resets hits & memory) and pre-dlopen Tape (rewinds linker & dynamic_captures)!
    emu.restore_snapshot(&post_dlopen_snap).unwrap();
    assert_eq!(emu.native_hook_hits(hook_id), Some(0));
    assert_eq!(emu.call_address(fn_addr, &[5]).unwrap(), 75);
    assert_eq!(emu.native_hook_hits(hook_id), Some(1));

    emu.seek_tape(&pre_dlopen_tape, &TapeSelector::Latest).unwrap();
    assert_eq!(emu.dynamic_captures().len(), 0);
    assert_eq!(emu.list_native_hooks()[0].resolved_addr, None);

    // Re-dlopen after restore must rebind hook & produce identical result!
    hook_log.lock().unwrap().clear();
    let sym_fn_again = write_cstr(&mut emu, "stage2_fn");
    let handle_again = emu.call_address(p_dlopen, &[proc_fd_cstr, 2]).unwrap();
    let fn_again = emu.call_address(p_dlsym, &[handle_again, sym_fn_again]).unwrap();
    assert_ne!(fn_again, 0);
    assert_eq!(emu.call_address(fn_again, &[5]).unwrap(), 75);
    assert_eq!(emu.native_hook_hits(hook_id), Some(2));
}

#[test]
fn test_mprotect_smc_and_tracer_yield_parity() {
    let mut emu = AndroidEmulator::builder().build().unwrap();

    let p_mmap = emu.register_hle_builtin("mmap", HleBuiltin::Mmap).unwrap();
    let p_mprotect = emu
        .register_hle_builtin("mprotect", HleBuiltin::Mprotect)
        .unwrap();
    let p_memcpy = emu
        .register_hle_builtin("memcpy", HleBuiltin::Memcpy)
        .unwrap();

    // Allocate RW buffer via mmap (PROT_READ|PROT_WRITE = 3, MAP_PRIVATE|MAP_ANONYMOUS = 0x22)
    let code_buf = emu
        .call_address(p_mmap, &[0, PAGE_SIZE, 3, 0x22, (-1i64) as u64, 0])
        .unwrap();
    assert_ne!(code_buf, u64::MAX);

    // Write v1: mov x0, #11; ret (0xD2800160, 0xD65F03C0)
    let v1: [u32; 2] = [0xD280_0160, 0xD65F_03C0];
    let mut v1_bytes = Vec::new();
    for i in v1 {
        v1_bytes.extend_from_slice(&i.to_le_bytes());
    }
    emu.cpu_mut().mem_write(code_buf, &v1_bytes).unwrap();

    // mprotect(RWX = 7)
    assert_eq!(emu.call_address(p_mprotect, &[code_buf, PAGE_SIZE, 7]).unwrap(), 0);
    assert_eq!(emu.call_address(code_buf, &[]).unwrap(), 11);

    // Now test SMC inside a SINGLE continuous execution!
    // Driver function at 0x4520_0000:
    //   1) blr x19          (calls code_buf v1 -> 11)
    //   2) mov x20, x0      (save 11)
    //   3) overwrite [x19] with v2: mov w9, #77 -> encode movz x0, #77 (0xD28009A0) via STR w9, [x19]!
    //      Even better: test BOTH guest STR write AND HLE mprotect(RWX) + memcpy!
    //   4) blr x19          (must execute v2 -> 77, NOT stale cached v1 -> 11!)
    //   5) add x0, x0, x20  (77 + 11 = 88)
    //   6) ret
    let driver = 0x4520_0000u64;
    emu.cpu_mut()
        .mem_map(driver, PAGE_SIZE, Prot::READ | Prot::EXEC)
        .unwrap();
    // Overwrite via HLE mprotect(RWX) + memcpy + blr:
    //   stp x29, x30, [sp, #-32]!
    //   stp x19, x20, [sp, #16]
    //   mov x19, x0          ; x19 = code_buf
    //   mov x20, x1          ; x20 = v2_src
    //   mov x21, x2          ; x21 = mprotect_fn (wait x21 not callee-saved? let's save on stack or use SVC #0 mprotect!)
    // Let's write v2 directly via STR W9, [X19] + SVC #0 SYS_MPROTECT(226) + BLR X19!
    // Wait: v2[0] = 0xD280_09A0 (mov x0, #77) -> movz w9, #0x09a0; movk w9, #0xd280, lsl #16; str w9, [x19]
    // And call SVC #0 SYS_MPROTECT(code_buf, 4096, 7) to verify SVC_MPROTECT flushes TB!
    let driver_insns: [u32; 15] = [
        0xA9BE_7BFD, // stp x29, x30, [sp, #-32]!
        0xA901_53F3, // stp x19, x20, [sp, #16]
        0xAA00_03F3, // mov x19, x0 (code_buf)
        0xD63F_0260, // blr x19     (v1 -> 11)
        0xAA00_03F4, // mov x20, x0 (save 11)
        0x5281_3409, // movz w9, #0x09a0
        0x72BA_5009, // movk w9, #0xd280, lsl #16 (w9 = 0xD28009A0 = mov x0, #77)
        0xB900_0269, // str w9, [x19]
        0xAA13_03E0, // mov x0, x19
        0xD282_0001, // mov x1, #0x1000
        0xD280_00E2, // mov x2, #7 (PROT_READ|PROT_WRITE|PROT_EXEC)
        0xD280_1C48, // mov x8, #226 (SYS_mprotect)
        0xD400_0001, // svc #0
        0xD63F_0260, // blr x19     (v2 -> 77)
        0x8B14_0000, // add x0, x0, x20 (77 + 11 = 88)
    ];
    let tail_insns: [u32; 3] = [
        0xA941_53F3, // ldp x19, x20, [sp, #16]
        0xA8C2_7BFD, // ldp x29, x30, [sp], #32
        0xD65F_03C0, // ret
    ];
    for (i, insn) in driver_insns.iter().chain(tail_insns.iter()).enumerate() {
        emu.cpu_mut()
            .mem_write(driver + (i as u64) * 4, &insn.to_le_bytes())
            .unwrap();
    }

    // Hook `driver` with on_enter (x1 = 0, read only) and on_leave (mutate x0 += 2 -> 90)
    // AND hook `code_buf` at raw Address to verify hooks + SMC + BinaryTracer!
    let code_hits = Arc::new(Mutex::new(0u64));
    let code_hits_c = Arc::clone(&code_hits);
    let _h_code = emu
        .add_native_hook(NativeHookSpec {
            target: NativeHookTarget::Address(code_buf),
            on_enter: Some(Box::new(move |_| {
                *code_hits_c.lock().unwrap() += 1;
            })),
            on_leave: None,
        })
        .unwrap();
    let h_driver = emu
        .add_native_hook(NativeHookSpec {
            target: NativeHookTarget::Address(driver),
            on_enter: Some(Box::new(|ctx| {
                ctx.set_slot(0, ctx.x(0).unwrap());
            })),
            on_leave: Some(Box::new(|ctx| {
                let v = ctx.ret_val().unwrap();
                ctx.set_ret_val(v + 2).unwrap();
            })),
        })
        .unwrap();

    // Test with BinaryTracer Full + snapshot/restore parity!
    let pre_snap = emu.capture_snapshot().unwrap();
    let mut tracer1 = BinaryTracer::new_in_memory_with_level(2048, TraceLevel::Full);
    tracer1.set_record_entry_regs(true);
    emu.set_tracer(tracer1).unwrap();
    let res1 = emu.call_address(driver, &[code_buf]).unwrap();
    assert_eq!(res1, 90, "11 + 77 + hook_leave(+2) = 90");
    assert_eq!(*code_hits.lock().unwrap(), 2);
    assert_eq!(emu.native_hook_hits(h_driver), Some(1));
    emu.detach_tracer().unwrap();
    let recs1: Vec<(u64, u32)> = emu
        .tracer()
        .records()
        .iter()
        .map(|r| (r.pc, r.opcode))
        .collect();

    // Restore snapshot, also verify HLE memcpy SMC on code_buf!
    emu.restore_snapshot(&pre_snap).unwrap();
    *code_hits.lock().unwrap() = 0;
    let mut tracer2 = BinaryTracer::new_in_memory_with_level(2048, TraceLevel::Full);
    tracer2.set_record_entry_regs(true);
    emu.set_tracer(tracer2).unwrap();
    let res2 = emu.call_address(driver, &[code_buf]).unwrap();
    assert_eq!(res2, 90);
    assert_eq!(*code_hits.lock().unwrap(), 2);
    assert_eq!(emu.native_hook_hits(h_driver), Some(1));
    emu.detach_tracer().unwrap();
    let recs2: Vec<(u64, u32)> = emu
        .tracer()
        .records()
        .iter()
        .map(|r| (r.pc, r.opcode))
        .collect();
    assert_eq!(recs1, recs2, "BinaryTracer records must be identical after restore");

    // Also test HLE memcpy overwriting code_buf -> v3: mov x0, #33; ret (0xD2800420)
    let v3_src = alloc_rw(&mut emu, 8);
    emu.cpu_mut().mem_write(v3_src, &0xD280_0420u32.to_le_bytes()).unwrap();
    emu.call_address(p_memcpy, &[code_buf, v3_src, 4]).unwrap();
    assert_eq!(emu.call_address(code_buf, &[]).unwrap(), 33);

    // Test YieldJni compatibility inside hooked function!
    // Function at 0x4520_0200:
    //   x0 = JNIEnv*, x1 = const char* name
    //   Call FindClass (JNI table slot 6 -> offset 48 = 0x30):
    //   stp x29, x30, [sp, #-16]!
    //   ldr x9, [x0]
    //   ldr x9, [x9, #0x30]
    //   blr x9
    //   add x0, x0, #5
    //   ldp x29, x30, [sp], #16
    //   ret
    let jni_fn = driver + 0x200;
    let jni_insns: [u32; 7] = [
        0xA9BF_7BFD,
        0xF940_0009,
        0xF940_1929,
        0xD63F_0120,
        0x9100_1400,
        0xA8C1_7BFD,
        0xD65F_03C0,
    ];
    for (i, insn) in jni_insns.iter().enumerate() {
        emu.cpu_mut()
            .mem_write(jni_fn + (i as u64) * 4, &insn.to_le_bytes())
            .unwrap();
    }
    let h_jni = emu
        .add_native_hook(NativeHookSpec {
            target: NativeHookTarget::Address(jni_fn),
            on_enter: Some(Box::new(|ctx| {
                ctx.set_slot(9, 7);
            })),
            on_leave: Some(Box::new(|ctx| {
                let v = ctx.ret_val().unwrap();
                let bonus = ctx.get_slot(9).unwrap();
                ctx.set_ret_val(v + bonus).unwrap();
            })),
        })
        .unwrap();

    let env_ptr = emu.jni().jni_env_ptr();
    let cls_name = write_cstr(&mut emu, "test/Hook");
    let mut step = emu
        .start_call_ext_debug(jni_fn, &[env_ptr, cls_name], &[], &[], 0, &[], |_, _, _| {})
        .unwrap();
    let mut yielded = false;
    loop {
        match step {
            CallExtStep::YieldJni { request, frame } => {
                yielded = true;
                assert!(matches!(request, JniYieldRequest::FindClass { .. }));
                step = emu
                    .resume_call_ext_debug(
                        frame,
                        JniYieldReply::Value(JValue::Object(JObjectRef(0x100))),
                        |_, _, _| {},
                    )
                    .unwrap();
            }
            CallExtStep::Done { x0, .. } => {
                // 0x100 (JNI) + 5 (body) + 7 (on_leave) = 0x10C
                assert_eq!(x0, 0x10C);
                break;
            }
        }
    }
    assert!(yielded);
    assert_eq!(emu.native_hook_hits(h_jni), Some(1));

    assert!(emu.remove_native_hook(h_jni));
    assert!(!emu.remove_native_hook(h_jni));
    emu.clear_native_hooks();
    assert!(emu.list_native_hooks().is_empty());
}

#[test]
fn test_memfd_mmap_shared_and_offset_hook() {
    let mut emu = AndroidEmulator::builder().build().unwrap();
    let so_bytes = build_aarch64_so(
        "liboffset.so",
        &[ElfExport {
            name: "compute",
            code: &[0x9100_2800, 0xD65F_03C0], // add x0, x0, #10; ret
        }],
        None,
    );

    let p_memfd_create = emu
        .register_hle_builtin("memfd_create", HleBuiltin::MemfdCreate)
        .unwrap();
    let p_ftruncate = emu
        .register_hle_builtin("ftruncate", HleBuiltin::Ftruncate)
        .unwrap();
    let p_mmap = emu.register_hle_builtin("mmap", HleBuiltin::Mmap).unwrap();
    let p_msync = emu.register_hle_builtin("msync", HleBuiltin::Msync).unwrap();
    let p_munmap = emu
        .register_hle_builtin("munmap", HleBuiltin::Munmap)
        .unwrap();
    let p_dlopen = emu
        .register_hle_builtin("dlopen", HleBuiltin::Dlopen)
        .unwrap();
    let p_dlsym = emu
        .register_hle_builtin("dlsym", HleBuiltin::Dlsym)
        .unwrap();

    let name = write_cstr(&mut emu, "shared_so");
    let fd = emu.call_address(p_memfd_create, &[name, 1]).unwrap() as i32;
    assert!(fd >= 3);
    assert_eq!(
        emu.call_address(p_ftruncate, &[fd as u64, so_bytes.len() as u64])
            .unwrap(),
        0
    );
    // MAP_SHARED = 0x01, PROT_READ|PROT_WRITE = 3
    let mapped = emu
        .call_address(p_mmap, &[0, so_bytes.len() as u64, 3, 0x01, fd as u64, 0])
        .unwrap();
    assert_ne!(mapped, u64::MAX);
    emu.cpu_mut().mem_write(mapped, &so_bytes).unwrap();
    assert_eq!(
        emu.call_address(p_msync, &[mapped, so_bytes.len() as u64, 4])
            .unwrap(),
        0
    );
    assert_eq!(
        emu.call_address(p_munmap, &[mapped, so_bytes.len() as u64])
            .unwrap(),
        0
    );

    let h_off = emu
        .add_native_hook(NativeHookSpec {
            target: NativeHookTarget::Offset {
                library: "liboffset.so".to_string(),
                offset: 0x0200,
            },
            on_enter: Some(Box::new(|ctx| {
                let x0 = ctx.x(0).unwrap();
                ctx.set_x(0, x0 * 2).unwrap();
            })),
            on_leave: Some(Box::new(|ctx| {
                let ret = ctx.ret_val().unwrap();
                ctx.set_ret_val(ret + 3).unwrap();
            })),
        })
        .unwrap();

    let fd_path = write_cstr(&mut emu, &format!("/proc/self/fd/{fd}"));
    let handle = emu.call_address(p_dlopen, &[fd_path, 2]).unwrap();
    assert_ne!(handle, 0);
    let sym = write_cstr(&mut emu, "compute");
    let fn_addr = emu.call_address(p_dlsym, &[handle, sym]).unwrap();
    assert_ne!(fn_addr, 0);

    // 7 * 2 (on_enter) + 10 (body) + 3 (on_leave) = 27
    assert_eq!(emu.call_address(fn_addr, &[7]).unwrap(), 27);
    assert_eq!(emu.native_hook_hits(h_off), Some(1));
}

