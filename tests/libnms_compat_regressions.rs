use std::fs;
use std::process::Command;

use runidbg_arm64_emu_tracer::cpu::DEFAULT_STACK_GUARD;
use runidbg_arm64_emu_tracer::emulator::AndroidEmulator;
use runidbg_arm64_emu_tracer::good64::assemble;
use runidbg_arm64_emu_tracer::loader::trampoline::{
    HleBuiltin, HLE_DATA_BASE, HLE_DATA_SIZE, TRAMPOLINE_BASE, TRAMPOLINE_SIZE,
};
use runidbg_arm64_emu_tracer::memory::PAGE_SIZE;
use runidbg_arm64_emu_tracer::tracer::{
    resolve_sibling_ext_path, BinaryTracer, DecompileOptions, RodataSegment, StringScanOptions,
    TaintSeed, TraceArchive, TraceArchivePackOptions, TraceLevel, TraceReader, VmAnalysisOptions,
};
use unicorn_engine::unicorn_const::Prot;

fn read_bytes(emu: &AndroidEmulator, addr: u64, len: usize) -> Vec<u8> {
    emu.uc().mem_read_as_vec(addr, len).unwrap()
}

fn read_u64(emu: &AndroidEmulator, addr: u64) -> u64 {
    let b = read_bytes(emu, addr, 8);
    u64::from_le_bytes(b.try_into().unwrap())
}

fn write_bytes(emu: &mut AndroidEmulator, addr: u64, data: &[u8]) {
    emu.uc_mut().mem_write(addr, data).unwrap();
}

fn map_mem(emu: &mut AndroidEmulator, addr: u64, size: u64, prot: Prot) {
    emu.uc_mut().mem_map(addr, size, prot).unwrap();
}

fn put_u16(buf: &mut [u8], off: usize, v: u16) {
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

fn put_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn put_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

/// 构造一个带 `R_AARCH64_GLOB_DAT` 数据符号重定位（`environ` / `__sF` / `stderr` / `__stack_chk_guard` / 未实现 `STT_OBJECT`）
/// 以及一个可导出的 `.init_array` + `check_data_syms` 函数的最小 AArch64 ELF 共享库。
fn build_data_sym_elf() -> Vec<u8> {
    const DYNSTR_OFF: u64 = 0x0200;
    const DYNSYM_OFF: u64 = 0x0300;
    const RELA_OFF: u64 = 0x0480;
    const HASH_OFF: u64 = 0x0580;
    const DYN_OFF: u64 = 0x0600;
    const GOT_BASE: u64 = 0x0700;
    const CODE_OFF: u64 = 0x0100;
    const INIT_ARRAY_OFF: u64 = 0x0780;

    let mut img = vec![0u8; 0x1000];

    // ELF64 header
    img[0..4].copy_from_slice(b"\x7fELF");
    img[4] = 2; // ELFCLASS64
    img[5] = 1; // ELFDATA2LSB
    img[6] = 1;
    put_u16(&mut img, 16, 3); // ET_DYN
    put_u16(&mut img, 18, 183); // EM_AARCH64
    put_u32(&mut img, 20, 1);
    put_u64(&mut img, 32, 64); // e_phoff
    put_u16(&mut img, 52, 64); // e_ehsize
    put_u16(&mut img, 54, 56); // e_phentsize
    put_u16(&mut img, 56, 2); // e_phnum

    // PT_LOAD (RWX, 1 page)
    let ph0 = 64usize;
    put_u32(&mut img, ph0, 1); // PT_LOAD
    put_u32(&mut img, ph0 + 4, 7); // PF_R | PF_W | PF_X
    put_u64(&mut img, ph0 + 8, 0);
    put_u64(&mut img, ph0 + 16, 0);
    put_u64(&mut img, ph0 + 24, 0);
    let img_len = img.len() as u64;
    put_u64(&mut img, ph0 + 32, img_len);
    put_u64(&mut img, ph0 + 40, img_len);
    put_u64(&mut img, ph0 + 48, 0x1000);

    // PT_DYNAMIC
    let ph1 = 64 + 56;
    put_u32(&mut img, ph1, 2); // PT_DYNAMIC
    put_u32(&mut img, ph1 + 4, 6); // PF_R | PF_W
    put_u64(&mut img, ph1 + 8, DYN_OFF);
    put_u64(&mut img, ph1 + 16, DYN_OFF);
    put_u64(&mut img, ph1 + 24, DYN_OFF);
    put_u64(&mut img, ph1 + 32, 12 * 16);
    put_u64(&mut img, ph1 + 40, 12 * 16);
    put_u64(&mut img, ph1 + 48, 8);

    // .init_array / check_data_syms @ 0x0100:
    // 1. 经 GOT[0] (&environ) 解引用两次得到 environ[0] (char*)
    // 2. 经 GOT[4] (&unimpl_global_obj) 读初值（应为 0）并写入 0x12345678（验证 RW 可写！）
    // 3. 返回 environ[0] 指针
    let adr_encode = |rd: u32, imm: i32| -> u32 {
        let u = imm as u32;
        let immlo = u & 0x3;
        let immhi = (u >> 2) & 0x7FFFF;
        0x1000_0000 | (immlo << 29) | (immhi << 5) | rd
    };
    let insns: [u32; 9] = [
        adr_encode(8, (GOT_BASE - CODE_OFF) as i32), // +0x00: adr x8, GOT[0] (&environ)
        0xF940_0108,                                 // +0x04: ldr x8, [x8]         -> &environ
        0xF940_0108, // +0x08: ldr x8, [x8]         -> environ (char**)
        0xF940_0100, // +0x0c: ldr x0, [x8]         -> environ[0] (char*)
        adr_encode(9, (GOT_BASE + 32 - (CODE_OFF + 16)) as i32), // +0x10: adr x9, GOT[4] (&unimpl_global_obj)
        0xF940_0129, // +0x14: ldr x9, [x9]         -> &unimpl_global_obj
        0xD28A_CF0A, // +0x18: mov x10, #0x5678
        0xF900_012A, // +0x1c: str x10, [x9]        -> write RW fallback
        0xD65F_03C0, // +0x20: ret
    ];
    for (i, &insn) in insns.iter().enumerate() {
        put_u32(&mut img, CODE_OFF as usize + i * 4, insn);
    }

    // .dynstr
    let names = [
        "check_data_syms",
        "environ",
        "__sF",
        "stderr",
        "__stack_chk_guard",
        "unimpl_global_obj",
    ];
    let mut strtab = vec![0u8];
    let mut name_offs = Vec::new();
    for n in names {
        name_offs.push(strtab.len() as u32);
        strtab.extend_from_slice(n.as_bytes());
        strtab.push(0);
    }
    img[DYNSTR_OFF as usize..DYNSTR_OFF as usize + strtab.len()].copy_from_slice(&strtab);

    // .dynsym: [0]=UNDEF, [1]=check_data_syms(FUNC), [2..=6]=data symbols (STT_OBJECT = 1, STB_GLOBAL = 1 -> 0x11)
    let sym1 = DYNSYM_OFF as usize + 24;
    put_u32(&mut img, sym1, name_offs[0]);
    img[sym1 + 4] = 0x12; // STB_GLOBAL | STT_FUNC
    put_u16(&mut img, sym1 + 6, 1);
    put_u64(&mut img, sym1 + 8, CODE_OFF);

    for idx in 0..5usize {
        let off = DYNSYM_OFF as usize + (idx + 2) * 24;
        put_u32(&mut img, off, name_offs[idx + 1]);
        img[off + 4] = 0x11; // STB_GLOBAL | STT_OBJECT
        put_u16(&mut img, off + 6, 0); // SHN_UNDEF
        put_u64(&mut img, off + 8, 0);
        put_u64(&mut img, off + 16, if idx == 4 { 128 } else { 8 });
    }

    // .rela.dyn: 5x R_AARCH64_GLOB_DAT (1025) + 1x R_AARCH64_RELATIVE (1027) for INIT_ARRAY_OFF
    for idx in 0..5usize {
        let r = RELA_OFF as usize + idx * 24;
        put_u64(&mut img, r, GOT_BASE + (idx as u64) * 8);
        put_u64(&mut img, r + 8, (((idx + 2) as u64) << 32) | 1025);
        put_u64(&mut img, r + 16, 0);
    }
    let r_init = RELA_OFF as usize + 5 * 24;
    put_u64(&mut img, r_init, INIT_ARRAY_OFF);
    put_u64(&mut img, r_init + 8, 1027); // R_AARCH64_RELATIVE
    put_u64(&mut img, r_init + 16, CODE_OFF);

    // DT_HASH (nbucket=1, nchain=7)
    let h = HASH_OFF as usize;
    put_u32(&mut img, h, 1);
    put_u32(&mut img, h + 4, 7);
    put_u32(&mut img, h + 8, 1);

    // .dynamic
    let dyn_entries: [(u64, u64); 12] = [
        (4, HASH_OFF),
        (5, DYNSTR_OFF),
        (6, DYNSYM_OFF),
        (10, strtab.len() as u64),
        (11, 24),
        (7, RELA_OFF),
        (8, 6 * 24),
        (9, 24),
        (25, INIT_ARRAY_OFF),
        (27, 8),
        (0, 0),
        (0, 0),
    ];
    for (i, &(tag, val)) in dyn_entries.iter().enumerate() {
        let off = DYN_OFF as usize + i * 16;
        put_u64(&mut img, off, tag);
        put_u64(&mut img, off + 8, val);
    }
    img
}

#[test]
fn test_p0_builtin_libc_data_symbols_and_stt_object_fallback() {
    let elf = build_data_sym_elf();
    let mut emu = AndroidEmulator::builder()
        .package_name("com.test.libnms")
        .build()
        .expect("build emulator");
    let module = emu
        .load_library_bytes("libdata_test.so", &elf, true)
        .expect("load_library_bytes with .init_array dereferencing environ must succeed");

    let got_base = module.base_addr + 0x0700;
    let got_environ = read_u64(&emu, got_base);
    let got_sf = read_u64(&emu, got_base + 8);
    let got_stderr = read_u64(&emu, got_base + 16);
    let got_guard = read_u64(&emu, got_base + 24);
    let got_unimpl = read_u64(&emu, got_base + 32);

    for (name, addr) in [
        ("environ", got_environ),
        ("__sF", got_sf),
        ("stderr", got_stderr),
        ("__stack_chk_guard", got_guard),
        ("unimpl_global_obj", got_unimpl),
    ] {
        assert!(
            !(TRAMPOLINE_BASE..TRAMPOLINE_BASE + TRAMPOLINE_SIZE).contains(&addr),
            "数据符号 {name} 不得落入可执行 HLE 跳板区: {addr:#x}"
        );
        assert!(
            (HLE_DATA_BASE..HLE_DATA_BASE + HLE_DATA_SIZE).contains(&addr),
            "数据符号 {name} 应位于 RW HLE 数据区: {addr:#x}"
        );
    }

    // 校验 environ -> char** -> "ANDROID_ROOT=/system" ... NULL
    let envp = read_u64(&emu, got_environ);
    let first_env_ptr = read_u64(&emu, envp);
    let first_env_bytes = read_bytes(&emu, first_env_ptr, 20);
    assert_eq!(&first_env_bytes, b"ANDROID_ROOT=/system");

    // 校验 *stderr == __sF + 2 * 152 且 fd == 2
    let stderr_fp = read_u64(&emu, got_stderr);
    assert_eq!(stderr_fp, got_sf + 2 * 152);
    let stderr_fd = u32::from_le_bytes(read_bytes(&emu, stderr_fp, 4).try_into().unwrap());
    assert_eq!(stderr_fd, 2);

    // 校验 __stack_chk_guard 值与 TLS 栈金丝雀一致
    assert_eq!(read_u64(&emu, got_guard), DEFAULT_STACK_GUARD);

    // 校验 .init_array 对未实现 STT_OBJECT 的写入成功，且其余字节保持清零
    assert_eq!(read_u64(&emu, got_unimpl), 0x5678);
    assert_eq!(read_u64(&emu, got_unimpl + 8), 0);

    // 再次显式调用 check_data_syms 验证返回 environ[0]
    let fn_addr = *module.symbols.get("check_data_syms").unwrap();
    let ret_ptr = emu.call_address(fn_addr, &[]).unwrap();
    assert_eq!(ret_ptr, first_env_ptr);

    // 验证 .rtape 存档/恢复完整保留 HLE 数据符号区（data_symbols / next_data_addr / data_mapped_end）
    let tape_path =
        std::env::temp_dir().join(format!("runidbg_p0_hled_{}.rtape", std::process::id()));
    emu.save_tape(&tape_path, "after_data_sym_load").unwrap();
    let (mut restored, _) = AndroidEmulator::from_tape(
        &tape_path,
        runidbg_arm64_emu_tracer::backend::BackendKind::Unicorn,
    )
    .unwrap();
    assert_eq!(read_u64(&restored, got_unimpl), 0x5678);
    // 恢复后再次调用 check_data_syms 应返回同一 environ[0]
    let ret_ptr2 = restored.call_address(fn_addr, &[]).unwrap();
    assert_eq!(ret_ptr2, first_env_ptr);
    let _ = fs::remove_file(&tape_path);
}

/// 构造一个带 `_ctype_` `R_AARCH64_GLOB_DAT` 重定位及 ARM64 查表函数 `lookup_ctype(int c)` 的最小 ELF64：
/// `lookup_ctype(w0)` 执行与 Bionic/libc++ 完全一致的 `ldr x8, [got]; ldr x8, [x8]; add x8, x8, w0, sxtw; ldrb w0, [x8, #1]; ret`
fn build_ctype_reloc_elf(sym_info: u8) -> Vec<u8> {
    const TOTAL_SIZE: usize = 0x1000;
    const CODE_OFF: u64 = 0x0200;
    const DYN_OFF: u64 = 0x0300;
    const DYNSYM_OFF: u64 = 0x0400;
    const DYNSTR_OFF: u64 = 0x0500;
    const HASH_OFF: u64 = 0x0580;
    const RELA_OFF: u64 = 0x0600;
    const GOT_BASE: u64 = 0x0700;

    let mut img = vec![0u8; TOTAL_SIZE];
    img[0..4].copy_from_slice(b"\x7fELF");
    img[4] = 2;
    img[5] = 1;
    img[6] = 1;
    put_u16(&mut img, 16, 3); // ET_DYN
    put_u16(&mut img, 18, 183); // EM_AARCH64
    put_u32(&mut img, 20, 1);
    put_u64(&mut img, 32, 64);
    put_u16(&mut img, 52, 64);
    put_u16(&mut img, 54, 56);
    put_u16(&mut img, 56, 2);

    // PT_LOAD RWX
    let ph0 = 64usize;
    put_u32(&mut img, ph0, 1);
    put_u32(&mut img, ph0 + 4, 7);
    put_u64(&mut img, ph0 + 8, 0);
    put_u64(&mut img, ph0 + 16, 0);
    put_u64(&mut img, ph0 + 24, 0);
    put_u64(&mut img, ph0 + 32, TOTAL_SIZE as u64);
    put_u64(&mut img, ph0 + 40, TOTAL_SIZE as u64);
    put_u64(&mut img, ph0 + 48, 0x1000);

    // PT_DYNAMIC
    let ph1 = 64 + 56;
    put_u32(&mut img, ph1, 2);
    put_u32(&mut img, ph1 + 4, 6);
    put_u64(&mut img, ph1 + 8, DYN_OFF);
    put_u64(&mut img, ph1 + 16, DYN_OFF);
    put_u64(&mut img, ph1 + 24, DYN_OFF);
    put_u64(&mut img, ph1 + 32, 0x100);
    put_u64(&mut img, ph1 + 40, 0x100);
    put_u64(&mut img, ph1 + 48, 8);

    // lookup_ctype(int w0):
    //   +0x00: adr  x8, GOT_BASE (+0x500 from +0x200)
    //   +0x04: ldr  x8, [x8]            ; x8 = &_ctype_
    //   +0x08: ldr  x8, [x8]            ; x8 = _ctype_
    //   +0x0c: add  x8, x8, w0, sxtw    ; x8 = _ctype_ + (int64_t)(int32_t)w0
    //   +0x10: ldrb w0, [x8, #1]        ; w0 = (_ctype_ + 1)[c]
    //   +0x14: ret
    let adr_encode = |rd: u32, imm: i32| -> u32 {
        let u = imm as u32;
        let immlo = u & 0x3;
        let immhi = (u >> 2) & 0x7FFFF;
        0x1000_0000 | (immlo << 29) | (immhi << 5) | rd
    };
    let insns: [u32; 6] = [
        adr_encode(8, (GOT_BASE - CODE_OFF) as i32),
        0xF940_0108, // ldr x8, [x8]
        0xF940_0108, // ldr x8, [x8]
        0x8B20_C108, // add x8, x8, w0, sxtw
        0x3940_0500, // ldrb w0, [x8, #1]
        0xD65F_03C0, // ret
    ];
    for (i, &insn) in insns.iter().enumerate() {
        put_u32(&mut img, CODE_OFF as usize + i * 4, insn);
    }

    let names = ["lookup_ctype", "_ctype_"];
    let mut strtab = vec![0u8];
    let mut name_offs = Vec::new();
    for n in names {
        name_offs.push(strtab.len() as u32);
        strtab.extend_from_slice(n.as_bytes());
        strtab.push(0);
    }
    img[DYNSTR_OFF as usize..DYNSTR_OFF as usize + strtab.len()].copy_from_slice(&strtab);

    // .dynsym: [0]=UNDEF, [1]=lookup_ctype, [2]=_ctype_
    let sym1 = DYNSYM_OFF as usize + 24;
    put_u32(&mut img, sym1, name_offs[0]);
    img[sym1 + 4] = 0x12; // STB_GLOBAL | STT_FUNC
    put_u16(&mut img, sym1 + 6, 1);
    put_u64(&mut img, sym1 + 8, CODE_OFF);

    let sym2 = DYNSYM_OFF as usize + 48;
    put_u32(&mut img, sym2, name_offs[1]);
    img[sym2 + 4] = sym_info; // STT_OBJECT (0x11) or STT_NOTYPE (0x10)
    put_u16(&mut img, sym2 + 6, 0);
    put_u64(&mut img, sym2 + 8, 0);
    put_u64(&mut img, sym2 + 16, 8);

    // .rela.dyn: R_AARCH64_GLOB_DAT (1025) for _ctype_
    put_u64(&mut img, RELA_OFF as usize, GOT_BASE);
    put_u64(&mut img, RELA_OFF as usize + 8, (2u64 << 32) | 1025);
    put_u64(&mut img, RELA_OFF as usize + 16, 0);

    // DT_HASH (nbucket=1, nchain=3)
    put_u32(&mut img, HASH_OFF as usize, 1);
    put_u32(&mut img, HASH_OFF as usize + 4, 3);
    put_u32(&mut img, HASH_OFF as usize + 8, 1);

    let dyn_entries: [(u64, u64); 10] = [
        (4, HASH_OFF),
        (5, DYNSTR_OFF),
        (6, DYNSYM_OFF),
        (10, strtab.len() as u64),
        (11, 24),
        (7, RELA_OFF),
        (8, 24),
        (9, 24),
        (0, 0),
        (0, 0),
    ];
    for (i, &(tag, val)) in dyn_entries.iter().enumerate() {
        let off = DYN_OFF as usize + i * 16;
        put_u64(&mut img, off, tag);
        put_u64(&mut img, off + 8, val);
    }
    img
}

fn expected_bionic_ctype_mask(ch: i32) -> u8 {
    if !(0..=127).contains(&ch) {
        return 0x00;
    }
    match ch as u8 {
        0x00..=0x08 | 0x0e..=0x1f | 0x7f => 0x20, // _CTYPE_C
        0x09..=0x0d => 0x28,                      // _CTYPE_C | _CTYPE_S
        0x20 => 0x88,                             // _CTYPE_B | _CTYPE_S
        b'0'..=b'9' => 0x04,                      // _CTYPE_D
        b'A'..=b'F' => 0x41,                      // _CTYPE_U | _CTYPE_X
        b'G'..=b'Z' => 0x01,                      // _CTYPE_U
        b'a'..=b'f' => 0x42,                      // _CTYPE_L | _CTYPE_X
        b'g'..=b'z' => 0x02,                      // _CTYPE_L
        _ => 0x10,                                // _CTYPE_P
    }
}

#[test]
fn test_bionic_ctype_builtin_data_symbol() {
    use runidbg_arm64_emu_tracer::loader::trampoline::{HleBuiltin, TrampolineTable};

    assert!(TrampolineTable::is_builtin_data_symbol("_ctype_"));

    let mut emu = AndroidEmulator::builder()
        .package_name("com.test.ctype")
        .build()
        .expect("build emulator");

    // 1. 通过真实 ELF R_AARCH64_GLOB_DAT（同时覆盖 STT_OBJECT=0x11 与 STT_NOTYPE=0x10）加载并执行 ARM64 查表
    let elf_obj = build_ctype_reloc_elf(0x11);
    let mod_obj = emu
        .load_library_bytes("libctype_obj.so", &elf_obj, false)
        .expect("load STT_OBJECT _ctype_ ELF");
    let got_obj = read_u64(&emu, mod_obj.base_addr + 0x0700);
    assert!(
        (HLE_DATA_BASE..HLE_DATA_BASE + HLE_DATA_SIZE).contains(&got_obj),
        "_ctype_ 必须位于 RW HLE 数据区: {got_obj:#x}"
    );

    let elf_notype = build_ctype_reloc_elf(0x10);
    let mod_notype = emu
        .load_library_bytes("libctype_notype.so", &elf_notype, false)
        .expect("load STT_NOTYPE _ctype_ ELF");
    let got_notype = read_u64(&emu, mod_notype.base_addr + 0x0700);
    assert_eq!(
        got_notype, got_obj,
        "STT_NOTYPE 与 STT_OBJECT 应解析到同一 &_ctype_ 槽位"
    );

    // 2. 通过 dlsym(NULL, "_ctype_") 与 dlsym(dlopen("libc.so"), "_ctype_") 验证返回同一地址
    let dlsym_addr = emu
        .register_hle_builtin("dlsym", HleBuiltin::Dlsym)
        .expect("register dlsym");
    let dlopen_addr = emu
        .register_hle_builtin("dlopen", HleBuiltin::Dlopen)
        .expect("register dlopen");
    let sym_buf = 0x4102_0000u64;
    map_mem(&mut emu, sym_buf, PAGE_SIZE, Prot::READ | Prot::WRITE);
    write_bytes(&mut emu, sym_buf, b"_ctype_\0");
    write_bytes(&mut emu, sym_buf + 0x40, b"libc.so\0");
    let ctype_from_null = emu
        .call_address(dlsym_addr, &[0, sym_buf])
        .expect("dlsym(NULL, _ctype_)");
    let libc_handle = emu
        .call_address(dlopen_addr, &[sym_buf + 0x40, 2])
        .expect("dlopen(libc.so)");
    let ctype_from_libc = emu
        .call_address(dlsym_addr, &[libc_handle, sym_buf])
        .expect("dlsym(libc.so, _ctype_)");
    assert_eq!(ctype_from_null, got_obj);
    assert_eq!(ctype_from_libc, got_obj);

    // 3. 全量校验 257 字节表（EOF=-1 及 0..=255），并用真实 ARM64 代码校验代表性字符与符号扩展 EOF=-1
    let table_ptr = read_u64(&emu, got_obj);
    assert!(
        (HLE_DATA_BASE..HLE_DATA_BASE + HLE_DATA_SIZE).contains(&table_ptr),
        "_ctype_ 指向的 257B 分类表必须位于 HLE 数据区: {table_ptr:#x}"
    );
    let table = read_bytes(&emu, table_ptr, 257);
    for ch in -1i32..=255i32 {
        assert_eq!(
            table[(ch + 1) as usize],
            expected_bionic_ctype_mask(ch),
            "Bionic _ctype_ 表项 ch={ch} 不匹配"
        );
    }

    // 显式独立校验关键 ASCII 类别（对照 AOSP Bionic <ctype.h> 常量，避免循环辅助函数同源盲点）
    assert_eq!(table[0], 0x00); // EOF
    assert_eq!(table[1 + b'\t' as usize], 0x20 | 0x08); // _CTYPE_C | _CTYPE_S (不含 _CTYPE_B)
    assert_eq!(table[1 + b' ' as usize], 0x80 | 0x08); // _CTYPE_B | _CTYPE_S
    assert_eq!(table[1 + b'0' as usize], 0x04); // _CTYPE_D (不含 _CTYPE_X)
    assert_eq!(table[1 + b'A' as usize], 0x01 | 0x40); // _CTYPE_U | _CTYPE_X
    assert_eq!(table[1 + b'a' as usize], 0x02 | 0x40); // _CTYPE_L | _CTYPE_X

    let lookup_fn = *mod_obj.symbols.get("lookup_ctype").unwrap();
    for ch in [
        -1i32,
        0x00,
        0x08,
        b'\t' as i32,
        b'\n' as i32,
        0x0d,
        0x1f,
        b' ' as i32,
        b'!' as i32,
        b'/' as i32,
        b'0' as i32,
        b'9' as i32,
        b':' as i32,
        b'@' as i32,
        b'A' as i32,
        b'F' as i32,
        b'G' as i32,
        b'Z' as i32,
        b'[' as i32,
        b'`' as i32,
        b'a' as i32,
        b'f' as i32,
        b'g' as i32,
        b'z' as i32,
        b'{' as i32,
        b'~' as i32,
        0x7f,
        0x80,
        0xff,
    ] {
        let got_mask = emu
            .call_address(lookup_fn, &[ch as u32 as u64])
            .expect("call lookup_ctype");
        assert_eq!(
            got_mask,
            expected_bionic_ctype_mask(ch) as u64,
            "ARM64 lookup_ctype({ch}) 64 位返回值（含 ldrb 零扩展）不匹配"
        );
    }

    // 4. 负例：若畸形 ELF 以 STT_FUNC 声明 `_ctype_`，不得落入 RW HLE_DATA_BASE
    let elf_func = build_ctype_reloc_elf(0x12); // STB_GLOBAL | STT_FUNC
    let mod_func = emu
        .load_library_bytes("libctype_func_neg.so", &elf_func, false)
        .expect("load STT_FUNC _ctype_ negative ELF");
    let got_func = read_u64(&emu, mod_func.base_addr + 0x0700);
    assert!(
        !(HLE_DATA_BASE..HLE_DATA_BASE + HLE_DATA_SIZE).contains(&got_func),
        "STT_FUNC 重定位不得落入 RW HLE 数据区: {got_func:#x}"
    );

    // 5. 校验 .rtape 存档/恢复完整持久化 `_ctype_` 槽位与 257B 分类表
    let tape_path =
        std::env::temp_dir().join(format!("runidbg_ctype_tape_{}.rtape", std::process::id()));
    emu.save_tape(&tape_path, "with_ctype").unwrap();
    let (mut restored, _) = AndroidEmulator::from_tape(
        &tape_path,
        runidbg_arm64_emu_tracer::backend::BackendKind::Unicorn,
    )
    .unwrap();
    assert_eq!(
        restored
            .call_address(lookup_fn, &[b'F' as u64])
            .expect("lookup_ctype after restore"),
        0x41
    );
    let _ = fs::remove_file(&tape_path);
}

#[test]
fn test_p1_faccessat_sysinfo_and_getppid_syscalls_and_hle() {
    let mut emu = AndroidEmulator::builder()
        .package_name("com.test.sys")
        .build()
        .unwrap();

    let code_addr = 0x4100_0000u64;
    let data_addr = 0x4101_0000u64;
    map_mem(&mut emu, code_addr, PAGE_SIZE, Prot::READ | Prot::EXEC);
    map_mem(&mut emu, data_addr, PAGE_SIZE, Prot::READ | Prot::WRITE);

    write_bytes(&mut emu, data_addr, b"/proc/self/maps\0");
    write_bytes(&mut emu, data_addr + 0x40, b"/sbin/su\0");

    let sysinfo_buf = data_addr + 0x100;
    let out_slots = data_addr + 0x200;

    // 依次执行:
    // 1. SYS_faccessat(48): /proc/self/maps -> 0
    // 2. SYS_faccessat(48): /sbin/su -> -2 (-ENOENT, 非 -38 -ENOSYS)
    // 3. SYS_faccessat2(439): /sbin/su -> -2
    // 4. SYS_sysinfo(179): sysinfo_buf -> 0
    let asm = r#"
        mov x19, x0          // data_addr
        mov x20, x1          // sysinfo_buf
        mov x21, x2          // out_slots

        movn x0, #99         // AT_FDCWD = -100
        mov x1, x19          // "/proc/self/maps"
        mov x2, #0
        mov x8, #48          // SYS_faccessat
        svc #0
        str x0, [x21, #0]

        movn x0, #99
        add x1, x19, #0x40   // "/sbin/su"
        mov x2, #0
        mov x8, #48          // SYS_faccessat
        svc #0
        str x0, [x21, #8]

        movn x0, #99
        add x1, x19, #0x40
        mov x2, #0
        mov x3, #0
        mov x8, #439         // SYS_faccessat2
        svc #0
        str x0, [x21, #16]

        mov x0, x20
        mov x8, #179         // SYS_sysinfo
        svc #0
        str x0, [x21, #24]
        ret
    "#;
    let bytes = assemble(asm, code_addr).unwrap();
    write_bytes(&mut emu, code_addr, &bytes);
    emu.call_address(code_addr, &[data_addr, sysinfo_buf, out_slots])
        .unwrap();

    assert_eq!(read_u64(&emu, out_slots) as i64, 0);
    assert_eq!(read_u64(&emu, out_slots + 8) as i64, -2);
    assert_eq!(read_u64(&emu, out_slots + 16) as i64, -2);
    assert_eq!(read_u64(&emu, out_slots + 24) as i64, 0);

    // 验证 AArch64 struct sysinfo 关键字段（相对开机时长，绝非 ~53.9 年 Unix 纪元秒）
    let si = read_bytes(&emu, sysinfo_buf, 112);
    let uptime = i64::from_le_bytes(si[0x00..0x08].try_into().unwrap());
    let totalram = u64::from_le_bytes(si[0x20..0x28].try_into().unwrap());
    let procs = u16::from_le_bytes(si[0x50..0x52].try_into().unwrap());
    let mem_unit = u32::from_le_bytes(si[0x68..0x6c].try_into().unwrap());
    assert!(
        (3600..86400).contains(&uptime),
        "uptime 应为合理相对开机秒数: {uptime}"
    );
    let cur_unix_sec = (emu.vfs().mono_clock_ns / 1_000_000_000) as i64;
    let boot_time = cur_unix_sec - uptime;
    assert!(
        boot_time > 1_699_000_000 && boot_time < cur_unix_sec,
        "time(NULL) - uptime 应为合理近期开机时间戳: boot_time={boot_time}"
    );
    assert!(totalram >= 4 * 1024 * 1024 * 1024, "totalram={totalram}");
    assert!(procs > 0, "procs={procs}");
    assert_eq!(mem_unit, 1);

    // 验证 libc HLE: getppid / faccessat (mode + flags + EFAULT) / sysinfo / getenv
    let getppid_addr = emu
        .register_hle_builtin("getppid", HleBuiltin::Getppid)
        .unwrap();
    assert_eq!(emu.call_address(getppid_addr, &[]).unwrap(), 1000);

    write_bytes(&mut emu, data_addr + 0x80, b"/dev/null\0");
    write_bytes(&mut emu, data_addr + 0xa0, b"\0");
    write_bytes(&mut emu, data_addr + 0xc0, b"ANDROID_ROOT\0");

    let faccessat_addr = emu
        .register_hle_builtin("faccessat", HleBuiltin::Faccessat)
        .unwrap();
    let ok_ret = emu
        .call_address(faccessat_addr, &[(-100i64) as u64, data_addr, 4, 0]) // R_OK on /proc/self/maps
        .unwrap() as i64;
    let ro_w_ret = emu
        .call_address(faccessat_addr, &[(-100i64) as u64, data_addr, 2, 0]) // W_OK on /proc/self/maps -> -1 (EACCES)
        .unwrap() as i64;
    let devnull_w_ret = emu
        .call_address(faccessat_addr, &[(-100i64) as u64, data_addr + 0x80, 2, 0]) // W_OK on /dev/null -> 0
        .unwrap() as i64;
    let empty_path_ret = emu
        .call_address(
            faccessat_addr,
            &[(-100i64) as u64, data_addr + 0xa0, 0, 0x1000], // AT_EMPTY_PATH
        )
        .unwrap() as i64;
    let bad_flags_ret = emu
        .call_address(faccessat_addr, &[(-100i64) as u64, data_addr, 0, 0x8000]) // invalid flags -> -1 (EINVAL)
        .unwrap() as i64;
    let efault_ret = emu
        .call_address(faccessat_addr, &[(-100i64) as u64, 0x1234_5678, 0, 0]) // unmapped ptr -> -1 (EFAULT)
        .unwrap() as i64;
    let miss_ret = emu
        .call_address(faccessat_addr, &[(-100i64) as u64, data_addr + 0x40, 0, 0])
        .unwrap() as i64;
    assert_eq!(ok_ret, 0);
    assert_eq!(ro_w_ret, -1);
    assert_eq!(devnull_w_ret, 0);
    assert_eq!(empty_path_ret, 0);
    assert_eq!(bad_flags_ret, -1);
    assert_eq!(efault_ret, -1);
    assert_eq!(miss_ret, -1);

    let getenv_addr = emu
        .register_hle_builtin("getenv", HleBuiltin::Getenv)
        .unwrap();
    let val_ptr = emu.call_address(getenv_addr, &[data_addr + 0xc0]).unwrap();
    assert_ne!(val_ptr, 0, "getenv(\"ANDROID_ROOT\") 应返回非空指针");
    assert_eq!(&read_bytes(&emu, val_ptr, 7), b"/system");

    let sysinfo_hle = emu
        .register_hle_builtin("sysinfo", HleBuiltin::Sysinfo)
        .unwrap();
    let si_hle_buf = data_addr + 0x300;
    assert_eq!(emu.call_address(sysinfo_hle, &[si_hle_buf]).unwrap(), 0);
    let si2 = read_bytes(&emu, si_hle_buf, 112);
    assert_eq!(u32::from_le_bytes(si2[0x68..0x6c].try_into().unwrap()), 1);
}

#[test]
fn test_p1_raw_rtrace_magic_ext_auto_load_and_triage_scans_trace() {
    let dir = std::env::temp_dir().join(format!("runidbg_p1_triage_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    // 1. raw .idx 命名成 .rtrace + 同级 .rtrace.ext（模拟 emu.trace.start({ output: "raw_named.rtrace" })）
    let raw_rtrace = dir.join("raw_named.rtrace");
    let raw_rtrace_ext = dir.join("raw_named.rtrace.ext");
    {
        let mut t =
            BinaryTracer::new_dual_mmap(&raw_rtrace, &raw_rtrace_ext, 64, 128, TraceLevel::Full)
                .unwrap();
        let regs = [0u64; 32];
        t.record_step(0x4000_1000, 0xD503_201F, &regs);
        t.record_mem_access(true, 0x7000_0000, 4, 0x4142_4344);
        t.finalize().unwrap();
    }

    // 2. .trace + .trace.ext（模拟 emu.trace.start({ output: "js_run.trace" })）
    let js_trace = dir.join("js_run.trace");
    let js_trace_ext = dir.join("js_run.trace.ext");
    {
        let mut t =
            BinaryTracer::new_dual_mmap(&js_trace, &js_trace_ext, 64, 128, TraceLevel::Full)
                .unwrap();
        let regs = [0u64; 32];
        t.record_step(0x4000_2000, 0xD503_201F, &regs);
        t.record_mem_access(true, 0x7000_0010, 4, 0x3132_3334);
        t.finalize().unwrap();
    }

    // 3. 真正的 RTRC 压缩归档 .rtrace
    let packed_rtrace = dir.join("packed.rtrace");
    TraceArchive::pack(
        &js_trace,
        Some(&js_trace_ext),
        &packed_rtrace,
        &TraceArchivePackOptions::default(),
    )
    .unwrap();

    // 4. 伴生文件噪声
    fs::write(dir.join("noise.modules"), "libfoo.so 0x40000000 0x10000\n").unwrap();

    // 验证 resolve_sibling_ext_path 严格按 RTRC magic 判断，而不是后缀
    assert_eq!(
        resolve_sibling_ext_path(&raw_rtrace),
        Some(raw_rtrace_ext.clone()),
        "raw .idx 命名的 .rtrace 应自动发现同级 .rtrace.ext"
    );
    assert_eq!(
        resolve_sibling_ext_path(&js_trace),
        Some(js_trace_ext.clone())
    );
    assert_eq!(
        resolve_sibling_ext_path(&packed_rtrace),
        None,
        "真正 RTRC 归档应返回 None 以使用内置 .ext"
    );

    // 验证 runidbg-cli triage <dir> --json 扫齐全部 3 份轨迹且 raw_named.rtrace 自动加载了 ext_events
    let cli = env!("CARGO_BIN_EXE_runidbg-cli");
    let out = Command::new(cli)
        .args(["triage", dir.to_str().unwrap(), "--json"])
        .output()
        .expect("run runidbg-cli triage");
    assert!(
        out.status.success(),
        "triage failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("\"total\":3"), "应扫出 3 份轨迹: {stdout}");
    assert!(stdout.contains("raw_named.rtrace"), "{stdout}");
    assert!(stdout.contains("js_run.trace"), "{stdout}");
    assert!(stdout.contains("packed.rtrace"), "{stdout}");
    // raw_named.rtrace 必须自动加载到 ext_events >= 1（不能是 0）
    let raw_pos = stdout.find("raw_named.rtrace").unwrap();
    let snippet = &stdout[raw_pos..stdout.len().min(raw_pos + 160)];
    assert!(
        !snippet.contains("\"ext_events\":0"),
        "raw_named.rtrace 应自动加载 .rtrace.ext: {snippet}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_p1_decompile_fold_rodata_backfills_hle_memcpy_and_rodata_segments() {
    let dir = std::env::temp_dir().join(format!("runidbg_p1_decompile_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let idx_path = dir.join("vmp_key.idx");
    let ext_path = dir.join("vmp_key.ext");

    let mut emu = AndroidEmulator::builder()
        .package_name("com.test.decompile")
        .build()
        .unwrap();
    let code_addr = 0x4000_1000u64;
    let rodata_addr = 0x4000_fb00u64;
    let scratch_addr = 0x4002_0000u64;
    let out_addr = 0x4002_0100u64;
    map_mem(&mut emu, code_addr, PAGE_SIZE, Prot::READ | Prot::EXEC);
    map_mem(&mut emu, rodata_addr & !0xFFF, PAGE_SIZE, Prot::READ);
    map_mem(&mut emu, scratch_addr, PAGE_SIZE, Prot::READ | Prot::WRITE);

    let ro_key: [u8; 6] = [0x11, 0x73, 0x93, 0x17, 0x2a, 0xae];
    let key_addr = rodata_addr + 0x0c; // 类似 .rodata +0x0fb0c
    write_bytes(&mut emu, key_addr, &ro_key);

    let memcpy_addr = emu
        .register_hle_builtin("memcpy", HleBuiltin::Memcpy)
        .unwrap();

    // 调用 HLE memcpy(scratch, key_addr, 6)，再逐字节异或 0x31 写到 out_addr[0..6]
    let asm = r#"
        stp x29, x30, [sp, #-32]!
        stp x19, x20, [sp, #16]
        mov x19, x0        // scratch
        mov x20, x3        // out_addr
        // memcpy(x0=scratch, x1=key_addr, x2=6) via blr x4
        blr x4
        mov x5, #0
        mov w7, #0x31
    loop:
        ldrb w6, [x19, x5]
        eor w6, w6, w7
        strb w6, [x20, x5]
        add x5, x5, #1
        cmp x5, #6
        b.lt loop
        ldp x19, x20, [sp, #16]
        ldp x29, x30, [sp], #32
        ret
    "#;
    let code = assemble(asm, code_addr).unwrap();
    write_bytes(&mut emu, code_addr, &code);

    let tracer =
        BinaryTracer::new_dual_mmap(&idx_path, &ext_path, 1024, 2048, TraceLevel::Full).unwrap();
    emu.set_tracer(tracer).unwrap();
    emu.attach_tracer(code_addr, code_addr + PAGE_SIZE).unwrap();
    emu.call_address(
        code_addr,
        &[scratch_addr, key_addr, 6, out_addr, memcpy_addr],
    )
    .unwrap();
    emu.detach_tracer().unwrap();
    emu.tracer_mut().finalize().unwrap();

    let expected_bytes: Vec<u8> = ro_key.iter().map(|b| b ^ 0x31).collect();
    assert_eq!(read_bytes(&emu, out_addr, 6), expected_bytes);

    let reader = TraceReader::open(&idx_path, Some(&ext_path)).unwrap();

    // Case A: 关闭 fold_rodata -> in_0 应自动回填出 11 73 93 17 2a ae 且 verify == Some(true)
    let rep_no_fold = reader.decompile_slice(
        &TaintSeed::Mem {
            addr: out_addr,
            len: 6,
        },
        &DecompileOptions {
            function_name: "key_xor_nofold".to_string(),
            ..Default::default()
        },
    );
    assert_eq!(
        rep_no_fold.verified,
        Some(true),
        "关闭 fold_rodata 时通过 HLE memcpy 合成写/MemRead 回填应达到 verify=PASS:\n{}",
        rep_no_fold.format_summary()
    );
    assert!(
        !rep_no_fold.c_code.contains("??"),
        "in_0 不应出现 ??:\n{}",
        rep_no_fold.c_code
    );
    assert!(
        rep_no_fold.c_code.contains("11 73 93 17 2a ae"),
        "in_0 应展示回填后的具体字节:\n{}",
        rep_no_fold.c_code
    );

    // Case B: 开启 fold_rodata -> .rodata 6 字节应全部折成常量，无输入参数且 verify == Some(true)
    let rep_fold = reader.decompile_slice(
        &TaintSeed::Mem {
            addr: out_addr,
            len: 6,
        },
        &DecompileOptions {
            fold_rodata: true,
            function_name: "key_xor_fold".to_string(),
            ..Default::default()
        },
    );
    assert_eq!(
        rep_fold.verified,
        Some(true),
        "开启 fold_rodata 应折叠 .rodata 且 verify=PASS:\n{}",
        rep_fold.format_summary()
    );
    assert!(
        rep_fold.inputs.is_empty(),
        "rodata 应被完全折叠为常量，当前 inputs={:?}\n{}",
        rep_fold.inputs,
        rep_fold.c_code
    );

    // Case C: 带 rodata_segments（即使 --stop-mem 钉死输入也能借助 rodata_segments 完成 verify=PASS）
    let rep_ro_seg = reader.decompile_slice(
        &TaintSeed::Mem {
            addr: out_addr,
            len: 6,
        },
        &DecompileOptions {
            fold_rodata: true,
            stop_mem_ranges: vec![(key_addr, 6)],
            rodata_segments: vec![RodataSegment {
                start: key_addr,
                data: ro_key.to_vec(),
            }],
            function_name: "key_xor_stopmem".to_string(),
            ..Default::default()
        },
    );
    assert_eq!(rep_ro_seg.verified, Some(true));
    assert!(!rep_ro_seg.c_code.contains("??"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_p2_strings_final_only_dedup_addr_and_nested_vmp_annotation() {
    let dir = std::env::temp_dir().join(format!("runidbg_p2_ux_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    // 1. strings --final-only 与 --dedup-addr 过滤同地址原地反复写（模拟 RC4 S-Box swap 刷屏）
    let s_idx = dir.join("rc4_strings.idx");
    let s_ext = dir.join("rc4_strings.ext");
    {
        let mut t =
            BinaryTracer::new_dual_mmap(&s_idx, &s_ext, 256, 512, TraceLevel::Full).unwrap();
        t.set_active(true);
        let stack_buf = 0x7FFF_E000u64;
        let regs = [0u64; 32];
        let mut seq = 1u32;
        let mut write_str = |s: &[u8]| {
            for (k, &b) in s.iter().enumerate() {
                t.record_step(0x4000_1000 + ((seq as u64) & 0xF) * 4, 0xD503_201F, &regs);
                t.record_mem_access(true, stack_buf + k as u64, 1, b as u64);
                seq += 1;
            }
        };
        // 模拟 RC4 初始化与多次滑动起始地址 swap 中间态（起始地址在 stack_buf+0/+1/+2 间漂移）
        write_str(b" !\"#$%&'()*+,-./0123\0");
        write_str(b"\x01!\"#$%&'()*+,-./0123\0");
        write_str(b"\x01\x02\"#$%&'()*+,-./0123\0");
        // 最终解密落盘的业务字符串
        write_str(b"secret_api_token_v06\0");
        // 再验证 --final-only 对已 free() 堆块在释放前仍能抢救出最终字符串（即使后续同一地址被复用覆写）
        let heap_buf = 0x5001_0000u64;
        t.record_step(0x4000_1200, 0xD503_201F, &regs);
        for (k, &b) in b"heap_freed_payload\0".iter().enumerate() {
            t.record_step(0x4000_1204, 0xD503_201F, &regs);
            t.record_mem_access(true, heap_buf + k as u64, 1, b as u64);
        }
        t.record_step(0x4000_1208, 0xD503_201F, &regs);
        t.record_hle_event(runidbg_arm64_emu_tracer::tracer::HleOpEvent {
            kind: runidbg_arm64_emu_tracer::tracer::ExtKind::HleFree,
            subop_or_byte: 0,
            aux_subop: 0,
            dst: heap_buf,
            src: 0,
            len: 0,
            caller_pc: 0x4000_1208,
        });
        // 模拟堆块释放后被清零/复用，验证 free() 触发的 force_harvest 已抢救出 heap_freed_payload
        for k in 0..18u64 {
            t.record_step(0x4000_120C, 0xD503_201F, &regs);
            t.record_mem_access(true, heap_buf + k, 1, 0);
        }
        t.finalize().unwrap();
    }

    let reader = TraceReader::open(&s_idx, Some(&s_ext)).unwrap();
    let default_hits = reader.scan_strings(&StringScanOptions {
        include_reads: false,
        ..Default::default()
    });
    let final_hits = reader.scan_strings(&StringScanOptions {
        include_reads: false,
        final_only: true,
        ..Default::default()
    });
    let dedup_hits = reader.scan_strings(&StringScanOptions {
        include_reads: false,
        dedup_addr: true,
        ..Default::default()
    });

    assert!(
        default_hits.len() > 3,
        "默认扫描应包含中间态刷屏: {:?}",
        default_hits.iter().map(|h| &h.value).collect::<Vec<_>>()
    );
    assert_eq!(
        final_hits.len(),
        2,
        "--final-only 应保留栈最终串与 free() 释放前堆最终串: {:?}",
        final_hits.iter().map(|h| &h.value).collect::<Vec<_>>()
    );
    assert!(final_hits.iter().any(|h| h.value == "secret_api_token_v06"));
    assert!(final_hits.iter().any(|h| h.value == "heap_freed_payload"));
    assert_eq!(
        dedup_hits.len(),
        2,
        "--dedup-addr 应通过重叠区间吞并消灭滑动起始地址的 RC4 swap 碎片: {:?}",
        dedup_hits.iter().map(|h| &h.value).collect::<Vec<_>>()
    );
    assert!(dedup_hits.iter().any(|h| h.value == "secret_api_token_v06"));
    assert!(dedup_hits.iter().any(|h| h.value == "heap_freed_payload"));

    // 2. vm --merge-by-bcmem 嵌套 VMP / 同解释器重入标注 + 跳板短 br 抗误报 + 重入 ret_x0 保留
    let vm_idx = dir.join("nested_vmp.idx");
    let vm_ext = dir.join("nested_vmp.ext");
    {
        let mut t =
            BinaryTracer::new_dual_mmap(&vm_idx, &vm_ext, 512, 512, TraceLevel::Full).unwrap();
        let disp_a = 0x4000_1000u64;
        let disp_b = 0x4000_2000u64;
        let wrap_re = 0x4000_3000u64;
        let wrap_nested = 0x4000_4000u64;
        let tramp_fn = 0x4000_5000u64; // 模拟 nms_cmd_224.trace +0x31558 跳板函数，+0x8 处为 br x2
        let tramp_br = tramp_fn + 8;
        let br_x9 = 0xD61F_0120u32; // br x9
        let br_x2 = 0xD61F_0040u32; // br x2
        let bl_dummy = 0x9400_0010u32; // bl ...
        let nop = 0xD503_201Fu32;

        let mut regs = [0u64; 32];
        regs[31] = 0x7000_1000; // 外层 SP
        let mut emit = |pc: u64, op: u32, r: &[u64; 32]| {
            t.record_step(pc, op, r);
        };

        // 10 次主解释器 disp_a 派发
        for step in 0..10u64 {
            let h = 0x4000_1100 + (step % 4) * 0x40;
            emit(disp_a, br_x9, &regs);
            emit(h, nop, &regs);
            if step == 2 {
                // VM-Exit -> wrap_re -> 同解释器重入 disp_a（内层 SP 更深），返回 h+8 时 X0 = 0x7788
                emit(h + 4, bl_dummy, &regs);
                let mut inner_regs = regs;
                inner_regs[31] -= 0x40;
                emit(wrap_re, nop, &inner_regs);
                emit(disp_a, br_x9, &inner_regs);
                emit(0x4000_1140, nop, &inner_regs);
                let mut ret_regs = regs;
                ret_regs[0] = 0x7788;
                emit(h + 8, nop, &ret_regs);
            } else if step == 4 {
                // VM-Exit -> wrap_nested -> 进入次级解释器 disp_b（执行 6 步，覆盖 3 个不同 handler）
                emit(h + 4, bl_dummy, &regs);
                emit(wrap_nested, nop, &regs);
                for inner in 0..6u64 {
                    emit(disp_b, br_x9, &regs);
                    emit(0x4000_2100 + (inner % 3) * 0x20, nop, &regs);
                }
                emit(h + 8, nop, &regs);
            } else if step >= 5 {
                // VM-Exit -> tramp_fn (+0x5000)，首部 +0x8 处 br x2 跳向不同目标（绝不可误报为 [nested VMP]）
                emit(h + 4, bl_dummy, &regs);
                emit(tramp_fn, nop, &regs);
                emit(tramp_br, br_x2, &regs);
                emit(0x4000_6000 + (step - 5) * 0x20, nop, &regs);
                emit(h + 8, nop, &regs);
            }
        }
        t.finalize().unwrap();
    }

    let vm_reader = TraceReader::open(&vm_idx, Some(&vm_ext)).unwrap();
    let vm_rep = vm_reader.analyze_vm(&VmAnalysisOptions {
        dispatcher_pc: Some(0x4000_1000),
        merge_by_bcmem: true,
        min_handlers: 3,
        min_dispatches: 5,
        ..Default::default()
    });
    let summary = vm_rep.format_summary(0x4000_0000);
    assert!(
        summary.contains("[re-entrant VMP:"),
        "VM-Exit 重入主解释器应标注 [re-entrant VMP]:\n{summary}"
    );
    assert!(
        summary.contains("[nested VMP:"),
        "VM-Exit 进入次级解释器应标注 [nested VMP]:\n{summary}"
    );
    // 重入 VMP 的 VM-Exit 返回到 h+8 后应保留 ret_x0 = 0x7788
    let re_exit = vm_rep
        .vm_exit_totals
        .iter()
        .find(|(ex, _)| ex.target_pc == 0x4000_3000)
        .map(|(ex, _)| ex)
        .expect("missing wrap_re exit");
    assert_eq!(
        re_exit.ret_x0,
        Some(0x7788),
        "重入 VMP 返回 ret_pc 时应准确回填 ret_x0:\n{summary}"
    );
    // 跳板函数 +0x5000 (首部 +0x8 为 br x2) 绝不可被误标为 nested VMP
    let tramp_exit = vm_rep
        .vm_exit_totals
        .iter()
        .find(|(ex, _)| ex.target_pc == 0x4000_5000)
        .map(|(ex, _)| ex)
        .expect("missing tramp_fn exit");
    assert!(
        tramp_exit.nested_vmp_dispatchers.is_empty(),
        "VM-Exit 首部短跳板 br x2 不应误报为 nested VMP: {:?}\n{summary}",
        tramp_exit.nested_vmp_dispatchers
    );

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(feature = "js")]
#[test]
fn test_p2_js_jni_registered_natives_includes_module_and_offset() {
    use std::path::PathBuf;

    use runidbg_arm64_emu_tracer::script::JsSession;

    let elf = build_data_sym_elf();
    let dir = std::env::temp_dir().join(format!("runidbg_p2_js_jni_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let so_path = dir.join("libreg_test.so");
    fs::write(&so_path, &elf).unwrap();

    // 使用 JS 引擎加载 SO、通过底层 RegisterNatives 注册一个指向模块内偏移 +0x100 的函数，
    // 验证 emu.jni.registeredNatives() 返回 { className, name, sig, fnPtr, module, offset }
    let escaped_so = PathBuf::from(&so_path)
        .to_str()
        .unwrap()
        .replace('\\', "\\\\")
        .replace('"', "\\\"");
    let script = format!(
        r#"(() => {{
            const emu = Emu.create({{ package: "com.test.reg" }});
            const mod = emu.load("{escaped_so}");
            const fnPtr = mod.base + 0x100;
            const envPtr = emu.jni.envPtr;
            const vtable = Number(emu.mem.readU64(envPtr));
            const regNativesFn = Number(emu.mem.readU64(vtable + 215 * 8));

            const cls = emu.jni.findClass("com/test/Demo");
            const nameBuf = emu.mem.alloc(32);
            const sigBuf = emu.mem.alloc(32);
            const methodBuf = emu.mem.alloc(24);
            emu.mem.writeCString(nameBuf, "meta");
            emu.mem.writeCString(sigBuf, "(I)[B");
            emu.mem.writeU64(methodBuf, nameBuf);
            emu.mem.writeU64(methodBuf + 8, sigBuf);
            emu.mem.writeU64(methodBuf + 16, fnPtr);

            const rc = emu.call(regNativesFn, envPtr, cls, methodBuf, 1);
            if (rc !== 0) throw new Error("RegisterNatives rc=" + rc);

            const regs = emu.jni.registeredNatives();
            if (regs.length !== 1) throw new Error("len=" + regs.length);
            const r = regs[0];
            if (r.className !== "com/test/Demo") throw new Error("className=" + r.className);
            if (r.name !== "meta") throw new Error("name=" + r.name);
            if (r.sig !== "(I)[B") throw new Error("sig=" + r.sig);
            if (r.fnPtr !== fnPtr) throw new Error("fnPtr=" + r.fnPtr);
            if (r.module !== "libreg_test.so") throw new Error("module=" + r.module);
            if (r.offset !== 0x100) throw new Error("offset=" + r.offset);

            // 验证 taintToC({{ elf: 123 }}) 不会静默忽略非法类型，而是抛出明确错误
            let errMsg = "";
            try {{
                const tidx = "{escaped_so}.dummy.idx";
                emu.trace.start({{ output: tidx, level: "full" }});
                emu.mem.writeU32(mod.base + 0x100, 0xD65F03C0);
                emu.call(mod.base + 0x100);
                emu.trace.stop();
                const tr = Trace.open(tidx);
                try {{
                    tr.taintToC({{ reg: "x0", elf: 123 }});
                }} finally {{
                    tr.close();
                }}
            }} catch (e) {{
                errMsg = String(e);
            }}
            if (!errMsg.includes("elf")) throw new Error("expected taintToC({{ elf: 123 }}) to throw elf error, got: " + errMsg);
            return "OK";
        }})()"#
    );

    let sess = JsSession::new(&[], &dir, true).unwrap();
    let res = sess.eval_json_string(&script).expect("JS eval failed");
    assert_eq!(res, "\"OK\"");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_round2_audit_regressions() {
    use runidbg_arm64_emu_tracer::tracer::{
        resolve_elf_rodata_base, BinaryTracer, DecompileOptions, ExtKind, HleOpEvent,
        StringScanOptions, TaintSeed, TraceArchive, TraceArchivePackOptions, TraceLevel,
        TraceModuleInfo, TraceReader, VmAnalysisOptions,
    };

    let dir = std::env::temp_dir().join(format!("runidbg_round2_audit_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    // 1. VirtualFs set_use_real_clock(true -> false) 不应把 uptime_secs 钉死在 1 秒
    let mut emu = AndroidEmulator::builder().build().unwrap();
    emu.vfs_mut().set_use_real_clock(true);
    assert!(emu.vfs().uptime_secs() >= 3590);
    emu.vfs_mut().set_use_real_clock(false);
    let up_after_toggle = emu.vfs().uptime_secs();
    assert!(
        up_after_toggle >= 3590,
        "set_use_real_clock(true -> false) 后 uptime_secs 应保持合理开机时长，实际={up_after_toggle}"
    );

    // 2. decompile 跨写版本隔离：同一缓冲区两次 gettimeofday 后相减（tv2 - tv1）绝不可别名化为 0
    let ep_idx = dir.join("epoch_iso.idx");
    let ep_ext = dir.join("epoch_iso.ext");
    {
        let mut t =
            BinaryTracer::new_dual_mmap(&ep_idx, &ep_ext, 64, 256, TraceLevel::Full).unwrap();
        t.set_active(true);
        let tv_addr = 0x7000_2000u64;
        let tv1: u64 = 1_700_000_100;
        let tv2: u64 = 1_700_000_142;
        let mut regs = [0u64; 32];
        regs[1] = tv_addr;
        // seq 1: HLE gettimeofday #1 -> writes tv1 to [tv_addr]
        t.record_step(0x4000_1000, 0xD503_201F, &regs);
        t.record_hle_event(HleOpEvent {
            kind: ExtKind::HleSource,
            subop_or_byte: 5, // gettimeofday
            aux_subop: 0,
            dst: tv_addr,
            src: tv1,
            len: 16,
            caller_pc: 0x4000_1000,
        });
        // seq 2: ldr x2, [x1] -> loads tv1 (0xF9400022)
        regs[2] = tv1;
        t.record_step(0x4000_1004, 0xF940_0022, &regs);
        t.record_mem_access(false, tv_addr, 8, tv1);
        // seq 3: HLE gettimeofday #2 -> overwrites SAME tv_addr with tv2
        t.record_step(0x4000_1008, 0xD503_201F, &regs);
        t.record_hle_event(HleOpEvent {
            kind: ExtKind::HleSource,
            subop_or_byte: 5, // gettimeofday
            aux_subop: 0,
            dst: tv_addr,
            src: tv2,
            len: 16,
            caller_pc: 0x4000_1008,
        });
        // seq 4: ldr x3, [x1] -> loads tv2 (0xF9400023)
        regs[3] = tv2;
        t.record_step(0x4000_100C, 0xF940_0023, &regs);
        t.record_mem_access(false, tv_addr, 8, tv2);
        // seq 5: sub x0, x3, x2 (0xCB020060) -> tv2 - tv1 == 42
        regs[0] = tv2 - tv1;
        t.record_step(0x4000_1010, 0xCB02_0060, &regs);
        t.finalize().unwrap();
    }
    let ep_reader = TraceReader::open(&ep_idx, Some(&ep_ext)).unwrap();
    let ep_rep = ep_reader.decompile_slice(
        &TaintSeed::Reg { reg_id: 0 },
        &DecompileOptions {
            emit_smt2: true,
            function_name: "tv_delta".to_string(),
            ..Default::default()
        },
    );
    assert_eq!(ep_rep.verified, Some(true), "{}", ep_rep.c_code);
    assert_eq!(ep_rep.evaluated_output, Some(42), "{}", ep_rep.c_code);
    assert!(
        ep_rep.inputs.len() >= 2,
        "两次写入同一缓冲区的符号输入绝不可别名化为同一节点，当前 inputs={:?}\n{}",
        ep_rep.inputs,
        ep_rep.c_code
    );
    assert!(
        ep_rep
            .smt2
            .as_deref()
            .is_some_and(|s| s.contains("_v1") && s.contains("_v2")),
        "SMT2 应区分不同写版本 _v1 / _v2:\n{:?}",
        ep_rep.smt2
    );

    // 3. 多模块 .rtrace 归档上 resolve_elf_rodata_base 绝不可把未匹配的 .so 错绑到 archive_base_addr()
    let mm_trace = dir.join("multi_mod.trace");
    let mm_ext = dir.join("multi_mod.trace.ext");
    let mm_rtrace = dir.join("multi_mod.rtrace");
    {
        let mut t =
            BinaryTracer::new_dual_mmap(&mm_trace, &mm_ext, 16, 16, TraceLevel::Full).unwrap();
        let regs = [0u64; 32];
        t.record_step(0x4000_1000, 0xD503_201F, &regs);
        t.finalize().unwrap();
    }
    TraceArchive::pack(
        &mm_trace,
        Some(&mm_ext),
        &mm_rtrace,
        &TraceArchivePackOptions {
            base_addr: 0x4000_0000,
            modules: vec![
                TraceModuleInfo {
                    name: "/data/libalpha.so".to_string(),
                    base: 0x4000_0000,
                    size: 0x1_0000,
                },
                TraceModuleInfo {
                    name: "/data/libbeta.so".to_string(),
                    base: 0x5000_0000,
                    size: 0x2_0000,
                },
            ],
            note: Some("mm".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    let mm_reader = TraceReader::open(&mm_rtrace, None).unwrap();
    let unmatched_so = dir.join("libgamma.so");
    fs::write(&unmatched_so, build_data_sym_elf()).unwrap();
    assert_eq!(
        resolve_elf_rodata_base(&unmatched_so, None, None, &mm_reader),
        None,
        "多模块归档下未匹配的 PIE .so 不应静默回落到 archive_base_addr()"
    );
    // 同目录存在 multi_mod.trace 与打包后的 multi_mod.rtrace，triage 目录扫描应去重只保留 multi_mod.rtrace
    let cli_bin = env!("CARGO_BIN_EXE_runidbg-cli");
    let triage_out = std::process::Command::new(cli_bin)
        .args(["triage", dir.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(triage_out.status.success());
    let triage_stdout = String::from_utf8_lossy(&triage_out.stdout);
    assert!(
        triage_stdout.contains("multi_mod.rtrace") && !triage_stdout.contains("multi_mod.trace"),
        "triage 应对同 stem 的 .trace 与已打包 .rtrace 自动去重:\n{triage_stdout}"
    );

    // 4. strings --dedup-addr 合并 ascii 与 utf8 分组：同地址中间态 UTF-8 覆盖为最终 ASCII 后不残留中间态
    let u8_idx = dir.join("utf8_ascii_dedup.idx");
    let u8_ext = dir.join("utf8_ascii_dedup.ext");
    {
        let mut t =
            BinaryTracer::new_dual_mmap(&u8_idx, &u8_ext, 64, 128, TraceLevel::Full).unwrap();
        let buf = 0x7FFF_C000u64;
        let regs = [0u64; 32];
        // 先写含多字节 UTF-8 字符的中间态（"é_rc4tmp\0"）
        for (k, &b) in "é_rc4tmp\0".as_bytes().iter().enumerate() {
            t.record_step(0x4000_1000, 0xD503_201F, &regs);
            t.record_mem_access(true, buf + k as u64, 1, b as u64);
        }
        // 原地覆写为最终纯 ASCII 字符串（与前一次 10 字节等长，覆写完整缓冲）
        for (k, &b) in b"clean_ok!\0".iter().enumerate() {
            t.record_step(0x4000_1004, 0xD503_201F, &regs);
            t.record_mem_access(true, buf + k as u64, 1, b as u64);
        }
        t.finalize().unwrap();
    }
    let u8_reader = TraceReader::open(&u8_idx, Some(&u8_ext)).unwrap();
    let u8_hits = u8_reader.scan_strings(&StringScanOptions {
        include_reads: false,
        dedup_addr: true,
        ..Default::default()
    });
    assert_eq!(
        u8_hits.len(),
        1,
        "--dedup-addr 应把同地址中间态 utf8 折叠进最终 ascii: {:?}",
        u8_hits
            .iter()
            .map(|h| (&h.encoding, &h.value))
            .collect::<Vec<_>>()
    );
    assert_eq!(u8_hits[0].value, "clean_ok!");

    // 5. vm.rs 共享 BLR 重入 VMP + 内层叶调用共享相同 ret_pc：内层返回绝不可污染外层 ret_x0
    let sh_idx = dir.join("shared_blr_reentrant.idx");
    let sh_ext = dir.join("shared_blr_reentrant.ext");
    {
        let mut t =
            BinaryTracer::new_dual_mmap(&sh_idx, &sh_ext, 256, 512, TraceLevel::Full).unwrap();
        t.set_record_entry_regs(true);
        let disp = 0x4000_1000u64;
        let handler_call = 0x4000_1100u64; // 共享 VM_CALL_EXTERNAL handler，BLR 在 +4，ret_pc 在 +8
        let reenter_fn = 0x4000_3000u64;
        let leaf_fn = 0x4000_4000u64;
        let br_x9 = 0xD61F_0120u32;
        let blr_x8 = 0xD63F_0100u32;
        let nop = 0xD503_201Fu32;

        let mut outer_regs = [0u64; 32];
        outer_regs[31] = 0x7000_1000;

        for step in 0..8u64 {
            let h = 0x4000_1100 + (step % 4) * 0x40;
            t.record_step(disp, br_x9, &outer_regs);
            t.record_step(h, nop, &outer_regs);
            if step == 4 {
                // 外层在 handler_call+4 (ret_pc = handler_call+8, sp=0x7000_1000) 重入 VMP
                t.record_step(handler_call + 4, blr_x8, &outer_regs);
                let mut inner_regs = outer_regs;
                inner_regs[31] = 0x7000_0E00; // 内层更深 SP
                t.record_step(reenter_fn, nop, &inner_regs);
                // 内层命中同一个 disp 并执行同一 handler_call
                t.record_step(disp, br_x9, &inner_regs);
                t.record_step(handler_call, nop, &inner_regs);
                // 内层调用叶函数 leaf_fn（共享完全相同的 call_pc = handler_call+4, ret_pc = handler_call+8！）
                t.record_step(handler_call + 4, blr_x8, &inner_regs);
                let mut leaf_regs = inner_regs;
                leaf_regs[31] = 0x7000_0D80;
                t.record_step(leaf_fn, nop, &leaf_regs);
                // 叶函数返回 handler_call+8 (sp=0x7000_0E00, x0=0x1111)
                let mut inner_ret = inner_regs;
                inner_ret[0] = 0x1111;
                t.record_step(handler_call + 8, nop, &inner_ret);
                // 内层解释器最终返回外层 handler_call+8 (sp=0x7000_1000, x0=0xCAFE)
                let mut outer_ret = outer_regs;
                outer_ret[0] = 0xCAFE;
                t.record_step(handler_call + 8, nop, &outer_ret);
            }
        }
        t.finalize().unwrap();
    }
    let sh_reader = TraceReader::open(&sh_idx, Some(&sh_ext)).unwrap();
    let sh_rep = sh_reader.analyze_vm(&VmAnalysisOptions {
        dispatcher_pc: Some(0x4000_1000),
        merge_by_bcmem: true,
        min_handlers: 3,
        min_dispatches: 5,
        ..Default::default()
    });
    let re_ex = sh_rep
        .vm_exit_totals
        .iter()
        .find(|(ex, _)| ex.target_pc == 0x4000_3000)
        .map(|(ex, _)| ex)
        .expect("missing reenter_fn exit");
    let leaf_ex = sh_rep
        .vm_exit_totals
        .iter()
        .find(|(ex, _)| ex.target_pc == 0x4000_4000)
        .map(|(ex, _)| ex)
        .expect("missing leaf_fn exit");
    assert_eq!(
        leaf_ex.ret_x0,
        Some(0x1111),
        "内层叶函数返回应精准填充 leaf_fn.ret_x0"
    );
    assert_eq!(
        re_ex.ret_x0,
        Some(0xCAFE),
        "共享 BLR 的内层叶函数返回绝不可污染外层重入 VMP 的 ret_x0"
    );
    assert!(re_ex.nested_vmp_reentrant);
    assert!(!leaf_ex.nested_vmp_reentrant);

    let _ = fs::remove_dir_all(&dir);
}
