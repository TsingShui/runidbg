use std::borrow::Cow;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

use goblin::elf::header::EM_AARCH64;
use goblin::elf::program_header::{PF_R, PF_W, PF_X, PT_LOAD, PT_PHDR};
use goblin::elf::reloc::{
    R_AARCH64_ABS64, R_AARCH64_GLOB_DAT, R_AARCH64_JUMP_SLOT, R_AARCH64_RELATIVE,
};
use goblin::elf::section_header::{SHT_DYNAMIC, SHT_STRTAB};
use goblin::elf::Elf;
use unicorn_engine::unicorn_const::Prot;
use crate::backend::CpuBackend;

use crate::error::{EmuError, EmuResult};
use crate::memory::{align_up, MemoryManager, PAGE_SIZE};

const ELF64_EHDR_SIZE: usize = 64;
const ELF64_PHDR_SIZE: usize = 56;
const ELF64_SHDR_SIZE: usize = 64;
const SHN_XINDEX: u16 = 0xffff;

#[derive(Clone, Copy)]
struct DynamicRepair {
    ph_index: usize,
    old_offset: u64,
    new_offset: u64,
    old_filesz: u64,
    old_memsz: u64,
    new_filesz: u64,
    dynamic_vaddr: u64,
}

#[derive(Default)]
struct ElfRepairPlan {
    /// 需要写入 `e_shstrndx` 的新值。
    shstrndx: Option<u16>,
    /// 需要丢弃 section header 表（把 `e_shoff` / `e_shnum` / `e_shstrndx` 清零）。
    drop_section_table: bool,
    /// `PT_DYNAMIC` 修复信息。
    dynamic: Option<DynamicRepair>,
}

impl ElfRepairPlan {
    fn has_repairs(&self) -> bool {
        self.shstrndx.is_some() || self.drop_section_table || self.dynamic.is_some()
    }
}

#[derive(Clone, Copy)]
struct LoadSegment {
    offset: u64,
    vaddr: u64,
    filesz: u64,
    memsz: u64,
}

/// 返回仅供 `goblin::elf::Elf::parse` 使用的修复后 ELF 字节视图；合法 ELF 走 `Cow::Borrowed` 零拷贝。
///
/// 注意：调用方应始终使用**原始未修改字节**执行 `PT_LOAD` 内存映射或 `.rodata` 提取，
/// 确保 Guest 内存中 `base_addr + 0` 的 ELF Header / PHDR 与原始文件 100% 一致（避免触发加壳模块自校验失败）。
pub(crate) fn prepare_elf_bytes(bytes: &[u8]) -> Cow<'_, [u8]> {
    let plan = analyze_elf_repairs(bytes);
    if !plan.has_repairs() {
        return Cow::Borrowed(bytes);
    }
    let mut owned = bytes.to_vec();
    apply_elf_repairs(&mut owned, &plan);
    Cow::Owned(owned)
}

fn apply_elf_repairs(bytes: &mut [u8], plan: &ElfRepairPlan) {
    if plan.drop_section_table {
        tracing::warn!(
            target: "runidbg::loader",
            "检测到损坏或越界的 ELF Section Header 表，解析副本已清空 e_shoff/e_shnum/e_shstrndx"
        );
        write_u64_le(bytes, 0x28, 0);
        write_u16_le(bytes, 0x3c, 0);
        write_u16_le(bytes, 0x3e, 0);
    } else if let Some(idx) = plan.shstrndx {
        let old_idx = read_u16_le(bytes, 0x3e).unwrap_or(0);
        tracing::warn!(
            target: "runidbg::loader",
            old_shstrndx = old_idx,
            new_shstrndx = idx,
            "检测到非法 e_shstrndx（如指向 SHT_NOBITS 或越界节），解析副本已自动修复"
        );
        write_u16_le(bytes, 0x3e, idx);
    }

    if let Some(dyn_rep) = plan.dynamic {
        tracing::warn!(
            target: "runidbg::loader",
            old_offset = format_args!("{:#x}", dyn_rep.old_offset),
            new_offset = format_args!("{:#x}", dyn_rep.new_offset),
            old_filesz = format_args!("{:#x}", dyn_rep.old_filesz),
            new_filesz = format_args!("{:#x}", dyn_rep.new_filesz),
            vaddr = format_args!("{:#x}", dyn_rep.dynamic_vaddr),
            "检测到 PT_DYNAMIC.p_offset 指向残缺副本，已按 p_vaddr 经 PT_LOAD 重定位解析偏移"
        );
        if let Some(ph_base) = read_u64_le(bytes, 0x20)
            .and_then(|v| usize::try_from(v).ok())
            .and_then(|phoff| {
                dyn_rep
                    .ph_index
                    .checked_mul(ELF64_PHDR_SIZE)
                    .and_then(|delta| phoff.checked_add(delta))
            })
        {
            if let Some(off_field) = ph_base.checked_add(8) {
                write_u64_le(bytes, off_field, dyn_rep.new_offset);
            }
            if dyn_rep.new_filesz != dyn_rep.old_filesz {
                if let Some(sz_field) = ph_base.checked_add(0x20) {
                    write_u64_le(bytes, sz_field, dyn_rep.new_filesz);
                }
                if dyn_rep.new_filesz > dyn_rep.old_memsz {
                    if let Some(memsz_field) = ph_base.checked_add(0x28) {
                        write_u64_le(bytes, memsz_field, dyn_rep.new_filesz);
                    }
                }
            }
        }
        // 若节表仍保留，同步 `.dynamic` section header，避免按 section 读取时仍指向残缺副本或保留过期 sh_size。
        if let (Some(shoff), Some(shnum), Some(shentsize)) = (
            read_u64_le(bytes, 0x28).and_then(|v| usize::try_from(v).ok()),
            read_u16_le(bytes, 0x3c),
            read_u16_le(bytes, 0x3a),
        ) {
            if shoff > 0 && shnum > 0 && usize::from(shentsize) == ELF64_SHDR_SIZE {
                for i in 0..usize::from(shnum) {
                    let Some(base) = i
                        .checked_mul(ELF64_SHDR_SIZE)
                        .and_then(|d| shoff.checked_add(d))
                    else {
                        break;
                    };
                    let is_dyn = base
                        .checked_add(4)
                        .and_then(|o| read_u32_le(bytes, o))
                        == Some(SHT_DYNAMIC);
                    if !is_dyn {
                        continue;
                    }
                    let sh_addr = base.checked_add(0x10).and_then(|o| read_u64_le(bytes, o));
                    let sh_off = base.checked_add(0x18).and_then(|o| read_u64_le(bytes, o));
                    if sh_off == Some(dyn_rep.old_offset) || sh_addr == Some(dyn_rep.dynamic_vaddr)
                    {
                        if let Some(addr_f) = base.checked_add(0x10) {
                            write_u64_le(bytes, addr_f, dyn_rep.dynamic_vaddr);
                        }
                        if let Some(off_f) = base.checked_add(0x18) {
                            write_u64_le(bytes, off_f, dyn_rep.new_offset);
                        }
                        if let Some(sz_f) = base.checked_add(0x20) {
                            write_u64_le(bytes, sz_f, dyn_rep.new_filesz);
                        }
                    }
                }
            }
        }
    }
}

fn analyze_elf_repairs(bytes: &[u8]) -> ElfRepairPlan {
    let mut plan = ElfRepairPlan::default();
    if bytes.len() < ELF64_EHDR_SIZE
        || &bytes[0..4] != b"\x7fELF"
        || bytes[4] != 2 // ELFCLASS64
        || bytes[5] != 1 // ELFDATA2LSB
        || read_u16_le(bytes, 0x12) != Some(EM_AARCH64)
    {
        return plan;
    }

    if analyze_section_table_unusable(bytes) {
        plan.drop_section_table = true;
    } else {
        match analyze_shstrndx(bytes) {
            ShstrndxAction::Keep => {}
            ShstrndxAction::Set(idx) => plan.shstrndx = Some(idx),
            ShstrndxAction::DropSectionTable => plan.drop_section_table = true,
        }
    }
    plan.dynamic = analyze_dynamic(bytes);
    plan
}

enum ShstrndxAction {
    Keep,
    Set(u16),
    DropSectionTable,
}

/// section header 表本身不可用时返回 true（此时清空 `e_shoff/e_shnum/e_shstrndx` 最安全）。
fn analyze_section_table_unusable(bytes: &[u8]) -> bool {
    let Some(shoff) = read_u64_le(bytes, 0x28) else {
        return false;
    };
    let Some(shnum) = read_u16_le(bytes, 0x3c) else {
        return false;
    };
    if shoff == 0 && shnum == 0 {
        return false;
    }
    let Some(shentsize) = read_u16_le(bytes, 0x3a) else {
        return false;
    };
    if usize::from(shentsize) != ELF64_SHDR_SIZE {
        return true;
    }
    if shnum == 0 {
        // goblin 只要 e_shoff != 0 就会读取 shdr[0] 并按 shdr[0].sh_size 解释为扩展节数：
        // 合法的 ELF64 扩展节表（ext_shnum > 0 且完整落于文件内）予以保留，否则丢弃残缺节表。
        let Some(sh0_end) = shoff.checked_add(ELF64_SHDR_SIZE as u64) else {
            return true;
        };
        if sh0_end > bytes.len() as u64 {
            return true;
        }
        let ext_shnum = usize::try_from(shoff)
            .ok()
            .and_then(|o| o.checked_add(0x20))
            .and_then(|o| read_u64_le(bytes, o))
            .unwrap_or(0);
        if ext_shnum == 0 {
            return true;
        }
        let Some(table_sz) = ext_shnum.checked_mul(ELF64_SHDR_SIZE as u64) else {
            return true;
        };
        let Some(table_end) = shoff.checked_add(table_sz) else {
            return true;
        };
        return table_end > bytes.len() as u64;
    }
    let Some(table_sz) = u64::from(shnum).checked_mul(ELF64_SHDR_SIZE as u64) else {
        return true;
    };
    let Some(table_end) = shoff.checked_add(table_sz) else {
        return true;
    };
    shoff == 0 || table_end > bytes.len() as u64
}

/// 校验 `shdr[0]` 是否可被 `goblin::elf::Elf::parse` 的 `get_strtab(&section_headers, 0)` 安全解析。
/// 注意：goblin 对 `e_shstrndx == 0` 不会跳过 `section_headers[0]`，而是直接按 `shdr[0]` 的范围校验并解析 UTF-8！
fn is_shdr0_strtab_safe(bytes: &[u8], shoff: u64) -> bool {
    let Some(base) = usize::try_from(shoff).ok() else {
        return false;
    };
    let Some(sh_type) = base.checked_add(4).and_then(|o| read_u32_le(bytes, o)) else {
        return false;
    };
    let Some(addr) = base.checked_add(0x10).and_then(|o| read_u64_le(bytes, o)) else {
        return false;
    };
    let Some(offset) = base.checked_add(0x18).and_then(|o| read_u64_le(bytes, o)) else {
        return false;
    };
    let Some(size) = base.checked_add(0x20).and_then(|o| read_u64_le(bytes, o)) else {
        return false;
    };
    if size == 0 {
        return offset <= bytes.len() as u64;
    }
    if sh_type != goblin::elf::section_header::SHT_NOBITS && addr.checked_add(size).is_none() {
        return false;
    }
    let Some(end) = offset.checked_add(size) else {
        return false;
    };
    let (Ok(start_u), Ok(end_u)) = (usize::try_from(offset), usize::try_from(end)) else {
        return false;
    };
    bytes
        .get(start_u..end_u)
        .is_some_and(|s| std::str::from_utf8(s).is_ok())
}

/// 若 `e_shstrndx` 指向的 section 不是合法 `SHT_STRTAB`，优先寻找真正的 `.shstrtab`（避开被 `sh_link` 引用的 `.dynstr`/`.strtab`）；
/// 找不到时在 `shdr[0]` 安全的情况下改为 `0` (`SHN_UNDEF`)，否则直接丢弃损坏节表避免 `goblin` 解析 `shdr[0]` 失败。
fn analyze_shstrndx(bytes: &[u8]) -> ShstrndxAction {
    let (Some(shoff), Some(shnum), Some(shstrndx)) = (
        read_u64_le(bytes, 0x28),
        read_u16_le(bytes, 0x3c),
        read_u16_le(bytes, 0x3e),
    ) else {
        return ShstrndxAction::Keep;
    };
    if shnum == 0 || shoff == 0 {
        return ShstrndxAction::Keep;
    }
    if shstrndx == 0 {
        // 标准 ELF 的 shdr[0] 全零，goblin 可安全得到空表；若 shdr[0] 已被篡改则继续尝试修复或丢弃节表
        if is_shdr0_strtab_safe(bytes, shoff) {
            return ShstrndxAction::Keep;
        }
    } else if shstrndx == SHN_XINDEX {
        // 兼容 ELF64 扩展节名表索引 SHN_XINDEX（真实索引在 shdr[0].sh_link）
        let link = usize::try_from(shoff)
            .ok()
            .and_then(|o| o.checked_add(0x28))
            .and_then(|o| read_u32_le(bytes, o));
        if let Some(real_idx) = link.and_then(|l| u16::try_from(l).ok()) {
            if real_idx < shnum && is_valid_strtab_section(bytes, shoff, shnum, real_idx) {
                return ShstrndxAction::Keep;
            }
        }
    } else if shstrndx < shnum && is_valid_strtab_section(bytes, shoff, shnum, shstrndx) {
        return ShstrndxAction::Keep;
    }

    // 收集被其他节（如 SHT_DYNAMIC / SHT_DYNSYM / SHT_SYMTAB）通过 sh_link 引用的字符串表，避免错选 .dynstr / .strtab
    let mut linked_strtabs = std::collections::HashSet::new();
    if let Ok(shoff_usize) = usize::try_from(shoff) {
        for i in 1..usize::from(shnum) {
            let Some(base) = i
                .checked_mul(ELF64_SHDR_SIZE)
                .and_then(|d| shoff_usize.checked_add(d))
            else {
                break;
            };
            if let Some(link) = base.checked_add(0x28).and_then(|o| read_u32_le(bytes, o)) {
                if link > 0 && link < u32::from(shnum) {
                    linked_strtabs.insert(link as u16);
                }
            }
        }
    }

    // 逆序扫描（.shstrtab 通常位于节表末尾），仅采纳未被 sh_link 占用且包含典型节名标记的 SHT_STRTAB
    for idx in (1..shnum).rev() {
        if linked_strtabs.contains(&idx) {
            continue;
        }
        if let Some(slice) = valid_strtab_slice(bytes, shoff, shnum, idx) {
            if slice.windows(10).any(|w| w == b".shstrtab\0")
                || slice.windows(6).any(|w| w == b".text\0")
                || slice.windows(9).any(|w| w == b".dynamic\0")
                || slice.windows(8).any(|w| w == b".rodata\0")
            {
                return ShstrndxAction::Set(idx);
            }
        }
    }
    if is_shdr0_strtab_safe(bytes, shoff) {
        ShstrndxAction::Set(0)
    } else {
        ShstrndxAction::DropSectionTable
    }
}

fn valid_strtab_slice(bytes: &[u8], shoff: u64, shnum: u16, index: u16) -> Option<&[u8]> {
    if index >= shnum {
        return None;
    }
    let shoff_usize = usize::try_from(shoff).ok()?;
    let base = usize::from(index)
        .checked_mul(ELF64_SHDR_SIZE)
        .and_then(|d| shoff_usize.checked_add(d))?;
    if read_u32_le(bytes, base.checked_add(4)?) != Some(SHT_STRTAB) {
        return None;
    }
    let addr = read_u64_le(bytes, base.checked_add(0x10)?)?;
    let offset = read_u64_le(bytes, base.checked_add(0x18)?)?;
    let size = read_u64_le(bytes, base.checked_add(0x20)?)?;
    // 与 goblin check_size_with_opts 保持一致：非空非 NOBITS 节的 sh_addr + sh_size 不可溢出
    if size > 0 {
        addr.checked_add(size)?;
    }
    let end = offset.checked_add(size)?;
    let start_u = usize::try_from(offset).ok()?;
    let end_u = usize::try_from(end).ok()?;
    let slice = bytes.get(start_u..end_u)?;
    std::str::from_utf8(slice).ok()?;
    Some(slice)
}

fn is_valid_strtab_section(bytes: &[u8], shoff: u64, shnum: u16, index: u16) -> bool {
    valid_strtab_slice(bytes, shoff, shnum, index).is_some()
}

/// 将 ELF 虚拟地址经 `PT_LOAD` 表映射为文件偏移（用于校验 `DT_STRTAB` / `DT_SYMTAB` 等 `d_ptr` 字段）。
fn vaddr_to_file_offset(loads: &[LoadSegment], bytes_len: u64, vaddr: u64) -> Option<u64> {
    if vaddr == 0 {
        return None;
    }
    for load in loads {
        let backed = load.filesz.min(load.memsz);
        if backed == 0 || vaddr < load.vaddr {
            continue;
        }
        let delta = vaddr - load.vaddr;
        if delta >= backed {
            continue;
        }
        if let Some(off) = load.offset.checked_add(delta) {
            if off < bytes_len {
                return Some(off);
            }
        }
    }
    None
}

/// 检测 `PT_DYNAMIC.p_offset` 是否指向残缺副本，并计算由 `p_vaddr` 经 `PT_LOAD` 映射出的真实偏移与长度。
fn analyze_dynamic(bytes: &[u8]) -> Option<DynamicRepair> {
    let phoff = read_u64_le(bytes, 0x20)?;
    let phentsize = read_u16_le(bytes, 0x36)?;
    let phnum = read_u16_le(bytes, 0x38)?;
    if phnum == 0 || usize::from(phentsize) != ELF64_PHDR_SIZE {
        return None;
    }
    let table_sz = u64::from(phnum).checked_mul(ELF64_PHDR_SIZE as u64)?;
    let table_end = phoff.checked_add(table_sz)?;
    if phoff == 0 || table_end > bytes.len() as u64 {
        return None;
    }
    let phoff_usize = usize::try_from(phoff).ok()?;

    let mut loads = Vec::new();
    let mut dynamic: Option<(usize, u64, u64, u64, u64)> = None;
    for i in 0..usize::from(phnum) {
        let base = i
            .checked_mul(ELF64_PHDR_SIZE)
            .and_then(|d| phoff_usize.checked_add(d))?;
        let p_type = read_u32_le(bytes, base)?;
        let p_offset = read_u64_le(bytes, base.checked_add(8)?)?;
        let p_vaddr = read_u64_le(bytes, base.checked_add(0x10)?)?;
        let p_filesz = read_u64_le(bytes, base.checked_add(0x20)?)?;
        let p_memsz = read_u64_le(bytes, base.checked_add(0x28)?)?;
        if p_type == PT_LOAD && p_memsz > 0 {
            loads.push(LoadSegment {
                offset: p_offset,
                vaddr: p_vaddr,
                filesz: p_filesz,
                memsz: p_memsz,
            });
        } else if p_type == goblin::elf::program_header::PT_DYNAMIC && dynamic.is_none() {
            // 与 goblin::elf::Dynamic::parse 一致：只取首个 PT_DYNAMIC
            dynamic = Some((i, p_offset, p_vaddr, p_filesz, p_memsz));
        }
    }
    let (ph_index, current_offset, dynamic_vaddr, current_filesz, current_memsz) = dynamic?;
    if current_filesz >= 16
        && looks_like_complete_dynamic(bytes, &loads, current_offset, current_filesz).is_some()
    {
        return None;
    }

    let bytes_len = bytes.len() as u64;
    for load in &loads {
        let backed = load.filesz.min(load.memsz);
        if backed == 0 || dynamic_vaddr < load.vaddr {
            continue;
        }
        let delta = dynamic_vaddr - load.vaddr;
        if delta >= backed {
            continue;
        }
        let Some(candidate) = load.offset.checked_add(delta) else {
            continue;
        };
        if candidate >= bytes_len {
            continue;
        }
        let avail = (backed - delta).min(bytes_len - candidate);
        if avail < 16 {
            continue;
        }
        // 依次按原 p_filesz -> 原 p_memsz -> 段剩余空间（上限 64 KiB）链式回退扫描到 DT_NULL，
        // 彻底覆盖 p_filesz 与 p_memsz 同时被截断（或为 0）的 dump 样本
        let fallback_scan = avail.min(64 * 1024);
        let found_sz = (current_filesz >= 16
            && current_filesz <= avail
            && looks_like_complete_dynamic(bytes, &loads, candidate, current_filesz).is_some())
        .then_some(current_filesz)
        .or_else(|| {
            (current_memsz >= 16 && current_memsz <= avail && current_memsz != current_filesz)
                .then(|| looks_like_complete_dynamic(bytes, &loads, candidate, current_memsz))
                .flatten()
        })
        .or_else(|| looks_like_complete_dynamic(bytes, &loads, candidate, fallback_scan));
        if let Some(new_filesz) = found_sz {
            if candidate == current_offset && new_filesz == current_filesz {
                continue;
            }
            return Some(DynamicRepair {
                ph_index,
                old_offset: current_offset,
                new_offset: candidate,
                old_filesz: current_filesz,
                old_memsz: current_memsz,
                new_filesz,
                dynamic_vaddr,
            });
        }
    }
    None
}

/// 判断给定文件偏移处是否是一份“完整”的 dynamic 表：以 `DT_NULL` 结束，且 `DT_STRTAB`/`DT_SYMTAB` 均有效映射于 `PT_LOAD` 内。
/// 若合法，返回截至 `DT_NULL`（含）的字节长度。
fn looks_like_complete_dynamic(
    bytes: &[u8],
    loads: &[LoadSegment],
    offset: u64,
    size: u64,
) -> Option<u64> {
    if size < 16 {
        return None;
    }
    let bytes_len = bytes.len() as u64;
    let end = offset.checked_add(size)?;
    if end > bytes_len {
        return None;
    }
    let off_usize = usize::try_from(offset).ok()?;
    let count = usize::try_from(size / 16).ok()?;
    let mut has_strtab = false;
    let mut has_symtab = false;
    let mut used_bytes: Option<u64> = None;
    for i in 0..count {
        let base = i.checked_mul(16).and_then(|d| off_usize.checked_add(d))?;
        let tag = read_u64_le(bytes, base)?;
        let val = read_u64_le(bytes, base.checked_add(8)?)?;
        if tag == 0 {
            used_bytes = Some(((i + 1) as u64).saturating_mul(16));
            break;
        }
        match tag {
            goblin::elf::dynamic::DT_STRTAB => {
                has_strtab = vaddr_to_file_offset(loads, bytes_len, val).is_some();
            }
            goblin::elf::dynamic::DT_SYMTAB => {
                has_symtab = vaddr_to_file_offset(loads, bytes_len, val).is_some();
            }
            _ => {}
        }
    }
    if has_strtab && has_symtab {
        used_bytes
    } else {
        None
    }
}

#[inline]
fn read_u16_le(bytes: &[u8], offset: usize) -> Option<u16> {
    let end = offset.checked_add(2)?;
    Some(u16::from_le_bytes(bytes.get(offset..end)?.try_into().ok()?))
}

#[inline]
fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    Some(u32::from_le_bytes(bytes.get(offset..end)?.try_into().ok()?))
}

#[inline]
fn read_u64_le(bytes: &[u8], offset: usize) -> Option<u64> {
    let end = offset.checked_add(8)?;
    Some(u64::from_le_bytes(bytes.get(offset..end)?.try_into().ok()?))
}

#[inline]
fn write_u16_le(bytes: &mut [u8], offset: usize, value: u16) {
    if let Some(end) = offset.checked_add(2) {
        if let Some(dst) = bytes.get_mut(offset..end) {
            dst.copy_from_slice(&value.to_le_bytes());
        }
    }
}

#[inline]
fn write_u64_le(bytes: &mut [u8], offset: usize, value: u64) {
    if let Some(end) = offset.checked_add(8) {
        if let Some(dst) = bytes.get_mut(offset..end) {
            dst.copy_from_slice(&value.to_le_bytes());
        }
    }
}

/// 已加载的 ELF 模块元数据
#[derive(Debug, Clone)]
pub struct LoadedModule {
    pub name: String,
    pub base_addr: u64,
    pub image_size: u64,
    /// 映射到内存中的 ELF Program Header 表首地址（供 `dl_iterate_phdr` 填充 `dlpi_phdr`）
    pub phdr_addr: u64,
    /// ELF Program Header 条目数（`e_phnum`，供 `dl_iterate_phdr` 填充 `dlpi_phnum`）
    pub phnum: u16,
    /// 导出符号表：符号名 -> 运行时绝对虚拟地址
    pub symbols: HashMap<String, u64>,
    /// `DT_NEEDED` 依赖库列表
    pub needed: Vec<String>,
    /// `DT_INIT` 与 `DT_INIT_ARRAY` 构造器绝对地址列表（按执行顺序）
    pub init_array: Vec<u64>,
}

impl LoadedModule {
    /// 按名称查找导出函数/全局变量地址
    pub fn find_symbol(&self, name: &str) -> EmuResult<u64> {
        self.symbols
            .get(name)
            .copied()
            .ok_or_else(|| EmuError::SymbolNotFound(name.to_string()))
    }
}

/// 精简版 ARM64 ELF Loader（保留 v0.1 简洁接口，供单模块快速加载）
pub struct ElfLoader;

impl ElfLoader {
    /// 从文件路径加载 Android ARM64 `.so`
    pub fn load_so<B: CpuBackend + ?Sized>(
        uc: &mut B,
        mem: &mut MemoryManager,
        path: impl AsRef<Path>,
        base_addr: u64,
    ) -> EmuResult<LoadedModule> {
        let path_ref = path.as_ref();
        let bytes = fs::read(path_ref)?;
        let name = path_ref
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unknown.so")
            .to_string();
        Self::load_bytes(uc, mem, &bytes, name, base_addr)
    }

    /// 从内存字节切片加载 Android ARM64 ELF 并完成基础重定位
    pub fn load_bytes<B: CpuBackend + ?Sized>(
        uc: &mut B,
        mem: &mut MemoryManager,
        bytes: &[u8],
        name: String,
        base_addr: u64,
    ) -> EmuResult<LoadedModule> {
        let prepared = prepare_elf_bytes(bytes);
        let elf = Elf::parse(&prepared)?;

        // 1. 校验架构与位宽：必须为 64-bit AArch64 ELF
        if !elf.is_64 || elf.header.e_machine != EM_AARCH64 {
            return Err(EmuError::InvalidElf(format!(
                "仅支持 64 位 AArch64 ELF (is_64={}, e_machine={})",
                elf.is_64, elf.header.e_machine
            )));
        }

        // 2. 遍历并映射所有 PT_LOAD 段（始终写入原始未修补 bytes，保持 Guest 内存中的 ELF Header / PHDR 原样）
        let vma_label = format!("/data/local/tmp/{name}");
        let max_vaddr = map_pt_load_segments(uc, mem, &elf, bytes, base_addr, &vma_label)?;

        // 3. 解析 .dynsym 导出符号表
        let symbols = extract_dynsyms(&elf, base_addr);

        // 4. 处理基础重定位 (.rela.dyn 与 .rela.plt)
        let all_relocs = elf.dynrelas.iter().chain(elf.pltrelocs.iter());
        for reloc in all_relocs {
            let patch_addr = base_addr + reloc.r_offset;
            let addend = reloc.r_addend.unwrap_or(0);

            match reloc.r_type {
                R_AARCH64_RELATIVE => {
                    let target = base_addr.wrapping_add_signed(addend);
                    mem.write_u64(uc, patch_addr, target)?;
                }
                R_AARCH64_GLOB_DAT | R_AARCH64_ABS64 | R_AARCH64_JUMP_SLOT => {
                    if let Some(sym) = elf.dynsyms.get(reloc.r_sym) {
                        if sym.st_value != 0 {
                            let sym_addr = base_addr + sym.st_value;
                            let target = sym_addr.wrapping_add_signed(addend);
                            mem.write_u64(uc, patch_addr, target)?;
                        }
                    }
                }
                _ => {}
            }
        }

        let needed = elf.libraries.iter().map(|s| s.to_string()).collect();
        let init_array = extract_init_array(uc, mem, &elf, base_addr)?;
        let (phdr_addr, phnum) = compute_phdr_vaddr(&elf, base_addr);

        Ok(LoadedModule {
            name,
            base_addr,
            image_size: align_up(max_vaddr, PAGE_SIZE),
            phdr_addr,
            phnum,
            symbols,
            needed,
            init_array,
        })
    }
}

/// 计算 ELF Program Header 表在内存中的虚拟地址与条目数 `(dlpi_phdr, dlpi_phnum)`
///
/// 严格校验整张 Program Header 表 `[off, off + phnum * e_phentsize)` 完整落于已映射 `PT_LOAD` 段内，
/// 避免返回未映射或被截断的悬空地址。
pub(crate) fn compute_phdr_vaddr(elf: &Elf<'_>, base_addr: u64) -> (u64, u16) {
    let phnum = elf.header.e_phnum;
    let phentsize = elf.header.e_phentsize as u64;
    if phnum == 0 || phentsize != 56 {
        return (0, 0);
    }
    let Some(table_size) = u64::from(phnum).checked_mul(phentsize) else {
        return (0, 0);
    };
    let is_vaddr_backed = |vaddr: u64| -> bool {
        let Some(vend) = vaddr.checked_add(table_size) else {
            return false;
        };
        elf.program_headers.iter().any(|load| {
            let backed = load.p_filesz.min(load.p_memsz);
            load.p_type == PT_LOAD
                && backed > 0
                && vaddr >= load.p_vaddr
                && load
                    .p_vaddr
                    .checked_add(backed)
                    .is_some_and(|load_end| vend <= load_end)
        })
    };
    if let Some(ph) = elf.program_headers.iter().find(|p| p.p_type == PT_PHDR) {
        if is_vaddr_backed(ph.p_vaddr) {
            return (base_addr.wrapping_add(ph.p_vaddr), phnum);
        }
    }
    let phoff = elf.header.e_phoff;
    let Some(ph_end) = phoff.checked_add(table_size) else {
        return (0, 0);
    };
    for ph in &elf.program_headers {
        let backed = ph.p_filesz.min(ph.p_memsz);
        if ph.p_type == PT_LOAD
            && backed > 0
            && phoff >= ph.p_offset
            && ph
                .p_offset
                .checked_add(backed)
                .is_some_and(|seg_end| ph_end <= seg_end)
        {
            return (
                base_addr
                    .wrapping_add(ph.p_vaddr)
                    .wrapping_add(phoff - ph.p_offset),
                phnum,
            );
        }
    }
    (0, 0)
}

/// 映射 ELF 中所有 `PT_LOAD` 段并返回最高虚拟地址偏移
pub(crate) fn map_pt_load_segments<B: CpuBackend + ?Sized>(
    uc: &mut B,
    mem: &mut MemoryManager,
    elf: &Elf<'_>,
    bytes: &[u8],
    base_addr: u64,
    vma_label: &str,
) -> EmuResult<u64> {
    // 预先全量校验所有 PT_LOAD 段的文件范围与虚拟地址算术，避免中途报错留下脏页
    for ph in &elf.program_headers {
        if ph.p_type != PT_LOAD || ph.p_memsz == 0 {
            continue;
        }
        if ph.p_filesz > ph.p_memsz {
            return Err(EmuError::InvalidElf(format!(
                "PT_LOAD 段 filesz(0x{:x}) 大于 memsz(0x{:x})",
                ph.p_filesz, ph.p_memsz
            )));
        }
        let seg_end_rel = ph.p_vaddr.checked_add(ph.p_memsz).ok_or_else(|| {
            EmuError::InvalidElf(format!(
                "PT_LOAD 段虚拟地址溢出: vaddr=0x{:x}, memsz=0x{:x}",
                ph.p_vaddr, ph.p_memsz
            ))
        })?;
        base_addr.checked_add(seg_end_rel).ok_or_else(|| {
            EmuError::InvalidElf(format!(
                "PT_LOAD 段装载地址溢出: base=0x{base_addr:x}, end_rel=0x{seg_end_rel:x}"
            ))
        })?;
        if ph.p_filesz > 0 {
            let file_end = ph.p_offset.checked_add(ph.p_filesz).ok_or_else(|| {
                EmuError::InvalidElf(format!(
                    "PT_LOAD 段文件偏移溢出: offset=0x{:x}, filesz=0x{:x}",
                    ph.p_offset, ph.p_filesz
                ))
            })?;
            if file_end > bytes.len() as u64 {
                return Err(EmuError::InvalidElf(format!(
                    "PT_LOAD 段越界: offset=0x{:x}, filesz=0x{:x}",
                    ph.p_offset, ph.p_filesz
                )));
            }
        }
    }

    let mut max_vaddr: u64 = 0;
    for ph in &elf.program_headers {
        if ph.p_type != PT_LOAD || ph.p_memsz == 0 {
            continue;
        }

        let seg_vaddr = base_addr + ph.p_vaddr;
        let perms = elf_flags_to_prot(ph.p_flags);

        mem.map_labeled(uc, seg_vaddr, ph.p_memsz, perms, vma_label, ph.p_offset)?;

        let file_off = ph.p_offset as usize;
        let file_sz = ph.p_filesz as usize;
        if file_sz > 0 {
            let file_end = file_off + file_sz;
            mem.write(uc, seg_vaddr, &bytes[file_off..file_end])?;
        }

        max_vaddr = max_vaddr.max(ph.p_vaddr + ph.p_memsz);
    }
    Ok(max_vaddr)
}

/// 提取 `.dynsym` 中本模块定义的导出符号
pub(crate) fn extract_dynsyms(elf: &Elf<'_>, base_addr: u64) -> HashMap<String, u64> {
    let mut symbols = HashMap::new();
    for sym in elf.dynsyms.iter() {
        if sym.st_value == 0 {
            continue;
        }
        if let Some(sym_name) = elf.dynstrtab.get_at(sym.st_name) {
            if !sym_name.is_empty() {
                symbols.insert(sym_name.to_string(), base_addr + sym.st_value);
            }
        }
    }
    symbols
}

/// 从 `PT_DYNAMIC` 中提取 `DT_INIT` 与 `DT_INIT_ARRAY` 构造器函数地址列表
/// 注意：必须在完成重定位之后调用，因为 `.init_array` 内的指针通常依赖 `R_AARCH64_RELATIVE` 回填
pub(crate) fn extract_init_array<B: CpuBackend + ?Sized>(
    uc: &B,
    mem: &MemoryManager,
    elf: &Elf<'_>,
    base_addr: u64,
) -> EmuResult<Vec<u64>> {
    let mut funcs = Vec::new();
    let Some(dynamic) = &elf.dynamic else {
        return Ok(funcs);
    };

    // 注意：goblin 的 `dynamic.info` 会将部分指针字段做 `vm_to_offset` 转换为文件偏移，
    // 在多段 PT_LOAD（p_vaddr != p_offset）的真实 Android `.so` 上会导致地址错位！
    // 因此直接遍历原始 `dynamic.dyns` 读取未转换的虚拟地址（DT_INIT / DT_INIT_ARRAY / DT_INIT_ARRAYSZ）。
    let mut init_vaddr: u64 = 0;
    let mut init_array_vaddr: u64 = 0;
    let mut init_array_sz: u64 = 0;

    for dyn_entry in &dynamic.dyns {
        match dyn_entry.d_tag {
            goblin::elf::dynamic::DT_INIT => init_vaddr = dyn_entry.d_val,
            goblin::elf::dynamic::DT_INIT_ARRAY => init_array_vaddr = dyn_entry.d_val,
            goblin::elf::dynamic::DT_INIT_ARRAYSZ => init_array_sz = dyn_entry.d_val,
            _ => {}
        }
    }

    if init_vaddr != 0 {
        funcs.push(base_addr + init_vaddr);
    }
    if init_array_vaddr != 0 && init_array_sz > 0 {
        let array_addr = base_addr + init_array_vaddr;
        let count = init_array_sz / 8;
        for i in 0..count {
            let fn_ptr = mem.read_u64(uc, array_addr + i * 8)?;
            // 按 ELF 规范跳过 0 和 -1 (0xFFFF_FFFF_FFFF_FFFF) 哨兵值
            if fn_ptr != 0 && fn_ptr != u64::MAX {
                funcs.push(fn_ptr);
            }
        }
    }

    Ok(funcs)
}

/// 将 ELF ProgramHeader 的 PF_R/PF_W/PF_X 权限位转换为 Unicorn Prot
#[inline]
pub(crate) fn elf_flags_to_prot(flags: u32) -> Prot {
    let mut prot = Prot::NONE;
    if flags & PF_R != 0 {
        prot |= Prot::READ;
    }
    if flags & PF_W != 0 {
        prot |= Prot::WRITE;
    }
    if flags & PF_X != 0 {
        prot |= Prot::EXEC;
    }
    prot
}
