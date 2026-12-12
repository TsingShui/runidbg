use std::collections::HashMap;

use unicorn_engine::RegisterARM64;

use crate::backend::{BackendWithData, CpuBackend, ARM64_SVC_HLE_INSN};
use crate::jni::types::JObjectRef;
use crate::memory::{align_down, align_up, read_guest_cstr, MemoryManager, PAGE_SIZE};
use crate::os::vfs::{BufferTransferKind, VirtualFs};

use super::builtin::{HleBuiltin, ARM64_RET_INSN, TRAMPOLINE_BASE};
use super::dispatch::{lookup_or_init_data_symbol, HleCallArgs, HleExecResult};
use super::hle_helpers::{c_errno_ret, linux_prot_to_uc, write_aarch64_stat};
use super::table::{
    AssetDirStream, AssetStream, DirStream, MmapFileBacking, PendingDlopen, PropInfoEntry,
    TrampolineTable, DL_ITERATE_STUB_ADDR, PROP_CALLBACK_STUB_ADDR,
};

pub(crate) fn collect_shared_backings_all(
    backings: &HashMap<u64, MmapFileBacking>,
) -> Vec<(u64, String, usize, usize)> {
    let mut out: Vec<(u64, String, usize, usize)> = backings
        .iter()
        .filter(|(_, b)| b.shared && b.len > 0)
        .map(|(&addr, b)| (addr, b.path.clone(), b.offset, b.len))
        .collect();
    out.sort_by_key(|(addr, _, _, _)| *addr);
    out
}

pub(crate) fn collect_shared_backings_for_path(
    backings: &HashMap<u64, MmapFileBacking>,
    target_path: &str,
) -> Vec<(u64, String, usize, usize)> {
    let mut out: Vec<(u64, String, usize, usize)> = backings
        .iter()
        .filter(|(_, b)| b.shared && b.len > 0 && b.path == target_path)
        .map(|(&addr, b)| (addr, b.path.clone(), b.offset, b.len))
        .collect();
    out.sort_by_key(|(addr, _, _, _)| *addr);
    out
}

pub(crate) fn collect_shared_backings_in_range(
    backings: &HashMap<u64, MmapFileBacking>,
    start: u64,
    len: usize,
) -> Vec<(u64, String, usize, usize)> {
    if len == 0 {
        return Vec::new();
    }
    let end = start.saturating_add(len as u64);
    let mut out = Vec::new();
    for (&map_addr, b) in backings {
        if !b.shared || b.len == 0 {
            continue;
        }
        let map_end = map_addr.saturating_add(b.len as u64);
        let ov_start = start.max(map_addr);
        let ov_end = end.min(map_end);
        if ov_start < ov_end {
            let delta = (ov_start - map_addr) as usize;
            let ov_len = (ov_end - ov_start) as usize;
            out.push((ov_start, b.path.clone(), b.offset + delta, ov_len));
        }
    }
    out.sort_by_key(|(addr, _, _, _)| *addr);
    out
}

pub(crate) fn take_munmap_shared_backings(
    backings: &mut HashMap<u64, MmapFileBacking>,
    unmap_start: u64,
    unmap_end: u64,
) -> Vec<(u64, String, usize, usize)> {
    if unmap_end <= unmap_start {
        return Vec::new();
    }
    let keys: Vec<u64> = backings
        .iter()
        .filter_map(|(&map_addr, b)| {
            let span = align_up((b.len as u64).max(1), PAGE_SIZE);
            let map_end = map_addr.saturating_add(span);
            (map_addr < unmap_end && map_end > unmap_start).then_some(map_addr)
        })
        .collect();
    let mut flush = Vec::new();
    for map_addr in keys {
        let Some(b) = backings.remove(&map_addr) else {
            continue;
        };
        let data_end = map_addr.saturating_add(b.len as u64);
        let ov_start = unmap_start.max(map_addr);
        let ov_end = unmap_end.min(data_end);
        if b.shared && ov_start < ov_end {
            let delta = (ov_start - map_addr) as usize;
            let ov_len = (ov_end - ov_start) as usize;
            flush.push((ov_start, b.path.clone(), b.offset + delta, ov_len));
        }
        if unmap_start > map_addr {
            let head_len = (unmap_start - map_addr).min(b.len as u64) as usize;
            if head_len > 0 {
                backings.insert(
                    map_addr,
                    MmapFileBacking {
                        path: b.path.clone(),
                        offset: b.offset,
                        len: head_len,
                        shared: b.shared,
                    },
                );
            }
        }
        if unmap_end < data_end {
            let skip = (unmap_end - map_addr) as usize;
            let tail_len = b.len.saturating_sub(skip);
            if tail_len > 0 {
                backings.insert(
                    unmap_end,
                    MmapFileBacking {
                        path: b.path,
                        offset: b.offset + skip,
                        len: tail_len,
                        shared: b.shared,
                    },
                );
            }
        }
    }
    flush.sort_by_key(|(addr, _, _, _)| *addr);
    flush
}

pub(crate) fn read_mmap_slices<B: CpuBackend + ?Sized>(
    uc: &mut B,
    slices: Vec<(u64, String, usize, usize)>,
) -> Vec<(String, usize, Vec<u8>)> {
    let mut writes = Vec::with_capacity(slices.len());
    for (addr, path, offset, len) in slices {
        if len == 0 {
            continue;
        }
        let mut buf = vec![0u8; len];
        if uc.mem_read(addr, &mut buf).is_ok() {
            writes.push((path, offset, buf));
        }
    }
    writes
}

pub(crate) fn clip_mmap_backings_after_truncate(
    backings: &mut HashMap<u64, MmapFileBacking>,
    path: &str,
    new_len: u64,
) {
    for b in backings.values_mut() {
        if b.path == path {
            let max_len = (new_len as usize).saturating_sub(b.offset);
            b.len = b.len.min(max_len);
        }
    }
}

pub(super) fn try_execute<B, D, F>(
    uc: &mut B,
    builtin: HleBuiltin,
    args: &HleCallArgs,
    get_state: &mut F,
) -> HleExecResult
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut TrampolineTable, &mut MemoryManager, &mut VirtualFs),
{
    let HleCallArgs {
        x0, x1, x2, x3, x4, lr, ..
    } = *args;
    let ret: u64 = match builtin {
        HleBuiltin::Open => {
            // int open(const char *path, int flags, mode_t mode) / __open_2(path, flags)
            let path = read_guest_cstr(uc, x0, 512);
            let resolved = {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                vfs.resolve_at_path(-100, &path).unwrap_or_else(|_| path.clone())
            };
            let slices = {
                let (table, _, _) = get_state(uc.get_data_mut());
                collect_shared_backings_for_path(&table.mmap_backings, &resolved)
            };
            let writes = read_mmap_slices(uc, slices);
            let (errno_addr, res) = {
                let (table, mem, vfs) = get_state(uc.get_data_mut());
                for (p, off, buf) in writes {
                    vfs.write_at_path(&p, off, &buf);
                }
                (table.errno_addr, vfs.open_with_flags(&path, x1 as u32, mem))
            };
            c_errno_ret(uc, errno_addr, res)
        }
        HleBuiltin::Close => {
            let fd = x0 as i32;
            let slices = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                vfs.fd_path(fd)
                    .map(|p| collect_shared_backings_for_path(&table.mmap_backings, p))
                    .unwrap_or_default()
            };
            let writes = read_mmap_slices(uc, slices);
            let (errno_addr, res) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                for (p, off, buf) in writes {
                    vfs.write_at_path(&p, off, &buf);
                }
                (table.errno_addr, vfs.close(fd))
            };
            c_errno_ret(uc, errno_addr, res)
        }
        HleBuiltin::Read => {
            // ssize_t read(int fd, void *buf, size_t count)
            let fd = x0 as i32;
            let count = (x2 as usize).min(16 * 1024 * 1024);
            let slices = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                vfs.fd_path(fd)
                    .map(|p| collect_shared_backings_for_path(&table.mmap_backings, p))
                    .unwrap_or_default()
            };
            let writes = read_mmap_slices(uc, slices);
            let (errno_addr, res) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                for (p, off, buf) in writes {
                    vfs.write_at_path(&p, off, &buf);
                }
                (table.errno_addr, vfs.read(fd, count))
            };
            match res {
                Ok(data) => {
                    if !data.is_empty() && x1 != 0 {
                        let _ = uc.mem_write(x1, &data);
                        let flush_exec = get_state(uc.get_data_mut())
                            .1
                            .has_exec_page_in(x1, data.len() as u64);
                        if flush_exec {
                            let _ = uc.flush_cache(x1, x1.saturating_add(data.len() as u64));
                        }
                    }
                    data.len() as u64
                }
                Err(e) => c_errno_ret(uc, errno_addr, e),
            }
        }
        HleBuiltin::Write => {
            // ssize_t write(int fd, const void *buf, size_t count)
            let count = (x2 as usize).min(16 * 1024 * 1024);
            let mut buf = vec![0u8; count];
            if count > 0 && x1 != 0 {
                let _ = uc.mem_read(x1, &mut buf);
            }
            let (errno_addr, res) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                (table.errno_addr, vfs.write(x0 as i32, &buf))
            };
            c_errno_ret(uc, errno_addr, res)
        }
        HleBuiltin::Pread => {
            // ssize_t pread(int fd, void *buf, size_t count, off_t offset)
            let fd = x0 as i32;
            let count = (x2 as usize).min(16 * 1024 * 1024);
            let offset = uc.reg_read(RegisterARM64::X3).unwrap_or(0) as usize;
            let slices = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                vfs.fd_path(fd)
                    .map(|p| collect_shared_backings_for_path(&table.mmap_backings, p))
                    .unwrap_or_default()
            };
            let writes = read_mmap_slices(uc, slices);
            let (errno_addr, res) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                for (p, off, buf) in writes {
                    vfs.write_at_path(&p, off, &buf);
                }
                (table.errno_addr, vfs.read_at(fd, offset, count))
            };
            match res {
                Some(data) => {
                    if !data.is_empty() && x1 != 0 {
                        let _ = uc.mem_write(x1, &data);
                        let flush_exec = get_state(uc.get_data_mut())
                            .1
                            .has_exec_page_in(x1, data.len() as u64);
                        if flush_exec {
                            let _ = uc.flush_cache(x1, x1.saturating_add(data.len() as u64));
                        }
                    }
                    data.len() as u64
                }
                None => c_errno_ret(uc, errno_addr, crate::os::vfs::EBADF),
            }
        }
        HleBuiltin::Pwrite => {
            // ssize_t pwrite(int fd, const void *buf, size_t count, off_t offset)
            let count = (x2 as usize).min(16 * 1024 * 1024);
            let offset = uc.reg_read(RegisterARM64::X3).unwrap_or(0) as usize;
            let mut buf = vec![0u8; count];
            if count > 0 && x1 != 0 {
                let _ = uc.mem_read(x1, &mut buf);
            }
            let (errno_addr, res) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                (table.errno_addr, vfs.write_at(x0 as i32, offset, &buf))
            };
            c_errno_ret(uc, errno_addr, res)
        }
        HleBuiltin::Lseek => {
            let (errno_addr, res) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                (table.errno_addr, vfs.lseek(x0 as i32, x1 as i64, x2 as i32))
            };
            c_errno_ret(uc, errno_addr, res)
        }
        HleBuiltin::Fstat => {
            let fd = x0 as i32;
            let slices = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                vfs.fd_path(fd)
                    .map(|p| collect_shared_backings_for_path(&table.mmap_backings, p))
                    .unwrap_or_default()
            };
            let writes = read_mmap_slices(uc, slices);
            let (errno_addr, res) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                for (p, off, buf) in writes {
                    vfs.write_at_path(&p, off, &buf);
                }
                (table.errno_addr, vfs.fstat_fd(fd))
            };
            match res {
                Ok((mode, size)) => {
                    if x1 != 0 && write_aarch64_stat(uc, x1, mode, size) {
                        0
                    } else {
                        c_errno_ret(uc, errno_addr, crate::os::vfs::EINVAL)
                    }
                }
                Err(e) => c_errno_ret(uc, errno_addr, e),
            }
        }
        builtin @ (HleBuiltin::Stat | HleBuiltin::Lstat) => {
            let follow_symlinks = matches!(builtin, HleBuiltin::Stat);
            let path = read_guest_cstr(uc, x0, 512);
            let resolved = {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                vfs.resolve_at_path(-100, &path).unwrap_or_else(|_| path.clone())
            };
            let slices = {
                let (table, _, _) = get_state(uc.get_data_mut());
                collect_shared_backings_for_path(&table.mmap_backings, &resolved)
            };
            let writes = read_mmap_slices(uc, slices);
            let (errno_addr, res) = {
                let (table, mem, vfs) = get_state(uc.get_data_mut());
                for (p, off, buf) in writes {
                    vfs.write_at_path(&p, off, &buf);
                }
                (
                    table.errno_addr,
                    vfs.stat_path_with_follow(&path, mem, follow_symlinks),
                )
            };
            match res {
                Ok((mode, size)) => {
                    if x1 != 0 && write_aarch64_stat(uc, x1, mode, size) {
                        0
                    } else {
                        c_errno_ret(uc, errno_addr, crate::os::vfs::EINVAL)
                    }
                }
                Err(e) => c_errno_ret(uc, errno_addr, e),
            }
        }
        HleBuiltin::Ftruncate => {
            let fd = x0 as i32;
            let new_len = x1;
            let target_path = {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                vfs.fd_path(fd).map(str::to_string)
            };
            if let Some(ref p) = target_path {
                let slices = {
                    let (table, _, _) = get_state(uc.get_data_mut());
                    collect_shared_backings_for_path(&table.mmap_backings, p)
                };
                let writes = read_mmap_slices(uc, slices);
                let (_, _, vfs) = get_state(uc.get_data_mut());
                for (path, off, buf) in writes {
                    vfs.write_at_path(&path, off, &buf);
                }
            }
            let (errno_addr, res) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                let res = vfs.ftruncate(fd, new_len);
                if res == 0 {
                    if let Some(ref p) = target_path {
                        clip_mmap_backings_after_truncate(&mut table.mmap_backings, p, new_len);
                    }
                }
                (table.errno_addr, res)
            };
            c_errno_ret(uc, errno_addr, res)
        }
        HleBuiltin::Access => {
            let path = read_guest_cstr(uc, x0, 512);
            let (errno_addr, res) = {
                let (table, mem, vfs) = get_state(uc.get_data_mut());
                (table.errno_addr, vfs.access(&path, mem))
            };
            c_errno_ret(uc, errno_addr, res)
        }
        HleBuiltin::Faccessat => {
            // int faccessat(int dirfd, const char *pathname, int mode, int flags)
            let dirfd = x0 as i32;
            let mode = x2 as u32;
            let flags = x3 as u32;
            let mut probe = [0u8; 1];
            let valid_ptr = x1 != 0 && uc.mem_read(x1, &mut probe).is_ok();
            let raw_path = if valid_ptr {
                read_guest_cstr(uc, x1, 1024)
            } else {
                String::new()
            };
            let (errno_addr, res) = {
                let (table, mem, vfs) = get_state(uc.get_data_mut());
                let r = if !valid_ptr {
                    -14 // -EFAULT
                } else {
                    vfs.faccessat(dirfd, &raw_path, mode, flags, mem)
                };
                (table.errno_addr, r)
            };
            c_errno_ret(uc, errno_addr, res)
        }
        HleBuiltin::Mkdir => {
            let path = read_guest_cstr(uc, x0, 512);
            let (errno_addr, res) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                (table.errno_addr, vfs.mkdir(&path))
            };
            c_errno_ret(uc, errno_addr, res)
        }
        HleBuiltin::Unlink => {
            let path = read_guest_cstr(uc, x0, 512);
            let (errno_addr, res) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                (table.errno_addr, vfs.unlink(&path))
            };
            c_errno_ret(uc, errno_addr, res)
        }
        HleBuiltin::Rename => {
            let old_path = read_guest_cstr(uc, x0, 512);
            let new_path = read_guest_cstr(uc, x1, 512);
            let (errno_addr, res) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                (table.errno_addr, vfs.rename(&old_path, &new_path))
            };
            c_errno_ret(uc, errno_addr, res)
        }
        HleBuiltin::Mmap => {
            // void *mmap(void *addr, size_t length, int prot, int flags, int fd, off_t offset)
            let hint = x0;
            let len = x1;
            let perms = linux_prot_to_uc(x2);
            let flags = uc.reg_read(RegisterARM64::X3).unwrap_or(0);
            let is_anon = (flags & 0x20) != 0;
            let shared = matches!(flags & 0x0f, 0x01 | 0x03);
            let fd = uc.reg_read(RegisterARM64::X4).unwrap_or(u64::MAX) as i32;
            let offset = uc.reg_read(RegisterARM64::X5).unwrap_or(0) as usize;

            let aligned_len = align_up(len.max(PAGE_SIZE), PAGE_SIZE);
            let file_path = if fd >= 0 && !is_anon {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                vfs.fd_path(fd).map(str::to_string)
            } else {
                None
            };

            if let Some(ref target_path) = file_path {
                let existing = {
                    let (table, _, _) = get_state(uc.get_data_mut());
                    collect_shared_backings_for_path(&table.mmap_backings, target_path)
                };
                let writes = read_mmap_slices(uc, existing);
                let (_, _, vfs) = get_state(uc.get_data_mut());
                for (path, off, buf) in writes {
                    vfs.write_at_path(&path, off, &buf);
                }
            }

            let file_bytes = if file_path.is_some() {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                vfs.read_at(fd, offset, len as usize)
            } else {
                None
            };

            let map_fixed = (flags & 0x10) != 0;
            let req_hint = if map_fixed && hint != 0 {
                align_down(hint, PAGE_SIZE)
            } else {
                0
            };

            if req_hint != 0 {
                let flush = {
                    let (table, _, _) = get_state(uc.get_data_mut());
                    take_munmap_shared_backings(
                        &mut table.mmap_backings,
                        req_hint,
                        req_hint.saturating_add(aligned_len),
                    )
                };
                let writes = read_mmap_slices(uc, flush);
                let (_, _, vfs) = get_state(uc.get_data_mut());
                for (path, off, buf) in writes {
                    vfs.write_at_path(&path, off, &buf);
                }
            }

            let label = file_path
                .as_deref()
                .map(|p| format!("[mmap:{p}]"))
                .unwrap_or_else(|| "[anon:hle_mmap]".to_string());

            let mapped_addr = {
                let mut tmp_mem =
                    std::mem::replace(get_state(uc.get_data_mut()).1, MemoryManager::new(0, 0));
                let res = tmp_mem.mmap(uc, req_hint, aligned_len, perms, label, offset as u64);
                *get_state(uc.get_data_mut()).1 = tmp_mem;
                res.ok()
            };

            if let Some(addr) = mapped_addr {
                if let Some(bytes) = file_bytes {
                    if !bytes.is_empty() {
                        let _ = uc.mem_write(addr, &bytes);
                    }
                }
                if shared {
                    if let Some(path) = file_path {
                        let (table, _, _) = get_state(uc.get_data_mut());
                        table.mmap_backings.insert(
                            addr,
                            MmapFileBacking {
                                path,
                                offset,
                                len: len as usize,
                                shared: true,
                            },
                        );
                    }
                }
                addr
            } else {
                u64::MAX
            }
        }
        HleBuiltin::Msync => {
            // int msync(void *addr, size_t length, int flags)
            let slices = {
                let (table, _, _) = get_state(uc.get_data_mut());
                collect_shared_backings_in_range(&table.mmap_backings, x0, x1 as usize)
            };
            let writes = read_mmap_slices(uc, slices);
            let (_, _, vfs) = get_state(uc.get_data_mut());
            for (path, off, buf) in writes {
                vfs.write_at_path(&path, off, &buf);
            }
            0
        }
        HleBuiltin::Munmap => {
            // int munmap(void *addr, size_t length)
            let aligned_start = align_down(x0, PAGE_SIZE);
            let aligned_len = align_up(x1.max(PAGE_SIZE), PAGE_SIZE);
            let aligned_end = aligned_start.saturating_add(aligned_len);
            let slices = {
                let (table, _, _) = get_state(uc.get_data_mut());
                take_munmap_shared_backings(&mut table.mmap_backings, aligned_start, aligned_end)
            };
            let writes = read_mmap_slices(uc, slices);
            {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                for (path, off, buf) in writes {
                    vfs.write_at_path(&path, off, &buf);
                }
            }
            let mut tmp_mem =
                std::mem::replace(get_state(uc.get_data_mut()).1, MemoryManager::new(0, 0));
            let _ = tmp_mem.munmap(uc, aligned_start, aligned_len);
            *get_state(uc.get_data_mut()).1 = tmp_mem;
            0
        }
        HleBuiltin::Mprotect => {
            // int mprotect(void *addr, size_t len, int prot)
            let aligned_addr = align_down(x0, PAGE_SIZE);
            let aligned_len = align_up(x1, PAGE_SIZE);
            let perms = linux_prot_to_uc(x2);
            if aligned_len == 0 {
                return HleExecResult::Return(0);
            }
            let mut tmp_mem =
                std::mem::replace(get_state(uc.get_data_mut()).1, MemoryManager::new(0, 0));
            let res = tmp_mem.mprotect(uc, aligned_addr, aligned_len, perms);
            *get_state(uc.get_data_mut()).1 = tmp_mem;
            if res.is_ok() {
                0
            } else {
                let errno_addr = get_state(uc.get_data_mut()).0.errno_addr;
                c_errno_ret(uc, errno_addr, crate::os::vfs::EINVAL)
            }
        }
        HleBuiltin::ClearCache => {
            if x1 > x0 {
                let _ = uc.flush_cache(x0, x1);
            }
            0
        }
        HleBuiltin::MemfdCreate => {
            // int memfd_create(const char *name, unsigned int flags)
            let errno_addr = get_state(uc.get_data_mut()).0.errno_addr;
            if x0 == 0 {
                return HleExecResult::Return(c_errno_ret(uc, errno_addr, -14));
            }
            let name = read_guest_cstr(uc, x0, 256);
            let res = get_state(uc.get_data_mut())
                .2
                .memfd_create(&name, x1 as u32);
            c_errno_ret(uc, errno_addr, res)
        }
        HleBuiltin::Fsync => {
            let fd = x0 as i32;
            let (target_path, errno_addr) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                (vfs.fd_path(fd).map(str::to_string), table.errno_addr)
            };
            if let Some(p) = target_path {
                let slices = {
                    let (table, _, _) = get_state(uc.get_data_mut());
                    collect_shared_backings_for_path(&table.mmap_backings, &p)
                };
                let writes = read_mmap_slices(uc, slices);
                let (_, _, vfs) = get_state(uc.get_data_mut());
                for (path, off, buf) in writes {
                    vfs.write_at_path(&path, off, &buf);
                }
                0
            } else {
                c_errno_ret(uc, errno_addr, crate::os::vfs::EBADF)
            }
        }
        HleBuiltin::SystemPropertyGet => {
            const PROP_VALUE_MAX: usize = 92;
            let key = read_guest_cstr(uc, x0, 256);
            let mut buffer = [0u8; PROP_VALUE_MAX];
            let n = {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                let bytes = vfs.get_property(&key).unwrap_or("").as_bytes();
                let n = bytes.len().min(PROP_VALUE_MAX - 1);
                buffer[..n].copy_from_slice(&bytes[..n]);
                n
            };
            if x1 != 0 && uc.mem_write(x1, &buffer[..=n]).is_ok() {
                if n > 0 {
                    let (_, _, vfs) = get_state(uc.get_data_mut());
                    vfs.notify_buffer_transfer(
                        BufferTransferKind::NdkSystemPropertyGet,
                        &key,
                        JObjectRef::NULL,
                        x1,
                        0,
                        &buffer[..n],
                        false,
                    );
                }
                n as u64
            } else {
                0
            }
        }
        HleBuiltin::Dlopen | HleBuiltin::AndroidDlopenExt => {
            // void* dlopen(const char* filename, int flags)
            // void* android_dlopen_ext(const char* filename, int flags, const android_dlextinfo* extinfo)
            const DL_HANDLE_MAIN: u64 = 0xD100_0000;
            const ANDROID_DLEXT_USE_LIBRARY_FD: u64 = 0x10;
            const ANDROID_DLEXT_USE_LIBRARY_FD_OFFSET: u64 = 0x20;
            let mut ext_fd: i32 = -1;
            let mut ext_offset: i64 = 0;
            if matches!(builtin, HleBuiltin::AndroidDlopenExt) && x2 != 0 {
                let mut ext_buf = [0u8; 40];
                if uc.mem_read(x2, &mut ext_buf).is_ok() {
                    let ext_flags = u64::from_le_bytes(ext_buf[0..8].try_into().unwrap());
                    if (ext_flags & ANDROID_DLEXT_USE_LIBRARY_FD) != 0 {
                        ext_fd = i32::from_le_bytes(ext_buf[28..32].try_into().unwrap());
                        if (ext_flags & ANDROID_DLEXT_USE_LIBRARY_FD_OFFSET) != 0 {
                            ext_offset = i64::from_le_bytes(ext_buf[32..40].try_into().unwrap());
                        }
                    }
                }
            }
            if x0 == 0 && ext_fd < 0 {
                DL_HANDLE_MAIN
            } else {
                let raw = if x0 != 0 {
                    read_guest_cstr(uc, x0, 512)
                } else {
                    String::new()
                };
                let base = raw.rsplit('/').next().unwrap_or(&raw);
                let is_proc_fd = raw.starts_with("/proc/");
                let (table, _, _) = get_state(uc.get_data_mut());
                if ext_fd < 0 {
                    if let Some(idx) = table.loaded_modules.iter().position(|m| {
                        m.name == raw
                            || m.aliases.iter().any(|a| a == &raw)
                            || (!is_proc_fd && !base.is_empty() && m.name == base)
                    }) {
                        table.last_dlerror = None;
                        return HleExecResult::Return(DL_HANDLE_MAIN + 1 + (idx as u64));
                    }
                }
                table.pending_dlopen = Some(PendingDlopen {
                    raw_path: raw,
                    ext_fd,
                    ext_offset,
                    lr,
                });
                return HleExecResult::EarlyReturn;
            }
        }
        HleBuiltin::Dlsym => {
            // void* dlsym(void* handle, const char* symbol)
            const DL_HANDLE_MAIN: u64 = 0xD100_0000;
            const DL_HANDLE_SYS: u64 = 0xD1FF_0001;
            let sym = read_guest_cstr(uc, x1, 256);
            if sym.is_empty() {
                0
            } else {
                // 1. 先按句柄在已加载 ELF 模块中查找
                let found_in_mod = {
                    let (table, _, _) = get_state(uc.get_data_mut());
                    if x0 > DL_HANDLE_MAIN && x0 < DL_HANDLE_SYS {
                        let idx = (x0 - DL_HANDLE_MAIN - 1) as usize;
                        table
                            .loaded_modules
                            .get(idx)
                            .and_then(|m| m.symbols.get(&sym).copied())
                    } else if x0 == 0 || x0 == DL_HANDLE_MAIN || x0 == (-1i64) as u64 {
                        table
                            .loaded_modules
                            .iter()
                            .find_map(|m| m.symbols.get(&sym).copied())
                    } else {
                        None
                    }
                };
                if let Some(addr) = found_in_mod {
                    addr
                } else if x0 == 0
                    || x0 == DL_HANDLE_MAIN
                    || x0 == DL_HANDLE_SYS
                    || x0 == (-1i64) as u64
                {
                    // 2. 先查内置/已分配 HLE 数据符号（如 environ / stdin / __sF / __stack_chk_guard / _ctype_；兼容旧版 .rtape 增量补初始化）
                    let data_sym_addr = lookup_or_init_data_symbol(uc, get_state, &sym);
                    if let Some(addr) = data_sym_addr {
                        addr
                    } else if HleBuiltin::from_symbol(&sym).is_some() {
                        let existing = get_state(uc.get_data_mut()).0.get_addr(&sym);
                        if let Some(addr) = existing {
                            addr
                        } else {
                            // 动态分配新跳板槽位
                            let (addr, ok) = {
                                let (table, mem, _) = get_state(uc.get_data_mut());
                                let slot_idx = table.slots.len() as u64;
                                let a = TRAMPOLINE_BASE + slot_idx * 4;
                                let action = HleBuiltin::from_symbol(&sym).unwrap();
                                table.slots.push(action);
                                table.name_to_addr.insert(sym.clone(), a);
                                let _ = mem;
                                (a, true)
                            };
                            if ok {
                                let insn = if uc.uses_svc_trampolines() {
                                    ARM64_SVC_HLE_INSN
                                } else {
                                    ARM64_RET_INSN
                                };
                                let _ = uc.mem_write(addr, &insn.to_le_bytes());
                                let _ = uc.flush_cache(addr, addr + 4);
                            }
                            addr
                        }
                    } else {
                        let (table, _, _) = get_state(uc.get_data_mut());
                        table.last_dlerror = Some(format!("undefined symbol: {sym}"));
                        0
                    }
                } else {
                    0
                }
            }
        }
        HleBuiltin::Dlclose => 0,
        HleBuiltin::Dlerror => {
            let err_str = {
                let (table, _, _) = get_state(uc.get_data_mut());
                table.last_dlerror.take()
            };
            if let Some(msg) = err_str {
                let mut bytes = msg.into_bytes();
                bytes.push(0);
                let ptr = {
                    let (_, mem, _) = get_state(uc.get_data_mut());
                    mem.alloc_heap(bytes.len() as u64).unwrap_or(0)
                };
                if ptr != 0 {
                    let _ = uc.mem_write(ptr, &bytes);
                }
                ptr
            } else {
                0
            }
        }
        HleBuiltin::Dladdr => {
            // int dladdr(const void* addr, Dl_info* info)
            // ARM64 Dl_info (32 bytes): dli_fname(0), dli_fbase(8), dli_sname(16), dli_saddr(24)
            if x1 == 0 {
                0
            } else {
                let found = {
                    let (table, _, _) = get_state(uc.get_data_mut());
                    table
                        .loaded_modules
                        .iter()
                        .find(|m| x0 >= m.base_addr && x0 < m.base_addr + m.image_size)
                        .map(|m| {
                            let best_sym = m
                                .symbols
                                .iter()
                                .filter(|(_, &saddr)| saddr <= x0)
                                .max_by_key(|(_, &saddr)| saddr)
                                .map(|(sname, &saddr)| (sname.clone(), saddr));
                            (m.name.clone(), m.base_addr, best_sym)
                        })
                };
                if let Some((mod_name, fbase, best_sym)) = found {
                    let mut fname_bytes = mod_name.into_bytes();
                    fname_bytes.push(0);
                    let (fname_ptr, sname_ptr, saddr) = {
                        let (_, mem, _) = get_state(uc.get_data_mut());
                        let fp = mem.alloc_heap(fname_bytes.len() as u64).unwrap_or(0);
                        let (sp, sa) = if let Some((sn, sa)) = best_sym {
                            let sp = mem.alloc_heap((sn.len() + 1) as u64).unwrap_or(0);
                            (Some((sp, sn)), sa)
                        } else {
                            (None, 0)
                        };
                        (fp, sp, sa)
                    };
                    if fname_ptr != 0 {
                        let _ = uc.mem_write(fname_ptr, &fname_bytes);
                    }
                    let sname_addr = if let Some((sp, sn)) = sname_ptr {
                        if sp != 0 {
                            let mut sb = sn.into_bytes();
                            sb.push(0);
                            let _ = uc.mem_write(sp, &sb);
                        }
                        sp
                    } else {
                        0
                    };
                    let mut info = [0u8; 32];
                    info[0..8].copy_from_slice(&fname_ptr.to_le_bytes());
                    info[8..16].copy_from_slice(&fbase.to_le_bytes());
                    info[16..24].copy_from_slice(&sname_addr.to_le_bytes());
                    info[24..32].copy_from_slice(&saddr.to_le_bytes());
                    let _ = uc.mem_write(x1, &info);
                    1
                } else {
                    0
                }
            }
        }
        HleBuiltin::DlIteratePhdr => {
            // int dl_iterate_phdr(int (*cb)(struct dl_phdr_info*, size_t, void*), void* data)
            if x0 == 0 {
                0
            } else {
                let cached = get_state(uc.get_data_mut()).0.dl_phdr_cache;
                let (arr_ptr, count) = if let Some((ptr, cnt)) = cached {
                    (ptr, cnt)
                } else {
                    let mods: Vec<(String, u64, u64, u16)> = {
                        let (table, _, _) = get_state(uc.get_data_mut());
                        table
                            .loaded_modules
                            .iter()
                            .map(|m| (m.name.clone(), m.base_addr, m.phdr_addr, m.phnum))
                            .collect()
                    };
                    if mods.is_empty() {
                        (0, 0)
                    } else {
                        let count = mods.len();
                        let arr_ptr = {
                            let (_, mem, _) = get_state(uc.get_data_mut());
                            mem.alloc_heap((count * 64) as u64).unwrap_or(0)
                        };
                        if arr_ptr == 0 {
                            (0, 0)
                        } else {
                            for (i, (name, base, phdr_addr, phnum)) in mods.into_iter().enumerate()
                            {
                                let mut nb = name.into_bytes();
                                nb.push(0);
                                let nptr = {
                                    let (_, mem, _) = get_state(uc.get_data_mut());
                                    mem.alloc_heap(nb.len() as u64).unwrap_or(0)
                                };
                                if nptr != 0 {
                                    let _ = uc.mem_write(nptr, &nb);
                                }
                                // ARM64 struct dl_phdr_info:
                                //   +0x00: Elf64_Addr dlpi_addr (u64)
                                //   +0x08: const char *dlpi_name (u64)
                                //   +0x10: const Elf64_Phdr *dlpi_phdr (u64)
                                //   +0x18: Elf64_Half dlpi_phnum (u16)
                                let mut entry = [0u8; 64];
                                entry[0..8].copy_from_slice(&base.to_le_bytes());
                                entry[8..16].copy_from_slice(&nptr.to_le_bytes());
                                entry[16..24].copy_from_slice(&phdr_addr.to_le_bytes());
                                entry[24..26].copy_from_slice(&phnum.to_le_bytes());
                                let _ = uc.mem_write(arr_ptr + (i as u64) * 64, &entry);
                            }
                            get_state(uc.get_data_mut()).0.dl_phdr_cache = Some((arr_ptr, count));
                            (arr_ptr, count)
                        }
                    }
                };
                if arr_ptr == 0 || count == 0 {
                    0
                } else {
                    let _ = uc.reg_write(RegisterARM64::X2, arr_ptr);
                    let _ = uc.reg_write(RegisterARM64::X3, count as u64);
                    let _ = uc.reg_write(RegisterARM64::PC, DL_ITERATE_STUB_ADDR);
                    return HleExecResult::EarlyReturn;
                }
            }
        }
        // ---- 目录遍历 API (opendir / readdir / closedir / rewinddir) ----
        HleBuiltin::Opendir => {
            let path = read_guest_cstr(uc, x0, 512);
            let entries = {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                vfs.list_dir(&path)
            };
            if let Some(entries) = entries {
                let (dir_ptr, dirent_buf) = {
                    let (table, mem, _) = get_state(uc.get_data_mut());
                    let dp = mem.alloc_heap(32).unwrap_or(0);
                    let db = mem.alloc_heap(304).unwrap_or(0);
                    if dp != 0 && db != 0 {
                        table.dir_streams.insert(
                            dp,
                            DirStream {
                                entries,
                                cursor: 0,
                                dirent_buf: db,
                            },
                        );
                    }
                    (dp, db)
                };
                if dir_ptr != 0 && dirent_buf != 0 {
                    dir_ptr
                } else {
                    0
                }
            } else {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                vfs.diag().record_missing_file(&path);
                0
            }
        }
        HleBuiltin::Readdir => {
            let next_item = {
                let (table, _, _) = get_state(uc.get_data_mut());
                if let Some(ds) = table.dir_streams.get_mut(&x0) {
                    if ds.cursor < ds.entries.len() {
                        let idx = ds.cursor;
                        ds.cursor += 1;
                        let (ref name, dtype) = ds.entries[idx];
                        Some((ds.dirent_buf, idx as u64 + 1, dtype, name.clone()))
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            if let Some((buf, ino, dtype, name)) = next_item {
                // ARM64 Bionic struct dirent: u64 d_ino @ 0, i64 d_off @ 8, u16 d_reclen @ 16, u8 d_type @ 18, char d_name[256] @ 19
                let mut raw = [0u8; 280];
                let name_bytes = name.as_bytes();
                let copy_len = name_bytes.len().min(255);
                let reclen = ((19 + copy_len + 1 + 7) & !7) as u16;
                raw[0..8].copy_from_slice(&ino.to_le_bytes());
                raw[8..16].copy_from_slice(&(ino as i64).to_le_bytes());
                raw[16..18].copy_from_slice(&reclen.to_le_bytes());
                raw[18] = dtype;
                raw[19..19 + copy_len].copy_from_slice(&name_bytes[..copy_len]);
                raw[19 + copy_len] = 0;
                let _ = uc.mem_write(buf, &raw);
                buf
            } else {
                0
            }
        }
        HleBuiltin::Closedir => {
            let removed = {
                let (table, mem, _) = get_state(uc.get_data_mut());
                if let Some(ds) = table.dir_streams.remove(&x0) {
                    mem.free_heap(ds.dirent_buf);
                    mem.free_heap(x0);
                    true
                } else {
                    false
                }
            };
            if removed {
                0
            } else {
                (-1i64) as u64
            }
        }
        HleBuiltin::Rewinddir => {
            let (table, _, _) = get_state(uc.get_data_mut());
            if let Some(ds) = table.dir_streams.get_mut(&x0) {
                ds.cursor = 0;
            }
            0
        }
        // ---- Bionic 新版属性 API (__system_property_find / read / read_callback) ----
        HleBuiltin::SystemPropertyFind => {
            let key = read_guest_cstr(uc, x0, 256);
            let val = {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                let v = vfs.get_property(&key).map(str::to_string);
                if v.is_none() {
                    vfs.diag().record_missing_property(&key);
                }
                v
            };
            if let Some(value) = val {
                let (pi, nptr, vptr) = {
                    let (table, mem, _) = get_state(uc.get_data_mut());
                    let pi = mem.alloc_heap(16).unwrap_or(0);
                    let np = mem.alloc_heap((key.len() + 1) as u64).unwrap_or(0);
                    let vp = mem.alloc_heap((value.len() + 1) as u64).unwrap_or(0);
                    if pi != 0 {
                        table.prop_infos.insert(
                            pi,
                            PropInfoEntry {
                                name: key.clone(),
                                value: value.clone(),
                                name_ptr: np,
                                value_ptr: vp,
                            },
                        );
                    }
                    (pi, np, vp)
                };
                if nptr != 0 {
                    let mut nb = key.into_bytes();
                    nb.push(0);
                    let _ = uc.mem_write(nptr, &nb);
                }
                if vptr != 0 {
                    let mut vb = value.into_bytes();
                    vb.push(0);
                    let _ = uc.mem_write(vptr, &vb);
                }
                pi
            } else {
                0
            }
        }
        HleBuiltin::SystemPropertyRead => {
            // int __system_property_read(const prop_info* pi, char* name, char* value)
            let entry = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                table.prop_infos.get(&x0).map(|p| {
                    let live_val = vfs
                        .get_property(&p.name)
                        .map(str::to_string)
                        .unwrap_or_else(|| p.value.clone());
                    (p.name.clone(), live_val)
                })
            };
            if let Some((name, val)) = entry {
                if x1 != 0 {
                    let mut nb = name.into_bytes();
                    nb.push(0);
                    let _ = uc.mem_write(x1, &nb);
                }
                if x2 != 0 {
                    let mut vb = val.as_bytes().to_vec();
                    vb.push(0);
                    let _ = uc.mem_write(x2, &vb);
                }
                val.len() as u64
            } else {
                0
            }
        }
        HleBuiltin::SystemPropertyReadCallback => {
            // void __system_property_read_callback(const prop_info* pi, void (*cb)(void* cookie, const char* name, const char* value, uint32_t serial), void* cookie)
            if x1 == 0 {
                0
            } else {
                let resolved = {
                    let (table, mem, vfs) = get_state(uc.get_data_mut());
                    if let Some(p) = table.prop_infos.get_mut(&x0) {
                        let live_val = vfs.get_property(&p.name).map(str::to_string);
                        let mut write_new: Option<(u64, String)> = None;
                        if let Some(ref lv) = live_val {
                            if lv != &p.value {
                                let alloc_res = if p.value_ptr != 0 && lv.len() <= p.value.len() {
                                    Some(p.value_ptr)
                                } else {
                                    mem.alloc_heap((lv.len() + 1) as u64).ok()
                                };
                                if let Some(new_vp) = alloc_res {
                                    p.value = lv.clone();
                                    p.value_ptr = new_vp;
                                    write_new = Some((new_vp, lv.clone()));
                                }
                            }
                        }
                        Some((p.name_ptr, p.value_ptr, write_new))
                    } else {
                        None
                    }
                };
                if let Some((nptr, vptr, write_new)) = resolved {
                    if let Some((vp, lv)) = write_new {
                        let mut vb = lv.into_bytes();
                        vb.push(0);
                        let _ = uc.mem_write(vp, &vb);
                    }
                    let _ = uc.reg_write(RegisterARM64::X9, x1); // callback
                    let _ = uc.reg_write(RegisterARM64::X0, x2); // cookie
                    let _ = uc.reg_write(RegisterARM64::X1, nptr); // name
                    let _ = uc.reg_write(RegisterARM64::X2, vptr); // value
                    let _ = uc.reg_write(RegisterARM64::X3, 1); // serial
                    let _ = uc.reg_write(RegisterARM64::PC, PROP_CALLBACK_STUB_ADDR);
                    return HleExecResult::EarlyReturn;
                }
                0
            }
        }
        HleBuiltin::AAssetManagerFromJava => {
            // AAssetManager* AAssetManager_fromJava(JNIEnv* env, jobject assetManager)
            const ASSET_MANAGER_HANDLE: u64 = 0xAA55_0001;
            let (_, _, vfs) = get_state(uc.get_data_mut());
            if vfs.strict_assets && (x0 == 0 || x1 == 0) {
                0
            } else {
                ASSET_MANAGER_HANDLE
            }
        }
        HleBuiltin::AAssetManagerOpen => {
            // AAsset* AAssetManager_open(AAssetManager* mgr, const char* filename, int mode)
            const ASSET_MANAGER_HANDLE: u64 = 0xAA55_0001;
            let strict = get_state(uc.get_data_mut()).2.strict_assets;
            if strict && (x0 != ASSET_MANAGER_HANDLE || x1 == 0) {
                0
            } else {
                let name = read_guest_cstr(uc, x1, 4096);
                let invalid_strict = strict
                    && (name.is_empty()
                        || name.starts_with('/')
                        || name.split('/').any(|p| p == ".."));
                if invalid_strict {
                    0
                } else {
                    let candidates: Vec<String> = if strict {
                        vec![format!("/assets/{name}")]
                    } else {
                        let trimmed = name.trim_start_matches('/');
                        vec![
                            format!("/assets/{trimmed}"),
                            format!("/{trimmed}"),
                            name.clone(),
                        ]
                    };
                    let (table, mem, vfs) = get_state(uc.get_data_mut());
                    let mut found = None;
                    for cand in &candidates {
                        let fd = vfs.open(cand, mem);
                        if fd >= 0 {
                            let fd = fd as i32;
                            let is_dir = matches!(
                                vfs.fstat_fd(fd),
                                Ok((mode, _)) if (mode & 0o170000) == 0o040000
                            );
                            if is_dir {
                                let _ = vfs.close(fd);
                                continue;
                            }
                            let mut all = Vec::new();
                            loop {
                                match vfs.read(fd, 65536) {
                                    Ok(chunk) if !chunk.is_empty() => all.extend_from_slice(&chunk),
                                    _ => break,
                                }
                            }
                            let _ = vfs.close(fd);
                            found = Some((cand.clone(), all));
                            break;
                        }
                    }
                    if let Some((path, data)) = found {
                        if let Ok(handle) = mem.alloc_heap(8) {
                            table.asset_streams.insert(
                                handle,
                                AssetStream {
                                    path,
                                    data,
                                    pos: 0,
                                    guest_buf: None,
                                },
                            );
                            handle
                        } else {
                            0
                        }
                    } else {
                        0
                    }
                }
            }
        }
        HleBuiltin::AAssetManagerOpenDir => {
            // AAssetDir* AAssetManager_openDir(AAssetManager* mgr, const char* dirName)
            let dir_name = read_guest_cstr(uc, x1, 512);
            let trimmed = dir_name.trim_matches('/');
            let vfs_dir = if trimmed.is_empty() {
                "/assets".to_string()
            } else {
                format!("/assets/{trimmed}")
            };
            let (table, mem, vfs) = get_state(uc.get_data_mut());
            let files: Vec<String> = vfs
                .list_dir(&vfs_dir)
                .unwrap_or_default()
                .into_iter()
                .filter(|(n, d_type)| n != "." && n != ".." && *d_type != 4)
                .map(|(n, _)| n)
                .collect();
            if let (Ok(handle), Ok(name_buf)) = (mem.alloc_heap(8), mem.alloc_heap(512)) {
                table.asset_dirs.insert(
                    handle,
                    AssetDirStream {
                        files,
                        cursor: 0,
                        name_buf,
                    },
                );
                handle
            } else {
                0
            }
        }
        HleBuiltin::AAssetRead => {
            // int AAsset_read(AAsset* asset, void* buf, size_t count)
            let chunk = {
                let (table, _, _) = get_state(uc.get_data_mut());
                if let Some(st) = table.asset_streams.get(&x0) {
                    let avail = st.data.len().saturating_sub(st.pos);
                    let n = (x2 as usize).min(avail).min(i32::MAX as usize);
                    Some((
                        st.path.clone(),
                        st.pos,
                        st.data[st.pos..st.pos + n].to_vec(),
                    ))
                } else {
                    None
                }
            };
            if let Some((path, pos_before, bytes)) = chunk {
                if !bytes.is_empty() && (x1 == 0 || uc.mem_write(x1, &bytes).is_err()) {
                    (-1i64) as u64
                } else {
                    let n = bytes.len();
                    let (table, _, vfs) = get_state(uc.get_data_mut());
                    if let Some(st) = table.asset_streams.get_mut(&x0) {
                        st.pos += n;
                    }
                    if n > 0 {
                        vfs.notify_buffer_transfer(
                            BufferTransferKind::NdkAssetRead,
                            &path,
                            JObjectRef::NULL,
                            x1,
                            pos_before,
                            &bytes,
                            false,
                        );
                    }
                    n as u64
                }
            } else {
                (-1i64) as u64
            }
        }
        HleBuiltin::AAssetSeek => {
            // off_t AAsset_seek(AAsset* asset, off_t offset, int whence)
            let (table, _, _) = get_state(uc.get_data_mut());
            if let Some(st) = table.asset_streams.get_mut(&x0) {
                let off = x1 as i64;
                let base = match x2 as i32 {
                    0 => Some(0i64),
                    1 => Some(st.pos as i64),
                    2 => Some(st.data.len() as i64),
                    _ => None,
                };
                if let Some(base) = base {
                    let next = base.saturating_add(off);
                    if next >= 0 && (next as usize) <= st.data.len() {
                        st.pos = next as usize;
                        next as u64
                    } else {
                        (-1i64) as u64
                    }
                } else {
                    (-1i64) as u64
                }
            } else {
                (-1i64) as u64
            }
        }
        HleBuiltin::AAssetGetLength => {
            let (table, _, _) = get_state(uc.get_data_mut());
            table
                .asset_streams
                .get(&x0)
                .map(|st| st.data.len() as u64)
                .unwrap_or(0)
        }
        HleBuiltin::AAssetGetRemainingLength => {
            let (table, _, _) = get_state(uc.get_data_mut());
            table
                .asset_streams
                .get(&x0)
                .map(|st| st.data.len().saturating_sub(st.pos) as u64)
                .unwrap_or(0)
        }
        HleBuiltin::AAssetGetBuffer => {
            let existing_or_alloc = {
                let (table, mem, vfs) = get_state(uc.get_data_mut());
                let observe = vfs.has_buffer_observer();
                if let Some(st) = table.asset_streams.get_mut(&x0) {
                    if let Some(ptr) = st.guest_buf {
                        let obs = if observe && !st.data.is_empty() {
                            Some(st.data.clone())
                        } else {
                            None
                        };
                        Some((ptr, false, st.path.clone(), obs))
                    } else if let Ok(ptr) = mem.alloc_heap(st.data.len().max(1) as u64) {
                        st.guest_buf = Some(ptr);
                        Some((ptr, true, st.path.clone(), Some(st.data.clone())))
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            match existing_or_alloc {
                Some((ptr, is_new, path, data_opt)) => {
                    if is_new {
                        if let Some(ref bytes) = data_opt {
                            if !bytes.is_empty() && uc.mem_write(ptr, bytes).is_err() {
                                let (table, mem, _) = get_state(uc.get_data_mut());
                                if let Some(st) = table.asset_streams.get_mut(&x0) {
                                    st.guest_buf = None;
                                }
                                mem.free_heap(ptr);
                                return HleExecResult::Return(0);
                            }
                        }
                    }
                    if let Some(ref bytes) = data_opt {
                        if !bytes.is_empty() {
                            let (_, _, vfs) = get_state(uc.get_data_mut());
                            vfs.notify_buffer_transfer(
                                BufferTransferKind::NdkAssetGetBuffer,
                                &path,
                                JObjectRef::NULL,
                                ptr,
                                0,
                                bytes,
                                false,
                            );
                        }
                    }
                    ptr
                }
                None => 0,
            }
        }
        HleBuiltin::AAssetClose => {
            let (table, mem, _) = get_state(uc.get_data_mut());
            if let Some(st) = table.asset_streams.remove(&x0) {
                if let Some(ptr) = st.guest_buf {
                    mem.free_heap(ptr);
                }
            }
            mem.free_heap(x0);
            0
        }
        HleBuiltin::AAssetDirGetNextFileName => {
            let next = {
                let (table, _, _) = get_state(uc.get_data_mut());
                if let Some(dir) = table.asset_dirs.get_mut(&x0) {
                    if dir.cursor < dir.files.len() {
                        let name = dir.files[dir.cursor].clone();
                        dir.cursor += 1;
                        Some((dir.name_buf, name))
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            if let Some((buf, name)) = next {
                let mut bytes = name.into_bytes();
                bytes.truncate(511);
                bytes.push(0);
                let _ = uc.mem_write(buf, &bytes);
                buf
            } else {
                0
            }
        }
        HleBuiltin::AAssetDirRewind => {
            let (table, _, _) = get_state(uc.get_data_mut());
            if let Some(dir) = table.asset_dirs.get_mut(&x0) {
                dir.cursor = 0;
            }
            0
        }
        HleBuiltin::AAssetDirClose => {
            let (table, mem, _) = get_state(uc.get_data_mut());
            if let Some(dir) = table.asset_dirs.remove(&x0) {
                mem.free_heap(dir.name_buf);
            }
            mem.free_heap(x0);
            0
        }
        HleBuiltin::EglGetDisplay => {
            get_state(uc.get_data_mut()).0.last_egl_error = 0x3000; // EGL_SUCCESS
            0x1
        }
        HleBuiltin::EglInitialize => {
            // EGLBoolean eglInitialize(EGLDisplay dpy, EGLint *major, EGLint *minor)
            if x0 == 0 {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x3008; // EGL_BAD_DISPLAY
                0
            } else {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x3000;
                if x1 != 0 {
                    let _ = uc.mem_write(x1, &1i32.to_le_bytes());
                }
                if x2 != 0 {
                    let _ = uc.mem_write(x2, &5i32.to_le_bytes());
                }
                1
            }
        }
        HleBuiltin::EglChooseConfig => {
            // EGLBoolean eglChooseConfig(dpy, attrib_list, EGLConfig *configs, EGLint config_size, EGLint *num_config)
            if x0 == 0 {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x3008; // EGL_BAD_DISPLAY
                0
            } else if x4 == 0 {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x300C; // EGL_BAD_PARAMETER
                0
            } else {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x3000;
                if x2 != 0 && (x3 as i32) > 0 {
                    let _ = uc.mem_write(x2, &1u64.to_le_bytes());
                }
                let _ = uc.mem_write(x4, &1i32.to_le_bytes());
                1
            }
        }
        HleBuiltin::EglCreateContext => {
            if x0 == 0 {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x3008;
                0
            } else {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x3000;
                0x2
            }
        }
        HleBuiltin::EglCreatePbufferSurface => {
            if x0 == 0 {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x3008;
                0
            } else {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x3000;
                0x3
            }
        }
        HleBuiltin::EglMakeCurrent => {
            if x0 == 0 {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x3008;
                0
            } else {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x3000;
                1
            }
        }
        HleBuiltin::EglSimpleTrue => {
            get_state(uc.get_data_mut()).0.last_egl_error = 0x3000;
            1
        }
        HleBuiltin::EglGetError => {
            let table = get_state(uc.get_data_mut()).0;
            let err = table.last_egl_error;
            table.last_egl_error = 0x3000; // EGL_SUCCESS
            u64::from(err)
        }
        HleBuiltin::EglQueryString => {
            // const char *eglQueryString(EGLDisplay dpy, EGLint name)
            let name_id = x1 as u32;
            if x0 == 0 && name_id != 0x3055 {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x3008; // EGL_BAD_DISPLAY
                0
            } else {
                let text_opt: Option<String> = {
                    let (table, _, vfs) = get_state(uc.get_data_mut());
                    let dev = vfs.device_profile();
                    match name_id {
                        0x3053 => Some(dev.egl_vendor().to_string()), // EGL_VENDOR
                        0x3054 => Some(dev.egl_version().to_string()), // EGL_VERSION
                        0x3055 => Some(dev.egl_extensions().to_string()), // EGL_EXTENSIONS
                        0x308D => Some("OpenGL_ES".to_string()),      // EGL_CLIENT_APIS
                        _ => {
                            table.last_egl_error = 0x300C; // EGL_BAD_PARAMETER
                            None
                        }
                    }
                };
                if let Some(text) = text_opt {
                    let (ptr, need_write) = {
                        let (table, mem, _) = get_state(uc.get_data_mut());
                        if let Some(&cached) = table.egl_str_cache.get(&text) {
                            table.last_egl_error = 0x3000;
                            (cached, false)
                        } else {
                            let p = mem.alloc_heap((text.len() + 1) as u64).unwrap_or(0);
                            if p != 0 {
                                table.egl_str_cache.insert(text.clone(), p);
                                table.last_egl_error = 0x3000;
                            } else {
                                table.last_egl_error = 0x3003; // EGL_BAD_ALLOC
                            }
                            (p, p != 0)
                        }
                    };
                    if need_write {
                        let mut bytes = text.into_bytes();
                        bytes.push(0);
                        let _ = uc.mem_write(ptr, &bytes);
                    }
                    ptr
                } else {
                    0
                }
            }
        }
        HleBuiltin::GlGetString => {
            // const GLubyte *glGetString(GLenum name)
            let name_id = x0 as u32;
            let text_opt: Option<String> = {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                let dev = vfs.device_profile();
                match name_id {
                    0x1F00 => Some(dev.gl_vendor().to_string()), // GL_VENDOR
                    0x1F01 => Some(dev.gl_renderer().to_string()), // GL_RENDERER
                    0x1F02 => Some(dev.gl_version().to_string()), // GL_VERSION
                    0x1F03 => Some(dev.gl_extensions().to_string()), // GL_EXTENSIONS
                    0x8B8C => Some(dev.gl_shading_language_version().to_string()), // GL_SHADING_LANGUAGE_VERSION
                    _ => None,
                }
            };
            if let Some(text) = text_opt {
                let (ptr, need_write) = {
                    let (table, mem, _) = get_state(uc.get_data_mut());
                    if let Some(&cached) = table.egl_str_cache.get(&text) {
                        (cached, false)
                    } else {
                        let p = mem.alloc_heap((text.len() + 1) as u64).unwrap_or(0);
                        if p != 0 {
                            table.egl_str_cache.insert(text.clone(), p);
                        }
                        (p, p != 0)
                    }
                };
                if need_write {
                    let mut bytes = text.into_bytes();
                    bytes.push(0);
                    let _ = uc.mem_write(ptr, &bytes);
                }
                ptr
            } else {
                0
            }
        }
        HleBuiltin::GlGetIntegerv => {
            // void glGetIntegerv(GLenum pname, GLint *data)
            if x1 != 0 {
                let (num_ext, screen_w, screen_h) = {
                    let (_, _, vfs) = get_state(uc.get_data_mut());
                    let dev = vfs.device_profile();
                    (
                        dev.gl_extensions().split_whitespace().count() as i32,
                        dev.screen_width as i32,
                        dev.screen_height as i32,
                    )
                };
                match x0 as u32 {
                    0x0D33 => {
                        let _ = uc.mem_write(x1, &16384i32.to_le_bytes()); // GL_MAX_TEXTURE_SIZE
                    }
                    0x8869 => {
                        let _ = uc.mem_write(x1, &16i32.to_le_bytes()); // GL_MAX_VERTEX_ATTRIBS
                    }
                    0x8872 => {
                        let _ = uc.mem_write(x1, &16i32.to_le_bytes()); // GL_MAX_TEXTURE_IMAGE_UNITS
                    }
                    0x821B => {
                        let _ = uc.mem_write(x1, &3i32.to_le_bytes()); // GL_MAJOR_VERSION
                    }
                    0x821C => {
                        let _ = uc.mem_write(x1, &2i32.to_le_bytes()); // GL_MINOR_VERSION
                    }
                    0x821D => {
                        let _ = uc.mem_write(x1, &num_ext.to_le_bytes()); // GL_NUM_EXTENSIONS
                    }
                    0x0D3A => {
                        // GL_MAX_VIEWPORT_DIMS (2 ints)
                        let mut out = [0u8; 8];
                        out[0..4].copy_from_slice(&16384i32.to_le_bytes());
                        out[4..8].copy_from_slice(&16384i32.to_le_bytes());
                        let _ = uc.mem_write(x1, &out);
                    }
                    0x0BA2 => {
                        // GL_VIEWPORT (4 ints: x, y, width, height)
                        let mut out = [0u8; 16];
                        out[8..12].copy_from_slice(&screen_w.to_le_bytes());
                        out[12..16].copy_from_slice(&screen_h.to_le_bytes());
                        let _ = uc.mem_write(x1, &out);
                    }
                    _ => {} // 未知 pname 保持 *data 原值不覆写
                }
            }
            0
        }
        other => return HleExecResult::Unhandled(other),
    };
    HleExecResult::Return(ret)
}
