use unicorn_engine::RegisterARM64;

use crate::backend::{BackendWithData, CpuBackend};
use crate::memory::{read_guest_cstr, read_guest_cstr_bytes, read_guest_u64, MemoryManager};
use crate::os::vfs::VirtualFs;

use super::builtin::HleBuiltin;
use super::dispatch::{HleCallArgs, HleExecResult};
use super::hle_helpers::{
    format_guest_printf, format_guest_vprintf, hle_strtok_step, parse_c_i64, run_guest_scanf_core,
    run_guest_sscanf, stdio_mode_to_flags, stdio_read_chunk, stdio_read_line, stdio_seek_back,
    write_bionic_file_struct,
};
use super::table::{StdioStream, TrampolineTable};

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
        x0,
        x1,
        x2,
        x3,
        x4,
        caller_pc,
        ..
    } = *args;
    let ret: u64 = match builtin {
        HleBuiltin::Malloc => {
            let alloc_sz = x0.max(1);
            let raw = {
                let (_, mem, _) = get_state(uc.get_data_mut());
                mem.alloc_heap(16 + alloc_sz).unwrap_or(0)
            };
            if raw != 0 {
                let _ = uc.mem_write(raw, &0x4845_4150_424C_4B31u64.to_le_bytes());
                let _ = uc.mem_write(raw + 8, &alloc_sz.to_le_bytes());
                let ptr = raw + 16;
                let (tramp, mem, _) = get_state(uc.get_data_mut());
                mem.record_heap_alloc(ptr, alloc_sz, caller_pc, "malloc");
                tramp.push_hle_event(crate::tracer::HleOpEvent {
                    kind: crate::tracer::ExtKind::HleMalloc,
                    subop_or_byte: 0,
                    aux_subop: 0,
                    dst: ptr,
                    src: 0,
                    len: alloc_sz,
                    caller_pc,
                });
                ptr
            } else {
                0
            }
        }
        HleBuiltin::Calloc => {
            let total = x0.saturating_mul(x1).max(1);
            let raw = {
                let (_, mem, _) = get_state(uc.get_data_mut());
                mem.alloc_heap(16 + total).unwrap_or(0)
            };
            if raw != 0 {
                let _ = uc.mem_write(raw, &0x4845_4150_424C_4B31u64.to_le_bytes());
                let _ = uc.mem_write(raw + 8, &total.to_le_bytes());
                let zeros = vec![0u8; total as usize];
                let _ = uc.mem_write(raw + 16, &zeros);
                let ptr = raw + 16;
                let (tramp, mem, _) = get_state(uc.get_data_mut());
                mem.record_heap_alloc(ptr, total, caller_pc, "calloc");
                tramp.push_hle_event(crate::tracer::HleOpEvent {
                    kind: crate::tracer::ExtKind::HleMalloc,
                    subop_or_byte: 1,
                    aux_subop: 0,
                    dst: ptr,
                    src: 0,
                    len: total,
                    caller_pc,
                });
                tramp.push_hle_event(crate::tracer::HleOpEvent {
                    kind: crate::tracer::ExtKind::HleMemset,
                    subop_or_byte: 0,
                    aux_subop: 2,
                    dst: ptr,
                    src: 0,
                    len: total,
                    caller_pc,
                });
                ptr
            } else {
                0
            }
        }
        HleBuiltin::Realloc => {
            let old_ptr = x0;
            if x1 == 0 {
                if old_ptr != 0 {
                    let (tramp, mem, _) = get_state(uc.get_data_mut());
                    mem.hle_free(old_ptr);
                    mem.record_heap_free(old_ptr, caller_pc);
                    tramp.push_hle_event(crate::tracer::HleOpEvent {
                        kind: crate::tracer::ExtKind::HleFree,
                        subop_or_byte: 0,
                        aux_subop: 0,
                        dst: old_ptr,
                        src: 0,
                        len: 0,
                        caller_pc,
                    });
                }
                0
            } else {
                let new_size = x1;
                let raw = {
                    let (_, mem, _) = get_state(uc.get_data_mut());
                    mem.alloc_heap(16 + new_size).unwrap_or(0)
                };
                if raw != 0 {
                    let _ = uc.mem_write(raw, &0x4845_4150_424C_4B31u64.to_le_bytes());
                    let _ = uc.mem_write(raw + 8, &new_size.to_le_bytes());
                    let new_ptr = raw + 16;
                    let mut copied_len = 0u64;
                    if old_ptr >= 16 {
                        let mut hdr = [0u8; 16];
                        if uc.mem_read(old_ptr - 16, &mut hdr).is_ok() {
                            let magic = u64::from_le_bytes(hdr[0..8].try_into().unwrap());
                            let old_sz = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
                            if magic == 0x4845_4150_424C_4B31 {
                                let copy_len = old_sz.min(new_size) as usize;
                                let mut data = vec![0u8; copy_len];
                                if uc.mem_read(old_ptr, &mut data).is_ok()
                                    && uc.mem_write(new_ptr, &data).is_ok()
                                {
                                    copied_len = copy_len as u64;
                                }
                            }
                        }
                    }
                    let (tramp, mem, _) = get_state(uc.get_data_mut());
                    mem.record_heap_alloc(new_ptr, new_size, caller_pc, "realloc");
                    tramp.push_hle_event(crate::tracer::HleOpEvent {
                        kind: crate::tracer::ExtKind::HleMalloc,
                        subop_or_byte: 2,
                        aux_subop: 0,
                        dst: new_ptr,
                        src: old_ptr,
                        len: new_size,
                        caller_pc,
                    });
                    if copied_len > 0 {
                        tramp.push_hle_event(crate::tracer::HleOpEvent {
                            kind: crate::tracer::ExtKind::HleMemcpy,
                            subop_or_byte: 2,
                            aux_subop: 0,
                            dst: new_ptr,
                            src: old_ptr,
                            len: copied_len,
                            caller_pc,
                        });
                    }
                    if old_ptr != 0 {
                        mem.hle_free(old_ptr);
                        mem.record_heap_free(old_ptr, caller_pc);
                        tramp.push_hle_event(crate::tracer::HleOpEvent {
                            kind: crate::tracer::ExtKind::HleFree,
                            subop_or_byte: 0,
                            aux_subop: 0,
                            dst: old_ptr,
                            src: 0,
                            len: 0,
                            caller_pc,
                        });
                    }
                    new_ptr
                } else {
                    0
                }
            }
        }
        HleBuiltin::PosixMemalign => {
            // int posix_memalign(void **memptr, size_t alignment, size_t size)
            let alignment = x1.max(16);
            let alloc_sz = x2.max(1);
            let raw = {
                let (_, mem, _) = get_state(uc.get_data_mut());
                mem.alloc_heap_aligned_with_header(alloc_sz, alignment)
                    .unwrap_or(0)
            };
            if raw != 0 && x0 != 0 {
                let aligned = raw + 16;
                let _ = uc.mem_write(raw, &0x4845_4150_424C_4B31u64.to_le_bytes());
                let _ = uc.mem_write(raw + 8, &alloc_sz.to_le_bytes());
                let _ = uc.mem_write(x0, &aligned.to_le_bytes());
                let (tramp, mem, _) = get_state(uc.get_data_mut());
                mem.record_heap_alloc(aligned, alloc_sz, caller_pc, "posix_memalign");
                tramp.push_hle_event(crate::tracer::HleOpEvent {
                    kind: crate::tracer::ExtKind::HleMalloc,
                    subop_or_byte: 3,
                    aux_subop: 0,
                    dst: aligned,
                    src: 0,
                    len: alloc_sz,
                    caller_pc,
                });
                0
            } else {
                if raw != 0 {
                    let (_, mem, _) = get_state(uc.get_data_mut());
                    mem.free_heap(raw);
                }
                12 // ENOMEM
            }
        }
        HleBuiltin::Free => {
            if x0 != 0 {
                let (tramp, mem, _) = get_state(uc.get_data_mut());
                mem.hle_free(x0);
                mem.record_heap_free(x0, caller_pc);
                tramp.push_hle_event(crate::tracer::HleOpEvent {
                    kind: crate::tracer::ExtKind::HleFree,
                    subop_or_byte: 0,
                    aux_subop: 0,
                    dst: x0,
                    src: 0,
                    len: 0,
                    caller_pc,
                });
            }
            0
        }
        HleBuiltin::CxaAtexit | HleBuiltin::NoopZero => 0,
        HleBuiltin::Memcpy | HleBuiltin::Memmove => {
            let len = x2 as usize;
            if len > 0 {
                let mut buf = vec![0u8; len];
                if uc.mem_read(x1, &mut buf).is_ok() && uc.mem_write(x0, &buf).is_ok() {
                    let subop = if matches!(builtin, HleBuiltin::Memmove) {
                        1
                    } else {
                        0
                    };
                    let (tramp, mem, _) = get_state(uc.get_data_mut());
                    let flush_exec = mem.has_exec_page_in(x0, len as u64);
                    tramp.push_hle_event(crate::tracer::HleOpEvent {
                        kind: crate::tracer::ExtKind::HleMemcpy,
                        subop_or_byte: subop,
                        aux_subop: 0,
                        dst: x0,
                        src: x1,
                        len: x2,
                        caller_pc,
                    });
                    if flush_exec {
                        let _ = uc.flush_cache(x0, x0.saturating_add(len as u64));
                    }
                }
            }
            x0
        }
        HleBuiltin::Memset => {
            let len = x2 as usize;
            if len > 0 {
                let byte = (x1 & 0xFF) as u8;
                let buf = vec![byte; len];
                if uc.mem_write(x0, &buf).is_ok() {
                    let (tramp, mem, _) = get_state(uc.get_data_mut());
                    let flush_exec = mem.has_exec_page_in(x0, len as u64);
                    tramp.push_hle_event(crate::tracer::HleOpEvent {
                        kind: crate::tracer::ExtKind::HleMemset,
                        subop_or_byte: byte,
                        aux_subop: 0,
                        dst: x0,
                        src: byte as u64,
                        len: x2,
                        caller_pc,
                    });
                    if flush_exec {
                        let _ = uc.flush_cache(x0, x0.saturating_add(len as u64));
                    }
                }
            }
            x0
        }
        HleBuiltin::Bzero => {
            let len = x1 as usize;
            if len > 0 {
                let buf = vec![0u8; len];
                if uc.mem_write(x0, &buf).is_ok() {
                    let (tramp, mem, _) = get_state(uc.get_data_mut());
                    let flush_exec = mem.has_exec_page_in(x0, len as u64);
                    tramp.push_hle_event(crate::tracer::HleOpEvent {
                        kind: crate::tracer::ExtKind::HleMemset,
                        subop_or_byte: 0,
                        aux_subop: 1,
                        dst: x0,
                        src: 0,
                        len: x1,
                        caller_pc,
                    });
                    if flush_exec {
                        let _ = uc.flush_cache(x0, x0.saturating_add(len as u64));
                    }
                }
            }
            0
        }
        HleBuiltin::Memcmp => {
            let len = x2 as usize;
            let mut a = vec![0u8; len];
            let mut b = vec![0u8; len];
            if len > 0 && uc.mem_read(x0, &mut a).is_ok() && uc.mem_read(x1, &mut b).is_ok() {
                match a.cmp(&b) {
                    std::cmp::Ordering::Less => (-1i64) as u64,
                    std::cmp::Ordering::Equal => 0,
                    std::cmp::Ordering::Greater => 1,
                }
            } else {
                0
            }
        }
        HleBuiltin::Memchr => {
            let needle = (x1 & 0xFF) as u8;
            let len = (x2 as usize).min(4 * 1024 * 1024);
            let mut buf = vec![0u8; len];
            if len > 0 && uc.mem_read(x0, &mut buf).is_ok() {
                buf.iter()
                    .position(|&b| b == needle)
                    .map(|p| x0 + p as u64)
                    .unwrap_or(0)
            } else {
                0
            }
        }
        HleBuiltin::Strlen => read_guest_cstr_bytes(uc, x0, 1024 * 1024).len() as u64,
        HleBuiltin::Strnlen => {
            let max_len = (x1 as usize).min(1024 * 1024);
            read_guest_cstr_bytes(uc, x0, max_len).len() as u64
        }
        HleBuiltin::Strcmp => {
            let a = read_guest_cstr_bytes(uc, x0, 1024 * 1024);
            let b = read_guest_cstr_bytes(uc, x1, 1024 * 1024);
            match a.cmp(&b) {
                std::cmp::Ordering::Less => (-1i64) as u64,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 1,
            }
        }
        HleBuiltin::Strncmp => {
            let n = (x2 as usize).min(1024 * 1024);
            let a = read_guest_cstr_bytes(uc, x0, n);
            let b = read_guest_cstr_bytes(uc, x1, n);
            match a.cmp(&b) {
                std::cmp::Ordering::Less => (-1i64) as u64,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 1,
            }
        }
        HleBuiltin::Strcasecmp => {
            let a: Vec<u8> = read_guest_cstr_bytes(uc, x0, 1024 * 1024)
                .into_iter()
                .map(|c| c.to_ascii_lowercase())
                .collect();
            let b: Vec<u8> = read_guest_cstr_bytes(uc, x1, 1024 * 1024)
                .into_iter()
                .map(|c| c.to_ascii_lowercase())
                .collect();
            match a.cmp(&b) {
                std::cmp::Ordering::Less => (-1i64) as u64,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 1,
            }
        }
        HleBuiltin::Strncasecmp => {
            let n = (x2 as usize).min(1024 * 1024);
            let a: Vec<u8> = read_guest_cstr_bytes(uc, x0, n)
                .into_iter()
                .map(|c| c.to_ascii_lowercase())
                .collect();
            let b: Vec<u8> = read_guest_cstr_bytes(uc, x1, n)
                .into_iter()
                .map(|c| c.to_ascii_lowercase())
                .collect();
            match a.cmp(&b) {
                std::cmp::Ordering::Less => (-1i64) as u64,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 1,
            }
        }
        HleBuiltin::Strcpy => {
            let mut src = read_guest_cstr_bytes(uc, x1, 1024 * 1024);
            src.push(0);
            let _ = uc.mem_write(x0, &src);
            x0
        }
        HleBuiltin::Strncpy => {
            let n = (x2 as usize).min(1024 * 1024);
            let src = read_guest_cstr_bytes(uc, x1, n);
            let mut dst = vec![0u8; n];
            let copy_len = src.len().min(n);
            dst[..copy_len].copy_from_slice(&src[..copy_len]);
            let _ = uc.mem_write(x0, &dst);
            x0
        }
        HleBuiltin::Strcat => {
            let dst_len = read_guest_cstr_bytes(uc, x0, 1024 * 1024).len();
            let mut src = read_guest_cstr_bytes(uc, x1, 1024 * 1024);
            src.push(0);
            let _ = uc.mem_write(x0 + dst_len as u64, &src);
            x0
        }
        HleBuiltin::Strchr => {
            let needle = (x1 & 0xFF) as u8;
            let bytes = read_guest_cstr_bytes(uc, x0, 1024 * 1024);
            if needle == 0 {
                x0 + bytes.len() as u64
            } else {
                bytes
                    .iter()
                    .position(|&b| b == needle)
                    .map(|p| x0 + p as u64)
                    .unwrap_or(0)
            }
        }
        HleBuiltin::Strrchr => {
            let needle = (x1 & 0xFF) as u8;
            let bytes = read_guest_cstr_bytes(uc, x0, 1024 * 1024);
            if needle == 0 {
                x0 + bytes.len() as u64
            } else {
                bytes
                    .iter()
                    .rposition(|&b| b == needle)
                    .map(|p| x0 + p as u64)
                    .unwrap_or(0)
            }
        }
        HleBuiltin::Strstr => {
            let hay = read_guest_cstr(uc, x0, 1024 * 1024);
            let needle = read_guest_cstr(uc, x1, 1024 * 1024);
            if needle.is_empty() {
                x0
            } else {
                hay.find(&needle).map(|p| x0 + p as u64).unwrap_or(0)
            }
        }
        HleBuiltin::Strspn => {
            let s = read_guest_cstr_bytes(uc, x0, 1024 * 1024);
            let accept = read_guest_cstr_bytes(uc, x1, 1024);
            s.iter().take_while(|b| accept.contains(b)).count() as u64
        }
        HleBuiltin::Strcspn => {
            let s = read_guest_cstr_bytes(uc, x0, 1024 * 1024);
            let reject = read_guest_cstr_bytes(uc, x1, 1024);
            s.iter().take_while(|b| !reject.contains(b)).count() as u64
        }
        HleBuiltin::Strdup => {
            let mut bytes = read_guest_cstr_bytes(uc, x0, 1024 * 1024);
            bytes.push(0);
            let alloc_sz = bytes.len() as u64;
            let raw = {
                let (_, mem, _) = get_state(uc.get_data_mut());
                mem.alloc_heap(16 + alloc_sz).unwrap_or(0)
            };
            if raw != 0 {
                let _ = uc.mem_write(raw, &0x4845_4150_424C_4B31u64.to_le_bytes());
                let _ = uc.mem_write(raw + 8, &alloc_sz.to_le_bytes());
                let _ = uc.mem_write(raw + 16, &bytes);
                let ptr = raw + 16;
                let (tramp, mem, _) = get_state(uc.get_data_mut());
                mem.record_heap_alloc(ptr, alloc_sz, caller_pc, "strdup");
                tramp.push_hle_event(crate::tracer::HleOpEvent {
                    kind: crate::tracer::ExtKind::HleMalloc,
                    subop_or_byte: 0,
                    aux_subop: 0,
                    dst: ptr,
                    src: 0,
                    len: alloc_sz,
                    caller_pc,
                });
                ptr
            } else {
                0
            }
        }
        HleBuiltin::Strtok => {
            let cur = if x0 != 0 {
                x0
            } else {
                get_state(uc.get_data_mut()).0.strtok_state_ptr
            };
            let (tok, next) = hle_strtok_step(uc, cur, x1);
            get_state(uc.get_data_mut()).0.strtok_state_ptr = next;
            tok
        }
        HleBuiltin::StrtokR => {
            if x2 == 0 {
                0
            } else {
                let cur = if x0 != 0 { x0 } else { read_guest_u64(uc, x2) };
                let (tok, next) = hle_strtok_step(uc, cur, x1);
                let _ = uc.mem_write(x2, &next.to_le_bytes());
                tok
            }
        }
        HleBuiltin::Snprintf => {
            // int snprintf(char *str, size_t size, const char *format, ...)
            let max_sz = x1 as usize;
            let fmt = read_guest_cstr(uc, x2, 4096);
            let formatted = format_guest_printf(uc, &fmt, 3);
            if max_sz > 0 && x0 != 0 {
                let bytes = formatted.as_bytes();
                let copy_len = bytes.len().min(max_sz - 1);
                let mut out = Vec::with_capacity(copy_len + 1);
                out.extend_from_slice(&bytes[..copy_len]);
                out.push(0);
                let _ = uc.mem_write(x0, &out);
            }
            formatted.len() as u64
        }
        HleBuiltin::SnprintfChk => {
            // int __snprintf_chk(char *dst, size_t size, int flags, size_t destlen, const char *fmt, ...)
            let max_sz = x1 as usize;
            let fmt_ptr = uc.reg_read(RegisterARM64::X4).unwrap_or(0);
            let fmt = read_guest_cstr(uc, fmt_ptr, 4096);
            let formatted = format_guest_printf(uc, &fmt, 5);
            if max_sz > 0 && x0 != 0 {
                let bytes = formatted.as_bytes();
                let copy_len = bytes.len().min(max_sz - 1);
                let mut out = Vec::with_capacity(copy_len + 1);
                out.extend_from_slice(&bytes[..copy_len]);
                out.push(0);
                let _ = uc.mem_write(x0, &out);
            }
            formatted.len() as u64
        }
        HleBuiltin::Sprintf => {
            // int sprintf(char *str, const char *format, ...)
            let fmt = read_guest_cstr(uc, x1, 4096);
            let formatted = format_guest_printf(uc, &fmt, 2);
            if x0 != 0 {
                let mut out = formatted.as_bytes().to_vec();
                out.push(0);
                let _ = uc.mem_write(x0, &out);
            }
            formatted.len() as u64
        }
        HleBuiltin::SprintfChk => {
            // int __sprintf_chk(char *dst, int flags, size_t destlen, const char *fmt, ...)
            let fmt_ptr = uc.reg_read(RegisterARM64::X3).unwrap_or(0);
            let fmt = read_guest_cstr(uc, fmt_ptr, 4096);
            let formatted = format_guest_printf(uc, &fmt, 4);
            if x0 != 0 {
                let mut out = formatted.as_bytes().to_vec();
                out.push(0);
                let _ = uc.mem_write(x0, &out);
            }
            formatted.len() as u64
        }
        HleBuiltin::Asprintf => {
            // int asprintf(char **strp, const char *format, ...)
            let fmt = read_guest_cstr(uc, x1, 4096);
            let formatted = format_guest_printf(uc, &fmt, 2);
            let mut out = formatted.as_bytes().to_vec();
            out.push(0);
            let alloc_sz = out.len() as u64;
            let raw = {
                let (_, mem, _) = get_state(uc.get_data_mut());
                mem.alloc_heap(16 + alloc_sz).unwrap_or(0)
            };
            if raw != 0 {
                let _ = uc.mem_write(raw, &0x4845_4150_424C_4B31u64.to_le_bytes());
                let _ = uc.mem_write(raw + 8, &alloc_sz.to_le_bytes());
                let ptr = raw + 16;
                let _ = uc.mem_write(ptr, &out);
                if x0 != 0 {
                    let _ = uc.mem_write(x0, &ptr.to_le_bytes());
                }
                let (tramp, mem, _) = get_state(uc.get_data_mut());
                mem.record_heap_alloc(ptr, alloc_sz, caller_pc, "asprintf");
                tramp.push_hle_event(crate::tracer::HleOpEvent {
                    kind: crate::tracer::ExtKind::HleMalloc,
                    subop_or_byte: 0,
                    aux_subop: 0,
                    dst: ptr,
                    src: 0,
                    len: alloc_sz,
                    caller_pc,
                });
                formatted.len() as u64
            } else {
                (-1i64) as u64
            }
        }
        HleBuiltin::Vasprintf => {
            // int vasprintf(char **strp, const char *format, va_list ap)
            let fmt = read_guest_cstr(uc, x1, 4096);
            let formatted = format_guest_vprintf(uc, &fmt, x2);
            let mut out = formatted.as_bytes().to_vec();
            out.push(0);
            let alloc_sz = out.len() as u64;
            let raw = {
                let (_, mem, _) = get_state(uc.get_data_mut());
                mem.alloc_heap(16 + alloc_sz).unwrap_or(0)
            };
            if raw != 0 {
                let _ = uc.mem_write(raw, &0x4845_4150_424C_4B31u64.to_le_bytes());
                let _ = uc.mem_write(raw + 8, &alloc_sz.to_le_bytes());
                let ptr = raw + 16;
                let _ = uc.mem_write(ptr, &out);
                if x0 != 0 {
                    let _ = uc.mem_write(x0, &ptr.to_le_bytes());
                }
                let (tramp, mem, _) = get_state(uc.get_data_mut());
                mem.record_heap_alloc(ptr, alloc_sz, caller_pc, "vasprintf");
                tramp.push_hle_event(crate::tracer::HleOpEvent {
                    kind: crate::tracer::ExtKind::HleMalloc,
                    subop_or_byte: 0,
                    aux_subop: 0,
                    dst: ptr,
                    src: 0,
                    len: alloc_sz,
                    caller_pc,
                });
                formatted.len() as u64
            } else {
                (-1i64) as u64
            }
        }
        HleBuiltin::Vsprintf => {
            // int vsprintf(char *str, const char *fmt, va_list ap)
            let fmt = read_guest_cstr(uc, x1, 4096);
            let formatted = format_guest_vprintf(uc, &fmt, x2);
            if x0 != 0 {
                let mut out = formatted.as_bytes().to_vec();
                out.push(0);
                let _ = uc.mem_write(x0, &out);
            }
            formatted.len() as u64
        }
        HleBuiltin::VsprintfChk => {
            // int __vsprintf_chk(char *dst, int flags, size_t destlen, const char *fmt, va_list ap)
            let fmt = read_guest_cstr(uc, x3, 4096);
            let formatted = format_guest_vprintf(uc, &fmt, x4);
            if x0 != 0 && x2 != 0 {
                let bytes = formatted.as_bytes();
                let copy_len = if x2 == u64::MAX {
                    bytes.len()
                } else {
                    bytes.len().min((x2 as usize).saturating_sub(1))
                };
                let mut out = Vec::with_capacity(copy_len + 1);
                out.extend_from_slice(&bytes[..copy_len]);
                out.push(0);
                let _ = uc.mem_write(x0, &out);
            }
            formatted.len() as u64
        }
        HleBuiltin::Vsnprintf => {
            // int vsnprintf(char *str, size_t size, const char *fmt, va_list ap)
            let max_sz = x1 as usize;
            let fmt = read_guest_cstr(uc, x2, 4096);
            let ap_ptr = uc.reg_read(RegisterARM64::X3).unwrap_or(0);
            let formatted = format_guest_vprintf(uc, &fmt, ap_ptr);
            if max_sz > 0 && x0 != 0 {
                let bytes = formatted.as_bytes();
                let copy_len = bytes.len().min(max_sz - 1);
                let mut out = Vec::with_capacity(copy_len + 1);
                out.extend_from_slice(&bytes[..copy_len]);
                out.push(0);
                let _ = uc.mem_write(x0, &out);
            }
            formatted.len() as u64
        }
        HleBuiltin::VsnprintfChk => {
            // int __vsnprintf_chk(char *dst, size_t size, int flags, size_t destlen, const char *fmt, va_list ap)
            let max_sz = x1 as usize;
            let fmt_ptr = uc.reg_read(RegisterARM64::X4).unwrap_or(0);
            let ap_ptr = uc.reg_read(RegisterARM64::X5).unwrap_or(0);
            let fmt = read_guest_cstr(uc, fmt_ptr, 4096);
            let formatted = format_guest_vprintf(uc, &fmt, ap_ptr);
            if max_sz > 0 && x0 != 0 {
                let bytes = formatted.as_bytes();
                let copy_len = bytes.len().min(max_sz - 1);
                let mut out = Vec::with_capacity(copy_len + 1);
                out.extend_from_slice(&bytes[..copy_len]);
                out.push(0);
                let _ = uc.mem_write(x0, &out);
            }
            formatted.len() as u64
        }
        HleBuiltin::Strerror => {
            let msg_addr = {
                let (table, _, _) = get_state(uc.get_data_mut());
                table.errno_addr + 8
            };
            let msg = format!("errno {}\0", x0 as i32);
            let _ = uc.mem_write(msg_addr, msg.as_bytes());
            msg_addr
        }
        HleBuiltin::Atoi => {
            let s = read_guest_cstr(uc, x0, 64);
            parse_c_i64(&s) as i32 as i64 as u64
        }
        HleBuiltin::Atol => {
            let s = read_guest_cstr(uc, x0, 128);
            parse_c_i64(&s) as u64
        }
        HleBuiltin::Sscanf => {
            // int sscanf(const char *str, const char *format, ...)
            let input = read_guest_cstr(uc, x0, 4096);
            let fmt = read_guest_cstr(uc, x1, 1024);
            run_guest_sscanf(uc, &input, &fmt) as u64
        }
        HleBuiltin::Strtol => {
            let s = read_guest_cstr(uc, x0, 128);
            let base = (x2 as u32).clamp(0, 36);
            let trimmed = s.trim();
            let parsed = if base == 0 {
                if let Some(hex) = trimmed
                    .strip_prefix("0x")
                    .or_else(|| trimmed.strip_prefix("0X"))
                {
                    i64::from_str_radix(hex, 16).unwrap_or(0)
                } else {
                    trimmed.parse::<i64>().unwrap_or(0)
                }
            } else {
                i64::from_str_radix(trimmed.trim_start_matches("0x"), base).unwrap_or(0)
            };
            if x1 != 0 {
                let end_ptr = x0 + s.len() as u64;
                let _ = uc.mem_write(x1, &end_ptr.to_le_bytes());
            }
            parsed as u64
        }
        HleBuiltin::Memalign => {
            // void *memalign(size_t alignment, size_t size)
            let align = x0.max(16);
            let size = x1.max(1);
            let raw = {
                let (_, mem, _) = get_state(uc.get_data_mut());
                mem.alloc_heap_aligned_with_header(size, align).unwrap_or(0)
            };
            if raw == 0 {
                0
            } else {
                let _ = uc.mem_write(raw, &0x4845_4150_424C_4B31u64.to_le_bytes());
                let _ = uc.mem_write(raw + 8, &size.to_le_bytes());
                let aligned = raw + 16;
                let (tramp, mem, _) = get_state(uc.get_data_mut());
                mem.record_heap_alloc(aligned, size, caller_pc, "memalign");
                tramp.push_hle_event(crate::tracer::HleOpEvent {
                    kind: crate::tracer::ExtKind::HleMalloc,
                    subop_or_byte: 3,
                    aux_subop: 0,
                    dst: aligned,
                    src: 0,
                    len: size,
                    caller_pc,
                });
                aligned
            }
        }
        HleBuiltin::Printf => {
            let fmt = read_guest_cstr(uc, x0, 512);
            fmt.len() as u64
        }
        HleBuiltin::Fprintf => {
            let fmt = read_guest_cstr(uc, x1, 512);
            let rendered = format_guest_printf(uc, &fmt, 2);
            let bytes = rendered.as_bytes();
            let (table, _, vfs) = get_state(uc.get_data_mut());
            if let Some(stream) = table.stdio_streams.get_mut(&x0) {
                stream.ungetc_buf = None;
                let fd = stream.fd;
                let written = vfs.write(fd, bytes);
                if written < 0 {
                    if let Some(s) = table.stdio_streams.get_mut(&x0) {
                        s.err = true;
                    }
                    (-1i64) as u64
                } else {
                    written as u64
                }
            } else {
                bytes.len() as u64
            }
        }
        HleBuiltin::Ctype(op) => {
            let c = (x0 & 0xFF) as u8;
            match op {
                "isalpha" => u64::from(c.is_ascii_alphabetic()),
                "isdigit" => u64::from(c.is_ascii_digit()),
                "isalnum" => u64::from(c.is_ascii_alphanumeric()),
                "isspace" => u64::from(c.is_ascii_whitespace()),
                "isupper" => u64::from(c.is_ascii_uppercase()),
                "islower" => u64::from(c.is_ascii_lowercase()),
                "isxdigit" => u64::from(c.is_ascii_hexdigit()),
                "isprint" => u64::from(c.is_ascii_graphic() || c == b' '),
                "toupper" => c.to_ascii_uppercase() as u64,
                "tolower" => c.to_ascii_lowercase() as u64,
                _ => 0,
            }
        }
        HleBuiltin::Fopen => {
            let path = read_guest_cstr(uc, x0, 1024);
            let mode = read_guest_cstr(uc, x1, 32);
            let (flags, append) = stdio_mode_to_flags(&mode);
            let (fp, fd_val) = {
                let (table, mem, vfs) = get_state(uc.get_data_mut());
                let fd = vfs.open_with_flags(&path, flags, mem);
                if fd < 0 {
                    (0u64, -1i32)
                } else {
                    if append {
                        let _ = vfs.lseek(fd as i32, 0, 2);
                    }
                    let handle = mem.alloc_heap(152).unwrap_or(0);
                    if handle != 0 {
                        table.stdio_streams.insert(
                            handle,
                            StdioStream {
                                fd: fd as i32,
                                eof: false,
                                err: false,
                                ungetc_buf: None,
                                is_popen: false,
                                exit_status: 0,
                            },
                        );
                        (handle, fd as i32)
                    } else {
                        let _ = vfs.close(fd as i32);
                        (0u64, -1i32)
                    }
                }
            };
            if fp != 0 {
                write_bionic_file_struct(uc, fp, fd_val);
            }
            fp
        }
        HleBuiltin::Fdopen => {
            let fd = x0 as i32;
            let fp = {
                let (table, mem, _) = get_state(uc.get_data_mut());
                if fd < 0 {
                    0
                } else {
                    let handle = mem.alloc_heap(152).unwrap_or(0);
                    if handle != 0 {
                        table.stdio_streams.insert(
                            handle,
                            StdioStream {
                                fd,
                                eof: false,
                                err: false,
                                ungetc_buf: None,
                                is_popen: false,
                                exit_status: 0,
                            },
                        );
                    }
                    handle
                }
            };
            if fp != 0 {
                write_bionic_file_struct(uc, fp, fd);
            }
            fp
        }
        HleBuiltin::Freopen => {
            let path = read_guest_cstr(uc, x0, 1024);
            let mode = read_guest_cstr(uc, x1, 32);
            let fp = x2;
            let (flags, append) = stdio_mode_to_flags(&mode);
            let (target, new_fd) = {
                let (table, mem, vfs) = get_state(uc.get_data_mut());
                let had_old = if let Some(old) = table.stdio_streams.remove(&fp) {
                    let _ = vfs.close(old.fd);
                    true
                } else {
                    false
                };
                // 拒绝向未注册/已失效的非空 fp 写入 152 字节 FILE 结构体，防止破坏已释放或重分配的 Guest 堆块
                if fp != 0 && !had_old {
                    (0u64, -1i32)
                } else {
                    let fd = vfs.open_with_flags(&path, flags, mem);
                    if fd < 0 {
                        if had_old && fp != 0 {
                            mem.free_heap(fp);
                        }
                        (0u64, -1i32)
                    } else {
                        if append {
                            let _ = vfs.lseek(fd as i32, 0, 2);
                        }
                        let target = if fp != 0 {
                            fp
                        } else {
                            mem.alloc_heap(152).unwrap_or(0)
                        };
                        if target != 0 {
                            table.stdio_streams.insert(
                                target,
                                StdioStream {
                                    fd: fd as i32,
                                    eof: false,
                                    err: false,
                                    ungetc_buf: None,
                                    is_popen: false,
                                    exit_status: 0,
                                },
                            );
                            (target, fd as i32)
                        } else {
                            let _ = vfs.close(fd as i32);
                            (0u64, -1i32)
                        }
                    }
                }
            };
            if target != 0 {
                write_bionic_file_struct(uc, target, new_fd);
            }
            target
        }
        HleBuiltin::Fclose => {
            let (table, mem, vfs) = get_state(uc.get_data_mut());
            if let Some(st) = table.stdio_streams.remove(&x0) {
                let _ = vfs.close(st.fd);
                mem.free_heap(x0);
                0
            } else {
                0
            }
        }
        HleBuiltin::Popen => {
            // FILE *popen(const char *command, const char *type)
            if x0 == 0 || x1 == 0 {
                let eaddr = get_state(uc.get_data_mut()).0.errno_addr;
                if eaddr != 0 {
                    let _ = uc.mem_write(eaddr, &22i32.to_le_bytes()); // EINVAL
                }
                0
            } else {
                let cmd = read_guest_cstr(uc, x0, 1024);
                let mode = read_guest_cstr(uc, x1, 32);
                if !matches!(mode.as_str(), "r" | "w" | "re" | "we") {
                    let eaddr = get_state(uc.get_data_mut()).0.errno_addr;
                    if eaddr != 0 {
                        let _ = uc.mem_write(eaddr, &22i32.to_le_bytes()); // EINVAL
                    }
                    0
                } else {
                    let is_write = mode.starts_with('w');
                    let (fp, fd_val) = {
                        let (table, mem, vfs) = get_state(uc.get_data_mut());
                        let configured = vfs.get_popen_output(&cmd).map(|b| b.to_vec());
                        let exit_status = if is_write || configured.is_some() {
                            0
                        } else {
                            // 未配置输出的只读命令（如 `which su`）：空输出 + POSIX wait status 退出码 1 (1 << 8)
                            1 << 8
                        };
                        let data = if is_write {
                            Vec::new()
                        } else {
                            configured.unwrap_or_default()
                        };
                        let fd = vfs.open_memory_buffer(format!("<popen:{cmd}>"), data);
                        let handle = mem.alloc_heap(152).unwrap_or(0);
                        if handle != 0 {
                            table.stdio_streams.insert(
                                handle,
                                StdioStream {
                                    fd,
                                    eof: false,
                                    err: false,
                                    ungetc_buf: None,
                                    is_popen: true,
                                    exit_status,
                                },
                            );
                        } else {
                            let _ = vfs.close(fd);
                        }
                        (handle, fd)
                    };
                    if fp != 0 {
                        write_bionic_file_struct(uc, fp, fd_val);
                    }
                    fp
                }
            }
        }
        HleBuiltin::Pclose => {
            let (ret_val, errno_addr) = {
                let (table, mem, vfs) = get_state(uc.get_data_mut());
                let is_valid_popen = table.stdio_streams.get(&x0).is_some_and(|st| st.is_popen);
                if is_valid_popen {
                    if let Some(st) = table.stdio_streams.remove(&x0) {
                        let _ = vfs.close(st.fd);
                        mem.free_heap(x0);
                        (st.exit_status as i64 as u64, 0u64)
                    } else {
                        ((-1i64) as u64, table.errno_addr)
                    }
                } else {
                    ((-1i64) as u64, table.errno_addr)
                }
            };
            if errno_addr != 0 {
                let _ = uc.mem_write(errno_addr, &22i32.to_le_bytes()); // EINVAL
            }
            ret_val
        }
        HleBuiltin::Fread => {
            // size_t fread(void *ptr, size_t size, size_t nmemb, FILE *stream)
            let dst = x0;
            let elem_size = x1 as usize;
            let nmemb = x2 as usize;
            let fp = x3;
            let total = elem_size.saturating_mul(nmemb).min(16 * 1024 * 1024);
            if elem_size == 0 || total == 0 || dst == 0 {
                0
            } else {
                let data = {
                    let (table, _, vfs) = get_state(uc.get_data_mut());
                    stdio_read_chunk(table, vfs, fp, total)
                };
                match data {
                    Some(bytes) => {
                        if !bytes.is_empty() {
                            let _ = uc.mem_write(dst, &bytes);
                        }
                        (bytes.len() / elem_size) as u64
                    }
                    None => 0,
                }
            }
        }
        HleBuiltin::Fwrite => {
            let src = x0;
            let elem_size = x1 as usize;
            let nmemb = x2 as usize;
            let fp = x3;
            let total = elem_size.saturating_mul(nmemb).min(16 * 1024 * 1024);
            if elem_size == 0 || total == 0 || src == 0 {
                0
            } else {
                let mut buf = vec![0u8; total];
                if uc.mem_read(src, &mut buf).is_err() {
                    0
                } else {
                    let (table, _, vfs) = get_state(uc.get_data_mut());
                    let fd = table.stdio_streams.get(&fp).map(|s| s.fd).unwrap_or(1);
                    let written = vfs.write(fd, &buf);
                    if written <= 0 {
                        0
                    } else {
                        (written as usize / elem_size) as u64
                    }
                }
            }
        }
        HleBuiltin::Fgets | HleBuiltin::FgetsChk => {
            // fgets(buf, size, fp)
            // Bionic: __fgets_chk(buf, size, fp, dst_len)
            // glibc:  __fgets_chk(buf, dst_len, size, fp)
            let dst = x0;
            let (max_size, fp) = if matches!(builtin, HleBuiltin::FgetsChk) {
                let (table, _, _) = get_state(uc.get_data_mut());
                if table.stdio_streams.contains_key(&x2) {
                    ((x1 as i32).max(0) as usize, x2)
                } else {
                    ((x2 as i32).max(0) as usize, x3)
                }
            } else {
                ((x1 as i32).max(0) as usize, x2)
            };
            if dst == 0 || max_size == 0 {
                0
            } else if max_size == 1 {
                let _ = uc.mem_write(dst, &[0u8]);
                dst
            } else {
                let line = {
                    let (table, _, vfs) = get_state(uc.get_data_mut());
                    stdio_read_line(table, vfs, fp, max_size - 1, b'\n')
                };
                match line {
                    Some(mut bytes) if !bytes.is_empty() => {
                        bytes.push(0);
                        let _ = uc.mem_write(dst, &bytes);
                        dst
                    }
                    _ => 0,
                }
            }
        }
        HleBuiltin::Getline | HleBuiltin::Getdelim => {
            // ssize_t getline(char **lineptr, size_t *n, FILE *stream)
            // ssize_t getdelim(char **lineptr, size_t *n, int delim, FILE *stream)
            let lineptr_ptr = x0;
            let n_ptr = x1;
            let (delim, fp) = if matches!(builtin, HleBuiltin::Getdelim) {
                (x2 as u8, x3)
            } else {
                (b'\n', x2)
            };
            let line = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                stdio_read_line(table, vfs, fp, 64 * 1024, delim)
            };
            match line {
                Some(mut bytes) if !bytes.is_empty() => {
                    let len = bytes.len();
                    bytes.push(0);
                    let cur_buf = if lineptr_ptr != 0 {
                        read_guest_u64(uc, lineptr_ptr)
                    } else {
                        0
                    };
                    let cur_cap = if n_ptr != 0 {
                        read_guest_u64(uc, n_ptr) as usize
                    } else {
                        0
                    };
                    let buf_ptr = if cur_buf != 0 && cur_cap >= bytes.len() {
                        cur_buf
                    } else {
                        let new_cap = bytes.len().max(128) as u64;
                        let new_ptr = {
                            let (_, mem, _) = get_state(uc.get_data_mut());
                            mem.alloc_heap(new_cap).unwrap_or(0)
                        };
                        if new_ptr != 0 {
                            if lineptr_ptr != 0 {
                                let _ = uc.mem_write(lineptr_ptr, &new_ptr.to_le_bytes());
                            }
                            if n_ptr != 0 {
                                let _ = uc.mem_write(n_ptr, &new_cap.to_le_bytes());
                            }
                        }
                        new_ptr
                    };
                    if buf_ptr != 0 {
                        let _ = uc.mem_write(buf_ptr, &bytes);
                        len as u64
                    } else {
                        (-1i64) as u64
                    }
                }
                _ => (-1i64) as u64,
            }
        }
        HleBuiltin::Fputs => {
            let s = read_guest_cstr(uc, x0, 65536);
            let fp = x1;
            let (table, _, vfs) = get_state(uc.get_data_mut());
            let fd = table.stdio_streams.get(&fp).map(|st| st.fd).unwrap_or(1);
            let w = vfs.write(fd, s.as_bytes());
            if w < 0 {
                (-1i64) as u64
            } else {
                w as u64
            }
        }
        HleBuiltin::Fgetc => {
            let (table, _, vfs) = get_state(uc.get_data_mut());
            match stdio_read_chunk(table, vfs, x0, 1) {
                Some(b) if !b.is_empty() => b[0] as u64,
                _ => (-1i64) as u64,
            }
        }
        HleBuiltin::Fputc => {
            let ch = x0 as u8;
            let fp = x1;
            let (table, _, vfs) = get_state(uc.get_data_mut());
            let fd = table.stdio_streams.get(&fp).map(|st| st.fd).unwrap_or(1);
            if vfs.write(fd, &[ch]) == 1 {
                ch as u64
            } else {
                (-1i64) as u64
            }
        }
        HleBuiltin::Ungetc => {
            let ch = x0 as i32;
            let fp = x1;
            if ch < 0 {
                (-1i64) as u64
            } else {
                let (table, _, _) = get_state(uc.get_data_mut());
                if let Some(st) = table.stdio_streams.get_mut(&fp) {
                    st.ungetc_buf = Some(ch as u8);
                    st.eof = false;
                    (ch as u8) as u64
                } else {
                    (-1i64) as u64
                }
            }
        }
        HleBuiltin::Fseek => {
            let fp = x0;
            let offset = x1 as i64;
            let whence = x2 as i32;
            let (table, _, vfs) = get_state(uc.get_data_mut());
            if let Some(st) = table.stdio_streams.get_mut(&fp) {
                st.ungetc_buf = None;
                st.eof = false;
                if vfs.lseek(st.fd, offset, whence) >= 0 {
                    0
                } else {
                    (-1i64) as u64
                }
            } else {
                (-1i64) as u64
            }
        }
        HleBuiltin::Ftell => {
            let (table, _, vfs) = get_state(uc.get_data_mut());
            if let Some(st) = table.stdio_streams.get(&x0) {
                let pos = vfs.lseek(st.fd, 0, 1);
                if pos < 0 {
                    (-1i64) as u64
                } else if st.ungetc_buf.is_some() && pos > 0 {
                    (pos - 1) as u64
                } else {
                    pos as u64
                }
            } else {
                (-1i64) as u64
            }
        }
        HleBuiltin::Rewind => {
            let (table, _, vfs) = get_state(uc.get_data_mut());
            if let Some(st) = table.stdio_streams.get_mut(&x0) {
                st.ungetc_buf = None;
                st.eof = false;
                st.err = false;
                let _ = vfs.lseek(st.fd, 0, 0);
            }
            0
        }
        HleBuiltin::Feof => {
            let (table, _, _) = get_state(uc.get_data_mut());
            u64::from(table.stdio_streams.get(&x0).is_some_and(|s| s.eof))
        }
        HleBuiltin::Ferror => {
            let (table, _, _) = get_state(uc.get_data_mut());
            u64::from(table.stdio_streams.get(&x0).is_some_and(|s| s.err))
        }
        HleBuiltin::Clearerr => {
            let (table, _, _) = get_state(uc.get_data_mut());
            if let Some(st) = table.stdio_streams.get_mut(&x0) {
                st.eof = false;
                st.err = false;
            }
            0
        }
        HleBuiltin::Fflush => 0,
        HleBuiltin::Fileno => {
            let (table, _, _) = get_state(uc.get_data_mut());
            table
                .stdio_streams
                .get(&x0)
                .map(|s| s.fd as i64 as u64)
                .unwrap_or((-1i64) as u64)
        }
        HleBuiltin::Fscanf => {
            // int fscanf(FILE *stream, const char *format, ...)
            let fp = x0;
            let fmt = read_guest_cstr(uc, x1, 1024);
            let chunk = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                stdio_read_chunk(table, vfs, fp, 4096)
            };
            match chunk {
                Some(bytes) if !bytes.is_empty() => {
                    let text = String::from_utf8_lossy(&bytes);
                    let (matched, consumed) = run_guest_scanf_core(uc, &text, &fmt);
                    let excess = bytes.len().saturating_sub(consumed);
                    if excess > 0 {
                        let (table, _, vfs) = get_state(uc.get_data_mut());
                        stdio_seek_back(table, vfs, fp, excess);
                    }
                    matched as i64 as u64
                }
                _ => (-1i64) as u64, // EOF
            }
        }
        other => return HleExecResult::Unhandled(other),
    };
    HleExecResult::Return(ret)
}
