use unicorn_engine::RegisterARM64;

use crate::backend::{BackendWithData, CpuBackend};
use crate::memory::{
    read_guest_cstr, read_guest_cstr_bytes, read_guest_u64, MemoryManager, PAGE_SIZE,
};
use crate::os::vfs::VirtualFs;

use super::builtin::HleBuiltin;
use super::dispatch::{lookup_or_init_data_symbol, HleCallArgs, HleExecResult};
use super::hle_helpers::{
    c_errno_ret, format_guest_printf_capped, format_guest_vprintf_capped, yield_sleep_if_worker,
};
use super::table::TrampolineTable;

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
        x5,
        caller_pc,
        ..
    } = *args;
    let ret: u64 = match builtin {
        HleBuiltin::Sysinfo => {
            // int sysinfo(struct sysinfo *info)
            let errno_addr = get_state(uc.get_data_mut()).0.errno_addr;
            if x0 == 0 {
                c_errno_ret(uc, errno_addr, -14)
            } else {
                let info_buf = {
                    let (_, _, vfs) = get_state(uc.get_data_mut());
                    crate::os::syscall::build_linux_sysinfo(vfs)
                };
                if uc.mem_write(x0, &info_buf).is_err() {
                    c_errno_ret(uc, errno_addr, -14)
                } else {
                    0
                }
            }
        }
        HleBuiltin::Getenv => {
            // char *getenv(const char *name) — 从 Guest 内存 `*environ` 数组按原始字节检索 `<name>=<value>` 并返回指向 `<value>` 的指针
            let name = if x0 == 0 {
                Vec::new()
            } else {
                read_guest_cstr_bytes(uc, x0, 256)
            };
            if name.is_empty() || name.contains(&b'=') {
                0
            } else {
                let env_var_addr = lookup_or_init_data_symbol(uc, get_state, "environ");
                let mut found = 0u64;
                if let Some(var_addr) = env_var_addr {
                    let envp = read_guest_u64(uc, var_addr);
                    if envp != 0 {
                        for idx in 0..256u64 {
                            let entry_ptr = read_guest_u64(uc, envp.wrapping_add(idx * 8));
                            if entry_ptr == 0 {
                                break;
                            }
                            let entry_bytes = read_guest_cstr_bytes(uc, entry_ptr, 1024);
                            if entry_bytes.len() > name.len()
                                && entry_bytes[..name.len()] == name[..]
                                && entry_bytes[name.len()] == b'='
                            {
                                found = entry_ptr.wrapping_add((name.len() + 1) as u64);
                                break;
                            }
                        }
                    }
                }
                found
            }
        }
        HleBuiltin::AndroidLogWrite => {
            let tag = read_guest_cstr(uc, x1, 256);
            let msg = read_guest_cstr(uc, x2, 4096);
            let len = msg.len() as u64;
            let (_, _, vfs) = get_state(uc.get_data_mut());
            vfs.breadcrumbs().push(format!("[android_log/{tag}] {msg}"));
            tracing::info!(target: "runidbg::hle", tag = %tag, "{msg}");
            vfs.push_android_log(x0 as u8, tag, msg);
            len
        }
        HleBuiltin::AndroidLogPrint => {
            let tag = read_guest_cstr(uc, x1, 256);
            let fmt = read_guest_cstr(uc, x2, 4096);
            let formatted = format_guest_printf_capped(uc, &fmt, 3, 4096);
            let len = formatted.len() as u64;
            let (_, _, vfs) = get_state(uc.get_data_mut());
            vfs.breadcrumbs()
                .push(format!("[android_log/{tag}] {formatted}"));
            tracing::info!(target: "runidbg::hle", tag = %tag, "{formatted}");
            vfs.push_android_log(x0 as u8, tag, formatted);
            len
        }
        HleBuiltin::AndroidLogVprint => {
            // int __android_log_vprint(int prio, const char *tag, const char *fmt, va_list ap)
            let tag = read_guest_cstr(uc, x1, 256);
            let fmt = read_guest_cstr(uc, x2, 4096);
            let formatted = format_guest_vprintf_capped(uc, &fmt, x3, 4096);
            let len = formatted.len() as u64;
            let (_, _, vfs) = get_state(uc.get_data_mut());
            vfs.breadcrumbs()
                .push(format!("[android_log/{tag}] {formatted}"));
            tracing::info!(target: "runidbg::hle", tag = %tag, "{formatted}");
            vfs.push_android_log(x0 as u8, tag, formatted);
            len
        }
        HleBuiltin::Ptrace => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            vfs.breadcrumbs()
                .push(format!("[HLE ptrace(req=0x{x0:x})] -> 0"));
            0
        }
        HleBuiltin::Errno => {
            let (table, _, _) = get_state(uc.get_data_mut());
            table.errno_addr
        }
        HleBuiltin::Getauxval => {
            let (val, errno_addr, errno_opt) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                let eaddr = table.errno_addr;
                if let Some(v) = vfs.get_auxv(x0) {
                    (v, eaddr, None)
                } else {
                    match x0 {
                        6 => (PAGE_SIZE, eaddr, None),                // AT_PAGESZ
                        11..=14 => (u64::from(vfs.uid), eaddr, None), // AT_UID / AT_EUID / AT_GID / AT_EGID
                        16 | 26 => (0, eaddr, None), // AT_HWCAP / AT_HWCAP2（默认 0，可用 set_auxv 覆写）
                        23 => (0, eaddr, None),      // AT_SECURE
                        other => {
                            vfs.diag().record_missing_auxv(other);
                            (0, eaddr, Some(2i32)) // ENOENT（仅未命中时按 glibc/Bionic 语义设置 errno）
                        }
                    }
                }
            };
            if let Some(errno_val) = errno_opt {
                if errno_addr != 0 {
                    let _ = uc.mem_write(errno_addr, &errno_val.to_le_bytes());
                }
            }
            val
        }
        HleBuiltin::Getpagesize => PAGE_SIZE,
        HleBuiltin::Sysconf => match x0 as i32 {
            39 | 40 => PAGE_SIZE, // Bionic _SC_PAGESIZE / _SC_PAGE_SIZE
            96 | 97 => 4,         // Bionic _SC_NPROCESSORS_CONF / _SC_NPROCESSORS_ONLN
            _ => 0,
        },
        HleBuiltin::Arc4Random => {
            let (tramp, _, vfs) = get_state(uc.get_data_mut());
            let mut b = [0u8; 4];
            vfs.fill_random(&mut b);
            let val = u32::from_le_bytes(b) as u64;
            tramp.push_hle_event(crate::tracer::HleOpEvent {
                kind: crate::tracer::ExtKind::HleSource,
                subop_or_byte: 1, // arc4random
                aux_subop: 0,
                dst: 0,
                src: val,
                len: 4,
                caller_pc,
            });
            val
        }
        HleBuiltin::Rand => {
            let (tramp, _, vfs) = get_state(uc.get_data_mut());
            if !tramp.rand_stub_warned {
                tramp.rand_stub_warned = true;
                tracing::warn!(
                    target: "runidbg::hle",
                    "rand()/random() 当前使用独立确定性 PRNG 桩实现（xorshift64，与 /dev/urandom 隔离，非真 glibc TYPE_3 状态机）；如需特定序列请用 emu.hook.importReplace(\"rand\", ...) 替换"
                );
            }
            let val = vfs.next_libc_rand() as u64;
            tramp.push_hle_event(crate::tracer::HleOpEvent {
                kind: crate::tracer::ExtKind::HleSource,
                subop_or_byte: 0, // rand
                aux_subop: 0,
                dst: 0,
                src: val,
                len: 4,
                caller_pc,
            });
            val
        }
        HleBuiltin::Srand => {
            let (tramp, _, vfs) = get_state(uc.get_data_mut());
            if !tramp.rand_stub_warned {
                tramp.rand_stub_warned = true;
                tracing::warn!(
                    target: "runidbg::hle",
                    "srand()/srandom() 当前作用于独立确定性 PRNG 桩实现（xorshift64，与 /dev/urandom 隔离，非真 glibc TYPE_3 状态机）；如需特定序列请用 emu.hook.importReplace(\"rand\", ...) 替换"
                );
            }
            let seed = (x0 as u32) as u64;
            vfs.seed_libc_rand(seed);
            let caller_pc = uc.reg_read(RegisterARM64::LR).unwrap_or(0);
            let (tramp, _, _) = get_state(uc.get_data_mut());
            tramp.push_hle_event(crate::tracer::HleOpEvent {
                kind: crate::tracer::ExtKind::HleSource,
                subop_or_byte: 7, // srand
                aux_subop: 0,
                dst: 0,
                src: seed,
                len: 4,
                caller_pc,
            });
            0
        }
        HleBuiltin::Arc4RandomBuf => {
            let len = (x1 as usize).min(1024 * 1024);
            let mut buf = vec![0u8; len];
            let first8 = {
                let (tramp, _, vfs) = get_state(uc.get_data_mut());
                vfs.fill_random(&mut buf);
                let mut f8 = [0u8; 8];
                let n = buf.len().min(8);
                f8[..n].copy_from_slice(&buf[..n]);
                let f8_val = u64::from_le_bytes(f8);
                if x0 != 0 && !buf.is_empty() {
                    tramp.push_hle_event(crate::tracer::HleOpEvent {
                        kind: crate::tracer::ExtKind::HleSource,
                        subop_or_byte: 4, // getrandom/arc4random_buf
                        aux_subop: 0,
                        dst: x0,
                        src: f8_val,
                        len: buf.len() as u64,
                        caller_pc,
                    });
                }
                f8_val
            };
            let _ = first8;
            if x0 != 0 && !buf.is_empty() {
                let _ = uc.mem_write(x0, &buf);
            }
            0
        }
        HleBuiltin::Getpid => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            vfs.pid as u64
        }
        HleBuiltin::Getppid => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            vfs.ppid as u64
        }
        HleBuiltin::Gettid | HleBuiltin::PthreadSelf => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            vfs.tid as u64
        }
        HleBuiltin::Getuid => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            vfs.uid as u64
        }
        HleBuiltin::Time => {
            let (errno_addr, sec) = {
                let (tramp, _, vfs) = get_state(uc.get_data_mut());
                let ns = vfs.current_clock_ns_for_id(0).unwrap_or(vfs.mono_clock_ns);
                (tramp.errno_addr, ns / 1_000_000_000)
            };
            if x0 != 0 && uc.mem_write(x0, &(sec as i64).to_le_bytes()).is_err() {
                c_errno_ret(uc, errno_addr, -14)
            } else {
                get_state(uc.get_data_mut())
                    .0
                    .push_hle_event(crate::tracer::HleOpEvent {
                        kind: crate::tracer::ExtKind::HleSource,
                        subop_or_byte: 3, // time
                        aux_subop: 0,
                        dst: x0,
                        src: sec,
                        len: if x0 != 0 { 8 } else { 0 },
                        caller_pc,
                    });
                sec
            }
        }
        HleBuiltin::ClockGettime => {
            // int clock_gettime(clockid_t clk_id, struct timespec *tp)
            let clk_id = x0 as i32;
            let (errno_addr, clk_valid) = {
                let (tramp, _, vfs) = get_state(uc.get_data_mut());
                (tramp.errno_addr, vfs.clock_resolution_ns(clk_id))
            };
            match clk_valid {
                Err(e) => c_errno_ret(uc, errno_addr, e),
                Ok(_) if x1 == 0 => c_errno_ret(uc, errno_addr, -14),
                Ok(_) => {
                    let ns_res = get_state(uc.get_data_mut())
                        .2
                        .current_clock_ns_for_id(clk_id);
                    match ns_res {
                        Ok(ns) => {
                            let sec = (ns / 1_000_000_000) as i64;
                            let nsec = (ns % 1_000_000_000) as i64;
                            let mut buf = [0u8; 16];
                            buf[0..8].copy_from_slice(&sec.to_le_bytes());
                            buf[8..16].copy_from_slice(&nsec.to_le_bytes());
                            if uc.mem_write(x1, &buf).is_err() {
                                c_errno_ret(uc, errno_addr, -14)
                            } else {
                                get_state(uc.get_data_mut()).0.push_hle_event(
                                    crate::tracer::HleOpEvent {
                                        kind: crate::tracer::ExtKind::HleSource,
                                        subop_or_byte: 6, // clock_gettime
                                        aux_subop: 0,
                                        dst: x1,
                                        src: ns / 1_000_000_000,
                                        len: 16,
                                        caller_pc,
                                    },
                                );
                                0
                            }
                        }
                        Err(e) => c_errno_ret(uc, errno_addr, e),
                    }
                }
            }
        }
        HleBuiltin::ClockGetres => {
            // int clock_getres(clockid_t clk_id, struct timespec *res)
            let clk_id = x0 as i32;
            let (errno_addr, res_ns) = {
                let (tramp, _, vfs) = get_state(uc.get_data_mut());
                (tramp.errno_addr, vfs.clock_resolution_ns(clk_id))
            };
            match res_ns {
                Ok(ns) => {
                    if x1 != 0 {
                        let mut buf = [0u8; 16];
                        buf[0..8].copy_from_slice(&0i64.to_le_bytes());
                        buf[8..16].copy_from_slice(&(ns as i64).to_le_bytes());
                        if uc.mem_write(x1, &buf).is_err() {
                            c_errno_ret(uc, errno_addr, -14)
                        } else {
                            0
                        }
                    } else {
                        0
                    }
                }
                Err(e) => c_errno_ret(uc, errno_addr, e),
            }
        }
        HleBuiltin::ClockNanosleep => {
            // int clock_nanosleep(clockid_t clk_id, int flags, const struct timespec *req, struct timespec *rem)
            // 注意 POSIX clock_nanosleep 直接返回正数错误码而非设置 errno；先按 Linux 顺序校验 clk_id 再读取 req
            let clk_id = x0 as i32;
            let flags = x1 as u32;
            let req_addr = x2;
            let rem_addr = x3;
            let clk_check = get_state(uc.get_data_mut())
                .2
                .validate_clock_nanosleep_id(clk_id);
            if let Err(e) = clk_check {
                (-e) as u64
            } else {
                let mut ts = [0u8; 16];
                if req_addr == 0 || uc.mem_read(req_addr, &mut ts).is_err() {
                    14 // EFAULT
                } else {
                    let sec = i64::from_le_bytes(ts[0..8].try_into().unwrap_or([0; 8]));
                    let nsec = i64::from_le_bytes(ts[8..16].try_into().unwrap_or([0; 8]));
                    if sec < 0 || !(0..1_000_000_000).contains(&nsec) {
                        22 // EINVAL
                    } else {
                        let req_ns = (sec as u64)
                            .saturating_mul(1_000_000_000)
                            .saturating_add(nsec as u64);
                        let abs_time = (flags & 1) != 0;
                        let yield_wake = {
                            let (table, _, vfs) = get_state(uc.get_data_mut());
                            if table.threads.in_scheduler_loop
                                && table.threads.current_tid != crate::os::MAIN_THREAD_TID
                                && table
                                    .threads
                                    .has_other_live_threads(table.threads.current_tid)
                            {
                                let delta_ns = if abs_time {
                                    let cur_ns = vfs
                                        .current_clock_ns_for_id(clk_id)
                                        .unwrap_or(vfs.mono_clock_ns);
                                    req_ns.saturating_sub(cur_ns)
                                } else {
                                    req_ns
                                };
                                Some(vfs.clock_nanos().saturating_add(delta_ns))
                            } else {
                                None
                            }
                        };
                        if let Some(wake_ns) = yield_wake {
                            if !abs_time && rem_addr != 0 && rem_addr != req_addr {
                                let _ = uc.mem_write(rem_addr, &[0u8; 16]);
                            }
                            get_state(uc.get_data_mut()).0.threads.pending_yield =
                                Some(crate::os::ThreadYieldRequest::YieldNow {
                                    resume_ret: 0,
                                    wake_ns: Some(wake_ns),
                                    from_syscall: false,
                                });
                            let _ = CpuBackend::stop(uc);
                            return HleExecResult::EarlyReturn;
                        }
                        let res = get_state(uc.get_data_mut())
                            .2
                            .clock_nanosleep(clk_id, abs_time, req_ns);
                        match res {
                            Err(e) => (-e) as u64,
                            Ok(()) => {
                                if !abs_time && rem_addr != 0 && rem_addr != req_addr {
                                    let _ = uc.mem_write(rem_addr, &[0u8; 16]);
                                }
                                0
                            }
                        }
                    }
                }
            }
        }
        HleBuiltin::TimespecGet => {
            // int timespec_get(struct timespec *ts, int base) — C11 TIME_UTC == 1
            let base = x1 as i32;
            if base != 1 || x0 == 0 {
                0
            } else {
                let ns = {
                    let (_, _, vfs) = get_state(uc.get_data_mut());
                    vfs.current_clock_ns_for_id(0).unwrap_or(vfs.mono_clock_ns)
                };
                let sec = (ns / 1_000_000_000) as i64;
                let nsec = (ns % 1_000_000_000) as i64;
                let mut buf = [0u8; 16];
                buf[0..8].copy_from_slice(&sec.to_le_bytes());
                buf[8..16].copy_from_slice(&nsec.to_le_bytes());
                if uc.mem_write(x0, &buf).is_err() {
                    0
                } else {
                    get_state(uc.get_data_mut())
                        .0
                        .push_hle_event(crate::tracer::HleOpEvent {
                            kind: crate::tracer::ExtKind::HleSource,
                            subop_or_byte: 6, // clock_gettime
                            aux_subop: 0,
                            dst: x0,
                            src: ns / 1_000_000_000,
                            len: 16,
                            caller_pc,
                        });
                    base as u64
                }
            }
        }
        HleBuiltin::Gettimeofday => {
            // int gettimeofday(struct timeval *tv, struct timezone *tz)
            let (errno_addr, ns) = {
                let (tramp, _, vfs) = get_state(uc.get_data_mut());
                (
                    tramp.errno_addr,
                    vfs.current_clock_ns_for_id(0).unwrap_or(vfs.mono_clock_ns),
                )
            };
            let mut fault = false;
            if x0 != 0 {
                let sec = (ns / 1_000_000_000) as i64;
                let usec = ((ns % 1_000_000_000) / 1_000) as i64;
                let mut buf = [0u8; 16];
                buf[0..8].copy_from_slice(&sec.to_le_bytes());
                buf[8..16].copy_from_slice(&usec.to_le_bytes());
                if uc.mem_write(x0, &buf).is_err() {
                    fault = true;
                }
            }
            if !fault && x1 != 0 && uc.mem_write(x1, &[0u8; 8]).is_err() {
                fault = true;
            }
            if fault {
                c_errno_ret(uc, errno_addr, -14)
            } else {
                if x0 != 0 {
                    get_state(uc.get_data_mut())
                        .0
                        .push_hle_event(crate::tracer::HleOpEvent {
                            kind: crate::tracer::ExtKind::HleSource,
                            subop_or_byte: 5, // gettimeofday
                            aux_subop: 0,
                            dst: x0,
                            src: ns / 1_000_000_000,
                            len: 16,
                            caller_pc,
                        });
                }
                0
            }
        }
        HleBuiltin::LocaltimeR => {
            // struct tm *localtime_r(const time_t *timep, struct tm *result)
            // Linux AArch64 struct tm (56 bytes): 9 x i32 + 4B pad + i64 tm_gmtoff + u64 tm_zone
            let (errno_addr, tzname_var) = {
                let (table, _, _) = get_state(uc.get_data_mut());
                (
                    table.errno_addr,
                    table
                        .data_symbols
                        .get("tzname")
                        .map(|&(a, _)| a)
                        .unwrap_or(0),
                )
            };
            let mut t_bytes = [0u8; 8];
            if x0 == 0 || x1 == 0 || uc.mem_read(x0, &mut t_bytes).is_err() {
                if errno_addr != 0 {
                    let _ = uc.mem_write(errno_addr, &14i32.to_le_bytes()); // EFAULT
                }
                0
            } else {
                let ts = i64::from_le_bytes(t_bytes);
                let days = ts.div_euclid(86_400);
                let rem = ts.rem_euclid(86_400);
                let hour = (rem / 3600) as i32;
                let min = ((rem % 3600) / 60) as i32;
                let sec = (rem % 60) as i32;
                let wday = (days + 4).rem_euclid(7) as i32;
                // Howard Hinnant Gregorian civil_from_days
                let z = i128::from(days) + 719_468;
                let era = z.div_euclid(146_097);
                let doe = z.rem_euclid(146_097);
                let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
                let mut y = yoe + era * 400;
                let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
                let mp = (5 * doy + 2) / 153;
                let d = doy - (153 * mp + 2) / 5 + 1;
                let m = if mp < 10 { mp + 3 } else { mp - 9 };
                if m <= 2 {
                    y += 1;
                }
                match i32::try_from(y - 1900) {
                    Err(_) => {
                        if errno_addr != 0 {
                            let _ = uc.mem_write(errno_addr, &75i32.to_le_bytes());
                            // EOVERFLOW
                        }
                        0
                    }
                    Ok(tm_year) => {
                        let is_leap = (y.rem_euclid(4) == 0 && y.rem_euclid(100) != 0)
                            || y.rem_euclid(400) == 0;
                        const MONTH_DAYS_BEFORE: [i32; 12] =
                            [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
                        let yday = MONTH_DAYS_BEFORE[(m - 1) as usize]
                            + (d as i32 - 1)
                            + i32::from(is_leap && m > 2);
                        let tm_mon = (m - 1) as i32;
                        let tm_mday = d as i32;
                        let utc_zone_ptr = if tzname_var != 0 {
                            read_guest_u64(uc, tzname_var)
                        } else {
                            0
                        };
                        let mut tm = [0u8; 56];
                        tm[0..4].copy_from_slice(&sec.to_le_bytes());
                        tm[4..8].copy_from_slice(&min.to_le_bytes());
                        tm[8..12].copy_from_slice(&hour.to_le_bytes());
                        tm[12..16].copy_from_slice(&tm_mday.to_le_bytes());
                        tm[16..20].copy_from_slice(&tm_mon.to_le_bytes());
                        tm[20..24].copy_from_slice(&tm_year.to_le_bytes());
                        tm[24..28].copy_from_slice(&wday.to_le_bytes());
                        tm[28..32].copy_from_slice(&yday.to_le_bytes());
                        tm[48..56].copy_from_slice(&utc_zone_ptr.to_le_bytes());
                        if uc.mem_write(x1, &tm).is_err() {
                            if errno_addr != 0 {
                                let _ = uc.mem_write(errno_addr, &14i32.to_le_bytes());
                                // EFAULT
                            }
                            0
                        } else {
                            x1
                        }
                    }
                }
            }
        }
        HleBuiltin::Sleep => {
            let delta_ns = u64::from(x0 as u32).saturating_mul(1_000_000_000);
            if yield_sleep_if_worker(uc, get_state, delta_ns) {
                return HleExecResult::EarlyReturn;
            }
            0
        }
        HleBuiltin::Usleep => {
            let delta_ns = u64::from(x0 as u32).saturating_mul(1_000);
            if yield_sleep_if_worker(uc, get_state, delta_ns) {
                return HleExecResult::EarlyReturn;
            }
            0
        }
        HleBuiltin::Nanosleep => {
            // int nanosleep(const struct timespec *req, struct timespec *rem)
            let errno_addr = get_state(uc.get_data_mut()).0.errno_addr;
            let mut ts = [0u8; 16];
            if x0 == 0 || uc.mem_read(x0, &mut ts).is_err() {
                c_errno_ret(uc, errno_addr, -14)
            } else {
                let sec = i64::from_le_bytes(ts[0..8].try_into().unwrap_or([0; 8]));
                let nsec = i64::from_le_bytes(ts[8..16].try_into().unwrap_or([0; 8]));
                if sec < 0 || !(0..1_000_000_000).contains(&nsec) {
                    c_errno_ret(uc, errno_addr, -22)
                } else {
                    let delta_ns = (sec as u64)
                        .saturating_mul(1_000_000_000)
                        .saturating_add(nsec as u64);
                    if x1 != 0 && x1 != x0 {
                        let _ = uc.mem_write(x1, &[0u8; 16]);
                    }
                    if yield_sleep_if_worker(uc, get_state, delta_ns) {
                        return HleExecResult::EarlyReturn;
                    }
                    0
                }
            }
        }
        HleBuiltin::Syscall => {
            // long syscall(long number, ...)
            match x0 {
                101 => {
                    // SYS_nanosleep(req=x1, rem=x2)
                    let errno_addr = get_state(uc.get_data_mut()).0.errno_addr;
                    let mut ts = [0u8; 16];
                    if x1 == 0 || uc.mem_read(x1, &mut ts).is_err() {
                        c_errno_ret(uc, errno_addr, -14)
                    } else {
                        let sec = i64::from_le_bytes(ts[0..8].try_into().unwrap_or([0; 8]));
                        let nsec = i64::from_le_bytes(ts[8..16].try_into().unwrap_or([0; 8]));
                        if sec < 0 || !(0..1_000_000_000).contains(&nsec) {
                            c_errno_ret(uc, errno_addr, -22)
                        } else {
                            let delta_ns = (sec as u64)
                                .saturating_mul(1_000_000_000)
                                .saturating_add(nsec as u64);
                            get_state(uc.get_data_mut()).2.advance_clock_nanos(delta_ns);
                            if x2 != 0 && x2 != x1 {
                                let _ = uc.mem_write(x2, &[0u8; 16]);
                            }
                            0
                        }
                    }
                }
                113 => {
                    // SYS_clock_gettime(clk_id=x1, tp=x2)
                    let clk_id = x1 as i32;
                    let (errno_addr, clk_valid) = {
                        let (tramp, _, vfs) = get_state(uc.get_data_mut());
                        (tramp.errno_addr, vfs.clock_resolution_ns(clk_id))
                    };
                    match clk_valid {
                        Err(e) => c_errno_ret(uc, errno_addr, e),
                        Ok(_) if x2 == 0 => c_errno_ret(uc, errno_addr, -14),
                        Ok(_) => {
                            let ns_res = get_state(uc.get_data_mut())
                                .2
                                .current_clock_ns_for_id(clk_id);
                            match ns_res {
                                Ok(ns) => {
                                    let sec = (ns / 1_000_000_000) as i64;
                                    let nsec = (ns % 1_000_000_000) as i64;
                                    let mut buf = [0u8; 16];
                                    buf[0..8].copy_from_slice(&sec.to_le_bytes());
                                    buf[8..16].copy_from_slice(&nsec.to_le_bytes());
                                    if uc.mem_write(x2, &buf).is_err() {
                                        c_errno_ret(uc, errno_addr, -14)
                                    } else {
                                        get_state(uc.get_data_mut()).0.push_hle_event(
                                            crate::tracer::HleOpEvent {
                                                kind: crate::tracer::ExtKind::HleSource,
                                                subop_or_byte: 6, // clock_gettime
                                                aux_subop: 0,
                                                dst: x2,
                                                src: ns / 1_000_000_000,
                                                len: 16,
                                                caller_pc,
                                            },
                                        );
                                        0
                                    }
                                }
                                Err(e) => c_errno_ret(uc, errno_addr, e),
                            }
                        }
                    }
                }
                114 => {
                    // SYS_clock_getres(clk_id=x1, res=x2)
                    let clk_id = x1 as i32;
                    let (errno_addr, res_ns) = {
                        let (tramp, _, vfs) = get_state(uc.get_data_mut());
                        (tramp.errno_addr, vfs.clock_resolution_ns(clk_id))
                    };
                    match res_ns {
                        Ok(ns) => {
                            if x2 != 0 {
                                let mut buf = [0u8; 16];
                                buf[0..8].copy_from_slice(&0i64.to_le_bytes());
                                buf[8..16].copy_from_slice(&(ns as i64).to_le_bytes());
                                if uc.mem_write(x2, &buf).is_err() {
                                    c_errno_ret(uc, errno_addr, -14)
                                } else {
                                    0
                                }
                            } else {
                                0
                            }
                        }
                        Err(e) => c_errno_ret(uc, errno_addr, e),
                    }
                }
                115 => {
                    // SYS_clock_nanosleep(clk_id=x1, flags=x2, req=x3, rem=x4)
                    let clk_id = x1 as i32;
                    let flags = x2 as u32;
                    let (errno_addr, clk_check) = {
                        let (table, _, vfs) = get_state(uc.get_data_mut());
                        (table.errno_addr, vfs.validate_clock_nanosleep_id(clk_id))
                    };
                    if let Err(e) = clk_check {
                        c_errno_ret(uc, errno_addr, e)
                    } else {
                        let mut ts = [0u8; 16];
                        if x3 == 0 || uc.mem_read(x3, &mut ts).is_err() {
                            c_errno_ret(uc, errno_addr, -14)
                        } else {
                            let sec = i64::from_le_bytes(ts[0..8].try_into().unwrap_or([0; 8]));
                            let nsec = i64::from_le_bytes(ts[8..16].try_into().unwrap_or([0; 8]));
                            if sec < 0 || !(0..1_000_000_000).contains(&nsec) {
                                c_errno_ret(uc, errno_addr, -22)
                            } else {
                                let req_ns = (sec as u64)
                                    .saturating_mul(1_000_000_000)
                                    .saturating_add(nsec as u64);
                                let abs_time = (flags & 1) != 0;
                                let res = get_state(uc.get_data_mut())
                                    .2
                                    .clock_nanosleep(clk_id, abs_time, req_ns);
                                match res {
                                    Err(e) => c_errno_ret(uc, errno_addr, e),
                                    Ok(()) => {
                                        if !abs_time && x4 != 0 && x4 != x3 {
                                            let _ = uc.mem_write(x4, &[0u8; 16]);
                                        }
                                        0
                                    }
                                }
                            }
                        }
                    }
                }
                169 => {
                    // SYS_gettimeofday(tv=x1, tz=x2)
                    let (errno_addr, ns) = {
                        let (tramp, _, vfs) = get_state(uc.get_data_mut());
                        (
                            tramp.errno_addr,
                            vfs.current_clock_ns_for_id(0).unwrap_or(vfs.mono_clock_ns),
                        )
                    };
                    let mut fault = false;
                    if x1 != 0 {
                        let sec = (ns / 1_000_000_000) as i64;
                        let usec = ((ns % 1_000_000_000) / 1_000) as i64;
                        let mut buf = [0u8; 16];
                        buf[0..8].copy_from_slice(&sec.to_le_bytes());
                        buf[8..16].copy_from_slice(&usec.to_le_bytes());
                        if uc.mem_write(x1, &buf).is_err() {
                            fault = true;
                        }
                    }
                    if !fault && x2 != 0 && uc.mem_write(x2, &[0u8; 8]).is_err() {
                        fault = true;
                    }
                    if fault {
                        c_errno_ret(uc, errno_addr, -14)
                    } else {
                        if x1 != 0 {
                            get_state(uc.get_data_mut()).0.push_hle_event(
                                crate::tracer::HleOpEvent {
                                    kind: crate::tracer::ExtKind::HleSource,
                                    subop_or_byte: 5, // gettimeofday
                                    aux_subop: 0,
                                    dst: x1,
                                    src: ns / 1_000_000_000,
                                    len: 16,
                                    caller_pc,
                                },
                            );
                        }
                        0
                    }
                }
                48 | 439 => {
                    // SYS_faccessat(dirfd=x1, pathname=x2, mode=x3) / SYS_faccessat2(..., flags=x4)
                    let dirfd = x1 as i32;
                    let mode = x3 as u32;
                    let flags = if x0 == 439 { x4 as u32 } else { 0 };
                    let mut probe = [0u8; 1];
                    let valid_ptr = x2 != 0 && uc.mem_read(x2, &mut probe).is_ok();
                    let raw_path = if valid_ptr {
                        read_guest_cstr(uc, x2, 1024)
                    } else {
                        String::new()
                    };
                    let (errno_addr, res) = {
                        let (table, mem, vfs) = get_state(uc.get_data_mut());
                        let r = if !valid_ptr {
                            -14
                        } else {
                            vfs.faccessat(dirfd, &raw_path, mode, flags, mem)
                        };
                        (table.errno_addr, r)
                    };
                    c_errno_ret(uc, errno_addr, res)
                }
                172 => {
                    let (_, _, vfs) = get_state(uc.get_data_mut());
                    vfs.pid as u64
                }
                173 => {
                    let (_, _, vfs) = get_state(uc.get_data_mut());
                    vfs.ppid as u64
                }
                178 => {
                    let (_, _, vfs) = get_state(uc.get_data_mut());
                    vfs.tid as u64
                }
                179 => {
                    // SYS_sysinfo(info=x1)
                    let errno_addr = get_state(uc.get_data_mut()).0.errno_addr;
                    if x1 == 0 {
                        c_errno_ret(uc, errno_addr, -14)
                    } else {
                        let info_buf = {
                            let (_, _, vfs) = get_state(uc.get_data_mut());
                            crate::os::syscall::build_linux_sysinfo(vfs)
                        };
                        if uc.mem_write(x1, &info_buf).is_err() {
                            c_errno_ret(uc, errno_addr, -14)
                        } else {
                            0
                        }
                    }
                }
                278 => {
                    // SYS_getrandom(buf, buflen, flags)
                    let len = (x2 as usize).min(1024 * 1024);
                    let mut buf = vec![0u8; len];
                    {
                        let (tramp, _, vfs) = get_state(uc.get_data_mut());
                        vfs.fill_random(&mut buf);
                        if x1 != 0 && !buf.is_empty() {
                            let mut f8 = [0u8; 8];
                            let n = buf.len().min(8);
                            f8[..n].copy_from_slice(&buf[..n]);
                            tramp.push_hle_event(crate::tracer::HleOpEvent {
                                kind: crate::tracer::ExtKind::HleSource,
                                subop_or_byte: 4, // getrandom
                                aux_subop: 0,
                                dst: x1,
                                src: u64::from_le_bytes(f8),
                                len: buf.len() as u64,
                                caller_pc,
                            });
                        }
                    }
                    if x1 != 0 && !buf.is_empty() {
                        let _ = uc.mem_write(x1, &buf);
                    }
                    len as u64
                }
                _ => 0,
            }
        }
        HleBuiltin::StackChkFail => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            vfs.breadcrumbs().push("[HLE WARN] __stack_chk_fail");
            tracing::warn!(target: "runidbg::hle", "触发 __stack_chk_fail (已拦截并安全返回)");
            0
        }
        HleBuiltin::Abort => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            vfs.breadcrumbs().push("[HLE FATAL] abort()");
            vfs.stop_requested = true;
            tracing::error!(target: "runidbg::hle", "Guest 调用 abort()，终止仿真");
            let _ = CpuBackend::stop(uc);
            0
        }
        HleBuiltin::Exit => {
            get_state(uc.get_data_mut()).2.stop_requested = true;
            let _ = CpuBackend::stop(uc);
            x0
        }
        HleBuiltin::MathUnaryF64(op) => {
            let v = f64::from_bits(uc.reg_read(RegisterARM64::D0).unwrap_or(0));
            let res = match op {
                "sin" => v.sin(),
                "cos" => v.cos(),
                "tan" => v.tan(),
                "asin" => v.asin(),
                "acos" => v.acos(),
                "atan" => v.atan(),
                "sinh" => v.sinh(),
                "cosh" => v.cosh(),
                "tanh" => v.tanh(),
                "exp" => v.exp(),
                "exp2" => v.exp2(),
                "log" => v.ln(),
                "log2" => v.log2(),
                "log10" => v.log10(),
                "sqrt" => v.sqrt(),
                "floor" => v.floor(),
                "ceil" => v.ceil(),
                "round" => v.round(),
                "fabs" => v.abs(),
                _ => 0.0,
            };
            let _ = uc.reg_write(RegisterARM64::D0, res.to_bits());
            0
        }
        HleBuiltin::MathBinaryF64(op) => {
            let a = f64::from_bits(uc.reg_read(RegisterARM64::D0).unwrap_or(0));
            let b = f64::from_bits(uc.reg_read(RegisterARM64::D1).unwrap_or(0));
            let res = match op {
                "pow" => a.powf(b),
                "fmod" => a % b,
                "atan2" => a.atan2(b),
                "hypot" => a.hypot(b),
                _ => 0.0,
            };
            let _ = uc.reg_write(RegisterARM64::D0, res.to_bits());
            0
        }
        HleBuiltin::Socket => {
            let (errno_addr, r) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                let fd = vfs.alloc_raw_fd();
                let r = vfs.net.create_socket(fd, x0 as i32, x1 as i32, x2 as i32);
                (table.errno_addr, r)
            };
            c_errno_ret(uc, errno_addr, r)
        }
        HleBuiltin::Bind => {
            let errno_addr = get_state(uc.get_data_mut()).0.errno_addr;
            let mut sa = vec![0u8; (x2 as usize).min(128)];
            if x1 == 0 || uc.mem_read(x1, &mut sa).is_err() {
                c_errno_ret(uc, errno_addr, crate::os::net::EINVAL)
            } else if let Some(addr) = crate::os::net::parse_sockaddr(&sa) {
                let r = get_state(uc.get_data_mut()).2.net.bind(x0 as i32, addr);
                c_errno_ret(uc, errno_addr, r)
            } else {
                c_errno_ret(uc, errno_addr, crate::os::net::EINVAL)
            }
        }
        HleBuiltin::Listen => {
            let (errno_addr, r) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                (table.errno_addr, vfs.net.listen(x0 as i32))
            };
            c_errno_ret(uc, errno_addr, r)
        }
        HleBuiltin::Accept => {
            let (errno_addr, new_fd, res) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                let nfd = vfs.alloc_raw_fd();
                let r = vfs.net.accept(x0 as i32, nfd, x3 as i32);
                (table.errno_addr, nfd, r)
            };
            match res {
                Ok(peer) => {
                    if x1 != 0 {
                        let bytes = crate::os::net::serialize_sockaddr(peer);
                        let cap = if x2 != 0 {
                            let mut lb = [0u8; 4];
                            if uc.mem_read(x2, &mut lb).is_ok() {
                                (u32::from_le_bytes(lb) as usize).min(bytes.len())
                            } else {
                                bytes.len()
                            }
                        } else {
                            bytes.len()
                        };
                        let _ = uc.mem_write(x1, &bytes[..cap]);
                        if x2 != 0 {
                            let _ = uc.mem_write(x2, &(bytes.len() as u32).to_le_bytes());
                        }
                    }
                    new_fd as u64
                }
                Err(e) => c_errno_ret(uc, errno_addr, e),
            }
        }
        HleBuiltin::Connect => {
            let errno_addr = get_state(uc.get_data_mut()).0.errno_addr;
            let mut sa = vec![0u8; (x2 as usize).min(128)];
            if x1 == 0 || uc.mem_read(x1, &mut sa).is_err() {
                c_errno_ret(uc, errno_addr, crate::os::net::EINVAL)
            } else if let Some(addr) = crate::os::net::parse_sockaddr(&sa) {
                let r = get_state(uc.get_data_mut()).2.net.connect(x0 as i32, addr);
                c_errno_ret(uc, errno_addr, r)
            } else {
                c_errno_ret(uc, errno_addr, crate::os::net::EINVAL)
            }
        }
        HleBuiltin::Send => {
            let errno_addr = get_state(uc.get_data_mut()).0.errno_addr;
            let len = (x2 as usize).min(1024 * 1024);
            let mut data = vec![0u8; len];
            if len > 0 && (x1 == 0 || uc.mem_read(x1, &mut data).is_err()) {
                c_errno_ret(uc, errno_addr, crate::os::net::EINVAL)
            } else {
                let r = get_state(uc.get_data_mut())
                    .2
                    .net
                    .send(x0 as i32, &data, None);
                c_errno_ret(uc, errno_addr, r)
            }
        }
        HleBuiltin::Sendto => {
            let errno_addr = get_state(uc.get_data_mut()).0.errno_addr;
            let len = (x2 as usize).min(1024 * 1024);
            let mut data = vec![0u8; len];
            if len > 0 && (x1 == 0 || uc.mem_read(x1, &mut data).is_err()) {
                c_errno_ret(uc, errno_addr, crate::os::net::EINVAL)
            } else {
                let dest = if x4 != 0 && x5 >= 8 {
                    let mut sa = vec![0u8; (x5 as usize).min(128)];
                    if uc.mem_read(x4, &mut sa).is_ok() {
                        crate::os::net::parse_sockaddr(&sa)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let r = get_state(uc.get_data_mut())
                    .2
                    .net
                    .send(x0 as i32, &data, dest);
                c_errno_ret(uc, errno_addr, r)
            }
        }
        HleBuiltin::Recv => {
            let len = (x2 as usize).min(1024 * 1024);
            let (errno_addr, res) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                (table.errno_addr, vfs.net.recv(x0 as i32, len))
            };
            match res {
                Ok((data, _)) => {
                    if !data.is_empty() && (x1 == 0 || uc.mem_write(x1, &data).is_err()) {
                        c_errno_ret(uc, errno_addr, crate::os::net::EINVAL)
                    } else {
                        data.len() as u64
                    }
                }
                Err(e) => c_errno_ret(uc, errno_addr, e),
            }
        }
        HleBuiltin::Recvfrom => {
            let len = (x2 as usize).min(1024 * 1024);
            let (errno_addr, res) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                (table.errno_addr, vfs.net.recv(x0 as i32, len))
            };
            match res {
                Ok((data, peer)) => {
                    if !data.is_empty() && (x1 == 0 || uc.mem_write(x1, &data).is_err()) {
                        c_errno_ret(uc, errno_addr, crate::os::net::EINVAL)
                    } else {
                        if let Some(p) = peer {
                            if x4 != 0 {
                                let bytes = crate::os::net::serialize_sockaddr(p);
                                let cap = if x5 != 0 {
                                    let mut lb = [0u8; 4];
                                    if uc.mem_read(x5, &mut lb).is_ok() {
                                        (u32::from_le_bytes(lb) as usize).min(bytes.len())
                                    } else {
                                        bytes.len()
                                    }
                                } else {
                                    bytes.len()
                                };
                                let _ = uc.mem_write(x4, &bytes[..cap]);
                                if x5 != 0 {
                                    let _ = uc.mem_write(x5, &(bytes.len() as u32).to_le_bytes());
                                }
                            }
                        }
                        data.len() as u64
                    }
                }
                Err(e) => c_errno_ret(uc, errno_addr, e),
            }
        }
        HleBuiltin::Shutdown => {
            let (errno_addr, r) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                (table.errno_addr, vfs.net.shutdown(x0 as i32, x1 as i32))
            };
            c_errno_ret(uc, errno_addr, r)
        }
        HleBuiltin::Setsockopt => {
            let val = if x3 != 0 && x4 >= 4 {
                let mut buf = [0u8; 4];
                if uc.mem_read(x3, &mut buf).is_ok() {
                    i32::from_le_bytes(buf)
                } else {
                    0
                }
            } else {
                0
            };
            let (errno_addr, r) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                (
                    table.errno_addr,
                    vfs.net.setsockopt(x0 as i32, x1 as i32, x2 as i32, val),
                )
            };
            c_errno_ret(uc, errno_addr, r)
        }
        HleBuiltin::Getsockopt => {
            let (errno_addr, res) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                (
                    table.errno_addr,
                    vfs.net.getsockopt(x0 as i32, x1 as i32, x2 as i32),
                )
            };
            match res {
                Ok(val) => {
                    if x3 != 0 {
                        let _ = uc.mem_write(x3, &val.to_le_bytes());
                    }
                    if x4 != 0 {
                        let _ = uc.mem_write(x4, &4u32.to_le_bytes());
                    }
                    0
                }
                Err(e) => c_errno_ret(uc, errno_addr, e),
            }
        }
        HleBuiltin::Getsockname | HleBuiltin::Getpeername => {
            let (errno_addr, addr_opt) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                let addr = if matches!(builtin, HleBuiltin::Getsockname) {
                    vfs.net.local_addr(x0 as i32)
                } else {
                    vfs.net.peer_addr(x0 as i32)
                };
                (table.errno_addr, addr)
            };
            if let Some(addr) = addr_opt {
                let bytes = crate::os::net::serialize_sockaddr(addr);
                if x1 != 0 {
                    let cap = if x2 != 0 {
                        let mut lb = [0u8; 4];
                        if uc.mem_read(x2, &mut lb).is_ok() {
                            (u32::from_le_bytes(lb) as usize).min(bytes.len())
                        } else {
                            bytes.len()
                        }
                    } else {
                        bytes.len()
                    };
                    let _ = uc.mem_write(x1, &bytes[..cap]);
                }
                if x2 != 0 {
                    let _ = uc.mem_write(x2, &(bytes.len() as u32).to_le_bytes());
                }
                0
            } else {
                let err = if matches!(builtin, HleBuiltin::Getsockname) {
                    crate::os::vfs::EBADF
                } else {
                    crate::os::net::ENOTCONN
                };
                c_errno_ret(uc, errno_addr, err)
            }
        }
        HleBuiltin::Poll => {
            let nfds = (x1 as usize).min(1024);
            let timeout_ms = x2 as i32;
            let mut items = Vec::with_capacity(nfds);
            for i in 0..nfds {
                let mut pfd = [0u8; 8];
                if uc.mem_read(x0 + (i as u64) * 8, &mut pfd).is_ok() {
                    items.push((
                        i32::from_le_bytes(pfd[0..4].try_into().unwrap()),
                        u16::from_le_bytes(pfd[4..6].try_into().unwrap()),
                    ));
                }
            }
            let revents = get_state(uc.get_data_mut())
                .2
                .net
                .poll_fds(&items, timeout_ms);
            let mut count = 0u64;
            for (i, &rev) in revents.iter().enumerate() {
                if rev != 0 {
                    count += 1;
                }
                let _ = uc.mem_write(x0 + (i as u64) * 8 + 6, &rev.to_le_bytes());
            }
            count
        }
        HleBuiltin::EpollCreate1 => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            let fd = vfs.alloc_raw_fd();
            vfs.net.create_epoll(fd) as u64
        }
        HleBuiltin::EpollCtl => {
            let (ev, dt) = if x3 != 0 {
                let mut buf = [0u8; 16];
                if uc.mem_read(x3, &mut buf).is_ok() {
                    (
                        u32::from_le_bytes(buf[0..4].try_into().unwrap()),
                        u64::from_le_bytes(buf[8..16].try_into().unwrap()),
                    )
                } else {
                    (0, 0)
                }
            } else {
                (0, 0)
            };
            let (errno_addr, r) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                (
                    table.errno_addr,
                    vfs.net.epoll_ctl(x0 as i32, x1 as i32, x2 as i32, ev, dt),
                )
            };
            c_errno_ret(uc, errno_addr, r)
        }
        HleBuiltin::EpollWait => {
            let max_ev = (x2 as i32).max(0) as usize;
            let timeout_ms = x3 as i32;
            let (errno_addr, res) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                (
                    table.errno_addr,
                    vfs.net.epoll_wait(x0 as i32, max_ev, timeout_ms),
                )
            };
            match res {
                Ok(ready) => {
                    for (i, (ev, dt)) in ready.iter().enumerate() {
                        let mut buf = [0u8; 16];
                        buf[0..4].copy_from_slice(&ev.to_le_bytes());
                        buf[8..16].copy_from_slice(&dt.to_le_bytes());
                        let _ = uc.mem_write(x1 + (i as u64) * 16, &buf);
                    }
                    ready.len() as u64
                }
                Err(e) => c_errno_ret(uc, errno_addr, e),
            }
        }
        HleBuiltin::Eventfd => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            let fd = vfs.alloc_raw_fd();
            vfs.net.create_eventfd(fd, x0, x1 as u32) as u64
        }
        HleBuiltin::Pipe => {
            let (rfd, wfd, ret) = {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                let rfd = vfs.alloc_raw_fd();
                let wfd = vfs.alloc_raw_fd();
                let ret = vfs.net.create_pipe(rfd, wfd, x1 as u32);
                (rfd, wfd, ret)
            };
            if ret == 0 && x0 != 0 {
                let mut pair = [0u8; 8];
                pair[0..4].copy_from_slice(&rfd.to_le_bytes());
                pair[4..8].copy_from_slice(&wfd.to_le_bytes());
                let _ = uc.mem_write(x0, &pair);
            }
            if ret < 0 {
                (-1i64) as u64
            } else {
                0
            }
        }
        HleBuiltin::Getaddrinfo => {
            let node = if x0 != 0 {
                read_guest_cstr(uc, x0, 256)
            } else {
                "127.0.0.1".to_string()
            };
            let service = if x1 != 0 {
                read_guest_cstr(uc, x1, 64)
            } else {
                String::new()
            };
            let port: u16 = service.parse().unwrap_or(match service.as_str() {
                "http" => 80,
                "https" => 443,
                _ => 0,
            });
            let (hint_family, hint_socktype, hint_protocol) = if x2 != 0 {
                let mut h = [0u8; 16];
                if uc.mem_read(x2, &mut h).is_ok() {
                    (
                        i32::from_le_bytes(h[4..8].try_into().unwrap()),
                        i32::from_le_bytes(h[8..12].try_into().unwrap()),
                        i32::from_le_bytes(h[12..16].try_into().unwrap()),
                    )
                } else {
                    (0, 0, 0)
                }
            } else {
                (0, 0, 0)
            };
            let resolved = get_state(uc.get_data_mut()).2.net.resolve_host(&node, port);
            match resolved {
                Ok(addrs) if !addrs.is_empty() => {
                    let socktype = if hint_socktype != 0 {
                        hint_socktype
                    } else {
                        crate::os::net::SOCK_STREAM
                    };
                    let mapped: Vec<std::net::SocketAddr> = addrs
                        .into_iter()
                        .map(|addr| {
                            if hint_family == crate::os::net::AF_INET6 {
                                match addr {
                                    std::net::SocketAddr::V4(v4) => {
                                        let ip6 = if v4.ip().is_loopback() {
                                            std::net::Ipv6Addr::LOCALHOST
                                        } else {
                                            v4.ip().to_ipv6_mapped()
                                        };
                                        std::net::SocketAddr::new(
                                            std::net::IpAddr::V6(ip6),
                                            v4.port(),
                                        )
                                    }
                                    v6 => v6,
                                }
                            } else {
                                addr
                            }
                        })
                        .collect();
                    let mut next_ptr: u64 = 0;
                    let mut alloc_ok = true;
                    for addr in mapped.into_iter().rev() {
                        let sa_bytes = crate::os::net::serialize_sockaddr(addr);
                        let family: i32 = match addr {
                            std::net::SocketAddr::V4(_) => crate::os::net::AF_INET,
                            std::net::SocketAddr::V6(_) => crate::os::net::AF_INET6,
                        };
                        let (ai_ptr, sa_ptr) = {
                            let (_, mem, _) = get_state(uc.get_data_mut());
                            let ai = mem.alloc_heap(48).unwrap_or(0);
                            let sa = mem.alloc_heap(sa_bytes.len() as u64).unwrap_or(0);
                            (ai, sa)
                        };
                        if ai_ptr == 0 || sa_ptr == 0 {
                            alloc_ok = false;
                            break;
                        }
                        let _ = uc.mem_write(sa_ptr, &sa_bytes);
                        let mut ai = [0u8; 48];
                        ai[4..8].copy_from_slice(&family.to_le_bytes());
                        ai[8..12].copy_from_slice(&socktype.to_le_bytes());
                        ai[12..16].copy_from_slice(&hint_protocol.to_le_bytes());
                        ai[16..20].copy_from_slice(&(sa_bytes.len() as u32).to_le_bytes());
                        ai[32..40].copy_from_slice(&sa_ptr.to_le_bytes());
                        ai[40..48].copy_from_slice(&next_ptr.to_le_bytes());
                        let _ = uc.mem_write(ai_ptr, &ai);
                        next_ptr = ai_ptr;
                    }
                    if alloc_ok && next_ptr != 0 && x3 != 0 {
                        let _ = uc.mem_write(x3, &next_ptr.to_le_bytes());
                        0
                    } else {
                        6 // EAI_MEMORY
                    }
                }
                _ => 8, // EAI_NONAME
            }
        }
        HleBuiltin::Freeaddrinfo => {
            let mut cur = x0;
            while cur != 0 {
                let sa_ptr = read_guest_u64(uc, cur + 32);
                let next_ptr = read_guest_u64(uc, cur + 40);
                let (_, mem, _) = get_state(uc.get_data_mut());
                if sa_ptr != 0 {
                    mem.free_heap(sa_ptr);
                }
                mem.free_heap(cur);
                cur = next_ptr;
            }
            0
        }
        HleBuiltin::Fcntl => {
            let fd = x0 as i32;
            let cmd = x1 as i32;
            let arg = x2 as u32;
            let (_, _, vfs) = get_state(uc.get_data_mut());
            match cmd {
                3 => {
                    if vfs.net.is_nonblocking(fd) {
                        crate::os::net::O_NONBLOCK as u64
                    } else {
                        0
                    }
                }
                4 => {
                    if vfs.net.contains_fd(fd) {
                        vfs.net
                            .set_nonblocking(fd, (arg & crate::os::net::O_NONBLOCK) != 0);
                    }
                    0
                }
                5 | 36 => {
                    if x2 != 0 {
                        let _ = uc.mem_write(x2, &2i16.to_le_bytes());
                    }
                    0
                }
                _ => 0,
            }
        }
        HleBuiltin::Ioctl => {
            let fd = x0 as i32;
            let req = x1;
            let argp = x2;
            if req == crate::os::net::FIONBIO {
                let mut val_buf = [0u8; 4];
                if argp != 0 && uc.mem_read(argp, &mut val_buf).is_ok() {
                    let nb = u32::from_le_bytes(val_buf) != 0;
                    let (_, _, vfs) = get_state(uc.get_data_mut());
                    let _ = vfs.net.set_nonblocking(fd, nb);
                }
            }
            0
        }
        HleBuiltin::InetPton => {
            let af = x0 as i32;
            let src = read_guest_cstr(uc, x1, 64);
            match af {
                crate::os::net::AF_INET => {
                    if let Ok(ip) = src.parse::<std::net::Ipv4Addr>() {
                        let _ = uc.mem_write(x2, &ip.octets());
                        1
                    } else {
                        0
                    }
                }
                crate::os::net::AF_INET6 => {
                    if let Ok(ip) = src.parse::<std::net::Ipv6Addr>() {
                        let _ = uc.mem_write(x2, &ip.octets());
                        1
                    } else {
                        0
                    }
                }
                _ => (-1i64) as u64,
            }
        }
        HleBuiltin::InetNtop => {
            let af = x0 as i32;
            let size = x3 as usize;
            let formatted = match af {
                crate::os::net::AF_INET => {
                    let mut oct = [0u8; 4];
                    if uc.mem_read(x1, &mut oct).is_ok() {
                        Some(std::net::Ipv4Addr::from(oct).to_string())
                    } else {
                        None
                    }
                }
                crate::os::net::AF_INET6 => {
                    let mut oct = [0u8; 16];
                    if uc.mem_read(x1, &mut oct).is_ok() {
                        Some(std::net::Ipv6Addr::from(oct).to_string())
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(s) = formatted {
                let mut bytes = s.into_bytes();
                bytes.push(0);
                if bytes.len() <= size && x2 != 0 && uc.mem_write(x2, &bytes).is_ok() {
                    x2
                } else {
                    0
                }
            } else {
                0
            }
        }
        HleBuiltin::Htons => (x0 as u16).to_be() as u64,
        HleBuiltin::Htonl => (x0 as u32).to_be() as u64,
        HleBuiltin::Getifaddrs => {
            // 返回单节点 struct ifaddrs (AArch64 = 56 bytes) 对应虚拟网卡 nic
            let nic = get_state(uc.get_data_mut()).2.net.config.nic.clone();
            let mut name_bytes = nic.name.into_bytes();
            name_bytes.push(0);
            let mut sa = [0u8; 16];
            sa[0..2].copy_from_slice(&(crate::os::net::AF_INET as u16).to_le_bytes());
            sa[4..8].copy_from_slice(&nic.ipv4);
            let mut nm = [0u8; 16];
            nm[0..2].copy_from_slice(&(crate::os::net::AF_INET as u16).to_le_bytes());
            nm[4..8].copy_from_slice(&nic.netmask);

            let (ifa_ptr, name_ptr, sa_ptr, nm_ptr) = {
                let (_, mem, _) = get_state(uc.get_data_mut());
                (
                    mem.alloc_heap(56).unwrap_or(0),
                    mem.alloc_heap(name_bytes.len() as u64).unwrap_or(0),
                    mem.alloc_heap(16).unwrap_or(0),
                    mem.alloc_heap(16).unwrap_or(0),
                )
            };
            if ifa_ptr != 0 && name_ptr != 0 && sa_ptr != 0 && nm_ptr != 0 && x0 != 0 {
                let _ = uc.mem_write(name_ptr, &name_bytes);
                let _ = uc.mem_write(sa_ptr, &sa);
                let _ = uc.mem_write(nm_ptr, &nm);
                let mut ifa = [0u8; 56];
                ifa[8..16].copy_from_slice(&name_ptr.to_le_bytes());
                ifa[16..20].copy_from_slice(&0x1043u32.to_le_bytes()); // IFF_UP|BROADCAST|RUNNING|MULTICAST
                ifa[24..32].copy_from_slice(&sa_ptr.to_le_bytes());
                ifa[32..40].copy_from_slice(&nm_ptr.to_le_bytes());
                let _ = uc.mem_write(ifa_ptr, &ifa);
                let _ = uc.mem_write(x0, &ifa_ptr.to_le_bytes());
                0
            } else {
                (-1i64) as u64
            }
        }
        HleBuiltin::Freeifaddrs => {
            if x0 != 0 {
                let name_ptr = read_guest_u64(uc, x0 + 8);
                let sa_ptr = read_guest_u64(uc, x0 + 24);
                let nm_ptr = read_guest_u64(uc, x0 + 32);
                let (_, mem, _) = get_state(uc.get_data_mut());
                for p in [name_ptr, sa_ptr, nm_ptr, x0] {
                    if p != 0 {
                        mem.free_heap(p);
                    }
                }
            }
            0
        }
        HleBuiltin::Lrand48 => {
            let (table, _, _) = get_state(uc.get_data_mut());
            let val = (table.next_lcg48() >> 17) & 0x7FFF_FFFF;
            table.push_hle_event(crate::tracer::HleOpEvent {
                kind: crate::tracer::ExtKind::HleSource,
                subop_or_byte: 2, // lrand48
                aux_subop: 0,
                dst: 0,
                src: val,
                len: 4,
                caller_pc,
            });
            val
        }
        HleBuiltin::Mrand48 => {
            let (table, _, _) = get_state(uc.get_data_mut());
            ((table.next_lcg48() >> 16) as u32 as i32) as i64 as u64
        }
        HleBuiltin::Srand48 => {
            let (table, _, _) = get_state(uc.get_data_mut());
            table.lcg48_state = ((x0 & 0xFFFF_FFFF) << 16) | 0x330E;
            0
        }
        HleBuiltin::Drand48 => {
            let (table, _, _) = get_state(uc.get_data_mut());
            let val = (table.next_lcg48() as f64) / ((1u64 << 48) as f64);
            let bits = val.to_bits();
            let _ = uc.reg_write(RegisterARM64::D0, bits);
            bits
        }
        // ---- 动态链接器运行时 API (dlopen / dlsym / dlclose / dlerror / dladdr / dl_iterate_phdr) ----
        other => return HleExecResult::Unhandled(other),
    };
    HleExecResult::Return(ret)
}
