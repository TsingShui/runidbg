use unicorn_engine::unicorn_const::Prot;
use unicorn_engine::RegisterARM64;

use crate::backend::{BackendWithData, CpuBackend};
use crate::memory::{read_guest_cstr, read_guest_cstr_bytes, MemoryManager};
use crate::os::vfs::VirtualFs;

use super::table::TrampolineTable;

/// 清零 152 字节 Guest `FILE` 结构体并同步写入 Bionic/简化偏移的 `_file` fd 字段（`+0x00` 与 `+0x12`）
pub(super) fn write_bionic_file_struct<B: CpuBackend + ?Sized>(uc: &mut B, fp: u64, fd: i32) {
    let mut buf = [0u8; 152];
    buf[0..4].copy_from_slice(&fd.to_le_bytes());
    buf[0x12..0x14].copy_from_slice(&(fd as i16).to_le_bytes());
    let _ = uc.mem_write(fp, &buf);
}

/// 构造标准 Android Bionic `_ctype_` 257 字节 ASCII 分类表（下标 `0` 对应 `EOF=-1`，下标 `1 + c` 对应字符 `c`）。
///
/// 位掩码严格对齐 AOSP Bionic `<ctype.h>` / `/apex/com.android.runtime/lib64/bionic/libc.so`：
/// `_CTYPE_U=0x01`, `_CTYPE_L=0x02`, `_CTYPE_D=0x04`, `_CTYPE_S=0x08`,
/// `_CTYPE_P=0x10`, `_CTYPE_C=0x20`, `_CTYPE_X=0x40`, `_CTYPE_B=0x80`。
pub(super) fn build_bionic_ctype_table() -> [u8; 257] {
    const U: u8 = 0x01;
    const L: u8 = 0x02;
    const D: u8 = 0x04;
    const S: u8 = 0x08;
    const P: u8 = 0x10;
    const C: u8 = 0x20;
    const X: u8 = 0x40;
    const B: u8 = 0x80;

    let mut table = [0u8; 257];
    // table[0] = 0 (EOF = -1)
    for ch in 0u8..=127u8 {
        table[1 + ch as usize] = match ch {
            0x00..=0x08 | 0x0e..=0x1f | 0x7f => C,
            0x09..=0x0d => C | S,
            0x20 => B | S,
            b'0'..=b'9' => D,
            b'A'..=b'F' => U | X,
            b'G'..=b'Z' => U,
            b'a'..=b'f' => L | X,
            b'g'..=b'z' => L,
            _ => P,
        };
    }
    table
}

/// 解析 C 风格十进制有符号整数前缀（兼容 `atoi` / `atol` / `atoll`）
pub(super) fn parse_c_i64(s: &str) -> i64 {
    let bytes = s.trim_start().as_bytes();
    if bytes.is_empty() {
        return 0;
    }
    let (neg, start) = match bytes[0] {
        b'-' => (true, 1),
        b'+' => (false, 1),
        _ => (false, 0),
    };
    let mut end = start;
    while end < bytes.len() && bytes[end].is_ascii_digit() {
        end += 1;
    }
    if end == start {
        return 0;
    }
    let digits = &s.trim_start()[start..end];
    let val = digits.parse::<i64>().unwrap_or(0);
    if neg {
        val.wrapping_neg()
    } else {
        val
    }
}

/// 精简版 AAPCS64 `sscanf(input, fmt, ...)`（支持 `%d/%i/%u/%ld/%lu/%lld/%llu/%x/%X/%s/%c`）
pub(super) fn run_guest_sscanf<B: CpuBackend + ?Sized>(uc: &mut B, input: &str, fmt: &str) -> i32 {
    run_guest_scanf_core(uc, input, fmt).0
}

pub(super) fn run_guest_scanf_core<B: CpuBackend + ?Sized>(
    uc: &mut B,
    input: &str,
    fmt: &str,
) -> (i32, usize) {
    let mut in_pos = 0usize;
    let in_bytes = input.as_bytes();
    let fmt_bytes = fmt.as_bytes();
    let mut fi = 0usize;
    let mut arg_idx = 2usize; // x2..x7, 然后栈参
    let mut matched = 0i32;

    let read_arg_ptr = |uc: &B, idx: usize| -> u64 {
        const REGS: [RegisterARM64; 8] = [
            RegisterARM64::X0,
            RegisterARM64::X1,
            RegisterARM64::X2,
            RegisterARM64::X3,
            RegisterARM64::X4,
            RegisterARM64::X5,
            RegisterARM64::X6,
            RegisterARM64::X7,
        ];
        if idx < 8 {
            uc.reg_read(REGS[idx]).unwrap_or(0)
        } else {
            let sp = uc.reg_read(RegisterARM64::SP).unwrap_or(0);
            let mut b = [0u8; 8];
            let _ = uc.mem_read(sp + ((idx - 8) as u64) * 8, &mut b);
            u64::from_le_bytes(b)
        }
    };

    while fi < fmt_bytes.len() {
        if fmt_bytes[fi].is_ascii_whitespace() {
            while fi < fmt_bytes.len() && fmt_bytes[fi].is_ascii_whitespace() {
                fi += 1;
            }
            while in_pos < in_bytes.len() && in_bytes[in_pos].is_ascii_whitespace() {
                in_pos += 1;
            }
            continue;
        }
        if fmt_bytes[fi] != b'%' {
            if in_pos < in_bytes.len() && in_bytes[in_pos] == fmt_bytes[fi] {
                in_pos += 1;
                fi += 1;
                continue;
            }
            break;
        }
        fi += 1;
        if fi < fmt_bytes.len() && fmt_bytes[fi] == b'%' {
            if in_pos < in_bytes.len() && in_bytes[in_pos] == b'%' {
                in_pos += 1;
                fi += 1;
                continue;
            }
            break;
        }
        let suppress = if fi < fmt_bytes.len() && fmt_bytes[fi] == b'*' {
            fi += 1;
            true
        } else {
            false
        };
        let mut width: Option<usize> = None;
        while fi < fmt_bytes.len() && fmt_bytes[fi].is_ascii_digit() {
            width = Some(width.unwrap_or(0) * 10 + (fmt_bytes[fi] - b'0') as usize);
            fi += 1;
        }
        let mut is_long = false;
        while fi < fmt_bytes.len() && matches!(fmt_bytes[fi], b'l' | b'h' | b'z') {
            if fmt_bytes[fi] == b'l' || fmt_bytes[fi] == b'z' {
                is_long = true;
            }
            fi += 1;
        }
        if fi >= fmt_bytes.len() {
            break;
        }
        let spec = fmt_bytes[fi];
        fi += 1;

        match spec {
            b'd' | b'i' | b'u' | b'x' | b'X' => {
                while in_pos < in_bytes.len() && in_bytes[in_pos].is_ascii_whitespace() {
                    in_pos += 1;
                }
                let max_end = width
                    .map(|w| in_pos.saturating_add(w).min(in_bytes.len()))
                    .unwrap_or(in_bytes.len());
                let mut neg = false;
                if in_pos < max_end && matches!(in_bytes[in_pos], b'-' | b'+') {
                    neg = in_bytes[in_pos] == b'-';
                    in_pos += 1;
                }
                let mut radix = if matches!(spec, b'x' | b'X') { 16u32 } else { 10u32 };
                if matches!(spec, b'i' | b'x' | b'X')
                    && in_pos + 1 < max_end
                    && in_bytes[in_pos] == b'0'
                    && matches!(in_bytes[in_pos + 1], b'x' | b'X')
                {
                    radix = 16;
                    in_pos += 2;
                }
                let dstart = in_pos;
                while in_pos < max_end && (in_bytes[in_pos] as char).is_digit(radix) {
                    in_pos += 1;
                }
                if in_pos == dstart {
                    break;
                }
                let raw = &input[dstart..in_pos];
                let uval = u64::from_str_radix(raw, radix).unwrap_or(0);
                let val = if neg {
                    (uval as i64).wrapping_neg() as u64
                } else {
                    uval
                };
                if !suppress {
                    let dst = read_arg_ptr(uc, arg_idx);
                    arg_idx += 1;
                    if dst != 0 {
                        if is_long {
                            let _ = uc.mem_write(dst, &val.to_le_bytes());
                        } else {
                            let _ = uc.mem_write(dst, &(val as u32).to_le_bytes());
                        }
                    }
                    matched += 1;
                }
            }
            b's' => {
                while in_pos < in_bytes.len() && in_bytes[in_pos].is_ascii_whitespace() {
                    in_pos += 1;
                }
                let max_end = width
                    .map(|w| in_pos.saturating_add(w).min(in_bytes.len()))
                    .unwrap_or(in_bytes.len());
                let start = in_pos;
                while in_pos < max_end && !in_bytes[in_pos].is_ascii_whitespace() {
                    in_pos += 1;
                }
                if in_pos == start {
                    break;
                }
                if !suppress {
                    let dst = read_arg_ptr(uc, arg_idx);
                    arg_idx += 1;
                    if dst != 0 {
                        let mut out = in_bytes[start..in_pos].to_vec();
                        out.push(0);
                        let _ = uc.mem_write(dst, &out);
                    }
                    matched += 1;
                }
            }
            b'c' => {
                let count = width.unwrap_or(1);
                if in_pos + count > in_bytes.len() {
                    break;
                }
                if !suppress {
                    let dst = read_arg_ptr(uc, arg_idx);
                    arg_idx += 1;
                    if dst != 0 {
                        let _ = uc.mem_write(dst, &in_bytes[in_pos..in_pos + count]);
                    }
                    matched += 1;
                }
                in_pos += count;
            }
            b'[' => {
                // 解析 scanset `%[...]` 或 `%[^...]`（常用于解析 `/proc/self/maps`、`/proc/cpuinfo` 等）
                let negate = if fi < fmt_bytes.len() && fmt_bytes[fi] == b'^' {
                    fi += 1;
                    true
                } else {
                    false
                };
                let mut set = [false; 256];
                let mut first = true;
                while fi < fmt_bytes.len() {
                    let b = fmt_bytes[fi];
                    fi += 1;
                    if b == b']' && !first {
                        break;
                    }
                    first = false;
                    if fi + 1 < fmt_bytes.len() && fmt_bytes[fi] == b'-' && fmt_bytes[fi + 1] != b']'
                    {
                        let end_b = fmt_bytes[fi + 1];
                        fi += 2;
                        for c in b..=end_b {
                            set[c as usize] = true;
                        }
                    } else {
                        set[b as usize] = true;
                    }
                }
                let max_end = width
                    .map(|w| in_pos.saturating_add(w).min(in_bytes.len()))
                    .unwrap_or(in_bytes.len());
                let start = in_pos;
                while in_pos < max_end {
                    let in_set = set[in_bytes[in_pos] as usize];
                    if (negate && in_set) || (!negate && !in_set) {
                        break;
                    }
                    in_pos += 1;
                }
                if in_pos == start {
                    break;
                }
                if !suppress {
                    let dst = read_arg_ptr(uc, arg_idx);
                    arg_idx += 1;
                    if dst != 0 {
                        let mut out = in_bytes[start..in_pos].to_vec();
                        out.push(0);
                        let _ = uc.mem_write(dst, &out);
                    }
                    matched += 1;
                }
            }
            b'f' | b'g' | b'e' => {
                while in_pos < in_bytes.len() && in_bytes[in_pos].is_ascii_whitespace() {
                    in_pos += 1;
                }
                let max_end = width
                    .map(|w| in_pos.saturating_add(w).min(in_bytes.len()))
                    .unwrap_or(in_bytes.len());
                let start = in_pos;
                if in_pos < max_end && matches!(in_bytes[in_pos], b'+' | b'-') {
                    in_pos += 1;
                }
                while in_pos < max_end
                    && (in_bytes[in_pos].is_ascii_digit()
                        || matches!(in_bytes[in_pos], b'.' | b'e' | b'E' | b'+' | b'-'))
                {
                    in_pos += 1;
                }
                if in_pos == start {
                    break;
                }
                let val: f64 = input[start..in_pos].parse().unwrap_or(0.0);
                if !suppress {
                    let dst = read_arg_ptr(uc, arg_idx);
                    arg_idx += 1;
                    if dst != 0 {
                        if is_long {
                            let _ = uc.mem_write(dst, &val.to_le_bytes());
                        } else {
                            let _ = uc.mem_write(dst, &(val as f32).to_le_bytes());
                        }
                    }
                    matched += 1;
                }
            }
            b'n' => {
                if !suppress {
                    let dst = read_arg_ptr(uc, arg_idx);
                    arg_idx += 1;
                    if dst != 0 {
                        let _ = uc.mem_write(dst, &(in_pos as i32).to_le_bytes());
                    }
                }
            }
            _ => break,
        }
    }
    (matched, in_pos)
}

/// 按 AAPCS64 规则解析 `snprintf`/`sprintf` 变参格式化字符串
/// 支持 `%s`、`%d`/`%i`/`%u`、`%x`/`%X`、`%p`、`%c`、`%%` 以及宽度/零填充（如 `%02x`、`%08X`）
pub(super) fn format_guest_printf<B: CpuBackend + ?Sized>(
    uc: &B,
    fmt: &str,
    first_gpr_idx: usize,
) -> String {
    const GPRS: [RegisterARM64; 8] = [
        RegisterARM64::X0,
        RegisterARM64::X1,
        RegisterARM64::X2,
        RegisterARM64::X3,
        RegisterARM64::X4,
        RegisterARM64::X5,
        RegisterARM64::X6,
        RegisterARM64::X7,
    ];
    let sp = uc.reg_read(RegisterARM64::SP).unwrap_or(0);
    let mut gpr = first_gpr_idx;
    let mut stack_off = 0u64;

    format_guest_printf_with_reader(uc, fmt, || {
        if gpr < GPRS.len() {
            let v = uc.reg_read(GPRS[gpr]).unwrap_or(0);
            gpr += 1;
            v
        } else {
            let mut buf = [0u8; 8];
            let v = if uc.mem_read(sp + stack_off, &mut buf).is_ok() {
                u64::from_le_bytes(buf)
            } else {
                0
            };
            stack_off += 8;
            v
        }
    })
}

/// 按 AAPCS64 `va_list` 结构解析 `vsnprintf`/`__vsnprintf_chk`/`vasprintf`
/// AAPCS64 `va_list` (32B): `{ __stack: u64, __gr_top: u64, __vr_top: u64, __gr_offs: i32, __vr_offs: i32 }`
pub(super) fn format_guest_vprintf<B: CpuBackend + ?Sized>(uc: &B, fmt: &str, va_list_ptr: u64) -> String {
    if va_list_ptr == 0 {
        return fmt.to_string();
    }
    let mut raw = [0u8; 32];
    if uc.mem_read(va_list_ptr, &mut raw).is_err() {
        return fmt.to_string();
    }
    let mut stack_ptr = u64::from_le_bytes(raw[0..8].try_into().unwrap());
    let gr_top = u64::from_le_bytes(raw[8..16].try_into().unwrap());
    let mut gr_offs = i32::from_le_bytes(raw[24..28].try_into().unwrap());

    format_guest_printf_with_reader(uc, fmt, || {
        let addr = if gr_offs < 0 {
            let a = (gr_top as i64).wrapping_add(gr_offs as i64) as u64;
            gr_offs = gr_offs.saturating_add(8);
            a
        } else {
            let a = stack_ptr;
            stack_ptr = stack_ptr.wrapping_add(8);
            a
        };
        let mut buf = [0u8; 8];
        if uc.mem_read(addr, &mut buf).is_ok() {
            u64::from_le_bytes(buf)
        } else {
            0
        }
    })
}

pub(super) fn format_guest_printf_with_reader<B: CpuBackend + ?Sized, F>(
    uc: &B,
    fmt: &str,
    mut next_arg: F,
) -> String
where
    F: FnMut() -> u64,
{

    let bytes = fmt.as_bytes();
    let mut out = String::with_capacity(fmt.len() + 32);
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] != b'%' {
            out.push(bytes[i] as char);
            i += 1;
            continue;
        }
        i += 1;
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b'%' {
            out.push('%');
            i += 1;
            continue;
        }

        let mut zero_pad = false;
        let mut width: usize = 0;
        if bytes[i] == b'0' {
            zero_pad = true;
            i += 1;
        }
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            width = width * 10 + (bytes[i] - b'0') as usize;
            i += 1;
        }
        // 跳过精度段（如 %.4s）
        if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        }
        let mut is_long = false;
        while i < bytes.len() && matches!(bytes[i], b'l' | b'h' | b'z') {
            if bytes[i] == b'l' || bytes[i] == b'z' {
                is_long = true;
            }
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }

        let spec = bytes[i] as char;
        i += 1;
        let val = next_arg();
        let formatted = match spec {
            's' => {
                if val == 0 {
                    "(null)".to_string()
                } else {
                    read_guest_cstr(uc, val, 4096)
                }
            }
            'd' | 'i' => {
                if is_long {
                    format!("{}", val as i64)
                } else {
                    format!("{}", val as i32)
                }
            }
            'u' => {
                if is_long {
                    format!("{val}")
                } else {
                    format!("{}", val as u32)
                }
            }
            'x' => {
                if is_long {
                    format!("{val:x}")
                } else {
                    format!("{:x}", val as u32)
                }
            }
            'X' => {
                if is_long {
                    format!("{val:X}")
                } else {
                    format!("{:X}", val as u32)
                }
            }
            'p' => format!("0x{val:x}"),
            'c' => format!("{}", (val as u8) as char),
            _ => format!("%{spec}"),
        };

        if width > formatted.len() {
            let pad_ch = if zero_pad { '0' } else { ' ' };
            for _ in 0..(width - formatted.len()) {
                out.push(pad_ch);
            }
        }
        out.push_str(&formatted);
    }

    out
}

/// 将标准 Linux 负错误码转换为 C 库约定（设置 `*__errno() = -res` 并返回 `-1`）
#[inline]
pub(super) fn c_errno_ret<B: CpuBackend + ?Sized>(uc: &mut B, errno_addr: u64, res: i64) -> u64 {
    if res < 0 {
        let err = (-res) as i32;
        let _ = uc.mem_write(errno_addr, &err.to_le_bytes());
        u64::MAX
    } else {
        res as u64
    }
}

/// 按 Linux AArch64 ABI 填充 128 字节 `struct stat`
#[inline]
pub(super) fn write_aarch64_stat<B: CpuBackend + ?Sized>(
    uc: &mut B,
    stat_buf: u64,
    mode: u32,
    size: u64,
) -> bool {
    let mut st = [0u8; 128];
    st[16..20].copy_from_slice(&mode.to_le_bytes());
    st[48..56].copy_from_slice(&size.to_le_bytes());
    st[56..60].copy_from_slice(&4096i32.to_le_bytes()); // st_blksize
    st[64..72].copy_from_slice(&(size.div_ceil(512) as i64).to_le_bytes()); // st_blocks
    uc.mem_write(stat_buf, &st).is_ok()
}

/// 将 Linux `PROT_READ/WRITE/EXEC` 转换为 Unicorn `Prot`
#[inline]
pub(super) fn linux_prot_to_uc(prot: u64) -> Prot {
    let mut p = Prot::NONE;
    if prot & 0x1 != 0 {
        p |= Prot::READ;
    }
    if prot & 0x2 != 0 {
        p |= Prot::WRITE;
    }
    if prot & 0x4 != 0 {
        p |= Prot::EXEC;
    }
    if p == Prot::NONE {
        Prot::READ | Prot::WRITE
    } else {
        p
    }
}


pub(super) fn yield_sleep_if_worker<B, D, F>(uc: &mut B, get_state: &mut F, delta_ns: u64) -> bool
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut TrampolineTable, &mut MemoryManager, &mut VirtualFs),
{
    let wake_ns_opt = {
        let (table, _, vfs) = get_state(uc.get_data_mut());
        let cur_tid = table.threads.current_tid;
        if table.threads.in_scheduler_loop
            && cur_tid != crate::os::MAIN_THREAD_TID
            && table.threads.has_other_live_threads(cur_tid)
        {
            Some(vfs.clock_nanos().saturating_add(delta_ns))
        } else {
            vfs.advance_clock_nanos(delta_ns);
            None
        }
    };
    if let Some(wake_ns) = wake_ns_opt {
        get_state(uc.get_data_mut()).0.threads.pending_yield =
            Some(crate::os::ThreadYieldRequest::YieldNow {
                resume_ret: 0,
                wake_ns: Some(wake_ns),
                from_syscall: false,
            });
        let _ = CpuBackend::stop(uc);
        return true;
    }
    false
}

pub(super) fn hle_strtok_step<B: CpuBackend + ?Sized>(uc: &mut B, cur: u64, delim_ptr: u64) -> (u64, u64) {
    if cur == 0 {
        return (0, 0);
    }
    let delim = if delim_ptr != 0 {
        read_guest_cstr_bytes(uc, delim_ptr, 1024)
    } else {
        Vec::new()
    };
    let s = read_guest_cstr_bytes(uc, cur, 1024 * 1024);
    let mut start = 0usize;
    while start < s.len() && delim.contains(&s[start]) {
        start += 1;
    }
    if start >= s.len() {
        return (0, 0);
    }
    let mut end = start;
    while end < s.len() && !delim.contains(&s[end]) {
        end += 1;
    }
    let next = if end < s.len() {
        let _ = uc.mem_write(cur + end as u64, &[0u8]);
        cur + (end as u64) + 1
    } else {
        cur + (s.len() as u64)
    };
    (cur + start as u64, next)
}

pub(super) fn stdio_mode_to_flags(mode: &str) -> (u32, bool) {
    let m = mode.trim();
    if m.starts_with('w') {
        (crate::os::vfs::O_CREAT | crate::os::vfs::O_TRUNC, false)
    } else if m.starts_with('a') {
        (crate::os::vfs::O_CREAT, true)
    } else {
        (0, false)
    }
}

pub(super) fn stdio_read_chunk(
    table: &mut TrampolineTable,
    vfs: &mut VirtualFs,
    fp: u64,
    max_len: usize,
) -> Option<Vec<u8>> {
    let st = table.stdio_streams.get_mut(&fp)?;
    if max_len == 0 {
        return Some(Vec::new());
    }
    let mut out = Vec::with_capacity(max_len.min(4096));
    if let Some(b) = st.ungetc_buf.take() {
        out.push(b);
    }
    let rem = max_len.saturating_sub(out.len());
    if rem > 0 {
        match vfs.read(st.fd, rem) {
            Ok(bytes) => {
                if bytes.len() < rem {
                    st.eof = true;
                }
                out.extend_from_slice(&bytes);
            }
            Err(_) => {
                st.err = true;
                return None;
            }
        }
    }
    Some(out)
}

pub(super) fn stdio_seek_back(table: &mut TrampolineTable, vfs: &mut VirtualFs, fp: u64, back_bytes: usize) {
    if back_bytes == 0 {
        return;
    }
    if let Some(st) = table.stdio_streams.get_mut(&fp) {
        let _ = vfs.lseek(st.fd, -(back_bytes as i64), 1);
        st.eof = false;
    }
}

pub(super) fn stdio_read_line(
    table: &mut TrampolineTable,
    vfs: &mut VirtualFs,
    fp: u64,
    max_bytes: usize,
    delim: u8,
) -> Option<Vec<u8>> {
    let chunk = stdio_read_chunk(table, vfs, fp, max_bytes)?;
    if chunk.is_empty() {
        return None;
    }
    if let Some(pos) = chunk.iter().position(|&b| b == delim) {
        let keep = pos + 1;
        let excess = chunk.len() - keep;
        if excess > 0 {
            stdio_seek_back(table, vfs, fp, excess);
        }
        Some(chunk[..keep].to_vec())
    } else {
        Some(chunk)
    }
}

/// ARM64 `setjmp`/`longjmp` 保存的 21 个 callee-saved 寄存器（共 168 字节，兼容 Bionic 256 字节 `jmp_buf`）
pub(super) const JMPBUF_REGS: [RegisterARM64; 21] = [
    RegisterARM64::X19,
    RegisterARM64::X20,
    RegisterARM64::X21,
    RegisterARM64::X22,
    RegisterARM64::X23,
    RegisterARM64::X24,
    RegisterARM64::X25,
    RegisterARM64::X26,
    RegisterARM64::X27,
    RegisterARM64::X28,
    RegisterARM64::X29,
    RegisterARM64::X30,
    RegisterARM64::SP,
    RegisterARM64::D8,
    RegisterARM64::D9,
    RegisterARM64::D10,
    RegisterARM64::D11,
    RegisterARM64::D12,
    RegisterARM64::D13,
    RegisterARM64::D14,
    RegisterARM64::D15,
];
