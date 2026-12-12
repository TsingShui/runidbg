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
                let mut radix = if matches!(spec, b'x' | b'X') {
                    16u32
                } else {
                    10u32
                };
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
                    if fi + 1 < fmt_bytes.len()
                        && fmt_bytes[fi] == b'-'
                        && fmt_bytes[fi + 1] != b']'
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

struct PrintfArgs {
    stack: u64,
    save_areas: Option<[u64; 2]>,
    offsets: [i32; 2],
}

impl PrintfArgs {
    fn registers<B: CpuBackend + ?Sized>(uc: &B, first_gpr_idx: usize) -> Self {
        let gp_avail = 8usize.saturating_sub(first_gpr_idx) as i32;
        Self {
            stack: uc.reg_read(RegisterARM64::SP).unwrap_or(0),
            save_areas: None,
            offsets: [-gp_avail * 8, -8 * 16],
        }
    }

    fn va_list<B: CpuBackend + ?Sized>(uc: &B, address: u64) -> Option<Self> {
        if address == 0 {
            return None;
        }
        let mut bytes = [0u8; 32];
        uc.mem_read(address, &mut bytes).ok()?;
        Some(Self {
            stack: u64::from_le_bytes(bytes[..8].try_into().unwrap()),
            save_areas: Some([
                u64::from_le_bytes(bytes[8..16].try_into().unwrap()),
                u64::from_le_bytes(bytes[16..24].try_into().unwrap()),
            ]),
            offsets: [
                i32::from_le_bytes(bytes[24..28].try_into().unwrap()),
                i32::from_le_bytes(bytes[28..].try_into().unwrap()),
            ],
        })
    }

    fn word<B: CpuBackend + ?Sized>(&mut self, uc: &B, float: bool) -> u64 {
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
        let bank = usize::from(float);
        let offset = self.offsets[bank];
        if offset < 0 {
            let stride = if float { 16 } else { 8 };
            self.offsets[bank] = offset.saturating_add(stride);
            if let Some(tops) = self.save_areas {
                let addr = tops[bank].wrapping_add_signed(i64::from(offset));
                let mut buf = [0u8; 8];
                return if uc.mem_read(addr, &mut buf).is_ok() {
                    u64::from_le_bytes(buf)
                } else {
                    0
                };
            }
            let idx = (8 + offset / stride) as usize;
            return if float {
                uc.reg_read_q(idx as u8).unwrap_or(0) as u64
            } else {
                GPRS.get(idx)
                    .and_then(|&r| uc.reg_read(r).ok())
                    .unwrap_or(0)
            };
        }
        let addr = self.stack;
        self.stack = self.stack.wrapping_add(8);
        let mut buf = [0u8; 8];
        if uc.mem_read(addr, &mut buf).is_ok() {
            u64::from_le_bytes(buf)
        } else {
            0
        }
    }
}

fn printf_count<B: CpuBackend + ?Sized>(
    chars: &mut std::iter::Peekable<std::str::Chars<'_>>,
    uc: &B,
    args: &mut PrintfArgs,
    limit: i32,
) -> i32 {
    if chars.next_if_eq(&'*').is_some() {
        return (args.word(uc, false) as i32).clamp(-limit, limit);
    }
    let mut n = 0i32;
    while let Some(ch) = chars.next_if(char::is_ascii_digit) {
        n = n
            .saturating_mul(10)
            .saturating_add(ch as i32 - '0' as i32)
            .min(limit);
    }
    n
}

fn format_printf_core<B: CpuBackend + ?Sized>(
    uc: &B,
    fmt: &str,
    args: &mut PrintfArgs,
    max_bytes: usize,
) -> String {
    let count_limit = max_bytes.min(i32::MAX as usize) as i32;
    let mut chars = fmt.chars().peekable();
    let mut out = String::with_capacity(fmt.len().saturating_add(32).min(max_bytes));
    while out.len() < max_bytes {
        let Some(ch) = chars.next() else {
            break;
        };
        if ch != '%' || chars.next_if_eq(&'%').is_some() {
            out.push(ch);
            continue;
        }
        let (mut left, mut zero, mut alt, mut plus, mut space) =
            (false, false, false, false, false);
        while let Some(flag) = chars.next_if(|c| "-0#+ ".contains(*c)) {
            match flag {
                '-' => left = true,
                '0' => zero = true,
                '#' => alt = true,
                '+' => plus = true,
                _ => space = true,
            }
        }
        let count = printf_count(&mut chars, uc, args, count_limit);
        left |= count < 0;
        let width = count.unsigned_abs() as usize;
        let precision = chars
            .next_if_eq(&'.')
            .and_then(|_| usize::try_from(printf_count(&mut chars, uc, args, count_limit)).ok());
        let bits = match chars.next_if(|c| "lhzjt".contains(*c)) {
            Some('h') if chars.next_if_eq(&'h').is_some() => 8,
            Some('h') => 16,
            Some('l') => {
                chars.next_if_eq(&'l');
                64
            }
            Some(_) => 64,
            None => 32,
        };
        let Some(spec) = chars.next() else {
            break;
        };
        let positive = if plus {
            "+"
        } else if space {
            " "
        } else {
            ""
        };
        let mut prefix = "";
        let mut leading = 0usize;
        let body = match spec {
            's' => {
                zero = false;
                let ptr = args.word(uc, false);
                let max = precision.unwrap_or(max_bytes).min(max_bytes);
                let mut text = if ptr == 0 {
                    "(null)".to_string()
                } else {
                    read_guest_cstr(uc, ptr, max)
                };
                text.truncate(text.floor_char_boundary(max));
                text
            }
            'd' | 'i' | 'u' | 'x' | 'X' | 'p' | 'o' => {
                let raw = args.word(uc, false);
                let shift = 64 - bits;
                let magnitude = match spec {
                    'd' | 'i' => {
                        let signed = ((raw << shift) as i64) >> shift;
                        prefix = if signed < 0 { "-" } else { positive };
                        signed.unsigned_abs()
                    }
                    'p' => {
                        prefix = "0x";
                        raw
                    }
                    _ => (raw << shift) >> shift,
                };
                let digits = match spec {
                    _ if magnitude == 0 && precision == Some(0) && spec != 'p' => String::new(),
                    'x' | 'p' => format!("{magnitude:x}"),
                    'X' => format!("{magnitude:X}"),
                    'o' => format!("{magnitude:o}"),
                    _ => magnitude.to_string(),
                };
                leading = precision.unwrap_or(0).saturating_sub(digits.len());
                if alt && magnitude != 0 && matches!(spec, 'x' | 'X') {
                    prefix = if spec == 'x' { "0x" } else { "0X" };
                }
                if alt && spec == 'o' && !digits.starts_with('0') {
                    leading = leading.max(1);
                }
                zero &= precision.is_none();
                digits
            }
            'f' | 'F' | 'e' | 'E' | 'g' | 'G' => {
                let number = f64::from_bits(args.word(uc, true));
                prefix = if number.is_sign_negative() {
                    "-"
                } else {
                    positive
                };
                let abs = number.abs();
                let mut body = if !number.is_finite() {
                    zero = false;
                    let mut s = format!("{abs}");
                    if spec.is_ascii_uppercase() {
                        s.make_ascii_uppercase();
                    } else {
                        s.make_ascii_lowercase();
                    }
                    s
                } else {
                    let prec = precision.unwrap_or(6);
                    match spec {
                        'f' | 'F' => {
                            let mut s = format!("{abs:.prec$}");
                            if alt && prec == 0 {
                                s.push('.');
                            }
                            s
                        }
                        'e' | 'E' => {
                            let mut s = format!("{abs:.prec$e}");
                            if spec == 'E' {
                                s = s.replace('e', "E");
                            }
                            s
                        }
                        _ => {
                            let sig = prec.max(1);
                            let mut s = if abs == 0.0 {
                                format!("{:.*}", sig - 1, 0.0)
                            } else {
                                let exp = abs.log10().floor() as i32;
                                if exp < -4 || exp >= sig as i32 {
                                    format!("{:.*}e", sig - 1, abs)
                                } else {
                                    let frac = (sig as i32 - 1 - exp).max(0) as usize;
                                    format!("{abs:.frac$}")
                                }
                            };
                            if !alt {
                                if let Some((mant, exp_part)) = s.split_once('e') {
                                    let trimmed = if mant.contains('.') {
                                        mant.trim_end_matches('0').trim_end_matches('.')
                                    } else {
                                        mant
                                    };
                                    s = format!("{trimmed}e{exp_part}");
                                } else if s.contains('.') {
                                    s = s.trim_end_matches('0').trim_end_matches('.').to_string();
                                }
                            }
                            if spec == 'G' {
                                s = s.replace('e', "E");
                            }
                            s
                        }
                    }
                };
                if !number.is_finite() {
                    body.truncate(body.len());
                }
                body
            }
            'c' => {
                zero = false;
                (args.word(uc, false) as u8 as char).to_string()
            }
            other => {
                out.push('%');
                out.push(other);
                continue;
            }
        };
        let pad = width.saturating_sub(prefix.len() + leading + body.len());
        if !left && !zero {
            out.extend(std::iter::repeat_n(' ', pad));
        }
        out.push_str(prefix);
        if !left && zero {
            leading += pad;
        }
        out.extend(std::iter::repeat_n('0', leading));
        out.push_str(&body);
        if left {
            out.extend(std::iter::repeat_n(' ', pad));
        }
    }
    out.truncate(out.floor_char_boundary(max_bytes));
    out
}

/// 按 AAPCS64 规则解析 `snprintf`/`sprintf`/`__android_log_print` 变参格式化字符串
pub(super) fn format_guest_printf<B: CpuBackend + ?Sized>(
    uc: &B,
    fmt: &str,
    first_gpr_idx: usize,
) -> String {
    format_guest_printf_capped(uc, fmt, first_gpr_idx, 65536)
}

pub(super) fn format_guest_printf_capped<B: CpuBackend + ?Sized>(
    uc: &B,
    fmt: &str,
    first_gpr_idx: usize,
    max_bytes: usize,
) -> String {
    let mut args = PrintfArgs::registers(uc, first_gpr_idx);
    format_printf_core(uc, fmt, &mut args, max_bytes)
}

/// 按 AAPCS64 `va_list` 结构解析 `vsnprintf`/`__vsnprintf_chk`/`vasprintf`/`__android_log_vprint`
pub(super) fn format_guest_vprintf<B: CpuBackend + ?Sized>(
    uc: &B,
    fmt: &str,
    va_list_ptr: u64,
) -> String {
    format_guest_vprintf_capped(uc, fmt, va_list_ptr, 65536)
}

pub(super) fn format_guest_vprintf_capped<B: CpuBackend + ?Sized>(
    uc: &B,
    fmt: &str,
    va_list_ptr: u64,
    max_bytes: usize,
) -> String {
    let Some(mut args) = PrintfArgs::va_list(uc, va_list_ptr) else {
        let mut out = fmt.to_string();
        out.truncate(out.floor_char_boundary(max_bytes));
        return out;
    };
    format_printf_core(uc, fmt, &mut args, max_bytes)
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

pub(super) fn hle_strtok_step<B: CpuBackend + ?Sized>(
    uc: &mut B,
    cur: u64,
    delim_ptr: u64,
) -> (u64, u64) {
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

pub(super) fn stdio_seek_back(
    table: &mut TrampolineTable,
    vfs: &mut VirtualFs,
    fp: u64,
    back_bytes: usize,
) {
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
