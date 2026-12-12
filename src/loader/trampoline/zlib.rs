use crate::backend::BackendWithData;
use crate::memory::{read_guest_u64, MemoryManager};
use crate::os::vfs::VirtualFs;

use super::builtin::HleBuiltin;
use super::dispatch::{HleCallArgs, HleExecResult};
use super::table::TrampolineTable;

/// 基于随仓静态编译标准 C `zlib 1.4`（`-DZ_PREFIX`）的流式 `z_stream` RAII 封装，
/// 保证 `deflate*`/`inflate*` 全平台（含 macOS/Windows/Linux）与 Android 标准 `libz` 字节级一致、
/// 零 `crc32` 符号冲突且自动释放底层状态。
pub(super) struct ZlibStreamState {
    raw: Box<crate::loader::stock_zlib::z_stream>,
    /// gzip 模式（`window_bits > 15`）下显式绑定 `os = 3` (Unix/Linux/Android)，
    /// 避免 macOS (`0x13`) / Windows (`0x0a`) 宿主机 `OS_CODE` 泄漏到模拟输出。
    gz_head: Option<Box<crate::loader::stock_zlib::gz_header>>,
    /// 64 位独立累计输入/输出字节数，避免 Windows LLP64 下 32 位 `c_ulong` 在 >4 GiB 流中回绕。
    total_in: u64,
    total_out: u64,
    is_deflate: bool,
    finished: bool,
}

// `z_stream` 与 `gz_header` 内部状态仅归本句柄独占且 `next_in`/`next_out` 在每次调用结束后即清零，跨线程移动安全。
unsafe impl Send for ZlibStreamState {}

impl ZlibStreamState {
    pub(super) fn new_deflate(
        level: i32,
        method: i32,
        window_bits: i32,
        mem_level: i32,
        strategy: i32,
    ) -> Result<Self, i32> {
        use crate::loader::stock_zlib as sz;
        // SAFETY: `sz::z_stream` 的函数指针字段均为 `Option<extern "C" fn(...)>`，全零初始化完全合法。
        let mut raw: Box<sz::z_stream> = Box::new(unsafe { std::mem::zeroed() });
        let rc = unsafe {
            sz::z_deflateInit2_(
                raw.as_mut(),
                level,
                method,
                window_bits,
                mem_level,
                strategy,
                sz::z_zlibVersion(),
                std::mem::size_of::<sz::z_stream>() as std::ffi::c_int,
            )
        };
        if rc == sz::Z_OK {
            let gz_head = if window_bits > 15 {
                let mut head: Box<sz::gz_header> = Box::new(unsafe { std::mem::zeroed() });
                head.os = sz::GZIP_OS_UNIX;
                let hrc = unsafe { sz::z_deflateSetHeader(raw.as_mut(), head.as_mut()) };
                if hrc != sz::Z_OK {
                    unsafe {
                        sz::z_deflateEnd(raw.as_mut());
                    }
                    return Err(hrc);
                }
                Some(head)
            } else {
                None
            };
            Ok(Self {
                raw,
                gz_head,
                total_in: 0,
                total_out: 0,
                is_deflate: true,
                finished: false,
            })
        } else {
            Err(rc)
        }
    }

    pub(super) fn new_inflate(window_bits: i32) -> Result<Self, i32> {
        use crate::loader::stock_zlib as sz;
        // SAFETY: `sz::z_stream` 的函数指针字段均为 `Option<extern "C" fn(...)>`，全零初始化完全合法。
        let mut raw: Box<sz::z_stream> = Box::new(unsafe { std::mem::zeroed() });
        let rc = unsafe {
            sz::z_inflateInit2_(
                raw.as_mut(),
                window_bits,
                sz::z_zlibVersion(),
                std::mem::size_of::<sz::z_stream>() as std::ffi::c_int,
            )
        };
        if rc == sz::Z_OK {
            Ok(Self {
                raw,
                gz_head: None,
                total_in: 0,
                total_out: 0,
                is_deflate: false,
                finished: false,
            })
        } else {
            Err(rc)
        }
    }

    fn step(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        flush: i32,
    ) -> (usize, usize, i32, u64, u64, i32, u64) {
        use crate::loader::stock_zlib as sz;
        let before_in = self.raw.total_in;
        let before_out = self.raw.total_out;
        let dummy_in: u8 = 0;
        let mut dummy_out: u8 = 0;
        // 合法非空 Guest 指针搭配 `avail_out == 0` 时，必须传入非空宿主哨兵指针（`avail_out = 0`），
        // 避免标准 zlib 因 `next_out == NULL` 误返 `Z_STREAM_ERROR` 而非 `Z_BUF_ERROR`/`Z_OK`/`Z_STREAM_END`。
        self.raw.next_in = if input.is_empty() {
            &dummy_in as *const u8 as *mut u8
        } else {
            input.as_ptr() as *mut u8
        };
        self.raw.avail_in = input.len() as std::ffi::c_uint;
        self.raw.next_out = if output.is_empty() {
            &mut dummy_out as *mut u8
        } else {
            output.as_mut_ptr()
        };
        self.raw.avail_out = output.len() as std::ffi::c_uint;
        let rc = unsafe {
            if self.is_deflate {
                sz::z_deflate(self.raw.as_mut(), flush)
            } else {
                sz::z_inflate(self.raw.as_mut(), flush)
            }
        };
        let consumed = (self.raw.total_in.wrapping_sub(before_in) as usize).min(input.len());
        let produced = (self.raw.total_out.wrapping_sub(before_out) as usize).min(output.len());
        self.total_in = self.total_in.wrapping_add(consumed as u64);
        self.total_out = self.total_out.wrapping_add(produced as u64);
        let data_type = self.raw.data_type;
        let adler = sz::ulong_to_u64(self.raw.adler);
        self.raw.next_in = std::ptr::null_mut();
        self.raw.avail_in = 0;
        self.raw.next_out = std::ptr::null_mut();
        self.raw.avail_out = 0;
        (
            consumed,
            produced,
            rc,
            self.total_in,
            self.total_out,
            data_type,
            adler,
        )
    }

    pub(super) fn reset(&mut self) -> (i32, i32, u64) {
        use crate::loader::stock_zlib as sz;
        let rc = unsafe {
            if self.is_deflate {
                sz::z_deflateReset(self.raw.as_mut())
            } else {
                sz::z_inflateReset(self.raw.as_mut())
            }
        };
        if rc == sz::Z_OK {
            self.total_in = 0;
            self.total_out = 0;
            if let Some(ref mut head) = self.gz_head {
                let _ = unsafe { sz::z_deflateSetHeader(self.raw.as_mut(), head.as_mut()) };
            }
        }
        (rc, self.raw.data_type, sz::ulong_to_u64(self.raw.adler))
    }

    fn reset_inflate2(&mut self, window_bits: i32) -> (i32, i32, u64) {
        use crate::loader::stock_zlib as sz;
        if self.is_deflate {
            return (
                sz::Z_STREAM_ERROR,
                self.raw.data_type,
                sz::ulong_to_u64(self.raw.adler),
            );
        }
        let rc = unsafe { sz::z_inflateReset2(self.raw.as_mut(), window_bits) };
        if rc == sz::Z_OK {
            self.total_in = 0;
            self.total_out = 0;
        }
        (rc, self.raw.data_type, sz::ulong_to_u64(self.raw.adler))
    }

    pub(super) fn deflate_bound(&mut self, source_len: u64) -> u64 {
        use crate::loader::stock_zlib as sz;
        let Ok(len) = usize::try_from(source_len) else {
            return u64::MAX;
        };
        let strm_ptr = if self.is_deflate {
            self.raw.as_mut()
        } else {
            std::ptr::null_mut()
        };
        unsafe { sz::z_deflateBound_z(strm_ptr, len) as u64 }
    }

    fn end(mut self) -> i32 {
        use crate::loader::stock_zlib as sz;
        self.finished = true;
        unsafe {
            if self.is_deflate {
                sz::z_deflateEnd(self.raw.as_mut())
            } else {
                sz::z_inflateEnd(self.raw.as_mut())
            }
        }
    }
}

impl Drop for ZlibStreamState {
    fn drop(&mut self) {
        use crate::loader::stock_zlib as sz;
        if !self.finished {
            self.finished = true;
            unsafe {
                if self.is_deflate {
                    sz::z_deflateEnd(self.raw.as_mut());
                } else {
                    sz::z_inflateEnd(self.raw.as_mut());
                }
            }
        }
    }
}

/// 标准 IEEE 802.3 zlib `crc32` 计算（多项式 `0xEDB88320`）
pub(super) fn zlib_crc32(crc: u32, data: &[u8]) -> u32 {
    let mut c = !crc;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            let mask = (c & 1).wrapping_neg();
            c = (c >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !c
}

/// 标准 RFC 1950 `adler32` 校验和
pub(super) fn zlib_adler32(adler: u32, data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65521;
    let mut s1 = adler & 0xFFFF;
    let mut s2 = (adler >> 16) & 0xFFFF;
    for &b in data {
        s1 = (s1 + u32::from(b)) % MOD_ADLER;
        s2 = (s2 + s1) % MOD_ADLER;
    }
    (s2 << 16) | s1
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
        x0,
        x1,
        x2,
        x3,
        x4,
        x5,
        ..
    } = *args;
    let ret: u64 = match builtin {
        HleBuiltin::Crc32 => {
            // uLong crc32(uLong crc, const Bytef *buf, uInt len)
            if x1 == 0 {
                0
            } else {
                let len = (x2 as u32 as usize).min(16 * 1024 * 1024);
                let mut buf = vec![0u8; len];
                if len > 0 && uc.mem_read(x1, &mut buf).is_ok() {
                    zlib_crc32(x0 as u32, &buf) as u64
                } else {
                    x0 as u32 as u64
                }
            }
        }
        HleBuiltin::Adler32 => {
            // uLong adler32(uLong adler, const Bytef *buf, uInt len)
            if x1 == 0 {
                1
            } else {
                let len = (x2 as u32 as usize).min(64 * 1024 * 1024);
                let mut buf = vec![0u8; len];
                if uc.mem_read(x1, &mut buf).is_ok() {
                    zlib_adler32(x0 as u32, &buf) as u64
                } else {
                    x0 as u32 as u64
                }
            }
        }
        HleBuiltin::CompressBound => {
            // uLong compressBound(uLong sourceLen)
            use crate::loader::stock_zlib as sz;
            match usize::try_from(x0) {
                Ok(len) => unsafe { sz::z_compressBound_z(len) as u64 },
                Err(_) => u64::MAX,
            }
        }
        b @ (HleBuiltin::Compress | HleBuiltin::Compress2) => {
            // int compress2(Bytef *dest, uLongf *destLen, const Bytef *source, uLong sourceLen, int level)
            use crate::loader::stock_zlib as sz;
            let level = if matches!(b, HleBuiltin::Compress2) {
                x4 as i32
            } else {
                sz::Z_DEFAULT_COMPRESSION
            };
            let mut dest_cap_bytes = [0u8; 8];
            if x0 == 0 || x1 == 0 || uc.mem_read(x1, &mut dest_cap_bytes).is_err() {
                (sz::Z_STREAM_ERROR as i64) as u64
            } else {
                let dest_cap = u64::from_le_bytes(dest_cap_bytes) as usize;
                let src_len = (x3 as usize).min(64 * 1024 * 1024);
                let mut src = vec![0u8; src_len];
                if src_len > 0 && (x2 == 0 || uc.mem_read(x2, &mut src).is_err()) {
                    (sz::Z_STREAM_ERROR as i64) as u64
                } else {
                    let bound = unsafe { sz::z_compressBound_z(src.len()) };
                    let work_cap = dest_cap.min(bound.max(64));
                    let mut out = vec![0u8; work_cap];
                    let mut dummy_out: u8 = 0;
                    let out_ptr = if out.is_empty() {
                        &mut dummy_out as *mut u8
                    } else {
                        out.as_mut_ptr()
                    };
                    let mut out_len = work_cap as std::ffi::c_ulong;
                    let rc = unsafe {
                        sz::z_compress2(
                            out_ptr,
                            &mut out_len,
                            src.as_ptr(),
                            src.len() as std::ffi::c_ulong,
                            level,
                        )
                    };
                    if rc == sz::Z_OK {
                        let written = (sz::ulong_to_u64(out_len) as usize).min(out.len());
                        if written > 0 && uc.mem_write(x0, &out[..written]).is_err() {
                            (sz::Z_STREAM_ERROR as i64) as u64
                        } else {
                            let _ = uc.mem_write(x1, &(written as u64).to_le_bytes());
                            0
                        }
                    } else {
                        (rc as i64) as u64
                    }
                }
            }
        }
        b @ (HleBuiltin::Uncompress | HleBuiltin::Uncompress2) => {
            // int uncompress(Bytef *dest, uLongf *destLen, const Bytef *source, uLong sourceLen)
            // int uncompress2(Bytef *dest, uLongf *destLen, const Bytef *source, uLong *sourceLen)
            use crate::loader::stock_zlib as sz;
            let is_v2 = matches!(b, HleBuiltin::Uncompress2);
            let mut dest_cap_bytes = [0u8; 8];
            let mut src_len_bytes = [0u8; 8];
            let ptrs_valid = x1 != 0
                && uc.mem_read(x1, &mut dest_cap_bytes).is_ok()
                && (!is_v2 || (x3 != 0 && uc.mem_read(x3, &mut src_len_bytes).is_ok()));
            if !ptrs_valid {
                (sz::Z_STREAM_ERROR as i64) as u64
            } else {
                let dest_cap = u64::from_le_bytes(dest_cap_bytes) as usize;
                let src_len = if is_v2 {
                    (u64::from_le_bytes(src_len_bytes) as usize).min(64 * 1024 * 1024)
                } else {
                    (x3 as usize).min(64 * 1024 * 1024)
                };
                if dest_cap > 0 && x0 == 0 {
                    (sz::Z_STREAM_ERROR as i64) as u64
                } else {
                    let mut src = vec![0u8; src_len];
                    if src_len > 0 && (x2 == 0 || uc.mem_read(x2, &mut src).is_err()) {
                        (sz::Z_STREAM_ERROR as i64) as u64
                    } else {
                        let work_cap = dest_cap.min(64 * 1024 * 1024);
                        let mut out = vec![0u8; work_cap];
                        let mut dummy_out: u8 = 0;
                        let out_ptr = if out.is_empty() {
                            &mut dummy_out as *mut u8
                        } else {
                            out.as_mut_ptr()
                        };
                        let mut out_len = work_cap as std::ffi::c_ulong;
                        let mut in_len = src.len() as std::ffi::c_ulong;
                        let rc = unsafe {
                            sz::z_uncompress2(out_ptr, &mut out_len, src.as_ptr(), &mut in_len)
                        };
                        let written = (sz::ulong_to_u64(out_len) as usize).min(out.len());
                        if written > 0 && uc.mem_write(x0, &out[..written]).is_err() {
                            (sz::Z_STREAM_ERROR as i64) as u64
                        } else {
                            let _ = uc.mem_write(x1, &(written as u64).to_le_bytes());
                            if is_v2 {
                                let _ = uc.mem_write(x3, &sz::ulong_to_u64(in_len).to_le_bytes());
                            }
                            (rc as i64) as u64
                        }
                    }
                }
            }
        }
        b @ (HleBuiltin::DeflateInit | HleBuiltin::DeflateInit2) => {
            // deflateInit_(strm, level, version, stream_size)
            // deflateInit2_(strm, level, method, windowBits, memLevel, strategy, version, stream_size)
            use crate::loader::stock_zlib as sz;
            if x0 == 0 {
                (sz::Z_STREAM_ERROR as i64) as u64
            } else {
                let level = x1 as i32;
                let (method, window_bits, mem_level, strategy) =
                    if matches!(b, HleBuiltin::DeflateInit2) {
                        (x2 as i32, x3 as i32, x4 as i32, x5 as i32)
                    } else {
                        (sz::Z_DEFLATED, 15, 8, sz::Z_DEFAULT_STRATEGY)
                    };
                match ZlibStreamState::new_deflate(level, method, window_bits, mem_level, strategy)
                {
                    Ok(stream) => {
                        let data_type = stream.raw.data_type;
                        let adler = sz::ulong_to_u64(stream.raw.adler);
                        let _ = uc.mem_write(x0 + 0x10, &0u64.to_le_bytes()); // total_in
                        let _ = uc.mem_write(x0 + 0x28, &0u64.to_le_bytes()); // total_out
                        let _ = uc.mem_write(x0 + 0x30, &0u64.to_le_bytes()); // msg
                        let _ = uc.mem_write(x0 + 0x38, &x0.to_le_bytes()); // state
                        let _ = uc.mem_write(x0 + 0x58, &data_type.to_le_bytes()); // data_type
                        let _ = uc.mem_write(x0 + 0x60, &adler.to_le_bytes()); // adler
                        get_state(uc.get_data_mut())
                            .0
                            .zlib_streams
                            .insert(x0, stream);
                        0
                    }
                    Err(rc) => (rc as i64) as u64,
                }
            }
        }
        b @ (HleBuiltin::Deflate | HleBuiltin::Inflate) => {
            // int deflate(z_streamp strm, int flush) / int inflate(z_streamp strm, int flush)
            use crate::loader::stock_zlib as sz;
            let expect_deflate = matches!(b, HleBuiltin::Deflate);
            if x0 == 0 {
                (sz::Z_STREAM_ERROR as i64) as u64
            } else {
                let mut cur_in = read_guest_u64(uc, x0);
                let mut a_in = [0u8; 4];
                let mut rem_in = if uc.mem_read(x0 + 0x08, &mut a_in).is_ok() {
                    u32::from_le_bytes(a_in) as usize
                } else {
                    0
                };
                let mut cur_out = read_guest_u64(uc, x0 + 0x18);
                let mut a_out = [0u8; 4];
                let mut rem_out = if uc.mem_read(x0 + 0x20, &mut a_out).is_ok() {
                    u32::from_le_bytes(a_out) as usize
                } else {
                    0
                };
                let flush = x1 as i32;
                if cur_out == 0
                    || (rem_in > 0 && cur_in == 0)
                    || (expect_deflate && !(sz::Z_NO_FLUSH..=sz::Z_BLOCK).contains(&flush))
                {
                    (sz::Z_STREAM_ERROR as i64) as u64
                } else {
                    const CHUNK_CAP: usize = 4 * 1024 * 1024;
                    let mut last_meta: Option<(u64, u64, i32, u64)> = None;
                    let mut in_buf: Vec<u8> = Vec::new();
                    let mut out_buf: Vec<u8> = Vec::new();
                    let last_rc = loop {
                        let in_len = rem_in.min(CHUNK_CAP);
                        let out_len = rem_out.min(CHUNK_CAP);
                        in_buf.resize(in_len, 0);
                        if in_len > 0 && uc.mem_read(cur_in, &mut in_buf).is_err() {
                            break sz::Z_STREAM_ERROR;
                        }
                        out_buf.resize(out_len, 0);
                        let step_flush = if expect_deflate {
                            if in_len < rem_in {
                                sz::Z_NO_FLUSH
                            } else {
                                flush
                            }
                        } else if flush == sz::Z_FINISH && (in_len < rem_in || out_len < rem_out) {
                            sz::Z_NO_FLUSH
                        } else {
                            flush
                        };
                        let step_res = {
                            let (table, _, _) = get_state(uc.get_data_mut());
                            match table.zlib_streams.get_mut(&x0) {
                                Some(stream) if stream.is_deflate == expect_deflate => {
                                    Some(stream.step(&in_buf, &mut out_buf, step_flush))
                                }
                                _ => None,
                            }
                        };
                        let Some((consumed, produced, rc, total_in, total_out, data_type, adler)) =
                            step_res
                        else {
                            last_meta = None;
                            break sz::Z_STREAM_ERROR;
                        };
                        if produced > 0 && uc.mem_write(cur_out, &out_buf[..produced]).is_err() {
                            break sz::Z_STREAM_ERROR;
                        }
                        let had_more_in = in_len < rem_in;
                        let had_more_out = out_len < rem_out;
                        cur_in = cur_in.wrapping_add(consumed as u64);
                        rem_in = rem_in.saturating_sub(consumed);
                        cur_out = cur_out.wrapping_add(produced as u64);
                        rem_out = rem_out.saturating_sub(produced);
                        last_meta = Some((total_in, total_out, data_type, adler));
                        let finalize_rc = |code: i32| {
                            if !expect_deflate && flush == sz::Z_FINISH && code == sz::Z_OK {
                                sz::Z_BUF_ERROR
                            } else {
                                code
                            }
                        };
                        if rc != sz::Z_OK || rem_out == 0 {
                            break finalize_rc(rc);
                        }
                        if !expect_deflate
                            && ((flush == sz::Z_BLOCK && (data_type & 128) != 0)
                                || (flush == sz::Z_TREES && (data_type & (128 | 256)) != 0))
                        {
                            break sz::Z_OK;
                        }
                        if had_more_in || (produced == out_len && had_more_out) {
                            if consumed == 0 && produced == 0 {
                                break finalize_rc(rc);
                            }
                            continue;
                        }
                        break finalize_rc(rc);
                    };
                    if let Some((total_in, total_out, data_type, adler)) = last_meta {
                        let _ = uc.mem_write(x0, &cur_in.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x08, &(rem_in as u32).to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x10, &total_in.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x18, &cur_out.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x20, &(rem_out as u32).to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x28, &total_out.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x58, &data_type.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x60, &adler.to_le_bytes());
                    }
                    (last_rc as i64) as u64
                }
            }
        }
        HleBuiltin::DeflateEnd => {
            use crate::loader::stock_zlib as sz;
            if x0 == 0 {
                (sz::Z_STREAM_ERROR as i64) as u64
            } else {
                let removed = {
                    let (table, _, _) = get_state(uc.get_data_mut());
                    if table.zlib_streams.get(&x0).is_some_and(|s| s.is_deflate) {
                        table.zlib_streams.remove(&x0)
                    } else {
                        None
                    }
                };
                if let Some(stream) = removed {
                    let rc = stream.end();
                    let _ = uc.mem_write(x0 + 0x38, &0u64.to_le_bytes());
                    (rc as i64) as u64
                } else {
                    (sz::Z_STREAM_ERROR as i64) as u64
                }
            }
        }
        HleBuiltin::DeflateReset => {
            use crate::loader::stock_zlib as sz;
            if x0 == 0 {
                (sz::Z_STREAM_ERROR as i64) as u64
            } else {
                let res = {
                    let (table, _, _) = get_state(uc.get_data_mut());
                    match table.zlib_streams.get_mut(&x0) {
                        Some(stream) if stream.is_deflate => Some(stream.reset()),
                        _ => None,
                    }
                };
                if let Some((rc, data_type, adler)) = res {
                    if rc == sz::Z_OK {
                        let _ = uc.mem_write(x0 + 0x10, &0u64.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x28, &0u64.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x30, &0u64.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x58, &data_type.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x60, &adler.to_le_bytes());
                    }
                    (rc as i64) as u64
                } else {
                    (sz::Z_STREAM_ERROR as i64) as u64
                }
            }
        }
        HleBuiltin::DeflateBound => {
            // uLong deflateBound(z_streamp strm, uLong sourceLen)
            use crate::loader::stock_zlib as sz;
            let (table, _, _) = get_state(uc.get_data_mut());
            if let Some(stream) = table.zlib_streams.get_mut(&x0) {
                stream.deflate_bound(x1)
            } else {
                match usize::try_from(x1) {
                    Ok(len) => unsafe { sz::z_deflateBound_z(std::ptr::null_mut(), len) as u64 },
                    Err(_) => u64::MAX,
                }
            }
        }
        b @ (HleBuiltin::InflateInit | HleBuiltin::InflateInit2) => {
            // inflateInit_(strm, version, stream_size)
            // inflateInit2_(strm, windowBits, version, stream_size)
            use crate::loader::stock_zlib as sz;
            if x0 == 0 {
                (sz::Z_STREAM_ERROR as i64) as u64
            } else {
                let window_bits = if matches!(b, HleBuiltin::InflateInit2) {
                    x1 as i32
                } else {
                    15
                };
                match ZlibStreamState::new_inflate(window_bits) {
                    Ok(stream) => {
                        let data_type = stream.raw.data_type;
                        let adler = sz::ulong_to_u64(stream.raw.adler);
                        let _ = uc.mem_write(x0 + 0x10, &0u64.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x28, &0u64.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x30, &0u64.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x38, &x0.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x58, &data_type.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x60, &adler.to_le_bytes());
                        get_state(uc.get_data_mut())
                            .0
                            .zlib_streams
                            .insert(x0, stream);
                        0
                    }
                    Err(rc) => (rc as i64) as u64,
                }
            }
        }
        HleBuiltin::InflateEnd => {
            use crate::loader::stock_zlib as sz;
            if x0 == 0 {
                (sz::Z_STREAM_ERROR as i64) as u64
            } else {
                let removed = {
                    let (table, _, _) = get_state(uc.get_data_mut());
                    if table.zlib_streams.get(&x0).is_some_and(|s| !s.is_deflate) {
                        table.zlib_streams.remove(&x0)
                    } else {
                        None
                    }
                };
                if let Some(stream) = removed {
                    let rc = stream.end();
                    let _ = uc.mem_write(x0 + 0x38, &0u64.to_le_bytes());
                    (rc as i64) as u64
                } else {
                    (sz::Z_STREAM_ERROR as i64) as u64
                }
            }
        }
        b @ (HleBuiltin::InflateReset | HleBuiltin::InflateReset2) => {
            use crate::loader::stock_zlib as sz;
            if x0 == 0 {
                (sz::Z_STREAM_ERROR as i64) as u64
            } else {
                let res = {
                    let (table, _, _) = get_state(uc.get_data_mut());
                    match table.zlib_streams.get_mut(&x0) {
                        Some(stream) if !stream.is_deflate => {
                            if matches!(b, HleBuiltin::InflateReset2) {
                                Some(stream.reset_inflate2(x1 as i32))
                            } else {
                                Some(stream.reset())
                            }
                        }
                        _ => None,
                    }
                };
                if let Some((rc, data_type, adler)) = res {
                    if rc == sz::Z_OK {
                        let _ = uc.mem_write(x0 + 0x10, &0u64.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x28, &0u64.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x30, &0u64.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x58, &data_type.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x60, &adler.to_le_bytes());
                    }
                    (rc as i64) as u64
                } else {
                    (sz::Z_STREAM_ERROR as i64) as u64
                }
            }
        }
        // ---- 轻量 libEGL / libGLESv2 桩（关联 DeviceProfile 输出设备匹配 GPU 指纹） ----
        other => return HleExecResult::Unhandled(other),
    };
    HleExecResult::Return(ret)
}
