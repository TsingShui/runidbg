use std::ffi::{c_char, CString};
use std::fmt::Write as _;

use runidbg_arm64_emu_tracer::tracer::{format_reg_slot, ExtKind, TraceReader};

use crate::RunidbgSession;

pub const RUNIDBG_ROW_CALL: u32 = 1 << 0;
pub const RUNIDBG_ROW_RET: u32 = 1 << 1;
pub const RUNIDBG_ROW_BRANCH: u32 = 1 << 2;
pub const RUNIDBG_ROW_MEM_READ: u32 = 1 << 3;
pub const RUNIDBG_ROW_MEM_WRITE: u32 = 1 << 4;
pub const RUNIDBG_ROW_HLE: u32 = 1 << 5;
pub const RUNIDBG_ROW_SVC: u32 = 1 << 6;
pub const RUNIDBG_ROW_INDIRECT: u32 = 1 << 7;

#[repr(C)]
pub struct RunidbgRow {
    pub idx: u64,
    pub seq: u32,
    pub opcode: u32,
    pub pc: u64,
    pub flags: u32,
    pub _pad: u32,
    pub mem_addr: u64,
    pub mem_size: u32,
    pub _pad2: u32,
    pub module_loc: *const c_char,
    pub mnemonic: *const c_char,
    pub operands: *const c_char,
    pub annotation: *const c_char,
}

#[repr(C)]
pub struct RunidbgRowBatch {
    pub rows: *const RunidbgRow,
    pub len: usize,
}

struct RawCStringVec(Vec<*mut c_char>);

impl RawCStringVec {
    fn with_capacity(cap: usize) -> Self {
        Self(Vec::with_capacity(cap))
    }

    fn push_cstring(&mut self, s: &str) -> *const c_char {
        let raw = to_cstring_lossy(s).into_raw();
        self.0.push(raw);
        raw as *const c_char
    }
}

impl Drop for RawCStringVec {
    fn drop(&mut self) {
        unsafe {
            for ptr in self.0.drain(..) {
                if !ptr.is_null() {
                    let _ = CString::from_raw(ptr);
                }
            }
        }
    }
}

#[repr(C)]
pub(crate) struct RowBatchOwned {
    pub header: RunidbgRowBatch,
    rows_box: Option<*mut [RunidbgRow]>,
    strings: RawCStringVec,
}

impl Drop for RowBatchOwned {
    fn drop(&mut self) {
        unsafe {
            // 先释放持有 *const c_char 引用的 rows 切片，再由 RawCStringVec::drop 释放底层 CString
            if let Some(raw_slice) = self.rows_box.take() {
                let _ = Box::from_raw(raw_slice);
            }
        }
    }
}

fn to_cstring_lossy(s: &str) -> CString {
    if !s.as_bytes().contains(&0) {
        CString::new(s).unwrap_or_else(|_| CString::new("").unwrap())
    } else {
        let cleaned: Vec<u8> = s
            .as_bytes()
            .iter()
            .copied()
            .map(|b| if b == 0 { b'?' } else { b })
            .collect();
        CString::new(cleaned).unwrap_or_else(|_| CString::new("").unwrap())
    }
}

fn classify_insn_flags(op: u32) -> u32 {
    let mut flags = 0u32;
    let is_bl = (op & 0xFC00_0000) == 0x9400_0000;
    let is_blr = (op & 0xFFFF_FC1F) == 0xD63F_0000;
    let is_blra = (op & 0xFFFF_F800) == 0xD73F_0800 || (op & 0xFFFF_F81F) == 0xD63F_081F;
    let is_ret =
        (op & 0xFFFF_FC1F) == 0xD65F_0000 || op == 0xD65F_0BFF || op == 0xD65F_0FFF;
    let is_br = (op & 0xFFFF_FC1F) == 0xD61F_0000;
    let is_bra = (op & 0xFFFF_F800) == 0xD71F_0800 || (op & 0xFFFF_F81F) == 0xD61F_081F;
    let is_b = (op & 0xFC00_0000) == 0x1400_0000;
    let is_bcond = (op & 0xFF00_0010) == 0x5400_0000;
    let is_cbz = (op & 0x7E00_0000) == 0x3400_0000;
    let is_tbz = (op & 0x7E00_0000) == 0x3600_0000;
    let is_svc = (op & 0xFFE0_001F) == 0xD400_0001;

    if is_bl || is_blr || is_blra {
        flags |= RUNIDBG_ROW_CALL;
    }
    if is_ret {
        flags |= RUNIDBG_ROW_RET;
    }
    if is_b || is_bcond || is_cbz || is_tbz || is_br || is_bra {
        flags |= RUNIDBG_ROW_BRANCH;
    }
    if is_blr || is_blra || is_br || is_bra {
        flags |= RUNIDBG_ROW_INDIRECT;
    }
    if is_svc {
        flags |= RUNIDBG_ROW_SVC;
    }
    flags
}

fn decode_mnem_and_operands(op: u32, pc: u64) -> (String, String) {
    match bad64::decode(op, pc) {
        Ok(insn) => {
            let full = insn.to_string();
            if let Some((m, rest)) = full.split_once(char::is_whitespace) {
                (m.to_string(), rest.trim_start().to_string())
            } else {
                (full, String::new())
            }
        }
        Err(_) => (".word".to_string(), format!("{op:#010x}")),
    }
}

fn build_annotation(
    reader: &TraceReader,
    idx: usize,
    flags: &mut u32,
    mem_addr: &mut u64,
    mem_size: &mut u32,
) -> String {
    let mut ann = String::new();

    // 1. Register deltas (post-exec)
    let deltas = reader.reg_deltas_for(idx);
    if !deltas.is_empty() {
        for (i, &(rid, val)) in deltas.iter().take(3).enumerate() {
            if i > 0 {
                ann.push_str(", ");
            }
            let rname = format_reg_slot(rid);
            let _ = write!(ann, "{rname}<-0x{val:x}");
        }
        if deltas.len() > 3 {
            let _ = write!(ann, " (+{})", deltas.len() - 3);
        }
    }

    // 2. Fast SVC tag (avoid O(idx) full reg reconstruction on main-thread scroll)
    if (*flags & RUNIDBG_ROW_SVC) != 0 {
        if !ann.is_empty() {
            ann.push_str("  |  ");
        }
        ann.push_str("[SVC]");
    }

    // 3. Memory R/W events
    if reader.has_ext() {
        let mems = reader.mem_events_for(idx);
        let mut has_mem = false;
        for m in &mems {
            let is_w = m.kind == ExtKind::MemWrite as u8;
            let is_r = m.kind == ExtKind::MemRead as u8;
            if is_w {
                *flags |= RUNIDBG_ROW_MEM_WRITE;
            } else if is_r {
                *flags |= RUNIDBG_ROW_MEM_READ;
            }
            if !has_mem && (is_w || is_r) {
                has_mem = true;
                *mem_addr = m.addr;
                *mem_size = m.size_or_reg as u32;
            }
        }
        if let Some(first_m) = mems
            .iter()
            .find(|m| m.kind == ExtKind::MemWrite as u8 || m.kind == ExtKind::MemRead as u8)
        {
            if !ann.is_empty() {
                ann.push_str("  |  ");
            }
            let tag = if first_m.kind == ExtKind::MemWrite as u8 {
                "W"
            } else {
                "R"
            };
            let arrow = if first_m.kind == ExtKind::MemWrite as u8 {
                "<-"
            } else {
                "->"
            };
            let maddr = first_m.addr;
            let mval = first_m.value;
            let msz = first_m.size_or_reg;
            let _ = write!(ann, "[{tag}{msz}] 0x{maddr:x} {arrow} 0x{mval:x}");
            if mems.len() > 1 {
                let _ = write!(ann, " (+{})", mems.len() - 1);
            }
        }

        // 4. HLE events
        let hles = reader.hle_events_for(idx);
        if !hles.is_empty() {
            *flags |= RUNIDBG_ROW_HLE;
            if let Some(h) = hles.first() {
                if !ann.is_empty() {
                    ann.push_str("  |  ");
                }
                let _ = write!(ann, "[HLE {}] 0x{:x}", h.op, h.dst);
                if h.len > 0 {
                    let _ = write!(ann, " ({}B)", h.len);
                }
            }
        }
    }

    ann
}

pub(crate) fn fetch_rows_batch(
    sess: &RunidbgSession,
    start_idx: u64,
    count: usize,
) -> *mut RunidbgRowBatch {
    let reader = &sess.reader;
    let total = reader.len();
    let start = usize::try_from(start_idx).unwrap_or(total).min(total);
    let clamped_count = count.min(2048);
    let end = start.saturating_add(clamped_count).min(total);
    let actual_len = end - start;

    let resolver = sess.snapshot_resolver();

    let mut strings = RawCStringVec::with_capacity(actual_len * 4);
    let mut rows: Vec<RunidbgRow> = Vec::with_capacity(actual_len);

    for idx in start..end {
        let Some(rec) = reader.get(idx) else {
            break;
        };
        let pc = rec.pc;
        let op = rec.opcode;
        let seq = rec.seq_low32;

        let loc_str = if let Some(sym) = resolver.resolve_symbol(pc) {
            sym
        } else if let Some(addr) = resolver.resolve_addr(pc) {
            addr.format_short()
        } else {
            String::new()
        };

        let (mnem, ops) = decode_mnem_and_operands(op, pc);
        let mut flags = classify_insn_flags(op);
        let mut mem_addr = 0u64;
        let mut mem_size = 0u32;
        let ann = build_annotation(reader, idx, &mut flags, &mut mem_addr, &mut mem_size);

        let p_loc = strings.push_cstring(&loc_str);
        let p_mnem = strings.push_cstring(&mnem);
        let p_ops = strings.push_cstring(&ops);
        let p_ann = strings.push_cstring(&ann);

        rows.push(RunidbgRow {
            idx: idx as u64,
            seq,
            opcode: op,
            pc,
            flags,
            _pad: 0,
            mem_addr,
            mem_size,
            _pad2: 0,
            module_loc: p_loc,
            mnemonic: p_mnem,
            operands: p_ops,
            annotation: p_ann,
        });
    }

    let rows_len = rows.len();
    let (rows_box, rows_ptr) = if rows_len == 0 {
        (None, std::ptr::null())
    } else {
        let raw_box = Box::into_raw(rows.into_boxed_slice());
        (Some(raw_box), raw_box as *const RunidbgRow)
    };
    let owned = Box::new(RowBatchOwned {
        header: RunidbgRowBatch {
            rows: rows_ptr,
            len: rows_len,
        },
        rows_box,
        strings,
    });
    Box::into_raw(owned) as *mut RunidbgRowBatch
}

pub(crate) unsafe fn free_rows_batch(batch: *mut RunidbgRowBatch) {
    if batch.is_null() {
        return;
    }
    let _ = Box::from_raw(batch as *mut RowBatchOwned);
}
