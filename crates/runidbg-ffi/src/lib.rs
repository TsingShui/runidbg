//! `runidbg-ffi`: In-process C ABI FFI bridge exposing `runidbg` offline trace analysis
//! to the native macOS Swift GUI (`apps/macos`).
//!
//! # Safety (C ABI Contract)
//! - All `extern "C"` functions validate non-null handles and wrap execution in `catch_unwind`.
//! - Any non-null `char *` returned by `runidbg_*` or written to `err_out` must be freed via `runidbg_string_free`.
//! - Any non-null `RunidbgRowBatch *` must be freed via `runidbg_rows_free`.
//! - `RunidbgSession` is thread-safe (`Send + Sync`) for concurrent reads while alive; callers must ensure
//!   all concurrent reads complete before calling `runidbg_session_close`.
#![allow(clippy::missing_safety_doc)]

mod analysis;
mod rows;

use std::ffi::{c_char, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use runidbg_arm64_emu_tracer::tracer::{
    load_elf_rodata_segments, resolve_elf_rodata_base, resolve_sibling_ext_path, ElfSymbolSource,
    RodataSegment, SymbolResolver, TraceReader,
};
use serde_json::json;

pub use rows::{RunidbgRow, RunidbgRowBatch};

struct ElfState {
    sources: Vec<ElfSymbolSource>,
    rodata_by_path: Vec<(PathBuf, Vec<RodataSegment>)>,
    resolver: Arc<SymbolResolver>,
}

/// Opaque session handle shared safely across concurrent Swift workers.
pub struct RunidbgSession {
    pub(crate) path: String,
    pub(crate) reader: Arc<TraceReader>,
    pub(crate) fallback_base: u64,
    elf_write_lock: Mutex<()>,
    elf_state: RwLock<ElfState>,
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<RunidbgSession>();
};

impl RunidbgSession {
    pub(crate) fn snapshot_elf_sources(&self) -> Vec<ElfSymbolSource> {
        self.elf_state
            .read()
            .map(|g| g.sources.clone())
            .unwrap_or_default()
    }

    pub(crate) fn snapshot_rodata_segments(&self) -> Vec<RodataSegment> {
        self.elf_state
            .read()
            .map(|g| {
                g.rodata_by_path
                    .iter()
                    .flat_map(|(_, segs)| segs.iter().cloned())
                    .collect()
            })
            .unwrap_or_default()
    }

    pub(crate) fn snapshot_resolver(&self) -> Arc<SymbolResolver> {
        self.elf_state
            .read()
            .map(|g| Arc::clone(&g.resolver))
            .unwrap_or_else(|_| Arc::new(SymbolResolver::from_reader(&self.reader, self.fallback_base)))
    }
}

/// Cooperative cancellation token for long-running background queries.
pub struct RunidbgCancelToken {
    flag: AtomicBool,
}

fn str_to_c_char(s: &str) -> *mut c_char {
    let cleaned = if s.as_bytes().contains(&0) {
        s.replace('\0', " ")
    } else {
        s.to_string()
    };
    CString::new(cleaned)
        .unwrap_or_else(|_| CString::new("").unwrap())
        .into_raw()
}

unsafe fn set_err(err_out: *mut *mut c_char, msg: &str) {
    if !err_out.is_null() {
        *err_out = str_to_c_char(msg);
    }
}

unsafe fn read_c_str_checked<'a>(p: *const c_char) -> Result<Option<&'a str>, &'static str> {
    if p.is_null() {
        return Ok(None);
    }
    CStr::from_ptr(p)
        .to_str()
        .map(Some)
        .map_err(|_| "字符串参数包含非法 UTF-8 字节")
}

fn err_json(msg: &str) -> *mut c_char {
    str_to_c_char(&json!({ "error": msg }).to_string())
}

#[no_mangle]
pub unsafe extern "C" fn runidbg_session_open(
    path: *const c_char,
    fallback_base: u64,
    err_out: *mut *mut c_char,
) -> *mut RunidbgSession {
    if !err_out.is_null() {
        *err_out = ptr::null_mut();
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let path_str = match read_c_str_checked(path) {
            Ok(Some(s)) if !s.is_empty() => s,
            Ok(_) => return Err("路径参数为空".to_string()),
            Err(e) => return Err(e.to_string()),
        };
        let p = PathBuf::from(path_str);
        let sibling_ext = resolve_sibling_ext_path(&p);
        let reader = TraceReader::open(&p, sibling_ext.as_deref())
            .map_err(|e| format!("打开 Trace 失败: {e}"))?;
        let eff_base = if fallback_base != 0 {
            fallback_base
        } else {
            reader.archive_base_addr().unwrap_or(0)
        };
        let resolver = Arc::new(SymbolResolver::from_reader(&reader, eff_base));
        Ok(Box::new(RunidbgSession {
            path: path_str.to_string(),
            reader: Arc::new(reader),
            fallback_base: eff_base,
            elf_write_lock: Mutex::new(()),
            elf_state: RwLock::new(ElfState {
                sources: Vec::new(),
                rodata_by_path: Vec::new(),
                resolver,
            }),
        }))
    }));
    match res {
        Ok(Ok(sess)) => Box::into_raw(sess),
        Ok(Err(e)) => {
            set_err(err_out, &e);
            ptr::null_mut()
        }
        Err(_) => {
            set_err(err_out, "runidbg_session_open 发生内部 panic");
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn runidbg_session_close(sess: *mut RunidbgSession) {
    if !sess.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            let _ = Box::from_raw(sess);
        }));
    }
}

#[no_mangle]
pub unsafe extern "C" fn runidbg_session_total_insns(sess: *const RunidbgSession) -> u64 {
    if sess.is_null() {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| (&*sess).reader.len() as u64)).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn runidbg_session_attach_elf(
    sess: *const RunidbgSession,
    elf_path: *const c_char,
    base_override: u64,
    err_out: *mut *mut c_char,
) -> i32 {
    if !err_out.is_null() {
        *err_out = ptr::null_mut();
    }
    if sess.is_null() {
        set_err(err_out, "session 指针为空");
        return -1;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let s = &*sess;
        let p_str = match read_c_str_checked(elf_path) {
            Ok(Some(v)) if !v.is_empty() => v,
            Ok(_) => return Err("ELF 路径为空".to_string()),
            Err(e) => return Err(e.to_string()),
        };
        let raw_path = PathBuf::from(p_str);
        if !raw_path.is_file() {
            return Err(format!("ELF 文件不存在: {p_str}"));
        }
        let path = std::fs::canonicalize(&raw_path).unwrap_or(raw_path);
        let base_opt = (base_override != 0).then_some(base_override);
        let src = ElfSymbolSource {
            path: path.clone(),
            base_override: base_opt,
        };

        // 串行化写入器，并在 elf_state.write() 锁外完成全部磁盘 I/O 与符号/只读段重建，
        // 避免阻塞主线程滚动时的 runidbg_fetch_rows 读锁。
        let _write_guard = s
            .elf_write_lock
            .lock()
            .map_err(|_| "ELF 写入互斥锁已损坏".to_string())?;

        // 加载只读段（用于 decompile --fold-rodata）
        let explicit_base = (s.fallback_base != 0).then_some(s.fallback_base);
        let ro_base = resolve_elf_rodata_base(&path, base_opt, explicit_base, &s.reader);
        let mut new_segs = Vec::new();
        if let Some(b) = ro_base {
            match load_elf_rodata_segments(&path, b) {
                Ok(segs) => new_segs = segs,
                Err(e) => return Err(format!("解析 ELF 只读段失败: {e}")),
            }
        }

        let (mut next_sources, mut next_rodata) = {
            let guard = s
                .elf_state
                .read()
                .map_err(|_| "ELF 状态锁已损坏".to_string())?;
            (guard.sources.clone(), guard.rodata_by_path.clone())
        };
        next_sources.retain(|e| e.path != src.path);
        next_sources.push(src.clone());
        next_rodata.retain(|(p, _)| p != &src.path);
        if !new_segs.is_empty() {
            next_rodata.push((src.path.clone(), new_segs));
        }

        let mut rebuilt = SymbolResolver::from_reader(&s.reader, s.fallback_base);
        for item in &next_sources {
            rebuilt
                .load_elf(&item.path, item.base_override)
                .map_err(|e| format!("解析 ELF 符号失败 ({}): {e}", item.path.display()))?;
        }
        let next_resolver = Arc::new(rebuilt);

        // 仅在瞬时内存交换期间持写锁（零磁盘 I/O、零 panic 路径）
        let mut guard = s
            .elf_state
            .write()
            .map_err(|_| "ELF 状态锁已损坏".to_string())?;
        guard.sources = next_sources;
        guard.rodata_by_path = next_rodata;
        guard.resolver = next_resolver;
        Ok(())
    }));
    match res {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            set_err(err_out, &e);
            -1
        }
        Err(_) => {
            set_err(err_out, "attach_elf 内部 panic");
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn runidbg_session_clear_elfs(sess: *const RunidbgSession) -> i32 {
    if sess.is_null() {
        return -1;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let s = &*sess;
        let Ok(_write_guard) = s.elf_write_lock.lock() else {
            return -1;
        };
        let fresh_resolver = Arc::new(SymbolResolver::from_reader(&s.reader, s.fallback_base));
        if let Ok(mut guard) = s.elf_state.write() {
            guard.sources.clear();
            guard.rodata_by_path.clear();
            guard.resolver = fresh_resolver;
            0
        } else {
            -1
        }
    }));
    res.unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn runidbg_cancel_token_new() -> *mut RunidbgCancelToken {
    catch_unwind(AssertUnwindSafe(|| {
        Box::into_raw(Box::new(RunidbgCancelToken {
            flag: AtomicBool::new(false),
        }))
    }))
    .unwrap_or(ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn runidbg_cancel_token_cancel(tok: *const RunidbgCancelToken) {
    if !tok.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            (&*tok).flag.store(true, Ordering::Relaxed);
        }));
    }
}

#[no_mangle]
pub unsafe extern "C" fn runidbg_cancel_token_free(tok: *mut RunidbgCancelToken) {
    if !tok.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            let _ = Box::from_raw(tok);
        }));
    }
}

#[no_mangle]
pub unsafe extern "C" fn runidbg_fetch_rows(
    sess: *const RunidbgSession,
    start_idx: u64,
    count: usize,
) -> *mut RunidbgRowBatch {
    if sess.is_null() {
        return ptr::null_mut();
    }
    catch_unwind(AssertUnwindSafe(|| {
        rows::fetch_rows_batch(&*sess, start_idx, count)
    }))
    .unwrap_or(ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn runidbg_rows_free(batch: *mut RunidbgRowBatch) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        rows::free_rows_batch(batch);
    }));
}

#[no_mangle]
pub unsafe extern "C" fn runidbg_session_info_json(sess: *const RunidbgSession) -> *mut c_char {
    if sess.is_null() {
        return err_json("session 为空");
    }
    catch_unwind(AssertUnwindSafe(|| {
        str_to_c_char(&analysis::session_info_json(&*sess).to_string())
    }))
    .unwrap_or_else(|_| err_json("session_info_json panic"))
}

#[no_mangle]
pub unsafe extern "C" fn runidbg_analyze_funcs_json(
    sess: *const RunidbgSession,
    top_n: usize,
) -> *mut c_char {
    if sess.is_null() {
        return err_json("session 为空");
    }
    catch_unwind(AssertUnwindSafe(|| {
        match analysis::analyze_funcs_json(&*sess, top_n) {
            Ok(v) => str_to_c_char(&v.to_string()),
            Err(e) => err_json(&e),
        }
    }))
    .unwrap_or_else(|_| err_json("analyze_funcs_json panic"))
}

#[no_mangle]
pub unsafe extern "C" fn runidbg_analyze_calltree_json(
    sess: *const RunidbgSession,
    max_depth: usize,
    min_insns: usize,
) -> *mut c_char {
    if sess.is_null() {
        return err_json("session 为空");
    }
    catch_unwind(AssertUnwindSafe(|| {
        str_to_c_char(&analysis::analyze_calltree_json(&*sess, max_depth, min_insns).to_string())
    }))
    .unwrap_or_else(|_| err_json("analyze_calltree_json panic"))
}

#[no_mangle]
pub unsafe extern "C" fn runidbg_scan_strings_json(
    sess: *const RunidbgSession,
    min_len: usize,
    only_writes: bool,
    final_only: bool,
    dedup_addr: bool,
    filter: *const c_char,
    limit: usize,
) -> *mut c_char {
    if sess.is_null() {
        return err_json("session 为空");
    }
    catch_unwind(AssertUnwindSafe(|| {
        let filt = match read_c_str_checked(filter) {
            Ok(v) => v.filter(|s| !s.is_empty()).map(ToString::to_string),
            Err(e) => return err_json(e),
        };
        str_to_c_char(
            &analysis::scan_strings_json(
                &*sess,
                min_len,
                only_writes,
                final_only,
                dedup_addr,
                filt,
                limit,
            )
            .to_string(),
        )
    }))
    .unwrap_or_else(|_| err_json("scan_strings_json panic"))
}

#[no_mangle]
pub unsafe extern "C" fn runidbg_scan_crypto_json(sess: *const RunidbgSession) -> *mut c_char {
    if sess.is_null() {
        return err_json("session 为空");
    }
    catch_unwind(AssertUnwindSafe(|| {
        str_to_c_char(&analysis::scan_crypto_json(&*sess).to_string())
    }))
    .unwrap_or_else(|_| err_json("scan_crypto_json panic"))
}

#[no_mangle]
pub unsafe extern "C" fn runidbg_search_json(
    sess: *const RunidbgSession,
    query_json: *const c_char,
    cancel_tok: *const RunidbgCancelToken,
) -> *mut c_char {
    if sess.is_null() {
        return err_json("session 为空");
    }
    catch_unwind(AssertUnwindSafe(|| {
        let q = match read_c_str_checked(query_json) {
            Ok(Some(v)) if !v.is_empty() => v,
            Ok(_) => return err_json("query_json 为空"),
            Err(e) => return err_json(e),
        };
        let cancel = (!cancel_tok.is_null()).then(|| &(&*cancel_tok).flag);
        match analysis::search_json(&*sess, q, cancel) {
            Ok(v) => str_to_c_char(&v.to_string()),
            Err(e) => err_json(&e),
        }
    }))
    .unwrap_or_else(|_| err_json("search_json panic"))
}

#[no_mangle]
pub unsafe extern "C" fn runidbg_regs_at_json(
    sess: *const RunidbgSession,
    idx: u64,
) -> *mut c_char {
    if sess.is_null() {
        return err_json("session 为空");
    }
    catch_unwind(AssertUnwindSafe(|| {
        match analysis::regs_at_json(&*sess, idx) {
            Ok(v) => str_to_c_char(&v.to_string()),
            Err(e) => err_json(&e),
        }
    }))
    .unwrap_or_else(|_| err_json("regs_at_json panic"))
}

#[no_mangle]
pub unsafe extern "C" fn runidbg_mem_at_json(
    sess: *const RunidbgSession,
    addr: u64,
    len: usize,
    idx: u64,
) -> *mut c_char {
    if sess.is_null() {
        return err_json("session 为空");
    }
    catch_unwind(AssertUnwindSafe(|| {
        match analysis::mem_at_json(&*sess, addr, len, idx) {
            Ok(v) => str_to_c_char(&v.to_string()),
            Err(e) => err_json(&e),
        }
    }))
    .unwrap_or_else(|_| err_json("mem_at_json panic"))
}

#[no_mangle]
pub unsafe extern "C" fn runidbg_run_taint_json(
    sess: *const RunidbgSession,
    req_json: *const c_char,
    cancel_tok: *const RunidbgCancelToken,
) -> *mut c_char {
    if sess.is_null() {
        return err_json("session 为空");
    }
    catch_unwind(AssertUnwindSafe(|| {
        let req = match read_c_str_checked(req_json) {
            Ok(Some(v)) if !v.is_empty() => v,
            Ok(_) => return err_json("req_json 为空"),
            Err(e) => return err_json(e),
        };
        let cancel = (!cancel_tok.is_null()).then(|| &(&*cancel_tok).flag);
        match analysis::run_taint_json(&*sess, req, cancel) {
            Ok(v) => str_to_c_char(&v.to_string()),
            Err(e) => err_json(&e),
        }
    }))
    .unwrap_or_else(|_| err_json("run_taint_json panic"))
}

#[no_mangle]
pub unsafe extern "C" fn runidbg_run_decompile_json(
    sess: *const RunidbgSession,
    req_json: *const c_char,
    cancel_tok: *const RunidbgCancelToken,
) -> *mut c_char {
    if sess.is_null() {
        return err_json("session 为空");
    }
    catch_unwind(AssertUnwindSafe(|| {
        let req = match read_c_str_checked(req_json) {
            Ok(Some(v)) if !v.is_empty() => v,
            Ok(_) => return err_json("req_json 为空"),
            Err(e) => return err_json(e),
        };
        let cancel = (!cancel_tok.is_null()).then(|| &(&*cancel_tok).flag);
        match analysis::run_decompile_json(&*sess, req, cancel) {
            Ok(v) => str_to_c_char(&v.to_string()),
            Err(e) => err_json(&e),
        }
    }))
    .unwrap_or_else(|_| err_json("run_decompile_json panic"))
}

#[no_mangle]
pub unsafe extern "C" fn runidbg_string_free(s: *mut c_char) {
    if !s.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            let _ = CString::from_raw(s);
        }));
    }
}
