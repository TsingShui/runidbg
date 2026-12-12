mod batch_diff;
mod crypto_export;
mod decode_cache;
mod diff_calltree;
mod query_reconstruct;
mod types;

pub use batch_diff::{
    batch_diff_traces, BatchDiffByteClass, BatchDiffByteStat, BatchDiffOptions, BatchDiffReport,
};
pub(crate) use decode_cache::DecodedInsnCache;
pub use types::{
    resolve_sibling_ext_path, CallTreeNode, CryptoHitGroup, DiffTaintByteSpan, DiffTaintReport,
    MemPatternHit, TraceDiffEntry, TraceDiffSummary, TraceQueryHit, TraceThreadEntry,
};

use std::fs::File;
use std::mem::size_of;
use std::path::Path;
use std::ptr;

use memmap2::Mmap;

use crate::error::{EmuError, EmuResult};
use crate::tracer::analysis::{
    decode_modules_meta, identify_trace_functions, resolve_addr_in_modules,
    resolve_sibling_modules_path, scan_trace_strings, FuncIdentifyOptions, FuncIdentifyReport,
    ResolvedAddr, StringScanOptions, SymbolResolver, TraceModuleInfo, TraceStringHit,
};
use crate::tracer::archive::{discover_thread_dir, thread_entry_has_ext, TraceArchive};
use crate::tracer::record::{
    format_ascii_hint, format_ext_record, format_reg_name, ExtKind, ExtRecord, HleTraceEvent,
    TraceRecord,
};

use types::TraceBuffer;

/// 离线零拷贝 Trace 读取器（同时透明支持 `.idx`/`.ext`、多线程目录与单文件压缩 `.rtrace` v1/v2 归档）
pub struct TraceReader {
    idx_buf: TraceBuffer,
    idx_count: usize,
    ext_buf: Option<TraceBuffer>,
    ext_count: usize,
    ext_monotonic: bool,
    recorded_level_tag: u8,
    missing_ext: bool,
    from_archive: bool,
    archive_base_addr: Option<u64>,
    archive_note: Option<String>,
    modules: Vec<TraceModuleInfo>,
}

const fn assert_reader_send_sync<T: Send + Sync>() {}
const _: () = assert_reader_send_sync::<TraceReader>();

fn map_file_or_empty(path: &Path) -> EmuResult<TraceBuffer> {
    let file = File::open(path)?;
    if file.metadata()?.len() == 0 {
        return Ok(TraceBuffer::Owned(Vec::new()));
    }
    // SAFETY: 离线只读映射
    Ok(TraceBuffer::Mmap(unsafe { Mmap::map(&file)? }))
}

impl TraceReader {
    /// 打开 `trace.idx`（及可选 `trace.ext`）、多线程 Trace 目录或单文件压缩 `.rtrace` v1/v2 归档（按 `RTRC` 魔数自动识别）
    pub fn open(idx_path: impl AsRef<Path>, ext_path: Option<&Path>) -> EmuResult<Self> {
        let idx_path = idx_path.as_ref();
        if idx_path.is_dir() {
            return Self::open_with_tid(idx_path, ext_path, None);
        }
        let (idx_buf, ext_buf, from_archive, archive_base_addr, archive_note, modules) =
            if TraceArchive::is_rtrace_file(idx_path) {
                let (idx_bytes, ext_bytes_opt, info) = TraceArchive::load_buffers(idx_path)?;
                // 若调用方显式指定了外部 ext_path，则允许其覆盖归档内置 .ext（并严格校验文件可读）
                let ext_buf = if let Some(ep) = ext_path {
                    Some(map_file_or_empty(ep)?)
                } else {
                    ext_bytes_opt.map(TraceBuffer::Owned)
                };
                let base_opt = (info.base_addr != 0).then_some(info.base_addr);
                (
                    TraceBuffer::Owned(idx_bytes),
                    ext_buf,
                    true,
                    base_opt,
                    info.note,
                    info.modules,
                )
            } else {
                let idx_buf = map_file_or_empty(idx_path)?;
                let ext_buf = match ext_path {
                    Some(ep) => Some(map_file_or_empty(ep)?),
                    None => None,
                };
                let modules = resolve_sibling_modules_path(idx_path)
                    .and_then(|mp| std::fs::read_to_string(mp).ok())
                    .map(|s| decode_modules_meta(&s))
                    .unwrap_or_default();
                (idx_buf, ext_buf, false, None, None, modules)
            };

        Ok(Self::from_buffers(
            idx_buf,
            ext_buf,
            from_archive,
            archive_base_addr,
            archive_note,
            modules,
        ))
    }

    /// 打开多线程目录（含 `threads.json`）、`.rtrace` v2 多线程归档、`.rtrace` v1 归档或裸 `.idx` 文件中的指定线程
    pub fn open_with_tid(
        path: impl AsRef<Path>,
        ext_path: Option<&Path>,
        tid: Option<u64>,
    ) -> EmuResult<Self> {
        let path = path.as_ref();
        if path.is_dir() {
            let (_, discovered) = discover_thread_dir(path)?;
            if discovered.is_empty() {
                return Err(EmuError::Io(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("目录 {} 中未找到任何线程 Trace 文件", path.display()),
                )));
            }
            let target = match tid {
                None => &discovered[0],
                Some(want) => discovered.iter().find(|d| d.tid == want).ok_or_else(|| {
                    EmuError::Io(std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        format!("目录 {} 中未找到线程 tid={want}", path.display()),
                    ))
                })?,
            };
            let chosen_ext = ext_path.or(target.ext_path.as_deref());
            return Self::open(&target.idx_path, chosen_ext);
        }

        if TraceArchive::is_rtrace_file(path) {
            let (idx_bytes, ext_bytes_opt, info) = TraceArchive::load_thread_buffers(path, tid)?;
            let ext_buf = if let Some(ep) = ext_path {
                Some(map_file_or_empty(ep)?)
            } else {
                ext_bytes_opt.map(TraceBuffer::Owned)
            };
            let base_opt = (info.base_addr != 0).then_some(info.base_addr);
            return Ok(Self::from_buffers(
                TraceBuffer::Owned(idx_bytes),
                ext_buf,
                true,
                base_opt,
                info.note,
                info.modules,
            ));
        }

        if let Some(want) = tid {
            if want != 0 {
                return Err(EmuError::Io(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("单线程 .idx 文件仅包含主线程 tid=0，未找到 tid={want}"),
                )));
            }
        }
        Self::open(path, ext_path)
    }

    /// 列出多线程目录、`.rtrace` v2/v1 归档或单文件 `.idx` 中的全部可用线程列表
    pub fn list_threads(path: impl AsRef<Path>) -> EmuResult<Vec<TraceThreadEntry>> {
        let path = path.as_ref();
        if path.is_dir() {
            let (_, discovered) = discover_thread_dir(path)?;
            let mut out = Vec::with_capacity(discovered.len());
            for d in discovered {
                let total_insns = match d.total_insns_hint {
                    Some(v) => v,
                    None => {
                        let buf = map_file_or_empty(&d.idx_path)?;
                        let slots = buf.len() / size_of::<TraceRecord>();
                        let mut cnt = 0u64;
                        for i in 0..slots {
                            let rec = read_packed::<TraceRecord>(&buf, i);
                            if rec.pc == 0 && rec.opcode == 0 {
                                break;
                            }
                            cnt += 1;
                        }
                        cnt
                    }
                };
                out.push(TraceThreadEntry {
                    tid: d.tid,
                    total_insns,
                    has_ext: d.ext_path.is_some(),
                    idx_path: Some(d.idx_path),
                    ext_path: d.ext_path,
                });
            }
            return Ok(out);
        }

        if TraceArchive::is_rtrace_file(path) {
            let info = TraceArchive::inspect(path)?;
            if info.is_multi_thread {
                return Ok(info
                    .threads
                    .iter()
                    .map(|t| TraceThreadEntry {
                        tid: t.tid,
                        total_insns: t.total_insns,
                        has_ext: thread_entry_has_ext(t, info.has_ext, info.compressed),
                        idx_path: None,
                        ext_path: None,
                    })
                    .collect());
            }
            return Ok(vec![TraceThreadEntry {
                tid: 0,
                total_insns: info.idx_insns as u64,
                has_ext: info.has_ext,
                idx_path: None,
                ext_path: None,
            }]);
        }

        let buf = map_file_or_empty(path)?;
        let slots = buf.len() / size_of::<TraceRecord>();
        let mut cnt = 0u64;
        for i in 0..slots {
            let rec = read_packed::<TraceRecord>(&buf, i);
            if rec.pc == 0 && rec.opcode == 0 {
                break;
            }
            cnt += 1;
        }
        let ext_path = resolve_sibling_ext_path(path);
        Ok(vec![TraceThreadEntry {
            tid: 0,
            total_insns: cnt,
            has_ext: ext_path.is_some(),
            idx_path: Some(path.to_path_buf()),
            ext_path,
        }])
    }

    /// 直接从内存 `TraceRecord` / `ExtRecord` 切片构造离线读取器（零临时文件，适用于 `InMemory` 单线程或每线程追踪）
    pub fn from_records(
        records: &[TraceRecord],
        ext_records: Option<&[ExtRecord]>,
        modules: Vec<TraceModuleInfo>,
    ) -> Self {
        let idx_bytes = if records.is_empty() {
            Vec::new()
        } else {
            // SAFETY: TraceRecord 为 #[repr(C, packed)] 定长 POD 结构，无填充字节
            unsafe {
                std::slice::from_raw_parts(
                    records.as_ptr() as *const u8,
                    std::mem::size_of_val(records),
                )
            }
            .to_vec()
        };
        let ext_buf = ext_records.map(|exts| {
            if exts.is_empty() {
                TraceBuffer::Owned(Vec::new())
            } else {
                // SAFETY: ExtRecord 为 #[repr(C, packed)] 定长 POD 结构，无填充字节
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        exts.as_ptr() as *const u8,
                        std::mem::size_of_val(exts),
                    )
                }
                .to_vec();
                TraceBuffer::Owned(bytes)
            }
        });
        Self::from_buffers(
            TraceBuffer::Owned(idx_bytes),
            ext_buf,
            false,
            None,
            None,
            modules,
        )
    }

    fn from_buffers(
        idx_buf: TraceBuffer,
        ext_buf: Option<TraceBuffer>,
        from_archive: bool,
        archive_base_addr: Option<u64>,
        archive_note: Option<String>,
        modules: Vec<TraceModuleInfo>,
    ) -> Self {
        let total_idx_slots = idx_buf.len() / size_of::<TraceRecord>();

        let mut idx_count = 0usize;
        for i in 0..total_idx_slots {
            let rec = read_packed::<TraceRecord>(&idx_buf, i);
            let pc = rec.pc;
            let op = rec.opcode;
            if pc == 0 && op == 0 {
                break;
            }
            idx_count += 1;
        }

        let (ext_count, ext_monotonic) = if let Some(ref eb) = ext_buf {
            let total_ext_slots = eb.len() / size_of::<ExtRecord>();
            let mut count = 0usize;
            let mut monotonic = true;
            let mut prev_seq = 0u32;
            for i in 0..total_ext_slots {
                let rec = read_packed::<ExtRecord>(eb, i);
                if rec.kind == 0 {
                    break;
                }
                let seq = rec.seq_low32;
                if count > 0 && seq < prev_seq {
                    monotonic = false;
                }
                prev_seq = seq;
                count += 1;
            }
            (count, monotonic)
        } else {
            (0, true)
        };

        let recorded_level_tag = if idx_count > 0 {
            read_packed::<TraceRecord>(&idx_buf, 0)._reserved[1]
        } else {
            0
        };
        let has_any_ext_flag = ext_buf.is_none()
            && matches!(recorded_level_tag, 0 | 3)
            && (0..idx_count.min(4096))
                .any(|i| (read_packed::<TraceRecord>(&idx_buf, i)._reserved[0] & 1) != 0);
        let missing_ext = ext_buf.is_none() && (recorded_level_tag == 3 || has_any_ext_flag);

        Self {
            idx_buf,
            idx_count,
            ext_buf,
            ext_count,
            ext_monotonic,
            recorded_level_tag,
            missing_ext,
            from_archive,
            archive_base_addr,
            archive_note,
            modules,
        }
    }

    pub(crate) fn set_modules_if_empty(&mut self, modules: Vec<TraceModuleInfo>) {
        if self.modules.is_empty() && !modules.is_empty() {
            self.modules = modules;
        }
    }

    /// 返回 `.rtrace` 归档内置的 `note` 元信息（普通 `.idx` 返回 `None`）
    pub fn archive_note(&self) -> Option<&str> {
        self.archive_note.as_deref()
    }

    /// 返回录制时捕获的多模块基址表（来自 `.rtrace` 元数据或同级 `.modules` 伴生文件）
    pub fn modules(&self) -> &[TraceModuleInfo] {
        &self.modules
    }

    /// 解析指令地址对应的模块与偏移（优先多模块表，未命中时回退 `fallback_base` / 归档 `base_addr`）
    pub fn resolve_addr(&self, pc: u64, fallback_base: u64) -> Option<ResolvedAddr> {
        let base = if fallback_base != 0 {
            fallback_base
        } else {
            self.archive_base_addr.unwrap_or(0)
        };
        resolve_addr_in_modules(&self.modules, pc, base)
    }

    /// 格式化为紧凑位置标签（如 `libfoo.so+0x1234` 或 `+0x1234`）
    pub fn format_addr_tag(&self, pc: u64, fallback_base: u64) -> Option<String> {
        self.resolve_addr(pc, fallback_base)
            .map(|r| r.format_short())
    }

    /// 返回 `seq_low32 <= max_seq` 的扩展流记录条数上界（供流式扫描零分配遍历 `.ext`）
    pub fn ext_len_up_to(&self, max_seq: Option<u32>) -> usize {
        if self.ext_buf.is_none() {
            return 0;
        }
        max_seq
            .map(|hi| self.ext_end_index_for_seq(hi))
            .unwrap_or(self.ext_count)
    }

    /// 自动重放 `.ext` 访存/HLE 影子内存，扫描 Trace 生命周期内出现的所有可读字符串
    pub fn scan_strings(&self, opts: &StringScanOptions) -> Vec<TraceStringHit> {
        scan_trace_strings(self, opts)
    }

    /// 识别 Trace 中的函数边界、调用统计、ELF 符号、JNIEnv/HLE 外部接口与密码学标签
    pub fn identify_functions(
        &self,
        opts: &FuncIdentifyOptions,
    ) -> EmuResult<(FuncIdentifyReport, SymbolResolver)> {
        identify_trace_functions(self, opts)
    }

    /// 是否已加载 `.ext` 扩展流（包括外部 `.ext` 文件或 `.rtrace` 归档内嵌 `.ext`）
    pub const fn has_ext(&self) -> bool {
        self.ext_buf.is_some()
    }

    /// 是否来自单文件 `.rtrace` 压缩归档
    pub const fn is_archive(&self) -> bool {
        self.from_archive
    }

    /// 若打开的是打包时记录了 `--base` 的 `.rtrace` 归档，返回其保存的模块基址
    pub const fn archive_base_addr(&self) -> Option<u64> {
        self.archive_base_addr
    }

    /// 若 `.idx` 录制于 `Full` 级别（或带扩展流标记）但未加载到伴生 `.ext` 文件，返回 `true`
    pub const fn missing_ext_warning(&self) -> bool {
        self.missing_ext
    }

    /// 返回 `.idx` 首条记录写入的录制级别名称（兼容旧版 `.idx` 时返回 `None`）
    pub const fn recorded_level_name(&self) -> Option<&'static str> {
        match self.recorded_level_tag {
            1 => Some("fast"),
            2 => Some("reg_delta"),
            3 => Some("full"),
            _ => None,
        }
    }

    pub const fn len(&self) -> usize {
        self.idx_count
    }

    pub const fn is_empty(&self) -> bool {
        self.idx_count == 0
    }

    pub const fn ext_len(&self) -> usize {
        self.ext_count
    }

    pub fn get(&self, index: usize) -> Option<TraceRecord> {
        if index < self.idx_count {
            Some(read_packed::<TraceRecord>(&self.idx_buf, index))
        } else {
            None
        }
    }

    pub fn get_ext(&self, index: usize) -> Option<ExtRecord> {
        let buf = self.ext_buf.as_ref()?;
        if index < self.ext_count {
            Some(read_packed::<ExtRecord>(buf, index))
        } else {
            None
        }
    }

    /// 按指令序号查找所有关联的扩展事件（单调序列自动走二分查找）
    pub fn ext_for_seq(&self, seq_low32: u32) -> Vec<ExtRecord> {
        let Some(mmap) = self.ext_buf.as_ref() else {
            return Vec::new();
        };
        if self.ext_count == 0 {
            return Vec::new();
        }
        if self.ext_monotonic {
            let mut lo = 0usize;
            let mut hi = self.ext_count;
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                let s = read_packed::<ExtRecord>(mmap, mid).seq_low32;
                if s < seq_low32 {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            let mut out = Vec::new();
            let mut i = lo;
            while i < self.ext_count {
                let rec = read_packed::<ExtRecord>(mmap, i);
                if rec.seq_low32 != seq_low32 {
                    break;
                }
                out.push(rec);
                i += 1;
            }
            return out;
        }
        let mut out = Vec::new();
        for i in 0..self.ext_count {
            let rec = read_packed::<ExtRecord>(mmap, i);
            if rec.seq_low32 == seq_low32 {
                out.push(rec);
            }
        }
        out
    }

    /// 获取指令 `idx` **执行后**产生的寄存器变更列表（修正 Unicorn pre-exec hook 1 条指令偏移）
    ///
    /// Unicorn 的 `hook_code` 在指令执行前触发，因此第 `idx+1` 条记录中的 `reg_delta`
    /// （以及 `ext` 中 `seq == rec[idx+1].seq_low32` 的 `RegDeltaExtra`）才是指令 `idx` 的执行结果。
    pub fn reg_deltas_for(&self, idx: usize) -> Vec<(u8, u64)> {
        let Some(cur) = self.get(idx) else {
            return Vec::new();
        };
        let Some(next) = self.get(idx + 1) else {
            return Vec::new();
        };
        if next.seq_low32 != cur.seq_low32.wrapping_add(1) {
            return Vec::new();
        }
        let mut out = Vec::new();
        let pid = next.primary_reg_id;
        let pval = next.primary_reg_val;
        if pid != 0xFF {
            out.push((pid, pval));
        }
        if (next._reserved[0] & 1) != 0 {
            for ext in self.ext_for_seq(next.seq_low32) {
                if ext.kind == ExtKind::RegDeltaExtra as u8 {
                    out.push((ext.size_or_reg, ext.value));
                }
            }
        }
        out
    }

    /// 读取首条指令（`idx == 0`）记录的入口初始寄存器快照（仅当录制器启用了 `set_record_entry_regs(true)` 时非空）
    pub fn initial_reg_snapshot(&self) -> Vec<(u8, u64)> {
        let Some(first) = self.get(0) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        let pid = first.primary_reg_id;
        let pval = first.primary_reg_val;
        if pid != 0xFF {
            out.push((pid, pval));
        }
        if (first._reserved[0] & 1) != 0 {
            for ext in self.ext_for_seq(first.seq_low32) {
                if ext.kind == ExtKind::RegDeltaExtra as u8 {
                    out.push((ext.size_or_reg, ext.value));
                }
            }
        }
        out
    }

    /// 获取指令 `idx` 自身产生的内存读写事件（过滤掉 `RegDeltaExtra`、HLE 伴随记录及 HLE 合成载荷写）
    pub fn mem_events_for(&self, idx: usize) -> Vec<ExtRecord> {
        let Some(rec) = self.get(idx) else {
            return Vec::new();
        };
        self.ext_for_seq(rec.seq_low32)
            .into_iter()
            .filter(|e| {
                e.kind == ExtKind::MemRead as u8
                    || (e.kind == ExtKind::MemWrite as u8
                        && e._pad[0] != crate::tracer::record::EXT_MEM_FLAG_FROM_HLE)
            })
            .collect()
    }

    /// 获取指令 `idx` 关联的 HLE 合成 `MemWrite` 载荷记录（`memcpy`/`memmove`/`memset` 写入的真实字节）
    pub fn hle_mem_writes_for(&self, idx: usize) -> Vec<ExtRecord> {
        let Some(rec) = self.get(idx) else {
            return Vec::new();
        };
        self.ext_for_seq(rec.seq_low32)
            .into_iter()
            .filter(|e| {
                e.kind == ExtKind::MemWrite as u8
                    && e._pad[0] == crate::tracer::record::EXT_MEM_FLAG_FROM_HLE
            })
            .collect()
    }

    /// 解码一组连续 `ExtRecord` 中的全部 HLE 内存/分配事件（严格校验 `HleMemcpy + HleMeta` 的 `seq` 与 `addr` 配对）
    fn decode_hle_slice(recs: &[ExtRecord]) -> Vec<HleTraceEvent> {
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < recs.len() {
            let rec = recs[i];
            let seq = rec.seq_low32;
            let pc = rec.pc;
            let addr = rec.addr;
            let val = rec.value;
            let sr = rec.size_or_reg;
            match ExtKind::from_u8(rec.kind) {
                Some(ExtKind::HleMemcpy) => {
                    let op = match sr {
                        1 => "memmove",
                        2 => "realloc_copy",
                        _ => "memcpy",
                    };
                    let mut len = 0u64;
                    if i + 1 < recs.len() && is_matching_hle_meta(rec, recs[i + 1]) {
                        len = recs[i + 1].value;
                        i += 1;
                    }
                    out.push(HleTraceEvent {
                        seq_low32: seq,
                        op,
                        dst: addr,
                        src: val,
                        len,
                        pc,
                    });
                }
                Some(ExtKind::HleMemset) => {
                    let op = match rec._pad[0] {
                        1 => "bzero",
                        2 => "calloc_zero",
                        _ => "memset",
                    };
                    out.push(HleTraceEvent {
                        seq_low32: seq,
                        op,
                        dst: addr,
                        src: sr as u64,
                        len: val,
                        pc,
                    });
                }
                Some(ExtKind::HleMalloc) => {
                    let op = match sr {
                        1 => "calloc",
                        2 => "realloc",
                        3 => "posix_memalign",
                        _ => "malloc",
                    };
                    out.push(HleTraceEvent {
                        seq_low32: seq,
                        op,
                        dst: addr,
                        src: 0,
                        len: val,
                        pc,
                    });
                }
                Some(ExtKind::HleFree) => {
                    out.push(HleTraceEvent {
                        seq_low32: seq,
                        op: "free",
                        dst: addr,
                        src: 0,
                        len: 0,
                        pc,
                    });
                }
                Some(ExtKind::HleSource) => {
                    let op = match sr {
                        0 => "rand",
                        1 => "arc4random",
                        2 => "lrand48",
                        3 => "time",
                        4 => "getrandom",
                        5 => "gettimeofday",
                        6 => "clock_gettime",
                        7 => "srand",
                        _ => "hle_source",
                    };
                    let mut hlen = u64::from(rec._pad[0]);
                    if i + 1 < recs.len()
                        && recs[i + 1].kind == ExtKind::HleMeta as u8
                        && is_matching_hle_meta(rec, recs[i + 1])
                    {
                        hlen = recs[i + 1].value;
                        i += 1;
                    }
                    out.push(HleTraceEvent {
                        seq_low32: seq,
                        op,
                        dst: addr,
                        src: val,
                        len: hlen,
                        pc,
                    });
                }
                _ => {}
            }
            i += 1;
        }
        out
    }

    /// 枚举 `trace.ext` 中全部结构化 HLE 内存/分配事件（`memcpy`/`memmove`/`memset`/`malloc`/`free`）
    pub fn hle_events(&self) -> Vec<HleTraceEvent> {
        let Some(mmap) = self.ext_buf.as_ref() else {
            return Vec::new();
        };
        let mut raw = Vec::new();
        for i in 0..self.ext_count {
            let rec = read_packed::<ExtRecord>(mmap, i);
            if matches!(
                ExtKind::from_u8(rec.kind),
                Some(
                    ExtKind::HleMemcpy
                        | ExtKind::HleMemset
                        | ExtKind::HleMalloc
                        | ExtKind::HleFree
                        | ExtKind::HleMeta
                        | ExtKind::HleSource
                )
            ) {
                raw.push(rec);
            }
        }
        Self::decode_hle_slice(&raw)
    }

    /// 获取指令 `idx` 关联的全部 HLE 事件及其紧随其后的合成 `MemWrite` 载荷（严格保留同 `seq` 内多 HLE 时序）
    pub(crate) fn hle_events_with_writes_for(
        &self,
        idx: usize,
    ) -> Vec<(HleTraceEvent, Vec<ExtRecord>)> {
        let Some(rec) = self.get(idx) else {
            return Vec::new();
        };
        let recs = self.ext_for_seq(rec.seq_low32);
        let mut out: Vec<(HleTraceEvent, Vec<ExtRecord>)> = Vec::new();
        let mut i = 0usize;
        while i < recs.len() {
            let r = recs[i];
            let kind = ExtKind::from_u8(r.kind);
            if matches!(
                kind,
                Some(
                    ExtKind::HleMemcpy
                        | ExtKind::HleMemset
                        | ExtKind::HleMalloc
                        | ExtKind::HleFree
                        | ExtKind::HleSource
                )
            ) {
                let mut end = i + 1;
                if matches!(kind, Some(ExtKind::HleMemcpy | ExtKind::HleSource))
                    && end < recs.len()
                    && recs[end].kind == ExtKind::HleMeta as u8
                    && recs[end].seq_low32 == r.seq_low32
                    && recs[end].addr == r.addr
                {
                    end += 1;
                }
                let decoded = Self::decode_hle_slice(&recs[i..end]);
                let mut synth = Vec::new();
                while end < recs.len()
                    && recs[end].kind == ExtKind::MemWrite as u8
                    && recs[end]._pad[0] == crate::tracer::record::EXT_MEM_FLAG_FROM_HLE
                    && recs[end].seq_low32 == r.seq_low32
                {
                    synth.push(recs[end]);
                    end += 1;
                }
                if let Some(ev) = decoded.into_iter().next() {
                    out.push((ev, synth));
                }
                i = end;
            } else {
                i += 1;
            }
        }
        out
    }

    /// 获取指令 `idx` 关联的全部 HLE 内存/分配事件
    pub fn hle_events_for(&self, idx: usize) -> Vec<HleTraceEvent> {
        let Some(rec) = self.get(idx) else {
            return Vec::new();
        };
        let exts = self.ext_for_seq(rec.seq_low32);
        Self::decode_hle_slice(&exts)
    }

    /// 获取指令记录 `rec` 产生的 NEON/SIMD (`Q0..=Q31`) 寄存器增量列表 `(reg_idx, value_u128)`
    pub fn simd_deltas_for(&self, rec: &TraceRecord) -> Vec<(u8, u128)> {
        if (rec._reserved[0] & 1) == 0 {
            return Vec::new();
        }
        let seq = rec.seq_low32;
        let mut out = Vec::new();
        for ext in self.ext_for_seq(seq) {
            if ext.kind == ExtKind::SimdRegDelta as u8 {
                let lo = ext.addr;
                let hi = ext.value;
                let val = u128::from(lo) | (u128::from(hi) << 64);
                out.push((ext.size_or_reg, val));
            }
        }
        out
    }

    /// 获取指令记录 `rec` 产生的 `PSTATE.NZCV` 条件标志位增量值（高 4 位 `val & 0xF000_0000`）
    pub fn nzcv_delta_for(&self, rec: &TraceRecord) -> Option<u32> {
        if (rec._reserved[0] & 1) == 0 {
            return None;
        }
        let seq = rec.seq_low32;
        for ext in self.ext_for_seq(seq) {
            if ext.kind == ExtKind::NzcvDelta as u8 {
                return Some((ext.value & 0xF000_0000) as u32);
            }
        }
        None
    }

    /// 获取指令 `idx` 关联的全部格式化扩展行（含 `[MEM R/W]`、`[SIMD]`、`[NZCV]` 与合并后的 `[HLE ...]`）
    pub fn mem_and_hle_lines_for(&self, idx: usize) -> Vec<String> {
        let mut lines: Vec<String> = self
            .mem_events_for(idx)
            .into_iter()
            .map(|e| format_ext_record(&e))
            .collect();
        if let Some(rec) = self.get(idx) {
            if (rec._reserved[0] & 1) != 0 {
                for ext in self.ext_for_seq(rec.seq_low32) {
                    if ext.kind == ExtKind::SimdRegDelta as u8
                        || ext.kind == ExtKind::NzcvDelta as u8
                    {
                        lines.push(format_ext_record(&ext));
                    }
                }
            }
        }
        for h in self.hle_events_for(idx) {
            lines.push(h.format_line());
        }
        lines
    }

    /// 使用函数局部 `DecodedInsnCache` 离线反汇编并格式化 `[start, start + limit)` 区间（含 GPR/SIMD/NZCV/MEM/HLE 扩展行）
    pub fn dump(&self, start: usize, limit: usize, show_opcode: bool) -> String {
        use std::fmt::Write as _;
        if start >= self.idx_count || limit == 0 {
            return String::new();
        }
        let end = start.saturating_add(limit).min(self.idx_count);
        let mut cache = DecodedInsnCache::new();
        let mut out = String::with_capacity((end - start).min(4096) * 80);
        for idx in start..end {
            let Some(rec) = self.get(idx) else {
                break;
            };
            let pc = rec.pc;
            let op = rec.opcode;
            let deltas = self.reg_deltas_for(idx);
            let primary = deltas.first().copied();
            let line = cache.format_instruction_with_options(pc, op, primary, show_opcode);
            let _ = writeln!(out, "#{idx:06} {line}");
            for &(reg_id, reg_val) in deltas.iter().skip(1) {
                let name = format_reg_name(reg_id);
                let hint = format_ascii_hint(reg_val, 8).unwrap_or_default();
                let _ = writeln!(out, "    [REG] {name} <- 0x{reg_val:016x}{hint}");
            }
            if self.has_ext() {
                for ext_line in self.mem_and_hle_lines_for(idx) {
                    let _ = writeln!(out, "{ext_line}");
                }
            }
        }
        out
    }
}

#[inline]
fn is_matching_hle_meta(rec: ExtRecord, next: ExtRecord) -> bool {
    let rec_seq = rec.seq_low32;
    let next_seq = next.seq_low32;
    let rec_addr = rec.addr;
    let next_addr = next.addr;
    next.kind == ExtKind::HleMeta as u8 && next_seq == rec_seq && next_addr == rec_addr
}

#[inline]
fn range_overlaps_u128(a_start: u64, a_len: u64, b_start: u64, b_len: u64) -> bool {
    let a0 = a_start as u128;
    let a1 = a0 + a_len as u128;
    let b0 = b_start as u128;
    let b1 = b0 + b_len as u128;
    a0 < b1 && b0 < a1
}

#[inline]
fn read_packed<T: Copy>(buf: &[u8], index: usize) -> T {
    let offset = index
        .checked_mul(size_of::<T>())
        .expect("trace record index overflow");
    let end = offset
        .checked_add(size_of::<T>())
        .expect("trace record offset overflow");
    assert!(end <= buf.len(), "trace record read out of bounds");
    // SAFETY: 已在 release 与 debug 模式下显式校验 end <= buf.len()
    unsafe { ptr::read_unaligned(buf.as_ptr().add(offset) as *const T) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_decoded_insn_cache_hits_misses_and_smc_overwrite() {
        let mut cache = DecodedInsnCache::new();
        let pc = 0x40_1000u64;
        // ADD x0, x1, x2 => 0x8B02_0020
        let add_op = 0x8B02_0020u32;
        assert!(cache.decode(add_op, pc).is_some());
        let d1 = cache.disasm(add_op, pc).to_string();
        assert!(d1.starts_with("add"), "unexpected disasm: {d1}");
        // Repeated call hits cache
        assert_eq!(cache.disasm(add_op, pc), d1);
        assert_eq!(cache.gpr_write_mask_x0_30(add_op, pc), 1u32 << 0);

        // Same PC with different opcode (SMC): cache must invalidate slot and decode new insn
        // SUB x5, x6, x7 => 0xCB07_00C5
        let sub_op = 0xCB07_00C5u32;
        let d2 = cache.disasm(sub_op, pc).to_string();
        assert!(d2.starts_with("sub"), "unexpected SMC disasm: {d2}");
        assert_eq!(cache.gpr_write_mask_x0_30(sub_op, pc), 1u32 << 5);

        let line = cache.format_instruction_with_options(pc, sub_op, Some((5, 0x1234)), true);
        assert!(line.contains("[cb0700c5]"));
        assert!(line.contains("X5 <- 0x0000000000001234"));
    }
}
