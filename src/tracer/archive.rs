//! 单文件压缩 `.rtrace` Trace 归档容器（纯 Rust、零新增依赖、基于 `flate2`）
//!
//! 解决 `.idx` 与 `.ext` 分离存储时拷贝/分享容易遗漏伴生 `.ext`、以及预分配 mmap 尾部全零填充占用数十 MB 的痛点：
//! - 打包时自动裁剪 `.idx`/`.ext` 尾部未使用的零槽位，再通过 Deflate 压缩为单个 `.rtrace` 文件；
//! - 64 字节固定小端文件头内含 `header_crc32`、`idx_crc32`、`ext_crc32`、精确原始/压缩长度与可选模块基址；
//! - 解压阶段严格校验文件总长、头部与数据 CRC32，并对流式解压实施上限拦截（免疫 zip-bomb / OOM）；
//! - [`crate::tracer::TraceReader::open`] 自动嗅探 `RTRC` 魔数透明加载 `.rtrace`，无需手动解包即可供全部离线命令/JS/MCP 使用。

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::ptr;
use std::time::{SystemTime, UNIX_EPOCH};

use flate2::read::DeflateDecoder;
use flate2::write::DeflateEncoder;
use flate2::{Compression, Crc};
use memmap2::Mmap;

use crate::error::{EmuError, EmuResult};
use crate::tracer::analysis::{
    decode_modules_meta, encode_modules_meta, resolve_sibling_modules_path, TraceModuleInfo,
};
use crate::tracer::record::{ExtRecord, TraceRecord};

/// `.rtrace` 单文件归档魔数
pub const RTRACE_MAGIC: [u8; 4] = *b"RTRC";
/// `.rtrace` v1 单线程容器格式版本号
pub const RTRACE_VERSION: u16 = 1;
/// `.rtrace` v2 多线程容器格式版本号
pub const RTRACE_VERSION_MULTI: u16 = 2;
/// 固定文件头大小（字节）
pub const RTRACE_HEADER_SIZE: usize = 64;
/// v2 线程 TOC 头部大小（`thread_count: u32` + `toc_crc32: u32`）
const RTRACE_V2_TOC_HEADER_SIZE: usize = 8;
/// v2 线程 TOC 单项固定大小（字节）
const RTRACE_V2_TOC_ENTRY_SIZE: usize = 64;
/// v2 归档允许的最大线程数上限（防止畸形文件头 OOM）
const MAX_RTRACE_THREADS: usize = 4096;

/// 标志位：归档内包含 `.ext` 扩展访存/HLE 流
pub const RTRACE_FLAG_HAS_EXT: u16 = 1 << 0;
/// 标志位：载荷经 raw Deflate 压缩（未置位则为原始存储）
pub const RTRACE_FLAG_DEFLATE: u16 = 1 << 1;
/// 标志位：v2 多线程归档（含线程 TOC 与每线程独立 `.idx`/`.ext` 流）
pub const RTRACE_FLAG_MULTI_THREAD: u16 = 1 << 2;

/// 元数据块最大字节数（64 KiB）
pub const MAX_RTRACE_META_LEN: usize = 64 * 1024;
/// 单个流（`.idx` 或 `.ext`）解压上限（1 GiB，防止 zip-bomb 耗尽内存）
pub const MAX_RTRACE_RAW_STREAM_BYTES: u64 = 1024 * 1024 * 1024;

/// `.rtrace` 打包选项
#[derive(Debug, Clone)]
pub struct TraceArchivePackOptions {
    /// 可选模块加载基址（写入文件头后，离线 `stats`/`dump` 可自动作为默认 `--base`）
    pub base_addr: u64,
    /// 可选多模块基址表（写入 `meta["modules"]`，离线自动显示 `libxxx.so+0xoffset`）
    pub modules: Vec<TraceModuleInfo>,
    /// 可选人工备注信息（UTF-8）
    pub note: Option<String>,
    /// Deflate 压缩等级：`0` 为不压缩直接存储，`1..=9` 为 Deflate 压缩（默认 `6`）
    pub compression_level: u32,
}

impl Default for TraceArchivePackOptions {
    fn default() -> Self {
        Self {
            base_addr: 0,
            modules: Vec::new(),
            note: None,
            compression_level: 6,
        }
    }
}

/// `.rtrace` v2 多线程归档中的单线程目录项（TOC Entry）
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceArchiveThreadEntry {
    pub tid: u64,
    pub idx_raw_len: u64,
    pub idx_comp_len: u64,
    pub idx_crc32: u32,
    pub ext_raw_len: u64,
    pub ext_comp_len: u64,
    pub ext_crc32: u32,
    pub total_insns: u64,
    pub ext_records: u64,
}

/// `.rtrace` 归档元信息与压缩统计
#[derive(Debug, Clone)]
pub struct TraceArchiveInfo {
    pub version: u16,
    pub flags: u16,
    pub has_ext: bool,
    pub compressed: bool,
    pub is_multi_thread: bool,
    pub threads: Vec<TraceArchiveThreadEntry>,
    pub base_addr: u64,
    pub modules: Vec<TraceModuleInfo>,
    pub idx_insns: usize,
    pub idx_raw_len: u64,
    pub idx_comp_len: u64,
    pub idx_crc32: u32,
    pub ext_events: usize,
    pub ext_raw_len: u64,
    pub ext_comp_len: u64,
    pub ext_crc32: u32,
    pub archive_file_len: u64,
    pub recorded_level: Option<String>,
    pub note: Option<String>,
    pub meta: BTreeMap<String, String>,
}

/// `TraceArchive::pack_thread_dir` 归档摘要类型别名
pub type TraceArchiveSummary = TraceArchiveInfo;

/// `TraceArchive::load_buffers` / `load_thread_buffers` 加载结果类型别名
pub type LoadedArchiveBuffers = (Vec<u8>, Option<Vec<u8>>, TraceArchiveInfo);

impl TraceArchiveInfo {
    /// 总未压缩有效字节数（`.idx` + `.ext`）
    pub const fn total_raw_bytes(&self) -> u64 {
        self.idx_raw_len.saturating_add(self.ext_raw_len)
    }

    /// 压缩率百分比（`archive / raw * 100`，raw==0 时返回 0.0）
    pub fn ratio_percent(&self) -> f64 {
        let raw = self.total_raw_bytes();
        if raw == 0 {
            0.0
        } else {
            (self.archive_file_len as f64) * 100.0 / (raw as f64)
        }
    }

    /// 生成人类可读的多行摘要
    pub fn format_summary(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "# .rtrace 归档信息 (v{}, compressed={}, has_ext={}, multi_thread={})\n",
            self.version, self.compressed, self.has_ext, self.is_multi_thread
        ));
        if self.is_multi_thread {
            out.push_str(&format!("  线程数量 : {} 个\n", self.threads.len()));
            for t in &self.threads {
                out.push_str(&format!(
                    "    - tid={} insns={} ext={} idx={}B->{}B ext={}B->{}B\n",
                    t.tid,
                    t.total_insns,
                    t.ext_records,
                    t.idx_raw_len,
                    t.idx_comp_len,
                    t.ext_raw_len,
                    t.ext_comp_len
                ));
            }
        }
        if let Some(ref lvl) = self.recorded_level {
            out.push_str(&format!("  录制级别 : {lvl}\n"));
        }
        if self.base_addr != 0 {
            out.push_str(&format!("  模块基址 : 0x{:016x}\n", self.base_addr));
        }
        if !self.modules.is_empty() {
            let list: Vec<String> = self
                .modules
                .iter()
                .map(|m| format!("{}@0x{:x}+0x{:x}", m.name, m.base, m.size))
                .collect();
            out.push_str(&format!("  模块列表 : {}\n", list.join(", ")));
        }
        out.push_str(&format!(
            "  指令流   : {} 条 ({} B -> {} B, crc32=0x{:08x})\n",
            self.idx_insns, self.idx_raw_len, self.idx_comp_len, self.idx_crc32
        ));
        if self.has_ext {
            out.push_str(&format!(
                "  扩展流   : {} 条 ({} B -> {} B, crc32=0x{:08x})\n",
                self.ext_events, self.ext_raw_len, self.ext_comp_len, self.ext_crc32
            ));
        } else {
            out.push_str("  扩展流   : 无\n");
        }
        out.push_str(&format!(
            "  归档体积 : {} B (原始有效 {} B, 占比 {:.1}%)\n",
            self.archive_file_len,
            self.total_raw_bytes(),
            self.ratio_percent()
        ));
        if let Some(ref note) = self.note {
            out.push_str(&format!("  备注     : {note}\n"));
        }
        out
    }
}

/// `.rtrace` 解包结果
#[derive(Debug, Clone)]
pub struct TraceArchiveUnpackResult {
    pub idx_path: PathBuf,
    pub ext_path: Option<PathBuf>,
    pub info: TraceArchiveInfo,
}

/// `.rtrace` 归档打包、检查、透明加载与解包入口
pub struct TraceArchive;

struct ParsedHeader {
    version: u16,
    flags: u16,
    base_addr: u64,
    idx_raw_len: u64,
    idx_comp_len: u64,
    idx_crc32: u32,
    ext_crc32: u32,
    ext_raw_len: u64,
    ext_comp_len: u64,
    meta_len: u32,
}

impl TraceArchive {
    /// 嗅探文件前 4 字节是否为 `.rtrace` 魔数 (`RTRC`)
    pub fn is_rtrace_file(path: impl AsRef<Path>) -> bool {
        let Ok(mut f) = File::open(path) else {
            return false;
        };
        let mut magic = [0u8; 4];
        f.read_exact(&mut magic).is_ok() && magic == RTRACE_MAGIC
    }

    /// 将 `trace.idx`（及可选伴生 `trace.ext`）打包压缩为单文件 `.rtrace` 归档
    pub fn pack(
        idx_path: impl AsRef<Path>,
        ext_path: Option<&Path>,
        out_path: impl AsRef<Path>,
        opts: &TraceArchivePackOptions,
    ) -> EmuResult<TraceArchiveInfo> {
        let idx_path = idx_path.as_ref();
        let out_path = out_path.as_ref();

        if Self::is_rtrace_file(idx_path) {
            return Err(invalid_data("输入文件已是 .rtrace 归档，无需重复打包"));
        }
        if same_path(idx_path, out_path) || ext_path.is_some_and(|ep| same_path(ep, out_path)) {
            return Err(invalid_data("输出 .rtrace 路径不能与输入 .idx/.ext 相同"));
        }

        // 1. 读取并裁剪 .idx 有效区间（去除预分配 mmap 尾部全零槽位）
        let idx_file = File::open(idx_path)?;
        let idx_mmap = if idx_file.metadata()?.len() > 0 {
            // SAFETY: 只读映射
            Some(unsafe { Mmap::map(&idx_file)? })
        } else {
            None
        };
        let idx_slice: &[u8] = idx_mmap.as_deref().unwrap_or(&[]);
        let idx_count = scan_active_idx_count(idx_slice);
        let idx_raw_len = (idx_count * size_of::<TraceRecord>()) as u64;
        if idx_raw_len > MAX_RTRACE_RAW_STREAM_BYTES {
            return Err(invalid_data(format!(
                ".idx 有效体积 {idx_raw_len} 字节超出归档上限 ({MAX_RTRACE_RAW_STREAM_BYTES})"
            )));
        }
        let idx_active = &idx_slice[..idx_raw_len as usize];
        let recorded_level = if idx_count > 0 {
            let tag = read_packed_unaligned::<TraceRecord>(idx_active, 0)._reserved[1];
            match tag {
                1 => Some("fast".to_string()),
                2 => Some("reg_delta".to_string()),
                3 => Some("full".to_string()),
                _ => None,
            }
        } else {
            None
        };

        // 2. 读取并裁剪可选 .ext 有效区间
        let mut ext_mmap_holder: Option<Mmap> = None;
        let has_ext = ext_path.is_some();
        let (ext_count, ext_raw_len) = if let Some(ep) = ext_path {
            let ext_file = File::open(ep)?;
            if ext_file.metadata()?.len() > 0 {
                // SAFETY: 只读映射
                ext_mmap_holder = Some(unsafe { Mmap::map(&ext_file)? });
            }
            let ext_slice: &[u8] = ext_mmap_holder.as_deref().unwrap_or(&[]);
            let cnt = scan_active_ext_count(ext_slice);
            let raw_len = (cnt * size_of::<ExtRecord>()) as u64;
            if raw_len > MAX_RTRACE_RAW_STREAM_BYTES {
                return Err(invalid_data(format!(
                    ".ext 有效体积 {raw_len} 字节超出归档上限 ({MAX_RTRACE_RAW_STREAM_BYTES})"
                )));
            }
            (cnt, raw_len)
        } else {
            (0usize, 0u64)
        };
        let ext_active: &[u8] = match &ext_mmap_holder {
            Some(m) => &m[..ext_raw_len as usize],
            None => &[],
        };

        // 3. 先组装并校验元数据（优先保留命中 base_addr 的主模块，超 64 KiB 上限时自动截断多余模块，避免压缩前白做功）
        let raw_modules: Vec<TraceModuleInfo> = if !opts.modules.is_empty() {
            opts.modules.clone()
        } else if let Some(mp) = resolve_sibling_modules_path(idx_path) {
            fs::read_to_string(&mp)
                .map(|s| decode_modules_meta(&s))
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let (meta, meta_bytes, normalized_mods, clean_note) = build_bounded_archive_meta(
            recorded_level.as_deref(),
            idx_count,
            ext_count,
            idx_path.file_name().and_then(|s| s.to_str()),
            opts.note.as_deref(),
            opts.base_addr,
            raw_modules,
        )?;

        // 4. 计算 CRC32 与压缩载荷
        let level = opts.compression_level.min(9);
        let use_deflate = level > 0;
        let idx_crc32 = crc32_bytes(idx_active);
        let ext_crc32 = if has_ext { crc32_bytes(ext_active) } else { 0 };

        let idx_payload = compress_stream(idx_active, level)?;
        let ext_payload = if has_ext {
            compress_stream(ext_active, level)?
        } else {
            Vec::new()
        };
        // 压缩完毕立即释放输入 mmap，避免与目标文件共享句柄/锁冲突
        drop(idx_mmap);
        drop(ext_mmap_holder);

        // 5. 编码 64B 文件头（header_crc32 同时覆盖 60B 头与 meta_bytes 防元数据篡改）并原子写入目标文件
        let mut flags = 0u16;
        if has_ext {
            flags |= RTRACE_FLAG_HAS_EXT;
        }
        if use_deflate {
            flags |= RTRACE_FLAG_DEFLATE;
        }
        let header = encode_header(
            &ParsedHeader {
                version: RTRACE_VERSION,
                flags,
                base_addr: opts.base_addr,
                idx_raw_len,
                idx_comp_len: idx_payload.len() as u64,
                idx_crc32,
                ext_crc32,
                ext_raw_len,
                ext_comp_len: ext_payload.len() as u64,
                meta_len: meta_bytes.len() as u32,
            },
            &meta_bytes,
        );

        let parent_dir = out_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent_dir)?;

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp_name = format!(".rtrace_tmp_{}_{}.part", std::process::id(), nanos);
        let tmp_path = parent_dir.join(tmp_name);
        let write_res = (|| -> io::Result<()> {
            let tmp_file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)?;
            let mut writer = BufWriter::new(tmp_file);
            writer.write_all(&header)?;
            writer.write_all(&meta_bytes)?;
            writer.write_all(&idx_payload)?;
            if has_ext {
                writer.write_all(&ext_payload)?;
            }
            writer.flush()?;
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(e.into());
        }
        if let Err(e) = fs::rename(&tmp_path, out_path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(e.into());
        }

        let archive_file_len =
            (RTRACE_HEADER_SIZE + meta_bytes.len() + idx_payload.len() + ext_payload.len()) as u64;
        Ok(TraceArchiveInfo {
            version: RTRACE_VERSION,
            flags,
            has_ext,
            compressed: use_deflate,
            is_multi_thread: false,
            threads: Vec::new(),
            base_addr: opts.base_addr,
            modules: normalized_mods,
            idx_insns: idx_count,
            idx_raw_len,
            idx_comp_len: idx_payload.len() as u64,
            idx_crc32,
            ext_events: ext_count,
            ext_raw_len,
            ext_comp_len: ext_payload.len() as u64,
            ext_crc32,
            archive_file_len,
            recorded_level,
            note: clean_note,
            meta,
        })
    }

    /// 直接从内存中的原始 `.idx`（及可选 `.ext`）字节切片裁剪、压缩并编码为完整的 `.rtrace` 归档字节流
    /// （供进程内混合引擎 / Zygisk Companion 直接通过 FD 落盘，无需在沙盒内产生临时 `.idx`/`.ext` 文件）
    pub fn pack_slices_to_vec(
        idx_slice: &[u8],
        ext_slice: Option<&[u8]>,
        source_idx_name: Option<&str>,
        opts: &TraceArchivePackOptions,
    ) -> EmuResult<(Vec<u8>, TraceArchiveInfo)> {
        let idx_count = scan_active_idx_count(idx_slice);
        let idx_raw_len = (idx_count * size_of::<TraceRecord>()) as u64;
        if idx_raw_len > MAX_RTRACE_RAW_STREAM_BYTES {
            return Err(invalid_data(format!(
                ".idx 有效体积 {idx_raw_len} 字节超出归档上限 ({MAX_RTRACE_RAW_STREAM_BYTES})"
            )));
        }
        let idx_active = &idx_slice[..idx_raw_len as usize];
        let recorded_level = if idx_count > 0 {
            let tag = read_packed_unaligned::<TraceRecord>(idx_active, 0)._reserved[1];
            match tag {
                1 => Some("fast".to_string()),
                2 => Some("reg_delta".to_string()),
                3 => Some("full".to_string()),
                _ => None,
            }
        } else {
            None
        };

        let has_ext = ext_slice.is_some();
        let (ext_count, ext_raw_len, ext_active): (usize, u64, &[u8]) = if let Some(es) = ext_slice
        {
            let cnt = scan_active_ext_count(es);
            let raw_len = (cnt * size_of::<ExtRecord>()) as u64;
            if raw_len > MAX_RTRACE_RAW_STREAM_BYTES {
                return Err(invalid_data(format!(
                    ".ext 有效体积 {raw_len} 字节超出归档上限 ({MAX_RTRACE_RAW_STREAM_BYTES})"
                )));
            }
            (cnt, raw_len, &es[..raw_len as usize])
        } else {
            (0usize, 0u64, &[])
        };

        // 先组装并校验元数据大小（超 64 KiB 上限时优先保留 base_addr 所属主模块并截断冗余模块，避免浪费 Deflate 压缩）
        let (meta, meta_bytes, normalized_mods, clean_note) = build_bounded_archive_meta(
            recorded_level.as_deref(),
            idx_count,
            ext_count,
            source_idx_name,
            opts.note.as_deref(),
            opts.base_addr,
            opts.modules.clone(),
        )?;

        let level = opts.compression_level.min(9);
        let use_deflate = level > 0;
        let idx_crc32 = crc32_bytes(idx_active);
        let ext_crc32 = if has_ext { crc32_bytes(ext_active) } else { 0 };

        let idx_payload = compress_stream(idx_active, level)?;
        let ext_payload = if has_ext {
            compress_stream(ext_active, level)?
        } else {
            Vec::new()
        };

        let mut flags = 0u16;
        if has_ext {
            flags |= RTRACE_FLAG_HAS_EXT;
        }
        if use_deflate {
            flags |= RTRACE_FLAG_DEFLATE;
        }
        let header = encode_header(
            &ParsedHeader {
                version: RTRACE_VERSION,
                flags,
                base_addr: opts.base_addr,
                idx_raw_len,
                idx_comp_len: idx_payload.len() as u64,
                idx_crc32,
                ext_crc32,
                ext_raw_len,
                ext_comp_len: ext_payload.len() as u64,
                meta_len: meta_bytes.len() as u32,
            },
            &meta_bytes,
        );

        let total_len =
            RTRACE_HEADER_SIZE + meta_bytes.len() + idx_payload.len() + ext_payload.len();
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&header);
        out.extend_from_slice(&meta_bytes);
        out.extend_from_slice(&idx_payload);
        if has_ext {
            out.extend_from_slice(&ext_payload);
        }

        let info = TraceArchiveInfo {
            version: RTRACE_VERSION,
            flags,
            has_ext,
            compressed: use_deflate,
            is_multi_thread: false,
            threads: Vec::new(),
            base_addr: opts.base_addr,
            modules: normalized_mods,
            idx_insns: idx_count,
            idx_raw_len,
            idx_comp_len: idx_payload.len() as u64,
            idx_crc32,
            ext_events: ext_count,
            ext_raw_len,
            ext_comp_len: ext_payload.len() as u64,
            ext_crc32,
            archive_file_len: total_len as u64,
            recorded_level,
            note: clean_note,
            meta,
        };
        Ok((out, info))
    }

    /// 将多线程 Trace 目录（`threads.json` + `tid_<tid>.idx` + 可选 `tid_<tid>.ext` + 可选 `.modules`）
    /// 打包压缩为单文件 `.rtrace` v2 多线程归档
    pub fn pack_thread_dir(
        dir: impl AsRef<Path>,
        out_path: impl AsRef<Path>,
        opts: &TraceArchivePackOptions,
    ) -> EmuResult<TraceArchiveSummary> {
        let dir = dir.as_ref();
        let out_path = out_path.as_ref();
        if !dir.is_dir() {
            return Err(invalid_data(format!(
                "多线程归档输入路径不是目录: {}",
                dir.display()
            )));
        }

        let (manifest_level, discovered) = discover_thread_dir(dir)?;
        if discovered.is_empty() {
            return Err(invalid_data(format!(
                "目录 {} 中未找到任何线程 Trace 流",
                dir.display()
            )));
        }
        if discovered.len() > MAX_RTRACE_THREADS {
            return Err(invalid_data(format!(
                "线程数 {} 超出 .rtrace v2 安全上限 ({MAX_RTRACE_THREADS})",
                discovered.len()
            )));
        }

        // 收集并去重模块列表（优先使用调用方显式传入的 opts.modules，其次合并目录内伴生 `.modules`）
        let mut raw_modules = opts.modules.clone();
        if raw_modules.is_empty() {
            for d in &discovered {
                if let Some(mp) = resolve_sibling_modules_path(&d.idx_path) {
                    if let Ok(text) = fs::read_to_string(&mp) {
                        for m in decode_modules_meta(&text) {
                            if !raw_modules.iter().any(|ex| ex.base == m.base) {
                                raw_modules.push(m);
                            }
                        }
                    }
                }
            }
        }

        let level = opts.compression_level.min(9);
        let use_deflate = level > 0;

        let mut recorded_level: Option<String> = manifest_level;
        let mut entries: Vec<TraceArchiveThreadEntry> = Vec::with_capacity(discovered.len());
        let mut payloads: Vec<(Vec<u8>, Option<Vec<u8>>)> = Vec::with_capacity(discovered.len());
        let mut total_idx_raw: u64 = 0;
        let mut total_idx_comp: u64 = 0;
        let mut total_ext_raw: u64 = 0;
        let mut total_ext_comp: u64 = 0;
        let mut total_insns: usize = 0;
        let mut total_ext_events: usize = 0;
        let mut any_ext = false;

        for d in &discovered {
            if same_path(&d.idx_path, out_path)
                || d.ext_path
                    .as_ref()
                    .is_some_and(|ep| same_path(ep, out_path))
            {
                return Err(invalid_data("输出 .rtrace 路径不能与输入线程流文件相同"));
            }

            let idx_file = File::open(&d.idx_path)?;
            let idx_mmap = if idx_file.metadata()?.len() > 0 {
                // SAFETY: 只读映射
                Some(unsafe { Mmap::map(&idx_file)? })
            } else {
                None
            };
            let idx_slice: &[u8] = idx_mmap.as_deref().unwrap_or(&[]);
            let idx_count = scan_active_idx_count(idx_slice);
            let idx_raw_len = (idx_count * size_of::<TraceRecord>()) as u64;
            if idx_raw_len > MAX_RTRACE_RAW_STREAM_BYTES {
                return Err(invalid_data(format!(
                    "线程 tid={} 的 .idx 有效体积 {idx_raw_len} 字节超出归档上限",
                    d.tid
                )));
            }
            let idx_active = &idx_slice[..idx_raw_len as usize];
            if recorded_level.is_none() && idx_count > 0 {
                let tag = read_packed_unaligned::<TraceRecord>(idx_active, 0)._reserved[1];
                recorded_level = match tag {
                    1 => Some("fast".to_string()),
                    2 => Some("reg_delta".to_string()),
                    3 => Some("full".to_string()),
                    _ => None,
                };
            }
            let idx_crc32 = crc32_bytes(idx_active);
            let idx_payload = compress_stream(idx_active, level)?;
            drop(idx_mmap);

            let (ext_count, ext_raw_len, ext_crc32, ext_payload) = if let Some(ref ep) = d.ext_path
            {
                any_ext = true;
                let ext_file = File::open(ep)?;
                let ext_mmap = if ext_file.metadata()?.len() > 0 {
                    // SAFETY: 只读映射
                    Some(unsafe { Mmap::map(&ext_file)? })
                } else {
                    None
                };
                let ext_slice: &[u8] = ext_mmap.as_deref().unwrap_or(&[]);
                let cnt = scan_active_ext_count(ext_slice);
                let raw_len = (cnt * size_of::<ExtRecord>()) as u64;
                if raw_len > MAX_RTRACE_RAW_STREAM_BYTES {
                    return Err(invalid_data(format!(
                        "线程 tid={} 的 .ext 有效体积 {raw_len} 字节超出归档上限",
                        d.tid
                    )));
                }
                let ext_active = &ext_slice[..raw_len as usize];
                let crc = crc32_bytes(ext_active);
                let comp = compress_stream(ext_active, level)?;
                drop(ext_mmap);
                (cnt, raw_len, crc, Some(comp))
            } else {
                (0usize, 0u64, 0u32, None)
            };

            let idx_comp_len = idx_payload.len() as u64;
            let ext_comp_len = ext_payload.as_ref().map_or(0, |v| v.len() as u64);

            total_idx_raw = total_idx_raw
                .checked_add(idx_raw_len)
                .ok_or_else(|| invalid_data("多线程 .idx 总原始长度溢出"))?;
            total_idx_comp = total_idx_comp
                .checked_add(idx_comp_len)
                .ok_or_else(|| invalid_data("多线程 .idx 总压缩长度溢出"))?;
            total_ext_raw = total_ext_raw
                .checked_add(ext_raw_len)
                .ok_or_else(|| invalid_data("多线程 .ext 总原始长度溢出"))?;
            total_ext_comp = total_ext_comp
                .checked_add(ext_comp_len)
                .ok_or_else(|| invalid_data("多线程 .ext 总压缩长度溢出"))?;
            if total_idx_raw > MAX_RTRACE_RAW_STREAM_BYTES
                || total_ext_raw > MAX_RTRACE_RAW_STREAM_BYTES
            {
                return Err(invalid_data(format!(
                    "多线程归档总有效体积超出安全上限 ({MAX_RTRACE_RAW_STREAM_BYTES} B)"
                )));
            }
            total_insns = total_insns.saturating_add(idx_count);
            total_ext_events = total_ext_events.saturating_add(ext_count);

            entries.push(TraceArchiveThreadEntry {
                tid: d.tid,
                idx_raw_len,
                idx_comp_len,
                idx_crc32,
                ext_raw_len,
                ext_comp_len,
                ext_crc32,
                total_insns: idx_count as u64,
                ext_records: ext_count as u64,
            });
            payloads.push((idx_payload, ext_payload));
        }

        let (mut meta, _initial_meta_bytes, normalized_mods, clean_note) =
            build_bounded_archive_meta(
                recorded_level.as_deref(),
                total_insns,
                total_ext_events,
                dir.file_name().and_then(|s| s.to_str()),
                opts.note.as_deref(),
                opts.base_addr,
                raw_modules,
            )?;
        meta.insert("threads".to_string(), entries.len().to_string());
        let mut meta_bytes = encode_meta(&meta);
        if meta_bytes.len() > MAX_RTRACE_META_LEN {
            meta.remove("threads");
            meta_bytes = encode_meta(&meta);
        }

        let toc_bytes = encode_v2_toc(&entries);

        let mut flags = RTRACE_FLAG_MULTI_THREAD;
        if any_ext {
            flags |= RTRACE_FLAG_HAS_EXT;
        }
        if use_deflate {
            flags |= RTRACE_FLAG_DEFLATE;
        }
        let primary_idx_crc = entries.first().map_or(0, |e| e.idx_crc32);
        let primary_ext_crc = entries.first().map_or(0, |e| e.ext_crc32);
        let header = encode_header_with_extra(
            &ParsedHeader {
                version: RTRACE_VERSION_MULTI,
                flags,
                base_addr: opts.base_addr,
                idx_raw_len: total_idx_raw,
                idx_comp_len: total_idx_comp,
                idx_crc32: primary_idx_crc,
                ext_crc32: primary_ext_crc,
                ext_raw_len: total_ext_raw,
                ext_comp_len: total_ext_comp,
                meta_len: meta_bytes.len() as u32,
            },
            &meta_bytes,
            &toc_bytes,
        );

        let parent_dir = out_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent_dir)?;

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp_name = format!(".rtrace_tmp_{}_{}.part", std::process::id(), nanos);
        let tmp_path = parent_dir.join(tmp_name);
        let write_res = (|| -> io::Result<()> {
            let tmp_file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)?;
            let mut writer = BufWriter::new(tmp_file);
            writer.write_all(&header)?;
            writer.write_all(&meta_bytes)?;
            writer.write_all(&toc_bytes)?;
            for (idx_p, ext_p) in &payloads {
                writer.write_all(idx_p)?;
                if let Some(ep) = ext_p {
                    writer.write_all(ep)?;
                }
            }
            writer.flush()?;
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(e.into());
        }
        if let Err(e) = fs::rename(&tmp_path, out_path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(e.into());
        }

        let archive_file_len = (RTRACE_HEADER_SIZE as u64)
            + (meta_bytes.len() as u64)
            + (toc_bytes.len() as u64)
            + total_idx_comp
            + total_ext_comp;

        Ok(TraceArchiveInfo {
            version: RTRACE_VERSION_MULTI,
            flags,
            has_ext: any_ext,
            compressed: use_deflate,
            is_multi_thread: true,
            threads: entries,
            base_addr: opts.base_addr,
            modules: normalized_mods,
            idx_insns: total_insns,
            idx_raw_len: total_idx_raw,
            idx_comp_len: total_idx_comp,
            idx_crc32: primary_idx_crc,
            ext_events: total_ext_events,
            ext_raw_len: total_ext_raw,
            ext_comp_len: total_ext_comp,
            ext_crc32: primary_ext_crc,
            archive_file_len,
            recorded_level,
            note: clean_note,
            meta,
        })
    }

    /// 仅读取并校验 `.rtrace` 文件头、元数据与 v2 线程 TOC（O(1)/O(T)，不解压指令/扩展载荷）
    pub fn inspect(rtrace_path: impl AsRef<Path>) -> EmuResult<TraceArchiveInfo> {
        let mut file = File::open(rtrace_path)?;
        let file_len = file.metadata()?.len();
        let (hdr, meta, threads, _) = read_and_validate_header_meta_toc(&mut file, file_len)?;
        Ok(build_info(&hdr, meta, threads, file_len))
    }

    /// 校验头部/TOC 与 CRC32 后加载指定线程（`tid == None` 时加载主/首个线程）的 `.idx` 与可选 `.ext` 内存缓冲
    pub fn load_thread_buffers(
        rtrace_path: impl AsRef<Path>,
        tid: Option<u64>,
    ) -> EmuResult<LoadedArchiveBuffers> {
        let file = File::open(rtrace_path)?;
        let file_len = file.metadata()?.len();
        let mut reader = BufReader::new(file);
        let (hdr, meta, threads, payload_start) =
            read_and_validate_header_meta_toc(&mut reader, file_len)?;
        let compressed = (hdr.flags & RTRACE_FLAG_DEFLATE) != 0;
        let has_ext = (hdr.flags & RTRACE_FLAG_HAS_EXT) != 0;

        if hdr.version == RTRACE_VERSION {
            if let Some(want) = tid {
                if want != 0 {
                    return Err(invalid_data(format!(
                        "v1 单线程 .rtrace 归档仅包含主线程 tid=0，未找到 tid={want}"
                    )));
                }
            }
            let idx_bytes = read_and_decompress_stream(
                &mut reader,
                hdr.idx_comp_len,
                hdr.idx_raw_len,
                hdr.idx_crc32,
                compressed,
                ".idx",
            )?;
            let ext_bytes = if has_ext {
                Some(read_and_decompress_stream(
                    &mut reader,
                    hdr.ext_comp_len,
                    hdr.ext_raw_len,
                    hdr.ext_crc32,
                    compressed,
                    ".ext",
                )?)
            } else {
                None
            };
            let info = build_info(&hdr, meta, threads, file_len);
            return Ok((idx_bytes, ext_bytes, info));
        }

        // v2 多线程归档：按 TOC 精确计算偏移并直接 seek 读取目标线程
        let target_pos = match tid {
            None => 0usize,
            Some(want) => threads
                .iter()
                .position(|t| t.tid == want)
                .ok_or_else(|| invalid_data(format!(".rtrace v2 归档中未找到线程 tid={want}")))?,
        };
        let mut offset = payload_start;
        for entry in &threads[..target_pos] {
            offset = offset
                .checked_add(entry.idx_comp_len)
                .and_then(|v| v.checked_add(entry.ext_comp_len))
                .ok_or_else(|| invalid_data(".rtrace v2 线程载荷偏移计算溢出"))?;
        }
        reader.seek(SeekFrom::Start(offset))?;
        let target = &threads[target_pos];
        let idx_label = format!("tid_{}.idx", target.tid);
        let idx_bytes = read_and_decompress_stream(
            &mut reader,
            target.idx_comp_len,
            target.idx_raw_len,
            target.idx_crc32,
            compressed,
            &idx_label,
        )?;
        let thread_has_ext = thread_entry_has_ext(target, has_ext, compressed);
        let ext_bytes = if thread_has_ext {
            let ext_label = format!("tid_{}.ext", target.tid);
            Some(read_and_decompress_stream(
                &mut reader,
                target.ext_comp_len,
                target.ext_raw_len,
                target.ext_crc32,
                compressed,
                &ext_label,
            )?)
        } else {
            None
        };

        let info = build_info(&hdr, meta, threads, file_len);
        Ok((idx_bytes, ext_bytes, info))
    }

    /// 校验头部与 CRC32 后将 `.rtrace` 中的 `.idx`（及可选 `.ext`）流式解压到内存缓冲
    /// （v1 加载单线程流，v2 自动加载主/首个线程；供 `TraceReader::open` 透明加载）
    pub fn load_buffers(rtrace_path: impl AsRef<Path>) -> EmuResult<LoadedArchiveBuffers> {
        Self::load_thread_buffers(rtrace_path, None)
    }

    /// 将 `.rtrace` 解包还原：
    /// - v1 还原为 `<stem>.idx`（及 `<stem>.ext` / `<stem>.modules`）；
    /// - v2 还原为完整多线程目录（`threads.json` + `tid_<tid>.idx` + 可选 `tid_<tid>.ext` + 可选 `.modules`）；
    ///
    /// 全程校验 CRC32 并阻止路径穿越与静默覆写。
    pub fn unpack(
        rtrace_path: impl AsRef<Path>,
        out_dir: impl AsRef<Path>,
        stem_override: Option<&str>,
        overwrite: bool,
    ) -> EmuResult<TraceArchiveUnpackResult> {
        let rtrace_path = rtrace_path.as_ref();
        let out_dir = out_dir.as_ref();

        let file = File::open(rtrace_path)?;
        let file_len = file.metadata()?.len();
        let mut reader = BufReader::new(file);
        let (hdr, meta, threads, _) = read_and_validate_header_meta_toc(&mut reader, file_len)?;

        if hdr.version == RTRACE_VERSION_MULTI {
            if stem_override.is_some() {
                return Err(invalid_data(
                    ".rtrace v2 多线程归档解包固定输出 threads.json 与 tid_<tid>.idx/.ext，不支持指定 stem_override",
                ));
            }
            let compressed = (hdr.flags & RTRACE_FLAG_DEFLATE) != 0;
            let has_ext = (hdr.flags & RTRACE_FLAG_HAS_EXT) != 0;

            let mut decoded_threads: Vec<(TraceArchiveThreadEntry, Vec<u8>, Option<Vec<u8>>)> =
                Vec::with_capacity(threads.len());
            for entry in &threads {
                let idx_label = format!("tid_{}.idx", entry.tid);
                let idx_bytes = read_and_decompress_stream(
                    &mut reader,
                    entry.idx_comp_len,
                    entry.idx_raw_len,
                    entry.idx_crc32,
                    compressed,
                    &idx_label,
                )?;
                let ext_bytes = if thread_entry_has_ext(entry, has_ext, compressed) {
                    let ext_label = format!("tid_{}.ext", entry.tid);
                    Some(read_and_decompress_stream(
                        &mut reader,
                        entry.ext_comp_len,
                        entry.ext_raw_len,
                        entry.ext_crc32,
                        compressed,
                        &ext_label,
                    )?)
                } else {
                    None
                };
                decoded_threads.push((entry.clone(), idx_bytes, ext_bytes));
            }

            let info = build_info(&hdr, meta, threads, file_len);
            fs::create_dir_all(out_dir)?;

            let mut created_files: Vec<PathBuf> = Vec::new();
            let rollback = |paths: &[PathBuf]| {
                if !overwrite {
                    for p in paths {
                        let _ = fs::remove_file(p);
                    }
                }
            };

            let encoded_mods = encode_modules_meta(&info.modules);
            let mod_lines =
                (!encoded_mods.is_empty()).then(|| encoded_mods.replace(';', "\n") + "\n");

            let mut manifest_entries: Vec<(u64, PathBuf, Option<PathBuf>, u64, u64)> =
                Vec::with_capacity(decoded_threads.len());
            let mut primary_idx_out: Option<PathBuf> = None;
            let mut primary_ext_out: Option<PathBuf> = None;

            for (entry, idx_bytes, ext_bytes) in &decoded_threads {
                let idx_out = out_dir.join(format!("tid_{}.idx", entry.tid));
                if let Err(e) = write_unpack_file(&idx_out, idx_bytes, overwrite) {
                    rollback(&created_files);
                    return Err(e);
                }
                created_files.push(idx_out.clone());

                let ext_out = if let Some(eb) = ext_bytes {
                    let ep = out_dir.join(format!("tid_{}.ext", entry.tid));
                    if let Err(e) = write_unpack_file(&ep, eb, overwrite) {
                        rollback(&created_files);
                        return Err(e);
                    }
                    created_files.push(ep.clone());
                    Some(ep)
                } else {
                    None
                };

                if let Some(ref ml) = mod_lines {
                    let mp = out_dir.join(format!("tid_{}.modules", entry.tid));
                    if let Err(e) = write_unpack_file(&mp, ml.as_bytes(), overwrite) {
                        rollback(&created_files);
                        return Err(e);
                    }
                    created_files.push(mp);
                }

                if primary_idx_out.is_none() {
                    primary_idx_out = Some(idx_out.clone());
                    primary_ext_out = ext_out.clone();
                }
                manifest_entries.push((
                    entry.tid,
                    idx_out,
                    ext_out,
                    entry.total_insns,
                    entry.ext_records,
                ));
            }

            let level_str = info.recorded_level.as_deref().unwrap_or(if info.has_ext {
                "full"
            } else {
                "fast"
            });
            let manifest_json = format_unpacked_threads_manifest(level_str, &manifest_entries);
            let manifest_out = out_dir.join("threads.json");
            if let Err(e) = write_unpack_file(&manifest_out, manifest_json.as_bytes(), overwrite) {
                rollback(&created_files);
                return Err(e);
            }

            return Ok(TraceArchiveUnpackResult {
                idx_path: primary_idx_out
                    .ok_or_else(|| invalid_data(".rtrace v2 归档不含任何线程"))?,
                ext_path: primary_ext_out,
                info,
            });
        }

        // v1 单线程解包路径（100% 保持原行为）
        drop(reader);
        let (idx_bytes, ext_bytes, info) = Self::load_buffers(rtrace_path)?;

        let raw_stem = match stem_override {
            Some(explicit) => explicit,
            None => rtrace_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("trace"),
        };
        let safe_stem = sanitize_file_stem(raw_stem, stem_override.is_some())?;

        fs::create_dir_all(out_dir)?;
        let idx_out = out_dir.join(format!("{safe_stem}.idx"));
        let ext_out = ext_bytes
            .as_ref()
            .map(|_| out_dir.join(format!("{safe_stem}.ext")));

        write_unpack_file(&idx_out, &idx_bytes, overwrite)?;
        if let (Some(ref ep), Some(ref eb)) = (&ext_out, &ext_bytes) {
            if let Err(e) = write_unpack_file(ep, eb, overwrite) {
                if !overwrite {
                    let _ = fs::remove_file(&idx_out);
                }
                return Err(e);
            }
        }
        if !info.modules.is_empty() {
            let encoded = encode_modules_meta(&info.modules);
            if !encoded.is_empty() {
                let modules_out = out_dir.join(format!("{safe_stem}.modules"));
                let lines = encoded.replace(';', "\n") + "\n";
                if let Err(e) = write_unpack_file(&modules_out, lines.as_bytes(), overwrite) {
                    if !overwrite {
                        let _ = fs::remove_file(&idx_out);
                        if let Some(ref ep) = ext_out {
                            let _ = fs::remove_file(ep);
                        }
                    }
                    return Err(e);
                }
            }
        }

        Ok(TraceArchiveUnpackResult {
            idx_path: idx_out,
            ext_path: ext_out,
            info,
        })
    }
}

type BoundedArchiveMeta = (
    BTreeMap<String, String>,
    Vec<u8>,
    Vec<TraceModuleInfo>,
    Option<String>,
);

fn build_bounded_archive_meta(
    recorded_level: Option<&str>,
    idx_count: usize,
    ext_count: usize,
    source_idx_name: Option<&str>,
    note: Option<&str>,
    base_addr: u64,
    mut modules: Vec<TraceModuleInfo>,
) -> EmuResult<BoundedArchiveMeta> {
    let mut meta = BTreeMap::new();
    if let Some(lvl) = recorded_level {
        meta.insert("level".to_string(), lvl.to_string());
    }
    meta.insert("insns".to_string(), idx_count.to_string());
    meta.insert("ext_events".to_string(), ext_count.to_string());
    if let Some(fname) = source_idx_name {
        meta.insert("source_idx".to_string(), sanitize_meta_value(fname));
    }
    let clean_note = note.map(sanitize_meta_value).filter(|s| !s.is_empty());
    if let Some(ref n) = clean_note {
        meta.insert("note".to_string(), n.clone());
    }
    // 将命中 base_addr 的主模块排到最前，确保即便发生 64 KiB 截断也绝不丢失目标主模块
    if base_addr != 0 && modules.len() > 1 {
        if let Some(pos) = modules
            .iter()
            .position(|m| m.base == base_addr || m.contains(base_addr))
        {
            modules.swap(0, pos);
        }
    }
    let (meta_bytes, normalized_mods) = loop {
        let encoded_mods = encode_modules_meta(&modules);
        if !encoded_mods.is_empty() {
            meta.insert("modules".to_string(), encoded_mods.clone());
        } else {
            meta.remove("modules");
        }
        let mb = encode_meta(&meta);
        if mb.len() <= MAX_RTRACE_META_LEN {
            let norm = if !encoded_mods.is_empty() {
                decode_modules_meta(&encoded_mods)
            } else {
                Vec::new()
            };
            break (mb, norm);
        }
        if modules.is_empty() {
            return Err(invalid_data(format!(
                "归档元数据长度 {} 超出上限 ({MAX_RTRACE_META_LEN})",
                mb.len()
            )));
        }
        let new_len = modules.len() / 2;
        modules.truncate(new_len);
    };
    Ok((meta, meta_bytes, normalized_mods, clean_note))
}

fn write_unpack_file(path: &Path, data: &[u8], overwrite: bool) -> EmuResult<()> {
    let mut file = if overwrite {
        OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)?
    } else {
        // create_new(true) 原子拒绝已存在文件与悬空符号链接，彻底杜绝 TOCTOU 与符号链接写穿
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|e| {
                if e.kind() == io::ErrorKind::AlreadyExists {
                    EmuError::Io(io::Error::new(
                        io::ErrorKind::AlreadyExists,
                        format!(
                            "目标文件已存在（或为已存在符号链接）: {}（如需覆盖请传入 --force / overwrite=true）",
                            path.display()
                        ),
                    ))
                } else {
                    EmuError::Io(e)
                }
            })?
    };
    if let Err(e) = file.write_all(data).and_then(|_| file.flush()) {
        drop(file);
        if !overwrite {
            let _ = fs::remove_file(path);
        }
        return Err(EmuError::Io(e));
    }
    Ok(())
}

fn invalid_data(msg: impl Into<String>) -> EmuError {
    EmuError::Io(io::Error::new(io::ErrorKind::InvalidData, msg.into()))
}

fn same_path(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(ma), Ok(mb)) = (fs::metadata(a), fs::metadata(b)) {
            if ma.dev() == mb.dev() && ma.ino() == mb.ino() {
                return true;
            }
        }
    }
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

fn crc32_bytes(data: &[u8]) -> u32 {
    let mut crc = Crc::new();
    crc.update(data);
    crc.sum()
}

fn compress_stream(raw: &[u8], level: u32) -> EmuResult<Vec<u8>> {
    if level == 0 {
        return Ok(raw.to_vec());
    }
    let mut encoder = DeflateEncoder::new(Vec::new(), Compression::new(level));
    encoder.write_all(raw)?;
    Ok(encoder.finish()?)
}

fn encode_header(h: &ParsedHeader, meta_bytes: &[u8]) -> [u8; RTRACE_HEADER_SIZE] {
    encode_header_with_extra(h, meta_bytes, &[])
}

fn encode_header_with_extra(
    h: &ParsedHeader,
    meta_bytes: &[u8],
    extra_bytes: &[u8],
) -> [u8; RTRACE_HEADER_SIZE] {
    let mut buf = [0u8; RTRACE_HEADER_SIZE];
    buf[0..4].copy_from_slice(&RTRACE_MAGIC);
    buf[4..6].copy_from_slice(&h.version.to_le_bytes());
    buf[6..8].copy_from_slice(&h.flags.to_le_bytes());
    buf[8..16].copy_from_slice(&h.base_addr.to_le_bytes());
    buf[16..24].copy_from_slice(&h.idx_raw_len.to_le_bytes());
    buf[24..32].copy_from_slice(&h.idx_comp_len.to_le_bytes());
    buf[32..36].copy_from_slice(&h.idx_crc32.to_le_bytes());
    buf[36..40].copy_from_slice(&h.ext_crc32.to_le_bytes());
    buf[40..48].copy_from_slice(&h.ext_raw_len.to_le_bytes());
    buf[48..56].copy_from_slice(&h.ext_comp_len.to_le_bytes());
    buf[56..60].copy_from_slice(&h.meta_len.to_le_bytes());
    let mut crc = Crc::new();
    crc.update(&buf[0..60]);
    crc.update(meta_bytes);
    if !extra_bytes.is_empty() {
        crc.update(extra_bytes);
    }
    buf[60..64].copy_from_slice(&crc.sum().to_le_bytes());
    buf
}

fn encode_v2_toc(entries: &[TraceArchiveThreadEntry]) -> Vec<u8> {
    let count = entries.len() as u32;
    let total_bytes = RTRACE_V2_TOC_HEADER_SIZE + entries.len() * RTRACE_V2_TOC_ENTRY_SIZE;
    let mut buf = vec![0u8; total_bytes];
    buf[0..4].copy_from_slice(&count.to_le_bytes());
    for (i, e) in entries.iter().enumerate() {
        let base = RTRACE_V2_TOC_HEADER_SIZE + i * RTRACE_V2_TOC_ENTRY_SIZE;
        buf[base..base + 8].copy_from_slice(&e.tid.to_le_bytes());
        buf[base + 8..base + 16].copy_from_slice(&e.idx_raw_len.to_le_bytes());
        buf[base + 16..base + 24].copy_from_slice(&e.idx_comp_len.to_le_bytes());
        buf[base + 24..base + 28].copy_from_slice(&e.idx_crc32.to_le_bytes());
        buf[base + 28..base + 32].copy_from_slice(&e.ext_crc32.to_le_bytes());
        buf[base + 32..base + 40].copy_from_slice(&e.ext_raw_len.to_le_bytes());
        buf[base + 40..base + 48].copy_from_slice(&e.ext_comp_len.to_le_bytes());
        buf[base + 48..base + 56].copy_from_slice(&e.total_insns.to_le_bytes());
        buf[base + 56..base + 64].copy_from_slice(&e.ext_records.to_le_bytes());
    }
    let mut crc = Crc::new();
    crc.update(&buf[0..4]);
    crc.update(&buf[RTRACE_V2_TOC_HEADER_SIZE..]);
    buf[4..8].copy_from_slice(&crc.sum().to_le_bytes());
    buf
}

#[inline]
pub(crate) fn thread_entry_has_ext(
    entry: &TraceArchiveThreadEntry,
    archive_has_ext: bool,
    compressed: bool,
) -> bool {
    if !archive_has_ext {
        return false;
    }
    if compressed {
        entry.ext_comp_len > 0
    } else {
        entry.ext_raw_len > 0 || entry.ext_records > 0
    }
}

type ValidatedArchiveHeader = (
    ParsedHeader,
    BTreeMap<String, String>,
    Vec<TraceArchiveThreadEntry>,
    u64,
);

fn read_and_validate_header_meta_toc<R: Read>(
    reader: &mut R,
    file_len: u64,
) -> EmuResult<ValidatedArchiveHeader> {
    if file_len < RTRACE_HEADER_SIZE as u64 {
        return Err(invalid_data(format!(
            ".rtrace 文件长度过短 ({file_len} < {RTRACE_HEADER_SIZE})"
        )));
    }
    let mut buf = [0u8; RTRACE_HEADER_SIZE];
    reader.read_exact(&mut buf)?;
    if buf[0..4] != RTRACE_MAGIC {
        return Err(invalid_data("无效的 .rtrace 文件魔数（期望 RTRC）"));
    }
    let stored_hdr_crc = u32::from_le_bytes(buf[60..64].try_into().unwrap());
    let version = u16::from_le_bytes(buf[4..6].try_into().unwrap());
    if version != RTRACE_VERSION && version != RTRACE_VERSION_MULTI {
        return Err(invalid_data(format!(
            "不支持的 .rtrace 版本 v{version}（当前支持 v{RTRACE_VERSION} / v{RTRACE_VERSION_MULTI}）"
        )));
    }
    let flags = u16::from_le_bytes(buf[6..8].try_into().unwrap());
    let known_flags = if version == RTRACE_VERSION {
        RTRACE_FLAG_HAS_EXT | RTRACE_FLAG_DEFLATE
    } else {
        RTRACE_FLAG_HAS_EXT | RTRACE_FLAG_DEFLATE | RTRACE_FLAG_MULTI_THREAD
    };
    if (flags & !known_flags) != 0 {
        return Err(invalid_data(format!(
            "不支持的 .rtrace 未知标志位: 0x{flags:04x}"
        )));
    }
    if version == RTRACE_VERSION_MULTI && (flags & RTRACE_FLAG_MULTI_THREAD) == 0 {
        return Err(invalid_data(
            ".rtrace v2 多线程归档必须置位 RTRACE_FLAG_MULTI_THREAD",
        ));
    }

    let base_addr = u64::from_le_bytes(buf[8..16].try_into().unwrap());
    let idx_raw_len = u64::from_le_bytes(buf[16..24].try_into().unwrap());
    let idx_comp_len = u64::from_le_bytes(buf[24..32].try_into().unwrap());
    let idx_crc32 = u32::from_le_bytes(buf[32..36].try_into().unwrap());
    let ext_crc32 = u32::from_le_bytes(buf[36..40].try_into().unwrap());
    let ext_raw_len = u64::from_le_bytes(buf[40..48].try_into().unwrap());
    let ext_comp_len = u64::from_le_bytes(buf[48..56].try_into().unwrap());
    let meta_len = u32::from_le_bytes(buf[56..60].try_into().unwrap());

    if (meta_len as usize) > MAX_RTRACE_META_LEN {
        return Err(invalid_data(format!(
            ".rtrace 元数据长度 {meta_len} 超出安全上限 ({MAX_RTRACE_META_LEN})"
        )));
    }

    let header_and_meta_len = (RTRACE_HEADER_SIZE as u64)
        .checked_add(u64::from(meta_len))
        .ok_or_else(|| invalid_data(".rtrace 文件头长度字段溢出"))?;
    if header_and_meta_len > file_len {
        return Err(invalid_data(format!(
            ".rtrace 文件长度不足以容纳文件头与元数据 ({file_len} < {header_and_meta_len})"
        )));
    }

    if version == RTRACE_VERSION {
        let expected_file_len = header_and_meta_len
            .checked_add(idx_comp_len)
            .and_then(|v| v.checked_add(ext_comp_len))
            .ok_or_else(|| invalid_data(".rtrace 文件头长度字段溢出"))?;
        if expected_file_len != file_len {
            return Err(invalid_data(format!(
                ".rtrace 文件长度不匹配（截断或尾部损坏: expected={expected_file_len}, actual={file_len}）"
            )));
        }

        let mut meta_buf = vec![0u8; meta_len as usize];
        if !meta_buf.is_empty() {
            reader.read_exact(&mut meta_buf)?;
        }

        // 校验 header_crc32（同时覆盖 60B 文件头与 meta_buf）
        let mut crc = Crc::new();
        crc.update(&buf[0..60]);
        crc.update(&meta_buf);
        let actual_hdr_crc = crc.sum();
        if stored_hdr_crc != actual_hdr_crc {
            return Err(invalid_data(format!(
                ".rtrace 文件头/元数据 CRC32 校验失败 (stored=0x{stored_hdr_crc:08x}, actual=0x{actual_hdr_crc:08x})"
            )));
        }

        if idx_raw_len > MAX_RTRACE_RAW_STREAM_BYTES || ext_raw_len > MAX_RTRACE_RAW_STREAM_BYTES {
            return Err(invalid_data(format!(
                ".rtrace 声明的解压体积超出安全上限 ({MAX_RTRACE_RAW_STREAM_BYTES} B)"
            )));
        }
        if !idx_raw_len.is_multiple_of(size_of::<TraceRecord>() as u64) {
            return Err(invalid_data(format!(
                ".rtrace idx_raw_len ({idx_raw_len}) 未对齐 TraceRecord ({})",
                size_of::<TraceRecord>()
            )));
        }
        if !ext_raw_len.is_multiple_of(size_of::<ExtRecord>() as u64) {
            return Err(invalid_data(format!(
                ".rtrace ext_raw_len ({ext_raw_len}) 未对齐 ExtRecord ({})",
                size_of::<ExtRecord>()
            )));
        }
        let has_ext = (flags & RTRACE_FLAG_HAS_EXT) != 0;
        if !has_ext && (ext_raw_len != 0 || ext_comp_len != 0 || ext_crc32 != 0) {
            return Err(invalid_data(".rtrace 未置位 HAS_EXT 但扩展流长度/CRC 非零"));
        }
        let compressed = (flags & RTRACE_FLAG_DEFLATE) != 0;
        if !compressed && (idx_comp_len != idx_raw_len || (has_ext && ext_comp_len != ext_raw_len))
        {
            return Err(invalid_data(
                ".rtrace 未压缩模式下 comp_len 必须严格等于 raw_len",
            ));
        }

        let meta = decode_meta(&meta_buf)?;
        return Ok((
            ParsedHeader {
                version,
                flags,
                base_addr,
                idx_raw_len,
                idx_comp_len,
                idx_crc32,
                ext_crc32,
                ext_raw_len,
                ext_comp_len,
                meta_len,
            },
            meta,
            Vec::new(),
            header_and_meta_len,
        ));
    }

    // v2 多线程归档校验：严格验证 header_crc32、toc_crc32、文件总长、每线程长度对齐与上限
    let mut meta_buf = vec![0u8; meta_len as usize];
    if !meta_buf.is_empty() {
        reader.read_exact(&mut meta_buf)?;
    }

    let min_toc_end = header_and_meta_len
        .checked_add(RTRACE_V2_TOC_HEADER_SIZE as u64)
        .ok_or_else(|| invalid_data(".rtrace v2 TOC 偏移溢出"))?;
    if file_len < min_toc_end {
        return Err(invalid_data(".rtrace v2 文件长度不足以容纳线程 TOC 头部"));
    }
    let mut toc_hdr = [0u8; RTRACE_V2_TOC_HEADER_SIZE];
    reader.read_exact(&mut toc_hdr)?;
    let thread_count = u32::from_le_bytes(toc_hdr[0..4].try_into().unwrap()) as usize;
    let stored_toc_crc = u32::from_le_bytes(toc_hdr[4..8].try_into().unwrap());
    if thread_count == 0 || thread_count > MAX_RTRACE_THREADS {
        return Err(invalid_data(format!(
            ".rtrace v2 线程数 {thread_count} 非法（允许 1..={MAX_RTRACE_THREADS}）"
        )));
    }
    let toc_entries_len = (thread_count as u64)
        .checked_mul(RTRACE_V2_TOC_ENTRY_SIZE as u64)
        .ok_or_else(|| invalid_data(".rtrace v2 TOC 长度溢出"))?;
    let payload_start = min_toc_end
        .checked_add(toc_entries_len)
        .ok_or_else(|| invalid_data(".rtrace v2 载荷起始偏移溢出"))?;
    let expected_file_len = payload_start
        .checked_add(idx_comp_len)
        .and_then(|v| v.checked_add(ext_comp_len))
        .ok_or_else(|| invalid_data(".rtrace v2 文件总长度计算溢出"))?;
    if expected_file_len != file_len {
        return Err(invalid_data(format!(
            ".rtrace v2 文件长度不匹配（截断或尾部损坏: expected={expected_file_len}, actual={file_len}）"
        )));
    }

    let mut toc_entries_buf = vec![0u8; toc_entries_len as usize];
    reader.read_exact(&mut toc_entries_buf)?;

    // 校验 toc_crc32
    let mut tcrc = Crc::new();
    tcrc.update(&toc_hdr[0..4]);
    tcrc.update(&toc_entries_buf);
    let actual_toc_crc = tcrc.sum();
    if stored_toc_crc != actual_toc_crc {
        return Err(invalid_data(format!(
            ".rtrace v2 线程 TOC CRC32 校验失败 (stored=0x{stored_toc_crc:08x}, actual=0x{actual_toc_crc:08x})"
        )));
    }

    // 校验 header_crc32（覆盖 60B 文件头 + meta_buf + 完整 TOC）
    let mut hcrc = Crc::new();
    hcrc.update(&buf[0..60]);
    hcrc.update(&meta_buf);
    hcrc.update(&toc_hdr);
    hcrc.update(&toc_entries_buf);
    let actual_hdr_crc = hcrc.sum();
    if stored_hdr_crc != actual_hdr_crc {
        return Err(invalid_data(format!(
            ".rtrace v2 文件头/元数据/TOC CRC32 校验失败 (stored=0x{stored_hdr_crc:08x}, actual=0x{actual_hdr_crc:08x})"
        )));
    }

    if idx_raw_len > MAX_RTRACE_RAW_STREAM_BYTES || ext_raw_len > MAX_RTRACE_RAW_STREAM_BYTES {
        return Err(invalid_data(format!(
            ".rtrace v2 声明的总解压体积超出安全上限 ({MAX_RTRACE_RAW_STREAM_BYTES} B)"
        )));
    }

    let has_ext = (flags & RTRACE_FLAG_HAS_EXT) != 0;
    let compressed = (flags & RTRACE_FLAG_DEFLATE) != 0;
    if !has_ext && (ext_raw_len != 0 || ext_comp_len != 0 || ext_crc32 != 0) {
        return Err(invalid_data(
            ".rtrace v2 未置位 HAS_EXT 但扩展流总长度/CRC 非零",
        ));
    }

    let mut threads = Vec::with_capacity(thread_count);
    let mut sum_idx_raw: u64 = 0;
    let mut sum_idx_comp: u64 = 0;
    let mut sum_ext_raw: u64 = 0;
    let mut sum_ext_comp: u64 = 0;
    let mut prev_tid: Option<u64> = None;

    for i in 0..thread_count {
        let base = i * RTRACE_V2_TOC_ENTRY_SIZE;
        let tid = u64::from_le_bytes(toc_entries_buf[base..base + 8].try_into().unwrap());
        let t_idx_raw =
            u64::from_le_bytes(toc_entries_buf[base + 8..base + 16].try_into().unwrap());
        let t_idx_comp =
            u64::from_le_bytes(toc_entries_buf[base + 16..base + 24].try_into().unwrap());
        let t_idx_crc =
            u32::from_le_bytes(toc_entries_buf[base + 24..base + 28].try_into().unwrap());
        let t_ext_crc =
            u32::from_le_bytes(toc_entries_buf[base + 28..base + 32].try_into().unwrap());
        let t_ext_raw =
            u64::from_le_bytes(toc_entries_buf[base + 32..base + 40].try_into().unwrap());
        let t_ext_comp =
            u64::from_le_bytes(toc_entries_buf[base + 40..base + 48].try_into().unwrap());
        let t_total_insns =
            u64::from_le_bytes(toc_entries_buf[base + 48..base + 56].try_into().unwrap());
        let t_ext_records =
            u64::from_le_bytes(toc_entries_buf[base + 56..base + 64].try_into().unwrap());

        if let Some(prev) = prev_tid {
            if tid <= prev {
                return Err(invalid_data(format!(
                    ".rtrace v2 线程 TOC 未按 tid 严格升序排列或存在重复 tid={tid}"
                )));
            }
        }
        prev_tid = Some(tid);

        if t_idx_raw > MAX_RTRACE_RAW_STREAM_BYTES || t_ext_raw > MAX_RTRACE_RAW_STREAM_BYTES {
            return Err(invalid_data(format!(
                ".rtrace v2 线程 tid={tid} 声明的解压体积超出安全上限"
            )));
        }
        if !t_idx_raw.is_multiple_of(size_of::<TraceRecord>() as u64) {
            return Err(invalid_data(format!(
                ".rtrace v2 线程 tid={tid} idx_raw_len ({t_idx_raw}) 未对齐 TraceRecord"
            )));
        }
        if !t_ext_raw.is_multiple_of(size_of::<ExtRecord>() as u64) {
            return Err(invalid_data(format!(
                ".rtrace v2 线程 tid={tid} ext_raw_len ({t_ext_raw}) 未对齐 ExtRecord"
            )));
        }
        let expected_insns = t_idx_raw / (size_of::<TraceRecord>() as u64);
        if t_total_insns != expected_insns {
            return Err(invalid_data(format!(
                ".rtrace v2 线程 tid={tid} total_insns ({t_total_insns}) 与 idx_raw_len 计算值 ({expected_insns}) 不一致"
            )));
        }
        let expected_ext = t_ext_raw / (size_of::<ExtRecord>() as u64);
        if t_ext_records != expected_ext {
            return Err(invalid_data(format!(
                ".rtrace v2 线程 tid={tid} ext_records ({t_ext_records}) 与 ext_raw_len 计算值 ({expected_ext}) 不一致"
            )));
        }
        if !has_ext && (t_ext_raw != 0 || t_ext_comp != 0 || t_ext_crc != 0 || t_ext_records != 0) {
            return Err(invalid_data(format!(
                ".rtrace v2 未置位 HAS_EXT 但线程 tid={tid} 存在非零扩展流字段"
            )));
        }
        if !compressed && (t_idx_comp != t_idx_raw || t_ext_comp != t_ext_raw) {
            return Err(invalid_data(format!(
                ".rtrace v2 未压缩模式下线程 tid={tid} 的 comp_len 必须等于 raw_len"
            )));
        }
        if compressed && (t_idx_comp == 0 || (t_ext_raw > 0 && t_ext_comp == 0)) {
            return Err(invalid_data(format!(
                ".rtrace v2 压缩模式下线程 tid={tid} 的有效流 comp_len 不能为 0"
            )));
        }

        sum_idx_raw = sum_idx_raw
            .checked_add(t_idx_raw)
            .ok_or_else(|| invalid_data(".rtrace v2 TOC idx_raw_len 求和溢出"))?;
        sum_idx_comp = sum_idx_comp
            .checked_add(t_idx_comp)
            .ok_or_else(|| invalid_data(".rtrace v2 TOC idx_comp_len 求和溢出"))?;
        sum_ext_raw = sum_ext_raw
            .checked_add(t_ext_raw)
            .ok_or_else(|| invalid_data(".rtrace v2 TOC ext_raw_len 求和溢出"))?;
        sum_ext_comp = sum_ext_comp
            .checked_add(t_ext_comp)
            .ok_or_else(|| invalid_data(".rtrace v2 TOC ext_comp_len 求和溢出"))?;

        threads.push(TraceArchiveThreadEntry {
            tid,
            idx_raw_len: t_idx_raw,
            idx_comp_len: t_idx_comp,
            idx_crc32: t_idx_crc,
            ext_raw_len: t_ext_raw,
            ext_comp_len: t_ext_comp,
            ext_crc32: t_ext_crc,
            total_insns: t_total_insns,
            ext_records: t_ext_records,
        });
    }

    if sum_idx_raw != idx_raw_len
        || sum_idx_comp != idx_comp_len
        || sum_ext_raw != ext_raw_len
        || sum_ext_comp != ext_comp_len
    {
        return Err(invalid_data(
            ".rtrace v2 线程 TOC 累加长度与文件头汇总长度不一致",
        ));
    }

    let meta = decode_meta(&meta_buf)?;
    Ok((
        ParsedHeader {
            version,
            flags,
            base_addr,
            idx_raw_len,
            idx_comp_len,
            idx_crc32,
            ext_crc32,
            ext_raw_len,
            ext_comp_len,
            meta_len,
        },
        meta,
        threads,
        payload_start,
    ))
}

fn read_and_decompress_stream<R: Read>(
    reader: &mut R,
    comp_len: u64,
    expected_raw_len: u64,
    expected_crc32: u32,
    compressed: bool,
    label: &str,
) -> EmuResult<Vec<u8>> {
    if !compressed {
        if comp_len != expected_raw_len {
            return Err(invalid_data(format!(
                ".rtrace 未压缩 {label} 长度不匹配 (comp={comp_len}, raw={expected_raw_len})"
            )));
        }
        let mut out = vec![0u8; expected_raw_len as usize];
        reader.read_exact(&mut out)?;
        let actual_crc = crc32_bytes(&out);
        if actual_crc != expected_crc32 {
            return Err(invalid_data(format!(
                ".rtrace {label} CRC32 校验失败 (expected=0x{expected_crc32:08x}, actual=0x{actual_crc:08x})"
            )));
        }
        return Ok(out);
    }

    // 限制仅从底层读取精确 comp_len 字节，并对解压输出施加上限 expected_raw_len + 1 防止 zip-bomb
    let mut comp_reader = reader.take(comp_len);
    let mut decoder = DeflateDecoder::new(&mut comp_reader);
    let mut limited = decoder.by_ref().take(expected_raw_len.saturating_add(1));
    let cap_hint = (comp_len
        .saturating_mul(4)
        .min(expected_raw_len)
        .min(16 * 1024 * 1024)) as usize;
    let mut out = Vec::with_capacity(cap_hint);
    limited.read_to_end(&mut out)?;

    if (out.len() as u64) > expected_raw_len {
        return Err(invalid_data(format!(
            ".rtrace {label} 解压体积超过文件头声明上限 ({expected_raw_len} B，疑似畸形/zip-bomb)"
        )));
    }
    if (out.len() as u64) != expected_raw_len {
        return Err(invalid_data(format!(
            ".rtrace {label} 解压体积不匹配 (expected={expected_raw_len}, actual={})",
            out.len()
        )));
    }
    // 严格要求 Deflate 解码器精确消费全部 comp_len 字节，拒绝帧尾夹带未校验脏字节
    if decoder.total_in() != comp_len {
        return Err(invalid_data(format!(
            ".rtrace {label} 压缩流帧尾存在未消费脏字节 (consumed={}, comp_len={comp_len})",
            decoder.total_in()
        )));
    }

    let actual_crc = crc32_bytes(&out);
    if actual_crc != expected_crc32 {
        return Err(invalid_data(format!(
            ".rtrace {label} CRC32 校验失败 (expected=0x{expected_crc32:08x}, actual=0x{actual_crc:08x})"
        )));
    }
    Ok(out)
}

fn build_info(
    hdr: &ParsedHeader,
    meta: BTreeMap<String, String>,
    threads: Vec<TraceArchiveThreadEntry>,
    file_len: u64,
) -> TraceArchiveInfo {
    let recorded_level = meta.get("level").cloned();
    let note = meta.get("note").cloned();
    let modules = meta
        .get("modules")
        .map(|s| decode_modules_meta(s))
        .unwrap_or_default();
    let _ = hdr.meta_len;
    let is_multi_thread = (hdr.flags & RTRACE_FLAG_MULTI_THREAD) != 0;
    TraceArchiveInfo {
        version: hdr.version,
        flags: hdr.flags,
        has_ext: (hdr.flags & RTRACE_FLAG_HAS_EXT) != 0,
        compressed: (hdr.flags & RTRACE_FLAG_DEFLATE) != 0,
        is_multi_thread,
        threads,
        base_addr: hdr.base_addr,
        modules,
        idx_insns: (hdr.idx_raw_len as usize) / size_of::<TraceRecord>(),
        idx_raw_len: hdr.idx_raw_len,
        idx_comp_len: hdr.idx_comp_len,
        idx_crc32: hdr.idx_crc32,
        ext_events: (hdr.ext_raw_len as usize) / size_of::<ExtRecord>(),
        ext_raw_len: hdr.ext_raw_len,
        ext_comp_len: hdr.ext_comp_len,
        ext_crc32: hdr.ext_crc32,
        archive_file_len: file_len,
        recorded_level,
        note,
        meta,
    }
}

/// 目录发现的单个线程 Trace 文件条目（供 `pack_thread_dir` 与 `TraceReader` 共用）
#[derive(Debug, Clone)]
pub(crate) struct DiscoveredThreadFile {
    pub(crate) tid: u64,
    pub(crate) idx_path: PathBuf,
    pub(crate) ext_path: Option<PathBuf>,
    pub(crate) total_insns_hint: Option<u64>,
}

/// 从多线程 Trace 目录（含 `threads.json` 或裸 `tid_<tid>.idx` 文件）安全发现全部线程流
pub(crate) fn discover_thread_dir(
    dir: &Path,
) -> EmuResult<(Option<String>, Vec<DiscoveredThreadFile>)> {
    let manifest_path = dir.join("threads.json");
    if manifest_path.is_file() {
        let text = fs::read_to_string(&manifest_path)?;
        let (level, parsed) = parse_threads_manifest_json(&text)?;
        let mut out = Vec::with_capacity(parsed.len());
        for entry in parsed {
            let idx_path = resolve_thread_file_in_dir(
                dir,
                entry.idx_path.as_deref(),
                &format!("tid_{}.idx", entry.tid),
            )
            .ok_or_else(|| {
                invalid_data(format!(
                    "threads.json 中线程 tid={} 对应的 .idx 文件在目录 {} 中不存在",
                    entry.tid,
                    dir.display()
                ))
            })?;
            let ext_path = if let Some(ref ep_raw) = entry.ext_path {
                resolve_thread_file_in_dir(
                    dir,
                    Some(ep_raw.as_str()),
                    &format!("tid_{}.ext", entry.tid),
                )
            } else {
                None
            };
            let insns_hint = if entry.recorded_insns > 0 {
                entry.recorded_insns
            } else {
                entry.total_insns
            };
            out.push(DiscoveredThreadFile {
                tid: entry.tid,
                idx_path,
                ext_path,
                total_insns_hint: Some(insns_hint),
            });
        }
        out.sort_unstable_by_key(|d| d.tid);
        for w in out.windows(2) {
            if w[0].tid == w[1].tid {
                return Err(invalid_data(format!(
                    "threads.json 存在重复线程 tid={}",
                    w[0].tid
                )));
            }
        }
        return Ok((level, out));
    }

    // 无 threads.json 时自动扫描目录内 `tid_<tid>.idx` 文件
    let mut out = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let Some(rest) = fname
            .strip_prefix("tid_")
            .and_then(|s| s.strip_suffix(".idx"))
        else {
            continue;
        };
        let Ok(tid) = rest.parse::<u64>() else {
            continue;
        };
        let ext_cand = dir.join(format!("tid_{tid}.ext"));
        let ext_path = ext_cand.is_file().then_some(ext_cand);
        out.push(DiscoveredThreadFile {
            tid,
            idx_path: path,
            ext_path,
            total_insns_hint: None,
        });
    }
    out.sort_unstable_by_key(|d| d.tid);
    Ok((None, out))
}

fn resolve_thread_file_in_dir(
    dir: &Path,
    manifest_raw: Option<&str>,
    default_name: &str,
) -> Option<PathBuf> {
    let direct = dir.join(default_name);
    if direct.is_file() {
        return Some(direct);
    }
    if let Some(raw) = manifest_raw {
        // 仅取 basename 在 dir 内解析，既支持目录搬迁又杜绝任意路径穿越
        if let Some(fname) = Path::new(raw).file_name() {
            let cand = dir.join(fname);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

struct ParsedManifestThread {
    tid: u64,
    idx_path: Option<String>,
    ext_path: Option<String>,
    total_insns: u64,
    recorded_insns: u64,
}

/// 零依赖纯 Rust 解析 `ThreadTracePool` 产出的 `threads.json` 清单
fn parse_threads_manifest_json(
    text: &str,
) -> EmuResult<(Option<String>, Vec<ParsedManifestThread>)> {
    const MAX_JSON_DEPTH: usize = 64;
    let bytes = text.as_bytes();
    let mut pos = 0usize;

    fn skip_ws(b: &[u8], pos: &mut usize) {
        while *pos < b.len() && b[*pos].is_ascii_whitespace() {
            *pos += 1;
        }
    }

    fn parse_hex4(b: &[u8], pos: &mut usize) -> EmuResult<u32> {
        if *pos + 4 > b.len() {
            return Err(invalid_data("threads.json 解析失败：无效 \\u 转义"));
        }
        let hex = std::str::from_utf8(&b[*pos..*pos + 4])
            .map_err(|_| invalid_data("threads.json 无效 UTF-8"))?;
        let code = u32::from_str_radix(hex, 16)
            .map_err(|_| invalid_data("threads.json 无效 \\u 十六进制"))?;
        *pos += 4;
        Ok(code)
    }

    fn parse_str(text: &str, pos: &mut usize) -> EmuResult<String> {
        let b = text.as_bytes();
        skip_ws(b, pos);
        if *pos >= b.len() || b[*pos] != b'"' {
            return Err(invalid_data("threads.json 解析失败：期望字符串"));
        }
        *pos += 1;
        let mut out = String::new();
        while *pos < b.len() {
            let c = b[*pos];
            *pos += 1;
            match c {
                b'"' => return Ok(out),
                b'\\' => {
                    if *pos >= b.len() {
                        return Err(invalid_data("threads.json 解析失败：未闭合转义符"));
                    }
                    let esc = b[*pos];
                    *pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0c'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = parse_hex4(b, pos)?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                if *pos + 6 > b.len() || b[*pos] != b'\\' || b[*pos + 1] != b'u' {
                                    return Err(invalid_data(
                                        "threads.json 解析失败：孤立 UTF-16 高代理项",
                                    ));
                                }
                                *pos += 2;
                                let low = parse_hex4(b, pos)?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(invalid_data(
                                        "threads.json 解析失败：无效 UTF-16 低代理项",
                                    ));
                                }
                                let combined = 0x10000 + (((code - 0xD800) << 10) | (low - 0xDC00));
                                let ch = char::from_u32(combined).ok_or_else(|| {
                                    invalid_data("threads.json 解析失败：无效 Unicode 代理对")
                                })?;
                                out.push(ch);
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return Err(invalid_data(
                                    "threads.json 解析失败：孤立 UTF-16 低代理项",
                                ));
                            } else {
                                let ch = char::from_u32(code).ok_or_else(|| {
                                    invalid_data("threads.json 解析失败：无效 \\u 码点")
                                })?;
                                out.push(ch);
                            }
                        }
                        other => out.push(other as char),
                    }
                }
                other => {
                    // 保留多字节 UTF-8 字符（直接切片 &text[start..]，O(1)）
                    if other < 0x80 {
                        out.push(other as char);
                    } else {
                        let start = *pos - 1;
                        let ch = text
                            .get(start..)
                            .and_then(|s| s.chars().next())
                            .ok_or_else(|| invalid_data("threads.json 非法 UTF-8"))?;
                        out.push(ch);
                        *pos = start + ch.len_utf8();
                    }
                }
            }
        }
        Err(invalid_data("threads.json 解析失败：未闭合字符串"))
    }

    fn parse_u64(b: &[u8], pos: &mut usize) -> EmuResult<u64> {
        skip_ws(b, pos);
        let start = *pos;
        while *pos < b.len() && b[*pos].is_ascii_digit() {
            *pos += 1;
        }
        if *pos == start {
            return Err(invalid_data("threads.json 解析失败：期望无符号整数"));
        }
        let s = std::str::from_utf8(&b[start..*pos])
            .map_err(|_| invalid_data("threads.json 数字非 UTF-8"))?;
        s.parse::<u64>()
            .map_err(|_| invalid_data(format!("threads.json 无效整数: {s}")))
    }

    fn parse_opt_str(text: &str, pos: &mut usize) -> EmuResult<Option<String>> {
        let b = text.as_bytes();
        skip_ws(b, pos);
        if b[*pos..].starts_with(b"null") {
            *pos += 4;
            Ok(None)
        } else {
            Ok(Some(parse_str(text, pos)?))
        }
    }

    fn skip_json_value(text: &str, pos: &mut usize, depth: usize) -> EmuResult<()> {
        if depth > MAX_JSON_DEPTH {
            return Err(invalid_data("threads.json 嵌套深度超出安全上限"));
        }
        let b = text.as_bytes();
        skip_ws(b, pos);
        if *pos >= b.len() {
            return Err(invalid_data("threads.json 意外结束"));
        }
        match b[*pos] {
            b'"' => {
                let _ = parse_str(text, pos)?;
                Ok(())
            }
            b'{' => {
                *pos += 1;
                skip_ws(b, pos);
                if *pos < b.len() && b[*pos] == b'}' {
                    *pos += 1;
                    return Ok(());
                }
                loop {
                    let _ = parse_str(text, pos)?;
                    skip_ws(b, pos);
                    if *pos >= b.len() || b[*pos] != b':' {
                        return Err(invalid_data("threads.json 期望 ':'"));
                    }
                    *pos += 1;
                    skip_json_value(text, pos, depth + 1)?;
                    skip_ws(b, pos);
                    if *pos < b.len() && b[*pos] == b',' {
                        *pos += 1;
                    } else if *pos < b.len() && b[*pos] == b'}' {
                        *pos += 1;
                        return Ok(());
                    } else {
                        return Err(invalid_data("threads.json 对象未正常闭合"));
                    }
                }
            }
            b'[' => {
                *pos += 1;
                skip_ws(b, pos);
                if *pos < b.len() && b[*pos] == b']' {
                    *pos += 1;
                    return Ok(());
                }
                loop {
                    skip_json_value(text, pos, depth + 1)?;
                    skip_ws(b, pos);
                    if *pos < b.len() && b[*pos] == b',' {
                        *pos += 1;
                    } else if *pos < b.len() && b[*pos] == b']' {
                        *pos += 1;
                        return Ok(());
                    } else {
                        return Err(invalid_data("threads.json 数组未正常闭合"));
                    }
                }
            }
            _ => {
                let start = *pos;
                while *pos < b.len()
                    && !matches!(b[*pos], b',' | b'}' | b']')
                    && !b[*pos].is_ascii_whitespace()
                {
                    *pos += 1;
                }
                if *pos == start {
                    return Err(invalid_data("threads.json 期望有效 JSON 值"));
                }
                Ok(())
            }
        }
    }

    skip_ws(bytes, &mut pos);
    if pos >= bytes.len() || bytes[pos] != b'{' {
        return Err(invalid_data("threads.json 根元素必须是 JSON 对象"));
    }
    pos += 1;

    let mut level: Option<String> = None;
    let mut threads: Vec<ParsedManifestThread> = Vec::new();

    loop {
        skip_ws(bytes, &mut pos);
        if pos < bytes.len() && bytes[pos] == b'}' {
            pos += 1;
            break;
        }
        let key = parse_str(text, &mut pos)?;
        skip_ws(bytes, &mut pos);
        if pos >= bytes.len() || bytes[pos] != b':' {
            return Err(invalid_data("threads.json 期望 ':'"));
        }
        pos += 1;
        match key.as_str() {
            "level" => {
                level = parse_opt_str(text, &mut pos)?;
            }
            "threads" => {
                skip_ws(bytes, &mut pos);
                if pos >= bytes.len() || bytes[pos] != b'[' {
                    return Err(invalid_data("threads.json 中 threads 必须是数组"));
                }
                pos += 1;
                loop {
                    skip_ws(bytes, &mut pos);
                    if pos < bytes.len() && bytes[pos] == b']' {
                        pos += 1;
                        break;
                    }
                    if pos >= bytes.len() || bytes[pos] != b'{' {
                        return Err(invalid_data("threads.json 线程项必须是对象"));
                    }
                    pos += 1;
                    let mut tid: Option<u64> = None;
                    let mut idx_path: Option<String> = None;
                    let mut ext_path: Option<String> = None;
                    let mut total_insns: u64 = 0;
                    let mut recorded_insns: u64 = 0;
                    loop {
                        skip_ws(bytes, &mut pos);
                        if pos < bytes.len() && bytes[pos] == b'}' {
                            pos += 1;
                            break;
                        }
                        let fk = parse_str(text, &mut pos)?;
                        skip_ws(bytes, &mut pos);
                        if pos >= bytes.len() || bytes[pos] != b':' {
                            return Err(invalid_data("threads.json 线程对象期望 ':'"));
                        }
                        pos += 1;
                        match fk.as_str() {
                            "tid" => tid = Some(parse_u64(bytes, &mut pos)?),
                            "idx_path" => idx_path = parse_opt_str(text, &mut pos)?,
                            "ext_path" => ext_path = parse_opt_str(text, &mut pos)?,
                            "total_insns" => total_insns = parse_u64(bytes, &mut pos)?,
                            "recorded_insns" => recorded_insns = parse_u64(bytes, &mut pos)?,
                            _ => skip_json_value(text, &mut pos, 0)?,
                        }
                        skip_ws(bytes, &mut pos);
                        if pos < bytes.len() && bytes[pos] == b',' {
                            pos += 1;
                        } else if pos < bytes.len() && bytes[pos] == b'}' {
                            pos += 1;
                            break;
                        } else {
                            return Err(invalid_data("threads.json 线程对象格式错误"));
                        }
                    }
                    let tid =
                        tid.ok_or_else(|| invalid_data("threads.json 线程项缺少 tid 字段"))?;
                    threads.push(ParsedManifestThread {
                        tid,
                        idx_path,
                        ext_path,
                        total_insns,
                        recorded_insns,
                    });
                    skip_ws(bytes, &mut pos);
                    if pos < bytes.len() && bytes[pos] == b',' {
                        pos += 1;
                    } else if pos < bytes.len() && bytes[pos] == b']' {
                        pos += 1;
                        break;
                    } else {
                        return Err(invalid_data("threads.json threads 数组格式错误"));
                    }
                }
            }
            _ => skip_json_value(text, &mut pos, 0)?,
        }
        skip_ws(bytes, &mut pos);
        if pos < bytes.len() && bytes[pos] == b',' {
            pos += 1;
        } else if pos < bytes.len() && bytes[pos] == b'}' {
            pos += 1;
            break;
        } else {
            return Err(invalid_data("threads.json 顶层对象格式错误"));
        }
    }

    skip_ws(bytes, &mut pos);
    if pos != bytes.len() {
        return Err(invalid_data("threads.json 顶层对象后存在多余内容"));
    }

    Ok((level, threads))
}

fn format_unpacked_threads_manifest(
    level_str: &str,
    entries: &[(u64, PathBuf, Option<PathBuf>, u64, u64)],
) -> String {
    let mut json = String::with_capacity(128 + entries.len() * 192);
    let _ = writeln!(json, "{{");
    let _ = writeln!(json, "  \"version\": 1,");
    let _ = writeln!(json, "  \"level\": \"{}\",", archive_json_escape(level_str));
    let _ = writeln!(json, "  \"threads\": [");
    for (i, (tid, idx_p, ext_p, insns, exts)) in entries.iter().enumerate() {
        let idx_val = format!("\"{}\"", archive_json_escape(&idx_p.to_string_lossy()));
        let ext_val = match ext_p {
            Some(p) => format!("\"{}\"", archive_json_escape(&p.to_string_lossy())),
            None => "null".to_string(),
        };
        let comma = if i + 1 < entries.len() { "," } else { "" };
        let _ = writeln!(json, "    {{");
        let _ = writeln!(json, "      \"tid\": {tid},");
        let _ = writeln!(json, "      \"idx_path\": {idx_val},");
        let _ = writeln!(json, "      \"ext_path\": {ext_val},");
        let _ = writeln!(json, "      \"total_insns\": {insns},");
        let _ = writeln!(json, "      \"recorded_insns\": {insns},");
        let _ = writeln!(json, "      \"dropped_insns\": 0,");
        let _ = writeln!(json, "      \"ext_records\": {exts},");
        let _ = writeln!(json, "      \"dropped_ext\": 0");
        let _ = writeln!(json, "    }}{comma}");
    }
    let _ = writeln!(json, "  ]");
    let _ = writeln!(json, "}}");
    json
}

fn archive_json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn sanitize_meta_value(raw: &str) -> String {
    raw.chars()
        .filter(|&c| c != '\n' && c != '\r' && c != '\0')
        .collect::<String>()
        .trim()
        .to_string()
}

fn encode_meta(meta: &BTreeMap<String, String>) -> Vec<u8> {
    let mut out = String::new();
    for (k, v) in meta {
        out.push_str(k);
        out.push('=');
        out.push_str(v);
        out.push('\n');
    }
    out.into_bytes()
}

fn decode_meta(bytes: &[u8]) -> EmuResult<BTreeMap<String, String>> {
    let text = std::str::from_utf8(bytes)
        .map_err(|e| invalid_data(format!(".rtrace 元数据不是合法 UTF-8: {e}")))?;
    let mut map = BTreeMap::new();
    for line in text.lines() {
        if let Some((k, v)) = line.split_once('=') {
            let key = k.trim();
            if !key.is_empty() {
                map.insert(key.to_string(), v.to_string());
            }
        }
    }
    Ok(map)
}

fn sanitize_file_stem(raw: &str, strict: bool) -> EmuResult<String> {
    const WIN_RESERVED: &[&str] = &[
        "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8",
        "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
    ];
    let trimmed_raw = raw.trim();
    if trimmed_raw.is_empty()
        || trimmed_raw.len() > 200
        || trimmed_raw.contains('/')
        || trimmed_raw.contains('\\')
        || trimmed_raw.contains('\0')
        || trimmed_raw.contains("..")
    {
        return Err(invalid_data(format!(
            "无效或不安全的解包文件名前缀: `{raw}`"
        )));
    }
    let out: String = if strict {
        if !trimmed_raw
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
        {
            return Err(invalid_data(format!(
                "解包文件名前缀仅支持 ASCII 字母/数字/下划线/连字符/点号: `{raw}`"
            )));
        }
        trimmed_raw.to_string()
    } else {
        trimmed_raw
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.') {
                    c
                } else {
                    '_'
                }
            })
            .collect()
    };
    let final_stem = out.trim_matches('.');
    if final_stem.is_empty() || final_stem.contains("..") {
        return Err(invalid_data(format!(
            "无效或不安全的解包文件名前缀: `{raw}`"
        )));
    }
    let base_upper = final_stem
        .split('.')
        .next()
        .unwrap_or("")
        .to_ascii_uppercase();
    if WIN_RESERVED.contains(&base_upper.as_str()) {
        return Err(invalid_data(format!(
            "解包文件名前缀 `{raw}` 命中系统保留设备名，已拒绝"
        )));
    }
    Ok(final_stem.to_string())
}

fn scan_active_idx_count(bytes: &[u8]) -> usize {
    let total = bytes.len() / size_of::<TraceRecord>();
    let mut count = 0usize;
    for i in 0..total {
        let rec = read_packed_unaligned::<TraceRecord>(bytes, i);
        let pc = rec.pc;
        let op = rec.opcode;
        if pc == 0 && op == 0 {
            break;
        }
        count += 1;
    }
    count
}

fn scan_active_ext_count(bytes: &[u8]) -> usize {
    let total = bytes.len() / size_of::<ExtRecord>();
    let mut count = 0usize;
    for i in 0..total {
        let rec = read_packed_unaligned::<ExtRecord>(bytes, i);
        if rec.kind == 0 {
            break;
        }
        count += 1;
    }
    count
}

#[inline]
fn read_packed_unaligned<T: Copy>(buf: &[u8], index: usize) -> T {
    let offset = index
        .checked_mul(size_of::<T>())
        .expect("record index overflow");
    let end = offset
        .checked_add(size_of::<T>())
        .expect("record offset overflow");
    assert!(end <= buf.len(), "record read out of bounds");
    // SAFETY: 已在 release 与 debug 模式下显式校验 end <= buf.len()，read_unaligned 读取 packed 结构体安全
    unsafe { ptr::read_unaligned(buf.as_ptr().add(offset) as *const T) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tracer::engine::{BinaryTracer, TraceSwitch};
    use crate::tracer::reader::TraceReader;
    use crate::tracer::record::{TraceFilter, TraceLevel};
    use crate::tracer::thread_pool::{ThreadTraceMode, ThreadTracePool};

    fn make_temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "runidbg_rtrace_v2_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_rtrace_v2_multi_thread_roundtrip_and_security_guards() {
        let root = make_temp_dir("roundtrip");
        let trace_dir = root.join("threads_dir");
        let mods = vec![TraceModuleInfo {
            name: "libdemo.so".to_string(),
            base: 0x7000_0000,
            size: 0x1_0000,
        }];

        let (mut pool, mut active) = ThreadTracePool::new(
            ThreadTraceMode::directory_with_capacity(&trace_dir, 64),
            TraceLevel::Full,
            TraceFilter::new(),
            TraceSwitch::new(true),
            mods.clone(),
            1001,
        )
        .unwrap();

        // Thread 1001 records 3 instructions + 1 mem write
        let mut regs1 = [0u64; 32];
        regs1[0] = 0x1111;
        active.record_step(0x7000_0100, 0xD280_0020, &regs1);
        active.record_mem_access(true, 0x8000_0000, 8, 0xDEAD_BEEF);
        regs1[0] = 0x2222;
        active.record_step(0x7000_0104, 0x9100_0400, &regs1);
        regs1[0] = 0x3333;
        active.record_step(0x7000_0108, 0xD65F_03C0, &regs1);

        // Switch to Thread 2002 and record 2 instructions + 2 mem accesses
        pool.switch_active_tracer(&mut active, 2002).unwrap();
        let mut regs2 = [0u64; 32];
        regs2[1] = 0xAAAA;
        active.record_step(0x7000_0200, 0xD280_0041, &regs2);
        active.record_mem_access(true, 0x9000_0000, 4, 0x1234_5678);
        active.record_mem_access(false, 0x9000_0000, 4, 0x1234_5678);
        regs2[1] = 0xBBBB;
        active.record_step(0x7000_0204, 0xD65F_03C0, &regs2);

        let summaries = pool.finalize_all(&mut active, &mods).unwrap();
        assert_eq!(summaries.len(), 2);

        // Verify TraceReader::list_threads & open_with_tid on multi-thread directory
        let dir_threads = TraceReader::list_threads(&trace_dir).unwrap();
        assert_eq!(dir_threads.len(), 2);
        assert_eq!(dir_threads[0].tid, 1001);
        assert_eq!(dir_threads[0].total_insns, 3);
        assert!(dir_threads[0].has_ext);
        assert_eq!(dir_threads[1].tid, 2002);
        assert_eq!(dir_threads[1].total_insns, 2);
        assert!(dir_threads[1].has_ext);

        let r_dir_2002 = TraceReader::open_with_tid(&trace_dir, None, Some(2002)).unwrap();
        assert_eq!(r_dir_2002.len(), 2);
        assert_eq!(r_dir_2002.ext_len(), 2);
        let dir_2002_pc0 = r_dir_2002.get(0).unwrap().pc;
        assert_eq!(dir_2002_pc0, 0x7000_0200);
        assert!(TraceReader::open_with_tid(&trace_dir, None, Some(9999)).is_err());

        // Pack into .rtrace v2 (compressed)
        let v2_path = root.join("multi.rtrace");
        let packed = TraceArchive::pack_thread_dir(
            &trace_dir,
            &v2_path,
            &TraceArchivePackOptions {
                base_addr: 0x7000_0000,
                note: Some("multi-thread v2 test".to_string()),
                compression_level: 6,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(packed.version, RTRACE_VERSION_MULTI);
        assert!(packed.is_multi_thread);
        assert!(packed.has_ext);
        assert!(packed.compressed);
        assert_eq!(packed.threads.len(), 2);
        assert_eq!(packed.idx_insns, 5);
        assert_eq!(packed.ext_events, 3);
        assert_eq!(packed.modules.len(), 1);
        assert!(packed.format_summary().contains("multi_thread=true"));

        // Inspect v2
        let inspected = TraceArchive::inspect(&v2_path).unwrap();
        assert_eq!(inspected.version, RTRACE_VERSION_MULTI);
        assert!(inspected.is_multi_thread);
        assert_eq!(inspected.threads, packed.threads);

        // load_buffers loads primary/first thread (tid=1001)
        let (idx_primary, ext_primary, info_primary) =
            TraceArchive::load_buffers(&v2_path).unwrap();
        assert_eq!(idx_primary.len(), 3 * size_of::<TraceRecord>());
        assert_eq!(ext_primary.as_ref().unwrap().len(), size_of::<ExtRecord>());
        assert!(info_primary.is_multi_thread);

        // load_thread_buffers random-access seek to tid=2002
        let (idx_2002, ext_2002, _) =
            TraceArchive::load_thread_buffers(&v2_path, Some(2002)).unwrap();
        assert_eq!(idx_2002.len(), 2 * size_of::<TraceRecord>());
        assert_eq!(ext_2002.as_ref().unwrap().len(), 2 * size_of::<ExtRecord>());
        assert!(TraceArchive::load_thread_buffers(&v2_path, Some(7777)).is_err());

        // TraceReader::list_threads & open_with_tid on .rtrace v2
        let v2_threads = TraceReader::list_threads(&v2_path).unwrap();
        assert_eq!(v2_threads.len(), 2);
        assert_eq!(v2_threads[0].tid, 1001);
        assert_eq!(v2_threads[1].tid, 2002);
        let r_v2_primary = TraceReader::open(&v2_path, None).unwrap();
        assert_eq!(r_v2_primary.len(), 3);
        let v2_primary_pc0 = r_v2_primary.get(0).unwrap().pc;
        assert_eq!(v2_primary_pc0, 0x7000_0100);
        assert_eq!(r_v2_primary.modules().len(), 1);
        let r_v2_2002 = TraceReader::open_with_tid(&v2_path, None, Some(2002)).unwrap();
        assert_eq!(r_v2_2002.len(), 2);
        assert_eq!(r_v2_2002.ext_len(), 2);
        let v2_2002_pc0 = r_v2_2002.get(0).unwrap().pc;
        assert_eq!(v2_2002_pc0, 0x7000_0200);

        // Unpack v2 to a new directory and verify overwrite guard
        let unpack_dir = root.join("unpacked_v2");
        let unp = TraceArchive::unpack(&v2_path, &unpack_dir, None, false).unwrap();
        assert!(unpack_dir.join("threads.json").is_file());
        assert!(unpack_dir.join("tid_1001.idx").is_file());
        assert!(unpack_dir.join("tid_1001.ext").is_file());
        assert!(unpack_dir.join("tid_2002.idx").is_file());
        assert!(unpack_dir.join("tid_2002.ext").is_file());
        assert!(unpack_dir.join("tid_1001.modules").is_file());
        assert_eq!(unp.idx_path, unpack_dir.join("tid_1001.idx"));
        assert_eq!(unp.ext_path, Some(unpack_dir.join("tid_1001.ext")));
        // Unpack v2 with stem_override must be rejected with a clear error
        assert!(TraceArchive::unpack(&v2_path, &unpack_dir, Some("custom_stem"), true).is_err());

        // Second unpack without overwrite must fail
        assert!(TraceArchive::unpack(&v2_path, &unpack_dir, None, false).is_err());
        // With overwrite=true must succeed
        assert!(TraceArchive::unpack(&v2_path, &unpack_dir, None, true).is_ok());

        let r_unp_2002 = TraceReader::open_with_tid(&unpack_dir, None, Some(2002)).unwrap();
        assert_eq!(r_unp_2002.len(), 2);
        assert_eq!(r_unp_2002.ext_len(), 2);

        // Uncompressed v2 (level=0) roundtrip
        let v2_raw = root.join("multi_raw.rtrace");
        let raw_info = TraceArchive::pack_thread_dir(
            &unpack_dir,
            &v2_raw,
            &TraceArchivePackOptions {
                compression_level: 0,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!raw_info.compressed);
        assert_eq!(raw_info.idx_comp_len, raw_info.idx_raw_len);
        let r_raw_2002 = TraceReader::open_with_tid(&v2_raw, None, Some(2002)).unwrap();
        assert_eq!(r_raw_2002.len(), 2);

        // Verify v1 archive & raw .idx compatibility with list_threads / open_with_tid
        let v1_path = root.join("single_v1.rtrace");
        TraceArchive::pack(
            unpack_dir.join("tid_1001.idx"),
            Some(&unpack_dir.join("tid_1001.ext")),
            &v1_path,
            &TraceArchivePackOptions::default(),
        )
        .unwrap();
        let v1_list = TraceReader::list_threads(&v1_path).unwrap();
        assert_eq!(v1_list.len(), 1);
        assert_eq!(v1_list[0].tid, 0);
        assert_eq!(
            TraceReader::open_with_tid(&v1_path, None, Some(0))
                .unwrap()
                .len(),
            3
        );
        assert!(TraceReader::open_with_tid(&v1_path, None, Some(1001)).is_err());

        let raw_idx_path = unpack_dir.join("tid_1001.idx");
        let raw_list = TraceReader::list_threads(&raw_idx_path).unwrap();
        assert_eq!(raw_list.len(), 1);
        assert_eq!(raw_list[0].tid, 0);
        assert_eq!(
            TraceReader::open_with_tid(&raw_idx_path, None, Some(0))
                .unwrap()
                .len(),
            3
        );
        assert!(TraceReader::open_with_tid(&raw_idx_path, None, Some(1001)).is_err());

        // Security guards on v2:
        let orig_bytes = fs::read(&v2_path).unwrap();
        // (a) Corrupt TOC byte -> inspect fails
        let mut bad_toc = orig_bytes.clone();
        let meta_len = u32::from_le_bytes(bad_toc[56..60].try_into().unwrap()) as usize;
        bad_toc[RTRACE_HEADER_SIZE + meta_len + 12] ^= 0xFF;
        let bad_toc_path = root.join("bad_toc.rtrace");
        fs::write(&bad_toc_path, &bad_toc).unwrap();
        assert!(TraceArchive::inspect(&bad_toc_path).is_err());

        // (b) Corrupt stream payload byte -> inspect passes header/TOC, load_thread_buffers fails stream CRC
        let mut bad_payload = orig_bytes.clone();
        let last_idx = bad_payload.len() - 1;
        bad_payload[last_idx] ^= 0x55;
        let bad_payload_path = root.join("bad_payload.rtrace");
        fs::write(&bad_payload_path, &bad_payload).unwrap();
        assert!(TraceArchive::inspect(&bad_payload_path).is_ok());
        assert!(TraceArchive::load_thread_buffers(&bad_payload_path, Some(2002)).is_err());

        // (c) Trailing garbage bytes -> inspect fails
        let mut trailing = orig_bytes.clone();
        trailing.push(0xAA);
        let trailing_path = root.join("trailing.rtrace");
        fs::write(&trailing_path, &trailing).unwrap();
        assert!(TraceArchive::inspect(&trailing_path).is_err());

        // Ensure BinaryTracer type import is exercised
        let _ = BinaryTracer::new_in_memory(1);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_v2_toc_consistency_validation_and_manifest_hardening() {
        use crate::tracer::reader::resolve_sibling_ext_path;

        let root = make_temp_dir("hardening");

        // 1. resolve_sibling_ext_path must return None for directories even if <dir>.ext exists
        let dir_cand = root.join("multi_dir");
        fs::create_dir_all(&dir_cand).unwrap();
        fs::write(root.join("multi_dir.ext"), b"dummy").unwrap();
        assert_eq!(resolve_sibling_ext_path(&dir_cand), None);

        // 2. discover_thread_dir prefers recorded_insns over total_insns (fallback only when 0)
        fs::write(dir_cand.join("tid_1.idx"), [0u8; 32]).unwrap();
        fs::write(dir_cand.join("tid_2.idx"), [0u8; 32]).unwrap();
        fs::write(
            dir_cand.join("threads.json"),
            r#"{
                "version": 1,
                "level": "fast",
                "threads": [
                    {"tid": 1, "idx_path": "tid_1.idx", "ext_path": null, "total_insns": 999, "recorded_insns": 42},
                    {"tid": 2, "idx_path": "tid_2.idx", "ext_path": null, "total_insns": 7, "recorded_insns": 0}
                ]
            }"#,
        )
        .unwrap();
        let (_, discovered) = discover_thread_dir(&dir_cand).unwrap();
        assert_eq!(discovered.len(), 2);
        assert_eq!(discovered[0].total_insns_hint, Some(42));
        assert_eq!(discovered[1].total_insns_hint, Some(7));

        // 3. parse_threads_manifest_json hardening tests
        // (a) UTF-16 surrogate pair + non-ASCII UTF-8
        let (lvl, ts) = parse_threads_manifest_json(
            r#"{"level": "reg_delta", "extra": "中文_\uD83D\uDE00", "threads": [{"tid": 5, "idx_path": "路径_\uD83D\uDE00.idx", "ext_path": null}]}"#,
        )
        .unwrap();
        assert_eq!(lvl.as_deref(), Some("reg_delta"));
        assert_eq!(ts.len(), 1);
        assert_eq!(ts[0].idx_path.as_deref(), Some("路径_😀.idx"));

        // (b) Unpaired high/low surrogates rejected
        assert!(parse_threads_manifest_json(r#"{"level": "\uD83D", "threads": []}"#).is_err());
        assert!(parse_threads_manifest_json(r#"{"level": "\uDE00", "threads": []}"#).is_err());
        assert!(
            parse_threads_manifest_json(r#"{"level": "\uD83D\u0041", "threads": []}"#).is_err()
        );

        // (c) Deeply nested JSON (depth > 64) rejected
        let mut deep = String::from(r#"{"x":"#);
        for _ in 0..70 {
            deep.push('[');
        }
        deep.push('0');
        for _ in 0..70 {
            deep.push(']');
        }
        deep.push_str(r#","threads":[]}"#);
        assert!(parse_threads_manifest_json(&deep).is_err());

        // (d) Empty value {"unknown": } rejected
        assert!(parse_threads_manifest_json(r#"{"unknown": }"#).is_err());

        // (e) Trailing garbage rejected
        assert!(parse_threads_manifest_json(r#"{"threads": []} garbage"#).is_err());

        // 4. v2 TOC consistency checks (recompute valid TOC & header CRCs so we specifically test the invariants)
        let build_v2_bytes = |entry: TraceArchiveThreadEntry, compressed: bool, has_ext: bool| {
            let meta_bytes = Vec::new();
            let toc_bytes = encode_v2_toc(std::slice::from_ref(&entry));
            let mut flags = RTRACE_FLAG_MULTI_THREAD;
            if compressed {
                flags |= RTRACE_FLAG_DEFLATE;
            }
            if has_ext {
                flags |= RTRACE_FLAG_HAS_EXT;
            }
            let hdr = encode_header_with_extra(
                &ParsedHeader {
                    version: RTRACE_VERSION_MULTI,
                    flags,
                    base_addr: 0,
                    idx_raw_len: entry.idx_raw_len,
                    idx_comp_len: entry.idx_comp_len,
                    idx_crc32: entry.idx_crc32,
                    ext_crc32: entry.ext_crc32,
                    ext_raw_len: entry.ext_raw_len,
                    ext_comp_len: entry.ext_comp_len,
                    meta_len: 0,
                },
                &meta_bytes,
                &toc_bytes,
            );
            let mut out = Vec::new();
            out.extend_from_slice(&hdr);
            out.extend_from_slice(&toc_bytes);
            out.resize(
                out.len() + (entry.idx_comp_len + entry.ext_comp_len) as usize,
                0,
            );
            out
        };

        let base_entry = TraceArchiveThreadEntry {
            tid: 1,
            idx_raw_len: size_of::<TraceRecord>() as u64,
            idx_comp_len: 4,
            idx_crc32: 0,
            ext_raw_len: size_of::<ExtRecord>() as u64,
            ext_comp_len: 4,
            ext_crc32: 0,
            total_insns: 1,
            ext_records: 1,
        };
        // Sanity: valid TOC passes header/TOC validation
        let valid_bytes = build_v2_bytes(base_entry.clone(), true, true);
        let mut cursor = io::Cursor::new(&valid_bytes);
        assert!(read_and_validate_header_meta_toc(&mut cursor, valid_bytes.len() as u64).is_ok());

        // (a) Mismatched total_insns rejected
        let mut bad_insns = base_entry.clone();
        bad_insns.total_insns = 99;
        let bytes_a = build_v2_bytes(bad_insns, true, true);
        let mut cur_a = io::Cursor::new(&bytes_a);
        assert!(read_and_validate_header_meta_toc(&mut cur_a, bytes_a.len() as u64).is_err());

        // (b) Mismatched ext_records rejected
        let mut bad_ext = base_entry.clone();
        bad_ext.ext_records = 77;
        let bytes_b = build_v2_bytes(bad_ext, true, true);
        let mut cur_b = io::Cursor::new(&bytes_b);
        assert!(read_and_validate_header_meta_toc(&mut cur_b, bytes_b.len() as u64).is_err());

        // (c) Compressed with idx_comp_len == 0 rejected
        let mut bad_comp_idx = base_entry.clone();
        bad_comp_idx.idx_comp_len = 0;
        let bytes_c = build_v2_bytes(bad_comp_idx, true, true);
        let mut cur_c = io::Cursor::new(&bytes_c);
        assert!(read_and_validate_header_meta_toc(&mut cur_c, bytes_c.len() as u64).is_err());

        // (d) Compressed with ext_raw_len > 0 && ext_comp_len == 0 rejected
        let mut bad_comp_ext = base_entry;
        bad_comp_ext.ext_comp_len = 0;
        let bytes_d = build_v2_bytes(bad_comp_ext, true, true);
        let mut cur_d = io::Cursor::new(&bytes_d);
        assert!(read_and_validate_header_meta_toc(&mut cur_d, bytes_d.len() as u64).is_err());

        let _ = fs::remove_dir_all(&root);
    }
}
