//! 离线 Trace 高级分析引擎：多模块地址解析、ELF/JNI/HLE 符号识别、离线字符串扫描与函数画像
//!
//! 全部纯 Rust 实现、零额外外部依赖，兼容 `--no-default-features` 与单文件 `.rtrace` 归档。

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use goblin::elf::Elf;

use crate::error::{EmuError, EmuResult};
use crate::loader::elf::prepare_elf_bytes;
use crate::tracer::reader::{DecodedInsnCache, TraceReader};
use crate::tracer::record::{ExtKind, ExtRecord, EXT_MEM_FLAG_FROM_HLE};

// ============================================================================
// 1. 多模块地址表（写入 `.rtrace` meta / 同级 `.modules` 伴生文件）
// ============================================================================

/// Trace 录制时捕获的已加载模块内存区间（用于离线自动还原 `libfoo.so+0xoffset`）
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceModuleInfo {
    pub name: String,
    pub base: u64,
    pub size: u64,
}

impl TraceModuleInfo {
    #[inline]
    pub fn contains(&self, pc: u64) -> bool {
        if self.size == 0 {
            return false;
        }
        pc >= self.base && pc < self.base.saturating_add(self.size)
    }

    #[inline]
    pub fn basename(&self) -> &str {
        let trimmed = self.name.trim().trim_end_matches(['/', '\\']);
        trimmed
            .rsplit(['/', '\\'])
            .next()
            .filter(|s| !s.is_empty())
            .unwrap_or(trimmed)
    }
}

/// 地址解析结果（支持多模块 `libxxx.so+0xoffset` 或单模块回退 `+0xoffset`）
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedAddr {
    pub module_name: Option<String>,
    pub offset: u64,
}

impl ResolvedAddr {
    /// 格式化为紧凑标签：`libfoo.so+0x1234` 或 `+0x1234`
    pub fn format_short(&self) -> String {
        match &self.module_name {
            Some(m) if !m.is_empty() => format!("{m}+0x{:x}", self.offset),
            _ => format!("+0x{:x}", self.offset),
        }
    }
}

fn sanitize_module_field(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches(['/', '\\']);
    let base = trimmed
        .rsplit(['/', '\\'])
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or(trimmed);
    base.chars()
        .map(|c| match c {
            ':' | ';' | '\r' | '\n' | '\0' => '_',
            _ => c,
        })
        .collect::<String>()
        .trim()
        .to_string()
}

/// 将模块表编码为紧凑 UTF-8 单行字符串：`<base_hex>:<size_hex>:<name>;...`
pub fn encode_modules_meta(modules: &[TraceModuleInfo]) -> String {
    let mut dedup: Vec<TraceModuleInfo> = Vec::with_capacity(modules.len());
    for m in modules {
        if m.base == 0 || m.size == 0 || m.name.trim().is_empty() {
            continue;
        }
        let clean_name = sanitize_module_field(&m.name);
        if clean_name.is_empty() {
            continue;
        }
        if let Some(existing) = dedup.iter_mut().find(|e| e.base == m.base) {
            if m.size > existing.size {
                existing.size = m.size;
            }
        } else {
            dedup.push(TraceModuleInfo {
                name: clean_name,
                base: m.base,
                size: m.size,
            });
        }
    }
    dedup.sort_by_key(|m| m.base);
    dedup
        .into_iter()
        .map(|m| format!("{:x}:{:x}:{}", m.base, m.size, m.name))
        .collect::<Vec<_>>()
        .join(";")
}

/// 解析 `.rtrace` `meta["modules"]` 或 `.modules` 伴生文件内容
pub fn decode_modules_meta(raw: &str) -> Vec<TraceModuleInfo> {
    let mut out = Vec::new();
    for part in raw.split([';', '\n']) {
        let trimmed = part.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut it = trimmed.splitn(3, ':');
        let (Some(b_s), Some(sz_s), Some(name_s)) = (it.next(), it.next(), it.next()) else {
            continue;
        };
        fn strip_hex(s: &str) -> &str {
            let t = s.trim();
            t.strip_prefix("0x")
                .or_else(|| t.strip_prefix("0X"))
                .unwrap_or(t)
        }
        let Ok(base) = u64::from_str_radix(strip_hex(b_s), 16) else {
            continue;
        };
        let Ok(size) = u64::from_str_radix(strip_hex(sz_s), 16) else {
            continue;
        };
        let name = name_s.trim();
        if base == 0 || size == 0 || name.is_empty() {
            continue;
        }
        out.push(TraceModuleInfo {
            name: name.to_string(),
            base,
            size,
        });
    }
    out.sort_by_key(|m| m.base);
    out
}

/// 定位与 `trace.idx` 同目录的伴生 `.modules` 文件
pub fn resolve_sibling_modules_path(idx_path: &Path) -> Option<PathBuf> {
    let replaced = idx_path.with_extension("modules");
    if replaced != idx_path && replaced.is_file() {
        return Some(replaced);
    }
    let mut appended = idx_path.as_os_str().to_os_string();
    appended.push(".modules");
    let appended_path = PathBuf::from(appended);
    if appended_path.is_file() {
        return Some(appended_path);
    }
    None
}

/// 为 mmap 落盘的 `trace.idx` 写出同级 `<stem>.modules` 伴生模块表
pub fn write_modules_sidecar(idx_path: &Path, modules: &[TraceModuleInfo]) -> io::Result<()> {
    let encoded = encode_modules_meta(modules);
    if encoded.is_empty() {
        return Ok(());
    }
    let out_path = if idx_path.extension().is_some() {
        idx_path.with_extension("modules")
    } else {
        let mut s = idx_path.as_os_str().to_os_string();
        s.push(".modules");
        PathBuf::from(s)
    };
    let lines = encoded.replace(';', "\n") + "\n";
    fs::write(out_path, lines)
}

/// 解析地址所属模块及偏移（优先多模块表，未命中时回退单 `--base`）
pub fn resolve_addr_in_modules(
    modules: &[TraceModuleInfo],
    pc: u64,
    fallback_base: u64,
) -> Option<ResolvedAddr> {
    for m in modules {
        if m.contains(pc) {
            return Some(ResolvedAddr {
                module_name: Some(m.basename().to_string()),
                offset: pc - m.base,
            });
        }
    }
    if fallback_base != 0 && pc >= fallback_base {
        return Some(ResolvedAddr {
            module_name: None,
            offset: pc - fallback_base,
        });
    }
    None
}

// ============================================================================
// 2. ELF / JNI / 模块符号解析器
// ============================================================================

/// 外部 ELF 符号源（CLI `--elf <path[@0xbase]>`）
#[derive(Debug, Clone)]
pub struct ElfSymbolSource {
    pub path: PathBuf,
    pub base_override: Option<u64>,
}

/// 单个外部 ELF 符号文件最大读取大小（256 MiB，防 `/dev/zero` 或恶意大文件 OOM）
const MAX_ELF_SYMBOL_FILE_BYTES: u64 = 256 * 1024 * 1024;

/// 解析 `<path>` 或 `<path>@0x<base>` 格式
pub fn parse_elf_source_spec(spec: &str) -> Result<ElfSymbolSource, String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err("无效的 --elf 参数：路径为空".to_string());
    }
    // 若完整路径本身就是已存在的普通文件（例如文件名中含 `@`），优先直接按路径加载
    if Path::new(trimmed).is_file() {
        return Ok(ElfSymbolSource {
            path: PathBuf::from(trimmed),
            base_override: None,
        });
    }
    if let Some((p, base_str)) = trimmed.rsplit_once('@') {
        let p_trim = p.trim();
        let b = base_str.trim();
        if p_trim.is_empty() {
            return Err(format!("无效的 --elf 参数 `{spec}`：缺少 ELF 文件路径"));
        }
        let parsed = if let Some(hex) = b.strip_prefix("0x").or_else(|| b.strip_prefix("0X")) {
            u64::from_str_radix(hex, 16)
        } else {
            b.parse::<u64>()
        };
        match parsed {
            Ok(base) => {
                return Ok(ElfSymbolSource {
                    path: PathBuf::from(p_trim),
                    base_override: Some(base),
                });
            }
            Err(_) => {
                if b.starts_with("0x")
                    || b.starts_with("0X")
                    || Path::new(p_trim).is_file()
                    || !b.contains(['/', '\\'])
                {
                    return Err(format!(
                        "无效的 --elf 基址 `{b}`（请使用 `<path>@0x<hex>`，例如 `libfoo.so@0x40000000`）"
                    ));
                }
            }
        }
    }
    Ok(ElfSymbolSource {
        path: PathBuf::from(trimmed),
        base_override: None,
    })
}

/// 离线符号与模块地址解析器（融合 `.rtrace` 模块表、用户 `--elf` `.dynsym`/`.symtab` 与 JNI 1.6 虚表）
#[derive(Debug, Clone, Default)]
pub struct SymbolResolver {
    modules: Vec<TraceModuleInfo>,
    fallback_base: u64,
    exact_symbols: HashMap<u64, String>,
    /// `(start_pc, size, name)` 按 `start_pc` 升序排列，支持函数体内偏移反查
    sorted_symbols: Vec<(u64, u64, String)>,
}

impl SymbolResolver {
    pub fn from_reader(reader: &TraceReader, fallback_base: u64) -> Self {
        let eff_base = if fallback_base != 0 {
            fallback_base
        } else {
            reader.archive_base_addr().unwrap_or(0)
        };
        Self {
            modules: reader.modules().to_vec(),
            fallback_base: eff_base,
            exact_symbols: HashMap::new(),
            sorted_symbols: Vec::new(),
        }
    }

    pub fn modules(&self) -> &[TraceModuleInfo] {
        &self.modules
    }

    pub fn fallback_base(&self) -> u64 {
        self.fallback_base
    }

    /// 加载 ELF（`.dynsym` + `.symtab`）符号并绑定到对应运行时基址，返回新增符号数
    pub fn load_elf(&mut self, path: &Path, base_override: Option<u64>) -> EmuResult<usize> {
        let meta = fs::metadata(path)?;
        if !meta.is_file() {
            return Err(EmuError::InvalidElf(format!(
                "ELF 符号路径 `{}` 不是普通文件",
                path.display()
            )));
        }
        if meta.len() > MAX_ELF_SYMBOL_FILE_BYTES {
            return Err(EmuError::InvalidElf(format!(
                "ELF 符号文件 `{}` 体积 {} 字节超出上限 ({MAX_ELF_SYMBOL_FILE_BYTES} 字节)",
                path.display(),
                meta.len()
            )));
        }
        let bytes = fs::read(path)?;
        let prepared = prepare_elf_bytes(&bytes);
        let elf = Elf::parse(&prepared).map_err(|e| {
            EmuError::InvalidElf(format!("解析 ELF 符号文件 `{}` 失败: {e}", path.display()))
        })?;

        let min_vaddr = elf
            .program_headers
            .iter()
            .filter(|ph| ph.p_type == goblin::elf::program_header::PT_LOAD && ph.p_memsz > 0)
            .map(|ph| ph.p_vaddr & !0xFFF)
            .min()
            .unwrap_or(0);
        let max_end = elf
            .program_headers
            .iter()
            .filter(|ph| ph.p_type == goblin::elf::program_header::PT_LOAD && ph.p_memsz > 0)
            .map(|ph| ph.p_vaddr.saturating_add(ph.p_memsz))
            .max()
            .unwrap_or(0);
        let image_size = max_end.saturating_sub(min_vaddr);

        let elf_basename = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        let soname = elf.soname.unwrap_or(elf_basename);

        let is_et_exec = elf.header.e_type == goblin::elf::header::ET_EXEC;
        let matched_base = if let Some(b) = base_override {
            b
        } else if let Some(m) = self.modules.iter().find(|m| {
            let mb = m.basename();
            mb.eq_ignore_ascii_case(elf_basename) || mb.eq_ignore_ascii_case(soname)
        }) {
            m.base
        } else if is_et_exec && min_vaddr != 0 {
            min_vaddr
        } else if self.modules.len() == 1 {
            self.modules[0].base
        } else if self.modules.is_empty() && self.fallback_base != 0 {
            self.fallback_base
        } else {
            return Err(EmuError::InvalidElf(format!(
                "无法为 `{}` 自动匹配运行基址（当前模块表含 {} 个模块）；请显式指定 `--elf {}@0x<base>`",
                path.display(),
                self.modules.len(),
                path.display()
            )));
        };

        if matched_base != 0
            && image_size > 0
            && !self.modules.iter().any(|m| m.base == matched_base)
        {
            self.modules.push(TraceModuleInfo {
                name: if !soname.is_empty() {
                    soname.to_string()
                } else {
                    elf_basename.to_string()
                },
                base: matched_base,
                size: image_size,
            });
            self.modules.sort_by_key(|m| m.base);
        }

        let mut loaded = 0usize;
        let mut insert_sym = |st_value: u64, st_size: u64, name: &str| {
            if st_value == 0 || name.is_empty() {
                return;
            }
            let rel = st_value.saturating_sub(min_vaddr);
            let pc = matched_base.wrapping_add(rel);
            match self.exact_symbols.entry(pc) {
                std::collections::hash_map::Entry::Vacant(v) => {
                    v.insert(name.to_string());
                    loaded += 1;
                }
                std::collections::hash_map::Entry::Occupied(mut o) => {
                    if o.get().starts_with("$x") || o.get().starts_with("$d") {
                        *o.get_mut() = name.to_string();
                    }
                }
            }
            if st_size > 0 {
                self.sorted_symbols.push((pc, st_size, name.to_string()));
            }
        };

        const SHN_LORESERVE: usize = 0xFF00;
        const STT_NOTYPE: u8 = 0;
        const STT_GNU_IFUNC: u8 = 10;
        let is_func_sym = |sym: &goblin::elf::Sym| -> bool {
            sym.st_shndx != 0
                && sym.st_shndx < SHN_LORESERVE
                && sym.st_value != 0
                && (sym.is_function() || sym.st_type() == STT_GNU_IFUNC)
        };
        let is_exec_notype_sym = |sym: &goblin::elf::Sym| -> bool {
            if sym.st_shndx == 0
                || sym.st_shndx >= SHN_LORESERVE
                || sym.st_value == 0
                || sym.st_type() != STT_NOTYPE
            {
                return false;
            }
            if let Some(sh) = elf.section_headers.get(sym.st_shndx) {
                (sh.sh_flags & (goblin::elf::section_header::SHF_EXECINSTR as u64)) != 0
            } else {
                // 节头表被丢弃或被 dump 工具截断（如仅保留合成节头）时，回退按 PT_LOAD 可执行段 (PF_X) 判定
                elf.program_headers.iter().any(|ph| {
                    ph.p_type == goblin::elf::program_header::PT_LOAD
                        && (ph.p_flags & goblin::elf::program_header::PF_X) != 0
                        && sym.st_value >= ph.p_vaddr
                        && sym.st_value < ph.p_vaddr.saturating_add(ph.p_memsz)
                })
            }
        };
        let valid_sym_name = |name: &str| !name.starts_with('$') && !name.starts_with(".L");
        // 第一遍：优先载入全部 STT_FUNC / STT_GNU_IFUNC（避免 STB_LOCAL 的 STT_NOTYPE 局部标签遮盖真实函数名）
        for sym in elf.dynsyms.iter() {
            if is_func_sym(&sym) {
                if let Some(name) = elf.dynstrtab.get_at(sym.st_name) {
                    if valid_sym_name(name) {
                        insert_sym(sym.st_value, sym.st_size, name);
                    }
                }
            }
        }
        for sym in elf.syms.iter() {
            if is_func_sym(&sym) {
                if let Some(name) = elf.strtab.get_at(sym.st_name) {
                    if valid_sym_name(name) {
                        insert_sym(sym.st_value, sym.st_size, name);
                    }
                }
            }
        }
        // 第二遍：补充手写 ARM64 汇编函数（STT_NOTYPE 且位于 SHF_EXECINSTR 段）
        for sym in elf.dynsyms.iter() {
            if is_exec_notype_sym(&sym) {
                if let Some(name) = elf.dynstrtab.get_at(sym.st_name) {
                    if valid_sym_name(name) {
                        insert_sym(sym.st_value, sym.st_size, name);
                    }
                }
            }
        }
        for sym in elf.syms.iter() {
            if is_exec_notype_sym(&sym) {
                if let Some(name) = elf.strtab.get_at(sym.st_name) {
                    if valid_sym_name(name) {
                        insert_sym(sym.st_value, sym.st_size, name);
                    }
                }
            }
        }

        // 按 (start 升序, size 降序) 排序，并对相同 start 去重保留最大区间符号
        self.sorted_symbols
            .sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
        self.sorted_symbols.dedup_by(|a, b| a.0 == b.0);
        Ok(loaded)
    }

    pub fn resolve_addr(&self, pc: u64) -> Option<ResolvedAddr> {
        resolve_addr_in_modules(&self.modules, pc, self.fallback_base)
    }

    /// 返回精确或函数内偏移符号名（如 `crc32` 或 `crc32+0x14`）
    pub fn resolve_symbol(&self, pc: u64) -> Option<String> {
        if let Some(name) = self.exact_symbols.get(&pc) {
            return Some(name.clone());
        }
        if self.sorted_symbols.is_empty() {
            return None;
        }
        let pos = self
            .sorted_symbols
            .partition_point(|(start, _, _)| *start <= pc);
        let back_limit = pos.saturating_sub(8);
        for idx in (back_limit..pos).rev() {
            let (start, size, ref name) = self.sorted_symbols[idx];
            if size > 0 && pc < start.saturating_add(size) {
                let off = pc - start;
                if off == 0 {
                    return Some(name.clone());
                }
                return Some(format!("{name}+0x{off:x}"));
            }
        }
        None
    }

    /// 格式化为 CLI 括号标签：` [libfoo.so+0x1234]` 或 ` [+0x1234]`（无模块与基址时返回空串）
    pub fn format_rel_bracket(&self, pc: u64) -> String {
        match self.resolve_addr(pc) {
            Some(r) => format!(" [{}]", r.format_short()),
            None => String::new(),
        }
    }

    /// 格式化为模块+符号复合标签：` [libfoo.so+0x1234 sym]`
    pub fn format_rel_and_sym(&self, pc: u64) -> String {
        let loc = self.resolve_addr(pc).map(|r| r.format_short());
        let sym = self.resolve_symbol(pc);
        match (loc, sym) {
            (Some(l), Some(s)) => format!(" [{l} {s}]"),
            (Some(l), None) => format!(" [{l}]"),
            (None, Some(s)) => format!(" [{s}]"),
            (None, None) => String::new(),
        }
    }
}

/// 标准 JNI 1.6 `JNINativeInterface` 虚表字节偏移（`index * 8`）→ 方法名
pub fn jni_method_name_by_offset(byte_offset: u64) -> Option<&'static str> {
    if !byte_offset.is_multiple_of(8) {
        return None;
    }
    let idx = usize::try_from(byte_offset / 8).ok()?;
    JNI_VTABLE_NAMES.get(idx).copied().flatten()
}

/// JNI 1.6 `JNINativeInterface` 完整 233 项索引表（index 0..=232）
const JNI_VTABLE_NAMES: &[Option<&str>] = &[
    None, // 0: reserved0
    None, // 1: reserved1
    None, // 2: reserved2
    None, // 3: reserved3
    Some("GetVersion"),
    Some("DefineClass"),
    Some("FindClass"),
    Some("FromReflectedMethod"),
    Some("FromReflectedField"),
    Some("ToReflectedMethod"),
    Some("GetSuperclass"),
    Some("IsAssignableFrom"),
    Some("ToReflectedField"),
    Some("Throw"),
    Some("ThrowNew"),
    Some("ExceptionOccurred"),
    Some("ExceptionDescribe"),
    Some("ExceptionClear"),
    Some("FatalError"),
    Some("PushLocalFrame"),
    Some("PopLocalFrame"),
    Some("NewGlobalRef"),
    Some("DeleteGlobalRef"),
    Some("DeleteLocalRef"),
    Some("IsSameObject"),
    Some("NewLocalRef"),
    Some("EnsureLocalCapacity"),
    Some("AllocObject"),
    Some("NewObject"),
    Some("NewObjectV"),
    Some("NewObjectA"),
    Some("GetObjectClass"),
    Some("IsInstanceOf"),
    Some("GetMethodID"),
    Some("CallObjectMethod"),
    Some("CallObjectMethodV"),
    Some("CallObjectMethodA"),
    Some("CallBooleanMethod"),
    Some("CallBooleanMethodV"),
    Some("CallBooleanMethodA"),
    Some("CallByteMethod"),
    Some("CallByteMethodV"),
    Some("CallByteMethodA"),
    Some("CallCharMethod"),
    Some("CallCharMethodV"),
    Some("CallCharMethodA"),
    Some("CallShortMethod"),
    Some("CallShortMethodV"),
    Some("CallShortMethodA"),
    Some("CallIntMethod"),
    Some("CallIntMethodV"),
    Some("CallIntMethodA"),
    Some("CallLongMethod"),
    Some("CallLongMethodV"),
    Some("CallLongMethodA"),
    Some("CallFloatMethod"),
    Some("CallFloatMethodV"),
    Some("CallFloatMethodA"),
    Some("CallDoubleMethod"),
    Some("CallDoubleMethodV"),
    Some("CallDoubleMethodA"),
    Some("CallVoidMethod"),
    Some("CallVoidMethodV"),
    Some("CallVoidMethodA"),
    Some("CallNonvirtualObjectMethod"),
    Some("CallNonvirtualObjectMethodV"),
    Some("CallNonvirtualObjectMethodA"),
    Some("CallNonvirtualBooleanMethod"),
    Some("CallNonvirtualBooleanMethodV"),
    Some("CallNonvirtualBooleanMethodA"),
    Some("CallNonvirtualByteMethod"),
    Some("CallNonvirtualByteMethodV"),
    Some("CallNonvirtualByteMethodA"),
    Some("CallNonvirtualCharMethod"),
    Some("CallNonvirtualCharMethodV"),
    Some("CallNonvirtualCharMethodA"),
    Some("CallNonvirtualShortMethod"),
    Some("CallNonvirtualShortMethodV"),
    Some("CallNonvirtualShortMethodA"),
    Some("CallNonvirtualIntMethod"),
    Some("CallNonvirtualIntMethodV"),
    Some("CallNonvirtualIntMethodA"),
    Some("CallNonvirtualLongMethod"),
    Some("CallNonvirtualLongMethodV"),
    Some("CallNonvirtualLongMethodA"),
    Some("CallNonvirtualFloatMethod"),
    Some("CallNonvirtualFloatMethodV"),
    Some("CallNonvirtualFloatMethodA"),
    Some("CallNonvirtualDoubleMethod"),
    Some("CallNonvirtualDoubleMethodV"),
    Some("CallNonvirtualDoubleMethodA"),
    Some("CallNonvirtualVoidMethod"),
    Some("CallNonvirtualVoidMethodV"),
    Some("CallNonvirtualVoidMethodA"),
    Some("GetFieldID"),
    Some("GetObjectField"),
    Some("GetBooleanField"),
    Some("GetByteField"),
    Some("GetCharField"),
    Some("GetShortField"),
    Some("GetIntField"),
    Some("GetLongField"),
    Some("GetFloatField"),
    Some("GetDoubleField"),
    Some("SetObjectField"),
    Some("SetBooleanField"),
    Some("SetByteField"),
    Some("SetCharField"),
    Some("SetShortField"),
    Some("SetIntField"),
    Some("SetLongField"),
    Some("SetFloatField"),
    Some("SetDoubleField"),
    Some("GetStaticMethodID"),
    Some("CallStaticObjectMethod"),
    Some("CallStaticObjectMethodV"),
    Some("CallStaticObjectMethodA"),
    Some("CallStaticBooleanMethod"),
    Some("CallStaticBooleanMethodV"),
    Some("CallStaticBooleanMethodA"),
    Some("CallStaticByteMethod"),
    Some("CallStaticByteMethodV"),
    Some("CallStaticByteMethodA"),
    Some("CallStaticCharMethod"),
    Some("CallStaticCharMethodV"),
    Some("CallStaticCharMethodA"),
    Some("CallStaticShortMethod"),
    Some("CallStaticShortMethodV"),
    Some("CallStaticShortMethodA"),
    Some("CallStaticIntMethod"),
    Some("CallStaticIntMethodV"),
    Some("CallStaticIntMethodA"),
    Some("CallStaticLongMethod"),
    Some("CallStaticLongMethodV"),
    Some("CallStaticLongMethodA"),
    Some("CallStaticFloatMethod"),
    Some("CallStaticFloatMethodV"),
    Some("CallStaticFloatMethodA"),
    Some("CallStaticDoubleMethod"),
    Some("CallStaticDoubleMethodV"),
    Some("CallStaticDoubleMethodA"),
    Some("CallStaticVoidMethod"),
    Some("CallStaticVoidMethodV"),
    Some("CallStaticVoidMethodA"),
    Some("GetStaticFieldID"),
    Some("GetStaticObjectField"),
    Some("GetStaticBooleanField"),
    Some("GetStaticByteField"),
    Some("GetStaticCharField"),
    Some("GetStaticShortField"),
    Some("GetStaticIntField"),
    Some("GetStaticLongField"),
    Some("GetStaticFloatField"),
    Some("GetStaticDoubleField"),
    Some("SetStaticObjectField"),
    Some("SetStaticBooleanField"),
    Some("SetStaticByteField"),
    Some("SetStaticCharField"),
    Some("SetStaticShortField"),
    Some("SetStaticIntField"),
    Some("SetStaticLongField"),
    Some("SetStaticFloatField"),
    Some("SetStaticDoubleField"),
    Some("NewString"),
    Some("GetStringLength"),
    Some("GetStringChars"),
    Some("ReleaseStringChars"),
    Some("NewStringUTF"),
    Some("GetStringUTFLength"),
    Some("GetStringUTFChars"),
    Some("ReleaseStringUTFChars"),
    Some("GetArrayLength"),
    Some("NewObjectArray"),
    Some("GetObjectArrayElement"),
    Some("SetObjectArrayElement"),
    Some("NewBooleanArray"),
    Some("NewByteArray"),
    Some("NewCharArray"),
    Some("NewShortArray"),
    Some("NewIntArray"),
    Some("NewLongArray"),
    Some("NewFloatArray"),
    Some("NewDoubleArray"),
    Some("GetBooleanArrayElements"),
    Some("GetByteArrayElements"),
    Some("GetCharArrayElements"),
    Some("GetShortArrayElements"),
    Some("GetIntArrayElements"),
    Some("GetLongArrayElements"),
    Some("GetFloatArrayElements"),
    Some("GetDoubleArrayElements"),
    Some("ReleaseBooleanArrayElements"),
    Some("ReleaseByteArrayElements"),
    Some("ReleaseCharArrayElements"),
    Some("ReleaseShortArrayElements"),
    Some("ReleaseIntArrayElements"),
    Some("ReleaseLongArrayElements"),
    Some("ReleaseFloatArrayElements"),
    Some("ReleaseDoubleArrayElements"),
    Some("GetBooleanArrayRegion"),
    Some("GetByteArrayRegion"),
    Some("GetCharArrayRegion"),
    Some("GetShortArrayRegion"),
    Some("GetIntArrayRegion"),
    Some("GetLongArrayRegion"),
    Some("GetFloatArrayRegion"),
    Some("GetDoubleArrayRegion"),
    Some("SetBooleanArrayRegion"),
    Some("SetByteArrayRegion"),
    Some("SetCharArrayRegion"),
    Some("SetShortArrayRegion"),
    Some("SetIntArrayRegion"),
    Some("SetLongArrayRegion"),
    Some("SetFloatArrayRegion"),
    Some("SetDoubleArrayRegion"),
    Some("RegisterNatives"),
    Some("UnregisterNatives"),
    Some("MonitorEnter"),
    Some("MonitorExit"),
    Some("GetJavaVM"),
    Some("GetStringRegion"),
    Some("GetStringUTFRegion"),
    Some("GetPrimitiveArrayCritical"),
    Some("ReleasePrimitiveArrayCritical"),
    Some("GetStringCritical"),
    Some("ReleaseStringCritical"),
    Some("NewWeakGlobalRef"),
    Some("DeleteWeakGlobalRef"),
    Some("ExceptionCheck"),
    Some("NewDirectByteBuffer"),
    Some("GetDirectBufferAddress"),
    Some("GetDirectBufferCapacity"),
    Some("GetObjectRefType"),
];

// ============================================================================
// 3. 离线字符串自动扫描（`runidbg-cli strings` / `TraceReader::scan_strings`）
// ============================================================================

/// 字符串扫描排序方式
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StringSortBy {
    /// 按首次出现指令序号升序（默认，贴合时间轴逆向）
    #[default]
    FirstSeq,
    /// 按去重命中次数降序
    Hits,
    /// 按字节长度降序
    Length,
}

/// 离线字符串扫描配置
#[derive(Debug, Clone)]
pub struct StringScanOptions {
    pub min_len: usize,
    pub max_len: usize,
    pub min_seq: Option<u32>,
    pub max_seq: Option<u32>,
    pub include_writes: bool,
    pub include_reads: bool,
    pub include_hle: bool,
    pub include_utf16: bool,
    /// 仅扫描 Trace 结束（或 `max_seq` 截止）时的最终内存态，跳过覆写前的中间态（过滤 RC4 S-Box swap 等刷屏噪声）
    pub final_only: bool,
    /// 按 `(addr, encoding)` 去重，每个地址仅保留最后一次写入/观测到的最终字符串态（并累加命中次数）
    pub dedup_addr: bool,
    pub filter: Option<String>,
    pub sort_by: StringSortBy,
    pub limit: usize,
}

impl Default for StringScanOptions {
    fn default() -> Self {
        Self {
            min_len: 4,
            max_len: 2048,
            min_seq: None,
            max_seq: None,
            include_writes: true,
            include_reads: true,
            include_hle: true,
            include_utf16: false,
            final_only: false,
            dedup_addr: false,
            filter: None,
            sort_by: StringSortBy::FirstSeq,
            limit: 200,
        }
    }
}

/// 离线扫描发现的单条字符串记录
#[derive(Debug, Clone)]
pub struct TraceStringHit {
    pub value: String,
    pub encoding: &'static str,
    pub byte_len: usize,
    pub truncated: bool,
    pub addr: u64,
    pub first_seq: u32,
    pub last_seq: u32,
    pub first_pc: u64,
    pub last_pc: u64,
    pub source: &'static str,
    pub hit_count: usize,
}

const SRC_WRITE: u8 = 0;
const SRC_READ: u8 = 1;
const SRC_HLE_MEMCPY: u8 = 2;
const SRC_HLE_MEMSET: u8 = 3;

/// 单次离线字符串扫描影子内存最大页数预算（2,048 × ~36.5 KiB ≈ 73 MiB 真实峰值内存，防超大 Trace OOM）
const MAX_STRING_SHADOW_PAGES: usize = 2_048;
/// 去重累加器上限（防恶意或随机噪声 Trace 无限膨胀）
const MAX_UNIQUE_STRING_HITS: usize = 100_000;

/// 单字节紧凑元数据（8B/字节）：独立记录首次来源 `first_ext` 与末次触达 `last_ext`，
/// 后续 `MemRead` 读到相同字节时只推进 `last_ext` 绝不覆写 `first_seq`/`first_pc`/`source`！
#[repr(C)]
#[derive(Clone, Copy)]
struct SlotMeta {
    first_ext: u32,
    last_ext: u32,
}

#[derive(Clone, Copy)]
struct ResolvedMeta {
    first_seq: u32,
    last_seq: u32,
    first_pc: u64,
    last_pc: u64,
    source: u8,
}

impl ResolvedMeta {
    #[inline]
    fn source_str(self) -> &'static str {
        match self.source {
            SRC_READ => "read",
            SRC_HLE_MEMCPY => "hle_memcpy",
            SRC_HLE_MEMSET => "hle_memset",
            _ => "write",
        }
    }
}

#[inline]
fn ext_kind_to_source(kind: u8) -> u8 {
    match ExtKind::from_u8(kind) {
        Some(ExtKind::MemRead) => SRC_READ,
        Some(ExtKind::HleMemcpy) => SRC_HLE_MEMCPY,
        Some(ExtKind::HleMemset) => SRC_HLE_MEMSET,
        _ => SRC_WRITE,
    }
}

#[inline]
fn resolve_slot_meta(reader: &TraceReader, slot: SlotMeta) -> ResolvedMeta {
    let first_rec = reader.get_ext(slot.first_ext as usize);
    let last_rec = if slot.last_ext == slot.first_ext {
        first_rec
    } else {
        reader.get_ext(slot.last_ext as usize)
    };
    let (first_seq, first_pc, source) = match first_rec {
        Some(r) => (r.seq_low32, r.pc, ext_kind_to_source(r.kind)),
        None => (0, 0, SRC_WRITE),
    };
    let (last_seq, last_pc) = match last_rec {
        Some(r) => (r.seq_low32, r.pc),
        None => (first_seq, first_pc),
    };
    ResolvedMeta {
        first_seq,
        last_seq,
        first_pc,
        last_pc,
        source,
    }
}

struct StringShadowPage {
    bytes: [u8; 4096],
    valid: [u64; 64],
    meta: Box<[SlotMeta; 4096]>,
}

impl StringShadowPage {
    fn new() -> Self {
        Self {
            bytes: [0u8; 4096],
            valid: [0u64; 64],
            meta: vec![
                SlotMeta {
                    first_ext: 0,
                    last_ext: 0,
                };
                4096
            ]
            .into_boxed_slice()
            .try_into()
            .ok()
            .expect("4096 Box slice"),
        }
    }

    #[inline]
    fn is_valid(&self, off: usize) -> bool {
        (self.valid[off >> 6] & (1u64 << (off & 63))) != 0
    }

    #[inline]
    fn set(&mut self, off: usize, b: u8, ext_idx: u32) {
        self.bytes[off] = b;
        self.valid[off >> 6] |= 1u64 << (off & 63);
        self.meta[off] = SlotMeta {
            first_ext: ext_idx,
            last_ext: ext_idx,
        };
    }

    #[inline]
    fn touch_last(&mut self, off: usize, ext_idx: u32) {
        if self.is_valid(off) && ext_idx > self.meta[off].last_ext {
            self.meta[off].last_ext = ext_idx;
        }
    }

    #[inline]
    fn clear(&mut self, off: usize) {
        self.valid[off >> 6] &= !(1u64 << (off & 63));
    }
}

struct StringShadowMem {
    pages: BTreeMap<u64, StringShadowPage>,
}

impl StringShadowMem {
    fn new() -> Self {
        Self {
            pages: BTreeMap::new(),
        }
    }

    #[inline]
    fn get_byte(&self, addr: u64) -> Option<(u8, SlotMeta)> {
        let page = addr & !0xFFF;
        let off = (addr & 0xFFF) as usize;
        let p = self.pages.get(&page)?;
        if p.is_valid(off) {
            Some((p.bytes[off], p.meta[off]))
        } else {
            None
        }
    }

    #[inline]
    fn put_byte(&mut self, addr: u64, b: u8, ext_idx: u32) {
        let page = addr & !0xFFF;
        let off = (addr & 0xFFF) as usize;
        if let Some(p) = self.pages.get_mut(&page) {
            p.set(off, b, ext_idx);
            return;
        }
        if self.pages.len() >= MAX_STRING_SHADOW_PAGES {
            return;
        }
        let mut p = StringShadowPage::new();
        p.set(off, b, ext_idx);
        self.pages.insert(page, p);
    }

    #[inline]
    fn touch_last(&mut self, addr: u64, ext_idx: u32) {
        let page = addr & !0xFFF;
        if let Some(p) = self.pages.get_mut(&page) {
            p.touch_last((addr & 0xFFF) as usize, ext_idx);
        }
    }

    #[inline]
    fn clear_byte(&mut self, addr: u64) {
        let page = addr & !0xFFF;
        if let Some(p) = self.pages.get_mut(&page) {
            p.clear((addr & 0xFFF) as usize);
        }
    }

    fn invalidate_range(&mut self, start: u64, len: usize) {
        let cap = len.min(256 * 1024);
        for i in 0..cap {
            self.clear_byte(start.wrapping_add(i as u64));
        }
    }
}

#[inline]
fn is_ascii_printable_byte(b: u8) -> bool {
    (0x20..=0x7E).contains(&b) || b == b'\t'
}

fn is_meaningful_string(s: &str) -> bool {
    let mut non_space = 0usize;
    let mut has_alnum_or_path = false;
    for ch in s.chars() {
        if !ch.is_whitespace() {
            non_space += 1;
            if ch.is_alphanumeric() || matches!(ch, '/' | '.' | '_' | '-' | ':' | '=' | '{' | '[') {
                has_alnum_or_path = true;
            }
        }
    }
    non_space >= 2 && has_alnum_or_path
}

enum StringAcc {
    ByValue(HashMap<(String, &'static str), TraceStringHit>),
    ByAddr(HashMap<(u64, &'static str), TraceStringHit>),
}

#[allow(clippy::too_many_arguments)]
fn record_string_hit(
    acc: &mut StringAcc,
    value: String,
    encoding: &'static str,
    byte_len: usize,
    truncated: bool,
    addr: u64,
    span_meta: ResolvedMeta,
    min_seq: Option<u32>,
    filter_lc: Option<&str>,
) {
    if !is_meaningful_string(&value) {
        return;
    }
    let effective_seq = span_meta.last_seq.max(span_meta.first_seq);
    if let Some(lo) = min_seq {
        if effective_seq < lo {
            return;
        }
    }
    if let Some(needle) = filter_lc {
        if !value.to_ascii_lowercase().contains(needle) {
            return;
        }
    }
    match acc {
        StringAcc::ByValue(map) => {
            let key = (value.clone(), encoding);
            if let Some(existing) = map.get_mut(&key) {
                existing.hit_count += 1;
                existing.truncated |= truncated;
                if span_meta.first_seq < existing.first_seq {
                    existing.first_seq = span_meta.first_seq;
                    existing.first_pc = span_meta.first_pc;
                    existing.addr = addr;
                    existing.source = span_meta.source_str();
                }
                if span_meta.last_seq > existing.last_seq {
                    existing.last_seq = span_meta.last_seq;
                    existing.last_pc = span_meta.last_pc;
                }
            } else if map.len() < MAX_UNIQUE_STRING_HITS {
                map.insert(
                    key,
                    TraceStringHit {
                        value,
                        encoding,
                        byte_len,
                        truncated,
                        addr,
                        first_seq: span_meta.first_seq,
                        last_seq: span_meta.last_seq,
                        first_pc: span_meta.first_pc,
                        last_pc: span_meta.last_pc,
                        source: span_meta.source_str(),
                        hit_count: 1,
                    },
                );
            }
        }
        StringAcc::ByAddr(map) => {
            // ascii 与 utf8 源自同一单遍扫描器且不可能在同一快照重叠，合并到同一分组防止 RC4 S-Box 交换中间态逃逸去重
            let enc_group = if encoding == "utf16le" {
                "utf16le"
            } else {
                "utf8"
            };
            let key = (addr, enc_group);
            if let Some(existing) = map.get_mut(&key) {
                let total_hits = existing.hit_count.saturating_add(1);
                let replace = span_meta.last_seq > existing.last_seq
                    || (span_meta.last_seq == existing.last_seq
                        && (byte_len > existing.byte_len
                            || (byte_len == existing.byte_len && value > existing.value)));
                if replace {
                    *existing = TraceStringHit {
                        value,
                        encoding,
                        byte_len,
                        truncated,
                        addr,
                        first_seq: span_meta.first_seq,
                        last_seq: span_meta.last_seq,
                        first_pc: span_meta.first_pc,
                        last_pc: span_meta.last_pc,
                        source: span_meta.source_str(),
                        hit_count: total_hits,
                    };
                } else {
                    existing.hit_count = total_hits;
                }
            } else if map.len() < MAX_UNIQUE_STRING_HITS {
                map.insert(
                    key,
                    TraceStringHit {
                        value,
                        encoding,
                        byte_len,
                        truncated,
                        addr,
                        first_seq: span_meta.first_seq,
                        last_seq: span_meta.last_seq,
                        first_pc: span_meta.first_pc,
                        last_pc: span_meta.last_pc,
                        source: span_meta.source_str(),
                        hit_count: 1,
                    },
                );
            }
        }
    }
}

fn summarize_span_meta(reader: &TraceReader, metas: &[SlotMeta]) -> ResolvedMeta {
    let mut best = resolve_slot_meta(reader, metas[0]);
    for &slot in &metas[1..] {
        let rm = resolve_slot_meta(reader, slot);
        if rm.first_seq < best.first_seq {
            best.first_seq = rm.first_seq;
            best.first_pc = rm.first_pc;
            best.source = rm.source;
        }
        if rm.last_seq > best.last_seq {
            best.last_seq = rm.last_seq;
            best.last_pc = rm.last_pc;
        }
    }
    best
}

fn scan_contiguous_segment(
    reader: &TraceReader,
    start_addr: u64,
    bytes: &[u8],
    metas: &[SlotMeta],
    opts: &StringScanOptions,
    filter_lc: Option<&str>,
    acc: &mut StringAcc,
) {
    let min_len = opts.min_len.clamp(2, 64);
    let max_len = opts.max_len.clamp(min_len, 4096);
    let n = bytes.len();

    // 1. ASCII / UTF-8 扫描
    let mut i = 0usize;
    while i < n {
        let start_i = i;
        let mut char_count = 0usize;
        let mut has_non_ascii = false;
        let mut hit_max_len = false;
        while i < n {
            let b = bytes[i];
            if is_ascii_printable_byte(b) {
                if (i - start_i) + 1 > max_len {
                    hit_max_len = true;
                    break;
                }
                i += 1;
                char_count += 1;
                continue;
            }
            // 合法多字节 UTF-8 非控制字符（如中文/Unicode 提示串）
            if b >= 0xC2 {
                let rem = &bytes[i..n.min(i + 4)];
                let width = if b < 0xE0 {
                    2
                } else if b < 0xF0 {
                    3
                } else {
                    4
                };
                if rem.len() >= width {
                    if let Ok(s) = std::str::from_utf8(&rem[..width]) {
                        if let Some(ch) = s.chars().next() {
                            if !ch.is_control() && ch != '\u{FFFD}' {
                                if (i - start_i) + width > max_len {
                                    hit_max_len = true;
                                    break;
                                }
                                i += width;
                                char_count += 1;
                                has_non_ascii = true;
                                continue;
                            }
                        }
                    }
                }
            }
            break;
        }
        let byte_len = i - start_i;
        if char_count >= min_len && byte_len >= min_len {
            if let Ok(s) = std::str::from_utf8(&bytes[start_i..i]) {
                let span_meta = summarize_span_meta(reader, &metas[start_i..i]);
                let enc = if has_non_ascii { "utf8" } else { "ascii" };
                record_string_hit(
                    acc,
                    s.to_string(),
                    enc,
                    byte_len,
                    hit_max_len,
                    start_addr.wrapping_add(start_i as u64),
                    span_meta,
                    opts.min_seq,
                    filter_lc,
                );
            }
        }
        if i == start_i {
            i += 1;
        }
    }

    // 2. 可选 UTF-16LE 扫描（常见于 Android JNI `GetStringChars` / Java `char[]`）
    if opts.include_utf16 && n >= min_len * 2 {
        for parity in 0..2 {
            let mut j = parity;
            while j + 1 < n {
                let start_j = j;
                let mut chars = String::new();
                let mut hit_max_len = false;
                while j + 1 < n {
                    let lo = bytes[j];
                    let hi = bytes[j + 1];
                    if hi == 0 && is_ascii_printable_byte(lo) {
                        if chars.len() >= max_len {
                            hit_max_len = true;
                            break;
                        }
                        chars.push(lo as char);
                        j += 2;
                    } else {
                        break;
                    }
                }
                let byte_len = j - start_j;
                if chars.len() >= min_len {
                    let span_meta = summarize_span_meta(reader, &metas[start_j..j]);
                    record_string_hit(
                        acc,
                        chars,
                        "utf16le",
                        byte_len,
                        hit_max_len,
                        start_addr.wrapping_add(start_j as u64),
                        span_meta,
                        opts.min_seq,
                        filter_lc,
                    );
                }
                if j == start_j {
                    j += 2;
                }
            }
        }
    }
}

/// 在区间 `[start, start + len)` 即将被覆盖/清零前，向两侧扩张覆盖连续有效字节并统一扫描
/// （同时抢救瞬态 ASCII / UTF-8 / UTF-16LE 字符串，且单次写操作绝不重复计次！）
#[allow(clippy::too_many_arguments)]
fn harvest_range_before_overwrite(
    reader: &TraceReader,
    mem: &StringShadowMem,
    start: u64,
    len: usize,
    opts: &StringScanOptions,
    filter_lc: Option<&str>,
    acc: &mut StringAcc,
    force_harvest: bool,
) {
    if opts.final_only && !force_harvest {
        return;
    }
    let min_len = opts.min_len.clamp(2, 64);
    let max_len = opts.max_len.clamp(min_len, 4096);
    let cap = len.min(256 * 1024);
    if cap == 0 {
        return;
    }

    // 快速过滤：若覆写区间本身没有任何已映射有效字节，立即返回 O(len) 零分配
    let mut first_valid_off: Option<usize> = None;
    let mut last_valid_off: usize = 0;
    for k in 0..cap {
        if mem.get_byte(start.wrapping_add(k as u64)).is_some() {
            if first_valid_off.is_none() {
                first_valid_off = Some(k);
            }
            last_valid_off = k;
        }
    }
    let Some(fv) = first_valid_off else {
        return;
    };

    // 向左扩张至首个空洞（或最多 max_len 字节），向右扩张至首个空洞（或最多 max_len 字节）
    let mut left = start.wrapping_add(fv as u64);
    for _ in 0..max_len {
        let prev = left.wrapping_sub(1);
        if mem.get_byte(prev).is_some() {
            left = prev;
        } else {
            break;
        }
    }
    let mut right = start.wrapping_add(last_valid_off as u64);
    for _ in 0..max_len {
        let next = right.wrapping_add(1);
        if mem.get_byte(next).is_some() {
            right = next;
        } else {
            break;
        }
    }

    let span_len = (right.wrapping_sub(left) as usize).saturating_add(1);
    let mut seg_start: Option<u64> = None;
    let mut seg_bytes: Vec<u8> = Vec::new();
    let mut seg_metas: Vec<SlotMeta> = Vec::new();
    for step in 0..span_len {
        let a = left.wrapping_add(step as u64);
        if let Some((b, m)) = mem.get_byte(a) {
            if seg_start.is_none() {
                seg_start = Some(a);
            }
            seg_bytes.push(b);
            seg_metas.push(m);
        } else if let Some(sa) = seg_start.take() {
            if seg_bytes.len() >= min_len {
                scan_contiguous_segment(reader, sa, &seg_bytes, &seg_metas, opts, filter_lc, acc);
            }
            seg_bytes.clear();
            seg_metas.clear();
        }
    }
    if let Some(sa) = seg_start.take() {
        if seg_bytes.len() >= min_len {
            scan_contiguous_segment(reader, sa, &seg_bytes, &seg_metas, opts, filter_lc, acc);
        }
    }
}

/// 流式重放 `.ext` 访存/HLE 影子内存（零全量拷贝），自动扫描 Trace 生命周期内出现的所有可读字符串
pub fn scan_trace_strings(reader: &TraceReader, opts: &StringScanOptions) -> Vec<TraceStringHit> {
    let min_len = opts.min_len.clamp(2, 64);
    let filter_lc = opts
        .filter
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase());

    let mut mem = StringShadowMem::new();
    let mut alloc_sizes: HashMap<u64, usize> = HashMap::new();
    let mut acc = if opts.dedup_addr {
        StringAcc::ByAddr(HashMap::new())
    } else {
        StringAcc::ByValue(HashMap::new())
    };

    let ext_end = reader.ext_len_up_to(opts.max_seq);
    let mut i = 0usize;
    while i < ext_end {
        let Some(rec) = reader.get_ext(i) else {
            break;
        };
        let ext_idx = i as u32;
        match ExtKind::from_u8(rec.kind) {
            Some(ExtKind::MemWrite)
                if (rec._pad[0] == EXT_MEM_FLAG_FROM_HLE && opts.include_hle)
                    || (rec._pad[0] != EXT_MEM_FLAG_FROM_HLE && opts.include_writes) =>
            {
                let sz = (rec.size_or_reg as usize).clamp(1, 8);
                let bytes = rec.value.to_le_bytes();
                // 仅当至少有 1 字节发生真实改写时，才在写前整体抢救一次旧串（杜绝单写多次重复计次！）
                let mut has_overwrite = false;
                for (k, &nb) in bytes[..sz].iter().enumerate() {
                    let a = rec.addr.wrapping_add(k as u64);
                    if mem.get_byte(a).is_some_and(|(old_b, _)| old_b != nb) {
                        has_overwrite = true;
                        break;
                    }
                }
                if has_overwrite {
                    harvest_range_before_overwrite(
                        reader,
                        &mem,
                        rec.addr,
                        sz,
                        opts,
                        filter_lc.as_deref(),
                        &mut acc,
                        false,
                    );
                }
                for (k, &nb) in bytes[..sz].iter().enumerate() {
                    let a = rec.addr.wrapping_add(k as u64);
                    mem.put_byte(a, nb, ext_idx);
                }
            }
            Some(ExtKind::MemRead) if opts.include_reads => {
                let sz = (rec.size_or_reg as usize).clamp(1, 8);
                let bytes = rec.value.to_le_bytes();
                let mut has_overwrite = false;
                for (k, &nb) in bytes[..sz].iter().enumerate() {
                    let a = rec.addr.wrapping_add(k as u64);
                    if mem.get_byte(a).is_some_and(|(old_b, _)| old_b != nb) {
                        has_overwrite = true;
                        break;
                    }
                }
                if has_overwrite {
                    harvest_range_before_overwrite(
                        reader,
                        &mem,
                        rec.addr,
                        sz,
                        opts,
                        filter_lc.as_deref(),
                        &mut acc,
                        false,
                    );
                }
                for (k, &nb) in bytes[..sz].iter().enumerate() {
                    let a = rec.addr.wrapping_add(k as u64);
                    match mem.get_byte(a) {
                        // 相同字节再次被读到时仅推进 last_ext（保留原始 first_seq/first_pc/source！）
                        Some((old_b, _)) if old_b == nb => {
                            mem.touch_last(a, ext_idx);
                        }
                        _ => mem.put_byte(a, nb, ext_idx),
                    }
                }
            }
            Some(ExtKind::HleMalloc) if opts.include_hle => {
                if rec.addr != 0 && rec.value > 0 {
                    alloc_sizes.insert(rec.addr, (rec.value as usize).min(256 * 1024));
                }
            }
            Some(ExtKind::HleMemcpy) if opts.include_hle => {
                let dst = rec.addr;
                let src = rec.value;
                let hle_seq = rec.seq_low32;
                let mut len = 0usize;
                if i + 1 < ext_end {
                    if let Some(next_rec) = reader.get_ext(i + 1) {
                        if is_hle_meta_pair(rec, next_rec) {
                            len = next_rec.value.min(256 * 1024) as usize;
                            i += 1;
                        }
                    }
                }
                // 原子吸收紧随其后的同 seq HLE 合成 MemWrite（既保留 source="hle_memcpy"，
                // 又避免先写陈旧 src 再分 8B 块覆写导致半新半旧拼缝串！）
                let mut synth_chunks: Vec<(u64, usize, [u8; 8])> = Vec::new();
                while i + 1 < ext_end {
                    let Some(peek) = reader.get_ext(i + 1) else {
                        break;
                    };
                    if peek.seq_low32 == hle_seq
                        && peek.kind == ExtKind::MemWrite as u8
                        && peek._pad[0] == EXT_MEM_FLAG_FROM_HLE
                    {
                        let sz = (peek.size_or_reg as usize).clamp(1, 8);
                        synth_chunks.push((peek.addr, sz, peek.value.to_le_bytes()));
                        i += 1;
                    } else {
                        break;
                    }
                }
                if len > 0 {
                    harvest_range_before_overwrite(
                        reader,
                        &mem,
                        dst,
                        len,
                        opts,
                        filter_lc.as_deref(),
                        &mut acc,
                        false,
                    );
                    let mut copied: Vec<Option<u8>> = Vec::with_capacity(len);
                    for k in 0..len {
                        copied.push(mem.get_byte(src.wrapping_add(k as u64)).map(|(b, _)| b));
                    }
                    for &(w_addr, sz, ref bytes) in &synth_chunks {
                        if w_addr >= dst {
                            let base_off = (w_addr - dst) as usize;
                            for (b_idx, &byte) in bytes[..sz].iter().enumerate() {
                                if let Some(slot) = copied.get_mut(base_off + b_idx) {
                                    *slot = Some(byte);
                                }
                            }
                        }
                    }
                    for (k, b_opt) in copied.into_iter().enumerate() {
                        let da = dst.wrapping_add(k as u64);
                        if let Some(nb) = b_opt {
                            mem.put_byte(da, nb, ext_idx);
                        } else {
                            mem.clear_byte(da);
                        }
                    }
                }
            }
            Some(ExtKind::HleMemset) if opts.include_hle => {
                let dst = rec.addr;
                let fill = rec.size_or_reg;
                let len = rec.value.min(64 * 1024) as usize;
                let hle_seq = rec.seq_low32;
                // 跳过紧随其后的冗余 HLE 合成 MemWrite，保留 source="hle_memset" 与单次填充开销
                while i + 1 < ext_end {
                    let Some(peek) = reader.get_ext(i + 1) else {
                        break;
                    };
                    if peek.seq_low32 == hle_seq
                        && peek.kind == ExtKind::MemWrite as u8
                        && peek._pad[0] == EXT_MEM_FLAG_FROM_HLE
                    {
                        i += 1;
                    } else {
                        break;
                    }
                }
                if len > 0 {
                    harvest_range_before_overwrite(
                        reader,
                        &mem,
                        dst,
                        len,
                        opts,
                        filter_lc.as_deref(),
                        &mut acc,
                        false,
                    );
                }
                for k in 0..len {
                    mem.put_byte(dst.wrapping_add(k as u64), fill, ext_idx);
                }
            }
            Some(ExtKind::HleFree) if opts.include_hle => {
                let free_addr = rec.addr;
                let free_len = alloc_sizes.remove(&free_addr).unwrap_or(64);
                // 即使开启 --final-only，也在 free() 释放销毁前强制收割一次该堆块的最终内容，避免丢失已释放的堆解密串
                harvest_range_before_overwrite(
                    reader,
                    &mem,
                    free_addr,
                    free_len,
                    opts,
                    filter_lc.as_deref(),
                    &mut acc,
                    true,
                );
                mem.invalidate_range(free_addr, free_len);
            }
            _ => {}
        }
        i += 1;
    }

    // 扫描最终影子内存中所有连续有效字节段（自动跨越相邻 4KB 页边界）
    let mut seg_start: Option<u64> = None;
    let mut seg_bytes: Vec<u8> = Vec::new();
    let mut seg_metas: Vec<SlotMeta> = Vec::new();
    let mut expected_addr: u64 = 0;

    let flush_segment = |seg_start: &mut Option<u64>,
                         seg_bytes: &mut Vec<u8>,
                         seg_metas: &mut Vec<SlotMeta>,
                         acc: &mut StringAcc| {
        if let Some(sa) = seg_start.take() {
            if seg_bytes.len() >= min_len {
                scan_contiguous_segment(
                    reader,
                    sa,
                    seg_bytes,
                    seg_metas,
                    opts,
                    filter_lc.as_deref(),
                    acc,
                );
            }
            seg_bytes.clear();
            seg_metas.clear();
        }
    };

    for (&page_base, page) in &mem.pages {
        for word_idx in 0..64 {
            let mut mask = page.valid[word_idx];
            if mask == 0 {
                if seg_start.is_some() {
                    flush_segment(&mut seg_start, &mut seg_bytes, &mut seg_metas, &mut acc);
                }
                continue;
            }
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let off = (word_idx << 6) + bit;
                let addr = page_base + off as u64;
                if seg_start.is_some() && addr != expected_addr {
                    flush_segment(&mut seg_start, &mut seg_bytes, &mut seg_metas, &mut acc);
                }
                if seg_start.is_none() {
                    seg_start = Some(addr);
                }
                seg_bytes.push(page.bytes[off]);
                seg_metas.push(page.meta[off]);
                expected_addr = addr.wrapping_add(1);
            }
        }
    }
    flush_segment(&mut seg_start, &mut seg_bytes, &mut seg_metas, &mut acc);

    let mut hits: Vec<TraceStringHit> = match acc {
        StringAcc::ByValue(map) => map.into_values().collect(),
        StringAcc::ByAddr(map) => {
            // 按最终写入顺序（last_seq DESC, byte_len DESC, addr ASC, value DESC）做 O(N log N) 重叠区间吞并：
            // 彻底折叠同缓冲区原地改写与 RC4 S-Box swap 滑动起始地址产生的中间态碎片。
            let mut raw: Vec<TraceStringHit> = map.into_values().collect();
            raw.sort_by(|a, b| {
                b.last_seq
                    .cmp(&a.last_seq)
                    .then_with(|| b.byte_len.cmp(&a.byte_len))
                    .then_with(|| a.addr.cmp(&b.addr))
                    .then_with(|| b.value.cmp(&a.value))
            });
            let mut accepted_by_enc: HashMap<&'static str, BTreeMap<u64, u64>> = HashMap::new();
            let mut kept = Vec::with_capacity(raw.len());
            for hit in raw {
                let start = hit.addr;
                let end = start.saturating_add(hit.byte_len.max(1) as u64);
                let enc_group = if hit.encoding == "utf16le" {
                    "utf16le"
                } else {
                    "utf8"
                };
                let intervals = accepted_by_enc.entry(enc_group).or_default();
                let overlaps = intervals
                    .range(..end)
                    .next_back()
                    .is_some_and(|(_, &prev_end)| prev_end > start);
                if !overlaps {
                    intervals.insert(start, end);
                    kept.push(hit);
                }
            }
            kept
        }
    };
    match opts.sort_by {
        StringSortBy::FirstSeq => {
            hits.sort_by_key(|h| (h.first_seq, h.addr));
        }
        StringSortBy::Hits => {
            hits.sort_by(|a, b| {
                b.hit_count
                    .cmp(&a.hit_count)
                    .then_with(|| a.first_seq.cmp(&b.first_seq))
            });
        }
        StringSortBy::Length => {
            hits.sort_by(|a, b| {
                b.byte_len
                    .cmp(&a.byte_len)
                    .then_with(|| a.first_seq.cmp(&b.first_seq))
            });
        }
    }
    if opts.limit > 0 && hits.len() > opts.limit {
        hits.truncate(opts.limit);
    }
    hits
}

/// 格式化离线字符串扫描报告
pub fn format_strings_report(
    hits: &[TraceStringHit],
    resolver: &SymbolResolver,
    total_insns: usize,
    total_ext: usize,
) -> String {
    let mut out = format!(
        "# 离线字符串扫描: 总指令={} | 扩展事件={} | 检出唯一字符串={} 条\n",
        total_insns,
        total_ext,
        hits.len()
    );
    if hits.is_empty() {
        out.push_str("  (未检出满足条件的字符串；提示：需要 full 级别 .ext 访存事件)\n");
        return out;
    }
    for (i, h) in hits.iter().enumerate() {
        let escaped: String = h
            .value
            .chars()
            .flat_map(|c| match c {
                '\t' => vec!['\\', 't'],
                '\\' => vec!['\\', '\\'],
                '"' => vec!['\\', '"'],
                other => vec![other],
            })
            .collect();
        let rel = resolver.format_rel_and_sym(h.first_pc);
        let trunc_tag = if h.truncated { " [truncated]" } else { "" };
        out.push_str(&format!(
            "  [{i:03}] #{:<7} pc=0x{:016x}{} addr=0x{:016x} [{:<7}|{:<10}|{:>3}B|x{:<3}] \"{escaped}\"{trunc_tag}\n",
            h.first_seq, h.first_pc, rel, h.addr, h.encoding, h.source, h.byte_len, h.hit_count
        ));
    }
    out
}

#[inline]
fn is_hle_meta_pair(prev: ExtRecord, next: ExtRecord) -> bool {
    next.kind == ExtKind::HleMeta as u8
        && next.seq_low32 == prev.seq_low32
        && next.addr == prev.addr
}

// ============================================================================
// 4. 离线函数识别与画像（`runidbg-cli funcs` / `TraceReader::identify_functions`）
// ============================================================================

/// 函数排序维度
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FuncSortBy {
    /// 按累计指令数降序（默认，快速定位核心热点算法函数）
    #[default]
    TotalInsns,
    /// 按调用次数降序
    Calls,
    /// 按首次执行顺序升序
    FirstSeq,
    /// 按入口地址升序
    Addr,
}

/// 函数识别参数
#[derive(Debug, Clone)]
pub struct FuncIdentifyOptions {
    pub base_addr: u64,
    pub elf_sources: Vec<ElfSymbolSource>,
    pub min_seq: Option<u32>,
    pub max_seq: Option<u32>,
    pub min_calls: usize,
    pub min_insns: usize,
    pub sort_by: FuncSortBy,
    pub limit: usize,
}

impl Default for FuncIdentifyOptions {
    fn default() -> Self {
        Self {
            base_addr: 0,
            elf_sources: Vec::new(),
            min_seq: None,
            max_seq: None,
            min_calls: 1,
            min_insns: 0,
            sort_by: FuncSortBy::TotalInsns,
            limit: 100,
        }
    }
}

/// 识别出的单个函数画像
#[derive(Debug, Clone)]
pub struct IdentifiedFunction {
    pub entry_pc: u64,
    pub module_name: Option<String>,
    pub module_offset: Option<u64>,
    pub symbol_name: Option<String>,
    pub source: &'static str,
    pub call_count: usize,
    pub total_insns: usize,
    pub min_insns: usize,
    pub max_insns: usize,
    pub first_idx: usize,
    pub last_idx: usize,
    pub code_min_pc: u64,
    pub code_max_pc: u64,
    pub callers: Vec<u64>,
    pub sample_args: Vec<(String, u64)>,
    pub sample_ret: Option<u64>,
    pub crypto_tags: Vec<&'static str>,
    pub has_prologue: bool,
}

/// 离线函数识别完整报告
#[derive(Debug, Clone)]
pub struct FuncIdentifyReport {
    pub scanned_insns: usize,
    pub loaded_elf_symbols: usize,
    pub total_identified: usize,
    pub functions: Vec<IdentifiedFunction>,
    pub external_calls: Vec<ExternalCallStat>,
}

/// 外部逃逸调用统计（HLE 与 JNIEnv 虚表调用）
#[derive(Debug, Clone)]
pub struct ExternalCallStat {
    pub name: String,
    pub kind: &'static str, // "jni" | "hle"
    pub call_count: usize,
    pub first_idx: usize,
    pub callers: Vec<u64>,
}

impl FuncIdentifyReport {
    /// 格式化为人类与 AI Agent 易读的函数画像摘要
    pub fn format_summary(&self, resolver: &SymbolResolver) -> String {
        let mut out = format!(
            "# 离线函数识别: 扫描指令={} | 识别函数={} (展示 {}) | 外部 JNI/HLE={} | 已加载 ELF 符号={}\n",
            self.scanned_insns,
            self.total_identified,
            self.functions.len(),
            self.external_calls.len(),
            self.loaded_elf_symbols
        );
        if self.functions.is_empty() && self.external_calls.is_empty() {
            out.push_str("  (未识别到函数调用或序言特征)\n");
            return out;
        }
        if !self.functions.is_empty() {
            out.push_str("\n## 1. 已追踪内部函数 (Traced Functions)\n");
            for (i, f) in self.functions.iter().enumerate() {
                let loc = match (&f.module_name, f.module_offset) {
                    (Some(m), Some(o)) => format!(" [{m}+0x{o:x}]"),
                    (None, Some(o)) => format!(" [+0x{o:x}]"),
                    _ => String::new(),
                };
                let sym = f
                    .symbol_name
                    .as_deref()
                    .map(|s| format!(" {s}"))
                    .unwrap_or_default();
                let tags = if f.crypto_tags.is_empty() {
                    String::new()
                } else {
                    format!(" [CRYPTO: {}]", f.crypto_tags.join(","))
                };
                let pro = if f.has_prologue { "P" } else { "-" };
                let avg = f.total_insns.checked_div(f.call_count).unwrap_or(0);
                let args_s = if f.sample_args.is_empty() {
                    String::new()
                } else {
                    let parts: Vec<String> = f
                        .sample_args
                        .iter()
                        .map(|(k, v)| format!("{k}=0x{v:x}"))
                        .collect();
                    format!(" | args({})", parts.join(", "))
                };
                let ret_s = f
                    .sample_ret
                    .map(|v| format!(" -> X0=0x{v:x}"))
                    .unwrap_or_default();
                out.push_str(&format!(
                    "  [{i:02}] 0x{:016x}{loc}{sym}{tags}\n       src={:<8} pro={pro} calls={:<5} insns={:<8} (avg={}, {}..{}) first=#{:<6} span=0x{:x}B{args_s}{ret_s}\n",
                    f.entry_pc,
                    f.source,
                    f.call_count,
                    f.total_insns,
                    avg,
                    f.min_insns,
                    f.max_insns,
                    f.first_idx,
                    f.code_max_pc.saturating_sub(f.code_min_pc).saturating_add(4),
                ));
            }
        }
        if !self.external_calls.is_empty() {
            out.push_str("\n## 2. 外部接口调用识别 (JNIEnv / HLE)\n");
            for ext in &self.external_calls {
                let caller_str: Vec<String> = ext
                    .callers
                    .iter()
                    .take(4)
                    .map(|&c| {
                        let r = resolver.format_rel_bracket(c);
                        format!("0x{c:x}{r}")
                    })
                    .collect();
                out.push_str(&format!(
                    "  [{:<3}] {:<34} calls={:<5} first=#{:<6} callers=[{}]\n",
                    ext.kind.to_uppercase(),
                    ext.name,
                    ext.call_count,
                    ext.first_idx,
                    caller_str.join(", ")
                ));
            }
        }
        out
    }
}

/// 判断指令是否为 ARM64 常见函数序言特征：
/// - `paciasp` (`0xD503_233F`) / `pacibsp` (`0xD503_237F`) / `bti c|jc` (`0xD503_245F` | `0xD503_24DF`)
/// - `stp x29, x30, [sp, #-N]!` (pre-index: `0xA980_7BFD`..`0xA9BF_7BFD`, imm7 < 0, Rt=29, Rt2=30, Rn=31)
#[inline]
fn is_arm64_pac_or_bti_entry(op: u32) -> bool {
    matches!(op, 0xD503_233F | 0xD503_237F | 0xD503_245F | 0xD503_24DF)
}

#[inline]
fn is_arm64_frame_stp_pre(op: u32) -> bool {
    // 64-bit STP pre-index: opc=10 (31:30), 101 (29:27), V=0 (26), 011 (25:23), L=0 (22) => mask 0xFFC0_0000 == 0xA980_0000
    // imm7 negative => bit 21 == 1 => 0xA9A0_0000..0xA9BF_FFFF
    // Rt2=30 (bits 14:10), Rn=31/SP (bits 9:5), Rt=29 (bits 4:0) => low 15 bits == (30<<10)|(31<<5)|29 == 0x7BFD
    (op & 0xFFE0_7FFF) == 0xA9A0_7BFD
}

/// 识别 `LDR Xd, [Xn, #uimm12*8]`（64-bit unsigned offset load）返回 `(rt, rn, byte_offset)`
#[inline]
fn decode_ldr_x_uimm(op: u32) -> Option<(u8, u8, u64)> {
    // 11 111 0 01 01 imm12 Rn Rt => top 10 bits == 0b1111100101 (0xF940_0000)
    if (op & 0xFFC0_0000) == 0xF940_0000 {
        let rt = (op & 0x1F) as u8;
        let rn = ((op >> 5) & 0x1F) as u8;
        let imm12 = ((op >> 10) & 0xFFF) as u64;
        Some((rt, rn, imm12 * 8))
    } else {
        None
    }
}

/// 判断指令是否为任意控制流边界（B/BL/BR/BLR/RET/B.cond/CBZ/CBNZ/TBZ/TBNZ/SVC）
#[inline]
fn is_control_flow_boundary(op: u32) -> bool {
    let top6 = op >> 26;
    if matches!(top6, 0b000101 | 0b100101) {
        return true; // B / BL
    }
    if (op & 0xFF00_0010) == 0x5400_0000 {
        return true; // B.cond
    }
    if (op & 0x7E00_0000) == 0x3400_0000 || (op & 0x7E00_0000) == 0x3600_0000 {
        return true; // CBZ / CBNZ / TBZ / TBNZ
    }
    if (op & 0xFE00_0000) == 0xD600_0000 {
        return true; // BR / BLR / RET / BLRAA / ...
    }
    (op & 0xFFE0_001F) == 0xD400_0001 // SVC
}

/// 借助函数局部 `DecodedInsnCache` 精确判断指令是否改写了通用寄存器 `reg`（避免循环体重复调用 `bad64::decode`）
#[inline]
fn insn_writes_gpr(cache: &mut DecodedInsnCache, op: u32, pc: u64, reg: u8) -> bool {
    if reg >= 31 {
        return false;
    }
    (cache.gpr_write_mask_x0_30(op, pc) & (1u32 << reg)) != 0
}

/// 匹配 `mov x0, Xsrc`（含 `orr x0, xzr, Xsrc` 与 `add x0, Xsrc, #0`）
#[inline]
fn is_mov_to_x0_from(op: u32, src_reg: u8) -> bool {
    if src_reg >= 31 {
        return false;
    }
    // ORR X0, XZR, Xm: 0xAA00_03E0 | (Xm << 16)
    if (op & 0xFFE0_FFFF) == 0xAA00_03E0 && (((op >> 16) & 0x1F) as u8) == src_reg {
        return true;
    }
    // ADD X0, Xn, #0: 0x9100_0000 | (Xn << 5)
    (op & 0xFFFF_FC1F) == 0x9100_0000 && (((op >> 5) & 0x1F) as u8) == src_reg
}

/// 检测 `BLR Xn` 之前的 `JNIEnv` / `JavaVM` 典型二次解引用序列（严格校验无控制流跨界、无中间覆写且 `Xenv` 对应 `X0`）：
/// `ldr Xv, [Xenv]` -> `ldr Xfn, [Xv, #jni_off]` -> `blr Xfn`
/// 若编译器将 `JNIEnv*` 溢出到栈槽并从栈重载至 `X0`（而非 `mov x0, Xenv`），则通过 `.ext` 中 `vtable_idx`
/// 的 `MEM_READ` 具体地址与 `cur_x0`（去 TBI 标签）比对完成精确匹配；同时按 `X2` 版本常量区分 `JavaVM::GetEnv` 与 `JNIEnv::FindClass`。
fn detect_jni_vtable_call(
    reader: &TraceReader,
    decode_cache: &mut DecodedInsnCache,
    blr_idx: usize,
    target_reg: u8,
    cur_x0: Option<u64>,
    cur_x2: Option<u64>,
) -> Option<(&'static str, &'static str)> {
    let blr_rec = reader.get(blr_idx)?;
    let lookback_start = blr_idx.saturating_sub(6);
    let mut fn_load_rn: Option<u8> = None;
    let mut fn_load_idx: Option<usize> = None;
    let mut jni_off: Option<u64> = None;

    let mut expected_next_pc = blr_rec.pc;
    for j in (lookback_start..blr_idx).rev() {
        let rec = reader.get(j)?;
        if rec.pc.wrapping_add(4) != expected_next_pc || is_control_flow_boundary(rec.opcode) {
            return None;
        }
        expected_next_pc = rec.pc;
        if let Some((rt, rn, off)) = decode_ldr_x_uimm(rec.opcode) {
            if rt == target_reg {
                if jni_method_name_by_offset(off).is_some() {
                    fn_load_rn = Some(rn);
                    fn_load_idx = Some(j);
                    jni_off = Some(off);
                }
                break;
            }
        }
        if insn_writes_gpr(decode_cache, rec.opcode, rec.pc, target_reg) {
            return None;
        }
    }
    let (vtable_reg, load_idx, off) = (fn_load_rn?, fn_load_idx?, jni_off?);
    let load_rec = reader.get(load_idx)?;
    let vtable_lookback = load_idx.saturating_sub(6);
    let mut vtable_expected_next = load_rec.pc;
    let mut found_env: Option<(u8, usize)> = None;
    for j in (vtable_lookback..load_idx).rev() {
        let rec = reader.get(j)?;
        if rec.pc.wrapping_add(4) != vtable_expected_next || is_control_flow_boundary(rec.opcode) {
            return None;
        }
        vtable_expected_next = rec.pc;
        if let Some((rt, rn, voff)) = decode_ldr_x_uimm(rec.opcode) {
            if rt == vtable_reg && voff == 0 {
                found_env = Some((rn, j));
                break;
            }
        }
        if insn_writes_gpr(decode_cache, rec.opcode, rec.pc, vtable_reg) {
            return None;
        }
    }
    let (env_reg, vtable_idx) = found_env?;
    // JNI ABI 要求调用点 X0 为 JNIEnv*：要求 env_reg == X0（且至 BLR 前未被改写），
    // 或在 [vtable_idx.saturating_sub(4)..blr_idx) 内有 `mov x0, Xenv`
    let env_matches_x0 = if env_reg == 0 {
        let mut x0_clobbered = false;
        for k in (vtable_idx + 1)..blr_idx {
            if let Some(r) = reader.get(k) {
                if insn_writes_gpr(decode_cache, r.opcode, r.pc, 0) {
                    x0_clobbered = true;
                    break;
                }
            }
        }
        !x0_clobbered
    } else {
        // 先检查 [vtable_idx+1..blr_idx) 是否有 mov x0, Xenv；否则在连续控制流内向 vtable_idx 之前最多回看 4 条
        let mut saw_mov_to_x0 = false;
        let scan_lo = vtable_idx.saturating_sub(4);
        let mut exp_next = reader.get(vtable_idx).map(|r| r.pc).unwrap_or(0);
        for k in (scan_lo..vtable_idx).rev() {
            let Some(r) = reader.get(k) else { break };
            if r.pc.wrapping_add(4) != exp_next || is_control_flow_boundary(r.opcode) {
                break;
            }
            exp_next = r.pc;
            if is_mov_to_x0_from(r.opcode, env_reg) {
                saw_mov_to_x0 = true;
                break;
            }
            if insn_writes_gpr(decode_cache, r.opcode, r.pc, 0) {
                break;
            }
        }
        for k in (vtable_idx + 1)..blr_idx {
            if let Some(r) = reader.get(k) {
                if is_mov_to_x0_from(r.opcode, env_reg) {
                    saw_mov_to_x0 = true;
                } else if saw_mov_to_x0 && insn_writes_gpr(decode_cache, r.opcode, r.pc, 0) {
                    saw_mov_to_x0 = false;
                }
            }
        }
        saw_mov_to_x0
    };
    let env_matches_x0 = env_matches_x0 || {
        // 兜底：若存在 `.ext` 访存事件，校验 `ldr Xv, [Xenv]` 实际读取的指针地址是否等于 BLR 时的 X0（支持栈槽重载与 Scudo TBI）
        const TBI_MASK: u64 = 0x00FF_FFFF_FFFF_FFFF;
        cur_x0
            .filter(|&x0| (x0 & TBI_MASK) >= 0x1_0000)
            .zip(reader.get(vtable_idx))
            .is_some_and(|(x0, vrec)| {
                let x0_canon = x0 & TBI_MASK;
                reader.ext_for_seq(vrec.seq_low32).iter().any(|er| {
                    er.kind == ExtKind::MemRead as u8
                        && er.size_or_reg == 8
                        && (er.addr & TBI_MASK) == x0_canon
                })
            })
    };
    if !env_matches_x0 {
        return None;
    }
    if off == 0x30 && cur_x2.is_some_and(|v| matches!(v, 0x10001 | 0x10002 | 0x10004 | 0x10006)) {
        // 避免前一次 GetEnv 遗留的陈旧 X2=0x10006 误判后续仅传 (X0, X1) 的 JNIEnv::FindClass：
        // 在最多 256 条指令内回溯（冷路径，仅 off==0x30 且 X2 为 JNI 版本常量时触发）：
        // 1. 先检查调用/返回边界：遇到 RET 或逃逸调用（next_pc == pc+4）说明 X2 为前序调用残留 -> false；
        //    遇到进入当前函数的调用（BL/BLR 且 next_pc != pc+4，如 wrapper 透传 X2）则继续向上透传；
        // 2. 再检查是否改写 X2 -> true；
        // 3. 若一路回溯到 Trace 起点（k == 0）仍未见返回边界，允许入口入参 X2 生效 -> true；否则达 256 上限判陈旧 -> false。
        const X2_LOOKBACK: usize = 256;
        let scan_lo = blr_idx.saturating_sub(X2_LOOKBACK);
        let mut x2_fresh = scan_lo == 0;
        let mut next_seq = blr_rec.seq_low32;
        for k in (scan_lo..blr_idx).rev() {
            let Some(r) = reader.get(k) else { break };
            let r_seq = r.seq_low32;
            if r_seq.wrapping_add(1) != next_seq {
                // 遇到 Trace 丢帧或 pause/resume 造成的 seq 断层：停止回溯，不跨断层采信陈旧 X2
                x2_fresh = false;
                break;
            }
            next_seq = r_seq;
            let rop = r.opcode;
            if is_arm64_ret(rop) {
                x2_fresh = false;
                break;
            }
            let is_call = (rop & 0xFC00_0000) == 0x9400_0000
                || (rop & 0xFFFF_FC1F) == 0xD63F_0000
                || (rop & 0xFFFF_F800) == 0xD73F_0800
                || (rop & 0xFFFF_F81F) == 0xD63F_081F;
            if is_call {
                // 仅当该调用未进入被调函数（逃逸返回至 pc+4）时截断；若进入当前函数则继续向上追溯调用者对 X2 的赋值
                let escaped_call = reader
                    .get(k + 1)
                    .is_none_or(|nr| nr.pc == r.pc.wrapping_add(4));
                if escaped_call {
                    x2_fresh = false;
                    break;
                }
                continue;
            }
            if insn_writes_gpr(decode_cache, rop, r.pc, 2) {
                x2_fresh = true;
                break;
            }
        }
        if x2_fresh {
            return Some(("JavaVM", "GetEnv"));
        }
    }
    jni_method_name_by_offset(off).map(|m| ("JNIEnv", m))
}

struct FuncAcc {
    entry_pc: u64,
    source: &'static str,
    call_count: usize,
    total_insns: usize,
    min_insns: usize,
    max_insns: usize,
    first_idx: usize,
    last_idx: usize,
    code_min_pc: u64,
    code_max_pc: u64,
    callers: BTreeSet<u64>,
    sample_args: Vec<(String, u64)>,
    sample_ret: Option<u64>,
    has_prologue: bool,
}

impl FuncAcc {
    fn new(entry_pc: u64, source: &'static str, idx: usize) -> Self {
        Self {
            entry_pc,
            source,
            call_count: 0,
            total_insns: 0,
            min_insns: usize::MAX,
            max_insns: 0,
            first_idx: idx,
            last_idx: idx,
            code_min_pc: entry_pc,
            code_max_pc: entry_pc,
            callers: BTreeSet::new(),
            sample_args: Vec::new(),
            sample_ret: None,
            has_prologue: false,
        }
    }

    fn finish_call(&mut self, insns: usize, end_idx: usize, ret_x0: Option<u64>) {
        self.total_insns = self.total_insns.saturating_add(insns);
        if insns < self.min_insns {
            self.min_insns = insns;
        }
        if insns > self.max_insns {
            self.max_insns = insns;
        }
        if end_idx > self.last_idx {
            self.last_idx = end_idx;
        }
        if self.sample_ret.is_none() {
            self.sample_ret = ret_x0;
        }
    }
}

/// 判断是否为 ARM64 返回指令（`RET` / `RETAA` / `RETAB`）
#[inline]
fn is_arm64_ret(op: u32) -> bool {
    (op & 0xFFFF_FC1F) == 0xD65F_0000 || op == 0xD65F_0BFF || op == 0xD65F_0FFF
}

struct ActiveFrame {
    entry_pc: u64,
    expected_ret: u64,
    start_idx: usize,
    insns: usize,
}

/// 执行离线函数识别（支持多模块表、ELF 符号加载、JNI/HLE 自动标注与密码学窗口联动）
pub fn identify_trace_functions(
    reader: &TraceReader,
    opts: &FuncIdentifyOptions,
) -> EmuResult<(FuncIdentifyReport, SymbolResolver)> {
    let mut resolver = SymbolResolver::from_reader(reader, opts.base_addr);
    let mut loaded_elf_symbols = 0usize;
    for src in &opts.elf_sources {
        loaded_elf_symbols += resolver.load_elf(&src.path, src.base_override)?;
    }

    let total = reader.len();
    if total == 0 {
        return Ok((
            FuncIdentifyReport {
                scanned_insns: 0,
                loaded_elf_symbols,
                total_identified: 0,
                functions: Vec::new(),
                external_calls: Vec::new(),
            },
            resolver,
        ));
    }

    let raw_start = opts.min_seq.map(|s| s as usize).unwrap_or(0);
    if raw_start >= total {
        return Ok((
            FuncIdentifyReport {
                scanned_insns: 0,
                loaded_elf_symbols,
                total_identified: 0,
                functions: Vec::new(),
                external_calls: Vec::new(),
            },
            resolver,
        ));
    }
    let start_idx = raw_start;
    let end_idx = opts
        .max_seq
        .map(|s| (s as usize).min(total - 1))
        .unwrap_or(total - 1);
    if start_idx > end_idx {
        return Ok((
            FuncIdentifyReport {
                scanned_insns: 0,
                loaded_elf_symbols,
                total_identified: 0,
                functions: Vec::new(),
                external_calls: Vec::new(),
            },
            resolver,
        ));
    }

    // 单遍 O(M) 预索引全量 HLE 事件与 RegDeltaExtra（彻底杜绝热循环内 Vec 分配与非单调 .ext 的 O(N*M) 退化）
    let mut hle_by_seq: HashMap<u32, Vec<crate::tracer::HleTraceEvent>> = HashMap::new();
    let mut reg_extra_by_seq: HashMap<u32, Vec<(u8, u64)>> = HashMap::new();
    if reader.has_ext() {
        for hle in reader.hle_events() {
            hle_by_seq.entry(hle.seq_low32).or_default().push(hle);
        }
        let ext_total = reader.ext_len();
        for ei in 0..ext_total {
            if let Some(er) = reader.get_ext(ei) {
                if er.kind == ExtKind::RegDeltaExtra as u8 {
                    reg_extra_by_seq
                        .entry(er.seq_low32)
                        .or_default()
                        .push((er.size_or_reg, er.value));
                }
            }
        }
    }

    // 预计算密码学特征窗口，并按 [start_idx..=end_idx] 完整区间扫描归因到所有参与该算法窗口的活跃函数
    let crypto_groups = reader.scan_crypto();
    let mut crypto_windows: Vec<(usize, usize, &'static str)> = crypto_groups
        .iter()
        .filter(|cg| cg.end_idx >= start_idx && cg.start_idx <= end_idx)
        .map(|cg| (cg.start_idx, cg.end_idx, cg.algorithm))
        .collect();
    crypto_windows.sort_by_key(|&(s, e, _)| (s, e));
    let mut crypto_cursor = 0usize;
    let mut func_crypto_tags: HashMap<u64, Vec<&'static str>> = HashMap::new();

    // 轻量运行期寄存器追踪：cur_regs 始终维持当前指令 idx 的“执行前 (pre-exec)”状态
    let mut cur_regs: [Option<u64>; 32] = [None; 32];
    if start_idx == 0 {
        for (r, v) in reader.initial_reg_snapshot() {
            if (r as usize) < 32 {
                cur_regs[r as usize] = Some(v);
            }
        }
    }

    let mut funcs: HashMap<u64, FuncAcc> = HashMap::new();
    let mut ext_calls: HashMap<(String, &'static str), ExternalCallStat> = HashMap::new();
    let mut stack: Vec<ActiveFrame> = Vec::with_capacity(64);
    let mut decode_cache = DecodedInsnCache::new();

    // 压入顶层入口函数帧
    if let Some(first_rec) = reader.get(start_idx) {
        let entry_pc = first_rec.pc;
        let acc = funcs
            .entry(entry_pc)
            .or_insert_with(|| FuncAcc::new(entry_pc, "entry", start_idx));
        acc.call_count = 1;
        for (r, slot) in cur_regs.iter().enumerate().take(4) {
            if let Some(v) = *slot {
                acc.sample_args.push((format!("X{r}"), v));
            }
        }
        stack.push(ActiveFrame {
            entry_pc,
            expected_ret: 0,
            start_idx,
            insns: 0,
        });
    }

    let mut scanned = 0usize;
    let mut just_popped_by_ret = false;
    let mut skip_stub_ret_idx: Option<usize> = None;
    for idx in start_idx..=end_idx {
        let Some(rec) = reader.get(idx) else {
            break;
        };
        scanned += 1;
        let pc = rec.pc;
        let op = rec.opcode;

        // 跳过已被归类为外部 JNI 桩的单指令 RET 跳板（仅同步其执行后寄存器增量，不计入调用者指令数/跨度，也不误弹调用者栈帧）
        if skip_stub_ret_idx == Some(idx) {
            skip_stub_ret_idx = None;
            let seq_low = rec.seq_low32;
            let next_rec = (idx < end_idx).then(|| reader.get(idx + 1)).flatten();
            let next_seq_contiguous = next_rec
                .as_ref()
                .is_some_and(|nr| nr.seq_low32 == seq_low.wrapping_add(1));
            if let Some((rid, rval)) =
                next_rec
                    .as_ref()
                    .filter(|_| next_seq_contiguous)
                    .and_then(|nr| {
                        (nr.primary_reg_id != 0xFF)
                            .then_some((nr.primary_reg_id, nr.primary_reg_val))
                    })
            {
                if (rid as usize) < 32 {
                    cur_regs[rid as usize] = Some(rval);
                }
            }
            if let Some(extras) = next_rec
                .as_ref()
                .filter(|nr| next_seq_contiguous && (nr._reserved[0] & 1) != 0)
                .and_then(|nr| {
                    let nseq = nr.seq_low32;
                    reg_extra_by_seq.get(&nseq)
                })
            {
                for &(rid, rval) in extras {
                    if (rid as usize) < 32 {
                        cur_regs[rid as usize] = Some(rval);
                    }
                }
            }
            continue;
        }

        // 若多调用 Trace 的上一顶层函数刚通过 RET 结束（stack 为空），以当前 PC 开启新顶层帧
        if stack.is_empty() {
            let acc = funcs
                .entry(pc)
                .or_insert_with(|| FuncAcc::new(pc, "entry", idx));
            acc.call_count += 1;
            if acc.sample_args.is_empty() {
                for (r, slot) in cur_regs.iter().enumerate().take(4) {
                    if let Some(v) = *slot {
                        acc.sample_args.push((format!("X{r}"), v));
                    }
                }
            }
            stack.push(ActiveFrame {
                entry_pc: pc,
                expected_ret: 0,
                start_idx: idx,
                insns: 0,
            });
            just_popped_by_ret = false;
        } else if just_popped_by_ret {
            // 上一条 RET 已经精确弹出对应帧：跳过本轮 expected_ret 匹配，避免递归调用误弹外层同返回点帧！
            just_popped_by_ret = false;
        } else if stack.len() > 1 {
            // 兜底：若被调函数未在 Trace 内看到 RET（如逃逸返回 / longjmp），按 expected_ret 同步弹出
            if let Some(pos) = stack
                .iter()
                .rposition(|f| f.expected_ret != 0 && f.expected_ret == pc)
            {
                while stack.len() > pos {
                    if let Some(frame) = stack.pop() {
                        if let Some(f) = funcs.get_mut(&frame.entry_pc) {
                            f.finish_call(frame.insns, idx.saturating_sub(1), cur_regs[0]);
                        }
                    }
                }
            }
        }

        // 检测尾调用或未通过 BL 进入的独立序言函数（先结算旧帧指令再切换归属，杜绝吞掉调用者指令数！）
        if is_arm64_frame_stp_pre(op) {
            let (entry_candidate, backed_up) = if idx > start_idx {
                reader
                    .get(idx - 1)
                    .filter(|prev| {
                        prev.pc.wrapping_add(4) == pc && is_arm64_pac_or_bti_entry(prev.opcode)
                    })
                    .map(|prev| (prev.pc, true))
                    .unwrap_or((pc, false))
            } else {
                (pc, false)
            };
            let is_top_entry = stack.last().is_some_and(|t| t.entry_pc == entry_candidate);
            if !is_top_entry {
                // 若向前跨过了 paciasp/bti，须检查 idx - 2（即 entry_candidate 之前那条指令）是否为顺序落入
                let prev_idx = if backed_up {
                    idx.checked_sub(2)
                } else {
                    idx.checked_sub(1)
                };
                let is_fresh_jump = prev_idx
                    .filter(|&pi| pi >= start_idx)
                    .and_then(|pi| reader.get(pi))
                    .is_some_and(|prev| prev.pc.wrapping_add(4) != entry_candidate);
                if is_fresh_jump {
                    if let Some(top) = stack.last_mut() {
                        let old_entry = top.entry_pc;
                        let old_insns = top.insns;
                        if old_insns > 0 {
                            if let Some(old_f) = funcs.get_mut(&old_entry) {
                                old_f.finish_call(old_insns, idx.saturating_sub(1), cur_regs[0]);
                            }
                        }
                        top.entry_pc = entry_candidate;
                        top.start_idx = idx;
                        top.insns = 0;
                    }
                    let acc = funcs
                        .entry(entry_candidate)
                        .or_insert_with(|| FuncAcc::new(entry_candidate, "prologue", idx));
                    acc.has_prologue = true;
                    acc.call_count += 1;
                }
            }
        }

        // 统计当前活跃栈顶函数的代码范围、指令数与完整密码学窗口归因
        while crypto_cursor < crypto_windows.len() && crypto_windows[crypto_cursor].1 < idx {
            crypto_cursor += 1;
        }
        if let Some(top) = stack.last_mut() {
            top.insns += 1;
            if let Some(f) = funcs.get_mut(&top.entry_pc) {
                if pc < f.code_min_pc {
                    f.code_min_pc = pc;
                }
                if pc > f.code_max_pc {
                    f.code_max_pc = pc;
                }
                if (idx == top.start_idx
                    && (is_arm64_pac_or_bti_entry(op) || is_arm64_frame_stp_pre(op)))
                    || (idx == top.start_idx + 1 && is_arm64_frame_stp_pre(op))
                {
                    f.has_prologue = true;
                }
            }
            let mut k = crypto_cursor;
            while k < crypto_windows.len() && crypto_windows[k].0 <= idx {
                let (_, w_end, algo) = crypto_windows[k];
                if idx <= w_end {
                    let tags = func_crypto_tags.entry(top.entry_pc).or_default();
                    if !tags.contains(&algo) {
                        tags.push(algo);
                    }
                }
                k += 1;
            }
        }

        // 记录该指令关联的 HLE 外部调用事件（O(1) 查预索引表）
        let seq_low = rec.seq_low32;
        if let Some(hles) = hle_by_seq.get(&seq_low) {
            for hle in hles {
                let name = format!("HLE::{}", hle.op);
                let stat =
                    ext_calls
                        .entry((name.clone(), "hle"))
                        .or_insert_with(|| ExternalCallStat {
                            name,
                            kind: "hle",
                            call_count: 0,
                            first_idx: idx,
                            callers: Vec::new(),
                        });
                stat.call_count += 1;
                if stat.callers.len() < 8 && !stat.callers.contains(&hle.pc) {
                    stat.callers.push(hle.pc);
                }
            }
        }

        // 零分配读取指令 idx 执行后的寄存器变更（内联 primary_reg + 预索引 RegDeltaExtra）
        let next_rec = (idx < end_idx).then(|| reader.get(idx + 1)).flatten();
        let next_seq_contiguous = next_rec
            .as_ref()
            .is_some_and(|nr| nr.seq_low32 == seq_low.wrapping_add(1));
        let inline_delta = next_rec
            .as_ref()
            .filter(|_| next_seq_contiguous)
            .and_then(|nr| {
                (nr.primary_reg_id != 0xFF).then_some((nr.primary_reg_id, nr.primary_reg_val))
            });
        let extra_deltas = next_rec
            .as_ref()
            .filter(|nr| next_seq_contiguous && (nr._reserved[0] & 1) != 0)
            .and_then(|nr| {
                let nseq = nr.seq_low32;
                reg_extra_by_seq.get(&nseq)
            });
        let post_x0 = inline_delta
            .and_then(|(rid, v)| (rid == 0).then_some(v))
            .or_else(|| {
                extra_deltas.and_then(|v| v.iter().find(|&&(rid, _)| rid == 0).map(|&(_, val)| val))
            })
            .or(cur_regs[0]);

        // 检测 BL imm26 (0x9400_0000..0x97FF_FFFF)
        if (op & 0xFC00_0000) == 0x9400_0000 {
            let imm26 = ((op & 0x03FF_FFFF) as i32) << 6 >> 6;
            let target = pc.wrapping_add((imm26 as i64 * 4) as u64);
            let next_pc = next_rec.as_ref().map(|r| r.pc);
            let entered_traced = next_pc == Some(target);
            let acc = funcs.entry(target).or_insert_with(|| {
                FuncAcc::new(target, "bl", if entered_traced { idx + 1 } else { idx })
            });
            acc.call_count += 1;
            if acc.callers.len() < 16 {
                acc.callers.insert(pc);
            }
            if acc.sample_args.is_empty() {
                for (r, slot) in cur_regs.iter().enumerate().take(4) {
                    if let Some(v) = *slot {
                        acc.sample_args.push((format!("X{r}"), v));
                    }
                }
            }
            if entered_traced {
                stack.push(ActiveFrame {
                    entry_pc: target,
                    expected_ret: pc.wrapping_add(4),
                    start_idx: idx + 1,
                    insns: 0,
                });
            } else {
                // 逃逸到外部跳板/未追踪库：记录 0 条内部指令并采样返回后 X0
                acc.finish_call(0, idx, post_x0);
            }
        } else {
            // 检测 BLR Xn (`0xD63F_0000`) 与 PAC 分支 BLRAA/BLRAB/BLRAAZ/BLRABZ
            let is_blr = (op & 0xFFFF_FC1F) == 0xD63F_0000;
            let is_blra = (op & 0xFFFF_F800) == 0xD73F_0800 || (op & 0xFFFF_F81F) == 0xD63F_081F;
            if is_blr || is_blra {
                let rn = ((op >> 5) & 0x1F) as u8;
                let next_pc = next_rec.as_ref().map(|r| r.pc);
                let expected_ret = pc.wrapping_add(4);
                // 桌面独立仿真中 BLR 会踏入未归属任何用户模块的 1-insn JNI 桩（`0x1801_xxxx: ret`），随后立即回到 expected_ret：
                // 严格排除 HLE 跳板区与挂有 HLE 事件的记录，校验 seq 连续性，并在无 `.modules` 时仅限定 JNI 跳板区以防误吞用户 1-insn 虚函数
                let is_ext_single_insn_stub = next_seq_contiguous
                    && next_rec.as_ref().is_some_and(|nr| {
                        let nr_pc = nr.pc;
                        let nr_seq = nr.seq_low32;
                        let in_hle_trampoline = (crate::loader::trampoline::TRAMPOLINE_BASE
                            ..crate::loader::trampoline::TRAMPOLINE_BASE
                                + crate::loader::trampoline::TRAMPOLINE_SIZE)
                            .contains(&nr_pc);
                        let in_jni_trampoline = (crate::jni::env::JNI_TRAMPOLINE_BASE
                            ..crate::jni::env::JNI_TRAMPOLINE_BASE
                                + crate::jni::env::JNI_TRAMPOLINE_SIZE)
                            .contains(&nr_pc);
                        if nr_pc == expected_ret
                            || !is_arm64_ret(nr.opcode)
                            || in_hle_trampoline
                            || hle_by_seq.contains_key(&nr_seq)
                        {
                            return false;
                        }
                        let in_known_module_or_sym =
                            resolver.modules().iter().any(|m| m.contains(nr_pc))
                                || resolver.resolve_symbol(nr_pc).is_some();
                        let is_external_pc = !in_known_module_or_sym
                            && (in_jni_trampoline || !reader.modules().is_empty());
                        if !is_external_pc {
                            return false;
                        }
                        if idx + 2 <= end_idx {
                            reader.get(idx + 2).is_some_and(|r2| {
                                r2.pc == expected_ret && r2.seq_low32 == nr_seq.wrapping_add(1)
                            })
                        } else {
                            // 恰好截断在桌面端 JNI 桩单条标准 RET（0xD65F_03C0）上
                            in_jni_trampoline && nr.opcode == 0xD65F_03C0
                        }
                    });
                let jni_match = if next_pc.is_none_or(|np| np == expected_ret) {
                    detect_jni_vtable_call(
                        reader,
                        &mut decode_cache,
                        idx,
                        rn,
                        cur_regs[0],
                        cur_regs[2],
                    )
                    .map(|m| (m, false))
                } else if is_ext_single_insn_stub {
                    detect_jni_vtable_call(
                        reader,
                        &mut decode_cache,
                        idx,
                        rn,
                        cur_regs[0],
                        cur_regs[2],
                    )
                    .map(|m| (m, true))
                } else {
                    None
                };
                if let Some(((iface, jni_name), skip_next_stub_ret)) = jni_match {
                    let full_name = format!("{iface}::{jni_name}");
                    let stat = ext_calls
                        .entry((full_name.clone(), "jni"))
                        .or_insert_with(|| ExternalCallStat {
                            name: full_name,
                            kind: "jni",
                            call_count: 0,
                            first_idx: idx,
                            callers: Vec::new(),
                        });
                    stat.call_count += 1;
                    if stat.callers.len() < 8 && !stat.callers.contains(&pc) {
                        stat.callers.push(pc);
                    }
                    if skip_next_stub_ret {
                        skip_stub_ret_idx = Some(idx + 1);
                    }
                } else if let Some(target) = next_pc.filter(|&np| np != expected_ret) {
                    let acc = funcs
                        .entry(target)
                        .or_insert_with(|| FuncAcc::new(target, "blr", idx + 1));
                    acc.call_count += 1;
                    if acc.callers.len() < 16 {
                        acc.callers.insert(pc);
                    }
                    if acc.sample_args.is_empty() {
                        for (r, slot) in cur_regs.iter().enumerate().take(4) {
                            if let Some(v) = *slot {
                                acc.sample_args.push((format!("X{r}"), v));
                            }
                        }
                    }
                    stack.push(ActiveFrame {
                        entry_pc: target,
                        expected_ret,
                        start_idx: idx + 1,
                        insns: 0,
                    });
                }
            } else {
                // 检测 RET / RETAA / RETAB
                if is_arm64_ret(op) {
                    let next_pc = next_rec.as_ref().map(|r| r.pc);
                    // RET 本身不改写 X0，因此 cur_regs[0] 即为准确的被调函数返回值（不受未追踪调用者后续改写污染）
                    let callee_ret_x0 = cur_regs[0];
                    if stack.len() > 1 {
                        if let Some(np) = next_pc {
                            if let Some(pos) = stack
                                .iter()
                                .rposition(|f| f.expected_ret != 0 && f.expected_ret == np)
                            {
                                while stack.len() > pos {
                                    if let Some(frame) = stack.pop() {
                                        if let Some(f) = funcs.get_mut(&frame.entry_pc) {
                                            f.finish_call(frame.insns, idx, callee_ret_x0);
                                        }
                                    }
                                }
                                just_popped_by_ret = true;
                            } else if np != pc.wrapping_add(4) {
                                if let Some(frame) = stack.pop() {
                                    if let Some(f) = funcs.get_mut(&frame.entry_pc) {
                                        f.finish_call(frame.insns, idx, callee_ret_x0);
                                    }
                                }
                                just_popped_by_ret = true;
                            }
                        } else if let Some(frame) = stack.pop() {
                            if let Some(f) = funcs.get_mut(&frame.entry_pc) {
                                f.finish_call(frame.insns, idx, callee_ret_x0);
                            }
                            just_popped_by_ret = true;
                        }
                    } else if stack.len() == 1 && next_pc.is_some_and(|np| np != pc.wrapping_add(4))
                    {
                        // 多调用 Trace：顶层入口函数 RET 后跳转至下一次独立调用，立即结算本帧！
                        if let Some(frame) = stack.pop() {
                            if let Some(f) = funcs.get_mut(&frame.entry_pc) {
                                f.finish_call(frame.insns, idx, callee_ret_x0);
                            }
                        }
                        just_popped_by_ret = true;
                    }
                }
            }
        }

        // 在循环末尾统一应用指令 idx 的执行后寄存器变更，使下一轮 idx+1 看到准确的 pre-exec 状态
        if let Some((rid, rval)) = inline_delta {
            if (rid as usize) < 32 {
                cur_regs[rid as usize] = Some(rval);
            }
        }
        if let Some(extras) = extra_deltas {
            for &(rid, rval) in extras {
                if (rid as usize) < 32 {
                    cur_regs[rid as usize] = Some(rval);
                }
            }
        }
    }

    // 收拢尚未返回（trace 截断/顶层）的栈帧
    while let Some(frame) = stack.pop() {
        if let Some(f) = funcs.get_mut(&frame.entry_pc) {
            f.finish_call(frame.insns, end_idx, cur_regs[0]);
        }
    }

    let mut results: Vec<IdentifiedFunction> = funcs
        .into_values()
        .filter(|f| f.call_count >= opts.min_calls && f.total_insns >= opts.min_insns)
        .map(|f| {
            let resolved = resolver.resolve_addr(f.entry_pc);
            let sym = resolver.resolve_symbol(f.entry_pc);
            let tags = func_crypto_tags.remove(&f.entry_pc).unwrap_or_default();
            IdentifiedFunction {
                entry_pc: f.entry_pc,
                module_name: resolved.as_ref().and_then(|r| r.module_name.clone()),
                module_offset: resolved.map(|r| r.offset),
                symbol_name: sym,
                source: f.source,
                call_count: f.call_count,
                total_insns: f.total_insns,
                min_insns: if f.min_insns == usize::MAX {
                    0
                } else {
                    f.min_insns
                },
                max_insns: f.max_insns,
                first_idx: f.first_idx,
                last_idx: f.last_idx,
                code_min_pc: f.code_min_pc,
                code_max_pc: f.code_max_pc,
                callers: f.callers.into_iter().take(8).collect(),
                sample_args: f.sample_args,
                sample_ret: f.sample_ret,
                crypto_tags: tags,
                has_prologue: f.has_prologue,
            }
        })
        .collect();

    let total_identified = results.len();
    match opts.sort_by {
        FuncSortBy::TotalInsns => {
            results.sort_by(|a, b| {
                b.total_insns
                    .cmp(&a.total_insns)
                    .then_with(|| b.call_count.cmp(&a.call_count))
                    .then_with(|| a.entry_pc.cmp(&b.entry_pc))
            });
        }
        FuncSortBy::Calls => {
            results.sort_by(|a, b| {
                b.call_count
                    .cmp(&a.call_count)
                    .then_with(|| b.total_insns.cmp(&a.total_insns))
                    .then_with(|| a.entry_pc.cmp(&b.entry_pc))
            });
        }
        FuncSortBy::FirstSeq => {
            results.sort_by_key(|f| (f.first_idx, f.entry_pc));
        }
        FuncSortBy::Addr => {
            results.sort_by_key(|f| f.entry_pc);
        }
    }
    if opts.limit > 0 && results.len() > opts.limit {
        results.truncate(opts.limit);
    }

    let mut external_calls: Vec<ExternalCallStat> = ext_calls.into_values().collect();
    external_calls.sort_by(|a, b| {
        b.call_count
            .cmp(&a.call_count)
            .then_with(|| a.first_idx.cmp(&b.first_idx))
    });

    Ok((
        FuncIdentifyReport {
            scanned_insns: scanned,
            loaded_elf_symbols,
            total_identified,
            functions: results,
            external_calls,
        },
        resolver,
    ))
}

/// ARM64 Linux / Android 系统调用号 -> 标准名称映射
pub fn arm64_linux_syscall_name(nr: u64) -> Option<&'static str> {
    match nr {
        17 => Some("getcwd"),
        23 => Some("dup"),
        24 => Some("dup3"),
        25 => Some("fcntl"),
        29 => Some("ioctl"),
        34 => Some("mkdirat"),
        35 => Some("unlinkat"),
        43 => Some("statfs"),
        44 => Some("fstatfs"),
        48 => Some("faccessat"),
        56 => Some("openat"),
        57 => Some("close"),
        59 => Some("pipe2"),
        61 => Some("getdents64"),
        62 => Some("lseek"),
        63 => Some("read"),
        64 => Some("write"),
        65 => Some("readv"),
        66 => Some("writev"),
        67 => Some("pread64"),
        68 => Some("pwrite64"),
        78 => Some("readlinkat"),
        79 => Some("newfstatat"),
        80 => Some("fstat"),
        93 => Some("exit"),
        94 => Some("exit_group"),
        96 => Some("set_tid_address"),
        98 => Some("futex"),
        101 => Some("nanosleep"),
        113 => Some("clock_gettime"),
        114 => Some("clock_getres"),
        115 => Some("clock_nanosleep"),
        122 => Some("sched_setaffinity"),
        123 => Some("sched_getaffinity"),
        124 => Some("sched_yield"),
        129 => Some("kill"),
        130 => Some("tkill"),
        131 => Some("tgkill"),
        132 => Some("sigaltstack"),
        134 => Some("rt_sigaction"),
        135 => Some("rt_sigprocmask"),
        139 => Some("rt_sigreturn"),
        160 => Some("uname"),
        166 => Some("umask"),
        167 => Some("prctl"),
        169 => Some("gettimeofday"),
        172 => Some("getpid"),
        173 => Some("getppid"),
        174 => Some("getuid"),
        175 => Some("geteuid"),
        176 => Some("getgid"),
        177 => Some("getegid"),
        178 => Some("gettid"),
        179 => Some("sysinfo"),
        198 => Some("socket"),
        200 => Some("bind"),
        203 => Some("connect"),
        206 => Some("sendto"),
        207 => Some("recvfrom"),
        214 => Some("brk"),
        215 => Some("munmap"),
        216 => Some("mremap"),
        220 => Some("clone"),
        221 => Some("execve"),
        222 => Some("mmap"),
        226 => Some("mprotect"),
        233 => Some("madvise"),
        260 => Some("wait4"),
        261 => Some("prlimit64"),
        270 => Some("process_vm_readv"),
        276 => Some("renameat2"),
        278 => Some("getrandom"),
        279 => Some("memfd_create"),
        291 => Some("statx"),
        435 => Some("clone3"),
        437 => Some("openat2"),
        _ => None,
    }
}

/// 将 `SVC #0` 的 `X8` 系统调用号与常见参数格式化为内联可读标注（例如 `SYS_openat("/proc/self/exe")`）
pub fn format_svc_inline<F>(
    nr: u64,
    args: &[Option<u64>; 6],
    ret_x0: Option<u64>,
    mut read_cstr: F,
) -> String
where
    F: FnMut(u64) -> Option<String>,
{
    let name = arm64_linux_syscall_name(nr)
        .map(|s| format!("SYS_{s}"))
        .unwrap_or_else(|| format!("SYS_#{nr}"));
    let fmt_opt = |v: Option<u64>| match v {
        Some(x) => format!("0x{x:x}"),
        None => "?".to_string(),
    };
    let arg_desc = match nr {
        // 路径在 X1 的 *at 系统调用：精确区分第 3/4 参数语义
        56 | 35 => {
            let path = args[1]
                .and_then(&mut read_cstr)
                .map(|s| format!("\"{s}\""))
                .unwrap_or_else(|| fmt_opt(args[1]));
            format!("{path}, flags={}", fmt_opt(args[2]))
        }
        34 | 48 => {
            let path = args[1]
                .and_then(&mut read_cstr)
                .map(|s| format!("\"{s}\""))
                .unwrap_or_else(|| fmt_opt(args[1]));
            format!("{path}, mode={}", fmt_opt(args[2]))
        }
        78 => {
            let path = args[1]
                .and_then(&mut read_cstr)
                .map(|s| format!("\"{s}\""))
                .unwrap_or_else(|| fmt_opt(args[1]));
            format!("{path}, buf={}, len={}", fmt_opt(args[2]), fmt_opt(args[3]))
        }
        79 => {
            let path = args[1]
                .and_then(&mut read_cstr)
                .map(|s| format!("\"{s}\""))
                .unwrap_or_else(|| fmt_opt(args[1]));
            format!(
                "{path}, statbuf={}, flags={}",
                fmt_opt(args[2]),
                fmt_opt(args[3])
            )
        }
        437 => {
            let path = args[1]
                .and_then(&mut read_cstr)
                .map(|s| format!("\"{s}\""))
                .unwrap_or_else(|| fmt_opt(args[1]));
            format!("{path}, how={}", fmt_opt(args[2]))
        }
        // 路径在 X0 的系统调用
        43 | 221 => {
            let path = args[0]
                .and_then(&mut read_cstr)
                .map(|s| format!("\"{s}\""))
                .unwrap_or_else(|| fmt_opt(args[0]));
            path
        }
        // read / write / pread64 / pwrite64
        63 | 64 | 67 | 68 => format!(
            "fd={}, buf={}, len={}",
            fmt_opt(args[0]),
            fmt_opt(args[1]),
            fmt_opt(args[2])
        ),
        // close / fstat
        57 | 80 => format!("fd={}", fmt_opt(args[0])),
        // clock_gettime(clk_id, tp)
        113 => format!("clk={}, tp={}", fmt_opt(args[0]), fmt_opt(args[1])),
        // gettimeofday(tv, tz)
        169 => format!("tv={}", fmt_opt(args[0])),
        // getrandom(buf, len, flags)
        278 => format!(
            "buf={}, len={}, flags={}",
            fmt_opt(args[0]),
            fmt_opt(args[1]),
            fmt_opt(args[2])
        ),
        // tgkill(tgid, tid, sig)
        131 => format!(
            "tgid={}, tid={}, sig={}",
            args[0].map(|v| v.to_string()).unwrap_or_else(|| "?".into()),
            args[1].map(|v| v.to_string()).unwrap_or_else(|| "?".into()),
            args[2].map(|v| v.to_string()).unwrap_or_else(|| "?".into())
        ),
        // rt_sigaction(sig, act, oldact)
        134 => format!(
            "sig={}, act={}",
            args[0].map(|v| v.to_string()).unwrap_or_else(|| "?".into()),
            fmt_opt(args[1])
        ),
        // mmap / mprotect / munmap
        222 => format!(
            "addr={}, len={}, prot={}",
            fmt_opt(args[0]),
            fmt_opt(args[1]),
            fmt_opt(args[2])
        ),
        226 => format!(
            "addr={}, len={}, prot={}",
            fmt_opt(args[0]),
            fmt_opt(args[1]),
            fmt_opt(args[2])
        ),
        215 => format!("addr={}, len={}", fmt_opt(args[0]), fmt_opt(args[1])),
        // prctl(option, arg2)
        167 => format!("opt={}, arg2={}", fmt_opt(args[0]), fmt_opt(args[1])),
        // 无参查询类
        172..=178 => String::new(),
        _ => format!("x0={}, x1={}", fmt_opt(args[0]), fmt_opt(args[1])),
    };
    let ret_part = match ret_x0 {
        Some(r) => {
            let signed = r as i64;
            if (-4095..0).contains(&signed) {
                format!(" = {signed}")
            } else {
                format!(" = 0x{r:x}")
            }
        }
        None => String::new(),
    };
    format!("{name}({arg_desc}){ret_part}")
}
