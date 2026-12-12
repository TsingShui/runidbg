use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use goblin::elf::header::EM_AARCH64;
use goblin::elf::reloc::{
    R_AARCH64_ABS64, R_AARCH64_GLOB_DAT, R_AARCH64_IRELATIVE, R_AARCH64_JUMP_SLOT,
    R_AARCH64_RELATIVE, R_AARCH64_TLS_TPREL,
};
use goblin::elf::Elf;
use unicorn_engine::RegisterARM64;

use crate::backend::CpuBackend;

use crate::cpu::{CpuContext, RET_MAGIC_ADDR};
use crate::error::{EmuError, EmuResult};
use crate::loader::elf::{
    compute_phdr_vaddr, extract_dynsyms, extract_init_array, map_pt_load_segments,
    prepare_elf_bytes, LoadedModule,
};
use crate::loader::trampoline::{HleBuiltin, TrampolineTable};
use crate::memory::{align_up, MemoryManager, PAGE_SIZE};

/// 默认系统库与业务库加载起始基址
const SYS_MODULE_BASE: u64 = 0x2000_0000;
const APP_MODULE_BASE: u64 = 0x4000_0000;
const MODULE_ALIGN: u64 = 0x0010_0000; // 1MB 模块间隔对齐

struct StagedModule {
    name: String,
    base_addr: u64,
    bytes: Vec<u8>,
}

/// 动态加载（`dlopen` / `android_dlopen_ext`）捕获到的库镜像记录
#[derive(Debug, Clone)]
pub struct DynamicLibraryCapture {
    pub name: String,
    pub path: String,
    pub base_addr: u64,
    pub image_size: u64,
    pub bytes: Vec<u8>,
}

/// 动态链接器可序列化状态（供 `.rtape` 磁带持久化）
#[derive(Debug, Clone)]
pub(crate) struct LinkerTapeState {
    pub modules: Vec<LoadedModule>,
    pub aliases: Vec<(String, String)>,
    pub load_order: Vec<String>,
    pub next_sys_base: u64,
    pub next_app_base: u64,
    pub hle_overrides: Vec<String>,
    pub next_tls_offset: u64,
    pub search_paths: Vec<String>,
    pub memory_libs: Vec<(String, Vec<u8>)>,
    pub dynamic_captures: Vec<DynamicLibraryCapture>,
}

/// 双轨混合动态链接器
///
/// 支持：
/// 1. 递归加载 `DT_NEEDED` 依赖库（从配置的 Sysroot / 搜索目录查找真实 Android Bionic `.so`）。
/// 2. 热点函数 HLE 劫持表（如 `malloc`/`memcpy`/`__system_property_get`），优先路由至原生 Rust 跳板实现。
/// 3. 完整 AArch64 重定位（含 `R_AARCH64_IRELATIVE` 与 `R_AARCH64_TLS_TPREL64`）。
/// 4. 按依赖顺序自动执行 `.init_array` / `DT_INIT` 构造器。
pub struct DynamicLinker {
    search_paths: Vec<PathBuf>,
    memory_libs: HashMap<String, Vec<u8>>,
    modules: HashMap<String, LoadedModule>,
    /// 模块别名表（`basename` / `DT_SONAME` -> `modules` 规范键），防止重复加载同名/同 SONAME 库
    aliases: HashMap<String, String>,
    /// 正在递归加载中的模块名集合（防止循环/自依赖 `DT_NEEDED` 触发栈溢出）
    loading: HashSet<String>,
    load_order: Vec<String>,
    next_sys_base: u64,
    next_app_base: u64,
    /// 强制劫持到 HLE 跳板的符号集合（即便加载了真实 `libc.so` 也会被原生 Rust 实现接管）
    hle_overrides: HashSet<String>,
    /// 静态 TLS 偏移分配游标（相对于 `TPIDR_EL0`）
    next_tls_offset: u64,
    dynamic_captures: Vec<DynamicLibraryCapture>,
}

impl Default for DynamicLinker {
    fn default() -> Self {
        Self::new(true)
    }
}

impl DynamicLinker {
    /// 创建动态链接器；`enable_default_hle_accel = true` 时默认开启高频 libc 函数 HLE 加速
    pub fn new(enable_default_hle_accel: bool) -> Self {
        let mut hle_overrides = HashSet::new();
        if enable_default_hle_accel {
            for sym in [
                "malloc",
                "calloc",
                "realloc",
                "free",
                "memcpy",
                "memmove",
                "memset",
                "memcmp",
                "strlen",
                "__system_property_get",
                "__android_log_print",
            ] {
                hle_overrides.insert(sym.to_string());
            }
        }

        Self {
            search_paths: Vec::new(),
            memory_libs: HashMap::new(),
            modules: HashMap::new(),
            aliases: HashMap::new(),
            loading: HashSet::new(),
            load_order: Vec::new(),
            next_sys_base: SYS_MODULE_BASE,
            next_app_base: APP_MODULE_BASE,
            hle_overrides,
            next_tls_offset: 0x3000, // 避开前部 Bionic 固定槽位与 pthread/errno 区
            dynamic_captures: Vec::new(),
        }
    }

    /// 添加 `.so` 依赖搜索目录（例如 Android API 30 sysroot `/system/lib64`）
    pub fn add_search_path(&mut self, dir: impl AsRef<Path>) {
        self.search_paths.push(dir.as_ref().to_path_buf());
    }

    /// 注册内存中的 `.so` 字节流（供 APK 加载后自动解析 `DT_NEEDED` 依赖，无需写临时文件）
    pub fn add_memory_library(&mut self, name: impl Into<String>, bytes: Vec<u8>) {
        self.memory_libs.insert(name.into(), bytes);
    }

    /// 按库名读取已注册的内存 `.so` 字节流
    pub fn get_memory_library(&self, name: &str) -> Option<&[u8]> {
        self.memory_libs.get(name).map(Vec::as_slice)
    }

    /// 手动启用或取消某个符号的 HLE 劫持覆盖
    pub fn set_hle_override(&mut self, symbol: &str, enabled: bool) {
        if enabled {
            self.hle_overrides.insert(symbol.to_string());
        } else {
            self.hle_overrides.remove(symbol);
        }
    }

    /// 返回按依赖拓扑顺序排列的已加载模块名列表
    pub fn load_order(&self) -> &[String] {
        &self.load_order
    }

    /// 返回按加载顺序排列的全部已加载模块副本
    pub fn all_modules(&self) -> Vec<LoadedModule> {
        self.load_order
            .iter()
            .filter_map(|name| self.modules.get(name).cloned())
            .collect()
    }

    pub fn dynamic_captures(&self) -> &[DynamicLibraryCapture] {
        &self.dynamic_captures
    }

    pub(crate) fn record_dynamic_capture(&mut self, cap: DynamicLibraryCapture) {
        if !self
            .dynamic_captures
            .iter()
            .any(|c| c.base_addr == cap.base_addr)
        {
            self.dynamic_captures.push(cap);
        }
    }

    /// 按模块名或别名（basename / `DT_SONAME`）查询已加载的 `LoadedModule`
    pub fn get_module(&self, name: &str) -> Option<&LoadedModule> {
        if let Some(m) = self.modules.get(name) {
            return Some(m);
        }
        if let Some(canon) = self.aliases.get(name) {
            return self.modules.get(canon);
        }
        let base = Path::new(name)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(name);
        self.modules
            .get(base)
            .or_else(|| self.aliases.get(base).and_then(|c| self.modules.get(c)))
    }

    fn is_module_loaded(&self, name: &str) -> bool {
        self.modules.contains_key(name) || self.aliases.contains_key(name)
    }

    pub(crate) fn export_tape_state(&self) -> LinkerTapeState {
        LinkerTapeState {
            modules: self.all_modules(),
            aliases: self
                .aliases
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            load_order: self.load_order.clone(),
            next_sys_base: self.next_sys_base,
            next_app_base: self.next_app_base,
            hle_overrides: self.hle_overrides.iter().cloned().collect(),
            next_tls_offset: self.next_tls_offset,
            search_paths: self
                .search_paths
                .iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect(),
            memory_libs: self
                .memory_libs
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            dynamic_captures: self.dynamic_captures.clone(),
        }
    }

    pub(crate) fn restore_tape_state(&mut self, state: LinkerTapeState) {
        self.modules.clear();
        self.aliases.clear();
        self.loading.clear();
        for m in state.modules {
            let base = Path::new(&m.name)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(m.name.as_str())
                .to_string();
            if base != m.name {
                self.aliases.insert(base, m.name.clone());
            }
            self.modules.insert(m.name.clone(), m);
        }
        for (alias, canonical) in state.aliases {
            if self.modules.contains_key(&canonical) {
                self.aliases.insert(alias, canonical);
            }
        }
        self.load_order = state.load_order;
        self.next_sys_base = state.next_sys_base;
        self.next_app_base = state.next_app_base;
        self.hle_overrides = state.hle_overrides.into_iter().collect();
        self.next_tls_offset = state.next_tls_offset;
        // 保留调用方在 Builder 中显式传入的 search_paths，并追加磁带中在当前宿主机存在的路径
        for p in state.search_paths {
            let pb = PathBuf::from(p);
            if pb.exists() && !self.search_paths.contains(&pb) {
                self.search_paths.push(pb);
            }
        }
        self.memory_libs = state.memory_libs.into_iter().collect();
        self.dynamic_captures = state.dynamic_captures;
    }

    /// 从文件路径加载目标 `.so`（递归加载 `DT_NEEDED` 依赖，并可选执行 `.init_array`）
    pub fn load_file<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
        cpu: &CpuContext,
        trampolines: &mut TrampolineTable,
        path: impl AsRef<Path>,
        run_init: bool,
    ) -> EmuResult<LoadedModule> {
        let path_ref = path.as_ref();
        let name = path_ref
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unknown.so")
            .to_string();

        if let Some(existing) = self.get_module(&name) {
            return Ok(existing.clone());
        }

        let bytes = fs::read(path_ref)?;
        self.load_bytes(uc, mem, cpu, trampolines, &bytes, name, false, run_init)
    }

    /// 从字节切片加载 `.so`（两阶段加载：Phase 1 映射全部依赖并发布符号，Phase 2 统一重定位，Phase 3 按拓扑顺序执行 `.init_array`）
    ///
    /// 内置 `loading` 防环集合（覆盖模块名、basename 与 `DT_SONAME`），既杜绝循环/自依赖 `DT_NEEDED` 栈溢出，
    /// 又确保 `A <-> B` 循环依赖双方都能正确解析彼此的导出符号。
    #[allow(clippy::too_many_arguments)]
    pub fn load_bytes<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
        cpu: &CpuContext,
        trampolines: &mut TrampolineTable,
        bytes: &[u8],
        name: String,
        is_system_lib: bool,
        run_init: bool,
    ) -> EmuResult<LoadedModule> {
        let norm_name = Path::new(&name)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(name.as_str())
            .to_string();
        if let Some(existing) = self.get_module(&name) {
            return Ok(existing.clone());
        }
        if self.loading.contains(&name) || self.loading.contains(&norm_name) {
            return Err(EmuError::InvalidElf(format!(
                "模块 `{name}` 正在加载中，禁止直接重入 load_bytes"
            )));
        }

        let prev_load_order_len = self.load_order.len();
        let prev_tls_offset = self.next_tls_offset;
        let mut inserted_keys: Vec<String> = Vec::new();
        let mut inserted_aliases: Vec<String> = Vec::new();
        let mut staged: Vec<StagedModule> = Vec::new();

        let rollback = |linker: &mut Self, keys: &[String], aliases: &[String]| {
            for k in keys {
                linker.modules.remove(k);
            }
            for a in aliases {
                linker.aliases.remove(a);
            }
            linker.load_order.truncate(prev_load_order_len);
            linker.next_tls_offset = prev_tls_offset;
        };

        let stage_res = self.stage_module_tree(
            uc,
            mem,
            bytes.to_vec(),
            name.clone(),
            is_system_lib,
            &mut staged,
            &mut inserted_keys,
            &mut inserted_aliases,
        );
        self.loading.clear();
        if let Err(err) = stage_res {
            rollback(self, &inserted_keys, &inserted_aliases);
            return Err(err);
        }

        // Phase 2a: 先对全部 staged 模块完成普通重定位（确保环依赖 A <-> B 双方 GOT/PLT 均已就绪）
        let mut per_mod_irelatives: Vec<Vec<(u64, u64)>> = Vec::with_capacity(staged.len());
        let reloc_res: EmuResult<()> = (|| {
            for item in &staged {
                let elf = Elf::parse(&item.bytes)?;
                let base_addr = item.base_addr;
                let mut irelatives = Vec::new();
                let all_relocs = elf.dynrelas.iter().chain(elf.pltrelocs.iter());
                for reloc in all_relocs {
                    let patch_addr = base_addr + reloc.r_offset;
                    let addend = reloc.r_addend.unwrap_or(0);

                    match reloc.r_type {
                        R_AARCH64_RELATIVE => {
                            let target = base_addr.wrapping_add_signed(addend);
                            mem.write_u64(uc, patch_addr, target)?;
                        }
                        R_AARCH64_GLOB_DAT | R_AARCH64_ABS64 | R_AARCH64_JUMP_SLOT => {
                            if let Some(sym) = elf.dynsyms.get(reloc.r_sym) {
                                let sym_name = elf.dynstrtab.get_at(sym.st_name).unwrap_or("");
                                let is_weak = sym.st_bind() == goblin::elf::sym::STB_WEAK;
                                let sym_type = sym.st_type();
                                let min_obj_size = if addend > 0 {
                                    sym.st_size.max((addend as u64).saturating_add(64))
                                } else {
                                    sym.st_size
                                };
                                let resolved = self.resolve_symbol(
                                    uc,
                                    mem,
                                    trampolines,
                                    sym_name,
                                    if sym.st_value != 0 {
                                        Some(base_addr + sym.st_value)
                                    } else {
                                        None
                                    },
                                    is_weak,
                                    sym_type,
                                    min_obj_size,
                                    reloc.r_type,
                                )?;
                                let target = resolved.wrapping_add_signed(addend);
                                mem.write_u64(uc, patch_addr, target)?;
                            }
                        }
                        R_AARCH64_IRELATIVE => {
                            let resolver_addr = base_addr.wrapping_add_signed(addend);
                            irelatives.push((patch_addr, resolver_addr));
                        }
                        R_AARCH64_TLS_TPREL => {
                            let tls_off = self.next_tls_offset;
                            self.next_tls_offset += 8;
                            mem.write_u64(uc, patch_addr, tls_off.wrapping_add_signed(addend))?;
                        }
                        _ => {}
                    }
                }
                per_mod_irelatives.push(irelatives);
            }

            // Phase 2b: 所有模块普通重定位完成后，再执行 R_AARCH64_IRELATIVE 解析器并提取 .init_array
            for (item, irelatives) in staged.iter().zip(per_mod_irelatives) {
                for (patch_addr, resolver_addr) in irelatives {
                    cpu.prepare_call(uc, &[])?;
                    uc.run_simple(resolver_addr, RET_MAGIC_ADDR, 0, 0)?;
                    let resolved_fn = uc.reg_read(RegisterARM64::X0)?;
                    mem.write_u64(uc, patch_addr, resolved_fn)?;
                }
                let elf = Elf::parse(&item.bytes)?;
                let init_array = extract_init_array(uc, mem, &elf, item.base_addr)?;
                if let Some(m) = self.modules.get_mut(&item.name) {
                    m.init_array = init_array;
                }
            }
            Ok(())
        })();
        if let Err(err) = reloc_res {
            rollback(self, &inserted_keys, &inserted_aliases);
            return Err(err);
        }

        // Phase 3: 按依赖拓扑顺序执行 .init_array / DT_INIT 构造器（失败同样回滚注册表）
        if run_init {
            for item in &staged {
                if let Some(m) = self.modules.get(&item.name).cloned() {
                    if let Err(err) = Self::run_init_array(uc, cpu, &m) {
                        rollback(self, &inserted_keys, &inserted_aliases);
                        return Err(err);
                    }
                }
            }
        }

        self.modules
            .get(&name)
            .cloned()
            .ok_or_else(|| EmuError::InvalidElf(format!("模块 `{name}` 加载后未注册")))
    }

    /// Phase 1: 递归解析并映射本模块及所有可达 `DT_NEEDED` 依赖，立即发布符号并按后序追加到 `staged`
    #[allow(clippy::too_many_arguments)]
    fn stage_module_tree<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
        bytes: Vec<u8>,
        name: String,
        is_system_lib: bool,
        staged: &mut Vec<StagedModule>,
        inserted_keys: &mut Vec<String>,
        inserted_aliases: &mut Vec<String>,
    ) -> EmuResult<()> {
        // 兼容被加壳/内存转储工具篡改元数据的 ELF（如 e_shstrndx 指向整文件 NOBITS 段或 PT_DYNAMIC 指向截断副本）：
        // 仅向 Elf::parse 提供修补后的视图，PT_LOAD 映射保持原始 bytes 原样以防触发壳内头自校验。
        let prepared = prepare_elf_bytes(&bytes);
        let elf = Elf::parse(&prepared)?;
        if !elf.is_64 || elf.header.e_machine != EM_AARCH64 {
            return Err(EmuError::InvalidElf(format!(
                "模块 `{name}` 非 64 位 AArch64 ELF"
            )));
        }

        let norm_name = Path::new(&name)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(name.as_str())
            .to_string();
        let mut local_aliases = Vec::new();
        self.loading.insert(name.clone());
        self.loading.insert(norm_name.clone());
        if norm_name != name {
            local_aliases.push(norm_name.clone());
        }
        if let Some(soname) = elf.soname {
            let so_base = Path::new(soname)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(soname);
            self.loading.insert(soname.to_string());
            self.loading.insert(so_base.to_string());
            if soname != name {
                local_aliases.push(soname.to_string());
            }
            if so_base != name && so_base != soname {
                local_aliases.push(so_base.to_string());
            }
        }

        // 先为本模块分配加载基址、映射 PT_LOAD 并发布导出符号，使循环依赖的对端模块也能解析到本模块符号
        let base_addr = if is_system_lib {
            self.next_sys_base
        } else {
            self.next_app_base
        };
        let vma_label = if is_system_lib {
            format!("/system/lib64/{norm_name}")
        } else {
            format!("/data/local/tmp/{norm_name}")
        };
        let max_vaddr = map_pt_load_segments(uc, mem, &elf, &bytes, base_addr, &vma_label)?;
        let image_size = align_up(max_vaddr.max(PAGE_SIZE), PAGE_SIZE);
        if is_system_lib {
            self.next_sys_base = align_up(base_addr + image_size + PAGE_SIZE, MODULE_ALIGN);
        } else {
            self.next_app_base = align_up(base_addr + image_size + PAGE_SIZE, MODULE_ALIGN);
        }

        let symbols = extract_dynsyms(&elf, base_addr);
        let needed: Vec<String> = elf.libraries.iter().map(|s| s.to_string()).collect();
        let (phdr_addr, phnum) = compute_phdr_vaddr(&elf, base_addr);

        let module = LoadedModule {
            name: name.clone(),
            base_addr,
            image_size,
            phdr_addr,
            phnum,
            symbols,
            needed: needed.clone(),
            init_array: Vec::new(),
        };
        self.modules.insert(name.clone(), module);
        inserted_keys.push(name.clone());
        for alias in local_aliases {
            if !self.aliases.contains_key(&alias) && !self.modules.contains_key(&alias) {
                self.aliases.insert(alias.clone(), name.clone());
                inserted_aliases.push(alias);
            }
        }

        // 递归映射所有未加载的 DT_NEEDED 依赖（规范化为 basename，避免绝对路径穿越宿主机文件系统）
        for dep in &needed {
            let dep_base = Path::new(dep)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(dep.as_str());
            if dep_base.is_empty()
                || self.is_module_loaded(dep)
                || self.is_module_loaded(dep_base)
                || self.loading.contains(dep)
                || self.loading.contains(dep_base)
            {
                continue;
            }
            if let Some(dep_bytes) = self
                .memory_libs
                .get(dep_base)
                .or_else(|| self.memory_libs.get(dep))
                .cloned()
            {
                self.stage_module_tree(
                    uc,
                    mem,
                    dep_bytes,
                    dep_base.to_string(),
                    false,
                    staged,
                    inserted_keys,
                    inserted_aliases,
                )?;
            } else if let Some(dep_path) = self.find_in_search_paths(dep_base) {
                let dep_bytes = fs::read(&dep_path)?;
                self.stage_module_tree(
                    uc,
                    mem,
                    dep_bytes,
                    dep_base.to_string(),
                    true,
                    staged,
                    inserted_keys,
                    inserted_aliases,
                )?;
            }
        }

        // 后序记录：依赖先重定位/初始化，本模块后重定位/初始化
        // StagedModule.bytes 仅用于 Phase 2a/2b 重新 Elf::parse，存入已修补视图（合法 ELF 零拷贝移动原始 bytes）
        let parse_bytes = match prepared {
            std::borrow::Cow::Borrowed(_) => bytes,
            std::borrow::Cow::Owned(repaired) => repaired,
        };
        self.load_order.push(name.clone());
        staged.push(StagedModule {
            name,
            base_addr,
            bytes: parse_bytes,
        });
        Ok(())
    }

    /// 符号解析优先级：
    /// 1) 若非数据符号且在 `hle_overrides` 加速白名单中 -> 强制路由到内置 HLE 函数跳板
    /// 2) 本模块内部定义符号 (`local_addr`)
    /// 3) 已加载依赖模块的全局导出符号
    /// 4) 内置 libc/Bionic 全局数据符号（`environ`/`stdin`/`__sF`/`__stack_chk_guard` 等，RW 数据区）
    /// 5) 若非数据符号且有内置 HLE 函数实现 -> 路由到内置 HLE 跳板
    /// 6) 弱符号未定义 -> `0`
    /// 7) 数据符号 (`STT_OBJECT` / `STT_COMMON`) 未实现 -> 分配 RW 零内存并打 WARN（绝不填可执行跳板）
    /// 8) 其余函数/未标注符号兜底 -> 分配 `UnimplementedStub` 跳板桩
    #[allow(clippy::too_many_arguments)]
    fn resolve_symbol<B: CpuBackend + ?Sized>(
        &self,
        uc: &mut B,
        mem: &mut MemoryManager,
        trampolines: &mut TrampolineTable,
        sym_name: &str,
        local_addr: Option<u64>,
        is_weak: bool,
        sym_type: u8,
        sym_size: u64,
        reloc_type: u32,
    ) -> EmuResult<u64> {
        let is_data_sym = matches!(
            sym_type,
            goblin::elf::sym::STT_OBJECT | goblin::elf::sym::STT_COMMON
        );
        let is_func_sym = sym_type == goblin::elf::sym::STT_FUNC;

        if !is_data_sym && self.hle_overrides.contains(sym_name) {
            if let Some(builtin) = HleBuiltin::from_symbol(sym_name) {
                return trampolines.register(uc, mem, sym_name, builtin);
            }
        }

        if let Some(addr) = local_addr {
            return Ok(addr);
        }

        for mod_name in &self.load_order {
            if let Some(m) = self.modules.get(mod_name) {
                if let Some(&addr) = m.symbols.get(sym_name) {
                    return Ok(addr);
                }
            }
        }

        if !is_func_sym
            && reloc_type != R_AARCH64_JUMP_SLOT
            && TrampolineTable::is_builtin_data_symbol(sym_name)
        {
            if let Some(addr) = trampolines.resolve_builtin_data_symbol(uc, mem, sym_name)? {
                let _ = trampolines.get_data_symbol_checked(sym_name, sym_size);
                return Ok(addr);
            }
        }
        // 跨模块一致性：若先前已有模块以 STT_OBJECT 分配过该数据符号，后续 STT_NOTYPE/STT_OBJECT 非 PLT 重定位直接复用同一 RW 地址并在尺寸超出时打 WARN
        if !is_func_sym && reloc_type != R_AARCH64_JUMP_SLOT {
            if let Some(addr) = trampolines.get_data_symbol_checked(sym_name, sym_size) {
                return Ok(addr);
            }
        }

        if !is_data_sym {
            if let Some(builtin) = HleBuiltin::from_symbol(sym_name) {
                return trampolines.register(uc, mem, sym_name, builtin);
            }
        }

        if is_weak {
            return Ok(0);
        }

        if is_data_sym && reloc_type != R_AARCH64_JUMP_SLOT {
            return trampolines.alloc_unimplemented_data_symbol(uc, mem, sym_name, sym_size);
        }

        trampolines.register(
            uc,
            mem,
            sym_name,
            HleBuiltin::UnimplementedStub(sym_name.to_string()),
        )
    }

    /// 依次执行模块的 `DT_INIT` 与 `.init_array` 构造器
    pub fn run_init_array<B: CpuBackend + ?Sized>(
        uc: &mut B,
        cpu: &CpuContext,
        module: &LoadedModule,
    ) -> EmuResult<()> {
        for &init_fn in &module.init_array {
            cpu.prepare_call(uc, &[0, 0, 0])?;
            uc.run_simple(init_fn, RET_MAGIC_ADDR, 0, 0)?;
        }
        Ok(())
    }

    pub fn find_in_search_paths(&self, lib_name: &str) -> Option<PathBuf> {
        for dir in &self.search_paths {
            let candidate = dir.join(lib_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
        None
    }
}
