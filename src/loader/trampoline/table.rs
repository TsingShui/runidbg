use std::collections::HashMap;

use unicorn_engine::unicorn_const::Prot;

use crate::backend::{CpuBackend, ARM64_SVC_HLE_INSN};
use crate::error::EmuResult;
use crate::memory::{align_up, MemoryManager, PAGE_SIZE};

use super::builtin::{HleBuiltin, ARM64_RET_INSN, HLE_DATA_BASE, HLE_DATA_SIZE, TRAMPOLINE_BASE};
use super::hle_helpers::{build_bionic_ctype_table, write_bionic_file_struct};
use super::zlib::ZlibStreamState;

/// 文件型 `mmap` 映射元数据，用于 `msync` / `munmap` 将脏页写回 `VirtualFs`
#[derive(Debug, Clone)]
pub(crate) struct MmapFileBacking {
    pub path: String,
    pub offset: usize,
    pub len: usize,
    pub shared: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct StdioStream {
    pub fd: i32,
    pub eof: bool,
    pub err: bool,
    pub ungetc_buf: Option<u8>,
    pub is_popen: bool,
    pub exit_status: i32,
}

#[derive(Debug, Clone)]
pub(crate) struct DirStream {
    pub entries: Vec<(String, u8)>,
    pub cursor: usize,
    pub dirent_buf: u64,
}

#[derive(Debug, Clone)]
pub(crate) struct PropInfoEntry {
    pub name: String,
    pub value: String,
    pub name_ptr: u64,
    pub value_ptr: u64,
}

#[derive(Debug, Clone)]
pub(crate) struct AssetStream {
    pub path: String,
    pub data: Vec<u8>,
    pub pos: usize,
    pub guest_buf: Option<u64>,
}

#[derive(Debug, Clone)]
pub(crate) struct AssetDirStream {
    pub files: Vec<String>,
    pub cursor: usize,
    pub name_buf: u64,
}

/// 供 `dlopen`/`dlsym`/`dladdr`/`dl_iterate_phdr` 使用的已加载模块镜像信息
#[derive(Debug, Clone)]
pub struct DlModuleEntry {
    pub name: String,
    pub aliases: Vec<String>,
    pub base_addr: u64,
    pub image_size: u64,
    pub phdr_addr: u64,
    pub phnum: u16,
    pub symbols: HashMap<String, u64>,
}

#[derive(Debug, Clone)]
pub(crate) struct PendingDlopen {
    pub raw_path: String,
    pub ext_fd: i32,
    pub ext_offset: i64,
    pub lr: u64,
}

/// HLE 跳板表：将外部符号或热点函数映射到 `TRAMPOLINE_BASE + slot * 4`
pub struct TrampolineTable {
    pub(super) slots: Vec<HleBuiltin>,
    pub(super) name_to_addr: HashMap<String, u64>,
    /// 已分配的 HLE 数据符号：`name -> (addr, alloc_size)`（内置 libc 数据符号 + 未实现 `STT_OBJECT` RW 零内存）
    pub(super) data_symbols: HashMap<String, (u64, u64)>,
    pub(super) next_data_addr: u64,
    pub(super) data_mapped_end: u64,
    pub(super) next_pthread_key: u32,
    pub(super) sigactions: HashMap<i32, [u8; 32]>,
    pub(super) sigmask: u64,
    pub(crate) mmap_backings: HashMap<u64, MmapFileBacking>,
    pub(super) stdio_streams: HashMap<u64, StdioStream>,
    pub(super) dir_streams: HashMap<u64, DirStream>,
    pub(super) asset_streams: HashMap<u64, AssetStream>,
    pub(super) asset_dirs: HashMap<u64, AssetDirStream>,
    pub(super) zlib_streams: HashMap<u64, ZlibStreamState>,
    pub(super) prop_infos: HashMap<u64, PropInfoEntry>,
    pub(super) loaded_modules: Vec<DlModuleEntry>,
    pub(super) last_dlerror: Option<String>,
    pub(crate) pending_dlopen: Option<PendingDlopen>,
    pub(super) lcg48_state: u64,
    pub(super) unimplemented_hits: HashMap<String, u64>,
    pub errno_addr: u64,
    pub(super) initialized: bool,
    /// 最近一次 HLE 跳板产生的内存/分配追踪事件（最多 3 条，如 `realloc` = `malloc` + `memcpy` + `free`），供 `BinaryTracer` 零分配消费
    pub(super) pending_hle_events: [Option<crate::tracer::HleOpEvent>; 3],
    pub(super) pending_hle_len: usize,
    /// 是否已输出过 `rand()/srand()` 确定性桩告警（每个实例仅提示一次，避免刷屏）
    pub(super) rand_stub_warned: bool,
    /// `eglQueryString` / `glGetString` 常驻 Guest C 字符串缓存（避免重复调用泄漏堆）
    pub(super) egl_str_cache: HashMap<String, u64>,
    /// `dl_iterate_phdr` 缓存的 `(dl_phdr_info_array_ptr, count)`（模块变更或快照回滚时清空）
    pub(super) dl_phdr_cache: Option<(u64, usize)>,
    /// 最近一次 EGL 错误码（默认 `0x3000 = EGL_SUCCESS`，`eglGetError()` 读取后复位）
    pub(super) last_egl_error: u32,
    /// `strtok()` 内部保存的下一扫查位置指针
    pub(super) strtok_state_ptr: u64,
    /// 协作式多线程调度器（支持 `pthread_create`/`pthread_mutex_*`/`pthread_cond_*`/`pthread_join`）
    pub(crate) threads: crate::os::ThreadManager,
}

impl Default for TrampolineTable {
    fn default() -> Self {
        Self::new()
    }
}

/// `pthread_once` 回调执行跳板地址（位于 64KB 跳板区末尾，不占用符号槽位）
/// 指令序列：
/// ```asm
/// STP X29, X30, [SP, #-16]!   ; 0xA9BF7BFD
/// BLR X1                      ; 0xD63F0020 (调用 init_routine)
/// MOV X0, #0                  ; 0xD2800000 (返回 0)
/// LDP X29, X30, [SP], #16     ; 0xA8C17BFD
/// RET                         ; 0xD65F03C0
/// ```
pub(super) const PTHREAD_ONCE_STUB_ADDR: u64 = TRAMPOLINE_BASE + PAGE_SIZE * 16 - 0x100;
pub(super) const PROP_CALLBACK_STUB_ADDR: u64 = TRAMPOLINE_BASE + PAGE_SIZE * 16 - 0xE0;
pub(super) const DL_ITERATE_STUB_ADDR: u64 = TRAMPOLINE_BASE + PAGE_SIZE * 16 - 0xC0;

impl TrampolineTable {
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            name_to_addr: HashMap::new(),
            data_symbols: HashMap::new(),
            next_data_addr: HLE_DATA_BASE,
            data_mapped_end: HLE_DATA_BASE,
            next_pthread_key: 1,
            sigactions: HashMap::new(),
            sigmask: 0,
            mmap_backings: HashMap::new(),
            stdio_streams: HashMap::new(),
            dir_streams: HashMap::new(),
            asset_streams: HashMap::new(),
            asset_dirs: HashMap::new(),
            zlib_streams: HashMap::new(),
            prop_infos: HashMap::new(),
            loaded_modules: Vec::new(),
            last_dlerror: None,
            pending_dlopen: None,
            lcg48_state: 0x0000_1234_ABCD_330E,
            unimplemented_hits: HashMap::new(),
            errno_addr: crate::cpu::TLS_BASE + 0x100,
            initialized: false,
            pending_hle_events: [None, None, None],
            pending_hle_len: 0,
            rand_stub_warned: false,
            egl_str_cache: HashMap::new(),
            dl_phdr_cache: None,
            last_egl_error: 0x3000,
            strtok_state_ptr: 0,
            threads: crate::os::ThreadManager::new(),
        }
    }

    /// 清理所有绑定到 Guest 堆指针或瞬态设备状态的缓存（供快照回滚 / 磁带恢复 / 设备画像切换调用，防 UAF）
    pub(crate) fn clear_transient_caches(&mut self) {
        self.egl_str_cache.clear();
        self.dl_phdr_cache = None;
        self.last_egl_error = 0x3000;
        self.pending_dlopen = None;
    }

    /// 捕获与 Guest 堆地址强绑定的 HLE 运行时句柄/状态快照（供 `EmuSnapshot` 恢复，避免回滚后出现悬空 Guest 堆指针）
    pub(crate) fn capture_snapshot(&self) -> TrampolineSnapshot {
        TrampolineSnapshot {
            next_pthread_key: self.next_pthread_key,
            sigactions: self.sigactions.clone(),
            sigmask: self.sigmask,
            mmap_backings: self.mmap_backings.clone(),
            stdio_streams: self.stdio_streams.clone(),
            dir_streams: self.dir_streams.clone(),
            asset_streams: self.asset_streams.clone(),
            asset_dirs: self.asset_dirs.clone(),
            prop_infos: self.prop_infos.clone(),
            last_dlerror: self.last_dlerror.clone(),
            lcg48_state: self.lcg48_state,
            data_symbols: self.data_symbols.clone(),
            next_data_addr: self.next_data_addr,
            strtok_state_ptr: self.strtok_state_ptr,
            threads: self.threads.clone(),
        }
    }

    /// 恢复 HLE 运行时句柄/状态快照，并清理不可克隆的宿主机流与瞬态 Guest 指针缓存
    pub(crate) fn restore_snapshot(&mut self, snap: &TrampolineSnapshot) {
        self.next_pthread_key = snap.next_pthread_key;
        self.sigactions = snap.sigactions.clone();
        self.sigmask = snap.sigmask;
        self.mmap_backings = snap.mmap_backings.clone();
        self.stdio_streams = snap.stdio_streams.clone();
        self.dir_streams = snap.dir_streams.clone();
        self.asset_streams = snap.asset_streams.clone();
        self.asset_dirs = snap.asset_dirs.clone();
        self.prop_infos = snap.prop_infos.clone();
        self.zlib_streams.clear();
        self.last_dlerror = snap.last_dlerror.clone();
        self.lcg48_state = snap.lcg48_state;
        self.data_symbols = snap.data_symbols.clone();
        self.next_data_addr = snap.next_data_addr;
        self.strtok_state_ptr = snap.strtok_state_ptr;
        self.threads = snap.threads.clone();
        self.threads.in_scheduler_loop = false;
        self.threads.pending_yield = None;
        if let Some(t) = self.threads.thread(self.threads.current_tid) {
            self.errno_addr = t.errno_addr;
        }
        self.clear_transient_caches();
    }

    pub(crate) fn clear_zlib_streams(&mut self) {
        self.zlib_streams.clear();
    }

    #[inline]
    pub(crate) fn push_hle_event(&mut self, ev: crate::tracer::HleOpEvent) {
        if self.pending_hle_len < self.pending_hle_events.len() {
            self.pending_hle_events[self.pending_hle_len] = Some(ev);
            self.pending_hle_len += 1;
        }
    }

    #[inline]
    pub(crate) fn drain_hle_events(&mut self) -> ([Option<crate::tracer::HleOpEvent>; 3], usize) {
        let out = self.pending_hle_events;
        let len = self.pending_hle_len;
        self.pending_hle_events = [None, None, None];
        self.pending_hle_len = 0;
        (out, len)
    }

    /// 同步已加载 ELF 模块元数据（供 `dlopen`/`dlsym`/`dladdr`/`dl_iterate_phdr` 查询）
    pub fn register_loaded_module(&mut self, entry: DlModuleEntry) {
        if let Some(existing) = self
            .loaded_modules
            .iter_mut()
            .find(|m| m.base_addr == entry.base_addr || m.name == entry.name)
        {
            *existing = entry;
        } else {
            self.loaded_modules.push(entry);
        }
        self.dl_phdr_cache = None;
    }

    pub fn module_index_by_name(&self, name: &str) -> Option<usize> {
        self.loaded_modules
            .iter()
            .position(|m| m.name == name || m.aliases.iter().any(|a| a == name))
    }

    pub fn add_module_alias(&mut self, idx: usize, alias: String) {
        if let Some(m) = self.loaded_modules.get_mut(idx) {
            if !alias.is_empty() && m.name != alias && !m.aliases.contains(&alias) {
                m.aliases.push(alias);
            }
        }
    }

    pub fn set_last_dlerror(&mut self, msg: Option<String>) {
        self.last_dlerror = msg;
    }

    /// 推进标准 POSIX 48-bit LCG (`X_{n+1} = (0x5DEECE66D * X_n + 0xB) mod 2^48`)
    pub(super) fn next_lcg48(&mut self) -> u64 {
        self.lcg48_state = self
            .lcg48_state
            .wrapping_mul(0x5DEE_CE66D)
            .wrapping_add(0xB)
            & 0xFFFF_FFFF_FFFF;
        self.lcg48_state
    }

    /// 按符号名获取或预注册导入跳板地址（支持在 `emu.load` 之前或之后挂符号级 Hook）
    pub fn resolve_or_register_import<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
        name: &str,
    ) -> EmuResult<u64> {
        if let Some(&addr) = self.name_to_addr.get(name) {
            return Ok(addr);
        }
        let action = HleBuiltin::from_symbol(name)
            .unwrap_or_else(|| HleBuiltin::UnimplementedStub(name.to_string()));
        self.register(uc, mem, name, action)
    }

    /// 映射跳板区内存（初始映射 64KB，按需使用）
    pub fn init<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
    ) -> EmuResult<()> {
        if self.initialized {
            return Ok(());
        }
        mem.map_labeled(
            uc,
            TRAMPOLINE_BASE,
            PAGE_SIZE * 16,
            Prot::READ | Prot::EXEC,
            "[emu:hle_trampoline]",
            0,
        )?;
        let stub_insns: [u32; 5] = [
            0xA9BF_7BFD, // stp x29, x30, [sp, #-16]!
            0xD63F_0020, // blr x1
            0xD280_0000, // mov x0, #0
            0xA8C1_7BFD, // ldp x29, x30, [sp], #16
            ARM64_RET_INSN,
        ];
        for (i, insn) in stub_insns.iter().enumerate() {
            mem.write_u32(uc, PTHREAD_ONCE_STUB_ADDR + (i as u64) * 4, *insn)?;
        }
        // __system_property_read_callback 跳板：调用 x9(x0=cookie, x1=name, x2=value, x3=serial)
        let prop_cb_insns: [u32; 4] = [
            0xA9BF_7BFD, // stp x29, x30, [sp, #-16]!
            0xD63F_0120, // blr x9
            0xA8C1_7BFD, // ldp x29, x30, [sp], #16
            ARM64_RET_INSN,
        ];
        for (i, insn) in prop_cb_insns.iter().enumerate() {
            mem.write_u32(uc, PROP_CALLBACK_STUB_ADDR + (i as u64) * 4, *insn)?;
        }
        // dl_iterate_phdr 回调循环跳板：x0=cb, x1=data, x2=info_array, x3=count (stride=64)
        let dl_iter_insns: [u32; 21] = [
            0xA9BD_7BFD, // [0]  stp x29, x30, [sp, #-48]!
            0xA901_53F3, // [1]  stp x19, x20, [sp, #16]
            0xA902_5BF5, // [2]  stp x21, x22, [sp, #32]
            0xAA00_03F3, // [3]  mov x19, x0 (cb)
            0xAA01_03F4, // [4]  mov x20, x1 (data)
            0xAA02_03F5, // [5]  mov x21, x2 (info ptr)
            0xAA03_03F6, // [6]  mov x22, x3 (count)
            0xD280_0000, // [7]  mov x0, #0
            0xB400_0136, // [8]  cbz x22, [17] (done)
            0xAA15_03E0, // [9]  mov x0, x21
            0xD280_0801, // [10] mov x1, #64
            0xAA14_03E2, // [11] mov x2, x20
            0xD63F_0260, // [12] blr x19
            0x3500_0080, // [13] cbnz w0, [17] (done; callback returns 32-bit int)
            0x9101_02B5, // [14] add x21, x21, #64
            0xD100_06D6, // [15] sub x22, x22, #1
            0x17FF_FFF8, // [16] b [8] (loop)
            0xA942_5BF5, // [17] ldp x21, x22, [sp, #32]
            0xA941_53F3, // [18] ldp x19, x20, [sp, #16]
            0xA8C3_7BFD, // [19] ldp x29, x30, [sp], #48
            ARM64_RET_INSN,
        ];
        for (i, insn) in dl_iter_insns.iter().enumerate() {
            mem.write_u32(uc, DL_ITERATE_STUB_ADDR + (i as u64) * 4, *insn)?;
        }
        self.init_builtin_data_symbols(uc, mem)?;
        self.initialized = true;
        self.strtok_state_ptr = 0;
        self.threads.reset_for_tape_restore();
        Ok(())
    }

    /// 判断符号名是否属于内置 libc/Bionic 全局数据符号（即使 `.dynsym` 为 `STT_NOTYPE` 也不得落入可执行跳板）
    pub fn is_builtin_data_symbol(name: &str) -> bool {
        matches!(
            name,
            "environ"
                | "__environ"
                | "_environ"
                | "__sF"
                | "stdin"
                | "stdout"
                | "stderr"
                | "__stack_chk_guard"
                | "optind"
                | "opterr"
                | "optopt"
                | "optarg"
                | "optreset"
                | "tzname"
                | "timezone"
                | "daylight"
                | "__progname"
                | "program_invocation_name"
                | "program_invocation_short_name"
                | "_ctype_"
        )
    }

    /// 在 `HLE_DATA_BASE` 可读可写区按对齐分配一段清零内存（按页增量映射，避免与 RX 跳板区混用）
    fn alloc_hle_data<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
        size: u64,
        align: u64,
    ) -> EmuResult<u64> {
        let eff_align = align.max(8);
        let addr = align_up(self.next_data_addr, eff_align);
        let alloc_len = align_up(size.max(8), 8);
        let end = addr
            .checked_add(alloc_len)
            .ok_or_else(|| crate::error::EmuError::Backend("HLE 数据区地址溢出".into()))?;
        let limit = HLE_DATA_BASE + HLE_DATA_SIZE;
        if end > limit {
            return Err(crate::error::EmuError::Backend(format!(
                "HLE 数据区容量不足: need {end:#x} > limit {limit:#x}"
            )));
        }
        let prev_mapped_end = self.data_mapped_end;
        if end > self.data_mapped_end {
            let map_start = self.data_mapped_end;
            let min_chunk = if map_start == HLE_DATA_BASE {
                PAGE_SIZE * 4
            } else {
                PAGE_SIZE
            };
            let map_end = align_up(end.max(map_start + min_chunk), PAGE_SIZE).min(limit);
            let map_size = map_end - map_start;
            mem.map_labeled(
                uc,
                map_start,
                map_size,
                Prot::READ | Prot::WRITE,
                "[emu:hle_data]",
                0,
            )?;
            self.data_mapped_end = map_end;
        }
        // 若复用了已映射页（如 EmuSnapshot 回滚后重用尾部区域），显式清零新切分字节以确保零初始化语义
        if addr < prev_mapped_end {
            let zero_len = (end.min(prev_mapped_end) - addr) as usize;
            if zero_len > 0 {
                let zeros = vec![0u8; zero_len];
                uc.mem_write(addr, &zeros)?;
            }
        }
        self.next_data_addr = end;
        Ok(addr)
    }

    /// 写入 NUL 结尾的常量 C 字符串到 HLE 数据区并返回其地址
    fn alloc_hle_cstr<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
        s: &str,
    ) -> EmuResult<u64> {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        let addr = self.alloc_hle_data(uc, mem, bytes.len() as u64, 8)?;
        uc.mem_write(addr, &bytes)?;
        Ok(addr)
    }

    /// 预初始化常用 libc / Bionic 全局数据符号（`environ` / `__sF` / `stdin`/`stdout`/`stderr` / `__stack_chk_guard` / `getopt` / `tzname` / `__progname` / `_ctype_`）
    /// 按符号及别名逐项幂等补齐：复用同组任一已有符号地址，绝不覆盖既有槽位，兼容旧版 `.rtape` 增量补初始化。
    fn init_builtin_data_symbols<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
    ) -> EmuResult<()> {
        // 1. environ / __environ / _environ (`char **environ`)：复用同组任一已有别名，缺失别名增量补齐
        const ENV_ALIASES: [&str; 3] = ["environ", "__environ", "_environ"];
        let environ_entry = if let Some(existing) = ENV_ALIASES
            .iter()
            .find_map(|&alias| self.data_symbols.get(alias).copied())
        {
            existing
        } else {
            const DEFAULT_ANDROID_ENV: &[&str] = &[
                "ANDROID_ROOT=/system",
                "ANDROID_DATA=/data",
                "ANDROID_ART_ROOT=/apex/com.android.art",
                "ANDROID_I18N_ROOT=/apex/com.android.i18n",
                "ANDROID_TZDATA_ROOT=/apex/com.android.tzdata",
                "ANDROID_STORAGE=/storage",
                "EXTERNAL_STORAGE=/sdcard",
                "PATH=/product/bin:/apex/com.android.runtime/bin:/apex/com.android.art/bin:/system_ext/bin:/system/bin:/system/xbin:/odm/bin:/vendor/bin:/vendor/xbin",
            ];
            let mut env_ptrs = Vec::with_capacity(DEFAULT_ANDROID_ENV.len() + 1);
            for &entry in DEFAULT_ANDROID_ENV {
                env_ptrs.push(self.alloc_hle_cstr(uc, mem, entry)?);
            }
            env_ptrs.push(0u64);
            let env_array_addr = self.alloc_hle_data(uc, mem, (env_ptrs.len() as u64) * 8, 16)?;
            for (i, ptr) in env_ptrs.iter().enumerate() {
                mem.write_u64(uc, env_array_addr + (i as u64) * 8, *ptr)?;
            }
            let environ_var_addr = self.alloc_hle_data(uc, mem, 8, 16)?;
            mem.write_u64(uc, environ_var_addr, env_array_addr)?;
            (environ_var_addr, 8)
        };
        for alias in ENV_ALIASES {
            self.data_symbols
                .entry(alias.to_string())
                .or_insert(environ_entry);
        }

        // 2. __sF (`FILE __sF[3]`) 与 `stdin` / `stdout` / `stderr` (`FILE *`)：基表与各标准流指针各自独立幂等补齐
        const BIONIC_FILE_SIZE: u64 = 152;
        let sf_base = if let Some(&(existing_sf, _)) = self.data_symbols.get("__sF") {
            existing_sf
        } else {
            let sf_base = self.alloc_hle_data(uc, mem, BIONIC_FILE_SIZE * 3, 16)?;
            for fd in 0..3i32 {
                let fp = sf_base + (fd as u64) * BIONIC_FILE_SIZE;
                write_bionic_file_struct(uc, fp, fd);
                self.stdio_streams.entry(fp).or_insert(StdioStream {
                    fd,
                    eof: false,
                    err: false,
                    ungetc_buf: None,
                    is_popen: false,
                    exit_status: 0,
                });
            }
            self.data_symbols
                .insert("__sF".to_string(), (sf_base, BIONIC_FILE_SIZE * 3));
            sf_base
        };
        for (i, name) in ["stdin", "stdout", "stderr"].iter().enumerate() {
            if !self.data_symbols.contains_key(*name) {
                let var_addr = self.alloc_hle_data(uc, mem, 8, 16)?;
                mem.write_u64(uc, var_addr, sf_base + (i as u64) * BIONIC_FILE_SIZE)?;
                self.data_symbols.insert((*name).to_string(), (var_addr, 8));
            }
        }

        // 3. __stack_chk_guard（与 TLS_SLOT_STACK_GUARD 保持一致）
        if !self.data_symbols.contains_key("__stack_chk_guard") {
            let guard_addr = self.alloc_hle_data(uc, mem, 8, 16)?;
            mem.write_u64(uc, guard_addr, crate::cpu::DEFAULT_STACK_GUARD)?;
            self.data_symbols
                .insert("__stack_chk_guard".to_string(), (guard_addr, 8));
        }

        // 4. getopt / 时区 / __progname 等高频 libc 数据符号
        for name in ["optind", "opterr"] {
            if !self.data_symbols.contains_key(name) {
                let addr = self.alloc_hle_data(uc, mem, 8, 8)?;
                mem.write_u32(uc, addr, 1)?;
                self.data_symbols.insert(name.to_string(), (addr, 8));
            }
        }
        for name in ["optopt", "optarg", "optreset", "timezone", "daylight"] {
            if !self.data_symbols.contains_key(name) {
                let addr = self.alloc_hle_data(uc, mem, 8, 8)?;
                self.data_symbols.insert(name.to_string(), (addr, 8));
            }
        }
        if !self.data_symbols.contains_key("tzname") {
            let utc_str = self.alloc_hle_cstr(uc, mem, "UTC")?;
            let tzname_addr = self.alloc_hle_data(uc, mem, 16, 16)?;
            mem.write_u64(uc, tzname_addr, utc_str)?;
            mem.write_u64(uc, tzname_addr + 8, utc_str)?;
            self.data_symbols
                .insert("tzname".to_string(), (tzname_addr, 16));
        }

        const PROGNAME_ALIASES: [&str; 3] = [
            "__progname",
            "program_invocation_name",
            "program_invocation_short_name",
        ];
        let prog_entry = if let Some(existing) = PROGNAME_ALIASES
            .iter()
            .find_map(|&alias| self.data_symbols.get(alias).copied())
        {
            existing
        } else {
            let prog_str = self.alloc_hle_cstr(uc, mem, "app_process64")?;
            let prog_var = self.alloc_hle_data(uc, mem, 8, 16)?;
            mem.write_u64(uc, prog_var, prog_str)?;
            (prog_var, 8)
        };
        for alias in PROGNAME_ALIASES {
            self.data_symbols
                .entry(alias.to_string())
                .or_insert(prog_entry);
        }

        // 5. Android Bionic `_ctype_` (`extern const char* _ctype_`)：
        // GOT 存 `&_ctype_`（8B 全局指针），解引用一次得到 257B 分类表基址（下标 0 对应 EOF=-1，下标 1+c 对应 ASCII c）
        if !self.data_symbols.contains_key("_ctype_") {
            let ctype_table = build_bionic_ctype_table();
            let ctype_table_addr = self.alloc_hle_data(uc, mem, ctype_table.len() as u64, 16)?;
            uc.mem_write(ctype_table_addr, &ctype_table)?;
            let ctype_var_addr = self.alloc_hle_data(uc, mem, 8, 16)?;
            mem.write_u64(uc, ctype_var_addr, ctype_table_addr)?;
            self.data_symbols
                .insert("_ctype_".to_string(), (ctype_var_addr, 8));
        }
        Ok(())
    }

    /// 解析内置 libc 数据符号（仅处理内置数据符号；必要时自动初始化或按旧 `.rtape` 延迟补齐缺失项）
    pub fn resolve_builtin_data_symbol<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
        name: &str,
    ) -> EmuResult<Option<u64>> {
        if !Self::is_builtin_data_symbol(name) {
            return Ok(None);
        }
        if !self.initialized {
            self.init(uc, mem)?;
        } else if self.data_mapped_end == HLE_DATA_BASE || !self.data_symbols.contains_key(name) {
            self.init_builtin_data_symbols(uc, mem)?;
        }
        Ok(self.data_symbols.get(name).map(|&(addr, _)| addr))
    }

    /// 通用 `STT_OBJECT` 兜底：为未实现的外部数据符号分配一段可读可写零内存并打 WARN，绝不填入可执行跳板地址
    pub fn alloc_unimplemented_data_symbol<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
        name: &str,
        sym_size: u64,
    ) -> EmuResult<u64> {
        if !self.initialized {
            self.init(uc, mem)?;
        } else if self.data_mapped_end == HLE_DATA_BASE {
            self.init_builtin_data_symbols(uc, mem)?;
        }
        if let Some(&(addr, alloc_size)) = self.data_symbols.get(name) {
            if sym_size > alloc_size {
                tracing::warn!(
                    target: "runidbg::linker",
                    symbol = name,
                    requested_size = sym_size,
                    allocated_size = alloc_size,
                    addr = format_args!("{addr:#x}"),
                    "跨模块复用同名未实现数据符号 (STT_OBJECT)，新请求尺寸大于已分配槽位"
                );
            }
            return Ok(addr);
        }
        let alloc_size = sym_size.clamp(64, 64 * 1024);
        let addr = self.alloc_hle_data(uc, mem, alloc_size, 16)?;
        tracing::warn!(
            target: "runidbg::linker",
            symbol = name,
            sym_size,
            alloc_size,
            addr = format_args!("{addr:#x}"),
            "未实现的数据符号 (STT_OBJECT)，已分配 RW 零内存替代可执行 HLE 跳板"
        );
        self.data_symbols
            .insert(name.to_string(), (addr, alloc_size));
        Ok(addr)
    }

    /// 查询已分配的 HLE 数据符号地址（供 `dlsym` / 跨模块 `STT_NOTYPE` 共享调用）
    pub fn get_data_symbol(&self, name: &str) -> Option<u64> {
        self.data_symbols.get(name).map(|&(addr, _)| addr)
    }

    /// 查询已分配的 HLE 数据符号地址并在新请求尺寸超出已分配槽位时发出 WARN
    pub fn get_data_symbol_checked(&self, name: &str, requested_size: u64) -> Option<u64> {
        let &(addr, alloc_size) = self.data_symbols.get(name)?;
        if requested_size > alloc_size {
            tracing::warn!(
                target: "runidbg::linker",
                symbol = name,
                requested_size,
                allocated_size = alloc_size,
                addr = format_args!("{addr:#x}"),
                "跨模块复用同名数据符号 (STT_OBJECT/STT_NOTYPE)，新请求尺寸大于已分配槽位"
            );
        }
        Some(addr)
    }

    /// 注册一个符号到跳板槽位，并写入 `RET`（Unicorn）或 `SVC #0x1001`（非 Unicorn）
    pub fn register<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
        name: &str,
        action: HleBuiltin,
    ) -> EmuResult<u64> {
        if !self.initialized {
            self.init(uc, mem)?;
        }
        if let Some(&addr) = self.name_to_addr.get(name) {
            return Ok(addr);
        }

        let slot_idx = self.slots.len() as u64;
        let addr = TRAMPOLINE_BASE + slot_idx * 4;
        let slot_insn = if uc.uses_svc_trampolines() {
            ARM64_SVC_HLE_INSN
        } else {
            ARM64_RET_INSN
        };
        mem.write_u32(uc, addr, slot_insn)?;
        self.slots.push(action);
        self.name_to_addr.insert(name.to_string(), addr);
        Ok(addr)
    }

    /// O(1) 按 PC 地址查找跳板动作
    #[inline]
    pub fn lookup(&self, pc: u64) -> Option<HleBuiltin> {
        if pc < TRAMPOLINE_BASE || !(pc - TRAMPOLINE_BASE).is_multiple_of(4) {
            return None;
        }
        let idx = ((pc - TRAMPOLINE_BASE) / 4) as usize;
        self.slots.get(idx).cloned()
    }

    pub fn get_addr(&self, name: &str) -> Option<u64> {
        self.name_to_addr.get(name).copied()
    }

    pub(crate) fn export_tape_state(&self) -> TrampolineTapeState {
        let mut slot_names = vec![String::new(); self.slots.len()];
        for (name, &addr) in &self.name_to_addr {
            if addr >= TRAMPOLINE_BASE && (addr - TRAMPOLINE_BASE).is_multiple_of(4) {
                let idx = ((addr - TRAMPOLINE_BASE) / 4) as usize;
                if idx < slot_names.len() {
                    slot_names[idx] = name.clone();
                }
            }
        }
        TrampolineTapeState {
            slot_names,
            next_pthread_key: self.next_pthread_key,
            sigactions: self.sigactions.iter().map(|(&k, &v)| (k, v)).collect(),
            sigmask: self.sigmask,
            mmap_backings: self
                .mmap_backings
                .iter()
                .map(|(&k, v)| (k, v.clone()))
                .collect(),
            stdio_streams: self
                .stdio_streams
                .iter()
                .map(|(&k, v)| (k, v.clone()))
                .collect(),
            dir_streams: self
                .dir_streams
                .iter()
                .map(|(&k, v)| (k, v.clone()))
                .collect(),
            asset_streams: self
                .asset_streams
                .iter()
                .map(|(&k, v)| (k, v.clone()))
                .collect(),
            asset_dirs: self
                .asset_dirs
                .iter()
                .map(|(&k, v)| (k, v.clone()))
                .collect(),
            prop_infos: self
                .prop_infos
                .iter()
                .map(|(&k, v)| (k, v.clone()))
                .collect(),
            last_dlerror: self.last_dlerror.clone(),
            loaded_modules: self.loaded_modules.clone(),
            lcg48_state: self.lcg48_state,
            errno_addr: self.errno_addr,
            hle_data: (self.data_mapped_end > HLE_DATA_BASE).then(|| HleDataTapeState {
                data_symbols: self
                    .data_symbols
                    .iter()
                    .map(|(k, &(a, sz))| (k.clone(), a, sz))
                    .collect(),
                next_data_addr: self.next_data_addr,
                data_mapped_end: self.data_mapped_end,
            }),
            threads: self.threads.export_tape_state(),
        }
    }

    /// 从 `.rtape` 恢复 HLE 跳板表元数据，并按目标后端重写全部 HLE 槽位指令（`RET` 或 `SVC #0x1001`）
    pub(crate) fn restore_tape_state_and_rewrite<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &MemoryManager,
        state: TrampolineTapeState,
    ) -> EmuResult<()> {
        if (state.slot_names.len() as u64).saturating_mul(4)
            > (PTHREAD_ONCE_STUB_ADDR - TRAMPOLINE_BASE)
        {
            return Err(crate::error::EmuError::Backend(format!(
                "磁带 HLE 跳板槽位数量超界（不得覆盖内置回调桩区）: {}",
                state.slot_names.len()
            )));
        }
        let slot_insn = if uc.uses_svc_trampolines() {
            ARM64_SVC_HLE_INSN
        } else {
            ARM64_RET_INSN
        };
        self.slots.clear();
        self.name_to_addr.clear();
        self.clear_transient_caches();
        for (idx, name) in state.slot_names.into_iter().enumerate() {
            let addr = TRAMPOLINE_BASE + (idx as u64) * 4;
            let action = HleBuiltin::from_symbol(&name)
                .unwrap_or_else(|| HleBuiltin::UnimplementedStub(name.clone()));
            self.slots.push(action);
            if !name.is_empty() {
                self.name_to_addr.insert(name, addr);
            }
            mem.write_u32(uc, addr, slot_insn)?;
        }
        self.next_pthread_key = state.next_pthread_key;
        self.sigactions = state.sigactions.into_iter().collect();
        self.sigmask = state.sigmask;
        self.mmap_backings = state.mmap_backings.into_iter().collect();
        self.stdio_streams = state.stdio_streams.into_iter().collect();
        self.dir_streams = state.dir_streams.into_iter().collect();
        self.asset_streams = state.asset_streams.into_iter().collect();
        self.asset_dirs = state.asset_dirs.into_iter().collect();
        self.prop_infos = state.prop_infos.into_iter().collect();
        self.zlib_streams.clear();
        self.unimplemented_hits.clear();
        self.last_dlerror = state.last_dlerror;
        self.loaded_modules = state.loaded_modules;
        self.lcg48_state = state.lcg48_state;
        self.errno_addr = state.errno_addr;
        if let Some(hd) = state.hle_data {
            let mapped = mem.mapped_pages();
            let mut page = HLE_DATA_BASE;
            while page < hd.data_mapped_end {
                if !mapped.contains(&page) {
                    return Err(crate::error::EmuError::Backend(format!(
                        "磁带 HLE 数据区页 0x{page:x} 缺失（data_mapped_end=0x{:x}）",
                        hd.data_mapped_end
                    )));
                }
                page += PAGE_SIZE;
            }
            self.data_symbols = hd
                .data_symbols
                .into_iter()
                .map(|(k, a, sz)| (k, (a, sz)))
                .collect();
            self.next_data_addr = hd.next_data_addr;
            self.data_mapped_end = hd.data_mapped_end;
        } else {
            self.data_symbols.clear();
            self.next_data_addr = HLE_DATA_BASE;
            self.data_mapped_end = HLE_DATA_BASE;
        }
        self.initialized = true;
        self.strtok_state_ptr = 0;
        self.threads.restore_tape_state(state.threads);
        if let Some(t) = self.threads.thread(self.threads.current_tid) {
            self.errno_addr = t.errno_addr;
        }
        Ok(())
    }
}

/// HLE 跳板表内存快照（供 `EmuSnapshot` 轻量回滚，保护 Guest 堆地址关联表不发生 UAF/错位）
#[derive(Debug, Clone)]
pub(crate) struct TrampolineSnapshot {
    next_pthread_key: u32,
    sigactions: HashMap<i32, [u8; 32]>,
    sigmask: u64,
    mmap_backings: HashMap<u64, MmapFileBacking>,
    stdio_streams: HashMap<u64, StdioStream>,
    dir_streams: HashMap<u64, DirStream>,
    asset_streams: HashMap<u64, AssetStream>,
    asset_dirs: HashMap<u64, AssetDirStream>,
    prop_infos: HashMap<u64, PropInfoEntry>,
    last_dlerror: Option<String>,
    lcg48_state: u64,
    data_symbols: HashMap<String, (u64, u64)>,
    next_data_addr: u64,
    strtok_state_ptr: u64,
    threads: crate::os::ThreadManager,
}

/// HLE 数据符号区可序列化状态（供 `.rtape` 持久化）
#[derive(Debug, Clone)]
pub(crate) struct HleDataTapeState {
    pub data_symbols: Vec<(String, u64, u64)>,
    pub next_data_addr: u64,
    pub data_mapped_end: u64,
}

/// HLE 跳板表可序列化状态（供 `.rtape` 磁带持久化与跨后端重写）
#[derive(Debug, Clone)]
pub(crate) struct TrampolineTapeState {
    pub slot_names: Vec<String>,
    pub next_pthread_key: u32,
    pub sigactions: Vec<(i32, [u8; 32])>,
    pub sigmask: u64,
    pub mmap_backings: Vec<(u64, MmapFileBacking)>,
    pub stdio_streams: Vec<(u64, StdioStream)>,
    pub dir_streams: Vec<(u64, DirStream)>,
    pub asset_streams: Vec<(u64, AssetStream)>,
    pub asset_dirs: Vec<(u64, AssetDirStream)>,
    pub prop_infos: Vec<(u64, PropInfoEntry)>,
    pub last_dlerror: Option<String>,
    pub loaded_modules: Vec<DlModuleEntry>,
    pub lcg48_state: u64,
    pub errno_addr: u64,
    pub hle_data: Option<HleDataTapeState>,
    pub threads: crate::os::task::ThreadManagerTapeState,
}
