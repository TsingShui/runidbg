use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use crate::error::{EmuError, EmuResult};
use crate::tracer::analysis::{write_modules_sidecar, TraceModuleInfo};
use crate::tracer::engine::{BinaryTracer, SharedCodeCacheHandle, TraceSwitch};
use crate::tracer::reader::TraceReader;
use crate::tracer::record::{TraceFilter, TraceLevel};

/// 目录落盘模式下每线程默认预映射的主索引记录数（1M 条 = 32 MiB 稀疏映射，落盘 finalize 时按实际写入字节精确截断）
pub const DEFAULT_THREAD_MMAP_RECORDS: usize = 1_048_576;

/// 每线程独立 Trace 存储模式
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ThreadTraceMode {
    /// 纯内存模式：为每个运行到的线程独立预分配固定容量的内存缓冲
    InMemory { max_records_per_thread: usize },
    /// 目录落盘模式：为每个运行到的线程独立写出 `tid_<tid>.idx`（非 `Fast` 级别同时写出 `tid_<tid>.ext`），
    /// 并在 flush/detach 时写出清单文件 `threads.json`（单线程上限使用 `DEFAULT_THREAD_MMAP_RECORDS`）
    Directory { dir: PathBuf },
    /// 目录落盘模式（显式指定单线程主索引最大记录数，扩展流容量自动取其 2 倍；传 0 时回退默认值）
    DirectoryWithCapacity {
        dir: PathBuf,
        max_records_per_thread: usize,
    },
}

impl ThreadTraceMode {
    pub fn in_memory(max_records_per_thread: usize) -> Self {
        Self::InMemory {
            max_records_per_thread,
        }
    }

    pub fn directory(dir: impl Into<PathBuf>) -> Self {
        Self::Directory { dir: dir.into() }
    }

    pub fn directory_with_capacity(dir: impl Into<PathBuf>, max_records_per_thread: usize) -> Self {
        Self::DirectoryWithCapacity {
            dir: dir.into(),
            max_records_per_thread,
        }
    }

    pub fn dir(&self) -> Option<&Path> {
        match self {
            Self::InMemory { .. } => None,
            Self::Directory { dir } | Self::DirectoryWithCapacity { dir, .. } => {
                Some(dir.as_path())
            }
        }
    }

    pub fn max_records_per_thread(&self) -> usize {
        match self {
            Self::InMemory {
                max_records_per_thread,
            } => *max_records_per_thread,
            Self::Directory { .. } => DEFAULT_THREAD_MMAP_RECORDS,
            Self::DirectoryWithCapacity {
                max_records_per_thread,
                ..
            } => {
                if *max_records_per_thread == 0 {
                    DEFAULT_THREAD_MMAP_RECORDS
                } else {
                    *max_records_per_thread
                }
            }
        }
    }
}

/// 单个线程 Trace 流汇总信息（用于 `flush_per_thread_tracers` 返回与 `threads.json` 清单）
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThreadTraceSummary {
    pub tid: u64,
    pub idx_path: Option<PathBuf>,
    pub ext_path: Option<PathBuf>,
    pub total_insns: u64,
    pub recorded_insns: u64,
    pub dropped_insns: u64,
    pub ext_records: u64,
    pub dropped_ext: u64,
}

/// 每线程独立 `BinaryTracer` 池
///
/// 热路径设计原则：
/// - 当前活跃线程 (`active_tid`) 的 `BinaryTracer` 直接驻留在 `EmuState.tracer` 中，
///   Unicorn Code / Block / Mem / HLE Hook 零间接、零分支直写 `&mut state.tracer`；
/// - 其余挂起/已退出线程的 `BinaryTracer` 保存在本池的 `inactive` 表中，完整保留各自的
///   `prev_regs[32]`、`initialized`、统计与输出缓冲；
/// - 上下文切换时仅做 O(1) 的 `std::mem::replace` 指针/结构交换。
pub struct ThreadTracePool {
    mode: ThreadTraceMode,
    level: TraceLevel,
    filter: TraceFilter,
    switch: TraceSwitch,
    modules: Vec<TraceModuleInfo>,
    hook_ranges: Vec<(u64, u64)>,
    record_entry_regs: bool,
    trace_simd: bool,
    shared_code_cache: SharedCodeCacheHandle,
    active_tid: u64,
    detached: bool,
    inactive: BTreeMap<u64, BinaryTracer>,
}

impl ThreadTracePool {
    /// 创建每线程 Trace 池并构建初始线程 (`initial_tid`) 的首个 `BinaryTracer`
    pub(crate) fn new(
        mode: ThreadTraceMode,
        level: TraceLevel,
        filter: TraceFilter,
        switch: TraceSwitch,
        modules: Vec<TraceModuleInfo>,
        initial_tid: u64,
    ) -> EmuResult<(Self, BinaryTracer)> {
        if let Some(dir) = mode.dir() {
            std::fs::create_dir_all(dir)?;
        }
        let pool = Self {
            mode,
            level,
            filter,
            switch,
            modules,
            hook_ranges: Vec::new(),
            record_entry_regs: false,
            trace_simd: false,
            shared_code_cache: SharedCodeCacheHandle::new(),
            active_tid: initial_tid,
            detached: false,
            inactive: BTreeMap::new(),
        };
        let initial_tracer = pool.create_tracer_for_tid(initial_tid)?;
        Ok((pool, initial_tracer))
    }

    #[inline]
    pub fn active_tid(&self) -> u64 {
        self.active_tid
    }

    #[inline]
    pub fn is_detached(&self) -> bool {
        self.detached
    }

    #[inline]
    pub fn mode(&self) -> &ThreadTraceMode {
        &self.mode
    }

    #[inline]
    pub fn level(&self) -> TraceLevel {
        self.level
    }

    /// 启用或关闭池内全部线程的 NEON/SIMD (`Q0..=Q31`) 与 `NZCV` 追踪
    pub fn set_trace_simd(&mut self, active_tracer: &mut BinaryTracer, enable: bool) {
        self.trace_simd = enable;
        active_tracer.set_trace_simd(enable);
        for tracer in self.inactive.values_mut() {
            tracer.set_trace_simd(enable);
        }
    }

    /// 查询当前池是否启用 NEON/SIMD (`Q0..=Q31`) 与 `NZCV` 追踪
    #[inline]
    pub fn trace_simd(&self) -> bool {
        self.trace_simd
    }

    /// 返回目录模式下 `threads.json` 清单路径（内存模式返回 `None`）
    pub fn manifest_path(&self) -> Option<PathBuf> {
        self.mode.dir().map(|d| d.join("threads.json"))
    }

    /// 返回指定线程在目录模式下的 `(idx_path, ext_path)`（内存模式返回 `(None, None)`）
    pub fn thread_paths(&self, tid: u64) -> (Option<PathBuf>, Option<PathBuf>) {
        let Some(dir) = self.mode.dir() else {
            return (None, None);
        };
        let idx = dir.join(format!("tid_{tid}.idx"));
        let ext = (self.level != TraceLevel::Fast).then(|| dir.join(format!("tid_{tid}.ext")));
        (Some(idx), ext)
    }

    /// 返回当前池中所有已追踪线程 TID（含当前活跃线程，按升序去重排列）
    pub fn tids(&self) -> Vec<u64> {
        let mut out: Vec<u64> = Vec::with_capacity(self.inactive.len() + 1);
        out.push(self.active_tid);
        out.extend(self.inactive.keys().copied());
        out.sort_unstable();
        out.dedup();
        out
    }

    /// 查询非当前活跃线程的只读 `BinaryTracer` 引用
    #[inline]
    pub fn get_inactive(&self, tid: u64) -> Option<&BinaryTracer> {
        self.inactive.get(&tid)
    }

    /// 按需为未见过的新线程构造继承当前池配置（级别/过滤器/共享开关/模块表/挂钩区间）的 `BinaryTracer`
    fn create_tracer_for_tid(&self, tid: u64) -> EmuResult<BinaryTracer> {
        let mut tracer = match &self.mode {
            ThreadTraceMode::InMemory {
                max_records_per_thread,
            } => BinaryTracer::new_in_memory_with_level(*max_records_per_thread, self.level),
            ThreadTraceMode::Directory { dir }
            | ThreadTraceMode::DirectoryWithCapacity { dir, .. } => {
                let max_idx = self.mode.max_records_per_thread();
                let idx_path = dir.join(format!("tid_{tid}.idx"));
                if self.level == TraceLevel::Fast {
                    let mut t = BinaryTracer::new_mmap(&idx_path, max_idx)?;
                    t.set_level(TraceLevel::Fast);
                    t
                } else {
                    let ext_path = dir.join(format!("tid_{tid}.ext"));
                    let max_ext = max_idx.saturating_mul(2);
                    BinaryTracer::new_dual_mmap(&idx_path, &ext_path, max_idx, max_ext, self.level)?
                }
            }
        };
        *tracer.filter_mut() = self.filter.clone();
        tracer.set_switch(self.switch.clone());
        tracer.set_modules(self.modules.clone());
        tracer.set_hook_ranges(self.hook_ranges.clone());
        tracer.set_shared_code_cache(self.shared_code_cache.clone());
        tracer.set_record_entry_regs(self.record_entry_regs);
        tracer.set_trace_simd(self.trace_simd);
        Ok(tracer)
    }

    /// 上下文切换时将 `EmuState.tracer` 与 `target_tid` 对应的 `BinaryTracer` 执行 O(1) 交换
    pub(crate) fn switch_active_tracer(
        &mut self,
        active_tracer: &mut BinaryTracer,
        target_tid: u64,
    ) -> EmuResult<()> {
        if self.detached || target_tid == self.active_tid {
            return Ok(());
        }
        self.record_entry_regs = active_tracer.record_entry_regs();
        self.trace_simd = active_tracer.trace_simd();
        merge_module_list(&mut self.modules, active_tracer.modules());

        let mut next_tracer = match self.inactive.remove(&target_tid) {
            Some(existing) => existing,
            None => self.create_tracer_for_tid(target_tid)?,
        };
        if next_tracer.trace_simd() != self.trace_simd {
            next_tracer.set_trace_simd(self.trace_simd);
        }
        let prev_tid = self.active_tid;
        let prev_tracer = std::mem::replace(active_tracer, next_tracer);
        self.inactive.insert(prev_tid, prev_tracer);
        self.active_tid = target_tid;
        Ok(())
    }

    /// O(1) 失效共享指令与基本块缓存（直接作用于池共享缓存，保留 `slab_reset_pending` 不变量）
    #[inline]
    pub fn invalidate_all_insn_caches(&mut self) {
        self.shared_code_cache.invalidate_all();
    }

    /// O(1) 按地址区间失效共享指令与基本块缓存（直接作用于池共享缓存，保留 `slab_reset_pending` 不变量）
    #[inline]
    pub fn invalidate_all_insn_range(&mut self, addr: u64, size: usize) {
        self.shared_code_cache.invalidate_range(addr, size);
    }

    /// 标记池内所有非活跃线程寄存器增量状态为脏
    pub fn mark_all_regs_dirty(&mut self) {
        for tracer in self.inactive.values_mut() {
            tracer.mark_regs_dirty();
        }
    }

    /// 在重新挂载/同步窄 Hook 时，把最新级别、过滤器、挂钩区间、模块表与入口寄存器开关同步到池模板及全部非活跃线程
    pub(crate) fn sync_attach_config(
        &mut self,
        level: TraceLevel,
        filter: &TraceFilter,
        hook_ranges: &[(u64, u64)],
        modules: &[TraceModuleInfo],
        record_entry_regs: bool,
    ) {
        self.level = level;
        self.filter = filter.clone();
        self.hook_ranges = hook_ranges.to_vec();
        self.record_entry_regs = record_entry_regs;
        merge_module_list(&mut self.modules, modules);
        for tracer in self.inactive.values_mut() {
            tracer.set_level(level);
            *tracer.filter_mut() = self.filter.clone();
            tracer.set_hook_ranges(self.hook_ranges.clone());
            tracer.set_record_entry_regs(self.record_entry_regs);
            tracer.set_modules(self.modules.clone());
            tracer.invalidate_insn_cache();
            tracer.mark_regs_dirty();
        }
    }

    /// 合并最新已加载模块表到池模板、活跃线程及全部非活跃线程
    pub(crate) fn merge_modules(
        &mut self,
        active_tracer: &mut BinaryTracer,
        modules: &[TraceModuleInfo],
    ) {
        merge_module_list(&mut self.modules, active_tracer.modules());
        merge_module_list(&mut self.modules, modules);
        if !self.modules.is_empty() {
            active_tracer.set_modules(self.modules.clone());
            for tracer in self.inactive.values_mut() {
                tracer.set_modules(self.modules.clone());
            }
        }
    }

    /// 构造全部线程的汇总列表（按 `tid` 升序排列）
    pub fn summaries(&self, active_tracer: &BinaryTracer) -> Vec<ThreadTraceSummary> {
        let mut out = Vec::with_capacity(self.inactive.len() + 1);
        out.push(self.build_summary(self.active_tid, active_tracer));
        for (&tid, tracer) in &self.inactive {
            out.push(self.build_summary(tid, tracer));
        }
        out.sort_unstable_by_key(|s| s.tid);
        out
    }

    fn build_summary(&self, tid: u64, tracer: &BinaryTracer) -> ThreadTraceSummary {
        let (idx_path, ext_path) = self.thread_paths(tid);
        let stats = tracer.stats;
        ThreadTraceSummary {
            tid,
            idx_path,
            ext_path,
            total_insns: stats.total_insns,
            recorded_insns: stats.recorded_insns,
            dropped_insns: stats.dropped_insns,
            ext_records: stats.recorded_ext,
            dropped_ext: stats.dropped_ext,
        }
    }

    /// 非破坏性刷新全部线程（活跃 + 池内）的 mmap 脏页、写出 `.modules` 伴生文件与 `threads.json` 清单，
    /// 保留 Hook 与映射以允许后续继续录制
    pub fn flush_all(
        &mut self,
        active_tracer: &mut BinaryTracer,
        modules: &[TraceModuleInfo],
    ) -> EmuResult<Vec<ThreadTraceSummary>> {
        self.merge_modules(active_tracer, modules);
        active_tracer.flush()?;
        for tracer in self.inactive.values() {
            tracer.flush()?;
        }
        let summaries = self.summaries(active_tracer);
        if let Some(dir) = self.mode.dir() {
            if !self.modules.is_empty() && !self.detached {
                for s in &summaries {
                    if let Some(ref idx_path) = s.idx_path {
                        let _ = write_modules_sidecar(idx_path, &self.modules);
                    }
                }
            }
            self.write_manifest(dir, &summaries)?;
        }
        Ok(summaries)
    }

    /// 停止录制并最终落盘截断全部线程（活跃 + 池内）的 `.idx`/`.ext` 映射文件，并写出最终 `threads.json` 清单
    pub fn finalize_all(
        &mut self,
        active_tracer: &mut BinaryTracer,
        modules: &[TraceModuleInfo],
    ) -> EmuResult<Vec<ThreadTraceSummary>> {
        if self.detached {
            return Ok(self.summaries(active_tracer));
        }
        self.merge_modules(active_tracer, modules);
        active_tracer.set_active(false);
        let mut first_err: Option<EmuError> = None;
        if let Err(e) = active_tracer.finalize() {
            first_err.get_or_insert(e);
        }
        active_tracer.detach_shared_code_cache();
        for tracer in self.inactive.values_mut() {
            if let Err(e) = tracer.finalize() {
                first_err.get_or_insert(e);
            }
            tracer.detach_shared_code_cache();
        }
        self.shared_code_cache = SharedCodeCacheHandle::new();
        self.detached = true;
        let summaries = self.summaries(active_tracer);
        if let Some(dir) = self.mode.dir() {
            if let Err(e) = self.write_manifest(dir, &summaries) {
                first_err.get_or_insert(e);
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(summaries)
    }

    /// 将全部线程（含当前活跃线程）的所有 `BinaryTracer` 移出为按 `tid` 有序的 `BTreeMap`
    pub fn into_map(mut self, mut active_tracer: BinaryTracer) -> BTreeMap<u64, BinaryTracer> {
        active_tracer.detach_shared_code_cache();
        let mut map = std::mem::take(&mut self.inactive);
        for tracer in map.values_mut() {
            tracer.detach_shared_code_cache();
        }
        map.insert(self.active_tid, active_tracer);
        map
    }

    /// 直接打开指定线程 `tid` 的 `TraceReader`（同时支持 `InMemory` 零临时文件读取与 `Directory` 磁盘读取）
    pub fn open_reader(
        &self,
        active_tracer: &BinaryTracer,
        tid: u64,
        extra_modules: &[TraceModuleInfo],
    ) -> EmuResult<TraceReader> {
        let tracer = if tid == self.active_tid {
            active_tracer
        } else {
            self.inactive
                .get(&tid)
                .ok_or_else(|| EmuError::Backend(format!("未找到线程 tid={tid} 的 Trace 记录")))?
        };
        let mut modules = self.modules.clone();
        merge_module_list(&mut modules, tracer.modules());
        merge_module_list(&mut modules, extra_modules);

        match &self.mode {
            ThreadTraceMode::InMemory { .. } => {
                let ext = (tracer.level() != TraceLevel::Fast).then_some(tracer.ext_records());
                Ok(TraceReader::from_records(tracer.records(), ext, modules))
            }
            ThreadTraceMode::Directory { .. } | ThreadTraceMode::DirectoryWithCapacity { .. } => {
                tracer.flush()?;
                let (idx_path, ext_path) = self.thread_paths(tid);
                let idx_path = idx_path.ok_or_else(|| {
                    EmuError::Backend(format!("目录模式下缺少线程 tid={tid} 的 idx 路径"))
                })?;
                let mut reader = TraceReader::open(&idx_path, ext_path.as_deref())?;
                reader.set_modules_if_empty(modules);
                Ok(reader)
            }
        }
    }

    fn write_manifest(&self, dir: &Path, summaries: &[ThreadTraceSummary]) -> EmuResult<()> {
        let level_str = match self.level {
            TraceLevel::Fast => "fast",
            TraceLevel::RegDelta => "reg_delta",
            TraceLevel::Full => "full",
        };
        let mut json = String::with_capacity(128 + summaries.len() * 192);
        let _ = writeln!(json, "{{");
        let _ = writeln!(json, "  \"version\": 1,");
        let _ = writeln!(json, "  \"level\": \"{level_str}\",");
        let _ = writeln!(json, "  \"threads\": [");
        for (i, s) in summaries.iter().enumerate() {
            let idx_val = match &s.idx_path {
                Some(p) => format!("\"{}\"", json_escape(&p.to_string_lossy())),
                None => "null".to_string(),
            };
            let ext_val = match &s.ext_path {
                Some(p) => format!("\"{}\"", json_escape(&p.to_string_lossy())),
                None => "null".to_string(),
            };
            let comma = if i + 1 < summaries.len() { "," } else { "" };
            let _ = writeln!(json, "    {{");
            let _ = writeln!(json, "      \"tid\": {},", s.tid);
            let _ = writeln!(json, "      \"idx_path\": {idx_val},");
            let _ = writeln!(json, "      \"ext_path\": {ext_val},");
            let _ = writeln!(json, "      \"total_insns\": {},", s.total_insns);
            let _ = writeln!(json, "      \"recorded_insns\": {},", s.recorded_insns);
            let _ = writeln!(json, "      \"dropped_insns\": {},", s.dropped_insns);
            let _ = writeln!(json, "      \"ext_records\": {},", s.ext_records);
            let _ = writeln!(json, "      \"dropped_ext\": {}", s.dropped_ext);
            let _ = writeln!(json, "    }}{comma}");
        }
        let _ = writeln!(json, "  ]");
        let _ = writeln!(json, "}}");

        let manifest_path = dir.join("threads.json");
        std::fs::write(manifest_path, json)?;
        Ok(())
    }
}

impl Drop for ThreadTracePool {
    fn drop(&mut self) {
        for tracer in self.inactive.values_mut() {
            tracer.detach_shared_code_cache();
        }
    }
}

fn merge_module_list(dst: &mut Vec<TraceModuleInfo>, src: &[TraceModuleInfo]) {
    for m in src {
        if !dst.iter().any(|existing| existing.base == m.base) {
            dst.push(m.clone());
        }
    }
}

fn json_escape(s: &str) -> String {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_shared_code_cache_o1_invalidation_pending_block_and_detach() {
        let (mut pool, mut active) = ThreadTracePool::new(
            ThreadTraceMode::in_memory(64),
            TraceLevel::Fast,
            TraceFilter::new(),
            TraceSwitch::new(true),
            Vec::new(),
            100,
        )
        .unwrap();

        // Propagate trace_simd to active, inactive, and future threads
        assert!(!pool.trace_simd());
        pool.set_trace_simd(&mut active, true);
        assert!(pool.trace_simd());
        assert!(active.trace_simd());

        pool.switch_active_tracer(&mut active, 200).unwrap();
        assert!(active.trace_simd());
        let t100 = pool.get_inactive(100).unwrap();
        assert!(
            active.code_cache_handle().ptr_eq(t100.code_cache_handle()),
            "all tracers in pool must share the exact same SharedCodeCacheHandle"
        );

        // Pending fast block invariant: invalidating shared cache via pool must NOT clear slab while pending
        active.test_set_pending_fast_block_for_slab(0x4000, &[0xD503_201F, 0xD65F_03C0]);
        let (slab_len, reset_pending, pending_cnt) = active.test_cache_slab_state();
        assert_eq!(slab_len, 2);
        assert!(!reset_pending);
        assert_eq!(pending_cnt, 1);

        pool.invalidate_all_insn_range(0x4000, 4);
        let (slab_len, reset_pending, pending_cnt) = active.test_cache_slab_state();
        assert_eq!(
            slab_len, 2,
            "slab must stay intact while pending_fast_block is active"
        );
        assert!(reset_pending, "slab_reset_pending must be set");
        assert_eq!(pending_cnt, 1);

        // Clearing pending block completes the deferred slab reset
        active.clear_pending_fast_block();
        let (slab_len, reset_pending, pending_cnt) = active.test_cache_slab_state();
        assert_eq!(slab_len, 0);
        assert!(!reset_pending);
        assert_eq!(pending_cnt, 0);

        // Verify into_map detaches every tracer so no two owned tracers share an UnsafeCell
        pool.switch_active_tracer(&mut active, 300).unwrap();
        let map = pool.into_map(active);
        assert_eq!(map.len(), 3);
        let handles: Vec<_> = map.values().map(|t| t.code_cache_handle()).collect();
        for i in 0..handles.len() {
            for j in (i + 1)..handles.len() {
                assert!(
                    !handles[i].ptr_eq(handles[j]),
                    "detached tracers from into_map must not share UnsafeCell code cache"
                );
            }
        }
    }

    #[test]
    fn test_finalize_all_detaches_shared_code_cache() {
        let (mut pool, mut active) = ThreadTracePool::new(
            ThreadTraceMode::in_memory(32),
            TraceLevel::RegDelta,
            TraceFilter::new(),
            TraceSwitch::new(true),
            Vec::new(),
            10,
        )
        .unwrap();
        pool.switch_active_tracer(&mut active, 20).unwrap();
        assert!(active
            .code_cache_handle()
            .ptr_eq(pool.get_inactive(10).unwrap().code_cache_handle()));

        let _ = pool.finalize_all(&mut active, &[]).unwrap();
        assert!(
            !active
                .code_cache_handle()
                .ptr_eq(pool.get_inactive(10).unwrap().code_cache_handle()),
            "finalize_all must detach shared code cache on all tracers"
        );
    }

    #[test]
    fn test_drop_pool_and_deferred_slab_reset_invariants() {
        // TraceReader remains Send + Sync
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<TraceReader>();

        let (mut pool, mut active) = ThreadTracePool::new(
            ThreadTraceMode::in_memory(64),
            TraceLevel::Fast,
            TraceFilter::new(),
            TraceSwitch::new(true),
            Vec::new(),
            1,
        )
        .unwrap();

        // Thread 1 holds a pending fast block; switch to thread 2 which also holds a pending fast block
        active.test_set_pending_fast_block_for_slab(0x4000, &[0xD503_201F, 0xD65F_03C0]);
        pool.switch_active_tracer(&mut active, 2).unwrap();
        active.test_set_pending_fast_block_for_slab(0x5000, &[0xD503_201F]);
        assert_eq!(active.test_cache_slab_state(), (3, false, 2));

        // Invalidate shared cache -> deferred reset while pending_block_count == 2
        pool.invalidate_all_insn_range(0x4000, 4);
        assert_eq!(active.test_cache_slab_state(), (3, true, 2));

        // Thread 2 calls set_level(RegDelta) -> must NOT clear slab_reset_pending while thread 1 still pending
        active.set_level(TraceLevel::RegDelta);
        assert_eq!(active.test_cache_slab_state(), (3, true, 1));

        // Dropping the pool detaches inactive thread 1, decrementing pending_block_count to 0
        // and completing the deferred slab reset on the shared cache!
        drop(pool);
        assert_eq!(active.test_cache_slab_state(), (0, false, 0));
    }
}
