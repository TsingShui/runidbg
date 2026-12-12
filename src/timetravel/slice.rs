use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use unicorn_engine::RegisterARM64;

use crate::backend::CpuBackend;
use crate::cpu::RET_MAGIC_ADDR;
use crate::emulator::AndroidEmulator;
use crate::error::{EmuError, EmuResult};
use crate::tracer::{
    BinaryTracer, ThreadTraceMode, ThreadTraceSummary, TraceFilter, TraceLevel, TraceModuleInfo,
};

use super::player::TimeTravelPlayer;
use super::types::{
    flush_exec_vma_caches, PerThreadTraceSliceSummary, TraceSliceOptions, TraceSliceSummary,
};

impl TimeTravelPlayer {
    fn validate_and_clamp_slice(&self, start_insn: u64, end_insn: u64) -> EmuResult<(u64, u64)> {
        if start_insn > end_insn {
            return Err(EmuError::Backend(format!(
                "trace_slice 区间非法: start_insn({start_insn}) > end_insn({end_insn})"
            )));
        }
        let tape_start = self.event_log.start_insn;
        let tape_end = self.event_log.end_insn;
        Ok((
            start_insn.clamp(tape_start, tape_end),
            end_insn.clamp(tape_start, tape_end),
        ))
    }

    /// 在 `[clamped_start, clamped_end)` 窗口上执行确定性切片追踪并安全回收 `BinaryTracer`
    fn run_trace_slice(
        &mut self,
        clamped_start: u64,
        clamped_end: u64,
        mut tracer: BinaryTracer,
    ) -> EmuResult<BinaryTracer> {
        // 1. 精准定位到切片起点（利用最近关键帧 + 块级快进，跳过不必要的末尾微快照留档，且自动退出 LiveFork）
        self.seek_insn_internal(clamped_start, false)?;

        let collect_modules = |emu: &AndroidEmulator| -> Vec<TraceModuleInfo> {
            emu.linker()
                .all_modules()
                .into_iter()
                .map(|m| TraceModuleInfo {
                    name: m.name,
                    base: m.base_addr,
                    size: m.image_size,
                })
                .collect()
        };

        // 空切片快路径：写入模块元数据并完成截断刷盘，无需挂载任何 Hook
        if clamped_start == clamped_end {
            let mods = collect_modules(&self.emu);
            if !mods.is_empty() {
                tracer.set_modules(mods);
            }
            tracer.set_active(false);
            tracer.finalize()?;
            return Ok(tracer);
        }

        // 2. 先卸载可能残留的旧 Tracer，挂载临时 stop_hook，再把内建 HLE/JNI 跳板移到 stop_hook 之后，
        //    最后挂载切片 BinaryTracer；最终 Unicorn UC_HOOK_CODE FIFO 顺序严格为：
        //    [stop_hook -> HLE/JNI trampolines -> tracer_code_hooks]
        //    - 在 `end_insn` 边界 stop_hook 最先触发 `emu_stop()`，阻断跳板与 tracer；
        //    - 在 `[start_insn, end_insn)` 内跳板先于 tracer 执行，保证 HLE 事件归属与寄存器增量与全量录制 100% 一致！
        self.emu.detach_tracer()?;
        self.bus.clear_pending();

        let bus_h = Arc::clone(&self.bus);
        let stopped_by_hook = Arc::new(AtomicBool::new(false));
        let stopped_h = Arc::clone(&stopped_by_hook);
        let stop_hook = {
            let uc = self.emu.try_uc_mut().ok_or_else(|| {
                EmuError::Backend("时间旅行切片追踪仅支持 Unicorn 后端".to_string())
            })?;
            uc.get_data_mut().tt_stopped_at_pc = false;
            uc.add_code_hook(0, u64::MAX, move |uc, addr, _size| {
                if addr == RET_MAGIC_ADDR {
                    return;
                }
                let cur = bus_h.cur_insn();
                if cur >= clamped_end {
                    stopped_h.store(true, Ordering::Relaxed);
                    uc.get_data_mut().tt_stopped_at_pc = true;
                    let _ = uc.emu_stop();
                    return;
                }
                bus_h.fetch_add_insn();
            })
            .map_err(|e| EmuError::Backend(format!("挂载切片停止 Hook 失败: {e:?}")))?
        };

        // 3. 将内建 HLE/JNI 跳板移至 stop_hook 之后
        if let Err(err) = self.emu.move_builtin_code_hooks_to_tail() {
            if let Some(uc) = self.emu.try_uc_mut() {
                let _ = uc.remove_hook(stop_hook);
                uc.get_data_mut().tt_stopped_at_pc = false;
            }
            return Err(err);
        }

        // 4. 挂载切片 BinaryTracer 到尾部（紧随 HLE/JNI 跳板之后，与全量录制完全同序）
        if let Err(err) = self.emu.set_tracer(tracer) {
            if let Some(uc) = self.emu.try_uc_mut() {
                let _ = uc.remove_hook(stop_hook);
                uc.get_data_mut().tt_stopped_at_pc = false;
            }
            return Err(err);
        }

        // 刷清全部可执行 VMA（含手工映射代码页）的 TB 缓存，确保 stop_hook 与 tracer 立即生效
        if let Some(uc) = self.emu.try_uc_mut() {
            flush_exec_vma_caches(uc);
        }

        // 5. 在 [clamped_start, clamped_end) 上前向确定性重放（支持跨越多次 call_address 边界）
        let loop_res = (|| -> EmuResult<()> {
            while self.cur_insn < clamped_end {
                let mut pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
                if pc == RET_MAGIC_ADDR {
                    if let Some(cb_idx) = self.tape.call_boundary_keyframe_at(self.cur_insn) {
                        self.restore_keyframe(cb_idx)?;
                        pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
                        if pc == RET_MAGIC_ADDR {
                            return Err(EmuError::Backend(format!(
                                "时间旅行调用边界关键帧 #{cb_idx} (insn={}) 仍位于 RET_MAGIC_ADDR",
                                self.cur_insn
                            )));
                        }
                    } else {
                        return Err(EmuError::Backend(format!(
                            "时间旅行切片重放提前返回到 RET_MAGIC_ADDR @ insn={} (target={clamped_end})",
                            self.cur_insn
                        )));
                    }
                }

                stopped_by_hook.store(false, Ordering::Relaxed);
                let (res, unhandled_intr) = {
                    let uc = self.emu.try_uc_mut().expect("Unicorn backend");
                    {
                        let d = uc.get_data_mut();
                        d.tt_stopped_at_pc = false;
                        d.vfs.unhandled_intr = None;
                        d.tracer.clear_pending_fast_block();
                        d.tracer.mark_regs_dirty();
                        d.tracer.invalidate_insn_cache();
                    }
                    let r = uc.emu_start(pc, RET_MAGIC_ADDR, 0, 0);
                    let handle = uc.get_handle();
                    let d = uc.get_data_mut();
                    d.tt_stopped_at_pc = false;
                    let unhandled = d.vfs.unhandled_intr.take();
                    let is_fault = (r.is_err() && !stopped_by_hook.load(Ordering::Relaxed))
                        || unhandled.is_some();
                    d.tracer.flush_pending_at_emu_exit(handle, is_fault);
                    d.tracer.mark_regs_dirty();
                    (r, unhandled)
                };
                self.cur_insn = self.bus.cur_insn();
                if let Some((intno, fault_pc)) = unhandled_intr {
                    return Err(EmuError::Backend(format!(
                        "时间旅行切片重放未处理异常 @ insn={} ([{clamped_start}, {clamped_end})): UNHANDLED_EXCP intno={intno} at 0x{fault_pc:016x}",
                        self.cur_insn
                    )));
                }
                if let Err(err) = res {
                    if !stopped_by_hook.load(Ordering::Relaxed) {
                        return Err(EmuError::Backend(format!(
                            "时间旅行切片重放异常 @ insn={} ([{clamped_start}, {clamped_end})): {err:?}",
                            self.cur_insn
                        )));
                    }
                }
                if stopped_by_hook.load(Ordering::Relaxed) || self.cur_insn >= clamped_end {
                    break;
                }
            }
            Ok(())
        })();

        // 6. 无条件卸载 stop_hook 与切片 Tracer，确保出错或正常结束均不泄漏 Hook、不污染 TimeTravelPlayer
        if let Some(uc) = self.emu.try_uc_mut() {
            let _ = uc.remove_hook(stop_hook);
            let d = uc.get_data_mut();
            d.tt_stopped_at_pc = false;
            d.tracer.mark_regs_dirty();
        }
        let detach_res = self.emu.detach_tracer();
        let finished_tracer =
            std::mem::replace(self.emu.tracer_mut(), BinaryTracer::new_in_memory(0));
        self.cur_insn = self.bus.cur_insn();

        loop_res?;
        detach_res?;
        Ok(finished_tracer)
    }

    /// 在 `[clamped_start, clamped_end)` 窗口上以每线程独立 `ThreadTracePool` 执行确定性切片追踪
    fn run_per_thread_trace_slice(
        &mut self,
        clamped_start: u64,
        clamped_end: u64,
        mode: ThreadTraceMode,
        opts: &TraceSliceOptions,
    ) -> EmuResult<(BTreeMap<u64, BinaryTracer>, Vec<ThreadTraceSummary>)> {
        self.seek_insn_internal(clamped_start, false)?;
        self.emu.detach_tracer()?;
        self.bus.clear_pending();

        if clamped_start == clamped_end {
            self.emu.enable_per_thread_tracer_with_active(
                mode,
                opts.level,
                opts.filter.clone().unwrap_or_default(),
                false,
            )?;
            self.emu.set_trace_simd(opts.trace_simd);
            let summaries = self.emu.flush_per_thread_tracers()?;
            let map = self.emu.take_per_thread_tracers();
            return Ok((map, summaries));
        }

        let bus_h = Arc::clone(&self.bus);
        let stopped_by_hook = Arc::new(AtomicBool::new(false));
        let stopped_h = Arc::clone(&stopped_by_hook);
        let stop_hook = {
            let uc = self.emu.try_uc_mut().ok_or_else(|| {
                EmuError::Backend("时间旅行切片追踪仅支持 Unicorn 后端".to_string())
            })?;
            uc.get_data_mut().tt_stopped_at_pc = false;
            uc.add_code_hook(0, u64::MAX, move |uc, addr, _size| {
                if addr == RET_MAGIC_ADDR {
                    return;
                }
                let cur = bus_h.cur_insn();
                if cur >= clamped_end {
                    stopped_h.store(true, Ordering::Relaxed);
                    uc.get_data_mut().tt_stopped_at_pc = true;
                    let _ = uc.emu_stop();
                    return;
                }
                bus_h.fetch_add_insn();
            })
            .map_err(|e| EmuError::Backend(format!("挂载切片停止 Hook 失败: {e:?}")))?
        };

        if let Err(err) = self.emu.move_builtin_code_hooks_to_tail() {
            if let Some(uc) = self.emu.try_uc_mut() {
                let _ = uc.remove_hook(stop_hook);
                uc.get_data_mut().tt_stopped_at_pc = false;
            }
            return Err(err);
        }

        if let Err(err) = self.emu.enable_per_thread_tracer_with_active(
            mode,
            opts.level,
            opts.filter.clone().unwrap_or_default(),
            true,
        ) {
            if let Some(uc) = self.emu.try_uc_mut() {
                let _ = uc.remove_hook(stop_hook);
                uc.get_data_mut().tt_stopped_at_pc = false;
            }
            return Err(err);
        }
        self.emu.set_trace_simd(opts.trace_simd);

        if let Some(uc) = self.emu.try_uc_mut() {
            flush_exec_vma_caches(uc);
        }

        let loop_res = (|| -> EmuResult<()> {
            while self.cur_insn < clamped_end {
                let mut pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
                if pc == RET_MAGIC_ADDR {
                    if let Some(cb_idx) = self.tape.call_boundary_keyframe_at(self.cur_insn) {
                        self.restore_keyframe(cb_idx)?;
                        pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
                        if pc == RET_MAGIC_ADDR {
                            return Err(EmuError::Backend(format!(
                                "时间旅行调用边界关键帧 #{cb_idx} (insn={}) 仍位于 RET_MAGIC_ADDR",
                                self.cur_insn
                            )));
                        }
                    } else {
                        return Err(EmuError::Backend(format!(
                            "时间旅行切片重放提前返回到 RET_MAGIC_ADDR @ insn={} (target={clamped_end})",
                            self.cur_insn
                        )));
                    }
                }

                stopped_by_hook.store(false, Ordering::Relaxed);
                let (res, unhandled_intr) = {
                    let uc = self.emu.try_uc_mut().expect("Unicorn backend");
                    {
                        let d = uc.get_data_mut();
                        d.tt_stopped_at_pc = false;
                        d.vfs.unhandled_intr = None;
                        d.tracer.clear_pending_fast_block();
                        d.tracer.mark_regs_dirty();
                        d.invalidate_all_tracer_insn_caches();
                    }
                    let r = uc.emu_start(pc, RET_MAGIC_ADDR, 0, 0);
                    let handle = uc.get_handle();
                    let d = uc.get_data_mut();
                    d.tt_stopped_at_pc = false;
                    let unhandled = d.vfs.unhandled_intr.take();
                    let is_fault = (r.is_err() && !stopped_by_hook.load(Ordering::Relaxed))
                        || unhandled.is_some();
                    d.tracer.flush_pending_at_emu_exit(handle, is_fault);
                    d.tracer.mark_regs_dirty();
                    (r, unhandled)
                };
                self.cur_insn = self.bus.cur_insn();
                if let Some((intno, fault_pc)) = unhandled_intr {
                    return Err(EmuError::Backend(format!(
                        "时间旅行每线程切片重放未处理异常 @ insn={} ([{clamped_start}, {clamped_end})): UNHANDLED_EXCP intno={intno} at 0x{fault_pc:016x}",
                        self.cur_insn
                    )));
                }
                if let Err(err) = res {
                    if !stopped_by_hook.load(Ordering::Relaxed) {
                        return Err(EmuError::Backend(format!(
                            "时间旅行每线程切片重放异常 @ insn={} ([{clamped_start}, {clamped_end})): {err:?}",
                            self.cur_insn
                        )));
                    }
                }
                if stopped_by_hook.load(Ordering::Relaxed) || self.cur_insn >= clamped_end {
                    break;
                }
            }
            Ok(())
        })();

        if let Some(uc) = self.emu.try_uc_mut() {
            let _ = uc.remove_hook(stop_hook);
            let d = uc.get_data_mut();
            d.tt_stopped_at_pc = false;
            d.mark_all_tracers_regs_dirty();
        }
        let summaries = self.emu.flush_per_thread_tracers()?;
        let map = self.emu.take_per_thread_tracers();
        self.cur_insn = self.bus.cur_insn();

        loop_res?;
        Ok((map, summaries))
    }

    /// 按需在内存中提取 `[start_insn, end_insn)` 时间旅行窗口的精确指令/寄存器/访存 Trace
    ///
    /// - 区间自动夹紧到 `[self.start_insn(), self.total_insns()]`；要求 `start_insn <= end_insn`。
    /// - 自动通过 `seek_insn` 跳转至起点，仅对窗口内执行挂载 `BinaryTracer`，结束后无条件清理 Hook 与 Tracer。
    pub fn trace_slice_in_memory(
        &mut self,
        start_insn: u64,
        end_insn: u64,
        level: TraceLevel,
        filter: Option<TraceFilter>,
    ) -> EmuResult<BinaryTracer> {
        self.trace_slice_in_memory_with_options(
            start_insn,
            end_insn,
            &TraceSliceOptions {
                level,
                filter,
                trace_simd: false,
            },
        )
    }

    /// 按需在内存中提取 `[start_insn, end_insn)` 时间旅行窗口（支持 `trace_simd` 等完整选项）
    pub fn trace_slice_in_memory_with_options(
        &mut self,
        start_insn: u64,
        end_insn: u64,
        opts: &TraceSliceOptions,
    ) -> EmuResult<BinaryTracer> {
        let (clamped_start, clamped_end) = self.validate_and_clamp_slice(start_insn, end_insn)?;
        let slice_len = usize::try_from(clamped_end - clamped_start).map_err(|_| {
            EmuError::Backend(format!(
                "trace_slice 窗口过大超出内存寻址范围: [{clamped_start}, {clamped_end})"
            ))
        })?;
        // 为 Full / SIMD 模式及短切片 HLE memcpy / 多寄存器变更预留充足扩展流余量，防止截断
        let cap = if slice_len == 0 {
            0
        } else if opts.level == TraceLevel::Full || opts.trace_simd {
            slice_len.saturating_mul(2).saturating_add(4096)
        } else {
            slice_len.saturating_add(4096)
        };
        let mut tracer = BinaryTracer::new_in_memory_with_level(cap, opts.level);
        tracer.set_trace_simd(opts.trace_simd);
        if let Some(ref f) = opts.filter {
            *tracer.filter_mut() = f.clone();
        }
        self.run_trace_slice(clamped_start, clamped_end, tracer)
    }

    /// 按需将 `[start_insn, end_insn)` 时间旅行窗口的精确 Trace 零拷贝落盘到 `out_dir`
    ///
    /// 输出文件遵循标准命名约定（`slice_<start>_<end>.idx`，以及 `RegDelta`/`Full` 下的
    /// `slice_<start>_<end>.ext` 与伴生 `.modules`），可直接交由 `TraceReader::open` 离线分析。
    pub fn trace_slice_to_dir(
        &mut self,
        start_insn: u64,
        end_insn: u64,
        level: TraceLevel,
        filter: Option<TraceFilter>,
        out_dir: impl AsRef<Path>,
    ) -> EmuResult<TraceSliceSummary> {
        self.trace_slice_to_dir_with_options(
            start_insn,
            end_insn,
            &TraceSliceOptions {
                level,
                filter,
                trace_simd: false,
            },
            out_dir,
        )
    }

    /// 按需将 `[start_insn, end_insn)` 时间旅行窗口落盘到 `out_dir`（支持 `trace_simd` 等完整选项）
    pub fn trace_slice_to_dir_with_options(
        &mut self,
        start_insn: u64,
        end_insn: u64,
        opts: &TraceSliceOptions,
        out_dir: impl AsRef<Path>,
    ) -> EmuResult<TraceSliceSummary> {
        let (clamped_start, clamped_end) = self.validate_and_clamp_slice(start_insn, end_insn)?;
        let out_dir = out_dir.as_ref();
        std::fs::create_dir_all(out_dir)?;

        let slice_len = usize::try_from(clamped_end - clamped_start).map_err(|_| {
            EmuError::Backend(format!(
                "trace_slice 窗口过大超出内存映射范围: [{clamped_start}, {clamped_end})"
            ))
        })?;
        let idx_path = out_dir.join(format!("slice_{clamped_start}_{clamped_end}.idx"));
        let (mut tracer, ext_path) = match opts.level {
            TraceLevel::Fast => {
                let mut t = BinaryTracer::new_mmap(&idx_path, slice_len.max(1))?;
                t.set_level(TraceLevel::Fast);
                (t, None)
            }
            TraceLevel::RegDelta | TraceLevel::Full => {
                let ext_path = out_dir.join(format!("slice_{clamped_start}_{clamped_end}.ext"));
                let idx_cap = slice_len.max(1);
                let ext_cap = slice_len.saturating_mul(4).max(8192);
                let t = BinaryTracer::new_dual_mmap(
                    &idx_path, &ext_path, idx_cap, ext_cap, opts.level,
                )?;
                (t, Some(ext_path))
            }
        };
        tracer.set_trace_simd(opts.trace_simd);
        if let Some(ref f) = opts.filter {
            *tracer.filter_mut() = f.clone();
        }
        let finished = self.run_trace_slice(clamped_start, clamped_end, tracer)?;
        Ok(TraceSliceSummary {
            idx_path,
            ext_path,
            start_insn: clamped_start,
            end_insn: clamped_end,
            recorded_insns: finished.stats.recorded_insns,
            ext_records: finished.stats.recorded_ext,
        })
    }

    /// 按需在内存中以每线程独立 `ThreadTracePool` 提取 `[start_insn, end_insn)` 时间旅行窗口
    pub fn trace_slice_per_thread_in_memory(
        &mut self,
        start_insn: u64,
        end_insn: u64,
        opts: &TraceSliceOptions,
    ) -> EmuResult<BTreeMap<u64, BinaryTracer>> {
        let (clamped_start, clamped_end) = self.validate_and_clamp_slice(start_insn, end_insn)?;
        let slice_len = usize::try_from(clamped_end - clamped_start).map_err(|_| {
            EmuError::Backend(format!(
                "trace_slice 窗口过大超出内存寻址范围: [{clamped_start}, {clamped_end})"
            ))
        })?;
        let cap = if slice_len == 0 {
            0
        } else if opts.level == TraceLevel::Full || opts.trace_simd {
            slice_len.saturating_mul(2).saturating_add(4096)
        } else {
            slice_len.saturating_add(4096)
        };
        let (map, _) = self.run_per_thread_trace_slice(
            clamped_start,
            clamped_end,
            ThreadTraceMode::in_memory(cap),
            opts,
        )?;
        Ok(map)
    }

    /// 按需以每线程独立 `ThreadTracePool` 将 `[start_insn, end_insn)` 落盘到 `out_dir`
    /// （生成 `threads.json` + `tid_<tid>.idx`/`.ext` + 伴生 `.modules`）
    pub fn trace_slice_per_thread_to_dir(
        &mut self,
        start_insn: u64,
        end_insn: u64,
        opts: &TraceSliceOptions,
        out_dir: impl AsRef<Path>,
    ) -> EmuResult<PerThreadTraceSliceSummary> {
        let (clamped_start, clamped_end) = self.validate_and_clamp_slice(start_insn, end_insn)?;
        let out_dir = out_dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&out_dir)?;
        let slice_len = usize::try_from(clamped_end - clamped_start).map_err(|_| {
            EmuError::Backend(format!(
                "trace_slice 窗口过大超出内存映射范围: [{clamped_start}, {clamped_end})"
            ))
        })?;
        let cap = slice_len.saturating_add(4096).max(1);
        let (_, threads) = self.run_per_thread_trace_slice(
            clamped_start,
            clamped_end,
            ThreadTraceMode::directory_with_capacity(&out_dir, cap),
            opts,
        )?;
        Ok(PerThreadTraceSliceSummary {
            out_dir,
            start_insn: clamped_start,
            end_insn: clamped_end,
            threads,
        })
    }
}
