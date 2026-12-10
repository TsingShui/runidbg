use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::Path;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use unicorn_engine::{RegisterARM64, UcHookId, Unicorn};

use crate::backend::{capture_generic_context, BackendKind, BackendWithData, CpuBackend, CpuEngine};
use crate::cpu::{CpuContext, RET_MAGIC_ADDR};
use crate::emulator::{AndroidEmulator, EmuState};
use crate::error::{EmuError, EmuResult};
use crate::loader::linker::{DynamicLinker, LinkerTapeState};
use crate::tape::{is_zero_page, Tape, TapeFullState, TapeMeta, TapeSummary};

use super::event_bus::EventLogBus;
use super::jni_handlers::{RecordJniHandler, SharedJniHandlerSlot};
use super::types::{
    flush_exec_vma_caches, is_single_insn_trampoline_slot, RecordConfig, BLOCK_HOOK_MAX_TB_INSNS,
};

// ============================================================================
// 活跃录制会话（挂载在 AndroidEmulator 上）
// ============================================================================

/// 在 Unicorn `code_hook` 内直接捕获 `TapeFullState`（避免外层借用冲突）
fn capture_state_from_uc(
    uc: &Unicorn<'_, EmuState>,
    linker: &LinkerTapeState,
    cpu_layout: CpuContext,
) -> EmuResult<TapeFullState> {
    let regs = capture_generic_context(uc)?;
    let data = uc.get_data();
    let vmas = data.mem.regions().cloned().collect();
    let mut nonzero_pages = BTreeMap::new();
    let mut page_buf = [0u8; 4096];
    for &page_addr in data.mem.mapped_pages() {
        uc.mem_read(page_addr, &mut page_buf)?;
        if !is_zero_page(&page_buf) {
            nonzero_pages.insert(page_addr, page_buf);
        }
    }
    Ok(TapeFullState {
        regs,
        cpu_layout,
        vmas,
        heap: data.mem.heap_ref().clone(),
        brk_cursor: data.mem.brk_cursor(),
        mmap_cursor: data.mem.mmap_cursor(),
        host_scratch: data.mem.host_scratch_ref().clone(),
        freeze_layout: data.mem.is_layout_frozen(),
        nonzero_pages,
        linker: linker.clone(),
        trampolines: data.trampolines.export_tape_state(),
        jni: data.jni.export_tape_state(),
        vfs: data.vfs.export_tape_state(),
    })
}

#[derive(Clone)]
struct RecorderKeyframeCtx {
    bus: Arc<EventLogBus>,
    tape: Arc<Mutex<Option<Tape>>>,
    linker_snapshot: Arc<Mutex<LinkerTapeState>>,
    last_kf_insn: Arc<AtomicU64>,
    next_kf_insn: Arc<AtomicU64>,
    base_captured: Arc<AtomicBool>,
    kf_interval: u64,
    cpu_layout: CpuContext,
}

impl RecorderKeyframeCtx {
    #[cold]
    fn capture_base(&self, uc: &Unicorn<'_, EmuState>) {
        if let Ok(lk) = self.linker_snapshot.lock() {
            if let Ok(state) = capture_state_from_uc(uc, &lk, self.cpu_layout) {
                let mut meta = TapeMeta::new(0, "tt_base", "unicorn");
                meta.insn_count = 0;
                let t = Tape::from_base(meta, state);
                if let Ok(mut tg) = self.tape.lock() {
                    *tg = Some(t);
                }
                self.bus.mark_keyframe_event_offset(0);
                self.last_kf_insn.store(0, Ordering::Relaxed);
                self.base_captured.store(true, Ordering::Relaxed);
            }
        }
    }

    #[cold]
    fn capture_periodic(&self, uc: &Unicorn<'_, EmuState>, cur: u64) {
        if self.last_kf_insn.load(Ordering::Relaxed) == cur {
            return;
        }
        if let Ok(lk) = self.linker_snapshot.lock() {
            if let Ok(state) = capture_state_from_uc(uc, &lk, self.cpu_layout) {
                if let Ok(mut tg) = self.tape.lock() {
                    if let Some(t) = tg.as_mut() {
                        let idx = t.len() as u32;
                        let mut meta = TapeMeta::new(idx, format!("kf_{cur}"), "unicorn");
                        meta.insn_count = cur;
                        if t.push_delta(meta, state).is_ok() {
                            self.bus.mark_keyframe_event_offset(cur);
                            self.last_kf_insn.store(cur, Ordering::Relaxed);
                            self.next_kf_insn
                                .store(cur.saturating_add(self.kf_interval), Ordering::Relaxed);
                        }
                    }
                }
            }
        }
    }
}

pub(crate) struct ActiveTimeTravelRecorder {
    pub config: RecordConfig,
    pub bus: Arc<EventLogBus>,
    pub tape: Arc<Mutex<Option<Tape>>>,
    pub linker_snapshot: Arc<Mutex<LinkerTapeState>>,
    pub last_kf_insn: Arc<AtomicU64>,
    pub next_kf_insn: Arc<AtomicU64>,
    pub primary_hook: UcHookId,
    pub tail_code_hook: Arc<Mutex<Option<UcHookId>>>,
    pub use_code_hook: bool,
    pub tail_code_active: Arc<AtomicBool>,
    pub wrapped_jni_slot: Option<SharedJniHandlerSlot>,
}

impl Drop for ActiveTimeTravelRecorder {
    fn drop(&mut self) {
        self.bus.clear_record_uc_handle();
    }
}

impl ActiveTimeTravelRecorder {
    pub fn start(emu: &mut AndroidEmulator, config: RecordConfig) -> EmuResult<Self> {
        if emu.backend_kind() != BackendKind::Unicorn {
            return Err(EmuError::Backend(format!(
                "时间旅行录制仅支持 `unicorn` 后端（当前为 `{}`；可先用当前后端保存一期 .rtape，再通过 from_tape 切入 unicorn 开启时间旅行精录）",
                emu.backend_kind()
            )));
        }

        let bus = Arc::new(EventLogBus::new_record());
        let tape: Arc<Mutex<Option<Tape>>> = Arc::new(Mutex::new(None));
        let base_captured = Arc::new(AtomicBool::new(false));
        let linker_snapshot = Arc::new(Mutex::new(emu.linker().export_tape_state()));
        let cpu_layout = *emu.cpu_layout();

        // 1. 挂载 VFS 确定性事件总线（实时时钟 & 只读宿主机文件捕获）
        emu.vfs_mut().set_tt_bus(Some(Arc::clone(&bus)));

        // 2. 包装 JNI Handler（默认开启，实现离线脱离 JS 回放）
        let wrapped_jni_slot = if config.capture_jni {
            let slot: SharedJniHandlerSlot = Rc::new(RefCell::new(None));
            let prev = emu
                .jni_mut()
                .swap_handler(Box::new(RecordJniHandler::new(
                    Rc::clone(&slot),
                    Arc::clone(&bus),
                )));
            *slot.borrow_mut() = Some(prev);
            Some(slot)
        } else {
            None
        };

        // 3. 挂载全局 Unicorn 录制 Hook：
        //    - 默认采用 `UC_HOOK_BLOCK` 基本块级计数 + pending-block 精准提交模型（吞吐大幅提升）；
        //    - 若 `0 < keyframe_interval < TCG_MAX_INSNS(512)`（测试/超密关键帧），回退精确逐指令 `UC_HOOK_CODE`；
        //    - 当 `max_insns > 0` 且当前 TB 即将跨过 `max_insns`（`cur + n_insns > max_insns`）时，动态挂载精确尾部
        //      `UC_HOOK_CODE`、失效可执行缓存并通过 `uc.reg_write(PC, addr)` 触发 Unicorn `quit_request` 重译当前 TB，
        //      在零提前退出 `emu_start` 的前提下精准停靠于 `max_insns`（含单 TB 自循环与跳板边界）。
        let kf_interval = config.keyframe_interval;
        let max_insns = config.max_insns;
        let last_kf_insn = Arc::new(AtomicU64::new(u64::MAX));
        let next_kf_insn = Arc::new(AtomicU64::new(if kf_interval > 0 {
            kf_interval
        } else {
            u64::MAX
        }));
        let tail_code_hook: Arc<Mutex<Option<UcHookId>>> = Arc::new(Mutex::new(None));
        let tail_code_active = Arc::new(AtomicBool::new(false));

        let use_code_hook = kf_interval > 0 && kf_interval < BLOCK_HOOK_MAX_TB_INSNS;

        let kf_ctx = RecorderKeyframeCtx {
            bus: Arc::clone(&bus),
            tape: Arc::clone(&tape),
            linker_snapshot: Arc::clone(&linker_snapshot),
            last_kf_insn: Arc::clone(&last_kf_insn),
            next_kf_insn: Arc::clone(&next_kf_insn),
            base_captured: Arc::clone(&base_captured),
            kf_interval,
            cpu_layout,
        };

        let hook_res = {
            let uc = emu.try_uc_mut().expect("Unicorn backend verified");
            bus.set_record_uc_handle(uc.get_handle());
            if use_code_hook {
                let ctx = kf_ctx.clone();
                uc.add_code_hook(0, u64::MAX, move |uc, addr, _size| {
                    if addr == RET_MAGIC_ADDR {
                        return;
                    }
                    let cur = ctx.bus.cur_insn();
                    if max_insns > 0 && cur >= max_insns {
                        let st = uc.get_data_mut();
                        st.manual_stop = true;
                        st.tt_stopped_at_pc = true;
                        let _ = uc.emu_stop();
                        return;
                    }
                    if !ctx.base_captured.load(Ordering::Relaxed) {
                        ctx.capture_base(uc);
                    } else if kf_interval > 0
                        && cur >= ctx.next_kf_insn.load(Ordering::Relaxed)
                    {
                        ctx.capture_periodic(uc, cur);
                    }
                    ctx.bus.fetch_add_insn();
                })
                .map_err(|e| EmuError::Backend(format!("挂载时间旅行录制 Hook 失败: {e:?}")))
            } else {
                let ctx = kf_ctx.clone();
                let tail_active_h = Arc::clone(&tail_code_active);
                let tail_hook_slot = Arc::clone(&tail_code_hook);
                uc.get_data_mut().fast_block_after_ttd_recorder = false;
                uc.add_block_hook(0, u64::MAX, move |uc, addr, size| {
                    if addr == RET_MAGIC_ADDR {
                        ctx.bus.commit_full_pending();
                        return;
                    }
                    let cur = ctx.bus.commit_full_pending();
                    if size == 0 {
                        return;
                    }

                    // 已切换至精确尾部 `UC_HOOK_CODE`：
                    // 1. 在 TB 入口先行检查 `cur >= max_insns`（保证在跳板前精准刹停）；
                    // 2. 单指令 HLE/JNI 跳板必须先于内建跳板 Code Hook 完成基线/关键帧捕获与 `+1` 计数
                    //    （动态追加的 `tail_code_hook` 排在跳板 Hook 之后），并由 `tail_code_hook` 跳过同一槽位。
                    if max_insns > 0 && tail_active_h.load(Ordering::Relaxed) {
                        if cur >= max_insns {
                            let st = uc.get_data_mut();
                            st.manual_stop = true;
                            st.tt_stopped_at_pc = true;
                            let _ = uc.emu_stop();
                            return;
                        }
                        let n_insns = (size as u64) >> 2;
                        if n_insns == 1 && is_single_insn_trampoline_slot(uc, addr) {
                            if !ctx.base_captured.load(Ordering::Relaxed) {
                                ctx.capture_base(uc);
                            } else if kf_interval > 0
                                && cur >= ctx.next_kf_insn.load(Ordering::Relaxed)
                            {
                                ctx.capture_periodic(uc, cur);
                            }
                            ctx.bus.fetch_add_insn();
                        }
                        return;
                    }

                    if max_insns > 0 && cur >= max_insns {
                        let st = uc.get_data_mut();
                        st.manual_stop = true;
                        st.tt_stopped_at_pc = true;
                        let _ = uc.emu_stop();
                        return;
                    }

                    if !ctx.base_captured.load(Ordering::Relaxed) {
                        ctx.capture_base(uc);
                    } else if kf_interval > 0
                        && cur >= ctx.next_kf_insn.load(Ordering::Relaxed)
                    {
                        ctx.capture_periodic(uc, cur);
                    }

                    let n_insns = (size as u64) >> 2;
                    // 若执行完本 TB 将超过 `max_insns`，动态挂载精确尾部 `UC_HOOK_CODE`、失效所有可执行缓存，
                    // 并写入 `PC = addr` 触发 Unicorn `quit_request` 立即中止当前未带 code_hook 的旧 TB、
                    // 重译带 `UC_HOOK_CODE` 的新 TB 并精准停在 `max_insns`！
                    if max_insns > 0 && cur.saturating_add(n_insns) > max_insns {
                        let tctx = ctx.clone();
                        if let Ok(cid) = uc.add_code_hook(0, u64::MAX, move |uc, caddr, _csize| {
                            if caddr == RET_MAGIC_ADDR
                                || is_single_insn_trampoline_slot(uc, caddr)
                            {
                                return;
                            }
                            let ccur = tctx.bus.cur_insn();
                            if ccur >= max_insns {
                                let st = uc.get_data_mut();
                                st.manual_stop = true;
                                st.tt_stopped_at_pc = true;
                                let _ = uc.emu_stop();
                                return;
                            }
                            if !tctx.base_captured.load(Ordering::Relaxed) {
                                tctx.capture_base(uc);
                            } else if kf_interval > 0
                                && ccur >= tctx.next_kf_insn.load(Ordering::Relaxed)
                            {
                                tctx.capture_periodic(uc, ccur);
                            }
                            tctx.bus.fetch_add_insn();
                        }) {
                            if let Ok(mut slot) = tail_hook_slot.lock() {
                                *slot = Some(cid);
                            }
                            tail_active_h.store(true, Ordering::Relaxed);
                            {
                                let d = uc.get_data_mut();
                                let fast_after = d.fast_block_after_ttd_recorder;
                                d.tracer.abort_fast_block_for_retranslate(addr, fast_after);
                            }
                            flush_exec_vma_caches(uc);
                            let _ = uc.reg_write(RegisterARM64::PC, addr);
                            return;
                        }
                    }

                    if n_insns == 1 && is_single_insn_trampoline_slot(uc, addr) {
                        // 单指令 HLE/JNI 跳板立即提交 +1，使跳板内时钟/JNI 事件计数与旧逐指令模型完全一致
                        ctx.bus.fetch_add_insn();
                    } else if n_insns > 0 {
                        ctx.bus
                            .set_pending_block(addr, addr.saturating_add(size as u64));
                    }
                })
                .map_err(|e| EmuError::Backend(format!("挂载时间旅行块级录制 Hook 失败: {e:?}")))
            }
        };

        let primary_hook = match hook_res {
            Ok(id) => id,
            Err(err) => {
                // 失败回滚：避免把模拟器永久留在 Record 总线/包装器状态
                bus.clear_record_uc_handle();
                emu.vfs_mut().set_tt_bus(None);
                if let Some(slot) = wrapped_jni_slot {
                    if let Some(orig) = slot.borrow_mut().take() {
                        emu.jni_mut().swap_handler(orig);
                    }
                }
                return Err(err);
            }
        };

        // 精确 `code_hook` 模式下确保录制 Hook 严格位于 HLE/JNI 跳板 Hook 之前执行；
        // `UC_HOOK_BLOCK` 模式在 Unicorn 中天然先于所有 `UC_HOOK_CODE`（含跳板）执行。
        if use_code_hook {
            if let Err(err) = emu.move_builtin_code_hooks_to_tail() {
                bus.clear_record_uc_handle();
                if let Some(uc) = emu.try_uc_mut() {
                    let _ = uc.remove_hook(primary_hook);
                }
                emu.vfs_mut().set_tt_bus(None);
                if let Some(slot) = wrapped_jni_slot {
                    if let Some(orig) = slot.borrow_mut().take() {
                        emu.jni_mut().swap_handler(orig);
                    }
                }
                return Err(err);
            }
        }

        // 刷清全部可执行 VMA（含手动映射/JIT 页）的 TB 缓存，确保新挂载的录制 Hook 立即生效
        if let Some(uc) = emu.try_uc_mut() {
            flush_exec_vma_caches(uc);
        }

        Ok(Self {
            config,
            bus,
            tape,
            linker_snapshot,
            last_kf_insn,
            next_kf_insn,
            primary_hook,
            tail_code_hook,
            use_code_hook,
            tail_code_active,
            wrapped_jni_slot,
        })
    }

    pub fn refresh_linker(&self, linker: &LinkerTapeState) {
        if let Ok(mut lk) = self.linker_snapshot.lock() {
            *lk = linker.clone();
        }
    }

    /// 连续多次 `call_address` 间自动捕获调用边界关键帧（保留新的 `PC`/`SP`/`LR`/`X0..X7` 与宿主侧写入）
    pub fn record_call_boundary(
        &self,
        engine: &CpuEngine<EmuState>,
        cpu_layout: &CpuContext,
        linker: &DynamicLinker,
    ) -> EmuResult<()> {
        let cur = self.bus.flush_pending_via_uc_handle(true);
        let lk = linker.export_tape_state();
        self.refresh_linker(&lk);
        let regs = capture_generic_context(engine)?;
        let data = engine.get_data();
        let vmas = data.mem.regions().cloned().collect();
        let mut nonzero_pages = BTreeMap::new();
        let mut page_buf = [0u8; 4096];
        for &page_addr in data.mem.mapped_pages() {
            engine.mem_read(page_addr, &mut page_buf)?;
            if !is_zero_page(&page_buf) {
                nonzero_pages.insert(page_addr, page_buf);
            }
        }
        let state = TapeFullState {
            regs,
            cpu_layout: *cpu_layout,
            vmas,
            heap: data.mem.heap_ref().clone(),
            brk_cursor: data.mem.brk_cursor(),
            mmap_cursor: data.mem.mmap_cursor(),
            host_scratch: data.mem.host_scratch_ref().clone(),
            freeze_layout: data.mem.is_layout_frozen(),
            nonzero_pages,
            linker: lk,
            trampolines: data.trampolines.export_tape_state(),
            jni: data.jni.export_tape_state(),
            vfs: data.vfs.export_tape_state(),
        };
        let mut tg = self
            .tape
            .lock()
            .map_err(|_| EmuError::Backend("时间旅行录制磁带锁损坏".to_string()))?;
        if let Some(t) = tg.as_mut() {
            let idx = t.len() as u32;
            let mut meta = TapeMeta::new(idx, format!("call_boundary_{cur}"), "unicorn");
            meta.insn_count = cur;
            t.push_delta(meta, state)?;
            self.bus.mark_keyframe_event_offset(cur);
            self.last_kf_insn.store(cur, Ordering::Relaxed);
            if self.config.keyframe_interval > 0 {
                self.next_kf_insn.store(
                    cur.saturating_add(self.config.keyframe_interval),
                    Ordering::Relaxed,
                );
            }
        }
        Ok(())
    }

    /// `emu_start` 正常返回（`RET_MAGIC_ADDR` / `ManualStop` / `max_instructions` / 协程让出）时
    /// 立即按当前 `PC` 冲刷并清空待决 TB，避免后续调用覆写 `PC` 后将上一调用未执行的尾部指令误提交。
    pub fn on_emu_exit(&self) {
        self.bus.flush_pending_via_uc_handle(true);
    }

    /// Guest 指令执行过程中发生异常（崩溃）时精准校正指令计数，消除幽灵 `end_insn`
    pub fn on_guest_crash(&self) {
        if self.use_code_hook || self.tail_code_active.load(Ordering::Relaxed) {
            self.bus.dec_insn_on_crash();
        } else {
            self.bus.flush_pending_via_uc_handle(true);
        }
    }

    pub fn bookmark(&self, label: impl Into<String>) -> u64 {
        self.bus.add_bookmark(label.into())
    }

    pub fn recorded_insns(&self) -> u64 {
        self.bus.flush_pending_via_uc_handle(false)
    }

    /// 结束录制、卸载 Hook、还原原 `JniHandler` 并写入完整 `.rtape` 时间旅行磁带文件
    pub fn finish(self, emu: &mut AndroidEmulator, path: impl AsRef<Path>) -> EmuResult<TapeSummary> {
        // 0. 精准冲刷尚未提交的末尾 TB（根据当前 PC 决定完整提交或 mid-TB 截断）
        if let Ok(pc) = emu.cpu().reg_read(RegisterARM64::PC) {
            self.bus.sync_pending_with_pc(pc, true);
        } else {
            self.bus.commit_full_pending();
        }
        self.bus.clear_record_uc_handle();

        // 1. 卸载录制 Hook 与 VFS 总线，仅当 RecordJniHandler 仍挂载时还原原 JniHandler
        if let Some(uc) = emu.try_uc_mut() {
            let _ = uc.remove_hook(self.primary_hook);
            if let Some(tail_id) = self.tail_code_hook.lock().ok().and_then(|mut g| g.take()) {
                let _ = uc.remove_hook(tail_id);
            }
        }
        emu.vfs_mut().set_tt_bus(None);
        if let Some(slot) = self.wrapped_jni_slot.as_ref() {
            if Rc::strong_count(slot) > 1 {
                if let Some(orig) = slot.borrow_mut().take() {
                    emu.jni_mut().swap_handler(orig);
                }
            }
        }

        // 2. 取出内存磁带（若期间未执行任何指令，直接以当前态作为 0 指令 BASE）
        let end_insn = self.bus.cur_insn();
        let maybe_tape = self
            .tape
            .lock()
            .map_err(|_| EmuError::Backend("时间旅行录制磁带锁损坏".to_string()))?
            .take();
        let mut tape = match maybe_tape {
            Some(t) => t,
            None => {
                let state = emu.capture_tape_state()?;
                let mut meta = TapeMeta::new(0, "tt_base", "unicorn");
                meta.insn_count = 0;
                self.bus.mark_keyframe_event_offset(0);
                Tape::from_base(meta, state)
            }
        };

        // 3. 若终点指令数大于最后一帧关键帧，追加终点增量关键帧（加速跳到末尾与反向追踪！）
        let last_kf = tape
            .keyframe_insn(tape.len().saturating_sub(1))
            .unwrap_or(0);
        if end_insn > last_kf {
            let end_state = emu.capture_tape_state()?;
            let idx = tape.len() as u32;
            let mut meta = TapeMeta::new(idx, format!("tt_end_{end_insn}"), "unicorn");
            meta.insn_count = end_insn;
            tape.push_delta(meta, end_state)?;
            self.bus.mark_keyframe_event_offset(end_insn);
        }

        // 4. 写入 CHUNK_EVENT_LOG (Tag=3) 并原子落盘
        let ev_log = self.bus.export_event_log(&self.config);
        tape.set_event_log(Some(ev_log));
        tape.save_file(path)
    }
}
