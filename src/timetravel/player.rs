use std::collections::{BTreeMap, HashSet, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use unicorn_engine::unicorn_const::MemType;
use unicorn_engine::RegisterARM64;

use crate::backend::{capture_generic_context, BackendKind, BackendWithData, CpuBackend};
use crate::cpu::RET_MAGIC_ADDR;
use crate::emulator::AndroidEmulator;
use crate::error::{EmuError, EmuResult};
use crate::loader::trampoline::TrampolineTapeState;
use crate::os::vfs::VfsTapeState;
use crate::snapshot::EmuSnapshot;
use crate::tape::{Tape, TapeEventLog, TapeFullState};

use super::event_bus::EventLogBus;
use super::jni_handlers::ReplayJniHandler;
use super::types::{
    flush_exec_vma_caches, is_single_insn_trampoline_slot, TimeTravelStop, WatchHit, WatchKind,
    Watchpoint, BLOCK_HOOK_MAX_TB_INSNS,
};

// ============================================================================
// 时间旅行离线回放与反向调试引擎（TimeTravelPlayer）
// ============================================================================

struct MicroSnapshot {
    insn: u64,
    event_cursor: usize,
    layout_epoch: u64,
    emu_snap: EmuSnapshot,
    vfs: VfsTapeState,
    trampolines: TrampolineTapeState,
}

const MAX_KEYFRAME_CACHE: usize = 8;
const MAX_MICRO_SNAPSHOTS: usize = 32;

/// `.rtape` 二期时间旅行播放器（支持精确 `seek_insn`、单步前进/回退、`continue_backward` 与反向观察点）
pub struct TimeTravelPlayer {
    pub(super) tape: Tape,
    pub(super) event_log: Arc<TapeEventLog>,
    pub(super) bus: Arc<EventLogBus>,
    pub(super) emu: AndroidEmulator,
    pub(super) cur_insn: u64,
    /// LRU 物化关键帧缓存：`(keyframe_idx, TapeFullState)`
    kf_cache: VecDeque<(usize, TapeFullState)>,
    /// 轻量微快照环：让连续 `step_backward(1)` / GDB `rs` 降至 <0.1ms
    micro_ring: VecDeque<MicroSnapshot>,
    /// 是否已切出录制轨道进入实时分叉执行
    live_forked: bool,
}

impl TimeTravelPlayer {
    /// 从磁盘 `.rtape` 文件打开时间旅行会话（自动恢复至 `insn = start_insn`）
    pub fn open(path: impl AsRef<Path>) -> EmuResult<Self> {
        let tape = Tape::load_file(path)?;
        Self::from_tape(tape)
    }

    /// 从已加载的 `Tape` 构建时间旅行会话
    pub fn from_tape(tape: Tape) -> EmuResult<Self> {
        let event_log = tape.event_log_arc().ok_or_else(|| {
            EmuError::Backend(
                "该 .rtape 文件不包含二期时间旅行事件日志（CHUNK_EVENT_LOG），请先使用 start_time_travel_record / emu.record.start 录制"
                    .to_string(),
            )
        })?;
        let bus = Arc::new(EventLogBus::new_replay(Arc::clone(&event_log)));
        let mut emu = AndroidEmulator::builder()
            .backend(BackendKind::Unicorn)
            .jni_handler(Box::new(ReplayJniHandler::new(Arc::clone(&bus))))
            .build()?;
        emu.vfs_mut().set_tt_bus(Some(Arc::clone(&bus)));
        // 离线只读宿主机文件映射直接挂载到专用只读区（不污染 overlay_files / overlay_dirs）
        emu.vfs_mut()
            .set_replay_host_files(event_log.host_files.iter().cloned().collect());

        let start_insn = event_log.start_insn;
        let mut player = Self {
            tape,
            event_log,
            bus,
            emu,
            cur_insn: start_insn,
            kf_cache: VecDeque::with_capacity(MAX_KEYFRAME_CACHE),
            micro_ring: VecDeque::with_capacity(MAX_MICRO_SNAPSHOTS),
            live_forked: false,
        };
        player.restore_keyframe(0)?;
        Ok(player)
    }

    pub fn tape(&self) -> &Tape {
        &self.tape
    }

    pub fn event_log(&self) -> &TapeEventLog {
        &self.event_log
    }

    pub fn emu(&self) -> &AndroidEmulator {
        &self.emu
    }

    pub fn emu_mut(&mut self) -> &mut AndroidEmulator {
        &mut self.emu
    }

    pub fn current_insn(&self) -> u64 {
        self.cur_insn
    }

    pub fn start_insn(&self) -> u64 {
        self.event_log.start_insn
    }

    pub fn total_insns(&self) -> u64 {
        self.event_log.end_insn
    }

    pub fn bookmarks(&self) -> &[(u64, String)] {
        &self.event_log.bookmarks
    }

    pub fn is_live_forked(&self) -> bool {
        self.live_forked
    }

    /// 显式切换为实时分叉模式（允许修改寄存器/内存并脱离录制历史继续探索）
    pub fn enter_live_fork(&mut self) {
        self.live_forked = true;
        self.bus.set_live_fork(true);
        self.micro_ring.clear();
    }

    /// 从 LRU 缓存获取或物化指定关键帧 `kf_idx`
    fn get_keyframe_state(&mut self, kf_idx: usize) -> EmuResult<TapeFullState> {
        if let Some(pos) = self.kf_cache.iter().position(|(i, _)| *i == kf_idx) {
            let entry = self.kf_cache.remove(pos).unwrap();
            let cloned = entry.1.clone();
            self.kf_cache.push_back(entry);
            return Ok(cloned);
        }
        let (_, state) = self.tape.materialize_index(kf_idx)?;
        if self.kf_cache.len() >= MAX_KEYFRAME_CACHE {
            self.kf_cache.pop_front();
        }
        self.kf_cache.push_back((kf_idx, state.clone()));
        Ok(state)
    }

    /// 恢复至关键帧 `kf_idx`，并同步精确事件游标（自动清空旧窗口微快照环）
    pub(super) fn restore_keyframe(&mut self, kf_idx: usize) -> EmuResult<()> {
        let kf_insn = self.tape.keyframe_insn(kf_idx).unwrap_or(0);
        let state = self.get_keyframe_state(kf_idx)?;
        // 必须先退出 LiveFork 再调用 apply_tape_state，确保 restore_tape_state 按确定性回放路径保留 BCLK 与离线 sysroot 语义
        let was_forked = self.live_forked;
        self.bus.set_live_fork(false);
        if let Err(e) = self.emu.apply_tape_state(state) {
            self.bus.set_live_fork(was_forked);
            return Err(e);
        }
        let ev_cursor = self.bus.event_cursor_for_keyframe(kf_insn);
        self.bus.set_cur_insn(kf_insn);
        self.bus.set_replay_cursor(ev_cursor);
        self.live_forked = false;
        self.cur_insn = kf_insn;
        self.micro_ring.clear();
        Ok(())
    }

    /// 尝试从微快照环恢复最接近且 `<= target_insn` 的内存微快照（严格校验 `layout_epoch`，失败安全回退关键帧）
    fn try_restore_micro_snapshot(&mut self, target_insn: u64, min_insn: u64) -> EmuResult<bool> {
        let best_pos = self
            .micro_ring
            .iter()
            .enumerate()
            .filter(|(_, m)| m.insn >= min_insn && m.insn <= target_insn)
            .max_by_key(|(_, m)| m.insn)
            .map(|(i, _)| i);
        let Some(idx) = best_pos else {
            return Ok(false);
        };
        let cur_epoch = self.emu.cpu().get_data().mem.layout_epoch();
        if self.micro_ring[idx].layout_epoch != cur_epoch {
            return Ok(false);
        }
        let vfs_state = self.micro_ring[idx].vfs.clone();
        let tramp_state = self.micro_ring[idx].trampolines.clone();
        let insn = self.micro_ring[idx].insn;
        let ev_cursor = self.micro_ring[idx].event_cursor;

        if self
            .emu
            .restore_snapshot(&self.micro_ring[idx].emu_snap)
            .is_err()
        {
            return Ok(false);
        }
        // 先退出 LiveFork 再调用 restore_tape_state，避免 is_tt_replaying() 返回 false 导致 boot_clock_ns/sysroot_mounts 误走实钟分支
        let was_forked = self.live_forked;
        self.bus.set_live_fork(false);
        {
            let d = self.emu.cpu_mut().get_data_mut();
            d.vfs.restore_tape_state(vfs_state);
            d.manual_stop = false;
            d.tt_stopped_at_pc = false;
        }
        {
            let mem = std::mem::replace(
                &mut self.emu.cpu_mut().get_data_mut().mem,
                crate::memory::MemoryManager::new(0, 0),
            );
            let mut tramps = std::mem::take(&mut self.emu.cpu_mut().get_data_mut().trampolines);
            let res = tramps.restore_tape_state_and_rewrite(self.emu.cpu_mut(), &mem, tramp_state);
            let d = self.emu.cpu_mut().get_data_mut();
            d.mem = mem;
            d.trampolines = tramps;
            if res.is_err() {
                self.bus.set_live_fork(was_forked);
                return Ok(false);
            }
        }
        self.bus.set_cur_insn(insn);
        self.bus.set_replay_cursor(ev_cursor);
        self.live_forked = false;
        self.cur_insn = insn;
        Ok(true)
    }

    fn capture_micro_snapshot(&mut self) {
        if let Ok(emu_snap) = self.emu.capture_snapshot() {
            let d = self.emu.cpu().get_data();
            let ms = MicroSnapshot {
                insn: self.cur_insn,
                event_cursor: self.bus.replay_cursor(),
                layout_epoch: d.mem.layout_epoch(),
                emu_snap,
                vfs: d.vfs.export_tape_state(),
                trampolines: d.trampolines.export_tape_state(),
            };
            // 按 insn 去重，防止重复 seek 用同指令快照挤占微快照环
            if let Some(pos) = self.micro_ring.iter().position(|m| m.insn == self.cur_insn) {
                self.micro_ring[pos] = ms;
                return;
            }
            if self.micro_ring.len() >= MAX_MICRO_SNAPSHOTS {
                self.micro_ring.pop_front();
            }
            self.micro_ring.push_back(ms);
        }
    }

    /// 精确前向确定性重放到 `target_insn`（要求 `target_insn >= self.cur_insn`）
    fn replay_forward_to(&mut self, target_insn: u64, capture_micro_at: &[u64]) -> EmuResult<()> {
        if target_insn <= self.cur_insn {
            return Ok(());
        }
        // 分段在指定的微快照锚点处停下留档，加速后续连续 rs 单步回退
        let mut stops: Vec<u64> = capture_micro_at
            .iter()
            .copied()
            .filter(|&s| s > self.cur_insn && s < target_insn)
            .collect();
        stops.sort_unstable();
        stops.dedup();
        stops.push(target_insn);

        for stop_at in stops {
            self.run_replay_until(stop_at)?;
            if stop_at < target_insn {
                self.capture_micro_snapshot();
            }
        }
        Ok(())
    }

    /// 底层 Unicorn 确定性重放循环：从当前 `cur_insn` 精准执行到 `stop_insn`（自动跨越多次调用边界）
    ///
    /// 当剩余步距大于 `BLOCK_HOOK_MAX_TB_INSNS` (512) 且无活跃 Tracer 时，先以 `UC_HOOK_BLOCK` 块级快进，
    /// 遇可能跨越 `stop_insn` 的边界块提前刹停并交由精确 `UC_HOOK_CODE` 补齐最后 `< 512` 条指令。
    fn run_replay_until(&mut self, stop_insn: u64) -> EmuResult<()> {
        while self.cur_insn < stop_insn {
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
                        "时间旅行重放提前返回到 RET_MAGIC_ADDR @ insn={} (target={stop_insn})",
                        self.cur_insn
                    )));
                }
            }

            let remaining = stop_insn - self.cur_insn;
            if remaining > BLOCK_HOOK_MAX_TB_INSNS && !self.emu.is_tracing_active() {
                let before_insn = self.cur_insn;
                let reached = self.run_replay_block_sprint(pc, stop_insn)?;
                if reached || self.cur_insn >= stop_insn {
                    break;
                }
                if self.cur_insn > before_insn {
                    continue;
                }
                // 防御性兜底：若块级快进未推进指令计数（不可能于正常 TCG_MAX_INSNS<=512 发生），立即退回精确单步
                pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
                if pc == RET_MAGIC_ADDR {
                    continue;
                }
            }

            if self.run_replay_exact_code(pc, stop_insn)? || self.cur_insn >= stop_insn {
                break;
            }
        }
        Ok(())
    }

    /// 块级快速确定性重放（`UC_HOOK_BLOCK`）：永不越过 `stop_insn`，在边界块入口前精准刹停
    fn run_replay_block_sprint(&mut self, pc: u64, stop_insn: u64) -> EmuResult<bool> {
        self.bus.clear_pending();
        let bus_h = Arc::clone(&self.bus);
        let stopped_by_hook = Arc::new(AtomicBool::new(false));
        let stopped_h = Arc::clone(&stopped_by_hook);
        let hook_id = {
            let uc = self
                .emu
                .try_uc_mut()
                .ok_or_else(|| EmuError::Backend("时间旅行回放仅支持 Unicorn 后端".to_string()))?;
            uc.get_data_mut().tt_stopped_at_pc = false;
            let id = uc
                .add_block_hook(0, u64::MAX, move |uc, addr, size| {
                    if addr == RET_MAGIC_ADDR {
                        bus_h.commit_full_pending();
                        return;
                    }
                    let cur = bus_h.commit_full_pending();
                    if size == 0 {
                        return;
                    }
                    let n_insns = (size as u64) >> 2;
                    if cur >= stop_insn || cur.saturating_add(n_insns) > stop_insn {
                        stopped_h.store(true, Ordering::Relaxed);
                        uc.get_data_mut().tt_stopped_at_pc = true;
                        let _ = uc.emu_stop();
                        return;
                    }
                    if n_insns == 1 && is_single_insn_trampoline_slot(uc, addr) {
                        bus_h.fetch_add_insn();
                    } else if n_insns > 0 {
                        bus_h.set_pending_block(addr, addr.saturating_add(size as u64));
                    }
                })
                .map_err(|e| EmuError::Backend(format!("挂载时间旅行块级回放 Hook 失败: {e:?}")))?;
            flush_exec_vma_caches(uc);
            id
        };

        let (res, unhandled_intr) = {
            let uc = self.emu.try_uc_mut().expect("Unicorn backend");
            {
                let d = uc.get_data_mut();
                d.vfs.unhandled_intr = None;
                d.tracer.clear_pending_fast_block();
                d.tracer.mark_regs_dirty();
                d.tracer.invalidate_insn_cache();
            }
            let r = uc.emu_start(pc, RET_MAGIC_ADDR, 0, 0);
            let handle = uc.get_handle();
            if let Ok(end_pc) = uc.reg_read(RegisterARM64::PC) {
                self.bus.sync_pending_with_pc(end_pc, true);
            } else {
                self.bus.commit_full_pending();
            }
            let _ = uc.remove_hook(hook_id);
            let d = uc.get_data_mut();
            d.tt_stopped_at_pc = false;
            let unhandled = d.vfs.unhandled_intr.take();
            let is_fault =
                (r.is_err() && !stopped_by_hook.load(Ordering::Relaxed)) || unhandled.is_some();
            d.tracer.flush_pending_at_emu_exit(handle, is_fault);
            d.tracer.mark_regs_dirty();
            (r, unhandled)
        };
        self.cur_insn = self.bus.cur_insn();
        if let Some((intno, fault_pc)) = unhandled_intr {
            return Err(EmuError::Backend(format!(
                "时间旅行块级重放未处理异常 @ insn={} (target={stop_insn}): UNHANDLED_EXCP intno={intno} at 0x{fault_pc:016x}",
                self.cur_insn
            )));
        }
        if let Err(err) = res {
            if !stopped_by_hook.load(Ordering::Relaxed) {
                return Err(EmuError::Backend(format!(
                    "时间旅行块级重放异常 @ insn={} (target={stop_insn}): {err:?}",
                    self.cur_insn
                )));
            }
        }
        Ok(self.cur_insn >= stop_insn)
    }

    /// 精确逐指令确定性重放（`UC_HOOK_CODE`）：用于小步距及块级快进后的尾部精确停靠
    fn run_replay_exact_code(&mut self, pc: u64, stop_insn: u64) -> EmuResult<bool> {
        self.bus.clear_pending();
        let bus_h = Arc::clone(&self.bus);
        let stopped_by_hook = Arc::new(AtomicBool::new(false));
        let stopped_h = Arc::clone(&stopped_by_hook);
        let hook_id = {
            let uc = self
                .emu
                .try_uc_mut()
                .ok_or_else(|| EmuError::Backend("时间旅行回放仅支持 Unicorn 后端".to_string()))?;
            uc.get_data_mut().tt_stopped_at_pc = false;
            uc.add_code_hook(0, u64::MAX, move |uc, addr, _size| {
                if addr == RET_MAGIC_ADDR {
                    return;
                }
                let cur = bus_h.cur_insn();
                if cur >= stop_insn {
                    stopped_h.store(true, Ordering::Relaxed);
                    uc.get_data_mut().tt_stopped_at_pc = true;
                    let _ = uc.emu_stop();
                    return;
                }
                bus_h.fetch_add_insn();
            })
            .map_err(|e| EmuError::Backend(format!("挂载时间旅行回放 Hook 失败: {e:?}")))?
        };

        // 保证回放 code_hook 严格先于 HLE/JNI 跳板 Hook 执行，防止在跳板边界停驻时双重执行
        if let Err(err) = self.emu.move_builtin_code_hooks_to_tail() {
            if let Some(uc) = self.emu.try_uc_mut() {
                let _ = uc.remove_hook(hook_id);
            }
            return Err(err);
        }

        let (res, unhandled_intr) = {
            let uc = self.emu.try_uc_mut().expect("Unicorn backend");
            {
                let d = uc.get_data_mut();
                d.vfs.unhandled_intr = None;
                d.tracer.clear_pending_fast_block();
                d.tracer.mark_regs_dirty();
                d.tracer.invalidate_insn_cache();
            }
            let r = uc.emu_start(pc, RET_MAGIC_ADDR, 0, 0);
            let handle = uc.get_handle();
            let _ = uc.remove_hook(hook_id);
            let d = uc.get_data_mut();
            d.tt_stopped_at_pc = false;
            let unhandled = d.vfs.unhandled_intr.take();
            let is_fault =
                (r.is_err() && !stopped_by_hook.load(Ordering::Relaxed)) || unhandled.is_some();
            d.tracer.flush_pending_at_emu_exit(handle, is_fault);
            d.tracer.mark_regs_dirty();
            (r, unhandled)
        };
        self.cur_insn = self.bus.cur_insn();
        if let Some((intno, fault_pc)) = unhandled_intr {
            return Err(EmuError::Backend(format!(
                "时间旅行重放未处理异常 @ insn={} (target={stop_insn}): UNHANDLED_EXCP intno={intno} at 0x{fault_pc:016x}",
                self.cur_insn
            )));
        }
        if let Err(err) = res {
            if !stopped_by_hook.load(Ordering::Relaxed) {
                return Err(EmuError::Backend(format!(
                    "时间旅行重放异常 @ insn={} (target={stop_insn}): {err:?}",
                    self.cur_insn
                )));
            }
        }
        Ok(stopped_by_hook.load(Ordering::Relaxed) || self.cur_insn >= stop_insn)
    }

    /// 瞬间定位到任意目标指令 `target_insn`（自动选取最佳关键帧/微快照/增量前向路径）
    pub fn seek_insn(&mut self, target_insn: u64) -> EmuResult<TimeTravelStop> {
        self.seek_insn_internal(target_insn, true)
    }

    pub(super) fn seek_insn_internal(
        &mut self,
        target_insn: u64,
        capture_micro_anchors: bool,
    ) -> EmuResult<TimeTravelStop> {
        let clamped = target_insn.clamp(self.event_log.start_insn, self.event_log.end_insn);
        if !self.live_forked && clamped == self.cur_insn {
            let pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
            return Ok(TimeTravelStop::Step {
                insn: self.cur_insn,
                pc,
            });
        }

        let kf_idx = self.tape.nearest_keyframe_index(clamped);
        let kf_insn = self.tape.keyframe_insn(kf_idx).unwrap_or(0);

        // 判断是否可以直接从当前状态小幅前向重放
        let can_continue_from_cur =
            !self.live_forked && clamped > self.cur_insn && self.cur_insn >= kf_insn;

        if !can_continue_from_cur {
            // 若在微快照环中找到比关键帧更近的状态，优先用微快照 (<0.1ms!)
            let used_micro = if !self.live_forked && clamped > kf_insn {
                self.try_restore_micro_snapshot(clamped, kf_insn)?
            } else {
                false
            };
            if !used_micro {
                self.restore_keyframe(kf_idx)?;
            }
        }

        // 若目标距离当前大于 8 条指令且需要微快照，在末尾留下密集锚点，让接下来的连续 `rs` 几乎零延迟
        let anchors: Vec<u64> =
            if capture_micro_anchors && clamped.saturating_sub(self.cur_insn) > 8 {
                [64u64, 32, 16, 8, 4, 2]
                    .iter()
                    .filter_map(|&off| clamped.checked_sub(off))
                    .filter(|&a| a > self.cur_insn)
                    .collect()
            } else {
                Vec::new()
            };
        self.replay_forward_to(clamped, &anchors)?;

        let pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
        Ok(TimeTravelStop::Step {
            insn: self.cur_insn,
            pc,
        })
    }

    /// 跳转到命名书签
    pub fn seek_bookmark(&mut self, label: &str) -> EmuResult<TimeTravelStop> {
        let target = self
            .event_log
            .bookmarks
            .iter()
            .rev()
            .find(|(_, l)| l == label)
            .map(|(ins, _)| *ins)
            .ok_or_else(|| EmuError::Backend(format!("时间轴中未找到书签 `{label}`")))?;
        self.seek_insn(target)
    }

    /// 单步前向执行 `steps` 条指令（`steps == 0` 返回当前位置，不移动）
    pub fn step_forward(&mut self, steps: u64) -> EmuResult<TimeTravelStop> {
        if steps == 0 {
            return self.seek_insn(self.cur_insn);
        }
        if self.cur_insn >= self.event_log.end_insn {
            let pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
            return Ok(TimeTravelStop::LogEnd {
                insn: self.cur_insn,
                pc,
            });
        }
        let target = self.cur_insn.saturating_add(steps);
        if target >= self.event_log.end_insn {
            self.seek_insn(self.event_log.end_insn)?;
            let pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
            return Ok(TimeTravelStop::Step {
                insn: self.cur_insn,
                pc,
            });
        }
        self.seek_insn(target)
    }

    /// 单步回退 `steps` 条指令（对应 GDB `bs` / `rsi`；`steps == 0` 返回当前位置）
    pub fn step_backward(&mut self, steps: u64) -> EmuResult<TimeTravelStop> {
        if steps == 0 {
            return self.seek_insn(self.cur_insn);
        }
        if self.cur_insn <= self.event_log.start_insn {
            if self.live_forked {
                self.seek_insn(self.event_log.start_insn)?;
            }
            let pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
            return Ok(TimeTravelStop::LogBegin {
                insn: self.cur_insn,
                pc,
            });
        }
        let target = self
            .cur_insn
            .saturating_sub(steps)
            .max(self.event_log.start_insn);
        self.seek_insn(target)
    }

    /// 前向继续执行直到命中下一个断点、内存观察点或录制历史终点
    ///
    /// 符合 GDB RSP 正向语义：
    /// - 断点停在命中指令执行前（`insn`）；
    /// - 观察点停在命中指令执行后（`insn + 1`），此时新值已写入内存便于 GDB 对比 Old/New value。
    pub fn continue_forward(
        &mut self,
        breakpoints: &HashSet<u64>,
        watchpoints: &[Watchpoint],
    ) -> EmuResult<TimeTravelStop> {
        if self.live_forked {
            return Err(EmuError::Backend(
                "当前处于 Live Fork 模式，请先 seek/step_backward 回到录制轨道或使用实时继续"
                    .to_string(),
            ));
        }
        if self.cur_insn >= self.event_log.end_insn {
            let pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
            return Ok(TimeTravelStop::LogEnd {
                insn: self.cur_insn,
                pc,
            });
        }
        if breakpoints.is_empty() && watchpoints.is_empty() {
            self.seek_insn(self.event_log.end_insn)?;
            let pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
            return Ok(TimeTravelStop::LogEnd {
                insn: self.cur_insn,
                pc,
            });
        }
        let start_insn = self.cur_insn;
        let end_insn = self.event_log.end_insn;
        let hit = self.scan_window(start_insn, end_insn, breakpoints, watchpoints, true)?;
        match hit {
            Some(stop) => {
                match stop {
                    TimeTravelStop::Breakpoint { insn, .. } => {
                        self.seek_insn(insn)?;
                    }
                    TimeTravelStop::Watchpoint { insn, .. } => {
                        // 正向观察点停在执行完该访存指令后的边界（insn + 1），使 GDB 读内存立即看到新值
                        let post_insn = insn.saturating_add(1).min(end_insn);
                        self.seek_insn(post_insn)?;
                    }
                    _ => {}
                }
                Ok(stop)
            }
            None => {
                self.seek_insn(end_insn)?;
                let pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
                Ok(TimeTravelStop::LogEnd {
                    insn: self.cur_insn,
                    pc,
                })
            }
        }
    }

    /// 反向继续执行（对应 GDB `bc` / `rc`）：按关键帧窗口倒序扫描，精准停在 `< cur_insn` 的最后一次断点或观察点命中处
    pub fn continue_backward(
        &mut self,
        breakpoints: &HashSet<u64>,
        watchpoints: &[Watchpoint],
    ) -> EmuResult<TimeTravelStop> {
        if self.cur_insn <= self.event_log.start_insn {
            if self.live_forked {
                self.seek_insn(self.event_log.start_insn)?;
            }
            let pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
            return Ok(TimeTravelStop::LogBegin {
                insn: self.cur_insn,
                pc,
            });
        }
        if breakpoints.is_empty() && watchpoints.is_empty() {
            self.seek_insn(self.event_log.start_insn)?;
            let pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
            return Ok(TimeTravelStop::LogBegin {
                insn: self.cur_insn,
                pc,
            });
        }

        let mut window_end = self.cur_insn; // 搜索区间 [kf_insn, window_end)
        let mut kf_idx = self
            .tape
            .nearest_keyframe_index(window_end.saturating_sub(1));

        loop {
            let kf_insn = self.tape.keyframe_insn(kf_idx).unwrap_or(0);
            self.restore_keyframe(kf_idx)?;
            let last_hit =
                self.scan_window(kf_insn, window_end, breakpoints, watchpoints, false)?;
            if let Some(stop) = last_hit {
                let target_insn = match stop {
                    TimeTravelStop::Breakpoint { insn, .. }
                    | TimeTravelStop::Watchpoint { insn, .. } => insn,
                    _ => kf_insn,
                };
                self.seek_insn(target_insn)?;
                return Ok(stop);
            }
            if kf_idx == 0 || kf_insn <= self.event_log.start_insn {
                self.seek_insn(self.event_log.start_insn)?;
                let pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
                return Ok(TimeTravelStop::LogBegin {
                    insn: self.cur_insn,
                    pc,
                });
            }
            window_end = kf_insn;
            kf_idx -= 1;
        }
    }

    /// 在当前状态（要求 `self.cur_insn == win_start`）上扫描 `[win_start, win_end)` 区间内的断点/观察点命中。
    /// - `stop_at_first = true`（前向 `continue`）：跳过 `win_start` 自身断点（不跳过观察点），命中观察点后待该指令执行完在下一条指令边界停下；
    /// - `stop_at_first = false`（反向 `continue`）：扫完整段区间并保留最后一次命中（`insn < win_end`）。
    fn scan_window(
        &mut self,
        win_start: u64,
        win_end: u64,
        breakpoints: &HashSet<u64>,
        watchpoints: &[Watchpoint],
        stop_at_first: bool,
    ) -> EmuResult<Option<TimeTravelStop>> {
        if win_end <= win_start {
            return Ok(None);
        }
        let hit_slot: Arc<Mutex<Option<TimeTravelStop>>> = Arc::new(Mutex::new(None));
        let hit_found = Arc::new(AtomicBool::new(false));
        let stop_before_next_insn = Arc::new(AtomicBool::new(false));

        while self.cur_insn < win_end {
            if stop_at_first && hit_found.load(Ordering::Relaxed) {
                break;
            }
            let mut pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
            if pc == RET_MAGIC_ADDR {
                if let Some(cb_idx) = self.tape.call_boundary_keyframe_at(self.cur_insn) {
                    self.restore_keyframe(cb_idx)?;
                    pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
                    if pc == RET_MAGIC_ADDR {
                        break;
                    }
                } else {
                    break;
                }
            }

            let bus_h = Arc::clone(&self.bus);
            let bps = breakpoints.clone();
            let wps = watchpoints.to_vec();
            let hit_code = Arc::clone(&hit_slot);
            let hit_mem = Arc::clone(&hit_slot);
            let found_code = Arc::clone(&hit_found);
            let found_mem = Arc::clone(&hit_found);
            let stop_next_code = Arc::clone(&stop_before_next_insn);
            let stop_next_mem = Arc::clone(&stop_before_next_insn);
            let stopped_by_hook = Arc::new(AtomicBool::new(false));
            let stopped_code = Arc::clone(&stopped_by_hook);
            let cur_pc_slot = Arc::new(AtomicU64::new(0));
            let cur_pc_code = Arc::clone(&cur_pc_slot);
            let cur_pc_mem = Arc::clone(&cur_pc_slot);

            let (code_hook, mem_hook) = {
                let uc = self.emu.try_uc_mut().ok_or_else(|| {
                    EmuError::Backend("时间旅行扫描仅支持 Unicorn 后端".to_string())
                })?;
                uc.get_data_mut().tt_stopped_at_pc = false;

                let code_hook = uc
                    .add_code_hook(0, u64::MAX, move |uc, addr, _size| {
                        if addr == RET_MAGIC_ADDR {
                            return;
                        }
                        if stop_at_first && stop_next_code.load(Ordering::Relaxed) {
                            stopped_code.store(true, Ordering::Relaxed);
                            uc.get_data_mut().tt_stopped_at_pc = true;
                            let _ = uc.emu_stop();
                            return;
                        }
                        let cur = bus_h.cur_insn();
                        if cur >= win_end {
                            stopped_code.store(true, Ordering::Relaxed);
                            uc.get_data_mut().tt_stopped_at_pc = true;
                            let _ = uc.emu_stop();
                            return;
                        }
                        cur_pc_code.store(addr, Ordering::Relaxed);
                        let skip_start_bp = stop_at_first && cur == win_start;
                        if !skip_start_bp && bps.contains(&addr) {
                            if !stop_at_first || !found_code.swap(true, Ordering::Relaxed) {
                                if let Ok(mut g) = hit_code.lock() {
                                    *g = Some(TimeTravelStop::Breakpoint {
                                        insn: cur,
                                        pc: addr,
                                    });
                                }
                            }
                            if stop_at_first {
                                stopped_code.store(true, Ordering::Relaxed);
                                uc.get_data_mut().tt_stopped_at_pc = true;
                                let _ = uc.emu_stop();
                                return;
                            }
                        }
                        bus_h.fetch_add_insn();
                    })
                    .map_err(|e| {
                        EmuError::Backend(format!("挂载窗口扫描 code_hook 失败: {e:?}"))
                    })?;

                let mem_hook = if !wps.is_empty() {
                    let bus_m = Arc::clone(&self.bus);
                    match uc.add_mem_hook(
                        unicorn_engine::unicorn_const::HookType::MEM_READ
                            | unicorn_engine::unicorn_const::HookType::MEM_WRITE,
                        0,
                        u64::MAX,
                        move |_uc, mem_type, access_addr, size, value| {
                            let is_write = matches!(mem_type, MemType::WRITE);
                            // cur_insn 已在 code_hook 中 +1，因此当前正在执行的指令索引是 cur_insn - 1
                            let insn = bus_m.cur_insn().saturating_sub(1);
                            if insn >= win_end {
                                return true;
                            }
                            for wp in &wps {
                                if wp.matches(access_addr, size, is_write) {
                                    if stop_at_first && found_mem.swap(true, Ordering::Relaxed) {
                                        return true;
                                    }
                                    let pc = cur_pc_mem.load(Ordering::Relaxed);
                                    // 上报给 GDB 的地址必须落在 [wp.addr, wp.addr + wp.len) 内
                                    let reported_addr = access_addr.max(wp.addr);
                                    if let Ok(mut g) = hit_mem.lock() {
                                        *g = Some(TimeTravelStop::Watchpoint {
                                            insn,
                                            pc,
                                            addr: reported_addr,
                                            access_addr,
                                            size,
                                            kind: wp.kind,
                                            is_write,
                                            value,
                                        });
                                    }
                                    if stop_at_first {
                                        // 不在 mem_hook 中途强停（避免撕裂 stp/ldp/post-index），在下一条指令边界停下
                                        stop_next_mem.store(true, Ordering::Relaxed);
                                    }
                                    break;
                                }
                            }
                            true
                        },
                    ) {
                        Ok(h) => Some(h),
                        Err(e) => {
                            let _ = uc.remove_hook(code_hook);
                            return Err(EmuError::Backend(format!(
                                "挂载观察点 mem_hook 失败: {e:?}"
                            )));
                        }
                    }
                } else {
                    None
                };
                (code_hook, mem_hook)
            };

            // 保证扫描 code_hook 严格先于 HLE/JNI 跳板 Hook 执行
            if let Err(err) = self.emu.move_builtin_code_hooks_to_tail() {
                if let Some(uc) = self.emu.try_uc_mut() {
                    let _ = uc.remove_hook(code_hook);
                    if let Some(mh) = mem_hook {
                        let _ = uc.remove_hook(mh);
                    }
                }
                return Err(err);
            }

            let (res, unhandled_intr) = {
                let uc = self.emu.try_uc_mut().expect("Unicorn backend");
                {
                    let d = uc.get_data_mut();
                    d.vfs.unhandled_intr = None;
                    d.tracer.clear_pending_fast_block();
                    d.tracer.mark_regs_dirty();
                    d.tracer.invalidate_insn_cache();
                }
                let r = uc.emu_start(pc, RET_MAGIC_ADDR, 0, 0);
                let handle = uc.get_handle();
                let _ = uc.remove_hook(code_hook);
                if let Some(mh) = mem_hook {
                    let _ = uc.remove_hook(mh);
                }
                let d = uc.get_data_mut();
                d.tt_stopped_at_pc = false;
                let unhandled = d.vfs.unhandled_intr.take();
                let is_fault =
                    (r.is_err() && !stopped_by_hook.load(Ordering::Relaxed)) || unhandled.is_some();
                d.tracer.flush_pending_at_emu_exit(handle, is_fault);
                d.tracer.mark_regs_dirty();
                (r, unhandled)
            };
            self.cur_insn = self.bus.cur_insn();
            if let Some((intno, fault_pc)) = unhandled_intr {
                return Err(EmuError::Backend(format!(
                    "时间旅行窗口扫描未处理异常 @ insn={} ([{win_start}, {win_end})): UNHANDLED_EXCP intno={intno} at 0x{fault_pc:016x}",
                    self.cur_insn
                )));
            }
            if let Err(err) = res {
                if !stopped_by_hook.load(Ordering::Relaxed) {
                    return Err(EmuError::Backend(format!(
                        "时间旅行窗口扫描异常 @ insn={} ([{win_start}, {win_end})): {err:?}",
                        self.cur_insn
                    )));
                }
            }
            if stopped_by_hook.load(Ordering::Relaxed)
                || (stop_at_first && hit_found.load(Ordering::Relaxed))
                || self.cur_insn >= win_end
            {
                break;
            }
        }
        let res = hit_slot.lock().ok().and_then(|g| g.clone());
        Ok(res)
    }

    /// 便捷反向污点溯源：从当前指令向回查找最近一次写/读 `[addr, addr+len)` 的指令并自动跳转过去；
    /// 若未命中则保持原 `cur_insn` 不变（不静默跳回 0）。
    pub fn find_prev_mem_access(
        &mut self,
        addr: u64,
        len: u64,
        kind: WatchKind,
    ) -> EmuResult<Option<WatchHit>> {
        let orig_insn = self.cur_insn;
        let wp = [Watchpoint { addr, len, kind }];
        let empty = HashSet::new();
        match self.continue_backward(&empty, &wp)? {
            TimeTravelStop::Watchpoint {
                insn,
                pc,
                access_addr,
                size,
                kind,
                is_write,
                value,
                ..
            } => Ok(Some(WatchHit {
                insn,
                pc,
                addr: access_addr,
                size,
                kind,
                is_write,
                value,
            })),
            _ => {
                self.seek_insn(orig_insn)?;
                Ok(None)
            }
        }
    }

    /// 便捷前向查找下一次写/读 `[addr, addr+len)` 的指令并自动跳转至该指令执行前（与 `find_prev_mem_access` 对称）；
    /// 若未命中则保持原 `cur_insn` 不变。
    pub fn find_next_mem_access(
        &mut self,
        addr: u64,
        len: u64,
        kind: WatchKind,
    ) -> EmuResult<Option<WatchHit>> {
        let orig_insn = self.cur_insn;
        let end_insn = self.event_log.end_insn;
        if orig_insn >= end_insn {
            return Ok(None);
        }
        let scan_start = orig_insn.saturating_add(1);
        if scan_start >= end_insn {
            return Ok(None);
        }
        self.seek_insn(scan_start)?;
        let wp = [Watchpoint { addr, len, kind }];
        let empty = HashSet::new();
        // scan_window 在 stop_at_first=true 时不会跳过 win_start 的观察点，故严格覆盖 [orig_insn+1, end_insn)
        let hit = self.scan_window(scan_start, end_insn, &empty, &wp, true)?;
        match hit {
            Some(TimeTravelStop::Watchpoint {
                insn,
                pc,
                access_addr,
                size,
                kind,
                is_write,
                value,
                ..
            }) => {
                self.seek_insn(insn)?;
                Ok(Some(WatchHit {
                    insn,
                    pc,
                    addr: access_addr,
                    size,
                    kind,
                    is_write,
                    value,
                }))
            }
            _ => {
                self.seek_insn(orig_insn)?;
                Ok(None)
            }
        }
    }

    /// 确定性逐位自检：从关键帧 `0` 全程前向重放经过每个关键帧 `K_i`，逐寄存器（含 NEON `Q0..Q31`/`FPCR`/`FPSR`）校验与录制快照 100% bit-exact 一致
    pub fn verify_determinism(&mut self) -> EmuResult<usize> {
        let kf_count = self.tape.len();
        if kf_count <= 1 {
            return Ok(kf_count);
        }
        self.restore_keyframe(0)?;
        for kf_idx in 1..kf_count {
            let expected_state = self.get_keyframe_state(kf_idx)?;
            let target_insn = self.tape.keyframe_insn(kf_idx).unwrap_or(0);
            self.run_replay_until(target_insn)?;
            if self.cur_insn != target_insn {
                return Err(EmuError::Backend(format!(
                    "时间旅行确定性校验指令数漂移 @ keyframe #{kf_idx}: actual={} expected={target_insn}",
                    self.cur_insn
                )));
            }
            // 多调用边界关键帧的 PC/X0..X7 由宿主 `prepare_call` 注入，校验完前序指令数后直接切换进入下一调用
            if self
                .tape
                .keyframe_label(kf_idx)
                .is_some_and(|l| l.starts_with("call_boundary_"))
            {
                self.restore_keyframe(kf_idx)?;
                continue;
            }
            let actual = capture_generic_context(self.emu.cpu())?;
            let exp = &expected_state.regs;
            if actual.pc != exp.pc
                || actual.sp != exp.sp
                || actual.x != exp.x
                || (actual.pstate & 0xF000_0000) != (exp.pstate & 0xF000_0000)
                || actual.tpidr_el0 != exp.tpidr_el0
                || actual.q != exp.q
                || actual.fpcr != exp.fpcr
                || actual.fpsr != exp.fpsr
            {
                return Err(EmuError::Backend(format!(
                    "时间旅行确定性校验漂移 @ keyframe #{kf_idx} (insn={target_insn}): \
                     PC actual=0x{:x} expected=0x{:x}, SP actual=0x{:x} expected=0x{:x}",
                    actual.pc, exp.pc, actual.sp, exp.sp
                )));
            }
        }
        Ok(kf_count)
    }

    /// 格式化当前 PC 附近的模块+偏移与寄存器摘要（供 MCP / GDB monitor 使用）
    pub fn describe_location(&self, pc: u64) -> String {
        for m in self.emu.linker().all_modules() {
            if pc >= m.base_addr && pc < m.base_addr.saturating_add(m.image_size) {
                return format!("{}+0x{:x}", m.name, pc - m.base_addr);
            }
        }
        format!("0x{pc:016x}")
    }

    /// 按固定顺序读取全部 31 个 GPR + SP + PC + NZCV + TPIDR_EL0（供 JS / MCP 确定性输出）
    pub fn snapshot_regs_ordered(&self) -> EmuResult<Vec<(String, u64)>> {
        let g = capture_generic_context(self.emu.cpu())?;
        let mut out = Vec::with_capacity(35);
        for (i, &val) in g.x.iter().enumerate() {
            out.push((format!("x{i}"), val));
        }
        out.push(("sp".to_string(), g.sp));
        out.push(("pc".to_string(), g.pc));
        out.push(("nzcv".to_string(), g.pstate));
        out.push(("tpidr_el0".to_string(), g.tpidr_el0));
        Ok(out)
    }

    /// 读取当前所有 31 个 GPR + SP + PC + NZCV + TPIDR_EL0 有序映射
    pub fn snapshot_regs_map(&self) -> EmuResult<BTreeMap<String, u64>> {
        Ok(self.snapshot_regs_ordered()?.into_iter().collect())
    }
}
