use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use unicorn_engine::RegisterARM64;

use crate::jni::types::{JValue, ObjectTableDelta};
use crate::tape::{ReplayEvent, TapeEventLog};

use super::types::{
    RecordConfig, TT_FLAG_CAPTURE_CLOCK, TT_FLAG_CAPTURE_HOST_FS, TT_FLAG_CAPTURE_JNI,
};

// ============================================================================
// 共享确定性事件总线（Record / Replay 双模式）
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BusMode {
    Record,
    Replay,
    /// Live Fork：脱离录制历史继续自由运行
    LiveFork,
}

struct EventBusInner {
    mode: BusMode,
    seq: u64,
    /// 录制模式使用的可变事件数组
    events: Vec<ReplayEvent>,
    /// 回放模式共享的只读事件日志（零拷贝共享，避免 3x RAM 放大）
    replay_log: Option<Arc<TapeEventLog>>,
    /// 重放期间指向事件数组的下一个待消费游标
    replay_cursor: usize,
    /// 录制期间缓存的只读宿主机文件（按虚拟路径去重）
    host_files: BTreeMap<String, Vec<u8>>,
    /// 录制期间记录的关键帧事件游标 `(kf_insn, events.len())`
    keyframe_event_offsets: Vec<(u64, u32)>,
    /// 录制期间命名的书签 `(insn, label)`
    bookmarks: Vec<(u64, String)>,
}

impl EventBusInner {
    #[inline]
    fn replay_events(&self) -> &[ReplayEvent] {
        if let Some(ref log) = self.replay_log {
            &log.events
        } else {
            &self.events
        }
    }

    #[inline]
    fn replay_kf_offsets(&self) -> &[(u64, u32)] {
        if let Some(ref log) = self.replay_log {
            &log.keyframe_event_offsets
        } else {
            &self.keyframe_event_offsets
        }
    }
}

/// 线程安全的时间旅行事件总线（块级/指令级低开销维护 `cur_insn`，极低频事件才加锁）
pub(crate) struct EventLogBus {
    cur_insn: AtomicU64,
    /// 当前活跃但尚未提交的基本块地址区间 `[pending_start, pending_end)`（`0` 表示无待提交块）
    pending_start: AtomicU64,
    pending_end: AtomicU64,
    /// 活跃录制期关联的 `uc_engine*` 只读查询句柄（`finish`/`Drop` 卸载前立即清零）
    record_uc_handle: AtomicUsize,
    inner: Mutex<EventBusInner>,
}

impl EventLogBus {
    pub fn new_record() -> Self {
        Self {
            cur_insn: AtomicU64::new(0),
            pending_start: AtomicU64::new(0),
            pending_end: AtomicU64::new(0),
            record_uc_handle: AtomicUsize::new(0),
            inner: Mutex::new(EventBusInner {
                mode: BusMode::Record,
                seq: 0,
                events: Vec::new(),
                replay_log: None,
                replay_cursor: 0,
                host_files: BTreeMap::new(),
                keyframe_event_offsets: Vec::new(),
                bookmarks: Vec::new(),
            }),
        }
    }

    pub fn new_replay(log: Arc<TapeEventLog>) -> Self {
        let start_insn = log.start_insn;
        Self {
            cur_insn: AtomicU64::new(start_insn),
            pending_start: AtomicU64::new(0),
            pending_end: AtomicU64::new(0),
            record_uc_handle: AtomicUsize::new(0),
            inner: Mutex::new(EventBusInner {
                mode: BusMode::Replay,
                seq: 0,
                events: Vec::new(),
                replay_log: Some(log),
                replay_cursor: 0,
                host_files: BTreeMap::new(),
                keyframe_event_offsets: Vec::new(),
                bookmarks: Vec::new(),
            }),
        }
    }

    #[inline]
    pub fn set_record_uc_handle(&self, handle: *mut unicorn_engine::hook::sys::uc_engine) {
        self.record_uc_handle
            .store(handle as usize, Ordering::Release);
    }

    #[inline]
    pub fn clear_record_uc_handle(&self) {
        self.record_uc_handle.store(0, Ordering::Release);
    }

    #[inline(always)]
    pub fn set_pending_block(&self, start_pc: u64, end_pc: u64) {
        self.pending_end.store(end_pc, Ordering::Relaxed);
        self.pending_start.store(start_pc, Ordering::Relaxed);
    }

    #[inline(always)]
    pub fn clear_pending(&self) {
        self.pending_start.store(0, Ordering::Relaxed);
        self.pending_end.store(0, Ordering::Relaxed);
    }

    /// 完整提交当前待提交的基本块，返回最新已提交指令数（热路径无锁无 RMW）
    #[inline(always)]
    pub fn commit_full_pending(&self) -> u64 {
        let p_start = self.pending_start.load(Ordering::Relaxed);
        let cur = self.cur_insn.load(Ordering::Relaxed);
        if p_start != 0 {
            let p_end = self.pending_end.load(Ordering::Relaxed);
            let next = cur + (p_end.saturating_sub(p_start) >> 2);
            self.cur_insn.store(next, Ordering::Relaxed);
            self.pending_start.store(0, Ordering::Relaxed);
            self.pending_end.store(0, Ordering::Relaxed);
            next
        } else {
            cur
        }
    }

    /// 根据实时 `pc` 精准冲刷/截断当前待提交基本块：
    /// - 若 `pc` 落在 `[p_start, p_end)` 内（如 mid-TB 崩溃、用户钩子或停止），仅提交 `[p_start, pc)`；
    ///   `on_exit == false` 时将 `pending_start` 推进至 `pc`，避免块尾二次计数或遗漏；
    /// - 若 `pc` 已离开 `[p_start, p_end)`（如 `RET_MAGIC_ADDR`、`SVC` 后 `p_end` 或跳转后取指异常），提交整块并清空。
    #[inline]
    pub fn sync_pending_with_pc(&self, pc: u64, on_exit: bool) -> u64 {
        let p_start = self.pending_start.load(Ordering::Relaxed);
        let cur = self.cur_insn.load(Ordering::Relaxed);
        if p_start == 0 {
            return cur;
        }
        let p_end = self.pending_end.load(Ordering::Relaxed);
        if pc >= p_start && pc < p_end && ((pc - p_start) & 3) == 0 {
            let done = (pc - p_start) >> 2;
            let next = cur + done;
            if done > 0 {
                self.cur_insn.store(next, Ordering::Relaxed);
            }
            if on_exit {
                self.pending_start.store(0, Ordering::Relaxed);
                self.pending_end.store(0, Ordering::Relaxed);
            } else {
                self.pending_start.store(pc, Ordering::Relaxed);
            }
            next
        } else {
            let next = cur + (p_end.saturating_sub(p_start) >> 2);
            self.cur_insn.store(next, Ordering::Relaxed);
            self.pending_start.store(0, Ordering::Relaxed);
            self.pending_end.store(0, Ordering::Relaxed);
            next
        }
    }

    /// 通过活跃录制期关联的 `uc_engine*` 读取当前 PC 并精准冲刷 pending TB（无 pending 时零 FFI 短路）
    pub fn flush_pending_via_uc_handle(&self, on_exit: bool) -> u64 {
        if self.pending_start.load(Ordering::Relaxed) == 0 {
            return self.cur_insn.load(Ordering::Relaxed);
        }
        let raw = self.record_uc_handle.load(Ordering::Acquire);
        if raw == 0 {
            return self.cur_insn.load(Ordering::Relaxed);
        }
        let mut pc = 0u64;
        // SAFETY: `record_uc_handle` 仅在 `ActiveTimeTravelRecorder` 挂载期间指向活跃 `Unicorn`，
        // 在 `finish`/`Drop` 中立即清零；`uc_reg_read` 为纯只读查询，不访问 Rust UserData。
        let err = unsafe {
            unicorn_engine::hook::sys::uc_reg_read(
                raw as *mut unicorn_engine::hook::sys::uc_engine,
                RegisterARM64::PC as i32,
                (&raw mut pc).cast::<std::ffi::c_void>(),
            )
        };
        if err == unicorn_engine::unicorn_const::uc_error::OK {
            self.sync_pending_with_pc(pc, on_exit)
        } else {
            self.cur_insn.load(Ordering::Relaxed)
        }
    }

    #[inline]
    pub fn is_replaying(&self) -> bool {
        self.inner
            .lock()
            .map(|g| g.mode == BusMode::Replay)
            .unwrap_or(false)
    }

    #[inline]
    pub fn cur_insn(&self) -> u64 {
        self.cur_insn.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn set_cur_insn(&self, insn: u64) {
        self.cur_insn.store(insn, Ordering::Relaxed);
        self.clear_pending();
    }

    #[inline(always)]
    pub fn fetch_add_insn(&self) -> u64 {
        let cur = self.cur_insn.load(Ordering::Relaxed);
        self.cur_insn.store(cur + 1, Ordering::Relaxed);
        cur
    }

    #[inline]
    pub fn dec_insn_on_crash(&self) {
        let cur = self.cur_insn.load(Ordering::Relaxed);
        self.cur_insn
            .store(cur.saturating_sub(1), Ordering::Relaxed);
    }

    pub fn set_live_fork(&self, live: bool) {
        if let Ok(mut g) = self.inner.lock() {
            g.mode = if live {
                BusMode::LiveFork
            } else {
                BusMode::Replay
            };
        }
    }

    /// 录制模式下记录一次实时时钟读取
    pub fn record_clock_read(&self, ns: u64) {
        let insn = self.flush_pending_via_uc_handle(false);
        if let Ok(mut g) = self.inner.lock() {
            if g.mode != BusMode::Record {
                return;
            }
            let seq = g.seq;
            g.seq += 1;
            g.events.push(ReplayEvent::ClockRead { insn, seq, ns });
        }
    }

    /// 回放模式下严格按 `replay_cursor` 消费下一条 `ClockRead` 事件（绝不越界跳过其他类型事件）
    pub fn replay_clock_read(&self) -> Option<u64> {
        let mut g = self.inner.lock().ok()?;
        if g.mode != BusMode::Replay {
            return None;
        }
        let idx = g.replay_cursor;
        if let Some(ReplayEvent::ClockRead { ns, .. }) = g.replay_events().get(idx) {
            let val = *ns;
            g.replay_cursor = idx + 1;
            return Some(val);
        }
        None
    }

    /// 录制模式下缓存命中只读宿主机 `sysroot_mounts` 的文件内容
    pub fn record_host_file(&self, guest_path: &str, data: &[u8]) {
        if let Ok(mut g) = self.inner.lock() {
            if g.mode != BusMode::Record {
                return;
            }
            g.host_files
                .entry(guest_path.to_string())
                .or_insert_with(|| data.to_vec());
        }
    }

    /// 录制模式下记录一次 JNI 回调返回值与 `ObjectTableDelta`
    pub fn record_jni_callback(&self, ret: JValue, delta: ObjectTableDelta) {
        let insn = self.flush_pending_via_uc_handle(false);
        if let Ok(mut g) = self.inner.lock() {
            if g.mode != BusMode::Record {
                return;
            }
            let seq = g.seq;
            g.seq += 1;
            g.events.push(ReplayEvent::JniCallback {
                insn,
                seq,
                ret,
                delta,
            });
        }
    }

    /// 回放模式下严格按 `replay_cursor` 消费下一条 `JniCallback` 事件（绝不跳过其他类型事件）
    pub fn replay_jni_callback(&self) -> Option<(JValue, ObjectTableDelta)> {
        let mut g = self.inner.lock().ok()?;
        if g.mode != BusMode::Replay {
            return None;
        }
        let idx = g.replay_cursor;
        if let Some(ReplayEvent::JniCallback { ret, delta, .. }) = g.replay_events().get(idx) {
            let out = (*ret, delta.clone());
            g.replay_cursor = idx + 1;
            return Some(out);
        }
        None
    }

    /// 关键帧捕获时记录精确的 `(kf_insn, events.len())` 锚点
    pub fn mark_keyframe_event_offset(&self, kf_insn: u64) {
        if let Ok(mut g) = self.inner.lock() {
            let ev_idx = u32::try_from(g.events.len()).unwrap_or(u32::MAX);
            g.keyframe_event_offsets.push((kf_insn, ev_idx));
        }
    }

    /// 录制模式下记录时间轴书签
    pub fn add_bookmark(&self, label: String) -> u64 {
        let insn = self.flush_pending_via_uc_handle(false);
        if let Ok(mut g) = self.inner.lock() {
            g.bookmarks.push((insn, label));
        }
        insn
    }

    /// 获取当前重放事件游标（供微快照环保存）
    pub fn replay_cursor(&self) -> usize {
        self.inner.lock().map(|g| g.replay_cursor).unwrap_or(0)
    }

    /// 设置重放事件游标（从关键帧或微快照恢复时调用）
    pub fn set_replay_cursor(&self, cursor: usize) {
        if let Ok(mut g) = self.inner.lock() {
            let max_len = g.replay_events().len();
            g.replay_cursor = cursor.min(max_len);
        }
    }

    /// 按关键帧 `kf_insn` 查找该帧对应的精确起始事件游标
    pub fn event_cursor_for_keyframe(&self, kf_insn: u64) -> usize {
        let Ok(g) = self.inner.lock() else {
            return 0;
        };
        let events = g.replay_events();
        if let Some(&(_, ev_idx)) = g
            .replay_kf_offsets()
            .iter()
            .rev()
            .find(|&&(ins, _)| ins == kf_insn)
        {
            return (ev_idx as usize).min(events.len());
        }
        // 回退：查找第一条 insn > kf_insn 的事件
        events.partition_point(|ev| {
            let ins = match ev {
                ReplayEvent::ClockRead { insn, .. }
                | ReplayEvent::JniCallback { insn, .. }
                | ReplayEvent::ExternalMemWrite { insn, .. } => *insn,
            };
            ins <= kf_insn
        })
    }

    /// 导出完整 `TapeEventLog`（录制结束时调用）
    pub fn export_event_log(&self, config: &RecordConfig) -> TapeEventLog {
        let g = self.inner.lock().expect("EventLogBus lock poisoned");
        let mut flags = TT_FLAG_CAPTURE_CLOCK | TT_FLAG_CAPTURE_HOST_FS;
        if config.capture_jni {
            flags |= TT_FLAG_CAPTURE_JNI;
        }
        TapeEventLog {
            timeline_version: crate::tape::EVENT_LOG_VERSION,
            start_insn: 0,
            end_insn: self.cur_insn(),
            keyframe_interval: config.keyframe_interval,
            record_flags: flags,
            bookmarks: g.bookmarks.clone(),
            keyframe_event_offsets: g.keyframe_event_offsets.clone(),
            host_files: g
                .host_files
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            events: g.events.clone(),
        }
    }
}
