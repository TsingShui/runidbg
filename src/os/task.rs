use std::collections::{BTreeMap, HashMap, VecDeque};

use unicorn_engine::unicorn_const::Prot;
use unicorn_engine::RegisterARM64;

use crate::backend::{CpuBackend, GenericCpuContext};

use crate::cpu::{CpuSnapshot, RET_MAGIC_ADDR};
use crate::error::EmuResult;
use crate::memory::{MemoryManager, PAGE_SIZE};

/// 工作线程独立栈池基址（每线程 1MB，位于 0x7100_0000 之上）
pub const WORKER_STACK_POOL_BASE: u64 = 0x7100_0000;
pub const WORKER_STACK_SIZE: u64 = 0x0010_0000;

/// 工作线程独立 TLS 池基址（每线程 64KB，位于 0x6010_0000 之上）
pub const WORKER_TLS_POOL_BASE: u64 = 0x6010_0000;
pub const WORKER_TLS_SIZE: u64 = 0x0001_0000;

/// 协作式任务生命周期状态
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskState {
    Ready,
    Running,
    BlockedFutex { uaddr: u64, expected: u32 },
    Finished(u64),
}

/// 轻量级模拟线程控制块 (TCB)
pub struct Task {
    pub tid: u32,
    pub entry_pc: u64,
    pub pc: u64,
    pub arg_x0: u64,
    pub stack_base: u64,
    pub stack_size: u64,
    pub stack_top: u64,
    pub tls_base: u64,
    pub state: TaskState,
    pub snapshot: Option<CpuSnapshot>,
    pub executed_slices: u64,
}

/// 协作式单线程任务调度器
///
/// 采用时间片轮转（Round-Robin）在单个 Unicorn 实例上确定性调度多个模拟线程：
/// - 彻底避免宿主多线程竞争同一 Unicorn 引擎的锁开销与不可复现性
/// - 支持 `spawn_thread`（对应 `pthread_create`/`clone`）、`futex_wait`/`futex_wake` 与 `join`
pub struct TaskScheduler {
    next_tid: u32,
    next_slot: u64,
    tasks: Vec<Task>,
    run_queue: VecDeque<usize>,
}

impl Default for TaskScheduler {
    fn default() -> Self {
        Self::new()
    }
}

impl TaskScheduler {
    pub fn new() -> Self {
        Self {
            next_tid: 10001,
            next_slot: 0,
            tasks: Vec::new(),
            run_queue: VecDeque::new(),
        }
    }

    /// 创建一个新的模拟工作线程，分配独立栈与 TLS 空间并加入就绪队列
    pub fn spawn_thread<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
        entry_pc: u64,
        arg_x0: u64,
    ) -> EmuResult<u32> {
        let tid = self.next_tid;
        self.next_tid += 1;
        let slot = self.next_slot;
        self.next_slot += 1;

        let stack_base = WORKER_STACK_POOL_BASE + slot * WORKER_STACK_SIZE;
        let stack_top = (stack_base + WORKER_STACK_SIZE - 0x100) & !0xFu64;
        mem.map_labeled(
            uc,
            stack_base,
            WORKER_STACK_SIZE,
            Prot::READ | Prot::WRITE,
            format!("[stack:tid={tid}]"),
            0,
        )?;

        let tls_base = WORKER_TLS_POOL_BASE + slot * WORKER_TLS_SIZE;
        mem.map_labeled(
            uc,
            tls_base,
            WORKER_TLS_SIZE,
            Prot::READ | Prot::WRITE,
            format!("[tls:tid={tid}]"),
            0,
        )?;
        // 初始化工作线程 TLS 槽位（SELF / STACK_GUARD）
        mem.write_u64(uc, tls_base, tls_base)?;
        mem.write_u64(uc, tls_base + 5 * 8, crate::cpu::DEFAULT_STACK_GUARD)?;

        // 确保返回魔数页已映射
        let _ = mem.map_labeled(
            uc,
            RET_MAGIC_ADDR,
            PAGE_SIZE,
            Prot::READ | Prot::EXEC,
            "[emu:ret_magic]",
            0,
        );

        let idx = self.tasks.len();
        self.tasks.push(Task {
            tid,
            entry_pc,
            pc: entry_pc,
            arg_x0,
            stack_base,
            stack_size: WORKER_STACK_SIZE,
            stack_top,
            tls_base,
            state: TaskState::Ready,
            snapshot: None,
            executed_slices: 0,
        });
        self.run_queue.push_back(idx);
        Ok(tid)
    }

    /// 将指定线程挂起在 futex 地址上
    pub fn futex_wait(&mut self, tid: u32, uaddr: u64, expected: u32) {
        if let Some(task) = self.tasks.iter_mut().find(|t| t.tid == tid) {
            task.state = TaskState::BlockedFutex { uaddr, expected };
        }
    }

    /// 唤醒等待在指定 futex 地址上的最多 `max_wake` 个线程
    pub fn futex_wake(&mut self, uaddr: u64, max_wake: usize) -> usize {
        let mut woken = 0usize;
        for (idx, task) in self.tasks.iter_mut().enumerate() {
            if woken >= max_wake {
                break;
            }
            if let TaskState::BlockedFutex {
                uaddr: wait_addr, ..
            } = task.state
            {
                if wait_addr == uaddr {
                    task.state = TaskState::Ready;
                    self.run_queue.push_back(idx);
                    woken += 1;
                }
            }
        }
        woken
    }

    /// 按固定指令时间片轮转执行所有就绪线程，直至全部完成或阻塞
    ///
    /// 返回本次调度循环累计执行的线程时间片总数。
    pub fn run_until_idle<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        time_slice_insns: usize,
    ) -> EmuResult<u64> {
        let slice = time_slice_insns.max(1);
        let mut total_slices = 0u64;

        // 保存宿主/主线程当前寄存器上下文，调度结束后恢复
        let host_snap = CpuSnapshot::capture(uc)?;

        while let Some(idx) = self.run_queue.pop_front() {
            if !matches!(self.tasks[idx].state, TaskState::Ready) {
                continue;
            }
            self.tasks[idx].state = TaskState::Running;

            // 恢复或首次初始化该工作线程上下文
            if let Some(snap) = &self.tasks[idx].snapshot {
                snap.restore(uc)?;
            } else {
                uc.reg_write(RegisterARM64::SP, self.tasks[idx].stack_top)?;
                uc.reg_write(RegisterARM64::LR, RET_MAGIC_ADDR)?;
                uc.reg_write(RegisterARM64::X0, self.tasks[idx].arg_x0)?;
                uc.reg_write(RegisterARM64::TPIDR_EL0, self.tasks[idx].tls_base)?;
            }

            let start_pc = self.tasks[idx].pc;
            uc.run_simple(start_pc, RET_MAGIC_ADDR, 0, slice)?;
            total_slices += 1;
            self.tasks[idx].executed_slices += 1;

            let end_pc = uc.reg_read(RegisterARM64::PC)?;
            if end_pc == RET_MAGIC_ADDR {
                let ret_x0 = uc.reg_read(RegisterARM64::X0)?;
                self.tasks[idx].state = TaskState::Finished(ret_x0);
                self.tasks[idx].snapshot = None;
            } else {
                // 时间片耗尽，保存寄存器快照与当前 PC，放回就绪队列尾部
                self.tasks[idx].pc = end_pc;
                self.tasks[idx].snapshot = Some(CpuSnapshot::capture(uc)?);
                if matches!(self.tasks[idx].state, TaskState::Running) {
                    self.tasks[idx].state = TaskState::Ready;
                    self.run_queue.push_back(idx);
                }
            }
        }

        host_snap.restore(uc)?;
        Ok(total_slices)
    }

    /// 获取已结束线程的返回值（对应 `pthread_join`）
    pub fn join_result(&self, tid: u32) -> Option<u64> {
        self.tasks.iter().find(|t| t.tid == tid).and_then(|t| match t.state {
            TaskState::Finished(v) => Some(v),
            _ => None,
        })
    }

    pub fn tasks(&self) -> &[Task] {
        &self.tasks
    }
}

/// 主线程逻辑 TID（与 `VirtualFs::new` 默认 `tid = 1000` 一致）
pub const MAIN_THREAD_TID: u64 = 1000;
/// `pthread_create` 分配的首个工作线程 TID（兼容旧测试 `tid >= 0x1001` 约定）
pub const DEFAULT_WORKER_TID_START: u64 = 0x1001;
/// 协作式工作线程单次时间片最大指令数
pub const DEFAULT_THREAD_SLICE_INSNS: usize = 500_000;
/// 单次仿真调度最多上下文切换次数（防止无限自旋死锁）
pub const DEFAULT_MAX_SCHED_SWITCHES: usize = 20_000;
/// Linux ARM64 POSIX `ETIMEDOUT` 错误码
pub const PTHREAD_ETIMEDOUT: u64 = 110;
/// Linux ARM64 POSIX `EBUSY` 错误码
pub const PTHREAD_EBUSY: u64 = 16;

/// 协作式托管线程运行状态
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThreadBlockState {
    Ready,
    Running,
    BlockedMutex { mutex: u64, resume_ret: u64 },
    BlockedCond {
        cond: u64,
        mutex: u64,
        clk_id: i32,
        deadline_ns: Option<u64>,
    },
    BlockedJoin { target_tid: u64, retval_ptr: u64 },
    Sleeping { wake_ns: u64 },
    Finished(u64),
}

/// HLE 桩向外层 `AndroidEmulator` 调度循环提交的让出/阻塞请求
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThreadYieldRequest {
    BlockMutex { mutex: u64, resume_ret: u64 },
    BlockCond {
        cond: u64,
        mutex: u64,
        clk_id: i32,
        deadline_ns: Option<u64>,
    },
    BlockJoin { target_tid: u64, retval_ptr: u64 },
    YieldNow { resume_ret: u64, wake_ns: Option<u64> },
    ExitWorker { retval: u64 },
}

/// 协作式多线程控制块
#[derive(Debug, Clone)]
pub struct ManagedThread {
    pub tid: u64,
    pub entry_pc: u64,
    pub arg_x0: u64,
    pub stack_base: u64,
    pub stack_top: u64,
    pub tls_base: u64,
    pub errno_addr: u64,
    pub mapped: bool,
    pub detached: bool,
    pub joined: bool,
    pub state: ThreadBlockState,
    pub saved_ctx: Option<GenericCpuContext>,
    pub pending_resume_ret: Option<u64>,
    pub executed_slices: u64,
}

#[derive(Debug, Clone, Default)]
struct MutexState {
    owner: Option<u64>,
    lock_count: u32,
    waiters: VecDeque<u64>,
}

/// 面向真实 `pthread_create` / `pthread_mutex_*` / `pthread_cond_*` / `pthread_join` 的全后端协作式线程调度器
#[derive(Debug, Clone)]
pub struct ThreadManager {
    pub enabled: bool,
    pub in_scheduler_loop: bool,
    pub slice_insns: usize,
    pub max_switches: usize,
    pub current_tid: u64,
    next_tid: u64,
    next_slot: u64,
    threads: BTreeMap<u64, ManagedThread>,
    run_queue: VecDeque<u64>,
    mutexes: HashMap<u64, MutexState>,
    cond_waiters: HashMap<u64, VecDeque<u64>>,
    cond_clock: HashMap<u64, i32>,
    condattr_clock: HashMap<u64, i32>,
    pub worker_pthread_keys: HashMap<(u64, u32), u64>,
    pub pending_yield: Option<ThreadYieldRequest>,
}

impl Default for ThreadManager {
    fn default() -> Self {
        Self::new()
    }
}

impl ThreadManager {
    pub fn new() -> Self {
        Self {
            enabled: true,
            in_scheduler_loop: false,
            slice_insns: DEFAULT_THREAD_SLICE_INSNS,
            max_switches: DEFAULT_MAX_SCHED_SWITCHES,
            current_tid: MAIN_THREAD_TID,
            next_tid: DEFAULT_WORKER_TID_START,
            next_slot: 0,
            threads: BTreeMap::new(),
            run_queue: VecDeque::new(),
            mutexes: HashMap::new(),
            cond_waiters: HashMap::new(),
            cond_clock: HashMap::new(),
            condattr_clock: HashMap::new(),
            worker_pthread_keys: HashMap::new(),
            pending_yield: None,
        }
    }

    /// 确保主线程 (`MAIN_THREAD_TID`) 已登记到线程表
    pub fn ensure_main_thread(
        &mut self,
        stack_base: u64,
        stack_top: u64,
        tls_base: u64,
        errno_addr: u64,
    ) {
        self.threads
            .entry(MAIN_THREAD_TID)
            .and_modify(|t| {
                t.stack_base = stack_base;
                t.stack_top = stack_top;
                t.tls_base = tls_base;
                t.errno_addr = errno_addr;
                t.mapped = true;
            })
            .or_insert_with(|| ManagedThread {
                tid: MAIN_THREAD_TID,
                entry_pc: 0,
                arg_x0: 0,
                stack_base,
                stack_top,
                tls_base,
                errno_addr,
                mapped: true,
                detached: false,
                joined: false,
                state: ThreadBlockState::Running,
                saved_ctx: None,
                pending_resume_ret: None,
                executed_slices: 0,
            });
    }

    /// 注册一个协作式工作线程（独立栈池与 TLS 槽位由外层在首次切换前按需映射）
    pub fn register_worker(&mut self, entry_pc: u64, arg_x0: u64) -> u64 {
        let tid = self.next_tid;
        self.next_tid += 1;
        if entry_pc == 0 {
            return tid;
        }
        let slot = self.next_slot;
        self.next_slot += 1;

        let stack_base = WORKER_STACK_POOL_BASE + slot * WORKER_STACK_SIZE;
        let stack_top = (stack_base + WORKER_STACK_SIZE - 0x100) & !0xFu64;
        let tls_base = WORKER_TLS_POOL_BASE + slot * WORKER_TLS_SIZE;
        let errno_addr = tls_base + 0x2000;

        self.threads.insert(
            tid,
            ManagedThread {
                tid,
                entry_pc,
                arg_x0,
                stack_base,
                stack_top,
                tls_base,
                errno_addr,
                mapped: false,
                detached: false,
                joined: false,
                state: ThreadBlockState::Ready,
                saved_ctx: None,
                pending_resume_ret: None,
                executed_slices: 0,
            },
        );
        self.run_queue.push_back(tid);
        tid
    }

    pub fn thread(&self, tid: u64) -> Option<&ManagedThread> {
        self.threads.get(&tid)
    }

    pub fn thread_mut(&mut self, tid: u64) -> Option<&mut ManagedThread> {
        self.threads.get_mut(&tid)
    }

    pub fn detach(&mut self, tid: u64) {
        if let Some(t) = self.threads.get_mut(&tid) {
            t.detached = true;
        }
    }

    pub fn has_other_live_threads(&self, cur_tid: u64) -> bool {
        self.threads
            .iter()
            .any(|(&tid, t)| tid != cur_tid && !matches!(t.state, ThreadBlockState::Finished(_)))
    }

    pub fn live_thread_count(&self) -> usize {
        self.threads
            .values()
            .filter(|t| !matches!(t.state, ThreadBlockState::Finished(_)))
            .count()
    }

    pub fn has_ready_threads(&self) -> bool {
        self.run_queue.iter().any(|tid| {
            self.threads
                .get(tid)
                .is_some_and(|t| matches!(t.state, ThreadBlockState::Ready))
        })
    }

    pub fn has_ready_workers(&self) -> bool {
        self.run_queue.iter().any(|&tid| {
            tid != MAIN_THREAD_TID
                && self
                    .threads
                    .get(&tid)
                    .is_some_and(|t| matches!(t.state, ThreadBlockState::Ready))
        })
    }

    pub fn push_ready(&mut self, tid: u64) {
        if let Some(t) = self.threads.get_mut(&tid) {
            t.state = ThreadBlockState::Ready;
            if !self.run_queue.contains(&tid) {
                self.run_queue.push_back(tid);
            }
        }
    }

    pub fn pop_next_ready(&mut self) -> Option<u64> {
        while let Some(tid) = self.run_queue.pop_front() {
            if self
                .threads
                .get(&tid)
                .is_some_and(|t| matches!(t.state, ThreadBlockState::Ready))
            {
                return Some(tid);
            }
        }
        None
    }

    pub fn pop_next_ready_worker(&mut self) -> Option<u64> {
        let mut deferred_main = false;
        let mut found = None;
        while let Some(tid) = self.run_queue.pop_front() {
            if !self
                .threads
                .get(&tid)
                .is_some_and(|t| matches!(t.state, ThreadBlockState::Ready))
            {
                continue;
            }
            if tid == MAIN_THREAD_TID {
                deferred_main = true;
                continue;
            }
            found = Some(tid);
            break;
        }
        if deferred_main && !self.run_queue.contains(&MAIN_THREAD_TID) {
            self.run_queue.push_back(MAIN_THREAD_TID);
        }
        found
    }

    pub fn mutex_init(&mut self, addr: u64) {
        if addr != 0 {
            self.mutexes.insert(addr, MutexState::default());
        }
    }

    pub fn mutex_destroy(&mut self, addr: u64) {
        self.mutexes.remove(&addr);
    }

    pub fn mutex_try_acquire(&mut self, addr: u64, tid: u64) -> bool {
        if addr == 0 {
            return true;
        }
        let m = self.mutexes.entry(addr).or_default();
        match m.owner {
            None => {
                m.owner = Some(tid);
                m.lock_count = 1;
                true
            }
            Some(owner) if owner == tid => {
                m.lock_count = m.lock_count.saturating_add(1);
                true
            }
            Some(_) => false,
        }
    }

    pub fn mutex_unlock(&mut self, addr: u64, tid: u64) {
        if addr == 0 {
            return;
        }
        let mut handoff_waiter: Option<(u64, u64)> = None;
        if let Some(m) = self.mutexes.get_mut(&addr) {
            if m.owner == Some(tid) || m.owner.is_none() {
                if m.lock_count > 1 && m.owner == Some(tid) {
                    m.lock_count -= 1;
                    return;
                }
                m.owner = None;
                m.lock_count = 0;
                while let Some(waiter_tid) = m.waiters.pop_front() {
                    if let Some(ThreadBlockState::BlockedMutex { mutex, resume_ret }) =
                        self.threads.get(&waiter_tid).map(|t| t.state)
                    {
                        if mutex == addr {
                            m.owner = Some(waiter_tid);
                            m.lock_count = 1;
                            handoff_waiter = Some((waiter_tid, resume_ret));
                            break;
                        }
                    }
                }
            }
        }
        if let Some((waiter_tid, resume_ret)) = handoff_waiter {
            if let Some(wt) = self.threads.get_mut(&waiter_tid) {
                wt.state = ThreadBlockState::Ready;
                wt.pending_resume_ret = Some(resume_ret);
            }
            if !self.run_queue.contains(&waiter_tid) {
                self.run_queue.push_back(waiter_tid);
            }
        }
    }

    pub fn enqueue_mutex_waiter(&mut self, addr: u64, tid: u64, resume_ret: u64) {
        if let Some(t) = self.threads.get_mut(&tid) {
            t.state = ThreadBlockState::BlockedMutex {
                mutex: addr,
                resume_ret,
            };
        }
        let m = self.mutexes.entry(addr).or_default();
        if !m.waiters.contains(&tid) {
            m.waiters.push_back(tid);
        }
    }

    pub fn release_all_mutexes_owned_by(&mut self, tid: u64) {
        let owned: Vec<u64> = self
            .mutexes
            .iter()
            .filter_map(|(&addr, m)| (m.owner == Some(tid)).then_some(addr))
            .collect();
        for addr in owned {
            if let Some(m) = self.mutexes.get_mut(&addr) {
                m.lock_count = 1;
            }
            self.mutex_unlock(addr, tid);
        }
    }

    pub fn condattr_init(&mut self, attr: u64) {
        if attr != 0 {
            self.condattr_clock.insert(attr, 0);
        }
    }

    pub fn condattr_setclock(&mut self, attr: u64, clk_id: i32) {
        if attr != 0 {
            self.condattr_clock.insert(attr, clk_id);
        }
    }

    pub fn condattr_getclock(&self, attr: u64) -> i32 {
        self.condattr_clock.get(&attr).copied().unwrap_or(0)
    }

    pub fn condattr_destroy(&mut self, attr: u64) {
        self.condattr_clock.remove(&attr);
    }

    pub fn cond_init(&mut self, cond: u64, attr: u64) {
        if cond != 0 {
            let clk = if attr != 0 {
                self.condattr_getclock(attr)
            } else {
                0
            };
            self.cond_clock.insert(cond, clk);
            self.cond_waiters.entry(cond).or_default();
        }
    }

    pub fn cond_destroy(&mut self, cond: u64) {
        self.cond_waiters.remove(&cond);
        self.cond_clock.remove(&cond);
    }

    pub fn cond_clock_id(&self, cond: u64) -> i32 {
        self.cond_clock.get(&cond).copied().unwrap_or(0)
    }

    pub fn enqueue_cond_waiter(
        &mut self,
        cond: u64,
        mutex: u64,
        clk_id: i32,
        tid: u64,
        deadline_ns: Option<u64>,
    ) {
        if let Some(t) = self.threads.get_mut(&tid) {
            t.state = ThreadBlockState::BlockedCond {
                cond,
                mutex,
                clk_id,
                deadline_ns,
            };
        }
        let q = self.cond_waiters.entry(cond).or_default();
        if !q.contains(&tid) {
            q.push_back(tid);
        }
    }

    fn wake_from_cond(&mut self, tid: u64, mutex: u64, ret_code: u64) {
        if mutex == 0 || self.mutex_try_acquire(mutex, tid) {
            if let Some(t) = self.threads.get_mut(&tid) {
                t.state = ThreadBlockState::Ready;
                t.pending_resume_ret = Some(ret_code);
            }
            if !self.run_queue.contains(&tid) {
                self.run_queue.push_back(tid);
            }
        } else {
            self.enqueue_mutex_waiter(mutex, tid, ret_code);
        }
    }

    pub fn cond_signal(&mut self, cond: u64) {
        let mut woken = None;
        if let Some(q) = self.cond_waiters.get_mut(&cond) {
            while let Some(tid) = q.pop_front() {
                if let Some(ThreadBlockState::BlockedCond { cond: c, mutex, .. }) =
                    self.threads.get(&tid).map(|t| t.state)
                {
                    if c == cond {
                        woken = Some((tid, mutex));
                        break;
                    }
                }
            }
        }
        if let Some((tid, mutex)) = woken {
            self.wake_from_cond(tid, mutex, 0);
        }
    }

    pub fn cond_broadcast(&mut self, cond: u64) {
        let mut to_wake = Vec::new();
        if let Some(q) = self.cond_waiters.get_mut(&cond) {
            while let Some(tid) = q.pop_front() {
                if let Some(ThreadBlockState::BlockedCond { cond: c, mutex, .. }) =
                    self.threads.get(&tid).map(|t| t.state)
                {
                    if c == cond {
                        to_wake.push((tid, mutex));
                    }
                }
            }
        }
        for (tid, mutex) in to_wake {
            self.wake_from_cond(tid, mutex, 0);
        }
    }

    /// 结束工作线程，释放其持有的互斥锁并唤醒阻塞在 `pthread_join` 上的等待者，返回待写回的 `retval_ptr` 列表
    pub fn finish_thread_collect_join_ptrs(&mut self, tid: u64, retval: u64) -> Vec<u64> {
        if let Some(t) = self.threads.get_mut(&tid) {
            t.state = ThreadBlockState::Finished(retval);
            t.saved_ctx = None;
        }
        self.release_all_mutexes_owned_by(tid);

        let joiners: Vec<(u64, u64)> = self
            .threads
            .iter()
            .filter_map(|(&waiter_tid, t)| match t.state {
                ThreadBlockState::BlockedJoin {
                    target_tid,
                    retval_ptr,
                } if target_tid == tid => Some((waiter_tid, retval_ptr)),
                _ => None,
            })
            .collect();
        let mut ptrs = Vec::new();
        for (waiter_tid, retval_ptr) in joiners {
            if retval_ptr != 0 {
                ptrs.push(retval_ptr);
            }
            if let Some(wt) = self.threads.get_mut(&waiter_tid) {
                wt.state = ThreadBlockState::Ready;
                wt.pending_resume_ret = Some(0);
            }
            if let Some(target) = self.threads.get_mut(&tid) {
                target.joined = true;
            }
            if !self.run_queue.contains(&waiter_tid) {
                self.run_queue.push_back(waiter_tid);
            }
        }
        ptrs
    }

    /// 结束工作线程，释放其持有的互斥锁并唤醒阻塞在 `pthread_join` 上的等待者
    pub fn finish_thread<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        tid: u64,
        retval: u64,
    ) {
        for retval_ptr in self.finish_thread_collect_join_ptrs(tid, retval) {
            let _ = uc.mem_write(retval_ptr, &retval.to_le_bytes());
        }
    }

    /// 查询是否存在带超时的睡眠或条件等待线程
    pub fn has_pending_timers(&self, worker_only: bool) -> bool {
        self.threads.iter().any(|(&tid, t)| {
            (!worker_only || tid != MAIN_THREAD_TID)
                && matches!(
                    t.state,
                    ThreadBlockState::Sleeping { .. }
                        | ThreadBlockState::BlockedCond {
                            deadline_ns: Some(_),
                            ..
                        }
                )
        })
    }

    /// 跨时钟域计算所有带超时的睡眠 / `pthread_cond_timedwait` 线程中距离各自当前时间最近的剩余纳秒差
    pub fn next_timer_delta_ns<F>(&self, worker_only: bool, now_for_clk: F) -> Option<u64>
    where
        F: Fn(i32) -> u64,
    {
        let mut best: Option<u64> = None;
        for (&tid, t) in &self.threads {
            if worker_only && tid == MAIN_THREAD_TID {
                continue;
            }
            let delta = match t.state {
                ThreadBlockState::Sleeping { wake_ns } => {
                    Some(wake_ns.saturating_sub(now_for_clk(1)))
                }
                ThreadBlockState::BlockedCond {
                    clk_id,
                    deadline_ns: Some(dl),
                    ..
                } => Some(dl.saturating_sub(now_for_clk(clk_id))),
                _ => None,
            };
            if let Some(d) = delta {
                if best.is_none_or(|cur| d < cur) {
                    best = Some(d);
                }
            }
        }
        best
    }

    /// 唤醒所有已到期的睡眠与定时条件等待线程（返回唤醒数量）
    pub fn wake_expired_timers<F>(&mut self, now_for_clk: F) -> usize
    where
        F: Fn(i32) -> u64,
    {
        let mut expired_sleep = Vec::new();
        let mut expired_cond = Vec::new();
        for (&tid, t) in &self.threads {
            match t.state {
                ThreadBlockState::Sleeping { wake_ns } if now_for_clk(1) >= wake_ns => {
                    expired_sleep.push(tid);
                }
                ThreadBlockState::BlockedCond {
                    cond,
                    mutex,
                    clk_id,
                    deadline_ns: Some(dl),
                } if now_for_clk(clk_id) >= dl => {
                    expired_cond.push((tid, cond, mutex));
                }
                _ => {}
            }
        }
        let mut woken = 0usize;
        for tid in expired_sleep {
            if let Some(t) = self.threads.get_mut(&tid) {
                t.state = ThreadBlockState::Ready;
                t.pending_resume_ret = Some(0);
            }
            if !self.run_queue.contains(&tid) {
                self.run_queue.push_back(tid);
            }
            woken += 1;
        }
        for (tid, cond, mutex) in expired_cond {
            if let Some(q) = self.cond_waiters.get_mut(&cond) {
                q.retain(|&w| w != tid);
            }
            self.wake_from_cond(tid, mutex, PTHREAD_ETIMEDOUT);
            woken += 1;
        }
        woken
    }

    /// 死锁兜底：当主线程正在条件等待或阻塞、但所有其余线程也均处于无定时阻塞时，返回需要强制唤醒的 `(tid, ret)`
    pub fn has_blocked_main(&self) -> bool {
        self.threads.get(&MAIN_THREAD_TID).is_some_and(|t| {
            matches!(
                t.state,
                ThreadBlockState::BlockedCond { .. }
                    | ThreadBlockState::BlockedMutex { .. }
                    | ThreadBlockState::BlockedJoin { .. }
                    | ThreadBlockState::Sleeping { .. }
            )
        })
    }

    pub fn force_wake_main_on_deadlock(&mut self) -> bool {
        let Some(state) = self.threads.get(&MAIN_THREAD_TID).map(|t| t.state) else {
            return false;
        };
        match state {
            ThreadBlockState::BlockedCond { cond, mutex, .. } => {
                if let Some(q) = self.cond_waiters.get_mut(&cond) {
                    q.retain(|&w| w != MAIN_THREAD_TID);
                }
                if mutex != 0 {
                    let m = self.mutexes.entry(mutex).or_default();
                    m.waiters.retain(|&w| w != MAIN_THREAD_TID);
                    m.owner = Some(MAIN_THREAD_TID);
                    m.lock_count = 1;
                }
                if let Some(t) = self.threads.get_mut(&MAIN_THREAD_TID) {
                    t.state = ThreadBlockState::Ready;
                    t.pending_resume_ret = Some(PTHREAD_ETIMEDOUT);
                }
                if !self.run_queue.contains(&MAIN_THREAD_TID) {
                    self.run_queue.push_back(MAIN_THREAD_TID);
                }
                true
            }
            ThreadBlockState::BlockedJoin { .. } => {
                if let Some(t) = self.threads.get_mut(&MAIN_THREAD_TID) {
                    t.state = ThreadBlockState::Ready;
                    t.pending_resume_ret = Some(0);
                }
                if !self.run_queue.contains(&MAIN_THREAD_TID) {
                    self.run_queue.push_back(MAIN_THREAD_TID);
                }
                true
            }
            ThreadBlockState::BlockedMutex { mutex, resume_ret } => {
                let m = self.mutexes.entry(mutex).or_default();
                m.waiters.retain(|&w| w != MAIN_THREAD_TID);
                m.owner = Some(MAIN_THREAD_TID);
                m.lock_count = 1;
                if let Some(t) = self.threads.get_mut(&MAIN_THREAD_TID) {
                    t.state = ThreadBlockState::Ready;
                    t.pending_resume_ret = Some(resume_ret);
                }
                if !self.run_queue.contains(&MAIN_THREAD_TID) {
                    self.run_queue.push_back(MAIN_THREAD_TID);
                }
                true
            }
            ThreadBlockState::Sleeping { .. } => {
                if let Some(t) = self.threads.get_mut(&MAIN_THREAD_TID) {
                    t.state = ThreadBlockState::Ready;
                    t.pending_resume_ret = Some(0);
                }
                if !self.run_queue.contains(&MAIN_THREAD_TID) {
                    self.run_queue.push_back(MAIN_THREAD_TID);
                }
                true
            }
            _ => false,
        }
    }

    pub fn reset_for_tape_restore(&mut self) {
        self.in_scheduler_loop = false;
        self.current_tid = MAIN_THREAD_TID;
        self.next_tid = DEFAULT_WORKER_TID_START;
        self.next_slot = 0;
        self.threads.clear();
        self.run_queue.clear();
        self.mutexes.clear();
        self.cond_waiters.clear();
        self.cond_clock.clear();
        self.condattr_clock.clear();
        self.worker_pthread_keys.clear();
        self.pending_yield = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_force_wake_main_on_deadlock_transfers_mutex_ownership() {
        let mut tm = ThreadManager::new();
        tm.ensure_main_thread(0x7000_0000, 0x707f_f000, 0x6000_0000, 0x6000_2000);
        let worker_tid = tm.register_worker(0x4000_1000, 0);

        let mutex_addr = 0x5000_1000u64;
        let cond1 = 0x5000_2000u64;
        let cond2 = 0x5000_2040u64;
        assert!(tm.mutex_try_acquire(mutex_addr, worker_tid));
        tm.enqueue_cond_waiter(cond1, mutex_addr, 0, MAIN_THREAD_TID, None);
        tm.enqueue_cond_waiter(cond2, 0, 0, worker_tid, None);

        assert!(tm.force_wake_main_on_deadlock());
        assert_eq!(
            tm.thread(MAIN_THREAD_TID).map(|t| t.pending_resume_ret),
            Some(Some(PTHREAD_ETIMEDOUT))
        );
        // Deadlocked worker's mutex ownership must transfer forcibly to MAIN_THREAD_TID,
        // so main's subsequent pthread_mutex_unlock releases the mutex cleanly.
        assert!(!tm.mutex_try_acquire(mutex_addr, worker_tid));
        tm.mutex_unlock(mutex_addr, MAIN_THREAD_TID);
        assert!(tm.mutex_try_acquire(mutex_addr, worker_tid));
    }

    #[test]
    fn test_next_timer_delta_ns_compares_relative_deltas_across_clocks() {
        let mut tm = ThreadManager::new();
        tm.ensure_main_thread(0x7000_0000, 0x707f_f000, 0x6000_0000, 0x6000_2000);
        let worker_tid = tm.register_worker(0x4000_1000, 0);

        let mono_now = 10_000_000_000u64;
        let rt_offset = 1_700_000_000_000_000_000u64;
        let rt_now = mono_now + rt_offset;
        let now_for_clk = |clk: i32| if clk == 0 { rt_now } else { mono_now };

        // Worker sleeps for 100s on CLOCK_MONOTONIC, while main waits 50ms on CLOCK_REALTIME.
        if let Some(w) = tm.thread_mut(worker_tid) {
            w.state = ThreadBlockState::Sleeping {
                wake_ns: mono_now + 100_000_000_000,
            };
        }
        tm.enqueue_cond_waiter(0x5000_2000, 0x5000_1000, 0, MAIN_THREAD_TID, Some(rt_now + 50_000_000));

        assert_eq!(tm.next_timer_delta_ns(false, now_for_clk), Some(50_000_000));
        assert_eq!(tm.next_timer_delta_ns(true, now_for_clk), Some(100_000_000_000));
    }
}
