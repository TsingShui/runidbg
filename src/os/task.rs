use std::collections::{BTreeMap, HashMap, VecDeque};

use crate::backend::GenericCpuContext;

/// 工作线程独立栈池基址（每线程 1MB，位于 0x7100_0000 之上）
pub const WORKER_STACK_POOL_BASE: u64 = 0x7100_0000;
pub const WORKER_STACK_SIZE: u64 = 0x0010_0000;

/// 工作线程独立 TLS 池基址（每线程 64KB，位于 0x6010_0000 之上）
pub const WORKER_TLS_POOL_BASE: u64 = 0x6010_0000;
pub const WORKER_TLS_SIZE: u64 = 0x0001_0000;

/// 主线程逻辑 TID（与 `VirtualFs::new` 默认 `tid = 1000` 一致）
pub const MAIN_THREAD_TID: u64 = 1000;
/// `pthread_create` 分配的首个工作线程 TID（兼容旧测试 `tid >= 0x1001` 约定）
pub const DEFAULT_WORKER_TID_START: u64 = 0x1001;
/// 协作式工作线程单次时间片最大指令数
pub const DEFAULT_THREAD_SLICE_INSNS: usize = 500_000;
/// 单次仿真调度最多上下文切换次数（防止无限自旋死锁）
pub const DEFAULT_MAX_SCHED_SWITCHES: usize = 20_000;
/// Linux ARM64 POSIX 错误码与屏障常量
pub const PTHREAD_EPERM: u64 = 1;
pub const PTHREAD_EBUSY: u64 = 16;
pub const PTHREAD_EINVAL: u64 = 22;
pub const PTHREAD_EDEADLK: u64 = 35;
pub const PTHREAD_ETIMEDOUT: u64 = 110;
pub const PTHREAD_BARRIER_SERIAL_THREAD: u64 = (-1i64) as u64;

/// POSIX `pthread_mutexattr_settype` 类型常量
pub const PTHREAD_MUTEX_NORMAL: i32 = 0;
pub const PTHREAD_MUTEX_RECURSIVE: i32 = 1;
pub const PTHREAD_MUTEX_ERRORCHECK: i32 = 2;

/// POSIX `PTHREAD_DESTRUCTOR_ITERATIONS`
pub const PTHREAD_DESTRUCTOR_ITERATIONS: u8 = 4;

/// 尝试获取互斥锁的结果
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MutexAcquireResult {
    Acquired,
    Busy,
    Deadlock,
}

/// 协作式托管线程运行状态
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThreadBlockState {
    Ready,
    Running,
    BlockedMutex {
        mutex: u64,
        resume_ret: u64,
    },
    BlockedCond {
        cond: u64,
        mutex: u64,
        clk_id: i32,
        deadline_ns: Option<u64>,
    },
    BlockedJoin {
        target_tid: u64,
        retval_ptr: u64,
    },
    BlockedFutex {
        uaddr: u64,
        bitset: u32,
        clk_id: i32,
        deadline_ns: Option<u64>,
    },
    BlockedRwLock {
        rwlock: u64,
        is_write: bool,
    },
    BlockedSem {
        sem: u64,
        clk_id: i32,
        deadline_ns: Option<u64>,
    },
    BlockedBarrier {
        barrier: u64,
        generation: u64,
    },
    Sleeping {
        wake_ns: u64,
    },
    Finished(u64),
}

/// HLE 桩或 Syscall 向外层 `AndroidEmulator` 调度循环提交的让出/阻塞请求
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThreadYieldRequest {
    BlockMutex {
        mutex: u64,
        resume_ret: u64,
    },
    BlockCond {
        cond: u64,
        mutex: u64,
        clk_id: i32,
        deadline_ns: Option<u64>,
    },
    BlockJoin {
        target_tid: u64,
        retval_ptr: u64,
    },
    BlockFutex {
        uaddr: u64,
        bitset: u32,
        clk_id: i32,
        deadline_ns: Option<u64>,
    },
    BlockRwLock {
        rwlock: u64,
        is_write: bool,
    },
    BlockSem {
        sem: u64,
        clk_id: i32,
        deadline_ns: Option<u64>,
    },
    BlockBarrier {
        barrier: u64,
        generation: u64,
    },
    YieldNow {
        resume_ret: u64,
        wake_ns: Option<u64>,
        from_syscall: bool,
    },
    ExitWorker {
        retval: u64,
    },
}

impl ThreadYieldRequest {
    /// 是否由原生 `SVC #0` 系统调用触发（True 时恢复点应保持在 `svc + 4`，而非调用方 `LR`）
    #[inline]
    pub fn is_from_syscall(&self) -> bool {
        match *self {
            ThreadYieldRequest::BlockFutex { .. } => true,
            ThreadYieldRequest::YieldNow { from_syscall, .. } => from_syscall,
            _ => false,
        }
    }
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
    pub pending_resume_errno: Option<i32>,
    pub exit_retval: Option<u64>,
    pub destructor_round: u8,
    pub destructor_cursor: u32,
    pub executed_slices: u64,
}

#[derive(Debug, Clone, Default)]
struct MutexState {
    owner: Option<u64>,
    lock_count: u32,
    mutex_type: i32,
    waiters: VecDeque<u64>,
}

#[derive(Debug, Clone, Default)]
struct RwLockState {
    readers: Vec<(u64, u32)>,
    writer: Option<u64>,
    waiters: VecDeque<(u64, bool)>,
}

#[derive(Debug, Clone, Default)]
struct SemState {
    count: u32,
    waiters: VecDeque<u64>,
}

#[derive(Debug, Clone)]
struct BarrierState {
    count: u32,
    arrived: u32,
    generation: u64,
    waiters: VecDeque<u64>,
}

/// 互斥锁可序列化磁带状态
#[derive(Debug, Clone)]
pub(crate) struct MutexTapeState {
    pub owner: Option<u64>,
    pub lock_count: u32,
    pub mutex_type: i32,
    pub waiters: Vec<u64>,
}

/// 读写锁可序列化磁带状态
#[derive(Debug, Clone)]
pub(crate) struct RwLockTapeState {
    pub readers: Vec<(u64, u32)>,
    pub writer: Option<u64>,
    pub waiters: Vec<(u64, bool)>,
}

/// 计数信号量可序列化磁带状态
#[derive(Debug, Clone)]
pub(crate) struct SemTapeState {
    pub count: u32,
    pub waiters: Vec<u64>,
}

/// 屏障可序列化磁带状态
#[derive(Debug, Clone)]
pub(crate) struct BarrierTapeState {
    pub count: u32,
    pub arrived: u32,
    pub generation: u64,
    pub waiters: Vec<u64>,
}

/// `ThreadManager` 完整 `.rtape` v3 持久化状态
#[derive(Debug, Clone)]
pub(crate) struct ThreadManagerTapeState {
    pub current_tid: u64,
    pub next_tid: u64,
    pub next_slot: u64,
    pub slice_insns: usize,
    pub max_switches: usize,
    pub threads: Vec<ManagedThread>,
    pub run_queue: Vec<u64>,
    pub mutexes: Vec<(u64, MutexTapeState)>,
    pub mutexattr_type: Vec<(u64, i32)>,
    pub cond_waiters: Vec<(u64, Vec<u64>)>,
    pub cond_clock: Vec<(u64, i32)>,
    pub condattr_clock: Vec<(u64, i32)>,
    pub futex_waiters: Vec<(u64, Vec<u64>)>,
    pub rwlocks: Vec<(u64, RwLockTapeState)>,
    pub semaphores: Vec<(u64, SemTapeState)>,
    pub barriers: Vec<(u64, BarrierTapeState)>,
    pub pthread_keys: Vec<(u64, u32, u64)>,
    pub pthread_key_destructors: Vec<(u32, u64)>,
}

/// 面向真实 `pthread_*` / `sem_*` / `SYS_futex` 的全后端协作式线程调度器
#[derive(Debug, Clone)]
pub struct ThreadManager {
    pub in_scheduler_loop: bool,
    pub slice_insns: usize,
    pub max_switches: usize,
    pub current_tid: u64,
    next_tid: u64,
    next_slot: u64,
    threads: BTreeMap<u64, ManagedThread>,
    run_queue: VecDeque<u64>,
    mutexes: HashMap<u64, MutexState>,
    mutexattr_type: HashMap<u64, i32>,
    cond_waiters: HashMap<u64, VecDeque<u64>>,
    cond_clock: HashMap<u64, i32>,
    condattr_clock: HashMap<u64, i32>,
    futex_waiters: HashMap<u64, VecDeque<u64>>,
    rwlocks: HashMap<u64, RwLockState>,
    semaphores: HashMap<u64, SemState>,
    barriers: HashMap<u64, BarrierState>,
    pub pthread_keys: HashMap<(u64, u32), u64>,
    pub pthread_key_destructors: HashMap<u32, u64>,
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
            in_scheduler_loop: false,
            slice_insns: DEFAULT_THREAD_SLICE_INSNS,
            max_switches: DEFAULT_MAX_SCHED_SWITCHES,
            current_tid: MAIN_THREAD_TID,
            next_tid: DEFAULT_WORKER_TID_START,
            next_slot: 0,
            threads: BTreeMap::new(),
            run_queue: VecDeque::new(),
            mutexes: HashMap::new(),
            mutexattr_type: HashMap::new(),
            cond_waiters: HashMap::new(),
            cond_clock: HashMap::new(),
            condattr_clock: HashMap::new(),
            futex_waiters: HashMap::new(),
            rwlocks: HashMap::new(),
            semaphores: HashMap::new(),
            barriers: HashMap::new(),
            pthread_keys: HashMap::new(),
            pthread_key_destructors: HashMap::new(),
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
                pending_resume_errno: None,
                exit_retval: None,
                destructor_round: 0,
                destructor_cursor: 0,
                executed_slices: 0,
            });
    }

    /// 注册一个协作式工作线程（独立栈池与 TLS 槽位由外层在首次切换前按需映射）
    pub fn register_worker(&mut self, entry_pc: u64, arg_x0: u64) -> u64 {
        const MAX_WORKER_VA: u64 = 0x0001_0000_0000_0000;
        let tid = self.next_tid;
        self.next_tid = self.next_tid.saturating_add(1);
        if entry_pc == 0 {
            return tid;
        }
        let slot = self.next_slot;
        let Some(stack_base) = slot
            .checked_mul(WORKER_STACK_SIZE)
            .and_then(|off| WORKER_STACK_POOL_BASE.checked_add(off))
        else {
            return 0;
        };
        let Some(stack_end) = stack_base.checked_add(WORKER_STACK_SIZE) else {
            return 0;
        };
        let Some(tls_base) = slot
            .checked_mul(WORKER_TLS_SIZE)
            .and_then(|off| WORKER_TLS_POOL_BASE.checked_add(off))
        else {
            return 0;
        };
        let Some(tls_end) = tls_base.checked_add(WORKER_TLS_SIZE) else {
            return 0;
        };
        if stack_end > MAX_WORKER_VA || tls_end > MAX_WORKER_VA {
            return 0;
        }
        self.next_slot = self.next_slot.saturating_add(1);

        let stack_top = (stack_end - 0x100) & !0xFu64;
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
                pending_resume_errno: None,
                exit_retval: None,
                destructor_round: 0,
                destructor_cursor: 0,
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

    // ========================================================================
    // pthread_mutex & pthread_mutexattr
    // ========================================================================

    pub fn mutexattr_init(&mut self, attr: u64) {
        if attr != 0 {
            self.mutexattr_type.insert(attr, PTHREAD_MUTEX_NORMAL);
        }
    }

    pub fn mutexattr_settype(&mut self, attr: u64, kind: i32) -> u64 {
        if !matches!(
            kind,
            PTHREAD_MUTEX_NORMAL | PTHREAD_MUTEX_RECURSIVE | PTHREAD_MUTEX_ERRORCHECK
        ) {
            return PTHREAD_EINVAL;
        }
        if attr != 0 {
            self.mutexattr_type.insert(attr, kind);
        }
        0
    }

    pub fn mutexattr_gettype(&self, attr: u64) -> i32 {
        self.mutexattr_type
            .get(&attr)
            .copied()
            .unwrap_or(PTHREAD_MUTEX_NORMAL)
    }

    pub fn mutexattr_destroy(&mut self, attr: u64) {
        self.mutexattr_type.remove(&attr);
    }

    pub fn mutex_init(&mut self, addr: u64, attr: u64) {
        if addr != 0 {
            let mutex_type = if attr != 0 {
                self.mutexattr_gettype(attr)
            } else {
                PTHREAD_MUTEX_NORMAL
            };
            self.mutexes.insert(
                addr,
                MutexState {
                    owner: None,
                    lock_count: 0,
                    mutex_type,
                    waiters: VecDeque::new(),
                },
            );
        }
    }

    pub fn mutex_destroy(&mut self, addr: u64) {
        self.mutexes.remove(&addr);
    }

    pub fn mutex_try_acquire(&mut self, addr: u64, tid: u64) -> MutexAcquireResult {
        self.mutex_try_acquire_with_mode(addr, tid, false)
    }

    pub fn mutex_try_acquire_trylock(&mut self, addr: u64, tid: u64) -> MutexAcquireResult {
        self.mutex_try_acquire_with_mode(addr, tid, true)
    }

    fn mutex_try_acquire_with_mode(
        &mut self,
        addr: u64,
        tid: u64,
        is_trylock: bool,
    ) -> MutexAcquireResult {
        if addr == 0 {
            return MutexAcquireResult::Acquired;
        }
        let m = self.mutexes.entry(addr).or_default();
        match m.owner {
            None => {
                m.owner = Some(tid);
                m.lock_count = 1;
                MutexAcquireResult::Acquired
            }
            Some(owner) if owner == tid => match m.mutex_type {
                PTHREAD_MUTEX_RECURSIVE => {
                    m.lock_count = m.lock_count.saturating_add(1);
                    MutexAcquireResult::Acquired
                }
                PTHREAD_MUTEX_ERRORCHECK => MutexAcquireResult::Deadlock,
                _ if is_trylock => MutexAcquireResult::Busy,
                _ => MutexAcquireResult::Acquired,
            },
            Some(_) => MutexAcquireResult::Busy,
        }
    }

    pub fn mutex_unlock(&mut self, addr: u64, tid: u64) -> u64 {
        if addr == 0 {
            return 0;
        }
        let mut handoff_waiter: Option<(u64, u64)> = None;
        if let Some(m) = self.mutexes.get_mut(&addr) {
            if m.mutex_type == PTHREAD_MUTEX_ERRORCHECK && m.owner != Some(tid) {
                return PTHREAD_EPERM;
            }
            if m.owner == Some(tid) || m.owner.is_none() {
                if m.lock_count > 1 && m.owner == Some(tid) {
                    m.lock_count -= 1;
                    return 0;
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
        0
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
            let _ = self.mutex_unlock(addr, tid);
        }
    }

    // ========================================================================
    // pthread_cond & pthread_condattr
    // ========================================================================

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
        if mutex == 0
            || matches!(
                self.mutex_try_acquire(mutex, tid),
                MutexAcquireResult::Acquired
            )
        {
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

    // ========================================================================
    // SYS_futex
    // ========================================================================

    pub fn enqueue_futex_waiter(
        &mut self,
        uaddr: u64,
        bitset: u32,
        clk_id: i32,
        tid: u64,
        deadline_ns: Option<u64>,
    ) {
        if let Some(t) = self.threads.get_mut(&tid) {
            t.state = ThreadBlockState::BlockedFutex {
                uaddr,
                bitset,
                clk_id,
                deadline_ns,
            };
        }
        let q = self.futex_waiters.entry(uaddr).or_default();
        if !q.contains(&tid) {
            q.push_back(tid);
        }
    }

    pub fn futex_wake(&mut self, uaddr: u64, max_wake: usize, bitset: u32) -> usize {
        if max_wake == 0 || bitset == 0 {
            return 0;
        }
        let Some(mut q) = self.futex_waiters.remove(&uaddr) else {
            return 0;
        };
        let mut remaining = VecDeque::new();
        let mut woken = Vec::new();
        while let Some(tid) = q.pop_front() {
            match self.threads.get(&tid).map(|t| t.state) {
                Some(ThreadBlockState::BlockedFutex {
                    uaddr: u,
                    bitset: w_bits,
                    ..
                }) if u == uaddr => {
                    if woken.len() < max_wake && (w_bits & bitset) != 0 {
                        woken.push(tid);
                    } else {
                        remaining.push_back(tid);
                    }
                }
                _ => {}
            }
        }
        if !remaining.is_empty() {
            self.futex_waiters.insert(uaddr, remaining);
        }
        for &tid in &woken {
            if let Some(t) = self.threads.get_mut(&tid) {
                t.state = ThreadBlockState::Ready;
                t.pending_resume_ret = Some(0);
            }
            if !self.run_queue.contains(&tid) {
                self.run_queue.push_back(tid);
            }
        }
        woken.len()
    }

    pub fn futex_requeue(
        &mut self,
        uaddr: u64,
        uaddr2: u64,
        max_wake: usize,
        max_requeue: usize,
    ) -> usize {
        let (woken, requeued) = self.futex_requeue_counts(uaddr, uaddr2, max_wake, max_requeue);
        woken + requeued
    }

    pub fn futex_requeue_counts(
        &mut self,
        uaddr: u64,
        uaddr2: u64,
        max_wake: usize,
        max_requeue: usize,
    ) -> (usize, usize) {
        let Some(mut q) = self.futex_waiters.remove(&uaddr) else {
            return (0, 0);
        };
        let mut woken = Vec::new();
        let mut requeued = Vec::new();
        let mut remaining = VecDeque::new();
        while let Some(tid) = q.pop_front() {
            match self.threads.get(&tid).map(|t| t.state) {
                Some(ThreadBlockState::BlockedFutex { uaddr: u, .. }) if u == uaddr => {
                    if woken.len() < max_wake {
                        woken.push(tid);
                    } else if requeued.len() < max_requeue {
                        requeued.push(tid);
                    } else {
                        remaining.push_back(tid);
                    }
                }
                _ => {}
            }
        }
        if !remaining.is_empty() {
            self.futex_waiters.insert(uaddr, remaining);
        }
        for &tid in &woken {
            if let Some(t) = self.threads.get_mut(&tid) {
                t.state = ThreadBlockState::Ready;
                t.pending_resume_ret = Some(0);
            }
            if !self.run_queue.contains(&tid) {
                self.run_queue.push_back(tid);
            }
        }
        if !requeued.is_empty() {
            let dest = self.futex_waiters.entry(uaddr2).or_default();
            for &tid in &requeued {
                if let Some(t) = self.threads.get_mut(&tid) {
                    if let ThreadBlockState::BlockedFutex {
                        uaddr: ref mut cur_uaddr,
                        ..
                    } = t.state
                    {
                        *cur_uaddr = uaddr2;
                    }
                }
                if !dest.contains(&tid) {
                    dest.push_back(tid);
                }
            }
        }
        (woken.len(), requeued.len())
    }

    // ========================================================================
    // pthread_rwlock_*
    // ========================================================================

    pub fn rwlock_init(&mut self, addr: u64) {
        if addr != 0 {
            self.rwlocks.insert(addr, RwLockState::default());
        }
    }

    pub fn rwlock_destroy(&mut self, addr: u64) {
        self.rwlocks.remove(&addr);
    }

    pub fn rwlock_try_rdlock(&mut self, addr: u64, tid: u64) -> bool {
        if addr == 0 {
            return true;
        }
        let rw = self.rwlocks.entry(addr).or_default();
        if rw.writer.is_some() {
            return false;
        }
        if let Some((_, cnt)) = rw.readers.iter_mut().find(|(t, _)| *t == tid) {
            *cnt = cnt.saturating_add(1);
            return true;
        }
        // 若已有写等待者排队则让新读者排队，防止写饥饿
        if rw.waiters.iter().any(|&(_, is_w)| is_w) {
            return false;
        }
        rw.readers.push((tid, 1));
        true
    }

    pub fn rwlock_try_wrlock(&mut self, addr: u64, tid: u64) -> bool {
        if addr == 0 {
            return true;
        }
        let rw = self.rwlocks.entry(addr).or_default();
        if rw.writer.is_none() && rw.readers.is_empty() {
            rw.writer = Some(tid);
            true
        } else {
            false
        }
    }

    pub fn enqueue_rwlock_waiter(&mut self, addr: u64, tid: u64, is_write: bool) {
        if let Some(t) = self.threads.get_mut(&tid) {
            t.state = ThreadBlockState::BlockedRwLock {
                rwlock: addr,
                is_write,
            };
        }
        let rw = self.rwlocks.entry(addr).or_default();
        if !rw.waiters.iter().any(|&(t, _)| t == tid) {
            rw.waiters.push_back((tid, is_write));
        }
    }

    pub fn rwlock_unlock(&mut self, addr: u64, tid: u64) {
        if addr == 0 {
            return;
        }
        let mut to_wake = Vec::new();
        if let Some(rw) = self.rwlocks.get_mut(&addr) {
            if rw.writer == Some(tid) {
                rw.writer = None;
            } else if let Some(pos) = rw.readers.iter().position(|&(t, _)| t == tid) {
                if rw.readers[pos].1 > 1 {
                    rw.readers[pos].1 -= 1;
                    return;
                }
                rw.readers.remove(pos);
            } else {
                return;
            }

            if rw.writer.is_none() && rw.readers.is_empty() {
                while let Some(&(wtid, is_write)) = rw.waiters.front() {
                    let valid = matches!(
                        self.threads.get(&wtid).map(|t| t.state),
                        Some(ThreadBlockState::BlockedRwLock { rwlock, is_write: w })
                            if rwlock == addr && w == is_write
                    );
                    if !valid {
                        rw.waiters.pop_front();
                        continue;
                    }
                    if is_write {
                        if !to_wake.is_empty() {
                            // 已唤醒前面一批读者，遇写者停止
                            break;
                        }
                        rw.waiters.pop_front();
                        rw.writer = Some(wtid);
                        to_wake.push(wtid);
                        break;
                    } else {
                        rw.waiters.pop_front();
                        rw.readers.push((wtid, 1));
                        to_wake.push(wtid);
                    }
                }
            }
        }
        for wtid in to_wake {
            if let Some(wt) = self.threads.get_mut(&wtid) {
                wt.state = ThreadBlockState::Ready;
                wt.pending_resume_ret = Some(0);
            }
            if !self.run_queue.contains(&wtid) {
                self.run_queue.push_back(wtid);
            }
        }
    }

    pub fn release_all_rwlocks_owned_by(&mut self, tid: u64) {
        let owned: Vec<u64> = self
            .rwlocks
            .iter()
            .filter_map(|(&addr, rw)| {
                (rw.writer == Some(tid) || rw.readers.iter().any(|&(t, _)| t == tid))
                    .then_some(addr)
            })
            .collect();
        for addr in owned {
            if let Some(rw) = self.rwlocks.get_mut(&addr) {
                if let Some((_, cnt)) = rw.readers.iter_mut().find(|(t, _)| *t == tid) {
                    *cnt = 1;
                }
            }
            self.rwlock_unlock(addr, tid);
        }
    }

    // ========================================================================
    // POSIX Semaphores (`sem_*`)
    // ========================================================================

    pub fn sem_init(&mut self, addr: u64, value: u32) {
        if addr != 0 {
            self.semaphores.insert(
                addr,
                SemState {
                    count: value,
                    waiters: VecDeque::new(),
                },
            );
        }
    }

    pub fn sem_destroy(&mut self, addr: u64) {
        self.semaphores.remove(&addr);
    }

    pub fn sem_getvalue(&self, addr: u64) -> i32 {
        self.semaphores
            .get(&addr)
            .map(|s| s.count as i32)
            .unwrap_or(0)
    }

    pub fn sem_try_wait(&mut self, addr: u64) -> bool {
        if addr == 0 {
            return false;
        }
        let s = self.semaphores.entry(addr).or_default();
        if s.count > 0 {
            s.count -= 1;
            true
        } else {
            false
        }
    }

    pub fn enqueue_sem_waiter(
        &mut self,
        sem: u64,
        clk_id: i32,
        tid: u64,
        deadline_ns: Option<u64>,
    ) {
        if let Some(t) = self.threads.get_mut(&tid) {
            t.state = ThreadBlockState::BlockedSem {
                sem,
                clk_id,
                deadline_ns,
            };
        }
        let s = self.semaphores.entry(sem).or_default();
        if !s.waiters.contains(&tid) {
            s.waiters.push_back(tid);
        }
    }

    pub fn sem_post(&mut self, addr: u64) {
        if addr == 0 {
            return;
        }
        let mut woken = None;
        let s = self.semaphores.entry(addr).or_default();
        while let Some(wtid) = s.waiters.pop_front() {
            if matches!(
                self.threads.get(&wtid).map(|t| t.state),
                Some(ThreadBlockState::BlockedSem { sem, .. }) if sem == addr
            ) {
                woken = Some(wtid);
                break;
            }
        }
        if let Some(wtid) = woken {
            if let Some(wt) = self.threads.get_mut(&wtid) {
                wt.state = ThreadBlockState::Ready;
                wt.pending_resume_ret = Some(0);
                wt.pending_resume_errno = None;
            }
            if !self.run_queue.contains(&wtid) {
                self.run_queue.push_back(wtid);
            }
        } else {
            s.count = s.count.saturating_add(1);
        }
    }

    // ========================================================================
    // POSIX Barriers (`pthread_barrier_*`)
    // ========================================================================

    pub fn barrier_init(&mut self, addr: u64, count: u32) -> u64 {
        if addr == 0 || count == 0 {
            return PTHREAD_EINVAL;
        }
        self.barriers.insert(
            addr,
            BarrierState {
                count,
                arrived: 0,
                generation: 0,
                waiters: VecDeque::new(),
            },
        );
        0
    }

    pub fn barrier_destroy(&mut self, addr: u64) -> u64 {
        if addr == 0 {
            return PTHREAD_EINVAL;
        }
        self.barriers.remove(&addr);
        0
    }

    /// 到达屏障：
    /// - 返回 `Ok(Some(rc))`：无需阻塞（最后一个到达者返回 `PTHREAD_BARRIER_SERIAL_THREAD`）
    /// - 返回 `Ok(None)`：需要阻塞等待（同时返回当前 `generation`）
    /// - 返回 `Err(errno)`：无效屏障
    pub fn barrier_arrive(&mut self, addr: u64, cur_tid: u64) -> Result<Result<u64, u64>, u64> {
        let Some(b) = self.barriers.get_mut(&addr) else {
            return Err(PTHREAD_EINVAL);
        };
        if b.count <= 1 {
            b.generation = b.generation.wrapping_add(1);
            return Ok(Ok(PTHREAD_BARRIER_SERIAL_THREAD));
        }
        b.arrived += 1;
        if b.arrived >= b.count {
            b.arrived = 0;
            let released_gen = b.generation;
            b.generation = b.generation.wrapping_add(1);
            let waiters: Vec<u64> = b.waiters.drain(..).collect();
            for wtid in waiters {
                if matches!(
                    self.threads.get(&wtid).map(|t| t.state),
                    Some(ThreadBlockState::BlockedBarrier {
                        barrier,
                        generation,
                    }) if barrier == addr && generation == released_gen
                ) {
                    if let Some(wt) = self.threads.get_mut(&wtid) {
                        wt.state = ThreadBlockState::Ready;
                        wt.pending_resume_ret = Some(0);
                    }
                    if !self.run_queue.contains(&wtid) {
                        self.run_queue.push_back(wtid);
                    }
                }
            }
            return Ok(Ok(PTHREAD_BARRIER_SERIAL_THREAD));
        }
        let gen = b.generation;
        if self.in_scheduler_loop && self.has_other_live_threads(cur_tid) {
            Ok(Err(gen))
        } else {
            // 单线程防死锁兜底
            if let Some(b) = self.barriers.get_mut(&addr) {
                b.arrived = 0;
                b.generation = b.generation.wrapping_add(1);
            }
            Ok(Ok(PTHREAD_BARRIER_SERIAL_THREAD))
        }
    }

    pub fn enqueue_barrier_waiter(&mut self, barrier: u64, generation: u64, tid: u64) {
        if let Some(t) = self.threads.get_mut(&tid) {
            t.state = ThreadBlockState::BlockedBarrier {
                barrier,
                generation,
            };
        }
        if let Some(b) = self.barriers.get_mut(&barrier) {
            if !b.waiters.contains(&tid) {
                b.waiters.push_back(tid);
            }
        }
    }

    // ========================================================================
    // pthread_key destructors
    // ========================================================================

    pub fn delete_pthread_key(&mut self, key: u32) {
        self.pthread_key_destructors.remove(&key);
        self.pthread_keys.retain(|&(_, k), _| k != key);
    }

    /// 按 POSIX `PTHREAD_DESTRUCTOR_ITERATIONS` (4 轮) 顺序弹出工作线程下一个待执行的非空键析构器 `(destructor_pc, value)`，
    /// 弹出前先将该键对应的线程私有值清零。
    pub fn pop_next_key_destructor(&mut self, tid: u64) -> Option<(u64, u64)> {
        loop {
            let (round, cursor) = {
                let t = self.threads.get(&tid)?;
                if t.destructor_round >= PTHREAD_DESTRUCTOR_ITERATIONS {
                    return None;
                }
                (t.destructor_round, t.destructor_cursor)
            };
            let next = self
                .pthread_keys
                .iter()
                .filter_map(|(&(t_id, key), &val)| {
                    if t_id == tid && key > cursor && val != 0 {
                        let dtor = self.pthread_key_destructors.get(&key).copied().unwrap_or(0);
                        (dtor != 0).then_some((key, dtor, val))
                    } else {
                        None
                    }
                })
                .min_by_key(|&(key, _, _)| key);
            if let Some((key, dtor, val)) = next {
                self.pthread_keys.remove(&(tid, key));
                if let Some(t) = self.threads.get_mut(&tid) {
                    t.destructor_cursor = key;
                }
                return Some((dtor, val));
            }
            if cursor == 0 {
                return None;
            }
            if let Some(t) = self.threads.get_mut(&tid) {
                t.destructor_round = round.saturating_add(1);
                t.destructor_cursor = 0;
            }
        }
    }

    // ========================================================================
    // Thread finish, timers & deadlock fallback
    // ========================================================================

    /// 结束工作线程，释放其持有的互斥锁与读写锁并唤醒阻塞在 `pthread_join` 上的等待者，返回待写回的 `retval_ptr` 列表
    pub fn finish_thread_collect_join_ptrs(&mut self, tid: u64, retval: u64) -> Vec<u64> {
        if let Some(t) = self.threads.get_mut(&tid) {
            t.state = ThreadBlockState::Finished(retval);
            t.saved_ctx = None;
        }
        self.pthread_keys.retain(|&(t_id, _), _| t_id != tid);
        self.release_all_mutexes_owned_by(tid);
        self.release_all_rwlocks_owned_by(tid);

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

    /// 查询是否存在带超时的睡眠、条件等待、futex 等待或信号量等待线程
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
                        | ThreadBlockState::BlockedFutex {
                            deadline_ns: Some(_),
                            ..
                        }
                        | ThreadBlockState::BlockedSem {
                            deadline_ns: Some(_),
                            ..
                        }
                )
        })
    }

    /// 跨时钟域计算所有带超时的睡眠 / 条件等待 / futex / 信号量等待线程中距离各自当前时间最近的剩余纳秒差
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
                }
                | ThreadBlockState::BlockedFutex {
                    clk_id,
                    deadline_ns: Some(dl),
                    ..
                }
                | ThreadBlockState::BlockedSem {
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

    /// 唤醒所有已到期的睡眠、定时条件等待、定时 futex 等待与定时信号量等待线程（返回唤醒数量）
    pub fn wake_expired_timers<F>(&mut self, now_for_clk: F) -> usize
    where
        F: Fn(i32) -> u64,
    {
        let mut expired_sleep = Vec::new();
        let mut expired_cond = Vec::new();
        let mut expired_futex = Vec::new();
        let mut expired_sem = Vec::new();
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
                ThreadBlockState::BlockedFutex {
                    uaddr,
                    clk_id,
                    deadline_ns: Some(dl),
                    ..
                } if now_for_clk(clk_id) >= dl => {
                    expired_futex.push((tid, uaddr));
                }
                ThreadBlockState::BlockedSem {
                    sem,
                    clk_id,
                    deadline_ns: Some(dl),
                } if now_for_clk(clk_id) >= dl => {
                    expired_sem.push((tid, sem));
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
        for (tid, uaddr) in expired_futex {
            if let Some(q) = self.futex_waiters.get_mut(&uaddr) {
                q.retain(|&w| w != tid);
            }
            if let Some(t) = self.threads.get_mut(&tid) {
                t.state = ThreadBlockState::Ready;
                t.pending_resume_ret = Some((-110i64) as u64);
            }
            if !self.run_queue.contains(&tid) {
                self.run_queue.push_back(tid);
            }
            woken += 1;
        }
        for (tid, sem) in expired_sem {
            if let Some(s) = self.semaphores.get_mut(&sem) {
                s.waiters.retain(|&w| w != tid);
            }
            if let Some(t) = self.threads.get_mut(&tid) {
                t.state = ThreadBlockState::Ready;
                t.pending_resume_ret = Some((-1i64) as u64);
                t.pending_resume_errno = Some(PTHREAD_ETIMEDOUT as i32);
            }
            if !self.run_queue.contains(&tid) {
                self.run_queue.push_back(tid);
            }
            woken += 1;
        }
        woken
    }

    /// 死锁兜底：检查主线程是否正处于阻塞状态
    pub fn has_blocked_main(&self) -> bool {
        self.threads.get(&MAIN_THREAD_TID).is_some_and(|t| {
            matches!(
                t.state,
                ThreadBlockState::BlockedCond { .. }
                    | ThreadBlockState::BlockedMutex { .. }
                    | ThreadBlockState::BlockedJoin { .. }
                    | ThreadBlockState::BlockedFutex { .. }
                    | ThreadBlockState::BlockedRwLock { .. }
                    | ThreadBlockState::BlockedSem { .. }
                    | ThreadBlockState::BlockedBarrier { .. }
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
            ThreadBlockState::BlockedFutex { uaddr, .. } => {
                if let Some(q) = self.futex_waiters.get_mut(&uaddr) {
                    q.retain(|&w| w != MAIN_THREAD_TID);
                }
                if let Some(t) = self.threads.get_mut(&MAIN_THREAD_TID) {
                    t.state = ThreadBlockState::Ready;
                    t.pending_resume_ret = Some((-110i64) as u64);
                }
                if !self.run_queue.contains(&MAIN_THREAD_TID) {
                    self.run_queue.push_back(MAIN_THREAD_TID);
                }
                true
            }
            ThreadBlockState::BlockedRwLock { rwlock, is_write } => {
                let rw = self.rwlocks.entry(rwlock).or_default();
                rw.waiters.retain(|&(w, _)| w != MAIN_THREAD_TID);
                if is_write {
                    rw.readers.clear();
                    rw.writer = Some(MAIN_THREAD_TID);
                } else {
                    rw.writer = None;
                    if !rw.readers.iter().any(|&(t, _)| t == MAIN_THREAD_TID) {
                        rw.readers.push((MAIN_THREAD_TID, 1));
                    }
                }
                if let Some(t) = self.threads.get_mut(&MAIN_THREAD_TID) {
                    t.state = ThreadBlockState::Ready;
                    t.pending_resume_ret = Some(0);
                }
                if !self.run_queue.contains(&MAIN_THREAD_TID) {
                    self.run_queue.push_back(MAIN_THREAD_TID);
                }
                true
            }
            ThreadBlockState::BlockedSem { sem, .. } => {
                if let Some(s) = self.semaphores.get_mut(&sem) {
                    s.waiters.retain(|&w| w != MAIN_THREAD_TID);
                }
                if let Some(t) = self.threads.get_mut(&MAIN_THREAD_TID) {
                    t.state = ThreadBlockState::Ready;
                    t.pending_resume_ret = Some((-1i64) as u64);
                    t.pending_resume_errno = Some(PTHREAD_ETIMEDOUT as i32);
                }
                if !self.run_queue.contains(&MAIN_THREAD_TID) {
                    self.run_queue.push_back(MAIN_THREAD_TID);
                }
                true
            }
            ThreadBlockState::BlockedBarrier { barrier, .. } => {
                if let Some(b) = self.barriers.get_mut(&barrier) {
                    b.waiters.retain(|&w| w != MAIN_THREAD_TID);
                    b.arrived = b.arrived.saturating_sub(1);
                }
                if let Some(t) = self.threads.get_mut(&MAIN_THREAD_TID) {
                    t.state = ThreadBlockState::Ready;
                    t.pending_resume_ret = Some(0);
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

    // ========================================================================
    // .rtape v3 Export / Restore
    // ========================================================================

    pub(crate) fn export_tape_state(&self) -> ThreadManagerTapeState {
        let mut mutexes: Vec<(u64, MutexTapeState)> = self
            .mutexes
            .iter()
            .map(|(&addr, m)| {
                (
                    addr,
                    MutexTapeState {
                        owner: m.owner,
                        lock_count: m.lock_count,
                        mutex_type: m.mutex_type,
                        waiters: m.waiters.iter().copied().collect(),
                    },
                )
            })
            .collect();
        mutexes.sort_by_key(|(addr, _)| *addr);

        let mut mutexattr_type: Vec<(u64, i32)> =
            self.mutexattr_type.iter().map(|(&k, &v)| (k, v)).collect();
        mutexattr_type.sort_by_key(|&(k, _)| k);

        let mut cond_waiters: Vec<(u64, Vec<u64>)> = self
            .cond_waiters
            .iter()
            .map(|(&k, q)| (k, q.iter().copied().collect()))
            .collect();
        cond_waiters.sort_by_key(|(k, _)| *k);

        let mut cond_clock: Vec<(u64, i32)> =
            self.cond_clock.iter().map(|(&k, &v)| (k, v)).collect();
        cond_clock.sort_by_key(|&(k, _)| k);

        let mut condattr_clock: Vec<(u64, i32)> =
            self.condattr_clock.iter().map(|(&k, &v)| (k, v)).collect();
        condattr_clock.sort_by_key(|&(k, _)| k);

        let mut futex_waiters: Vec<(u64, Vec<u64>)> = self
            .futex_waiters
            .iter()
            .map(|(&k, q)| (k, q.iter().copied().collect()))
            .collect();
        futex_waiters.sort_by_key(|(k, _)| *k);

        let mut rwlocks: Vec<(u64, RwLockTapeState)> = self
            .rwlocks
            .iter()
            .map(|(&addr, rw)| {
                (
                    addr,
                    RwLockTapeState {
                        readers: rw.readers.clone(),
                        writer: rw.writer,
                        waiters: rw.waiters.iter().copied().collect(),
                    },
                )
            })
            .collect();
        rwlocks.sort_by_key(|(addr, _)| *addr);

        let mut semaphores: Vec<(u64, SemTapeState)> = self
            .semaphores
            .iter()
            .map(|(&addr, s)| {
                (
                    addr,
                    SemTapeState {
                        count: s.count,
                        waiters: s.waiters.iter().copied().collect(),
                    },
                )
            })
            .collect();
        semaphores.sort_by_key(|(addr, _)| *addr);

        let mut barriers: Vec<(u64, BarrierTapeState)> = self
            .barriers
            .iter()
            .map(|(&addr, b)| {
                (
                    addr,
                    BarrierTapeState {
                        count: b.count,
                        arrived: b.arrived,
                        generation: b.generation,
                        waiters: b.waiters.iter().copied().collect(),
                    },
                )
            })
            .collect();
        barriers.sort_by_key(|(addr, _)| *addr);

        let mut pthread_keys: Vec<(u64, u32, u64)> = self
            .pthread_keys
            .iter()
            .map(|(&(tid, k), &v)| (tid, k, v))
            .collect();
        pthread_keys.sort_by_key(|&(tid, k, _)| (tid, k));

        let mut pthread_key_destructors: Vec<(u32, u64)> = self
            .pthread_key_destructors
            .iter()
            .map(|(&k, &v)| (k, v))
            .collect();
        pthread_key_destructors.sort_by_key(|&(k, _)| k);

        ThreadManagerTapeState {
            current_tid: self.current_tid,
            next_tid: self.next_tid,
            next_slot: self.next_slot,
            slice_insns: self.slice_insns,
            max_switches: self.max_switches,
            threads: self.threads.values().cloned().collect(),
            run_queue: self.run_queue.iter().copied().collect(),
            mutexes,
            mutexattr_type,
            cond_waiters,
            cond_clock,
            condattr_clock,
            futex_waiters,
            rwlocks,
            semaphores,
            barriers,
            pthread_keys,
            pthread_key_destructors,
        }
    }

    pub(crate) fn restore_tape_state(&mut self, state: ThreadManagerTapeState) {
        self.in_scheduler_loop = false;
        self.pending_yield = None;
        self.current_tid = state.current_tid;
        self.next_tid = state.next_tid;
        self.next_slot = state.next_slot;
        self.slice_insns = state.slice_insns.max(1);
        self.max_switches = state.max_switches.max(1);
        self.threads = state.threads.into_iter().map(|t| (t.tid, t)).collect();
        self.run_queue = state.run_queue.into_iter().collect();
        self.mutexes = state
            .mutexes
            .into_iter()
            .map(|(addr, m)| {
                (
                    addr,
                    MutexState {
                        owner: m.owner,
                        lock_count: m.lock_count,
                        mutex_type: m.mutex_type,
                        waiters: m.waiters.into_iter().collect(),
                    },
                )
            })
            .collect();
        self.mutexattr_type = state.mutexattr_type.into_iter().collect();
        self.cond_waiters = state
            .cond_waiters
            .into_iter()
            .map(|(k, v)| (k, v.into_iter().collect()))
            .collect();
        self.cond_clock = state.cond_clock.into_iter().collect();
        self.condattr_clock = state.condattr_clock.into_iter().collect();
        self.futex_waiters = state
            .futex_waiters
            .into_iter()
            .map(|(k, v)| (k, v.into_iter().collect()))
            .collect();
        self.rwlocks = state
            .rwlocks
            .into_iter()
            .map(|(addr, rw)| {
                (
                    addr,
                    RwLockState {
                        readers: rw.readers,
                        writer: rw.writer,
                        waiters: rw.waiters.into_iter().collect(),
                    },
                )
            })
            .collect();
        self.semaphores = state
            .semaphores
            .into_iter()
            .map(|(addr, s)| {
                (
                    addr,
                    SemState {
                        count: s.count,
                        waiters: s.waiters.into_iter().collect(),
                    },
                )
            })
            .collect();
        self.barriers = state
            .barriers
            .into_iter()
            .map(|(addr, b)| {
                (
                    addr,
                    BarrierState {
                        count: b.count,
                        arrived: b.arrived,
                        generation: b.generation,
                        waiters: b.waiters.into_iter().collect(),
                    },
                )
            })
            .collect();
        self.pthread_keys = state
            .pthread_keys
            .into_iter()
            .map(|(tid, k, v)| ((tid, k), v))
            .collect();
        self.pthread_key_destructors = state.pthread_key_destructors.into_iter().collect();
    }

    pub fn reset_for_tape_restore(&mut self) {
        self.in_scheduler_loop = false;
        self.current_tid = MAIN_THREAD_TID;
        self.next_tid = DEFAULT_WORKER_TID_START;
        self.next_slot = 0;
        self.threads.clear();
        self.run_queue.clear();
        self.mutexes.clear();
        self.mutexattr_type.clear();
        self.cond_waiters.clear();
        self.cond_clock.clear();
        self.condattr_clock.clear();
        self.futex_waiters.clear();
        self.rwlocks.clear();
        self.semaphores.clear();
        self.barriers.clear();
        self.pthread_keys.clear();
        self.pthread_key_destructors.clear();
        self.pending_yield = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mutex_self_trylock_and_lock_abi() {
        let mut tm = ThreadManager::new();
        let m_normal = 0x1000u64;
        let m_rec = 0x2000u64;
        let m_err = 0x3000u64;
        let attr_rec = 0x4000u64;
        let attr_err = 0x4100u64;

        tm.mutex_init(m_normal, 0);
        tm.mutexattr_settype(attr_rec, PTHREAD_MUTEX_RECURSIVE);
        tm.mutex_init(m_rec, attr_rec);
        tm.mutexattr_settype(attr_err, PTHREAD_MUTEX_ERRORCHECK);
        tm.mutex_init(m_err, attr_err);

        // NORMAL: self-trylock -> Busy (no lock_count bump), single unlock frees mutex
        assert_eq!(
            tm.mutex_try_acquire(m_normal, MAIN_THREAD_TID),
            MutexAcquireResult::Acquired
        );
        assert_eq!(
            tm.mutex_try_acquire_trylock(m_normal, MAIN_THREAD_TID),
            MutexAcquireResult::Busy
        );
        assert_eq!(tm.mutex_unlock(m_normal, MAIN_THREAD_TID), 0);
        assert_eq!(
            tm.mutex_try_acquire_trylock(m_normal, 0x1001),
            MutexAcquireResult::Acquired
        );

        // RECURSIVE: self-trylock increments lock_count, requires matching unlocks
        assert_eq!(
            tm.mutex_try_acquire(m_rec, MAIN_THREAD_TID),
            MutexAcquireResult::Acquired
        );
        assert_eq!(
            tm.mutex_try_acquire_trylock(m_rec, MAIN_THREAD_TID),
            MutexAcquireResult::Acquired
        );
        assert_eq!(tm.mutex_unlock(m_rec, MAIN_THREAD_TID), 0);
        assert_eq!(
            tm.mutex_try_acquire_trylock(m_rec, 0x1001),
            MutexAcquireResult::Busy
        );
        assert_eq!(tm.mutex_unlock(m_rec, MAIN_THREAD_TID), 0);
        assert_eq!(
            tm.mutex_try_acquire_trylock(m_rec, 0x1001),
            MutexAcquireResult::Acquired
        );

        // ERRORCHECK: self-lock and self-trylock return Deadlock
        assert_eq!(
            tm.mutex_try_acquire(m_err, MAIN_THREAD_TID),
            MutexAcquireResult::Acquired
        );
        assert_eq!(
            tm.mutex_try_acquire(m_err, MAIN_THREAD_TID),
            MutexAcquireResult::Deadlock
        );
        assert_eq!(
            tm.mutex_try_acquire_trylock(m_err, MAIN_THREAD_TID),
            MutexAcquireResult::Deadlock
        );
    }

    #[test]
    fn test_futex_requeue_counts_and_worker_slot_bounds() {
        let mut tm = ThreadManager::new();
        let w1 = tm.register_worker(0x4000_0000, 1);
        let w2 = tm.register_worker(0x4000_0000, 2);
        let w3 = tm.register_worker(0x4000_0000, 3);
        assert!(w1 != 0 && w2 != 0 && w3 != 0);

        let u1 = 0x5000_0000;
        let u2 = 0x5000_0004;
        tm.enqueue_futex_waiter(u1, u32::MAX, 1, w1, None);
        tm.enqueue_futex_waiter(u1, u32::MAX, 1, w2, None);
        tm.enqueue_futex_waiter(u1, u32::MAX, 1, w3, None);

        let (woken, requeued) = tm.futex_requeue_counts(u1, u2, 1, 1);
        assert_eq!((woken, requeued), (1, 1));
        assert_eq!(tm.futex_wake(u2, 10, u32::MAX), 1);
        assert_eq!(tm.futex_wake(u1, 10, u32::MAX), 1);

        // Overflowing next_slot must fail cleanly with tid == 0
        tm.next_slot = u64::MAX / WORKER_STACK_SIZE + 1;
        assert_eq!(tm.register_worker(0x4000_0000, 0), 0);
    }
}
