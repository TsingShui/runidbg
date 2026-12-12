use unicorn_engine::RegisterARM64;

use crate::backend::{BackendWithData, CpuBackend};
use crate::memory::{read_guest_u64, MemoryManager};
use crate::os::vfs::VirtualFs;

use super::builtin::HleBuiltin;
use super::dispatch::{HleCallArgs, HleExecResult};
use super::hle_helpers::{c_errno_ret, JMPBUF_REGS};
use super::table::{TrampolineTable, PTHREAD_ONCE_STUB_ADDR};

pub(super) fn try_execute<B, D, F>(
    uc: &mut B,
    builtin: HleBuiltin,
    args: &HleCallArgs,
    get_state: &mut F,
) -> HleExecResult
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut TrampolineTable, &mut MemoryManager, &mut VirtualFs),
{
    let HleCallArgs { x0, x1, x2, x3, .. } = *args;
    let ret: u64 = match builtin {
        HleBuiltin::PthreadEqual => u64::from(x0 == x1),
        HleBuiltin::PthreadAttrInit => {
            if x0 != 0 {
                let zeros = [0u8; 56];
                let _ = uc.mem_write(x0, &zeros);
                0
            } else {
                crate::os::vfs::EINVAL.unsigned_abs()
            }
        }
        HleBuiltin::PthreadAttrDestroy => 0,
        HleBuiltin::PthreadAttrSetDetachState => {
            let state = x1 as i32;
            if x0 == 0 || (state != 0 && state != 1) {
                crate::os::vfs::EINVAL.unsigned_abs()
            } else {
                let _ = uc.mem_write(x0, &(state as u32).to_le_bytes());
                0
            }
        }
        HleBuiltin::PthreadAttrGetDetachState => {
            let mut buf = [0u8; 4];
            if x0 == 0 || x1 == 0 || uc.mem_read(x0, &mut buf).is_err() {
                crate::os::vfs::EINVAL.unsigned_abs()
            } else {
                let state = (u32::from_le_bytes(buf) & 1) as i32;
                let _ = uc.mem_write(x1, &state.to_le_bytes());
                0
            }
        }
        HleBuiltin::PthreadOnce => {
            // int pthread_once(pthread_once_t *once_control, void (*init_routine)(void))
            let mut cur = [0u8; 4];
            if x0 != 0
                && x1 != 0
                && uc.mem_read(x0, &mut cur).is_ok()
                && u32::from_le_bytes(cur) == 0
            {
                let _ = uc.mem_write(x0, &1u32.to_le_bytes());
                let _ = uc.reg_write(RegisterARM64::PC, PTHREAD_ONCE_STUB_ADDR);
                return HleExecResult::EarlyReturn;
            }
            0
        }
        HleBuiltin::PthreadKeyCreate => {
            // int pthread_key_create(pthread_key_t *key, void (*destructor)(void*))
            let key = {
                let (table, _, _) = get_state(uc.get_data_mut());
                let k = table.next_pthread_key;
                table.next_pthread_key += 1;
                if x1 != 0 {
                    table.threads.pthread_key_destructors.insert(k, x1);
                }
                k
            };
            if x0 != 0 {
                let _ = uc.mem_write(x0, &key.to_le_bytes());
            }
            0
        }
        HleBuiltin::PthreadKeyDelete => {
            get_state(uc.get_data_mut())
                .0
                .threads
                .delete_pthread_key(x0 as u32);
            0
        }
        HleBuiltin::PthreadSetSpecific => {
            let (table, _, _) = get_state(uc.get_data_mut());
            let cur_tid = table.threads.current_tid;
            table.threads.pthread_keys.insert((cur_tid, x0 as u32), x1);
            0
        }
        HleBuiltin::PthreadGetSpecific => {
            let (table, _, _) = get_state(uc.get_data_mut());
            let cur_tid = table.threads.current_tid;
            table
                .threads
                .pthread_keys
                .get(&(cur_tid, x0 as u32))
                .copied()
                .unwrap_or(0)
        }
        HleBuiltin::PthreadCreate => {
            // int pthread_create(pthread_t *thread, const pthread_attr_t *attr, void *(*start_routine)(void *), void *arg)
            let tid_ptr = x0;
            let attr_ptr = x1;
            let mut attr_flags = [0u8; 4];
            let detached = attr_ptr != 0
                && uc.mem_read(attr_ptr, &mut attr_flags).is_ok()
                && (u32::from_le_bytes(attr_flags) & 1) != 0;
            let tid = {
                let threads = &mut get_state(uc.get_data_mut()).0.threads;
                let tid = threads.register_worker(x2, x3);
                if tid != 0 && detached {
                    threads.detach(tid);
                }
                tid
            };
            if tid == 0 {
                11 // EAGAIN
            } else {
                if tid_ptr != 0 {
                    let _ = uc.mem_write(tid_ptr, &tid.to_le_bytes());
                }
                0
            }
        }
        HleBuiltin::PthreadJoin => {
            // int pthread_join(pthread_t thread, void **retval)
            let yield_wait = {
                let (table, _, _) = get_state(uc.get_data_mut());
                match table.threads.thread(x0).map(|t| t.state) {
                    Some(crate::os::ThreadBlockState::Finished(val)) => {
                        if let Some(t) = table.threads.thread_mut(x0) {
                            t.joined = true;
                        }
                        Ok(Some(val))
                    }
                    Some(_) if table.threads.in_scheduler_loop => {
                        table.threads.pending_yield =
                            Some(crate::os::ThreadYieldRequest::BlockJoin {
                                target_tid: x0,
                                retval_ptr: x1,
                            });
                        Err(())
                    }
                    _ => Ok(None),
                }
            };
            match yield_wait {
                Err(()) => {
                    let _ = CpuBackend::stop(uc);
                    return HleExecResult::EarlyReturn;
                }
                Ok(val_opt) => {
                    if x1 != 0 {
                        let _ = uc.mem_write(x1, &val_opt.unwrap_or(0).to_le_bytes());
                    }
                    0
                }
            }
        }
        HleBuiltin::PthreadDetach => {
            get_state(uc.get_data_mut()).0.threads.detach(x0);
            0
        }
        HleBuiltin::PthreadExit => {
            // void pthread_exit(void *retval)
            let exit_worker = {
                let (table, _, _) = get_state(uc.get_data_mut());
                if table.threads.in_scheduler_loop
                    && table.threads.current_tid != crate::os::MAIN_THREAD_TID
                {
                    table.threads.pending_yield =
                        Some(crate::os::ThreadYieldRequest::ExitWorker { retval: x0 });
                    true
                } else {
                    false
                }
            };
            if exit_worker {
                let _ = CpuBackend::stop(uc);
                return HleExecResult::EarlyReturn;
            }
            get_state(uc.get_data_mut()).2.stop_requested = true;
            let _ = uc.reg_write(RegisterARM64::X0, x0);
            let _ = CpuBackend::stop(uc);
            return HleExecResult::EarlyReturn;
        }
        HleBuiltin::SchedYield => {
            let should_yield = {
                let (table, _, _) = get_state(uc.get_data_mut());
                if table.threads.in_scheduler_loop && table.threads.has_ready_threads() {
                    table.threads.pending_yield = Some(crate::os::ThreadYieldRequest::YieldNow {
                        resume_ret: 0,
                        wake_ns: None,
                        from_syscall: false,
                    });
                    true
                } else {
                    false
                }
            };
            if should_yield {
                let _ = CpuBackend::stop(uc);
                return HleExecResult::EarlyReturn;
            }
            0
        }
        HleBuiltin::PthreadMutexattrInit => {
            get_state(uc.get_data_mut()).0.threads.mutexattr_init(x0);
            0
        }
        HleBuiltin::PthreadMutexattrSettype => get_state(uc.get_data_mut())
            .0
            .threads
            .mutexattr_settype(x0, x1 as i32),
        HleBuiltin::PthreadMutexattrGettype => {
            let kind = get_state(uc.get_data_mut()).0.threads.mutexattr_gettype(x0);
            if x1 != 0 {
                let _ = uc.mem_write(x1, &kind.to_le_bytes());
            }
            0
        }
        HleBuiltin::PthreadMutexattrDestroy => {
            get_state(uc.get_data_mut()).0.threads.mutexattr_destroy(x0);
            0
        }
        HleBuiltin::PthreadMutexInit => {
            get_state(uc.get_data_mut()).0.threads.mutex_init(x0, x1);
            0
        }
        HleBuiltin::PthreadMutexDestroy => {
            get_state(uc.get_data_mut()).0.threads.mutex_destroy(x0);
            0
        }
        HleBuiltin::PthreadMutexTrylock => {
            let (table, _, _) = get_state(uc.get_data_mut());
            let tid = table.threads.current_tid;
            match table.threads.mutex_try_acquire_trylock(x0, tid) {
                crate::os::MutexAcquireResult::Acquired => 0,
                crate::os::MutexAcquireResult::Busy | crate::os::MutexAcquireResult::Deadlock => {
                    crate::os::PTHREAD_EBUSY
                }
            }
        }
        HleBuiltin::PthreadMutexLock => {
            let lock_res = {
                let (table, _, _) = get_state(uc.get_data_mut());
                let tid = table.threads.current_tid;
                match table.threads.mutex_try_acquire(x0, tid) {
                    crate::os::MutexAcquireResult::Acquired => Ok(0u64),
                    crate::os::MutexAcquireResult::Deadlock => Ok(crate::os::PTHREAD_EDEADLK),
                    crate::os::MutexAcquireResult::Busy => {
                        if table.threads.in_scheduler_loop {
                            table.threads.pending_yield =
                                Some(crate::os::ThreadYieldRequest::BlockMutex {
                                    mutex: x0,
                                    resume_ret: 0,
                                });
                            Err(())
                        } else {
                            Ok(0)
                        }
                    }
                }
            };
            match lock_res {
                Err(()) => {
                    let _ = CpuBackend::stop(uc);
                    return HleExecResult::EarlyReturn;
                }
                Ok(rc) => rc,
            }
        }
        HleBuiltin::PthreadMutexUnlock => {
            let (table, _, _) = get_state(uc.get_data_mut());
            let tid = table.threads.current_tid;
            table.threads.mutex_unlock(x0, tid)
        }
        HleBuiltin::PthreadCondattrInit => {
            get_state(uc.get_data_mut()).0.threads.condattr_init(x0);
            0
        }
        HleBuiltin::PthreadCondattrSetclock => {
            get_state(uc.get_data_mut())
                .0
                .threads
                .condattr_setclock(x0, x1 as i32);
            0
        }
        HleBuiltin::PthreadCondattrGetclock => {
            let clk = get_state(uc.get_data_mut()).0.threads.condattr_getclock(x0);
            if x1 != 0 {
                let _ = uc.mem_write(x1, &clk.to_le_bytes());
            }
            0
        }
        HleBuiltin::PthreadCondattrDestroy => {
            get_state(uc.get_data_mut()).0.threads.condattr_destroy(x0);
            0
        }
        HleBuiltin::PthreadCondInit => {
            get_state(uc.get_data_mut()).0.threads.cond_init(x0, x1);
            0
        }
        HleBuiltin::PthreadCondDestroy => {
            get_state(uc.get_data_mut()).0.threads.cond_destroy(x0);
            0
        }
        HleBuiltin::PthreadCondSignal => {
            get_state(uc.get_data_mut()).0.threads.cond_signal(x0);
            0
        }
        HleBuiltin::PthreadCondBroadcast => {
            get_state(uc.get_data_mut()).0.threads.cond_broadcast(x0);
            0
        }
        HleBuiltin::PthreadCondWait => {
            let should_yield = {
                let (table, _, _) = get_state(uc.get_data_mut());
                let cur_tid = table.threads.current_tid;
                if table.threads.in_scheduler_loop && table.threads.has_other_live_threads(cur_tid)
                {
                    let _ = table.threads.mutex_unlock(x1, cur_tid);
                    let clk_id = table.threads.cond_clock_id(x0);
                    table.threads.pending_yield = Some(crate::os::ThreadYieldRequest::BlockCond {
                        cond: x0,
                        mutex: x1,
                        clk_id,
                        deadline_ns: None,
                    });
                    true
                } else {
                    false
                }
            };
            if should_yield {
                let _ = CpuBackend::stop(uc);
                return HleExecResult::EarlyReturn;
            }
            0
        }
        HleBuiltin::PthreadCondTimedwait | HleBuiltin::PthreadCondTimedwaitMonotonic => {
            let mut ts = [0u8; 16];
            if x2 == 0 || uc.mem_read(x2, &mut ts).is_err() {
                22 // EINVAL
            } else {
                let sec = i64::from_le_bytes(ts[0..8].try_into().unwrap_or([0; 8]));
                let nsec = i64::from_le_bytes(ts[8..16].try_into().unwrap_or([0; 8]));
                if sec < 0 || !(0..1_000_000_000).contains(&nsec) {
                    22 // EINVAL
                } else {
                    let deadline_ns = (sec as u64)
                        .saturating_mul(1_000_000_000)
                        .saturating_add(nsec as u64);
                    let monotonic_override =
                        matches!(builtin, HleBuiltin::PthreadCondTimedwaitMonotonic);
                    enum TimedWaitOutcome {
                        Yield,
                        TimedOut,
                    }
                    let outcome = {
                        let (table, _, vfs) = get_state(uc.get_data_mut());
                        let clk_id = if monotonic_override {
                            1
                        } else {
                            table.threads.cond_clock_id(x0)
                        };
                        let now_ns = vfs
                            .current_clock_ns_for_id(clk_id)
                            .unwrap_or(vfs.mono_clock_ns);
                        let cur_tid = table.threads.current_tid;
                        if now_ns >= deadline_ns {
                            TimedWaitOutcome::TimedOut
                        } else if table.threads.in_scheduler_loop
                            && table.threads.has_other_live_threads(cur_tid)
                        {
                            let _ = table.threads.mutex_unlock(x1, cur_tid);
                            table.threads.pending_yield =
                                Some(crate::os::ThreadYieldRequest::BlockCond {
                                    cond: x0,
                                    mutex: x1,
                                    clk_id,
                                    deadline_ns: Some(deadline_ns),
                                });
                            TimedWaitOutcome::Yield
                        } else {
                            vfs.advance_clock_nanos(deadline_ns.saturating_sub(now_ns));
                            TimedWaitOutcome::TimedOut
                        }
                    };
                    match outcome {
                        TimedWaitOutcome::Yield => {
                            let _ = CpuBackend::stop(uc);
                            return HleExecResult::EarlyReturn;
                        }
                        TimedWaitOutcome::TimedOut => crate::os::PTHREAD_ETIMEDOUT,
                    }
                }
            }
        }
        HleBuiltin::PthreadRwlockInit => {
            get_state(uc.get_data_mut()).0.threads.rwlock_init(x0);
            0
        }
        HleBuiltin::PthreadRwlockDestroy => {
            get_state(uc.get_data_mut()).0.threads.rwlock_destroy(x0);
            0
        }
        HleBuiltin::PthreadRwlockTryrdlock => {
            let (table, _, _) = get_state(uc.get_data_mut());
            let tid = table.threads.current_tid;
            if table.threads.rwlock_try_rdlock(x0, tid) {
                0
            } else {
                crate::os::PTHREAD_EBUSY
            }
        }
        HleBuiltin::PthreadRwlockRdlock => {
            let should_yield = {
                let (table, _, _) = get_state(uc.get_data_mut());
                let tid = table.threads.current_tid;
                if !table.threads.rwlock_try_rdlock(x0, tid) && table.threads.in_scheduler_loop {
                    table.threads.pending_yield =
                        Some(crate::os::ThreadYieldRequest::BlockRwLock {
                            rwlock: x0,
                            is_write: false,
                        });
                    true
                } else {
                    false
                }
            };
            if should_yield {
                let _ = CpuBackend::stop(uc);
                return HleExecResult::EarlyReturn;
            }
            0
        }
        HleBuiltin::PthreadRwlockTrywrlock => {
            let (table, _, _) = get_state(uc.get_data_mut());
            let tid = table.threads.current_tid;
            if table.threads.rwlock_try_wrlock(x0, tid) {
                0
            } else {
                crate::os::PTHREAD_EBUSY
            }
        }
        HleBuiltin::PthreadRwlockWrlock => {
            let should_yield = {
                let (table, _, _) = get_state(uc.get_data_mut());
                let tid = table.threads.current_tid;
                if !table.threads.rwlock_try_wrlock(x0, tid) && table.threads.in_scheduler_loop {
                    table.threads.pending_yield =
                        Some(crate::os::ThreadYieldRequest::BlockRwLock {
                            rwlock: x0,
                            is_write: true,
                        });
                    true
                } else {
                    false
                }
            };
            if should_yield {
                let _ = CpuBackend::stop(uc);
                return HleExecResult::EarlyReturn;
            }
            0
        }
        HleBuiltin::PthreadRwlockUnlock => {
            let (table, _, _) = get_state(uc.get_data_mut());
            let tid = table.threads.current_tid;
            table.threads.rwlock_unlock(x0, tid);
            0
        }
        HleBuiltin::SemInit => {
            // int sem_init(sem_t *sem, int pshared, unsigned int value)
            let errno_addr = get_state(uc.get_data_mut()).0.errno_addr;
            let value = x2 as u32;
            if x0 == 0 || value > i32::MAX as u32 {
                c_errno_ret(uc, errno_addr, -22)
            } else {
                get_state(uc.get_data_mut()).0.threads.sem_init(x0, value);
                0
            }
        }
        HleBuiltin::SemDestroy => {
            let errno_addr = get_state(uc.get_data_mut()).0.errno_addr;
            if x0 == 0 {
                c_errno_ret(uc, errno_addr, -22)
            } else {
                get_state(uc.get_data_mut()).0.threads.sem_destroy(x0);
                0
            }
        }
        HleBuiltin::SemGetvalue => {
            let errno_addr = get_state(uc.get_data_mut()).0.errno_addr;
            if x0 == 0 || x1 == 0 {
                c_errno_ret(uc, errno_addr, -22)
            } else {
                let val = get_state(uc.get_data_mut()).0.threads.sem_getvalue(x0);
                if uc.mem_write(x1, &val.to_le_bytes()).is_err() {
                    c_errno_ret(uc, errno_addr, -22)
                } else {
                    0
                }
            }
        }
        HleBuiltin::SemTrywait => {
            let (errno_addr, acquired) = {
                let (table, _, _) = get_state(uc.get_data_mut());
                if x0 == 0 {
                    (table.errno_addr, Err(-22i64))
                } else if table.threads.sem_try_wait(x0) {
                    (table.errno_addr, Ok(()))
                } else {
                    (table.errno_addr, Err(-11i64))
                }
            };
            match acquired {
                Ok(()) => 0,
                Err(neg_err) => c_errno_ret(uc, errno_addr, neg_err),
            }
        }
        HleBuiltin::SemWait => {
            enum SemWaitOutcome {
                Ok,
                Err(u64, i64),
                Yield,
            }
            let outcome = {
                let (table, _, _) = get_state(uc.get_data_mut());
                let errno_addr = table.errno_addr;
                if x0 == 0 {
                    SemWaitOutcome::Err(errno_addr, -22)
                } else if table.threads.sem_try_wait(x0) {
                    SemWaitOutcome::Ok
                } else {
                    let cur_tid = table.threads.current_tid;
                    if table.threads.in_scheduler_loop
                        && table.threads.has_other_live_threads(cur_tid)
                    {
                        table.threads.pending_yield =
                            Some(crate::os::ThreadYieldRequest::BlockSem {
                                sem: x0,
                                clk_id: 0,
                                deadline_ns: None,
                            });
                        SemWaitOutcome::Yield
                    } else {
                        SemWaitOutcome::Ok
                    }
                }
            };
            match outcome {
                SemWaitOutcome::Ok => 0,
                SemWaitOutcome::Err(ea, neg_err) => c_errno_ret(uc, ea, neg_err),
                SemWaitOutcome::Yield => {
                    let _ = CpuBackend::stop(uc);
                    return HleExecResult::EarlyReturn;
                }
            }
        }
        HleBuiltin::SemTimedwait => {
            // int sem_timedwait(sem_t *sem, const struct timespec *abs_timeout)
            let (errno_addr, fast_ok) = {
                let (table, _, _) = get_state(uc.get_data_mut());
                if x0 == 0 {
                    (table.errno_addr, Err(-22i64))
                } else if table.threads.sem_try_wait(x0) {
                    (table.errno_addr, Ok(true))
                } else {
                    (table.errno_addr, Ok(false))
                }
            };
            match fast_ok {
                Err(neg_err) => c_errno_ret(uc, errno_addr, neg_err),
                Ok(true) => 0,
                Ok(false) => {
                    let mut ts = [0u8; 16];
                    if x1 == 0 || uc.mem_read(x1, &mut ts).is_err() {
                        c_errno_ret(uc, errno_addr, -22)
                    } else {
                        let sec = i64::from_le_bytes(ts[0..8].try_into().unwrap_or([0; 8]));
                        let nsec = i64::from_le_bytes(ts[8..16].try_into().unwrap_or([0; 8]));
                        if sec < 0 || !(0..1_000_000_000).contains(&nsec) {
                            c_errno_ret(uc, errno_addr, -22)
                        } else {
                            let deadline_ns = (sec as u64)
                                .saturating_mul(1_000_000_000)
                                .saturating_add(nsec as u64);
                            enum SemTimedOutcome {
                                Yield,
                                TimedOut,
                            }
                            let outcome = {
                                let (table, _, vfs) = get_state(uc.get_data_mut());
                                let now_ns =
                                    vfs.current_clock_ns_for_id(0).unwrap_or(vfs.mono_clock_ns);
                                let cur_tid = table.threads.current_tid;
                                if now_ns >= deadline_ns {
                                    SemTimedOutcome::TimedOut
                                } else if table.threads.in_scheduler_loop
                                    && table.threads.has_other_live_threads(cur_tid)
                                {
                                    table.threads.pending_yield =
                                        Some(crate::os::ThreadYieldRequest::BlockSem {
                                            sem: x0,
                                            clk_id: 0,
                                            deadline_ns: Some(deadline_ns),
                                        });
                                    SemTimedOutcome::Yield
                                } else {
                                    vfs.advance_clock_nanos(deadline_ns.saturating_sub(now_ns));
                                    SemTimedOutcome::TimedOut
                                }
                            };
                            match outcome {
                                SemTimedOutcome::Yield => {
                                    let _ = CpuBackend::stop(uc);
                                    return HleExecResult::EarlyReturn;
                                }
                                SemTimedOutcome::TimedOut => c_errno_ret(uc, errno_addr, -110),
                            }
                        }
                    }
                }
            }
        }
        HleBuiltin::SemPost => {
            let errno_addr = get_state(uc.get_data_mut()).0.errno_addr;
            if x0 == 0 {
                c_errno_ret(uc, errno_addr, -22)
            } else {
                get_state(uc.get_data_mut()).0.threads.sem_post(x0);
                0
            }
        }
        HleBuiltin::PthreadBarrierInit => {
            // int pthread_barrier_init(pthread_barrier_t *barrier, const pthread_barrierattr_t *attr, unsigned count)
            get_state(uc.get_data_mut())
                .0
                .threads
                .barrier_init(x0, x2 as u32)
        }
        HleBuiltin::PthreadBarrierDestroy => {
            get_state(uc.get_data_mut()).0.threads.barrier_destroy(x0)
        }
        HleBuiltin::PthreadBarrierWait => {
            let outcome = {
                let (table, _, _) = get_state(uc.get_data_mut());
                let cur_tid = table.threads.current_tid;
                match table.threads.barrier_arrive(x0, cur_tid) {
                    Ok(Ok(rc)) => Ok(rc),
                    Ok(Err(generation)) => {
                        table.threads.pending_yield =
                            Some(crate::os::ThreadYieldRequest::BlockBarrier {
                                barrier: x0,
                                generation,
                            });
                        Err(())
                    }
                    Err(errno) => Ok(errno),
                }
            };
            match outcome {
                Err(()) => {
                    let _ = CpuBackend::stop(uc);
                    return HleExecResult::EarlyReturn;
                }
                Ok(rc) => rc,
            }
        }
        HleBuiltin::Setjmp => {
            // int setjmp(jmp_buf env) / int sigsetjmp(sigjmp_buf env, int savesigs)
            if x0 != 0 {
                let mut buf = [0u8; 21 * 8];
                for (i, &reg) in JMPBUF_REGS.iter().enumerate() {
                    let v = uc.reg_read(reg).unwrap_or(0);
                    buf[i * 8..(i + 1) * 8].copy_from_slice(&v.to_le_bytes());
                }
                let _ = uc.mem_write(x0, &buf);
            }
            0
        }
        HleBuiltin::Longjmp => {
            // void longjmp(jmp_buf env, int val) / void siglongjmp(sigjmp_buf env, int val)
            if x0 != 0 {
                let mut buf = [0u8; 21 * 8];
                if uc.mem_read(x0, &mut buf).is_ok() {
                    for (i, &reg) in JMPBUF_REGS.iter().enumerate() {
                        let v = u64::from_le_bytes(buf[i * 8..(i + 1) * 8].try_into().unwrap());
                        let _ = uc.reg_write(reg, v);
                    }
                    let target_pc = u64::from_le_bytes(buf[11 * 8..12 * 8].try_into().unwrap());
                    let val = if (x1 as i32) == 0 {
                        1u64
                    } else {
                        (x1 as i32) as i64 as u64
                    };
                    let _ = uc.reg_write(RegisterARM64::X0, val);
                    let _ = uc.reg_write(RegisterARM64::PC, target_pc);
                    return HleExecResult::EarlyReturn;
                }
            }
            0
        }
        HleBuiltin::Sigaction => {
            // int sigaction(int signum, const struct sigaction *act, struct sigaction *oldact)
            let signum = x0 as i32;
            let prev = {
                let (table, _, _) = get_state(uc.get_data_mut());
                table.sigactions.get(&signum).copied().unwrap_or([0u8; 32])
            };
            if x2 != 0 {
                let _ = uc.mem_write(x2, &prev);
            }
            if x1 != 0 {
                let mut act = [0u8; 32];
                if uc.mem_read(x1, &mut act).is_ok() {
                    let (table, _, _) = get_state(uc.get_data_mut());
                    table.sigactions.insert(signum, act);
                }
            }
            0
        }
        HleBuiltin::Signal => {
            // sighandler_t signal(int signum, sighandler_t handler)
            let signum = x0 as i32;
            let (table, _, _) = get_state(uc.get_data_mut());
            let prev = table
                .sigactions
                .get(&signum)
                .map(|a| u64::from_le_bytes(a[0..8].try_into().unwrap()))
                .unwrap_or(0);
            let mut next = [0u8; 32];
            next[0..8].copy_from_slice(&x1.to_le_bytes());
            table.sigactions.insert(signum, next);
            prev
        }
        HleBuiltin::Sigprocmask => {
            // int sigprocmask(int how, const sigset_t *set, sigset_t *oldset)
            let old = {
                let (table, _, _) = get_state(uc.get_data_mut());
                table.sigmask
            };
            if x2 != 0 {
                let _ = uc.mem_write(x2, &old.to_le_bytes());
            }
            if x1 != 0 {
                let new_set = read_guest_u64(uc, x1);
                let (table, _, _) = get_state(uc.get_data_mut());
                match x0 as i32 {
                    0 => table.sigmask |= new_set,  // SIG_BLOCK
                    1 => table.sigmask &= !new_set, // SIG_UNBLOCK
                    2 => table.sigmask = new_set,   // SIG_SETMASK
                    _ => {}
                }
            }
            0
        }
        HleBuiltin::Sigemptyset => {
            if x0 != 0 {
                let _ = uc.mem_write(x0, &0u64.to_le_bytes());
            }
            0
        }
        HleBuiltin::Sigfillset => {
            if x0 != 0 {
                let _ = uc.mem_write(x0, &(!0u64).to_le_bytes());
            }
            0
        }
        HleBuiltin::Sigaddset => {
            let sig = x1 as i32;
            if x0 != 0 && (1..=64).contains(&sig) {
                let cur = read_guest_u64(uc, x0);
                let _ = uc.mem_write(x0, &(cur | (1u64 << (sig - 1))).to_le_bytes());
            }
            0
        }
        HleBuiltin::Sigdelset => {
            let sig = x1 as i32;
            if x0 != 0 && (1..=64).contains(&sig) {
                let cur = read_guest_u64(uc, x0);
                let _ = uc.mem_write(x0, &(cur & !(1u64 << (sig - 1))).to_le_bytes());
            }
            0
        }
        HleBuiltin::Sigismember => {
            let sig = x1 as i32;
            if x0 != 0 && (1..=64).contains(&sig) {
                let cur = read_guest_u64(uc, x0);
                u64::from((cur & (1u64 << (sig - 1))) != 0)
            } else {
                0
            }
        }
        other => return HleExecResult::Unhandled(other),
    };
    HleExecResult::Return(ret)
}
