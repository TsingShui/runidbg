//! Linux AArch64 KVM 硬件虚拟化后端（零外部 crate 依赖，直调 `/dev/kvm` ioctl）

#[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
use unicorn_engine::unicorn_const::Prot;
#[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
use unicorn_engine::RegisterARM64;

#[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
use crate::backend::{BackendKind, CpuBackend, CpuContextBlob, RunStopReason};
#[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
use crate::error::{EmuError, EmuResult};

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
mod imp {
    use std::collections::BTreeMap;
    use std::ffi::{c_int, c_ulong, c_void};
    use std::fs::OpenOptions;
    use std::os::fd::IntoRawFd;
    use std::ptr;
    use std::sync::atomic::{AtomicU8, Ordering};
    use std::sync::{Arc, Condvar, Mutex, Once};
    use std::thread;
    use std::time::{Duration, Instant};

    use unicorn_engine::unicorn_const::Prot;
    use unicorn_engine::RegisterARM64;

    use crate::backend::vm_common::{
        build_el1_vector_table, build_identity_page_tables, decode_esr_el1, EsrException,
        CPACR_EL1_FPEN_ALL, EL1_VECTOR_TABLE_SIZE, KVM_BRK_TRAP_INSN, MAIR_EL1_DEFAULT,
        PSTATE_EL0T, SCTLR_EL1_MMU_ON, TCR_EL1_4KB_39BIT, TTBR0_PAGE_ADDR, TTBR0_TABLES_SIZE,
        VBAR_EL1_ADDR,
    };
    use crate::backend::{
        BackendKind, CpuBackend, CpuContextBlob, GenericCpuContext, RunStopReason,
        SVC_IMM_RET_MAGIC,
    };
    use crate::error::{EmuError, EmuResult};
    use crate::memory::{align_down, align_up, PAGE_SIZE};

    const PROT_READ: c_int = 0x1;
    const PROT_WRITE: c_int = 0x2;
    const MAP_SHARED: c_int = 0x01;
    const MAP_PRIVATE: c_int = 0x02;
    const MAP_ANONYMOUS: c_int = 0x20;
    const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

    const KVM_CREATE_VM: c_ulong = 0xAE01;
    const KVM_GET_VCPU_MMAP_SIZE: c_ulong = 0xAE04;
    const KVM_CREATE_VCPU: c_ulong = 0xAE41;
    const KVM_SET_USER_MEMORY_REGION: c_ulong = 0x4020_AE46;
    const KVM_RUN: c_ulong = 0xAE80;
    const KVM_SET_SIGNAL_MASK: c_ulong = 0x4004_AE8B;
    const KVM_SET_GUEST_DEBUG: c_ulong = 0x4208_AE9B;
    const KVM_GET_ONE_REG: c_ulong = 0x4010_AEAB;
    const KVM_SET_ONE_REG: c_ulong = 0x4010_AEAC;
    const KVM_ARM_VCPU_INIT: c_ulong = 0x4020_AEAE;
    const KVM_ARM_PREFERRED_TARGET: c_ulong = 0x8020_AEAF;

    const KVM_EXIT_DEBUG: u32 = 4;
    const KVM_EXIT_HLT: u32 = 5;
    const KVM_EXIT_MMIO: u32 = 6;
    const KVM_EXIT_FAIL_ENTRY: u32 = 9;
    const KVM_EXIT_INTR: u32 = 10;
    const KVM_EXIT_INTERNAL_ERROR: u32 = 17;

    // Linux UAPI `struct kvm_run` 字段偏移：
    //   +0: __u8 request_interrupt_window
    //   +1: __u8 immediate_exit
    //   +2..+8: __u8 padding1[6]
    //   +8: __u32 exit_reason
    const KVM_RUN_IMMEDIATE_EXIT_OFFSET: usize = 1;
    const KVM_RUN_EXIT_REASON_OFFSET: usize = 8;

    const EINTR: c_int = 4;
    const SIGUSR1: c_int = 10;
    const SIG_BLOCK: c_int = 0;

    const KVM_GUESTDBG_ENABLE: u32 = 0x0000_0001;
    const KVM_GUESTDBG_USE_SW_BP: u32 = 0x0001_0000;

    // ARM64 KVM_GET_ONE_REG / KVM_SET_ONE_REG ID 编码
    const KVM_REG_ARM64: u64 = 0x6000_0000_0000_0000;
    const KVM_REG_SIZE_U32: u64 = 0x0020_0000_0000_0000;
    const KVM_REG_SIZE_U64: u64 = 0x0030_0000_0000_0000;
    const KVM_REG_SIZE_U128: u64 = 0x0040_0000_0000_0000;
    const KVM_REG_ARM_CORE: u64 = 0x0010_0000;
    const KVM_REG_ARM64_SYSREG: u64 = 0x0013_0000;

    const fn core_reg_u64(u32_off: u64) -> u64 {
        KVM_REG_ARM64 | KVM_REG_SIZE_U64 | KVM_REG_ARM_CORE | u32_off
    }
    const fn core_reg_u128(u32_off: u64) -> u64 {
        KVM_REG_ARM64 | KVM_REG_SIZE_U128 | KVM_REG_ARM_CORE | u32_off
    }
    const fn core_reg_u32(u32_off: u64) -> u64 {
        KVM_REG_ARM64 | KVM_REG_SIZE_U32 | KVM_REG_ARM_CORE | u32_off
    }
    const fn sys_reg(op0: u64, op1: u64, crn: u64, crm: u64, op2: u64) -> u64 {
        KVM_REG_ARM64
            | KVM_REG_SIZE_U64
            | KVM_REG_ARM64_SYSREG
            | (op0 << 14)
            | (op1 << 11)
            | (crn << 7)
            | (crm << 3)
            | op2
    }

    const REG_SP_EL0: u64 = core_reg_u64(0x3E);
    const REG_PC: u64 = core_reg_u64(0x40);
    const REG_PSTATE: u64 = core_reg_u64(0x42);
    const REG_SP_EL1: u64 = core_reg_u64(0x44);
    const REG_ELR_EL1: u64 = core_reg_u64(0x46);
    const REG_SPSR_EL1: u64 = core_reg_u64(0x48);
    const REG_FPSR: u64 = core_reg_u32(0xD4);
    const REG_FPCR: u64 = core_reg_u32(0xD5);

    const SYS_SCTLR_EL1: u64 = sys_reg(3, 0, 1, 0, 0);
    const SYS_CPACR_EL1: u64 = sys_reg(3, 0, 1, 0, 2);
    const SYS_TTBR0_EL1: u64 = sys_reg(3, 0, 2, 0, 0);
    const SYS_TCR_EL1: u64 = sys_reg(3, 0, 2, 0, 2);
    const SYS_ESR_EL1: u64 = sys_reg(3, 0, 5, 2, 0);
    const SYS_FAR_EL1: u64 = sys_reg(3, 0, 6, 0, 0);
    const SYS_MAIR_EL1: u64 = sys_reg(3, 0, 10, 2, 0);
    const SYS_VBAR_EL1: u64 = sys_reg(3, 0, 12, 0, 0);
    const SYS_TPIDR_EL0: u64 = sys_reg(3, 3, 13, 0, 2);

    #[repr(C)]
    struct KvmVcpuInit {
        target: u32,
        features: [u32; 7],
    }

    #[repr(C)]
    struct KvmUserspaceMemoryRegion {
        slot: u32,
        flags: u32,
        guest_phys_addr: u64,
        memory_size: u64,
        userspace_addr: u64,
    }

    #[repr(C)]
    struct KvmOneReg {
        id: u64,
        addr: u64,
    }

    #[repr(C)]
    struct KvmGuestDebug {
        control: u32,
        pad: u32,
        // ARM64 kvm_guest_debug_arch = dbg_bcr[16] + dbg_bvr[16] + dbg_wcr[16] + dbg_wvr[16] = 64 * u64 (512B)
        arch_pad: [u64; 64],
    }

    /// Linux UAPI `struct kvm_signal_mask { __u32 len; __u8 sigset[0]; }`（内核固定 8 字节 sigset）
    #[repr(C)]
    #[allow(dead_code)]
    struct KvmSignalMask {
        len: u32,
        sigset: [u8; 8],
    }

    const _: () = {
        assert!(std::mem::size_of::<KvmSignalMask>() == 12);
        assert!(std::mem::offset_of!(KvmSignalMask, sigset) == 4);
    };

    #[repr(C)]
    struct SigSet {
        val: [c_ulong; 16],
    }

    /// Linux AArch64 用户态 `struct sigaction` 布局：
    /// glibc 与 musl（经 `libc` 及 `aarch64-unknown-linux-musl` `libc.a` `__libc_sigaction` 核验）
    /// 均采用 `(sa_handler @ 0x00, sa_mask @ 0x08, sa_flags @ 0x88, sa_restorer @ 0x90)`。
    #[repr(C)]
    #[allow(dead_code)]
    struct SigAction {
        sa_handler: extern "C" fn(c_int),
        sa_mask: SigSet,
        sa_flags: c_int,
        sa_restorer: Option<extern "C" fn()>,
    }

    const _: () = {
        assert!(std::mem::offset_of!(SigAction, sa_mask) == 0x08);
        assert!(std::mem::offset_of!(SigAction, sa_flags) == 0x88);
    };

    unsafe extern "C" {
        fn close(fd: c_int) -> c_int;
        fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, length: usize) -> c_int;
        fn sigemptyset(set: *mut SigSet) -> c_int;
        fn sigaction(signum: c_int, act: *const SigAction, oldact: *mut SigAction) -> c_int;
        fn pthread_sigmask(how: c_int, set: *const SigSet, oldset: *mut SigSet) -> c_int;
        fn pthread_self() -> c_ulong;
        fn pthread_kill(thread: c_ulong, sig: c_int) -> c_int;
    }

    static SIGUSR1_ONCE: Once = Once::new();

    extern "C" fn sigusr1_noop_handler(_sig: c_int) {}

    fn ensure_sigusr1_handler() {
        SIGUSR1_ONCE.call_once(|| unsafe {
            let mut sa = SigAction {
                sa_handler: sigusr1_noop_handler,
                sa_mask: SigSet { val: [0; 16] },
                // 明确不设置 SA_RESTART，确保踢出时 ioctl(vcpu_fd, KVM_RUN, 0) 立即返回 EINTR
                sa_flags: 0,
                sa_restorer: None,
            };
            let _ = sigemptyset(&mut sa.sa_mask);
            let _ = sigaction(SIGUSR1, &sa, ptr::null_mut());
        });
    }

    /// 配置 `KVM_SET_SIGNAL_MASK`：在 `KVM_RUN` 期间继承当前线程信号掩码并确保 `SIGUSR1` 未被屏蔽。
    /// `KVM_SET_SIGNAL_MASK` 仅在进入 `KVM_RUN` 期间替换内核信号掩码，退出后自动恢复宿主线程原掩码，
    /// 既防止宿主屏蔽 `SIGUSR1` 导致超时失效，又不污染宿主机正常信号屏蔽策略。
    fn configure_vcpu_sigmask(vcpu_fd: c_int) -> EmuResult<()> {
        let mut cur_mask = SigSet { val: [0; 16] };
        let rc = unsafe { pthread_sigmask(SIG_BLOCK, ptr::null(), &mut cur_mask) };
        let mut mask_u64 = if rc == 0 { cur_mask.val[0] } else { 0 };
        mask_u64 &= !(1u64 << ((SIGUSR1 - 1) as u32));
        let kvm_mask = KvmSignalMask {
            len: 8,
            sigset: mask_u64.to_ne_bytes(),
        };
        if unsafe { ioctl(vcpu_fd, KVM_SET_SIGNAL_MASK, &kvm_mask) } < 0 {
            let err = std::io::Error::last_os_error();
            return Err(EmuError::Backend(format!(
                "KVM_SET_SIGNAL_MASK 失败: {err}"
            )));
        }
        Ok(())
    }

    #[derive(Clone, Copy)]
    struct ImmediateExitPtr(*mut u8);

    // SAFETY: 指向 `KvmCpu` mmap 的 `kvm_run->immediate_exit` 单字节（偏移 +1，1 字节对齐），
    // 仅通过 `AtomicU8` 访问；`KvmWatchdogGuard` 与 `KvmWatchdog::shutdown()` 共同保证在
    // `disarm()` 及 `KvmCpu::drop` 解除映射前绝无并发悬垂访问。
    unsafe impl Send for ImmediateExitPtr {}

    impl ImmediateExitPtr {
        #[inline]
        fn store(self, val: u8) {
            unsafe { AtomicU8::from_ptr(self.0) }.store(val, Ordering::Release);
        }
    }

    #[derive(Clone, Copy)]
    struct KvmArmedTimer {
        deadline: Instant,
        vcpu_tid: c_ulong,
        immediate_exit: ImmediateExitPtr,
    }

    struct KvmWatchdogState {
        shutdown: bool,
        armed: Option<KvmArmedTimer>,
        timed_out: bool,
    }

    struct KvmWatchdog {
        shared: Arc<(Mutex<KvmWatchdogState>, Condvar)>,
        thread: Option<thread::JoinHandle<()>>,
    }

    struct KvmWatchdogGuard {
        shared: Arc<(Mutex<KvmWatchdogState>, Condvar)>,
        immediate_exit: ImmediateExitPtr,
        deadline: Instant,
        active: bool,
    }

    impl KvmWatchdog {
        fn new() -> EmuResult<Self> {
            let shared = Arc::new((
                Mutex::new(KvmWatchdogState {
                    shutdown: false,
                    armed: None,
                    timed_out: false,
                }),
                Condvar::new(),
            ));
            let worker_shared = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name("kvm-watchdog".to_string())
                .spawn(move || Self::watchdog_loop(worker_shared))
                .map_err(|e| EmuError::Backend(format!("创建 KVM watchdog 线程失败: {e}")))?;
            Ok(Self {
                shared,
                thread: Some(handle),
            })
        }

        fn watchdog_loop(shared: Arc<(Mutex<KvmWatchdogState>, Condvar)>) {
            let (lock, cvar) = &*shared;
            let mut st = lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            loop {
                if st.shutdown {
                    return;
                }
                let Some(armed) = st.armed else {
                    st = cvar
                        .wait(st)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    continue;
                };
                let now = Instant::now();
                if now >= armed.deadline {
                    st.timed_out = true;
                    st.armed = None;
                    // 在持有互斥锁状态下写 immediate_exit=1 并发送 SIGUSR1，
                    // 确保 disarm() / KvmCpu::drop 无法与本次踢出发生并发竞态
                    armed.immediate_exit.store(1);
                    unsafe {
                        let _ = pthread_kill(armed.vcpu_tid, SIGUSR1);
                    }
                } else {
                    let remaining = armed.deadline.saturating_duration_since(now);
                    let (next_st, _) = cvar
                        .wait_timeout(st, remaining)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    st = next_st;
                }
            }
        }

        fn arm(
            &self,
            deadline: Instant,
            vcpu_tid: c_ulong,
            immediate_exit: ImmediateExitPtr,
        ) -> KvmWatchdogGuard {
            let (lock, cvar) = &*self.shared;
            {
                let mut st = lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                st.timed_out = false;
                st.armed = Some(KvmArmedTimer {
                    deadline,
                    vcpu_tid,
                    immediate_exit,
                });
                cvar.notify_one();
            }
            KvmWatchdogGuard {
                shared: Arc::clone(&self.shared),
                immediate_exit,
                deadline,
                active: true,
            }
        }

        fn shutdown(&mut self) {
            if let Some(handle) = self.thread.take() {
                let (lock, cvar) = &*self.shared;
                {
                    let mut st = lock
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    st.armed = None;
                    st.shutdown = true;
                    cvar.notify_one();
                }
                let _ = handle.join();
            }
        }
    }

    impl Drop for KvmWatchdog {
        fn drop(&mut self) {
            self.shutdown();
        }
    }

    impl KvmWatchdogGuard {
        fn is_timed_out(&self) -> bool {
            if Instant::now() >= self.deadline {
                return true;
            }
            let (lock, _) = &*self.shared;
            lock.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .timed_out
        }

        fn disarm(&mut self) {
            if !self.active {
                return;
            }
            self.active = false;
            let (lock, _) = &*self.shared;
            let mut st = lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.armed = None;
            // 在持锁且已解除 armed 后清零 immediate_exit，防止残留值影响后续 KVM_RUN
            self.immediate_exit.store(0);
        }
    }

    impl Drop for KvmWatchdogGuard {
        fn drop(&mut self) {
            self.disarm();
        }
    }

    struct KvmSlot {
        slot_id: u32,
        guest_addr: u64,
        size: u64,
        host_ptr: *mut u8,
    }

    pub struct KvmCpu {
        kvm_fd: c_int,
        vm_fd: c_int,
        vcpu_fd: c_int,
        run_ptr: *mut u8,
        run_size: usize,
        slots: BTreeMap<u64, KvmSlot>,
        next_slot: u32,
        /// 已卸载释放的 memslot ID 回收池，避免反复 seek_tape 耗尽 KVM_CAP_NR_MEMSLOTS
        free_slot_ids: Vec<u32>,
        /// 初始化完成后置为 true，保护 EL1 页表/向量表保留区间 [0x4000, 0x9000)
        vm_initialized: bool,
        stop_requested: bool,
        watchdog: KvmWatchdog,
    }

    impl KvmCpu {
        pub fn new() -> EmuResult<Self> {
            let kvm_file = OpenOptions::new()
                .read(true)
                .write(true)
                .open("/dev/kvm")
                .map_err(|e| {
                    EmuError::Backend(format!(
                        "无法打开 /dev/kvm（请确认内核启用 KVM 且当前用户具备 /dev/kvm 权限）: {e}"
                    ))
                })?;
            let kvm_fd: c_int = kvm_file.into_raw_fd();
            let vm_fd = unsafe { ioctl(kvm_fd, KVM_CREATE_VM, 0 as c_ulong) };
            if vm_fd < 0 {
                unsafe { close(kvm_fd) };
                return Err(EmuError::Backend("KVM_CREATE_VM 失败".to_string()));
            }
            let vcpu_fd = unsafe { ioctl(vm_fd, KVM_CREATE_VCPU, 0 as c_ulong) };
            if vcpu_fd < 0 {
                unsafe {
                    close(vm_fd);
                    close(kvm_fd);
                }
                return Err(EmuError::Backend("KVM_CREATE_VCPU 失败".to_string()));
            }

            let mut init = KvmVcpuInit {
                target: 0,
                features: [0; 7],
            };
            if unsafe { ioctl(vm_fd, KVM_ARM_PREFERRED_TARGET, &mut init) } < 0 {
                unsafe {
                    close(vcpu_fd);
                    close(vm_fd);
                    close(kvm_fd);
                }
                return Err(EmuError::Backend(
                    "KVM_ARM_PREFERRED_TARGET 失败".to_string(),
                ));
            }
            if unsafe { ioctl(vcpu_fd, KVM_ARM_VCPU_INIT, &init) } < 0 {
                unsafe {
                    close(vcpu_fd);
                    close(vm_fd);
                    close(kvm_fd);
                }
                return Err(EmuError::Backend("KVM_ARM_VCPU_INIT 失败".to_string()));
            }

            let mmap_size = unsafe { ioctl(kvm_fd, KVM_GET_VCPU_MMAP_SIZE, 0 as c_ulong) };
            if mmap_size <= 0 {
                unsafe {
                    close(vcpu_fd);
                    close(vm_fd);
                    close(kvm_fd);
                }
                return Err(EmuError::Backend("KVM_GET_VCPU_MMAP_SIZE 失败".to_string()));
            }
            let run_size = mmap_size as usize;
            let run_ptr = unsafe {
                mmap(
                    ptr::null_mut(),
                    run_size,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED,
                    vcpu_fd,
                    0,
                )
            };
            if run_ptr == MAP_FAILED || run_ptr.is_null() {
                unsafe {
                    close(vcpu_fd);
                    close(vm_fd);
                    close(kvm_fd);
                }
                return Err(EmuError::Backend("mmap kvm_run 共享页失败".to_string()));
            }

            let dbg = KvmGuestDebug {
                control: KVM_GUESTDBG_ENABLE | KVM_GUESTDBG_USE_SW_BP,
                pad: 0,
                arch_pad: [0; 64],
            };
            if unsafe { ioctl(vcpu_fd, KVM_SET_GUEST_DEBUG, &dbg) } < 0 {
                let err = std::io::Error::last_os_error();
                unsafe {
                    munmap(run_ptr, run_size);
                    close(vcpu_fd);
                    close(vm_fd);
                    close(kvm_fd);
                }
                return Err(EmuError::Backend(format!(
                    "KVM_SET_GUEST_DEBUG 失败: {err}"
                )));
            }

            ensure_sigusr1_handler();
            if let Err(e) = configure_vcpu_sigmask(vcpu_fd) {
                unsafe {
                    munmap(run_ptr, run_size);
                    close(vcpu_fd);
                    close(vm_fd);
                    close(kvm_fd);
                }
                return Err(e);
            }
            let watchdog = match KvmWatchdog::new() {
                Ok(w) => w,
                Err(e) => {
                    unsafe {
                        munmap(run_ptr, run_size);
                        close(vcpu_fd);
                        close(vm_fd);
                        close(kvm_fd);
                    }
                    return Err(e);
                }
            };

            let mut cpu = Self {
                kvm_fd,
                vm_fd,
                vcpu_fd,
                run_ptr: run_ptr as *mut u8,
                run_size,
                slots: BTreeMap::new(),
                next_slot: 0,
                free_slot_ids: Vec::new(),
                vm_initialized: false,
                stop_requested: false,
                watchdog,
            };

            // 1. 映射 Stage-1 L1+L2 恒等页表（512GB Normal Cacheable WBWA，仅前 2MB 只读保 VBAR_EL1）
            cpu.mem_map(
                TTBR0_PAGE_ADDR,
                TTBR0_TABLES_SIZE as u64,
                Prot::READ | Prot::WRITE,
            )?;
            let page_tables = build_identity_page_tables();
            cpu.mem_write(TTBR0_PAGE_ADDR, &page_tables)?;

            // 2. 映射 EL1 异常向量表（填充 BRK #0x1337，使 EL0 SVC/Abort 经 EL1 向量表退回宿主）
            cpu.mem_map(VBAR_EL1_ADDR, PAGE_SIZE, Prot::READ | Prot::EXEC)?;
            let vec_table = build_el1_vector_table(KVM_BRK_TRAP_INSN);
            cpu.mem_write(VBAR_EL1_ADDR, &vec_table)?;
            cpu.vm_initialized = true;

            cpu.set_one_reg_u64(SYS_VBAR_EL1, VBAR_EL1_ADDR)?;
            cpu.set_one_reg_u64(SYS_CPACR_EL1, CPACR_EL1_FPEN_ALL)?;
            cpu.set_one_reg_u64(SYS_MAIR_EL1, MAIR_EL1_DEFAULT)?;
            cpu.set_one_reg_u64(SYS_TCR_EL1, TCR_EL1_4KB_39BIT)?;
            cpu.set_one_reg_u64(SYS_TTBR0_EL1, TTBR0_PAGE_ADDR)?;
            cpu.set_one_reg_u64(SYS_SCTLR_EL1, SCTLR_EL1_MMU_ON)?;
            cpu.set_one_reg_u64(REG_SP_EL1, VBAR_EL1_ADDR + PAGE_SIZE)?;
            cpu.set_one_reg_u64(REG_PSTATE, PSTATE_EL0T)?;

            Ok(cpu)
        }

        fn get_one_reg_u64(&self, id: u64) -> EmuResult<u64> {
            let mut val = 0u64;
            let reg = KvmOneReg {
                id,
                addr: (&mut val as *mut u64) as u64,
            };
            if unsafe { ioctl(self.vcpu_fd, KVM_GET_ONE_REG, &reg) } < 0 {
                return Err(EmuError::Backend(format!("KVM_GET_ONE_REG(0x{id:x}) 失败")));
            }
            Ok(val)
        }

        fn set_one_reg_u64(&self, id: u64, val: u64) -> EmuResult<()> {
            let reg = KvmOneReg {
                id,
                addr: (&val as *const u64) as u64,
            };
            if unsafe { ioctl(self.vcpu_fd, KVM_SET_ONE_REG, &reg) } < 0 {
                return Err(EmuError::Backend(format!("KVM_SET_ONE_REG(0x{id:x}) 失败")));
            }
            Ok(())
        }

        fn get_one_reg_u32(&self, id: u64) -> EmuResult<u32> {
            let mut val = 0u32;
            let reg = KvmOneReg {
                id,
                addr: (&mut val as *mut u32) as u64,
            };
            if unsafe { ioctl(self.vcpu_fd, KVM_GET_ONE_REG, &reg) } < 0 {
                let err = std::io::Error::last_os_error();
                return Err(EmuError::Backend(format!(
                    "KVM_GET_ONE_REG(u32 0x{id:x}) 失败: {err}"
                )));
            }
            Ok(val)
        }

        fn set_one_reg_u32(&self, id: u64, val: u32) -> EmuResult<()> {
            let reg = KvmOneReg {
                id,
                addr: (&val as *const u32) as u64,
            };
            if unsafe { ioctl(self.vcpu_fd, KVM_SET_ONE_REG, &reg) } < 0 {
                let err = std::io::Error::last_os_error();
                return Err(EmuError::Backend(format!(
                    "KVM_SET_ONE_REG(u32 0x{id:x}) 失败: {err}"
                )));
            }
            Ok(())
        }

        fn get_one_reg_u128(&self, id: u64) -> EmuResult<u128> {
            let mut val = 0u128;
            let reg = KvmOneReg {
                id,
                addr: (&mut val as *mut u128) as u64,
            };
            if unsafe { ioctl(self.vcpu_fd, KVM_GET_ONE_REG, &reg) } < 0 {
                return Err(EmuError::Backend(format!(
                    "KVM_GET_ONE_REG(u128 0x{id:x}) 失败"
                )));
            }
            Ok(val)
        }

        fn set_one_reg_u128(&self, id: u64, val: u128) -> EmuResult<()> {
            let reg = KvmOneReg {
                id,
                addr: (&val as *const u128) as u64,
            };
            if unsafe { ioctl(self.vcpu_fd, KVM_SET_ONE_REG, &reg) } < 0 {
                return Err(EmuError::Backend(format!(
                    "KVM_SET_ONE_REG(u128 0x{id:x}) 失败"
                )));
            }
            Ok(())
        }

        fn find_slot(&self, addr: u64) -> Option<&KvmSlot> {
            self.slots
                .range(..=addr)
                .next_back()
                .map(|(_, s)| s)
                .filter(|s| addr >= s.guest_addr && addr < s.guest_addr + s.size)
        }

        pub fn run_until_trap(
            &mut self,
            start_pc: u64,
            timeout_us: u64,
            _max_instructions: usize,
        ) -> RunStopReason {
            self.stop_requested = false;
            if let Err(e) = self.set_one_reg_u64(REG_PC, start_pc) {
                return RunStopReason::IllegalInstruction {
                    pc: start_pc,
                    detail: e.to_string(),
                };
            }
            let cur_pstate = self.get_one_reg_u64(REG_PSTATE).unwrap_or(PSTATE_EL0T);
            let next_pstate = (cur_pstate & 0xF000_0000) | PSTATE_EL0T;
            if let Err(e) = self.set_one_reg_u64(REG_PSTATE, next_pstate) {
                return RunStopReason::IllegalInstruction {
                    pc: start_pc,
                    detail: e.to_string(),
                };
            }

            let immediate_exit =
                ImmediateExitPtr(unsafe { self.run_ptr.add(KVM_RUN_IMMEDIATE_EXIT_OFFSET) });
            immediate_exit.store(0);

            let mut watchdog_guard = if timeout_us > 0 {
                let deadline = Instant::now() + Duration::from_micros(timeout_us);
                let vcpu_tid = unsafe { pthread_self() };
                Some(self.watchdog.arm(deadline, vcpu_tid, immediate_exit))
            } else {
                None
            };

            let exit_reason = loop {
                if unsafe { ioctl(self.vcpu_fd, KVM_RUN, 0 as c_ulong) } < 0 {
                    let err = std::io::Error::last_os_error();
                    if err.raw_os_error() == Some(EINTR) {
                        if watchdog_guard
                            .as_ref()
                            .is_some_and(KvmWatchdogGuard::is_timed_out)
                        {
                            if let Some(mut guard) = watchdog_guard.take() {
                                guard.disarm();
                            }
                            let pc = self.get_one_reg_u64(REG_PC).unwrap_or(start_pc);
                            return RunStopReason::Timeout { pc };
                        }
                        continue; // 非超时 EINTR，重新进入 KVM_RUN
                    }
                    return RunStopReason::IllegalInstruction {
                        pc: start_pc,
                        detail: format!("KVM_RUN ioctl 返回错误: {err}"),
                    };
                }

                // struct kvm_run.exit_reason 位于偏移 +8 (u32)
                let reason = unsafe {
                    ptr::read_volatile(self.run_ptr.add(KVM_RUN_EXIT_REASON_OFFSET).cast::<u32>())
                };
                if reason == KVM_EXIT_INTR {
                    if watchdog_guard
                        .as_ref()
                        .is_some_and(KvmWatchdogGuard::is_timed_out)
                    {
                        if let Some(mut guard) = watchdog_guard.take() {
                            guard.disarm();
                        }
                        let pc = self.get_one_reg_u64(REG_PC).unwrap_or(start_pc);
                        return RunStopReason::Timeout { pc };
                    }
                    continue;
                }
                break reason;
            };

            if let Some(mut guard) = watchdog_guard.take() {
                guard.disarm();
            }

            match exit_reason {
                KVM_EXIT_DEBUG => {
                    // 仅当 PC 落在 EL1 异常向量表 [VBAR_EL1_ADDR, VBAR_EL1_ADDR + 2KB) 内时，
                    // 才说明是由 EL0 异常路由到 EL1 向量表中的 BRK #0x1337；
                    // 若 Guest EL0 自身直接执行了 BRK，EL2 KVM_GUESTDBG_USE_SW_BP 会绕过 EL1 直接退回宿主，
                    // 此时 ESR_EL1/ELR_EL1 仍是上一次异常的残留值，不可误判。
                    let pc = self.get_one_reg_u64(REG_PC).unwrap_or(start_pc);
                    let in_el1_vectors =
                        pc >= VBAR_EL1_ADDR && pc < VBAR_EL1_ADDR + EL1_VECTOR_TABLE_SIZE as u64;
                    if !in_el1_vectors {
                        let hsr = unsafe { ptr::read_volatile(self.run_ptr.add(32).cast::<u32>()) };
                        return RunStopReason::IllegalInstruction {
                            pc,
                            detail: format!("KVM Guest EL0 BRK/Debug(hsr=0x{hsr:x})"),
                        };
                    }

                    let esr = self.get_one_reg_u64(SYS_ESR_EL1).unwrap_or(0);
                    let elr = self.get_one_reg_u64(REG_ELR_EL1).unwrap_or(start_pc);
                    let far = self.get_one_reg_u64(SYS_FAR_EL1).unwrap_or(0);
                    let spsr = self.get_one_reg_u64(REG_SPSR_EL1).unwrap_or(PSTATE_EL0T);
                    let _ = self.set_one_reg_u64(REG_PSTATE, spsr);
                    let _ = self.set_one_reg_u64(REG_PC, elr);
                    match decode_esr_el1(esr) {
                        EsrException::Svc64 { imm16 } => RunStopReason::Svc {
                            imm: imm16,
                            next_pc: elr,
                        },
                        EsrException::DataAbort { is_write, fsc, .. } => {
                            RunStopReason::MemoryFault {
                                pc: elr,
                                addr: far,
                                is_write,
                                detail: format!(
                                    "KVM DataAbort(fsc=0x{fsc:x}, write={is_write}, far=0x{far:016x})"
                                ),
                            }
                        }
                        EsrException::InsnAbort { fsc, .. } => RunStopReason::MemoryFault {
                            pc: elr,
                            addr: far,
                            is_write: false,
                            detail: format!("KVM InsnAbort(fsc=0x{fsc:x}, far=0x{far:016x})"),
                        },
                        other => RunStopReason::IllegalInstruction {
                            pc: elr,
                            detail: format!("KVM Exception({other:?}, esr=0x{esr:x})"),
                        },
                    }
                }
                KVM_EXIT_MMIO => {
                    let pc = self.get_one_reg_u64(REG_PC).unwrap_or(start_pc);
                    let addr = unsafe { ptr::read_volatile(self.run_ptr.add(32).cast::<u64>()) };
                    let is_write =
                        unsafe { ptr::read_volatile(self.run_ptr.add(52).cast::<u8>()) } != 0;
                    RunStopReason::MemoryFault {
                        pc,
                        addr,
                        is_write,
                        detail: format!("KVM MMIO 未映射访存: addr=0x{addr:016x}"),
                    }
                }
                KVM_EXIT_HLT => RunStopReason::Stopped,
                KVM_EXIT_FAIL_ENTRY | KVM_EXIT_INTERNAL_ERROR => {
                    RunStopReason::IllegalInstruction {
                        pc: self.get_one_reg_u64(REG_PC).unwrap_or(start_pc),
                        detail: format!("KVM exit_reason={exit_reason}"),
                    }
                }
                other => RunStopReason::IllegalInstruction {
                    pc: self.get_one_reg_u64(REG_PC).unwrap_or(start_pc),
                    detail: format!("KVM 未预期退出码: exit_reason={other}"),
                },
            }
        }
    }

    impl Drop for KvmCpu {
        fn drop(&mut self) {
            // 必须先停止并 join watchdog 线程，再 munmap kvm_run 共享页与关闭 fd
            self.watchdog.shutdown();
            for slot in self.slots.values() {
                unsafe {
                    munmap(slot.host_ptr.cast(), slot.size as usize);
                }
            }
            unsafe {
                munmap(self.run_ptr.cast(), self.run_size);
                close(self.vcpu_fd);
                close(self.vm_fd);
                close(self.kvm_fd);
            }
        }
    }

    fn reg_to_kvm_id(reg: RegisterARM64) -> Option<u64> {
        let gpr = match reg {
            RegisterARM64::X0 => Some(0),
            RegisterARM64::X1 => Some(1),
            RegisterARM64::X2 => Some(2),
            RegisterARM64::X3 => Some(3),
            RegisterARM64::X4 => Some(4),
            RegisterARM64::X5 => Some(5),
            RegisterARM64::X6 => Some(6),
            RegisterARM64::X7 => Some(7),
            RegisterARM64::X8 => Some(8),
            RegisterARM64::X9 => Some(9),
            RegisterARM64::X10 => Some(10),
            RegisterARM64::X11 => Some(11),
            RegisterARM64::X12 => Some(12),
            RegisterARM64::X13 => Some(13),
            RegisterARM64::X14 => Some(14),
            RegisterARM64::X15 => Some(15),
            RegisterARM64::X16 => Some(16),
            RegisterARM64::X17 => Some(17),
            RegisterARM64::X18 => Some(18),
            RegisterARM64::X19 => Some(19),
            RegisterARM64::X20 => Some(20),
            RegisterARM64::X21 => Some(21),
            RegisterARM64::X22 => Some(22),
            RegisterARM64::X23 => Some(23),
            RegisterARM64::X24 => Some(24),
            RegisterARM64::X25 => Some(25),
            RegisterARM64::X26 => Some(26),
            RegisterARM64::X27 => Some(27),
            RegisterARM64::X28 => Some(28),
            RegisterARM64::X29 => Some(29),
            RegisterARM64::X30 => Some(30),
            _ => None,
        };
        if let Some(i) = gpr {
            return Some(core_reg_u64(i * 2));
        }
        match reg {
            RegisterARM64::SP => Some(REG_SP_EL0),
            RegisterARM64::PC => Some(REG_PC),
            RegisterARM64::NZCV | RegisterARM64::PSTATE => Some(REG_PSTATE),
            RegisterARM64::TPIDR_EL0 => Some(SYS_TPIDR_EL0),
            _ => None,
        }
    }

    impl CpuBackend for KvmCpu {
        fn kind(&self) -> BackendKind {
            BackendKind::Kvm
        }

        fn reg_read(&self, reg: RegisterARM64) -> EmuResult<u64> {
            match reg {
                RegisterARM64::FPCR => return Ok(u64::from(self.get_one_reg_u32(REG_FPCR)?)),
                RegisterARM64::FPSR => return Ok(u64::from(self.get_one_reg_u32(REG_FPSR)?)),
                _ => {}
            }
            if let Some(id) = reg_to_kvm_id(reg) {
                return self.get_one_reg_u64(id);
            }
            if let Some(d) = d_reg_index(reg) {
                return Ok(self.reg_read_q(d)? as u64);
            }
            Ok(0)
        }

        fn reg_write(&mut self, reg: RegisterARM64, val: u64) -> EmuResult<()> {
            match reg {
                RegisterARM64::FPCR => return self.set_one_reg_u32(REG_FPCR, val as u32),
                RegisterARM64::FPSR => return self.set_one_reg_u32(REG_FPSR, val as u32),
                RegisterARM64::NZCV | RegisterARM64::PSTATE => {
                    let cur = self.get_one_reg_u64(REG_PSTATE).unwrap_or(PSTATE_EL0T);
                    let next = (cur & !0xF000_0000) | (val & 0xF000_0000);
                    return self.set_one_reg_u64(REG_PSTATE, next);
                }
                _ => {}
            }
            if let Some(id) = reg_to_kvm_id(reg) {
                return self.set_one_reg_u64(id, val);
            }
            if let Some(d) = d_reg_index(reg) {
                let cur = self.reg_read_q(d)?;
                let next = (cur & !0xFFFF_FFFF_FFFF_FFFFu128) | u128::from(val);
                return self.reg_write_q(d, next);
            }
            Ok(())
        }

        fn reg_read_q(&self, idx: u8) -> EmuResult<u128> {
            self.get_one_reg_u128(core_reg_u128(0x54 + u64::from(idx & 31) * 4))
        }

        fn reg_write_q(&mut self, idx: u8, val: u128) -> EmuResult<()> {
            self.set_one_reg_u128(core_reg_u128(0x54 + u64::from(idx & 31) * 4), val)
        }

        fn mem_read(&self, addr: u64, buf: &mut [u8]) -> EmuResult<()> {
            let mut off = 0usize;
            while off < buf.len() {
                let cur = addr + off as u64;
                let slot = self.find_slot(cur).ok_or(EmuError::UnmappedMemory {
                    addr: cur,
                    size: buf.len() - off,
                })?;
                let slot_off = (cur - slot.guest_addr) as usize;
                let chunk = (slot.size as usize - slot_off).min(buf.len() - off);
                unsafe {
                    ptr::copy_nonoverlapping(
                        slot.host_ptr.add(slot_off),
                        buf.as_mut_ptr().add(off),
                        chunk,
                    );
                }
                off += chunk;
            }
            Ok(())
        }

        fn mem_write(&mut self, addr: u64, data: &[u8]) -> EmuResult<()> {
            let mut off = 0usize;
            while off < data.len() {
                let cur = addr + off as u64;
                let slot = self.find_slot(cur).ok_or(EmuError::UnmappedMemory {
                    addr: cur,
                    size: data.len() - off,
                })?;
                let slot_off = (cur - slot.guest_addr) as usize;
                let chunk = (slot.size as usize - slot_off).min(data.len() - off);
                unsafe {
                    ptr::copy_nonoverlapping(
                        data.as_ptr().add(off),
                        slot.host_ptr.add(slot_off),
                        chunk,
                    );
                }
                off += chunk;
            }
            Ok(())
        }

        fn mem_map(&mut self, addr: u64, size: u64, _prot: Prot) -> EmuResult<()> {
            let start = align_down(addr, PAGE_SIZE);
            let end = align_up(addr.saturating_add(size), PAGE_SIZE);
            let len = end.saturating_sub(start);
            if len == 0 {
                return Ok(());
            }
            if self.vm_initialized && start < 0x9000 && end > 0x4000 {
                return Err(EmuError::Backend(format!(
                    "KVM 拒绝映射与 EL1 页表/向量表冲突的保留地址区间: [0x{start:x}, 0x{end:x})"
                )));
            }
            // 若目标区间与已有 KVM memslot 重叠（如 MAP_FIXED / 二次重映射），先局部裁剪/移除旧段
            let has_overlap = self
                .slots
                .values()
                .any(|s| s.guest_addr < end && s.guest_addr + s.size > start);
            if has_overlap {
                self.mem_unmap(start, len)?;
            }
            let host_ptr = unsafe {
                mmap(
                    ptr::null_mut(),
                    len as usize,
                    PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if host_ptr == MAP_FAILED || host_ptr.is_null() {
                return Err(EmuError::Backend("KVM 宿主内存分配失败".to_string()));
            }
            let slot_id = if let Some(recycled) = self.free_slot_ids.pop() {
                recycled
            } else {
                let id = self.next_slot;
                self.next_slot += 1;
                id
            };
            let region = KvmUserspaceMemoryRegion {
                slot: slot_id,
                flags: 0,
                guest_phys_addr: start,
                memory_size: len,
                userspace_addr: host_ptr as u64,
            };
            if unsafe { ioctl(self.vm_fd, KVM_SET_USER_MEMORY_REGION, &region) } < 0 {
                let err = std::io::Error::last_os_error();
                self.free_slot_ids.push(slot_id);
                unsafe { munmap(host_ptr, len as usize) };
                return Err(EmuError::Backend(format!(
                    "KVM_SET_USER_MEMORY_REGION 失败: addr=0x{start:x}, size=0x{len:x}: {err}"
                )));
            }
            self.slots.insert(
                start,
                KvmSlot {
                    slot_id,
                    guest_addr: start,
                    size: len,
                    host_ptr: host_ptr as *mut u8,
                },
            );
            Ok(())
        }

        fn mem_unmap(&mut self, addr: u64, size: u64) -> EmuResult<()> {
            let start = align_down(addr, PAGE_SIZE);
            let end = align_up(addr.saturating_add(size), PAGE_SIZE);
            if end <= start {
                return Ok(());
            }
            if self.vm_initialized && start < 0x9000 && end > 0x4000 {
                return Err(EmuError::Backend(format!(
                    "KVM 拒绝卸载 EL1 页表/向量表保留地址区间: [0x{start:x}, 0x{end:x})"
                )));
            }
            let overlapping_keys: Vec<u64> = self
                .slots
                .iter()
                .filter(|(_, s)| s.guest_addr < end && s.guest_addr + s.size > start)
                .map(|(&k, _)| k)
                .collect();

            for key in overlapping_keys {
                let Some(slot) = self.slots.remove(&key) else {
                    continue;
                };
                let slot_start = slot.guest_addr;
                let slot_end = slot_start + slot.size;
                let u_start = start.max(slot_start);
                let u_end = end.min(slot_end);

                // 1. 先从 KVM 注销旧 memslot
                let del_region = KvmUserspaceMemoryRegion {
                    slot: slot.slot_id,
                    flags: 0,
                    guest_phys_addr: slot_start,
                    memory_size: 0,
                    userspace_addr: slot.host_ptr as u64,
                };
                let _ = unsafe { ioctl(self.vm_fd, KVM_SET_USER_MEMORY_REGION, &del_region) };

                // 2. 仅 munmap 被卸载的子区间 [u_start, u_end)（Linux 支持按页部分 munmap）
                let unmap_off = (u_start - slot_start) as usize;
                let unmap_len = (u_end - u_start) as usize;
                unsafe {
                    munmap(slot.host_ptr.add(unmap_off).cast(), unmap_len);
                }

                // 3. 若左侧有保留前缀 [slot_start, u_start)，复用原 slot_id 重新注册
                let mut reused_slot_id = false;
                if u_start > slot_start {
                    let prefix_len = u_start - slot_start;
                    let prefix_region = KvmUserspaceMemoryRegion {
                        slot: slot.slot_id,
                        flags: 0,
                        guest_phys_addr: slot_start,
                        memory_size: prefix_len,
                        userspace_addr: slot.host_ptr as u64,
                    };
                    if unsafe { ioctl(self.vm_fd, KVM_SET_USER_MEMORY_REGION, &prefix_region) } < 0
                    {
                        let err = std::io::Error::last_os_error();
                        return Err(EmuError::Backend(format!(
                            "KVM 局部 mem_unmap 重注册前缀段失败(0x{slot_start:x}+0x{prefix_len:x}): {err}"
                        )));
                    }
                    self.slots.insert(
                        slot_start,
                        KvmSlot {
                            slot_id: slot.slot_id,
                            guest_addr: slot_start,
                            size: prefix_len,
                            host_ptr: slot.host_ptr,
                        },
                    );
                    reused_slot_id = true;
                }

                // 4. 若右侧有保留后缀 [u_end, slot_end)，注册新 memslot
                if u_end < slot_end {
                    let suffix_off = (u_end - slot_start) as usize;
                    let suffix_len = slot_end - u_end;
                    let suffix_ptr = unsafe { slot.host_ptr.add(suffix_off) };
                    let suffix_slot_id = if reused_slot_id {
                        if let Some(recycled) = self.free_slot_ids.pop() {
                            recycled
                        } else {
                            let id = self.next_slot;
                            self.next_slot += 1;
                            id
                        }
                    } else {
                        reused_slot_id = true;
                        slot.slot_id
                    };
                    let suffix_region = KvmUserspaceMemoryRegion {
                        slot: suffix_slot_id,
                        flags: 0,
                        guest_phys_addr: u_end,
                        memory_size: suffix_len,
                        userspace_addr: suffix_ptr as u64,
                    };
                    if unsafe { ioctl(self.vm_fd, KVM_SET_USER_MEMORY_REGION, &suffix_region) } < 0
                    {
                        let err = std::io::Error::last_os_error();
                        self.free_slot_ids.push(suffix_slot_id);
                        return Err(EmuError::Backend(format!(
                            "KVM 局部 mem_unmap 重注册后缀段失败(0x{u_end:x}+0x{suffix_len:x}): {err}"
                        )));
                    }
                    self.slots.insert(
                        u_end,
                        KvmSlot {
                            slot_id: suffix_slot_id,
                            guest_addr: u_end,
                            size: suffix_len,
                            host_ptr: suffix_ptr,
                        },
                    );
                }
                if !reused_slot_id {
                    self.free_slot_ids.push(slot.slot_id);
                }
            }
            Ok(())
        }

        fn mem_protect(&mut self, _addr: u64, _size: u64, _prot: Prot) -> EmuResult<()> {
            Ok(())
        }

        fn flush_cache(&mut self, begin: u64, end: u64) -> EmuResult<()> {
            if end > begin {
                for slot in self.slots.values() {
                    let s_start = slot.guest_addr;
                    let s_end = s_start + slot.size;
                    if s_end <= begin || s_start >= end {
                        continue;
                    }
                    let f_start = begin.max(s_start);
                    let f_end = end.min(s_end);
                    let off = (f_start - s_start) as usize;
                    let len = (f_end - f_start) as usize;
                    unsafe {
                        flush_icache_host_range(slot.host_ptr.add(off), len);
                    }
                }
            } else {
                for slot in self.slots.values() {
                    unsafe {
                        flush_icache_host_range(slot.host_ptr, slot.size as usize);
                    }
                }
            }
            Ok(())
        }

        fn run_simple(
            &mut self,
            begin: u64,
            until: u64,
            timeout_us: u64,
            count: usize,
        ) -> EmuResult<()> {
            match self.run_until_trap(begin, timeout_us, count) {
                RunStopReason::Svc {
                    imm: SVC_IMM_RET_MAGIC,
                    ..
                }
                | RunStopReason::Stopped => Ok(()),
                RunStopReason::Svc { imm, next_pc } => {
                    if next_pc == until || next_pc.wrapping_sub(4) == until {
                        Ok(())
                    } else {
                        Err(EmuError::Backend(format!(
                            "KVM run_simple 遇到未处理 SVC #0x{imm:x} @ 0x{next_pc:x}"
                        )))
                    }
                }
                RunStopReason::MemoryFault { pc, detail, .. }
                | RunStopReason::IllegalInstruction { pc, detail } => Err(EmuError::Backend(
                    format!("KVM run_simple 异常 @ 0x{pc:x}: {detail}"),
                )),
                RunStopReason::Timeout { pc } => {
                    Err(EmuError::Backend(format!("KVM run_simple 超时 @ 0x{pc:x}")))
                }
            }
        }

        fn stop(&mut self) -> EmuResult<()> {
            self.stop_requested = true;
            Ok(())
        }

        fn is_stop_requested(&self) -> bool {
            self.stop_requested
        }

        fn capture_context(&self) -> EmuResult<CpuContextBlob> {
            let mut x = [0u64; 31];
            for (i, slot) in x.iter_mut().enumerate() {
                *slot = self.get_one_reg_u64(core_reg_u64(i as u64 * 2))?;
            }
            let mut q = [0u128; 32];
            for (i, slot) in q.iter_mut().enumerate() {
                *slot = self.reg_read_q(i as u8)?;
            }
            Ok(CpuContextBlob::Generic(Box::new(GenericCpuContext {
                x,
                sp: self.get_one_reg_u64(REG_SP_EL0)?,
                pc: self.get_one_reg_u64(REG_PC)?,
                pstate: self.get_one_reg_u64(REG_PSTATE)?,
                tpidr_el0: self.get_one_reg_u64(SYS_TPIDR_EL0)?,
                q,
                fpcr: self.get_one_reg_u32(REG_FPCR).unwrap_or(0),
                fpsr: self.get_one_reg_u32(REG_FPSR).unwrap_or(0),
            })))
        }

        fn restore_context(&mut self, ctx: &CpuContextBlob) -> EmuResult<()> {
            match ctx {
                CpuContextBlob::Generic(g) => {
                    for (i, &val) in g.x.iter().enumerate() {
                        self.set_one_reg_u64(core_reg_u64(i as u64 * 2), val)?;
                    }
                    for (i, &val) in g.q.iter().enumerate() {
                        self.reg_write_q(i as u8, val)?;
                    }
                    self.set_one_reg_u64(REG_SP_EL0, g.sp)?;
                    self.set_one_reg_u64(REG_PC, g.pc)?;
                    self.set_one_reg_u64(REG_PSTATE, g.pstate)?;
                    self.set_one_reg_u64(SYS_TPIDR_EL0, g.tpidr_el0)?;
                    let _ = self.set_one_reg_u32(REG_FPCR, g.fpcr);
                    let _ = self.set_one_reg_u32(REG_FPSR, g.fpsr);
                    Ok(())
                }
                CpuContextBlob::Unicorn(_) => Err(EmuError::Backend(
                    "不能将 Unicorn 快照恢复到 KVM 后端".to_string(),
                )),
            }
        }
    }

    /// 刷清 ARM64 宿主虚拟地址区间的 D-Cache (PoU) 与 I-Cache，确保动态写入的代码页/跳板对 Guest vCPU 立即生效
    unsafe fn flush_icache_host_range(ptr: *const u8, len: usize) {
        if len == 0 {
            return;
        }
        let ctr: u64;
        std::arch::asm!("mrs {}, ctr_el0", out(reg) ctr, options(nomem, nostack, preserves_flags));
        let dminline = 4usize << ((ctr >> 16) & 0xF);
        let iminline = 4usize << (ctr & 0xF);
        let start = ptr as usize;
        let end = start.saturating_add(len);

        let mut addr = start & !(dminline - 1);
        while addr < end {
            std::arch::asm!("dc cvau, {}", in(reg) addr, options(nostack, preserves_flags));
            addr += dminline;
        }
        std::arch::asm!("dsb ish", options(nostack, preserves_flags));

        let mut addr = start & !(iminline - 1);
        while addr < end {
            std::arch::asm!("ic ivau, {}", in(reg) addr, options(nostack, preserves_flags));
            addr += iminline;
        }
        std::arch::asm!("dsb ish", "isb", options(nostack, preserves_flags));
    }

    fn d_reg_index(reg: RegisterARM64) -> Option<u8> {
        match reg {
            RegisterARM64::D0 => Some(0),
            RegisterARM64::D1 => Some(1),
            RegisterARM64::D2 => Some(2),
            RegisterARM64::D3 => Some(3),
            RegisterARM64::D4 => Some(4),
            RegisterARM64::D5 => Some(5),
            RegisterARM64::D6 => Some(6),
            RegisterARM64::D7 => Some(7),
            RegisterARM64::D8 => Some(8),
            RegisterARM64::D9 => Some(9),
            RegisterARM64::D10 => Some(10),
            RegisterARM64::D11 => Some(11),
            RegisterARM64::D12 => Some(12),
            RegisterARM64::D13 => Some(13),
            RegisterARM64::D14 => Some(14),
            RegisterARM64::D15 => Some(15),
            RegisterARM64::D16 => Some(16),
            RegisterARM64::D17 => Some(17),
            RegisterARM64::D18 => Some(18),
            RegisterARM64::D19 => Some(19),
            RegisterARM64::D20 => Some(20),
            RegisterARM64::D21 => Some(21),
            RegisterARM64::D22 => Some(22),
            RegisterARM64::D23 => Some(23),
            RegisterARM64::D24 => Some(24),
            RegisterARM64::D25 => Some(25),
            RegisterARM64::D26 => Some(26),
            RegisterARM64::D27 => Some(27),
            RegisterARM64::D28 => Some(28),
            RegisterARM64::D29 => Some(29),
            RegisterARM64::D30 => Some(30),
            RegisterARM64::D31 => Some(31),
            _ => None,
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
pub use imp::KvmCpu;

#[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
pub struct KvmCpu;

#[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
impl KvmCpu {
    pub fn new() -> EmuResult<Self> {
        Err(EmuError::Backend(
            "KVM 后端仅支持 Linux aarch64 宿主机（当前平台请使用 unicorn / dynarmic / hypervisor）"
                .to_string(),
        ))
    }

    pub fn run_until_trap(
        &mut self,
        start_pc: u64,
        _timeout_us: u64,
        _max_instructions: usize,
    ) -> RunStopReason {
        RunStopReason::IllegalInstruction {
            pc: start_pc,
            detail: "KVM 后端在当前宿主机不可用".to_string(),
        }
    }
}

#[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
impl CpuBackend for KvmCpu {
    fn kind(&self) -> BackendKind {
        BackendKind::Kvm
    }
    fn reg_read(&self, _reg: RegisterARM64) -> EmuResult<u64> {
        Err(EmuError::Backend("KVM 不可用".to_string()))
    }
    fn reg_write(&mut self, _reg: RegisterARM64, _val: u64) -> EmuResult<()> {
        Err(EmuError::Backend("KVM 不可用".to_string()))
    }
    fn reg_read_q(&self, _idx: u8) -> EmuResult<u128> {
        Err(EmuError::Backend("KVM 不可用".to_string()))
    }
    fn reg_write_q(&mut self, _idx: u8, _val: u128) -> EmuResult<()> {
        Err(EmuError::Backend("KVM 不可用".to_string()))
    }
    fn mem_read(&self, _addr: u64, _buf: &mut [u8]) -> EmuResult<()> {
        Err(EmuError::Backend("KVM 不可用".to_string()))
    }
    fn mem_write(&mut self, _addr: u64, _data: &[u8]) -> EmuResult<()> {
        Err(EmuError::Backend("KVM 不可用".to_string()))
    }
    fn mem_map(&mut self, _addr: u64, _size: u64, _prot: Prot) -> EmuResult<()> {
        Err(EmuError::Backend("KVM 不可用".to_string()))
    }
    fn mem_unmap(&mut self, _addr: u64, _size: u64) -> EmuResult<()> {
        Err(EmuError::Backend("KVM 不可用".to_string()))
    }
    fn mem_protect(&mut self, _addr: u64, _size: u64, _prot: Prot) -> EmuResult<()> {
        Err(EmuError::Backend("KVM 不可用".to_string()))
    }
    fn flush_cache(&mut self, _begin: u64, _end: u64) -> EmuResult<()> {
        Ok(())
    }
    fn run_simple(&mut self, _: u64, _: u64, _: u64, _: usize) -> EmuResult<()> {
        Err(EmuError::Backend("KVM 不可用".to_string()))
    }
    fn stop(&mut self) -> EmuResult<()> {
        Ok(())
    }
    fn capture_context(&self) -> EmuResult<CpuContextBlob> {
        Err(EmuError::Backend("KVM 不可用".to_string()))
    }
    fn restore_context(&mut self, _ctx: &CpuContextBlob) -> EmuResult<()> {
        Err(EmuError::Backend("KVM 不可用".to_string()))
    }
}
