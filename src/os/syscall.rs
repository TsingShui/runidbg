use std::collections::HashMap;

use unicorn_engine::unicorn_const::Prot;
use unicorn_engine::{RegisterARM64, UcHookId, Unicorn};

use crate::backend::{BackendWithData, CpuBackend};

use crate::error::EmuResult;
use crate::loader::trampoline::hle_dl_vfs::{
    clip_mmap_backings_after_truncate, collect_shared_backings_for_path,
    collect_shared_backings_in_range, read_mmap_slices, take_munmap_shared_backings,
};
use crate::loader::trampoline::MmapFileBacking;
use crate::memory::{align_down, align_up, read_guest_cstr as read_guest_c_string, MemoryManager, PAGE_SIZE};
use crate::os::net::{
    parse_sockaddr, serialize_sockaddr, AF_INET, FIONBIO, O_NONBLOCK, SIOCGIFADDR, SIOCGIFCONF,
    SIOCGIFFLAGS, SIOCGIFHWADDR, SIOCGIFNETMASK,
};
use crate::os::task::{ThreadManager, ThreadYieldRequest};
use crate::os::vfs::{VirtualFs, EBADF, EINVAL, ENOSYS};

/// ARM64 Unicorn SVC #0 中断号 (`EXCP_SWI`)
pub const ARM64_EXCP_SWI: u32 = 2;

/// Linux AArch64 常用系统调用号 (asm-generic/unistd.h)
pub const SYS_EVENTFD2: u64 = 19;
pub const SYS_EPOLL_CREATE1: u64 = 20;
pub const SYS_EPOLL_CTL: u64 = 21;
pub const SYS_EPOLL_PWAIT: u64 = 22;
pub const SYS_FCNTL: u64 = 25;
pub const SYS_IOCTL: u64 = 29;
pub const SYS_OPENAT: u64 = 56;
pub const SYS_CLOSE: u64 = 57;
pub const SYS_PIPE2: u64 = 59;
pub const SYS_LSEEK: u64 = 62;
pub const SYS_READ: u64 = 63;
pub const SYS_WRITE: u64 = 64;
pub const SYS_PPOLL: u64 = 73;
pub const SYS_READLINKAT: u64 = 78;
pub const SYS_NEWFSTATAT: u64 = 79;
pub const SYS_FSTAT: u64 = 80;
pub const SYS_EXIT: u64 = 93;
pub const SYS_EXIT_GROUP: u64 = 94;
pub const SYS_SET_TID_ADDRESS: u64 = 96;
pub const SYS_FUTEX: u64 = 98;
pub const SYS_NANOSLEEP: u64 = 101;
pub const SYS_CLOCK_GETTIME: u64 = 113;
pub const SYS_CLOCK_GETRES: u64 = 114;
pub const SYS_CLOCK_NANOSLEEP: u64 = 115;
pub const SYS_PTRACE: u64 = 117;
pub const SYS_SCHED_YIELD: u64 = 124;
pub const SYS_TKILL: u64 = 130;
pub const SYS_TGKILL: u64 = 131;
pub const SYS_RT_SIGACTION: u64 = 134;
pub const SYS_RT_SIGPROCMASK: u64 = 135;
pub const SYS_UNAME: u64 = 160;
pub const SYS_PRCTL: u64 = 167;
pub const SYS_GETTIMEOFDAY: u64 = 169;
pub const SYS_GETPID: u64 = 172;
pub const SYS_GETPPID: u64 = 173;
pub const SYS_GETUID: u64 = 174;
pub const SYS_GETEUID: u64 = 175;
pub const SYS_GETGID: u64 = 176;
pub const SYS_GETEGID: u64 = 177;
pub const SYS_GETTID: u64 = 178;
pub const SYS_SOCKET: u64 = 198;
pub const SYS_SOCKETPAIR: u64 = 199;
pub const SYS_BIND: u64 = 200;
pub const SYS_LISTEN: u64 = 201;
pub const SYS_ACCEPT: u64 = 202;
pub const SYS_CONNECT: u64 = 203;
pub const SYS_GETSOCKNAME: u64 = 204;
pub const SYS_GETPEERNAME: u64 = 205;
pub const SYS_SENDTO: u64 = 206;
pub const SYS_RECVFROM: u64 = 207;
pub const SYS_SETSOCKOPT: u64 = 208;
pub const SYS_GETSOCKOPT: u64 = 209;
pub const SYS_SHUTDOWN: u64 = 210;
pub const SYS_BRK: u64 = 214;
pub const SYS_MUNMAP: u64 = 215;
pub const SYS_MMAP: u64 = 222;
pub const SYS_MPROTECT: u64 = 226;
pub const SYS_MADVISE: u64 = 233;
pub const SYS_ACCEPT4: u64 = 242;
pub const SYS_PRLIMIT64: u64 = 261;
pub const SYS_GETRANDOM: u64 = 278;
pub const SYS_MEMFD_CREATE: u64 = 279;
pub const SYS_MKDIRAT: u64 = 34;
pub const SYS_UNLINKAT: u64 = 35;
pub const SYS_STATFS: u64 = 43;
pub const SYS_FSTATFS: u64 = 44;
pub const SYS_FTRUNCATE: u64 = 46;
pub const SYS_FACCESSAT: u64 = 48;
pub const SYS_GETDENTS64: u64 = 61;
pub const SYS_PREAD64: u64 = 67;
pub const SYS_PWRITE64: u64 = 68;
pub const SYS_FSYNC: u64 = 82;
pub const SYS_FDATASYNC: u64 = 83;
pub const SYS_SYSINFO: u64 = 179;
pub const SYS_MSYNC: u64 = 227;
pub const SYS_FACCESSAT2: u64 = 439;

/// 构造 Linux AArch64 64-bit `struct sysinfo`（112 字节，`mem_unit = 1`），供 `SYS_sysinfo` 与 libc `sysinfo()` 共用
pub fn build_linux_sysinfo(vfs: &mut VirtualFs) -> [u8; 112] {
    let mut buf = [0u8; 112];
    let uptime_sec: i64 = vfs.uptime_secs_recorded();
    let loads: [u64; 3] = [98_304, 81_920, 65_536]; // ~1.50, 1.25, 1.00 (SI_LOAD_SHIFT = 16)
    let totalram: u64 = vfs
        .device_profile()
        .ram_total_kb
        .saturating_mul(1024)
        .max(4 * 1024 * 1024 * 1024);
    let freeram: u64 = totalram / 3;
    let sharedram: u64 = 64 * 1024 * 1024;
    let bufferram: u64 = 128 * 1024 * 1024;
    let totalswap: u64 = 4 * 1024 * 1024 * 1024;
    let freeswap: u64 = 3 * 1024 * 1024 * 1024;
    let procs: u16 = 342;
    let mem_unit: u32 = 1;

    buf[0x00..0x08].copy_from_slice(&uptime_sec.to_le_bytes());
    buf[0x08..0x10].copy_from_slice(&loads[0].to_le_bytes());
    buf[0x10..0x18].copy_from_slice(&loads[1].to_le_bytes());
    buf[0x18..0x20].copy_from_slice(&loads[2].to_le_bytes());
    buf[0x20..0x28].copy_from_slice(&totalram.to_le_bytes());
    buf[0x28..0x30].copy_from_slice(&freeram.to_le_bytes());
    buf[0x30..0x38].copy_from_slice(&sharedram.to_le_bytes());
    buf[0x38..0x40].copy_from_slice(&bufferram.to_le_bytes());
    buf[0x40..0x48].copy_from_slice(&totalswap.to_le_bytes());
    buf[0x48..0x50].copy_from_slice(&freeswap.to_le_bytes());
    buf[0x50..0x52].copy_from_slice(&procs.to_le_bytes());
    // +0x52..0x58: pad (u16) + 4B LP64 对齐填充
    // +0x58..0x68: totalhigh (u64=0), freehigh (u64=0)
    buf[0x68..0x6c].copy_from_slice(&mem_unit.to_le_bytes());
    buf
}

/// 将 Linux `PROT_READ/WRITE/EXEC` 转换为 Unicorn `Prot`
#[inline]
fn linux_prot_to_uc(prot: u64) -> Prot {
    let mut p = Prot::NONE;
    if prot & 0x1 != 0 {
        p |= Prot::READ;
    }
    if prot & 0x2 != 0 {
        p |= Prot::WRITE;
    }
    if prot & 0x4 != 0 {
        p |= Prot::EXEC;
    }
    p
}

/// 挂载 ARM64 `SVC #0` 系统调用拦截 Hook
///
/// 通过泛型闭包 `get_state` 从 Unicorn UserData (`D`) 中取出
/// `(&mut MemoryManager, &mut VirtualFs, &mut ThreadManager)`，实现与宿主状态的完全解耦。
pub fn attach_syscall_hook<'a, D, F>(uc: &mut Unicorn<'a, D>, get_state: F) -> EmuResult<UcHookId>
where
    F: FnMut(&mut D) -> (&mut MemoryManager, &mut VirtualFs, &mut ThreadManager) + 'a,
{
    attach_syscall_hook_with_interceptor(uc, get_state, |_, _, _| None)
}

/// 挂载带前置拦截器的 ARM64 `SVC #0` 系统调用 Hook
///
/// 每次触发 `SVC #0` 时先调用 `interceptor(uc, nr, &args)`：
/// - 返回 `Some(ret)`：跳过内置分发，直接将 `ret` 写入 `X0`；
/// - 返回 `None`：放行给内置 SVC 分发器处理。
pub fn attach_syscall_hook_with_interceptor<'a, D, F, I>(
    uc: &mut Unicorn<'a, D>,
    get_state: F,
    interceptor: I,
) -> EmuResult<UcHookId>
where
    F: FnMut(&mut D) -> (&mut MemoryManager, &mut VirtualFs, &mut ThreadManager) + 'a,
    I: FnMut(&mut Unicorn<'_, D>, u64, &[u64; 6]) -> Option<u64> + 'a,
{
    attach_syscall_hook_with_post(uc, get_state, interceptor, |_, _, _| {})
}

/// 挂载带前置拦截器与后置回调（在返回值写入 `X0` 后调用）的 ARM64 `SVC #0` 系统调用 Hook
pub fn attach_syscall_hook_with_post<'a, D, F, I, P>(
    uc: &mut Unicorn<'a, D>,
    mut get_state: F,
    interceptor: I,
    post_hook: P,
) -> EmuResult<UcHookId>
where
    F: FnMut(&mut D) -> (&mut MemoryManager, &mut VirtualFs, &mut ThreadManager) + 'a,
    I: FnMut(&mut Unicorn<'_, D>, u64, &[u64; 6]) -> Option<u64> + 'a,
    P: FnMut(&mut Unicorn<'_, D>, u64, &[u64; 6]) + 'a,
{
    attach_syscall_hook_inner(
        uc,
        move |d| {
            let (mem, vfs, threads) = get_state(d);
            (mem, vfs, threads, None)
        },
        interceptor,
        post_hook,
    )
}

pub(crate) fn attach_syscall_hook_with_tables<'a, D, F, I, P>(
    uc: &mut Unicorn<'a, D>,
    get_state: F,
    interceptor: I,
    post_hook: P,
) -> EmuResult<UcHookId>
where
    F: FnMut(&mut D) -> (
            &mut MemoryManager,
            &mut VirtualFs,
            &mut ThreadManager,
            Option<&mut HashMap<u64, MmapFileBacking>>,
        ) + 'a,
    I: FnMut(&mut Unicorn<'_, D>, u64, &[u64; 6]) -> Option<u64> + 'a,
    P: FnMut(&mut Unicorn<'_, D>, u64, &[u64; 6]) + 'a,
{
    attach_syscall_hook_inner(uc, get_state, interceptor, post_hook)
}

fn attach_syscall_hook_inner<'a, D, F, I, P>(
    uc: &mut Unicorn<'a, D>,
    mut get_state: F,
    interceptor: I,
    post_hook: P,
) -> EmuResult<UcHookId>
where
    F: FnMut(&mut D) -> (
            &mut MemoryManager,
            &mut VirtualFs,
            &mut ThreadManager,
            Option<&mut HashMap<u64, MmapFileBacking>>,
        ) + 'a,
    I: FnMut(&mut Unicorn<'_, D>, u64, &[u64; 6]) -> Option<u64> + 'a,
    P: FnMut(&mut Unicorn<'_, D>, u64, &[u64; 6]) + 'a,
{
    let mut interceptor = interceptor;
    let mut post_hook = post_hook;
    let hook_id = uc.add_intr_hook(move |uc, intno| {
        if intno != ARM64_EXCP_SWI {
            let pc = uc.reg_read(RegisterARM64::PC).unwrap_or(0);
            get_state(uc.get_data_mut()).1.unhandled_intr = Some((intno, pc));
            let _ = uc.emu_stop();
            return;
        }

        // AArch64 Linux ABI: X8 = syscall 号, X0..X5 = 6 个参数, 返回值写回 X0
        let nr = uc.reg_read(RegisterARM64::X8).unwrap_or(0);
        let a0 = uc.reg_read(RegisterARM64::X0).unwrap_or(0);
        let a1 = uc.reg_read(RegisterARM64::X1).unwrap_or(0);
        let a2 = uc.reg_read(RegisterARM64::X2).unwrap_or(0);
        let a3 = uc.reg_read(RegisterARM64::X3).unwrap_or(0);
        let a4 = uc.reg_read(RegisterARM64::X4).unwrap_or(0);
        let a5 = uc.reg_read(RegisterARM64::X5).unwrap_or(0);
        let args = [a0, a1, a2, a3, a4, a5];

        if let Some(custom_ret) = interceptor(uc, nr, &args) {
            let _ = uc.reg_write(RegisterARM64::X0, custom_ret);
            post_hook(uc, nr, &args);
            return;
        }

        let ret = dispatch_syscall_inner(uc, nr, args, &mut get_state);
        let has_yield = get_state(uc.get_data_mut()).2.pending_yield.is_some();
        if has_yield {
            let _ = uc.emu_stop();
        } else {
            let _ = uc.reg_write(RegisterARM64::X0, ret as u64);
            post_hook(uc, nr, &args);
        }
    })?;

    Ok(hook_id)
}

/// 核心 Syscall 分发逻辑（供 Unicorn `SVC #0` Hook 与非 Unicorn 外部陷阱循环共用）
pub fn dispatch_syscall<B, D, F>(uc: &mut B, nr: u64, args: [u64; 6], get_state: &mut F) -> i64
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut MemoryManager, &mut VirtualFs, &mut ThreadManager),
{
    dispatch_syscall_inner(uc, nr, args, &mut |d| {
        let (mem, vfs, threads) = get_state(d);
        (mem, vfs, threads, None)
    })
}

pub(crate) fn dispatch_syscall_with_tables<B, D, F>(
    uc: &mut B,
    nr: u64,
    args: [u64; 6],
    get_state: &mut F,
) -> i64
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (
        &mut MemoryManager,
        &mut VirtualFs,
        &mut ThreadManager,
        Option<&mut HashMap<u64, MmapFileBacking>>,
    ),
{
    dispatch_syscall_inner(uc, nr, args, get_state)
}

fn dispatch_syscall_inner<B, D, F>(uc: &mut B, nr: u64, args: [u64; 6], get_state: &mut F) -> i64
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (
        &mut MemoryManager,
        &mut VirtualFs,
        &mut ThreadManager,
        Option<&mut HashMap<u64, MmapFileBacking>>,
    ),
{
    match nr {
        SYS_OPENAT => {
            // openat(dirfd, pathname, flags, mode)
            let dirfd = args[0] as i32;
            let raw_path = read_guest_c_string(uc, args[1], 512);
            let path = {
                let (_, vfs, _, _) = get_state(uc.get_data_mut());
                match vfs.resolve_at_path(dirfd, &raw_path) {
                    Ok(p) => p,
                    Err(e) => return e,
                }
            };
            let slices = {
                let (_, _, _, backings) = get_state(uc.get_data_mut());
                backings
                    .as_deref()
                    .map(|b| collect_shared_backings_for_path(b, &path))
                    .unwrap_or_default()
            };
            let writes = read_mmap_slices(uc, slices);
            let (mem, vfs, _, _) = get_state(uc.get_data_mut());
            for (p, off, buf) in writes {
                vfs.write_at_path(&p, off, &buf);
            }
            vfs.open_with_flags(&path, args[2] as u32, mem)
        }
        SYS_CLOSE => {
            let fd = args[0] as i32;
            let slices = {
                let (_, vfs, _, backings) = get_state(uc.get_data_mut());
                match (vfs.fd_path(fd), backings.as_deref()) {
                    (Some(p), Some(b)) => collect_shared_backings_for_path(b, p),
                    _ => Vec::new(),
                }
            };
            let writes = read_mmap_slices(uc, slices);
            let (_, vfs, _, _) = get_state(uc.get_data_mut());
            for (p, off, buf) in writes {
                vfs.write_at_path(&p, off, &buf);
            }
            vfs.close(fd)
        }
        SYS_LSEEK => {
            let (_, vfs, _, _) = get_state(uc.get_data_mut());
            vfs.lseek(args[0] as i32, args[1] as i64, args[2] as i32)
        }
        SYS_READ => {
            let fd = args[0] as i32;
            let buf_addr = args[1];
            let count = (args[2] as usize).min(16 * 1024 * 1024);
            let slices = {
                let (_, vfs, _, backings) = get_state(uc.get_data_mut());
                match (vfs.fd_path(fd), backings.as_deref()) {
                    (Some(p), Some(b)) => collect_shared_backings_for_path(b, p),
                    _ => Vec::new(),
                }
            };
            let writes = read_mmap_slices(uc, slices);
            let data = {
                let (_, vfs, _, _) = get_state(uc.get_data_mut());
                for (p, off, buf) in writes {
                    vfs.write_at_path(&p, off, &buf);
                }
                match vfs.read(fd, count) {
                    Ok(d) => d,
                    Err(errno) => return errno,
                }
            };
            if !data.is_empty() && uc.mem_write(buf_addr, &data).is_err() {
                return EINVAL;
            }
            data.len() as i64
        }
        SYS_WRITE => {
            let fd = args[0] as i32;
            let buf_addr = args[1];
            let count = (args[2] as usize).min(16 * 1024 * 1024);
            let mut buf = vec![0u8; count];
            if count > 0 && uc.mem_read(buf_addr, &mut buf).is_err() {
                return EINVAL;
            }
            let (_, vfs, _, _) = get_state(uc.get_data_mut());
            vfs.write(fd, &buf)
        }
        SYS_READLINKAT => {
            let dirfd = args[0] as i32;
            let raw_path = read_guest_c_string(uc, args[1], 512);
            let target = {
                let (_, vfs, _, _) = get_state(uc.get_data_mut());
                let path = match vfs.resolve_at_path(dirfd, &raw_path) {
                    Ok(p) => p,
                    Err(e) => return e,
                };
                match vfs.readlink(&path) {
                    Ok(t) => t,
                    Err(e) => return e,
                }
            };
            let max_len = args[3] as usize;
            let copy_len = target.len().min(max_len);
            if uc
                .mem_write(args[2], &target.as_bytes()[..copy_len])
                .is_err()
            {
                return EINVAL;
            }
            copy_len as i64
        }
        SYS_FSTAT => {
            let fd = args[0] as i32;
            let stat_buf = args[1];
            let slices = {
                let (_, vfs, _, backings) = get_state(uc.get_data_mut());
                match (vfs.fd_path(fd), backings.as_deref()) {
                    (Some(p), Some(b)) => collect_shared_backings_for_path(b, p),
                    _ => Vec::new(),
                }
            };
            let writes = read_mmap_slices(uc, slices);
            let (mode, size) = {
                let (_, vfs, _, _) = get_state(uc.get_data_mut());
                for (p, off, buf) in writes {
                    vfs.write_at_path(&p, off, &buf);
                }
                match vfs.fstat_fd(fd) {
                    Ok(s) => s,
                    Err(e) => return e,
                }
            };
            // AArch64 `struct stat` 为 128 字节：st_mode @ +16, st_size @ +48
            let mut st = [0u8; 128];
            st[16..20].copy_from_slice(&mode.to_le_bytes());
            st[48..56].copy_from_slice(&size.to_le_bytes());
            if uc.mem_write(stat_buf, &st).is_err() {
                return EBADF;
            }
            0
        }
        SYS_GETDENTS64 => {
            let fd = args[0] as i32;
            let dirp = args[1];
            let count = (args[2] as usize).min(1024 * 1024);
            let bytes = {
                let (_, vfs, _, _) = get_state(uc.get_data_mut());
                match vfs.read_getdents64(fd, count) {
                    Ok(b) => b,
                    Err(e) => return e,
                }
            };
            if !bytes.is_empty() && uc.mem_write(dirp, &bytes).is_err() {
                return EBADF;
            }
            bytes.len() as i64
        }
        SYS_PREAD64 => {
            let fd = args[0] as i32;
            let buf = args[1];
            let count = (args[2] as usize).min(16 * 1024 * 1024);
            let offset = args[3] as usize;
            let slices = {
                let (_, vfs, _, backings) = get_state(uc.get_data_mut());
                match (vfs.fd_path(fd), backings.as_deref()) {
                    (Some(p), Some(b)) => collect_shared_backings_for_path(b, p),
                    _ => Vec::new(),
                }
            };
            let writes = read_mmap_slices(uc, slices);
            let data = {
                let (_, vfs, _, _) = get_state(uc.get_data_mut());
                for (p, off, b) in writes {
                    vfs.write_at_path(&p, off, &b);
                }
                match vfs.pread(fd, offset, count) {
                    Ok(d) => d,
                    Err(e) => return e,
                }
            };
            if !data.is_empty() && uc.mem_write(buf, &data).is_err() {
                return EBADF;
            }
            data.len() as i64
        }
        SYS_PWRITE64 => {
            let fd = args[0] as i32;
            let buf = args[1];
            let count = (args[2] as usize).min(16 * 1024 * 1024);
            let offset = args[3] as usize;
            let mut data = vec![0u8; count];
            if count > 0 && uc.mem_read(buf, &mut data).is_err() {
                return EBADF;
            }
            let (_, vfs, _, _) = get_state(uc.get_data_mut());
            vfs.write_at(fd, offset, &data)
        }
        SYS_FTRUNCATE => {
            let fd = args[0] as i32;
            let len = args[1];
            let (target_path, slices) = {
                let (_, vfs, _, backings) = get_state(uc.get_data_mut());
                let path = vfs.fd_path(fd).map(str::to_string);
                let slices = match (&path, backings.as_deref()) {
                    (Some(p), Some(b)) => collect_shared_backings_for_path(b, p),
                    _ => Vec::new(),
                };
                (path, slices)
            };
            let writes = read_mmap_slices(uc, slices);
            let (_, vfs, _, backings) = get_state(uc.get_data_mut());
            for (p, off, buf) in writes {
                vfs.write_at_path(&p, off, &buf);
            }
            let res = vfs.ftruncate(fd, len);
            if res == 0 {
                if let (Some(p), Some(b)) = (target_path.as_deref(), backings) {
                    clip_mmap_backings_after_truncate(b, p, len);
                }
            }
            res
        }
        SYS_FSYNC | SYS_FDATASYNC => {
            let fd = args[0] as i32;
            let (has_fd, slices) = {
                let (_, vfs, _, backings) = get_state(uc.get_data_mut());
                match vfs.fd_path(fd) {
                    Some(p) => (
                        true,
                        backings
                            .as_deref()
                            .map(|b| collect_shared_backings_for_path(b, p))
                            .unwrap_or_default(),
                    ),
                    None => (false, Vec::new()),
                }
            };
            if !has_fd {
                return EBADF;
            }
            let writes = read_mmap_slices(uc, slices);
            let (_, vfs, _, _) = get_state(uc.get_data_mut());
            for (p, off, buf) in writes {
                vfs.write_at_path(&p, off, &buf);
            }
            0
        }
        SYS_MKDIRAT => {
            let dirfd = args[0] as i32;
            let raw_path = read_guest_c_string(uc, args[1], 512);
            let (_, vfs, _, _) = get_state(uc.get_data_mut());
            let path = match vfs.resolve_at_path(dirfd, &raw_path) {
                Ok(p) => p,
                Err(e) => return e,
            };
            vfs.mkdir(&path)
        }
        SYS_UNLINKAT => {
            let dirfd = args[0] as i32;
            let raw_path = read_guest_c_string(uc, args[1], 512);
            let (_, vfs, _, _) = get_state(uc.get_data_mut());
            let path = match vfs.resolve_at_path(dirfd, &raw_path) {
                Ok(p) => p,
                Err(e) => return e,
            };
            vfs.unlink(&path)
        }
        SYS_STATFS | SYS_FSTATFS => {
            let buf = args[1];
            // AArch64 `struct statfs` = 120 字节：f_type=EXT4_SUPER_MAGIC(0xEF53), f_bsize=4096, f_blocks/bfree/bavail
            let mut st = [0u8; 120];
            st[0..8].copy_from_slice(&0xEF53u64.to_le_bytes());
            st[8..16].copy_from_slice(&4096u64.to_le_bytes());
            st[16..24].copy_from_slice(&16_777_216u64.to_le_bytes()); // 64 GB total
            st[24..32].copy_from_slice(&8_388_608u64.to_le_bytes()); // 32 GB free
            st[32..40].copy_from_slice(&8_388_608u64.to_le_bytes()); // 32 GB avail
            st[64..72].copy_from_slice(&255u64.to_le_bytes()); // f_namelen
            if buf != 0 && uc.mem_write(buf, &st).is_err() {
                return EBADF;
            }
            0
        }
        SYS_NEWFSTATAT => {
            let dirfd = args[0] as i32;
            let raw_path = read_guest_c_string(uc, args[1], 512);
            let stat_buf = args[2];
            let flags = args[3];
            const AT_FDCWD: i32 = -100;
            const AT_SYMLINK_NOFOLLOW: u64 = 0x100;
            const AT_EMPTY_PATH: u64 = 0x1000;
            let follow_symlinks = (flags & AT_SYMLINK_NOFOLLOW) == 0;
            let target_path = if !(raw_path.is_empty() && (flags & AT_EMPTY_PATH) != 0) {
                let (_, vfs, _, _) = get_state(uc.get_data_mut());
                match vfs.resolve_at_path(dirfd, &raw_path) {
                    Ok(p) => Some(p),
                    Err(e) => return e,
                }
            } else {
                None
            };
            let slices = {
                let (_, vfs, _, backings) = get_state(uc.get_data_mut());
                let p = if let Some(ref p) = target_path {
                    Some(p.as_str())
                } else if dirfd == AT_FDCWD {
                    Some("/")
                } else {
                    vfs.fd_path(dirfd)
                };
                match (p, backings.as_deref()) {
                    (Some(p), Some(b)) => collect_shared_backings_for_path(b, p),
                    _ => Vec::new(),
                }
            };
            let writes = read_mmap_slices(uc, slices);
            let (mode, size) = {
                let (mem, vfs, _, _) = get_state(uc.get_data_mut());
                for (p, off, buf) in writes {
                    vfs.write_at_path(&p, off, &buf);
                }
                if let Some(ref path) = target_path {
                    match vfs.stat_path_with_follow(path, mem, follow_symlinks) {
                        Ok(s) => s,
                        Err(e) => return e,
                    }
                } else {
                    let res = if dirfd == AT_FDCWD {
                        vfs.stat_path_with_follow("/", mem, follow_symlinks)
                    } else {
                        vfs.fstat_fd(dirfd)
                    };
                    match res {
                        Ok(s) => s,
                        Err(e) => return e,
                    }
                }
            };
            let mut st = [0u8; 128];
            st[16..20].copy_from_slice(&mode.to_le_bytes());
            st[48..56].copy_from_slice(&size.to_le_bytes());
            if uc.mem_write(stat_buf, &st).is_err() {
                return EINVAL;
            }
            0
        }
        SYS_BRK => {
            let (mem, _, _, _) = get_state(uc.get_data_mut());
            mem.brk(args[0]) as i64
        }
        SYS_MMAP => {
            // mmap(addr, length, prot, flags, fd, offset)
            let hint = args[0];
            let len = args[1];
            let perms = linux_prot_to_uc(args[2]);
            let flags = args[3];
            let is_anon = (flags & 0x20) != 0;
            let shared = matches!(flags & 0x0f, 0x01 | 0x03);
            let map_fixed = (flags & 0x10) != 0;
            let fd = args[4] as i32;
            let offset = args[5] as usize;

            let file_path = if fd >= 0 && !is_anon {
                let (_, vfs, _, _) = get_state(uc.get_data_mut());
                vfs.fd_path(fd).map(str::to_string)
            } else {
                None
            };

            if let Some(ref target_path) = file_path {
                let slices = {
                    let (_, _, _, backings) = get_state(uc.get_data_mut());
                    backings
                        .as_deref()
                        .map(|b| collect_shared_backings_for_path(b, target_path))
                        .unwrap_or_default()
                };
                let writes = read_mmap_slices(uc, slices);
                let (_, vfs, _, _) = get_state(uc.get_data_mut());
                for (p, off, buf) in writes {
                    vfs.write_at_path(&p, off, &buf);
                }
            }

            let file_bytes = if file_path.is_some() {
                let (_, vfs, _, _) = get_state(uc.get_data_mut());
                vfs.read_at(fd, offset, len as usize)
            } else {
                None
            };

            let aligned_len = align_up(len.max(PAGE_SIZE), PAGE_SIZE);
            let req_hint = if map_fixed && hint != 0 {
                align_down(hint, PAGE_SIZE)
            } else {
                0
            };

            if req_hint != 0 {
                let slices = {
                    let (_, _, _, backings) = get_state(uc.get_data_mut());
                    backings
                        .map(|b| {
                            take_munmap_shared_backings(
                                b,
                                req_hint,
                                req_hint.saturating_add(aligned_len),
                            )
                        })
                        .unwrap_or_default()
                };
                let writes = read_mmap_slices(uc, slices);
                let (_, vfs, _, _) = get_state(uc.get_data_mut());
                for (p, off, buf) in writes {
                    vfs.write_at_path(&p, off, &buf);
                }
            }

            let label = file_path
                .as_deref()
                .map(|p| format!("[mmap:{p}]"))
                .unwrap_or_else(|| "[anon:sys_mmap]".to_string());

            let mapped_addr = {
                let mut tmp_mem =
                    std::mem::replace(get_state(uc.get_data_mut()).0, MemoryManager::new(0, 0));
                let res = tmp_mem.mmap(uc, req_hint, aligned_len, perms, label, offset as u64);
                *get_state(uc.get_data_mut()).0 = tmp_mem;
                res
            };

            let addr = match mapped_addr {
                Ok(a) => a,
                Err(_) => return EINVAL,
            };
            if let Some(bytes) = file_bytes {
                if !bytes.is_empty() {
                    let _ = uc.mem_write(addr, &bytes);
                }
            }
            if shared {
                if let Some(path) = file_path {
                    if let Some(b) = get_state(uc.get_data_mut()).3 {
                        b.insert(
                            addr,
                            MmapFileBacking {
                                path,
                                offset,
                                len: len as usize,
                                shared: true,
                            },
                        );
                    }
                }
            }
            addr as i64
        }
        SYS_MSYNC => {
            let addr = args[0];
            let len = args[1] as usize;
            let slices = {
                let (_, _, _, backings) = get_state(uc.get_data_mut());
                backings
                    .as_deref()
                    .map(|b| collect_shared_backings_in_range(b, addr, len))
                    .unwrap_or_default()
            };
            let writes = read_mmap_slices(uc, slices);
            let (_, vfs, _, _) = get_state(uc.get_data_mut());
            for (p, off, buf) in writes {
                vfs.write_at_path(&p, off, &buf);
            }
            0
        }
        SYS_MUNMAP => {
            let aligned_start = align_down(args[0], PAGE_SIZE);
            let aligned_len = align_up(args[1].max(PAGE_SIZE), PAGE_SIZE);
            let aligned_end = aligned_start.saturating_add(aligned_len);
            let slices = {
                let (_, _, _, backings) = get_state(uc.get_data_mut());
                backings
                    .map(|b| take_munmap_shared_backings(b, aligned_start, aligned_end))
                    .unwrap_or_default()
            };
            let writes = read_mmap_slices(uc, slices);
            {
                let (_, vfs, _, _) = get_state(uc.get_data_mut());
                for (p, off, buf) in writes {
                    vfs.write_at_path(&p, off, &buf);
                }
            }
            let mut tmp_mem =
                std::mem::replace(get_state(uc.get_data_mut()).0, MemoryManager::new(0, 0));
            let res = tmp_mem.munmap(uc, aligned_start, aligned_len);
            *get_state(uc.get_data_mut()).0 = tmp_mem;
            if res.is_err() {
                return EINVAL;
            }
            0
        }
        SYS_MPROTECT => {
            let aligned_addr = align_down(args[0], PAGE_SIZE);
            let aligned_len = align_up(args[1], PAGE_SIZE);
            let perms = linux_prot_to_uc(args[2]);
            if aligned_len > 0 {
                let mut tmp_mem =
                    std::mem::replace(get_state(uc.get_data_mut()).0, MemoryManager::new(0, 0));
                let res = tmp_mem.mprotect(uc, aligned_addr, aligned_len, perms);
                *get_state(uc.get_data_mut()).0 = tmp_mem;
                if res.is_err() {
                    return EINVAL;
                }
            }
            0
        }
        SYS_MEMFD_CREATE => {
            if args[0] == 0 {
                return -14; // -EFAULT
            }
            let name = read_guest_c_string(uc, args[0], 256);
            let flags = args[1] as u32;
            get_state(uc.get_data_mut()).1.memfd_create(&name, flags)
        }
        SYS_SCHED_YIELD => {
            let (_, _, threads, _) = get_state(uc.get_data_mut());
            let cur_tid = threads.current_tid;
            if threads.in_scheduler_loop && threads.has_other_live_threads(cur_tid) {
                threads.pending_yield = Some(ThreadYieldRequest::YieldNow {
                    resume_ret: 0,
                    wake_ns: None,
                    from_syscall: true,
                });
            }
            0
        }
        SYS_MADVISE | SYS_RT_SIGACTION | SYS_RT_SIGPROCMASK | SYS_PRCTL | SYS_PRLIMIT64 => 0,
        SYS_IOCTL => {
            let fd = args[0] as i32;
            let req = args[1];
            let argp = args[2];
            match req {
                FIONBIO => {
                    let mut val_buf = [0u8; 4];
                    if argp != 0 && uc.mem_read(argp, &mut val_buf).is_ok() {
                        let nb = u32::from_le_bytes(val_buf) != 0;
                        let (_, vfs, _, _) = get_state(uc.get_data_mut());
                        let _ = vfs.net.set_nonblocking(fd, nb);
                    }
                    0
                }
                SIOCGIFFLAGS => {
                    // IFF_UP (0x1) | IFF_BROADCAST (0x2) | IFF_RUNNING (0x40) | IFF_MULTICAST (0x1000)
                    if argp != 0 {
                        let flags: u16 = 0x1043;
                        let _ = uc.mem_write(argp + 16, &flags.to_le_bytes());
                    }
                    0
                }
                SIOCGIFADDR => {
                    if argp != 0 {
                        let ipv4 = get_state(uc.get_data_mut()).1.net.config.nic.ipv4;
                        let mut sa = [0u8; 16];
                        sa[0..2].copy_from_slice(&(AF_INET as u16).to_le_bytes());
                        sa[4..8].copy_from_slice(&ipv4);
                        let _ = uc.mem_write(argp + 16, &sa);
                    }
                    0
                }
                SIOCGIFNETMASK => {
                    if argp != 0 {
                        let mask = get_state(uc.get_data_mut()).1.net.config.nic.netmask;
                        let mut sa = [0u8; 16];
                        sa[0..2].copy_from_slice(&(AF_INET as u16).to_le_bytes());
                        sa[4..8].copy_from_slice(&mask);
                        let _ = uc.mem_write(argp + 16, &sa);
                    }
                    0
                }
                SIOCGIFHWADDR => {
                    if argp != 0 {
                        let mac = get_state(uc.get_data_mut()).1.net.config.nic.mac;
                        let mut sa = [0u8; 16];
                        sa[0..2].copy_from_slice(&1u16.to_le_bytes()); // ARPHRD_ETHER
                        sa[2..8].copy_from_slice(&mac);
                        let _ = uc.mem_write(argp + 16, &sa);
                    }
                    0
                }
                SIOCGIFCONF => {
                    // struct ifconf { int ifc_len; pad(4); void *ifc_buf; } (AArch64 = 16 bytes)
                    if argp != 0 {
                        let mut hdr = [0u8; 16];
                        if uc.mem_read(argp, &mut hdr).is_ok() {
                            let cap = i32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]).max(0)
                                as usize;
                            let buf_ptr = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
                            let nic = get_state(uc.get_data_mut()).1.net.config.nic.clone();
                            // struct ifreq on AArch64 = 40 bytes (16B name + 24B union)
                            if buf_ptr != 0 && cap >= 40 {
                                let mut ifreq = [0u8; 40];
                                let nbytes = nic.name.as_bytes();
                                let nlen = nbytes.len().min(15);
                                ifreq[..nlen].copy_from_slice(&nbytes[..nlen]);
                                ifreq[16..18].copy_from_slice(&(AF_INET as u16).to_le_bytes());
                                ifreq[20..24].copy_from_slice(&nic.ipv4);
                                let _ = uc.mem_write(buf_ptr, &ifreq);
                                let _ = uc.mem_write(argp, &40i32.to_le_bytes());
                            } else {
                                let _ = uc.mem_write(argp, &40i32.to_le_bytes());
                            }
                        }
                    }
                    0
                }
                _ => 0,
            }
        }
        SYS_FCNTL => {
            let fd = args[0] as i32;
            let cmd = args[1] as i32;
            let arg = args[2] as u32;
            let (_, vfs, _, _) = get_state(uc.get_data_mut());
            match cmd {
                3 => {
                    // F_GETFL
                    if vfs.net.is_nonblocking(fd) {
                        O_NONBLOCK as i64
                    } else {
                        0
                    }
                }
                4 => {
                    // F_SETFL
                    if vfs.net.contains_fd(fd) {
                        vfs.net.set_nonblocking(fd, (arg & O_NONBLOCK) != 0);
                    }
                    0
                }
                5 | 36 => {
                    if args[2] != 0 {
                        let _ = uc.mem_write(args[2], &2i16.to_le_bytes());
                    }
                    0
                }
                _ => 0,
            }
        }
        SYS_EVENTFD2 => {
            let initval = args[0];
            let flags = args[1] as u32;
            let (_, vfs, _, _) = get_state(uc.get_data_mut());
            let fd = vfs.alloc_raw_fd();
            vfs.net.create_eventfd(fd, initval, flags)
        }
        SYS_EPOLL_CREATE1 => {
            let (_, vfs, _, _) = get_state(uc.get_data_mut());
            let fd = vfs.alloc_raw_fd();
            vfs.net.create_epoll(fd)
        }
        SYS_EPOLL_CTL => {
            let epfd = args[0] as i32;
            let op = args[1] as i32;
            let fd = args[2] as i32;
            let ev_ptr = args[3];
            let (events, data) = if ev_ptr != 0 {
                // struct epoll_event on AArch64: u32 events (0..4) + u32 pad (4..8) + u64 data (8..16)
                let mut buf = [0u8; 16];
                if uc.mem_read(ev_ptr, &mut buf).is_ok() {
                    let ev = u32::from_le_bytes(buf[0..4].try_into().unwrap());
                    let dt = u64::from_le_bytes(buf[8..16].try_into().unwrap());
                    (ev, dt)
                } else {
                    (0, 0)
                }
            } else {
                (0, 0)
            };
            get_state(uc.get_data_mut())
                .1
                .net
                .epoll_ctl(epfd, op, fd, events, data)
        }
        SYS_EPOLL_PWAIT => {
            let epfd = args[0] as i32;
            let ev_ptr = args[1];
            let max_events = (args[2] as i32).max(0) as usize;
            let timeout_ms = args[3] as i32;
            let res = get_state(uc.get_data_mut())
                .1
                .net
                .epoll_wait(epfd, max_events, timeout_ms);
            match res {
                Ok(ready) => {
                    for (i, (ev, dt)) in ready.iter().enumerate() {
                        let mut buf = [0u8; 16];
                        buf[0..4].copy_from_slice(&ev.to_le_bytes());
                        buf[8..16].copy_from_slice(&dt.to_le_bytes());
                        let _ = uc.mem_write(ev_ptr + (i as u64) * 16, &buf);
                    }
                    ready.len() as i64
                }
                Err(e) => e,
            }
        }
        SYS_PIPE2 => {
            let fds_ptr = args[0];
            let flags = args[1] as u32;
            let (rfd, wfd, ret) = {
                let (_, vfs, _, _) = get_state(uc.get_data_mut());
                let rfd = vfs.alloc_raw_fd();
                let wfd = vfs.alloc_raw_fd();
                let ret = vfs.net.create_pipe(rfd, wfd, flags);
                (rfd, wfd, ret)
            };
            if ret == 0 && fds_ptr != 0 {
                let mut pair = [0u8; 8];
                pair[0..4].copy_from_slice(&rfd.to_le_bytes());
                pair[4..8].copy_from_slice(&wfd.to_le_bytes());
                if uc.mem_write(fds_ptr, &pair).is_err() {
                    return EINVAL;
                }
            }
            ret
        }
        SYS_PPOLL => {
            // ppoll(struct pollfd *fds, nfds_t nfds, const struct timespec *tmo_p, ...)
            let fds_ptr = args[0];
            let nfds = (args[1] as usize).min(1024);
            let tmo_ptr = args[2];
            let timeout_ms = if tmo_ptr != 0 {
                let mut ts = [0u8; 16];
                if uc.mem_read(tmo_ptr, &mut ts).is_ok() {
                    let secs = i64::from_le_bytes(ts[0..8].try_into().unwrap()).max(0);
                    let nsecs = i64::from_le_bytes(ts[8..16].try_into().unwrap()).max(0);
                    (secs.saturating_mul(1000) + nsecs / 1_000_000).min(i32::MAX as i64) as i32
                } else {
                    0
                }
            } else {
                -1
            };
            let mut items = Vec::with_capacity(nfds);
            for i in 0..nfds {
                let mut pfd = [0u8; 8];
                if uc.mem_read(fds_ptr + (i as u64) * 8, &mut pfd).is_ok() {
                    let fd = i32::from_le_bytes(pfd[0..4].try_into().unwrap());
                    let ev = u16::from_le_bytes(pfd[4..6].try_into().unwrap());
                    items.push((fd, ev));
                }
            }
            let revents = get_state(uc.get_data_mut())
                .1
                .net
                .poll_fds(&items, timeout_ms);
            let mut count = 0i64;
            for (i, &rev) in revents.iter().enumerate() {
                if rev != 0 {
                    count += 1;
                }
                let _ = uc.mem_write(fds_ptr + (i as u64) * 8 + 6, &rev.to_le_bytes());
            }
            count
        }
        SYS_SOCKET => {
            let domain = args[0] as i32;
            let sock_type = args[1] as i32;
            let protocol = args[2] as i32;
            let (_, vfs, _, _) = get_state(uc.get_data_mut());
            let fd = vfs.alloc_raw_fd();
            vfs.net.create_socket(fd, domain, sock_type, protocol)
        }
        SYS_SOCKETPAIR => {
            let sv_ptr = args[3];
            let (fd0, fd1, ret) = {
                let (_, vfs, _, _) = get_state(uc.get_data_mut());
                let fd0 = vfs.alloc_raw_fd();
                let fd1 = vfs.alloc_raw_fd();
                let ret = vfs.net.create_pipe(fd0, fd1, 0);
                (fd0, fd1, ret)
            };
            if ret == 0 && sv_ptr != 0 {
                let mut pair = [0u8; 8];
                pair[0..4].copy_from_slice(&fd0.to_le_bytes());
                pair[4..8].copy_from_slice(&fd1.to_le_bytes());
                let _ = uc.mem_write(sv_ptr, &pair);
            }
            ret
        }
        SYS_BIND => {
            let fd = args[0] as i32;
            let addr_ptr = args[1];
            let addr_len = (args[2] as usize).min(128);
            let mut sa = vec![0u8; addr_len];
            if uc.mem_read(addr_ptr, &mut sa).is_err() {
                return EINVAL;
            }
            let Some(sock_addr) = parse_sockaddr(&sa) else {
                return EINVAL;
            };
            get_state(uc.get_data_mut()).1.net.bind(fd, sock_addr)
        }
        SYS_LISTEN => {
            let fd = args[0] as i32;
            get_state(uc.get_data_mut()).1.net.listen(fd)
        }
        SYS_ACCEPT | SYS_ACCEPT4 => {
            let fd = args[0] as i32;
            let addr_ptr = args[1];
            let addrlen_ptr = args[2];
            let flags = if nr == SYS_ACCEPT4 { args[3] as i32 } else { 0 };
            let (new_fd, res) = {
                let (_, vfs, _, _) = get_state(uc.get_data_mut());
                let new_fd = vfs.alloc_raw_fd();
                let res = vfs.net.accept(fd, new_fd, flags);
                (new_fd, res)
            };
            match res {
                Ok(peer) => {
                    if addr_ptr != 0 {
                        let bytes = serialize_sockaddr(peer);
                        let cap = if addrlen_ptr != 0 {
                            let mut lb = [0u8; 4];
                            if uc.mem_read(addrlen_ptr, &mut lb).is_ok() {
                                (u32::from_le_bytes(lb) as usize).min(bytes.len())
                            } else {
                                bytes.len()
                            }
                        } else {
                            bytes.len()
                        };
                        let _ = uc.mem_write(addr_ptr, &bytes[..cap]);
                        if addrlen_ptr != 0 {
                            let _ = uc.mem_write(addrlen_ptr, &(bytes.len() as u32).to_le_bytes());
                        }
                    }
                    new_fd as i64
                }
                Err(e) => e,
            }
        }
        SYS_CONNECT => {
            let fd = args[0] as i32;
            let addr_ptr = args[1];
            let addr_len = (args[2] as usize).min(128);
            let mut sa = vec![0u8; addr_len];
            if uc.mem_read(addr_ptr, &mut sa).is_err() {
                return EINVAL;
            }
            let Some(sock_addr) = parse_sockaddr(&sa) else {
                return EINVAL;
            };
            get_state(uc.get_data_mut()).1.net.connect(fd, sock_addr)
        }
        SYS_GETSOCKNAME | SYS_GETPEERNAME => {
            let fd = args[0] as i32;
            let addr_ptr = args[1];
            let addrlen_ptr = args[2];
            let addr_opt = {
                let (_, vfs, _, _) = get_state(uc.get_data_mut());
                if nr == SYS_GETSOCKNAME {
                    vfs.net.local_addr(fd)
                } else {
                    vfs.net.peer_addr(fd)
                }
            };
            let Some(addr) = addr_opt else {
                return EINVAL;
            };
            let bytes = serialize_sockaddr(addr);
            if addr_ptr != 0 {
                let cap = if addrlen_ptr != 0 {
                    let mut lb = [0u8; 4];
                    if uc.mem_read(addrlen_ptr, &mut lb).is_ok() {
                        (u32::from_le_bytes(lb) as usize).min(bytes.len())
                    } else {
                        bytes.len()
                    }
                } else {
                    bytes.len()
                };
                let _ = uc.mem_write(addr_ptr, &bytes[..cap]);
            }
            if addrlen_ptr != 0 {
                let _ = uc.mem_write(addrlen_ptr, &(bytes.len() as u32).to_le_bytes());
            }
            0
        }
        SYS_SENDTO => {
            let fd = args[0] as i32;
            let buf_ptr = args[1];
            let len = (args[2] as usize).min(1024 * 1024);
            let dest_ptr = args[4];
            let dest_len = (args[5] as usize).min(128);
            let mut data = vec![0u8; len];
            if len > 0 && uc.mem_read(buf_ptr, &mut data).is_err() {
                return EINVAL;
            }
            let dest = if dest_ptr != 0 && dest_len >= 8 {
                let mut sa = vec![0u8; dest_len];
                if uc.mem_read(dest_ptr, &mut sa).is_ok() {
                    parse_sockaddr(&sa)
                } else {
                    None
                }
            } else {
                None
            };
            get_state(uc.get_data_mut()).1.net.send(fd, &data, dest)
        }
        SYS_RECVFROM => {
            let fd = args[0] as i32;
            let buf_ptr = args[1];
            let len = (args[2] as usize).min(1024 * 1024);
            let src_ptr = args[4];
            let srclen_ptr = args[5];
            match get_state(uc.get_data_mut()).1.net.recv(fd, len) {
                Ok((data, peer)) => {
                    if !data.is_empty() && uc.mem_write(buf_ptr, &data).is_err() {
                        return EINVAL;
                    }
                    if let Some(peer_addr) = peer {
                        if src_ptr != 0 {
                            let bytes = serialize_sockaddr(peer_addr);
                            let cap = if srclen_ptr != 0 {
                                let mut lb = [0u8; 4];
                                if uc.mem_read(srclen_ptr, &mut lb).is_ok() {
                                    (u32::from_le_bytes(lb) as usize).min(bytes.len())
                                } else {
                                    bytes.len()
                                }
                            } else {
                                bytes.len()
                            };
                            let _ = uc.mem_write(src_ptr, &bytes[..cap]);
                            if srclen_ptr != 0 {
                                let _ =
                                    uc.mem_write(srclen_ptr, &(bytes.len() as u32).to_le_bytes());
                            }
                        }
                    }
                    data.len() as i64
                }
                Err(e) => e,
            }
        }
        SYS_SETSOCKOPT => {
            let fd = args[0] as i32;
            let level = args[1] as i32;
            let optname = args[2] as i32;
            let optval_ptr = args[3];
            let optlen = args[4] as usize;
            let val = if optval_ptr != 0 && optlen >= 4 {
                let mut buf = [0u8; 4];
                if uc.mem_read(optval_ptr, &mut buf).is_ok() {
                    i32::from_le_bytes(buf)
                } else {
                    0
                }
            } else {
                0
            };
            get_state(uc.get_data_mut())
                .1
                .net
                .setsockopt(fd, level, optname, val)
        }
        SYS_GETSOCKOPT => {
            let fd = args[0] as i32;
            let level = args[1] as i32;
            let optname = args[2] as i32;
            let optval_ptr = args[3];
            let optlen_ptr = args[4];
            match get_state(uc.get_data_mut())
                .1
                .net
                .getsockopt(fd, level, optname)
            {
                Ok(val) => {
                    if optval_ptr != 0 {
                        let _ = uc.mem_write(optval_ptr, &val.to_le_bytes());
                    }
                    if optlen_ptr != 0 {
                        let _ = uc.mem_write(optlen_ptr, &4u32.to_le_bytes());
                    }
                    0
                }
                Err(e) => e,
            }
        }
        SYS_SHUTDOWN => {
            let fd = args[0] as i32;
            let how = args[1] as i32;
            get_state(uc.get_data_mut()).1.net.shutdown(fd, how)
        }
        // 反调试对抗：`ptrace(PTRACE_TRACEME, ...)` 伪装未被任何调试器附加，直接返回 0
        SYS_PTRACE => 0,
        // 反调试对抗：屏蔽进程自杀信号（`tkill`/`tgkill`），防止反调试检测到异常后自毁
        SYS_TKILL | SYS_TGKILL => 0,
        // 虚拟时钟加速：`nanosleep(req, rem)` 多线程协作让出或单线程虚拟单调时钟快进
        SYS_NANOSLEEP => {
            let req_addr = args[0];
            let rem_addr = args[1];
            let mut ts = [0u8; 16];
            if req_addr == 0 || uc.mem_read(req_addr, &mut ts).is_err() {
                return -14; // -EFAULT
            }
            let sec = i64::from_le_bytes(ts[0..8].try_into().unwrap_or([0; 8]));
            let nsec = i64::from_le_bytes(ts[8..16].try_into().unwrap_or([0; 8]));
            if sec < 0 || !(0..1_000_000_000).contains(&nsec) {
                return EINVAL;
            }
            let delta_ns = (sec as u64)
                .saturating_mul(1_000_000_000)
                .saturating_add(nsec as u64);
            if rem_addr != 0 && rem_addr != req_addr {
                let _ = uc.mem_write(rem_addr, &[0u8; 16]);
            }
            let (_, vfs, threads, _) = get_state(uc.get_data_mut());
            let cur_tid = threads.current_tid;
            if threads.in_scheduler_loop && threads.has_other_live_threads(cur_tid) {
                let wake_ns = (delta_ns > 0).then(|| vfs.clock_nanos().saturating_add(delta_ns));
                threads.pending_yield = Some(ThreadYieldRequest::YieldNow {
                    resume_ret: 0,
                    wake_ns,
                    from_syscall: true,
                });
            } else {
                vfs.advance_clock_nanos(delta_ns);
            }
            0
        }
        // 完整协作式 futex：支持 FUTEX_WAIT / FUTEX_WAIT_BITSET / FUTEX_WAKE / FUTEX_WAKE_BITSET / FUTEX_REQUEUE / FUTEX_CMP_REQUEUE
        SYS_FUTEX => {
            // futex(uaddr, op, val, timeout_or_val2, uaddr2, val3)
            let uaddr = args[0];
            let op_raw = args[1] as u32;
            let op = op_raw & 0x7F; // 去除 FUTEX_PRIVATE_FLAG (128) 与 FUTEX_CLOCK_REALTIME (256)
            let is_realtime = (op_raw & 256) != 0;
            let val = args[2] as u32;
            match op {
                // FUTEX_WAIT (0) / FUTEX_WAIT_BITSET (9)
                0 | 9 => {
                    let mut cur = [0u8; 4];
                    if uaddr == 0 || uc.mem_read(uaddr, &mut cur).is_err() {
                        return -14; // -EFAULT
                    }
                    if u32::from_le_bytes(cur) != val {
                        return -11; // -EAGAIN
                    }
                    let bitset = if op == 9 { args[5] as u32 } else { u32::MAX };
                    if op == 9 && bitset == 0 {
                        return EINVAL;
                    }
                    let timeout_ptr = args[3];
                    let (clk_id, parsed_ts_ns) = if timeout_ptr != 0 {
                        let mut ts = [0u8; 16];
                        if uc.mem_read(timeout_ptr, &mut ts).is_err() {
                            return -14; // -EFAULT
                        }
                        let sec = i64::from_le_bytes(ts[0..8].try_into().unwrap_or([0; 8]));
                        let nsec = i64::from_le_bytes(ts[8..16].try_into().unwrap_or([0; 8]));
                        if sec < 0 || !(0..1_000_000_000).contains(&nsec) {
                            return EINVAL;
                        }
                        let ns = (sec as u64)
                            .saturating_mul(1_000_000_000)
                            .saturating_add(nsec as u64);
                        let clk = if op == 9 && is_realtime { 0 } else { 1 };
                        (clk, Some(ns))
                    } else {
                        (if op == 9 && is_realtime { 0 } else { 1 }, None)
                    };
                    let (_, vfs, threads, _) = get_state(uc.get_data_mut());
                    let deadline_ns = match parsed_ts_ns {
                        Some(ts_ns) => {
                            let now_ns = vfs
                                .current_clock_ns_for_id(clk_id)
                                .unwrap_or(vfs.mono_clock_ns);
                            if op == 0 {
                                // FUTEX_WAIT: 相对超时
                                if ts_ns == 0 {
                                    return -110; // -ETIMEDOUT
                                }
                                Some(now_ns.saturating_add(ts_ns))
                            } else {
                                // FUTEX_WAIT_BITSET: 绝对超时
                                if now_ns >= ts_ns {
                                    return -110; // -ETIMEDOUT
                                }
                                Some(ts_ns)
                            }
                        }
                        None => None,
                    };
                    let cur_tid = threads.current_tid;
                    if threads.in_scheduler_loop
                        && (threads.has_other_live_threads(cur_tid) || deadline_ns.is_some())
                    {
                        threads.pending_yield = Some(ThreadYieldRequest::BlockFutex {
                            uaddr,
                            bitset,
                            clk_id,
                            deadline_ns,
                        });
                        0
                    } else if let Some(dl) = deadline_ns {
                        let now_ns = vfs
                            .current_clock_ns_for_id(clk_id)
                            .unwrap_or(vfs.mono_clock_ns);
                        vfs.advance_clock_nanos(dl.saturating_sub(now_ns));
                        -110 // -ETIMEDOUT
                    } else {
                        0
                    }
                }
                // FUTEX_WAKE (1) / FUTEX_WAKE_BITSET (10)
                1 | 10 => {
                    if (val as i32) < 0 {
                        return EINVAL;
                    }
                    let bitset = if op == 10 { args[5] as u32 } else { u32::MAX };
                    if op == 10 && bitset == 0 {
                        return EINVAL;
                    }
                    let (_, _, threads, _) = get_state(uc.get_data_mut());
                    threads.futex_wake(uaddr, val as usize, bitset) as i64
                }
                // FUTEX_REQUEUE (3) / FUTEX_CMP_REQUEUE (4)
                3 | 4 => {
                    let nr_wake_i32 = val as i32;
                    let nr_requeue_u32 = args[3] as u32;
                    if nr_wake_i32 < 0 || (nr_requeue_u32 as i32) < 0 {
                        return EINVAL;
                    }
                    if op == 4 {
                        let mut cur = [0u8; 4];
                        if uaddr == 0 || uc.mem_read(uaddr, &mut cur).is_err() {
                            return -14; // -EFAULT
                        }
                        if u32::from_le_bytes(cur) != args[5] as u32 {
                            return -11; // -EAGAIN
                        }
                    }
                    let max_wake = nr_wake_i32 as usize;
                    let max_requeue = nr_requeue_u32 as usize;
                    let uaddr2 = args[4];
                    let (_, _, threads, _) = get_state(uc.get_data_mut());
                    let (woken, requeued) =
                        threads.futex_requeue_counts(uaddr, uaddr2, max_wake, max_requeue);
                    if op == 3 {
                        woken as i64
                    } else {
                        (woken + requeued) as i64
                    }
                }
                _ => 0,
            }
        }
        SYS_SET_TID_ADDRESS => {
            let (_, vfs, _, _) = get_state(uc.get_data_mut());
            vfs.tid as i64
        }
        SYS_GETPID => {
            let (_, vfs, _, _) = get_state(uc.get_data_mut());
            vfs.pid as i64
        }
        SYS_GETPPID => {
            let (_, vfs, _, _) = get_state(uc.get_data_mut());
            vfs.ppid as i64
        }
        SYS_GETUID | SYS_GETEUID | SYS_GETGID | SYS_GETEGID => {
            let (_, vfs, _, _) = get_state(uc.get_data_mut());
            vfs.uid as i64
        }
        SYS_GETTID => {
            let (_, vfs, _, _) = get_state(uc.get_data_mut());
            vfs.tid as i64
        }
        SYS_FACCESSAT | SYS_FACCESSAT2 => {
            // faccessat(dirfd, pathname, mode) / faccessat2(dirfd, pathname, mode, flags)
            let dirfd = args[0] as i32;
            let path_ptr = args[1];
            let mode = args[2] as u32;
            let flags = if nr == SYS_FACCESSAT2 {
                args[3] as u32
            } else {
                0
            };
            let mut probe = [0u8; 1];
            if path_ptr == 0 || uc.mem_read(path_ptr, &mut probe).is_err() {
                return -14; // -EFAULT
            }
            let raw_path = read_guest_c_string(uc, path_ptr, 1024);
            let (mem, vfs, _, _) = get_state(uc.get_data_mut());
            vfs.faccessat(dirfd, &raw_path, mode, flags, mem)
        }
        SYS_SYSINFO => {
            // sysinfo(struct sysinfo *info)
            let info_ptr = args[0];
            if info_ptr == 0 {
                return -14; // -EFAULT
            }
            let info_buf = {
                let (_, vfs, _, _) = get_state(uc.get_data_mut());
                build_linux_sysinfo(vfs)
            };
            if uc.mem_write(info_ptr, &info_buf).is_err() {
                return -14; // -EFAULT
            }
            0
        }
        SYS_CLOCK_GETTIME => {
            // clock_gettime(clk_id, struct timespec *tp) -> { tv_sec: i64, tv_nsec: i64 }
            let clk_id = args[0] as i32;
            let tp_addr = args[1];
            {
                let (_, vfs, _, _) = get_state(uc.get_data_mut());
                if let Err(e) = vfs.clock_resolution_ns(clk_id) {
                    return e;
                }
            }
            if tp_addr == 0 {
                return -14; // -EFAULT
            }
            let ns = {
                let (_, vfs, _, _) = get_state(uc.get_data_mut());
                match vfs.current_clock_ns_for_id(clk_id) {
                    Ok(v) => v,
                    Err(e) => return e,
                }
            };
            let sec = (ns / 1_000_000_000) as i64;
            let nsec = (ns % 1_000_000_000) as i64;
            let mut buf = [0u8; 16];
            buf[0..8].copy_from_slice(&sec.to_le_bytes());
            buf[8..16].copy_from_slice(&nsec.to_le_bytes());
            if uc.mem_write(tp_addr, &buf).is_err() {
                return -14; // -EFAULT
            }
            0
        }
        SYS_CLOCK_GETRES => {
            // clock_getres(clk_id, struct timespec *res) -> 1ns 分辨率（_COARSE 为 1ms）
            let clk_id = args[0] as i32;
            let res_addr = args[1];
            let res_ns = {
                let (_, vfs, _, _) = get_state(uc.get_data_mut());
                match vfs.clock_resolution_ns(clk_id) {
                    Ok(v) => v,
                    Err(e) => return e,
                }
            };
            if res_addr != 0 {
                let mut buf = [0u8; 16];
                buf[0..8].copy_from_slice(&0i64.to_le_bytes());
                buf[8..16].copy_from_slice(&(res_ns as i64).to_le_bytes());
                if uc.mem_write(res_addr, &buf).is_err() {
                    return -14; // -EFAULT
                }
            }
            0
        }
        SYS_CLOCK_NANOSLEEP => {
            // clock_nanosleep(clk_id, flags, const struct timespec *req, struct timespec *rem)
            let clk_id = args[0] as i32;
            let flags = args[1] as u32;
            let req_addr = args[2];
            let rem_addr = args[3];
            {
                let (_, vfs, _, _) = get_state(uc.get_data_mut());
                if let Err(e) = vfs.validate_clock_nanosleep_id(clk_id) {
                    return e;
                }
            }
            let mut ts = [0u8; 16];
            if req_addr == 0 || uc.mem_read(req_addr, &mut ts).is_err() {
                return -14; // -EFAULT
            }
            let sec = i64::from_le_bytes(ts[0..8].try_into().unwrap_or([0; 8]));
            let nsec = i64::from_le_bytes(ts[8..16].try_into().unwrap_or([0; 8]));
            if sec < 0 || !(0..1_000_000_000).contains(&nsec) {
                return EINVAL;
            }
            let req_ns = (sec as u64)
                .saturating_mul(1_000_000_000)
                .saturating_add(nsec as u64);
            let abs_time = (flags & 1) != 0;
            let delta_ns = {
                let (_, vfs, _, _) = get_state(uc.get_data_mut());
                match vfs.clock_nanosleep_delta_ns(clk_id, abs_time, req_ns) {
                    Ok(d) => d,
                    Err(e) => return e,
                }
            };
            if !abs_time && rem_addr != 0 && rem_addr != req_addr {
                let _ = uc.mem_write(rem_addr, &[0u8; 16]);
            }
            if delta_ns > 0 {
                let (_, vfs, threads, _) = get_state(uc.get_data_mut());
                let cur_tid = threads.current_tid;
                if threads.in_scheduler_loop && threads.has_other_live_threads(cur_tid) {
                    let wake_ns = vfs.clock_nanos().saturating_add(delta_ns);
                    threads.pending_yield = Some(ThreadYieldRequest::YieldNow {
                        resume_ret: 0,
                        wake_ns: Some(wake_ns),
                        from_syscall: true,
                    });
                } else {
                    vfs.advance_clock_nanos(delta_ns);
                }
            }
            0
        }
        SYS_GETTIMEOFDAY => {
            let tv_addr = args[0];
            let tz_addr = args[1];
            let ns = {
                let (_, vfs, _, _) = get_state(uc.get_data_mut());
                vfs.current_clock_ns_for_id(0).unwrap_or(vfs.mono_clock_ns)
            };
            let sec = (ns / 1_000_000_000) as i64;
            let usec = ((ns % 1_000_000_000) / 1_000) as i64;
            let mut buf = [0u8; 16];
            buf[0..8].copy_from_slice(&sec.to_le_bytes());
            buf[8..16].copy_from_slice(&usec.to_le_bytes());
            if tv_addr != 0 && uc.mem_write(tv_addr, &buf).is_err() {
                return -14; // -EFAULT
            }
            if tz_addr != 0 && uc.mem_write(tz_addr, &[0u8; 8]).is_err() {
                return -14; // -EFAULT
            }
            0
        }
        SYS_GETRANDOM => {
            let buf_addr = args[0];
            let count = (args[1] as usize).min(4096);
            let mut out = vec![0u8; count];
            {
                let (_, vfs, _, _) = get_state(uc.get_data_mut());
                vfs.fill_random(&mut out);
            }
            if uc.mem_write(buf_addr, &out).is_err() {
                return EINVAL;
            }
            count as i64
        }
        SYS_UNAME => {
            // struct utsname: 6 个 65 字节字段 (sysname, nodename, release, version, machine, domainname)
            let buf_addr = args[0];
            let (release, version) = {
                let (_, vfs, _, _) = get_state(uc.get_data_mut());
                let dp = vfs.device_profile();
                (dp.kernel_release.clone(), dp.kernel_version.clone())
            };
            let mut uts = [0u8; 65 * 6];
            let fields = [
                "Linux",
                "localhost",
                release.as_str(),
                version.as_str(),
                "aarch64",
                "(none)",
            ];
            for (i, f) in fields.iter().enumerate() {
                let off = i * 65;
                let copy_len = f.len().min(64);
                uts[off..off + copy_len].copy_from_slice(&f.as_bytes()[..copy_len]);
            }
            if uc.mem_write(buf_addr, &uts).is_err() {
                return EINVAL;
            }
            0
        }
        SYS_EXIT | SYS_EXIT_GROUP => {
            get_state(uc.get_data_mut()).1.stop_requested = true;
            let _ = CpuBackend::stop(uc);
            0
        }
        _ => {
            let (_, vfs, _, _) = get_state(uc.get_data_mut());
            vfs.diag().record_missing_syscall(nr);
            vfs.breadcrumbs()
                .push(format!("[SVC ENOSYS] nr={nr} (x0=0x{:x})", args[0]));
            tracing::warn!(target: "runidbg::syscall", nr, x0 = format_args!("0x{:x}", args[0]), "未实现的 ARM64 Syscall");
            ENOSYS
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emulator::AndroidEmulatorBuilder;
    use crate::os::MAIN_THREAD_TID;

    #[test]
    fn test_sys_futex_negative_counts_val2_truncation_and_op3_vs_op4() {
        let mut emu = AndroidEmulatorBuilder::new().build().unwrap();
        let uaddr1 = crate::cpu::STACK_BASE + 0x1000;
        let uaddr2 = uaddr1 + 8;

        let (w1, w2) = {
            let uc = emu.try_uc_mut().unwrap();
            uc.mem_write(uaddr1, &42u32.to_le_bytes()).unwrap();
            let tm = &mut uc.get_data_mut().trampolines.threads;
            let w1 = tm.register_worker(0x4000_0000, 1);
            let w2 = tm.register_worker(0x4000_0000, 2);
            tm.enqueue_futex_waiter(uaddr1, u32::MAX, 1, w1, None);
            tm.enqueue_futex_waiter(uaddr1, u32::MAX, 1, w2, None);
            (w1, w2)
        };
        assert!(w1 != 0 && w2 != 0);

        let uc = emu.try_uc_mut().unwrap();
        // FUTEX_WAKE with negative val (-1) -> -EINVAL (-22)
        let rc_wake_neg = dispatch_syscall(
            uc,
            SYS_FUTEX,
            [uaddr1, 128 | 1, (-1i32 as u32) as u64, 0, 0, 0],
            &mut |s| (&mut s.mem, &mut s.vfs, &mut s.trampolines.threads),
        );
        assert_eq!(rc_wake_neg, EINVAL);

        // FUTEX_REQUEUE with negative val or negative low-32 val2 -> -EINVAL
        let rc_rq_neg1 = dispatch_syscall(
            uc,
            SYS_FUTEX,
            [uaddr1, 128 | 3, (-1i32 as u32) as u64, 1, uaddr2, 0],
            &mut |s| (&mut s.mem, &mut s.vfs, &mut s.trampolines.threads),
        );
        assert_eq!(rc_rq_neg1, EINVAL);
        let rc_rq_neg2 = dispatch_syscall(
            uc,
            SYS_FUTEX,
            [uaddr1, 128 | 3, 1, 0x0000_0001_FFFF_FFFF, uaddr2, 0],
            &mut |s| (&mut s.mem, &mut s.vfs, &mut s.trampolines.threads),
        );
        assert_eq!(rc_rq_neg2, EINVAL);

        // FUTEX_REQUEUE (op 3) with high bits set in val2 truncates to low 32 bits (1)
        // and returns ONLY woken (1), not woken + requeued (2)
        let rc_op3 = dispatch_syscall(
            uc,
            SYS_FUTEX,
            [uaddr1, 128 | 3, 1, 0xFFFF_0000_0000_0001, uaddr2, 0],
            &mut |s| (&mut s.mem, &mut s.vfs, &mut s.trampolines.threads),
        );
        assert_eq!(rc_op3, 1);

        // Re-enqueue both on uaddr1 and test FUTEX_CMP_REQUEUE (op 4) returns woken + requeued (2)
        {
            let tm = &mut uc.get_data_mut().trampolines.threads;
            let _ = tm.futex_wake(uaddr2, 10, u32::MAX);
            tm.enqueue_futex_waiter(uaddr1, u32::MAX, 1, w1, None);
            tm.enqueue_futex_waiter(uaddr1, u32::MAX, 1, w2, None);
        }
        let rc_op4 = dispatch_syscall(
            uc,
            SYS_FUTEX,
            [uaddr1, 128 | 4, 1, 0x0000_0005_0000_0001, uaddr2, 42],
            &mut |s| (&mut s.mem, &mut s.vfs, &mut s.trampolines.threads),
        );
        assert_eq!(rc_op4, 2);
    }

    #[test]
    fn test_sys_clock_nanosleep_yields_cooperatively_in_multithreaded_mode() {
        let mut emu = AndroidEmulatorBuilder::new().build().unwrap();
        let req_addr = crate::cpu::STACK_BASE + 0x1000;
        // Relative sleep: 5ms on CLOCK_MONOTONIC (clk_id = 1)
        let mut ts = [0u8; 16];
        ts[0..8].copy_from_slice(&0i64.to_le_bytes());
        ts[8..16].copy_from_slice(&5_000_000i64.to_le_bytes());

        let uc = emu.try_uc_mut().unwrap();
        uc.mem_write(req_addr, &ts).unwrap();
        let before_ns = uc.get_data().vfs.clock_nanos();
        {
            let tm = &mut uc.get_data_mut().trampolines.threads;
            tm.ensure_main_thread(0x7000_0000, 0x707f_ff00, 0x6000_0000, 0x6000_0100);
            tm.current_tid = MAIN_THREAD_TID;
            tm.in_scheduler_loop = true;
            let _ = tm.register_worker(0x4000_0000, 0);
        }

        let rc = dispatch_syscall(
            uc,
            SYS_CLOCK_NANOSLEEP,
            [1, 0, req_addr, 0, 0, 0],
            &mut |s| (&mut s.mem, &mut s.vfs, &mut s.trampolines.threads),
        );
        assert_eq!(rc, 0);
        // Global clock must NOT have been fast-forwarded immediately
        assert_eq!(uc.get_data().vfs.clock_nanos(), before_ns);
        // Must emit cooperative YieldNow with wake_ns = before_ns + 5ms and from_syscall = true
        assert_eq!(
            uc.get_data().trampolines.threads.pending_yield,
            Some(ThreadYieldRequest::YieldNow {
                resume_ret: 0,
                wake_ns: Some(before_ns + 5_000_000),
                from_syscall: true,
            })
        );
    }
}
