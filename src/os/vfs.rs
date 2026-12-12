use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::crash::BreadcrumbRing;
use crate::diag::EnvDiag;
use crate::jni::types::JObjectRef;
use crate::memory::MemoryManager;
use crate::os::device::DeviceProfile;
use crate::os::net::NetManager;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferTransferKind {
    JniGetStringUtfChars,
    JniGetArrayElements,
    JniReleaseArrayElements,
    JniGetArrayRegion,
    JniSetArrayRegion,
    NdkAssetRead,
    NdkAssetGetBuffer,
    NdkSystemPropertyGet,
}

#[derive(Debug, Clone, Copy)]
pub struct BufferTransfer<'a> {
    pub kind: BufferTransferKind,
    pub name: &'a str,
    pub object: JObjectRef,
    pub address: u64,
    pub offset: usize,
    pub bytes: &'a [u8],
    pub is_write: bool,
    pub trace_insn: Option<usize>,
}

pub type BufferTransferObserver = Box<dyn FnMut(&BufferTransfer<'_>)>;

/// 标准 Linux 负错误码
pub const ENOENT: i64 = -2;
pub const EBADF: i64 = -9;
pub const EEXIST: i64 = -17;
pub const ENOTDIR: i64 = -20;
pub const EINVAL: i64 = -22;
pub const ENOSYS: i64 = -38;

/// Linux AArch64 `open`/`openat` 常用标志位
pub const O_CREAT: u32 = 0o100;
pub const O_TRUNC: u32 = 0o1000;

/// 打开的文件描述符状态
#[derive(Debug, Clone)]
pub(crate) enum OpenFileKind {
    /// 内存缓冲（合成文件或只读宿主机文件快照）
    Buffer { data: Vec<u8>, cursor: usize },
    /// 直接关联到 `overlay_files` 的可读写虚拟文件
    Overlay { cursor: usize },
    /// `/dev/urandom` / `/dev/random` 伪随机设备流
    Urandom,
    /// 标准输出 / 标准错误
    StdStream { is_stderr: bool },
    /// 虚拟/宿主机目录（供 `getdents64` 与 `opendir`/`readdir` 使用）
    Directory {
        entries: Vec<(String, u8)>,
        cursor: usize,
    },
}

/// VFS 打开文件描述符表与虚拟时钟状态的轻量快照（供 `EmuSnapshot` 同步回滚）
#[derive(Debug, Clone)]
pub(crate) struct VfsFdSnapshot {
    fds: BTreeMap<i32, OpenFile>,
    next_fd: i32,
    mono_clock_ns: u64,
    boot_clock_ns: u64,
    clock_step_ns: u64,
    realtime_offset_ns: i64,
    real_clock_advance_ns: u64,
    boot_clock_explicit: bool,
    use_real_clock: bool,
    strict_assets: bool,
    android_logs: Vec<(u8, String, String)>,
}

#[derive(Debug, Clone)]
pub(crate) struct OpenFile {
    pub path: String,
    pub kind: OpenFileKind,
}

/// `VirtualFs` 可序列化状态（供 `.rtape` 磁带持久化）
#[derive(Debug, Clone)]
pub(crate) struct VfsTapeState {
    pub package_name: String,
    pub pid: u32,
    pub ppid: u32,
    pub uid: u32,
    pub tid: u32,
    pub properties: Vec<(String, String)>,
    pub device: DeviceProfile,
    pub sysroot_mounts: Vec<(String, String)>,
    pub overlay_files: Vec<(String, Vec<u8>)>,
    pub overlay_dirs: Vec<String>,
    pub fds: Vec<(i32, OpenFile)>,
    pub next_fd: i32,
    pub rng_state: u64,
    /// libc `rand()`/`random()`/`srand()`/`srandom()` 独立用户态 PRNG 状态（与 OS 熵源 `rng_state` 严格隔离）
    pub libc_rand_state: u64,
    pub mono_clock_ns: u64,
    /// 虚拟开机时间戳（纳秒）
    pub boot_clock_ns: u64,
    /// 每次虚拟时钟读取步进纳秒
    pub clock_step_ns: u64,
    /// `CLOCK_REALTIME` 相对单调时钟的有符号纳秒偏移
    pub realtime_offset_ns: i64,
    /// 是否由用户显式设置过 `boot_clock_ns`
    pub boot_clock_explicit: bool,
    /// `use_real_clock == true` 期间通过 `sleep`/`advance_clock_nanos` 累积的快进偏移
    pub real_clock_advance_ns: u64,
    pub use_real_clock: bool,
    pub net: crate::os::net::NetTapeState,
    pub popen_outputs: Vec<(String, Vec<u8>)>,
    pub auxv_overrides: Vec<(u64, u64)>,
    pub strict_assets: bool,
    pub android_logs: Vec<(u8, String, String)>,
}

/// Overlay 虚拟文件系统与进程/设备属性上下文
///
/// 设计要点：
/// 1. 自动动态合成 `/proc/self/maps`（实时读取 `MemoryManager`）、`/proc/self/status`（默认 `TracerPid: 0`）、`/proc/self/cmdline`。
/// 2. 支持只读挂载宿主机 Sysroot 目录（如 Android `/system/lib64`），任何写操作仅落入内存 Overlay，不污染宿主机。
/// 3. 支持可读写内存 Overlay 文件与虚拟目录（供 MMKV / SQLite 等 NDK SDK 执行 `open(O_CREAT)`/`ftruncate`/`mmap`/`msync`）。
/// 4. 内置确定性 XorShift64 PRNG，便于加密算法与反调试逻辑的确定性复现。
pub struct VirtualFs {
    pub package_name: String,
    pub pid: u32,
    pub ppid: u32,
    pub uid: u32,
    pub tid: u32,
    /// Android 系统属性表（供 `__system_property_get` 与反调试查询）
    pub properties: HashMap<String, String>,
    /// 当前设备参数画像（与系统属性、`/proc/*`、`uname` 保持同步）
    device: DeviceProfile,
    /// 只读宿主机目录挂载点：(虚拟前缀, 宿主机路径)
    sysroot_mounts: Vec<(String, PathBuf)>,
    /// 内存 Overlay 文件表：虚拟绝对路径 -> 字节内容
    overlay_files: HashMap<String, Vec<u8>>,
    /// 虚拟目录集合
    overlay_dirs: HashSet<String>,
    /// 进程 FD 表
    fds: BTreeMap<i32, OpenFile>,
    next_fd: i32,
    /// OS 熵源确定性伪随机数状态（专供 `/dev/urandom`、`getrandom`、`arc4random*`，不受 `srand`/`rand` 干扰）
    rng_state: u64,
    /// libc 用户态 PRNG 状态（专供 `rand`/`random`/`srand`/`srandom`，POSIX 默认初值 1）
    libc_rand_state: u64,
    /// 虚拟单调时钟（纳秒），默认每次调用递增 `clock_step_ns`（默认 1ms），支持设置任意 ns 步进或冻结（0ns）
    pub mono_clock_ns: u64,
    /// 虚拟开机时间戳（纳秒），用于 `SYS_sysinfo` 与 `SystemClock.elapsedRealtimeNanos()` 计算相对运行时间
    pub boot_clock_ns: u64,
    /// 确定性虚拟时钟每次读取递增的纳秒数（默认 `1_000_000` = 1ms；设为 `0` 可精确冻结时间到纳秒）
    pub clock_step_ns: u64,
    /// `CLOCK_REALTIME` 相对 `mono_clock_ns` 的有符号纳秒偏移（默认 `0`，两者同步）
    pub realtime_offset_ns: i64,
    /// `use_real_clock == true` 模式下由 `nanosleep`/`sleep`/`advance_clock_nanos` 累积的虚拟快进纳秒偏移
    real_clock_advance_ns: u64,
    /// 用户是否通过 `set_boot_clock_nanos` 显式设置了 `boot_clock_ns`（防止后续 `set_clock_*`/`set_use_real_clock` 静默覆盖）
    boot_clock_explicit: bool,
    /// 为 true 时直接读取宿主机真实时间（适用于需要当前 Unix 时间戳的实签场景）
    pub use_real_clock: bool,
    /// 缺环境自动诊断器（关闭时零开销）
    diag: EnvDiag,
    /// 最近外部事件环形缓冲（供崩溃现场报告使用）
    breadcrumbs: BreadcrumbRing,
    /// 宿主机 Socket 透传 + Epoll/EventFD/Pipe + 虚拟网卡子系统
    pub net: NetManager,
    /// 可选 `popen(cmd, mode)` 自定义命令输出覆写表（未配置命令默认返回空输出流）
    popen_outputs: HashMap<String, Vec<u8>>,
    /// 可选 `getauxval(type)` 覆写表（如 `AT_HWCAP=16`, `AT_HWCAP2=26`）
    auxv_overrides: HashMap<u64, u64>,
    /// 可选二期时间旅行确定性事件总线（关闭时为 `None`，零开销）
    tt_bus: Option<std::sync::Arc<crate::timetravel::EventLogBus>>,
    /// 二期时间旅行离线回放专用只读宿主机文件映射（与 `overlay_files` 隔离，保持只读语义）
    replay_host_files: HashMap<String, Vec<u8>>,
    /// Guest 主动触发的进程退出/中止标记（供 `abort()` / `exit()` / `SYS_exit*` / JNI `FatalError` 通知调度循环安全停止，区别于时间片耗尽或超时）
    pub stop_requested: bool,
    /// Unicorn 非 SVC 异常中断（如 `EXCP_UDEF`）记录，避免 `add_intr_hook` 静默返回导致原地死循环
    pub unhandled_intr: Option<(u32, u64)>,
    /// 严格资产模式开关：开启后校验 `AAssetManager_fromJava` 非空入参并限制 `AAssetManager_open` 仅从 `/assets/<name>` 读取
    pub strict_assets: bool,
    /// 结构化 Android 日志队列 `(priority, tag, message)`（支持 `.rtape` 快照回滚）
    android_logs: Vec<(u8, String, String)>,
    /// 可选 JNI / NDK 缓冲区读写观察回调
    buffer_observer: Option<BufferTransferObserver>,
    pub(crate) active_trace_insn: Option<usize>,
}

impl Default for VirtualFs {
    fn default() -> Self {
        Self::new("com.example.app")
    }
}

impl VirtualFs {
    pub fn new(package_name: impl Into<String>) -> Self {
        let pkg = package_name.into();
        let device = DeviceProfile::default();
        let properties = device.to_properties();

        let mut overlay_dirs = HashSet::new();
        for dir in [
            "/",
            "/data",
            "/data/user",
            "/data/user/0",
            "/data/data",
            "/tmp",
            "/proc",
            "/proc/self",
            "/dev",
            "/system",
        ] {
            overlay_dirs.insert(dir.to_string());
        }
        overlay_dirs.insert(format!("/data/user/0/{pkg}"));
        overlay_dirs.insert(format!("/data/user/0/{pkg}/files"));
        overlay_dirs.insert(format!("/data/user/0/{pkg}/cache"));
        overlay_dirs.insert(format!("/data/data/{pkg}"));
        overlay_dirs.insert(format!("/data/data/{pkg}/files"));

        let mut fds = BTreeMap::new();
        fds.insert(
            0,
            OpenFile {
                path: "/dev/null".into(),
                kind: OpenFileKind::Buffer {
                    data: Vec::new(),
                    cursor: 0,
                },
            },
        );
        fds.insert(
            1,
            OpenFile {
                path: "/dev/stdout".into(),
                kind: OpenFileKind::StdStream { is_stderr: false },
            },
        );
        fds.insert(
            2,
            OpenFile {
                path: "/dev/stderr".into(),
                kind: OpenFileKind::StdStream { is_stderr: true },
            },
        );

        Self {
            package_name: pkg,
            pid: 10420,
            ppid: 1000,
            uid: 10123,
            tid: 10420,
            properties,
            device,
            sysroot_mounts: Vec::new(),
            overlay_files: HashMap::new(),
            overlay_dirs,
            fds,
            next_fd: 3,
            rng_state: 0x2026_1119_CAFE_BABE,
            libc_rand_state: 1,
            mono_clock_ns: 1_700_000_000_000_000_000,
            boot_clock_ns: 1_700_000_000_000_000_000 - 3600 * 1_000_000_000,
            clock_step_ns: 1_000_000,
            realtime_offset_ns: 0,
            real_clock_advance_ns: 0,
            boot_clock_explicit: false,
            use_real_clock: false,
            diag: EnvDiag::new(),
            breadcrumbs: BreadcrumbRing::new(),
            net: NetManager::new(),
            popen_outputs: HashMap::new(),
            auxv_overrides: HashMap::new(),
            tt_bus: None,
            replay_host_files: HashMap::new(),
            stop_requested: false,
            unhandled_intr: None,
            strict_assets: false,
            android_logs: Vec::new(),
            buffer_observer: None,
            active_trace_insn: None,
        }
    }

    pub fn set_strict_assets(&mut self, strict: bool) {
        self.strict_assets = strict;
    }

    pub fn push_android_log(&mut self, prio: u8, tag: impl Into<String>, msg: impl Into<String>) {
        self.android_logs.push((prio, tag.into(), msg.into()));
    }

    pub fn android_logs(&self) -> &[(u8, String, String)] {
        &self.android_logs
    }

    pub fn drain_android_logs(&mut self) -> Vec<(u8, String, String)> {
        std::mem::take(&mut self.android_logs)
    }

    pub fn set_buffer_observer(&mut self, cb: Option<BufferTransferObserver>) {
        self.buffer_observer = cb;
    }

    #[inline]
    pub fn has_buffer_observer(&self) -> bool {
        self.buffer_observer.is_some()
    }

    #[inline]
    pub fn active_trace_insn(&self) -> Option<usize> {
        self.active_trace_insn
    }

    pub(crate) fn notify_buffer_transfer(
        &mut self,
        kind: BufferTransferKind,
        name: &str,
        object: JObjectRef,
        address: u64,
        offset: usize,
        bytes: &[u8],
        is_write: bool,
    ) {
        let transfer = BufferTransfer {
            kind,
            name,
            object,
            address,
            offset,
            bytes,
            is_write,
            trace_insn: self.active_trace_insn,
        };
        self.notify_buffer_transfer_struct(&transfer);
    }

    pub(crate) fn notify_buffer_transfer_struct(&mut self, transfer: &BufferTransfer<'_>) {
        if let Some(mut cb) = self.buffer_observer.take() {
            cb(transfer);
            if self.buffer_observer.is_none() {
                self.buffer_observer = Some(cb);
            }
        }
    }

    /// 注册 `popen(cmd, ...)` 的自定义命令输出（用于按需模拟 shell 命令返回）
    pub fn set_popen_output(&mut self, cmd: impl Into<String>, output: impl Into<Vec<u8>>) {
        self.popen_outputs.insert(cmd.into(), output.into());
    }

    /// 查询 `popen(cmd, ...)` 覆写输出（优先精确匹配，其次按首尾去空白匹配）
    pub fn get_popen_output(&self, cmd: &str) -> Option<&[u8]> {
        self.popen_outputs
            .get(cmd)
            .or_else(|| self.popen_outputs.get(cmd.trim()))
            .map(Vec::as_slice)
    }

    /// 按 `AT_*` 类型覆写 `getauxval(type)` 返回值（如 `16 = AT_HWCAP`, `26 = AT_HWCAP2`）
    pub fn set_auxv(&mut self, at_type: u64, value: u64) {
        self.auxv_overrides.insert(at_type, value);
    }

    /// 查询用户覆写的 `getauxval(type)` 值
    pub fn get_auxv(&self, at_type: u64) -> Option<u64> {
        self.auxv_overrides.get(&at_type).copied()
    }

    /// 分配一个内存缓冲只读/读写虚拟 FD（供 `popen` 等 HLE 管道流使用）
    pub fn open_memory_buffer(&mut self, virtual_path: impl Into<String>, data: Vec<u8>) -> i32 {
        self.alloc_fd(
            virtual_path.into(),
            OpenFileKind::Buffer { data, cursor: 0 },
        ) as i32
    }

    pub(crate) fn set_tt_bus(
        &mut self,
        bus: Option<std::sync::Arc<crate::timetravel::EventLogBus>>,
    ) {
        self.tt_bus = bus;
    }

    pub(crate) fn set_replay_host_files(&mut self, files: HashMap<String, Vec<u8>>) {
        self.replay_host_files = files;
    }

    #[inline]
    fn is_tt_replaying(&self) -> bool {
        self.tt_bus.as_ref().is_some_and(|b| b.is_replaying())
    }

    /// 分配一个未占用的 Guest FD 号（供 Socket / Epoll / EventFD / Pipe 与文件共享 FD 空间）
    pub fn alloc_raw_fd(&mut self) -> i32 {
        let fd = self.next_fd;
        self.next_fd += 1;
        fd
    }

    pub fn set_diag(&mut self, diag: EnvDiag) {
        self.diag = diag;
    }

    pub fn diag(&self) -> &EnvDiag {
        &self.diag
    }

    /// 捕获当前打开 FD 表与虚拟时钟状态快照（供 `EmuSnapshot` 恢复时同步复位 FD 与时钟）
    pub(crate) fn capture_fd_snapshot(&self) -> VfsFdSnapshot {
        VfsFdSnapshot {
            fds: self.fds.clone(),
            next_fd: self.next_fd,
            mono_clock_ns: self.mono_clock_ns,
            boot_clock_ns: self.boot_clock_ns,
            clock_step_ns: self.clock_step_ns,
            realtime_offset_ns: self.realtime_offset_ns,
            real_clock_advance_ns: self.real_clock_advance_ns,
            boot_clock_explicit: self.boot_clock_explicit,
            use_real_clock: self.use_real_clock,
            strict_assets: self.strict_assets,
            android_logs: self.android_logs.clone(),
        }
    }

    /// 恢复打开 FD 表与虚拟时钟状态快照
    pub(crate) fn restore_fd_snapshot(&mut self, snap: &VfsFdSnapshot) {
        self.fds = snap.fds.clone();
        self.next_fd = snap.next_fd;
        self.mono_clock_ns = snap.mono_clock_ns;
        self.boot_clock_ns = snap.boot_clock_ns;
        self.clock_step_ns = snap.clock_step_ns;
        self.realtime_offset_ns = snap.realtime_offset_ns;
        self.real_clock_advance_ns = snap.real_clock_advance_ns;
        self.boot_clock_explicit = snap.boot_clock_explicit;
        self.use_real_clock = snap.use_real_clock;
        self.strict_assets = snap.strict_assets;
        self.android_logs = snap.android_logs.clone();
        self.unhandled_intr = None;
    }

    pub(crate) fn export_tape_state(&self) -> VfsTapeState {
        VfsTapeState {
            package_name: self.package_name.clone(),
            pid: self.pid,
            ppid: self.ppid,
            uid: self.uid,
            tid: self.tid,
            properties: self
                .properties
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            device: self.device.clone(),
            sysroot_mounts: self
                .sysroot_mounts
                .iter()
                .map(|(prefix, path)| (prefix.clone(), path.to_string_lossy().into_owned()))
                .collect(),
            overlay_files: self
                .overlay_files
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            overlay_dirs: self.overlay_dirs.iter().cloned().collect(),
            fds: self.fds.iter().map(|(&fd, f)| (fd, f.clone())).collect(),
            next_fd: self.next_fd,
            rng_state: self.rng_state,
            libc_rand_state: self.libc_rand_state,
            mono_clock_ns: self.mono_clock_ns,
            boot_clock_ns: self.boot_clock_ns,
            clock_step_ns: self.clock_step_ns,
            realtime_offset_ns: self.realtime_offset_ns,
            boot_clock_explicit: self.boot_clock_explicit,
            real_clock_advance_ns: self.real_clock_advance_ns,
            use_real_clock: self.use_real_clock,
            net: self.net.export_tape_state(),
            popen_outputs: self
                .popen_outputs
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            auxv_overrides: self.auxv_overrides.iter().map(|(&k, &v)| (k, v)).collect(),
            strict_assets: self.strict_assets,
            android_logs: self.android_logs.clone(),
        }
    }

    pub(crate) fn restore_tape_state(&mut self, state: VfsTapeState) {
        self.package_name = state.package_name;
        self.pid = state.pid;
        self.ppid = state.ppid;
        self.uid = state.uid;
        self.tid = state.tid;
        self.properties = state.properties.into_iter().collect();
        self.device = state.device;
        // 离线时间旅行回放模式不接触宿主机 sysroot_mounts（统一走 replay_host_files）；
        // 普通磁带恢复则清零旧挂载后按磁带记录重建存在目录，防止重复 seek 累积重复项。
        if self.is_tt_replaying() {
            self.sysroot_mounts.clear();
        } else {
            self.sysroot_mounts.clear();
            for (prefix, host_str) in state.sysroot_mounts {
                let pb = PathBuf::from(host_str);
                if pb.exists()
                    && !self
                        .sysroot_mounts
                        .iter()
                        .any(|(p, h)| p == &prefix && h == &pb)
                {
                    self.sysroot_mounts.push((prefix, pb));
                }
            }
        }
        self.overlay_files = state.overlay_files.into_iter().collect();
        self.overlay_dirs = state.overlay_dirs.into_iter().collect();
        self.fds = state.fds.into_iter().collect();
        self.next_fd = state.next_fd.max(3);
        self.rng_state = state.rng_state;
        self.libc_rand_state = if state.libc_rand_state == 0 {
            1
        } else {
            state.libc_rand_state
        };
        self.mono_clock_ns = state.mono_clock_ns;
        self.clock_step_ns = state.clock_step_ns;
        self.realtime_offset_ns = state.realtime_offset_ns;
        self.real_clock_advance_ns = if self.is_tt_replaying() {
            0
        } else {
            state.real_clock_advance_ns
        };
        self.boot_clock_explicit = state.boot_clock_explicit;
        self.use_real_clock = state.use_real_clock;
        if state.use_real_clock && !self.is_tt_replaying() && !state.boot_clock_explicit {
            let boot_anchor_ns = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
                .unwrap_or(state.mono_clock_ns);
            self.boot_clock_ns = boot_anchor_ns.saturating_sub(3600 * 1_000_000_000);
            self.boot_clock_explicit = false;
        } else {
            self.boot_clock_ns = state.boot_clock_ns;
        }
        self.net.restore_tape_state(state.net);
        self.popen_outputs = state.popen_outputs.into_iter().collect();
        self.auxv_overrides = state.auxv_overrides.into_iter().collect();
        self.strict_assets = state.strict_assets;
        self.android_logs = state.android_logs;
        self.stop_requested = false;
        self.unhandled_intr = None;
    }

    pub fn breadcrumbs(&self) -> &BreadcrumbRing {
        &self.breadcrumbs
    }

    /// 获取当前设备参数画像
    pub fn device_profile(&self) -> &DeviceProfile {
        &self.device
    }

    /// 应用新的设备参数画像，并同步更新系统属性表
    pub fn apply_device_profile(&mut self, profile: DeviceProfile) {
        for (k, v) in profile.to_properties() {
            self.properties.insert(k, v);
        }
        self.device = profile;
    }

    fn host_now_ns(&self) -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
            .unwrap_or(self.mono_clock_ns)
            .saturating_add(self.real_clock_advance_ns)
            .max(self.mono_clock_ns)
    }

    /// 切换是否使用宿主机真实时间戳（默认关闭，使用确定性虚拟时钟）
    pub fn set_use_real_clock(&mut self, enabled: bool) {
        if self.is_tt_replaying() {
            self.use_real_clock = enabled;
            return;
        }
        if self.use_real_clock == enabled {
            return;
        }
        if !enabled {
            // true -> false 切回确定性时钟时先快照当前真实时间（含累积 advance），保留已有 boot_clock_ns 避免 uptime 倒退
            self.mono_clock_ns = self.host_now_ns();
            self.real_clock_advance_ns = 0;
            self.use_real_clock = false;
            if self.boot_clock_ns > self.mono_clock_ns {
                self.boot_clock_ns = self.mono_clock_ns.saturating_sub(3600 * 1_000_000_000);
            }
        } else {
            // false -> true 切入宿主机真实纳秒时钟
            self.use_real_clock = true;
            self.real_clock_advance_ns = 0;
            let now_ns = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
                .unwrap_or(self.mono_clock_ns);
            self.mono_clock_ns = now_ns;
            if !self.boot_clock_explicit || self.boot_clock_ns > self.mono_clock_ns {
                self.boot_clock_ns = now_ns.saturating_sub(3600 * 1_000_000_000);
            }
        }
    }

    /// 手动设置虚拟时钟基准（Unix 秒），同时切回确定性虚拟时钟模式
    pub fn set_clock_secs(&mut self, unix_secs: u64) {
        self.set_clock_nanos(unix_secs.saturating_mul(1_000_000_000));
    }

    /// 手动设置虚拟时钟基准（Unix 毫秒），同时切回确定性虚拟时钟模式
    pub fn set_clock_millis(&mut self, unix_ms: u64) {
        self.set_clock_nanos(unix_ms.saturating_mul(1_000_000));
    }

    /// 手动设置虚拟时钟基准（Unix 纳秒），支持精确纳秒对齐并切回确定性虚拟时钟模式
    pub fn set_clock_nanos(&mut self, unix_ns: u64) {
        self.use_real_clock = false;
        self.real_clock_advance_ns = 0;
        self.mono_clock_ns = unix_ns;
        if !self.boot_clock_explicit || self.boot_clock_ns > self.mono_clock_ns {
            self.boot_clock_ns = self.mono_clock_ns.saturating_sub(3600 * 1_000_000_000);
        }
    }

    /// 按 `(secs, nanos)` 精确设置虚拟时钟基准（`nanos >= 1e9` 自动向秒进位，不丢弃进位秒）
    pub fn set_clock_timespec(&mut self, secs: u64, nanos: u32) {
        let total = secs
            .saturating_mul(1_000_000_000)
            .saturating_add(u64::from(nanos));
        self.set_clock_nanos(total);
    }

    /// 设置确定性虚拟时钟每次读取的纳秒步进（默认 `1_000_000` = 1ms；设为 `0` 冻结为精确设定值，`1` 为每读递增 1ns）
    pub fn set_clock_step_nanos(&mut self, step_ns: u64) {
        self.clock_step_ns = step_ns;
    }

    /// 查询当前确定性虚拟时钟步进（纳秒）
    pub fn clock_step_nanos(&self) -> u64 {
        self.clock_step_ns
    }

    /// 单独设置虚拟开机时间戳（纳秒），用于精确控制 `sysinfo().uptime`、`CLOCK_BOOTTIME` 与 `SystemClock.elapsedRealtimeNanos()`
    pub fn set_boot_clock_nanos(&mut self, boot_ns: u64) {
        self.boot_clock_ns = boot_ns;
        self.boot_clock_explicit = true;
    }

    /// 设置 `CLOCK_REALTIME` 相对单调时钟的有符号纳秒偏移（默认 0）
    pub fn set_realtime_offset_nanos(&mut self, offset_ns: i64) {
        self.realtime_offset_ns = offset_ns;
    }

    /// 将虚拟时钟向前推进精确 `delta_ns` 纳秒（真实时钟模式下同步累计到 `real_clock_advance_ns`，保证不丢推进且绝不倒退）
    pub fn advance_clock_nanos(&mut self, delta_ns: u64) -> u64 {
        if self.use_real_clock && !self.is_tt_replaying() {
            self.real_clock_advance_ns = self.real_clock_advance_ns.saturating_add(delta_ns);
            let now = self.host_now_ns();
            self.mono_clock_ns = now;
            now
        } else {
            self.mono_clock_ns = self.mono_clock_ns.saturating_add(delta_ns);
            self.mono_clock_ns
        }
    }

    #[inline]
    fn apply_realtime_offset(&self, base_ns: u64) -> u64 {
        let shifted = (base_ns as i128).saturating_add(i128::from(self.realtime_offset_ns));
        shifted.clamp(0, i128::from(u64::MAX)) as u64
    }

    /// 非破坏性查看当前单调仿真时钟（纳秒，不触发自增也不写入 TT 事件流）
    pub fn clock_nanos(&self) -> u64 {
        if self.use_real_clock && !self.is_tt_replaying() {
            self.host_now_ns()
        } else {
            self.mono_clock_ns
        }
    }

    /// 非破坏性查看当前 `CLOCK_REALTIME`（纳秒，含 `realtime_offset_ns`）
    pub fn realtime_clock_nanos(&self) -> u64 {
        self.apply_realtime_offset(self.clock_nanos())
    }

    /// 原子快照当前 `(mono_ns, realtime_ns, uptime_ns)`（仅读取一次宿主机时钟，避免两次 `SystemTime::now()` 竞态）
    pub fn clock_snapshot(&self) -> (u64, u64, u64) {
        let mono_ns = self.clock_nanos();
        let realtime_ns = self.apply_realtime_offset(mono_ns);
        let uptime_ns = mono_ns.saturating_sub(self.boot_clock_ns).max(1);
        (mono_ns, realtime_ns, uptime_ns)
    }

    /// 非破坏性查看指定 Linux `clockid_t` 当前纳秒时间（不步进 `clock_step_ns`，不写 `tt_bus`）
    pub fn peek_clock_ns_for_id(&self, clk_id: i32) -> u64 {
        let mono = self.clock_nanos();
        match clk_id {
            0 | 5 | 8 | 11 => self.apply_realtime_offset(mono),
            2 | 3 | 7 | 9 => mono.saturating_sub(self.boot_clock_ns),
            _ => mono,
        }
    }

    /// 供内置 JNI 时钟方法使用的录制/步进感知快照 `(mono_ns, realtime_ns, uptime_ns)`（走 `current_clock_ns()` 与 `tt_bus` 严格锁步）
    pub fn sample_clock_snapshot_for_jni(&mut self) -> (u64, u64, u64) {
        let mono_ns = self.current_clock_ns();
        let realtime_ns = self.apply_realtime_offset(mono_ns);
        let uptime_ns = mono_ns.saturating_sub(self.boot_clock_ns).max(1);
        (mono_ns, realtime_ns, uptime_ns)
    }

    /// 返回相对虚拟开机时刻的运行纳秒数（只读查询）
    pub fn uptime_nanos(&self) -> u64 {
        self.clock_nanos().saturating_sub(self.boot_clock_ns).max(1)
    }

    /// 返回相对虚拟开机时刻的运行秒数（只读查询）
    pub fn uptime_secs(&self) -> i64 {
        (self.uptime_nanos() / 1_000_000_000).max(1) as i64
    }

    /// 返回相对虚拟开机时刻的运行秒数，并在 `use_real_clock` 开启时经由 `current_clock_ns()` 走 `tt_bus` 记录/回放以保证时间旅行确定性
    pub fn uptime_secs_recorded(&mut self) -> i64 {
        let cur_ns = if self.use_real_clock {
            self.current_clock_ns()
        } else {
            self.mono_clock_ns
        };
        (cur_ns.saturating_sub(self.boot_clock_ns) / 1_000_000_000).max(1) as i64
    }

    /// 获取当前仿真时钟（纳秒）：时间旅行回放时严格按 `use_real_clock` 返回录制时间戳且绝不回退宿主机实时时钟；否则按 `use_real_clock` 读取实时（含累积快进偏移并保证单调）或按 `clock_step_ns` 确定性递增
    pub fn current_clock_ns(&mut self) -> u64 {
        if self.use_real_clock {
            if let Some(bus) = &self.tt_bus {
                if bus.is_replaying() {
                    if let Some(replayed) = bus.replay_clock_read() {
                        self.mono_clock_ns = replayed;
                        return replayed;
                    }
                    // 确定性回放模式下若事件流缺失，绝不读取宿主机 SystemTime::now()
                    self.mono_clock_ns = self.mono_clock_ns.saturating_add(self.clock_step_ns);
                    return self.mono_clock_ns;
                }
            }
            let now = self.host_now_ns();
            self.mono_clock_ns = now;
            if let Some(bus) = &self.tt_bus {
                bus.record_clock_read(now);
            }
            now
        } else {
            self.mono_clock_ns = self.mono_clock_ns.saturating_add(self.clock_step_ns);
            self.mono_clock_ns
        }
    }

    /// 按 Linux `clockid_t` 读取当前纳秒时间：
    /// - `0` (`CLOCK_REALTIME`) / `5` (`CLOCK_REALTIME_COARSE`) / `8` (`CLOCK_REALTIME_ALARM`) / `11` (`CLOCK_TAI`)
    /// - `1` (`CLOCK_MONOTONIC`) / `4` (`CLOCK_MONOTONIC_RAW`) / `6` (`CLOCK_MONOTONIC_COARSE`)
    /// - `7` (`CLOCK_BOOTTIME`) / `9` (`CLOCK_BOOTTIME_ALARM`) / `2` (`CLOCK_PROCESS_CPUTIME_ID`) / `3` (`CLOCK_THREAD_CPUTIME_ID`)：返回相对开机时刻的纳秒时间
    pub fn current_clock_ns_for_id(&mut self, clk_id: i32) -> Result<u64, i64> {
        match clk_id {
            0 | 5 | 8 | 11 => {
                let base = self.current_clock_ns();
                Ok(self.apply_realtime_offset(base))
            }
            1 | 4 | 6 => Ok(self.current_clock_ns()),
            2 | 3 | 7 | 9 => {
                let now = self.current_clock_ns();
                Ok(now.saturating_sub(self.boot_clock_ns))
            }
            _ => Err(EINVAL),
        }
    }

    /// 校验 `clock_nanosleep` 的 `clk_id` 合法性（与 Linux `clockid_to_kclock` 顺序一致，先于读取 `req`）
    pub fn validate_clock_nanosleep_id(&self, clk_id: i32) -> Result<(), i64> {
        const EOPNOTSUPP: i64 = -95;
        match clk_id {
            0 | 1 | 2 | 7 | 8 | 9 | 11 => Ok(()),
            4..=6 => Err(EOPNOTSUPP),
            _ => Err(EINVAL),
        }
    }

    /// 计算 Linux `clock_nanosleep(clk_id, flags, req)` 需要等待的相对纳秒时长（不推进虚拟时钟）
    pub fn clock_nanosleep_delta_ns(
        &self,
        clk_id: i32,
        abs_time: bool,
        req_ns: u64,
    ) -> Result<u64, i64> {
        self.validate_clock_nanosleep_id(clk_id)?;
        if abs_time {
            let base = i128::from(self.clock_nanos());
            let cur_i128: i128 = match clk_id {
                0 | 8 | 11 => base + i128::from(self.realtime_offset_ns),
                1 => base,
                2 | 7 | 9 => base - i128::from(self.boot_clock_ns),
                _ => return Err(EINVAL),
            };
            let diff = i128::from(req_ns) - cur_i128;
            if diff > 0 {
                Ok(diff.min(i128::from(u64::MAX)) as u64)
            } else {
                Ok(0)
            }
        } else {
            Ok(req_ns)
        }
    }

    /// 统一实现 Linux `clock_nanosleep(clk_id, flags, req)` 语义：
    /// - 仅支持 `CLOCK_REALTIME (0)`、`CLOCK_MONOTONIC (1)`、`CLOCK_PROCESS_CPUTIME_ID (2)`、`CLOCK_BOOTTIME (7)`、`CLOCK_REALTIME_ALARM (8)`、`CLOCK_BOOTTIME_ALARM (9)`、`CLOCK_TAI (11)`；
    /// - `CLOCK_MONOTONIC_RAW (4)` / `CLOCK_REALTIME_COARSE (5)` / `CLOCK_MONOTONIC_COARSE (6)` 返回 `-EOPNOTSUPP (-95)`；
    /// - `CLOCK_THREAD_CPUTIME_ID (3)` 及未知 `clk_id` 返回 `-EINVAL (-22)`；
    /// - `abs_time == true` (`TIMER_ABSTIME`) 在对应 `clk_id` 的无截断 `i128` 域内计算差值并快进虚拟时钟。
    pub fn clock_nanosleep(&mut self, clk_id: i32, abs_time: bool, req_ns: u64) -> Result<(), i64> {
        let delta = self.clock_nanosleep_delta_ns(clk_id, abs_time, req_ns)?;
        if delta > 0 {
            self.advance_clock_nanos(delta);
        }
        Ok(())
    }

    /// 返回指定 Linux `clockid_t` 的时钟分辨率（纳秒）：高精度时钟为 `1ns`，`_COARSE` 时钟为 `1_000_000ns` (1ms)
    pub fn clock_resolution_ns(&self, clk_id: i32) -> Result<u64, i64> {
        match clk_id {
            0 | 1 | 2 | 3 | 4 | 7 | 8 | 9 | 11 => Ok(1),
            5 | 6 => Ok(1_000_000),
            _ => Err(EINVAL),
        }
    }

    /// 挂载宿主机只读目录到虚拟路径（例如 `/system` -> `./sysroot/system`）
    pub fn mount_readonly(&mut self, guest_prefix: impl Into<String>, host_dir: impl AsRef<Path>) {
        let cleaned = Self::clean_path(&guest_prefix.into());
        self.sysroot_mounts
            .push((cleaned, host_dir.as_ref().to_path_buf()));
    }

    /// 记录路径的所有父目录到虚拟目录集合
    fn ensure_parent_dirs(&mut self, path: &str) {
        let mut cur = path;
        while let Some(pos) = cur.rfind('/') {
            if pos == 0 {
                self.overlay_dirs.insert("/".to_string());
                break;
            }
            cur = &cur[..pos];
            self.overlay_dirs.insert(cur.to_string());
        }
    }

    /// 写入内存 Overlay 文件（优先级高于宿主机只读挂载）
    pub fn add_overlay_file(&mut self, guest_path: impl Into<String>, data: Vec<u8>) {
        let path = Self::clean_path(&guest_path.into());
        self.ensure_parent_dirs(&path);
        self.overlay_files.insert(path, data);
    }

    /// 读取内存 Overlay 文件
    pub fn get_overlay_file(&self, guest_path: &str) -> Option<&[u8]> {
        let path = Self::clean_path(guest_path);
        self.overlay_files.get(&path).map(Vec::as_slice)
    }

    /// 设置 Android 系统属性
    pub fn set_property(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.properties.insert(key.into(), value.into());
    }

    /// 读取 Android 系统属性（未命中时自动记入缺环境诊断器）
    pub fn get_property(&self, key: &str) -> Option<&str> {
        let res = self.properties.get(key).map(String::as_str);
        if res.is_none() {
            self.diag.record_missing_property(key);
        }
        res
    }

    /// 重置 libc `rand()`/`random()` 用户态 PRNG 种子（与 `/dev/urandom`/`getrandom` 完全隔离）
    pub fn seed_libc_rand(&mut self, seed: u64) {
        self.libc_rand_state = if seed == 0 { 1 } else { seed };
    }

    /// `seed_libc_rand` 的兼容别名
    pub fn seed_random(&mut self, seed: u64) {
        self.seed_libc_rand(seed);
    }

    /// 从独立的 libc 用户态 PRNG 流生成 31-bit 非负整数（供 `rand()`/`random()` HLE 使用，不影响 `/dev/urandom`）
    pub fn next_libc_rand(&mut self) -> u32 {
        let mut b = [0u8; 4];
        for byte in &mut b {
            let mut x = self.libc_rand_state;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.libc_rand_state = x;
            *byte = (x & 0xFF) as u8;
        }
        u32::from_le_bytes(b) & 0x7FFF_FFFF
    }

    /// 生成确定性 OS 熵源随机字节（专供 `/dev/urandom`、`getrandom`、`arc4random*`，不受 `srand`/`rand` 影响）
    pub fn fill_random(&mut self, dst: &mut [u8]) {
        for byte in dst.iter_mut() {
            let mut x = self.rng_state;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.rng_state = x;
            *byte = (x & 0xFF) as u8;
        }
    }

    /// 词法规范化路径：折叠重复斜杠、消除 `.` 与 `..`（绝对路径 `..` 钳位在 `/`）并去除非根末尾斜杠
    fn clean_path(raw: &str) -> String {
        let is_abs = raw.starts_with('/');
        let mut stack: Vec<&str> = Vec::new();
        for comp in raw.split('/') {
            match comp {
                "" | "." => {}
                ".." => {
                    if is_abs || stack.last().is_some_and(|&c| c != "..") {
                        stack.pop();
                    } else {
                        stack.push("..");
                    }
                }
                other => stack.push(other),
            }
        }
        if is_abs {
            if stack.is_empty() {
                "/".to_string()
            } else {
                format!("/{}", stack.join("/"))
            }
        } else if stack.is_empty() {
            ".".to_string()
        } else {
            stack.join("/")
        }
    }

    /// 严格按路径组件边界剥离只读挂载前缀（要求绝对路径、禁止 `..` 组件、避免 `/system` 误匹配 `/system2`）
    fn strip_mount_prefix<'a>(path: &'a str, prefix: &str) -> Option<&'a str> {
        if !path.starts_with('/') {
            return None;
        }
        let norm = Self::clean_path(prefix);
        let rel = if norm == "/" {
            path.trim_start_matches('/')
        } else if path == norm {
            ""
        } else {
            path.strip_prefix(&norm)
                .and_then(|rest| rest.strip_prefix('/'))?
        };
        if rel.split('/').any(|c| c == "..") {
            return None;
        }
        Some(rel)
    }

    /// 规范化 `/proc/<pid>` 与 `/proc/<pid>/...` 为 `/proc/self...` 并清理斜杠（非空相对路径统一锚定至 `/` 防 `..` 逃逸）
    fn normalize_path(&self, raw: &str) -> String {
        if raw.is_empty() {
            return String::new();
        }
        let cleaned = if raw.starts_with('/') {
            Self::clean_path(raw)
        } else {
            Self::clean_path(&format!("/{raw}"))
        };
        let pid_exact = format!("/proc/{}", self.pid);
        if cleaned == pid_exact {
            return "/proc/self".to_string();
        }
        let pid_prefix = format!("{pid_exact}/");
        if let Some(rest) = cleaned.strip_prefix(&pid_prefix) {
            return format!("/proc/self/{rest}");
        }
        cleaned
    }

    /// 将 `*at(dirfd, path, ...)` 相对路径结合 `dirfd` 规范化为绝对路径（`AT_FDCWD = -100`）
    pub fn resolve_at_path(&self, dirfd: i32, raw_path: &str) -> Result<String, i64> {
        if raw_path.is_empty() {
            return Err(ENOENT);
        }
        if raw_path.starts_with('/') {
            return Ok(self.normalize_path(raw_path));
        }
        const AT_FDCWD: i32 = -100;
        if dirfd == AT_FDCWD {
            let abs = format!("/{raw_path}");
            return Ok(self.normalize_path(&abs));
        }
        if self.net.contains_fd(dirfd) {
            return Err(ENOTDIR);
        }
        let base = self.fds.get(&dirfd).ok_or(EBADF)?;
        if !matches!(base.kind, OpenFileKind::Directory { .. }) {
            return Err(ENOTDIR);
        }
        let joined = if base.path == "/" {
            format!("/{raw_path}")
        } else {
            format!("{}/{raw_path}", base.path.trim_end_matches('/'))
        };
        Ok(self.normalize_path(&joined))
    }

    /// 返回符合 Linux `TASK_COMM_LEN=16`（最多 15 字节）的线程名（Android 按包名尾 15 字节截断）
    fn task_comm(&self) -> &str {
        const MAX_COMM: usize = 15;
        let s = self.package_name.as_str();
        if s.len() <= MAX_COMM {
            return s;
        }
        let mut start = s.len() - MAX_COMM;
        while start < s.len() && !s.is_char_boundary(start) {
            start += 1;
        }
        &s[start..]
    }

    /// 打开虚拟文件并返回 FD（只读模式便捷封装）
    pub fn open(&mut self, raw_path: &str, mem: &MemoryManager) -> i64 {
        self.open_with_flags(raw_path, 0, mem)
    }

    /// 按 Linux `flags` 打开或创建虚拟文件并返回 FD（失败返回负 Linux errno）
    pub fn open_with_flags(&mut self, raw_path: &str, flags: u32, mem: &MemoryManager) -> i64 {
        let path = self.normalize_path(raw_path);

        // 1. 设备文件
        if path == "/dev/urandom" || path == "/dev/random" {
            return self.alloc_fd(path, OpenFileKind::Urandom);
        }
        if path == "/dev/null" || path == "/dev/ashmem" || path.starts_with("/dev/log/") {
            return self.alloc_fd(
                path,
                OpenFileKind::Buffer {
                    data: Vec::new(),
                    cursor: 0,
                },
            );
        }

        // 2. 动态合成 `/proc/self/*`
        if path == "/proc/self/maps" {
            let maps = mem.format_proc_maps().into_bytes();
            return self.alloc_fd(
                path,
                OpenFileKind::Buffer {
                    data: maps,
                    cursor: 0,
                },
            );
        }
        if path == "/proc/self/status"
            || path == format!("/proc/self/task/{}/status", self.pid)
            || path == format!("/proc/self/task/{}/status", self.tid)
        {
            let is_tid_path =
                self.tid != self.pid && path == format!("/proc/self/task/{}/status", self.tid);
            let reported_pid = if is_tid_path { self.tid } else { self.pid };
            let thread_count = if self.tid != self.pid { 2 } else { 1 };
            let status = format!(
                "Name:\t{}\nUmask:\t0077\nState:\tR (running)\nTgid:\t{}\nPid:\t{}\nPPid:\t{}\nTracerPid:\t0\nUid:\t{}\t{}\t{}\t{}\nGid:\t{}\t{}\t{}\t{}\nThreads:\t{}\nSeccomp:\t2\n",
                self.task_comm(),
                self.pid,
                reported_pid,
                self.ppid,
                self.uid,
                self.uid,
                self.uid,
                self.uid,
                self.uid,
                self.uid,
                self.uid,
                self.uid,
                thread_count
            )
            .into_bytes();
            return self.alloc_fd(
                path,
                OpenFileKind::Buffer {
                    data: status,
                    cursor: 0,
                },
            );
        }
        if path == "/proc/self/comm"
            || path == format!("/proc/self/task/{}/comm", self.pid)
            || path == format!("/proc/self/task/{}/comm", self.tid)
        {
            let comm = format!("{}\n", self.task_comm()).into_bytes();
            return self.alloc_fd(
                path,
                OpenFileKind::Buffer {
                    data: comm,
                    cursor: 0,
                },
            );
        }
        if path == "/proc/self/cmdline" {
            let mut cmdline = self.package_name.as_bytes().to_vec();
            cmdline.push(0);
            return self.alloc_fd(
                path,
                OpenFileKind::Buffer {
                    data: cmdline,
                    cursor: 0,
                },
            );
        }
        if path == "/proc/cpuinfo" {
            let data = self.device.render_proc_cpuinfo().into_bytes();
            return self.alloc_fd(path, OpenFileKind::Buffer { data, cursor: 0 });
        }
        if path == "/proc/meminfo" {
            let data = self.device.render_proc_meminfo().into_bytes();
            return self.alloc_fd(path, OpenFileKind::Buffer { data, cursor: 0 });
        }
        if path == "/proc/version" {
            let data = self.device.render_proc_version().into_bytes();
            return self.alloc_fd(path, OpenFileKind::Buffer { data, cursor: 0 });
        }
        if path == "/sys/devices/system/cpu/online" || path == "/sys/devices/system/cpu/possible" {
            let data = self.device.render_cpu_online().into_bytes();
            return self.alloc_fd(path, OpenFileKind::Buffer { data, cursor: 0 });
        }
        // 2b. 虚拟网卡与 `/proc/net/*`、`/sys/class/net/*` 合成文件
        if path == "/proc/net/route" {
            let data = self.net.config.nic.to_proc_net_route().into_bytes();
            return self.alloc_fd(path, OpenFileKind::Buffer { data, cursor: 0 });
        }
        if path == "/proc/net/if_inet6" {
            let data = self.net.config.nic.to_proc_net_if_inet6().into_bytes();
            return self.alloc_fd(path, OpenFileKind::Buffer { data, cursor: 0 });
        }
        if path == "/proc/net/arp" {
            let data = self.net.config.nic.to_proc_net_arp().into_bytes();
            return self.alloc_fd(path, OpenFileKind::Buffer { data, cursor: 0 });
        }
        if path == "/sys/class/net/lo/address" {
            return self.alloc_fd(
                path,
                OpenFileKind::Buffer {
                    data: b"00:00:00:00:00:00\n".to_vec(),
                    cursor: 0,
                },
            );
        }
        if path == format!("/sys/class/net/{}/address", self.net.config.nic.name)
            || path == "/sys/class/net/wlan0/address"
        {
            let data = format!("{}\n", self.net.config.nic.mac_string()).into_bytes();
            return self.alloc_fd(path, OpenFileKind::Buffer { data, cursor: 0 });
        }
        if path == format!("/sys/class/net/{}/operstate", self.net.config.nic.name)
            || path == "/sys/class/net/wlan0/operstate"
        {
            return self.alloc_fd(
                path,
                OpenFileKind::Buffer {
                    data: b"up\n".to_vec(),
                    cursor: 0,
                },
            );
        }

        // 2b. `/proc/self/fd/<N>` 符号链接直开
        if let Some(fd_str) = path.strip_prefix("/proc/self/fd/") {
            if let Ok(target_fd) = fd_str.parse::<i32>() {
                if let Some(existing) = self.fds.get(&target_fd).cloned() {
                    return match existing.kind {
                        OpenFileKind::Overlay { .. } => {
                            if flags & O_TRUNC != 0 {
                                if let Some(buf) = self.overlay_files.get_mut(&existing.path) {
                                    buf.clear();
                                }
                            }
                            self.alloc_fd(existing.path, OpenFileKind::Overlay { cursor: 0 })
                        }
                        OpenFileKind::Buffer { mut data, .. } => {
                            if flags & O_TRUNC != 0 {
                                data.clear();
                            }
                            self.alloc_fd(existing.path, OpenFileKind::Buffer { data, cursor: 0 })
                        }
                        OpenFileKind::Directory { entries, .. } => {
                            self.alloc_fd(existing.path, OpenFileKind::Directory { entries, cursor: 0 })
                        }
                        OpenFileKind::Urandom => self.alloc_fd(existing.path, OpenFileKind::Urandom),
                        OpenFileKind::StdStream { is_stderr } => {
                            self.alloc_fd(existing.path, OpenFileKind::StdStream { is_stderr })
                        }
                    };
                }
            }
            return ENOENT;
        }

        // 3. 内存 Overlay 文件（支持 O_TRUNC 与直接读写共享）
        if let Some(buf) = self.overlay_files.get_mut(&path) {
            if flags & O_TRUNC != 0 {
                buf.clear();
            }
            return self.alloc_fd(path, OpenFileKind::Overlay { cursor: 0 });
        }

        // 4. 只读 Sysroot 宿主机映射（离线时间旅行回放时只查 replay_host_files，保持只读 Buffer 语义且不触盘）
        if self.is_tt_replaying() {
            if let Some(data) = self.replay_host_files.get(&path) {
                return self.alloc_fd(
                    path,
                    OpenFileKind::Buffer {
                        data: data.clone(),
                        cursor: 0,
                    },
                );
            }
        } else {
            for (prefix, host_root) in &self.sysroot_mounts {
                if let Some(rel) = Self::strip_mount_prefix(&path, prefix) {
                    let host_path = host_root.join(rel);
                    if let Ok(data) = fs::read(&host_path) {
                        if let Some(bus) = &self.tt_bus {
                            bus.record_host_file(&path, &data);
                        }
                        return self.alloc_fd(path, OpenFileKind::Buffer { data, cursor: 0 });
                    }
                }
            }
        }

        // 5. 若带 O_CREAT，则在内存 Overlay 中创建新文件
        if flags & O_CREAT != 0 {
            self.ensure_parent_dirs(&path);
            self.overlay_files.insert(path.clone(), Vec::new());
            return self.alloc_fd(path, OpenFileKind::Overlay { cursor: 0 });
        }

        // 6. 若目标为已知目录，返回目录 FD（支持 openat(..., O_DIRECTORY) + getdents64）
        if let Some(entries) = self.list_dir(&path) {
            return self.alloc_fd(path, OpenFileKind::Directory { entries, cursor: 0 });
        }

        self.diag.record_missing_file(&path);
        self.breadcrumbs.push(format!("[VFS ENOENT] open({path})"));
        tracing::debug!(target: "runidbg::syscall", path = %path, "open 返回 ENOENT");
        ENOENT
    }

    /// 创建匿名内存文件描述符（Linux `memfd_create` 系统调用 279）
    pub fn memfd_create(&mut self, name: &str, flags: u32) -> i64 {
        const MFD_ALLOWED_MASK: u32 = 0x0007 | (0x3F << 26);
        if (flags & !MFD_ALLOWED_MASK) != 0 {
            return EINVAL;
        }
        let trimmed: String = name.chars().take(240).collect();
        let fd = self.next_fd;
        self.next_fd += 1;
        let path = format!("/memfd:{trimmed}#{fd}");
        self.fds.insert(
            fd,
            OpenFile {
                path,
                kind: OpenFileKind::Buffer {
                    data: Vec::new(),
                    cursor: 0,
                },
            },
        );
        fd as i64
    }

    /// 按 FD 编号读取完整缓冲/Overlay 字节（供 `android_dlopen_ext` 与 `/proc/self/fd/<N>` 加载使用）
    pub fn read_fd_bytes(&self, fd: i32, offset: usize) -> Option<(String, Vec<u8>)> {
        let file = self.fds.get(&fd)?;
        let data: &[u8] = match &file.kind {
            OpenFileKind::Buffer { data, .. } => data.as_slice(),
            OpenFileKind::Overlay { .. } => self.overlay_files.get(&file.path)?.as_slice(),
            _ => return None,
        };
        let slice = if offset >= data.len() {
            Vec::new()
        } else {
            data[offset..].to_vec()
        };
        Some((file.path.clone(), slice))
    }

    /// 按虚拟路径或 `/proc/self/fd/<N>` 读取文件字节（供动态 `dlopen` 加载器使用）
    pub fn read_file_bytes_with_name(&mut self, raw_path: &str) -> Option<(String, Vec<u8>)> {
        let path = self.normalize_path(raw_path);
        if let Some(fd_str) = path.strip_prefix("/proc/self/fd/") {
            if let Ok(fd) = fd_str.parse::<i32>() {
                return self.read_fd_bytes(fd, 0);
            }
            return None;
        }
        if let Some(data) = self.overlay_files.get(&path) {
            return Some((path, data.clone()));
        }
        if self.is_tt_replaying() {
            return self
                .replay_host_files
                .get(&path)
                .map(|data| (path, data.clone()));
        }
        for (prefix, host_root) in &self.sysroot_mounts {
            if let Some(rel) = Self::strip_mount_prefix(&path, prefix) {
                let host_path = host_root.join(rel);
                if let Ok(data) = fs::read(&host_path) {
                    if let Some(bus) = &self.tt_bus {
                        bus.record_host_file(&path, &data);
                    }
                    return Some((path, data));
                }
            }
        }
        None
    }

    fn alloc_fd(&mut self, path: String, kind: OpenFileKind) -> i64 {
        let fd = self.next_fd;
        self.next_fd += 1;
        self.fds.insert(fd, OpenFile { path, kind });
        fd as i64
    }

    /// 从 FD 读取最多 `count` 字节（支持普通文件、Socket、Pipe、EventFD）
    pub fn read(&mut self, fd: i32, count: usize) -> Result<Vec<u8>, i64> {
        if self.net.contains_fd(fd) {
            return self.net.recv(fd, count).map(|(data, _)| data);
        }
        let is_urandom = matches!(
            self.fds.get(&fd).map(|f| &f.kind),
            Some(OpenFileKind::Urandom)
        );
        if is_urandom {
            let mut out = vec![0u8; count];
            self.fill_random(&mut out);
            return Ok(out);
        }

        let overlay_info = match self.fds.get(&fd) {
            Some(OpenFile {
                path,
                kind: OpenFileKind::Overlay { cursor },
            }) => Some((path.clone(), *cursor)),
            _ => None,
        };
        if let Some((path, cursor)) = overlay_info {
            let data = self.overlay_files.get(&path).ok_or(EBADF)?;
            if cursor >= data.len() {
                return Ok(Vec::new());
            }
            let avail = (data.len() - cursor).min(count);
            let slice = data[cursor..cursor + avail].to_vec();
            if let Some(OpenFile {
                kind: OpenFileKind::Overlay { cursor: c },
                ..
            }) = self.fds.get_mut(&fd)
            {
                *c += avail;
            }
            return Ok(slice);
        }

        let file = self.fds.get_mut(&fd).ok_or(EBADF)?;
        match &mut file.kind {
            OpenFileKind::Buffer { data, cursor } => {
                if *cursor >= data.len() {
                    return Ok(Vec::new());
                }
                let avail = (data.len() - *cursor).min(count);
                let slice = data[*cursor..*cursor + avail].to_vec();
                *cursor += avail;
                Ok(slice)
            }
            OpenFileKind::Overlay { .. } | OpenFileKind::Urandom => unreachable!(),
            OpenFileKind::StdStream { .. } => Ok(Vec::new()),
            OpenFileKind::Directory { .. } => Err(EINVAL),
        }
    }

    /// 向 FD 写入字节（支持标准输出、Overlay 文件、Socket、Pipe、EventFD）
    pub fn write(&mut self, fd: i32, bytes: &[u8]) -> i64 {
        if self.net.contains_fd(fd) {
            return self.net.send(fd, bytes, None);
        }
        let overlay_info = match self.fds.get(&fd) {
            Some(OpenFile {
                path,
                kind: OpenFileKind::Overlay { cursor },
            }) => Some((path.clone(), *cursor)),
            _ => None,
        };
        if let Some((path, cursor)) = overlay_info {
            let data = self.overlay_files.entry(path).or_default();
            let end = cursor + bytes.len();
            if end > data.len() {
                data.resize(end, 0);
            }
            data[cursor..end].copy_from_slice(bytes);
            if let Some(OpenFile {
                kind: OpenFileKind::Overlay { cursor: c },
                ..
            }) = self.fds.get_mut(&fd)
            {
                *c = end;
            }
            return bytes.len() as i64;
        }

        let Some(file) = self.fds.get_mut(&fd) else {
            return EBADF;
        };
        match &mut file.kind {
            OpenFileKind::StdStream { is_stderr } => {
                let text = String::from_utf8_lossy(bytes);
                if *is_stderr {
                    eprint!("[guest stderr] {text}");
                } else {
                    print!("[guest stdout] {text}");
                }
                bytes.len() as i64
            }
            OpenFileKind::Buffer { data, cursor } => {
                let end = *cursor + bytes.len();
                if end > data.len() {
                    data.resize(end, 0);
                }
                data[*cursor..end].copy_from_slice(bytes);
                *cursor = end;
                bytes.len() as i64
            }
            OpenFileKind::Overlay { .. } => unreachable!(),
            OpenFileKind::Urandom => bytes.len() as i64,
            OpenFileKind::Directory { .. } => EBADF,
        }
    }

    /// 移动文件游标 (`SEEK_SET=0`, `SEEK_CUR=1`, `SEEK_END=2`)
    pub fn lseek(&mut self, fd: i32, offset: i64, whence: i32) -> i64 {
        let overlay_len = match self.fds.get(&fd) {
            Some(OpenFile {
                path,
                kind: OpenFileKind::Overlay { .. },
            }) => Some(self.overlay_files.get(path).map_or(0, Vec::len)),
            _ => None,
        };

        let Some(file) = self.fds.get_mut(&fd) else {
            return EBADF;
        };
        match &mut file.kind {
            OpenFileKind::Buffer { data, cursor } => {
                let base = match whence {
                    0 => 0i64,
                    1 => *cursor as i64,
                    2 => data.len() as i64,
                    _ => return EINVAL,
                };
                let new_pos = base.saturating_add(offset);
                if new_pos < 0 {
                    return EINVAL;
                }
                *cursor = new_pos as usize;
                new_pos
            }
            OpenFileKind::Overlay { cursor } => {
                let file_len = overlay_len.unwrap_or(0);
                let base = match whence {
                    0 => 0i64,
                    1 => *cursor as i64,
                    2 => file_len as i64,
                    _ => return EINVAL,
                };
                let new_pos = base.saturating_add(offset);
                if new_pos < 0 {
                    return EINVAL;
                }
                *cursor = new_pos as usize;
                new_pos
            }
            _ => 0,
        }
    }

    /// 调整打开文件的大小（供 `ftruncate` 使用，MMKV 扩容核心依赖）
    pub fn ftruncate(&mut self, fd: i32, length: u64) -> i64 {
        let overlay_path = match self.fds.get(&fd) {
            Some(OpenFile {
                path,
                kind: OpenFileKind::Overlay { .. },
            }) => Some(path.clone()),
            _ => None,
        };
        if let Some(path) = overlay_path {
            let data = self.overlay_files.entry(path).or_default();
            data.resize(length as usize, 0);
            return 0;
        }
        let Some(file) = self.fds.get_mut(&fd) else {
            return EBADF;
        };
        if let OpenFileKind::Buffer { data, .. } = &mut file.kind {
            data.resize(length as usize, 0);
            return 0;
        }
        0
    }

    /// 获取已打开 FD 的文件长度（供 `fstat` 填充 `st_size`）
    pub fn file_size(&self, fd: i32) -> Result<u64, i64> {
        let file = self.fds.get(&fd).ok_or(EBADF)?;
        match &file.kind {
            OpenFileKind::Buffer { data, .. } => Ok(data.len() as u64),
            OpenFileKind::Overlay { .. } => Ok(self
                .overlay_files
                .get(&file.path)
                .map_or(0, |v| v.len() as u64)),
            _ => Ok(0),
        }
    }

    /// 查询 FD 的 `(st_mode, st_size)`（区分目录 `S_IFDIR`、套接字 `S_IFSOCK`、字符设备 `S_IFCHR` 与普通文件 `S_IFREG`）
    pub fn fstat_fd(&self, fd: i32) -> Result<(u32, u64), i64> {
        if self.net.contains_fd(fd) {
            return Ok((0o140777, 0));
        }
        let file = self.fds.get(&fd).ok_or(EBADF)?;
        match &file.kind {
            OpenFileKind::Directory { .. } => Ok((0o040755, 4096)),
            OpenFileKind::Urandom | OpenFileKind::StdStream { .. } => Ok((0o020666, 0)),
            OpenFileKind::Buffer { data, .. } => Ok((0o100644, data.len() as u64)),
            OpenFileKind::Overlay { .. } => Ok((
                0o100644,
                self.overlay_files
                    .get(&file.path)
                    .map_or(0, |v| v.len() as u64),
            )),
        }
    }

    /// 查询路径的 `(st_mode, st_size)`（默认跟随符号链接，区分目录 `S_IFDIR|0755` 与普通文件 `S_IFREG|0644`）
    pub fn stat_path(&self, raw_path: &str, mem: &MemoryManager) -> Result<(u32, u64), i64> {
        self.stat_path_with_follow(raw_path, mem, true)
    }

    /// 查询路径的 `(st_mode, st_size)`，显式控制是否跟随符号链接（供 `lstat` / `fstatat(AT_SYMLINK_NOFOLLOW)` 使用）
    pub fn stat_path_with_follow(
        &self,
        raw_path: &str,
        mem: &MemoryManager,
        follow_symlinks: bool,
    ) -> Result<(u32, u64), i64> {
        let path = self.normalize_path(raw_path);
        if self.overlay_dirs.contains(&path) {
            return Ok((0o040755, 4096));
        }
        if let Some(data) = self.overlay_files.get(&path) {
            return Ok((0o100644, data.len() as u64));
        }
        if path == "/proc/self/maps" {
            return Ok((0o100444, mem.format_proc_maps().len() as u64));
        }
        if path == "/proc/self/task"
            || path == format!("/proc/self/task/{}", self.pid)
            || path == format!("/proc/self/task/{}", self.tid)
            || path == "/proc/self/fd"
        {
            return Ok((0o040755, 4096));
        }
        if path == "/proc/self/exe" {
            if !follow_symlinks {
                return Ok((0o120777, "/system/bin/app_process64".len() as u64));
            }
            return Ok((0o100755, 4096));
        }
        if let Some(fd_str) = path.strip_prefix("/proc/self/fd/") {
            if let Ok(fd) = fd_str.parse::<i32>() {
                if self.fds.contains_key(&fd) || self.net.contains_fd(fd) {
                    if !follow_symlinks {
                        return Ok((0o120777, 64));
                    }
                    return self.fstat_fd(fd);
                }
            }
        }
        if matches!(path.as_str(), "/dev/null" | "/dev/ashmem") || path.starts_with("/dev/log/") {
            return Ok((0o100666, 0));
        }
        if matches!(
            path.as_str(),
            "/proc/self/status"
                | "/proc/self/cmdline"
                | "/proc/self/comm"
                | "/proc/cpuinfo"
                | "/proc/meminfo"
                | "/proc/version"
                | "/sys/devices/system/cpu/online"
                | "/sys/devices/system/cpu/possible"
                | "/dev/urandom"
                | "/dev/random"
        ) || path == format!("/proc/self/task/{}/comm", self.pid)
            || path == format!("/proc/self/task/{}/status", self.pid)
            || path == format!("/proc/self/task/{}/comm", self.tid)
            || path == format!("/proc/self/task/{}/status", self.tid)
        {
            return Ok((0o100444, 0));
        }
        if self.is_tt_replaying() {
            if let Some(data) = self.replay_host_files.get(&path) {
                return Ok((0o100644, data.len() as u64));
            }
            let dir_prefix = if path == "/" {
                "/".to_string()
            } else {
                format!("{path}/")
            };
            if self
                .replay_host_files
                .keys()
                .any(|k| k.starts_with(&dir_prefix))
            {
                return Ok((0o040755, 4096));
            }
            return Err(ENOENT);
        }
        for (prefix, host_root) in &self.sysroot_mounts {
            if let Some(rel) = Self::strip_mount_prefix(&path, prefix) {
                let host_path = host_root.join(rel);
                let meta_res = if follow_symlinks {
                    fs::metadata(&host_path)
                } else {
                    fs::symlink_metadata(&host_path)
                };
                if let Ok(meta) = meta_res {
                    let mode = if !follow_symlinks && meta.file_type().is_symlink() {
                        0o120777
                    } else if meta.is_dir() {
                        0o040755
                    } else {
                        0o100644
                    };
                    if follow_symlinks && !meta.is_dir() {
                        if let Some(bus) = &self.tt_bus {
                            if let Ok(data) = fs::read(&host_path) {
                                bus.record_host_file(&path, &data);
                            }
                        }
                    }
                    return Ok((mode, meta.len()));
                }
            }
        }
        Err(ENOENT)
    }

    /// 创建虚拟目录
    pub fn mkdir(&mut self, raw_path: &str) -> i64 {
        let path = self.normalize_path(raw_path);
        if self.overlay_dirs.contains(&path) {
            return EEXIST;
        }
        self.ensure_parent_dirs(&path);
        self.overlay_dirs.insert(path);
        0
    }

    /// 检查文件或目录是否存在
    pub fn access(&self, raw_path: &str, mem: &MemoryManager) -> i64 {
        if self.stat_path(raw_path, mem).is_ok() {
            0
        } else {
            ENOENT
        }
    }

    /// 完整 `faccessat` / `faccessat2` 检查：校验 `mode` (`F_OK`/`R_OK`/`W_OK`/`X_OK`) 与 `flags` (`AT_SYMLINK_NOFOLLOW`/`AT_EACCESS`/`AT_EMPTY_PATH`)
    pub fn faccessat(
        &self,
        dirfd: i32,
        raw_path: &str,
        mode: u32,
        flags: u32,
        mem: &MemoryManager,
    ) -> i64 {
        const AT_FDCWD: i32 = -100;
        const AT_SYMLINK_NOFOLLOW: u32 = 0x100;
        const AT_EACCESS: u32 = 0x200;
        const AT_EMPTY_PATH: u32 = 0x1000;
        const EACCES: i64 = -13;

        if (mode & !0x7) != 0 || (flags & !(AT_SYMLINK_NOFOLLOW | AT_EACCESS | AT_EMPTY_PATH)) != 0
        {
            return EINVAL;
        }
        let stat_res = if raw_path.is_empty() && (flags & AT_EMPTY_PATH) != 0 {
            if dirfd == AT_FDCWD {
                self.stat_path("/", mem)
            } else {
                self.fstat_fd(dirfd)
            }
        } else {
            let path = match self.resolve_at_path(dirfd, raw_path) {
                Ok(p) => p,
                Err(e) => return e,
            };
            self.stat_path_with_follow(&path, mem, (flags & AT_SYMLINK_NOFOLLOW) == 0)
        };
        let (st_mode, _) = match stat_res {
            Ok(v) => v,
            Err(e) => return e,
        };
        if mode == 0 {
            return 0;
        }
        let perm = (st_mode >> 6) & 0x7;
        if (mode & !perm) != 0 {
            EACCES
        } else {
            0
        }
    }

    /// 删除虚拟 Overlay 文件
    pub fn unlink(&mut self, raw_path: &str) -> i64 {
        let path = self.normalize_path(raw_path);
        if self.overlay_files.remove(&path).is_some() {
            0
        } else {
            ENOENT
        }
    }

    /// 重命名虚拟 Overlay 文件
    pub fn rename(&mut self, old_raw: &str, new_raw: &str) -> i64 {
        let old_path = self.normalize_path(old_raw);
        let new_path = self.normalize_path(new_raw);
        if let Some(data) = self.overlay_files.remove(&old_path) {
            self.ensure_parent_dirs(&new_path);
            self.overlay_files.insert(new_path, data);
            0
        } else {
            ENOENT
        }
    }

    /// 按偏移读取 FD 内容（供 `mmap` / `pread` 使用，不改变当前文件游标）
    pub fn read_at(&self, fd: i32, offset: usize, len: usize) -> Option<Vec<u8>> {
        let file = self.fds.get(&fd)?;
        let src: &[u8] = match &file.kind {
            OpenFileKind::Buffer { data, .. } => data.as_slice(),
            OpenFileKind::Overlay { .. } => self.overlay_files.get(&file.path)?.as_slice(),
            _ => return None,
        };
        if offset >= src.len() {
            return Some(Vec::new());
        }
        let end = (offset + len).min(src.len());
        Some(src[offset..end].to_vec())
    }

    /// 按偏移写入 FD 内容（供 `pwrite` 使用，不改变当前文件游标）
    pub fn write_at(&mut self, fd: i32, offset: usize, bytes: &[u8]) -> i64 {
        let overlay_path = match self.fds.get(&fd) {
            Some(OpenFile {
                path,
                kind: OpenFileKind::Overlay { .. },
            }) => Some(path.clone()),
            _ => None,
        };
        if let Some(path) = overlay_path {
            let data = self.overlay_files.entry(path).or_default();
            let end = offset + bytes.len();
            if end > data.len() {
                data.resize(end, 0);
            }
            data[offset..end].copy_from_slice(bytes);
            return bytes.len() as i64;
        }
        let Some(file) = self.fds.get_mut(&fd) else {
            return EBADF;
        };
        if let OpenFileKind::Buffer { data, .. } = &mut file.kind {
            let end = offset + bytes.len();
            if end > data.len() {
                data.resize(end, 0);
            }
            data[offset..end].copy_from_slice(bytes);
            return bytes.len() as i64;
        }
        EBADF
    }

    /// 将 `mmap` 脏页写回 Overlay 文件或 memfd（即使原 FD 已关闭也能按路径写回 Overlay）
    pub fn write_at_path(&mut self, raw_path: &str, offset: usize, bytes: &[u8]) {
        let path = self.normalize_path(raw_path);
        if let Some(data) = self.overlay_files.get_mut(&path) {
            let end = offset + bytes.len();
            if end > data.len() {
                data.resize(end, 0);
            }
            data[offset..end].copy_from_slice(bytes);
            return;
        }
        if path.starts_with("/memfd:") {
            for file in self.fds.values_mut() {
                if file.path == path {
                    if let OpenFileKind::Buffer { data, .. } = &mut file.kind {
                        let end = offset + bytes.len();
                        if end > data.len() {
                            data.resize(end, 0);
                        }
                        data[offset..end].copy_from_slice(bytes);
                    }
                    break;
                }
            }
        }
    }

    /// 读取符号链接（支持 `/proc/self/exe` 与 `/proc/self/fd/<fd>`）
    pub fn readlink(&self, raw_path: &str) -> Result<String, i64> {
        let path = self.normalize_path(raw_path);
        if path == "/proc/self/exe" {
            return Ok("/system/bin/app_process64".to_string());
        }
        if let Some(fd_str) = path.strip_prefix("/proc/self/fd/") {
            if let Ok(fd) = fd_str.parse::<i32>() {
                if let Some(f) = self.fds.get(&fd) {
                    return Ok(f.path.clone());
                }
                if self.net.contains_fd(fd) {
                    return Ok(format!("socket:[{fd}]"));
                }
            }
        }
        Err(ENOENT)
    }

    /// 关闭 FD
    pub fn close(&mut self, fd: i32) -> i64 {
        if fd <= 2 {
            return 0;
        }
        if self.net.close_fd(fd) || self.fds.remove(&fd).is_some() {
            0
        } else {
            EBADF
        }
    }

    /// 枚举指定虚拟目录的直接子项 `(name, d_type)`（`4 = DT_DIR`, `8 = DT_REG`）
    pub fn list_dir(&self, raw_path: &str) -> Option<Vec<(String, u8)>> {
        let dir = self.normalize_path(raw_path);
        let prefix = if dir == "/" {
            "/".to_string()
        } else {
            format!("{dir}/")
        };

        let mut map: BTreeMap<String, u8> = BTreeMap::new();
        let mut exists = dir == "/" || self.overlay_dirs.contains(&dir);

        // 内置常见 Android/Linux 虚拟路径目录树
        const BUILTIN_FILES: &[&str] = &[
            "/proc/self/maps",
            "/proc/self/status",
            "/proc/self/cmdline",
            "/proc/self/exe",
            "/proc/cpuinfo",
            "/proc/meminfo",
            "/proc/version",
            "/proc/net/route",
            "/proc/net/if_inet6",
            "/proc/net/arp",
            "/sys/devices/system/cpu/online",
            "/sys/devices/system/cpu/possible",
            "/sys/class/net/lo/address",
            "/sys/class/net/wlan0/address",
            "/sys/class/net/wlan0/operstate",
            "/dev/urandom",
            "/dev/random",
            "/dev/null",
        ];
        let mut add_path = |p: &str, is_dir: bool| {
            if p == dir && is_dir {
                exists = true;
                return;
            }
            if let Some(rest) = p.strip_prefix(&prefix) {
                if rest.is_empty() {
                    return;
                }
                exists = true;
                if let Some((child, _)) = rest.split_once('/') {
                    map.insert(child.to_string(), 4); // DT_DIR
                } else {
                    map.entry(rest.to_string())
                        .or_insert(if is_dir { 4 } else { 8 });
                }
            }
        };

        for &bp in BUILTIN_FILES {
            add_path(bp, false);
        }
        for d in &self.overlay_dirs {
            add_path(d, true);
        }
        for f in self.overlay_files.keys() {
            add_path(f, false);
        }
        // `/proc/self/fd` 与 `/proc/self/task` 动态合成当前进程 FD（含虚拟网络/管道/epoll FD）与主线程目录
        if dir == "/proc/self/fd" {
            exists = true;
            for &fd in self.fds.keys() {
                map.insert(fd.to_string(), 10); // DT_LNK
            }
            for fd in self.net.active_fds() {
                map.insert(fd.to_string(), 10); // DT_LNK
            }
        } else if dir == "/proc/self/task" {
            exists = true;
            map.insert(self.pid.to_string(), 4); // DT_DIR
            if self.tid != self.pid {
                map.insert(self.tid.to_string(), 4);
            }
        } else if dir == format!("/proc/self/task/{}", self.pid)
            || dir == format!("/proc/self/task/{}", self.tid)
        {
            exists = true;
            map.insert("comm".to_string(), 8); // DT_REG
            map.insert("status".to_string(), 8); // DT_REG
        } else if dir == "/proc/self" {
            exists = true;
            map.insert("fd".to_string(), 4);
            map.insert("task".to_string(), 4);
            map.insert("comm".to_string(), 8);
        }

        // 只读宿主机挂载目录（离线回放时仅从 replay_host_files 枚举，不访问宿主机磁盘）
        if self.is_tt_replaying() {
            for k in self.replay_host_files.keys() {
                if let Some(rest) = k.strip_prefix(&prefix) {
                    if !rest.is_empty() {
                        exists = true;
                        if let Some((child, _)) = rest.split_once('/') {
                            map.entry(child.to_string()).or_insert(4);
                        } else {
                            map.entry(rest.to_string()).or_insert(8);
                        }
                    }
                }
            }
        } else {
            for (mount_prefix, host_root) in &self.sysroot_mounts {
                let norm_mount = mount_prefix.trim_end_matches('/');
                if dir == norm_mount || dir.starts_with(&format!("{norm_mount}/")) {
                    let rel = dir
                        .strip_prefix(norm_mount)
                        .unwrap_or("")
                        .trim_start_matches('/');
                    let host_dir = if rel.is_empty() {
                        host_root.clone()
                    } else {
                        host_root.join(rel)
                    };
                    if host_dir.is_dir() {
                        exists = true;
                        if let Ok(rd) = fs::read_dir(&host_dir) {
                            for ent in rd.flatten() {
                                if let Some(name) = ent.file_name().to_str() {
                                    let dtype = if ent.path().is_dir() { 4 } else { 8 };
                                    map.entry(name.to_string()).or_insert(dtype);
                                }
                            }
                        }
                    }
                } else if let Some(rest) = norm_mount.strip_prefix(&prefix) {
                    if !rest.is_empty() {
                        exists = true;
                        let child = rest.split('/').next().unwrap_or(rest);
                        map.insert(child.to_string(), 4);
                    }
                }
            }
        }

        if !exists {
            return None;
        }
        let mut out = Vec::with_capacity(map.len() + 2);
        out.push((".".to_string(), 4));
        out.push(("..".to_string(), 4));
        for (name, dtype) in map {
            out.push((name, dtype));
        }
        Some(out)
    }

    /// 供 `SYS_GETDENTS64` 批量序列化目录项到 Linux `linux_dirent64` 缓冲区
    pub fn read_getdents64(&mut self, fd: i32, max_bytes: usize) -> Result<Vec<u8>, i64> {
        let OpenFile {
            kind: OpenFileKind::Directory { entries, cursor },
            ..
        } = self.fds.get_mut(&fd).ok_or(EBADF)?
        else {
            return Err(EINVAL);
        };
        let mut out = Vec::new();
        while *cursor < entries.len() {
            let (ref name, d_type) = entries[*cursor];
            let name_bytes = name.as_bytes();
            let raw_len = 19 + name_bytes.len() + 1; // u64 ino + i64 off + u16 reclen + u8 type + name + NUL
            let reclen = (raw_len + 7) & !7;
            if out.len() + reclen > max_bytes {
                if out.is_empty() {
                    return Err(EINVAL);
                }
                break;
            }
            let ino = (*cursor as u64) + 1;
            let next_off = (*cursor as i64) + 1;
            out.extend_from_slice(&ino.to_le_bytes());
            out.extend_from_slice(&next_off.to_le_bytes());
            out.extend_from_slice(&(reclen as u16).to_le_bytes());
            out.push(d_type);
            out.extend_from_slice(name_bytes);
            out.push(0);
            let pad = reclen - raw_len;
            out.resize(out.len() + pad, 0);
            *cursor += 1;
        }
        Ok(out)
    }

    /// 按指定偏移读取文件（不改变当前游标，供 `SYS_PREAD64`）
    pub fn pread(&self, fd: i32, offset: usize, count: usize) -> Result<Vec<u8>, i64> {
        let file = self.fds.get(&fd).ok_or(EBADF)?;
        let data: &[u8] = match &file.kind {
            OpenFileKind::Buffer { data, .. } => data.as_slice(),
            OpenFileKind::Overlay { .. } => self
                .overlay_files
                .get(&file.path)
                .map(Vec::as_slice)
                .ok_or(EBADF)?,
            _ => return Err(EBADF),
        };
        if offset >= data.len() {
            return Ok(Vec::new());
        }
        let avail = (data.len() - offset).min(count);
        Ok(data[offset..offset + avail].to_vec())
    }

    /// 查询 FD 关联路径（调试日志与 `mmap` 写回用）
    pub fn fd_path(&self, fd: i32) -> Option<&str> {
        self.fds.get(&fd).map(|f| f.path.as_str())
    }
}
