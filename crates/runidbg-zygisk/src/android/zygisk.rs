//! Zygisk API v4 C ABI 入口与 Root Companion 安全 IPC 守护服务
#![cfg_attr(feature = "agent", allow(dead_code))]
//!
//! 安全与稳定性设计：
//! 1. **严格 Zygisk API v4 ABI**：`AppSpecializeArgs` 精确 17 字段（136B），`register_module` 接收可变指针并校验返回值；
//!    `is_child_zygote != 0` 与 `system_server` 立即 `setOption(DLCLOSE_MODULE_LIBRARY)` 卸载；
//! 2. **防 `SIGPIPE` + 防未授权写 + 防符号链接提权**：
//!    - Linux/Android 使用 `send(..., MSG_NOSIGNAL)` 彻底杜绝断连 `SIGPIPE` 杀进程；
//!    - Companion 会话维护 `authorized: bool`，仅在 `CMD_GET_CONFIG` 命中 `package_name` 后才允许 `CMD_WRITE_RTRACE`；
//!    - 流式 64 KiB 分块落盘（零 64 MiB 守护进程堆峰值），校验输出目录非符号链接、`O_NOFOLLOW | O_CREAT | O_EXCL`
//!      + 唯一临时名 `.{name}.{pid}.{seq}.tmp` + fd 级 `fchmod`/`fchown`；
//! 3. **零 `OnceLock` 跨复入污染与全回调 `catch_unwind`**：每次 `zygisk_module_entry` 独立分配状态并经 `ModuleAbi.impl_` 传递，
//!    所有 `extern "C"` 回调统一包裹 `catch_unwind` 杜绝跨 FFI unwind 崩溃。

use std::ffi::{c_char, c_int, c_long, c_void, CString};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::android::{log_error, log_info, log_warn};
use crate::config::HybridConfig;
use crate::hybrid::TraceOutputEvent;

/// Zygisk API 版本号（Magisk 26+ / ZygiskNext / ReZygisk 通用 v4 ABI）
pub const ZYGISK_API_VERSION: c_long = 4;
/// 配置文件默认路径（仅 Root Companion 可读，应用沙盒不可见）
pub const DEFAULT_CONFIG_PATH: &str = "/data/adb/runidbg/config.json";
/// 默认录制开关控制文件路径（Root 侧可 `echo start/stop/reset > /data/adb/runidbg/control` 动态控制）
pub const DEFAULT_CONTROL_PATH: &str = "/data/adb/runidbg/control";
/// 默认 `.rtrace` 输出目录（由 Root Companion 写入）
pub const DEFAULT_OUTPUT_DIR: &str = "/data/local/tmp/runidbg";
/// Companion IPC 协议命令码
pub const CMD_GET_CONFIG: u8 = 1;
pub const CMD_WRITE_RTRACE: u8 = 2;
pub const CMD_POLL_CONTROL: u8 = 3;
/// 控制文件单次 IPC 返回最大字节数（需与 `hybrid::MAX_CONTROL_FILE_BYTES` 保持一致）
const MAX_IPC_CONTROL_BYTES: usize = 256;
/// 单份 `.rtrace` IPC 传输上限（64 MiB）
const MAX_IPC_RTRACE_BYTES: usize = 64 * 1024 * 1024;
/// `config.json` 最大允许体积（256 KiB）
const MAX_CONFIG_BYTES: usize = 256 * 1024;
/// 流式落盘分块大小（64 KiB）
const STREAM_CHUNK_BYTES: usize = 64 * 1024;
/// Android `shell` 用户 UID/GID（用于 `/data/local/tmp/runidbg` 使 `adb pull`/`adb shell rm` 均畅通）
#[cfg(target_os = "android")]
const ANDROID_SHELL_UID: libc::uid_t = 2000;

static TMP_FILE_SEQ: AtomicU64 = AtomicU64::new(1);

/// `Api::setOption` 选项常量（对应 `zygisk.hpp` `enum Option`）
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZygiskOption {
    ForceDenylistUnmount = 0,
    DlcloseModuleLibrary = 1,
}

/// Zygisk API v4 `struct module_abi`
#[repr(C)]
pub struct ModuleAbi {
    pub api_version: c_long,
    pub impl_: *mut c_void,
    pub pre_app_specialize: Option<unsafe extern "C" fn(*mut c_void, *mut AppSpecializeArgs)>,
    pub post_app_specialize: Option<unsafe extern "C" fn(*mut c_void, *const AppSpecializeArgs)>,
    pub pre_server_specialize: Option<unsafe extern "C" fn(*mut c_void, *mut ServerSpecializeArgs)>,
    pub post_server_specialize:
        Option<unsafe extern "C" fn(*mut c_void, *const ServerSpecializeArgs)>,
}

/// Zygisk API v4 `struct api_table`（精确匹配 `zygisk.hpp` v4）
#[repr(C)]
pub struct ApiTable {
    pub impl_: *mut c_void,
    pub register_module: Option<unsafe extern "C" fn(*mut ApiTable, *mut ModuleAbi) -> bool>,
    pub hook_jni_native_methods:
        Option<unsafe extern "C" fn(*mut c_void, *const c_char, *mut c_void, c_int)>,
    pub plt_hook_register: Option<
        unsafe extern "C" fn(libc::dev_t, libc::ino_t, *const c_char, *mut c_void, *mut *mut c_void),
    >,
    pub exempt_fd: Option<unsafe extern "C" fn(c_int) -> bool>,
    pub plt_hook_commit: Option<unsafe extern "C" fn() -> bool>,
    pub connect_companion: Option<unsafe extern "C" fn(*mut c_void) -> c_int>,
    pub set_option: Option<unsafe extern "C" fn(*mut c_void, c_int)>,
    pub get_module_dir: Option<unsafe extern "C" fn(*mut c_void) -> c_int>,
    pub get_flags: Option<unsafe extern "C" fn(*mut c_void) -> u32>,
}

/// Zygisk API v4 `struct AppSpecializeArgs`（精确 17 字段 = 136 字节，不含 v5 才引入的字段）
#[repr(C)]
pub struct AppSpecializeArgs {
    pub uid: *mut i32,
    pub gid: *mut i32,
    pub gids: *mut *mut c_void,
    pub runtime_flags: *mut i32,
    pub rlimits: *mut *mut c_void,
    pub mount_external: *mut i32,
    pub se_info: *mut *mut c_void,
    pub nice_name: *mut *mut c_void,
    pub instruction_set: *mut *mut c_void,
    pub app_data_dir: *mut *mut c_void,
    // Optional v1..v4 fields
    pub fds_to_ignore: *const *mut c_void,
    pub is_child_zygote: *const u8,
    pub is_top_app: *const u8,
    pub pkg_data_info_list: *const *mut c_void,
    pub whitelisted_data_info_list: *const *mut c_void,
    pub mount_data_dirs: *const u8,
    pub mount_storage_dirs: *const u8,
}

const _: () = assert!(std::mem::size_of::<AppSpecializeArgs>() == 17 * std::mem::size_of::<usize>());

/// Zygisk API v4 `struct ServerSpecializeArgs`
#[repr(C)]
pub struct ServerSpecializeArgs {
    pub uid: *mut i32,
    pub gid: *mut i32,
    pub gids: *mut *mut c_void,
    pub runtime_flags: *mut i32,
    pub permitted_capabilities: *mut i64,
    pub effective_capabilities: *mut i64,
}

// ============================================================================
// Companion IPC 帧协议（防 SIGPIPE、防路径穿越、流式 64 KiB 落盘）
// ============================================================================

fn read_exact_fd(fd: c_int, buf: &mut [u8]) -> io::Result<()> {
    let mut off = 0usize;
    while off < buf.len() {
        // SAFETY: 有效 fd 与切片范围
        let n = unsafe {
            libc::read(
                fd,
                buf.as_mut_ptr().add(off) as *mut c_void,
                buf.len() - off,
            )
        };
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "companion socket closed",
            ));
        }
        off += n as usize;
    }
    Ok(())
}

fn write_all_fd(fd: c_int, buf: &[u8]) -> io::Result<()> {
    let mut off = 0usize;
    while off < buf.len() {
        // SAFETY: Linux/Android 使用 send(..., MSG_NOSIGNAL) 杜绝断连 SIGPIPE 杀死应用或 zygiskd
        #[cfg(any(target_os = "android", target_os = "linux"))]
        let n = unsafe {
            libc::send(
                fd,
                buf.as_ptr().add(off) as *const c_void,
                buf.len() - off,
                libc::MSG_NOSIGNAL,
            )
        };
        #[cfg(not(any(target_os = "android", target_os = "linux")))]
        let n = unsafe {
            libc::write(
                fd,
                buf.as_ptr().add(off) as *const c_void,
                buf.len() - off,
            )
        };
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "companion socket write zero",
            ));
        }
        off += n as usize;
    }
    Ok(())
}

/// 清洗文件名：仅保留安全 ASCII 字符，消除 `..` 与首尾点/下划线，彻底杜绝路径穿越与空字节注入
pub fn sanitize_filename(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(128));
    for ch in raw.chars() {
        if out.len() >= 120 {
            break;
        }
        if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.') {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    let mut collapsed = out;
    while collapsed.contains("..") {
        collapsed = collapsed.replace("..", "_");
    }
    while collapsed.contains("__") {
        collapsed = collapsed.replace("__", "_");
    }
    let cleaned = collapsed.trim_matches(|c| c == '.' || c == '_').to_string();
    if cleaned.is_empty() {
        "trace.rtrace".to_string()
    } else if cleaned.ends_with(".rtrace") {
        cleaned
    } else {
        format!("{cleaned}.rtrace")
    }
}

/// 构造防截断 Trace 文件名：先分别裁剪 `proc_name` 与 `hook_name`，保证 `_hit{}_tid{}.rtrace` 永不被截断
pub fn build_trace_filename(proc_name: &str, hook_name: &str, hit_index: u64, tid: u64) -> String {
    let clean_part = |s: &str, max_len: usize| -> String {
        let mut out = String::with_capacity(max_len);
        for ch in s.chars() {
            if out.len() >= max_len {
                break;
            }
            if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.') {
                out.push(ch);
            } else {
                out.push('_');
            }
        }
        out.trim_matches(|c| c == '.' || c == '_').to_string()
    };
    let p = clean_part(proc_name, 36);
    let h = clean_part(hook_name, 48);
    let p = if p.is_empty() { "app" } else { p.as_str() };
    let h = if h.is_empty() { "hook" } else { h.as_str() };
    sanitize_filename(&format!("{p}_{h}_hit{hit_index}_tid{tid}.rtrace"))
}

/// 校验 Companion 允许写入的输出目录（必须为绝对路径、无 `..`，且在允许根目录下；严格按路径组件前缀匹配）
fn resolve_safe_output_dir(configured: &str, default_dir: &Path) -> PathBuf {
    let trimmed = configured.trim();
    if trimmed.is_empty() {
        return default_dir.to_path_buf();
    }
    let cand = Path::new(trimmed);
    if !cand.is_absolute()
        || cand
            .components()
            .any(|c| matches!(c, Component::ParentDir))
    {
        return default_dir.to_path_buf();
    }
    let allowed = cand.starts_with(Path::new("/data/local/tmp"))
        || cand.starts_with(Path::new("/data/adb/runidbg"))
        || (default_dir != Path::new("/") && cand.starts_with(default_dir));
    if allowed {
        cand.to_path_buf()
    } else {
        default_dir.to_path_buf()
    }
}

/// 校验 Companion 允许读取的控制文件路径（必须为绝对路径、无 `..`，且位于允许目录下；严格按路径组件前缀匹配）
fn resolve_safe_control_path(configured: &str, default_path: &Path) -> PathBuf {
    let trimmed = configured.trim();
    if trimmed.is_empty() {
        return default_path.to_path_buf();
    }
    let cand = Path::new(trimmed);
    if !cand.is_absolute()
        || cand
            .components()
            .any(|c| matches!(c, Component::ParentDir))
    {
        return default_path.to_path_buf();
    }
    let default_parent = default_path.parent().filter(|p| *p != Path::new("/"));
    let allowed = cand.starts_with(Path::new("/data/adb/runidbg"))
        || cand.starts_with(Path::new("/data/local/tmp"))
        || default_parent.is_some_and(|p| cand.starts_with(p));
    if allowed {
        cand.to_path_buf()
    } else {
        default_path.to_path_buf()
    }
}

/// 客户端：向 Companion 查询录制控制文件状态（`Ok(Some((mtime_ns, text)))` 表示存在，`Ok(None)` 表示不存在）
pub fn ipc_client_poll_control(fd: c_int) -> io::Result<Option<(u64, String)>> {
    write_all_fd(fd, &[CMD_POLL_CONTROL])?;
    let mut status = [0u8; 1];
    read_exact_fd(fd, &mut status)?;
    if status[0] == 0 {
        return Ok(None);
    }
    if status[0] != 1 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid control poll status byte",
        ));
    }
    let mut stamp_buf = [0u8; 8];
    read_exact_fd(fd, &mut stamp_buf)?;
    let stamp = u64::from_le_bytes(stamp_buf);
    let mut len_buf = [0u8; 4];
    read_exact_fd(fd, &mut len_buf)?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len > MAX_IPC_CONTROL_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "control payload too large",
        ));
    }
    let mut text_buf = vec![0u8; len];
    if len > 0 {
        read_exact_fd(fd, &mut text_buf)?;
    }
    let text = String::from_utf8_lossy(&text_buf).into_owned();
    Ok(Some((stamp, text)))
}

/// 客户端：向 Companion 请求指定 `process_name` 的配置 JSON（返回 `Ok(Some(json_str))` 表示命中目标进程）
pub fn ipc_client_fetch_config(fd: c_int, process_name: &str) -> io::Result<Option<String>> {
    let name_bytes = process_name.as_bytes();
    let name_len = (name_bytes.len().min(1024)) as u32;
    write_all_fd(fd, &[CMD_GET_CONFIG])?;
    write_all_fd(fd, &name_len.to_le_bytes())?;
    write_all_fd(fd, &name_bytes[..name_len as usize])?;

    let mut status = [0u8; 1];
    read_exact_fd(fd, &mut status)?;
    if status[0] == 0 {
        return Ok(None);
    }
    if status[0] != 1 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid fetch_config status byte",
        ));
    }
    let mut len_buf = [0u8; 4];
    read_exact_fd(fd, &mut len_buf)?;
    let cfg_len = u32::from_le_bytes(len_buf) as usize;
    if cfg_len == 0 || cfg_len > MAX_CONFIG_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid config payload length",
        ));
    }
    let mut cfg_bytes = vec![0u8; cfg_len];
    read_exact_fd(fd, &mut cfg_bytes)?;
    String::from_utf8(cfg_bytes)
        .map(Some)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

/// 客户端：通过常驻 Companion 套接字将 `.rtrace` 字节流交由 Root 侧落盘
pub fn ipc_client_write_rtrace(fd: c_int, filename: &str, data: &[u8]) -> io::Result<bool> {
    if data.is_empty() || data.len() > MAX_IPC_RTRACE_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid rtrace payload length",
        ));
    }
    let clean_name = sanitize_filename(filename);
    let nb = clean_name.as_bytes();
    write_all_fd(fd, &[CMD_WRITE_RTRACE])?;
    write_all_fd(fd, &(nb.len() as u32).to_le_bytes())?;
    write_all_fd(fd, nb)?;
    write_all_fd(fd, &(data.len() as u32).to_le_bytes())?;
    write_all_fd(fd, data)?;

    let mut ack = [0u8; 1];
    read_exact_fd(fd, &mut ack)?;
    Ok(ack[0] == 1)
}

/// Root 侧 Companion 单个连接处理循环：
/// - 必须先通过 `CMD_GET_CONFIG` 匹配目标包名获得 `authorized = true` 才允许 `CMD_WRITE_RTRACE`；
/// - `CMD_WRITE_RTRACE` 以 64 KiB 分块流式落盘（零大堆分配）且全程防御符号链接提权。
pub fn run_companion_session(fd: c_int, config_path: &Path, default_output_dir: &Path) {
    let mut out_dir_buf = default_output_dir.to_path_buf();
    let default_control_path = config_path
        .parent()
        .map(|p| p.join("control"))
        .unwrap_or_else(|| PathBuf::from(DEFAULT_CONTROL_PATH));
    let mut control_path_buf = default_control_path.clone();
    let mut authorized = false;

    loop {
        let mut cmd = [0u8; 1];
        if read_exact_fd(fd, &mut cmd).is_err() {
            break;
        }
        match cmd[0] {
            CMD_GET_CONFIG => {
                let mut nlen_buf = [0u8; 4];
                if read_exact_fd(fd, &mut nlen_buf).is_err() {
                    break;
                }
                let nlen = u32::from_le_bytes(nlen_buf) as usize;
                if nlen == 0 || nlen > 4096 {
                    let _ = write_all_fd(fd, &[0u8]);
                    break;
                }
                let mut nbuf = vec![0u8; nlen];
                if read_exact_fd(fd, &mut nbuf).is_err() {
                    break;
                }
                let proc_name = String::from_utf8_lossy(&nbuf);

                let matched_json = std::fs::read_to_string(config_path)
                    .ok()
                    .filter(|raw| raw.len() <= MAX_CONFIG_BYTES)
                    .and_then(|raw| {
                        let cfg = HybridConfig::from_json_str(&raw).ok()?;
                        // 安全防护：package_name 为空时不向任何进程注入
                        if cfg.package_name.is_empty() {
                            return None;
                        }
                        let matched = proc_name == cfg.package_name
                            || proc_name.starts_with(&format!("{}:", cfg.package_name));
                        if matched {
                            out_dir_buf =
                                resolve_safe_output_dir(&cfg.output_dir, default_output_dir);
                            control_path_buf = resolve_safe_control_path(
                                &cfg.control_file,
                                &default_control_path,
                            );
                            Some(raw)
                        } else {
                            None
                        }
                    });

                match matched_json {
                    Some(raw) => {
                        authorized = true;
                        let bytes = raw.as_bytes();
                        if write_all_fd(fd, &[1u8]).is_err()
                            || write_all_fd(fd, &(bytes.len() as u32).to_le_bytes()).is_err()
                            || write_all_fd(fd, bytes).is_err()
                        {
                            break;
                        }
                    }
                    None => {
                        let _ = write_all_fd(fd, &[0u8]);
                        break;
                    }
                }
            }
            CMD_WRITE_RTRACE => {
                if !authorized {
                    let _ = write_all_fd(fd, &[0u8]);
                    break;
                }
                let mut fn_len_buf = [0u8; 4];
                if read_exact_fd(fd, &mut fn_len_buf).is_err() {
                    break;
                }
                let fn_len = u32::from_le_bytes(fn_len_buf) as usize;
                if fn_len == 0 || fn_len > 512 {
                    let _ = write_all_fd(fd, &[0u8]);
                    break;
                }
                let mut fn_buf = vec![0u8; fn_len];
                if read_exact_fd(fd, &mut fn_buf).is_err() {
                    break;
                }
                let mut data_len_buf = [0u8; 4];
                if read_exact_fd(fd, &mut data_len_buf).is_err() {
                    break;
                }
                let data_len = u32::from_le_bytes(data_len_buf) as usize;
                if data_len == 0 || data_len > MAX_IPC_RTRACE_BYTES {
                    let _ = write_all_fd(fd, &[0u8]);
                    break;
                }

                let raw_name = String::from_utf8_lossy(&fn_buf);
                let safe_name = sanitize_filename(&raw_name);
                let chown_shell = out_dir_buf.starts_with("/data/local/tmp");
                let ok = stream_fd_to_file_atomically(
                    fd,
                    data_len,
                    &out_dir_buf,
                    &safe_name,
                    0o755,
                    0o644,
                    chown_shell,
                );
                if write_all_fd(fd, &[u8::from(ok)]).is_err() {
                    break;
                }
                if !ok {
                    // 流式读取可能已失步，主动断开防协议错位
                    break;
                }
            }
            CMD_POLL_CONTROL => {
                if !authorized {
                    let _ = write_all_fd(fd, &[0u8]);
                    break;
                }
                match read_control_file_nofollow(&control_path_buf) {
                    Some((stamp, text)) => {
                        let bytes = text.as_bytes();
                        let len = bytes.len().min(MAX_IPC_CONTROL_BYTES);
                        if write_all_fd(fd, &[1u8]).is_err()
                            || write_all_fd(fd, &stamp.to_le_bytes()).is_err()
                            || write_all_fd(fd, &(len as u32).to_le_bytes()).is_err()
                            || (len > 0 && write_all_fd(fd, &bytes[..len]).is_err())
                        {
                            break;
                        }
                    }
                    None => {
                        if write_all_fd(fd, &[0u8]).is_err() {
                            break;
                        }
                    }
                }
            }
            _ => break,
        }
    }
}

/// RAII 目录 FD 守卫（自动 close）
struct OwnedDirFd(c_int);

impl Drop for OwnedDirFd {
    fn drop(&mut self) {
        if self.0 >= 0 {
            // SAFETY: 持有该目录 fd 的唯一所有权
            unsafe {
                libc::close(self.0);
            }
        }
    }
}

/// 逐级 `openat(..., O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)` 打开或创建真实目录，彻底杜绝中间目录符号链接 TOCTOU 提权
fn open_real_directory_fd(
    dir: &Path,
    create: bool,
    dir_mode: u32,
    _chown_shell: bool,
) -> io::Result<OwnedDirFd> {
    if !dir.is_absolute() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "directory path must be absolute",
        ));
    }

    #[cfg(any(target_os = "android", target_os = "linux"))]
    let dir_fd = {
        // Android `/data` 与 `/data/user/0` 为 `0711`（仅执行遍历权限、无读权限），必须用 `O_PATH` 逐级安全遍历，
        // 同时配合 `O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC` 杜绝任何中间目录符号链接 TOCTOU！
        let root_fd = unsafe {
            libc::open(
                c"/".as_ptr(),
                libc::O_PATH | libc::O_DIRECTORY | libc::O_CLOEXEC,
            )
        };
        if root_fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let mut cur = OwnedDirFd(root_fd);
        let mut created_leaf = false;
        let comps: Vec<&std::ffi::OsStr> = dir
            .components()
            .filter_map(|c| match c {
                Component::Normal(seg) => Some(seg),
                _ => None,
            })
            .collect();
        for (idx, seg) in comps.iter().enumerate() {
            let is_leaf = idx + 1 == comps.len();
            let cseg = CString::new(seg.as_encoded_bytes())
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "nul in path"))?;
            // 仅在需要 fchmod/fchown 的叶目录上尝试 O_RDONLY（失败回退 O_PATH），中间目录全程使用 O_PATH
            let open_flags = if is_leaf && create {
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC
            } else {
                libc::O_PATH | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC
            };
            let mut next = unsafe { libc::openat(cur.0, cseg.as_ptr(), open_flags) };
            if next < 0 && create {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::NotFound {
                    let mk =
                        unsafe { libc::mkdirat(cur.0, cseg.as_ptr(), dir_mode as libc::mode_t) };
                    if mk != 0 {
                        let merr = io::Error::last_os_error();
                        if merr.kind() != io::ErrorKind::AlreadyExists {
                            return Err(merr);
                        }
                    } else if is_leaf {
                        created_leaf = true;
                    }
                    next = unsafe { libc::openat(cur.0, cseg.as_ptr(), open_flags) };
                } else if is_leaf && err.kind() == io::ErrorKind::PermissionDenied {
                    next = unsafe {
                        libc::openat(
                            cur.0,
                            cseg.as_ptr(),
                            libc::O_PATH | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                        )
                    };
                } else {
                    return Err(err);
                }
            }
            if next < 0 {
                return Err(io::Error::last_os_error());
            }
            cur = OwnedDirFd(next);
        }
        if create {
            // SAFETY: 对已校验非符号链接的叶目录 fd 直接 fchmod/fchown（若为 O_PATH 则内核安全返回 EBADF 并忽略）
            unsafe {
                if created_leaf {
                    let _ = libc::fchmod(cur.0, dir_mode as libc::mode_t);
                }
                #[cfg(target_os = "android")]
                if _chown_shell {
                    let _ = libc::fchown(cur.0, ANDROID_SHELL_UID, ANDROID_SHELL_UID);
                }
            }
        }
        cur
    };

    #[cfg(not(any(target_os = "android", target_os = "linux")))]
    let dir_fd = {
        if create {
            match std::fs::symlink_metadata(dir) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() || !meta.is_dir() {
                        return Err(io::Error::new(
                            io::ErrorKind::PermissionDenied,
                            "output dir is a symlink or non-directory",
                        ));
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => {
                    std::fs::create_dir_all(dir)?;
                }
                Err(e) => return Err(e),
            }
        }
        let cdir = CString::new(dir.as_os_str().as_encoded_bytes())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "nul in dir path"))?;
        let fd = unsafe {
            libc::open(
                cdir.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        if create {
            unsafe {
                libc::fchmod(fd, dir_mode as libc::mode_t);
            }
        }
        OwnedDirFd(fd)
    };

    Ok(dir_fd)
}

/// Companion 侧安全读取控制文件（逐级 `O_DIRECTORY | O_NOFOLLOW` + `O_NONBLOCK | O_CLOEXEC` + 普通文件检查 + 256B 上限）
fn read_control_file_nofollow(path: &Path) -> Option<(u64, String)> {
    use std::os::unix::io::FromRawFd;
    use std::time::UNIX_EPOCH;

    let parent = path.parent()?;
    let leaf = path.file_name()?;
    let dir_fd = open_real_directory_fd(parent, false, 0, false).ok()?;
    let cleaf = CString::new(leaf.as_encoded_bytes()).ok()?;
    // SAFETY: dir_fd 为已验证无符号链接目录，O_NONBLOCK 杜绝 FIFO 阻塞 Root Companion
    let raw_fd = unsafe {
        libc::openat(
            dir_fd.0,
            cleaf.as_ptr(),
            libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
        )
    };
    if raw_fd < 0 {
        return None;
    }
    let mut file = unsafe { std::fs::File::from_raw_fd(raw_fd) };
    let meta = file.metadata().ok()?;
    if !meta.is_file() {
        return None;
    }
    let stamp = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let mut buf = [0u8; MAX_IPC_CONTROL_BYTES];
    let n = file.read(&mut buf).ok()?;
    Some((stamp, String::from_utf8_lossy(&buf[..n]).into_owned()))
}

/// 在已验证 `dir_fd` 内以 `openat(O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC)` 原子新建临时文件
fn create_unique_tmp_file_in_dir(
    dir_fd: c_int,
    safe_filename: &str,
    file_mode: u32,
    _chown_shell: bool,
) -> io::Result<(std::fs::File, CString)> {
    use std::os::unix::io::{AsRawFd, FromRawFd};

    let pid = std::process::id();
    let seq = TMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(".{safe_filename}.{pid}.{seq}.tmp");
    let ctmp = CString::new(tmp_name.as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "nul in tmp name"))?;

    // SAFETY: dir_fd 已验证为真实目录，O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC 杜绝符号链接和竞争
    let raw_fd = unsafe {
        libc::openat(
            dir_fd,
            ctmp.as_ptr(),
            libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            file_mode as libc::c_uint,
        )
    };
    if raw_fd < 0 {
        return Err(io::Error::last_os_error());
    }
    let file = unsafe { std::fs::File::from_raw_fd(raw_fd) };

    // SAFETY: 对已打开的 fd 直接 fchmod/fchown，完全不受路径竞争与符号链接影响
    unsafe {
        libc::fchmod(file.as_raw_fd(), file_mode as libc::mode_t);
        #[cfg(target_os = "android")]
        if _chown_shell {
            libc::fchown(file.as_raw_fd(), ANDROID_SHELL_UID, ANDROID_SHELL_UID);
        }
    }

    Ok((file, ctmp))
}

/// 流式从 socket 读取 `total_len` 字节并在 `dir_fd` 内原子落盘（`openat` + `renameat`，零中间符号链接 TOCTOU）
fn stream_fd_to_file_atomically(
    src_fd: c_int,
    total_len: usize,
    dir: &Path,
    safe_filename: &str,
    dir_mode: u32,
    file_mode: u32,
    chown_shell: bool,
) -> bool {
    let Ok(dir_fd) = open_real_directory_fd(dir, true, dir_mode, chown_shell) else {
        return false;
    };
    let Ok(cfinal) = CString::new(safe_filename.as_bytes()) else {
        return false;
    };
    let Ok((mut file, ctmp)) =
        create_unique_tmp_file_in_dir(dir_fd.0, safe_filename, file_mode, chown_shell)
    else {
        return false;
    };

    let mut buf = vec![0u8; STREAM_CHUNK_BYTES];
    let mut rem = total_len;
    while rem > 0 {
        let want = rem.min(buf.len());
        if read_exact_fd(src_fd, &mut buf[..want]).is_err()
            || file.write_all(&buf[..want]).is_err()
        {
            drop(file);
            unsafe {
                libc::unlinkat(dir_fd.0, ctmp.as_ptr(), 0);
            }
            return false;
        }
        rem -= want;
    }
    if file.flush().is_err() {
        drop(file);
        unsafe {
            libc::unlinkat(dir_fd.0, ctmp.as_ptr(), 0);
        }
        return false;
    }
    drop(file);

    // SAFETY: 同一已校验 dir_fd 内原子 renameat，彻底消除路径级符号链接置换竞争
    if unsafe { libc::renameat(dir_fd.0, ctmp.as_ptr(), dir_fd.0, cfinal.as_ptr()) } != 0 {
        unsafe {
            libc::unlinkat(dir_fd.0, ctmp.as_ptr(), 0);
        }
        return false;
    }
    true
}

/// 打开应用沙盒自有的私有缓存目录 FD（专供 `untrusted_app` 进程内降级落盘）
///
/// Android 15 SELinux 策略对 `untrusted_app` 仅授予 `/`、`/data`、`/data/user` 的 `dir { search }` 权限，
/// 不允许哪怕带 `O_PATH` 的 `open("/")`；因此不能走 Root Companion 用的逐级 `open_real_directory_fd`，
/// 而是在校验目标路径非符号链接后直接 `open(dir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)`。
/// 随后仍在该 `dir_fd` 内通过 `openat(O_CREAT | O_EXCL | O_NOFOLLOW)` + `renameat` 原子落盘。
fn open_app_owned_directory_fd(dir: &Path, dir_mode: u32) -> io::Result<OwnedDirFd> {
    if !dir.is_absolute() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "directory path must be absolute",
        ));
    }
    let mut created = false;
    match std::fs::symlink_metadata(dir) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.is_dir() {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "fallback output dir is a symlink or non-directory",
                ));
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            std::fs::create_dir_all(dir)?;
            created = true;
        }
        Err(e) => return Err(e),
    }

    let cdir = CString::new(dir.as_os_str().as_encoded_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "nul in dir path"))?;
    // SAFETY: 直接打开叶目录本身，O_DIRECTORY | O_NOFOLLOW 拒绝叶目录为符号链接
    let fd = unsafe {
        libc::open(
            cdir.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    if created {
        // SAFETY: 对新建目录 fd 设置私有权限（失败不致命，继续落盘）
        unsafe {
            let _ = libc::fchmod(fd, dir_mode as libc::mode_t);
        }
    }
    Ok(OwnedDirFd(fd))
}

/// 内存切片直接原子落盘（用于 app 私有缓存降级路径，权限 `0700`/`0600`）
pub(crate) fn write_rtrace_atomically(
    dir: &Path,
    safe_filename: &str,
    payload: &[u8],
    dir_mode: u32,
    file_mode: u32,
) -> io::Result<()> {
    let dir_fd = open_app_owned_directory_fd(dir, dir_mode)?;
    let cfinal = CString::new(safe_filename.as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "nul in filename"))?;
    let (mut file, ctmp) =
        create_unique_tmp_file_in_dir(dir_fd.0, safe_filename, file_mode, false)?;
    if let Err(err) = file.write_all(payload).and_then(|_| file.flush()) {
        drop(file);
        unsafe {
            libc::unlinkat(dir_fd.0, ctmp.as_ptr(), 0);
        }
        return Err(err);
    }
    drop(file);
    if unsafe { libc::renameat(dir_fd.0, ctmp.as_ptr(), dir_fd.0, cfinal.as_ptr()) } != 0 {
        let err = io::Error::last_os_error();
        unsafe {
            libc::unlinkat(dir_fd.0, ctmp.as_ptr(), 0);
        }
        return Err(err);
    }
    Ok(())
}

// ============================================================================
// Android Zygisk 运行时状态（按实例经 `ModuleAbi.impl_` 传递，零 `OnceLock` 复用污染）
// ============================================================================

struct ZygiskModuleState {
    api: *mut ApiTable,
    env: *mut c_void,
    active: AtomicBool,
    process_name: Mutex<String>,
    fallback_cache_dir: Mutex<Option<String>>,
    companion_fd: Arc<Mutex<Option<c_int>>>,
    /// `preAppSpecialize` 保存的 companion socket `(st_dev, st_ino)` 指纹，防止 `postAppSpecialize` 误认被复用为其他 socket 的同号 FD
    companion_fd_ident: Mutex<Option<(u64, u64)>>,
    pending_config: Mutex<Option<HybridConfig>>,
}

// SAFETY: 内部状态均由 Atomic / Mutex 同步
unsafe impl Send for ZygiskModuleState {}
unsafe impl Sync for ZygiskModuleState {}

/// 通过 JNI vtable 安全读取 Java `jstring`（校验 `ExceptionCheck(228)`，失败时清理 `ExceptionClear(17)`）
unsafe fn jstring_to_rust(env: *mut c_void, jstr: *mut c_void) -> Option<String> {
    if env.is_null() || jstr.is_null() {
        return None;
    }
    let vtable = *(env as *const *const *const c_void);
    if vtable.is_null() {
        return None;
    }
    let exc_check_ptr = *vtable.add(228);
    let exc_clear_ptr = *vtable.add(17);
    let get_utf_ptr = *vtable.add(169);
    let rel_utf_ptr = *vtable.add(170);
    if get_utf_ptr.is_null() || rel_utf_ptr.is_null() {
        return None;
    }
    if !exc_check_ptr.is_null() {
        type ExcCheckFn = unsafe extern "C" fn(*mut c_void) -> u8;
        let exc_check: ExcCheckFn = std::mem::transmute(exc_check_ptr);
        if exc_check(env) != 0 {
            return None;
        }
    }

    type GetUtfFn = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut u8) -> *const c_char;
    type RelUtfFn = unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_char);
    let get_utf: GetUtfFn = std::mem::transmute(get_utf_ptr);
    let rel_utf: RelUtfFn = std::mem::transmute(rel_utf_ptr);
    let cptr = get_utf(env, jstr, std::ptr::null_mut());
    if cptr.is_null() {
        if !exc_clear_ptr.is_null() {
            type ExcClearFn = unsafe extern "C" fn(*mut c_void);
            let exc_clear: ExcClearFn = std::mem::transmute(exc_clear_ptr);
            exc_clear(env);
        }
        return None;
    }
    let s = std::ffi::CStr::from_ptr(cptr)
        .to_string_lossy()
        .into_owned();
    rel_utf(env, jstr, cptr);
    Some(s)
}

/// 为客户端 Companion socket 强制设置 `FD_CLOEXEC` 与收发超时（防子进程继承权限 FD 及 Companion 阻塞导致 App ANR）
unsafe fn harden_companion_client_fd(cfd: c_int) {
    let _ = libc::fcntl(cfd, libc::F_SETFD, libc::FD_CLOEXEC);
    let tv = libc::timeval {
        tv_sec: 2,
        tv_usec: 0,
    };
    let _ = libc::setsockopt(
        cfd,
        libc::SOL_SOCKET,
        libc::SO_RCVTIMEO,
        &tv as *const libc::timeval as *const c_void,
        std::mem::size_of::<libc::timeval>() as libc::socklen_t,
    );
    let _ = libc::setsockopt(
        cfd,
        libc::SOL_SOCKET,
        libc::SO_SNDTIMEO,
        &tv as *const libc::timeval as *const c_void,
        std::mem::size_of::<libc::timeval>() as libc::socklen_t,
    );
}

#[inline]
unsafe fn request_dlclose(api: *mut ApiTable) {
    if !api.is_null() {
        if let Some(set_opt) = (*api).set_option {
            set_opt((*api).impl_, ZygiskOption::DlcloseModuleLibrary as c_int);
        }
    }
}

unsafe extern "C" fn on_pre_app_specialize(
    impl_ptr: *mut c_void,
    args: *mut AppSpecializeArgs,
) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if impl_ptr.is_null() {
            return;
        }
        let state = &*(impl_ptr as *const ZygiskModuleState);
        if state.api.is_null() || args.is_null() {
            request_dlclose(state.api);
            return;
        }

        // 严禁在 app_zygote / webview_zygote 中保持驻留与共享 companion_fd，立即卸载！
        let is_child_zygote_ptr = std::ptr::addr_of!((*args).is_child_zygote).read();
        if !is_child_zygote_ptr.is_null() && *is_child_zygote_ptr != 0 {
            request_dlclose(state.api);
            return;
        }

        let nice_name_ptr = std::ptr::addr_of!((*args).nice_name).read();
        let proc_name = if !nice_name_ptr.is_null() {
            jstring_to_rust(state.env, *nice_name_ptr).unwrap_or_default()
        } else {
            String::new()
        };
        if proc_name.is_empty() {
            request_dlclose(state.api);
            return;
        }

        let app_data_ptr = std::ptr::addr_of!((*args).app_data_dir).read();
        let app_data_dir = if !app_data_ptr.is_null() {
            jstring_to_rust(state.env, *app_data_ptr)
        } else {
            None
        };

        let api = &*state.api;
        let cfd = match api.connect_companion {
            Some(f) => f(api.impl_),
            None => -1,
        };
        if cfd < 0 {
            request_dlclose(state.api);
            return;
        }
        harden_companion_client_fd(cfd);

        let cfg_json = match ipc_client_fetch_config(cfd, &proc_name) {
            Ok(Some(json)) => json,
            _ => {
                libc::close(cfd);
                request_dlclose(state.api);
                return;
            }
        };

        let cfg = match HybridConfig::from_json_str(&cfg_json) {
            Ok(c) => c,
            Err(e) => {
                log_error(&format!("invalid config.json for `{proc_name}`: {e}"));
                libc::close(cfd);
                request_dlclose(state.api);
                return;
            }
        };

        let fds_to_ignore_ptr = std::ptr::addr_of!((*args).fds_to_ignore).read();
        // Android 12+ USAP (`nativeSpecializeAppProcess`) 无 `fds_to_ignore` 参数（指针本身为 NULL），
        // Zygote 在此路径下不执行 ForkCommon FileDescriptorTable 泄漏检查；APatch + Zygisk Next 在此路径下
        // `exempt_fd()` 会返回 false 且 `postAppSpecialize` 后关闭 zygiskd 控制通道。
        // 严格仅当 `fds_to_ignore_ptr.is_null()` 时视作 USAP，避免在普通 `forkAndSpecialize(fdsToIgnore == null)` 上误保留未豁免 FD！
        let is_usap = fds_to_ignore_ptr.is_null();
        let exempted = api.exempt_fd.is_some_and(|f| f(cfd));
        let keep_companion = exempted || is_usap;
        if keep_companion {
            let mut st: libc::stat = std::mem::zeroed();
            let ident = if libc::fstat(cfd, &mut st) == 0 {
                Some((st.st_dev as u64, st.st_ino as u64))
            } else {
                None
            };
            if let Ok(mut id_g) = state.companion_fd_ident.lock() {
                *id_g = ident;
            }
            if let Ok(mut g) = state.companion_fd.lock() {
                *g = Some(cfd);
            } else {
                libc::close(cfd);
            }
        } else {
            libc::close(cfd);
        }

        if let Ok(mut g) = state.process_name.lock() {
            *g = proc_name.clone();
        }
        if let Ok(mut g) = state.fallback_cache_dir.lock() {
            *g = app_data_dir.map(|d| format!("{d}/cache/runidbg"));
        }
        if let Ok(mut g) = state.pending_config.lock() {
            *g = Some(cfg);
        }
        state.active.store(true, Ordering::Release);
        log_info(&format!(
            "activated runidbg-zygisk for process `{proc_name}` (companion_exempt={exempted}, usap={is_usap}, kept={keep_companion})"
        ));
    }));
}

unsafe extern "C" fn on_post_app_specialize(
    impl_ptr: *mut c_void,
    _args: *const AppSpecializeArgs,
) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if impl_ptr.is_null() {
            return;
        }
        let state = &*(impl_ptr as *const ZygiskModuleState);
        if !state.active.load(Ordering::Acquire) {
            return;
        }
        let cfg = state
            .pending_config
            .lock()
            .ok()
            .and_then(|mut g| g.take())
            .unwrap_or_default();

        let proc_name = state
            .process_name
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|_| "app".to_string());
        let fallback_dir = state
            .fallback_cache_dir
            .lock()
            .ok()
            .and_then(|g| g.clone());
        let companion_fd_arc = Arc::clone(&state.companion_fd);

        // 若 preAppSpecialize 已保留 cfd（exemptFd 或 USAP 透传），先做严格 `(st_dev, st_ino)` + socket 类型 + poll 探活校验，
        // 防止 SpecializeCommon 期间 DetachSocket(`/dev/null`) 或 FD 号被 ART/JDWP/logd 复用导致协议污染及 `fdsan` SIGABRT。
        let expected_ident = state
            .companion_fd_ident
            .lock()
            .ok()
            .and_then(|mut g| g.take());
        if let Ok(mut g) = companion_fd_arc.lock() {
            if let Some(cfd) = *g {
                let fd_open = libc::fcntl(cfd, libc::F_GETFD) >= 0;
                let mut is_same_stream_sock = false;
                if fd_open {
                    let mut st: libc::stat = std::mem::zeroed();
                    if libc::fstat(cfd, &mut st) == 0
                        && (st.st_mode & libc::S_IFMT) == libc::S_IFSOCK
                    {
                        let ident_ok = expected_ident.is_none_or(|(dev, ino)| {
                            (st.st_dev as u64) == dev && (st.st_ino as u64) == ino
                        });
                        if ident_ok {
                            let mut sock_type: c_int = 0;
                            let mut opt_len = std::mem::size_of::<c_int>() as libc::socklen_t;
                            if libc::getsockopt(
                                cfd,
                                libc::SOL_SOCKET,
                                libc::SO_TYPE,
                                &mut sock_type as *mut c_int as *mut c_void,
                                &mut opt_len,
                            ) == 0
                                && sock_type == libc::SOCK_STREAM
                            {
                                is_same_stream_sock = true;
                            }
                        }
                    }
                }
                let mut alive = false;
                if is_same_stream_sock {
                    let mut pfd = libc::pollfd {
                        fd: cfd,
                        events: 0,
                        revents: 0,
                    };
                    let mut rc;
                    loop {
                        rc = libc::poll(&mut pfd, 1, 0);
                        if rc < 0
                            && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR)
                        {
                            continue;
                        }
                        break;
                    }
                    alive = rc >= 0
                        && (pfd.revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL)) == 0;
                }
                if !alive {
                    // 仅当该 FD 仍打开且确认仍是 preAppSpecialize 的同一流式 socket 时才 close，绝不误关复用 FD
                    if fd_open && is_same_stream_sock {
                        libc::close(cfd);
                    }
                    *g = None;
                    log_warn(&format!(
                        "pre-connected companion fd={cfd} did not survive SpecializeCommon for `{proc_name}` (open={fd_open}, same_sock={is_same_stream_sock}); attempting reconnect"
                    ));
                }
            }
        }

        // 若仍无有效 Companion 连接，则在 postAppSpecialize 尝试补连一次；失败则自动回退 app cache。
        let need_reconnect = companion_fd_arc
            .lock()
            .map(|g| g.is_none())
            .unwrap_or(false);
        if need_reconnect && !state.api.is_null() {
            let api = &*state.api;
            if let Some(connect) = api.connect_companion {
                let cfd = connect(api.impl_);
                if cfd >= 0 {
                    harden_companion_client_fd(cfd);
                    match ipc_client_fetch_config(cfd, &proc_name) {
                        Ok(Some(_)) => {
                            if let Ok(mut g) = companion_fd_arc.lock() {
                                *g = Some(cfd);
                                log_info(&format!(
                                    "reconnected companion in postAppSpecialize for `{proc_name}` (fd={cfd})"
                                ));
                            } else {
                                libc::close(cfd);
                            }
                        }
                        _ => {
                            libc::close(cfd);
                            log_warn(&format!(
                                "postAppSpecialize companion auth failed for `{proc_name}`; using app cache fallback"
                            ));
                        }
                    }
                } else {
                    log_warn(&format!(
                        "postAppSpecialize companion reconnect unavailable for `{proc_name}`; traces & control will use app cache fallback"
                    ));
                }
            }
        }

        let has_companion = companion_fd_arc
            .lock()
            .map(|g| g.is_some())
            .unwrap_or(false);
        let fallback_announced = Arc::new(AtomicBool::new(false));
        if has_companion {
            let eff_out = resolve_safe_output_dir(&cfg.output_dir, Path::new(DEFAULT_OUTPUT_DIR));
            log_info(&format!(
                "[RUNIDBG_TRACE_DIR] {} (mode=companion pkg={proc_name})",
                eff_out.display()
            ));
        } else if let Some(ref d) = fallback_dir {
            fallback_announced.store(true, Ordering::Release);
            let _ = write_rtrace_atomically(
                Path::new(d),
                "latest_dir.txt",
                format!("{d}\n").as_bytes(),
                0o700,
                0o600,
            );
            log_info(&format!(
                "[RUNIDBG_TRACE_DIR] {d} (mode=app_cache_fallback pkg={proc_name})"
            ));
        }

        let rt = crate::hybrid::HybridRuntime::global();
        rt.set_config(cfg.clone());
        // 本地控制开关路径：
        // - 若 config.control_file 为空或指向仅 Root/Shell 可访问目录（/data/adb 或 /data/local/tmp），
        //   应用沙盒内统一轮询私有 `<app_data>/cache/runidbg/control`（避免每 200ms 触发 SELinux AVC 审计日志），
        //   当 Companion 通道可用时再额外轮询 Root 侧 control 文件。
        let ctrl_trimmed = cfg.control_file.trim();
        let ctrl_is_privileged = ctrl_trimmed.starts_with("/data/adb/")
            || ctrl_trimmed.starts_with("/data/local/tmp/");
        let effective_local_ctrl = if ctrl_trimmed.is_empty() || ctrl_is_privileged {
            fallback_dir
                .as_ref()
                .map(|dir| PathBuf::from(dir).join("control"))
        } else {
            Some(PathBuf::from(ctrl_trimmed))
        };
        if ctrl_trimmed.is_empty() || ctrl_is_privileged {
            rt.set_control_file(effective_local_ctrl.clone());
        }
        // 自动挂载 `<app_cache>/runidbg/ctrl.shm`（0ms 零延迟共享内存控制页，供 Frida 脚本无需导出符号精准单次触发）
        if let Some(ref dir) = fallback_dir {
            let shm_path = PathBuf::from(dir).join("ctrl.shm");
            match rt.attach_control_shm(&shm_path) {
                Ok(_) => log_info(&format!(
                    "control shm ready: {} (0ms in-process trigger)",
                    shm_path.display()
                )),
                Err(err) => log_warn(&format!(
                    "control shm init skipped for {}: {err}",
                    shm_path.display()
                )),
            }
        }
        log_info(&format!(
            "control switch configured for `{proc_name}`: start_paused={} companion={} local_control={}",
            cfg.start_paused,
            has_companion,
            effective_local_ctrl
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "<none>".to_string())
        ));
        // Root Companion 控制开关轮询器（仅在通道已建立时挂载；断连后返回 Busy 保持最后已知状态，绝不误判为控制文件已删除）
        if has_companion {
            let companion_fd_for_ctrl = Arc::clone(&companion_fd_arc);
            rt.set_control_poller(Some(Arc::new(move || {
                let Ok(mut fd_guard) = companion_fd_for_ctrl.try_lock() else {
                    return crate::hybrid::ControlPollState::Busy;
                };
                let Some(cfd) = *fd_guard else {
                    return crate::hybrid::ControlPollState::Busy;
                };
                match ipc_client_poll_control(cfd) {
                    Ok(Some((stamp, content))) => {
                        crate::hybrid::ControlPollState::Present { stamp, content }
                    }
                    Ok(None) => crate::hybrid::ControlPollState::Absent,
                    Err(_) => {
                        libc::close(cfd);
                        *fd_guard = None;
                        crate::hybrid::ControlPollState::Busy
                    }
                }
            })));
        } else {
            rt.set_control_poller(None);
        }
        // 启动时立刻读取一次控制文件（支持在启动 App 前预先写入 stop/start）
        rt.poll_recording_switch_now();
        rt.set_svc_handler(Some(crate::android::svc::build_android_svc_handler(
            cfg.stealth,
        )));

        rt.set_trace_sink(Some(Arc::new(move |ev: TraceOutputEvent| {
            let filename = build_trace_filename(&proc_name, &ev.hook_name, ev.hit_index, ev.tid);
            let absorbed_log = if ev.absorbed_hooks.is_empty() {
                String::new()
            } else {
                let s = ev
                    .absorbed_hooks
                    .iter()
                    .map(|(n, c)| format!("{n}x{c}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!(" absorbed=[{s}]")
            };
            let mut written_via_ipc = false;
            if let Ok(mut fd_guard) = companion_fd_arc.lock() {
                if let Some(cfd) = *fd_guard {
                    match ipc_client_write_rtrace(cfd, &filename, &ev.rtrace_bytes) {
                        Ok(true) => {
                            written_via_ipc = true;
                            log_info(&format!(
                                "saved trace via companion: {filename} (insns={} ext={} escapes={} svcs={} bytes={}){absorbed_log}",
                                ev.info.idx_insns,
                                ev.info.ext_events,
                                ev.escapes,
                                ev.svc_count,
                                ev.rtrace_bytes.len()
                            ));
                        }
                        Ok(false) => {
                            log_warn(&format!(
                                "companion rejected trace {filename}; falling back to app cache"
                            ));
                            libc::close(cfd);
                            *fd_guard = None;
                        }
                        Err(err) => {
                            log_warn(&format!(
                                "companion IPC write failed ({err}); falling back to app cache"
                            ));
                            libc::close(cfd);
                            *fd_guard = None;
                        }
                    }
                }
            }
            if !written_via_ipc {
                if let Some(ref dir) = fallback_dir {
                    if !fallback_announced.swap(true, Ordering::AcqRel) {
                        let _ = write_rtrace_atomically(
                            Path::new(dir),
                            "latest_dir.txt",
                            format!("{dir}\n").as_bytes(),
                            0o700,
                            0o600,
                        );
                        log_info(&format!(
                            "[RUNIDBG_TRACE_DIR] {dir} (mode=app_cache_fallback pkg={proc_name})"
                        ));
                    }
                    match write_rtrace_atomically(
                        Path::new(dir),
                        &filename,
                        &ev.rtrace_bytes,
                        0o700,
                        0o600,
                    ) {
                        Ok(()) => {
                            log_info(&format!(
                                "saved trace to app cache fallback: {dir}/{filename} ({} B){absorbed_log}",
                                ev.rtrace_bytes.len()
                            ));
                        }
                        Err(err) => {
                            log_warn(&format!(
                                "failed to save trace {filename} to fallback {dir}: {err}"
                            ));
                        }
                    }
                }
            }
        })));

        #[cfg(any(target_os = "android", target_os = "linux"))]
        {
            let armed = crate::android::linker::runtime::scan_and_arm_hooks();
            crate::android::linker::runtime::install_dlopen_hooks();
            crate::android::linker::runtime::install_register_natives_hook(state.env);
            // 初始挂载完成后再次同步一次控制文件，确保预置的 `probe`/`trace`/`enable`/`disable` 立即生效于已挂载 Hook
            rt.poll_recording_switch_now();
            log_info(&format!(
                "postAppSpecialize ready: initially armed {armed} hook(s)"
            ));
        }
    }));
}

unsafe extern "C" fn on_pre_server_specialize(
    impl_ptr: *mut c_void,
    _args: *mut ServerSpecializeArgs,
) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if !impl_ptr.is_null() {
            let state = &*(impl_ptr as *const ZygiskModuleState);
            request_dlclose(state.api);
        }
    }));
}

unsafe extern "C" fn on_post_server_specialize(
    _impl_ptr: *mut c_void,
    _args: *const ServerSpecializeArgs,
) {
}

/// Zygisk API v4 模块主入口（导出至 `.dynsym`，由 Zygisk Loader 在 `dlopen` 后立即调用）
///
/// # Safety
/// 由 Zygisk 框架传入有效的 `ApiTable*` 与 `JNIEnv*`。
#[cfg(not(feature = "agent"))]
#[no_mangle]
pub unsafe extern "C" fn zygisk_module_entry(api: *mut ApiTable, env: *mut c_void) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if api.is_null() {
            return;
        }
        let Some(register) = (*api).register_module else {
            return;
        };

        let state_box = Box::new(ZygiskModuleState {
            api,
            env,
            active: AtomicBool::new(false),
            process_name: Mutex::new(String::new()),
            fallback_cache_dir: Mutex::new(None),
            companion_fd: Arc::new(Mutex::new(None)),
            companion_fd_ident: Mutex::new(None),
            pending_config: Mutex::new(None),
        });
        let state_ptr = Box::into_raw(state_box);

        let abi_box = Box::new(ModuleAbi {
            api_version: ZYGISK_API_VERSION,
            impl_: state_ptr as *mut c_void,
            pre_app_specialize: Some(on_pre_app_specialize),
            post_app_specialize: Some(on_post_app_specialize),
            pre_server_specialize: Some(on_pre_server_specialize),
            post_server_specialize: Some(on_post_server_specialize),
        });
        let abi_ptr = Box::into_raw(abi_box);

        if !register(api, abi_ptr) {
            // 注册失败时立即回收堆内存，避免泄漏
            let _ = Box::from_raw(abi_ptr);
            let _ = Box::from_raw(state_ptr);
        }
    }));
}

/// Zygisk API v4 Root Companion 守护入口（导出至 `.dynsym`，在 Root 特权进程中响应客户端连接）
///
/// 注意：按 Zygisk API v4 约定，本函数返回后由 Zygisk 框架自动关闭 `client_fd`（切勿重复 `close` 以免触发 `fdsan`）。
///
/// # Safety
/// 由 Zygisk 框架传入已连接的 Unix 域套接字 `client_fd`。
#[cfg(not(feature = "agent"))]
#[no_mangle]
pub unsafe extern "C" fn zygisk_companion_entry(client_fd: c_int) {
    if client_fd < 0 {
        return;
    }
    let _ = std::panic::catch_unwind(|| {
        run_companion_session(
            client_fd,
            Path::new(DEFAULT_CONFIG_PATH),
            Path::new(DEFAULT_OUTPUT_DIR),
        );
    });
}
