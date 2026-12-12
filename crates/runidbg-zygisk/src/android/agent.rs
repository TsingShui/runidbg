//! 免 Zygisk 独立进程内 Agent（`librunidbg_agent.so`）：
//! 供 Frida `Module.load()` / 自定义注入器直接加载并在目标 App 进程内驱动 `HybridRuntime`。
//!
//! 设计要点：
//! 1. 仅在 `--features agent` 下导出 7 个 `runidbg_agent_*` C ABI 符号（并由 `build.rs` 写入 `agent.map`
//!    精确控制 `.dynsym`），默认 Zygisk 构建完全不暴露任何 Agent 符号，零隐身回归；
//! 2. 全部 C ABI 入口包裹 `catch_unwind`，并严格校验空指针、UTF-8 编码与地址对齐，绝不跨 FFI panic；
//! 3. 无 Root Companion 依赖：优先写入配置 `output_dir`（自动避开非当前进程可写的 `/data/adb/`），
//!    失败时自动回退至 `/data/user/0/<pkg>/cache/runidbg`（桌面测试回退系统临时目录），
//!    并按原子落盘 + `latest_dir.txt` + `[RUNIDBG_TRACE_DIR]` 约定与 `scripts/zygisk-trace.sh pull` 无缝衔接；
//! 4. 完整支持热控制（`runidbg_agent_control` 0ms 直通 + `ctrl.shm` + 本地 `control` 文件）、
//!    运行期动态地址挂钩（`runidbg_agent_hook_addr` 自动补齐 `MemoryRouter` 白名单）以及 `dlopen` / `RegisterNatives` 延迟捕获。

#[cfg(feature = "agent")]
use std::ffi::c_char;
use std::ffi::{c_void, CStr};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

#[cfg(feature = "agent")]
use crate::android::log_error;
use crate::android::zygisk::{build_trace_filename, write_rtrace_atomically};
use crate::android::{log_info, log_warn};
use crate::config::{HookFilterSpec, HybridConfig, TraceBackend};
use crate::hybrid::{HybridRuntime, TraceOutputEvent};
use crate::mem_map::{query_host_region_uncached, untag_tbi};

const AGENT_VERSION_CSTR: &CStr =
    match CStr::from_bytes_with_nul(concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes()) {
        Ok(s) => s,
        Err(_) => c"0.0.0",
    };

#[derive(Debug, Clone, Default)]
struct AgentRuntimeState {
    initialized: bool,
    proc_name: String,
    output_dir: PathBuf,
    shm_path: Option<PathBuf>,
    control_path: Option<PathBuf>,
}

static AGENT_STATE: OnceLock<RwLock<AgentRuntimeState>> = OnceLock::new();
static AGENT_INIT_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

fn agent_state() -> &'static RwLock<AgentRuntimeState> {
    AGENT_STATE.get_or_init(|| RwLock::new(AgentRuntimeState::default()))
}

/// 读取当前进程名（优先配置 `package_name`，其次 Linux/Android `/proc/self/cmdline`，兜底 `"app"`）
fn detect_process_name(cfg: &HybridConfig) -> String {
    let trimmed = cfg.package_name.trim();
    if !trimmed.is_empty() {
        return trimmed.to_string();
    }
    #[cfg(any(target_os = "android", target_os = "linux"))]
    {
        if let Ok(bytes) = std::fs::read("/proc/self/cmdline") {
            let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
            if let Ok(raw) = std::str::from_utf8(&bytes[..end]) {
                let name = raw.trim();
                if !name.is_empty() {
                    return name.to_string();
                }
            }
        }
    }
    "app".to_string()
}

/// 从 `proc_name` 提取主包名（去掉 `:remote` 等子进程后缀）并校验无路径穿越
fn extract_safe_package_name(proc_name: &str) -> Option<&str> {
    let base = proc_name.split(':').next()?.trim();
    if base.is_empty()
        || base.contains('/')
        || base.contains('\\')
        || base.contains("..")
        || base == "."
    {
        return None;
    }
    Some(base)
}

/// 验证目录是否可创建且可写入（以 `write_rtrace_atomically` 写入 `latest_dir.txt` 实测权限）
fn probe_writable_output_dir(dir: &Path) -> bool {
    if !dir.is_absolute() || dir.components().any(|c| matches!(c, Component::ParentDir)) {
        return false;
    }
    let marker = format!("{}\n", dir.display());
    write_rtrace_atomically(dir, "latest_dir.txt", marker.as_bytes(), 0o700, 0o600).is_ok()
}

/// 选择独立 Agent 可写的落盘目录：
/// 1. 若用户显式配置了非 `/data/adb`（Android App 进程亦跳过 `/data/local/tmp` 避免 SELinux AVC 噪声）的绝对路径且当前进程可写，优先使用；
/// 2. 否则在 Android 端按多用户 UID (`uid / 100000`) 回退至 `/data/user/<user_id>/<pkg>/cache/runidbg`；
/// 3. 在桌面测试或非标准沙盒环境回退至 `$TMPDIR/runidbg_agent`。
fn resolve_agent_output_dir(cfg: &HybridConfig, proc_name: &str) -> Result<PathBuf, String> {
    let configured = cfg.output_dir.trim();
    if !configured.is_empty() {
        let cand = PathBuf::from(configured);
        let skip_privileged = cand.starts_with(Path::new("/data/adb")) || {
            #[cfg(target_os = "android")]
            {
                // SAFETY: getuid 是只读无副作用系统调用
                let uid = unsafe { libc::getuid() };
                uid >= 10_000 && cand.starts_with(Path::new("/data/local/tmp"))
            }
            #[cfg(not(target_os = "android"))]
            {
                false
            }
        };
        if !skip_privileged && probe_writable_output_dir(&cand) {
            return Ok(cand);
        }
    }

    #[cfg(target_os = "android")]
    {
        if let Some(pkg) = extract_safe_package_name(proc_name) {
            // SAFETY: getuid 是只读无副作用系统调用；Android 多用户/双开/工作资料的 user_id = uid / 100000
            let user_id = unsafe { libc::getuid() } / 100_000;
            let app_cache = PathBuf::from(format!("/data/user/{user_id}/{pkg}/cache/runidbg"));
            if probe_writable_output_dir(&app_cache) {
                return Ok(app_cache);
            }
        }
    }
    #[cfg(not(target_os = "android"))]
    let _ = extract_safe_package_name(proc_name);

    let fallback = std::env::temp_dir().join("runidbg_agent");
    if probe_writable_output_dir(&fallback) {
        return Ok(fallback);
    }

    Err(format!(
        "无法为独立 Agent 创建可写输出目录（configured=`{configured}`, proc=`{proc_name}`）"
    ))
}

fn escape_json_str(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 8);
    for ch in raw.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

/// 返回 Agent 版本 C 字符串指针（静态只读内存）
pub fn agent_version_cstr() -> &'static CStr {
    AGENT_VERSION_CSTR
}

/// 初始化（或重配置）独立 Agent 运行时。
///
/// - `config_json`: `None` 或空白字符串表示使用默认 `HybridConfig`；
/// - `jni_env`: 可选 `JNIEnv*`，非空时顺手挂载 `RegisterNatives` vtable Hook。
///
/// # Safety
/// 若 `jni_env` 非空，必须指向当前线程有效的 `JNIEnv` 结构体（调用方需保证解引用安全）。
pub unsafe fn agent_init(
    config_json: Option<&str>,
    jni_env: *mut c_void,
) -> Result<(), (i32, String)> {
    let _init_guard = AGENT_INIT_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .map_err(|_| (-libc::EIO, "AGENT_INIT_LOCK 锁中毒".to_string()))?;

    if !jni_env.is_null() {
        let raw_env = jni_env as usize as u64;
        let canonical_env = untag_tbi(raw_env);
        let env_valid = canonical_env >= 0x1_0000
            && (canonical_env & 7) == 0
            && query_host_region_uncached(canonical_env)
                .is_some_and(|r| r.readable && r.end.saturating_sub(canonical_env) >= 8);
        if !env_valid {
            return Err((
                -libc::EINVAL,
                format!("非法 JNIEnv* 指针: 0x{raw_env:016x}"),
            ));
        }
    }

    let cfg = match config_json.map(str::trim) {
        None | Some("") => HybridConfig::default(),
        Some(raw) => HybridConfig::from_json_str(raw)
            .map_err(|e| (-libc::EINVAL, format!("解析 Agent config JSON 失败: {e}")))?,
    };

    let was_initialized = agent_state()
        .read()
        .map(|st| st.initialized)
        .unwrap_or(false);

    let proc_name = detect_process_name(&cfg);
    let output_dir = resolve_agent_output_dir(&cfg, &proc_name).map_err(|e| (-libc::EACCES, e))?;

    log_info(&format!(
        "[RUNIDBG_TRACE_DIR] {} (mode=agent pkg={proc_name})",
        output_dir.display()
    ));
    // 若用户配置了自定义 output_dir 且与默认 app cache 不同，也在默认 app cache 镜像一份 latest_dir.txt，
    // 方便 `scripts/zygisk-trace.sh pull` 自动发现并拉取自定义目录下的 .rtrace
    #[cfg(target_os = "android")]
    if let Some(pkg) = extract_safe_package_name(&proc_name) {
        let user_id = unsafe { libc::getuid() } / 100_000;
        let cache_dir = PathBuf::from(format!("/data/user/{user_id}/{pkg}/cache/runidbg"));
        if cache_dir != output_dir {
            let marker = format!("{}\n", output_dir.display());
            let _ = write_rtrace_atomically(
                &cache_dir,
                "latest_dir.txt",
                marker.as_bytes(),
                0o700,
                0o600,
            );
        }
    }

    let rt = HybridRuntime::global();
    rt.detach_control_shm();
    rt.set_config(cfg.clone());
    rt.set_control_poller(None);

    let ctrl_trimmed = cfg.control_file.trim();
    let ctrl_path_cand = Path::new(ctrl_trimmed);
    let ctrl_is_privileged = ctrl_path_cand.starts_with(Path::new("/data/adb"))
        || ctrl_path_cand.starts_with(Path::new("/data/local/tmp"));
    let effective_ctrl = if ctrl_trimmed.is_empty() || ctrl_is_privileged {
        output_dir.join("control")
    } else {
        ctrl_path_cand.to_path_buf()
    };
    rt.set_control_file(Some(effective_ctrl.clone()));

    let shm_path = output_dir.join("ctrl.shm");
    // 首次初始化时允许消费预置同进程 ctrl.shm 指令；重配置时跳过旧 seq，避免被重配置前的状态回滚
    let attached_shm = match rt.attach_control_shm_with_mode(&shm_path, !was_initialized) {
        Ok(_) => {
            log_info(&format!(
                "agent control shm ready: {} (0ms in-process trigger)",
                shm_path.display()
            ));
            Some(shm_path)
        }
        Err(err) => {
            log_warn(&format!(
                "agent control shm init skipped for {}: {err}",
                shm_path.display()
            ));
            None
        }
    };

    rt.poll_recording_switch_now();
    rt.set_svc_handler(Some(crate::android::svc::build_android_svc_handler(
        cfg.stealth,
    )));

    let sink_dir = output_dir.clone();
    let sink_proc = proc_name.clone();
    rt.set_trace_sink(Some(Arc::new(move |ev: TraceOutputEvent| {
        let filename = build_trace_filename(&sink_proc, &ev.hook_name, ev.hit_index, ev.tid);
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
        match write_rtrace_atomically(&sink_dir, &filename, &ev.rtrace_bytes, 0o700, 0o600) {
            Ok(()) => {
                log_info(&format!(
                    "saved agent trace: {}/{filename} (insns={} ext={} escapes={} svcs={} bytes={}){absorbed_log}",
                    sink_dir.display(),
                    ev.info.idx_insns,
                    ev.info.ext_events,
                    ev.escapes,
                    ev.svc_count,
                    ev.rtrace_bytes.len()
                ));
            }
            Err(err) => {
                log_warn(&format!(
                    "failed to save agent trace {filename} into {}: {err}",
                    sink_dir.display()
                ));
            }
        }
    })));

    if let Ok(mut st) = agent_state().write() {
        st.initialized = true;
        st.proc_name = proc_name.clone();
        st.output_dir = output_dir;
        st.shm_path = attached_shm;
        st.control_path = Some(effective_ctrl);
    }

    #[cfg(any(target_os = "android", target_os = "linux"))]
    {
        let armed = crate::android::linker::runtime::scan_and_arm_hooks();
        crate::android::linker::runtime::install_dlopen_hooks();
        if !jni_env.is_null() {
            // SAFETY: 调用方传入当前线程有效的 JNIEnv*
            unsafe {
                crate::android::linker::runtime::install_register_natives_hook(jni_env);
            }
        }
        rt.poll_recording_switch_now();
        log_info(&format!(
            "standalone agent ready for `{proc_name}`: armed {armed} hook(s)"
        ));
    }
    #[cfg(not(any(target_os = "android", target_os = "linux")))]
    {
        let _ = jni_env;
        log_info(&format!("standalone agent ready for `{proc_name}`"));
    }

    Ok(())
}

/// 零延迟执行一条或多条控制指令（`start`/`stop`/`reset`/`probe <pat>`/`trace <pat>`/`enable <pat>`/`disable <pat>`）
pub fn agent_control(directive: &str) -> Result<(), i32> {
    let trimmed = directive.trim();
    if trimmed.is_empty() {
        return Err(-libc::EINVAL);
    }
    if HybridRuntime::global().apply_control_directive_now(trimmed) {
        Ok(())
    } else {
        Err(-libc::EINVAL)
    }
}

/// 运行期按绝对虚拟地址安装混合模拟 Inline Hook（自动补齐 `MemoryRouter` 白名单，防止首指逃逸）
pub fn agent_hook_addr(
    name: &str,
    target_addr: u64,
    probe_only: bool,
) -> Result<u64, (i32, String)> {
    let target_pc = untag_tbi(target_addr);
    if target_pc < 0x1_0000 || (target_pc & 3) != 0 {
        return Err((
            -libc::EINVAL,
            format!("非法目标函数地址: 0x{target_addr:016x}（须 >= 0x10000 且 4 字节对齐）"),
        ));
    }
    let clean_name = if name.trim().is_empty() {
        format!("addr_0x{target_pc:x}")
    } else {
        name.trim().to_string()
    };

    let rt = HybridRuntime::global();
    if rt.has_hook_at_pc(target_pc) {
        return Err((
            -libc::EEXIST,
            format!("地址 0x{target_pc:016x} 已挂载活跃 Hook"),
        ));
    }

    let Some(region) = query_host_region_uncached(target_pc) else {
        return Err((
            -libc::EFAULT,
            format!("地址 0x{target_pc:016x} 未映射到宿主进程内存"),
        ));
    };
    if !region.readable || !region.executable {
        return Err((
            -libc::EACCES,
            format!(
                "地址 0x{target_pc:016x} 所在页非可读可执行 (r={} w={} x={})",
                region.readable, region.writable, region.executable
            ),
        ));
    }

    // 若目标地址尚未纳入 MemoryRouter 模拟可执行域，自动补齐其所属模块或动态 RX 段（避免脱壳/mprotect 段首指逃逸）
    let (already_exec, existing_base) = rt
        .router()
        .read()
        .ok()
        .map(|r| {
            (
                r.is_emulated_code_addr(target_pc),
                r.find_emulated_module(target_pc).map(|em| em.base),
            )
        })
        .unwrap_or((false, None));
    let module_base = if already_exec {
        existing_base.unwrap_or(region.start)
    } else if let Some(base) = existing_base {
        if let Ok(mut r) = rt.router().write() {
            r.add_emulated_rx_range(base, region.start, region.end);
        }
        base
    } else {
        #[cfg(any(target_os = "android", target_os = "linux"))]
        let resolved_elf = {
            let modules = crate::android::linker::runtime::enumerate_loaded_modules();
            modules.into_iter().find(|m| {
                if !m.rx_ranges.is_empty() {
                    m.rx_ranges
                        .iter()
                        .any(|&(s, e)| target_pc >= s && target_pc < e)
                } else {
                    target_pc >= m.base && target_pc < m.end
                }
            })
        };
        #[cfg(not(any(target_os = "android", target_os = "linux")))]
        let resolved_elf: Option<crate::android::linker::LoadedModuleInfo> = None;

        if let Some(m) = resolved_elf {
            rt.register_emulated_module(&m.soname, m.base, m.end, m.rx_ranges.clone());
            m.base
        } else {
            rt.register_emulated_module(
                &clean_name,
                region.start,
                region.end,
                vec![(region.start, region.end)],
            );
            region.start
        }
    };

    #[cfg(any(target_os = "android", target_os = "linux"))]
    {
        if !crate::android::linker::runtime::try_claim_armed_pc(target_pc) {
            return Err((
                -libc::EEXIST,
                format!("地址 0x{target_pc:016x} 已被其他 Hook 路径占位"),
            ));
        }
    }

    #[cfg(target_os = "macos")]
    let target_is_jit = region.writable;
    #[cfg(not(target_os = "macos"))]
    let target_is_jit = false;

    let filter = HookFilterSpec {
        probe_only,
        ..Default::default()
    };

    match rt.install_hook_with_options(
        &clean_name,
        target_pc,
        module_base,
        None,
        target_is_jit,
        None,
        filter,
    ) {
        Ok(hid) => {
            log_info(&format!(
                "agent armed dynamic hook #{hid}: {clean_name} @ 0x{target_pc:016x} (base=0x{module_base:016x}, probe_only={probe_only})"
            ));
            Ok(hid)
        }
        Err(err) => {
            #[cfg(any(target_os = "android", target_os = "linux"))]
            crate::android::linker::runtime::release_armed_pc(target_pc);
            Err((-libc::EIO, err))
        }
    }
}

/// 重新扫描当前已加载模块并挂载延迟加载库上的配置 Hook，返回本次新挂数量
pub fn agent_scan_hooks() -> usize {
    #[cfg(any(target_os = "android", target_os = "linux"))]
    {
        let armed = crate::android::linker::runtime::scan_and_arm_hooks();
        HybridRuntime::global().poll_recording_switch_now();
        armed
    }
    #[cfg(not(any(target_os = "android", target_os = "linux")))]
    {
        0
    }
}

/// 序列化当前 Agent 运行状态为 JSON 字符串
pub fn agent_status_json() -> String {
    let rt = HybridRuntime::global();
    let cfg = rt.config();
    let backend = match cfg.backend {
        TraceBackend::Unicorn => "unicorn",
        TraceBackend::Qbdi => "qbdi",
    };
    let qbdi_compiled = crate::qbdi::is_qbdi_compiled();
    let recording = rt.is_recording();
    let armed_hooks = rt.armed_hook_count();
    let trace_count = rt.emitted_trace_count();

    let (initialized, proc_name, output_dir, shm_path) = agent_state()
        .read()
        .map(|st| {
            (
                st.initialized,
                st.proc_name.clone(),
                st.output_dir.display().to_string(),
                st.shm_path
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default(),
            )
        })
        .unwrap_or_default();

    format!(
        "{{\"mode\":\"agent\",\"version\":\"{}\",\"initialized\":{},\"recording\":{},\"backend\":\"{}\",\"qbdi_compiled\":{},\"armed_hooks\":{},\"trace_count\":{},\"proc_name\":\"{}\",\"output_dir\":\"{}\",\"shm_path\":\"{}\"}}",
        escape_json_str(env!("CARGO_PKG_VERSION")),
        initialized,
        recording,
        backend,
        qbdi_compiled,
        armed_hooks,
        trace_count,
        escape_json_str(&proc_name),
        escape_json_str(&output_dir),
        escape_json_str(&shm_path),
    )
}

/// 复位 Agent 内部状态（仅限测试使用，配合 `HybridRuntime::reset_for_tests`）
pub fn reset_agent_state_for_tests() {
    if let Ok(mut st) = agent_state().write() {
        *st = AgentRuntimeState::default();
    }
}

// ============================================================================
// C ABI 导出（严格仅在 `--features agent` 下启用，绝不污染 Zygisk .dynsym）
// ============================================================================

#[cfg(feature = "agent")]
unsafe fn read_optional_cstr<'a>(ptr: *const c_char) -> Result<Option<&'a str>, i32> {
    if ptr.is_null() {
        return Ok(None);
    }
    CStr::from_ptr(ptr)
        .to_str()
        .map(Some)
        .map_err(|_| -libc::EINVAL)
}

/// 返回 Agent 版本号字符串（NUL 结尾 UTF-8 静态常量）
#[cfg(feature = "agent")]
#[no_mangle]
pub extern "C" fn runidbg_agent_version() -> *const c_char {
    agent_version_cstr().as_ptr()
}

/// 初始化独立 Agent（`config_json` 可为 `NULL` 表示默认配置），成功返回 `0`，失败返回负错误码
///
/// # Safety
/// 若 `config_json` 非空，必须指向有效的 NUL 结尾 UTF-8 C 字符串。
#[cfg(feature = "agent")]
#[no_mangle]
pub unsafe extern "C" fn runidbg_agent_init(config_json: *const c_char) -> libc::c_int {
    runidbg_agent_init_with_env(config_json, std::ptr::null_mut())
}

/// 初始化独立 Agent 并可选挂载 `JNIEnv->RegisterNatives` Hook，成功返回 `0`，失败返回负错误码
///
/// # Safety
/// - 若 `config_json` 非空，必须指向有效的 NUL 结尾 UTF-8 C 字符串；
/// - 若 `jni_env` 非空，必须是当前线程有效的 `JNIEnv*`。
#[cfg(feature = "agent")]
#[no_mangle]
pub unsafe extern "C" fn runidbg_agent_init_with_env(
    config_json: *const c_char,
    jni_env: *mut c_void,
) -> libc::c_int {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let json = match read_optional_cstr(config_json) {
            Ok(v) => v,
            Err(code) => return code,
        };
        match agent_init(json, jni_env) {
            Ok(()) => 0,
            Err((code, msg)) => {
                log_error(&msg);
                code
            }
        }
    }))
    .unwrap_or(-libc::EFAULT)
}

/// 零延迟执行控制指令（`start`/`stop`/`reset`/`probe *`/`trace <pat>`/`enable`/`disable`），成功返回 `0`
///
/// # Safety
/// `directive` 必须指向有效的 NUL 结尾 UTF-8 C 字符串。
#[cfg(feature = "agent")]
#[no_mangle]
pub unsafe extern "C" fn runidbg_agent_control(directive: *const c_char) -> libc::c_int {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Some(text) = (match read_optional_cstr(directive) {
            Ok(v) => v,
            Err(code) => return code,
        }) else {
            return -libc::EINVAL;
        };
        match agent_control(text) {
            Ok(()) => 0,
            Err(code) => code,
        }
    }))
    .unwrap_or(-libc::EFAULT)
}

/// 运行期按绝对虚拟地址安装 Inline Hook，成功返回 `0`，失败返回负错误码
///
/// # Safety
/// `name` 若非空必须指向有效的 NUL 结尾 UTF-8 C 字符串；`target_addr` 须为当前进程内有效的 ARM64 函数入口。
#[cfg(feature = "agent")]
#[no_mangle]
pub unsafe extern "C" fn runidbg_agent_hook_addr(
    name: *const c_char,
    target_addr: u64,
    probe_only: libc::c_int,
) -> libc::c_int {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let label = match read_optional_cstr(name) {
            Ok(Some(s)) => s,
            Ok(None) => "",
            Err(code) => return code,
        };
        match agent_hook_addr(label, target_addr, probe_only != 0) {
            Ok(_) => 0,
            Err((code, msg)) => {
                log_warn(&msg);
                code
            }
        }
    }))
    .unwrap_or(-libc::EFAULT)
}

/// 立即重扫已加载模块并挂载延迟加载的目标库 Hook，返回本次新增挂载数量（>= 0）
#[cfg(feature = "agent")]
#[no_mangle]
pub extern "C" fn runidbg_agent_scan_hooks() -> libc::c_int {
    std::panic::catch_unwind(|| {
        let n = agent_scan_hooks();
        n.min(libc::c_int::MAX as usize) as libc::c_int
    })
    .unwrap_or(-libc::EFAULT)
}

/// 将当前运行状态 JSON 写入调用方缓冲区（含 NUL 结尾），返回写入字节数（不含 NUL）；
/// - 传入 `buf == NULL && buf_len == 0` 时返回所需字节数（不含 NUL）；
/// - 缓冲区过小时返回 `-ENOSPC`（不写入截断的非法 JSON）。
///
/// # Safety
/// 若 `buf` 非空，必须指向至少 `buf_len` 字节的可写内存。
#[cfg(feature = "agent")]
#[no_mangle]
pub unsafe extern "C" fn runidbg_agent_status_json(buf: *mut c_char, buf_len: usize) -> isize {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let json = agent_status_json();
        let bytes = json.as_bytes();
        if buf.is_null() {
            if buf_len == 0 {
                return bytes.len() as isize;
            }
            return -(libc::EINVAL as isize);
        }
        if buf_len <= bytes.len() {
            return -(libc::ENOSPC as isize);
        }
        let dst = buf.cast::<u8>();
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
        *dst.add(bytes.len()) = 0;
        bytes.len() as isize
    }))
    .unwrap_or(-(libc::EFAULT as isize))
}
