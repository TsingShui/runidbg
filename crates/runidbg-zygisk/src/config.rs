//! 零 `serde` 依赖的轻量配置模型与标准 JSON 解析器
//!
//! 配置文件默认路径（由 Root 侧 Zygisk Companion 读取并下发给目标进程）：
//! `/data/adb/runidbg/config.json`

use runidbg_arm64_emu_tracer::tracer::TraceLevel;

/// JSON 嵌套解析最大深度（防止恶意构造深层嵌套导致目标进程栈溢出）
const MAX_JSON_DEPTH: usize = 64;

/// ARM64 通用寄存器过滤槽位（支持 `w0..w30` 32-bit 与 `x0..x30` 64-bit）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegSpec {
    pub index: u8,
    pub is_32bit: bool,
}

impl RegSpec {
    #[inline]
    pub fn read_from(&self, x: &[u64; 31]) -> u64 {
        let raw = x.get(self.index as usize).copied().unwrap_or(0);
        if self.is_32bit {
            raw & 0xFFFF_FFFF
        } else {
            raw
        }
    }
}

/// 寄存器过滤比较运算
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegCmpOp {
    Eq,
    Ne,
}

/// 单条寄存器过滤子句（如 `w2 != 0x01000003` 或 `(w2 & 0xff) == 0x10`）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegFilterClause {
    pub reg: RegSpec,
    pub mask: Option<u64>,
    pub op: RegCmpOp,
    pub value: u64,
}

impl RegFilterClause {
    #[inline]
    pub fn matches(&self, x: &[u64; 31]) -> bool {
        let mut lhs = self.reg.read_from(x);
        if let Some(m) = self.mask {
            lhs &= m;
        }
        match self.op {
            RegCmpOp::Eq => lhs == self.value,
            RegCmpOp::Ne => lhs != self.value,
        }
    }
}

/// 单条内存字节过滤子句（如 `[x1+0] != 0x30` 或 `[x0+0x10] == 0x01`，评估时通过容错读避免 SIGSEGV）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemByteClause {
    pub reg: RegSpec,
    pub offset: u64,
    pub op: RegCmpOp,
    pub value: u8,
}

impl MemByteClause {
    #[inline]
    pub fn matches_byte(&self, byte: u8) -> bool {
        match self.op {
            RegCmpOp::Eq => byte == self.value,
            RegCmpOp::Ne => byte != self.value,
        }
    }
}

/// 单 Hook 轻量级入口过滤、探针模式与参数去重规则（在切入 Unicorn/QBDI 之前评估，不匹配直接原生回退）
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HookFilterSpec {
    /// 全部寄存器子句逻辑与（`&&`）：任一不满足则原生直通
    pub clauses: Vec<RegFilterClause>,
    /// 按某寄存器值去重（如 `w2` = `cmd_id`）：每个不同取值仅录一次，收到 `reset` 指令后清空
    pub unique_reg: Option<RegSpec>,
    /// 可选单 Hook 覆盖 `max_hits`
    pub max_hits: Option<usize>,
    /// 轻量命中探针模式（`"mode": "probe"` / `"hit_only"`）：仅记录触发摘要（tid/LR/X0..X3/字符串预览）并直接原生回退，零模拟开销
    pub probe_only: bool,
    /// 入口 C 字符串子串触发过滤（如 `str_reg: "x0", str_contains: "/api/order"`）：仅当寄存器指向的内存包含指定子串时触发
    pub str_contains: Option<(RegSpec, String)>,
    /// 入口内存单字节条件过滤（如 `[x1+0] != 0x30`）：全部逻辑与，容错读取不可读地址视为不匹配
    pub mem_clauses: Vec<MemByteClause>,
}

impl HookFilterSpec {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.clauses.is_empty()
            && self.unique_reg.is_none()
            && self.max_hits.is_none()
            && !self.probe_only
            && self.str_contains.is_none()
            && self.mem_clauses.is_empty()
    }

    #[inline]
    pub fn matches_clauses(&self, x: &[u64; 31]) -> bool {
        self.clauses.iter().all(|c| c.matches(x))
    }
}

/// 解析寄存器名（`x0..x30` / `w0..w30`，忽略大小写）
pub fn parse_reg_spec(raw: &str) -> Result<RegSpec, String> {
    let s = raw.trim().to_ascii_lowercase();
    let (is_32bit, num_str) = if let Some(rest) = s.strip_prefix('w') {
        (true, rest)
    } else if let Some(rest) = s.strip_prefix('x') {
        (false, rest)
    } else {
        return Err(format!(
            "无效的寄存器名 `{raw}`（仅支持 w0..w30 / x0..x30）"
        ));
    };
    if num_str.is_empty() || !num_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("无效的寄存器编号 `{raw}`"));
    }
    let idx = num_str
        .parse::<u8>()
        .map_err(|_| format!("无效的寄存器编号 `{raw}`"))?;
    if idx > 30 {
        return Err(format!("寄存器编号超出范围 `{raw}`（有效范围 0..=30）"));
    }
    Ok(RegSpec {
        index: idx,
        is_32bit,
    })
}

/// 解析 64-bit 指针寄存器名（仅允许 `x0..x30`，拒绝会截断高 32 位的 `w0..w30`）
fn parse_ptr_reg_spec(raw: &str, field_name: &str) -> Result<RegSpec, String> {
    let reg = parse_reg_spec(raw)?;
    if reg.is_32bit {
        return Err(format!(
            "`{field_name}` 必须使用 64 位指针寄存器 `x0..x30`（不能使用 32 位 `{raw}`）"
        ));
    }
    Ok(reg)
}

/// 解析轻量级寄存器过滤表达式（支持 `&&` 连接多条 `reg == val` / `reg != val` / `(reg & mask) == val`）
pub fn parse_filter_expr(expr: &str) -> Result<Vec<RegFilterClause>, String> {
    let trimmed = expr.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let mut clauses = Vec::new();
    for part in trimmed.split("&&") {
        let p = part.trim();
        if p.is_empty() {
            return Err(format!("过滤表达式存在空子句: `{expr}`"));
        }
        let (lhs_raw, op, rhs_raw) = if let Some((l, r)) = p.split_once("!=") {
            (l.trim(), RegCmpOp::Ne, r.trim())
        } else if let Some((l, r)) = p.split_once("==") {
            (l.trim(), RegCmpOp::Eq, r.trim())
        } else {
            return Err(format!(
                "无效的过滤子句 `{p}`（支持 `w2 != 0x01000003`、`x0 == 0`、`(w2 & 0xff) == 0x10`）"
            ));
        };
        let lhs_unwrapped = lhs_raw
            .strip_prefix('(')
            .and_then(|s| s.strip_suffix(')'))
            .unwrap_or(lhs_raw)
            .trim();
        let (reg, mask) = if let Some((r_str, m_str)) = lhs_unwrapped.split_once('&') {
            (
                parse_reg_spec(r_str)?,
                Some(parse_u64_hex_or_dec(m_str.trim())?),
            )
        } else {
            (parse_reg_spec(lhs_unwrapped)?, None)
        };
        let value = parse_u64_hex_or_dec(rhs_raw)?;
        if reg.is_32bit && value > 0xFFFF_FFFF {
            return Err(format!(
                "32 位寄存器过滤值超出 u32 范围: `{rhs_raw}`（请改用 x{} 或缩减为 32 位值）",
                reg.index
            ));
        }
        clauses.push(RegFilterClause {
            reg,
            mask,
            op,
            value,
        });
    }
    Ok(clauses)
}

/// 解析轻量级内存单字节过滤表达式（支持 `&&` 连接多条 `[x1+0] != 0x30` / `[x0+0x10] == 1` / `[x2] != 0`）
pub fn parse_mem_filter_expr(expr: &str) -> Result<Vec<MemByteClause>, String> {
    let trimmed = expr.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let mut clauses = Vec::new();
    for part in trimmed.split("&&") {
        let p = part.trim();
        if p.is_empty() {
            return Err(format!("内存过滤表达式存在空子句: `{expr}`"));
        }
        let (lhs_raw, op, rhs_raw) = if let Some((l, r)) = p.split_once("!=") {
            (l.trim(), RegCmpOp::Ne, r.trim())
        } else if let Some((l, r)) = p.split_once("==") {
            (l.trim(), RegCmpOp::Eq, r.trim())
        } else {
            return Err(format!(
                "无效的内存过滤子句 `{p}`（支持 `[x1+0] != 0x30` 或 `[x0+0x10] == 1`）"
            ));
        };
        let inner = lhs_raw
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .ok_or_else(|| format!("内存过滤左值需为 `[reg]` 或 `[reg+off]`，实际为 `{lhs_raw}`"))?
            .trim();
        let (reg, offset) = if let Some((r_str, o_str)) = inner.split_once('+') {
            (
                parse_ptr_reg_spec(r_str, "mem_filter")?,
                parse_u64_hex_or_dec(o_str.trim())?,
            )
        } else {
            (parse_ptr_reg_spec(inner, "mem_filter")?, 0)
        };
        let val = parse_u64_hex_or_dec(rhs_raw)?;
        if val > 0xFF {
            return Err(format!("内存过滤字节值超出 0..=255: `{rhs_raw}`"));
        }
        clauses.push(MemByteClause {
            reg,
            offset,
            op,
            value: val as u8,
        });
    }
    Ok(clauses)
}

/// 解析轻量级字符串包含过滤表达式（如 `x0 contains /api/order` 或 `x1 ~= /v1/shop`）
pub fn parse_str_filter_expr(expr: &str) -> Result<(RegSpec, String), String> {
    let trimmed = expr.trim();
    // 优先匹配 ` contains ` 再匹配 `~=`，避免 `x0 contains foo~=bar` 被 `~=` 提前错拆
    let (reg_part, needle) = if let Some(idx) = trimmed.to_ascii_lowercase().find(" contains ") {
        (
            trimmed[..idx].trim(),
            trimmed[idx + " contains ".len()..].trim(),
        )
    } else if let Some((l, r)) = trimmed.split_once("~=") {
        (l.trim(), r.trim())
    } else {
        return Err(format!(
            "无效的字符串过滤表达式 `{expr}`（支持 `x0 contains /path` 或 `x0 ~= /path`）"
        ));
    };
    let unquoted = needle
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .or_else(|| needle.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
        .unwrap_or(needle);
    if unquoted.is_empty() {
        return Err(format!("字符串过滤子串不能为空: `{expr}`"));
    }
    Ok((
        parse_ptr_reg_spec(reg_part, "str_filter")?,
        unquoted.to_string(),
    ))
}

/// 目标函数切入点规格（支持可选单 Hook `backend` 覆写与轻量级寄存器条件过滤/去重）
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HookTargetSpec {
    /// 拦截目标 `.so` 的 `JNI_OnLoad`
    JniOnLoad {
        lib: String,
        backend: Option<TraceBackend>,
        filter: HookFilterSpec,
    },
    /// 拦截目标 `.so` 的导出符号
    Symbol {
        lib: String,
        symbol: String,
        backend: Option<TraceBackend>,
        filter: HookFilterSpec,
    },
    /// 拦截目标 `.so` 相对基址的固定偏移（如 `libmetasec_ov.so+0x120be0`）
    Offset {
        lib: String,
        offset: u64,
        backend: Option<TraceBackend>,
        filter: HookFilterSpec,
    },
}

impl HookTargetSpec {
    #[inline]
    pub const fn backend_override(&self) -> Option<TraceBackend> {
        match self {
            Self::JniOnLoad { backend, .. }
            | Self::Symbol { backend, .. }
            | Self::Offset { backend, .. } => *backend,
        }
    }

    #[inline]
    pub fn filter_spec(&self) -> &HookFilterSpec {
        match self {
            Self::JniOnLoad { filter, .. }
            | Self::Symbol { filter, .. }
            | Self::Offset { filter, .. } => filter,
        }
    }
}

/// 真机 Trace 执行后端
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TraceBackend {
    /// 默认：1:1 零拷贝 Unicorn 混合模拟（高隔离、Shadow Page、更隐蔽）
    #[default]
    Unicorn,
    /// 可选：QBDI AArch64 LLVM MCJIT DBI（5x~20x 提速、原生系统/异常/锁/ARMv8.x 兼容）
    Qbdi,
}

impl TraceBackend {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unicorn => "unicorn",
            Self::Qbdi => "qbdi",
        }
    }
}

/// 模拟中途发生错误（已产生副作用）时的安全回退策略（严禁把未修改的入口 `X0 = JNIEnv*` 当返回值交还 ART）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorFallbackPolicy {
    /// 释放未完成 C++ 静态守卫并刷出部分 `.rtrace` 后，零栈帧尾跳回 `fallback_addr` 重跑原生函数（默认，保障调用方拿到合法返回值）
    Native,
    /// 不重跑原函数，显式将返回寄存器 `X0..X8` / `Q0..Q7` 清零（返回 `NULL`/`0`），避免把入口 `JNIEnv*` 错当 `jobject`
    Null,
}

/// `runidbg-zygisk` 混合模拟引擎配置
#[derive(Debug, Clone)]
pub struct HybridConfig {
    /// 目标 Android 应用包名 / 进程名（为空时匹配全部——仅限单测使用）
    pub package_name: String,
    /// 真机 Trace 执行后端：`unicorn`（默认）或 `qbdi`（需编译时开启 `qbdi` feature，否则自动降级为 `unicorn`）
    pub backend: TraceBackend,
    /// QBDI 虚拟栈大小（字节，默认 1 MiB，独立匿名 mmap + 警戒页按需分页，范围 `[256 KiB, 8 MiB]`）
    pub qbdi_stack_size: usize,
    /// 核心目标 `.so` 列表（文件名或路径子串，如 `"libmetasec_ov.so"`）
    pub target_libs: Vec<String>,
    /// 是否自动把同应用私有目录（`/data/app/.../lib/arm64/`）下的 `DT_NEEDED` 依赖 `.so` 纳入 Unicorn 白名单
    pub auto_include_app_deps: bool,
    /// 额外手动纳入 Unicorn 模拟的 `.so` 列表
    pub extra_emulate_libs: Vec<String>,
    /// 强制走真机原生逃逸（不进 Unicorn）的 `.so` 列表（优先级高于白名单）
    pub force_native_libs: Vec<String>,
    /// 触发切入 Unicorn 的函数入口列表
    pub hooks: Vec<HookTargetSpec>,
    /// 录制级别：`fast` / `reg_delta` / `full`（默认 `full`）
    pub trace_level: TraceLevel,
    /// 单次调用最大录制指令数（超出后停录并继续把函数跑完；0 表示不限，默认 500_000）
    pub max_insns: usize,
    /// 每个 Hook 跳过前 N 次调用（直接走原生回退，便于避开首调 C++ 静态初始化，默认 0）
    pub skip_hits: usize,
    /// 每个 Hook 最大命中次数（超出后自动回退到 `good64` 重定位原函数，0 表示不限，默认 4）
    pub max_hits: usize,
    /// 同一线程存在任意未退出外层 Hook 或处于 `__cxa_guard_acquire` 未完成初始化期时，自动跳过模拟直通原生（默认 true）
    pub skip_reentrant: bool,
    /// 单线程最大嵌套重入深度（默认 8）
    pub max_reentry_depth: usize,
    /// 是否启用 `SVC #0` 层 `/proc/self/maps` 与 `/proc/self/status`（`TracerPid: 0`）隐身过滤
    pub stealth: bool,
    /// 启动时是否处于「暂停录制」待命态（默认 `false`；设为 `true` 时需通过控制文件写入 `start` 才开始录制，便于先手动操作 App 再按键开始录制）
    pub start_paused: bool,
    /// 可选自定义录制控制开关文件路径（为空时默认同时轮询 `<app_cache>/runidbg/control` 与 Root Companion `/data/adb/runidbg/control`）
    pub control_file: String,
    /// 模拟中途异常终止（`can_fallback_natively == false`）时的回退策略：`native`（默认，尾跳重跑原生函数）或 `null`（清零返回寄存器返回 `NULL`/`0`）
    pub error_fallback: ErrorFallbackPolicy,
    /// 调试模式「返回值不写回」（默认 `false`）：开启后模拟仅用于录制 `.rtrace`，不覆盖 `X0..X8`，始终尾跳回原函数由真实原生执行返回结果
    pub shadow_return: bool,
    /// `.rtrace` 输出目录（Android 上由 Companion 打开 FD 写入 `/data/local/tmp/runidbg`）
    pub output_dir: String,
}

impl Default for HybridConfig {
    fn default() -> Self {
        Self {
            package_name: String::new(),
            backend: TraceBackend::Unicorn,
            qbdi_stack_size: 1024 * 1024,
            target_libs: Vec::new(),
            auto_include_app_deps: true,
            extra_emulate_libs: Vec::new(),
            force_native_libs: Vec::new(),
            hooks: Vec::new(),
            trace_level: TraceLevel::Full,
            max_insns: 500_000,
            skip_hits: 0,
            max_hits: 4,
            skip_reentrant: true,
            max_reentry_depth: 8,
            stealth: true,
            start_paused: false,
            control_file: String::new(),
            error_fallback: ErrorFallbackPolicy::Native,
            shadow_return: false,
            output_dir: "/data/local/tmp/runidbg".to_string(),
        }
    }
}

/// 系统库路径前缀（默认走原生逃逸，绝不拖入 Unicorn）
const SYSTEM_LIB_PREFIXES: &[&str] = &[
    "/system/",
    "/system_ext/",
    "/apex/",
    "/vendor/",
    "/odm/",
    "/product/",
    "/usr/lib/",
    "/System/Library/",
];

impl HybridConfig {
    /// 判断指定路径的 `.so` 是否属于系统库
    pub fn is_system_library_path(path: &str) -> bool {
        SYSTEM_LIB_PREFIXES.iter().any(|p| path.starts_with(p))
    }

    /// 判断是否为 C++ 运行时/栈展开共享库（含 `__cxa_guard_acquire`、异常处理与 `_Unwind_*`）：
    /// 默认不随 `auto_include_app_deps` 自动拖入 Unicorn，以确保 C++ 静态守卫与异常运行期始终原生执行并受追踪；
    /// 如确需模拟，可通过 `target_libs` 或 `extra_emulate_libs` 显式指定。
    pub fn is_cpp_runtime_library_path(path: &str) -> bool {
        let base = path.rsplit('/').next().unwrap_or(path);
        const CPP_RUNTIME_LIBS: &[&str] = &[
            "libc++_shared.so",
            "libc++.so",
            "libc++abi.so",
            "libgnustl_shared.so",
            "libstlport_shared.so",
            "libstdc++.so",
            "libunwind.so",
        ];
        CPP_RUNTIME_LIBS.iter().any(|&name| {
            base == name || base.starts_with(name) && base.as_bytes().get(name.len()) == Some(&b'.')
        })
    }

    /// 判断给定路径的模块是否应进入 Unicorn 白名单
    pub fn should_emulate_library(&self, path: &str, app_lib_dir: Option<&str>) -> bool {
        if path.is_empty() {
            return false;
        }
        // 绝不把 runidbg_zygisk / runidbg_agent 自身纳入模拟
        if path.contains("runidbg_zygisk") || path.contains("runidbg_agent") {
            return false;
        }
        // 显式强制原生逃逸表具有最高优先级
        if self.force_native_libs.iter().any(|p| lib_matches(path, p)) {
            return false;
        }
        // 核心目标库与显式额外模拟库
        if self.target_libs.iter().any(|p| lib_matches(path, p))
            || self.extra_emulate_libs.iter().any(|p| lib_matches(path, p))
        {
            return true;
        }
        // 系统库与 C++ 运行时库默认走原生逃逸（除非显式加入 target_libs / extra_emulate_libs）
        if Self::is_system_library_path(path) || Self::is_cpp_runtime_library_path(path) {
            return false;
        }
        // 自动纳入同应用私有目录下的业务依赖 .so（严格按 `/` 路径分隔边界匹配）
        if self.auto_include_app_deps {
            if let Some(app_dir) = app_lib_dir {
                let dir = app_dir.trim_end_matches('/');
                if !dir.is_empty()
                    && path.starts_with(dir)
                    && path.as_bytes().get(dir.len()) == Some(&b'/')
                {
                    return true;
                }
            }
        }
        false
    }

    /// 解析 JSON 配置字符串
    pub fn from_json_str(input: &str) -> Result<Self, String> {
        let mut p = MiniJsonParser::new(input);
        let root = p.parse_value(0)?;
        if let Some(ch) = p.peek() {
            return Err(format!(
                "JSON 末尾存在多余字符 `{}` (pos={})",
                ch as char, p.pos
            ));
        }
        let MiniJson::Object(entries) = root else {
            return Err("顶层配置必须是 JSON 对象 `{...}`".to_string());
        };
        let mut cfg = Self::default();
        for (k, v) in entries {
            match k.as_str() {
                "package_name" | "package" => {
                    cfg.package_name = v.as_str()?.to_string();
                }
                "backend" | "trace_backend" => {
                    cfg.backend = parse_backend_str(v.as_str()?.trim())?;
                }
                "qbdi_stack_size" => {
                    let raw = v.as_u64()?;
                    cfg.qbdi_stack_size = if raw == 0 {
                        1024 * 1024
                    } else {
                        raw.clamp(256 * 1024, 8 * 1024 * 1024) as usize
                    };
                }
                "target_libs" => {
                    cfg.target_libs = v.into_string_vec()?;
                }
                "auto_include_app_deps" => {
                    cfg.auto_include_app_deps = v.as_bool()?;
                }
                "extra_emulate_libs" => {
                    cfg.extra_emulate_libs = v.into_string_vec()?;
                }
                "force_native_libs" => {
                    cfg.force_native_libs = v.into_string_vec()?;
                }
                "trace_level" => {
                    cfg.trace_level = match v.as_str()?.to_ascii_lowercase().as_str() {
                        "fast" => TraceLevel::Fast,
                        "reg_delta" | "regdelta" => TraceLevel::RegDelta,
                        "full" => TraceLevel::Full,
                        other => return Err(format!("无效的 trace_level: {other}")),
                    };
                }
                "max_insns" => {
                    cfg.max_insns = v.as_u64()? as usize;
                }
                "skip_hits" => {
                    cfg.skip_hits = v.as_u64()? as usize;
                }
                "max_hits" => {
                    cfg.max_hits = v.as_u64()? as usize;
                }
                "skip_reentrant" => {
                    cfg.skip_reentrant = v.as_bool()?;
                }
                "max_reentry_depth" => {
                    cfg.max_reentry_depth = (v.as_u64()? as usize).clamp(1, 32);
                }
                "stealth" => {
                    cfg.stealth = v.as_bool()?;
                }
                "start_paused" => {
                    cfg.start_paused = v.as_bool()?;
                }
                "control_file" => {
                    cfg.control_file = v.as_str()?.trim().to_string();
                }
                "error_fallback" => {
                    cfg.error_fallback = match v.as_str()?.to_ascii_lowercase().as_str() {
                        "native" | "fallback" | "rerun" => ErrorFallbackPolicy::Native,
                        "null" | "zero" => ErrorFallbackPolicy::Null,
                        other => return Err(format!("无效的 error_fallback: {other}")),
                    };
                }
                "shadow_return" | "discard_emu_return" => {
                    cfg.shadow_return = v.as_bool()?;
                }
                "output_dir" => {
                    cfg.output_dir = v.as_str()?.to_string();
                }
                "hooks" => {
                    let MiniJson::Array(items) = v else {
                        return Err("hooks 字段必须为数组".to_string());
                    };
                    for item in items {
                        cfg.hooks.push(parse_hook_spec(item)?);
                    }
                }
                _ => {}
            }
        }
        Ok(cfg)
    }
}

fn lib_matches(full_path: &str, pattern: &str) -> bool {
    let p = pattern.trim();
    if p.is_empty() {
        return false;
    }
    if full_path == p {
        return true;
    }
    if let Some(base) = full_path.rsplit('/').next() {
        if base == p {
            return true;
        }
    }
    full_path.contains(p)
}

fn parse_backend_str(raw: &str) -> Result<TraceBackend, String> {
    match raw.to_ascii_lowercase().as_str() {
        "unicorn" | "uc" => Ok(TraceBackend::Unicorn),
        "qbdi" => Ok(TraceBackend::Qbdi),
        other => Err(format!("无效的 backend: {other}")),
    }
}

fn parse_hook_shorthand(
    s: &str,
    backend: Option<TraceBackend>,
    filter: HookFilterSpec,
) -> Result<HookTargetSpec, String> {
    // 优先按 `!` 拆分（避免 `libc++_shared.so!sym` 被 `+` 误拆）
    if let Some((lib, sym)) = s.split_once('!') {
        let lib = lib.trim();
        let sym = sym.trim();
        if lib.is_empty() || sym.is_empty() {
            return Err(format!("hook 简写 `{s}` 的库名与符号名均不能为空"));
        }
        if sym == "JNI_OnLoad" {
            return Ok(HookTargetSpec::JniOnLoad {
                lib: lib.to_string(),
                backend,
                filter,
            });
        }
        return Ok(HookTargetSpec::Symbol {
            lib: lib.to_string(),
            symbol: sym.to_string(),
            backend,
            filter,
        });
    }
    // 再从右侧按 `+` 拆分（正确兼容 `libc++_shared.so+0x1234`）
    if let Some((lib, off_str)) = s.rsplit_once('+') {
        let lib = lib.trim();
        let off_str = off_str.trim();
        if lib.is_empty() || off_str.is_empty() {
            return Err(format!("hook 简写 `{s}` 的库名与偏移量均不能为空"));
        }
        let off = parse_u64_hex_or_dec(off_str)?;
        return Ok(HookTargetSpec::Offset {
            lib: lib.to_string(),
            offset: off,
            backend,
            filter,
        });
    }
    Err(format!(
        "无效的 hook 简写 `{s}`（支持 `lib.so!symbol` 或 `lib.so+0xoffset`）"
    ))
}

fn parse_hook_spec(v: MiniJson) -> Result<HookTargetSpec, String> {
    match v {
        MiniJson::String(s) => parse_hook_shorthand(&s, None, HookFilterSpec::default()),
        MiniJson::Object(entries) => {
            let mut target_shorthand: Option<String> = None;
            let mut lib = String::new();
            let mut symbol: Option<String> = None;
            let mut offset: Option<u64> = None;
            let mut jni_onload = false;
            let mut backend: Option<TraceBackend> = None;
            let mut filter = HookFilterSpec::default();
            let mut str_reg_opt: Option<RegSpec> = None;
            let mut str_contains_opt: Option<String> = None;
            for (k, v) in entries {
                match k.as_str() {
                    "target" => target_shorthand = Some(v.as_str()?.trim().to_string()),
                    "lib" => lib = v.as_str()?.trim().to_string(),
                    "symbol" => symbol = Some(v.as_str()?.trim().to_string()),
                    "offset" => {
                        offset = Some(match v {
                            MiniJson::Number(raw) => parse_json_u64(&raw)?,
                            MiniJson::String(s) => parse_u64_hex_or_dec(s.trim())?,
                            _ => return Err("hook.offset 必须为整数或 0x... 字符串".to_string()),
                        });
                    }
                    "jni_onload" => jni_onload = v.as_bool()?,
                    "backend" | "trace_backend" => {
                        backend = Some(parse_backend_str(v.as_str()?.trim())?);
                    }
                    "filter" => {
                        filter.clauses = parse_filter_expr(v.as_str()?)?;
                    }
                    "unique_reg" | "dedup_reg" => {
                        let s = v.as_str()?.trim();
                        if !s.is_empty() {
                            filter.unique_reg = Some(parse_reg_spec(s)?);
                        }
                    }
                    "max_hits" => {
                        filter.max_hits = Some(v.as_u64()? as usize);
                    }
                    "mode" => match v.as_str()?.trim().to_ascii_lowercase().as_str() {
                        "probe" | "hit_only" | "hit-only" => filter.probe_only = true,
                        "trace" | "full" | "record" => filter.probe_only = false,
                        other => {
                            return Err(format!(
                                "无效的 hook.mode `{other}`（仅支持 `trace` 或 `probe`）"
                            ))
                        }
                    },
                    "probe" | "probe_only" => {
                        filter.probe_only = v.as_bool()?;
                    }
                    "str_reg" => {
                        let s = v.as_str()?.trim();
                        if !s.is_empty() {
                            str_reg_opt = Some(parse_ptr_reg_spec(s, "str_reg")?);
                        }
                    }
                    "str_contains" => {
                        let s = v.as_str()?;
                        if !s.is_empty() {
                            str_contains_opt = Some(s.to_string());
                        }
                    }
                    "str_filter" => {
                        let s = v.as_str()?.trim();
                        if !s.is_empty() {
                            filter.str_contains = Some(parse_str_filter_expr(s)?);
                        }
                    }
                    "mem_filter" => {
                        filter.mem_clauses = parse_mem_filter_expr(v.as_str()?)?;
                    }
                    _ => {}
                }
            }
            if let Some(needle) = str_contains_opt {
                if filter.str_contains.is_some() {
                    return Err(
                        "hook 不能同时配置 `str_filter` 与 `str_reg`/`str_contains`".to_string()
                    );
                }
                let reg = str_reg_opt.ok_or_else(|| {
                    "hook 指定 `str_contains` 时必须同时提供 `str_reg`（如 `\"str_reg\": \"x0\"`）"
                        .to_string()
                })?;
                filter.str_contains = Some((reg, needle));
            } else if str_reg_opt.is_some() {
                return Err("hook 指定 `str_reg` 时必须同时提供非空 `str_contains`".to_string());
            }
            if let Some(sh) = target_shorthand {
                if sh.is_empty() {
                    return Err("hook.target 不能为空".to_string());
                }
                return parse_hook_shorthand(&sh, backend, filter);
            }
            if lib.is_empty() {
                return Err("hook 对象缺少非空 `lib` 或 `target` 字段".to_string());
            }
            if jni_onload {
                Ok(HookTargetSpec::JniOnLoad {
                    lib,
                    backend,
                    filter,
                })
            } else if let Some(off) = offset {
                Ok(HookTargetSpec::Offset {
                    lib,
                    offset: off,
                    backend,
                    filter,
                })
            } else if let Some(sym) = symbol {
                if sym.is_empty() {
                    return Err("hook.symbol 不能为空".to_string());
                }
                if sym == "JNI_OnLoad" {
                    Ok(HookTargetSpec::JniOnLoad {
                        lib,
                        backend,
                        filter,
                    })
                } else {
                    Ok(HookTargetSpec::Symbol {
                        lib,
                        symbol: sym,
                        backend,
                        filter,
                    })
                }
            } else {
                Err("hook 对象必须提供 target、symbol、offset 或 jni_onload: true".to_string())
            }
        }
        _ => Err("hook 数组元素必须为字符串或对象".to_string()),
    }
}

fn parse_u64_hex_or_dec(s: &str) -> Result<u64, String> {
    if s.starts_with('+') || s.starts_with('-') {
        return Err(format!("无效无符号整数 `{s}`（不支持符号前缀）"));
    }
    if let Some(h) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        if h.is_empty() || h.starts_with('+') {
            return Err(format!("无效十六进制数 `{s}`"));
        }
        u64::from_str_radix(h, 16).map_err(|e| format!("无效十六进制数 `{s}`: {e}"))
    } else {
        s.parse::<u64>()
            .map_err(|e| format!("无效十进制数 `{s}`: {e}"))
    }
}

fn parse_json_u64(raw: &str) -> Result<u64, String> {
    if raw.starts_with('-') || raw.contains('.') || raw.contains('e') || raw.contains('E') {
        return Err(format!("期望非负整数，实际为 `{raw}`"));
    }
    raw.parse::<u64>()
        .map_err(|e| format!("无效非负 JSON 整数 `{raw}`: {e}"))
}

// ── 极简零依赖 RFC 8259 JSON 解析器（支持完整转义/UTF-16 代理对/带符号与浮点数字/深度防护） ──

enum MiniJson {
    Null,
    Bool(bool),
    /// 保留原始 JSON 数字字面量，便于未知字段安全跳过负数/浮点数、已知字段严格校验非负整数
    Number(String),
    String(String),
    Array(Vec<MiniJson>),
    Object(Vec<(String, MiniJson)>),
}

impl MiniJson {
    fn as_str(&self) -> Result<&str, String> {
        match self {
            Self::String(s) => Ok(s.as_str()),
            _ => Err("期望 JSON 字符串".to_string()),
        }
    }

    fn as_bool(&self) -> Result<bool, String> {
        match self {
            Self::Bool(b) => Ok(*b),
            _ => Err("期望 JSON 布尔值".to_string()),
        }
    }

    fn as_u64(&self) -> Result<u64, String> {
        match self {
            Self::Number(raw) => parse_json_u64(raw),
            _ => Err("期望非负 JSON 整数".to_string()),
        }
    }

    fn into_string_vec(self) -> Result<Vec<String>, String> {
        let Self::Array(items) = self else {
            return Err("期望 JSON 字符串数组".to_string());
        };
        let mut out = Vec::with_capacity(items.len());
        for it in items {
            let Self::String(s) = it else {
                return Err("数组元素必须为字符串".to_string());
            };
            out.push(s);
        }
        Ok(out)
    }
}

struct MiniJsonParser<'a> {
    input: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> MiniJsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            input: s,
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self, depth: usize) -> Result<MiniJson, String> {
        if depth > MAX_JSON_DEPTH {
            return Err(format!("JSON 嵌套深度超过上限 ({MAX_JSON_DEPTH})"));
        }
        match self.peek() {
            Some(b'{') => self.parse_object(depth + 1),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'"') => self.parse_string().map(MiniJson::String),
            Some(b't') => {
                self.expect_lit(b"true")?;
                Ok(MiniJson::Bool(true))
            }
            Some(b'f') => {
                self.expect_lit(b"false")?;
                Ok(MiniJson::Bool(false))
            }
            Some(b'n') => {
                self.expect_lit(b"null")?;
                Ok(MiniJson::Null)
            }
            Some(b'-') => self.parse_number().map(MiniJson::Number),
            Some(c) if c.is_ascii_digit() => self.parse_number().map(MiniJson::Number),
            other => Err(format!(
                "JSON 语法错误，位置 {} 遇到 {:?}",
                self.pos,
                other.map(|b| b as char)
            )),
        }
    }

    fn expect_lit(&mut self, lit: &[u8]) -> Result<(), String> {
        self.skip_ws();
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(format!(
                "JSON 位置 {} 期望 {:?}",
                self.pos,
                std::str::from_utf8(lit)
            ))
        }
    }

    fn parse_number(&mut self) -> Result<String, String> {
        self.skip_ws();
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        let int_start = self.pos;
        match self.bytes.get(self.pos) {
            Some(b'0') => {
                self.pos += 1;
            }
            Some(c) if c.is_ascii_digit() => {
                while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                    self.pos += 1;
                }
            }
            _ => return Err(format!("位置 {} 无效数字", self.pos)),
        }
        if self.pos == int_start {
            return Err(format!("位置 {} 缺少数字", self.pos));
        }
        if self.bytes.get(self.pos) == Some(&b'.') {
            self.pos += 1;
            let frac_start = self.pos;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err(format!("位置 {} 小数点后缺少数字", self.pos));
            }
        }
        if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(format!("位置 {} 指数后缺少数字", self.pos));
            }
        }
        Ok(self.input[start..self.pos].to_string())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("不完整的 \\uXXXX 转义序列".to_string());
        }
        // 按原始字节验证 UTF-8 边界，避免畸形多字节字符导致 `&self.input[..]` 切分 panic
        let s = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| "无效 \\uXXXX 十六进制转义（非 ASCII 字节）".to_string())?;
        let v =
            u16::from_str_radix(s, 16).map_err(|_| format!("无效 \\uXXXX 十六进制转义: `{s}`"))?;
        self.pos += 4;
        Ok(v)
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.skip_ws();
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err(format!("位置 {} 期望引号", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self
                    .bytes
                    .get(self.pos)
                    .ok_or_else(|| "未闭合的转义序列".to_string())?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            // UTF-16 高代理项，必须紧跟 \uDC00..\uDFFF
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err("无效孤立 UTF-16 高代理项".to_string());
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err("无效 UTF-16 低代理项".to_string());
                            }
                            let cp = 0x10000
                                + (((u32::from(code) - 0xD800) << 10) | (u32::from(low) - 0xDC00));
                            let ch = char::from_u32(cp)
                                .ok_or_else(|| "无效 Unicode 码点".to_string())?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err("无效孤立 UTF-16 低代理项".to_string());
                        } else {
                            let ch = char::from_u32(u32::from(code))
                                .ok_or_else(|| "无效 Unicode 码点".to_string())?;
                            out.push(ch);
                        }
                    }
                    other => {
                        return Err(format!("不支持的 JSON 转义字符: \\{}", other as char));
                    }
                }
            } else if b < 0x20 {
                return Err(format!("JSON 字符串包含未转义控制字符 0x{b:02x}"));
            } else {
                // O(1)/字符：self.input 已经过 Rust &str UTF-8 合法性保证，直接按当前字节边界切片
                let ch = self.input[self.pos..].chars().next().unwrap();
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err("未闭合的 JSON 字符串".to_string())
    }

    fn parse_array(&mut self, depth: usize) -> Result<MiniJson, String> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(MiniJson::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(MiniJson::Array(items));
                }
                _ => return Err(format!("JSON 数组位置 {} 期望 `,` 或 `]`", self.pos)),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<MiniJson, String> {
        self.pos += 1; // '{'
        let mut entries = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(MiniJson::Object(entries));
        }
        loop {
            let key = self.parse_string()?;
            if self.peek() != Some(b':') {
                return Err(format!("JSON 对象位置 {} 期望 `:`", self.pos));
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            entries.push((key, val));
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(MiniJson::Object(entries));
                }
                _ => return Err(format!("JSON 对象位置 {} 期望 `,` 或 `}}`", self.pos)),
            }
        }
    }
}
