use std::env;
use std::fs;
use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use runidbg_arm64_emu_tracer::tracer::{
    batch_diff_traces, decode_instruction_with_options, format_ascii_hint, format_strings_report,
    format_svc_inline, parse_elf_source_spec, BatchDiffByteClass, BatchDiffOptions, BinaryTracer,
    ElfSymbolSource, FuncIdentifyOptions, FuncSortBy, StringScanOptions, StringSortBy,
    SymbolResolver, TraceReader,
};

/// 零外部依赖的 RFC 8259 JSON 字符串转义（保证 `--no-default-features` 下所有 `--json` 输出照常可用）
fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_opt_u64_hex(v: Option<u64>) -> String {
    match v {
        Some(x) => format!("\"0x{x:x}\""),
        None => "null".to_string(),
    }
}

fn json_opt_str(s: Option<&str>) -> String {
    match s {
        Some(v) => json_str(v),
        None => "null".to_string(),
    }
}

fn parse_u64_hex_or_dec(s: &str) -> Result<u64> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).with_context(|| format!("无效的十六进制数: {s}"))
    } else {
        s.parse::<u64>()
            .with_context(|| format!("无效的十进制数: {s}"))
    }
}

/// 解析 PC 规格：支持绝对地址（`0x7050100628`）、主模块相对偏移（`+0x100628`）或具名模块偏移（`liboecsec_ov.so+0x100628`）
fn resolve_pc_spec(raw: &str, reader: &TraceReader, explicit_base: Option<u64>) -> Result<u64> {
    let s = raw.trim();
    if let Some(off_str) = s.strip_prefix('+') {
        let off = parse_u64_hex_or_dec(off_str.trim())?;
        let base = explicit_base
            .or_else(|| reader.archive_base_addr())
            .or_else(|| reader.modules().first().map(|m| m.base))
            .unwrap_or(0);
        if base == 0 {
            bail!("使用相对偏移 `{raw}` 时无法确定模块基址，请同时传入 --base <hex>");
        }
        return Ok(base.wrapping_add(off));
    }
    if let Some((lib_pat, off_str)) = s.rsplit_once('+') {
        let lib = lib_pat.trim();
        let off = parse_u64_hex_or_dec(off_str.trim())?;
        // 两遍匹配：优先精确匹配模块全路径或 basename，避免 `libfoo_ext.so` 遮蔽 `libfoo.so`
        if let Some(m) = reader
            .modules()
            .iter()
            .find(|m| m.name == lib || m.basename() == lib)
            .or_else(|| reader.modules().iter().find(|m| m.name.contains(lib)))
        {
            return Ok(m.base.wrapping_add(off));
        }
        if reader.modules().is_empty() {
            if let Some(base) = explicit_base {
                return Ok(base.wrapping_add(off));
            }
        }
        bail!("未在轨迹模块表中找到 `{lib}`（请检查模块名或改用 `+0x...` 搭配 `--base`）");
    }
    parse_u64_hex_or_dec(s)
}

fn parse_hex_bytes(s: &str) -> Result<Vec<u8>> {
    let cleaned: String = s
        .trim_start_matches("0x")
        .trim_start_matches("0X")
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '_' && *c != ':')
        .collect();
    if cleaned.is_empty() || !cleaned.len().is_multiple_of(2) {
        bail!("无效的十六进制字节串: {s}");
    }
    let mut out = Vec::with_capacity(cleaned.len() / 2);
    for i in (0..cleaned.len()).step_by(2) {
        let byte = u8::from_str_radix(&cleaned[i..i + 2], 16)
            .with_context(|| format!("无效的十六进制字节: {}", &cleaned[i..i + 2]))?;
        out.push(byte);
    }
    Ok(out)
}

fn parse_seq_range(s: &str) -> Result<(Option<usize>, Option<usize>)> {
    let (lhs, rhs, inclusive_end) = if let Some((a, b)) = s.split_once("..=") {
        (a, b, true)
    } else if let Some((a, b)) = s.split_once("..") {
        (a, b, false)
    } else {
        bail!("无效的 --seq-range 格式 `{s}`（期望 `<start>..<end>` 半开或 `<start>..=<end>` 闭区间）");
    };
    let start = if lhs.trim().is_empty() {
        None
    } else {
        Some(
            lhs.trim()
                .parse::<usize>()
                .with_context(|| format!("无效的起始序号: {lhs}"))?,
        )
    };
    let end = if rhs.trim().is_empty() {
        None
    } else {
        let raw_end = rhs
            .trim()
            .parse::<usize>()
            .with_context(|| format!("无效的结束序号: {rhs}"))?;
        if inclusive_end {
            Some(raw_end)
        } else {
            if raw_end == 0 {
                bail!("--seq-range 半开区间 `{s}` 上界不能为 0");
            }
            Some(raw_end - 1)
        }
    };
    if let (Some(a), Some(b)) = (start, end) {
        if a > b {
            bail!("--seq-range 区间 `{s}` 为空或起始序号大于结束序号");
        }
    }
    Ok((start, end))
}

fn parse_stop_mem(s: &str) -> Result<(u64, usize)> {
    if let Some((a, l)) = s.split_once(':') {
        let addr = parse_u64_hex_or_dec(a.trim())?;
        let len = l
            .trim()
            .parse::<usize>()
            .with_context(|| format!("无效的 --stop-mem 长度: {l}"))?;
        if len == 0 || len > 65536 {
            bail!("--stop-mem 长度必须在 1..=65536 之间");
        }
        Ok((addr, len))
    } else {
        let addr = parse_u64_hex_or_dec(s.trim())?;
        Ok((addr, 8))
    }
}

fn parse_pc_range(s: &str) -> Result<(u64, u64)> {
    let (lhs, rhs) = s.split_once("..").ok_or_else(|| {
        anyhow::anyhow!("无效的 --range 格式 `{s}`（期望 `<start>..<end>`，如 `0x1000..0x2000`）")
    })?;
    let start = parse_u64_hex_or_dec(lhs.trim())?;
    let end = parse_u64_hex_or_dec(rhs.trim())?;
    if start >= end {
        bail!("--range 区间 `{s}` 无效：起始地址必须小于结束地址");
    }
    Ok((start, end))
}

fn open_trace_reader(
    path: &std::path::Path,
    explicit_ext: Option<&std::path::Path>,
    tid: Option<u64>,
) -> Result<TraceReader> {
    let owned_ext;
    let resolved_ext = if let Some(ext) = explicit_ext {
        Some(ext)
    } else if path.is_dir() {
        None
    } else {
        owned_ext = runidbg_arm64_emu_tracer::tracer::resolve_sibling_ext_path(path);
        owned_ext.as_deref()
    };
    let reader = TraceReader::open_with_tid(path, resolved_ext, tid)?;
    Ok(reader)
}

fn default_rtrace_out_for_dir(dir: &std::path::Path) -> PathBuf {
    if let Some(name) = dir.file_name() {
        let mut out_name = name.to_os_string();
        out_name.push(".rtrace");
        if let Some(parent) = dir.parent() {
            if !parent.as_os_str().is_empty() {
                return parent.join(out_name);
            }
        }
        return PathBuf::from(out_name);
    }
    PathBuf::from("trace.rtrace")
}

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn make_temp_slice_dir() -> Result<TempDirGuard> {
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let base = env::temp_dir();
    for attempt in 0u32..1000 {
        let dir = base.join(format!("runidbg-tape-slice-{pid}-{nanos}-{attempt}"));
        match fs::create_dir(&dir) {
            Ok(()) => return Ok(TempDirGuard(dir)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    }
    bail!("无法创建 tape slice 临时目录")
}

fn warn_if_missing_ext(reader: &TraceReader, idx_path: &std::path::Path) {
    if reader.missing_ext_warning() {
        let lvl = reader.recorded_level_name().unwrap_or("full");
        eprintln!(
            "WARN: {} 录制于 {lvl} 级别但未加载到伴生 .ext 文件（扩展事件=0）；请确认同级 .ext 未遗漏或通过 --ext 指定路径",
            idx_path.display()
        );
    }
}

fn print_usage() {
    let compiled_backends = runidbg_arm64_emu_tracer::BackendKind::compiled_names();
    eprintln!(
        "runidbg-arm64-emu-tracer 工具集 (runidbg-cli)\n\
         已编译执行后端: {compiled_backends}（Trace / GDB 模式仅支持 unicorn，其余后端仅限仿真模式）\n\
         全局选项 (置于子命令之前):\n\
           [--log-level <trace|debug|info|warn|error>] [--log-format <compact|json>]\n\
         用法:\n\
           runidbg-cli run [--freeze-layout] <script.js> [-- <args...>]                       运行 QuickJS 仿真脚本（--freeze-layout 隔离宿主分配，稳定 guest 堆地址）\n\
           runidbg-cli serve <script.js> [--listen 127.0.0.1:8080] [--workers 1|auto]         启动异步 HTTP/JSON-RPC 2.0 服务\n\
                     [--max-queue 1024] [--timeout-ms 30000] [--max-insns 0]\n\
                     [--allow-reload] [--allow-eval] [-- <args...>]\n\
           runidbg-cli mcp [--script <init.js>] [--cwd <dir>] [--http 127.0.0.1:8090]         启动 Code Mode MCP 服务端 (search_api + execute, stdio / HTTP)\n\
           runidbg-cli debug <lib.so> <symbol|0xaddr> [--listen 127.0.0.1:1234] [--pkg PKG]   启动 GDB RSP 远程调试服务端（仅 Unicorn）\n\
           runidbg-cli debug --tape <file.rtape> [--checkpoint <idx|label>] [sym|0xaddr]      从 .rtape 磁带启动 GDB RSP（含二期 EVENT_LOG 时自动开启 rs/rc/watch 时间旅行调试）\n\
           runidbg-cli tape info <file.rtape>                                                 查看 .rtape 磁带检查点、时间轴事件与压缩统计\n\
           runidbg-cli tape slice <file.rtape> [--start <N>] [--end <M>] [--level fast|reg_delta|full] [--simd] [--per-thread]\n\
                     [--range <start>..<end>]... [--out <dir|file.rtrace>] [--json]           从二期 .rtape 时间轴按需提取精确 Trace 切片（.rtrace 自动打包）\n\
           runidbg-cli threads <path> [--json]                                                列出多线程目录 / .rtrace v2/v1 / .idx 中的全部可用线程\n\
           runidbg-cli asm \"<insns>\" [--pc <hex>]                                             使用内置 good64 汇编器将 ARM64 汇编转为机器码并反汇编校验\n\
           runidbg-cli init-types [dir]                                                       生成 runidbg.d.ts 类型声明\n\
           runidbg-cli dump <trace.idx> [--ext <trace.ext>] [--tid <tid>] [--base <hex>] [--elf <lib.so[@base]>] [--opcode] [--seq-range <start>..<end>] [--skip N] [--limit N]\n\
           runidbg-cli search|find <trace.idx> [--ext <trace.ext>] [--tid <tid>] [--base <hex>] [--elf <lib.so[@base]>] [--opcode] [--val <hex>] [--addr <hex> [--len N]] [--pc <hex>]\n\
                     [--ascii <text>] [--bytes <hex>] [--seq-range <start>..<end>] [--only-writes|--only-reads] [--no-hle] [--limit N]\n\
           runidbg-cli strings <trace.idx> [--ext <trace.ext>] [--tid <tid>] [--base <hex>] [--elf <lib.so[@base]>] [--min-len N] [--max-len N]\n\
                     [--seq-range <start>..<end>] [--only-writes|--only-reads] [--final-only] [--dedup-addr] [--no-hle] [--utf16] [--filter <text>] [--sort seq|hits|len] [--limit N] [--json]\n\
           runidbg-cli funcs <trace.idx> [--ext <trace.ext>] [--tid <tid>] [--base <hex>] [--elf <lib.so[@base]>] [--seq-range <start>..<end>]\n\
                     [--min-calls N] [--min-insns N] [--sort insns|calls|seq|addr] [--limit|--top N]\n\
           runidbg-cli regs <trace.idx|.rtrace> --at <seq> [--ext <trace.ext>] [--tid <tid>] [--base <hex>] [--elf <lib.so[@base]>] [--json]\n\
           runidbg-cli mem <trace.idx> --addr <hex> --len <N> [--at <seq>] [--ext <trace.ext>] [--tid <tid>] [--hex|--hexdump|--out <file.bin>]\n\
           runidbg-cli diff <a.idx> <b.idx> [--ext-a <a.ext>] [--ext-b <b.ext>] [--tid-a <tid>] [--tid-b <tid>] [--base <hex>] [--limit N]\n\
                     [--target-addr <hex> [--len N] [--max-insns N]]\n\
           runidbg-cli batch-diff <dir-or-traces...> [--tid <tid>] [--pc <+0xoff|lib+0xoff|0xaddr>] [--buf <x0:x1|x0:64>] [--input|--output] [--len N] [--exact-len N] [--json]\n\
           runidbg-cli triage <dir-or-traces...> [--tid <tid>] [--base <hex>] [--elf <lib.so[@base]>] [--top N] [--json]\n\
           runidbg-cli taint <trace.idx> [--ext <trace.ext>] [--tid <tid>] [--mode <forward|backward>] (--addr <hex> [--len N] | --reg <x0>)\n\
                     [--at <idx>] [--from-seq <idx>] [--stop-at-pc <hex>] [--stop-mem <hex[:len]>] [--max-insns N] [--limit N] [--base <hex>] [--no-mem-index] [--track-sp] [--json]\n\
           runidbg-cli decompile <trace.idx> [--ext <trace.ext>] [--tid <tid>] (--addr <hex> [--len N] | --reg <x0>)\n\
                     [--at <idx>] [--from-seq <idx>] [--stop-at-pc <hex>] [--stop-mem <hex[:len]>] [--fold-rodata] [--elf <so>[@base]] [--base <hex>] [--verify-trace <ref.rtrace>] [--fn <name>] [--no-simplify] [--smt2] [--out <slice.c>]\n\
           runidbg-cli vm <trace.idx> [--ext <trace.ext>] [--tid <tid>] [--dispatcher <hex>] [--merge-by-bcmem] [--bc-reg <x23>] [--bc-deref]\n\
                     [--bc-addr <hex>] [--base-reg <x25>] [--reg-count 32] [--reg-size 8]\n\
                     [--layout <op_lsb:w,f0_lsb[:w],...>] [--min-handlers N] [--min-dispatches N] [--seq-range <start>..<end>] [--base <hex>] [--elf <lib.so[@base]>] [--limit N] [--max-insns N] [--json]\n\
           runidbg-cli stats <trace.idx> [--tid <tid>] [--base <hex>] [--elf <lib.so[@base]>] [--top N] [--json]\n\
           runidbg-cli calltree <trace.idx> [--tid <tid>] [--base <hex>] [--elf <lib.so[@base]>] [--max-depth N] [--min-insns N] [--json]\n\
           runidbg-cli crypto-scan <trace.idx> [--ext <trace.ext>] [--tid <tid>] [--base <hex>] [--elf <lib.so[@base]>] [--json]\n\
           runidbg-cli export-ida <trace.idx|.rtrace> [--tid <tid>] [--base <hex>] [--out <script.py>]\n\
           runidbg-cli export-bn  <trace.idx|.rtrace> [--tid <tid>] [--base <hex>] [--out <script.py>]\n\
           runidbg-cli pack <trace.idx|thread-dir> [--ext <trace.ext>|--no-ext] [--out <out.rtrace>] [--base <hex>] [--note <text>] [--level <0..9>]\n\
           runidbg-cli unpack <file.rtrace> [--out-dir <dir>] [--stem <name>] [--force] [--info]\n\
         说明: 全部离线子命令均支持直接读取单文件压缩 `.rtrace` (v1/v2) 归档及多线程 Trace 目录（通过 `--tid <tid>` 选择线程，无需手动解包）。\n\
         Trace 级别说明（JS `emu.trace.start({{ level, capacity }})`）:\n\
           fast      仅记录 PC/Opcode（无 .ext）\n\
           reg_delta 记录 PC/Opcode + 寄存器增量（默认，无内存 .ext）\n\
           full      记录指令 + 寄存器增量 + 访存 R/W + HLE memcpy/memset/malloc/free（唯一产出 .ext，供 taint/search --addr/--bytes 使用）"
    );
}

#[cfg(feature = "js")]
fn run_js_command(args: &[String]) -> Result<()> {
    let mut freeze_layout = false;
    let mut script_path: Option<PathBuf> = None;
    let mut script_args: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--" {
            script_args.extend_from_slice(&args[i + 1..]);
            break;
        }
        if arg == "--freeze-layout" && script_path.is_none() {
            freeze_layout = true;
            i += 1;
            continue;
        }
        if script_path.is_none() {
            if arg.starts_with("--") {
                bail!("run 未知选项: {arg}（支持 --freeze-layout）");
            }
            script_path = Some(PathBuf::from(arg));
            i += 1;
            continue;
        }
        if arg == "--freeze-layout" && script_args.is_empty() {
            freeze_layout = true;
            i += 1;
            continue;
        }
        script_args.push(args[i].clone());
        i += 1;
    }
    let Some(script_path) = script_path else {
        bail!("用法: runidbg-cli run [--freeze-layout] <script.js> [-- <args...>]");
    };
    runidbg_arm64_emu_tracer::script::JsRunner::run_file_with_freeze_layout(
        &script_path,
        &script_args,
        freeze_layout,
    )?;
    Ok(())
}

#[cfg(not(feature = "js"))]
fn run_js_command(_args: &[String]) -> Result<()> {
    bail!("当前构建未启用 QuickJS 脚本引擎，请使用默认 features 或 `--features js` 重新编译")
}

#[cfg(feature = "rpc")]
fn serve_rpc_command(args: &[String]) -> Result<()> {
    if args.is_empty() {
        bail!(
            "用法: runidbg-cli serve <script.js> [--listen 127.0.0.1:8080] [--workers 1|auto] [--max-queue 1024] [--timeout-ms 30000] [--max-insns 0] [--allow-reload] [--allow-eval] [-- <args...>]"
        );
    }
    let script_path = PathBuf::from(&args[0]);
    let mut cfg = runidbg_arm64_emu_tracer::script::rpc::RpcServerConfig::default();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--listen" if i + 1 < args.len() => {
                cfg.listen_addr = args[i + 1].clone();
                i += 2;
            }
            "--workers" if i + 1 < args.len() => {
                let raw = args[i + 1].as_str();
                cfg.workers = if raw.eq_ignore_ascii_case("auto") {
                    std::thread::available_parallelism()
                        .map(std::num::NonZeroUsize::get)
                        .unwrap_or(1)
                } else {
                    raw.parse::<usize>()
                        .with_context(|| format!("无效的 --workers 值: {raw}"))?
                        .max(1)
                };
                i += 2;
            }
            "--max-queue" if i + 1 < args.len() => {
                cfg.max_queue = args[i + 1]
                    .parse::<usize>()
                    .with_context(|| format!("无效的 --max-queue 值: {}", args[i + 1]))?
                    .max(1);
                i += 2;
            }
            "--timeout-ms" if i + 1 < args.len() => {
                cfg.timeout_ms = args[i + 1]
                    .parse::<u64>()
                    .with_context(|| format!("无效的 --timeout-ms 值: {}", args[i + 1]))?;
                i += 2;
            }
            "--max-insns" if i + 1 < args.len() => {
                cfg.max_instructions = args[i + 1]
                    .parse::<usize>()
                    .with_context(|| format!("无效的 --max-insns 值: {}", args[i + 1]))?;
                i += 2;
            }
            "--allow-eval" => {
                cfg.allow_eval = true;
                i += 1;
            }
            "--allow-reload" => {
                cfg.allow_reload = true;
                i += 1;
            }
            "--" => {
                cfg.cli_args = args[i + 1..].to_vec();
                break;
            }
            other => bail!("serve 未知参数: {other}"),
        }
    }
    let handle = runidbg_arm64_emu_tracer::script::rpc::start_rpc_server(
        runidbg_arm64_emu_tracer::script::rpc::RpcSource::File(script_path),
        cfg,
    )?;
    eprintln!(
        "[runidbg-rpc] 已监听 http://{} | workers={} (GET /health, GET /metrics, POST /call/<method>, POST /rpc)",
        handle.local_addr(),
        handle.workers()
    );
    handle.wait();
    Ok(())
}

#[cfg(not(feature = "rpc"))]
fn serve_rpc_command(_args: &[String]) -> Result<()> {
    bail!("当前构建未启用 RPC 服务，请使用默认 features 或 `--features rpc` 重新编译")
}

#[cfg(feature = "mcp")]
fn mcp_command(args: &[String]) -> Result<()> {
    let mut init_script: Option<PathBuf> = None;
    let mut cwd: Option<PathBuf> = None;
    let mut http_addr: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "用法: runidbg-cli mcp [--script <init.js>] [--cwd <dir>] [--http 127.0.0.1:8090]\n\
                     启动 Code Mode MCP 服务端（仅暴露 `search_api` 与 `execute` 两个工具，支持 stdio 与 Streamable HTTP POST /mcp）。\n\
                       --script <init.js>       启动及 reset 时预加载的 QuickJS 初始化脚本\n\
                       --cwd <dir>              设置 MCP 工作目录（暴露为 JS 全局 `cwd`，并作为 `require()` 基准目录）\n\
                       --http <host:port>       以 Streamable HTTP (POST /mcp) 模式监听，省略则使用 stdio"
                );
                return Ok(());
            }
            "--script" if i + 1 < args.len() => {
                init_script = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--cwd" if i + 1 < args.len() => {
                cwd = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--http" if i + 1 < args.len() => {
                http_addr = Some(args[i + 1].clone());
                i += 2;
            }
            other => bail!("mcp 未知参数: {other}"),
        }
    }
    let base_dir = cwd.unwrap_or_else(|| env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    if let Some(addr) = http_addr {
        #[cfg(feature = "rpc")]
        {
            let handle = runidbg_arm64_emu_tracer::script::mcp::start_mcp_http_server(
                &addr,
                &base_dir,
                init_script.as_deref(),
            )?;
            eprintln!(
                "[runidbg-mcp] Code Mode (search_api + execute) Streamable HTTP 已监听 http://{}/mcp",
                handle.local_addr()
            );
            handle.wait();
            return Ok(());
        }
        #[cfg(not(feature = "rpc"))]
        {
            let _ = addr;
            bail!("HTTP MCP 模式需要同时启用 `rpc` feature");
        }
    }
    let mut server =
        runidbg_arm64_emu_tracer::script::mcp::McpServer::new(&base_dir, init_script.as_deref())?;
    server.run_stdio()
}

#[cfg(not(feature = "mcp"))]
fn mcp_command(_args: &[String]) -> Result<()> {
    bail!("当前构建未启用 MCP 服务，请使用默认 features 或 `--features mcp` 重新编译")
}

fn asm_command(args: &[String]) -> Result<()> {
    let mut source_parts: Vec<String> = Vec::new();
    let mut pc: u64 = 0;
    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "-h" || arg == "--help" {
            println!("用法: runidbg-cli asm \"mov x0, #1; ret\" [--pc 0x40001000]");
            return Ok(());
        } else if arg == "--pc" || arg == "--addr" {
            let val = take_flag_value(args, &mut i, "asm", arg)?;
            pc = parse_u64_hex_or_dec(val)?;
        } else if let Some(val) = arg
            .strip_prefix("--pc=")
            .or_else(|| arg.strip_prefix("--addr="))
        {
            pc = parse_u64_hex_or_dec(val)?;
            i += 1;
        } else if arg.starts_with("--") {
            bail!("runidbg-cli asm: 未知选项 '{arg}'（支持 --pc / --addr / --help）");
        } else {
            source_parts.push(arg.to_string());
            i += 1;
        }
    }
    if source_parts.is_empty() {
        bail!("用法: runidbg-cli asm \"mov x0, #1; ret\" [--pc 0x40001000]");
    }
    let src = source_parts.join(" ");
    let bytes = runidbg_arm64_emu_tracer::good64::assemble(&src, pc)?;
    let hex = bytes
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<Vec<_>>()
        .join(" ");
    println!("bytes ({}) : {hex}", bytes.len());
    let (chunks, rem) = bytes.as_chunks::<4>();
    for (idx, chunk) in chunks.iter().enumerate() {
        let cur_pc = pc.wrapping_add((idx * 4) as u64);
        let word = u32::from_le_bytes(*chunk);
        let dis = bad64::decode(word, cur_pc)
            .map(|ins| ins.to_string())
            .unwrap_or_else(|_| format!(".word 0x{word:08x}"));
        println!("  0x{cur_pc:016x}: {word:08x}  {dis}");
    }
    if !rem.is_empty() {
        let rem_pc = pc.wrapping_add((chunks.len() * 4) as u64);
        let rem_hex = rem
            .iter()
            .map(|b| format!("0x{b:02x}"))
            .collect::<Vec<_>>()
            .join(", ");
        println!("  0x{rem_pc:016x}: .byte {rem_hex}");
    }
    Ok(())
}

#[cfg(feature = "js")]
fn init_types_command(args: &[String]) -> Result<()> {
    let dir = args
        .first()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    let out = runidbg_arm64_emu_tracer::script::write_type_definitions(&dir)?;
    println!("已生成 TypeScript 类型声明: {}", out.display());
    Ok(())
}

#[cfg(not(feature = "js"))]
fn init_types_command(_args: &[String]) -> Result<()> {
    bail!("当前构建未启用 QuickJS 脚本引擎，请使用默认 features 或 `--features js` 重新编译")
}

fn tape_command(args: &[String]) -> Result<()> {
    let usage = "用法:\n  runidbg-cli tape info <file.rtape>\n  runidbg-cli tape slice <file.rtape> [--start <N>] [--end <M>] [--level fast|reg_delta|full] [--simd] [--per-thread] [--range <start>..<end>]... [--out <dir|file.rtrace>] [--json]";
    if args.is_empty() {
        bail!("{usage}");
    }
    match args[0].as_str() {
        "-h" | "--help" => {
            eprintln!("{usage}");
            return Ok(());
        }
        "slice" => return tape_slice_command(&args[1..]),
        "info" => {}
        _ => bail!("{usage}"),
    }
    if args.len() != 2 {
        bail!("用法: runidbg-cli tape info <file.rtape>");
    }
    let path = PathBuf::from(&args[1]);
    let summary = runidbg_arm64_emu_tracer::Tape::inspect_file(&path)?;
    println!(
        "RTAPE v{} | 文件: {} | 总大小: {:.2} KB ({} bytes) | 检查点数: {}",
        summary.version,
        path.display(),
        summary.file_size as f64 / 1024.0,
        summary.file_size,
        summary.checkpoints.len()
    );
    println!(
        "{:<4} {:<20} {:<6} {:<11} {:>9} {:>7} {:>6} {:>7} {:>10} {:>10}  MODULES",
        "IDX", "LABEL", "TYPE", "BACKEND", "INSN", "PAGES", "ZERO", "UNMAP", "COMP(KB)", "RAW(KB)"
    );
    for cp in &summary.checkpoints {
        let kind = if cp.is_delta { "DELTA" } else { "BASE" };
        println!(
            "{:<4} {:<20} {:<6} {:<11} {:>9} {:>7} {:>6} {:>7} {:>10.1} {:>10.1}  {}",
            cp.index,
            cp.label,
            kind,
            cp.source_backend,
            cp.insn_count,
            cp.stored_pages,
            cp.zeroed_pages,
            cp.removed_pages,
            cp.compressed_bytes as f64 / 1024.0,
            cp.uncompressed_bytes as f64 / 1024.0,
            cp.modules.join(", ")
        );
    }
    if let Some(tl) = &summary.timeline {
        let bms: Vec<String> = tl
            .bookmarks
            .iter()
            .map(|(ins, l)| format!("{l}@{ins}"))
            .collect();
        println!(
            "TIMELINE | 指令区间: {}..{} | 关键帧间隔: {} | 事件数: {} (clock={}, jni={}, hook={}, host_files={}) | 书签: [{}]",
            tl.start_insn,
            tl.end_insn,
            tl.keyframe_interval,
            tl.event_count,
            tl.clock_events,
            tl.jni_events,
            tl.hook_events,
            tl.host_file_count,
            bms.join(", ")
        );
    }
    Ok(())
}

fn tape_slice_command(args: &[String]) -> Result<()> {
    let usage = "用法: runidbg-cli tape slice <file.rtape> [--start <N>] [--end <M>] [--level fast|reg_delta|full] [--simd] [--per-thread] [--range <start>..<end>]... [--out <dir|file.rtrace>] [--json]";
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help") {
        if args.is_empty() {
            bail!("{usage}");
        }
        eprintln!("{usage}");
        return Ok(());
    }
    let tape_path = PathBuf::from(&args[0]);
    let mut start_opt: Option<u64> = None;
    let mut end_opt: Option<u64> = None;
    let mut level = runidbg_arm64_emu_tracer::tracer::TraceLevel::Full;
    let mut level_name = "full";
    let mut trace_simd = false;
    let mut per_thread = false;
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    let mut out_path: Option<PathBuf> = None;
    let mut json_out = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--start" => {
                let v = take_flag_value(args, &mut i, "tape slice", "--start")?;
                start_opt = Some(parse_u64_hex_or_dec(v)?);
            }
            "--end" => {
                let v = take_flag_value(args, &mut i, "tape slice", "--end")?;
                end_opt = Some(parse_u64_hex_or_dec(v)?);
            }
            "--level" => {
                let v = take_flag_value(args, &mut i, "tape slice", "--level")?;
                match v.to_ascii_lowercase().as_str() {
                    "fast" => {
                        level = runidbg_arm64_emu_tracer::tracer::TraceLevel::Fast;
                        level_name = "fast";
                    }
                    "reg_delta" | "reg" => {
                        level = runidbg_arm64_emu_tracer::tracer::TraceLevel::RegDelta;
                        level_name = "reg_delta";
                    }
                    "full" => {
                        level = runidbg_arm64_emu_tracer::tracer::TraceLevel::Full;
                        level_name = "full";
                    }
                    other => {
                        bail!("tape slice 无效的 --level 值 `{other}`（支持 fast|reg_delta|full）")
                    }
                }
            }
            "--simd" => {
                trace_simd = true;
                i += 1;
            }
            "--per-thread" => {
                per_thread = true;
                i += 1;
            }
            "--range" => {
                let v = take_flag_value(args, &mut i, "tape slice", "--range")?;
                ranges.push(parse_pc_range(v)?);
            }
            "--out" | "-o" => {
                let flag = args[i].as_str();
                out_path = Some(PathBuf::from(take_flag_value(
                    args,
                    &mut i,
                    "tape slice",
                    flag,
                )?));
            }
            "--json" => {
                json_out = true;
                i += 1;
            }
            other => bail!("tape slice 未知参数: {other}"),
        }
    }

    let tape = runidbg_arm64_emu_tracer::Tape::load_file(&tape_path)?;
    if !tape.has_time_travel() {
        bail!(
            "{} 不包含二期时间旅行 EVENT_LOG，无法执行 tape slice",
            tape_path.display()
        );
    }
    let mut player = runidbg_arm64_emu_tracer::TimeTravelPlayer::from_tape(tape)?;
    let start = start_opt.unwrap_or_else(|| player.start_insn());
    let end = end_opt.unwrap_or_else(|| player.total_insns());
    if start > end {
        bail!("tape slice 区间非法: --start ({start}) > --end ({end})");
    }

    let filter = if ranges.is_empty() {
        None
    } else {
        let mut f = runidbg_arm64_emu_tracer::tracer::TraceFilter::new();
        for &(r_start, r_end) in &ranges {
            f.allow_range(r_start, r_end);
        }
        Some(f)
    };
    let slice_opts = runidbg_arm64_emu_tracer::TraceSliceOptions {
        level,
        filter,
        trace_simd,
    };
    let final_out = out_path.unwrap_or_else(|| PathBuf::from(format!("./slice_{start}_{end}")));
    let pack_rtrace = final_out
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("rtrace"));

    if pack_rtrace {
        if let Some(parent) = final_out.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let tmp_guard = make_temp_slice_dir()?;
        let pack_opts = runidbg_arm64_emu_tracer::tracer::TraceArchivePackOptions::default();
        if per_thread {
            let summary =
                player.trace_slice_per_thread_to_dir(start, end, &slice_opts, &tmp_guard.0)?;
            let archive_info = runidbg_arm64_emu_tracer::tracer::TraceArchive::pack_thread_dir(
                &summary.out_dir,
                &final_out,
                &pack_opts,
            )?;
            drop(tmp_guard);
            if json_out {
                let threads_json: Vec<String> = archive_info
                    .threads
                    .iter()
                    .map(|t| {
                        format!(
                            "{{\"tid\":{},\"insns\":{},\"ext_records\":{},\"idx_raw_bytes\":{},\"idx_comp_bytes\":{},\"ext_raw_bytes\":{},\"ext_comp_bytes\":{}}}",
                            t.tid,
                            t.total_insns,
                            t.ext_records,
                            t.idx_raw_len,
                            t.idx_comp_len,
                            t.ext_raw_len,
                            t.ext_comp_len
                        )
                    })
                    .collect();
                println!(
                    "{{\"tape\":{},\"start_insn\":{},\"end_insn\":{},\"level\":{},\"simd\":{},\"per_thread\":true,\"packed\":true,\"out\":{},\"archive_path\":{},\"recorded_insns\":{},\"ext_records\":{},\"archive_bytes\":{},\"raw_bytes\":{},\"ratio_percent\":{:.2},\"threads\":[{}]}}",
                    json_str(&tape_path.display().to_string()),
                    summary.start_insn,
                    summary.end_insn,
                    json_str(level_name),
                    trace_simd,
                    json_str(&final_out.display().to_string()),
                    json_str(&final_out.display().to_string()),
                    archive_info.idx_insns,
                    archive_info.ext_events,
                    archive_info.archive_file_len,
                    archive_info.total_raw_bytes(),
                    archive_info.ratio_percent(),
                    threads_json.join(","),
                );
            } else {
                println!(
                    "已从 {} 提取多线程切片 [{}..{}) (level={level_name}, simd={trace_simd}) 并打包到 {}",
                    tape_path.display(),
                    summary.start_insn,
                    summary.end_insn,
                    final_out.display()
                );
                print!("{}", archive_info.format_summary());
            }
        } else {
            let summary =
                player.trace_slice_to_dir_with_options(start, end, &slice_opts, &tmp_guard.0)?;
            let archive_info = runidbg_arm64_emu_tracer::tracer::TraceArchive::pack(
                &summary.idx_path,
                summary.ext_path.as_deref(),
                &final_out,
                &pack_opts,
            )?;
            drop(tmp_guard);
            if json_out {
                println!(
                    "{{\"tape\":{},\"start_insn\":{},\"end_insn\":{},\"level\":{},\"simd\":{},\"per_thread\":false,\"packed\":true,\"out\":{},\"archive_path\":{},\"recorded_insns\":{},\"ext_records\":{},\"archive_bytes\":{},\"raw_bytes\":{},\"ratio_percent\":{:.2}}}",
                    json_str(&tape_path.display().to_string()),
                    summary.start_insn,
                    summary.end_insn,
                    json_str(level_name),
                    trace_simd,
                    json_str(&final_out.display().to_string()),
                    json_str(&final_out.display().to_string()),
                    summary.recorded_insns,
                    summary.ext_records,
                    archive_info.archive_file_len,
                    archive_info.total_raw_bytes(),
                    archive_info.ratio_percent(),
                );
            } else {
                println!(
                    "已从 {} 提取切片 [{}..{}) (level={level_name}, simd={trace_simd}) 并打包到 {}",
                    tape_path.display(),
                    summary.start_insn,
                    summary.end_insn,
                    final_out.display()
                );
                print!("{}", archive_info.format_summary());
            }
        }
        return Ok(());
    }

    if per_thread {
        let summary = player.trace_slice_per_thread_to_dir(start, end, &slice_opts, &final_out)?;
        let total_recorded: u64 = summary.threads.iter().map(|t| t.recorded_insns).sum();
        let total_ext: u64 = summary.threads.iter().map(|t| t.ext_records).sum();
        if json_out {
            let threads_json: Vec<String> = summary
                .threads
                .iter()
                .map(|t| {
                    let idx_s = t.idx_path.as_ref().map(|p| p.display().to_string());
                    let ext_s = t.ext_path.as_ref().map(|p| p.display().to_string());
                    format!(
                        "{{\"tid\":{},\"total_insns\":{},\"recorded_insns\":{},\"ext_records\":{},\"idx_path\":{},\"ext_path\":{}}}",
                        t.tid,
                        t.total_insns,
                        t.recorded_insns,
                        t.ext_records,
                        json_opt_str(idx_s.as_deref()),
                        json_opt_str(ext_s.as_deref()),
                    )
                })
                .collect();
            println!(
                "{{\"tape\":{},\"start_insn\":{},\"end_insn\":{},\"level\":{},\"simd\":{},\"per_thread\":true,\"packed\":false,\"out\":{},\"out_dir\":{},\"recorded_insns\":{},\"ext_records\":{},\"threads\":[{}]}}",
                json_str(&tape_path.display().to_string()),
                summary.start_insn,
                summary.end_insn,
                json_str(level_name),
                trace_simd,
                json_str(&summary.out_dir.display().to_string()),
                json_str(&summary.out_dir.display().to_string()),
                total_recorded,
                total_ext,
                threads_json.join(","),
            );
        } else {
            println!(
                "已从 {} 提取多线程切片 [{}..{}) (level={level_name}, simd={trace_simd}) -> {} (共 {} 个线程, 指令={}, 扩展={})",
                tape_path.display(),
                summary.start_insn,
                summary.end_insn,
                summary.out_dir.display(),
                summary.threads.len(),
                total_recorded,
                total_ext
            );
            for t in &summary.threads {
                println!(
                    "  tid={:<8} insns={:<10} ext_records={:<10} idx={}",
                    t.tid,
                    t.recorded_insns,
                    t.ext_records,
                    t.idx_path
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| "-".to_string())
                );
            }
        }
    } else {
        let summary =
            player.trace_slice_to_dir_with_options(start, end, &slice_opts, &final_out)?;
        if json_out {
            let ext_s = summary.ext_path.as_ref().map(|p| p.display().to_string());
            println!(
                "{{\"tape\":{},\"start_insn\":{},\"end_insn\":{},\"level\":{},\"simd\":{},\"per_thread\":false,\"packed\":false,\"out\":{},\"idx_path\":{},\"ext_path\":{},\"recorded_insns\":{},\"ext_records\":{}}}",
                json_str(&tape_path.display().to_string()),
                summary.start_insn,
                summary.end_insn,
                json_str(level_name),
                trace_simd,
                json_str(&final_out.display().to_string()),
                json_str(&summary.idx_path.display().to_string()),
                json_opt_str(ext_s.as_deref()),
                summary.recorded_insns,
                summary.ext_records,
            );
        } else {
            println!(
                "已从 {} 提取切片 [{}..{}) (level={level_name}, simd={trace_simd}) -> {}",
                tape_path.display(),
                summary.start_insn,
                summary.end_insn,
                summary.idx_path.display()
            );
            if let Some(ref ep) = summary.ext_path {
                println!("  .ext -> {}", ep.display());
            }
            println!(
                "  记录指令: {} 条 | 扩展事件: {} 条",
                summary.recorded_insns, summary.ext_records
            );
        }
    }
    Ok(())
}

fn threads_command(args: &[String]) -> Result<()> {
    let usage = "用法: runidbg-cli threads <path> [--json]";
    if args.is_empty() {
        bail!("{usage}");
    }
    let mut path: Option<PathBuf> = None;
    let mut json_out = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                eprintln!("{usage}");
                return Ok(());
            }
            "--json" => {
                json_out = true;
                i += 1;
            }
            other if other.starts_with("--") => bail!("threads 未知参数: {other}"),
            other => {
                if path.is_some() {
                    bail!("threads 仅接受一个路径参数，多余参数: {other}");
                }
                path = Some(PathBuf::from(other));
                i += 1;
            }
        }
    }
    let Some(path) = path else {
        bail!("{usage}");
    };
    let threads = TraceReader::list_threads(&path)?;
    if json_out {
        let items: Vec<String> = threads
            .iter()
            .map(|t| {
                let idx_s = t.idx_path.as_ref().map(|p| p.display().to_string());
                let ext_s = t.ext_path.as_ref().map(|p| p.display().to_string());
                format!(
                    "{{\"tid\":{},\"total_insns\":{},\"has_ext\":{},\"idx_path\":{},\"ext_path\":{}}}",
                    t.tid,
                    t.total_insns,
                    t.has_ext,
                    json_opt_str(idx_s.as_deref()),
                    json_opt_str(ext_s.as_deref()),
                )
            })
            .collect();
        println!(
            "{{\"path\":{},\"count\":{},\"threads\":[{}]}}",
            json_str(&path.display().to_string()),
            threads.len(),
            items.join(","),
        );
    } else {
        println!(
            "# Trace 线程列表: {} | 共 {} 个线程",
            path.display(),
            threads.len()
        );
        println!("  {:<10} {:>12} {:<7}  IDX / EXT", "TID", "INSNS", "EXT");
        for t in &threads {
            let loc = match (&t.idx_path, &t.ext_path) {
                (Some(idx), Some(ext)) => format!("{} ({})", idx.display(), ext.display()),
                (Some(idx), None) => idx.display().to_string(),
                (None, _) => "(archive)".to_string(),
            };
            println!(
                "  {:<10} {:>12} {:<7}  {}",
                t.tid,
                t.total_insns,
                if t.has_ext { "yes" } else { "no" },
                loc
            );
        }
    }
    Ok(())
}

fn take_flag_value<'a>(
    args: &'a [String],
    i: &mut usize,
    cmd: &str,
    flag: &str,
) -> Result<&'a str> {
    if *i + 1 >= args.len() || args[*i + 1].starts_with("--") {
        bail!("{cmd} 参数 `{flag}` 缺少参数值");
    }
    let val = args[*i + 1].as_str();
    *i += 2;
    Ok(val)
}

/// 自由文本参数读取（允许搜索串以 `--` 开头，例如 `--filter "-----BEGIN"` 或 `--ascii "--boundary"`）
fn take_raw_flag_value<'a>(
    args: &'a [String],
    i: &mut usize,
    cmd: &str,
    flag: &str,
) -> Result<&'a str> {
    if *i + 1 >= args.len() {
        bail!("{cmd} 参数 `{flag}` 缺少参数值");
    }
    let val = args[*i + 1].as_str();
    *i += 2;
    Ok(val)
}

fn debug_gdb_command(args: &[String]) -> Result<()> {
    if args.is_empty() {
        bail!(
            "用法:\n  runidbg-cli debug <lib.so> <symbol|0xaddr> [--listen 127.0.0.1:1234] [--pkg com.example.app]\n  runidbg-cli debug --tape <file.rtape> [--checkpoint <idx|label>] [<symbol|0xaddr>] [--listen 127.0.0.1:1234]"
        );
    }
    let mut listen_addr = "127.0.0.1:1234".to_string();
    let mut pkg: Option<String> = None;
    let mut tape_path: Option<PathBuf> = None;
    let mut checkpoint_sel: Option<runidbg_arm64_emu_tracer::TapeSelector> = None;
    let mut positional: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--listen" => {
                listen_addr = take_flag_value(args, &mut i, "debug", "--listen")?.to_string();
            }
            "--pkg" => {
                pkg = Some(take_flag_value(args, &mut i, "debug", "--pkg")?.to_string());
            }
            "--tape" => {
                tape_path = Some(PathBuf::from(take_flag_value(
                    args, &mut i, "debug", "--tape",
                )?));
            }
            "--checkpoint" => {
                let raw = take_flag_value(args, &mut i, "debug", "--checkpoint")?;
                checkpoint_sel = Some(runidbg_arm64_emu_tracer::TapeSelector::parse(raw));
            }
            "--backend" => {
                let raw = take_flag_value(args, &mut i, "debug", "--backend")?;
                let kind: runidbg_arm64_emu_tracer::BackendKind = raw.parse()?;
                if !kind.supports_gdb() {
                    bail!("GDB 调试模式仅支持 `unicorn` 后端，后端 `{kind}` 仅限仿真模式使用");
                }
            }
            other if other.starts_with("--") => bail!("debug 未知参数: {other}"),
            other => {
                positional.push(other.to_string());
                i += 1;
            }
        }
    }

    if let Some(tape) = tape_path {
        if positional.len() > 1 {
            bail!(
                "debug --tape 最多只接受 1 个目标符号/地址，多余参数: {}",
                positional[1..].join(" ")
            );
        }
        if pkg.is_some() {
            eprintln!("[runidbg-gdb] 警告: --tape 模式沿用磁带内保存的包名，--pkg 参数将被忽略");
        }
        let loaded_tape = runidbg_arm64_emu_tracer::Tape::load_file(&tape)?;
        // 若未显式指定新的目标符号，且该磁带包含二期时间旅行 EVENT_LOG，保持进入时间旅行 GDB 会话（同时支持 --checkpoint / 书签起始定位）
        if positional.is_empty() && loaded_tape.has_time_travel() {
            let checkpoints = loaded_tape.checkpoints();
            let mut player = runidbg_arm64_emu_tracer::TimeTravelPlayer::from_tape(loaded_tape)?;
            if let Some(sel) = checkpoint_sel {
                match sel {
                    runidbg_arm64_emu_tracer::TapeSelector::Latest => {
                        let end = player.total_insns();
                        player.seek_insn(end)?;
                    }
                    runidbg_arm64_emu_tracer::TapeSelector::Index(i) => {
                        let cp = checkpoints.get(i).ok_or_else(|| {
                            anyhow::anyhow!("时间旅行磁带中不存在检查点序号 #{i}")
                        })?;
                        player.seek_insn(cp.insn_count)?;
                    }
                    runidbg_arm64_emu_tracer::TapeSelector::Label(ref lbl) => {
                        if player.seek_bookmark(lbl).is_err() {
                            let cp = checkpoints
                                .iter()
                                .rev()
                                .find(|c| c.label == *lbl)
                                .ok_or_else(|| {
                                    anyhow::anyhow!("时间旅行磁带中未找到书签或检查点标签 `{lbl}`")
                                })?;
                            player.seek_insn(cp.insn_count)?;
                        }
                    }
                }
            }
            eprintln!(
                "[runidbg-gdb] 已打开二期时间旅行磁带 {} (insn={}/{}, {} 关键帧) -> Unicorn GDB Time-Travel (支持 rs/rc/watch/monitor seek)",
                tape.display(),
                player.current_insn(),
                player.total_insns(),
                player.tape().len()
            );
            return runidbg_arm64_emu_tracer::debug::GdbServer::serve_time_travel(
                &mut player,
                &listen_addr,
            );
        }
        let sel = checkpoint_sel.unwrap_or(runidbg_arm64_emu_tracer::TapeSelector::Latest);
        let (mut emu, info) =
            runidbg_arm64_emu_tracer::AndroidEmulator::from_loaded_tape_with_builder(
                &loaded_tape,
                &sel,
                runidbg_arm64_emu_tracer::AndroidEmulator::builder()
                    .backend(runidbg_arm64_emu_tracer::BackendKind::Unicorn),
            )?;
        if let Some(target) = positional.first() {
            let start_pc = if target.starts_with("0x") || target.starts_with("0X") {
                parse_u64_hex_or_dec(target)?
            } else {
                // 逆序查找模块（主业务库位于 DT_NEEDED 依赖之后，优先命中主库符号）
                emu.linker()
                    .all_modules()
                    .iter()
                    .rev()
                    .find_map(|m| m.find_symbol(target).ok())
                    .with_context(|| format!("磁带已加载模块中未找到导出符号: {target}"))?
            };
            eprintln!(
                "[runidbg-gdb] 已从磁带 {} 接力恢复检查点 #{} `{}` (源后端={}, 模块={}) -> Unicorn GDB @ 0x{:016x}",
                tape.display(),
                info.index,
                info.label,
                info.source_backend,
                info.modules.join(", "),
                start_pc
            );
            return runidbg_arm64_emu_tracer::debug::GdbServer::serve(
                &mut emu,
                &listen_addr,
                start_pc,
                &[],
            );
        } else {
            let saved_pc = runidbg_arm64_emu_tracer::CpuBackend::reg_read(
                emu.cpu(),
                unicorn_engine::RegisterARM64::PC,
            )?;
            if saved_pc == 0 || saved_pc == runidbg_arm64_emu_tracer::cpu::RET_MAGIC_ADDR {
                eprintln!(
                    "[runidbg-gdb] 警告: 该检查点保存的 PC 为 0x{saved_pc:016x}（处于函数返回/空闲态）；如需调试指定函数，请补充 <symbol|0xaddr> 参数"
                );
            }
            eprintln!(
                "[runidbg-gdb] 已从磁带 {} 无损恢复检查点 #{} `{}` (源后端={}, 模块={}) -> Unicorn GDB @ 0x{:016x} (保留原 LR/寄存器)",
                tape.display(),
                info.index,
                info.label,
                info.source_backend,
                info.modules.join(", "),
                saved_pc
            );
            return runidbg_arm64_emu_tracer::debug::GdbServer::serve_resume(
                &mut emu,
                &listen_addr,
            );
        }
    }

    if checkpoint_sel.is_some() {
        bail!("--checkpoint 参数仅可与 --tape 配合使用");
    }
    if positional.len() != 2 {
        bail!("用法: runidbg-cli debug <lib.so> <symbol|0xaddr> [--listen 127.0.0.1:1234] [--pkg com.example.app]");
    }
    let so_path = PathBuf::from(&positional[0]);
    let target = positional[1].as_str();
    let mut emu = runidbg_arm64_emu_tracer::AndroidEmulator::builder()
        .package_name(pkg.unwrap_or_else(|| "com.example.app".to_string()))
        .build()?;
    let module = emu.load_library(&so_path)?;
    let start_pc = if target.starts_with("0x") || target.starts_with("0X") {
        parse_u64_hex_or_dec(target)?
    } else {
        module
            .find_symbol(target)
            .with_context(|| format!("未找到导出符号: {target}"))?
    };
    eprintln!(
        "[runidbg-gdb] 已加载 {} (base=0x{:016x}, size=0x{:x})",
        module.name, module.base_addr, module.image_size
    );
    runidbg_arm64_emu_tracer::debug::GdbServer::serve(&mut emu, &listen_addr, start_pc, &[])
}

fn pack_command(args: &[String]) -> Result<()> {
    let usage = "用法: runidbg-cli pack <trace.idx|thread-dir> [--ext <trace.ext>|--no-ext] [--out <out.rtrace>] [--base <hex>] [--note <text>] [--level <0..9>]";
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help") {
        if args.is_empty() {
            bail!("{usage}");
        }
        eprintln!("{usage}");
        return Ok(());
    }
    let idx_path = PathBuf::from(&args[0]);
    let mut ext_path: Option<PathBuf> = None;
    let mut no_ext = false;
    let mut out_path: Option<PathBuf> = None;
    let mut opts = runidbg_arm64_emu_tracer::tracer::TraceArchivePackOptions::default();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ext" => {
                ext_path = Some(PathBuf::from(take_flag_value(
                    args, &mut i, "pack", "--ext",
                )?));
            }
            "--no-ext" => {
                no_ext = true;
                i += 1;
            }
            "--out" | "-o" => {
                let flag = args[i].as_str();
                out_path = Some(PathBuf::from(take_flag_value(args, &mut i, "pack", flag)?));
            }
            "--base" => {
                let v = take_flag_value(args, &mut i, "pack", "--base")?;
                opts.base_addr = parse_u64_hex_or_dec(v)?;
            }
            "--note" => {
                opts.note = Some(take_flag_value(args, &mut i, "pack", "--note")?.to_string());
            }
            "--level" => {
                let v = take_flag_value(args, &mut i, "pack", "--level")?;
                let lvl: u32 = v.parse().context("无效的 --level 值（支持 0..=9）")?;
                if lvl > 9 {
                    bail!("pack --level 必须在 0..=9 之间");
                }
                opts.compression_level = lvl;
            }
            other => bail!("pack 未知参数: {other}"),
        }
    }

    if idx_path.is_dir() {
        if no_ext || ext_path.is_some() {
            bail!("pack 多线程目录模式会自动收集各线程伴生 .ext，不支持 --ext 或 --no-ext");
        }
        let final_out = out_path.unwrap_or_else(|| default_rtrace_out_for_dir(&idx_path));
        if let Some(parent) = final_out.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let info = runidbg_arm64_emu_tracer::tracer::TraceArchive::pack_thread_dir(
            &idx_path, &final_out, &opts,
        )?;
        println!(
            "已打包多线程 Trace 归档 (.rtrace v2, {} 个线程) 到 {}",
            info.threads.len(),
            final_out.display()
        );
        print!("{}", info.format_summary());
        return Ok(());
    }

    if no_ext && ext_path.is_some() {
        bail!("pack 的 --ext 与 --no-ext 互斥，请只提供其中一个");
    }
    if !no_ext && ext_path.is_none() {
        ext_path = runidbg_arm64_emu_tracer::tracer::resolve_sibling_ext_path(&idx_path);
    }
    let final_out = out_path.unwrap_or_else(|| idx_path.with_extension("rtrace"));
    let info = runidbg_arm64_emu_tracer::tracer::TraceArchive::pack(
        &idx_path,
        ext_path.as_deref(),
        &final_out,
        &opts,
    )?;
    println!("已打包单文件 Trace 归档到 {}", final_out.display());
    print!("{}", info.format_summary());
    Ok(())
}

fn unpack_command(args: &[String]) -> Result<()> {
    let usage = "用法: runidbg-cli unpack <file.rtrace> [--out-dir <dir>] [--stem <name>] [--force] [--info]";
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help") {
        if args.is_empty() {
            bail!("{usage}");
        }
        eprintln!("{usage}");
        return Ok(());
    }
    let archive_path = PathBuf::from(&args[0]);
    let mut out_dir: Option<PathBuf> = None;
    let mut stem: Option<String> = None;
    let mut force = false;
    let mut info_only = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--out-dir" | "-o" => {
                let flag = args[i].as_str();
                out_dir = Some(PathBuf::from(take_flag_value(
                    args, &mut i, "unpack", flag,
                )?));
            }
            "--stem" => {
                stem = Some(take_flag_value(args, &mut i, "unpack", "--stem")?.to_string());
            }
            "--force" | "-f" => {
                force = true;
                i += 1;
            }
            "--info" => {
                info_only = true;
                i += 1;
            }
            other => bail!("unpack 未知参数: {other}"),
        }
    }

    if info_only {
        let info = runidbg_arm64_emu_tracer::tracer::TraceArchive::inspect(&archive_path)?;
        print!("{}", info.format_summary());
        if info.is_multi_thread {
            println!("  multi_thread: true ({} 个线程)", info.threads.len());
            for t in &info.threads {
                println!(
                    "    tid={:<8} insns={:<10} ext_records={}",
                    t.tid, t.total_insns, t.ext_records
                );
            }
        }
        return Ok(());
    }
    let dir = if let Some(d) = out_dir {
        d
    } else {
        let parent = archive_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."));
        if runidbg_arm64_emu_tracer::tracer::TraceArchive::inspect(&archive_path)
            .is_ok_and(|info| info.is_multi_thread)
        {
            let dir_name = archive_path
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| !matches!(*s, "" | "." | ".."))
                .unwrap_or("unpacked_trace");
            parent.join(dir_name)
        } else {
            parent
        }
    };
    let res = runidbg_arm64_emu_tracer::tracer::TraceArchive::unpack(
        &archive_path,
        &dir,
        stem.as_deref(),
        force,
    )?;
    if res.info.is_multi_thread {
        println!(
            "已解包多线程 Trace 目录 ({} 个线程) -> {}",
            res.info.threads.len(),
            dir.display()
        );
        println!("  threads.json -> {}", dir.join("threads.json").display());
        for t in &res.info.threads {
            println!(
                "  tid={:<8} insns={:<10} ext_records={:<10} -> {}",
                t.tid,
                t.total_insns,
                t.ext_records,
                dir.join(format!("tid_{}.idx", t.tid)).display()
            );
        }
    } else {
        println!("已解包 .idx -> {}", res.idx_path.display());
        if let Some(ref ep) = res.ext_path {
            println!("已解包 .ext -> {}", ep.display());
        }
    }
    print!("{}", res.info.format_summary());
    Ok(())
}

fn diff_command(args: &[String]) -> Result<()> {
    let usage = "用法: runidbg-cli diff <a.idx> <b.idx> [--ext-a <a.ext>] [--ext-b <b.ext>] [--tid-a <tid>] [--tid-b <tid>] [--base <hex>] [--limit N] [--target-addr <hex> [--len N] [--max-insns N]]";
    if args
        .first()
        .map(String::as_str)
        .is_some_and(|a| matches!(a, "-h" | "--help"))
    {
        eprintln!("{usage}");
        return Ok(());
    }
    if args.len() < 2 {
        bail!("{usage}");
    }
    let a_idx = PathBuf::from(&args[0]);
    let b_idx = PathBuf::from(&args[1]);
    let mut a_ext: Option<PathBuf> = None;
    let mut b_ext: Option<PathBuf> = None;
    let mut tid_a: Option<u64> = None;
    let mut tid_b: Option<u64> = None;
    let mut base_addr: u64 = 0;
    let mut limit: usize = 64;
    let mut target_addr: Option<u64> = None;
    let mut target_len: usize = 16;
    let mut max_insns: usize = 0;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--ext-a" => {
                let v = take_flag_value(args, &mut i, "diff", "--ext-a")?;
                a_ext = Some(PathBuf::from(v));
            }
            "--ext-b" => {
                let v = take_flag_value(args, &mut i, "diff", "--ext-b")?;
                b_ext = Some(PathBuf::from(v));
            }
            "--tid-a" => {
                let v = take_flag_value(args, &mut i, "diff", "--tid-a")?;
                tid_a = Some(parse_u64_hex_or_dec(v)?);
            }
            "--tid-b" => {
                let v = take_flag_value(args, &mut i, "diff", "--tid-b")?;
                tid_b = Some(parse_u64_hex_or_dec(v)?);
            }
            "--base" => {
                let v = take_flag_value(args, &mut i, "diff", "--base")?;
                base_addr = parse_u64_hex_or_dec(v)?;
            }
            "--limit" => {
                let v = take_flag_value(args, &mut i, "diff", "--limit")?;
                limit = v.parse::<usize>().context("无效的 --limit 值")?;
                if limit == 0 {
                    bail!("--limit 必须 >= 1");
                }
            }
            "--target-addr" | "--addr" => {
                let flag = args[i].as_str();
                let v = take_flag_value(args, &mut i, "diff", flag)?;
                target_addr = Some(parse_u64_hex_or_dec(v)?);
            }
            "--len" => {
                let v = take_flag_value(args, &mut i, "diff", "--len")?;
                target_len = v.parse::<usize>().context("无效的 --len 值")?;
                if target_len == 0 || target_len > 4096 {
                    bail!("diff --len 必须在 1..=4096 之间");
                }
            }
            "--max-insns" => {
                let v = take_flag_value(args, &mut i, "diff", "--max-insns")?;
                max_insns = v.parse::<usize>().context("无效的 --max-insns 值")?;
            }
            other => bail!("diff 未知参数: {other}"),
        }
    }
    let ra = open_trace_reader(&a_idx, a_ext.as_deref(), tid_a)?;
    let rb = open_trace_reader(&b_idx, b_ext.as_deref(), tid_b)?;
    warn_if_missing_ext(&ra, &a_idx);
    warn_if_missing_ext(&rb, &b_idx);
    if base_addr == 0 {
        base_addr = ra
            .archive_base_addr()
            .or_else(|| rb.archive_base_addr())
            .unwrap_or(0);
    }
    if let Some(taddr) = target_addr {
        let report = TraceReader::diff_taint_bytes(&ra, &rb, taddr, target_len, max_insns);
        print!("{}", report.format_summary());
        return Ok(());
    }
    let summary = TraceReader::diff_traces(&ra, &rb, limit);
    let fmt_rel = |pc: u64| -> String {
        if base_addr != 0 && pc >= base_addr {
            format!(" [+0x{:x}]", pc - base_addr)
        } else {
            String::new()
        }
    };
    println!(
        "# 双跑 Trace Diff: A={} 条 vs B={} 条 | 公共前缀={} 条",
        summary.total_a, summary.total_b, summary.common_prefix_insns
    );
    println!(
        "# 首次控制流分歧: {:?} | 首次数据流分歧: {:?} | 输出差异: {} 条",
        summary.first_control_divergence_idx,
        summary.first_data_divergence_idx,
        summary.diffs.len()
    );
    for d in &summary.diffs {
        println!(
            "  #{:06} [{:<7}] pcA=0x{:016x}{} pcB=0x{:016x}{} | {}",
            d.idx,
            d.kind,
            d.pc_a,
            fmt_rel(d.pc_a),
            d.pc_b,
            fmt_rel(d.pc_b),
            d.detail
        );
    }
    Ok(())
}

fn taint_command(args: &[String]) -> Result<()> {
    let usage = "用法: runidbg-cli taint <trace.idx> [--ext <trace.ext>] [--tid <tid>] [--mode <forward|backward>] (--addr <hex> [--len N] | --reg <x0>) [--at <idx>] [--from-seq <idx>] [--stop-at-pc <hex>] [--stop-mem <hex[:len]>] [--max-insns N] [--limit N] [--base <hex>] [--no-mem-index] [--track-sp]";
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help") {
        if args.is_empty() {
            bail!("{usage}");
        }
        eprintln!("{usage}");
        return Ok(());
    }
    let idx_path = PathBuf::from(&args[0]);
    let mut ext_path: Option<PathBuf> = None;
    let mut tid: Option<u64> = None;
    let mut mode = "backward".to_string();
    let mut target_addr: Option<u64> = None;
    let mut target_len: usize = 8;
    let mut target_reg: Option<String> = None;
    let mut anchor_idx: Option<usize> = None;
    let mut min_idx: Option<usize> = None;
    let mut stop_at_pc_specs: Vec<String> = Vec::new();
    let mut stop_mem_ranges: Vec<(u64, usize)> = Vec::new();
    let mut max_insns: usize = 0;
    let mut limit: usize = 256;
    let mut base_addr: u64 = 0;
    let mut track_mem_index = true;
    let mut track_sp = false;
    let mut json_out = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ext" => {
                let v = take_flag_value(args, &mut i, "taint", "--ext")?;
                ext_path = Some(PathBuf::from(v));
            }
            "--tid" => {
                let v = take_flag_value(args, &mut i, "taint", "--tid")?;
                tid = Some(parse_u64_hex_or_dec(v)?);
            }
            "--mode" => {
                let v = take_flag_value(args, &mut i, "taint", "--mode")?;
                mode = v.to_ascii_lowercase();
            }
            "--addr" => {
                let v = take_flag_value(args, &mut i, "taint", "--addr")?;
                target_addr = Some(parse_u64_hex_or_dec(v)?);
            }
            "--len" => {
                let v = take_flag_value(args, &mut i, "taint", "--len")?;
                target_len = v.parse::<usize>().context("无效的 --len 值")?;
                if target_len == 0 {
                    bail!("--len 必须 >= 1");
                }
            }
            "--reg" => {
                let v = take_flag_value(args, &mut i, "taint", "--reg")?;
                target_reg = Some(v.to_string());
            }
            "--at" | "--start" => {
                let flag = args[i].as_str();
                let v = take_flag_value(args, &mut i, "taint", flag)?;
                anchor_idx = Some(v.parse().context("无效的 --at 值")?);
            }
            "--from-seq" | "--min-idx" => {
                let flag = args[i].as_str();
                let v = take_flag_value(args, &mut i, "taint", flag)?;
                min_idx = Some(v.parse().context("无效的 --from-seq 值")?);
            }
            "--stop-at-pc" => {
                let v = take_flag_value(args, &mut i, "taint", "--stop-at-pc")?;
                stop_at_pc_specs.push(v.to_string());
            }
            "--stop-mem" => {
                let v = take_flag_value(args, &mut i, "taint", "--stop-mem")?;
                stop_mem_ranges.push(parse_stop_mem(v)?);
            }
            "--max-insns" => {
                let v = take_flag_value(args, &mut i, "taint", "--max-insns")?;
                max_insns = v.parse().context("无效的 --max-insns 值")?;
            }
            "--limit" => {
                let v = take_flag_value(args, &mut i, "taint", "--limit")?;
                limit = v.parse().context("无效的 --limit 值")?;
            }
            "--base" => {
                let v = take_flag_value(args, &mut i, "taint", "--base")?;
                base_addr = parse_u64_hex_or_dec(v)?;
            }
            "--no-mem-index" => {
                track_mem_index = false;
                i += 1;
            }
            "--track-sp" => {
                track_sp = true;
                i += 1;
            }
            "--json" => {
                json_out = true;
                i += 1;
            }
            other => bail!("taint 未知参数: {other}"),
        }
    }

    if target_reg.is_some() && target_addr.is_some() {
        bail!("taint 的 --addr 与 --reg 互斥，请只提供其中一个");
    }

    let seed = if let Some(ref reg_name) = target_reg {
        let slot = runidbg_arm64_emu_tracer::tracer::parse_reg_slot(reg_name)
            .ok_or_else(|| anyhow::anyhow!("无效的寄存器名: {reg_name}"))?;
        runidbg_arm64_emu_tracer::tracer::TaintSeed::Reg { reg_id: slot }
    } else if let Some(addr) = target_addr {
        runidbg_arm64_emu_tracer::tracer::TaintSeed::Mem {
            addr,
            len: target_len,
        }
    } else {
        bail!("taint 必须提供 --addr <hex> 或 --reg <x0>");
    };

    let reader = open_trace_reader(&idx_path, ext_path.as_deref(), tid)?;
    warn_if_missing_ext(&reader, &idx_path);
    let explicit_base = (base_addr != 0).then_some(base_addr);
    if base_addr == 0 {
        if let Some(saved_base) = reader.archive_base_addr() {
            base_addr = saved_base;
        }
    }
    let mut stop_at_pcs: Vec<u64> = Vec::with_capacity(stop_at_pc_specs.len());
    for spec in &stop_at_pc_specs {
        stop_at_pcs.push(resolve_pc_spec(spec, &reader, explicit_base)?);
    }
    let opts = runidbg_arm64_emu_tracer::tracer::TaintOptions {
        anchor_idx,
        min_idx,
        stop_at_pcs,
        stop_mem_ranges,
        max_insns,
        max_steps: limit,
        track_mem_index,
        track_sp,
    };
    let report = match mode.as_str() {
        "forward" | "fwd" => reader.taint_forward(&seed, &opts),
        "backward" | "bwd" | "slice" => reader.taint_backward(&seed, &opts),
        other => bail!("无效的 --mode `{other}`（支持 forward / backward）"),
    };
    if json_out {
        println!("{}", format_taint_json(&report, base_addr));
    } else {
        print!("{}", report.format_summary(base_addr));
    }
    Ok(())
}

fn format_taint_json(
    report: &runidbg_arm64_emu_tracer::tracer::TaintReport,
    base_addr: u64,
) -> String {
    let origins: Vec<String> = report
        .origin_annotations
        .iter()
        .map(|s| json_str(s))
        .collect();
    let regs: Vec<String> = report
        .tainted_regs
        .iter()
        .map(|(n, m)| format!("{{\"reg\":{},\"tag_mask\":\"0x{m:x}\"}}", json_str(n)))
        .collect();
    let mems: Vec<String> = report
        .tainted_mem_ranges
        .iter()
        .map(|&(a, l, m)| format!("{{\"addr\":\"0x{a:x}\",\"len\":{l},\"tag_mask\":\"0x{m:x}\"}}"))
        .collect();
    let steps: Vec<String> = report
        .steps
        .iter()
        .map(|st| {
            let rel = if base_addr != 0 && st.pc >= base_addr {
                format!("\"0x{:x}\"", st.pc - base_addr)
            } else {
                "null".to_string()
            };
            let srcs: Vec<String> = st.sources.iter().map(|s| json_str(s)).collect();
            let dsts: Vec<String> = st.dests.iter().map(|s| json_str(s)).collect();
            format!(
                "{{\"idx\":{},\"seq\":{},\"pc\":\"0x{:x}\",\"rel\":{rel},\"asm\":{},\"kind\":{},\"sources\":[{}],\"dests\":[{}],\"value\":{}}}",
                st.idx,
                st.seq,
                st.pc,
                json_str(&st.asm),
                json_str(st.kind),
                srcs.join(","),
                dsts.join(","),
                json_opt_u64_hex(st.value),
            )
        })
        .collect();
    format!(
        "{{\"mode\":{},\"seed\":{},\"anchor_idx\":{},\"stop_idx\":{},\"scanned_insns\":{},\"origin_annotations\":[{}],\"tainted_regs\":[{}],\"tainted_mem_ranges\":[{}],\"steps\":[{}]}}",
        json_str(report.mode),
        json_str(&report.seed_desc),
        report.anchor_idx,
        report.stop_idx,
        report.scanned_insns,
        origins.join(","),
        regs.join(","),
        mems.join(","),
        steps.join(","),
    )
}

fn decompile_command(args: &[String]) -> Result<()> {
    let usage = "用法: runidbg-cli decompile <trace.idx> [--ext <trace.ext>] [--tid <tid>] (--addr <hex> [--len N] | --reg <x0>) [--at <idx>] [--from-seq <idx>] [--stop-at-pc <hex>] [--stop-mem <hex[:len]>] [--fold-rodata] [--elf <so>[@base]] [--base <hex>] [--verify-trace <ref.rtrace>] [--max-insns N] [--max-steps N] [--fn <name>] [--no-simplify] [--smt2] [--no-mem-index] [--track-sp] [--out <slice.c>]";
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help") {
        if args.is_empty() {
            bail!("{usage}");
        }
        eprintln!("{usage}");
        return Ok(());
    }
    let idx_path = PathBuf::from(&args[0]);
    let mut ext_path: Option<PathBuf> = None;
    let mut tid: Option<u64> = None;
    let mut target_addr: Option<u64> = None;
    let mut target_len: usize = 4;
    let mut target_reg: Option<String> = None;
    let mut opts = runidbg_arm64_emu_tracer::tracer::DecompileOptions::default();
    let mut stop_at_pc_specs: Vec<String> = Vec::new();
    let mut ref_trace_paths: Vec<PathBuf> = Vec::new();
    let mut elf_sources = Vec::new();
    let mut explicit_base: Option<u64> = None;
    let mut out_path: Option<PathBuf> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ext" => {
                ext_path = Some(PathBuf::from(take_flag_value(
                    args,
                    &mut i,
                    "decompile",
                    "--ext",
                )?));
            }
            "--tid" => {
                let v = take_flag_value(args, &mut i, "decompile", "--tid")?;
                tid = Some(parse_u64_hex_or_dec(v)?);
            }
            "--addr" => {
                let v = take_flag_value(args, &mut i, "decompile", "--addr")?;
                target_addr = Some(parse_u64_hex_or_dec(v)?);
            }
            "--len" => {
                let v = take_flag_value(args, &mut i, "decompile", "--len")?;
                target_len = v.parse().context("无效的 --len 值")?;
                if target_len == 0 || target_len > 64 {
                    bail!("decompile --len 必须在 1..=64 之间");
                }
            }
            "--reg" => {
                target_reg = Some(take_flag_value(args, &mut i, "decompile", "--reg")?.to_string());
            }
            "--at" => {
                let v = take_flag_value(args, &mut i, "decompile", "--at")?;
                opts.anchor_idx = Some(v.parse().context("无效的 --at 值")?);
            }
            "--from-seq" | "--min-idx" => {
                let flag = args[i].as_str();
                let v = take_flag_value(args, &mut i, "decompile", flag)?;
                opts.from_idx = Some(v.parse().context("无效的 --from-seq 值")?);
            }
            "--stop-at-pc" => {
                let v = take_flag_value(args, &mut i, "decompile", "--stop-at-pc")?;
                stop_at_pc_specs.push(v.to_string());
            }
            "--stop-mem" => {
                let v = take_flag_value(args, &mut i, "decompile", "--stop-mem")?;
                opts.stop_mem_ranges.push(parse_stop_mem(v)?);
            }
            "--fold-rodata" => {
                opts.fold_rodata = true;
                i += 1;
            }
            "--base" => {
                let v = take_flag_value(args, &mut i, "decompile", "--base")?;
                explicit_base = Some(parse_u64_hex_or_dec(v)?);
            }
            "--elf" => {
                let v = take_flag_value(args, &mut i, "decompile", "--elf")?;
                elf_sources.push(parse_elf_source_spec(v).map_err(anyhow::Error::msg)?);
            }
            "--verify-trace" | "--ref-trace" => {
                let flag = args[i].as_str();
                ref_trace_paths.push(PathBuf::from(take_flag_value(
                    args,
                    &mut i,
                    "decompile",
                    flag,
                )?));
            }
            "--fn" => {
                opts.function_name =
                    take_flag_value(args, &mut i, "decompile", "--fn")?.to_string();
            }
            "--max-insns" => {
                let v = take_flag_value(args, &mut i, "decompile", "--max-insns")?;
                opts.max_insns = v.parse().context("无效的 --max-insns 值")?;
            }
            "--max-steps" => {
                let v = take_flag_value(args, &mut i, "decompile", "--max-steps")?;
                opts.max_steps = v.parse().context("无效的 --max-steps 值")?;
            }
            "--no-simplify" => {
                opts.simplify = false;
                i += 1;
            }
            "--smt2" => {
                opts.emit_smt2 = true;
                i += 1;
            }
            "--no-mem-index" => {
                opts.track_mem_index = false;
                i += 1;
            }
            "--track-sp" => {
                opts.track_sp = true;
                i += 1;
            }
            "--out" => {
                out_path = Some(PathBuf::from(take_flag_value(
                    args,
                    &mut i,
                    "decompile",
                    "--out",
                )?));
            }
            other => bail!("decompile 未知参数: {other}"),
        }
    }

    if target_reg.is_some() && target_addr.is_some() {
        bail!("decompile 的 --addr 与 --reg 互斥，请只提供其中一个");
    }
    let seed = if let Some(ref reg_name) = target_reg {
        let slot = runidbg_arm64_emu_tracer::tracer::parse_reg_slot(reg_name)
            .ok_or_else(|| anyhow::anyhow!("无效的寄存器名: {reg_name}"))?;
        runidbg_arm64_emu_tracer::tracer::TaintSeed::Reg { reg_id: slot }
    } else if let Some(addr) = target_addr {
        runidbg_arm64_emu_tracer::tracer::TaintSeed::Mem {
            addr,
            len: target_len,
        }
    } else {
        bail!("decompile 必须提供 --addr <hex> 或 --reg <x0>");
    };

    let reader = open_trace_reader(&idx_path, ext_path.as_deref(), tid)?;
    warn_if_missing_ext(&reader, &idx_path);
    for spec in &stop_at_pc_specs {
        opts.stop_at_pcs
            .push(resolve_pc_spec(spec, &reader, explicit_base)?);
    }
    // 加载显式 --elf 只读段镜像，供 --fold-rodata 常量折叠与 verify 具体值回填使用
    for src in &elf_sources {
        let Some(base) = runidbg_arm64_emu_tracer::tracer::resolve_elf_rodata_base(
            &src.path,
            src.base_override,
            explicit_base,
            &reader,
        ) else {
            bail!(
                "无法确定 --elf {} 的运行时基址，请附加 @0x<base> 或传入 --base 0x<base>",
                src.path.display()
            );
        };
        let segs = runidbg_arm64_emu_tracer::tracer::load_elf_rodata_segments(&src.path, base)
            .with_context(|| format!("读取 ELF 只读段失败: {}", src.path.display()))?;
        opts.rodata_segments.extend(segs);
    }
    let mut opened_refs: Vec<(String, TraceReader)> = Vec::with_capacity(ref_trace_paths.len());
    for rp in &ref_trace_paths {
        let ref_tid = if tid.is_some() {
            let is_multi = if rp.is_dir() {
                TraceReader::list_threads(rp).is_ok_and(|ts| ts.len() > 1)
            } else if runidbg_arm64_emu_tracer::tracer::TraceArchive::is_rtrace_file(rp) {
                runidbg_arm64_emu_tracer::tracer::TraceArchive::inspect(rp)
                    .is_ok_and(|info| info.is_multi_thread && info.threads.len() > 1)
            } else {
                false
            };
            if is_multi {
                tid
            } else {
                None
            }
        } else {
            None
        };
        let rr = open_trace_reader(rp, None, ref_tid)
            .with_context(|| format!("打开参考轨迹失败: {}", rp.display()))?;
        let label = rp
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("ref")
            .to_string();
        opened_refs.push((label, rr));
    }
    let ref_slices: Vec<(&str, &TraceReader)> =
        opened_refs.iter().map(|(l, r)| (l.as_str(), r)).collect();
    let report = reader.decompile_slice_with_refs(&seed, &opts, &ref_slices);
    let summary = report.format_summary();
    if let Some(out) = out_path {
        fs::write(&out, &summary)?;
        println!(
            "已导出精简伪 C 到 {}（slice={} insns, dag={}->{} nodes, verified={:?}）",
            out.display(),
            report.slice_insns,
            report.raw_nodes,
            report.simplified_nodes,
            report.verified
        );
    } else {
        print!("{summary}");
    }
    Ok(())
}

fn vm_command(args: &[String]) -> Result<()> {
    let usage = "用法: runidbg-cli vm <trace.idx> [--ext <trace.ext>] [--tid <tid>] [--dispatcher <hex>] [--merge-by-bcmem] [--bc-reg <x23>] [--bc-deref] [--bc-addr <hex>] [--base-reg <x25>] [--reg-count 32] [--reg-size 8] [--layout <op_lsb:w,f0_lsb[:w],...>] [--min-handlers N] [--min-dispatches N] [--seq-range <start>..<end>] [--base <hex>] [--elf <so>] [--limit N] [--max-insns N] [--json]";
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help") {
        if args.is_empty() {
            bail!("{usage}");
        }
        eprintln!("{usage}");
        return Ok(());
    }
    let idx_path = PathBuf::from(&args[0]);
    let mut ext_path: Option<PathBuf> = None;
    let mut tid: Option<u64> = None;
    let mut opts = runidbg_arm64_emu_tracer::tracer::VmAnalysisOptions::default();
    let mut dispatcher_spec: Option<String> = None;
    let mut base_reg_name: Option<String> = None;
    let mut reg_count: usize = 32;
    let mut reg_size: u8 = 8;
    let mut base_addr: u64 = 0;
    let mut elf_sources: Vec<ElfSymbolSource> = Vec::new();
    let mut json_out = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ext" => {
                ext_path = Some(PathBuf::from(take_flag_value(args, &mut i, "vm", "--ext")?));
            }
            "--tid" => {
                tid = Some(parse_u64_hex_or_dec(take_flag_value(
                    args, &mut i, "vm", "--tid",
                )?)?);
            }
            "--dispatcher" => {
                dispatcher_spec =
                    Some(take_flag_value(args, &mut i, "vm", "--dispatcher")?.to_string());
            }
            "--merge-by-bcmem" => {
                opts.merge_by_bcmem = true;
                i += 1;
            }
            "--bc-reg" => {
                let v = take_flag_value(args, &mut i, "vm", "--bc-reg")?;
                let slot = runidbg_arm64_emu_tracer::tracer::parse_gpr_slot(v)
                    .ok_or_else(|| anyhow::anyhow!("无效的 --bc-reg 寄存器名: {v}"))?;
                opts.bc_reg = Some(slot);
            }
            "--bc-deref" => {
                opts.bc_deref = true;
                i += 1;
            }
            "--bc-addr" => {
                let v = take_flag_value(args, &mut i, "vm", "--bc-addr")?;
                opts.bc_ptr_addr = Some(parse_u64_hex_or_dec(v)?);
            }
            "--base-reg" => {
                base_reg_name =
                    Some(take_flag_value(args, &mut i, "vm", "--base-reg")?.to_string());
            }
            "--reg-count" => {
                let v = take_flag_value(args, &mut i, "vm", "--reg-count")?;
                reg_count = v.parse::<usize>().context("无效的 --reg-count 值")?;
                if reg_count == 0 || reg_count > 256 {
                    bail!("--reg-count 必须在 1..=256 之间");
                }
            }
            "--reg-size" => {
                let v = take_flag_value(args, &mut i, "vm", "--reg-size")?;
                reg_size = v.parse::<u8>().context("无效的 --reg-size 值")?;
                if reg_size != 4 && reg_size != 8 {
                    bail!("--reg-size 仅支持 4 或 8");
                }
            }
            "--layout" => {
                let v = take_flag_value(args, &mut i, "vm", "--layout")?;
                let layout = runidbg_arm64_emu_tracer::tracer::VmWordLayout::parse_spec(v)
                    .map_err(|e| anyhow::anyhow!("无效的 --layout: {e}"))?;
                opts.layout = Some(layout);
            }
            "--min-handlers" => {
                let v = take_flag_value(args, &mut i, "vm", "--min-handlers")?;
                let mh = v.parse::<usize>().context("无效的 --min-handlers 值")?;
                if mh == 0 {
                    bail!("--min-handlers 必须 >= 1");
                }
                opts.min_handlers = mh;
            }
            "--min-dispatches" => {
                let v = take_flag_value(args, &mut i, "vm", "--min-dispatches")?;
                let md = v.parse::<usize>().context("无效的 --min-dispatches 值")?;
                if md == 0 {
                    bail!("--min-dispatches 必须 >= 1");
                }
                opts.min_dispatches = md;
            }
            "--max-insns" => {
                let v = take_flag_value(args, &mut i, "vm", "--max-insns")?;
                opts.max_insns = v.parse().context("无效的 --max-insns 值")?;
            }
            "--seq-range" => {
                let v = take_flag_value(args, &mut i, "vm", "--seq-range")?;
                let (s, e) = parse_seq_range(v)?;
                opts.min_idx = s;
                opts.max_idx = e;
            }
            "--limit" => {
                let v = take_flag_value(args, &mut i, "vm", "--limit")?;
                let lim = v.parse::<usize>().context("无效的 --limit 值")?;
                if lim == 0 {
                    bail!("--limit 必须 >= 1");
                }
                opts.max_steps = lim;
            }
            "--base" => {
                let v = take_flag_value(args, &mut i, "vm", "--base")?;
                base_addr = parse_u64_hex_or_dec(v)?;
            }
            "--elf" => {
                let spec = take_flag_value(args, &mut i, "vm", "--elf")?;
                elf_sources.push(parse_elf_source_spec(spec).map_err(|e| anyhow::anyhow!(e))?);
            }
            "--json" => {
                json_out = true;
                i += 1;
            }
            other => bail!("vm 未知参数: {other}"),
        }
    }

    if opts.bc_reg.is_some() && opts.bc_ptr_addr.is_some() {
        bail!("vm 的 --bc-reg 与 --bc-addr 互斥，请只提供其中一个");
    }
    if opts.bc_deref && opts.bc_reg.is_none() {
        bail!("vm 的 --bc-deref 必须配合 --bc-reg 使用");
    }

    if let Some(ref br) = base_reg_name {
        let base_reg = runidbg_arm64_emu_tracer::tracer::parse_gpr_slot(br)
            .ok_or_else(|| anyhow::anyhow!("无效的 --base-reg 寄存器名: {br}"))?;
        opts.regfile = Some(runidbg_arm64_emu_tracer::tracer::VmRegfileConfig {
            base_reg,
            count: reg_count,
            size: reg_size,
        });
    }

    let reader = open_trace_reader(&idx_path, ext_path.as_deref(), tid)?;
    warn_if_missing_ext(&reader, &idx_path);
    let explicit_base = (base_addr != 0).then_some(base_addr);
    if base_addr == 0 {
        if let Some(saved_base) = reader.archive_base_addr() {
            base_addr = saved_base;
        }
    }
    let mut resolver = SymbolResolver::from_reader(&reader, base_addr);
    for src in &elf_sources {
        resolver.load_elf(&src.path, src.base_override)?;
    }
    if let Some(ref dspec) = dispatcher_spec {
        opts.dispatcher_pc = Some(resolve_pc_spec(dspec, &reader, explicit_base)?);
    }
    let report = reader.analyze_vm(&opts);
    if json_out {
        println!("{}", format_vm_json(&report, base_addr, &resolver));
    } else {
        print!(
            "{}",
            report.format_summary_with_resolver(base_addr, Some(&resolver))
        );
    }
    Ok(())
}

fn format_vm_json(
    report: &runidbg_arm64_emu_tracer::tracer::VmAnalysisReport,
    base_addr: u64,
    resolver: &SymbolResolver,
) -> String {
    let disps: Vec<String> = report
        .dispatchers
        .iter()
        .map(|d| {
            format!(
                "{{\"pc\":\"0x{:x}\",\"kind\":{},\"hits\":{},\"unique_handlers\":{},\"score\":{},\"jump_table_base\":{},\"bc_mem\":{}}}",
                d.pc,
                json_str(d.kind),
                d.total_dispatches,
                d.unique_handlers,
                d.score,
                json_opt_u64_hex(d.jump_table_base),
                json_opt_u64_hex(d.detected_bc_mem_addr),
            )
        })
        .collect();
    let merged: Vec<String> = report
        .merged_dispatchers
        .iter()
        .map(|&p| format!("\"0x{p:x}\""))
        .collect();
    let rec_base = match &report.recommended_base_reg {
        Some((r, sz, hits)) => format!("{{\"reg\":{},\"size\":{sz},\"hits\":{hits}}}", json_str(r)),
        None => "null".to_string(),
    };
    let handlers: Vec<String> = report
        .handlers
        .iter()
        .map(|h| {
            let ops: Vec<String> = h.opcodes.iter().map(|o| o.to_string()).collect();
            format!(
                "{{\"handler_pc\":\"0x{:x}\",\"opcodes\":[{}],\"hits\":{},\"avg_arm64\":{:.1},\"first_idx\":{}}}",
                h.handler_pc,
                ops.join(","),
                h.hit_count,
                h.avg_arm64_insns(),
                h.first_trace_idx,
            )
        })
        .collect();
    let steps: Vec<String> = report
        .steps
        .iter()
        .map(|st| {
            let exits: Vec<String> = st
                .vm_exits
                .iter()
                .map(|ex| {
                    let sym = if ex.target_pc != 0 {
                        let s = resolver.format_rel_and_sym(ex.target_pc);
                        let trimmed = s.trim();
                        if trimmed.is_empty() {
                            None
                        } else {
                            Some(trimmed.to_string())
                        }
                    } else {
                        None
                    };
                    let nested_ds: Vec<String> = ex
                        .nested_vmp_dispatchers
                        .iter()
                        .map(|d| format!("\"0x{d:x}\""))
                        .collect();
                    format!(
                        "{{\"idx\":{},\"kind\":{},\"target_pc\":\"0x{:x}\",\"symbol\":{},\"detail\":{},\"ret_x0\":{},\"nested_vmp_reentrant\":{},\"nested_vmp_dispatchers\":[{}]}}",
                        ex.trace_idx,
                        json_str(ex.kind),
                        ex.target_pc,
                        json_opt_str(sym.as_deref()),
                        json_opt_str(ex.detail.as_deref()),
                        json_opt_u64_hex(ex.ret_x0),
                        ex.nested_vmp_reentrant,
                        nested_ds.join(","),
                    )
                })
                .collect();
            let diffs: Vec<String> = st
                .reg_diffs
                .iter()
                .map(|d| {
                    format!(
                        "{{\"reg\":{},\"old\":{},\"new\":\"0x{:x}\"}}",
                        d.reg_index,
                        json_opt_u64_hex(d.old_val),
                        d.new_val
                    )
                })
                .collect();
            let rel_h = if base_addr != 0 && st.handler_pc >= base_addr {
                format!("\"0x{:x}\"", st.handler_pc - base_addr)
            } else {
                "null".to_string()
            };
            format!(
                "{{\"step\":{},\"idx\":{},\"dispatcher_pc\":\"0x{:x}\",\"handler_pc\":\"0x{:x}\",\"handler_rel\":{rel_h},\"arm64_insns\":{},\"bc_pc\":{},\"raw_word\":{},\"table_opcode\":{},\"reg_diffs\":[{}],\"vm_exits\":[{}]}}",
                st.step,
                st.trace_idx,
                st.dispatcher_pc,
                st.handler_pc,
                st.arm64_insns,
                json_opt_u64_hex(st.bc_pc),
                json_opt_u64_hex(st.raw_word),
                st.table_opcode.map(|v| v.to_string()).unwrap_or_else(|| "null".into()),
                diffs.join(","),
                exits.join(","),
            )
        })
        .collect();
    let vm_exit_totals: Vec<String> = report
        .vm_exit_totals
        .iter()
        .map(|(ex, cnt)| {
            let sym = if ex.target_pc != 0 {
                let s = resolver.format_rel_and_sym(ex.target_pc);
                let trimmed = s.trim();
                (!trimmed.is_empty()).then(|| trimmed.to_string())
            } else {
                None
            };
            let nested_ds: Vec<String> = ex
                .nested_vmp_dispatchers
                .iter()
                .map(|d| format!("\"0x{d:x}\""))
                .collect();
            format!(
                "{{\"kind\":{},\"target_pc\":\"0x{:x}\",\"symbol\":{},\"detail\":{},\"count\":{},\"nested_vmp_reentrant\":{},\"nested_vmp_dispatchers\":[{}]}}",
                json_str(ex.kind),
                ex.target_pc,
                json_opt_str(sym.as_deref()),
                json_opt_str(ex.detail.as_deref()),
                cnt,
                ex.nested_vmp_reentrant,
                nested_ds.join(","),
            )
        })
        .collect();
    format!(
        "{{\"scanned_insns\":{},\"selected_dispatcher\":{},\"merged_dispatchers\":[{}],\"detected_bc_reg\":{},\"detected_bc_mem_addr\":{},\"recommended_base_reg\":{rec_base},\"recommended_layout\":{},\"total_vm_steps\":{},\"dispatchers\":[{}],\"handlers\":[{}],\"steps\":[{}],\"vm_exit_totals\":[{}]}}",
        report.scanned_insns,
        json_opt_u64_hex(report.selected_dispatcher),
        merged.join(","),
        json_opt_str(report.detected_bc_reg.as_deref()),
        json_opt_u64_hex(report.detected_bc_mem_addr),
        json_opt_str(report.recommended_layout.as_deref()),
        report.total_vm_steps,
        disps.join(","),
        handlers.join(","),
        steps.join(","),
        vm_exit_totals.join(","),
    )
}

/// 扫描目录下的轨迹主文件（支持 `.rtrace` / `.trace` / `.idx`，忽略伴生 `.ext` / `.modules` / `.rtape` 等文件；
/// 若同目录同时存在 `<stem>.idx` 或 `<stem>.trace` 与打包后的 RTRC `<stem>.rtrace`，自动去重并优先保留 `.rtrace` 归档）
fn collect_trace_files_in_dir(dir: &std::path::Path) -> Result<Vec<PathBuf>> {
    let mut dir_files: Vec<PathBuf> = fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|x| {
            x.is_file()
                && x.extension().and_then(|s| s.to_str()).is_some_and(|e| {
                    e.eq_ignore_ascii_case("rtrace")
                        || e.eq_ignore_ascii_case("trace")
                        || e.eq_ignore_ascii_case("idx")
                })
        })
        .collect();
    dir_files.sort();
    let packed_stems: std::collections::HashSet<std::ffi::OsString> = dir_files
        .iter()
        .filter(|p| {
            p.extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("rtrace"))
                && runidbg_arm64_emu_tracer::tracer::TraceArchive::is_rtrace_file(p)
        })
        .filter_map(|p| p.file_stem().map(|s| s.to_os_string()))
        .collect();
    if !packed_stems.is_empty() {
        dir_files.retain(|p| {
            let is_raw = p
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("idx") || e.eq_ignore_ascii_case("trace"));
            !(is_raw && p.file_stem().is_some_and(|s| packed_stems.contains(s)))
        });
    }
    Ok(dir_files)
}

fn batch_diff_command(args: &[String]) -> Result<()> {
    let usage = "用法: runidbg-cli batch-diff <dir-or-trace1> [trace2 ...] [--tid <tid>] [--pc <+0xoff|lib+0xoff|0xaddr>] [--buf <x0:x1|x0:64>] [--input|--output] [--len N] [--exact-len N] [--json]";
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help") {
        if args.is_empty() {
            bail!("{usage}");
        }
        eprintln!("{usage}");
        return Ok(());
    }
    let mut trace_paths: Vec<PathBuf> = Vec::new();
    let mut tid: Option<u64> = None;
    let mut opts = BatchDiffOptions::default();
    let mut json_out = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--tid" => {
                tid = Some(parse_u64_hex_or_dec(take_flag_value(
                    args,
                    &mut i,
                    "batch-diff",
                    "--tid",
                )?)?);
            }
            "--pc" => {
                let v = take_flag_value(args, &mut i, "batch-diff", "--pc")?;
                // 完整保留模块名与相对偏移标记，交由 batch_diff_traces 在每份轨迹的模块表中按 ASLR 独立解析
                let raw = v.trim();
                if let Some(off) = raw.strip_prefix('+') {
                    opts.align_pc = Some(parse_u64_hex_or_dec(off.trim())?);
                    opts.align_module = None;
                    opts.align_is_relative = true;
                } else if let Some((lib, off)) = raw.rsplit_once('+') {
                    let lib_t = lib.trim();
                    opts.align_pc = Some(parse_u64_hex_or_dec(off.trim())?);
                    opts.align_module = (!lib_t.is_empty()).then(|| lib_t.to_string());
                    opts.align_is_relative = true;
                } else {
                    opts.align_pc = Some(parse_u64_hex_or_dec(raw)?);
                    opts.align_module = None;
                    opts.align_is_relative = false;
                }
            }
            "--buf" => {
                let v = take_flag_value(args, &mut i, "batch-diff", "--buf")?;
                if let Some((ptr_s, len_s)) = v.split_once(':') {
                    let preg = runidbg_arm64_emu_tracer::tracer::parse_gpr_slot(ptr_s.trim())
                        .ok_or_else(|| anyhow::anyhow!("无效的 --buf 指针寄存器: {ptr_s}"))?;
                    opts.buf_ptr_reg = Some(preg);
                    if let Some(lreg) =
                        runidbg_arm64_emu_tracer::tracer::parse_gpr_slot(len_s.trim())
                    {
                        opts.buf_len_reg = Some(lreg);
                    } else {
                        let clen = parse_u64_hex_or_dec(len_s.trim())? as usize;
                        opts.exact_len = Some(clen);
                    }
                } else {
                    let preg = runidbg_arm64_emu_tracer::tracer::parse_gpr_slot(v.trim())
                        .ok_or_else(|| anyhow::anyhow!("无效的 --buf 寄存器: {v}"))?;
                    opts.buf_ptr_reg = Some(preg);
                }
            }
            "--input" => {
                opts.align_input = true;
                i += 1;
            }
            "--output" => {
                opts.align_input = false;
                i += 1;
            }
            "--len" => {
                let v = take_flag_value(args, &mut i, "batch-diff", "--len")?;
                opts.max_len = v.parse().context("无效的 --len 值")?;
            }
            "--exact-len" => {
                let v = take_flag_value(args, &mut i, "batch-diff", "--exact-len")?;
                opts.exact_len = Some(v.parse().context("无效的 --exact-len 值")?);
            }
            "--json" => {
                json_out = true;
                i += 1;
            }
            other if other.starts_with('-') => bail!("batch-diff 未知参数: {other}"),
            path_arg => {
                let p = PathBuf::from(path_arg);
                if p.is_dir() {
                    if p.join("threads.json").is_file() {
                        trace_paths.push(p);
                    } else {
                        trace_paths.extend(collect_trace_files_in_dir(&p)?);
                    }
                } else {
                    trace_paths.push(p);
                }
                i += 1;
            }
        }
    }
    if trace_paths.len() < 2 {
        bail!(
            "batch-diff 至少需要 2 份轨迹文件（当前 {} 份）",
            trace_paths.len()
        );
    }
    let mut opened: Vec<(String, TraceReader)> = Vec::with_capacity(trace_paths.len());
    for p in &trace_paths {
        let reader = open_trace_reader(p, None, tid)
            .with_context(|| format!("打开轨迹失败: {}", p.display()))?;
        let label = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("trace")
            .to_string();
        opened.push((label, reader));
    }
    let borrowed: Vec<(String, &TraceReader)> =
        opened.iter().map(|(l, r)| (l.clone(), r)).collect();
    let report = batch_diff_traces(&borrowed, &opts);
    if json_out {
        let bufs: Vec<String> = report
            .per_trace_buffers
            .iter()
            .map(|(l, a, b)| {
                let hex: String = b
                    .iter()
                    .map(|x| x.map(|v| format!("{v:02x}")).unwrap_or_else(|| "??".into()))
                    .collect();
                format!(
                    "{{\"label\":{},\"addr\":\"0x{a:x}\",\"len\":{},\"hex\":{}}}",
                    json_str(l),
                    b.len(),
                    json_str(&hex)
                )
            })
            .collect();
        let bstats: Vec<String> = report
            .bytes
            .iter()
            .map(|bs| {
                let vals: Vec<String> = bs
                    .values
                    .iter()
                    .map(|v| v.map(|x| x.to_string()).unwrap_or_else(|| "null".into()))
                    .collect();
                let step_json = match bs.class {
                    BatchDiffByteClass::Monotonic { step, .. } => step.to_string(),
                    _ => "null".to_string(),
                };
                format!(
                    "{{\"offset\":{},\"class\":{},\"step\":{step_json},\"values\":[{}]}}",
                    bs.offset,
                    json_str(bs.class.tag()),
                    vals.join(",")
                )
            })
            .collect();
        println!(
            "{{\"align_kind\":{},\"aligned_pc\":{},\"aligned_len\":{},\"const_count\":{},\"mono_count\":{},\"enum_count\":{},\"dyn_count\":{},\"buffers\":[{}],\"bytes\":[{}]}}",
            json_str(report.align_kind),
            json_opt_u64_hex(report.aligned_pc),
            report.aligned_len,
            report.const_count,
            report.mono_count,
            report.enum_count,
            report.dyn_count,
            bufs.join(","),
            bstats.join(",")
        );
    } else {
        print!("{}", report.format_summary());
    }
    Ok(())
}

fn triage_command(args: &[String]) -> Result<()> {
    let usage = "用法: runidbg-cli triage <dir-or-trace...> [--tid <tid>] [--base <hex>] [--elf <so>] [--top N] [--json]";
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help") {
        if args.is_empty() {
            bail!("{usage}");
        }
        eprintln!("{usage}");
        return Ok(());
    }
    let mut trace_paths: Vec<PathBuf> = Vec::new();
    let mut tid: Option<u64> = None;
    let mut base_addr: u64 = 0;
    let mut elf_sources: Vec<ElfSymbolSource> = Vec::new();
    let mut top_n: usize = usize::MAX;
    let mut json_out = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--tid" => {
                tid = Some(parse_u64_hex_or_dec(take_flag_value(
                    args, &mut i, "triage", "--tid",
                )?)?);
            }
            "--base" => {
                base_addr =
                    parse_u64_hex_or_dec(take_flag_value(args, &mut i, "triage", "--base")?)?;
            }
            "--elf" => {
                let spec = take_flag_value(args, &mut i, "triage", "--elf")?;
                elf_sources.push(parse_elf_source_spec(spec).map_err(|e| anyhow::anyhow!(e))?);
            }
            "--top" => {
                top_n = take_flag_value(args, &mut i, "triage", "--top")?
                    .parse()
                    .context("无效的 --top 值")?;
            }
            "--json" => {
                json_out = true;
                i += 1;
            }
            other if other.starts_with('-') => bail!("triage 未知参数: {other}"),
            path_arg => {
                let p = PathBuf::from(path_arg);
                if p.is_dir() {
                    if p.join("threads.json").is_file() {
                        trace_paths.push(p);
                    } else {
                        trace_paths.extend(collect_trace_files_in_dir(&p)?);
                    }
                } else {
                    trace_paths.push(p);
                }
                i += 1;
            }
        }
    }
    if trace_paths.is_empty() {
        bail!("未找到任何 .rtrace / .trace / .idx 轨迹文件");
    }

    struct TriageRow {
        file: String,
        size_bytes: u64,
        insns: usize,
        unique_pcs: usize,
        ext_events: usize,
        svc_count: usize,
        cryptos: Vec<String>,
        note: Option<String>,
    }

    let mut rows: Vec<TriageRow> = Vec::with_capacity(trace_paths.len());
    let _ = (base_addr, &elf_sources);
    for p in &trace_paths {
        let size_bytes = fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        let file = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("trace")
            .to_string();
        let reader = match open_trace_reader(p, None, tid) {
            Ok(r) => r,
            Err(err) => {
                eprintln!("[warn] triage 跳过无法读取的轨迹 `{}`: {err}", p.display());
                continue;
            }
        };
        let mut uniq_pcs = std::collections::HashSet::new();
        let mut svc_count = 0usize;
        for idx in 0..reader.len() {
            if let Some(rec) = reader.get(idx) {
                uniq_pcs.insert(rec.pc);
                if rec.opcode == 0xd400_0001 {
                    svc_count += 1;
                }
            }
        }
        let groups = reader.scan_crypto();
        let mut cryptos: Vec<String> = groups
            .into_iter()
            .map(|g| format!("{}(x{})", g.algorithm, g.hit_count))
            .collect();
        cryptos.sort();
        cryptos.dedup();
        let note = reader.archive_note().map(str::to_string);
        rows.push(TriageRow {
            file,
            size_bytes,
            insns: reader.len(),
            unique_pcs: uniq_pcs.len(),
            ext_events: reader.ext_len(),
            svc_count,
            cryptos,
            note,
        });
    }
    // 按价值排序：命中密码学 > 指令数 > 文件名
    rows.sort_by(|a, b| {
        b.cryptos
            .len()
            .cmp(&a.cryptos.len())
            .then_with(|| b.insns.cmp(&a.insns))
            .then_with(|| a.file.cmp(&b.file))
    });
    let total_traces = rows.len();
    if rows.len() > top_n {
        rows.truncate(top_n);
    }

    if json_out {
        let items: Vec<String> = rows
            .iter()
            .map(|r| {
                let cs: Vec<String> = r.cryptos.iter().map(|c| json_str(c)).collect();
                format!(
                    "{{\"file\":{},\"bytes\":{},\"insns\":{},\"unique_pcs\":{},\"ext_events\":{},\"svcs\":{},\"crypto\":[{}],\"note\":{}}}",
                    json_str(&r.file),
                    r.size_bytes,
                    r.insns,
                    r.unique_pcs,
                    r.ext_events,
                    r.svc_count,
                    cs.join(","),
                    json_opt_str(r.note.as_deref()),
                )
            })
            .collect();
        println!(
            "{{\"total\":{},\"shown\":{},\"traces\":[{}]}}",
            total_traces,
            rows.len(),
            items.join(",")
        );
    } else {
        println!(
            "# 批量 Trace 分诊汇总 (triage): 共 {} 份轨迹（展示 {} 份）\n",
            total_traces,
            rows.len()
        );
        println!(
            "  {:<52} {:>9} {:>7} {:>7} {:>4}  CRYPTO / NOTE",
            "FILE", "INSNS", "PCs", "EXT", "SVC"
        );
        for r in &rows {
            let mut tags = Vec::new();
            if !r.cryptos.is_empty() {
                tags.push(format!("crypto=[{}]", r.cryptos.join(", ")));
            }
            if let Some(ref n) = r.note {
                if let Some(pos) = n.find("absorbed=") {
                    tags.push(n[pos..].to_string());
                }
                if n.contains("NONLOCAL_NATIVE_RETURN") {
                    tags.push("NONLOCAL_NATIVE_RETURN".to_string());
                } else if n.contains("status=ERROR") {
                    tags.push("ERROR".to_string());
                }
            }
            println!(
                "  {:<52} {:>9} {:>7} {:>7} {:>4}  {}",
                r.file,
                r.insns,
                r.unique_pcs,
                r.ext_events,
                r.svc_count,
                tags.join(" | ")
            );
        }
    }
    Ok(())
}

fn mem_command(args: &[String]) -> Result<()> {
    const MAX_MEM_RECONSTRUCT_LEN: usize = 16 * 1024 * 1024;
    let usage = "用法: runidbg-cli mem <trace.idx> --addr <hex> [--len N] [--at <seq>] [--ext <trace.ext>] [--tid <tid>] [--hex|--hexdump|--out <file.bin>]";
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help") {
        if args.is_empty() {
            bail!("{usage}");
        }
        eprintln!("{usage}");
        return Ok(());
    }
    let idx_path = PathBuf::from(&args[0]);
    let mut ext_path: Option<PathBuf> = None;
    let mut tid: Option<u64> = None;
    let mut addr: Option<u64> = None;
    let mut len: usize = 64;
    let mut at_seq: u32 = u32::MAX;
    let mut hex_only = false;
    let mut out_path: Option<PathBuf> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ext" => {
                ext_path = Some(PathBuf::from(take_flag_value(
                    args, &mut i, "mem", "--ext",
                )?));
            }
            "--tid" => {
                tid = Some(parse_u64_hex_or_dec(take_flag_value(
                    args, &mut i, "mem", "--tid",
                )?)?);
            }
            "--addr" => {
                let v = take_flag_value(args, &mut i, "mem", "--addr")?;
                addr = Some(parse_u64_hex_or_dec(v)?);
            }
            "--len" => {
                let v = take_flag_value(args, &mut i, "mem", "--len")?;
                len = v.parse::<usize>().context("无效的 --len 值")?;
                if len == 0 || len > MAX_MEM_RECONSTRUCT_LEN {
                    bail!("mem --len 必须在 1..={MAX_MEM_RECONSTRUCT_LEN} 之间");
                }
            }
            "--at" | "--at-seq" => {
                let flag = args[i].as_str();
                let v = take_flag_value(args, &mut i, "mem", flag)?;
                let n = parse_u64_hex_or_dec(v)?;
                at_seq = n.min(u32::MAX as u64) as u32;
            }
            "--hex" => {
                hex_only = true;
                i += 1;
            }
            "--hexdump" => {
                hex_only = false;
                i += 1;
            }
            "--out" => {
                out_path = Some(PathBuf::from(take_flag_value(
                    args, &mut i, "mem", "--out",
                )?));
            }
            other => bail!("mem 未知参数: {other}"),
        }
    }
    let target_addr = addr.ok_or_else(|| anyhow::anyhow!("mem 必须提供 --addr <hex>"))?;
    let reader = open_trace_reader(&idx_path, ext_path.as_deref(), tid)?;
    warn_if_missing_ext(&reader, &idx_path);
    let bytes = reader.reconstruct_mem_at(target_addr, len, at_seq);
    let known = bytes.iter().filter(|b| b.is_some()).count();
    let seq_label = if at_seq == u32::MAX {
        "END".to_string()
    } else {
        at_seq.to_string()
    };

    if let Some(out) = out_path {
        let raw: Vec<u8> = bytes.iter().map(|b| b.unwrap_or(0)).collect();
        fs::write(&out, &raw)?;
        println!(
            "已导出重建内存 0x{target_addr:016x} ({len}B, 已知 {known}/{len}B, at_seq={seq_label}) 到 {}",
            out.display()
        );
        return Ok(());
    }
    if hex_only {
        let cap = len
            .checked_mul(2)
            .ok_or_else(|| anyhow::anyhow!("mem --len 过大导致缓冲区溢出"))?;
        let mut s = String::with_capacity(cap);
        for b in &bytes {
            match b {
                Some(v) => s.push_str(&format!("{v:02x}")),
                None => s.push_str("??"),
            }
        }
        println!("{s}");
        return Ok(());
    }
    println!(
        "# 内存重建: addr=0x{target_addr:016x} len={len}B at_seq={seq_label} known={known}/{len}"
    );
    for row in (0..len).step_by(16) {
        let row_addr = target_addr.wrapping_add(row as u64);
        let mut hex_col = String::with_capacity(48);
        let mut ascii_col = String::with_capacity(16);
        for col in 0..16 {
            if let Some(mb) = bytes.get(row + col) {
                match *mb {
                    Some(v) => {
                        hex_col.push_str(&format!("{v:02x} "));
                        ascii_col.push(if v.is_ascii_graphic() || v == b' ' {
                            v as char
                        } else {
                            '.'
                        });
                    }
                    None => {
                        hex_col.push_str("?? ");
                        ascii_col.push('?');
                    }
                }
            } else {
                hex_col.push_str("   ");
            }
        }
        println!("0x{row_addr:016x}: {hex_col} |{ascii_col}|");
    }
    Ok(())
}

fn strings_command(args: &[String]) -> Result<()> {
    let usage = "用法: runidbg-cli strings <trace.idx|.rtrace> [--ext <trace.ext>] [--tid <tid>] [--base <hex>] [--elf <lib.so[@base]>]\n\
                   [--min-len N] [--max-len N] [--seq-range <start>..<end>] [--only-writes|--only-reads] [--final-only] [--dedup-addr]\n\
                   [--no-hle] [--utf16] [--filter <substr>] [--sort seq|hits|len] [--limit N] [--json]";
    if args.is_empty() {
        bail!("{usage}");
    }
    if args[0] == "-h" || args[0] == "--help" {
        eprintln!("{usage}");
        return Ok(());
    }
    let idx_path = PathBuf::from(&args[0]);
    let mut ext_path: Option<PathBuf> = None;
    let mut tid: Option<u64> = None;
    let mut base_addr: u64 = 0;
    let mut elf_sources: Vec<ElfSymbolSource> = Vec::new();
    let mut opts = StringScanOptions::default();
    let mut only_writes = false;
    let mut only_reads = false;
    let mut json_out = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ext" => {
                ext_path = Some(PathBuf::from(take_flag_value(
                    args, &mut i, "strings", "--ext",
                )?));
            }
            "--tid" => {
                tid = Some(parse_u64_hex_or_dec(take_flag_value(
                    args, &mut i, "strings", "--tid",
                )?)?);
            }
            "--base" => {
                base_addr =
                    parse_u64_hex_or_dec(take_flag_value(args, &mut i, "strings", "--base")?)?;
            }
            "--elf" => {
                let spec = take_flag_value(args, &mut i, "strings", "--elf")?;
                elf_sources.push(parse_elf_source_spec(spec).map_err(|e| anyhow::anyhow!(e))?);
            }
            "--min-len" => {
                opts.min_len = take_flag_value(args, &mut i, "strings", "--min-len")?
                    .parse::<usize>()
                    .context("无效的 --min-len 值")?
                    .clamp(2, 64);
            }
            "--max-len" => {
                opts.max_len = take_flag_value(args, &mut i, "strings", "--max-len")?
                    .parse::<usize>()
                    .context("无效的 --max-len 值")?
                    .clamp(2, 4096);
            }
            "--seq-range" => {
                let (s, e) =
                    parse_seq_range(take_flag_value(args, &mut i, "strings", "--seq-range")?)?;
                opts.min_seq = s.map(|v| v.min(u32::MAX as usize) as u32);
                opts.max_seq = e.map(|v| v.min(u32::MAX as usize) as u32);
            }
            "--only-writes" => {
                only_writes = true;
                i += 1;
            }
            "--only-reads" => {
                only_reads = true;
                i += 1;
            }
            "--final-only" => {
                opts.final_only = true;
                i += 1;
            }
            "--dedup-addr" => {
                opts.dedup_addr = true;
                i += 1;
            }
            "--no-hle" => {
                opts.include_hle = false;
                i += 1;
            }
            "--utf16" => {
                opts.include_utf16 = true;
                i += 1;
            }
            "--filter" => {
                opts.filter =
                    Some(take_raw_flag_value(args, &mut i, "strings", "--filter")?.to_string());
            }
            "--sort" => {
                opts.sort_by = match take_flag_value(args, &mut i, "strings", "--sort")? {
                    "seq" | "first" => StringSortBy::FirstSeq,
                    "hits" | "count" => StringSortBy::Hits,
                    "len" | "length" => StringSortBy::Length,
                    other => bail!("strings 无效 --sort 值: {other}（支持 seq|hits|len）"),
                };
            }
            "--limit" => {
                let lim: usize = take_flag_value(args, &mut i, "strings", "--limit")?
                    .parse()
                    .context("无效的 --limit 值")?;
                if lim == 0 {
                    bail!("strings 参数 --limit 必须 >= 1");
                }
                opts.limit = lim;
            }
            "--json" => {
                json_out = true;
                i += 1;
            }
            other => bail!("strings 未知参数: {other}"),
        }
    }
    if only_writes && only_reads {
        bail!("--only-writes 与 --only-reads 互斥，请只提供其中一个");
    }
    if only_writes {
        opts.include_reads = false;
    }
    if only_reads {
        opts.include_writes = false;
    }
    let reader = open_trace_reader(&idx_path, ext_path.as_deref(), tid)?;
    warn_if_missing_ext(&reader, &idx_path);
    let mut resolver = SymbolResolver::from_reader(&reader, base_addr);
    for src in &elf_sources {
        resolver.load_elf(&src.path, src.base_override)?;
    }
    let hits = reader.scan_strings(&opts);
    if json_out {
        let items: Vec<String> = hits
            .iter()
            .map(|h| {
                let sym = resolver.format_rel_and_sym(h.first_pc);
                format!(
                    "{{\"value\":{},\"encoding\":{},\"byte_len\":{},\"truncated\":{},\"addr\":\"0x{:x}\",\"first_seq\":{},\"first_pc\":\"0x{:x}\",\"symbol\":{},\"source\":{},\"hits\":{}}}",
                    json_str(&h.value),
                    json_str(h.encoding),
                    h.byte_len,
                    h.truncated,
                    h.addr,
                    h.first_seq,
                    h.first_pc,
                    json_str(sym.trim()),
                    json_str(h.source),
                    h.hit_count
                )
            })
            .collect();
        println!(
            "{{\"total_insns\":{},\"total_ext\":{},\"count\":{},\"strings\":[{}]}}",
            reader.len(),
            reader.ext_len(),
            hits.len(),
            items.join(",")
        );
    } else {
        print!(
            "{}",
            format_strings_report(&hits, &resolver, reader.len(), reader.ext_len())
        );
    }
    Ok(())
}

fn funcs_command(args: &[String]) -> Result<()> {
    let usage = "用法: runidbg-cli funcs <trace.idx|.rtrace> [--ext <trace.ext>] [--tid <tid>] [--base <hex>] [--elf <lib.so[@base]>]\n\
                   [--seq-range <start>..<end>] [--min-calls N] [--min-insns N] [--sort insns|calls|seq|addr] [--limit|--top N]";
    if args.is_empty() {
        bail!("{usage}");
    }
    if args[0] == "-h" || args[0] == "--help" {
        eprintln!("{usage}");
        return Ok(());
    }
    let idx_path = PathBuf::from(&args[0]);
    let mut ext_path: Option<PathBuf> = None;
    let mut tid: Option<u64> = None;
    let mut opts = FuncIdentifyOptions::default();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ext" => {
                ext_path = Some(PathBuf::from(take_flag_value(
                    args, &mut i, "funcs", "--ext",
                )?));
            }
            "--tid" => {
                tid = Some(parse_u64_hex_or_dec(take_flag_value(
                    args, &mut i, "funcs", "--tid",
                )?)?);
            }
            "--base" => {
                opts.base_addr =
                    parse_u64_hex_or_dec(take_flag_value(args, &mut i, "funcs", "--base")?)?;
            }
            "--elf" => {
                let spec = take_flag_value(args, &mut i, "funcs", "--elf")?;
                opts.elf_sources
                    .push(parse_elf_source_spec(spec).map_err(|e| anyhow::anyhow!(e))?);
            }
            "--seq-range" => {
                let (s, e) =
                    parse_seq_range(take_flag_value(args, &mut i, "funcs", "--seq-range")?)?;
                opts.min_seq = s.map(|v| v.min(u32::MAX as usize) as u32);
                opts.max_seq = e.map(|v| v.min(u32::MAX as usize) as u32);
            }
            "--min-calls" => {
                opts.min_calls = take_flag_value(args, &mut i, "funcs", "--min-calls")?
                    .parse()
                    .context("无效的 --min-calls 值")?;
            }
            "--min-insns" => {
                opts.min_insns = take_flag_value(args, &mut i, "funcs", "--min-insns")?
                    .parse()
                    .context("无效的 --min-insns 值")?;
            }
            "--sort" => {
                opts.sort_by = match take_flag_value(args, &mut i, "funcs", "--sort")? {
                    "insns" | "hot" => FuncSortBy::TotalInsns,
                    "calls" | "count" => FuncSortBy::Calls,
                    "seq" | "first" => FuncSortBy::FirstSeq,
                    "addr" | "pc" => FuncSortBy::Addr,
                    other => bail!("funcs 无效 --sort 值: {other}（支持 insns|calls|seq|addr）"),
                };
            }
            "--limit" | "--top" => {
                let flag = args[i].as_str();
                let lim: usize = take_flag_value(args, &mut i, "funcs", flag)?
                    .parse()
                    .context("无效的 --limit/--top 值")?;
                if lim == 0 {
                    bail!("funcs 参数 {flag} 必须 >= 1");
                }
                opts.limit = lim;
            }
            other => bail!("funcs 未知参数: {other}"),
        }
    }
    let reader = open_trace_reader(&idx_path, ext_path.as_deref(), tid)?;
    warn_if_missing_ext(&reader, &idx_path);
    let (report, resolver) = reader.identify_functions(&opts)?;
    print!("{}", report.format_summary(&resolver));
    Ok(())
}

fn regs_command(args: &[String]) -> Result<()> {
    let usage = "用法: runidbg-cli regs <trace.idx|.rtrace> --at <seq> [--ext <trace.ext>] [--tid <tid>] [--base <hex>] [--elf <lib.so[@base]>] [--json]";
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help") {
        if args.is_empty() {
            bail!("{usage}");
        }
        eprintln!("{usage}");
        return Ok(());
    }
    let idx_path = PathBuf::from(&args[0]);
    let mut ext_path: Option<PathBuf> = None;
    let mut tid: Option<u64> = None;
    let mut at_idx: Option<usize> = None;
    let mut base_addr: u64 = 0;
    let mut elf_sources: Vec<ElfSymbolSource> = Vec::new();
    let mut json_out = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ext" => {
                ext_path = Some(PathBuf::from(take_flag_value(
                    args, &mut i, "regs", "--ext",
                )?));
            }
            "--tid" => {
                tid = Some(parse_u64_hex_or_dec(take_flag_value(
                    args, &mut i, "regs", "--tid",
                )?)?);
            }
            "--at" => {
                at_idx = Some(
                    take_flag_value(args, &mut i, "regs", "--at")?
                        .parse()
                        .context("无效的 --at 序号")?,
                );
            }
            "--base" => {
                base_addr = parse_u64_hex_or_dec(take_flag_value(args, &mut i, "regs", "--base")?)?;
            }
            "--elf" => {
                let spec = take_flag_value(args, &mut i, "regs", "--elf")?;
                elf_sources.push(parse_elf_source_spec(spec).map_err(|e| anyhow::anyhow!(e))?);
            }
            "--json" => {
                json_out = true;
                i += 1;
            }
            other => bail!("regs 未知参数: {other}"),
        }
    }
    let target = at_idx.ok_or_else(|| anyhow::anyhow!("regs 必须指定 --at <seq>"))?;
    let reader = open_trace_reader(&idx_path, ext_path.as_deref(), tid)?;
    warn_if_missing_ext(&reader, &idx_path);
    if base_addr == 0 {
        if let Some(saved) = reader.archive_base_addr() {
            base_addr = saved;
        }
    }
    let mut resolver = SymbolResolver::from_reader(&reader, base_addr);
    for src in &elf_sources {
        resolver.load_elf(&src.path, src.base_override)?;
    }
    let eff_idx = target.min(reader.len().saturating_sub(1));
    let (regs, pc_opt) = reader.reconstruct_regs_at(eff_idx);
    let pc = pc_opt.unwrap_or(0);
    let asm = reader
        .get(eff_idx)
        .map(|rec| decode_instruction_with_options(rec.pc, rec.opcode, None, false))
        .unwrap_or_default();
    if json_out {
        let mut rfields = Vec::with_capacity(32);
        for (idx, val) in regs.iter().enumerate() {
            let name = if idx == 31 {
                "SP".to_string()
            } else {
                format!("X{idx}")
            };
            rfields.push(format!("\"{name}\":{}", json_opt_u64_hex(*val)));
        }
        println!(
            "{{\"idx\":{},\"pc\":\"0x{:x}\",\"symbol\":{},\"asm\":{},\"regs\":{{{}}}}}",
            eff_idx,
            pc,
            json_str(resolver.format_rel_and_sym(pc).trim()),
            json_str(&asm),
            rfields.join(",")
        );
    } else {
        println!(
            "# 寄存器完整快照 @ #{:06} pc=0x{:016x}{} | {}",
            eff_idx,
            pc,
            resolver.format_rel_and_sym(pc),
            asm
        );
        for row in 0..16 {
            let i0 = row * 2;
            let i1 = row * 2 + 1;
            let fmt_slot = |idx: usize| -> String {
                let name = if idx == 31 {
                    "SP ".to_string()
                } else {
                    format!("X{idx:<2}")
                };
                match regs[idx] {
                    Some(v) => format!("{name} = 0x{v:016x}"),
                    None => format!("{name} = <unknown>         "),
                }
            };
            println!("  {}    {}", fmt_slot(i0), fmt_slot(i1));
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let raw_args: Vec<String> = env::args().collect();
    let mut log_level: Option<String> = None;
    let mut log_format = "compact".to_string();
    let mut args = Vec::with_capacity(raw_args.len());
    if let Some(bin) = raw_args.first() {
        args.push(bin.clone());
    }
    let mut idx = 1;
    while idx < raw_args.len() {
        match raw_args[idx].as_str() {
            "--log-level" if idx + 1 < raw_args.len() => {
                log_level = Some(raw_args[idx + 1].clone());
                idx += 2;
            }
            "--log-format" if idx + 1 < raw_args.len() => {
                log_format = raw_args[idx + 1].clone();
                idx += 2;
            }
            _ => {
                args.extend_from_slice(&raw_args[idx..]);
                break;
            }
        }
    }

    if args.len() < 2 {
        print_usage();
        return Ok(());
    }

    let cmd = args[1].as_str();
    let default_level = match cmd {
        "serve" | "debug" => "info",
        _ => "warn",
    };
    runidbg_arm64_emu_tracer::logging::init_logging(
        log_level.as_deref().unwrap_or(default_level),
        &log_format,
    );

    match cmd {
        "run" => return run_js_command(&args[2..]),
        "serve" => return serve_rpc_command(&args[2..]),
        "mcp" => return mcp_command(&args[2..]),
        "debug" => return debug_gdb_command(&args[2..]),
        "tape" => return tape_command(&args[2..]),
        "threads" => return threads_command(&args[2..]),
        "asm" => return asm_command(&args[2..]),
        "diff" => return diff_command(&args[2..]),
        "batch-diff" => return batch_diff_command(&args[2..]),
        "triage" => return triage_command(&args[2..]),
        "regs" => return regs_command(&args[2..]),
        "taint" => return taint_command(&args[2..]),
        "decompile" => return decompile_command(&args[2..]),
        "vm" => return vm_command(&args[2..]),
        "mem" => return mem_command(&args[2..]),
        "strings" => return strings_command(&args[2..]),
        "funcs" | "functions" => return funcs_command(&args[2..]),
        "pack" => return pack_command(&args[2..]),
        "unpack" => return unpack_command(&args[2..]),
        "init-types" => return init_types_command(&args[2..]),
        "-h" | "--help" | "help" => {
            print_usage();
            return Ok(());
        }
        _ => {}
    }

    if args.len() < 3 {
        print_usage();
        return Ok(());
    }

    let idx_path = PathBuf::from(&args[2]);
    let mut ext_path: Option<PathBuf> = None;
    let mut tid: Option<u64> = None;
    let mut skip: usize = 0;
    let mut limit: usize = usize::MAX;
    let mut val_filter: Option<u64> = None;
    let mut addr_filter: Option<u64> = None;
    let mut addr_len: u64 = 1;
    let mut min_seq: Option<usize> = None;
    let mut max_seq: Option<usize> = None;
    let mut only_writes = false;
    let mut only_reads = false;
    let mut include_hle = true;
    let mut pc_filter_spec: Option<String> = None;
    let mut ascii_filter: Option<String> = None;
    let mut bytes_filter: Option<Vec<u8>> = None;
    let mut base_addr: u64 = 0;
    let mut elf_sources: Vec<ElfSymbolSource> = Vec::new();
    let mut show_opcode = false;
    let mut top_n: usize = 20;
    let mut max_depth: usize = 4;
    let mut min_insns: usize = 1000;
    let mut out_path: Option<PathBuf> = None;
    let mut json_out = false;

    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--ext" => {
                ext_path = Some(PathBuf::from(take_flag_value(&args, &mut i, cmd, "--ext")?));
            }
            "--tid" => {
                tid = Some(parse_u64_hex_or_dec(take_flag_value(
                    &args, &mut i, cmd, "--tid",
                )?)?);
            }
            "--skip" => {
                skip = take_flag_value(&args, &mut i, cmd, "--skip")?
                    .parse()
                    .context("无效的 --skip 值")?;
            }
            "--limit" => {
                limit = take_flag_value(&args, &mut i, cmd, "--limit")?
                    .parse()
                    .context("无效的 --limit 值")?;
            }
            "--val" => {
                val_filter = Some(parse_u64_hex_or_dec(take_flag_value(
                    &args, &mut i, cmd, "--val",
                )?)?);
            }
            "--addr" => {
                addr_filter = Some(parse_u64_hex_or_dec(take_flag_value(
                    &args, &mut i, cmd, "--addr",
                )?)?);
            }
            "--len" => {
                addr_len = take_flag_value(&args, &mut i, cmd, "--len")?
                    .parse::<u64>()
                    .context("无效的 --len 值")?;
                if addr_len == 0 {
                    bail!("--len 必须 >= 1");
                }
            }
            "--seq-range" => {
                let v = take_flag_value(&args, &mut i, cmd, "--seq-range")?;
                let (s, e) = parse_seq_range(v)?;
                min_seq = s;
                max_seq = e;
            }
            "--min-seq" => {
                min_seq = Some(
                    take_flag_value(&args, &mut i, cmd, "--min-seq")?
                        .parse()
                        .context("无效的 --min-seq 值")?,
                );
            }
            "--max-seq" => {
                max_seq = Some(
                    take_flag_value(&args, &mut i, cmd, "--max-seq")?
                        .parse()
                        .context("无效的 --max-seq 值")?,
                );
            }
            "--only-writes" => {
                only_writes = true;
                i += 1;
            }
            "--only-reads" => {
                only_reads = true;
                i += 1;
            }
            "--no-hle" => {
                include_hle = false;
                i += 1;
            }
            "--pc" => {
                pc_filter_spec = Some(take_flag_value(&args, &mut i, cmd, "--pc")?.to_string());
            }
            "--ascii" => {
                ascii_filter =
                    Some(take_raw_flag_value(&args, &mut i, cmd, "--ascii")?.to_string());
            }
            "--bytes" => {
                bytes_filter = Some(parse_hex_bytes(take_flag_value(
                    &args, &mut i, cmd, "--bytes",
                )?)?);
            }
            "--base" => {
                base_addr = parse_u64_hex_or_dec(take_flag_value(&args, &mut i, cmd, "--base")?)?;
            }
            "--elf" => {
                let spec = take_flag_value(&args, &mut i, cmd, "--elf")?;
                elf_sources.push(parse_elf_source_spec(spec).map_err(|e| anyhow::anyhow!(e))?);
            }
            "--opcode" | "--opcodes" => {
                show_opcode = true;
                i += 1;
            }
            "--top" => {
                top_n = take_flag_value(&args, &mut i, cmd, "--top")?
                    .parse()
                    .context("无效的 --top 值")?;
            }
            "--max-depth" => {
                max_depth = take_flag_value(&args, &mut i, cmd, "--max-depth")?
                    .parse()
                    .context("无效的 --max-depth 值")?;
            }
            "--min-insns" => {
                min_insns = take_flag_value(&args, &mut i, cmd, "--min-insns")?
                    .parse()
                    .context("无效的 --min-insns 值")?;
            }
            "--out" => {
                out_path = Some(PathBuf::from(take_flag_value(&args, &mut i, cmd, "--out")?));
            }
            "--json" => {
                json_out = true;
                i += 1;
            }
            other => bail!("未知参数: {other}"),
        }
    }

    let reader = open_trace_reader(&idx_path, ext_path.as_deref(), tid)?;
    warn_if_missing_ext(&reader, &idx_path);
    let explicit_base = (base_addr != 0).then_some(base_addr);
    if base_addr == 0 {
        if let Some(saved_base) = reader.archive_base_addr() {
            base_addr = saved_base;
        }
    }
    let pc_filter = match pc_filter_spec {
        Some(ref spec) => Some(resolve_pc_spec(spec, &reader, explicit_base)?),
        None => None,
    };

    let mut resolver = SymbolResolver::from_reader(&reader, base_addr);
    for src in &elf_sources {
        resolver.load_elf(&src.path, src.base_override)?;
    }
    let format_rel = |pc: u64| -> String { resolver.format_rel_and_sym(pc) };

    match cmd {
        "dump" => {
            println!(
                "# trace.idx: {} 条指令 | trace.ext: {} 条扩展事件 | 模块表: {} 个",
                reader.len(),
                reader.ext_len(),
                resolver.modules().len()
            );
            let start = min_seq.unwrap_or(skip).min(reader.len());
            let range_end = max_seq
                .map(|m| m.saturating_add(1).min(reader.len()))
                .unwrap_or_else(|| reader.len());
            let end = range_end.min(start.saturating_add(limit));

            // 若打印窗口内含 `svc #0`，前向维护 X0..X8 并按需精确重建 C 字符串以自动内联翻译系统调用与路径参数
            let has_svc_in_window =
                (start..end).any(|idx| reader.get(idx).is_some_and(|r| r.opcode == 0xd400_0001));
            let mut live_regs: [Option<u64>; 32] = if has_svc_in_window {
                reader.reconstruct_regs_at(start).0
            } else {
                [None; 32]
            };

            for idx in start..end {
                if let Some(rec) = reader.get(idx) {
                    let pc = rec.pc;
                    let op = rec.opcode;
                    let deltas = reader.reg_deltas_for(idx);
                    let primary = deltas.first().copied();
                    let svc_suffix = if op == 0xd400_0001 {
                        if let Some(nr) = live_regs[8] {
                            let sargs = [
                                live_regs[0],
                                live_regs[1],
                                live_regs[2],
                                live_regs[3],
                                live_regs[4],
                                live_regs[5],
                            ];
                            // 当返回值与入口 X0 相同（如 clock_gettime(0, tp) -> 0）时，reg_deltas 无 X0 变化，回退 live_regs[0]
                            let next_contiguous = reader
                                .get(idx + 1)
                                .is_some_and(|n| n.seq_low32 == rec.seq_low32.wrapping_add(1));
                            let ret_x0 = deltas
                                .iter()
                                .find(|&&(r, _)| r == 0)
                                .map(|&(_, v)| v)
                                .or_else(|| next_contiguous.then_some(live_regs[0]).flatten());
                            let svc_seq = rec.seq_low32;
                            let decoded = format_svc_inline(nr, &sargs, ret_x0, |addr| {
                                if addr < 0x1000 || !reader.has_ext() {
                                    return None;
                                }
                                let snap =
                                    reader.reconstruct_mem_with_reads_at(addr, 128, svc_seq, false);
                                let mut buf = Vec::with_capacity(64);
                                for mb in snap {
                                    let Some(b) = mb else {
                                        break;
                                    };
                                    if b == 0 {
                                        break;
                                    }
                                    if !(0x20..=0x7e).contains(&b) {
                                        return None;
                                    }
                                    buf.push(b);
                                }
                                (!buf.is_empty())
                                    .then(|| String::from_utf8_lossy(&buf).into_owned())
                            });
                            format!(" ; [SVC] {decoded}")
                        } else {
                            String::new()
                        }
                    } else {
                        String::new()
                    };
                    println!(
                        "#{idx:06}{} {}{svc_suffix}",
                        format_rel(pc),
                        decode_instruction_with_options(pc, op, primary, show_opcode)
                    );
                    if has_svc_in_window {
                        let next_rec = reader.get(idx + 1);
                        let next_gap =
                            next_rec.is_some_and(|n| n.seq_low32 != rec.seq_low32.wrapping_add(1));
                        if next_gap {
                            live_regs = [None; 32];
                        } else {
                            if let Some(nr) = next_rec {
                                let mask = nr.reg_diff_mask;
                                if mask != 0 {
                                    for (r, slot) in live_regs.iter_mut().enumerate() {
                                        if (mask & (1u32 << r)) != 0 {
                                            *slot = None;
                                        }
                                    }
                                }
                            }
                            for &(rid, val) in &deltas {
                                if (rid as usize) < 32 {
                                    live_regs[rid as usize] = Some(val);
                                }
                            }
                        }
                    }
                    for &(reg_id, reg_val) in deltas.iter().skip(1) {
                        let name = if reg_id == 31 {
                            "SP".to_string()
                        } else {
                            format!("X{reg_id}")
                        };
                        let hint = format_ascii_hint(reg_val, 8).unwrap_or_default();
                        println!("    [REG] {name} <- 0x{reg_val:016x}{hint}");
                    }
                    if reader.has_ext() {
                        for line in reader.mem_and_hle_lines_for(idx) {
                            println!("{line}");
                        }
                    }
                }
            }
        }
        "search" | "find" => {
            if val_filter.is_none()
                && ascii_filter.is_none()
                && bytes_filter.is_none()
                && addr_filter.is_none()
                && pc_filter.is_none()
            {
                bail!(
                    "{cmd} 需要至少提供一个过滤条件：--val <hex> / --addr <hex> / --pc <hex> / --ascii <str> / --bytes <hex>"
                );
            }
            if only_writes && only_reads {
                bail!("--only-writes 与 --only-reads 互斥，请只提供其中一个");
            }
            if let (Some(lo), Some(hi)) = (min_seq, max_seq) {
                if lo > hi {
                    bail!("--min-seq ({lo}) 不能大于 --max-seq ({hi})");
                }
            }
            let in_seq_range = |s: usize| -> bool {
                if let Some(lo) = min_seq {
                    if s < lo {
                        return false;
                    }
                }
                if let Some(hi) = max_seq {
                    if s > hi {
                        return false;
                    }
                }
                true
            };
            if let Some(target) = val_filter {
                let reg_hits: Vec<_> = reader
                    .search_value_attributed(target)
                    .into_iter()
                    .filter(|(_, rec, _)| in_seq_range(rec.seq_low32 as usize))
                    .collect();
                println!("# 命中寄存器写入值 0x{target:016x}: {} 条", reg_hits.len());
                for (idx, rec, reg_id) in reg_hits.into_iter().take(limit) {
                    let pc = rec.pc;
                    let op = rec.opcode;
                    println!(
                        "#{idx:06}{} {}",
                        format_rel(pc),
                        decode_instruction_with_options(
                            pc,
                            op,
                            Some((reg_id, target)),
                            show_opcode
                        )
                    );
                }
                if reader.has_ext() {
                    let mem_hits: Vec<_> = reader
                        .search_mem_value(target)
                        .into_iter()
                        .filter(|ext| in_seq_range(ext.seq_low32 as usize))
                        .collect();
                    if !mem_hits.is_empty() {
                        println!("# 命中内存读写值 0x{target:016x}: {} 条", mem_hits.len());
                        for ext in mem_hits.into_iter().take(limit) {
                            let seq = ext.seq_low32;
                            let pc = ext.pc;
                            println!(
                                "seq={seq} pc=0x{pc:016x}{} {}",
                                format_rel(pc),
                                BinaryTracer::format_ext_record(&ext).trim()
                            );
                        }
                    }
                }
            }
            if let Some(ref ascii) = ascii_filter {
                let hits: Vec<_> = reader
                    .search_mem_bytes(ascii.as_bytes())
                    .into_iter()
                    .filter(|h| in_seq_range(h.seq_low32 as usize))
                    .collect();
                println!("# 命中内存写入 ASCII \"{ascii}\": {} 条", hits.len());
                for hit in hits.into_iter().take(limit) {
                    println!(
                        "seq={} pc=0x{:016x}{} [MEM W] addr=0x{:016x} len={} (\"{ascii}\")",
                        hit.seq_low32,
                        hit.pc,
                        format_rel(hit.pc),
                        hit.addr,
                        hit.matched_len
                    );
                }
            }
            if let Some(ref pat) = bytes_filter {
                let hits: Vec<_> = reader
                    .search_mem_bytes(pat)
                    .into_iter()
                    .filter(|h| in_seq_range(h.seq_low32 as usize))
                    .collect();
                let hex_str: String = pat.iter().map(|b| format!("{b:02x}")).collect();
                println!("# 命中内存写入字节序列 {hex_str}: {} 条", hits.len());
                for hit in hits.into_iter().take(limit) {
                    println!(
                        "seq={} pc=0x{:016x}{} [MEM W] addr=0x{:016x} len={} ({hex_str})",
                        hit.seq_low32,
                        hit.pc,
                        format_rel(hit.pc),
                        hit.addr,
                        hit.matched_len
                    );
                }
            }
            if let Some(target_addr) = addr_filter {
                let min_s = min_seq.map(|v| v.min(u32::MAX as usize) as u32);
                let max_s = max_seq.map(|v| v.min(u32::MAX as usize) as u32);
                let include_reads = !only_writes;
                let include_writes = !only_reads;
                let hits = reader.query_addr_history_filtered(
                    target_addr,
                    addr_len,
                    min_s,
                    max_s,
                    include_reads,
                    include_writes,
                    include_hle,
                    limit,
                );
                println!(
                    "# 命中访存地址 0x{target_addr:016x} (+{addr_len}B): {} 条",
                    hits.len()
                );
                for hit in hits {
                    let src_part = if hit.src != 0 {
                        format!(" src=0x{:016x}", hit.src)
                    } else {
                        String::new()
                    };
                    println!(
                        "seq={} pc=0x{:016x}{} [{}] addr=0x{:016x} size={} val=0x{:x}{src_part}",
                        hit.seq_low32,
                        hit.pc,
                        format_rel(hit.pc),
                        hit.kind,
                        hit.addr,
                        hit.size,
                        hit.value,
                    );
                }
            }
            if let Some(target_pc) = pc_filter {
                let mut count = 0usize;
                for idx in 0..reader.len() {
                    if let Some(rec) = reader.get(idx) {
                        if !in_seq_range(rec.seq_low32 as usize) {
                            continue;
                        }
                        let pc = rec.pc;
                        if pc == target_pc {
                            if count < limit {
                                let op = rec.opcode;
                                let primary = reader.reg_deltas_for(idx).first().copied();
                                println!(
                                    "#{idx:06}{} {}",
                                    format_rel(pc),
                                    decode_instruction_with_options(pc, op, primary, show_opcode)
                                );
                            }
                            count += 1;
                        }
                    }
                }
                println!("# 命中 PC 0x{target_pc:016x}: {count} 条");
            }
        }
        "calltree" => {
            let total = reader.len().max(1);
            let nodes = reader.build_calltree();
            let filtered: Vec<_> = nodes
                .iter()
                .filter(|n| n.depth <= max_depth && (n.depth == 0 || n.insn_count() >= min_insns))
                .collect();
            if json_out {
                let items: Vec<String> = filtered
                    .iter()
                    .map(|n| {
                        let cnt = n.insn_count();
                        let pct = (cnt as f64) * 100.0 / (total as f64);
                        let sym = format_rel(n.target_pc);
                        format!(
                            "{{\"depth\":{},\"start_idx\":{},\"end_idx\":{},\"insns\":{},\"pct\":{pct:.2},\"target_pc\":\"0x{:x}\",\"symbol\":{},\"caller_pc\":\"0x{:x}\"}}",
                            n.depth,
                            n.start_idx,
                            n.end_idx,
                            cnt,
                            n.target_pc,
                            json_str(sym.trim()),
                            n.caller_pc
                        )
                    })
                    .collect();
                println!(
                    "{{\"total_insns\":{},\"total_nodes\":{},\"nodes\":[{}]}}",
                    reader.len(),
                    nodes.len(),
                    items.join(",")
                );
            } else {
                println!(
                    "# 时间轴调用树: 总指令={} | 总调用节点={} | 显示={} (max_depth={}, min_insns={})",
                    reader.len(),
                    nodes.len(),
                    filtered.len(),
                    max_depth,
                    min_insns
                );
                for node in filtered {
                    let indent = "  ".repeat(node.depth);
                    let cnt = node.insn_count();
                    let pct = (cnt as f64) * 100.0 / (total as f64);
                    let caller_str = if node.caller_pc != 0 {
                        format!(
                            " <- from 0x{:016x}{}",
                            node.caller_pc,
                            format_rel(node.caller_pc)
                        )
                    } else {
                        String::new()
                    };
                    println!(
                        "{indent}[#{:07}..#{:07}] {:>8} insns ({:>5.1}%) 0x{:016x}{}{caller_str}",
                        node.start_idx,
                        node.end_idx,
                        cnt,
                        pct,
                        node.target_pc,
                        format_rel(node.target_pc),
                    );
                }
            }
        }
        "crypto-scan" => {
            let groups = reader.scan_crypto();
            if json_out {
                let items: Vec<String> = groups
                    .iter()
                    .map(|g| {
                        let consts: Vec<String> = g
                            .distinct_constants
                            .iter()
                            .map(|c| format!("\"0x{c:08x}\""))
                            .collect();
                        let ins: Vec<String> = g
                            .input_addrs
                            .iter()
                            .map(|(a, l)| format!("{{\"addr\":\"0x{a:x}\",\"len\":{l}}}"))
                            .collect();
                        let outs: Vec<String> = g
                            .output_addrs
                            .iter()
                            .map(|(a, l)| format!("{{\"addr\":\"0x{a:x}\",\"len\":{l}}}"))
                            .collect();
                        let sym = format_rel(g.first_pc);
                        let start_seq = reader.get(g.start_idx).map(|r| r.seq_low32).unwrap_or(g.start_idx as u32);
                        let end_seq = reader.get(g.end_idx).map(|r| r.seq_low32).unwrap_or(g.end_idx as u32);
                        format!(
                            "{{\"algorithm\":{},\"start_idx\":{},\"end_idx\":{},\"start_seq\":{},\"end_seq\":{},\"first_pc\":\"0x{:x}\",\"symbol\":{},\"hits\":{},\"constants\":[{}],\"inputs\":[{}],\"outputs\":[{}]}}",
                            json_str(g.algorithm),
                            g.start_idx,
                            g.end_idx,
                            start_seq,
                            end_seq,
                            g.first_pc,
                            json_str(sym.trim()),
                            g.hit_count,
                            consts.join(","),
                            ins.join(","),
                            outs.join(",")
                        )
                    })
                    .collect();
                println!(
                    "{{\"total_insns\":{},\"hits\":[{}]}}",
                    reader.len(),
                    items.join(",")
                );
            } else {
                println!(
                    "# 密码学特征扫描: 总指令={} | 命中算法窗口={} 个",
                    reader.len(),
                    groups.len()
                );
                if groups.is_empty() {
                    println!("  (未检出已知标准密码学常量)");
                } else {
                    for g in groups {
                        let consts: Vec<String> = g
                            .distinct_constants
                            .iter()
                            .map(|c| format!("0x{c:08x}"))
                            .collect();
                        let io_hint = if !g.input_addrs.is_empty() || !g.output_addrs.is_empty() {
                            let ins: Vec<String> = g
                                .input_addrs
                                .iter()
                                .map(|(a, l)| format!("0x{a:x}[{l}B]"))
                                .collect();
                            let outs: Vec<String> = g
                                .output_addrs
                                .iter()
                                .map(|(a, l)| format!("0x{a:x}[{l}B]"))
                                .collect();
                            format!(" | in=[{}] out=[{}]", ins.join(", "), outs.join(", "))
                        } else {
                            String::new()
                        };
                        println!(
                            "  {:<16} [#{:07}..#{:07}] pc=0x{:016x}{} hits={:<4} consts=[{}]{io_hint}",
                            g.algorithm,
                            g.start_idx,
                            g.end_idx,
                            g.first_pc,
                            format_rel(g.first_pc),
                            g.hit_count,
                            consts.join(", ")
                        );
                    }
                }
            }
        }
        "stats" => {
            use std::collections::HashMap;
            let mut pc_counts: HashMap<u64, u64> = HashMap::new();
            let mut bl_targets: HashMap<u64, u64> = HashMap::new();
            let total = reader.len();
            for idx in 0..total {
                if let Some(rec) = reader.get(idx) {
                    let pc = rec.pc;
                    let op = rec.opcode;
                    *pc_counts.entry(pc).or_insert(0) += 1;
                    // ARM64 `BL imm26` 编码: top 6 bits == 0b100101 (0x9400_0000..0x97ff_ffff)
                    if (op & 0xFC00_0000) == 0x9400_0000 {
                        let imm26 = ((op & 0x03FF_FFFF) as i32) << 6 >> 6;
                        let target = pc.wrapping_add((imm26 as i64 * 4) as u64);
                        *bl_targets.entry(target).or_insert(0) += 1;
                    }
                }
            }
            let mut top_bl: Vec<(u64, u64)> = bl_targets.into_iter().collect();
            top_bl.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let mut top_pcs: Vec<(u64, u64)> = pc_counts.into_iter().collect();
            top_pcs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            if json_out {
                let bls: Vec<String> = top_bl
                    .iter()
                    .take(top_n)
                    .map(|&(a, c)| {
                        format!(
                            "{{\"addr\":\"0x{a:x}\",\"symbol\":{},\"hits\":{c}}}",
                            json_str(format_rel(a).trim())
                        )
                    })
                    .collect();
                let pcs: Vec<String> = top_pcs
                    .iter()
                    .take(top_n)
                    .map(|&(a, c)| {
                        format!(
                            "{{\"addr\":\"0x{a:x}\",\"symbol\":{},\"hits\":{c}}}",
                            json_str(format_rel(a).trim())
                        )
                    })
                    .collect();
                println!(
                    "{{\"total_insns\":{total},\"unique_pcs\":{},\"ext_events\":{},\"unique_bl_targets\":{},\"top_bl\":[{}],\"top_pcs\":[{}]}}",
                    top_pcs.len(),
                    reader.ext_len(),
                    top_bl.len(),
                    bls.join(","),
                    pcs.join(",")
                );
            } else {
                println!(
                    "# Trace 统计: 总指令={total} | 唯一 PC={} | 扩展事件={} | 唯一 BL 目标={}",
                    top_pcs.len(),
                    reader.ext_len(),
                    top_bl.len()
                );
                println!(
                    "\n=== Top {} 热点调用目标 (BL) ===",
                    top_n.min(top_bl.len())
                );
                for (addr, cnt) in top_bl.into_iter().take(top_n) {
                    println!("  0x{addr:016x}{}  x{cnt}", format_rel(addr));
                }
                println!(
                    "\n=== Top {} 热点指令地址 (PC) ===",
                    top_n.min(top_pcs.len())
                );
                for (addr, cnt) in top_pcs.into_iter().take(top_n) {
                    println!("  0x{addr:016x}{}  x{cnt}", format_rel(addr));
                }
            }
        }
        "export-ida" => {
            let script = reader.export_ida_python(base_addr);
            if let Some(out) = out_path {
                fs::write(&out, &script)?;
                println!("已导出 IDAPython 覆盖率脚本到 {}", out.display());
            } else {
                print!("{script}");
            }
        }
        "export-bn" => {
            let script = reader.export_binja_python(base_addr);
            if let Some(out) = out_path {
                fs::write(&out, &script)?;
                println!("已导出 Binary Ninja 覆盖率脚本到 {}", out.display());
            } else {
                print!("{script}");
            }
        }
        _ => {
            print_usage();
            bail!("不支持的子命令: {cmd}");
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use runidbg_arm64_emu_tracer::tracer::{TraceArchive, TraceReader};
    use runidbg_arm64_emu_tracer::{AndroidEmulator, CpuBackend, RecordConfig};

    fn make_test_dir(tag: &str) -> TempDirGuard {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = env::temp_dir();
        for attempt in 0u32..1000 {
            let dir = base.join(format!(
                "runidbg-cli-test-{tag}-{}-{nanos}-{attempt}",
                std::process::id()
            ));
            if fs::create_dir(&dir).is_ok() {
                return TempDirGuard(dir);
            }
        }
        panic!("failed to create test dir");
    }

    fn record_tiny_rtape(tape_path: &std::path::Path) -> (u64, u64) {
        use runidbg_arm64_emu_tracer::backend::BackendWithData;
        use unicorn_engine::unicorn_const::Prot;

        let mut emu = AndroidEmulator::builder().build().expect("build emu");
        let code_base = 0x4000_0000u64;
        let buf_addr = 0x4001_0000u64;
        {
            let mut mem = std::mem::replace(
                &mut emu.cpu_mut().get_data_mut().mem,
                runidbg_arm64_emu_tracer::memory::MemoryManager::new(0, 0),
            );
            mem.map_labeled(
                emu.cpu_mut(),
                code_base,
                0x1000,
                Prot::READ | Prot::EXEC,
                "[test:code]",
                0,
            )
            .unwrap();
            mem.map_labeled(
                emu.cpu_mut(),
                buf_addr,
                0x1000,
                Prot::READ | Prot::WRITE,
                "[test:data]",
                0,
            )
            .unwrap();
            emu.cpu_mut().get_data_mut().mem = mem;
        }
        let asm = r#"
            mov x2, #1
            str x2, [x0]
            add x2, x2, #1
            str x2, [x0]
            add x2, x2, #1
            str x2, [x0]
            add x2, x2, #1
            str x2, [x0]
            add x2, x2, #1
            str x2, [x0]
            add x2, x2, #1
            str x2, [x0]
            add x2, x2, #1
            str x2, [x0]
            add x2, x2, #1
            str x2, [x0]
            mov x0, x2
            ret
        "#;
        let code = runidbg_arm64_emu_tracer::good64::assemble(asm, code_base).unwrap();
        emu.cpu_mut().mem_write(code_base, &code).unwrap();
        emu.start_time_travel_record(RecordConfig {
            keyframe_interval: 16,
            max_insns: 0,
            capture_jni: false,
        })
        .unwrap();
        let ret = emu.call_address(code_base, &[buf_addr]).unwrap();
        assert_eq!(ret, 8);
        emu.stop_time_travel_record(tape_path).unwrap();
        (code_base, buf_addr)
    }

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|v| (*v).to_string()).collect()
    }

    #[test]
    fn test_parse_pc_range_and_default_rtrace_out() {
        assert_eq!(parse_pc_range("0x1000..0x2000").unwrap(), (0x1000, 0x2000));
        assert_eq!(parse_pc_range("100..200").unwrap(), (100, 200));
        assert!(parse_pc_range("0x2000..0x1000").is_err());
        assert!(parse_pc_range("0x1000..0x1000").is_err());
        assert!(parse_pc_range("0x1000").is_err());

        assert_eq!(
            default_rtrace_out_for_dir(std::path::Path::new("/tmp/my_dir/")),
            PathBuf::from("/tmp/my_dir.rtrace")
        );
        assert_eq!(
            default_rtrace_out_for_dir(std::path::Path::new("/tmp/dir.v1")),
            PathBuf::from("/tmp/dir.v1.rtrace")
        );
        assert_eq!(
            default_rtrace_out_for_dir(std::path::Path::new("slice_0_100")),
            PathBuf::from("slice_0_100.rtrace")
        );
    }

    #[test]
    fn test_tape_slice_threads_pack_unpack_and_tid_cli() {
        let work = make_test_dir("cli_wave3c");
        let tape_path = work.0.join("sample.rtape");
        let (code_base, buf_addr) = record_tiny_rtape(&tape_path);

        // 1. tape info 100% compatible
        tape_command(&s(&["info", tape_path.to_str().unwrap()])).unwrap();

        // 2. tape slice invalid range rejected
        assert!(tape_command(&s(&[
            "slice",
            tape_path.to_str().unwrap(),
            "--start",
            "20",
            "--end",
            "5",
        ]))
        .is_err());

        // 3. tape slice single-thread to dir (with --range & --simd)
        let st_dir = work.0.join("slice_st");
        let range_arg = format!("0x{code_base:x}..0x{:x}", code_base + 0x100);
        tape_command(&s(&[
            "slice",
            tape_path.to_str().unwrap(),
            "--start",
            "0",
            "--end",
            "10",
            "--level",
            "full",
            "--simd",
            "--range",
            &range_arg,
            "--out",
            st_dir.to_str().unwrap(),
            "--json",
        ]))
        .unwrap();
        let st_idx = st_dir.join("slice_0_10.idx");
        assert!(st_idx.is_file());
        assert!(st_dir.join("slice_0_10.ext").is_file());

        // 4. tape slice single-thread directly to .rtrace
        let st_arc = work.0.join("slice_st.rtrace");
        tape_command(&s(&[
            "slice",
            tape_path.to_str().unwrap(),
            "--start",
            "0",
            "--end",
            "10",
            "--level",
            "reg_delta",
            "--out",
            st_arc.to_str().unwrap(),
        ]))
        .unwrap();
        assert!(st_arc.is_file());
        let st_info = TraceArchive::inspect(&st_arc).unwrap();
        assert!(!st_info.is_multi_thread);
        assert!(st_info.idx_insns > 0);

        // 5. tape slice --per-thread directly to dir
        let mt_dir = work.0.join("slice_mt");
        tape_command(&s(&[
            "slice",
            tape_path.to_str().unwrap(),
            "--per-thread",
            "--level",
            "full",
            "--out",
            mt_dir.to_str().unwrap(),
            "--json",
        ]))
        .unwrap();
        assert!(mt_dir.join("threads.json").is_file());

        // 6. tape slice --per-thread directly to .rtrace v2
        let mt_arc = work.0.join("slice_mt_direct.rtrace");
        tape_command(&s(&[
            "slice",
            tape_path.to_str().unwrap(),
            "--per-thread",
            "--level",
            "full",
            "--out",
            mt_arc.to_str().unwrap(),
            "--json",
        ]))
        .unwrap();
        let mt_info = TraceArchive::inspect(&mt_arc).unwrap();
        assert!(mt_info.is_multi_thread);
        assert!(!mt_info.threads.is_empty());
        let primary_tid = mt_info.threads[0].tid;

        // 7. pack multi-thread directory (default <dir>.rtrace)
        pack_command(&s(&[mt_dir.to_str().unwrap()])).unwrap();
        let default_mt_arc = work.0.join("slice_mt.rtrace");
        assert!(default_mt_arc.is_file());
        assert!(
            TraceArchive::inspect(&default_mt_arc)
                .unwrap()
                .is_multi_thread
        );

        // 8. unpack --info and unpack on v2 .rtrace
        unpack_command(&s(&[default_mt_arc.to_str().unwrap(), "--info"])).unwrap();
        let unpacked_mt_dir = work.0.join("unpacked_mt");
        unpack_command(&s(&[
            default_mt_arc.to_str().unwrap(),
            "--out-dir",
            unpacked_mt_dir.to_str().unwrap(),
        ]))
        .unwrap();
        assert!(unpacked_mt_dir.join("threads.json").is_file());

        // 9. threads command across dir, v2 archive, v1 archive, and raw .idx
        for target in [&mt_dir, &default_mt_arc, &st_arc, &st_idx] {
            threads_command(&s(&[target.to_str().unwrap()])).unwrap();
            threads_command(&s(&[target.to_str().unwrap(), "--json"])).unwrap();
            assert!(!TraceReader::list_threads(target).unwrap().is_empty());
        }

        // 10. --tid across offline subcommands & diff --tid-a / --tid-b
        let tid_str = primary_tid.to_string();
        let addr_str = format!("0x{buf_addr:x}");
        let r_dir = open_trace_reader(&mt_dir, None, Some(primary_tid)).unwrap();
        let r_arc = open_trace_reader(&default_mt_arc, None, Some(primary_tid)).unwrap();
        assert_eq!(r_dir.len(), r_arc.len());
        assert!(!r_dir.is_empty());
        assert!(open_trace_reader(&mt_dir, None, Some(999_999)).is_err());

        diff_command(&s(&[
            mt_dir.to_str().unwrap(),
            default_mt_arc.to_str().unwrap(),
            "--tid-a",
            &tid_str,
            "--tid-b",
            &tid_str,
        ]))
        .unwrap();
        regs_command(&s(&[
            mt_dir.to_str().unwrap(),
            "--at",
            "0",
            "--tid",
            &tid_str,
            "--json",
        ]))
        .unwrap();
        mem_command(&s(&[
            default_mt_arc.to_str().unwrap(),
            "--addr",
            &addr_str,
            "--len",
            "8",
            "--tid",
            &tid_str,
            "--hex",
        ]))
        .unwrap();
        strings_command(&s(&[mt_dir.to_str().unwrap(), "--tid", &tid_str])).unwrap();
        funcs_command(&s(&[mt_dir.to_str().unwrap(), "--tid", &tid_str])).unwrap();
        taint_command(&s(&[
            default_mt_arc.to_str().unwrap(),
            "--addr",
            &addr_str,
            "--len",
            "8",
            "--tid",
            &tid_str,
        ]))
        .unwrap();
        decompile_command(&s(&[
            default_mt_arc.to_str().unwrap(),
            "--addr",
            &addr_str,
            "--len",
            "8",
            "--tid",
            &tid_str,
        ]))
        .unwrap();
        // decompile --tid with --verify-trace against a single-thread .idx ref falls back seamlessly
        decompile_command(&s(&[
            default_mt_arc.to_str().unwrap(),
            "--addr",
            &addr_str,
            "--len",
            "8",
            "--tid",
            &tid_str,
            "--verify-trace",
            st_idx.to_str().unwrap(),
        ]))
        .unwrap();
        // decompile --tid with --verify-trace against a multi-thread dir forwards --tid
        let two_tid_dir = work.0.join("two_tid_ref");
        fs::create_dir_all(&two_tid_dir).unwrap();
        fs::copy(
            mt_dir.join(format!("tid_{primary_tid}.idx")),
            two_tid_dir.join(format!("tid_{primary_tid}.idx")),
        )
        .unwrap();
        fs::copy(
            mt_dir.join(format!("tid_{primary_tid}.ext")),
            two_tid_dir.join(format!("tid_{primary_tid}.ext")),
        )
        .unwrap();
        fs::copy(
            mt_dir.join(format!("tid_{primary_tid}.idx")),
            two_tid_dir.join("tid_99999.idx"),
        )
        .unwrap();
        decompile_command(&s(&[
            default_mt_arc.to_str().unwrap(),
            "--addr",
            &addr_str,
            "--len",
            "8",
            "--tid",
            &tid_str,
            "--verify-trace",
            two_tid_dir.to_str().unwrap(),
        ]))
        .unwrap();
        // Multi-thread ref lacking the requested --tid must fail rather than silently opening another tid
        let mismatch_tid_dir = work.0.join("mismatch_tid_ref");
        fs::create_dir_all(&mismatch_tid_dir).unwrap();
        fs::copy(
            mt_dir.join(format!("tid_{primary_tid}.idx")),
            mismatch_tid_dir.join("tid_88888.idx"),
        )
        .unwrap();
        fs::copy(
            mt_dir.join(format!("tid_{primary_tid}.idx")),
            mismatch_tid_dir.join("tid_99999.idx"),
        )
        .unwrap();
        assert!(decompile_command(&s(&[
            default_mt_arc.to_str().unwrap(),
            "--addr",
            &addr_str,
            "--len",
            "8",
            "--tid",
            &tid_str,
            "--verify-trace",
            mismatch_tid_dir.to_str().unwrap(),
        ]))
        .is_err());

        vm_command(&s(&[mt_dir.to_str().unwrap(), "--tid", &tid_str])).unwrap();
        triage_command(&s(&[
            mt_dir.to_str().unwrap(),
            default_mt_arc.to_str().unwrap(),
            "--tid",
            &tid_str,
            "--json",
        ]))
        .unwrap();
    }
}
