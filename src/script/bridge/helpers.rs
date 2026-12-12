use std::fs;
use std::path::{Path, PathBuf};

use rquickjs::{Array, Ctx, Error as JsError, Exception, Function, Object, TypedArray, Value};
use unicorn_engine::Unicorn;

use crate::backend::BackendWithData;
use crate::emulator::EmuState;
use crate::jni::{JObject, JObjectRef, JValue};
use crate::tape::{TapeCheckpointInfo, TapeSummary};
use crate::timetravel::{TimeTravelPlayer, TimeTravelStop, WatchHit, WatchKind};
use crate::tracer::{
    ThreadTraceSummary, TraceArchiveInfo, TraceArchivePackOptions, TraceLevel, TraceReader,
};

use super::super::hooks::with_active_uc;
use super::super::{ScriptHost, SharedHost};

pub(super) fn with_uc<R>(
    ctx: &Ctx<'_>,
    host: &SharedHost,
    emu_id: usize,
    f: impl FnOnce(&mut dyn BackendWithData<EmuState>) -> rquickjs::Result<R>,
) -> rquickjs::Result<R> {
    let mut f = Some(f);
    if let Some(res) = with_active_uc(|uc| (f.take().unwrap())(uc)) {
        return res;
    }
    let mut h = host.try_borrow_mut().map_err(|_| {
        throw_err(
            ctx,
            "当前处于原生/JNI 回调重入上下文，此 API 不可重入调用（请改用支持重入的 getString/getField/setField/getByteArray/newString/describeObject 等接口）",
        )
    })?;
    let entry = h
        .emus
        .get_mut(emu_id)
        .ok_or_else(|| throw_err(ctx, "无效的 emuId"))?;
    (f.take().unwrap())(entry.emu.cpu_mut())
}

/// 仅 Unicorn 后端可用的访问器（供逐指令/内存/Syscall 原生 Hook 使用，其他后端返回明确错误）
pub(super) fn with_unicorn_only<R>(
    ctx: &Ctx<'_>,
    host: &SharedHost,
    emu_id: usize,
    op_name: &str,
    f: impl FnOnce(&mut Unicorn<'static, EmuState>) -> rquickjs::Result<R>,
) -> rquickjs::Result<R> {
    let mut f = Some(f);
    if let Some(res) = with_active_uc(|uc| (f.take().unwrap())(uc)) {
        return res;
    }
    let mut h = host
        .try_borrow_mut()
        .map_err(|_| throw_err(ctx, "当前处于原生/JNI 回调重入上下文，此 API 不可重入调用"))?;
    let entry = h
        .emus
        .get_mut(emu_id)
        .ok_or_else(|| throw_err(ctx, "无效的 emuId"))?;
    let kind = entry.emu.backend_kind();
    let uc = entry.emu.try_uc_mut().ok_or_else(|| {
        throw_err(
            ctx,
            format!("当前后端 `{kind}` 仅支持仿真模式，不支持 `{op_name}`（仅 `unicorn` 后端支持原生指令/内存/Syscall Hook）"),
        )
    })?;
    (f.take().unwrap())(uc)
}

pub(super) fn throw_err(ctx: &Ctx<'_>, msg: impl std::fmt::Display) -> JsError {
    Exception::throw_message(ctx, &msg.to_string())
}

pub(super) fn tape_checkpoint_to_js<'js>(
    ctx: &Ctx<'js>,
    info: &TapeCheckpointInfo,
) -> rquickjs::Result<Object<'js>> {
    let obj = Object::new(ctx.clone())?;
    obj.set("index", info.index as f64)?;
    obj.set("label", info.label.as_str())?;
    obj.set("timestampMs", info.timestamp_ms as f64)?;
    obj.set("sourceBackend", info.source_backend.as_str())?;
    obj.set("insnCount", info.insn_count as f64)?;
    obj.set("isDelta", info.is_delta)?;
    obj.set("storedPages", info.stored_pages as f64)?;
    obj.set("zeroedPages", info.zeroed_pages as f64)?;
    obj.set("removedPages", info.removed_pages as f64)?;
    obj.set("compressedBytes", info.compressed_bytes as f64)?;
    obj.set("uncompressedBytes", info.uncompressed_bytes as f64)?;
    let mods = Array::new(ctx.clone())?;
    for (i, m) in info.modules.iter().enumerate() {
        mods.set(i, m.as_str())?;
    }
    obj.set("modules", mods)?;
    Ok(obj)
}

pub(super) fn tape_summary_to_js<'js>(
    ctx: &Ctx<'js>,
    summary: &TapeSummary,
) -> rquickjs::Result<Object<'js>> {
    let obj = Object::new(ctx.clone())?;
    obj.set("version", summary.version as f64)?;
    obj.set("fileSize", summary.file_size as f64)?;
    let arr = Array::new(ctx.clone())?;
    for (i, cp) in summary.checkpoints.iter().enumerate() {
        arr.set(i, tape_checkpoint_to_js(ctx, cp)?)?;
    }
    obj.set("checkpoints", arr)?;
    if let Some(tl) = &summary.timeline {
        let t = Object::new(ctx.clone())?;
        t.set("startInsn", tl.start_insn as f64)?;
        t.set("endInsn", tl.end_insn as f64)?;
        t.set("keyframeInterval", tl.keyframe_interval as f64)?;
        t.set("eventCount", tl.event_count as f64)?;
        t.set("clockEvents", tl.clock_events as f64)?;
        t.set("jniEvents", tl.jni_events as f64)?;
        t.set("hookEvents", tl.hook_events as f64)?;
        t.set("hostFileCount", tl.host_file_count as f64)?;
        let bms = Array::new(ctx.clone())?;
        for (i, (ins, lbl)) in tl.bookmarks.iter().enumerate() {
            let b = Object::new(ctx.clone())?;
            b.set("insn", *ins as f64)?;
            b.set("label", lbl.as_str())?;
            bms.set(i, b)?;
        }
        t.set("bookmarks", bms)?;
        obj.set("timeline", t)?;
    } else {
        obj.set("timeline", rquickjs::Null)?;
    }
    Ok(obj)
}

pub(super) fn tt_stop_to_js<'js>(
    ctx: &Ctx<'js>,
    player: &TimeTravelPlayer,
    stop: &TimeTravelStop,
) -> rquickjs::Result<Object<'js>> {
    let obj = Object::new(ctx.clone())?;
    let (reason, insn, pc) = match stop {
        TimeTravelStop::Step { insn, pc } => ("step", *insn, *pc),
        TimeTravelStop::Breakpoint { insn, pc } => ("breakpoint", *insn, *pc),
        TimeTravelStop::Watchpoint {
            insn,
            pc,
            addr,
            access_addr,
            size,
            kind,
            is_write,
            value,
        } => {
            obj.set("watchAddr", *addr as f64)?;
            obj.set("watchAddrHex", format!("0x{addr:x}"))?;
            obj.set("watchAccessAddr", *access_addr as f64)?;
            obj.set("watchAccessAddrHex", format!("0x{access_addr:x}"))?;
            obj.set("watchSize", *size as f64)?;
            obj.set(
                "watchKind",
                match kind {
                    WatchKind::Write => "write",
                    WatchKind::Read => "read",
                    WatchKind::Access => "access",
                },
            )?;
            obj.set("watchActualKind", if *is_write { "write" } else { "read" })?;
            let val_u64 = *value as u64;
            obj.set("watchValue", val_u64 as f64)?;
            obj.set("watchValueHex", format!("0x{val_u64:x}"))?;
            ("watchpoint", *insn, *pc)
        }
        TimeTravelStop::LogBegin { insn, pc } => ("log_begin", *insn, *pc),
        TimeTravelStop::LogEnd { insn, pc } => ("log_end", *insn, *pc),
    };
    obj.set("reason", reason)?;
    obj.set("insn", insn as f64)?;
    obj.set("pc", pc as f64)?;
    obj.set("pcHex", format!("0x{pc:016x}"))?;
    obj.set("location", player.describe_location(pc))?;
    Ok(obj)
}

pub(super) fn tt_watch_hit_to_js<'js>(
    ctx: &Ctx<'js>,
    player: &TimeTravelPlayer,
    hit: &WatchHit,
) -> rquickjs::Result<Object<'js>> {
    let obj = Object::new(ctx.clone())?;
    obj.set("insn", hit.insn as f64)?;
    obj.set("pc", hit.pc as f64)?;
    obj.set("pcHex", format!("0x{:016x}", hit.pc))?;
    obj.set("location", player.describe_location(hit.pc))?;
    obj.set("addr", hit.addr as f64)?;
    obj.set("addrHex", format!("0x{:x}", hit.addr))?;
    obj.set("size", hit.size as f64)?;
    obj.set(
        "kind",
        match hit.kind {
            WatchKind::Write => "write",
            WatchKind::Read => "read",
            WatchKind::Access => "access",
        },
    )?;
    obj.set("actualKind", if hit.is_write { "write" } else { "read" })?;
    let val_u64 = hit.value as u64;
    obj.set("value", val_u64 as f64)?;
    obj.set("valueHex", format!("0x{val_u64:x}"))?;
    Ok(obj)
}

pub(super) fn parse_watch_kind(ctx: &Ctx<'_>, s: &str) -> rquickjs::Result<WatchKind> {
    match s.trim().to_ascii_lowercase().as_str() {
        "write" | "w" => Ok(WatchKind::Write),
        "read" | "r" => Ok(WatchKind::Read),
        "access" | "rw" | "a" => Ok(WatchKind::Access),
        other => Err(throw_err(
            ctx,
            format!("无效的观察点类型 `{other}`（支持 write / read / access）"),
        )),
    }
}

pub(super) fn js_addr_to_u64_strict<'js>(ctx: &Ctx<'js>, v: &Value<'js>) -> rquickjs::Result<u64> {
    if v.as_big_int().is_some() {
        // QuickJS 的 BigInt::to_i64 会按 mod 2^64 符号回绕（导致 > i64::MAX 误判负数、>= 2^64 静默回绕），
        // 直接经 JS String(v) 转为精确十进制字符串解析可无损覆盖完整 [0, u64::MAX] 并严格拒绝负数/越界。
        let str_fn = ctx
            .globals()
            .get::<_, Function>("String")
            .map_err(|_| throw_err(ctx, "无法解析 BigInt"))?;
        let s: String = str_fn
            .call((v.clone(),))
            .map_err(|_| throw_err(ctx, "无法序列化 BigInt"))?;
        if s.starts_with('-') {
            return Err(throw_err(ctx, "地址/数值不能为负数"));
        }
        return s
            .parse::<u64>()
            .map_err(|_| throw_err(ctx, "BigInt 地址/数值超出 u64 范围"));
    }
    if let Some(i) = v.as_int() {
        if i < 0 {
            return Err(throw_err(ctx, "地址不能为负数"));
        }
        return Ok(i as u64);
    }
    if let Some(n) = v.as_number() {
        if !n.is_finite() || n < 0.0 || n.fract() != 0.0 {
            return Err(throw_err(ctx, "地址必须为非负整数"));
        }
        if n > 9_007_199_254_740_991.0 {
            return Err(throw_err(
                ctx,
                "数值超过 JS Number 安全整数上限 (2^53 - 1)，会丢失低位精度；请改用 BigInt (0x...n) 或十六进制字符串 (\"0x...\")",
            ));
        }
        return Ok(n as u64);
    }
    if let Some(s) = v.as_string().and_then(|js| js.to_string().ok()) {
        let t = s.trim();
        let parsed = if t.starts_with('+') {
            None
        } else if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
            if hex.starts_with('+') {
                None
            } else {
                u64::from_str_radix(hex, 16).ok()
            }
        } else {
            t.parse::<u64>().ok()
        };
        if let Some(addr) = parsed {
            return Ok(addr);
        }
        return Err(throw_err(ctx, format!("无效的地址字符串: {s}")));
    }
    Err(throw_err(
        ctx,
        "地址必须为非负整数、BigInt 或 0x 十六进制字符串",
    ))
}

pub(super) fn js_val_to_i64_strict<'js>(ctx: &Ctx<'js>, v: &Value<'js>) -> rquickjs::Result<i64> {
    if v.as_big_int().is_some() {
        let str_fn = ctx
            .globals()
            .get::<_, Function>("String")
            .map_err(|_| throw_err(ctx, "无法解析 BigInt"))?;
        let s: String = str_fn
            .call((v.clone(),))
            .map_err(|_| throw_err(ctx, "无法序列化 BigInt"))?;
        return s
            .parse::<i64>()
            .map_err(|_| throw_err(ctx, "BigInt 数值超出 i64 范围"));
    }
    if let Some(i) = v.as_int() {
        return Ok(i64::from(i));
    }
    if let Some(n) = v.as_number() {
        if !n.is_finite() || n.fract() != 0.0 {
            return Err(throw_err(ctx, "数值必须为整数"));
        }
        if n.abs() > 9_007_199_254_740_991.0 {
            return Err(throw_err(
                ctx,
                "数值超过 JS Number 安全整数上限 (±(2^53 - 1))，请改用 BigInt 或字符串",
            ));
        }
        return Ok(n as i64);
    }
    if let Some(s) = v.as_string().and_then(|js| js.to_string().ok()) {
        let t = s.trim();
        let parsed = if let Some(rest) = t.strip_prefix("-0x").or_else(|| t.strip_prefix("-0X")) {
            if rest.starts_with('+') || rest.starts_with('-') {
                None
            } else {
                i128::from_str_radix(rest, 16)
                    .ok()
                    .and_then(|mag| mag.checked_neg())
                    .and_then(|val| i64::try_from(val).ok())
            }
        } else if let Some(rest) = t
            .strip_prefix("+0x")
            .or_else(|| t.strip_prefix("+0X"))
            .or_else(|| t.strip_prefix("0x"))
            .or_else(|| t.strip_prefix("0X"))
        {
            if rest.starts_with('+') || rest.starts_with('-') {
                None
            } else {
                i128::from_str_radix(rest, 16)
                    .ok()
                    .and_then(|val| i64::try_from(val).ok())
            }
        } else {
            t.parse::<i64>().ok()
        };
        if let Some(val) = parsed {
            return Ok(val);
        }
        return Err(throw_err(ctx, format!("无效的有符号整数字符串: {s}")));
    }
    Err(throw_err(
        ctx,
        "数值必须为整数、BigInt 或十进制/0x十六进制字符串",
    ))
}

pub(super) fn require_nonneg_int(ctx: &Ctx<'_>, v: f64, name: &str) -> rquickjs::Result<u64> {
    if !v.is_finite() || v < 0.0 || v.fract() != 0.0 {
        return Err(throw_err(ctx, format!("{name} 必须为非负整数")));
    }
    if v > 9_007_199_254_740_991.0 {
        return Err(throw_err(
            ctx,
            format!("{name} 超过 JS Number 安全整数上限 (2^53 - 1)"),
        ));
    }
    Ok(v as u64)
}

pub(super) fn opt_nonneg_usize<'js>(
    ctx: &Ctx<'js>,
    obj: &Object<'js>,
    key: &str,
    default: usize,
) -> rquickjs::Result<usize> {
    match obj.get::<_, Value<'js>>(key) {
        Ok(v) if !v.is_undefined() && !v.is_null() => {
            let n = v
                .as_number()
                .ok_or_else(|| throw_err(ctx, format!("参数 {key} 必须为非负整数")))?;
            let u = require_nonneg_int(ctx, n, key)?;
            usize::try_from(u).map_err(|_| throw_err(ctx, format!("参数 {key} 超出范围")))
        }
        _ => Ok(default),
    }
}

pub(super) fn opt_bool_strict<'js>(
    ctx: &Ctx<'js>,
    obj: &Object<'js>,
    key: &str,
    default: bool,
) -> rquickjs::Result<bool> {
    match obj.get::<_, Value<'js>>(key) {
        Ok(v) if !v.is_undefined() && !v.is_null() => v
            .as_bool()
            .ok_or_else(|| throw_err(ctx, format!("参数 {key} 必须为布尔值"))),
        _ => Ok(default),
    }
}

pub(super) fn opt_addr_u64<'js>(
    ctx: &Ctx<'js>,
    obj: &Object<'js>,
    key: &str,
) -> rquickjs::Result<u64> {
    match obj.get::<_, Value<'js>>(key) {
        Ok(v) if !v.is_undefined() && !v.is_null() => js_addr_to_u64_strict(ctx, &v),
        _ => Ok(0),
    }
}

pub(super) fn decode_hex_bytes_strict(ctx: &Ctx<'_>, raw: &str) -> rquickjs::Result<Vec<u8>> {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    let mut nibbles: Vec<u8> = Vec::with_capacity(stripped.len());
    for ch in stripped.chars() {
        if ch.is_whitespace() {
            continue;
        }
        let d = ch
            .to_digit(16)
            .ok_or_else(|| throw_err(ctx, format!("解析十六进制字节失败: 非法字符 '{ch}'")))?;
        nibbles.push(d as u8);
    }
    if nibbles.len() % 2 != 0 {
        return Err(throw_err(
            ctx,
            "无效的十六进制长度（必须为偶数个 hex 字符）",
        ));
    }
    let mut out = Vec::with_capacity(nibbles.len() / 2);
    for pair in nibbles.chunks_exact(2) {
        out.push((pair[0] << 4) | pair[1]);
    }
    Ok(out)
}

pub(super) fn js_bytes_or_hex_to_vec<'js>(
    ctx: &Ctx<'js>,
    val: &Value<'js>,
    label: &str,
) -> rquickjs::Result<Vec<u8>> {
    if let Some(s) = val.as_string() {
        let raw = s.to_string()?;
        return decode_hex_bytes_strict(ctx, &raw);
    }
    if let Ok(ta) = TypedArray::<u8>::from_value(val.clone()) {
        let slice = ta
            .as_bytes()
            .ok_or_else(|| throw_err(ctx, format!("{label}: Uint8Array 缓冲区已分离")))?;
        return Ok(slice.to_vec());
    }
    Err(throw_err(
        ctx,
        format!("{label} 期望 Uint8Array 或十六进制字符串"),
    ))
}

pub(super) fn get_tt<'a>(
    ctx: &Ctx<'_>,
    host: &'a ScriptHost,
    tt_id: usize,
) -> rquickjs::Result<&'a TimeTravelPlayer> {
    host.time_travels
        .get(tt_id)
        .and_then(Option::as_ref)
        .ok_or_else(|| throw_err(ctx, "无效或已关闭的 ttId"))
}

pub(super) fn get_tt_mut<'a>(
    ctx: &Ctx<'_>,
    host: &'a mut ScriptHost,
    tt_id: usize,
) -> rquickjs::Result<&'a mut TimeTravelPlayer> {
    host.time_travels
        .get_mut(tt_id)
        .and_then(Option::as_mut)
        .ok_or_else(|| throw_err(ctx, "无效或已关闭的 ttId"))
}

pub(super) fn resolve_script_path(host: &ScriptHost, raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        host.script_dir_stack
            .last()
            .map(|base| base.join(p))
            .unwrap_or_else(|| p.to_path_buf())
    }
}

pub(super) fn parse_trace_level(ctx: &Ctx<'_>, raw: &str) -> rquickjs::Result<TraceLevel> {
    match raw {
        "fast" => Ok(TraceLevel::Fast),
        "reg_delta" | "regdelta" => Ok(TraceLevel::RegDelta),
        "full" => Ok(TraceLevel::Full),
        other => Err(throw_err(
            ctx,
            format!("无效的 trace level `{other}`（仅支持 fast / reg_delta / full）"),
        )),
    }
}

pub(super) fn thread_summary_to_js<'js>(
    ctx: &Ctx<'js>,
    s: &ThreadTraceSummary,
) -> rquickjs::Result<Object<'js>> {
    let o = Object::new(ctx.clone())?;
    o.set("tid", s.tid as f64)?;
    if let Some(ref p) = s.idx_path {
        o.set("idxPath", p.to_string_lossy().as_ref())?;
    } else {
        o.set("idxPath", Value::new_null(ctx.clone()))?;
    }
    if let Some(ref p) = s.ext_path {
        o.set("extPath", p.to_string_lossy().as_ref())?;
    } else {
        o.set("extPath", Value::new_null(ctx.clone()))?;
    }
    o.set("totalInsns", s.total_insns as f64)?;
    o.set("recordedInsns", s.recorded_insns as f64)?;
    o.set("extRecords", s.ext_records as f64)?;
    o.set("droppedInsns", s.dropped_insns as f64)?;
    o.set("droppedExt", s.dropped_ext as f64)?;
    Ok(o)
}

pub(super) fn register_trace_reader<'js>(
    ctx: &Ctx<'js>,
    host: &mut ScriptHost,
    reader: TraceReader,
) -> rquickjs::Result<Object<'js>> {
    let total_insns = reader.len();
    let total_ext = reader.ext_len();
    let missing_ext = reader.missing_ext_warning();
    let recorded_level = reader.recorded_level_name();
    let is_archive = reader.is_archive();
    let archive_base = reader.archive_base_addr();
    let trace_id = host.trace_readers.len();
    host.trace_readers.push(Some(reader));
    let out = Object::new(ctx.clone())?;
    out.set("traceId", trace_id)?;
    out.set("totalInsns", total_insns as f64)?;
    out.set("totalExt", total_ext as f64)?;
    out.set("missingExtWarning", missing_ext)?;
    out.set("isArchive", is_archive)?;
    if let Some(b) = archive_base {
        out.set("archiveBaseAddrHex", format!("0x{b:016x}"))?;
    } else {
        out.set("archiveBaseAddrHex", Value::new_null(ctx.clone()))?;
    }
    if let Some(lvl) = recorded_level {
        out.set("recordedLevel", lvl)?;
    } else {
        out.set("recordedLevel", Value::new_null(ctx.clone()))?;
    }
    Ok(out)
}

pub(super) fn parse_pack_options<'js>(
    ctx: &Ctx<'js>,
    opts: &Object<'js>,
    label: &str,
) -> rquickjs::Result<TraceArchivePackOptions> {
    let mut pack_opts = TraceArchivePackOptions::default();
    if let Ok(v) = opts.get::<_, Value<'js>>("baseAddr") {
        if !v.is_undefined() && !v.is_null() {
            pack_opts.base_addr = js_addr_to_u64_strict(ctx, &v)?;
        }
    }
    if let Ok(v) = opts.get::<_, Value<'js>>("note") {
        if !v.is_undefined() && !v.is_null() {
            let s = v
                .as_string()
                .and_then(|js| js.to_string().ok())
                .ok_or_else(|| throw_err(ctx, format!("{label} 参数 note 必须为字符串")))?;
            pack_opts.note = Some(s);
        }
    }
    if let Ok(v) = opts.get::<_, Value<'js>>("level") {
        if !v.is_undefined() && !v.is_null() {
            let n = v
                .as_number()
                .ok_or_else(|| throw_err(ctx, format!("{label} 参数 level 必须为整数 (0..=9)")))?;
            let u = require_nonneg_int(ctx, n, "level")?;
            if u > 9 {
                return Err(throw_err(
                    ctx,
                    format!("{label} 参数 level 必须在 0..=9 之间，收到 {u}"),
                ));
            }
            pack_opts.compression_level = u as u32;
        }
    }
    Ok(pack_opts)
}

pub(super) fn default_thread_dir_rtrace_path(dir_p: &Path) -> PathBuf {
    if let Some(name) = dir_p.file_name() {
        let mut out_name = name.to_os_string();
        out_name.push(".rtrace");
        match dir_p.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.join(out_name),
            _ => PathBuf::from(out_name),
        }
    } else {
        dir_p.join("trace.rtrace")
    }
}

pub(super) struct TempDirGuard(pub(super) Option<PathBuf>);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        if let Some(dir) = self.0.take() {
            let _ = fs::remove_dir_all(dir);
        }
    }
}

pub(super) fn make_temp_slice_dir() -> PathBuf {
    static TEMP_SLICE_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let seq = TEMP_SLICE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!(
        "runidbg_tt_slice_{}_{}_{}",
        std::process::id(),
        ts,
        seq
    ))
}

pub(super) fn js_val_to_jvalue(v: &Value<'_>) -> JValue {
    if let Some(b) = v.as_bool() {
        JValue::Boolean(b)
    } else if let Some(i) = v.as_int() {
        JValue::Int(i)
    } else if let Some(n) = v.as_number() {
        JValue::Double(n)
    } else if let Some(bi) = v.as_big_int() {
        JValue::Long(bi.clone().to_i64().unwrap_or(0))
    } else {
        JValue::Object(JObjectRef::NULL)
    }
}

pub(super) fn js_field_val_to_jvalue<'js>(
    val: Value<'js>,
    sig_str: &str,
    objects: &mut crate::jni::ObjectTable,
) -> rquickjs::Result<JValue> {
    if val.is_null() || val.is_undefined() {
        Ok(JValue::Object(JObjectRef::NULL))
    } else if let Some(b) = val.as_bool() {
        Ok(JValue::Boolean(b))
    } else if let Some(s) = val.as_string() {
        let rust_s = s.to_string()?;
        let r = if sig_str == "[C" {
            objects.add_char_array(rust_s.encode_utf16().collect::<Vec<u16>>())
        } else {
            objects.add_string(rust_s)
        };
        Ok(JValue::Object(r))
    } else if let Ok(ta) = TypedArray::<u8>::from_value(val.clone()) {
        let r = objects.add_byte_array(ta.as_bytes().unwrap_or(&[]).to_vec());
        Ok(JValue::Object(r))
    } else if let Ok(ta) = TypedArray::<u16>::from_value(val.clone()) {
        let chars: Vec<u16> = ta
            .as_bytes()
            .unwrap_or(&[])
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect();
        let r = objects.add_char_array(chars);
        Ok(JValue::Object(r))
    } else if let Ok(ta) = TypedArray::<i32>::from_value(val.clone()) {
        let ints: Vec<i32> = ta
            .as_bytes()
            .unwrap_or(&[])
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c))
            .collect();
        let r = objects.add_int_array(ints);
        Ok(JValue::Object(r))
    } else if let Ok(ta) = TypedArray::<i64>::from_value(val.clone()) {
        let longs: Vec<i64> = ta
            .as_bytes()
            .unwrap_or(&[])
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| i64::from_le_bytes(c))
            .collect();
        let r = objects.add_long_array(longs);
        Ok(JValue::Object(r))
    } else if let Some(bi) = val.as_big_int() {
        Ok(JValue::Long(bi.clone().to_i64().unwrap_or(0)))
    } else if let Some(n) = val.as_number() {
        Ok(match sig_str {
            "Z" => JValue::Boolean(n != 0.0),
            "B" => JValue::Byte(n as i8),
            "C" => JValue::Char(n as u16),
            "S" => JValue::Short(n as i16),
            "I" => JValue::Int(n as i32),
            "J" => JValue::Long(n as i64),
            "F" => JValue::Float(n as f32),
            "D" => JValue::Double(n),
            _ => {
                let cand = JObjectRef(n as u64);
                if objects.get(cand).is_some() {
                    JValue::Object(cand)
                } else {
                    JValue::Int(n as i32)
                }
            }
        })
    } else {
        Ok(JValue::Object(JObjectRef::NULL))
    }
}

pub(super) fn jvalue_opt_to_js<'js>(
    ctx: &Ctx<'js>,
    stored: Option<JValue>,
) -> rquickjs::Result<Value<'js>> {
    match stored {
        None | Some(JValue::Void) => Ok(Value::new_null(ctx.clone())),
        Some(JValue::Boolean(b)) => Ok(Value::new_bool(ctx.clone(), b)),
        Some(JValue::Byte(v)) => Ok(Value::new_int(ctx.clone(), i32::from(v))),
        Some(JValue::Char(v)) => Ok(Value::new_int(ctx.clone(), i32::from(v))),
        Some(JValue::Short(v)) => Ok(Value::new_int(ctx.clone(), i32::from(v))),
        Some(JValue::Int(v)) => Ok(Value::new_int(ctx.clone(), v)),
        Some(JValue::Long(v)) => Ok(Value::new_number(ctx.clone(), v as f64)),
        Some(JValue::Float(v)) => Ok(Value::new_float(ctx.clone(), f64::from(v))),
        Some(JValue::Double(v)) => Ok(Value::new_float(ctx.clone(), v)),
        Some(JValue::Object(r)) => {
            if r.is_null() {
                Ok(Value::new_null(ctx.clone()))
            } else {
                Ok(Value::new_number(ctx.clone(), r.0 as f64))
            }
        }
    }
}

pub(super) fn object_kind_str(obj: &JObject) -> &'static str {
    match obj {
        JObject::Class { .. } => "class",
        JObject::String(_) => "string",
        JObject::BooleanArray(_) => "boolean[]",
        JObject::ByteArray(_) => "byte[]",
        JObject::CharArray(_) => "char[]",
        JObject::ShortArray(_) => "short[]",
        JObject::IntArray(_) => "int[]",
        JObject::LongArray(_) => "long[]",
        JObject::FloatArray(_) => "float[]",
        JObject::DoubleArray(_) => "double[]",
        JObject::ObjectArray(_) => "object[]",
        JObject::DirectBuffer { .. } => "directBuffer",
        JObject::Custom { .. } => "custom",
        _ => "builtin",
    }
}

pub(super) fn jni_trace_event_to_js<'js>(
    ctx: &Ctx<'js>,
    ev: &crate::jni::JniTraceEvent,
) -> rquickjs::Result<Object<'js>> {
    let obj = Object::new(ctx.clone())?;
    obj.set("seq", ev.seq as f64)?;
    obj.set("op", ev.op.as_str())?;
    obj.set("className", ev.class_name.as_str())?;
    obj.set("targetRef", ev.target_ref as f64)?;
    obj.set("member", ev.member.as_str())?;
    obj.set("sig", ev.sig.as_str())?;
    let args = Array::new(ctx.clone())?;
    for (i, a) in ev.args.iter().enumerate() {
        args.set(i, a.as_str())?;
    }
    obj.set("args", args)?;
    obj.set("ret", ev.ret.as_str())?;
    obj.set("isNull", ev.is_null)?;
    obj.set("handled", ev.handled)?;
    match ev.hook_id {
        Some(id) => obj.set("hookId", id as f64)?,
        None => obj.set("hookId", Value::new_null(ctx.clone()))?,
    }
    Ok(obj)
}

pub(super) fn dex_value_to_js<'js>(
    ctx: &Ctx<'js>,
    val: &crate::loader::DexValue,
) -> rquickjs::Result<Value<'js>> {
    use crate::loader::DexValue;
    match val {
        DexValue::Null => Ok(Value::new_null(ctx.clone())),
        DexValue::Boolean(b) => Ok(Value::new_bool(ctx.clone(), *b)),
        DexValue::Byte(v) => Ok(Value::new_int(ctx.clone(), i32::from(*v))),
        DexValue::Short(v) => Ok(Value::new_int(ctx.clone(), i32::from(*v))),
        DexValue::Char(v) => Ok(Value::new_int(ctx.clone(), i32::from(*v))),
        DexValue::Int(v) => Ok(Value::new_int(ctx.clone(), *v)),
        DexValue::Long(v) => Ok(Value::new_number(ctx.clone(), *v as f64)),
        DexValue::Float(v) => Ok(Value::new_float(ctx.clone(), f64::from(*v))),
        DexValue::Double(v) => Ok(Value::new_float(ctx.clone(), *v)),
        DexValue::String(s) | DexValue::Type(s) => {
            Ok(rquickjs::String::from_str(ctx.clone(), s)?.into_value())
        }
        DexValue::Array(elems) => {
            let arr = Array::new(ctx.clone())?;
            for (i, e) in elems.iter().enumerate() {
                arr.set(i, dex_value_to_js(ctx, e)?)?;
            }
            Ok(arr.into_value())
        }
    }
}

pub(super) fn js_val_to_u64(ctx: &Ctx<'_>, v: &Value<'_>) -> rquickjs::Result<u64> {
    if let Some(i) = v.as_int() {
        Ok(i as i64 as u64)
    } else if let Some(n) = v.as_number() {
        Ok(n as i64 as u64)
    } else if let Some(bi) = v.as_big_int() {
        bi.clone()
            .to_i64()
            .map(|x| x as u64)
            .map_err(|e| throw_err(ctx, format!("BigInt 转换 u64 失败: {e}")))
    } else if let Some(b) = v.as_bool() {
        Ok(u64::from(b))
    } else {
        Err(throw_err(ctx, "期望 number 或 bigint"))
    }
}

pub(super) fn archive_info_to_js<'js>(
    ctx: &Ctx<'js>,
    info: &TraceArchiveInfo,
) -> rquickjs::Result<Object<'js>> {
    let o = Object::new(ctx.clone())?;
    o.set("version", info.version as f64)?;
    o.set("hasExt", info.has_ext)?;
    o.set("compressed", info.compressed)?;
    o.set("isMultiThread", info.is_multi_thread)?;
    let threads_arr = Array::new(ctx.clone())?;
    for (i, t) in info.threads.iter().enumerate() {
        let to = Object::new(ctx.clone())?;
        to.set("tid", t.tid as f64)?;
        to.set("totalInsns", t.total_insns as f64)?;
        to.set("extRecords", t.ext_records as f64)?;
        to.set("idxRawLen", t.idx_raw_len as f64)?;
        to.set("idxCompLen", t.idx_comp_len as f64)?;
        to.set("idxCrc32Hex", format!("0x{:08x}", t.idx_crc32))?;
        to.set("extRawLen", t.ext_raw_len as f64)?;
        to.set("extCompLen", t.ext_comp_len as f64)?;
        to.set("extCrc32Hex", format!("0x{:08x}", t.ext_crc32))?;
        threads_arr.set(i, to)?;
    }
    o.set("threads", threads_arr)?;
    o.set("baseAddr", info.base_addr as f64)?;
    o.set("baseAddrHex", format!("0x{:016x}", info.base_addr))?;
    o.set("idxInsns", info.idx_insns as f64)?;
    o.set("idxRawLen", info.idx_raw_len as f64)?;
    o.set("idxCompLen", info.idx_comp_len as f64)?;
    o.set("idxCrc32Hex", format!("0x{:08x}", info.idx_crc32))?;
    o.set("extEvents", info.ext_events as f64)?;
    o.set("extRawLen", info.ext_raw_len as f64)?;
    o.set("extCompLen", info.ext_comp_len as f64)?;
    o.set("extCrc32Hex", format!("0x{:08x}", info.ext_crc32))?;
    o.set("archiveFileLen", info.archive_file_len as f64)?;
    o.set("ratioPercent", info.ratio_percent())?;
    if let Some(ref lvl) = info.recorded_level {
        o.set("recordedLevel", lvl.as_str())?;
    } else {
        o.set("recordedLevel", Value::new_null(ctx.clone()))?;
    }
    if let Some(ref note) = info.note {
        o.set("note", note.as_str())?;
    } else {
        o.set("note", Value::new_null(ctx.clone()))?;
    }
    o.set("summaryText", info.format_summary())?;
    Ok(o)
}

pub(super) fn apply_nic_js_obj(nic: &mut crate::os::net::VirtualNic, obj: &Object<'_>) {
    if let Ok(name) = obj.get::<_, String>("name") {
        if !name.is_empty() {
            nic.name = name;
        }
    }
    if let Ok(ip_str) = obj.get::<_, String>("ipv4") {
        if let Ok(ip) = ip_str.parse::<std::net::Ipv4Addr>() {
            nic.ipv4 = ip.octets();
        }
    }
    if let Ok(mask_str) = obj.get::<_, String>("netmask") {
        if let Ok(ip) = mask_str.parse::<std::net::Ipv4Addr>() {
            nic.netmask = ip.octets();
        }
    }
    if let Ok(gw_str) = obj.get::<_, String>("gateway") {
        if let Ok(ip) = gw_str.parse::<std::net::Ipv4Addr>() {
            nic.gateway = ip.octets();
        }
    }
    if let Ok(mac_str) = obj.get::<_, String>("mac") {
        let parts: Vec<u8> = mac_str
            .split(':')
            .filter_map(|p| u8::from_str_radix(p.trim(), 16).ok())
            .collect();
        if parts.len() == 6 {
            nic.mac.copy_from_slice(&parts);
        }
    }
    if let Ok(ipv6) = obj.get::<_, String>("ipv6") {
        if !ipv6.is_empty() {
            nic.ipv6 = ipv6;
        }
    }
}
