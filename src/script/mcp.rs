use std::collections::HashMap;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::Result;
use serde_json::{json, Map, Value};

use crate::script::{JsSession, RUNIDBG_DTS};

const MCP_PROTOCOL_VERSION: &str = "2024-11-05";
const DEFAULT_TIMEOUT_MS: u64 = 30_000;
const DEFAULT_MAX_OUTPUT_CHARS: usize = 12_000;
const MIN_MAX_OUTPUT_CHARS: usize = 500;
const MAX_MAX_OUTPUT_CHARS: usize = 200_000;
const DEFAULT_QUERY_LIMIT: usize = 12;
const MAX_QUERY_LIMIT: usize = 50;
const TRUNCATE_HINT: &str =
    "Full value saved in globalThis.$last; filter/slice $last in next execute call.";

const VALID_TOPICS: &[&str] = &[
    "overview",
    "recipes",
    "emu",
    "jni",
    "hook",
    "mem",
    "vfs",
    "net",
    "diag",
    "dex",
    "trace",
    "decompile",
    "vm",
    "tape",
    "timetravel",
    "asm",
];

const OVERVIEW_DOC: &str = r#"# runidbg Code Mode — Overview

## Persistent Globals (shared across `execute` calls)
- `Emu`: create(opts?), loadTape(path, opts?), inspectTape(path), openTimeTravel(path), backends(), asm(src, pc?), relocateAsm(bytes, oldPc, newPc), disasm(bytes, pc?)
- `Trace`: open(p, extOrOpts?), listThreads(p), diff(a, b, max?), diffTaint(a, b, addr, len?, maxInsns?), pack(p, out?, opts?), packThreadDir(dir, out?, opts?), inspectArchive(p), unpack(p, outDir?, opts?)
- `fs`: readBytes(p), readText(p), writeBytes(p, u8), writeText(p, s), exists(p)
- `require(spec)` (CommonJS relative to `cwd`), `hex(Uint8Array)`, `console.log/warn/error`
- `S`: persistent `{}` scratch bag for state across calls (e.g. `S.emu`, `S.mod`, `S.tr`)
- `$last`: raw JS return value of previous successful `execute` (slice/filter after truncation)
- `cwd`: canonical MCP working directory path

## API Topics (`search_api({ topic })` or `search_api({ query })`)
- `emu`        Emu.*, EmuHandle (load, call, runThreads, lastCrash), ModuleHandle, ApkHandle, RegsNamespace
- `jni`        emu.jni.* (hook/hookField/hookMethod, callNative, new*/get*, fields, jni.trace)
- `hook`       emu.hook.* (attach, replace, import, importReplace, code, mem, watch, syscall)
- `mem`        emu.mem.* (alloc/allocScratch/freezeLayout, read*/write*, scan, patch, asm, disasm)
- `vfs`        emu.vfs.* (setProperty, writeFile, mountOverlay, ns clock, setDevice, setAuxv)
- `net`        emu.net.* (enable/disable, setNic, packets, onSend/onRecv)
- `diag`       emu.diag.* (enable/report/generatePatchJs) & CrashReport
- `dex`        emu.loadDex/emu.dex.* (classes, classInfo) & emu.loadApk
- `trace`      emu.trace.* (perThread, dir, traceSimd, tids, openThread) & Trace.* / tr.* (dump, search*, query, strings, funcs, calltree, cryptoScan, simdDeltas, nzcvDelta)
- `decompile`  tr.taintForward/taintBackward, tr.decompileSlice/taintToC, Trace.diffTaint
- `vm`         emu.vm.* (decodeWord, watchRegfile) & tr.vmAnalyze
- `tape`       emu.saveTape/checkpointTape/seekTape, Emu.loadTape/inspectTape, snapshot/restore
- `timetravel` emu.record.*, Emu.openTimeTravel (seekInsn, stepBack, findPrevWrite/Read, traceSlice)
- `asm`        Emu.asm/relocateAsm/disasm, emu.mem.asm/patchAsm/inlineJump/disasm/nop/ret
- `recipes`    4 copy-paste workflows (EnvDiag, Trace+Decompile, Diff+Taint, Tape Relay)

## Critical Pitfalls
1. 64-bit precision: JS `number` loses precision above 2^53. Use `ctx.reg64("x0")` / `emu.regs.get64("x0")` / `mem.readU64(addr)` (`bigint`) for 64-bit hashes, bitops & pointers.
2. Stable heap layout: pass `{ freezeLayout: true }` to `Emu.create()` (or use `emu.mem.allocScratch()`) so host buffers stay in `[host-scratch]` and never shift guest `malloc` addresses.
3. JNI local refs: wrap repeated JNI calls in `emu.jni.withLocalFrame(() => { ... })` to prevent local reference table leaks.
4. Offline `.ext` events: `emu.trace.start({ level: "full", output })` is the ONLY level that records `.ext` (required by `taint*`, `decompileSlice`, `query`, `reconstructMem`, `scanStrings`, `searchAscii`/`searchBytes`). Default `"reg_delta"` produces no `.ext`.
5. Hook timing: `hook.code` / `hook.mem` fire BEFORE execution commits (`BL` return -> hook `blAddr + 4`; `hook.mem` write -> `value64` is incoming value, `mem.readBytes` is old value).
6. Backends: only `backend: "unicorn"` supports Trace/GDB/native hooks; relay heavy init from `"dynarmic"`/`"kvm"` to `"unicorn"` via `.rtape`.
7. `execute` ergonomics: single expressions auto-return (`S.emu.diag.report()`), multi-statement bodies use `return`, `await` works directly, and uncaught guest crashes auto-attach `lastCrash().formatted`."#;

const RECIPES_DOC: &str = r#"# runidbg Code Mode — Recipes

## 1. EnvDiag Patch Loop (missing files / props / JNI / syscalls)
```js
S.emu = Emu.create({ packageName: "com.target.app", device: "pixel8pro", freezeLayout: true });
S.emu.diag.enable();
S.mod = S.emu.load(cwd + "/libtarget.so");
try { S.emu.jniOnLoad(S.mod); } catch (e) { console.log("init err:", e); }
const report = S.emu.diag.report();
const patchJs = S.emu.diag.generatePatchJs(); // paste & refine in next execute()
return { report, patchJs, natives: S.emu.jni.registeredNatives() };
```

## 2. Full Trace + Offline Inspection + Decompile Slice
```js
const out = cwd + "/run.idx";
S.emu.trace.start({ level: "full", output: out, capacity: 500000 });
const ret = S.mod.call("sign", arg0, arg1);
const stats = S.emu.trace.stop();
const tr = Trace.open(out); // auto-loads sibling run.ext
const strings = tr.scanStrings({ finalOnly: true, limit: 20 });
const dec = tr.decompileSlice({ addr: outBufAddr, len: 16, foldRodata: true });
tr.close();
return { ret, stats, strings, verified: dec.verified, cCode: dec.cCode };
```

## 3. Dual-Run Diff + Backward Taint (pinpoint input-dependent bytes)
```js
function runWith(input, idxPath) {
  const e = Emu.create({ freezeLayout: true, timeSecs: 1700000000, clockStepNs: 0 });
  const m = e.load(cwd + "/libtarget.so");
  const buf = e.mem.allocScratch(64);
  e.mem.writeCString(buf, input);
  e.trace.start({ level: "full", output: idxPath });
  const outPtr = m.call("compute", buf, input.length);
  e.trace.stop();
  return outPtr;
}
const outA = runWith("aaaa", cwd + "/a.idx"), outB = runWith("aaab", cwd + "/b.idx");
return { diff: Trace.diff(cwd + "/a.idx", cwd + "/b.idx", 20), taint: Trace.diffTaint(cwd + "/a.idx", cwd + "/b.idx", outA, 16) };
```

## 4. Tape Cross-Backend Relay (fast Dynarmic/KVM init -> Unicorn Trace & TimeTravel)
```js
const tapePath = cwd + "/state.rtape";
const fast = Emu.create({ backend: "dynarmic", freezeLayout: true });
const m = fast.load(cwd + "/libtarget.so");
fast.jniOnLoad(m);
fast.saveTape(tapePath, "after_init");
S.emu = Emu.loadTape(tapePath, { backend: "unicorn", checkpoint: "after_init" });
S.mod = S.emu.module("libtarget.so");
S.emu.record.start({ keyframeInterval: 50000 });
S.mod.call("target_fn", 1, 2);
S.emu.record.stop(cwd + "/tt.rtape");
S.tt = Emu.openTimeTravel(cwd + "/tt.rtape");
return { insns: S.tt.totalInsns, regs: S.tt.regs() };
```"#;

const MCP_CODE_MODE_INIT_JS: &str = r#"
(function (global) {
  global.S = {};
  global.$last = undefined;

  const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
  const _emus = [];
  const MAX_TRACKED_EMUS = 64;
  let _activeTimeoutMs = 0;

  function _trackEmu(emu) {
    if (emu && typeof emu === "object") {
      if (_activeTimeoutMs > 0 && typeof emu.setLimits === "function") {
        try {
          emu.setLimits({ timeoutMs: _activeTimeoutMs, maxInstructions: 0 });
        } catch (_) {}
      }
      _emus.push(emu);
      if (_emus.length > MAX_TRACKED_EMUS) {
        _emus.shift();
      }
    }
    return emu;
  }

  if (global.Emu && typeof global.Emu.create === "function") {
    const _origCreate = global.Emu.create.bind(global.Emu);
    global.Emu.create = function (opts) {
      return _trackEmu(_origCreate(opts));
    };
  }
  if (global.Emu && typeof global.Emu.loadTape === "function") {
    const _origLoadTape = global.Emu.loadTape.bind(global.Emu);
    global.Emu.loadTape = function (path, opts) {
      return _trackEmu(_origLoadTape(path, opts));
    };
  }

  function stripTrailingSemicolons(src) {
    let s = src.trim();
    while (s.endsWith(";")) {
      s = s.slice(0, -1).trimEnd();
    }
    return s;
  }

  function compileSmart(code) {
    const candidate = stripTrailingSemicolons(code);
    if (candidate.length > 0) {
      try {
        return new AsyncFunction("return (\n" + candidate + "\n);");
      } catch (_) {
        // Not a single expression; fall back to statement list compilation.
      }
    }
    return new AsyncFunction(code);
  }

  function formatErr(err) {
    if (err && typeof err === "object") {
      const name = err.name ? String(err.name) : "Error";
      const msg = err.message !== undefined ? String(err.message) : String(err);
      const header = msg.startsWith(name + ":") ? msg : name + ": " + msg;
      if (err.stack) {
        const stack = String(err.stack).trim();
        if (stack) {
          return stack.startsWith(header) ? stack : header + "\n" + stack;
        }
      }
      return header;
    }
    return String(err);
  }

  function toSafeJsonValue(val, ancestors, depth, isTop) {
    if (val === undefined) {
      return isTop ? null : undefined;
    }
    if (val === null) return null;
    const t = typeof val;
    if (t === "boolean" || t === "string") return val;
    if (t === "number") return Number.isFinite(val) ? val : null;
    if (t === "bigint") return val.toString();
    if (t === "symbol") return String(val);
    if (t === "function") {
      return isTop ? "[Function: " + (val.name || "anonymous") + "]" : undefined;
    }
    if (val instanceof Uint8Array) {
      return { __type: "bytes", hex: hex(val), length: val.length };
    }
    if (ArrayBuffer.isView(val)) {
      const out = [];
      for (let i = 0; i < val.length; i++) {
        const item = val[i];
        out.push(typeof item === "bigint" ? item.toString() : item);
      }
      return out;
    }
    if (val instanceof Date) {
      return Number.isNaN(val.getTime()) ? null : val.toISOString();
    }
    if (val instanceof Error) {
      if (ancestors.has(val)) return "[Circular]";
      if (depth > 64) return "[MaxDepth]";
      ancestors.add(val);
      try {
        const out = {
          __type: "error",
          name: val.name ? String(val.name) : "Error",
          message: val.message !== undefined ? String(val.message) : "",
        };
        if (val.stack) out.stack = String(val.stack);
        for (const k of Object.keys(val)) {
          if (k === "__type" || k === "name" || k === "message" || k === "stack") continue;
          try {
            const v = toSafeJsonValue(val[k], ancestors, depth + 1, false);
            if (v !== undefined) out[k] = v;
          } catch (e) {
            out[k] = "[GetterError: " + (e && e.message ? e.message : String(e)) + "]";
          }
        }
        return out;
      } finally {
        ancestors.delete(val);
      }
    }
    if (ancestors.has(val)) return "[Circular]";
    if (depth > 64) return "[MaxDepth]";
    ancestors.add(val);
    try {
      if (val instanceof Map) {
        const entries = [];
        for (const [k, v] of val.entries()) {
          entries.push([
            toSafeJsonValue(k, ancestors, depth + 1, true),
            toSafeJsonValue(v, ancestors, depth + 1, true),
          ]);
        }
        return { __type: "Map", entries };
      }
      if (val instanceof Set) {
        const values = [];
        for (const v of val.values()) {
          values.push(toSafeJsonValue(v, ancestors, depth + 1, true));
        }
        return values;
      }
      if (Array.isArray(val)) {
        const out = new Array(val.length);
        for (let i = 0; i < val.length; i++) {
          const item = toSafeJsonValue(val[i], ancestors, depth + 1, false);
          out[i] = item === undefined ? null : item;
        }
        return out;
      }
      if (typeof val.toJSON === "function") {
        try {
          const converted = val.toJSON();
          if (converted !== val) {
            return toSafeJsonValue(converted, ancestors, depth + 1, isTop);
          }
        } catch (_) {}
      }
      const out = {};
      for (const k of Object.keys(val)) {
        try {
          const v = toSafeJsonValue(val[k], ancestors, depth + 1, false);
          if (v !== undefined) out[k] = v;
        } catch (e) {
          out[k] = "[GetterError: " + (e && e.message ? e.message : String(e)) + "]";
        }
      }
      return out;
    } finally {
      ancestors.delete(val);
    }
  }

  function safeJsonStringify(val) {
    const safe = toSafeJsonValue(val, new Set(), 0, true);
    return JSON.stringify(safe);
  }

  function summarizeValue(val) {
    if (val === null) return { type: "null" };
    if (val === undefined) return { type: "undefined" };
    const t = typeof val;
    if (t === "string") return { type: "string", length: val.length };
    if (t === "number" || t === "boolean" || t === "bigint" || t === "function") {
      return { type: t };
    }
    if (val instanceof Uint8Array) {
      return { type: "Uint8Array", length: val.length };
    }
    if (ArrayBuffer.isView(val)) {
      return { type: val.constructor ? val.constructor.name : "TypedArray", length: val.length };
    }
    if (val instanceof Error) {
      return {
        type: "Error",
        name: val.name || "Error",
        message: String(val.message || "").slice(0, 200),
      };
    }
    if (Array.isArray(val)) {
      const info = { type: "array", length: val.length };
      if (val.length > 0) {
        const first = val[0];
        info.itemType = first === null ? "null" : Array.isArray(first) ? "array" : typeof first;
        if (first && typeof first === "object" && !Array.isArray(first)) {
          info.itemKeys = Object.keys(first).slice(0, 20);
        }
      }
      return info;
    }
    const keys = Object.keys(val);
    return {
      type: "object",
      keyCount: keys.length,
      keys: keys.slice(0, 30),
    };
  }

  function collectCrash(beforeMap, errText) {
    for (let i = _emus.length - 1; i >= 0; i--) {
      const e = _emus[i];
      let c = null;
      try {
        c = e.lastCrash();
      } catch (_) {}
      if (c && c.formatted) {
        const had = beforeMap.has(e);
        const prev = had ? beforeMap.get(e) : undefined;
        if (!had || prev !== c.formatted) {
          return String(c.formatted);
        }
      }
    }
    const errStr = typeof errText === "string" ? errText : "";
    if (errStr.length > 0) {
      for (let i = _emus.length - 1; i >= 0; i--) {
        const e = _emus[i];
        let c = null;
        try {
          c = e.lastCrash();
        } catch (_) {}
        if (c && c.formatted) {
          if (
            errStr.includes("runidbg Guest Crash Report") ||
            (c.reason && errStr.includes(String(c.reason)))
          ) {
            return String(c.formatted);
          }
        }
      }
    }
    return null;
  }

  Object.defineProperty(global, "__mcpRuntime", {
    enumerable: false,
    writable: false,
    configurable: false,
    value: {
      async exec(code, timeoutMs) {
        _activeTimeoutMs = Number(timeoutMs) || 0;
        const beforeCrash = new Map();
        for (let i = 0; i < _emus.length; i++) {
          const e = _emus[i];
          let fmt = null;
          try {
            const c = e.lastCrash();
            if (c && c.formatted) fmt = String(c.formatted);
          } catch (_) {}
          beforeCrash.set(e, fmt);
        }

        let fn;
        try {
          fn = compileSmart(code);
        } catch (err) {
          return {
            ok: false,
            error: formatErr(err),
            crash: null,
          };
        }

        try {
          const raw = await fn();
          global.$last = raw;
          const resultJson = safeJsonStringify(raw);
          const lastSummary = summarizeValue(raw);
          return {
            ok: true,
            resultJson,
            lastSummary,
          };
        } catch (err) {
          const errText = formatErr(err);
          const crash = collectCrash(beforeCrash, errText);
          return {
            ok: false,
            error: errText,
            crash,
          };
        }
      },
    },
  });
})(globalThis);
"#;

// ============================================================================
// Dynamic TypeScript `.d.ts` Parser & Indexer (for `search_api`)
// ============================================================================

#[derive(Debug, Clone)]
struct ApiMember {
    parent: String,
    name: String,
    signature: String,
    doc: String,
    search_blob: String,
}

#[derive(Debug, Clone)]
struct ApiBlock {
    name: String,
    source: String,
    members: Vec<ApiMember>,
}

struct ApiIndex {
    blocks: Vec<ApiBlock>,
}

static API_INDEX: OnceLock<ApiIndex> = OnceLock::new();

fn api_index() -> &'static ApiIndex {
    API_INDEX.get_or_init(|| ApiIndex::parse(RUNIDBG_DTS))
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'$'
}

fn skip_string(bytes: &[u8], i: &mut usize) {
    let quote = bytes[*i];
    *i += 1;
    while *i < bytes.len() {
        let b = bytes[*i];
        if b == b'\\' {
            *i = (*i + 2).min(bytes.len());
            continue;
        }
        *i += 1;
        if b == quote {
            break;
        }
    }
}

fn clean_doc_comment(raw: &str) -> String {
    let mut lines = Vec::new();
    for line in raw.lines() {
        let mut t = line.trim();
        if let Some(rest) = t.strip_prefix("/**") {
            t = rest.trim();
        } else if let Some(rest) = t.strip_prefix("/*") {
            t = rest.trim();
        }
        if let Some(rest) = t.strip_suffix("*/") {
            t = rest.trim();
        }
        if let Some(rest) = t.strip_prefix('*') {
            t = rest.trim();
        } else if let Some(rest) = t.strip_prefix("//") {
            t = rest.trim();
        }
        if !t.is_empty() && !t.starts_with("```") {
            lines.push(t);
        }
    }
    lines.join(" ")
}

fn compact_signature(raw: &str) -> String {
    // Strip embedded comments and collapse whitespace to single spaces.
    let bytes = raw.as_bytes();
    let mut stripped = String::with_capacity(raw.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'"' || bytes[i] == b'\'' || bytes[i] == b'`' {
            let start = i;
            skip_string(bytes, &mut i);
            stripped.push_str(&raw[start..i]);
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            stripped.push(' ');
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            stripped.push(' ');
            continue;
        }
        let ch = raw[i..].chars().next().unwrap();
        stripped.push(ch);
        i += ch.len_utf8();
    }

    let mut out = String::with_capacity(stripped.len());
    let mut prev_space = false;
    for ch in stripped.chars() {
        if ch.is_whitespace() {
            if !prev_space && !out.is_empty() {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    out.trim()
        .replace("( ", "(")
        .replace(" )", ")")
        .replace(" ;", ";")
        .replace(" ,", ",")
}

fn extract_member_name(sig: &str) -> String {
    let mut s = sig.trim();
    for prefix in ["readonly ", "function ", "const ", "let ", "var "] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.trim_start();
        }
    }
    let end = s
        .as_bytes()
        .iter()
        .position(|&b| !is_ident_char(b))
        .unwrap_or(s.len());
    s[..end].to_string()
}

fn parse_members(parent: &str, block_doc: &str, body: &str) -> Vec<ApiMember> {
    let bytes = body.as_bytes();
    let mut members = Vec::new();
    let mut i = 0usize;
    let mut brace_depth = 0usize;
    let mut paren_depth = 0usize;
    let mut bracket_depth = 0usize;
    let mut member_start: Option<usize> = None;
    let mut pending_doc = String::new();

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' || b == b'\'' || b == b'`' {
            if member_start.is_none() {
                member_start = Some(i);
            }
            skip_string(bytes, &mut i);
            continue;
        }
        if i + 1 < bytes.len() && b == b'/' && bytes[i + 1] == b'/' {
            let start = i;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            if member_start.is_none() && brace_depth == 0 && paren_depth == 0 && bracket_depth == 0
            {
                let cleaned = clean_doc_comment(&body[start..i]);
                if !cleaned.is_empty() {
                    if !pending_doc.is_empty() {
                        pending_doc.push(' ');
                    }
                    pending_doc.push_str(&cleaned);
                }
            }
            continue;
        }
        if i + 1 < bytes.len() && b == b'/' && bytes[i + 1] == b'*' {
            let start = i;
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            if member_start.is_none() && brace_depth == 0 && paren_depth == 0 && bracket_depth == 0
            {
                let cleaned = clean_doc_comment(&body[start..i]);
                if !cleaned.is_empty() {
                    if !pending_doc.is_empty() {
                        pending_doc.push(' ');
                    }
                    pending_doc.push_str(&cleaned);
                }
            }
            continue;
        }

        if member_start.is_none() {
            if b.is_ascii_whitespace() {
                i += 1;
                continue;
            }
            member_start = Some(i);
        }

        match b {
            b'{' => brace_depth += 1,
            b'}' => brace_depth = brace_depth.saturating_sub(1),
            b'(' => paren_depth += 1,
            b')' => paren_depth = paren_depth.saturating_sub(1),
            b'[' => bracket_depth += 1,
            b']' => bracket_depth = bracket_depth.saturating_sub(1),
            b';' if brace_depth == 0 && paren_depth == 0 && bracket_depth == 0 => {
                if let Some(start) = member_start.take() {
                    let sig = compact_signature(&body[start..=i]);
                    if !sig.is_empty() {
                        let name = extract_member_name(&sig);
                        let doc = std::mem::take(&mut pending_doc);
                        let alias_hint = if parent.ends_with("Namespace") {
                            " emu"
                        } else if parent == "TraceReaderHandle" {
                            " tr"
                        } else if parent == "TimeTravelHandle" {
                            " tt"
                        } else {
                            ""
                        };
                        let search_blob =
                            format!("{parent}{alias_hint} {name} {sig} {doc} {block_doc}")
                                .to_ascii_lowercase();
                        members.push(ApiMember {
                            parent: parent.to_string(),
                            name,
                            signature: sig,
                            doc,
                            search_blob,
                        });
                    } else {
                        pending_doc.clear();
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }

    members
}

impl ApiIndex {
    fn parse(src: &str) -> Self {
        let bytes = src.as_bytes();
        let mut blocks = Vec::new();
        let mut i = 0usize;

        while i < bytes.len() {
            let mut doc_start: Option<usize> = None;
            let mut pending_doc = String::new();

            // Skip whitespace and capture immediately attached comments.
            loop {
                let mut newlines = 0usize;
                while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                    if bytes[i] == b'\n' {
                        newlines += 1;
                    }
                    i += 1;
                }
                if newlines >= 2 {
                    doc_start = None;
                    pending_doc.clear();
                }
                if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
                    let start = i;
                    while i < bytes.len() && bytes[i] != b'\n' {
                        i += 1;
                    }
                    if doc_start.is_none() {
                        doc_start = Some(start);
                    }
                    let c = clean_doc_comment(&src[start..i]);
                    if !c.is_empty() {
                        if !pending_doc.is_empty() {
                            pending_doc.push(' ');
                        }
                        pending_doc.push_str(&c);
                    }
                    continue;
                }
                if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    let start = i;
                    i += 2;
                    while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                        i += 1;
                    }
                    i = (i + 2).min(bytes.len());
                    if doc_start.is_none() {
                        doc_start = Some(start);
                    }
                    let c = clean_doc_comment(&src[start..i]);
                    if !c.is_empty() {
                        if !pending_doc.is_empty() {
                            pending_doc.push(' ');
                        }
                        pending_doc.push_str(&c);
                    }
                    continue;
                }
                break;
            }

            if i >= bytes.len() {
                break;
            }

            let decl_start = i;
            let block_start = doc_start.unwrap_or(decl_start);
            let rest = &src[decl_start..];

            let (kind, prefix_len, has_body) = if rest.starts_with("declare namespace ") {
                ("namespace", "declare namespace ".len(), true)
            } else if rest.starts_with("interface ") {
                ("interface", "interface ".len(), true)
            } else if rest.starts_with("type ") {
                ("type", "type ".len(), false)
            } else if rest.starts_with("declare function ") {
                ("function", "declare function ".len(), false)
            } else if rest.starts_with("declare const ") {
                ("const", "declare const ".len(), false)
            } else if rest.starts_with("declare let ") {
                ("const", "declare let ".len(), false)
            } else {
                // Skip unrecognized line cleanly.
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            };

            let name_start = decl_start + prefix_len;
            let mut name_end = name_start;
            while name_end < bytes.len() && is_ident_char(bytes[name_end]) {
                name_end += 1;
            }
            let name = src[name_start..name_end].to_string();

            if has_body {
                let mut brace_depth = 0usize;
                let mut open_brace: Option<usize> = None;
                let mut close_brace: Option<usize> = None;
                let mut pos = name_end;
                while pos < bytes.len() {
                    let b = bytes[pos];
                    if b == b'"' || b == b'\'' || b == b'`' {
                        skip_string(bytes, &mut pos);
                        continue;
                    }
                    if pos + 1 < bytes.len() && b == b'/' && bytes[pos + 1] == b'/' {
                        while pos < bytes.len() && bytes[pos] != b'\n' {
                            pos += 1;
                        }
                        continue;
                    }
                    if pos + 1 < bytes.len() && b == b'/' && bytes[pos + 1] == b'*' {
                        pos += 2;
                        while pos + 1 < bytes.len()
                            && !(bytes[pos] == b'*' && bytes[pos + 1] == b'/')
                        {
                            pos += 1;
                        }
                        pos = (pos + 2).min(bytes.len());
                        continue;
                    }
                    if b == b'{' {
                        if brace_depth == 0 {
                            open_brace = Some(pos);
                        }
                        brace_depth += 1;
                    } else if b == b'}' {
                        brace_depth = brace_depth.saturating_sub(1);
                        if brace_depth == 0 && open_brace.is_some() {
                            close_brace = Some(pos);
                            pos += 1;
                            break;
                        }
                    }
                    pos += 1;
                }
                let end = pos;
                let members = match (open_brace, close_brace) {
                    (Some(ob), Some(cb)) => parse_members(&name, &pending_doc, &src[ob + 1..cb]),
                    _ => Vec::new(),
                };
                blocks.push(ApiBlock {
                    name,
                    source: src[block_start..end].trim().to_string(),
                    members,
                });
                i = end;
            } else {
                let mut brace_depth = 0usize;
                let mut pos = name_end;
                while pos < bytes.len() {
                    let b = bytes[pos];
                    if b == b'"' || b == b'\'' || b == b'`' {
                        skip_string(bytes, &mut pos);
                        continue;
                    }
                    if pos + 1 < bytes.len() && b == b'/' && bytes[pos + 1] == b'/' {
                        while pos < bytes.len() && bytes[pos] != b'\n' {
                            pos += 1;
                        }
                        continue;
                    }
                    if pos + 1 < bytes.len() && b == b'/' && bytes[pos + 1] == b'*' {
                        pos += 2;
                        while pos + 1 < bytes.len()
                            && !(bytes[pos] == b'*' && bytes[pos + 1] == b'/')
                        {
                            pos += 1;
                        }
                        pos = (pos + 2).min(bytes.len());
                        continue;
                    }
                    if b == b'{' {
                        brace_depth += 1;
                    } else if b == b'}' {
                        brace_depth = brace_depth.saturating_sub(1);
                    } else if b == b';' && brace_depth == 0 {
                        pos += 1;
                        break;
                    }
                    pos += 1;
                }
                let end = pos;
                let sig = compact_signature(&src[decl_start..end]);
                let parent = if kind == "type" { "type" } else { "global" };
                let search_blob =
                    format!("{parent} {name} {sig} {pending_doc}").to_ascii_lowercase();
                blocks.push(ApiBlock {
                    name: name.clone(),
                    source: src[block_start..end].trim().to_string(),
                    members: vec![ApiMember {
                        parent: parent.to_string(),
                        name,
                        signature: sig,
                        doc: pending_doc,
                        search_blob,
                    }],
                });
                i = end;
            }
        }

        Self { blocks }
    }

    fn block_matches_topic(name: &str, topic: &str) -> bool {
        match topic {
            "emu" => {
                matches!(
                    name,
                    "Emu"
                        | "EmuHandle"
                        | "EmuOptions"
                        | "EmuBackendKind"
                        | "LoadOptions"
                        | "ModuleHandle"
                        | "ApkHandle"
                        | "CrashReport"
                        | "RegsNamespace"
                        | "CpuContext"
                        | "args"
                        | "hex"
                        | "require"
                        | "fs"
                        | "console"
                        | "rpc"
                ) || name.starts_with("Disasm")
            }
            "jni" => {
                name.starts_with("Jni")
                    || matches!(name, "RegisteredNativeInfo" | "UnhandledJniInfo")
            }
            "hook" => {
                matches!(
                    name,
                    "HookNamespace"
                        | "HookHandle"
                        | "AttachCallbacks"
                        | "CodeHookOptions"
                        | "MemHookOptions"
                        | "CpuContext"
                        | "RegsNamespace"
                ) || (name.contains("Hook") && !name.starts_with("Jni") && !name.contains("Packet"))
            }
            "mem" => {
                matches!(name, "MemNamespace" | "HeapAllocInfo" | "HeapLayoutInfo")
                    || name.starts_with("Mem")
                    || name.starts_with("Heap")
                    || name.starts_with("Disasm")
            }
            "vfs" => name.starts_with("Vfs") || name.starts_with("Device"),
            "net" => {
                name.starts_with("Net")
                    || matches!(
                        name,
                        "VirtualNicConfig" | "CapturedPacket" | "PacketHookEvent"
                    )
            }
            "diag" => name.starts_with("Diag") || name == "CrashReport",
            "dex" => name.starts_with("Dex") || name == "ApkHandle",
            "trace" => name == "Trace" || name.starts_with("Trace") || name == "ThreadTraceSummary",
            "decompile" => {
                name.starts_with("TraceDecompile")
                    || name.starts_with("TraceTaint")
                    || name.starts_with("TraceDiffTaint")
            }
            "vm" => name.starts_with("Vm"),
            "tape" => {
                name.starts_with("Tape")
                    || name.starts_with("LoadTape")
                    || name.starts_with("Record")
            }
            "timetravel" => {
                name.starts_with("TimeTravel")
                    || matches!(
                        name,
                        "WatchHitInfo"
                            | "RecordOptions"
                            | "RecordNamespace"
                            | "TapeTimelineInfo"
                            | "ThreadTraceSummary"
                    )
            }
            "asm" => name.contains("Asm") || name.contains("Disasm"),
            _ => false,
        }
    }

    fn topic_entry_points(&self, topic: &str) -> Vec<(&'static str, &[&'static str])> {
        match topic {
            "decompile" => vec![
                ("Trace", &["open", "diff", "diffTaint"]),
                (
                    "TraceReaderHandle",
                    &[
                        "taintForward",
                        "taintBackward",
                        "decompileSlice",
                        "taintToC",
                    ],
                ),
            ],
            "vm" => vec![
                ("EmuHandle", &["vm"]),
                ("TraceReaderHandle", &["vmAnalyze"]),
            ],
            "tape" => vec![
                ("Emu", &["loadTape", "inspectTape"]),
                (
                    "EmuHandle",
                    &[
                        "tapeCheckpoint",
                        "saveTape",
                        "checkpointTape",
                        "seekTape",
                        "snapshot",
                        "restore",
                        "record",
                    ],
                ),
            ],
            "timetravel" => vec![("Emu", &["openTimeTravel"]), ("EmuHandle", &["record"])],
            "dex" => vec![("EmuHandle", &["loadDex", "dex", "loadApk"])],
            "asm" => vec![
                ("Emu", &["asm", "relocateAsm", "disasm"]),
                (
                    "MemNamespace",
                    &[
                        "asm",
                        "relocateAsm",
                        "patchAsm",
                        "inlineJump",
                        "patch",
                        "nop",
                        "ret",
                        "disasm",
                    ],
                ),
            ],
            _ => Vec::new(),
        }
    }

    fn render_topic(&self, topic: &str) -> String {
        if topic == "overview" {
            return OVERVIEW_DOC.to_string();
        }
        if topic == "recipes" {
            return RECIPES_DOC.to_string();
        }

        let mut sections = Vec::new();
        sections.push(format!("# runidbg API — topic: {topic}"));

        // Include relevant entry-point methods for cross-cutting topics.
        let entry_specs = self.topic_entry_points(topic);
        if !entry_specs.is_empty() {
            let mut ep_lines = Vec::new();
            for (parent, method_names) in entry_specs {
                if let Some(block) = self.blocks.iter().find(|b| b.name == parent) {
                    let matched: Vec<&ApiMember> = block
                        .members
                        .iter()
                        .filter(|m| method_names.contains(&m.name.as_str()))
                        .collect();
                    if !matched.is_empty() {
                        ep_lines.push(format!("// {parent} entry points:"));
                        for m in matched {
                            if m.doc.is_empty() {
                                ep_lines.push(format!("  {}", m.signature));
                            } else {
                                ep_lines.push(format!(
                                    "  {} // {}",
                                    m.signature,
                                    clip_doc(&m.doc, 110)
                                ));
                            }
                        }
                    }
                }
            }
            if !ep_lines.is_empty() {
                sections.push(ep_lines.join("\n"));
            }
        }

        for block in &self.blocks {
            if Self::block_matches_topic(&block.name, topic) {
                sections.push(block.source.clone());
            }
        }

        sections.join("\n\n")
    }

    fn search(&self, query: &str, topic_filter: Option<&str>, limit: usize) -> String {
        let tokens: Vec<String> = query
            .split(|c: char| c.is_whitespace() || matches!(c, '.' | '(' | ')'))
            .map(|t| t.to_ascii_lowercase())
            .filter(|t| !t.is_empty())
            .collect();
        if tokens.is_empty() {
            return OVERVIEW_DOC.to_string();
        }
        let full_query = tokens.join(" ");

        let topic_members: Vec<&ApiMember> = self
            .blocks
            .iter()
            .filter(|b| match topic_filter {
                Some(t) if t != "overview" && t != "recipes" => {
                    Self::block_matches_topic(&b.name, t)
                }
                _ => true,
            })
            .flat_map(|b| b.members.iter())
            .collect();

        let (mut scored, used_fallback) = score_members(&topic_members, &tokens, &full_query);
        if scored.is_empty() && topic_filter.is_some() {
            let all_members: Vec<&ApiMember> =
                self.blocks.iter().flat_map(|b| b.members.iter()).collect();
            let (fallback, _) = score_members(&all_members, &tokens, &full_query);
            scored = fallback;
            return format_search_results(query, topic_filter, true, &scored, limit);
        }
        let _ = used_fallback;
        format_search_results(query, topic_filter, false, &scored, limit)
    }
}

fn score_members<'a>(
    members: &[&'a ApiMember],
    tokens: &[String],
    full_query: &str,
) -> (Vec<(i32, usize, &'a ApiMember)>, bool) {
    let mut scored = Vec::new();
    for (idx, m) in members.iter().enumerate() {
        if !tokens
            .iter()
            .all(|tok| m.search_blob.contains(tok.as_str()))
        {
            continue;
        }
        let name_lc = m.name.to_ascii_lowercase();
        let parent_lc = m.parent.to_ascii_lowercase();
        let sig_lc = m.signature.to_ascii_lowercase();
        let doc_lc = m.doc.to_ascii_lowercase();

        let mut score = 0i32;
        if name_lc == full_query {
            score += 120;
        } else if tokens.iter().all(|t| name_lc.contains(t.as_str())) {
            score += 70;
        }
        for t in tokens {
            if name_lc == *t {
                score += 30;
            }
            if name_lc.contains(t.as_str()) {
                score += 40;
            }
            if parent_lc == *t {
                score += 20;
            }
            if parent_lc.contains(t.as_str()) {
                score += 20;
            }
            if sig_lc.contains(t.as_str()) {
                score += 10;
            }
            if doc_lc.contains(t.as_str()) {
                score += 5;
            }
        }
        if matches!(
            m.parent.as_str(),
            "Emu"
                | "EmuHandle"
                | "Trace"
                | "TraceReaderHandle"
                | "ModuleHandle"
                | "TimeTravelHandle"
                | "CpuContext"
                | "global"
        ) || m.parent.ends_with("Namespace")
        {
            score += 15;
        }
        scored.push((score, idx, *m));
    }
    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    (scored, false)
}

fn format_search_results(
    query: &str,
    topic_filter: Option<&str>,
    fell_back_global: bool,
    scored: &[(i32, usize, &ApiMember)],
    limit: usize,
) -> String {
    let total = scored.len();
    if total == 0 {
        return format!(
            "# search_api query={query:?} (0 matches)\nTry broader keywords or call search_api({{ topic: \"overview\" }}) to list modules."
        );
    }

    let capped = &scored[..total.min(limit)];
    let mut group_order: Vec<&str> = Vec::new();
    let mut groups: HashMap<&str, Vec<&ApiMember>> = HashMap::new();
    for &(_, _, m) in capped {
        let key = m.parent.as_str();
        if !groups.contains_key(key) {
            group_order.push(key);
        }
        groups.entry(key).or_default().push(m);
    }

    let mut out = String::new();
    if let Some(t) = topic_filter {
        if fell_back_global {
            out.push_str(&format!(
                "# search_api query={query:?} (0 in topic={t:?}; showing {}/{total} across all topics)\n",
                capped.len()
            ));
        } else {
            out.push_str(&format!(
                "# search_api topic={t:?} query={query:?} (showing {}/{total} matches)\n",
                capped.len()
            ));
        }
    } else {
        out.push_str(&format!(
            "# search_api query={query:?} (showing {}/{total} matches)\n",
            capped.len()
        ));
    }

    for parent in group_order {
        out.push_str(&format!("\n## {parent}\n"));
        for m in &groups[parent] {
            if m.doc.is_empty() {
                out.push_str(&format!("- {}\n", m.signature));
            } else {
                out.push_str(&format!("- {} // {}\n", m.signature, clip_doc(&m.doc, 100)));
            }
        }
    }
    out.trim_end().to_string()
}

fn clip_doc(doc: &str, max_chars: usize) -> String {
    let (prefix, _, truncated) = truncate_utf8_chars(doc, max_chars);
    if truncated {
        format!("{}...", prefix.trim_end())
    } else {
        prefix.to_string()
    }
}

fn truncate_utf8_chars(s: &str, max_chars: usize) -> (&str, usize, bool) {
    let mut count = 0usize;
    let mut cut_byte = None;
    for (byte_idx, _) in s.char_indices() {
        if count == max_chars {
            cut_byte = Some(byte_idx);
        }
        count += 1;
    }
    if let Some(idx) = cut_byte {
        (&s[..idx], count, true)
    } else {
        (s, count, false)
    }
}

fn js_string_literal(s: &str) -> Result<String> {
    let mut encoded = serde_json::to_string(s)?;
    if encoded.contains('\u{2028}') {
        encoded = encoded.replace('\u{2028}', "\\u2028");
    }
    if encoded.contains('\u{2029}') {
        encoded = encoded.replace('\u{2029}', "\\u2029");
    }
    Ok(encoded)
}

// ============================================================================
// MCP Server (2-Tool Code Mode: `search_api` + `execute`)
// ============================================================================

struct ToolOutcome {
    text: String,
    is_error: bool,
}

impl ToolOutcome {
    fn ok_text(text: String) -> Self {
        Self {
            text,
            is_error: false,
        }
    }

    fn ok_json(val: Value) -> Self {
        Self {
            text: val.to_string(),
            is_error: false,
        }
    }

    fn err_json(val: Value) -> Self {
        Self {
            text: val.to_string(),
            is_error: true,
        }
    }
}

/// Model Context Protocol (MCP) Code Mode 服务端（stdio / Streamable HTTP）
///
/// 仅暴露 `search_api` 与 `execute` 两个高密度工具，底层持有持久化 `JsSession`
/// （开启 `capture_logs = true` 防止 `console.log` 污染 `stdout` 协议流），
/// 让 AI Agent 通过动态检索 `runidbg.d.ts` + 直接执行 QuickJS 代码驱动全部仿真与离线分析能力。
pub struct McpServer {
    session: JsSession,
    base_dir: PathBuf,
    init_script: Option<PathBuf>,
}

impl McpServer {
    /// 创建 MCP Server 实例；可选预加载初始化脚本（如环境补丁或辅助函数）
    pub fn new(base_dir: &Path, init_script: Option<&Path>) -> Result<Self> {
        let canon_base = fs::canonicalize(base_dir).unwrap_or_else(|_| base_dir.to_path_buf());
        let saved_script =
            init_script.map(|p| fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf()));
        let session = Self::build_session(&canon_base, saved_script.as_deref())?;
        Ok(Self {
            session,
            base_dir: canon_base,
            init_script: saved_script,
        })
    }

    fn build_session(canon_base: &Path, init_script: Option<&Path>) -> Result<JsSession> {
        let session = JsSession::new(&[], canon_base, true)?;
        let cwd_lit = js_string_literal(&canon_base.to_string_lossy())?;
        session.eval_source(&format!("globalThis.cwd = {cwd_lit};"))?;
        session.eval_source(MCP_CODE_MODE_INIT_JS)?;
        if let Some(script) = init_script {
            session.eval_file(script)?;
            let _ = session.take_logs();
        }
        Ok(session)
    }

    /// 阻塞运行 stdio JSON-RPC 2.0 主循环（每行一个 JSON 消息）
    pub fn run_stdio(&mut self) -> Result<()> {
        let stdin = io::stdin();
        let mut stdout = io::stdout().lock();
        for line in stdin.lock().lines() {
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(resp) = self.handle_message(trimmed) {
                writeln!(stdout, "{resp}")?;
                stdout.flush()?;
            }
        }
        Ok(())
    }

    /// 处理单条 JSON-RPC 2.0 消息；通知类消息返回 `None`，请求返回序列化后的响应字符串
    pub fn handle_message(&mut self, line: &str) -> Option<String> {
        let req: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(e) => {
                return Some(
                    json!({
                        "jsonrpc": "2.0",
                        "id": null,
                        "error": { "code": -32700, "message": format!("Parse error: {e}") }
                    })
                    .to_string(),
                );
            }
        };

        let id = req.get("id").cloned();
        let Some(method) = req.get("method").and_then(Value::as_str) else {
            return id.map(|id| {
                json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": { "code": -32600, "message": "Invalid Request: missing method" }
                })
                .to_string()
            });
        };

        // MCP 通知（无 id）无需回包
        let id = id?;
        let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

        let resp = match method {
            "initialize" => {
                let client_ver = params
                    .get("protocolVersion")
                    .and_then(Value::as_str)
                    .unwrap_or(MCP_PROTOCOL_VERSION);
                json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "protocolVersion": client_ver,
                        "capabilities": {
                            "tools": {}
                        },
                        "serverInfo": {
                            "name": "runidbg",
                            "version": env!("CARGO_PKG_VERSION")
                        }
                    }
                })
            }
            "ping" => json!({ "jsonrpc": "2.0", "id": id, "result": {} }),
            "tools/list" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": { "tools": tool_definitions() }
            }),
            "tools/call" => {
                let name = params.get("name").and_then(Value::as_str).unwrap_or("");
                let args = params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                let outcome = self.dispatch_tool(name, &args);
                json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "content": [{
                            "type": "text",
                            "text": outcome.text
                        }],
                        "isError": outcome.is_error
                    }
                })
            }
            _ => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32601, "message": format!("Method not found: {method}") }
            }),
        };

        Some(resp.to_string())
    }

    fn dispatch_tool(&mut self, name: &str, args: &Value) -> ToolOutcome {
        match name {
            "search_api" => self.handle_search_api(args),
            "execute" => self.handle_execute(args),
            _ => ToolOutcome::err_json(json!({
                "ok": false,
                "error": format!("Unknown tool `{name}`. Available tools: search_api, execute")
            })),
        }
    }

    fn handle_search_api(&self, args: &Value) -> ToolOutcome {
        let topic = match args.get("topic") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => {
                let norm = s.trim().to_ascii_lowercase();
                if norm.is_empty() {
                    None
                } else if VALID_TOPICS.contains(&norm.as_str()) {
                    Some(norm)
                } else {
                    return ToolOutcome::err_json(json!({
                        "ok": false,
                        "error": format!(
                            "Unknown topic `{s}`. Valid topics: {}",
                            VALID_TOPICS.join(", ")
                        )
                    }));
                }
            }
            Some(_) => {
                return ToolOutcome::err_json(json!({
                    "ok": false,
                    "error": "Parameter `topic` must be a string"
                }));
            }
        };

        let query = match args.get("query") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => {
                let t = s.trim();
                if t.is_empty() {
                    None
                } else {
                    Some(t.to_string())
                }
            }
            Some(_) => {
                return ToolOutcome::err_json(json!({
                    "ok": false,
                    "error": "Parameter `query` must be a string"
                }));
            }
        };

        let limit = match args.get("limit") {
            None | Some(Value::Null) => DEFAULT_QUERY_LIMIT,
            Some(v) => match v.as_i64() {
                Some(n) => n.clamp(1, MAX_QUERY_LIMIT as i64) as usize,
                None => {
                    return ToolOutcome::err_json(json!({
                        "ok": false,
                        "error": "Parameter `limit` must be an integer"
                    }));
                }
            },
        };

        let idx = api_index();
        let text = match (topic.as_deref(), query.as_deref()) {
            (Some(t), Some(q)) => idx.search(q, Some(t), limit),
            (None, Some(q)) => idx.search(q, None, limit),
            (Some(t), None) => idx.render_topic(t),
            (None, None) => idx.render_topic("overview"),
        };
        ToolOutcome::ok_text(text)
    }

    fn handle_execute(&mut self, args: &Value) -> ToolOutcome {
        let reset = match args.get("reset") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            Some(_) => {
                return ToolOutcome::err_json(json!({
                    "ok": false,
                    "error": "Parameter `reset` must be a boolean",
                    "logs": []
                }));
            }
        };

        let code = match args.get("code") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => Some(s.as_str()),
            Some(_) => {
                return ToolOutcome::err_json(json!({
                    "ok": false,
                    "error": "Parameter `code` must be a string",
                    "logs": []
                }));
            }
        };

        let timeout_ms = match args.get("timeoutMs") {
            None | Some(Value::Null) => DEFAULT_TIMEOUT_MS,
            Some(v) => match v.as_u64() {
                Some(ms) => ms,
                None => {
                    return ToolOutcome::err_json(json!({
                        "ok": false,
                        "error": "Parameter `timeoutMs` must be a non-negative integer",
                        "logs": []
                    }));
                }
            },
        };

        let max_output_chars = match args.get("maxOutputChars") {
            None | Some(Value::Null) => DEFAULT_MAX_OUTPUT_CHARS,
            Some(v) => match v.as_i64() {
                Some(n) => {
                    n.clamp(MIN_MAX_OUTPUT_CHARS as i64, MAX_MAX_OUTPUT_CHARS as i64) as usize
                }
                None => {
                    return ToolOutcome::err_json(json!({
                        "ok": false,
                        "error": "Parameter `maxOutputChars` must be an integer",
                        "logs": []
                    }));
                }
            },
        };

        let code_trimmed = code.map(str::trim).filter(|s| !s.is_empty());
        if !reset && code_trimmed.is_none() {
            return ToolOutcome::err_json(json!({
                "ok": false,
                "error": "Missing required parameter `code` (omit `code` only when `reset: true`)",
                "logs": []
            }));
        }

        if reset {
            match Self::build_session(&self.base_dir, self.init_script.as_deref()) {
                Ok(new_session) => {
                    self.session = new_session;
                }
                Err(err) => {
                    return ToolOutcome::err_json(json!({
                        "ok": false,
                        "error": format!("Failed to reset JS session: {err}"),
                        "logs": []
                    }));
                }
            }
            if code_trimmed.is_none() {
                return ToolOutcome::ok_json(json!({
                    "ok": true,
                    "reset": true,
                    "result": null,
                    "logs": []
                }));
            }
        }

        let code_str = code.unwrap_or("");
        let _ = self.session.take_logs();
        self.session
            .set_all_emu_limits(timeout_ms.saturating_mul(1000), 0);

        let code_lit = match js_string_literal(code_str) {
            Ok(s) => s,
            Err(err) => {
                return ToolOutcome::err_json(json!({
                    "ok": false,
                    "error": format!("Failed to encode JS source: {err}"),
                    "logs": []
                }));
            }
        };

        let call_src = format!("globalThis.__mcpRuntime.exec({code_lit}, {timeout_ms})");
        let env_json_str = match self.session.eval_json_string(&call_src) {
            Ok(s) => s,
            Err(err) => {
                let logs = self.session.take_logs();
                let mut obj = Map::new();
                obj.insert("ok".into(), Value::Bool(false));
                if reset {
                    obj.insert("reset".into(), Value::Bool(true));
                }
                obj.insert("error".into(), Value::String(err.to_string()));
                obj.insert("logs".into(), json!(logs));
                return ToolOutcome::err_json(Value::Object(obj));
            }
        };
        let logs = self.session.take_logs();

        let envelope: Value = match serde_json::from_str(&env_json_str) {
            Ok(v) => v,
            Err(err) => {
                return ToolOutcome::err_json(json!({
                    "ok": false,
                    "error": format!("Malformed internal execution envelope: {err}"),
                    "logs": logs
                }));
            }
        };

        let ok = envelope.get("ok").and_then(Value::as_bool).unwrap_or(false);
        if !ok {
            let err_msg = envelope
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("Unknown JS error");
            let mut obj = Map::new();
            obj.insert("ok".into(), Value::Bool(false));
            if reset {
                obj.insert("reset".into(), Value::Bool(true));
            }
            obj.insert("error".into(), Value::String(err_msg.to_string()));
            obj.insert("logs".into(), json!(logs));
            if let Some(crash) = envelope
                .get("crash")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                obj.insert("crash".into(), Value::String(crash.to_string()));
            }
            return ToolOutcome::err_json(Value::Object(obj));
        }

        let result_json = envelope
            .get("resultJson")
            .and_then(Value::as_str)
            .unwrap_or("null");
        let last_summary = envelope
            .get("lastSummary")
            .cloned()
            .unwrap_or_else(|| json!({ "type": "unknown" }));

        let (preview, full_chars, truncated) = truncate_utf8_chars(result_json, max_output_chars);
        if truncated {
            let mut obj = Map::new();
            obj.insert("ok".into(), Value::Bool(true));
            if reset {
                obj.insert("reset".into(), Value::Bool(true));
            }
            obj.insert("truncated".into(), Value::Bool(true));
            obj.insert("fullChars".into(), json!(full_chars));
            obj.insert("preview".into(), Value::String(preview.to_string()));
            obj.insert("logs".into(), json!(logs));
            obj.insert("lastSummary".into(), last_summary);
            obj.insert("hint".into(), Value::String(TRUNCATE_HINT.to_string()));
            return ToolOutcome::ok_json(Value::Object(obj));
        }

        let parsed_result: Value =
            serde_json::from_str(result_json).unwrap_or_else(|_| Value::String(result_json.into()));
        let mut obj = Map::new();
        obj.insert("ok".into(), Value::Bool(true));
        if reset {
            obj.insert("reset".into(), Value::Bool(true));
        }
        obj.insert("result".into(), parsed_result);
        obj.insert("logs".into(), json!(logs));
        ToolOutcome::ok_json(Value::Object(obj))
    }
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "search_api",
            "description": "Search runidbg JS API docs & recipes from live runidbg.d.ts. Call with no args (or topic='overview') first for globals, namespaces & pitfalls; use topic='recipes' for workflows, topic='<module>' for TS signatures, or query='kw1 kw2' for multi-token search.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "enum": VALID_TOPICS,
                        "description": "Doc section or API module"
                    },
                    "query": {
                        "type": "string",
                        "description": "Case-insensitive multi-token AND search across types/methods/docs"
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 50,
                        "description": "Max query matches (default 12)"
                    }
                }
            }
        },
        {
            "name": "execute",
            "description": "Run JS in persistent QuickJS+ARM64 emulator session. Globals: Emu, Trace, fs, require, hex, S (persistent state), $last (raw last return), cwd. Supports single expr, multi-stmt return, and async/await. Large results truncate to $last; crashes auto-attach lastCrash().",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "JS expression, statement block (use return), or async/await code"
                    },
                    "reset": {
                        "type": "boolean",
                        "description": "Reset JS session, emulators & S before running code"
                    },
                    "timeoutMs": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Per-call emulator timeout in ms (default 30000, 0=unlimited)"
                    },
                    "maxOutputChars": {
                        "type": "integer",
                        "minimum": 500,
                        "maximum": 200000,
                        "description": "Max serialized result chars before truncating to $last (default 12000)"
                    }
                }
            }
        }
    ])
}

/// Streamable HTTP MCP 服务端句柄（基于 `tokio` + `axum`，`POST /mcp`）
#[cfg(feature = "rpc")]
pub struct McpHttpHandle {
    local_addr: std::net::SocketAddr,
    shutdown_tx: Option<tokio::sync::oneshot::Sender<()>>,
    worker_tx: async_channel::Sender<(String, tokio::sync::oneshot::Sender<Option<String>>)>,
    server_thread: Option<std::thread::JoinHandle<()>>,
    worker_thread: Option<std::thread::JoinHandle<()>>,
}

#[cfg(feature = "rpc")]
impl McpHttpHandle {
    pub fn local_addr(&self) -> std::net::SocketAddr {
        self.local_addr
    }

    pub fn wait(mut self) {
        if let Some(h) = self.server_thread.take() {
            let _ = h.join();
        }
        self.worker_tx.close();
        if let Some(h) = self.worker_thread.take() {
            let _ = h.join();
        }
    }

    pub fn shutdown(mut self) {
        self.stop_inner();
    }

    fn stop_inner(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(h) = self.server_thread.take() {
            let _ = h.join();
        }
        self.worker_tx.close();
        if let Some(h) = self.worker_thread.take() {
            let _ = h.join();
        }
    }
}

#[cfg(feature = "rpc")]
impl Drop for McpHttpHandle {
    fn drop(&mut self) {
        self.stop_inner();
    }
}

/// 启动 Streamable HTTP MCP 服务端（`POST /mcp` JSON-RPC 2.0，支持多远程 Agent 并发接入）
#[cfg(feature = "rpc")]
pub fn start_mcp_http_server(
    listen_addr: &str,
    base_dir: &Path,
    init_script: Option<&Path>,
) -> Result<McpHttpHandle> {
    use anyhow::anyhow;
    use axum::body::Bytes;
    use axum::extract::State;
    use axum::http::{header, HeaderValue, StatusCode};
    use axum::response::{IntoResponse, Response};
    use axum::routing::post;
    use axum::Router;
    use std::sync::Arc;

    let (worker_tx, worker_rx) =
        async_channel::bounded::<(String, tokio::sync::oneshot::Sender<Option<String>>)>(256);
    let (init_tx, init_rx) = std::sync::mpsc::sync_channel::<Result<()>>(1);
    let base_owned = base_dir.to_path_buf();
    let script_owned = init_script.map(Path::to_path_buf);

    let worker_thread = std::thread::Builder::new()
        .name("runidbg-mcp-worker".to_string())
        .spawn(move || {
            let mut server = match McpServer::new(&base_owned, script_owned.as_deref()) {
                Ok(s) => {
                    let _ = init_tx.send(Ok(()));
                    s
                }
                Err(err) => {
                    let _ = init_tx.send(Err(err));
                    return;
                }
            };
            while let Ok((line, reply)) = worker_rx.recv_blocking() {
                let resp = server.handle_message(&line);
                let _ = reply.send(resp);
            }
        })?;

    init_rx
        .recv()
        .map_err(|_| anyhow!("MCP Worker 初始化异常退出"))??;

    let listen_owned = listen_addr.to_string();
    let tx_state = Arc::new(worker_tx.clone());
    let (bound_tx, bound_rx) = std::sync::mpsc::sync_channel::<Result<std::net::SocketAddr>>(1);
    let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();

    let server_thread = std::thread::Builder::new()
        .name("runidbg-mcp-http".to_string())
        .spawn(move || {
            let rt = match tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
            {
                Ok(rt) => rt,
                Err(e) => {
                    let _ = bound_tx.send(Err(anyhow!("创建 Tokio 运行时失败: {e}")));
                    return;
                }
            };
            rt.block_on(async move {
                let listener = match tokio::net::TcpListener::bind(&listen_owned).await {
                    Ok(l) => l,
                    Err(e) => {
                        let _ = bound_tx.send(Err(anyhow!("绑定 MCP HTTP 地址失败: {e}")));
                        return;
                    }
                };
                let local_addr = match listener.local_addr() {
                    Ok(a) => a,
                    Err(e) => {
                        let _ = bound_tx.send(Err(anyhow!("获取本地地址失败: {e}")));
                        return;
                    }
                };
                let _ = bound_tx.send(Ok(local_addr));

                type McpTaskSender =
                    async_channel::Sender<(String, tokio::sync::oneshot::Sender<Option<String>>)>;

                async fn handle_mcp_post(
                    State(tx): State<Arc<McpTaskSender>>,
                    body: Bytes,
                ) -> Response {
                    let line = String::from_utf8_lossy(&body).into_owned();
                    let (rtx, rrx) = tokio::sync::oneshot::channel();
                    if tx.send((line, rtx)).await.is_err() {
                        return (StatusCode::SERVICE_UNAVAILABLE, "MCP worker closed")
                            .into_response();
                    }
                    match rrx.await {
                        Ok(Some(json_str)) => {
                            let mut resp = (StatusCode::OK, json_str).into_response();
                            resp.headers_mut().insert(
                                header::CONTENT_TYPE,
                                HeaderValue::from_static("application/json"),
                            );
                            resp
                        }
                        Ok(None) => StatusCode::ACCEPTED.into_response(),
                        Err(_) => (StatusCode::INTERNAL_SERVER_ERROR, "MCP worker dropped")
                            .into_response(),
                    }
                }

                let app = Router::new()
                    .route("/mcp", post(handle_mcp_post))
                    .with_state(tx_state);
                let _ = axum::serve(listener, app)
                    .with_graceful_shutdown(async {
                        let _ = shutdown_rx.await;
                    })
                    .await;
            });
        })?;

    let local_addr = bound_rx
        .recv()
        .map_err(|_| anyhow!("MCP HTTP 线程启动失败"))??;

    Ok(McpHttpHandle {
        local_addr,
        shutdown_tx: Some(shutdown_tx),
        worker_tx,
        server_thread: Some(server_thread),
        worker_thread: Some(worker_thread),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_code_mode_schema_compact_and_two_tools_only() {
        let tools = tool_definitions();
        let arr = tools.as_array().expect("tools array");
        assert_eq!(arr.len(), 2);
        assert_eq!(arr[0]["name"], "search_api");
        assert_eq!(arr[1]["name"], "execute");
        let bytes = tools.to_string().len();
        assert!(
            (1000..=1900).contains(&bytes),
            "expected compact schema ~1.2-1.8 KB, got {bytes} bytes"
        );
    }

    #[test]
    fn test_api_index_covers_all_topics_and_queries() {
        let idx = api_index();
        assert!(
            idx.blocks.len() >= 50,
            "expected >=50 parsed TS blocks, got {}",
            idx.blocks.len()
        );
        for &topic in VALID_TOPICS {
            let rendered = idx.render_topic(topic);
            assert!(
                !rendered.trim().is_empty(),
                "topic `{topic}` rendered empty"
            );
            if topic != "overview" && topic != "recipes" {
                assert!(
                    rendered.len() > 150,
                    "topic `{topic}` unexpectedly tiny: {rendered}"
                );
            }
        }
        let q1 = idx.search("decompile rodata", None, 12);
        assert!(q1.contains("foldRodata"), "expected foldRodata hit: {q1}");
        let q2 = idx.search("jni hookfield", None, 12);
        assert!(q2.contains("hookField"), "expected hookField hit: {q2}");
        let q3 = idx.search("nonexistent_xyz_token_12345", None, 12);
        assert!(q3.contains("(0 matches)"), "expected 0 matches: {q3}");

        for block in &idx.blocks {
            assert!(
                VALID_TOPICS
                    .iter()
                    .any(|&t| ApiIndex::block_matches_topic(&block.name, t)),
                "TS block `{}` is not mapped to any search_api topic",
                block.name
            );
        }

        // Verify all newly added JS APIs (4 parity groups + main per-thread/SIMD/traceSlice) are indexed
        let asm_doc = idx.render_topic("asm");
        assert!(
            asm_doc.contains("disasm("),
            "asm topic missing disasm: {asm_doc}"
        );
        assert!(
            asm_doc.contains("interface DisasmInstruction"),
            "asm topic missing DisasmInstruction"
        );
        let trace_doc = idx.render_topic("trace");
        for sym in [
            "dump(",
            "searchVal(",
            "searchAscii(",
            "searchBytes(",
            "calltree(",
            "cryptoScan(",
            "listThreads(",
            "packThreadDir(",
            "simdDeltas(",
            "nzcvDelta(",
            "setSimd(",
            "openThread(",
            "interface ThreadTraceSummary",
        ] {
            assert!(trace_doc.contains(sym), "trace topic missing `{sym}`");
        }
        let tt_doc = idx.render_topic("timetravel");
        for sym in [
            "traceSlice(",
            "interface TimeTravelTraceSliceOptions",
            "interface ThreadTraceSummary",
        ] {
            assert!(tt_doc.contains(sym), "timetravel topic missing `{sym}`");
        }
        assert!(idx.search("disasm", None, 12).contains("Emu"));
        assert!(idx.search("trace calltree", None, 12).contains("calltree("));
        assert!(idx
            .search("trace cryptoscan", None, 12)
            .contains("cryptoScan("));
        assert!(idx
            .search("trace searchascii", None, 12)
            .contains("searchAscii("));
        assert!(idx
            .search("trace searchbytes", None, 12)
            .contains("searchBytes("));
        assert!(idx
            .search("trace searchval", None, 12)
            .contains("searchVal("));
        assert!(idx.search("trace dump", None, 12).contains("dump("));
        assert!(idx
            .search("tt.traceSlice", None, 12)
            .contains("traceSlice("));
        assert!(idx
            .search("Trace.listThreads", None, 12)
            .contains("listThreads("));
        assert!(idx
            .search("tr.simdDeltas", None, 12)
            .contains("simdDeltas("));
        assert!(idx.search("tr.nzcvDelta", None, 12).contains("nzcvDelta("));
        assert!(idx.search("runThreads", None, 12).contains("runThreads("));

        // Dotted queries (including nested namespace paths like emu.mem.disasm / tr.cryptoScan)
        let q_dot_emu = idx.search("Emu.disasm", None, 12);
        assert!(
            q_dot_emu.contains("## Emu") && q_dot_emu.contains("disasm("),
            "{q_dot_emu}"
        );
        let q_dot_trace = idx.search("Trace.diff", None, 12);
        assert!(
            q_dot_trace.contains("## Trace") && q_dot_trace.contains("diff("),
            "{q_dot_trace}"
        );
        let q_dot_mem = idx.search("mem.disasm", None, 12);
        assert!(
            q_dot_mem.contains("MemNamespace") && q_dot_mem.contains("disasm("),
            "{q_dot_mem}"
        );
        let q_dot_emu_mem = idx.search("emu.mem.disasm", None, 12);
        assert!(
            q_dot_emu_mem.contains("MemNamespace") && q_dot_emu_mem.contains("disasm("),
            "{q_dot_emu_mem}"
        );
        let q_dot_jni = idx.search("jni.hookField", None, 12);
        assert!(
            q_dot_jni.contains("JniNamespace") && q_dot_jni.contains("hookField("),
            "{q_dot_jni}"
        );
        let q_dot_tr = idx.search("tr.cryptoScan", None, 12);
        assert!(
            q_dot_tr.contains("TraceReaderHandle") && q_dot_tr.contains("cryptoScan("),
            "{q_dot_tr}"
        );
    }

    #[test]
    fn test_truncate_utf8_chars_safety() {
        let s = "你好世界🌍abc";
        let (p, full, trunc) = truncate_utf8_chars(s, 5);
        assert!(trunc);
        assert_eq!(full, 8);
        assert_eq!(p, "你好世界🌍");

        let (p2, full2, trunc2) = truncate_utf8_chars(s, 8);
        assert!(!trunc2);
        assert_eq!(full2, 8);
        assert_eq!(p2, s);
    }

    #[test]
    fn test_execute_core_semantics_and_edge_cases() {
        struct TempDirGuard(PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let dir = std::env::temp_dir().join(format!("runidbg_mcp_unit_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let _dir_guard = TempDirGuard(dir.clone());
        let init_js = dir.join("init.js");
        fs::write(
            &init_js,
            "S.initMarker = 'loaded'; console.log('init-log');",
        )
        .unwrap();

        let mut srv = McpServer::new(&dir, Some(&init_js)).expect("McpServer::new");

        let call = |s: &mut McpServer, id: u64, name: &str, arguments: Value| -> (bool, String) {
            let req = json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "tools/call",
                "params": { "name": name, "arguments": arguments }
            })
            .to_string();
            let raw = s.handle_message(&req).expect("resp");
            let v: Value = serde_json::from_str(&raw).unwrap();
            (
                v["result"]["isError"].as_bool().unwrap(),
                v["result"]["content"][0]["text"]
                    .as_str()
                    .unwrap()
                    .to_string(),
            )
        };

        // 1. Single expression with trailing `;`, object literal, persistent S & cwd
        let (is_err, txt) = call(
            &mut srv,
            1,
            "execute",
            json!({ "code": "{ a: 1, m: S.initMarker, hasCwd: typeof cwd === 'string' && cwd.length > 0 };" }),
        );
        assert!(!is_err, "{txt}");
        let p: Value = serde_json::from_str(&txt).unwrap();
        assert_eq!(p["ok"], true);
        assert_eq!(p["result"]["a"], 1);
        assert_eq!(p["result"]["m"], "loaded");
        assert_eq!(p["result"]["hasCwd"], true);
        assert_eq!(p["logs"], json!([]));

        // 2. Multi-statement + async/await + BigInt + Uint8Array + Error + Circular + DAG
        let (is_err, txt) = call(
            &mut srv,
            2,
            "execute",
            json!({
                "code": r#"
                    console.log("step-async");
                    const v = await Promise.resolve(99n);
                    const shared = { k: 7 };
                    const cyc = { name: "node" };
                    cyc.self = cyc;
                    return {
                        big: v,
                        bytes: new Uint8Array([0xde, 0xad, 0xbe, 0xef]),
                        err: new TypeError("sample-err"),
                        dag: [shared, shared],
                        cyc
                    };
                "#
            }),
        );
        assert!(!is_err, "{txt}");
        let p: Value = serde_json::from_str(&txt).unwrap();
        assert_eq!(p["result"]["big"], "99");
        assert_eq!(p["result"]["bytes"]["__type"], "bytes");
        assert_eq!(p["result"]["bytes"]["hex"], "deadbeef");
        assert_eq!(p["result"]["bytes"]["length"], 4);
        assert_eq!(p["result"]["err"]["__type"], "error");
        assert_eq!(p["result"]["err"]["name"], "TypeError");
        assert_eq!(p["result"]["err"]["message"], "sample-err");
        assert_eq!(p["result"]["dag"], json!([{ "k": 7 }, { "k": 7 }]));
        assert_eq!(p["result"]["cyc"]["self"], "[Circular]");
        assert_eq!(p["logs"], json!(["[log] step-async"]));

        // 3. Truncation with multi-byte UTF-8 and $last preservation
        let (is_err, txt) = call(
            &mut srv,
            3,
            "execute",
            json!({
                "code": "Array.from({ length: 120 }, (_, i) => ({ idx: i, text: '你好世界🌍_' + i }))",
                "maxOutputChars": 500
            }),
        );
        assert!(!is_err, "{txt}");
        let p: Value = serde_json::from_str(&txt).unwrap();
        assert_eq!(p["ok"], true);
        assert_eq!(p["truncated"], true);
        assert!(p["fullChars"].as_u64().unwrap() > 500);
        assert_eq!(p["preview"].as_str().unwrap().chars().count(), 500);
        assert_eq!(p["lastSummary"]["type"], "array");
        assert_eq!(p["lastSummary"]["length"], 120);
        assert!(p["hint"].as_str().unwrap().contains("$last"));

        let (is_err, txt) = call(&mut srv, 4, "execute", json!({ "code": "$last[119].idx" }));
        assert!(!is_err, "{txt}");
        let p: Value = serde_json::from_str(&txt).unwrap();
        assert_eq!(p["result"], 119);

        // 4. Reset without code re-runs init_script and clears S/$last
        let (is_err, _) = call(&mut srv, 5, "execute", json!({ "code": "S.temp = 123;" }));
        assert!(!is_err);
        let (is_err, txt) = call(&mut srv, 6, "execute", json!({ "reset": true }));
        assert!(!is_err, "{txt}");
        let p: Value = serde_json::from_str(&txt).unwrap();
        assert_eq!(p["ok"], true);
        assert_eq!(p["reset"], true);
        let (is_err, txt) = call(
            &mut srv,
            7,
            "execute",
            json!({ "code": "({ init: S.initMarker, temp: S.temp ?? null, last: $last ?? null })" }),
        );
        assert!(!is_err, "{txt}");
        let p: Value = serde_json::from_str(&txt).unwrap();
        assert_eq!(
            p["result"],
            json!({ "init": "loaded", "temp": null, "last": null })
        );

        // 5. Async rejection preserves logs and returns structured error
        let (is_err, txt) = call(
            &mut srv,
            8,
            "execute",
            json!({ "code": "console.warn('about-to-fail'); await Promise.reject(new Error('async-boom'));" }),
        );
        assert!(is_err, "{txt}");
        let p: Value = serde_json::from_str(&txt).unwrap();
        assert_eq!(p["ok"], false);
        assert!(p["error"].as_str().unwrap().contains("async-boom"));
        assert_eq!(p["logs"], json!(["[warn] about-to-fail"]));

        let _ = fs::remove_dir_all(&dir);
    }
}
