# QuickJS Offline Emulation, Hooks & `.rtape` Time-Travel Reference

Run scripts with:
```bash
runidbg-cli --log-level info run --freeze-layout probe.js -- arg1 arg2
```
Generate TypeScript declarations anytime via `runidbg-cli init-types .` (writes `runidbg.d.ts`).

---

## 1. Minimal Boot & Environment Diagnostics Template

```javascript
const emu = Emu.create({
  backend: "unicorn",            // unicorn (trace/hooks/GDB) | dynarmic | hypervisor | kvm
  packageName: "com.example.app",
  searchPaths: ["./libs"],
  device: "pixel8pro",           // pixel5 | pixel8pro | s24ultra | xiaomi14 | custom object
  realClock: false,              // deterministic clock for reproducible diffs
  timeNs: 1700000000000000000n,  // optional exact Unix nanosecond timestamp (BigInt / string)
  clockStepNs: 1000000n,         // optional deterministic increment per read (0n = frozen)
  freezeLayout: true,            // isolate host allocs into [host-scratch]
});
emu.diag.enable();
emu.setLimits({ timeoutMs: 30000, maxInstructions: 0 }); // honored via Watchdog preemption on KVM/Hypervisor too!

emu.jni.onUnhandled((info) => {
  console.log(`[JNI] ${info.kind} ${info.className}.${info.name}${info.sig}`);
  return 0;
});

const mod = emu.load("./libs/libtarget.so");
try {
  const ver = emu.jniOnLoad(mod);
  console.log("JNI_OnLoad =", ver ? "0x" + ver.toString(16) : null);
} catch (e) {
  console.error(emu.lastCrash()?.formatted || e);
}
console.log("RegisteredNatives:", JSON.stringify(emu.jni.registeredNatives()));
console.log("EnvDiag:", JSON.stringify(emu.diag.report(), null, 2));
```

### Patching Missing Environment Reported by `EnvDiag`
- `missingFiles`: `emu.vfs.writeFile(path, content)` or `emu.vfs.mountOverlay(guestDir, hostDir)`
- `missingProperties`: `emu.vfs.setProperty(key, val)` or `emu.vfs.setDevice(...)`
- `missingSyscalls`: `emu.hook.syscall(nr, (ctx, nr) => retVal)`
- `missingJni`: `emu.jni.hook("pkg/Class", { method(a, b) { ... } })`
- Auto-generate stub boilerplate: `console.log(emu.diag.generatePatchJs())`

### Built-in libc Data Symbols (`STT_OBJECT`), Cooperative Threads & Registered Natives
Common libc data symbols (`environ`, `_ctype_`, `__sF`, `stdin`/`stdout`/`stderr`, `__stack_chk_guard`, `optind`, `tzname`, `__progname`) are automatically backed by valid RW memory in `HLE_DATA_BASE (0x1020_0000)` (and `getenv()` reads directly from `*environ`), while any unimplemented `STT_OBJECT` receives RW zeroed memory with a `WARN` instead of an executable trampoline. Only defer `.init_array` (`emu.load(so, { runInit: false })`) if a target expects non-zero custom contents in an unimplemented global object.

Cooperative multi-threading (`ThreadManager`) is always active across all backends—providing per-thread stack/TLS/`errno`/TID/`pthread_key` (with exit destructors), cooperative `SYS_futex`/`SYS_sched_yield`/`SYS_nanosleep`, and full POSIX sync HLEs (`pthread_mutex*`/`cond*`/`rwlock*`/`sem_*`/`barrier*`). Drive background/detached worker threads to completion via:
```javascript
const slices = emu.runThreads(5000); // timeoutMs
```

After `emu.jniOnLoad(mod)`, inspect registered JNI methods directly (including resolved `module` and `offset`):
```javascript
const mod = emu.load("./libs/libtarget.so");
emu.jniOnLoad(mod);
for (const m of emu.jni.registeredNatives()) {
  console.log(`${m.className}.${m.name}${m.sig} -> ${m.module}+0x${m.offset?.toString(16)}`);
}
```

---

## 2. Full / Per-Thread / SIMD Trace Capture & Offline JS Querying

```javascript
// Scope [start, end] to target module; HLE memcpy/memset/malloc/free/rand/srand are still recorded in .ext!
emu.trace.start({
  output: "./run.trace",         // single-thread: writes ./run.trace + ./run.trace.ext + ./run.modules
  // dir: "./mt_trace",          // or per-thread directory (threads.json + tid_<tid>.idx/.ext)
  // perThread: true,            // independent per-thread BinaryTracer pool with SharedCodeCache
  level: "full",                 // fast (UC_HOOK_BLOCK) | reg_delta | full (required for .ext)
  traceSimd: false,              // optional NEON/SIMD (Q0..Q31) + NZCV deltas (zero overhead when false)
  start: mod.base,
  end: mod.base + mod.size,
  capacity: 4000000,             // default 262144; raise for large calls
  paused: false,                 // optional: toggle with emu.trace.resume()/pause() inside hooks
});

const cls = emu.jni.findClass("pkg/TargetClass");
const ret = emu.jni.withLocalFrame(() => {
  const arg = emu.jni.newString("input_payload");
  return emu.call(mod.base + 0x12340, emu.jni.envPtr, cls, 301, 0, arg);
});

const st = emu.trace.stop();
if (st.truncated) console.warn("Trace truncated! Increase capacity:", st);

// Pack single-thread trace into .rtrace v1, or per-thread directory into .rtrace v2
Trace.pack("./run.trace", "./run.rtrace", { baseAddr: mod.base, note: "cmd=301" });
// Trace.packThreadDir("./mt_trace", "./mt_trace.rtrace", { baseAddr: mod.base });

// Programmatic omniscient query in JS (supports .rtrace v1/v2, multi-thread dir, and raw .idx)
const threads = Trace.listThreads("./run.rtrace");
const tr = Trace.open("./run.rtrace", { tid: threads[0].tid });
const simd   = tr.simdDeltas(128);                       // Q0..Q31 deltas when traceSimd was enabled
const nzcv   = tr.nzcvDelta(128);                        // PSTATE.NZCV delta when traceSimd was enabled
const strs   = tr.scanStrings({ minLen: 4, onlyWrites: true, limit: 200 });
const writes = tr.findWrites(0xdeadbeefn, { width: 4 }); // lossless BigInt
const snap   = tr.reconstructMem(0x50006470, 32);        // { bytes: Uint8Array, hex, knownBytes, ... }
const pseudo = tr.taintToC({ addr: 0x50006470, len: 16, fromIdx: 1000, foldRodata: true, emitSmt2: true });
tr.close();
```

---

## 3. Fast Rust-Side Hooks, Online VM Watcher & `good64` Patching

```javascript
// 1. Lossless 64-bit register/memory watchpoint (use reg64() & val64 BigInt!)
const mh = emu.hook.mem(
  [buf, buf + 64],
  { write: true, value: 0xdeadbeefn, size: 4, pcRange: [mod.base, mod.base + mod.size], bigInt: true },
  (ctx, access, addr, size, val, val64) => {
    console.log(`pc=0x${ctx.pc.toString(16)} x8=0x${ctx.reg64("x8").toString(16)} val=0x${val64.toString(16)}`);
  }
);
if (mh.unmapped) console.warn("Target memory not mapped yet!");

// 2. Online custom-VM register-file watcher (auto-tracks stack frame relocations)
const watcher = emu.vm.watchRegfile({
  baseReg: "x25",
  count: 32,
  size: 8,
  dispatcherPc: mod.base + 0x12340,
  bcReg: "x23",                  // set bcDeref: true if [x23] stores bytecode PC
  layout: { op: [6, 6], fields: [12, 17, 22, 27] },
});
emu.call(mod.base + 0x10000);
console.log(watcher.format(100));
watcher.detach();

// 3. Built-in good64 ARM64 hot-patching & inline jump
const stub = Emu.asm("paciasp; mov x0, #0x42; autiasp; ret", 0x40001000);
const reloc = Emu.relocateAsm(stub, 0x40001000, 0x80001000);
emu.mem.patchAsm(mod.base + 0x1000, "mov x0, #1; ret");
emu.mem.inlineJump(mod.base + 0x2000, mod.base + 0x1000);
```

---

## 4. Flat `.rtape` v3 Cross-Backend Relay, Time-Travel & On-Demand `traceSlice`

Fast-forward expensive initialization on `dynarmic` or `hypervisor`, save a flat `.rtape` v3 checkpoint (persisting full `ThreadManager` worker contexts & POSIX sync state), then replay on `unicorn` with block-accelerated (`UC_HOOK_BLOCK`) Time-Travel recording and extract bit-exact `traceSlice` windows on demand:

```javascript
// Stage A: Fast-forward init on Dynarmic / Hypervisor
const fast = Emu.create({ backend: "dynarmic", packageName: "com.example.app", freezeLayout: true });
const mod = fast.load("./libs/libtarget.so");
fast.jniOnLoad(mod);
fast.saveTape("./init.rtape", "after_init");

// Stage B: Relay to Unicorn for UC_HOOK_BLOCK time-travel recording
const uc = Emu.loadTape("./init.rtape", { backend: "unicorn", checkpoint: "after_init" });
uc.record.start({ keyframeInterval: 10000, captureJni: true });
uc.call(mod.base + 0x12340, ...);
uc.record.bookmark("done");
uc.record.stop("./sign_tt.rtape");

// Stage C: Offline reverse watchpoint + on-demand bit-exact traceSlice (or GDB via `runidbg-cli debug --tape`)
const tt = Emu.openTimeTravel("./sign_tt.rtape");
tt.seekBookmark("done");
const writer = tt.findPrevWrite(dstAddr, 8);
const slice = tt.traceSlice({
  startInsn: Math.max(0, writer.insn - 5000),
  endInsn: writer.insn + 100,
  level: "full",
  traceSimd: true,
  perThread: false,
  outRtrace: "./window.rtrace",
});
tt.close();
```

---

## 5. Multi-Core HTTP / JSON-RPC Service Mode

Expose an initialized emulator script as a multi-worker local service:
```bash
runidbg-cli serve ./worker.js --listen 127.0.0.1:8080 --workers auto --timeout-ms 30000
```
