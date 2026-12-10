# Changelog

All notable changes to `runidbg` and `runidbg-zygisk` are documented in this file.

## [v0.6.3] - 2026-04-20

### Multi-Layer Tracer & Time-Travel Performance (`src/tracer/*`, `src/timetravel/*`)
- **Layer 1 — Unicorn Trace Hot-Path Optimization**:
  - Added a 65,536-entry direct-mapped ARM64 opcode + sound GPR/SIMD/NZCV write-mask cache (`InsnCacheEntry`).
  - Replaced heap-allocating register reads with zero-alloc `uc_reg_read` (single-destination fast path) and stack-buffered `uc_reg_read_batch` incremental sampling.
  - Narrowed and merged `UC_HOOK_CODE` allow-ranges (`merge_allow_ranges_for_unicorn`) and switched memory hooks to the `MEM_READ_AFTER | MEM_WRITE` fast path.
- **Layer 2A — `TraceLevel::Fast` via `UC_HOOK_BLOCK`**:
  - Accelerated `TraceLevel::Fast` using `UC_HOOK_BLOCK`, a 16,384-slot direct-mapped block cache (`FastBlockEntry`), a contiguous 524,288-entry opcode slab, and a pending-block commit/truncation protocol for exact truncation on exceptions or early stops.
- **Layer 2B — Per-Thread Tracing (`ThreadTracePool`) & `.rtrace` v2 Multi-Thread Archives**:
  - Added `ThreadTracePool` with a pool-level `SharedCodeCache`, supporting both `InMemory` and `Directory` (`threads.json` + `tid_<tid>.idx/.ext`) modes with O(1) active tracer swap on thread switches.
  - Added backward-compatible `.rtrace` v2 multi-thread archive format (`TraceArchive::pack_thread_dir`, JS `Trace.packThreadDir` / `Trace.listThreads` / `Trace.open(path, { tid })`, CLI `runidbg-cli threads`, `--tid` / `--tid-a` / `--tid-b`, `pack`/`unpack`).
- **Layer 2C — TTD Block-Accelerated Recording/Replay & On-Demand `trace_slice`**:
  - Upgraded Time-Travel recording and fast-forward replay to `UC_HOOK_BLOCK` block stepping.
  - Added on-demand bit-exact `trace_slice` extraction over arbitrary `[startInsn, endInsn)` windows (single-thread and per-thread) across Rust (`TimeTravelPlayer::trace_slice_*`), QuickJS (`tt.traceSlice`), CLI (`runidbg-cli tape slice`), and MCP (`tt_trace_slice`).
- **Optional NEON/SIMD (`Q0..Q31`) & `NZCV` Tracing + Offline `DecodedInsnCache`**:
  - Added opt-in `traceSimd` (`emu.set_trace_simd` / `emu.trace.setSimd` / `--simd`) recording `ExtKind::SimdRegDelta` and `ExtKind::NzcvDelta` into `.ext` with zero overhead when disabled, plus JS `tr.simdDeltas()` / `tr.nzcvDelta()`.
  - Added a 16,384-slot direct-mapped `DecodedInsnCache` in `TraceReader` / `analysis` accelerating offline `dump`, `funcs`, `taint`, and `vm` hot loops.

### Cooperative Multi-Threading, POSIX Sync, Flat `.rtape` v3 & Hardware Watchdogs
- **Always-On Cooperative `ThreadManager` (`src/os/task.rs`, `src/os/syscall.rs`, `src/loader/trampoline/hle_sync.rs`)**:
  - Removed the legacy threading compatibility layer; `ThreadManager` is always enabled with per-thread 1 MiB stack, 64 KiB TLS, `errno`, logical TID, and `pthread_key` isolation (running non-null `pthread_key_create` destructors on worker exit), plus `emu.runThreads(timeoutMs)` / Rust `emu.run_threads` / MCP `emu_run_threads`.
  - Implemented cooperative `SYS_futex` (`WAIT`, `WAIT_BITSET`, `WAKE`, `WAKE_BITSET`, `REQUEUE`, `CMP_REQUEUE`), `SYS_sched_yield`, and `SYS_nanosleep`.
  - Implemented full POSIX synchronization HLEs: `pthread_mutexattr_*` (`NORMAL`/`RECURSIVE`/`ERRORCHECK`), `pthread_mutex_*`, `pthread_condattr_*`, `pthread_cond_*` (including `timedwait`/`timedwait_monotonic`), `pthread_rwlock_*`, `sem_*` (including `sem_timedwait`), and `pthread_barrier_*`.
- **Flat `.rtape` v3 Format (`src/tape.rs`)**:
  - Upgraded `.rtape` to flat `TAPE_VERSION = 3`, persisting full `ThreadManager` state (worker contexts, stacks, TLS, and sync primitives) alongside memory pages, HLE data symbols, and boot clock for cross-backend relay and TTD.
- **Hardware Backend Watchdog Preemption (`src/backend/{kvm,hypervisor}_backend.rs`)**:
  - Added reusable `KvmWatchdog` (Linux KVM) and `HvWatchdog` (macOS Hypervisor.framework) timeout preemption threads so guest infinite loops reliably honor `timeoutMs`.

### Core Runtime, Clocks, MCP 46 Tools & Codebase Cleanup
- **Nanosecond Virtual Clocks & Byte-Exact Stock C zlib 1.4 HLE**:
  - Added exact nanosecond virtual clock APIs (`timeNs`, `clockStepNs`, `bootTimeNs`, `realtimeOffsetNs`, `emu.vfs.setTimeNanos`/`getTimeNanos`/`timeInfo`/`advanceTimeNanos`, MCP `emu_set_time`/`emu_get_time`) and statically linked byte-exact stock C zlib 1.4 (`src/loader/stock_zlib.rs`).
  - Added built-in Android Bionic `_ctype_` data symbol (`STT_OBJECT`) and desktop single-instruction JNI stub recognition in offline `funcs`.
- **MCP Server Expanded to 46 Tools (`src/script/mcp.rs`)**:
  - Added `tt_trace_slice`, `trace_threads`, `emu_run_threads`, `emu_set_time`, and `emu_get_time`; added optional `tid` across offline `trace_*` tools (`tidA`/`tidB` on `trace_diff`) and `output`/`dir`/`perThread`/`traceSimd` on `emu_trace_call`.
- **Architecture Modularization & Cleanup**:
  - Removed the embedded browser UI and legacy desktop GUI/FFI layers; fixed Linux `libatomic` and Dynarmic `lib64` linking.
  - Modularized `src/tracer/{engine,reader,decompile}/`, `src/loader/trampoline/`, `src/timetravel/`, and `src/script/bridge/`.
  - Streamlined test suite to focused E2E tests (`cargo test` for fast checks; `cargo test -- --ignored` for heavy real-`.so` benchmarks).

## [v0.6.2] - 2026-12-08

### On-Device Frida Integration — Dual Mode (Scheme A & Scheme B, Closes #4)
- **Scheme A: Zygisk + Frida Zero-Export 0ms Control Page (`ctrl.shm`)**:
  - Added an all-atomic 4 KiB `MAP_SHARED` Seqlock control page (`ControlShm`, `<app_cache>/runidbg/ctrl.shm`) with `owner_pid` cross-restart stale cleanup, serialized slow-path directive application, and stale `control` file non-clobbering (`last_control_source` + `st_ino`/`st_ctime` stamp mix).
  - Keeps `librunidbg_zygisk.so` `.dynsym` strictly at 2 Zygisk API v4 exports (`zygisk_module_entry`, `zygisk_companion_entry`) with zero stealth regression while allowing Frida JS (`runidbg.withTrace()`) to toggle `start`/`stop`/`reset`/`probe`/`trace` in <1 ms (bypassing the 200 ms file poll throttle).
- **Scheme B: Standalone No-Zygisk `librunidbg_agent.so` (`--features agent`)**:
  - Added optional `agent` feature in `crates/runidbg-zygisk` + `agent.map` linker script exporting strictly 7 `runidbg_agent_*` C ABI functions (`version`, `init`, `init_with_env`, `control`, `hook_addr`, `scan_hooks`, `status_json`), all `catch_unwind`-guarded, supporting multi-user Android sandboxes (`/data/user/<uid/100000>/<pkg>/cache/runidbg`), `libdl.so` GOT `dlopen` hooks, `JNIEnv->RegisterNatives` vtable hook, and runtime `runidbg_agent_hook_addr()` with automatic `MemoryRouter` RX-range registration.
  - Added `./scripts/build-zygisk.sh --agent [--with-qbdi]` (and Release workflow artifacts `librunidbg_agent-*.so` + `librunidbg_agent-qbdi-*.so`) with exact 7-symbol `.dynsym`, `DT_NEEDED` allowlist, and 16 KB `PT_LOAD` alignment checks.
- **Unified Frida 16 & 17 Bridge & On-Device Helper (`scripts/frida-runidbg.js`, `scripts/zygisk-trace.sh`)**:
  - Added `scripts/frida-runidbg.js` using direct `libdl.so` `dlopen`/`dlsym` (working around Frida 17 `Module.load()` `/data/user/0` vs `/data/data` path mismatch on Android 15), re-attach module reuse, ARM64 Seqlock memory barriers, auto-`JNIEnv*` discovery via `Java.performNow`, async/Promise `withTrace`, and standard `rpc.exports`.
  - Added `frida`, `frida-attach`, `agent`, `agent-attach`, and `-u <user_id>` to `scripts/zygisk-trace.sh`, and switched `pull` to `cp + adb pull` with FD 3 isolation to eliminate Magisk/APatch/KernelSU `su` PTY `\r\n` binary corruption.
  - Verified end-to-end on real Android 15 hardware (`arm64-v8a`, PAC+TBI, Frida 17.15.3) including live `dlopen` + `JNI_OnLoad` + `RegisterNatives` dynamic JNI capture on 8.3 MB commercial `libtiny.so`.

### Offline Trace Analysis & Dumped ELF64 Auto-Repair (`src/tracer/analysis.rs`, `src/loader/elf.rs`, PR #3)
- Improved offline `funcs` JNI vtable detection (`detect_jni_vtable_call`): falls back to concrete `.ext` `MEM_READ` pointer matching (TBI-aware) when compilers reload `JNIEnv*` from stack slots instead of `mov x0, Xenv`, and disambiguates `JavaVM::GetEnv` (`+0x30` with `JNI_VERSION_1_1..1_6`) from `JNIEnv::FindClass`.
- Added automatic in-memory ELF64 repair for dumped/rebuilt `.so` images with zeroed/corrupt `PT_LOAD` `p_offset`/`p_filesz`, missing/unusable `DT_SYMTAB`/`DT_STRTAB`/`DT_HASH`, or corrupt section tables, preserving original guest `e_ehdr` bytes while allowing `goblin` and `runidbg-cli --elf` / `SymbolResolver` to load dumped binaries cleanly.

## [v0.6.1] - 2026-12-04

### Offline Emulation & Dynamic Linker (`src/loader/*`, `src/os/*`, `src/tape.rs`)
- **Built-in libc Data Symbols & `STT_OBJECT` RW Fallback (No More Executable Trampoline Dereference)**:
  - Added a dedicated RW HLE data region (`HLE_DATA_BASE = 0x1020_0000`, `[emu:hle_data]`) pre-populated with Android-realistic `environ`/`__environ`/`_environ` (`char*[]` + `NULL`), `__sF` (3×152B `FILE` synced with `stdio_streams`), `stdin`/`stdout`/`stderr`, `__stack_chk_guard`, `optind`/`opterr`/`optopt`/`optarg`/`optreset`, `tzname`/`timezone`/`daylight`, and `__progname` — exposed to ELF relocations, `dlsym()`, and raw-byte `getenv()`.
  - Unimplemented `STT_OBJECT`/`STT_COMMON` relocations now allocate RW zeroed memory (sized by `max(st_size, addend + 64)`) with a `WARN` instead of filling executable `RET`/`SVC` trampoline addresses; cross-module reuse checks requested size growth and logs a `WARN`.
  - Added `.rtape` persistence for HLE data symbol metadata and `boot_clock_ns` for deterministic Time-Travel `sysinfo().uptime` (unified into the flat `.rtape` v3 format in `v0.6.3`).
- **Anti-Tamper Syscalls & libc HLE (`faccessat` / `faccessat2` / `sysinfo` / `getppid` / `getenv`)**:
  - Implemented `SYS_faccessat` (48), `SYS_faccessat2` (439), `SYS_sysinfo` (179, LP64 AArch64 112B `struct sysinfo` with realistic relative `uptime` and `tt_bus`-recorded clock reads), plus libc HLE `faccessat`, `sysinfo`, `getppid`, `getenv`, and `syscall(48|439|173|179)`.
  - Fixed `VirtualFs::set_use_real_clock(true -> false)` and `restore_tape_state` boot-clock anchoring so `time(NULL) - sysinfo.uptime` always stays realistic.

### Offline Trace Analysis, `decompile`, `strings`, `vm` & JS/MCP Parity
- **Magic-Based `.rtrace` / Raw `.idx` Detection & Unified `triage` Scanning**:
  - `TraceReader` / `resolve_sibling_ext_path` now detects compressed `.rtrace` archives strictly by `RTRC` header magic rather than filename extension, automatically loading `<path>.ext` / `.modules` even when JS `emu.trace.start({ output: "foo.rtrace" })` writes a raw `.idx` stream.
  - `runidbg-cli triage <dir>` and `batch-diff <dir>` now scan `.rtrace`, `.trace`, and `.idx` while automatically deduplicating raw `<stem>.idx`/`.trace` against packed `RTRC` `<stem>.rtrace`.
- **`decompile --fold-rodata` Backfill, `--elf` Folding, Epoch Isolation & Exact Odd-Length Buffers**:
  - Added `--elf <lib.so>[@base]` / `--base` (and JS `Trace.taintToC({ elf, base })` with strict type validation) to fold and verify static ELF `.rodata` segments directly.
  - Sequentialized per-event HLE application and `MEM_READ` / HLE `synth_writes` sample backfill; added per-address write-epoch isolation (`SymMemByte { addr, epoch, sample }`, SMT2 `mem_{addr:x}_v{epoch}`) so repeated writes to the same buffer (e.g. consecutive `gettimeofday`/`getrandom`) never alias (`tv2 - tv1 != 0`).
  - Restricted scalar `TaintSeed::Mem` output to exact `{1, 2, 4, 8}` byte widths so `3/5/6/7`-byte buffers use exact-length buffer mode without phantom unwritten tail bytes (`verify=UNCHECKED`).
- **`strings --final-only` & `--dedup-addr`, `vm` Nested/Re-entrant VMP Annotations & `emu.jni.registeredNatives()`**:
  - Added `--final-only` (preserving pre-`free()` heap strings via `HleFree` force-harvest) and `--dedup-addr` (O(N log N) overlapping-interval subsumption unifying `ascii`/`utf8` to collapse RC4 S-Box swap churn) across CLI, JS `Trace.scanStrings`, and MCP `trace_strings`.
  - Upgraded `vm --merge-by-bcmem` with `[re-entrant VMP]` / `[nested VMP]` annotations on VM-Exit calls, short `[target_pc, target_pc+0x20]` tail-jump trampoline filtering, `initial_reg_snapshot()` seeding, and SP-guarded `reentrant_exit_watch` preserving exact `ret_x0` across shared-`BLR` re-entrant VMP + inner leaf calls.
  - Upgraded JS `emu.jni.registeredNatives()` to include resolved `{ module, offset }` alongside `{ className, name, sig, fnPtr }`.

### AI Agent Skill Package (`skills/runidbg/`)
- Added modular [`skills/runidbg/`](./skills/runidbg/SKILL.md) skill package compatible with `npx skills add TsingShui/runidbg`, Antigravity, Claude Code, Codex, and Cursor (`SKILL.md` + `references/{cli-reference,js-emulation,zygisk-ondevice,reversing-playbooks}.md`).

## [v0.6.0] - 2026-12-02

### Offline Analysis Engine (`runidbg-cli` / `src/tracer/*`)
- **`decompile` Known-Bits Propagation, Byte-Packing & Multi-Sample Verification**:
  - Added bit-level `KnownBits { zero, one }` propagation in `BvArena` to fold zero-extended VMP byte noise (`(uint64_t)(uint8_t)x >> 8 -> 0`) and redundant masks/shifts while preserving strict `verify=PASS` soundness (`Shl` upper-bit bounds, `Clz`/`Rbit` width guards).
  - Added contiguous 2/4/8-byte `Or`-tree packing detection and expansion into clean `out[0..N]` array assignments (`single_packed_bytes` verified byte-by-byte and aligned with `SMT-LIB2`).
  - Added `--verify-trace <ref.rtrace>` (`decompile_slice_with_refs`) to prevent `--fold-rodata` from falsely folding cross-sample dynamic bytes (such as monotonic sequence numbers or dynamic XOR masks) across differing ASLR bases without disturbing static `.rodata` or VMP bytecode constants.
- **Distributed VMP Lifting & VM-Exit Summary (`vm`)**:
  - Added `--merge-by-bcmem` to merge distributed `BR` dispatchers sharing a `bc_mem`/`bc_reg` bytecode pointer into a single unified virtual instruction timeline.
  - Added automatic `--base-reg` and `--layout` inference (scanning ARM64 GPR register-indexed loads/stores and `UBFX`/`LSR` bitfield extractions; `VmWordLayout::parse_spec` now directly accepts `[name:]<lsb>[:<width>]`).
  - Added `--elf` symbol resolution, inline VM-Exit external `BL`/`BLR` (with `ret_x0` pairing), HLE, and `SVC #0` annotations, plus a full-trace **Section 4 VM-Exit Summary Table** covering all `total_vm_steps`.
- **Multi-Trace Protocol Diff (`batch-diff`) & Exact Register Snapshots (`regs`)**:
  - Added `runidbg-cli batch-diff <dir-or-traces...> [--pc +0xoff|lib+0xoff|0xaddr] [--buf x0:x1|x0:64] [--input|--output] [--len N] [--exact-len N] [--json]` to align buffers across N ASLR-randomized traces (bounded to matching function `RET` via return-address stack, supporting read-only input buffers and HLE `memcpy`/`memset`) and classify every offset as `CONST`, `MONO` (signed 8-bit modular step), `ENUM`, or `DYN`.
  - Added `runidbg-cli regs <trace> --at <seq> [--base <hex>] [--elf <so>] [--json]` to reconstruct full pre-exec `X0..X30` / `SP` / `PC` snapshots from initial entry state + register deltas.
- **CLI Ergonomics, Inline `SVC #0`, `crypto-scan`, `strings`, `triage` & `--json`**:
  - Unified module-relative `--pc` / `--stop-at-pc` / `--dispatcher` syntax (`+0x100628` and `libfoo.so+0x100628`).
  - Added `dump --seq-range a..b` and on-demand ARM64 `SVC #0` inline decoding (`SYS_openat("/proc/self/exe", flags=0x0) = 0x3`).
  - Added `HleSource` tracking for `srand` (subop `7`) and linked `rand`/`random` taint origins back to preceding `srand(seed)`.
  - Upgraded `crypto-scan` with short-window 256-entry `CRC32 (Table)` / `CRC32C (Table)` detection (`distinct >= 2` with exact 4-byte table base alignment), ±512 function-bounded I/O buffer inference with `HleMemcpy` tracking (surfacing SHA-256/MD5 input & digest buffers), and `start_seq`/`end_seq` alongside `start_idx`/`end_idx` in `--json`.
  - Raised `strings` default `--max-len` to `2048` with accurate `[truncated]` / `"truncated"` flagging across ASCII, UTF-8, and UTF-16LE.
  - Added built-in `runidbg-cli triage <dir> [--top N] [--json]` and zero-dependency `--json` output across `taint`, `vm`, `calltree`, `crypto-scan`, `strings`, `stats`, `regs`, `batch-diff`, and `triage`.

### On-Device Android Tracer (`runidbg-zygisk` & `scripts/zygisk-trace.sh`)
- **Android 8–15 Seccomp-Safe Memory Reader (`SIGSYS` Fix)**:
  - Replaced `SYS_process_vm_readv` (#270, blocked by `SECCOMP_RET_TRAP` in Android `untrusted_app`) on `target_os = "android"` with seccomp-allowlisted `pipe2(O_CLOEXEC | O_NONBLOCK)` + 4KB page-boundary `write`/`read` kernel copy (MTE/TBI-safe, zero `SIGSYS`/`SIGSEGV`, zero persistent FDs).
- **Hit-Only Probe Mode, Trigger Filters & Live Per-Hook Hot Control**:
  - Added `"mode": "probe"` (`[PROBE]` summary log with `tid`/`LR`/`X0..X3` and safe ASCII C-string preview, zero emulation overhead, independent of trace `max_hits`).
  - Added pre-emulation register filters (`"filter": "w2 != 0x01000003"`), per-register dedup (`"unique_reg": "w2"`), per-hook `"max_hits"`, and fault-safe memory/string trigger filters (`"mem_filter": "[x1+0] != 0x30"`, `"str_reg"` + `"str_contains"` / `"str_filter": "x0 contains /api/order"` up to 2048B) guarded by `ActiveHookGuard` against reentrancy.
  - Extended hot control files (`256B` limit) with live per-hook commands without restarting the app: `probe <pat>`, `trace <pat>`, `enable <pat>`, `disable <pat>` (with `+`/`_` pattern normalization, automatic replay onto late `dlopen`/`RegisterNatives` hooks, and full revert on control file deletion).
- **Nested Hook Absorption Telemetry**:
  - Both Unicorn and QBDI backends now count sibling/inner hooks absorbed inside an outer trace and record `absorbed=inner:2` in `.rtrace` `note`, logcat, and `runidbg-cli triage`.
- **APatch / Zygisk Next Companion Survival & One-Command Helper Script**:
  - Preserved pre-connected Companion FDs on USAP (`fds_to_ignore == NULL`) with `(st_dev, st_ino)` + `S_IFSOCK`/`SOCK_STREAM` + `poll` survival checks in `postAppSpecialize`.
  - Added fixed logcat marker `[RUNIDBG_TRACE_DIR] <dir> (mode=...)` and atomic `latest_dir.txt` on app-cache fallback.
  - Added [`scripts/zygisk-trace.sh`](./scripts/zygisk-trace.sh) (`clean` / `start` / `stop` / `reset` / `probe` / `trace` / `enable` / `disable` / `cmd` / `pull` via binary-safe `adb exec-out` with mtime dedup / `launch` / `status` / `triage`), verified on macOS Bash 3.2 and GNU Bash.

## [v0.5.4] - 2026-12-01
- Replaced unmapped `0xdead0000` sentinel with executable ARM64 landing pad `runidbg_emulation_return_sentinel` + per-thread `ReturnSentinelAnchor`, fixing `SIGSEGV` on native libraries escaping Unicorn/QBDI via `sigaction` + `SVC tgkill` + native `siglongjmp`.
- Added `status=NONLOCAL_NATIVE_RETURN` trace metadata and immediate QBDI VM poisoning on non-local return.

## [v0.5.3] - 2026-12-01
- Dynamic PAC/BTI HWCAP gating via `getauxval(AT_HWCAP/AT_HWCAP2)`, fixing `SIGILL` on ARMv8.0–8.2 devices without hardware PAC.
- Short-function boundary detection and ±127 MiB near-branch-island 4B/8B inline hooks (`good64`), 128-bit dual-hash Bloom pruning in QBDI C++ shim, and 16-slot direct-mapped symbol cache.

## [v0.5.2] - 2026-12-01
- Added optional QBDI AArch64 LLVM MCJIT DBI backend (`runidbg-zygisk-qbdi`, per-hook `"backend": "unicorn" | "qbdi"` override) alongside Unicorn 2.1.
