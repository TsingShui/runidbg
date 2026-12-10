# runidbg TODO

记录已完成与后续计划落地的工程改进项。

---

## 已完成（`v0.6.3`）

### 1. [x] Linker：内置 Android Bionic `_ctype_` 数据符号 (`STT_OBJECT`)

- **来源**：`v0.6.2` 桌面离线加载真实 Android `.so`（如小红书 `libtiny.so`）实测发现。
- **实现**：
  - 在 `src/loader/trampoline/` 将 `_ctype_` 加入 `TrampolineTable::is_builtin_data_symbol`，并通过 `build_bionic_ctype_table()` 构造与 Android 15 Bionic `libc.so` 逐字节一致的 257 字节分类表，写入 8 字节全局指针 `const char* _ctype_`；配合 `src/loader/linker.rs` 的幂等初始化与 `sym_size` / `R_AARCH64_JUMP_SLOT` 守卫。
  - 回归验证见 `tests/libnms_compat_regressions.rs`（`test_bionic_ctype_builtin_data_symbol`）。

### 2. [x] 离线 `funcs`：兼容桌面独立仿真 trace 的 JNI 桩识别

- **来源**：`v0.6.2` 对比 Android 15 真机混合 trace 与桌面 Unicorn 独立仿真 trace 时发现。
- **实现**：
  - 在 `src/tracer/analysis.rs` 扩展 `BLR`/`BLRA` 归类以识别 1-insn `RET` 外部 JNI 桩，强化 `JavaVM::GetEnv` vs `JNIEnv::FindClass` 回溯，并在 `insn_writes_gpr` 中补齐 PAC/独占存储/LSE 原子指令。
  - 回归验证见 `tests/trace_analysis_v051.rs`（`test_desktop_single_insn_jni_stub_funcs_detection`）。

### 3. [x] 协作式多线程、POSIX 同步原语与扁平 `.rtape` v3

- 移除旧线程兼容层，全面启用常驻 `ThreadManager`（每线程 1 MiB 栈 / 64 KiB TLS / `errno` / TID / `pthread_key` 退出析构器）与 `emu.runThreads(timeoutMs)` / MCP `emu_run_threads`。
- 落地协作式 `SYS_futex`（`WAIT`/`WAIT_BITSET`/`WAKE`/`WAKE_BITSET`/`REQUEUE`/`CMP_REQUEUE`）、`SYS_sched_yield`、`SYS_nanosleep` 及全套 POSIX 同步 HLE（`pthread_mutexattr_*` / `pthread_mutex_*` / `pthread_cond*` / `pthread_rwlock_*` / `sem_*` / `pthread_barrier_*`）。
- 升级至扁平 `.rtape` v3 格式，完整持久化 `ThreadManager` 线程上下文与同步原语状态；为 Linux KVM 与 macOS Hypervisor.framework 实现独立 Watchdog 超时抢占。

### 4. [x] 多层 Tracer 性能优化、每线程追踪、SIMD/NZCV、`.rtrace` v2 与 TTD 按需 `trace_slice`

- **Layer 1**：65,536 槽直接映射 ARM64 opcode + GPR/SIMD/NZCV 写掩码缓存、零分配 `uc_reg_read`/`uc_reg_read_batch` 增量采样、合并收窄 `UC_HOOK_CODE` 区间、`MEM_READ_AFTER | MEM_WRITE` 快路径。
- **Layer 2A**：`TraceLevel::Fast` 升级为 `UC_HOOK_BLOCK` + 16,384 槽基本块缓存 + opcode Slab + pending-block 提交/截断协议。
- **Layer 2B**：`ThreadTracePool` 每线程独立追踪 + 池级 `SharedCodeCache`（`InMemory` / `Directory`：`threads.json` + `tid_<tid>.idx/.ext`）+ O(1) 活跃 Tracer 交换。
- **Layer 2C**：TTD 块级加速录制/重放 + 按需比特级精准 `trace_slice`（单线程与每线程，贯穿 Rust / QuickJS `tt.traceSlice` / CLI `tape slice` / MCP `tt_trace_slice`）。
- 支持可选 NEON/SIMD（`Q0..Q31`）与 `NZCV` 扩展追踪（关闭时零开销）、离线 16,384 槽 `DecodedInsnCache` 以及向后兼容 `.rtrace` v2 多线程归档（`runidbg-cli threads` / `--tid` / `pack` / `unpack`）。

### 5. [x] 架构模块化、MCP 46 工具与代码库精简

- 移除内嵌浏览器 UI 与旧桌面 GUI/FFI 层，聚焦纯核心仿真、CLI、QuickJS、RPC 与 46 工具 MCP 闭环。
- 拆分模块化目录：`src/tracer/{engine,reader,decompile}/`、`src/loader/trampoline/`、`src/timetravel/`、`src/script/bridge/`。
- 修复 Linux `libatomic` / Dynarmic `lib64` 链接问题；保留端到端测试套件（默认快速测试 `cargo test`，重型真实 `.so` 基准 `cargo test -- --ignored`）。
