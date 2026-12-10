# runidbg 组件与工具完整使用指南

本文档涵盖 `runidbg` 全部 CLI 子命令、多执行后端（含 KVM / Hypervisor Watchdog 抢占）、协作式多线程与 POSIX 同步原语、QuickJS 脚本 API、`good64` 零依赖 ARM64 汇编器与重定位器、设备画像（`DeviceProfile`）、多层优化零拷贝 Trace（Layer 1 / Layer 2A `UC_HOOK_BLOCK` / Layer 2B `ThreadTracePool` / 可选 SIMD+NZCV / `.rtrace` v2 多线程归档 / 离线 `DecodedInsnCache`）、多模块基址自动映射、离线字符串扫描（`strings`）与函数识别（`funcs`）、HLE 统一流、离线污点切片、切片反编译伪 C、全知查询、内存重建、双跑 Diff 污点联动、VM 专项分析、扁平 `.rtape` v3 时间旅行与按需 `trace_slice`（Layer 2C）、异步多核 RPC 服务、MCP 46 工具、GDB RSP 远程调试、`runidbg-zygisk` 真机混合 Trace 以及 Rust 库接口。

---

## 1. 命令行工具 `runidbg-cli`

全局日志选项需置于子命令之前：
```bash
runidbg-cli [--log-level <trace|debug|info|warn|error>] [--log-format <compact|json>] <subcommand> ...
```

> 说明：全部离线分析子命令均支持直接读取单文件压缩 `.rtrace`（v1 单线程 / v2 多线程）归档与多线程 Trace 目录，通过 `--tid <tid>`（`diff` 为 `--tid-a` / `--tid-b`）选择指定线程，无需手动解包。

| 子命令 | 用途 | 常用示例 |
| --- | --- | --- |
| `run` | 运行 QuickJS 仿真脚本（支持 `--freeze-layout` 隔离宿主分配） | `runidbg-cli run --freeze-layout probe.js -- "arg1"` |
| `serve` | 启动异步 HTTP / JSON-RPC 2.0 服务 | `runidbg-cli serve script.js --listen 0.0.0.0:8080 --workers auto --max-queue 2048 --timeout-ms 15000 --max-insns 5000000 --allow-reload` |
| `mcp` | 启动 MCP 服务端（stdio / Streamable HTTP，**46 个工具**） | `runidbg-cli mcp --cwd .` 或 `runidbg-cli mcp --http 127.0.0.1:8090 --cwd .` |
| `debug` | 启动 ARM64 GDB RSP 远程调试服务端（支持 `.so` 或 `--tape` 时间旅行反向调试） | `runidbg-cli debug --tape sign_tt.rtape --listen 127.0.0.1:1234` |
| `tape info` | 查看 `.rtape` v3 磁带检查点、时间轴事件与压缩统计 | `runidbg-cli tape info ./sign_tt.rtape` |
| `tape slice` | 从二期 `.rtape` 时间轴按需提取比特级精准 Trace 切片（支持 `--start`/`--end`、`--level`、`--simd`、`--per-thread`、`--range`、`--out <dir\|file.rtrace>`、`--json`） | `runidbg-cli tape slice ./sign_tt.rtape --start 1000 --end 5000 --level full --simd --out slice.rtrace` |
| `threads` | 列出多线程 Trace 目录（`threads.json`）、`.rtrace` v2/v1 归档或裸 `.idx` 中的全部可用线程 TID（支持 `--json`） | `runidbg-cli threads ./trace_v2.rtrace --json` |
| `asm` | 使用内置 `good64` 零依赖汇编器将 ARM64 汇编编译为机器码并反汇编校验 | `runidbg-cli asm "paciasp; ubfx x0, x1, #4, #8; ret" --pc 0x40001000` |
| `init-types` | 导出 TypeScript 类型声明 `runidbg.d.ts` | `runidbg-cli init-types examples/scripts` |
| `dump` | 离线反汇编 Trace（自动读取 `.rtrace`/`.modules` 多模块基址表显示 `libxxx.so+0xoffset`，支持 `--tid`、`--opcode`、`--seq-range`、`--elf` 与内联 `SVC #0` 解码） | `runidbg-cli dump trace.rtrace --tid 1000 --opcode --seq-range 0..50` |
| `regs` | 重建任意 `--at <seq>` 时刻的完整执行前 `X0..X30` / `SP` / `PC` 寄存器快照（支持 `--tid` / `--elf` / `--json`） | `runidbg-cli regs trace.rtrace --at 1024 --json` |
| `strings` | 离线字符串扫描（流式扫描 `.ext` 访存写/读与被覆盖瞬态字符串，支持 `--tid`、`--final-only`、`--dedup-addr`、`--utf16`、`--min-len`、`--filter`、`--seq-range`、`--sort`、`--limit`、`--json`） | `runidbg-cli strings trace.rtrace --min-len 4 --final-only --utf16 --filter "http"` |
| `funcs` | 离线函数识别与画像（BL/BLR/BLRAA/函数序言识别、`--elf <lib.so[@base]>` ELF 符号解析、JNI 1.6 vtable 与 HLE 自动归类、密码学标签联动与入参/返回值采样，支持 `--tid`） | `runidbg-cli funcs trace.rtrace --elf ./libtarget.so --limit 30` |
| `search` / `find` | 离线检索寄存器值 / 访存地址 / PC / ASCII / 字节序列（支持 `--tid` / `--seq-range` / `--only-writes` / `--only-reads` / `--no-hle`） | `runidbg-cli find trace.rtrace --addr 0x50006470 --len 8 --seq-range 1000..50000 --only-writes` |
| `mem` | 离线重建任意 `--at <seq>` 时刻内存区间快照（支持 `--tid` / `--hexdump` / `--hex` / `--out file.bin`） | `runidbg-cli mem trace.rtrace --addr 0x50006170 --len 576 --at 1820000` |
| `taint` | 离线字节级前向污点传播与反向因果切片（跨 HLE `memcpy`/熵源标注，支持 `--tid` / `--from-seq` / `--stop-at-pc` / `--stop-mem` / `--json`） | `runidbg-cli taint trace.rtrace --mode backward --addr 0x50006470 --len 8 --from-seq 1922597` |
| `decompile` | `decompile` v2：动态污点切片 → 单路径符号提升（`1..=64`B 多输出联合反编译 + CSE、Known-Bits 传播、字节打包展开、`LOAD16/32/64_LE`、NEON 128-bit & ARMv8-CE 硬件 AES）→ 代数/MBA 化简 + `--fold-rodata` / `--elf` / `--verify-trace` → 自校验精简伪 C & `QF_BV`/`QF_UFBV` SMT-LIB2（支持 `--tid`） | `runidbg-cli decompile trace.rtrace --addr 0x50006470 --len 16 --from-seq 1922597 --fold-rodata --verify-trace ref.rtrace --fn round_fn --smt2` |
| `pack` | 将单个 `.idx`（+ 伴生 `.ext`）或多线程目录（`threads.json` + `tid_<tid>.idx/.ext`）裁剪尾部零填充并 Deflate 压缩为带双层 CRC32 的单文件 `.rtrace` v1/v2 归档（支持 `--base` / `--note` / `--level 0..9` / `--no-ext`） | `runidbg-cli pack ./mt_trace_dir --out trace_v2.rtrace` |
| `unpack` | 查看 `.rtrace` v1/v2 归档头/线程 TOC/元信息（`--info`）或校验 CRC32 解包还原为 `.idx` / `.ext` 或多线程目录（支持 `--out-dir` / `--stem` / `--force`） | `runidbg-cli unpack trace_v2.rtrace --info` 或 `runidbg-cli unpack trace_v2.rtrace --out-dir ./out` |
| `diff` | 双跑 Trace 差分（首次控制流/数据流分歧，或加 `--target-addr` 自动对差异字节段做反向污点联动溯源；支持 `--tid-a` / `--tid-b`） | `runidbg-cli diff a.rtrace b.rtrace --tid-a 1000 --tid-b 1000 --target-addr 0x50006850 --len 32` |
| `batch-diff` | 多样本跨 ASLR 协议字节差分（按函数入口 `--input` 或匹配 `RET` `--output` 对齐，自动分类 `CONST`/`MONO`/`ENUM`/`DYN`，支持 `--tid` / `--json`） | `runidbg-cli batch-diff ./traces/ --pc libtarget.so+0x100628 --buf x0:x1 --input --json` |
| `triage` | 批量目录分诊（汇总指令数、唯一 PC、内联 `SVC #0`、密码学与吸收 Hook 标签，支持 `--tid` / `--json`） | `runidbg-cli triage ./traces/ --top 20 --json` |
| `vm` | OLLVM / 自定义字节码 VM 专项分析（支持 `--tid`、`--merge-by-bcmem` 合并分布式分发器、自动推断 `--base-reg`/`--layout`、VM-Exit 汇总与 `--seq-range` / `--json`） | `runidbg-cli vm trace.rtrace --seq-range 1821500..1824500 --merge-by-bcmem --base-reg x25 --layout 6:6,12,17,22,27` |
| `stats` | 离线热点统计（唯一 PC、Top-N 热点指令与 `BL` 目标；支持 `--tid` / `--json`） | `runidbg-cli stats trace.rtrace --base 0x40000000 --top 20` |
| `calltree` | 离线时间轴调用树构建与热点函数耗时统计（支持 `--tid` / `--json`） | `runidbg-cli calltree trace.rtrace --base 0x40000000 --max-depth 5 --min-insns 1000` |
| `crypto-scan` | 离线密码学原语自动扫描（AES ARMv8-CE/S-Box / Simon-128 / TEA / RC4 / MD5 / SHA / SM3 / SM4 / ChaCha / CRC32 表）+ 算法窗口候选 I/O 地址提取（支持 `--tid` / `--json`） | `runidbg-cli crypto-scan trace.rtrace --base 0x40000000` |
| `export-ida` | 导出 IDA Pro 执行覆盖率高亮脚本（支持 `--tid`） | `runidbg-cli export-ida trace.rtrace --base 0x40000000 --out ida_cov.py` |
| `export-bn` | 导出 Binary Ninja 执行覆盖率高亮脚本（支持 `--tid`） | `runidbg-cli export-bn trace.rtrace --base 0x40000000 --out bn_cov.py` |

---

## 2. QuickJS 脚本引擎 API

完整 TypeScript 声明见 [src/script/runidbg.d.ts](../src/script/runidbg.d.ts)。

### 2.1 创建模拟器、多后端、堆布局冻结与设备画像（`DeviceProfile`）
```javascript
const emu = Emu.create({
  backend: "unicorn",               // "unicorn"(全功能) | "dynarmic" | "kvm"(Linux) | "hypervisor"/"hyper"(macOS)
  packageName: "com.example.app",
  searchPaths: ["./libs"],          // DT_NEEDED 依赖搜索路径
  hleAccel: true,                   // 默认 true，开启高频 libc/libm HLE 加速
  freezeLayout: true,               // 开启后 emu.mem.alloc() 隔离到 [host-scratch]，绝不漂移 guest malloc 堆地址！
  heapSize: 32 * 1024 * 1024,       // 默认 32 MB
  realClock: false,                 // true=宿主机实时时间；false=确定性虚拟时钟（默认）
  device: {                         // 可直接传预设名 "pixel5" | "pixel8pro" | "s24ultra" | "xiaomi14"
    preset: "pixel8pro",
    model: "23049RAD8C",
    brand: "Redmi",
    sdkInt: 35,
    androidRelease: "15",
  },
});

// 随时查看 guest 堆布局指纹与关键分配点，排查跨跑地址变化：
console.log(JSON.stringify(emu.heapLayout(50), null, 2));
```
应用 `device` 后自动同步 30+ 项 Android 系统属性、`/proc/cpuinfo`、`/proc/meminfo`、`/proc/version`、`/sys/devices/system/cpu/online|possible`、`uname` 与 JNI `android/os/Build.*` 静态字段。

> **PRNG 桩说明**：HLE `rand()`/`random()`/`srand()`/`srandom()` 使用确定性 `xorshift64*` 实现（非真 glibc TYPE_3 状态机），首次触发会在日志打印一次提醒；如需自定义序列可用 `emu.hook.importReplace("rand", ...)` 替换。

### 2.2 加载 `.so` / APK、快照与 `.rtape` 时间旅行
```javascript
// 加载独立 .so（自动递归加载 DT_NEEDED、执行重定位与 .init_array）
const mod = emu.load("./libs/libtarget.so");
const ver = emu.jniOnLoad(mod);

// 或一键内存加载 APK（自动解析包名、ABI、assets 与签名）
const apk = emu.loadApk("./app.apk");
const lib = apk.loadLib("libtarget.so");

// 设置单次调用硬超时与指令预算（0 表示不限）
emu.setLimits({ timeoutMs: 15000, maxInstructions: 5_000_000 });

// 进程内内存快照回滚
const snapId = emu.snapshot();
const r1 = mod.call("sign", ptr1, len1);
emu.restore(snapId);
const r2 = mod.call("sign", ptr2, len2);

// 持久化扁平 .rtape v3 磁带与跨后端接力（完整保留 ThreadManager 线程上下文与同步原语）
emu.saveTape("./init.rtape", "after_init");
const uc = Emu.loadTape("./init.rtape", { backend: "unicorn", checkpoint: "after_init" });
uc.record.start({ keyframeInterval: 100000, captureJni: true });
uc.module("libtarget.so").call("sign", ptr1, len1);
uc.record.bookmark("done");
uc.record.stop("./sign_tt.rtape");

// Layer 2C: 块级加速重放、反向观察点与按需比特级 traceSlice
const tt = Emu.openTimeTravel("./sign_tt.rtape");
tt.verifyDeterminism();
tt.seekBookmark("done");
const writer = tt.findPrevWrite(ptr1, 8);
const slice = tt.traceSlice({
  startInsn: 1000,
  endInsn: 5000,
  level: "full",
  traceSimd: true,
  perThread: false,
  outRtrace: "./slice.rtrace",
});
tt.close();

// 协作式多线程调度：驱动由 pthread_create 启动的后台/分离工作线程收尾
const slices = emu.runThreads(5000);
```

### 2.2.1 协作式多线程调度与 POSIX 同步原语

`AndroidEmulator` 内置常驻 `ThreadManager`（覆盖全 4 个执行后端），无需任何额外开关即可透明支持多线程 `.so`：
- **每线程隔离**：为每个 `pthread_create` 工作线程分配独立 1 MiB 栈（`0x7100_0000+`）、64 KiB TLS（`0x6010_0000+`）、独立 `errno`、独立逻辑 TID（主线程 `1000`，工作线程自 `0x1001` 递增）与独立 `pthread_key` 槽表（线程退出时按 POSIX `PTHREAD_DESTRUCTOR_ITERATIONS = 4` 自动调用非空析构器）。
- **协作式系统调用**：完整实现 `SYS_futex`（`FUTEX_WAIT` / `FUTEX_WAIT_BITSET` / `FUTEX_WAKE` / `FUTEX_WAKE_BITSET` / `FUTEX_REQUEUE` / `FUTEX_CMP_REQUEUE`，支持相对与绝对超时）、`SYS_sched_yield` 与 `SYS_nanosleep`。
- **完整 POSIX 同步 HLE**：覆盖 `pthread_mutexattr_*`（`NORMAL` / `RECURSIVE` / `ERRORCHECK`）、`pthread_mutex_*`、`pthread_condattr_*`、`pthread_cond_*`（含 `timedwait` / `timedwait_monotonic`）、`pthread_rwlock_*`、`sem_*`（含 `sem_timedwait`）、`pthread_barrier_*`、`pthread_once` 与 `pthread_key_*`。
- **扁平 `.rtape` v3 持久化**：保存与恢复 `.rtape` v3 磁带时完整序列化所有工作线程上下文、阻塞状态与同步原语状态，实现多线程跨后端接力与时间旅行。

### 2.3 JNI 桥接与 Hook
```javascript
emu.jni.hook("com/example/Env", {
  getToken(arg0) { return "mock-token"; },
});
emu.jni.onUnhandled((info) => {
  console.log(info.kind, info.className, info.name, info.sig, info.args);
  return 0;
});

// 常驻 RPC 建议包裹在 withLocalFrame 中自动回收本地引用与临时缓冲
const out = emu.jni.withLocalFrame(() => {
  const cls = emu.jni.findClass("com/example/Api");
  const sRef = emu.jni.newString("payload");
  const ret = emu.call(mod.base + 0x120be0, emu.jni.envPtr, cls, sRef);
  return emu.jni.getStringArray(ret);
});
```

### 2.4 Frida 风格 Native Hook、无损 64-bit 寄存器与 Rust 侧内存过滤
> **重要时序与精度说明**：
> - **`emu.hook.code` 在目标指令执行前触发**，回调里读到的寄存器是该指令执行前的状态；
> - **`ctx.reg("x8")` 返回 JS `number`**，超过 `2^53 - 1` 会丢低位精度。读取 64 位整数/哈希/指针请使用 **`ctx.reg64("x8")`** 或 **`emu.regs.get64("x8")`**（返回无损 `BigInt`）。

```javascript
// 1. 函数入口/返回 Hook（this 可在 onEnter 与 onLeave 间共享状态）
const h1 = emu.hook.attach(mod.base + 0x12340, {
  onEnter(ctx) {
    this.x8 = ctx.reg64("x8"); // 无损 64-bit BigInt
    console.log("x0=", ctx.reg64("x0").toString(16), "str=", ctx.mem.readCString(ctx.x1, 128));
  },
  onLeave(ctx) {
    console.log("retval=", ctx.reg64("x0").toString(16));
  },
});

// 2. 函数替换 / 导入表替换
const h2 = emu.hook.replace(mod.base + 0x56780, (ctx) => 0);
const h3 = emu.hook.importReplace("rand", () => 0x1234);

// 3. 区间写/读监视（emu.hook.watch）与 Rust 侧零开销过滤（emu.hook.mem）
//    当目标区间尚无已映射页时，会输出警告并设置 handle.unmapped === true
const wh = emu.hook.watch([buf, buf + 64], "w", (ctx, access, addr, size, val, val64) => {
  console.log(`pc=0x${ctx.pc.toString(16)} write addr=0x${addr.toString(16)} val64=0x${val64.toString(16)}`);
});

const mh = emu.hook.mem(
  [buf, buf + 64],
  { write: true, value: 0xdeadbeefn, size: 4, pcRange: [mod.base, mod.base + mod.size], bigInt: true },
  (ctx, access, addr, size, val, val64) => { /* 仅在 Rust 侧条件全命中时进入 JS */ }
);
if (mh.unmapped) console.warn("目标区间尚未映射！");

// 4. 原生内存特征扫描与热修补（自动刷新 Unicorn TB 缓存）
const hits = emu.mem.scan(mod.base, mod.size, "FD 7B ?? A9");
emu.mem.nop(mod.base + 0x9000, 2);
emu.mem.ret(mod.base + 0x9100, 1);
```

### 2.5 VM 专项辅助（在线 `emu.vm` + 离线 `Trace.open().vmAnalyze`）
```javascript
// 在线实时监听自定义字节码 VM 寄存器堆（自动追踪 baseReg 栈帧搬家 + 解码字节码指令字 + 统计步长）
const watcher = emu.vm.watchRegfile({
  baseReg: "x25",
  count: 32,
  size: 8,
  dispatcherPc: mod.base + 0x12340,
  bcReg: "x23",      // 若 [x23] 内存里存着字节码指针，加 bcDeref: true
  wordSize: 4,
  layout: { op: [6, 6], fields: [12, 17, 22, 27] },
});
emu.call(mod.base + 0x10000, ...);
console.log(watcher.format(100)); // step#0001 bc=0x...(+8B) op=49 f=[1,5,0,7] | R[3]: 0x10->0x42
console.log(watcher.stats());     // 按 op 汇总频次与消费字节步长直方图
watcher.detach();

// 单独解码任意字节码指令字（支持 64-bit 无损 BigInt）：
const dec = emu.vm.decodeWord(0x38005c40, { op: [6, 6], fields: [12, 17, 22, 27] });
```

### 2.6 缺环境诊断（`EnvDiag`）与崩溃报告（`CrashReport`）
```javascript
emu.diag.enable();
console.log(JSON.stringify(emu.diag.report(), null, 2));
console.log(emu.diag.generatePatchJs());

const crash = emu.lastCrash();
if (crash) console.error(crash.formatted);
```

---

## 3. 高性能多层优化 Tracer、每线程追踪、SIMD/NZCV 与离线分析

| 级别 | 记录内容 | 实测吞吐 | 适用场景 |
| --- | --- | ---: | --- |
| `fast` | `UC_HOOK_BLOCK` 基本块批量录制 PC + 32-bit opcode（32B/条，无 `.ext`） | ~17 M insns/s+ | 覆盖率统计、IDA/BN 高亮、控制流路径对比 |
| `reg_delta` | 指令 + 变更寄存器增量（32B/条，无内存 `.ext`；可选开启 `traceSimd` 记录 `Q0..Q31` + `NZCV`） | ~5 M insns/s+ | 轻量算法逆向、寄存器值溯源 |
| `full` | `reg_delta` + `.ext`（访存 R/W + 可选 `SimdRegDelta`/`NzcvDelta` + HLE `memcpy`/`memmove`/`memset`/`bzero`/`malloc`/`calloc`/`realloc`/`free` + `rand`/`getrandom`/`gettimeofday`/`clock_gettime`/`time` 熵源与时钟源） | ~4.7 M insns/s+ | 离线污点与反向因果切片、切片反编译、全知值/地址查询、内存重建、VM 离线分析 |

### 3.1 Tracer 与 TTD 多层性能架构

- **Layer 1（指令级热路径优化）**：
  - 65,536 槽直接映射 ARM64 指令缓存（`InsnCacheEntry`），缓存每条指令的 32-bit opcode 与静态 sound GPR / NEON-SIMD / `NZCV` 写掩码；
  - 单目标指令走单次零分配 `uc_reg_read`，2–4 目标指令走栈上小批量 `uc_reg_read_batch`，仅外部跳板/未知指令回退全量 32-reg `uc_reg_read_batch`；
  - 将允许追踪区间经 `merge_allow_ranges_for_unicorn` 合并收窄后再注册 `UC_HOOK_CODE`，避免无关代码区触发钩子；
  - 访存追踪采用 `MEM_READ_AFTER | MEM_WRITE` 快路径直接获取读回值，省去额外 `uc_mem_read`。
- **Layer 2A（`TraceLevel::Fast` 块级加速）**：
  - 改用 `UC_HOOK_BLOCK` + 16,384 槽直接映射基本块缓存（`FastBlockEntry`）+ 524,288 槽连续 opcode Slab（2 MiB 上限）+ pending-block 提交/截断协议，单次基本块回调完成整块录制，异常/中途停止时精确截断至实际执行指令数。
- **Layer 2B（`ThreadTracePool` 每线程独立追踪）**：
  - 启用 `perThread: true` 时，每个线程维护独立 `BinaryTracer`（独立寄存器基线、`prev_regs`、`.idx`/`.ext` 缓冲）并共享池级 `SharedCodeCache`；
  - 支持 `InMemory`（纯内存）与 `Directory`（落盘目录：`threads.json` 清单 + `tid_<tid>.idx`/`.ext`）两种模式；
  - 协作式线程切换时通过 `std::mem::replace` 完成 O(1) 活跃 Tracer 交换，热路径零分支开销。
- **Layer 2C（TTD 块级录制/重放与按需 `trace_slice`）**：
  - 时间旅行录制器与重放器默认采用 `UC_HOOK_BLOCK` 块级快进，大幅降低长录制与长距离 `seek` 开销；
  - 无需全量开启昂贵的 `full` 追踪，录制完成后可在任意窗口 `[startInsn, endInsn)` 按需比特级精准提取 `trace_slice`（支持单线程与每线程、支持 `fast`/`reg_delta`/`full`、`traceSimd`、PC 区间过滤与直出 `.rtrace` v1/v2）。
- **可选 NEON/SIMD (`Q0..Q31`) & `NZCV` 追踪与离线解码缓存**：
  - 开启 `traceSimd: true`（或运行时 `emu.trace.setSimd(true)` / Rust `emu.set_trace_simd(true)`）后，变更的 128-bit `Q0..Q31` 与 `PSTATE.NZCV` 作为 `ExtKind::SimdRegDelta` / `ExtKind::NzcvDelta` 写入 `.ext`；关闭时零额外开销。
  - 离线 `TraceReader` / `analysis` 内置 16,384 槽直接映射 `DecodedInsnCache`（`(pc, opcode) -> bad64::Instruction`），显著加速 `dump` / `funcs` / `taint` / `vm` 热循环。
- **向后兼容 `.rtrace` v2 多线程归档**：
  - `TraceArchive::pack_thread_dir` / `Trace.packThreadDir` / `runidbg-cli pack <thread-dir>` 将多线程目录打包为带线程 TOC 的单文件 `.rtrace` v2 归档；全部离线命令、JS 与 MCP 均透明支持 v1 单线程与 v2 多线程 `.rtrace`（通过 `--tid` / `{ tid }` 选择线程）。

- 默认容量为 `262144` 条指令（`.ext` 双倍容量；每线程目录模式默认 1M 预映射上限并在 finalize 时精确截断）；容量耗尽时会在 `emu.trace.stop()` 打印截断警告并返回 `stats.truncated === true` 与 `droppedInsns`/`droppedExt`。录制时自动把已加载的多模块基址表写入伴生 `.modules` 或 `.rtrace` `meta["modules"]`，离线命令无需再手传 `--base` 即可自动渲染 `libxxx.so+0xoffset`。若 `full` 级 `.idx` 丢失伴生 `.ext`，所有离线 CLI / JS / MCP 命令均会给出显式告警。
- QuickJS 每线程录制与离线 `Trace.open()` API：
```javascript
// 开启每线程独立目录录制 + 可选 NEON/SIMD + NZCV 追踪
emu.trace.start({
  dir: "./mt_trace",
  level: "full",
  perThread: true,
  traceSimd: true,
});
emu.call(mod.base + 0x12340, ...);
emu.runThreads(5000);
const st = emu.trace.stop();
Trace.packThreadDir("./mt_trace", "./mt_trace.rtrace", { baseAddr: mod.base });

// 列出归档或目录中的全部线程并按 tid 打开
const threads = Trace.listThreads("./mt_trace.rtrace");
const tr = Trace.open("./mt_trace.rtrace", { tid: threads[0].tid }); // 同时支持 .rtrace v1/v2、多线程目录与 .idx
const simd0 = tr.simdDeltas(128);
const nzcv0 = tr.nzcvDelta(128);
const strs  = tr.scanStrings({ minLen: 4, utf16: true, limit: 200 });
const funcs = tr.identifyFunctions({ elfPaths: ["./libtarget.so"], limit: 30 });
const wHits = tr.findWrites(0xdeadbeefn, { width: 4 }); // 每条命中含无损 BigInt value64
const aHist = tr.findMem(0x50006470, { kind: "w", len: 8, minSeq: 1000, maxSeq: 50000, includeHle: false });
const hles  = tr.hleEvents(200);
const snap  = tr.reconstructMem(0x50006470, 16); // snap.bytes 为 Uint8Array，可省略第 3 参 atSeq
const bwd   = tr.taintBackward({ addr: 0x50006470, len: 8, fromIdx: 1000, stopAtPcs: [0x40001200] });
const cRep  = tr.taintToC({ addr: 0x50006470, len: 8, fromIdx: 1000, foldRodata: true, emitSmt2: true });
const fwd   = tr.taintForward({ addr: 0x50001000, len: 16 });
const vmRep = tr.vmAnalyze({ minIdx: 1821500, maxIdx: 1824500, baseReg: "x25", layout: { op: [6, 6], fields: [12, 17, 22, 27] } });
tr.close();

const diff      = Trace.diff("run_a.rtrace", "run_b.rtrace", 100);
const diffTaint = Trace.diffTaint("run_a.rtrace", "run_b.rtrace", 0x50006850, 32);
```

---

## 4. 异步多核 RPC 服务（`runidbg-cli serve`）

| 端点 | 方法 | 说明 |
| --- | --- | --- |
| `/health` | `GET` | 健康状态、Worker 数、队列占用、热重载版本、导出方法列表 |
| `/metrics` | `GET` | 运行指标（加 `?format=prom` 输出 Prometheus 文本格式） |
| `/exports` | `GET` | 列出 `rpc.exports` 全部导出方法 |
| `/call/<method>` | `POST` | 直接调用方法，Body 为 JSON 参数数组 `[arg0, arg1, ...]` |
| `/rpc` | `POST` | 标准 JSON-RPC 2.0（支持单条与 Batch 数组多核并行） |
| `/admin/reload` | `POST` | 先校验新脚本再原子滚动重建 Worker 池（需 `--allow-reload`） |
| `/eval` | `POST` | 动态执行 JS 表达式（需 `--allow-eval`） |

背压与熔断：队列满返回 `HTTP 503`；超出 `--timeout-ms` 或 `--max-insns` 触发硬中断并返回 `HTTP 504`。

---

## 5. MCP 服务端（46 个 AI 逆向工具）

支持 **stdio**（`runidbg-cli mcp --cwd .`）与 **Streamable HTTP**（`runidbg-cli mcp --http 127.0.0.1:8090 --cwd .`），共提供 **46 个工具**：

| 类别 | 工具名（合计 46） | 说明 |
| --- | --- | --- |
| 生命周期、执行、时钟与多线程（9） | `emu_create` / `emu_load` / `emu_jni_onload` / `emu_exports` / `emu_call` / `emu_eval_js` / `emu_set_time` / `emu_get_time` / `emu_run_threads` | 创建实例（支持 `backend`/`freezeLayout`/纳秒时钟）、加载 `.so`、查导出、调函数、执行 JS、纳秒级虚拟时钟控制，以及驱动协作式工作线程调度（`emu_run_threads`） |
| DEX 与 JNI（4） | `emu_load_dex` / `emu_dex_class_info` / `emu_jni_set_field` / `emu_jni_call_native` | 加载 DEX 元数据索引、查询类/字段/方法、读写 JNI 字段与直接调用原生方法 |
| 状态、汇编与反汇编（5） | `emu_regs` / `emu_mem_read` / `emu_mem_scan` / `emu_disasm` / `emu_asm` | 读寄存器、读/扫内存、`bad64` 反汇编、`good64` 现场汇编与内存 Patch |
| Trace / 多线程 / 字符串 / 函数 / 污点 / 伪 C / 内存 / Diff / VM / Hook（14） | `emu_trace_call` / `trace_threads` / `trace_inspect` / `trace_strings` / `trace_funcs` / `trace_calltree` / `trace_crypto_scan` / `trace_taint` / `trace_decompile` / `trace_mem` / `trace_query` / `trace_diff` / `trace_vm_analyze` / `emu_hook_capture` | 函数级 Trace（`emu_trace_call` 支持 `output`/`dir`/`perThread`/`traceSimd`）、列举多线程目录与 `.rtrace` v2 线程（`trace_threads`）、离线分析全系支持可选 `tid` 参数（`trace_diff` 支持 `tidA`/`tidB`）与 SIMD/NZCV 归属展示 |
| `.rtape` 磁带与时间旅行（12） | `emu_save_tape` / `emu_load_tape` / `emu_seek_tape` / `tape_info` / `tt_record_start` / `tt_record_stop` / `tt_open` / `tt_seek` / `tt_reverse_watch` / `tt_mem_read` / `tt_trace_slice` / `tt_close` | 跨后端 `.rtape` v3 接力、二期时间旅行录制、任意指令跳转、反向内存观察点，以及按需提取比特级 Trace 切片（`tt_trace_slice`，支持 `ttId`/`path`、`level`、`traceSimd`、`perThread`、`outDir`/`outRtrace`、`allowRanges`） |
| 诊断（2） | `emu_diag_missing` / `emu_last_crash` | 获取 `EnvDiag` 缺失环境报告与最新崩溃现场 |

客户端配置示例（Claude Desktop / Cursor / Codex stdio 模式）：

```json
{
  "mcpServers": {
    "runidbg": {
      "command": "/path/to/runidbg-cli",
      "args": ["mcp", "--cwd", "/path/to/workspace"]
    }
  }
}
```

---

## 6. GDB RSP 远程调试（含时间旅行反向调试）

```bash
# 普通 .so 调试
runidbg-cli debug samples/libstatic-webp.so WebPGetDecoderVersion --listen 127.0.0.1:1234

# .rtape 磁带时间旅行反向调试（支持 rs / rc / watch / rwatch / awatch / monitor seek / monitor rw）
runidbg-cli debug --tape ./sign_tt.rtape --listen 127.0.0.1:1234
```
支持标准 ARM64 GDB Remote Serial Protocol，可直接用 `gdb-multiarch` / `pwndbg` / IDA Pro / Binary Ninja 连接：`target remote 127.0.0.1:1234`。

---

## 7. Rust 库嵌入用法

```rust
use runidbg_arm64_emu_tracer::os::DeviceProfile;
use runidbg_arm64_emu_tracer::tracer::{
    TaintOptions, TaintSeed, TraceLevel, TraceReader, VmAnalysisOptions,
};
use runidbg_arm64_emu_tracer::AndroidEmulator;

let mut emu = AndroidEmulator::builder()
    .package_name("com.example.app")
    .device_profile(DeviceProfile::pixel_8_pro())
    .add_search_path("./libs")
    .with_memory_trace(200_000, TraceLevel::Full)
    .build()?;

let module = emu.load_library("./libs/libtarget.so")?;
emu.call_jni_onload(&module)?;
let ret = emu.call_symbol(&module, "target_func", &[0, 0])?;

// 离线污点切片与 VM 专项分析同样可直接从 Rust 调用：
let reader = TraceReader::open("trace.idx", Some(std::path::Path::new("trace.ext")))?;
let bwd = reader.taint_backward(&TaintSeed::Mem { addr: 0x5000_6470, len: 8 }, &TaintOptions::default());
let vm  = reader.analyze_vm(&VmAnalysisOptions::default());

// 每线程追踪、SIMD/NZCV 开关、协作式工作线程收尾与 .rtrace v2 打包：
// emu.set_trace_simd(true);
// emu.enable_per_thread_tracer(ThreadTraceMode::directory("./mt_trace"), TraceLevel::Full, TraceFilter::default())?;
// emu.run_threads(5_000)?;
// TraceArchive::pack_thread_dir(Path::new("./mt_trace"), Path::new("./mt_trace.rtrace"), &Default::default())?;
// TTD 按需精准切片：player.trace_slice_in_memory_with_options(...) / player.trace_slice_per_thread_to_dir(...)
```

---

## 8. 源码构建、Feature 开关、多后端选型与测试

### 8.1 原生构建依赖

因为默认 Feature 包含 `dynarmic`（ARM64 JIT 后端），从源码执行 `cargo build --release --bin runidbg-cli` 前请先安装对应平台的原生构建工具：

- **macOS (Apple Silicon)**：`brew install pkgconf cmake ninja`
  - 本机源码构建后若需启用 `hypervisor` 后端，须对产物进行 ad-hoc entitlement 签名（GitHub Release 产物已预签）：
    ```bash
    codesign --force --sign - --entitlements entitlements/hypervisor.plist target/release/runidbg-cli
    ```
- **Linux (`x86_64` / `aarch64`)**：`sudo apt-get install -y build-essential pkg-config cmake ninja-build clang libclang-dev`
- **Windows (`x86_64` MSVC)**：安装 Visual Studio C++ Build Tools、`cmake`、`ninja` 与 LLVM（设置 `LIBCLANG_PATH`）

### 8.2 Feature 开关

| Feature | 默认启用 | 说明 |
| --- | :---: | --- |
| `js` | ✅ | QuickJS 脚本引擎（`rquickjs`） |
| `rpc` | ✅ | 异步多核 HTTP / JSON-RPC 2.0 服务（`tokio`、`axum`、`async-channel`、`serde_json`） |
| `mcp` | ✅ | MCP stdio / Streamable HTTP 服务端（46 个 AI 逆向工具） |
| `apk` | ✅ | APK 一键解析与内存加载（`zip`） |
| `dynarmic` | ✅ | 跨平台 Dynarmic ARM64 JIT 加速后端（**仅仿真模式**，构建需 `cmake` + `ninja`） |
| `kvm` | ✅（Linux） | Linux ARM64 `/dev/kvm` 硬件虚拟化后端（**仅仿真模式**，仅在 Linux 编译；内置 `KvmWatchdog` 超时抢占） |
| `hypervisor` | ✅（macOS） | macOS Apple Silicon `Hypervisor.framework` 后端（**仅仿真模式**，仅在 macOS 编译；内置 `HvWatchdog` 超时抢占） |

- **纯 Unicorn 最小核心构建**（零 JS / HTTP / ZIP / Dynarmic 依赖，仍保留 Unicorn 仿真、DeviceProfile、ThreadManager、Tracer、EnvDiag 与 GDB Stub）：
  ```bash
  cargo build --no-default-features
  ```

### 8.3 多后端选型建议与 Watchdog 超时抢占

- **逆向分析 / 指令 Trace / GDB 调试 / 原生指令与内存 Hook** → 必须选择 **`unicorn`**（其余后端仅限仿真模式，调用上述接口会立即返回明确错误）。
- **高吞吐算法计算 / 批量离线签名 / 多核 RPC 生产服务** → 优先选择 **`dynarmic`**（无签名限制、支持单进程无限多 Worker 并发）或硬件虚拟化 **`hypervisor`**（macOS Apple Silicon，需 `com.apple.security.hypervisor` 签名，单进程限 1 VM）/ **`kvm`**（Linux ARM64 `/dev/kvm`，支持单进程多 VM）。
- **硬件后端 Watchdog 超时抢占**：Linux KVM（`KvmWatchdog`）与 macOS Hypervisor.framework（`HvWatchdog`）均内置独立 Watchdog 监控线程，在 `emu.setLimits({ timeoutMs })` 到期时主动抢占正在运行的 vCPU，防止 guest 死循环导致宿主机线程永久卡死。

### 8.4 运行测试

- **默认快速回归测试**（端到端功能与一致性套件）：
  ```bash
  cargo test
  cargo test -p runidbg-zygisk
  ```
- **重型真实 `.so` 性能基准测试**（如大规模 ZSTD / MMKV / 商业混淆 `.so` Trace 吞吐与 TTD 基准）：
  ```bash
  cargo test -- --ignored
  ```

---

## 9. 完整性能基准与 Java `unidbg` 对比

### 9.1 测试口径与 `unidbg` 实测数据

> Apple Silicon（10 核 ARM64 macOS），JDK 21（`unidbg 0.9.9`）vs `runidbg-cli --release`。样本为同一份 ~2 MB stripped Android ARM64 安全签名 `.so`（含 `libc++_shared.so`），两边 100% 产出完全一致的有效签名结果。

| 评测项 | Java `unidbg` | Rust `runidbg` | 提升 |
| --- | ---: | ---: | :---: |
| 环境初始化 + ELF 加载 | 1,666 ms | **40 ms** | **41.7×** |
| `JNI_OnLoad` | 72 ms | **37 ms** | **1.9×** |
| **总冷启动耗时** | 1,738 ms | **77 ms** | **22.6×** |
| 进程内单核热态调用（50 次均值） | 3.80 ms (263.4 QPS) | **1.30 ms (769.2 QPS)** | **2.92×** |
| HTTP RPC（1 worker，100/100 校验） | 254.7 QPS · 122.1 MB | **628.7 QPS · 21.7 MB** | **2.47× · 省 82% 内存** |
| HTTP RPC（`--workers auto=10`，200/200 校验） | 254.7 QPS · 122.1 MB | **1,141.0 QPS · 127.5 MB** | **4.48× · 10 实例 ≈ 1 JVM** |
| 全模块指令 Trace（`fast` mmap） | 0.149 M insns/s (1,851 ms) | **17.03 M insns/s (64 ms)** | **114×** |
| 全模块指令 Trace（`reg_delta`） | 0.149 M insns/s | **5.14 M insns/s (212 ms)** | **34.5×** |
| 全模块指令 Trace（`full` + 20.1 万内存/HLE） | 0.149 M insns/s | **4.68 M insns/s (233 ms)** | **31.4×** |

### 9.2 多执行后端加速比（同一 `runidbg-cli` · 100% 比特级一致输出）

> Apple Silicon M4（Unicorn / Dynarmic / Hypervisor.framework）与 Ubuntu 26.04 Linux 7.0 `aarch64`（M4 嵌套虚拟化 `/dev/kvm`）实测：

| 场景 | Unicorn | Dynarmic (JIT) | Hypervisor (macOS M4) | KVM (Linux ARM64 嵌套) | 峰值加速 |
| --- | ---: | ---: | ---: | ---: | :---: |
| **ZSTD 256KB lv6 × 20 轮**（重纯算 / NEON） | 24,964 ms | 245 ms (`102×`) | **52 ms (`480×`)** | 105 ms (`192×`) | **480×** |
| **ZSTD 26.4KB lv3 × 100 轮**（轻纯算 / 高频） | 493 ms | **10 ms (`49×`)** | 14 ms (`35×`) | 113 ms (`8.3×`) | **49×** |
| **TikTok `libmetasec_ov.so` 10× 签名**（重 HLE/JNI） | 398 ms | 76 ms (`5.2×`) | **37 ms (`10.8×`)** | 623 ms（裸机 ~30–40 ms） | **10.8×** |

### 9.3 与 Java `unidbg` 的客观对比

| 维度 | `runidbg` | Java `unidbg` |
| --- | --- | --- |
| **运行性能与内存** | 原生 Rust + 四执行引擎，冷启动快 **22.6×**、纯算最高 **480×**、单实例内存仅 **1/5.6** | JVM + JNI/JNA 跨边界开销，冷启动 ~1.7 s，单实例 ~122 MB |
| **Trace 与离线分析** | 零拷贝 mmap 双流（含 HLE 事件）、纯 Rust 字节级污点/因果切片、SIMD 扫描、Trace Diff、VM 助手、`.rtape` 时间旅行反向调试 | 热路径实时 Capstone 文本落盘（~0.15M/s），进阶分析需二次开发 |
| **脚本与工程化** | 零编译 QuickJS + `runidbg.d.ts`、常驻协作式多线程与完整 POSIX 同步原语、原生内置多核 RPC / `/metrics` / 46 工具 MCP / `EnvDiag` | 需维护 Maven/JDK 工程并编译运行，服务端池化与 AI 集成需自行封装 |
| **平台与架构** | **目前专注 Android ARM64（`aarch64`）**，暂不支持 ARM32 与 iOS | 支持 **Android ARM32 / ARM64 以及 iOS（Mach-O / ObjC）** |
| **社区成熟度** | 项目较新，已验证 Cronet / Conscrypt / MMKV / SQLite / WebP / Zstd / MSSDK，长尾系统库持续完善中 | 多年社区沉淀，公开案例、教程与边缘系统类桩极其丰富 |

---

## 10. 系统架构与源码目录

```mermaid
flowchart TB
    subgraph Entry["接入与协议层"]
        CLI["runidbg-cli · run / serve / mcp / debug / tape / threads / strings / funcs / pack / unpack / mem / taint / decompile / diff / batch-diff / triage / vm"]
        RPC["Async RPC (tokio + axum) · Batch / Metrics / Hot Reload"]
        MCP["MCP Server (stdio / HTTP) · 46 Tools"]
        GDB["GDB RSP Stub (Unicorn) · rs / rc / Reverse Watch"]
    end

    subgraph ScriptLayer["QuickJS 脚本与多核调度层"]
        Pool["MPMC Worker Pool (--workers auto)"]
        Session["JsSession + bootstrap.js + runidbg.d.ts"]
        Bridge["Native Bridge (bridge/) · JNI Hook / Native Hook / Trace / TTD"]
    end

    subgraph Facade["高层门面与分析引擎"]
        Emu["AndroidEmulator · 协作式多线程调度 · 超时/指令预算 · 统一 SVC 循环"]
        Snap[".rtape v3 Time-Travel · 块级录制/重放 · trace_slice · 跨后端接力"]
        Tracer["BinaryTracer (Layer 1/2A/2B) + ThreadTracePool + Taint + Decompile v2 + Diff + VM"]
        Diag["EnvDiag · 缺环境自动诊断"]
    end

    subgraph Runtime["Android ARM64 运行时底座"]
        Loader["DynamicLinker + APK + DexIndex"]
        HLE["TrampolineTable (loader/trampoline/ · 110+ HLE + POSIX Sync + Stock zlib 1.4)"]
        JNI["JniVm (JNI 1.6)"]
        OS["DeviceProfile + ThreadManager + VirtualFs (ns Clock / Dual RNG) + Net + Syscall (futex)"]
        Mem["MemoryManager (Coalescing Free-List) + mem_match (SIMD)"]
    end

    subgraph Backends["统一多执行后端层 (CpuBackend)"]
        UC["Unicorn 2.1 (全功能)"]
        DYN["Dynarmic JIT"]
        KVM["Linux ARM64 KVM (+Watchdog)"]
        HVF["macOS Hypervisor (+Watchdog)"]
    end

    CLI --> RPC & MCP & GDB & Session
    RPC --> Pool --> Session
    MCP --> Session
    Session --> Bridge --> Emu
    GDB --> Emu
    Emu --> Snap & Tracer & Diag & Loader & HLE & JNI & OS
    Loader & HLE & JNI & OS --> Mem
    Mem --> UC & DYN & KVM & HVF
    Tracer -. 仅 Unicorn .-> UC
    GDB -. 仅 Unicorn .-> UC
```

```text
src/
├── emulator.rs                 # AndroidEmulator 门面、协作式多线程调度与统一外部 SVC 陷阱循环
├── backend/                    # CpuBackend / Dynarmic / KVM (+KvmWatchdog) / Hypervisor (+HvWatchdog)
├── loader/
│   ├── elf.rs / linker.rs      # ELF64 自动修复、动态链接与重定位
│   ├── apk.rs / dex.rs         # APK 内存直载与轻量 DEX 元数据索引
│   ├── stock_zlib.rs           # 逐字节精确 stock C zlib 1.4 静态链接实现
│   └── trampoline/             # 模块化 HLE 跳板（builtin/dispatch/table/hle_libc/hle_sync/hle_sys/hle_dl_vfs/zlib）
├── os/                         # DeviceProfile、ThreadManager (task.rs)、SVC/futex (syscall.rs)、VFS、Socket/Net
├── jni/                        # JNI 1.6 环境、对象表、LocalFrame、va_list 与 Hook
├── memory.rs                   # VMA 虚拟内存与 Coalescing Free-List 堆分配器
├── mem_match.rs                # 零依赖 SIMD 通配符扫描器与 4KB 页块影子内存
├── good64/                     # 纯 Rust ARM64 汇编器与 BTI-safe 指令重定位器（Inline Hook 底座）
├── snapshot.rs / tape.rs       # 内存快照与扁平 .rtape v3 格式（完整持久化 ThreadManager & 4KB 脏页）
├── timetravel/                 # 模块化时间旅行引擎（event_bus / recorder / player / slice / jni_handlers / types）
├── tracer/
│   ├── engine/                 # Layer 1 写掩码缓存 + Layer 2A UC_HOOK_BLOCK Fast + hooks/sink_switch/tracer
│   ├── thread_pool.rs          # Layer 2B ThreadTracePool 每线程独立追踪 + 池级 SharedCodeCache
│   ├── archive.rs              # 单文件 .rtrace v1/v2（多线程）归档压缩与校验
│   ├── reader/                 # TraceReader + 16,384 槽 DecodedInsnCache / query / diff / batch_diff / crypto_export
│   ├── decompile/              # Decompile v2（bv_ir / lifter / codegen / driver / types）
│   └── record.rs / analysis.rs / taint.rs / vm.rs
├── debug/gdbstub.rs            # ARM64 GDB RSP 远程调试服务端
├── diag.rs / crash.rs          # EnvDiag 缺环境自动诊断与 Guest 崩溃现场反汇编报告
├── script/
│   ├── bridge/                 # 模块化 QuickJS 桥接（emu_core / hooks_mem_asm / jni_dex / vfs_device / trace_tape_tt / offline_analysis）
│   └── hooks.rs / jni_bridge.rs / rpc.rs / mcp.rs (46 Tools) / runidbg.d.ts
└── bin/runidbg-cli.rs          # 统一命令行入口
crates/runidbg-zygisk/          # Android Zygisk API v4 进程内 1:1 零拷贝混合 Trace 模块
├── src/config.rs               # 零依赖 RFC 8259 JSON 配置解析器与 Hook 规则匹配
├── src/mem_map.rs              # 1:1 零拷贝按需缺页路由、Scudo TBI 与 Shadow Pristine Page
├── src/trampoline.rs           # 纯 Rust ARM64 global_asm! Hook 跳板与原生逃逸调用桥
├── src/inline_hook.rs          # 基于 good64 的 BTI/PAC Inline Hook、回退重定位与 RELRO 指针替换
├── src/hybrid.rs               # 线程本地重入池、独立模拟栈/SCS、自动 IFUNC/dladdr HLE 与直出 .rtrace
├── src/android/                # SVC #0 透传 + Stealth /proc 过滤、ELF64 依赖闭包、GOT/JNI Hook、Zygisk v4 + Companion + Agent
└── module/                     # Magisk / KernelSU / APatch 模块元数据与 config.example.json
```

---

## 11. `runidbg-zygisk` 真机进程内混合 Trace（v0.5.1）

针对强环境校验（Binder / Keystore / TEE / 设备指纹 / 复杂 JNI 回调）难以离线补环境的 `.so`，`runidbg-zygisk` 提供 **Magisk / KernelSU / APatch Zygisk API v4** 进程内 1:1 零拷贝混合 Trace 模块（约 **1.3 MB** Zip，支持 Android 15 16KB 页对齐与 Scudo/MTE/PAC/BTI/ShadowCallStack）：

1. **构建或下载模块**：
   - 从 [GitHub Releases](https://github.com/TsingShui/runidbg/releases/latest) 下载 `runidbg-zygisk-<tag>.zip`，或本地安装 Android NDK + `rustup target add aarch64-linux-android` 后执行 `./scripts/build-zygisk.sh`；
2. **刷入并编辑配置**（`/data/adb/runidbg/config.json`，仅 Root Companion 可读）：
   ```json
   {
     "package_name": "com.example.target",
     "target_libs": ["libtarget.so"],
     "auto_include_app_deps": true,
     "extra_emulate_libs": [],
     "force_native_libs": [],
     "hooks": [
       "libtarget.so!JNI_OnLoad",
       "libtarget.so+0x120be0"
     ],
     "trace_level": "full",
     "max_insns": 500000,
     "skip_hits": 0,
     "max_hits": 4,
     "skip_reentrant": true,
     "max_reentry_depth": 8,
     "stealth": true,
     "start_paused": false,
     "control_file": "",
     "error_fallback": "native",
     "shadow_return": false,
     "output_dir": "/data/local/tmp/runidbg"
   }
   ```
   - `package_name` 为空时自动处于休眠状态；非目标应用、`app_zygote` 与 `system_server` 在 `preAppSpecialize` 即刻调用 `DLCLOSE_MODULE_LIBRARY` 卸载，零内存残留；
   - 目标 `.so` 及其同应用私有目录（含 Split APK）下的 `DT_NEEDED` 依赖在 Unicorn 2.1 `arch_aarch64` 中以 1:1 零拷贝方式执行并自动录制 `HleMalloc`/`HleMemcpy`/`HleMemset`/`HleFree`/`HleSource`（`trace_level: "full"` 时同步将 `memcpy`/`memmove`/`memset` 实际拷贝/填充字节按带 `caller_pc` 的内存写事件写入 `.ext`，单次上限 4 KiB，离线 `strings`/`mem`/`find`/`decompile` 可直接还原 `.rodata` 与原生源缓冲内容）；`libc++_shared.so` 等 C++ 运行时库会被自动排除在 `auto_include_app_deps` 之外以保持静态初始化语义完整；所有 `libc`/`libart`/`JNIEnv` 透明逃逸至真实 Android 运行时，`SVC #0` 直通真实内核（可选 `stealth: true` 过滤 `/proc/self/maps|smaps|status`）；
   - **实时开始/停止录制控制开关（v0.5.1）**：
     - 真机侧可设 `"start_paused": true` 让目标 App 启动时先处于待命态（全原生直通、不消耗 `max_hits`），操作到目标页面/触发时机前执行 `adb shell su -c "echo start > /data/adb/runidbg/control"` 立即开始录制，执行 `echo stop > /data/adb/runidbg/control` 随时停录，执行 `echo reset > /data/adb/runidbg/control` 重置 `max_hits` 计数器（保留已越过的 `skip_hits`）并开启新一轮录制；同样支持应用私有缓存 `<app_data_dir>/cache/runidbg/control` 或自定义 `control_file`（每 200ms 节流轮询，无锁热路径零开销；在 Android 15 USAP 降级模式下若通过 `su` 写入应用私有 `cache/runidbg/control`，需继承 `cache` 目录的属主与 SELinux MCS 上下文，例如 `UID=$(stat -c %u:%g /data/user/0/<pkg>/cache); CTX=$(ls -dZ /data/user/0/<pkg>/cache | awk '{print $1}'); mkdir -p /data/user/0/<pkg>/cache/runidbg && echo start > /data/user/0/<pkg>/cache/runidbg/control && chown -R "$UID" /data/user/0/<pkg>/cache/runidbg && chcon -R "$CTX" /data/user/0/<pkg>/cache/runidbg`）；
     - 桌面侧 Rust (`BinaryTracer::pause()/resume()`、`AndroidEmulator::set_tracer_with_active(..., false)`) 与 QuickJS (`emu.trace.start({ paused: true })`、`emu.trace.pause()` / `resume()` / `setActive(bool)` / `isActive()`) 采用无锁 `TraceSwitch`，支持在 `emu.hook.attach` / `hook.code` / `jni.hook` 回调内安全重入开关录制，且恢复录制时自动重置寄存器增量基线，避免暂停期间产生陈旧假 delta；
   - **重入与 C++ 静态初始化守卫保护（v0.5.1）**：`skip_reentrant`（默认 `true`）阻止同一线程在已激活 Hook 或 `__cxa_guard_acquire` 期间重入模拟执行；若模拟执行中途异常终止，引擎自动通过同 DSO 内存 ELF64 符号解析调用对应的 `__cxa_guard_abort` 回滚未释放的初始化守卫，杜绝 `__cxa_guard_acquire detected recursive initialization` 崩溃；还可配置 `skip_hits`（如 `1`）直接原生放行首次静态初始化调用，仅从第二次稳定调用开始模拟录制；
   - **JNI 异常安全回退、部分 Trace 抢救落盘与 `shadow_return` 模式（v0.5.1）**：缺页路由在权限不满足时自动刷新 `/proc/self/maps` `VMA_CACHE`（修复 Android 15 Scudo 将 `---p` 升级为 `rw-p` 时的陈旧缓存误拒）；若模拟仍在中途异常终止，引擎先回滚 C++ 守卫并立即将已录制的部分 `.rtrace`（标记 `status=ERROR`）落盘，同时向 Android `logcat` 输出 `pc`/`lr`/`sp`/`orig_x0`/`emu_x0`/`insns`/`escapes`/`svcs` 完整现场，绝不把未改写的入口 `X0`（`JNIEnv*`）冒充 `jobject` 返回给 ART（`error_fallback: "native"` 默认尾跳原生重跑，`"null"` 显式清零返回寄存器）；另可选开启 `"shadow_return": true`（仅录制 `.rtrace`，返回值始终走真实原生重跑，适合任意复杂 JNI 函数的无损安全采样）；
   - 命中超过 `max_hits` 后经 `good64` BTI-safe 重定位回退跳板零开销直通原函数；
   - 当 `exemptFd` 可用时通过 Root Companion 原子写入自动内嵌多模块基址表的 `.rtrace` 到 `output_dir`（默认 `/data/local/tmp/runidbg/`）；在 Android 15 USAP / 部分 Zygisk Next 实现下若 `exemptFd` 返回 `false`，将自动无损降级写入应用私有缓存 `<app_data_dir>/cache/runidbg/`（`0700`/`0600`）；
3. **拉取 `.rtrace` 并接入桌面离线分析**：
   ```bash
   adb pull /data/local/tmp/runidbg/ ./device_traces/
   runidbg-cli funcs     ./device_traces/<trace>.rtrace --elf ./libtarget.so
   runidbg-cli strings   ./device_traces/<trace>.rtrace --min-len 4
   runidbg-cli stats     ./device_traces/<trace>.rtrace
   runidbg-cli decompile ./device_traces/<trace>.rtrace --reg X0 --fold-rodata --smt2
   ```
