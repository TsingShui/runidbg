# ARM64 混淆 Trace 离线与混合分析方法论（基于 `runidbg`）

> 适用对象：经过 OLLVM / MBA / 字符串加密 / 不透明谓词 / 自定义字节码 VM / 动态注册 JNI 保护的 Android ARM64 Native SO（`.rtrace` / `.idx+.ext` / `.rtape`）。
> 核心原则：**绝不从 `#0` 开始顺读汇编，始终用「漏斗法 + 目标驱动切片 + 高层抽象」降维分析。**

---

## 一、总纲：四层漏斗分析模型

面对动辄数十万至数百万条指令的 trace，按从粗到细的顺序收敛，每一层过滤掉 90% 的噪音：

```mermaid
flowchart TD
    L1["1. 宏观测绘 (Triage)<br/>规模分级 / PLT+JNI 外部边界 / 动态字符串扫描"] --> L2["2. 去噪识坑 (Denoise)<br/>识别 PLT / 不透明谓词 / MBA / 字符串解密 / 扫描器证伪"]
    L2 --> L3["3. 定向切片与高层抽象 (Slice & Lift)<br/>前向/后向污点 · 有界反编译 v2 · VM 分发器/操作码抽象 · 双跑 Diff-Taint"]
    L3 --> L4["4. 跨段关联、时间旅行与闭环验证 (Verify)<br/>跨段反查全局槽 / .rtape 反向调试 / 补环境重跑 / SMT2 形式化证明"]
```

---

## 二、第一层：宏观测绘（先建地图，再挑切入点）

在打开任何一条汇编之前，先把整组 trace 按**功能、复杂度、完整性**分类。

### 1. 批量扫锚点（外部边界 + 动态明文）
Native 代码再怎么混淆，干实事就必须穿过**外部边界**（libc / syscall / JNI / 系统属性 / 文件路径），且加密字符串在使用前必然在内存落地为明文。
- **`funcs --elf <so>`**：识别内部热点、调用频次与外部 JNI/HLE。
- **`strings --min-len 4`**：直接从 `.ext` 访存流捞出运行期解密后的路径、属性键、JNI 签名与输出串。
- **PLT 符号映射**：把 `objdump -d -j .plt <so>` 的 `.plt` 偏移与 `funcs` 交叉匹配，一眼看清每个 trace 实际调用了哪些 `fopen` / `getauxval` / `getifaddrs` / `eglGetDisplay` / `dl_iterate_phdr` / `popen`（可直接运行配套脚本 `~/.gemini/config/skills/rtrace-analysis/scripts/triage_traces.py`）。

### 2. 切入点优先级
1. **先看最短且有明确返回值的 trace**（几百到几千条指令）：最快摸清该样本的混淆风格。
2. **再看崩溃点或短路径 trace**：信息密度最高，直接暴露仿真缺口。
3. **最后拆十万级大 trace 与 VM/密码学核心**：此时已熟悉全部噪音模板。

---

## 三、第二层：去噪识坑（先祛魅，避免浪费时间）

1. **PLT 跳板 vs OLLVM 分发器**：ARM64 `.plt` 固定 4 条指令（`span=0x10B`：`adrp/ldr/add/br`）。先对照 `objdump -d -j .plt`，别把高频调用的导入桩当混淆分发器。
2. **运行期不透明谓词（Dynamic Opaque Predicates）**：高频调用 `lrand48()` / `rand()` 后立刻接一串 `orr/add/mvn/and` 恒等算术、但不流入业务输出——这是用来阻止 IDA/Ghidra 静态常量折叠的噪音，不是业务随机源，直接忽略。
3. **MBA 算术膨胀**：成片无分支的 `bic/orn/mvn/neg/eor/add ..., lsl #1` **绝不人肉计算**，直接交 `decompile --fold-rodata` 折叠。
4. **初始化期字符串解密函数群**：`JNI_OnLoad` 中上百个只调 1 次、往 `.bss` 写明文的函数，直接用 `strings --only-writes` 或 `mem --at <seq>` 读结果，跳过解密循环体。
5. **自动扫描器防误判铁律**：`crypto-scan` 等自动标注（如 `AES (S-Box)`）只是**线索**，10 秒内必须用 `dump` + `mem --at` 抽查指令和输出内存做证伪（区分高熵密文 vs 明文字符串 / JNI 封装）。
6. **64 位精度陷阱**：QuickJS `ctx.reg()` 返回 JS `Number`（超过 `2^53 - 1` 会丢低位精度，如 `0xcbf29ce484222325` 被打印成 `...2000`）。脚本中务必用 **`ctx.reg64()` / `emu.regs.get64()`（无损 `BigInt`）**。

---

## 四、第三层：七大实战打法与 `runidbg` 高级能力

### 1. 双向污点分析（前向污点 vs 后向污点）+ 有界反编译 v2
根据你手头**已知的是输入还是输出**决定方向，必要时两者交替收敛：

- **前向污点（Forward Taint）——“追数据去向 / 找消费点”**：
  当你已知**输入源**（函数参数、明文、密钥、设备指纹、特定结构体字段），想查它在几十万条指令里流向了哪些运算、分支判断或输出缓冲区：
  ```bash
  runidbg-cli taint run.rtrace --mode forward --addr 0x50001000 --len 16 --at 1000 --limit 100
  runidbg-cli taint run.rtrace --mode forward --reg x0 --at 5552 --limit 100
  ```
  找到被污染的输出汇点（sink）后，再从汇点反手做后向切片和反编译。

- **后向污点（Backward Taint）+ 有界 Decompile v2——“追数据来源 / 还原算法”**：
  当你已知**输出汇点**（返回值 `x0`、密文缓冲区、签名字段），逆向还原其计算公式：
  ```bash
  # 用 --from-seq / --stop-at-pc / --stop-mem 锁定单轮/单函数边界，避免 DAG 爆炸
  runidbg-cli taint run.rtrace --mode backward --addr 0x50006470 --len 16 --at 1922597 \
    --from-seq 1820000 --stop-at-pc 0x40001200 --stop-mem 0x50001000:32

  # Decompile v2：支持 1..64B 多输出联合 CSE、LOAD_LE 折叠、NEON 128-bit & ARMv8-CE 硬件 AES、
  # MBA 化简、UMULH/SMULH 魔数除法还原、.rodata 常量折叠、以及 QF_BV/QF_UFBV SMT-LIB2 导出
  runidbg-cli decompile run.rtrace --addr 0x50006470 --len 16 --at 1922597 \
    --from-seq 1820000 --fold-rodata --fn round_fn --smt2 --out round_fn.c
  ```
  > 若切片折叠为算法初始常量（如 FNV-1a `0xcbf29ce484222325`），说明主循环跑了 0 次，立刻转看前半段 `funcs`/字符串排查为何仿真输入为空。

### 2. 自定义字节码 VM / VMP：分发器与操作码高层抽象
面对 VMP 或自研解释器，直接看底层 ARM64 指令会被 95% 的取指/分发/虚寄存器读写噪音淹没。正确思路是**把底层机器流提升（lift）为“虚拟操作码 + 虚拟寄存器变化”的高层指令流**：

1. **离线自动发现分发器与 Handler**（先用 `stats` / `calltree` 圈出 VM 热区 `--seq-range`）：
   ```bash
   runidbg-cli vm run.rtrace --seq-range 1821500..1824500 --min-handlers 8 --min-dispatches 20
   ```
2. **绑定虚拟寄存器堆、字节码 PC 与指令字位域布局**（`--layout op_lsb:w,f0_lsb[:w],...`）：
   ```bash
   runidbg-cli vm run.rtrace \
     --seq-range 1821500..1824500 \
     --dispatcher 0x40012340 \
     --bc-reg x23 \               # 若 [x23] 存字节码指针则加 --bc-deref
     --base-reg x25 --reg-count 32 --reg-size 8 \
     --layout 6:6,12,17,22,27 --limit 200
   ```
3. **在线实时监听 `emu.vm.watchRegfile`**：当虚拟寄存器堆位于栈帧且随嵌套调用搬家时，在线 watcher 能**自动追踪 `baseReg` 栈帧搬家**、按步打印 `op / fields / R[i]: old->new` 并输出按 `op` 聚合的消费步长直方图（`watcher.stats()`）。
4. **单 Handler 语义还原 & 动态污点直接穿透 VMP**：
   - 先看 **VM-Exit（外部逃逸点）**：VM 调 `libc`/JNI/syscall 时必须把参数搬回 ARM64 `X0..X7`，先从 `funcs`/`hleEvents` 画出高层行为骨架。
   - 对陌生操作码 `op=K`，截取单次窗口 `[dispatch_i .. dispatch_{i+1}]` 跑 `decompile --from-seq ... --at ... --fold-rodata` 逐个还原核心 15–40 个 opcode。
   - 面对超复杂/双层 VM，可直接框住整个 VM 计算区间 `[vm_enter .. vm_exit]` 对输出虚寄存器或输出内存跑 `decompile --fold-rodata`，动态字节级污点会**自动剥离分发器、取指与虚寄存器搬运，直接提纯出真实算术表达式**。

### 3. 双跑差分、1-bit 雪崩定位、单轮框选与真机双轨 `diff`
- **双跑差分 + 污点联动**：务必开启 `--freeze-layout`（`freezeLayout: true, realClock: false`），仅改 1 个输入抓两份 trace：
  ```bash
  runidbg-cli diff run_a.rtrace run_b.rtrace --limit 50
  runidbg-cli diff run_a.rtrace run_b.rtrace --target-addr 0x50006850 --len 32 --limit 50
  ```
- **1-bit 雪崩测试 + 单轮框选反编译（专克魔改算法）**：输入改 1 bit 后 `diff`，差异从局部几字节突变为 16B/32B 全变的精确 `seq` 即密码学第 1 轮入口；用 `search --addr <state> --only-writes` 数轮数（10/12/14≈AES，16/32≈SM4/TEA/ChaCha，64/80≈SHA）；再框住 **1 轮** 跑 `decompile --fold-rodata --smt2`，秒认 Feistel/ARX/SPN 骨架、抄出魔改常量并用 Z3 证明比特级等价。
- **真机 vs 仿真双轨 `diff`（专治“没崩但结果对不上”）**：真机用 `runidbg-zygisk` 抓 `device.rtrace`，本地跑 `local.rtrace`，执行 `diff device.rtrace local.rtrace`，第一条分叉 `seq` 100% 指向首个未对齐的环境项或暗桩检测。

### 4. 缓冲接力法、`.text` 自校验扫描、在线 DFA 与 CFF/BCF 动静清理
- **缓冲接力法（Buffer-Handoff）**：拆解 `采集 → 序列化 → 压缩 → 加密 → 校验 → Base64` 多阶段流水线时，先用 `tr.hleEvents()` 扫 `malloc`/`memcpy`/`memmove` 的长度突变（如 `1200B → 380B [压缩] → 384B [AES] → 512B [Base64]`），在每个交界 `seq` 用 `mem --at` 直接 dump 明文、Key 和 IV，绕过扩散墙。
- **`.text` 数据读扫描（揪出反 Hook / 代码 CRC 自校验）**：正常执行代码只取指不产生对可执行段的 data `MEM_READ`，用 `tr.findMem(modBase, { kind: "r", len: textSize })` 瞬间定位所有代码段哈希/CRC 自校验例程。
- **在线 DFA 故障注入（降维打击白盒 AES/SM4）**：在 `runidbg` 中用 `emu.hook.mem` / `emu.hook.code` 于倒数第 2 轮（如 AES 第 9 轮 `MixColumns` 前）往 16B state 注入 1 字节翻转，收集 2–4 组错误密文对即可套 DFA 数学公式毫秒还原密钥，无需逆向白盒查表结构。
- **OLLVM CFF/BCF 动静联动**：`stats --top 20` 找 CFF 主分发器；`export-ida` / `export-bn` 把实际执行块导回静态工具染色过滤 70–80% 虚假块（BCF）；反向 `taint` 默认不追比较标志，天然剥离扁平化状态变量。

### 5. 崩溃现场排障 + 跨 Trace 反查全局句柄
1. `dump` 末尾 40 条指令锁定崩溃指令与空/野指针寄存器。
2. `funcs` + 局部 `dump` 找到崩溃前最后一个 JNI/HLE 调用及其读取的 `.bss` 全局槽位。
3. 回到初始化 trace（如 `p00_init_JNI_OnLoad.rtrace`）用 `search --addr <slot> --len 8 --only-writes` 找到写入 `seq`，再 `mem --at <seq>` 还原出精确的 Java 类名、字段/方法名与签名。

### 6. 大 Trace 降维 & 间接 GOT 调用（`-fno-plt`）
- **十万级大 Trace**：`strings` 定性 → `search --ascii/--val` 看周期性命中步长与汇总容器 → 只精读 1 轮迭代。
- **绕过 `.plt` 的 `blr x8` / 内联 `svc #0`**：当 `PLT=[]` 但仍有系统字符串时，直接过滤 `dump | grep -E "blr |svc "`，对照 `objdump -R` 还原 GOT 目标符号。

### 7. `.rtape` v3 时间旅行、按需 `trace_slice`、多线程 Trace 与在线精准观测
- **跨后端 `.rtape` v3 接力 + 块级录制/重放 + 按需 `trace_slice`**：初始化极慢时，先用 `dynarmic` / `hypervisor` 快进并 `saveTape("init.rtape", "after_init")`（扁平 `.rtape` v3 完整保留多线程 `ThreadManager` 状态与同步原语），再切回 `unicorn` 以 `UC_HOOK_BLOCK` 块级加速录制时间旅行磁带；随后可用 `tt.seekBookmark` / `tt.findPrevWrite` 编程回溯、用 `runidbg-cli tape slice sign_tt.rtape --start <s> --end <e> --level full --simd --out slice.rtrace`（或 JS `tt.traceSlice` / MCP `tt_trace_slice`）只对目标热点窗口按需提取比特级精准 Trace 切片，或用 `runidbg-cli debug --tape sign_tt.rtape` 挂 GDB RSP（支持 `rs` / `rc` / `watch` / `rwatch` / `awatch` / `monitor seek`）。
- **每线程独立 Trace 与 `.rtrace` v2 归档**：针对多线程 `.so`，开启 `perThread: true`（`ThreadTracePool` + `SharedCodeCache`）为每个线程独立写出 `tid_<tid>.idx/.ext` 与 `threads.json`，打包为单文件 `.rtrace` v2 后直接用 `runidbg-cli threads` 列出线程并在任意离线命令传 `--tid <tid>`（`diff` 传 `--tid-a`/`--tid-b`）单独分析；需要分析 NEON/AES 向量或条件分支时开启 `traceSimd: true`（`--simd`）记录 `Q0..Q31` 与 `NZCV` 增量（关闭时零开销）。
- **Rust 侧零开销过滤 & 窗口化录制**：
  - `emu.hook.mem(range, { write: true, value, size, pcRange, bigInt: true }, cb)` 在 Rust 侧过滤，命中才进 JS；
  - `emu.trace.start({ paused: true })` 配合 `emu.hook.attach` 内重入 `emu.trace.resume()/pause()`，只录目标函数窗口；
  - `good64` 现场汇编热修补（`emu.mem.patchAsm` / `nop` / `inlineJump`）跳过反调试或强制分支；
  - `emu.diag.enable()` + `emu.diag.generatePatchJs()` 自动生成缺环境补丁脚手架。
- **真机进程内混合 Trace（`runidbg-zygisk`）**：遇到强依赖真机 Binder / TEE / Keystore / EGL / 深层 ART 回调、离线补环境成本过高的样本，直接用 `runidbg-zygisk` 在真机上通过 Unicorn 零拷贝运行目标 `.so` 并对系统调用/JNI 透传真机执行，流式导出 `.rtrace` 后无缝衔接上述全部离线分析流程。
- **编程化全知查询与动静联动**：QuickJS `Trace.open(path, { tid })`（`findWrites`/`findMem`/`hleEvents`/`reconstructMem`/`simdDeltas`/`nzcvDelta`/`taintForward`/`taintBackward`/`taintToC`/`vmAnalyze`）、`export-ida` / `export-bn` 覆盖率脚本、`runidbg-cli mcp`（46 个 AI 逆向工具）。

---

## 五、日常命令速查表（Cheat Sheet）

```bash
CLI=/path/to/runidbg-cli
T=/path/to/target.rtrace
E=/path/to/target.so

# 1. 宏观测绘 & 多线程枚举（离线命令均可加 --tid <tid> 选择线程）
$CLI threads  $T --json
$CLI funcs    $T --elf $E --top 30
$CLI strings  $T --min-len 4 --limit 50
$CLI calltree $T --elf $E --max-depth 4 --min-insns 1000

# 2. 精准检索
$CLI search   $T --elf $E --ascii "keyword" --limit 20
$CLI search   $T --elf $E --val 0x12345678 --limit 20
$CLI search   $T --elf $E --addr 0x401b8df8 --len 8 --only-writes

# 3. 双向污点 & 有界反编译 v2
$CLI taint     $T --mode forward  --addr 0x50001000 --len 16 --at <seq> --limit 80
$CLI taint     $T --mode backward --addr 0x50006470 --len 16 --at <seq> --from-seq <s0> --stop-at-pc <pc>
$CLI decompile $T --addr 0x50006470 --len 16 --at <seq> --from-seq <s0> --fold-rodata --smt2 --out slice.c

# 4. VM 抽象提升
$CLI vm $T --seq-range <s0>..<s1> --dispatcher <pc> --bc-reg x23 --base-reg x25 --reg-count 32 --reg-size 8 --layout 6:6,12,17,22,27

# 5. 双跑差分 & 污点联动
$CLI diff run_a.rtrace run_b.rtrace --target-addr 0x50006850 --len 32 --limit 50

# 6. 局部精读 / 内存快照 / TTD 按需切片 / GDB 时间旅行
$CLI dump       $T --elf $E --skip <seq-15> --limit 40
$CLI mem        $T --addr <hex> --len 64 --at <seq> --hexdump
$CLI tape slice sign_tt.rtape --start 1000 --end 5000 --level full --simd --out slice.rtrace
$CLI debug      --tape sign_tt.rtape --listen 127.0.0.1:1234
```
