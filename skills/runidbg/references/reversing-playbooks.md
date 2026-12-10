# Battle-Tested ARM64 Reversing Playbooks (`runidbg v0.6.3`)

Concrete, proven recipes distilled from real stripped ARM64 obfuscated/VMP shared libraries.

---

## Playbook 1: Custom Bytecode VMP (Pierce First, Lift Second)

Never start by manually reversing dozens of static VM handlers. Follow this exact order:

1. **Frame the VM window**:
   ```bash
   runidbg-cli calltree run.rtrace --max-depth 5 --min-insns 200
   ```
   Locate the exact `start_seq..end_seq` of one VM call (or one loop iteration by counting writes to the output/state buffer via `search --addr <out> --only-writes`).
2. **Attempt direct taint piercing first (`decompile`)**:
   ```bash
   runidbg-cli decompile run.rtrace \
     --addr <out_addr> --len <N> --from-seq <start> --at <end> \
     --fold-rodata --verify-trace ref_run.rtrace
   ```
   - For deterministic byte/word transforms inside VMP (CRC32 masks, XOR key derivation, Speck/ARX rounds, table lookups), Known-Bits propagation + byte-packing expansion pierces straight through encrypted jump tables, alignment opaque predicates, and virtual register files, outputting verified C code (`verify=PASS (bit-exact)`).
   - **Round-based VMP ciphers** (e.g., 34-round Speck-128 or 72-round ARX): find the constant instruction spacing between consecutive writes to the 8B/16B state word (`search --addr <state> --only-writes`), then frame **only the final round** (`--from-seq prev_write+1 --at last_write+10`) to collapse 1,000+ VM instructions into a 1-line round equation.
3. **Lift VM architecture & VM-Exit calls when needed (`vm --merge-by-bcmem`)**:
   ```bash
   runidbg-cli vm run.rtrace --seq-range <start>..<end> --merge-by-bcmem --elf ./libtarget.so --limit 15
   ```
   - Automatically merges distributed `br Xn` dispatchers sharing a bytecode PC slot (`bc_mem`), infers the virtual register file `--base-reg` (e.g., `X19` or `X25`), suggests `--layout`, and prints **Section 4: VM-Exit External Native Call Summary** (often revealing native AES, CRC32, Simon-128, or **nested VMP-in-VMP** calls!).
   - Inspect one dispatch tail with `dump --seq-range` to check for two-level encrypted jump tables (e.g., `bits[5:0]` major class + `bits[11:6]` sub-opcode minus runtime key offset), then re-run `vm` with exact `--dispatcher`, `--base-reg`, and `--layout`.

---

## Playbook 2: Standard / Modified Crypto & Multi-Request Protocol Diffing

1. **Scan crypto windows & entry registers**:
   ```bash
   runidbg-cli crypto-scan run.rtrace --json
   runidbg-cli search run.rtrace --pc libtarget.so+0x1637bc --limit 5
   runidbg-cli regs run.rtrace --at <entry_seq>
   runidbg-cli mem run.rtrace --addr <buf> --len <N> --at <entry_seq> --hexdump
   ```
2. **Eliminate single-trace illusions with `batch-diff`**:
   In a single trace, a monotonic counter (`seq=2`) and a dynamic per-request XOR byte (`0x93`) look identical to hardcoded constants. Record ≥3 consecutive requests (or timestamps) and run:
   ```bash
   runidbg-cli batch-diff ./traces/ --pc libtarget.so+0xed0b4 --buf x0:x1 --input --len 90
   ```
   Every byte offset is automatically segmented into `CONST`, `MONO` (step `+1`), `ENUM`, or `DYN`.
3. **Catch post-transforms, heap-reuse tail ghosts, and modified ciphers**:
   - Run `search --addr <out_buf> --only-writes` to check whether bytes were modified in-place after a cipher (e.g., post-RC4 nibble-swap + bit-reversal + XOR) or whether trailing bytes are stale `malloc` heap reuse from an earlier URL buffer!
   - When standard RC4/AES/Feistel output diverges, `dump` one inner iteration: subtle mutations (e.g., missing swap writeback `S[i]=S[j]; S[j]=S[j]`) show up immediately in 5 lines of assembly.
   - Trace any unknown dynamic byte back to its entropy/clock origin (`HLE rand()` / `srand(seed)` / `gettimeofday`):
     ```bash
     runidbg-cli taint run.rtrace --mode backward --reg x28 --from-seq <start> --at <xor_seq>
     ```
4. **Multi-timestamp constant-mask debugging**:
   When a reconstructed model disagrees with real traces across ≥5 timestamps, XOR `actual ^ computed` across all timestamps—if the differing bit positions are identical across every timestamp, the structure is right and only a constant XOR mask is missing.

---

## Playbook 3: Anti-Debug, Inline `SVC #0`, `.text` Self-CRC, & Signals

1. **Inline `SVC #0` with syscall-number offset (e.g., `nr + 0xe9`)**:
   ```bash
   runidbg-cli search run.rtrace --pc libtarget.so+0x44d98 --limit 30
   runidbg-cli dump run.rtrace --seq-range <svc_seq-10>..<svc_seq+2>
   ```
   `dump` automatically prints `[SVC] SYS_openat("/proc/self/exe", ...)`, `[SVC] SYS_faccessat("/data/data/com.topjohnwu.magisk", ...)`, `[SVC] SYS_tgkill(...)`, etc.
2. **Inline-hook / `.text` code-integrity self-checks**:
   Normal execution never performs data reads from `.text`. Query `tr.findMem(mod.base, { kind: "r", len: textSize })` (or check instructions just before `SVC #0`) to immediately catch 11-instruction `.text` CRC loops.
3. **Self-signaling & `siglongjmp` state checks (`SIGRTMAX = 64`)**:
   Check `funcs` for `sigaction` / `sigprocmask` / `tgkill` / `sigsetjmp` and inspect which `.bss` magic flag (e.g., `0x4bd`) the signal handler writes. If offline emulation cannot deliver kernel signals cleanly, switch to `runidbg-zygisk` (Unicorn backend with executable return sentinel) to run through the real kernel signal stack.
4. **Cross-state & cross-boundary checks**:
   Compare unauthenticated vs. authenticated traces (or short vs. long query lengths, GET with empty body vs. POST with body hash) by checking last-access `seq` of newly appearing headers against core function entry `seq` to prove whether a header actually enters the crypto pipeline.

---

## Playbook 4: Static-from-Dynamic Full-Binary Back-Scan

Dynamic traces never hit 100% of dormant code paths. Use confirmed runtime findings as keys to sweep the entire binary offline in seconds:
1. **Batch-decrypt `.rodata`**: once `dump` reveals a runtime string cipher (e.g., `ROR32(word ^ 0xdeadbeef, 23)`), run a 10-line Python sliding scan across `.rodata` to recover hundreds of invisible strings (OEM probes, dormant header names, embedded WASM/runtime markers).
2. **Fingerprint `.text`**: scan `.text` opcodes for every call to the discovered VMP interpreter (`bl <vmp_entry>`), inline `SVC` wrapper (`bl <svc_stub>`), raw `svc #0` (`0xd4000001`), distributed VM jump (`br Xn`), and `.init_array` factory registrations to map the entire binary's dormant attack/telemetry surface without manual static reversing.

---

## Playbook 5: Multi-Million-Insn Runs & Multi-Threaded `.so` Slicing

When full-run `level: "full"` tracing would produce multi-GB traces or when the target spawns worker pthreads:
1. **Fast-forward init + block-accelerated TTD + on-demand `tape slice`**:
   - Boot heavy `.init_array` / `JNI_OnLoad` on `dynarmic` or `hypervisor`, `saveTape("init.rtape", "after_init")` (flat `.rtape` v3 persists full `ThreadManager` & POSIX sync state), and relay to `unicorn` for `UC_HOOK_BLOCK` TTD recording (`sign_tt.rtape`).
   - Find the exact target write with `tt.findPrevWrite(outAddr, len)` (or MCP `tt_reverse_watch`), then extract a bit-exact `full` (+ optional `--simd`) slice only around `[writer.insn - 5000, writer.insn + 100)`:
     ```bash
     runidbg-cli tape slice sign_tt.rtape --start 180000 --end 190000 --level full --simd --out hot.rtrace
     ```
2. **Isolate worker threads cleanly (`.rtrace` v2)**:
   - Drive cooperative worker threads with `emu.runThreads(5000)` (or MCP `emu_run_threads`), capture with `perThread: true` (`dir: "./mt_trace"`), pack into `.rtrace` v2 (`runidbg-cli pack ./mt_trace --out mt.rtrace`), and inspect each thread independently:
     ```bash
     runidbg-cli threads mt.rtrace --json
     runidbg-cli funcs   mt.rtrace --tid 4097 --elf ./libtarget.so
     runidbg-cli taint   mt.rtrace --tid 4097 --mode backward --addr 0x50006470 --len 16
     ```
