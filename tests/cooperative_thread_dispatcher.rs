use runidbg_arm64_emu_tracer::good64::assemble;
use runidbg_arm64_emu_tracer::loader::HleBuiltin;
use runidbg_arm64_emu_tracer::os::PTHREAD_ETIMEDOUT;
use runidbg_arm64_emu_tracer::{AndroidEmulator, BackendWithData, CpuBackend};
use unicorn_engine::unicorn_const::Prot;

fn reg_hle(emu: &mut AndroidEmulator, name: &str) -> u64 {
    let builtin = HleBuiltin::from_symbol(name).unwrap_or_else(|| panic!("unknown HLE: {name}"));
    emu.register_hle_builtin(name, builtin)
        .expect("register HLE")
}

fn alloc(emu: &mut AndroidEmulator, size: u64) -> u64 {
    emu.cpu_mut().get_data_mut().mem.alloc_heap(size).unwrap()
}

fn write_u64(emu: &mut AndroidEmulator, addr: u64, val: u64) {
    emu.cpu_mut().mem_write(addr, &val.to_le_bytes()).unwrap();
}

fn read_u64(emu: &AndroidEmulator, addr: u64) -> u64 {
    let b = emu.cpu().mem_read_as_vec(addr, 8).unwrap();
    u64::from_le_bytes(b.try_into().unwrap())
}

fn read_u32(emu: &AndroidEmulator, addr: u64) -> u32 {
    let b = emu.cpu().mem_read_as_vec(addr, 4).unwrap();
    u32::from_le_bytes(b.try_into().unwrap())
}

fn write_u32(emu: &mut AndroidEmulator, addr: u64, val: u32) {
    emu.cpu_mut().mem_write(addr, &val.to_le_bytes()).unwrap();
}

fn write_cstr(emu: &mut AndroidEmulator, s: &str) -> u64 {
    let mut b = s.as_bytes().to_vec();
    b.push(0);
    let p = alloc(emu, b.len() as u64);
    emu.cpu_mut().mem_write(p, &b).unwrap();
    p
}

fn read_cstr(emu: &AndroidEmulator, addr: u64) -> String {
    let b = emu.cpu().mem_read_as_vec(addr, 256).unwrap();
    let len = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    String::from_utf8_lossy(&b[..len]).into_owned()
}

fn map_code(emu: &mut AndroidEmulator, addr: u64, size: u64) {
    emu.cpu_mut()
        .mem_map(addr, size, Prot::READ | Prot::WRITE | Prot::EXEC)
        .unwrap();
}

fn emit_asm(emu: &mut AndroidEmulator, addr: u64, src: &str, ptrs: &[u64]) {
    let mut code = assemble(src, addr).expect("good64 assemble");
    while (code.len() & 7) != 0 {
        code.extend_from_slice(&0xD503_201Fu32.to_le_bytes()); // nop
    }
    for p in ptrs {
        code.extend_from_slice(&p.to_le_bytes());
    }
    emu.cpu_mut().mem_write(addr, &code).unwrap();
}

#[test]
fn test_pthread_cond_timedwait_returns_etimedout_when_unsignaled() {
    let mut emu = AndroidEmulator::builder().build().unwrap();
    emu.set_execution_limits(5_000_000, 0);
    let p_cond_init = reg_hle(&mut emu, "pthread_cond_init");
    let p_mutex_init = reg_hle(&mut emu, "pthread_mutex_init");
    let p_mutex_lock = reg_hle(&mut emu, "pthread_mutex_lock");
    let p_mutex_unlock = reg_hle(&mut emu, "pthread_mutex_unlock");
    let p_timedwait = reg_hle(&mut emu, "pthread_cond_timedwait");
    let p_clock_gettime = reg_hle(&mut emu, "clock_gettime");

    let cond = alloc(&mut emu, 64);
    let mutex = alloc(&mut emu, 64);
    let ts = alloc(&mut emu, 16);

    assert_eq!(emu.call_address(p_cond_init, &[cond, 0]).unwrap(), 0);
    assert_eq!(emu.call_address(p_mutex_init, &[mutex, 0]).unwrap(), 0);
    assert_eq!(emu.call_address(p_mutex_lock, &[mutex]).unwrap(), 0);
    assert_eq!(emu.call_address(p_clock_gettime, &[0, ts]).unwrap(), 0);
    let cur_sec = read_u64(&emu, ts) as i64;
    // Set abstime = now + 2s
    write_u64(&mut emu, ts, (cur_sec + 2) as u64);
    write_u64(&mut emu, ts + 8, 0);

    // Zero other threads -> must advance virtual clock and return ETIMEDOUT (110)
    let rc = emu.call_address(p_timedwait, &[cond, mutex, ts]).unwrap();
    assert_eq!(rc, PTHREAD_ETIMEDOUT);
    assert_eq!(emu.call_address(p_mutex_unlock, &[mutex]).unwrap(), 0);

    // Now also verify with an idle worker parked in cond_wait (another condvar):
    // when neither worker signals main, main still wakes at deadline with ETIMEDOUT.
    let code_base = 0x4800_0000u64;
    map_code(&mut emu, code_base, 0x1000);
    let other_cond = alloc(&mut emu, 64);
    let other_mutex = alloc(&mut emu, 64);
    let tid_ptr = alloc(&mut emu, 8);
    let p_create = reg_hle(&mut emu, "pthread_create");
    let p_detach = reg_hle(&mut emu, "pthread_detach");
    let p_cond_wait = reg_hle(&mut emu, "pthread_cond_wait");

    // worker(arg): lock(other_mutex); cond_wait(other_cond, other_mutex); unlock(other_mutex); ret 0
    let worker_pc = code_base;
    let clean_asm = format!(
        "stp x29, x30, [sp, #-32]!\n\
         stp x19, x20, [sp, #16]\n\
         adr x19, #{imm}\n\
         ldr x20, [x19, #0]\n\
         mov x0, x20\n\
         ldr x9, [x19, #16]\n\
         blr x9\n\
         ldr x0, [x19, #8]\n\
         mov x1, x20\n\
         ldr x9, [x19, #24]\n\
         blr x9\n\
         mov x0, x20\n\
         ldr x9, [x19, #32]\n\
         blr x9\n\
         mov x0, #0\n\
         ldp x19, x20, [sp, #16]\n\
         ldp x29, x30, [sp], #32\n\
         ret",
        imm = (18 * 4) - 8
    );
    emit_asm(
        &mut emu,
        worker_pc,
        &clean_asm,
        &[
            other_mutex,
            other_cond,
            p_mutex_lock,
            p_cond_wait,
            p_mutex_unlock,
        ],
    );

    assert_eq!(
        emu.call_address(p_create, &[tid_ptr, 0, worker_pc, 0])
            .unwrap(),
        0
    );
    let wtid = read_u64(&emu, tid_ptr);
    assert_eq!(emu.call_address(p_detach, &[wtid]).unwrap(), 0);

    assert_eq!(emu.call_address(p_clock_gettime, &[0, ts]).unwrap(), 0);
    let cur_sec2 = read_u64(&emu, ts) as i64;
    write_u64(&mut emu, ts, (cur_sec2 + 3) as u64);
    write_u64(&mut emu, ts + 8, 0);

    assert_eq!(emu.call_address(p_mutex_lock, &[mutex]).unwrap(), 0);
    let rc2 = emu.call_address(p_timedwait, &[cond, mutex, ts]).unwrap();
    assert_eq!(rc2, PTHREAD_ETIMEDOUT);
    assert_eq!(emu.call_address(p_mutex_unlock, &[mutex]).unwrap(), 0);
}

#[test]
fn test_producer_consumer_thread_pool_and_run_threads() {
    let mut emu = AndroidEmulator::builder().build().unwrap();
    emu.set_execution_limits(5_000_000, 0);

    let p_create = reg_hle(&mut emu, "pthread_create");
    let p_detach = reg_hle(&mut emu, "pthread_detach");
    let p_lock = reg_hle(&mut emu, "pthread_mutex_lock");
    let p_unlock = reg_hle(&mut emu, "pthread_mutex_unlock");
    let p_wait = reg_hle(&mut emu, "pthread_cond_wait");
    let p_timedwait = reg_hle(&mut emu, "pthread_cond_timedwait");
    let p_signal = reg_hle(&mut emu, "pthread_cond_signal");
    let p_bcast = reg_hle(&mut emu, "pthread_cond_broadcast");
    let p_clock = reg_hle(&mut emu, "clock_gettime");

    // Shared state struct @ state_ptr (64B):
    // +0x00: mutex (u64 space)
    // +0x08: cond_work
    // +0x10: cond_done
    // +0x18: task_pending (u32: 1 = work ready, 0 = none)
    // +0x1c: done_flag (u32: 1 = completed)
    // +0x20: input_val (u64)
    // +0x28: output_val (u64)
    // +0x30: shutdown (u32)
    let state = alloc(&mut emu, 64);
    let cond_work = state + 0x08;

    let code_base = 0x4810_0000u64;
    map_code(&mut emu, code_base, 0x2000);

    // Worker loop(state):
    //   x19 = state, x20 = ptr_table
    //   lock(state)
    // loop:
    //   w8 = [x19 + 0x30] (shutdown); cbnz w8 -> exit_loop
    //   w8 = [x19 + 0x18] (task_pending); cbnz w8 -> do_work
    //   cond_wait(state+8, state)
    //   b loop
    // do_work:
    //   [x19 + 0x18] = 0
    //   x8 = [x19 + 0x20] (input_val)
    //   x8 = x8 * 3 + 7
    //   [x19 + 0x28] = x8
    //   w9 = 1; [x19 + 0x1c] = w9
    //   cond_broadcast(state+0x10)
    //   b loop
    // exit_loop:
    //   unlock(state)
    //   ret 0
    let worker_pc = code_base;
    // Count instructions carefully:
    // 0: stp x29, x30, [sp, #-32]!
    // 1: stp x19, x20, [sp, #16]
    // 2: mov x19, x0
    // 3: adr x20, #(tbl_off - 12)
    // 4: mov x0, x19
    // 5: ldr x9, [x20, #0]   ; p_lock
    // 6: blr x9
    // 7 (loop): ldr w8, [x19, #0x30]
    // 8: cbnz w8, #44        ; -> insn 19 (exit_loop)
    // 9: ldr w8, [x19, #0x18]
    // 10: cbnz w8, #16       ; -> insn 14 (do_work)
    // 11: add x0, x19, #8
    // 12: mov x1, x19
    // 13: ldr x9, [x20, #8]  ; p_wait
    // 14: blr x9
    // 15: b #-32             ; -> insn 7 (loop)
    //Wait: cbnz at 10 -> target 16 (do_work), offset = (16 - 10)*4 = +24! Let's double check!
    // Let's write using exact instruction count:
    // 7 (loop): ldr w8, [x19, #0x30]
    // 8: cbnz w8, +64        ; 8 + 16 = insn 24 (exit_loop)
    // 9: ldr w8, [x19, #0x18]
    // 10: cbnz w8, +24       ; 10 + 6 = insn 16 (do_work)
    // 11: add x0, x19, #8
    // 12: mov x1, x19
    // 13: ldr x9, [x20, #8]  ; p_wait
    // 14: blr x9
    // 15: b -32              ; 15 - 8 = insn 7 (loop)
    // 16 (do_work): str wzr, [x19, #0x18]
    // 17: ldr x8, [x19, #0x20]
    // 18: add x8, x8, x8, lsl #1 ; x8 = x8 * 3
    // 19: add x8, x8, #7
    // 20: str x8, [x19, #0x28]
    // 21: mov w9, #1
    // 22: str w9, [x19, #0x1c]
    // 23: add x0, x19, #0x10
    // 24: ldr x9, [x20, #16] ; p_bcast
    // 25: blr x9
    // 26: b -76              ; 26 - 19 = insn 7 (loop)
    // 27 (exit_loop): mov x0, x19
    // 28: ldr x9, [x20, #24] ; p_unlock
    // 29: blr x9
    // 30: mov x0, #0
    // 31: ldp x19, x20, [sp, #16]
    // 32: ldp x29, x30, [sp], #32
    // 33: ret
    // Note: insn 8 -> insn 27 is (27 - 8)*4 = +76!
    // insn 33 + 1 nop = 34 insns -> 136 bytes -> tbl_off = 136, adr at insn 3 (byte 12) -> imm = 136 - 12 = 124.
    let worker_asm = "\
        stp x29, x30, [sp, #-32]!\n\
        stp x19, x20, [sp, #16]\n\
        mov x19, x0\n\
        adr x20, #124\n\
        mov x0, x19\n\
        ldr x9, [x20, #0]\n\
        blr x9\n\
        ldr w8, [x19, #0x30]\n\
        cbnz w8, #76\n\
        ldr w8, [x19, #0x18]\n\
        cbnz w8, #24\n\
        add x0, x19, #8\n\
        mov x1, x19\n\
        ldr x9, [x20, #8]\n\
        blr x9\n\
        b #-32\n\
        str wzr, [x19, #0x18]\n\
        ldr x8, [x19, #0x20]\n\
        add x8, x8, x8, lsl #1\n\
        add x8, x8, #7\n\
        str x8, [x19, #0x28]\n\
        mov w9, #1\n\
        str w9, [x19, #0x1c]\n\
        add x0, x19, #0x10\n\
        ldr x9, [x20, #16]\n\
        blr x9\n\
        b #-76\n\
        mov x0, x19\n\
        ldr x9, [x20, #24]\n\
        blr x9\n\
        mov x0, #0\n\
        ldp x19, x20, [sp, #16]\n\
        ldp x29, x30, [sp], #32\n\
        ret";
    emit_asm(
        &mut emu,
        worker_pc,
        worker_asm,
        &[p_lock, p_wait, p_bcast, p_unlock],
    );

    // Spawn 2 detached worker pool threads
    let tid_ptr = alloc(&mut emu, 8);
    assert_eq!(
        emu.call_address(p_create, &[tid_ptr, 0, worker_pc, state])
            .unwrap(),
        0
    );
    let tid1 = read_u64(&emu, tid_ptr);
    assert_eq!(emu.call_address(p_detach, &[tid1]).unwrap(), 0);
    assert_eq!(
        emu.call_address(p_create, &[tid_ptr, 0, worker_pc, state])
            .unwrap(),
        0
    );
    let tid2 = read_u64(&emu, tid_ptr);
    assert_eq!(emu.call_address(p_detach, &[tid2]).unwrap(), 0);

    // Producer function(state, input_val, ts_buf):
    //   lock(state); [state+0x20]=input_val; [state+0x18]=1; [state+0x1c]=0;
    //   cond_signal(state+8);
    //   clock_gettime(0, ts_buf); ts.tv_sec += 5;
    //   while([state+0x1c]==0) { if (cond_timedwait(state+0x10, state, ts_buf) == 110) break; }
    //   unlock(state); return [state+0x28];
    let prod_pc = code_base + 0x400;
    // Let's write producer cleanly:
    // 0: stp x29, x30, [sp, #-48]!
    // 1: stp x19, x20, [sp, #16]
    // 2: stp x21, x22, [sp, #32]
    // 3: mov x19, x0    ; state
    // 4: mov x20, x1    ; input_val
    // 5: mov x21, x2    ; ts_buf
    // 6: adr x22, #112  ; tbl at insn 34 (byte 136) -> 136 - 24 = 112
    // 7: mov x0, x19
    // 8: ldr x9, [x22, #0]  ; p_lock
    // 9: blr x9
    // 10: str x20, [x19, #0x20]
    // 11: mov w8, #1
    // 12: str w8, [x19, #0x18]
    // 13: str wzr, [x19, #0x1c]
    // 14: add x0, x19, #8
    // 15: ldr x9, [x22, #8] ; p_signal
    // 16: blr x9
    // 17: mov x0, #0
    // 18: mov x1, x21
    // 19: ldr x9, [x22, #16] ; p_clock
    // 20: blr x9
    // 21: ldr x8, [x21]
    // 22: add x8, x8, #5
    // 23: str x8, [x21]
    // 24 (loop): ldr w8, [x19, #0x1c]
    // 25: cbnz w8, #28      ; -> insn 32 (done)
    // 26: add x0, x19, #0x10
    // 27: mov x1, x19
    // 28: mov x2, x21
    // 29: ldr x9, [x22, #24] ; p_timedwait
    // 30: blr x9
    // 31: cmp x0, #110
    // 32: b.ne #-32         ; 32 - 8 = insn 24 (loop)
    // 33 (done): mov x0, x19
    // 34: ldr x9, [x22, #32] ; p_unlock
    // 35: blr x9
    // 36: ldr x0, [x19, #0x28]
    // 37: ldp x21, x22, [sp, #32]
    // 38: ldp x19, x20, [sp, #16]
    // 39: ldp x29, x30, [sp], #48
    // 40: ret
    // Fix offsets:
    // insn 25 (cbnz) -> target insn 33 (done) => (33 - 25)*4 = +32!
    // 41 insns + 1 nop = 42*4 = 168 bytes. adr at insn 6 (byte 24) -> imm = 168 - 24 = 144.
    let prod_asm = "\
        stp x29, x30, [sp, #-48]!\n\
        stp x19, x20, [sp, #16]\n\
        stp x21, x22, [sp, #32]\n\
        mov x19, x0\n\
        mov x20, x1\n\
        mov x21, x2\n\
        adr x22, #144\n\
        mov x0, x19\n\
        ldr x9, [x22, #0]\n\
        blr x9\n\
        str x20, [x19, #0x20]\n\
        mov w8, #1\n\
        str w8, [x19, #0x18]\n\
        str wzr, [x19, #0x1c]\n\
        add x0, x19, #8\n\
        ldr x9, [x22, #8]\n\
        blr x9\n\
        mov x0, #0\n\
        mov x1, x21\n\
        ldr x9, [x22, #16]\n\
        blr x9\n\
        ldr x8, [x21]\n\
        add x8, x8, #5\n\
        str x8, [x21]\n\
        ldr w8, [x19, #0x1c]\n\
        cbnz w8, #32\n\
        add x0, x19, #0x10\n\
        mov x1, x19\n\
        mov x2, x21\n\
        ldr x9, [x22, #24]\n\
        blr x9\n\
        cmp x0, #110\n\
        b.ne #-32\n\
        mov x0, x19\n\
        ldr x9, [x22, #32]\n\
        blr x9\n\
        ldr x0, [x19, #0x28]\n\
        ldp x21, x22, [sp, #32]\n\
        ldp x19, x20, [sp, #16]\n\
        ldp x29, x30, [sp], #48\n\
        ret";
    emit_asm(
        &mut emu,
        prod_pc,
        prod_asm,
        &[p_lock, p_signal, p_clock, p_timedwait, p_unlock],
    );

    let ts_buf = alloc(&mut emu, 16);
    assert_eq!(
        emu.call_address(prod_pc, &[state, 100, ts_buf]).unwrap(),
        307
    );
    assert_eq!(read_u32(&emu, state + 0x1c), 1);

    // Run a second task through the same already-parked worker pool!
    assert_eq!(
        emu.call_address(prod_pc, &[state, 42, ts_buf]).unwrap(),
        133
    );

    // Now set shutdown = 1, broadcast cond_work, and drain via explicit run_threads()
    write_u32(&mut emu, state + 0x30, 1);
    assert_eq!(emu.call_address(p_bcast, &[cond_work]).unwrap(), 0);
    let slices = emu.run_threads(2000).unwrap();
    assert!(slices >= 2, "expected both workers to wake and exit");
    assert_eq!(
        emu.active_thread_count(),
        1,
        "only main thread should remain live"
    );
}

#[test]
fn test_per_thread_tls_and_pthread_specific_isolation() {
    let mut emu = AndroidEmulator::builder().build().unwrap();
    emu.set_execution_limits(5_000_000, 0);

    let p_create = reg_hle(&mut emu, "pthread_create");
    let p_join = reg_hle(&mut emu, "pthread_join");
    let p_key_create = reg_hle(&mut emu, "pthread_key_create");
    let p_setspec = reg_hle(&mut emu, "pthread_setspecific");
    let p_getspec = reg_hle(&mut emu, "pthread_getspecific");
    let p_yield = reg_hle(&mut emu, "sched_yield");
    let p_self = reg_hle(&mut emu, "pthread_self");

    let key_ptr = alloc(&mut emu, 8);
    assert_eq!(emu.call_address(p_key_create, &[key_ptr, 0]).unwrap(), 0);
    let key = read_u32(&emu, key_ptr) as u64;
    assert_eq!(emu.call_address(p_setspec, &[key, 0xAAAA]).unwrap(), 0);

    let code_base = 0x4820_0000u64;
    map_code(&mut emu, code_base, 0x1000);
    // worker(val):
    //   x19 = val, x20 = tbl
    //   setspecific(key, val)
    //   sched_yield()         ; switch to the other worker, testing TLS & specific isolation!
    //   x21 = getspecific(key)
    //   x0 = pthread_self()
    //   return (x21 << 16) ^ x0
    // Insns:
    // 0: stp x29, x30, [sp, #-32]!
    // 1: stp x19, x20, [sp, #16]
    // 2: mov x19, x0
    // 3: adr x20, #(17*4 - 12 = 56) -> 17 insns + 1 nop = 18*4=72 -> 72-12=60! Wait let's count:
    // 0: stp x29, x30, [sp, #-32]!
    // 1: stp x19, x20, [sp, #16]
    // 2: mov x19, x0
    // 3: adr x20, #60
    // 4: ldr x0, [x20, #0]   ; key
    // 5: mov x1, x19
    // 6: ldr x9, [x20, #8]   ; p_setspec
    // 7: blr x9
    // 8: ldr x9, [x20, #16]  ; p_yield
    // 9: blr x9
    // 10: ldr x0, [x20, #0]  ; key
    // 11: ldr x9, [x20, #24] ; p_getspec
    // 12: blr x9
    // 13: mov x19, x0
    // 14: ldr x9, [x20, #32] ; p_self
    // 15: blr x9
    // 16: add x0, x0, x19, lsl #16
    // 17: ldp x19, x20, [sp, #16]
    // 18: ldp x29, x30, [sp], #32
    // 19: ret
    // 20 insns (even = 80 bytes). adr at insn 3 (byte 12) -> 80 - 12 = 68.
    let worker_pc = code_base;
    let worker_asm = "\
        stp x29, x30, [sp, #-32]!\n\
        stp x19, x20, [sp, #16]\n\
        mov x19, x0\n\
        adr x20, #68\n\
        ldr x0, [x20, #0]\n\
        mov x1, x19\n\
        ldr x9, [x20, #8]\n\
        blr x9\n\
        ldr x9, [x20, #16]\n\
        blr x9\n\
        ldr x0, [x20, #0]\n\
        ldr x9, [x20, #24]\n\
        blr x9\n\
        mov x19, x0\n\
        ldr x9, [x20, #32]\n\
        blr x9\n\
        add x0, x0, x19, lsl #16\n\
        ldp x19, x20, [sp, #16]\n\
        ldp x29, x30, [sp], #32\n\
        ret";
    emit_asm(
        &mut emu,
        worker_pc,
        worker_asm,
        &[key, p_setspec, p_yield, p_getspec, p_self],
    );

    let tid1_ptr = alloc(&mut emu, 8);
    let tid2_ptr = alloc(&mut emu, 8);
    let ret1_ptr = alloc(&mut emu, 8);
    let ret2_ptr = alloc(&mut emu, 8);
    assert_eq!(
        emu.call_address(p_create, &[tid1_ptr, 0, worker_pc, 0x111])
            .unwrap(),
        0
    );
    assert_eq!(
        emu.call_address(p_create, &[tid2_ptr, 0, worker_pc, 0x222])
            .unwrap(),
        0
    );
    let tid1 = read_u64(&emu, tid1_ptr);
    let tid2 = read_u64(&emu, tid2_ptr);
    assert_ne!(tid1, tid2);

    assert_eq!(emu.call_address(p_join, &[tid1, ret1_ptr]).unwrap(), 0);
    assert_eq!(emu.call_address(p_join, &[tid2, ret2_ptr]).unwrap(), 0);

    assert_eq!(read_u64(&emu, ret1_ptr), (0x111u64 << 16) + tid1);
    assert_eq!(read_u64(&emu, ret2_ptr), (0x222u64 << 16) + tid2);
    // Main thread's pthread_key value & pthread_self remain intact
    assert_eq!(emu.call_address(p_getspec, &[key]).unwrap(), 0xAAAA);
    assert_eq!(emu.call_address(p_self, &[]).unwrap(), 1000);
}

#[test]
fn test_new_libc_hles_strtok_vsprintf_ptrace_and_log_vprint() {
    let mut emu = AndroidEmulator::builder().build().unwrap();
    let p_strtok = reg_hle(&mut emu, "strtok");
    let p_strtok_r = reg_hle(&mut emu, "strtok_r");
    let p_vsprintf = reg_hle(&mut emu, "vsprintf");
    let p_vsprintf_chk = reg_hle(&mut emu, "__vsprintf_chk");
    let p_ptrace = reg_hle(&mut emu, "ptrace");
    let p_log_vprint = reg_hle(&mut emu, "__android_log_vprint");

    // 1. strtok & strtok_r
    let s1 = write_cstr(&mut emu, ",alpha,,beta:gamma,");
    let d1 = write_cstr(&mut emu, ",:");
    let t1 = emu.call_address(p_strtok, &[s1, d1]).unwrap();
    assert_eq!(read_cstr(&emu, t1), "alpha");
    let t2 = emu.call_address(p_strtok, &[0, d1]).unwrap();
    assert_eq!(read_cstr(&emu, t2), "beta");
    let t3 = emu.call_address(p_strtok, &[0, d1]).unwrap();
    assert_eq!(read_cstr(&emu, t3), "gamma");
    assert_eq!(emu.call_address(p_strtok, &[0, d1]).unwrap(), 0);

    let s2 = write_cstr(&mut emu, "one/two//three");
    let d2 = write_cstr(&mut emu, "/");
    let save = alloc(&mut emu, 8);
    let r1 = emu.call_address(p_strtok_r, &[s2, d2, save]).unwrap();
    assert_eq!(read_cstr(&emu, r1), "one");
    let r2 = emu.call_address(p_strtok_r, &[0, d2, save]).unwrap();
    assert_eq!(read_cstr(&emu, r2), "two");
    let r3 = emu.call_address(p_strtok_r, &[0, d2, save]).unwrap();
    assert_eq!(read_cstr(&emu, r3), "three");
    assert_eq!(emu.call_address(p_strtok_r, &[0, d2, save]).unwrap(), 0);

    // 2. vsprintf & __vsprintf_chk & __android_log_vprint (AAPCS64 va_list with stack args)
    let stack_args = alloc(&mut emu, 64);
    let arg_str = write_cstr(&mut emu, "worker");
    write_u64(&mut emu, stack_args, arg_str);
    write_u64(&mut emu, stack_args + 8, 42);
    // AAPCS64 va_list (32 bytes): __stack=+0, __gr_top=+8, __vr_top=+16, __gr_offs=+24 (0 -> read __stack), __vr_offs=+28 (0)
    let va_list = alloc(&mut emu, 32);
    write_u64(&mut emu, va_list, stack_args);
    write_u64(&mut emu, va_list + 8, stack_args + 64);
    write_u64(&mut emu, va_list + 16, stack_args + 64);
    write_u64(&mut emu, va_list + 24, 0);

    let fmt = write_cstr(&mut emu, "%s:%d");
    let out1 = alloc(&mut emu, 64);
    let n1 = emu.call_address(p_vsprintf, &[out1, fmt, va_list]).unwrap();
    assert_eq!(n1, 9);
    assert_eq!(read_cstr(&emu, out1), "worker:42");

    // Reset __stack for next call and test __vsprintf_chk(dst, flags, destlen, fmt, va_list)
    write_u64(&mut emu, va_list, stack_args);
    let out2 = alloc(&mut emu, 64);
    let n2 = emu
        .call_address(p_vsprintf_chk, &[out2, 0, 64, fmt, va_list])
        .unwrap();
    assert_eq!(n2, 9);
    assert_eq!(read_cstr(&emu, out2), "worker:42");

    // __android_log_vprint(prio=4, tag, fmt, va_list)
    write_u64(&mut emu, va_list, stack_args);
    let tag = write_cstr(&mut emu, "TestTag");
    let n3 = emu
        .call_address(p_log_vprint, &[4, tag, fmt, va_list])
        .unwrap();
    assert_eq!(n3, 9);

    // 3. ptrace -> 0
    assert_eq!(emu.call_address(p_ptrace, &[0, 0, 0, 0]).unwrap(), 0);
}

#[test]
fn test_cond_timedwait_monotonic_np_with_realtime_offset() {
    let mut emu = AndroidEmulator::builder()
        .time_nanos(10_000_000_000)
        .realtime_offset_nanos(1_700_000_000_000_000_000)
        .build()
        .unwrap();
    emu.set_execution_limits(5_000_000, 0);
    let p_cond_init = reg_hle(&mut emu, "pthread_cond_init");
    let p_cond_signal = reg_hle(&mut emu, "pthread_cond_signal");
    let p_mutex_init = reg_hle(&mut emu, "pthread_mutex_init");
    let p_mutex_lock = reg_hle(&mut emu, "pthread_mutex_lock");
    let p_mutex_unlock = reg_hle(&mut emu, "pthread_mutex_unlock");
    let p_timedwait_mono = reg_hle(&mut emu, "pthread_cond_timedwait_monotonic_np");
    let p_clock_gettime = reg_hle(&mut emu, "clock_gettime");
    let p_usleep = reg_hle(&mut emu, "usleep");
    let p_create = reg_hle(&mut emu, "pthread_create");
    let p_join = reg_hle(&mut emu, "pthread_join");

    let cond = alloc(&mut emu, 64);
    let mutex = alloc(&mut emu, 64);
    let flag = alloc(&mut emu, 8);
    let tid_ptr = alloc(&mut emu, 8);
    let ts = alloc(&mut emu, 16);
    write_u32(&mut emu, flag, 0);

    // Initialize cond with default realtime attr so pthread_cond_timedwait_monotonic_np
    // must override the clock to CLOCK_MONOTONIC per waiter rather than falling back to REALTIME.
    assert_eq!(emu.call_address(p_cond_init, &[cond, 0]).unwrap(), 0);
    assert_eq!(emu.call_address(p_mutex_init, &[mutex, 0]).unwrap(), 0);

    let code_base = 0x4810_0000u64;
    map_code(&mut emu, code_base, 0x1000);
    let worker_pc = code_base;
    let worker_asm = format!(
        "stp x29, x30, [sp, #-32]!\n\
         stp x19, x20, [sp, #16]\n\
         adr x19, #{imm}\n\
         mov w0, #10000\n\
         ldr x9, [x19, #0]\n\
         blr x9\n\
         ldr x0, [x19, #8]\n\
         ldr x9, [x19, #16]\n\
         blr x9\n\
         ldr x1, [x19, #24]\n\
         mov w2, #42\n\
         str w2, [x1]\n\
         ldr x0, [x19, #32]\n\
         ldr x9, [x19, #40]\n\
         blr x9\n\
         ldr x0, [x19, #8]\n\
         ldr x9, [x19, #48]\n\
         blr x9\n\
         mov x0, #0\n\
         ldp x19, x20, [sp, #16]\n\
         ldp x29, x30, [sp], #32\n\
         ret",
        imm = (22 - 2) * 4
    );
    emit_asm(
        &mut emu,
        worker_pc,
        &worker_asm,
        &[
            p_usleep,
            mutex,
            p_mutex_lock,
            flag,
            cond,
            p_cond_signal,
            p_mutex_unlock,
        ],
    );

    assert_eq!(
        emu.call_address(p_create, &[tid_ptr, 0, worker_pc, 0])
            .unwrap(),
        0
    );
    let wtid = read_u64(&emu, tid_ptr);

    assert_eq!(emu.call_address(p_mutex_lock, &[mutex]).unwrap(), 0);
    assert_eq!(emu.call_address(p_clock_gettime, &[1, ts]).unwrap(), 0);
    let mono_sec = read_u64(&emu, ts);
    let mono_nsec = read_u64(&emu, ts + 8);
    write_u64(&mut emu, ts, mono_sec + 2);
    write_u64(&mut emu, ts + 8, mono_nsec);

    let rc = emu
        .call_address(p_timedwait_mono, &[cond, mutex, ts])
        .unwrap();
    assert_eq!(rc, 0);
    assert_eq!(read_u32(&emu, flag), 42);
    assert!(emu.time_nanos() < 11_000_000_000);
    assert_eq!(emu.call_address(p_mutex_unlock, &[mutex]).unwrap(), 0);
    assert_eq!(emu.call_address(p_join, &[wtid, 0]).unwrap(), 0);
}

#[test]
fn test_mixed_clock_domains_sleep_does_not_skip_realtime_timedwait() {
    let mut emu = AndroidEmulator::builder()
        .time_nanos(10_000_000_000)
        .realtime_offset_nanos(1_700_000_000_000_000_000)
        .build()
        .unwrap();
    emu.set_execution_limits(5_000_000, 0);
    let p_cond_init = reg_hle(&mut emu, "pthread_cond_init");
    let p_mutex_init = reg_hle(&mut emu, "pthread_mutex_init");
    let p_mutex_lock = reg_hle(&mut emu, "pthread_mutex_lock");
    let p_mutex_unlock = reg_hle(&mut emu, "pthread_mutex_unlock");
    let p_timedwait = reg_hle(&mut emu, "pthread_cond_timedwait");
    let p_clock_gettime = reg_hle(&mut emu, "clock_gettime");
    let p_sleep = reg_hle(&mut emu, "sleep");
    let p_create = reg_hle(&mut emu, "pthread_create");
    let p_detach = reg_hle(&mut emu, "pthread_detach");

    let cond = alloc(&mut emu, 64);
    let mutex = alloc(&mut emu, 64);
    let worker_done = alloc(&mut emu, 8);
    let tid_ptr = alloc(&mut emu, 8);
    let ts = alloc(&mut emu, 16);
    write_u32(&mut emu, worker_done, 0);

    assert_eq!(emu.call_address(p_cond_init, &[cond, 0]).unwrap(), 0);
    assert_eq!(emu.call_address(p_mutex_init, &[mutex, 0]).unwrap(), 0);

    let code_base = 0x4820_0000u64;
    map_code(&mut emu, code_base, 0x1000);
    let worker_pc = code_base;
    let worker_asm = format!(
        "stp x29, x30, [sp, #-32]!\n\
         stp x19, x20, [sp, #16]\n\
         adr x19, #{imm}\n\
         mov w0, #100\n\
         ldr x9, [x19, #0]\n\
         blr x9\n\
         ldr x1, [x19, #8]\n\
         mov w2, #1\n\
         str w2, [x1]\n\
         mov x0, #0\n\
         ldp x19, x20, [sp, #16]\n\
         ldp x29, x30, [sp], #32\n\
         ret\n\
         nop",
        imm = (14 - 2) * 4
    );
    emit_asm(&mut emu, worker_pc, &worker_asm, &[p_sleep, worker_done]);

    assert_eq!(
        emu.call_address(p_create, &[tid_ptr, 0, worker_pc, 0])
            .unwrap(),
        0
    );
    let wtid = read_u64(&emu, tid_ptr);
    assert_eq!(emu.call_address(p_detach, &[wtid]).unwrap(), 0);

    assert_eq!(emu.call_address(p_mutex_lock, &[mutex]).unwrap(), 0);
    assert_eq!(emu.call_address(p_clock_gettime, &[0, ts]).unwrap(), 0);
    let mut rt_sec = read_u64(&emu, ts);
    let mut rt_nsec = read_u64(&emu, ts + 8) + 50_000_000;
    if rt_nsec >= 1_000_000_000 {
        rt_sec += 1;
        rt_nsec -= 1_000_000_000;
    }
    write_u64(&mut emu, ts, rt_sec);
    write_u64(&mut emu, ts + 8, rt_nsec);

    let rc = emu.call_address(p_timedwait, &[cond, mutex, ts]).unwrap();
    assert_eq!(rc, PTHREAD_ETIMEDOUT);
    assert_eq!(read_u32(&emu, worker_done), 0);
    assert!(emu.time_nanos() < 11_000_000_000);
    assert_eq!(emu.call_address(p_mutex_unlock, &[mutex]).unwrap(), 0);
}

#[test]
fn test_worker_abort_and_exit_stop_cleanly_without_timeout() {
    // Subcase A: worker calls abort()
    {
        let mut emu = AndroidEmulator::builder().build().unwrap();
        emu.set_execution_limits(2_000_000, 0);
        let p_abort = reg_hle(&mut emu, "abort");
        let p_create = reg_hle(&mut emu, "pthread_create");
        let p_join = reg_hle(&mut emu, "pthread_join");
        let tid_ptr = alloc(&mut emu, 8);

        let code_base = 0x4830_0000u64;
        map_code(&mut emu, code_base, 0x1000);
        let worker_asm = format!(
            "stp x29, x30, [sp, #-16]!\n\
             adr x9, #{imm}\n\
             ldr x9, [x9]\n\
             blr x9\n\
             mov x0, #0\n\
             ldp x29, x30, [sp], #16\n\
             ret\n\
             nop",
            imm = (8 - 1) * 4
        );
        emit_asm(&mut emu, code_base, &worker_asm, &[p_abort]);

        assert_eq!(
            emu.call_address(p_create, &[tid_ptr, 0, code_base, 0])
                .unwrap(),
            0
        );
        let wtid = read_u64(&emu, tid_ptr);
        assert!(emu.call_address(p_join, &[wtid, 0]).is_ok());
    }

    // Subcase B: worker calls exit(77)
    {
        let mut emu = AndroidEmulator::builder().build().unwrap();
        emu.set_execution_limits(2_000_000, 0);
        let p_exit = reg_hle(&mut emu, "exit");
        let p_create = reg_hle(&mut emu, "pthread_create");
        let p_join = reg_hle(&mut emu, "pthread_join");
        let tid_ptr = alloc(&mut emu, 8);

        let code_base = 0x4831_0000u64;
        map_code(&mut emu, code_base, 0x1000);
        let worker_asm = format!(
            "stp x29, x30, [sp, #-16]!\n\
             adr x9, #{imm}\n\
             ldr x9, [x9]\n\
             mov w0, #77\n\
             blr x9\n\
             mov x0, #0\n\
             ldp x29, x30, [sp], #16\n\
             ret",
            imm = (8 - 1) * 4
        );
        emit_asm(&mut emu, code_base, &worker_asm, &[p_exit]);

        assert_eq!(
            emu.call_address(p_create, &[tid_ptr, 0, code_base, 0])
                .unwrap(),
            0
        );
        let wtid = read_u64(&emu, tid_ptr);
        assert_eq!(emu.call_address(p_join, &[wtid, 0]).unwrap(), 77);
    }
}

#[test]
fn test_deadlock_force_wake_transfers_mutex_ownership_to_main() {
    let mut emu = AndroidEmulator::builder().build().unwrap();
    emu.set_execution_limits(5_000_000, 0);
    let p_cond_init = reg_hle(&mut emu, "pthread_cond_init");
    let p_cond_wait = reg_hle(&mut emu, "pthread_cond_wait");
    let p_mutex_init = reg_hle(&mut emu, "pthread_mutex_init");
    let p_mutex_lock = reg_hle(&mut emu, "pthread_mutex_lock");
    let p_mutex_trylock = reg_hle(&mut emu, "pthread_mutex_trylock");
    let p_mutex_unlock = reg_hle(&mut emu, "pthread_mutex_unlock");
    let p_create = reg_hle(&mut emu, "pthread_create");
    let p_detach = reg_hle(&mut emu, "pthread_detach");
    let p_join = reg_hle(&mut emu, "pthread_join");

    let c1 = alloc(&mut emu, 64);
    let c2 = alloc(&mut emu, 64);
    let m1 = alloc(&mut emu, 64);
    let tid_ptr = alloc(&mut emu, 8);
    let trylock_rc = alloc(&mut emu, 8);
    write_u32(&mut emu, trylock_rc, 0xDEAD);

    assert_eq!(emu.call_address(p_cond_init, &[c1, 0]).unwrap(), 0);
    assert_eq!(emu.call_address(p_cond_init, &[c2, 0]).unwrap(), 0);
    assert_eq!(emu.call_address(p_mutex_init, &[m1, 0]).unwrap(), 0);
    assert_eq!(emu.call_address(p_mutex_lock, &[m1]).unwrap(), 0);

    let code_base = 0x4840_0000u64;
    map_code(&mut emu, code_base, 0x1000);
    // worker1: lock(m1); cond_wait(c2, 0) -> blocks forever while holding m1
    let w1_pc = code_base;
    let w1_asm = format!(
        "stp x29, x30, [sp, #-32]!\n\
         stp x19, x20, [sp, #16]\n\
         adr x19, #{imm}\n\
         ldr x0, [x19, #0]\n\
         ldr x9, [x19, #8]\n\
         blr x9\n\
         ldr x0, [x19, #16]\n\
         mov x1, #0\n\
         ldr x9, [x19, #24]\n\
         blr x9\n\
         mov x0, #0\n\
         ldp x19, x20, [sp, #16]\n\
         ldp x29, x30, [sp], #32\n\
         ret",
        imm = (14 - 2) * 4
    );
    emit_asm(
        &mut emu,
        w1_pc,
        &w1_asm,
        &[m1, p_mutex_lock, c2, p_cond_wait],
    );

    assert_eq!(
        emu.call_address(p_create, &[tid_ptr, 0, w1_pc, 0]).unwrap(),
        0
    );
    let w1_tid = read_u64(&emu, tid_ptr);
    assert_eq!(emu.call_address(p_detach, &[w1_tid]).unwrap(), 0);

    // Deadlock guard wakes main with ETIMEDOUT and transfers ownership of m1 to main.
    assert_eq!(
        emu.call_address(p_cond_wait, &[c1, m1]).unwrap(),
        PTHREAD_ETIMEDOUT
    );
    assert_eq!(emu.call_address(p_mutex_unlock, &[m1]).unwrap(), 0);

    // Spawn worker2 to confirm m1 is genuinely unowned and acquirable after main's unlock.
    let w2_pc = code_base + 0x400;
    let w2_asm = format!(
        "stp x29, x30, [sp, #-32]!\n\
         stp x19, x20, [sp, #16]\n\
         adr x19, #{imm}\n\
         ldr x0, [x19, #0]\n\
         ldr x9, [x19, #8]\n\
         blr x9\n\
         ldr x1, [x19, #16]\n\
         str w0, [x1]\n\
         cbnz w0, skip_unlock\n\
         ldr x0, [x19, #0]\n\
         ldr x9, [x19, #24]\n\
         blr x9\n\
         skip_unlock:\n\
         mov x0, #0\n\
         ldp x19, x20, [sp, #16]\n\
         ldp x29, x30, [sp], #32\n\
         ret\n\
         nop",
        imm = (18 - 2) * 4
    );
    emit_asm(
        &mut emu,
        w2_pc,
        &w2_asm,
        &[m1, p_mutex_trylock, trylock_rc, p_mutex_unlock],
    );
    assert_eq!(
        emu.call_address(p_create, &[tid_ptr, 0, w2_pc, 0]).unwrap(),
        0
    );
    let w2_tid = read_u64(&emu, tid_ptr);
    assert_eq!(emu.call_address(p_join, &[w2_tid, 0]).unwrap(), 0);
    assert_eq!(read_u32(&emu, trylock_rc), 0);
}
