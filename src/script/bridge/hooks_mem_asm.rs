use std::rc::Rc;

use rquickjs::{Array, BigInt, Ctx, Function, Object, Persistent, TypedArray, Value};

use crate::backend::CpuBackend;
use crate::memory::read_guest_cstr;

use super::super::hooks::{
    dump_regs, encode_arm64_nop, encode_arm64_ret, parse_hex_pattern, parse_reg_name, scan_memory,
    SYSCALL_WILDCARD,
};
use super::super::SharedHost;
use super::helpers::{
    js_addr_to_u64_strict, js_bytes_or_hex_to_vec, js_val_to_u64, require_nonneg_int, throw_err,
    with_uc, with_unicorn_only,
};
use super::{get_emu_handles, SharedHandlesTable};

fn disasm_bytes_to_js<'js>(
    ctx: &Ctx<'js>,
    raw: &[u8],
    base_pc: u64,
) -> rquickjs::Result<Array<'js>> {
    let arr = Array::new(ctx.clone())?;
    for (i, chunk) in raw.chunks_exact(4).enumerate() {
        let pc = base_pc.wrapping_add((i as u64) * 4);
        let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let asm = match bad64::decode(word, pc) {
            Ok(inst) => format!("{inst}"),
            Err(_) => format!(".word 0x{word:08x}"),
        };
        let o = Object::new(ctx.clone())?;
        o.set("addr", pc as f64)?;
        o.set("addrHex", format!("0x{pc:016x}"))?;
        o.set("word", format!("0x{word:08x}"))?;
        o.set("asm", asm)?;
        arr.set(i, o)?;
    }
    Ok(arr)
}

pub(super) fn register_hooks_mem_asm<'js>(
    ctx: &Ctx<'js>,
    native: &Object<'js>,
    host: &SharedHost,
    handles_table: &SharedHandlesTable,
) -> rquickjs::Result<()> {
    // hookImportResolve(emuId, symbolName) -> trampolineAddr
    {
        let host = Rc::clone(host);
        native.set(
            "hookImportResolve",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize, sym_name: String| -> rquickjs::Result<f64> {
                    with_uc(&ctx, &host, emu_id, |uc| {
                        let mut mem = std::mem::replace(
                            &mut uc.get_data_mut().mem,
                            crate::memory::MemoryManager::new(0, 0),
                        );
                        let mut tramp = std::mem::take(&mut uc.get_data_mut().trampolines);
                        let res = tramp.resolve_or_register_import(uc, &mut mem, &sym_name);
                        uc.get_data_mut().mem = mem;
                        uc.get_data_mut().trampolines = tramp;
                        res.map(|a| a as f64).map_err(|e| throw_err(&ctx, e))
                    })
                },
            )?,
        )?;
    }

    // ---- Memory APIs (支持原生 Hook 内重入) ----
    {
        let host = Rc::clone(host);
        native.set(
            "memAlloc",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize, size: f64| -> rquickjs::Result<f64> {
                    with_uc(&ctx, &host, emu_id, |uc| {
                        let req_sz = (size as u64).max(1);
                        let frozen = uc.get_data().mem.is_layout_frozen();
                        let addr = if frozen {
                            let mut mem = std::mem::replace(
                                &mut uc.get_data_mut().mem,
                                crate::memory::MemoryManager::new(0, 0),
                            );
                            let res = mem.alloc_host_scratch(uc, req_sz);
                            uc.get_data_mut().mem = mem;
                            res.map_err(|e| throw_err(&ctx, e))?
                        } else {
                            uc.get_data_mut()
                                .mem
                                .alloc_heap(req_sz)
                                .map_err(|e| throw_err(&ctx, e))?
                        };
                        Ok(addr as f64)
                    })
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "memAllocScratch",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize, size: f64| -> rquickjs::Result<f64> {
                    with_uc(&ctx, &host, emu_id, |uc| {
                        let req_sz = (size as u64).max(1);
                        let mut mem = std::mem::replace(
                            &mut uc.get_data_mut().mem,
                            crate::memory::MemoryManager::new(0, 0),
                        );
                        let res = mem.alloc_host_scratch(uc, req_sz);
                        uc.get_data_mut().mem = mem;
                        let addr = res.map_err(|e| throw_err(&ctx, e))?;
                        Ok(addr as f64)
                    })
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "memSetFreezeLayout",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize, enabled: bool| -> rquickjs::Result<()> {
                    with_uc(&ctx, &host, emu_id, |uc| {
                        uc.get_data_mut().mem.set_freeze_layout(enabled);
                        Ok(())
                    })
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "memHeapLayout",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize, limit: f64| -> rquickjs::Result<Object<'js>> {
                    let cap = if limit.is_finite() && limit > 0.0 {
                        limit as usize
                    } else {
                        512
                    };
                    let (frozen, heap_base, heap_used, heap_hwm, total_allocs, items) =
                        with_uc(&ctx, &host, emu_id, |uc| {
                            let mem = &uc.get_data().mem;
                            let log = mem.heap_alloc_log();
                            let start = log.len().saturating_sub(cap);
                            Ok((
                                mem.is_layout_frozen(),
                                mem.heap_ref().base(),
                                mem.heap_ref().used(),
                                mem.heap_ref().high_water_mark(),
                                log.len(),
                                log.iter().skip(start).cloned().collect::<Vec<_>>(),
                            ))
                        })?;
                    let out = Object::new(ctx.clone())?;
                    out.set("frozen", frozen)?;
                    out.set("heapBaseHex", format!("0x{heap_base:016x}"))?;
                    out.set("heapUsed", heap_used as f64)?;
                    out.set("heapHighWater", heap_hwm as f64)?;
                    out.set("totalAllocs", total_allocs as f64)?;
                    let arr = Array::new(ctx.clone())?;
                    for (i, rec) in items.iter().enumerate() {
                        let o = Object::new(ctx.clone())?;
                        o.set("seq", rec.seq as f64)?;
                        o.set("op", rec.op)?;
                        o.set("ptr", rec.ptr as f64)?;
                        o.set("ptrHex", format!("0x{:016x}", rec.ptr))?;
                        o.set("size", rec.size as f64)?;
                        o.set("callerPc", rec.caller_pc as f64)?;
                        o.set("callerPcHex", format!("0x{:016x}", rec.caller_pc))?;
                        o.set("freed", rec.freed)?;
                        arr.set(i, o)?;
                    }
                    out.set("allocations", arr)?;
                    Ok(out)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "isDefaultFreezeLayout",
            Function::new(ctx.clone(), move || {
                host.try_borrow()
                    .map(|h| h.default_freeze_layout)
                    .unwrap_or(false)
            })?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "memFree",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize, addr: f64| -> rquickjs::Result<bool> {
                    with_uc(&ctx, &host, emu_id, |uc| {
                        Ok(uc.get_data_mut().mem.hle_free(addr as u64))
                    })
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "memHeapUsed",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize| -> rquickjs::Result<f64> {
                    with_uc(&ctx, &host, emu_id, |uc| {
                        Ok(uc.get_data().mem.heap_used() as f64)
                    })
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "memReadBytes",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      addr_val: Value<'js>,
                      len: usize|
                      -> rquickjs::Result<TypedArray<'js, u8>> {
                    let addr = js_addr_to_u64_strict(&ctx, &addr_val)?;
                    let buf = with_uc(&ctx, &host, emu_id, |uc| {
                        let mut buf = vec![0u8; len];
                        if len > 0 {
                            uc.mem_read(addr, &mut buf)
                                .map_err(|e| throw_err(&ctx, format!("mem_read 失败: {e:?}")))?;
                        }
                        Ok(buf)
                    })?;
                    TypedArray::new(ctx.clone(), buf)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "memWriteBytes",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      addr: f64,
                      bytes: TypedArray<'js, u8>|
                      -> rquickjs::Result<()> {
                    let slice = bytes.as_bytes().unwrap_or(&[]);
                    with_uc(&ctx, &host, emu_id, |uc| {
                        if !slice.is_empty() {
                            uc.mem_write(addr as u64, slice)
                                .map_err(|e| throw_err(&ctx, format!("mem_write 失败: {e:?}")))?;
                        }
                        Ok(())
                    })
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "memReadCString",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>,
                      emu_id: usize,
                      addr: f64,
                      max_len: usize|
                      -> rquickjs::Result<String> {
                    with_uc(&ctx, &host, emu_id, |uc| {
                        Ok(read_guest_cstr(uc, addr as u64, max_len))
                    })
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "memWriteCString",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>,
                      emu_id: usize,
                      addr: f64,
                      s: String|
                      -> rquickjs::Result<usize> {
                    let mut bytes = s.into_bytes();
                    bytes.push(0);
                    with_uc(&ctx, &host, emu_id, |uc| {
                        uc.mem_write(addr as u64, &bytes)
                            .map_err(|e| throw_err(&ctx, format!("mem_write 失败: {e:?}")))?;
                        Ok(bytes.len())
                    })
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "memReadU8",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize, addr: Value<'js>| -> rquickjs::Result<f64> {
                    let a = js_addr_to_u64_strict(&ctx, &addr)?;
                    with_uc(&ctx, &host, emu_id, |uc| {
                        let mut b = [0u8; 1];
                        uc.mem_read(a, &mut b)
                            .map_err(|e| throw_err(&ctx, format!("mem_read 失败: {e:?}")))?;
                        Ok(f64::from(b[0]))
                    })
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "memWriteU8",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      addr: Value<'js>,
                      v: f64|
                      -> rquickjs::Result<()> {
                    let a = js_addr_to_u64_strict(&ctx, &addr)?;
                    if !v.is_finite() || v.fract() != 0.0 || v.abs() > 9_007_199_254_740_991.0 {
                        return Err(throw_err(&ctx, "memWriteU8 数值必须为安全整数"));
                    }
                    let raw = (v as i64) as u8;
                    with_uc(&ctx, &host, emu_id, |uc| {
                        uc.mem_write(a, &[raw])
                            .map_err(|e| throw_err(&ctx, format!("mem_write 失败: {e:?}")))?;
                        Ok(())
                    })
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "memReadU16",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize, addr: Value<'js>| -> rquickjs::Result<f64> {
                    let a = js_addr_to_u64_strict(&ctx, &addr)?;
                    with_uc(&ctx, &host, emu_id, |uc| {
                        let mut b = [0u8; 2];
                        uc.mem_read(a, &mut b)
                            .map_err(|e| throw_err(&ctx, format!("mem_read 失败: {e:?}")))?;
                        Ok(f64::from(u16::from_le_bytes(b)))
                    })
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "memWriteU16",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      addr: Value<'js>,
                      v: f64|
                      -> rquickjs::Result<()> {
                    let a = js_addr_to_u64_strict(&ctx, &addr)?;
                    if !v.is_finite() || v.fract() != 0.0 || v.abs() > 9_007_199_254_740_991.0 {
                        return Err(throw_err(&ctx, "memWriteU16 数值必须为安全整数"));
                    }
                    let raw = (v as i64) as u16;
                    with_uc(&ctx, &host, emu_id, |uc| {
                        uc.mem_write(a, &raw.to_le_bytes())
                            .map_err(|e| throw_err(&ctx, format!("mem_write 失败: {e:?}")))?;
                        Ok(())
                    })
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "memReadU32",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize, addr: f64| -> rquickjs::Result<f64> {
                    with_uc(&ctx, &host, emu_id, |uc| {
                        let mut b = [0u8; 4];
                        uc.mem_read(addr as u64, &mut b)
                            .map_err(|e| throw_err(&ctx, format!("mem_read 失败: {e:?}")))?;
                        Ok(f64::from(u32::from_le_bytes(b)))
                    })
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "memWriteU32",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize, addr: f64, v: f64| -> rquickjs::Result<()> {
                    let raw = (v as i64) as u32;
                    with_uc(&ctx, &host, emu_id, |uc| {
                        uc.mem_write(addr as u64, &raw.to_le_bytes())
                            .map_err(|e| throw_err(&ctx, format!("mem_write 失败: {e:?}")))?;
                        Ok(())
                    })
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "memReadU64",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize, addr: f64| -> rquickjs::Result<BigInt<'js>> {
                    let val = with_uc(&ctx, &host, emu_id, |uc| {
                        let mut b = [0u8; 8];
                        uc.mem_read(addr as u64, &mut b)
                            .map_err(|e| throw_err(&ctx, format!("mem_read 失败: {e:?}")))?;
                        Ok(u64::from_le_bytes(b))
                    })?;
                    BigInt::from_u64(ctx.clone(), val)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "memWriteU64",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      addr: f64,
                      v: BigInt<'js>|
                      -> rquickjs::Result<()> {
                    let raw = v.to_i64().unwrap_or(0) as u64;
                    with_uc(&ctx, &host, emu_id, |uc| {
                        uc.mem_write(addr as u64, &raw.to_le_bytes())
                            .map_err(|e| throw_err(&ctx, format!("mem_write 失败: {e:?}")))?;
                        Ok(())
                    })
                },
            )?,
        )?;
    }

    // V2: memScan(emuId, start, len, pattern) -> number[]
    {
        let host = Rc::clone(host);
        native.set(
            "memScan",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>,
                      emu_id: usize,
                      start: f64,
                      len: f64,
                      pattern: String|
                      -> rquickjs::Result<Vec<f64>> {
                    let pat = parse_hex_pattern(&pattern).map_err(|e| throw_err(&ctx, e))?;
                    with_uc(&ctx, &host, emu_id, |uc| {
                        let hits = scan_memory(uc, start as u64, len.max(0.0) as u64, &pat);
                        Ok(hits.into_iter().map(|a| a as f64).collect())
                    })
                },
            )?,
        )?;
    }

    // V2: memPatch(emuId, addr, bytes) -> writtenLen
    {
        let host = Rc::clone(host);
        native.set(
            "memPatch",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      addr: f64,
                      bytes: TypedArray<'js, u8>|
                      -> rquickjs::Result<usize> {
                    let slice = bytes.as_bytes().unwrap_or(&[]);
                    with_uc(&ctx, &host, emu_id, |uc| {
                        if !slice.is_empty() {
                            let a = addr as u64;
                            uc.mem_write(a, slice)
                                .map_err(|e| throw_err(&ctx, format!("memPatch 失败: {e:?}")))?;
                            let _ = uc.flush_cache(a, a.saturating_add(slice.len() as u64));
                            uc.get_data_mut()
                                .invalidate_all_tracer_insn_range(a, slice.len());
                        }
                        Ok(slice.len())
                    })
                },
            )?,
        )?;
    }

    // V2: memNop(emuId, addr, count) -> writtenBytes
    {
        let host = Rc::clone(host);
        native.set(
            "memNop",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>,
                      emu_id: usize,
                      addr: f64,
                      count: usize|
                      -> rquickjs::Result<usize> {
                    let bytes = encode_arm64_nop(count.max(1));
                    with_uc(&ctx, &host, emu_id, |uc| {
                        let a = addr as u64;
                        uc.mem_write(a, &bytes)
                            .map_err(|e| throw_err(&ctx, format!("memNop 失败: {e:?}")))?;
                        let _ = uc.flush_cache(a, a.saturating_add(bytes.len() as u64));
                        uc.get_data_mut()
                            .invalidate_all_tracer_insn_range(a, bytes.len());
                        Ok(bytes.len())
                    })
                },
            )?,
        )?;
    }

    // V2: memRet(emuId, addr, hasVal, val) -> writtenBytes
    {
        let host = Rc::clone(host);
        native.set(
            "memRet",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>,
                      emu_id: usize,
                      addr: f64,
                      has_val: bool,
                      val: Value<'_>|
                      -> rquickjs::Result<usize> {
                    let retval = if has_val {
                        Some(js_val_to_u64(&ctx, &val)? as i64)
                    } else {
                        None
                    };
                    let bytes = encode_arm64_ret(retval);
                    with_uc(&ctx, &host, emu_id, |uc| {
                        let a = addr as u64;
                        uc.mem_write(a, &bytes)
                            .map_err(|e| throw_err(&ctx, format!("memRet 失败: {e:?}")))?;
                        let _ = uc.flush_cache(a, a.saturating_add(bytes.len() as u64));
                        uc.get_data_mut()
                            .invalidate_all_tracer_insn_range(a, bytes.len());
                        Ok(bytes.len())
                    })
                },
            )?,
        )?;
    }

    // good64: asmEncode(source, pc) -> Uint8Array
    {
        native.set(
            "asmEncode",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      source: String,
                      pc: Value<'js>|
                      -> rquickjs::Result<TypedArray<'js, u8>> {
                    let base_pc = js_addr_to_u64_strict(&ctx, &pc)?;
                    let bytes = crate::good64::assemble(&source, base_pc)
                        .map_err(|e| throw_err(&ctx, format!("good64 汇编失败: {e}")))?;
                    TypedArray::new(ctx.clone(), bytes)
                },
            )?,
        )?;
    }

    // bad64: asmDisasm(bytesOrHex, pc) -> Array<{ addr, addrHex, word, asm }>
    {
        native.set(
            "asmDisasm",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      input: Value<'js>,
                      pc: Value<'js>|
                      -> rquickjs::Result<Array<'js>> {
                    let base_pc = js_addr_to_u64_strict(&ctx, &pc)?;
                    let raw = js_bytes_or_hex_to_vec(&ctx, &input, "disasm")?;
                    disasm_bytes_to_js(&ctx, &raw, base_pc)
                },
            )?,
        )?;
    }

    // good64: asmRelocate(bytes, oldPc, newPc) -> Uint8Array
    {
        native.set(
            "asmRelocate",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      bytes: TypedArray<'js, u8>,
                      old_pc: Value<'js>,
                      new_pc: Value<'js>|
                      -> rquickjs::Result<TypedArray<'js, u8>> {
                    let old_p = js_addr_to_u64_strict(&ctx, &old_pc)?;
                    let new_p = js_addr_to_u64_strict(&ctx, &new_pc)?;
                    let slice = bytes.as_bytes().ok_or_else(|| {
                        throw_err(&ctx, "asmRelocate: Uint8Array 缓冲区已分离".to_string())
                    })?;
                    let relocated = crate::good64::relocate_instructions(slice, old_p, new_p)
                        .map_err(|e| throw_err(&ctx, format!("good64 重定位失败: {e}")))?;
                    TypedArray::new(ctx.clone(), relocated)
                },
            )?,
        )?;
    }

    // good64: memPatchAsm(emuId, addr, source) -> writtenBytes
    {
        let host = Rc::clone(host);
        native.set(
            "memPatchAsm",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      addr: Value<'js>,
                      source: String|
                      -> rquickjs::Result<usize> {
                    let a = js_addr_to_u64_strict(&ctx, &addr)?;
                    let bytes = crate::good64::assemble(&source, a)
                        .map_err(|e| throw_err(&ctx, format!("good64 汇编失败: {e}")))?;
                    with_uc(&ctx, &host, emu_id, |uc| {
                        if !bytes.is_empty() {
                            uc.mem_write(a, &bytes).map_err(|e| {
                                throw_err(&ctx, format!("memPatchAsm 写入失败: {e:?}"))
                            })?;
                            let _ = uc.flush_cache(a, a.saturating_add(bytes.len() as u64));
                            uc.get_data_mut()
                                .invalidate_all_tracer_insn_range(a, bytes.len());
                        }
                        Ok(bytes.len())
                    })
                },
            )?,
        )?;
    }

    // good64: memInlineJump(emuId, fromAddr, targetAddr) -> writtenBytes (4B B or 16B LDR+BR)
    {
        let host = Rc::clone(host);
        native.set(
            "memInlineJump",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      from_addr: Value<'js>,
                      target_addr: Value<'js>|
                      -> rquickjs::Result<usize> {
                    let from = js_addr_to_u64_strict(&ctx, &from_addr)?;
                    let target = js_addr_to_u64_strict(&ctx, &target_addr)?;
                    if (from & 3) != 0 || (target & 3) != 0 {
                        return Err(throw_err(
                            &ctx,
                            format!(
                                "memInlineJump 地址必须 4 字节对齐: from=0x{from:x}, target=0x{target:x}"
                            ),
                        ));
                    }
                    let bytes = crate::good64::encode_branch_trampoline(from, target);
                    with_uc(&ctx, &host, emu_id, |uc| {
                        uc.mem_write(from, &bytes).map_err(|e| {
                            throw_err(&ctx, format!("memInlineJump 写入失败: {e:?}"))
                        })?;
                        let _ = uc.flush_cache(from, from.saturating_add(bytes.len() as u64));
                        uc.get_data_mut()
                            .invalidate_all_tracer_insn_range(from, bytes.len());
                        Ok(bytes.len())
                    })
                },
            )?,
        )?;
    }

    // ---- V2: CPU 寄存器 & 仿真控制 ----
    {
        let host = Rc::clone(host);
        native.set(
            "regGet",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize, name: String| -> rquickjs::Result<f64> {
                    let reg = parse_reg_name(&name)
                        .ok_or_else(|| throw_err(&ctx, format!("未知寄存器: {name}")))?;
                    with_uc(&ctx, &host, emu_id, |uc| {
                        let v = uc
                            .reg_read(reg)
                            .map_err(|e| throw_err(&ctx, format!("reg_read 失败: {e:?}")))?;
                        Ok(v as f64)
                    })
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "regGetBigInt",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      name: String|
                      -> rquickjs::Result<BigInt<'js>> {
                    let reg = parse_reg_name(&name)
                        .ok_or_else(|| throw_err(&ctx, format!("未知寄存器: {name}")))?;
                    let val = with_uc(&ctx, &host, emu_id, |uc| {
                        uc.reg_read(reg)
                            .map_err(|e| throw_err(&ctx, format!("reg_read 失败: {e:?}")))
                    })?;
                    BigInt::from_u64(ctx.clone(), val)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "regSet",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>,
                      emu_id: usize,
                      name: String,
                      val: Value<'_>|
                      -> rquickjs::Result<()> {
                    let reg = parse_reg_name(&name)
                        .ok_or_else(|| throw_err(&ctx, format!("未知寄存器: {name}")))?;
                    let raw = js_val_to_u64(&ctx, &val)?;
                    with_uc(&ctx, &host, emu_id, |uc| {
                        uc.reg_write(reg, raw)
                            .map_err(|e| throw_err(&ctx, format!("reg_write 失败: {e:?}")))?;
                        Ok(())
                    })
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        native.set(
            "regDump",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, emu_id: usize| -> rquickjs::Result<Object<'js>> {
                    let pairs = with_uc(&ctx, &host, emu_id, |uc| Ok(dump_regs(uc)))?;
                    let obj = Object::new(ctx.clone())?;
                    for (name, val) in pairs {
                        obj.set(name, val as f64)?;
                    }
                    Ok(obj)
                },
            )?,
        )?;
    }

    // ---- V2: Native Hooks (code / mem / replace / attach / syscall / detach) ----
    // 全部使用 handles_table + with_uc，允许在 Hook 回调内安全重入增删 Hook（不会触发 RefCell already borrowed）
    {
        let host = Rc::clone(host);
        let handles_table = Rc::clone(handles_table);
        native.set(
            "hookCode",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      begin_val: Value<'js>,
                      end_val: Value<'js>,
                      max_hits: f64,
                      func: Function<'js>|
                      -> rquickjs::Result<usize> {
                    let begin = js_addr_to_u64_strict(&ctx, &begin_val)?;
                    let end = js_addr_to_u64_strict(&ctx, &end_val)?;
                    if begin > end {
                        return Err(throw_err(
                            &ctx,
                            format!("hook.code 区间非法: begin(0x{begin:x}) > end(0x{end:x})"),
                        ));
                    }
                    let persistent = Persistent::save(&ctx, func);
                    let limit = if max_hits < 0.0 {
                        None
                    } else {
                        Some(require_nonneg_int(&ctx, max_hits, "maxHits")?)
                    };
                    let handles = get_emu_handles(&ctx, &handles_table, emu_id)?;
                    with_unicorn_only(&ctx, &host, emu_id, "hook.code", |uc| {
                        handles
                            .native_hooks
                            .borrow_mut()
                            .add_code_hook(emu_id, uc, begin, end, limit, persistent)
                            .map_err(|e| throw_err(&ctx, e))
                    })
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        let handles_table = Rc::clone(handles_table);
        native.set(
            "hookMem",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      begin_val: Value<'js>,
                      end_val: Value<'js>,
                      opts: Object<'js>,
                      func: Function<'js>|
                      -> rquickjs::Result<Object<'js>> {
                    let begin = js_addr_to_u64_strict(&ctx, &begin_val)?;
                    let end = js_addr_to_u64_strict(&ctx, &end_val)?;
                    if begin > end {
                        return Err(throw_err(
                            &ctx,
                            format!("hook.mem 地址区间无效: begin(0x{begin:x}) > end(0x{end:x})"),
                        ));
                    }
                    let read: bool = opts.get("read").unwrap_or(true);
                    let write: bool = opts.get("write").unwrap_or(true);
                    let big_int: bool = opts.get("bigInt").unwrap_or(false);
                    let filter_val: Option<u64> = match opts.get::<_, Value<'js>>("value") {
                        Ok(v) if !v.is_undefined() && !v.is_null() => {
                            Some(js_addr_to_u64_strict(&ctx, &v)?)
                        }
                        _ => None,
                    };
                    let filter_size: Option<usize> = match opts.get::<_, Value<'js>>("size") {
                        Ok(v) if !v.is_undefined() && !v.is_null() => {
                            Some(js_addr_to_u64_strict(&ctx, &v)? as usize)
                        }
                        _ => None,
                    };
                    let filter_pc_range: Option<(u64, u64)> =
                        match opts.get::<_, Value<'js>>("pcRange") {
                            Ok(v) if !v.is_undefined() && !v.is_null() => {
                                let arr = v.into_array().ok_or_else(|| {
                                    throw_err(&ctx, "hook.mem pcRange 必须为 [lo, hi] 数组")
                                })?;
                                if arr.len() < 2 {
                                    return Err(throw_err(
                                        &ctx,
                                        "hook.mem pcRange 必须包含至少 2 个元素 [lo, hi]",
                                    ));
                                }
                                let lo_v: Value<'js> = arr.get(0)?;
                                let hi_v: Value<'js> = arr.get(1)?;
                                let pc_lo = js_addr_to_u64_strict(&ctx, &lo_v)?;
                                let pc_hi = js_addr_to_u64_strict(&ctx, &hi_v)?;
                                if pc_lo > pc_hi {
                                    return Err(throw_err(
                                        &ctx,
                                        format!(
                                        "hook.mem pcRange 无效: lo(0x{pc_lo:x}) > hi(0x{pc_hi:x})"
                                    ),
                                    ));
                                }
                                Some((pc_lo, pc_hi))
                            }
                            _ => None,
                        };
                    let filter = super::super::hooks::MemHookFilter {
                        value: filter_val,
                        size: filter_size,
                        pc_range: filter_pc_range,
                        big_int,
                    };
                    let persistent = Persistent::save(&ctx, func);
                    let handles = get_emu_handles(&ctx, &handles_table, emu_id)?;
                    let (id, unmapped) =
                        with_unicorn_only(&ctx, &host, emu_id, "hook.mem", |uc| {
                            handles
                                .native_hooks
                                .borrow_mut()
                                .add_mem_hook(
                                    emu_id, uc, begin, end, read, write, filter, persistent,
                                )
                                .map_err(|e| throw_err(&ctx, e))
                        })?;
                    let out = Object::new(ctx.clone())?;
                    out.set("id", id)?;
                    out.set("unmapped", unmapped)?;
                    Ok(out)
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        let handles_table = Rc::clone(handles_table);
        native.set(
            "hookReplace",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      addr: f64,
                      func: Function<'js>|
                      -> rquickjs::Result<usize> {
                    let persistent = Persistent::save(&ctx, func);
                    let handles = get_emu_handles(&ctx, &handles_table, emu_id)?;
                    with_unicorn_only(&ctx, &host, emu_id, "hook.replace", |uc| {
                        handles
                            .native_hooks
                            .borrow_mut()
                            .add_replace_hook(emu_id, uc, addr as u64, persistent)
                            .map_err(|e| throw_err(&ctx, e))
                    })
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        let handles_table = Rc::clone(handles_table);
        native.set(
            "hookAttach",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      addr: f64,
                      on_enter: Value<'js>,
                      on_leave: Value<'js>|
                      -> rquickjs::Result<usize> {
                    let enter_fn = if on_enter.is_function() {
                        Some(Persistent::save(
                            &ctx,
                            on_enter
                                .into_function()
                                .ok_or_else(|| throw_err(&ctx, "onEnter 不是函数"))?,
                        ))
                    } else {
                        None
                    };
                    let leave_fn = if on_leave.is_function() {
                        Some(Persistent::save(
                            &ctx,
                            on_leave
                                .into_function()
                                .ok_or_else(|| throw_err(&ctx, "onLeave 不是函数"))?,
                        ))
                    } else {
                        None
                    };
                    let handles = get_emu_handles(&ctx, &handles_table, emu_id)?;
                    with_unicorn_only(&ctx, &host, emu_id, "hook.attach", |uc| {
                        handles
                            .native_hooks
                            .borrow_mut()
                            .add_attach_hook(emu_id, uc, addr as u64, enter_fn, leave_fn)
                            .map_err(|e| throw_err(&ctx, e))
                    })
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        let handles_table = Rc::clone(handles_table);
        native.set(
            "hookSyscall",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      emu_id: usize,
                      nr: f64,
                      func: Function<'js>|
                      -> rquickjs::Result<usize> {
                    let persistent = Persistent::save(&ctx, func);
                    let key = if nr < 0.0 {
                        SYSCALL_WILDCARD
                    } else {
                        nr as u64
                    };
                    let handles = get_emu_handles(&ctx, &handles_table, emu_id)?;
                    with_unicorn_only(&ctx, &host, emu_id, "hook.syscall", |uc| {
                        Ok(handles
                            .native_hooks
                            .borrow_mut()
                            .add_syscall_hook(emu_id, uc, key, persistent))
                    })
                },
            )?,
        )?;
    }

    {
        let host = Rc::clone(host);
        let handles_table = Rc::clone(handles_table);
        native.set(
            "hookDetach",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'_>, emu_id: usize, hook_id: usize| -> rquickjs::Result<bool> {
                    let handles = get_emu_handles(&ctx, &handles_table, emu_id)?;
                    with_unicorn_only(&ctx, &host, emu_id, "hook.detach", |uc| {
                        Ok(handles.native_hooks.borrow_mut().detach(hook_id, uc))
                    })
                },
            )?,
        )?;
    }

    Ok(())
}
