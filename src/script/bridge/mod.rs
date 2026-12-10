mod emu_core;
mod helpers;
mod hooks_mem_asm;
mod jni_dex;
mod offline_analysis;
mod trace_tape_tt;
mod vfs_device;

use std::cell::RefCell;
use std::rc::Rc;

use rquickjs::{Ctx, Object};

use crate::loader::LoadedModule;

use super::hooks::JsNativeHookTable;
use super::jni_bridge::JsHookTable;
use super::{SharedHost, SharedLogSink};

use self::helpers::throw_err;

#[derive(Clone)]
struct EmuSharedHandles {
    jni_hooks: Rc<RefCell<JsHookTable>>,
    native_hooks: Rc<RefCell<JsNativeHookTable>>,
    modules: Rc<RefCell<Vec<Option<LoadedModule>>>>,
}

type SharedHandlesTable = Rc<RefCell<Vec<EmuSharedHandles>>>;

fn get_emu_handles(
    ctx: &Ctx<'_>,
    handles: &SharedHandlesTable,
    emu_id: usize,
) -> rquickjs::Result<EmuSharedHandles> {
    handles
        .borrow()
        .get(emu_id)
        .cloned()
        .ok_or_else(|| throw_err(ctx, "无效的 emuId"))
}

pub(super) fn register_native_bridge<'js>(
    ctx: &Ctx<'js>,
    host: &SharedHost,
    log_sink: &SharedLogSink,
    cli_args: &[String],
) -> rquickjs::Result<()> {
    let globals = ctx.globals();
    let native = Object::new(ctx.clone())?;
    let handles_table: SharedHandlesTable = Rc::new(RefCell::new(Vec::new()));

    emu_core::register_emu_core(
        ctx,
        &globals,
        &native,
        host,
        &handles_table,
        log_sink,
        cli_args,
    )?;
    jni_dex::register_jni_dex(ctx, &native, host, &handles_table)?;
    hooks_mem_asm::register_hooks_mem_asm(ctx, &native, host, &handles_table)?;
    vfs_device::register_vfs_device(ctx, &native, host)?;
    trace_tape_tt::register_trace_tape_tt(ctx, &native, host, &handles_table)?;
    offline_analysis::register_offline_analysis(ctx, &native, host)?;

    globals.set("__native", native)?;
    Ok(())
}
