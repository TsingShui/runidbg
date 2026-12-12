use unicorn_engine::{RegisterARM64, UcHookId, Unicorn};

use crate::backend::{BackendWithData, CpuBackend};
use crate::error::EmuResult;
use crate::memory::MemoryManager;
use crate::os::vfs::VirtualFs;

use super::builtin::{HleBuiltin, TRAMPOLINE_BASE, TRAMPOLINE_SIZE};
use super::table::TrampolineTable;
use super::{hle_dl_vfs, hle_libc, hle_sync, hle_sys, zlib};

pub(super) struct HleCallArgs {
    pub x0: u64,
    pub x1: u64,
    pub x2: u64,
    pub x3: u64,
    pub x4: u64,
    pub x5: u64,
    pub lr: u64,
    pub caller_pc: u64,
}

pub(super) enum HleExecResult {
    /// 按 AAPCS64 将返回值写入 `X0`
    Return(u64),
    /// 已在处理器内部完成上下文切换/跳转/提前退出，不覆写 `X0`
    EarlyReturn,
    /// 不属于当前子域，交由下一个子域处理
    Unhandled(HleBuiltin),
}

/// 按槽位地址分发 HLE 跳板（供 Unicorn Code Hook 与非 Unicorn `SVC #0x1001` 外部陷阱循环共用）
pub fn dispatch_trampoline_slot<B, D, F>(uc: &mut B, slot_addr: u64, get_state: &mut F) -> bool
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut TrampolineTable, &mut MemoryManager, &mut VirtualFs),
{
    let action = {
        let (table, _, _) = get_state(uc.get_data_mut());
        table.lookup(slot_addr)
    };
    let Some(builtin) = action else {
        return false;
    };
    execute_hle_builtin(uc, builtin, get_state);
    true
}

/// 挂载 HLE 跳板区 Code Hook
///
/// 当 Guest 执行 `BLR` / `BR` 跳转到 `TRAMPOLINE_BASE..TRAMPOLINE_BASE + TRAMPOLINE_SIZE` 时，
/// 在执行该槽位的 `RET` 指令前拦截并运行对应的原生 Rust 实现，将结果写入 `X0`。
pub fn attach_trampoline_hook<'a, D, F>(
    uc: &mut Unicorn<'a, D>,
    mut get_state: F,
) -> EmuResult<UcHookId>
where
    F: FnMut(&mut D) -> (&mut TrampolineTable, &mut MemoryManager, &mut VirtualFs) + 'a,
{
    let hook_id = uc.add_code_hook(
        TRAMPOLINE_BASE,
        TRAMPOLINE_BASE + TRAMPOLINE_SIZE,
        move |uc, addr, _size| {
            dispatch_trampoline_slot(uc, addr, &mut get_state);
        },
    )?;

    Ok(hook_id)
}

/// 在 HLE 回调上下文中查询已分配数据符号；若为内置数据符号且尚未延迟重建（例如从旧版 `.rtape` 恢复），按需触发初始化
pub(super) fn lookup_or_init_data_symbol<B, D, F>(
    uc: &mut B,
    get_state: &mut F,
    name: &str,
) -> Option<u64>
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut TrampolineTable, &mut MemoryManager, &mut VirtualFs),
{
    if let Some(addr) = get_state(uc.get_data_mut()).0.get_data_symbol(name) {
        return Some(addr);
    }
    if !TrampolineTable::is_builtin_data_symbol(name) {
        return None;
    }
    let mut tmp_table = std::mem::take(get_state(uc.get_data_mut()).0);
    let mut tmp_mem = std::mem::replace(get_state(uc.get_data_mut()).1, MemoryManager::new(0, 0));
    let res = tmp_table
        .resolve_builtin_data_symbol(uc, &mut tmp_mem, name)
        .ok()
        .flatten();
    let (table_ref, mem_ref, _) = get_state(uc.get_data_mut());
    *table_ref = tmp_table;
    *mem_ref = tmp_mem;
    res
}

/// 执行具体的原生 Rust HLE 逻辑，并按 AAPCS64 将返回值写入 X0
fn execute_hle_builtin<B, D, F>(uc: &mut B, builtin: HleBuiltin, get_state: &mut F)
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut TrampolineTable, &mut MemoryManager, &mut VirtualFs),
{
    let x0 = uc.reg_read(RegisterARM64::X0).unwrap_or(0);
    let x1 = uc.reg_read(RegisterARM64::X1).unwrap_or(0);
    let x2 = uc.reg_read(RegisterARM64::X2).unwrap_or(0);
    let x3 = uc.reg_read(RegisterARM64::X3).unwrap_or(0);
    let x4 = uc.reg_read(RegisterARM64::X4).unwrap_or(0);
    let x5 = uc.reg_read(RegisterARM64::X5).unwrap_or(0);
    let lr = uc.reg_read(RegisterARM64::LR).unwrap_or(0);
    let caller_pc = if lr == crate::cpu::RET_MAGIC_ADDR || lr < 4 {
        0
    } else {
        lr - 4
    };
    // 防御性清空上次可能未消费的 HLE 事件（避免独立调用 dispatch_trampoline_slot 时累积）
    {
        let (tramp, _, _) = get_state(uc.get_data_mut());
        let _ = tramp.drain_hle_events();
    }

    let args = HleCallArgs {
        x0,
        x1,
        x2,
        x3,
        x4,
        x5,
        lr,
        caller_pc,
    };

    let builtin = match hle_libc::try_execute(uc, builtin, &args, get_state) {
        HleExecResult::Return(ret) => {
            let _ = uc.reg_write(RegisterARM64::X0, ret);
            return;
        }
        HleExecResult::EarlyReturn => return,
        HleExecResult::Unhandled(b) => b,
    };
    let builtin = match hle_sys::try_execute(uc, builtin, &args, get_state) {
        HleExecResult::Return(ret) => {
            let _ = uc.reg_write(RegisterARM64::X0, ret);
            return;
        }
        HleExecResult::EarlyReturn => return,
        HleExecResult::Unhandled(b) => b,
    };
    let builtin = match hle_dl_vfs::try_execute(uc, builtin, &args, get_state) {
        HleExecResult::Return(ret) => {
            let _ = uc.reg_write(RegisterARM64::X0, ret);
            return;
        }
        HleExecResult::EarlyReturn => return,
        HleExecResult::Unhandled(b) => b,
    };
    let builtin = match zlib::try_execute(uc, builtin, &args, get_state) {
        HleExecResult::Return(ret) => {
            let _ = uc.reg_write(RegisterARM64::X0, ret);
            return;
        }
        HleExecResult::EarlyReturn => return,
        HleExecResult::Unhandled(b) => b,
    };
    let builtin = match hle_sync::try_execute(uc, builtin, &args, get_state) {
        HleExecResult::Return(ret) => {
            let _ = uc.reg_write(RegisterARM64::X0, ret);
            return;
        }
        HleExecResult::EarlyReturn => return,
        HleExecResult::Unhandled(b) => b,
    };

    let ret: u64 = match builtin {
        HleBuiltin::UnimplementedStub(sym) => {
            let (table, _, vfs) = get_state(uc.get_data_mut());
            vfs.diag().record_missing_hle(&sym);
            let count = {
                let entry = table.unimplemented_hits.entry(sym.clone()).or_insert(0);
                *entry += 1;
                *entry
            };
            if count == 1 {
                vfs.breadcrumbs()
                    .push(format!("[HLE UNIMPL] {sym}(x0=0x{x0:x}, x1=0x{x1:x}) -> 0"));
                tracing::warn!(
                    target: "runidbg::hle",
                    symbol = %sym,
                    x0 = format_args!("0x{x0:x}"),
                    x1 = format_args!("0x{x1:x}"),
                    "调用未实现的外部符号（同符号后续命中自动聚合计数，可在 EnvDiag.missingHle 查看）"
                );
            }
            0
        }
        other => {
            unreachable!("unhandled HleBuiltin variant in dispatch: {other:?}")
        }
    };

    let _ = uc.reg_write(RegisterARM64::X0, ret);
}
