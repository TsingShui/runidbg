use std::ffi::c_void;

use unicorn_engine::hook::sys::{uc_error, uc_mem_read};
use unicorn_engine::unicorn_const::{HookType, MemType};
use unicorn_engine::{UcHookId, Unicorn};

use crate::error::EmuResult;
use crate::tracer::record::TraceLevel;

use super::arm64_write_mask::MemCheckMode;
use super::tracer::{uc_read_pc, BinaryTracer};

/// 将 BinaryTracer 挂载为 Unicorn 指令级 Code Hook
pub fn attach_code_hook<'a, D, F>(
    uc: &mut Unicorn<'a, D>,
    begin: u64,
    end: u64,
    get_tracer: F,
) -> EmuResult<UcHookId>
where
    F: FnMut(&mut D) -> &mut BinaryTracer + 'a,
{
    attach_code_hook_with_active(uc, begin, end, true, get_tracer)
}

/// 内部挂载函数：允许指定初始激活态，避免 `set_tracer_with_active(..., false)` 瞬态闪现 `active = true`
pub(crate) fn attach_code_hook_with_active<'a, D, F>(
    uc: &mut Unicorn<'a, D>,
    begin: u64,
    end: u64,
    initial_active: bool,
    mut get_tracer: F,
) -> EmuResult<UcHookId>
where
    F: FnMut(&mut D) -> &mut BinaryTracer + 'a,
{
    let hook_ranges = if (begin == 0 && end == u64::MAX) || begin > end {
        Vec::new()
    } else {
        vec![(begin, end)]
    };
    get_tracer(uc.get_data_mut()).reset_hook_state_for_attach(initial_active, hook_ranges);
    attach_code_hook_range_raw(uc, begin, end, get_tracer)
}

/// 内部辅助：在不重置 Tracer 状态/代际的前提下挂载单个 `[begin, end]` Unicorn Code Hook
/// （供多区间窄化挂载使用）
pub(crate) fn attach_code_hook_range_raw<'a, D, F>(
    uc: &mut Unicorn<'a, D>,
    begin: u64,
    end: u64,
    mut get_tracer: F,
) -> EmuResult<UcHookId>
where
    F: FnMut(&mut D) -> &mut BinaryTracer + 'a,
{
    let hook_id = uc.add_code_hook(begin, end, move |uc, addr, size| {
        let handle = uc.get_handle();
        let tracer = get_tracer(uc.get_data_mut());
        tracer.on_unicorn_code(handle, addr, size);
    })?;

    Ok(hook_id)
}

/// 内部辅助：为 `TraceLevel::Fast` 挂载单个 `[begin, end]` Unicorn 基本块 Hook (`UC_HOOK_BLOCK`)
pub(crate) fn attach_block_hook_range_raw<'a, D, F>(
    uc: &mut Unicorn<'a, D>,
    begin: u64,
    end: u64,
    mut get_tracer: F,
) -> EmuResult<UcHookId>
where
    F: FnMut(&mut D) -> &mut BinaryTracer + 'a,
{
    get_tracer(uc.get_data_mut()).ensure_fast_block_cache();
    let hook_id = uc.add_block_hook(begin, end, move |uc, addr, size| {
        let handle = uc.get_handle();
        let tracer = get_tracer(uc.get_data_mut());
        tracer.on_unicorn_block(handle, addr, size);
    })?;

    Ok(hook_id)
}

/// 将精确追踪闭区间列表的起点向下对齐至 4KiB 页边界并合并，确保 `UC_HOOK_BLOCK`
/// （仅检查 `tb->pc`）绝不会漏掉从页首顺序落入非页对齐 `allow_range` 的基本块。
pub(crate) fn widen_ranges_to_page_start_for_block_hook(
    ranges: &[(u64, u64)],
) -> Vec<(u64, u64)> {
    const PAGE_MASK: u64 = !0xFFFu64;
    if ranges.is_empty() {
        return vec![(0, u64::MAX)];
    }
    let mut widened: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for &(b, e) in ranges {
        if (b == 0 && e == u64::MAX) || b > e {
            return vec![(0, u64::MAX)];
        }
        widened.push((b & PAGE_MASK, e));
    }
    widened.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(widened.len());
    let (mut cs, mut ce) = widened[0];
    for (s, e) in widened.into_iter().skip(1) {
        if s <= ce.saturating_add(1) {
            ce = ce.max(e);
        } else {
            merged.push((cs, ce));
            cs = s;
            ce = e;
        }
    }
    merged.push((cs, ce));
    merged
}

/// 将 `TraceFilter::allow_ranges`（半开区间 `[start, end)`）排序合并为互不重叠的 Unicorn 闭区间 `[begin, end - 1]`
pub(crate) fn merge_allow_ranges_for_unicorn(allow_ranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut valid: Vec<(u64, u64)> = allow_ranges
        .iter()
        .copied()
        .filter(|&(s, e)| s < e)
        .collect();
    if valid.is_empty() {
        return Vec::new();
    }
    valid.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(valid.len());
    let (mut cur_s, mut cur_e) = valid[0];
    for (s, e) in valid.into_iter().skip(1) {
        if s <= cur_e {
            cur_e = cur_e.max(e);
        } else {
            merged.push((cur_s, cur_e - 1));
            cur_s = s;
            cur_e = e;
        }
    }
    merged.push((cur_s, cur_e - 1));
    merged
}

/// 为 `TraceLevel::Full` 挂载内存读写 Hook，将访存事件实时写入扩展流 `trace.ext`
pub fn attach_mem_trace_hook<'a, D, F>(
    uc: &mut Unicorn<'a, D>,
    begin: u64,
    end: u64,
    get_tracer: F,
) -> EmuResult<UcHookId>
where
    F: FnMut(&mut D) -> &mut BinaryTracer + 'a,
{
    attach_mem_trace_hook_with_active(uc, begin, end, true, get_tracer)
}

pub(crate) fn attach_mem_trace_hook_with_active<'a, D, F>(
    uc: &mut Unicorn<'a, D>,
    begin: u64,
    end: u64,
    initial_active: bool,
    mut get_tracer: F,
) -> EmuResult<UcHookId>
where
    F: FnMut(&mut D) -> &mut BinaryTracer + 'a,
{
    get_tracer(uc.get_data_mut()).set_active(initial_active);
    let hook_id = uc.add_mem_hook(
        HookType::MEM_READ_AFTER | HookType::MEM_WRITE,
        begin,
        end,
        move |uc, mem_type, addr, size, value| {
            let handle = uc.get_handle();
            let tracer = get_tracer(uc.get_data_mut());
            let is_write = matches!(mem_type, MemType::WRITE);
            // 自修改代码完备性：任意客体写命中已缓存代码边界时 O(1) 失效对应指令槽位
            if is_write {
                tracer.invalidate_insn_range(addr, size);
            }
            let sw_state = tracer.switch.load_state_relaxed();
            if (sw_state & 1) == 0
                || tracer.level != TraceLevel::Full
                || tracer.stats.recorded_insns == 0
                || (sw_state >> 1) != tracer.last_active_epoch
            {
                return true;
            }
            match tracer.last_pc_mem_mode {
                MemCheckMode::Deny => return true,
                MemCheckMode::DirectAllow => {}
                MemCheckMode::CheckPc => {
                    // SAFETY: `handle` 为当前回调有效 `uc_engine*`
                    let cur_pc = unsafe { uc_read_pc(handle) };
                    if cur_pc != tracer.last_pc {
                        return true;
                    }
                }
            }

            if !is_write && size > 8 {
                // Unicorn 偶发单次 16B 读回调时拆分为多条 8B 记录，避免丢失高 8 字节样本；读取失败则中止避免写入假 0
                let capped = size.min(64);
                let mut off = 0usize;
                while off < capped {
                    let chunk = (capped - off).min(8);
                    let mut buf = [0u8; 8];
                    // SAFETY: `handle` 有效，`uc_mem_read` 仅读取客体 RAM
                    let err = unsafe {
                        uc_mem_read(
                            handle,
                            addr.wrapping_add(off as u64),
                            buf.as_mut_ptr().cast::<c_void>(),
                            chunk as u64,
                        )
                    };
                    if err != uc_error::OK {
                        break;
                    }
                    let val = u64::from_le_bytes(buf);
                    tracer.record_mem_access(false, addr.wrapping_add(off as u64), chunk, val);
                    off += chunk;
                }
                return true;
            }
            let mask = match size {
                1 => 0xFFu64,
                2 => 0xFFFFu64,
                4 => 0xFFFF_FFFFu64,
                _ => u64::MAX,
            };
            // `HookType::MEM_READ_AFTER` 直接在 `value` 中传入 `load_memop` 读回结果，
            // 与 `HookType::MEM_WRITE` 统一零 FFI 掩码提取！
            let actual_val = (value as u64) & mask;
            tracer.record_mem_access(is_write, addr, size, actual_val);
            true
        },
    )?;

    Ok(hook_id)
}
