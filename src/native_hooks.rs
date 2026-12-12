use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

use unicorn_engine::{RegisterARM64, UcHookId, Unicorn};

use crate::backend::{BackendWithData, CpuBackend, CpuEngine};
use crate::cpu::RET_MAGIC_ADDR;
use crate::emulator::EmuState;
use crate::error::{EmuError, EmuResult};
use crate::loader::DynamicLinker;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NativeHookTarget {
    Address(u64),
    Symbol {
        library: Option<String>,
        symbol: String,
    },
    Offset {
        library: String,
        offset: u64,
    },
}

#[derive(Debug, Clone)]
pub struct NativeHookInfo {
    pub id: u64,
    pub target: NativeHookTarget,
    pub resolved_addr: Option<u64>,
    pub hits: u64,
    pub has_enter: bool,
    pub has_leave: bool,
}

#[derive(Debug, Clone, Default)]
pub struct NativeHookFrameSnapshot {
    pub hook_id: u64,
    pub lr: u64,
    pub sp: u64,
    pub depth: usize,
    pub slots: BTreeMap<u64, u64>,
}

#[derive(Debug, Clone, Default)]
pub struct NativeHookStateSnapshot {
    pub hits: Vec<(u64, u64)>,
    pub frames: Vec<NativeHookFrameSnapshot>,
}

pub struct NativeHookContext<'a> {
    cpu: &'a mut dyn CpuBackend,
    pc: u64,
    lr: u64,
    sp: u64,
    hits: u64,
    slots: &'a mut BTreeMap<u64, u64>,
}

impl<'a> NativeHookContext<'a> {
    pub fn pc(&self) -> u64 {
        self.pc
    }

    pub fn lr(&self) -> u64 {
        self.lr
    }

    pub fn sp(&self) -> u64 {
        self.sp
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn x(&self, idx: u8) -> EmuResult<u64> {
        self.cpu.reg_read_gpr(idx)
    }

    pub fn set_x(&mut self, idx: u8, val: u64) -> EmuResult<()> {
        self.cpu.reg_write_gpr(idx, val)
    }

    pub fn ret_val(&self) -> EmuResult<u64> {
        self.cpu.reg_read_gpr(0)
    }

    pub fn set_ret_val(&mut self, val: u64) -> EmuResult<()> {
        self.cpu.reg_write_gpr(0, val)
    }

    pub fn read_mem(&self, addr: u64, len: usize) -> EmuResult<Vec<u8>> {
        self.cpu.mem_read_as_vec(addr, len)
    }

    pub fn write_mem(&mut self, addr: u64, bytes: &[u8]) -> EmuResult<()> {
        self.cpu.mem_write(addr, bytes)?;
        if !bytes.is_empty() {
            let _ = self
                .cpu
                .flush_cache(addr, addr.saturating_add(bytes.len() as u64));
        }
        Ok(())
    }

    pub fn read_u32(&self, addr: u64) -> EmuResult<u32> {
        let mut buf = [0u8; 4];
        self.cpu.mem_read(addr, &mut buf)?;
        Ok(u32::from_le_bytes(buf))
    }

    pub fn read_u64(&self, addr: u64) -> EmuResult<u64> {
        let mut buf = [0u8; 8];
        self.cpu.mem_read(addr, &mut buf)?;
        Ok(u64::from_le_bytes(buf))
    }

    pub fn write_u32(&mut self, addr: u64, val: u32) -> EmuResult<()> {
        self.write_mem(addr, &val.to_le_bytes())
    }

    pub fn write_u64(&mut self, addr: u64, val: u64) -> EmuResult<()> {
        self.write_mem(addr, &val.to_le_bytes())
    }

    pub fn read_cstr(&self, addr: u64, max_len: usize) -> EmuResult<String> {
        let mut out = Vec::new();
        for i in 0..max_len {
            let mut b = [0u8; 1];
            self.cpu.mem_read(addr.saturating_add(i as u64), &mut b)?;
            if b[0] == 0 {
                break;
            }
            out.push(b[0]);
        }
        Ok(String::from_utf8_lossy(&out).into_owned())
    }

    pub fn get_slot(&self, key: u64) -> Option<u64> {
        self.slots.get(&key).copied()
    }

    pub fn set_slot(&mut self, key: u64, val: u64) {
        self.slots.insert(key, val);
    }
}

pub type NativeHookFn = Box<dyn FnMut(&mut NativeHookContext<'_>) + Send>;

pub struct NativeHookSpec {
    pub target: NativeHookTarget,
    pub on_enter: Option<NativeHookFn>,
    pub on_leave: Option<NativeHookFn>,
}

struct ActiveFrame {
    seq: u64,
    lr: u64,
    sp: u64,
    depth: usize,
    slots: BTreeMap<u64, u64>,
}

struct NativeHookEntry {
    id: u64,
    target: NativeHookTarget,
    resolved_addr: Option<u64>,
    entry_uc_id: Option<UcHookId>,
    hits: u64,
    has_enter: bool,
    has_leave: bool,
    on_enter: Option<NativeHookFn>,
    on_leave: Option<NativeHookFn>,
    frames: Vec<ActiveFrame>,
    lr_hooks: HashMap<u64, UcHookId>,
    next_seq: u64,
}

fn flush_tb_page(uc: &mut Unicorn<'_, EmuState>, addr: u64) {
    let page_start = addr & !0xFFF;
    let page_end = page_start.saturating_add(0x1000);
    let _ = uc.ctl_remove_cache(page_start, page_end);
    uc.get_data_mut().invalidate_all_tracer_insn_range(addr, 4);
}

fn resolve_target(
    target: &NativeHookTarget,
    linker: &DynamicLinker,
    engine: &CpuEngine<EmuState>,
) -> EmuResult<Option<u64>> {
    match target {
        NativeHookTarget::Address(addr) => {
            if *addr == 0 {
                return Err(EmuError::Backend(
                    "native hook address cannot be 0".to_string(),
                ));
            }
            let mut probe = [0u8; 4];
            engine.mem_read(*addr, &mut probe)?;
            Ok(Some(*addr))
        }
        NativeHookTarget::Symbol {
            library: Some(lib),
            symbol,
        } => {
            if let Some(m) = linker.get_module(lib) {
                let addr = m.find_symbol(symbol)?;
                Ok(Some(addr))
            } else {
                Ok(None)
            }
        }
        NativeHookTarget::Symbol {
            library: None,
            symbol,
        } => {
            for name in linker.load_order() {
                if let Some(m) = linker.get_module(name) {
                    if let Ok(addr) = m.find_symbol(symbol) {
                        return Ok(Some(addr));
                    }
                }
            }
            if let Some(addr) = engine.get_data().trampolines.get_addr(symbol) {
                return Ok(Some(addr));
            }
            Err(EmuError::SymbolNotFound(symbol.clone()))
        }
        NativeHookTarget::Offset { library, offset } => {
            if let Some(m) = linker.get_module(library) {
                if *offset >= m.image_size {
                    return Err(EmuError::Backend(format!(
                        "native hook offset 0x{offset:x} out of bounds for `{library}` (size=0x{:x})",
                        m.image_size
                    )));
                }
                Ok(Some(m.base_addr.saturating_add(*offset)))
            } else {
                Ok(None)
            }
        }
    }
}

fn attach_lr_hook<'a>(
    uc: &mut Unicorn<'a, EmuState>,
    entry_ref: &Rc<RefCell<NativeHookEntry>>,
    lr: u64,
) -> EmuResult<UcHookId> {
    let leave_ref = Rc::clone(entry_ref);
    let lr_uc_id = uc.add_code_hook(lr, lr, move |uc, ret_pc, _sz| {
        if uc.get_data().tt_stopped_at_pc {
            return;
        }
        let cur_sp = uc.reg_read(RegisterARM64::SP).unwrap_or(0);
        let cur_depth = uc.get_data().active_call_depth;
        let popped = {
            let mut st = leave_ref.borrow_mut();
            if let Some(pos) = st
                .frames
                .iter()
                .rposition(|f| f.lr == ret_pc && f.depth == cur_depth && cur_sp >= f.sp)
            {
                let frame = st.frames.remove(pos);
                let leave_fn = st.on_leave.take();
                let still_needed = st.frames.iter().any(|f| f.lr == ret_pc);
                let remove_hook = if !still_needed {
                    st.lr_hooks.remove(&ret_pc)
                } else {
                    None
                };
                Some((frame, leave_fn, st.hits, remove_hook))
            } else {
                None
            }
        };

        if let Some((mut frame, leave_fn, hits, remove_hook)) = popped {
            if let Some(hid) = remove_hook {
                let _ = uc.remove_hook(hid);
            }
            if let Some(mut func) = leave_fn {
                let split_tb = {
                    let handle = uc.get_handle();
                    uc.get_data_mut()
                        .tracer
                        .pause_pending_at_code_hook(handle, ret_pc)
                };
                {
                    let mut ctx = NativeHookContext {
                        cpu: uc,
                        pc: ret_pc,
                        lr: frame.lr,
                        sp: cur_sp,
                        hits,
                        slots: &mut frame.slots,
                    };
                    func(&mut ctx);
                }
                {
                    let handle = uc.get_handle();
                    let d = uc.get_data_mut();
                    let stopped = d.manual_stop || d.vfs.stop_requested;
                    d.tracer
                        .resume_pending_after_code_hook(handle, ret_pc, split_tb, stopped);
                    d.tracer.mark_regs_dirty();
                }
                let mut st = leave_ref.borrow_mut();
                if st.on_leave.is_none() {
                    st.on_leave = Some(func);
                }
            }
        }
    })?;
    Ok(lr_uc_id)
}

fn attach_entry_hook(
    uc: &mut Unicorn<'static, EmuState>,
    entry_ref: &Rc<RefCell<NativeHookEntry>>,
    addr: u64,
) -> EmuResult<()> {
    let mut probe = [0u8; 4];
    uc.mem_read(addr, &mut probe)?;
    let state_ref = Rc::clone(entry_ref);
    let uc_id = uc.add_code_hook(addr, addr, move |uc, pc, _size| {
        if uc.get_data().tt_stopped_at_pc {
            return;
        }
        let lr = uc.reg_read(RegisterARM64::LR).unwrap_or(0);
        let sp = uc.reg_read(RegisterARM64::SP).unwrap_or(0);
        let depth = uc.get_data().active_call_depth;
        let (hits, has_leave, enter_fn) = {
            let mut st = state_ref.borrow_mut();
            st.hits = st.hits.saturating_add(1);
            (st.hits, st.has_leave, st.on_enter.take())
        };
        let mut slots = BTreeMap::new();
        if let Some(mut func) = enter_fn {
            let split_tb = {
                let handle = uc.get_handle();
                uc.get_data_mut()
                    .tracer
                    .pause_pending_at_code_hook(handle, pc)
            };
            {
                let mut ctx = NativeHookContext {
                    cpu: uc,
                    pc,
                    lr,
                    sp,
                    hits,
                    slots: &mut slots,
                };
                func(&mut ctx);
            }
            {
                let handle = uc.get_handle();
                let d = uc.get_data_mut();
                let stopped = d.manual_stop || d.vfs.stop_requested;
                d.tracer
                    .resume_pending_after_code_hook(handle, pc, split_tb, stopped);
                d.tracer.mark_regs_dirty();
            }
            let mut st = state_ref.borrow_mut();
            if st.on_enter.is_none() {
                st.on_enter = Some(func);
            }
        }
        if has_leave && lr != 0 {
            let need_lr_hook = {
                let mut st = state_ref.borrow_mut();
                let seq = st.next_seq;
                st.next_seq = st.next_seq.saturating_add(1);
                st.frames.push(ActiveFrame {
                    seq,
                    lr,
                    sp,
                    depth,
                    slots,
                });
                lr != RET_MAGIC_ADDR && !st.lr_hooks.contains_key(&lr)
            };
            if need_lr_hook {
                if let Ok(lr_uc_id) = attach_lr_hook(uc, &state_ref, lr) {
                    state_ref.borrow_mut().lr_hooks.insert(lr, lr_uc_id);
                    flush_tb_page(uc, lr);
                }
            }
        }
    })?;
    flush_tb_page(uc, addr);
    let mut st = entry_ref.borrow_mut();
    st.entry_uc_id = Some(uc_id);
    st.resolved_addr = Some(addr);
    Ok(())
}

fn detach_entry_hooks(uc: &mut Unicorn<'static, EmuState>, st: &mut NativeHookEntry) {
    if let Some(id) = st.entry_uc_id.take() {
        let _ = uc.remove_hook(id);
    }
    if let Some(addr) = st.resolved_addr.take() {
        flush_tb_page(uc, addr);
    }
    for (lr, hid) in st.lr_hooks.drain() {
        let _ = uc.remove_hook(hid);
        flush_tb_page(uc, lr);
    }
    st.frames.clear();
}

pub(crate) struct NativeHookManager {
    next_id: u64,
    hooks: Vec<Rc<RefCell<NativeHookEntry>>>,
}

impl Default for NativeHookManager {
    fn default() -> Self {
        Self::new()
    }
}

impl NativeHookManager {
    pub(crate) fn new() -> Self {
        Self {
            next_id: 1,
            hooks: Vec::new(),
        }
    }

    pub(crate) fn add_hook(
        &mut self,
        engine: &mut CpuEngine<EmuState>,
        linker: &DynamicLinker,
        spec: NativeHookSpec,
    ) -> EmuResult<u64> {
        if !engine.kind().supports_native_hooks() {
            return Err(EmuError::Backend(format!(
                "native hooks require unicorn backend, active backend is {}",
                engine.kind()
            )));
        }
        let resolved_addr = resolve_target(&spec.target, linker, engine)?;
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        let entry = Rc::new(RefCell::new(NativeHookEntry {
            id,
            target: spec.target,
            resolved_addr,
            entry_uc_id: None,
            hits: 0,
            has_enter: spec.on_enter.is_some(),
            has_leave: spec.on_leave.is_some(),
            on_enter: spec.on_enter,
            on_leave: spec.on_leave,
            frames: Vec::new(),
            lr_hooks: HashMap::new(),
            next_seq: 1,
        }));
        if let Some(addr) = resolved_addr {
            let uc = engine.as_unicorn_mut().expect("unicorn backend");
            attach_entry_hook(uc, &entry, addr)?;
        }
        self.hooks.push(entry);
        Ok(id)
    }

    pub(crate) fn remove_hook(&mut self, engine: &mut CpuEngine<EmuState>, id: u64) -> bool {
        let Some(pos) = self.hooks.iter().position(|h| h.borrow().id == id) else {
            return false;
        };
        let entry = self.hooks.remove(pos);
        if let Some(uc) = engine.as_unicorn_mut() {
            detach_entry_hooks(uc, &mut entry.borrow_mut());
        }
        true
    }

    pub(crate) fn clear(&mut self, engine: &mut CpuEngine<EmuState>) {
        if let Some(uc) = engine.as_unicorn_mut() {
            for entry in self.hooks.drain(..) {
                detach_entry_hooks(uc, &mut entry.borrow_mut());
            }
        } else {
            self.hooks.clear();
        }
    }

    pub(crate) fn list(&self) -> Vec<NativeHookInfo> {
        self.hooks
            .iter()
            .map(|h| {
                let st = h.borrow();
                NativeHookInfo {
                    id: st.id,
                    target: st.target.clone(),
                    resolved_addr: st.resolved_addr,
                    hits: st.hits,
                    has_enter: st.has_enter,
                    has_leave: st.has_leave,
                }
            })
            .collect()
    }

    pub(crate) fn hook_hits(&self, id: u64) -> Option<u64> {
        self.hooks
            .iter()
            .find(|h| h.borrow().id == id)
            .map(|h| h.borrow().hits)
    }

    pub(crate) fn resolve_pending_for_linker(
        &mut self,
        engine: &mut CpuEngine<EmuState>,
        linker: &DynamicLinker,
    ) -> EmuResult<()> {
        let Some(uc) = engine.as_unicorn_mut() else {
            return Ok(());
        };
        for entry in &self.hooks {
            let (already, target) = {
                let st = entry.borrow();
                (st.resolved_addr.is_some(), st.target.clone())
            };
            if already {
                continue;
            }
            let new_addr = match &target {
                NativeHookTarget::Symbol {
                    library: Some(lib),
                    symbol,
                } => linker
                    .get_module(lib)
                    .and_then(|m| m.find_symbol(symbol).ok()),
                NativeHookTarget::Offset { library, offset } => linker
                    .get_module(library)
                    .filter(|m| *offset < m.image_size)
                    .map(|m| m.base_addr.saturating_add(*offset)),
                _ => None,
            };
            if let Some(addr) = new_addr {
                attach_entry_hook(uc, entry, addr)?;
            }
        }
        Ok(())
    }

    pub(crate) fn rebind_after_restore(
        &mut self,
        engine: &mut CpuEngine<EmuState>,
        linker: &DynamicLinker,
    ) -> EmuResult<()> {
        let Some(uc) = engine.as_unicorn_mut() else {
            return Ok(());
        };
        for entry in &self.hooks {
            let (cur_addr, target) = {
                let mut st = entry.borrow_mut();
                for (lr, hid) in st.lr_hooks.drain() {
                    let _ = uc.remove_hook(hid);
                    flush_tb_page(uc, lr);
                }
                st.frames.clear();
                (st.resolved_addr, st.target.clone())
            };
            let next_addr = match &target {
                NativeHookTarget::Address(addr) => Some(*addr),
                NativeHookTarget::Symbol {
                    library: Some(lib),
                    symbol,
                } => linker
                    .get_module(lib)
                    .and_then(|m| m.find_symbol(symbol).ok()),
                NativeHookTarget::Symbol {
                    library: None,
                    symbol,
                } => {
                    let mut found = None;
                    for name in linker.load_order() {
                        if let Some(m) = linker.get_module(name) {
                            if let Ok(addr) = m.find_symbol(symbol) {
                                found = Some(addr);
                                break;
                            }
                        }
                    }
                    found.or_else(|| uc.get_data().trampolines.get_addr(symbol))
                }
                NativeHookTarget::Offset { library, offset } => linker
                    .get_module(library)
                    .filter(|m| *offset < m.image_size)
                    .map(|m| m.base_addr.saturating_add(*offset)),
            };
            if cur_addr != next_addr {
                {
                    let mut st = entry.borrow_mut();
                    if let Some(id) = st.entry_uc_id.take() {
                        let _ = uc.remove_hook(id);
                    }
                    if let Some(old) = st.resolved_addr.take() {
                        flush_tb_page(uc, old);
                    }
                }
                if let Some(addr) = next_addr {
                    attach_entry_hook(uc, entry, addr)?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn flush_ret_magic_leaves(
        &mut self,
        engine: &mut CpuEngine<EmuState>,
        depth: usize,
    ) {
        loop {
            let mut best: Option<(u64, usize)> = None;
            for (idx, entry) in self.hooks.iter().enumerate() {
                let st = entry.borrow();
                for f in &st.frames {
                    if f.lr == RET_MAGIC_ADDR && f.depth == depth {
                        if best.is_none_or(|(best_seq, _)| f.seq > best_seq) {
                            best = Some((f.seq, idx));
                        }
                    }
                }
            }
            let Some((target_seq, idx)) = best else {
                break;
            };
            let entry = &self.hooks[idx];
            let (mut frame, leave_fn, hits) = {
                let mut st = entry.borrow_mut();
                let pos = st
                    .frames
                    .iter()
                    .position(|f| f.seq == target_seq)
                    .expect("frame seq");
                let frame = st.frames.remove(pos);
                (frame, st.on_leave.take(), st.hits)
            };
            if let Some(mut func) = leave_fn {
                let cur_sp = engine.reg_read(RegisterARM64::SP).unwrap_or(0);
                let mut ctx = NativeHookContext {
                    cpu: engine,
                    pc: RET_MAGIC_ADDR,
                    lr: frame.lr,
                    sp: cur_sp,
                    hits,
                    slots: &mut frame.slots,
                };
                func(&mut ctx);
                let mut st = entry.borrow_mut();
                if st.on_leave.is_none() {
                    st.on_leave = Some(func);
                }
            }
        }
        engine.get_data_mut().mark_all_tracers_regs_dirty();
    }

    pub(crate) fn capture_state(&self) -> NativeHookStateSnapshot {
        let mut hits = Vec::with_capacity(self.hooks.len());
        let mut frames = Vec::new();
        for entry in &self.hooks {
            let st = entry.borrow();
            hits.push((st.id, st.hits));
            for f in &st.frames {
                frames.push(NativeHookFrameSnapshot {
                    hook_id: st.id,
                    lr: f.lr,
                    sp: f.sp,
                    depth: f.depth,
                    slots: f.slots.clone(),
                });
            }
        }
        NativeHookStateSnapshot { hits, frames }
    }

    pub(crate) fn restore_state(
        &mut self,
        engine: &mut CpuEngine<EmuState>,
        snap: &NativeHookStateSnapshot,
    ) -> EmuResult<()> {
        let hit_map: HashMap<u64, u64> = snap.hits.iter().copied().collect();
        for entry in &self.hooks {
            let id = {
                let mut st = entry.borrow_mut();
                st.hits = hit_map.get(&st.id).copied().unwrap_or(0);
                if let Some(uc) = engine.as_unicorn_mut() {
                    for (lr, hid) in st.lr_hooks.drain() {
                        let _ = uc.remove_hook(hid);
                        flush_tb_page(uc, lr);
                    }
                } else {
                    st.lr_hooks.clear();
                }
                st.frames.clear();
                st.id
            };
            for f in snap.frames.iter().filter(|f| f.hook_id == id) {
                {
                    let mut st = entry.borrow_mut();
                    let seq = st.next_seq;
                    st.next_seq = st.next_seq.saturating_add(1);
                    st.frames.push(ActiveFrame {
                        seq,
                        lr: f.lr,
                        sp: f.sp,
                        depth: f.depth,
                        slots: f.slots.clone(),
                    });
                }
                if f.lr != RET_MAGIC_ADDR {
                    if let Some(uc) = engine.as_unicorn_mut() {
                        let need = !entry.borrow().lr_hooks.contains_key(&f.lr);
                        if need {
                            let hid = attach_lr_hook(uc, entry, f.lr)?;
                            entry.borrow_mut().lr_hooks.insert(f.lr, hid);
                            flush_tb_page(uc, f.lr);
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
