mod builtin;
mod dispatch;
pub(crate) mod hle_dl_vfs;
mod hle_helpers;
mod hle_libc;
mod hle_sync;
mod hle_sys;
mod table;
mod zlib;

pub use builtin::{HleBuiltin, HLE_DATA_BASE, HLE_DATA_SIZE, TRAMPOLINE_BASE, TRAMPOLINE_SIZE};
pub use dispatch::{attach_trampoline_hook, dispatch_trampoline_slot};
pub(crate) use table::{
    AssetDirStream, AssetStream, DirStream, HleDataTapeState, MmapFileBacking, PendingDlopen,
    PropInfoEntry, StdioStream, TrampolineSnapshot, TrampolineTapeState,
};
pub use table::{DlModuleEntry, TrampolineTable};
