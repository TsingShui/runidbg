pub mod backend;
pub mod cpu;
pub mod crash;
pub mod debug;
pub mod diag;
pub mod emulator;
pub mod error;
pub mod good64;
pub mod jni;
pub mod loader;
pub mod logging;
pub mod mem_match;
pub mod memory;
pub mod native_hooks;
pub mod os;
#[cfg(feature = "js")]
pub mod script;
pub mod snapshot;
pub mod tape;
pub mod timetravel;
pub mod tracer;

pub use backend::{BackendKind, BackendWithData, CpuBackend};
pub use emulator::{AndroidEmulator, AndroidEmulatorBuilder, CallExtStep, SuspendedExtCall};
pub use jni::{JniYieldReply, JniYieldRequest};
pub use loader::DynamicLibraryCapture;
pub use native_hooks::{
    NativeHookContext, NativeHookFn, NativeHookInfo, NativeHookSpec, NativeHookStateSnapshot,
    NativeHookTarget,
};
pub use os::{BufferTransfer, BufferTransferKind, BufferTransferObserver};
pub use tape::{Tape, TapeCheckpointInfo, TapeSelector, TapeSummary, TapeTimelineInfo};
pub use timetravel::{
    PerThreadTraceSliceSummary, RecordConfig, TimeTravelPlayer, TimeTravelStop, TraceSliceOptions,
    TraceSliceSummary, WatchHit, WatchKind, Watchpoint,
};
