//! `.rtape` 二期时间旅行引擎（Time-Travel Debugging）
//!
//! 架构组成：
//! - `EventLogBus`：轻量共享总线，原子维护 `cur_insn`，在录制/回放期间零侵入拦截
//!   `VirtualFs::current_clock_ns`、宿主机 `sysroot_mounts` 读取以及 `JniHandler` 外部回调；
//! - `RecordJniHandler` / `ReplayJniHandler`：自动包装任意业务 `JniHandler`（含 `JsJniHandler`），
//!   录制紧凑 `ObjectTableDelta` + `JValue`，回放时 **无需原 JS 运行时** 即可 bit-exact 还原所有对象句柄；
//! - `TimeTravelRecorder`：挂在 Unicorn `block_hook`（小间隔/小上限回退精确 `code_hook`）上，首条指令自动捕获
//!   `BASE` 关键帧（完整保留 `prepare_call` 后的 `PC`/`SP`/`LR`/`X0..X7`），每隔 `keyframe_interval` 指令自动打增量
//!   4KB 脏页关键帧并记录精确 `keyframe_event_offsets`；
//! - `TimeTravelPlayer`：加载含 `EVENT_LOG` 的 `.rtape` 文件，内置 **LRU 关键帧缓存 + 微快照环（Micro-Snapshot Ring）**
//!   支持块级快进与毫秒级 `seek_insn`、按需窗口切片追踪 `trace_slice_in_memory` / `trace_slice_to_dir`、亚毫秒级连续
//!   `step_backward(1)`、以及基于关键帧窗口倒序扫描的 `continue_backward` 与反向内存观察点（`WatchKind::Write / Read / Access`）。


mod event_bus;
mod jni_handlers;
mod player;
mod recorder;
mod slice;
mod types;

pub(crate) use event_bus::EventLogBus;
#[allow(unused_imports)]
pub(crate) use jni_handlers::{RecordJniHandler, SharedJniHandlerSlot};
pub use player::TimeTravelPlayer;
pub(crate) use recorder::ActiveTimeTravelRecorder;
pub use types::{
    PerThreadTraceSliceSummary, RecordConfig, TimeTravelStop, TraceSliceOptions,
    TraceSliceSummary, WatchHit, WatchKind, Watchpoint, TT_FLAG_CAPTURE_CLOCK,
    TT_FLAG_CAPTURE_HOST_FS, TT_FLAG_CAPTURE_JNI,
};
