use std::fs::OpenOptions;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use memmap2::MmapMut;

use crate::error::EmuResult;
use crate::tracer::record::{ExtRecord, TraceRecord};

/// 主索引流存储后端
pub(super) enum TraceSink {
    Memory(Vec<TraceRecord>),
    Mmap {
        path: PathBuf,
        mmap: MmapMut,
        max_records: usize,
        written: usize,
    },
}

/// 扩展事件流存储后端
pub(super) enum ExtSink {
    Disabled,
    Memory(Vec<ExtRecord>),
    Mmap {
        path: PathBuf,
        mmap: MmapMut,
        max_records: usize,
        written: usize,
    },
}

/// 轻量、无锁、线程安全且支持回调内重入的 Trace 录制启停开关句柄
///
/// 内部以单个 `AtomicU64` 打包：
/// - `bit 0`: 当前是否处于录制开启态（`1 = active`, `0 = paused`）
/// - `bits 1..64`: 恢复代际号（每次 `false -> true` 恢复录制时递增，自动重置寄存器增量基线，避免暂停期间产生陈旧假 delta）
#[derive(Clone, Debug)]
pub struct TraceSwitch {
    state: Arc<AtomicU64>,
}

impl TraceSwitch {
    pub fn new(active: bool) -> Self {
        let init = if active { (1u64 << 1) | 1 } else { 0 };
        Self {
            state: Arc::new(AtomicU64::new(init)),
        }
    }

    #[inline(always)]
    pub fn is_active(&self) -> bool {
        (self.state.load(Ordering::Acquire) & 1) != 0
    }

    #[inline(always)]
    pub(crate) fn epoch(&self) -> u64 {
        self.state.load(Ordering::Acquire) >> 1
    }

    /// 热路径单次 Relaxed 原子读，同时取得 `active` (bit 0) 与 `epoch` (bits 1..64)
    #[inline(always)]
    pub(crate) fn load_state_relaxed(&self) -> u64 {
        self.state.load(Ordering::Relaxed)
    }

    /// 设置录制开关并返回切换前的状态；仅在 `false -> true` 恢复时递增代际号以重置寄存器增量基线
    #[inline]
    pub fn set_active(&self, active: bool) -> bool {
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            let prev_active = (cur & 1) != 0;
            if prev_active == active {
                return prev_active;
            }
            let next = if active {
                let next_epoch = (cur >> 1).wrapping_add(1);
                (next_epoch << 1) | 1
            } else {
                cur & !1
            };
            match self
                .state
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return prev_active,
                Err(actual) => cur = actual,
            }
        }
    }

    /// 暂停录制（保留已录制内容与 Hook，不刷盘、不截断）
    #[inline]
    pub fn pause(&self) {
        self.set_active(false);
    }

    /// 恢复录制（自动递增代际号，首条恢复指令重新建立寄存器快照基线）
    #[inline]
    pub fn resume(&self) {
        self.set_active(true);
    }
}


pub(super) fn checked_mmap_bytes(max_records: usize, elem_size: usize) -> EmuResult<usize> {
    let total = max_records.checked_mul(elem_size).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("Trace 容量过大导致字节数溢出: max_records={max_records}"),
        )
    })?;
    if total > isize::MAX as usize {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("Trace mmap 大小超出平台寻址上限: {total} bytes"),
        )
        .into());
    }
    Ok(total)
}

pub(super) fn create_mmap_file(path: impl AsRef<Path>, total_bytes: usize) -> EmuResult<MmapMut> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)?;
    let map_len = total_bytes.max(32);
    file.set_len(map_len as u64)?;
    // SAFETY: 文件已创建并扩展到固定长度，且当前进程独占写入该映射区
    let mmap = unsafe { MmapMut::map_mut(&file)? };
    if mmap.len() < total_bytes {
        return Err(std::io::Error::other(format!(
            "mmap 实际长度 ({}) 小于请求大小 ({total_bytes})",
            mmap.len()
        ))
        .into());
    }
    Ok(mmap)
}
