pub mod analysis;
pub mod archive;
pub mod decompile;
pub mod engine;
pub mod reader;
pub mod record;
pub mod taint;
pub mod thread_pool;
pub mod vm;

pub use analysis::{
    arm64_linux_syscall_name, decode_modules_meta, encode_modules_meta, format_strings_report,
    format_svc_inline, identify_trace_functions, jni_method_name_by_offset, parse_elf_source_spec,
    resolve_addr_in_modules, resolve_sibling_modules_path, scan_trace_strings,
    write_modules_sidecar, ElfSymbolSource, ExternalCallStat, FuncIdentifyOptions,
    FuncIdentifyReport, FuncSortBy, IdentifiedFunction, ResolvedAddr, StringScanOptions,
    StringSortBy, SymbolResolver, TraceModuleInfo, TraceStringHit,
};
pub use archive::{
    LoadedArchiveBuffers, TraceArchive, TraceArchiveInfo, TraceArchivePackOptions,
    TraceArchiveSummary, TraceArchiveThreadEntry, TraceArchiveUnpackResult,
    RTRACE_FLAG_MULTI_THREAD, RTRACE_MAGIC, RTRACE_VERSION, RTRACE_VERSION_MULTI,
};
pub use decompile::{
    load_elf_rodata_segments, resolve_elf_rodata_base, DecompileOptions, DecompileReport,
    DecompiledInput, DecompiledTable, RodataSegment,
};

pub use engine::{
    attach_code_hook, attach_mem_trace_hook, BinaryTracer, TraceSwitch,
    MAX_HLE_MEM_WRITE_PAYLOAD_BYTES,
};
pub use reader::{
    batch_diff_traces, resolve_sibling_ext_path, BatchDiffByteClass, BatchDiffByteStat,
    BatchDiffOptions, BatchDiffReport, CallTreeNode, CryptoHitGroup, DiffTaintByteSpan,
    DiffTaintReport, MemPatternHit, TraceDiffEntry, TraceDiffSummary, TraceQueryHit, TraceReader,
    TraceThreadEntry,
};
pub use record::{
    decode_instruction_with_options, decode_instruction_with_reg, format_ascii_hint, ExtKind,
    ExtRecord, HleOpEvent, HleTraceEvent, TraceFilter, TraceLevel, TraceRecord, TraceStats,
    EXT_MEM_FLAG_FROM_HLE,
};
pub use taint::{format_reg_slot, parse_reg_slot, TaintOptions, TaintReport, TaintSeed, TaintStep};
pub use thread_pool::{
    ThreadTraceMode, ThreadTracePool, ThreadTraceSummary, DEFAULT_THREAD_MMAP_RECORDS,
};
pub use vm::{
    parse_gpr_slot, VmAnalysisOptions, VmAnalysisReport, VmBitField, VmDecodedWord,
    VmDispatcherCandidate, VmExitCall, VmHandlerStat, VmRegDiff, VmRegfileConfig, VmStep,
    VmWordLayout,
};
