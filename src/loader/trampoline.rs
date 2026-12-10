use std::collections::HashMap;

use unicorn_engine::unicorn_const::Prot;
use unicorn_engine::{RegisterARM64, UcHookId, Unicorn};

use crate::backend::{BackendWithData, CpuBackend, ARM64_SVC_HLE_INSN};

use crate::error::EmuResult;
use crate::memory::{
    align_down, align_up, read_guest_cstr, read_guest_cstr_bytes, read_guest_u64, MemoryManager,
    PAGE_SIZE,
};
use crate::os::vfs::VirtualFs;

/// HLE 跳板区基址与大小（1MB，每槽 4 字节，最多容纳 262,144 个跳板入口）
pub const TRAMPOLINE_BASE: u64 = 0x1000_0000;
pub const TRAMPOLINE_SIZE: u64 = 0x0010_0000;

/// HLE 数据符号区基址与大小（1MB，可读可写，专供 libc 数据符号与未实现 `STT_OBJECT` 兜底，与 RX 跳板区严格隔离）
pub const HLE_DATA_BASE: u64 = 0x1020_0000;
pub const HLE_DATA_SIZE: u64 = 0x0010_0000;

/// ARM64 `RET` 指令机器码（所有跳板槽位均填充此指令，Hook 执行完原生逻辑后直接返回调用方）
const ARM64_RET_INSN: u32 = 0xD65F_03C0;

/// 文件型 `mmap` 映射元数据，用于 `msync` / `munmap` 将脏页写回 `VirtualFs`
#[derive(Debug, Clone)]
pub(crate) struct MmapFileBacking {
    pub path: String,
    pub offset: usize,
    pub len: usize,
}

/// 内置高频 libc / Bionic / pthread / zlib HLE 劫持动作
#[derive(Debug, Clone)]
pub enum HleBuiltin {
    // 堆分配
    Malloc,
    Calloc,
    Realloc,
    PosixMemalign,
    Free,
    // 内存操作
    Memcpy,
    Memmove,
    Memset,
    Memcmp,
    Memchr,
    Bzero,
    // 字符串操作
    Strlen,
    Strnlen,
    Strcmp,
    Strncmp,
    Strcasecmp,
    Strncasecmp,
    Strcpy,
    Strncpy,
    Strcat,
    Strchr,
    Strrchr,
    Strstr,
    Strspn,
    Strcspn,
    Strdup,
    Strtok,
    StrtokR,
    Strerror,
    // 格式化与转换
    Snprintf,
    SnprintfChk,
    Sprintf,
    SprintfChk,
    Asprintf,
    Vasprintf,
    Sscanf,
    Vsprintf,
    VsprintfChk,
    Vsnprintf,
    VsnprintfChk,
    Atoi,
    Atol,
    Strtol,
    // POSIX 文件与内存映射（由 VirtualFs 支撑）
    Open,
    Close,
    Read,
    Write,
    Pread,
    Pwrite,
    Lseek,
    Fstat,
    Stat,
    Lstat,
    Ftruncate,
    Access,
    Mkdir,
    Unlink,
    Rename,
    Mmap,
    Munmap,
    Msync,
    // Android / 系统 / zlib 杂项
    SystemPropertyGet,
    AndroidLogPrint,
    AndroidLogVprint,
    Ptrace,
    Errno,
    Getauxval,
    Getpagesize,
    Sysconf,
    Crc32,
    Arc4Random,
    Arc4RandomBuf,
    Rand,
    Srand,
    Getpid,
    Getppid,
    Gettid,
    Getuid,
    Faccessat,
    Sysinfo,
    Getenv,
    Time,
    ClockGettime,
    ClockGetres,
    ClockNanosleep,
    TimespecGet,
    Gettimeofday,
    LocaltimeR,
    Sleep,
    Usleep,
    Nanosleep,
    Syscall,
    CxaAtexit,
    NoopZero,
    StackChkFail,
    Abort,
    Exit,
    Memalign,
    Printf,
    Fprintf,
    Ctype(&'static str),
    MathUnaryF64(&'static str),
    MathBinaryF64(&'static str),
    // Pthread 协作式线程与 TLS
    PthreadSelf,
    PthreadOnce,
    PthreadKeyCreate,
    PthreadSetSpecific,
    PthreadGetSpecific,
    PthreadCreate,
    PthreadJoin,
    PthreadDetach,
    PthreadExit,
    SchedYield,
    PthreadMutexInit,
    PthreadMutexLock,
    PthreadMutexTrylock,
    PthreadMutexUnlock,
    PthreadMutexDestroy,
    PthreadCondInit,
    PthreadCondWait,
    PthreadCondTimedwait,
    PthreadCondTimedwaitMonotonic,
    PthreadCondSignal,
    PthreadCondBroadcast,
    PthreadCondDestroy,
    PthreadCondattrInit,
    PthreadCondattrSetclock,
    PthreadCondattrGetclock,
    PthreadCondattrDestroy,
    // 非局部跳转与信号处理
    Setjmp,
    Longjmp,
    Sigaction,
    Signal,
    Sigprocmask,
    Sigemptyset,
    Sigfillset,
    Sigaddset,
    Sigdelset,
    Sigismember,
    // Android NDK AAssetManager (libandroid.so)
    AAssetManagerFromJava,
    AAssetManagerOpen,
    AAssetManagerOpenDir,
    AAssetRead,
    AAssetSeek,
    AAssetGetLength,
    AAssetGetRemainingLength,
    AAssetGetBuffer,
    AAssetClose,
    AAssetDirGetNextFileName,
    AAssetDirRewind,
    AAssetDirClose,
    // zlib (libz.so)
    Adler32,
    CompressBound,
    Compress,
    Compress2,
    Uncompress,
    Uncompress2,
    DeflateInit,
    DeflateInit2,
    Deflate,
    DeflateEnd,
    DeflateReset,
    DeflateBound,
    InflateInit,
    InflateInit2,
    Inflate,
    InflateEnd,
    InflateReset,
    InflateReset2,
    // POSIX Socket / EventLoop / DNS / 虚拟网卡 HLE
    Socket,
    Bind,
    Listen,
    Accept,
    Connect,
    Send,
    Sendto,
    Recv,
    Recvfrom,
    Shutdown,
    Setsockopt,
    Getsockopt,
    Getsockname,
    Getpeername,
    Poll,
    EpollCreate1,
    EpollCtl,
    EpollWait,
    Eventfd,
    Pipe,
    Getaddrinfo,
    Freeaddrinfo,
    InetPton,
    InetNtop,
    Htons,
    Htonl,
    Getifaddrs,
    Freeifaddrs,
    // C stdio (FILE*) 完整 HLE（直连 VirtualFs FD 表）
    Fopen,
    Fdopen,
    Freopen,
    Fclose,
    Fread,
    Fwrite,
    Fgets,
    FgetsChk,
    Fputs,
    Fgetc,
    Fputc,
    Ungetc,
    Fseek,
    Ftell,
    Rewind,
    Feof,
    Ferror,
    Clearerr,
    Fflush,
    Fileno,
    Fscanf,
    Getline,
    Getdelim,
    Lrand48,
    Mrand48,
    Srand48,
    Drand48,
    // 动态链接器运行时 API
    Dlopen,
    Dlsym,
    Dlclose,
    Dlerror,
    Dladdr,
    DlIteratePhdr,
    // 目录遍历 API
    Opendir,
    Readdir,
    Closedir,
    Rewinddir,
    // Bionic 新版系统属性 API
    SystemPropertyFind,
    SystemPropertyRead,
    SystemPropertyReadCallback,
    // 进程管道 stdio API
    Popen,
    Pclose,
    // 轻量 libEGL / libGLESv2 桩（关联 DeviceProfile 返回真实 GPU 指纹）
    EglGetDisplay,
    EglInitialize,
    EglChooseConfig,
    EglCreateContext,
    EglCreatePbufferSurface,
    EglMakeCurrent,
    EglSimpleTrue,
    EglGetError,
    EglQueryString,
    GlGetString,
    GlGetIntegerv,
    // 未实现的外部符号占位桩（触发时打印告警并返回 0，避免直接跳空指针崩溃）
    UnimplementedStub(String),
}

impl HleBuiltin {
    /// 按标准 C / Bionic 符号名匹配内置 HLE 实现
    pub fn from_symbol(name: &str) -> Option<Self> {
        match name {
            "malloc" => Some(Self::Malloc),
            "calloc" => Some(Self::Calloc),
            "realloc" => Some(Self::Realloc),
            "posix_memalign" => Some(Self::PosixMemalign),
            "free" => Some(Self::Free),
            "memcpy" | "__memcpy_chk" => Some(Self::Memcpy),
            "memmove" | "__memmove_chk" => Some(Self::Memmove),
            "memset" | "__memset_chk" => Some(Self::Memset),
            "memcmp" => Some(Self::Memcmp),
            "memchr" => Some(Self::Memchr),
            "bzero" => Some(Self::Bzero),
            "strlen" | "__strlen_chk" => Some(Self::Strlen),
            "strnlen" => Some(Self::Strnlen),
            "strcmp" => Some(Self::Strcmp),
            "strncmp" => Some(Self::Strncmp),
            "strcasecmp" => Some(Self::Strcasecmp),
            "strncasecmp" => Some(Self::Strncasecmp),
            "strcpy" | "__strcpy_chk" => Some(Self::Strcpy),
            "strncpy" | "__strncpy_chk" => Some(Self::Strncpy),
            "strcat" | "__strcat_chk" => Some(Self::Strcat),
            "strchr" | "__strchr_chk" => Some(Self::Strchr),
            "strrchr" | "__strrchr_chk" => Some(Self::Strrchr),
            "strstr" => Some(Self::Strstr),
            "strspn" => Some(Self::Strspn),
            "strcspn" => Some(Self::Strcspn),
            "strdup" => Some(Self::Strdup),
            "strtok" => Some(Self::Strtok),
            "strtok_r" => Some(Self::StrtokR),
            "strerror" => Some(Self::Strerror),
            "snprintf" => Some(Self::Snprintf),
            "__snprintf_chk" => Some(Self::SnprintfChk),
            "sprintf" => Some(Self::Sprintf),
            "__sprintf_chk" => Some(Self::SprintfChk),
            "asprintf" => Some(Self::Asprintf),
            "vasprintf" => Some(Self::Vasprintf),
            "sscanf" | "__isoc99_sscanf" => Some(Self::Sscanf),
            "vsprintf" => Some(Self::Vsprintf),
            "__vsprintf_chk" => Some(Self::VsprintfChk),
            "vsnprintf" => Some(Self::Vsnprintf),
            "__vsnprintf_chk" => Some(Self::VsnprintfChk),
            "atoi" => Some(Self::Atoi),
            "atol" | "atoll" => Some(Self::Atol),
            "strtol" | "strtoul" | "strtoll" | "strtoull" => Some(Self::Strtol),
            "open" | "__open_2" => Some(Self::Open),
            "close" => Some(Self::Close),
            "read" | "__read_chk" => Some(Self::Read),
            "write" => Some(Self::Write),
            "pread" | "pread64" | "__pread_chk" | "__pread64_chk" => Some(Self::Pread),
            "pwrite" | "pwrite64" => Some(Self::Pwrite),
            "lseek" | "lseek64" => Some(Self::Lseek),
            "fstat" | "fstat64" => Some(Self::Fstat),
            "stat" | "stat64" => Some(Self::Stat),
            "lstat" | "lstat64" => Some(Self::Lstat),
            "ftruncate" | "ftruncate64" => Some(Self::Ftruncate),
            "access" => Some(Self::Access),
            "faccessat" => Some(Self::Faccessat),
            "sysinfo" => Some(Self::Sysinfo),
            "getenv" => Some(Self::Getenv),
            "mkdir" => Some(Self::Mkdir),
            "unlink" => Some(Self::Unlink),
            "rename" => Some(Self::Rename),
            "mmap" | "mmap64" => Some(Self::Mmap),
            "munmap" => Some(Self::Munmap),
            "msync" => Some(Self::Msync),
            "__system_property_get" => Some(Self::SystemPropertyGet),
            "__android_log_print" | "__android_log_write" => Some(Self::AndroidLogPrint),
            "__android_log_vprint" => Some(Self::AndroidLogVprint),
            "ptrace" => Some(Self::Ptrace),
            "__errno" => Some(Self::Errno),
            "getauxval" => Some(Self::Getauxval),
            "getpagesize" => Some(Self::Getpagesize),
            "sysconf" => Some(Self::Sysconf),
            "crc32" => Some(Self::Crc32),
            "arc4random" => Some(Self::Arc4Random),
            "arc4random_buf" => Some(Self::Arc4RandomBuf),
            "rand" | "random" => Some(Self::Rand),
            "srand" | "srandom" => Some(Self::Srand),
            "getpid" => Some(Self::Getpid),
            "getppid" => Some(Self::Getppid),
            "gettid" => Some(Self::Gettid),
            "getuid" | "geteuid" | "getgid" | "getegid" => Some(Self::Getuid),
            "time" => Some(Self::Time),
            "clock_gettime" => Some(Self::ClockGettime),
            "clock_getres" => Some(Self::ClockGetres),
            "clock_nanosleep" => Some(Self::ClockNanosleep),
            "timespec_get" => Some(Self::TimespecGet),
            "gettimeofday" => Some(Self::Gettimeofday),
            "localtime_r" | "gmtime_r" => Some(Self::LocaltimeR),
            "sleep" => Some(Self::Sleep),
            "usleep" => Some(Self::Usleep),
            "nanosleep" => Some(Self::Nanosleep),
            "syscall" => Some(Self::Syscall),
            "__cxa_atexit" | "__cxa_finalize" | "atexit" => Some(Self::CxaAtexit),
            "__stack_chk_fail" => Some(Self::StackChkFail),
            "abort" => Some(Self::Abort),
            "exit" | "_exit" | "_Exit" => Some(Self::Exit),
            "memalign" | "aligned_alloc" => Some(Self::Memalign),
            "printf" => Some(Self::Printf),
            "fprintf" => Some(Self::Fprintf),
            "isalpha" => Some(Self::Ctype("isalpha")),
            "isdigit" => Some(Self::Ctype("isdigit")),
            "isalnum" => Some(Self::Ctype("isalnum")),
            "isspace" => Some(Self::Ctype("isspace")),
            "isupper" => Some(Self::Ctype("isupper")),
            "islower" => Some(Self::Ctype("islower")),
            "isxdigit" => Some(Self::Ctype("isxdigit")),
            "isprint" => Some(Self::Ctype("isprint")),
            "toupper" => Some(Self::Ctype("toupper")),
            "tolower" => Some(Self::Ctype("tolower")),
            "sin" => Some(Self::MathUnaryF64("sin")),
            "cos" => Some(Self::MathUnaryF64("cos")),
            "tan" => Some(Self::MathUnaryF64("tan")),
            "asin" => Some(Self::MathUnaryF64("asin")),
            "acos" => Some(Self::MathUnaryF64("acos")),
            "atan" => Some(Self::MathUnaryF64("atan")),
            "sinh" => Some(Self::MathUnaryF64("sinh")),
            "cosh" => Some(Self::MathUnaryF64("cosh")),
            "tanh" => Some(Self::MathUnaryF64("tanh")),
            "exp" => Some(Self::MathUnaryF64("exp")),
            "exp2" => Some(Self::MathUnaryF64("exp2")),
            "log" => Some(Self::MathUnaryF64("log")),
            "log2" => Some(Self::MathUnaryF64("log2")),
            "log10" => Some(Self::MathUnaryF64("log10")),
            "sqrt" => Some(Self::MathUnaryF64("sqrt")),
            "floor" => Some(Self::MathUnaryF64("floor")),
            "ceil" => Some(Self::MathUnaryF64("ceil")),
            "round" => Some(Self::MathUnaryF64("round")),
            "fabs" => Some(Self::MathUnaryF64("fabs")),
            "pow" => Some(Self::MathBinaryF64("pow")),
            "fmod" => Some(Self::MathBinaryF64("fmod")),
            "atan2" => Some(Self::MathBinaryF64("atan2")),
            "hypot" => Some(Self::MathBinaryF64("hypot")),
            "pthread_self" => Some(Self::PthreadSelf),
            "pthread_once" => Some(Self::PthreadOnce),
            "pthread_key_create" => Some(Self::PthreadKeyCreate),
            "pthread_setspecific" => Some(Self::PthreadSetSpecific),
            "pthread_getspecific" => Some(Self::PthreadGetSpecific),
            "pthread_create" => Some(Self::PthreadCreate),
            "pthread_join" => Some(Self::PthreadJoin),
            "pthread_detach" => Some(Self::PthreadDetach),
            "pthread_exit" => Some(Self::PthreadExit),
            "sched_yield" => Some(Self::SchedYield),
            "pthread_mutex_init" => Some(Self::PthreadMutexInit),
            "pthread_mutex_lock" => Some(Self::PthreadMutexLock),
            "pthread_mutex_trylock" => Some(Self::PthreadMutexTrylock),
            "pthread_mutex_unlock" => Some(Self::PthreadMutexUnlock),
            "pthread_mutex_destroy" => Some(Self::PthreadMutexDestroy),
            "pthread_cond_init" => Some(Self::PthreadCondInit),
            "pthread_cond_wait" => Some(Self::PthreadCondWait),
            "pthread_cond_timedwait" => Some(Self::PthreadCondTimedwait),
            "pthread_cond_timedwait_monotonic_np" => Some(Self::PthreadCondTimedwaitMonotonic),
            "pthread_cond_signal" => Some(Self::PthreadCondSignal),
            "pthread_cond_broadcast" => Some(Self::PthreadCondBroadcast),
            "pthread_cond_destroy" => Some(Self::PthreadCondDestroy),
            "pthread_condattr_init" => Some(Self::PthreadCondattrInit),
            "pthread_condattr_setclock" => Some(Self::PthreadCondattrSetclock),
            "pthread_condattr_getclock" => Some(Self::PthreadCondattrGetclock),
            "pthread_condattr_destroy" => Some(Self::PthreadCondattrDestroy),
            "setjmp" | "_setjmp" | "sigsetjmp" => Some(Self::Setjmp),
            "longjmp" | "_longjmp" | "siglongjmp" => Some(Self::Longjmp),
            "sigaction" => Some(Self::Sigaction),
            "signal" | "bsd_signal" => Some(Self::Signal),
            "sigprocmask" | "pthread_sigmask" => Some(Self::Sigprocmask),
            "sigemptyset" => Some(Self::Sigemptyset),
            "sigfillset" => Some(Self::Sigfillset),
            "sigaddset" => Some(Self::Sigaddset),
            "sigdelset" => Some(Self::Sigdelset),
            "sigismember" => Some(Self::Sigismember),
            "AAssetManager_fromJava" => Some(Self::AAssetManagerFromJava),
            "AAssetManager_open" => Some(Self::AAssetManagerOpen),
            "AAssetManager_openDir" => Some(Self::AAssetManagerOpenDir),
            "AAsset_read" => Some(Self::AAssetRead),
            "AAsset_seek" | "AAsset_seek64" => Some(Self::AAssetSeek),
            "AAsset_getLength" | "AAsset_getLength64" => Some(Self::AAssetGetLength),
            "AAsset_getRemainingLength" | "AAsset_getRemainingLength64" => {
                Some(Self::AAssetGetRemainingLength)
            }
            "AAsset_getBuffer" => Some(Self::AAssetGetBuffer),
            "AAsset_close" => Some(Self::AAssetClose),
            "AAssetDir_getNextFileName" => Some(Self::AAssetDirGetNextFileName),
            "AAssetDir_rewind" => Some(Self::AAssetDirRewind),
            "AAssetDir_close" => Some(Self::AAssetDirClose),
            "adler32" => Some(Self::Adler32),
            "compressBound" => Some(Self::CompressBound),
            "compress" => Some(Self::Compress),
            "compress2" => Some(Self::Compress2),
            "uncompress" => Some(Self::Uncompress),
            "uncompress2" => Some(Self::Uncompress2),
            "deflateInit_" => Some(Self::DeflateInit),
            "deflateInit2_" => Some(Self::DeflateInit2),
            "deflate" => Some(Self::Deflate),
            "deflateEnd" => Some(Self::DeflateEnd),
            "deflateReset" => Some(Self::DeflateReset),
            "deflateBound" => Some(Self::DeflateBound),
            "inflateInit_" => Some(Self::InflateInit),
            "inflateInit2_" => Some(Self::InflateInit2),
            "inflate" => Some(Self::Inflate),
            "inflateEnd" => Some(Self::InflateEnd),
            "inflateReset" => Some(Self::InflateReset),
            "inflateReset2" => Some(Self::InflateReset2),
            "socket" => Some(Self::Socket),
            "bind" => Some(Self::Bind),
            "listen" => Some(Self::Listen),
            "accept" | "accept4" => Some(Self::Accept),
            "connect" => Some(Self::Connect),
            "send" => Some(Self::Send),
            "sendto" => Some(Self::Sendto),
            "recv" => Some(Self::Recv),
            "recvfrom" => Some(Self::Recvfrom),
            "shutdown" => Some(Self::Shutdown),
            "setsockopt" => Some(Self::Setsockopt),
            "getsockopt" => Some(Self::Getsockopt),
            "getsockname" => Some(Self::Getsockname),
            "getpeername" => Some(Self::Getpeername),
            "poll" => Some(Self::Poll),
            "epoll_create" | "epoll_create1" => Some(Self::EpollCreate1),
            "epoll_ctl" => Some(Self::EpollCtl),
            "epoll_wait" | "epoll_pwait" => Some(Self::EpollWait),
            "eventfd" => Some(Self::Eventfd),
            "pipe" | "pipe2" => Some(Self::Pipe),
            "getaddrinfo" => Some(Self::Getaddrinfo),
            "freeaddrinfo" => Some(Self::Freeaddrinfo),
            "inet_pton" => Some(Self::InetPton),
            "inet_ntop" => Some(Self::InetNtop),
            "htons" | "ntohs" => Some(Self::Htons),
            "htonl" | "ntohl" => Some(Self::Htonl),
            "getifaddrs" => Some(Self::Getifaddrs),
            "freeifaddrs" => Some(Self::Freeifaddrs),
            "fopen" | "fopen64" => Some(Self::Fopen),
            "fdopen" => Some(Self::Fdopen),
            "freopen" | "freopen64" => Some(Self::Freopen),
            "fclose" => Some(Self::Fclose),
            "popen" => Some(Self::Popen),
            "pclose" => Some(Self::Pclose),
            "fread" | "__fread_chk" | "fread_unlocked" => Some(Self::Fread),
            "fwrite" | "__fwrite_chk" | "fwrite_unlocked" => Some(Self::Fwrite),
            "fgets" | "fgets_unlocked" => Some(Self::Fgets),
            "__fgets_chk" => Some(Self::FgetsChk),
            "fputs" | "fputs_unlocked" => Some(Self::Fputs),
            "fgetc" | "getc" | "fgetc_unlocked" | "getc_unlocked" => Some(Self::Fgetc),
            "fputc" | "putc" | "fputc_unlocked" | "putc_unlocked" => Some(Self::Fputc),
            "ungetc" => Some(Self::Ungetc),
            "fseek" | "fseeko" | "fseeko64" => Some(Self::Fseek),
            "ftell" | "ftello" | "ftello64" => Some(Self::Ftell),
            "rewind" => Some(Self::Rewind),
            "feof" | "feof_unlocked" => Some(Self::Feof),
            "ferror" | "ferror_unlocked" => Some(Self::Ferror),
            "clearerr" | "clearerr_unlocked" => Some(Self::Clearerr),
            "fflush" | "fflush_unlocked" | "setvbuf" | "setbuf" => Some(Self::Fflush),
            "fileno" => Some(Self::Fileno),
            "fscanf" | "__isoc99_fscanf" => Some(Self::Fscanf),
            "getline" => Some(Self::Getline),
            "getdelim" => Some(Self::Getdelim),
            "lrand48" => Some(Self::Lrand48),
            "mrand48" => Some(Self::Mrand48),
            "srand48" => Some(Self::Srand48),
            "drand48" => Some(Self::Drand48),
            "dlopen" | "android_dlopen_ext" => Some(Self::Dlopen),
            "dlsym" => Some(Self::Dlsym),
            "dlclose" => Some(Self::Dlclose),
            "dlerror" => Some(Self::Dlerror),
            "dladdr" => Some(Self::Dladdr),
            "dl_iterate_phdr" => Some(Self::DlIteratePhdr),
            "opendir" => Some(Self::Opendir),
            "readdir" | "readdir64" => Some(Self::Readdir),
            "closedir" => Some(Self::Closedir),
            "rewinddir" => Some(Self::Rewinddir),
            "__system_property_find" => Some(Self::SystemPropertyFind),
            "__system_property_read" => Some(Self::SystemPropertyRead),
            "__system_property_read_callback" => Some(Self::SystemPropertyReadCallback),
            "flock"
            | "fcntl"
            | "ioctl"
            | "madvise"
            | "newlocale"
            | "uselocale"
            | "freelocale"
            | "mbtowc"
            | "fchown"
            | "chown"
            | "chmod"
            | "fchmod"
            | "fsync"
            | "fdatasync"
            | "alarm"
            | "prctl"
            | "eglGetProcAddress"
            | "android_set_abort_message"
            | "openlog"
            | "closelog"
            | "syslog"
            | "pthread_attr_init"
            | "pthread_attr_destroy"
            | "pthread_attr_setdetachstate"
            | "pthread_attr_setstacksize"
            | "pthread_setname_np"
            | "pthread_getname_np"
            | "pthread_mutexattr_init"
            | "pthread_mutexattr_settype"
            | "pthread_mutexattr_destroy"
            | "pthread_rwlock_init"
            | "pthread_rwlock_rdlock"
            | "pthread_rwlock_wrlock"
            | "pthread_rwlock_unlock"
            | "pthread_rwlock_destroy"
            | "pthread_key_delete" => Some(Self::NoopZero),
            "eglGetDisplay" | "eglGetPlatformDisplay" | "eglGetPlatformDisplayEXT" => {
                Some(Self::EglGetDisplay)
            }
            "eglInitialize" => Some(Self::EglInitialize),
            "eglChooseConfig" => Some(Self::EglChooseConfig),
            "eglCreateContext" => Some(Self::EglCreateContext),
            "eglCreatePbufferSurface" | "eglCreateWindowSurface" => {
                Some(Self::EglCreatePbufferSurface)
            }
            "eglMakeCurrent" => Some(Self::EglMakeCurrent),
            "eglDestroySurface" | "eglDestroyContext" | "eglTerminate" | "eglBindAPI"
            | "eglReleaseThread" => Some(Self::EglSimpleTrue),
            "eglGetError" => Some(Self::EglGetError),
            "eglQueryString" => Some(Self::EglQueryString),
            "glGetString" => Some(Self::GlGetString),
            "glGetIntegerv" => Some(Self::GlGetIntegerv),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct StdioStream {
    pub fd: i32,
    pub eof: bool,
    pub err: bool,
    pub ungetc_buf: Option<u8>,
    pub is_popen: bool,
    pub exit_status: i32,
}

#[derive(Debug, Clone)]
pub(crate) struct DirStream {
    pub entries: Vec<(String, u8)>,
    pub cursor: usize,
    pub dirent_buf: u64,
}

#[derive(Debug, Clone)]
pub(crate) struct PropInfoEntry {
    pub name: String,
    pub value: String,
    pub name_ptr: u64,
    pub value_ptr: u64,
}

#[derive(Debug, Clone)]
pub(crate) struct AssetStream {
    pub data: Vec<u8>,
    pub pos: usize,
    pub guest_buf: Option<u64>,
}

#[derive(Debug, Clone)]
pub(crate) struct AssetDirStream {
    pub files: Vec<String>,
    pub cursor: usize,
    pub name_buf: u64,
}

/// 基于随仓静态编译标准 C `zlib 1.4`（`-DZ_PREFIX`）的流式 `z_stream` RAII 封装，
/// 保证 `deflate*`/`inflate*` 全平台（含 macOS/Windows/Linux）与 Android 标准 `libz` 字节级一致、
/// 零 `crc32` 符号冲突且自动释放底层状态。
struct ZlibStreamState {
    raw: Box<crate::loader::stock_zlib::z_stream>,
    /// gzip 模式（`window_bits > 15`）下显式绑定 `os = 3` (Unix/Linux/Android)，
    /// 避免 macOS (`0x13`) / Windows (`0x0a`) 宿主机 `OS_CODE` 泄漏到模拟输出。
    gz_head: Option<Box<crate::loader::stock_zlib::gz_header>>,
    /// 64 位独立累计输入/输出字节数，避免 Windows LLP64 下 32 位 `c_ulong` 在 >4 GiB 流中回绕。
    total_in: u64,
    total_out: u64,
    is_deflate: bool,
    finished: bool,
}

// `z_stream` 与 `gz_header` 内部状态仅归本句柄独占且 `next_in`/`next_out` 在每次调用结束后即清零，跨线程移动安全。
unsafe impl Send for ZlibStreamState {}

impl ZlibStreamState {
    fn new_deflate(
        level: i32,
        method: i32,
        window_bits: i32,
        mem_level: i32,
        strategy: i32,
    ) -> Result<Self, i32> {
        use crate::loader::stock_zlib as sz;
        // SAFETY: `sz::z_stream` 的函数指针字段均为 `Option<extern "C" fn(...)>`，全零初始化完全合法。
        let mut raw: Box<sz::z_stream> = Box::new(unsafe { std::mem::zeroed() });
        let rc = unsafe {
            sz::z_deflateInit2_(
                raw.as_mut(),
                level,
                method,
                window_bits,
                mem_level,
                strategy,
                sz::z_zlibVersion(),
                std::mem::size_of::<sz::z_stream>() as std::ffi::c_int,
            )
        };
        if rc == sz::Z_OK {
            let gz_head = if window_bits > 15 {
                let mut head: Box<sz::gz_header> = Box::new(unsafe { std::mem::zeroed() });
                head.os = sz::GZIP_OS_UNIX;
                let hrc = unsafe { sz::z_deflateSetHeader(raw.as_mut(), head.as_mut()) };
                if hrc != sz::Z_OK {
                    unsafe {
                        sz::z_deflateEnd(raw.as_mut());
                    }
                    return Err(hrc);
                }
                Some(head)
            } else {
                None
            };
            Ok(Self {
                raw,
                gz_head,
                total_in: 0,
                total_out: 0,
                is_deflate: true,
                finished: false,
            })
        } else {
            Err(rc)
        }
    }

    fn new_inflate(window_bits: i32) -> Result<Self, i32> {
        use crate::loader::stock_zlib as sz;
        // SAFETY: `sz::z_stream` 的函数指针字段均为 `Option<extern "C" fn(...)>`，全零初始化完全合法。
        let mut raw: Box<sz::z_stream> = Box::new(unsafe { std::mem::zeroed() });
        let rc = unsafe {
            sz::z_inflateInit2_(
                raw.as_mut(),
                window_bits,
                sz::z_zlibVersion(),
                std::mem::size_of::<sz::z_stream>() as std::ffi::c_int,
            )
        };
        if rc == sz::Z_OK {
            Ok(Self {
                raw,
                gz_head: None,
                total_in: 0,
                total_out: 0,
                is_deflate: false,
                finished: false,
            })
        } else {
            Err(rc)
        }
    }

    fn step(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        flush: i32,
    ) -> (usize, usize, i32, u64, u64, i32, u64) {
        use crate::loader::stock_zlib as sz;
        let before_in = self.raw.total_in;
        let before_out = self.raw.total_out;
        let dummy_in: u8 = 0;
        let mut dummy_out: u8 = 0;
        // 合法非空 Guest 指针搭配 `avail_out == 0` 时，必须传入非空宿主哨兵指针（`avail_out = 0`），
        // 避免标准 zlib 因 `next_out == NULL` 误返 `Z_STREAM_ERROR` 而非 `Z_BUF_ERROR`/`Z_OK`/`Z_STREAM_END`。
        self.raw.next_in = if input.is_empty() {
            &dummy_in as *const u8 as *mut u8
        } else {
            input.as_ptr() as *mut u8
        };
        self.raw.avail_in = input.len() as std::ffi::c_uint;
        self.raw.next_out = if output.is_empty() {
            &mut dummy_out as *mut u8
        } else {
            output.as_mut_ptr()
        };
        self.raw.avail_out = output.len() as std::ffi::c_uint;
        let rc = unsafe {
            if self.is_deflate {
                sz::z_deflate(self.raw.as_mut(), flush)
            } else {
                sz::z_inflate(self.raw.as_mut(), flush)
            }
        };
        let consumed = (self.raw.total_in.wrapping_sub(before_in) as usize).min(input.len());
        let produced = (self.raw.total_out.wrapping_sub(before_out) as usize).min(output.len());
        self.total_in = self.total_in.wrapping_add(consumed as u64);
        self.total_out = self.total_out.wrapping_add(produced as u64);
        let data_type = self.raw.data_type;
        let adler = sz::ulong_to_u64(self.raw.adler);
        self.raw.next_in = std::ptr::null_mut();
        self.raw.avail_in = 0;
        self.raw.next_out = std::ptr::null_mut();
        self.raw.avail_out = 0;
        (
            consumed,
            produced,
            rc,
            self.total_in,
            self.total_out,
            data_type,
            adler,
        )
    }

    fn reset(&mut self) -> (i32, i32, u64) {
        use crate::loader::stock_zlib as sz;
        let rc = unsafe {
            if self.is_deflate {
                sz::z_deflateReset(self.raw.as_mut())
            } else {
                sz::z_inflateReset(self.raw.as_mut())
            }
        };
        if rc == sz::Z_OK {
            self.total_in = 0;
            self.total_out = 0;
            if let Some(ref mut head) = self.gz_head {
                let _ = unsafe { sz::z_deflateSetHeader(self.raw.as_mut(), head.as_mut()) };
            }
        }
        (rc, self.raw.data_type, sz::ulong_to_u64(self.raw.adler))
    }

    fn reset_inflate2(&mut self, window_bits: i32) -> (i32, i32, u64) {
        use crate::loader::stock_zlib as sz;
        if self.is_deflate {
            return (
                sz::Z_STREAM_ERROR,
                self.raw.data_type,
                sz::ulong_to_u64(self.raw.adler),
            );
        }
        let rc = unsafe { sz::z_inflateReset2(self.raw.as_mut(), window_bits) };
        if rc == sz::Z_OK {
            self.total_in = 0;
            self.total_out = 0;
        }
        (rc, self.raw.data_type, sz::ulong_to_u64(self.raw.adler))
    }

    fn deflate_bound(&mut self, source_len: u64) -> u64 {
        use crate::loader::stock_zlib as sz;
        let Ok(len) = usize::try_from(source_len) else {
            return u64::MAX;
        };
        let strm_ptr = if self.is_deflate {
            self.raw.as_mut()
        } else {
            std::ptr::null_mut()
        };
        unsafe { sz::z_deflateBound_z(strm_ptr, len) as u64 }
    }

    fn end(mut self) -> i32 {
        use crate::loader::stock_zlib as sz;
        self.finished = true;
        unsafe {
            if self.is_deflate {
                sz::z_deflateEnd(self.raw.as_mut())
            } else {
                sz::z_inflateEnd(self.raw.as_mut())
            }
        }
    }
}

impl Drop for ZlibStreamState {
    fn drop(&mut self) {
        use crate::loader::stock_zlib as sz;
        if !self.finished {
            self.finished = true;
            unsafe {
                if self.is_deflate {
                    sz::z_deflateEnd(self.raw.as_mut());
                } else {
                    sz::z_inflateEnd(self.raw.as_mut());
                }
            }
        }
    }
}

/// 供 `dlopen`/`dlsym`/`dladdr`/`dl_iterate_phdr` 使用的已加载模块镜像信息
#[derive(Debug, Clone)]
pub struct DlModuleEntry {
    pub name: String,
    pub base_addr: u64,
    pub image_size: u64,
    pub phdr_addr: u64,
    pub phnum: u16,
    pub symbols: HashMap<String, u64>,
}

/// HLE 跳板表：将外部符号或热点函数映射到 `TRAMPOLINE_BASE + slot * 4`
pub struct TrampolineTable {
    slots: Vec<HleBuiltin>,
    name_to_addr: HashMap<String, u64>,
    /// 已分配的 HLE 数据符号：`name -> (addr, alloc_size)`（内置 libc 数据符号 + 未实现 `STT_OBJECT` RW 零内存）
    data_symbols: HashMap<String, (u64, u64)>,
    next_data_addr: u64,
    data_mapped_end: u64,
    pthread_keys: HashMap<u32, u64>,
    next_pthread_key: u32,
    next_pthread_tid: u64,
    pending_threads: HashMap<u64, (u64, u64)>,
    pthread_exit_stack: Vec<(u64, u64)>,
    sigactions: HashMap<i32, [u8; 32]>,
    sigmask: u64,
    mmap_backings: HashMap<u64, MmapFileBacking>,
    stdio_streams: HashMap<u64, StdioStream>,
    dir_streams: HashMap<u64, DirStream>,
    asset_streams: HashMap<u64, AssetStream>,
    asset_dirs: HashMap<u64, AssetDirStream>,
    zlib_streams: HashMap<u64, ZlibStreamState>,
    prop_infos: HashMap<u64, PropInfoEntry>,
    loaded_modules: Vec<DlModuleEntry>,
    last_dlerror: Option<String>,
    lcg48_state: u64,
    unimplemented_hits: HashMap<String, u64>,
    pub errno_addr: u64,
    initialized: bool,
    /// 最近一次 HLE 跳板产生的内存/分配追踪事件（最多 3 条，如 `realloc` = `malloc` + `memcpy` + `free`），供 `BinaryTracer` 零分配消费
    pending_hle_events: [Option<crate::tracer::HleOpEvent>; 3],
    pending_hle_len: usize,
    /// 是否已输出过 `rand()/srand()` 确定性桩告警（每个实例仅提示一次，避免刷屏）
    rand_stub_warned: bool,
    /// `eglQueryString` / `glGetString` 常驻 Guest C 字符串缓存（避免重复调用泄漏堆）
    egl_str_cache: HashMap<String, u64>,
    /// `dl_iterate_phdr` 缓存的 `(dl_phdr_info_array_ptr, count)`（模块变更或快照回滚时清空）
    dl_phdr_cache: Option<(u64, usize)>,
    /// 最近一次 EGL 错误码（默认 `0x3000 = EGL_SUCCESS`，`eglGetError()` 读取后复位）
    last_egl_error: u32,
    /// `strtok()` 内部保存的下一扫查位置指针
    strtok_state_ptr: u64,
    /// 协作式多线程调度器（支持 `pthread_create`/`pthread_mutex_*`/`pthread_cond_*`/`pthread_join`）
    pub(crate) threads: crate::os::ThreadManager,
}

impl Default for TrampolineTable {
    fn default() -> Self {
        Self::new()
    }
}

/// 协作式 `pthread_create` 跳板地址（执行 `start_routine(arg)` 并把返回值写入 `*retval_slot`）
/// 入口约定：X0 = arg, X1 = start_routine, X2 = retval_slot, X30 = caller LR
/// 偏移 +16 (`str x0, [x19]`) 同时作为 `pthread_exit(retval)` 的退栈恢复点
const PTHREAD_CREATE_STUB_ADDR: u64 = TRAMPOLINE_BASE + PAGE_SIZE * 16 - 0x140;
/// `pthread_once` 回调执行跳板地址（位于 64KB 跳板区末尾，不占用符号槽位）
/// 指令序列：
/// ```asm
/// STP X29, X30, [SP, #-16]!   ; 0xA9BF7BFD
/// BLR X1                      ; 0xD63F0020 (调用 init_routine)
/// MOV X0, #0                  ; 0xD2800000 (返回 0)
/// LDP X29, X30, [SP], #16     ; 0xA8C17BFD
/// RET                         ; 0xD65F03C0
/// ```
const PTHREAD_ONCE_STUB_ADDR: u64 = TRAMPOLINE_BASE + PAGE_SIZE * 16 - 0x100;
const PROP_CALLBACK_STUB_ADDR: u64 = TRAMPOLINE_BASE + PAGE_SIZE * 16 - 0xE0;
const DL_ITERATE_STUB_ADDR: u64 = TRAMPOLINE_BASE + PAGE_SIZE * 16 - 0xC0;

impl TrampolineTable {
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            name_to_addr: HashMap::new(),
            data_symbols: HashMap::new(),
            next_data_addr: HLE_DATA_BASE,
            data_mapped_end: HLE_DATA_BASE,
            pthread_keys: HashMap::new(),
            next_pthread_key: 1,
            next_pthread_tid: 0x1001,
            pending_threads: HashMap::new(),
            pthread_exit_stack: Vec::new(),
            sigactions: HashMap::new(),
            sigmask: 0,
            mmap_backings: HashMap::new(),
            stdio_streams: HashMap::new(),
            dir_streams: HashMap::new(),
            asset_streams: HashMap::new(),
            asset_dirs: HashMap::new(),
            zlib_streams: HashMap::new(),
            prop_infos: HashMap::new(),
            loaded_modules: Vec::new(),
            last_dlerror: None,
            lcg48_state: 0x0000_1234_ABCD_330E,
            unimplemented_hits: HashMap::new(),
            errno_addr: crate::cpu::TLS_BASE + 0x100,
            initialized: false,
            pending_hle_events: [None, None, None],
            pending_hle_len: 0,
            rand_stub_warned: false,
            egl_str_cache: HashMap::new(),
            dl_phdr_cache: None,
            last_egl_error: 0x3000,
            strtok_state_ptr: 0,
            threads: crate::os::ThreadManager::new(),
        }
    }

    /// 清理所有绑定到 Guest 堆指针或瞬态设备状态的缓存（供快照回滚 / 磁带恢复 / 设备画像切换调用，防 UAF）
    pub(crate) fn clear_transient_caches(&mut self) {
        self.egl_str_cache.clear();
        self.dl_phdr_cache = None;
        self.last_egl_error = 0x3000;
    }

    /// 捕获与 Guest 堆地址强绑定的 HLE 运行时句柄/状态快照（供 `EmuSnapshot` 恢复，避免回滚后出现悬空 Guest 堆指针）
    pub(crate) fn capture_snapshot(&self) -> TrampolineSnapshot {
        TrampolineSnapshot {
            pthread_keys: self.pthread_keys.clone(),
            next_pthread_key: self.next_pthread_key,
            next_pthread_tid: self.next_pthread_tid,
            pending_threads: self.pending_threads.clone(),
            pthread_exit_stack: self.pthread_exit_stack.clone(),
            sigactions: self.sigactions.clone(),
            sigmask: self.sigmask,
            mmap_backings: self.mmap_backings.clone(),
            stdio_streams: self.stdio_streams.clone(),
            dir_streams: self.dir_streams.clone(),
            asset_streams: self.asset_streams.clone(),
            asset_dirs: self.asset_dirs.clone(),
            prop_infos: self.prop_infos.clone(),
            last_dlerror: self.last_dlerror.clone(),
            lcg48_state: self.lcg48_state,
            data_symbols: self.data_symbols.clone(),
            next_data_addr: self.next_data_addr,
            strtok_state_ptr: self.strtok_state_ptr,
            threads: self.threads.clone(),
        }
    }

    /// 恢复 HLE 运行时句柄/状态快照，并清理不可克隆的宿主机流与瞬态 Guest 指针缓存
    pub(crate) fn restore_snapshot(&mut self, snap: &TrampolineSnapshot) {
        self.pthread_keys = snap.pthread_keys.clone();
        self.next_pthread_key = snap.next_pthread_key;
        self.next_pthread_tid = snap.next_pthread_tid;
        self.pending_threads = snap.pending_threads.clone();
        self.pthread_exit_stack = snap.pthread_exit_stack.clone();
        self.sigactions = snap.sigactions.clone();
        self.sigmask = snap.sigmask;
        self.mmap_backings = snap.mmap_backings.clone();
        self.stdio_streams = snap.stdio_streams.clone();
        self.dir_streams = snap.dir_streams.clone();
        self.asset_streams = snap.asset_streams.clone();
        self.asset_dirs = snap.asset_dirs.clone();
        self.prop_infos = snap.prop_infos.clone();
        self.zlib_streams.clear();
        self.last_dlerror = snap.last_dlerror.clone();
        self.lcg48_state = snap.lcg48_state;
        self.data_symbols = snap.data_symbols.clone();
        self.next_data_addr = snap.next_data_addr;
        self.strtok_state_ptr = snap.strtok_state_ptr;
        self.threads = snap.threads.clone();
        self.clear_transient_caches();
    }

    pub(crate) fn clear_zlib_streams(&mut self) {
        self.zlib_streams.clear();
    }

    #[inline]
    pub(crate) fn push_hle_event(&mut self, ev: crate::tracer::HleOpEvent) {
        if self.pending_hle_len < self.pending_hle_events.len() {
            self.pending_hle_events[self.pending_hle_len] = Some(ev);
            self.pending_hle_len += 1;
        }
    }

    #[inline]
    pub(crate) fn drain_hle_events(&mut self) -> ([Option<crate::tracer::HleOpEvent>; 3], usize) {
        let out = self.pending_hle_events;
        let len = self.pending_hle_len;
        self.pending_hle_events = [None, None, None];
        self.pending_hle_len = 0;
        (out, len)
    }

    /// 同步已加载 ELF 模块元数据（供 `dlopen`/`dlsym`/`dladdr`/`dl_iterate_phdr` 查询）
    pub fn register_loaded_module(&mut self, entry: DlModuleEntry) {
        if let Some(existing) = self
            .loaded_modules
            .iter_mut()
            .find(|m| m.base_addr == entry.base_addr || m.name == entry.name)
        {
            *existing = entry;
        } else {
            self.loaded_modules.push(entry);
        }
        self.dl_phdr_cache = None;
    }

    /// 推进标准 POSIX 48-bit LCG (`X_{n+1} = (0x5DEECE66D * X_n + 0xB) mod 2^48`)
    fn next_lcg48(&mut self) -> u64 {
        self.lcg48_state = self
            .lcg48_state
            .wrapping_mul(0x5DEE_CE66D)
            .wrapping_add(0xB)
            & 0xFFFF_FFFF_FFFF;
        self.lcg48_state
    }

    /// 按符号名获取或预注册导入跳板地址（支持在 `emu.load` 之前或之后挂符号级 Hook）
    pub fn resolve_or_register_import<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
        name: &str,
    ) -> EmuResult<u64> {
        if let Some(&addr) = self.name_to_addr.get(name) {
            return Ok(addr);
        }
        let action = HleBuiltin::from_symbol(name)
            .unwrap_or_else(|| HleBuiltin::UnimplementedStub(name.to_string()));
        self.register(uc, mem, name, action)
    }

    /// 映射跳板区内存（初始映射 64KB，按需使用）
    pub fn init<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
    ) -> EmuResult<()> {
        if self.initialized {
            return Ok(());
        }
        mem.map_labeled(
            uc,
            TRAMPOLINE_BASE,
            PAGE_SIZE * 16,
            Prot::READ | Prot::EXEC,
            "[emu:hle_trampoline]",
            0,
        )?;
        let pthread_create_insns: [u32; 9] = [
            0xA9BE_7BFD, // stp x29, x30, [sp, #-32]!
            0xF900_0BF3, // str x19, [sp, #16]
            0xAA02_03F3, // mov x19, x2 (retval_slot)
            0xD63F_0020, // blr x1 (start_routine(x0=arg))
            0xF900_0260, // str x0, [x19]  <-- pthread_exit resume point (+16)
            0xD280_0000, // mov x0, #0
            0xF940_0BF3, // ldr x19, [sp, #16]
            0xA8C2_7BFD, // ldp x29, x30, [sp], #32
            ARM64_RET_INSN,
        ];
        for (i, insn) in pthread_create_insns.iter().enumerate() {
            mem.write_u32(uc, PTHREAD_CREATE_STUB_ADDR + (i as u64) * 4, *insn)?;
        }
        let stub_insns: [u32; 5] = [
            0xA9BF_7BFD, // stp x29, x30, [sp, #-16]!
            0xD63F_0020, // blr x1
            0xD280_0000, // mov x0, #0
            0xA8C1_7BFD, // ldp x29, x30, [sp], #16
            ARM64_RET_INSN,
        ];
        for (i, insn) in stub_insns.iter().enumerate() {
            mem.write_u32(uc, PTHREAD_ONCE_STUB_ADDR + (i as u64) * 4, *insn)?;
        }
        // __system_property_read_callback 跳板：调用 x9(x0=cookie, x1=name, x2=value, x3=serial)
        let prop_cb_insns: [u32; 4] = [
            0xA9BF_7BFD, // stp x29, x30, [sp, #-16]!
            0xD63F_0120, // blr x9
            0xA8C1_7BFD, // ldp x29, x30, [sp], #16
            ARM64_RET_INSN,
        ];
        for (i, insn) in prop_cb_insns.iter().enumerate() {
            mem.write_u32(uc, PROP_CALLBACK_STUB_ADDR + (i as u64) * 4, *insn)?;
        }
        // dl_iterate_phdr 回调循环跳板：x0=cb, x1=data, x2=info_array, x3=count (stride=64)
        let dl_iter_insns: [u32; 21] = [
            0xA9BD_7BFD, // [0]  stp x29, x30, [sp, #-48]!
            0xA901_53F3, // [1]  stp x19, x20, [sp, #16]
            0xA902_5BF5, // [2]  stp x21, x22, [sp, #32]
            0xAA00_03F3, // [3]  mov x19, x0 (cb)
            0xAA01_03F4, // [4]  mov x20, x1 (data)
            0xAA02_03F5, // [5]  mov x21, x2 (info ptr)
            0xAA03_03F6, // [6]  mov x22, x3 (count)
            0xD280_0000, // [7]  mov x0, #0
            0xB400_0136, // [8]  cbz x22, [17] (done)
            0xAA15_03E0, // [9]  mov x0, x21
            0xD280_0801, // [10] mov x1, #64
            0xAA14_03E2, // [11] mov x2, x20
            0xD63F_0260, // [12] blr x19
            0x3500_0080, // [13] cbnz w0, [17] (done; callback returns 32-bit int)
            0x9101_02B5, // [14] add x21, x21, #64
            0xD100_06D6, // [15] sub x22, x22, #1
            0x17FF_FFF8, // [16] b [8] (loop)
            0xA942_5BF5, // [17] ldp x21, x22, [sp, #32]
            0xA941_53F3, // [18] ldp x19, x20, [sp, #16]
            0xA8C3_7BFD, // [19] ldp x29, x30, [sp], #48
            ARM64_RET_INSN,
        ];
        for (i, insn) in dl_iter_insns.iter().enumerate() {
            mem.write_u32(uc, DL_ITERATE_STUB_ADDR + (i as u64) * 4, *insn)?;
        }
        self.init_builtin_data_symbols(uc, mem)?;
        self.initialized = true;
        self.strtok_state_ptr = 0;
        self.threads.reset_for_tape_restore();
        Ok(())
    }

    /// 判断符号名是否属于内置 libc/Bionic 全局数据符号（即使 `.dynsym` 为 `STT_NOTYPE` 也不得落入可执行跳板）
    pub fn is_builtin_data_symbol(name: &str) -> bool {
        matches!(
            name,
            "environ"
                | "__environ"
                | "_environ"
                | "__sF"
                | "stdin"
                | "stdout"
                | "stderr"
                | "__stack_chk_guard"
                | "optind"
                | "opterr"
                | "optopt"
                | "optarg"
                | "optreset"
                | "tzname"
                | "timezone"
                | "daylight"
                | "__progname"
                | "program_invocation_name"
                | "program_invocation_short_name"
                | "_ctype_"
        )
    }

    /// 在 `HLE_DATA_BASE` 可读可写区按对齐分配一段清零内存（按页增量映射，避免与 RX 跳板区混用）
    fn alloc_hle_data<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
        size: u64,
        align: u64,
    ) -> EmuResult<u64> {
        let eff_align = align.max(8);
        let addr = align_up(self.next_data_addr, eff_align);
        let alloc_len = align_up(size.max(8), 8);
        let end = addr
            .checked_add(alloc_len)
            .ok_or_else(|| crate::error::EmuError::Backend("HLE 数据区地址溢出".into()))?;
        let limit = HLE_DATA_BASE + HLE_DATA_SIZE;
        if end > limit {
            return Err(crate::error::EmuError::Backend(format!(
                "HLE 数据区容量不足: need {end:#x} > limit {limit:#x}"
            )));
        }
        let prev_mapped_end = self.data_mapped_end;
        if end > self.data_mapped_end {
            let map_start = self.data_mapped_end;
            let min_chunk = if map_start == HLE_DATA_BASE {
                PAGE_SIZE * 4
            } else {
                PAGE_SIZE
            };
            let map_end = align_up(end.max(map_start + min_chunk), PAGE_SIZE).min(limit);
            let map_size = map_end - map_start;
            mem.map_labeled(
                uc,
                map_start,
                map_size,
                Prot::READ | Prot::WRITE,
                "[emu:hle_data]",
                0,
            )?;
            self.data_mapped_end = map_end;
        }
        // 若复用了已映射页（如 EmuSnapshot 回滚后重用尾部区域），显式清零新切分字节以确保零初始化语义
        if addr < prev_mapped_end {
            let zero_len = (end.min(prev_mapped_end) - addr) as usize;
            if zero_len > 0 {
                let zeros = vec![0u8; zero_len];
                uc.mem_write(addr, &zeros)?;
            }
        }
        self.next_data_addr = end;
        Ok(addr)
    }

    /// 写入 NUL 结尾的常量 C 字符串到 HLE 数据区并返回其地址
    fn alloc_hle_cstr<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
        s: &str,
    ) -> EmuResult<u64> {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        let addr = self.alloc_hle_data(uc, mem, bytes.len() as u64, 8)?;
        uc.mem_write(addr, &bytes)?;
        Ok(addr)
    }

    /// 预初始化常用 libc / Bionic 全局数据符号（`environ` / `__sF` / `stdin`/`stdout`/`stderr` / `__stack_chk_guard` / `getopt` / `tzname` / `__progname` / `_ctype_`）
    /// 按符号及别名逐项幂等补齐：复用同组任一已有符号地址，绝不覆盖既有槽位，兼容旧版 `.rtape` 增量补初始化。
    fn init_builtin_data_symbols<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
    ) -> EmuResult<()> {
        // 1. environ / __environ / _environ (`char **environ`)：复用同组任一已有别名，缺失别名增量补齐
        const ENV_ALIASES: [&str; 3] = ["environ", "__environ", "_environ"];
        let environ_entry = if let Some(existing) = ENV_ALIASES
            .iter()
            .find_map(|&alias| self.data_symbols.get(alias).copied())
        {
            existing
        } else {
            const DEFAULT_ANDROID_ENV: &[&str] = &[
                "ANDROID_ROOT=/system",
                "ANDROID_DATA=/data",
                "ANDROID_ART_ROOT=/apex/com.android.art",
                "ANDROID_I18N_ROOT=/apex/com.android.i18n",
                "ANDROID_TZDATA_ROOT=/apex/com.android.tzdata",
                "ANDROID_STORAGE=/storage",
                "EXTERNAL_STORAGE=/sdcard",
                "PATH=/product/bin:/apex/com.android.runtime/bin:/apex/com.android.art/bin:/system_ext/bin:/system/bin:/system/xbin:/odm/bin:/vendor/bin:/vendor/xbin",
            ];
            let mut env_ptrs = Vec::with_capacity(DEFAULT_ANDROID_ENV.len() + 1);
            for &entry in DEFAULT_ANDROID_ENV {
                env_ptrs.push(self.alloc_hle_cstr(uc, mem, entry)?);
            }
            env_ptrs.push(0u64);
            let env_array_addr = self.alloc_hle_data(uc, mem, (env_ptrs.len() as u64) * 8, 16)?;
            for (i, ptr) in env_ptrs.iter().enumerate() {
                mem.write_u64(uc, env_array_addr + (i as u64) * 8, *ptr)?;
            }
            let environ_var_addr = self.alloc_hle_data(uc, mem, 8, 16)?;
            mem.write_u64(uc, environ_var_addr, env_array_addr)?;
            (environ_var_addr, 8)
        };
        for alias in ENV_ALIASES {
            self.data_symbols
                .entry(alias.to_string())
                .or_insert(environ_entry);
        }

        // 2. __sF (`FILE __sF[3]`) 与 `stdin` / `stdout` / `stderr` (`FILE *`)：基表与各标准流指针各自独立幂等补齐
        const BIONIC_FILE_SIZE: u64 = 152;
        let sf_base = if let Some(&(existing_sf, _)) = self.data_symbols.get("__sF") {
            existing_sf
        } else {
            let sf_base = self.alloc_hle_data(uc, mem, BIONIC_FILE_SIZE * 3, 16)?;
            for fd in 0..3i32 {
                let fp = sf_base + (fd as u64) * BIONIC_FILE_SIZE;
                write_bionic_file_struct(uc, fp, fd);
                self.stdio_streams.entry(fp).or_insert(StdioStream {
                    fd,
                    eof: false,
                    err: false,
                    ungetc_buf: None,
                    is_popen: false,
                    exit_status: 0,
                });
            }
            self.data_symbols
                .insert("__sF".to_string(), (sf_base, BIONIC_FILE_SIZE * 3));
            sf_base
        };
        for (i, name) in ["stdin", "stdout", "stderr"].iter().enumerate() {
            if !self.data_symbols.contains_key(*name) {
                let var_addr = self.alloc_hle_data(uc, mem, 8, 16)?;
                mem.write_u64(uc, var_addr, sf_base + (i as u64) * BIONIC_FILE_SIZE)?;
                self.data_symbols.insert((*name).to_string(), (var_addr, 8));
            }
        }

        // 3. __stack_chk_guard（与 TLS_SLOT_STACK_GUARD 保持一致）
        if !self.data_symbols.contains_key("__stack_chk_guard") {
            let guard_addr = self.alloc_hle_data(uc, mem, 8, 16)?;
            mem.write_u64(uc, guard_addr, crate::cpu::DEFAULT_STACK_GUARD)?;
            self.data_symbols
                .insert("__stack_chk_guard".to_string(), (guard_addr, 8));
        }

        // 4. getopt / 时区 / __progname 等高频 libc 数据符号
        for name in ["optind", "opterr"] {
            if !self.data_symbols.contains_key(name) {
                let addr = self.alloc_hle_data(uc, mem, 8, 8)?;
                mem.write_u32(uc, addr, 1)?;
                self.data_symbols.insert(name.to_string(), (addr, 8));
            }
        }
        for name in ["optopt", "optarg", "optreset", "timezone", "daylight"] {
            if !self.data_symbols.contains_key(name) {
                let addr = self.alloc_hle_data(uc, mem, 8, 8)?;
                self.data_symbols.insert(name.to_string(), (addr, 8));
            }
        }
        if !self.data_symbols.contains_key("tzname") {
            let utc_str = self.alloc_hle_cstr(uc, mem, "UTC")?;
            let tzname_addr = self.alloc_hle_data(uc, mem, 16, 16)?;
            mem.write_u64(uc, tzname_addr, utc_str)?;
            mem.write_u64(uc, tzname_addr + 8, utc_str)?;
            self.data_symbols
                .insert("tzname".to_string(), (tzname_addr, 16));
        }

        const PROGNAME_ALIASES: [&str; 3] = [
            "__progname",
            "program_invocation_name",
            "program_invocation_short_name",
        ];
        let prog_entry = if let Some(existing) = PROGNAME_ALIASES
            .iter()
            .find_map(|&alias| self.data_symbols.get(alias).copied())
        {
            existing
        } else {
            let prog_str = self.alloc_hle_cstr(uc, mem, "app_process64")?;
            let prog_var = self.alloc_hle_data(uc, mem, 8, 16)?;
            mem.write_u64(uc, prog_var, prog_str)?;
            (prog_var, 8)
        };
        for alias in PROGNAME_ALIASES {
            self.data_symbols
                .entry(alias.to_string())
                .or_insert(prog_entry);
        }

        // 5. Android Bionic `_ctype_` (`extern const char* _ctype_`)：
        // GOT 存 `&_ctype_`（8B 全局指针），解引用一次得到 257B 分类表基址（下标 0 对应 EOF=-1，下标 1+c 对应 ASCII c）
        if !self.data_symbols.contains_key("_ctype_") {
            let ctype_table = build_bionic_ctype_table();
            let ctype_table_addr = self.alloc_hle_data(uc, mem, ctype_table.len() as u64, 16)?;
            uc.mem_write(ctype_table_addr, &ctype_table)?;
            let ctype_var_addr = self.alloc_hle_data(uc, mem, 8, 16)?;
            mem.write_u64(uc, ctype_var_addr, ctype_table_addr)?;
            self.data_symbols
                .insert("_ctype_".to_string(), (ctype_var_addr, 8));
        }
        Ok(())
    }

    /// 解析内置 libc 数据符号（仅处理内置数据符号；必要时自动初始化或按旧 `.rtape` 延迟补齐缺失项）
    pub fn resolve_builtin_data_symbol<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
        name: &str,
    ) -> EmuResult<Option<u64>> {
        if !Self::is_builtin_data_symbol(name) {
            return Ok(None);
        }
        if !self.initialized {
            self.init(uc, mem)?;
        } else if self.data_mapped_end == HLE_DATA_BASE || !self.data_symbols.contains_key(name) {
            self.init_builtin_data_symbols(uc, mem)?;
        }
        Ok(self.data_symbols.get(name).map(|&(addr, _)| addr))
    }

    /// 通用 `STT_OBJECT` 兜底：为未实现的外部数据符号分配一段可读可写零内存并打 WARN，绝不填入可执行跳板地址
    pub fn alloc_unimplemented_data_symbol<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
        name: &str,
        sym_size: u64,
    ) -> EmuResult<u64> {
        if !self.initialized {
            self.init(uc, mem)?;
        } else if self.data_mapped_end == HLE_DATA_BASE {
            self.init_builtin_data_symbols(uc, mem)?;
        }
        if let Some(&(addr, alloc_size)) = self.data_symbols.get(name) {
            if sym_size > alloc_size {
                tracing::warn!(
                    target: "runidbg::linker",
                    symbol = name,
                    requested_size = sym_size,
                    allocated_size = alloc_size,
                    addr = format_args!("{addr:#x}"),
                    "跨模块复用同名未实现数据符号 (STT_OBJECT)，新请求尺寸大于已分配槽位"
                );
            }
            return Ok(addr);
        }
        let alloc_size = sym_size.clamp(64, 64 * 1024);
        let addr = self.alloc_hle_data(uc, mem, alloc_size, 16)?;
        tracing::warn!(
            target: "runidbg::linker",
            symbol = name,
            sym_size,
            alloc_size,
            addr = format_args!("{addr:#x}"),
            "未实现的数据符号 (STT_OBJECT)，已分配 RW 零内存替代可执行 HLE 跳板"
        );
        self.data_symbols
            .insert(name.to_string(), (addr, alloc_size));
        Ok(addr)
    }

    /// 查询已分配的 HLE 数据符号地址（供 `dlsym` / 跨模块 `STT_NOTYPE` 共享调用）
    pub fn get_data_symbol(&self, name: &str) -> Option<u64> {
        self.data_symbols.get(name).map(|&(addr, _)| addr)
    }

    /// 查询已分配的 HLE 数据符号地址并在新请求尺寸超出已分配槽位时发出 WARN
    pub fn get_data_symbol_checked(&self, name: &str, requested_size: u64) -> Option<u64> {
        let &(addr, alloc_size) = self.data_symbols.get(name)?;
        if requested_size > alloc_size {
            tracing::warn!(
                target: "runidbg::linker",
                symbol = name,
                requested_size,
                allocated_size = alloc_size,
                addr = format_args!("{addr:#x}"),
                "跨模块复用同名数据符号 (STT_OBJECT/STT_NOTYPE)，新请求尺寸大于已分配槽位"
            );
        }
        Some(addr)
    }

    /// 注册一个符号到跳板槽位，并写入 `RET`（Unicorn）或 `SVC #0x1001`（非 Unicorn）
    pub fn register<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
        name: &str,
        action: HleBuiltin,
    ) -> EmuResult<u64> {
        if !self.initialized {
            self.init(uc, mem)?;
        }
        if let Some(&addr) = self.name_to_addr.get(name) {
            return Ok(addr);
        }

        let slot_idx = self.slots.len() as u64;
        let addr = TRAMPOLINE_BASE + slot_idx * 4;
        let slot_insn = if uc.uses_svc_trampolines() {
            ARM64_SVC_HLE_INSN
        } else {
            ARM64_RET_INSN
        };
        mem.write_u32(uc, addr, slot_insn)?;
        self.slots.push(action);
        self.name_to_addr.insert(name.to_string(), addr);
        Ok(addr)
    }

    /// O(1) 按 PC 地址查找跳板动作
    #[inline]
    pub fn lookup(&self, pc: u64) -> Option<HleBuiltin> {
        if pc < TRAMPOLINE_BASE || !(pc - TRAMPOLINE_BASE).is_multiple_of(4) {
            return None;
        }
        let idx = ((pc - TRAMPOLINE_BASE) / 4) as usize;
        self.slots.get(idx).cloned()
    }

    pub fn get_addr(&self, name: &str) -> Option<u64> {
        self.name_to_addr.get(name).copied()
    }

    pub(crate) fn export_tape_state(&self) -> TrampolineTapeState {
        let mut slot_names = vec![String::new(); self.slots.len()];
        for (name, &addr) in &self.name_to_addr {
            if addr >= TRAMPOLINE_BASE && (addr - TRAMPOLINE_BASE).is_multiple_of(4) {
                let idx = ((addr - TRAMPOLINE_BASE) / 4) as usize;
                if idx < slot_names.len() {
                    slot_names[idx] = name.clone();
                }
            }
        }
        TrampolineTapeState {
            slot_names,
            pthread_keys: self.pthread_keys.iter().map(|(&k, &v)| (k, v)).collect(),
            next_pthread_key: self.next_pthread_key,
            next_pthread_tid: self.next_pthread_tid,
            pending_threads: self
                .pending_threads
                .iter()
                .map(|(&tid, &(f, a))| (tid, f, a))
                .collect(),
            pthread_exit_stack: self.pthread_exit_stack.clone(),
            sigactions: self.sigactions.iter().map(|(&k, &v)| (k, v)).collect(),
            sigmask: self.sigmask,
            mmap_backings: self
                .mmap_backings
                .iter()
                .map(|(&k, v)| (k, v.clone()))
                .collect(),
            stdio_streams: self
                .stdio_streams
                .iter()
                .map(|(&k, v)| (k, v.clone()))
                .collect(),
            dir_streams: self
                .dir_streams
                .iter()
                .map(|(&k, v)| (k, v.clone()))
                .collect(),
            asset_streams: self
                .asset_streams
                .iter()
                .map(|(&k, v)| (k, v.clone()))
                .collect(),
            asset_dirs: self
                .asset_dirs
                .iter()
                .map(|(&k, v)| (k, v.clone()))
                .collect(),
            prop_infos: self
                .prop_infos
                .iter()
                .map(|(&k, v)| (k, v.clone()))
                .collect(),
            last_dlerror: self.last_dlerror.clone(),
            loaded_modules: self.loaded_modules.clone(),
            lcg48_state: self.lcg48_state,
            errno_addr: self.errno_addr,
            hle_data: (self.data_mapped_end > HLE_DATA_BASE).then(|| HleDataTapeState {
                data_symbols: self
                    .data_symbols
                    .iter()
                    .map(|(k, &(a, sz))| (k.clone(), a, sz))
                    .collect(),
                next_data_addr: self.next_data_addr,
                data_mapped_end: self.data_mapped_end,
            }),
        }
    }

    /// 从 `.rtape` 恢复 HLE 跳板表元数据，并按目标后端重写全部 HLE 槽位指令（`RET` 或 `SVC #0x1001`）
    pub(crate) fn restore_tape_state_and_rewrite<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &MemoryManager,
        state: TrampolineTapeState,
    ) -> EmuResult<()> {
        if (state.slot_names.len() as u64).saturating_mul(4) > TRAMPOLINE_SIZE {
            return Err(crate::error::EmuError::Backend(format!(
                "磁带 HLE 跳板槽位数量超界: {}",
                state.slot_names.len()
            )));
        }
        let slot_insn = if uc.uses_svc_trampolines() {
            ARM64_SVC_HLE_INSN
        } else {
            ARM64_RET_INSN
        };
        self.slots.clear();
        self.name_to_addr.clear();
        self.clear_transient_caches();
        for (idx, name) in state.slot_names.into_iter().enumerate() {
            let addr = TRAMPOLINE_BASE + (idx as u64) * 4;
            let action = HleBuiltin::from_symbol(&name)
                .unwrap_or_else(|| HleBuiltin::UnimplementedStub(name.clone()));
            self.slots.push(action);
            if !name.is_empty() {
                self.name_to_addr.insert(name, addr);
            }
            mem.write_u32(uc, addr, slot_insn)?;
        }
        self.pthread_keys = state.pthread_keys.into_iter().collect();
        self.next_pthread_key = state.next_pthread_key;
        self.next_pthread_tid = state.next_pthread_tid;
        self.pending_threads = state
            .pending_threads
            .into_iter()
            .map(|(tid, f, a)| (tid, (f, a)))
            .collect();
        self.pthread_exit_stack = state.pthread_exit_stack;
        self.sigactions = state.sigactions.into_iter().collect();
        self.sigmask = state.sigmask;
        self.mmap_backings = state.mmap_backings.into_iter().collect();
        self.stdio_streams = state.stdio_streams.into_iter().collect();
        self.dir_streams = state.dir_streams.into_iter().collect();
        self.asset_streams = state.asset_streams.into_iter().collect();
        self.asset_dirs = state.asset_dirs.into_iter().collect();
        self.prop_infos = state.prop_infos.into_iter().collect();
        self.zlib_streams.clear();
        self.unimplemented_hits.clear();
        self.last_dlerror = state.last_dlerror;
        self.loaded_modules = state.loaded_modules;
        self.lcg48_state = state.lcg48_state;
        self.errno_addr = state.errno_addr;
        if let Some(hd) = state.hle_data {
            let mapped = mem.mapped_pages();
            let mut page = HLE_DATA_BASE;
            while page < hd.data_mapped_end {
                if !mapped.contains(&page) {
                    return Err(crate::error::EmuError::Backend(format!(
                        "磁带 HLE 数据区页 0x{page:x} 缺失（data_mapped_end=0x{:x}）",
                        hd.data_mapped_end
                    )));
                }
                page += PAGE_SIZE;
            }
            self.data_symbols = hd
                .data_symbols
                .into_iter()
                .map(|(k, a, sz)| (k, (a, sz)))
                .collect();
            self.next_data_addr = hd.next_data_addr;
            self.data_mapped_end = hd.data_mapped_end;
        } else {
            // 兼容旧版未含 [emu:hle_data] 的 .rtape：清空旧元数据，后续按需延迟重建映射
            self.data_symbols.clear();
            self.next_data_addr = HLE_DATA_BASE;
            self.data_mapped_end = HLE_DATA_BASE;
        }
        self.initialized = true;
        self.strtok_state_ptr = 0;
        self.threads.reset_for_tape_restore();
        Ok(())
    }
}

/// HLE 跳板表内存快照（供 `EmuSnapshot` 轻量回滚，保护 Guest 堆地址关联表不发生 UAF/错位）
#[derive(Debug, Clone)]
pub(crate) struct TrampolineSnapshot {
    pthread_keys: HashMap<u32, u64>,
    next_pthread_key: u32,
    next_pthread_tid: u64,
    pending_threads: HashMap<u64, (u64, u64)>,
    pthread_exit_stack: Vec<(u64, u64)>,
    sigactions: HashMap<i32, [u8; 32]>,
    sigmask: u64,
    mmap_backings: HashMap<u64, MmapFileBacking>,
    stdio_streams: HashMap<u64, StdioStream>,
    dir_streams: HashMap<u64, DirStream>,
    asset_streams: HashMap<u64, AssetStream>,
    asset_dirs: HashMap<u64, AssetDirStream>,
    prop_infos: HashMap<u64, PropInfoEntry>,
    last_dlerror: Option<String>,
    lcg48_state: u64,
    data_symbols: HashMap<String, (u64, u64)>,
    next_data_addr: u64,
    strtok_state_ptr: u64,
    threads: crate::os::ThreadManager,
}

/// HLE 数据符号区可序列化状态（供 `.rtape` 尾部扩展块 `"HLED"` 持久化，向后兼容旧磁带）
#[derive(Debug, Clone)]
pub(crate) struct HleDataTapeState {
    pub data_symbols: Vec<(String, u64, u64)>,
    pub next_data_addr: u64,
    pub data_mapped_end: u64,
}

/// HLE 跳板表可序列化状态（供 `.rtape` 磁带持久化与跨后端重写）
#[derive(Debug, Clone)]
pub(crate) struct TrampolineTapeState {
    pub slot_names: Vec<String>,
    pub pthread_keys: Vec<(u32, u64)>,
    pub next_pthread_key: u32,
    pub next_pthread_tid: u64,
    pub pending_threads: Vec<(u64, u64, u64)>,
    pub pthread_exit_stack: Vec<(u64, u64)>,
    pub sigactions: Vec<(i32, [u8; 32])>,
    pub sigmask: u64,
    pub mmap_backings: Vec<(u64, MmapFileBacking)>,
    pub stdio_streams: Vec<(u64, StdioStream)>,
    pub dir_streams: Vec<(u64, DirStream)>,
    pub asset_streams: Vec<(u64, AssetStream)>,
    pub asset_dirs: Vec<(u64, AssetDirStream)>,
    pub prop_infos: Vec<(u64, PropInfoEntry)>,
    pub last_dlerror: Option<String>,
    pub loaded_modules: Vec<DlModuleEntry>,
    pub lcg48_state: u64,
    pub errno_addr: u64,
    pub hle_data: Option<HleDataTapeState>,
}

/// 清零 152 字节 Guest `FILE` 结构体并同步写入 Bionic/简化偏移的 `_file` fd 字段（`+0x00` 与 `+0x12`）
fn write_bionic_file_struct<B: CpuBackend + ?Sized>(uc: &mut B, fp: u64, fd: i32) {
    let mut buf = [0u8; 152];
    buf[0..4].copy_from_slice(&fd.to_le_bytes());
    buf[0x12..0x14].copy_from_slice(&(fd as i16).to_le_bytes());
    let _ = uc.mem_write(fp, &buf);
}

/// 构造标准 Android Bionic `_ctype_` 257 字节 ASCII 分类表（下标 `0` 对应 `EOF=-1`，下标 `1 + c` 对应字符 `c`）。
///
/// 位掩码严格对齐 AOSP Bionic `<ctype.h>` / `/apex/com.android.runtime/lib64/bionic/libc.so`：
/// `_CTYPE_U=0x01`, `_CTYPE_L=0x02`, `_CTYPE_D=0x04`, `_CTYPE_S=0x08`,
/// `_CTYPE_P=0x10`, `_CTYPE_C=0x20`, `_CTYPE_X=0x40`, `_CTYPE_B=0x80`。
fn build_bionic_ctype_table() -> [u8; 257] {
    const U: u8 = 0x01;
    const L: u8 = 0x02;
    const D: u8 = 0x04;
    const S: u8 = 0x08;
    const P: u8 = 0x10;
    const C: u8 = 0x20;
    const X: u8 = 0x40;
    const B: u8 = 0x80;

    let mut table = [0u8; 257];
    // table[0] = 0 (EOF = -1)
    for ch in 0u8..=127u8 {
        table[1 + ch as usize] = match ch {
            0x00..=0x08 | 0x0e..=0x1f | 0x7f => C,
            0x09..=0x0d => C | S,
            0x20 => B | S,
            b'0'..=b'9' => D,
            b'A'..=b'F' => U | X,
            b'G'..=b'Z' => U,
            b'a'..=b'f' => L | X,
            b'g'..=b'z' => L,
            _ => P,
        };
    }
    table
}

/// 解析 C 风格十进制有符号整数前缀（兼容 `atoi` / `atol` / `atoll`）
fn parse_c_i64(s: &str) -> i64 {
    let bytes = s.trim_start().as_bytes();
    if bytes.is_empty() {
        return 0;
    }
    let (neg, start) = match bytes[0] {
        b'-' => (true, 1),
        b'+' => (false, 1),
        _ => (false, 0),
    };
    let mut end = start;
    while end < bytes.len() && bytes[end].is_ascii_digit() {
        end += 1;
    }
    if end == start {
        return 0;
    }
    let digits = &s.trim_start()[start..end];
    let val = digits.parse::<i64>().unwrap_or(0);
    if neg {
        val.wrapping_neg()
    } else {
        val
    }
}

/// 精简版 AAPCS64 `sscanf(input, fmt, ...)`（支持 `%d/%i/%u/%ld/%lu/%lld/%llu/%x/%X/%s/%c`）
fn run_guest_sscanf<B: CpuBackend + ?Sized>(uc: &mut B, input: &str, fmt: &str) -> i32 {
    run_guest_scanf_core(uc, input, fmt).0
}

fn run_guest_scanf_core<B: CpuBackend + ?Sized>(
    uc: &mut B,
    input: &str,
    fmt: &str,
) -> (i32, usize) {
    let mut in_pos = 0usize;
    let in_bytes = input.as_bytes();
    let fmt_bytes = fmt.as_bytes();
    let mut fi = 0usize;
    let mut arg_idx = 2usize; // x2..x7, 然后栈参
    let mut matched = 0i32;

    let read_arg_ptr = |uc: &B, idx: usize| -> u64 {
        const REGS: [RegisterARM64; 8] = [
            RegisterARM64::X0,
            RegisterARM64::X1,
            RegisterARM64::X2,
            RegisterARM64::X3,
            RegisterARM64::X4,
            RegisterARM64::X5,
            RegisterARM64::X6,
            RegisterARM64::X7,
        ];
        if idx < 8 {
            uc.reg_read(REGS[idx]).unwrap_or(0)
        } else {
            let sp = uc.reg_read(RegisterARM64::SP).unwrap_or(0);
            let mut b = [0u8; 8];
            let _ = uc.mem_read(sp + ((idx - 8) as u64) * 8, &mut b);
            u64::from_le_bytes(b)
        }
    };

    while fi < fmt_bytes.len() {
        if fmt_bytes[fi].is_ascii_whitespace() {
            while fi < fmt_bytes.len() && fmt_bytes[fi].is_ascii_whitespace() {
                fi += 1;
            }
            while in_pos < in_bytes.len() && in_bytes[in_pos].is_ascii_whitespace() {
                in_pos += 1;
            }
            continue;
        }
        if fmt_bytes[fi] != b'%' {
            if in_pos < in_bytes.len() && in_bytes[in_pos] == fmt_bytes[fi] {
                in_pos += 1;
                fi += 1;
                continue;
            }
            break;
        }
        fi += 1;
        if fi < fmt_bytes.len() && fmt_bytes[fi] == b'%' {
            if in_pos < in_bytes.len() && in_bytes[in_pos] == b'%' {
                in_pos += 1;
                fi += 1;
                continue;
            }
            break;
        }
        let suppress = if fi < fmt_bytes.len() && fmt_bytes[fi] == b'*' {
            fi += 1;
            true
        } else {
            false
        };
        let mut width: Option<usize> = None;
        while fi < fmt_bytes.len() && fmt_bytes[fi].is_ascii_digit() {
            width = Some(width.unwrap_or(0) * 10 + (fmt_bytes[fi] - b'0') as usize);
            fi += 1;
        }
        let mut is_long = false;
        while fi < fmt_bytes.len() && matches!(fmt_bytes[fi], b'l' | b'h' | b'z') {
            if fmt_bytes[fi] == b'l' || fmt_bytes[fi] == b'z' {
                is_long = true;
            }
            fi += 1;
        }
        if fi >= fmt_bytes.len() {
            break;
        }
        let spec = fmt_bytes[fi];
        fi += 1;

        match spec {
            b'd' | b'i' | b'u' | b'x' | b'X' => {
                while in_pos < in_bytes.len() && in_bytes[in_pos].is_ascii_whitespace() {
                    in_pos += 1;
                }
                let max_end = width
                    .map(|w| in_pos.saturating_add(w).min(in_bytes.len()))
                    .unwrap_or(in_bytes.len());
                let mut neg = false;
                if in_pos < max_end && matches!(in_bytes[in_pos], b'-' | b'+') {
                    neg = in_bytes[in_pos] == b'-';
                    in_pos += 1;
                }
                let mut radix = if matches!(spec, b'x' | b'X') { 16u32 } else { 10u32 };
                if matches!(spec, b'i' | b'x' | b'X')
                    && in_pos + 1 < max_end
                    && in_bytes[in_pos] == b'0'
                    && matches!(in_bytes[in_pos + 1], b'x' | b'X')
                {
                    radix = 16;
                    in_pos += 2;
                }
                let dstart = in_pos;
                while in_pos < max_end && (in_bytes[in_pos] as char).is_digit(radix) {
                    in_pos += 1;
                }
                if in_pos == dstart {
                    break;
                }
                let raw = &input[dstart..in_pos];
                let uval = u64::from_str_radix(raw, radix).unwrap_or(0);
                let val = if neg {
                    (uval as i64).wrapping_neg() as u64
                } else {
                    uval
                };
                if !suppress {
                    let dst = read_arg_ptr(uc, arg_idx);
                    arg_idx += 1;
                    if dst != 0 {
                        if is_long {
                            let _ = uc.mem_write(dst, &val.to_le_bytes());
                        } else {
                            let _ = uc.mem_write(dst, &(val as u32).to_le_bytes());
                        }
                    }
                    matched += 1;
                }
            }
            b's' => {
                while in_pos < in_bytes.len() && in_bytes[in_pos].is_ascii_whitespace() {
                    in_pos += 1;
                }
                let max_end = width
                    .map(|w| in_pos.saturating_add(w).min(in_bytes.len()))
                    .unwrap_or(in_bytes.len());
                let start = in_pos;
                while in_pos < max_end && !in_bytes[in_pos].is_ascii_whitespace() {
                    in_pos += 1;
                }
                if in_pos == start {
                    break;
                }
                if !suppress {
                    let dst = read_arg_ptr(uc, arg_idx);
                    arg_idx += 1;
                    if dst != 0 {
                        let mut out = in_bytes[start..in_pos].to_vec();
                        out.push(0);
                        let _ = uc.mem_write(dst, &out);
                    }
                    matched += 1;
                }
            }
            b'c' => {
                let count = width.unwrap_or(1);
                if in_pos + count > in_bytes.len() {
                    break;
                }
                if !suppress {
                    let dst = read_arg_ptr(uc, arg_idx);
                    arg_idx += 1;
                    if dst != 0 {
                        let _ = uc.mem_write(dst, &in_bytes[in_pos..in_pos + count]);
                    }
                    matched += 1;
                }
                in_pos += count;
            }
            b'[' => {
                // 解析 scanset `%[...]` 或 `%[^...]`（常用于解析 `/proc/self/maps`、`/proc/cpuinfo` 等）
                let negate = if fi < fmt_bytes.len() && fmt_bytes[fi] == b'^' {
                    fi += 1;
                    true
                } else {
                    false
                };
                let mut set = [false; 256];
                let mut first = true;
                while fi < fmt_bytes.len() {
                    let b = fmt_bytes[fi];
                    fi += 1;
                    if b == b']' && !first {
                        break;
                    }
                    first = false;
                    if fi + 1 < fmt_bytes.len() && fmt_bytes[fi] == b'-' && fmt_bytes[fi + 1] != b']'
                    {
                        let end_b = fmt_bytes[fi + 1];
                        fi += 2;
                        for c in b..=end_b {
                            set[c as usize] = true;
                        }
                    } else {
                        set[b as usize] = true;
                    }
                }
                let max_end = width
                    .map(|w| in_pos.saturating_add(w).min(in_bytes.len()))
                    .unwrap_or(in_bytes.len());
                let start = in_pos;
                while in_pos < max_end {
                    let in_set = set[in_bytes[in_pos] as usize];
                    if (negate && in_set) || (!negate && !in_set) {
                        break;
                    }
                    in_pos += 1;
                }
                if in_pos == start {
                    break;
                }
                if !suppress {
                    let dst = read_arg_ptr(uc, arg_idx);
                    arg_idx += 1;
                    if dst != 0 {
                        let mut out = in_bytes[start..in_pos].to_vec();
                        out.push(0);
                        let _ = uc.mem_write(dst, &out);
                    }
                    matched += 1;
                }
            }
            b'f' | b'g' | b'e' => {
                while in_pos < in_bytes.len() && in_bytes[in_pos].is_ascii_whitespace() {
                    in_pos += 1;
                }
                let max_end = width
                    .map(|w| in_pos.saturating_add(w).min(in_bytes.len()))
                    .unwrap_or(in_bytes.len());
                let start = in_pos;
                if in_pos < max_end && matches!(in_bytes[in_pos], b'+' | b'-') {
                    in_pos += 1;
                }
                while in_pos < max_end
                    && (in_bytes[in_pos].is_ascii_digit()
                        || matches!(in_bytes[in_pos], b'.' | b'e' | b'E' | b'+' | b'-'))
                {
                    in_pos += 1;
                }
                if in_pos == start {
                    break;
                }
                let val: f64 = input[start..in_pos].parse().unwrap_or(0.0);
                if !suppress {
                    let dst = read_arg_ptr(uc, arg_idx);
                    arg_idx += 1;
                    if dst != 0 {
                        if is_long {
                            let _ = uc.mem_write(dst, &val.to_le_bytes());
                        } else {
                            let _ = uc.mem_write(dst, &(val as f32).to_le_bytes());
                        }
                    }
                    matched += 1;
                }
            }
            b'n' => {
                if !suppress {
                    let dst = read_arg_ptr(uc, arg_idx);
                    arg_idx += 1;
                    if dst != 0 {
                        let _ = uc.mem_write(dst, &(in_pos as i32).to_le_bytes());
                    }
                }
            }
            _ => break,
        }
    }
    (matched, in_pos)
}

/// 按 AAPCS64 规则解析 `snprintf`/`sprintf` 变参格式化字符串
/// 支持 `%s`、`%d`/`%i`/`%u`、`%x`/`%X`、`%p`、`%c`、`%%` 以及宽度/零填充（如 `%02x`、`%08X`）
fn format_guest_printf<B: CpuBackend + ?Sized>(
    uc: &B,
    fmt: &str,
    first_gpr_idx: usize,
) -> String {
    const GPRS: [RegisterARM64; 8] = [
        RegisterARM64::X0,
        RegisterARM64::X1,
        RegisterARM64::X2,
        RegisterARM64::X3,
        RegisterARM64::X4,
        RegisterARM64::X5,
        RegisterARM64::X6,
        RegisterARM64::X7,
    ];
    let sp = uc.reg_read(RegisterARM64::SP).unwrap_or(0);
    let mut gpr = first_gpr_idx;
    let mut stack_off = 0u64;

    format_guest_printf_with_reader(uc, fmt, || {
        if gpr < GPRS.len() {
            let v = uc.reg_read(GPRS[gpr]).unwrap_or(0);
            gpr += 1;
            v
        } else {
            let mut buf = [0u8; 8];
            let v = if uc.mem_read(sp + stack_off, &mut buf).is_ok() {
                u64::from_le_bytes(buf)
            } else {
                0
            };
            stack_off += 8;
            v
        }
    })
}

/// 按 AAPCS64 `va_list` 结构解析 `vsnprintf`/`__vsnprintf_chk`/`vasprintf`
/// AAPCS64 `va_list` (32B): `{ __stack: u64, __gr_top: u64, __vr_top: u64, __gr_offs: i32, __vr_offs: i32 }`
fn format_guest_vprintf<B: CpuBackend + ?Sized>(uc: &B, fmt: &str, va_list_ptr: u64) -> String {
    if va_list_ptr == 0 {
        return fmt.to_string();
    }
    let mut raw = [0u8; 32];
    if uc.mem_read(va_list_ptr, &mut raw).is_err() {
        return fmt.to_string();
    }
    let mut stack_ptr = u64::from_le_bytes(raw[0..8].try_into().unwrap());
    let gr_top = u64::from_le_bytes(raw[8..16].try_into().unwrap());
    let mut gr_offs = i32::from_le_bytes(raw[24..28].try_into().unwrap());

    format_guest_printf_with_reader(uc, fmt, || {
        let addr = if gr_offs < 0 {
            let a = (gr_top as i64).wrapping_add(gr_offs as i64) as u64;
            gr_offs = gr_offs.saturating_add(8);
            a
        } else {
            let a = stack_ptr;
            stack_ptr = stack_ptr.wrapping_add(8);
            a
        };
        let mut buf = [0u8; 8];
        if uc.mem_read(addr, &mut buf).is_ok() {
            u64::from_le_bytes(buf)
        } else {
            0
        }
    })
}

fn format_guest_printf_with_reader<B: CpuBackend + ?Sized, F>(
    uc: &B,
    fmt: &str,
    mut next_arg: F,
) -> String
where
    F: FnMut() -> u64,
{

    let bytes = fmt.as_bytes();
    let mut out = String::with_capacity(fmt.len() + 32);
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] != b'%' {
            out.push(bytes[i] as char);
            i += 1;
            continue;
        }
        i += 1;
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b'%' {
            out.push('%');
            i += 1;
            continue;
        }

        let mut zero_pad = false;
        let mut width: usize = 0;
        if bytes[i] == b'0' {
            zero_pad = true;
            i += 1;
        }
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            width = width * 10 + (bytes[i] - b'0') as usize;
            i += 1;
        }
        // 跳过精度段（如 %.4s）
        if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        }
        let mut is_long = false;
        while i < bytes.len() && matches!(bytes[i], b'l' | b'h' | b'z') {
            if bytes[i] == b'l' || bytes[i] == b'z' {
                is_long = true;
            }
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }

        let spec = bytes[i] as char;
        i += 1;
        let val = next_arg();
        let formatted = match spec {
            's' => {
                if val == 0 {
                    "(null)".to_string()
                } else {
                    read_guest_cstr(uc, val, 4096)
                }
            }
            'd' | 'i' => {
                if is_long {
                    format!("{}", val as i64)
                } else {
                    format!("{}", val as i32)
                }
            }
            'u' => {
                if is_long {
                    format!("{val}")
                } else {
                    format!("{}", val as u32)
                }
            }
            'x' => {
                if is_long {
                    format!("{val:x}")
                } else {
                    format!("{:x}", val as u32)
                }
            }
            'X' => {
                if is_long {
                    format!("{val:X}")
                } else {
                    format!("{:X}", val as u32)
                }
            }
            'p' => format!("0x{val:x}"),
            'c' => format!("{}", (val as u8) as char),
            _ => format!("%{spec}"),
        };

        if width > formatted.len() {
            let pad_ch = if zero_pad { '0' } else { ' ' };
            for _ in 0..(width - formatted.len()) {
                out.push(pad_ch);
            }
        }
        out.push_str(&formatted);
    }

    out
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

/// 将标准 Linux 负错误码转换为 C 库约定（设置 `*__errno() = -res` 并返回 `-1`）
#[inline]
fn c_errno_ret<B: CpuBackend + ?Sized>(uc: &mut B, errno_addr: u64, res: i64) -> u64 {
    if res < 0 {
        let err = (-res) as i32;
        let _ = uc.mem_write(errno_addr, &err.to_le_bytes());
        u64::MAX
    } else {
        res as u64
    }
}

/// 按 Linux AArch64 ABI 填充 128 字节 `struct stat`
#[inline]
fn write_aarch64_stat<B: CpuBackend + ?Sized>(
    uc: &mut B,
    stat_buf: u64,
    mode: u32,
    size: u64,
) -> bool {
    let mut st = [0u8; 128];
    st[16..20].copy_from_slice(&mode.to_le_bytes());
    st[48..56].copy_from_slice(&size.to_le_bytes());
    st[56..60].copy_from_slice(&4096i32.to_le_bytes()); // st_blksize
    st[64..72].copy_from_slice(&(size.div_ceil(512) as i64).to_le_bytes()); // st_blocks
    uc.mem_write(stat_buf, &st).is_ok()
}

/// 标准 IEEE 802.3 zlib `crc32` 计算（多项式 `0xEDB88320`）
fn zlib_crc32(crc: u32, data: &[u8]) -> u32 {
    let mut c = !crc;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            let mask = (c & 1).wrapping_neg();
            c = (c >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !c
}

/// 将 Linux `PROT_READ/WRITE/EXEC` 转换为 Unicorn `Prot`
#[inline]
fn linux_prot_to_uc(prot: u64) -> Prot {
    let mut p = Prot::NONE;
    if prot & 0x1 != 0 {
        p |= Prot::READ;
    }
    if prot & 0x2 != 0 {
        p |= Prot::WRITE;
    }
    if prot & 0x4 != 0 {
        p |= Prot::EXEC;
    }
    if p == Prot::NONE {
        Prot::READ | Prot::WRITE
    } else {
        p
    }
}

/// 在 HLE 回调上下文中查询已分配数据符号；若为内置数据符号且尚未延迟重建（例如从旧版 `.rtape` 恢复），按需触发初始化
fn lookup_or_init_data_symbol<B, D, F>(uc: &mut B, get_state: &mut F, name: &str) -> Option<u64>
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

    let ret: u64 = match builtin {
        HleBuiltin::Malloc => {
            let alloc_sz = x0.max(1);
            let raw = {
                let (_, mem, _) = get_state(uc.get_data_mut());
                mem.alloc_heap(16 + alloc_sz).unwrap_or(0)
            };
            if raw != 0 {
                let _ = uc.mem_write(raw, &0x4845_4150_424C_4B31u64.to_le_bytes());
                let _ = uc.mem_write(raw + 8, &alloc_sz.to_le_bytes());
                let ptr = raw + 16;
                let (tramp, mem, _) = get_state(uc.get_data_mut());
                mem.record_heap_alloc(ptr, alloc_sz, caller_pc, "malloc");
                tramp.push_hle_event(crate::tracer::HleOpEvent {
                    kind: crate::tracer::ExtKind::HleMalloc,
                    subop_or_byte: 0,
                    aux_subop: 0,
                    dst: ptr,
                    src: 0,
                    len: alloc_sz,
                    caller_pc,
                });
                ptr
            } else {
                0
            }
        }
        HleBuiltin::Calloc => {
            let total = x0.saturating_mul(x1).max(1);
            let raw = {
                let (_, mem, _) = get_state(uc.get_data_mut());
                mem.alloc_heap(16 + total).unwrap_or(0)
            };
            if raw != 0 {
                let _ = uc.mem_write(raw, &0x4845_4150_424C_4B31u64.to_le_bytes());
                let _ = uc.mem_write(raw + 8, &total.to_le_bytes());
                let zeros = vec![0u8; total as usize];
                let _ = uc.mem_write(raw + 16, &zeros);
                let ptr = raw + 16;
                let (tramp, mem, _) = get_state(uc.get_data_mut());
                mem.record_heap_alloc(ptr, total, caller_pc, "calloc");
                tramp.push_hle_event(crate::tracer::HleOpEvent {
                    kind: crate::tracer::ExtKind::HleMalloc,
                    subop_or_byte: 1,
                    aux_subop: 0,
                    dst: ptr,
                    src: 0,
                    len: total,
                    caller_pc,
                });
                tramp.push_hle_event(crate::tracer::HleOpEvent {
                    kind: crate::tracer::ExtKind::HleMemset,
                    subop_or_byte: 0,
                    aux_subop: 2,
                    dst: ptr,
                    src: 0,
                    len: total,
                    caller_pc,
                });
                ptr
            } else {
                0
            }
        }
        HleBuiltin::Realloc => {
            let old_ptr = x0;
            if x1 == 0 {
                if old_ptr != 0 {
                    let (tramp, mem, _) = get_state(uc.get_data_mut());
                    mem.hle_free(old_ptr);
                    mem.record_heap_free(old_ptr, caller_pc);
                    tramp.push_hle_event(crate::tracer::HleOpEvent {
                        kind: crate::tracer::ExtKind::HleFree,
                        subop_or_byte: 0,
                        aux_subop: 0,
                        dst: old_ptr,
                        src: 0,
                        len: 0,
                        caller_pc,
                    });
                }
                0
            } else {
                let new_size = x1;
                let raw = {
                    let (_, mem, _) = get_state(uc.get_data_mut());
                    mem.alloc_heap(16 + new_size).unwrap_or(0)
                };
                if raw != 0 {
                    let _ = uc.mem_write(raw, &0x4845_4150_424C_4B31u64.to_le_bytes());
                    let _ = uc.mem_write(raw + 8, &new_size.to_le_bytes());
                    let new_ptr = raw + 16;
                    let mut copied_len = 0u64;
                    if old_ptr >= 16 {
                        let mut hdr = [0u8; 16];
                        if uc.mem_read(old_ptr - 16, &mut hdr).is_ok() {
                            let magic = u64::from_le_bytes(hdr[0..8].try_into().unwrap());
                            let old_sz = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
                            if magic == 0x4845_4150_424C_4B31 {
                                let copy_len = old_sz.min(new_size) as usize;
                                let mut data = vec![0u8; copy_len];
                                if uc.mem_read(old_ptr, &mut data).is_ok()
                                    && uc.mem_write(new_ptr, &data).is_ok()
                                {
                                    copied_len = copy_len as u64;
                                }
                            }
                        }
                    }
                    let (tramp, mem, _) = get_state(uc.get_data_mut());
                    mem.record_heap_alloc(new_ptr, new_size, caller_pc, "realloc");
                    tramp.push_hle_event(crate::tracer::HleOpEvent {
                        kind: crate::tracer::ExtKind::HleMalloc,
                        subop_or_byte: 2,
                        aux_subop: 0,
                        dst: new_ptr,
                        src: old_ptr,
                        len: new_size,
                        caller_pc,
                    });
                    if copied_len > 0 {
                        tramp.push_hle_event(crate::tracer::HleOpEvent {
                            kind: crate::tracer::ExtKind::HleMemcpy,
                            subop_or_byte: 2,
                            aux_subop: 0,
                            dst: new_ptr,
                            src: old_ptr,
                            len: copied_len,
                            caller_pc,
                        });
                    }
                    if old_ptr != 0 {
                        mem.hle_free(old_ptr);
                        mem.record_heap_free(old_ptr, caller_pc);
                        tramp.push_hle_event(crate::tracer::HleOpEvent {
                            kind: crate::tracer::ExtKind::HleFree,
                            subop_or_byte: 0,
                            aux_subop: 0,
                            dst: old_ptr,
                            src: 0,
                            len: 0,
                            caller_pc,
                        });
                    }
                    new_ptr
                } else {
                    0
                }
            }
        }
        HleBuiltin::PosixMemalign => {
            // int posix_memalign(void **memptr, size_t alignment, size_t size)
            let alignment = x1.max(16);
            let alloc_sz = x2.max(1);
            let raw = {
                let (_, mem, _) = get_state(uc.get_data_mut());
                mem.alloc_heap_aligned_with_header(alloc_sz, alignment)
                    .unwrap_or(0)
            };
            if raw != 0 && x0 != 0 {
                let aligned = raw + 16;
                let _ = uc.mem_write(raw, &0x4845_4150_424C_4B31u64.to_le_bytes());
                let _ = uc.mem_write(raw + 8, &alloc_sz.to_le_bytes());
                let _ = uc.mem_write(x0, &aligned.to_le_bytes());
                let (tramp, mem, _) = get_state(uc.get_data_mut());
                mem.record_heap_alloc(aligned, alloc_sz, caller_pc, "posix_memalign");
                tramp.push_hle_event(crate::tracer::HleOpEvent {
                    kind: crate::tracer::ExtKind::HleMalloc,
                    subop_or_byte: 3,
                    aux_subop: 0,
                    dst: aligned,
                    src: 0,
                    len: alloc_sz,
                    caller_pc,
                });
                0
            } else {
                if raw != 0 {
                    let (_, mem, _) = get_state(uc.get_data_mut());
                    mem.free_heap(raw);
                }
                12 // ENOMEM
            }
        }
        HleBuiltin::Free => {
            if x0 != 0 {
                let (tramp, mem, _) = get_state(uc.get_data_mut());
                mem.hle_free(x0);
                mem.record_heap_free(x0, caller_pc);
                tramp.push_hle_event(crate::tracer::HleOpEvent {
                    kind: crate::tracer::ExtKind::HleFree,
                    subop_or_byte: 0,
                    aux_subop: 0,
                    dst: x0,
                    src: 0,
                    len: 0,
                    caller_pc,
                });
            }
            0
        }
        HleBuiltin::CxaAtexit | HleBuiltin::NoopZero => 0,
        HleBuiltin::Memcpy | HleBuiltin::Memmove => {
            let len = x2 as usize;
            if len > 0 {
                let mut buf = vec![0u8; len];
                if uc.mem_read(x1, &mut buf).is_ok() && uc.mem_write(x0, &buf).is_ok() {
                    let subop = if matches!(builtin, HleBuiltin::Memmove) {
                        1
                    } else {
                        0
                    };
                    let (tramp, _, _) = get_state(uc.get_data_mut());
                    tramp.push_hle_event(crate::tracer::HleOpEvent {
                        kind: crate::tracer::ExtKind::HleMemcpy,
                        subop_or_byte: subop,
                        aux_subop: 0,
                        dst: x0,
                        src: x1,
                        len: x2,
                        caller_pc,
                    });
                }
            }
            x0
        }
        HleBuiltin::Memset => {
            let len = x2 as usize;
            if len > 0 {
                let byte = (x1 & 0xFF) as u8;
                let buf = vec![byte; len];
                if uc.mem_write(x0, &buf).is_ok() {
                    let (tramp, _, _) = get_state(uc.get_data_mut());
                    tramp.push_hle_event(crate::tracer::HleOpEvent {
                        kind: crate::tracer::ExtKind::HleMemset,
                        subop_or_byte: byte,
                        aux_subop: 0,
                        dst: x0,
                        src: byte as u64,
                        len: x2,
                        caller_pc,
                    });
                }
            }
            x0
        }
        HleBuiltin::Bzero => {
            let len = x1 as usize;
            if len > 0 {
                let buf = vec![0u8; len];
                if uc.mem_write(x0, &buf).is_ok() {
                    let (tramp, _, _) = get_state(uc.get_data_mut());
                    tramp.push_hle_event(crate::tracer::HleOpEvent {
                        kind: crate::tracer::ExtKind::HleMemset,
                        subop_or_byte: 0,
                        aux_subop: 1,
                        dst: x0,
                        src: 0,
                        len: x1,
                        caller_pc,
                    });
                }
            }
            0
        }
        HleBuiltin::Memcmp => {
            let len = x2 as usize;
            let mut a = vec![0u8; len];
            let mut b = vec![0u8; len];
            if len > 0 && uc.mem_read(x0, &mut a).is_ok() && uc.mem_read(x1, &mut b).is_ok() {
                match a.cmp(&b) {
                    std::cmp::Ordering::Less => (-1i64) as u64,
                    std::cmp::Ordering::Equal => 0,
                    std::cmp::Ordering::Greater => 1,
                }
            } else {
                0
            }
        }
        HleBuiltin::Memchr => {
            let needle = (x1 & 0xFF) as u8;
            let len = (x2 as usize).min(4 * 1024 * 1024);
            let mut buf = vec![0u8; len];
            if len > 0 && uc.mem_read(x0, &mut buf).is_ok() {
                buf.iter()
                    .position(|&b| b == needle)
                    .map(|p| x0 + p as u64)
                    .unwrap_or(0)
            } else {
                0
            }
        }
        HleBuiltin::Strlen => read_guest_cstr_bytes(uc, x0, 1024 * 1024).len() as u64,
        HleBuiltin::Strnlen => {
            let max_len = (x1 as usize).min(1024 * 1024);
            read_guest_cstr_bytes(uc, x0, max_len).len() as u64
        }
        HleBuiltin::Strcmp => {
            let a = read_guest_cstr_bytes(uc, x0, 1024 * 1024);
            let b = read_guest_cstr_bytes(uc, x1, 1024 * 1024);
            match a.cmp(&b) {
                std::cmp::Ordering::Less => (-1i64) as u64,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 1,
            }
        }
        HleBuiltin::Strncmp => {
            let n = (x2 as usize).min(1024 * 1024);
            let a = read_guest_cstr_bytes(uc, x0, n);
            let b = read_guest_cstr_bytes(uc, x1, n);
            match a.cmp(&b) {
                std::cmp::Ordering::Less => (-1i64) as u64,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 1,
            }
        }
        HleBuiltin::Strcasecmp => {
            let a: Vec<u8> = read_guest_cstr_bytes(uc, x0, 1024 * 1024)
                .into_iter()
                .map(|c| c.to_ascii_lowercase())
                .collect();
            let b: Vec<u8> = read_guest_cstr_bytes(uc, x1, 1024 * 1024)
                .into_iter()
                .map(|c| c.to_ascii_lowercase())
                .collect();
            match a.cmp(&b) {
                std::cmp::Ordering::Less => (-1i64) as u64,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 1,
            }
        }
        HleBuiltin::Strncasecmp => {
            let n = (x2 as usize).min(1024 * 1024);
            let a: Vec<u8> = read_guest_cstr_bytes(uc, x0, n)
                .into_iter()
                .map(|c| c.to_ascii_lowercase())
                .collect();
            let b: Vec<u8> = read_guest_cstr_bytes(uc, x1, n)
                .into_iter()
                .map(|c| c.to_ascii_lowercase())
                .collect();
            match a.cmp(&b) {
                std::cmp::Ordering::Less => (-1i64) as u64,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 1,
            }
        }
        HleBuiltin::Strcpy => {
            let mut src = read_guest_cstr_bytes(uc, x1, 1024 * 1024);
            src.push(0);
            let _ = uc.mem_write(x0, &src);
            x0
        }
        HleBuiltin::Strncpy => {
            let n = (x2 as usize).min(1024 * 1024);
            let src = read_guest_cstr_bytes(uc, x1, n);
            let mut dst = vec![0u8; n];
            let copy_len = src.len().min(n);
            dst[..copy_len].copy_from_slice(&src[..copy_len]);
            let _ = uc.mem_write(x0, &dst);
            x0
        }
        HleBuiltin::Strcat => {
            let dst_len = read_guest_cstr_bytes(uc, x0, 1024 * 1024).len();
            let mut src = read_guest_cstr_bytes(uc, x1, 1024 * 1024);
            src.push(0);
            let _ = uc.mem_write(x0 + dst_len as u64, &src);
            x0
        }
        HleBuiltin::Strchr => {
            let needle = (x1 & 0xFF) as u8;
            let bytes = read_guest_cstr_bytes(uc, x0, 1024 * 1024);
            if needle == 0 {
                x0 + bytes.len() as u64
            } else {
                bytes
                    .iter()
                    .position(|&b| b == needle)
                    .map(|p| x0 + p as u64)
                    .unwrap_or(0)
            }
        }
        HleBuiltin::Strrchr => {
            let needle = (x1 & 0xFF) as u8;
            let bytes = read_guest_cstr_bytes(uc, x0, 1024 * 1024);
            if needle == 0 {
                x0 + bytes.len() as u64
            } else {
                bytes
                    .iter()
                    .rposition(|&b| b == needle)
                    .map(|p| x0 + p as u64)
                    .unwrap_or(0)
            }
        }
        HleBuiltin::Strstr => {
            let hay = read_guest_cstr(uc, x0, 1024 * 1024);
            let needle = read_guest_cstr(uc, x1, 1024 * 1024);
            if needle.is_empty() {
                x0
            } else {
                hay.find(&needle).map(|p| x0 + p as u64).unwrap_or(0)
            }
        }
        HleBuiltin::Strspn => {
            let s = read_guest_cstr_bytes(uc, x0, 1024 * 1024);
            let accept = read_guest_cstr_bytes(uc, x1, 1024);
            s.iter().take_while(|b| accept.contains(b)).count() as u64
        }
        HleBuiltin::Strcspn => {
            let s = read_guest_cstr_bytes(uc, x0, 1024 * 1024);
            let reject = read_guest_cstr_bytes(uc, x1, 1024);
            s.iter().take_while(|b| !reject.contains(b)).count() as u64
        }
        HleBuiltin::Strdup => {
            let mut bytes = read_guest_cstr_bytes(uc, x0, 1024 * 1024);
            bytes.push(0);
            let alloc_sz = bytes.len() as u64;
            let raw = {
                let (_, mem, _) = get_state(uc.get_data_mut());
                mem.alloc_heap(16 + alloc_sz).unwrap_or(0)
            };
            if raw != 0 {
                let _ = uc.mem_write(raw, &0x4845_4150_424C_4B31u64.to_le_bytes());
                let _ = uc.mem_write(raw + 8, &alloc_sz.to_le_bytes());
                let _ = uc.mem_write(raw + 16, &bytes);
                let ptr = raw + 16;
                let (tramp, mem, _) = get_state(uc.get_data_mut());
                mem.record_heap_alloc(ptr, alloc_sz, caller_pc, "strdup");
                tramp.push_hle_event(crate::tracer::HleOpEvent {
                    kind: crate::tracer::ExtKind::HleMalloc,
                    subop_or_byte: 0,
                    aux_subop: 0,
                    dst: ptr,
                    src: 0,
                    len: alloc_sz,
                    caller_pc,
                });
                ptr
            } else {
                0
            }
        }
        HleBuiltin::Strtok => {
            let cur = if x0 != 0 {
                x0
            } else {
                get_state(uc.get_data_mut()).0.strtok_state_ptr
            };
            let (tok, next) = hle_strtok_step(uc, cur, x1);
            get_state(uc.get_data_mut()).0.strtok_state_ptr = next;
            tok
        }
        HleBuiltin::StrtokR => {
            if x2 == 0 {
                0
            } else {
                let cur = if x0 != 0 { x0 } else { read_guest_u64(uc, x2) };
                let (tok, next) = hle_strtok_step(uc, cur, x1);
                let _ = uc.mem_write(x2, &next.to_le_bytes());
                tok
            }
        }
        HleBuiltin::Snprintf => {
            // int snprintf(char *str, size_t size, const char *format, ...)
            let max_sz = x1 as usize;
            let fmt = read_guest_cstr(uc, x2, 4096);
            let formatted = format_guest_printf(uc, &fmt, 3);
            if max_sz > 0 && x0 != 0 {
                let bytes = formatted.as_bytes();
                let copy_len = bytes.len().min(max_sz - 1);
                let mut out = Vec::with_capacity(copy_len + 1);
                out.extend_from_slice(&bytes[..copy_len]);
                out.push(0);
                let _ = uc.mem_write(x0, &out);
            }
            formatted.len() as u64
        }
        HleBuiltin::SnprintfChk => {
            // int __snprintf_chk(char *dst, size_t size, int flags, size_t destlen, const char *fmt, ...)
            let max_sz = x1 as usize;
            let fmt_ptr = uc.reg_read(RegisterARM64::X4).unwrap_or(0);
            let fmt = read_guest_cstr(uc, fmt_ptr, 4096);
            let formatted = format_guest_printf(uc, &fmt, 5);
            if max_sz > 0 && x0 != 0 {
                let bytes = formatted.as_bytes();
                let copy_len = bytes.len().min(max_sz - 1);
                let mut out = Vec::with_capacity(copy_len + 1);
                out.extend_from_slice(&bytes[..copy_len]);
                out.push(0);
                let _ = uc.mem_write(x0, &out);
            }
            formatted.len() as u64
        }
        HleBuiltin::Sprintf => {
            // int sprintf(char *str, const char *format, ...)
            let fmt = read_guest_cstr(uc, x1, 4096);
            let formatted = format_guest_printf(uc, &fmt, 2);
            if x0 != 0 {
                let mut out = formatted.as_bytes().to_vec();
                out.push(0);
                let _ = uc.mem_write(x0, &out);
            }
            formatted.len() as u64
        }
        HleBuiltin::SprintfChk => {
            // int __sprintf_chk(char *dst, int flags, size_t destlen, const char *fmt, ...)
            let fmt_ptr = uc.reg_read(RegisterARM64::X3).unwrap_or(0);
            let fmt = read_guest_cstr(uc, fmt_ptr, 4096);
            let formatted = format_guest_printf(uc, &fmt, 4);
            if x0 != 0 {
                let mut out = formatted.as_bytes().to_vec();
                out.push(0);
                let _ = uc.mem_write(x0, &out);
            }
            formatted.len() as u64
        }
        HleBuiltin::Asprintf => {
            // int asprintf(char **strp, const char *format, ...)
            let fmt = read_guest_cstr(uc, x1, 4096);
            let formatted = format_guest_printf(uc, &fmt, 2);
            let mut out = formatted.as_bytes().to_vec();
            out.push(0);
            let alloc_sz = out.len() as u64;
            let raw = {
                let (_, mem, _) = get_state(uc.get_data_mut());
                mem.alloc_heap(16 + alloc_sz).unwrap_or(0)
            };
            if raw != 0 {
                let _ = uc.mem_write(raw, &0x4845_4150_424C_4B31u64.to_le_bytes());
                let _ = uc.mem_write(raw + 8, &alloc_sz.to_le_bytes());
                let ptr = raw + 16;
                let _ = uc.mem_write(ptr, &out);
                if x0 != 0 {
                    let _ = uc.mem_write(x0, &ptr.to_le_bytes());
                }
                let (tramp, mem, _) = get_state(uc.get_data_mut());
                mem.record_heap_alloc(ptr, alloc_sz, caller_pc, "asprintf");
                tramp.push_hle_event(crate::tracer::HleOpEvent {
                    kind: crate::tracer::ExtKind::HleMalloc,
                    subop_or_byte: 0,
                    aux_subop: 0,
                    dst: ptr,
                    src: 0,
                    len: alloc_sz,
                    caller_pc,
                });
                formatted.len() as u64
            } else {
                (-1i64) as u64
            }
        }
        HleBuiltin::Vasprintf => {
            // int vasprintf(char **strp, const char *format, va_list ap)
            let fmt = read_guest_cstr(uc, x1, 4096);
            let formatted = format_guest_vprintf(uc, &fmt, x2);
            let mut out = formatted.as_bytes().to_vec();
            out.push(0);
            let alloc_sz = out.len() as u64;
            let raw = {
                let (_, mem, _) = get_state(uc.get_data_mut());
                mem.alloc_heap(16 + alloc_sz).unwrap_or(0)
            };
            if raw != 0 {
                let _ = uc.mem_write(raw, &0x4845_4150_424C_4B31u64.to_le_bytes());
                let _ = uc.mem_write(raw + 8, &alloc_sz.to_le_bytes());
                let ptr = raw + 16;
                let _ = uc.mem_write(ptr, &out);
                if x0 != 0 {
                    let _ = uc.mem_write(x0, &ptr.to_le_bytes());
                }
                let (tramp, mem, _) = get_state(uc.get_data_mut());
                mem.record_heap_alloc(ptr, alloc_sz, caller_pc, "vasprintf");
                tramp.push_hle_event(crate::tracer::HleOpEvent {
                    kind: crate::tracer::ExtKind::HleMalloc,
                    subop_or_byte: 0,
                    aux_subop: 0,
                    dst: ptr,
                    src: 0,
                    len: alloc_sz,
                    caller_pc,
                });
                formatted.len() as u64
            } else {
                (-1i64) as u64
            }
        }
        HleBuiltin::Vsprintf => {
            // int vsprintf(char *str, const char *fmt, va_list ap)
            let fmt = read_guest_cstr(uc, x1, 4096);
            let formatted = format_guest_vprintf(uc, &fmt, x2);
            if x0 != 0 {
                let mut out = formatted.as_bytes().to_vec();
                out.push(0);
                let _ = uc.mem_write(x0, &out);
            }
            formatted.len() as u64
        }
        HleBuiltin::VsprintfChk => {
            // int __vsprintf_chk(char *dst, int flags, size_t destlen, const char *fmt, va_list ap)
            let fmt = read_guest_cstr(uc, x3, 4096);
            let formatted = format_guest_vprintf(uc, &fmt, x4);
            if x0 != 0 && x2 != 0 {
                let bytes = formatted.as_bytes();
                let copy_len = if x2 == u64::MAX {
                    bytes.len()
                } else {
                    bytes.len().min((x2 as usize).saturating_sub(1))
                };
                let mut out = Vec::with_capacity(copy_len + 1);
                out.extend_from_slice(&bytes[..copy_len]);
                out.push(0);
                let _ = uc.mem_write(x0, &out);
            }
            formatted.len() as u64
        }
        HleBuiltin::Vsnprintf => {
            // int vsnprintf(char *str, size_t size, const char *fmt, va_list ap)
            let max_sz = x1 as usize;
            let fmt = read_guest_cstr(uc, x2, 4096);
            let ap_ptr = uc.reg_read(RegisterARM64::X3).unwrap_or(0);
            let formatted = format_guest_vprintf(uc, &fmt, ap_ptr);
            if max_sz > 0 && x0 != 0 {
                let bytes = formatted.as_bytes();
                let copy_len = bytes.len().min(max_sz - 1);
                let mut out = Vec::with_capacity(copy_len + 1);
                out.extend_from_slice(&bytes[..copy_len]);
                out.push(0);
                let _ = uc.mem_write(x0, &out);
            }
            formatted.len() as u64
        }
        HleBuiltin::VsnprintfChk => {
            // int __vsnprintf_chk(char *dst, size_t size, int flags, size_t destlen, const char *fmt, va_list ap)
            let max_sz = x1 as usize;
            let fmt_ptr = uc.reg_read(RegisterARM64::X4).unwrap_or(0);
            let ap_ptr = uc.reg_read(RegisterARM64::X5).unwrap_or(0);
            let fmt = read_guest_cstr(uc, fmt_ptr, 4096);
            let formatted = format_guest_vprintf(uc, &fmt, ap_ptr);
            if max_sz > 0 && x0 != 0 {
                let bytes = formatted.as_bytes();
                let copy_len = bytes.len().min(max_sz - 1);
                let mut out = Vec::with_capacity(copy_len + 1);
                out.extend_from_slice(&bytes[..copy_len]);
                out.push(0);
                let _ = uc.mem_write(x0, &out);
            }
            formatted.len() as u64
        }
        HleBuiltin::Strerror => {
            let msg_addr = {
                let (table, _, _) = get_state(uc.get_data_mut());
                table.errno_addr + 8
            };
            let msg = format!("errno {}\0", x0 as i32);
            let _ = uc.mem_write(msg_addr, msg.as_bytes());
            msg_addr
        }
        HleBuiltin::Open => {
            // int open(const char *path, int flags, mode_t mode) / __open_2(path, flags)
            let path = read_guest_cstr(uc, x0, 512);
            let (errno_addr, res) = {
                let (table, mem, vfs) = get_state(uc.get_data_mut());
                (table.errno_addr, vfs.open_with_flags(&path, x1 as u32, mem))
            };
            c_errno_ret(uc, errno_addr, res)
        }
        HleBuiltin::Close => {
            let (errno_addr, res) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                (table.errno_addr, vfs.close(x0 as i32))
            };
            c_errno_ret(uc, errno_addr, res)
        }
        HleBuiltin::Read => {
            // ssize_t read(int fd, void *buf, size_t count)
            let count = (x2 as usize).min(16 * 1024 * 1024);
            let (errno_addr, res) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                (table.errno_addr, vfs.read(x0 as i32, count))
            };
            match res {
                Ok(data) => {
                    if !data.is_empty() && x1 != 0 {
                        let _ = uc.mem_write(x1, &data);
                    }
                    data.len() as u64
                }
                Err(e) => c_errno_ret(uc, errno_addr, e),
            }
        }
        HleBuiltin::Write => {
            // ssize_t write(int fd, const void *buf, size_t count)
            let count = (x2 as usize).min(16 * 1024 * 1024);
            let mut buf = vec![0u8; count];
            if count > 0 && x1 != 0 {
                let _ = uc.mem_read(x1, &mut buf);
            }
            let (errno_addr, res) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                (table.errno_addr, vfs.write(x0 as i32, &buf))
            };
            c_errno_ret(uc, errno_addr, res)
        }
        HleBuiltin::Pread => {
            // ssize_t pread(int fd, void *buf, size_t count, off_t offset)
            let count = (x2 as usize).min(16 * 1024 * 1024);
            let offset = uc.reg_read(RegisterARM64::X3).unwrap_or(0) as usize;
            let (errno_addr, res) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                (table.errno_addr, vfs.read_at(x0 as i32, offset, count))
            };
            match res {
                Some(data) => {
                    if !data.is_empty() && x1 != 0 {
                        let _ = uc.mem_write(x1, &data);
                    }
                    data.len() as u64
                }
                None => c_errno_ret(uc, errno_addr, crate::os::vfs::EBADF),
            }
        }
        HleBuiltin::Pwrite => {
            // ssize_t pwrite(int fd, const void *buf, size_t count, off_t offset)
            let count = (x2 as usize).min(16 * 1024 * 1024);
            let offset = uc.reg_read(RegisterARM64::X3).unwrap_or(0) as usize;
            let mut buf = vec![0u8; count];
            if count > 0 && x1 != 0 {
                let _ = uc.mem_read(x1, &mut buf);
            }
            let (errno_addr, res) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                (table.errno_addr, vfs.write_at(x0 as i32, offset, &buf))
            };
            c_errno_ret(uc, errno_addr, res)
        }
        HleBuiltin::Lseek => {
            let (errno_addr, res) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                (table.errno_addr, vfs.lseek(x0 as i32, x1 as i64, x2 as i32))
            };
            c_errno_ret(uc, errno_addr, res)
        }
        HleBuiltin::Fstat => {
            let (errno_addr, res) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                (table.errno_addr, vfs.fstat_fd(x0 as i32))
            };
            match res {
                Ok((mode, size)) => {
                    if x1 != 0 && write_aarch64_stat(uc, x1, mode, size) {
                        0
                    } else {
                        c_errno_ret(uc, errno_addr, crate::os::vfs::EINVAL)
                    }
                }
                Err(e) => c_errno_ret(uc, errno_addr, e),
            }
        }
        builtin @ (HleBuiltin::Stat | HleBuiltin::Lstat) => {
            let follow_symlinks = matches!(builtin, HleBuiltin::Stat);
            let path = read_guest_cstr(uc, x0, 512);
            let (errno_addr, res) = {
                let (table, mem, vfs) = get_state(uc.get_data_mut());
                (
                    table.errno_addr,
                    vfs.stat_path_with_follow(&path, mem, follow_symlinks),
                )
            };
            match res {
                Ok((mode, size)) => {
                    if x1 != 0 && write_aarch64_stat(uc, x1, mode, size) {
                        0
                    } else {
                        c_errno_ret(uc, errno_addr, crate::os::vfs::EINVAL)
                    }
                }
                Err(e) => c_errno_ret(uc, errno_addr, e),
            }
        }
        HleBuiltin::Ftruncate => {
            let (errno_addr, res) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                (table.errno_addr, vfs.ftruncate(x0 as i32, x1))
            };
            c_errno_ret(uc, errno_addr, res)
        }
        HleBuiltin::Access => {
            let path = read_guest_cstr(uc, x0, 512);
            let (errno_addr, res) = {
                let (table, mem, vfs) = get_state(uc.get_data_mut());
                (table.errno_addr, vfs.access(&path, mem))
            };
            c_errno_ret(uc, errno_addr, res)
        }
        HleBuiltin::Faccessat => {
            // int faccessat(int dirfd, const char *pathname, int mode, int flags)
            let dirfd = x0 as i32;
            let mode = x2 as u32;
            let flags = x3 as u32;
            let mut probe = [0u8; 1];
            let valid_ptr = x1 != 0 && uc.mem_read(x1, &mut probe).is_ok();
            let raw_path = if valid_ptr {
                read_guest_cstr(uc, x1, 1024)
            } else {
                String::new()
            };
            let (errno_addr, res) = {
                let (table, mem, vfs) = get_state(uc.get_data_mut());
                let r = if !valid_ptr {
                    -14 // -EFAULT
                } else {
                    vfs.faccessat(dirfd, &raw_path, mode, flags, mem)
                };
                (table.errno_addr, r)
            };
            c_errno_ret(uc, errno_addr, res)
        }
        HleBuiltin::Sysinfo => {
            // int sysinfo(struct sysinfo *info)
            let errno_addr = get_state(uc.get_data_mut()).0.errno_addr;
            if x0 == 0 {
                c_errno_ret(uc, errno_addr, -14)
            } else {
                let info_buf = {
                    let (_, _, vfs) = get_state(uc.get_data_mut());
                    crate::os::syscall::build_linux_sysinfo(vfs)
                };
                if uc.mem_write(x0, &info_buf).is_err() {
                    c_errno_ret(uc, errno_addr, -14)
                } else {
                    0
                }
            }
        }
        HleBuiltin::Getenv => {
            // char *getenv(const char *name) — 从 Guest 内存 `*environ` 数组按原始字节检索 `<name>=<value>` 并返回指向 `<value>` 的指针
            let name = if x0 == 0 {
                Vec::new()
            } else {
                read_guest_cstr_bytes(uc, x0, 256)
            };
            if name.is_empty() || name.contains(&b'=') {
                0
            } else {
                let env_var_addr = lookup_or_init_data_symbol(uc, get_state, "environ");
                let mut found = 0u64;
                if let Some(var_addr) = env_var_addr {
                    let envp = read_guest_u64(uc, var_addr);
                    if envp != 0 {
                        for idx in 0..256u64 {
                            let entry_ptr = read_guest_u64(uc, envp.wrapping_add(idx * 8));
                            if entry_ptr == 0 {
                                break;
                            }
                            let entry_bytes = read_guest_cstr_bytes(uc, entry_ptr, 1024);
                            if entry_bytes.len() > name.len()
                                && entry_bytes[..name.len()] == name[..]
                                && entry_bytes[name.len()] == b'='
                            {
                                found = entry_ptr.wrapping_add((name.len() + 1) as u64);
                                break;
                            }
                        }
                    }
                }
                found
            }
        }
        HleBuiltin::Mkdir => {
            let path = read_guest_cstr(uc, x0, 512);
            let (errno_addr, res) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                (table.errno_addr, vfs.mkdir(&path))
            };
            c_errno_ret(uc, errno_addr, res)
        }
        HleBuiltin::Unlink => {
            let path = read_guest_cstr(uc, x0, 512);
            let (errno_addr, res) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                (table.errno_addr, vfs.unlink(&path))
            };
            c_errno_ret(uc, errno_addr, res)
        }
        HleBuiltin::Rename => {
            let old_path = read_guest_cstr(uc, x0, 512);
            let new_path = read_guest_cstr(uc, x1, 512);
            let (errno_addr, res) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                (table.errno_addr, vfs.rename(&old_path, &new_path))
            };
            c_errno_ret(uc, errno_addr, res)
        }
        HleBuiltin::Mmap => {
            // void *mmap(void *addr, size_t length, int prot, int flags, int fd, off_t offset)
            let hint = x0;
            let len = x1;
            let perms = linux_prot_to_uc(x2);
            let fd = uc.reg_read(RegisterARM64::X4).unwrap_or(u64::MAX) as i32;
            let offset = uc.reg_read(RegisterARM64::X5).unwrap_or(0) as usize;

            let aligned_len = align_up(len.max(PAGE_SIZE), PAGE_SIZE);
            let file_path = if fd >= 0 {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                vfs.fd_path(fd).map(str::to_string)
            } else {
                None
            };

            // MAP_SHARED 一致性：若该文件已有活跃 mmap 映射，先将其脏页刷回 VFS 再读取
            if let Some(ref target_path) = file_path {
                let existing: Vec<(u64, MmapFileBacking)> = {
                    let (table, _, _) = get_state(uc.get_data_mut());
                    table
                        .mmap_backings
                        .iter()
                        .filter(|(_, b)| b.path == *target_path)
                        .map(|(&a, b)| (a, b.clone()))
                        .collect()
                };
                for (old_addr, b) in existing {
                    let mut buf = vec![0u8; b.len];
                    if b.len > 0 && uc.mem_read(old_addr, &mut buf).is_ok() {
                        let (_, _, vfs) = get_state(uc.get_data_mut());
                        vfs.write_at_path(&b.path, b.offset, &buf);
                    }
                }
            }

            let file_bytes = if fd >= 0 {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                vfs.read_at(fd, offset, len as usize)
            } else {
                None
            };

            let flags = uc.reg_read(RegisterARM64::X3).unwrap_or(0);
            let map_fixed = (flags & 0x10) != 0;
            let req_hint = if map_fixed && hint != 0 { hint } else { 0 };

            let label = file_path
                .as_deref()
                .map(|p| format!("[mmap:{p}]"))
                .unwrap_or_else(|| "[anon:hle_mmap]".to_string());

            let mapped_addr = {
                let mut tmp_mem =
                    std::mem::replace(get_state(uc.get_data_mut()).1, MemoryManager::new(0, 0));
                let res = tmp_mem.mmap(uc, req_hint, aligned_len, perms, label, offset as u64);
                *get_state(uc.get_data_mut()).1 = tmp_mem;
                res.ok()
            };

            if let Some(addr) = mapped_addr {
                if let Some(bytes) = file_bytes {
                    if !bytes.is_empty() {
                        let _ = uc.mem_write(addr, &bytes);
                    }
                }
                if let Some(path) = file_path {
                    let (table, _, _) = get_state(uc.get_data_mut());
                    table.mmap_backings.insert(
                        addr,
                        MmapFileBacking {
                            path,
                            offset,
                            len: len as usize,
                        },
                    );
                }
                addr
            } else {
                u64::MAX // MAP_FAILED
            }
        }
        HleBuiltin::Msync => {
            // int msync(void *addr, size_t length, int flags)
            let backing = {
                let (table, _, _) = get_state(uc.get_data_mut());
                table.mmap_backings.get(&x0).cloned()
            };
            if let Some(b) = backing {
                let sync_len = (x1 as usize).min(b.len);
                let mut buf = vec![0u8; sync_len];
                if sync_len > 0 && uc.mem_read(x0, &mut buf).is_ok() {
                    let (_, _, vfs) = get_state(uc.get_data_mut());
                    vfs.write_at_path(&b.path, b.offset, &buf);
                }
            }
            0
        }
        HleBuiltin::Munmap => {
            // int munmap(void *addr, size_t length)
            let backing = {
                let (table, _, _) = get_state(uc.get_data_mut());
                table.mmap_backings.remove(&x0)
            };
            if let Some(b) = backing {
                let mut buf = vec![0u8; b.len];
                if b.len > 0 && uc.mem_read(x0, &mut buf).is_ok() {
                    let (_, _, vfs) = get_state(uc.get_data_mut());
                    vfs.write_at_path(&b.path, b.offset, &buf);
                }
            }
            let aligned_len = align_up(x1.max(PAGE_SIZE), PAGE_SIZE);
            let mut tmp_mem =
                std::mem::replace(get_state(uc.get_data_mut()).1, MemoryManager::new(0, 0));
            let _ = tmp_mem.munmap(uc, align_down(x0, PAGE_SIZE), aligned_len);
            *get_state(uc.get_data_mut()).1 = tmp_mem;
            0
        }
        HleBuiltin::Atoi => {
            let s = read_guest_cstr(uc, x0, 64);
            parse_c_i64(&s) as i32 as i64 as u64
        }
        HleBuiltin::Atol => {
            let s = read_guest_cstr(uc, x0, 128);
            parse_c_i64(&s) as u64
        }
        HleBuiltin::Sscanf => {
            // int sscanf(const char *str, const char *format, ...)
            let input = read_guest_cstr(uc, x0, 4096);
            let fmt = read_guest_cstr(uc, x1, 1024);
            run_guest_sscanf(uc, &input, &fmt) as u64
        }
        HleBuiltin::Strtol => {
            let s = read_guest_cstr(uc, x0, 128);
            let base = (x2 as u32).clamp(0, 36);
            let trimmed = s.trim();
            let parsed = if base == 0 {
                if let Some(hex) = trimmed.strip_prefix("0x").or_else(|| trimmed.strip_prefix("0X"))
                {
                    i64::from_str_radix(hex, 16).unwrap_or(0)
                } else {
                    trimmed.parse::<i64>().unwrap_or(0)
                }
            } else {
                i64::from_str_radix(trimmed.trim_start_matches("0x"), base).unwrap_or(0)
            };
            if x1 != 0 {
                let end_ptr = x0 + s.len() as u64;
                let _ = uc.mem_write(x1, &end_ptr.to_le_bytes());
            }
            parsed as u64
        }
        HleBuiltin::SystemPropertyGet => {
            let key = read_guest_cstr(uc, x0, 256);
            let val = {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                vfs.get_property(&key).unwrap_or("").to_string()
            };
            let mut bytes = val.as_bytes().to_vec();
            bytes.push(0);
            let _ = uc.mem_write(x1, &bytes);
            val.len() as u64
        }
        HleBuiltin::AndroidLogPrint => {
            let tag = read_guest_cstr(uc, x1, 128);
            let fmt = read_guest_cstr(uc, x2, 512);
            let (_, _, vfs) = get_state(uc.get_data_mut());
            vfs.breadcrumbs()
                .push(format!("[android_log/{tag}] {fmt}"));
            tracing::info!(target: "runidbg::hle", tag = %tag, "{fmt}");
            fmt.len() as u64
        }
        HleBuiltin::AndroidLogVprint => {
            // int __android_log_vprint(int prio, const char *tag, const char *fmt, va_list ap)
            let tag = read_guest_cstr(uc, x1, 128);
            let fmt = read_guest_cstr(uc, x2, 4096);
            let formatted = format_guest_vprintf(uc, &fmt, x3);
            let (_, _, vfs) = get_state(uc.get_data_mut());
            vfs.breadcrumbs()
                .push(format!("[android_log/{tag}] {formatted}"));
            tracing::info!(target: "runidbg::hle", tag = %tag, "{formatted}");
            formatted.len() as u64
        }
        HleBuiltin::Ptrace => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            vfs.breadcrumbs()
                .push(format!("[HLE ptrace(req=0x{x0:x})] -> 0"));
            0
        }
        HleBuiltin::Errno => {
            let (table, _, _) = get_state(uc.get_data_mut());
            table.errno_addr
        }
        HleBuiltin::Getauxval => {
            let (val, errno_addr, errno_opt) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                let eaddr = table.errno_addr;
                if let Some(v) = vfs.get_auxv(x0) {
                    (v, eaddr, None)
                } else {
                    match x0 {
                        6 => (PAGE_SIZE, eaddr, None),            // AT_PAGESZ
                        11..=14 => (u64::from(vfs.uid), eaddr, None), // AT_UID / AT_EUID / AT_GID / AT_EGID
                        16 | 26 => (0, eaddr, None),              // AT_HWCAP / AT_HWCAP2（默认 0，可用 set_auxv 覆写）
                        23 => (0, eaddr, None),                   // AT_SECURE
                        other => {
                            vfs.diag().record_missing_auxv(other);
                            (0, eaddr, Some(2i32)) // ENOENT（仅未命中时按 glibc/Bionic 语义设置 errno）
                        }
                    }
                }
            };
            if let Some(errno_val) = errno_opt {
                if errno_addr != 0 {
                    let _ = uc.mem_write(errno_addr, &errno_val.to_le_bytes());
                }
            }
            val
        }
        HleBuiltin::Getpagesize => PAGE_SIZE,
        HleBuiltin::Sysconf => match x0 as i32 {
            39 | 40 => PAGE_SIZE, // Bionic _SC_PAGESIZE / _SC_PAGE_SIZE
            96 | 97 => 4,         // Bionic _SC_NPROCESSORS_CONF / _SC_NPROCESSORS_ONLN
            _ => 0,
        },
        HleBuiltin::Crc32 => {
            // uLong crc32(uLong crc, const Bytef *buf, uInt len)
            if x1 == 0 {
                0
            } else {
                let len = (x2 as u32 as usize).min(16 * 1024 * 1024);
                let mut buf = vec![0u8; len];
                if len > 0 && uc.mem_read(x1, &mut buf).is_ok() {
                    zlib_crc32(x0 as u32, &buf) as u64
                } else {
                    x0 as u32 as u64
                }
            }
        }
        HleBuiltin::Arc4Random => {
            let (tramp, _, vfs) = get_state(uc.get_data_mut());
            let mut b = [0u8; 4];
            vfs.fill_random(&mut b);
            let val = u32::from_le_bytes(b) as u64;
            tramp.push_hle_event(crate::tracer::HleOpEvent {
                kind: crate::tracer::ExtKind::HleSource,
                subop_or_byte: 1, // arc4random
                aux_subop: 0,
                dst: 0,
                src: val,
                len: 4,
                caller_pc,
            });
            val
        }
        HleBuiltin::Rand => {
            let (tramp, _, vfs) = get_state(uc.get_data_mut());
            if !tramp.rand_stub_warned {
                tramp.rand_stub_warned = true;
                tracing::warn!(
                    target: "runidbg::hle",
                    "rand()/random() 当前使用独立确定性 PRNG 桩实现（xorshift64，与 /dev/urandom 隔离，非真 glibc TYPE_3 状态机）；如需特定序列请用 emu.hook.importReplace(\"rand\", ...) 替换"
                );
            }
            let val = vfs.next_libc_rand() as u64;
            tramp.push_hle_event(crate::tracer::HleOpEvent {
                kind: crate::tracer::ExtKind::HleSource,
                subop_or_byte: 0, // rand
                aux_subop: 0,
                dst: 0,
                src: val,
                len: 4,
                caller_pc,
            });
            val
        }
        HleBuiltin::Srand => {
            let (tramp, _, vfs) = get_state(uc.get_data_mut());
            if !tramp.rand_stub_warned {
                tramp.rand_stub_warned = true;
                tracing::warn!(
                    target: "runidbg::hle",
                    "srand()/srandom() 当前作用于独立确定性 PRNG 桩实现（xorshift64，与 /dev/urandom 隔离，非真 glibc TYPE_3 状态机）；如需特定序列请用 emu.hook.importReplace(\"rand\", ...) 替换"
                );
            }
            let seed = (x0 as u32) as u64;
            vfs.seed_libc_rand(seed);
            let caller_pc = uc.reg_read(RegisterARM64::LR).unwrap_or(0);
            let (tramp, _, _) = get_state(uc.get_data_mut());
            tramp.push_hle_event(crate::tracer::HleOpEvent {
                kind: crate::tracer::ExtKind::HleSource,
                subop_or_byte: 7, // srand
                aux_subop: 0,
                dst: 0,
                src: seed,
                len: 4,
                caller_pc,
            });
            0
        }
        HleBuiltin::Arc4RandomBuf => {
            let len = (x1 as usize).min(1024 * 1024);
            let mut buf = vec![0u8; len];
            let first8 = {
                let (tramp, _, vfs) = get_state(uc.get_data_mut());
                vfs.fill_random(&mut buf);
                let mut f8 = [0u8; 8];
                let n = buf.len().min(8);
                f8[..n].copy_from_slice(&buf[..n]);
                let f8_val = u64::from_le_bytes(f8);
                if x0 != 0 && !buf.is_empty() {
                    tramp.push_hle_event(crate::tracer::HleOpEvent {
                        kind: crate::tracer::ExtKind::HleSource,
                        subop_or_byte: 4, // getrandom/arc4random_buf
                        aux_subop: 0,
                        dst: x0,
                        src: f8_val,
                        len: buf.len() as u64,
                        caller_pc,
                    });
                }
                f8_val
            };
            let _ = first8;
            if x0 != 0 && !buf.is_empty() {
                let _ = uc.mem_write(x0, &buf);
            }
            0
        }
        HleBuiltin::Getpid => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            vfs.pid as u64
        }
        HleBuiltin::Getppid => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            vfs.ppid as u64
        }
        HleBuiltin::Gettid | HleBuiltin::PthreadSelf => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            vfs.tid as u64
        }
        HleBuiltin::Getuid => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            vfs.uid as u64
        }
        HleBuiltin::Time => {
            let (errno_addr, sec) = {
                let (tramp, _, vfs) = get_state(uc.get_data_mut());
                let ns = vfs.current_clock_ns_for_id(0).unwrap_or(vfs.mono_clock_ns);
                (tramp.errno_addr, ns / 1_000_000_000)
            };
            if x0 != 0 && uc.mem_write(x0, &(sec as i64).to_le_bytes()).is_err() {
                c_errno_ret(uc, errno_addr, -14)
            } else {
                get_state(uc.get_data_mut()).0.push_hle_event(crate::tracer::HleOpEvent {
                    kind: crate::tracer::ExtKind::HleSource,
                    subop_or_byte: 3, // time
                    aux_subop: 0,
                    dst: x0,
                    src: sec,
                    len: if x0 != 0 { 8 } else { 0 },
                    caller_pc,
                });
                sec
            }
        }
        HleBuiltin::ClockGettime => {
            // int clock_gettime(clockid_t clk_id, struct timespec *tp)
            let clk_id = x0 as i32;
            let (errno_addr, clk_valid) = {
                let (tramp, _, vfs) = get_state(uc.get_data_mut());
                (tramp.errno_addr, vfs.clock_resolution_ns(clk_id))
            };
            match clk_valid {
                Err(e) => c_errno_ret(uc, errno_addr, e),
                Ok(_) if x1 == 0 => c_errno_ret(uc, errno_addr, -14),
                Ok(_) => {
                    let ns_res = get_state(uc.get_data_mut()).2.current_clock_ns_for_id(clk_id);
                    match ns_res {
                        Ok(ns) => {
                            let sec = (ns / 1_000_000_000) as i64;
                            let nsec = (ns % 1_000_000_000) as i64;
                            let mut buf = [0u8; 16];
                            buf[0..8].copy_from_slice(&sec.to_le_bytes());
                            buf[8..16].copy_from_slice(&nsec.to_le_bytes());
                            if uc.mem_write(x1, &buf).is_err() {
                                c_errno_ret(uc, errno_addr, -14)
                            } else {
                                get_state(uc.get_data_mut()).0.push_hle_event(
                                    crate::tracer::HleOpEvent {
                                        kind: crate::tracer::ExtKind::HleSource,
                                        subop_or_byte: 6, // clock_gettime
                                        aux_subop: 0,
                                        dst: x1,
                                        src: ns / 1_000_000_000,
                                        len: 16,
                                        caller_pc,
                                    },
                                );
                                0
                            }
                        }
                        Err(e) => c_errno_ret(uc, errno_addr, e),
                    }
                }
            }
        }
        HleBuiltin::ClockGetres => {
            // int clock_getres(clockid_t clk_id, struct timespec *res)
            let clk_id = x0 as i32;
            let (errno_addr, res_ns) = {
                let (tramp, _, vfs) = get_state(uc.get_data_mut());
                (tramp.errno_addr, vfs.clock_resolution_ns(clk_id))
            };
            match res_ns {
                Ok(ns) => {
                    if x1 != 0 {
                        let mut buf = [0u8; 16];
                        buf[0..8].copy_from_slice(&0i64.to_le_bytes());
                        buf[8..16].copy_from_slice(&(ns as i64).to_le_bytes());
                        if uc.mem_write(x1, &buf).is_err() {
                            c_errno_ret(uc, errno_addr, -14)
                        } else {
                            0
                        }
                    } else {
                        0
                    }
                }
                Err(e) => c_errno_ret(uc, errno_addr, e),
            }
        }
        HleBuiltin::ClockNanosleep => {
            // int clock_nanosleep(clockid_t clk_id, int flags, const struct timespec *req, struct timespec *rem)
            // 注意 POSIX clock_nanosleep 直接返回正数错误码而非设置 errno；先按 Linux 顺序校验 clk_id 再读取 req
            let clk_id = x0 as i32;
            let flags = x1 as u32;
            let req_addr = x2;
            let rem_addr = x3;
            let clk_check = get_state(uc.get_data_mut())
                .2
                .validate_clock_nanosleep_id(clk_id);
            if let Err(e) = clk_check {
                (-e) as u64
            } else {
                let mut ts = [0u8; 16];
                if req_addr == 0 || uc.mem_read(req_addr, &mut ts).is_err() {
                    14 // EFAULT
                } else {
                    let sec = i64::from_le_bytes(ts[0..8].try_into().unwrap_or([0; 8]));
                    let nsec = i64::from_le_bytes(ts[8..16].try_into().unwrap_or([0; 8]));
                    if sec < 0 || !(0..1_000_000_000).contains(&nsec) {
                        22 // EINVAL
                    } else {
                        let req_ns = (sec as u64)
                            .saturating_mul(1_000_000_000)
                            .saturating_add(nsec as u64);
                        let abs_time = (flags & 1) != 0;
                        let yield_wake = {
                            let (table, _, vfs) = get_state(uc.get_data_mut());
                            if table.threads.enabled
                                && table.threads.in_scheduler_loop
                                && table.threads.current_tid != crate::os::MAIN_THREAD_TID
                                && table.threads.has_other_live_threads(table.threads.current_tid)
                            {
                                let delta_ns = if abs_time {
                                    let cur_ns = vfs
                                        .current_clock_ns_for_id(clk_id)
                                        .unwrap_or(vfs.mono_clock_ns);
                                    req_ns.saturating_sub(cur_ns)
                                } else {
                                    req_ns
                                };
                                Some(vfs.clock_nanos().saturating_add(delta_ns))
                            } else {
                                None
                            }
                        };
                        if let Some(wake_ns) = yield_wake {
                            if !abs_time && rem_addr != 0 && rem_addr != req_addr {
                                let _ = uc.mem_write(rem_addr, &[0u8; 16]);
                            }
                            get_state(uc.get_data_mut()).0.threads.pending_yield =
                                Some(crate::os::ThreadYieldRequest::YieldNow {
                                    resume_ret: 0,
                                    wake_ns: Some(wake_ns),
                                });
                            let _ = CpuBackend::stop(uc);
                            return;
                        }
                        let res = get_state(uc.get_data_mut())
                            .2
                            .clock_nanosleep(clk_id, abs_time, req_ns);
                        match res {
                            Err(e) => (-e) as u64,
                            Ok(()) => {
                                if !abs_time && rem_addr != 0 && rem_addr != req_addr {
                                    let _ = uc.mem_write(rem_addr, &[0u8; 16]);
                                }
                                0
                            }
                        }
                    }
                }
            }
        }
        HleBuiltin::TimespecGet => {
            // int timespec_get(struct timespec *ts, int base) — C11 TIME_UTC == 1
            let base = x1 as i32;
            if base != 1 || x0 == 0 {
                0
            } else {
                let ns = {
                    let (_, _, vfs) = get_state(uc.get_data_mut());
                    vfs.current_clock_ns_for_id(0).unwrap_or(vfs.mono_clock_ns)
                };
                let sec = (ns / 1_000_000_000) as i64;
                let nsec = (ns % 1_000_000_000) as i64;
                let mut buf = [0u8; 16];
                buf[0..8].copy_from_slice(&sec.to_le_bytes());
                buf[8..16].copy_from_slice(&nsec.to_le_bytes());
                if uc.mem_write(x0, &buf).is_err() {
                    0
                } else {
                    get_state(uc.get_data_mut()).0.push_hle_event(crate::tracer::HleOpEvent {
                        kind: crate::tracer::ExtKind::HleSource,
                        subop_or_byte: 6, // clock_gettime
                        aux_subop: 0,
                        dst: x0,
                        src: ns / 1_000_000_000,
                        len: 16,
                        caller_pc,
                    });
                    base as u64
                }
            }
        }
        HleBuiltin::Gettimeofday => {
            // int gettimeofday(struct timeval *tv, struct timezone *tz)
            let (errno_addr, ns) = {
                let (tramp, _, vfs) = get_state(uc.get_data_mut());
                (
                    tramp.errno_addr,
                    vfs.current_clock_ns_for_id(0).unwrap_or(vfs.mono_clock_ns),
                )
            };
            let mut fault = false;
            if x0 != 0 {
                let sec = (ns / 1_000_000_000) as i64;
                let usec = ((ns % 1_000_000_000) / 1_000) as i64;
                let mut buf = [0u8; 16];
                buf[0..8].copy_from_slice(&sec.to_le_bytes());
                buf[8..16].copy_from_slice(&usec.to_le_bytes());
                if uc.mem_write(x0, &buf).is_err() {
                    fault = true;
                }
            }
            if !fault && x1 != 0 && uc.mem_write(x1, &[0u8; 8]).is_err() {
                fault = true;
            }
            if fault {
                c_errno_ret(uc, errno_addr, -14)
            } else {
                if x0 != 0 {
                    get_state(uc.get_data_mut()).0.push_hle_event(crate::tracer::HleOpEvent {
                        kind: crate::tracer::ExtKind::HleSource,
                        subop_or_byte: 5, // gettimeofday
                        aux_subop: 0,
                        dst: x0,
                        src: ns / 1_000_000_000,
                        len: 16,
                        caller_pc,
                    });
                }
                0
            }
        }
        HleBuiltin::LocaltimeR => {
            // struct tm *localtime_r(const time_t *timep, struct tm *result)
            // Linux AArch64 struct tm (56 bytes): 9 x i32 + 4B pad + i64 tm_gmtoff + u64 tm_zone
            let (errno_addr, tzname_var) = {
                let (table, _, _) = get_state(uc.get_data_mut());
                (
                    table.errno_addr,
                    table.data_symbols.get("tzname").map(|&(a, _)| a).unwrap_or(0),
                )
            };
            let mut t_bytes = [0u8; 8];
            if x0 == 0 || x1 == 0 || uc.mem_read(x0, &mut t_bytes).is_err() {
                if errno_addr != 0 {
                    let _ = uc.mem_write(errno_addr, &14i32.to_le_bytes()); // EFAULT
                }
                0
            } else {
                let ts = i64::from_le_bytes(t_bytes);
                let days = ts.div_euclid(86_400);
                let rem = ts.rem_euclid(86_400);
                let hour = (rem / 3600) as i32;
                let min = ((rem % 3600) / 60) as i32;
                let sec = (rem % 60) as i32;
                let wday = (days + 4).rem_euclid(7) as i32;
                // Howard Hinnant Gregorian civil_from_days
                let z = i128::from(days) + 719_468;
                let era = z.div_euclid(146_097);
                let doe = z.rem_euclid(146_097);
                let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
                let mut y = yoe + era * 400;
                let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
                let mp = (5 * doy + 2) / 153;
                let d = doy - (153 * mp + 2) / 5 + 1;
                let m = if mp < 10 { mp + 3 } else { mp - 9 };
                if m <= 2 {
                    y += 1;
                }
                match i32::try_from(y - 1900) {
                    Err(_) => {
                        if errno_addr != 0 {
                            let _ = uc.mem_write(errno_addr, &75i32.to_le_bytes()); // EOVERFLOW
                        }
                        0
                    }
                    Ok(tm_year) => {
                        let is_leap = (y.rem_euclid(4) == 0 && y.rem_euclid(100) != 0)
                            || y.rem_euclid(400) == 0;
                        const MONTH_DAYS_BEFORE: [i32; 12] =
                            [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
                        let yday = MONTH_DAYS_BEFORE[(m - 1) as usize]
                            + (d as i32 - 1)
                            + i32::from(is_leap && m > 2);
                        let tm_mon = (m - 1) as i32;
                        let tm_mday = d as i32;
                        let utc_zone_ptr = if tzname_var != 0 {
                            read_guest_u64(uc, tzname_var)
                        } else {
                            0
                        };
                        let mut tm = [0u8; 56];
                        tm[0..4].copy_from_slice(&sec.to_le_bytes());
                        tm[4..8].copy_from_slice(&min.to_le_bytes());
                        tm[8..12].copy_from_slice(&hour.to_le_bytes());
                        tm[12..16].copy_from_slice(&tm_mday.to_le_bytes());
                        tm[16..20].copy_from_slice(&tm_mon.to_le_bytes());
                        tm[20..24].copy_from_slice(&tm_year.to_le_bytes());
                        tm[24..28].copy_from_slice(&wday.to_le_bytes());
                        tm[28..32].copy_from_slice(&yday.to_le_bytes());
                        tm[48..56].copy_from_slice(&utc_zone_ptr.to_le_bytes());
                        if uc.mem_write(x1, &tm).is_err() {
                            if errno_addr != 0 {
                                let _ = uc.mem_write(errno_addr, &14i32.to_le_bytes()); // EFAULT
                            }
                            0
                        } else {
                            x1
                        }
                    }
                }
            }
        }
        HleBuiltin::Sleep => {
            let delta_ns = u64::from(x0 as u32).saturating_mul(1_000_000_000);
            if yield_sleep_if_worker(uc, get_state, delta_ns) {
                return;
            }
            0
        }
        HleBuiltin::Usleep => {
            let delta_ns = u64::from(x0 as u32).saturating_mul(1_000);
            if yield_sleep_if_worker(uc, get_state, delta_ns) {
                return;
            }
            0
        }
        HleBuiltin::Nanosleep => {
            // int nanosleep(const struct timespec *req, struct timespec *rem)
            let errno_addr = get_state(uc.get_data_mut()).0.errno_addr;
            let mut ts = [0u8; 16];
            if x0 == 0 || uc.mem_read(x0, &mut ts).is_err() {
                c_errno_ret(uc, errno_addr, -14)
            } else {
                let sec = i64::from_le_bytes(ts[0..8].try_into().unwrap_or([0; 8]));
                let nsec = i64::from_le_bytes(ts[8..16].try_into().unwrap_or([0; 8]));
                if sec < 0 || !(0..1_000_000_000).contains(&nsec) {
                    c_errno_ret(uc, errno_addr, -22)
                } else {
                    let delta_ns = (sec as u64)
                        .saturating_mul(1_000_000_000)
                        .saturating_add(nsec as u64);
                    if x1 != 0 && x1 != x0 {
                        let _ = uc.mem_write(x1, &[0u8; 16]);
                    }
                    if yield_sleep_if_worker(uc, get_state, delta_ns) {
                        return;
                    }
                    0
                }
            }
        }
        HleBuiltin::Syscall => {
            // long syscall(long number, ...)
            match x0 {
                101 => {
                    // SYS_nanosleep(req=x1, rem=x2)
                    let errno_addr = get_state(uc.get_data_mut()).0.errno_addr;
                    let mut ts = [0u8; 16];
                    if x1 == 0 || uc.mem_read(x1, &mut ts).is_err() {
                        c_errno_ret(uc, errno_addr, -14)
                    } else {
                        let sec = i64::from_le_bytes(ts[0..8].try_into().unwrap_or([0; 8]));
                        let nsec = i64::from_le_bytes(ts[8..16].try_into().unwrap_or([0; 8]));
                        if sec < 0 || !(0..1_000_000_000).contains(&nsec) {
                            c_errno_ret(uc, errno_addr, -22)
                        } else {
                            let delta_ns = (sec as u64)
                                .saturating_mul(1_000_000_000)
                                .saturating_add(nsec as u64);
                            get_state(uc.get_data_mut()).2.advance_clock_nanos(delta_ns);
                            if x2 != 0 && x2 != x1 {
                                let _ = uc.mem_write(x2, &[0u8; 16]);
                            }
                            0
                        }
                    }
                }
                113 => {
                    // SYS_clock_gettime(clk_id=x1, tp=x2)
                    let clk_id = x1 as i32;
                    let (errno_addr, clk_valid) = {
                        let (tramp, _, vfs) = get_state(uc.get_data_mut());
                        (tramp.errno_addr, vfs.clock_resolution_ns(clk_id))
                    };
                    match clk_valid {
                        Err(e) => c_errno_ret(uc, errno_addr, e),
                        Ok(_) if x2 == 0 => c_errno_ret(uc, errno_addr, -14),
                        Ok(_) => {
                            let ns_res =
                                get_state(uc.get_data_mut()).2.current_clock_ns_for_id(clk_id);
                            match ns_res {
                                Ok(ns) => {
                                    let sec = (ns / 1_000_000_000) as i64;
                                    let nsec = (ns % 1_000_000_000) as i64;
                                    let mut buf = [0u8; 16];
                                    buf[0..8].copy_from_slice(&sec.to_le_bytes());
                                    buf[8..16].copy_from_slice(&nsec.to_le_bytes());
                                    if uc.mem_write(x2, &buf).is_err() {
                                        c_errno_ret(uc, errno_addr, -14)
                                    } else {
                                        get_state(uc.get_data_mut()).0.push_hle_event(
                                            crate::tracer::HleOpEvent {
                                                kind: crate::tracer::ExtKind::HleSource,
                                                subop_or_byte: 6, // clock_gettime
                                                aux_subop: 0,
                                                dst: x2,
                                                src: ns / 1_000_000_000,
                                                len: 16,
                                                caller_pc,
                                            },
                                        );
                                        0
                                    }
                                }
                                Err(e) => c_errno_ret(uc, errno_addr, e),
                            }
                        }
                    }
                }
                114 => {
                    // SYS_clock_getres(clk_id=x1, res=x2)
                    let clk_id = x1 as i32;
                    let (errno_addr, res_ns) = {
                        let (tramp, _, vfs) = get_state(uc.get_data_mut());
                        (tramp.errno_addr, vfs.clock_resolution_ns(clk_id))
                    };
                    match res_ns {
                        Ok(ns) => {
                            if x2 != 0 {
                                let mut buf = [0u8; 16];
                                buf[0..8].copy_from_slice(&0i64.to_le_bytes());
                                buf[8..16].copy_from_slice(&(ns as i64).to_le_bytes());
                                if uc.mem_write(x2, &buf).is_err() {
                                    c_errno_ret(uc, errno_addr, -14)
                                } else {
                                    0
                                }
                            } else {
                                0
                            }
                        }
                        Err(e) => c_errno_ret(uc, errno_addr, e),
                    }
                }
                115 => {
                    // SYS_clock_nanosleep(clk_id=x1, flags=x2, req=x3, rem=x4)
                    let clk_id = x1 as i32;
                    let flags = x2 as u32;
                    let (errno_addr, clk_check) = {
                        let (table, _, vfs) = get_state(uc.get_data_mut());
                        (table.errno_addr, vfs.validate_clock_nanosleep_id(clk_id))
                    };
                    if let Err(e) = clk_check {
                        c_errno_ret(uc, errno_addr, e)
                    } else {
                        let mut ts = [0u8; 16];
                        if x3 == 0 || uc.mem_read(x3, &mut ts).is_err() {
                            c_errno_ret(uc, errno_addr, -14)
                        } else {
                            let sec = i64::from_le_bytes(ts[0..8].try_into().unwrap_or([0; 8]));
                            let nsec = i64::from_le_bytes(ts[8..16].try_into().unwrap_or([0; 8]));
                            if sec < 0 || !(0..1_000_000_000).contains(&nsec) {
                                c_errno_ret(uc, errno_addr, -22)
                            } else {
                                let req_ns = (sec as u64)
                                    .saturating_mul(1_000_000_000)
                                    .saturating_add(nsec as u64);
                                let abs_time = (flags & 1) != 0;
                                let res = get_state(uc.get_data_mut())
                                    .2
                                    .clock_nanosleep(clk_id, abs_time, req_ns);
                                match res {
                                    Err(e) => c_errno_ret(uc, errno_addr, e),
                                    Ok(()) => {
                                        if !abs_time && x4 != 0 && x4 != x3 {
                                            let _ = uc.mem_write(x4, &[0u8; 16]);
                                        }
                                        0
                                    }
                                }
                            }
                        }
                    }
                }
                169 => {
                    // SYS_gettimeofday(tv=x1, tz=x2)
                    let (errno_addr, ns) = {
                        let (tramp, _, vfs) = get_state(uc.get_data_mut());
                        (
                            tramp.errno_addr,
                            vfs.current_clock_ns_for_id(0).unwrap_or(vfs.mono_clock_ns),
                        )
                    };
                    let mut fault = false;
                    if x1 != 0 {
                        let sec = (ns / 1_000_000_000) as i64;
                        let usec = ((ns % 1_000_000_000) / 1_000) as i64;
                        let mut buf = [0u8; 16];
                        buf[0..8].copy_from_slice(&sec.to_le_bytes());
                        buf[8..16].copy_from_slice(&usec.to_le_bytes());
                        if uc.mem_write(x1, &buf).is_err() {
                            fault = true;
                        }
                    }
                    if !fault && x2 != 0 && uc.mem_write(x2, &[0u8; 8]).is_err() {
                        fault = true;
                    }
                    if fault {
                        c_errno_ret(uc, errno_addr, -14)
                    } else {
                        if x1 != 0 {
                            get_state(uc.get_data_mut()).0.push_hle_event(
                                crate::tracer::HleOpEvent {
                                    kind: crate::tracer::ExtKind::HleSource,
                                    subop_or_byte: 5, // gettimeofday
                                    aux_subop: 0,
                                    dst: x1,
                                    src: ns / 1_000_000_000,
                                    len: 16,
                                    caller_pc,
                                },
                            );
                        }
                        0
                    }
                }
                48 | 439 => {
                    // SYS_faccessat(dirfd=x1, pathname=x2, mode=x3) / SYS_faccessat2(..., flags=x4)
                    let dirfd = x1 as i32;
                    let mode = x3 as u32;
                    let flags = if x0 == 439 { x4 as u32 } else { 0 };
                    let mut probe = [0u8; 1];
                    let valid_ptr = x2 != 0 && uc.mem_read(x2, &mut probe).is_ok();
                    let raw_path = if valid_ptr {
                        read_guest_cstr(uc, x2, 1024)
                    } else {
                        String::new()
                    };
                    let (errno_addr, res) = {
                        let (table, mem, vfs) = get_state(uc.get_data_mut());
                        let r = if !valid_ptr {
                            -14
                        } else {
                            vfs.faccessat(dirfd, &raw_path, mode, flags, mem)
                        };
                        (table.errno_addr, r)
                    };
                    c_errno_ret(uc, errno_addr, res)
                }
                172 => {
                    let (_, _, vfs) = get_state(uc.get_data_mut());
                    vfs.pid as u64
                }
                173 => {
                    let (_, _, vfs) = get_state(uc.get_data_mut());
                    vfs.ppid as u64
                }
                178 => {
                    let (_, _, vfs) = get_state(uc.get_data_mut());
                    vfs.tid as u64
                }
                179 => {
                    // SYS_sysinfo(info=x1)
                    let errno_addr = get_state(uc.get_data_mut()).0.errno_addr;
                    if x1 == 0 {
                        c_errno_ret(uc, errno_addr, -14)
                    } else {
                        let info_buf = {
                            let (_, _, vfs) = get_state(uc.get_data_mut());
                            crate::os::syscall::build_linux_sysinfo(vfs)
                        };
                        if uc.mem_write(x1, &info_buf).is_err() {
                            c_errno_ret(uc, errno_addr, -14)
                        } else {
                            0
                        }
                    }
                }
                278 => {
                    // SYS_getrandom(buf, buflen, flags)
                    let len = (x2 as usize).min(1024 * 1024);
                    let mut buf = vec![0u8; len];
                    {
                        let (tramp, _, vfs) = get_state(uc.get_data_mut());
                        vfs.fill_random(&mut buf);
                        if x1 != 0 && !buf.is_empty() {
                            let mut f8 = [0u8; 8];
                            let n = buf.len().min(8);
                            f8[..n].copy_from_slice(&buf[..n]);
                            tramp.push_hle_event(crate::tracer::HleOpEvent {
                                kind: crate::tracer::ExtKind::HleSource,
                                subop_or_byte: 4, // getrandom
                                aux_subop: 0,
                                dst: x1,
                                src: u64::from_le_bytes(f8),
                                len: buf.len() as u64,
                                caller_pc,
                            });
                        }
                    }
                    if x1 != 0 && !buf.is_empty() {
                        let _ = uc.mem_write(x1, &buf);
                    }
                    len as u64
                }
                _ => 0,
            }
        }
        HleBuiltin::StackChkFail => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            vfs.breadcrumbs().push("[HLE WARN] __stack_chk_fail");
            tracing::warn!(target: "runidbg::hle", "触发 __stack_chk_fail (已拦截并安全返回)");
            0
        }
        HleBuiltin::Abort => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            vfs.breadcrumbs().push("[HLE FATAL] abort()");
            vfs.stop_requested = true;
            tracing::error!(target: "runidbg::hle", "Guest 调用 abort()，终止仿真");
            let _ = CpuBackend::stop(uc);
            0
        }
        HleBuiltin::Exit => {
            get_state(uc.get_data_mut()).2.stop_requested = true;
            let _ = CpuBackend::stop(uc);
            x0
        }
        HleBuiltin::Memalign => {
            // void *memalign(size_t alignment, size_t size)
            let align = x0.max(16);
            let size = x1.max(1);
            let raw = {
                let (_, mem, _) = get_state(uc.get_data_mut());
                mem.alloc_heap_aligned_with_header(size, align).unwrap_or(0)
            };
            if raw == 0 {
                0
            } else {
                let _ = uc.mem_write(raw, &0x4845_4150_424C_4B31u64.to_le_bytes());
                let _ = uc.mem_write(raw + 8, &size.to_le_bytes());
                let aligned = raw + 16;
                let (tramp, mem, _) = get_state(uc.get_data_mut());
                mem.record_heap_alloc(aligned, size, caller_pc, "memalign");
                tramp.push_hle_event(crate::tracer::HleOpEvent {
                    kind: crate::tracer::ExtKind::HleMalloc,
                    subop_or_byte: 3,
                    aux_subop: 0,
                    dst: aligned,
                    src: 0,
                    len: size,
                    caller_pc,
                });
                aligned
            }
        }
        HleBuiltin::Printf => {
            let fmt = read_guest_cstr(uc, x0, 512);
            fmt.len() as u64
        }
        HleBuiltin::Fprintf => {
            let fmt = read_guest_cstr(uc, x1, 512);
            let rendered = format_guest_printf(uc, &fmt, 2);
            let bytes = rendered.as_bytes();
            let (table, _, vfs) = get_state(uc.get_data_mut());
            if let Some(stream) = table.stdio_streams.get_mut(&x0) {
                stream.ungetc_buf = None;
                let fd = stream.fd;
                let written = vfs.write(fd, bytes);
                if written < 0 {
                    if let Some(s) = table.stdio_streams.get_mut(&x0) {
                        s.err = true;
                    }
                    (-1i64) as u64
                } else {
                    written as u64
                }
            } else {
                bytes.len() as u64
            }
        }
        HleBuiltin::Ctype(op) => {
            let c = (x0 & 0xFF) as u8;
            match op {
                "isalpha" => u64::from(c.is_ascii_alphabetic()),
                "isdigit" => u64::from(c.is_ascii_digit()),
                "isalnum" => u64::from(c.is_ascii_alphanumeric()),
                "isspace" => u64::from(c.is_ascii_whitespace()),
                "isupper" => u64::from(c.is_ascii_uppercase()),
                "islower" => u64::from(c.is_ascii_lowercase()),
                "isxdigit" => u64::from(c.is_ascii_hexdigit()),
                "isprint" => u64::from(c.is_ascii_graphic() || c == b' '),
                "toupper" => c.to_ascii_uppercase() as u64,
                "tolower" => c.to_ascii_lowercase() as u64,
                _ => 0,
            }
        }
        HleBuiltin::MathUnaryF64(op) => {
            let v = f64::from_bits(uc.reg_read(RegisterARM64::D0).unwrap_or(0));
            let res = match op {
                "sin" => v.sin(),
                "cos" => v.cos(),
                "tan" => v.tan(),
                "asin" => v.asin(),
                "acos" => v.acos(),
                "atan" => v.atan(),
                "sinh" => v.sinh(),
                "cosh" => v.cosh(),
                "tanh" => v.tanh(),
                "exp" => v.exp(),
                "exp2" => v.exp2(),
                "log" => v.ln(),
                "log2" => v.log2(),
                "log10" => v.log10(),
                "sqrt" => v.sqrt(),
                "floor" => v.floor(),
                "ceil" => v.ceil(),
                "round" => v.round(),
                "fabs" => v.abs(),
                _ => 0.0,
            };
            let _ = uc.reg_write(RegisterARM64::D0, res.to_bits());
            0
        }
        HleBuiltin::MathBinaryF64(op) => {
            let a = f64::from_bits(uc.reg_read(RegisterARM64::D0).unwrap_or(0));
            let b = f64::from_bits(uc.reg_read(RegisterARM64::D1).unwrap_or(0));
            let res = match op {
                "pow" => a.powf(b),
                "fmod" => a % b,
                "atan2" => a.atan2(b),
                "hypot" => a.hypot(b),
                _ => 0.0,
            };
            let _ = uc.reg_write(RegisterARM64::D0, res.to_bits());
            0
        }
        HleBuiltin::PthreadOnce => {
            // int pthread_once(pthread_once_t *once_control, void (*init_routine)(void))
            let mut cur = [0u8; 4];
            if x0 != 0
                && x1 != 0
                && uc.mem_read(x0, &mut cur).is_ok()
                && u32::from_le_bytes(cur) == 0
            {
                let _ = uc.mem_write(x0, &1u32.to_le_bytes());
                let _ = uc.reg_write(RegisterARM64::PC, PTHREAD_ONCE_STUB_ADDR);
                return;
            }
            0
        }
        HleBuiltin::PthreadKeyCreate => {
            let key = {
                let (table, _, _) = get_state(uc.get_data_mut());
                let k = table.next_pthread_key;
                table.next_pthread_key += 1;
                table.pthread_keys.insert(k, 0);
                k
            };
            if x0 != 0 {
                let _ = uc.mem_write(x0, &key.to_le_bytes());
            }
            0
        }
        HleBuiltin::PthreadSetSpecific => {
            let (table, _, _) = get_state(uc.get_data_mut());
            let cur_tid = table.threads.current_tid;
            if cur_tid == crate::os::MAIN_THREAD_TID {
                table.pthread_keys.insert(x0 as u32, x1);
            } else {
                table.threads.worker_pthread_keys.insert((cur_tid, x0 as u32), x1);
            }
            0
        }
        HleBuiltin::PthreadGetSpecific => {
            let (table, _, _) = get_state(uc.get_data_mut());
            let cur_tid = table.threads.current_tid;
            if cur_tid == crate::os::MAIN_THREAD_TID {
                table.pthread_keys.get(&(x0 as u32)).copied().unwrap_or(0)
            } else {
                table
                    .threads
                    .worker_pthread_keys
                    .get(&(cur_tid, x0 as u32))
                    .copied()
                    .unwrap_or(0)
            }
        }
        HleBuiltin::Socket => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            let fd = vfs.alloc_raw_fd();
            let r = vfs.net.create_socket(fd, x0 as i32, x1 as i32, x2 as i32);
            if r < 0 { (-1i64) as u64 } else { r as u64 }
        }
        HleBuiltin::Bind => {
            let mut sa = vec![0u8; (x2 as usize).min(128)];
            if uc.mem_read(x1, &mut sa).is_err() {
                (-1i64) as u64
            } else if let Some(addr) = crate::os::net::parse_sockaddr(&sa) {
                let r = get_state(uc.get_data_mut()).2.net.bind(x0 as i32, addr);
                if r < 0 { (-1i64) as u64 } else { r as u64 }
            } else {
                (-1i64) as u64
            }
        }
        HleBuiltin::Listen => {
            let r = get_state(uc.get_data_mut()).2.net.listen(x0 as i32);
            if r < 0 { (-1i64) as u64 } else { r as u64 }
        }
        HleBuiltin::Accept => {
            let (new_fd, res) = {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                let nfd = vfs.alloc_raw_fd();
                let r = vfs.net.accept(x0 as i32, nfd, x3 as i32);
                (nfd, r)
            };
            match res {
                Ok(peer) => {
                    if x1 != 0 {
                        let bytes = crate::os::net::serialize_sockaddr(peer);
                        let _ = uc.mem_write(x1, &bytes);
                        if x2 != 0 {
                            let _ = uc.mem_write(x2, &(bytes.len() as u32).to_le_bytes());
                        }
                    }
                    new_fd as u64
                }
                Err(_) => (-1i64) as u64,
            }
        }
        HleBuiltin::Connect => {
            let mut sa = vec![0u8; (x2 as usize).min(128)];
            if uc.mem_read(x1, &mut sa).is_err() {
                (-1i64) as u64
            } else if let Some(addr) = crate::os::net::parse_sockaddr(&sa) {
                let r = get_state(uc.get_data_mut()).2.net.connect(x0 as i32, addr);
                if r < 0 { (-1i64) as u64 } else { r as u64 }
            } else {
                (-1i64) as u64
            }
        }
        HleBuiltin::Send => {
            let len = (x2 as usize).min(1024 * 1024);
            let mut data = vec![0u8; len];
            if len > 0 && uc.mem_read(x1, &mut data).is_err() {
                (-1i64) as u64
            } else {
                let r = get_state(uc.get_data_mut()).2.net.send(x0 as i32, &data, None);
                if r < 0 { (-1i64) as u64 } else { r as u64 }
            }
        }
        HleBuiltin::Sendto => {
            let len = (x2 as usize).min(1024 * 1024);
            let mut data = vec![0u8; len];
            if len > 0 && uc.mem_read(x1, &mut data).is_err() {
                (-1i64) as u64
            } else {
                let dest = if x4 != 0 && x5 >= 8 {
                    let mut sa = vec![0u8; (x5 as usize).min(128)];
                    if uc.mem_read(x4, &mut sa).is_ok() {
                        crate::os::net::parse_sockaddr(&sa)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let r = get_state(uc.get_data_mut()).2.net.send(x0 as i32, &data, dest);
                if r < 0 { (-1i64) as u64 } else { r as u64 }
            }
        }
        HleBuiltin::Recv => {
            let len = (x2 as usize).min(1024 * 1024);
            match get_state(uc.get_data_mut()).2.net.recv(x0 as i32, len) {
                Ok((data, _)) => {
                    if !data.is_empty() && uc.mem_write(x1, &data).is_err() {
                        (-1i64) as u64
                    } else {
                        data.len() as u64
                    }
                }
                Err(_) => (-1i64) as u64,
            }
        }
        HleBuiltin::Recvfrom => {
            let len = (x2 as usize).min(1024 * 1024);
            match get_state(uc.get_data_mut()).2.net.recv(x0 as i32, len) {
                Ok((data, peer)) => {
                    if !data.is_empty() && uc.mem_write(x1, &data).is_err() {
                        return;
                    }
                    if let Some(p) = peer {
                        if x4 != 0 {
                            let bytes = crate::os::net::serialize_sockaddr(p);
                            let _ = uc.mem_write(x4, &bytes);
                            if x5 != 0 {
                                let _ = uc.mem_write(x5, &(bytes.len() as u32).to_le_bytes());
                            }
                        }
                    }
                    data.len() as u64
                }
                Err(_) => (-1i64) as u64,
            }
        }
        HleBuiltin::Shutdown => {
            let r = get_state(uc.get_data_mut()).2.net.shutdown(x0 as i32, x1 as i32);
            if r < 0 { (-1i64) as u64 } else { r as u64 }
        }
        HleBuiltin::Setsockopt => 0,
        HleBuiltin::Getsockopt => {
            if x3 != 0 {
                let _ = uc.mem_write(x3, &0i32.to_le_bytes());
            }
            if x4 != 0 {
                let _ = uc.mem_write(x4, &4u32.to_le_bytes());
            }
            0
        }
        HleBuiltin::Getsockname | HleBuiltin::Getpeername => {
            let addr_opt = {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                if matches!(builtin, HleBuiltin::Getsockname) {
                    vfs.net.local_addr(x0 as i32)
                } else {
                    vfs.net.peer_addr(x0 as i32)
                }
            };
            if let Some(addr) = addr_opt {
                let bytes = crate::os::net::serialize_sockaddr(addr);
                if x1 != 0 {
                    let _ = uc.mem_write(x1, &bytes);
                }
                if x2 != 0 {
                    let _ = uc.mem_write(x2, &(bytes.len() as u32).to_le_bytes());
                }
                0
            } else {
                (-1i64) as u64
            }
        }
        HleBuiltin::Poll => {
            let nfds = (x1 as usize).min(1024);
            let timeout_ms = x2 as i32;
            let mut items = Vec::with_capacity(nfds);
            for i in 0..nfds {
                let mut pfd = [0u8; 8];
                if uc.mem_read(x0 + (i as u64) * 8, &mut pfd).is_ok() {
                    items.push((
                        i32::from_le_bytes(pfd[0..4].try_into().unwrap()),
                        u16::from_le_bytes(pfd[4..6].try_into().unwrap()),
                    ));
                }
            }
            let revents = get_state(uc.get_data_mut()).2.net.poll_fds(&items, timeout_ms);
            let mut count = 0u64;
            for (i, &rev) in revents.iter().enumerate() {
                if rev != 0 {
                    count += 1;
                }
                let _ = uc.mem_write(x0 + (i as u64) * 8 + 6, &rev.to_le_bytes());
            }
            count
        }
        HleBuiltin::EpollCreate1 => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            let fd = vfs.alloc_raw_fd();
            vfs.net.create_epoll(fd) as u64
        }
        HleBuiltin::EpollCtl => {
            let (ev, dt) = if x3 != 0 {
                let mut buf = [0u8; 16];
                if uc.mem_read(x3, &mut buf).is_ok() {
                    (
                        u32::from_le_bytes(buf[0..4].try_into().unwrap()),
                        u64::from_le_bytes(buf[8..16].try_into().unwrap()),
                    )
                } else {
                    (0, 0)
                }
            } else {
                (0, 0)
            };
            let r = get_state(uc.get_data_mut())
                .2
                .net
                .epoll_ctl(x0 as i32, x1 as i32, x2 as i32, ev, dt);
            if r < 0 { (-1i64) as u64 } else { r as u64 }
        }
        HleBuiltin::EpollWait => {
            let max_ev = (x2 as i32).max(0) as usize;
            let timeout_ms = x3 as i32;
            match get_state(uc.get_data_mut())
                .2
                .net
                .epoll_wait(x0 as i32, max_ev, timeout_ms)
            {
                Ok(ready) => {
                    for (i, (ev, dt)) in ready.iter().enumerate() {
                        let mut buf = [0u8; 16];
                        buf[0..4].copy_from_slice(&ev.to_le_bytes());
                        buf[8..16].copy_from_slice(&dt.to_le_bytes());
                        let _ = uc.mem_write(x1 + (i as u64) * 16, &buf);
                    }
                    ready.len() as u64
                }
                Err(_) => (-1i64) as u64,
            }
        }
        HleBuiltin::Eventfd => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            let fd = vfs.alloc_raw_fd();
            vfs.net.create_eventfd(fd, x0, x1 as u32) as u64
        }
        HleBuiltin::Pipe => {
            let (rfd, wfd, ret) = {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                let rfd = vfs.alloc_raw_fd();
                let wfd = vfs.alloc_raw_fd();
                let ret = vfs.net.create_pipe(rfd, wfd, x1 as u32);
                (rfd, wfd, ret)
            };
            if ret == 0 && x0 != 0 {
                let mut pair = [0u8; 8];
                pair[0..4].copy_from_slice(&rfd.to_le_bytes());
                pair[4..8].copy_from_slice(&wfd.to_le_bytes());
                let _ = uc.mem_write(x0, &pair);
            }
            if ret < 0 { (-1i64) as u64 } else { 0 }
        }
        HleBuiltin::Getaddrinfo => {
            // int getaddrinfo(const char *node, const char *service, const struct addrinfo *hints, struct addrinfo **res)
            let node = if x0 != 0 { read_guest_cstr(uc, x0, 256) } else { "127.0.0.1".to_string() };
            let service = if x1 != 0 { read_guest_cstr(uc, x1, 64) } else { String::new() };
            let port: u16 = service.parse().unwrap_or(match service.as_str() {
                "http" => 80,
                "https" => 443,
                _ => 0,
            });
            let resolved = get_state(uc.get_data_mut()).2.net.resolve_host(&node, port);
            match resolved {
                Ok(addrs) if !addrs.is_empty() => {
                    let first = addrs[0];
                    let sa_bytes = crate::os::net::serialize_sockaddr(first);
                    let family: i32 = match first {
                        std::net::SocketAddr::V4(_) => crate::os::net::AF_INET,
                        std::net::SocketAddr::V6(_) => crate::os::net::AF_INET6,
                    };
                    // struct addrinfo on AArch64 = 48 bytes:
                    // 0: ai_flags(i32), 4: ai_family(i32), 8: ai_socktype(i32), 12: ai_protocol(i32),
                    // 16: ai_addrlen(u32), 20: pad(4), 24: ai_addr(*mut sockaddr), 32: ai_canonname, 40: ai_next
                    let (ai_ptr, sa_ptr) = {
                        let (_, mem, _) = get_state(uc.get_data_mut());
                        let ai = mem.alloc_heap(48).unwrap_or(0);
                        let sa = mem.alloc_heap(sa_bytes.len() as u64).unwrap_or(0);
                        (ai, sa)
                    };
                    if ai_ptr != 0 && sa_ptr != 0 && x3 != 0 {
                        let _ = uc.mem_write(sa_ptr, &sa_bytes);
                        let mut ai = [0u8; 48];
                        ai[4..8].copy_from_slice(&family.to_le_bytes());
                        ai[8..12].copy_from_slice(&crate::os::net::SOCK_STREAM.to_le_bytes());
                        ai[16..20].copy_from_slice(&(sa_bytes.len() as u32).to_le_bytes());
                        ai[24..32].copy_from_slice(&sa_ptr.to_le_bytes());
                        let _ = uc.mem_write(ai_ptr, &ai);
                        let _ = uc.mem_write(x3, &ai_ptr.to_le_bytes());
                        0
                    } else {
                        (-10i64) as u64 // EAI_MEMORY
                    }
                }
                _ => (-2i64) as u64, // EAI_NONAME
            }
        }
        HleBuiltin::Freeaddrinfo => {
            if x0 != 0 {
                let sa_ptr = read_guest_u64(uc, x0 + 24);
                let (_, mem, _) = get_state(uc.get_data_mut());
                if sa_ptr != 0 {
                    mem.free_heap(sa_ptr);
                }
                mem.free_heap(x0);
            }
            0
        }
        HleBuiltin::InetPton => {
            let af = x0 as i32;
            let src = read_guest_cstr(uc, x1, 64);
            match af {
                crate::os::net::AF_INET => {
                    if let Ok(ip) = src.parse::<std::net::Ipv4Addr>() {
                        let _ = uc.mem_write(x2, &ip.octets());
                        1
                    } else {
                        0
                    }
                }
                crate::os::net::AF_INET6 => {
                    if let Ok(ip) = src.parse::<std::net::Ipv6Addr>() {
                        let _ = uc.mem_write(x2, &ip.octets());
                        1
                    } else {
                        0
                    }
                }
                _ => (-1i64) as u64,
            }
        }
        HleBuiltin::InetNtop => {
            let af = x0 as i32;
            let size = x3 as usize;
            let formatted = match af {
                crate::os::net::AF_INET => {
                    let mut oct = [0u8; 4];
                    if uc.mem_read(x1, &mut oct).is_ok() {
                        Some(std::net::Ipv4Addr::from(oct).to_string())
                    } else {
                        None
                    }
                }
                crate::os::net::AF_INET6 => {
                    let mut oct = [0u8; 16];
                    if uc.mem_read(x1, &mut oct).is_ok() {
                        Some(std::net::Ipv6Addr::from(oct).to_string())
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(s) = formatted {
                let mut bytes = s.into_bytes();
                bytes.push(0);
                if bytes.len() <= size && x2 != 0 && uc.mem_write(x2, &bytes).is_ok() {
                    x2
                } else {
                    0
                }
            } else {
                0
            }
        }
        HleBuiltin::Htons => (x0 as u16).to_be() as u64,
        HleBuiltin::Htonl => (x0 as u32).to_be() as u64,
        HleBuiltin::Getifaddrs => {
            // 返回单节点 struct ifaddrs (AArch64 = 56 bytes) 对应虚拟网卡 nic
            let nic = get_state(uc.get_data_mut()).2.net.config.nic.clone();
            let mut name_bytes = nic.name.into_bytes();
            name_bytes.push(0);
            let mut sa = [0u8; 16];
            sa[0..2].copy_from_slice(&(crate::os::net::AF_INET as u16).to_le_bytes());
            sa[4..8].copy_from_slice(&nic.ipv4);
            let mut nm = [0u8; 16];
            nm[0..2].copy_from_slice(&(crate::os::net::AF_INET as u16).to_le_bytes());
            nm[4..8].copy_from_slice(&nic.netmask);

            let (ifa_ptr, name_ptr, sa_ptr, nm_ptr) = {
                let (_, mem, _) = get_state(uc.get_data_mut());
                (
                    mem.alloc_heap(56).unwrap_or(0),
                    mem.alloc_heap(name_bytes.len() as u64).unwrap_or(0),
                    mem.alloc_heap(16).unwrap_or(0),
                    mem.alloc_heap(16).unwrap_or(0),
                )
            };
            if ifa_ptr != 0 && name_ptr != 0 && sa_ptr != 0 && nm_ptr != 0 && x0 != 0 {
                let _ = uc.mem_write(name_ptr, &name_bytes);
                let _ = uc.mem_write(sa_ptr, &sa);
                let _ = uc.mem_write(nm_ptr, &nm);
                let mut ifa = [0u8; 56];
                ifa[8..16].copy_from_slice(&name_ptr.to_le_bytes());
                ifa[16..20].copy_from_slice(&0x1043u32.to_le_bytes()); // IFF_UP|BROADCAST|RUNNING|MULTICAST
                ifa[24..32].copy_from_slice(&sa_ptr.to_le_bytes());
                ifa[32..40].copy_from_slice(&nm_ptr.to_le_bytes());
                let _ = uc.mem_write(ifa_ptr, &ifa);
                let _ = uc.mem_write(x0, &ifa_ptr.to_le_bytes());
                0
            } else {
                (-1i64) as u64
            }
        }
        HleBuiltin::Freeifaddrs => {
            if x0 != 0 {
                let name_ptr = read_guest_u64(uc, x0 + 8);
                let sa_ptr = read_guest_u64(uc, x0 + 24);
                let nm_ptr = read_guest_u64(uc, x0 + 32);
                let (_, mem, _) = get_state(uc.get_data_mut());
                for p in [name_ptr, sa_ptr, nm_ptr, x0] {
                    if p != 0 {
                        mem.free_heap(p);
                    }
                }
            }
            0
        }
        HleBuiltin::Fopen => {
            let path = read_guest_cstr(uc, x0, 1024);
            let mode = read_guest_cstr(uc, x1, 32);
            let (flags, append) = stdio_mode_to_flags(&mode);
            let (fp, fd_val) = {
                let (table, mem, vfs) = get_state(uc.get_data_mut());
                let fd = vfs.open_with_flags(&path, flags, mem);
                if fd < 0 {
                    (0u64, -1i32)
                } else {
                    if append {
                        let _ = vfs.lseek(fd as i32, 0, 2);
                    }
                    let handle = mem.alloc_heap(152).unwrap_or(0);
                    if handle != 0 {
                        table.stdio_streams.insert(
                            handle,
                            StdioStream {
                                fd: fd as i32,
                                eof: false,
                                err: false,
                                ungetc_buf: None,
                                is_popen: false,
                                exit_status: 0,
                            },
                        );
                        (handle, fd as i32)
                    } else {
                        let _ = vfs.close(fd as i32);
                        (0u64, -1i32)
                    }
                }
            };
            if fp != 0 {
                write_bionic_file_struct(uc, fp, fd_val);
            }
            fp
        }
        HleBuiltin::Fdopen => {
            let fd = x0 as i32;
            let fp = {
                let (table, mem, _) = get_state(uc.get_data_mut());
                if fd < 0 {
                    0
                } else {
                    let handle = mem.alloc_heap(152).unwrap_or(0);
                    if handle != 0 {
                        table.stdio_streams.insert(
                            handle,
                            StdioStream {
                                fd,
                                eof: false,
                                err: false,
                                ungetc_buf: None,
                                is_popen: false,
                                exit_status: 0,
                            },
                        );
                    }
                    handle
                }
            };
            if fp != 0 {
                write_bionic_file_struct(uc, fp, fd);
            }
            fp
        }
        HleBuiltin::Freopen => {
            let path = read_guest_cstr(uc, x0, 1024);
            let mode = read_guest_cstr(uc, x1, 32);
            let fp = x2;
            let (flags, append) = stdio_mode_to_flags(&mode);
            let (target, new_fd) = {
                let (table, mem, vfs) = get_state(uc.get_data_mut());
                let had_old = if let Some(old) = table.stdio_streams.remove(&fp) {
                    let _ = vfs.close(old.fd);
                    true
                } else {
                    false
                };
                // 拒绝向未注册/已失效的非空 fp 写入 152 字节 FILE 结构体，防止破坏已释放或重分配的 Guest 堆块
                if fp != 0 && !had_old {
                    (0u64, -1i32)
                } else {
                    let fd = vfs.open_with_flags(&path, flags, mem);
                    if fd < 0 {
                        if had_old && fp != 0 {
                            mem.free_heap(fp);
                        }
                        (0u64, -1i32)
                    } else {
                        if append {
                            let _ = vfs.lseek(fd as i32, 0, 2);
                        }
                        let target = if fp != 0 {
                            fp
                        } else {
                            mem.alloc_heap(152).unwrap_or(0)
                        };
                        if target != 0 {
                            table.stdio_streams.insert(
                                target,
                                StdioStream {
                                    fd: fd as i32,
                                    eof: false,
                                    err: false,
                                    ungetc_buf: None,
                                    is_popen: false,
                                    exit_status: 0,
                                },
                            );
                            (target, fd as i32)
                        } else {
                            let _ = vfs.close(fd as i32);
                            (0u64, -1i32)
                        }
                    }
                }
            };
            if target != 0 {
                write_bionic_file_struct(uc, target, new_fd);
            }
            target
        }
        HleBuiltin::Fclose => {
            let (table, mem, vfs) = get_state(uc.get_data_mut());
            if let Some(st) = table.stdio_streams.remove(&x0) {
                let _ = vfs.close(st.fd);
                mem.free_heap(x0);
                0
            } else {
                0
            }
        }
        HleBuiltin::Popen => {
            // FILE *popen(const char *command, const char *type)
            if x0 == 0 || x1 == 0 {
                let eaddr = get_state(uc.get_data_mut()).0.errno_addr;
                if eaddr != 0 {
                    let _ = uc.mem_write(eaddr, &22i32.to_le_bytes()); // EINVAL
                }
                0
            } else {
                let cmd = read_guest_cstr(uc, x0, 1024);
                let mode = read_guest_cstr(uc, x1, 32);
                if !matches!(mode.as_str(), "r" | "w" | "re" | "we") {
                    let eaddr = get_state(uc.get_data_mut()).0.errno_addr;
                    if eaddr != 0 {
                        let _ = uc.mem_write(eaddr, &22i32.to_le_bytes()); // EINVAL
                    }
                    0
                } else {
                    let is_write = mode.starts_with('w');
                    let (fp, fd_val) = {
                        let (table, mem, vfs) = get_state(uc.get_data_mut());
                        let configured = vfs.get_popen_output(&cmd).map(|b| b.to_vec());
                        let exit_status = if is_write || configured.is_some() {
                            0
                        } else {
                            // 未配置输出的只读命令（如 `which su`）：空输出 + POSIX wait status 退出码 1 (1 << 8)
                            1 << 8
                        };
                        let data = if is_write {
                            Vec::new()
                        } else {
                            configured.unwrap_or_default()
                        };
                        let fd = vfs.open_memory_buffer(format!("<popen:{cmd}>"), data);
                        let handle = mem.alloc_heap(152).unwrap_or(0);
                        if handle != 0 {
                            table.stdio_streams.insert(
                                handle,
                                StdioStream {
                                    fd,
                                    eof: false,
                                    err: false,
                                    ungetc_buf: None,
                                    is_popen: true,
                                    exit_status,
                                },
                            );
                        } else {
                            let _ = vfs.close(fd);
                        }
                        (handle, fd)
                    };
                    if fp != 0 {
                        write_bionic_file_struct(uc, fp, fd_val);
                    }
                    fp
                }
            }
        }
        HleBuiltin::Pclose => {
            let (ret_val, errno_addr) = {
                let (table, mem, vfs) = get_state(uc.get_data_mut());
                let is_valid_popen = table.stdio_streams.get(&x0).is_some_and(|st| st.is_popen);
                if is_valid_popen {
                    if let Some(st) = table.stdio_streams.remove(&x0) {
                        let _ = vfs.close(st.fd);
                        mem.free_heap(x0);
                        (st.exit_status as i64 as u64, 0u64)
                    } else {
                        ((-1i64) as u64, table.errno_addr)
                    }
                } else {
                    ((-1i64) as u64, table.errno_addr)
                }
            };
            if errno_addr != 0 {
                let _ = uc.mem_write(errno_addr, &22i32.to_le_bytes()); // EINVAL
            }
            ret_val
        }
        HleBuiltin::Fread => {
            // size_t fread(void *ptr, size_t size, size_t nmemb, FILE *stream)
            let dst = x0;
            let elem_size = x1 as usize;
            let nmemb = x2 as usize;
            let fp = x3;
            let total = elem_size.saturating_mul(nmemb).min(16 * 1024 * 1024);
            if elem_size == 0 || total == 0 || dst == 0 {
                0
            } else {
                let data = {
                    let (table, _, vfs) = get_state(uc.get_data_mut());
                    stdio_read_chunk(table, vfs, fp, total)
                };
                match data {
                    Some(bytes) => {
                        if !bytes.is_empty() {
                            let _ = uc.mem_write(dst, &bytes);
                        }
                        (bytes.len() / elem_size) as u64
                    }
                    None => 0,
                }
            }
        }
        HleBuiltin::Fwrite => {
            let src = x0;
            let elem_size = x1 as usize;
            let nmemb = x2 as usize;
            let fp = x3;
            let total = elem_size.saturating_mul(nmemb).min(16 * 1024 * 1024);
            if elem_size == 0 || total == 0 || src == 0 {
                0
            } else {
                let mut buf = vec![0u8; total];
                if uc.mem_read(src, &mut buf).is_err() {
                    0
                } else {
                    let (table, _, vfs) = get_state(uc.get_data_mut());
                    let fd = table.stdio_streams.get(&fp).map(|s| s.fd).unwrap_or(1);
                    let written = vfs.write(fd, &buf);
                    if written <= 0 {
                        0
                    } else {
                        (written as usize / elem_size) as u64
                    }
                }
            }
        }
        HleBuiltin::Fgets | HleBuiltin::FgetsChk => {
            // fgets(buf, size, fp)
            // Bionic: __fgets_chk(buf, size, fp, dst_len)
            // glibc:  __fgets_chk(buf, dst_len, size, fp)
            let dst = x0;
            let (max_size, fp) = if matches!(builtin, HleBuiltin::FgetsChk) {
                let (table, _, _) = get_state(uc.get_data_mut());
                if table.stdio_streams.contains_key(&x2) {
                    ((x1 as i32).max(0) as usize, x2)
                } else {
                    ((x2 as i32).max(0) as usize, x3)
                }
            } else {
                ((x1 as i32).max(0) as usize, x2)
            };
            if dst == 0 || max_size == 0 {
                0
            } else if max_size == 1 {
                let _ = uc.mem_write(dst, &[0u8]);
                dst
            } else {
                let line = {
                    let (table, _, vfs) = get_state(uc.get_data_mut());
                    stdio_read_line(table, vfs, fp, max_size - 1, b'\n')
                };
                match line {
                    Some(mut bytes) if !bytes.is_empty() => {
                        bytes.push(0);
                        let _ = uc.mem_write(dst, &bytes);
                        dst
                    }
                    _ => 0,
                }
            }
        }
        HleBuiltin::Getline | HleBuiltin::Getdelim => {
            // ssize_t getline(char **lineptr, size_t *n, FILE *stream)
            // ssize_t getdelim(char **lineptr, size_t *n, int delim, FILE *stream)
            let lineptr_ptr = x0;
            let n_ptr = x1;
            let (delim, fp) = if matches!(builtin, HleBuiltin::Getdelim) {
                (x2 as u8, x3)
            } else {
                (b'\n', x2)
            };
            let line = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                stdio_read_line(table, vfs, fp, 64 * 1024, delim)
            };
            match line {
                Some(mut bytes) if !bytes.is_empty() => {
                    let len = bytes.len();
                    bytes.push(0);
                    let cur_buf = if lineptr_ptr != 0 {
                        read_guest_u64(uc, lineptr_ptr)
                    } else {
                        0
                    };
                    let cur_cap = if n_ptr != 0 {
                        read_guest_u64(uc, n_ptr) as usize
                    } else {
                        0
                    };
                    let buf_ptr = if cur_buf != 0 && cur_cap >= bytes.len() {
                        cur_buf
                    } else {
                        let new_cap = bytes.len().max(128) as u64;
                        let new_ptr = {
                            let (_, mem, _) = get_state(uc.get_data_mut());
                            mem.alloc_heap(new_cap).unwrap_or(0)
                        };
                        if new_ptr != 0 {
                            if lineptr_ptr != 0 {
                                let _ = uc.mem_write(lineptr_ptr, &new_ptr.to_le_bytes());
                            }
                            if n_ptr != 0 {
                                let _ = uc.mem_write(n_ptr, &new_cap.to_le_bytes());
                            }
                        }
                        new_ptr
                    };
                    if buf_ptr != 0 {
                        let _ = uc.mem_write(buf_ptr, &bytes);
                        len as u64
                    } else {
                        (-1i64) as u64
                    }
                }
                _ => (-1i64) as u64,
            }
        }
        HleBuiltin::Fputs => {
            let s = read_guest_cstr(uc, x0, 65536);
            let fp = x1;
            let (table, _, vfs) = get_state(uc.get_data_mut());
            let fd = table.stdio_streams.get(&fp).map(|st| st.fd).unwrap_or(1);
            let w = vfs.write(fd, s.as_bytes());
            if w < 0 { (-1i64) as u64 } else { w as u64 }
        }
        HleBuiltin::Fgetc => {
            let (table, _, vfs) = get_state(uc.get_data_mut());
            match stdio_read_chunk(table, vfs, x0, 1) {
                Some(b) if !b.is_empty() => b[0] as u64,
                _ => (-1i64) as u64,
            }
        }
        HleBuiltin::Fputc => {
            let ch = x0 as u8;
            let fp = x1;
            let (table, _, vfs) = get_state(uc.get_data_mut());
            let fd = table.stdio_streams.get(&fp).map(|st| st.fd).unwrap_or(1);
            if vfs.write(fd, &[ch]) == 1 {
                ch as u64
            } else {
                (-1i64) as u64
            }
        }
        HleBuiltin::Ungetc => {
            let ch = x0 as i32;
            let fp = x1;
            if ch < 0 {
                (-1i64) as u64
            } else {
                let (table, _, _) = get_state(uc.get_data_mut());
                if let Some(st) = table.stdio_streams.get_mut(&fp) {
                    st.ungetc_buf = Some(ch as u8);
                    st.eof = false;
                    (ch as u8) as u64
                } else {
                    (-1i64) as u64
                }
            }
        }
        HleBuiltin::Fseek => {
            let fp = x0;
            let offset = x1 as i64;
            let whence = x2 as i32;
            let (table, _, vfs) = get_state(uc.get_data_mut());
            if let Some(st) = table.stdio_streams.get_mut(&fp) {
                st.ungetc_buf = None;
                st.eof = false;
                if vfs.lseek(st.fd, offset, whence) >= 0 {
                    0
                } else {
                    (-1i64) as u64
                }
            } else {
                (-1i64) as u64
            }
        }
        HleBuiltin::Ftell => {
            let (table, _, vfs) = get_state(uc.get_data_mut());
            if let Some(st) = table.stdio_streams.get(&x0) {
                let pos = vfs.lseek(st.fd, 0, 1);
                if pos < 0 {
                    (-1i64) as u64
                } else if st.ungetc_buf.is_some() && pos > 0 {
                    (pos - 1) as u64
                } else {
                    pos as u64
                }
            } else {
                (-1i64) as u64
            }
        }
        HleBuiltin::Rewind => {
            let (table, _, vfs) = get_state(uc.get_data_mut());
            if let Some(st) = table.stdio_streams.get_mut(&x0) {
                st.ungetc_buf = None;
                st.eof = false;
                st.err = false;
                let _ = vfs.lseek(st.fd, 0, 0);
            }
            0
        }
        HleBuiltin::Feof => {
            let (table, _, _) = get_state(uc.get_data_mut());
            u64::from(table.stdio_streams.get(&x0).is_some_and(|s| s.eof))
        }
        HleBuiltin::Ferror => {
            let (table, _, _) = get_state(uc.get_data_mut());
            u64::from(table.stdio_streams.get(&x0).is_some_and(|s| s.err))
        }
        HleBuiltin::Clearerr => {
            let (table, _, _) = get_state(uc.get_data_mut());
            if let Some(st) = table.stdio_streams.get_mut(&x0) {
                st.eof = false;
                st.err = false;
            }
            0
        }
        HleBuiltin::Fflush => 0,
        HleBuiltin::Fileno => {
            let (table, _, _) = get_state(uc.get_data_mut());
            table
                .stdio_streams
                .get(&x0)
                .map(|s| s.fd as i64 as u64)
                .unwrap_or((-1i64) as u64)
        }
        HleBuiltin::Fscanf => {
            // int fscanf(FILE *stream, const char *format, ...)
            let fp = x0;
            let fmt = read_guest_cstr(uc, x1, 1024);
            let chunk = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                stdio_read_chunk(table, vfs, fp, 4096)
            };
            match chunk {
                Some(bytes) if !bytes.is_empty() => {
                    let text = String::from_utf8_lossy(&bytes);
                    let (matched, consumed) = run_guest_scanf_core(uc, &text, &fmt);
                    let excess = bytes.len().saturating_sub(consumed);
                    if excess > 0 {
                        let (table, _, vfs) = get_state(uc.get_data_mut());
                        stdio_seek_back(table, vfs, fp, excess);
                    }
                    matched as i64 as u64
                }
                _ => (-1i64) as u64, // EOF
            }
        }
        HleBuiltin::Lrand48 => {
            let (table, _, _) = get_state(uc.get_data_mut());
            let val = (table.next_lcg48() >> 17) & 0x7FFF_FFFF;
            table.push_hle_event(crate::tracer::HleOpEvent {
                kind: crate::tracer::ExtKind::HleSource,
                subop_or_byte: 2, // lrand48
                aux_subop: 0,
                dst: 0,
                src: val,
                len: 4,
                caller_pc,
            });
            val
        }
        HleBuiltin::Mrand48 => {
            let (table, _, _) = get_state(uc.get_data_mut());
            ((table.next_lcg48() >> 16) as u32 as i32) as i64 as u64
        }
        HleBuiltin::Srand48 => {
            let (table, _, _) = get_state(uc.get_data_mut());
            table.lcg48_state = ((x0 & 0xFFFF_FFFF) << 16) | 0x330E;
            0
        }
        HleBuiltin::Drand48 => {
            let (table, _, _) = get_state(uc.get_data_mut());
            let val = (table.next_lcg48() as f64) / ((1u64 << 48) as f64);
            let bits = val.to_bits();
            let _ = uc.reg_write(RegisterARM64::D0, bits);
            bits
        }
        // ---- 动态链接器运行时 API (dlopen / dlsym / dlclose / dlerror / dladdr / dl_iterate_phdr) ----
        HleBuiltin::Dlopen => {
            // void* dlopen(const char* filename, int flags)
            const DL_HANDLE_MAIN: u64 = 0xD100_0000;
            const DL_HANDLE_SYS: u64 = 0xD1FF_0001;
            if x0 == 0 {
                DL_HANDLE_MAIN
            } else {
                let raw = read_guest_cstr(uc, x0, 512);
                let base = raw.rsplit('/').next().unwrap_or(&raw);
                let (table, _, _) = get_state(uc.get_data_mut());
                if let Some(idx) = table
                    .loaded_modules
                    .iter()
                    .position(|m| m.name == raw || m.name == base)
                {
                    table.last_dlerror = None;
                    DL_HANDLE_MAIN + 1 + (idx as u64)
                } else if matches!(
                    base,
                    "libc.so"
                        | "libm.so"
                        | "libdl.so"
                        | "liblog.so"
                        | "libz.so"
                        | "libandroid.so"
                        | "libc++.so"
                        | "libc++_shared.so"
                        | "libstdc++.so"
                        | "libnativewindow.so"
                        | "libEGL.so"
                        | "libGLESv2.so"
                        | "libGLESv3.so"
                        | "libGLESv1_CM.so"
                ) {
                    table.last_dlerror = None;
                    DL_HANDLE_SYS
                } else {
                    table.last_dlerror = Some(format!("library \"{raw}\" not found"));
                    0
                }
            }
        }
        HleBuiltin::Dlsym => {
            // void* dlsym(void* handle, const char* symbol)
            const DL_HANDLE_MAIN: u64 = 0xD100_0000;
            const DL_HANDLE_SYS: u64 = 0xD1FF_0001;
            let sym = read_guest_cstr(uc, x1, 256);
            if sym.is_empty() {
                0
            } else {
                // 1. 先按句柄在已加载 ELF 模块中查找
                let found_in_mod = {
                    let (table, _, _) = get_state(uc.get_data_mut());
                    if x0 > DL_HANDLE_MAIN && x0 < DL_HANDLE_SYS {
                        let idx = (x0 - DL_HANDLE_MAIN - 1) as usize;
                        table
                            .loaded_modules
                            .get(idx)
                            .and_then(|m| m.symbols.get(&sym).copied())
                    } else if x0 == 0 || x0 == DL_HANDLE_MAIN || x0 == (-1i64) as u64 {
                        table
                            .loaded_modules
                            .iter()
                            .find_map(|m| m.symbols.get(&sym).copied())
                    } else {
                        None
                    }
                };
                if let Some(addr) = found_in_mod {
                    addr
                } else if x0 == 0
                    || x0 == DL_HANDLE_MAIN
                    || x0 == DL_HANDLE_SYS
                    || x0 == (-1i64) as u64
                {
                    // 2. 先查内置/已分配 HLE 数据符号（如 environ / stdin / __sF / __stack_chk_guard / _ctype_；兼容旧版 .rtape 增量补初始化）
                    let data_sym_addr = lookup_or_init_data_symbol(uc, get_state, &sym);
                    if let Some(addr) = data_sym_addr {
                        addr
                    } else if HleBuiltin::from_symbol(&sym).is_some() {
                        let existing = get_state(uc.get_data_mut()).0.get_addr(&sym);
                        if let Some(addr) = existing {
                            addr
                        } else {
                            // 动态分配新跳板槽位
                            let (addr, ok) = {
                                let (table, mem, _) = get_state(uc.get_data_mut());
                                let slot_idx = table.slots.len() as u64;
                                let a = TRAMPOLINE_BASE + slot_idx * 4;
                                let action = HleBuiltin::from_symbol(&sym).unwrap();
                                table.slots.push(action);
                                table.name_to_addr.insert(sym.clone(), a);
                                let _ = mem;
                                (a, true)
                            };
                            if ok {
                                let insn = if uc.uses_svc_trampolines() {
                                    ARM64_SVC_HLE_INSN
                                } else {
                                    ARM64_RET_INSN
                                };
                                let _ = uc.mem_write(addr, &insn.to_le_bytes());
                                let _ = uc.flush_cache(addr, addr + 4);
                            }
                            addr
                        }
                    } else {
                        let (table, _, _) = get_state(uc.get_data_mut());
                        table.last_dlerror = Some(format!("undefined symbol: {sym}"));
                        0
                    }
                } else {
                    0
                }
            }
        }
        HleBuiltin::Dlclose => 0,
        HleBuiltin::Dlerror => {
            let err_str = {
                let (table, _, _) = get_state(uc.get_data_mut());
                table.last_dlerror.take()
            };
            if let Some(msg) = err_str {
                let mut bytes = msg.into_bytes();
                bytes.push(0);
                let ptr = {
                    let (_, mem, _) = get_state(uc.get_data_mut());
                    mem.alloc_heap(bytes.len() as u64).unwrap_or(0)
                };
                if ptr != 0 {
                    let _ = uc.mem_write(ptr, &bytes);
                }
                ptr
            } else {
                0
            }
        }
        HleBuiltin::Dladdr => {
            // int dladdr(const void* addr, Dl_info* info)
            // ARM64 Dl_info (32 bytes): dli_fname(0), dli_fbase(8), dli_sname(16), dli_saddr(24)
            if x1 == 0 {
                0
            } else {
                let found = {
                    let (table, _, _) = get_state(uc.get_data_mut());
                    table
                        .loaded_modules
                        .iter()
                        .find(|m| x0 >= m.base_addr && x0 < m.base_addr + m.image_size)
                        .map(|m| {
                            let best_sym = m
                                .symbols
                                .iter()
                                .filter(|(_, &saddr)| saddr <= x0)
                                .max_by_key(|(_, &saddr)| saddr)
                                .map(|(sname, &saddr)| (sname.clone(), saddr));
                            (m.name.clone(), m.base_addr, best_sym)
                        })
                };
                if let Some((mod_name, fbase, best_sym)) = found {
                    let mut fname_bytes = mod_name.into_bytes();
                    fname_bytes.push(0);
                    let (fname_ptr, sname_ptr, saddr) = {
                        let (_, mem, _) = get_state(uc.get_data_mut());
                        let fp = mem.alloc_heap(fname_bytes.len() as u64).unwrap_or(0);
                        let (sp, sa) = if let Some((sn, sa)) = best_sym {
                            let sp = mem.alloc_heap((sn.len() + 1) as u64).unwrap_or(0);
                            (Some((sp, sn)), sa)
                        } else {
                            (None, 0)
                        };
                        (fp, sp, sa)
                    };
                    if fname_ptr != 0 {
                        let _ = uc.mem_write(fname_ptr, &fname_bytes);
                    }
                    let sname_addr = if let Some((sp, sn)) = sname_ptr {
                        if sp != 0 {
                            let mut sb = sn.into_bytes();
                            sb.push(0);
                            let _ = uc.mem_write(sp, &sb);
                        }
                        sp
                    } else {
                        0
                    };
                    let mut info = [0u8; 32];
                    info[0..8].copy_from_slice(&fname_ptr.to_le_bytes());
                    info[8..16].copy_from_slice(&fbase.to_le_bytes());
                    info[16..24].copy_from_slice(&sname_addr.to_le_bytes());
                    info[24..32].copy_from_slice(&saddr.to_le_bytes());
                    let _ = uc.mem_write(x1, &info);
                    1
                } else {
                    0
                }
            }
        }
        HleBuiltin::DlIteratePhdr => {
            // int dl_iterate_phdr(int (*cb)(struct dl_phdr_info*, size_t, void*), void* data)
            if x0 == 0 {
                0
            } else {
                let cached = get_state(uc.get_data_mut()).0.dl_phdr_cache;
                let (arr_ptr, count) = if let Some((ptr, cnt)) = cached {
                    (ptr, cnt)
                } else {
                    let mods: Vec<(String, u64, u64, u16)> = {
                        let (table, _, _) = get_state(uc.get_data_mut());
                        table
                            .loaded_modules
                            .iter()
                            .map(|m| (m.name.clone(), m.base_addr, m.phdr_addr, m.phnum))
                            .collect()
                    };
                    if mods.is_empty() {
                        (0, 0)
                    } else {
                        let count = mods.len();
                        let arr_ptr = {
                            let (_, mem, _) = get_state(uc.get_data_mut());
                            mem.alloc_heap((count * 64) as u64).unwrap_or(0)
                        };
                        if arr_ptr == 0 {
                            (0, 0)
                        } else {
                            for (i, (name, base, phdr_addr, phnum)) in mods.into_iter().enumerate()
                            {
                                let mut nb = name.into_bytes();
                                nb.push(0);
                                let nptr = {
                                    let (_, mem, _) = get_state(uc.get_data_mut());
                                    mem.alloc_heap(nb.len() as u64).unwrap_or(0)
                                };
                                if nptr != 0 {
                                    let _ = uc.mem_write(nptr, &nb);
                                }
                                // ARM64 struct dl_phdr_info:
                                //   +0x00: Elf64_Addr dlpi_addr (u64)
                                //   +0x08: const char *dlpi_name (u64)
                                //   +0x10: const Elf64_Phdr *dlpi_phdr (u64)
                                //   +0x18: Elf64_Half dlpi_phnum (u16)
                                let mut entry = [0u8; 64];
                                entry[0..8].copy_from_slice(&base.to_le_bytes());
                                entry[8..16].copy_from_slice(&nptr.to_le_bytes());
                                entry[16..24].copy_from_slice(&phdr_addr.to_le_bytes());
                                entry[24..26].copy_from_slice(&phnum.to_le_bytes());
                                let _ = uc.mem_write(arr_ptr + (i as u64) * 64, &entry);
                            }
                            get_state(uc.get_data_mut()).0.dl_phdr_cache = Some((arr_ptr, count));
                            (arr_ptr, count)
                        }
                    }
                };
                if arr_ptr == 0 || count == 0 {
                    0
                } else {
                    let _ = uc.reg_write(RegisterARM64::X2, arr_ptr);
                    let _ = uc.reg_write(RegisterARM64::X3, count as u64);
                    let _ = uc.reg_write(RegisterARM64::PC, DL_ITERATE_STUB_ADDR);
                    return;
                }
            }
        }
        // ---- 目录遍历 API (opendir / readdir / closedir / rewinddir) ----
        HleBuiltin::Opendir => {
            let path = read_guest_cstr(uc, x0, 512);
            let entries = {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                vfs.list_dir(&path)
            };
            if let Some(entries) = entries {
                let (dir_ptr, dirent_buf) = {
                    let (table, mem, _) = get_state(uc.get_data_mut());
                    let dp = mem.alloc_heap(32).unwrap_or(0);
                    let db = mem.alloc_heap(304).unwrap_or(0);
                    if dp != 0 && db != 0 {
                        table.dir_streams.insert(
                            dp,
                            DirStream {
                                entries,
                                cursor: 0,
                                dirent_buf: db,
                            },
                        );
                    }
                    (dp, db)
                };
                if dir_ptr != 0 && dirent_buf != 0 {
                    dir_ptr
                } else {
                    0
                }
            } else {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                vfs.diag().record_missing_file(&path);
                0
            }
        }
        HleBuiltin::Readdir => {
            let next_item = {
                let (table, _, _) = get_state(uc.get_data_mut());
                if let Some(ds) = table.dir_streams.get_mut(&x0) {
                    if ds.cursor < ds.entries.len() {
                        let idx = ds.cursor;
                        ds.cursor += 1;
                        let (ref name, dtype) = ds.entries[idx];
                        Some((ds.dirent_buf, idx as u64 + 1, dtype, name.clone()))
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            if let Some((buf, ino, dtype, name)) = next_item {
                // ARM64 Bionic struct dirent: u64 d_ino @ 0, i64 d_off @ 8, u16 d_reclen @ 16, u8 d_type @ 18, char d_name[256] @ 19
                let mut raw = [0u8; 280];
                let name_bytes = name.as_bytes();
                let copy_len = name_bytes.len().min(255);
                let reclen = ((19 + copy_len + 1 + 7) & !7) as u16;
                raw[0..8].copy_from_slice(&ino.to_le_bytes());
                raw[8..16].copy_from_slice(&(ino as i64).to_le_bytes());
                raw[16..18].copy_from_slice(&reclen.to_le_bytes());
                raw[18] = dtype;
                raw[19..19 + copy_len].copy_from_slice(&name_bytes[..copy_len]);
                raw[19 + copy_len] = 0;
                let _ = uc.mem_write(buf, &raw);
                buf
            } else {
                0
            }
        }
        HleBuiltin::Closedir => {
            let removed = {
                let (table, mem, _) = get_state(uc.get_data_mut());
                if let Some(ds) = table.dir_streams.remove(&x0) {
                    mem.free_heap(ds.dirent_buf);
                    mem.free_heap(x0);
                    true
                } else {
                    false
                }
            };
            if removed { 0 } else { (-1i64) as u64 }
        }
        HleBuiltin::Rewinddir => {
            let (table, _, _) = get_state(uc.get_data_mut());
            if let Some(ds) = table.dir_streams.get_mut(&x0) {
                ds.cursor = 0;
            }
            0
        }
        // ---- Bionic 新版属性 API (__system_property_find / read / read_callback) ----
        HleBuiltin::SystemPropertyFind => {
            let key = read_guest_cstr(uc, x0, 256);
            let val = {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                let v = vfs.get_property(&key).map(str::to_string);
                if v.is_none() {
                    vfs.diag().record_missing_property(&key);
                }
                v
            };
            if let Some(value) = val {
                let (pi, nptr, vptr) = {
                    let (table, mem, _) = get_state(uc.get_data_mut());
                    let pi = mem.alloc_heap(16).unwrap_or(0);
                    let np = mem.alloc_heap((key.len() + 1) as u64).unwrap_or(0);
                    let vp = mem.alloc_heap((value.len() + 1) as u64).unwrap_or(0);
                    if pi != 0 {
                        table.prop_infos.insert(
                            pi,
                            PropInfoEntry {
                                name: key.clone(),
                                value: value.clone(),
                                name_ptr: np,
                                value_ptr: vp,
                            },
                        );
                    }
                    (pi, np, vp)
                };
                if nptr != 0 {
                    let mut nb = key.into_bytes();
                    nb.push(0);
                    let _ = uc.mem_write(nptr, &nb);
                }
                if vptr != 0 {
                    let mut vb = value.into_bytes();
                    vb.push(0);
                    let _ = uc.mem_write(vptr, &vb);
                }
                pi
            } else {
                0
            }
        }
        HleBuiltin::SystemPropertyRead => {
            // int __system_property_read(const prop_info* pi, char* name, char* value)
            let entry = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                table.prop_infos.get(&x0).map(|p| {
                    let live_val = vfs
                        .get_property(&p.name)
                        .map(str::to_string)
                        .unwrap_or_else(|| p.value.clone());
                    (p.name.clone(), live_val)
                })
            };
            if let Some((name, val)) = entry {
                if x1 != 0 {
                    let mut nb = name.into_bytes();
                    nb.push(0);
                    let _ = uc.mem_write(x1, &nb);
                }
                if x2 != 0 {
                    let mut vb = val.as_bytes().to_vec();
                    vb.push(0);
                    let _ = uc.mem_write(x2, &vb);
                }
                val.len() as u64
            } else {
                0
            }
        }
        HleBuiltin::SystemPropertyReadCallback => {
            // void __system_property_read_callback(const prop_info* pi, void (*cb)(void* cookie, const char* name, const char* value, uint32_t serial), void* cookie)
            if x1 == 0 {
                0
            } else {
                let resolved = {
                    let (table, mem, vfs) = get_state(uc.get_data_mut());
                    if let Some(p) = table.prop_infos.get_mut(&x0) {
                        let live_val = vfs.get_property(&p.name).map(str::to_string);
                        let mut write_new: Option<(u64, String)> = None;
                        if let Some(ref lv) = live_val {
                            if lv != &p.value {
                                let alloc_res = if p.value_ptr != 0 && lv.len() <= p.value.len() {
                                    Some(p.value_ptr)
                                } else {
                                    mem.alloc_heap((lv.len() + 1) as u64).ok()
                                };
                                if let Some(new_vp) = alloc_res {
                                    p.value = lv.clone();
                                    p.value_ptr = new_vp;
                                    write_new = Some((new_vp, lv.clone()));
                                }
                            }
                        }
                        Some((p.name_ptr, p.value_ptr, write_new))
                    } else {
                        None
                    }
                };
                if let Some((nptr, vptr, write_new)) = resolved {
                    if let Some((vp, lv)) = write_new {
                        let mut vb = lv.into_bytes();
                        vb.push(0);
                        let _ = uc.mem_write(vp, &vb);
                    }
                    let _ = uc.reg_write(RegisterARM64::X9, x1); // callback
                    let _ = uc.reg_write(RegisterARM64::X0, x2); // cookie
                    let _ = uc.reg_write(RegisterARM64::X1, nptr); // name
                    let _ = uc.reg_write(RegisterARM64::X2, vptr); // value
                    let _ = uc.reg_write(RegisterARM64::X3, 1); // serial
                    let _ = uc.reg_write(RegisterARM64::PC, PROP_CALLBACK_STUB_ADDR);
                    return;
                }
                0
            }
        }
        HleBuiltin::PthreadCreate => {
            // int pthread_create(pthread_t *thread, const pthread_attr_t *attr, void *(*start_routine)(void *), void *arg)
            let tid_ptr = x0;
            let start_routine = x2;
            let arg = x3;
            let tid = {
                let (table, _, _) = get_state(uc.get_data_mut());
                if table.threads.enabled {
                    table.threads.register_worker(start_routine, arg)
                } else {
                    let tid = table.next_pthread_tid;
                    table.next_pthread_tid += 1;
                    if start_routine != 0 {
                        table.pending_threads.insert(tid, (start_routine, arg));
                    }
                    tid
                }
            };
            if tid_ptr != 0 {
                let _ = uc.mem_write(tid_ptr, &tid.to_le_bytes());
            }
            0
        }
        HleBuiltin::PthreadJoin => {
            // int pthread_join(pthread_t thread, void **retval)
            let cur_sp = uc.reg_read(RegisterARM64::SP).unwrap_or(0);
            enum JoinAction {
                Yield,
                InlineStub {
                    start_routine: u64,
                    arg: u64,
                    retval_slot: u64,
                },
                ImmediateRet(Option<u64>),
            }
            let action = {
                let (table, _, _) = get_state(uc.get_data_mut());
                while let Some(&(frame_sp, _)) = table.pthread_exit_stack.last() {
                    if frame_sp < cur_sp {
                        table.pthread_exit_stack.pop();
                    } else {
                        break;
                    }
                }
                let dummy_slot = table.errno_addr + 8;
                let retval_slot = if x1 != 0 { x1 } else { dummy_slot };
                if table.threads.enabled && table.threads.in_scheduler_loop {
                    match table.threads.thread(x0).map(|t| (t.state, t.entry_pc, t.arg_x0)) {
                        Some((crate::os::ThreadBlockState::Finished(val), _, _)) => {
                            if let Some(t) = table.threads.thread_mut(x0) {
                                t.joined = true;
                            }
                            JoinAction::ImmediateRet(Some(val))
                        }
                        Some(_) => {
                            table.threads.pending_yield =
                                Some(crate::os::ThreadYieldRequest::BlockJoin {
                                    target_tid: x0,
                                    retval_ptr: x1,
                                });
                            JoinAction::Yield
                        }
                        None => JoinAction::ImmediateRet(None),
                    }
                } else if table.threads.enabled {
                    // 非调度循环内（如 .init_array 期间）回退到内联跳板同步执行
                    match table.threads.thread(x0).map(|t| (t.state, t.entry_pc, t.arg_x0)) {
                        Some((crate::os::ThreadBlockState::Finished(val), _, _)) => {
                            if let Some(t) = table.threads.thread_mut(x0) {
                                t.joined = true;
                            }
                            JoinAction::ImmediateRet(Some(val))
                        }
                        Some((_, start_routine, arg)) if start_routine != 0 => {
                            table
                                .pthread_exit_stack
                                .push((cur_sp.wrapping_sub(32), retval_slot));
                            if let Some(t) = table.threads.thread_mut(x0) {
                                t.state = crate::os::ThreadBlockState::Finished(0);
                                t.joined = true;
                            }
                            JoinAction::InlineStub {
                                start_routine,
                                arg,
                                retval_slot,
                            }
                        }
                        _ => JoinAction::ImmediateRet(None),
                    }
                } else if let Some((start_routine, arg)) = table.pending_threads.remove(&x0) {
                    table
                        .pthread_exit_stack
                        .push((cur_sp.wrapping_sub(32), retval_slot));
                    JoinAction::InlineStub {
                        start_routine,
                        arg,
                        retval_slot,
                    }
                } else {
                    JoinAction::ImmediateRet(None)
                }
            };
            match action {
                JoinAction::Yield => {
                    let _ = CpuBackend::stop(uc);
                    return;
                }
                JoinAction::InlineStub {
                    start_routine,
                    arg,
                    retval_slot,
                } => {
                    let _ = uc.reg_write(RegisterARM64::X0, arg);
                    let _ = uc.reg_write(RegisterARM64::X1, start_routine);
                    let _ = uc.reg_write(RegisterARM64::X2, retval_slot);
                    let _ = uc.reg_write(RegisterARM64::PC, PTHREAD_CREATE_STUB_ADDR);
                    return;
                }
                JoinAction::ImmediateRet(val_opt) => {
                    if x1 != 0 {
                        let _ = uc.mem_write(x1, &val_opt.unwrap_or(0).to_le_bytes());
                    }
                    0
                }
            }
        }
        HleBuiltin::PthreadDetach => {
            let (table, _, _) = get_state(uc.get_data_mut());
            if table.threads.enabled {
                table.threads.detach(x0);
            } else {
                table.pending_threads.remove(&x0);
            }
            0
        }
        HleBuiltin::PthreadExit => {
            // void pthread_exit(void *retval)
            let cur_sp = uc.reg_read(RegisterARM64::SP).unwrap_or(0);
            let exit_worker = {
                let (table, _, _) = get_state(uc.get_data_mut());
                if table.threads.enabled
                    && table.threads.in_scheduler_loop
                    && table.threads.current_tid != crate::os::MAIN_THREAD_TID
                {
                    table.threads.pending_yield =
                        Some(crate::os::ThreadYieldRequest::ExitWorker { retval: x0 });
                    true
                } else {
                    false
                }
            };
            if exit_worker {
                let _ = CpuBackend::stop(uc);
                return;
            }
            let frame = {
                let (table, _, _) = get_state(uc.get_data_mut());
                if let Some(&(frame_sp, _)) = table.pthread_exit_stack.last() {
                    if cur_sp <= frame_sp {
                        table.pthread_exit_stack.pop()
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            if let Some((frame_sp, retval_slot)) = frame {
                let _ = uc.reg_write(RegisterARM64::SP, frame_sp);
                let _ = uc.reg_write(RegisterARM64::X19, retval_slot);
                let _ = uc.reg_write(RegisterARM64::X0, x0);
                let _ = uc.reg_write(RegisterARM64::PC, PTHREAD_CREATE_STUB_ADDR + 16);
                return;
            }
            get_state(uc.get_data_mut()).2.stop_requested = true;
            let _ = uc.reg_write(RegisterARM64::X0, x0);
            let _ = CpuBackend::stop(uc);
            return;
        }
        HleBuiltin::SchedYield => {
            let should_yield = {
                let (table, _, _) = get_state(uc.get_data_mut());
                if table.threads.enabled
                    && table.threads.in_scheduler_loop
                    && table.threads.has_ready_threads()
                {
                    table.threads.pending_yield =
                        Some(crate::os::ThreadYieldRequest::YieldNow {
                            resume_ret: 0,
                            wake_ns: None,
                        });
                    true
                } else {
                    false
                }
            };
            if should_yield {
                let _ = CpuBackend::stop(uc);
                return;
            }
            0
        }
        HleBuiltin::PthreadMutexInit => {
            get_state(uc.get_data_mut()).0.threads.mutex_init(x0);
            0
        }
        HleBuiltin::PthreadMutexDestroy => {
            get_state(uc.get_data_mut()).0.threads.mutex_destroy(x0);
            0
        }
        HleBuiltin::PthreadMutexTrylock => {
            let (table, _, _) = get_state(uc.get_data_mut());
            if !table.threads.enabled {
                0
            } else {
                let tid = table.threads.current_tid;
                if table.threads.mutex_try_acquire(x0, tid) {
                    0
                } else {
                    crate::os::PTHREAD_EBUSY
                }
            }
        }
        HleBuiltin::PthreadMutexLock => {
            let should_yield = {
                let (table, _, _) = get_state(uc.get_data_mut());
                if !table.threads.enabled {
                    false
                } else {
                    let tid = table.threads.current_tid;
                    if table.threads.mutex_try_acquire(x0, tid) {
                        false
                    } else if table.threads.in_scheduler_loop {
                        table.threads.pending_yield =
                            Some(crate::os::ThreadYieldRequest::BlockMutex {
                                mutex: x0,
                                resume_ret: 0,
                            });
                        true
                    } else {
                        false
                    }
                }
            };
            if should_yield {
                let _ = CpuBackend::stop(uc);
                return;
            }
            0
        }
        HleBuiltin::PthreadMutexUnlock => {
            let (table, _, _) = get_state(uc.get_data_mut());
            if table.threads.enabled {
                let tid = table.threads.current_tid;
                table.threads.mutex_unlock(x0, tid);
            }
            0
        }
        HleBuiltin::PthreadCondattrInit => {
            get_state(uc.get_data_mut()).0.threads.condattr_init(x0);
            0
        }
        HleBuiltin::PthreadCondattrSetclock => {
            get_state(uc.get_data_mut())
                .0
                .threads
                .condattr_setclock(x0, x1 as i32);
            0
        }
        HleBuiltin::PthreadCondattrGetclock => {
            let clk = get_state(uc.get_data_mut()).0.threads.condattr_getclock(x0);
            if x1 != 0 {
                let _ = uc.mem_write(x1, &clk.to_le_bytes());
            }
            0
        }
        HleBuiltin::PthreadCondattrDestroy => {
            get_state(uc.get_data_mut()).0.threads.condattr_destroy(x0);
            0
        }
        HleBuiltin::PthreadCondInit => {
            get_state(uc.get_data_mut()).0.threads.cond_init(x0, x1);
            0
        }
        HleBuiltin::PthreadCondDestroy => {
            get_state(uc.get_data_mut()).0.threads.cond_destroy(x0);
            0
        }
        HleBuiltin::PthreadCondSignal => {
            get_state(uc.get_data_mut()).0.threads.cond_signal(x0);
            0
        }
        HleBuiltin::PthreadCondBroadcast => {
            get_state(uc.get_data_mut()).0.threads.cond_broadcast(x0);
            0
        }
        HleBuiltin::PthreadCondWait => {
            let should_yield = {
                let (table, _, _) = get_state(uc.get_data_mut());
                let cur_tid = table.threads.current_tid;
                if table.threads.enabled
                    && table.threads.in_scheduler_loop
                    && table.threads.has_other_live_threads(cur_tid)
                {
                    table.threads.mutex_unlock(x1, cur_tid);
                    let clk_id = table.threads.cond_clock_id(x0);
                    table.threads.pending_yield =
                        Some(crate::os::ThreadYieldRequest::BlockCond {
                            cond: x0,
                            mutex: x1,
                            clk_id,
                            deadline_ns: None,
                        });
                    true
                } else {
                    false
                }
            };
            if should_yield {
                let _ = CpuBackend::stop(uc);
                return;
            }
            0
        }
        HleBuiltin::PthreadCondTimedwait | HleBuiltin::PthreadCondTimedwaitMonotonic => {
            let mut ts = [0u8; 16];
            if x2 == 0 || uc.mem_read(x2, &mut ts).is_err() {
                22 // EINVAL
            } else {
                let sec = i64::from_le_bytes(ts[0..8].try_into().unwrap_or([0; 8]));
                let nsec = i64::from_le_bytes(ts[8..16].try_into().unwrap_or([0; 8]));
                if sec < 0 || !(0..1_000_000_000).contains(&nsec) {
                    22 // EINVAL
                } else {
                    let deadline_ns = (sec as u64)
                        .saturating_mul(1_000_000_000)
                        .saturating_add(nsec as u64);
                    let monotonic_override =
                        matches!(builtin, HleBuiltin::PthreadCondTimedwaitMonotonic);
                    enum TimedWaitOutcome {
                        Yield,
                        TimedOut,
                    }
                    let outcome = {
                        let (table, _, vfs) = get_state(uc.get_data_mut());
                        let clk_id = if monotonic_override {
                            1
                        } else {
                            table.threads.cond_clock_id(x0)
                        };
                        let now_ns = vfs
                            .current_clock_ns_for_id(clk_id)
                            .unwrap_or(vfs.mono_clock_ns);
                        let cur_tid = table.threads.current_tid;
                        if now_ns >= deadline_ns {
                            TimedWaitOutcome::TimedOut
                        } else if table.threads.enabled
                            && table.threads.in_scheduler_loop
                            && table.threads.has_other_live_threads(cur_tid)
                        {
                            table.threads.mutex_unlock(x1, cur_tid);
                            table.threads.pending_yield =
                                Some(crate::os::ThreadYieldRequest::BlockCond {
                                    cond: x0,
                                    mutex: x1,
                                    clk_id,
                                    deadline_ns: Some(deadline_ns),
                                });
                            TimedWaitOutcome::Yield
                        } else {
                            vfs.advance_clock_nanos(deadline_ns.saturating_sub(now_ns));
                            TimedWaitOutcome::TimedOut
                        }
                    };
                    match outcome {
                        TimedWaitOutcome::Yield => {
                            let _ = CpuBackend::stop(uc);
                            return;
                        }
                        TimedWaitOutcome::TimedOut => crate::os::PTHREAD_ETIMEDOUT,
                    }
                }
            }
        }
        HleBuiltin::Setjmp => {
            // int setjmp(jmp_buf env) / int sigsetjmp(sigjmp_buf env, int savesigs)
            if x0 != 0 {
                let mut buf = [0u8; 21 * 8];
                for (i, &reg) in JMPBUF_REGS.iter().enumerate() {
                    let v = uc.reg_read(reg).unwrap_or(0);
                    buf[i * 8..(i + 1) * 8].copy_from_slice(&v.to_le_bytes());
                }
                let _ = uc.mem_write(x0, &buf);
            }
            0
        }
        HleBuiltin::Longjmp => {
            // void longjmp(jmp_buf env, int val) / void siglongjmp(sigjmp_buf env, int val)
            if x0 != 0 {
                let mut buf = [0u8; 21 * 8];
                if uc.mem_read(x0, &mut buf).is_ok() {
                    for (i, &reg) in JMPBUF_REGS.iter().enumerate() {
                        let v = u64::from_le_bytes(buf[i * 8..(i + 1) * 8].try_into().unwrap());
                        let _ = uc.reg_write(reg, v);
                    }
                    let target_pc = u64::from_le_bytes(buf[11 * 8..12 * 8].try_into().unwrap());
                    let val = if (x1 as i32) == 0 {
                        1u64
                    } else {
                        (x1 as i32) as i64 as u64
                    };
                    let _ = uc.reg_write(RegisterARM64::X0, val);
                    let _ = uc.reg_write(RegisterARM64::PC, target_pc);
                    return;
                }
            }
            0
        }
        HleBuiltin::Sigaction => {
            // int sigaction(int signum, const struct sigaction *act, struct sigaction *oldact)
            let signum = x0 as i32;
            let prev = {
                let (table, _, _) = get_state(uc.get_data_mut());
                table.sigactions.get(&signum).copied().unwrap_or([0u8; 32])
            };
            if x2 != 0 {
                let _ = uc.mem_write(x2, &prev);
            }
            if x1 != 0 {
                let mut act = [0u8; 32];
                if uc.mem_read(x1, &mut act).is_ok() {
                    let (table, _, _) = get_state(uc.get_data_mut());
                    table.sigactions.insert(signum, act);
                }
            }
            0
        }
        HleBuiltin::Signal => {
            // sighandler_t signal(int signum, sighandler_t handler)
            let signum = x0 as i32;
            let (table, _, _) = get_state(uc.get_data_mut());
            let prev = table
                .sigactions
                .get(&signum)
                .map(|a| u64::from_le_bytes(a[0..8].try_into().unwrap()))
                .unwrap_or(0);
            let mut next = [0u8; 32];
            next[0..8].copy_from_slice(&x1.to_le_bytes());
            table.sigactions.insert(signum, next);
            prev
        }
        HleBuiltin::Sigprocmask => {
            // int sigprocmask(int how, const sigset_t *set, sigset_t *oldset)
            let old = {
                let (table, _, _) = get_state(uc.get_data_mut());
                table.sigmask
            };
            if x2 != 0 {
                let _ = uc.mem_write(x2, &old.to_le_bytes());
            }
            if x1 != 0 {
                let new_set = read_guest_u64(uc, x1);
                let (table, _, _) = get_state(uc.get_data_mut());
                match x0 as i32 {
                    0 => table.sigmask |= new_set,  // SIG_BLOCK
                    1 => table.sigmask &= !new_set, // SIG_UNBLOCK
                    2 => table.sigmask = new_set,   // SIG_SETMASK
                    _ => {}
                }
            }
            0
        }
        HleBuiltin::Sigemptyset => {
            if x0 != 0 {
                let _ = uc.mem_write(x0, &0u64.to_le_bytes());
            }
            0
        }
        HleBuiltin::Sigfillset => {
            if x0 != 0 {
                let _ = uc.mem_write(x0, &(!0u64).to_le_bytes());
            }
            0
        }
        HleBuiltin::Sigaddset => {
            let sig = x1 as i32;
            if x0 != 0 && (1..=64).contains(&sig) {
                let cur = read_guest_u64(uc, x0);
                let _ = uc.mem_write(x0, &(cur | (1u64 << (sig - 1))).to_le_bytes());
            }
            0
        }
        HleBuiltin::Sigdelset => {
            let sig = x1 as i32;
            if x0 != 0 && (1..=64).contains(&sig) {
                let cur = read_guest_u64(uc, x0);
                let _ = uc.mem_write(x0, &(cur & !(1u64 << (sig - 1))).to_le_bytes());
            }
            0
        }
        HleBuiltin::Sigismember => {
            let sig = x1 as i32;
            if x0 != 0 && (1..=64).contains(&sig) {
                let cur = read_guest_u64(uc, x0);
                u64::from((cur & (1u64 << (sig - 1))) != 0)
            } else {
                0
            }
        }
        HleBuiltin::AAssetManagerFromJava => {
            // AAssetManager* AAssetManager_fromJava(JNIEnv* env, jobject assetManager)
            0xAA55_0001
        }
        HleBuiltin::AAssetManagerOpen => {
            // AAsset* AAssetManager_open(AAssetManager* mgr, const char* filename, int mode)
            let name = read_guest_cstr(uc, x1, 512);
            let trimmed = name.trim_start_matches('/');
            let candidates = [
                format!("/assets/{trimmed}"),
                format!("/{trimmed}"),
                name.clone(),
            ];
            let (table, mem, vfs) = get_state(uc.get_data_mut());
            let mut found = None;
            for cand in &candidates {
                let fd = vfs.open(cand, mem);
                if fd >= 0 {
                    let fd = fd as i32;
                    let mut all = Vec::new();
                    loop {
                        match vfs.read(fd, 65536) {
                            Ok(chunk) if !chunk.is_empty() => all.extend_from_slice(&chunk),
                            _ => break,
                        }
                    }
                    let _ = vfs.close(fd);
                    found = Some(all);
                    break;
                }
            }
            if let Some(data) = found {
                if let Ok(handle) = mem.alloc_heap(8) {
                    table.asset_streams.insert(
                        handle,
                        AssetStream {
                            data,
                            pos: 0,
                            guest_buf: None,
                        },
                    );
                    handle
                } else {
                    0
                }
            } else {
                0
            }
        }
        HleBuiltin::AAssetManagerOpenDir => {
            // AAssetDir* AAssetManager_openDir(AAssetManager* mgr, const char* dirName)
            let dir_name = read_guest_cstr(uc, x1, 512);
            let trimmed = dir_name.trim_matches('/');
            let vfs_dir = if trimmed.is_empty() {
                "/assets".to_string()
            } else {
                format!("/assets/{trimmed}")
            };
            let (table, mem, vfs) = get_state(uc.get_data_mut());
            let files: Vec<String> = vfs
                .list_dir(&vfs_dir)
                .unwrap_or_default()
                .into_iter()
                .filter(|(n, d_type)| n != "." && n != ".." && *d_type != 4)
                .map(|(n, _)| n)
                .collect();
            if let (Ok(handle), Ok(name_buf)) = (mem.alloc_heap(8), mem.alloc_heap(512)) {
                table.asset_dirs.insert(
                    handle,
                    AssetDirStream {
                        files,
                        cursor: 0,
                        name_buf,
                    },
                );
                handle
            } else {
                0
            }
        }
        HleBuiltin::AAssetRead => {
            // int AAsset_read(AAsset* asset, void* buf, size_t count)
            let chunk = {
                let (table, _, _) = get_state(uc.get_data_mut());
                if let Some(st) = table.asset_streams.get_mut(&x0) {
                    let avail = st.data.len().saturating_sub(st.pos);
                    let n = (x2 as usize).min(avail);
                    let slice = st.data[st.pos..st.pos + n].to_vec();
                    st.pos += n;
                    Some(slice)
                } else {
                    None
                }
            };
            if let Some(bytes) = chunk {
                if !bytes.is_empty() && x1 != 0 {
                    let _ = uc.mem_write(x1, &bytes);
                }
                bytes.len() as u64
            } else {
                (-1i64) as u64
            }
        }
        HleBuiltin::AAssetSeek => {
            // off_t AAsset_seek(AAsset* asset, off_t offset, int whence)
            let (table, _, _) = get_state(uc.get_data_mut());
            if let Some(st) = table.asset_streams.get_mut(&x0) {
                let off = x1 as i64;
                let base = match x2 as i32 {
                    0 => 0i64,
                    1 => st.pos as i64,
                    2 => st.data.len() as i64,
                    _ => return,
                };
                let next = base.saturating_add(off).clamp(0, st.data.len() as i64) as usize;
                st.pos = next;
                next as u64
            } else {
                (-1i64) as u64
            }
        }
        HleBuiltin::AAssetGetLength => {
            let (table, _, _) = get_state(uc.get_data_mut());
            table
                .asset_streams
                .get(&x0)
                .map(|st| st.data.len() as u64)
                .unwrap_or(0)
        }
        HleBuiltin::AAssetGetRemainingLength => {
            let (table, _, _) = get_state(uc.get_data_mut());
            table
                .asset_streams
                .get(&x0)
                .map(|st| st.data.len().saturating_sub(st.pos) as u64)
                .unwrap_or(0)
        }
        HleBuiltin::AAssetGetBuffer => {
            let existing_or_alloc = {
                let (table, mem, _) = get_state(uc.get_data_mut());
                if let Some(st) = table.asset_streams.get_mut(&x0) {
                    if let Some(ptr) = st.guest_buf {
                        Some((ptr, None))
                    } else if let Ok(ptr) = mem.alloc_heap(st.data.len().max(1) as u64) {
                        st.guest_buf = Some(ptr);
                        Some((ptr, Some(st.data.clone())))
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            match existing_or_alloc {
                Some((ptr, Some(bytes))) => {
                    if !bytes.is_empty() {
                        let _ = uc.mem_write(ptr, &bytes);
                    }
                    ptr
                }
                Some((ptr, None)) => ptr,
                None => 0,
            }
        }
        HleBuiltin::AAssetClose => {
            let (table, mem, _) = get_state(uc.get_data_mut());
            if let Some(st) = table.asset_streams.remove(&x0) {
                if let Some(ptr) = st.guest_buf {
                    mem.free_heap(ptr);
                }
            }
            mem.free_heap(x0);
            0
        }
        HleBuiltin::AAssetDirGetNextFileName => {
            let next = {
                let (table, _, _) = get_state(uc.get_data_mut());
                if let Some(dir) = table.asset_dirs.get_mut(&x0) {
                    if dir.cursor < dir.files.len() {
                        let name = dir.files[dir.cursor].clone();
                        dir.cursor += 1;
                        Some((dir.name_buf, name))
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            if let Some((buf, name)) = next {
                let mut bytes = name.into_bytes();
                bytes.truncate(511);
                bytes.push(0);
                let _ = uc.mem_write(buf, &bytes);
                buf
            } else {
                0
            }
        }
        HleBuiltin::AAssetDirRewind => {
            let (table, _, _) = get_state(uc.get_data_mut());
            if let Some(dir) = table.asset_dirs.get_mut(&x0) {
                dir.cursor = 0;
            }
            0
        }
        HleBuiltin::AAssetDirClose => {
            let (table, mem, _) = get_state(uc.get_data_mut());
            if let Some(dir) = table.asset_dirs.remove(&x0) {
                mem.free_heap(dir.name_buf);
            }
            mem.free_heap(x0);
            0
        }
        HleBuiltin::Adler32 => {
            // uLong adler32(uLong adler, const Bytef *buf, uInt len)
            if x1 == 0 {
                1
            } else {
                let len = (x2 as u32 as usize).min(64 * 1024 * 1024);
                let mut buf = vec![0u8; len];
                if uc.mem_read(x1, &mut buf).is_ok() {
                    zlib_adler32(x0 as u32, &buf) as u64
                } else {
                    x0 as u32 as u64
                }
            }
        }
        HleBuiltin::CompressBound => {
            // uLong compressBound(uLong sourceLen)
            use crate::loader::stock_zlib as sz;
            match usize::try_from(x0) {
                Ok(len) => unsafe { sz::z_compressBound_z(len) as u64 },
                Err(_) => u64::MAX,
            }
        }
        b @ (HleBuiltin::Compress | HleBuiltin::Compress2) => {
            // int compress2(Bytef *dest, uLongf *destLen, const Bytef *source, uLong sourceLen, int level)
            use crate::loader::stock_zlib as sz;
            let level = if matches!(b, HleBuiltin::Compress2) {
                x4 as i32
            } else {
                sz::Z_DEFAULT_COMPRESSION
            };
            let mut dest_cap_bytes = [0u8; 8];
            if x0 == 0 || x1 == 0 || uc.mem_read(x1, &mut dest_cap_bytes).is_err() {
                (sz::Z_STREAM_ERROR as i64) as u64
            } else {
                let dest_cap = u64::from_le_bytes(dest_cap_bytes) as usize;
                let src_len = (x3 as usize).min(64 * 1024 * 1024);
                let mut src = vec![0u8; src_len];
                if src_len > 0 && (x2 == 0 || uc.mem_read(x2, &mut src).is_err()) {
                    (sz::Z_STREAM_ERROR as i64) as u64
                } else {
                    let bound = unsafe { sz::z_compressBound_z(src.len()) };
                    let work_cap = dest_cap.min(bound.max(64));
                    let mut out = vec![0u8; work_cap];
                    let mut dummy_out: u8 = 0;
                    let out_ptr = if out.is_empty() {
                        &mut dummy_out as *mut u8
                    } else {
                        out.as_mut_ptr()
                    };
                    let mut out_len = work_cap as std::ffi::c_ulong;
                    let rc = unsafe {
                        sz::z_compress2(
                            out_ptr,
                            &mut out_len,
                            src.as_ptr(),
                            src.len() as std::ffi::c_ulong,
                            level,
                        )
                    };
                    if rc == sz::Z_OK {
                        let written = (sz::ulong_to_u64(out_len) as usize).min(out.len());
                        if written > 0 && uc.mem_write(x0, &out[..written]).is_err() {
                            (sz::Z_STREAM_ERROR as i64) as u64
                        } else {
                            let _ = uc.mem_write(x1, &(written as u64).to_le_bytes());
                            0
                        }
                    } else {
                        (rc as i64) as u64
                    }
                }
            }
        }
        b @ (HleBuiltin::Uncompress | HleBuiltin::Uncompress2) => {
            // int uncompress(Bytef *dest, uLongf *destLen, const Bytef *source, uLong sourceLen)
            // int uncompress2(Bytef *dest, uLongf *destLen, const Bytef *source, uLong *sourceLen)
            use crate::loader::stock_zlib as sz;
            let is_v2 = matches!(b, HleBuiltin::Uncompress2);
            let mut dest_cap_bytes = [0u8; 8];
            let mut src_len_bytes = [0u8; 8];
            let ptrs_valid = x1 != 0
                && uc.mem_read(x1, &mut dest_cap_bytes).is_ok()
                && (!is_v2 || (x3 != 0 && uc.mem_read(x3, &mut src_len_bytes).is_ok()));
            if !ptrs_valid {
                (sz::Z_STREAM_ERROR as i64) as u64
            } else {
                let dest_cap = u64::from_le_bytes(dest_cap_bytes) as usize;
                let src_len = if is_v2 {
                    (u64::from_le_bytes(src_len_bytes) as usize).min(64 * 1024 * 1024)
                } else {
                    (x3 as usize).min(64 * 1024 * 1024)
                };
                if dest_cap > 0 && x0 == 0 {
                    (sz::Z_STREAM_ERROR as i64) as u64
                } else {
                    let mut src = vec![0u8; src_len];
                    if src_len > 0 && (x2 == 0 || uc.mem_read(x2, &mut src).is_err()) {
                        (sz::Z_STREAM_ERROR as i64) as u64
                    } else {
                        let work_cap = dest_cap.min(64 * 1024 * 1024);
                        let mut out = vec![0u8; work_cap];
                        let mut dummy_out: u8 = 0;
                        let out_ptr = if out.is_empty() {
                            &mut dummy_out as *mut u8
                        } else {
                            out.as_mut_ptr()
                        };
                        let mut out_len = work_cap as std::ffi::c_ulong;
                        let mut in_len = src.len() as std::ffi::c_ulong;
                        let rc = unsafe {
                            sz::z_uncompress2(out_ptr, &mut out_len, src.as_ptr(), &mut in_len)
                        };
                        let written = (sz::ulong_to_u64(out_len) as usize).min(out.len());
                        if written > 0 && uc.mem_write(x0, &out[..written]).is_err() {
                            (sz::Z_STREAM_ERROR as i64) as u64
                        } else {
                            let _ = uc.mem_write(x1, &(written as u64).to_le_bytes());
                            if is_v2 {
                                let _ =
                                    uc.mem_write(x3, &sz::ulong_to_u64(in_len).to_le_bytes());
                            }
                            (rc as i64) as u64
                        }
                    }
                }
            }
        }
        b @ (HleBuiltin::DeflateInit | HleBuiltin::DeflateInit2) => {
            // deflateInit_(strm, level, version, stream_size)
            // deflateInit2_(strm, level, method, windowBits, memLevel, strategy, version, stream_size)
            use crate::loader::stock_zlib as sz;
            if x0 == 0 {
                (sz::Z_STREAM_ERROR as i64) as u64
            } else {
                let level = x1 as i32;
                let (method, window_bits, mem_level, strategy) =
                    if matches!(b, HleBuiltin::DeflateInit2) {
                        (x2 as i32, x3 as i32, x4 as i32, x5 as i32)
                    } else {
                        (sz::Z_DEFLATED, 15, 8, sz::Z_DEFAULT_STRATEGY)
                    };
                match ZlibStreamState::new_deflate(level, method, window_bits, mem_level, strategy)
                {
                    Ok(stream) => {
                        let data_type = stream.raw.data_type;
                        let adler = sz::ulong_to_u64(stream.raw.adler);
                        let _ = uc.mem_write(x0 + 0x10, &0u64.to_le_bytes()); // total_in
                        let _ = uc.mem_write(x0 + 0x28, &0u64.to_le_bytes()); // total_out
                        let _ = uc.mem_write(x0 + 0x30, &0u64.to_le_bytes()); // msg
                        let _ = uc.mem_write(x0 + 0x38, &x0.to_le_bytes()); // state
                        let _ = uc.mem_write(x0 + 0x58, &data_type.to_le_bytes()); // data_type
                        let _ = uc.mem_write(x0 + 0x60, &adler.to_le_bytes()); // adler
                        get_state(uc.get_data_mut()).0.zlib_streams.insert(x0, stream);
                        0
                    }
                    Err(rc) => (rc as i64) as u64,
                }
            }
        }
        b @ (HleBuiltin::Deflate | HleBuiltin::Inflate) => {
            // int deflate(z_streamp strm, int flush) / int inflate(z_streamp strm, int flush)
            use crate::loader::stock_zlib as sz;
            let expect_deflate = matches!(b, HleBuiltin::Deflate);
            if x0 == 0 {
                (sz::Z_STREAM_ERROR as i64) as u64
            } else {
                let mut cur_in = read_guest_u64(uc, x0);
                let mut a_in = [0u8; 4];
                let mut rem_in = if uc.mem_read(x0 + 0x08, &mut a_in).is_ok() {
                    u32::from_le_bytes(a_in) as usize
                } else {
                    0
                };
                let mut cur_out = read_guest_u64(uc, x0 + 0x18);
                let mut a_out = [0u8; 4];
                let mut rem_out = if uc.mem_read(x0 + 0x20, &mut a_out).is_ok() {
                    u32::from_le_bytes(a_out) as usize
                } else {
                    0
                };
                let flush = x1 as i32;
                if cur_out == 0
                    || (rem_in > 0 && cur_in == 0)
                    || (expect_deflate && !(sz::Z_NO_FLUSH..=sz::Z_BLOCK).contains(&flush))
                {
                    (sz::Z_STREAM_ERROR as i64) as u64
                } else {
                    const CHUNK_CAP: usize = 4 * 1024 * 1024;
                    let mut last_meta: Option<(u64, u64, i32, u64)> = None;
                    let mut in_buf: Vec<u8> = Vec::new();
                    let mut out_buf: Vec<u8> = Vec::new();
                    let last_rc = loop {
                        let in_len = rem_in.min(CHUNK_CAP);
                        let out_len = rem_out.min(CHUNK_CAP);
                        in_buf.resize(in_len, 0);
                        if in_len > 0 && uc.mem_read(cur_in, &mut in_buf).is_err() {
                            break sz::Z_STREAM_ERROR;
                        }
                        out_buf.resize(out_len, 0);
                        let step_flush = if expect_deflate {
                            if in_len < rem_in {
                                sz::Z_NO_FLUSH
                            } else {
                                flush
                            }
                        } else if flush == sz::Z_FINISH && (in_len < rem_in || out_len < rem_out) {
                            sz::Z_NO_FLUSH
                        } else {
                            flush
                        };
                        let step_res = {
                            let (table, _, _) = get_state(uc.get_data_mut());
                            match table.zlib_streams.get_mut(&x0) {
                                Some(stream) if stream.is_deflate == expect_deflate => {
                                    Some(stream.step(&in_buf, &mut out_buf, step_flush))
                                }
                                _ => None,
                            }
                        };
                        let Some((consumed, produced, rc, total_in, total_out, data_type, adler)) =
                            step_res
                        else {
                            last_meta = None;
                            break sz::Z_STREAM_ERROR;
                        };
                        if produced > 0 && uc.mem_write(cur_out, &out_buf[..produced]).is_err() {
                            break sz::Z_STREAM_ERROR;
                        }
                        let had_more_in = in_len < rem_in;
                        let had_more_out = out_len < rem_out;
                        cur_in = cur_in.wrapping_add(consumed as u64);
                        rem_in = rem_in.saturating_sub(consumed);
                        cur_out = cur_out.wrapping_add(produced as u64);
                        rem_out = rem_out.saturating_sub(produced);
                        last_meta = Some((total_in, total_out, data_type, adler));
                        let finalize_rc = |code: i32| {
                            if !expect_deflate && flush == sz::Z_FINISH && code == sz::Z_OK {
                                sz::Z_BUF_ERROR
                            } else {
                                code
                            }
                        };
                        if rc != sz::Z_OK || rem_out == 0 {
                            break finalize_rc(rc);
                        }
                        if !expect_deflate
                            && ((flush == sz::Z_BLOCK && (data_type & 128) != 0)
                                || (flush == sz::Z_TREES && (data_type & (128 | 256)) != 0))
                        {
                            break sz::Z_OK;
                        }
                        if had_more_in || (produced == out_len && had_more_out) {
                            if consumed == 0 && produced == 0 {
                                break finalize_rc(rc);
                            }
                            continue;
                        }
                        break finalize_rc(rc);
                    };
                    if let Some((total_in, total_out, data_type, adler)) = last_meta {
                        let _ = uc.mem_write(x0, &cur_in.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x08, &(rem_in as u32).to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x10, &total_in.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x18, &cur_out.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x20, &(rem_out as u32).to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x28, &total_out.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x58, &data_type.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x60, &adler.to_le_bytes());
                    }
                    (last_rc as i64) as u64
                }
            }
        }
        HleBuiltin::DeflateEnd => {
            use crate::loader::stock_zlib as sz;
            if x0 == 0 {
                (sz::Z_STREAM_ERROR as i64) as u64
            } else {
                let removed = {
                    let (table, _, _) = get_state(uc.get_data_mut());
                    if table.zlib_streams.get(&x0).is_some_and(|s| s.is_deflate) {
                        table.zlib_streams.remove(&x0)
                    } else {
                        None
                    }
                };
                if let Some(stream) = removed {
                    let rc = stream.end();
                    let _ = uc.mem_write(x0 + 0x38, &0u64.to_le_bytes());
                    (rc as i64) as u64
                } else {
                    (sz::Z_STREAM_ERROR as i64) as u64
                }
            }
        }
        HleBuiltin::DeflateReset => {
            use crate::loader::stock_zlib as sz;
            if x0 == 0 {
                (sz::Z_STREAM_ERROR as i64) as u64
            } else {
                let res = {
                    let (table, _, _) = get_state(uc.get_data_mut());
                    match table.zlib_streams.get_mut(&x0) {
                        Some(stream) if stream.is_deflate => Some(stream.reset()),
                        _ => None,
                    }
                };
                if let Some((rc, data_type, adler)) = res {
                    if rc == sz::Z_OK {
                        let _ = uc.mem_write(x0 + 0x10, &0u64.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x28, &0u64.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x30, &0u64.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x58, &data_type.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x60, &adler.to_le_bytes());
                    }
                    (rc as i64) as u64
                } else {
                    (sz::Z_STREAM_ERROR as i64) as u64
                }
            }
        }
        HleBuiltin::DeflateBound => {
            // uLong deflateBound(z_streamp strm, uLong sourceLen)
            use crate::loader::stock_zlib as sz;
            let (table, _, _) = get_state(uc.get_data_mut());
            if let Some(stream) = table.zlib_streams.get_mut(&x0) {
                stream.deflate_bound(x1)
            } else {
                match usize::try_from(x1) {
                    Ok(len) => unsafe { sz::z_deflateBound_z(std::ptr::null_mut(), len) as u64 },
                    Err(_) => u64::MAX,
                }
            }
        }
        b @ (HleBuiltin::InflateInit | HleBuiltin::InflateInit2) => {
            // inflateInit_(strm, version, stream_size)
            // inflateInit2_(strm, windowBits, version, stream_size)
            use crate::loader::stock_zlib as sz;
            if x0 == 0 {
                (sz::Z_STREAM_ERROR as i64) as u64
            } else {
                let window_bits = if matches!(b, HleBuiltin::InflateInit2) {
                    x1 as i32
                } else {
                    15
                };
                match ZlibStreamState::new_inflate(window_bits) {
                    Ok(stream) => {
                        let data_type = stream.raw.data_type;
                        let adler = sz::ulong_to_u64(stream.raw.adler);
                        let _ = uc.mem_write(x0 + 0x10, &0u64.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x28, &0u64.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x30, &0u64.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x38, &x0.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x58, &data_type.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x60, &adler.to_le_bytes());
                        get_state(uc.get_data_mut()).0.zlib_streams.insert(x0, stream);
                        0
                    }
                    Err(rc) => (rc as i64) as u64,
                }
            }
        }
        HleBuiltin::InflateEnd => {
            use crate::loader::stock_zlib as sz;
            if x0 == 0 {
                (sz::Z_STREAM_ERROR as i64) as u64
            } else {
                let removed = {
                    let (table, _, _) = get_state(uc.get_data_mut());
                    if table.zlib_streams.get(&x0).is_some_and(|s| !s.is_deflate) {
                        table.zlib_streams.remove(&x0)
                    } else {
                        None
                    }
                };
                if let Some(stream) = removed {
                    let rc = stream.end();
                    let _ = uc.mem_write(x0 + 0x38, &0u64.to_le_bytes());
                    (rc as i64) as u64
                } else {
                    (sz::Z_STREAM_ERROR as i64) as u64
                }
            }
        }
        b @ (HleBuiltin::InflateReset | HleBuiltin::InflateReset2) => {
            use crate::loader::stock_zlib as sz;
            if x0 == 0 {
                (sz::Z_STREAM_ERROR as i64) as u64
            } else {
                let res = {
                    let (table, _, _) = get_state(uc.get_data_mut());
                    match table.zlib_streams.get_mut(&x0) {
                        Some(stream) if !stream.is_deflate => {
                            if matches!(b, HleBuiltin::InflateReset2) {
                                Some(stream.reset_inflate2(x1 as i32))
                            } else {
                                Some(stream.reset())
                            }
                        }
                        _ => None,
                    }
                };
                if let Some((rc, data_type, adler)) = res {
                    if rc == sz::Z_OK {
                        let _ = uc.mem_write(x0 + 0x10, &0u64.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x28, &0u64.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x30, &0u64.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x58, &data_type.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x60, &adler.to_le_bytes());
                    }
                    (rc as i64) as u64
                } else {
                    (sz::Z_STREAM_ERROR as i64) as u64
                }
            }
        }
        // ---- 轻量 libEGL / libGLESv2 桩（关联 DeviceProfile 输出设备匹配 GPU 指纹） ----
        HleBuiltin::EglGetDisplay => {
            get_state(uc.get_data_mut()).0.last_egl_error = 0x3000; // EGL_SUCCESS
            0x1
        }
        HleBuiltin::EglInitialize => {
            // EGLBoolean eglInitialize(EGLDisplay dpy, EGLint *major, EGLint *minor)
            if x0 == 0 {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x3008; // EGL_BAD_DISPLAY
                0
            } else {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x3000;
                if x1 != 0 {
                    let _ = uc.mem_write(x1, &1i32.to_le_bytes());
                }
                if x2 != 0 {
                    let _ = uc.mem_write(x2, &5i32.to_le_bytes());
                }
                1
            }
        }
        HleBuiltin::EglChooseConfig => {
            // EGLBoolean eglChooseConfig(dpy, attrib_list, EGLConfig *configs, EGLint config_size, EGLint *num_config)
            if x0 == 0 {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x3008; // EGL_BAD_DISPLAY
                0
            } else if x4 == 0 {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x300C; // EGL_BAD_PARAMETER
                0
            } else {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x3000;
                if x2 != 0 && (x3 as i32) > 0 {
                    let _ = uc.mem_write(x2, &1u64.to_le_bytes());
                }
                let _ = uc.mem_write(x4, &1i32.to_le_bytes());
                1
            }
        }
        HleBuiltin::EglCreateContext => {
            if x0 == 0 {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x3008;
                0
            } else {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x3000;
                0x2
            }
        }
        HleBuiltin::EglCreatePbufferSurface => {
            if x0 == 0 {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x3008;
                0
            } else {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x3000;
                0x3
            }
        }
        HleBuiltin::EglMakeCurrent => {
            if x0 == 0 {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x3008;
                0
            } else {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x3000;
                1
            }
        }
        HleBuiltin::EglSimpleTrue => {
            get_state(uc.get_data_mut()).0.last_egl_error = 0x3000;
            1
        }
        HleBuiltin::EglGetError => {
            let table = get_state(uc.get_data_mut()).0;
            let err = table.last_egl_error;
            table.last_egl_error = 0x3000; // EGL_SUCCESS
            u64::from(err)
        }
        HleBuiltin::EglQueryString => {
            // const char *eglQueryString(EGLDisplay dpy, EGLint name)
            let name_id = x1 as u32;
            if x0 == 0 && name_id != 0x3055 {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x3008; // EGL_BAD_DISPLAY
                0
            } else {
                let text_opt: Option<String> = {
                    let (table, _, vfs) = get_state(uc.get_data_mut());
                    let dev = vfs.device_profile();
                    match name_id {
                        0x3053 => Some(dev.egl_vendor().to_string()),     // EGL_VENDOR
                        0x3054 => Some(dev.egl_version().to_string()),    // EGL_VERSION
                        0x3055 => Some(dev.egl_extensions().to_string()), // EGL_EXTENSIONS
                        0x308D => Some("OpenGL_ES".to_string()),          // EGL_CLIENT_APIS
                        _ => {
                            table.last_egl_error = 0x300C; // EGL_BAD_PARAMETER
                            None
                        }
                    }
                };
                if let Some(text) = text_opt {
                    let (ptr, need_write) = {
                        let (table, mem, _) = get_state(uc.get_data_mut());
                        if let Some(&cached) = table.egl_str_cache.get(&text) {
                            table.last_egl_error = 0x3000;
                            (cached, false)
                        } else {
                            let p = mem.alloc_heap((text.len() + 1) as u64).unwrap_or(0);
                            if p != 0 {
                                table.egl_str_cache.insert(text.clone(), p);
                                table.last_egl_error = 0x3000;
                            } else {
                                table.last_egl_error = 0x3003; // EGL_BAD_ALLOC
                            }
                            (p, p != 0)
                        }
                    };
                    if need_write {
                        let mut bytes = text.into_bytes();
                        bytes.push(0);
                        let _ = uc.mem_write(ptr, &bytes);
                    }
                    ptr
                } else {
                    0
                }
            }
        }
        HleBuiltin::GlGetString => {
            // const GLubyte *glGetString(GLenum name)
            let name_id = x0 as u32;
            let text_opt: Option<String> = {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                let dev = vfs.device_profile();
                match name_id {
                    0x1F00 => Some(dev.gl_vendor().to_string()),                   // GL_VENDOR
                    0x1F01 => Some(dev.gl_renderer().to_string()),                 // GL_RENDERER
                    0x1F02 => Some(dev.gl_version().to_string()),                  // GL_VERSION
                    0x1F03 => Some(dev.gl_extensions().to_string()),               // GL_EXTENSIONS
                    0x8B8C => Some(dev.gl_shading_language_version().to_string()), // GL_SHADING_LANGUAGE_VERSION
                    _ => None,
                }
            };
            if let Some(text) = text_opt {
                let (ptr, need_write) = {
                    let (table, mem, _) = get_state(uc.get_data_mut());
                    if let Some(&cached) = table.egl_str_cache.get(&text) {
                        (cached, false)
                    } else {
                        let p = mem.alloc_heap((text.len() + 1) as u64).unwrap_or(0);
                        if p != 0 {
                            table.egl_str_cache.insert(text.clone(), p);
                        }
                        (p, p != 0)
                    }
                };
                if need_write {
                    let mut bytes = text.into_bytes();
                    bytes.push(0);
                    let _ = uc.mem_write(ptr, &bytes);
                }
                ptr
            } else {
                0
            }
        }
        HleBuiltin::GlGetIntegerv => {
            // void glGetIntegerv(GLenum pname, GLint *data)
            if x1 != 0 {
                let (num_ext, screen_w, screen_h) = {
                    let (_, _, vfs) = get_state(uc.get_data_mut());
                    let dev = vfs.device_profile();
                    (
                        dev.gl_extensions().split_whitespace().count() as i32,
                        dev.screen_width as i32,
                        dev.screen_height as i32,
                    )
                };
                match x0 as u32 {
                    0x0D33 => {
                        let _ = uc.mem_write(x1, &16384i32.to_le_bytes()); // GL_MAX_TEXTURE_SIZE
                    }
                    0x8869 => {
                        let _ = uc.mem_write(x1, &16i32.to_le_bytes()); // GL_MAX_VERTEX_ATTRIBS
                    }
                    0x8872 => {
                        let _ = uc.mem_write(x1, &16i32.to_le_bytes()); // GL_MAX_TEXTURE_IMAGE_UNITS
                    }
                    0x821B => {
                        let _ = uc.mem_write(x1, &3i32.to_le_bytes()); // GL_MAJOR_VERSION
                    }
                    0x821C => {
                        let _ = uc.mem_write(x1, &2i32.to_le_bytes()); // GL_MINOR_VERSION
                    }
                    0x821D => {
                        let _ = uc.mem_write(x1, &num_ext.to_le_bytes()); // GL_NUM_EXTENSIONS
                    }
                    0x0D3A => {
                        // GL_MAX_VIEWPORT_DIMS (2 ints)
                        let mut out = [0u8; 8];
                        out[0..4].copy_from_slice(&16384i32.to_le_bytes());
                        out[4..8].copy_from_slice(&16384i32.to_le_bytes());
                        let _ = uc.mem_write(x1, &out);
                    }
                    0x0BA2 => {
                        // GL_VIEWPORT (4 ints: x, y, width, height)
                        let mut out = [0u8; 16];
                        out[8..12].copy_from_slice(&screen_w.to_le_bytes());
                        out[12..16].copy_from_slice(&screen_h.to_le_bytes());
                        let _ = uc.mem_write(x1, &out);
                    }
                    _ => {} // 未知 pname 保持 *data 原值不覆写
                }
            }
            0
        }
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
    };

    let _ = uc.reg_write(RegisterARM64::X0, ret);
}

fn yield_sleep_if_worker<B, D, F>(uc: &mut B, get_state: &mut F, delta_ns: u64) -> bool
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut TrampolineTable, &mut MemoryManager, &mut VirtualFs),
{
    let wake_ns_opt = {
        let (table, _, vfs) = get_state(uc.get_data_mut());
        let cur_tid = table.threads.current_tid;
        if table.threads.enabled
            && table.threads.in_scheduler_loop
            && cur_tid != crate::os::MAIN_THREAD_TID
            && table.threads.has_other_live_threads(cur_tid)
        {
            Some(vfs.clock_nanos().saturating_add(delta_ns))
        } else {
            vfs.advance_clock_nanos(delta_ns);
            None
        }
    };
    if let Some(wake_ns) = wake_ns_opt {
        get_state(uc.get_data_mut()).0.threads.pending_yield =
            Some(crate::os::ThreadYieldRequest::YieldNow {
                resume_ret: 0,
                wake_ns: Some(wake_ns),
            });
        let _ = CpuBackend::stop(uc);
        return true;
    }
    false
}

fn hle_strtok_step<B: CpuBackend + ?Sized>(uc: &mut B, cur: u64, delim_ptr: u64) -> (u64, u64) {
    if cur == 0 {
        return (0, 0);
    }
    let delim = if delim_ptr != 0 {
        read_guest_cstr_bytes(uc, delim_ptr, 1024)
    } else {
        Vec::new()
    };
    let s = read_guest_cstr_bytes(uc, cur, 1024 * 1024);
    let mut start = 0usize;
    while start < s.len() && delim.contains(&s[start]) {
        start += 1;
    }
    if start >= s.len() {
        return (0, 0);
    }
    let mut end = start;
    while end < s.len() && !delim.contains(&s[end]) {
        end += 1;
    }
    let next = if end < s.len() {
        let _ = uc.mem_write(cur + end as u64, &[0u8]);
        cur + (end as u64) + 1
    } else {
        cur + (s.len() as u64)
    };
    (cur + start as u64, next)
}

fn stdio_mode_to_flags(mode: &str) -> (u32, bool) {
    let m = mode.trim();
    if m.starts_with('w') {
        (crate::os::vfs::O_CREAT | crate::os::vfs::O_TRUNC, false)
    } else if m.starts_with('a') {
        (crate::os::vfs::O_CREAT, true)
    } else {
        (0, false)
    }
}

fn stdio_read_chunk(
    table: &mut TrampolineTable,
    vfs: &mut VirtualFs,
    fp: u64,
    max_len: usize,
) -> Option<Vec<u8>> {
    let st = table.stdio_streams.get_mut(&fp)?;
    if max_len == 0 {
        return Some(Vec::new());
    }
    let mut out = Vec::with_capacity(max_len.min(4096));
    if let Some(b) = st.ungetc_buf.take() {
        out.push(b);
    }
    let rem = max_len.saturating_sub(out.len());
    if rem > 0 {
        match vfs.read(st.fd, rem) {
            Ok(bytes) => {
                if bytes.len() < rem {
                    st.eof = true;
                }
                out.extend_from_slice(&bytes);
            }
            Err(_) => {
                st.err = true;
                return None;
            }
        }
    }
    Some(out)
}

fn stdio_seek_back(table: &mut TrampolineTable, vfs: &mut VirtualFs, fp: u64, back_bytes: usize) {
    if back_bytes == 0 {
        return;
    }
    if let Some(st) = table.stdio_streams.get_mut(&fp) {
        let _ = vfs.lseek(st.fd, -(back_bytes as i64), 1);
        st.eof = false;
    }
}

fn stdio_read_line(
    table: &mut TrampolineTable,
    vfs: &mut VirtualFs,
    fp: u64,
    max_bytes: usize,
    delim: u8,
) -> Option<Vec<u8>> {
    let chunk = stdio_read_chunk(table, vfs, fp, max_bytes)?;
    if chunk.is_empty() {
        return None;
    }
    if let Some(pos) = chunk.iter().position(|&b| b == delim) {
        let keep = pos + 1;
        let excess = chunk.len() - keep;
        if excess > 0 {
            stdio_seek_back(table, vfs, fp, excess);
        }
        Some(chunk[..keep].to_vec())
    } else {
        Some(chunk)
    }
}

/// ARM64 `setjmp`/`longjmp` 保存的 21 个 callee-saved 寄存器（共 168 字节，兼容 Bionic 256 字节 `jmp_buf`）
const JMPBUF_REGS: [RegisterARM64; 21] = [
    RegisterARM64::X19,
    RegisterARM64::X20,
    RegisterARM64::X21,
    RegisterARM64::X22,
    RegisterARM64::X23,
    RegisterARM64::X24,
    RegisterARM64::X25,
    RegisterARM64::X26,
    RegisterARM64::X27,
    RegisterARM64::X28,
    RegisterARM64::X29,
    RegisterARM64::X30,
    RegisterARM64::SP,
    RegisterARM64::D8,
    RegisterARM64::D9,
    RegisterARM64::D10,
    RegisterARM64::D11,
    RegisterARM64::D12,
    RegisterARM64::D13,
    RegisterARM64::D14,
    RegisterARM64::D15,
];

/// 标准 RFC 1950 `adler32` 校验和
fn zlib_adler32(adler: u32, data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65521;
    let mut s1 = adler & 0xFFFF;
    let mut s2 = (adler >> 16) & 0xFFFF;
    for &b in data {
        s1 = (s1 + u32::from(b)) % MOD_ADLER;
        s2 = (s2 + s1) % MOD_ADLER;
    }
    (s2 << 16) | s1
}

#[cfg(test)]
mod tests {
    use super::*;
    use unicorn_engine::unicorn_const::{Arch, Mode};
    use unicorn_engine::Unicorn;

    #[test]
    fn test_legacy_rtape_backfills_missing_ctype_without_clobbering_environ() {
        let mut uc = Unicorn::new_with_data(Arch::ARM64, Mode::LITTLE_ENDIAN, ())
            .expect("create unicorn");
        let mut mem = MemoryManager::new(0x5000_0000, 0x0100_0000);
        let mut table = TrampolineTable::new();
        table.init(&mut uc, &mut mem).expect("init trampoline");

        let orig_environ = table.get_data_symbol("environ").expect("environ present");
        let mut legacy_state = table.export_tape_state();
        let hle_data = legacy_state
            .hle_data
            .as_mut()
            .expect("hle_data must be exported");
        hle_data.data_symbols.retain(|(name, _, _)| name != "_ctype_");
        assert!(
            hle_data.data_mapped_end > HLE_DATA_BASE,
            "旧版 HLED 已有已映射数据区"
        );

        table
            .restore_tape_state_and_rewrite(&mut uc, &mem, legacy_state)
            .expect("restore legacy HLED");
        assert_eq!(table.get_data_symbol("_ctype_"), None);
        assert_eq!(table.get_data_symbol("environ"), Some(orig_environ));

        // 触发增量补初始化：应仅补齐缺失的 `_ctype_`，不改写既有 `environ` 地址
        let ctype_var_addr = table
            .resolve_builtin_data_symbol(&mut uc, &mut mem, "_ctype_")
            .expect("resolve _ctype_")
            .expect("_ctype_ must be backfilled");
        assert_eq!(table.get_data_symbol("environ"), Some(orig_environ));
        assert!((HLE_DATA_BASE..HLE_DATA_BASE + HLE_DATA_SIZE).contains(&ctype_var_addr));

        let table_ptr = mem
            .read_u64(&uc, ctype_var_addr)
            .expect("read *_ctype_ pointer");
        let mut buf = [0u8; 257];
        uc.mem_read(table_ptr, &mut buf)
            .expect("read 257B _ctype_ table");
        assert_eq!(buf[0], 0x00);
        assert_eq!(buf[1 + b'A' as usize], 0x41);
        assert_eq!(buf[1 + b'0' as usize], 0x04);
        assert_eq!(buf[1 + b' ' as usize], 0x88);
    }

    #[test]
    fn test_builtin_alias_groups_page_growth_and_snapshot_rollback() {
        let mut uc = Unicorn::new_with_data(Arch::ARM64, Mode::LITTLE_ENDIAN, ())
            .expect("create unicorn");
        let mut mem = MemoryManager::new(0x5000_0000, 0x0100_0000);
        let mut table = TrampolineTable::new();
        table.init(&mut uc, &mut mem).expect("init trampoline");

        let orig_environ = table.get_data_symbol("environ").unwrap();
        let orig_sf = table.get_data_symbol("__sF").unwrap();
        let orig_stdin = table.get_data_symbol("stdin").unwrap();
        let orig_progname = table.get_data_symbol("__progname").unwrap();

        // 1. 双向别名部分缺失 + 贴近 data_mapped_end 触发跨页扩容（alloc_hle_data -> mem.map_labeled）
        let mut state = table.export_tape_state();
        let hd = state.hle_data.as_mut().unwrap();
        let old_mapped_end = hd.data_mapped_end;
        // 保留主 key 但删除别名/子 key，同时保留别名删除主 key（测试双向复用不覆盖）
        hd.data_symbols.retain(|(name, _, _)| {
            !matches!(
                name.as_str(),
                "__environ" | "stderr" | "__progname" | "_ctype_"
            )
        });
        hd.next_data_addr = old_mapped_end - 16;

        table
            .restore_tape_state_and_rewrite(&mut uc, &mem, state)
            .expect("restore partial HLED");

        // 捕获回滚前快照（此时缺 _ctype_ 与部分别名）
        let snap = table.capture_snapshot();

        // 1a. 主 key 存在、别名缺失 -> 复用原地址不重新分配
        assert_eq!(
            table
                .resolve_builtin_data_symbol(&mut uc, &mut mem, "__environ")
                .unwrap(),
            Some(orig_environ)
        );
        // 1b. 别名存在、主 key 缺失 -> 复用已有别名地址且绝不覆盖
        assert_eq!(
            table
                .resolve_builtin_data_symbol(&mut uc, &mut mem, "__progname")
                .unwrap(),
            Some(orig_progname)
        );
        // 1c. __sF 存在、stderr 缺失 -> 仅补齐 stderr（指向 __sF + 2 * 152），不改写 stdin
        let stderr_addr = table
            .resolve_builtin_data_symbol(&mut uc, &mut mem, "stderr")
            .unwrap()
            .expect("stderr backfilled");
        assert_eq!(table.get_data_symbol("stdin"), Some(orig_stdin));
        assert_eq!(mem.read_u64(&uc, stderr_addr).unwrap(), orig_sf + 2 * 152);
        // 1d. _ctype_ 257B 跨越 old_mapped_end 触发自动页扩容
        let ctype_addr = table
            .resolve_builtin_data_symbol(&mut uc, &mut mem, "_ctype_")
            .unwrap()
            .expect("_ctype_ backfilled across page boundary");
        assert!(
            table.data_mapped_end > old_mapped_end,
            "跨页补齐 _ctype_ 应自动扩展 data_mapped_end"
        );
        let ctype_tbl_before = mem.read_u64(&uc, ctype_addr).unwrap();
        assert_ne!(ctype_tbl_before, 0);

        // 2. 非内置符号查询应返回 Ok(None)（不泄露未实现 STT_OBJECT 槽位）
        let _ = table
            .alloc_unimplemented_data_symbol(&mut uc, &mut mem, "custom_unimpl_sym", 16)
            .unwrap();
        assert_eq!(
            table
                .resolve_builtin_data_symbol(&mut uc, &mut mem, "custom_unimpl_sym")
                .unwrap(),
            None
        );

        // 3. 模拟 EmuSnapshot 回滚（先清零新页再恢复 TrampolineSnapshot）-> 再次解析 _ctype_ 必须重新初始化有效指针与表
        uc.mem_write(ctype_addr, &0u64.to_le_bytes()).unwrap();
        table.restore_snapshot(&snap);
        assert_eq!(table.get_data_symbol("_ctype_"), None);
        let ctype_addr_after = table
            .resolve_builtin_data_symbol(&mut uc, &mut mem, "_ctype_")
            .unwrap()
            .expect("_ctype_ re-backfilled after snapshot rollback");
        let ctype_tbl_after = mem.read_u64(&uc, ctype_addr_after).unwrap();
        assert_ne!(ctype_tbl_after, 0, "回滚后重新补齐的 *_ctype_ 不得为 NULL");
        let mut ch_a = [0u8; 1];
        uc.mem_read(ctype_tbl_after + 1 + b'F' as u64, &mut ch_a)
            .unwrap();
        assert_eq!(ch_a[0], 0x41);

        // 4. 验证 dlsym 路径 lookup_or_init_data_symbol 的 mem::take/replace 同步回写
        let mut uc_state = Unicorn::new_with_data(
            Arch::ARM64,
            Mode::LITTLE_ENDIAN,
            (
                TrampolineTable::new(),
                MemoryManager::new(0x5000_0000, 0x0100_0000),
                crate::os::vfs::VirtualFs::new("com.test.dlsym"),
            ),
        )
        .expect("create unicorn with state");
        {
            let mut tbl = TrampolineTable::new();
            let mut m = MemoryManager::new(0x5000_0000, 0x0100_0000);
            tbl.init(&mut uc_state, &mut m).unwrap();
            let mut st = tbl.export_tape_state();
            st.hle_data
                .as_mut()
                .unwrap()
                .data_symbols
                .retain(|(n, _, _)| n != "_ctype_");
            tbl.restore_tape_state_and_rewrite(&mut uc_state, &m, st)
                .unwrap();
            let d = uc_state.get_data_mut();
            d.0 = tbl;
            d.1 = m;
        }
        let looked_up = lookup_or_init_data_symbol(
            &mut uc_state,
            &mut |d: &mut (TrampolineTable, MemoryManager, crate::os::vfs::VirtualFs)| {
                (&mut d.0, &mut d.1, &mut d.2)
            },
            "_ctype_",
        )
        .expect("lookup_or_init_data_symbol must backfill _ctype_");
        assert!((HLE_DATA_BASE..HLE_DATA_BASE + HLE_DATA_SIZE).contains(&looked_up));
        assert_eq!(uc_state.get_data().0.get_data_symbol("_ctype_"), Some(looked_up));
    }
}
