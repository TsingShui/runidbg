use std::collections::{HashMap, HashSet};

use unicorn_engine::unicorn_const::Prot;
use unicorn_engine::{RegisterARM64, UcHookId, Unicorn};

use crate::backend::{BackendWithData, CpuBackend, ARM64_SVC_JNI_INSN};

use crate::crash::BreadcrumbRing;
use crate::diag::EnvDiag;
use crate::error::EmuResult;
use crate::jni::handler::{DefaultJniHandler, JniContext, JniHandler};
use crate::jni::types::{
    decode_mutf8, FieldDesc, JObject, JObjectRef, JValue, MethodDesc, ObjectTable,
    RegisteredNative, JNI_ABORT, JNI_EDETACHED, JNI_ERR, JNI_EVERSION, JNI_FALSE, JNI_OK, JNI_TRUE,
    JNI_VERSION_1_6,
};
use crate::jni::va_list::{read_varargs_direct, read_varargs_jvalue_array, read_varargs_va_list};
use crate::loader::dex::{is_system_or_array_class, DexIndex, DexValue};
use crate::memory::{
    read_guest_cstr, read_guest_cstr_bytes, read_guest_u64, MemoryManager, PAGE_SIZE,
};
use crate::os::vfs::{BufferTransfer, BufferTransferKind, VirtualFs};
use crate::os::DeviceProfile;

/// `JavaVM` 指针与 `JNIInvokeInterface` 虚函数表基址
pub const JNI_VM_BASE: u64 = 0x1800_0000;
/// `JNIEnv` 指针与 `JNINativeInterface` 虚函数表基址
pub const JNI_ENV_BASE: u64 = 0x1800_1000;
/// JNI 跳板区基址与大小（所有 JNI 函数指针均指向此处 4 字节 `RET` 槽位）
pub const JNI_TRAMPOLINE_BASE: u64 = 0x1801_0000;
pub const JNI_TRAMPOLINE_SIZE: u64 = 0x0001_0000;

/// `JNIInvokeInterface` 槽位数（标准 8 项）
const VM_SLOT_COUNT: usize = 8;
/// `JNINativeInterface` 槽位数（JNI 1.6 标准 233 项，含 slot 232 `GetObjectRefType`）
const ENV_SLOT_COUNT: usize = 233;
/// `JNIEnv` 跳板在 `JNI_TRAMPOLINE_BASE` 中的起始槽位偏移（前 16 个槽位留给 `JavaVM`）
const ENV_TRAMPOLINE_SLOT_OFFSET: usize = 16;

/// ARM64 `RET` 机器码
const ARM64_RET_INSN: u32 = 0xD65F_03C0;

// 线程局部记录最近一次 JNI 回调是否命中已注册 JS Hook 及其唯一 ID（零分配、关闭 trace 时零开销）
thread_local! {
    static LAST_JNI_HOOK_ID: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// 由 `JniHandler` 实现（如 `JsJniHandler`）在回调结束时写入命中的 Hook ID（未命中写入 `None`）
pub fn set_last_jni_hook_id(id: Option<u64>) {
    LAST_JNI_HOOK_ID.with(|cell| cell.set(id));
}

/// 读取最近一次 JNI Hook 命中 ID（不清空，供分发逻辑判断显式 Hook 是否命中）
pub fn peek_last_jni_hook_id() -> Option<u64> {
    LAST_JNI_HOOK_ID.with(|cell| cell.get())
}

/// 取出并清空最近一次 JNI Hook 命中 ID
pub fn take_last_jni_hook_id() -> Option<u64> {
    LAST_JNI_HOOK_ID.with(|cell| cell.replace(None))
}

/// 单条结构化 JNI 调用事件（供全量导出与实时订阅，默认关闭零开销）
#[derive(Debug, Clone)]
pub struct JniTraceEvent {
    pub seq: u64,
    pub op: String,
    pub class_name: String,
    pub target_ref: u64,
    pub member: String,
    pub sig: String,
    pub args: Vec<String>,
    pub ret: String,
    pub is_null: bool,
    pub handled: bool,
    pub hook_id: Option<u64>,
}

pub type JniTraceListener = Box<dyn FnMut(&JniTraceEvent)>;

/// 可开关的 JNI 事件追踪器（默认 `enabled = false`，关闭时仅 1 次布尔判断、零分配）
pub struct JniTracer {
    pub enabled: bool,
    pub max_str_len: usize,
    pub max_events: usize,
    events: Vec<JniTraceEvent>,
    next_seq: u64,
    listener: Option<JniTraceListener>,
}

impl Default for JniTracer {
    fn default() -> Self {
        Self::new()
    }
}

impl JniTracer {
    pub fn new() -> Self {
        Self {
            enabled: false,
            max_str_len: 64,
            max_events: 0,
            events: Vec::new(),
            next_seq: 1,
            listener: None,
        }
    }

    pub fn start(&mut self, max_str_len: usize, max_events: usize) {
        self.enabled = true;
        self.max_str_len = max_str_len.max(8);
        self.max_events = max_events;
        set_last_jni_hook_id(None);
    }

    pub fn stop(&mut self) {
        self.enabled = false;
    }

    pub fn clear(&mut self) {
        self.events.clear();
        self.next_seq = 1;
    }

    pub fn events(&self) -> &[JniTraceEvent] {
        &self.events
    }

    pub fn set_listener(&mut self, cb: Option<JniTraceListener>) {
        if cb.is_some() {
            self.enabled = true;
        }
        self.listener = cb;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        op: impl Into<String>,
        class_name: impl Into<String>,
        target_ref: u64,
        member: impl Into<String>,
        sig: impl Into<String>,
        args: Vec<String>,
        ret: impl Into<String>,
        is_null: bool,
    ) {
        if !self.enabled {
            return;
        }
        let hook_id = take_last_jni_hook_id();
        let handled = hook_id.is_some();
        let seq = self.next_seq;
        self.next_seq += 1;
        let ev = JniTraceEvent {
            seq,
            op: op.into(),
            class_name: class_name.into(),
            target_ref,
            member: member.into(),
            sig: sig.into(),
            args,
            ret: ret.into(),
            is_null,
            handled,
            hook_id,
        };
        if let Some(mut cb) = self.listener.take() {
            cb(&ev);
            if self.listener.is_none() {
                self.listener = Some(cb);
            }
        }
        if self.max_events == 0 || self.events.len() < self.max_events {
            self.events.push(ev);
        }
    }
}

fn truncate_str(s: &str, max_len: usize) -> String {
    if s.len() <= max_len {
        s.to_string()
    } else {
        let mut end = max_len;
        while end > 0 && !s.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}…(+{}B)", &s[..end], s.len() - end)
    }
}

fn format_jobject_summary(objects: &ObjectTable, r: JObjectRef, max_str_len: usize) -> String {
    if r.is_null() {
        return "NULL".to_string();
    }
    match objects.get(r) {
        Some(JObject::String(s)) => format!("{:?}", truncate_str(s, max_str_len)),
        Some(JObject::Class { name }) => format!("class({name})@0x{:x}", r.0),
        Some(JObject::ByteArray(b)) => format!("byte[{}]@0x{:x}", b.len(), r.0),
        Some(JObject::CharArray(c)) => {
            let preview = String::from_utf16_lossy(&c[..c.len().min(max_str_len)]);
            format!("char[{}]({:?})@0x{:x}", c.len(), preview, r.0)
        }
        Some(JObject::IntArray(v)) => format!("int[{}]@0x{:x}", v.len(), r.0),
        Some(JObject::LongArray(v)) => format!("long[{}]@0x{:x}", v.len(), r.0),
        Some(JObject::ObjectArray(v)) => format!("Object[{}]@0x{:x}", v.len(), r.0),
        Some(obj) => format!("{}@0x{:x}", obj.class_name(), r.0),
        None => format!("0x{:x}", r.0),
    }
}

fn format_jvalue_summary(objects: &ObjectTable, val: &JValue, max_str_len: usize) -> String {
    match *val {
        JValue::Void => "void".to_string(),
        JValue::Boolean(b) => b.to_string(),
        JValue::Byte(v) => v.to_string(),
        JValue::Char(v) => format!("'{}'({v})", char::from_u32(u32::from(v)).unwrap_or('?')),
        JValue::Short(v) => v.to_string(),
        JValue::Int(v) => v.to_string(),
        JValue::Long(v) => format!("{v}L"),
        JValue::Float(v) => format!("{v}f"),
        JValue::Double(v) => format!("{v}d"),
        JValue::Object(r) => format_jobject_summary(objects, r, max_str_len),
    }
}

fn format_call_return_summary(
    objects: &ObjectTable,
    base_slot: usize,
    ret: u64,
    max_str_len: usize,
) -> (String, bool) {
    match base_slot {
        34 | 64 | 114 => {
            let r = JObjectRef(ret);
            (format_jobject_summary(objects, r, max_str_len), r.is_null())
        }
        37 | 67 | 117 => ((ret != 0).to_string(), false),
        40 | 70 | 120 => ((ret as i8).to_string(), false),
        43 | 73 | 123 => ((ret as u16).to_string(), false),
        46 | 76 | 126 => ((ret as i16).to_string(), false),
        49 | 79 | 129 => ((ret as i32).to_string(), false),
        52 | 82 | 132 => (format!("{}L", ret as i64), false),
        55 | 85 | 135 => (format!("{}f", f32::from_bits(ret as u32)), false),
        58 | 88 | 138 => (format!("{}d", f64::from_bits(ret)), false),
        _ => ("void".to_string(), false),
    }
}

fn array_elements_op_name(slot: usize, release: bool) -> &'static str {
    match (slot, release) {
        (183, false) => "GetBooleanArrayElements",
        (184, false) => "GetByteArrayElements",
        (185, false) => "GetCharArrayElements",
        (186, false) => "GetShortArrayElements",
        (187, false) => "GetIntArrayElements",
        (188, false) => "GetLongArrayElements",
        (189, false) => "GetFloatArrayElements",
        (190, false) => "GetDoubleArrayElements",
        (222, false) => "GetPrimitiveArrayCritical",
        (191, true) => "ReleaseBooleanArrayElements",
        (192, true) => "ReleaseByteArrayElements",
        (193, true) => "ReleaseCharArrayElements",
        (194, true) => "ReleaseShortArrayElements",
        (195, true) => "ReleaseIntArrayElements",
        (196, true) => "ReleaseLongArrayElements",
        (197, true) => "ReleaseFloatArrayElements",
        (198, true) => "ReleaseDoubleArrayElements",
        (223, true) => "ReleasePrimitiveArrayCritical",
        _ => "ArrayElements",
    }
}

fn array_region_op_name(slot: usize, is_set: bool) -> &'static str {
    match (slot, is_set) {
        (199, false) => "GetBooleanArrayRegion",
        (200, false) => "GetByteArrayRegion",
        (201, false) => "GetCharArrayRegion",
        (202, false) => "GetShortArrayRegion",
        (203, false) => "GetIntArrayRegion",
        (204, false) => "GetLongArrayRegion",
        (205, false) => "GetFloatArrayRegion",
        (206, false) => "GetDoubleArrayRegion",
        (207, true) => "SetBooleanArrayRegion",
        (208, true) => "SetByteArrayRegion",
        (209, true) => "SetCharArrayRegion",
        (210, true) => "SetShortArrayRegion",
        (211, true) => "SetIntArrayRegion",
        (212, true) => "SetLongArrayRegion",
        (213, true) => "SetFloatArrayRegion",
        (214, true) => "SetDoubleArrayRegion",
        _ => "ArrayRegion",
    }
}

fn call_op_name(base_slot: usize) -> &'static str {
    match base_slot {
        34 => "CallObjectMethod",
        37 => "CallBooleanMethod",
        40 => "CallByteMethod",
        43 => "CallCharMethod",
        46 => "CallShortMethod",
        49 => "CallIntMethod",
        52 => "CallLongMethod",
        55 => "CallFloatMethod",
        58 => "CallDoubleMethod",
        61 => "CallVoidMethod",
        64 => "CallNonvirtualObjectMethod",
        67 => "CallNonvirtualBooleanMethod",
        70 => "CallNonvirtualByteMethod",
        73 => "CallNonvirtualCharMethod",
        76 => "CallNonvirtualShortMethod",
        79 => "CallNonvirtualIntMethod",
        82 => "CallNonvirtualLongMethod",
        85 => "CallNonvirtualFloatMethod",
        88 => "CallNonvirtualDoubleMethod",
        91 => "CallNonvirtualVoidMethod",
        114 => "CallStaticObjectMethod",
        117 => "CallStaticBooleanMethod",
        120 => "CallStaticByteMethod",
        123 => "CallStaticCharMethod",
        126 => "CallStaticShortMethod",
        129 => "CallStaticIntMethod",
        132 => "CallStaticLongMethod",
        135 => "CallStaticFloatMethod",
        138 => "CallStaticDoubleMethod",
        141 => "CallStaticVoidMethod",
        _ => "CallMethod",
    }
}

/// JNI 完整可序列化状态（供 `.rtape` 磁带持久化）
#[derive(Debug, Clone)]
pub(crate) struct JniTapeState {
    pub package_name: String,
    pub device_profile: DeviceProfile,
    pub objects: crate::jni::types::ObjectTableRaw,
    pub registered_natives: Vec<RegisteredNative>,
    pub methods: Vec<(u64, MethodDesc)>,
    pub next_method_id: u64,
    pub fields: Vec<(u64, FieldDesc)>,
    pub next_field_id: u64,
    pub static_fields: Vec<(String, String, JValue)>,
    pub dex_count: usize,
    pub dex_classes: Vec<crate::loader::dex::DexClassInfo>,
    pub strict_find_class: bool,
    pub defer_fields_to_handler: bool,
    pub pending_exception: JObjectRef,
    pub utf_buffers: Vec<(u64, JObjectRef)>,
    pub array_buffers: Vec<(u64, JObjectRef, usize)>,
    pub attached_threads: Vec<u64>,
}

/// JNI 运行时可变状态快照（供 `EmuSnapshot` 完整回滚对象表、注册表、方法/字段表与临时缓冲映射）
#[derive(Debug, Clone)]
pub struct JniSnapshot {
    pub objects: ObjectTable,
    pub pending_exception: JObjectRef,
    pub utf_buffers: HashMap<u64, JObjectRef>,
    pub array_buffers: HashMap<u64, (JObjectRef, usize)>,
    pub attached_threads: HashSet<u64>,
    pub static_fields: HashMap<(String, String), JValue>,
    pub registered_natives: Vec<RegisteredNative>,
    pub methods: HashMap<u64, MethodDesc>,
    pub method_lookup: HashMap<(String, String, String, bool), u64>,
    pub next_method_id: u64,
    pub fields: HashMap<u64, FieldDesc>,
    pub field_lookup: HashMap<(String, String, String, bool), u64>,
    pub next_field_id: u64,
}

#[derive(Debug, Clone)]
pub enum JniYieldRequest {
    FindClass {
        name: String,
    },
    GetSuperclass {
        class_name: String,
    },
    IsInstanceOf {
        obj: JObjectRef,
        class_name: String,
    },
    IsAssignableFrom {
        sub: String,
        sup: String,
    },
    NewObject {
        class_name: String,
        method: MethodDesc,
        args: Vec<JValue>,
    },
    CallMethod {
        class_name: String,
        obj: Option<JObjectRef>,
        nonvirtual: bool,
        method: MethodDesc,
        args: Vec<JValue>,
        ret_sig: char,
    },
    GetField {
        class_name: String,
        obj: Option<JObjectRef>,
        field: FieldDesc,
    },
    SetField {
        class_name: String,
        obj: Option<JObjectRef>,
        field: FieldDesc,
        value: JValue,
    },
}

#[derive(Debug, Clone, Copy)]
pub enum JniYieldReply {
    Value(JValue),
    Exception(JObjectRef),
}

#[derive(Debug, Clone)]
pub(crate) enum JniYieldMeta {
    FindClass {
        name: String,
    },
    GetSuperclass {
        class_name: String,
    },
    IsInstanceOf {
        obj_cls: String,
        target_cls: String,
    },
    IsAssignableFrom {
        sub: String,
        sup: String,
    },
    NewObject {
        cls_raw: u64,
        class_name: String,
        method: MethodDesc,
        args: Vec<JValue>,
    },
    CallMethod {
        base_slot: usize,
        target_raw: u64,
        class_name: String,
        method: MethodDesc,
        args: Vec<JValue>,
        ret_sig: char,
    },
    GetInstanceField {
        slot: usize,
        obj_raw: u64,
        class_name: String,
        field: FieldDesc,
    },
    GetStaticField {
        slot: usize,
        cls_raw: u64,
        class_name: String,
        field: FieldDesc,
    },
    SetField {
        is_static: bool,
        target_raw: u64,
        class_name: String,
        field: FieldDesc,
        value: JValue,
    },
}

#[derive(Debug, Clone)]
pub(crate) struct PendingJniYield {
    pub request: JniYieldRequest,
    pub trace_insn: Option<usize>,
    pub lr: u64,
    pub meta: JniYieldMeta,
}

/// 纯 Rust 伪造的 Dalvik/ART JNI 虚拟机桥接层
pub struct JniVm {
    pub objects: ObjectTable,
    pub registered_natives: Vec<RegisteredNative>,
    pub package_name: String,
    pub device_profile: DeviceProfile,

    methods: HashMap<u64, MethodDesc>,
    method_lookup: HashMap<(String, String, String, bool), u64>,
    next_method_id: u64,

    fields: HashMap<u64, FieldDesc>,
    field_lookup: HashMap<(String, String, String, bool), u64>,
    next_field_id: u64,

    /// 类静态字段表：`(normalized_class_name, field_name) -> JValue`
    static_fields: HashMap<(String, String), JValue>,

    /// 轻量 DEX 元数据索引（类继承链、方法/字段签名、静态常量初值）
    pub dex_index: DexIndex,
    /// `FindClass` 严格模式：开启且已加载 DEX 时，非系统类不存在返回 `NULL` 并挂 `ClassNotFoundException`
    pub strict_find_class: bool,
    /// 将字段读写 (`Get/Set*Field`, `Get/SetStatic*Field`) 直接透传给 `JniHandler`，跳过本地字段缓存与内置兜底
    pub defer_fields_to_handler: bool,
    pub diag: EnvDiag,
    pub breadcrumbs: BreadcrumbRing,
    pub jni_tracer: JniTracer,

    pending_exception: JObjectRef,
    /// 记录 `GetStringUTFChars` 分配的缓冲区，供 `ReleaseStringUTFChars` 追踪
    utf_buffers: HashMap<u64, JObjectRef>,
    /// 记录 `GetByteArrayElements` 分配的 `(jbyteArray, len)`，供 `ReleaseByteArrayElements` 回写
    array_buffers: HashMap<u64, (JObjectRef, usize)>,

    handler: Box<dyn JniHandler>,
    initialized: bool,
    pub(crate) yield_on_jni: bool,
    pub(crate) pending_yield: Option<PendingJniYield>,
    attached_threads: HashSet<u64>,
}

impl Default for JniVm {
    fn default() -> Self {
        Self::new(Box::new(DefaultJniHandler))
    }
}

impl JniVm {
    pub fn new(handler: Box<dyn JniHandler>) -> Self {
        Self {
            objects: ObjectTable::new(),
            registered_natives: Vec::new(),
            package_name: "com.example.app".to_string(),
            device_profile: DeviceProfile::default(),
            methods: HashMap::new(),
            method_lookup: HashMap::new(),
            next_method_id: 0x2000_0001,
            fields: HashMap::new(),
            field_lookup: HashMap::new(),
            next_field_id: 0x3000_0001,
            static_fields: HashMap::new(),
            dex_index: DexIndex::new(),
            strict_find_class: false,
            defer_fields_to_handler: false,
            diag: EnvDiag::new(),
            breadcrumbs: BreadcrumbRing::new(),
            jni_tracer: JniTracer::new(),
            pending_exception: JObjectRef::NULL,
            utf_buffers: HashMap::new(),
            array_buffers: HashMap::new(),
            handler,
            initialized: false,
            yield_on_jni: false,
            pending_yield: None,
            attached_threads: HashSet::from([crate::os::MAIN_THREAD_TID]),
        }
    }

    pub fn attach_thread(&mut self, tid: u64) {
        self.attached_threads.insert(tid);
    }

    pub fn detach_thread(&mut self, tid: u64) {
        self.attached_threads.remove(&tid);
    }

    pub fn is_thread_attached(&self, tid: u64) -> bool {
        self.attached_threads.contains(&tid)
    }

    /// 设置类静态字段（类名自动归一化 `.` -> `/`；对象引用自动持有 GlobalRef 避免被 PopLocalFrame 回收）
    pub fn set_static_field(&mut self, class_name: &str, field_name: &str, val: JValue) {
        let cls = class_name.replace('.', "/");
        if let JValue::Object(r) = val {
            if !r.is_null() {
                self.objects.new_global(r);
            }
        }
        self.static_fields
            .insert((cls, field_name.to_string()), val);
    }

    /// 查询类静态字段
    pub fn get_static_field(&self, class_name: &str, field_name: &str) -> Option<&JValue> {
        let cls = class_name.replace('.', "/");
        self.static_fields.get(&(cls, field_name.to_string()))
    }

    /// 设置实例对象（`JObject::Custom`）字段（对象引用自动升级 GlobalRef 避免被 PopLocalFrame 回收）
    pub fn set_instance_field(&mut self, obj: JObjectRef, field_name: &str, val: JValue) {
        if let JValue::Object(r) = val {
            if !r.is_null() {
                self.objects.new_global(r);
            }
        }
        if let Some(JObject::Custom { fields, .. }) = self.objects.get_mut(obj) {
            fields.insert(field_name.to_string(), val);
        }
    }

    /// 查询实例对象（`JObject::Custom`）字段
    pub fn get_instance_field(&self, obj: JObjectRef, field_name: &str) -> Option<JValue> {
        if let Some(JObject::Custom { fields, .. }) = self.objects.get(obj) {
            fields.get(field_name).copied()
        } else {
            None
        }
    }

    /// 按 FieldID 反查字段描述（含所属类名、字段名、签名与是否静态；ID 仅在当前进程有效）
    pub fn describe_field(&self, id: u64) -> Option<&FieldDesc> {
        self.fields.get(&id)
    }

    /// 列出本次运行内已 intern 的全部字段（按 FieldID 升序）
    pub fn list_fields(&self) -> Vec<(u64, &FieldDesc)> {
        let mut items: Vec<(u64, &FieldDesc)> = self.fields.iter().map(|(&k, v)| (k, v)).collect();
        items.sort_by_key(|(id, _)| *id);
        items
    }

    /// 按 MethodID 反查方法描述（含所属类名、方法名、签名与是否静态；ID 仅在当前进程有效）
    pub fn describe_method(&self, id: u64) -> Option<&MethodDesc> {
        self.methods.get(&id)
    }

    /// 列出本次运行内已 intern 的全部方法（按 MethodID 升序）
    pub fn list_methods(&self) -> Vec<(u64, &MethodDesc)> {
        let mut items: Vec<(u64, &MethodDesc)> =
            self.methods.iter().map(|(&k, v)| (k, v)).collect();
        items.sort_by_key(|(id, _)| *id);
        items
    }

    /// 按 `jobject` / `jclass` 句柄反查 `(class_name, kind)`
    pub fn describe_object(&self, r: JObjectRef) -> Option<(String, &'static str)> {
        let obj = self.objects.get(r)?;
        let kind = match obj {
            JObject::Class { .. } => "class",
            JObject::String(_) => "string",
            JObject::BooleanArray(_) => "boolean[]",
            JObject::ByteArray(_) => "byte[]",
            JObject::CharArray(_) => "char[]",
            JObject::ShortArray(_) => "short[]",
            JObject::IntArray(_) => "int[]",
            JObject::LongArray(_) => "long[]",
            JObject::FloatArray(_) => "float[]",
            JObject::DoubleArray(_) => "double[]",
            JObject::ObjectArray(_) => "object[]",
            JObject::DirectBuffer { .. } => "directBuffer",
            JObject::Custom { .. } => "custom",
            _ => "builtin",
        };
        Some((obj.class_name().to_string(), kind))
    }

    /// 捕获 JNI 对象引用表、方法/字段注册表与临时缓冲区映射快照
    pub fn snapshot_state(&self) -> JniSnapshot {
        JniSnapshot {
            objects: self.objects.clone(),
            pending_exception: self.pending_exception,
            utf_buffers: self.utf_buffers.clone(),
            array_buffers: self.array_buffers.clone(),
            attached_threads: self.attached_threads.clone(),
            static_fields: self.static_fields.clone(),
            registered_natives: self.registered_natives.clone(),
            methods: self.methods.clone(),
            method_lookup: self.method_lookup.clone(),
            next_method_id: self.next_method_id,
            fields: self.fields.clone(),
            field_lookup: self.field_lookup.clone(),
            next_field_id: self.next_field_id,
        }
    }

    /// 恢复 JNI 对象引用表、方法/字段注册表与临时缓冲区映射快照
    pub fn restore_state(&mut self, snap: &JniSnapshot) {
        self.objects = snap.objects.clone();
        self.pending_exception = snap.pending_exception;
        self.utf_buffers = snap.utf_buffers.clone();
        self.array_buffers = snap.array_buffers.clone();
        self.attached_threads = snap.attached_threads.clone();
        self.static_fields = snap.static_fields.clone();
        self.registered_natives = snap.registered_natives.clone();
        self.methods = snap.methods.clone();
        self.method_lookup = snap.method_lookup.clone();
        self.next_method_id = snap.next_method_id;
        self.fields = snap.fields.clone();
        self.field_lookup = snap.field_lookup.clone();
        self.next_field_id = snap.next_field_id;
    }

    /// 弹出 JNI 局部引用帧，并顺带回收帧内已销毁 `jstring`/`jarray` 遗留的未释放 guest 缓冲区
    pub fn pop_local_frame(&mut self, mem: &mut MemoryManager, keep: JObjectRef) -> usize {
        let removed = self.objects.pop_local_frame(keep);
        let orphan_utf: Vec<u64> = self
            .utf_buffers
            .iter()
            .filter_map(|(&addr, &obj_ref)| self.objects.get(obj_ref).is_none().then_some(addr))
            .collect();
        for addr in orphan_utf {
            self.utf_buffers.remove(&addr);
            mem.free_heap(addr);
        }
        let orphan_arr: Vec<u64> = self
            .array_buffers
            .iter()
            .filter_map(|(&addr, &(obj_ref, _))| {
                self.objects.get(obj_ref).is_none().then_some(addr)
            })
            .collect();
        for addr in orphan_arr {
            self.array_buffers.remove(&addr);
            mem.free_heap(addr);
        }
        removed
    }

    pub fn with_package_name(mut self, pkg: impl Into<String>) -> Self {
        self.package_name = pkg.into();
        self
    }

    pub fn set_device_profile(&mut self, profile: DeviceProfile) {
        self.device_profile = profile;
    }

    /// 替换业务 `JniHandler` 实现
    pub fn set_handler(&mut self, handler: Box<dyn JniHandler>) {
        self.handler = handler;
    }

    /// 初始化 `JavaVM*`、`JNIEnv*` 虚函数表与跳板区（Unicorn 填 `RET`，非 Unicorn 填 `SVC #0x1002`）
    pub fn init<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
    ) -> EmuResult<()> {
        if self.initialized {
            return Ok(());
        }

        // 1. 映射 vtable 页（JavaVM + JNIEnv 共 2 页，只读）
        mem.map_labeled(
            uc,
            JNI_VM_BASE,
            PAGE_SIZE * 2,
            Prot::READ,
            "[emu:jni_vtables]",
            0,
        )?;

        // 2. 映射 JNI 跳板代码页（RX）
        mem.map_labeled(
            uc,
            JNI_TRAMPOLINE_BASE,
            JNI_TRAMPOLINE_SIZE,
            Prot::READ | Prot::EXEC,
            "[emu:jni_trampoline]",
            0,
        )?;

        let tramp_insn = if uc.uses_svc_trampolines() {
            ARM64_SVC_JNI_INSN
        } else {
            ARM64_RET_INSN
        };

        // 3. 写入 JavaVM 实例及 JNIInvokeInterface 虚表
        let vm_vtable_addr = JNI_VM_BASE + 0x10;
        mem.write_u64(uc, JNI_VM_BASE, vm_vtable_addr)?;
        for slot in 0..VM_SLOT_COUNT {
            let tramp = JNI_TRAMPOLINE_BASE + (slot as u64) * 4;
            mem.write_u32(uc, tramp, tramp_insn)?;
            mem.write_u64(uc, vm_vtable_addr + (slot as u64) * 8, tramp)?;
        }

        // 4. 写入 JNIEnv 实例及 JNINativeInterface 虚表
        let env_vtable_addr = JNI_ENV_BASE + 0x10;
        mem.write_u64(uc, JNI_ENV_BASE, env_vtable_addr)?;
        for slot in 0..ENV_SLOT_COUNT {
            let tramp = JNI_TRAMPOLINE_BASE + ((ENV_TRAMPOLINE_SLOT_OFFSET + slot) as u64) * 4;
            mem.write_u32(uc, tramp, tramp_insn)?;
            mem.write_u64(uc, env_vtable_addr + (slot as u64) * 8, tramp)?;
        }

        self.initialized = true;
        Ok(())
    }

    /// 按目标后端重写 `JavaVM*` 与 `JNIEnv*` 全部跳板槽位指令（`RET` 或 `SVC #0x1002`）
    pub(crate) fn rewrite_trampolines_for_backend<B: CpuBackend + ?Sized>(
        &self,
        uc: &mut B,
        mem: &MemoryManager,
    ) -> EmuResult<()> {
        let tramp_insn = if uc.uses_svc_trampolines() {
            ARM64_SVC_JNI_INSN
        } else {
            ARM64_RET_INSN
        };
        for slot in 0..VM_SLOT_COUNT {
            let tramp = JNI_TRAMPOLINE_BASE + (slot as u64) * 4;
            mem.write_u32(uc, tramp, tramp_insn)?;
        }
        for slot in 0..ENV_SLOT_COUNT {
            let tramp = JNI_TRAMPOLINE_BASE + ((ENV_TRAMPOLINE_SLOT_OFFSET + slot) as u64) * 4;
            mem.write_u32(uc, tramp, tramp_insn)?;
        }
        Ok(())
    }

    pub(crate) fn export_tape_state(&self) -> JniTapeState {
        let (dex_count, dex_classes) = self.dex_index.export_raw();
        JniTapeState {
            package_name: self.package_name.clone(),
            device_profile: self.device_profile.clone(),
            objects: self.objects.export_raw(),
            registered_natives: self.registered_natives.clone(),
            methods: self
                .methods
                .iter()
                .map(|(&id, m)| (id, m.clone()))
                .collect(),
            next_method_id: self.next_method_id,
            fields: self.fields.iter().map(|(&id, f)| (id, f.clone())).collect(),
            next_field_id: self.next_field_id,
            static_fields: self
                .static_fields
                .iter()
                .map(|((c, f), &v)| (c.clone(), f.clone(), v))
                .collect(),
            dex_count,
            dex_classes,
            strict_find_class: self.strict_find_class,
            defer_fields_to_handler: self.defer_fields_to_handler,
            pending_exception: self.pending_exception,
            utf_buffers: self.utf_buffers.iter().map(|(&a, &r)| (a, r)).collect(),
            array_buffers: self
                .array_buffers
                .iter()
                .map(|(&a, &(r, l))| (a, r, l))
                .collect(),
            attached_threads: self.attached_threads.iter().copied().collect(),
        }
    }

    pub(crate) fn restore_tape_state_and_rewrite<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &MemoryManager,
        state: JniTapeState,
    ) -> EmuResult<()> {
        self.package_name = state.package_name;
        self.device_profile = state.device_profile;
        self.objects = ObjectTable::from_raw(state.objects);
        self.registered_natives = state.registered_natives;
        self.methods.clear();
        self.method_lookup.clear();
        for (id, desc) in state.methods {
            self.method_lookup.insert(
                (
                    desc.class_name.clone(),
                    desc.name.clone(),
                    desc.sig.clone(),
                    desc.is_static,
                ),
                id,
            );
            self.methods.insert(id, desc);
        }
        self.next_method_id = state.next_method_id;
        self.fields.clear();
        self.field_lookup.clear();
        for (id, desc) in state.fields {
            self.field_lookup.insert(
                (
                    desc.class_name.clone(),
                    desc.name.clone(),
                    desc.sig.clone(),
                    desc.is_static,
                ),
                id,
            );
            self.fields.insert(id, desc);
        }
        self.next_field_id = state.next_field_id;
        self.static_fields = state
            .static_fields
            .into_iter()
            .map(|(c, f, v)| ((c, f), v))
            .collect();
        self.dex_index = DexIndex::from_raw(state.dex_count, state.dex_classes);
        self.strict_find_class = state.strict_find_class;
        self.defer_fields_to_handler = state.defer_fields_to_handler;
        self.pending_exception = state.pending_exception;
        self.utf_buffers = state.utf_buffers.into_iter().collect();
        self.array_buffers = state
            .array_buffers
            .into_iter()
            .map(|(a, r, l)| (a, (r, l)))
            .collect();
        self.attached_threads = state.attached_threads.into_iter().collect();
        self.initialized = true;
        self.yield_on_jni = false;
        self.pending_yield = None;
        self.rewrite_trampolines_for_backend(uc, mem)
    }

    #[inline]
    pub const fn java_vm_ptr(&self) -> u64 {
        JNI_VM_BASE
    }

    #[inline]
    pub const fn jni_env_ptr(&self) -> u64 {
        JNI_ENV_BASE
    }

    /// 替换并返回旧的 `JniHandler`（供二期时间旅行录制/回放包装或还原原业务回调）
    pub fn swap_handler(&mut self, handler: Box<dyn JniHandler>) -> Box<dyn JniHandler> {
        std::mem::replace(&mut self.handler, handler)
    }

    pub fn pending_exception(&self) -> JObjectRef {
        self.pending_exception
    }

    pub fn throw_exception(&mut self, exc: JObjectRef) -> bool {
        if exc.is_null() {
            self.clear_pending_exception();
            return true;
        }
        let pinned = self.objects.new_global(exc);
        if pinned.is_null() {
            return false;
        }
        let old = self.pending_exception;
        if !old.is_null() {
            self.objects.delete_global(old);
        }
        self.pending_exception = pinned;
        true
    }

    pub fn clear_pending_exception(&mut self) {
        let old = self.pending_exception;
        self.pending_exception = JObjectRef::NULL;
        if !old.is_null() {
            self.objects.delete_global(old);
        }
    }

    pub fn take_pending_exception(&mut self) -> Option<JObjectRef> {
        let exc = self.pending_exception;
        if exc.is_null() {
            return None;
        }
        let local = self.objects.retain_local(exc);
        self.pending_exception = JObjectRef::NULL;
        self.objects.delete_global(exc);
        (!local.is_null()).then_some(local)
    }

    /// 查询通过 `RegisterNatives` 动态注册的本地方法
    pub fn find_registered_native(
        &self,
        class_name: &str,
        name: &str,
    ) -> Option<&RegisteredNative> {
        let norm = class_name.replace('.', "/");
        self.registered_natives
            .iter()
            .find(|r| r.class_name == norm && r.name == name)
    }

    fn intern_method(
        &mut self,
        class_name: String,
        name: String,
        sig: String,
        is_static: bool,
    ) -> u64 {
        let key = (class_name.clone(), name.clone(), sig.clone(), is_static);
        if let Some(&id) = self.method_lookup.get(&key) {
            return id;
        }
        let id = self.next_method_id;
        self.next_method_id += 1;
        self.methods.insert(
            id,
            MethodDesc {
                class_name,
                name,
                sig,
                is_static,
            },
        );
        self.method_lookup.insert(key, id);
        id
    }

    fn intern_field(
        &mut self,
        class_name: String,
        name: String,
        sig: String,
        is_static: bool,
    ) -> u64 {
        let key = (class_name.clone(), name.clone(), sig.clone(), is_static);
        if let Some(&id) = self.field_lookup.get(&key) {
            return id;
        }
        let id = self.next_field_id;
        self.next_field_id += 1;
        self.fields.insert(
            id,
            FieldDesc {
                class_name,
                name,
                sig,
                is_static,
            },
        );
        self.field_lookup.insert(key, id);
        id
    }

    fn resolve_class_name(&self, class_ref: JObjectRef) -> String {
        match self.objects.get(class_ref) {
            Some(JObject::Class { name }) => name.clone(),
            Some(other) => other.class_name().to_string(),
            None => "<unknown>".to_string(),
        }
    }
}

/// 统一读取 JNI 三联槽位（`Call*Method` / `V` / `A` 及 `CallNonvirtual*Method`）的变参列表
#[inline]
fn read_jni_call_args<B: CpuBackend + ?Sized>(
    uc: &B,
    slot: usize,
    base_slot: usize,
    ptr_reg: u64,
    sig: &str,
) -> Vec<JValue> {
    read_jni_call_args_at(uc, slot, base_slot, 3, ptr_reg, sig)
}

#[inline]
fn read_jni_call_args_at<B: CpuBackend + ?Sized>(
    uc: &B,
    slot: usize,
    base_slot: usize,
    first_reg: usize,
    ptr_reg: u64,
    sig: &str,
) -> Vec<JValue> {
    match slot - base_slot {
        0 => read_varargs_direct(uc, first_reg, sig),
        1 => read_varargs_va_list(uc, ptr_reg, sig),
        _ => read_varargs_jvalue_array(uc, ptr_reg, sig),
    }
}

/// 按跳板地址分发 JNI 槽位（供 Unicorn Code Hook 与非 Unicorn `SVC #0x1002` 外部陷阱循环共用）
pub fn dispatch_jni_slot<B, D, F>(uc: &mut B, slot_addr: u64, get_state: &mut F) -> bool
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut JniVm, &mut MemoryManager),
{
    if slot_addr < JNI_TRAMPOLINE_BASE || !(slot_addr - JNI_TRAMPOLINE_BASE).is_multiple_of(4) {
        return false;
    }
    let raw_slot = ((slot_addr - JNI_TRAMPOLINE_BASE) / 4) as usize;
    let env_range = ENV_TRAMPOLINE_SLOT_OFFSET..ENV_TRAMPOLINE_SLOT_OFFSET + ENV_SLOT_COUNT;
    if raw_slot < VM_SLOT_COUNT {
        dispatch_java_vm(uc, raw_slot, crate::os::MAIN_THREAD_TID, get_state);
        true
    } else if env_range.contains(&raw_slot) {
        dispatch_jni_env(uc, raw_slot - ENV_TRAMPOLINE_SLOT_OFFSET, &mut |d| {
            let (vm, mem) = get_state(d);
            (vm, mem, None)
        });
        true
    } else {
        false
    }
}

/// 按跳板地址分发 JNI 槽位，并在命中内置时钟方法时按需采样 `VirtualFs` 纳秒时钟（保证 TT 录制/回放 lockstep 且非时钟调用零开销）
pub(crate) fn dispatch_jni_slot_with_clock<B, D, F>(
    uc: &mut B,
    slot_addr: u64,
    get_state: &mut F,
) -> bool
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut JniVm, &mut MemoryManager, &mut VirtualFs),
{
    if slot_addr < JNI_TRAMPOLINE_BASE || !(slot_addr - JNI_TRAMPOLINE_BASE).is_multiple_of(4) {
        return false;
    }
    let raw_slot = ((slot_addr - JNI_TRAMPOLINE_BASE) / 4) as usize;
    let env_range = ENV_TRAMPOLINE_SLOT_OFFSET..ENV_TRAMPOLINE_SLOT_OFFSET + ENV_SLOT_COUNT;
    if raw_slot < VM_SLOT_COUNT {
        let current_tid = get_state(uc.get_data_mut()).2.tid as u64;
        dispatch_java_vm(uc, raw_slot, current_tid, &mut |d| {
            let (vm, mem, _) = get_state(d);
            (vm, mem)
        });
        true
    } else if env_range.contains(&raw_slot) {
        let env_slot = raw_slot - ENV_TRAMPOLINE_SLOT_OFFSET;
        if env_slot == 18 {
            get_state(uc.get_data_mut()).2.stop_requested = true;
        }
        let clock_snap = maybe_sample_jni_clock_for_slot(uc, env_slot, get_state);
        if let Some((mono_ns, realtime_ns, uptime_ns)) = clock_snap {
            crate::jni::handler::with_jni_clock_snapshot(mono_ns, realtime_ns, uptime_ns, || {
                dispatch_jni_env(uc, env_slot, &mut |d| {
                    let (vm, mem, vfs) = get_state(d);
                    (vm, mem, Some(vfs))
                });
            });
        } else {
            dispatch_jni_env(uc, env_slot, &mut |d| {
                let (vm, mem, vfs) = get_state(d);
                (vm, mem, Some(vfs))
            });
        }
        true
    } else {
        false
    }
}

/// 仅当当前 JNIEnv 槽位将调用内置时钟方法时，提前通过 `VirtualFs::sample_clock_snapshot_for_jni` 采样一次（兼容 TT EventLogBus lockstep）
fn maybe_sample_jni_clock_for_slot<B, D, F>(
    uc: &mut B,
    slot: usize,
    get_state: &mut F,
) -> Option<(u64, u64, u64)>
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut JniVm, &mut MemoryManager, &mut crate::os::VirtualFs),
{
    if !matches!(slot, 28..=30 | 52..=54 | 61..=63 | 82..=84 | 91..=93 | 132..=134) {
        return None;
    }
    let x1 = uc.reg_read(RegisterARM64::X1).unwrap_or(0);
    let x2 = uc.reg_read(RegisterARM64::X2).unwrap_or(0);
    let x3 = if matches!(slot, 30 | 63 | 82..=84 | 91..=93) {
        uc.reg_read(RegisterARM64::X3).unwrap_or(0)
    } else {
        0
    };
    let x4 = if slot == 93 {
        uc.reg_read(RegisterARM64::X4).unwrap_or(0)
    } else {
        0
    };
    let (vm, _, vfs) = get_state(uc.get_data_mut());
    let needs_clock = match slot {
        // CallStaticLongMethod / V / A
        132..=134 => vm.methods.get(&x2).is_some_and(|m| {
            let cls = vm.resolve_class_name(JObjectRef(x1));
            matches!(
                (cls.as_str(), m.name.as_str()),
                ("java/lang/System", "currentTimeMillis" | "nanoTime")
                    | (
                        "android/os/SystemClock",
                        "uptimeMillis" | "elapsedRealtime" | "elapsedRealtimeNanos"
                    )
            )
        }),
        // NewObject / V / A: java/util/Date.<init>()（不含有效 (J)V 显式毫秒构造）
        28..=30 => vm.methods.get(&x2).is_some_and(|m| {
            vm.resolve_class_name(JObjectRef(x1)) == "java/util/Date"
                && (!m.sig.starts_with("(J") || (slot == 30 && x3 == 0))
        }),
        // CallVoidMethod / CallNonvirtualVoidMethod: AllocObject("java/util/Date") 后调用 <init>()
        61..=63 | 91..=93 => {
            let mid = if slot >= 91 { x3 } else { x2 };
            let is_a = slot == 63 || slot == 93;
            let a_ptr = if slot == 93 { x4 } else { x3 };
            vm.methods.get(&mid).is_some_and(|m| {
                m.name == "<init>" && (!m.sig.starts_with("(J") || (is_a && a_ptr == 0))
            }) && matches!(
                vm.objects.get(JObjectRef(x1)),
                Some(JObject::Custom { class_name, .. }) if class_name == "java/util/Date"
            )
        }
        // CallLongMethod / CallNonvirtualLongMethod: java/util/Date.getTime() (仅当对象尚未记录合法 Long time 字段)
        52..=54 | 82..=84 => {
            let mid = if slot >= 82 { x3 } else { x2 };
            vm.methods.get(&mid).is_some_and(|m| m.name == "getTime")
                && matches!(
                    vm.objects.get(JObjectRef(x1)),
                    Some(JObject::Custom { class_name, fields })
                        if class_name == "java/util/Date"
                            && !matches!(fields.get("time"), Some(JValue::Long(_)))
                )
        }
        _ => false,
    };
    if needs_clock {
        Some(vfs.sample_clock_snapshot_for_jni())
    } else {
        None
    }
}

/// 挂载 JNI 跳板区 Code Hook
pub fn attach_jni_hook<'a, D, F>(uc: &mut Unicorn<'a, D>, mut get_state: F) -> EmuResult<UcHookId>
where
    F: FnMut(&mut D) -> (&mut JniVm, &mut MemoryManager) + 'a,
{
    let hook_id = uc.add_code_hook(
        JNI_TRAMPOLINE_BASE,
        JNI_TRAMPOLINE_BASE + JNI_TRAMPOLINE_SIZE,
        move |uc, addr, _size| {
            dispatch_jni_slot(uc, addr, &mut get_state);
        },
    )?;

    Ok(hook_id)
}

/// 分派 `JavaVM` (`JNIInvokeInterface`) 方法
fn dispatch_java_vm<B, D, F>(uc: &mut B, slot: usize, current_tid: u64, get_state: &mut F)
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut JniVm, &mut MemoryManager),
{
    let x1 = uc.reg_read(RegisterARM64::X1).unwrap_or(0);
    let x2 = uc.reg_read(RegisterARM64::X2).unwrap_or(0) as i32;
    let ret: i32 = match slot {
        3 => JNI_OK,
        5 => {
            get_state(uc.get_data_mut()).0.detach_thread(current_tid);
            JNI_OK
        }
        4 | 7 => {
            let env_ptr = {
                let (vm, _) = get_state(uc.get_data_mut());
                if x1 != 0 {
                    vm.attach_thread(current_tid);
                }
                vm.jni_env_ptr()
            };
            if x1 != 0 {
                let _ = uc.mem_write(x1, &env_ptr.to_le_bytes());
                JNI_OK
            } else {
                JNI_ERR
            }
        }
        6 => {
            if x1 == 0 {
                JNI_ERR
            } else if !matches!(
                x2,
                0x0001_0001 | 0x0001_0002 | 0x0001_0004 | 0x0001_0006
            ) {
                let _ = uc.mem_write(x1, &0u64.to_le_bytes());
                JNI_EVERSION
            } else {
                let (attached, env_ptr) = {
                    let (vm, _) = get_state(uc.get_data_mut());
                    (vm.is_thread_attached(current_tid), vm.jni_env_ptr())
                };
                if attached {
                    let _ = uc.mem_write(x1, &env_ptr.to_le_bytes());
                    JNI_OK
                } else {
                    let _ = uc.mem_write(x1, &0u64.to_le_bytes());
                    JNI_EDETACHED
                }
            }
        }
        _ => {
            tracing::warn!(target: "runidbg::jni", "[JNI] 未实现的 JavaVM 槽位: slot={slot}");
            JNI_ERR
        }
    };

    let _ = uc.reg_write(RegisterARM64::X0, ret as i64 as u64);
}

/// 分派 `JNIEnv` (`JNINativeInterface`) 方法
fn dispatch_jni_env<B, D, F>(uc: &mut B, slot: usize, get_state: &mut F)
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut JniVm, &mut MemoryManager, Option<&mut VirtualFs>),
{
    // 每次 JNI 分发前清零线程局部 hook ID，防止未追踪槽位残留的 hook_id 污染后续 JniTracer 事件
    set_last_jni_hook_id(None);
    get_state(uc.get_data_mut()).0.pending_yield = None;
    let lr = uc.reg_read(RegisterARM64::LR).unwrap_or(0);
    let x1 = uc.reg_read(RegisterARM64::X1).unwrap_or(0);
    let x2 = uc.reg_read(RegisterARM64::X2).unwrap_or(0);
    let x3 = uc.reg_read(RegisterARM64::X3).unwrap_or(0);
    let x4 = uc.reg_read(RegisterARM64::X4).unwrap_or(0);

    let ret: u64 = match slot {
        // 4: GetVersion
        4 => JNI_VERSION_1_6 as u64,

        // 5: DefineClass
        5 => {
            let name = read_guest_cstr(uc, x1, 512);
            get_state(uc.get_data_mut())
                .0
                .objects
                .find_or_create_class(&name)
                .0
        }

        // 6: FindClass
        6 => {
            let name = read_guest_cstr(uc, x1, 512);
            let (vm, _, vfs) = get_state(uc.get_data_mut());
            let out = if vm.strict_find_class
                && !vm.dex_index.is_empty()
                && !is_system_or_array_class(&name)
                && !vm.dex_index.has_class(&name)
            {
                set_last_jni_hook_id(None);
                let exc = vm
                    .objects
                    .add_string(format!("java.lang.ClassNotFoundException: {name}"));
                let old = vm.pending_exception;
                if !old.is_null() {
                    vm.objects.delete_global(old);
                }
                vm.objects.new_global(exc);
                vm.objects.delete_local(exc);
                vm.pending_exception = exc;
                vm.breadcrumbs
                    .push(format!("[JNI] FindClass({name}) -> NULL (ClassNotFound)"));
                0
            } else if vm.yield_on_jni {
                let trace_insn = vfs.as_deref().and_then(|v| v.active_trace_insn);
                vm.pending_yield = Some(PendingJniYield {
                    request: JniYieldRequest::FindClass { name: name.clone() },
                    trace_insn,
                    lr,
                    meta: JniYieldMeta::FindClass { name },
                });
                return;
            } else {
                let mut ctx = JniContext::new(
                    &mut vm.objects,
                    &vm.package_name,
                    &mut vm.pending_exception,
                    vfs,
                );
                vm.handler.find_class(&mut ctx, &name).0
            };
            if vm.jni_tracer.enabled {
                let max_len = vm.jni_tracer.max_str_len;
                let ret_s = format_jobject_summary(&vm.objects, JObjectRef(out), max_len);
                vm.jni_tracer.record(
                    "FindClass",
                    name.clone(),
                    out,
                    "",
                    "",
                    vec![format!("{name:?}")],
                    ret_s,
                    out == 0,
                );
            }
            out
        }

        // 7: FromReflectedMethod
        7 => match get_state(uc.get_data_mut()).0.objects.get(JObjectRef(x1)) {
            Some(JObject::ReflectedMethod { method_id }) => *method_id,
            _ => x1,
        },

        // 8: FromReflectedField
        8 => match get_state(uc.get_data_mut()).0.objects.get(JObjectRef(x1)) {
            Some(JObject::ReflectedField { field_id }) => *field_id,
            _ => x1,
        },

        // 9: ToReflectedMethod
        9 => {
            get_state(uc.get_data_mut())
                .0
                .objects
                .add_local(JObject::ReflectedMethod { method_id: x2 })
                .0
        }

        // 10: GetSuperclass
        10 => {
            let (vm, _, vfs) = get_state(uc.get_data_mut());
            let cls = vm.resolve_class_name(JObjectRef(x1));
            if cls == "java/lang/Object" || cls == "<unknown>" {
                0
            } else if vm.yield_on_jni {
                let trace_insn = vfs.as_deref().and_then(|v| v.active_trace_insn);
                vm.pending_yield = Some(PendingJniYield {
                    request: JniYieldRequest::GetSuperclass {
                        class_name: cls.clone(),
                    },
                    trace_insn,
                    lr,
                    meta: JniYieldMeta::GetSuperclass { class_name: cls },
                });
                0
            } else {
                let from_handler = {
                    let mut ctx = JniContext::new(
                        &mut vm.objects,
                        &vm.package_name,
                        &mut vm.pending_exception,
                        vfs,
                    );
                    vm.handler.get_superclass(&mut ctx, &cls)
                };
                if let Some(r) = from_handler {
                    r.0
                } else if let Some(super_cls) =
                    vm.dex_index.get_superclass(&cls).map(str::to_string)
                {
                    vm.objects.find_or_create_class(&super_cls).0
                } else {
                    vm.objects.find_or_create_class("java/lang/Object").0
                }
            }
        }

        // 11: IsAssignableFrom
        11 => {
            if x1 == x2 {
                JNI_TRUE
            } else {
                let (vm, _, vfs) = get_state(uc.get_data_mut());
                let sub = vm.resolve_class_name(JObjectRef(x1));
                let sup = vm.resolve_class_name(JObjectRef(x2));
                if sup == "java/lang/Object" {
                    JNI_TRUE
                } else if vm.yield_on_jni {
                    let trace_insn = vfs.as_deref().and_then(|v| v.active_trace_insn);
                    vm.pending_yield = Some(PendingJniYield {
                        request: JniYieldRequest::IsAssignableFrom {
                            sub: sub.clone(),
                            sup: sup.clone(),
                        },
                        trace_insn,
                        lr,
                        meta: JniYieldMeta::IsAssignableFrom { sub, sup },
                    });
                    0
                } else {
                    let from_handler = {
                        let mut ctx = JniContext::new(
                            &mut vm.objects,
                            &vm.package_name,
                            &mut vm.pending_exception,
                            vfs,
                        );
                        vm.handler.is_assignable_from(&mut ctx, &sub, &sup)
                    };
                    if let Some(ok) = from_handler {
                        if ok {
                            JNI_TRUE
                        } else {
                            JNI_FALSE
                        }
                    } else if let Some(ok) = vm.dex_index.is_assignable_from(&sub, &sup) {
                        if ok {
                            JNI_TRUE
                        } else {
                            JNI_FALSE
                        }
                    } else {
                        JNI_FALSE
                    }
                }
            }
        }

        // 12: ToReflectedField
        12 => {
            get_state(uc.get_data_mut())
                .0
                .objects
                .add_local(JObject::ReflectedField { field_id: x2 })
                .0
        }

        // 13: Throw（用 GlobalRef 固定 pending_exception 防止 DeleteLocalRef 误删；校验未知句柄避免 ExceptionCheck/ExceptionOccurred 不一致）
        13 => {
            let (vm, _, _) = get_state(uc.get_data_mut());
            if vm.throw_exception(JObjectRef(x1)) {
                JNI_OK as u64
            } else {
                JNI_ERR as u64
            }
        }

        // 14: ThrowNew
        14 => {
            let msg = (x2 != 0).then(|| {
                let bytes = read_guest_cstr_bytes(uc, x2, 64 * 1024);
                decode_mutf8(&bytes)
            });
            let (vm, _, _) = get_state(uc.get_data_mut());
            let cls = vm.resolve_class_name(JObjectRef(x1));
            if cls == "<unknown>" {
                JNI_ERR as u64
            } else {
                tracing::warn!(
                    target: "runidbg::jni",
                    "[JNI] ThrowNew({cls}, {:?})",
                    msg.as_deref()
                );
                let mut fields = HashMap::new();
                let msg_ref = msg.map(|s| vm.objects.add_string(s));
                if let Some(r) = msg_ref {
                    fields.insert("detailMessage".to_string(), JValue::Object(r));
                }
                let exc = vm.objects.add_local(JObject::Custom {
                    class_name: cls,
                    fields,
                });
                if let Some(r) = msg_ref {
                    vm.objects.delete_local(r);
                }
                vm.throw_exception(exc);
                vm.objects.delete_local(exc);
                JNI_OK as u64
            }
        }

        // 15: ExceptionOccurred（返回新的局部引用计数，防止 DeleteLocalRef 破坏挂起异常）
        15 => {
            let (vm, _, _) = get_state(uc.get_data_mut());
            let exc = vm.pending_exception;
            vm.objects.retain_local(exc).0
        }

        // 16: ExceptionDescribe
        16 => {
            let (vm, _, _) = get_state(uc.get_data_mut());
            let exc = vm.pending_exception;
            if !exc.is_null() {
                let desc = match vm.objects.get(exc) {
                    Some(JObject::String(s)) => s.clone(),
                    Some(JObject::Custom { class_name, fields }) => {
                        match fields
                            .get("detailMessage")
                            .and_then(JValue::as_object)
                            .and_then(|r| vm.objects.get_string(r))
                        {
                            Some(msg) => format!("{class_name}: {msg}"),
                            None => class_name.clone(),
                        }
                    }
                    Some(other) => other.class_name().to_string(),
                    None => "<exception>".to_string(),
                };
                tracing::warn!(target: "runidbg::jni", "[JNI] ExceptionDescribe: {desc}");
            }
            0
        }

        // 17: ExceptionClear
        17 => {
            get_state(uc.get_data_mut()).0.clear_pending_exception();
            0
        }

        // 18: FatalError
        18 => {
            let msg = read_guest_cstr(uc, x1, 512);
            tracing::error!(target: "runidbg::jni", "FatalError: {msg}");
            let _ = CpuBackend::stop(uc);
            0
        }

        // 19: PushLocalFrame
        19 => {
            get_state(uc.get_data_mut()).0.objects.push_local_frame();
            JNI_OK as u64
        }

        // 26: EnsureLocalCapacity
        26 => JNI_OK as u64,

        // 20: PopLocalFrame
        20 => {
            let (vm, mem, _) = get_state(uc.get_data_mut());
            vm.pop_local_frame(mem, JObjectRef(x1));
            x1
        }

        // 25: NewLocalRef（增加局部引用计数，避免 DeleteLocalRef 误删共享本体）
        25 => {
            get_state(uc.get_data_mut())
                .0
                .objects
                .retain_local(JObjectRef(x1))
                .0
        }

        // 21: NewGlobalRef / 226: NewWeakGlobalRef
        21 | 226 => {
            get_state(uc.get_data_mut())
                .0
                .objects
                .new_global(JObjectRef(x1))
                .0
        }

        // 22: DeleteGlobalRef / 227: DeleteWeakGlobalRef
        22 | 227 => {
            get_state(uc.get_data_mut())
                .0
                .objects
                .delete_global(JObjectRef(x1));
            0
        }

        // 23: DeleteLocalRef
        23 => {
            get_state(uc.get_data_mut())
                .0
                .objects
                .delete_local(JObjectRef(x1));
            0
        }

        // 24: IsSameObject
        24 => {
            if x1 == x2 {
                JNI_TRUE
            } else {
                JNI_FALSE
            }
        }

        // 27: AllocObject
        27 => {
            let (vm, _, _) = get_state(uc.get_data_mut());
            let cls = vm.resolve_class_name(JObjectRef(x1));
            let obj = match cls.as_str() {
                "java/lang/StringBuilder" | "java/lang/StringBuffer" => JObject::StringBuilder {
                    class_name: cls,
                    units: Vec::new(),
                },
                "java/lang/String" => JObject::String(String::new()),
                "java/util/ArrayList"
                | "java/util/LinkedList"
                | "java/util/Vector"
                | "java/util/HashSet"
                | "java/util/LinkedHashSet" => JObject::List {
                    class_name: cls,
                    items: Vec::new(),
                },
                "java/util/HashMap" | "java/util/LinkedHashMap" | "java/util/TreeMap" => {
                    JObject::Map {
                        class_name: cls,
                        entries: Vec::new(),
                    }
                }
                _ => JObject::Custom {
                    class_name: cls,
                    fields: HashMap::new(),
                },
            };
            vm.objects.add_local(obj).0
        }

        // 28..=30: NewObject / V / A
        28..=30 => {
            dispatch_static_call(uc, slot, 28, x1, x2, x3, get_state, |h, ctx, cls, m, a| {
                h.new_object(ctx, cls, m, a).0
            })
        }

        // 31: GetObjectClass
        31 => {
            let (vm, _, _) = get_state(uc.get_data_mut());
            let cls = vm.resolve_class_name(JObjectRef(x1));
            vm.objects.find_or_create_class(&cls).0
        }

        // 32: IsInstanceOf
        32 => {
            if x1 == 0 {
                JNI_TRUE
            } else {
                let (vm, _, vfs) = get_state(uc.get_data_mut());
                let obj_cls = vm.resolve_class_name(JObjectRef(x1));
                let target_cls = vm.resolve_class_name(JObjectRef(x2));
                if obj_cls == target_cls || target_cls == "java/lang/Object" {
                    JNI_TRUE
                } else if vm.yield_on_jni {
                    let trace_insn = vfs.as_deref().and_then(|v| v.active_trace_insn);
                    vm.pending_yield = Some(PendingJniYield {
                        request: JniYieldRequest::IsInstanceOf {
                            obj: JObjectRef(x1),
                            class_name: target_cls.clone(),
                        },
                        trace_insn,
                        lr,
                        meta: JniYieldMeta::IsInstanceOf {
                            obj_cls,
                            target_cls,
                        },
                    });
                    0
                } else {
                    let from_handler = {
                        let mut ctx = JniContext::new(
                            &mut vm.objects,
                            &vm.package_name,
                            &mut vm.pending_exception,
                            vfs,
                        );
                        vm.handler
                            .is_instance_of(&mut ctx, JObjectRef(x1), &target_cls)
                    };
                    if let Some(ok) = from_handler {
                        if ok {
                            JNI_TRUE
                        } else {
                            JNI_FALSE
                        }
                    } else if vm
                        .dex_index
                        .is_assignable_from(&obj_cls, &target_cls)
                        .unwrap_or(false)
                    {
                        JNI_TRUE
                    } else {
                        JNI_FALSE
                    }
                }
            }
        }

        // 33: GetMethodID / 113: GetStaticMethodID
        33 | 113 => {
            let name = read_guest_cstr(uc, x2, 256);
            let sig = read_guest_cstr(uc, x3, 512);
            let (vm, _, _) = get_state(uc.get_data_mut());
            let cls = vm.resolve_class_name(JObjectRef(x1));
            let kind = if slot == 113 {
                "GetStaticMethodID"
            } else {
                "GetMethodID"
            };
            let mid = vm.intern_method(cls.clone(), name.clone(), sig.clone(), slot == 113);
            vm.breadcrumbs
                .push(format!("[JNI] {kind} {cls}.{name}{sig} -> 0x{mid:x}"));
            if vm.jni_tracer.enabled {
                vm.jni_tracer.record(
                    kind,
                    cls,
                    x1,
                    name,
                    sig,
                    Vec::new(),
                    format!("0x{mid:x}"),
                    mid == 0,
                );
            }
            mid
        }

        // 实例方法三联调用 (34..=63)
        34..=36 => {
            dispatch_instance_call(uc, slot, 34, x1, x2, x3, get_state, |h, ctx, o, m, a| {
                h.call_object_method(ctx, o, m, a).0
            })
        }
        37..=39 => {
            dispatch_instance_call(uc, slot, 37, x1, x2, x3, get_state, |h, ctx, o, m, a| {
                u64::from(h.call_boolean_method(ctx, o, m, a))
            })
        }
        40..=42 => {
            dispatch_instance_call(uc, slot, 40, x1, x2, x3, get_state, |h, ctx, o, m, a| {
                h.call_byte_method(ctx, o, m, a) as i64 as u64
            })
        }
        43..=45 => {
            dispatch_instance_call(uc, slot, 43, x1, x2, x3, get_state, |h, ctx, o, m, a| {
                u64::from(h.call_char_method(ctx, o, m, a))
            })
        }
        46..=48 => {
            dispatch_instance_call(uc, slot, 46, x1, x2, x3, get_state, |h, ctx, o, m, a| {
                h.call_short_method(ctx, o, m, a) as i64 as u64
            })
        }
        49..=51 => {
            dispatch_instance_call(uc, slot, 49, x1, x2, x3, get_state, |h, ctx, o, m, a| {
                h.call_int_method(ctx, o, m, a) as i64 as u64
            })
        }
        52..=54 => {
            dispatch_instance_call(uc, slot, 52, x1, x2, x3, get_state, |h, ctx, o, m, a| {
                h.call_long_method(ctx, o, m, a) as u64
            })
        }
        55..=57 => {
            let bits =
                dispatch_instance_call(uc, slot, 55, x1, x2, x3, get_state, |h, ctx, o, m, a| {
                    u64::from(h.call_float_method(ctx, o, m, a).to_bits())
                });
            if get_state(uc.get_data_mut()).0.pending_yield.is_none() {
                let _ = uc.reg_write(RegisterARM64::S0, bits);
            }
            bits
        }
        58..=60 => {
            let bits =
                dispatch_instance_call(uc, slot, 58, x1, x2, x3, get_state, |h, ctx, o, m, a| {
                    h.call_double_method(ctx, o, m, a).to_bits()
                });
            if get_state(uc.get_data_mut()).0.pending_yield.is_none() {
                let _ = uc.reg_write(RegisterARM64::D0, bits);
            }
            bits
        }
        61..=63 => {
            dispatch_instance_call(uc, slot, 61, x1, x2, x3, get_state, |h, ctx, o, m, a| {
                h.call_void_method(ctx, o, m, a);
                0
            })
        }

        // Nonvirtual 实例方法三联调用 (64..=93): x1=obj, x2=clazz, x3=methodID, x4=varargs
        64..=66 => dispatch_nonvirtual_call(
            uc,
            slot,
            64,
            x1,
            x2,
            x3,
            x4,
            get_state,
            |h, ctx, o, cls, m, a| h.call_nonvirtual_object_method(ctx, o, cls, m, a).0,
        ),
        67..=69 => dispatch_nonvirtual_call(
            uc,
            slot,
            67,
            x1,
            x2,
            x3,
            x4,
            get_state,
            |h, ctx, o, cls, m, a| u64::from(h.call_nonvirtual_boolean_method(ctx, o, cls, m, a)),
        ),
        70..=72 => dispatch_nonvirtual_call(
            uc,
            slot,
            70,
            x1,
            x2,
            x3,
            x4,
            get_state,
            |h, ctx, o, cls, m, a| h.call_nonvirtual_byte_method(ctx, o, cls, m, a) as i64 as u64,
        ),
        73..=75 => dispatch_nonvirtual_call(
            uc,
            slot,
            73,
            x1,
            x2,
            x3,
            x4,
            get_state,
            |h, ctx, o, cls, m, a| u64::from(h.call_nonvirtual_char_method(ctx, o, cls, m, a)),
        ),
        76..=78 => dispatch_nonvirtual_call(
            uc,
            slot,
            76,
            x1,
            x2,
            x3,
            x4,
            get_state,
            |h, ctx, o, cls, m, a| h.call_nonvirtual_short_method(ctx, o, cls, m, a) as i64 as u64,
        ),
        79..=81 => dispatch_nonvirtual_call(
            uc,
            slot,
            79,
            x1,
            x2,
            x3,
            x4,
            get_state,
            |h, ctx, o, cls, m, a| h.call_nonvirtual_int_method(ctx, o, cls, m, a) as i64 as u64,
        ),
        82..=84 => dispatch_nonvirtual_call(
            uc,
            slot,
            82,
            x1,
            x2,
            x3,
            x4,
            get_state,
            |h, ctx, o, cls, m, a| h.call_nonvirtual_long_method(ctx, o, cls, m, a) as u64,
        ),
        85..=87 => {
            let bits = dispatch_nonvirtual_call(
                uc,
                slot,
                85,
                x1,
                x2,
                x3,
                x4,
                get_state,
                |h, ctx, o, cls, m, a| {
                    u64::from(h.call_nonvirtual_float_method(ctx, o, cls, m, a).to_bits())
                },
            );
            if get_state(uc.get_data_mut()).0.pending_yield.is_none() {
                let _ = uc.reg_write(RegisterARM64::S0, bits);
            }
            bits
        }
        88..=90 => {
            let bits = dispatch_nonvirtual_call(
                uc,
                slot,
                88,
                x1,
                x2,
                x3,
                x4,
                get_state,
                |h, ctx, o, cls, m, a| h.call_nonvirtual_double_method(ctx, o, cls, m, a).to_bits(),
            );
            if get_state(uc.get_data_mut()).0.pending_yield.is_none() {
                let _ = uc.reg_write(RegisterARM64::D0, bits);
            }
            bits
        }
        91..=93 => dispatch_nonvirtual_call(
            uc,
            slot,
            91,
            x1,
            x2,
            x3,
            x4,
            get_state,
            |h, ctx, o, cls, m, a| {
                h.call_nonvirtual_void_method(ctx, o, cls, m, a);
                0
            },
        ),

        // 94: GetFieldID / 144: GetStaticFieldID
        94 | 144 => {
            let name = read_guest_cstr(uc, x2, 256);
            let sig = read_guest_cstr(uc, x3, 512);
            let (vm, _, _) = get_state(uc.get_data_mut());
            let cls = vm.resolve_class_name(JObjectRef(x1));
            let kind = if slot == 144 {
                "GetStaticFieldID"
            } else {
                "GetFieldID"
            };
            let fid = vm.intern_field(cls.clone(), name.clone(), sig.clone(), slot == 144);
            vm.breadcrumbs
                .push(format!("[JNI] {kind} {cls}.{name}({sig}) -> 0x{fid:x}"));
            if vm.jni_tracer.enabled {
                vm.jni_tracer.record(
                    kind,
                    cls,
                    x1,
                    name,
                    sig,
                    Vec::new(),
                    format!("0x{fid:x}"),
                    fid == 0,
                );
            }
            fid
        }

        // 实例字段读取 (95..=103)
        95 => {
            let (vm, _, vfs) = get_state(uc.get_data_mut());
            if let Some(field) = vm.fields.get(&x2).cloned() {
                let o = JObjectRef(x1);
                let cached = if !vm.defer_fields_to_handler {
                    if let Some(JObject::Custom { fields, .. }) = vm.objects.get(o) {
                        if let Some(JValue::Object(r)) = fields.get(&field.name).copied() {
                            set_last_jni_hook_id(None);
                            Some(vm.objects.retain_local(r).0)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
                if cached.is_none() && vm.yield_on_jni {
                    let trace_insn = vfs.as_deref().and_then(|v| v.active_trace_insn);
                    let class_name = vm
                        .objects
                        .get(o)
                        .map(|obj| obj.class_name().to_string())
                        .unwrap_or_else(|| field.class_name.clone());
                    vm.pending_yield = Some(PendingJniYield {
                        request: JniYieldRequest::GetField {
                            class_name: class_name.clone(),
                            obj: Some(o),
                            field: field.clone(),
                        },
                        trace_insn,
                        lr,
                        meta: JniYieldMeta::GetInstanceField {
                            slot: 95,
                            obj_raw: x1,
                            class_name,
                            field,
                        },
                    });
                    0
                } else {
                    let out = if let Some(v) = cached {
                        v
                    } else {
                        let mut ctx = JniContext::new(
                            &mut vm.objects,
                            &vm.package_name,
                            &mut vm.pending_exception,
                            vfs,
                        );
                        vm.handler.get_object_field(&mut ctx, o, &field).0
                    };
                    if out == 0 && !vm.defer_fields_to_handler {
                        let key = format!("{}.{}({})", field.class_name, field.name, field.sig);
                        vm.diag.record_missing_jni_field(&key);
                        vm.breadcrumbs
                            .push(format!("[JNI] GetObjectField {key} -> NULL"));
                    }
                    if vm.jni_tracer.enabled {
                        let max_len = vm.jni_tracer.max_str_len;
                        let obj_cls = vm
                            .objects
                            .get(o)
                            .map(|obj| obj.class_name().to_string())
                            .unwrap_or_else(|| field.class_name.clone());
                        let ret_s = format_jobject_summary(&vm.objects, JObjectRef(out), max_len);
                        vm.jni_tracer.record(
                            "GetObjectField",
                            obj_cls,
                            x1,
                            field.name,
                            field.sig,
                            Vec::new(),
                            ret_s,
                            out == 0,
                        );
                    }
                    out
                }
            } else {
                0
            }
        }
        96 => dispatch_instance_field(uc, slot, lr, x1, x2, get_state, |h, ctx, o, f, _| {
            u64::from(h.get_boolean_field(ctx, o, f))
        }),
        97 => dispatch_instance_field(uc, slot, lr, x1, x2, get_state, |h, ctx, o, f, _| {
            h.get_byte_field(ctx, o, f) as i64 as u64
        }),
        98 => dispatch_instance_field(uc, slot, lr, x1, x2, get_state, |h, ctx, o, f, _| {
            u64::from(h.get_char_field(ctx, o, f))
        }),
        99 => dispatch_instance_field(uc, slot, lr, x1, x2, get_state, |h, ctx, o, f, _| {
            h.get_short_field(ctx, o, f) as i64 as u64
        }),
        100 => dispatch_instance_field(uc, slot, lr, x1, x2, get_state, |h, ctx, o, f, _| {
            h.get_int_field(ctx, o, f) as i64 as u64
        }),
        101 => dispatch_instance_field(uc, slot, lr, x1, x2, get_state, |h, ctx, o, f, _| {
            h.get_long_field(ctx, o, f) as u64
        }),
        102 => {
            let bits =
                dispatch_instance_field(uc, slot, lr, x1, x2, get_state, |h, ctx, o, f, _| {
                    u64::from(h.get_float_field(ctx, o, f).to_bits())
                });
            if get_state(uc.get_data_mut()).0.pending_yield.is_none() {
                let _ = uc.reg_write(RegisterARM64::S0, bits);
            }
            bits
        }
        103 => {
            let bits =
                dispatch_instance_field(uc, slot, lr, x1, x2, get_state, |h, ctx, o, f, _| {
                    h.get_double_field(ctx, o, f).to_bits()
                });
            if get_state(uc.get_data_mut()).0.pending_yield.is_none() {
                let _ = uc.reg_write(RegisterARM64::D0, bits);
            }
            bits
        }

        // 实例字段写入 (104..=112)
        104..=112 => {
            let val = match slot {
                104 => JValue::Object(JObjectRef(x3)),
                105 => JValue::Boolean(x3 != 0),
                106 => JValue::Byte(x3 as i8),
                107 => JValue::Char(x3 as u16),
                108 => JValue::Short(x3 as i16),
                109 => JValue::Int(x3 as i32),
                110 => JValue::Long(x3 as i64),
                111 => {
                    let bits = uc.reg_read(RegisterARM64::S0).unwrap_or(0) as u32;
                    JValue::Float(f32::from_bits(bits))
                }
                _ => {
                    let bits = uc.reg_read(RegisterARM64::D0).unwrap_or(0);
                    JValue::Double(f64::from_bits(bits))
                }
            };
            let (vm, _, vfs) = get_state(uc.get_data_mut());
            if let Some(field) = vm.fields.get(&x2).cloned() {
                let obj = JObjectRef(x1);
                if vm.yield_on_jni {
                    let trace_insn = vfs.as_deref().and_then(|v| v.active_trace_insn);
                    let class_name = vm
                        .objects
                        .get(obj)
                        .map(|o| o.class_name().to_string())
                        .unwrap_or_else(|| field.class_name.clone());
                    vm.pending_yield = Some(PendingJniYield {
                        request: JniYieldRequest::SetField {
                            class_name: class_name.clone(),
                            obj: Some(obj),
                            field: field.clone(),
                            value: val,
                        },
                        trace_insn,
                        lr,
                        meta: JniYieldMeta::SetField {
                            is_static: false,
                            target_raw: x1,
                            class_name,
                            field,
                            value: val,
                        },
                    });
                    return;
                }
                if !vm.defer_fields_to_handler {
                    vm.set_instance_field(obj, &field.name, val);
                }
                if vm.jni_tracer.enabled {
                    let max_len = vm.jni_tracer.max_str_len;
                    let obj_cls = vm
                        .objects
                        .get(obj)
                        .map(|o| o.class_name().to_string())
                        .unwrap_or_else(|| field.class_name.clone());
                    let val_s = format_jvalue_summary(&vm.objects, &val, max_len);
                    vm.jni_tracer.record(
                        "SetField",
                        obj_cls,
                        x1,
                        field.name.clone(),
                        field.sig.clone(),
                        vec![val_s],
                        "void",
                        false,
                    );
                }
                let mut ctx = JniContext::new(
                    &mut vm.objects,
                    &vm.package_name,
                    &mut vm.pending_exception,
                    vfs,
                );
                match val {
                    JValue::Object(r) => vm.handler.set_object_field(&mut ctx, obj, &field, r),
                    JValue::Boolean(b) => vm.handler.set_boolean_field(&mut ctx, obj, &field, b),
                    JValue::Byte(v) => vm.handler.set_byte_field(&mut ctx, obj, &field, v),
                    JValue::Char(v) => vm.handler.set_char_field(&mut ctx, obj, &field, v),
                    JValue::Short(v) => vm.handler.set_short_field(&mut ctx, obj, &field, v),
                    JValue::Int(v) => vm.handler.set_int_field(&mut ctx, obj, &field, v),
                    JValue::Long(v) => vm.handler.set_long_field(&mut ctx, obj, &field, v),
                    JValue::Float(v) => vm.handler.set_float_field(&mut ctx, obj, &field, v),
                    JValue::Double(v) => vm.handler.set_double_field(&mut ctx, obj, &field, v),
                    JValue::Void => {}
                }
            }
            0
        }

        // 静态方法三联调用 (114..=143)
        114..=116 => {
            dispatch_static_call(uc, slot, 114, x1, x2, x3, get_state, |h, ctx, cls, m, a| {
                h.call_static_object_method(ctx, cls, m, a).0
            })
        }
        117..=119 => {
            dispatch_static_call(uc, slot, 117, x1, x2, x3, get_state, |h, ctx, cls, m, a| {
                u64::from(h.call_static_boolean_method(ctx, cls, m, a))
            })
        }
        120..=122 => {
            dispatch_static_call(uc, slot, 120, x1, x2, x3, get_state, |h, ctx, cls, m, a| {
                h.call_static_byte_method(ctx, cls, m, a) as i64 as u64
            })
        }
        123..=125 => {
            dispatch_static_call(uc, slot, 123, x1, x2, x3, get_state, |h, ctx, cls, m, a| {
                u64::from(h.call_static_char_method(ctx, cls, m, a))
            })
        }
        126..=128 => {
            dispatch_static_call(uc, slot, 126, x1, x2, x3, get_state, |h, ctx, cls, m, a| {
                h.call_static_short_method(ctx, cls, m, a) as i64 as u64
            })
        }
        129..=131 => {
            dispatch_static_call(uc, slot, 129, x1, x2, x3, get_state, |h, ctx, cls, m, a| {
                h.call_static_int_method(ctx, cls, m, a) as i64 as u64
            })
        }
        132..=134 => {
            dispatch_static_call(uc, slot, 132, x1, x2, x3, get_state, |h, ctx, cls, m, a| {
                h.call_static_long_method(ctx, cls, m, a) as u64
            })
        }
        135..=137 => {
            let bits =
                dispatch_static_call(uc, slot, 135, x1, x2, x3, get_state, |h, ctx, cls, m, a| {
                    u64::from(h.call_static_float_method(ctx, cls, m, a).to_bits())
                });
            if get_state(uc.get_data_mut()).0.pending_yield.is_none() {
                let _ = uc.reg_write(RegisterARM64::S0, bits);
            }
            bits
        }
        138..=140 => {
            let bits =
                dispatch_static_call(uc, slot, 138, x1, x2, x3, get_state, |h, ctx, cls, m, a| {
                    h.call_static_double_method(ctx, cls, m, a).to_bits()
                });
            if get_state(uc.get_data_mut()).0.pending_yield.is_none() {
                let _ = uc.reg_write(RegisterARM64::D0, bits);
            }
            bits
        }
        141..=143 => {
            dispatch_static_call(uc, slot, 141, x1, x2, x3, get_state, |h, ctx, cls, m, a| {
                h.call_static_void_method(ctx, cls, m, a);
                0
            })
        }

        // 静态字段读取 (145..=153)
        // 优先级：用户显式 setStaticField > 专属 handler/JS Hook > DEX static_values > 内置 Build 表 > onUnhandled
        145 => {
            let (vm, _, mut vfs) = get_state(uc.get_data_mut());
            if try_yield_static_get_field(vm, vfs.as_deref(), 145, x1, x2, lr) {
                0
            } else {
                let cls = vm.resolve_class_name(JObjectRef(x1));
                if let Some(field) = vm.fields.get(&x2).cloned() {
                    let mut explicit_handled = false;
                    let out = if vm.defer_fields_to_handler {
                        explicit_handled = true;
                        let mut ctx = JniContext::new(
                            &mut vm.objects,
                            &vm.package_name,
                            &mut vm.pending_exception,
                            vfs.as_deref_mut(),
                        );
                        vm.handler.get_static_object_field(&mut ctx, &cls, &field).0
                    } else if let Some(JValue::Object(r)) =
                        vm.get_static_field(&cls, &field.name).copied()
                    {
                        set_last_jni_hook_id(None);
                        explicit_handled = true;
                        vm.objects.retain_local(r).0
                    } else {
                        set_last_jni_hook_id(None);
                        let ret = {
                            let mut ctx = JniContext::new(
                                &mut vm.objects,
                                &vm.package_name,
                                &mut vm.pending_exception,
                                vfs.as_deref_mut(),
                            );
                            vm.handler.get_static_object_field(&mut ctx, &cls, &field)
                        };
                        if peek_last_jni_hook_id().is_some() || !ret.is_null() {
                            explicit_handled = true;
                            ret.0
                        } else {
                            let from_dex = vm
                                .dex_index
                                .get_static_value(&cls, &field.name)
                                .cloned()
                                .map(|dv| dex_value_to_jobject(&mut vm.objects, &dv, &field.sig))
                                .unwrap_or(JObjectRef::NULL);
                            if !from_dex.is_null() {
                                from_dex.0
                            } else {
                                let from_build = resolve_builtin_build_object_field(
                                    &mut vm.objects,
                                    &vm.device_profile,
                                    &cls,
                                    &field,
                                );
                                if !from_build.is_null() {
                                    from_build.0
                                } else {
                                    let mut ctx = JniContext::new(
                                        &mut vm.objects,
                                        &vm.package_name,
                                        &mut vm.pending_exception,
                                        vfs.as_deref_mut(),
                                    );
                                    match vm.handler.on_unhandled_static_field(
                                        &mut ctx,
                                        "GetStaticObjectField",
                                        &cls,
                                        &field,
                                    ) {
                                        Some(JValue::Object(r)) => r.0,
                                        _ => 0,
                                    }
                                }
                            }
                        }
                    };
                    if out == 0 && !explicit_handled {
                        let key = format!("{cls}.{}({})", field.name, field.sig);
                        vm.diag.record_missing_jni_field(&key);
                        vm.breadcrumbs
                            .push(format!("[JNI] GetStaticObjectField {key} -> NULL"));
                    }
                    if vm.jni_tracer.enabled {
                        let max_len = vm.jni_tracer.max_str_len;
                        let ret_s = format_jobject_summary(&vm.objects, JObjectRef(out), max_len);
                        vm.jni_tracer.record(
                            "GetStaticObjectField",
                            cls,
                            x1,
                            field.name,
                            field.sig,
                            Vec::new(),
                            ret_s,
                            out == 0,
                        );
                    } else {
                        set_last_jni_hook_id(None);
                    }
                    out
                } else {
                    0
                }
            }
        }
        146 => {
            let (vm, _, mut vfs) = get_state(uc.get_data_mut());
            if try_yield_static_get_field(vm, vfs.as_deref(), 146, x1, x2, lr) {
                0
            } else {
                let cls = vm.resolve_class_name(JObjectRef(x1));
                if let Some(field) = vm.fields.get(&x2).cloned() {
                    if vm.defer_fields_to_handler {
                        let mut ctx = JniContext::new(
                            &mut vm.objects,
                            &vm.package_name,
                            &mut vm.pending_exception,
                            vfs.as_deref_mut(),
                        );
                        u64::from(vm.handler.get_static_boolean_field(&mut ctx, &cls, &field))
                    } else if let Some(JValue::Boolean(b)) =
                        vm.get_static_field(&cls, &field.name).copied()
                    {
                        u64::from(b)
                    } else {
                        set_last_jni_hook_id(None);
                        let v = {
                            let mut ctx = JniContext::new(
                                &mut vm.objects,
                                &vm.package_name,
                                &mut vm.pending_exception,
                                vfs.as_deref_mut(),
                            );
                            vm.handler.get_static_boolean_field(&mut ctx, &cls, &field)
                        };
                        if take_last_jni_hook_id().is_some() || v {
                            u64::from(v)
                        } else if let Some(DexValue::Boolean(b)) =
                            vm.dex_index.get_static_value(&cls, &field.name)
                        {
                            u64::from(*b)
                        } else {
                            let mut ctx = JniContext::new(
                                &mut vm.objects,
                                &vm.package_name,
                                &mut vm.pending_exception,
                                vfs.as_deref_mut(),
                            );
                            match vm.handler.on_unhandled_static_field(
                                &mut ctx,
                                "GetStaticBooleanField",
                                &cls,
                                &field,
                            ) {
                                Some(JValue::Boolean(b)) => u64::from(b),
                                _ => 0,
                            }
                        }
                    }
                } else {
                    0
                }
            }
        }
        147 => {
            let (vm, _, mut vfs) = get_state(uc.get_data_mut());
            if try_yield_static_get_field(vm, vfs.as_deref(), 147, x1, x2, lr) {
                0
            } else {
                let cls = vm.resolve_class_name(JObjectRef(x1));
                if let Some(field) = vm.fields.get(&x2).cloned() {
                    if vm.defer_fields_to_handler {
                        let mut ctx = JniContext::new(
                            &mut vm.objects,
                            &vm.package_name,
                            &mut vm.pending_exception,
                            vfs.as_deref_mut(),
                        );
                        vm.handler.get_static_byte_field(&mut ctx, &cls, &field) as i64 as u64
                    } else if let Some(JValue::Byte(v)) =
                        vm.get_static_field(&cls, &field.name).copied()
                    {
                        v as i64 as u64
                    } else {
                        set_last_jni_hook_id(None);
                        let v = {
                            let mut ctx = JniContext::new(
                                &mut vm.objects,
                                &vm.package_name,
                                &mut vm.pending_exception,
                                vfs.as_deref_mut(),
                            );
                            vm.handler.get_static_byte_field(&mut ctx, &cls, &field)
                        };
                        if take_last_jni_hook_id().is_some() || v != 0 {
                            v as i64 as u64
                        } else if let Some(DexValue::Byte(b)) =
                            vm.dex_index.get_static_value(&cls, &field.name)
                        {
                            *b as i64 as u64
                        } else {
                            let mut ctx = JniContext::new(
                                &mut vm.objects,
                                &vm.package_name,
                                &mut vm.pending_exception,
                                vfs.as_deref_mut(),
                            );
                            match vm.handler.on_unhandled_static_field(
                                &mut ctx,
                                "GetStaticByteField",
                                &cls,
                                &field,
                            ) {
                                Some(JValue::Byte(b)) => b as i64 as u64,
                                _ => 0,
                            }
                        }
                    }
                } else {
                    0
                }
            }
        }
        148 => {
            let (vm, _, mut vfs) = get_state(uc.get_data_mut());
            if try_yield_static_get_field(vm, vfs.as_deref(), 148, x1, x2, lr) {
                0
            } else {
                let cls = vm.resolve_class_name(JObjectRef(x1));
                if let Some(field) = vm.fields.get(&x2).cloned() {
                    if vm.defer_fields_to_handler {
                        let mut ctx = JniContext::new(
                            &mut vm.objects,
                            &vm.package_name,
                            &mut vm.pending_exception,
                            vfs.as_deref_mut(),
                        );
                        u64::from(vm.handler.get_static_char_field(&mut ctx, &cls, &field))
                    } else if let Some(JValue::Char(v)) =
                        vm.get_static_field(&cls, &field.name).copied()
                    {
                        u64::from(v)
                    } else {
                        set_last_jni_hook_id(None);
                        let v = {
                            let mut ctx = JniContext::new(
                                &mut vm.objects,
                                &vm.package_name,
                                &mut vm.pending_exception,
                                vfs.as_deref_mut(),
                            );
                            vm.handler.get_static_char_field(&mut ctx, &cls, &field)
                        };
                        if take_last_jni_hook_id().is_some() || v != 0 {
                            u64::from(v)
                        } else if let Some(DexValue::Char(c)) =
                            vm.dex_index.get_static_value(&cls, &field.name)
                        {
                            u64::from(*c)
                        } else {
                            let mut ctx = JniContext::new(
                                &mut vm.objects,
                                &vm.package_name,
                                &mut vm.pending_exception,
                                vfs.as_deref_mut(),
                            );
                            match vm.handler.on_unhandled_static_field(
                                &mut ctx,
                                "GetStaticCharField",
                                &cls,
                                &field,
                            ) {
                                Some(JValue::Char(c)) => u64::from(c),
                                _ => 0,
                            }
                        }
                    }
                } else {
                    0
                }
            }
        }
        149 => {
            let (vm, _, mut vfs) = get_state(uc.get_data_mut());
            if try_yield_static_get_field(vm, vfs.as_deref(), 149, x1, x2, lr) {
                0
            } else {
                let cls = vm.resolve_class_name(JObjectRef(x1));
                if let Some(field) = vm.fields.get(&x2).cloned() {
                    if vm.defer_fields_to_handler {
                        let mut ctx = JniContext::new(
                            &mut vm.objects,
                            &vm.package_name,
                            &mut vm.pending_exception,
                            vfs.as_deref_mut(),
                        );
                        vm.handler.get_static_short_field(&mut ctx, &cls, &field) as i64 as u64
                    } else if let Some(JValue::Short(v)) =
                        vm.get_static_field(&cls, &field.name).copied()
                    {
                        v as i64 as u64
                    } else {
                        set_last_jni_hook_id(None);
                        let v = {
                            let mut ctx = JniContext::new(
                                &mut vm.objects,
                                &vm.package_name,
                                &mut vm.pending_exception,
                                vfs.as_deref_mut(),
                            );
                            vm.handler.get_static_short_field(&mut ctx, &cls, &field)
                        };
                        if take_last_jni_hook_id().is_some() || v != 0 {
                            v as i64 as u64
                        } else if let Some(DexValue::Short(s)) =
                            vm.dex_index.get_static_value(&cls, &field.name)
                        {
                            *s as i64 as u64
                        } else {
                            let mut ctx = JniContext::new(
                                &mut vm.objects,
                                &vm.package_name,
                                &mut vm.pending_exception,
                                vfs.as_deref_mut(),
                            );
                            match vm.handler.on_unhandled_static_field(
                                &mut ctx,
                                "GetStaticShortField",
                                &cls,
                                &field,
                            ) {
                                Some(JValue::Short(s)) => s as i64 as u64,
                                _ => 0,
                            }
                        }
                    }
                } else {
                    0
                }
            }
        }
        150 => {
            let (vm, _, mut vfs) = get_state(uc.get_data_mut());
            if try_yield_static_get_field(vm, vfs.as_deref(), 150, x1, x2, lr) {
                0
            } else {
                let cls = vm.resolve_class_name(JObjectRef(x1));
                if let Some(field) = vm.fields.get(&x2).cloned() {
                    if vm.defer_fields_to_handler {
                        let mut ctx = JniContext::new(
                            &mut vm.objects,
                            &vm.package_name,
                            &mut vm.pending_exception,
                            vfs.as_deref_mut(),
                        );
                        vm.handler.get_static_int_field(&mut ctx, &cls, &field) as i64 as u64
                    } else if let Some(JValue::Int(v)) =
                        vm.get_static_field(&cls, &field.name).copied()
                    {
                        v as i64 as u64
                    } else {
                        set_last_jni_hook_id(None);
                        let val = {
                            let mut ctx = JniContext::new(
                                &mut vm.objects,
                                &vm.package_name,
                                &mut vm.pending_exception,
                                vfs.as_deref_mut(),
                            );
                            vm.handler.get_static_int_field(&mut ctx, &cls, &field)
                        };
                        if take_last_jni_hook_id().is_some() || val != 0 {
                            val as i64 as u64
                        } else if let Some(DexValue::Int(i)) =
                            vm.dex_index.get_static_value(&cls, &field.name)
                        {
                            *i as i64 as u64
                        } else if cls == "android/os/Build$VERSION" && field.name == "SDK_INT" {
                            (vm.device_profile.sdk_int as i32) as i64 as u64
                        } else {
                            let mut ctx = JniContext::new(
                                &mut vm.objects,
                                &vm.package_name,
                                &mut vm.pending_exception,
                                vfs.as_deref_mut(),
                            );
                            match vm.handler.on_unhandled_static_field(
                                &mut ctx,
                                "GetStaticIntField",
                                &cls,
                                &field,
                            ) {
                                Some(JValue::Int(i)) => i as i64 as u64,
                                _ => 0,
                            }
                        }
                    }
                } else {
                    0
                }
            }
        }
        151 => {
            let (vm, _, mut vfs) = get_state(uc.get_data_mut());
            if try_yield_static_get_field(vm, vfs.as_deref(), 151, x1, x2, lr) {
                0
            } else {
                let cls = vm.resolve_class_name(JObjectRef(x1));
                if let Some(field) = vm.fields.get(&x2).cloned() {
                    if vm.defer_fields_to_handler {
                        let mut ctx = JniContext::new(
                            &mut vm.objects,
                            &vm.package_name,
                            &mut vm.pending_exception,
                            vfs.as_deref_mut(),
                        );
                        vm.handler.get_static_long_field(&mut ctx, &cls, &field) as u64
                    } else if let Some(JValue::Long(v)) =
                        vm.get_static_field(&cls, &field.name).copied()
                    {
                        v as u64
                    } else {
                        set_last_jni_hook_id(None);
                        let v = {
                            let mut ctx = JniContext::new(
                                &mut vm.objects,
                                &vm.package_name,
                                &mut vm.pending_exception,
                                vfs.as_deref_mut(),
                            );
                            vm.handler.get_static_long_field(&mut ctx, &cls, &field)
                        };
                        if take_last_jni_hook_id().is_some() || v != 0 {
                            v as u64
                        } else if let Some(DexValue::Long(l)) =
                            vm.dex_index.get_static_value(&cls, &field.name)
                        {
                            *l as u64
                        } else {
                            let mut ctx = JniContext::new(
                                &mut vm.objects,
                                &vm.package_name,
                                &mut vm.pending_exception,
                                vfs.as_deref_mut(),
                            );
                            match vm.handler.on_unhandled_static_field(
                                &mut ctx,
                                "GetStaticLongField",
                                &cls,
                                &field,
                            ) {
                                Some(JValue::Long(l)) => l as u64,
                                _ => 0,
                            }
                        }
                    }
                } else {
                    0
                }
            }
        }
        152 => {
            let bits = {
                let (vm, _, mut vfs) = get_state(uc.get_data_mut());
                if try_yield_static_get_field(vm, vfs.as_deref(), 152, x1, x2, lr) {
                    0
                } else {
                    let cls = vm.resolve_class_name(JObjectRef(x1));
                    if let Some(field) = vm.fields.get(&x2).cloned() {
                        if vm.defer_fields_to_handler {
                            let mut ctx = JniContext::new(
                                &mut vm.objects,
                                &vm.package_name,
                                &mut vm.pending_exception,
                                vfs.as_deref_mut(),
                            );
                            u64::from(
                                vm.handler
                                    .get_static_float_field(&mut ctx, &cls, &field)
                                    .to_bits(),
                            )
                        } else if let Some(JValue::Float(v)) =
                            vm.get_static_field(&cls, &field.name).copied()
                        {
                            u64::from(v.to_bits())
                        } else {
                            set_last_jni_hook_id(None);
                            let v = {
                                let mut ctx = JniContext::new(
                                    &mut vm.objects,
                                    &vm.package_name,
                                    &mut vm.pending_exception,
                                    vfs.as_deref_mut(),
                                );
                                vm.handler.get_static_float_field(&mut ctx, &cls, &field)
                            };
                            if take_last_jni_hook_id().is_some() || v.to_bits() != 0 {
                                u64::from(v.to_bits())
                            } else if let Some(DexValue::Float(f)) =
                                vm.dex_index.get_static_value(&cls, &field.name)
                            {
                                u64::from(f.to_bits())
                            } else {
                                let mut ctx = JniContext::new(
                                    &mut vm.objects,
                                    &vm.package_name,
                                    &mut vm.pending_exception,
                                    vfs.as_deref_mut(),
                                );
                                match vm.handler.on_unhandled_static_field(
                                    &mut ctx,
                                    "GetStaticFloatField",
                                    &cls,
                                    &field,
                                ) {
                                    Some(JValue::Float(f)) => u64::from(f.to_bits()),
                                    _ => 0,
                                }
                            }
                        }
                    } else {
                        0
                    }
                }
            };
            if get_state(uc.get_data_mut()).0.pending_yield.is_none() {
                let _ = uc.reg_write(RegisterARM64::S0, bits);
            }
            bits
        }
        153 => {
            let bits = {
                let (vm, _, mut vfs) = get_state(uc.get_data_mut());
                if try_yield_static_get_field(vm, vfs.as_deref(), 153, x1, x2, lr) {
                    0
                } else {
                    let cls = vm.resolve_class_name(JObjectRef(x1));
                    if let Some(field) = vm.fields.get(&x2).cloned() {
                        if vm.defer_fields_to_handler {
                            let mut ctx = JniContext::new(
                                &mut vm.objects,
                                &vm.package_name,
                                &mut vm.pending_exception,
                                vfs.as_deref_mut(),
                            );
                            vm.handler
                                .get_static_double_field(&mut ctx, &cls, &field)
                                .to_bits()
                        } else if let Some(JValue::Double(v)) =
                            vm.get_static_field(&cls, &field.name).copied()
                        {
                            v.to_bits()
                        } else {
                            set_last_jni_hook_id(None);
                            let v = {
                                let mut ctx = JniContext::new(
                                    &mut vm.objects,
                                    &vm.package_name,
                                    &mut vm.pending_exception,
                                    vfs.as_deref_mut(),
                                );
                                vm.handler.get_static_double_field(&mut ctx, &cls, &field)
                            };
                            if take_last_jni_hook_id().is_some() || v.to_bits() != 0 {
                                v.to_bits()
                            } else if let Some(DexValue::Double(d)) =
                                vm.dex_index.get_static_value(&cls, &field.name)
                            {
                                d.to_bits()
                            } else {
                                let mut ctx = JniContext::new(
                                    &mut vm.objects,
                                    &vm.package_name,
                                    &mut vm.pending_exception,
                                    vfs.as_deref_mut(),
                                );
                                match vm.handler.on_unhandled_static_field(
                                    &mut ctx,
                                    "GetStaticDoubleField",
                                    &cls,
                                    &field,
                                ) {
                                    Some(JValue::Double(d)) => d.to_bits(),
                                    _ => 0,
                                }
                            }
                        }
                    } else {
                        0
                    }
                }
            };
            if get_state(uc.get_data_mut()).0.pending_yield.is_none() {
                let _ = uc.reg_write(RegisterARM64::D0, bits);
            }
            bits
        }

        // 静态字段写入 (154..=162)
        154..=162 => {
            let val = match slot {
                154 => JValue::Object(JObjectRef(x3)),
                155 => JValue::Boolean(x3 != 0),
                156 => JValue::Byte(x3 as i8),
                157 => JValue::Char(x3 as u16),
                158 => JValue::Short(x3 as i16),
                159 => JValue::Int(x3 as i32),
                160 => JValue::Long(x3 as i64),
                161 => {
                    let bits = uc.reg_read(RegisterARM64::S0).unwrap_or(0) as u32;
                    JValue::Float(f32::from_bits(bits))
                }
                _ => {
                    let bits = uc.reg_read(RegisterARM64::D0).unwrap_or(0);
                    JValue::Double(f64::from_bits(bits))
                }
            };
            let (vm, _, vfs) = get_state(uc.get_data_mut());
            let cls = vm.resolve_class_name(JObjectRef(x1));
            if let Some(field) = vm.fields.get(&x2).cloned() {
                if vm.yield_on_jni {
                    let trace_insn = vfs.as_deref().and_then(|v| v.active_trace_insn);
                    vm.pending_yield = Some(PendingJniYield {
                        request: JniYieldRequest::SetField {
                            class_name: cls.clone(),
                            obj: None,
                            field: field.clone(),
                            value: val,
                        },
                        trace_insn,
                        lr,
                        meta: JniYieldMeta::SetField {
                            is_static: true,
                            target_raw: x1,
                            class_name: cls,
                            field,
                            value: val,
                        },
                    });
                    return;
                }
                if !vm.defer_fields_to_handler {
                    vm.set_static_field(&cls, &field.name, val);
                }
                if vm.jni_tracer.enabled {
                    let max_len = vm.jni_tracer.max_str_len;
                    let val_s = format_jvalue_summary(&vm.objects, &val, max_len);
                    vm.jni_tracer.record(
                        "SetStaticField",
                        cls.clone(),
                        x1,
                        field.name.clone(),
                        field.sig.clone(),
                        vec![val_s],
                        "void",
                        false,
                    );
                }
                let mut ctx = JniContext::new(
                    &mut vm.objects,
                    &vm.package_name,
                    &mut vm.pending_exception,
                    vfs,
                );
                match val {
                    JValue::Object(r) => {
                        vm.handler
                            .set_static_object_field(&mut ctx, &cls, &field, r);
                    }
                    JValue::Boolean(b) => {
                        vm.handler
                            .set_static_boolean_field(&mut ctx, &cls, &field, b);
                    }
                    JValue::Byte(v) => {
                        vm.handler.set_static_byte_field(&mut ctx, &cls, &field, v);
                    }
                    JValue::Char(v) => {
                        vm.handler.set_static_char_field(&mut ctx, &cls, &field, v);
                    }
                    JValue::Short(v) => {
                        vm.handler.set_static_short_field(&mut ctx, &cls, &field, v);
                    }
                    JValue::Int(v) => {
                        vm.handler.set_static_int_field(&mut ctx, &cls, &field, v);
                    }
                    JValue::Long(v) => {
                        vm.handler.set_static_long_field(&mut ctx, &cls, &field, v);
                    }
                    JValue::Float(v) => {
                        vm.handler.set_static_float_field(&mut ctx, &cls, &field, v);
                    }
                    JValue::Double(v) => {
                        vm.handler
                            .set_static_double_field(&mut ctx, &cls, &field, v);
                    }
                    JValue::Void => {}
                }
            }
            0
        }

        // 163: NewString (UTF-16)
        163 => {
            let len = (x2 as i32).max(0) as usize;
            let mut raw = vec![0u8; len.saturating_mul(2)];
            if !raw.is_empty() && x1 != 0 {
                let _ = uc.mem_read(x1, &mut raw);
            }
            let units: Vec<u16> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| u16::from_le_bytes(c))
                .collect();
            let s = String::from_utf16_lossy(&units);
            get_state(uc.get_data_mut()).0.objects.add_string(s).0
        }

        // 164: GetStringLength (UTF-16 code units)
        164 => get_state(uc.get_data_mut())
            .0
            .objects
            .get_string(JObjectRef(x1))
            .map(|s| s.encode_utf16().count() as u64)
            .unwrap_or(0),

        // 165: GetStringChars (UTF-16) / 224: GetStringCritical
        165 | 224 => {
            let (raw_bytes, buf_addr) = {
                let (vm, mem, _) = get_state(uc.get_data_mut());
                let Some(s) = vm.objects.get_string(JObjectRef(x1)) else {
                    let _ = uc.reg_write(RegisterARM64::X0, 0);
                    return;
                };
                let mut raw: Vec<u8> = s.encode_utf16().flat_map(|u| u.to_le_bytes()).collect();
                raw.extend_from_slice(&[0, 0]);
                let addr = mem.alloc_heap(raw.len() as u64).unwrap_or(0);
                if addr != 0 {
                    vm.utf_buffers.insert(addr, JObjectRef(x1));
                }
                (raw, addr)
            };
            if buf_addr != 0 {
                let _ = uc.mem_write(buf_addr, &raw_bytes);
                if x2 != 0 {
                    let _ = uc.mem_write(x2, &[1u8]);
                }
            }
            buf_addr
        }

        // 166: ReleaseStringChars / 225: ReleaseStringCritical
        166 | 225 => {
            get_state(uc.get_data_mut()).0.utf_buffers.remove(&x2);
            0
        }

        // 167: NewStringUTF
        167 => {
            let s = read_guest_cstr(uc, x1, 64 * 1024);
            get_state(uc.get_data_mut()).0.objects.add_string(s).0
        }

        // 168: GetStringUTFLength
        168 => get_state(uc.get_data_mut())
            .0
            .objects
            .get_string(JObjectRef(x1))
            .map(|s| s.len() as u64)
            .unwrap_or(0),

        // 169: GetStringUTFChars
        169 => {
            let (bytes, buf_addr) = {
                let (vm, mem, _) = get_state(uc.get_data_mut());
                let Some(s) = vm.objects.get_string(JObjectRef(x1)) else {
                    let _ = uc.reg_write(RegisterARM64::X0, 0);
                    return;
                };
                let mut raw = s.as_bytes().to_vec();
                raw.push(0);
                let addr = mem.alloc_heap(raw.len() as u64).unwrap_or(0);
                if addr != 0 {
                    vm.utf_buffers.insert(addr, JObjectRef(x1));
                }
                (raw, addr)
            };
            if buf_addr != 0 {
                let write_ok = uc.mem_write(buf_addr, &bytes).is_ok();
                if x2 != 0 {
                    let _ = uc.mem_write(x2, &[1u8]);
                }
                let str_len = bytes.len().saturating_sub(1);
                if write_ok && str_len > 0 {
                    let (vm, _, mut vfs) = get_state(uc.get_data_mut());
                    let transfer = BufferTransfer {
                        kind: BufferTransferKind::JniGetStringUtfChars,
                        name: "GetStringUTFChars",
                        object: JObjectRef(x1),
                        address: buf_addr,
                        offset: 0,
                        bytes: &bytes[..str_len],
                        is_write: false,
                        trace_insn: vfs.as_deref().and_then(|v| v.active_trace_insn),
                    };
                    if let Some(v) = vfs.as_deref_mut() {
                        v.notify_buffer_transfer_struct(&transfer);
                    }
                    let mut ctx = JniContext::new(
                        &mut vm.objects,
                        &vm.package_name,
                        &mut vm.pending_exception,
                        vfs,
                    );
                    vm.handler.on_buffer_transfer(&mut ctx, &transfer);
                }
            }
            buf_addr
        }

        // 170: ReleaseStringUTFChars
        170 => {
            let (vm, mem, _) = get_state(uc.get_data_mut());
            if vm.utf_buffers.remove(&x2).is_some() {
                mem.free_heap(x2);
            }
            0
        }

        // 171: GetArrayLength (支持全部 8 种基础数组 + ObjectArray)
        171 => get_state(uc.get_data_mut())
            .0
            .objects
            .get(JObjectRef(x1))
            .and_then(JObject::array_len)
            .unwrap_or(0) as u64,

        // 172: NewObjectArray
        172 => {
            let len = (x1 as i32).max(0) as usize;
            let (vm, _, _) = get_state(uc.get_data_mut());
            let elem_cls = match vm.objects.get(JObjectRef(x2)) {
                Some(JObject::Class { name }) => Some(name.clone()),
                _ => None,
            };
            let arr_ref = vm.objects.add_local(JObject::ObjectArray(vec![JObjectRef(x3); len]));
            if let Some(cls) = elem_cls {
                vm.objects.set_object_array_element_class(arr_ref, cls);
            }
            arr_ref.0
        }

        // 173: GetObjectArrayElement（返回新的局部引用计数，避免 DeleteLocalRef 破坏数组元素）
        173 => {
            let idx = (x2 as i32).max(0) as usize;
            let (vm, _, _) = get_state(uc.get_data_mut());
            let elem = match vm.objects.get(JObjectRef(x1)) {
                Some(JObject::ObjectArray(arr)) => {
                    arr.get(idx).copied().unwrap_or(JObjectRef::NULL)
                }
                _ => JObjectRef::NULL,
            };
            vm.objects.retain_local(elem).0
        }

        // 174: SetObjectArrayElement
        174 => {
            let idx = (x2 as i32).max(0) as usize;
            let (vm, _, vfs) = get_state(uc.get_data_mut());
            let mut modified = false;
            if let Some(JObject::ObjectArray(arr)) = vm.objects.get_mut(JObjectRef(x1)) {
                if let Some(slot_ref) = arr.get_mut(idx) {
                    *slot_ref = JObjectRef(x3);
                    modified = true;
                }
            }
            if modified {
                let mut ctx = JniContext::new(
                    &mut vm.objects,
                    &vm.package_name,
                    &mut vm.pending_exception,
                    vfs,
                );
                vm.handler.on_array_modified(&mut ctx, JObjectRef(x1));
            }
            0
        }

        // 175..=182: NewBooleanArray / Byte / Char / Short / Int / Long / Float / Double
        175..=182 => {
            let len = (x1 as i32).max(0) as usize;
            let obj = match slot {
                175 => JObject::BooleanArray(vec![0u8; len]),
                176 => JObject::ByteArray(vec![0u8; len]),
                177 => JObject::CharArray(vec![0u16; len]),
                178 => JObject::ShortArray(vec![0i16; len]),
                179 => JObject::IntArray(vec![0i32; len]),
                180 => JObject::LongArray(vec![0i64; len]),
                181 => JObject::FloatArray(vec![0.0f32; len]),
                _ => JObject::DoubleArray(vec![0.0f64; len]),
            };
            get_state(uc.get_data_mut()).0.objects.add_local(obj).0
        }

        // 183..=190: Get*ArrayElements / 222: GetPrimitiveArrayCritical
        183..=190 | 222 => {
            let (data, buf_addr) = {
                let (vm, mem, _) = get_state(uc.get_data_mut());
                let Some(copy) = vm
                    .objects
                    .get(JObjectRef(x1))
                    .and_then(JObject::to_primitive_bytes)
                else {
                    let _ = uc.reg_write(RegisterARM64::X0, 0);
                    return;
                };
                let addr = mem.alloc_heap(copy.len().max(1) as u64).unwrap_or(0);
                if addr != 0 {
                    vm.array_buffers.insert(addr, (JObjectRef(x1), copy.len()));
                }
                (copy, addr)
            };
            if buf_addr != 0 {
                let write_ok = if data.is_empty() {
                    true
                } else {
                    uc.mem_write(buf_addr, &data).is_ok()
                };
                if x2 != 0 {
                    let _ = uc.mem_write(x2, &[1u8]);
                }
                if write_ok && !data.is_empty() {
                    let (vm, _, mut vfs) = get_state(uc.get_data_mut());
                    let transfer = BufferTransfer {
                        kind: BufferTransferKind::JniGetArrayElements,
                        name: array_elements_op_name(slot, false),
                        object: JObjectRef(x1),
                        address: buf_addr,
                        offset: 0,
                        bytes: &data,
                        is_write: false,
                        trace_insn: vfs.as_deref().and_then(|v| v.active_trace_insn),
                    };
                    if let Some(v) = vfs.as_deref_mut() {
                        v.notify_buffer_transfer_struct(&transfer);
                    }
                    let mut ctx = JniContext::new(
                        &mut vm.objects,
                        &vm.package_name,
                        &mut vm.pending_exception,
                        vfs,
                    );
                    vm.handler.on_buffer_transfer(&mut ctx, &transfer);
                }
            }
            buf_addr
        }

        // 191..=198: Release*ArrayElements / 223: ReleasePrimitiveArrayCritical
        191..=198 | 223 => {
            let mode = x3 as i32;
            let meta = get_state(uc.get_data_mut()).0.array_buffers.remove(&x2);
            if let Some((arr_ref, byte_len)) = meta {
                let mut written = None;
                let mut modified = false;
                if mode != JNI_ABORT {
                    if byte_len > 0 {
                        let mut updated = vec![0u8; byte_len];
                        if uc.mem_read(x2, &mut updated).is_ok() {
                            if let Some(obj) =
                                get_state(uc.get_data_mut()).0.objects.get_mut(arr_ref)
                            {
                                if obj.write_primitive_bytes(0, &updated) {
                                    modified = true;
                                    written = Some(updated);
                                }
                            }
                        }
                    } else {
                        modified = get_state(uc.get_data_mut())
                            .0
                            .objects
                            .get(arr_ref)
                            .is_some();
                    }
                }
                get_state(uc.get_data_mut()).1.free_heap(x2);
                if modified {
                    let (vm, _, mut vfs) = get_state(uc.get_data_mut());
                    if let Some(ref updated) = written {
                        let transfer = BufferTransfer {
                            kind: BufferTransferKind::JniReleaseArrayElements,
                            name: array_elements_op_name(slot, true),
                            object: arr_ref,
                            address: x2,
                            offset: 0,
                            bytes: updated,
                            is_write: true,
                            trace_insn: vfs.as_deref().and_then(|v| v.active_trace_insn),
                        };
                        if let Some(v) = vfs.as_deref_mut() {
                            v.notify_buffer_transfer_struct(&transfer);
                        }
                        let mut ctx = JniContext::new(
                            &mut vm.objects,
                            &vm.package_name,
                            &mut vm.pending_exception,
                            vfs.as_deref_mut(),
                        );
                        vm.handler.on_buffer_transfer(&mut ctx, &transfer);
                    }
                    let mut ctx = JniContext::new(
                        &mut vm.objects,
                        &vm.package_name,
                        &mut vm.pending_exception,
                        vfs,
                    );
                    vm.handler.on_array_modified(&mut ctx, arr_ref);
                }
            }
            0
        }

        // 199..=206: Get*ArrayRegion (Boolean..Double)
        199..=206 => {
            let start = (x2 as i32).max(0) as usize;
            let len = (x3 as i32).max(0) as usize;
            let slice = get_state(uc.get_data_mut())
                .0
                .objects
                .get(JObjectRef(x1))
                .and_then(|obj| {
                    let elem = obj.primitive_elem_size()?;
                    let raw = obj.to_primitive_bytes()?;
                    let byte_start = start.saturating_mul(elem);
                    let byte_end = byte_start.saturating_add(len.saturating_mul(elem));
                    raw.get(byte_start..byte_end).map(|s| s.to_vec())
                });
            if let Some(data) = slice {
                if x4 != 0 && !data.is_empty() && uc.mem_write(x4, &data).is_ok() {
                    let (vm, _, mut vfs) = get_state(uc.get_data_mut());
                    let transfer = BufferTransfer {
                        kind: BufferTransferKind::JniGetArrayRegion,
                        name: array_region_op_name(slot, false),
                        object: JObjectRef(x1),
                        address: x4,
                        offset: start,
                        bytes: &data,
                        is_write: false,
                        trace_insn: vfs.as_deref().and_then(|v| v.active_trace_insn),
                    };
                    if let Some(v) = vfs.as_deref_mut() {
                        v.notify_buffer_transfer_struct(&transfer);
                    }
                    let mut ctx = JniContext::new(
                        &mut vm.objects,
                        &vm.package_name,
                        &mut vm.pending_exception,
                        vfs,
                    );
                    vm.handler.on_buffer_transfer(&mut ctx, &transfer);
                }
            }
            0
        }

        // 207..=214: Set*ArrayRegion (Boolean..Double)
        207..=214 => {
            let start = (x2 as i32).max(0) as usize;
            let len = (x3 as i32).max(0) as usize;
            let elem = get_state(uc.get_data_mut())
                .0
                .objects
                .get(JObjectRef(x1))
                .and_then(JObject::primitive_elem_size)
                .unwrap_or(0);
            let byte_len = len.saturating_mul(elem);
            if x4 != 0 && byte_len > 0 {
                let mut src = vec![0u8; byte_len];
                if uc.mem_read(x4, &mut src).is_ok() {
                    let (vm, _, mut vfs) = get_state(uc.get_data_mut());
                    let updated = vm
                        .objects
                        .get_mut(JObjectRef(x1))
                        .is_some_and(|obj| obj.write_primitive_bytes(start, &src));
                    if updated {
                        let transfer = BufferTransfer {
                            kind: BufferTransferKind::JniSetArrayRegion,
                            name: array_region_op_name(slot, true),
                            object: JObjectRef(x1),
                            address: x4,
                            offset: start,
                            bytes: &src,
                            is_write: true,
                            trace_insn: vfs.as_deref().and_then(|v| v.active_trace_insn),
                        };
                        if let Some(v) = vfs.as_deref_mut() {
                            v.notify_buffer_transfer_struct(&transfer);
                        }
                        let mut ctx = JniContext::new(
                            &mut vm.objects,
                            &vm.package_name,
                            &mut vm.pending_exception,
                            vfs,
                        );
                        vm.handler.on_buffer_transfer(&mut ctx, &transfer);
                        vm.handler.on_array_modified(&mut ctx, JObjectRef(x1));
                    }
                }
            }
            0
        }

        // 215: RegisterNatives
        215 => {
            let count = (x3 as i32).max(0) as usize;
            let mut entries = Vec::with_capacity(count);
            for i in 0..count {
                let base = x2 + (i as u64) * 24;
                let name = read_guest_cstr(uc, read_guest_u64(uc, base), 256);
                let sig = read_guest_cstr(uc, read_guest_u64(uc, base + 8), 512);
                let fn_ptr = read_guest_u64(uc, base + 16);
                entries.push((name, sig, fn_ptr));
            }
            let (vm, _, _) = get_state(uc.get_data_mut());
            let class_name = vm.resolve_class_name(JObjectRef(x1));
            for (name, sig, fn_ptr) in entries {
                vm.registered_natives.push(RegisteredNative {
                    class_name: class_name.clone(),
                    name,
                    sig,
                    fn_ptr,
                });
            }
            JNI_OK as u64
        }

        // 216: UnregisterNatives
        216 => {
            let (vm, _, _) = get_state(uc.get_data_mut());
            let cls = vm.resolve_class_name(JObjectRef(x1));
            vm.registered_natives.retain(|r| r.class_name != cls);
            JNI_OK as u64
        }

        // 217: MonitorEnter / 218: MonitorExit
        217 | 218 => JNI_OK as u64,

        // 219: GetJavaVM
        219 => {
            let vm_ptr = get_state(uc.get_data_mut()).0.java_vm_ptr();
            if x1 != 0 {
                let _ = uc.mem_write(x1, &vm_ptr.to_le_bytes());
                JNI_OK as u64
            } else {
                JNI_ERR as i64 as u64
            }
        }

        // 220: GetStringRegion (UTF-16)
        220 => {
            let start = (x2 as i32).max(0) as usize;
            let len = (x3 as i32).max(0) as usize;
            let chunk: Option<Vec<u8>> = get_state(uc.get_data_mut())
                .0
                .objects
                .get_string(JObjectRef(x1))
                .map(|s| {
                    let units: Vec<u16> = s.encode_utf16().collect();
                    let end = start.saturating_add(len).min(units.len());
                    if start < units.len() {
                        units[start..end]
                            .iter()
                            .flat_map(|u| u.to_le_bytes())
                            .collect()
                    } else {
                        Vec::new()
                    }
                });
            if let Some(bytes) = chunk {
                if x4 != 0 && !bytes.is_empty() {
                    let _ = uc.mem_write(x4, &bytes);
                }
            }
            0
        }

        // 221: GetStringUTFRegion
        221 => {
            let start = (x2 as i32).max(0) as usize;
            let len = (x3 as i32).max(0) as usize;
            let chunk = get_state(uc.get_data_mut())
                .0
                .objects
                .get_string(JObjectRef(x1))
                .map(|s| {
                    let b = s.as_bytes();
                    let end = start.saturating_add(len).min(b.len());
                    let mut v = if start < b.len() {
                        b[start..end].to_vec()
                    } else {
                        Vec::new()
                    };
                    v.push(0);
                    v
                });
            if let Some(bytes) = chunk {
                if x4 != 0 {
                    let _ = uc.mem_write(x4, &bytes);
                }
            }
            0
        }

        // 228: ExceptionCheck
        228 => {
            if get_state(uc.get_data_mut()).0.pending_exception.is_null() {
                JNI_FALSE
            } else {
                JNI_TRUE
            }
        }

        // 229: NewDirectByteBuffer(env, address, capacity)
        229 => {
            let cap = (x2 as i64).max(0) as usize;
            get_state(uc.get_data_mut())
                .0
                .objects
                .add_local(JObject::DirectBuffer {
                    addr: x1,
                    capacity: cap,
                })
                .0
        }

        // 230: GetDirectBufferAddress
        230 => match get_state(uc.get_data_mut()).0.objects.get(JObjectRef(x1)) {
            Some(JObject::DirectBuffer { addr, .. }) => *addr,
            _ => 0,
        },

        // 231: GetDirectBufferCapacity
        231 => match get_state(uc.get_data_mut()).0.objects.get(JObjectRef(x1)) {
            Some(JObject::DirectBuffer { capacity, .. }) => *capacity as i64 as u64,
            _ => (-1i64) as u64,
        },

        // 232: GetObjectRefType
        232 => get_state(uc.get_data_mut())
            .0
            .objects
            .ref_type(JObjectRef(x1)),

        _ => {
            tracing::warn!(target: "runidbg::jni", "[JNI] 未实现的 JNIEnv 槽位: slot={slot}");
            0
        }
    };

    if get_state(uc.get_data_mut()).0.pending_yield.is_none() {
        let _ = uc.reg_write(RegisterARM64::X0, ret);
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_nonvirtual_call<B, D, F, H>(
    uc: &mut B,
    slot: usize,
    base_slot: usize,
    obj_raw: u64,
    cls_raw: u64,
    mid_raw: u64,
    x4: u64,
    get_state: &mut F,
    invoke: H,
) -> u64
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut JniVm, &mut MemoryManager, Option<&mut VirtualFs>),
    H: FnOnce(
        &mut dyn JniHandler,
        &mut JniContext<'_>,
        JObjectRef,
        &str,
        &MethodDesc,
        &[JValue],
    ) -> u64,
{
    let (method, class_name) = {
        let (vm, _, _) = get_state(uc.get_data_mut());
        let Some(method) = vm.methods.get(&mid_raw).cloned() else {
            return 0;
        };
        let class_name = if cls_raw != 0 {
            vm.resolve_class_name(JObjectRef(cls_raw))
        } else {
            method.class_name.clone()
        };
        (method, class_name)
    };
    let args = read_jni_call_args_at(uc, slot, base_slot, 4, x4, &method.sig);
    let lr = uc.reg_read(RegisterARM64::LR).unwrap_or(0);
    let (vm, _, vfs) = get_state(uc.get_data_mut());
    if vm.yield_on_jni {
        let trace_insn = vfs.as_deref().and_then(|v| v.active_trace_insn);
        let ret_sig = call_ret_sig(base_slot);
        vm.pending_yield = Some(PendingJniYield {
            request: JniYieldRequest::CallMethod {
                class_name: class_name.clone(),
                obj: Some(JObjectRef(obj_raw)),
                nonvirtual: true,
                method: method.clone(),
                args: args.clone(),
                ret_sig,
            },
            trace_insn,
            lr,
            meta: JniYieldMeta::CallMethod {
                base_slot,
                target_raw: obj_raw,
                class_name,
                method,
                args,
                ret_sig,
            },
        });
        return 0;
    }
    let ret = {
        let mut ctx = JniContext::new(
            &mut vm.objects,
            &vm.package_name,
            &mut vm.pending_exception,
            vfs,
        );
        invoke(
            vm.handler.as_mut(),
            &mut ctx,
            JObjectRef(obj_raw),
            &class_name,
            &method,
            &args,
        )
    };
    if vm.jni_tracer.enabled {
        let max_len = vm.jni_tracer.max_str_len;
        let arg_strs: Vec<String> = args
            .iter()
            .map(|a| format_jvalue_summary(&vm.objects, a, max_len))
            .collect();
        let (ret_s, is_null) = format_call_return_summary(&vm.objects, base_slot, ret, max_len);
        vm.jni_tracer.record(
            call_op_name(base_slot),
            class_name,
            obj_raw,
            method.name,
            method.sig,
            arg_strs,
            ret_s,
            is_null,
        );
    }
    ret
}

#[allow(clippy::too_many_arguments)]
fn dispatch_instance_call<B, D, F, H>(
    uc: &mut B,
    slot: usize,
    base_slot: usize,
    obj_raw: u64,
    mid_raw: u64,
    x3: u64,
    get_state: &mut F,
    invoke: H,
) -> u64
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut JniVm, &mut MemoryManager, Option<&mut VirtualFs>),
    H: FnOnce(&mut dyn JniHandler, &mut JniContext<'_>, JObjectRef, &MethodDesc, &[JValue]) -> u64,
{
    let Some(method) = get_state(uc.get_data_mut())
        .0
        .methods
        .get(&mid_raw)
        .cloned()
    else {
        return 0;
    };
    let args = read_jni_call_args(uc, slot, base_slot, x3, &method.sig);
    let lr = uc.reg_read(RegisterARM64::LR).unwrap_or(0);
    let (vm, _, vfs) = get_state(uc.get_data_mut());
    if vm.yield_on_jni {
        let trace_insn = vfs.as_deref().and_then(|v| v.active_trace_insn);
        let obj_cls = vm
            .objects
            .get(JObjectRef(obj_raw))
            .map(|o| o.class_name().to_string())
            .unwrap_or_else(|| method.class_name.clone());
        let ret_sig = call_ret_sig(base_slot);
        vm.pending_yield = Some(PendingJniYield {
            request: JniYieldRequest::CallMethod {
                class_name: obj_cls.clone(),
                obj: Some(JObjectRef(obj_raw)),
                nonvirtual: false,
                method: method.clone(),
                args: args.clone(),
                ret_sig,
            },
            trace_insn,
            lr,
            meta: JniYieldMeta::CallMethod {
                base_slot,
                target_raw: obj_raw,
                class_name: obj_cls,
                method,
                args,
                ret_sig,
            },
        });
        return 0;
    }
    let ret = {
        let mut ctx = JniContext::new(
            &mut vm.objects,
            &vm.package_name,
            &mut vm.pending_exception,
            vfs,
        );
        invoke(
            vm.handler.as_mut(),
            &mut ctx,
            JObjectRef(obj_raw),
            &method,
            &args,
        )
    };
    if vm.jni_tracer.enabled {
        let max_len = vm.jni_tracer.max_str_len;
        let obj_cls = vm
            .objects
            .get(JObjectRef(obj_raw))
            .map(|o| o.class_name().to_string())
            .unwrap_or_else(|| method.class_name.clone());
        let arg_strs: Vec<String> = args
            .iter()
            .map(|a| format_jvalue_summary(&vm.objects, a, max_len))
            .collect();
        let (ret_s, is_null) = format_call_return_summary(&vm.objects, base_slot, ret, max_len);
        vm.jni_tracer.record(
            call_op_name(base_slot),
            obj_cls,
            obj_raw,
            method.name,
            method.sig,
            arg_strs,
            ret_s,
            is_null,
        );
    }
    ret
}

#[allow(clippy::too_many_arguments)]
fn dispatch_static_call<B, D, F, H>(
    uc: &mut B,
    slot: usize,
    base_slot: usize,
    cls_raw: u64,
    mid_raw: u64,
    x3: u64,
    get_state: &mut F,
    invoke: H,
) -> u64
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut JniVm, &mut MemoryManager, Option<&mut VirtualFs>),
    H: FnOnce(&mut dyn JniHandler, &mut JniContext<'_>, &str, &MethodDesc, &[JValue]) -> u64,
{
    let (class_name, method) = {
        let (vm, _, _) = get_state(uc.get_data_mut());
        (
            vm.resolve_class_name(JObjectRef(cls_raw)),
            vm.methods.get(&mid_raw).cloned(),
        )
    };
    let Some(method) = method else {
        return 0;
    };
    let args = read_jni_call_args(uc, slot, base_slot, x3, &method.sig);
    let lr = uc.reg_read(RegisterARM64::LR).unwrap_or(0);
    let (vm, _, vfs) = get_state(uc.get_data_mut());
    if vm.yield_on_jni {
        let trace_insn = vfs.as_deref().and_then(|v| v.active_trace_insn);
        let (request, meta) = if base_slot == 28 {
            (
                JniYieldRequest::NewObject {
                    class_name: class_name.clone(),
                    method: method.clone(),
                    args: args.clone(),
                },
                JniYieldMeta::NewObject {
                    cls_raw,
                    class_name,
                    method,
                    args,
                },
            )
        } else {
            let ret_sig = call_ret_sig(base_slot);
            (
                JniYieldRequest::CallMethod {
                    class_name: class_name.clone(),
                    obj: None,
                    nonvirtual: false,
                    method: method.clone(),
                    args: args.clone(),
                    ret_sig,
                },
                JniYieldMeta::CallMethod {
                    base_slot,
                    target_raw: cls_raw,
                    class_name,
                    method,
                    args,
                    ret_sig,
                },
            )
        };
        vm.pending_yield = Some(PendingJniYield {
            request,
            trace_insn,
            lr,
            meta,
        });
        return 0;
    }
    let ret = {
        let mut ctx = JniContext::new(
            &mut vm.objects,
            &vm.package_name,
            &mut vm.pending_exception,
            vfs,
        );
        invoke(vm.handler.as_mut(), &mut ctx, &class_name, &method, &args)
    };
    if vm.jni_tracer.enabled {
        let max_len = vm.jni_tracer.max_str_len;
        let arg_strs: Vec<String> = args
            .iter()
            .map(|a| format_jvalue_summary(&vm.objects, a, max_len))
            .collect();
        let (ret_s, is_null) = format_call_return_summary(&vm.objects, base_slot, ret, max_len);
        vm.jni_tracer.record(
            call_op_name(base_slot),
            class_name,
            cls_raw,
            method.name,
            method.sig,
            arg_strs,
            ret_s,
            is_null,
        );
    }
    ret
}

fn dispatch_instance_field<B, D, F, H>(
    uc: &mut B,
    slot: usize,
    lr: u64,
    obj_raw: u64,
    fid_raw: u64,
    get_state: &mut F,
    invoke: H,
) -> u64
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut JniVm, &mut MemoryManager, Option<&mut VirtualFs>),
    H: FnOnce(&mut dyn JniHandler, &mut JniContext<'_>, JObjectRef, &FieldDesc, bool) -> u64,
{
    let (vm, _, vfs) = get_state(uc.get_data_mut());
    let Some(field) = vm.fields.get(&fid_raw).cloned() else {
        return 0;
    };
    let defer = vm.defer_fields_to_handler;
    let obj = JObjectRef(obj_raw);
    if !defer {
        if let Some(v) = try_read_cached_instance_field(vm, obj, &field, slot) {
            return v;
        }
    }
    if vm.yield_on_jni {
        let trace_insn = vfs.as_deref().and_then(|v| v.active_trace_insn);
        let class_name = vm
            .objects
            .get(obj)
            .map(|o| o.class_name().to_string())
            .unwrap_or_else(|| field.class_name.clone());
        vm.pending_yield = Some(PendingJniYield {
            request: JniYieldRequest::GetField {
                class_name: class_name.clone(),
                obj: Some(obj),
                field: field.clone(),
            },
            trace_insn,
            lr,
            meta: JniYieldMeta::GetInstanceField {
                slot,
                obj_raw,
                class_name,
                field,
            },
        });
        return 0;
    }
    let mut ctx = JniContext::new(
        &mut vm.objects,
        &vm.package_name,
        &mut vm.pending_exception,
        vfs,
    );
    invoke(vm.handler.as_mut(), &mut ctx, obj, &field, defer)
}

/// 将 `DeviceProfile` 自动映射到 `android/os/Build` 与 `android/os/Build$VERSION` 静态字段
fn resolve_builtin_build_object_field(
    objects: &mut ObjectTable,
    dp: &DeviceProfile,
    cls: &str,
    field: &FieldDesc,
) -> JObjectRef {
    match (cls, field.name.as_str()) {
        ("android/os/Build", "BRAND") => objects.add_string(&dp.brand),
        ("android/os/Build", "MANUFACTURER") => objects.add_string(&dp.manufacturer),
        ("android/os/Build", "MODEL") => objects.add_string(&dp.model),
        ("android/os/Build", "DEVICE") => objects.add_string(&dp.device),
        ("android/os/Build", "PRODUCT") => objects.add_string(&dp.product),
        ("android/os/Build", "BOARD") => objects.add_string(&dp.board),
        ("android/os/Build", "HARDWARE") => objects.add_string(&dp.hardware),
        ("android/os/Build", "FINGERPRINT") => objects.add_string(&dp.fingerprint),
        ("android/os/Build", "ID") => objects.add_string(&dp.build_id),
        ("android/os/Build", "DISPLAY") => objects.add_string(&dp.build_display),
        ("android/os/Build", "SERIAL") => objects.add_string(&dp.serial_no),
        ("android/os/Build", "CPU_ABI") => objects.add_string(&dp.abi),
        ("android/os/Build", "TYPE") => objects.add_string("user"),
        ("android/os/Build", "TAGS") => objects.add_string("release-keys"),
        ("android/os/Build", "SUPPORTED_ABIS") | ("android/os/Build", "SUPPORTED_64_BIT_ABIS") => {
            let refs: Vec<JObjectRef> = dp
                .abi_list
                .split(',')
                .filter(|s| !s.is_empty())
                .map(|s| objects.add_string(s.trim()))
                .collect();
            objects.add_local(JObject::ObjectArray(refs))
        }
        ("android/os/Build$VERSION", "RELEASE") => objects.add_string(&dp.android_release),
        ("android/os/Build$VERSION", "INCREMENTAL") => objects.add_string(&dp.incremental),
        ("android/os/Build$VERSION", "SECURITY_PATCH") => objects.add_string(&dp.security_patch),
        ("android/os/Build$VERSION", "CODENAME") => objects.add_string("REL"),
        // Java 基础包装类原始类型 Class 常量（JNA 等库在 JNI_OnLoad 阶段高频读取）
        ("java/lang/Void", "TYPE") => objects.find_or_create_class("void"),
        ("java/lang/Boolean", "TYPE") => objects.find_or_create_class("boolean"),
        ("java/lang/Byte", "TYPE") => objects.find_or_create_class("byte"),
        ("java/lang/Character", "TYPE") => objects.find_or_create_class("char"),
        ("java/lang/Short", "TYPE") => objects.find_or_create_class("short"),
        ("java/lang/Integer", "TYPE") => objects.find_or_create_class("int"),
        ("java/lang/Long", "TYPE") => objects.find_or_create_class("long"),
        ("java/lang/Float", "TYPE") => objects.find_or_create_class("float"),
        ("java/lang/Double", "TYPE") => objects.find_or_create_class("double"),
        ("java/lang/Boolean", "TRUE") => {
            let mut fields = HashMap::new();
            fields.insert("value".to_string(), JValue::Boolean(true));
            objects.add_local(JObject::Custom {
                class_name: "java/lang/Boolean".to_string(),
                fields,
            })
        }
        ("java/lang/Boolean", "FALSE") => {
            let mut fields = HashMap::new();
            fields.insert("value".to_string(), JValue::Boolean(false));
            objects.add_local(JObject::Custom {
                class_name: "java/lang/Boolean".to_string(),
                fields,
            })
        }
        // Kotlin 标准库单例常量
        ("kotlin/collections/EmptyList", "INSTANCE") => objects.add_local(JObject::List {
            class_name: "kotlin/collections/EmptyList".to_string(),
            items: Vec::new(),
        }),
        ("kotlin/collections/EmptySet", "INSTANCE") => objects.add_local(JObject::List {
            class_name: "kotlin/collections/EmptySet".to_string(),
            items: Vec::new(),
        }),
        ("kotlin/collections/EmptyMap", "INSTANCE") => objects.add_local(JObject::Map {
            class_name: "kotlin/collections/EmptyMap".to_string(),
            entries: Vec::new(),
        }),
        ("kotlin/Unit", "INSTANCE") => objects.add_local(JObject::Custom {
            class_name: "kotlin/Unit".to_string(),
            fields: HashMap::new(),
        }),
        _ => JObjectRef::NULL,
    }
}

/// 将 DEX `static_values` 中的对象/数组常量转换为 JNI `JObjectRef`
fn dex_value_to_jobject(objects: &mut ObjectTable, val: &DexValue, field_sig: &str) -> JObjectRef {
    match val {
        DexValue::String(s) => {
            if field_sig == "[C" {
                objects.add_char_array(s.encode_utf16().collect::<Vec<u16>>())
            } else {
                objects.add_string(s.clone())
            }
        }
        DexValue::Type(cls) => objects.find_or_create_class(cls),
        DexValue::Array(elems) => match field_sig {
            "[C" => {
                let chars: Vec<u16> = elems
                    .iter()
                    .map(|e| match e {
                        DexValue::Char(c) => *c,
                        DexValue::Int(i) => *i as u16,
                        DexValue::Byte(b) => *b as u8 as u16,
                        _ => 0,
                    })
                    .collect();
                objects.add_char_array(chars)
            }
            "[B" => {
                let bytes: Vec<u8> = elems
                    .iter()
                    .map(|e| match e {
                        DexValue::Byte(b) => *b as u8,
                        DexValue::Int(i) => *i as u8,
                        _ => 0,
                    })
                    .collect();
                objects.add_byte_array(bytes)
            }
            "[I" => {
                let ints: Vec<i32> = elems
                    .iter()
                    .map(|e| match e {
                        DexValue::Int(i) => *i,
                        DexValue::Short(s) => i32::from(*s),
                        DexValue::Byte(b) => i32::from(*b),
                        _ => 0,
                    })
                    .collect();
                objects.add_int_array(ints)
            }
            "[J" => {
                let longs: Vec<i64> = elems
                    .iter()
                    .map(|e| match e {
                        DexValue::Long(l) => *l,
                        DexValue::Int(i) => i64::from(*i),
                        _ => 0,
                    })
                    .collect();
                objects.add_long_array(longs)
            }
            "[Z" => {
                let bools: Vec<u8> = elems
                    .iter()
                    .map(|e| u8::from(matches!(e, DexValue::Boolean(true))))
                    .collect();
                objects.add_local(JObject::BooleanArray(bools))
            }
            "[S" => {
                let shorts: Vec<i16> = elems
                    .iter()
                    .map(|e| match e {
                        DexValue::Short(s) => *s,
                        DexValue::Int(i) => *i as i16,
                        _ => 0,
                    })
                    .collect();
                objects.add_local(JObject::ShortArray(shorts))
            }
            "[F" => {
                let floats: Vec<f32> = elems
                    .iter()
                    .map(|e| match e {
                        DexValue::Float(f) => *f,
                        _ => 0.0,
                    })
                    .collect();
                objects.add_local(JObject::FloatArray(floats))
            }
            "[D" => {
                let doubles: Vec<f64> = elems
                    .iter()
                    .map(|e| match e {
                        DexValue::Double(d) => *d,
                        _ => 0.0,
                    })
                    .collect();
                objects.add_local(JObject::DoubleArray(doubles))
            }
            _ => {
                let elem_sig = field_sig.strip_prefix('[').unwrap_or("");
                let refs: Vec<JObjectRef> = elems
                    .iter()
                    .map(|e| dex_value_to_jobject(objects, e, elem_sig))
                    .collect();
                objects.add_local(JObject::ObjectArray(refs))
            }
        },
        _ => JObjectRef::NULL,
    }
}

fn call_ret_sig(base_slot: usize) -> char {
    match base_slot {
        34 | 64 | 114 => 'L',
        37 | 67 | 117 => 'Z',
        40 | 70 | 120 => 'B',
        43 | 73 | 123 => 'C',
        46 | 76 | 126 => 'S',
        49 | 79 | 129 => 'I',
        52 | 82 | 132 => 'J',
        55 | 85 | 135 => 'F',
        58 | 88 | 138 => 'D',
        _ => 'V',
    }
}

fn try_read_cached_instance_field(
    vm: &JniVm,
    obj: JObjectRef,
    field: &FieldDesc,
    slot: usize,
) -> Option<u64> {
    let JObject::Custom { fields, .. } = vm.objects.get(obj)? else {
        return None;
    };
    let val = fields.get(&field.name).copied()?;
    match (slot, val) {
        (96, JValue::Boolean(b)) => Some(u64::from(b)),
        (97, JValue::Byte(v)) => Some(v as i64 as u64),
        (98, JValue::Char(v)) => Some(u64::from(v)),
        (99, JValue::Short(v)) => Some(v as i64 as u64),
        (100, JValue::Int(v)) => Some(v as i64 as u64),
        (101, JValue::Long(v)) => Some(v as u64),
        (102, JValue::Float(v)) => Some(u64::from(v.to_bits())),
        (103, JValue::Double(v)) => Some(v.to_bits()),
        _ => None,
    }
}

fn jvalue_matches_field_slot(val: &JValue, slot: usize) -> bool {
    matches!(
        (slot, val),
        (145, JValue::Object(_))
            | (146, JValue::Boolean(_))
            | (147, JValue::Byte(_))
            | (148, JValue::Char(_))
            | (149, JValue::Short(_))
            | (150, JValue::Int(_))
            | (151, JValue::Long(_))
            | (152, JValue::Float(_))
            | (153, JValue::Double(_))
    )
}

fn try_yield_static_get_field(
    vm: &mut JniVm,
    vfs: Option<&VirtualFs>,
    slot: usize,
    cls_raw: u64,
    fid_raw: u64,
    lr: u64,
) -> bool {
    if !vm.yield_on_jni {
        return false;
    }
    let Some(field) = vm.fields.get(&fid_raw).cloned() else {
        return false;
    };
    let cls = vm.resolve_class_name(JObjectRef(cls_raw));
    if !vm.defer_fields_to_handler {
        if let Some(cached) = vm.get_static_field(&cls, &field.name).copied() {
            if jvalue_matches_field_slot(&cached, slot) {
                return false;
            }
        }
    }
    let trace_insn = vfs.and_then(|v| v.active_trace_insn);
    vm.pending_yield = Some(PendingJniYield {
        request: JniYieldRequest::GetField {
            class_name: cls.clone(),
            obj: None,
            field: field.clone(),
        },
        trace_insn,
        lr,
        meta: JniYieldMeta::GetStaticField {
            slot,
            cls_raw,
            class_name: cls,
            field,
        },
    });
    true
}

fn jvalue_to_ret_u64(val: JValue, ret_sig: char) -> u64 {
    match ret_sig {
        'L' => match val {
            JValue::Object(r) => r.0,
            _ => 0,
        },
        'Z' => u64::from(match val {
            JValue::Boolean(b) => b,
            JValue::Int(i) => i != 0,
            _ => false,
        }),
        'B' => match val {
            JValue::Byte(b) => b as i64 as u64,
            JValue::Int(i) => (i as i8) as i64 as u64,
            _ => 0,
        },
        'C' => u64::from(match val {
            JValue::Char(c) => c,
            JValue::Int(i) => i as u16,
            _ => 0,
        }),
        'S' => match val {
            JValue::Short(s) => s as i64 as u64,
            JValue::Int(i) => (i as i16) as i64 as u64,
            _ => 0,
        },
        'I' => match val {
            JValue::Int(i) => i as i64 as u64,
            JValue::Long(l) => (l as i32) as i64 as u64,
            _ => 0,
        },
        'J' => match val {
            JValue::Long(l) => l as u64,
            JValue::Int(i) => i as i64 as u64,
            _ => 0,
        },
        'F' => u64::from(match val {
            JValue::Float(f) => f.to_bits(),
            JValue::Double(d) => (d as f32).to_bits(),
            _ => 0,
        }),
        'D' => match val {
            JValue::Double(d) => d.to_bits(),
            JValue::Float(f) => f64::from(f).to_bits(),
            _ => 0,
        },
        _ => 0,
    }
}

fn field_slot_ret_sig(slot: usize) -> char {
    match slot {
        95 | 145 => 'L',
        96 | 146 => 'Z',
        97 | 147 => 'B',
        98 | 148 => 'C',
        99 | 149 => 'S',
        100 | 150 => 'I',
        101 | 151 => 'J',
        102 | 152 => 'F',
        103 | 153 => 'D',
        _ => 'V',
    }
}

fn dex_static_value_to_u64(
    vm: &mut JniVm,
    class_name: &str,
    field: &FieldDesc,
    slot: usize,
) -> Option<u64> {
    let dv = vm
        .dex_index
        .get_static_value(class_name, &field.name)?
        .clone();
    match (slot, dv) {
        (145, dv) => {
            let r = dex_value_to_jobject(&mut vm.objects, &dv, &field.sig);
            (!r.is_null()).then_some(r.0)
        }
        (146, DexValue::Boolean(b)) => Some(u64::from(b)),
        (147, DexValue::Byte(b)) => Some(b as i64 as u64),
        (148, DexValue::Char(c)) => Some(u64::from(c)),
        (149, DexValue::Short(s)) => Some(s as i64 as u64),
        (150, DexValue::Int(i)) => Some(i as i64 as u64),
        (151, DexValue::Long(l)) => Some(l as u64),
        (152, DexValue::Float(f)) => Some(u64::from(f.to_bits())),
        (153, DexValue::Double(d)) => Some(d.to_bits()),
        _ => None,
    }
}

pub(crate) fn apply_jni_yield_reply<B, D, F>(
    uc: &mut B,
    meta: &JniYieldMeta,
    reply: JniYieldReply,
    get_state: &mut F,
) -> EmuResult<()>
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut JniVm, &mut MemoryManager, Option<&mut VirtualFs>),
{
    let vm = get_state(uc.get_data_mut()).0;
    let exc_thrown = match reply {
        JniYieldReply::Exception(exc) => {
            if !exc.is_null() {
                vm.throw_exception(exc);
            }
            true
        }
        JniYieldReply::Value(_) => false,
    };

    let (x0, fp_reg) = match meta {
        JniYieldMeta::FindClass { name } => {
            let out = match reply {
                JniYieldReply::Value(JValue::Object(r)) => r.0,
                _ => 0,
            };
            if vm.jni_tracer.enabled {
                let max_len = vm.jni_tracer.max_str_len;
                let ret_s = format_jobject_summary(&vm.objects, JObjectRef(out), max_len);
                vm.jni_tracer.record(
                    "FindClass",
                    name.clone(),
                    out,
                    "",
                    "",
                    vec![format!("{name:?}")],
                    ret_s,
                    out == 0,
                );
            }
            (out, None)
        }
        JniYieldMeta::GetSuperclass { class_name } => {
            let out = match reply {
                JniYieldReply::Exception(_) => 0,
                JniYieldReply::Value(JValue::Object(r)) => r.0,
                JniYieldReply::Value(JValue::Void) => {
                    if let Some(super_cls) =
                        vm.dex_index.get_superclass(class_name).map(str::to_string)
                    {
                        vm.objects.find_or_create_class(&super_cls).0
                    } else {
                        vm.objects.find_or_create_class("java/lang/Object").0
                    }
                }
                JniYieldReply::Value(_) => 0,
            };
            (out, None)
        }
        JniYieldMeta::IsInstanceOf {
            obj_cls,
            target_cls,
        } => {
            let ok = match reply {
                JniYieldReply::Exception(_) => false,
                JniYieldReply::Value(JValue::Boolean(b)) => b,
                JniYieldReply::Value(JValue::Int(i)) => i != 0,
                JniYieldReply::Value(JValue::Void) => vm
                    .dex_index
                    .is_assignable_from(obj_cls, target_cls)
                    .unwrap_or(false),
                JniYieldReply::Value(_) => false,
            };
            (if ok { JNI_TRUE } else { JNI_FALSE }, None)
        }
        JniYieldMeta::IsAssignableFrom { sub, sup } => {
            let ok = match reply {
                JniYieldReply::Exception(_) => false,
                JniYieldReply::Value(JValue::Boolean(b)) => b,
                JniYieldReply::Value(JValue::Int(i)) => i != 0,
                JniYieldReply::Value(JValue::Void) => {
                    vm.dex_index.is_assignable_from(sub, sup).unwrap_or(false)
                }
                JniYieldReply::Value(_) => false,
            };
            (if ok { JNI_TRUE } else { JNI_FALSE }, None)
        }
        JniYieldMeta::NewObject {
            cls_raw,
            class_name,
            method,
            args,
        } => {
            let out = match reply {
                JniYieldReply::Value(JValue::Object(r)) => r.0,
                _ => 0,
            };
            if vm.jni_tracer.enabled {
                let max_len = vm.jni_tracer.max_str_len;
                let arg_strs: Vec<String> = args
                    .iter()
                    .map(|a| format_jvalue_summary(&vm.objects, a, max_len))
                    .collect();
                let (ret_s, is_null) = format_call_return_summary(&vm.objects, 28, out, max_len);
                vm.jni_tracer.record(
                    call_op_name(28),
                    class_name.clone(),
                    *cls_raw,
                    method.name.clone(),
                    method.sig.clone(),
                    arg_strs,
                    ret_s,
                    is_null,
                );
            }
            (out, None)
        }
        JniYieldMeta::CallMethod {
            base_slot,
            target_raw,
            class_name,
            method,
            args,
            ret_sig,
        } => {
            let out = match reply {
                JniYieldReply::Exception(_) => 0,
                JniYieldReply::Value(v) => jvalue_to_ret_u64(v, *ret_sig),
            };
            if vm.jni_tracer.enabled {
                let max_len = vm.jni_tracer.max_str_len;
                let arg_strs: Vec<String> = args
                    .iter()
                    .map(|a| format_jvalue_summary(&vm.objects, a, max_len))
                    .collect();
                let (ret_s, is_null) =
                    format_call_return_summary(&vm.objects, *base_slot, out, max_len);
                vm.jni_tracer.record(
                    call_op_name(*base_slot),
                    class_name.clone(),
                    *target_raw,
                    method.name.clone(),
                    method.sig.clone(),
                    arg_strs,
                    ret_s,
                    is_null,
                );
            }
            let fp = match ret_sig {
                'F' => Some(RegisterARM64::S0),
                'D' => Some(RegisterARM64::D0),
                _ => None,
            };
            (out, fp)
        }
        JniYieldMeta::GetInstanceField {
            slot,
            obj_raw,
            class_name,
            field,
        } => {
            let ret_sig = field_slot_ret_sig(*slot);
            let out = match reply {
                JniYieldReply::Exception(_) => 0,
                JniYieldReply::Value(v) => jvalue_to_ret_u64(v, ret_sig),
            };
            if *slot == 95 {
                if out == 0 && !exc_thrown && !vm.defer_fields_to_handler {
                    let key = format!("{}.{}({})", field.class_name, field.name, field.sig);
                    vm.diag.record_missing_jni_field(&key);
                    vm.breadcrumbs
                        .push(format!("[JNI] GetObjectField {key} -> NULL"));
                }
                if vm.jni_tracer.enabled {
                    let max_len = vm.jni_tracer.max_str_len;
                    let ret_s = format_jobject_summary(&vm.objects, JObjectRef(out), max_len);
                    vm.jni_tracer.record(
                        "GetObjectField",
                        class_name.clone(),
                        *obj_raw,
                        field.name.clone(),
                        field.sig.clone(),
                        Vec::new(),
                        ret_s,
                        out == 0,
                    );
                }
            }
            let fp = match slot {
                102 => Some(RegisterARM64::S0),
                103 => Some(RegisterARM64::D0),
                _ => None,
            };
            (out, fp)
        }
        JniYieldMeta::GetStaticField {
            slot,
            cls_raw,
            class_name,
            field,
        } => {
            let ret_sig = field_slot_ret_sig(*slot);
            let mut explicit_handled = vm.defer_fields_to_handler || exc_thrown;
            let out = match reply {
                JniYieldReply::Exception(_) => 0,
                JniYieldReply::Value(v) => {
                    let raw = jvalue_to_ret_u64(v, ret_sig);
                    if vm.defer_fields_to_handler {
                        raw
                    } else if !matches!(v, JValue::Void) && raw != 0 {
                        explicit_handled = true;
                        raw
                    } else if let Some(dex_u64) =
                        dex_static_value_to_u64(vm, class_name, field, *slot)
                    {
                        dex_u64
                    } else if *slot == 145 {
                        let from_build = resolve_builtin_build_object_field(
                            &mut vm.objects,
                            &vm.device_profile,
                            class_name,
                            field,
                        );
                        from_build.0
                    } else if *slot == 150
                        && class_name == "android/os/Build$VERSION"
                        && field.name == "SDK_INT"
                    {
                        (vm.device_profile.sdk_int as i32) as i64 as u64
                    } else {
                        0
                    }
                }
            };
            if *slot == 145 {
                if out == 0 && !explicit_handled {
                    let key = format!("{class_name}.{}({})", field.name, field.sig);
                    vm.diag.record_missing_jni_field(&key);
                    vm.breadcrumbs
                        .push(format!("[JNI] GetStaticObjectField {key} -> NULL"));
                }
                if vm.jni_tracer.enabled {
                    let max_len = vm.jni_tracer.max_str_len;
                    let ret_s = format_jobject_summary(&vm.objects, JObjectRef(out), max_len);
                    vm.jni_tracer.record(
                        "GetStaticObjectField",
                        class_name.clone(),
                        *cls_raw,
                        field.name.clone(),
                        field.sig.clone(),
                        Vec::new(),
                        ret_s,
                        out == 0,
                    );
                }
            }
            let fp = match slot {
                152 => Some(RegisterARM64::S0),
                153 => Some(RegisterARM64::D0),
                _ => None,
            };
            (out, fp)
        }
        JniYieldMeta::SetField {
            is_static,
            target_raw,
            class_name,
            field,
            value,
        } => {
            if !exc_thrown && !vm.defer_fields_to_handler {
                if *is_static {
                    vm.set_static_field(class_name, &field.name, *value);
                } else {
                    vm.set_instance_field(JObjectRef(*target_raw), &field.name, *value);
                }
            }
            if vm.jni_tracer.enabled {
                let max_len = vm.jni_tracer.max_str_len;
                let val_s = format_jvalue_summary(&vm.objects, value, max_len);
                let op = if *is_static {
                    "SetStaticField"
                } else {
                    "SetField"
                };
                vm.jni_tracer.record(
                    op,
                    class_name.clone(),
                    *target_raw,
                    field.name.clone(),
                    field.sig.clone(),
                    vec![val_s],
                    "void",
                    false,
                );
            }
            (0, None)
        }
    };

    if let Some(fp) = fp_reg {
        uc.reg_write(fp, x0)?;
    }
    uc.reg_write(RegisterARM64::X0, x0)?;
    Ok(())
}
