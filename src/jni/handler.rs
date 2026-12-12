use std::cell::Cell;
use std::collections::HashMap;

use crate::jni::types::{FieldDesc, JObject, JObjectRef, JValue, MethodDesc, ObjectTable};
use crate::os::vfs::{BufferTransfer, VirtualFs};

const DEFAULT_JNI_CLOCK_NS: u64 = 1_700_000_000_000_000_000;
const DEFAULT_JNI_UPTIME_NS: u64 = 125_000_000_000;

thread_local! {
    /// 供内置 JNI 时钟方法（`System.nanoTime` / `System.currentTimeMillis` / `SystemClock.*` / `Date`）读取当前仿真器纳秒时钟
    /// 元组语义：`(mono_ns, realtime_ns, uptime_ns)`
    static JNI_CLOCK_SNAPSHOT: Cell<(u64, u64, u64)> = const {
        Cell::new((DEFAULT_JNI_CLOCK_NS, DEFAULT_JNI_CLOCK_NS, DEFAULT_JNI_UPTIME_NS))
    };
}

/// 在单次 JNI 槽位分发期间绑定当前仿真器的 `(mono_ns, realtime_ns, uptime_ns)` 快照（RAII 退出自动恢复，零别名风险）
pub(crate) fn with_jni_clock_snapshot<R>(
    mono_ns: u64,
    realtime_ns: u64,
    uptime_ns: u64,
    f: impl FnOnce() -> R,
) -> R {
    struct ResetGuard((u64, u64, u64));
    impl Drop for ResetGuard {
        fn drop(&mut self) {
            JNI_CLOCK_SNAPSHOT.with(|c| c.set(self.0));
        }
    }
    let prev = JNI_CLOCK_SNAPSHOT.with(|c| {
        let old = c.get();
        c.set((mono_ns, realtime_ns, uptime_ns));
        old
    });
    let _guard = ResetGuard(prev);
    f()
}

fn jni_clock_mono_ns() -> u64 {
    JNI_CLOCK_SNAPSHOT.with(|c| c.get().0)
}

fn jni_clock_realtime_ns() -> u64 {
    JNI_CLOCK_SNAPSHOT.with(|c| c.get().1)
}

fn jni_clock_uptime_ns() -> u64 {
    JNI_CLOCK_SNAPSHOT.with(|c| c.get().2)
}

/// 传递给 `JniHandler` 的上下文，提供对象表、基础环境信息、VFS 访问与挂起异常投递
pub struct JniContext<'a> {
    pub objects: &'a mut ObjectTable,
    pub package_name: &'a str,
    pub vfs: Option<&'a mut VirtualFs>,
    pending_exception: &'a mut JObjectRef,
}

impl<'a> JniContext<'a> {
    pub fn new(
        objects: &'a mut ObjectTable,
        package_name: &'a str,
        pending_exception: &'a mut JObjectRef,
        vfs: Option<&'a mut VirtualFs>,
    ) -> Self {
        Self {
            objects,
            package_name,
            vfs,
            pending_exception,
        }
    }

    pub fn throw_exception(&mut self, exc: JObjectRef) -> bool {
        if exc.is_null() {
            self.clear_exception();
            return true;
        }
        let pinned = self.objects.new_global(exc);
        if pinned.is_null() {
            return false;
        }
        let old = *self.pending_exception;
        if !old.is_null() {
            self.objects.delete_global(old);
        }
        *self.pending_exception = pinned;
        true
    }

    pub fn pending_exception(&self) -> JObjectRef {
        *self.pending_exception
    }

    pub fn clear_exception(&mut self) {
        let old = *self.pending_exception;
        *self.pending_exception = JObjectRef::NULL;
        if !old.is_null() {
            self.objects.delete_global(old);
        }
    }
}

/// 纯 Rust JNI 业务回调接口（对标 unidbg 的 `AbstractJni`）
///
/// 使用方只需实现关心的业务类方法（如签名校验、设备指纹、加密密钥获取），
/// 未覆盖的通用 Android/JDK 方法将自动回落到内置默认实现。
pub trait JniHandler {
    fn find_class(&mut self, ctx: &mut JniContext<'_>, name: &str) -> JObjectRef {
        ctx.objects.find_or_create_class(name)
    }

    fn call_object_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> JObjectRef {
        default_call_object_method(ctx, obj, method, args)
    }

    fn call_static_object_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> JObjectRef {
        if let Some(r) = default_call_static_object_method(ctx, class_name, method, args) {
            return r;
        }
        tracing::warn!(target: "runidbg::jni",
            "[JNI] 未处理的 CallStaticObjectMethod: {}.{}{}",
            class_name, method.name, method.sig
        );
        JObjectRef::NULL
    }

    fn call_int_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i32 {
        default_call_int_method(ctx, obj, method, args)
    }

    fn call_long_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i64 {
        default_call_long_method(ctx, obj, method, args)
    }

    fn call_boolean_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> bool {
        default_call_boolean_method(ctx, obj, method, args)
    }

    fn call_void_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) {
        default_call_void_method(ctx, obj, method, args);
    }

    fn get_object_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> JObjectRef {
        default_get_object_field(ctx, obj, field)
    }

    fn get_static_object_field(
        &mut self,
        _ctx: &mut JniContext<'_>,
        _class_name: &str,
        _field: &FieldDesc,
    ) -> JObjectRef {
        JObjectRef::NULL
    }

    fn new_object(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> JObjectRef {
        default_new_object(ctx, class_name, method, args)
    }

    fn call_static_boolean_method(
        &mut self,
        _ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        _args: &[JValue],
    ) -> bool {
        tracing::warn!(target: "runidbg::jni",
            "[JNI] 未处理的 CallStaticBooleanMethod: {}.{}{}",
            class_name, method.name, method.sig
        );
        false
    }

    fn call_static_int_method(
        &mut self,
        _ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        _args: &[JValue],
    ) -> i32 {
        tracing::warn!(target: "runidbg::jni",
            "[JNI] 未处理的 CallStaticIntMethod: {}.{}{}",
            class_name, method.name, method.sig
        );
        0
    }

    fn call_static_long_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i64 {
        default_call_static_long_method(ctx, class_name, method, args)
    }

    fn call_static_void_method(
        &mut self,
        _ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        _args: &[JValue],
    ) {
        tracing::warn!(target: "runidbg::jni",
            "[JNI] 未处理的 CallStaticVoidMethod: {}.{}{}",
            class_name, method.name, method.sig
        );
    }

    fn get_boolean_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> bool {
        match ctx.objects.get(obj) {
            Some(JObject::Custom { fields, .. }) => match fields.get(&field.name) {
                Some(JValue::Boolean(b)) => *b,
                _ => false,
            },
            _ => false,
        }
    }

    fn get_int_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> i32 {
        match ctx.objects.get(obj) {
            Some(JObject::Custom { fields, .. }) => match fields.get(&field.name) {
                Some(JValue::Int(v)) => *v,
                _ => 0,
            },
            Some(JObject::PackageInfo { version_code, .. }) if field.name == "versionCode" => {
                *version_code
            }
            _ => 0,
        }
    }

    fn get_long_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> i64 {
        match ctx.objects.get(obj) {
            Some(JObject::Custom { fields, .. }) => match fields.get(&field.name) {
                Some(JValue::Long(v)) => *v,
                _ => 0,
            },
            _ => 0,
        }
    }

    fn get_static_boolean_field(
        &mut self,
        _ctx: &mut JniContext<'_>,
        _class_name: &str,
        _field: &FieldDesc,
    ) -> bool {
        false
    }

    fn get_static_int_field(
        &mut self,
        _ctx: &mut JniContext<'_>,
        _class_name: &str,
        _field: &FieldDesc,
    ) -> i32 {
        0
    }

    fn get_static_long_field(
        &mut self,
        _ctx: &mut JniContext<'_>,
        _class_name: &str,
        _field: &FieldDesc,
    ) -> i64 {
        0
    }

    fn call_byte_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        _args: &[JValue],
    ) -> i8 {
        if method.name == "byteValue" {
            if let Some(JObject::Custom { fields, .. }) = ctx.objects.get(obj) {
                if let Some(JValue::Byte(v)) = fields.get("value") {
                    return *v;
                }
            }
        }
        0
    }

    fn call_char_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> u16 {
        default_call_char_method(ctx, obj, method, args)
    }

    fn call_short_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        _args: &[JValue],
    ) -> i16 {
        if method.name == "shortValue" {
            if let Some(JObject::Custom { fields, .. }) = ctx.objects.get(obj) {
                if let Some(JValue::Short(v)) = fields.get("value") {
                    return *v;
                }
            }
        }
        0
    }

    fn call_float_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        _args: &[JValue],
    ) -> f32 {
        if method.name == "floatValue" {
            if let Some(JObject::Custom { fields, .. }) = ctx.objects.get(obj) {
                if let Some(JValue::Float(v)) = fields.get("value") {
                    return *v;
                }
            }
        }
        0.0
    }

    fn call_double_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        _args: &[JValue],
    ) -> f64 {
        if method.name == "doubleValue" {
            if let Some(JObject::Custom { fields, .. }) = ctx.objects.get(obj) {
                if let Some(JValue::Double(v)) = fields.get("value") {
                    return *v;
                }
            }
        }
        0.0
    }

    fn call_static_byte_method(
        &mut self,
        _ctx: &mut JniContext<'_>,
        _class_name: &str,
        _method: &MethodDesc,
        _args: &[JValue],
    ) -> i8 {
        0
    }

    fn call_static_char_method(
        &mut self,
        _ctx: &mut JniContext<'_>,
        _class_name: &str,
        _method: &MethodDesc,
        _args: &[JValue],
    ) -> u16 {
        0
    }

    fn call_static_short_method(
        &mut self,
        _ctx: &mut JniContext<'_>,
        _class_name: &str,
        _method: &MethodDesc,
        _args: &[JValue],
    ) -> i16 {
        0
    }

    fn call_static_float_method(
        &mut self,
        _ctx: &mut JniContext<'_>,
        _class_name: &str,
        _method: &MethodDesc,
        _args: &[JValue],
    ) -> f32 {
        0.0
    }

    fn call_static_double_method(
        &mut self,
        _ctx: &mut JniContext<'_>,
        _class_name: &str,
        _method: &MethodDesc,
        _args: &[JValue],
    ) -> f64 {
        0.0
    }

    fn get_byte_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> i8 {
        match ctx.objects.get(obj) {
            Some(JObject::Custom { fields, .. }) => match fields.get(&field.name) {
                Some(JValue::Byte(v)) => *v,
                _ => 0,
            },
            _ => 0,
        }
    }

    fn get_char_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> u16 {
        match ctx.objects.get(obj) {
            Some(JObject::Custom { fields, .. }) => match fields.get(&field.name) {
                Some(JValue::Char(v)) => *v,
                _ => 0,
            },
            _ => 0,
        }
    }

    fn get_short_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> i16 {
        match ctx.objects.get(obj) {
            Some(JObject::Custom { fields, .. }) => match fields.get(&field.name) {
                Some(JValue::Short(v)) => *v,
                _ => 0,
            },
            _ => 0,
        }
    }

    fn get_float_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> f32 {
        match ctx.objects.get(obj) {
            Some(JObject::Custom { fields, .. }) => match fields.get(&field.name) {
                Some(JValue::Float(v)) => *v,
                _ => 0.0,
            },
            _ => 0.0,
        }
    }

    fn get_double_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> f64 {
        match ctx.objects.get(obj) {
            Some(JObject::Custom { fields, .. }) => match fields.get(&field.name) {
                Some(JValue::Double(v)) => *v,
                _ => 0.0,
            },
            _ => 0.0,
        }
    }

    fn set_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: JValue,
    ) {
        if let Some(JObject::Custom { fields, .. }) = ctx.objects.get_mut(obj) {
            fields.insert(field.name.clone(), value);
        }
    }

    fn get_static_byte_field(
        &mut self,
        _ctx: &mut JniContext<'_>,
        _class_name: &str,
        _field: &FieldDesc,
    ) -> i8 {
        0
    }

    fn get_static_char_field(
        &mut self,
        _ctx: &mut JniContext<'_>,
        _class_name: &str,
        _field: &FieldDesc,
    ) -> u16 {
        0
    }

    fn get_static_short_field(
        &mut self,
        _ctx: &mut JniContext<'_>,
        _class_name: &str,
        _field: &FieldDesc,
    ) -> i16 {
        0
    }

    fn get_static_float_field(
        &mut self,
        _ctx: &mut JniContext<'_>,
        _class_name: &str,
        _field: &FieldDesc,
    ) -> f32 {
        0.0
    }

    fn get_static_double_field(
        &mut self,
        _ctx: &mut JniContext<'_>,
        _class_name: &str,
        _field: &FieldDesc,
    ) -> f64 {
        0.0
    }

    fn set_static_field(
        &mut self,
        _ctx: &mut JniContext<'_>,
        _class_name: &str,
        _field: &FieldDesc,
        _value: JValue,
    ) {
    }

    fn set_object_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: JObjectRef,
    ) {
        self.set_field(ctx, obj, field, JValue::Object(value));
    }

    fn set_boolean_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: bool,
    ) {
        self.set_field(ctx, obj, field, JValue::Boolean(value));
    }

    fn set_byte_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: i8,
    ) {
        self.set_field(ctx, obj, field, JValue::Byte(value));
    }

    fn set_char_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: u16,
    ) {
        self.set_field(ctx, obj, field, JValue::Char(value));
    }

    fn set_short_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: i16,
    ) {
        self.set_field(ctx, obj, field, JValue::Short(value));
    }

    fn set_int_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: i32,
    ) {
        self.set_field(ctx, obj, field, JValue::Int(value));
    }

    fn set_long_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: i64,
    ) {
        self.set_field(ctx, obj, field, JValue::Long(value));
    }

    fn set_float_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: f32,
    ) {
        self.set_field(ctx, obj, field, JValue::Float(value));
    }

    fn set_double_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: f64,
    ) {
        self.set_field(ctx, obj, field, JValue::Double(value));
    }

    fn set_static_object_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: JObjectRef,
    ) {
        self.set_static_field(ctx, class_name, field, JValue::Object(value));
    }

    fn set_static_boolean_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: bool,
    ) {
        self.set_static_field(ctx, class_name, field, JValue::Boolean(value));
    }

    fn set_static_byte_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: i8,
    ) {
        self.set_static_field(ctx, class_name, field, JValue::Byte(value));
    }

    fn set_static_char_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: u16,
    ) {
        self.set_static_field(ctx, class_name, field, JValue::Char(value));
    }

    fn set_static_short_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: i16,
    ) {
        self.set_static_field(ctx, class_name, field, JValue::Short(value));
    }

    fn set_static_int_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: i32,
    ) {
        self.set_static_field(ctx, class_name, field, JValue::Int(value));
    }

    fn set_static_long_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: i64,
    ) {
        self.set_static_field(ctx, class_name, field, JValue::Long(value));
    }

    fn set_static_float_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: f32,
    ) {
        self.set_static_field(ctx, class_name, field, JValue::Float(value));
    }

    fn set_static_double_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: f64,
    ) {
        self.set_static_field(ctx, class_name, field, JValue::Double(value));
    }

    fn call_nonvirtual_object_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        _class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> JObjectRef {
        self.call_object_method(ctx, obj, method, args)
    }

    fn call_nonvirtual_boolean_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        _class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> bool {
        self.call_boolean_method(ctx, obj, method, args)
    }

    fn call_nonvirtual_byte_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        _class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i8 {
        self.call_byte_method(ctx, obj, method, args)
    }

    fn call_nonvirtual_char_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        _class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> u16 {
        self.call_char_method(ctx, obj, method, args)
    }

    fn call_nonvirtual_short_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        _class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i16 {
        self.call_short_method(ctx, obj, method, args)
    }

    fn call_nonvirtual_int_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        _class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i32 {
        self.call_int_method(ctx, obj, method, args)
    }

    fn call_nonvirtual_long_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        _class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i64 {
        self.call_long_method(ctx, obj, method, args)
    }

    fn call_nonvirtual_float_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        _class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> f32 {
        self.call_float_method(ctx, obj, method, args)
    }

    fn call_nonvirtual_double_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        _class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> f64 {
        self.call_double_method(ctx, obj, method, args)
    }

    fn call_nonvirtual_void_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        _class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) {
        self.call_void_method(ctx, obj, method, args);
    }

    fn is_instance_of(
        &mut self,
        _ctx: &mut JniContext<'_>,
        _obj: JObjectRef,
        _class_name: &str,
    ) -> Option<bool> {
        None
    }

    fn is_assignable_from(
        &mut self,
        _ctx: &mut JniContext<'_>,
        _sub: &str,
        _sup: &str,
    ) -> Option<bool> {
        None
    }

    fn get_superclass(
        &mut self,
        _ctx: &mut JniContext<'_>,
        _class_name: &str,
    ) -> Option<JObjectRef> {
        None
    }

    fn on_array_modified(&mut self, _ctx: &mut JniContext<'_>, _arr: JObjectRef) {}

    fn on_buffer_transfer(&mut self, _ctx: &mut JniContext<'_>, _transfer: &BufferTransfer<'_>) {}

    /// 静态字段读取在 `setStaticField` / 专属 Hook / DEX `static_values` / 内置 `Build.*` 均未命中后的兜底回调。
    ///
    /// 返回 `Some(val)` 表示外部处理器（如 JS `onUnhandled`）提供了兜底值；返回 `None` 表示未处理。
    fn on_unhandled_static_field(
        &mut self,
        _ctx: &mut JniContext<'_>,
        kind: &str,
        class_name: &str,
        field: &FieldDesc,
    ) -> Option<JValue> {
        tracing::warn!(target: "runidbg::jni",
            "[JNI] 未处理的 {kind}: {class_name}.{} ({})",
            field.name, field.sig
        );
        None
    }
}

/// 开箱即用的默认 `JniHandler`（仅包含内置 Android/JDK 通用模型）
#[derive(Debug, Default)]
pub struct DefaultJniHandler;

impl JniHandler for DefaultJniHandler {}

/// 内部工具：将任意 `JValue` 格式化为 Java `String.valueOf` / `StringBuilder.append` 字符串
fn jvalue_to_java_string(ctx: &JniContext<'_>, val: &JValue) -> String {
    match *val {
        JValue::Void => String::new(),
        JValue::Boolean(b) => b.to_string(),
        JValue::Byte(v) => v.to_string(),
        JValue::Char(c) => char::from_u32(u32::from(c))
            .unwrap_or('\u{FFFD}')
            .to_string(),
        JValue::Short(v) => v.to_string(),
        JValue::Int(v) => v.to_string(),
        JValue::Long(v) => v.to_string(),
        JValue::Float(v) => v.to_string(),
        JValue::Double(v) => v.to_string(),
        JValue::Object(r) => {
            if r.is_null() {
                return "null".to_string();
            }
            match ctx.objects.get(r) {
                Some(JObject::String(s)) => s.clone(),
                Some(JObject::StringBuilder { units, .. }) => String::from_utf16_lossy(units),
                Some(JObject::CharArray(c)) => String::from_utf16_lossy(c),
                Some(JObject::Custom { class_name, .. }) if is_string_builder_class(class_name) => {
                    String::new()
                }
                Some(JObject::Custom { class_name, fields }) => match fields.get("value") {
                    Some(v) => jvalue_to_java_string(ctx, v),
                    None => format!("{class_name}@{:x}", r.0),
                },
                Some(o) => format!("{}@{:x}", o.class_name(), r.0),
                None => "null".to_string(),
            }
        }
    }
}

/// 内部工具：将任意 `JValue` 转为 Java UTF-16 码元序列（无损保留未配对代理项）
fn jvalue_to_utf16_units(ctx: &JniContext<'_>, val: &JValue) -> Vec<u16> {
    match *val {
        JValue::Char(c) => vec![c],
        JValue::Object(r) if !r.is_null() => match ctx.objects.get(r) {
            Some(JObject::StringBuilder { units, .. }) => units.clone(),
            Some(JObject::CharArray(c)) => c.clone(),
            Some(JObject::Custom { class_name, .. }) if is_string_builder_class(class_name) => {
                Vec::new()
            }
            _ => jvalue_to_java_string(ctx, val).encode_utf16().collect(),
        },
        _ => jvalue_to_java_string(ctx, val).encode_utf16().collect(),
    }
}

/// 内部工具：比较两个 `JObjectRef` 是否逻辑相等（`String` 按内容比较，其余按句柄比较）
fn jobject_keys_equal(objects: &crate::jni::ObjectTable, a: JObjectRef, b: JObjectRef) -> bool {
    if a == b {
        return true;
    }
    match (objects.get_string(a), objects.get_string(b)) {
        (Some(sa), Some(sb)) => sa == sb,
        _ => false,
    }
}

/// 内部工具：推进 `java/util/Random` 的 48-bit LCG 种子
fn random_next_bits(ctx: &mut JniContext<'_>, obj: JObjectRef, bits: u32) -> u32 {
    if let Some(JObject::Custom { fields, .. }) = ctx.objects.get_mut(obj) {
        let seed = match fields.get("seed") {
            Some(JValue::Long(s)) => *s as u64,
            _ => 0x5DEE_CE66D_u64,
        };
        let next = (seed.wrapping_mul(0x5DEE_CE66D).wrapping_add(0xB)) & ((1u64 << 48) - 1);
        fields.insert("seed".to_string(), JValue::Long(next as i64));
        (next >> (48 - bits)) as u32
    } else {
        0
    }
}

/// 纯 Rust Base64 编码（支持 `android.util.Base64` 标志位：`NO_PADDING=1`, `NO_WRAP=2`, `URL_SAFE=8`）
fn android_base64_encode(input: &[u8], flags: i32) -> String {
    const STD: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const URL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let alphabet = if (flags & 8) != 0 { URL } else { STD };
    let no_padding = (flags & 1) != 0;
    let no_wrap = (flags & 2) != 0;

    let mut out = String::with_capacity(input.len().div_ceil(3) * 4 + 4);
    let mut i = 0;
    while i < input.len() {
        let b0 = input[i] as u32;
        let b1 = if i + 1 < input.len() {
            input[i + 1] as u32
        } else {
            0
        };
        let b2 = if i + 2 < input.len() {
            input[i + 2] as u32
        } else {
            0
        };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(alphabet[((triple >> 18) & 0x3F) as usize] as char);
        out.push(alphabet[((triple >> 12) & 0x3F) as usize] as char);
        if i + 1 < input.len() {
            out.push(alphabet[((triple >> 6) & 0x3F) as usize] as char);
        } else if !no_padding {
            out.push('=');
        }
        if i + 2 < input.len() {
            out.push(alphabet[(triple & 0x3F) as usize] as char);
        } else if !no_padding {
            out.push('=');
        }
        i += 3;
    }
    if !no_wrap && !out.is_empty() {
        out.push('\n');
    }
    out
}

/// 纯 Rust Base64 解码（同时兼容标准与 URL_SAFE 字符表）
fn android_base64_decode(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for &b in input {
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' => break,
            _ => continue,
        };
        buf = (buf << 6) | u32::from(val);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8);
        }
    }
    out
}

fn is_string_builder_class(cls: &str) -> bool {
    matches!(cls, "java/lang/StringBuilder" | "java/lang/StringBuffer")
}

/// 若对象当前为 `Custom { class_name: "java/lang/StringBuilder" | "java/lang/StringBuffer" }`，原地提升为 `JObject::StringBuilder`（保留原类名）
fn promote_string_builder_if_custom(ctx: &mut JniContext<'_>, obj: JObjectRef) {
    let promoted_cls = match ctx.objects.get(obj) {
        Some(JObject::Custom { class_name, .. }) if is_string_builder_class(class_name) => {
            Some(class_name.clone())
        }
        _ => None,
    };
    if let Some(class_name) = promoted_cls {
        if let Some(slot) = ctx.objects.get_mut(obj) {
            *slot = JObject::StringBuilder {
                class_name,
                units: Vec::new(),
            };
        }
    }
}

/// 格式化 `StringBuilder.append` / `insert` 传入的参数为 UTF-16 码元（仅匹配参数列表，兼容 `[CII` 与 `CharSequence, start, end` 切片重载）
fn format_sb_slice_units(ctx: &JniContext<'_>, sig: &str, args: &[JValue]) -> Vec<u16> {
    if args.is_empty() {
        return Vec::new();
    }
    let params = sig.split(')').next().unwrap_or(sig);
    if params.ends_with("[CII") && args.len() >= 3 {
        let chars = args[0]
            .as_object()
            .and_then(|r| ctx.objects.get_chars(r))
            .map(|c| c.to_vec())
            .unwrap_or_default();
        let offset_raw = args[1].as_int().unwrap_or(-1);
        let len_raw = args[2].as_int().unwrap_or(-1);
        if offset_raw < 0 || len_raw <= 0 {
            return Vec::new();
        }
        let offset = offset_raw as usize;
        let len = len_raw as usize;
        let end = offset.saturating_add(len).min(chars.len());
        return if offset <= end {
            chars[offset..end].to_vec()
        } else {
            Vec::new()
        };
    }
    if params.ends_with("Ljava/lang/CharSequence;II") && args.len() >= 3 {
        let units = jvalue_to_utf16_units(ctx, &args[0]);
        let start_raw = args[1].as_int().unwrap_or(-1);
        let end_raw = args[2].as_int().unwrap_or(-1);
        if start_raw < 0 || end_raw < start_raw {
            return Vec::new();
        }
        let start = start_raw as usize;
        let end = (end_raw as usize).min(units.len());
        return if start <= end {
            units[start..end].to_vec()
        } else {
            Vec::new()
        };
    }
    jvalue_to_utf16_units(ctx, &args[0])
}

/// 内置高频 `CallObjectMethod` 默认分发
pub fn default_call_object_method(
    ctx: &mut JniContext<'_>,
    obj: JObjectRef,
    method: &MethodDesc,
    args: &[JValue],
) -> JObjectRef {
    promote_string_builder_if_custom(ctx, obj);
    let target = ctx.objects.get(obj).cloned();
    match (target, method.name.as_str()) {
        (Some(JObject::String(s)), "getBytes") => ctx.objects.add_byte_array(s.into_bytes()),
        (Some(JObject::String(s)), "toCharArray") => ctx
            .objects
            .add_char_array(s.encode_utf16().collect::<Vec<u16>>()),
        (Some(JObject::String(s)), "substring") => {
            let units: Vec<u16> = s.encode_utf16().collect();
            let start = args.first().and_then(|v| v.as_int()).unwrap_or(0).max(0) as usize;
            let end = args
                .get(1)
                .and_then(|v| v.as_int())
                .map(|e| e.max(0) as usize)
                .unwrap_or(units.len())
                .min(units.len());
            let sub = if start <= end {
                String::from_utf16_lossy(&units[start..end])
            } else {
                String::new()
            };
            ctx.objects.add_string(sub)
        }
        (Some(JObject::String(s)), "trim") => ctx.objects.add_string(s.trim().to_string()),
        (Some(JObject::String(s)), "toLowerCase") => ctx.objects.add_string(s.to_lowercase()),
        (Some(JObject::String(s)), "toUpperCase") => ctx.objects.add_string(s.to_uppercase()),
        (Some(JObject::String(mut s)), "concat") => {
            if let Some(other) = args
                .first()
                .and_then(|v| v.as_object())
                .and_then(|r| ctx.objects.get_string(r))
            {
                s.push_str(other);
            }
            ctx.objects.add_string(s)
        }
        (Some(JObject::String(_)), "toString") => ctx.objects.retain_local(obj),
        (Some(JObject::StringBuilder { .. }), "append") => {
            let add_units = format_sb_slice_units(ctx, &method.sig, args);
            if let Some(JObject::StringBuilder { units, .. }) = ctx.objects.get_mut(obj) {
                units.extend_from_slice(&add_units);
            }
            ctx.objects.retain_local(obj)
        }
        (Some(JObject::StringBuilder { .. }), "appendCodePoint") => {
            let cp = args.first().and_then(|v| v.as_int()).unwrap_or(-1);
            if (0..=0xFFFF).contains(&cp) {
                if let Some(JObject::StringBuilder { units, .. }) = ctx.objects.get_mut(obj) {
                    units.push(cp as u16);
                }
            } else if cp > 0xFFFF {
                if let Some(ch) = char::from_u32(cp as u32) {
                    let mut buf = [0u16; 2];
                    let encoded = ch.encode_utf16(&mut buf);
                    if let Some(JObject::StringBuilder { units, .. }) = ctx.objects.get_mut(obj) {
                        units.extend_from_slice(encoded);
                    }
                }
            }
            ctx.objects.retain_local(obj)
        }
        (Some(JObject::StringBuilder { units, .. }), "toString") => {
            ctx.objects.add_string(String::from_utf16_lossy(&units))
        }
        (Some(JObject::StringBuilder { units, .. }), "substring" | "subSequence") => {
            let start_raw = args.first().and_then(|v| v.as_int()).unwrap_or(-1);
            let end_raw = args.get(1).and_then(|v| v.as_int());
            let sub = if start_raw >= 0 {
                let start = start_raw as usize;
                let end_opt = match end_raw {
                    Some(e) if e >= start_raw => Some((e as usize).min(units.len())),
                    Some(_) => None,
                    None => Some(units.len()),
                };
                if let Some(end) = end_opt {
                    if start <= end {
                        String::from_utf16_lossy(&units[start..end])
                    } else {
                        String::new()
                    }
                } else {
                    String::new()
                }
            } else {
                String::new()
            };
            ctx.objects.add_string(sub)
        }
        (Some(JObject::StringBuilder { .. }), "delete") => {
            let start_raw = args.first().and_then(|v| v.as_int()).unwrap_or(-1);
            let end_raw = args.get(1).and_then(|v| v.as_int()).unwrap_or(-1);
            if start_raw >= 0 && end_raw >= start_raw {
                let start = start_raw as usize;
                let end = end_raw as usize;
                if let Some(JObject::StringBuilder { units, .. }) = ctx.objects.get_mut(obj) {
                    if start <= units.len() {
                        let e = end.min(units.len());
                        if start < e {
                            units.drain(start..e);
                        }
                    }
                }
            }
            ctx.objects.retain_local(obj)
        }
        (Some(JObject::StringBuilder { .. }), "deleteCharAt") => {
            let idx = args.first().and_then(|v| v.as_int()).unwrap_or(-1);
            if idx >= 0 {
                if let Some(JObject::StringBuilder { units, .. }) = ctx.objects.get_mut(obj) {
                    if (idx as usize) < units.len() {
                        units.remove(idx as usize);
                    }
                }
            }
            ctx.objects.retain_local(obj)
        }
        (Some(JObject::StringBuilder { .. }), "insert") => {
            let offset_raw = args.first().and_then(|v| v.as_int()).unwrap_or(-1);
            if offset_raw >= 0 {
                let pos = offset_raw as usize;
                let ins = if args.len() > 1 {
                    format_sb_slice_units(ctx, &method.sig, &args[1..])
                } else {
                    Vec::new()
                };
                if let Some(JObject::StringBuilder { units, .. }) = ctx.objects.get_mut(obj) {
                    if pos <= units.len() {
                        units.splice(pos..pos, ins);
                    }
                }
            }
            ctx.objects.retain_local(obj)
        }
        (Some(JObject::StringBuilder { .. }), "replace") => {
            let start_raw = args.first().and_then(|v| v.as_int()).unwrap_or(-1);
            let end_raw = args.get(1).and_then(|v| v.as_int()).unwrap_or(-1);
            if start_raw >= 0 && end_raw >= start_raw {
                let start = start_raw as usize;
                let end = end_raw as usize;
                let rep = args
                    .get(2)
                    .map(|v| jvalue_to_utf16_units(ctx, v))
                    .unwrap_or_default();
                if let Some(JObject::StringBuilder { units, .. }) = ctx.objects.get_mut(obj) {
                    if start <= units.len() {
                        let e = end.min(units.len());
                        units.splice(start..e, rep);
                    }
                }
            }
            ctx.objects.retain_local(obj)
        }
        (Some(JObject::StringBuilder { .. }), "reverse") => {
            if let Some(JObject::StringBuilder { units, .. }) = ctx.objects.get_mut(obj) {
                units.reverse();
                // 按 Java AbstractStringBuilder.reverse() 规范还原被翻转的合法 UTF-16 代理对
                let mut i = 0;
                while i + 1 < units.len() {
                    if (0xDC00..=0xDFFF).contains(&units[i])
                        && (0xD800..=0xDBFF).contains(&units[i + 1])
                    {
                        units.swap(i, i + 1);
                        i += 2;
                    } else {
                        i += 1;
                    }
                }
            }
            ctx.objects.retain_local(obj)
        }
        (Some(JObject::List { items, .. }), "get") => {
            let idx = args.first().and_then(|v| v.as_int()).unwrap_or(-1);
            let res = if idx >= 0 {
                items.get(idx as usize).copied().unwrap_or(JObjectRef::NULL)
            } else {
                JObjectRef::NULL
            };
            ctx.objects.retain_local(res)
        }
        (Some(JObject::List { .. }), "set") => {
            let idx = args.first().and_then(|v| v.as_int()).unwrap_or(-1);
            let elem = args
                .get(1)
                .and_then(|v| v.as_object())
                .unwrap_or(JObjectRef::NULL);
            let mut prev = JObjectRef::NULL;
            if idx >= 0 {
                if let Some(JObject::List { items, .. }) = ctx.objects.get_mut(obj) {
                    if let Some(slot) = items.get_mut(idx as usize) {
                        prev = *slot;
                        *slot = elem;
                    }
                }
            }
            ctx.objects.retain_local(prev)
        }
        (Some(JObject::List { .. }), "remove") => {
            let idx = args.first().and_then(|v| v.as_int()).unwrap_or(-1);
            let mut removed = JObjectRef::NULL;
            if idx >= 0 {
                if let Some(JObject::List { items, .. }) = ctx.objects.get_mut(obj) {
                    if (idx as usize) < items.len() {
                        removed = items.remove(idx as usize);
                    }
                }
            }
            ctx.objects.retain_local(removed)
        }
        (Some(JObject::List { items, .. }), "toArray") => {
            ctx.objects.add_local(JObject::ObjectArray(items))
        }
        (Some(JObject::List { items, .. }), "iterator") => {
            ctx.objects.add_local(JObject::Iterator { items, pos: 0 })
        }
        (Some(JObject::Map { entries, .. }), "get") => {
            let key = args
                .first()
                .and_then(|v| v.as_object())
                .unwrap_or(JObjectRef::NULL);
            let res = entries
                .iter()
                .find(|(k, _)| jobject_keys_equal(ctx.objects, *k, key))
                .map(|(_, v)| *v)
                .unwrap_or(JObjectRef::NULL);
            ctx.objects.retain_local(res)
        }
        (Some(JObject::Map { entries, .. }), "put") => {
            let key = args
                .first()
                .and_then(|v| v.as_object())
                .unwrap_or(JObjectRef::NULL);
            let val = args
                .get(1)
                .and_then(|v| v.as_object())
                .unwrap_or(JObjectRef::NULL);
            let existing_idx = entries
                .iter()
                .position(|(k, _)| jobject_keys_equal(ctx.objects, *k, key));
            let mut prev = JObjectRef::NULL;
            if let Some(JObject::Map { entries: map_e, .. }) = ctx.objects.get_mut(obj) {
                if let Some(idx) = existing_idx {
                    prev = map_e[idx].1;
                    map_e[idx].1 = val;
                } else {
                    map_e.push((key, val));
                }
            }
            ctx.objects.retain_local(prev)
        }
        (Some(JObject::Map { entries, .. }), "remove") => {
            let key = args
                .first()
                .and_then(|v| v.as_object())
                .unwrap_or(JObjectRef::NULL);
            let existing_idx = entries
                .iter()
                .position(|(k, _)| jobject_keys_equal(ctx.objects, *k, key));
            let mut removed = JObjectRef::NULL;
            if let Some(idx) = existing_idx {
                if let Some(JObject::Map { entries: map_e, .. }) = ctx.objects.get_mut(obj) {
                    removed = map_e.remove(idx).1;
                }
            }
            ctx.objects.retain_local(removed)
        }
        (Some(JObject::Map { entries, .. }), "keySet") => {
            let keys: Vec<JObjectRef> = entries.into_iter().map(|(k, _)| k).collect();
            ctx.objects.add_local(JObject::List {
                class_name: "java/util/HashSet".to_string(),
                items: keys,
            })
        }
        (Some(JObject::Map { entries, .. }), "values") => {
            let vals: Vec<JObjectRef> = entries.into_iter().map(|(_, v)| v).collect();
            ctx.objects.add_local(JObject::List {
                class_name: "java/util/ArrayList".to_string(),
                items: vals,
            })
        }
        (Some(JObject::Iterator { .. }), "next") => {
            let mut item = JObjectRef::NULL;
            if let Some(JObject::Iterator { items, pos }) = ctx.objects.get_mut(obj) {
                if *pos < items.len() {
                    item = items[*pos];
                    *pos += 1;
                }
            }
            ctx.objects.retain_local(item)
        }
        (Some(JObject::Custom { class_name, fields }), "getValue")
            if class_name == "kotlin/Lazy"
                || class_name.ends_with("LazyImpl")
                || method.class_name == "kotlin/Lazy" =>
        {
            let res = fields
                .get("value")
                .and_then(|v| v.as_object())
                .unwrap_or(JObjectRef::NULL);
            ctx.objects.retain_local(res)
        }
        (Some(JObject::Custom { class_name, fields }), "getFirst" | "component1")
            if class_name == "kotlin/Pair" || class_name == "kotlin/Triple" =>
        {
            let res = fields
                .get("first")
                .and_then(|v| v.as_object())
                .unwrap_or(JObjectRef::NULL);
            ctx.objects.retain_local(res)
        }
        (Some(JObject::Custom { class_name, fields }), "getSecond" | "component2")
            if class_name == "kotlin/Pair" || class_name == "kotlin/Triple" =>
        {
            let res = fields
                .get("second")
                .and_then(|v| v.as_object())
                .unwrap_or(JObjectRef::NULL);
            ctx.objects.retain_local(res)
        }
        (Some(JObject::Custom { class_name, fields }), "getThird" | "component3")
            if class_name == "kotlin/Triple" =>
        {
            let res = fields
                .get("third")
                .and_then(|v| v.as_object())
                .unwrap_or(JObjectRef::NULL);
            ctx.objects.retain_local(res)
        }
        (Some(JObject::Context { package_name }), "getPackageName") => {
            ctx.objects.add_string(package_name)
        }
        (Some(JObject::Context { .. }), "getPackageManager") => {
            ctx.objects.add_local(JObject::PackageManager)
        }
        (Some(JObject::PackageManager), "getPackageInfo") => {
            let pkg = args
                .first()
                .and_then(|v| v.as_object())
                .and_then(|r| ctx.objects.get_string(r))
                .unwrap_or(ctx.package_name)
                .to_string();
            ctx.objects.add_local(JObject::PackageInfo {
                package_name: pkg,
                version_name: "1.0.0".to_string(),
                version_code: 1,
            })
        }
        (Some(JObject::Signature(cert)), "toByteArray") => ctx.objects.add_byte_array(cert),
        (_, "loadClass") => {
            let cls_name = args
                .first()
                .and_then(|v| v.as_object())
                .and_then(|r| ctx.objects.get_string(r))
                .unwrap_or("")
                .replace('.', "/");
            if cls_name.is_empty() {
                JObjectRef::NULL
            } else {
                ctx.objects.find_or_create_class(&cls_name)
            }
        }
        (Some(JObject::Custom { class_name, .. }), "getName")
            if class_name == "java/lang/Thread" =>
        {
            ctx.objects.add_string("main")
        }
        (Some(JObject::Custom { class_name, .. }), "getThreadGroup")
            if class_name == "java/lang/Thread" =>
        {
            ctx.objects.add_local(JObject::Custom {
                class_name: "java/lang/ThreadGroup".to_string(),
                fields: Default::default(),
            })
        }
        (Some(JObject::Custom { class_name, .. }), "getStackTrace")
            if class_name == "java/lang/Thread" =>
        {
            ctx.objects.add_local(JObject::ObjectArray(Vec::new()))
        }
        _ => {
            tracing::warn!(target: "runidbg::jni",
                "[JNI] 未处理的 CallObjectMethod: {}.{}{}",
                method.class_name, method.name, method.sig
            );
            JObjectRef::NULL
        }
    }
}

/// 尝试匹配内置 `CallIntMethod`（命中返回 `Some`）
pub fn try_default_call_int_method(
    ctx: &mut JniContext<'_>,
    obj: JObjectRef,
    method: &MethodDesc,
    args: &[JValue],
) -> Option<i32> {
    promote_string_builder_if_custom(ctx, obj);
    let target = ctx.objects.get(obj).cloned();
    match (target, method.name.as_str()) {
        (Some(JObject::String(s)), "length") => Some(s.encode_utf16().count() as i32),
        (Some(JObject::String(s)), "hashCode") => {
            let mut h: i32 = 0;
            for u in s.encode_utf16() {
                h = h.wrapping_mul(31).wrapping_add(i32::from(u));
            }
            Some(h)
        }
        (Some(JObject::String(s)), "indexOf") => {
            if let Some(sub) = args
                .first()
                .and_then(|v| v.as_object())
                .and_then(|r| ctx.objects.get_string(r))
            {
                Some(
                    s.find(sub)
                        .map(|byte_idx| s[..byte_idx].encode_utf16().count() as i32)
                        .unwrap_or(-1),
                )
            } else if let Some(ch) = args.first().and_then(|v| v.as_int()) {
                Some(
                    s.encode_utf16()
                        .position(|u| i32::from(u) == ch)
                        .map(|i| i as i32)
                        .unwrap_or(-1),
                )
            } else {
                Some(-1)
            }
        }
        (Some(JObject::String(s)), "compareTo") => {
            if let Some(other) = args
                .first()
                .and_then(|v| v.as_object())
                .and_then(|r| ctx.objects.get_string(r))
            {
                Some(match s.as_str().cmp(other) {
                    std::cmp::Ordering::Less => -1,
                    std::cmp::Ordering::Equal => 0,
                    std::cmp::Ordering::Greater => 1,
                })
            } else {
                Some(0)
            }
        }
        (Some(JObject::StringBuilder { units, .. }), "length") => Some(units.len() as i32),
        (Some(JObject::StringBuilder { units, .. }), "capacity") => Some((units.len() + 16) as i32),
        (Some(JObject::StringBuilder { units, .. }), "indexOf") => {
            let needle = args
                .first()
                .and_then(|v| v.as_object())
                .and_then(|r| ctx.objects.get_string(r))
                .map(|s| s.to_string());
            let from_idx = args.get(1).and_then(|v| v.as_int()).unwrap_or(0).max(0) as usize;
            if let Some(sub) = needle {
                let pat: Vec<u16> = sub.encode_utf16().collect();
                if pat.is_empty() {
                    Some(from_idx.min(units.len()) as i32)
                } else if from_idx.saturating_add(pat.len()) > units.len() {
                    Some(-1)
                } else {
                    Some(
                        units[from_idx..]
                            .windows(pat.len())
                            .position(|w| w == pat.as_slice())
                            .map(|p| (from_idx + p) as i32)
                            .unwrap_or(-1),
                    )
                }
            } else {
                Some(-1)
            }
        }
        (Some(JObject::StringBuilder { units, .. }), "lastIndexOf") => {
            let needle = args
                .first()
                .and_then(|v| v.as_object())
                .and_then(|r| ctx.objects.get_string(r))
                .map(|s| s.to_string());
            if let Some(sub) = needle {
                let pat: Vec<u16> = sub.encode_utf16().collect();
                let max_from = args
                    .get(1)
                    .and_then(|v| v.as_int())
                    .map(|v| {
                        if v < 0 {
                            return None;
                        }
                        Some((v as usize).min(units.len()))
                    })
                    .unwrap_or(Some(units.len()));
                match max_from {
                    None => Some(-1),
                    Some(limit) if pat.is_empty() => Some(limit as i32),
                    Some(_) if pat.len() > units.len() => Some(-1),
                    Some(limit) => {
                        let start_max = limit.min(units.len() - pat.len());
                        Some(
                            (0..=start_max)
                                .rev()
                                .find(|&i| units[i..i + pat.len()] == pat[..])
                                .map(|i| i as i32)
                                .unwrap_or(-1),
                        )
                    }
                }
            } else {
                Some(-1)
            }
        }
        (Some(JObject::List { items, .. }), "size") => Some(items.len() as i32),
        (Some(JObject::Map { entries, .. }), "size") => Some(entries.len() as i32),
        (Some(JObject::Custom { class_name, .. }), "nextInt")
            if class_name == "java/util/Random" =>
        {
            let bits = random_next_bits(ctx, obj, 31) as i32;
            if let Some(bound) = args.first().and_then(|v| v.as_int()) {
                if bound > 0 {
                    Some(bits.abs() % bound)
                } else {
                    Some(0)
                }
            } else {
                Some(bits)
            }
        }
        (Some(JObject::Custom { fields, .. }), "intValue") => Some(match fields.get("value") {
            Some(JValue::Int(v)) => *v,
            _ => 0,
        }),
        _ => None,
    }
}

/// 内置高频 `CallIntMethod` 默认分发
pub fn default_call_int_method(
    ctx: &mut JniContext<'_>,
    obj: JObjectRef,
    method: &MethodDesc,
    args: &[JValue],
) -> i32 {
    if let Some(v) = try_default_call_int_method(ctx, obj, method, args) {
        return v;
    }
    tracing::warn!(target: "runidbg::jni",
        "[JNI] 未处理的 CallIntMethod: {}.{}{}",
        method.class_name, method.name, method.sig
    );
    0
}

/// 尝试匹配内置 `CallCharMethod`（命中返回 `Some`）
pub fn try_default_call_char_method(
    ctx: &mut JniContext<'_>,
    obj: JObjectRef,
    method: &MethodDesc,
    args: &[JValue],
) -> Option<u16> {
    promote_string_builder_if_custom(ctx, obj);
    match (ctx.objects.get(obj), method.name.as_str()) {
        (Some(JObject::String(s)), "charAt") => {
            let idx = args.first().and_then(|v| v.as_int()).unwrap_or(-1);
            if idx >= 0 {
                Some(s.encode_utf16().nth(idx as usize).unwrap_or(0))
            } else {
                Some(0)
            }
        }
        (Some(JObject::StringBuilder { units, .. }), "charAt") => {
            let idx = args.first().and_then(|v| v.as_int()).unwrap_or(-1);
            if idx >= 0 {
                Some(units.get(idx as usize).copied().unwrap_or(0))
            } else {
                Some(0)
            }
        }
        (Some(JObject::Custom { fields, .. }), "charValue") => match fields.get("value") {
            Some(JValue::Char(v)) => Some(*v),
            _ => Some(0),
        },
        _ => None,
    }
}

/// 内置高频 `CallCharMethod` 默认分发
pub fn default_call_char_method(
    ctx: &mut JniContext<'_>,
    obj: JObjectRef,
    method: &MethodDesc,
    args: &[JValue],
) -> u16 {
    try_default_call_char_method(ctx, obj, method, args).unwrap_or(0)
}

/// 尝试匹配内置 `CallLongMethod`（命中返回 `Some`）
pub fn try_default_call_long_method(
    ctx: &mut JniContext<'_>,
    obj: JObjectRef,
    method: &MethodDesc,
    _args: &[JValue],
) -> Option<i64> {
    let target = ctx.objects.get(obj).cloned();
    match (target, method.name.as_str()) {
        (Some(JObject::Custom { class_name, fields }), "getTime")
            if class_name == "java/util/Date" =>
        {
            let ms = match fields.get("time") {
                Some(JValue::Long(ms)) => *ms,
                _ => {
                    let now_ms = (jni_clock_realtime_ns() / 1_000_000) as i64;
                    if let Some(JObject::Custom { fields, .. }) = ctx.objects.get_mut(obj) {
                        fields.insert("time".to_string(), JValue::Long(now_ms));
                    }
                    now_ms
                }
            };
            Some(ms)
        }
        (Some(JObject::Custom { class_name, .. }), "nextLong")
            if class_name == "java/util/Random" =>
        {
            let hi = i64::from(random_next_bits(ctx, obj, 32) as i32);
            let lo = i64::from(random_next_bits(ctx, obj, 32) as i32);
            Some((hi << 32).wrapping_add(lo))
        }
        (Some(JObject::Custom { fields, .. }), "longValue") => Some(match fields.get("value") {
            Some(JValue::Long(v)) => *v,
            _ => 0,
        }),
        _ => None,
    }
}

/// 内置高频 `CallLongMethod` 默认分发
pub fn default_call_long_method(
    ctx: &mut JniContext<'_>,
    obj: JObjectRef,
    method: &MethodDesc,
    args: &[JValue],
) -> i64 {
    if let Some(v) = try_default_call_long_method(ctx, obj, method, args) {
        return v;
    }
    tracing::warn!(target: "runidbg::jni",
        "[JNI] 未处理的 CallLongMethod: {}.{}{}",
        method.class_name, method.name, method.sig
    );
    0
}

/// 尝试匹配内置 `CallStaticLongMethod`（命中返回 `Some`）
pub fn try_default_call_static_long_method(
    _ctx: &mut JniContext<'_>,
    class_name: &str,
    method: &MethodDesc,
    _args: &[JValue],
) -> Option<i64> {
    match (class_name, method.name.as_str()) {
        ("java/lang/System", "currentTimeMillis") => {
            Some((jni_clock_realtime_ns() / 1_000_000) as i64)
        }
        ("java/lang/System", "nanoTime") => Some(jni_clock_mono_ns() as i64),
        ("android/os/Process", "getStartElapsedRealtime") => Some(120_000),
        ("android/os/Process", "getStartUptimeMillis") => Some(120_000),
        ("android/os/Process", "getElapsedCpuTime") => Some(500),
        ("android/os/SystemClock", "uptimeMillis") => {
            Some((jni_clock_uptime_ns() / 1_000_000) as i64)
        }
        ("android/os/SystemClock", "elapsedRealtime") => {
            Some((jni_clock_uptime_ns() / 1_000_000) as i64)
        }
        ("android/os/SystemClock", "elapsedRealtimeNanos") => Some(jni_clock_uptime_ns() as i64),
        ("android/os/SystemClock", "currentThreadTimeMillis") => Some(100),
        _ => None,
    }
}

/// 内置高频 `CallStaticLongMethod` 默认分发
pub fn default_call_static_long_method(
    ctx: &mut JniContext<'_>,
    class_name: &str,
    method: &MethodDesc,
    args: &[JValue],
) -> i64 {
    if let Some(v) = try_default_call_static_long_method(ctx, class_name, method, args) {
        return v;
    }
    tracing::warn!(target: "runidbg::jni",
        "[JNI] 未处理的 CallStaticLongMethod: {}.{}{}",
        class_name, method.name, method.sig
    );
    0
}

/// 尝试匹配内置 `CallVoidMethod`（命中返回 `true`）
pub fn try_default_call_void_method(
    ctx: &mut JniContext<'_>,
    obj: JObjectRef,
    method: &MethodDesc,
    args: &[JValue],
) -> bool {
    promote_string_builder_if_custom(ctx, obj);
    let target = ctx.objects.get(obj).cloned();
    match (target, method.name.as_str()) {
        (Some(JObject::StringBuilder { .. }), "<init>") => {
            let init = if method.sig == "(Ljava/lang/String;)V"
                || method.sig == "(Ljava/lang/CharSequence;)V"
            {
                args.first()
                    .map(|v| jvalue_to_utf16_units(ctx, v))
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            if let Some(JObject::StringBuilder { units, .. }) = ctx.objects.get_mut(obj) {
                *units = init;
            }
            true
        }
        (Some(JObject::String(_)), "<init>") => {
            let dummy_m = method.clone();
            if let Some(built_ref) = try_default_new_object(ctx, "java/lang/String", &dummy_m, args)
            {
                if let Some(new_s) = ctx.objects.get_string(built_ref).map(str::to_string) {
                    if let Some(JObject::String(s)) = ctx.objects.get_mut(obj) {
                        *s = new_s;
                    }
                }
                ctx.objects.delete_local(built_ref);
            }
            true
        }
        (Some(JObject::List { .. }), "<init>") | (Some(JObject::Map { .. }), "<init>") => true,
        (Some(JObject::StringBuilder { .. }), "setLength") => {
            const MAX_SB_LEN: usize = 16 * 1024 * 1024;
            let new_len_raw = args.first().and_then(|v| v.as_int()).unwrap_or(-1);
            if new_len_raw >= 0 {
                let new_len = (new_len_raw as usize).min(MAX_SB_LEN);
                if let Some(JObject::StringBuilder { units, .. }) = ctx.objects.get_mut(obj) {
                    units.resize(new_len, 0);
                }
            }
            true
        }
        (Some(JObject::StringBuilder { .. }), "setCharAt") => {
            let idx = args.first().and_then(|v| v.as_int()).unwrap_or(-1);
            let ch = match args.get(1) {
                Some(JValue::Char(c)) => *c,
                Some(JValue::Int(v)) => *v as u16,
                _ => 0,
            };
            if idx >= 0 {
                if let Some(JObject::StringBuilder { units, .. }) = ctx.objects.get_mut(obj) {
                    if (idx as usize) < units.len() {
                        units[idx as usize] = ch;
                    }
                }
            }
            true
        }
        (Some(JObject::StringBuilder { units, .. }), "getChars") => {
            let src_begin_raw = args.first().and_then(|v| v.as_int()).unwrap_or(-1);
            let src_end_raw = args.get(1).and_then(|v| v.as_int()).unwrap_or(-1);
            let dst_ref = args
                .get(2)
                .and_then(|v| v.as_object())
                .unwrap_or(JObjectRef::NULL);
            let dst_begin_raw = args.get(3).and_then(|v| v.as_int()).unwrap_or(-1);
            if src_begin_raw >= 0 && src_end_raw >= src_begin_raw && dst_begin_raw >= 0 {
                let src_begin = src_begin_raw as usize;
                let src_end = src_end_raw as usize;
                let dst_begin = dst_begin_raw as usize;
                if src_end <= units.len() {
                    let slice = &units[src_begin..src_end];
                    if let Some(JObject::CharArray(dst)) = ctx.objects.get_mut(dst_ref) {
                        if dst_begin <= dst.len() {
                            let count = slice.len().min(dst.len() - dst_begin);
                            if count > 0 {
                                dst[dst_begin..dst_begin + count].copy_from_slice(&slice[..count]);
                            }
                        }
                    }
                }
            }
            true
        }
        (Some(JObject::StringBuilder { .. }), "ensureCapacity" | "trimToSize") => true,
        (Some(JObject::List { .. }), "clear") => {
            if let Some(JObject::List { items, .. }) = ctx.objects.get_mut(obj) {
                items.clear();
            }
            true
        }
        (Some(JObject::List { .. }), "add") if args.len() >= 2 => {
            let idx = args[0].as_int().unwrap_or(0).max(0) as usize;
            let elem = args[1].as_object().unwrap_or(JObjectRef::NULL);
            if let Some(JObject::List { items, .. }) = ctx.objects.get_mut(obj) {
                let pos = idx.min(items.len());
                items.insert(pos, elem);
            }
            true
        }
        (Some(JObject::Map { .. }), "clear") => {
            if let Some(JObject::Map { entries, .. }) = ctx.objects.get_mut(obj) {
                entries.clear();
            }
            true
        }
        (Some(JObject::Custom { class_name, .. }), "<init>") if class_name == "java/util/Date" => {
            let ms = args
                .first()
                .and_then(|v| match *v {
                    JValue::Long(ms) => Some(ms),
                    _ => None,
                })
                .unwrap_or_else(|| (jni_clock_realtime_ns() / 1_000_000) as i64);
            if let Some(JObject::Custom { fields, .. }) = ctx.objects.get_mut(obj) {
                fields.insert("time".to_string(), JValue::Long(ms));
            }
            true
        }
        (Some(JObject::Custom { class_name, .. }), "setSeed")
            if class_name == "java/util/Random" =>
        {
            if let Some(seed) = args.first().and_then(|v| v.as_long()) {
                let scrambled = ((seed as u64) ^ 0x5DEE_CE66D) & ((1u64 << 48) - 1);
                if let Some(JObject::Custom { fields, .. }) = ctx.objects.get_mut(obj) {
                    fields.insert("seed".to_string(), JValue::Long(scrambled as i64));
                }
            }
            true
        }
        (Some(JObject::Custom { class_name, .. }), "nextBytes")
            if class_name == "java/util/Random" =>
        {
            if let Some(arr_ref) = args.first().and_then(|v| v.as_object()) {
                let len = ctx.objects.get_bytes(arr_ref).map(|b| b.len()).unwrap_or(0);
                let mut filled = Vec::with_capacity(len);
                for _ in 0..len {
                    filled.push((random_next_bits(ctx, obj, 8) & 0xFF) as u8);
                }
                if let Some(JObject::ByteArray(b)) = ctx.objects.get_mut(arr_ref) {
                    *b = filled;
                }
            }
            true
        }
        _ => false,
    }
}

/// 内置高频 `CallVoidMethod` 默认分发
pub fn default_call_void_method(
    ctx: &mut JniContext<'_>,
    obj: JObjectRef,
    method: &MethodDesc,
    args: &[JValue],
) {
    if !try_default_call_void_method(ctx, obj, method, args) {
        tracing::warn!(target: "runidbg::jni",
            "[JNI] 未处理的 CallVoidMethod: {}.{}{}",
            method.class_name, method.name, method.sig
        );
    }
}

/// 尝试匹配内置 `CallBooleanMethod`（命中返回 `Some`）
pub fn try_default_call_boolean_method(
    ctx: &mut JniContext<'_>,
    obj: JObjectRef,
    method: &MethodDesc,
    args: &[JValue],
) -> Option<bool> {
    promote_string_builder_if_custom(ctx, obj);
    let target = ctx.objects.get(obj).cloned();
    match (target, method.name.as_str()) {
        (Some(JObject::StringBuilder { units, .. }), "isEmpty") => Some(units.is_empty()),
        (Some(JObject::String(lhs)), "equals") => {
            let rhs = args
                .first()
                .and_then(|v| v.as_object())
                .and_then(|r| ctx.objects.get_string(r));
            Some(rhs == Some(lhs.as_str()))
        }
        (Some(JObject::String(s)), "isEmpty") => Some(s.is_empty()),
        (Some(JObject::String(s)), "startsWith") => Some(
            args.first()
                .and_then(|v| v.as_object())
                .and_then(|r| ctx.objects.get_string(r))
                .is_some_and(|p| s.starts_with(p)),
        ),
        (Some(JObject::String(s)), "endsWith") => Some(
            args.first()
                .and_then(|v| v.as_object())
                .and_then(|r| ctx.objects.get_string(r))
                .is_some_and(|p| s.ends_with(p)),
        ),
        (Some(JObject::String(s)), "contains") => Some(
            args.first()
                .and_then(|v| v.as_object())
                .and_then(|r| ctx.objects.get_string(r))
                .is_some_and(|p| s.contains(p)),
        ),
        (Some(JObject::List { class_name, items }), "add") => {
            let elem = args
                .first()
                .and_then(|v| v.as_object())
                .unwrap_or(JObjectRef::NULL);
            let is_set = class_name.ends_with("Set");
            if is_set
                && items
                    .iter()
                    .any(|&it| jobject_keys_equal(ctx.objects, it, elem))
            {
                return Some(false);
            }
            if let Some(JObject::List { items: vec, .. }) = ctx.objects.get_mut(obj) {
                vec.push(elem);
            }
            Some(true)
        }
        (Some(JObject::List { items, .. }), "isEmpty") => Some(items.is_empty()),
        (Some(JObject::List { items, .. }), "contains") => {
            let elem = args
                .first()
                .and_then(|v| v.as_object())
                .unwrap_or(JObjectRef::NULL);
            Some(
                items
                    .iter()
                    .any(|&it| jobject_keys_equal(ctx.objects, it, elem)),
            )
        }
        (Some(JObject::List { items, .. }), "remove") => {
            let elem = args
                .first()
                .and_then(|v| v.as_object())
                .unwrap_or(JObjectRef::NULL);
            if let Some(idx) = items
                .iter()
                .position(|&it| jobject_keys_equal(ctx.objects, it, elem))
            {
                if let Some(JObject::List { items: vec, .. }) = ctx.objects.get_mut(obj) {
                    vec.remove(idx);
                }
                Some(true)
            } else {
                Some(false)
            }
        }
        (Some(JObject::Map { entries, .. }), "isEmpty") => Some(entries.is_empty()),
        (Some(JObject::Map { entries, .. }), "containsKey") => {
            let key = args
                .first()
                .and_then(|v| v.as_object())
                .unwrap_or(JObjectRef::NULL);
            Some(
                entries
                    .iter()
                    .any(|(k, _)| jobject_keys_equal(ctx.objects, *k, key)),
            )
        }
        (Some(JObject::Iterator { items, pos }), "hasNext") => Some(pos < items.len()),
        (Some(JObject::Custom { class_name, fields }), "isInitialized")
            if class_name == "kotlin/Lazy"
                || class_name.ends_with("LazyImpl")
                || method.class_name == "kotlin/Lazy" =>
        {
            Some(fields.contains_key("value"))
        }
        (Some(JObject::Custom { fields, .. }), "booleanValue") => Some(match fields.get("value") {
            Some(JValue::Boolean(v)) => *v,
            _ => false,
        }),
        _ => None,
    }
}

/// 内置高频 `CallBooleanMethod` 默认分发
pub fn default_call_boolean_method(
    ctx: &mut JniContext<'_>,
    obj: JObjectRef,
    method: &MethodDesc,
    args: &[JValue],
) -> bool {
    if let Some(v) = try_default_call_boolean_method(ctx, obj, method, args) {
        return v;
    }
    tracing::warn!(target: "runidbg::jni",
        "[JNI] 未处理的 CallBooleanMethod: {}.{}{}",
        method.class_name, method.name, method.sig
    );
    false
}

/// 内置高频 `GetObjectField` 默认分发
pub fn default_get_object_field(
    ctx: &mut JniContext<'_>,
    obj: JObjectRef,
    field: &FieldDesc,
) -> JObjectRef {
    let target = ctx.objects.get(obj).cloned();
    match target {
        Some(JObject::Custom { fields, .. }) => {
            let res = fields
                .get(&field.name)
                .and_then(|v| v.as_object())
                .unwrap_or(JObjectRef::NULL);
            ctx.objects.retain_local(res)
        }
        Some(JObject::PackageInfo {
            package_name,
            version_name,
            ..
        }) => match field.name.as_str() {
            "packageName" => ctx.objects.add_string(package_name),
            "versionName" => ctx.objects.add_string(version_name),
            _ => JObjectRef::NULL,
        },
        _ => JObjectRef::NULL,
    }
}

/// 内置高频 `CallStaticObjectMethod` 默认分发
pub fn default_call_static_object_method(
    ctx: &mut JniContext<'_>,
    class_name: &str,
    method: &MethodDesc,
    args: &[JValue],
) -> Option<JObjectRef> {
    match (class_name, method.name.as_str()) {
        ("java/lang/Thread", "currentThread") => Some(ctx.objects.add_local(JObject::Custom {
            class_name: "java/lang/Thread".to_string(),
            fields: Default::default(),
        })),
        ("java/lang/String", "valueOf") => {
            let text = args
                .first()
                .map(|v| jvalue_to_java_string(ctx, v))
                .unwrap_or_else(|| "null".to_string());
            Some(ctx.objects.add_string(text))
        }
        ("java/lang/System", "getProperty") => {
            let key = args
                .first()
                .and_then(|v| v.as_object())
                .and_then(|r| ctx.objects.get_string(r))
                .unwrap_or("");
            let def = args
                .get(1)
                .and_then(|v| v.as_object())
                .and_then(|r| ctx.objects.get_string(r))
                .map(str::to_string);
            let val = match key {
                "os.name" => Some("Linux".to_string()),
                "os.arch" => Some("aarch64".to_string()),
                "os.version" => Some("5.15.104-android14".to_string()),
                "java.vm.version" => Some("2.1.0".to_string()),
                "java.vm.name" => Some("Dalvik".to_string()),
                "file.separator" => Some("/".to_string()),
                "line.separator" => Some("\n".to_string()),
                "http.agent" => Some(
                    "Dalvik/2.1.0 (Linux; U; Android 14; Pixel 8 Pro Build/AP2A.240805.005)"
                        .to_string(),
                ),
                _ => def,
            };
            Some(match val {
                Some(s) => ctx.objects.add_string(s),
                None => JObjectRef::NULL,
            })
        }
        ("android/provider/Settings$Secure", "getString") => {
            let key = args
                .get(1)
                .and_then(|v| v.as_object())
                .and_then(|r| ctx.objects.get_string(r))
                .unwrap_or("");
            match key {
                "android_id" => Some(ctx.objects.add_string("9774d56d682e549c")),
                _ => Some(JObjectRef::NULL),
            }
        }
        ("android/util/Base64", "encodeToString") => {
            let bytes = args
                .first()
                .and_then(|v| v.as_object())
                .and_then(|r| ctx.objects.get_bytes(r))
                .map(|b| b.to_vec())
                .unwrap_or_default();
            let flags = args.get(1).and_then(|v| v.as_int()).unwrap_or(0);
            Some(ctx.objects.add_string(android_base64_encode(&bytes, flags)))
        }
        ("android/util/Base64", "encode") => {
            let bytes = args
                .first()
                .and_then(|v| v.as_object())
                .and_then(|r| ctx.objects.get_bytes(r))
                .map(|b| b.to_vec())
                .unwrap_or_default();
            let flags = args.get(1).and_then(|v| v.as_int()).unwrap_or(0);
            Some(
                ctx.objects
                    .add_byte_array(android_base64_encode(&bytes, flags).into_bytes()),
            )
        }
        ("android/util/Base64", "decode") => {
            let raw = args
                .first()
                .and_then(|v| v.as_object())
                .and_then(|r| match ctx.objects.get(r) {
                    Some(JObject::String(s)) => Some(s.as_bytes().to_vec()),
                    Some(JObject::ByteArray(b)) => Some(b.clone()),
                    _ => None,
                })
                .unwrap_or_default();
            Some(ctx.objects.add_byte_array(android_base64_decode(&raw)))
        }
        ("kotlin/collections/CollectionsKt", "emptyList") => {
            Some(ctx.objects.add_local(JObject::List {
                class_name: "kotlin/collections/EmptyList".to_string(),
                items: Vec::new(),
            }))
        }
        ("kotlin/collections/CollectionsKt", "emptySet") => {
            Some(ctx.objects.add_local(JObject::List {
                class_name: "kotlin/collections/EmptySet".to_string(),
                items: Vec::new(),
            }))
        }
        ("kotlin/collections/CollectionsKt", "emptyMap") => {
            Some(ctx.objects.add_local(JObject::Map {
                class_name: "kotlin/collections/EmptyMap".to_string(),
                entries: Vec::new(),
            }))
        }
        ("kotlin/collections/CollectionsKt", "listOf" | "mutableListOf") => {
            let items = match args.first().and_then(|v| v.as_object()) {
                Some(r) => match ctx.objects.get(r) {
                    Some(JObject::ObjectArray(elems)) => elems.clone(),
                    _ => vec![r],
                },
                None => Vec::new(),
            };
            Some(ctx.objects.add_local(JObject::List {
                class_name: "java/util/ArrayList".to_string(),
                items,
            }))
        }
        ("kotlin/collections/CollectionsKt", "first" | "firstOrNull") => {
            let res = args
                .first()
                .and_then(|v| v.as_object())
                .and_then(|r| match ctx.objects.get(r) {
                    Some(JObject::List { items, .. }) => items.first().copied(),
                    Some(JObject::ObjectArray(items)) => items.first().copied(),
                    _ => None,
                })
                .unwrap_or(JObjectRef::NULL);
            Some(ctx.objects.retain_local(res))
        }
        ("kotlin/collections/CollectionsKt", "last" | "lastOrNull") => {
            let res = args
                .first()
                .and_then(|v| v.as_object())
                .and_then(|r| match ctx.objects.get(r) {
                    Some(JObject::List { items, .. }) => items.last().copied(),
                    Some(JObject::ObjectArray(items)) => items.last().copied(),
                    _ => None,
                })
                .unwrap_or(JObjectRef::NULL);
            Some(ctx.objects.retain_local(res))
        }
        ("kotlin/collections/CollectionsKt", "joinToString" | "joinToString$default") => {
            let items: Vec<JObjectRef> = args
                .first()
                .and_then(|v| v.as_object())
                .and_then(|r| match ctx.objects.get(r) {
                    Some(JObject::List { items, .. }) => Some(items.clone()),
                    Some(JObject::ObjectArray(items)) => Some(items.clone()),
                    _ => None,
                })
                .unwrap_or_default();
            let sep = args
                .get(1)
                .and_then(|v| v.as_object())
                .and_then(|r| ctx.objects.get_string(r))
                .unwrap_or(", ")
                .to_string();
            let prefix = args
                .get(2)
                .and_then(|v| v.as_object())
                .and_then(|r| ctx.objects.get_string(r))
                .unwrap_or("")
                .to_string();
            let postfix = args
                .get(3)
                .and_then(|v| v.as_object())
                .and_then(|r| ctx.objects.get_string(r))
                .unwrap_or("")
                .to_string();
            let parts: Vec<String> = items
                .iter()
                .map(|&r| jvalue_to_java_string(ctx, &JValue::Object(r)))
                .collect();
            Some(
                ctx.objects
                    .add_string(format!("{prefix}{}{postfix}", parts.join(&sep))),
            )
        }
        ("kotlin/text/StringsKt", "encodeToByteArray") => {
            let s = args
                .first()
                .and_then(|v| v.as_object())
                .and_then(|r| ctx.objects.get_string(r))
                .unwrap_or("")
                .as_bytes()
                .to_vec();
            Some(ctx.objects.add_byte_array(s))
        }
        ("kotlin/text/StringsKt", "decodeToString") => {
            let s = args
                .first()
                .and_then(|v| v.as_object())
                .and_then(|r| ctx.objects.get_bytes(r))
                .map(|b| String::from_utf8_lossy(b).into_owned())
                .unwrap_or_default();
            Some(ctx.objects.add_string(s))
        }
        ("kotlin/text/StringsKt", "trim") => {
            let s = args
                .first()
                .and_then(|v| v.as_object())
                .and_then(|r| ctx.objects.get_string(r))
                .unwrap_or("")
                .trim()
                .to_string();
            Some(ctx.objects.add_string(s))
        }
        ("java/lang/Boolean", "valueOf") => {
            let mut fields = HashMap::new();
            let v = args.first().cloned().unwrap_or(JValue::Boolean(false));
            fields.insert("value".to_string(), v);
            Some(ctx.objects.add_local(JObject::Custom {
                class_name: "java/lang/Boolean".to_string(),
                fields,
            }))
        }
        ("java/lang/Byte", "valueOf") => {
            let mut fields = HashMap::new();
            let v = args.first().cloned().unwrap_or(JValue::Byte(0));
            fields.insert("value".to_string(), v);
            Some(ctx.objects.add_local(JObject::Custom {
                class_name: "java/lang/Byte".to_string(),
                fields,
            }))
        }
        ("java/lang/Character", "valueOf") => {
            let mut fields = HashMap::new();
            let v = args.first().cloned().unwrap_or(JValue::Char(0));
            fields.insert("value".to_string(), v);
            Some(ctx.objects.add_local(JObject::Custom {
                class_name: "java/lang/Character".to_string(),
                fields,
            }))
        }
        ("java/lang/Short", "valueOf") => {
            let mut fields = HashMap::new();
            let v = args.first().cloned().unwrap_or(JValue::Short(0));
            fields.insert("value".to_string(), v);
            Some(ctx.objects.add_local(JObject::Custom {
                class_name: "java/lang/Short".to_string(),
                fields,
            }))
        }
        ("java/lang/Integer", "valueOf") => {
            let mut fields = HashMap::new();
            let v = args.first().cloned().unwrap_or(JValue::Int(0));
            fields.insert("value".to_string(), v);
            Some(ctx.objects.add_local(JObject::Custom {
                class_name: "java/lang/Integer".to_string(),
                fields,
            }))
        }
        ("java/lang/Long", "valueOf") => {
            let mut fields = HashMap::new();
            let v = args.first().cloned().unwrap_or(JValue::Long(0));
            fields.insert("value".to_string(), v);
            Some(ctx.objects.add_local(JObject::Custom {
                class_name: "java/lang/Long".to_string(),
                fields,
            }))
        }
        ("java/lang/Float", "valueOf") => {
            let mut fields = HashMap::new();
            let v = args.first().cloned().unwrap_or(JValue::Float(0.0));
            fields.insert("value".to_string(), v);
            Some(ctx.objects.add_local(JObject::Custom {
                class_name: "java/lang/Float".to_string(),
                fields,
            }))
        }
        ("java/lang/Double", "valueOf") => {
            let mut fields = HashMap::new();
            let v = args.first().cloned().unwrap_or(JValue::Double(0.0));
            fields.insert("value".to_string(), v);
            Some(ctx.objects.add_local(JObject::Custom {
                class_name: "java/lang/Double".to_string(),
                fields,
            }))
        }
        _ => None,
    }
}

/// 尝试匹配内置高频 JDK / Kotlin 类的 `NewObject` 构造（命中返回 `Some`）
///
/// 供 `JsJniHandler::new_object` 按优先级 `专属 Hook > 内置模型 > onUnhandled > 兜底 Custom` 分发，
/// 避免 `onUnhandled` 抢先拦截 `StringBuilder` / `String` / `ArrayList` / `HashMap` 等基础类构造。
pub fn try_default_new_object(
    ctx: &mut JniContext<'_>,
    class_name: &str,
    method: &MethodDesc,
    args: &[JValue],
) -> Option<JObjectRef> {
    if class_name == "java/lang/String" {
        if method.sig.starts_with("([BII") {
            let bytes = args
                .first()
                .and_then(|v| v.as_object())
                .and_then(|r| match ctx.objects.get(r) {
                    Some(JObject::ByteArray(b)) => Some(b.clone()),
                    _ => None,
                })
                .unwrap_or_default();
            let offset = args.get(1).and_then(|v| v.as_int()).unwrap_or(0).max(0) as usize;
            let count = args.get(2).and_then(|v| v.as_int()).unwrap_or(0).max(0) as usize;
            let end = offset.saturating_add(count).min(bytes.len());
            let slice = if offset <= end {
                &bytes[offset..end]
            } else {
                &[]
            };
            return Some(
                ctx.objects
                    .add_string(String::from_utf8_lossy(slice).into_owned()),
            );
        }
        if method.sig.starts_with("([B") {
            let bytes = args
                .first()
                .and_then(|v| v.as_object())
                .and_then(|r| match ctx.objects.get(r) {
                    Some(JObject::ByteArray(b)) => Some(b.clone()),
                    _ => None,
                })
                .unwrap_or_default();
            return Some(
                ctx.objects
                    .add_string(String::from_utf8_lossy(&bytes).into_owned()),
            );
        }
        if method.sig == "(Ljava/lang/String;)V"
            || method.sig == "(Ljava/lang/StringBuilder;)V"
            || method.sig == "(Ljava/lang/StringBuffer;)V"
        {
            let s = args
                .first()
                .map(|v| jvalue_to_java_string(ctx, v))
                .unwrap_or_default();
            return Some(ctx.objects.add_string(s));
        }
        if method.sig == "()V" {
            return Some(ctx.objects.add_string(""));
        }
        if method.sig.starts_with("([CII") {
            let chars = args
                .first()
                .and_then(|v| v.as_object())
                .and_then(|r| ctx.objects.get_chars(r))
                .map(|c| c.to_vec())
                .unwrap_or_default();
            let offset = args.get(1).and_then(|v| v.as_int()).unwrap_or(0).max(0) as usize;
            let count = args.get(2).and_then(|v| v.as_int()).unwrap_or(0).max(0) as usize;
            let end = offset.saturating_add(count).min(chars.len());
            let slice = if offset <= end {
                &chars[offset..end]
            } else {
                &[]
            };
            return Some(ctx.objects.add_string(String::from_utf16_lossy(slice)));
        }
        if method.sig.starts_with("([C") {
            let chars = args
                .first()
                .and_then(|v| v.as_object())
                .and_then(|r| ctx.objects.get_chars(r))
                .map(|c| c.to_vec())
                .unwrap_or_default();
            return Some(ctx.objects.add_string(String::from_utf16_lossy(&chars)));
        }
    }
    if matches!(
        class_name,
        "java/lang/StringBuilder" | "java/lang/StringBuffer"
    ) {
        let units = if method.sig == "(Ljava/lang/String;)V"
            || method.sig == "(Ljava/lang/CharSequence;)V"
        {
            args.first()
                .map(|v| jvalue_to_utf16_units(ctx, v))
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        return Some(ctx.objects.add_local(JObject::StringBuilder {
            class_name: class_name.to_string(),
            units,
        }));
    }
    if matches!(
        class_name,
        "java/util/ArrayList"
            | "java/util/LinkedList"
            | "java/util/Vector"
            | "java/util/HashSet"
            | "java/util/LinkedHashSet"
    ) {
        return Some(ctx.objects.add_local(JObject::List {
            class_name: class_name.to_string(),
            items: Vec::new(),
        }));
    }
    if matches!(
        class_name,
        "java/util/HashMap" | "java/util/LinkedHashMap" | "java/util/TreeMap"
    ) {
        return Some(ctx.objects.add_local(JObject::Map {
            class_name: class_name.to_string(),
            entries: Vec::new(),
        }));
    }
    if class_name == "java/util/Date" {
        let ms = args
            .first()
            .and_then(|v| match *v {
                JValue::Long(ms) => Some(ms),
                _ => None,
            })
            .unwrap_or_else(|| (jni_clock_realtime_ns() / 1_000_000) as i64);
        let mut fields = HashMap::new();
        fields.insert("time".to_string(), JValue::Long(ms));
        return Some(ctx.objects.add_local(JObject::Custom {
            class_name: class_name.to_string(),
            fields,
        }));
    }
    if class_name == "kotlin/Pair" {
        let mut fields = HashMap::new();
        if let Some(first) = args.first().copied() {
            fields.insert("first".to_string(), first);
        }
        if let Some(second) = args.get(1).copied() {
            fields.insert("second".to_string(), second);
        }
        return Some(ctx.objects.add_local(JObject::Custom {
            class_name: class_name.to_string(),
            fields,
        }));
    }
    if class_name == "kotlin/Triple" {
        let mut fields = HashMap::new();
        if let Some(first) = args.first().copied() {
            fields.insert("first".to_string(), first);
        }
        if let Some(second) = args.get(1).copied() {
            fields.insert("second".to_string(), second);
        }
        if let Some(third) = args.get(2).copied() {
            fields.insert("third".to_string(), third);
        }
        return Some(ctx.objects.add_local(JObject::Custom {
            class_name: class_name.to_string(),
            fields,
        }));
    }
    if class_name == "kotlin/InitializedLazyImpl" {
        let mut fields = HashMap::new();
        if let Some(val) = args.first().copied() {
            fields.insert("value".to_string(), val);
        }
        return Some(ctx.objects.add_local(JObject::Custom {
            class_name: class_name.to_string(),
            fields,
        }));
    }
    if class_name == "java/util/Random" {
        let seed = args
            .first()
            .and_then(|v| v.as_long())
            .map(|s| ((s as u64) ^ 0x5DEE_CE66D) & ((1u64 << 48) - 1))
            .unwrap_or(0x0000_1234_ABCD_330E);
        let mut fields = HashMap::new();
        fields.insert("seed".to_string(), JValue::Long(seed as i64));
        return Some(ctx.objects.add_local(JObject::Custom {
            class_name: class_name.to_string(),
            fields,
        }));
    }
    if matches!(
        class_name,
        "java/lang/Boolean"
            | "java/lang/Byte"
            | "java/lang/Character"
            | "java/lang/Short"
            | "java/lang/Integer"
            | "java/lang/Long"
            | "java/lang/Float"
            | "java/lang/Double"
    ) {
        let mut fields = HashMap::new();
        if let Some(v) = args.first().cloned() {
            fields.insert("value".to_string(), v);
        }
        return Some(ctx.objects.add_local(JObject::Custom {
            class_name: class_name.to_string(),
            fields,
        }));
    }
    None
}

/// 内置高频 `NewObject` 默认分发（支持 `java/lang/String`/`StringBuilder`/`ArrayList`/`HashMap` 等构造）
pub fn default_new_object(
    ctx: &mut JniContext<'_>,
    class_name: &str,
    method: &MethodDesc,
    args: &[JValue],
) -> JObjectRef {
    if let Some(r) = try_default_new_object(ctx, class_name, method, args) {
        return r;
    }
    ctx.objects.add_local(JObject::Custom {
        class_name: class_name.to_string(),
        fields: Default::default(),
    })
}
