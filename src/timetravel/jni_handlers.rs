use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use crate::jni::handler::{DefaultJniHandler, JniContext, JniHandler};
use crate::jni::types::{FieldDesc, JObjectRef, JValue, MethodDesc};
use crate::os::vfs::BufferTransfer;

use super::event_bus::EventLogBus;

// ============================================================================
// JNI 录制 / 离线确定性回放包装器
// ============================================================================

pub(crate) type SharedJniHandlerSlot = Rc<RefCell<Option<Box<dyn JniHandler>>>>;

/// 录制模式 `JniHandler` 包装器：透传调用原业务 Handler，同时把返回值与 `ObjectTableDelta` 写入事件总线
pub(crate) struct RecordJniHandler {
    inner: SharedJniHandlerSlot,
    bus: Arc<EventLogBus>,
}

impl RecordJniHandler {
    pub fn new(inner: SharedJniHandlerSlot, bus: Arc<EventLogBus>) -> Self {
        Self { inner, bus }
    }

    fn record_call<R>(
        &mut self,
        ctx: &mut JniContext<'_>,
        to_jval: impl FnOnce(&R) -> JValue,
        default_val: R,
        f: impl FnOnce(&mut dyn JniHandler, &mut JniContext<'_>) -> R,
    ) -> R {
        let before = ctx.objects.clone();
        let ret = {
            let mut slot = self.inner.borrow_mut();
            if let Some(h) = slot.as_deref_mut() {
                f(h, ctx)
            } else {
                default_val
            }
        };
        let delta = ctx.objects.diff_since(&before);
        self.bus.record_jni_callback(to_jval(&ret), delta);
        ret
    }

    /// 静态字段读取专用录制：当未命中显式 Hook 且返回零/默认空值时录为 `JValue::Void`，
    /// 供离线回放区分“显式返回 0/false/null”与“未命中需跌落 DEX/Build/onUnhandled”。
    fn record_static_field_call<R>(
        &mut self,
        ctx: &mut JniContext<'_>,
        to_jval: impl FnOnce(&R) -> JValue,
        is_default: impl FnOnce(&R) -> bool,
        default_val: R,
        f: impl FnOnce(&mut dyn JniHandler, &mut JniContext<'_>) -> R,
    ) -> R {
        let before = ctx.objects.clone();
        let ret = {
            let mut slot = self.inner.borrow_mut();
            if let Some(h) = slot.as_deref_mut() {
                f(h, ctx)
            } else {
                default_val
            }
        };
        let explicit_hit = crate::jni::env::peek_last_jni_hook_id().is_some();
        let recorded = if !explicit_hit && is_default(&ret) {
            JValue::Void
        } else {
            to_jval(&ret)
        };
        let delta = ctx.objects.diff_since(&before);
        self.bus.record_jni_callback(recorded, delta);
        ret
    }
}

impl JniHandler for RecordJniHandler {
    fn find_class(&mut self, ctx: &mut JniContext<'_>, name: &str) -> JObjectRef {
        self.record_call(
            ctx,
            |&r| JValue::Object(r),
            JObjectRef::NULL,
            |h, c| h.find_class(c, name),
        )
    }
    fn call_object_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> JObjectRef {
        self.record_call(
            ctx,
            |&r| JValue::Object(r),
            JObjectRef::NULL,
            |h, c| h.call_object_method(c, obj, method, args),
        )
    }
    fn call_static_object_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> JObjectRef {
        self.record_call(
            ctx,
            |&r| JValue::Object(r),
            JObjectRef::NULL,
            |h, c| h.call_static_object_method(c, class_name, method, args),
        )
    }
    fn call_int_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i32 {
        self.record_call(
            ctx,
            |&v| JValue::Int(v),
            0,
            |h, c| h.call_int_method(c, obj, method, args),
        )
    }
    fn call_long_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i64 {
        self.record_call(
            ctx,
            |&v| JValue::Long(v),
            0,
            |h, c| h.call_long_method(c, obj, method, args),
        )
    }
    fn call_boolean_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> bool {
        self.record_call(
            ctx,
            |&v| JValue::Boolean(v),
            false,
            |h, c| h.call_boolean_method(c, obj, method, args),
        )
    }
    fn call_void_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) {
        self.record_call(
            ctx,
            |_| JValue::Void,
            (),
            |h, c| h.call_void_method(c, obj, method, args),
        )
    }
    fn get_object_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> JObjectRef {
        self.record_call(
            ctx,
            |&r| JValue::Object(r),
            JObjectRef::NULL,
            |h, c| h.get_object_field(c, obj, field),
        )
    }
    fn get_static_object_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> JObjectRef {
        self.record_static_field_call(
            ctx,
            |&r| JValue::Object(r),
            |r| r.is_null(),
            JObjectRef::NULL,
            |h, c| h.get_static_object_field(c, class_name, field),
        )
    }
    fn new_object(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> JObjectRef {
        self.record_call(
            ctx,
            |&r| JValue::Object(r),
            JObjectRef::NULL,
            |h, c| h.new_object(c, class_name, method, args),
        )
    }
    fn call_static_boolean_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> bool {
        self.record_call(
            ctx,
            |&v| JValue::Boolean(v),
            false,
            |h, c| h.call_static_boolean_method(c, class_name, method, args),
        )
    }
    fn call_static_int_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i32 {
        self.record_call(
            ctx,
            |&v| JValue::Int(v),
            0,
            |h, c| h.call_static_int_method(c, class_name, method, args),
        )
    }
    fn call_static_long_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i64 {
        self.record_call(
            ctx,
            |&v| JValue::Long(v),
            0,
            |h, c| h.call_static_long_method(c, class_name, method, args),
        )
    }
    fn call_static_void_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) {
        self.record_call(
            ctx,
            |_| JValue::Void,
            (),
            |h, c| h.call_static_void_method(c, class_name, method, args),
        )
    }
    fn get_boolean_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> bool {
        self.record_call(
            ctx,
            |&v| JValue::Boolean(v),
            false,
            |h, c| h.get_boolean_field(c, obj, field),
        )
    }
    fn get_int_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> i32 {
        self.record_call(
            ctx,
            |&v| JValue::Int(v),
            0,
            |h, c| h.get_int_field(c, obj, field),
        )
    }
    fn get_long_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> i64 {
        self.record_call(
            ctx,
            |&v| JValue::Long(v),
            0,
            |h, c| h.get_long_field(c, obj, field),
        )
    }
    fn get_static_boolean_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> bool {
        self.record_static_field_call(
            ctx,
            |&v| JValue::Boolean(v),
            |&v| !v,
            false,
            |h, c| h.get_static_boolean_field(c, class_name, field),
        )
    }
    fn get_static_int_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> i32 {
        self.record_static_field_call(
            ctx,
            |&v| JValue::Int(v),
            |&v| v == 0,
            0,
            |h, c| h.get_static_int_field(c, class_name, field),
        )
    }
    fn get_static_long_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> i64 {
        self.record_static_field_call(
            ctx,
            |&v| JValue::Long(v),
            |&v| v == 0,
            0,
            |h, c| h.get_static_long_field(c, class_name, field),
        )
    }
    fn call_byte_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i8 {
        self.record_call(
            ctx,
            |&v| JValue::Byte(v),
            0,
            |h, c| h.call_byte_method(c, obj, method, args),
        )
    }
    fn call_char_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> u16 {
        self.record_call(
            ctx,
            |&v| JValue::Char(v),
            0,
            |h, c| h.call_char_method(c, obj, method, args),
        )
    }
    fn call_short_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i16 {
        self.record_call(
            ctx,
            |&v| JValue::Short(v),
            0,
            |h, c| h.call_short_method(c, obj, method, args),
        )
    }
    fn call_float_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> f32 {
        self.record_call(
            ctx,
            |&v| JValue::Float(v),
            0.0,
            |h, c| h.call_float_method(c, obj, method, args),
        )
    }
    fn call_double_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> f64 {
        self.record_call(
            ctx,
            |&v| JValue::Double(v),
            0.0,
            |h, c| h.call_double_method(c, obj, method, args),
        )
    }
    fn call_static_byte_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i8 {
        self.record_call(
            ctx,
            |&v| JValue::Byte(v),
            0,
            |h, c| h.call_static_byte_method(c, class_name, method, args),
        )
    }
    fn call_static_char_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> u16 {
        self.record_call(
            ctx,
            |&v| JValue::Char(v),
            0,
            |h, c| h.call_static_char_method(c, class_name, method, args),
        )
    }
    fn call_static_short_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i16 {
        self.record_call(
            ctx,
            |&v| JValue::Short(v),
            0,
            |h, c| h.call_static_short_method(c, class_name, method, args),
        )
    }
    fn call_static_float_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> f32 {
        self.record_call(
            ctx,
            |&v| JValue::Float(v),
            0.0,
            |h, c| h.call_static_float_method(c, class_name, method, args),
        )
    }
    fn call_static_double_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> f64 {
        self.record_call(
            ctx,
            |&v| JValue::Double(v),
            0.0,
            |h, c| h.call_static_double_method(c, class_name, method, args),
        )
    }
    fn get_byte_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> i8 {
        self.record_call(
            ctx,
            |&v| JValue::Byte(v),
            0,
            |h, c| h.get_byte_field(c, obj, field),
        )
    }
    fn get_char_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> u16 {
        self.record_call(
            ctx,
            |&v| JValue::Char(v),
            0,
            |h, c| h.get_char_field(c, obj, field),
        )
    }
    fn get_short_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> i16 {
        self.record_call(
            ctx,
            |&v| JValue::Short(v),
            0,
            |h, c| h.get_short_field(c, obj, field),
        )
    }
    fn get_float_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> f32 {
        self.record_call(
            ctx,
            |&v| JValue::Float(v),
            0.0,
            |h, c| h.get_float_field(c, obj, field),
        )
    }
    fn get_double_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> f64 {
        self.record_call(
            ctx,
            |&v| JValue::Double(v),
            0.0,
            |h, c| h.get_double_field(c, obj, field),
        )
    }
    fn set_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: JValue,
    ) {
        self.record_call(
            ctx,
            |_| JValue::Void,
            (),
            |h, c| h.set_field(c, obj, field, value),
        )
    }
    fn get_static_byte_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> i8 {
        self.record_static_field_call(
            ctx,
            |&v| JValue::Byte(v),
            |&v| v == 0,
            0,
            |h, c| h.get_static_byte_field(c, class_name, field),
        )
    }
    fn get_static_char_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> u16 {
        self.record_static_field_call(
            ctx,
            |&v| JValue::Char(v),
            |&v| v == 0,
            0,
            |h, c| h.get_static_char_field(c, class_name, field),
        )
    }
    fn get_static_short_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> i16 {
        self.record_static_field_call(
            ctx,
            |&v| JValue::Short(v),
            |&v| v == 0,
            0,
            |h, c| h.get_static_short_field(c, class_name, field),
        )
    }
    fn get_static_float_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> f32 {
        self.record_static_field_call(
            ctx,
            |&v| JValue::Float(v),
            |&v| v.to_bits() == 0,
            0.0,
            |h, c| h.get_static_float_field(c, class_name, field),
        )
    }
    fn get_static_double_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> f64 {
        self.record_static_field_call(
            ctx,
            |&v| JValue::Double(v),
            |&v| v.to_bits() == 0,
            0.0,
            |h, c| h.get_static_double_field(c, class_name, field),
        )
    }
    fn set_static_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: JValue,
    ) {
        self.record_call(
            ctx,
            |_| JValue::Void,
            (),
            |h, c| h.set_static_field(c, class_name, field, value),
        )
    }
    fn on_unhandled_static_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        kind: &str,
        class_name: &str,
        field: &FieldDesc,
    ) -> Option<JValue> {
        self.record_call(
            ctx,
            |opt| opt.unwrap_or(JValue::Void),
            None,
            |h, c| h.on_unhandled_static_field(c, kind, class_name, field),
        )
    }
    fn set_object_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: JObjectRef,
    ) {
        self.record_call(
            ctx,
            |_| JValue::Void,
            (),
            |h, c| h.set_object_field(c, obj, field, value),
        )
    }
    fn set_boolean_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: bool,
    ) {
        self.record_call(
            ctx,
            |_| JValue::Void,
            (),
            |h, c| h.set_boolean_field(c, obj, field, value),
        )
    }
    fn set_byte_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: i8,
    ) {
        self.record_call(
            ctx,
            |_| JValue::Void,
            (),
            |h, c| h.set_byte_field(c, obj, field, value),
        )
    }
    fn set_char_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: u16,
    ) {
        self.record_call(
            ctx,
            |_| JValue::Void,
            (),
            |h, c| h.set_char_field(c, obj, field, value),
        )
    }
    fn set_short_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: i16,
    ) {
        self.record_call(
            ctx,
            |_| JValue::Void,
            (),
            |h, c| h.set_short_field(c, obj, field, value),
        )
    }
    fn set_int_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: i32,
    ) {
        self.record_call(
            ctx,
            |_| JValue::Void,
            (),
            |h, c| h.set_int_field(c, obj, field, value),
        )
    }
    fn set_long_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: i64,
    ) {
        self.record_call(
            ctx,
            |_| JValue::Void,
            (),
            |h, c| h.set_long_field(c, obj, field, value),
        )
    }
    fn set_float_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: f32,
    ) {
        self.record_call(
            ctx,
            |_| JValue::Void,
            (),
            |h, c| h.set_float_field(c, obj, field, value),
        )
    }
    fn set_double_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: f64,
    ) {
        self.record_call(
            ctx,
            |_| JValue::Void,
            (),
            |h, c| h.set_double_field(c, obj, field, value),
        )
    }
    fn set_static_object_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: JObjectRef,
    ) {
        self.record_call(
            ctx,
            |_| JValue::Void,
            (),
            |h, c| h.set_static_object_field(c, class_name, field, value),
        )
    }
    fn set_static_boolean_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: bool,
    ) {
        self.record_call(
            ctx,
            |_| JValue::Void,
            (),
            |h, c| h.set_static_boolean_field(c, class_name, field, value),
        )
    }
    fn set_static_byte_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: i8,
    ) {
        self.record_call(
            ctx,
            |_| JValue::Void,
            (),
            |h, c| h.set_static_byte_field(c, class_name, field, value),
        )
    }
    fn set_static_char_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: u16,
    ) {
        self.record_call(
            ctx,
            |_| JValue::Void,
            (),
            |h, c| h.set_static_char_field(c, class_name, field, value),
        )
    }
    fn set_static_short_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: i16,
    ) {
        self.record_call(
            ctx,
            |_| JValue::Void,
            (),
            |h, c| h.set_static_short_field(c, class_name, field, value),
        )
    }
    fn set_static_int_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: i32,
    ) {
        self.record_call(
            ctx,
            |_| JValue::Void,
            (),
            |h, c| h.set_static_int_field(c, class_name, field, value),
        )
    }
    fn set_static_long_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: i64,
    ) {
        self.record_call(
            ctx,
            |_| JValue::Void,
            (),
            |h, c| h.set_static_long_field(c, class_name, field, value),
        )
    }
    fn set_static_float_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: f32,
    ) {
        self.record_call(
            ctx,
            |_| JValue::Void,
            (),
            |h, c| h.set_static_float_field(c, class_name, field, value),
        )
    }
    fn set_static_double_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: f64,
    ) {
        self.record_call(
            ctx,
            |_| JValue::Void,
            (),
            |h, c| h.set_static_double_field(c, class_name, field, value),
        )
    }
    fn call_nonvirtual_object_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> JObjectRef {
        self.record_call(
            ctx,
            |&r| JValue::Object(r),
            JObjectRef::NULL,
            |h, c| h.call_nonvirtual_object_method(c, obj, class_name, method, args),
        )
    }
    fn call_nonvirtual_boolean_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> bool {
        self.record_call(
            ctx,
            |&v| JValue::Boolean(v),
            false,
            |h, c| h.call_nonvirtual_boolean_method(c, obj, class_name, method, args),
        )
    }
    fn call_nonvirtual_byte_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i8 {
        self.record_call(
            ctx,
            |&v| JValue::Byte(v),
            0,
            |h, c| h.call_nonvirtual_byte_method(c, obj, class_name, method, args),
        )
    }
    fn call_nonvirtual_char_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> u16 {
        self.record_call(
            ctx,
            |&v| JValue::Char(v),
            0,
            |h, c| h.call_nonvirtual_char_method(c, obj, class_name, method, args),
        )
    }
    fn call_nonvirtual_short_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i16 {
        self.record_call(
            ctx,
            |&v| JValue::Short(v),
            0,
            |h, c| h.call_nonvirtual_short_method(c, obj, class_name, method, args),
        )
    }
    fn call_nonvirtual_int_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i32 {
        self.record_call(
            ctx,
            |&v| JValue::Int(v),
            0,
            |h, c| h.call_nonvirtual_int_method(c, obj, class_name, method, args),
        )
    }
    fn call_nonvirtual_long_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i64 {
        self.record_call(
            ctx,
            |&v| JValue::Long(v),
            0,
            |h, c| h.call_nonvirtual_long_method(c, obj, class_name, method, args),
        )
    }
    fn call_nonvirtual_float_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> f32 {
        self.record_call(
            ctx,
            |&v| JValue::Float(v),
            0.0,
            |h, c| h.call_nonvirtual_float_method(c, obj, class_name, method, args),
        )
    }
    fn call_nonvirtual_double_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> f64 {
        self.record_call(
            ctx,
            |&v| JValue::Double(v),
            0.0,
            |h, c| h.call_nonvirtual_double_method(c, obj, class_name, method, args),
        )
    }
    fn call_nonvirtual_void_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) {
        self.record_call(
            ctx,
            |_| JValue::Void,
            (),
            |h, c| h.call_nonvirtual_void_method(c, obj, class_name, method, args),
        )
    }
    fn is_instance_of(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        class_name: &str,
    ) -> Option<bool> {
        self.record_call(
            ctx,
            |opt| opt.map(JValue::Boolean).unwrap_or(JValue::Void),
            None,
            |h, c| h.is_instance_of(c, obj, class_name),
        )
    }
    fn is_assignable_from(
        &mut self,
        ctx: &mut JniContext<'_>,
        sub: &str,
        sup: &str,
    ) -> Option<bool> {
        self.record_call(
            ctx,
            |opt| opt.map(JValue::Boolean).unwrap_or(JValue::Void),
            None,
            |h, c| h.is_assignable_from(c, sub, sup),
        )
    }
    fn get_superclass(&mut self, ctx: &mut JniContext<'_>, class_name: &str) -> Option<JObjectRef> {
        self.record_call(
            ctx,
            |opt| opt.map(JValue::Object).unwrap_or(JValue::Void),
            None,
            |h, c| h.get_superclass(c, class_name),
        )
    }
    fn on_array_modified(&mut self, ctx: &mut JniContext<'_>, arr: JObjectRef) {
        self.record_call(
            ctx,
            |_| JValue::Void,
            (),
            |h, c| h.on_array_modified(c, arr),
        )
    }
    fn on_buffer_transfer(&mut self, ctx: &mut JniContext<'_>, transfer: &BufferTransfer<'_>) {
        let mut slot = self.inner.borrow_mut();
        if let Some(h) = slot.as_deref_mut() {
            h.on_buffer_transfer(ctx, transfer);
        }
    }
}

/// 离线回放模式 `JniHandler`：从 `EventLogBus` 按序弹出录制到的 `ObjectTableDelta` 与返回值；
/// 当切换到 Live Fork 模式时自动回退至 `DefaultJniHandler`。
pub(super) struct ReplayJniHandler {
    bus: Arc<EventLogBus>,
    fallback: DefaultJniHandler,
}

impl ReplayJniHandler {
    pub(super) fn new(bus: Arc<EventLogBus>) -> Self {
        Self {
            bus,
            fallback: DefaultJniHandler,
        }
    }

    fn replay_or<R>(
        &mut self,
        ctx: &mut JniContext<'_>,
        extract: impl FnOnce(JValue) -> R,
        fallback_fn: impl FnOnce(&mut DefaultJniHandler, &mut JniContext<'_>) -> R,
    ) -> R {
        if let Some((ret, delta)) = self.bus.replay_jni_callback() {
            ctx.objects.apply_delta(&delta);
            extract(ret)
        } else {
            fallback_fn(&mut self.fallback, ctx)
        }
    }

    /// 静态字段读取专用回放：若录制值为 `JValue::Void` 表示录制期未命中显式 Hook，
    /// 清空 `LAST_JNI_HOOK_ID` 并返默认值以走相同的 DEX/Build/onUnhandled 分支；
    /// 否则恢复 `LAST_JNI_HOOK_ID = Some(u64::MAX)`，确保显式返回 `0/false/null` 时不发生事件流偏移。
    fn replay_static_field_or<R>(
        &mut self,
        ctx: &mut JniContext<'_>,
        default_val: R,
        extract: impl FnOnce(JValue) -> R,
        fallback_fn: impl FnOnce(&mut DefaultJniHandler, &mut JniContext<'_>) -> R,
    ) -> R {
        if let Some((ret, delta)) = self.bus.replay_jni_callback() {
            ctx.objects.apply_delta(&delta);
            if matches!(ret, JValue::Void) {
                crate::jni::env::set_last_jni_hook_id(None);
                default_val
            } else {
                crate::jni::env::set_last_jni_hook_id(Some(u64::MAX));
                extract(ret)
            }
        } else {
            fallback_fn(&mut self.fallback, ctx)
        }
    }
}

impl JniHandler for ReplayJniHandler {
    fn find_class(&mut self, ctx: &mut JniContext<'_>, name: &str) -> JObjectRef {
        self.replay_or(
            ctx,
            |v| v.as_object().unwrap_or(JObjectRef::NULL),
            |f, c| f.find_class(c, name),
        )
    }
    fn call_object_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> JObjectRef {
        self.replay_or(
            ctx,
            |v| v.as_object().unwrap_or(JObjectRef::NULL),
            |f, c| f.call_object_method(c, obj, method, args),
        )
    }
    fn call_static_object_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> JObjectRef {
        self.replay_or(
            ctx,
            |v| v.as_object().unwrap_or(JObjectRef::NULL),
            |f, c| f.call_static_object_method(c, class_name, method, args),
        )
    }
    fn call_int_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i32 {
        self.replay_or(
            ctx,
            |v| v.as_int().unwrap_or(0),
            |f, c| f.call_int_method(c, obj, method, args),
        )
    }
    fn call_long_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i64 {
        self.replay_or(
            ctx,
            |v| v.as_long().unwrap_or(0),
            |f, c| f.call_long_method(c, obj, method, args),
        )
    }
    fn call_boolean_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> bool {
        self.replay_or(
            ctx,
            |v| matches!(v, JValue::Boolean(true)),
            |f, c| f.call_boolean_method(c, obj, method, args),
        )
    }
    fn call_void_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) {
        self.replay_or(ctx, |_| (), |f, c| f.call_void_method(c, obj, method, args))
    }
    fn get_object_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> JObjectRef {
        self.replay_or(
            ctx,
            |v| v.as_object().unwrap_or(JObjectRef::NULL),
            |f, c| f.get_object_field(c, obj, field),
        )
    }
    fn get_static_object_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> JObjectRef {
        self.replay_static_field_or(
            ctx,
            JObjectRef::NULL,
            |v| v.as_object().unwrap_or(JObjectRef::NULL),
            |f, c| f.get_static_object_field(c, class_name, field),
        )
    }
    fn new_object(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> JObjectRef {
        self.replay_or(
            ctx,
            |v| v.as_object().unwrap_or(JObjectRef::NULL),
            |f, c| f.new_object(c, class_name, method, args),
        )
    }
    fn call_static_boolean_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> bool {
        self.replay_or(
            ctx,
            |v| matches!(v, JValue::Boolean(true)),
            |f, c| f.call_static_boolean_method(c, class_name, method, args),
        )
    }
    fn call_static_int_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i32 {
        self.replay_or(
            ctx,
            |v| v.as_int().unwrap_or(0),
            |f, c| f.call_static_int_method(c, class_name, method, args),
        )
    }
    fn call_static_long_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i64 {
        self.replay_or(
            ctx,
            |v| v.as_long().unwrap_or(0),
            |f, c| f.call_static_long_method(c, class_name, method, args),
        )
    }
    fn call_static_void_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) {
        self.replay_or(
            ctx,
            |_| (),
            |f, c| f.call_static_void_method(c, class_name, method, args),
        )
    }
    fn get_boolean_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> bool {
        self.replay_or(
            ctx,
            |v| matches!(v, JValue::Boolean(true)),
            |f, c| f.get_boolean_field(c, obj, field),
        )
    }
    fn get_int_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> i32 {
        self.replay_or(
            ctx,
            |v| v.as_int().unwrap_or(0),
            |f, c| f.get_int_field(c, obj, field),
        )
    }
    fn get_long_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> i64 {
        self.replay_or(
            ctx,
            |v| v.as_long().unwrap_or(0),
            |f, c| f.get_long_field(c, obj, field),
        )
    }
    fn get_static_boolean_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> bool {
        self.replay_static_field_or(
            ctx,
            false,
            |v| matches!(v, JValue::Boolean(true)),
            |f, c| f.get_static_boolean_field(c, class_name, field),
        )
    }
    fn get_static_int_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> i32 {
        self.replay_static_field_or(
            ctx,
            0,
            |v| v.as_int().unwrap_or(0),
            |f, c| f.get_static_int_field(c, class_name, field),
        )
    }
    fn get_static_long_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> i64 {
        self.replay_static_field_or(
            ctx,
            0,
            |v| v.as_long().unwrap_or(0),
            |f, c| f.get_static_long_field(c, class_name, field),
        )
    }
    fn call_byte_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i8 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Byte(b) => b,
                _ => 0,
            },
            |f, c| f.call_byte_method(c, obj, method, args),
        )
    }
    fn call_char_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> u16 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Char(ch) => ch,
                _ => 0,
            },
            |f, c| f.call_char_method(c, obj, method, args),
        )
    }
    fn call_short_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i16 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Short(s) => s,
                _ => 0,
            },
            |f, c| f.call_short_method(c, obj, method, args),
        )
    }
    fn call_float_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> f32 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Float(fv) => fv,
                _ => 0.0,
            },
            |f, c| f.call_float_method(c, obj, method, args),
        )
    }
    fn call_double_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> f64 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Double(dv) => dv,
                _ => 0.0,
            },
            |f, c| f.call_double_method(c, obj, method, args),
        )
    }
    fn call_static_byte_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i8 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Byte(b) => b,
                _ => 0,
            },
            |f, c| f.call_static_byte_method(c, class_name, method, args),
        )
    }
    fn call_static_char_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> u16 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Char(ch) => ch,
                _ => 0,
            },
            |f, c| f.call_static_char_method(c, class_name, method, args),
        )
    }
    fn call_static_short_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i16 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Short(s) => s,
                _ => 0,
            },
            |f, c| f.call_static_short_method(c, class_name, method, args),
        )
    }
    fn call_static_float_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> f32 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Float(fv) => fv,
                _ => 0.0,
            },
            |f, c| f.call_static_float_method(c, class_name, method, args),
        )
    }
    fn call_static_double_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> f64 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Double(dv) => dv,
                _ => 0.0,
            },
            |f, c| f.call_static_double_method(c, class_name, method, args),
        )
    }
    fn get_byte_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> i8 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Byte(b) => b,
                _ => 0,
            },
            |f, c| f.get_byte_field(c, obj, field),
        )
    }
    fn get_char_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> u16 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Char(ch) => ch,
                _ => 0,
            },
            |f, c| f.get_char_field(c, obj, field),
        )
    }
    fn get_short_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> i16 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Short(s) => s,
                _ => 0,
            },
            |f, c| f.get_short_field(c, obj, field),
        )
    }
    fn get_float_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> f32 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Float(fv) => fv,
                _ => 0.0,
            },
            |f, c| f.get_float_field(c, obj, field),
        )
    }
    fn get_double_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> f64 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Double(dv) => dv,
                _ => 0.0,
            },
            |f, c| f.get_double_field(c, obj, field),
        )
    }
    fn set_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: JValue,
    ) {
        self.replay_or(ctx, |_| (), |f, c| f.set_field(c, obj, field, value))
    }
    fn get_static_byte_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> i8 {
        self.replay_static_field_or(
            ctx,
            0,
            |v| match v {
                JValue::Byte(b) => b,
                _ => 0,
            },
            |f, c| f.get_static_byte_field(c, class_name, field),
        )
    }
    fn get_static_char_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> u16 {
        self.replay_static_field_or(
            ctx,
            0,
            |v| match v {
                JValue::Char(ch) => ch,
                _ => 0,
            },
            |f, c| f.get_static_char_field(c, class_name, field),
        )
    }
    fn get_static_short_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> i16 {
        self.replay_static_field_or(
            ctx,
            0,
            |v| match v {
                JValue::Short(s) => s,
                _ => 0,
            },
            |f, c| f.get_static_short_field(c, class_name, field),
        )
    }
    fn get_static_float_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> f32 {
        self.replay_static_field_or(
            ctx,
            0.0,
            |v| match v {
                JValue::Float(fv) => fv,
                _ => 0.0,
            },
            |f, c| f.get_static_float_field(c, class_name, field),
        )
    }
    fn get_static_double_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> f64 {
        self.replay_static_field_or(
            ctx,
            0.0,
            |v| match v {
                JValue::Double(dv) => dv,
                _ => 0.0,
            },
            |f, c| f.get_static_double_field(c, class_name, field),
        )
    }
    fn set_static_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: JValue,
    ) {
        self.replay_or(
            ctx,
            |_| (),
            |f, c| f.set_static_field(c, class_name, field, value),
        )
    }
    fn on_unhandled_static_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        kind: &str,
        class_name: &str,
        field: &FieldDesc,
    ) -> Option<JValue> {
        self.replay_or(
            ctx,
            |v| {
                if matches!(v, JValue::Void) {
                    None
                } else {
                    Some(v)
                }
            },
            |f, c| f.on_unhandled_static_field(c, kind, class_name, field),
        )
    }
    fn set_object_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: JObjectRef,
    ) {
        self.replay_or(ctx, |_| (), |f, c| f.set_object_field(c, obj, field, value))
    }
    fn set_boolean_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: bool,
    ) {
        self.replay_or(
            ctx,
            |_| (),
            |f, c| f.set_boolean_field(c, obj, field, value),
        )
    }
    fn set_byte_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: i8,
    ) {
        self.replay_or(ctx, |_| (), |f, c| f.set_byte_field(c, obj, field, value))
    }
    fn set_char_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: u16,
    ) {
        self.replay_or(ctx, |_| (), |f, c| f.set_char_field(c, obj, field, value))
    }
    fn set_short_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: i16,
    ) {
        self.replay_or(ctx, |_| (), |f, c| f.set_short_field(c, obj, field, value))
    }
    fn set_int_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: i32,
    ) {
        self.replay_or(ctx, |_| (), |f, c| f.set_int_field(c, obj, field, value))
    }
    fn set_long_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: i64,
    ) {
        self.replay_or(ctx, |_| (), |f, c| f.set_long_field(c, obj, field, value))
    }
    fn set_float_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: f32,
    ) {
        self.replay_or(ctx, |_| (), |f, c| f.set_float_field(c, obj, field, value))
    }
    fn set_double_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: f64,
    ) {
        self.replay_or(ctx, |_| (), |f, c| f.set_double_field(c, obj, field, value))
    }
    fn set_static_object_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: JObjectRef,
    ) {
        self.replay_or(
            ctx,
            |_| (),
            |f, c| f.set_static_object_field(c, class_name, field, value),
        )
    }
    fn set_static_boolean_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: bool,
    ) {
        self.replay_or(
            ctx,
            |_| (),
            |f, c| f.set_static_boolean_field(c, class_name, field, value),
        )
    }
    fn set_static_byte_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: i8,
    ) {
        self.replay_or(
            ctx,
            |_| (),
            |f, c| f.set_static_byte_field(c, class_name, field, value),
        )
    }
    fn set_static_char_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: u16,
    ) {
        self.replay_or(
            ctx,
            |_| (),
            |f, c| f.set_static_char_field(c, class_name, field, value),
        )
    }
    fn set_static_short_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: i16,
    ) {
        self.replay_or(
            ctx,
            |_| (),
            |f, c| f.set_static_short_field(c, class_name, field, value),
        )
    }
    fn set_static_int_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: i32,
    ) {
        self.replay_or(
            ctx,
            |_| (),
            |f, c| f.set_static_int_field(c, class_name, field, value),
        )
    }
    fn set_static_long_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: i64,
    ) {
        self.replay_or(
            ctx,
            |_| (),
            |f, c| f.set_static_long_field(c, class_name, field, value),
        )
    }
    fn set_static_float_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: f32,
    ) {
        self.replay_or(
            ctx,
            |_| (),
            |f, c| f.set_static_float_field(c, class_name, field, value),
        )
    }
    fn set_static_double_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: f64,
    ) {
        self.replay_or(
            ctx,
            |_| (),
            |f, c| f.set_static_double_field(c, class_name, field, value),
        )
    }
    fn call_nonvirtual_object_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> JObjectRef {
        self.replay_or(
            ctx,
            |v| v.as_object().unwrap_or(JObjectRef::NULL),
            |f, c| f.call_nonvirtual_object_method(c, obj, class_name, method, args),
        )
    }
    fn call_nonvirtual_boolean_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> bool {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Boolean(b) => b,
                _ => false,
            },
            |f, c| f.call_nonvirtual_boolean_method(c, obj, class_name, method, args),
        )
    }
    fn call_nonvirtual_byte_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i8 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Byte(b) => b,
                _ => 0,
            },
            |f, c| f.call_nonvirtual_byte_method(c, obj, class_name, method, args),
        )
    }
    fn call_nonvirtual_char_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> u16 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Char(ch) => ch,
                _ => 0,
            },
            |f, c| f.call_nonvirtual_char_method(c, obj, class_name, method, args),
        )
    }
    fn call_nonvirtual_short_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i16 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Short(s) => s,
                _ => 0,
            },
            |f, c| f.call_nonvirtual_short_method(c, obj, class_name, method, args),
        )
    }
    fn call_nonvirtual_int_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i32 {
        self.replay_or(
            ctx,
            |v| v.as_int().unwrap_or(0),
            |f, c| f.call_nonvirtual_int_method(c, obj, class_name, method, args),
        )
    }
    fn call_nonvirtual_long_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i64 {
        self.replay_or(
            ctx,
            |v| v.as_long().unwrap_or(0),
            |f, c| f.call_nonvirtual_long_method(c, obj, class_name, method, args),
        )
    }
    fn call_nonvirtual_float_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> f32 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Float(fv) => fv,
                _ => 0.0,
            },
            |f, c| f.call_nonvirtual_float_method(c, obj, class_name, method, args),
        )
    }
    fn call_nonvirtual_double_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> f64 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Double(dv) => dv,
                _ => 0.0,
            },
            |f, c| f.call_nonvirtual_double_method(c, obj, class_name, method, args),
        )
    }
    fn call_nonvirtual_void_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) {
        self.replay_or(
            ctx,
            |_| (),
            |f, c| f.call_nonvirtual_void_method(c, obj, class_name, method, args),
        )
    }
    fn is_instance_of(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        class_name: &str,
    ) -> Option<bool> {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Void => None,
                JValue::Boolean(b) => Some(b),
                _ => None,
            },
            |f, c| f.is_instance_of(c, obj, class_name),
        )
    }
    fn is_assignable_from(
        &mut self,
        ctx: &mut JniContext<'_>,
        sub: &str,
        sup: &str,
    ) -> Option<bool> {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Void => None,
                JValue::Boolean(b) => Some(b),
                _ => None,
            },
            |f, c| f.is_assignable_from(c, sub, sup),
        )
    }
    fn get_superclass(&mut self, ctx: &mut JniContext<'_>, class_name: &str) -> Option<JObjectRef> {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Void => None,
                JValue::Object(r) => Some(r),
                _ => None,
            },
            |f, c| f.get_superclass(c, class_name),
        )
    }
    fn on_array_modified(&mut self, ctx: &mut JniContext<'_>, arr: JObjectRef) {
        self.replay_or(ctx, |_| (), |f, c| f.on_array_modified(c, arr))
    }
}
