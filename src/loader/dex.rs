use std::collections::HashMap;
use std::path::Path;

use crate::error::{EmuError, EmuResult};

const NO_INDEX: u32 = 0xFFFF_FFFF;

/// DEX 中解析出的编译期静态字段初值（`static_values_off` / `encoded_array_item`）
#[derive(Debug, Clone, PartialEq)]
pub enum DexValue {
    Null,
    Boolean(bool),
    Byte(i8),
    Short(i16),
    Char(u16),
    Int(i32),
    Long(i64),
    Float(f32),
    Double(f64),
    String(String),
    Type(String),
    Array(Vec<DexValue>),
}

/// DEX 字段描述
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DexFieldInfo {
    pub name: String,
    pub sig: String,
    pub access_flags: u32,
    pub is_static: bool,
}

/// DEX 方法描述
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DexMethodInfo {
    pub name: String,
    pub sig: String,
    pub access_flags: u32,
    pub is_direct: bool,
}

/// 单个类的 DEX 元数据摘要
#[derive(Debug, Clone, Default)]
pub struct DexClassInfo {
    pub name: String,
    pub super_class: Option<String>,
    pub interfaces: Vec<String>,
    pub access_flags: u32,
    pub fields: Vec<DexFieldInfo>,
    pub methods: Vec<DexMethodInfo>,
    pub static_values: HashMap<String, DexValue>,
}

/// 多 DEX 聚合索引（支持 `classes.dex`、`classes2.dex`...）
#[derive(Debug, Clone, Default)]
pub struct DexIndex {
    classes: HashMap<String, DexClassInfo>,
    dex_count: usize,
}

impl DexIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.classes.is_empty()
    }

    pub fn dex_count(&self) -> usize {
        self.dex_count
    }

    pub fn class_count(&self) -> usize {
        self.classes.len()
    }

    pub(crate) fn export_raw(&self) -> (usize, Vec<DexClassInfo>) {
        (self.dex_count, self.classes.values().cloned().collect())
    }

    pub(crate) fn from_raw(dex_count: usize, classes: Vec<DexClassInfo>) -> Self {
        let mut map = HashMap::with_capacity(classes.len());
        for cls in classes {
            map.insert(cls.name.clone(), cls);
        }
        Self {
            classes: map,
            dex_count,
        }
    }

    /// 从磁盘路径解析并合并 `.dex` 文件；若输入为 `.apk`/`.zip`（或含 ZIP 魔数），自动解压并合并全部 `classes*.dex`
    pub fn add_dex_path(&mut self, path: impl AsRef<Path>) -> EmuResult<usize> {
        let path_ref = path.as_ref();
        let bytes = std::fs::read(path_ref)?;
        let is_zip = bytes.starts_with(b"PK\x03\x04")
            || bytes.starts_with(b"PK\x05\x06")
            || path_ref
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("apk") || e.eq_ignore_ascii_case("zip"));
        if is_zip {
            #[cfg(feature = "apk")]
            {
                let entries = extract_dex_entries_from_apk_bytes(&bytes)?;
                if entries.is_empty() {
                    return Err(EmuError::Backend(format!(
                        "APK/ZIP 中未找到任何 classes*.dex: {}",
                        path_ref.display()
                    )));
                }
                let mut total = 0usize;
                for (_, dex_bytes) in entries {
                    total += self.add_dex_bytes(&dex_bytes)?;
                }
                return Ok(total);
            }
            #[cfg(not(feature = "apk"))]
            {
                return Err(EmuError::Backend(format!(
                    "当前构建未启用 apk 特性，无法直接从 APK/ZIP 解压 classes*.dex: {}",
                    path_ref.display()
                )));
            }
        }
        self.add_dex_bytes(&bytes)
    }

    /// 从字节流解析并合并一个 `.dex` 文件，返回本次新增/更新的类数量
    pub fn add_dex_bytes(&mut self, data: &[u8]) -> EmuResult<usize> {
        let parsed = parse_dex_classes(data)?;
        let count = parsed.len();
        for cls in parsed {
            self.classes.insert(cls.name.clone(), cls);
        }
        self.dex_count += 1;
        Ok(count)
    }

    /// 判断类是否存在于已索引的 DEX 中（自动归一化 `.` -> `/`）
    pub fn has_class(&self, class_name: &str) -> bool {
        let norm = normalize_class_name(class_name);
        self.classes.contains_key(&norm)
    }

    /// 获取指定类的完整元数据
    pub fn get_class(&self, class_name: &str) -> Option<&DexClassInfo> {
        let norm = normalize_class_name(class_name);
        self.classes.get(&norm)
    }

    /// 查询类的直接父类名（如 `java/lang/Object`）
    pub fn get_superclass(&self, class_name: &str) -> Option<&str> {
        self.get_class(class_name)?.super_class.as_deref()
    }

    /// 判断 `sub` 是否可赋值给 `sup`（支持父类链与接口检查）
    pub fn is_assignable_from(&self, sub: &str, sup: &str) -> Option<bool> {
        let sub_n = normalize_class_name(sub);
        let sup_n = normalize_class_name(sup);
        if sub_n == sup_n || sup_n == "java/lang/Object" {
            return Some(true);
        }
        if !self.classes.contains_key(&sub_n) {
            return None;
        }
        let mut stack = vec![sub_n];
        let mut visited = std::collections::HashSet::new();
        while let Some(cur) = stack.pop() {
            if !visited.insert(cur.clone()) {
                continue;
            }
            if cur == sup_n {
                return Some(true);
            }
            if let Some(info) = self.classes.get(&cur) {
                if let Some(ref sc) = info.super_class {
                    stack.push(sc.clone());
                }
                for iface in &info.interfaces {
                    stack.push(iface.clone());
                }
            }
        }
        Some(false)
    }

    /// 查询类静态字段的编译期初值（沿父类链回退）
    pub fn get_static_value(&self, class_name: &str, field_name: &str) -> Option<&DexValue> {
        let mut cur = Some(normalize_class_name(class_name));
        let mut hops = 0usize;
        while let Some(name) = cur {
            if hops > 32 {
                break;
            }
            hops += 1;
            let info = self.classes.get(&name)?;
            if let Some(v) = info.static_values.get(field_name) {
                return Some(v);
            }
            cur = info.super_class.clone();
        }
        None
    }

    /// 按前缀列出已索引类名（已排序）
    pub fn list_classes(&self, prefix: Option<&str>) -> Vec<String> {
        let norm_prefix = prefix.map(normalize_class_name);
        let mut out: Vec<String> = self
            .classes
            .keys()
            .filter(|k| match &norm_prefix {
                Some(p) if !p.is_empty() => k.starts_with(p.as_str()),
                _ => true,
            })
            .cloned()
            .collect();
        out.sort();
        out
    }
}

/// 单个从 APK/ZIP 提取的 `.dex` 最大允许解压字节数（128 MiB，防 ZIP 炸弹）
#[cfg(feature = "apk")]
const MAX_APK_DEX_ENTRY_BYTES: u64 = 128 * 1024 * 1024;
/// 单次 `extract_dex_entries_from_apk_bytes` 累计最大解压字节数（512 MiB）
#[cfg(feature = "apk")]
const MAX_APK_DEX_TOTAL_BYTES: usize = 512 * 1024 * 1024;

/// 严格匹配 Android Multidex 顶层文件名：`classes.dex` 或 `classes<digits>.dex`
#[cfg(feature = "apk")]
fn is_android_multidex_name(name: &str) -> bool {
    if name.contains('/') {
        return false;
    }
    let Some(mid) = name
        .strip_prefix("classes")
        .and_then(|s| s.strip_suffix(".dex"))
    else {
        return false;
    };
    mid.is_empty() || mid.bytes().all(|b| b.is_ascii_digit())
}

/// 从 APK/ZIP 字节流中按自然顺序（`classes.dex`, `classes2.dex`, ..., `classes10.dex`）仅提取顶层 `classes*.dex`
#[cfg(feature = "apk")]
pub fn extract_dex_entries_from_apk_bytes(raw_zip: &[u8]) -> EmuResult<Vec<(String, Vec<u8>)>> {
    use std::io::{Cursor, Read};
    use zip::ZipArchive;

    let mut archive = ZipArchive::new(Cursor::new(raw_zip))
        .map_err(|e| EmuError::InvalidElf(format!("解析 APK/ZIP 提取 DEX 失败: {e}")))?;
    let mut out: Vec<(String, Vec<u8>)> = Vec::new();
    let mut total_bytes: usize = 0;
    for i in 0..archive.len() {
        let file = archive
            .by_index(i)
            .map_err(|e| EmuError::InvalidElf(format!("读取 APK/ZIP 条目失败: {e}")))?;
        if file.is_dir() {
            continue;
        }
        let name = file.name().to_string();
        if is_android_multidex_name(&name) {
            let init_cap = usize::try_from(file.size()).unwrap_or(0).min(1024 * 1024);
            let mut buf = Vec::with_capacity(init_cap);
            let mut limited = file.take(MAX_APK_DEX_ENTRY_BYTES + 1);
            limited.read_to_end(&mut buf)?;
            if (buf.len() as u64) > MAX_APK_DEX_ENTRY_BYTES {
                return Err(EmuError::InvalidElf(format!(
                    "APK 内 `{name}` 解压后超过单文件上限 ({MAX_APK_DEX_ENTRY_BYTES} B)"
                )));
            }
            total_bytes = total_bytes.saturating_add(buf.len());
            if total_bytes > MAX_APK_DEX_TOTAL_BYTES {
                return Err(EmuError::InvalidElf(format!(
                    "APK 内 DEX 累计解压超过上限 ({MAX_APK_DEX_TOTAL_BYTES} B)"
                )));
            }
            out.push((name, buf));
        }
    }
    out.sort_by(|(a, _), (b, _)| (a.len(), a.as_str()).cmp(&(b.len(), b.as_str())));
    Ok(out)
}

/// 将 `Lcom/foo/Bar;` 或 `com.foo.Bar` 归一化为 JNI 斜杠格式 `com/foo/Bar`
pub fn normalize_class_name(raw: &str) -> String {
    let trimmed = raw.trim();
    let stripped = if trimmed.starts_with('L') && trimmed.ends_with(';') && trimmed.len() >= 2 {
        &trimmed[1..trimmed.len() - 1]
    } else {
        trimmed
    };
    stripped.replace('.', "/")
}

/// 判断给定类名是否属于 Android/Java 系统类或数组类型（供 `FindClass` 严格模式放行）
pub fn is_system_or_array_class(class_name: &str) -> bool {
    let norm = normalize_class_name(class_name);
    norm.starts_with('[')
        || norm.starts_with("java/")
        || norm.starts_with("javax/")
        || norm.starts_with("android/")
        || norm.starts_with("dalvik/")
        || norm.starts_with("sun/")
        || norm.starts_with("org/apache/")
        || norm.starts_with("org/json/")
        || norm.starts_with("org/xml/")
        || norm.starts_with("org/w3c/")
        || norm.starts_with("com/android/")
}

fn read_u16(data: &[u8], off: usize) -> Option<u16> {
    let bytes: [u8; 2] = data.get(off..off + 2)?.try_into().ok()?;
    Some(u16::from_le_bytes(bytes))
}

fn read_u32(data: &[u8], off: usize) -> Option<u32> {
    let bytes: [u8; 4] = data.get(off..off + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(bytes))
}

fn read_uleb128(data: &[u8], pos: &mut usize) -> Option<u32> {
    let mut result = 0u32;
    let mut shift = 0u32;
    for _ in 0..5 {
        let b = *data.get(*pos)?;
        *pos += 1;
        result |= u32::from(b & 0x7f) << shift;
        if (b & 0x80) == 0 {
            return Some(result);
        }
        shift += 7;
    }
    None
}

/// 解码 DEX MUTF-8 字符串（兼容 ASCII、多字节 UTF-8 及 `0xC0 0x80` 编码的 NUL）
fn decode_mutf8(bytes: &[u8]) -> String {
    if let Ok(s) = std::str::from_utf8(bytes) {
        if !bytes.windows(2).any(|w| w == [0xC0, 0x80]) {
            return s.to_string();
        }
    }
    let mut units: Vec<u16> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let a = bytes[i];
        if a < 0x80 {
            units.push(u16::from(a));
            i += 1;
        } else if (a & 0xE0) == 0xC0 && i + 1 < bytes.len() {
            let b = bytes[i + 1];
            units.push(((u16::from(a & 0x1F)) << 6) | u16::from(b & 0x3F));
            i += 2;
        } else if (a & 0xF0) == 0xE0 && i + 2 < bytes.len() {
            let b = bytes[i + 1];
            let c = bytes[i + 2];
            units.push(
                ((u16::from(a & 0x0F)) << 12) | ((u16::from(b & 0x3F)) << 6) | u16::from(c & 0x3F),
            );
            i += 3;
        } else {
            units.push(0xFFFD);
            i += 1;
        }
    }
    String::from_utf16_lossy(&units)
}

fn read_type_list(data: &[u8], off: usize, types: &[String]) -> Vec<String> {
    if off == 0 {
        return Vec::new();
    }
    let Some(size) = read_u32(data, off) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity((size as usize).min(64));
    for i in 0..(size as usize) {
        if let Some(idx) = read_u16(data, off + 4 + i * 2) {
            if let Some(t) = types.get(idx as usize) {
                out.push(t.clone());
            }
        }
    }
    out
}

fn read_signed_le(data: &[u8], pos: &mut usize, len: usize) -> Option<i64> {
    let slice = data.get(*pos..*pos + len)?;
    *pos += len;
    if slice.is_empty() || len > 8 {
        return None;
    }
    let mut val = 0i64;
    for (i, &b) in slice.iter().enumerate() {
        val |= i64::from(b) << (i * 8);
    }
    let shift = (8 - len) * 8;
    Some((val << shift) >> shift)
}

fn read_unsigned_le(data: &[u8], pos: &mut usize, len: usize) -> Option<u64> {
    let slice = data.get(*pos..*pos + len)?;
    *pos += len;
    if slice.is_empty() || len > 8 {
        return None;
    }
    let mut val = 0u64;
    for (i, &b) in slice.iter().enumerate() {
        val |= u64::from(b) << (i * 8);
    }
    Some(val)
}

fn parse_encoded_value(
    data: &[u8],
    pos: &mut usize,
    strings: &[String],
    types: &[String],
    depth: usize,
) -> Option<DexValue> {
    if depth > 16 {
        return None;
    }
    let header = *data.get(*pos)?;
    *pos += 1;
    let value_type = header & 0x1F;
    let value_arg = (header >> 5) as usize;
    let byte_len = value_arg + 1;

    match value_type {
        0x00 => {
            // VALUE_BYTE
            let v = *data.get(*pos)? as i8;
            *pos += 1;
            Some(DexValue::Byte(v))
        }
        0x02 => {
            // VALUE_SHORT
            let v = read_signed_le(data, pos, byte_len)? as i16;
            Some(DexValue::Short(v))
        }
        0x03 => {
            // VALUE_CHAR
            let v = read_unsigned_le(data, pos, byte_len)? as u16;
            Some(DexValue::Char(v))
        }
        0x04 => {
            // VALUE_INT
            let v = read_signed_le(data, pos, byte_len)? as i32;
            Some(DexValue::Int(v))
        }
        0x06 => {
            // VALUE_LONG
            let v = read_signed_le(data, pos, byte_len)?;
            Some(DexValue::Long(v))
        }
        0x10 => {
            // VALUE_FLOAT (right-zero-extended into high bytes of LE f32)
            let slice = data.get(*pos..*pos + byte_len)?;
            *pos += byte_len;
            if byte_len > 4 {
                return None;
            }
            let mut buf = [0u8; 4];
            buf[4 - byte_len..4].copy_from_slice(slice);
            Some(DexValue::Float(f32::from_le_bytes(buf)))
        }
        0x11 => {
            // VALUE_DOUBLE (right-zero-extended into high bytes of LE f64)
            let slice = data.get(*pos..*pos + byte_len)?;
            *pos += byte_len;
            if byte_len > 8 {
                return None;
            }
            let mut buf = [0u8; 8];
            buf[8 - byte_len..8].copy_from_slice(slice);
            Some(DexValue::Double(f64::from_le_bytes(buf)))
        }
        0x17 => {
            // VALUE_STRING
            let idx = read_unsigned_le(data, pos, byte_len)? as usize;
            let s = strings.get(idx).cloned().unwrap_or_default();
            Some(DexValue::String(s))
        }
        0x18 => {
            // VALUE_TYPE
            let idx = read_unsigned_le(data, pos, byte_len)? as usize;
            let t = types
                .get(idx)
                .map(|s| normalize_class_name(s))
                .unwrap_or_default();
            Some(DexValue::Type(t))
        }
        0x15 | 0x16 | 0x19 | 0x1A | 0x1B => {
            // METHOD_TYPE / METHOD_HANDLE / FIELD / METHOD / ENUM -> 跳过句柄索引
            let _ = read_unsigned_le(data, pos, byte_len)?;
            Some(DexValue::Null)
        }
        0x1C => {
            // VALUE_ARRAY
            let arr = parse_encoded_array(data, pos, strings, types, depth + 1)?;
            Some(DexValue::Array(arr))
        }
        0x1D => {
            // VALUE_ANNOTATION -> 跳过
            let _type_idx = read_uleb128(data, pos)?;
            let count = read_uleb128(data, pos)? as usize;
            for _ in 0..count {
                let _name_idx = read_uleb128(data, pos)?;
                let _ = parse_encoded_value(data, pos, strings, types, depth + 1)?;
            }
            Some(DexValue::Null)
        }
        0x1E => Some(DexValue::Null),
        0x1F => Some(DexValue::Boolean(value_arg != 0)),
        _ => None,
    }
}

fn parse_encoded_array(
    data: &[u8],
    pos: &mut usize,
    strings: &[String],
    types: &[String],
    depth: usize,
) -> Option<Vec<DexValue>> {
    let size = read_uleb128(data, pos)? as usize;
    let mut elems = Vec::with_capacity(size.min(1024));
    for _ in 0..size {
        elems.push(parse_encoded_value(data, pos, strings, types, depth)?);
    }
    Some(elems)
}

fn parse_dex_classes(data: &[u8]) -> EmuResult<Vec<DexClassInfo>> {
    if data.len() < 112 || &data[0..4] != b"dex\n" || data[7] != 0 {
        return Err(EmuError::InvalidElf("无效的 DEX 文件头魔数".to_string()));
    }

    let string_ids_size = read_u32(data, 56).unwrap_or(0) as usize;
    let string_ids_off = read_u32(data, 60).unwrap_or(0) as usize;
    let type_ids_size = read_u32(data, 64).unwrap_or(0) as usize;
    let type_ids_off = read_u32(data, 68).unwrap_or(0) as usize;
    let proto_ids_size = read_u32(data, 72).unwrap_or(0) as usize;
    let proto_ids_off = read_u32(data, 76).unwrap_or(0) as usize;
    let field_ids_size = read_u32(data, 80).unwrap_or(0) as usize;
    let field_ids_off = read_u32(data, 84).unwrap_or(0) as usize;
    let method_ids_size = read_u32(data, 88).unwrap_or(0) as usize;
    let method_ids_off = read_u32(data, 92).unwrap_or(0) as usize;
    let class_defs_size = read_u32(data, 96).unwrap_or(0) as usize;
    let class_defs_off = read_u32(data, 100).unwrap_or(0) as usize;

    // 1. string_ids
    let mut strings = Vec::with_capacity(string_ids_size);
    for i in 0..string_ids_size {
        let Some(str_off) = read_u32(data, string_ids_off + i * 4) else {
            strings.push(String::new());
            continue;
        };
        let mut pos = str_off as usize;
        if read_uleb128(data, &mut pos).is_none() || pos > data.len() {
            strings.push(String::new());
            continue;
        }
        let end = data[pos..]
            .iter()
            .position(|&b| b == 0)
            .map(|p| pos + p)
            .unwrap_or(data.len());
        strings.push(decode_mutf8(&data[pos..end]));
    }

    // 2. type_ids (原始描述符，如 "Lcom/foo/Bar;" / "[C" / "I")
    let mut types = Vec::with_capacity(type_ids_size);
    for i in 0..type_ids_size {
        let s = read_u32(data, type_ids_off + i * 4)
            .and_then(|idx| strings.get(idx as usize))
            .cloned()
            .unwrap_or_default();
        types.push(s);
    }

    // 3. proto_ids -> JNI 方法签名 "(args)ret"
    let mut protos = Vec::with_capacity(proto_ids_size);
    for i in 0..proto_ids_size {
        let base = proto_ids_off + i * 12;
        let ret_idx = read_u32(data, base + 4).unwrap_or(0) as usize;
        let params_off = read_u32(data, base + 8).unwrap_or(0) as usize;
        let params = read_type_list(data, params_off, &types);
        let ret = types.get(ret_idx).map(String::as_str).unwrap_or("V");
        let mut sig = String::with_capacity(params.len() * 8 + ret.len() + 2);
        sig.push('(');
        for p in params {
            sig.push_str(&p);
        }
        sig.push(')');
        sig.push_str(ret);
        protos.push(sig);
    }

    // 4. field_ids -> (class_idx, type_sig, name)
    let mut field_ids: Vec<(u16, String, String)> = Vec::with_capacity(field_ids_size);
    for i in 0..field_ids_size {
        let base = field_ids_off + i * 8;
        let cls_idx = read_u16(data, base).unwrap_or(0);
        let type_idx = read_u16(data, base + 2).unwrap_or(0) as usize;
        let name_idx = read_u32(data, base + 4).unwrap_or(0) as usize;
        let sig = types.get(type_idx).cloned().unwrap_or_default();
        let name = strings.get(name_idx).cloned().unwrap_or_default();
        field_ids.push((cls_idx, sig, name));
    }

    // 5. method_ids -> (class_idx, proto_sig, name)
    let mut method_ids: Vec<(u16, String, String)> = Vec::with_capacity(method_ids_size);
    for i in 0..method_ids_size {
        let base = method_ids_off + i * 8;
        let cls_idx = read_u16(data, base).unwrap_or(0);
        let proto_idx = read_u16(data, base + 2).unwrap_or(0) as usize;
        let name_idx = read_u32(data, base + 4).unwrap_or(0) as usize;
        let sig = protos.get(proto_idx).cloned().unwrap_or_default();
        let name = strings.get(name_idx).cloned().unwrap_or_default();
        method_ids.push((cls_idx, sig, name));
    }

    // 6. class_defs
    let mut classes = Vec::with_capacity(class_defs_size);
    for i in 0..class_defs_size {
        let base = class_defs_off + i * 32;
        let Some(class_idx) = read_u32(data, base) else {
            break;
        };
        let access_flags = read_u32(data, base + 4).unwrap_or(0);
        let superclass_idx = read_u32(data, base + 8).unwrap_or(NO_INDEX);
        let interfaces_off = read_u32(data, base + 12).unwrap_or(0) as usize;
        let class_data_off = read_u32(data, base + 24).unwrap_or(0) as usize;
        let static_values_off = read_u32(data, base + 28).unwrap_or(0) as usize;

        let Some(raw_cls) = types.get(class_idx as usize) else {
            continue;
        };
        let cls_name = normalize_class_name(raw_cls);
        let super_class = if superclass_idx == NO_INDEX {
            None
        } else {
            types
                .get(superclass_idx as usize)
                .map(|s| normalize_class_name(s))
        };
        let interfaces = read_type_list(data, interfaces_off, &types)
            .into_iter()
            .map(|s| normalize_class_name(&s))
            .collect();

        let mut fields = Vec::new();
        let mut methods = Vec::new();
        let mut static_field_names = Vec::new();
        let mut clinit_code_off: Option<usize> = None;

        if class_data_off != 0 && class_data_off < data.len() {
            let mut pos = class_data_off;
            if let (Some(sf_cnt), Some(if_cnt), Some(dm_cnt), Some(vm_cnt)) = (
                read_uleb128(data, &mut pos),
                read_uleb128(data, &mut pos),
                read_uleb128(data, &mut pos),
                read_uleb128(data, &mut pos),
            ) {
                let mut f_idx = 0u32;
                for _ in 0..sf_cnt {
                    let (Some(diff), Some(flags)) =
                        (read_uleb128(data, &mut pos), read_uleb128(data, &mut pos))
                    else {
                        break;
                    };
                    f_idx = f_idx.wrapping_add(diff);
                    if let Some((_, sig, name)) = field_ids.get(f_idx as usize) {
                        static_field_names.push(name.clone());
                        fields.push(DexFieldInfo {
                            name: name.clone(),
                            sig: sig.clone(),
                            access_flags: flags,
                            is_static: true,
                        });
                    }
                }
                let mut if_idx = 0u32;
                for _ in 0..if_cnt {
                    let (Some(diff), Some(flags)) =
                        (read_uleb128(data, &mut pos), read_uleb128(data, &mut pos))
                    else {
                        break;
                    };
                    if_idx = if_idx.wrapping_add(diff);
                    if let Some((_, sig, name)) = field_ids.get(if_idx as usize) {
                        fields.push(DexFieldInfo {
                            name: name.clone(),
                            sig: sig.clone(),
                            access_flags: flags,
                            is_static: false,
                        });
                    }
                }
                let mut dm_idx = 0u32;
                for _ in 0..dm_cnt {
                    let (Some(diff), Some(flags), Some(code_off)) = (
                        read_uleb128(data, &mut pos),
                        read_uleb128(data, &mut pos),
                        read_uleb128(data, &mut pos),
                    ) else {
                        break;
                    };
                    dm_idx = dm_idx.wrapping_add(diff);
                    if let Some((_, sig, name)) = method_ids.get(dm_idx as usize) {
                        if name == "<clinit>" && sig == "()V" && code_off != 0 {
                            clinit_code_off = Some(code_off as usize);
                        }
                        methods.push(DexMethodInfo {
                            name: name.clone(),
                            sig: sig.clone(),
                            access_flags: flags,
                            is_direct: true,
                        });
                    }
                }
                let mut vm_idx = 0u32;
                for _ in 0..vm_cnt {
                    let (Some(diff), Some(flags), Some(_code_off)) = (
                        read_uleb128(data, &mut pos),
                        read_uleb128(data, &mut pos),
                        read_uleb128(data, &mut pos),
                    ) else {
                        break;
                    };
                    vm_idx = vm_idx.wrapping_add(diff);
                    if let Some((_, sig, name)) = method_ids.get(vm_idx as usize) {
                        methods.push(DexMethodInfo {
                            name: name.clone(),
                            sig: sig.clone(),
                            access_flags: flags,
                            is_direct: false,
                        });
                    }
                }
            }
        }

        let mut static_values = HashMap::new();
        if static_values_off != 0 && static_values_off < data.len() {
            let mut pos = static_values_off;
            if let Some(vals) = parse_encoded_array(data, &mut pos, &strings, &types, 0) {
                for (fname, val) in static_field_names.into_iter().zip(vals) {
                    static_values.insert(fname, val);
                }
            }
        }

        // 轻量解析 `<clinit>()V` 入口直线基本块：自动提取 `new-array + fill-array-data / aput-* / String.toCharArray() / String.getBytes() + sput-*` 静态常量表
        if let (Some(code_off), Ok(owner_cls_u16)) = (clinit_code_off, u16::try_from(class_idx)) {
            extract_clinit_static_values(
                data,
                code_off,
                owner_cls_u16,
                &strings,
                &types,
                &field_ids,
                &method_ids,
                &mut static_values,
            );
        }

        classes.push(DexClassInfo {
            name: cls_name,
            super_class,
            interfaces,
            access_flags,
            fields,
            methods,
            static_values,
        });
    }

    Ok(classes)
}

/// 单个 `<clinit>` 轻量静态提取允许的最大数组长度（防止畸形 DEX 触发 OOM）
const MAX_CLINIT_ARRAY_LEN: usize = 65_536;
/// 单个 `<clinit>` 轻量扫描允许的最大指令步数
const MAX_CLINIT_STEPS: usize = 16_384;

#[derive(Debug, Clone)]
enum ClinitArrayElem {
    Concrete(DexValue),
    ArrayRef(usize),
}

#[derive(Debug, Clone)]
struct ClinitArray {
    type_sig: String,
    elems: Vec<ClinitArrayElem>,
    populated: bool,
    invalidated: bool,
}

#[derive(Debug, Clone)]
enum ClinitVal {
    Int(i64),
    String(String),
    Type(String),
    Array(usize),
}

#[derive(Debug, Clone)]
enum PendingFieldVal {
    Concrete(DexValue),
    Array(usize),
}

fn default_array_elem(array_sig: &str) -> Option<ClinitArrayElem> {
    let dv = match array_sig {
        "[Z" => DexValue::Boolean(false),
        "[B" => DexValue::Byte(0),
        "[S" => DexValue::Short(0),
        "[C" => DexValue::Char(0),
        "[I" => DexValue::Int(0),
        "[J" => DexValue::Long(0),
        "[F" => DexValue::Float(0.0),
        "[D" => DexValue::Double(0.0),
        s if s.starts_with("[L") || s.starts_with("[[") => DexValue::Null,
        _ => return None,
    };
    Some(ClinitArrayElem::Concrete(dv))
}

fn clinit_val_to_array_elem(
    array_sig: &str,
    val: &ClinitVal,
    arrays: &[ClinitArray],
) -> Option<ClinitArrayElem> {
    let is_obj_arr = array_sig.starts_with("[L") || array_sig.starts_with("[[");
    match (array_sig, val) {
        ("[Z", ClinitVal::Int(v)) => {
            Some(ClinitArrayElem::Concrete(DexValue::Boolean((*v & 1) != 0)))
        }
        ("[B", ClinitVal::Int(v)) => Some(ClinitArrayElem::Concrete(DexValue::Byte(*v as i8))),
        ("[S", ClinitVal::Int(v)) => Some(ClinitArrayElem::Concrete(DexValue::Short(*v as i16))),
        ("[C", ClinitVal::Int(v)) => Some(ClinitArrayElem::Concrete(DexValue::Char(*v as u16))),
        ("[I", ClinitVal::Int(v)) => Some(ClinitArrayElem::Concrete(DexValue::Int(*v as i32))),
        ("[J", ClinitVal::Int(v)) => Some(ClinitArrayElem::Concrete(DexValue::Long(*v))),
        ("[F", ClinitVal::Int(v)) => Some(ClinitArrayElem::Concrete(DexValue::Float(
            f32::from_bits(*v as u32),
        ))),
        ("[D", ClinitVal::Int(v)) => Some(ClinitArrayElem::Concrete(DexValue::Double(
            f64::from_bits(*v as u64),
        ))),
        (_, ClinitVal::Int(0)) if is_obj_arr => Some(ClinitArrayElem::Concrete(DexValue::Null)),
        (_, ClinitVal::String(s)) if is_obj_arr => {
            Some(ClinitArrayElem::Concrete(DexValue::String(s.clone())))
        }
        (_, ClinitVal::Type(t)) if is_obj_arr => {
            Some(ClinitArrayElem::Concrete(DexValue::Type(t.clone())))
        }
        (_, ClinitVal::Array(aid)) if is_obj_arr => {
            let arr = arrays.get(*aid)?;
            if arr.invalidated {
                None
            } else {
                Some(ClinitArrayElem::ArrayRef(*aid))
            }
        }
        _ => None,
    }
}

/// 单次 `<clinit>` 嵌套数组物化允许展开的最大元素节点总数（防 DAG 共享指数爆炸 OOM）
const MAX_CLINIT_EXPANDED_NODES: usize = 262_144;

/// 递归物化 `<clinit>` 追踪数组（传播内层失效并限制深度与总展开节点数，防循环引用与 DAG OOM 炸弹）
fn materialize_clinit_array(
    aid: usize,
    arrays: &[ClinitArray],
    allow_unpopulated: bool,
    depth: usize,
    budget: &mut usize,
) -> Option<DexValue> {
    if depth > 16 {
        return None;
    }
    let arr = arrays.get(aid)?;
    if arr.invalidated || (!arr.populated && !allow_unpopulated) {
        return None;
    }
    if *budget < arr.elems.len().saturating_add(1) {
        return None;
    }
    *budget -= 1;
    let mut out = Vec::with_capacity(arr.elems.len());
    for elem in &arr.elems {
        match elem {
            ClinitArrayElem::Concrete(dv) => {
                if *budget == 0 {
                    return None;
                }
                *budget -= 1;
                out.push(dv.clone());
            }
            ClinitArrayElem::ArrayRef(child_id) => {
                out.push(materialize_clinit_array(
                    *child_id,
                    arrays,
                    allow_unpopulated,
                    depth + 1,
                    budget,
                )?);
            }
        }
    }
    Some(DexValue::Array(out))
}

/// 返回标准 Dalvik 指令的 16-bit code unit 长度；遇到伪数据块或非法编码返回 `None`
fn dalvik_insn_units(u0: u16) -> Option<usize> {
    let op = (u0 & 0xFF) as u8;
    match op {
        0x00 => {
            // 0x0000 = nop；0x0100/0x0200/0x0300 为 switch/fill-array-data 负载块，终止顺序扫描
            if (u0 >> 8) == 0 {
                Some(1)
            } else {
                None
            }
        }
        0x01
        | 0x04
        | 0x07
        | 0x0A..=0x12
        | 0x1D
        | 0x1E
        | 0x21
        | 0x27
        | 0x28
        | 0x7B..=0x8F
        | 0xB0..=0xCF => Some(1),
        0x02
        | 0x05
        | 0x08
        | 0x13
        | 0x15
        | 0x16
        | 0x19
        | 0x1A
        | 0x1C
        | 0x1F
        | 0x20
        | 0x22
        | 0x23
        | 0x29
        | 0x2D..=0x3D
        | 0x44..=0x6D
        | 0x90..=0xAF
        | 0xD0..=0xE2
        | 0xFE
        | 0xFF => Some(2),
        0x03
        | 0x06
        | 0x09
        | 0x14
        | 0x17
        | 0x1B
        | 0x24..=0x26
        | 0x2A..=0x2C
        | 0x6E..=0x72
        | 0x74..=0x78
        | 0xFC
        | 0xFD => Some(3),
        0xFA | 0xFB => Some(4),
        0x18 => Some(5),
        _ => None,
    }
}

/// 轻量扫描 `<clinit>()V` 入口无分支基本块，提取静态数组及字符串/基础类型常量赋值
#[allow(clippy::too_many_arguments)]
fn extract_clinit_static_values(
    data: &[u8],
    code_off: usize,
    owner_class_idx: u16,
    strings: &[String],
    types: &[String],
    field_ids: &[(u16, String, String)],
    method_ids: &[(u16, String, String)],
    static_values: &mut HashMap<String, DexValue>,
) {
    // code_item 头部固定 16 字节：+6 为 tries_size (u16)，+12 为 insns_size (u32 code units)
    let Some(tries_off) = code_off.checked_add(6) else {
        return;
    };
    let Some(insns_sz_off) = code_off.checked_add(12) else {
        return;
    };
    let Some(insns_byte_start) = code_off.checked_add(16) else {
        return;
    };
    let tries_size = read_u16(data, tries_off).unwrap_or(0);
    let Some(insns_size) = read_u32(data, insns_sz_off).map(|v| v as usize) else {
        return;
    };
    let Some(insns_byte_len) = insns_size.checked_mul(2) else {
        return;
    };
    let Some(insns_byte_end) = insns_byte_start.checked_add(insns_byte_len) else {
        return;
    };
    if insns_size == 0 || insns_byte_end > data.len() {
        return;
    }

    // 解析 try_item 区间（若 tries_size > 0），进入 try 块后立即退出直线提交并转入尾扫，防止异常跳过后续 sput 导致误提交
    let mut try_ranges: Vec<(usize, usize)> = Vec::new();
    let mut tries_valid = true;
    if tries_size > 0 {
        let pad = if insns_size % 2 == 1 { 2usize } else { 0usize };
        let Some(tries_start) = insns_byte_end.checked_add(pad) else {
            return;
        };
        let Some(tries_bytes) = (tries_size as usize).checked_mul(8) else {
            return;
        };
        let Some(tries_end) = tries_start.checked_add(tries_bytes) else {
            return;
        };
        if tries_end > data.len() {
            tries_valid = false;
        } else {
            for t in 0..(tries_size as usize) {
                let off = tries_start + t * 8;
                let start = read_u32(data, off).unwrap_or(0) as usize;
                let count = read_u16(data, off + 4).unwrap_or(0) as usize;
                try_ranges.push((start, start.saturating_add(count)));
            }
        }
    }
    if !tries_valid {
        return;
    }

    let read_unit = |unit_idx: usize| -> Option<u16> {
        if unit_idx >= insns_size {
            return None;
        }
        let off = insns_byte_start.checked_add(unit_idx.checked_mul(2)?)?;
        read_u16(data, off)
    };
    let remove_wide = |regs: &mut HashMap<u16, ClinitVal>, dst: u16| {
        if let Some(hi) = dst.checked_add(1) {
            regs.remove(&hi);
        }
    };

    let mut regs: HashMap<u16, ClinitVal> = HashMap::new();
    let mut arrays: Vec<ClinitArray> = Vec::new();
    let mut pending_fields: HashMap<String, PendingFieldVal> = HashMap::new();
    let mut invalidated_fields: std::collections::HashSet<String> =
        std::collections::HashSet::new();
    let mut pending_result: Option<ClinitVal> = None;
    let mut pc = 0usize;
    let mut steps = 0usize;
    let mut reached_clean_return = false;

    while pc < insns_size && steps < MAX_CLINIT_STEPS {
        if try_ranges.iter().any(|&(s, e)| pc >= s && pc < e) {
            break;
        }
        steps += 1;
        let Some(u0) = read_unit(pc) else {
            break;
        };
        let Some(width) = dalvik_insn_units(u0) else {
            break;
        };
        if pc + width > insns_size {
            break;
        }
        let op = (u0 & 0xFF) as u8;
        let prev_result = pending_result.take();

        match op {
            // return-void：完整扫完无分支直线块
            0x0E => {
                reached_clean_return = true;
                break;
            }
            // 其他返回/异常抛出/分支/开关均结束入口直线块扫描
            0x0F..=0x11 | 0x27 | 0x28..=0x2C | 0x32..=0x3D => break,

            // nop / check-cast / monitor-*
            0x00 | 0x1D | 0x1E | 0x1F => {}

            // move / move-wide / move-object (12x)
            0x01 | 0x04 | 0x07 => {
                let dst = (u0 >> 8) & 0xF;
                let src = (u0 >> 12) & 0xF;
                match regs.get(&src).cloned() {
                    Some(v) => {
                        regs.insert(dst, v);
                    }
                    None => {
                        regs.remove(&dst);
                    }
                }
                if op == 0x04 {
                    remove_wide(&mut regs, dst);
                }
            }
            // move*/from16 (22x)
            0x02 | 0x05 | 0x08 => {
                let dst = u0 >> 8;
                let src = read_unit(pc + 1).unwrap_or(0);
                match regs.get(&src).cloned() {
                    Some(v) => {
                        regs.insert(dst, v);
                    }
                    None => {
                        regs.remove(&dst);
                    }
                }
                if op == 0x05 {
                    remove_wide(&mut regs, dst);
                }
            }
            // move*/16 (32x)
            0x03 | 0x06 | 0x09 => {
                let dst = read_unit(pc + 1).unwrap_or(0);
                let src = read_unit(pc + 2).unwrap_or(0);
                match regs.get(&src).cloned() {
                    Some(v) => {
                        regs.insert(dst, v);
                    }
                    None => {
                        regs.remove(&dst);
                    }
                }
                if op == 0x06 {
                    remove_wide(&mut regs, dst);
                }
            }

            // move-result-object (11x)
            0x0C => {
                let dst = u0 >> 8;
                if let Some(val) = prev_result {
                    regs.insert(dst, val);
                } else {
                    regs.remove(&dst);
                }
            }
            // move-result / move-result-wide / move-exception
            0x0A | 0x0B | 0x0D => {
                let dst = u0 >> 8;
                regs.remove(&dst);
                if op == 0x0B {
                    remove_wide(&mut regs, dst);
                }
            }

            // const/4 vA, #+B (11n)
            0x12 => {
                let dst = (u0 >> 8) & 0xF;
                let imm4 = ((u0 >> 12) & 0xF) as i8;
                let signed = ((imm4 << 4) >> 4) as i64;
                regs.insert(dst, ClinitVal::Int(signed));
            }
            // const/16 vAA, #+BBBB (21s)
            0x13 => {
                let dst = u0 >> 8;
                let imm = read_unit(pc + 1).unwrap_or(0) as i16 as i64;
                regs.insert(dst, ClinitVal::Int(imm));
            }
            // const vAA, #+BBBBBBBB (31i)
            0x14 => {
                let dst = u0 >> 8;
                let lo = u32::from(read_unit(pc + 1).unwrap_or(0));
                let hi = u32::from(read_unit(pc + 2).unwrap_or(0));
                let imm = ((hi << 16) | lo) as i32 as i64;
                regs.insert(dst, ClinitVal::Int(imm));
            }
            // const/high16 vAA, #+BBBB0000 (21h)
            0x15 => {
                let dst = u0 >> 8;
                let hi = u32::from(read_unit(pc + 1).unwrap_or(0)) << 16;
                regs.insert(dst, ClinitVal::Int(hi as i32 as i64));
            }
            // const-wide/16 vAA, #+BBBB (21s)
            0x16 => {
                let dst = u0 >> 8;
                let imm = read_unit(pc + 1).unwrap_or(0) as i16 as i64;
                regs.insert(dst, ClinitVal::Int(imm));
                remove_wide(&mut regs, dst);
            }
            // const-wide/32 vAA, #+BBBBBBBB (31i)
            0x17 => {
                let dst = u0 >> 8;
                let lo = u32::from(read_unit(pc + 1).unwrap_or(0));
                let hi = u32::from(read_unit(pc + 2).unwrap_or(0));
                let imm = ((hi << 16) | lo) as i32 as i64;
                regs.insert(dst, ClinitVal::Int(imm));
                remove_wide(&mut regs, dst);
            }
            // const-wide vAA, #+BBBBBBBBBBBBBBBB (51l)
            0x18 => {
                let dst = u0 >> 8;
                let w0 = u64::from(read_unit(pc + 1).unwrap_or(0));
                let w1 = u64::from(read_unit(pc + 2).unwrap_or(0));
                let w2 = u64::from(read_unit(pc + 3).unwrap_or(0));
                let w3 = u64::from(read_unit(pc + 4).unwrap_or(0));
                let imm = (w0 | (w1 << 16) | (w2 << 32) | (w3 << 48)) as i64;
                regs.insert(dst, ClinitVal::Int(imm));
                remove_wide(&mut regs, dst);
            }
            // const-wide/high16 vAA, #+BBBB000000000000 (21h)
            0x19 => {
                let dst = u0 >> 8;
                let hi = u64::from(read_unit(pc + 1).unwrap_or(0)) << 48;
                regs.insert(dst, ClinitVal::Int(hi as i64));
                remove_wide(&mut regs, dst);
            }
            // const-string vAA, string@BBBB (21c)
            0x1A => {
                let dst = u0 >> 8;
                let str_idx = read_unit(pc + 1).unwrap_or(0) as usize;
                if let Some(s) = strings.get(str_idx) {
                    regs.insert(dst, ClinitVal::String(s.clone()));
                } else {
                    regs.remove(&dst);
                }
            }
            // const-string/jumbo vAA, string@BBBBBBBB (31c)
            0x1B => {
                let dst = u0 >> 8;
                let lo = u32::from(read_unit(pc + 1).unwrap_or(0));
                let hi = u32::from(read_unit(pc + 2).unwrap_or(0));
                let str_idx = ((hi << 16) | lo) as usize;
                if let Some(s) = strings.get(str_idx) {
                    regs.insert(dst, ClinitVal::String(s.clone()));
                } else {
                    regs.remove(&dst);
                }
            }
            // const-class vAA, type@BBBB (21c)
            0x1C => {
                let dst = u0 >> 8;
                let type_idx = read_unit(pc + 1).unwrap_or(0) as usize;
                if let Some(t) = types.get(type_idx) {
                    regs.insert(dst, ClinitVal::Type(normalize_class_name(t)));
                } else {
                    regs.remove(&dst);
                }
            }

            // new-array vA, vB, type@CCCC (22c)
            0x23 => {
                let dst = (u0 >> 8) & 0xF;
                let len_reg = (u0 >> 12) & 0xF;
                let type_idx = read_unit(pc + 1).unwrap_or(0) as usize;
                let created = (|| {
                    let type_sig = types.get(type_idx)?;
                    let default_elem = default_array_elem(type_sig)?;
                    let ClinitVal::Int(len_i64) = regs.get(&len_reg)? else {
                        return None;
                    };
                    if *len_i64 < 0 || *len_i64 > MAX_CLINIT_ARRAY_LEN as i64 {
                        return None;
                    }
                    let len = *len_i64 as usize;
                    Some(ClinitArray {
                        type_sig: type_sig.clone(),
                        elems: vec![default_elem; len],
                        populated: len == 0,
                        invalidated: false,
                    })
                })();
                match created {
                    Some(arr) => {
                        let id = arrays.len();
                        arrays.push(arr);
                        regs.insert(dst, ClinitVal::Array(id));
                    }
                    None => {
                        regs.remove(&dst);
                    }
                }
            }

            // filled-new-array {vC, vD, vE, vF, vG}, type@BBBB (35c)
            0x24 => {
                let arg_cnt = ((u0 >> 12) & 0xF) as usize;
                let type_idx = read_unit(pc + 1).unwrap_or(0) as usize;
                let arg_word = read_unit(pc + 2).unwrap_or(0);
                let arg_regs = [
                    arg_word & 0xF,
                    (arg_word >> 4) & 0xF,
                    (arg_word >> 8) & 0xF,
                    (arg_word >> 12) & 0xF,
                    (u0 >> 8) & 0xF,
                ];
                if arg_cnt <= 5 {
                    if let Some(type_sig) = types.get(type_idx).filter(|s| s.starts_with('[')) {
                        let mut elems = Vec::with_capacity(arg_cnt);
                        let mut ok = true;
                        for &r in &arg_regs[..arg_cnt] {
                            match regs
                                .get(&r)
                                .and_then(|v| clinit_val_to_array_elem(type_sig, v, &arrays))
                            {
                                Some(e) => elems.push(e),
                                None => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if ok {
                            let id = arrays.len();
                            arrays.push(ClinitArray {
                                type_sig: type_sig.clone(),
                                elems,
                                populated: true,
                                invalidated: false,
                            });
                            pending_result = Some(ClinitVal::Array(id));
                        }
                    }
                }
            }

            // filled-new-array/range {vCCCC .. vNNNN}, type@BBBB (3rc)
            0x25 => {
                let arg_cnt = (u0 >> 8) as usize;
                let type_idx = read_unit(pc + 1).unwrap_or(0) as usize;
                let first_reg = read_unit(pc + 2).unwrap_or(0);
                if arg_cnt <= MAX_CLINIT_ARRAY_LEN {
                    if let Some(type_sig) = types.get(type_idx).filter(|s| s.starts_with('[')) {
                        let mut elems = Vec::with_capacity(arg_cnt);
                        let mut ok = true;
                        for i in 0..arg_cnt {
                            let Some(r) = first_reg.checked_add(i as u16) else {
                                ok = false;
                                break;
                            };
                            match regs
                                .get(&r)
                                .and_then(|v| clinit_val_to_array_elem(type_sig, v, &arrays))
                            {
                                Some(e) => elems.push(e),
                                None => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if ok {
                            let id = arrays.len();
                            arrays.push(ClinitArray {
                                type_sig: type_sig.clone(),
                                elems,
                                populated: true,
                                invalidated: false,
                            });
                            pending_result = Some(ClinitVal::Array(id));
                        }
                    }
                }
            }

            // fill-array-data vAA, +BBBBBBBB (31t)
            0x26 => {
                let arr_reg = u0 >> 8;
                let lo = u32::from(read_unit(pc + 1).unwrap_or(0));
                let hi = u32::from(read_unit(pc + 2).unwrap_or(0));
                let rel = ((hi << 16) | lo) as i32;
                let mut ok = false;
                if let Some(&ClinitVal::Array(aid)) = regs.get(&arr_reg) {
                    let target_pc = (pc as i64).saturating_add(i64::from(rel));
                    if target_pc >= 0 && (target_pc as usize) + 4 <= insns_size {
                        let tpc = target_pc as usize;
                        if read_unit(tpc) == Some(0x0300) {
                            let elem_width = read_unit(tpc + 1).unwrap_or(0) as usize;
                            let sz_lo = u32::from(read_unit(tpc + 2).unwrap_or(0));
                            let sz_hi = u32::from(read_unit(tpc + 3).unwrap_or(0));
                            let count = ((sz_hi << 16) | sz_lo) as usize;
                            let payload_slice = (tpc + 4)
                                .checked_mul(2)
                                .and_then(|off| insns_byte_start.checked_add(off))
                                .and_then(|start| {
                                    let byte_len = elem_width.checked_mul(count)?;
                                    let end = start.checked_add(byte_len)?;
                                    if end <= insns_byte_end {
                                        data.get(start..end)
                                    } else {
                                        None
                                    }
                                });
                            if count <= MAX_CLINIT_ARRAY_LEN {
                                if let Some(payload_bytes) = payload_slice {
                                    let arr = &mut arrays[aid];
                                    if !arr.invalidated && count <= arr.elems.len() {
                                        match (arr.type_sig.as_str(), elem_width) {
                                            ("[Z", 1) => {
                                                for (i, &b) in
                                                    payload_bytes[..count].iter().enumerate()
                                                {
                                                    arr.elems[i] = ClinitArrayElem::Concrete(
                                                        DexValue::Boolean((b & 1) != 0),
                                                    );
                                                }
                                                ok = true;
                                            }
                                            ("[B", 1) => {
                                                for (i, &b) in
                                                    payload_bytes[..count].iter().enumerate()
                                                {
                                                    arr.elems[i] = ClinitArrayElem::Concrete(
                                                        DexValue::Byte(b as i8),
                                                    );
                                                }
                                                ok = true;
                                            }
                                            ("[S", 2) => {
                                                for (i, &ch) in payload_bytes[..count * 2]
                                                    .as_chunks::<2>()
                                                    .0
                                                    .iter()
                                                    .enumerate()
                                                {
                                                    arr.elems[i] = ClinitArrayElem::Concrete(
                                                        DexValue::Short(i16::from_le_bytes(ch)),
                                                    );
                                                }
                                                ok = true;
                                            }
                                            ("[C", 2) => {
                                                for (i, &ch) in payload_bytes[..count * 2]
                                                    .as_chunks::<2>()
                                                    .0
                                                    .iter()
                                                    .enumerate()
                                                {
                                                    arr.elems[i] = ClinitArrayElem::Concrete(
                                                        DexValue::Char(u16::from_le_bytes(ch)),
                                                    );
                                                }
                                                ok = true;
                                            }
                                            ("[I", 4) => {
                                                for (i, &ch) in payload_bytes[..count * 4]
                                                    .as_chunks::<4>()
                                                    .0
                                                    .iter()
                                                    .enumerate()
                                                {
                                                    arr.elems[i] = ClinitArrayElem::Concrete(
                                                        DexValue::Int(i32::from_le_bytes(ch)),
                                                    );
                                                }
                                                ok = true;
                                            }
                                            ("[F", 4) => {
                                                for (i, &ch) in payload_bytes[..count * 4]
                                                    .as_chunks::<4>()
                                                    .0
                                                    .iter()
                                                    .enumerate()
                                                {
                                                    arr.elems[i] = ClinitArrayElem::Concrete(
                                                        DexValue::Float(f32::from_le_bytes(ch)),
                                                    );
                                                }
                                                ok = true;
                                            }
                                            ("[J", 8) => {
                                                for (i, &ch) in payload_bytes[..count * 8]
                                                    .as_chunks::<8>()
                                                    .0
                                                    .iter()
                                                    .enumerate()
                                                {
                                                    arr.elems[i] = ClinitArrayElem::Concrete(
                                                        DexValue::Long(i64::from_le_bytes(ch)),
                                                    );
                                                }
                                                ok = true;
                                            }
                                            ("[D", 8) => {
                                                for (i, &ch) in payload_bytes[..count * 8]
                                                    .as_chunks::<8>()
                                                    .0
                                                    .iter()
                                                    .enumerate()
                                                {
                                                    arr.elems[i] = ClinitArrayElem::Concrete(
                                                        DexValue::Double(f64::from_le_bytes(ch)),
                                                    );
                                                }
                                                ok = true;
                                            }
                                            _ => {}
                                        }
                                        if ok {
                                            arr.populated = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if !ok {
                        // 任意 payload 校验失败立即作废该数组（含其所有别名与已挂接字段），绝不导出全零半成品
                        arrays[aid].invalidated = true;
                        regs.remove(&arr_reg);
                    }
                } else {
                    // 未追踪寄存器上执行 fill-array-data（可能指向经 aget/sget 别名的数组），保守作废全部追踪数组
                    for arr in &mut arrays {
                        arr.invalidated = true;
                    }
                    regs.retain(|_, v| !matches!(v, ClinitVal::Array(_)));
                }
            }

            // aput* vAA, vBB, vCC (23x): arr[idx] = val
            0x4B..=0x51 => {
                let val_reg = u0 >> 8;
                let w1 = read_unit(pc + 1).unwrap_or(0);
                let arr_reg = w1 & 0xFF;
                let idx_reg = w1 >> 8;
                if let Some(&ClinitVal::Array(aid)) = regs.get(&arr_reg) {
                    let idx_opt = match regs.get(&idx_reg) {
                        Some(ClinitVal::Int(i)) if *i >= 0 => usize::try_from(*i).ok(),
                        _ => None,
                    };
                    let val_opt = regs.get(&val_reg).cloned();
                    let mut ok = false;
                    if let (Some(idx), Some(val)) = (idx_opt, val_opt) {
                        if !arrays[aid].invalidated && idx < arrays[aid].elems.len() {
                            let type_sig = arrays[aid].type_sig.clone();
                            if let Some(elem) = clinit_val_to_array_elem(&type_sig, &val, &arrays) {
                                arrays[aid].elems[idx] = elem;
                                arrays[aid].populated = true;
                                ok = true;
                            }
                        }
                    }
                    if !ok {
                        arrays[aid].invalidated = true;
                        regs.remove(&arr_reg);
                    }
                } else {
                    // 对未追踪寄存器执行 aput*（如经 sget/aget 取得的别名数组），保守作废全部追踪数组
                    for arr in &mut arrays {
                        arr.invalidated = true;
                    }
                    regs.retain(|_, v| !matches!(v, ClinitVal::Array(_)));
                }
            }

            // sget-object vAA, field@BBBB (21c)：若读回本类刚存入 pending_fields 的数组，恢复别名追踪以捕获后续 aput*
            0x62 => {
                let dst = u0 >> 8;
                let field_idx = read_unit(pc + 1).unwrap_or(0) as usize;
                let mut reloaded = None;
                if let Some((f_cls_idx, _, f_name)) = field_ids.get(field_idx) {
                    if *f_cls_idx == owner_class_idx {
                        if let Some(PendingFieldVal::Array(aid)) = pending_fields.get(f_name) {
                            if !arrays[*aid].invalidated {
                                reloaded = Some(ClinitVal::Array(*aid));
                            }
                        }
                    }
                }
                match reloaded {
                    Some(v) => {
                        regs.insert(dst, v);
                    }
                    None => {
                        regs.remove(&dst);
                    }
                }
            }

            // sput* vAA, field@BBBB (21c)
            0x67..=0x6D => {
                let src_reg = u0 >> 8;
                let field_idx = read_unit(pc + 1).unwrap_or(0) as usize;
                if let Some((f_cls_idx, f_sig, f_name)) = field_ids.get(field_idx) {
                    if *f_cls_idx == owner_class_idx {
                        let stored = match (op, regs.get(&src_reg)) {
                            (0x67, Some(ClinitVal::Int(v))) if f_sig == "F" => {
                                Some(PendingFieldVal::Concrete(DexValue::Float(f32::from_bits(
                                    *v as u32,
                                ))))
                            }
                            (0x67, Some(ClinitVal::Int(v))) => {
                                Some(PendingFieldVal::Concrete(DexValue::Int(*v as i32)))
                            }
                            (0x68, Some(ClinitVal::Int(v))) if f_sig == "D" => {
                                Some(PendingFieldVal::Concrete(DexValue::Double(f64::from_bits(
                                    *v as u64,
                                ))))
                            }
                            (0x68, Some(ClinitVal::Int(v))) => {
                                Some(PendingFieldVal::Concrete(DexValue::Long(*v)))
                            }
                            (0x69, Some(ClinitVal::Int(0))) => {
                                Some(PendingFieldVal::Concrete(DexValue::Null))
                            }
                            (0x69, Some(ClinitVal::String(s))) => {
                                Some(PendingFieldVal::Concrete(DexValue::String(s.clone())))
                            }
                            (0x69, Some(ClinitVal::Type(t))) => {
                                Some(PendingFieldVal::Concrete(DexValue::Type(t.clone())))
                            }
                            (0x69, Some(ClinitVal::Array(aid))) if !arrays[*aid].invalidated => {
                                Some(PendingFieldVal::Array(*aid))
                            }
                            (0x6A, Some(ClinitVal::Int(v))) => {
                                Some(PendingFieldVal::Concrete(DexValue::Boolean((*v & 1) != 0)))
                            }
                            (0x6B, Some(ClinitVal::Int(v))) => {
                                Some(PendingFieldVal::Concrete(DexValue::Byte(*v as i8)))
                            }
                            (0x6C, Some(ClinitVal::Int(v))) => {
                                Some(PendingFieldVal::Concrete(DexValue::Char(*v as u16)))
                            }
                            (0x6D, Some(ClinitVal::Int(v))) => {
                                Some(PendingFieldVal::Concrete(DexValue::Short(*v as i16)))
                            }
                            _ => None,
                        };
                        match stored {
                            Some(pv) => {
                                invalidated_fields.remove(f_name);
                                pending_fields.insert(f_name.clone(), pv);
                            }
                            None => {
                                // 写入未知值时必须清除该字段（防止残留旧 static_values 脏值）
                                pending_fields.remove(f_name);
                                invalidated_fields.insert(f_name.clone());
                            }
                        }
                    }
                }
            }

            // invoke-virtual (35c: 0x6E) & invoke-virtual/range (3rc: 0x74)：
            // 特别识别纯函数 `"0123...f".toCharArray()` 与 `"..." .getBytes()`（不污染其余数组）
            0x6E | 0x74 => {
                let (arg_cnt, recv_reg) = if op == 0x6E {
                    let cnt = ((u0 >> 12) & 0xF) as usize;
                    let arg_word = read_unit(pc + 2).unwrap_or(0);
                    (cnt, arg_word & 0xF)
                } else {
                    let cnt = (u0 >> 8) as usize;
                    let first_reg = read_unit(pc + 2).unwrap_or(0);
                    (cnt, first_reg)
                };
                let method_idx = read_unit(pc + 1).unwrap_or(0) as usize;
                let mut recognized_pure = false;
                if arg_cnt == 1 {
                    if let (Some((m_cls_idx, m_sig, m_name)), Some(ClinitVal::String(s))) =
                        (method_ids.get(method_idx), regs.get(&recv_reg))
                    {
                        let m_cls = types
                            .get(*m_cls_idx as usize)
                            .map(String::as_str)
                            .unwrap_or("");
                        if m_cls == "Ljava/lang/String;"
                            && m_name == "toCharArray"
                            && m_sig == "()[C"
                        {
                            let elems: Vec<ClinitArrayElem> = s
                                .encode_utf16()
                                .map(|c| ClinitArrayElem::Concrete(DexValue::Char(c)))
                                .collect();
                            if elems.len() <= MAX_CLINIT_ARRAY_LEN {
                                let id = arrays.len();
                                arrays.push(ClinitArray {
                                    type_sig: "[C".to_string(),
                                    elems,
                                    populated: true,
                                    invalidated: false,
                                });
                                pending_result = Some(ClinitVal::Array(id));
                                recognized_pure = true;
                            }
                        } else if m_cls == "Ljava/lang/String;"
                            && m_name == "getBytes"
                            && m_sig == "()[B"
                        {
                            let elems: Vec<ClinitArrayElem> = s
                                .as_bytes()
                                .iter()
                                .map(|&b| ClinitArrayElem::Concrete(DexValue::Byte(b as i8)))
                                .collect();
                            if elems.len() <= MAX_CLINIT_ARRAY_LEN {
                                let id = arrays.len();
                                arrays.push(ClinitArray {
                                    type_sig: "[B".to_string(),
                                    elems,
                                    populated: true,
                                    invalidated: false,
                                });
                                pending_result = Some(ClinitVal::Array(id));
                                recognized_pure = true;
                            }
                        }
                    }
                }
                if !recognized_pure {
                    // 未知方法调用可能就地修改任意可逃逸数组（含暂存在寄存器与已 sput 到字段的数组）
                    for arr in &mut arrays {
                        arr.invalidated = true;
                    }
                    regs.retain(|_, v| !matches!(v, ClinitVal::Array(_)));
                }
            }

            // 其余 invoke-*：可能就地修改任意数组，保守作废所有暂存数组
            0x6F..=0x72 | 0x75..=0x78 | 0xFA..=0xFD => {
                for arr in &mut arrays {
                    arr.invalidated = true;
                }
                regs.retain(|_, v| !matches!(v, ClinitVal::Array(_)));
            }

            // 其余写入目标寄存器 vA (4-bit) 的指令（注意 0xD8..=0xE2 为 22b 8-bit 目的寄存器，在下方处理）
            0x20 | 0x21 | 0x52..=0x58 | 0x7B..=0x8F | 0xB0..=0xCF | 0xD0..=0xD7 => {
                let dst = (u0 >> 8) & 0xF;
                regs.remove(&dst);
                if matches!(
                    op,
                    0x53 | 0x7D | 0x7E | 0x80 | 0x81 | 0x83 | 0x86 | 0x88 | 0x89 | 0x8B
                        | 0xBB..=0xC5 | 0xCB..=0xCF
                ) {
                    remove_wide(&mut regs, dst);
                }
            }
            // 其余写入目标寄存器 vAA (8-bit) 的指令（0x62 已在上方专门处理）
            0x22
            | 0x2D..=0x31
            | 0x44..=0x4A
            | 0x60
            | 0x61
            | 0x63..=0x66
            | 0x90..=0xAF
            | 0xD8..=0xE2
            | 0xFE
            | 0xFF => {
                let dst = u0 >> 8;
                regs.remove(&dst);
                if matches!(op, 0x45 | 0x61 | 0x9B..=0xA5 | 0xAB..=0xAF) {
                    remove_wide(&mut regs, dst);
                }
            }
            // iput* 等不写目标寄存器的指令
            0x59..=0x5F => {}

            _ => break,
        }

        pc += width;
    }

    // 若未到达干净 return-void 或存在 try/catch 块，完整扫描剩余字节码（自动跳过 switch/array 伪 payload）：
    // - 后续任何 sput*/sget-object 触及本类字段 -> 失效该字段；
    // - 后续任何 aput*/fill-array-data/invoke-* -> 保守失效全部暂存数组（防御循环原地解密如 KEY[i] ^= 0x42）；
    // - 若因非法指令或步数上限未能扫完剩余字节码 -> 保守放弃提交全部 pending_fields。
    if !reached_clean_return || tries_size > 0 {
        let mut scan_pc = pc;
        let mut scan_steps = 0usize;
        let mut tail_scan_complete = true;
        while scan_pc < insns_size {
            if scan_steps >= MAX_CLINIT_STEPS {
                tail_scan_complete = false;
                break;
            }
            scan_steps += 1;
            let Some(u0) = read_unit(scan_pc) else {
                tail_scan_complete = false;
                break;
            };
            let width = match u0 {
                // packed-switch-payload: 4 + size * 2 code units
                0x0100 => {
                    let Some(sz) = read_unit(scan_pc + 1) else {
                        tail_scan_complete = false;
                        break;
                    };
                    4usize + (sz as usize) * 2
                }
                // sparse-switch-payload: 2 + size * 4 code units
                0x0200 => {
                    let Some(sz) = read_unit(scan_pc + 1) else {
                        tail_scan_complete = false;
                        break;
                    };
                    2usize + (sz as usize) * 4
                }
                // fill-array-data-payload: 4 + ceil(size * elem_width / 2) code units
                0x0300 => {
                    let (Some(ew), Some(lo), Some(hi)) = (
                        read_unit(scan_pc + 1),
                        read_unit(scan_pc + 2),
                        read_unit(scan_pc + 3),
                    ) else {
                        tail_scan_complete = false;
                        break;
                    };
                    let cnt = (u32::from(hi) << 16) | u32::from(lo);
                    let Some(byte_len) = (cnt as usize).checked_mul(ew as usize) else {
                        tail_scan_complete = false;
                        break;
                    };
                    4usize + byte_len.div_ceil(2)
                }
                _ => match dalvik_insn_units(u0) {
                    Some(w) => w,
                    None => {
                        tail_scan_complete = false;
                        break;
                    }
                },
            };
            if scan_pc + width > insns_size {
                tail_scan_complete = false;
                break;
            }
            if !matches!(u0, 0x0100 | 0x0200 | 0x0300) {
                let op = (u0 & 0xFF) as u8;
                // sput* (0x67..=0x6D) 覆写本类静态字段时使该字段失效（sget-object 仅读取不可变字段，不误删 static final String；
                // 若尾部存在对已追踪数组的就地修改，由下方 aput*/fill-array-data/invoke-* 分支统一失效）
                if (0x67..=0x6D).contains(&op) {
                    let field_idx = read_unit(scan_pc + 1).unwrap_or(0) as usize;
                    if let Some((f_cls_idx, _, f_name)) = field_ids.get(field_idx) {
                        if *f_cls_idx == owner_class_idx {
                            pending_fields.remove(f_name);
                            invalidated_fields.insert(f_name.clone());
                        }
                    }
                } else if matches!(
                    op,
                    0x26 | 0x4B..=0x51 | 0x6E..=0x72 | 0x74..=0x78 | 0xFA..=0xFD
                ) {
                    // 分支/循环内存在数组写入或方法调用，可能就地修改已持有在寄存器中的数组
                    for arr in &mut arrays {
                        arr.invalidated = true;
                    }
                }
            }
            scan_pc += width;
        }
        if !tail_scan_complete {
            for fname in pending_fields.keys() {
                invalidated_fields.insert(fname.clone());
            }
            pending_fields.clear();
        }
    }

    for fname in invalidated_fields {
        static_values.remove(&fname);
    }
    let allow_unpopulated = reached_clean_return && tries_size == 0;
    for (fname, pval) in pending_fields {
        match pval {
            PendingFieldVal::Concrete(dv) => {
                static_values.insert(fname, dv);
            }
            PendingFieldVal::Array(aid) => {
                let mut budget = MAX_CLINIT_EXPANDED_NODES;
                if let Some(dv) =
                    materialize_clinit_array(aid, &arrays, allow_unpopulated, 0, &mut budget)
                {
                    static_values.insert(fname, dv);
                } else {
                    // 数组已失效、未填充或超出展开预算：同步移除可能残留的旧 static_values（如 Null），避免返回陈旧值
                    static_values.remove(&fname);
                }
            }
        }
    }
}
