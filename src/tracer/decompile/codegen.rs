use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use super::bv_ir::{
    width_mask, AesOpKind, BvArena, BvBinOp, BvNode, BvUnOp, NodeId, AES_INV_SBOX, AES_SBOX,
};
use super::types::{DecompiledInput, DecompiledTable};

// ============================================================================
// 4. 精简伪 C 生成器（含连续输入缓冲归并 + CSE 公共子表达式提取）与 SMT-LIB2 导出
// ============================================================================

struct MemBufGroup {
    name: String,
    epoch: u32,
    base_addr: u64,
    len: usize,
    samples: Vec<Option<u8>>,
}

pub(super) struct OutputChunkSpec {
    pub(super) byte_offset: usize,
    pub(super) byte_len: usize,
    pub(super) root: NodeId,
    pub(super) expected: Option<u64>,
    pub(super) evaluated: Option<u64>,
}

pub(super) struct EmitMeta<'a> {
    pub(super) is_multi_buf: bool,
    pub(super) fn_name: &'a str,
    pub(super) expected_out: Option<u64>,
    pub(super) eval_out: Option<u64>,
    pub(super) expected_bytes_hex: Option<&'a str>,
    pub(super) eval_bytes_hex: Option<&'a str>,
    pub(super) verified: Option<bool>,
    /// 单块（2/4/8B）按字节拼装 `Or` 树展开的逐字节根节点，用于生成 `uint8_t out[N]; out[i] = ...;`
    pub(super) single_packed_bytes: Option<&'a [NodeId]>,
}

pub(super) struct CCodeEmitter<'a> {
    arena: &'a BvArena,
    /// `(addr, epoch) -> (buf_idx, offset)`
    mem_map: HashMap<(u64, u32), (usize, usize)>,
    mem_bufs: Vec<MemBufGroup>,
    sym_regs: Vec<(u8, String, u8, Option<u64>)>,
    used_tables: BTreeSet<usize>,
    need_load16: bool,
    need_load32: bool,
    need_load64: bool,
    need_store16: bool,
    need_store32: bool,
    need_store64: bool,
    need_aes_aese: bool,
    need_aes_aesd: bool,
    need_aes_mc: bool,
    need_aes_imc: bool,
    need_rotr32: bool,
    need_rotr64: bool,
    need_bswap16: bool,
    need_bswap32: bool,
    need_bswap64: bool,
    need_rbit32: bool,
    need_rbit64: bool,
    need_clz32: bool,
    need_clz64: bool,
    need_ashr8: bool,
    need_ashr16: bool,
    need_ashr32: bool,
    need_ashr64: bool,
    need_udiv32: bool,
    need_udiv64: bool,
    need_sdiv32: bool,
    need_sdiv64: bool,
    need_umulh64: bool,
    need_smulh64: bool,
    suppress_mulh_hint: bool,
    cse_names: HashMap<NodeId, String>,
    stmts: Vec<String>,
}

impl<'a> CCodeEmitter<'a> {
    pub(super) fn emit_multi(
        arena: &'a BvArena,
        chunks: &[OutputChunkSpec],
        meta: &EmitMeta<'_>,
    ) -> (String, Vec<DecompiledInput>, Vec<DecompiledTable>) {
        let is_multi_buf = meta.is_multi_buf;
        let fn_name = meta.fn_name;
        let expected_out = meta.expected_out;
        let eval_out = meta.eval_out;
        let expected_bytes_hex = meta.expected_bytes_hex;
        let eval_bytes_hex = meta.eval_bytes_hex;
        let verified = meta.verified;
        // 1. 收集从全部输出根可达的符号输入与查找表
        let emit_roots: Vec<NodeId> = if let Some(pbytes) = meta.single_packed_bytes {
            pbytes.to_vec()
        } else {
            chunks.iter().map(|c| c.root).collect()
        };
        let mut reachable = HashSet::new();
        for &r in &emit_roots {
            arena.visit_reachable(r, &mut reachable);
        }

        let mut raw_mem_addrs: BTreeMap<(u32, u64), Option<u8>> = BTreeMap::new();
        let mut reg_map: BTreeMap<(u8, String), (String, u8, Option<u64>)> = BTreeMap::new();
        let mut used_tables = BTreeSet::new();

        for &id in &reachable {
            match arena.get(id) {
                BvNode::SymMemByte {
                    addr,
                    epoch,
                    sample,
                } => {
                    raw_mem_addrs.insert((*epoch, *addr), *sample);
                }
                BvNode::SymReg {
                    reg_slot,
                    name,
                    width,
                    sample,
                } => {
                    let key = (*reg_slot, name.clone());
                    reg_map
                        .entry(key)
                        .and_modify(|e| {
                            e.1 = e.1.max(*width);
                            if e.2.is_none() {
                                e.2 = *sample;
                            }
                        })
                        .or_insert_with(|| (name.clone(), *width, *sample));
                }
                BvNode::TableLoad { table_id, .. } => {
                    used_tables.insert(*table_id);
                }
                _ => {}
            }
        }

        // 将同版本（同 epoch）且相邻（间隔 <= 16 字节）的符号输入内存归并成连续输入缓冲区 `in_0`, `in_1`
        let mut mem_bufs: Vec<MemBufGroup> = Vec::new();
        let mut mem_map: HashMap<(u64, u32), (usize, usize)> = HashMap::new();
        for ((epoch, addr), sample) in raw_mem_addrs {
            let attach_prev = mem_bufs.last().and_then(|b| {
                let end = b.base_addr.wrapping_add(b.len as u64);
                if b.epoch == epoch && addr >= b.base_addr && addr <= end.wrapping_add(16) {
                    Some(addr - b.base_addr)
                } else {
                    None
                }
            });
            if let Some(off) = attach_prev {
                let bidx = mem_bufs.len() - 1;
                let off_usize = off as usize;
                let buf = &mut mem_bufs[bidx];
                if off_usize >= buf.len {
                    buf.samples.resize(off_usize + 1, None);
                    buf.len = off_usize + 1;
                }
                buf.samples[off_usize] = sample;
                mem_map.insert((addr, epoch), (bidx, off_usize));
            } else {
                let bidx = mem_bufs.len();
                mem_bufs.push(MemBufGroup {
                    name: format!("in_{bidx}"),
                    epoch,
                    base_addr: addr,
                    len: 1,
                    samples: vec![sample],
                });
                mem_map.insert((addr, epoch), (bidx, 0));
            }
        }

        let sym_regs: Vec<(u8, String, u8, Option<u64>)> = reg_map
            .into_iter()
            .map(|((slot, _), (name, w, s))| (slot, name, w, s))
            .collect();

        // 2. 跨全部输出根联合统计父引用次数，一次共享 CSE 抽公共子表达式
        let mut ref_count: HashMap<NodeId, usize> = HashMap::new();
        let mut order: Vec<NodeId> = Vec::new();
        let mut visited = HashSet::new();
        for &r in &emit_roots {
            collect_postorder(arena, r, &mut visited, &mut ref_count, &mut order);
        }
        let root_set: HashSet<NodeId> = emit_roots.iter().copied().collect();

        let mut emitter = Self {
            arena,
            mem_map,
            mem_bufs,
            sym_regs,
            used_tables,
            need_load16: false,
            need_load32: false,
            need_load64: false,
            need_store16: false,
            need_store32: false,
            need_store64: false,
            need_aes_aese: false,
            need_aes_aesd: false,
            need_aes_mc: false,
            need_aes_imc: false,
            need_rotr32: false,
            need_rotr64: false,
            need_bswap16: false,
            need_bswap32: false,
            need_bswap64: false,
            need_rbit32: false,
            need_rbit64: false,
            need_clz32: false,
            need_clz64: false,
            need_ashr8: false,
            need_ashr16: false,
            need_ashr32: false,
            need_ashr64: false,
            need_udiv32: false,
            need_udiv64: false,
            need_sdiv32: false,
            need_sdiv64: false,
            need_umulh64: false,
            need_smulh64: false,
            suppress_mulh_hint: false,
            cse_names: HashMap::new(),
            stmts: Vec::new(),
        };

        // 将引用次数 >= 2 且非叶子的节点提升为局部变量 `t0, t1, ...`
        let mut tmp_idx = 0usize;
        for &id in &order {
            if !is_multi_buf && root_set.contains(&id) {
                continue;
            }
            let rc = ref_count.get(&id).copied().unwrap_or(0);
            if rc >= 2 && !is_leaf_or_trivial(arena, id) {
                let expr = emitter.fmt_expr(id, 0);
                let cname = format!("t{tmp_idx}");
                tmp_idx += 1;
                let ctype = c_uint_type(arena.width(id));
                emitter.stmts.push(format!("    {ctype} {cname} = {expr};"));
                emitter.cse_names.insert(id, cname);
            }
        }

        let mut body_tail = String::new();
        let ret_type = if is_multi_buf {
            for ch in chunks {
                let expr = emitter.fmt_expr(ch.root, 0);
                let off = ch.byte_offset;
                let dst = if off == 0 {
                    "out".to_string()
                } else {
                    format!("out + {off}")
                };
                match ch.byte_len {
                    1 => body_tail.push_str(&format!("    out[{off}] = {expr};\n")),
                    2 => {
                        emitter.need_store16 = true;
                        body_tail.push_str(&format!("    STORE16_LE({dst}, {expr});\n"));
                    }
                    4 => {
                        emitter.need_store32 = true;
                        body_tail.push_str(&format!("    STORE32_LE({dst}, {expr});\n"));
                    }
                    _ => {
                        emitter.need_store64 = true;
                        body_tail.push_str(&format!("    STORE64_LE({dst}, {expr});\n"));
                    }
                }
            }
            "void"
        } else if let Some(pbytes) = meta.single_packed_bytes {
            let n = pbytes.len();
            body_tail.push_str(&format!("    uint8_t out[{n}];\n"));
            for (i, &bid) in pbytes.iter().enumerate() {
                let expr = emitter.fmt_expr(bid, 0);
                body_tail.push_str(&format!("    out[{i}] = {expr};\n"));
            }
            match n {
                2 => {
                    emitter.need_load16 = true;
                    body_tail.push_str("    return LOAD16_LE(out);\n");
                    "uint16_t"
                }
                4 => {
                    emitter.need_load32 = true;
                    body_tail.push_str("    return LOAD32_LE(out);\n");
                    "uint32_t"
                }
                _ => {
                    emitter.need_load64 = true;
                    body_tail.push_str("    return LOAD64_LE(out);\n");
                    "uint64_t"
                }
            }
        } else {
            let root = chunks[0].root;
            let root_expr = emitter.fmt_expr(root, 0);
            body_tail.push_str(&format!("    return {root_expr};\n"));
            c_uint_type(arena.width(root))
        };

        // 3. 拼装完整自包含 C 代码
        let mut code = String::new();
        code.push_str("#include <stdint.h>\n\n");
        let mut any_helper = false;
        if emitter.need_load16 {
            code.push_str("static inline uint16_t LOAD16_LE(const uint8_t *p) { return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8)); }\n");
            any_helper = true;
        }
        if emitter.need_load32 {
            code.push_str("static inline uint32_t LOAD32_LE(const uint8_t *p) { return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24); }\n");
            any_helper = true;
        }
        if emitter.need_load64 {
            code.push_str("static inline uint64_t LOAD64_LE(const uint8_t *p) { return (uint64_t)p[0] | ((uint64_t)p[1] << 8) | ((uint64_t)p[2] << 16) | ((uint64_t)p[3] << 24) | ((uint64_t)p[4] << 32) | ((uint64_t)p[5] << 40) | ((uint64_t)p[6] << 48) | ((uint64_t)p[7] << 56); }\n");
            any_helper = true;
        }
        if emitter.need_store16 {
            code.push_str("static inline void STORE16_LE(uint8_t *p, uint16_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }\n");
            any_helper = true;
        }
        if emitter.need_store32 {
            code.push_str("static inline void STORE32_LE(uint8_t *p, uint32_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24); }\n");
            any_helper = true;
        }
        if emitter.need_store64 {
            code.push_str("static inline void STORE64_LE(uint8_t *p, uint64_t v) { for (int i = 0; i < 8; ++i) p[i] = (uint8_t)(v >> (i * 8)); }\n");
            any_helper = true;
        }
        if emitter.need_rotr32 {
            code.push_str("static inline uint32_t ROTR32(uint32_t x, unsigned n) { return (x >> (n & 31)) | (x << ((32 - n) & 31)); }\n");
            any_helper = true;
        }
        if emitter.need_rotr64 {
            code.push_str("static inline uint64_t ROTR64(uint64_t x, unsigned n) { return (x >> (n & 63)) | (x << ((64 - n) & 63)); }\n");
            any_helper = true;
        }
        if emitter.need_bswap16 {
            code.push_str("static inline uint16_t BSWAP16(uint16_t x) { return (uint16_t)((x << 8) | (x >> 8)); }\n");
            any_helper = true;
        }
        if emitter.need_bswap32 {
            code.push_str(
                "static inline uint32_t BSWAP32(uint32_t x) { return __builtin_bswap32(x); }\n",
            );
            any_helper = true;
        }
        if emitter.need_bswap64 {
            code.push_str(
                "static inline uint64_t BSWAP64(uint64_t x) { return __builtin_bswap64(x); }\n",
            );
            any_helper = true;
        }
        if emitter.need_rbit32 {
            code.push_str("static inline uint32_t RBIT32(uint32_t x) { uint32_t r = 0; for (int i = 0; i < 32; ++i) { r = (r << 1) | (x & 1u); x >>= 1; } return r; }\n");
            any_helper = true;
        }
        if emitter.need_rbit64 {
            code.push_str("static inline uint64_t RBIT64(uint64_t x) { uint64_t r = 0; for (int i = 0; i < 64; ++i) { r = (r << 1) | (x & 1ull); x >>= 1; } return r; }\n");
            any_helper = true;
        }
        if emitter.need_clz32 {
            code.push_str("static inline uint32_t CLZ32(uint32_t x) { return x ? (uint32_t)__builtin_clz(x) : 32u; }\n");
            any_helper = true;
        }
        if emitter.need_clz64 {
            code.push_str("static inline uint64_t CLZ64(uint64_t x) { return x ? (uint64_t)__builtin_clzll(x) : 64ull; }\n");
            any_helper = true;
        }
        if emitter.need_ashr8 {
            code.push_str("static inline uint8_t ASHR8(uint8_t x, uint32_t n) { return (uint8_t)((int8_t)x >> (n & 7u)); }\n");
            any_helper = true;
        }
        if emitter.need_ashr16 {
            code.push_str("static inline uint16_t ASHR16(uint16_t x, uint32_t n) { return (uint16_t)((int16_t)x >> (n & 15u)); }\n");
            any_helper = true;
        }
        if emitter.need_ashr32 {
            code.push_str("static inline uint32_t ASHR32(uint32_t x, uint32_t n) { return (uint32_t)((int32_t)x >> (n & 31u)); }\n");
            any_helper = true;
        }
        if emitter.need_ashr64 {
            code.push_str("static inline uint64_t ASHR64(uint64_t x, uint64_t n) { return (uint64_t)((int64_t)x >> (n & 63u)); }\n");
            any_helper = true;
        }
        if emitter.need_udiv32 {
            code.push_str("static inline uint32_t UDIV32(uint32_t a, uint32_t b) { return b ? (a / b) : 0u; }\n");
            any_helper = true;
        }
        if emitter.need_udiv64 {
            code.push_str("static inline uint64_t UDIV64(uint64_t a, uint64_t b) { return b ? (a / b) : 0ull; }\n");
            any_helper = true;
        }
        if emitter.need_sdiv32 {
            code.push_str("static inline uint32_t SDIV32(uint32_t a, uint32_t b) { int32_t sa = (int32_t)a, sb = (int32_t)b; if (sb == 0) return 0u; if (sa == (-2147483647 - 1) && sb == -1) return a; return (uint32_t)(sa / sb); }\n");
            any_helper = true;
        }
        if emitter.need_sdiv64 {
            code.push_str("static inline uint64_t SDIV64(uint64_t a, uint64_t b) { int64_t sa = (int64_t)a, sb = (int64_t)b; if (sb == 0) return 0ull; if (sa == (-9223372036854775807LL - 1) && sb == -1) return a; return (uint64_t)(sa / sb); }\n");
            any_helper = true;
        }
        if emitter.need_umulh64 {
            code.push_str("#ifdef __SIZEOF_INT128__\nstatic inline uint64_t UMULH64(uint64_t a, uint64_t b) { return (uint64_t)(((unsigned __int128)a * (unsigned __int128)b) >> 64); }\n#else\nstatic inline uint64_t UMULH64(uint64_t a, uint64_t b) { uint64_t a0 = a & 0xffffffffull, a1 = a >> 32, b0 = b & 0xffffffffull, b1 = b >> 32; uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1; uint64_t mid = (p00 >> 32) + (p01 & 0xffffffffull) + (p10 & 0xffffffffull); return p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32); }\n#endif\n");
            any_helper = true;
        }
        if emitter.need_smulh64 {
            code.push_str("#ifdef __SIZEOF_INT128__\nstatic inline uint64_t SMULH64(uint64_t a, uint64_t b) { return (uint64_t)(((__int128)(int64_t)a * (__int128)(int64_t)b) >> 64); }\n#else\nstatic inline uint64_t SMULH64(uint64_t a, uint64_t b) { uint64_t ua = a, ub = b, hi = 0; uint64_t a0 = ua & 0xffffffffull, a1 = ua >> 32, b0 = ub & 0xffffffffull, b1 = ub >> 32; uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1; uint64_t mid = (p00 >> 32) + (p01 & 0xffffffffull) + (p10 & 0xffffffffull); hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32); if ((int64_t)a < 0) hi -= ub; if ((int64_t)b < 0) hi -= ua; return hi; }\n#endif\n");
            any_helper = true;
        }
        if emitter.need_aes_aese
            || emitter.need_aes_aesd
            || emitter.need_aes_mc
            || emitter.need_aes_imc
        {
            emit_c_aes_helpers(
                &mut code,
                emitter.need_aes_aese,
                emitter.need_aes_aesd,
                emitter.need_aes_mc,
                emitter.need_aes_imc,
            );
            any_helper = true;
        }
        if any_helper {
            code.push('\n');
        }

        let safe_fn_name = sanitize_c_ident(fn_name);

        // 函数签名
        let mut params: Vec<String> = Vec::new();
        for buf in &emitter.mem_bufs {
            params.push(format!("const uint8_t *{}", buf.name));
        }
        for (_, name, w, _) in &emitter.sym_regs {
            params.push(format!("{} {}", c_uint_type(*w), name));
        }
        let mut out_tables = Vec::new();
        for &tid in &emitter.used_tables {
            let tbl = &arena.tables[tid];
            out_tables.push(tbl.clone());
            let elem_ty = c_uint_type(tbl.elem_bytes * 8);
            params.push(format!("const {elem_ty} *{}", tbl.name));
        }
        if is_multi_buf {
            params.push("uint8_t *out".to_string());
        }
        let param_str = if params.is_empty() {
            "void".to_string()
        } else {
            params.join(", ")
        };

        code.push_str(&format!("{ret_type} {safe_fn_name}({param_str}) {{\n"));
        for st in &emitter.stmts {
            code.push_str(st);
            code.push('\n');
        }
        code.push_str(&body_tail);
        code.push_str("}\n");

        // 附加输入/表/自校验样本注释，方便逆向工程师直接对照或写单元测试
        code.push_str("\n/* Trace concrete sample:\n");
        let mut out_inputs = Vec::new();
        for buf in &emitter.mem_bufs {
            let hex_bytes = buf
                .samples
                .iter()
                .map(|b| match b {
                    Some(v) => format!("{v:02x}"),
                    None => "??".to_string(),
                })
                .collect::<Vec<_>>()
                .join(" ");
            code.push_str(&format!(
                " *   {} @ 0x{:016x} ({}B) = [{}]\n",
                buf.name, buf.base_addr, buf.len, hex_bytes
            ));
            out_inputs.push(DecompiledInput {
                name: buf.name.clone(),
                kind: "mem",
                addr: Some(buf.base_addr),
                width_bytes: buf.len,
                sample_hex: Some(hex_bytes),
            });
        }
        for (slot, name, w, sample) in &emitter.sym_regs {
            let sh = sample.map(|v| format!("0x{v:x}"));
            code.push_str(&format!(
                " *   {} ({}b) = {}\n",
                name,
                w,
                sh.as_deref().unwrap_or("<unknown>")
            ));
            out_inputs.push(DecompiledInput {
                name: name.clone(),
                kind: if *slot >= 96 { "hle_source" } else { "reg" },
                addr: None,
                width_bytes: (*w as usize) / 8,
                sample_hex: sh,
            });
        }
        for tbl in &out_tables {
            let entries = tbl
                .observed_entries
                .iter()
                .take(16)
                .map(|(k, v)| format!("[0x{k:x}]=0x{v:x}"))
                .collect::<Vec<_>>()
                .join(", ");
            code.push_str(&format!(
                " *   {} @ 0x{:016x} ({}B/elem): {entries}\n",
                tbl.name, tbl.base_addr, tbl.elem_bytes
            ));
        }
        if is_multi_buf {
            if let Some(exp_hex) = expected_bytes_hex {
                code.push_str(&format!(" *   expected_output  = [{exp_hex}]\n"));
            }
            if let Some(ev_hex) = eval_bytes_hex {
                code.push_str(&format!(" *   evaluated_output = [{ev_hex}]\n"));
            }
        } else {
            if let Some(exp) = expected_out {
                code.push_str(&format!(" *   expected_output  = 0x{exp:x}\n"));
            }
            if let Some(ev) = eval_out {
                code.push_str(&format!(" *   evaluated_output = 0x{ev:x}\n"));
            }
        }
        code.push_str(&format!(" *   verified         = {verified:?}\n"));
        code.push_str(" */\n");

        (code, out_inputs, out_tables)
    }

    /// 识别连续小端输入字节加载链：`in_k[off] | (in_k[off+1] << 8) | ...` -> `(buf_idx, off)`
    fn match_le_mem_load(&self, root_or: NodeId, width: u8) -> Option<(usize, usize)> {
        let num_bytes = (width / 8) as usize;
        let mut terms = Vec::with_capacity(num_bytes);
        let mut stack = vec![root_or];
        while let Some(cur) = stack.pop() {
            if cur != root_or && self.cse_names.contains_key(&cur) {
                return None;
            }
            if let BvNode::BinOp {
                op: BvBinOp::Or,
                a,
                b,
                width: w,
            } = self.arena.get(cur)
            {
                if *w == width {
                    stack.push(*b);
                    stack.push(*a);
                    continue;
                }
            }
            terms.push(cur);
            if terms.len() > num_bytes {
                return None;
            }
        }
        if terms.len() != num_bytes {
            return None;
        }
        let mut lanes: Vec<Option<(usize, usize, u64)>> = vec![None; num_bytes];
        for term in terms {
            if self.cse_names.contains_key(&term) {
                return None;
            }
            let (inner, lane) = match self.arena.get(term) {
                BvNode::BinOp {
                    op: BvBinOp::Shl,
                    a,
                    b,
                    ..
                } => {
                    let sh = self.arena.as_const(*b)?;
                    if !sh.is_multiple_of(8) || sh >= u64::from(width) {
                        return None;
                    }
                    (*a, (sh / 8) as usize)
                }
                _ => (term, 0usize),
            };
            let (addr, epoch) = self.extract_sym_mem_key(inner)?;
            let &(bidx, off) = self.mem_map.get(&(addr, epoch))?;
            if lane >= num_bytes || lanes[lane].is_some() {
                return None;
            }
            lanes[lane] = Some((bidx, off, addr));
        }
        let (bidx0, off0, addr0) = lanes[0]?;
        for (i, item) in lanes.iter().enumerate().skip(1) {
            let (bi, oi, ai) = (*item)?;
            if bi != bidx0 || oi != off0 + i || ai != addr0.wrapping_add(i as u64) {
                return None;
            }
        }
        Some((bidx0, off0))
    }

    fn extract_sym_mem_key(&self, mut id: NodeId) -> Option<(u64, u32)> {
        loop {
            if self.cse_names.contains_key(&id) {
                return None;
            }
            match self.arena.get(id) {
                BvNode::SymMemByte { addr, epoch, .. } => return Some((*addr, *epoch)),
                BvNode::UnOp {
                    op: BvUnOp::ZExt,
                    x,
                    ..
                } => id = *x,
                BvNode::BinOp {
                    op: BvBinOp::And,
                    a,
                    b,
                    ..
                } if self.arena.as_const(*b) == Some(0xFF) => id = *a,
                _ => return None,
            }
        }
    }

    fn fmt_expr(&mut self, id: NodeId, parent_prec: u8) -> String {
        if let Some(name) = self.cse_names.get(&id) {
            return name.clone();
        }
        match self.arena.get(id).clone() {
            BvNode::Const { val, width } => {
                if width > 32 {
                    if val <= 9 {
                        format!("{val}ULL")
                    } else {
                        format!("0x{val:x}ULL")
                    }
                } else if val <= 9 {
                    format!("{val}u")
                } else {
                    format!("0x{val:x}u")
                }
            }
            BvNode::SymReg { name, .. } => name,
            BvNode::SymMemByte { addr, epoch, .. } => {
                if let Some(&(bidx, off)) = self.mem_map.get(&(addr, epoch)) {
                    format!("{}[{off}]", self.mem_bufs[bidx].name)
                } else {
                    format!("MEM_U8(0x{addr:x}ULL)")
                }
            }
            BvNode::TableLoad { table_id, idx, .. } => {
                let sidx = self.fmt_expr(idx, 0);
                format!("{}[{sidx}]", self.arena.tables[table_id].name)
            }
            BvNode::AesOp {
                kind,
                state_lo,
                state_hi,
                key_lo,
                key_hi,
                hi_half,
            } => {
                let slo = self.fmt_expr(state_lo, 0);
                let shi = self.fmt_expr(state_hi, 0);
                let half = if hi_half { "HI" } else { "LO" };
                match kind {
                    AesOpKind::Aese => {
                        self.need_aes_aese = true;
                        let klo = key_lo
                            .map(|k| self.fmt_expr(k, 0))
                            .unwrap_or_else(|| "0ULL".to_string());
                        let khi = key_hi
                            .map(|k| self.fmt_expr(k, 0))
                            .unwrap_or_else(|| "0ULL".to_string());
                        format!("AES_AESE_{half}({slo}, {shi}, {klo}, {khi})")
                    }
                    AesOpKind::Aesd => {
                        self.need_aes_aesd = true;
                        let klo = key_lo
                            .map(|k| self.fmt_expr(k, 0))
                            .unwrap_or_else(|| "0ULL".to_string());
                        let khi = key_hi
                            .map(|k| self.fmt_expr(k, 0))
                            .unwrap_or_else(|| "0ULL".to_string());
                        format!("AES_AESD_{half}({slo}, {shi}, {klo}, {khi})")
                    }
                    AesOpKind::Aesmc => {
                        self.need_aes_mc = true;
                        format!("AES_MC_{half}({slo}, {shi})")
                    }
                    AesOpKind::Aesimc => {
                        self.need_aes_imc = true;
                        format!("AES_IMC_{half}({slo}, {shi})")
                    }
                }
            }
            BvNode::Opaque { asm, width, .. } => {
                let safe = asm.replace("*/", "* /").replace("/*", "/ *");
                let lit = if width > 32 { "0ULL" } else { "0u" };
                format!("(/* opaque: {safe} */ {lit})")
            }
            BvNode::Extract { x, lsb, width } => {
                let sx = self.fmt_expr(x, 14);
                let mask = width_mask(width);
                let ty = c_uint_type(width);
                let suffix = if width > 32 || self.arena.width(x) > 32 {
                    "ULL"
                } else {
                    "u"
                };
                if lsb == 0 {
                    format!("({ty})({sx} & 0x{mask:x}{suffix})")
                } else {
                    format!("({ty})(({sx} >> {lsb}u) & 0x{mask:x}{suffix})")
                }
            }
            BvNode::UnOp { op, x, width } => match op {
                BvUnOp::Not => {
                    let sx = self.fmt_expr(x, 14);
                    if width < 32 {
                        let ty = c_uint_type(width);
                        wrap_prec(format!("({ty})(~(uint32_t){sx})"), 14, parent_prec)
                    } else {
                        wrap_prec(format!("~{sx}"), 14, parent_prec)
                    }
                }
                BvUnOp::Neg => {
                    let sx = self.fmt_expr(x, 14);
                    if width < 32 {
                        let ty = c_uint_type(width);
                        wrap_prec(format!("({ty})(-(uint32_t){sx})"), 14, parent_prec)
                    } else {
                        wrap_prec(format!("-{sx}"), 14, parent_prec)
                    }
                }
                BvUnOp::Bswap => {
                    let sx = self.fmt_expr(x, 0);
                    if width <= 16 {
                        self.need_bswap16 = true;
                        format!("BSWAP16({sx})")
                    } else if width <= 32 {
                        self.need_bswap32 = true;
                        format!("BSWAP32({sx})")
                    } else {
                        self.need_bswap64 = true;
                        format!("BSWAP64({sx})")
                    }
                }
                BvUnOp::Rbit => {
                    let sx = self.fmt_expr(x, 0);
                    if width <= 32 {
                        self.need_rbit32 = true;
                        format!("RBIT32({sx})")
                    } else {
                        self.need_rbit64 = true;
                        format!("RBIT64({sx})")
                    }
                }
                BvUnOp::Clz => {
                    let sx = self.fmt_expr(x, 0);
                    if width <= 32 {
                        self.need_clz32 = true;
                        format!("CLZ32({sx})")
                    } else {
                        self.need_clz64 = true;
                        format!("CLZ64({sx})")
                    }
                }
                BvUnOp::ZExt | BvUnOp::Trunc => {
                    let sx = self.fmt_expr(x, 14);
                    let ty = c_uint_type(width);
                    wrap_prec(format!("({ty}){sx}"), 14, parent_prec)
                }
                BvUnOp::SExt => {
                    let from_w = self.arena.width(x);
                    let sx = self.fmt_expr(x, 14);
                    let sty = c_int_type(from_w);
                    let uty = c_uint_type(width);
                    wrap_prec(format!("({uty})({sty}){sx}"), 14, parent_prec)
                }
            },
            BvNode::BinOp { op, a, b, width } => {
                if op == BvBinOp::Or && matches!(width, 16 | 32 | 64) {
                    if let Some((bidx, off)) = self.match_le_mem_load(id, width) {
                        let ptr = if off == 0 {
                            self.mem_bufs[bidx].name.clone()
                        } else {
                            format!("{} + {off}", self.mem_bufs[bidx].name)
                        };
                        return match width {
                            16 => {
                                self.need_load16 = true;
                                format!("LOAD16_LE({ptr})")
                            }
                            32 => {
                                self.need_load32 = true;
                                format!("LOAD32_LE({ptr})")
                            }
                            _ => {
                                self.need_load64 = true;
                                format!("LOAD64_LE({ptr})")
                            }
                        };
                    }
                }
                if op == BvBinOp::Ror {
                    let sa = self.fmt_expr(a, 0);
                    let sb = self.fmt_expr(b, 0);
                    return if width <= 32 {
                        self.need_rotr32 = true;
                        format!("ROTR32({sa}, {sb})")
                    } else {
                        self.need_rotr64 = true;
                        format!("ROTR64({sa}, {sb})")
                    };
                }
                if op == BvBinOp::UMulh {
                    self.need_umulh64 = true;
                    let sa = self.fmt_expr(a, 0);
                    let sb = self.fmt_expr(b, 0);
                    let hint = if self.suppress_mulh_hint {
                        String::new()
                    } else {
                        self.arena
                            .as_const(b)
                            .and_then(|m| detect_magic_udiv(m, 0))
                            .map(|d| format!(" /* ~= / {d} */"))
                            .unwrap_or_default()
                    };
                    return format!("UMULH64({sa}, {sb}){hint}");
                }
                if op == BvBinOp::SMulh {
                    self.need_smulh64 = true;
                    let sa = self.fmt_expr(a, 0);
                    let sb = self.fmt_expr(b, 0);
                    let hint = if self.suppress_mulh_hint {
                        String::new()
                    } else {
                        self.arena
                            .as_const(b)
                            .and_then(|m| detect_magic_sdiv(m, 0))
                            .map(|d| format!(" /* ~= / {d} */"))
                            .unwrap_or_default()
                    };
                    return format!("SMULH64({sa}, {sb}){hint}");
                }
                if op == BvBinOp::Ashr {
                    let hint = self
                        .arena
                        .as_const(b)
                        .and_then(|sh| {
                            if let BvNode::BinOp {
                                op: BvBinOp::SMulh,
                                b: mul_rhs,
                                ..
                            } = self.arena.get(a)
                            {
                                self.arena
                                    .as_const(*mul_rhs)
                                    .and_then(|m| detect_magic_sdiv(m, sh as u32))
                            } else {
                                None
                            }
                        })
                        .map(|d| format!(" /* ~= / {d} */"))
                        .unwrap_or_default();
                    let prev_sup = self.suppress_mulh_hint;
                    if !hint.is_empty() {
                        self.suppress_mulh_hint = true;
                    }
                    let sa = self.fmt_expr(a, 0);
                    self.suppress_mulh_hint = prev_sup;
                    let sb = self.fmt_expr(b, 0);
                    return if width <= 8 {
                        self.need_ashr8 = true;
                        format!("ASHR8({sa}, {sb}){hint}")
                    } else if width <= 16 {
                        self.need_ashr16 = true;
                        format!("ASHR16({sa}, {sb}){hint}")
                    } else if width <= 32 {
                        self.need_ashr32 = true;
                        format!("ASHR32({sa}, {sb}){hint}")
                    } else {
                        self.need_ashr64 = true;
                        format!("ASHR64({sa}, {sb}){hint}")
                    };
                }
                if op == BvBinOp::UDiv {
                    let sa = self.fmt_expr(a, 0);
                    let sb = self.fmt_expr(b, 0);
                    return if width <= 32 {
                        self.need_udiv32 = true;
                        format!("UDIV32({sa}, {sb})")
                    } else {
                        self.need_udiv64 = true;
                        format!("UDIV64({sa}, {sb})")
                    };
                }
                if op == BvBinOp::SDiv {
                    let sa = self.fmt_expr(a, 0);
                    let sb = self.fmt_expr(b, 0);
                    return if width <= 32 {
                        self.need_sdiv32 = true;
                        format!("SDIV32({sa}, {sb})")
                    } else {
                        self.need_sdiv64 = true;
                        format!("SDIV64({sa}, {sb})")
                    };
                }
                if matches!(op, BvBinOp::Shl | BvBinOp::Lshr) {
                    let sym = if op == BvBinOp::Shl { "<<" } else { ">>" };
                    let hint = if op == BvBinOp::Lshr && width >= 32 {
                        self.arena
                            .as_const(b)
                            .and_then(|sh| {
                                if let BvNode::BinOp {
                                    op: BvBinOp::UMulh,
                                    b: mul_rhs,
                                    ..
                                } = self.arena.get(a)
                                {
                                    self.arena
                                        .as_const(*mul_rhs)
                                        .and_then(|m| detect_magic_udiv(m, sh as u32))
                                } else {
                                    None
                                }
                            })
                            .map(|d| format!(" /* ~= / {d} */"))
                            .unwrap_or_default()
                    } else {
                        String::new()
                    };
                    let prev_sup = self.suppress_mulh_hint;
                    if !hint.is_empty() {
                        self.suppress_mulh_hint = true;
                    }
                    let sa_raw = self.fmt_expr(a, 14);
                    self.suppress_mulh_hint = prev_sup;
                    let sa = if width < 32 {
                        format!("(uint32_t){sa_raw}")
                    } else {
                        sa_raw
                    };
                    let mask = width.saturating_sub(1);
                    let sb = if let Some(cv) = self.arena.as_const(b) {
                        format!("{}u", cv % u64::from(width.max(1)))
                    } else {
                        let raw_b = self.fmt_expr(b, 14);
                        format!("({raw_b} & {mask}u)")
                    };
                    if width < 32 {
                        let ty = c_uint_type(width);
                        return wrap_prec(format!("({ty})({sa} {sym} {sb})"), 14, parent_prec);
                    }
                    return wrap_prec(format!("{sa} {sym} {sb}{hint}"), 11, parent_prec);
                }
                let (sym, prec, child_l_prec, child_r_prec) = match op {
                    BvBinOp::Mul => ("*", 13, 13, 14),
                    BvBinOp::Add => ("+", 12, 12, 13),
                    BvBinOp::Sub => ("-", 12, 12, 13),
                    // 混合位运算与算术/移位时给子表达式加括号（同时满足 GCC `-Werror=parentheses` 与 Clang `-Wbitwise-op-parentheses`）
                    BvBinOp::And => ("&", 8, 13, 13),
                    BvBinOp::Xor => ("^", 7, 13, 13),
                    BvBinOp::Or => ("|", 6, 13, 13),
                    BvBinOp::Ror
                    | BvBinOp::Ashr
                    | BvBinOp::UDiv
                    | BvBinOp::SDiv
                    | BvBinOp::UMulh
                    | BvBinOp::SMulh
                    | BvBinOp::Shl
                    | BvBinOp::Lshr => unreachable!(),
                };
                if width < 32 {
                    let sa = self.fmt_expr(a, 14);
                    let sb = self.fmt_expr(b, 14);
                    let ty = c_uint_type(width);
                    return wrap_prec(
                        format!("({ty})((uint32_t){sa} {sym} (uint32_t){sb})"),
                        14,
                        parent_prec,
                    );
                }
                // 当父节点是移位（prec==11）或异构位运算时强制保留外层括号，避免 `-Wshift-op-parentheses`
                let sa = self.fmt_expr(a, child_l_prec);
                let sb = self.fmt_expr(b, child_r_prec);
                wrap_prec(format!("{sa} {sym} {sb}"), prec, parent_prec)
            }
        }
    }
}

fn emit_c_aes_helpers(code: &mut String, aese: bool, aesd: bool, mc: bool, imc: bool) {
    let push_table = |out: &mut String, name: &str, tbl: &[u8; 256]| {
        out.push_str(&format!("static const uint8_t {name}[256] = {{"));
        for (i, &b) in tbl.iter().enumerate() {
            if i % 16 == 0 {
                out.push_str("\n    ");
            }
            out.push_str(&format!("0x{b:02x}"));
            if i + 1 < 256 {
                out.push_str(", ");
            }
        }
        out.push_str("\n};\n");
    };
    code.push_str("static inline uint64_t aes_pack64(const uint8_t *p) { uint64_t r = 0; for (int i = 0; i < 8; ++i) r |= ((uint64_t)p[i] << (i * 8)); return r; }\n");
    code.push_str("static inline void aes_unpack128(uint64_t lo, uint64_t hi, uint8_t out[16]) { for (int i = 0; i < 8; ++i) { out[i] = (uint8_t)(lo >> (i * 8)); out[i + 8] = (uint8_t)(hi >> (i * 8)); } }\n");
    if aese {
        push_table(code, "AES_SBOX", &AES_SBOX);
        code.push_str("static inline void AES_AESE_128(uint64_t slo, uint64_t shi, uint64_t klo, uint64_t khi, uint8_t out[16]) { uint8_t s[16]; aes_unpack128(slo ^ klo, shi ^ khi, s); for (int c = 0; c < 4; ++c) for (int r = 0; r < 4; ++r) out[c * 4 + r] = AES_SBOX[s[((c + r) & 3) * 4 + r]]; }\n");
        code.push_str("static inline uint64_t AES_AESE_LO(uint64_t slo, uint64_t shi, uint64_t klo, uint64_t khi) { uint8_t o[16]; AES_AESE_128(slo, shi, klo, khi, o); return aes_pack64(o); }\n");
        code.push_str("static inline uint64_t AES_AESE_HI(uint64_t slo, uint64_t shi, uint64_t klo, uint64_t khi) { uint8_t o[16]; AES_AESE_128(slo, shi, klo, khi, o); return aes_pack64(o + 8); }\n");
    }
    if aesd {
        push_table(code, "AES_INV_SBOX", &AES_INV_SBOX);
        code.push_str("static inline void AES_AESD_128(uint64_t slo, uint64_t shi, uint64_t klo, uint64_t khi, uint8_t out[16]) { uint8_t s[16]; aes_unpack128(slo ^ klo, shi ^ khi, s); for (int c = 0; c < 4; ++c) for (int r = 0; r < 4; ++r) out[c * 4 + r] = AES_INV_SBOX[s[((c + 4 - r) & 3) * 4 + r]]; }\n");
        code.push_str("static inline uint64_t AES_AESD_LO(uint64_t slo, uint64_t shi, uint64_t klo, uint64_t khi) { uint8_t o[16]; AES_AESD_128(slo, shi, klo, khi, o); return aes_pack64(o); }\n");
        code.push_str("static inline uint64_t AES_AESD_HI(uint64_t slo, uint64_t shi, uint64_t klo, uint64_t khi) { uint8_t o[16]; AES_AESD_128(slo, shi, klo, khi, o); return aes_pack64(o + 8); }\n");
    }
    if mc || imc {
        code.push_str("static inline uint8_t aes_xtime(uint8_t x) { return (uint8_t)((x << 1) ^ ((x & 0x80u) ? 0x1bu : 0u)); }\n");
    }
    if mc {
        code.push_str("static inline void AES_MC_128(uint64_t slo, uint64_t shi, uint8_t out[16]) { uint8_t s[16]; aes_unpack128(slo, shi, s); for (int c = 0; c < 4; ++c) { uint8_t b0 = s[c*4], b1 = s[c*4+1], b2 = s[c*4+2], b3 = s[c*4+3]; uint8_t x0 = aes_xtime(b0), x1 = aes_xtime(b1), x2 = aes_xtime(b2), x3 = aes_xtime(b3); out[c*4] = x0 ^ x1 ^ b1 ^ b2 ^ b3; out[c*4+1] = b0 ^ x1 ^ x2 ^ b2 ^ b3; out[c*4+2] = b0 ^ b1 ^ x2 ^ x3 ^ b3; out[c*4+3] = x0 ^ b0 ^ b1 ^ b2 ^ x3; } }\n");
        code.push_str("static inline uint64_t AES_MC_LO(uint64_t slo, uint64_t shi) { uint8_t o[16]; AES_MC_128(slo, shi, o); return aes_pack64(o); }\n");
        code.push_str("static inline uint64_t AES_MC_HI(uint64_t slo, uint64_t shi) { uint8_t o[16]; AES_MC_128(slo, shi, o); return aes_pack64(o + 8); }\n");
    }
    if imc {
        code.push_str("static inline uint8_t aes_gmul(uint8_t a, uint8_t b) { uint8_t p = 0; for (int i = 0; i < 8; ++i) { if (b & 1u) p ^= a; a = aes_xtime(a); b >>= 1; } return p; }\n");
        code.push_str("static inline void AES_IMC_128(uint64_t slo, uint64_t shi, uint8_t out[16]) { uint8_t s[16]; aes_unpack128(slo, shi, s); for (int c = 0; c < 4; ++c) { uint8_t b0 = s[c*4], b1 = s[c*4+1], b2 = s[c*4+2], b3 = s[c*4+3]; out[c*4] = aes_gmul(b0, 0x0e) ^ aes_gmul(b1, 0x0b) ^ aes_gmul(b2, 0x0d) ^ aes_gmul(b3, 0x09); out[c*4+1] = aes_gmul(b0, 0x09) ^ aes_gmul(b1, 0x0e) ^ aes_gmul(b2, 0x0b) ^ aes_gmul(b3, 0x0d); out[c*4+2] = aes_gmul(b0, 0x0d) ^ aes_gmul(b1, 0x09) ^ aes_gmul(b2, 0x0e) ^ aes_gmul(b3, 0x0b); out[c*4+3] = aes_gmul(b0, 0x0b) ^ aes_gmul(b1, 0x0d) ^ aes_gmul(b2, 0x09) ^ aes_gmul(b3, 0x0e); } }\n");
        code.push_str("static inline uint64_t AES_IMC_LO(uint64_t slo, uint64_t shi) { uint8_t o[16]; AES_IMC_128(slo, shi, o); return aes_pack64(o); }\n");
        code.push_str("static inline uint64_t AES_IMC_HI(uint64_t slo, uint64_t shi) { uint8_t o[16]; AES_IMC_128(slo, shi, o); return aes_pack64(o + 8); }\n");
    }
}

fn sanitize_c_ident(raw: &str) -> String {
    const C_KEYWORDS: &[&str] = &[
        "auto",
        "break",
        "case",
        "char",
        "const",
        "continue",
        "default",
        "do",
        "double",
        "else",
        "enum",
        "extern",
        "float",
        "for",
        "goto",
        "if",
        "inline",
        "int",
        "long",
        "register",
        "restrict",
        "return",
        "short",
        "signed",
        "sizeof",
        "static",
        "struct",
        "switch",
        "typedef",
        "union",
        "unsigned",
        "void",
        "volatile",
        "while",
        "uint8_t",
        "uint16_t",
        "uint32_t",
        "uint64_t",
        "int8_t",
        "int16_t",
        "int32_t",
        "int64_t",
        "out",
        "LOAD16_LE",
        "LOAD32_LE",
        "LOAD64_LE",
        "STORE16_LE",
        "STORE32_LE",
        "STORE64_LE",
        "AES_SBOX",
        "AES_INV_SBOX",
        "AES_AESE_128",
        "AES_AESE_LO",
        "AES_AESE_HI",
        "AES_AESD_128",
        "AES_AESD_LO",
        "AES_AESD_HI",
        "AES_MC_128",
        "AES_MC_LO",
        "AES_MC_HI",
        "AES_IMC_128",
        "AES_IMC_LO",
        "AES_IMC_HI",
        "aes_pack64",
        "aes_unpack128",
        "aes_xtime",
        "aes_gmul",
        "ROTR32",
        "ROTR64",
        "BSWAP16",
        "BSWAP32",
        "BSWAP64",
        "RBIT32",
        "RBIT64",
        "CLZ32",
        "CLZ64",
        "ASHR8",
        "ASHR16",
        "ASHR32",
        "ASHR64",
        "UDIV32",
        "UDIV64",
        "SDIV32",
        "SDIV64",
        "UMULH64",
        "SMULH64",
    ];
    let trimmed = raw.trim();
    let mut out = String::with_capacity(trimmed.len());
    for (i, ch) in trimmed.chars().enumerate() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if i == 0 && ch.is_ascii_digit() {
                out.push('_');
            }
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() || out.chars().all(|c| c == '_') || C_KEYWORDS.contains(&out.as_str()) {
        "decompiled_slice".to_string()
    } else {
        out
    }
}

/// 魔数无符号除法反推：识别编译器生成的 `UMULH64(x, M) >> s`（如 `/ 1000`、`/ 60000`）
fn detect_magic_udiv(magic: u64, shift: u32) -> Option<u64> {
    if magic < (1u64 << 32) || shift >= 64 {
        return None;
    }
    let total_shift = 64 + shift;
    if total_shift >= 127 {
        return None;
    }
    let numer = 1u128 << total_shift;
    let d128 = numer.div_ceil(u128::from(magic));
    if d128 < 3 || d128 > u128::from(u32::MAX) {
        return None;
    }
    let d = d128 as u64;
    let hi_mult = (u64::MAX / d).saturating_mul(d);
    for &probe in &[
        0u64,
        d - 1,
        d,
        d.saturating_mul(7) + 1,
        d.saturating_mul(12345),
        hi_mult.saturating_sub(1),
        u64::MAX,
    ] {
        let got = ((u128::from(probe) * u128::from(magic)) >> total_shift) as u64;
        if got != probe / d {
            return None;
        }
    }
    Some(d)
}

/// 魔数有符号除法反推：识别编译器生成的 `SMULH64(x, M) >> s`（如 `/ 1000`、`/ 60000`）
fn detect_magic_sdiv(magic: u64, shift: u32) -> Option<u64> {
    let m = magic as i64;
    if m <= 0 || (m as u64) < (1u64 << 32) || shift >= 63 {
        return None;
    }
    let total_shift = 64 + shift;
    if total_shift >= 127 {
        return None;
    }
    let numer = 1u128 << total_shift;
    let d128 = numer.div_ceil(m as u128);
    if d128 < 3 || d128 > u128::from(u32::MAX) {
        return None;
    }
    let d = d128 as u64;
    let di = d as i64;
    let hi_mult = (i64::MAX / di).saturating_mul(di);
    for &probe in &[
        0i64,
        di - 1,
        di,
        di.saturating_mul(19) + 1,
        di.saturating_mul(10000),
        hi_mult.saturating_sub(1),
        i64::MAX,
    ] {
        let got = ((i128::from(probe) * i128::from(m)) >> total_shift) as i64;
        if got != probe / di {
            return None;
        }
    }
    Some(d)
}

fn c_uint_type(width: u8) -> &'static str {
    match width {
        0..=8 => "uint8_t",
        9..=16 => "uint16_t",
        17..=32 => "uint32_t",
        _ => "uint64_t",
    }
}

fn c_int_type(width: u8) -> &'static str {
    match width {
        0..=8 => "int8_t",
        9..=16 => "int16_t",
        17..=32 => "int32_t",
        _ => "int64_t",
    }
}

fn wrap_prec(s: String, prec: u8, parent_prec: u8) -> String {
    if prec < parent_prec {
        format!("({s})")
    } else {
        s
    }
}

fn is_leaf_or_trivial(arena: &BvArena, id: NodeId) -> bool {
    match arena.get(id) {
        BvNode::Const { .. } | BvNode::SymReg { .. } | BvNode::SymMemByte { .. } => true,
        BvNode::UnOp {
            op: BvUnOp::ZExt | BvUnOp::Trunc,
            x,
            ..
        } => matches!(
            arena.get(*x),
            BvNode::SymMemByte { .. } | BvNode::SymReg { .. }
        ),
        _ => false,
    }
}

fn collect_postorder(
    arena: &BvArena,
    id: NodeId,
    visited: &mut HashSet<NodeId>,
    ref_count: &mut HashMap<NodeId, usize>,
    order: &mut Vec<NodeId>,
) {
    *ref_count.entry(id).or_insert(0) += 1;
    if !visited.insert(id) {
        return;
    }
    match arena.get(id) {
        BvNode::Const { .. } | BvNode::SymReg { .. } | BvNode::SymMemByte { .. } => {}
        BvNode::UnOp { x, .. } | BvNode::Extract { x, .. } => {
            collect_postorder(arena, *x, visited, ref_count, order);
        }
        BvNode::BinOp { a, b, .. } => {
            collect_postorder(arena, *a, visited, ref_count, order);
            collect_postorder(arena, *b, visited, ref_count, order);
        }
        BvNode::TableLoad { idx, .. } => {
            collect_postorder(arena, *idx, visited, ref_count, order);
        }
        BvNode::AesOp {
            state_lo,
            state_hi,
            key_lo,
            key_hi,
            ..
        } => {
            collect_postorder(arena, *state_lo, visited, ref_count, order);
            collect_postorder(arena, *state_hi, visited, ref_count, order);
            if let Some(k) = key_lo {
                collect_postorder(arena, *k, visited, ref_count, order);
            }
            if let Some(k) = key_hi {
                collect_postorder(arena, *k, visited, ref_count, order);
            }
        }
        BvNode::Opaque { .. } => {
            // Opaque 在 C/SMT2 导出中作为独立占位符，不遍历其 args，避免产生未被引用的 CSE 临时变量
        }
    }
    order.push(id);
}

/// 将化简后的 Bit-Vector DAG（支持多输出缓冲区）导出为标准 `QF_BV` / `QF_UFBV` SMT-LIB2（可直接喂给 Z3 / Bitwuzla）
pub(super) fn emit_smt2_multi(arena: &BvArena, chunks: &[OutputChunkSpec]) -> String {
    let mut visited = HashSet::new();
    let mut ref_count = HashMap::new();
    let mut order = Vec::new();
    for ch in chunks {
        collect_postorder(arena, ch.root, &mut visited, &mut ref_count, &mut order);
    }

    let has_uf = order.iter().any(|&id| {
        matches!(
            arena.get(id),
            BvNode::TableLoad { .. } | BvNode::AesOp { .. }
        )
    });
    let mut out = if has_uf {
        String::from("(set-logic QF_UFBV)\n")
    } else {
        String::from("(set-logic QF_BV)\n")
    };
    let mut declared_syms = BTreeSet::new();
    let mut declared_tables: HashMap<(usize, u8), String> = HashMap::new();
    let mut declared_aes: HashSet<(AesOpKind, bool)> = HashSet::new();
    let mut names: HashMap<NodeId, String> = HashMap::new();

    for &id in &order {
        match arena.get(id) {
            BvNode::SymReg { name, width, .. } => {
                if declared_syms.insert(name.clone()) {
                    out.push_str(&format!("(declare-const {name} (_ BitVec {width}))\n"));
                }
                names.insert(id, name.clone());
            }
            BvNode::SymMemByte { addr, epoch, .. } => {
                let name = if *epoch == 0 {
                    format!("mem_{addr:x}")
                } else {
                    format!("mem_{addr:x}_v{epoch}")
                };
                if declared_syms.insert(name.clone()) {
                    out.push_str(&format!("(declare-const {name} (_ BitVec 8))\n"));
                }
                names.insert(id, name);
            }
            BvNode::Opaque { asm, width, .. } => {
                let name = format!("opaque_{id}");
                let safe_asm = asm.replace('\n', " ");
                out.push_str(&format!(
                    "; unmodeled opaque instruction: {safe_asm}\n(declare-const {name} (_ BitVec {width}))\n"
                ));
                names.insert(id, name);
            }
            BvNode::TableLoad {
                table_id,
                idx,
                width,
                ..
            } => {
                let idx_w = arena.width(*idx).max(1);
                let key = (*table_id, idx_w);
                if let std::collections::hash_map::Entry::Vacant(ent) = declared_tables.entry(key) {
                    let tname = format!("sbox_{table_id}_w{idx_w}");
                    out.push_str(&format!(
                        "(declare-fun {tname} ((_ BitVec {idx_w})) (_ BitVec {width}))\n"
                    ));
                    for (&k, &v) in &arena.tables[*table_id].observed_entries {
                        let km = k & width_mask(idx_w);
                        let vm = v & width_mask(*width);
                        out.push_str(&format!(
                            "(assert (= ({tname} (_ bv{km} {idx_w})) (_ bv{vm} {width})))\n"
                        ));
                    }
                    ent.insert(tname);
                }
            }
            BvNode::AesOp { kind, hi_half, .. } if declared_aes.insert((*kind, *hi_half)) => {
                let fname = smt_aes_fn_name(*kind, *hi_half);
                if matches!(kind, AesOpKind::Aese | AesOpKind::Aesd) {
                    out.push_str(&format!(
                        "(declare-fun {fname} ((_ BitVec 64) (_ BitVec 64) (_ BitVec 64) (_ BitVec 64)) (_ BitVec 64))\n"
                    ));
                } else {
                    out.push_str(&format!(
                        "(declare-fun {fname} ((_ BitVec 64) (_ BitVec 64)) (_ BitVec 64))\n"
                    ));
                }
            }
            _ => {}
        }
    }

    for &id in &order {
        if names.contains_key(&id) {
            continue;
        }
        let w = arena.width(id).max(1);
        let expr = match arena.get(id) {
            BvNode::Const { val, width } => format!("(_ bv{val} {})", (*width).max(1)),
            BvNode::UnOp { op, x, width } => {
                let sx = &names[x];
                let xw = arena.width(*x).max(1);
                let tw = (*width).max(1);
                match op {
                    BvUnOp::Not => format!("(bvnot {sx})"),
                    BvUnOp::Neg => format!("(bvneg {sx})"),
                    BvUnOp::ZExt => format!("((_ zero_extend {}) {sx})", tw.saturating_sub(xw)),
                    BvUnOp::SExt => format!("((_ sign_extend {}) {sx})", tw.saturating_sub(xw)),
                    BvUnOp::Trunc => {
                        let hi = tw.min(xw).saturating_sub(1);
                        format!("((_ extract {hi} 0) {sx})")
                    }
                    BvUnOp::Bswap => smt_bswap(sx, tw),
                    BvUnOp::Rbit => smt_rbit(sx, tw),
                    BvUnOp::Clz => smt_clz(sx, tw),
                }
            }
            BvNode::Extract { x, lsb, width } => {
                let sx = &names[x];
                let xw = arena.width(*x).max(1);
                let tw = (*width).max(1);
                let lo = (*lsb).min(xw - 1);
                let hi = lo.saturating_add(tw - 1).min(xw - 1);
                format!("((_ extract {hi} {lo}) {sx})")
            }
            BvNode::BinOp { op, a, b, width } => {
                let sa = &names[a];
                let sb = &names[b];
                let tw = (*width).max(1);
                let sb_mod = smt_shift_mod(sb, tw);
                match op {
                    BvBinOp::Add => format!("(bvadd {sa} {sb})"),
                    BvBinOp::Sub => format!("(bvsub {sa} {sb})"),
                    BvBinOp::Mul => format!("(bvmul {sa} {sb})"),
                    BvBinOp::UMulh => format!(
                        "((_ extract 127 64) (bvmul ((_ zero_extend 64) {sa}) ((_ zero_extend 64) {sb})))"
                    ),
                    BvBinOp::SMulh => format!(
                        "((_ extract 127 64) (bvmul ((_ sign_extend 64) {sa}) ((_ sign_extend 64) {sb})))"
                    ),
                    BvBinOp::UDiv => format!("(ite (= {sb} (_ bv0 {tw})) (_ bv0 {tw}) (bvudiv {sa} {sb}))"),
                    BvBinOp::SDiv => format!("(ite (= {sb} (_ bv0 {tw})) (_ bv0 {tw}) (bvsdiv {sa} {sb}))"),
                    BvBinOp::And => format!("(bvand {sa} {sb})"),
                    BvBinOp::Or => format!("(bvor {sa} {sb})"),
                    BvBinOp::Xor => format!("(bvxor {sa} {sb})"),
                    BvBinOp::Shl => format!("(bvshl {sa} {sb_mod})"),
                    BvBinOp::Lshr => format!("(bvlshr {sa} {sb_mod})"),
                    BvBinOp::Ashr => format!("(bvashr {sa} {sb_mod})"),
                    BvBinOp::Ror => {
                        if let Some(k) = arena.as_const(*b) {
                            let km = k % u64::from(tw);
                            format!("((_ rotate_right {km}) {sa})")
                        } else {
                            format!(
                                "(ite (= {sb_mod} (_ bv0 {tw})) {sa} (bvor (bvlshr {sa} {sb_mod}) (bvshl {sa} (bvsub (_ bv{tw} {tw}) {sb_mod}))))"
                            )
                        }
                    }
                }
            }
            BvNode::TableLoad { table_id, idx, .. } => {
                let sidx = &names[idx];
                let idx_w = arena.width(*idx).max(1);
                let tname = &declared_tables[&(*table_id, idx_w)];
                format!("({tname} {sidx})")
            }
            BvNode::AesOp {
                kind,
                state_lo,
                state_hi,
                key_lo,
                key_hi,
                hi_half,
            } => {
                let fname = smt_aes_fn_name(*kind, *hi_half);
                let slo = &names[state_lo];
                let shi = &names[state_hi];
                if matches!(kind, AesOpKind::Aese | AesOpKind::Aesd) {
                    let klo = key_lo.map(|k| names[&k].as_str()).unwrap_or("(_ bv0 64)");
                    let khi = key_hi.map(|k| names[&k].as_str()).unwrap_or("(_ bv0 64)");
                    format!("({fname} {slo} {shi} {klo} {khi})")
                } else {
                    format!("({fname} {slo} {shi})")
                }
            }
            BvNode::Opaque { .. } | BvNode::SymReg { .. } | BvNode::SymMemByte { .. } => {
                unreachable!()
            }
        };
        let nname = format!("n{id}");
        out.push_str(&format!("(define-fun {nname} () (_ BitVec {w}) {expr})\n"));
        names.insert(id, nname);
    }

    for ch in chunks {
        let root_name = &names[&ch.root];
        let rw = arena.width(ch.root).max(1);
        if let Some(exp) = ch.expected {
            let em = exp & width_mask(rw);
            out.push_str(&format!("(assert (= {root_name} (_ bv{em} {rw})))\n"));
        }
    }
    out.push_str("(check-sat)\n(get-model)\n");
    out
}

fn smt_aes_fn_name(kind: AesOpKind, hi_half: bool) -> &'static str {
    match (kind, hi_half) {
        (AesOpKind::Aese, false) => "aes_aese_lo",
        (AesOpKind::Aese, true) => "aes_aese_hi",
        (AesOpKind::Aesd, false) => "aes_aesd_lo",
        (AesOpKind::Aesd, true) => "aes_aesd_hi",
        (AesOpKind::Aesmc, false) => "aes_mc_lo",
        (AesOpKind::Aesmc, true) => "aes_mc_hi",
        (AesOpKind::Aesimc, false) => "aes_imc_lo",
        (AesOpKind::Aesimc, true) => "aes_imc_hi",
    }
}

fn smt_shift_mod(sb: &str, width: u8) -> String {
    if width.is_power_of_two() {
        format!("(bvand {sb} (_ bv{} {width}))", width - 1)
    } else {
        format!("(bvurem {sb} (_ bv{width} {width}))")
    }
}

fn smt_bswap(sx: &str, width: u8) -> String {
    let bytes = usize::from(width) / 8;
    if bytes <= 1 || !usize::from(width).is_multiple_of(8) {
        return sx.to_string();
    }
    let mut expr = format!("((_ extract {} {}) {sx})", width - 1, width - 8);
    for b in (0..(bytes - 1)).rev() {
        let lo = b * 8;
        let hi = lo + 7;
        expr = format!("(concat ((_ extract {hi} {lo}) {sx}) {expr})");
    }
    expr
}

fn smt_rbit(sx: &str, width: u8) -> String {
    if width <= 1 {
        return sx.to_string();
    }
    let mut expr = format!("((_ extract {} {}) {sx})", width - 1, width - 1);
    for bit in (0..(width - 1)).rev() {
        expr = format!("(concat ((_ extract {bit} {bit}) {sx}) {expr})");
    }
    expr
}

fn smt_clz(sx: &str, width: u8) -> String {
    let mut expr = format!("(_ bv{width} {width})");
    for bit in 0..width {
        let leading = width - 1 - bit;
        expr = format!(
            "(ite (= ((_ extract {bit} {bit}) {sx}) (_ bv1 1)) (_ bv{leading} {width}) {expr})"
        );
    }
    expr
}
