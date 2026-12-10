mod arm64_write_mask;
mod fast_cache;
mod hooks;
mod sink_switch;
mod tracer;

pub use hooks::{attach_code_hook, attach_mem_trace_hook};
#[allow(unused_imports)]
pub(crate) use hooks::{
    attach_block_hook_range_raw, attach_code_hook_range_raw, attach_code_hook_with_active,
    attach_mem_trace_hook_with_active, merge_allow_ranges_for_unicorn,
    widen_ranges_to_page_start_for_block_hook,
};
pub use sink_switch::TraceSwitch;
pub use tracer::BinaryTracer;

#[allow(unused_imports)]
pub(crate) use arm64_write_mask::decode_arm64_write_masks;
#[allow(unused_imports)]
pub(crate) use fast_cache::{SharedCodeCache, SharedCodeCacheHandle};

/// 单次 HLE `memcpy`/`memmove`/`memset` 拆分为 `ExtKind::MemWrite` 载荷记录的最大字节数（4 KiB = 最多 512 条 ExtRecord），
/// 完整覆盖字符串/密钥/结构体/协议载荷，同时防止超大 `memset`/`memcpy` 冲爆 `.ext` 缓冲。
pub const MAX_HLE_MEM_WRITE_PAYLOAD_BYTES: usize = 4096;


#[cfg(test)]
mod tests {
    use super::*;
    use super::fast_cache::FULL_REG_MASK;
    use crate::tracer::record::{ExtKind, TraceLevel};
    use unicorn_engine::Unicorn;
    use crate::tracer::reader::TraceReader;
    use unicorn_engine::unicorn_const::{Arch, Mode, Prot};

    #[test]
    fn test_decode_arm64_write_masks_simd_and_nzcv() {
        let pc = 0x1000u64;
        // MOVI v0.16b, #0x42 => 0x4F02_E440
        assert_eq!(decode_arm64_write_masks(0x4F02_E440, pc), (0, 1 << 0, false));
        // ADD v3.16b, v1.16b, v2.16b => 0x4E22_8423
        assert_eq!(decode_arm64_write_masks(0x4E22_8423, pc), (0, 1 << 3, false));
        // AESE v4.16b, v5.16b => 0x4E28_48A4
        assert_eq!(decode_arm64_write_masks(0x4E28_48A4, pc), (0, 1 << 4, false));
        // LDR q7, [x0] => 0x3DC0_0007
        assert_eq!(decode_arm64_write_masks(0x3DC0_0007, pc), (0, 1 << 7, false));
        // LDR q7, [x0], #16 => 0x3CC1_0407
        assert_eq!(
            decode_arm64_write_masks(0x3CC1_0407, pc),
            (1 << 0, 1 << 7, false)
        );
        // LDP q2, q3, [x1] => 0xAD40_0C22
        assert_eq!(
            decode_arm64_write_masks(0xAD40_0C22, pc),
            (0, (1 << 2) | (1 << 3), false)
        );
        // LD1 {v0.16b, v1.16b}, [x2], #32 => 0x4CDF_A040
        assert_eq!(
            decode_arm64_write_masks(0x4CDF_A040, pc),
            (1 << 2, (1 << 0) | (1 << 1), false)
        );
        // FMOV d5, x1 => 0x9E67_0025
        assert_eq!(decode_arm64_write_masks(0x9E67_0025, pc), (0, 1 << 5, false));
        // FMOV x1, d5 => 0x9E66_00A1
        assert_eq!(decode_arm64_write_masks(0x9E66_00A1, pc), (1 << 1, 0, false));
        // INS v6.d[1], x3 => 0x4E18_1C66
        assert_eq!(decode_arm64_write_masks(0x4E18_1C66, pc), (0, 1 << 6, false));
        // DUP v8.2d, x4 => 0x4E08_0C88
        assert_eq!(decode_arm64_write_masks(0x4E08_0C88, pc), (0, 1 << 8, false));
        // EXT v9.16b, v1.16b, v2.16b, #4 => 0x6E02_2029
        assert_eq!(decode_arm64_write_masks(0x6E02_2029, pc), (0, 1 << 9, false));
        // ZIP1 v10.16b, v1.16b, v2.16b => 0x4E02_382A
        assert_eq!(decode_arm64_write_masks(0x4E02_382A, pc), (0, 1 << 10, false));
        // TBL v11.16b, {v0.16b}, v1.16b => 0x4E01_000B
        assert_eq!(decode_arm64_write_masks(0x4E01_000B, pc), (0, 1 << 11, false));
        // ADDS x0, x1, x2 => 0xAB02_0020
        assert_eq!(decode_arm64_write_masks(0xAB02_0020, pc), (1 << 0, 0, true));
        // CMP x1, x2 (SUBS xzr, x1, x2) => 0xEB02_003F
        assert_eq!(decode_arm64_write_masks(0xEB02_003F, pc), (0, 0, true));
        // ANDS x3, x1, x2 => 0xEA02_0023
        assert_eq!(decode_arm64_write_masks(0xEA02_0023, pc), (1 << 3, 0, true));
        // FCMP d0, d1 => 0x1E61_2000
        assert_eq!(decode_arm64_write_masks(0x1E61_2000, pc), (0, 0, true));
        // CFINV => 0xD500_401F
        assert_eq!(decode_arm64_write_masks(0xD500_401F, pc), (0, 0, true));
        // MSR NZCV, x0 => 0xD51B_4200
        assert_eq!(
            decode_arm64_write_masks(0xD51B_4200, pc),
            (FULL_REG_MASK, FULL_REG_MASK, true)
        );
        // SVC #0 => 0xD400_0001
        assert_eq!(
            decode_arm64_write_masks(0xD400_0001, pc),
            (FULL_REG_MASK, FULL_REG_MASK, true)
        );
        // Unknown / invalid encoding 0x0000_0000
        assert_eq!(
            decode_arm64_write_masks(0x0000_0000, pc),
            (FULL_REG_MASK, FULL_REG_MASK, true)
        );
    }

    #[test]
    fn test_live_unicorn_trace_simd_and_nzcv_vs_disabled() {
        let code_base = 0x10_0000u64;
        let code_words: [u32; 8] = [
            0x4F02_E440, // 0: movi v0.16b, #0x42
            0xD282_4680, // 1: movz x0, #0x1234
            0x9E67_0001, // 2: fmov d1, x0
            0x4E18_1C01, // 3: ins v1.d[1], x0
            0x4E21_8402, // 4: add v2.16b, v0.16b, v1.16b
            0xEB00_0001, // 5: subs x1, x0, x0 (Z=1, C=1 -> 0x6000_0000)
            0xB100_0422, // 6: adds x2, x1, #1 (Z=0, C=0 -> 0x0000_0000)
            0xD503_201F, // 7: nop
        ];
        let mut code_bytes = Vec::with_capacity(code_words.len() * 4);
        for w in code_words {
            code_bytes.extend_from_slice(&w.to_le_bytes());
        }
        let code_end = code_base + code_bytes.len() as u64;

        let run_once = |enable_simd: bool| -> BinaryTracer {
            let mut tracer = BinaryTracer::new_in_memory_with_level(256, TraceLevel::RegDelta);
            tracer.set_trace_simd(enable_simd);
            assert_eq!(tracer.trace_simd(), enable_simd);
            let mut uc = Unicorn::new_with_data(Arch::ARM64, Mode::ARM, tracer).unwrap();
            uc.mem_map(code_base, 0x1000, Prot::ALL).unwrap();
            uc.mem_write(code_base, &code_bytes).unwrap();
            attach_code_hook(&mut uc, code_base, code_end - 1, |t| t).unwrap();
            uc.emu_start(code_base, code_end, 0, 0).unwrap();
            let mut out = BinaryTracer::new_in_memory(0);
            std::mem::swap(uc.get_data_mut(), &mut out);
            out
        };

        // 1. Default disabled mode: ZERO SIMD/NZCV records emitted
        let disabled = run_once(false);
        assert_eq!(disabled.records().len(), code_words.len());
        assert!(disabled.ext_records().iter().all(|e| {
            e.kind != ExtKind::SimdRegDelta as u8 && e.kind != ExtKind::NzcvDelta as u8
        }));

        // 2. Enabled mode: exact Q0/Q1/Q2 + NZCV deltas attributed to the exact writing instruction
        let enabled = run_once(true);
        assert_eq!(enabled.records().len(), code_words.len());
        // Verify ext stream remains monotonically non-decreasing in seq_low32
        let mut prev_seq = 0u32;
        for (i, ext) in enabled.ext_records().iter().enumerate() {
            let seq = ext.seq_low32;
            if i > 0 {
                assert!(seq >= prev_seq, "ext stream must stay monotonic in seq_low32");
            }
            prev_seq = seq;
        }

        let reader =
            TraceReader::from_records(enabled.records(), Some(enabled.ext_records()), Vec::new());

        let r0 = reader.get(0).unwrap();
        let expected_q0 = u128::from_le_bytes([0x42u8; 16]);
        assert_eq!(reader.simd_deltas_for(&r0), vec![(0, expected_q0)]);
        assert_eq!(reader.nzcv_delta_for(&r0), None);

        let r2 = reader.get(2).unwrap();
        assert_eq!(reader.simd_deltas_for(&r2), vec![(1, 0x1234u128)]);

        let r3 = reader.get(3).unwrap();
        let expected_q1 = 0x1234u128 | (0x1234u128 << 64);
        assert_eq!(reader.simd_deltas_for(&r3), vec![(1, expected_q1)]);

        let r4 = reader.get(4).unwrap();
        let mut expected_q2_bytes = [0x42u8; 16];
        expected_q2_bytes[0] = 0x42u8.wrapping_add(0x34);
        expected_q2_bytes[1] = 0x42u8.wrapping_add(0x12);
        expected_q2_bytes[8] = 0x42u8.wrapping_add(0x34);
        expected_q2_bytes[9] = 0x42u8.wrapping_add(0x12);
        let expected_q2 = u128::from_le_bytes(expected_q2_bytes);
        assert_eq!(reader.simd_deltas_for(&r4), vec![(2, expected_q2)]);

        let r5 = reader.get(5).unwrap();
        assert_eq!(reader.nzcv_delta_for(&r5), Some(0x6000_0000));

        let r6 = reader.get(6).unwrap();
        assert_eq!(reader.nzcv_delta_for(&r6), Some(0x0000_0000));

        let dump = reader.dump(0, reader.len(), true);
        assert!(
            dump.contains("[SIMD] q0=0x4242424242424242_4242424242424242"),
            "dump missing SIMD line:\n{dump}"
        );
        assert!(
            dump.contains("[NZCV] 0x60000000 (-ZC-)"),
            "dump missing NZCV line:\n{dump}"
        );
    }
}
