//! 动态污点切片 → 单路径符号提升（Bit-Vector SSA）→ 代数/MBA 化简 → 自校验精简伪 C（及可选 SMT-LIB2）
//!
//! 架构特点（纯 Rust、零外部求解器依赖、零路径爆炸）：
//! 1. **反向精确切片**：复用 [`TraceReader::taint_backward`]，按 `(idx, seq, pc)` 切出从输入起源到目标输出
//!    的最小因果指令链（自动穿透栈帧复用、S-Box 查表变址与 HLE `memcpy`/`memset`）。
//! 2. **Concolic 单路径符号提升**：沿真实 Trace 单线推进，仅将污点输入提升为符号节点（`arg_xN` / `in_buf_N[off]`），
//!    非污点常量/密钥/表基址直接代入 `.idx`/`.ext` 录制的精确运行时值，并通过字节粒度内存模型自动消除栈溢出（spill）噪声。
//! 3. **不动点代数与 MBA 化简**：常数折叠、恒等/吸收/取消律、De Morgan、旋转（`ROTR32`/`ROTR64`）与字节序
//!    （`BSWAP32`/`BSWAP64`）识别，以及经典 OLLVM/MBA 混淆恒等式还原（如 `(a ^ b) + 2*(a & b) -> a + b`）。
//! 4. **自动数值自校验 + 精简 C / SMT-LIB2 导出**：用 Trace 录制的真实样本对化简后的 DAG 做求值自检
//!    （`verified == Some(true)` 表示与真实 `.so` 输出逐 bit 一致），并经 CSE 输出可直接编译的干净 C 函数
//!    及可选标准 `QF_BV` SMT-LIB2 脚本。

mod bv_ir;
mod codegen;
mod driver;
mod lifter;
mod types;

pub(crate) use bv_ir::{AES_INV_SBOX, AES_SBOX};
pub use types::{
    load_elf_rodata_segments, resolve_elf_rodata_base, DecompileOptions, DecompileReport,
    DecompiledInput, DecompiledTable, RodataSegment,
};
