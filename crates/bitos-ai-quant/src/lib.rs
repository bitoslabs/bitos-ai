//! Post-training quantization (INT8 Q8_0, INT4 Q4_0 / Q4_K) and quantized kernels (EPIC-07).

/// Supported quantization formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantFormat {
    None,
    Q8_0,
    Q4_0,
    Q4K,
}
