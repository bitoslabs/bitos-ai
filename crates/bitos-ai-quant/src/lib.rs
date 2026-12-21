//! Post-training quantization (INT8 `Q8_0`, INT4 `Q4_0` / `Q4_K`) and quantized kernels (EPIC-07 / T-07.4).

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

pub mod error;
pub mod mapped;
#[cfg(feature = "q4")]
pub mod q4_0;
#[cfg(feature = "q4")]
pub mod q4_k;
#[cfg(feature = "q8")]
pub mod q8_0;

use bitos_ai_core::Tensor;

pub use error::{QuantError, QuantResult};
pub use mapped::{BlockStorage, MappedBlock, MappedBlocks, SharedWeightBytes};
#[cfg(feature = "q4")]
pub use q4_0::{BlockQ4_0, Q4_0_BLOCK_SIZE, Q4_0Tensor};
#[cfg(feature = "q4")]
pub use q4_k::Q4_K_BLOCK_SIZE as Q4K_BLOCK_SIZE;
#[cfg(feature = "q4")]
pub use q4_k::{BlockQ4K, Q4_K_BLOCK_SIZE, Q4KTensor};
#[cfg(feature = "q8")]
pub use q8_0::{BlockQ8_0, Q8_0_BLOCK_SIZE, Q8_0Tensor};

/// Supported quantization formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantFormat {
    None,
    Q8_0,
    Q4_0,
    Q4K,
}

/// Unified quantized tensor wrapper supporting `Q8_0`, `Q4_0`, and `Q4_K`.
#[derive(Debug, Clone)]
pub enum QuantizedTensor {
    /// Unquantized `f32` fallback tensor.
    F32(Tensor),
    #[cfg(feature = "q8")]
    Q8_0(Q8_0Tensor),
    #[cfg(feature = "q4")]
    Q4_0(Q4_0Tensor),
    #[cfg(feature = "q4")]
    Q4K(Q4KTensor),
}

impl QuantizedTensor {
    /// Quantize `tensor` into the requested [`QuantFormat`].
    pub fn quantize(tensor: &Tensor, format: QuantFormat) -> QuantResult<Self> {
        match format {
            QuantFormat::None => Ok(Self::F32(tensor.clone())),
            #[cfg(feature = "q8")]
            QuantFormat::Q8_0 => Ok(Self::Q8_0(Q8_0Tensor::quantize(tensor)?)),
            #[cfg(not(feature = "q8"))]
            QuantFormat::Q8_0 => Err(QuantError::UnsupportedFormat(
                "Q8_0 disabled (enable `q8` feature)".into(),
            )),
            #[cfg(feature = "q4")]
            QuantFormat::Q4_0 => Ok(Self::Q4_0(Q4_0Tensor::quantize(tensor)?)),
            #[cfg(feature = "q4")]
            QuantFormat::Q4K => Ok(Self::Q4K(Q4KTensor::quantize(tensor)?)),
            #[cfg(not(feature = "q4"))]
            QuantFormat::Q4_0 | QuantFormat::Q4K => Err(QuantError::UnsupportedFormat(
                "Q4_0/Q4K disabled (enable `q4` feature)".into(),
            )),
        }
    }

    /// Dequantize back to an `F32` [`Tensor`].
    pub fn dequantize(&self) -> QuantResult<Tensor> {
        match self {
            Self::F32(t) => Ok(t.clone()),
            #[cfg(feature = "q8")]
            Self::Q8_0(q) => q.dequantize(),
            #[cfg(feature = "q4")]
            Self::Q4_0(q) => q.dequantize(),
            #[cfg(feature = "q4")]
            Self::Q4K(q) => q.dequantize(),
        }
    }

    /// Execute `activations @ self^T` using the quantized kernel.
    pub fn matmul_f32(&self, activations: &Tensor) -> QuantResult<Tensor> {
        match self {
            Self::F32(w) => Ok(activations.matmul(&w.transpose(0, 1)?)?),
            #[cfg(feature = "q8")]
            Self::Q8_0(q) => q.matmul_f32(activations),
            #[cfg(feature = "q4")]
            Self::Q4_0(q) => q.matmul_f32(activations),
            #[cfg(feature = "q4")]
            Self::Q4K(q) => q.matmul_f32(activations),
        }
    }

    /// Stored byte footprint of this quantized tensor.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::F32(t) => t.numel() * 4,
            #[cfg(feature = "q8")]
            Self::Q8_0(q) => q.byte_len(),
            #[cfg(feature = "q4")]
            Self::Q4_0(q) => q.byte_len(),
            #[cfg(feature = "q4")]
            Self::Q4K(q) => q.byte_len(),
        }
    }
}

#[cfg(test)]
mod tests {
    use bitos_ai_core::{DType, Device};

    use super::*;

    fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xf = f64::from(x);
            let yf = f64::from(y);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        (dot / (na.sqrt() * nb.sqrt())) as f32
    }

    #[test]
    fn q8_0_and_q4_0_achieve_high_accuracy_and_ram_reduction() {
        let weight = Tensor::randn([64, 128], 42, DType::F32, Device::Cpu).unwrap();
        let act = Tensor::randn([2, 4, 128], 99, DType::F32, Device::Cpu).unwrap();
        let f32_bytes = weight.numel() * 4;
        let ref_out = act.matmul(&weight.transpose(0, 1).unwrap()).unwrap();
        let ref_slice = ref_out.as_f32_slice().unwrap();

        // Q8_0: ~3.76x RAM reduction, > 0.9999 cosine similarity
        let q8 = QuantizedTensor::quantize(&weight, QuantFormat::Q8_0).unwrap();
        assert!((f32_bytes as f32) / (q8.byte_len() as f32) > 3.5);
        let q8_deq = q8.dequantize().unwrap();
        assert!(
            cosine_similarity(
                weight.as_f32_slice().unwrap(),
                q8_deq.as_f32_slice().unwrap()
            ) > 0.9999
        );
        let q8_out = q8.matmul_f32(&act).unwrap();
        assert_eq!(q8_out.dims(), &[2, 4, 64]);
        assert!(cosine_similarity(ref_slice, q8_out.as_f32_slice().unwrap()) > 0.9998);

        // Q4_0: ~7.11x RAM reduction, > 0.99 cosine similarity
        #[cfg(feature = "q4")]
        {
            let q4 = QuantizedTensor::quantize(&weight, QuantFormat::Q4_0).unwrap();
            assert!((f32_bytes as f32) / (q4.byte_len() as f32) > 7.0);
            let q4_deq = q4.dequantize().unwrap();
            assert!(
                cosine_similarity(
                    weight.as_f32_slice().unwrap(),
                    q4_deq.as_f32_slice().unwrap()
                ) > 0.99
            );
            let q4_out = q4.matmul_f32(&act).unwrap();
            assert_eq!(q4_out.dims(), &[2, 4, 64]);
            assert!(cosine_similarity(ref_slice, q4_out.as_f32_slice().unwrap()) > 0.985);
        }
    }

    #[test]
    fn rejects_misaligned_inner_dimension() {
        let bad = Tensor::zeros([4, 30], DType::F32, Device::Cpu).unwrap();
        assert!(matches!(
            QuantizedTensor::quantize(&bad, QuantFormat::Q8_0),
            Err(QuantError::InvalidBlockAlignment {
                len: 30,
                block_size: 32
            })
        ));
        #[cfg(feature = "q4")]
        assert!(matches!(
            QuantizedTensor::quantize(&bad, QuantFormat::Q4_0),
            Err(QuantError::InvalidBlockAlignment {
                len: 30,
                block_size: 32
            })
        ));
    }

    #[cfg(feature = "q4")]
    #[test]
    fn format_dispatch_routes_q4_0_and_q4_k() {
        let weight = Tensor::randn([2, 256], 7, DType::F32, Device::Cpu).unwrap();
        assert!(matches!(
            QuantizedTensor::quantize(&weight, QuantFormat::Q4_0).unwrap(),
            QuantizedTensor::Q4_0(_)
        ));
        assert!(matches!(
            QuantizedTensor::quantize(&weight, QuantFormat::Q4K).unwrap(),
            QuantizedTensor::Q4K(_)
        ));

        let misaligned = Tensor::zeros([2, 128], DType::F32, Device::Cpu).unwrap();
        assert!(matches!(
            QuantizedTensor::quantize(&misaligned, QuantFormat::Q4K),
            Err(QuantError::InvalidBlockAlignment {
                len: 128,
                block_size: 256
            })
        ));
    }

    #[cfg(not(feature = "q4"))]
    #[test]
    fn q4_formats_are_unsupported_without_feature() {
        let weight = Tensor::zeros([2, 256], DType::F32, Device::Cpu).unwrap();
        for format in [QuantFormat::Q4_0, QuantFormat::Q4K] {
            assert!(matches!(
                QuantizedTensor::quantize(&weight, format),
                Err(QuantError::UnsupportedFormat(_))
            ));
        }
    }
}
