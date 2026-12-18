//! Pure-Rust CPU compute backend implementation (ADR-003).

use bitos_ai_core::{
    Backend, BackendError, BackendResult, DType, Device, Shape, Tensor, TensorStorage,
};

/// Default pure-Rust CPU backend.
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuBackend;

impl CpuBackend {
    /// Create a new CPU backend instance.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    fn ensure_cpu(tensor: &Tensor) -> BackendResult<()> {
        if tensor.device() != Device::Cpu {
            return Err(BackendError::DeviceMismatch {
                expected: Device::Cpu,
                actual: tensor.device(),
            });
        }
        Ok(())
    }
}

impl Backend for CpuBackend {
    fn name(&self) -> &'static str {
        "cpu"
    }

    fn device(&self) -> Device {
        Device::Cpu
    }

    fn allocate(&self, shape: &Shape, dtype: DType) -> BackendResult<Tensor> {
        let numel = shape.numel().map_err(|err| BackendError::InvalidShape {
            reason: err.to_string(),
        })?;
        let bytes =
            numel
                .checked_mul(dtype.size_in_bytes())
                .ok_or_else(|| BackendError::InvalidShape {
                    reason: "allocation byte size overflow".into(),
                })?;

        Tensor::zeros(shape.clone(), dtype, Device::Cpu).map_err(|err| {
            BackendError::AllocationFailed {
                device: Device::Cpu,
                bytes,
                reason: err.to_string(),
            }
        })
    }

    fn matmul(&self, lhs: &Tensor, rhs: &Tensor) -> BackendResult<Tensor> {
        Self::ensure_cpu(lhs)?;
        Self::ensure_cpu(rhs)?;

        if lhs.dtype() != DType::F32 {
            return Err(BackendError::UnsupportedDType {
                device: Device::Cpu,
                dtype: lhs.dtype(),
            });
        }
        if rhs.dtype() != DType::F32 {
            return Err(BackendError::UnsupportedDType {
                device: Device::Cpu,
                dtype: rhs.dtype(),
            });
        }

        let lhs_dims = lhs.dims();
        let rhs_dims = rhs.dims();
        if lhs_dims.len() < 2 || rhs_dims.len() < 2 || lhs_dims.len() != rhs_dims.len() {
            return Err(BackendError::InvalidShape {
                reason: format!(
                    "matmul requires matching rank >= 2, got lhs={lhs_dims:?} and rhs={rhs_dims:?}"
                ),
            });
        }

        let rank = lhs_dims.len();
        let batch_dims = &lhs_dims[..rank - 2];
        if batch_dims != &rhs_dims[..rank - 2] {
            return Err(BackendError::InvalidShape {
                reason: format!(
                    "matmul batch dimensions must match, got lhs={lhs_dims:?} and rhs={rhs_dims:?}"
                ),
            });
        }

        let m = lhs_dims[rank - 2];
        let k = lhs_dims[rank - 1];
        let rhs_k = rhs_dims[rank - 2];
        let n = rhs_dims[rank - 1];

        if k != rhs_k {
            return Err(BackendError::InvalidShape {
                reason: format!(
                    "matmul inner dimensions mismatch: lhs={lhs_dims:?} (k={k}) vs rhs={rhs_dims:?} (k={rhs_k})"
                ),
            });
        }

        let lhs_data = lhs
            .to_vec_f32()
            .map_err(|err| BackendError::ExecutionFailed {
                device: Device::Cpu,
                op: "matmul",
                reason: err.to_string(),
            })?;
        let rhs_data = rhs
            .to_vec_f32()
            .map_err(|err| BackendError::ExecutionFailed {
                device: Device::Cpu,
                op: "matmul",
                reason: err.to_string(),
            })?;

        let mut out_dims = batch_dims.to_vec();
        out_dims.push(m);
        out_dims.push(n);
        let out_shape = Shape::new(out_dims);
        let total_out = out_shape
            .numel()
            .map_err(|err| BackendError::InvalidShape {
                reason: err.to_string(),
            })?;

        let batch_count: usize = batch_dims.iter().product();
        let lhs_stride = m * k;
        let rhs_stride = k * n;
        let out_stride = m * n;
        let mut out = vec![0.0f32; total_out];

        // Cache-friendly i-k-j loop order keeps writes to `out` and reads from `rhs` sequential.
        for b in 0..batch_count {
            let lhs_base = b * lhs_stride;
            let rhs_base = b * rhs_stride;
            let out_base = b * out_stride;

            for i in 0..m {
                let lhs_row = lhs_base + i * k;
                let out_row = out_base + i * n;
                for p in 0..k {
                    let a = lhs_data[lhs_row + p];
                    let rhs_row = rhs_base + p * n;
                    for j in 0..n {
                        out[out_row + j] += a * rhs_data[rhs_row + j];
                    }
                }
            }
        }

        Tensor::from_storage(out_shape, TensorStorage::from_f32_vec(out)).map_err(|err| {
            BackendError::ExecutionFailed {
                device: Device::Cpu,
                op: "matmul",
                reason: err.to_string(),
            }
        })
    }

    fn copy_to_device(&self, tensor: &Tensor, target: Device) -> BackendResult<Tensor> {
        if target != Device::Cpu {
            return Err(BackendError::UnsupportedDevice(target));
        }
        Self::ensure_cpu(tensor)?;

        match tensor.storage() {
            TensorStorage::CpuF32(_) => {
                let data = tensor
                    .to_vec_f32()
                    .map_err(|err| BackendError::TransferFailed {
                        from: tensor.device(),
                        to: target,
                        reason: err.to_string(),
                    })?;
                Tensor::from_storage(tensor.shape().clone(), TensorStorage::from_f32_vec(data))
                    .map_err(|err| BackendError::TransferFailed {
                        from: tensor.device(),
                        to: target,
                        reason: err.to_string(),
                    })
            }
            TensorStorage::CpuF16(buf) => {
                Tensor::from_storage(tensor.shape().clone(), TensorStorage::CpuF16(buf.clone()))
                    .map_err(|err| BackendError::TransferFailed {
                        from: tensor.device(),
                        to: target,
                        reason: err.to_string(),
                    })
            }
            TensorStorage::CpuBF16(buf) => {
                Tensor::from_storage(tensor.shape().clone(), TensorStorage::CpuBF16(buf.clone()))
                    .map_err(|err| BackendError::TransferFailed {
                        from: tensor.device(),
                        to: target,
                        reason: err.to_string(),
                    })
            }
            TensorStorage::CpuI8(buf) => {
                Tensor::from_storage(tensor.shape().clone(), TensorStorage::CpuI8(buf.clone()))
                    .map_err(|err| BackendError::TransferFailed {
                        from: tensor.device(),
                        to: target,
                        reason: err.to_string(),
                    })
            }
            TensorStorage::Device(dev) => Err(BackendError::DeviceMismatch {
                expected: Device::Cpu,
                actual: dev.device(),
            }),
        }
    }

    fn synchronize(&self) -> BackendResult<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocate_and_synchronize_succeed() {
        let backend = CpuBackend::new();
        let shape = Shape::from([2, 3, 4]);
        let tensor = backend.allocate(&shape, DType::F32).unwrap();
        assert_eq!(tensor.dims(), &[2, 3, 4]);
        assert_eq!(tensor.numel(), 24);
        assert_eq!(tensor.dtype(), DType::F32);
        assert_eq!(tensor.device(), Device::Cpu);
        assert!(tensor.is_contiguous());
        backend.synchronize().unwrap();
    }

    #[test]
    fn matmul_2d_computes_expected_result() {
        let backend = CpuBackend::new();
        // [2, 3] @ [3, 2] -> [2, 2]
        let lhs = Tensor::from_slice_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]).unwrap();
        let rhs = Tensor::from_slice_f32(&[7.0, 8.0, 9.0, 10.0, 11.0, 12.0], [3, 2]).unwrap();
        let out = backend.matmul(&lhs, &rhs).unwrap();

        assert_eq!(out.dims(), &[2, 2]);
        assert_eq!(out.as_f32_slice().unwrap(), &[58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn matmul_batched_3d_computes_expected_result() {
        let backend = CpuBackend::new();
        // [2, 1, 2] @ [2, 2, 1] -> [2, 1, 1]
        let lhs = Tensor::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], [2, 1, 2]).unwrap();
        let rhs = Tensor::from_slice_f32(&[5.0, 6.0, 7.0, 8.0], [2, 2, 1]).unwrap();
        let out = backend.matmul(&lhs, &rhs).unwrap();

        assert_eq!(out.dims(), &[2, 1, 1]);
        assert_eq!(out.as_f32_slice().unwrap(), &[17.0, 53.0]);
    }

    #[test]
    fn matmul_rejects_mismatched_inner_dims() {
        let backend = CpuBackend::new();
        let lhs = Tensor::zeros([2, 3], DType::F32, Device::Cpu).unwrap();
        let rhs = Tensor::zeros([4, 2], DType::F32, Device::Cpu).unwrap();
        let err = backend.matmul(&lhs, &rhs).unwrap_err();
        assert!(matches!(err, BackendError::InvalidShape { .. }));
    }

    #[test]
    fn copy_to_device_rejects_unsupported_device() {
        let backend = CpuBackend::new();
        let tensor = Tensor::zeros([2, 2], DType::F32, Device::Cpu).unwrap();
        let err = backend
            .copy_to_device(&tensor, Device::Metal { index: 0 })
            .unwrap_err();
        assert!(matches!(
            err,
            BackendError::UnsupportedDevice(Device::Metal { index: 0 })
        ));
    }

    #[test]
    fn copy_to_cpu_preserves_values() {
        let backend = CpuBackend::new();
        let tensor = Tensor::from_slice_f32(&[1.5, -2.5, 3.0, 4.25], [2, 2]).unwrap();
        let copied = backend.copy_to_device(&tensor, Device::Cpu).unwrap();
        assert_eq!(copied.dims(), &[2, 2]);
        assert_eq!(copied.as_f32_slice().unwrap(), &[1.5, -2.5, 3.0, 4.25]);
    }
}
