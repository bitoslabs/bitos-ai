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
        crate::matmul::cpu_matmul(lhs, rhs)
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
