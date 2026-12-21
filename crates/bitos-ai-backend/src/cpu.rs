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

        // Materialize non-contiguous / offset views first so every dtype copies only
        // the selected elements in logical row-major order.
        let compact = tensor
            .contiguous()
            .map_err(|err| BackendError::TransferFailed {
                from: tensor.device(),
                to: target,
                reason: err.to_string(),
            })?;
        let storage = match compact.storage() {
            TensorStorage::CpuF32(buf) => TensorStorage::CpuF32(buf.clone()),
            TensorStorage::MappedF32(mapped) => {
                TensorStorage::CpuF32(mapped.as_f32_slice().to_vec())
            }
            TensorStorage::CpuF16(buf) => TensorStorage::CpuF16(buf.clone()),
            TensorStorage::CpuBF16(buf) => TensorStorage::CpuBF16(buf.clone()),
            TensorStorage::CpuI8(buf) => TensorStorage::CpuI8(buf.clone()),
            TensorStorage::Device(dev) => {
                return Err(BackendError::DeviceMismatch {
                    expected: Device::Cpu,
                    actual: dev.device(),
                });
            }
        };
        Tensor::from_storage(compact.shape().clone(), storage).map_err(|err| {
            BackendError::TransferFailed {
                from: tensor.device(),
                to: target,
                reason: err.to_string(),
            }
        })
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

    #[test]
    fn copy_to_cpu_honors_offsets_and_slices_for_all_dtypes() {
        let backend = CpuBackend::new();

        // F32 narrowed offset view.
        let f32_tensor = Tensor::from_slice_f32(&[1.5, -2.5, 3.0, 4.25], [2, 2]).unwrap();
        let f32_view = f32_tensor.narrow(0, 1, 1).unwrap();
        let f32_copied = backend.copy_to_device(&f32_view, Device::Cpu).unwrap();
        assert_eq!(f32_copied.as_f32_slice().unwrap(), &[3.0, 4.25]);

        // F16 / BF16 / I8 narrowed views must not copy the full backing buffer.
        let f16 = Tensor::from_storage(
            [2, 2],
            TensorStorage::from_f16_bits_vec(vec![0x3C00, 0x4000, 0x4200, 0x4400]),
        )
        .unwrap();
        let f16_copied = backend
            .copy_to_device(&f16.narrow(1, 1, 1).unwrap(), Device::Cpu)
            .unwrap();
        assert_eq!(f16_copied.dims(), &[2, 1]);
        assert_eq!(
            f16_copied.storage().as_f16_bits_slice().unwrap(),
            &[0x4000, 0x4400]
        );

        let bf16 = Tensor::from_storage(
            [2, 2],
            TensorStorage::from_bf16_bits_vec(vec![0x3F80, 0x4000, 0x4040, 0x4080]),
        )
        .unwrap();
        let bf16_copied = backend
            .copy_to_device(&bf16.narrow(0, 1, 1).unwrap(), Device::Cpu)
            .unwrap();
        assert_eq!(bf16_copied.dims(), &[1, 2]);
        assert_eq!(
            bf16_copied.storage().as_bf16_bits_slice().unwrap(),
            &[0x4040, 0x4080]
        );

        let i8_tensor = Tensor::from_slice_i8(&[1, 2, 3, 4], [2, 2]).unwrap();
        let i8_copied = backend
            .copy_to_device(&i8_tensor.narrow(1, 0, 1).unwrap(), Device::Cpu)
            .unwrap();
        assert_eq!(i8_copied.dims(), &[2, 1]);
        assert_eq!(i8_copied.storage().as_i8_slice().unwrap(), &[1, 3]);
    }
}
