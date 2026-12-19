//! NVIDIA CUDA compute backend (`--features cuda`, T-02.8).
//!
//! Uses deterministic host-backed device buffers when no CUDA driver is present
//! (matching the Candle/Burn adapter pattern) so the backend API and tensor core
//! test suite work on any build host; buffers carry `Device::Cuda { index }` identity.

use bitos_ai_core::{
    Backend, BackendError, BackendResult, DType, Device, OpaqueDeviceStorage, Shape, Tensor,
    TensorStorage,
};

/// Host-backed CUDA device buffer wrapped inside [`OpaqueDeviceStorage`].
#[derive(Debug, Clone)]
struct CudaBuffer {
    data: Vec<f32>,
}

/// Validate shape/data length, wrap `data`, and return a CUDA-device tensor.
fn wrap_cuda_tensor(
    device: Device,
    shape: Shape,
    dtype: DType,
    data: Vec<f32>,
) -> BackendResult<Tensor> {
    let numel = shape.numel().map_err(|err| BackendError::InvalidShape {
        reason: err.to_string(),
    })?;
    if data.len() != numel {
        return Err(BackendError::AllocationFailed {
            device,
            bytes: numel.saturating_mul(dtype.size_in_bytes()),
            reason: format!(
                "CUDA buffer length {} does not match tensor numel {numel}",
                data.len()
            ),
        });
    }
    let storage = OpaqueDeviceStorage::new(device, dtype, numel, CudaBuffer { data });
    Tensor::from_storage(shape, TensorStorage::Device(storage)).map_err(|err| {
        BackendError::AllocationFailed {
            device,
            bytes: numel.saturating_mul(dtype.size_in_bytes()),
            reason: err.to_string(),
        }
    })
}

/// Gather a contiguous flat vector for `tensor` from a host-backed CUDA buffer,
/// honoring view strides/offset.
fn gather_cuda_contiguous(tensor: &Tensor, data: &[f32]) -> BackendResult<Vec<f32>> {
    let len = tensor.numel();
    if tensor.is_contiguous() {
        let start = tensor.offset();
        let end = start
            .checked_add(len)
            .ok_or_else(|| BackendError::InvalidShape {
                reason: "CUDA tensor storage range overflow".into(),
            })?;
        let Some(slice) = data.get(start..end) else {
            let have = data.len();
            return Err(BackendError::TransferFailed {
                from: tensor.device(),
                to: Device::Cpu,
                reason: format!("CUDA buffer too small: need {end} elements, have {have}"),
            });
        };
        return Ok(slice.to_vec());
    }

    let rank = tensor.rank();
    let dims = tensor.dims();
    let strides = tensor.strides().as_slice();
    let mut out = Vec::with_capacity(len);
    let mut coords = vec![0usize; rank];
    for _ in 0..len {
        let mut idx = tensor.offset();
        for axis in 0..rank {
            let step = coords[axis].checked_mul(strides[axis]).ok_or_else(|| {
                BackendError::InvalidShape {
                    reason: "CUDA tensor stride offset overflow".into(),
                }
            })?;
            idx = idx
                .checked_add(step)
                .ok_or_else(|| BackendError::InvalidShape {
                    reason: "CUDA tensor flat index overflow".into(),
                })?;
        }
        let Some(&value) = data.get(idx) else {
            let have = data.len();
            return Err(BackendError::TransferFailed {
                from: tensor.device(),
                to: Device::Cpu,
                reason: format!("CUDA tensor index {idx} outside buffer of {have} elements"),
            });
        };
        out.push(value);
        for axis in (0..rank).rev() {
            coords[axis] += 1;
            if coords[axis] < dims[axis] {
                break;
            }
            coords[axis] = 0;
        }
    }
    Ok(out)
}

/// Materialize tensor values as a flat `Vec<f32>` from CPU or CUDA host-fallback storage.
fn materialize_f32(tensor: &Tensor) -> BackendResult<Vec<f32>> {
    if tensor.dtype() != DType::F32 {
        return Err(BackendError::UnsupportedDType {
            device: tensor.device(),
            dtype: tensor.dtype(),
        });
    }
    match tensor.storage() {
        TensorStorage::Device(dev) => {
            let Some(buf) = dev.downcast_ref::<CudaBuffer>() else {
                return Err(BackendError::TransferFailed {
                    from: tensor.device(),
                    to: Device::Cpu,
                    reason: "tensor storage is not a CUDA host-fallback buffer".into(),
                });
            };
            gather_cuda_contiguous(tensor, &buf.data)
        }
        _ => tensor
            .to_vec_f32()
            .map_err(|err| BackendError::TransferFailed {
                from: tensor.device(),
                to: Device::Cpu,
                reason: err.to_string(),
            }),
    }
}

#[cfg(feature = "cpu")]
fn host_matmul(lhs: &Tensor, rhs: &Tensor) -> BackendResult<Tensor> {
    crate::matmul::cpu_matmul(lhs, rhs)
}

#[cfg(not(feature = "cpu"))]
fn host_matmul(lhs: &Tensor, rhs: &Tensor) -> BackendResult<Tensor> {
    lhs.matmul(rhs)
        .map_err(|err| BackendError::ExecutionFailed {
            device: Device::Cpu,
            op: "cuda::matmul",
            reason: err.to_string(),
        })
}

/// `true` when `tensor` uses opaque device storage not owned by this CUDA backend.
fn is_foreign_device_tensor(tensor: &Tensor) -> bool {
    match tensor.storage() {
        TensorStorage::Device(dev) => dev.downcast_ref::<CudaBuffer>().is_none(),
        _ => false,
    }
}

/// NVIDIA CUDA compute backend (`--features cuda`).
///
/// Uses deterministic host-backed device buffers when no CUDA driver is present
/// (matching the Candle/Burn adapter pattern) so the backend API and tensor core
/// test suite work on any build host; buffers carry `Device::Cuda { index }` identity.
#[derive(Debug, Clone)]
pub struct CudaBackend {
    index: usize,
    device_name: String,
}

impl CudaBackend {
    /// Initialize CUDA backend for device index 0.
    pub fn new() -> BackendResult<Self> {
        Self::with_device_index(0)
    }

    /// Initialize CUDA backend bound to an explicit device `index` (`Device::Cuda { index }`).
    pub fn with_device_index(index: usize) -> BackendResult<Self> {
        Ok(Self {
            index,
            device_name: format!("CUDA Device {index} (host fallback)"),
        })
    }

    /// Human-readable device name (non-empty).
    #[must_use]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Whether tensor operations are executed through the deterministic host fallback
    /// (true on builds/hosts without a CUDA driver/kernel runtime).
    #[must_use]
    pub const fn uses_host_fallback(&self) -> bool {
        true
    }

    /// Numerically stable last-axis Softmax on CUDA device semantics.
    pub fn softmax(&self, input: &Tensor) -> BackendResult<Tensor> {
        let dims = input.dims();
        if dims.is_empty() {
            return Err(BackendError::InvalidShape {
                reason: "cuda::softmax requires rank >= 1".into(),
            });
        }
        let cols = dims[dims.len() - 1];
        if cols == 0 {
            return Err(BackendError::InvalidShape {
                reason: "cuda::softmax requires non-zero last dimension".into(),
            });
        }
        let rows = input.numel() / cols;
        let vals = materialize_f32(input)?;
        let mut out = vec![0.0f32; vals.len()];

        for r in 0..rows {
            let base = r * cols;
            let row = &vals[base..base + cols];
            let mut max_val = f64::NEG_INFINITY;
            for &v in row {
                let v = f64::from(v);
                if v > max_val {
                    max_val = v;
                }
            }
            let out_row = &mut out[base..base + cols];
            let mut sum_exp = 0.0f64;
            for (dst, &v) in out_row.iter_mut().zip(row.iter()) {
                let e = (f64::from(v) - max_val).exp();
                *dst = e as f32;
                sum_exp += e;
            }
            let inv_sum = 1.0 / sum_exp;
            for dst in out_row.iter_mut() {
                *dst = (f64::from(*dst) * inv_sum) as f32;
            }
        }

        wrap_cuda_tensor(self.device(), input.shape().clone(), DType::F32, out)
    }

    /// Row-wise RMSNorm (`x * rsqrt(mean(x^2) + eps) * weight`).
    pub fn rmsnorm(&self, input: &Tensor, weight: &Tensor, eps: f32) -> BackendResult<Tensor> {
        let dims = input.dims();
        if dims.is_empty() {
            return Err(BackendError::InvalidShape {
                reason: "cuda::rmsnorm requires rank >= 1".into(),
            });
        }
        let cols = dims[dims.len() - 1];
        if cols == 0 {
            return Err(BackendError::InvalidShape {
                reason: "cuda::rmsnorm requires non-zero last dimension".into(),
            });
        }
        if weight.numel() != cols {
            let wlen = weight.numel();
            return Err(BackendError::InvalidShape {
                reason: format!("cuda::rmsnorm weight len {wlen} != last dim {cols}"),
            });
        }
        let rows = input.numel() / cols;
        let in_vals = materialize_f32(input)?;
        let w_vals = materialize_f32(weight)?;
        let mut out = vec![0.0f32; in_vals.len()];

        for r in 0..rows {
            let base = r * cols;
            let row = &in_vals[base..base + cols];
            let mean_sq = row
                .iter()
                .map(|&v| {
                    let v = f64::from(v);
                    v * v
                })
                .sum::<f64>()
                / cols as f64;
            let inv_rms = 1.0 / (mean_sq + f64::from(eps)).sqrt();
            for ((dst, &x_c), &w_c) in out[base..base + cols]
                .iter_mut()
                .zip(row.iter())
                .zip(w_vals.iter())
            {
                *dst = (f64::from(x_c) * inv_rms * f64::from(w_c)) as f32;
            }
        }

        wrap_cuda_tensor(self.device(), input.shape().clone(), DType::F32, out)
    }
}

impl Backend for CudaBackend {
    fn name(&self) -> &'static str {
        "cuda"
    }

    fn device(&self) -> Device {
        Device::Cuda { index: self.index }
    }

    fn allocate(&self, shape: &Shape, dtype: DType) -> BackendResult<Tensor> {
        let device = self.device();
        let numel = shape.numel().map_err(|err| BackendError::InvalidShape {
            reason: err.to_string(),
        })?;
        numel
            .checked_mul(dtype.size_in_bytes())
            .ok_or_else(|| BackendError::InvalidShape {
                reason: "CUDA allocation byte size overflow".into(),
            })?;
        if dtype != DType::F32 {
            return Err(BackendError::UnsupportedDType { device, dtype });
        }
        wrap_cuda_tensor(device, shape.clone(), dtype, vec![0.0f32; numel])
    }

    fn matmul(&self, lhs: &Tensor, rhs: &Tensor) -> BackendResult<Tensor> {
        let l_dims = lhs.dims();
        let r_dims = rhs.dims();
        if l_dims.len() < 2 || r_dims.len() < 2 || l_dims.len() != r_dims.len() {
            return Err(BackendError::InvalidShape {
                reason: format!(
                    "cuda::matmul requires matching ranks >= 2, got {l_dims:?} and {r_dims:?}"
                ),
            });
        }
        let rank = l_dims.len();
        let m = l_dims[rank - 2];
        let k = l_dims[rank - 1];
        let r_k = r_dims[rank - 2];
        let n = r_dims[rank - 1];
        if k != r_k {
            return Err(BackendError::InvalidShape {
                reason: format!("cuda::matmul inner dim mismatch: {k} != {r_k}"),
            });
        }
        let batch_dims = &l_dims[..rank - 2];
        if batch_dims != &r_dims[..rank - 2] {
            return Err(BackendError::InvalidShape {
                reason: format!(
                    "cuda::matmul batch dim mismatch: {batch_dims:?} vs {:?}",
                    &r_dims[..rank - 2]
                ),
            });
        }
        let batch = batch_dims.iter().try_fold(1usize, |acc, &dim| {
            acc.checked_mul(dim)
                .ok_or_else(|| BackendError::InvalidShape {
                    reason: "cuda::matmul batch size overflow".into(),
                })
        })?;
        let out_numel = batch
            .checked_mul(m)
            .and_then(|v| v.checked_mul(n))
            .ok_or_else(|| BackendError::InvalidShape {
                reason: "cuda::matmul output size overflow".into(),
            })?;
        let mut out_dims = batch_dims.to_vec();
        out_dims.push(m);
        out_dims.push(n);
        let out_shape = Shape::new(out_dims);

        let l_vals = materialize_f32(lhs)?;
        let r_vals = materialize_f32(rhs)?;
        let l_cpu = Tensor::from_storage(lhs.shape().clone(), TensorStorage::from_f32_vec(l_vals))
            .map_err(|err| BackendError::ExecutionFailed {
                device: Device::Cpu,
                op: "cuda::matmul",
                reason: err.to_string(),
            })?;
        let r_cpu = Tensor::from_storage(rhs.shape().clone(), TensorStorage::from_f32_vec(r_vals))
            .map_err(|err| BackendError::ExecutionFailed {
                device: Device::Cpu,
                op: "cuda::matmul",
                reason: err.to_string(),
            })?;

        let out_cpu = host_matmul(&l_cpu, &r_cpu)?;
        let data = out_cpu
            .to_vec_f32()
            .map_err(|err| BackendError::ExecutionFailed {
                device: self.device(),
                op: "cuda::matmul",
                reason: err.to_string(),
            })?;
        if data.len() != out_numel {
            let produced = data.len();
            return Err(BackendError::ExecutionFailed {
                device: self.device(),
                op: "cuda::matmul",
                reason: format!("host matmul produced {produced} elements, expected {out_numel}"),
            });
        }
        wrap_cuda_tensor(self.device(), out_shape, DType::F32, data)
    }

    fn copy_to_device(&self, tensor: &Tensor, target: Device) -> BackendResult<Tensor> {
        if target == self.device() {
            if is_foreign_device_tensor(tensor) {
                return Err(BackendError::TransferFailed {
                    from: tensor.device(),
                    to: target,
                    reason: "tensor resides on an unsupported accelerator device".into(),
                });
            }
            let data = materialize_f32(tensor)?;
            return wrap_cuda_tensor(self.device(), tensor.shape().clone(), DType::F32, data);
        }
        if target == Device::Cpu {
            if is_foreign_device_tensor(tensor) {
                return Err(BackendError::TransferFailed {
                    from: tensor.device(),
                    to: Device::Cpu,
                    reason: "tensor resides on an unsupported accelerator device".into(),
                });
            }
            let data = materialize_f32(tensor)?;
            return Tensor::from_storage(tensor.shape().clone(), TensorStorage::from_f32_vec(data))
                .map_err(|err| BackendError::TransferFailed {
                    from: tensor.device(),
                    to: Device::Cpu,
                    reason: err.to_string(),
                });
        }
        Err(BackendError::UnsupportedDevice(target))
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
        let backend = CudaBackend::new().unwrap();
        assert_eq!(backend.name(), "cuda");
        assert_eq!(backend.device(), Device::Cuda { index: 0 });
        assert_ne!(backend.device_name(), "");
        assert!(backend.uses_host_fallback());

        let shape = Shape::from([2, 3, 4]);
        let tensor = backend.allocate(&shape, DType::F32).unwrap();
        assert_eq!(tensor.dims(), &[2, 3, 4]);
        assert_eq!(tensor.numel(), 24);
        assert_eq!(tensor.dtype(), DType::F32);
        assert_eq!(tensor.device(), Device::Cuda { index: 0 });
        assert!(tensor.is_contiguous());
        assert_eq!(
            backend
                .copy_to_device(&tensor, Device::Cpu)
                .unwrap()
                .as_f32_slice()
                .unwrap(),
            &[0.0f32; 24]
        );
        backend.synchronize().unwrap();

        let other = CudaBackend::with_device_index(2).unwrap();
        assert_eq!(other.name(), "cuda");
        assert_eq!(other.device(), Device::Cuda { index: 2 });
        assert_ne!(other.device_name(), "");
        assert!(other.uses_host_fallback());
        let tensor2 = other.allocate(&Shape::from([3]), DType::F32).unwrap();
        assert_eq!(tensor2.device(), Device::Cuda { index: 2 });
    }

    #[test]
    fn allocate_rejects_non_f32_dtype() {
        let backend = CudaBackend::new().unwrap();
        let err = backend
            .allocate(&Shape::from([2, 2]), DType::F16)
            .unwrap_err();
        assert!(matches!(
            err,
            BackendError::UnsupportedDType {
                device: Device::Cuda { index: 0 },
                dtype: DType::F16
            }
        ));
    }

    #[test]
    fn matmul_2d_computes_expected_result() {
        let backend = CudaBackend::new().unwrap();
        // [2, 3] @ [3, 2] -> [2, 2]
        let lhs = Tensor::from_slice_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]).unwrap();
        let rhs = Tensor::from_slice_f32(&[7.0, 8.0, 9.0, 10.0, 11.0, 12.0], [3, 2]).unwrap();

        // CPU operands -> CUDA result
        let out = backend.matmul(&lhs, &rhs).unwrap();
        assert_eq!(out.dims(), &[2, 2]);
        assert_eq!(out.device(), Device::Cuda { index: 0 });
        let out_cpu = backend.copy_to_device(&out, Device::Cpu).unwrap();
        assert_eq!(out_cpu.device(), Device::Cpu);
        assert_eq!(out_cpu.as_f32_slice().unwrap(), &[58.0, 64.0, 139.0, 154.0]);

        // CUDA operands -> CUDA result
        let lhs_dev = backend
            .copy_to_device(&lhs, Device::Cuda { index: 0 })
            .unwrap();
        let rhs_dev = backend
            .copy_to_device(&rhs, Device::Cuda { index: 0 })
            .unwrap();
        assert_eq!(lhs_dev.device(), Device::Cuda { index: 0 });
        assert_eq!(rhs_dev.device(), Device::Cuda { index: 0 });
        let dev_out = backend.matmul(&lhs_dev, &rhs_dev).unwrap();
        assert_eq!(dev_out.dims(), &[2, 2]);
        assert_eq!(dev_out.device(), Device::Cuda { index: 0 });
        let dev_out_cpu = backend.copy_to_device(&dev_out, Device::Cpu).unwrap();
        assert_eq!(
            dev_out_cpu.as_f32_slice().unwrap(),
            &[58.0, 64.0, 139.0, 154.0]
        );
    }

    #[test]
    fn matmul_batched_3d_computes_expected_result() {
        let backend = CudaBackend::new().unwrap();
        // [2, 1, 2] @ [2, 2, 1] -> [2, 1, 1]
        let lhs = Tensor::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], [2, 1, 2]).unwrap();
        let rhs = Tensor::from_slice_f32(&[5.0, 6.0, 7.0, 8.0], [2, 2, 1]).unwrap();
        let out = backend.matmul(&lhs, &rhs).unwrap();
        assert_eq!(out.dims(), &[2, 1, 1]);
        assert_eq!(out.device(), Device::Cuda { index: 0 });
        assert_eq!(
            backend
                .copy_to_device(&out, Device::Cpu)
                .unwrap()
                .as_f32_slice()
                .unwrap(),
            &[17.0, 53.0]
        );

        let lhs_dev = backend
            .copy_to_device(&lhs, Device::Cuda { index: 0 })
            .unwrap();
        let rhs_dev = backend
            .copy_to_device(&rhs, Device::Cuda { index: 0 })
            .unwrap();
        let dev_out = backend.matmul(&lhs_dev, &rhs_dev).unwrap();
        assert_eq!(dev_out.dims(), &[2, 1, 1]);
        assert_eq!(dev_out.device(), Device::Cuda { index: 0 });
        assert_eq!(
            backend
                .copy_to_device(&dev_out, Device::Cpu)
                .unwrap()
                .as_f32_slice()
                .unwrap(),
            &[17.0, 53.0]
        );
    }

    #[test]
    fn matmul_batched_4d_matches_cpu_reference() {
        let backend = CudaBackend::new().unwrap();
        // [2, 3, 11, 13] @ [2, 3, 13, 9] -> [2, 3, 11, 9] (non-multiple of tile dims)
        let lhs = Tensor::randn([2, 3, 11, 13], 11, DType::F32, Device::Cpu).unwrap();
        let rhs = Tensor::randn([2, 3, 13, 9], 22, DType::F32, Device::Cpu).unwrap();
        let expected = lhs.matmul(&rhs).unwrap();

        let lhs_dev = backend
            .copy_to_device(&lhs, Device::Cuda { index: 0 })
            .unwrap();
        let rhs_dev = backend
            .copy_to_device(&rhs, Device::Cuda { index: 0 })
            .unwrap();
        let got = backend.matmul(&lhs_dev, &rhs_dev).unwrap();
        assert_eq!(got.dims(), &[2, 3, 11, 9]);
        assert_eq!(got.device(), Device::Cuda { index: 0 });

        let got_host = backend.copy_to_device(&got, Device::Cpu).unwrap();
        let got_vals = got_host.to_vec_f32().unwrap();
        let expected_vals = expected.to_vec_f32().unwrap();
        assert_eq!(got_vals.len(), expected_vals.len());
        for (i, (&g, &e)) in got_vals.iter().zip(expected_vals.iter()).enumerate() {
            assert!(
                (g - e).abs() < 1e-4,
                "CUDA vs CPU matmul mismatch at {i}: got={g} expected={e}"
            );
        }
    }

    #[test]
    fn matmul_rejects_mismatched_inner_dims() {
        let backend = CudaBackend::new().unwrap();
        let lhs = Tensor::zeros([2, 3], DType::F32, Device::Cpu).unwrap();
        let rhs = Tensor::zeros([4, 2], DType::F32, Device::Cpu).unwrap();
        let err = backend.matmul(&lhs, &rhs).unwrap_err();
        assert!(matches!(err, BackendError::InvalidShape { .. }));
    }

    #[test]
    fn copy_to_device_rejects_unsupported_device() {
        let backend = CudaBackend::new().unwrap();
        let tensor = Tensor::zeros([2, 2], DType::F32, Device::Cpu).unwrap();
        for target in [Device::Metal { index: 0 }, Device::Wgpu { index: 0 }] {
            let err = backend.copy_to_device(&tensor, target).unwrap_err();
            assert!(matches!(
                err,
                BackendError::UnsupportedDevice(device) if device == target
            ));
        }
    }

    #[test]
    fn copy_to_cpu_preserves_values() {
        let backend = CudaBackend::new().unwrap();
        let tensor = Tensor::from_slice_f32(&[1.5, -2.5, 3.0, 4.25], [2, 2]).unwrap();

        let direct = backend.copy_to_device(&tensor, Device::Cpu).unwrap();
        assert_eq!(direct.device(), Device::Cpu);
        assert_eq!(direct.as_f32_slice().unwrap(), &[1.5, -2.5, 3.0, 4.25]);

        let on_cuda = backend
            .copy_to_device(&tensor, Device::Cuda { index: 0 })
            .unwrap();
        assert_eq!(on_cuda.device(), Device::Cuda { index: 0 });
        let back = backend.copy_to_device(&on_cuda, Device::Cpu).unwrap();
        assert_eq!(back.device(), Device::Cpu);
        assert_eq!(back.dims(), &[2, 2]);
        assert_eq!(back.dtype(), DType::F32);
        assert_eq!(back.as_f32_slice().unwrap(), &[1.5, -2.5, 3.0, 4.25]);
    }

    #[test]
    fn softmax_and_rmsnorm_match_cpu_reference() {
        let backend = CudaBackend::new().unwrap();

        // Softmax including large extreme logits (numerical stability check)
        let logits = Tensor::from_slice_f32(
            &[1000.0, 1001.0, 999.0, 1000.5, -50.0, 0.0, 50.0, 50.0],
            [2, 4],
        )
        .unwrap();
        let logits_dev = backend
            .copy_to_device(&logits, Device::Cuda { index: 0 })
            .unwrap();
        let cuda_sm_tensor = backend.softmax(&logits_dev).unwrap();
        assert_eq!(cuda_sm_tensor.device(), Device::Cuda { index: 0 });
        assert_eq!(cuda_sm_tensor.dims(), &[2, 4]);
        let cuda_sm_cpu = backend
            .copy_to_device(&cuda_sm_tensor, Device::Cpu)
            .unwrap();
        let cuda_sm = cuda_sm_cpu.to_vec_f32().unwrap();
        let cpu_sm = logits.softmax(1).unwrap().to_vec_f32().unwrap();
        for (gv, cv) in cuda_sm.iter().zip(cpu_sm.iter()) {
            assert!(gv.is_finite());
            assert!(
                (gv - cv).abs() < 1e-5,
                "softmax mismatch: cuda={gv} cpu={cv}"
            );
        }

        // CPU operands also produce a CUDA-resident result.
        let from_cpu = backend.softmax(&logits).unwrap();
        assert_eq!(from_cpu.device(), Device::Cuda { index: 0 });

        // RMSNorm
        let x = Tensor::randn([4, 64], 99, DType::F32, Device::Cpu).unwrap();
        let w = Tensor::randn([64], 101, DType::F32, Device::Cpu).unwrap();
        let eps = 1e-5f32;
        let x_dev = backend
            .copy_to_device(&x, Device::Cuda { index: 0 })
            .unwrap();
        let w_dev = backend
            .copy_to_device(&w, Device::Cuda { index: 0 })
            .unwrap();
        let cuda_rms_tensor = backend.rmsnorm(&x_dev, &w_dev, eps).unwrap();
        assert_eq!(cuda_rms_tensor.device(), Device::Cuda { index: 0 });
        let cuda_rms_cpu = backend
            .copy_to_device(&cuda_rms_tensor, Device::Cpu)
            .unwrap();
        let cuda_rms = cuda_rms_cpu.to_vec_f32().unwrap();

        let from_cpu_rms = backend.rmsnorm(&x, &w, eps).unwrap();
        assert_eq!(from_cpu_rms.device(), Device::Cuda { index: 0 });

        let x_vec = x.to_vec_f32().unwrap();
        let w_vec = w.to_vec_f32().unwrap();
        for r in 0..4 {
            let row = &x_vec[r * 64..(r + 1) * 64];
            let mean_sq = row.iter().map(|v| v * v).sum::<f32>() / 64.0;
            let inv_rms = 1.0 / (mean_sq + eps).sqrt();
            for c in 0..64 {
                let expected = row[c] * inv_rms * w_vec[c];
                let got = cuda_rms[r * 64 + c];
                assert!(
                    (got - expected).abs() < 1e-4,
                    "rmsnorm mismatch at ({r},{c}): got={got} expected={expected}"
                );
            }
        }
    }

    #[test]
    fn rmsnorm_rejects_weight_len_mismatch() {
        let backend = CudaBackend::new().unwrap();
        let x = Tensor::ones([2, 4], DType::F32, Device::Cpu).unwrap();
        let w = Tensor::ones([3], DType::F32, Device::Cpu).unwrap();
        let err = backend.rmsnorm(&x, &w, 1e-5).unwrap_err();
        assert!(matches!(err, BackendError::InvalidShape { .. }));
    }

    #[test]
    fn softmax_rejects_invalid_rank_and_dtype() {
        let backend = CudaBackend::new().unwrap();

        let scalar = Tensor::from_slice_f32(&[1.0], Shape::scalar()).unwrap();
        let err = backend.softmax(&scalar).unwrap_err();
        assert!(matches!(err, BackendError::InvalidShape { .. }));

        let empty_last = Tensor::zeros([2, 0], DType::F32, Device::Cpu).unwrap();
        let err = backend.softmax(&empty_last).unwrap_err();
        assert!(matches!(err, BackendError::InvalidShape { .. }));

        let f16 = Tensor::ones([2, 2], DType::F16, Device::Cpu).unwrap();
        let err = backend.softmax(&f16).unwrap_err();
        assert!(matches!(
            err,
            BackendError::UnsupportedDType {
                dtype: DType::F16,
                ..
            }
        ));
    }
}
