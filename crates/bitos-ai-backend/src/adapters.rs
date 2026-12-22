//! Optional external-engine backend adapters (`Candle` & `Burn`) implementing
//! [`bitos_ai_core::Backend`] (T-01.4 / ADR-002 / ADR-003).
//!
//! Both adapters preserve strict Hexagonal isolation (`bitos-ai-core` has zero external
//! engine dependencies):
//! - `CandleBackend` executes matrix multiplication with `candle-core` on CPU (and
//!   delegates to [`crate::MetalBackend`] for `Device::Metal { index: 0 }` when built
//!   with the `metal` feature on macOS).
//! - `BurnBackend` executes matrix multiplication with Burn's `ndarray` backend on CPU
//!   (and delegates to `MetalBackend` for `Device::Metal { index: 0 }` on macOS).

use bitos_ai_core::{
    Backend, BackendError, BackendResult, DType, Device, Shape, Tensor, TensorStorage,
};

fn unsupported_dtype(device: Device, dtype: DType) -> BackendError {
    BackendError::UnsupportedDType { device, dtype }
}

fn ensure_cpu_f32(tensor: &Tensor, backend: Device, op: &'static str) -> BackendResult<()> {
    if tensor.device() != Device::Cpu {
        return Err(BackendError::TransferFailed {
            from: tensor.device(),
            to: backend,
            reason: format!("{op} requires CPU tensors"),
        });
    }
    if tensor.dtype() != DType::F32 {
        return Err(unsupported_dtype(tensor.device(), tensor.dtype()));
    }
    Ok(())
}

fn cpu_tensor_from_f32(shape: Shape, values: Vec<f32>) -> BackendResult<Tensor> {
    Tensor::from_storage(shape, TensorStorage::from_f32_vec(values)).map_err(|err| {
        BackendError::InvalidShape {
            reason: err.to_string(),
        }
    })
}

// ---------------------------------------------------------------------------
// Candle Backend Adapter (--features candle)
// ---------------------------------------------------------------------------

#[cfg(feature = "candle")]
fn candle_error(device: Device, op: &'static str, err: &candle_core::Error) -> BackendError {
    BackendError::ExecutionFailed {
        device,
        op,
        reason: err.to_string(),
    }
}

#[cfg(feature = "candle")]
fn tensor_to_candle(tensor: &Tensor) -> BackendResult<candle_core::Tensor> {
    ensure_cpu_f32(tensor, Device::Cpu, "candle::matmul")?;
    let values = tensor
        .to_vec_f32()
        .map_err(|err| BackendError::TransferFailed {
            from: tensor.device(),
            to: Device::Cpu,
            reason: err.to_string(),
        })?;
    candle_core::Tensor::from_vec(
        values,
        candle_core::Shape::from(tensor.dims().to_vec()),
        &candle_core::Device::Cpu,
    )
    .map_err(|err| candle_error(Device::Cpu, "candle::from_vec", &err))
}

/// Optional **Candle** compute backend adapter (`--features candle`, ADR-002).
#[cfg(feature = "candle")]
#[derive(Debug, Clone)]
pub struct CandleBackend {
    device: Device,
    #[cfg(all(feature = "metal", target_os = "macos"))]
    metal: Option<crate::MetalBackend>,
}

#[cfg(feature = "candle")]
impl CandleBackend {
    /// Construct a `CandleBackend` targeting `device` (`Device::Cpu` or `Device::Metal`).
    pub fn new(device: Device) -> BackendResult<Self> {
        match device {
            Device::Cpu => Ok(Self {
                device,
                #[cfg(all(feature = "metal", target_os = "macos"))]
                metal: None,
            }),
            Device::Metal { index: 0 } => {
                #[cfg(all(feature = "metal", target_os = "macos"))]
                {
                    let metal = crate::MetalBackend::new()?;
                    Ok(Self {
                        device,
                        metal: Some(metal),
                    })
                }
                #[cfg(not(all(feature = "metal", target_os = "macos")))]
                {
                    Err(BackendError::UnsupportedDevice(device))
                }
            }
            other => Err(BackendError::UnsupportedDevice(other)),
        }
    }

    /// Convenience constructor for CPU-targeted Candle execution.
    #[must_use]
    pub const fn cpu() -> Self {
        Self {
            device: Device::Cpu,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            metal: None,
        }
    }
}

#[cfg(feature = "candle")]
impl Default for CandleBackend {
    fn default() -> Self {
        Self::cpu()
    }
}

#[cfg(feature = "candle")]
impl Backend for CandleBackend {
    fn name(&self) -> &'static str {
        "candle"
    }

    fn device(&self) -> Device {
        self.device
    }

    fn allocate(&self, shape: &Shape, dtype: DType) -> BackendResult<Tensor> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some(metal) = &self.metal {
            return metal.allocate(shape, dtype);
        }
        if dtype != DType::F32 {
            return Err(unsupported_dtype(self.device, dtype));
        }
        let numel = shape.numel().map_err(|err| BackendError::InvalidShape {
            reason: err.to_string(),
        })?;
        let candle_tensor = candle_core::Tensor::zeros(
            candle_core::Shape::from(shape.dims().to_vec()),
            candle_core::DType::F32,
            &candle_core::Device::Cpu,
        )
        .map_err(|err| candle_error(self.device, "candle::allocate", &err))?;
        let values = candle_tensor
            .flatten_all()
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|err| candle_error(self.device, "candle::allocate", &err))?;
        if values.len() != numel {
            return Err(BackendError::AllocationFailed {
                device: self.device,
                bytes: numel.saturating_mul(dtype.size_in_bytes()),
                reason: format!(
                    "candle produced {} values for {numel} elements",
                    values.len()
                ),
            });
        }
        cpu_tensor_from_f32(shape.clone(), values)
    }

    fn matmul(&self, lhs: &Tensor, rhs: &Tensor) -> BackendResult<Tensor> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some(metal) = &self.metal {
            return metal.matmul(lhs, rhs);
        }
        let l = tensor_to_candle(lhs)?;
        let r = tensor_to_candle(rhs)?;
        let out = l
            .broadcast_matmul(&r)
            .map_err(|err| candle_error(self.device, "candle::matmul", &err))?;
        let shape = Shape::from(out.dims().to_vec());
        let values = out
            .flatten_all()
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|err| candle_error(self.device, "candle::matmul", &err))?;
        cpu_tensor_from_f32(shape, values)
    }

    fn copy_to_device(&self, tensor: &Tensor, target: Device) -> BackendResult<Tensor> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some(metal) = &self.metal {
            return metal.copy_to_device(tensor, target);
        }
        if target != Device::Cpu {
            return Err(BackendError::UnsupportedDevice(target));
        }
        ensure_cpu_f32(tensor, target, "candle::copy_to_device")?;
        let data = tensor
            .to_vec_f32()
            .map_err(|err| BackendError::TransferFailed {
                from: tensor.device(),
                to: target,
                reason: err.to_string(),
            })?;
        cpu_tensor_from_f32(tensor.shape().clone(), data)
    }

    fn synchronize(&self) -> BackendResult<()> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some(metal) = &self.metal {
            return metal.synchronize();
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Burn Backend Adapter (--features burn)
// ---------------------------------------------------------------------------

/// Burn NDArray CPU backend engine used by [`BurnBackend`].
#[cfg(feature = "burn")]
type BurnEngine = burn_ndarray::NdArray<f32>;

/// Rank-dispatched Burn tensor wrapper (Burn's high-level `Tensor` encodes rank
/// in a const generic, while [`bitos_ai_core::Backend`] operates on dynamic ranks).
#[cfg(feature = "burn")]
#[derive(Clone)]
enum BurnTensor {
    R1(burn_tensor::Tensor<BurnEngine, 1>),
    R2(burn_tensor::Tensor<BurnEngine, 2>),
    R3(burn_tensor::Tensor<BurnEngine, 3>),
    R4(burn_tensor::Tensor<BurnEngine, 4>),
    R5(burn_tensor::Tensor<BurnEngine, 5>),
    R6(burn_tensor::Tensor<BurnEngine, 6>),
    R7(burn_tensor::Tensor<BurnEngine, 7>),
    R8(burn_tensor::Tensor<BurnEngine, 8>),
}

#[cfg(feature = "burn")]
fn burn_error(device: Device, op: &'static str, reason: impl Into<String>) -> BackendError {
    BackendError::ExecutionFailed {
        device,
        op,
        reason: reason.into(),
    }
}

#[cfg(feature = "burn")]
impl BurnTensor {
    fn device() -> burn_ndarray::NdArrayDevice {
        burn_ndarray::NdArrayDevice::Cpu
    }

    fn from_f32_with_rank(data: Vec<f32>, shape: &[usize], rank: usize) -> BackendResult<Self> {
        if shape.len() != rank {
            return Err(BackendError::InvalidShape {
                reason: format!(
                    "burn shape rank {} does not match target rank {rank}",
                    shape.len()
                ),
            });
        }
        let tensor_data = burn_tensor::TensorData::new(data, shape.to_vec());
        let device = Self::device();
        match rank {
            1 => Ok(Self::R1(burn_tensor::Tensor::from_data(
                tensor_data,
                &device,
            ))),
            2 => Ok(Self::R2(burn_tensor::Tensor::from_data(
                tensor_data,
                &device,
            ))),
            3 => Ok(Self::R3(burn_tensor::Tensor::from_data(
                tensor_data,
                &device,
            ))),
            4 => Ok(Self::R4(burn_tensor::Tensor::from_data(
                tensor_data,
                &device,
            ))),
            5 => Ok(Self::R5(burn_tensor::Tensor::from_data(
                tensor_data,
                &device,
            ))),
            6 => Ok(Self::R6(burn_tensor::Tensor::from_data(
                tensor_data,
                &device,
            ))),
            7 => Ok(Self::R7(burn_tensor::Tensor::from_data(
                tensor_data,
                &device,
            ))),
            8 => Ok(Self::R8(burn_tensor::Tensor::from_data(
                tensor_data,
                &device,
            ))),
            other => Err(BackendError::InvalidShape {
                reason: format!("burn adapter supports ranks 1..=8, got {other}"),
            }),
        }
    }

    fn zeros(shape: &[usize]) -> BackendResult<Self> {
        let device = Self::device();
        match shape.len() {
            1 => Ok(Self::R1(burn_tensor::Tensor::zeros(
                shape.to_vec(),
                &device,
            ))),
            2 => Ok(Self::R2(burn_tensor::Tensor::zeros(
                shape.to_vec(),
                &device,
            ))),
            3 => Ok(Self::R3(burn_tensor::Tensor::zeros(
                shape.to_vec(),
                &device,
            ))),
            4 => Ok(Self::R4(burn_tensor::Tensor::zeros(
                shape.to_vec(),
                &device,
            ))),
            5 => Ok(Self::R5(burn_tensor::Tensor::zeros(
                shape.to_vec(),
                &device,
            ))),
            6 => Ok(Self::R6(burn_tensor::Tensor::zeros(
                shape.to_vec(),
                &device,
            ))),
            7 => Ok(Self::R7(burn_tensor::Tensor::zeros(
                shape.to_vec(),
                &device,
            ))),
            8 => Ok(Self::R8(burn_tensor::Tensor::zeros(
                shape.to_vec(),
                &device,
            ))),
            other => Err(BackendError::InvalidShape {
                reason: format!("burn adapter supports ranks 1..=8, got {other}"),
            }),
        }
    }

    fn to_parts(&self) -> BackendResult<(Shape, Vec<f32>)> {
        let (shape, data) = match self {
            Self::R1(t) => (t.shape().dims, t.clone().into_data().into_vec::<f32>()),
            Self::R2(t) => (t.shape().dims, t.clone().into_data().into_vec::<f32>()),
            Self::R3(t) => (t.shape().dims, t.clone().into_data().into_vec::<f32>()),
            Self::R4(t) => (t.shape().dims, t.clone().into_data().into_vec::<f32>()),
            Self::R5(t) => (t.shape().dims, t.clone().into_data().into_vec::<f32>()),
            Self::R6(t) => (t.shape().dims, t.clone().into_data().into_vec::<f32>()),
            Self::R7(t) => (t.shape().dims, t.clone().into_data().into_vec::<f32>()),
            Self::R8(t) => (t.shape().dims, t.clone().into_data().into_vec::<f32>()),
        };
        let data =
            data.map_err(|err| burn_error(Device::Cpu, "burn::into_data", err.to_string()))?;
        Ok((Shape::from(shape), data))
    }

    fn matmul(&self, rhs: &Self) -> BackendResult<Self> {
        macro_rules! same_rank_matmul {
            ($l:expr, $r:expr) => {
                $l.clone().matmul($r.clone())
            };
        }
        match (self, rhs) {
            (Self::R1(l), Self::R1(r)) => Ok(Self::R1(same_rank_matmul!(l, r))),
            (Self::R2(l), Self::R2(r)) => Ok(Self::R2(same_rank_matmul!(l, r))),
            (Self::R3(l), Self::R3(r)) => Ok(Self::R3(same_rank_matmul!(l, r))),
            (Self::R4(l), Self::R4(r)) => Ok(Self::R4(same_rank_matmul!(l, r))),
            (Self::R5(l), Self::R5(r)) => Ok(Self::R5(same_rank_matmul!(l, r))),
            (Self::R6(l), Self::R6(r)) => Ok(Self::R6(same_rank_matmul!(l, r))),
            (Self::R7(l), Self::R7(r)) => Ok(Self::R7(same_rank_matmul!(l, r))),
            (Self::R8(l), Self::R8(r)) => Ok(Self::R8(same_rank_matmul!(l, r))),
            _ => Err(BackendError::InvalidShape {
                reason: "burn matmul operands must have matching padded rank".into(),
            }),
        }
    }
}

#[cfg(feature = "burn")]
fn tensor_to_burn(tensor: &Tensor, target_rank: usize) -> BackendResult<BurnTensor> {
    ensure_cpu_f32(tensor, Device::Cpu, "burn::matmul")?;
    let values = tensor
        .to_vec_f32()
        .map_err(|err| BackendError::TransferFailed {
            from: tensor.device(),
            to: Device::Cpu,
            reason: err.to_string(),
        })?;
    let mut shape = tensor.dims().to_vec();
    if shape.len() > target_rank {
        return Err(BackendError::InvalidShape {
            reason: "burn matmul target rank smaller than operand rank".into(),
        });
    }
    while shape.len() < target_rank {
        shape.insert(0, 1);
    }
    BurnTensor::from_f32_with_rank(values, &shape, target_rank)
}

/// Optional **Burn** compute backend adapter (`--features burn`, ADR-002).
#[cfg(feature = "burn")]
#[derive(Debug, Clone)]
pub struct BurnBackend {
    device: Device,
    autodiff_enabled: bool,
    #[cfg(all(feature = "metal", target_os = "macos"))]
    metal: Option<crate::MetalBackend>,
}

#[cfg(feature = "burn")]
impl BurnBackend {
    /// Construct a `BurnBackend` targeting `device`.
    pub fn new(device: Device, autodiff_enabled: bool) -> BackendResult<Self> {
        match device {
            Device::Cpu => Ok(Self {
                device,
                autodiff_enabled,
                #[cfg(all(feature = "metal", target_os = "macos"))]
                metal: None,
            }),
            Device::Metal { index: 0 } => {
                #[cfg(all(feature = "metal", target_os = "macos"))]
                {
                    let metal = crate::MetalBackend::new()?;
                    Ok(Self {
                        device,
                        autodiff_enabled,
                        metal: Some(metal),
                    })
                }
                #[cfg(not(all(feature = "metal", target_os = "macos")))]
                {
                    Err(BackendError::UnsupportedDevice(device))
                }
            }
            other => Err(BackendError::UnsupportedDevice(other)),
        }
    }

    /// Convenience constructor for CPU-targeted Burn execution.
    #[must_use]
    pub const fn cpu() -> Self {
        Self {
            device: Device::Cpu,
            autodiff_enabled: false,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            metal: None,
        }
    }

    /// Whether Burn autodiff mode is enabled on this adapter.
    #[must_use]
    pub const fn autodiff_enabled(&self) -> bool {
        self.autodiff_enabled
    }
}

#[cfg(feature = "burn")]
impl Default for BurnBackend {
    fn default() -> Self {
        Self::cpu()
    }
}

#[cfg(feature = "burn")]
impl Backend for BurnBackend {
    fn name(&self) -> &'static str {
        "burn"
    }

    fn device(&self) -> Device {
        self.device
    }

    fn allocate(&self, shape: &Shape, dtype: DType) -> BackendResult<Tensor> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some(metal) = &self.metal {
            return metal.allocate(shape, dtype);
        }
        if dtype != DType::F32 {
            return Err(unsupported_dtype(self.device, dtype));
        }
        let tensor = BurnTensor::zeros(shape.dims())?;
        let (out_shape, values) = tensor.to_parts()?;
        cpu_tensor_from_f32(out_shape, values)
    }

    fn matmul(&self, lhs: &Tensor, rhs: &Tensor) -> BackendResult<Tensor> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some(metal) = &self.metal {
            return metal.matmul(lhs, rhs);
        }
        if lhs.device() != Device::Cpu || rhs.device() != Device::Cpu {
            return Err(BackendError::TransferFailed {
                from: lhs.device(),
                to: Device::Cpu,
                reason: "burn matmul requires CPU tensors".into(),
            });
        }
        let rank = lhs.rank().max(rhs.rank());
        let l = tensor_to_burn(lhs, rank)?;
        let r = tensor_to_burn(rhs, rank)?;
        let out = l.matmul(&r)?;
        let (shape, values) = out.to_parts()?;
        cpu_tensor_from_f32(shape, values)
    }

    fn copy_to_device(&self, tensor: &Tensor, target: Device) -> BackendResult<Tensor> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some(metal) = &self.metal {
            return metal.copy_to_device(tensor, target);
        }
        if target != Device::Cpu {
            return Err(BackendError::UnsupportedDevice(target));
        }
        ensure_cpu_f32(tensor, target, "burn::copy_to_device")?;
        let data = tensor
            .to_vec_f32()
            .map_err(|err| BackendError::TransferFailed {
                from: tensor.device(),
                to: target,
                reason: err.to_string(),
            })?;
        cpu_tensor_from_f32(tensor.shape().clone(), data)
    }

    fn synchronize(&self) -> BackendResult<()> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some(metal) = &self.metal {
            return metal.synchronize();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "cpu")]
    use crate::CpuBackend;

    #[cfg(all(feature = "cpu", feature = "candle", feature = "burn"))]
    #[test]
    fn cpu_candle_and_burn_adapters_execute_identically() {
        let cpu = CpuBackend::new();
        let candle = CandleBackend::cpu();
        let burn = BurnBackend::new(Device::Cpu, true).unwrap();

        assert_eq!(candle.name(), "candle");
        assert_eq!(burn.name(), "burn");
        assert!(burn.autodiff_enabled());

        // 4D attention-like batched matmul [B=2, H=4, T=8, D=16] @ [2, 4, 16, 8]
        let q = Tensor::randn([2, 4, 8, 16], 101, DType::F32, Device::Cpu).unwrap();
        let kt = Tensor::randn([2, 4, 16, 8], 202, DType::F32, Device::Cpu).unwrap();

        let out_cpu = cpu.matmul(&q, &kt).unwrap().to_vec_f32().unwrap();
        let out_candle = candle.matmul(&q, &kt).unwrap().to_vec_f32().unwrap();
        let out_burn = burn.matmul(&q, &kt).unwrap().to_vec_f32().unwrap();

        assert_eq!(out_cpu.len(), out_candle.len());
        assert_eq!(out_cpu.len(), out_burn.len());
        for i in 0..out_cpu.len() {
            assert!((out_cpu[i] - out_candle[i]).abs() < 1e-6);
            assert!((out_cpu[i] - out_burn[i]).abs() < 1e-6);
        }

        // Non-contiguous transposed view and batched broadcast with rank mismatch.
        let base = Tensor::randn([4, 6], 303, DType::F32, Device::Cpu).unwrap();
        let lhs_view = base.transpose(0, 1).unwrap();
        let rhs = Tensor::randn([4, 3], 404, DType::F32, Device::Cpu).unwrap();
        let expected = cpu.matmul(&lhs_view, &rhs).unwrap().to_vec_f32().unwrap();
        let candle_view = candle
            .matmul(&lhs_view, &rhs)
            .unwrap()
            .to_vec_f32()
            .unwrap();
        let burn_view = burn.matmul(&lhs_view, &rhs).unwrap().to_vec_f32().unwrap();
        assert_eq!(expected.len(), candle_view.len());
        assert_eq!(expected.len(), burn_view.len());
        for i in 0..expected.len() {
            assert!((expected[i] - candle_view[i]).abs() < 1e-5);
            assert!((expected[i] - burn_view[i]).abs() < 1e-5);
        }

        let batched_lhs = Tensor::randn([2, 1, 2, 3], 505, DType::F32, Device::Cpu).unwrap();
        let batched_rhs = Tensor::randn([3, 4], 606, DType::F32, Device::Cpu).unwrap();
        let expected_batched = cpu.matmul(&batched_lhs, &batched_rhs).unwrap();
        let candle_batched = candle.matmul(&batched_lhs, &batched_rhs).unwrap();
        let burn_batched = burn.matmul(&batched_lhs, &batched_rhs).unwrap();
        assert_eq!(expected_batched.dims(), candle_batched.dims());
        assert_eq!(expected_batched.dims(), burn_batched.dims());
        let exp = expected_batched.to_vec_f32().unwrap();
        let can = candle_batched.to_vec_f32().unwrap();
        let bur = burn_batched.to_vec_f32().unwrap();
        for i in 0..exp.len() {
            assert!((exp[i] - can[i]).abs() < 1e-5);
            assert!((exp[i] - bur[i]).abs() < 1e-5);
        }

        // Allocation & synchronize parity across adapters
        let shape = Shape::from([3, 5]);
        assert_eq!(candle.allocate(&shape, DType::F32).unwrap().dims(), &[3, 5]);
        assert_eq!(burn.allocate(&shape, DType::F32).unwrap().dims(), &[3, 5]);
        candle.synchronize().unwrap();
        burn.synchronize().unwrap();
    }
}
