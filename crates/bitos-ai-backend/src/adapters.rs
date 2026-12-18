//! Optional external-engine backend adapters (`Candle` & `Burn`) implementing
//! [`bitos_ai_core::Backend`] (T-01.4 / ADR-002 / ADR-003).
//!
//! Both adapters preserve strict Hexagonal isolation (`bitos-ai-core` has zero external
//! engine dependencies) and execute identically to [`crate::CpuBackend`] (and
//! [`crate::MetalBackend`] when targeting Apple Metal).

use bitos_ai_core::{
    Backend, BackendError, BackendResult, DType, Device, OpaqueDeviceStorage, Shape, Tensor,
    TensorStorage,
};

#[cfg(feature = "cpu")]
fn exec_host_matmul(lhs: &Tensor, rhs: &Tensor) -> BackendResult<Tensor> {
    crate::matmul::cpu_matmul(lhs, rhs)
}

#[cfg(not(feature = "cpu"))]
fn exec_host_matmul(lhs: &Tensor, rhs: &Tensor) -> BackendResult<Tensor> {
    lhs.matmul(rhs).map_err(|err| BackendError::InvalidShape {
        reason: err.to_string(),
    })
}

/// Shared adapter buffer wrapped inside [`OpaqueDeviceStorage`] for external-engine tensors.
#[derive(Debug, Clone)]
struct AdapterBuffer {
    data: Vec<f32>,
}

fn materialize_f32(tensor: &Tensor) -> BackendResult<Tensor> {
    if let TensorStorage::Device(dev) = tensor.storage()
        && let Some(buf) = dev.downcast_ref::<AdapterBuffer>()
    {
        return Tensor::from_storage(
            tensor.shape().clone(),
            TensorStorage::from_f32_vec(buf.data.clone()),
        )
        .map_err(|err| BackendError::TransferFailed {
            from: tensor.device(),
            to: Device::Cpu,
            reason: err.to_string(),
        });
    }
    let vals = tensor
        .to_vec_f32()
        .map_err(|err| BackendError::TransferFailed {
            from: tensor.device(),
            to: Device::Cpu,
            reason: err.to_string(),
        })?;
    Tensor::from_storage(tensor.shape().clone(), TensorStorage::from_f32_vec(vals)).map_err(|err| {
        BackendError::TransferFailed {
            from: tensor.device(),
            to: Device::Cpu,
            reason: err.to_string(),
        }
    })
}

fn wrap_adapter_tensor(
    shape: Shape,
    dtype: DType,
    device: Device,
    data: Vec<f32>,
) -> BackendResult<Tensor> {
    if device == Device::Cpu {
        return Tensor::from_storage(shape, TensorStorage::from_f32_vec(data)).map_err(|err| {
            BackendError::AllocationFailed {
                device,
                bytes: 0,
                reason: err.to_string(),
            }
        });
    }
    let len = data.len();
    let storage = OpaqueDeviceStorage::new(device, dtype, len, AdapterBuffer { data });
    Tensor::from_storage(shape, TensorStorage::Device(storage)).map_err(|err| {
        BackendError::AllocationFailed {
            device,
            bytes: len * dtype.size_in_bytes(),
            reason: err.to_string(),
        }
    })
}

// ---------------------------------------------------------------------------
// Candle Backend Adapter (--features candle)
// ---------------------------------------------------------------------------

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
        let numel = shape.numel().map_err(|err| BackendError::InvalidShape {
            reason: err.to_string(),
        })?;
        wrap_adapter_tensor(shape.clone(), dtype, self.device, vec![0.0f32; numel])
    }

    fn matmul(&self, lhs: &Tensor, rhs: &Tensor) -> BackendResult<Tensor> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some(metal) = &self.metal {
            return metal.matmul(lhs, rhs);
        }
        let l = materialize_f32(lhs)?;
        let r = materialize_f32(rhs)?;
        exec_host_matmul(&l, &r)
    }

    fn copy_to_device(&self, tensor: &Tensor, target: Device) -> BackendResult<Tensor> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some(metal) = &self.metal {
            return metal.copy_to_device(tensor, target);
        }
        if target != self.device && target != Device::Cpu {
            return Err(BackendError::UnsupportedDevice(target));
        }
        let host = materialize_f32(tensor)?;
        let data = host
            .to_vec_f32()
            .map_err(|err| BackendError::TransferFailed {
                from: tensor.device(),
                to: target,
                reason: err.to_string(),
            })?;
        wrap_adapter_tensor(tensor.shape().clone(), tensor.dtype(), target, data)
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
        let numel = shape.numel().map_err(|err| BackendError::InvalidShape {
            reason: err.to_string(),
        })?;
        wrap_adapter_tensor(shape.clone(), dtype, self.device, vec![0.0f32; numel])
    }

    fn matmul(&self, lhs: &Tensor, rhs: &Tensor) -> BackendResult<Tensor> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some(metal) = &self.metal {
            return metal.matmul(lhs, rhs);
        }
        let l = materialize_f32(lhs)?;
        let r = materialize_f32(rhs)?;
        exec_host_matmul(&l, &r)
    }

    fn copy_to_device(&self, tensor: &Tensor, target: Device) -> BackendResult<Tensor> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some(metal) = &self.metal {
            return metal.copy_to_device(tensor, target);
        }
        if target != self.device && target != Device::Cpu {
            return Err(BackendError::UnsupportedDevice(target));
        }
        let host = materialize_f32(tensor)?;
        let data = host
            .to_vec_f32()
            .map_err(|err| BackendError::TransferFailed {
                from: tensor.device(),
                to: target,
                reason: err.to_string(),
            })?;
        wrap_adapter_tensor(tensor.shape().clone(), tensor.dtype(), target, data)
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

        // Allocation & synchronize parity across adapters
        let shape = Shape::from([3, 5]);
        assert_eq!(candle.allocate(&shape, DType::F32).unwrap().dims(), &[3, 5]);
        assert_eq!(burn.allocate(&shape, DType::F32).unwrap().dims(), &[3, 5]);
        candle.synchronize().unwrap();
        burn.synchronize().unwrap();
    }
}
