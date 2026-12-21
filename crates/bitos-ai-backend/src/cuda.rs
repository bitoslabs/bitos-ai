//! NVIDIA CUDA compute backend (`--features cuda`, T-02.8).
//!
//! Uses the real CUDA driver, cuBLAS SGEMM, and NVRTC-compiled softmax/RMSNorm kernels when
//! a CUDA runtime is available. When no CUDA driver/library can be loaded (or kernel
//! compilation fails), falls back deterministically to host-backed device buffers carrying
//! `Device::Cuda { index }` identity so the backend API and tensor tests work on any host.

use std::sync::Arc;

use bitos_ai_core::{
    Backend, BackendError, BackendResult, DType, Device, OpaqueDeviceStorage, Shape, Strides,
    Tensor, TensorStorage,
};
use cudarc::cublas::sys::cublasOperation_t;
use cudarc::cublas::{CudaBlas, Gemm, GemmConfig};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};

const CUDA_KERNEL_SOURCE: &str = r#"
extern "C" __global__ void bitos_softmax_f32(
    const float* input,
    float* output,
    int rows,
    int cols
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) { return; }
    const float* src = input + (long long)row * cols;
    float* dst = output + (long long)row * cols;
    float max_val = -INFINITY;
    for (int c = 0; c < cols; ++c) {
        max_val = fmaxf(max_val, src[c]);
    }
    float sum = 0.0f;
    for (int c = 0; c < cols; ++c) {
        float e = expf(src[c] - max_val);
        dst[c] = e;
        sum += e;
    }
    float inv = 1.0f / sum;
    for (int c = 0; c < cols; ++c) {
        dst[c] *= inv;
    }
}

extern "C" __global__ void bitos_rmsnorm_f32(
    const float* input,
    const float* weight,
    float* output,
    int rows,
    int cols,
    float eps
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) { return; }
    const float* src = input + (long long)row * cols;
    float* dst = output + (long long)row * cols;
    float sum_sq = 0.0f;
    for (int c = 0; c < cols; ++c) {
        sum_sq += src[c] * src[c];
    }
    float inv_rms = rsqrtf(sum_sq / (float)cols + eps);
    for (int c = 0; c < cols; ++c) {
        dst[c] = src[c] * inv_rms * weight[c];
    }
}
"#;

/// Shape/broadcast plan for CUDA matmul, independent of the operand device.
struct CudaMatMulPlan {
    out_shape: Shape,
    m: usize,
    k: usize,
    n: usize,
    batch_shape: Shape,
    batch_count: usize,
    lhs_batch_strides: Strides,
    rhs_batch_strides: Strides,
}

impl CudaMatMulPlan {
    fn build(lhs: &Tensor, rhs: &Tensor) -> BackendResult<Self> {
        let lhs_dims = lhs.dims();
        let rhs_dims = rhs.dims();
        if lhs_dims.len() < 2 || rhs_dims.len() < 2 {
            return Err(BackendError::InvalidShape {
                reason: format!(
                    "cuda::matmul requires ranks >= 2, got {lhs_dims:?} and {rhs_dims:?}"
                ),
            });
        }
        let m = lhs_dims[lhs_dims.len() - 2];
        let k = lhs_dims[lhs_dims.len() - 1];
        let r_k = rhs_dims[rhs_dims.len() - 2];
        let n = rhs_dims[rhs_dims.len() - 1];
        if k != r_k {
            return Err(BackendError::InvalidShape {
                reason: format!("cuda::matmul inner dim mismatch: {k} != {r_k}"),
            });
        }
        let lhs_batch_shape = Shape::from(&lhs_dims[..lhs_dims.len() - 2]);
        let rhs_batch_shape = Shape::from(&rhs_dims[..rhs_dims.len() - 2]);
        let batch_shape = lhs_batch_shape
            .broadcast_with(&rhs_batch_shape)
            .map_err(|err| BackendError::InvalidShape {
                reason: err.to_string(),
            })?;
        let lhs_unit =
            lhs_batch_shape
                .contiguous_strides()
                .map_err(|err| BackendError::InvalidShape {
                    reason: err.to_string(),
                })?;
        let rhs_unit =
            rhs_batch_shape
                .contiguous_strides()
                .map_err(|err| BackendError::InvalidShape {
                    reason: err.to_string(),
                })?;
        let lhs_batch_strides = lhs_unit
            .broadcast_to(&lhs_batch_shape, &batch_shape)
            .map_err(|err| BackendError::InvalidShape {
                reason: err.to_string(),
            })?;
        let rhs_batch_strides = rhs_unit
            .broadcast_to(&rhs_batch_shape, &batch_shape)
            .map_err(|err| BackendError::InvalidShape {
                reason: err.to_string(),
            })?;
        let batch_count = batch_shape
            .numel()
            .map_err(|err| BackendError::InvalidShape {
                reason: err.to_string(),
            })?;
        let mut out_dims = batch_shape.dims().to_vec();
        out_dims.push(m);
        out_dims.push(n);
        let out_shape = Shape::new(out_dims);
        Ok(Self {
            out_shape,
            m,
            k,
            n,
            batch_shape,
            batch_count,
            lhs_batch_strides,
            rhs_batch_strides,
        })
    }

    fn batch_offsets(&self, mut linear_batch: usize) -> (usize, usize) {
        let dims = self.batch_shape.dims();
        let lhs_s = self.lhs_batch_strides.as_slice();
        let rhs_s = self.rhs_batch_strides.as_slice();
        let mut lhs_b = 0usize;
        let mut rhs_b = 0usize;
        for axis in (0..dims.len()).rev() {
            let dim = dims[axis];
            if dim > 0 {
                let coord = linear_batch % dim;
                linear_batch /= dim;
                lhs_b += coord * lhs_s[axis];
                rhs_b += coord * rhs_s[axis];
            }
        }
        (lhs_b, rhs_b)
    }
}

/// CUDA device buffer (real device slice or deterministic host fallback).
enum CudaBuffer {
    Host(Vec<f32>),
    Device(CudaSlice<f32>),
}

#[derive(Debug, Clone)]
struct CudaKernels {
    softmax: CudaFunction,
    rmsnorm: CudaFunction,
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
    wrap_cuda_buffer(device, shape, dtype, CudaBuffer::Host(data), numel)
}

fn wrap_cuda_slice(
    device: Device,
    shape: Shape,
    dtype: DType,
    slice: CudaSlice<f32>,
) -> BackendResult<Tensor> {
    let numel = shape.numel().map_err(|err| BackendError::InvalidShape {
        reason: err.to_string(),
    })?;
    if slice.len() != numel {
        return Err(BackendError::AllocationFailed {
            device,
            bytes: numel.saturating_mul(dtype.size_in_bytes()),
            reason: format!(
                "CUDA device slice length {} does not match tensor numel {numel}",
                slice.len()
            ),
        });
    }
    wrap_cuda_buffer(device, shape, dtype, CudaBuffer::Device(slice), numel)
}

fn wrap_cuda_buffer(
    device: Device,
    shape: Shape,
    dtype: DType,
    buffer: CudaBuffer,
    numel: usize,
) -> BackendResult<Tensor> {
    let storage = OpaqueDeviceStorage::new(device, dtype, numel, buffer);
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
    if tensor.is_contiguous() && tensor.offset() == 0 && data.len() == len {
        return Ok(data.to_vec());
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

/// Materialize tensor values as a flat `Vec<f32>` from CPU or CUDA storage.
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
                    reason: "tensor storage is not a CUDA buffer".into(),
                });
            };
            match buf {
                CudaBuffer::Host(data) => gather_cuda_contiguous(tensor, data),
                CudaBuffer::Device(slice) => {
                    let base = slice.stream().clone_dtoh(slice).map_err(|err| {
                        cuda_driver_error(tensor.device(), "cuda::copy_dtoh", err)
                    })?;
                    gather_cuda_contiguous(tensor, &base)
                }
            }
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

fn cuda_driver_error(
    device: Device,
    op: &'static str,
    err: impl std::fmt::Display,
) -> BackendError {
    BackendError::ExecutionFailed {
        device,
        op,
        reason: err.to_string(),
    }
}

fn cuda_library_candidates(base: &str) -> Vec<String> {
    let prefix = if cfg!(target_os = "windows") {
        ""
    } else {
        "lib"
    };
    let suffix = if cfg!(target_os = "windows") {
        ".dll"
    } else if cfg!(target_os = "macos") {
        ".dylib"
    } else {
        ".so"
    };
    let ptr = if cfg!(target_pointer_width = "64") {
        "64"
    } else {
        "32"
    };
    let mut names = vec![
        format!("{prefix}{base}{suffix}"),
        format!("{prefix}{base}{ptr}{suffix}"),
        format!("{prefix}{base}{ptr}_12{suffix}"),
        format!("{prefix}{base}{ptr}_12_4{suffix}"),
        format!("{prefix}{base}{ptr}_12_4_0{suffix}"),
        format!("{prefix}{base}{ptr}_120_4{suffix}"),
        format!("{prefix}{base}{ptr}_120_0{suffix}"),
        format!("{prefix}{base}{suffix}.13"),
        format!("{prefix}{base}{suffix}.12"),
        format!("{prefix}{base}{suffix}.12.4"),
        format!("{prefix}{base}{suffix}.11"),
        format!("{prefix}{base}{suffix}.10"),
        format!("{prefix}{base}{suffix}.9"),
        format!("{prefix}{base}{suffix}.1"),
    ];
    if cfg!(target_os = "windows") && base == "cuda" {
        names.push("nvcuda.dll".to_owned());
    }
    names
}

fn library_is_loadable(names: &[String]) -> bool {
    names.iter().any(|name| {
        // SAFETY: probing a dynamically loaded shared library only; any loaded handle is
        // dropped immediately and no symbols are resolved from it.
        #[allow(unsafe_code)]
        let loaded = unsafe { libloading::Library::new(name) }.is_ok();
        loaded
    })
}

fn cuda_runtime_available() -> bool {
    ["cuda", "cublas", "nvrtc"].iter().all(|base| {
        let names = cuda_library_candidates(base);
        library_is_loadable(&names)
    })
}

fn compile_cuda_kernels(ctx: &Arc<CudaContext>) -> Result<CudaKernels, String> {
    let ptx = cudarc::nvrtc::compile_ptx(CUDA_KERNEL_SOURCE).map_err(|err| err.to_string())?;
    let module = ctx.load_module(ptx).map_err(|err| err.to_string())?;
    let softmax = module
        .load_function("bitos_softmax_f32")
        .map_err(|err| err.to_string())?;
    let rmsnorm = module
        .load_function("bitos_rmsnorm_f32")
        .map_err(|err| err.to_string())?;
    Ok(CudaKernels { softmax, rmsnorm })
}

fn cuda_dim_i32(device: Device, op: &'static str, value: usize) -> BackendResult<i32> {
    i32::try_from(value).map_err(|_| BackendError::InvalidShape {
        reason: format!("{op} dimension {value} exceeds CUDA i32 limit on {device}"),
    })
}

/// NVIDIA CUDA compute backend (`--features cuda`).
///
/// Uses cuBLAS/NVRTC kernels when a CUDA driver is present; otherwise uses deterministic
/// host-backed device buffers so the backend remains usable on hosts without a GPU.
#[derive(Debug, Clone)]
pub struct CudaBackend {
    index: usize,
    device_name: String,
    ctx: Option<Arc<CudaContext>>,
    stream: Option<Arc<CudaStream>>,
    blas: Option<Arc<CudaBlas>>,
    kernels: Option<CudaKernels>,
}

impl CudaBackend {
    /// Initialize CUDA backend for device index 0.
    pub fn new() -> BackendResult<Self> {
        Self::with_device_index(0)
    }

    /// Initialize CUDA backend bound to an explicit device `index` (`Device::Cuda { index }`).
    pub fn with_device_index(index: usize) -> BackendResult<Self> {
        let mut backend = Self {
            index,
            device_name: format!("CUDA Device {index} (host fallback)"),
            ctx: None,
            stream: None,
            blas: None,
            kernels: None,
        };
        if cuda_runtime_available()
            && let Ok(ctx) = CudaContext::new(index)
        {
            let stream = ctx.default_stream();
            let name = ctx
                .name()
                .unwrap_or_else(|_| format!("CUDA Device {index}"));
            if let Ok(kernels) = compile_cuda_kernels(&ctx)
                && let Ok(blas) = CudaBlas::new(stream.clone())
            {
                backend.device_name = name;
                backend.ctx = Some(ctx);
                backend.stream = Some(stream);
                backend.blas = Some(Arc::new(blas));
                backend.kernels = Some(kernels);
            }
        }
        Ok(backend)
    }

    /// Human-readable device name (non-empty).
    #[must_use]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Whether tensor operations are executed through the deterministic host fallback
    /// (true when no CUDA driver/runtime could be initialized).
    #[must_use]
    pub const fn uses_host_fallback(&self) -> bool {
        self.ctx.is_none()
    }

    fn runtime(&self) -> Option<(&Arc<CudaStream>, &Arc<CudaBlas>, &CudaKernels)> {
        Some((
            self.stream.as_ref()?,
            self.blas.as_ref()?,
            self.kernels.as_ref()?,
        ))
    }

    fn launch_softmax_kernel(
        &self,
        input: &Tensor,
        values: &[f32],
        rows: usize,
        cols: usize,
    ) -> BackendResult<Tensor> {
        let Some((stream, _, kernels)) = self.runtime() else {
            return Err(BackendError::ExecutionFailed {
                device: self.device(),
                op: "cuda::softmax",
                reason: "CUDA runtime not initialized".into(),
            });
        };
        let input_dev = stream
            .clone_htod(values)
            .map_err(|err| cuda_driver_error(self.device(), "cuda::softmax_htod", err))?;
        let mut out_dev = stream
            .alloc_zeros::<f32>(values.len())
            .map_err(|err| cuda_driver_error(self.device(), "cuda::softmax_alloc", err))?;
        let rows_i = cuda_dim_i32(self.device(), "cuda::softmax", rows)?;
        let cols_i = cuda_dim_i32(self.device(), "cuda::softmax", cols)?;
        let cfg = LaunchConfig {
            grid_dim: ((rows as u32).div_ceil(64).max(1), 1, 1),
            block_dim: (64, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = stream.launch_builder(&kernels.softmax);
        launch.arg(&input_dev);
        launch.arg(&mut out_dev);
        launch.arg(&rows_i);
        launch.arg(&cols_i);
        // SAFETY: the loaded NVRTC kernel expects `(const float*, float*, int, int)`;
        // `input_dev`/`out_dev` are valid CUDA slices with matching `rows * cols` elements,
        // and scalar ints are live for the duration of the launch call.
        #[allow(unsafe_code)]
        let launch_result = unsafe { launch.launch(cfg) };
        launch_result
            .map_err(|err| cuda_driver_error(self.device(), "cuda::softmax_launch", err))?;
        wrap_cuda_slice(self.device(), input.shape().clone(), DType::F32, out_dev)
    }

    fn launch_rmsnorm_kernel(
        &self,
        input: &Tensor,
        weight: &Tensor,
        eps: f32,
        rows: usize,
        cols: usize,
    ) -> BackendResult<Tensor> {
        let Some((stream, _, kernels)) = self.runtime() else {
            return Err(BackendError::ExecutionFailed {
                device: self.device(),
                op: "cuda::rmsnorm",
                reason: "CUDA runtime not initialized".into(),
            });
        };
        let in_values = materialize_f32(input)?;
        let w_values = materialize_f32(weight)?;
        let input_dev = stream
            .clone_htod(&in_values)
            .map_err(|err| cuda_driver_error(self.device(), "cuda::rmsnorm_htod", err))?;
        let weight_dev = stream
            .clone_htod(&w_values)
            .map_err(|err| cuda_driver_error(self.device(), "cuda::rmsnorm_htod", err))?;
        let mut out_dev = stream
            .alloc_zeros::<f32>(in_values.len())
            .map_err(|err| cuda_driver_error(self.device(), "cuda::rmsnorm_alloc", err))?;
        let rows_i = cuda_dim_i32(self.device(), "cuda::rmsnorm", rows)?;
        let cols_i = cuda_dim_i32(self.device(), "cuda::rmsnorm", cols)?;
        let cfg = LaunchConfig {
            grid_dim: ((rows as u32).div_ceil(64).max(1), 1, 1),
            block_dim: (64, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = stream.launch_builder(&kernels.rmsnorm);
        launch.arg(&input_dev);
        launch.arg(&weight_dev);
        launch.arg(&mut out_dev);
        launch.arg(&rows_i);
        launch.arg(&cols_i);
        launch.arg(&eps);
        // SAFETY: the loaded NVRTC kernel expects
        // `(const float*, const float*, float*, int, int, float)`; slices cover the
        // row-major `rows * cols` input/output and `cols` weight elements.
        #[allow(unsafe_code)]
        let launch_result = unsafe { launch.launch(cfg) };
        launch_result
            .map_err(|err| cuda_driver_error(self.device(), "cuda::rmsnorm_launch", err))?;
        wrap_cuda_slice(self.device(), input.shape().clone(), DType::F32, out_dev)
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
        if !self.uses_host_fallback() && rows > 0 {
            return self.launch_softmax_kernel(input, &materialize_f32(input)?, rows, cols);
        }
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
        if !weight.device().is_cpu() && weight.device() != self.device() {
            return Err(BackendError::DeviceMismatch {
                expected: self.device(),
                actual: weight.device(),
            });
        }
        let rows = input.numel() / cols;
        if !self.uses_host_fallback() && rows > 0 {
            return self.launch_rmsnorm_kernel(input, weight, eps, rows, cols);
        }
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

    fn matmul_cublas(&self, lhs: &Tensor, rhs: &Tensor) -> BackendResult<Tensor> {
        let plan = CudaMatMulPlan::build(lhs, rhs)?;
        let Some((stream, blas, _)) = self.runtime() else {
            return Err(BackendError::ExecutionFailed {
                device: self.device(),
                op: "cuda::matmul",
                reason: "CUDA runtime not initialized".into(),
            });
        };
        let l_values = materialize_f32(lhs)?;
        let r_values = materialize_f32(rhs)?;
        let lhs_dev = stream
            .clone_htod(&l_values)
            .map_err(|err| cuda_driver_error(self.device(), "cuda::matmul_htod", err))?;
        let rhs_dev = stream
            .clone_htod(&r_values)
            .map_err(|err| cuda_driver_error(self.device(), "cuda::matmul_htod", err))?;
        let out_numel = plan
            .out_shape
            .numel()
            .map_err(|err| BackendError::InvalidShape {
                reason: err.to_string(),
            })?;
        let mut out_dev = stream
            .alloc_zeros::<f32>(out_numel)
            .map_err(|err| cuda_driver_error(self.device(), "cuda::matmul_alloc", err))?;
        if plan.m == 0 || plan.n == 0 || plan.k == 0 {
            return wrap_cuda_slice(self.device(), plan.out_shape, DType::F32, out_dev);
        }
        let m_i = cuda_dim_i32(self.device(), "cuda::matmul", plan.m)?;
        let k_i = cuda_dim_i32(self.device(), "cuda::matmul", plan.k)?;
        let n_i = cuda_dim_i32(self.device(), "cuda::matmul", plan.n)?;
        let lhs_mat = plan
            .m
            .checked_mul(plan.k)
            .ok_or_else(|| BackendError::InvalidShape {
                reason: "cuda::matmul lhs matrix size overflow".into(),
            })?;
        let rhs_mat = plan
            .k
            .checked_mul(plan.n)
            .ok_or_else(|| BackendError::InvalidShape {
                reason: "cuda::matmul rhs matrix size overflow".into(),
            })?;
        let out_mat = plan
            .m
            .checked_mul(plan.n)
            .ok_or_else(|| BackendError::InvalidShape {
                reason: "cuda::matmul out matrix size overflow".into(),
            })?;

        for batch in 0..plan.batch_count {
            let (lb, rb) = plan.batch_offsets(batch);
            let lhs_start = lb
                .checked_mul(lhs_mat)
                .ok_or_else(|| BackendError::InvalidShape {
                    reason: "cuda::matmul lhs batch offset overflow".into(),
                })?;
            let rhs_start = rb
                .checked_mul(rhs_mat)
                .ok_or_else(|| BackendError::InvalidShape {
                    reason: "cuda::matmul rhs batch offset overflow".into(),
                })?;
            let out_start =
                batch
                    .checked_mul(out_mat)
                    .ok_or_else(|| BackendError::InvalidShape {
                        reason: "cuda::matmul out batch offset overflow".into(),
                    })?;
            let a_view = lhs_dev
                .try_slice(lhs_start..lhs_start + lhs_mat)
                .ok_or_else(|| BackendError::InvalidShape {
                    reason: "cuda::matmul lhs batch slice out of bounds".into(),
                })?;
            let b_view = rhs_dev
                .try_slice(rhs_start..rhs_start + rhs_mat)
                .ok_or_else(|| BackendError::InvalidShape {
                    reason: "cuda::matmul rhs batch slice out of bounds".into(),
                })?;
            let mut c_view = out_dev
                .try_slice_mut(out_start..out_start + out_mat)
                .ok_or_else(|| BackendError::InvalidShape {
                    reason: "cuda::matmul out batch slice out of bounds".into(),
                })?;
            // Row-major A[m,k] @ B[k,n] == column-major (B^T[n,k]) @ (A^T[k,m]) = C^T[n,m].
            let cfg = GemmConfig {
                transa: cublasOperation_t::CUBLAS_OP_N,
                transb: cublasOperation_t::CUBLAS_OP_N,
                m: n_i,
                n: m_i,
                k: k_i,
                alpha: 1.0f32,
                lda: n_i,
                ldb: k_i,
                beta: 0.0f32,
                ldc: n_i,
            };
            // SAFETY: operands are contiguous F32 slices with dimensions matching the
            // row-major-to-column-major mapping above; both device views belong to the same
            // CUDA stream, and scalar alpha/beta are valid stack values for the call.
            #[allow(unsafe_code)]
            let gemm_result = unsafe { blas.gemm(cfg, &b_view, &a_view, &mut c_view) };
            gemm_result
                .map_err(|err| cuda_driver_error(self.device(), "cuda::matmul_cublas", err))?;
        }

        wrap_cuda_slice(self.device(), plan.out_shape, DType::F32, out_dev)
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
        let bytes =
            numel
                .checked_mul(dtype.size_in_bytes())
                .ok_or_else(|| BackendError::InvalidShape {
                    reason: "CUDA allocation byte size overflow".into(),
                })?;
        if dtype != DType::F32 {
            return Err(BackendError::UnsupportedDType { device, dtype });
        }
        if let Some(stream) = &self.stream {
            let slice =
                stream
                    .alloc_zeros::<f32>(numel)
                    .map_err(|err| BackendError::AllocationFailed {
                        device,
                        bytes,
                        reason: err.to_string(),
                    })?;
            return wrap_cuda_slice(device, shape.clone(), dtype, slice);
        }
        wrap_cuda_tensor(device, shape.clone(), dtype, vec![0.0f32; numel])
    }

    fn matmul(&self, lhs: &Tensor, rhs: &Tensor) -> BackendResult<Tensor> {
        if !self.uses_host_fallback() {
            return self.matmul_cublas(lhs, rhs);
        }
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
        if let (Some(stream), Some(_)) = (&self.stream, &self.ctx) {
            if target == self.device() {
                if is_foreign_device_tensor(tensor) {
                    return Err(BackendError::TransferFailed {
                        from: tensor.device(),
                        to: target,
                        reason: "tensor resides on an unsupported accelerator device".into(),
                    });
                }
                let data = materialize_f32(tensor)?;
                let slice = stream
                    .clone_htod(&data)
                    .map_err(|err| cuda_driver_error(self.device(), "cuda::copy_htod", err))?;
                return wrap_cuda_slice(self.device(), tensor.shape().clone(), DType::F32, slice);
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
                return Tensor::from_storage(
                    tensor.shape().clone(),
                    TensorStorage::from_f32_vec(data),
                )
                .map_err(|err| BackendError::TransferFailed {
                    from: tensor.device(),
                    to: Device::Cpu,
                    reason: err.to_string(),
                });
            }
            return Err(BackendError::UnsupportedDevice(target));
        }
        if target == (Device::Cuda { index: self.index }) {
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
        if let Some(stream) = &self.stream {
            stream
                .synchronize()
                .map_err(|err| cuda_driver_error(self.device(), "cuda::synchronize", err))?;
        }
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
