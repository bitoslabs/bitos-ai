//! Cross-platform WebGPU compute backend (`--features wgpu`, works over Metal/Vulkan/DX12).
//!
//! Executes WGSL compute shaders for `matmul_f32`, numerically stable `softmax_f32`, and
//! row-wise `rmsnorm_f32`. Device buffers are owned `wgpu::Buffer` handles wrapped in
//! `Arc` and stored inside [`bitos_ai_core::OpaqueDeviceStorage`] so `bitos-ai-core`
//! remains free of GPU crate dependencies.
//!
//! When no wgpu adapter/device is available, [`WgpuBackend::new`] returns
//! `BackendError::UnsupportedDevice(Device::Wgpu { index: 0 })`.

use std::borrow::Cow;
use std::fmt;
use std::sync::Arc;

use bitos_ai_core::{
    Backend, BackendError, BackendResult, DType, Device, OpaqueDeviceStorage, Shape, Tensor,
    TensorStorage,
};

/// Number of invocations per compute workgroup in the WGSL kernels.
const WORKGROUP_SIZE: u32 = 64;

/// WGSL compute kernels for the supported wgpu operations.
///
/// Each kernel uses its own binding indices (0..=10) because all entry points live in a
/// single shader module and WebGPU requires resource bindings to be unique per module.
///  - `matmul_f32`:   0 = lhs (ro), 1 = rhs (ro), 2 = out (rw), 3 = MatMulParams (uniform)
///  - `softmax_f32`:  4 = input (ro), 5 = out (rw), 6 = RowParams (uniform)
///  - `rmsnorm_f32`:  7 = input (ro), 8 = weight (ro), 9 = out (rw), 10 = RowParams (uniform)
const SHADER: &str = r"
struct MatMulParams {
    batch: u32,
    m: u32,
    k: u32,
    n: u32,
};

struct RowParams {
    rows: u32,
    cols: u32,
    eps: f32,
    pad: u32,
};

@group(0) @binding(0) var<storage, read> mm_lhs: array<f32>;
@group(0) @binding(1) var<storage, read> mm_rhs: array<f32>;
@group(0) @binding(2) var<storage, read_write> mm_out: array<f32>;
@group(0) @binding(3) var<uniform> mm_params: MatMulParams;

@group(0) @binding(4) var<storage, read> sm_input: array<f32>;
@group(0) @binding(5) var<storage, read_write> sm_out: array<f32>;
@group(0) @binding(6) var<uniform> sm_params: RowParams;

@group(0) @binding(7) var<storage, read> rn_input: array<f32>;
@group(0) @binding(8) var<storage, read> rn_weight: array<f32>;
@group(0) @binding(9) var<storage, read_write> rn_out: array<f32>;
@group(0) @binding(10) var<uniform> rn_params: RowParams;

@compute @workgroup_size(64)
fn matmul_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = mm_params.batch * mm_params.m * mm_params.n;
    if (idx >= total) {
        return;
    }

    let m = mm_params.m;
    let k = mm_params.k;
    let n = mm_params.n;
    let col = idx % n;
    let row = (idx / n) % m;
    let batch_idx = idx / (n * m);
    let lhs_base = (batch_idx * m + row) * k;
    let rhs_base = batch_idx * k;

    var acc = 0.0;
    for (var kk: u32 = 0u; kk < k; kk = kk + 1u) {
        acc = acc + mm_lhs[lhs_base + kk] * mm_rhs[(rhs_base + kk) * n + col];
    }
    mm_out[idx] = acc;
}

@compute @workgroup_size(64)
fn softmax_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= sm_params.rows) {
        return;
    }

    let cols = sm_params.cols;
    let base = row * cols;

    var max_val = sm_input[base];
    for (var c: u32 = 1u; c < cols; c = c + 1u) {
        max_val = max(max_val, sm_input[base + c]);
    }

    var sum = 0.0;
    for (var c: u32 = 0u; c < cols; c = c + 1u) {
        sum = sum + exp(sm_input[base + c] - max_val);
    }

    let inv_sum = 1.0 / sum;
    for (var c: u32 = 0u; c < cols; c = c + 1u) {
        sm_out[base + c] = exp(sm_input[base + c] - max_val) * inv_sum;
    }
}

@compute @workgroup_size(64)
fn rmsnorm_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= rn_params.rows) {
        return;
    }

    let cols = rn_params.cols;
    let base = row * cols;

    var sum_sq = 0.0;
    for (var c: u32 = 0u; c < cols; c = c + 1u) {
        let v = rn_input[base + c];
        sum_sq = sum_sq + v * v;
    }

    let mean_sq = sum_sq / f32(cols);
    let inv_rms = inverseSqrt(mean_sq + rn_params.eps);
    for (var c: u32 = 0u; c < cols; c = c + 1u) {
        rn_out[base + c] = rn_input[base + c] * inv_rms * rn_weight[c];
    }
}
";

/// Uniform parameters for the batched matmul kernel (16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct MatMulParams {
    batch: u32,
    m: u32,
    k: u32,
    n: u32,
}

/// Uniform parameters for the row-wise softmax / rmsnorm kernels (16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct RowParams {
    rows: u32,
    cols: u32,
    eps: f32,
    pad: u32,
}

/// GPU buffer handle stored inside [`OpaqueDeviceStorage`].
#[derive(Debug, Clone)]
struct WgpuBuffer {
    buffer: Arc<wgpu::Buffer>,
    bytes: u64,
    device: Device,
}

/// Owned wgpu instance/device state plus compiled compute pipelines.
struct WgpuContext {
    /// Kept alive so the underlying WebGPU instance outlives all device resources.
    _instance: wgpu::Instance,
    device: wgpu::Device,
    queue: wgpu::Queue,
    device_name: String,
    matmul_layout: wgpu::BindGroupLayout,
    matmul_pipeline: wgpu::ComputePipeline,
    softmax_layout: wgpu::BindGroupLayout,
    softmax_pipeline: wgpu::ComputePipeline,
    rmsnorm_layout: wgpu::BindGroupLayout,
    rmsnorm_pipeline: wgpu::ComputePipeline,
}

fn storage_binding(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_binding(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

impl WgpuContext {
    fn new(index: usize) -> BackendResult<Self> {
        let device_id = Device::Wgpu { index };
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());

        let adapters = instance.enumerate_adapters(wgpu::Backends::all());
        let adapter = if let Some(adapter) = adapters.into_iter().nth(index) {
            adapter
        } else {
            let options = wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            };
            let high_perf = pollster::block_on(instance.request_adapter(&options));
            if let Some(adapter) = high_perf {
                adapter
            } else {
                let fallback_options = wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::LowPower,
                    compatible_surface: None,
                    force_fallback_adapter: true,
                };
                pollster::block_on(instance.request_adapter(&fallback_options))
                    .ok_or(BackendError::UnsupportedDevice(device_id))?
            }
        };

        let info = adapter.get_info();
        let device_name = if info.name.trim().is_empty() {
            "wgpu device".to_owned()
        } else {
            info.name
        };

        let device_descriptor = wgpu::DeviceDescriptor {
            label: Some("bitos-wgpu"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::default(),
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&device_descriptor, None))
            .map_err(|err| BackendError::ExecutionFailed {
                device: device_id,
                op: "wgpu::request_device",
                reason: err.to_string(),
            })?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bitos-wgpu-shaders"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });

        let matmul_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bitos-wgpu-matmul-layout"),
            entries: &[
                storage_binding(0, true),
                storage_binding(1, true),
                storage_binding(2, false),
                uniform_binding(3),
            ],
        });
        let matmul_pipeline =
            create_compute_pipeline(&device, &shader, &matmul_layout, "matmul_f32", "matmul");

        let softmax_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bitos-wgpu-softmax-layout"),
            entries: &[
                storage_binding(4, true),
                storage_binding(5, false),
                uniform_binding(6),
            ],
        });
        let softmax_pipeline =
            create_compute_pipeline(&device, &shader, &softmax_layout, "softmax_f32", "softmax");

        let rmsnorm_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bitos-wgpu-rmsnorm-layout"),
            entries: &[
                storage_binding(7, true),
                storage_binding(8, true),
                storage_binding(9, false),
                uniform_binding(10),
            ],
        });
        let rmsnorm_pipeline =
            create_compute_pipeline(&device, &shader, &rmsnorm_layout, "rmsnorm_f32", "rmsnorm");

        Ok(Self {
            _instance: instance,
            device,
            queue,
            device_name,
            matmul_layout,
            matmul_pipeline,
            softmax_layout,
            softmax_pipeline,
            rmsnorm_layout,
            rmsnorm_pipeline,
        })
    }

    fn create_uniform_buffer<T: bytemuck::Pod>(&self, value: &T, label: &str) -> wgpu::Buffer {
        let size = std::mem::size_of::<T>() as u64;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&buffer, 0, bytemuck::bytes_of(value));
        buffer
    }

    fn dispatch_matmul(
        &self,
        lhs: &wgpu::Buffer,
        rhs: &wgpu::Buffer,
        out: &wgpu::Buffer,
        params: MatMulParams,
        groups: u32,
    ) {
        let params_buf = self.create_uniform_buffer(&params, "bitos-wgpu-matmul-params");
        let entries = [
            wgpu::BindGroupEntry {
                binding: 0,
                resource: lhs.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: rhs.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: out.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: params_buf.as_entire_binding(),
            },
        ];
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bitos-wgpu-matmul-bind-group"),
            layout: &self.matmul_layout,
            entries: &entries,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bitos-wgpu-matmul-encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("bitos-wgpu-matmul-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.matmul_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        self.queue.submit(Some(encoder.finish()));
    }

    fn dispatch_softmax(
        &self,
        input: &wgpu::Buffer,
        out: &wgpu::Buffer,
        params: RowParams,
        groups: u32,
    ) {
        let params_buf = self.create_uniform_buffer(&params, "bitos-wgpu-softmax-params");
        let entries = [
            wgpu::BindGroupEntry {
                binding: 4,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: out.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: params_buf.as_entire_binding(),
            },
        ];
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bitos-wgpu-softmax-bind-group"),
            layout: &self.softmax_layout,
            entries: &entries,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bitos-wgpu-softmax-encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("bitos-wgpu-softmax-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.softmax_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        self.queue.submit(Some(encoder.finish()));
    }

    fn dispatch_rmsnorm(
        &self,
        input: &wgpu::Buffer,
        weight: &wgpu::Buffer,
        out: &wgpu::Buffer,
        params: RowParams,
        groups: u32,
    ) {
        let params_buf = self.create_uniform_buffer(&params, "bitos-wgpu-rmsnorm-params");
        let entries = [
            wgpu::BindGroupEntry {
                binding: 7,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: weight.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: out.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 10,
                resource: params_buf.as_entire_binding(),
            },
        ];
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bitos-wgpu-rmsnorm-bind-group"),
            layout: &self.rmsnorm_layout,
            entries: &entries,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bitos-wgpu-rmsnorm-encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("bitos-wgpu-rmsnorm-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.rmsnorm_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        self.queue.submit(Some(encoder.finish()));
    }
}

fn create_compute_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    bind_group_layout: &wgpu::BindGroupLayout,
    entry_point: &'static str,
    label: &'static str,
) -> wgpu::ComputePipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[bind_group_layout],
        push_constant_ranges: &[],
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: shader,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

/// Round a byte count up to the WebGPU buffer alignment, using a non-zero minimum size.
fn aligned_buffer_bytes(bytes: usize) -> BackendResult<u64> {
    let size = u64::try_from(bytes).map_err(|_| BackendError::InvalidShape {
        reason: "wgpu buffer size overflow".into(),
    })?;
    let alignment = wgpu::COPY_BUFFER_ALIGNMENT;
    Ok(size.max(alignment).div_ceil(alignment) * alignment)
}

/// Convert a tensor dimension/element count into `u32` for WGSL kernels.
fn to_u32(value: usize, what: &str) -> BackendResult<u32> {
    u32::try_from(value).map_err(|_| BackendError::InvalidShape {
        reason: format!("wgpu {what} {value} exceeds u32::MAX"),
    })
}

/// Compute the number of workgroups needed to cover `total` invocations.
fn workgroup_count(total: usize) -> BackendResult<u32> {
    let total_u32 = to_u32(total, "element count")?;
    Ok(total_u32.div_ceil(WORKGROUP_SIZE))
}

/// Cross-platform WebGPU compute backend (`--features wgpu`) running WGSL compute shaders.
#[derive(Clone)]
pub struct WgpuBackend {
    ctx: Arc<WgpuContext>,
    index: usize,
    device_name: String,
}

impl fmt::Debug for WgpuBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WgpuBackend")
            .field("index", &self.index)
            .field("device", &self.device())
            .field("device_name", &self.device_name)
            .finish_non_exhaustive()
    }
}

impl WgpuBackend {
    /// Initialize a wgpu adapter/device (prefers high-performance GPU, then any available adapter).
    ///
    /// Returns `Err(BackendError::UnsupportedDevice(Device::Wgpu { index: 0 }))` when no
    /// adapter/device is available.
    pub fn new() -> BackendResult<Self> {
        Self::with_adapter_index(0)
    }

    /// Initialize targeting a specific enumerated adapter index (falls back to the default
    /// adapter when adapter enumeration is empty).
    pub fn with_adapter_index(index: usize) -> BackendResult<Self> {
        let ctx = WgpuContext::new(index)?;
        let device_name = ctx.device_name.clone();
        Ok(Self {
            ctx: Arc::new(ctx),
            index,
            device_name,
        })
    }

    /// Human-readable adapter/GPU name.
    #[must_use]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Numerically stable last-axis Softmax executed by a WGSL compute shader.
    pub fn softmax(&self, input: &Tensor) -> BackendResult<Tensor> {
        self.require_f32(input)?;
        let dims = input.dims();
        if dims.is_empty() {
            return Err(BackendError::InvalidShape {
                reason: "wgpu::softmax requires rank >= 1".into(),
            });
        }
        let cols = *dims.last().unwrap_or(&1);
        if cols == 0 {
            return Err(BackendError::InvalidShape {
                reason: "wgpu::softmax requires a non-zero last dimension".into(),
            });
        }
        let numel = input.numel();
        if numel == 0 {
            return Err(BackendError::InvalidShape {
                reason: "wgpu::softmax requires a non-empty tensor".into(),
            });
        }
        let rows = numel / cols;
        let rows_u32 = to_u32(rows, "softmax row count")?;
        let cols_u32 = to_u32(cols, "softmax column count")?;
        let groups = workgroup_count(rows)?;

        let (in_buf, was_device) = self.ensure_wgpu_buffer(input)?;
        let out_bytes = numel
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| BackendError::InvalidShape {
                reason: "wgpu::softmax output byte size overflow".into(),
            })?;
        let out_buf = self.create_storage_buffer(out_bytes, "bitos-wgpu-softmax-out")?;
        let params = RowParams {
            rows: rows_u32,
            cols: cols_u32,
            eps: 0.0,
            pad: 0,
        };
        self.ctx.dispatch_softmax(
            in_buf.buffer.as_ref(),
            out_buf.buffer.as_ref(),
            params,
            groups,
        );

        if was_device {
            self.wrap_wgpu_tensor(input.shape().clone(), DType::F32, out_buf)
        } else {
            let data = self.read_buffer_f32(&out_buf, numel)?;
            Tensor::from_storage(input.shape().clone(), TensorStorage::from_f32_vec(data)).map_err(
                |err| BackendError::ExecutionFailed {
                    device: self.device(),
                    op: "wgpu::softmax_f32",
                    reason: err.to_string(),
                },
            )
        }
    }

    /// Row-wise RMSNorm (`x * rsqrt(mean(x^2) + eps) * weight`) executed by a WGSL compute shader.
    pub fn rmsnorm(&self, input: &Tensor, weight: &Tensor, eps: f32) -> BackendResult<Tensor> {
        self.require_f32(input)?;
        self.require_f32(weight)?;
        let dims = input.dims();
        if dims.is_empty() {
            return Err(BackendError::InvalidShape {
                reason: "wgpu::rmsnorm requires rank >= 1".into(),
            });
        }
        let cols = *dims.last().unwrap_or(&1);
        if cols == 0 {
            return Err(BackendError::InvalidShape {
                reason: "wgpu::rmsnorm requires a non-zero last dimension".into(),
            });
        }
        if weight.numel() != cols {
            return Err(BackendError::InvalidShape {
                reason: format!(
                    "wgpu::rmsnorm weight len {} != last dim {cols}",
                    weight.numel()
                ),
            });
        }
        let numel = input.numel();
        if numel == 0 {
            return Err(BackendError::InvalidShape {
                reason: "wgpu::rmsnorm requires a non-empty tensor".into(),
            });
        }
        let rows = numel / cols;
        let rows_u32 = to_u32(rows, "rmsnorm row count")?;
        let cols_u32 = to_u32(cols, "rmsnorm column count")?;
        let groups = workgroup_count(rows)?;

        let (in_buf, was_device) = self.ensure_wgpu_buffer(input)?;
        let (w_buf, _) = self.ensure_wgpu_buffer(weight)?;
        let out_bytes = numel
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| BackendError::InvalidShape {
                reason: "wgpu::rmsnorm output byte size overflow".into(),
            })?;
        let out_buf = self.create_storage_buffer(out_bytes, "bitos-wgpu-rmsnorm-out")?;
        let params = RowParams {
            rows: rows_u32,
            cols: cols_u32,
            eps,
            pad: 0,
        };
        self.ctx.dispatch_rmsnorm(
            in_buf.buffer.as_ref(),
            w_buf.buffer.as_ref(),
            out_buf.buffer.as_ref(),
            params,
            groups,
        );

        if was_device {
            self.wrap_wgpu_tensor(input.shape().clone(), DType::F32, out_buf)
        } else {
            let data = self.read_buffer_f32(&out_buf, numel)?;
            Tensor::from_storage(input.shape().clone(), TensorStorage::from_f32_vec(data)).map_err(
                |err| BackendError::ExecutionFailed {
                    device: self.device(),
                    op: "wgpu::rmsnorm_f32",
                    reason: err.to_string(),
                },
            )
        }
    }

    fn require_f32(&self, tensor: &Tensor) -> BackendResult<()> {
        if tensor.dtype() != DType::F32 {
            return Err(BackendError::UnsupportedDType {
                device: self.device(),
                dtype: tensor.dtype(),
            });
        }
        Ok(())
    }

    fn create_storage_buffer(&self, bytes: usize, label: &str) -> BackendResult<WgpuBuffer> {
        let aligned = aligned_buffer_bytes(bytes)?;
        let buffer = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: aligned,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(WgpuBuffer {
            buffer: Arc::new(buffer),
            bytes: aligned,
            device: self.device(),
        })
    }

    fn upload_f32(&self, values: &[f32]) -> BackendResult<WgpuBuffer> {
        let bytes = values
            .len()
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| BackendError::InvalidShape {
                reason: "wgpu upload byte size overflow".into(),
            })?;
        let buf = self.create_storage_buffer(bytes, "bitos-wgpu-upload")?;
        if !values.is_empty() {
            self.ctx
                .queue
                .write_buffer(buf.buffer.as_ref(), 0, bytemuck::cast_slice(values));
        }
        Ok(buf)
    }

    fn ensure_wgpu_buffer<'a>(
        &self,
        tensor: &'a Tensor,
    ) -> BackendResult<(Cow<'a, WgpuBuffer>, bool)> {
        if let TensorStorage::Device(dev) = tensor.storage()
            && let Some(buf) = dev.downcast_ref::<WgpuBuffer>()
        {
            if buf.device != self.device() {
                return Err(BackendError::TransferFailed {
                    from: tensor.device(),
                    to: self.device(),
                    reason: format!("wgpu buffer belongs to {}", buf.device),
                });
            }
            if tensor.dtype() != DType::F32 {
                return Err(BackendError::UnsupportedDType {
                    device: tensor.device(),
                    dtype: tensor.dtype(),
                });
            }
            if tensor.offset() != 0 || !tensor.is_contiguous() {
                return Err(BackendError::InvalidShape {
                    reason: "wgpu kernels require a contiguous F32 tensor with zero offset".into(),
                });
            }
            let needed = tensor
                .numel()
                .checked_mul(std::mem::size_of::<f32>())
                .ok_or_else(|| BackendError::InvalidShape {
                    reason: "wgpu tensor byte size overflow".into(),
                })?;
            let needed_u64 = u64::try_from(needed).map_err(|_| BackendError::InvalidShape {
                reason: "wgpu tensor byte size exceeds u64".into(),
            })?;
            if buf.bytes < needed_u64 {
                return Err(BackendError::TransferFailed {
                    from: tensor.device(),
                    to: self.device(),
                    reason: format!(
                        "wgpu buffer too small: need {needed_u64} bytes, have {}",
                        buf.bytes
                    ),
                });
            }
            return Ok((Cow::Borrowed(buf), true));
        }
        let values = tensor
            .to_vec_f32()
            .map_err(|err| BackendError::TransferFailed {
                from: tensor.device(),
                to: self.device(),
                reason: err.to_string(),
            })?;
        let buf = self.upload_f32(&values)?;
        Ok((Cow::Owned(buf), false))
    }

    fn read_buffer_f32(&self, source: &WgpuBuffer, len: usize) -> BackendResult<Vec<f32>> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let needed = len.checked_mul(std::mem::size_of::<f32>()).ok_or_else(|| {
            BackendError::TransferFailed {
                from: source.device,
                to: Device::Cpu,
                reason: "readback byte size overflow".into(),
            }
        })?;
        let copy_bytes = u64::try_from(needed).map_err(|_| BackendError::TransferFailed {
            from: source.device,
            to: Device::Cpu,
            reason: "readback byte size exceeds u64".into(),
        })?;
        if copy_bytes > source.bytes || copy_bytes > source.buffer.size() {
            return Err(BackendError::TransferFailed {
                from: source.device,
                to: Device::Cpu,
                reason: format!(
                    "buffer too small: need {copy_bytes} bytes, have {}",
                    source.bytes
                ),
            });
        }

        let staging = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bitos-wgpu-readback"),
            size: copy_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bitos-wgpu-readback-encoder"),
            });
        encoder.copy_buffer_to_buffer(source.buffer.as_ref(), 0, &staging, 0, copy_bytes);
        self.ctx.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(0..copy_bytes);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        let _ = self.ctx.device.poll(wgpu::Maintain::Wait);
        match receiver.recv() {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                return Err(BackendError::TransferFailed {
                    from: source.device,
                    to: Device::Cpu,
                    reason: format!("buffer mapping failed: {err}"),
                });
            }
            Err(err) => {
                return Err(BackendError::TransferFailed {
                    from: source.device,
                    to: Device::Cpu,
                    reason: format!("buffer mapping callback dropped: {err}"),
                });
            }
        }

        let data = {
            let mapped = slice.get_mapped_range();
            let bytes: &[u8] = &mapped;
            bytemuck::cast_slice::<u8, f32>(&bytes[..needed]).to_vec()
        };
        staging.unmap();
        Ok(data)
    }

    fn wrap_wgpu_tensor(
        &self,
        shape: Shape,
        dtype: DType,
        buf: WgpuBuffer,
    ) -> BackendResult<Tensor> {
        let len = shape.numel().map_err(|err| BackendError::InvalidShape {
            reason: err.to_string(),
        })?;
        let storage = OpaqueDeviceStorage::new(self.device(), dtype, len, buf);
        Tensor::from_storage(shape, TensorStorage::Device(storage)).map_err(|err| {
            BackendError::AllocationFailed {
                device: self.device(),
                bytes: len.saturating_mul(dtype.size_in_bytes()),
                reason: err.to_string(),
            }
        })
    }
}

impl Backend for WgpuBackend {
    fn name(&self) -> &'static str {
        "wgpu"
    }

    fn device(&self) -> Device {
        Device::Wgpu { index: self.index }
    }

    fn allocate(&self, shape: &Shape, dtype: DType) -> BackendResult<Tensor> {
        let numel = shape.numel().map_err(|err| BackendError::InvalidShape {
            reason: err.to_string(),
        })?;
        let bytes =
            numel
                .checked_mul(dtype.size_in_bytes())
                .ok_or_else(|| BackendError::InvalidShape {
                    reason: "wgpu allocation byte size overflow".into(),
                })?;
        let buf = self.create_storage_buffer(bytes, "bitos-wgpu-buffer")?;
        self.wrap_wgpu_tensor(shape.clone(), dtype, buf)
    }

    fn matmul(&self, lhs: &Tensor, rhs: &Tensor) -> BackendResult<Tensor> {
        let l_dims = lhs.dims();
        let r_dims = rhs.dims();
        if l_dims.len() < 2 || r_dims.len() < 2 || l_dims.len() != r_dims.len() {
            return Err(BackendError::InvalidShape {
                reason: format!(
                    "wgpu::matmul requires matching ranks >= 2, got {l_dims:?} and {r_dims:?}"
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
                reason: format!("wgpu::matmul inner dim mismatch: {k} != {r_k}"),
            });
        }
        let batch_dims = &l_dims[..rank - 2];
        if batch_dims != &r_dims[..rank - 2] {
            return Err(BackendError::InvalidShape {
                reason: format!(
                    "wgpu::matmul batch dim mismatch: {batch_dims:?} vs {:?}",
                    &r_dims[..rank - 2]
                ),
            });
        }
        self.require_f32(lhs)?;
        self.require_f32(rhs)?;

        let batch: usize = batch_dims
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| BackendError::InvalidShape {
                reason: "wgpu::matmul batch size overflow".into(),
            })?
            .max(1);
        let total = batch
            .checked_mul(m)
            .and_then(|v| v.checked_mul(n))
            .ok_or_else(|| BackendError::InvalidShape {
                reason: "wgpu::matmul output element count overflow".into(),
            })?;
        if total == 0 {
            return Err(BackendError::InvalidShape {
                reason: "wgpu::matmul requires non-empty matrices".into(),
            });
        }
        let batch_u32 = to_u32(batch, "matmul batch count")?;
        let m_u32 = to_u32(m, "matmul m dimension")?;
        let k_u32 = to_u32(k, "matmul k dimension")?;
        let n_u32 = to_u32(n, "matmul n dimension")?;
        let groups = workgroup_count(total)?;

        let mut out_dims = batch_dims.to_vec();
        out_dims.push(m);
        out_dims.push(n);
        let out_shape = Shape::new(out_dims);

        let (l_buf, l_device) = self.ensure_wgpu_buffer(lhs)?;
        let (r_buf, r_device) = self.ensure_wgpu_buffer(rhs)?;
        let out_bytes = total
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| BackendError::InvalidShape {
                reason: "wgpu::matmul output byte size overflow".into(),
            })?;
        let out_buf = self.create_storage_buffer(out_bytes, "bitos-wgpu-matmul-out")?;
        let params = MatMulParams {
            batch: batch_u32,
            m: m_u32,
            k: k_u32,
            n: n_u32,
        };
        self.ctx.dispatch_matmul(
            l_buf.buffer.as_ref(),
            r_buf.buffer.as_ref(),
            out_buf.buffer.as_ref(),
            params,
            groups,
        );

        if l_device && r_device {
            self.wrap_wgpu_tensor(out_shape, DType::F32, out_buf)
        } else {
            let data = self.read_buffer_f32(&out_buf, total)?;
            Tensor::from_storage(out_shape, TensorStorage::from_f32_vec(data)).map_err(|err| {
                BackendError::ExecutionFailed {
                    device: self.device(),
                    op: "wgpu::matmul_f32",
                    reason: err.to_string(),
                }
            })
        }
    }

    #[allow(clippy::too_many_lines)]
    fn copy_to_device(&self, tensor: &Tensor, target: Device) -> BackendResult<Tensor> {
        if target == self.device() {
            if let TensorStorage::Device(dev) = tensor.storage()
                && let Some(buf) = dev.downcast_ref::<WgpuBuffer>()
            {
                if buf.device != self.device() {
                    return Err(BackendError::TransferFailed {
                        from: tensor.device(),
                        to: target,
                        reason: format!("wgpu buffer belongs to {}", buf.device),
                    });
                }
                if tensor.dtype() != DType::F32 {
                    return Err(BackendError::UnsupportedDType {
                        device: self.device(),
                        dtype: tensor.dtype(),
                    });
                }
                if tensor.offset() != 0 || !tensor.is_contiguous() {
                    return Err(BackendError::InvalidShape {
                        reason: "wgpu copy requires a contiguous F32 tensor with zero offset"
                            .into(),
                    });
                }
                let needed = tensor
                    .numel()
                    .checked_mul(std::mem::size_of::<f32>())
                    .ok_or_else(|| BackendError::InvalidShape {
                        reason: "wgpu tensor byte size overflow".into(),
                    })?;
                let needed_u64 = u64::try_from(needed).map_err(|_| BackendError::InvalidShape {
                    reason: "wgpu tensor byte size exceeds u64".into(),
                })?;
                if buf.bytes < needed_u64 {
                    return Err(BackendError::TransferFailed {
                        from: tensor.device(),
                        to: target,
                        reason: format!(
                            "wgpu buffer too small: need {needed_u64} bytes, have {}",
                            buf.bytes
                        ),
                    });
                }
                return self.wrap_wgpu_tensor(tensor.shape().clone(), DType::F32, buf.clone());
            }
            let values = tensor
                .to_vec_f32()
                .map_err(|err| BackendError::TransferFailed {
                    from: tensor.device(),
                    to: target,
                    reason: err.to_string(),
                })?;
            let buf = self.upload_f32(&values)?;
            return self.wrap_wgpu_tensor(tensor.shape().clone(), DType::F32, buf);
        }

        match target {
            Device::Cpu => {
                if let TensorStorage::Device(dev) = tensor.storage()
                    && let Some(buf) = dev.downcast_ref::<WgpuBuffer>()
                {
                    if buf.device != self.device() {
                        return Err(BackendError::TransferFailed {
                            from: tensor.device(),
                            to: Device::Cpu,
                            reason: format!("wgpu buffer belongs to {}", buf.device),
                        });
                    }
                    if tensor.dtype() != DType::F32 {
                        return Err(BackendError::UnsupportedDType {
                            device: self.device(),
                            dtype: tensor.dtype(),
                        });
                    }
                    if tensor.offset() != 0 || !tensor.is_contiguous() {
                        return Err(BackendError::InvalidShape {
                            reason:
                                "wgpu readback requires a contiguous F32 tensor with zero offset"
                                    .into(),
                        });
                    }
                    let needed = tensor
                        .numel()
                        .checked_mul(std::mem::size_of::<f32>())
                        .ok_or_else(|| BackendError::InvalidShape {
                            reason: "wgpu tensor byte size overflow".into(),
                        })?;
                    let needed_u64 =
                        u64::try_from(needed).map_err(|_| BackendError::InvalidShape {
                            reason: "wgpu tensor byte size exceeds u64".into(),
                        })?;
                    if buf.bytes < needed_u64 {
                        return Err(BackendError::TransferFailed {
                            from: tensor.device(),
                            to: Device::Cpu,
                            reason: format!(
                                "wgpu buffer too small: need {needed_u64} bytes, have {}",
                                buf.bytes
                            ),
                        });
                    }
                    let data = self.read_buffer_f32(buf, tensor.numel())?;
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
                let data = tensor
                    .to_vec_f32()
                    .map_err(|err| BackendError::TransferFailed {
                        from: tensor.device(),
                        to: Device::Cpu,
                        reason: err.to_string(),
                    })?;
                Tensor::from_storage(tensor.shape().clone(), TensorStorage::from_f32_vec(data))
                    .map_err(|err| BackendError::TransferFailed {
                        from: tensor.device(),
                        to: Device::Cpu,
                        reason: err.to_string(),
                    })
            }
            other => Err(BackendError::UnsupportedDevice(other)),
        }
    }

    fn synchronize(&self) -> BackendResult<()> {
        let _ = self.ctx.device.poll(wgpu::Maintain::Wait);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "cpu")]
    use crate::CpuBackend;

    #[test]
    fn allocate_and_synchronize() {
        let Ok(wgpu) = WgpuBackend::new() else {
            return;
        };
        assert_eq!(wgpu.name(), "wgpu");
        assert_eq!(wgpu.device(), Device::Wgpu { index: 0 });
        assert_ne!(wgpu.device_name(), "");
        assert!(format!("{wgpu:?}").contains("WgpuBackend"));

        let shape = Shape::from([2, 3, 4]);
        let tensor = wgpu.allocate(&shape, DType::F32).unwrap();
        assert_eq!(tensor.dims(), &[2, 3, 4]);
        assert_eq!(tensor.numel(), 24);
        assert_eq!(tensor.dtype(), DType::F32);
        assert_eq!(tensor.device(), Device::Wgpu { index: 0 });
        assert!(tensor.is_contiguous());
        wgpu.synchronize().unwrap();
    }

    #[test]
    fn copy_to_device_roundtrip() {
        let Ok(wgpu) = WgpuBackend::new() else {
            return;
        };
        let host = Tensor::from_slice_f32(&[1.5, -2.5, 3.0, 4.25], [2, 2]).unwrap();
        let dev = wgpu
            .copy_to_device(&host, Device::Wgpu { index: 0 })
            .unwrap();
        assert_eq!(dev.device(), Device::Wgpu { index: 0 });
        assert_eq!(dev.dims(), &[2, 2]);

        let back = wgpu.copy_to_device(&dev, Device::Cpu).unwrap();
        assert_eq!(back.device(), Device::Cpu);
        assert_eq!(back.as_f32_slice().unwrap(), host.as_f32_slice().unwrap());

        let err = wgpu
            .copy_to_device(&host, Device::Metal { index: 0 })
            .unwrap_err();
        assert!(matches!(
            err,
            BackendError::UnsupportedDevice(Device::Metal { index: 0 })
        ));
    }

    #[test]
    #[cfg(feature = "cpu")]
    fn matmul_2d_matches_cpu() {
        let Ok(wgpu) = WgpuBackend::new() else {
            return;
        };
        let cpu = CpuBackend::new();
        let lhs = Tensor::from_slice_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]).unwrap();
        let rhs = Tensor::from_slice_f32(&[7.0, 8.0, 9.0, 10.0, 11.0, 12.0], [3, 2]).unwrap();
        let expected = [58.0f32, 64.0, 139.0, 154.0];

        // CPU-resident inputs are uploaded, computed on wgpu, and read back to CPU.
        let host_out = wgpu.matmul(&lhs, &rhs).unwrap();
        assert_eq!(host_out.dims(), &[2, 2]);
        assert_eq!(host_out.device(), Device::Cpu);
        let host_vals = host_out.to_vec_f32().unwrap();
        let cpu_vals = cpu.matmul(&lhs, &rhs).unwrap().to_vec_f32().unwrap();
        assert_eq!(host_vals.len(), cpu_vals.len());
        for (gv, cv) in host_vals.iter().zip(cpu_vals.iter()) {
            assert!(
                (gv - cv).abs() < 1e-4,
                "wgpu vs CPU matmul mismatch: {gv} vs {cv}"
            );
        }

        // Device-resident inputs stay on wgpu without a readback.
        let lhs_dev = wgpu
            .copy_to_device(&lhs, Device::Wgpu { index: 0 })
            .unwrap();
        let rhs_dev = wgpu
            .copy_to_device(&rhs, Device::Wgpu { index: 0 })
            .unwrap();
        let dev_out = wgpu.matmul(&lhs_dev, &rhs_dev).unwrap();
        assert_eq!(dev_out.dims(), &[2, 2]);
        assert_eq!(dev_out.device(), Device::Wgpu { index: 0 });
        let got = wgpu
            .copy_to_device(&dev_out, Device::Cpu)
            .unwrap()
            .to_vec_f32()
            .unwrap();
        assert_eq!(got.len(), expected.len());
        for (gv, ev) in got.iter().zip(expected.iter()) {
            assert!(
                (gv - ev).abs() < 1e-4,
                "wgpu matmul mismatch: got={gv} expected={ev}"
            );
        }
    }

    #[test]
    #[cfg(feature = "cpu")]
    fn matmul_batched_matches_cpu() {
        let Ok(wgpu) = WgpuBackend::new() else {
            return;
        };
        let cpu = CpuBackend::new();

        // 3D batched case: [2, 1, 2] @ [2, 2, 1] -> [2, 1, 1]
        let lhs = Tensor::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], [2, 1, 2]).unwrap();
        let rhs = Tensor::from_slice_f32(&[5.0, 6.0, 7.0, 8.0], [2, 2, 1]).unwrap();
        let out = wgpu.matmul(&lhs, &rhs).unwrap();
        assert_eq!(out.dims(), &[2, 1, 1]);
        assert_eq!(out.device(), Device::Cpu);
        let vals = out.to_vec_f32().unwrap();
        assert_eq!(vals.len(), 2);
        assert!(
            (vals[0] - 17.0).abs() < 1e-4,
            "batched matmul[0] = {}",
            vals[0]
        );
        assert!(
            (vals[1] - 53.0).abs() < 1e-4,
            "batched matmul[1] = {}",
            vals[1]
        );

        // 4D non-multiple-of-workgroup-size batched case vs CPU reference.
        let a = Tensor::randn([2, 3, 11, 13], 11, DType::F32, Device::Cpu).unwrap();
        let b = Tensor::randn([2, 3, 13, 9], 22, DType::F32, Device::Cpu).unwrap();
        let a_dev = wgpu.copy_to_device(&a, Device::Wgpu { index: 0 }).unwrap();
        let b_dev = wgpu.copy_to_device(&b, Device::Wgpu { index: 0 }).unwrap();
        let gpu_out = wgpu.matmul(&a_dev, &b_dev).unwrap();
        assert_eq!(gpu_out.dims(), &[2, 3, 11, 9]);
        assert_eq!(gpu_out.device(), Device::Wgpu { index: 0 });
        let gpu_host = wgpu.copy_to_device(&gpu_out, Device::Cpu).unwrap();
        let cpu_out = cpu.matmul(&a, &b).unwrap();
        let g = gpu_host.to_vec_f32().unwrap();
        let c = cpu_out.to_vec_f32().unwrap();
        assert_eq!(g.len(), c.len());
        for (gv, cv) in g.iter().zip(c.iter()) {
            assert!(
                (gv - cv).abs() < 1e-3,
                "wgpu vs CPU batched matmul mismatch: gpu={gv} cpu={cv}"
            );
        }
        wgpu.synchronize().unwrap();
    }

    #[test]
    fn matmul_rejects_mismatched_inner_dims() {
        let Ok(wgpu) = WgpuBackend::new() else {
            return;
        };
        let lhs = Tensor::zeros([2, 3], DType::F32, Device::Cpu).unwrap();
        let rhs = Tensor::zeros([4, 2], DType::F32, Device::Cpu).unwrap();
        let err = wgpu.matmul(&lhs, &rhs).unwrap_err();
        assert!(matches!(err, BackendError::InvalidShape { .. }));
    }

    #[test]
    fn softmax_and_rmsnorm_match_cpu_reference() {
        let Ok(wgpu) = WgpuBackend::new() else {
            return;
        };

        // Softmax on extreme logits (numerical stability check), device-resident path.
        let logits = Tensor::from_slice_f32(
            &[1000.0, 1001.0, 999.0, 1000.5, -50.0, 0.0, 50.0, 50.0],
            [2, 4],
        )
        .unwrap();
        let logits_dev = wgpu
            .copy_to_device(&logits, Device::Wgpu { index: 0 })
            .unwrap();
        let sm_dev = wgpu.softmax(&logits_dev).unwrap();
        assert_eq!(sm_dev.device(), Device::Wgpu { index: 0 });
        assert_eq!(sm_dev.dims(), &[2, 4]);
        let gpu_sm = wgpu
            .copy_to_device(&sm_dev, Device::Cpu)
            .unwrap()
            .to_vec_f32()
            .unwrap();
        let cpu_sm = logits.softmax(1).unwrap().to_vec_f32().unwrap();
        assert_eq!(gpu_sm.len(), cpu_sm.len());
        for (gv, cv) in gpu_sm.iter().zip(cpu_sm.iter()) {
            assert!(gv.is_finite());
            assert!(
                (gv - cv).abs() < 1e-5,
                "softmax mismatch: gpu={gv} cpu={cv}"
            );
        }

        // Softmax with CPU-resident input reads back to a CPU tensor.
        let sm_cpu = wgpu.softmax(&logits).unwrap();
        assert_eq!(sm_cpu.device(), Device::Cpu);
        for (gv, cv) in sm_cpu.to_vec_f32().unwrap().iter().zip(cpu_sm.iter()) {
            assert!(
                (gv - cv).abs() < 1e-5,
                "softmax CPU-path mismatch: {gv} vs {cv}"
            );
        }

        // RMSNorm with device-resident input and CPU-resident weight.
        let x = Tensor::randn([4, 64], 99, DType::F32, Device::Cpu).unwrap();
        let w = Tensor::randn([64], 101, DType::F32, Device::Cpu).unwrap();
        let eps = 1e-5f32;
        let x_dev = wgpu.copy_to_device(&x, Device::Wgpu { index: 0 }).unwrap();
        let rms_dev = wgpu.rmsnorm(&x_dev, &w, eps).unwrap();
        assert_eq!(rms_dev.device(), Device::Wgpu { index: 0 });
        assert_eq!(rms_dev.dims(), &[4, 64]);
        let gpu_rms = wgpu
            .copy_to_device(&rms_dev, Device::Cpu)
            .unwrap()
            .to_vec_f32()
            .unwrap();

        let x_vec = x.to_vec_f32().unwrap();
        let w_vec = w.to_vec_f32().unwrap();
        for r in 0..4 {
            let row = &x_vec[r * 64..(r + 1) * 64];
            let mean_sq = row.iter().map(|v| v * v).sum::<f32>() / 64.0;
            let inv_rms = 1.0 / (mean_sq + eps).sqrt();
            for c in 0..64 {
                let expected = row[c] * inv_rms * w_vec[c];
                let got = gpu_rms[r * 64 + c];
                assert!(
                    (got - expected).abs() < 1e-4,
                    "rmsnorm mismatch at ({r},{c}): got={got} expected={expected}"
                );
            }
        }
    }
}
