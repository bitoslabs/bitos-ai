//! Apple Metal GPU compute backend (`--features metal`) for Apple Silicon Macs (T-02.7).
//!
//! Executes tiled 16x16 shared-memory `matmul_f32`, numerically stable `softmax_f32`,
//! and `rmsnorm_f32` directly on Apple GPUs via unified-memory `MTLBuffer` handles stored
//! inside [`bitos_ai_core::OpaqueDeviceStorage`].
//!
//! On non-macOS targets, compiles cleanly and returns `BackendError::UnsupportedDevice`
//! when instantiated.

use bitos_ai_core::{
    Backend, BackendError, BackendResult, DType, Device, Shape, Tensor, TensorStorage,
};

#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
mod macos_ffi {
    use std::ffi::{CStr, c_char, c_void};
    use std::ptr::NonNull;
    use std::sync::Arc;

    use bitos_ai_core::{
        BackendError, BackendResult, DType, Device, OpaqueDeviceStorage, Shape, Tensor,
        TensorStorage,
    };

    // SAFETY: These extern declarations match the C ABI implemented in
    // `src/metal_bridge.m`; callers uphold each function's pointer/ownership contract.
    unsafe extern "C" {
        fn bitos_metal_create_context() -> *mut c_void;
        fn bitos_metal_destroy_context(ctx: *mut c_void);
        fn bitos_metal_device_name(ctx: *mut c_void) -> *const c_char;
        fn bitos_metal_alloc_buffer(ctx: *mut c_void, bytes: usize) -> *mut c_void;
        fn bitos_metal_buffer_contents(buf: *mut c_void) -> *mut c_void;
        fn bitos_metal_release_buffer(buf: *mut c_void);
        fn bitos_metal_matmul_f32(
            ctx: *mut c_void,
            lhs: *mut c_void,
            rhs: *mut c_void,
            out: *mut c_void,
            batch: u32,
            m: u32,
            k: u32,
            n: u32,
        ) -> i32;
        fn bitos_metal_softmax_f32(
            ctx: *mut c_void,
            input: *mut c_void,
            out: *mut c_void,
            rows: u32,
            cols: u32,
        ) -> i32;
        fn bitos_metal_rmsnorm_f32(
            ctx: *mut c_void,
            input: *mut c_void,
            weight: *mut c_void,
            out: *mut c_void,
            rows: u32,
            cols: u32,
            eps: f32,
        ) -> i32;
        fn bitos_metal_synchronize(ctx: *mut c_void);
    }

    pub struct MetalContext {
        raw: NonNull<c_void>,
        device_name: String,
    }

    // SAFETY: `MTLDevice`, `MTLCommandQueue`, and `MTLComputePipelineState` are thread-safe
    // in Apple Metal; command buffers are created and committed per call.
    unsafe impl Send for MetalContext {}
    // SAFETY: Same as `Send` — Apple Metal command queues & pipeline states are safe for shared access.
    unsafe impl Sync for MetalContext {}

    impl MetalContext {
        pub fn new() -> BackendResult<Self> {
            // SAFETY: `bitos_metal_create_context` takes no pointers and returns either NULL
            // or a retained `BitosMetalContext*` owned by this struct until `Drop`.
            let ptr = unsafe { bitos_metal_create_context() };
            let raw = NonNull::new(ptr)
                .ok_or(BackendError::UnsupportedDevice(Device::Metal { index: 0 }))?;
            // SAFETY: `raw` is a valid non-null context; returned C string is valid for its lifetime.
            let name_ptr = unsafe { bitos_metal_device_name(raw.as_ptr()) };
            let device_name = if name_ptr.is_null() {
                "Apple Metal GPU".to_owned()
            } else {
                // SAFETY: `name_ptr` is a NUL-terminated UTF-8 string owned by `ctx.deviceName`.
                unsafe { CStr::from_ptr(name_ptr) }
                    .to_string_lossy()
                    .into_owned()
            };
            Ok(Self { raw, device_name })
        }

        pub fn device_name(&self) -> &str {
            &self.device_name
        }

        pub fn alloc_buffer(&self, bytes: usize) -> BackendResult<MetalBuffer> {
            // SAFETY: `self.raw` is a live `BitosMetalContext*`.
            let ptr = unsafe { bitos_metal_alloc_buffer(self.raw.as_ptr(), bytes) };
            let raw = NonNull::new(ptr).ok_or_else(|| BackendError::AllocationFailed {
                device: Device::Metal { index: 0 },
                bytes,
                reason: "MTLDevice newBufferWithLength returned nil".into(),
            })?;
            Ok(MetalBuffer { raw, bytes })
        }

        pub fn dispatch_matmul_f32(
            &self,
            lhs: &MetalBuffer,
            rhs: &MetalBuffer,
            out: &MetalBuffer,
            dims: [u32; 4],
        ) -> BackendResult<()> {
            let [batch, m, k, n] = dims;
            // SAFETY: All pointers are live retained Metal handles and buffer sizes are validated by caller.
            let rc = unsafe {
                bitos_metal_matmul_f32(
                    self.raw.as_ptr(),
                    lhs.raw.as_ptr(),
                    rhs.raw.as_ptr(),
                    out.raw.as_ptr(),
                    batch,
                    m,
                    k,
                    n,
                )
            };
            if rc != 0 {
                return Err(BackendError::ExecutionFailed {
                    device: Device::Metal { index: 0 },
                    op: "metal::matmul_f32",
                    reason: format!("Metal command buffer failed with code {rc}"),
                });
            }
            Ok(())
        }

        pub fn dispatch_softmax_f32(
            &self,
            input: &MetalBuffer,
            out: &MetalBuffer,
            rows: u32,
            cols: u32,
        ) -> BackendResult<()> {
            // SAFETY: All pointers are live retained Metal handles and buffer sizes are validated by caller.
            let rc = unsafe {
                bitos_metal_softmax_f32(
                    self.raw.as_ptr(),
                    input.raw.as_ptr(),
                    out.raw.as_ptr(),
                    rows,
                    cols,
                )
            };
            if rc != 0 {
                return Err(BackendError::ExecutionFailed {
                    device: Device::Metal { index: 0 },
                    op: "metal::softmax_f32",
                    reason: format!("Metal command buffer failed with code {rc}"),
                });
            }
            Ok(())
        }

        pub fn dispatch_rmsnorm_f32(
            &self,
            input: &MetalBuffer,
            weight: &MetalBuffer,
            out: &MetalBuffer,
            rows: u32,
            cols: u32,
            eps: f32,
        ) -> BackendResult<()> {
            // SAFETY: All pointers are live retained Metal handles and buffer sizes are validated by caller.
            let rc = unsafe {
                bitos_metal_rmsnorm_f32(
                    self.raw.as_ptr(),
                    input.raw.as_ptr(),
                    weight.raw.as_ptr(),
                    out.raw.as_ptr(),
                    rows,
                    cols,
                    eps,
                )
            };
            if rc != 0 {
                return Err(BackendError::ExecutionFailed {
                    device: Device::Metal { index: 0 },
                    op: "metal::rmsnorm_f32",
                    reason: format!("Metal command buffer failed with code {rc}"),
                });
            }
            Ok(())
        }

        pub fn synchronize(&self) {
            // SAFETY: `self.raw` is a live `BitosMetalContext*`.
            unsafe { bitos_metal_synchronize(self.raw.as_ptr()) };
        }
    }

    impl Drop for MetalContext {
        fn drop(&mut self) {
            // SAFETY: `self.raw` was created by `bitos_metal_create_context` and is destroyed once here.
            unsafe { bitos_metal_destroy_context(self.raw.as_ptr()) };
        }
    }

    /// Owned retained `id<MTLBuffer>` handle stored inside [`OpaqueDeviceStorage`].
    pub struct MetalBuffer {
        raw: NonNull<c_void>,
        bytes: usize,
    }

    /// Borrowed or newly-uploaded Metal buffer for a kernel call.
    pub enum MetalBufferRef<'a> {
        Borrowed(&'a MetalBuffer),
        Owned(MetalBuffer),
    }

    impl std::ops::Deref for MetalBufferRef<'_> {
        type Target = MetalBuffer;

        fn deref(&self) -> &Self::Target {
            match self {
                Self::Borrowed(buf) => buf,
                Self::Owned(buf) => buf,
            }
        }
    }

    // SAFETY: Retained `MTLBuffer` handles are reference-counted and safe to transfer across threads;
    // GPU dispatches synchronize via `waitUntilCompleted` before CPU reads.
    unsafe impl Send for MetalBuffer {}
    // SAFETY: Same as `Send`.
    unsafe impl Sync for MetalBuffer {}

    impl MetalBuffer {
        pub fn copy_from_f32_slice(&self, src: &[f32]) -> BackendResult<()> {
            let needed = std::mem::size_of_val(src);
            if needed > self.bytes {
                return Err(BackendError::TransferFailed {
                    from: Device::Cpu,
                    to: Device::Metal { index: 0 },
                    reason: format!("buffer too small: need {needed} bytes, have {}", self.bytes),
                });
            }
            if src.is_empty() {
                return Ok(());
            }
            // SAFETY: `self.raw` is a live `MTLResourceStorageModeShared` buffer of at least `needed` bytes.
            let dst = unsafe { bitos_metal_buffer_contents(self.raw.as_ptr()) }.cast::<f32>();
            if dst.is_null() {
                return Err(BackendError::TransferFailed {
                    from: Device::Cpu,
                    to: Device::Metal { index: 0 },
                    reason: "MTLBuffer contents pointer was null".into(),
                });
            }
            // SAFETY: `src` and `dst` are non-overlapping valid buffers of `src.len()` `f32`s.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len());
            }
            Ok(())
        }

        pub fn to_f32_vec(&self, len: usize) -> BackendResult<Vec<f32>> {
            let needed = len * std::mem::size_of::<f32>();
            if needed > self.bytes {
                return Err(BackendError::TransferFailed {
                    from: Device::Metal { index: 0 },
                    to: Device::Cpu,
                    reason: format!("buffer too small: need {needed} bytes, have {}", self.bytes),
                });
            }
            let mut out = vec![0.0f32; len];
            if len == 0 {
                return Ok(out);
            }
            // SAFETY: `self.raw` is a live `MTLResourceStorageModeShared` buffer of at least `needed` bytes.
            let src = unsafe { bitos_metal_buffer_contents(self.raw.as_ptr()) }.cast::<f32>();
            if src.is_null() {
                return Err(BackendError::TransferFailed {
                    from: Device::Metal { index: 0 },
                    to: Device::Cpu,
                    reason: "MTLBuffer contents pointer was null".into(),
                });
            }
            // SAFETY: `src` and `out` are non-overlapping valid buffers of `len` `f32`s.
            unsafe {
                std::ptr::copy_nonoverlapping(src, out.as_mut_ptr(), len);
            }
            Ok(out)
        }
    }

    impl Drop for MetalBuffer {
        fn drop(&mut self) {
            // SAFETY: `self.raw` was created by `bitos_metal_alloc_buffer` and is released once here.
            unsafe { bitos_metal_release_buffer(self.raw.as_ptr()) };
        }
    }

    pub fn wrap_metal_tensor(
        shape: Shape,
        dtype: DType,
        buf: MetalBuffer,
    ) -> BackendResult<Tensor> {
        let len = shape.numel().map_err(|e| BackendError::InvalidShape {
            reason: e.to_string(),
        })?;
        let storage = OpaqueDeviceStorage::new(Device::Metal { index: 0 }, dtype, len, buf);
        Tensor::from_storage(shape, TensorStorage::Device(storage)).map_err(|e| {
            BackendError::AllocationFailed {
                device: Device::Metal { index: 0 },
                bytes: len * dtype.size_in_bytes(),
                reason: e.to_string(),
            }
        })
    }

    pub fn validate_metal_f32_view(tensor: &Tensor) -> BackendResult<&MetalBuffer> {
        if tensor.dtype() != DType::F32 {
            return Err(BackendError::UnsupportedDType {
                device: tensor.device(),
                dtype: tensor.dtype(),
            });
        }
        if tensor.offset() != 0 || !tensor.is_contiguous() {
            return Err(BackendError::InvalidShape {
                reason: "Metal kernels require a contiguous F32 tensor with zero offset".into(),
            });
        }
        let TensorStorage::Device(dev) = tensor.storage() else {
            return Err(BackendError::DeviceMismatch {
                expected: Device::Metal { index: 0 },
                actual: tensor.device(),
            });
        };
        let buf =
            dev.downcast_ref::<MetalBuffer>()
                .ok_or_else(|| BackendError::TransferFailed {
                    from: tensor.device(),
                    to: Device::Metal { index: 0 },
                    reason: "device storage is not a MetalBuffer".into(),
                })?;
        let needed = tensor
            .numel()
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| BackendError::InvalidShape {
                reason: "Metal tensor byte size overflow".into(),
            })?;
        if buf.bytes < needed {
            return Err(BackendError::TransferFailed {
                from: tensor.device(),
                to: Device::Cpu,
                reason: format!(
                    "Metal buffer too small: need {needed} bytes, have {}",
                    buf.bytes
                ),
            });
        }
        Ok(buf)
    }

    pub fn ensure_metal_f32_buffer<'a>(
        ctx: &Arc<MetalContext>,
        tensor: &'a Tensor,
    ) -> BackendResult<(MetalBufferRef<'a>, bool)> {
        if matches!(tensor.storage(), TensorStorage::Device(_)) {
            let buf = validate_metal_f32_view(tensor)?;
            return Ok((MetalBufferRef::Borrowed(buf), true));
        }
        if tensor.dtype() != DType::F32 {
            return Err(BackendError::UnsupportedDType {
                device: tensor.device(),
                dtype: tensor.dtype(),
            });
        }
        let vals = tensor
            .to_vec_f32()
            .map_err(|e| BackendError::TransferFailed {
                from: tensor.device(),
                to: Device::Metal { index: 0 },
                reason: e.to_string(),
            })?;
        let bytes = vals
            .len()
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| BackendError::InvalidShape {
                reason: "Metal upload byte size overflow".into(),
            })?;
        let buf = ctx.alloc_buffer(bytes)?;
        buf.copy_from_f32_slice(&vals)?;
        Ok((MetalBufferRef::Owned(buf), false))
    }
}

/// Apple Metal GPU compute backend for Apple Silicon Macs (`--features metal`).
#[derive(Clone)]
pub struct MetalBackend {
    #[cfg(target_os = "macos")]
    ctx: std::sync::Arc<macos_ffi::MetalContext>,
}

impl std::fmt::Debug for MetalBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalBackend")
            .field("device_name", &self.device_name())
            .finish()
    }
}

impl MetalBackend {
    /// Initialize the default Apple Metal GPU device and compile MSL compute pipelines.
    pub fn new() -> BackendResult<Self> {
        #[cfg(target_os = "macos")]
        {
            let ctx = macos_ffi::MetalContext::new()?;
            Ok(Self {
                ctx: std::sync::Arc::new(ctx),
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(BackendError::UnsupportedDevice(Device::Metal { index: 0 }))
        }
    }

    /// Human-readable GPU device name (e.g., `"Apple M3 Pro"`).
    #[must_use]
    pub fn device_name(&self) -> &str {
        #[cfg(target_os = "macos")]
        {
            self.ctx.device_name()
        }
        #[cfg(not(target_os = "macos"))]
        {
            "unsupported"
        }
    }

    /// Numerically stable last-axis Softmax executed on the Apple Metal GPU.
    pub fn softmax(&self, input: &Tensor) -> BackendResult<Tensor> {
        #[cfg(target_os = "macos")]
        {
            let dims = input.dims();
            if dims.is_empty() {
                return Err(BackendError::InvalidShape {
                    reason: "metal::softmax requires rank >= 1".into(),
                });
            }
            let cols = *dims.last().unwrap_or(&1);
            let rows = input.numel() / cols.max(1);
            let (in_buf, was_metal) = macos_ffi::ensure_metal_f32_buffer(&self.ctx, input)?;
            let out_buf = self
                .ctx
                .alloc_buffer(input.numel() * std::mem::size_of::<f32>())?;
            self.ctx
                .dispatch_softmax_f32(&in_buf, &out_buf, rows as u32, cols as u32)?;

            if was_metal {
                macos_ffi::wrap_metal_tensor(input.shape().clone(), DType::F32, out_buf)
            } else {
                let data = out_buf.to_f32_vec(input.numel())?;
                Tensor::from_storage(input.shape().clone(), TensorStorage::from_f32_vec(data))
                    .map_err(|e| BackendError::ExecutionFailed {
                        device: Device::Metal { index: 0 },
                        op: "metal::softmax_f32",
                        reason: e.to_string(),
                    })
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = input;
            Err(BackendError::UnsupportedDevice(Device::Metal { index: 0 }))
        }
    }

    /// Row-wise RMSNorm (`x * rsqrt(mean(x^2) + eps) * weight`) executed on the Apple Metal GPU.
    pub fn rmsnorm(&self, input: &Tensor, weight: &Tensor, eps: f32) -> BackendResult<Tensor> {
        #[cfg(target_os = "macos")]
        {
            let dims = input.dims();
            if dims.is_empty() {
                return Err(BackendError::InvalidShape {
                    reason: "metal::rmsnorm requires rank >= 1".into(),
                });
            }
            let cols = *dims.last().unwrap_or(&1);
            if weight.numel() != cols {
                return Err(BackendError::InvalidShape {
                    reason: format!(
                        "metal::rmsnorm weight len {} != last dim {cols}",
                        weight.numel()
                    ),
                });
            }
            let rows = input.numel() / cols.max(1);
            let (in_buf, was_metal) = macos_ffi::ensure_metal_f32_buffer(&self.ctx, input)?;
            let (w_buf, _) = macos_ffi::ensure_metal_f32_buffer(&self.ctx, weight)?;
            let out_buf = self
                .ctx
                .alloc_buffer(input.numel() * std::mem::size_of::<f32>())?;
            self.ctx.dispatch_rmsnorm_f32(
                &in_buf,
                &w_buf,
                &out_buf,
                rows as u32,
                cols as u32,
                eps,
            )?;

            if was_metal {
                macos_ffi::wrap_metal_tensor(input.shape().clone(), DType::F32, out_buf)
            } else {
                let data = out_buf.to_f32_vec(input.numel())?;
                Tensor::from_storage(input.shape().clone(), TensorStorage::from_f32_vec(data))
                    .map_err(|e| BackendError::ExecutionFailed {
                        device: Device::Metal { index: 0 },
                        op: "metal::rmsnorm_f32",
                        reason: e.to_string(),
                    })
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (input, weight, eps);
            Err(BackendError::UnsupportedDevice(Device::Metal { index: 0 }))
        }
    }
}

impl Backend for MetalBackend {
    fn name(&self) -> &'static str {
        "metal"
    }

    fn device(&self) -> Device {
        Device::Metal { index: 0 }
    }

    fn allocate(&self, shape: &Shape, dtype: DType) -> BackendResult<Tensor> {
        #[cfg(target_os = "macos")]
        {
            if dtype != DType::F32 {
                return Err(BackendError::UnsupportedDType {
                    device: Device::Metal { index: 0 },
                    dtype,
                });
            }
            let numel = shape.numel().map_err(|e| BackendError::InvalidShape {
                reason: e.to_string(),
            })?;
            let bytes = numel.checked_mul(dtype.size_in_bytes()).ok_or_else(|| {
                BackendError::InvalidShape {
                    reason: "Metal allocation byte size overflow".into(),
                }
            })?;
            let buf = self.ctx.alloc_buffer(bytes)?;
            macos_ffi::wrap_metal_tensor(shape.clone(), dtype, buf)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (shape, dtype);
            Err(BackendError::UnsupportedDevice(Device::Metal { index: 0 }))
        }
    }

    fn matmul(&self, lhs: &Tensor, rhs: &Tensor) -> BackendResult<Tensor> {
        #[cfg(target_os = "macos")]
        {
            let l_dims = lhs.dims();
            let r_dims = rhs.dims();
            if l_dims.len() < 2 || r_dims.len() < 2 || l_dims.len() != r_dims.len() {
                return Err(BackendError::InvalidShape {
                    reason: format!(
                        "metal::matmul requires matching ranks >= 2, got {l_dims:?} and {r_dims:?}"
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
                    reason: format!("metal::matmul inner dim mismatch: {k} != {r_k}"),
                });
            }
            let batch_dims = &l_dims[..rank - 2];
            if batch_dims != &r_dims[..rank - 2] {
                return Err(BackendError::InvalidShape {
                    reason: format!(
                        "metal::matmul batch dim mismatch: {batch_dims:?} vs {:?}",
                        &r_dims[..rank - 2]
                    ),
                });
            }
            let batch: usize = batch_dims
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| BackendError::InvalidShape {
                    reason: "metal::matmul batch size overflow".into(),
                })?
                .max(1);
            let mut out_dims = batch_dims.to_vec();
            out_dims.push(m);
            out_dims.push(n);
            let out_shape = Shape::new(out_dims);
            let out_numel = out_shape.numel().map_err(|e| BackendError::InvalidShape {
                reason: e.to_string(),
            })?;
            let out_bytes = out_numel
                .checked_mul(std::mem::size_of::<f32>())
                .ok_or_else(|| BackendError::InvalidShape {
                    reason: "metal::matmul output byte size overflow".into(),
                })?;
            let to_u32 = |value: usize, label: &str| {
                u32::try_from(value).map_err(|_| BackendError::InvalidShape {
                    reason: format!("metal::matmul {label} exceeds u32"),
                })
            };
            let dims = [
                to_u32(batch, "batch")?,
                to_u32(m, "m")?,
                to_u32(k, "k")?,
                to_u32(n, "n")?,
            ];

            let (l_buf, l_metal) = macos_ffi::ensure_metal_f32_buffer(&self.ctx, lhs)?;
            let (r_buf, r_metal) = macos_ffi::ensure_metal_f32_buffer(&self.ctx, rhs)?;
            let out_buf = self.ctx.alloc_buffer(out_bytes)?;

            self.ctx
                .dispatch_matmul_f32(&l_buf, &r_buf, &out_buf, dims)?;

            if l_metal && r_metal {
                macos_ffi::wrap_metal_tensor(out_shape, DType::F32, out_buf)
            } else {
                let data = out_buf.to_f32_vec(out_numel)?;
                Tensor::from_storage(out_shape, TensorStorage::from_f32_vec(data)).map_err(|e| {
                    BackendError::ExecutionFailed {
                        device: Device::Metal { index: 0 },
                        op: "metal::matmul_f32",
                        reason: e.to_string(),
                    }
                })
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (lhs, rhs);
            Err(BackendError::UnsupportedDevice(Device::Metal { index: 0 }))
        }
    }

    fn copy_to_device(&self, tensor: &Tensor, target: Device) -> BackendResult<Tensor> {
        #[cfg(target_os = "macos")]
        {
            match target {
                Device::Metal { index: 0 } => {
                    if matches!(tensor.storage(), TensorStorage::Device(_)) {
                        macos_ffi::validate_metal_f32_view(tensor)?;
                        return Ok(tensor.clone());
                    }
                    if tensor.dtype() != DType::F32 {
                        return Err(BackendError::UnsupportedDType {
                            device: Device::Metal { index: 0 },
                            dtype: tensor.dtype(),
                        });
                    }
                    let vals = tensor
                        .to_vec_f32()
                        .map_err(|e| BackendError::TransferFailed {
                            from: tensor.device(),
                            to: target,
                            reason: e.to_string(),
                        })?;
                    let bytes = vals
                        .len()
                        .checked_mul(std::mem::size_of::<f32>())
                        .ok_or_else(|| BackendError::InvalidShape {
                            reason: "Metal copy byte size overflow".into(),
                        })?;
                    let buf = self.ctx.alloc_buffer(bytes)?;
                    buf.copy_from_f32_slice(&vals)?;
                    macos_ffi::wrap_metal_tensor(tensor.shape().clone(), DType::F32, buf)
                }
                Device::Cpu => {
                    if matches!(tensor.storage(), TensorStorage::Device(_)) {
                        let buf = macos_ffi::validate_metal_f32_view(tensor)?;
                        let data = buf.to_f32_vec(tensor.numel())?;
                        return Tensor::from_storage(
                            tensor.shape().clone(),
                            TensorStorage::from_f32_vec(data),
                        )
                        .map_err(|e| BackendError::TransferFailed {
                            from: tensor.device(),
                            to: Device::Cpu,
                            reason: e.to_string(),
                        });
                    }
                    let data = tensor
                        .to_vec_f32()
                        .map_err(|e| BackendError::TransferFailed {
                            from: tensor.device(),
                            to: Device::Cpu,
                            reason: e.to_string(),
                        })?;
                    Tensor::from_storage(tensor.shape().clone(), TensorStorage::from_f32_vec(data))
                        .map_err(|e| BackendError::TransferFailed {
                            from: tensor.device(),
                            to: Device::Cpu,
                            reason: e.to_string(),
                        })
                }
                other => Err(BackendError::UnsupportedDevice(other)),
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (tensor, target);
            Err(BackendError::UnsupportedDevice(target))
        }
    }

    fn synchronize(&self) -> BackendResult<()> {
        #[cfg(target_os = "macos")]
        {
            self.ctx.synchronize();
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(BackendError::UnsupportedDevice(Device::Metal { index: 0 }))
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use crate::CpuBackend;

    #[test]
    fn metal_allocate_transfer_and_batched_matmul_match_cpu() {
        let Ok(metal) = MetalBackend::new() else {
            return;
        };
        let cpu = CpuBackend::new();
        assert_eq!(metal.name(), "metal");
        assert_ne!(metal.device_name(), "");

        // Allocate + Cpu -> Metal -> Cpu roundtrip
        let host = Tensor::from_slice_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]).unwrap();
        let dev = metal
            .copy_to_device(&host, Device::Metal { index: 0 })
            .unwrap();
        assert_eq!(dev.device(), Device::Metal { index: 0 });
        let back = metal.copy_to_device(&dev, Device::Cpu).unwrap();
        assert_eq!(back.as_f32_slice().unwrap(), host.as_f32_slice().unwrap());

        // 3D Batched MatMul [2, 19, 37] @ [2, 37, 23] (non-multiple of tile size 16!)
        let a = Tensor::randn([2, 19, 37], 11, DType::F32, Device::Cpu).unwrap();
        let b = Tensor::randn([2, 37, 23], 22, DType::F32, Device::Cpu).unwrap();
        let a_gpu = metal
            .copy_to_device(&a, Device::Metal { index: 0 })
            .unwrap();
        let b_gpu = metal
            .copy_to_device(&b, Device::Metal { index: 0 })
            .unwrap();

        let gpu_out = metal.matmul(&a_gpu, &b_gpu).unwrap();
        assert_eq!(gpu_out.device(), Device::Metal { index: 0 });
        let gpu_host = metal.copy_to_device(&gpu_out, Device::Cpu).unwrap();
        let cpu_out = cpu.matmul(&a, &b).unwrap();

        let g = gpu_host.to_vec_f32().unwrap();
        let c = cpu_out.to_vec_f32().unwrap();
        assert_eq!(g.len(), c.len());
        for (gv, cv) in g.iter().zip(c.iter()) {
            assert!(
                (gv - cv).abs() < 1e-3,
                "Metal vs CPU matmul mismatch: gpu={gv} cpu={cv}"
            );
        }
        metal.synchronize().unwrap();
    }

    #[test]
    fn metal_softmax_and_rmsnorm_match_cpu_reference() {
        let Ok(metal) = MetalBackend::new() else {
            return;
        };

        // Softmax including large extreme logits (numerical stability check)
        let logits = Tensor::from_slice_f32(
            &[1000.0, 1001.0, 999.0, 1000.5, -50.0, 0.0, 50.0, 50.0],
            [2, 4],
        )
        .unwrap();
        let gpu_sm = metal.softmax(&logits).unwrap().to_vec_f32().unwrap();
        let cpu_sm = logits.softmax(1).unwrap().to_vec_f32().unwrap();
        for (gv, cv) in gpu_sm.iter().zip(cpu_sm.iter()) {
            assert!(gv.is_finite());
            assert!(
                (gv - cv).abs() < 1e-5,
                "softmax mismatch: gpu={gv} cpu={cv}"
            );
        }

        // RMSNorm
        let x = Tensor::randn([4, 64], 99, DType::F32, Device::Cpu).unwrap();
        let w = Tensor::randn([64], 101, DType::F32, Device::Cpu).unwrap();
        let eps = 1e-5f32;
        let gpu_rms = metal.rmsnorm(&x, &w, eps).unwrap().to_vec_f32().unwrap();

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
