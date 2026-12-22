//! Reduced-precision compute helpers for mixed-precision training.
//!
//! Master weights stay in `FP32`; values participating in forward math are rounded to
//! the nearest `FP16`/`BF16` representable value with straight-through gradients.

use bitos_ai_core::nn::{Linear, RmsNorm};
use bitos_ai_core::{DType, Var};

use crate::error::{ModelError, ModelResult};

pub(crate) fn validate_compute_dtype(dtype: DType) -> ModelResult<()> {
    match dtype {
        DType::F32 | DType::F16 | DType::BF16 => Ok(()),
        DType::I8 => Err(ModelError::InvalidConfig(
            "unsupported mixed-precision compute dtype i8; expected f32, f16, or bf16".into(),
        )),
    }
}

pub(crate) fn cast_var(var: &Var, dtype: DType) -> ModelResult<Var> {
    validate_compute_dtype(dtype)?;
    match dtype {
        DType::F32 => Ok(var.clone()),
        DType::F16 | DType::BF16 => Ok(var.round_to_dtype(dtype)?),
        DType::I8 => Err(ModelError::InvalidConfig(
            "unsupported mixed-precision compute dtype i8".into(),
        )),
    }
}

pub(crate) fn linear_forward(linear: &Linear, x: &Var, dtype: DType) -> ModelResult<Var> {
    let weight = cast_var(&linear.weight, dtype)?;
    let wt = weight.transpose(0, 1)?;
    let out = x.matmul(&wt)?;
    match &linear.bias {
        Some(bias) => {
            let bias = cast_var(bias, dtype)?;
            Ok(out.add(&bias)?)
        }
        None => Ok(out),
    }
}

pub(crate) fn rms_norm_forward(norm: &RmsNorm, x: &Var, dtype: DType) -> ModelResult<Var> {
    let x = cast_var(x, dtype)?;
    let weight = cast_var(&norm.weight, dtype)?;
    let cast_norm = RmsNorm {
        weight,
        eps: norm.eps,
    };
    Ok(cast_norm.forward(&x)?)
}
