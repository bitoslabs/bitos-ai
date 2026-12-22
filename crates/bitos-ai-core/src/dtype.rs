//! Compute device and scalar data type definitions.

use std::fmt;

/// Supported compute devices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Device {
    /// Host CPU (default, always available).
    Cpu,
    /// Apple Silicon Metal GPU device.
    Metal { index: usize },
    /// NVIDIA CUDA GPU device.
    Cuda { index: usize },
    /// Cross-platform WebGPU / Vulkan / DX12 device.
    Wgpu { index: usize },
}

impl Device {
    /// Returns `true` if this device is the host CPU.
    #[must_use]
    pub const fn is_cpu(self) -> bool {
        matches!(self, Self::Cpu)
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cpu => write!(f, "cpu"),
            Self::Metal { index } => write!(f, "metal:{index}"),
            Self::Cuda { index } => write!(f, "cuda:{index}"),
            Self::Wgpu { index } => write!(f, "wgpu:{index}"),
        }
    }
}

/// Supported scalar data types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// 32-bit IEEE 754 floating point.
    F32,
    /// 16-bit IEEE 754 floating point.
    F16,
    /// 16-bit Brain Floating Point (bfloat16).
    BF16,
    /// 8-bit signed integer (quantized weights/activations).
    I8,
}

impl DType {
    /// Size of a single element in bytes.
    #[must_use]
    pub const fn size_in_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::I8 => 1,
        }
    }

    /// Returns `true` if the data type is floating point.
    #[must_use]
    pub const fn is_floating_point(self) -> bool {
        matches!(self, Self::F32 | Self::F16 | Self::BF16)
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::F32 => write!(f, "f32"),
            Self::F16 => write!(f, "f16"),
            Self::BF16 => write!(f, "bf16"),
            Self::I8 => write!(f, "i8"),
        }
    }
}

/// Convert `f32` to `bf16` bit representation using round-to-nearest-even.
#[must_use]
pub fn f32_to_bf16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    if val.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Convert `bf16` bit representation back to `f32`.
#[must_use]
pub const fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Convert `f32` to IEEE 754 binary16 (`f16`) bit representation
/// using round-to-nearest, ties-to-even (including subnormals and overflow).
#[must_use]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF).cast_signed();
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        // Inf or NaN
        if mant == 0 {
            return sign | 0x7C00;
        }
        return sign | 0x7C00 | ((mant >> 13) as u16).max(1);
    }

    let unbiased = exp - 127;
    if !(-25..=15).contains(&unbiased) {
        // Overflow to Inf or underflow below half the smallest subnormal.
        return if unbiased > 15 { sign | 0x7C00 } else { sign };
    }
    if unbiased < -14 {
        // Subnormal f16 (including the tie at 2^-25): scale to units of 2^-24
        // and round to nearest-even, carrying into the smallest normal if needed.
        let full_mant = (1u32 << 23) | mant;
        let shift = (-1 - unbiased) as u32;
        let q = full_mant >> shift;
        let rem = full_mant & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        let round_up = rem > half || (rem == half && (q & 1) != 0);
        let result = q + u32::from(round_up);
        if result >= 0x0400 {
            // Rounded up to the minimum normal 2^-14.
            return sign | 0x0400;
        }
        return sign | (result as u16);
    }

    let h_exp = ((unbiased + 15) as u16) << 10;
    let h_mant = (mant >> 13) as u16;
    let round_bit = (mant >> 12) & 1;
    let sticky = (mant & 0x0FFF) != 0;
    let rounded = h_mant + u16::from(round_bit != 0 && (sticky || (h_mant & 1) != 0));
    sign | (h_exp + rounded)
}

/// Convert IEEE 754 binary16 (`f16`) bit representation back to `f32`.
#[must_use]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal f16 -> normalize into f32
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 0x1F {
        // Inf or NaN
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    let f_exp = (exp + 112) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_roundtrip_common_values() {
        for &v in &[0.0f32, 1.0, -1.0, 2.5, -0.125, 1024.0] {
            let bits = f32_to_bf16_bits(v);
            assert!((bf16_bits_to_f32(bits) - v).abs() < 1e-2);
        }
    }

    #[test]
    fn f16_roundtrip_common_values() {
        for &v in &[0.0f32, 1.0, -1.0, 0.5, 3.5, -16.25] {
            let bits = f32_to_f16_bits(v);
            assert!((f16_bits_to_f32(bits) - v).abs() < 1e-3);
        }
        assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::INFINITY)).is_infinite());
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());
    }

    #[test]
    fn f16_subnormal_and_overflow_round_to_nearest_even() {
        let unit = 2f32.powi(-24);
        // Exact tie at 2^-25 rounds to zero (even).
        assert_eq!(f32_to_f16_bits(0.5 * unit), 0x0000);
        // Just above the tie rounds up to the smallest subnormal.
        assert_eq!(f32_to_f16_bits(0.500_001 * unit), 0x0001);
        // 1.5 units rounds to 2 units (even).
        assert_eq!(f32_to_f16_bits(1.5 * unit), 0x0002);
        // 1.4 units rounds to 1 unit.
        assert_eq!(f32_to_f16_bits(1.4 * unit), 0x0001);
        // Largest subnormal + half step carries into the smallest normal.
        let carry = 1023.5 * unit;
        assert_eq!(f32_to_f16_bits(carry), 0x0400);
        // Large value overflows to infinity and non-finite values behave.
        assert_eq!(f32_to_f16_bits(65536.0), 0x7C00);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
    }
}
