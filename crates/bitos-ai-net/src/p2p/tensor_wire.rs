//! Binary tensor wire framing with FP32, FP16, and INT8 activation compression (T-10.3 & T-10.4).
//!
//! Format (little-endian):
//! - `magic`: `b"BTNS"` (4 bytes)
//! - `version`: `1u8` (1 byte)
//! - `codec`: `0 = F32`, `1 = F16`, `2 = Int8` (1 byte)
//! - `ndim`: `u16` (2 bytes)
//! - `dims`: `[u32; ndim]` (`ndim * 4` bytes)
//! - `scale`: `f32` (4 bytes, used for symmetric `Int8` dequantization)
//! - `payload_len`: `u32` (4 bytes)
//! - `payload`: `[u8; payload_len]`
//! - `checksum`: `u32` FNV-1a over all preceding bytes (4 bytes)

use bitos_ai_core::dtype::{f16_bits_to_f32, f32_to_f16_bits};
use bitos_ai_core::{DType, Shape, Tensor};

use crate::error::{NetError, NetResult};

const FRAME_MAGIC: [u8; 4] = *b"BTNS";
const FRAME_VERSION: u8 = 1;

/// Wire compression codec for streaming intermediate activations between pipeline stages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ActivationCodec {
    /// Lossless 32-bit float (4 bytes/element).
    F32 = 0,
    /// IEEE-754 16-bit half precision (2 bytes/element, 2x bandwidth reduction).
    F16 = 1,
    /// Symmetric per-tensor 8-bit quantization (1 byte/element, 4x bandwidth reduction).
    Int8 = 2,
}

impl ActivationCodec {
    fn from_byte(b: u8) -> NetResult<Self> {
        match b {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Int8),
            other => Err(NetError::P2p(format!(
                "unsupported activation codec id {other}"
            ))),
        }
    }
}

fn fnv1a_32(bytes: &[u8]) -> u32 {
    let mut hash = 0x811c_9dc5u32;
    for &b in bytes {
        hash ^= u32::from(b);
        hash = hash.wrapping_mul(0x0100_0193);
    }
    hash
}

/// Binary wire encoder/decoder for [`Tensor`] payloads transmitted over P2P streams.
pub struct TensorFrame;

impl TensorFrame {
    /// Encode a CPU `F32` [`Tensor`] into a checksummed binary frame using `codec`.
    pub fn encode(tensor: &Tensor, codec: ActivationCodec) -> NetResult<Vec<u8>> {
        if tensor.dtype() != DType::F32 {
            return Err(NetError::P2p(format!(
                "TensorFrame::encode expects F32 tensor, got {:?}",
                tensor.dtype()
            )));
        }

        let dims = tensor.shape().dims();
        let data = tensor.to_vec_f32()?;
        let (scale, payload) = match codec {
            ActivationCodec::F32 => {
                let mut buf = Vec::with_capacity(data.len() * 4);
                for v in &data {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                (1.0f32, buf)
            }
            ActivationCodec::F16 => {
                let mut buf = Vec::with_capacity(data.len() * 2);
                for &v in &data {
                    buf.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
                }
                (1.0f32, buf)
            }
            ActivationCodec::Int8 => {
                let max_abs = data.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
                let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
                let inv_scale = 1.0 / scale;
                let mut buf = Vec::with_capacity(data.len());
                for &v in &data {
                    let q = (v * inv_scale).round().clamp(-127.0, 127.0) as i8;
                    buf.push(q.cast_unsigned());
                }
                (scale, buf)
            }
        };

        let header_len = 4 + 1 + 1 + 2 + dims.len() * 4 + 4 + 4;
        let mut frame = Vec::with_capacity(header_len + payload.len() + 4);
        frame.extend_from_slice(&FRAME_MAGIC);
        frame.push(FRAME_VERSION);
        frame.push(codec as u8);
        frame.extend_from_slice(&(dims.len() as u16).to_le_bytes());
        for &d in dims {
            frame.extend_from_slice(&(d as u32).to_le_bytes());
        }
        frame.extend_from_slice(&scale.to_le_bytes());
        frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        frame.extend_from_slice(&payload);

        let checksum = fnv1a_32(&frame);
        frame.extend_from_slice(&checksum.to_le_bytes());
        Ok(frame)
    }

    /// Decode and checksum-verify a binary tensor frame back into an `F32` [`Tensor`].
    pub fn decode(bytes: &[u8]) -> NetResult<Tensor> {
        if bytes.len() < 20 {
            return Err(NetError::P2p("tensor frame too short".into()));
        }
        let body_len = bytes.len() - 4;
        let expected_crc = u32::from_le_bytes([
            bytes[body_len],
            bytes[body_len + 1],
            bytes[body_len + 2],
            bytes[body_len + 3],
        ]);
        let actual_crc = fnv1a_32(&bytes[..body_len]);
        if expected_crc != actual_crc {
            return Err(NetError::P2p(format!(
                "tensor frame checksum mismatch: expected {expected_crc:#010x}, got {actual_crc:#010x}"
            )));
        }

        if bytes[..4] != FRAME_MAGIC {
            return Err(NetError::P2p("invalid tensor frame magic".into()));
        }
        if bytes[4] != FRAME_VERSION {
            return Err(NetError::P2p(format!(
                "unsupported tensor frame version {}",
                bytes[4]
            )));
        }
        let codec = ActivationCodec::from_byte(bytes[5])?;
        let ndim = usize::from(u16::from_le_bytes([bytes[6], bytes[7]]));

        let mut cursor = 8usize;
        if cursor + ndim * 4 + 8 > body_len {
            return Err(NetError::P2p("truncated tensor frame header".into()));
        }
        let mut dims = Vec::with_capacity(ndim);
        let mut expected_numel = 1usize;
        for _ in 0..ndim {
            let d = u32::from_le_bytes([
                bytes[cursor],
                bytes[cursor + 1],
                bytes[cursor + 2],
                bytes[cursor + 3],
            ]) as usize;
            cursor += 4;
            expected_numel = expected_numel
                .checked_mul(d)
                .ok_or_else(|| NetError::P2p("tensor frame shape overflow".into()))?;
            dims.push(d);
        }

        let scale = f32::from_le_bytes([
            bytes[cursor],
            bytes[cursor + 1],
            bytes[cursor + 2],
            bytes[cursor + 3],
        ]);
        cursor += 4;
        let payload_len = u32::from_le_bytes([
            bytes[cursor],
            bytes[cursor + 1],
            bytes[cursor + 2],
            bytes[cursor + 3],
        ]) as usize;
        cursor += 4;

        if cursor + payload_len != body_len {
            return Err(NetError::P2p(
                "tensor frame payload length does not match frame size".into(),
            ));
        }
        let payload = &bytes[cursor..body_len];

        let values = match codec {
            ActivationCodec::F32 => {
                if payload.len() != expected_numel * 4 {
                    return Err(NetError::P2p("F32 tensor payload size mismatch".into()));
                }
                payload
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| f32::from_le_bytes(c))
                    .collect::<Vec<f32>>()
            }
            ActivationCodec::F16 => {
                if payload.len() != expected_numel * 2 {
                    return Err(NetError::P2p("F16 tensor payload size mismatch".into()));
                }
                payload
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| f16_bits_to_f32(u16::from_le_bytes(c)))
                    .collect::<Vec<f32>>()
            }
            ActivationCodec::Int8 => {
                if payload.len() != expected_numel {
                    return Err(NetError::P2p("INT8 tensor payload size mismatch".into()));
                }
                payload
                    .iter()
                    .map(|&b| f32::from(b.cast_signed()) * scale)
                    .collect::<Vec<f32>>()
            }
        };

        Ok(Tensor::from_slice(&values, Shape::new(dims))?)
    }
}
