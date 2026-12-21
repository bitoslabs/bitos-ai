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
        let ndim = u16::try_from(dims.len())
            .map_err(|_| NetError::P2p("tensor frame rank exceeds u16 limit".into()))?;
        let mut encoded_dims = Vec::with_capacity(dims.len());
        for &dim in dims {
            encoded_dims.push(u32::try_from(dim).map_err(|_| {
                NetError::P2p(format!("tensor frame dimension {dim} exceeds u32 limit"))
            })?);
        }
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

        let payload_len = u32::try_from(payload.len())
            .map_err(|_| NetError::P2p("tensor frame payload exceeds u32 limit".into()))?;
        let header_len = 4 + 1 + 1 + 2 + dims.len() * 4 + 4 + 4;
        let mut frame = Vec::with_capacity(header_len + payload.len() + 4);
        frame.extend_from_slice(&FRAME_MAGIC);
        frame.push(FRAME_VERSION);
        frame.push(codec as u8);
        frame.extend_from_slice(&ndim.to_le_bytes());
        for d in encoded_dims {
            frame.extend_from_slice(&d.to_le_bytes());
        }
        frame.extend_from_slice(&scale.to_le_bytes());
        frame.extend_from_slice(&payload_len.to_le_bytes());
        frame.extend_from_slice(&payload);

        let checksum = fnv1a_32(&frame);
        frame.extend_from_slice(&checksum.to_le_bytes());
        Ok(frame)
    }

    /// Decode and checksum-verify a binary tensor frame back into an `F32` [`Tensor`].
    #[allow(clippy::too_many_lines)]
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
        let dims_bytes = ndim
            .checked_mul(4)
            .ok_or_else(|| NetError::P2p("tensor frame dimension table overflow".into()))?;
        let header_end = cursor
            .checked_add(dims_bytes)
            .and_then(|v| v.checked_add(8))
            .ok_or_else(|| NetError::P2p("tensor frame header length overflow".into()))?;
        if header_end > body_len {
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

        let payload_end = cursor
            .checked_add(payload_len)
            .ok_or_else(|| NetError::P2p("tensor frame payload length overflow".into()))?;
        if payload_end != body_len {
            return Err(NetError::P2p(
                "tensor frame payload length does not match frame size".into(),
            ));
        }
        let payload = &bytes[cursor..body_len];

        let values = match codec {
            ActivationCodec::F32 => {
                let expected_bytes = expected_numel
                    .checked_mul(4)
                    .ok_or_else(|| NetError::P2p("F32 tensor payload size overflow".into()))?;
                if payload.len() != expected_bytes {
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
                let expected_bytes = expected_numel
                    .checked_mul(2)
                    .ok_or_else(|| NetError::P2p("F16 tensor payload size overflow".into()))?;
                if payload.len() != expected_bytes {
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
                if !scale.is_finite() || scale <= 0.0 {
                    return Err(NetError::P2p(format!(
                        "INT8 tensor frame has invalid scale {scale}"
                    )));
                }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn frame_with_parts(codec: u8, dims: &[u32], scale: f32, payload: &[u8]) -> Vec<u8> {
        let mut frame = Vec::new();
        frame.extend_from_slice(&FRAME_MAGIC);
        frame.push(FRAME_VERSION);
        frame.push(codec);
        frame.extend_from_slice(&(dims.len() as u16).to_le_bytes());
        for &dim in dims {
            frame.extend_from_slice(&dim.to_le_bytes());
        }
        frame.extend_from_slice(&scale.to_le_bytes());
        frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        frame.extend_from_slice(payload);
        let crc = fnv1a_32(&frame);
        frame.extend_from_slice(&crc.to_le_bytes());
        frame
    }

    #[test]
    fn decode_rejects_malformed_headers_scales_and_overflowing_shapes() {
        // Dimension table claiming huge ndim in a tiny frame (would previously overflow/panic).
        let mut huge_header = Vec::new();
        huge_header.extend_from_slice(&FRAME_MAGIC);
        huge_header.push(FRAME_VERSION);
        huge_header.push(ActivationCodec::F32 as u8);
        huge_header.extend_from_slice(&u16::MAX.to_le_bytes());
        huge_header.extend_from_slice(&0u32.to_le_bytes());
        let crc = fnv1a_32(&huge_header);
        huge_header.extend_from_slice(&crc.to_le_bytes());
        assert!(TensorFrame::decode(&huge_header).is_err());

        // Shape product overflow.
        let overflow = frame_with_parts(
            ActivationCodec::F32 as u8,
            &[u32::MAX, u32::MAX, u32::MAX],
            1.0,
            &[],
        );
        assert!(TensorFrame::decode(&overflow).is_err());

        // INT8 scale must be finite and positive.
        for bad_scale in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
            let frame = frame_with_parts(ActivationCodec::Int8 as u8, &[1], bad_scale, &[7]);
            assert!(TensorFrame::decode(&frame).is_err());
        }

        // Payload length mismatch in header.
        let mut mismatch =
            frame_with_parts(ActivationCodec::F32 as u8, &[1], 1.0, &0.0f32.to_le_bytes());
        let len_offset = 4 + 1 + 1 + 2 + 4 + 4;
        let body_len = mismatch.len() - 4;
        mismatch[len_offset..len_offset + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        let crc = fnv1a_32(&mismatch[..body_len]);
        mismatch[body_len..].copy_from_slice(&crc.to_le_bytes());
        assert!(TensorFrame::decode(&mismatch).is_err());
    }
}
