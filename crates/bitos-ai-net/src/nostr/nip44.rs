//! NIP-44 v2 End-to-End Encryption for private AI jobs on Nostr (T-09.3).
//!
//! Implements:
//! - Curve25519 / X25519 Diffie-Hellman key agreement (RFC 7748)
//! - HKDF-SHA256 (`nip44-v2` salt) key derivation (RFC 5869)
//! - ChaCha20 stream encryption (RFC 8439) + HMAC-SHA256 authentication (RFC 2104)
//! - NIP-44 v2 power-of-2 padding and Base64 payload envelope (`0x02 || nonce(32) || ct || mac(32)`)
//!
//! Relays only observe opaque Base64 ciphertext; only the client and target provider
//! holding the matching secret key can decrypt prompts or responses (Rule #13).

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use sha2::{Digest, Sha256};

use crate::error::{NetError, NetResult};
use crate::nostr::keys::NostrKeypair;

/// Monotonic per-process nonce counter mixed into every generated nonce.
static NONCE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// NIP-44 protocol version byte.
pub const NIP44_VERSION: u8 = 2;
/// Minimum plaintext size in bytes allowed by NIP-44 v2.
pub const NIP44_MIN_PLAINTEXT: usize = 1;
/// Maximum plaintext size in bytes allowed by NIP-44 v2.
pub const NIP44_MAX_PLAINTEXT: usize = 65_535;
/// Upper bound on Base64-encoded NIP-44 payload size accepted for decryption.
const NIP44_MAX_BASE64_PAYLOAD: usize = 131_072;

// ---------------------------------------------------------------------------
// Curve25519 / X25519 (RFC 7748) — pure Rust, zero unsafe
// ---------------------------------------------------------------------------

/// Field element modulo $p = 2^{255} - 19$ in 5 radix-$2^{51}$ limbs.
#[derive(Clone, Copy)]
struct Fe([u64; 5]);

const MASK51: u64 = (1u64 << 51) - 1;

impl Fe {
    const ZERO: Self = Self([0; 5]);
    const ONE: Self = Self([1, 0, 0, 0, 0]);

    fn from_bytes(bytes: &[u8; 32]) -> Self {
        let load64 = |offset: usize| -> u64 {
            let mut buf = [0u8; 8];
            buf.copy_from_slice(&bytes[offset..offset + 8]);
            u64::from_le_bytes(buf)
        };
        let l0 = load64(0) & MASK51;
        let l1 = (load64(6) >> 3) & MASK51;
        let l2 = (load64(12) >> 6) & MASK51;
        let l3 = (load64(19) >> 1) & MASK51;
        let l4 = (load64(24) >> 12) & MASK51;
        Self([l0, l1, l2, l3, l4])
    }

    fn to_bytes(self) -> [u8; 32] {
        let mut h = self.0;
        // Full carry chain twice.
        for _ in 0..2 {
            let c0 = h[0] >> 51;
            h[0] &= MASK51;
            h[1] += c0;
            let c1 = h[1] >> 51;
            h[1] &= MASK51;
            h[2] += c1;
            let c2 = h[2] >> 51;
            h[2] &= MASK51;
            h[3] += c2;
            let c3 = h[3] >> 51;
            h[3] &= MASK51;
            h[4] += c3;
            let c4 = h[4] >> 51;
            h[4] &= MASK51;
            h[0] += c4 * 19;
        }
        // Conditional subtraction of p = 2^255 - 19.
        let mut q = (h[0] + 19) >> 51;
        q = (h[1] + q) >> 51;
        q = (h[2] + q) >> 51;
        q = (h[3] + q) >> 51;
        q = (h[4] + q) >> 51;

        h[0] += 19 * q;
        let c0 = h[0] >> 51;
        h[0] &= MASK51;
        h[1] += c0;
        let c1 = h[1] >> 51;
        h[1] &= MASK51;
        h[2] += c1;
        let c2 = h[2] >> 51;
        h[2] &= MASK51;
        h[3] += c2;
        let c3 = h[3] >> 51;
        h[3] &= MASK51;
        h[4] += c3;
        h[4] &= MASK51;

        let mut out = [0u8; 32];
        let mut acc = 0u128;
        let mut bits = 0u32;
        let mut idx = 0usize;
        for limb in h {
            acc |= u128::from(limb) << bits;
            bits += 51;
            while bits >= 8 && idx < 32 {
                out[idx] = (acc & 0xFF) as u8;
                acc >>= 8;
                bits -= 8;
                idx += 1;
            }
        }
        if idx < 32 {
            out[idx] = (acc & 0xFF) as u8;
        }
        out
    }

    fn add(self, rhs: Self) -> Self {
        Self([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
            self.0[4] + rhs.0[4],
        ])
    }

    fn sub(self, rhs: Self) -> Self {
        // Add 2*p to avoid underflow before subtracting.
        const P2_0: u64 = 0x000F_FFFF_FFFF_FFDA;
        const P2_N: u64 = 0x000F_FFFF_FFFF_FFFE;
        Self([
            (self.0[0] + P2_0) - rhs.0[0],
            (self.0[1] + P2_N) - rhs.0[1],
            (self.0[2] + P2_N) - rhs.0[2],
            (self.0[3] + P2_N) - rhs.0[3],
            (self.0[4] + P2_N) - rhs.0[4],
        ])
    }

    fn mul(self, rhs: Self) -> Self {
        let a = self.0.map(u128::from);
        let b = rhs.0.map(u128::from);
        let b19 = [b[1] * 19, b[2] * 19, b[3] * 19, b[4] * 19];

        let mut t0 = a[0] * b[0] + a[1] * b19[3] + a[2] * b19[2] + a[3] * b19[1] + a[4] * b19[0];
        let mut t1 = a[0] * b[1] + a[1] * b[0] + a[2] * b19[3] + a[3] * b19[2] + a[4] * b19[1];
        let mut t2 = a[0] * b[2] + a[1] * b[1] + a[2] * b[0] + a[3] * b19[3] + a[4] * b19[2];
        let mut t3 = a[0] * b[3] + a[1] * b[2] + a[2] * b[1] + a[3] * b[0] + a[4] * b19[3];
        let mut t4 = a[0] * b[4] + a[1] * b[3] + a[2] * b[2] + a[3] * b[1] + a[4] * b[0];

        let mask = u128::from(MASK51);
        t1 += t0 >> 51;
        t0 &= mask;
        t2 += t1 >> 51;
        t1 &= mask;
        t3 += t2 >> 51;
        t2 &= mask;
        t4 += t3 >> 51;
        t3 &= mask;
        t0 += (t4 >> 51) * 19;
        t4 &= mask;
        t1 += t0 >> 51;
        t0 &= mask;

        Self([t0 as u64, t1 as u64, t2 as u64, t3 as u64, t4 as u64])
    }

    fn sq(self) -> Self {
        self.mul(self)
    }

    fn mul_small(self, k: u64) -> Self {
        let ku = u128::from(k);
        let mask = u128::from(MASK51);
        let mut t0 = u128::from(self.0[0]) * ku;
        let mut t1 = u128::from(self.0[1]) * ku + (t0 >> 51);
        t0 &= mask;
        let mut t2 = u128::from(self.0[2]) * ku + (t1 >> 51);
        t1 &= mask;
        let mut t3 = u128::from(self.0[3]) * ku + (t2 >> 51);
        t2 &= mask;
        let mut t4 = u128::from(self.0[4]) * ku + (t3 >> 51);
        t3 &= mask;
        t0 += (t4 >> 51) * 19;
        t4 &= mask;
        t1 += t0 >> 51;
        t0 &= mask;
        Self([t0 as u64, t1 as u64, t2 as u64, t3 as u64, t4 as u64])
    }

    /// Modular multiplicative inverse $x^{p - 2} \bmod p$.
    fn invert(self) -> Self {
        // p - 2 = 2^255 - 21
        let mut res = Self::ONE;
        let mut base = self;
        // Bits 0..255 of 2^255 - 21:
        // Low byte is 0xEB (0b1110_1011), bytes 1..31 are 0xFF, top byte is 0x7F.
        let mut exp = [0xFFu8; 32];
        exp[0] = 0xEB;
        exp[31] = 0x7F;
        for byte in exp {
            for bit in 0..8 {
                if ((byte >> bit) & 1) == 1 {
                    res = res.mul(base);
                }
                base = base.sq();
            }
        }
        res
    }

    fn cswap(swap: u64, a: &mut Self, b: &mut Self) {
        let mask = 0u64.wrapping_sub(swap & 1);
        for i in 0..5 {
            let diff = mask & (a.0[i] ^ b.0[i]);
            a.0[i] ^= diff;
            b.0[i] ^= diff;
        }
    }
}

/// X25519 scalar multiplication (RFC 7748).
#[must_use]
pub fn x25519(scalar: &[u8; 32], u_bytes: &[u8; 32]) -> [u8; 32] {
    let mut clamped = *scalar;
    clamped[0] &= 0xF8;
    clamped[31] &= 0x7F;
    clamped[31] |= 0x40;

    let mut u_masked = *u_bytes;
    u_masked[31] &= 0x7F;

    let x_1 = Fe::from_bytes(&u_masked);
    let mut x_2 = Fe::ONE;
    let mut z_2 = Fe::ZERO;
    let mut x_3 = x_1;
    let mut z_3 = Fe::ONE;
    let mut swap = 0u64;

    for bit_idx in (0..255).rev() {
        let k_t = u64::from((clamped[bit_idx >> 3] >> (bit_idx & 7)) & 1);
        swap ^= k_t;
        Fe::cswap(swap, &mut x_2, &mut x_3);
        Fe::cswap(swap, &mut z_2, &mut z_3);
        swap = k_t;

        let sum_2 = x_2.add(z_2);
        let aa = sum_2.sq();
        let diff_2 = x_2.sub(z_2);
        let bb = diff_2.sq();
        let delta = aa.sub(bb);
        let sum_3 = x_3.add(z_3);
        let diff_3 = x_3.sub(z_3);
        let da = diff_3.mul(sum_2);
        let cb = sum_3.mul(diff_2);
        x_3 = da.add(cb).sq();
        z_3 = x_1.mul(da.sub(cb).sq());
        x_2 = aa.mul(bb);
        z_2 = delta.mul(aa.add(delta.mul_small(121_665)));
    }
    Fe::cswap(swap, &mut x_2, &mut x_3);
    Fe::cswap(swap, &mut z_2, &mut z_3);

    x_2.mul(z_2.invert()).to_bytes()
}

/// Peer key advertised for NIP-44 E2EE: the keypair's x-only secp256k1 public
/// key. (Legacy name: this used to be a Curve25519/X25519 derivation, which no
/// standard NIP-44 client — e.g. a NIP-07 extension — can interoperate with.
/// The `x25519` wire tags now carry this secp256k1 x-only pubkey instead.)
#[must_use]
pub fn x25519_pubkey(keys: &NostrKeypair) -> [u8; 32] {
    crate::nostr::keys::from_hex_32(&keys.pubkey_hex()).unwrap_or_default()
}

/// Validate that a 32-byte peer key is a valid secp256k1 x-only public key
/// usable for NIP-44 key agreement (not a Curve25519/X25519 key).
pub fn validate_nip44_pubkey(pubkey: &[u8; 32]) -> NetResult<()> {
    let mut encoded = [0u8; 33];
    encoded[0] = 0x02;
    encoded[1..].copy_from_slice(pubkey);
    k256::PublicKey::from_sec1_bytes(&encoded)
        .map(|_| ())
        .map_err(|err| {
            NetError::Nostr(format!(
                "invalid secp256k1 x-only NIP-44 peer pubkey (stale Curve25519 key convention?): {err}"
            ))
        })
}

/// Derive a standard NIP-44 v2 conversation key: secp256k1 ECDH (x-coordinate)
/// between `local` and the peer's x-only secp256k1 pubkey, then
/// HKDF-SHA256 extract with salt `"nip44-v2"` (matching nostr-tools / NIP-07).
#[must_use]
pub fn derive_conversation_key(local: &NostrKeypair, peer_pub: &[u8; 32]) -> [u8; 32] {
    let shared = local.secp_shared_secret_x(peer_pub).unwrap_or([0u8; 32]);
    hkdf_extract(b"nip44-v2", &shared)
}

// ---------------------------------------------------------------------------
// HMAC-SHA256, HKDF-SHA256, and ChaCha20 (RFC 2104 / 5869 / 8439)
// ---------------------------------------------------------------------------

fn hmac_sha256(key: &[u8], parts: &[&[u8]]) -> [u8; 32] {
    let mut k_block = [0u8; 64];
    if key.len() > 64 {
        let digest = Sha256::digest(key);
        k_block[..32].copy_from_slice(&digest);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }

    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5Cu8; 64];
    for i in 0..64 {
        ipad[i] ^= k_block[i];
        opad[i] ^= k_block[i];
    }

    let mut inner = Sha256::new();
    inner.update(ipad);
    for p in parts {
        inner.update(p);
    }
    let inner_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_hash);
    outer.finalize().into()
}

fn hkdf_extract(salt: &[u8], ikm: &[u8]) -> [u8; 32] {
    hmac_sha256(salt, &[ikm])
}

/// HKDF-Expand producing 76 bytes (`chacha_key(32) || chacha_nonce(12) || hmac_key(32)`).
fn derive_message_keys(
    conversation_key: &[u8; 32],
    nonce: &[u8; 32],
) -> ([u8; 32], [u8; 12], [u8; 32]) {
    let t1 = hmac_sha256(conversation_key, &[nonce, &[1u8]]);
    let t2 = hmac_sha256(conversation_key, &[&t1, nonce, &[2u8]]);
    let t3 = hmac_sha256(conversation_key, &[&t2, nonce, &[3u8]]);

    let chacha_key = t1;
    let mut chacha_nonce = [0u8; 12];
    chacha_nonce.copy_from_slice(&t2[..12]);
    let mut hmac_key = [0u8; 32];
    hmac_key[..20].copy_from_slice(&t2[12..32]);
    hmac_key[20..32].copy_from_slice(&t3[..12]);
    (chacha_key, chacha_nonce, hmac_key)
}

fn quarter_round(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    state[a] = state[a].wrapping_add(state[b]);
    state[d] = (state[d] ^ state[a]).rotate_left(16);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_left(12);
    state[a] = state[a].wrapping_add(state[b]);
    state[d] = (state[d] ^ state[a]).rotate_left(8);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_left(7);
}

fn chacha20_block(key: &[u8; 32], nonce: &[u8; 12], counter: u32) -> [u8; 64] {
    let load = |slice: &[u8]| -> u32 {
        let mut b = [0u8; 4];
        b.copy_from_slice(slice);
        u32::from_le_bytes(b)
    };
    let initial = [
        0x6170_7865,
        0x3320_646e,
        0x7962_2d32,
        0x6b20_6574,
        load(&key[0..4]),
        load(&key[4..8]),
        load(&key[8..12]),
        load(&key[12..16]),
        load(&key[16..20]),
        load(&key[20..24]),
        load(&key[24..28]),
        load(&key[28..32]),
        counter,
        load(&nonce[0..4]),
        load(&nonce[4..8]),
        load(&nonce[8..12]),
    ];
    let mut state = initial;
    for _ in 0..10 {
        quarter_round(&mut state, 0, 4, 8, 12);
        quarter_round(&mut state, 1, 5, 9, 13);
        quarter_round(&mut state, 2, 6, 10, 14);
        quarter_round(&mut state, 3, 7, 11, 15);
        quarter_round(&mut state, 0, 5, 10, 15);
        quarter_round(&mut state, 1, 6, 11, 12);
        quarter_round(&mut state, 2, 7, 8, 13);
        quarter_round(&mut state, 3, 4, 9, 14);
    }
    let mut out = [0u8; 64];
    for i in 0..16 {
        let word = state[i].wrapping_add(initial[i]).to_le_bytes();
        out[i * 4..i * 4 + 4].copy_from_slice(&word);
    }
    out
}

fn chacha20_xor(key: &[u8; 32], nonce: &[u8; 12], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    for (block_idx, chunk) in data.chunks(64).enumerate() {
        let keystream = chacha20_block(key, nonce, block_idx as u32);
        for (&b, &k) in chunk.iter().zip(keystream.iter()) {
            out.push(b ^ k);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// NIP-44 v2 Padding & Base64 Envelope
// ---------------------------------------------------------------------------

/// Compute NIP-44 v2 padded length for an unpadded plaintext length.
#[must_use]
pub fn calc_padded_len(unpadded_len: usize) -> usize {
    if unpadded_len <= 32 {
        return 32;
    }
    let next_power = 1usize << (unpadded_len - 1).bit_width();
    let chunk = if next_power <= 256 {
        32
    } else {
        next_power / 8
    };
    chunk * (((unpadded_len - 1) / chunk) + 1)
}

fn pad_plaintext(plaintext: &[u8]) -> NetResult<Vec<u8>> {
    let len = plaintext.len();
    if !(NIP44_MIN_PLAINTEXT..=NIP44_MAX_PLAINTEXT).contains(&len) {
        return Err(NetError::Nostr(format!(
            "NIP-44 plaintext length {len} outside allowed range 1..={NIP44_MAX_PLAINTEXT}"
        )));
    }
    let padded_len = calc_padded_len(len);
    let mut out = vec![0u8; 2 + padded_len];
    out[..2].copy_from_slice(&(len as u16).to_be_bytes());
    out[2..2 + len].copy_from_slice(plaintext);
    Ok(out)
}

fn unpad_plaintext(padded: &[u8]) -> NetResult<Vec<u8>> {
    if padded.len() < 34 {
        return Err(NetError::Nostr("NIP-44 padded payload too short".into()));
    }
    let unpadded_len = usize::from(u16::from_be_bytes([padded[0], padded[1]]));
    if unpadded_len == 0
        || !(NIP44_MIN_PLAINTEXT..=NIP44_MAX_PLAINTEXT).contains(&unpadded_len)
        || padded.len() != 2 + calc_padded_len(unpadded_len)
        || 2 + unpadded_len > padded.len()
    {
        return Err(NetError::Nostr("invalid NIP-44 padding length".into()));
    }
    if padded[2 + unpadded_len..].iter().any(|&byte| byte != 0) {
        return Err(NetError::Nostr(
            "invalid NIP-44 padding bytes (expected zero padding)".into(),
        ));
    }
    Ok(padded[2..2 + unpadded_len].to_vec())
}

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            u32::from(chunk[2])
        } else {
            0
        };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(char::from(TABLE[((triple >> 18) & 0x3F) as usize]));
        out.push(char::from(TABLE[((triple >> 12) & 0x3F) as usize]));
        out.push(if chunk.len() > 1 {
            char::from(TABLE[((triple >> 6) & 0x3F) as usize])
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            char::from(TABLE[(triple & 0x3F) as usize])
        } else {
            '='
        });
    }
    out
}

fn base64_decode(input: &str) -> NetResult<Vec<u8>> {
    if input.is_empty() || input.len() > NIP44_MAX_BASE64_PAYLOAD {
        return Err(NetError::Nostr(
            "invalid NIP-44 Base64 payload length".into(),
        ));
    }
    let bytes = input.as_bytes();
    let pad_count = bytes.iter().rev().take_while(|&&b| b == b'=').count();
    if pad_count > 2 {
        return Err(NetError::Nostr("invalid NIP-44 Base64 padding".into()));
    }
    let data_len = bytes.len() - pad_count;
    if data_len == 0 || data_len % 4 == 1 {
        return Err(NetError::Nostr(
            "invalid NIP-44 Base64 payload length".into(),
        ));
    }
    if pad_count > 0 {
        if !bytes.len().is_multiple_of(4) {
            return Err(NetError::Nostr("invalid NIP-44 Base64 padding".into()));
        }
        let expected_pad = (4 - data_len % 4) % 4;
        if expected_pad != pad_count {
            return Err(NetError::Nostr("invalid NIP-44 Base64 padding".into()));
        }
    }
    if bytes[..data_len].contains(&b'=') {
        return Err(NetError::Nostr(
            "invalid NIP-44 Base64 padding position".into(),
        ));
    }
    let decode_val = |b: u8| -> Option<u32> {
        match b {
            b'A'..=b'Z' => Some(u32::from(b - b'A')),
            b'a'..=b'z' => Some(u32::from(b - b'a' + 26)),
            b'0'..=b'9' => Some(u32::from(b - b'0' + 52)),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };

    let mut out = Vec::with_capacity((data_len / 4) * 3);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for &b in &bytes[..data_len] {
        let value =
            decode_val(b).ok_or_else(|| NetError::Nostr("invalid base64 character".into()))?;
        buf = (buf << 6) | value;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    if bits > 0 && (buf & ((1u32 << bits) - 1)) != 0 {
        return Err(NetError::Nostr(
            "non-canonical NIP-44 Base64 trailing bits".into(),
        ));
    }
    Ok(out)
}

fn constant_time_eq(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

/// NIP-44 v2 authenticated encryption cipher bound to a 32-byte conversation key.
#[derive(Clone)]
pub struct Nip44Cipher {
    conversation_key: [u8; 32],
}

impl std::fmt::Debug for Nip44Cipher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Nip44Cipher")
            .field("conversation_key", &"[REDACTED]")
            .finish()
    }
}

impl Nip44Cipher {
    /// Create a cipher from a pre-derived 32-byte conversation key.
    #[must_use]
    pub const fn from_conversation_key(conversation_key: [u8; 32]) -> Self {
        Self { conversation_key }
    }

    /// Derive a shared NIP-44 v2 cipher between `local` and `peer_x25519_pub`.
    #[must_use]
    pub fn between(local: &NostrKeypair, peer_x25519_pub: &[u8; 32]) -> Self {
        Self::from_conversation_key(derive_conversation_key(local, peer_x25519_pub))
    }

    /// Derive a unique 32-byte nonce from this conversation key, process-local counter,
    /// current time, and process ID.
    fn fresh_nonce(&self) -> [u8; 32] {
        let counter = NONCE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let pid = u64::from(std::process::id());
        let mut hasher = Sha256::new();
        hasher.update(self.conversation_key);
        hasher.update(counter.to_le_bytes());
        hasher.update(nanos.to_le_bytes());
        hasher.update(pid.to_le_bytes());
        hasher.finalize().into()
    }

    /// Encrypt UTF-8 `plaintext` with a fresh unique 32-byte nonce, returning Base64 NIP-44 v2 payload.
    pub fn encrypt(&self, plaintext: &str) -> NetResult<String> {
        let nonce = self.fresh_nonce();
        self.encrypt_with_nonce(plaintext, &nonce)
    }

    /// Encrypt UTF-8 `plaintext` with an explicit 32-byte `nonce`, returning Base64 NIP-44 v2 payload.
    pub fn encrypt_with_nonce(&self, plaintext: &str, nonce: &[u8; 32]) -> NetResult<String> {
        let padded = pad_plaintext(plaintext.as_bytes())?;
        let (chacha_key, chacha_nonce, hmac_key) =
            derive_message_keys(&self.conversation_key, nonce);
        let ciphertext = chacha20_xor(&chacha_key, &chacha_nonce, &padded);
        let mac = hmac_sha256(&hmac_key, &[nonce, &ciphertext]);

        let mut payload = Vec::with_capacity(1 + 32 + ciphertext.len() + 32);
        payload.push(NIP44_VERSION);
        payload.extend_from_slice(nonce);
        payload.extend_from_slice(&ciphertext);
        payload.extend_from_slice(&mac);
        Ok(base64_encode(&payload))
    }

    /// Decrypt and authenticate a Base64 NIP-44 v2 payload, returning the original UTF-8 plaintext.
    pub fn decrypt(&self, base64_payload: &str) -> NetResult<String> {
        let raw = base64_decode(base64_payload)?;
        if raw.len() < 1 + 32 + 34 + 32 {
            return Err(NetError::Nostr("NIP-44 payload too short".into()));
        }
        let max_raw = 1 + 32 + 2 + calc_padded_len(NIP44_MAX_PLAINTEXT) + 32;
        if raw.len() > max_raw {
            return Err(NetError::Nostr(
                "NIP-44 payload exceeds maximum size".into(),
            ));
        }
        if raw[0] != NIP44_VERSION {
            return Err(NetError::Nostr(format!(
                "unsupported NIP-44 version {}",
                raw[0]
            )));
        }

        let mut nonce = [0u8; 32];
        nonce.copy_from_slice(&raw[1..33]);
        let ciphertext = &raw[33..raw.len() - 32];
        let mut received_mac = [0u8; 32];
        received_mac.copy_from_slice(&raw[raw.len() - 32..]);

        let (chacha_key, chacha_nonce, hmac_key) =
            derive_message_keys(&self.conversation_key, &nonce);
        let expected_mac = hmac_sha256(&hmac_key, &[&nonce, ciphertext]);
        if !constant_time_eq(&received_mac, &expected_mac) {
            return Err(NetError::Nostr(
                "NIP-44 HMAC verification failed (wrong key or tampered ciphertext)".into(),
            ));
        }

        let padded = chacha20_xor(&chacha_key, &chacha_nonce, ciphertext);
        let plaintext = unpad_plaintext(&padded)?;
        String::from_utf8(plaintext)
            .map_err(|err| NetError::Nostr(format!("decrypted NIP-44 payload is not UTF-8: {err}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nip44_pubkey_validation_accepts_secp256k1_and_rejects_invalid_points() {
        let keys = NostrKeypair::generate_seeded(7_100);
        assert!(validate_nip44_pubkey(&x25519_pubkey(&keys)).is_ok());
        assert!(validate_nip44_pubkey(&[0xFF; 32]).is_err());
    }

    #[test]
    fn encrypt_uses_fresh_nonce_and_rejects_tampered_payload() {
        let client = NostrKeypair::generate_seeded(7_101);
        let provider = NostrKeypair::generate_seeded(7_102);
        let client_cipher = Nip44Cipher::between(&client, &x25519_pubkey(&provider));
        let provider_cipher = Nip44Cipher::between(&provider, &x25519_pubkey(&client));

        let first = client_cipher.encrypt("same").unwrap();
        let second = client_cipher.encrypt("same").unwrap();

        // Fresh unique nonces must produce distinct ciphertexts.
        assert_ne!(first, second);
        assert_eq!(provider_cipher.decrypt(&first).unwrap(), "same");
        assert_eq!(provider_cipher.decrypt(&second).unwrap(), "same");

        // Tampering with the final Base64 character must fail authentication.
        let mut tampered = first.into_bytes();
        let last = tampered.len() - 1;
        tampered[last] = if tampered[last] == b'A' { b'B' } else { b'A' };
        let tampered = String::from_utf8(tampered).unwrap();
        assert!(provider_cipher.decrypt(&tampered).is_err());

        // Non-canonical Base64 (trailing bits/padding placement) is rejected.
        assert!(base64_decode("YR==").is_err());
        assert!(base64_decode("YQ=").is_err());
        assert!(base64_decode("YWJj=AAAA").is_err());

        // Non-zero padding bytes inside an authenticated plaintext are rejected.
        let non_zero_padded = vec![
            0u8, 2, b'o', b'k', 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0,
        ];
        assert!(unpad_plaintext(&non_zero_padded).is_err());
    }
}
