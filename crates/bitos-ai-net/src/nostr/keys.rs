//! Nostr NIP-19 key management (`npub` / `nsec` Bech32) with secret redaction (T-09.1 / Rule #13).

use std::fmt;

use bitos_ai_core::{NodeId, SeededRng};
use k256::schnorr::{Signature as SchnorrSignature, SigningKey, VerifyingKey};
use sha2::{Digest, Sha256};

use crate::error::{NetError, NetResult};

const BECH32_CHARSET: &[u8; 32] = b"qpzry9x8gf2tvdw0s3jn54khce6mua7l";

fn bech32_polymod(values: &[u8]) -> u32 {
    const GEN: [u32; 5] = [
        0x3b6a_57b2,
        0x2650_8e6d,
        0x1ea1_19fa,
        0x3d42_33dd,
        0x2a14_62b3,
    ];
    let mut chk = 1u32;
    for &v in values {
        let top = chk >> 25;
        chk = ((chk & 0x01ff_ffff) << 5) ^ u32::from(v);
        for (i, &g) in GEN.iter().enumerate() {
            if (top >> i) & 1 != 0 {
                chk ^= g;
            }
        }
    }
    chk
}

fn hrp_expand(hrp: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(hrp.len() * 2 + 1);
    for b in hrp.bytes() {
        out.push(b >> 5);
    }
    out.push(0);
    for b in hrp.bytes() {
        out.push(b & 31);
    }
    out
}

fn convert_bits(data: &[u8], from_bits: u32, to_bits: u32, pad: bool) -> NetResult<Vec<u8>> {
    let mut acc = 0u32;
    let mut bits = 0u32;
    let maxv = (1u32 << to_bits) - 1;
    let mut out = Vec::new();

    for &val in data {
        let v = u32::from(val);
        if (v >> from_bits) != 0 {
            return Err(NetError::Nostr("invalid bit-group value in bech32".into()));
        }
        acc = (acc << from_bits) | v;
        bits += from_bits;
        while bits >= to_bits {
            bits -= to_bits;
            out.push(((acc >> bits) & maxv) as u8);
        }
    }

    if pad {
        if bits > 0 {
            out.push(((acc << (to_bits - bits)) & maxv) as u8);
        }
    } else if bits >= from_bits || ((acc << (to_bits - bits)) & maxv) != 0 {
        return Err(NetError::Nostr("invalid bech32 padding".into()));
    }

    Ok(out)
}

fn encode_bech32(hrp: &str, data32: &[u8; 32]) -> NetResult<String> {
    let data5 = convert_bits(data32, 8, 5, true)?;
    let mut combined = hrp_expand(hrp);
    combined.extend_from_slice(&data5);
    combined.extend_from_slice(&[0u8; 6]);
    let polymod = bech32_polymod(&combined) ^ 1;

    let mut out = String::with_capacity(hrp.len() + 1 + data5.len() + 6);
    out.push_str(hrp);
    out.push('1');
    for &d in &data5 {
        out.push(char::from(BECH32_CHARSET[d as usize]));
    }
    for i in 0..6 {
        let idx = ((polymod >> (5 * (5 - i))) & 31) as usize;
        out.push(char::from(BECH32_CHARSET[idx]));
    }
    Ok(out)
}

fn decode_bech32(expected_hrp: &str, encoded: &str) -> NetResult<[u8; 32]> {
    let lower = encoded.to_ascii_lowercase();
    let (hrp, rest) = lower
        .rsplit_once('1')
        .ok_or_else(|| NetError::Nostr(format!("missing bech32 separator in `{expected_hrp}`")))?;
    if hrp != expected_hrp {
        return Err(NetError::Nostr(format!(
            "bech32 HRP mismatch: expected `{expected_hrp}`, got `{hrp}`"
        )));
    }
    if rest.len() < 7 {
        return Err(NetError::Nostr("bech32 payload too short".into()));
    }

    let mut vals = Vec::with_capacity(rest.len());
    for ch in rest.bytes() {
        let pos = BECH32_CHARSET
            .iter()
            .position(|&c| c == ch)
            .ok_or_else(|| NetError::Nostr("invalid character in bech32 string".into()))?;
        vals.push(pos as u8);
    }

    let mut check_buf = hrp_expand(hrp);
    check_buf.extend_from_slice(&vals);
    if bech32_polymod(&check_buf) != 1 {
        return Err(NetError::Nostr("invalid bech32 checksum".into()));
    }

    let data8 = convert_bits(&vals[..vals.len() - 6], 5, 8, false)?;
    if data8.len() != 32 {
        return Err(NetError::Nostr(format!(
            "expected 32-byte NIP-19 key, got {} bytes",
            data8.len()
        )));
    }
    let mut out = [0u8; 32];
    out.copy_from_slice(&data8);
    Ok(out)
}

/// Encode bytes as lowercase hex.
#[must_use]
pub fn to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Decode a 64-character lowercase/uppercase hex string into `[u8; 32]`.
pub fn from_hex_32(hex: &str) -> NetResult<[u8; 32]> {
    if hex.len() != 64 {
        return Err(NetError::Nostr(format!(
            "expected 64 hex chars, got {}",
            hex.len()
        )));
    }
    let mut out = [0u8; 32];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16)
            .map_err(|err| NetError::Nostr(format!("invalid hex byte at {i}: {err}")))?;
    }
    Ok(out)
}

fn from_hex_64(hex: &str) -> NetResult<[u8; 64]> {
    if hex.len() != 128 {
        return Err(NetError::Nostr(format!(
            "expected 128 hex chars, got {}",
            hex.len()
        )));
    }
    let mut out = [0u8; 64];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16)
            .map_err(|err| NetError::Nostr(format!("invalid hex byte at {i}: {err}")))?;
    }
    Ok(out)
}

fn signing_key_from_secret(secret: &[u8; 32]) -> SigningKey {
    if let Ok(key) = SigningKey::from_bytes(secret) {
        return key;
    }
    let mut counter = 0u64;
    loop {
        let mut hasher = Sha256::new();
        hasher.update(b"bitos-nostr-secp256k1-fallback-v1");
        hasher.update(secret);
        hasher.update(counter.to_le_bytes());
        let digest = hasher.finalize();
        if let Ok(key) = SigningKey::from_bytes(&digest) {
            return key;
        }
        counter = counter.wrapping_add(1);
    }
}

/// Verify a NIP-01 BIP340 Schnorr signature (`sig` hex) over an event ID (`id` hex) for `pubkey` hex.
#[must_use]
pub fn verify_event_signature(pubkey_hex: &str, event_id_hex: &str, sig_hex: &str) -> bool {
    let Ok(pubkey_bytes) = from_hex_32(pubkey_hex) else {
        return false;
    };
    let Ok(id_bytes) = from_hex_32(event_id_hex) else {
        return false;
    };
    let Ok(sig_bytes) = from_hex_64(sig_hex) else {
        return false;
    };
    let Ok(verifying_key) = VerifyingKey::from_bytes(&pubkey_bytes) else {
        return false;
    };
    let Ok(signature) = SchnorrSignature::try_from(sig_bytes.as_slice()) else {
        return false;
    };
    verifying_key.verify_raw(&id_bytes, &signature).is_ok()
}

/// Nostr identity keypair (`npub` / `nsec`).
///
/// Rule #13: `Debug` implementation strictly redacts `secret_key` so private keys
/// are never leaked to logs.
#[derive(Clone, PartialEq, Eq)]
pub struct NostrKeypair {
    secret_key: [u8; 32],
    public_key: [u8; 32],
}

impl fmt::Debug for NostrKeypair {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NostrKeypair")
            .field("public_key", &self.pubkey_hex())
            .field("secret_key", &"[REDACTED]")
            .finish()
    }
}

impl NostrKeypair {
    /// Derive a keypair from a 32-byte secret key (BIP340 x-only public key).
    #[must_use]
    pub fn from_secret_bytes(secret_key: [u8; 32]) -> Self {
        let signing_key = signing_key_from_secret(&secret_key);
        let public_key: [u8; 32] = signing_key.verifying_key().to_bytes().into();
        Self {
            secret_key,
            public_key,
        }
    }

    /// Deterministically generate a keypair from an explicit seed (for reproducible tests).
    #[must_use]
    pub fn generate_seeded(seed: u64) -> Self {
        let mut rng = SeededRng::new(seed);
        let mut secret = [0u8; 32];
        for chunk in secret.as_chunks_mut::<8>().0 {
            *chunk = rng.next_u64().to_le_bytes();
        }
        Self::from_secret_bytes(secret)
    }

    /// Parse a keypair from a NIP-19 Bech32 `nsec1...` string.
    pub fn from_nsec(nsec: &str) -> NetResult<Self> {
        let secret = decode_bech32("nsec", nsec)?;
        Ok(Self::from_secret_bytes(secret))
    }

    /// Decode a NIP-19 Bech32 `npub1...` string into its 32-byte public key.
    pub fn decode_npub(npub: &str) -> NetResult<[u8; 32]> {
        decode_bech32("npub", npub)
    }

    /// 32-byte secret key material (internal crate use for NIP-44 E2EE key agreement).
    #[must_use]
    pub(crate) const fn secret_bytes(&self) -> &[u8; 32] {
        &self.secret_key
    }

    /// Standard NIP-44 secp256k1 ECDH shared secret (x-coordinate) with a peer
    /// identified by its x-only public key. Uses the same signing scalar that
    /// produced [`Self::pubkey_hex`], so any NIP-07/44 client can interoperate.
    #[must_use]
    pub fn secp_shared_secret_x(&self, peer_xonly: &[u8; 32]) -> Option<[u8; 32]> {
        let signing_key = signing_key_from_secret(&self.secret_key);
        let mut encoded = [0u8; 33];
        encoded[0] = 0x02;
        encoded[1..].copy_from_slice(peer_xonly);
        let peer = k256::PublicKey::from_sec1_bytes(&encoded).ok()?;
        let shared = k256::ecdh::diffie_hellman(*signing_key.as_nonzero_scalar(), peer.as_affine());
        let mut out = [0u8; 32];
        out.copy_from_slice(shared.raw_secret_bytes().as_slice());
        Some(out)
    }

    /// 32-byte public key as [`NodeId`].
    #[must_use]
    pub const fn node_id(&self) -> NodeId {
        NodeId(self.public_key)
    }

    /// 64-character lowercase hex public key (used in NIP-01 `pubkey` fields).
    #[must_use]
    pub fn pubkey_hex(&self) -> String {
        to_hex(&self.public_key)
    }

    /// NIP-19 Bech32 `npub1...` representation.
    pub fn npub(&self) -> NetResult<String> {
        encode_bech32("npub", &self.public_key)
    }

    /// NIP-19 Bech32 `nsec1...` representation (handle with care — never log!).
    pub fn nsec(&self) -> NetResult<String> {
        encode_bech32("nsec", &self.secret_key)
    }

    /// Compute a deterministic BIP340 Schnorr signature over a 32-byte event ID hex string.
    #[must_use]
    pub fn sign_event_id(&self, event_id_hex: &str) -> String {
        let Ok(event_id) = from_hex_32(event_id_hex) else {
            return "00".repeat(64);
        };
        let signing_key = signing_key_from_secret(&self.secret_key);
        let Ok(signature) = signing_key.sign_raw(&event_id, &[0u8; 32]) else {
            return "00".repeat(64);
        };
        to_hex(&signature.to_bytes())
    }
}
