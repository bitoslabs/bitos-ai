//! Exact (SHA-256) and fuzzy (**MinHash LSH**) dataset deduplication (T-05.4).
//!
//! Uses character 5-gram shingling so near-duplicate detection works equally well on
//! English, Thai, and Lao (where words are not space-delimited).

use std::collections::{HashMap, HashSet};

use sha2::{Digest, Sha256};

const NUM_PERM: usize = 64;
const NUM_BANDS: usize = 16;
const ROWS_PER_BAND: usize = NUM_PERM / NUM_BANDS; // 4
const SHINGLE_CHARS: usize = 5;

/// Deduplication statistics summary.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DedupStats {
    pub total_seen: usize,
    pub kept: usize,
    pub exact_duplicates: usize,
    pub near_duplicates: usize,
}

/// Deterministic FNV-1a 64-bit hash for a shingle slice.
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

/// Deterministic universal hash coefficients `(a, b)` for MinHash permutations.
fn perm_coeffs() -> [(u64, u64); NUM_PERM] {
    let mut coeffs = [(0u64, 0u64); NUM_PERM];
    let mut state = 0x517c_c1b7_2722_0a95u64;
    let mut next = || -> u64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for slot in &mut coeffs {
        // Ensure `a` is odd so multiplication is bijective mod 2^64.
        *slot = (next() | 1, next());
    }
    coeffs
}

/// Compute a 64-permutation MinHash signature over character 5-gram shingles.
fn compute_minhash(text: &str, coeffs: &[(u64, u64); NUM_PERM]) -> [u64; NUM_PERM] {
    let chars: Vec<char> = text.chars().collect();
    let mut sig = [u64::MAX; NUM_PERM];

    if chars.is_empty() {
        return sig;
    }

    let mut shingle_buf = String::with_capacity(SHINGLE_CHARS * 4);
    let mut update_shingle = |s: &str| {
        let h = fnv1a_64(s.as_bytes());
        for (i, &(a, b)) in coeffs.iter().enumerate() {
            let v = a.wrapping_mul(h).wrapping_add(b);
            if v < sig[i] {
                sig[i] = v;
            }
        }
    };

    if chars.len() <= SHINGLE_CHARS {
        update_shingle(text);
    } else {
        for window in chars.windows(SHINGLE_CHARS) {
            shingle_buf.clear();
            for &ch in window {
                shingle_buf.push(ch);
            }
            update_shingle(&shingle_buf);
        }
    }

    sig
}

fn estimate_jaccard(a: &[u64; NUM_PERM], b: &[u64; NUM_PERM]) -> f32 {
    let matches = a.iter().zip(b.iter()).filter(|(x, y)| x == y).count();
    (matches as f32) / (NUM_PERM as f32)
}

/// Combined Exact (SHA-256) + Fuzzy (MinHash LSH) document deduplicator.
pub struct Deduplicator {
    threshold: f32,
    coeffs: [(u64, u64); NUM_PERM],
    exact_seen: HashSet<[u8; 32]>,
    signatures: Vec<[u64; NUM_PERM]>,
    bands: Vec<HashMap<[u64; ROWS_PER_BAND], Vec<usize>>>,
}

impl Deduplicator {
    /// Create a new [`Deduplicator`] eliminating exact duplicates and fuzzy matches
    /// with estimated Jaccard similarity `>= threshold` (e.g., `0.85`).
    #[must_use]
    pub fn new(threshold: f32) -> Self {
        let bands = (0..NUM_BANDS).map(|_| HashMap::new()).collect();
        let threshold = if threshold.is_finite() {
            threshold.clamp(0.1, 1.0)
        } else {
            0.85
        };
        Self {
            threshold,
            coeffs: perm_coeffs(),
            exact_seen: HashSet::new(),
            signatures: Vec::new(),
            bands,
        }
    }

    /// Deduplicate a stream of documents, returning unique documents and [`DedupStats`].
    pub fn deduplicate<I>(&mut self, docs: I) -> (Vec<String>, DedupStats)
    where
        I: IntoIterator<Item = String>,
    {
        let mut kept = Vec::new();
        let mut stats = DedupStats::default();

        for doc in docs {
            stats.total_seen += 1;

            // 1. Exact SHA-256 check (record only accepted documents so rejected
            // near-duplicates do not distort exact-duplicate statistics).
            let digest: [u8; 32] = Sha256::digest(doc.as_bytes()).into();
            if self.exact_seen.contains(&digest) {
                stats.exact_duplicates += 1;
                continue;
            }

            // 2. MinHash LSH candidate lookup + Jaccard verification.
            let sig = compute_minhash(&doc, &self.coeffs);
            let mut is_near_dup = false;

            'band_loop: for (band_idx, band_map) in self.bands.iter().enumerate() {
                let start = band_idx * ROWS_PER_BAND;
                let key = [sig[start], sig[start + 1], sig[start + 2], sig[start + 3]];
                if let Some(candidates) = band_map.get(&key) {
                    for &cand_idx in candidates {
                        if estimate_jaccard(&sig, &self.signatures[cand_idx]) >= self.threshold {
                            is_near_dup = true;
                            break 'band_loop;
                        }
                    }
                }
            }

            if is_near_dup {
                stats.near_duplicates += 1;
                continue;
            }

            self.exact_seen.insert(digest);
            let doc_idx = self.signatures.len();
            self.signatures.push(sig);
            for (band_idx, band_map) in self.bands.iter_mut().enumerate() {
                let start = band_idx * ROWS_PER_BAND;
                let key = [sig[start], sig[start + 1], sig[start + 2], sig[start + 3]];
                band_map.entry(key).or_default().push(doc_idx);
            }

            stats.kept += 1;
            kept.push(doc);
        }

        (kept, stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eliminates_exact_and_fuzzy_near_duplicates_across_en_th_lao() {
        let mut dedup = Deduplicator::new(0.85);
        let docs = vec![
            // Base English doc
            "BitOS Intelligence is an open local-first native Rust AI infrastructure with Nostr and QUIC P2P.".to_owned(),
            // Exact duplicate
            "BitOS Intelligence is an open local-first native Rust AI infrastructure with Nostr and QUIC P2P.".to_owned(),
            // Fuzzy near-duplicate (>85% identical, 1 word changed at end)
            "BitOS Intelligence is an open local-first native Rust AI infrastructure with Nostr and QUIC P2P!".to_owned(),
            // Base Lao doc
            "ສະບາຍດີ ພາສາລາວ ປັນຍາປະດິດແບບກະຈາຍສູນສຳລັບທຸກຄົນໃນໂລກ ພັດທະນາດ້ວຍພາສາ Rust".to_owned(),
            // Fuzzy near-duplicate Lao doc (tiny punctuation tweak)
            "ສະບາຍດີ ພາສາລາວ ປັນຍາປະດິດແບບກະຈາຍສູນສຳລັບທຸກຄົນໃນໂລກ ພັດທະນາດ້ວຍພາສາ Rust!".to_owned(),
            // Distinct Thai doc
            "สวัสดีครับ ยินดีต้อนรับสู่ระบบปัญญาประดิษฐ์โอเพนซอร์สที่ทำงานบนเครื่องของคุณเอง".to_owned(),
        ];

        let (kept, stats) = dedup.deduplicate(docs);
        assert_eq!(stats.total_seen, 6);
        assert_eq!(stats.exact_duplicates, 1);
        assert_eq!(stats.near_duplicates, 2);
        assert_eq!(stats.kept, 3);
        assert_eq!(kept.len(), 3);
    }
}
