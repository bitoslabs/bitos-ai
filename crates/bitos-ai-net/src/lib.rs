//! Decentralized networking: Nostr control plane (NIP-90 DVM), QUIC P2P data plane, LAN mDNS, and Idle-Compute Worker (EPIC-09 & EPIC-10).

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

pub mod error;
pub mod marketplace;
pub mod nostr;
pub mod p2p;
#[cfg(feature = "nostr")]
pub mod services;
pub mod worker;

pub use error::{NetError, NetResult};
