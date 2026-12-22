//! Multimodal and general service worker plugins (EPIC-16).
//!
//! Each module defines a Nostr/Blossom wire contract (`kind: 31990` capabilities,
//! `kind: 5000` requests, `kind: 7000` progress, `kind: 6000` results) plus an
//! in-process reference worker for tests.

pub mod common;
pub mod embedding;
pub mod file_transform;
pub mod image_gen;
pub mod ocr;
pub mod scrape;
pub mod transcribe;

pub use common::{
    INPUT_SHA256_ALIASES, PARAM_INPUT_SHA256, ServiceAdvertisement, ServiceResultEvent,
    build_service_request_event, build_service_result_event, fetch_verified_blob, is_sha256_hex,
    parse_service_request, parse_service_result, put_blob_verified, request_input_sha256,
    validate_sha256_hex,
};
