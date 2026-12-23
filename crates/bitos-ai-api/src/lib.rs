//! OpenAI-compatible HTTP/SSE & WebSocket API gateway (EPIC-08).

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

#[cfg(feature = "http")]
pub mod blossom;
#[cfg(feature = "http")]
pub mod dto;
pub mod error;
#[cfg(feature = "http")]
pub mod events;
#[cfg(feature = "http")]
pub(crate) mod http_middleware;
#[cfg(feature = "http")]
pub mod marketplace;
#[cfg(feature = "http")]
pub mod metrics;
#[cfg(feature = "http")]
pub mod node;
#[cfg(feature = "http")]
pub mod payments;
#[cfg(feature = "http")]
pub mod readiness;
#[cfg(feature = "http")]
pub mod routes;
#[cfg(feature = "http")]
pub mod runtime;
#[cfg(feature = "http")]
pub mod security;
pub mod service;
#[cfg(feature = "http")]
pub mod tls;
#[cfg(feature = "http")]
pub mod ui;
#[cfg(feature = "ws")]
pub mod ws;

#[cfg(feature = "http")]
pub use blossom::{BlossomServerConfig, BlossomStore, serve_blossom};
pub use error::{ApiError, ApiResult};
#[cfg(feature = "http")]
pub use events::{
    EventBus, MARKETPLACE_EVENT_CAPACITY, MARKETPLACE_SSE_KEEPALIVE_SECS, MarketplaceEvent,
    relay_status_event,
};
#[cfg(feature = "http")]
pub use http_middleware::REQUEST_ID_HEADER;
#[cfg(feature = "http")]
pub use marketplace::{
    CancelJobBody, CompleteJobBody, DepositBody, DepositResponse, FailJobBody, JobReceiptBody,
    JobsResponse, SubmitJobBody, TickBody, TickResponse, WorkersResponse,
};
#[cfg(feature = "http")]
pub use metrics::{ActiveRequestGuard, Metrics};
#[cfg(feature = "http")]
pub use node::{
    CAPABILITY_EMBEDDING, DASHBOARD_DEV_ORIGIN, HardwareSummary, LruState, NodeLoadedModelStatus,
    NodeModelsStatus, NodeStatusHandle, NodeStatusResponse, NodeStatusSnapshot,
    RelayConnectionStatus, RelayStatusItem, RelaysStatus, WorkerGuardConfigSnapshot,
    WorkerIdleGuardState, WorkerIdleGuardStatus, WorkerRuntimeStatsSnapshot, sanitize_public_npub,
};
#[cfg(feature = "http")]
pub use payments::{PaymentsLedgerResponse, PaymentsLedgerSummary};
#[cfg(feature = "http")]
pub use readiness::{Readiness, ReadinessHandle};
#[cfg(feature = "http")]
pub use routes::{
    AppState, build_router, build_router_with_security, serve,
    serve_listener_with_security_and_shutdown, serve_with_security,
    serve_with_security_and_shutdown, shutdown_signal,
};
#[cfg(feature = "http")]
pub use runtime::{LoadedModelStatus, ModelLoader, ModelRuntime, ModelRuntimeStatus};
#[cfg(feature = "http")]
pub use security::{
    ApiScope, KIND_NIP98_HTTP_AUTH, NamedApiKey, RateLimiter, SecurityConfig, SecurityState,
};
pub use service::{InferenceService, LocalInferenceService, ServiceChatMessage};
#[cfg(feature = "http")]
pub use tls::{
    TlsConfig, TlsListener, serve_tls, serve_tls_with_security,
    serve_tls_with_security_and_shutdown,
};
#[cfg(feature = "ws")]
pub use ws::{WsClientMessage, WsServerMessage, drive_ws_session, ws_chat_handler};

/// Configuration for the HTTP/SSE & WebSocket API server.
#[derive(Debug, Clone)]
pub struct ApiServerConfig {
    pub bind_addr: String,
    pub enable_ws: bool,
    pub enable_nip98_auth: bool,
}
