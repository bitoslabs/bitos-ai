//! OpenAI-compatible HTTP/SSE & WebSocket API gateway (EPIC-08).

#[derive(Debug, Clone)]
pub struct ApiServerConfig {
    pub bind_addr: String,
    pub enable_ws: bool,
    pub enable_nip98_auth: bool,
}
