//! Sandboxed `scrape` service worker contract, SSRF guard, and HTML cleaning (T-16.5).
//!
//! Wire contract:
//! - `kind: 31990` capability advertisement (`service: scrape`, `per_request` pricing).
//! - `kind: 5000` request whose `i` payload is the target URL and optional params
//!   `format=markdown|md|json` and `ssrf_guard=true`.
//! - `kind: 6000` result whose content is clean Markdown/JSON, with `x` SHA-256 of
//!   the content and `m` MIME type (`text/markdown` or `application/json`).
//!
//! All URLs are validated by [`ScrapeGuard`] before a [`ScrapeFetcher`] is invoked:
//! only `http`/`https`, no userinfo, host allow/deny policy, and every resolved IP
//! (and literal IP) must be public — blocking loopback, RFC1918, CGNAT, link-local
//! cloud metadata, documentation, multicast, and reserved ranges.

use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, ToSocketAddrs};

use crate::error::{NetError, NetResult};
use crate::marketplace::types::{PricingUnit, SERVICE_SCRAPE, ServiceMode, ServicePricing};
use crate::nostr::blossom::sha256_hex;
use crate::nostr::dvm::DvmTextRequest;
use crate::nostr::event::NostrEvent;
use crate::nostr::keys::NostrKeypair;
use crate::services::common::{
    ServiceAdvertisement, build_service_request_event, build_service_result_event,
    parse_service_request,
};

/// Default maximum fetched response size (2 MB).
pub const DEFAULT_MAX_RESPONSE_BYTES: usize = 2_000_000;
/// Hard upper bound accepted by [`ScrapePolicy::validate`] (16 MB).
pub const MAX_ALLOWED_RESPONSE_BYTES: usize = 16_000_000;
/// Default fetch timeout advertised to sidecar implementations (10 seconds).
pub const DEFAULT_TIMEOUT_MS: u64 = 10_000;
/// Hard upper bound accepted for `timeout_ms` (60 seconds).
pub const MAX_ALLOWED_TIMEOUT_MS: u64 = 60_000;
/// Default maximum redirect count (3).
pub const DEFAULT_MAX_REDIRECTS: u8 = 3;
/// Hard upper bound accepted for `max_redirects` (10).
pub const MAX_ALLOWED_REDIRECTS: u8 = 10;
/// Default advertised price for `service: scrape` in millisatoshis per request.
pub const DEFAULT_SCRAPE_PRICE_MSATS: u64 = 3_000;

/// Security and resource policy enforced for every scrape request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScrapePolicy {
    /// Maximum response body size in bytes.
    pub max_response_bytes: usize,
    /// Fetch timeout in milliseconds (honored by the fetcher/sidecar).
    pub timeout_ms: u64,
    /// Maximum redirects followed (honored by the fetcher/sidecar).
    pub max_redirects: u8,
    /// Allowed hosts (`example.com` exact or `*.example.com` suffix); empty allows any.
    pub allowed_hosts: Vec<String>,
    /// Denied hosts (`example.com` exact or `*.example.com` suffix); takes precedence.
    pub denied_hosts: Vec<String>,
    /// Reject loopback/private/link-local/reserved IPs and local/metadata hostnames.
    pub block_private_ips: bool,
}

impl Default for ScrapePolicy {
    fn default() -> Self {
        Self::strict()
    }
}

impl ScrapePolicy {
    /// Strict default policy: SSRF blocking enabled and conservative caps.
    #[must_use]
    pub const fn strict() -> Self {
        Self {
            max_response_bytes: DEFAULT_MAX_RESPONSE_BYTES,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            max_redirects: DEFAULT_MAX_REDIRECTS,
            allowed_hosts: Vec::new(),
            denied_hosts: Vec::new(),
            block_private_ips: true,
        }
    }

    /// Validate policy limits and host patterns.
    pub fn validate(&self) -> NetResult<()> {
        if self.max_response_bytes == 0 {
            return Err(NetError::Marketplace(
                "scrape policy max_response_bytes must be greater than zero".into(),
            ));
        }
        if self.max_response_bytes > MAX_ALLOWED_RESPONSE_BYTES {
            return Err(NetError::Marketplace(format!(
                "scrape policy max_response_bytes {} exceeds hard cap {MAX_ALLOWED_RESPONSE_BYTES}",
                self.max_response_bytes
            )));
        }
        if self.timeout_ms == 0 {
            return Err(NetError::Marketplace(
                "scrape policy timeout_ms must be greater than zero".into(),
            ));
        }
        if self.timeout_ms > MAX_ALLOWED_TIMEOUT_MS {
            return Err(NetError::Marketplace(format!(
                "scrape policy timeout_ms {} exceeds hard cap {MAX_ALLOWED_TIMEOUT_MS}",
                self.timeout_ms
            )));
        }
        if self.max_redirects > MAX_ALLOWED_REDIRECTS {
            return Err(NetError::Marketplace(format!(
                "scrape policy max_redirects {} exceeds hard cap {MAX_ALLOWED_REDIRECTS}",
                self.max_redirects
            )));
        }
        for pattern in self.allowed_hosts.iter().chain(self.denied_hosts.iter()) {
            validate_host_pattern(pattern)?;
        }
        Ok(())
    }
}

fn validate_host_pattern(pattern: &str) -> NetResult<()> {
    let normalized = normalize_host_pattern(pattern);
    if normalized.is_empty() {
        return Err(NetError::Marketplace(
            "scrape policy host pattern must not be empty".into(),
        ));
    }
    if normalized.chars().any(char::is_whitespace) {
        return Err(NetError::Marketplace(format!(
            "scrape policy host pattern `{pattern}` must not contain whitespace"
        )));
    }
    let core = normalized.strip_prefix("*.").unwrap_or(&normalized);
    if core.is_empty()
        || core == "*"
        || core.starts_with('.')
        || core.contains('*')
        || core.contains('/')
        || core.contains(':')
    {
        return Err(NetError::Marketplace(format!(
            "scrape policy host pattern `{pattern}` is invalid (expected `host` or `*.domain`)"
        )));
    }
    Ok(())
}

fn normalize_host_pattern(pattern: &str) -> String {
    pattern.trim().trim_end_matches('.').to_ascii_lowercase()
}

fn host_matches_pattern(host: &str, pattern: &str) -> bool {
    let pattern = normalize_host_pattern(pattern);
    if pattern.is_empty() {
        return false;
    }
    if let Some(suffix) = pattern.strip_prefix("*.") {
        return host.len() > suffix.len() + 1
            && host.ends_with(suffix)
            && host.as_bytes().get(host.len() - suffix.len() - 1) == Some(&b'.');
    }
    host == pattern
}

fn host_matches_list(host: &str, patterns: &[String]) -> bool {
    patterns
        .iter()
        .any(|pattern| host_matches_pattern(host, pattern))
}

/// Return `true` when `ip` is a private, loopback, link-local, metadata, reserved,
/// documentation, multicast, or otherwise non-public address that SSRF guards must block.
#[must_use]
pub fn is_blocked_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(ipv4) => is_blocked_ipv4(ipv4),
        IpAddr::V6(ipv6) => is_blocked_ipv6(ipv6),
    }
}

fn is_blocked_ipv4(ip: Ipv4Addr) -> bool {
    let [a, b, c, _d] = ip.octets();
    matches!(
        (a, b, c),
        (0 | 10 | 127, _, _)
            | (100, 64..=127, _)
            | (169, 254, _)
            | (172, 16..=31, _)
            | (192, 0, 0 | 2)
            | (192, 88, 99)
            | (192, 168, _)
            | (198, 51, 100)
            | (203, 0, 113)
    ) || (a == 198 && (b == 18 || b == 19))
        || (224..=239).contains(&a)
        || a >= 240
}

fn is_blocked_ipv6(ip: Ipv6Addr) -> bool {
    if let Some(mapped) = ip.to_ipv4_mapped() {
        return is_blocked_ipv4(mapped);
    }
    if ip.is_unspecified() || ip.is_loopback() {
        return true;
    }
    let segments = ip.segments();
    let embedded_v4 = |high: u16, low: u16| {
        Ipv4Addr::new((high >> 8) as u8, high as u8, (low >> 8) as u8, low as u8)
    };
    // Deprecated IPv4-compatible `::/96` addresses.
    if segments[..6].iter().all(|&segment| segment == 0) {
        return is_blocked_ipv4(embedded_v4(segments[6], segments[7]));
    }
    // IPv4-translated `::ffff:0:0/96` addresses.
    if segments[..4].iter().all(|&segment| segment == 0)
        && segments[4] == 0xffff
        && segments[5] == 0
    {
        return is_blocked_ipv4(embedded_v4(segments[6], segments[7]));
    }
    // NAT64 well-known prefix `64:ff9b::/96`.
    if segments[0] == 0x0064
        && segments[1] == 0xff9b
        && segments[2..6].iter().all(|&segment| segment == 0)
    {
        return is_blocked_ipv4(embedded_v4(segments[6], segments[7]));
    }
    // 6to4 `2002::/16` embeds an IPv4 address in segments 1 and 2.
    if segments[0] == 0x2002 {
        return is_blocked_ipv4(embedded_v4(segments[1], segments[2]));
    }
    let first = segments[0];
    // Unique local `fc00::/7` and deprecated site-local `fec0::/10`.
    if (first & 0xfe00) == 0xfc00 || (first & 0xffc0) == 0xfec0 {
        return true;
    }
    // Link-local `fe80::/10`.
    if (first & 0xffc0) == 0xfe80 {
        return true;
    }
    // Multicast `ff00::/8`.
    if (first & 0xff00) == 0xff00 {
        return true;
    }
    // Documentation `2001:db8::/32`.
    if first == 0x2001 && segments[1] == 0x0db8 {
        return true;
    }
    // Discard-only `100::/64`.
    if first == 0x0100 && segments[1..4].iter().all(|&segment| segment == 0) {
        return true;
    }
    false
}

/// DNS resolver abstraction used by [`ScrapeGuard`] (injectable for tests/offline use).
pub trait HostResolver: Send + Sync {
    /// Resolve `host` for `port` into all candidate IP addresses.
    fn resolve(&self, host: &str, port: u16) -> NetResult<Vec<IpAddr>>;
}

/// Resolver backed by the operating system's `getaddrinfo` (`ToSocketAddrs`).
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemHostResolver;

impl HostResolver for SystemHostResolver {
    fn resolve(&self, host: &str, port: u16) -> NetResult<Vec<IpAddr>> {
        let mut ips: Vec<IpAddr> = (host, port)
            .to_socket_addrs()
            .map_err(|err| {
                NetError::P2p(format!("DNS resolution failed for host `{host}`: {err}"))
            })?
            .map(|addr| addr.ip())
            .collect();
        ips.sort();
        ips.dedup();
        if ips.is_empty() {
            return Err(NetError::P2p(format!(
                "host `{host}` resolved to no IP addresses"
            )));
        }
        Ok(ips)
    }
}

/// Validated scrape target URL. Only constructible via [`ScrapeGuard::validate_url`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedUrl {
    /// Original URL string as supplied by the caller.
    pub raw: String,
    /// Lowercased scheme (`http` or `https`).
    pub scheme: String,
    /// Lowercased host without brackets (canonical IP string for literal IPs).
    pub host: String,
    /// Explicit or default port (80 for HTTP, 443 for HTTPS).
    pub port: u16,
    /// Path and query string (fragment stripped; defaults to `/`).
    pub path_and_query: String,
    /// Literal IP or all DNS-resolved IPs that passed the SSRF guard.
    pub resolved_ips: Vec<IpAddr>,
}

impl ValidatedUrl {
    /// Reconstruct the normalized `host:port` authority (bracketing IPv6 literals).
    #[must_use]
    pub fn authority(&self) -> String {
        if self.host.contains(':') {
            format!("[{}]:{}", self.host, self.port)
        } else {
            format!("{}:{}", self.host, self.port)
        }
    }

    /// Reconstruct a normalized absolute URL string.
    #[must_use]
    pub fn normalized_url(&self) -> String {
        format!(
            "{}://{}{}",
            self.scheme,
            self.authority(),
            self.path_and_query
        )
    }
}

/// Pure, deterministic SSRF/URL guard enforcing [`ScrapePolicy`].
#[derive(Debug, Clone)]
pub struct ScrapeGuard {
    policy: ScrapePolicy,
}

impl ScrapeGuard {
    /// Create a guard for `policy` (validated on each [`Self::validate_url`] call).
    #[must_use]
    pub fn new(policy: ScrapePolicy) -> Self {
        Self { policy }
    }

    /// Borrow the underlying policy.
    #[must_use]
    pub const fn policy(&self) -> &ScrapePolicy {
        &self.policy
    }

    /// Validate and resolve `raw` without performing any network fetch.
    ///
    /// Rejects non-HTTP schemes, userinfo, whitespace/control characters, backslashes,
    /// invalid hosts/ports, always-blocked local/metadata hostnames, host policy
    /// allow/deny rules, literal private IPs, and DNS answers containing any blocked IP
    /// (including DNS-rebinding multi-answer responses). Resolution failures fail closed
    /// when `block_private_ips` is enabled.
    pub fn validate_url(&self, raw: &str, resolver: &dyn HostResolver) -> NetResult<ValidatedUrl> {
        self.policy.validate()?;
        let parts = parse_url_parts(raw)?;
        let host = parts.host;

        if self.policy.block_private_ips && is_always_blocked_host(&host) {
            return Err(reject_url(format!(
                "host `{host}` is always blocked (loopback/metadata endpoint)"
            )));
        }
        if host_matches_list(&host, &self.policy.denied_hosts) {
            return Err(reject_url(format!("host `{host}` is denied by policy")));
        }
        if !self.policy.allowed_hosts.is_empty()
            && !host_matches_list(&host, &self.policy.allowed_hosts)
        {
            return Err(reject_url(format!(
                "host `{host}` is not in the scrape allowlist"
            )));
        }

        let resolved_ips = if let Some(ip) = parts.literal_ip {
            if self.policy.block_private_ips && is_blocked_ip(ip) {
                return Err(reject_url(format!(
                    "host `{host}` is a blocked private/reserved IP `{ip}`"
                )));
            }
            vec![ip]
        } else if self.policy.block_private_ips {
            let ips = resolver.resolve(&host, parts.port).map_err(|err| {
                reject_url(format!("DNS resolution failed for host `{host}`: {err}"))
            })?;
            if ips.is_empty() {
                return Err(reject_url(format!(
                    "host `{host}` resolved to no IP addresses"
                )));
            }
            for ip in &ips {
                if is_blocked_ip(*ip) {
                    return Err(reject_url(format!(
                        "host `{host}` resolved to blocked IP `{ip}`"
                    )));
                }
            }
            ips
        } else {
            resolver.resolve(&host, parts.port).unwrap_or_default()
        };

        Ok(ValidatedUrl {
            raw: raw.to_owned(),
            scheme: parts.scheme,
            host,
            port: parts.port,
            path_and_query: parts.path_and_query,
            resolved_ips,
        })
    }
}

fn reject_url(message: impl Into<String>) -> NetError {
    NetError::P2p(format!("scrape URL rejected: {}", message.into()))
}

const ALWAYS_BLOCKED_HOSTS: [&str; 9] = [
    "localhost",
    "localhost.localdomain",
    "ip6-localhost",
    "ip6-loopback",
    "metadata",
    "metadata.google.internal",
    "metadata.goog",
    "instance-data",
    "instance-data.ec2.internal",
];

fn is_always_blocked_host(host: &str) -> bool {
    host == "localhost" || host.ends_with(".localhost") || ALWAYS_BLOCKED_HOSTS.contains(&host)
}

struct ParsedUrlParts {
    scheme: String,
    host: String,
    port: u16,
    path_and_query: String,
    literal_ip: Option<IpAddr>,
}

fn parse_url_parts(raw: &str) -> NetResult<ParsedUrlParts> {
    if raw.trim().is_empty() {
        return Err(reject_url("URL must not be empty"));
    }
    if raw.chars().any(|ch| ch.is_control() || ch.is_whitespace()) {
        return Err(reject_url(format!(
            "URL `{raw}` contains whitespace or control characters"
        )));
    }
    if raw.contains('\\') {
        return Err(reject_url(format!("URL `{raw}` contains a backslash")));
    }
    let Some((scheme_raw, after_scheme)) = raw.split_once("://") else {
        return Err(reject_url(format!(
            "URL `{raw}` is missing a scheme (expected http:// or https://)"
        )));
    };
    let scheme = scheme_raw.to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return Err(reject_url(format!(
            "URL scheme `{scheme}` is not allowed (only http and https)"
        )));
    }
    let after_fragment = after_scheme
        .split_once('#')
        .map_or(after_scheme, |(before, _)| before);
    let (authority, path_and_query) = match after_fragment.find(['/', '?']) {
        Some(index) => {
            let authority = &after_fragment[..index];
            let tail = &after_fragment[index..];
            let path = if tail.starts_with('?') {
                format!("/{tail}")
            } else {
                tail.to_owned()
            };
            (authority, path)
        }
        None => (after_fragment, "/".to_owned()),
    };
    if authority.is_empty() {
        return Err(reject_url(format!("URL `{raw}` is missing a host")));
    }
    if authority.contains('@') {
        return Err(reject_url(format!(
            "URL `{raw}` contains userinfo (`@`), which is not allowed"
        )));
    }
    let default_port = if scheme == "https" { 443 } else { 80 };
    let (host, port, literal_ip) = parse_authority(authority, default_port, raw)?;
    Ok(ParsedUrlParts {
        scheme,
        host,
        port,
        path_and_query,
        literal_ip,
    })
}

fn parse_authority(
    authority: &str,
    default_port: u16,
    raw: &str,
) -> NetResult<(String, u16, Option<IpAddr>)> {
    if let Some(rest) = authority.strip_prefix('[') {
        let Some((inside, after)) = rest.split_once(']') else {
            return Err(reject_url(format!(
                "URL `{raw}` has an unterminated IPv6 host"
            )));
        };
        if inside.is_empty() {
            return Err(reject_url(format!("URL `{raw}` has an empty IPv6 host")));
        }
        let ipv6: Ipv6Addr = inside
            .parse()
            .map_err(|_| reject_url(format!("URL `{raw}` has invalid IPv6 host `{inside}`")))?;
        let port = if after.is_empty() {
            default_port
        } else if let Some(port_raw) = after.strip_prefix(':') {
            parse_port(port_raw, raw)?
        } else {
            return Err(reject_url(format!(
                "URL `{raw}` has unexpected characters after IPv6 host"
            )));
        };
        let host = ipv6.to_string();
        return Ok((host, port, Some(IpAddr::V6(ipv6))));
    }
    if authority.contains('[') || authority.contains(']') {
        return Err(reject_url(format!(
            "URL `{raw}` has mismatched brackets in host"
        )));
    }
    let (host_raw, port) = if let Some((host_part, port_raw)) = authority.split_once(':') {
        if host_part.contains(':') || port_raw.contains(':') {
            return Err(reject_url(format!(
                "URL `{raw}` has invalid host/port `{authority}` (IPv6 literals must be bracketed)"
            )));
        }
        (host_part, parse_port(port_raw, raw)?)
    } else {
        (authority, default_port)
    };
    if host_raw.is_empty() {
        return Err(reject_url(format!("URL `{raw}` is missing a host")));
    }
    if let Ok(ipv4) = host_raw.parse::<Ipv4Addr>() {
        return Ok((ipv4.to_string(), port, Some(IpAddr::V4(ipv4))));
    }
    if host_raw.chars().all(|ch| ch.is_ascii_digit() || ch == '.') {
        return Err(reject_url(format!(
            "URL `{raw}` has invalid IPv4 host `{host_raw}`"
        )));
    }
    let host = normalize_hostname(host_raw, raw)?;
    Ok((host, port, None))
}

fn parse_port(raw_port: &str, raw_url: &str) -> NetResult<u16> {
    if raw_port.is_empty() || !raw_port.bytes().all(|b| b.is_ascii_digit()) {
        return Err(reject_url(format!(
            "URL `{raw_url}` has invalid port `{raw_port}`"
        )));
    }
    let port: u16 = raw_port
        .parse()
        .map_err(|_| reject_url(format!("URL `{raw_url}` has invalid port `{raw_port}`")))?;
    if port == 0 {
        return Err(reject_url(format!("URL `{raw_url}` has invalid port 0")));
    }
    Ok(port)
}

fn normalize_hostname(host_raw: &str, raw_url: &str) -> NetResult<String> {
    let host = host_raw.strip_suffix('.').unwrap_or(host_raw);
    if host.is_empty() {
        return Err(reject_url(format!("URL `{raw_url}` has an empty host")));
    }
    if host.len() > 253 {
        return Err(reject_url(format!(
            "URL `{raw_url}` host is too long ({} bytes)",
            host.len()
        )));
    }
    for label in host.split('.') {
        if label.is_empty() || label.len() > 63 {
            return Err(reject_url(format!(
                "URL `{raw_url}` has invalid host label `{label}`"
            )));
        }
        if label.starts_with('-') || label.ends_with('-') {
            return Err(reject_url(format!(
                "URL `{raw_url}` has invalid host label `{label}`"
            )));
        }
        if !label
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            return Err(reject_url(format!(
                "URL `{raw_url}` has invalid host `{host_raw}`"
            )));
        }
    }
    Ok(host.to_ascii_lowercase())
}

/// Fetch abstraction implemented by sidecars or test doubles; receives only a
/// [`ValidatedUrl`] and must honor `policy.timeout_ms` / `policy.max_redirects`
/// (re-validating every redirect target through the same guard).
pub trait ScrapeFetcher: Send + Sync {
    /// Fetch raw bytes for an already-validated URL.
    fn fetch(&self, url: &ValidatedUrl, policy: &ScrapePolicy) -> NetResult<Vec<u8>>;
}

/// Requested output format for a scrape result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ScrapeFormat {
    /// Clean Markdown text.
    #[default]
    Markdown,
    /// JSON object with `url`, `title`, and `text` fields.
    Json,
}

impl ScrapeFormat {
    /// Parse `markdown`, `md`, or `json` (case-insensitive; empty defaults to Markdown).
    pub fn parse(raw: &str) -> NetResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "markdown" | "md" => Ok(Self::Markdown),
            "json" => Ok(Self::Json),
            other => Err(NetError::Marketplace(format!(
                "unknown scrape format `{other}` (expected markdown | md | json)"
            ))),
        }
    }

    /// Stable wire label (`markdown` or `json`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Markdown => "markdown",
            Self::Json => "json",
        }
    }

    /// MIME type attached to `kind: 6000` result events.
    #[must_use]
    pub const fn mime_type(self) -> &'static str {
        match self {
            Self::Markdown => "text/markdown",
            Self::Json => "application/json",
        }
    }
}

/// Cleaned scrape output with content hash.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScrapeOutput {
    /// Original validated URL.
    pub url: String,
    /// Output format label (`markdown` or `json`).
    pub format: String,
    /// Cleaned Markdown or JSON content.
    pub content: String,
    /// Lowercase SHA-256 of `content` bytes.
    pub sha256: String,
    /// Byte length of `content`.
    pub bytes: usize,
}

/// Parse and clean HTML into a single-line-collapsed Markdown document.
///
/// Removes `script`/`style` blocks, comments, and all other tags; decodes common
/// named/numeric HTML entities; preserves `h1`–`h6` headings, links, images, list
/// items, thematic breaks, and paragraph/line-break structure.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn html_to_markdown(html: &str) -> String {
    let bytes = html.as_bytes();
    let mut out = String::with_capacity(html.len());
    let mut links: Vec<(usize, String)> = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            if html[i..].starts_with("<!--") {
                if let Some(end) = html[i + 4..].find("-->") {
                    i += 4 + end + 3;
                    continue;
                }
                break;
            }
            let Some(tag_end) = find_tag_end(html, i + 1) else {
                push_collapsed_text(&mut out, &decode_entities(&html[i..]));
                break;
            };
            let inner = &html[i + 1..tag_end];
            let after_tag = tag_end + 1;
            if let Some((closing, name, attrs)) = parse_tag(inner) {
                match name.as_str() {
                    "script" | "style" if !closing => {
                        i = skip_raw_element(html, after_tag, &name);
                        continue;
                    }
                    "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
                        if closing {
                            push_newline(&mut out);
                        } else {
                            push_blank_line(&mut out);
                            let level = name
                                .as_bytes()
                                .get(1)
                                .map_or(1usize, |b| usize::from(b.saturating_sub(b'0')));
                            for _ in 0..level {
                                out.push('#');
                            }
                            out.push(' ');
                        }
                    }
                    "p" | "div" | "section" | "article" | "main" | "header" | "footer"
                    | "table" | "tr" | "blockquote" | "ul" | "ol" => {
                        if closing {
                            push_newline(&mut out);
                        } else {
                            push_blank_line(&mut out);
                        }
                    }
                    "br" => push_newline(&mut out),
                    "hr" => {
                        push_blank_line(&mut out);
                        out.push_str("---\n");
                    }
                    "li" => {
                        if closing {
                            push_newline(&mut out);
                        } else {
                            push_newline(&mut out);
                            out.push_str("- ");
                        }
                    }
                    "a" if !closing => {
                        let href = extract_attribute(attrs, "href")
                            .map_or(String::new(), |value| sanitize_href(&value));
                        links.push((out.len(), href));
                    }
                    "a" => {
                        if let Some((start, href)) = links.pop()
                            && start <= out.len()
                        {
                            let segment = out.split_off(start);
                            let text = segment.trim();
                            if text.is_empty() {
                                out.push_str(&segment);
                            } else if href.is_empty() {
                                out.push_str(text);
                            } else {
                                out.push('[');
                                out.push_str(text);
                                out.push_str("](");
                                out.push_str(&href);
                                out.push(')');
                            }
                        }
                    }
                    "img" if !closing => {
                        let src = extract_attribute(attrs, "src")
                            .map_or(String::new(), |value| sanitize_href(&value));
                        if !src.is_empty() {
                            let alt = extract_attribute(attrs, "alt").unwrap_or_default();
                            push_collapsed_text(&mut out, &format!("![{alt}]({src})"));
                        }
                    }
                    _ => {}
                }
            }
            i = after_tag;
        } else {
            let next = html[i..].find('<').map_or(bytes.len(), |pos| i + pos);
            let decoded = decode_entities(&html[i..next]);
            push_collapsed_text(&mut out, &decoded);
            i = next;
        }
    }
    normalize_markdown(&out)
}

/// Convert HTML into a compact JSON object `{"title": "...", "text": "..."}`.
///
/// The worker wraps this with the validated `url` field for `kind: 6000` results.
#[must_use]
pub fn html_to_json(html: &str) -> String {
    let title = extract_title(html);
    let text = html_to_markdown(html);
    serde_json::json!({ "title": title, "text": text }).to_string()
}

/// Convert HTML into `format` content (Markdown or JSON without URL enrichment).
#[must_use]
pub fn scrape_content(html: &str, format: ScrapeFormat) -> String {
    match format {
        ScrapeFormat::Markdown => html_to_markdown(html),
        ScrapeFormat::Json => html_to_json(html),
    }
}

fn render_scrape_content(html: &str, format: ScrapeFormat, url: &str) -> String {
    match format {
        ScrapeFormat::Markdown => html_to_markdown(html),
        ScrapeFormat::Json => {
            let title = extract_title(html);
            let text = html_to_markdown(html);
            serde_json::json!({ "url": url, "title": title, "text": text }).to_string()
        }
    }
}

fn find_tag_end(html: &str, start: usize) -> Option<usize> {
    let bytes = html.as_bytes();
    let mut quote = None;
    let mut i = start;
    while i < bytes.len() {
        let byte = bytes[i];
        if let Some(active) = quote {
            if byte == active {
                quote = None;
            }
        } else if byte == b'"' || byte == b'\'' {
            quote = Some(byte);
        } else if byte == b'>' {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn parse_tag(inner: &str) -> Option<(bool, String, &str)> {
    let trimmed = inner.trim();
    if trimmed.is_empty() || trimmed.starts_with('!') || trimmed.starts_with('?') {
        return None;
    }
    let (closing, rest) = trimmed
        .strip_prefix('/')
        .map_or((false, trimmed), |rest| (true, rest));
    let rest = rest.trim_start();
    let name_end = rest
        .bytes()
        .position(|byte| !byte.is_ascii_alphanumeric())
        .unwrap_or(rest.len());
    if name_end == 0 {
        return None;
    }
    let name = rest[..name_end].to_ascii_lowercase();
    let attrs = rest[name_end..].trim();
    Some((closing, name, attrs))
}

fn extract_attribute(attrs: &str, wanted: &str) -> Option<String> {
    let bytes = attrs.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b'/') {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let name_start = i;
        while i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && bytes[i] != b'='
            && bytes[i] != b'/'
        {
            i += 1;
        }
        let name = &attrs[name_start..i];
        if name.is_empty() {
            i += 1;
            continue;
        }
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let mut value = String::new();
        let mut has_value = false;
        if i < bytes.len() && bytes[i] == b'=' {
            has_value = true;
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < bytes.len() {
                if bytes[i] == b'"' || bytes[i] == b'\'' {
                    let quote = bytes[i];
                    i += 1;
                    let value_start = i;
                    while i < bytes.len() && bytes[i] != quote {
                        i += 1;
                    }
                    value.clear();
                    attrs[value_start..i].clone_into(&mut value);
                    if i < bytes.len() {
                        i += 1;
                    }
                } else {
                    let value_start = i;
                    while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'>' {
                        i += 1;
                    }
                    value.clear();
                    attrs[value_start..i].clone_into(&mut value);
                }
            }
        }
        if name.eq_ignore_ascii_case(wanted) {
            return Some(if has_value {
                decode_entities(&value)
            } else {
                String::new()
            });
        }
    }
    None
}

fn skip_raw_element(html: &str, from: usize, name: &str) -> usize {
    let bytes = html.as_bytes();
    let mut i = from;
    while i < bytes.len() {
        if bytes[i] == b'<'
            && bytes.get(i + 1) == Some(&b'/')
            && starts_with_ignore_ascii_case(&html[i + 2..], name)
        {
            let after_name = i + 2 + name.len();
            if let Some(&next) = bytes.get(after_name)
                && matches!(next, b'>' | b'/' | b' ' | b'\t' | b'\n' | b'\r')
            {
                return html
                    .get(after_name..)
                    .and_then(|tail| tail.find('>'))
                    .map_or(bytes.len(), |offset| after_name + offset + 1);
            }
        }
        i += 1;
    }
    bytes.len()
}

fn starts_with_ignore_ascii_case(haystack: &str, needle: &str) -> bool {
    let hay = haystack.as_bytes();
    let ndl = needle.as_bytes();
    hay.len() >= ndl.len() && hay[..ndl.len()].eq_ignore_ascii_case(ndl)
}

fn find_ignore_ascii_case(haystack: &str, needle: &str) -> Option<usize> {
    let hay = haystack.as_bytes();
    let ndl = needle.as_bytes();
    if ndl.is_empty() {
        return Some(0);
    }
    if hay.len() < ndl.len() {
        return None;
    }
    (0..=hay.len() - ndl.len()).find(|&i| hay[i..i + ndl.len()].eq_ignore_ascii_case(ndl))
}

fn extract_title(html: &str) -> String {
    let Some(start) = find_ignore_ascii_case(html, "<title") else {
        return String::new();
    };
    let after_name = start + "<title".len();
    let Some(tag_end) = html[after_name..].find('>') else {
        return String::new();
    };
    let content_start = after_name + tag_end + 1;
    let Some(end) = find_ignore_ascii_case(&html[content_start..], "</title") else {
        return String::new();
    };
    let raw_title = &html[content_start..content_start + end];
    collapse_whitespace(&decode_entities(&strip_tags(raw_title)))
}

fn strip_tags(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_tag = false;
    for ch in input.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out
}

fn collapse_whitespace(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut pending = false;
    for ch in input.chars() {
        if ch.is_whitespace() {
            pending = true;
        } else {
            if pending && !out.is_empty() {
                out.push(' ');
            }
            pending = false;
            out.push(ch);
        }
    }
    out
}

fn decode_entities(input: &str) -> String {
    if !input.contains('&') {
        return input.to_owned();
    }
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        if let Some(semi) = after.find(';')
            && semi <= 12
            && let Some(decoded) = decode_entity(&after[..semi])
        {
            out.push_str(&decoded);
            rest = &after[semi + 1..];
            continue;
        }
        out.push('&');
        rest = after;
    }
    out.push_str(rest);
    out
}

fn decode_entity(entity: &str) -> Option<String> {
    let named = match entity {
        "amp" => Some('&'),
        "lt" => Some('<'),
        "gt" => Some('>'),
        "quot" => Some('"'),
        "apos" => Some('\''),
        "nbsp" => Some(' '),
        "mdash" => Some('—'),
        "ndash" => Some('–'),
        "hellip" => Some('…'),
        "copy" => Some('©'),
        "reg" => Some('®'),
        "trade" => Some('™'),
        "laquo" => Some('«'),
        "raquo" => Some('»'),
        "ldquo" => Some('“'),
        "rdquo" => Some('”'),
        "lsquo" => Some('‘'),
        "rsquo" => Some('’'),
        "middot" => Some('·'),
        _ => None,
    };
    if let Some(ch) = named {
        return Some(ch.to_string());
    }
    let code = if let Some(hex) = entity
        .strip_prefix("#x")
        .or_else(|| entity.strip_prefix("#X"))
    {
        u32::from_str_radix(hex, 16).ok()
    } else if let Some(dec) = entity.strip_prefix('#') {
        dec.parse::<u32>().ok()
    } else {
        None
    };
    code.and_then(char::from_u32).map(|ch| ch.to_string())
}

fn sanitize_href(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed
            .chars()
            .any(|ch| ch.is_control() || ch.is_whitespace())
    {
        return String::new();
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("javascript:")
        || lower.starts_with("vbscript:")
        || lower.starts_with("data:")
    {
        return String::new();
    }
    trimmed.to_owned()
}

fn push_collapsed_text(out: &mut String, text: &str) {
    let mut pending_space = false;
    for ch in text.chars() {
        if ch.is_whitespace() {
            pending_space = true;
        } else {
            if pending_space
                && !out.is_empty()
                && !out.chars().next_back().is_some_and(char::is_whitespace)
            {
                out.push(' ');
            }
            pending_space = false;
            out.push(ch);
        }
    }
    if pending_space && !out.is_empty() && !out.chars().next_back().is_some_and(char::is_whitespace)
    {
        out.push(' ');
    }
}

fn push_newline(out: &mut String) {
    while out.ends_with(' ') || out.ends_with('\t') {
        out.pop();
    }
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
}

fn push_blank_line(out: &mut String) {
    if out.is_empty() {
        return;
    }
    push_newline(out);
    if !out.ends_with("\n\n") {
        out.push('\n');
    }
}

fn normalize_markdown(raw: &str) -> String {
    let mut lines: Vec<String> = Vec::new();
    for line in raw.lines() {
        let cleaned = line.trim().to_owned();
        if cleaned.is_empty() {
            if !lines.is_empty() && !lines.last().is_some_and(String::is_empty) {
                lines.push(String::new());
            }
        } else {
            lines.push(cleaned);
        }
    }
    while lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }
    lines.join("\n")
}

/// Parsed scrape request parameters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScrapeRequest {
    /// Target URL (from the `i` payload or `url` param).
    pub url: String,
    /// Requested output format.
    pub format: ScrapeFormat,
    /// Client's request that SSRF guarding stays enabled (default `true`).
    pub ssrf_guard: bool,
}

/// Parse a `service: scrape` request using Markdown as the default output format.
pub fn parse_scrape_request(request: &DvmTextRequest) -> NetResult<ScrapeRequest> {
    parse_scrape_request_with_format(request, ScrapeFormat::default())
}

/// Parse a `service: scrape` request with an explicit worker default format.
pub fn parse_scrape_request_with_format(
    request: &DvmTextRequest,
    default_format: ScrapeFormat,
) -> NetResult<ScrapeRequest> {
    let prompt = request.prompt.trim();
    let url = if prompt.is_empty() {
        request
            .params
            .get("url")
            .map_or("", |value| value.trim())
            .to_owned()
    } else {
        prompt.to_owned()
    };
    if url.is_empty() {
        return Err(NetError::Marketplace(
            "scrape request missing target URL in payload or `url` param".into(),
        ));
    }
    let format = match request
        .params
        .get("format")
        .or_else(|| request.params.get("output_format"))
    {
        Some(raw) => ScrapeFormat::parse(raw)?,
        None => default_format,
    };
    let ssrf_guard = match request.params.get("ssrf_guard") {
        None => true,
        Some(raw) => parse_bool_flag(raw).ok_or_else(|| {
            NetError::Marketplace(format!(
                "invalid scrape `ssrf_guard` param `{raw}` (expected true | false)"
            ))
        })?,
    };
    Ok(ScrapeRequest {
        url,
        format,
        ssrf_guard,
    })
}

fn parse_bool_flag(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Some(true),
        "false" | "0" | "no" | "off" => Some(false),
        _ => None,
    }
}

/// In-process reference `service: scrape` worker with mandatory SSRF guard.
#[derive(Debug)]
pub struct ScrapeWorker<F: ScrapeFetcher> {
    policy: ScrapePolicy,
    fetcher: F,
    format: ScrapeFormat,
    advertisement: ServiceAdvertisement,
}

impl<F: ScrapeFetcher> ScrapeWorker<F> {
    /// Create a worker with default `service: scrape` advertisement (`per_request`, 3000 msats).
    #[must_use]
    pub fn new(policy: ScrapePolicy, fetcher: F) -> Self {
        let advertisement = ServiceAdvertisement::new(
            SERVICE_SCRAPE,
            ServiceMode::Paid,
            ServicePricing {
                amount_msats: DEFAULT_SCRAPE_PRICE_MSATS,
                unit: PricingUnit::PerRequest,
            },
            "cpu-x86",
        );
        Self {
            policy,
            fetcher,
            format: ScrapeFormat::Markdown,
            advertisement,
        }
    }

    /// Set the default output format used when a request omits `format`.
    #[must_use]
    pub const fn with_format(mut self, format: ScrapeFormat) -> Self {
        self.format = format;
        self
    }

    /// Override the advertised capability record.
    #[must_use]
    pub fn with_advertisement(mut self, advertisement: ServiceAdvertisement) -> Self {
        self.advertisement = advertisement;
        self
    }

    /// Override the advertised hardware class (e.g. `rpi5-8gb`).
    #[must_use]
    pub fn with_hardware_class(mut self, hardware_class: impl Into<String>) -> Self {
        self.advertisement.hardware_class = hardware_class.into();
        self
    }

    /// Borrow the active scrape policy.
    #[must_use]
    pub const fn policy(&self) -> &ScrapePolicy {
        &self.policy
    }

    /// Borrow the configured fetcher.
    #[must_use]
    pub const fn fetcher(&self) -> &F {
        &self.fetcher
    }

    /// Borrow the advertised capability record.
    #[must_use]
    pub const fn advertisement(&self) -> &ServiceAdvertisement {
        &self.advertisement
    }

    /// Validate the URL through [`ScrapeGuard`], fetch it, enforce the response-size cap,
    /// clean the HTML into `format`, and hash the resulting content.
    pub fn guarded_scrape(
        &self,
        url: &str,
        format: ScrapeFormat,
        resolver: &dyn HostResolver,
    ) -> NetResult<ScrapeOutput> {
        self.policy.validate()?;
        let guard = ScrapeGuard::new(self.policy.clone());
        let validated = guard.validate_url(url, resolver)?;
        let response = self.fetcher.fetch(&validated, &self.policy)?;
        if response.len() > self.policy.max_response_bytes {
            return Err(NetError::ResourceLimit(format!(
                "scrape response for `{}` is {} bytes, exceeding max_response_bytes {}",
                validated.raw,
                response.len(),
                self.policy.max_response_bytes
            )));
        }
        let html = String::from_utf8_lossy(&response);
        let content = render_scrape_content(&html, format, &validated.raw);
        let sha256 = sha256_hex(content.as_bytes());
        let bytes = content.len();
        Ok(ScrapeOutput {
            url: validated.raw,
            format: format.as_str().to_owned(),
            content,
            sha256,
            bytes,
        })
    }

    /// Build and sign the `kind: 31990` capability advertisement event.
    pub fn advertise_event(&self, keys: &NostrKeypair) -> NetResult<NostrEvent> {
        self.advertisement.validate()?;
        self.advertisement.to_signed_event(keys)
    }

    /// Parse and handle a `kind: 5000` scrape request, returning a signed `kind: 6000` result.
    pub fn handle_event(
        &self,
        provider_keys: &NostrKeypair,
        request_event: &NostrEvent,
        resolver: &dyn HostResolver,
    ) -> NetResult<ScrapeOutcome> {
        let request = parse_service_request(request_event, SERVICE_SCRAPE)?;
        let parsed = parse_scrape_request_with_format(&request, self.format)?;
        if !parsed.ssrf_guard {
            return Err(NetError::P2p(
                "scrape request rejected: SSRF guard cannot be disabled".into(),
            ));
        }
        let output = self.guarded_scrape(&parsed.url, parsed.format, resolver)?;
        let result_event = build_service_result_event(
            provider_keys,
            &request,
            SERVICE_SCRAPE,
            &output.content,
            Some(&output.sha256),
            Some(parsed.format.mime_type()),
            None,
        )?;
        Ok(ScrapeOutcome {
            input_url: parsed.url,
            output,
            result_event,
        })
    }
}

/// Outcome of handling a `service: scrape` request event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScrapeOutcome {
    /// Validated input URL that was scraped.
    pub input_url: String,
    /// Cleaned output and content hash.
    pub output: ScrapeOutput,
    /// Signed `kind: 6000` result event carrying the content, hash, and MIME type.
    pub result_event: NostrEvent,
}

/// Build and sign a `kind: 5000` `service: scrape` request event with `url` as payload.
pub fn build_request_event(
    client_keys: &NostrKeypair,
    url: &str,
    params: &BTreeMap<String, String>,
    bid_msats: u64,
    provider_pubkey: Option<&str>,
) -> NetResult<NostrEvent> {
    let url = url.trim();
    if url.is_empty() {
        return Err(NetError::Marketplace(
            "scrape request URL must not be empty".into(),
        ));
    }
    build_service_request_event(
        client_keys,
        SERVICE_SCRAPE,
        url,
        None,
        params,
        bid_msats,
        false,
        provider_pubkey,
    )
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::nostr::discovery::NodeCapability;
    use crate::services::common::parse_service_result;

    struct MockResolver {
        map: BTreeMap<String, Vec<IpAddr>>,
    }

    impl MockResolver {
        fn new(entries: &[(&str, &[&str])]) -> Self {
            let mut map = BTreeMap::new();
            for (host, ips) in entries {
                let resolved = ips
                    .iter()
                    .map(|raw| raw.parse::<IpAddr>().unwrap())
                    .collect::<Vec<_>>();
                map.insert((*host).to_owned(), resolved);
            }
            Self { map }
        }
    }

    impl HostResolver for MockResolver {
        fn resolve(&self, host: &str, _port: u16) -> NetResult<Vec<IpAddr>> {
            self.map
                .get(host)
                .cloned()
                .ok_or_else(|| NetError::P2p(format!("mock DNS miss for `{host}`")))
        }
    }

    fn test_resolver() -> MockResolver {
        MockResolver::new(&[
            ("localhost", &["127.0.0.1"]),
            ("internal.local", &["10.0.0.5"]),
            ("mixed.evil", &["93.184.216.34", "192.168.0.1"]),
            ("private6.example", &["fd00::1"]),
            ("linklocal.example", &["fe80::1"]),
            ("public.example", &["93.184.216.34"]),
            ("example.org", &["93.184.216.34"]),
            ("sub.docs.example", &["93.184.216.34"]),
            ("api.docs.example", &["93.184.216.34"]),
            ("blocked.docs.example", &["93.184.216.34"]),
            ("evil.example", &["93.184.216.34"]),
            ("rebind.example", &["127.0.0.1"]),
        ])
    }

    #[derive(Clone)]
    struct CountingFetcher {
        calls: Arc<AtomicUsize>,
        body: Arc<Vec<u8>>,
    }

    impl CountingFetcher {
        fn new(body: impl Into<Vec<u8>>) -> Self {
            Self {
                calls: Arc::new(AtomicUsize::new(0)),
                body: Arc::new(body.into()),
            }
        }

        fn call_count(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
    }

    impl ScrapeFetcher for CountingFetcher {
        fn fetch(&self, _url: &ValidatedUrl, _policy: &ScrapePolicy) -> NetResult<Vec<u8>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok((*self.body).clone())
        }
    }

    const SAMPLE_HTML: &str = r#"<html><head><title>BitOS &amp; Scrape</title><style>body{color:red}</style></head><body><h1>Hello World</h1><p>Read <a href="https://example.org/docs">the docs</a>.</p><script>alert("xss")</script><ul><li>One</li><li>Two</li></ul></body></html>"#;

    #[test]
    fn blocked_ip_ranges_are_rejected() {
        let blocked_v4 = [
            "0.0.0.1",
            "10.0.0.1",
            "100.64.0.1",
            "127.0.0.1",
            "169.254.169.254",
            "172.16.0.1",
            "172.31.255.255",
            "192.0.0.1",
            "192.0.2.5",
            "192.88.99.2",
            "192.168.1.1",
            "198.18.0.1",
            "198.51.100.7",
            "203.0.113.9",
            "224.0.0.1",
            "240.0.0.1",
            "255.255.255.255",
        ];
        for raw in blocked_v4 {
            assert!(
                is_blocked_ip(raw.parse().unwrap()),
                "expected IPv4 {raw} to be blocked"
            );
        }
        let blocked_v6 = [
            "::",
            "::1",
            "fc00::1",
            "fd12:3456:789a::1",
            "fe80::1",
            "fec0::1",
            "ff02::1",
            "2001:db8::1",
            "100::1",
            "::ffff:127.0.0.1",
            "::ffff:10.0.0.5",
            "64:ff9b::7f00:1",
            "2002:7f00:1::1",
        ];
        for raw in blocked_v6 {
            assert!(
                is_blocked_ip(raw.parse().unwrap()),
                "expected IPv6 {raw} to be blocked"
            );
        }
        let public_ips = [
            "8.8.8.8",
            "1.1.1.1",
            "93.184.216.34",
            "2606:4700:4700::1111",
            "2001:4860:4860::8888",
            "64:ff9b::5db8:d822",
            "2002:5db8:d822::1",
        ];
        for raw in public_ips {
            assert!(
                !is_blocked_ip(raw.parse().unwrap()),
                "expected public IP {raw} to be allowed"
            );
        }
    }

    #[test]
    fn guard_rejects_ssrf_urls_before_fetch() {
        let fetcher = CountingFetcher::new(SAMPLE_HTML.as_bytes().to_vec());
        let worker = ScrapeWorker::new(ScrapePolicy::default(), fetcher.clone());
        let resolver = test_resolver();
        let blocked_urls = [
            "http://127.0.0.1/",
            "http://localhost/",
            "http://localhost:8080/admin",
            "http://[::1]/",
            "http://10.0.0.1/",
            "http://172.16.0.1/",
            "http://192.168.1.1/",
            "http://169.254.169.254/latest/meta-data/",
            "http://100.64.0.1/",
            "http://[fc00::1]/",
            "http://[fe80::1]/",
            "http://[::ffff:127.0.0.1]/",
            "http://[::ffff:10.0.0.1]/",
            "http://internal.local/",
            "http://mixed.evil/",
            "http://private6.example/",
            "http://linklocal.example/",
            "http://rebind.example/",
            "file:///etc/passwd",
            "ftp://example.com/file",
            "http://user:pass@example.com/",
            "http://metadata.google.internal/",
            "http://metadata/",
            "http://instance-data/",
            "http://2130706433/",
            "http://example.org:0/",
            "http://example.org:99999/",
            "http://example.org:abc/",
        ];
        for url in blocked_urls {
            let result = worker.guarded_scrape(url, ScrapeFormat::Markdown, &resolver);
            assert!(
                result.is_err(),
                "expected SSRF guard to reject `{url}` before fetch"
            );
        }
        assert_eq!(
            fetcher.call_count(),
            0,
            "fetcher must not run for rejected URLs"
        );

        let err = worker
            .guarded_scrape("http://mixed.evil/", ScrapeFormat::Markdown, &resolver)
            .unwrap_err()
            .to_string();
        assert!(err.contains("mixed.evil"), "error missing host: {err}");
        assert!(
            err.contains("192.168.0.1"),
            "error missing blocked IP: {err}"
        );
        let err = worker
            .guarded_scrape("http://127.0.0.1/", ScrapeFormat::Markdown, &resolver)
            .unwrap_err()
            .to_string();
        assert!(err.contains("127.0.0.1"), "error missing IP: {err}");
        assert_eq!(fetcher.call_count(), 0);
    }

    #[test]
    fn url_parser_handles_ipv6_ports_and_fragments() {
        let guard = ScrapeGuard::new(ScrapePolicy::default());
        let resolver = test_resolver();
        let validated = guard
            .validate_url(
                "https://[2606:4700:4700::1111]:8443/path?x=1#fragment",
                &resolver,
            )
            .unwrap();
        assert_eq!(validated.scheme, "https");
        assert_eq!(validated.host, "2606:4700:4700::1111");
        assert_eq!(validated.port, 8443);
        assert_eq!(validated.path_and_query, "/path?x=1");
        assert_eq!(
            validated.resolved_ips,
            vec!["2606:4700:4700::1111".parse::<IpAddr>().unwrap()]
        );
        assert_eq!(
            validated.normalized_url(),
            "https://[2606:4700:4700::1111]:8443/path?x=1"
        );

        let plain = guard
            .validate_url("HTTP://Example.ORG?x=1", &resolver)
            .unwrap();
        assert_eq!(plain.scheme, "http");
        assert_eq!(plain.host, "example.org");
        assert_eq!(plain.port, 80);
        assert_eq!(plain.path_and_query, "/?x=1");

        let defaults = guard
            .validate_url("https://example.org", &resolver)
            .unwrap();
        assert_eq!(defaults.port, 443);
        assert_eq!(defaults.path_and_query, "/");

        for bad in [
            "http://example.org\\@evil.com/",
            "http://[::1",
            "http://example.org:0/",
            "http://example.org:abc/",
            "http://exa mple.org/",
            "http://999.1.1.1/",
            "https://",
            "example.org",
        ] {
            assert!(
                guard.validate_url(bad, &resolver).is_err(),
                "expected `{bad}` to be rejected"
            );
        }
    }

    #[test]
    fn public_url_renders_markdown_and_json_with_hash() {
        let fetcher = CountingFetcher::new(SAMPLE_HTML.as_bytes().to_vec());
        let worker = ScrapeWorker::new(ScrapePolicy::default(), fetcher.clone());
        let resolver = test_resolver();

        let output = worker
            .guarded_scrape(
                "https://example.org/docs",
                ScrapeFormat::Markdown,
                &resolver,
            )
            .unwrap();
        assert_eq!(fetcher.call_count(), 1);
        assert_eq!(output.url, "https://example.org/docs");
        assert_eq!(output.format, "markdown");
        assert!(output.content.contains("# Hello World"));
        assert!(
            output
                .content
                .contains("[the docs](https://example.org/docs)")
        );
        assert!(output.content.contains("- One"));
        assert!(output.content.contains("- Two"));
        assert!(!output.content.contains("alert"));
        assert!(!output.content.contains("color:red"));
        assert_eq!(output.sha256, sha256_hex(output.content.as_bytes()));
        assert_eq!(output.bytes, output.content.len());

        let json_output = worker
            .guarded_scrape("https://example.org/docs", ScrapeFormat::Json, &resolver)
            .unwrap();
        assert_eq!(fetcher.call_count(), 2);
        assert_eq!(json_output.format, "json");
        let parsed: serde_json::Value = serde_json::from_str(&json_output.content).unwrap();
        assert_eq!(parsed["url"], "https://example.org/docs");
        assert_eq!(parsed["title"], "BitOS & Scrape");
        assert!(parsed["text"].as_str().unwrap().contains("# Hello World"));
        assert_eq!(
            json_output.sha256,
            sha256_hex(json_output.content.as_bytes())
        );
        assert_eq!(json_output.bytes, json_output.content.len());

        let html_json: serde_json::Value =
            serde_json::from_str(&html_to_json(SAMPLE_HTML)).unwrap();
        assert_eq!(html_json["title"], "BitOS & Scrape");
        assert!(html_json["text"].as_str().unwrap().contains("the docs"));
    }

    #[test]
    fn oversized_response_is_rejected_after_fetch() {
        let policy = ScrapePolicy {
            max_response_bytes: 32,
            ..ScrapePolicy::default()
        };
        let fetcher = CountingFetcher::new(vec![b'x'; 128]);
        let worker = ScrapeWorker::new(policy, fetcher.clone());
        let resolver = test_resolver();
        let err = worker
            .guarded_scrape("https://example.org/", ScrapeFormat::Markdown, &resolver)
            .unwrap_err()
            .to_string();
        assert!(err.contains("exceeding max_response_bytes"), "{err}");
        assert_eq!(fetcher.call_count(), 1);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn host_allow_deny_and_policy_validation() {
        let resolver = test_resolver();
        let fetcher = CountingFetcher::new(SAMPLE_HTML.as_bytes().to_vec());
        let allowed_policy = ScrapePolicy {
            allowed_hosts: vec!["example.org".into(), "*.docs.example".into()],
            ..ScrapePolicy::default()
        };
        let worker = ScrapeWorker::new(allowed_policy.clone(), fetcher.clone());
        assert!(
            worker
                .guarded_scrape("https://example.org/a", ScrapeFormat::Markdown, &resolver)
                .is_ok()
        );
        assert!(
            worker
                .guarded_scrape(
                    "https://api.docs.example/v1?x=1",
                    ScrapeFormat::Markdown,
                    &resolver,
                )
                .is_ok()
        );
        assert!(
            worker
                .guarded_scrape("https://evil.example/", ScrapeFormat::Markdown, &resolver,)
                .is_err()
        );
        assert_eq!(fetcher.call_count(), 2);

        let denied_policy = ScrapePolicy {
            allowed_hosts: vec!["*.docs.example".into()],
            denied_hosts: vec!["blocked.docs.example".into()],
            ..ScrapePolicy::default()
        };
        let denied_worker = ScrapeWorker::new(denied_policy, fetcher.clone());
        assert!(
            denied_worker
                .guarded_scrape(
                    "https://blocked.docs.example/",
                    ScrapeFormat::Markdown,
                    &resolver,
                )
                .is_err()
        );
        assert!(
            denied_worker
                .guarded_scrape(
                    "https://sub.docs.example/",
                    ScrapeFormat::Markdown,
                    &resolver,
                )
                .is_ok()
        );
        assert_eq!(fetcher.call_count(), 3);

        let unguarded_policy = ScrapePolicy {
            block_private_ips: false,
            ..ScrapePolicy::default()
        };
        let unguarded = ScrapeWorker::new(unguarded_policy, fetcher.clone());
        assert!(
            unguarded
                .guarded_scrape("http://127.0.0.1/", ScrapeFormat::Markdown, &resolver)
                .is_ok()
        );
        assert_eq!(fetcher.call_count(), 4);

        assert!(ScrapePolicy::default().validate().is_ok());
        assert!(ScrapePolicy::strict().validate().is_ok());
        let invalid = [
            ScrapePolicy {
                max_response_bytes: 0,
                ..ScrapePolicy::default()
            },
            ScrapePolicy {
                max_response_bytes: MAX_ALLOWED_RESPONSE_BYTES + 1,
                ..ScrapePolicy::default()
            },
            ScrapePolicy {
                timeout_ms: 0,
                ..ScrapePolicy::default()
            },
            ScrapePolicy {
                timeout_ms: MAX_ALLOWED_TIMEOUT_MS + 1,
                ..ScrapePolicy::default()
            },
            ScrapePolicy {
                max_redirects: MAX_ALLOWED_REDIRECTS + 1,
                ..ScrapePolicy::default()
            },
            ScrapePolicy {
                allowed_hosts: vec!["*".into()],
                ..ScrapePolicy::default()
            },
            ScrapePolicy {
                denied_hosts: vec![" ".into()],
                ..ScrapePolicy::default()
            },
            ScrapePolicy {
                denied_hosts: vec!["bad host".into()],
                ..ScrapePolicy::default()
            },
        ];
        for policy in invalid {
            assert!(
                policy.validate().is_err(),
                "expected invalid policy to fail validation: {policy:?}"
            );
        }
    }

    #[test]
    fn html_cleaning_decodes_entities_and_links() {
        let html = "<h2>Title &amp; &lt;More&gt;</h2><p>Line&nbsp;one<br>line &#x32;</p><a href=\"javascript:alert(1)\">bad</a><a href=\"https://example.org/x\">good</a>";
        let markdown = html_to_markdown(html);
        assert!(markdown.contains("## Title & <More>"));
        assert!(markdown.contains("line 2"));
        assert!(markdown.contains("[good](https://example.org/x)"));
        assert!(!markdown.contains("javascript:"));
        assert!(markdown.contains("bad"));
        assert!(!markdown.contains("<h2>"));
        assert!(!markdown.contains("<p>"));
    }

    #[test]
    fn dvm_scrape_contract_roundtrip() {
        let provider_keys = NostrKeypair::generate_seeded(101);
        let client_keys = NostrKeypair::generate_seeded(202);
        let resolver = test_resolver();
        let fetcher = CountingFetcher::new(SAMPLE_HTML.as_bytes().to_vec());
        let worker = ScrapeWorker::new(ScrapePolicy::default(), fetcher.clone());

        let ad_event = worker.advertise_event(&provider_keys).unwrap();
        assert_eq!(ad_event.kind, 31990);
        let capability = NodeCapability::from_event(&ad_event).unwrap();
        assert!(
            capability
                .service_types
                .iter()
                .any(|service| service == SERVICE_SCRAPE)
        );
        assert_eq!(capability.mode, ServiceMode::Paid);
        assert_eq!(
            capability.pricing,
            ServicePricing {
                amount_msats: DEFAULT_SCRAPE_PRICE_MSATS,
                unit: PricingUnit::PerRequest,
            }
        );
        assert_eq!(capability.hardware_class, "cpu-x86");
        assert_eq!(capability.node_pubkey, provider_keys.pubkey_hex());

        let mut params = BTreeMap::new();
        params.insert("format".into(), "json".into());
        params.insert("ssrf_guard".into(), "true".into());
        let provider_pk = provider_keys.pubkey_hex();
        let request_event = build_request_event(
            &client_keys,
            "https://example.org/docs",
            &params,
            DEFAULT_SCRAPE_PRICE_MSATS,
            Some(&provider_pk),
        )
        .unwrap();
        assert_eq!(request_event.kind, 5000);

        let request = parse_service_request(&request_event, SERVICE_SCRAPE).unwrap();
        assert_eq!(request.service, SERVICE_SCRAPE);
        assert_eq!(request.prompt, "https://example.org/docs");
        assert_eq!(request.bid_msats, DEFAULT_SCRAPE_PRICE_MSATS);
        let parsed_request = parse_scrape_request(&request).unwrap();
        assert_eq!(parsed_request.format, ScrapeFormat::Json);
        assert!(parsed_request.ssrf_guard);

        let outcome = worker
            .handle_event(&provider_keys, &request_event, &resolver)
            .unwrap();
        assert_eq!(outcome.input_url, "https://example.org/docs");
        assert_eq!(outcome.output.format, "json");
        assert_eq!(outcome.result_event.kind, 6000);
        let result = parse_service_result(&outcome.result_event, Some(SERVICE_SCRAPE)).unwrap();
        assert_eq!(result.request_id, request_event.id);
        assert_eq!(result.provider_pubkey, provider_keys.pubkey_hex());
        assert_eq!(result.output_text, outcome.output.content);
        assert_eq!(
            result.output_sha256.as_deref(),
            Some(outcome.output.sha256.as_str())
        );
        assert_eq!(result.mime_type.as_deref(), Some("application/json"));
        assert_eq!(
            sha256_hex(result.output_text.as_bytes()),
            outcome.output.sha256
        );
        assert_eq!(fetcher.call_count(), 1);

        let blocked_request = build_request_event(
            &client_keys,
            "http://127.0.0.1/secret",
            &BTreeMap::new(),
            0,
            Some(&provider_pk),
        )
        .unwrap();
        assert!(
            worker
                .handle_event(&provider_keys, &blocked_request, &resolver)
                .is_err()
        );
        assert_eq!(fetcher.call_count(), 1);

        let mut disabled_params = BTreeMap::new();
        disabled_params.insert("ssrf_guard".into(), "false".into());
        let disabled_request = build_request_event(
            &client_keys,
            "https://example.org/docs",
            &disabled_params,
            0,
            Some(&provider_pk),
        )
        .unwrap();
        let err = worker
            .handle_event(&provider_keys, &disabled_request, &resolver)
            .unwrap_err()
            .to_string();
        assert!(err.contains("SSRF guard"), "{err}");
        assert_eq!(fetcher.call_count(), 1);
    }
}
