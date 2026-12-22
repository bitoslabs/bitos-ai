//! Prometheus metrics registry for the HTTP API (EPIC-12 / T-12.7).
//!
//! Exposes request counts, latency histograms, token counters, and runtime
//! gauges in Prometheus text exposition format (`text/plain; version=0.0.4`).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

const HISTOGRAM_BUCKETS: [f64; 11] = [
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0,
];

#[derive(Debug, Clone)]
struct Histogram {
    buckets: [u64; HISTOGRAM_BUCKETS.len()],
    count: u64,
    sum: f64,
}

impl Default for Histogram {
    fn default() -> Self {
        Self {
            buckets: [0; HISTOGRAM_BUCKETS.len()],
            count: 0,
            sum: 0.0,
        }
    }
}

impl Histogram {
    fn observe(&mut self, value: f64) {
        for (slot, bound) in self.buckets.iter_mut().zip(HISTOGRAM_BUCKETS) {
            if value <= bound {
                *slot = slot.saturating_add(1);
            }
        }
        self.count = self.count.saturating_add(1);
        self.sum += value;
    }
}

#[derive(Debug, Default)]
struct MetricsInner {
    requests: Mutex<BTreeMap<(String, String, u16), u64>>,
    durations: Mutex<BTreeMap<(String, String), Histogram>>,
    tokens: Mutex<BTreeMap<(String, String), u64>>,
    model_events: Mutex<BTreeMap<(String, String), u64>>,
    active_requests: AtomicU64,
    queue_depth: AtomicU64,
}

/// Thread-safe Prometheus metrics registry shared by API middleware and handlers.
#[derive(Debug, Clone, Default)]
pub struct Metrics {
    inner: Arc<MetricsInner>,
}

impl Metrics {
    /// Create a fresh, empty metrics registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one completed HTTP request.
    pub fn record_request(&self, endpoint: &str, model: &str, status: u16, duration_secs: f64) {
        let key = (endpoint.to_owned(), model.to_owned(), status);
        let mut requests = self
            .inner
            .requests
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let entry = requests.entry(key).or_insert(0);
        *entry = entry.saturating_add(1);
        drop(requests);

        let duration_key = (endpoint.to_owned(), model.to_owned());
        let mut durations = self
            .inner
            .durations
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        durations
            .entry(duration_key)
            .or_default()
            .observe(duration_secs.max(0.0));
    }

    /// Add generated/consumed tokens for a model (`kind` is e.g. `prompt` or `completion`).
    pub fn add_tokens(&self, model: &str, kind: &str, count: usize) {
        if count == 0 {
            return;
        }
        let key = (model.to_owned(), kind.to_owned());
        let mut tokens = self
            .inner
            .tokens
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let entry = tokens.entry(key).or_insert(0);
        *entry = entry.saturating_add(u64::try_from(count).unwrap_or(u64::MAX));
    }

    /// Increment the active-request gauge and return a guard that decrements it on drop.
    #[must_use]
    pub fn track_active_request(&self) -> ActiveRequestGuard {
        self.inner.active_requests.fetch_add(1, Ordering::Relaxed);
        ActiveRequestGuard {
            metrics: self.clone(),
        }
    }

    /// Record a multi-model runtime lifecycle event (`load`, `unload`, `evict`, ...).
    pub fn record_model_event(&self, event: &str, model: &str) {
        let key = (event.to_owned(), model.to_owned());
        let mut events = self
            .inner
            .model_events
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let entry = events.entry(key).or_insert(0);
        *entry = entry.saturating_add(1);
    }

    /// Set the current queue depth gauge.
    pub fn set_queue_depth(&self, depth: u64) {
        self.inner.queue_depth.store(depth, Ordering::Relaxed);
    }

    /// Current active-request gauge value (primarily for tests).
    #[must_use]
    pub fn active_requests(&self) -> u64 {
        self.inner.active_requests.load(Ordering::Relaxed)
    }

    /// Render all metrics in Prometheus text exposition format.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn render(&self, loaded_models: u64) -> String {
        let mut out = String::new();

        let _ = writeln!(
            out,
            "# HELP bitos_requests_total Total HTTP requests by endpoint, model, and status."
        );
        let _ = writeln!(out, "# TYPE bitos_requests_total counter");
        {
            let requests = self
                .inner
                .requests
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            for ((endpoint, model, status), count) in requests.iter() {
                let _ = writeln!(
                    out,
                    "bitos_requests_total{{endpoint=\"{}\",model=\"{}\",status=\"{}\"}} {}",
                    escape_label(endpoint),
                    escape_label(model),
                    status,
                    count
                );
            }
        }

        let _ = writeln!(
            out,
            "# HELP bitos_request_duration_seconds HTTP request latency in seconds."
        );
        let _ = writeln!(out, "# TYPE bitos_request_duration_seconds histogram");
        {
            let durations = self
                .inner
                .durations
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            for ((endpoint, model), histogram) in durations.iter() {
                let endpoint = escape_label(endpoint);
                let model = escape_label(model);
                for (bound, count) in HISTOGRAM_BUCKETS.iter().zip(histogram.buckets) {
                    let _ = writeln!(
                        out,
                        "bitos_request_duration_seconds_bucket{{endpoint=\"{endpoint}\",model=\"{model}\",le=\"{bound}\"}} {count}"
                    );
                }
                let _ = writeln!(
                    out,
                    "bitos_request_duration_seconds_bucket{{endpoint=\"{endpoint}\",model=\"{model}\",le=\"+Inf\"}} {}",
                    histogram.count
                );
                let _ = writeln!(
                    out,
                    "bitos_request_duration_seconds_sum{{endpoint=\"{endpoint}\",model=\"{model}\"}} {:.6}",
                    histogram.sum
                );
                let _ = writeln!(
                    out,
                    "bitos_request_duration_seconds_count{{endpoint=\"{endpoint}\",model=\"{model}\"}} {}",
                    histogram.count
                );
            }
        }

        let _ = writeln!(
            out,
            "# HELP bitos_tokens_total Prompt and completion tokens by model."
        );
        let _ = writeln!(out, "# TYPE bitos_tokens_total counter");
        {
            let tokens = self
                .inner
                .tokens
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            for ((model, kind), count) in tokens.iter() {
                let _ = writeln!(
                    out,
                    "bitos_tokens_total{{model=\"{}\",type=\"{}\"}} {}",
                    escape_label(model),
                    escape_label(kind),
                    count
                );
            }
        }

        let _ = writeln!(
            out,
            "# HELP bitos_active_requests Currently active HTTP requests."
        );
        let _ = writeln!(out, "# TYPE bitos_active_requests gauge");
        let _ = writeln!(
            out,
            "bitos_active_requests {}",
            self.inner.active_requests.load(Ordering::Relaxed)
        );

        let _ = writeln!(
            out,
            "# HELP bitos_loaded_models Number of models currently loaded and ready."
        );
        let _ = writeln!(out, "# TYPE bitos_loaded_models gauge");
        let _ = writeln!(out, "bitos_loaded_models {loaded_models}");

        let _ = writeln!(
            out,
            "# HELP bitos_model_events_total Multi-model runtime lifecycle events."
        );
        let _ = writeln!(out, "# TYPE bitos_model_events_total counter");
        {
            let events = self
                .inner
                .model_events
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            for ((event, model), count) in events.iter() {
                let _ = writeln!(
                    out,
                    "bitos_model_events_total{{event=\"{}\",model=\"{}\"}} {}",
                    escape_label(event),
                    escape_label(model),
                    count
                );
            }
        }

        let _ = writeln!(
            out,
            "# HELP bitos_queue_depth Requests currently waiting for a concurrency slot."
        );
        let _ = writeln!(out, "# TYPE bitos_queue_depth gauge");
        let _ = writeln!(
            out,
            "bitos_queue_depth {}",
            self.inner.queue_depth.load(Ordering::Relaxed)
        );

        out
    }
}

/// RAII guard decrementing `bitos_active_requests` when dropped.
#[derive(Debug)]
pub struct ActiveRequestGuard {
    metrics: Metrics,
}

impl Drop for ActiveRequestGuard {
    fn drop(&mut self) {
        self.metrics
            .inner
            .active_requests
            .fetch_sub(1, Ordering::Relaxed);
    }
}

fn escape_label(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            '\n' => escaped.push_str("\\n"),
            other => escaped.push(other),
        }
    }
    escaped
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_prometheus_text_with_expected_metrics() {
        let metrics = Metrics::new();
        let guard = metrics.track_active_request();
        assert_eq!(metrics.active_requests(), 1);
        drop(guard);
        assert_eq!(metrics.active_requests(), 0);

        metrics.record_request("/v1/chat/completions", "nano", 200, 0.123);
        metrics.record_request("/v1/chat/completions", "nano", 200, 0.02);
        metrics.add_tokens("nano", "prompt", 5);
        metrics.add_tokens("nano", "completion", 7);
        metrics.set_queue_depth(0);
        let text = metrics.render(1);

        assert!(text.contains("bitos_requests_total{endpoint=\"/v1/chat/completions\",model=\"nano\",status=\"200\"} 2"));
        assert!(text.contains("bitos_request_duration_seconds_bucket{endpoint=\"/v1/chat/completions\",model=\"nano\",le=\"0.005\"} 0"));
        assert!(text.contains("bitos_request_duration_seconds_bucket{endpoint=\"/v1/chat/completions\",model=\"nano\",le=\"+Inf\"} 2"));
        assert!(text.contains("bitos_request_duration_seconds_count{endpoint=\"/v1/chat/completions\",model=\"nano\"} 2"));
        assert!(text.contains("bitos_tokens_total{model=\"nano\",type=\"prompt\"} 5"));
        assert!(text.contains("bitos_tokens_total{model=\"nano\",type=\"completion\"} 7"));
        assert!(text.contains("bitos_active_requests 0"));
        assert!(text.contains("bitos_loaded_models 1"));
        assert!(text.contains("bitos_queue_depth 0"));
        assert!(text.starts_with("# HELP bitos_requests_total"));
    }

    #[test]
    fn escapes_label_values() {
        assert_eq!(escape_label("a\"b\\c\nd"), "a\\\"b\\\\c\\nd");
    }
}
