(function (App) {
  "use strict";

  /* The optional Bearer key lives only in this reactive in-memory state (never persisted). */
  const apiKey = van.state("");

  function setApiKey(value) {
    apiKey.val = String(value || "").trim();
  }

  function clearApiKey() {
    apiKey.val = "";
  }

  function getApiKey() {
    return apiKey.val;
  }

  function hasApiKey() {
    return apiKey.val.length > 0;
  }

  function authHeaders(extra) {
    const headers = { ...(extra || {}) };
    if (apiKey.val) headers.Authorization = `Bearer ${apiKey.val}`;
    return headers;
  }

  function httpError(message, status) {
    const err = new Error(message);
    if (status) err.status = status;
    return err;
  }

  async function fetchReadiness() {
    const res = await fetch("/health/ready", { headers: authHeaders() });
    let body = {};
    try {
      body = await res.json();
    } catch (_) {
      /* non-JSON probe body */
    }
    return { ok: res.ok, body };
  }

  async function fetchHealth() {
    const res = await fetch("/health", { headers: authHeaders() });
    if (!res.ok) throw httpError(`health HTTP ${res.status}`, res.status);
    return res.json();
  }

  async function fetchModels() {
    const res = await fetch("/v1/models", { headers: authHeaders() });
    if (res.status === 401) throw httpError("authentication required", 401);
    if (!res.ok) throw httpError(`HTTP ${res.status}`, res.status);
    const data = await res.json();
    return Array.isArray(data && data.data)
      ? data.data.map((m) => m && m.id).filter(Boolean)
      : [];
  }

  async function fetchNodeStatus() {
    const res = await fetch("/v1/node/status", { headers: authHeaders() });
    if (res.status === 401) throw httpError("authentication required", 401);
    if (!res.ok) throw httpError(`HTTP ${res.status}`, res.status);
    return res.json();
  }

  function parseMetricsText(text) {
    const sums = {};
    const tokenSums = { prompt: 0, completion: 0 };
    const lines = String(text || "").split("\n");
    for (const raw of lines) {
      const line = raw.trim();
      if (!line || line.charAt(0) === "#") continue;
      const match = line.match(/^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eE]+)/);
      if (!match) continue;
      const name = match[1];
      const labels = match[2] || "";
      const value = Number(match[3]);
      if (!Number.isFinite(value)) continue;
      sums[name] = (sums[name] || 0) + value;
      if (name === "bitos_tokens_total") {
        if (labels.indexOf('type="prompt"') !== -1) tokenSums.prompt += value;
        else if (labels.indexOf('type="completion"') !== -1) tokenSums.completion += value;
      }
    }
    return {
      requestsTotal: sums.bitos_requests_total || 0,
      tokensPrompt: tokenSums.prompt,
      tokensCompletion: tokenSums.completion,
      tokensTotal: tokenSums.prompt + tokenSums.completion,
      activeRequests: sums.bitos_active_requests || 0,
      loadedModels: sums.bitos_loaded_models || 0,
      queueDepth: sums.bitos_queue_depth || 0,
      seriesCount: Object.keys(sums).length
    };
  }

  async function fetchMetricsSnapshot() {
    const res = await fetch("/metrics", { headers: authHeaders() });
    if (res.status === 404) return { available: false, error: "disabled" };
    if (res.status === 401 || res.status === 403) {
      return { available: false, error: "metrics auth required" };
    }
    if (!res.ok) return { available: false, error: `HTTP ${res.status}` };
    const text = await res.text();
    return { available: true, values: parseMetricsText(text) };
  }

  async function readSseStream(res, onDelta) {
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let dataLines = [];
    let done = false;

    function dispatch() {
      if (!dataLines.length) return;
      const payload = dataLines.join("\n");
      dataLines = [];
      if (payload === "[DONE]") {
        done = true;
        return;
      }
      let parsed;
      try {
        parsed = JSON.parse(payload);
      } catch (_) {
        return;
      }
      if (parsed && parsed.error && parsed.error.message) {
        throw httpError(parsed.error.message);
      }
      const choice = parsed && parsed.choices && parsed.choices[0];
      const delta = choice && choice.delta && choice.delta.content;
      if (delta) onDelta(delta);
    }

    while (!done) {
      const step = await reader.read();
      if (step.done) buffer += decoder.decode();
      else buffer += decoder.decode(step.value, { stream: true });

      let nl;
      while ((nl = buffer.indexOf("\n")) !== -1) {
        const line = buffer.slice(0, nl).replace(/\r$/, "");
        buffer = buffer.slice(nl + 1);
        if (line === "") dispatch();
        else if (line.indexOf("data:") === 0) dataLines.push(line.slice(5).replace(/^ /, ""));
        if (done) break;
      }
      if (step.done) break;
    }
    if (done) {
      try {
        await reader.cancel();
      } catch (_) {
        /* stream already closed */
      }
    }
  }

  async function streamChat({ messages, model, params, signal, onDelta }) {
    const payload = {
      messages,
      stream: true,
      temperature: params.temperature,
      top_p: params.topP,
      max_tokens: params.maxTokens
    };
    if (model) payload.model = model;

    const res = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: authHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify(payload),
      signal
    });

    if (!res.ok) {
      let message = `Request failed (${res.status})`;
      try {
        const errBody = await res.json();
        if (errBody && errBody.error && errBody.error.message) {
          message = errBody.error.message;
        }
      } catch (_) {
        /* non-JSON error body */
      }
      if (res.status === 401) message += " — add a valid API key from the key button.";
      if (res.status === 429) message += " — the server is busy, try again shortly.";
      throw httpError(message, res.status);
    }

    const type = res.headers.get("content-type") || "";
    if (type.indexOf("text/event-stream") === -1) {
      const data = await res.json();
      const choice = data && data.choices && data.choices[0];
      const content = (choice && choice.message && choice.message.content) || "";
      if (content) onDelta(content);
      return;
    }
    if (!res.body) throw httpError("Streaming response has no body.");
    await readSseStream(res, onDelta);
  }

  App.api = {
    setApiKey,
    clearApiKey,
    getApiKey,
    hasApiKey,
    fetchReadiness,
    fetchHealth,
    fetchModels,
    fetchNodeStatus,
    fetchMetricsSnapshot,
    parseMetricsText,
    streamChat
  };
})(globalThis.BitosUI = globalThis.BitosUI || {});
