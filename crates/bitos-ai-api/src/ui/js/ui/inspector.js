(function (App) {
  "use strict";

  const t = van.tags;
  const { icons } = App;

  function createInspector({ store, actions, drawers }) {
    const activeTab = van.state("status");

    function switchTab(name) {
      if (["status", "params", "log", "nostr", "dvm"].includes(name)) {
        activeTab.val = name;
      }
    }

    function previewNote(text) {
      return t.p({ class: "preview-note" }, text);
    }

    function openTab(name) {
      drawers.openDrawer("inspector");
      switchTab(name);
    }

    function kv(label, value, id) {
      return t.div(
        { class: "kv" },
        t.span({}, label),
        t.b({ id }, value)
      );
    }

    const refreshBtn = t.button(
      {
        class: "mini-btn",
        id: "refreshStatus",
        type: "button",
        title: "Refresh status",
        "aria-label": "Refresh status",
        onclick: () => actions.refreshStatus()
      },
      "↻"
    );

    function metricValue(key) {
      const snapshot = store.metrics.val;
      if (!snapshot || !snapshot.available || !snapshot.values) return "—";
      return String(snapshot.values[key]);
    }

    function nodeWorkerSummary() {
      const status = store.nodeStatus.val;
      if (!status) {
        return store.nodeStatusError.val ? `unavailable (${store.nodeStatusError.val})` : "—";
      }
      const worker = status.worker;
      if (!worker || !worker.available) return "inactive (no worker attached)";
      const cfg = worker.config;
      const thresholds = cfg
        ? ` · cpu≤${cfg.max_cpu_percent}% ram≤${cfg.max_ram_mb}MB temp≤${cfg.max_temp_celsius}C`
        : "";
      return `${worker.state} · accept_jobs=${worker.accept_new_jobs} · in_flight=${worker.in_flight_jobs}${thresholds}`;
    }

    function loadedModelsSummary() {
      const status = store.nodeStatus.val;
      const models = status && status.models;
      if (!models) return "—";
      const ids = (models.loaded || []).map((entry) => entry.id).filter(Boolean);
      return `${models.loaded_count || ids.length}/${models.max_loaded_models || 1} · ${ids.join(", ") || "none"}`;
    }

    function nodeHardwareSummary() {
      const status = store.nodeStatus.val;
      const hw = status && status.hardware;
      if (!hw) return "—";
      return `${hw.cpu_arch || "cpu"} · ${hw.cores || 0} cores · ${hw.ram_mb || 0}MB RAM · ${hw.cpu_model || "unknown"}`;
    }

    const statusPanel = t.div(
      {
        id: "panel-status",
        class: () => "tab-panel" + (activeTab.val === "status" ? " active" : ""),
        role: "tabpanel",
        "aria-labelledby": "tab-status"
      },
      t.div(
        { class: "card" },
        t.div({ class: "card-title" }, "Server health ", refreshBtn),
        kv("Readiness (/health/ready)", () => (store.server.val && store.server.val.ready) || "—", "stReady"),
        kv("Status", () => (store.server.val && store.server.val.status) || "—", "stStatus"),
        kv("Service", () => (store.server.val && store.server.val.service) || "—", "stService"),
        kv("Version", () => (store.server.val && store.server.val.version) || "—", "stVersion")
      ),
      t.div(
        { class: "card" },
        t.div({ class: "card-title" }, "Active model"),
        kv("Model id", () => store.model.val || "—", "stModel"),
        kv("Available", () => String(store.models.val.length), "stCount"),
        kv("Auth", () => (store.apiKeyConfigured.val ? "Bearer key" : "None"), "stAuth")
      ),
      t.div(
        { class: "card" },
        t.div({ class: "card-title" }, "Node & Worker"),
        kv("Local npub", () => (store.nodeStatus.val && store.nodeStatus.val.npub) || "Not configured", "nodeNpub"),
        kv("Loaded models", loadedModelsSummary, "nodeLoadedModels"),
        kv("Worker idle-guard", nodeWorkerSummary, "nodeWorkerState"),
        kv("Relays", () => {
          const relays = store.nodeStatus.val && store.nodeStatus.val.relays;
          if (!relays) return "—";
          return `${relays.connected}/${relays.total} connected`;
        }, "nodeRelays"),
        kv("Hardware", nodeHardwareSummary, "nodeHardware"),
        kv("Node status API", () => (store.nodeStatus.val ? "/v1/node/status" : store.nodeStatusError.val || "—"), "nodeStatusSource")
      ),
      t.div(
        { class: "card" },
        t.div({ class: "card-title" }, "Metrics snapshot (/metrics)"),
        kv("Requests total", () => metricValue("requestsTotal"), "nodeMetricRequests"),
        kv("Active requests", () => metricValue("activeRequests"), "nodeMetricActive"),
        kv("Queue depth", () => metricValue("queueDepth"), "nodeMetricQueue"),
        kv("Loaded models", () => metricValue("loadedModels"), "nodeMetricModels"),
        kv("Tokens total", () => metricValue("tokensTotal"), "nodeMetricTokens"),
        t.p(
          { class: "preview-note", id: "nodeMetricsNote" },
          () =>
            store.metricsError.val
              ? `Metrics unavailable: ${store.metricsError.val}`
              : "Metrics are read from the same-origin Prometheus /metrics endpoint."
        )
      )
    );

    const temperature = t.input({
      id: "temperature",
      type: "range",
      min: "0",
      max: "1.5",
      step: "0.05",
      value: String(store.params.val.temperature),
      oninput: (event) => actions.updateParams({ temperature: Number(event.target.value) })
    });

    const topP = t.input({
      id: "topP",
      type: "range",
      min: "0",
      max: "1",
      step: "0.05",
      value: String(store.params.val.topP),
      oninput: (event) => actions.updateParams({ topP: Number(event.target.value) })
    });

    const maxTokens = t.input({
      id: "maxTokens",
      type: "number",
      min: "1",
      max: "32768",
      step: "1",
      value: String(store.params.val.maxTokens),
      inputmode: "numeric",
      oninput: (event) => {
        const n = Math.max(1, Math.min(32768, Math.floor(Number(event.target.value) || 1)));
        actions.updateParams({ maxTokens: n });
      }
    });

    const systemPrompt = t.textarea({
      id: "systemPrompt",
      rows: 4,
      placeholder: "Optional instructions sent before every conversation…",
      value: store.params.val.systemPrompt || "",
      oninput: (event) => actions.updateParams({ systemPrompt: event.target.value })
    });

    const paramsPanel = t.div(
      {
        id: "panel-params",
        class: () => "tab-panel" + (activeTab.val === "params" ? " active" : ""),
        role: "tabpanel",
        "aria-labelledby": "tab-params"
      },
      t.div(
        { class: "card" },
        t.div({ class: "card-title" }, "Sampling"),
        t.div(
          { class: "field" },
          t.div(
            { class: "field-head" },
            t.label({ for: "temperature" }, "Temperature"),
            t.span({ id: "temperatureVal", class: "val" }, () =>
              Number(store.params.val.temperature).toFixed(2)
            )
          ),
          temperature
        ),
        t.div(
          { class: "field" },
          t.div(
            { class: "field-head" },
            t.label({ for: "topP" }, "Top-p"),
            t.span({ id: "topPVal", class: "val" }, () =>
              Number(store.params.val.topP).toFixed(2)
            )
          ),
          topP
        ),
        t.div(
          { class: "field" },
          t.div(
            { class: "field-head" },
            t.label({ for: "maxTokens" }, "Max tokens")
          ),
          maxTokens
        )
      ),
      t.div(
        { class: "card" },
        t.div({ class: "card-title" }, "System prompt"),
        t.div(
          { class: "field" },
          t.label({ class: "sr-only", for: "systemPrompt" }, "System prompt"),
          systemPrompt
        )
      ),
      t.div(
        { class: "card" },
        t.button(
          {
            class: "btn-ghost",
            id: "resetParams",
            type: "button",
            onclick: () => actions.resetParams()
          },
          "Reset to defaults"
        )
      )
    );

    const logList = t.div({ class: "log-list", id: "logList" });

    van.derive(() => {
      const logs = store.logs.val;
      if (!logs.length) {
        logList.replaceChildren(t.div({ class: "list-empty" }, "No requests yet."));
        return;
      }
      logList.replaceChildren(
        ...logs.map((item) => {
          const cls = item.kind === "ok" ? " ok" : item.kind === "err" ? " err" : "";
          return t.div(
            { class: "log-item" },
            t.div(
              { class: "log-top" },
              t.span({ class: "log-kind" + cls }, item.label),
              t.span({ class: "log-time" }, item.time)
            ),
            t.div({ class: "log-body" }, item.detail)
          );
        })
      );
    });

    van.derive(() => {
      const snapshot = store.paramsSnapshot.val;
      if (temperature.value !== String(snapshot.temperature)) {
        temperature.value = String(snapshot.temperature);
      }
      if (topP.value !== String(snapshot.topP)) topP.value = String(snapshot.topP);
      if (maxTokens.value !== String(snapshot.maxTokens)) {
        maxTokens.value = String(snapshot.maxTokens);
      }
      if (systemPrompt.value !== (snapshot.systemPrompt || "")) {
        systemPrompt.value = snapshot.systemPrompt || "";
      }
    });

    const logPanel = t.div(
      {
        id: "panel-log",
        class: () => "tab-panel" + (activeTab.val === "log" ? " active" : ""),
        role: "tabpanel",
        "aria-labelledby": "tab-log"
      },
      t.div(
        { class: "card" },
        t.div(
          { class: "card-title" },
          "Request activity ",
          t.button(
            {
              class: "mini-btn",
              id: "clearLog",
              type: "button",
              title: "Clear activity log",
              onclick: () => actions.clearLog()
            },
            "Clear"
          )
        ),
        logList
      )
    );

    const nostrPanel = t.div(
      {
        id: "panel-nostr",
        class: () => "tab-panel" + (activeTab.val === "nostr" ? " active" : ""),
        role: "tabpanel",
        "aria-labelledby": "tab-nostr"
      },
      t.div(
        { class: "card" },
        t.div(
          { class: "card-title" },
          "Nostr identity (NIP-01) ",
          t.button(
            {
              class: "mini-btn",
              type: "button",
              disabled: true,
              title: "Key generation is coming soon"
            },
            "Regenerate"
          )
        ),
        t.div(
          { class: "field" },
          t.div(
            { class: "field-head" },
            t.label({ for: "inspectorNpub" }, "Public key (npub)"),
            t.span({ class: "val muted" }, "public")
          ),
          t.div(
            { class: "input-row" },
            t.input({
              id: "inspectorNpub",
              class: "mono-input",
              type: "text",
              disabled: true,
              placeholder: "Not configured on this node",
              "aria-label": "Nostr public key"
            }),
            t.button(
              {
                class: "btn-mini",
                type: "button",
                disabled: true,
                title: "Copy npub is not available in this view"
              },
              "Copy"
            )
          )
        ),
        t.div(
          { class: "field" },
          t.div(
            { class: "field-head" },
            t.label({ for: "inspectorNsec" }, "Private key (nsec)"),
            t.span({ class: "val muted" }, "hidden")
          ),
          t.div(
            { class: "input-row" },
            t.input({
              id: "inspectorNsec",
              class: "mono-input",
              type: "password",
              disabled: true,
              placeholder: "Not configured — preview only",
              "aria-label": "Nostr private key (preview)"
            }),
            t.button(
              {
                class: "btn-mini",
                type: "button",
                disabled: true,
                title: "Key visibility is coming soon"
              },
              "Show"
            )
          )
        ),
        previewNote(
          "The public npub is reported by /v1/node/status when the node exposes a public identity; private keys never leave the server."
        )
      ),
      t.div(
        { class: "card" },
        t.div(
          { class: "card-title" },
          "Active relays ",
          t.button(
            {
              class: "mini-btn",
              type: "button",
              disabled: true,
              title: "Relay ping is coming soon"
            },
            "Ping All"
          )
        ),
        t.div(
          { class: "preview-list" },
          ...["wss://relay.damus.io", "wss://relay.primal.net"].map((url) =>
            t.div(
              { class: "relay-row is-preview" },
              t.span({ class: "dot" }),
              t.code({ class: "relay-url" }, url),
              t.span({ class: "preview-meta" }, "preview"),
              t.button(
                {
                  class: "mini-btn",
                  type: "button",
                  disabled: true,
                  title: "Relay toggling is coming soon",
                  "aria-label": "Toggle relay (coming soon)"
                },
                "⇄"
              )
            )
          )
        ),
        previewNote(
          "Relay mesh is preview-only; no Nostr WebSocket connections are made by this page."
        )
      ),
      t.div(
        { class: "card" },
        t.div(
          { class: "card-title" },
          "Signed event feed ",
          t.button(
            {
              class: "mini-btn",
              type: "button",
              disabled: true,
              title: "Event log is coming soon"
            },
            "Clear"
          )
        ),
        t.div(
          { class: "list-empty" },
          "Signed Nostr events will appear here once relay integration is enabled."
        ),
        t.div(
          { class: "preview-chips" },
          t.span({ class: "preview-chip" }, "kind:5050 job request"),
          t.span({ class: "preview-chip" }, "kind:6050 AI result"),
          t.span({ class: "preview-chip" }, "kind:9735 zap receipt")
        )
      )
    );

    van.derive(() => {
      const npubInput = document.getElementById("inspectorNpub");
      if (!npubInput) return;
      const npub = (store.nodeStatus.val && store.nodeStatus.val.npub) || "";
      if (npubInput.value !== npub) npubInput.value = npub;
    });

    const dvmPanel = t.div(
      {
        id: "panel-dvm",
        class: () => "tab-panel" + (activeTab.val === "dvm" ? " active" : ""),
        role: "tabpanel",
        "aria-labelledby": "tab-dvm"
      },
      t.div(
        { class: "card" },
        t.div(
          { class: "card-title" },
          "NIP-90 routing ",
          t.span({ class: "soon-pill" }, "preview")
        ),
        t.div(
          { class: "preview-list" },
          ...[
            ["Llama-3.3-70B (DVM)", "2 sats"],
            ["DeepSeek-R1 (Decentralized)", "5 sats"],
            ["Mistral-Large (Local/Edge)", "3 sats"]
          ].map(([name, cost]) =>
            t.button(
              {
                class: "preview-row",
                type: "button",
                disabled: true,
                title: "NIP-90 DVM routing is coming soon"
              },
              t.span({ class: "preview-row-main" }, "🤖 ", name),
              t.span({ class: "preview-row-meta" }, `⚡ ${cost}`)
            )
          )
        ),
        previewNote(
          "Preview only — chat currently routes to the local models returned by /v1/models."
        )
      ),
      t.div(
        { class: "card" },
        t.div(
          { class: "card-title" },
          "⚡ Lightning DVM budget ",
          t.span({ class: "soon-pill" }, "preview")
        ),
        t.div(
          { class: "kv" },
          t.span({}, "Balance"),
          t.b({}, "— sats")
        ),
        t.div(
          { class: "field" },
          t.div(
            { class: "field-head" },
            t.label({ for: "zapBudgetSlider" }, "Max auto-zap per query"),
            t.span({ class: "val muted" }, "21 sats · preview")
          ),
          t.input({
            id: "zapBudgetSlider",
            type: "range",
            min: "1",
            max: "100",
            step: "1",
            value: "21",
            disabled: true,
            "aria-label": "Lightning budget per query (preview)"
          })
        ),
        t.button(
          {
            class: "btn-ghost is-soon",
            id: "satsFaucetBtn",
            type: "button",
            disabled: true,
            title: "Lightning wallet faucet is coming soon"
          },
          "+ Faucet (coming soon)"
        ),
        previewNote("Lightning wallets and zaps are not connected in this build.")
      ),
      t.div(
        { class: "card" },
        t.div({ class: "card-title" }, "Sampling defaults"),
        previewNote("DVM sampling will share the local parameters while the chat runs locally."),
        t.button(
          {
            class: "btn-ghost",
            type: "button",
            onclick: () => switchTab("params")
          },
          "Open Parameters"
        )
      )
    );

    const tabDefs = [
      { name: "status", label: "Status" },
      { name: "params", label: "Parameters" },
      { name: "log", label: "Activity" },
      { name: "nostr", label: "Nostr" },
      { name: "dvm", label: "DVM" }
    ];

    const tabs = t.div(
      { class: "tabs", role: "tablist" },
      ...tabDefs.map((tab) =>
        t.button(
          {
            class: () => "tab" + (activeTab.val === tab.name ? " active" : ""),
            id: "tab-" + tab.name,
            type: "button",
            role: "tab",
            "aria-selected": () => (activeTab.val === tab.name ? "true" : "false"),
            "aria-controls": "panel-" + tab.name,
            "data-tab": tab.name,
            onclick: () => switchTab(tab.name)
          },
          tab.label
        )
      )
    );

    const inspectorEl = t.aside(
      {
        id: "inspector",
        class: () => "inspector glass" + (drawers.inspectorOpen.val ? " open" : ""),
        "aria-label": "Inspector"
      },
      t.div(
        { class: "inspector-head" },
        t.div(
          { class: "inspector-title" },
          t.span({
            id: "inspectorDot",
            class: () =>
              "dot" + (store.connection.val.kind ? ` ${store.connection.val.kind}` : "")
          }),
          "Inspector"
        ),
        t.button(
          {
            class: "icon-btn",
            id: "inspectorClose",
            type: "button",
            title: "Close inspector",
            "aria-label": "Close inspector",
            onclick: () => drawers.closeDrawers()
          },
          icons.close(16)
        )
      ),
      tabs,
      t.div(
        { class: "tab-panels" },
        statusPanel,
        paramsPanel,
        logPanel,
        nostrPanel,
        dvmPanel
      )
    );

    return { el: inspectorEl, switchTab, openTab };
  }

  App.ui = App.ui || {};
  App.ui.createInspector = createInspector;
})(globalThis.BitosUI = globalThis.BitosUI || {});
