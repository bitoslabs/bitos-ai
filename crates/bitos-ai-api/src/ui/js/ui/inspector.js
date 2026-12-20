(function (App) {
  "use strict";

  const t = van.tags;
  const { icons } = App;

  function createInspector({ store, actions, drawers }) {
    const activeTab = van.state("status");

    function switchTab(name) {
      if (name === "status" || name === "params" || name === "log") {
        activeTab.val = name;
      }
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
        kv("Readiness", () => (store.server.val && store.server.val.ready) || "—", "stReady"),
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

    const tabDefs = [
      { name: "status", label: "Status" },
      { name: "params", label: "Parameters" },
      { name: "log", label: "Activity" }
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
      t.div({ class: "tab-panels" }, statusPanel, paramsPanel, logPanel)
    );

    return { el: inspectorEl, switchTab, openTab };
  }

  App.ui = App.ui || {};
  App.ui.createInspector = createInspector;
})(globalThis.BitosUI = globalThis.BitosUI || {});
