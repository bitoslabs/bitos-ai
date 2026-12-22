(function (App) {
  "use strict";

  const t = van.tags;
  const { STARTERS } = App.config;
  const { $, copyText } = App.utils;
  const { applyTheme, alternateTheme } = App.theme;
  const store = App.store.createStore();
  const api = App.api;
  const ui = App.ui;

  let header;
  let sidebar;
  let conversation;
  let composer;
  let inspector;
  let palette;
  let apiKeyDialog;
  let drawers;

  let controller = null;
  let readyTimer = null;
  let authPrompted = false;

  function toast(message, tone, key) {
    ui.showToast(message, tone, key);
  }

  function log(kind, label, detail) {
    store.pushLog(kind, label, detail);
  }

  function setStatus(kind, text) {
    store.setConnection(kind, text);
  }

  function ensureChat() {
    const current = store.getActiveChat();
    if (current) return current;
    return store.ensureActiveChat();
  }

  function startNewChat(silent) {
    const chat = store.createChat();
    if (!silent) {
      drawers.closeDrawers();
      composer.focus();
    }
    return chat;
  }

  function toggleTheme() {
    const next = alternateTheme(store.theme.val);
    store.setTheme(next);
    toast(next === "dark" ? "Dark theme" : "Light theme", "", "theme");
  }

  function scheduleReadyRetry() {
    if (readyTimer) return;
    readyTimer = setTimeout(() => {
      readyTimer = null;
      if (!document.hidden) loadStatus();
    }, 2000);
  }

  async function loadStatus() {
    if (readyTimer) {
      clearTimeout(readyTimer);
      readyTimer = null;
    }
    try {
      const ready = await api.fetchReadiness();
      const probe = ready.body || {};
      store.setServer({
        ready: ready.ok ? "ready" : probe.status || "loading",
        status: probe.status || "",
        service: probe.service || "",
        version: probe.version || ""
      });

      if (!ready.ok) {
        setStatus("busy", `Model ${probe.status || "loading"}…`);
        scheduleReadyRetry();
        return;
      }

      try {
        const health = await api.fetchHealth();
        const current = store.server.val || {};
        store.setServer({
          status: health.status || current.status,
          service: health.service || current.service,
          version: health.version || current.version
        });
      } catch (_) {
        /* /health is supplementary; readiness already succeeded */
      }

      setStatus("ok", "Connected");
      await loadNodeInsights();
      await loadModels();
    } catch (_) {
      setStatus("err", "Server unreachable");
      store.setServer({ ready: "unreachable" });
      scheduleReadyRetry();
    }
  }

  async function loadNodeInsights() {
    try {
      const status = await api.fetchNodeStatus();
      store.setNodeStatus(status);
    } catch (err) {
      store.setNodeStatus(null);
      store.setNodeStatusError((err && err.message) || "unavailable");
    }
    try {
      const snapshot = await api.fetchMetricsSnapshot();
      store.setMetrics(snapshot);
    } catch (err) {
      store.setMetrics({ available: false, error: (err && err.message) || "unavailable" });
    }
  }

  async function loadModels() {
    try {
      const ids = await api.fetchModels();
      store.setModels(ids);
      log("ok", "GET /v1/models", `${ids.length} model(s): ${ids.join(", ") || "none"}`);
    } catch (err) {
      if (err && err.status === 401) {
        setStatus("err", "API key required");
        store.setComposerError(
          "This server requires an API key. Add one from the key button in the header."
        );
        if (!authPrompted) {
          authPrompted = true;
          openApiKey();
        }
        return;
      }
      setStatus("err", "Models unavailable");
      log("err", "GET /v1/models", (err && err.message) || String(err));
    }
  }

  function selectModel(id) {
    store.selectModel(id);
    log("ok", "model", `Switched to ${id}`);
    toast(`Model: ${id}`, "", "model");
  }

  function updateParams(patch) {
    store.setParams(patch);
  }

  function resetParams() {
    store.resetParams();
    toast("Parameters reset to defaults", "ok");
  }

  function clearLog() {
    store.clearLogs();
  }

  async function sendMessage(text) {
    if (store.busy.val) return;
    const content = (text !== undefined ? text : composer.getValue()).trim();
    if (!content) return;

    const chat = ensureChat();
    const chatId = chat.id;
    const isFirst = chat.messages.length === 0;
    const userMessage = App.store.createMessage("user", content);
    store.addMessage(
      chatId,
      userMessage,
      isFirst ? { title: App.store.deriveTitle(content) } : undefined
    );

    composer.clear();
    store.setComposerError("");
    conversation.scrollToBottom(true);

    const assistant = App.store.createMessage("assistant", "", store.model.val || "");
    store.addMessage(chatId, assistant);
    store.setBusy(true);
    store.setStreamingMessageId(assistant.id);
    store.setStreamingContent("");
    setStatus("busy", "Generating…");
    log(
      "req",
      "POST /v1/chat/completions",
      `${store.model.val || "default"} · ${content.slice(0, 80)}`
    );

    const abort = new AbortController();
    controller = abort;
    let accumulated = "";

    try {
      const currentChat = store.findChat(chatId);
      const messages = App.store.buildRequestMessages(
        currentChat,
        assistant.id,
        store.params.val.systemPrompt
      );
      await api.streamChat({
        messages,
        model: store.model.val,
        params: store.params.val,
        signal: abort.signal,
        onDelta: (delta) => {
          accumulated += delta;
          store.setStreamingContent(accumulated);
        }
      });

      if (!accumulated) accumulated = "*(empty response)*";
      store.updateMessage(chatId, assistant.id, { content: accumulated });
      setStatus("ok", "Connected");
      log("ok", "200 OK", `${accumulated.length} chars from ${store.model.val || "model"}`);
    } catch (err) {
      if (err && err.name === "AbortError") {
        if (accumulated) {
          store.updateMessage(chatId, assistant.id, { content: accumulated });
        } else {
          store.removeMessage(chatId, assistant.id);
        }
        log("err", "aborted", "Generation stopped by user");
        setStatus("ok", "Connected");
      } else {
        const message = (err && err.message) || String(err);
        if (accumulated) {
          store.updateMessage(chatId, assistant.id, { content: accumulated });
        } else {
          store.removeMessage(chatId, assistant.id);
        }
        store.setComposerError(message);
        setStatus("err", "Request failed");
        log("err", "error", message);
      }
    } finally {
      controller = null;
      store.clearStreaming();
      store.setBusy(false);
      composer.focus();
    }
  }

  function stopGeneration() {
    if (controller) controller.abort();
  }

  function retryMessage(id) {
    if (store.busy.val) return;
    const chat = store.getActiveChat();
    if (!chat) return;
    const index = chat.messages.findIndex((message) => message.id === id);
    if (index < 0) return;
    let userIndex = index - 1;
    while (userIndex >= 0 && chat.messages[userIndex].role !== "user") userIndex--;
    if (userIndex < 0) return;
    const text = chat.messages[userIndex].content;
    store.truncateMessages(chat.id, userIndex);
    conversation.scrollToBottom(true);
    sendMessage(text);
  }

  function selectChat(id) {
    if (!store.findChat(id)) return;
    if (store.busy.val && controller) controller.abort();
    store.selectChat(id);
    conversation.scrollToBottom(true);
    drawers.closeDrawers();
  }

  function togglePin(id) {
    if (!store.findChat(id)) return;
    const pinned = store.togglePinned(id);
    toast(pinned ? "Conversation pinned" : "Conversation unpinned", "", `pin:${id}`);
  }

  const pendingDeletes = new Set();

  async function deleteChat(id) {
    if (pendingDeletes.has(id)) return;
    const chat = store.findChat(id);
    if (!chat) return;
    pendingDeletes.add(id);
    try {
      const ok = await ui.confirmAction(
        "Delete conversation?",
        `“${App.store.chatTitle(chat)}” will be removed from this browser. This cannot be undone.`
      );
      if (!ok) return;
      if (store.activeId.val === id && controller) controller.abort();
      store.deleteChat(id);
      toast("Conversation deleted", "ok");
    } finally {
      pendingDeletes.delete(id);
    }
  }

  async function clearConversation() {
    const chat = store.getActiveChat();
    if (!chat) return;
    if (!chat.messages.length) {
      toast("Conversation is already empty");
      return;
    }
    const ok = await ui.confirmAction(
      "Clear conversation?",
      `All messages in “${App.store.chatTitle(chat)}” will be removed. The conversation stays in your sidebar.`
    );
    if (!ok) return;
    if (controller) controller.abort();
    store.clearMessages(chat.id);
    toast("Conversation cleared", "ok");
  }

  function deleteMessage(msgId) {
    const chat = store.getActiveChat();
    if (!chat) return;
    store.removeMessage(chat.id, msgId);
  }

  function copyMessage(message) {
    copyText(message.content).then(() => toast("Copied to clipboard", "ok"));
  }

  function exportChat(format) {
    if (header) header.closeMenus();
    const chat = store.getActiveChat();
    if (!chat || !chat.messages.length) {
      toast("Nothing to export yet", "warn");
      return;
    }
    let content;
    let mime;
    let ext;
    if (format === "json") {
      content = JSON.stringify(
        { app: "bitos-ai", model: store.model.val, params: store.params.val, chat },
        null,
        2
      );
      mime = "application/json";
      ext = "json";
    } else {
      content =
        `# ${App.store.chatTitle(chat)}\n\n` +
        chat.messages
          .map((message) => {
            const who =
              message.role === "user"
                ? "You"
                : `Assistant (${message.model || store.model.val || "bitos"})`;
            return `### ${who}\n\n${message.content}\n`;
          })
          .join("\n---\n\n");
      mime = "text/markdown";
      ext = "md";
    }
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `bitos-chat-${chat.id}.${ext}`;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    toast(`Exported conversation as .${ext}`, "ok");
  }

  function openApiKey() {
    if (header) header.closeMenus();
    apiKeyDialog.open(api.getApiKey());
  }

  function saveApiKey(value) {
    api.setApiKey(value);
    authPrompted = false;
    store.setApiKeyConfigured(api.hasApiKey());
    store.setComposerError("");
    toast(api.hasApiKey() ? "API key saved for this session" : "API key cleared", "ok", "api-key");
    loadStatus();
  }

  function clearApiKey() {
    api.clearApiKey();
    authPrompted = false;
    store.setApiKeyConfigured(false);
    toast("API key cleared", "ok", "api-key");
    loadStatus();
  }

  function paletteCommands() {
    const commands = [
      { icon: "➕", label: "New chat", hint: "⌘N", run: () => startNewChat() },
      { icon: "🔆", label: "Toggle light / dark theme", hint: "Theme", run: toggleTheme },
      { icon: "🔑", label: "Set API key", hint: "Auth", run: openApiKey },
      {
        icon: "⚙",
        label: "Open parameters",
        hint: "Inspector",
        run: () => openInspectorTab("params")
      },
      {
        icon: "🩺",
        label: "Open server status",
        hint: "Inspector",
        run: () => openInspectorTab("status")
      },
      {
        icon: "🛰",
        label: "Open Nostr identity & relays (preview)",
        hint: "Inspector",
        run: () => openInspectorTab("nostr")
      },
      {
        icon: "⚡",
        label: "Open DVM settings (preview)",
        hint: "Inspector",
        run: () => openInspectorTab("dvm")
      },
      { icon: "⬇", label: "Export chat as Markdown", hint: "Export", run: () => exportChat("md") },
      { icon: "⬇", label: "Export chat as JSON", hint: "Export", run: () => exportChat("json") },
      {
        icon: "🗑",
        label: "Clear current conversation",
        hint: "Danger",
        run: clearConversation
      }
    ];
    store.models.val.forEach((id) => {
      commands.push({
        icon: "🤖",
        label: `Switch to ${id}`,
        hint: "Model",
        run: () => selectModel(id)
      });
    });
    store.chats.val.forEach((chat) => {
      commands.push({
        icon: "💬",
        label: `Jump to: ${App.store.chatTitle(chat)}`,
        hint: "Chat",
        run: () => selectChat(chat.id)
      });
    });
    return commands;
  }

  function openPalette() {
    if (header) header.closeMenus();
    palette.open();
  }

  function openInspectorTab(name) {
    inspector.openTab(name);
  }

  function openParamsPanel() {
    inspector.openTab("params");
    setTimeout(() => {
      const el = $("temperature");
      if (el) el.focus();
    }, 30);
  }

  function openSystemPanel() {
    inspector.openTab("params");
    setTimeout(() => {
      const el = $("systemPrompt");
      if (el) el.focus();
    }, 30);
  }

  const actions = {
    startNewChat,
    selectChat,
    togglePin,
    deleteChat,
    openInspectorTab,
    refreshStatus: () => {
      loadStatus();
      toast("Refreshing status…");
    },
    refreshModels: () => {
      loadStatus();
    },
    selectModel,
    exportChat,
    clearConversation,
    openApiKey,
    openPalette,
    sendStarter: (index) => {
      const starter = STARTERS[index];
      if (starter) sendMessage(starter.prompt);
    },
    copyMessage,
    retryMessage,
    deleteMessage,
    sendMessage: () => sendMessage(),
    stopGeneration,
    openParamsPanel,
    openSystemPanel,
    updateParams,
    resetParams,
    clearLog,
    clearError: () => store.setComposerError(""),
    toggleTheme
  };

  function bindGlobalEvents() {
    document.addEventListener("keydown", (event) => {
      if (event.defaultPrevented) return;
      const mod = event.metaKey || event.ctrlKey;
      const key = (event.key || "").toLowerCase();
      if (mod && key === "k") {
        event.preventDefault();
        if (palette.isOpen()) palette.close();
        else openPalette();
        return;
      }
      if (mod && key === "n") {
        event.preventDefault();
        startNewChat();
        return;
      }
      if (event.key === "Escape") {
        if (palette.isOpen()) {
          palette.close();
          return;
        }
        if (apiKeyDialog.isOpen()) {
          apiKeyDialog.close();
          return;
        }
        if (ui.isConfirmOpen()) return;
        if (composer && composer.closeTemplates) composer.closeTemplates();
        if (header) header.closeMenus();
        drawers.closeDrawers();
      }
    });

    window.addEventListener("resize", drawers.handleResize);
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden && (!store.server.val || store.server.val.ready !== "ready")) {
        loadStatus();
      }
    });
  }

  function init() {
    store.ensureActiveChat();
    drawers = ui.createDrawers();

    van.derive(() => {
      applyTheme(store.theme.val);
    });

    apiKeyDialog = ui.createApiKeyDialog({ onSave: saveApiKey, onClear: clearApiKey });
    inspector = ui.createInspector({ store, actions, drawers });
    sidebar = ui.createSidebar({ store, actions, drawers });
    header = ui.createHeader({ store, actions, drawers });
    conversation = ui.createConversation({ store, actions });
    composer = ui.createComposer({ store, actions });
    palette = ui.createCommandPalette({ getCommands: paletteCommands });

    const scrim = t.div({
      id: "scrim",
      class: () => "scrim" + (drawers.scrimOpen.val ? " show" : ""),
      onclick: () => drawers.closeDrawers()
    });

    const main = t.main(
      { class: "main" },
      header.el,
      conversation.el,
      composer.el
    );

    const appEl = t.div({ class: "app" }, sidebar.el, main, inspector.el);
    const root = $("root");
    van.add(
      root,
      t.div({ class: "ambient" }),
      scrim,
      appEl,
      palette.el,
      apiKeyDialog.el
    );

    bindGlobalEvents();
    loadStatus();
  }

  init();
})(globalThis.BitosUI = globalThis.BitosUI || {});
