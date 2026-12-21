(function (App) {
  "use strict";

  const { DEFAULT_PARAMS, MAX_LOG_ENTRIES, STORAGE_KEY } = App.config;
  const { formatClock, uid } = App.utils;
  const { initialTheme } = App.theme;

  function loadPersisted() {
    const state = {
      chats: [],
      activeId: null,
      model: "",
      params: { ...DEFAULT_PARAMS },
      theme: null
    };

    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return state;
      const saved = JSON.parse(raw);
      if (Array.isArray(saved.chats)) {
        state.chats = saved.chats.filter(
          (chat) => chat && typeof chat.id === "string" && Array.isArray(chat.messages)
        );
      }
      if (typeof saved.activeId === "string") state.activeId = saved.activeId;
      if (typeof saved.model === "string") state.model = saved.model;
      if (saved.params) state.params = { ...DEFAULT_PARAMS, ...saved.params };
      if (saved.theme === "light" || saved.theme === "dark") state.theme = saved.theme;
    } catch (_) {
      /* corrupted or unavailable storage: start fresh */
    }
    return state;
  }

  function persist(snapshot) {
    try {
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          chats: snapshot.chats,
          activeId: snapshot.activeId,
          model: snapshot.model,
          params: snapshot.params,
          theme: snapshot.theme
        })
      );
    } catch (_) {
      /* storage unavailable */
    }
  }

  function chatTitle(chat) {
    return chat.title && chat.title.trim() ? chat.title : "New conversation";
  }

  function deriveTitle(text) {
    const clean = text.replace(/\s+/g, " ").trim();
    return clean.slice(0, 42) + (clean.length > 42 ? "…" : "");
  }

  function createMessage(role, content, model) {
    const message = { id: uid("m"), role, content, ts: Date.now() };
    if (model) message.model = model;
    return message;
  }

  function searchChats(chats, query) {
    const q = query.toLowerCase().trim();
    const matches = q
      ? chats.filter(
          (chat) =>
            chatTitle(chat).toLowerCase().includes(q) ||
            chat.messages.some((m) => String(m.content || "").toLowerCase().includes(q))
        )
      : chats.slice();
    return matches.sort((a, b) => {
      if (Boolean(b.pinned) !== Boolean(a.pinned)) return b.pinned ? 1 : -1;
      return (b.updatedAt || 0) - (a.updatedAt || 0);
    });
  }

  function buildRequestMessages(chat, excludeId, systemPrompt) {
    const messages = [];
    const system = String(systemPrompt || "").trim();
    if (system) messages.push({ role: "system", content: system });
    chat.messages.forEach((m) => {
      if (m.id === excludeId || !m.content) return;
      messages.push({ role: m.role, content: m.content });
    });
    return messages;
  }

  function createStore() {
    const saved = loadPersisted();
    const chats = van.state(saved.chats);
    const activeId = van.state(saved.activeId);
    const model = van.state(saved.model);
    const models = van.state([]);
    const params = van.state({ ...saved.params });
    const paramsSnapshot = van.state({ ...saved.params });
    const logs = van.state([]);
    const theme = van.state(initialTheme(saved.theme));
    const server = van.state(null);
    const connection = van.state({ kind: "", text: "Connecting…" });
    const busy = van.state(false);
    const composerError = van.state("");
    const searchQuery = van.state("");
    const streamingMessageId = van.state(null);
    const streamingContent = van.state("");
    const apiKeyConfigured = van.state(false);
    const nodeStatus = van.state(null);
    const nodeStatusError = van.state("");
    const metrics = van.state(null);
    const metricsError = van.state("");

    van.derive(() => {
      persist({
        chats: chats.val,
        activeId: activeId.val,
        model: model.val,
        params: params.val,
        theme: theme.val
      });
    });

    function findChat(id) {
      return chats.val.find((chat) => chat.id === id) || null;
    }

    function getActiveChat() {
      return findChat(activeId.val);
    }

    function replaceChat(id, updater) {
      chats.val = chats.val.map((chat) => (chat.id === id ? updater(chat) : chat));
    }

    function createChat() {
      const chat = {
        id: uid("chat"),
        title: "New conversation",
        pinned: false,
        updatedAt: Date.now(),
        messages: []
      };
      chats.val = [chat, ...chats.val];
      activeId.val = chat.id;
      return chat;
    }

    function ensureActiveChat() {
      const current = getActiveChat();
      if (current) return current;
      if (chats.val.length) {
        activeId.val = chats.val[0].id;
        return chats.val[0];
      }
      return createChat();
    }

    function selectChat(id) {
      if (findChat(id)) activeId.val = id;
    }

    function deleteChat(id) {
      const next = chats.val.filter((chat) => chat.id !== id);
      chats.val = next;
      if (activeId.val === id) activeId.val = next.length ? next[0].id : null;
      return ensureActiveChat();
    }

    function addMessage(chatId, message, options) {
      replaceChat(chatId, (chat) => {
        const next = {
          ...chat,
          messages: [...chat.messages, message],
          updatedAt: message.ts || Date.now()
        };
        if (options && typeof options.title === "string") next.title = options.title;
        return next;
      });
    }

    function updateMessage(chatId, id, patch) {
      replaceChat(chatId, (chat) => ({
        ...chat,
        updatedAt: Date.now(),
        messages: chat.messages.map((message) =>
          message.id === id ? { ...message, ...patch } : message
        )
      }));
    }

    function removeMessage(chatId, id) {
      replaceChat(chatId, (chat) => ({
        ...chat,
        updatedAt: Date.now(),
        messages: chat.messages.filter((message) => message.id !== id)
      }));
    }

    function truncateMessages(chatId, length) {
      replaceChat(chatId, (chat) => ({
        ...chat,
        updatedAt: Date.now(),
        messages: chat.messages.slice(0, length)
      }));
    }

    function clearMessages(chatId) {
      replaceChat(chatId, (chat) => ({
        ...chat,
        title: "New conversation",
        messages: [],
        updatedAt: Date.now()
      }));
    }

    function togglePinned(id) {
      const chat = findChat(id);
      if (!chat) return false;
      const pinned = !chat.pinned;
      replaceChat(id, (current) => ({ ...current, pinned }));
      return pinned;
    }

    function setModels(ids) {
      models.val = ids;
      if (!model.val || ids.indexOf(model.val) === -1) {
        model.val = ids[0] || "";
      }
    }

    function selectModel(id) {
      model.val = id;
    }

    function setServer(patch) {
      server.val = { ...(server.val || {}), ...patch };
    }

    function setConnection(kind, text) {
      connection.val = { kind, text };
    }

    function setParams(patch) {
      params.val = { ...params.val, ...patch };
    }

    function resetParams() {
      const next = { ...DEFAULT_PARAMS };
      params.val = next;
      paramsSnapshot.val = next;
    }

    function pushLog(kind, label, detail) {
      logs.val = [
        { kind, label, detail, time: formatClock() },
        ...logs.val
      ].slice(0, MAX_LOG_ENTRIES);
    }

    function clearLogs() {
      logs.val = [];
    }

    function setComposerError(message) {
      composerError.val = message || "";
    }

    function setStreamingMessageId(id) {
      streamingMessageId.val = id;
    }

    function setStreamingContent(content) {
      streamingContent.val = content || "";
    }

    function clearStreaming() {
      streamingMessageId.val = null;
      streamingContent.val = "";
    }

    function setBusy(value) {
      busy.val = !!value;
    }

    function setTheme(next) {
      theme.val = next;
    }

    function setApiKeyConfigured(hasKey) {
      apiKeyConfigured.val = !!hasKey;
    }

    function setNodeStatus(status) {
      nodeStatus.val = status || null;
      nodeStatusError.val = "";
    }

    function setNodeStatusError(message) {
      nodeStatusError.val = message || "";
    }

    function setMetrics(snapshot) {
      metrics.val = snapshot || null;
      metricsError.val = snapshot && !snapshot.available ? snapshot.error || "unavailable" : "";
    }

    return {
      chats,
      activeId,
      model,
      models,
      params,
      paramsSnapshot,
      logs,
      theme,
      server,
      connection,
      busy,
      composerError,
      searchQuery,
      streamingMessageId,
      streamingContent,
      apiKeyConfigured,
      nodeStatus,
      nodeStatusError,
      metrics,
      metricsError,
      findChat,
      getActiveChat,
      createChat,
      ensureActiveChat,
      selectChat,
      deleteChat,
      addMessage,
      updateMessage,
      removeMessage,
      truncateMessages,
      clearMessages,
      togglePinned,
      setModels,
      selectModel,
      setServer,
      setConnection,
      setParams,
      resetParams,
      pushLog,
      clearLogs,
      setComposerError,
      setStreamingMessageId,
      setStreamingContent,
      clearStreaming,
      setBusy,
      setTheme,
      setApiKeyConfigured,
      setNodeStatus,
      setNodeStatusError,
      setMetrics
    };
  }

  App.store = {
    createStore,
    chatTitle,
    deriveTitle,
    createMessage,
    searchChats,
    buildRequestMessages
  };
})(globalThis.BitosUI = globalThis.BitosUI || {});
