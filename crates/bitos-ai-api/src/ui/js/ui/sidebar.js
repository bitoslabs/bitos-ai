(function (App) {
  "use strict";

  const t = van.tags;
  const { icons } = App;
  const { chatTitle, searchChats } = App.store;

  function createSidebar({ store, actions, drawers }) {
    const searchEl = t.input({
      id: "chatSearch",
      type: "text",
      placeholder: "Search conversations…",
      autocomplete: "off",
      spellcheck: false,
      oninput: (event) => {
        store.searchQuery.val = event.target.value;
      }
    });

    const listEl = t.nav({
      id: "chatList",
      class: "chat-list",
      "aria-label": "Chat history"
    });

    function chatItem(chat, activeId) {
      const active = chat.id === activeId;
      const pinLabel = chat.pinned ? "Unpin" : "Pin";
      return t.div(
        { class: "chat-item" + (active ? " active" : "") },
        t.button(
          {
            class: "chat-open",
            type: "button",
            "data-act": "open",
            "data-id": chat.id
          },
          t.span({ class: "icon" }, chat.pinned ? icons.pin(12) : icons.chat(12)),
          t.span({ class: "title" }, chatTitle(chat))
        ),
        t.span(
          { class: "row-actions" },
          t.button(
            {
              class: "mini-btn",
              type: "button",
              "data-act": "pin",
              "data-id": chat.id,
              title: pinLabel,
              "aria-label": pinLabel
            },
            icons.pin(12)
          ),
          t.button(
            {
              class: "mini-btn danger",
              type: "button",
              "data-act": "del",
              "data-id": chat.id,
              title: "Delete",
              "aria-label": "Delete conversation"
            },
            icons.trash(12)
          )
        )
      );
    }

    function buildList() {
      const query = store.searchQuery.val;
      const filtered = searchChats(store.chats.val, query);
      const activeId = store.activeId.val;
      const now = Date.now();
      const day = 86400000;

      const pinned = filtered.filter((chat) => chat.pinned);
      const today = filtered.filter(
        (chat) => !chat.pinned && now - (chat.updatedAt || 0) < day
      );
      const week = filtered.filter(
        (chat) =>
          !chat.pinned &&
          now - (chat.updatedAt || 0) >= day &&
          now - (chat.updatedAt || 0) < 7 * day
      );
      const older = filtered.filter(
        (chat) => !chat.pinned && now - (chat.updatedAt || 0) >= 7 * day
      );

      const nodes = [];
      const addGroup = (label, items) => {
        if (!items.length) return;
        nodes.push(t.div({ class: "group-label" }, label));
        items.forEach((chat) => nodes.push(chatItem(chat, activeId)));
      };

      addGroup("Pinned", pinned);
      addGroup("Today", today);
      addGroup("Previous 7 days", week);
      addGroup("Older", older);

      if (!nodes.length) {
        nodes.push(
          t.div(
            { class: "list-empty" },
            query ? "No matching conversations" : "No conversations yet"
          )
        );
      }
      return nodes;
    }

    van.derive(() => {
      listEl.replaceChildren(...buildList());
    });

    listEl.addEventListener("click", (event) => {
      const actEl = event.target.closest("[data-act]");
      if (!actEl) return;
      const id = actEl.getAttribute("data-id");
      const act = actEl.getAttribute("data-act");
      if (act === "open") actions.selectChat(id);
      else if (act === "pin") actions.togglePin(id);
      else if (act === "del") actions.deleteChat(id);
    });

    const brand = t.div(
      { class: "brand" },
      t.div({ class: "logo", "aria-hidden": "true" }, icons.logo(18)),
      t.div(
        { class: "brand-text" },
        t.div(
          { class: "name" },
          "BitOS AI ",
          t.span({ class: "tag" }, "LOCAL"),
          t.span(
            {
              class: "tag soon",
              title: "Nostr / NIP-90 preview features are not connected yet"
            },
            "NIP-90"
          )
        ),
        t.div({ class: "sub" }, "OpenAI-compatible chat")
      )
    );

    const statusPill = t.button(
      {
        id: "statusPill",
        class: "status-pill",
        type: "button",
        title: "Open connection status",
        onclick: () => actions.openInspectorTab("status")
      },
      t.span(
        { class: "status-left" },
        t.span({
          id: "statusDot",
          class: () =>
            "dot" + (store.connection.val.kind ? ` ${store.connection.val.kind}` : "")
        }),
        t.span({ id: "statusText", class: "status-text" }, () => store.connection.val.text)
      ),
      icons.chevronRight(13)
    );

    const relayPill = t.button(
      {
        id: "relayPill",
        class: "status-pill status-pill--preview",
        type: "button",
        title: "Preview — Nostr relay mesh is not connected yet",
        onclick: () => actions.openInspectorTab("nostr")
      },
      t.span(
        { class: "status-left" },
        t.span({ id: "relayDot", class: "dot" }),
        t.span({ id: "relaySummary", class: "status-text" }, "Relays · not connected"),
        t.span({ class: "soon-pill" }, "soon")
      ),
      icons.chevronRight(13)
    );

    const newChatBtn = t.button(
      {
        id: "newChatBtn",
        class: "btn-new",
        type: "button",
        onclick: () => actions.startNewChat()
      },
      t.span({ class: "btn-new-label" }, icons.plus(15), "New chat"),
      t.span({ class: "kbd" }, "⌘N")
    );

    const search = t.div(
      { class: "search" },
      icons.search(13),
      t.label({ class: "sr-only", for: "chatSearch" }, "Search conversations"),
      searchEl
    );

    const sidebarActions = t.div(
      { class: "sidebar-actions" },
      newChatBtn,
      search
    );

    const nostrCard = t.div(
      { class: "nostr-card" },
      t.div(
        { class: "identity-row" },
        t.div({ class: "identity-avatar", "aria-hidden": "true" }, "N"),
        t.div(
          { class: "identity-text" },
          t.div(
            { class: "identity-name" },
            "Sovereign Node ",
            t.span({ class: "soon-pill" }, "soon")
          ),
          t.div(
            { class: "identity-npub", title: "Nostr identity is not configured in this build" },
            "Not connected"
          )
        ),
        t.button(
          {
            class: "mini-btn",
            type: "button",
            disabled: true,
            title: "Copy npub — coming soon",
            "aria-label": "Copy npub (coming soon)"
          },
          icons.copy(12)
        ),
        t.button(
          {
            class: "mini-btn",
            type: "button",
            title: "Open Nostr settings",
            "aria-label": "Open Nostr settings",
            onclick: () => actions.openInspectorTab("nostr")
          },
          icons.sliders(12)
        )
      ),
      t.div(
        { class: "identity-balance" },
        t.span({}, "Lightning balance"),
        t.b({}, "⚡ — sats")
      )
    );

    const serverCard = t.div(
      { class: "server-card" },
      t.div(
        { class: "server-row" },
        t.span({}, "Model"),
        t.b({ id: "sfModel" }, () => store.model.val || "—")
      ),
      t.div(
        { class: "server-row" },
        t.span({}, "Service"),
        t.b({ id: "sfService" }, () => (store.server.val && store.server.val.service) || "—")
      ),
      t.div(
        { class: "server-row" },
        t.span({}, "Version"),
        t.b({ id: "sfVersion" }, () => (store.server.val && store.server.val.version) || "—")
      )
    );

    const sidebarEl = t.aside(
      {
        id: "sidebar",
        class: () => "sidebar glass" + (drawers.sidebarOpen.val ? " open" : ""),
        "aria-label": "Conversations"
      },
      brand,
      statusPill,
      relayPill,
      sidebarActions,
      listEl,
      t.div({ class: "sidebar-footer" }, nostrCard, serverCard)
    );

    return { el: sidebarEl };
  }

  App.ui = App.ui || {};
  App.ui.createSidebar = createSidebar;
})(globalThis.BitosUI = globalThis.BitosUI || {});
