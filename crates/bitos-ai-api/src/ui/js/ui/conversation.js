(function (App) {
  "use strict";

  const t = van.tags;
  const { icons } = App;
  const { STARTERS } = App.config;
  const { renderMarkdown } = App.markdown;
  const { copyText, formatTime } = App.utils;

  function createConversation({ store, actions }) {
    const messagesEl = t.div({
      id: "messages",
      class: "chat-inner",
      "aria-live": "polite"
    });
    const scrollEl = t.div({ id: "chatScroll", class: "chat-scroll" }, messagesEl);

    let stick = true;

    scrollEl.addEventListener(
      "scroll",
      () => {
        stick = scrollEl.scrollHeight - scrollEl.scrollTop - scrollEl.clientHeight < 90;
      },
      { passive: true }
    );

    function scrollToBottom(force) {
      if (force) stick = true;
      if (stick) scrollEl.scrollTop = scrollEl.scrollHeight;
    }

    function hero() {
      return t.div(
        { class: "hero" },
        t.div({ class: "hero-logo" }, icons.heroLogo(28)),
        t.h1({}, "What would you like to explore?"),
        t.p(
          {},
          "Private, local-first inference from your BitOS server. Ask anything, or start with a template below."
        ),
        t.div(
          { class: "starters" },
          ...STARTERS.map((starter, index) =>
            t.button(
              {
                class: "starter",
                type: "button",
                "data-starter": String(index),
                onclick: () => actions.sendStarter(index)
              },
              t.span(
                { class: "s-head" },
                t.span({ class: "s-ico" }, starter.icon),
                starter.title
              ),
              t.span({ class: "s-desc" }, starter.desc)
            )
          )
        )
      );
    }

    function messageById(id) {
      const chat = store.getActiveChat();
      return chat ? chat.messages.find((message) => message.id === id) || null : null;
    }

    function userMessage(msg) {
      return t.div(
        { class: "msg user", "data-id": msg.id },
        t.div(
          { class: "col" },
          t.div({ class: "bubble" }, msg.content),
          t.div(
            { class: "msg-actions" },
            t.button(
              {
                class: "act",
                type: "button",
                "data-act": "copy",
                "data-id": msg.id,
                onclick: () => {
                  const current = messageById(msg.id);
                  if (current) actions.copyMessage(current);
                }
              },
              icons.copy(12),
              "Copy"
            ),
            t.button(
              {
                class: "act",
                type: "button",
                "data-act": "del",
                "data-id": msg.id,
                onclick: () => actions.deleteMessage(msg.id)
              },
              icons.trash(12),
              "Delete"
            )
          )
        )
      );
    }

    function assistantMessage(msg, defaultModel, streamingId) {
      const time = formatTime(msg.ts || Date.now());
      const body = t.div({ class: "bubble md", id: "body-" + msg.id });
      body.replaceChildren(...renderMarkdown(msg.content));
      return t.div(
        {
          class: "msg assistant" + (streamingId === msg.id ? " streaming" : ""),
          "data-id": msg.id
        },
        t.div({ class: "avatar", "aria-hidden": "true" }, icons.avatarLogo(15)),
        t.div(
          { class: "col" },
          t.div(
            { class: "msg-head" },
            t.span({ class: "who" }, "Assistant"),
            t.span({ class: "meta" }, `${msg.model || defaultModel || "bitos"} · ${time}`)
          ),
          body,
          t.div(
            { class: "msg-actions" },
            t.button(
              {
                class: "act",
                type: "button",
                "data-act": "copy",
                "data-id": msg.id,
                onclick: () => {
                  const current = messageById(msg.id);
                  if (current) actions.copyMessage(current);
                }
              },
              icons.copy(12),
              "Copy"
            ),
            t.button(
              {
                class: "act",
                type: "button",
                "data-act": "retry",
                "data-id": msg.id,
                onclick: () => actions.retryMessage(msg.id)
              },
              icons.retry(12),
              "Retry"
            ),
            t.button(
              {
                class: "act is-soon",
                type: "button",
                disabled: true,
                title: "Lightning zaps are coming soon"
              },
              icons.zap(12),
              "Zap +21"
            ),
            t.button(
              {
                class: "act is-soon is-mono",
                type: "button",
                disabled: true,
                title: "Signed Nostr event verification is coming soon"
              },
              icons.shield(12),
              "kind:6050"
            ),
            t.button(
              {
                class: "act",
                type: "button",
                "data-act": "del",
                "data-id": msg.id,
                onclick: () => actions.deleteMessage(msg.id)
              },
              icons.trash(12),
              "Delete"
            )
          )
        )
      );
    }

    van.derive(() => {
      const chat = store.getActiveChat();
      const defaultModel = store.model.val || "";
      const streamingId = store.streamingMessageId.val;
      const messages = chat ? chat.messages : [];
      if (!chat || !messages.length) {
        messagesEl.replaceChildren(hero());
        scrollEl.scrollTop = 0;
        return;
      }
      messagesEl.replaceChildren(
        ...messages.map((msg) =>
          msg.role === "user"
            ? userMessage(msg)
            : assistantMessage(msg, defaultModel, streamingId)
        )
      );
      scrollToBottom();
    });

    van.derive(() => {
      const id = store.streamingMessageId.val;
      const content = store.streamingContent.val;
      const streamingNodes = messagesEl.querySelectorAll(".msg.streaming");
      streamingNodes.forEach((node) => {
        if (node.getAttribute("data-id") !== id) node.classList.remove("streaming");
      });
      if (!id) {
        streamingNodes.forEach((node) => node.classList.remove("streaming"));
        return;
      }
      const wrap = messagesEl.querySelector(`.msg[data-id="${id}"]`);
      if (wrap) wrap.classList.add("streaming");
      const body = document.getElementById("body-" + id);
      if (body) {
        body.replaceChildren(...renderMarkdown(content));
        scrollToBottom();
      }
    });

    messagesEl.addEventListener("click", (event) => {
      const codeBtn = event.target.closest(".code-copy");
      if (!codeBtn) return;
      let code = "";
      try {
        code = decodeURIComponent(codeBtn.getAttribute("data-code") || "");
      } catch (_) {
        /* malformed payload */
      }
      copyText(code).then(() => {
        const old = codeBtn.textContent;
        codeBtn.textContent = "Copied!";
        setTimeout(() => {
          codeBtn.textContent = old;
        }, 1400);
      });
    });

    return { el: scrollEl, scrollToBottom };
  }

  App.ui = App.ui || {};
  App.ui.createConversation = createConversation;
})(globalThis.BitosUI = globalThis.BitosUI || {});
