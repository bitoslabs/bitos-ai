(function (App) {
  "use strict";

  const t = van.tags;

  function createApiKeyDialog({ onSave, onClear }) {
    const openState = van.state(false);

    function close() {
      openState.val = false;
    }

    const input = t.input({
      id: "apiKeyInput",
      class: "mono-input",
      type: "password",
      placeholder: "sk-… (leave empty for open local server)",
      autocomplete: "off",
      spellcheck: false,
      onkeydown: (event) => {
        if (event.key === "Enter") {
          event.preventDefault();
          onSave(input.value.trim());
          close();
        }
      }
    });

    const modalEl = t.div(
      {
        id: "apiKeyModal",
        class: () => "modal" + (openState.val ? " open" : "")
      },
      t.div(
        {
          class: "modal-card glass-strong",
          role: "dialog",
          "aria-modal": "true",
          "aria-label": "API key"
        },
        t.div(
          { class: "modal-head" },
          t.div(
            { class: "grow" },
            t.h2({}, "API key"),
            t.p({}, "Only needed if this server has authentication enabled.")
          ),
          t.button(
            {
              class: "icon-btn",
              id: "apiKeyClose",
              type: "button",
              "aria-label": "Close",
              onclick: close
            },
            "✕"
          )
        ),
        t.div(
          { class: "modal-body" },
          t.div(
            { class: "field" },
            t.div(
              { class: "field-head" },
              t.label({ for: "apiKeyInput" }, "Bearer token"),
              t.span({ class: "val muted" }, "session-only")
            ),
            input
          ),
          t.p(
            { class: "modal-note" },
            "Stored in this tab's session memory only. It is never persisted to disk or written to the activity log."
          )
        ),
        t.div(
          { class: "modal-foot" },
          t.button(
            {
              class: "btn-secondary",
              id: "apiKeyClear",
              type: "button",
              onclick: () => {
                onClear();
                close();
              }
            },
            "Clear"
          ),
          t.button(
            {
              class: "btn-primary",
              id: "apiKeySave",
              type: "button",
              onclick: () => {
                onSave(input.value.trim());
                close();
              }
            },
            "Save & reconnect"
          )
        )
      )
    );
    modalEl.addEventListener("click", (event) => {
      if (event.target === modalEl) close();
    });

    function open(currentKey) {
      input.value = currentKey || "";
      openState.val = true;
      setTimeout(() => input.focus(), 20);
    }

    function isOpen() {
      return openState.val;
    }

    return { el: modalEl, open, close, isOpen };
  }

  App.ui = App.ui || {};
  App.ui.createApiKeyDialog = createApiKeyDialog;
})(globalThis.BitosUI = globalThis.BitosUI || {});
