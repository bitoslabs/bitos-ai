(function (App) {
  "use strict";

  const t = van.tags;
  const { icons } = App;
  const { TEMPLATES } = App.config;

  function createComposer({ store, actions }) {
    const templatesOpen = van.state(false);
    const hasText = van.state(false);

    const prompt = t.textarea({
      id: "prompt",
      rows: 1,
      placeholder: "Message BitOS AI… (Enter to send, Shift+Enter for newline)",
      autocomplete: "off"
    });

    function resize() {
      prompt.style.height = "auto";
      prompt.style.height = `${Math.min(prompt.scrollHeight, 176)}px`;
    }

    function getValue() {
      return prompt.value;
    }

    function syncText() {
      hasText.val = prompt.value.trim().length > 0;
    }

    function clear() {
      prompt.value = "";
      hasText.val = false;
      resize();
    }

    function focus() {
      prompt.focus();
    }

    function applyTemplate(template) {
      prompt.value = `${template.prompt} `;
      syncText();
      resize();
      templatesOpen.val = false;
      focus();
    }

    function closeTemplates() {
      templatesOpen.val = false;
    }

    const errorBar = t.div(
      {
        class: "error-bar",
        id: "errorBar",
        role: "alert",
        hidden: () => !store.composerError.val
      },
      t.span({ class: "grow", id: "errorText" }, () => store.composerError.val),
      t.button(
        {
          type: "button",
          id: "errorClose",
          "aria-label": "Dismiss error",
          onclick: () => actions.clearError()
        },
        "✕"
      )
    );

    const templatesBtn = t.button(
      {
        class: "tool-btn",
        id: "templatesBtn",
        type: "button",
        title: "Prompt templates",
        "aria-label": "Prompt templates",
        "aria-expanded": () => String(templatesOpen.val),
        onclick: (event) => {
          event.stopPropagation();
          templatesOpen.val = !templatesOpen.val;
        }
      },
      icons.template(14)
    );

    const templatesPopover = t.div(
      {
        class: () => "templates-popover" + (templatesOpen.val ? " open" : ""),
        id: "templatesPopover"
      },
      t.div({ class: "templates-title" }, "Quick Templates"),
      t.div(
        { class: "templates-grid" },
        ...TEMPLATES.map((template) =>
          t.button(
            {
              class: "template-item",
              type: "button",
              onclick: () => applyTemplate(template)
            },
            t.div(
              { class: "tpl-head" },
              t.span({ class: "tpl-ico" }, template.icon),
              t.span({}, template.title)
            ),
            t.div({ class: "tpl-desc" }, template.desc)
          )
        )
      )
    );

    const attachBtn = t.button(
      {
        class: "tool-btn is-soon",
        id: "attachBtn",
        type: "button",
        disabled: true,
        title: "Attach file — coming soon",
        "aria-label": "Attach file (coming soon)"
      },
      icons.attach(14)
    );

    const relaySearchBtn = t.button(
      {
        class: "tool-btn is-soon",
        id: "relaySearchBtn",
        type: "button",
        disabled: true,
        title: "Relay search — coming soon (Nostr search is not connected)",
        "aria-label": "Relay search (coming soon)"
      },
      icons.globe(14),
      t.span({ class: "tool-label" }, "Relay Search")
    );

    const voiceBtn = t.button(
      {
        class: "tool-btn is-soon",
        id: "voiceBtn",
        type: "button",
        disabled: true,
        title: "Voice input — coming soon",
        "aria-label": "Voice input (coming soon)"
      },
      icons.mic(14)
    );

    const sendIcon = icons.send(16, {
      id: "sendIcon",
      class: () => (store.busy.val ? "hidden" : "")
    });
    const stopIcon = icons.stop(12, {
      id: "stopIcon",
      class: () => (store.busy.val ? "" : "hidden")
    });

    const sendBtn = t.button(
      {
        class: () => "send-btn" + (store.busy.val ? " stop" : ""),
        id: "sendBtn",
        type: "submit",
        disabled: () => !store.busy.val && !hasText.val,
        title: () => (store.busy.val ? "Stop generating" : "Send message"),
        "aria-label": () => (store.busy.val ? "Stop generating" : "Send message")
      },
      sendIcon,
      stopIcon
    );

    const form = t.form(
      {
        class: "composer",
        id: "composer",
        onsubmit: (event) => {
          event.preventDefault();
          if (store.busy.val) actions.stopGeneration();
          else actions.sendMessage();
        }
      },
      t.label({ class: "sr-only", for: "prompt" }, "Message"),
      prompt,
      t.div(
        { class: "composer-bar" },
        t.div(
          { class: "composer-tools" },
          attachBtn,
          templatesBtn,
          relaySearchBtn,
          voiceBtn,
          t.span({ class: "tool-sep", "aria-hidden": "true" }),
          t.button(
            {
              class: "tool-btn",
              id: "paramsBtn",
              type: "button",
              title: "Sampling parameters",
              onclick: () => actions.openParamsPanel()
            },
            icons.sliders(14),
            t.span({ class: "tool-label" }, "Parameters")
          ),
          t.button(
            {
              class: "tool-btn",
              id: "systemBtn",
              type: "button",
              title: "Edit system prompt",
              onclick: () => actions.openSystemPanel()
            },
            icons.pencil(14),
            t.span({ class: "tool-label" }, "System")
          )
        ),
        t.div(
          { class: "composer-right" },
          t.span({ class: "hint" }, "Enter ↵ send · Shift+Enter newline"),
          sendBtn
        )
      )
    );

    prompt.addEventListener("input", () => {
      syncText();
      resize();
    });
    prompt.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        if (!store.busy.val) actions.sendMessage();
      }
    });

    document.addEventListener(
      "click",
      (event) => {
        if (!templatesOpen.val) return;
        if (!event.target.closest("#templatesBtn, #templatesPopover")) {
          templatesOpen.val = false;
        }
      },
      true
    );

    const dock = t.div(
      { class: "composer-dock" },
      t.div(
        { class: "composer-wrap" },
        templatesPopover,
        errorBar,
        form
      )
    );

    return { el: dock, getValue, clear, focus, resize, closeTemplates };
  }

  App.ui = App.ui || {};
  App.ui.createComposer = createComposer;
})(globalThis.BitosUI = globalThis.BitosUI || {});
