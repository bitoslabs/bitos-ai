(function (App) {
  "use strict";

  const t = van.tags;
  const { icons } = App;

  function createComposer({ store, actions }) {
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

    function clear() {
      prompt.value = "";
      resize();
    }

    function focus() {
      prompt.focus();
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
          t.button(
            {
              class: "tool-btn",
              id: "paramsBtn",
              type: "button",
              title: "Sampling parameters",
              onclick: () => actions.openParamsPanel()
            },
            icons.sliders(14),
            t.span({}, "Parameters")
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
            t.span({}, "System")
          )
        ),
        t.div(
          { class: "composer-right" },
          t.span({ class: "hint" }, "Enter ↵ send · Shift+Enter newline"),
          sendBtn
        )
      )
    );

    prompt.addEventListener("input", resize);
    prompt.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        if (!store.busy.val) actions.sendMessage();
      }
    });

    const dock = t.div(
      { class: "composer-dock" },
      t.div(
        { class: "composer-wrap" },
        errorBar,
        form,
        t.p(
          { class: "disclaimer" },
          "Local inference · API key stays in this browser session · Nothing is logged"
        )
      )
    );

    return { el: dock, getValue, clear, focus, resize };
  }

  App.ui = App.ui || {};
  App.ui.createComposer = createComposer;
})(globalThis.BitosUI = globalThis.BitosUI || {});
