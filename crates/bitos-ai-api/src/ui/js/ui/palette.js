(function (App) {
  "use strict";

  const t = van.tags;
  const { icons } = App;

  function createCommandPalette({ getCommands }) {
    const openState = van.state(false);
    const query = van.state("");
    const index = van.state(0);

    const matches = van.derive(() => {
      const q = query.val.toLowerCase().trim();
      return getCommands().filter(
        (cmd) =>
          !q ||
          cmd.label.toLowerCase().includes(q) ||
          cmd.hint.toLowerCase().includes(q)
      );
    });

    function run(i) {
      const cmd = matches.val[i];
      if (!cmd) return;
      close();
      cmd.run();
    }

    const input = t.input({
      class: "palette-input",
      id: "paletteInput",
      type: "text",
      placeholder: "Jump to chat, switch model, change settings…",
      autocomplete: "off",
      spellcheck: false,
      "aria-label": "Search commands",
      oninput: (event) => {
        query.val = event.target.value;
        index.val = 0;
      },
      onkeydown: (event) => {
        const list = matches.val;
        if (event.key === "ArrowDown") {
          event.preventDefault();
          if (list.length) index.val = (index.val + 1) % list.length;
        } else if (event.key === "ArrowUp") {
          event.preventDefault();
          if (list.length) index.val = (index.val - 1 + list.length) % list.length;
        } else if (event.key === "Enter") {
          event.preventDefault();
          run(index.val);
        }
      }
    });

    van.derive(() => {
      const value = query.val;
      if (input.value !== value) input.value = value;
    });

    const results = t.div({ class: "palette-results", id: "paletteResults" });

    van.derive(() => {
      const list = matches.val;
      const active = list.length ? ((index.val % list.length) + list.length) % list.length : 0;
      const q = query.val.trim();
      if (!list.length) {
        results.replaceChildren(t.div({ class: "list-empty" }, `No commands match “${q}”`));
        return;
      }
      results.replaceChildren(
        ...list.map((cmd, i) =>
          t.button(
            {
              class: "palette-item" + (i === active ? " highlight" : ""),
              type: "button",
              "data-palette": String(i),
              onclick: () => run(i)
            },
            t.span(
              { class: "pi-left" },
              t.span({}, cmd.icon),
              t.span({}, cmd.label)
            ),
            t.span({ class: "pi-hint" }, cmd.hint)
          )
        )
      );
    });

    const modalEl = t.div(
      {
        id: "paletteModal",
        class: () => "modal" + (openState.val ? " open" : "")
      },
      t.div(
        {
          class: "modal-card glass-strong",
          role: "dialog",
          "aria-modal": "true",
          "aria-label": "Command palette"
        },
        t.div(
          { class: "modal-head" },
          icons.search(16, { class: "palette-icon" }),
          input,
          t.span({ class: "tag" }, "ESC")
        ),
        results
      )
    );
    modalEl.addEventListener("click", (event) => {
      if (event.target === modalEl) close();
    });

    function open() {
      query.val = "";
      index.val = 0;
      input.value = "";
      openState.val = true;
      setTimeout(() => input.focus(), 20);
    }

    function close() {
      openState.val = false;
    }

    function isOpen() {
      return openState.val;
    }

    return { el: modalEl, open, close, isOpen };
  }

  App.ui = App.ui || {};
  App.ui.createCommandPalette = createCommandPalette;
})(globalThis.BitosUI = globalThis.BitosUI || {});
