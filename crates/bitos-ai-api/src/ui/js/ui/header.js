(function (App) {
  "use strict";

  const t = van.tags;
  const { icons } = App;
  const { modKey } = App.utils;

  function createHeader({ store, actions, drawers }) {
    const modelOpen = van.state(false);
    const exportOpen = van.state(false);

    function closeMenus() {
      modelOpen.val = false;
      exportOpen.val = false;
    }

    const modelBtn = t.button(
      {
        id: "modelBtn",
        class: "model-btn",
        type: "button",
        "aria-haspopup": "menu",
        "aria-expanded": () => String(modelOpen.val),
        title: () => (store.model.val ? `Model: ${store.model.val}` : "Choose model"),
        onclick: (event) => {
          event.stopPropagation();
          const next = !modelOpen.val;
          closeMenus();
          modelOpen.val = next;
        }
      },
      t.span({
        id: "modelDot",
        class: () =>
          "dot" + (store.connection.val.kind ? ` ${store.connection.val.kind}` : "")
      }),
      t.span({ id: "modelLabel", class: "model-name" }, () =>
        store.model.val ||
        (store.connection.val.kind === "ok"
          ? "Select model"
          : store.connection.val.kind === "err"
            ? "Server unavailable"
            : "Loading models…")
      ),
      icons.chevronDown(14, { class: "chev" })
    );

    const modelMenu = t.div(
      {
        id: "modelMenu",
        class: () => "menu glass-strong menu--left" + (modelOpen.val ? " open" : ""),
        role: "menu",
        "aria-label": "Models",
        onclick: (event) => {
          const modelEl = event.target.closest("[data-model]");
          if (modelEl) {
            actions.selectModel(modelEl.getAttribute("data-model"));
            closeMenus();
            return;
          }
          if (event.target.closest("[data-model-refresh]")) {
            closeMenus();
            actions.refreshModels();
          }
        }
      }
    );

    function dvmPreviewItems() {
      return [
        t.div({ class: "menu-sep" }),
        t.div(
          { class: "menu-title" },
          "Decentralized compute ",
          t.span({ class: "soon-pill" }, "preview")
        ),
        t.button(
          {
            class: "menu-item is-soon",
            type: "button",
            disabled: true,
            title: "NIP-90 DVM routing is not connected yet"
          },
          t.span({ class: "mi-main" }, "⚡ Nostr DVM nodes"),
          t.span({ class: "mi-sub" }, "coming soon")
        )
      ];
    }

    function buildModelMenu() {
      const items = [];
      if (!store.models.val.length) {
        items.push(t.div({ class: "menu-title" }, "Models"));
        items.push(t.div({ class: "list-empty" }, "No models reported yet."));
        items.push(t.div({ class: "menu-sep" }));
        items.push(
          t.button(
            { class: "menu-item", type: "button", "data-model-refresh": "1" },
            t.span({ class: "mi-main" }, "↻ Refresh")
          )
        );
        items.push(...dvmPreviewItems());
        return items;
      }

      const activeModel = store.model.val;
      items.push(t.div({ class: "menu-title" }, "Choose a model"));
      store.models.val.forEach((id) => {
        items.push(
          t.button(
            { class: "menu-item", type: "button", role: "menuitem", "data-model": id },
            t.span({ class: "mi-main" }, t.span({}, id)),
            ...(id === activeModel ? [t.span({ class: "mi-check" }, "✓")] : [])
          )
        );
      });
      items.push(t.div({ class: "menu-sep" }));
      items.push(
        t.button(
          { class: "menu-item", type: "button", "data-model-refresh": "1" },
          t.span({ class: "mi-main" }, "↻ Refresh models")
        )
      );
      items.push(...dvmPreviewItems());
      return items;
    }

    van.derive(() => {
      modelMenu.replaceChildren(...buildModelMenu());
    });

    const exportBtn = t.button(
      {
        id: "exportBtn",
        class: "icon-btn",
        type: "button",
        title: "Export chat",
        "aria-label": "Export chat",
        "aria-haspopup": "menu",
        "aria-expanded": () => String(exportOpen.val),
        onclick: (event) => {
          event.stopPropagation();
          const next = !exportOpen.val;
          closeMenus();
          exportOpen.val = next;
        }
      },
      icons.download(16)
    );

    const exportMenu = t.div(
      {
        id: "exportMenu",
        class: () => "menu glass-strong menu--right" + (exportOpen.val ? " open" : ""),
        role: "menu",
        "aria-label": "Export conversation"
      },
      t.button(
        {
          class: "menu-item",
          type: "button",
          id: "exportMd",
          onclick: () => {
            closeMenus();
            actions.exportChat("md");
          }
        },
        "Markdown (.md)"
      ),
      t.button(
        {
          class: "menu-item",
          type: "button",
          id: "exportJson",
          onclick: () => {
            closeMenus();
            actions.exportChat("json");
          }
        },
        "JSON (.json)"
      ),
      t.button(
        {
          class: "menu-item is-soon",
          type: "button",
          id: "exportNostrJson",
          disabled: true,
          title: "Signed Nostr event export is not available yet"
        },
        t.span({}, "Nostr JSON (.json)"),
        t.span({ class: "mi-sub" }, "soon")
      )
    );

    document.addEventListener("click", (event) => {
      if (!event.target.closest("#modelBtn, #modelMenu, #exportBtn, #exportMenu")) {
        closeMenus();
      }
    });

    const headerEl = t.header(
      { class: "topbar glass" },
      t.div(
        { class: "topbar-left" },
        t.button(
          {
            class: "icon-btn",
            id: "sidebarToggle",
            type: "button",
            title: "Toggle sidebar",
            "aria-label": "Toggle sidebar",
            onclick: () => drawers.toggleDrawer("sidebar")
          },
          icons.sidebar(17)
        ),
        t.div({ class: "menu-anchor" }, modelBtn, modelMenu)
      ),
      t.div(
        { class: "topbar-right" },
        t.button(
          {
            class: "pill",
            id: "paletteBtn",
            type: "button",
            title: "Command palette",
            onclick: () => actions.openPalette()
          },
          icons.search(13),
          t.span({}, "Commands"),
          t.span({ class: "kbd" }, `${modKey()}K`)
        ),
        t.button(
          {
            class: "icon-btn",
            id: "apiKeyBtn",
            type: "button",
            title: "API key",
            "aria-label": "API key",
            onclick: () => actions.openApiKey()
          },
          icons.key(16)
        ),
        t.div({ class: "menu-anchor" }, exportBtn, exportMenu),
        t.button(
          {
            class: "icon-btn",
            id: "themeBtn",
            type: "button",
            title: () =>
              store.theme.val === "dark" ? "Switch to light theme" : "Switch to dark theme",
            "aria-label": () =>
              store.theme.val === "dark" ? "Switch to light theme" : "Switch to dark theme",
            onclick: () => actions.toggleTheme()
          },
          () => (store.theme.val === "light" ? icons.moon(16) : icons.sun(16))
        ),
        t.button(
          {
            class: "icon-btn danger",
            id: "clearBtn",
            type: "button",
            title: "Clear conversation",
            "aria-label": "Clear conversation",
            onclick: () => actions.clearConversation()
          },
          icons.trash(16)
        ),
        t.button(
          {
            class: "icon-btn",
            id: "inspectorToggle",
            type: "button",
            title: "Toggle inspector",
            "aria-label": "Toggle inspector",
            onclick: () => drawers.toggleDrawer("inspector")
          },
          icons.panelRight(17)
        )
      )
    );

    return { el: headerEl, closeMenus };
  }

  App.ui = App.ui || {};
  App.ui.createHeader = createHeader;
})(globalThis.BitosUI = globalThis.BitosUI || {});
