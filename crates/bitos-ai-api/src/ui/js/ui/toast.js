(function (App) {
  "use strict";

  const t = van.tags;
  const items = van.state([]);
  const host = t.div({ class: "toasts", id: "toasts", "aria-live": "polite" });

  van.derive(() => {
    host.replaceChildren(
      ...items.val.map((item) =>
        t.div(
          { class: "toast" + (item.tone ? ` ${item.tone}` : "") + (item.leaving ? " leaving" : "") },
          item.message
        )
      )
    );
  });

  van.add(document.body, host);

  function showToast(message, tone) {
    const id = `${Date.now()}_${Math.random().toString(36).slice(2)}`;
    items.val = [...items.val, { id, message, tone: tone || "", leaving: false }];
    setTimeout(() => {
      items.val = items.val.map((item) =>
        item.id === id ? { ...item, leaving: true } : item
      );
      setTimeout(() => {
        items.val = items.val.filter((item) => item.id !== id);
      }, 240);
    }, 2400);
  }

  App.ui = App.ui || {};
  App.ui.showToast = showToast;
})(globalThis.BitosUI = globalThis.BitosUI || {});
