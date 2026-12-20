(function (App) {
  "use strict";

  const t = van.tags;
  const items = van.state([]);
  const timers = new Map();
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

  function clearTimers(id) {
    const entry = timers.get(id);
    if (!entry) return;
    clearTimeout(entry.dismiss);
    clearTimeout(entry.remove);
    timers.delete(id);
  }

  function scheduleDismiss(id) {
    clearTimers(id);
    const dismiss = setTimeout(() => {
      items.val = items.val.map((item) =>
        item.id === id ? { ...item, leaving: true } : item
      );
      const remove = setTimeout(() => {
        items.val = items.val.filter((item) => item.id !== id);
        timers.delete(id);
      }, 240);
      timers.set(id, { dismiss: null, remove });
    }, 2400);
    timers.set(id, { dismiss, remove: null });
  }

  function showToast(message, tone, key) {
    const normalizedTone = tone || "";
    const dedupeKey = key || "";
    const existing = items.val.find((item) =>
      dedupeKey ? item.key === dedupeKey : !item.key && item.message === message
    );
    if (existing) {
      if (existing.leaving || existing.message !== message || existing.tone !== normalizedTone) {
        items.val = items.val.map((item) =>
          item.id === existing.id
            ? { ...item, message, tone: normalizedTone, leaving: false }
            : item
        );
      }
      scheduleDismiss(existing.id);
      return;
    }
    const id = `${Date.now()}_${Math.random().toString(36).slice(2)}`;
    items.val = [
      ...items.val,
      { id, key: dedupeKey, message, tone: normalizedTone, leaving: false }
    ];
    scheduleDismiss(id);
  }

  App.ui = App.ui || {};
  App.ui.showToast = showToast;
})(globalThis.BitosUI = globalThis.BitosUI || {});
