(function (App) {
  "use strict";

  const t = van.tags;

  const openState = van.state(false);
  const titleState = van.state("Are you sure?");
  const messageState = van.state("");
  let pending = null;
  let modalEl = null;
  let cancelBtn = null;
  let lastFocus = null;

  function finish(value) {
    if (!pending) return;
    const resolve = pending;
    pending = null;
    openState.val = false;
    const restore = lastFocus;
    lastFocus = null;
    if (restore && document.contains(restore) && typeof restore.focus === "function") {
      setTimeout(() => restore.focus(), 0);
    }
    resolve(value);
  }

  function onDocumentKey(event) {
    if (openState.val && event.key === "Escape") {
      event.preventDefault();
      finish(false);
    }
  }

  function ensureModal() {
    if (modalEl) return;
    cancelBtn = t.button(
      {
        class: "btn-secondary",
        id: "confirmCancel",
        type: "button",
        onclick: () => finish(false)
      },
      "Cancel"
    );
    modalEl = t.div(
      {
        id: "confirmModal",
        class: () => "modal" + (openState.val ? " open" : "")
      },
      t.div(
        {
          class: "modal-card glass-strong",
          role: "dialog",
          "aria-modal": "true",
          "aria-labelledby": "confirmTitle"
        },
        t.div(
          { class: "modal-head" },
          t.div(
            { class: "grow" },
            t.h2({ id: "confirmTitle" }, () => titleState.val),
            t.p({ id: "confirmMsg" }, () => messageState.val)
          )
        ),
        t.div(
          { class: "modal-foot modal-foot--pad" },
          cancelBtn,
          t.button(
            {
              class: "btn-primary btn-danger",
              id: "confirmOk",
              type: "button",
              onclick: () => finish(true)
            },
            "Confirm"
          )
        )
      )
    );
    modalEl.addEventListener("click", (event) => {
      if (event.target === modalEl) finish(false);
    });
    van.add(document.body, modalEl);
    document.addEventListener("keydown", onDocumentKey);
  }

  function confirmAction(title, message) {
    ensureModal();
    if (pending) {
      const previous = pending;
      pending = null;
      previous(false);
    }
    titleState.val = title;
    messageState.val = message;
    lastFocus = document.activeElement;
    openState.val = true;
    setTimeout(() => {
      if (cancelBtn && openState.val) cancelBtn.focus();
    }, 20);
    return new Promise((resolve) => {
      pending = resolve;
    });
  }

  function isConfirmOpen() {
    return openState.val;
  }

  App.ui = App.ui || {};
  App.ui.confirmAction = confirmAction;
  App.ui.isConfirmOpen = isConfirmOpen;

  if (document.body) {
    ensureModal();
  } else {
    document.addEventListener("DOMContentLoaded", ensureModal, { once: true });
  }
})(globalThis.BitosUI = globalThis.BitosUI || {});
