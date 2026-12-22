const FOCUSABLE_SELECTOR = [
  'a[href]',
  'button:not([disabled])',
  'input:not([disabled]):not([type="hidden"])',
  'select:not([disabled])',
  'textarea:not([disabled])',
  '[tabindex]:not([tabindex="-1"])',
].join(",");

function getFocusable(container: HTMLElement): HTMLElement[] {
  return Array.from(container.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR)).filter(
    (el) => el.offsetParent !== null || el === document.activeElement,
  );
}

/**
 * Svelte 5 `{@attach focusTrap}` helper that traps Tab focus inside a dialog
 * or drawer and restores focus to the triggering element when closed.
 */
export function focusTrap(container: HTMLElement): () => void {
  const previous = document.activeElement instanceof HTMLElement ? document.activeElement : null;

  queueMicrotask(() => {
    const items = getFocusable(container);
    if (items.length > 0 && !container.contains(document.activeElement)) {
      items[0].focus();
    } else if (!container.contains(document.activeElement)) {
      container.focus();
    }
  });

  function onKeydown(event: KeyboardEvent): void {
    if (event.key !== "Tab") return;
    const items = getFocusable(container);
    if (items.length === 0) {
      event.preventDefault();
      container.focus();
      return;
    }
    const first = items[0];
    const last = items[items.length - 1];
    if (event.shiftKey) {
      if (document.activeElement === first || !container.contains(document.activeElement)) {
        event.preventDefault();
        last.focus();
      }
    } else if (document.activeElement === last || !container.contains(document.activeElement)) {
      event.preventDefault();
      first.focus();
    }
  }

  container.addEventListener("keydown", onKeydown);
  return () => {
    container.removeEventListener("keydown", onKeydown);
    if (previous && document.contains(previous)) {
      queueMicrotask(() => previous.focus());
    }
  };
}
