(function (App) {
  "use strict";

  function createDrawers() {
    const sidebarOpen = van.state(false);
    const inspectorOpen = van.state(false);
    const scrimOpen = van.state(false);

    function isDesktop(kind) {
      if (kind === "sidebar") return window.innerWidth >= 1024;
      if (kind === "inspector") return window.innerWidth >= 1280;
      return false;
    }

    function openDrawer(kind) {
      if (kind === "sidebar") sidebarOpen.val = true;
      else if (kind === "inspector") inspectorOpen.val = true;
      else return;
      if (!isDesktop(kind)) scrimOpen.val = true;
    }

    function closeDrawers() {
      sidebarOpen.val = false;
      inspectorOpen.val = false;
      scrimOpen.val = false;
    }

    function toggleDrawer(kind) {
      const isOpen = kind === "sidebar" ? sidebarOpen.val : inspectorOpen.val;
      if (isOpen) {
        closeDrawers();
        return;
      }
      closeDrawers();
      openDrawer(kind);
    }

    function handleResize() {
      if (window.innerWidth >= 1280) {
        closeDrawers();
      } else if (window.innerWidth >= 1024) {
        sidebarOpen.val = false;
        if (!inspectorOpen.val) scrimOpen.val = false;
      }
    }

    return {
      sidebarOpen,
      inspectorOpen,
      scrimOpen,
      openDrawer,
      closeDrawers,
      toggleDrawer,
      handleResize
    };
  }

  App.ui = App.ui || {};
  App.ui.createDrawers = createDrawers;
})(globalThis.BitosUI = globalThis.BitosUI || {});
