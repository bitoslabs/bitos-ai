import { mount } from "svelte";
import App from "./App.svelte";
import "./styles/main.css";

const target = document.getElementById("app");
if (!target) {
  throw new Error("Dashboard root element #app not found");
}

mount(App, { target });

if (import.meta.env.PROD && "serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    void navigator.serviceWorker.register("/sw.js", { scope: "/" }).catch(() => {
      // Offline shell caching is best-effort; never block or break the app.
    });
  });
}
