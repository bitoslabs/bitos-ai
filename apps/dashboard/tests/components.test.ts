import Badge from "$components/Badge.svelte";
import Markdown from "$components/Markdown.svelte";
import PageHeader from "$components/PageHeader.svelte";
import { createRawSnippet, flushSync, mount, unmount } from "svelte";
import { afterEach, describe, expect, it } from "vitest";

let target: HTMLDivElement | null = null;
let mounted: ReturnType<typeof mount> | null = null;

function setup(): HTMLDivElement {
  target = document.createElement("div");
  document.body.appendChild(target);
  return target;
}

afterEach(() => {
  if (mounted) {
    unmount(mounted);
    mounted = null;
  }
  target?.remove();
  target = null;
});

describe("Svelte component smoke tests", () => {
  it("mounts PageHeader and renders its title and description", () => {
    const host = setup();
    mounted = mount(PageHeader, {
      target: host,
      props: { eyebrow: "Monitor", title: "Metrics", description: "Health probes and charts." },
    });
    flushSync();
    expect(host.querySelector("h1")?.textContent).toBe("Metrics");
    expect(host.querySelector("p")?.textContent).toContain("Health probes and charts.");
    expect(host.textContent).toContain("Monitor");
  });

  it("mounts Badge with tone class and snippet children", () => {
    const host = setup();
    const children = createRawSnippet(() => ({
      render: () => "<span>Live</span>",
    }));
    mounted = mount(Badge, {
      target: host,
      props: { tone: "ok", children },
    });
    flushSync();
    const badge = host.querySelector(".badge");
    expect(badge).not.toBeNull();
    expect(badge?.classList.contains("badge-ok")).toBe(true);
    expect(badge?.textContent).toBe("Live");
  });

  it("renders Markdown component without executing injected HTML", () => {
    const host = setup();
    mounted = mount(Markdown, {
      target: host,
      props: {
        source:
          '<script>window.__xss=1</script><img src=x onerror="window.__xss=2"> **bold** [bad](javascript:alert(1)) [good](https://example.com/docs)',
      },
    });
    flushSync();
    expect(host.querySelector("script")).toBeNull();
    expect(host.querySelector("img")).toBeNull();
    expect((window as unknown as { __xss?: number }).__xss).toBeUndefined();
    expect(host.querySelector("strong")?.textContent).toBe("bold");
    const links = [...host.querySelectorAll("a")];
    expect(links).toHaveLength(1);
    expect(links[0].getAttribute("href")).toBe("https://example.com/docs");
    expect(links[0].getAttribute("rel")).toBe("noopener noreferrer");
    expect(host.textContent).toContain("<script>");
  });
});
