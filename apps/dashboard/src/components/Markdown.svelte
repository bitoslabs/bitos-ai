<script lang="ts">
  import { renderMarkdown } from "$lib/utils";

  let { source = "", class: className = "" }: { source?: string; class?: string } = $props();

  const html = $derived(renderMarkdown(source));
</script>

<div class="markdown-body {className}">
  {@html html}
</div>

<style>
  .markdown-body {
    font-size: 0.8125rem;
    line-height: 1.65;
    color: var(--toned);
    overflow-wrap: anywhere;
  }
  .markdown-body :global(p) {
    margin: 0.35rem 0;
  }
  .markdown-body :global(p:first-child) {
    margin-top: 0;
  }
  .markdown-body :global(p:last-child) {
    margin-bottom: 0;
  }
  .markdown-body :global(h2),
  .markdown-body :global(h3),
  .markdown-body :global(h4) {
    font-family: var(--font-display);
    color: var(--fg);
    font-weight: 600;
    margin: 0.65rem 0 0.3rem;
  }
  .markdown-body :global(h2) {
    font-size: 0.95rem;
  }
  .markdown-body :global(h3) {
    font-size: 0.875rem;
  }
  .markdown-body :global(h4) {
    font-size: 0.84rem;
  }
  .markdown-body :global(ul) {
    margin: 0.35rem 0;
    padding-left: 1.1rem;
    list-style: disc;
  }
  .markdown-body :global(li) {
    margin: 0.15rem 0;
  }
  .markdown-body :global(code) {
    font-family: var(--font-mono);
    font-size: 0.78em;
    background: var(--surface-2);
    color: var(--inline-code);
    border-radius: 4px;
    padding: 0.1rem 0.3rem;
  }
  .markdown-body :global(pre) {
    margin: 0.5rem 0;
    padding: 0.65rem 0.75rem;
    border-radius: var(--radius-widget-sm);
    border: 1px solid var(--code-border);
    background: var(--code-bg);
    overflow-x: auto;
  }
  .markdown-body :global(pre code) {
    background: transparent;
    color: var(--code-text);
    padding: 0;
  }
  .markdown-body :global(a) {
    color: var(--accent);
    text-decoration: underline;
    text-underline-offset: 2px;
  }
  .markdown-body :global(strong) {
    color: var(--fg);
    font-weight: 600;
  }
  .markdown-body :global(img) {
    display: block;
    max-width: 100%;
    max-height: 420px;
    margin: 0.6rem 0;
    border-radius: var(--radius-widget);
    border: 1px solid var(--border);
    object-fit: contain;
  }
</style>
