<script lang="ts">
  import {
    Check,
    EyeOff,
    MessageSquarePlus,
    Pencil,
    Pin,
    PinOff,
    Search,
    Trash2,
    X,
  } from "@lucide/svelte";
  import type { ChatThread } from "$lib/types";
  import { cn } from "$lib/utils";
  import { chat } from "$state/chat.svelte";
  import { ui } from "$state/ui.svelte";

  let {
    mobileOpen = $bindable(false),
    onnew,
    onselect,
    onnewephemeral,
  }: {
    mobileOpen?: boolean;
    onnew?: () => void;
    onselect?: (threadId: string) => void;
    onnewephemeral?: () => void;
  } = $props();

  let editingId = $state<string | null>(null);
  let draftTitle = $state("");

  interface ThreadGroup {
    label: string;
    items: ChatThread[];
  }

  const groups = $derived.by(() => {
    const list = chat.filteredThreads;
    const now = new Date();
    const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
    const startOfYesterday = startOfToday - 86_400_000;
    const startOfWeek = startOfToday - 7 * 86_400_000;

    const pinned: ChatThread[] = [];
    const today: ChatThread[] = [];
    const yesterday: ChatThread[] = [];
    const week: ChatThread[] = [];
    const older: ChatThread[] = [];

    for (const thread of list) {
      if (thread.pinned) {
        pinned.push(thread);
      } else if (thread.updatedAt >= startOfToday) {
        today.push(thread);
      } else if (thread.updatedAt >= startOfYesterday) {
        yesterday.push(thread);
      } else if (thread.updatedAt >= startOfWeek) {
        week.push(thread);
      } else {
        older.push(thread);
      }
    }

    const out: ThreadGroup[] = [];
    if (pinned.length > 0) out.push({ label: "Pinned", items: pinned });
    if (today.length > 0) out.push({ label: "Today", items: today });
    if (yesterday.length > 0) out.push({ label: "Yesterday", items: yesterday });
    if (week.length > 0) out.push({ label: "Previous 7 days", items: week });
    if (older.length > 0) out.push({ label: "Older", items: older });
    return out;
  });

  function startRename(thread: ChatThread, event: MouseEvent): void {
    event.stopPropagation();
    editingId = thread.id;
    draftTitle = thread.title;
  }

  function commitRename(threadId: string): void {
    if (editingId !== threadId) return;
    if (draftTitle.trim()) chat.renameThread(threadId, draftTitle);
    editingId = null;
    draftTitle = "";
  }

  function cancelRename(): void {
    editingId = null;
    draftTitle = "";
  }

  function handleSelect(threadId: string): void {
    chat.selectThread(threadId);
    onselect?.(threadId);
    mobileOpen = false;
  }

  function handleDelete(thread: ChatThread, event: MouseEvent): void {
    event.stopPropagation();
    chat.deleteThread(thread.id);
    ui.toast("Chat deleted", { tone: "info", description: thread.title, dedupeKey: "chat-delete" });
  }

  function handlePin(thread: ChatThread, event: MouseEvent): void {
    event.stopPropagation();
    chat.togglePin(thread.id);
  }
</script>

{#if mobileOpen}
  <button
    type="button"
    aria-label="Close chat list"
    class="fixed inset-0 z-40 bg-[var(--scrim)] backdrop-blur-sm md:hidden"
    onclick={() => (mobileOpen = false)}
  ></button>
{/if}

<aside
  class={cn(
    "app-card flex min-h-0 flex-col overflow-hidden transition-transform duration-200",
    // Mobile: slide-over drawer
    "fixed inset-y-3 left-3 z-50 w-[264px] max-w-[82vw] shadow-2xl md:static md:inset-auto md:z-auto md:h-full md:w-full md:max-w-none md:shadow-none",
    mobileOpen ? "translate-x-0" : "-translate-x-[115%] md:translate-x-0",
  )}
  aria-label="Chat conversations"
>
  <div class="flex shrink-0 items-center gap-1.5 border-b border-line p-2.5">
    <button
      type="button"
      class="btn btn-primary btn-sm flex-1 justify-start"
      onclick={() => {
        onnew?.();
        mobileOpen = false;
      }}
    >
      <MessageSquarePlus class="size-3.5" />
      New chat
    </button>
    <button
      type="button"
      class="btn btn-outline btn-icon btn-sm"
      title="Temporary chat (not saved)"
      aria-label="Temporary chat"
      onclick={() => {
        onnewephemeral?.();
        mobileOpen = false;
      }}
    >
      <EyeOff class="size-3.5" />
    </button>
    <button
      type="button"
      class="btn btn-ghost btn-icon btn-sm md:hidden"
      aria-label="Close chat list"
      onclick={() => (mobileOpen = false)}
    >
      <X class="size-4" />
    </button>
  </div>

  <div class="shrink-0 px-2.5 pb-2 pt-2.5">
    <div class="relative flex items-center">
      <Search class="pointer-events-none absolute left-2.5 size-3.5 text-muted-2" />
      <input
        type="search"
        class="input !h-8 pl-8 pr-7 text-xs"
        placeholder="Search chats…"
        aria-label="Search chats"
        bind:value={chat.searchQuery}
      />
      {#if chat.searchQuery}
        <button
          type="button"
          class="absolute right-1.5 grid size-5 place-items-center rounded text-muted-2 hover:bg-surface-2 hover:text-fg"
          aria-label="Clear search"
          onclick={() => (chat.searchQuery = "")}
        >
          <X class="size-3" />
        </button>
      {/if}
    </div>
  </div>

  <div class="min-h-0 flex-1 overflow-y-auto px-2 pb-2">
    {#if groups.length === 0}
      <p class="px-2 py-8 text-center text-xs text-muted-2">No chats match “{chat.searchQuery}”.</p>
    {:else}
      {#each groups as group (group.label)}
        <div class="mb-3">
          <div class="dash-eyebrow mb-1 px-2 pt-1">{group.label}</div>
          <ul class="space-y-0.5">
            {#each group.items as thread (thread.id)}
              <li>
                {#if editingId === thread.id}
                  <form
                    class="flex items-center gap-1 rounded-[var(--radius-widget-sm)] border border-[var(--accent-border)] bg-accent-soft px-1.5 py-1"
                    onsubmit={(e) => {
                      e.preventDefault();
                      commitRename(thread.id);
                    }}
                  >
                    <input
                      type="text"
                      class="input-bare min-w-0 flex-1 text-xs font-medium text-fg"
                      aria-label="Rename chat"
                      bind:value={draftTitle}
                      onkeydown={(e) => {
                        if (e.key === "Escape") cancelRename();
                      }}
                    />
                    <button
                      type="submit"
                      class="grid size-6 shrink-0 place-items-center rounded text-accent hover:bg-surface-2"
                      aria-label="Save name"
                    >
                      <Check class="size-3.5" />
                    </button>
                    <button
                      type="button"
                      class="grid size-6 shrink-0 place-items-center rounded text-muted hover:bg-surface-2"
                      aria-label="Cancel rename"
                      onclick={cancelRename}
                    >
                      <X class="size-3.5" />
                    </button>
                  </form>
                {:else}
                  <div
                    class={cn(
                      "group relative flex items-center gap-1.5 rounded-[var(--radius-widget-sm)] px-2.5 py-2 text-left transition-colors",
                      thread.id === chat.activeThreadId
                        ? "bg-accent-soft text-fg"
                        : "text-muted hover:bg-surface-2 hover:text-fg",
                    )}
                  >
                    <button
                      type="button"
                      class="min-w-0 flex-1 text-left"
                      onclick={() => handleSelect(thread.id)}
                    >
                      <span class="flex items-center gap-1.5">
                        {#if chat.isStreaming(thread.id)}
                          <span
                            class="pulse-dot inline-block size-1.5 shrink-0 rounded-full bg-accent"
                            title="Streaming in background"
                          ></span>
                        {:else if thread.ephemeral}
                          <EyeOff class="size-3 shrink-0 text-muted-2" />
                        {:else if thread.pinned}
                          <Pin class="size-3 shrink-0 text-accent" />
                        {/if}
                        <span
                          class={cn(
                            "truncate text-xs",
                            thread.id === chat.activeThreadId ? "font-semibold" : "font-medium",
                          )}
                        >
                          {thread.title}
                        </span>
                      </span>
                      <span class="mt-0.5 block truncate text-[10px] text-muted-2 tabular">
                        {thread.messages.length} msg{thread.messages.length === 1 ? "" : "s"}
                        {#if thread.ephemeral}
                          · temp
                        {/if}
                      </span>
                    </button>

                    <div
                      class="flex shrink-0 items-center gap-0.5 opacity-0 transition-opacity group-hover:opacity-100 group-focus-within:opacity-100 max-sm:opacity-100"
                    >
                      <button
                        type="button"
                        class="grid size-6 place-items-center rounded text-muted-2 hover:bg-panel hover:text-accent"
                        title={thread.pinned ? "Unpin" : "Pin"}
                        aria-label={thread.pinned ? "Unpin chat" : "Pin chat"}
                        onclick={(e) => handlePin(thread, e)}
                      >
                        {#if thread.pinned}
                          <PinOff class="size-3" />
                        {:else}
                          <Pin class="size-3" />
                        {/if}
                      </button>
                      <button
                        type="button"
                        class="grid size-6 place-items-center rounded text-muted-2 hover:bg-panel hover:text-fg"
                        title="Rename"
                        aria-label="Rename chat"
                        onclick={(e) => startRename(thread, e)}
                      >
                        <Pencil class="size-3" />
                      </button>
                      <button
                        type="button"
                        class="grid size-6 place-items-center rounded text-muted-2 hover:bg-err-soft hover:text-[var(--err)]"
                        title="Delete"
                        aria-label="Delete chat"
                        onclick={(e) => handleDelete(thread, e)}
                      >
                        <Trash2 class="size-3" />
                      </button>
                    </div>
                  </div>
                {/if}
              </li>
            {/each}
          </ul>
        </div>
      {/each}
    {/if}
  </div>

  <div class="flex shrink-0 items-center justify-between border-t border-line px-3 py-2 text-[10.5px] text-muted-2 tabular">
    <span>{chat.threads.length} conversation{chat.threads.length === 1 ? "" : "s"}</span>
    {#if chat.activeStreamingCount > 0}
      <span class="inline-flex items-center gap-1 font-medium text-accent">
        <span class="pulse-dot inline-block size-1.5 rounded-full bg-accent"></span>
        {chat.activeStreamingCount} active
      </span>
    {:else}
      <span>Saved locally</span>
    {/if}
  </div>
</aside>
