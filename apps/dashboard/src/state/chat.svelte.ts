import type { ChatMessage, ChatThread } from "$lib/types";
import { uid } from "$lib/utils";

const STORAGE_KEY = "bitos.chat.threads";
const UI_PREF_KEY = "bitos.chat.prefs";
const MAX_PERSISTED_THREADS = 80;

interface ChatPrefs {
  sidebarOpen: boolean;
  inspectorOpen: boolean;
  activeThreadId: string | null;
}

function makeThread(overrides: Partial<ChatThread> = {}): ChatThread {
  const now = Date.now();
  return {
    id: uid("thr"),
    title: "New chat",
    messages: [],
    targetId: "local",
    modelOverride: "",
    systemPrompt: "",
    pinned: false,
    ephemeral: false,
    createdAt: now,
    updatedAt: now,
    ...overrides,
  };
}

function sanitizeForStorage(threads: ChatThread[]): ChatThread[] {
  return threads
    .filter((t) => !t.ephemeral)
    .slice(0, MAX_PERSISTED_THREADS)
    .map((thread) => ({
      ...thread,
      messages: thread.messages.map((msg) => ({
        ...msg,
        // Drop large inline image dataUrls from localStorage so quota stays healthy.
        attachments: msg.attachments?.map((att) =>
          att.kind === "image" ? { ...att, dataUrl: undefined } : att,
        ),
      })),
    }));
}

function loadPrefs(): ChatPrefs {
  const fallback: ChatPrefs = { sidebarOpen: true, inspectorOpen: false, activeThreadId: null };
  if (typeof localStorage === "undefined") return fallback;
  try {
    const raw = localStorage.getItem(UI_PREF_KEY);
    if (!raw) return fallback;
    const parsed = JSON.parse(raw) as Partial<ChatPrefs>;
    return {
      sidebarOpen: typeof parsed.sidebarOpen === "boolean" ? parsed.sidebarOpen : true,
      inspectorOpen: parsed.inspectorOpen === true,
      activeThreadId: typeof parsed.activeThreadId === "string" ? parsed.activeThreadId : null,
    };
  } catch {
    return fallback;
  }
}

function loadThreads(): ChatThread[] {
  if (typeof localStorage === "undefined") return [];
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter((item): item is ChatThread => Boolean(item && typeof item.id === "string"))
      .map((item) => ({
        id: item.id,
        title: typeof item.title === "string" ? item.title : "Untitled chat",
        messages: Array.isArray(item.messages)
          ? item.messages.map((msg) => ({
              ...msg,
              id: typeof msg.id === "string" ? msg.id : uid("msg"),
            }))
          : [],
        targetId: typeof item.targetId === "string" ? item.targetId : "local",
        modelOverride: typeof item.modelOverride === "string" ? item.modelOverride : "",
        systemPrompt: typeof item.systemPrompt === "string" ? item.systemPrompt : "",
        pinned: item.pinned === true,
        ephemeral: false,
        createdAt: typeof item.createdAt === "number" ? item.createdAt : Date.now(),
        updatedAt: typeof item.updatedAt === "number" ? item.updatedAt : Date.now(),
      }));
  } catch {
    return [];
  }
}

function deriveTitle(text: string): string {
  const cleaned = text.replace(/\s+/g, " ").trim();
  if (!cleaned) return "New chat";
  const chars = Array.from(cleaned);
  return chars.length > 48 ? `${chars.slice(0, 48).join("").trim()}…` : cleaned;
}

class ChatStore {
  threads = $state<ChatThread[]>([]);
  activeThreadId = $state<string>("");
  sidebarOpen = $state(true);
  inspectorOpen = $state(false);
  searchQuery = $state("");
  streamingByThread = $state<Record<string, boolean>>({});

  private controllers = new Map<string, AbortController>();
  private persistTimer: ReturnType<typeof setTimeout> | null = null;

  constructor() {
    const prefs = loadPrefs();
    const loaded = loadThreads();
    this.sidebarOpen = prefs.sidebarOpen;
    this.inspectorOpen = prefs.inspectorOpen;

    if (loaded.length > 0) {
      this.threads = loaded;
      const found = prefs.activeThreadId ? loaded.find((t) => t.id === prefs.activeThreadId) : null;
      this.activeThreadId = found?.id ?? loaded[0].id;
    } else {
      const initial = makeThread();
      this.threads = [initial];
      this.activeThreadId = initial.id;
    }
  }

  get activeThread(): ChatThread {
    return this.threads.find((t) => t.id === this.activeThreadId) ?? this.threads[0];
  }

  get sortedThreads(): ChatThread[] {
    return [...this.threads].sort((a, b) => {
      if (Boolean(a.pinned) !== Boolean(b.pinned)) return a.pinned ? -1 : 1;
      return b.updatedAt - a.updatedAt;
    });
  }

  get filteredThreads(): ChatThread[] {
    const q = this.searchQuery.trim().toLowerCase();
    const list = this.sortedThreads;
    if (!q) return list;
    return list.filter(
      (t) =>
        t.title.toLowerCase().includes(q) ||
        t.messages.some((m) => m.content.toLowerCase().includes(q)),
    );
  }

  isStreaming(threadId: string): boolean {
    return this.streamingByThread[threadId] === true;
  }

  get activeStreamingCount(): number {
    return Object.values(this.streamingByThread).filter(Boolean).length;
  }

  private persistPrefs(): void {
    if (typeof localStorage === "undefined") return;
    try {
      localStorage.setItem(
        UI_PREF_KEY,
        JSON.stringify({
          sidebarOpen: this.sidebarOpen,
          inspectorOpen: this.inspectorOpen,
          activeThreadId: this.activeThreadId,
        } satisfies ChatPrefs),
      );
    } catch {
      // ignore storage errors
    }
  }

  schedulePersist(): void {
    if (typeof localStorage === "undefined") return;
    if (this.persistTimer) clearTimeout(this.persistTimer);
    this.persistTimer = setTimeout(() => {
      this.persistNow();
    }, 180);
  }

  persistNow(): void {
    if (this.persistTimer) {
      clearTimeout(this.persistTimer);
      this.persistTimer = null;
    }
    if (typeof localStorage === "undefined") return;
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(sanitizeForStorage(this.threads)));
    } catch {
      // Quota exceeded or private mode — degrade silently.
    }
    this.persistPrefs();
  }

  setSidebarOpen(open: boolean): void {
    this.sidebarOpen = open;
    this.persistPrefs();
  }

  toggleSidebar(): void {
    this.setSidebarOpen(!this.sidebarOpen);
  }

  setInspectorOpen(open: boolean): void {
    this.inspectorOpen = open;
    this.persistPrefs();
  }

  toggleInspector(): void {
    this.setInspectorOpen(!this.inspectorOpen);
  }

  createThread(options: Partial<ChatThread> = {}): ChatThread {
    // Reuse an existing empty non-ephemeral thread if creating a normal chat.
    if (!options.ephemeral && !options.messages?.length) {
      const existingEmpty = this.threads.find(
        (t) =>
          !t.ephemeral &&
          t.messages.length === 0 &&
          t.title === "New chat" &&
          !this.isStreaming(t.id),
      );
      if (existingEmpty) {
        if (options.targetId) existingEmpty.targetId = options.targetId;
        this.activeThreadId = existingEmpty.id;
        this.persistPrefs();
        return existingEmpty;
      }
    }

    const thread = makeThread(options);
    this.threads = [thread, ...this.threads];
    this.activeThreadId = thread.id;
    this.persistNow();
    return thread;
  }

  selectThread(threadId: string): void {
    if (!this.threads.some((t) => t.id === threadId)) return;
    this.activeThreadId = threadId;
    this.persistPrefs();
  }

  renameThread(threadId: string, title: string): void {
    const trimmed = title.trim();
    if (!trimmed) return;
    this.threads = this.threads.map((t) =>
      t.id === threadId ? { ...t, title: trimmed, updatedAt: Date.now() } : t,
    );
    this.persistNow();
  }

  togglePin(threadId: string): void {
    this.threads = this.threads.map((t) => (t.id === threadId ? { ...t, pinned: !t.pinned } : t));
    this.persistNow();
  }

  deleteThread(threadId: string): void {
    this.stopStream(threadId);
    const remaining = this.threads.filter((t) => t.id !== threadId);
    if (remaining.length === 0) {
      const fresh = makeThread();
      this.threads = [fresh];
      this.activeThreadId = fresh.id;
    } else {
      this.threads = remaining;
      if (this.activeThreadId === threadId) {
        this.activeThreadId = this.sortedThreads[0].id;
      }
    }
    this.persistNow();
  }

  clearThread(threadId: string): void {
    this.stopStream(threadId);
    this.threads = this.threads.map((t) =>
      t.id === threadId ? { ...t, title: "New chat", messages: [], updatedAt: Date.now() } : t,
    );
    this.persistNow();
  }

  updateThread(threadId: string, patch: Partial<ChatThread>): void {
    this.threads = this.threads.map((t) =>
      t.id === threadId ? { ...t, ...patch, updatedAt: patch.updatedAt ?? t.updatedAt } : t,
    );
    this.schedulePersist();
  }

  appendMessage(threadId: string, message: ChatMessage): ChatMessage {
    const msg: ChatMessage = {
      ...message,
      id: message.id ?? uid("msg"),
      createdAt: message.createdAt ?? Date.now(),
    };
    this.threads = this.threads.map((t) => {
      if (t.id !== threadId) return t;
      const shouldAutoTitle =
        t.title === "New chat" && message.role === "user" && message.content.trim().length > 0;
      return {
        ...t,
        title: shouldAutoTitle ? deriveTitle(message.content) : t.title,
        messages: [...t.messages, msg],
        updatedAt: Date.now(),
      };
    });
    this.schedulePersist();
    return msg;
  }

  patchMessage(threadId: string, messageId: string, patch: Partial<ChatMessage>): void {
    this.threads = this.threads.map((t) => {
      if (t.id !== threadId) return t;
      return {
        ...t,
        messages: t.messages.map((m) => (m.id === messageId ? { ...m, ...patch } : m)),
        updatedAt: Date.now(),
      };
    });
    this.schedulePersist();
  }

  patchMessageMeta(
    threadId: string,
    messageId: string,
    metaPatch: Partial<NonNullable<ChatMessage["meta"]>>,
  ): void {
    this.threads = this.threads.map((t) => {
      if (t.id !== threadId) return t;
      return {
        ...t,
        messages: t.messages.map((m) =>
          m.id === messageId ? { ...m, meta: { ...m.meta, ...metaPatch } } : m,
        ),
        updatedAt: Date.now(),
      };
    });
    this.schedulePersist();
  }

  appendToken(threadId: string, messageId: string, token: string): void {
    if (!token) return;
    this.threads = this.threads.map((t) => {
      if (t.id !== threadId) return t;
      return {
        ...t,
        messages: t.messages.map((m) =>
          m.id === messageId ? { ...m, content: m.content + token } : m,
        ),
        updatedAt: Date.now(),
      };
    });
  }

  deleteMessage(threadId: string, messageId: string): void {
    this.threads = this.threads.map((t) => {
      if (t.id !== threadId) return t;
      return {
        ...t,
        messages: t.messages.filter((m) => m.id !== messageId),
        updatedAt: Date.now(),
      };
    });
    this.persistNow();
  }

  truncateFrom(threadId: string, messageId: string, inclusive = true): void {
    this.threads = this.threads.map((t) => {
      if (t.id !== threadId) return t;
      const idx = t.messages.findIndex((m) => m.id === messageId);
      if (idx === -1) return t;
      return {
        ...t,
        messages: t.messages.slice(0, inclusive ? idx : idx + 1),
        updatedAt: Date.now(),
      };
    });
    this.persistNow();
  }

  startStream(threadId: string): AbortController {
    this.stopStream(threadId);
    const ctrl = new AbortController();
    this.controllers.set(threadId, ctrl);
    this.streamingByThread = { ...this.streamingByThread, [threadId]: true };
    return ctrl;
  }

  stopStream(threadId: string): void {
    const ctrl = this.controllers.get(threadId);
    if (ctrl) {
      ctrl.abort();
      this.controllers.delete(threadId);
    }
    if (this.streamingByThread[threadId]) {
      this.streamingByThread = { ...this.streamingByThread, [threadId]: false };
    }
  }

  finishStream(threadId: string, ctrl: AbortController): void {
    if (this.controllers.get(threadId) === ctrl) {
      this.controllers.delete(threadId);
      this.streamingByThread = { ...this.streamingByThread, [threadId]: false };
    }
    this.persistNow();
  }

  exportMarkdown(threadId: string): string {
    const thread = this.threads.find((t) => t.id === threadId);
    if (!thread) return "";
    const lines: string[] = [
      `# ${thread.title}`,
      "",
      `- **Exported:** ${new Date().toISOString()}`,
      `- **Messages:** ${thread.messages.length}`,
      "",
      "---",
      "",
    ];
    for (const msg of thread.messages) {
      const heading =
        msg.role === "user" ? "### You" : msg.role === "assistant" ? "### Assistant" : "### System";
      lines.push(heading);
      if (msg.meta?.model) {
        const details = [
          `model: \`${msg.meta.model}\``,
          msg.meta.tokens ? `${msg.meta.tokens} tok` : null,
          msg.meta.latencyMs ? `${msg.meta.latencyMs} ms` : null,
          msg.meta.e2ee ? "NIP-44 E2EE" : null,
        ].filter(Boolean);
        lines.push(`_${details.join(" · ")}_`);
      }
      lines.push("", msg.content, "", "---", "");
    }
    return lines.join("\n");
  }
}

export const chat = new ChatStore();
