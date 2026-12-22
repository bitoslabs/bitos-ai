import type { ChatSource } from "$lib/types";

export interface WebSearchOptions {
  limit?: number;
  signal?: AbortSignal;
  timeoutMs?: number;
}

function stripHtml(input: string): string {
  return input
    .replace(/<[^>]*>/g, " ")
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/\s+/g, " ")
    .trim();
}

function fetchWithTimeout(url: string, timeoutMs: number, signal?: AbortSignal): Promise<Response> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(new Error("search timed out")), timeoutMs);
  const onAbort = () => controller.abort(signal?.reason);
  if (signal) {
    if (signal.aborted) controller.abort(signal.reason);
    else signal.addEventListener("abort", onAbort, { once: true });
  }
  return fetch(url, { headers: { Accept: "application/json" }, signal: controller.signal }).finally(
    () => {
      clearTimeout(timer);
      if (signal) signal.removeEventListener("abort", onAbort);
    },
  );
}

interface WikipediaResponse {
  query?: { search?: Array<{ title?: string; snippet?: string }> };
}

export function parseWikipediaResults(data: WikipediaResponse, limit: number): ChatSource[] {
  return (data.query?.search ?? [])
    .filter((item) => item.title)
    .slice(0, limit)
    .map((item) => ({
      title: String(item.title),
      url: `https://en.wikipedia.org/wiki/${encodeURIComponent(String(item.title).replace(/ /g, "_"))}`,
      snippet: stripHtml(String(item.snippet ?? "")).slice(0, 320),
      source: "wikipedia",
    }));
}

interface DuckDuckGoResponse {
  AbstractText?: string;
  AbstractURL?: string;
  Heading?: string;
  RelatedTopics?: Array<
    | { Text?: string; FirstURL?: string }
    | { Name?: string; Topics?: Array<{ Text?: string; FirstURL?: string }> }
  >;
}

export function parseDuckDuckGoResults(data: DuckDuckGoResponse, limit: number): ChatSource[] {
  const out: ChatSource[] = [];
  if (data.AbstractText && data.AbstractURL) {
    out.push({
      title: data.Heading || "DuckDuckGo summary",
      url: data.AbstractURL,
      snippet: stripHtml(data.AbstractText).slice(0, 320),
      source: "duckduckgo",
    });
  }
  for (const topic of data.RelatedTopics ?? []) {
    if (out.length >= limit) break;
    if ("FirstURL" in topic && topic.FirstURL && topic.Text) {
      const text = stripHtml(topic.Text);
      out.push({
        title: text.split(" - ")[0].slice(0, 120) || "DuckDuckGo result",
        url: topic.FirstURL,
        snippet: text.slice(0, 320),
        source: "duckduckgo",
      });
    } else if ("Topics" in topic && Array.isArray(topic.Topics)) {
      for (const nested of topic.Topics) {
        if (out.length >= limit) break;
        if (nested.FirstURL && nested.Text) {
          const text = stripHtml(nested.Text);
          out.push({
            title: text.split(" - ")[0].slice(0, 120) || "DuckDuckGo result",
            url: nested.FirstURL,
            snippet: text.slice(0, 320),
            source: "duckduckgo",
          });
        }
      }
    }
  }
  return out.slice(0, limit);
}

export function mergeSearchSources(limit: number, ...lists: ChatSource[][]): ChatSource[] {
  const seen = new Set<string>();
  const out: ChatSource[] = [];
  for (const list of lists) {
    for (const item of list) {
      if (!item.url || seen.has(item.url)) continue;
      seen.add(item.url);
      out.push(item);
      if (out.length >= limit) return out;
    }
  }
  return out;
}

/**
 * Keyless web search using CORS-enabled public endpoints (Wikipedia API +
 * DuckDuckGo Instant Answer). Returns an empty list instead of throwing when
 * both sources are unavailable so chat can continue without augmentation.
 */
export async function searchWeb(
  query: string,
  options: WebSearchOptions = {},
): Promise<ChatSource[]> {
  const q = query.trim();
  if (!q) return [];
  const limit = options.limit ?? 4;
  const timeoutMs = options.timeoutMs ?? 6500;
  const wikiUrl = `https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch=${encodeURIComponent(
    q,
  )}&format=json&origin=*&srlimit=${limit}`;
  const ddgUrl = `https://api.duckduckgo.com/?q=${encodeURIComponent(q)}&format=json&no_html=1&skip_disambig=1`;

  const [wiki, ddg] = await Promise.allSettled([
    fetchWithTimeout(wikiUrl, timeoutMs, options.signal).then((r) => {
      if (!r.ok) throw new Error(`wikipedia ${r.status}`);
      return r.json() as Promise<WikipediaResponse>;
    }),
    fetchWithTimeout(ddgUrl, timeoutMs, options.signal).then((r) => {
      if (!r.ok) throw new Error(`ddg ${r.status}`);
      return r.json() as Promise<DuckDuckGoResponse>;
    }),
  ]);

  const wikiResults = wiki.status === "fulfilled" ? parseWikipediaResults(wiki.value, limit) : [];
  const ddgResults = ddg.status === "fulfilled" ? parseDuckDuckGoResults(ddg.value, limit) : [];
  return mergeSearchSources(limit, ddgResults, wikiResults);
}

export function buildSearchContext(sources: ChatSource[]): string {
  if (sources.length === 0) return "";
  const lines = sources.map(
    (source, index) => `[${index + 1}] ${source.title} — ${source.url}\n${source.snippet}`,
  );
  return [
    "Web search results (use them when relevant and cite sources inline as [1], [2], …):",
    ...lines,
  ].join("\n");
}
