import { describe, expect, it } from "vitest";
import {
  buildSearchContext,
  mergeSearchSources,
  parseDuckDuckGoResults,
  parseWikipediaResults,
} from "../src/services/web-search";

describe("web search result parsers", () => {
  it("parses Wikipedia search results into sources", () => {
    const sources = parseWikipediaResults(
      {
        query: {
          search: [
            { title: "Nostr", snippet: "Nostr is a <span>decentralized</span> protocol" },
            { title: "NIP-90", snippet: "Data vending machines" },
          ],
        },
      },
      2,
    );
    expect(sources).toHaveLength(2);
    expect(sources[0]).toMatchObject({
      title: "Nostr",
      url: "https://en.wikipedia.org/wiki/Nostr",
      snippet: "Nostr is a decentralized protocol",
      source: "wikipedia",
    });
  });

  it("parses DuckDuckGo abstract and flattened related topics", () => {
    const sources = parseDuckDuckGoResults(
      {
        Heading: "Nostr",
        AbstractText: "Nostr is an open protocol.",
        AbstractURL: "https://duckduckgo.com/Nostr",
        RelatedTopics: [
          { Text: "Nostr protocol - relay notes", FirstURL: "https://example.org/nostr" },
          {
            Name: "Group",
            Topics: [{ Text: "NIP-01 - basic protocol", FirstURL: "https://example.org/nip01" }],
          },
        ],
      },
      3,
    );
    expect(sources).toHaveLength(3);
    expect(sources[0]).toMatchObject({ title: "Nostr", source: "duckduckgo" });
    expect(sources.map((s) => s.url)).toContain("https://example.org/nip01");
  });

  it("merges sources without duplicate URLs up to the limit", () => {
    const merged = mergeSearchSources(
      2,
      [{ title: "A", url: "https://a", snippet: "", source: "duckduckgo" }],
      [
        { title: "A", url: "https://a", snippet: "", source: "wikipedia" },
        { title: "B", url: "https://b", snippet: "", source: "wikipedia" },
        { title: "C", url: "https://c", snippet: "", source: "wikipedia" },
      ],
    );
    expect(merged.map((s) => s.url)).toEqual(["https://a", "https://b"]);
  });

  it("builds numbered search context for the system prompt", () => {
    const context = buildSearchContext([
      {
        title: "Nostr",
        url: "https://en.wikipedia.org/wiki/Nostr",
        snippet: "Protocol",
        source: "wikipedia",
      },
    ]);
    expect(context).toContain("[1] Nostr");
    expect(context).toContain("https://en.wikipedia.org/wiki/Nostr");
    expect(buildSearchContext([])).toBe("");
  });
});
