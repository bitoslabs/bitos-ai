import { expect, test } from "@playwright/test";
import { gotoApp, mockApi, trackErrors } from "./helpers";

const SSE_REPLY = 'data: {"model":"mock","choices":[{"delta":{"content":"Grounded answer"}}]}\n\ndata: [DONE]\n\n';

const PNG_1X1 = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/p9sAAAAASUVORK5CYII=",
  "base64",
);

async function mockChatStream(page: import("@playwright/test").Page, captured: {
  bodies: Array<Record<string, unknown>>;
}): Promise<void> {
  await page.route("**/v1/chat/completions", async (route) => {
    captured.bodies.push(JSON.parse(route.request().postData() ?? "{}") as Record<string, unknown>);
    await route.fulfill({
      status: 200,
      contentType: "text/event-stream",
      headers: { "cache-control": "no-cache" },
      body: SSE_REPLY,
    });
  });
}

test.describe("Chat tools UX", () => {
  test("templates, system prompt and web search context reach the model", async ({ page }) => {
    await mockApi(page);
    const captured = { bodies: [] as Array<Record<string, unknown>> };
    await mockChatStream(page, captured);

    let wikiCalls = 0;
    await page.route("**/w/api.php**", async (route) => {
      wikiCalls += 1;
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        headers: { "access-control-allow-origin": "*" },
        body: JSON.stringify({
          query: { search: [{ title: "Nostr", snippet: "Nostr is an <span>open</span> protocol." }] },
        }),
      });
    });
    await page.route("**/api.duckduckgo.com/**", async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        headers: { "access-control-allow-origin": "*" },
        body: JSON.stringify({ Heading: "Nostr", AbstractText: "", AbstractURL: "", RelatedTopics: [] }),
      });
    });

    const errors = trackErrors(page);
    await gotoApp(page, "/chat");

    // Templates popover fills the composer.
    await page.getByRole("button", { name: "Prompt templates" }).click();
    await page.getByRole("button", { name: /Explain code/ }).click();
    await expect(page.getByLabel("Message input")).toHaveValue(/Explain this code/);

    // System prompt drawer.
    await page.getByRole("button", { name: "System prompt" }).click();
    await expect(page.getByText("System prompt", { exact: true }).first()).toBeVisible();
    await page.getByLabel("Custom instructions").fill("Answer like a concise Rust engineer.");
    await page.getByRole("button", { name: "Done" }).click();
    await expect(page.getByText("System", { exact: true }).first()).toBeVisible();

    // Enable web search, send a question, and verify context + sources render.
    await page.getByRole("button", { name: "Toggle web search" }).click();
    await page.getByLabel("Message input").fill("What is Nostr?");
    await page.getByRole("button", { name: "Send", exact: true }).click();

    const messages = page.getByLabel("Chat messages");
    await expect(messages).toContainText("Grounded answer");
    await expect(messages).toContainText("Web sources (1)");
    await expect(messages.getByRole("link", { name: /Nostr/ }).first()).toBeVisible();
    expect(wikiCalls).toBeGreaterThanOrEqual(1);

    expect(captured.bodies.length).toBeGreaterThanOrEqual(1);
    const body = captured.bodies[0];
    const sent = body.messages as Array<{ role: string; content: unknown }>;
    expect(sent[0]).toMatchObject({ role: "system" });
    expect(String(sent[0].content)).toContain("Answer like a concise Rust engineer.");
    expect(String(sent[0].content)).toContain("Web search results");
    expect(String(sent[0].content)).toContain("[1] Nostr");
    expect(sent[sent.length - 1]).toMatchObject({ role: "user", content: "What is Nostr?" });
    expect(errors, errors.join("\n")).toEqual([]);
  });

  test("attaches text files and images (multimodal payload)", async ({ page }) => {
    await mockApi(page);
    const captured = { bodies: [] as Array<Record<string, unknown>> };
    await mockChatStream(page, captured);
    const errors = trackErrors(page);
    await gotoApp(page, "/chat");

    const fileInputs = page.locator('input[type="file"]');
    await fileInputs.nth(0).setInputFiles({
      name: "pixel.png",
      mimeType: "image/png",
      buffer: PNG_1X1,
    });
    await fileInputs.nth(1).setInputFiles({
      name: "notes.txt",
      mimeType: "text/plain",
      buffer: Buffer.from("secret project context 123"),
    });

    await expect(page.getByAltText("pixel.png")).toBeVisible();
    await expect(page.getByText(/notes\.txt/).first()).toBeVisible();

    await page.getByLabel("Message input").fill("Summarize the attachment");
    await page.getByRole("button", { name: "Send", exact: true }).click();
    await expect(page.getByLabel("Chat messages")).toContainText("Grounded answer");

    // User bubble shows the attached image and text chip.
    await expect(page.getByLabel("Chat messages").getByAltText("pixel.png")).toBeVisible();
    await expect(page.getByLabel("Chat messages").getByText(/notes\.txt/)).toBeVisible();

    const body = captured.bodies[0];
    const sent = body.messages as Array<{ role: string; content: unknown }>;
    const user = sent[sent.length - 1];
    expect(Array.isArray(user.content)).toBe(true);
    const parts = user.content as Array<{ type: string; text?: string; image_url?: { url: string } }>;
    const textPart = parts.find((part) => part.type === "text");
    expect(textPart?.text).toContain("Attached file context");
    expect(textPart?.text).toContain("secret project context 123");
    const imagePart = parts.find((part) => part.type === "image_url");
    expect(imagePart?.image_url?.url).toMatch(/^data:image\/png;base64,/);
    expect(errors, errors.join("\n")).toEqual([]);
  });
});
