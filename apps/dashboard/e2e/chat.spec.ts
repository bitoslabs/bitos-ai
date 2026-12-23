import { expect, test } from "@playwright/test";
import { gotoApp, mockApi, trackErrors } from "./helpers";

const SSE_BODY = [
  'data: {"model":"mock-model","choices":[{"delta":{"content":"Hello "}}]}\n\n',
  'data: {"choices":[{"delta":{"content":"from SSE"}}]}\n\n',
  'data: {"usage":{"completion_tokens":2}}\n\n',
  "data: [DONE]\n\n",
].join("");

test.describe("Multi-target AI Chat", () => {
  test("selects a target and streams an SSE reply from the local endpoint", async ({ page }) => {
    await mockApi(page);
    const captured: { body: Record<string, unknown> | null } = { body: null };
    await page.route("**/v1/chat/completions", async (route) => {
      captured.body = JSON.parse(route.request().postData() ?? "{}") as Record<string, unknown>;
      await route.fulfill({
        status: 200,
        contentType: "text/event-stream",
        headers: { "cache-control": "no-cache" },
        body: SSE_BODY,
      });
    });

    const errors = trackErrors(page);
    await gotoApp(page, "/chat");
    await expect(page.getByRole("heading", { name: "AI Chat" })).toBeVisible();

    // Target selector includes the local endpoint, node targets and the NIP-90 DVM.
    const target = page.getByLabel("Chat target");
    await expect(target).toBeVisible();
    const optionTexts = await target.locator("option").allTextContents();
    expect(optionTexts.join(" | ")).toContain("Local endpoint");
    expect(optionTexts.join(" | ")).toContain("alpha-llm-worker");
    expect(optionTexts.join(" | ")).toContain("Nostr NIP-90 DVM");
    await expect(target).toHaveValue("local");

    await page.getByLabel("Message input").fill("Hi there");
    await page.getByRole("button", { name: "Send", exact: true }).click();

    const messages = page.getByLabel("Chat messages");
    await expect(messages).toContainText("Hi there");
    await expect(messages).toContainText("Hello from SSE");
    await expect(page.getByRole("alert")).toHaveCount(0);

    expect(captured.body).not.toBeNull();
    const chatRequest = captured.body as Record<string, unknown>;
    expect(chatRequest).toMatchObject({ stream: true });
    expect(chatRequest.model).toBe("default");
    expect(chatRequest.messages).toEqual([{ role: "user", content: "Hi there" }]);

    await page.waitForTimeout(200);
    expect(errors, errors.join("\n")).toEqual([]);
  });

  test("switching to the DVM target surfaces the signer requirement and send fails clearly without one", async ({
    page,
  }) => {
    await mockApi(page);
    await gotoApp(page, "/chat");

    await page.getByLabel("Chat target").selectOption("dvm");
    await expect(page.getByText("NIP-07 signed").first()).toBeVisible();
    await page.getByRole("button", { name: "Toggle inspector" }).click();
    await expect(page.getByText("Route & Privacy")).toBeVisible();

    await page.getByLabel("Message input").fill("hello dvm");
    await page.getByRole("button", { name: "Send", exact: true }).click();
    const messages = page.getByLabel("Chat messages");
    await expect(messages).toContainText("hello dvm");
    // No NIP-07 signer in headless Chromium: the real flow must fail loudly,
    // not fall back to a simulated stream.
    await expect(messages).toContainText(/NIP-07 signer not available/i, { timeout: 15_000 });
  });
});
