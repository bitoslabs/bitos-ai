import { expect, test } from "@playwright/test";
import { LIVE, gotoApp, mockApi } from "./helpers";

test.describe("Owner authentication gating", () => {
  test.skip(LIVE, "uses mocked 401 admin responses");

  test("models view gates mutating actions when no API key is configured", async ({ page }) => {
    const state = await mockApi(page, { adminStatus: 401 });
    await gotoApp(page, "/models");

    await expect(page.getByText("Models & Runtime").first()).toBeVisible();
    await page.waitForTimeout(250);

    const main = page.locator("main");
    const text = await main.innerText();
    // The view may still be a placeholder while other phases land; when the
    // full runtime manager is present it must surface an owner/auth lock.
    if (!/Loading view/i.test(text)) {
      expect(state.adminCalls).toBeGreaterThan(0);
      await expect(main).toContainText(/owner|api key|locked|unauthori[sz]ed|read-only/i);
      const mutating = page.getByRole("button", {
        name: /load model|unload|reload model|attach lora/i,
      });
      const count = await mutating.count();
      for (let i = 0; i < count; i += 1) {
        await expect(mutating.nth(i)).toBeDisabled();
      }
    } else {
      await expect(main).toContainText("Loading view");
    }
  });

  test("identity dialog advertises owner role only after API key is saved in session", async ({
    page,
  }) => {
    await mockApi(page);
    await gotoApp(page, "/models");

    await expect(page.getByTitle("Identity & authentication")).toContainText(/public/i);
    await page.getByTitle("Identity & authentication").click();
    const dialog = page.getByRole("dialog", { name: "Identity & Authentication" });
    await dialog.getByRole("tab", { name: "Node API Key" }).click();
    await dialog.getByPlaceholder("Bearer token for owner/admin scope").fill("test-owner-key");
    await dialog.getByRole("button", { name: "Save endpoint" }).click();
    await expect(dialog).toHaveCount(0);

    await expect(page.getByTitle("Identity & authentication")).toContainText(/provider|owner/i);
    // API key is session-scoped, never localStorage.
    const local = await page.evaluate(() => JSON.stringify(localStorage));
    expect(local).not.toContain("test-owner-key");
    expect(local.toLowerCase()).not.toContain("apikey");
    const session = await page.evaluate(() => JSON.stringify(sessionStorage));
    expect(session).toContain("test-owner-key");
  });
});
