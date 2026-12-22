import { expect, test } from "@playwright/test";
import { gotoApp, mockApi, trackErrors } from "./helpers";

const NAV_LABELS = [
  "Marketplace",
  "AI Chat",
  "Tasks & Swarm",
  "Model Hub",
  "Fleet Monitor",
  "Claimable Tasks",
  "Onboarding",
  "Earnings & Reputation",
  "Models & Runtime",
  "Settings",
  "Metrics",
  "Join Relay",
  "Wallet · Split-Sats",
];

test.describe("App shell", () => {
  test("loads with zero console errors and renders all role-grouped navigation", async ({
    page,
  }) => {
    await mockApi(page);
    const errors = trackErrors(page);
    await gotoApp(page, "/marketplace");

    const nav = page.getByRole("navigation", { name: "Primary navigation" });
    await expect(nav).toBeVisible();
    for (const label of NAV_LABELS) {
      await expect(nav.getByText(label, { exact: true })).toBeVisible();
    }

    const identity = page.getByTitle("Identity & authentication");
    await expect(identity).toBeVisible();
    await expect(identity).toContainText(/Watch \/ Disconnected/i);

    await expect(page.getByRole("heading", { name: "Marketplace" }).first()).toBeVisible();
    // Topbar indicators: relays counter, node endpoint and command palette trigger.
    await expect(page.getByTitle("Connected relays")).toContainText("relays");
    await expect(page.getByTitle("Node health")).toBeVisible();
    await expect(page.getByTitle("Command palette (⌘K)")).toBeVisible();

    await page.waitForTimeout(300);
    expect(errors, errors.join("\n")).toEqual([]);
  });

  test("command palette opens and navigates to another view", async ({ page }) => {
    await mockApi(page);
    await gotoApp(page, "/marketplace");

    await page.getByTitle("Command palette (⌘K)").click();
    const dialog = page.getByRole("dialog", { name: "Command palette" });
    await expect(dialog).toBeVisible();

    await dialog.getByLabel("Command search").fill("metrics");
    await dialog
      .getByRole("button", { name: /Metrics/i })
      .first()
      .click();

    await expect(page).toHaveURL(/\/metrics$/);
    await expect(page.getByRole("heading", { name: "Metrics & Health Monitor" })).toBeVisible();
    await expect(dialog).toHaveCount(0);
  });

  test("sidebar navigation switches views without full page reload", async ({ page }) => {
    await mockApi(page);
    await gotoApp(page, "/marketplace");
    await page.evaluate(() => {
      (window as unknown as { __shellMarker?: number }).__shellMarker = 1;
    });

    const nav = page.getByRole("navigation", { name: "Primary navigation" });
    await nav.getByText("Wallet · Split-Sats", { exact: true }).click();
    await expect(page).toHaveURL(/\/wallet$/);
    await expect(page.getByRole("heading", { name: "Wallet · Escrow · Split-Sats" })).toBeVisible();

    const marker = await page.evaluate(
      () => (window as unknown as { __shellMarker?: number }).__shellMarker,
    );
    expect(marker).toBe(1);
  });
});
