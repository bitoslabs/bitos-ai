import { expect, test } from "@playwright/test";
import { LIVE, gotoApp, mockApi, trackErrors } from "./helpers";

test.describe("Wallet, escrow & split-sats ledger", () => {
  test.skip(LIVE, "asserts deterministic demo ledger data");

  test("shows demo escrow locks, split-sats settlement verification and export buttons", async ({
    page,
  }) => {
    await mockApi(page); // /v1/payments/ledger returns empty => demo ledger fallback
    const errors = trackErrors(page);
    await gotoApp(page, "/wallet");

    await expect(page.getByRole("heading", { name: "Wallet · Escrow · Split-Sats" })).toBeVisible();
    await expect(page.getByText("Demo data").first()).toBeVisible();

    // Active escrow lock + completed settlements from the demo ledger.
    await expect(page.getByText("demo-job-swarm-01", { exact: true }).first()).toBeVisible();
    await expect(page.getByRole("heading", { name: "Active escrow locks" })).toBeVisible();
    await expect(page.getByRole("heading", { name: "Completed settlements" })).toBeVisible();
    await expect(page.getByText("demo-swarm-settled-00", { exact: true }).first()).toBeVisible();
    await expect(page.getByText("demo-job-paid-03", { exact: true }).first()).toBeVisible();

    // Exact split-sats verification indicator and split count are rendered.
    await expect(page.locator('[aria-label="Split sum verified"]').first()).toBeVisible();
    await expect(page.getByText("4 splits").first()).toBeVisible();

    // Redacted ledger export buttons.
    const exportJson = page.getByRole("button", { name: "Export JSON" });
    const exportCsv = page.getByRole("button", { name: "Export CSV" });
    await expect(exportJson).toBeVisible();
    await expect(exportJson).toBeEnabled();
    await expect(exportCsv).toBeVisible();
    await expect(exportCsv).toBeEnabled();

    // CSV export triggers a download with a ledger filename.
    const [download] = await Promise.all([page.waitForEvent("download"), exportCsv.click()]);
    expect(download.suggestedFilename()).toMatch(/^bitos-ledger-.*\.csv$/);

    // No wallet secrets are persisted in localStorage.
    const local = await page.evaluate(() => JSON.stringify(localStorage));
    expect(local).not.toContain("nostr+walletconnect");
    expect(local).not.toContain("nsec");
    expect(errors, errors.join("\n")).toEqual([]);
  });

  test("connects the demo wallet and shows simulated balance", async ({ page }) => {
    await mockApi(page);
    await gotoApp(page, "/wallet");
    await expect(page.getByText("Demo wallet").first()).toBeVisible();

    await page.getByRole("button", { name: /Attach demo wallet/i }).click();
    await expect(page.getByText("Demo wallet (mock)")).toBeVisible();
    await expect(page.getByText("Mock wallet:").first()).toBeVisible();
    await expect(page.getByRole("button", { name: /Disconnect wallet/i })).toBeVisible();
  });
});
