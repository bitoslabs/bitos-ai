import { expect, test } from "@playwright/test";
import { LIVE, gotoApp, mockApi, trackErrors } from "./helpers";

test.describe("Wallet, escrow & split-sats ledger", () => {
  test.skip(LIVE, "asserts the mocked empty ledger");

  test("shows genuinely empty ledger states when the API returns no rows", async ({
    page,
  }) => {
    await mockApi(page); // /v1/payments/ledger returns empty rows
    const errors = trackErrors(page);
    await gotoApp(page, "/wallet");

    await expect(page.getByRole("heading", { name: "Wallet · Escrow · Split-Sats" })).toBeVisible();
    await expect(page.getByRole("heading", { name: "Demo data" })).toHaveCount(0);
    await expect(page.getByText("demo-job-swarm-01", { exact: true })).toHaveCount(0);

    await expect(page.getByRole("heading", { name: "Active escrow locks" })).toBeVisible();
    await expect(page.getByText("No escrow locks")).toBeVisible();
    await expect(page.getByRole("heading", { name: "Completed settlements" })).toBeVisible();
    await expect(page.getByText("No settled payouts yet")).toBeVisible();

    // Export stays available but reports the empty ledger instead of exporting demo rows.
    const exportJson = page.getByRole("button", { name: "Export JSON" });
    await expect(exportJson).toBeVisible();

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
