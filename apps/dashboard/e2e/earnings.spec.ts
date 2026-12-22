import { expect, test } from "@playwright/test";
import { TEST_NPUB, gotoApp, mockApi, trackErrors } from "./helpers";

const TEST_HEX = "79be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798";
const OTHER_HEX = "c".repeat(64);

test.describe("Provider earnings & reputation ledger", () => {
  test("scopes payouts, pending escrow and zap tips to the watched npub", async ({ page }) => {
    await mockApi(page);
    const now = Date.now();
    await page.route("**/v1/payments/ledger", async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        headers: { "access-control-allow-origin": "*", "cache-control": "no-store" },
        body: JSON.stringify({
          escrow_entries: [
            {
              job_id: "job-escrow-1",
              requester_id: "r".repeat(64),
              worker_id: TEST_NPUB,
              rail: "Lightning",
              locked_msats: 50_000,
              settled_msats: 0,
              state: "Held",
              created_at_ms: now - 60_000,
              updated_at_ms: now - 60_000,
              settlement_ref: null,
            },
          ],
          split_settlements: [
            {
              job_id: "job-split-1",
              rail: "Lightning",
              locked_msats: 90_000,
              distributed_msats: 90_000,
              refunded_msats: 0,
              zap_tips_msats: 2_000,
              shares: [
                {
                  worker_id: TEST_NPUB,
                  weight: 1,
                  free_contribution: false,
                  payout_msats: 30_000,
                  zap_tip_msats: 2_000,
                },
                {
                  worker_id: OTHER_HEX,
                  weight: 1,
                  free_contribution: false,
                  payout_msats: 60_000,
                  zap_tip_msats: 0,
                },
              ],
              remainder_policy: "exact",
              settlement_ref: "settle-ref-1",
              created_at_ms: now - 120_000,
            },
          ],
          settlements: [],
        }),
      });
    });

    const errors = trackErrors(page);
    await gotoApp(page, "/marketplace");

    await page.getByTitle("Identity & authentication").click();
    const dialog = page.getByRole("dialog", { name: "Identity & Authentication" });
    await dialog.getByRole("tab", { name: "Watch", exact: true }).click();
    await dialog.getByPlaceholder("npub1…").fill(TEST_NPUB);
    await dialog.getByRole("button", { name: /Start watching/i }).click();
    await expect(dialog).toHaveCount(0);

    const nav = page.getByRole("navigation", { name: "Primary navigation" });
    await nav.getByText("Earnings & Reputation", { exact: true }).click();
    await expect(page).toHaveURL(/\/earnings$/);
    await expect(page.getByRole("heading", { name: "Earnings & Reputation Ledger" })).toBeVisible();

    const main = page.locator("main");
    await expect(main).toContainText("Earned today");
    await expect(main).toContainText("Earned · 7 days");
    await expect(main).toContainText("Earned all-time");
    await expect(main).toContainText("Pending escrow");
    await expect(main).toContainText("Zap tips received");
    // 30,000 msats split share → 30 sats today / 7d / all-time; 50,000 msats held escrow → 50 sats.
    await expect(main.getByText("30 sats").first()).toBeVisible();
    await expect(main.getByText("50 sats").first()).toBeVisible();
    await expect(main).toContainText("job-split-1");
    await expect(main).toContainText("Split share");
    await expect(main).toContainText("+2 sats zap");
    await expect(main).toContainText("job-escrow-1");
    await expect(main).toContainText("Pending escrow locks");
    await expect(main).toContainText("No NIP-32 reputation labels");
    await expect(main).toContainText("No labels for this identity yet");

    // The unrelated 60,000 msats share must never appear as the provider's payout.
    await expect(main).not.toContainText("60 sats");

    // Identity/profile lookups may probe external relays; ignore their transport-level console noise.
    const appErrors = errors.filter((entry) => !/WebSocket connection to 'wss?:\/\//i.test(entry));
    expect(appErrors, appErrors.join("\n")).toEqual([]);
  });

  test("prompts disconnected visitors to scope earnings with an identity", async ({ page }) => {
    await mockApi(page);
    await gotoApp(page, "/earnings");

    await expect(page.getByRole("heading", { name: "Earnings & Reputation Ledger" })).toBeVisible();
    const main = page.locator("main");
    await expect(main).toContainText("Connect an identity to scope earnings");
    await expect(main).toContainText("No NIP-32 labels observed yet");
    await expect(main.getByRole("button", { name: "Open Identity & Security" })).toBeVisible();

    await main.getByRole("button", { name: "Open Identity & Security" }).click();
    await expect(page).toHaveURL(/\/settings\/identity$/);
  });
});
