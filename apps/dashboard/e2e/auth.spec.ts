import { expect, test } from "@playwright/test";
import { TEST_NPUB, gotoApp, mockApi, trackErrors } from "./helpers";

test.describe("Identity & watch mode", () => {
  test("connects in read-only watch mode with an npub", async ({ page }) => {
    await mockApi(page);
    const errors = trackErrors(page);
    await gotoApp(page, "/marketplace");

    await page.getByTitle("Identity & authentication").click();
    const dialog = page.getByRole("dialog", { name: "Identity & Authentication" });
    await expect(dialog).toBeVisible();

    await dialog.getByRole("tab", { name: "Watch npub" }).click();
    await dialog.getByPlaceholder("npub1…").fill(TEST_NPUB);
    await dialog.getByRole("button", { name: /Start watching/i }).click();

    await expect(dialog).toHaveCount(0);
    const identity = page.getByTitle("Identity & authentication");
    await expect(identity).toContainText(/Watch ·/i);
    await expect(identity).toContainText("public");

    const local = await page.evaluate(() => JSON.stringify(localStorage));
    expect(local).not.toContain("nsec");
    expect(local).not.toContain("nostr+walletconnect");
    expect(errors, errors.join("\n")).toEqual([]);
  });

  test("rejects raw nsec input and stays disconnected", async ({ page }) => {
    await mockApi(page);
    await gotoApp(page, "/marketplace");

    await page.getByTitle("Identity & authentication").click();
    const dialog = page.getByRole("dialog", { name: "Identity & Authentication" });
    await dialog.getByRole("tab", { name: "Watch npub" }).click();
    await dialog.getByPlaceholder("npub1…").fill(`nsec1${"q".repeat(58)}`);
    await dialog.getByRole("button", { name: /Start watching/i }).click();

    await expect(page.getByText(/Never paste an nsec/i)).toBeVisible();
    await expect(dialog).toBeVisible();
    await expect(page.getByTitle("Identity & authentication")).toContainText(
      /Watch \/ Disconnected/i,
    );
    const local = await page.evaluate(() => JSON.stringify(localStorage));
    expect(local).not.toContain(`nsec1${"q".repeat(58)}`);
  });

  test("shows the NIP-07 unavailable state when no extension is present", async ({ page }) => {
    await mockApi(page);
    await gotoApp(page, "/marketplace");

    await page.getByTitle("Identity & authentication").click();
    const dialog = page.getByRole("dialog", { name: "Identity & Authentication" });
    await expect(dialog.getByText(/No window\.nostr found/i)).toBeVisible();
    await dialog.getByRole("button", { name: /Detect extension/i }).click();
    await expect(page.getByText(/NIP-07 unavailable/i)).toBeVisible();
  });
});
