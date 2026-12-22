import { expect, test } from "@playwright/test";
import { LIVE, gotoApp, mockApi, trackErrors } from "./helpers";

test.describe("Marketplace explorer", () => {
  test.skip(LIVE, "uses mocked /v1/marketplace/workers data");

  test("filters by search, mode, service and online availability", async ({ page }) => {
    await mockApi(page);
    const errors = trackErrors(page);
    await gotoApp(page, "/marketplace");

    const alpha = page.getByRole("heading", { name: "alpha-llm-worker" });
    const beta = page.getByRole("heading", { name: "beta-free-node" });
    const gamma = page.getByRole("heading", { name: "gamma-paid-node" });

    await expect(alpha).toBeVisible();
    await expect(beta).toBeVisible();
    await expect(gamma).toBeVisible();

    // Free-text search matches name, models, service and hardware.
    const search = page.getByLabel("Search nodes");
    await search.fill("alpha");
    await expect(alpha).toBeVisible();
    await expect(beta).toHaveCount(0);
    await expect(gamma).toHaveCount(0);
    await expect(page.getByText(/Showing\s+1\s+of\s+3\s+nodes/)).toBeVisible();

    await search.fill("");
    await expect(beta).toBeVisible();

    // Mode segmented filter.
    const modeGroup = page.getByRole("group", { name: "Filter by mode" });
    await modeGroup.getByRole("button", { name: "Free", exact: true }).click();
    await expect(beta).toBeVisible();
    await expect(alpha).toHaveCount(0);
    await expect(gamma).toHaveCount(0);

    await modeGroup.getByRole("button", { name: "All modes", exact: true }).click();
    await expect(alpha).toBeVisible();

    // Availability switch hides paused/offline nodes.
    const onlineOnly = page.getByRole("switch", { name: "Online only" });
    await onlineOnly.click();
    await expect(onlineOnly).toHaveAttribute("aria-checked", "true");
    await expect(beta).toHaveCount(0);
    await expect(alpha).toBeVisible();
    await expect(gamma).toBeVisible();

    // Service dropdown.
    await page.getByLabel("Filter by service").selectOption("image-gen");
    await expect(gamma).toBeVisible();
    await expect(alpha).toHaveCount(0);

    // Reset restores the full list.
    await page
      .getByRole("button", { name: /Reset filters/i })
      .first()
      .click();
    await expect(alpha).toBeVisible();
    await expect(beta).toBeVisible();
    await expect(gamma).toBeVisible();

    expect(errors, errors.join("\n")).toEqual([]);
  });

  test("shows the empty state when no node matches", async ({ page }) => {
    await mockApi(page);
    await gotoApp(page, "/marketplace");
    await expect(page.getByRole("heading", { name: "alpha-llm-worker" })).toBeVisible();

    await page.getByLabel("Search nodes").fill("no-such-worker-zzz");
    await expect(page.getByText("No nodes match your filters")).toBeVisible();
  });

  test("opens node detail drawer from a card", async ({ page }) => {
    await mockApi(page);
    await gotoApp(page, "/marketplace");
    await page.getByRole("heading", { name: "alpha-llm-worker" }).click();
    await expect(page.getByRole("dialog")).toBeVisible();
    await expect(page.getByRole("dialog")).toContainText("alpha-llm-worker");
  });
});
