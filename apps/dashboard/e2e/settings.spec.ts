import { expect, test } from "@playwright/test";
import { mockApi, primeBrowserState, trackErrors } from "./helpers";

test.describe("Settings layout & appearance", () => {
  test("settings menu lives in the main sidebar and appearance controls apply to the document", async ({
    page,
  }) => {
    await mockApi(page);
    await primeBrowserState(page);
    const errors = trackErrors(page);

    // Start collapsed; settings must force the sidebar expanded so its menu is legible.
    await page.addInitScript(() => {
      try {
        const raw = localStorage.getItem("bitos.ui");
        const parsed = raw ? JSON.parse(raw) : {};
        localStorage.setItem("bitos.ui", JSON.stringify({ ...parsed, sidebarCollapsed: true }));
      } catch {
        // ignore
      }
    });

    await page.goto("/settings/appearance");
    await expect(page.getByRole("heading", { name: "Appearance" }).first()).toBeVisible();

    const settingsNav = page.getByRole("navigation", { name: "Settings navigation" });
    await expect(settingsNav).toBeVisible();
    await expect(page.getByRole("button", { name: /Back to app/ })).toBeVisible();
    for (const label of ["Appearance", "Diagnostics", "Endpoints", "Identity & Security"]) {
      await expect(settingsNav.getByRole("button", { name: label })).toBeVisible();
    }
    // Main app navigation is replaced by the settings menu.
    await expect(page.getByRole("navigation", { name: "Primary navigation" })).toHaveCount(0);

    // Appearance: color mode preview cards.
    await page.getByRole("button", { name: "Light" }).click();
    await expect
      .poll(() => page.evaluate(() => document.documentElement.dataset.theme))
      .toBe("light");
    await page.getByRole("button", { name: "Dark" }).click();
    await expect
      .poll(() => page.evaluate(() => document.documentElement.dataset.theme))
      .toBe("dark");

    // Accent swatches, width, density, radius, motion.
    await page.getByRole("button", { name: "Cyan" }).click();
    await expect
      .poll(() => page.evaluate(() => document.documentElement.dataset.accent))
      .toBe("cyan");
    await page.getByRole("button", { name: "Wide", exact: true }).click();
    await expect
      .poll(() => page.evaluate(() => document.documentElement.dataset.width))
      .toBe("wide");
    await page.getByRole("button", { name: "Compact", exact: true }).click();
    await expect
      .poll(() => page.evaluate(() => document.documentElement.dataset.density))
      .toBe("compact");
    await page.getByRole("button", { name: "Sharp", exact: true }).click();
    await expect
      .poll(() => page.evaluate(() => document.documentElement.dataset.radius))
      .toBe("sharp");
    await page.getByRole("button", { name: "Reduced", exact: true }).click();
    await expect
      .poll(() => page.evaluate(() => document.documentElement.dataset.motion))
      .toBe("reduced");

    // Reset restores defaults.
    await page.getByRole("button", { name: "Reset defaults" }).click();
    const dataset = await page.evaluate(() => ({ ...document.documentElement.dataset }));
    expect(dataset).toMatchObject({
      theme: "dark",
      accent: "violet",
      width: "standard",
      density: "comfortable",
      radius: "balanced",
      motion: "full",
    });

    // Sidebar settings menu navigates between sections.
    await settingsNav.getByRole("button", { name: "Identity & Security" }).click();
    await expect(page).toHaveURL(/\/settings\/identity$/);
    await expect(page.getByRole("heading", { name: "Identity & Security" }).first()).toBeVisible();

    await settingsNav.getByRole("button", { name: "Endpoints" }).click();
    await expect(page).toHaveURL(/\/settings\/endpoints$/);
    await expect(page.getByRole("heading", { name: "Endpoints" }).first()).toBeVisible();
    await expect(page.getByText("Saved endpoints")).toBeVisible();

    await settingsNav.getByRole("button", { name: "Diagnostics" }).click();
    await expect(page).toHaveURL(/\/settings\/diagnostics$/);
    await expect(page.getByRole("heading", { name: "Diagnostics" }).first()).toBeVisible();
    await expect(page.getByRole("heading", { name: "Redacted diagnostics" })).toBeVisible();

    expect(errors, errors.join("\n")).toEqual([]);
  });
});
