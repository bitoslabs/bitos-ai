import { expect, test } from "@playwright/test";
import { LIVE, gotoApp, mockApi } from "./helpers";

test.describe("Metrics & health monitor", () => {
  test.skip(LIVE, "uses mocked /health and /metrics probes");

  test("handles /metrics 404 gracefully and recovers on retry with 200", async ({ page }) => {
    const state = await mockApi(page, { metricsMode: "404-then-200" });
    await gotoApp(page, "/monitor/metrics");

    await expect(page.getByRole("heading", { name: "Metrics & Health Monitor" })).toBeVisible();

    // Health probes succeed even when Prometheus metrics are disabled.
    await expect(page.getByText("Model loaded and serving traffic")).toBeVisible();
    await expect(page.getByText("Prometheus /metrics unavailable")).toBeVisible();
    await expect(page.getByText(/HTTP 404/)).toBeVisible();
    await expect(page.getByText(/enable-metrics/i)).toBeVisible();
    expect(state.metricsCalls).toBeGreaterThanOrEqual(1);

    // Retrying hits /metrics again; the route now returns Prometheus text.
    await page.getByRole("button", { name: /Retry \/metrics/i }).click();
    await expect(page.getByText("Prometheus /metrics unavailable")).toHaveCount(0);
    await expect(page.getByText("bitos_requests_total", { exact: true }).first()).toBeVisible();
    await expect(page.getByText("bitos_active_requests", { exact: true }).first()).toBeVisible();
    expect(state.metricsCalls).toBeGreaterThanOrEqual(2);
    // Loaded models from /v1/node/status snapshot.
    await expect(page.getByText("bitos-seed-nano").first()).toBeVisible();
  });

  test("renders online live and ready probe states", async ({ page }) => {
    await mockApi(page, { metricsMode: "200" });
    await gotoApp(page, "/monitor/metrics");

    await expect(page.getByText("Live probe")).toBeVisible();
    await expect(page.getByText("Online").first()).toBeVisible();
    await expect(page.getByText("Ready").first()).toBeVisible();
    await expect(page.getByText("0.1.0-mock").first()).toBeVisible();
    await expect(page.getByText("bitos_requests_total", { exact: true }).first()).toBeVisible();
  });
});
