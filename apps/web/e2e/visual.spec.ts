import { test, expect, type Locator, type Page } from "@playwright/test";
import { existsSync, mkdirSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

/**
 * Visual regression placeholder goldens (T6.9).
 *
 * Goldens live in e2e/goldens/<name>.png (see playwright.config.ts snapshotDir +
 * snapshotPathTemplate). No golden images are committed in this environment (no browser
 * runtime available); record the placeholders on first run with:
 *
 *   VCELL_VISUAL_BASELINE=1 pnpm --filter web test:visual
 *
 * Without a baseline the checks skip with an explicit message rather than failing or
 * silently passing. WebGL regions (viewport, scatter) are GPU/driver dependent, so the
 * tolerances there are intentionally generous; the DOM panels are compared tightly.
 */

const here = path.dirname(fileURLToPath(import.meta.url));
const goldensDir = path.join(here, "goldens");
const updateBaselines = process.env.VCELL_VISUAL_BASELINE === "1";

async function visualCheck(target: Locator | Page, name: string, maxDiffPixelRatio: number) {
  const file = path.join(goldensDir, `${name}.png`);
  if (updateBaselines) {
    mkdirSync(goldensDir, { recursive: true });
    await target.screenshot({ path: file, animations: "disabled", caret: "hide" });
    return;
  }
  if (!existsSync(file)) {
    test.skip(
      true,
      `Visual golden e2e/goldens/${name}.png is not recorded yet. Run: VCELL_VISUAL_BASELINE=1 pnpm --filter web test:visual (requires Playwright browsers).`,
    );
    return;
  }
  await expect(target).toHaveScreenshot(`${name}.png`, {
    maxDiffPixelRatio,
    animations: "disabled",
    caret: "hide",
  });
}

async function ready(page: Page) {
  await page.goto("/");
  await expect(page.getByTestId("app-shell")).toBeVisible({ timeout: 30_000 });
  await page.getByTestId("perturbation-item").first().waitFor({ state: "visible", timeout: 30_000 });
}

async function selectHeldOut(page: Page) {
  await page.getByTestId("heldout-filter").check();
  const first = page.getByTestId("perturbation-item").first();
  await first.waitFor({ state: "visible", timeout: 20_000 });
  await first.click();
  await expect(page.getByTestId("deg-table")).toBeVisible({ timeout: 30_000 });
  // Let the PREDICTED propagation wave settle before capturing the viewport.
  await page.waitForTimeout(2800);
}

test.describe("VirtualCell3D visual regression (placeholder goldens)", () => {
  test("3D viewport with selected held-out perturbation (WebGL — generous tolerance)", async ({
    page,
  }) => {
    await ready(page);
    await selectHeldOut(page);
    await visualCheck(page.getByTestId("viewport"), "viewport-predicted", 0.06);
  });

  test("left panel: perturbation browser, target card and budget", async ({ page }) => {
    await ready(page);
    await selectHeldOut(page);
    await visualCheck(page.getByTestId("left-panel"), "left-panel-heldout", 0.02);
  });

  test("right panel: top-DEG table with predicted/observed/baselines", async ({ page }) => {
    await ready(page);
    await selectHeldOut(page);
    await visualCheck(page.getByTestId("deg-panel"), "right-panel-deg", 0.02);
  });

  test("right panel: metrics tab (headline vs baselines, quartiles)", async ({ page }) => {
    await ready(page);
    await page.getByTestId("tab-metrics").click();
    await expect(page.getByTestId("metrics-table")).toBeVisible();
    await visualCheck(page.getByTestId("metrics-panel"), "right-panel-metrics", 0.02);
  });

  test("bottom timeline: AL simulation chart and policy comparison", async ({ page }) => {
    await ready(page);
    const sim = page.getByTestId("al-simulation-section");
    if ((await sim.count()) === 0) {
      test.skip(true, "AL simulation artifact not available in this environment.");
      return;
    }
    await expect(page.getByTestId("al-simulation-chart")).toBeVisible();
    await visualCheck(sim, "bottom-timeline-simulation", 0.03);
  });
});
