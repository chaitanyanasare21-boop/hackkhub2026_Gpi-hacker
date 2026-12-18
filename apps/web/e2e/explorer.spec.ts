import { test, expect, type Page } from "@playwright/test";
import { readFile } from "node:fs/promises";

/**
 * End-to-end flows (T6.9): search → select → predicted vs observed → metrics/baselines →
 * active-learning round → exports. Requires the API on :8000 (or VITE_API_PROXY_TARGET)
 * with fixture artifacts built (`uv run python -m virtualcell_ml.cli pipeline --seed 13`).
 */

async function waitForApp(page: Page) {
  await page.goto("/");
  await expect(page.getByTestId("app-shell")).toBeVisible({ timeout: 30_000 });
  await expect(page.getByTestId("topbar")).toBeVisible();
  await page.getByTestId("perturbation-item").first().waitFor({ state: "visible", timeout: 30_000 });
}

async function selectHeldOutPerturbation(page: Page): Promise<string> {
  await page.getByTestId("heldout-filter").check();
  const first = page.getByTestId("perturbation-item").first();
  await first.waitFor({ state: "visible", timeout: 20_000 });
  const symbol = (await first.getAttribute("data-symbol")) ?? "";
  await first.click();
  await expect(page.getByTestId("deg-table")).toBeVisible({ timeout: 30_000 });
  return symbol;
}

test.describe("VirtualCell3D explorer", () => {
  test("shell, provenance, search → gene selection, perturbation → predicted vs observed, modes", async ({
    page,
  }) => {
    await waitForApp(page);

    // Provenance for every displayed number.
    await expect(page.getByTestId("provenance-dataset")).toContainText("@");
    await expect(page.getByTestId("provenance-checkpoint")).not.toBeEmpty();
    await expect(page.getByTestId("provenance-seed")).toContainText("13");
    await expect(page.getByTestId("provenance-calibration")).not.toBeEmpty();
    await expect(page.getByTestId("provenance-commit")).not.toBeEmpty();
    await expect(page.getByTestId("topbar")).toContainText("PREDICTED");

    // Persistent schematic disclaimer + gene-position semantics.
    const disclaimer = page.getByTestId("schematic-disclaimer");
    await expect(disclaimer).toContainText("Schematic cell");
    await expect(disclaimer).toContainText("network similarity");
    await expect(disclaimer).toContainText("not subcellular localization");

    // Idle viewport hints to select a perturbation.
    await expect(page.getByTestId("no-perturbation-hint")).toBeVisible();

    // Autocomplete search → select gene → left panel card shows PREDICTED/OBSERVED/baselines.
    const search = page.getByTestId("gene-search");
    await search.click();
    await search.fill("GENE00");
    await expect(page.getByTestId("gene-option-GENE000")).toBeVisible();
    await page.getByTestId("gene-option-GENE000").click();
    await expect(page.getByTestId("selected-gene-symbol")).toHaveText("GENE000");
    const geneCard = page.getByTestId("selected-gene-card");
    await expect(geneCard).toContainText("PREDICTED");
    await expect(geneCard).toContainText("OBSERVED");
    await expect(geneCard).toContainText("Baseline mean");
    await expect(geneCard).toContainText("Baseline ridge");
    await expect(geneCard).toContainText("Baseline kNN");
    await page.getByTestId("gene-search-clear").click();

    // Select a held-out perturbation from the filtered list.
    await page.getByTestId("heldout-filter").check();
    const firstHeldOut = page.getByTestId("perturbation-item").first();
    await firstHeldOut.waitFor({ state: "visible" });
    const targetSymbol = (await firstHeldOut.getAttribute("data-symbol")) ?? "";
    await firstHeldOut.click();

    // Target card: PREDICTED target delta with 90% half-width beside OBSERVED; budget summary.
    await expect(page.getByTestId("target-symbol")).toHaveText(targetSymbol);
    await expect(page.getByTestId("target-predicted")).toContainText("±");
    await expect(page.getByTestId("target-predicted")).toContainText("(90%)");
    await expect(page.getByTestId("target-observed")).not.toContainText("unavailable");
    await expect(page.getByTestId("baseline-note")).not.toBeEmpty();
    await expect(page.getByTestId("target-budget")).toBeVisible();

    // Right panel: scatter + top-DEG table with PREDICTED / OBSERVED / baseline columns.
    await expect(page.getByTestId("scatter-panel")).toBeVisible({ timeout: 30_000 });
    await expect(page.getByTestId("deg-table")).toBeVisible({ timeout: 30_000 });
    const degPanel = page.getByTestId("deg-panel");
    await expect(degPanel).toContainText("PRED");
    await expect(degPanel).toContainText("OBS");
    await expect(degPanel).toContainText("base mean");
    await expect(degPanel).toContainText("ridge");
    await expect(degPanel).toContainText("kNN");

    // Clicking a DEG row selects that gene (left card updates).
    const firstRow = page.locator('[data-testid^="deg-row-"]').first();
    const rowTestId = (await firstRow.getAttribute("data-testid")) ?? "";
    const rowSymbol = rowTestId.replace("deg-row-", "");
    expect(rowSymbol.length).toBeGreaterThan(0);
    await firstRow.click();
    await expect(page.getByTestId("selected-gene-symbol")).toHaveText(rowSymbol);

    // Mode switch without reload; legend reflects source.
    await page.getByTestId("mode-observed").click();
    await expect(page.getByTestId("legend")).toContainText("OBSERVED standardized");
    await page.getByTestId("mode-uncertainty").click();
    await expect(page.getByTestId("legend")).toContainText("PREDICTED uncertainty");
    await page.getByTestId("mode-difference").click();
    await expect(page.getByTestId("legend")).toContainText("Residual");
    await page.getByTestId("mode-predicted").click();
    await expect(page.getByTestId("legend")).toContainText("PREDICTED standardized");
  });

  test("training-split perturbation hides OBSERVED (no fabricated observed data)", async ({ page }) => {
    await waitForApp(page);
    const trainRow = page
      .locator('[data-testid="perturbation-item"]')
      .filter({ hasText: "train" })
      .first();
    await expect(trainRow).toBeVisible();
    await trainRow.click();

    await expect(page.getByTestId("target-card")).toContainText("OBSERVED unavailable");
    await expect(page.getByTestId("target-observed")).toContainText("unavailable");
    await expect(page.getByTestId("scatter-unavailable")).toBeVisible({ timeout: 30_000 });
    await expect(page.getByTestId("mode-observed")).toBeDisabled();
    await expect(page.getByTestId("mode-difference")).toBeDisabled();
    await expect(page.getByTestId("mode-predicted")).toBeEnabled();
  });

  test("baseline verdict is explicit, metrics carry CIs and quartiles, retrieval annotates chance", async ({
    page,
  }) => {
    await waitForApp(page);

    // Verdict banner must be present: either "beats baselines" or an explicit failure banner.
    const verdict = page.locator(
      '[data-testid="baseline-pass-banner"], [data-testid="baseline-failure-banner"]',
    );
    await expect(verdict.first()).toBeVisible({ timeout: 30_000 });
    if ((await page.getByTestId("baseline-pass-banner").count()) === 0) {
      const failure = page.getByTestId("baseline-failure-banner");
      await expect(failure).toBeVisible();
      await expect(failure).toContainText("Baseline failure");
      await expect(failure).toContainText("beat_mean");
      await expect(failure).toContainText("beat_ridge");
    }

    // Metrics tab: headline beside every mandatory baseline, CIs, calibration, quartiles.
    await page.getByTestId("tab-metrics").click();
    await expect(page.getByTestId("metrics-table")).toBeVisible();
    await expect(page.getByTestId("metrics-row-ensemble-v1")).toBeVisible();
    await expect(page.getByTestId("metrics-row-baseline_mean")).toBeVisible();
    await expect(page.getByTestId("metrics-row-baseline_ridge")).toBeVisible();
    await expect(page.getByTestId("metrics-row-baseline_knn")).toBeVisible();
    await expect(page.getByTestId("metrics-row-ensemble-v1")).toContainText("[");
    await expect(page.getByTestId("metrics-panel")).toContainText("Chance retrieval");
    await expect(page.getByTestId("metrics-panel")).toContainText("conformal");
    await expect(page.getByTestId("quartile-table")).toBeVisible();
    for (const q of ["Q1", "Q2", "Q3", "Q4"]) {
      await expect(page.getByTestId(`quartile-row-${q}-ensemble-v1`)).toBeVisible();
      await expect(page.getByTestId(`quartile-row-${q}-baseline_mean`)).toBeVisible();
    }

    // Retrieval tab: chance annotation + recall beside baselines.
    await page.getByTestId("tab-retrieval").click();
    await expect(page.getByTestId("retrieval-panel")).toBeVisible();
    await expect(page.getByTestId("chance-recall-1")).toContainText("%");
    await expect(page.getByTestId("retrieval-chance")).toContainText("Chance annotation");
    await expect(page.getByTestId("retrieval-table")).toContainText("Recall@1");
    await expect(page.getByTestId("retrieval-table")).toContainText("Baseline");
  });

  test("active learning: simulation chart, create run, propose rounds, upload observations, budget ledger", async ({
    page,
  }) => {
    await waitForApp(page);

    // Simulation artifact: hit-recovery chart + policy table + paired comparison vs random.
    const simSection = page.getByTestId("al-simulation-section");
    if ((await simSection.count()) > 0) {
      await expect(page.getByTestId("al-simulation-chart")).toBeVisible();
      await expect(page.getByTestId("al-policy-table")).toContainText("random");
      await expect(page.getByTestId("al-comparison-default_hybrid-auc_hit_recovery")).toBeVisible();
      await expect(page.getByTestId("al-simulation-note")).toContainText("Simulation only");
    } else {
      test.info().annotations.push({ type: "note", description: "AL simulation artifact not present; skipped chart assertions" });
    }

    // Create a run under a fixed budget of 4 (batch 2).
    await page.getByTestId("al-new-run-toggle").click();
    await expect(page.getByTestId("al-create-run")).toBeVisible();
    await page.getByTestId("al-create-name").fill("e2e-run");
    await page.getByTestId("al-create-budget").fill("4");
    await page.getByTestId("al-create-batch").fill("2");
    await page.getByTestId("al-create-seed").fill("13");
    await page.getByTestId("al-create-submit").click();

    await expect(page.getByTestId("al-run-summary")).toContainText("0/4 spent", { timeout: 20_000 });
    await expect(page.getByTestId("al-propose-round")).toBeEnabled();

    // Round 0: propose, fill OBSERVED effect norms, submit.
    await page.getByTestId("al-propose-round").click();
    const round0 = page.getByTestId("al-round-0");
    await expect(round0).toBeVisible({ timeout: 20_000 });
    await expect(round0).toContainText("awaiting observations");
    const inputs0 = round0.locator('input[data-testid^="al-observation-"]');
    await expect(inputs0).toHaveCount(2);
    await inputs0.nth(0).fill("0.42");
    await inputs0.nth(1).fill("0.31");
    await page.getByTestId("al-submit-observations-0").click();
    await expect(page.getByTestId("al-observations-error")).toHaveCount(0);
    await expect(round0).toContainText("observed");
    await expect(round0).not.toContainText("awaiting observations");
    await expect(page.getByTestId("al-run-summary")).toContainText("2/4 spent");

    // Round 1: exhausts the budget, completing the run.
    await page.getByTestId("al-propose-round").click();
    const round1 = page.getByTestId("al-round-1");
    await expect(round1).toBeVisible({ timeout: 20_000 });
    const inputs1 = round1.locator('input[data-testid^="al-observation-"]');
    await expect(inputs1).toHaveCount(2);
    await inputs1.nth(0).fill("0.15");
    await inputs1.nth(1).fill("0.08");
    await page.getByTestId("al-submit-observations-1").click();
    await expect(page.getByTestId("al-run-summary")).toContainText("completed", { timeout: 20_000 });
    await expect(page.getByTestId("al-run-summary")).toContainText("4/4 spent");
    await expect(page.getByTestId("al-propose-round")).toBeDisabled();

    // Left panel budget summary mirrors the active run.
    await expect(page.getByTestId("target-budget")).toContainText("spent 4 / 4");
  });

  test("exports: PNG viewport, CSV predictions, PDF report (downloads carry provenance)", async ({
    page,
  }) => {
    await waitForApp(page);
    await selectHeldOutPerturbation(page);
    await expect(page.getByTestId("export-csv")).toBeEnabled();

    const csvDownloadPromise = page.waitForEvent("download");
    await page.getByTestId("export-csv").click();
    const csvDownload = await csvDownloadPromise;
    expect(csvDownload.suggestedFilename()).toMatch(
      /^virtualcell3d_PERT_GENE\d+_(val|calib|test)_predictions\.csv$/,
    );
    const csvPath = await csvDownload.path();
    expect(csvPath).toBeTruthy();
    const csvText = await readFile(csvPath as string, "utf8");
    const headerLine = csvText.split("\n")[0] ?? "";
    expect(headerLine).toContain("predicted_mean");
    expect(headerLine).toContain("predicted_sd_calibrated");
    expect(headerLine).toContain("observed_delta");
    expect(headerLine).toContain("baseline_mean");
    expect(headerLine).toContain("baseline_ridge");
    expect(headerLine).toContain("model_checkpoint_hash");
    expect(headerLine).toContain("code_commit");
    expect(csvText.trim().split("\n").length).toBeGreaterThan(20);

    const pdfDownloadPromise = page.waitForEvent("download");
    await page.getByTestId("export-pdf").click();
    const pdfDownload = await pdfDownloadPromise;
    expect(pdfDownload.suggestedFilename()).toMatch(
      /^virtualcell3d_PERT_GENE\d+_(val|calib|test)_report\.pdf$/,
    );
    const pdfPath = await pdfDownload.path();
    expect(pdfPath).toBeTruthy();
    const pdf = await readFile(pdfPath as string);
    expect(pdf.subarray(0, 5).toString("latin1")).toBe("%PDF-");
    expect(pdf.length).toBeGreaterThan(1000);

    const pngDownloadPromise = page.waitForEvent("download");
    await page.getByTestId("export-png").click();
    const pngDownload = await pngDownloadPromise;
    expect(pngDownload.suggestedFilename()).toMatch(
      /^virtualcell3d_PERT_GENE\d+_(predicted|observed|difference|uncertainty)\.png$/,
    );
  });
});
