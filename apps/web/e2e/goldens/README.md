# Visual regression goldens

This directory holds the placeholder golden screenshots compared by
`e2e/visual.spec.ts` (wired via `snapshotDir: "./e2e/goldens"` and
`snapshotPathTemplate: "{snapshotDir}/{arg}{ext}"` in `playwright.config.ts`).

## Status in this repository snapshot

No PNG goldens are committed yet: the authoring environment had no Node/Playwright
browser runtime, so the images could not be rendered. The spec is written so that a
missing golden **skips with an explicit message** (it never silently passes and never
fabricates a baseline).

## Recording placeholders

With the API running on `:8000` (fixture artifacts built by
`uv run python -m virtualcell_ml.cli pipeline --seed 13`), a built web bundle
(`pnpm --filter web build`) and Playwright browsers installed
(`pnpm --filter web exec playwright install chromium`):

```bash
pnpm --filter web test:visual
```

This sets `VCELL_VISUAL_BASELINE=1`, which writes one PNG per scenario:

| Golden | Region | Tolerance (`maxDiffPixelRatio`) | Notes |
| --- | --- | --- | --- |
| `viewport-predicted.png` | `[data-testid="viewport"]` | 0.06 | WebGL (three.js shaders, animated propagation). GPU/driver dependent — advisory placeholder; the screenshot is taken ~2.8 s after selecting the perturbation so the propagation wave has settled. |
| `left-panel-heldout.png` | `[data-testid="left-panel"]` | 0.02 | Perturbation list, target card (PREDICTED ± 90% + OBSERVED), wet-lab budget block. |
| `right-panel-deg.png` | `[data-testid="deg-panel"]` | 0.02 | Top-DEG table with PRED / SD cal. / OBS / base mean / ridge / kNN columns. |
| `right-panel-metrics.png` | `[data-testid="metrics-panel"]` | 0.02 | Headline vs baselines table with 95% CIs, calibration artifact, quartile table. |
| `bottom-timeline-simulation.png` | `[data-testid="al-simulation-section"]` | 0.03 | Vega-Lite hit-recovery curve with CI bands (canvas renderer) + note. |

## Re-recording after intentional UI changes

Delete the affected PNG(s) and re-run `pnpm --filter web test:visual`. Review the diff
of the regenerated images in the commit: the golden must show the new expected UI
(PREDICTED / OBSERVED / BASELINE labels intact, baseline-failure banner rendered when
`beats_baselines` is `false`).

## CI

The CI workflow (`.github/workflows/ci.yml`) runs `pnpm --filter web test:e2e` on a
fresh workspace without goldens, so the visual tests skip until goldens are recorded for
that environment. Visual tests are best recorded on the same OS/browser/font stack used
for comparison (the workflow runs on `ubuntu-latest` with Chromium).
