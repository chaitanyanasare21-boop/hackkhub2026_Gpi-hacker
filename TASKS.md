# VirtualCell3D — Task Board

Source spec: `../prompt.md`.
Rules: work top-to-bottom. Do not skip evaluation or baselines to reach visuals.
Any task whose runtime verification needs Python/Node/Docker is marked `[x]` only when the
code + tests are authored; verification commands are recorded in each phase's checkbox notes
and re-run by CI / Docker Compose once a toolchain is available.

Legend: `[ ]` pending · `[~]` in progress · `[x]` done (authored; run verification noted)

Status: all tasks authored. Runtime verification was performed locally (Python 3.11 venv,
Node 20/pnpm 9.12): default fixture pipeline (`--seed 13 --force`) ran end-to-end after the
CPU-determinism fix (checkpoint `sha256:1fafc6db...`; splits 93/16/8/23), backend tests
74/74 pass, web build + Vitest 22/22 pass, API (SQLite) + Vite proxy run and serve the UI,
the `outputs/` audit bundle was built (`cli outputs`, 37/37 correctness checks; overall
expected-outcome PASS on the pre-declared blind seed 2026 / 6 seeds; fresh single-seed
runs reported honestly in `outputs/REPORT.md`), the static results website was generated
into `outputs/site/` (`cli outputs-site`, served at `/outputs-site/` and linked from the
workbench top bar), and the API now serves the complete app on port 8000 (built web
workbench at `/` + results website + `/api/v1/*`, verified over the LAN IP; Vite stopped).
Docker Compose, Kubernetes, Playwright E2E/visual tests and perf benchmark have not been
executed here.

---

## Phase 0 — Monorepo scaffolding

- [x] T0.1 Create monorepo layout: `/apps/web`, `/services/api`, `/services/ml`, `/packages/contracts`, `/data`, `/infra`
- [x] T0.2 Root workspace files: `pnpm-workspace.yaml`, root `package.json`, `pyproject.toml` (uv workspace), `.gitignore`, `.env.example`
- [x] T0.3 `packages/contracts`: OpenAPI 3.1 contract, JSON schemas (provenance, prediction header, ledger), generated-style TS types
- [x] T0.4 `data/`: DVC pointer files + fixture data card (no raw data committed)
- [x] T0.5 `infra/`: Docker Compose (web/api/ml/postgres/redis/minio), Dockerfiles, Kubernetes manifests, GitHub Actions CI (authored; `docker compose -f infra/docker-compose.yml up --build` not yet executed here)

## Phase 1 — M0: Data pipeline, split-by-perturbation evaluation, baselines

- [x] T1.1 Fixture Perturb-seq generator (`services/ml/virtualcell_ml/fixture.py`): synthetic CRISPRi screen saved as `.h5ad`, deterministic given seed
- [x] T1.2 Gene metadata fixture: STRING-like interaction network, GO CC/BP annotations, communities (`network.py`)
- [x] T1.3 Deterministic versioned preprocessing → Parquet: library-size normalize, log1p, HVG + all targets, control mean/SD, pseudo-bulk standardized deltas (`preprocess.py`)
- [x] T1.4 Split by perturbation (train/val/calib/test), stratified by network community, leakage assertions (`splits.py`)
- [x] T1.5 Mandatory baselines on identical splits: (a) mean delta, (b) ridge on network features, (c) kNN transfer over network, (d) GEARS adapter-if-available (`baselines.py`)
- [x] T1.6 Evaluation core (`metrics.py`, `evaluate.py`): Pearson@top100/top500, retrieval rank Recall@1/@5 + chance, direction concordance, target check, effect-size quartiles, interval coverage, bootstrap 95% CIs, paired-bootstrap model-vs-baseline comparisons, `beats_baselines` flag
- [x] T1.7 Precompute 3D force-directed gene layout constrained to cell volume, binary + ETag-heashable (`layout.py`, `layout.bin`/`layout.json`)

## Phase 2 — M1: Model with ensemble and calibration; metrics API

- [x] T2.1 Pair-feature builder for unseen targets (network diffusion, shortest-path bucket, community, GO overlap, expression; no learned per-target embedding) (`features.py`)
- [x] T2.2 Headline model (`model.py`): PyTorch MLP over pair+target features; loss = standardized-delta MSE + InfoNCE contrastive + sign-agreement on top DEGs
- [x] T2.3 Deep ensemble (>=5 members, distinct seeds + bootstrap resamples over perturbations) producing predictive SD
- [x] T2.4 Calibration (`calibrate.py`): empirical 90% coverage, conformal scaling fitted on calibration split only
- [x] T2.5 Training CLI + artifact writer (`train.py`, `pipeline.py`, `cli.py`); checkpoint hash + provenance manifest
- [x] T2.6 `GET /api/v1/eval/metrics?model=` served from backend-computed artifacts; UI-readable `beats_baselines`

## Phase 3 — M2: 3D cell viewer with precomputed predictions; picking; modes

- [x] T3.1 FastAPI app with provenance on every response (`provenance.py`, middleware), Pydantic v2 schemas, role auth stub
- [x] T3.2 Artifact store + binary codec (uint32 header length + JSON header + little-endian Float32 payload) (`store.py`, `codec.py`)
- [x] T3.3 Endpoints: `GET /datasets`, `GET /perturbations`, `GET /perturbations/{id}/prediction` (header + binary vectors incl. baseline vectors + observed if held out), `GET /genes/layout` (binary, ETag/304), `GET /eval/metrics`
- [x] T3.4 Frontend shell: Vite + React 18 + TS, Tailwind + Radix, Zustand, TanStack Query, typed client from contracts
- [x] T3.5 3D scene: Fresnel membrane icosphere (detail 5), nucleus, schematic instanced organelles, gene `InstancedMesh` + GPU-sprite path >20k, persistent schematic disclaimer
- [x] T3.6 Interactions: orbit/zoom/pan/focus, slice plane, GPU ID-buffer picking, modes (Predicted/Observed/Difference/Uncertainty) without reload, autocomplete search
- [x] T3.7 Node encodings + propagation animation (PREDICTED-labeled), target glyph, uncertainty halo, LOD cluster glyphs, Web Worker binary decode/layout

## Phase 4 — M3: Predicted vs observed, retrieval panel, uncertainty halo

- [x] T4.1 Right panel: predicted vs observed scatter (deck.gl), top-DEG table with predicted/observed/baseline columns, retrieval-rank histogram (Vega-Lite)
- [x] T4.2 Top bar provenance (dataset version, checkpoint hash, seed, calibration status, PREDICTED badge), left target card + budget, OBSERVED labels, baseline-beside-every-metric
- [x] T4.3 Baseline-failure banner: UI explicitly states when headline metrics do not beat baselines
- [x] T4.4 Metric display layer: CIs, chance-retrieval annotation, quartile stratification table

## Phase 5 — M4: Active-learning engine, simulation, ledger, round API

- [x] T5.1 Acquisition functions: random, uncertainty, greedy expected effect, expected improvement, BADGE gradient embeddings, k-means++ seeding (`active/policies.py`)
- [x] T5.2 Default hybrid policy: round 0 = 30% random stratified by community; later = 50% exploit (disagreement × expected effect, de-duplicated by cluster) + 50% random in clusters; random share never 0
- [x] T5.3 Append-only budget ledger with invariants (never overspend, never repeat, observation validation) (`active/ledger.py`) + SQLAlchemy immutability guard
- [x] T5.4 Deterministic retrain-between-rounds simulator over >=50 seeds; paired-seed bootstrap CIs; AUC of hit recovery and held-out Recall@1 vs budget; config stored per round (`active/simulate.py`)
- [x] T5.5 API: `POST /al/runs`, `POST /al/runs/{id}/rounds`, `POST /al/runs/{id}/rounds/{r}/observations` (validated against proposed batch), audit log entries
- [x] T5.6 Frontend bottom timeline: rounds, batch picks, hit-recovery curve vs random with CI band

## Phase 6 — M5: Auth, audit, performance hardening, export, full test suite

- [x] T6.1 OIDC JWT auth (JWKS, dev-mode) with RBAC viewer/analyst/admin; dataset ACLs for unpublished screens
- [x] T6.2 Audit log model + write path for every budget decision and observation upload; `GET /api/v1/audit` (admin)
- [x] T6.3 Upload validation: schema, gene-symbol mapping, duplicate detection
- [x] T6.4 WS `/api/v1/jobs/{id}/events` + Celery-compatible job dispatch stub
- [x] T6.5 Performance: instanced typed-array updates, no per-frame React renders, ref-driven uniforms, LOD clusters, automated frame-time benchmark script (p95 <= 16.7 ms at 25k nodes) — script authored; benchmark not yet executed here (no Node runtime)
- [x] T6.6 Exports: PNG viewport, CSV predictions, PDF per-perturbation report with methods footnote
- [x] T6.7 Tests — ML: unit (acquisition, ledger invariants, split leakage), property (layout determinism, codec round-trip), model regression fixture (authored; not executed here)
- [x] T6.8 Tests — API: contract test (OpenAPI vs committed contract), endpoint tests, auth/ACL tests (authored; not executed here)
- [x] T6.9 Tests — web: Playwright E2E (search → select → predicted vs observed → AL round), visual regression placeholder goldens + config (authored; not executed here)

## Phase 7 — Deliverables & docs

- [x] T7.1 `README.md`: setup, data ingest, training, reproduce every displayed metric
- [x] T7.2 `METHODS.md`: evaluation protocol, baselines, calibration, AL simulation
- [x] T7.3 Seed-reproducible AL simulation script (`scripts/reproduce_al_simulation.sh` + `python -m virtualcell_ml.cli al-simulate`)
- [x] T7.4 Docker Compose starts full stack with fixture dataset (entrypoint auto-runs pipeline if artifacts missing) — authored; stack not yet started here (no Docker)
- [x] T7.5 Final consistency pass across contracts/API/web and TASKS.md status update — fixed: (1) `evaluate.py` chance-recall candidate pool now n_heldout (was all perturbations, 1/140); (2) `metrics.py` target-check CI now a Pearson perturbation-bootstrap normal CI (was bootstrapping negative abs errors against a Pearson mean); (3) bootstrap CI bounds in `metrics.bootstrap_ci`, `active/simulate.py` `_bootstrap_over_seeds`/`_paired_auc_ci` widened to always include the point estimate. Static cross-check of e2e testids/text vs components found consistent.

---

## Phase 8 — External evaluation, live oracle, gene activity, audit bundle

- [x] T8.1 cell-eval2 Stage-1 bridge (`cell_eval2_eval.py`): Gamma-Poisson synthetic counts with common random seed `20261218`, PDS / DE overlap / MAE / delta Pearson vs mean, ridge and kNN, paired bootstrap CIs and verdict
- [x] T8.2 Hidden blind oracle (`oracle.py`, `routers/oracle.py`, `LiveOraclePanel` UI): synthetic K562/RPE1 screens, fresh `blind_seed` = new unseen split, 10 rounds × batch 20, adaptive vs Uniform Random vs Ridge-Linear learning curves; live endpoint verified against `outputs/stage2/` (6 seeds) and `outputs/unseen_oracle/` (fresh seeds), invalid input → 422
- [x] T8.3 Uncertainty calibration vs actual OOD error (Spearman/Pearson/p-value/coverage@90 per cell line and round) in `outputs/uncertainty/`
- [x] T8.4 Ablations + rigor evidence: Stage-1 loss variants (`no_residual_prior`, `no_contrastive`, `no_sign`, `only_mse`), Stage-2 policy variants (`sigma2_only`, `alpha_1`, `alpha_10`), production cross-checks, zero-leakage and determinism checks
- [x] T8.5 Gene activity on the cell body for every perturbation (`gene_activity.py`): predicted standardized delta, calibrated SD, CI90, schematic coordinates, responder/hotspot ranks, observed only for held-out; 140 per-perturbation CSVs + combined parquet/CSV; test `services/ml/tests/test_gene_activity_outputs.py`
- [x] T8.6 `outputs/` audit bundle + `cli outputs` (`outputs.py`, `outputs_report.py`): `REPORT.md`, `README.md`, `summary.json`, `correctness_check/` (37 automated checks), stage1/stage2/uncertainty/unseen_oracle/ablations/gene_activity folders
- [x] T8.7 CPU determinism fix (`preprocess.py` float32 quantization + `model.py` single-thread ensemble fit) and artifact regeneration; retrain reproduces stored checkpoint hash; API restarted on new artifacts

---

## Phase 9 — Results website + external exposure

- [x] T9.1 Static results-website generator (`virtualcell_ml/outputs_site.py`, template `virtualcell_ml/site_assets/{index.html,style.css,app.js}`): self-contained dark-theme page (verdict/rubric cards, provenance, caveats, Stage 1 chart + tables vs baselines, Stage 2 learning curves with CIs + ALC/round-delta tables, uncertainty scatter + calibration table, unseen/swap runs, ablations, gene-activity-on-cell-body explorer with PREDICTED/OBSERVED modes and schematic disclaimer, 37-check correctness audit with evidence, grouped downloads); data embedded as `window.VCELL_SITE_DATA` copied from saved `outputs/` files (no recomputation, no CDN), byte-identical rebuilds (`site_manifest.json`, schema `vcell-outputs-site-v1`)
- [x] T9.2 CLI + build integration: `cli outputs-site [--out-dir]`, `outputs` rebuilds the site automatically before returning; outputs compact summary includes `site`; `outputs/site/` generated (5 files, ~1.08 MB; genes 192, perturbations 140, audit checks 37, unseen runs 8, `overall_pass: true`)
- [x] T9.3 API static mounts + web link: `Settings.outputs_dir` / `VCELL_OUTPUTS_DIR` with `resolved_outputs_dir`, FastAPI mounts `/outputs-site` (`outputs/site`, `html=True`) and `/outputs-files` (`outputs/`) when present (404 otherwise), Vite `server`/`preview` proxies for both paths, TopBar `Results site` link (`/outputs-site/`)
- [x] T9.4 External exposure + verification: API on `0.0.0.0:8000` (`VCELL_HOST=0.0.0.0`, `VCELL_CORS_ORIGINS=*`, `VCELL_DEV_AUTH=true`) and Vite on `0.0.0.0:5173` (`node node_modules/vite/bin/vite.js --host 0.0.0.0 --strictPort`; `pnpm dev -- --host` does not bind externally); verified over LAN IP `172.26.1.237` (workbench, `/outputs-site/`, `data/site_data.js`, `/outputs-files/REPORT.md`, `/api/v1/datasets`, `/healthz`, live `/api/v1/oracle/blind` → 200; Windows Firewall inbound Allow rules present for the Node/Python executables). Browser-verified results site: 0 console errors, 16/16 tables scroll horizontally, numeric cells stay table cells, gene-body SVG renders 192 genes. Tests added: `services/ml/tests/test_outputs_site.py` (6), `services/api/tests/test_api_outputs_site.py` (2); full `pytest -q` 72 passed. Docs updated (README §1, §3.2, §4, §6, §8, §9, §10, §11; METHODS §14.7, §15)
- [x] T9.5 Single-port backend mode (backend serves full app on `:8000`): `Settings.web_dir` / `VCELL_WEB_DIR` (default `./apps/web/dist`) with `resolved_web_dir`; API mounts the built workbench at `/` via `_SpaStaticFiles` (SPA fallback for extension-less non-reserved paths; `/api`, `/healthz`, `/outputs-site`, `/outputs-files` and missing assets keep 404); results-site workbench link no longer rewrites port 8000→5173; `pnpm --filter @vcell/web build` → `apps/web/dist` (2392 modules); Vite dev server stopped, API PID serves workbench `/`, `/outputs-site/`, `/outputs-files/REPORT.md`, `/api/v1/*`, `/healthz` (LAN IP 200). Browser-verified on `:8000` (0 console errors, 0 failed requests, WebGL2 alive, Results site link round-trip, held-out scatter works after fix). Fixed pre-existing React hook-order crash (error #310) in `PredictedObservedScatter.tsx` (`useMemo` for deck.gl view moved above early returns) so selecting TEST/held-out perturbations no longer blanks the app. Tests added: `services/api/tests/test_api_web_static.py` (2); full `pytest -q` 74 passed; Vitest 17 passed. Docs updated (README §1, §3.2 single-port mode, §6, §8, §9, §11; METHODS §14.7, §15)
- [x] T9.6 Workbench Observations panel: new right-panel tab `Observations` (`RightTab` adds `"observations"`; `panels/ObservationsPanel.tsx`, pure helper `lib/observations.ts` + `observations.test.ts`). Held-out picker (47 perturbations grouped test 23 / calib 8 / val 16, sorted by observed effect norm, default first test pick GENE002); OBSERVED target Δ vs PREDICTED target Δ; backend-computed per-perturbation metrics from `/api/v1/eval/metrics` for test-split perturbations (effect norm, Pearson@100/500, direction concordance, 90% coverage, retrieval rank, target Δ) and an explicit test-split-only note for calib/val; top-30 genes ranked by |OBSERVED Δ| with OBSERVED, PREDICTED, PRED − OBS residual, ✓/— inside PREDICTED ± 1.645 × calibrated SD, and SD cal.; row click selects the gene, double-click focuses it and switches the viewport to OBSERVED; 3D scene buttons switch viewport to OBSERVED / Residual / PREDICTED. Training-split selections show an explicit “OBSERVED unavailable” notice with no OBSERVED numbers and a button back to a held-out pick (zero-leakage rule kept). Rebuilt `apps/web/dist` (2394 modules); browser-verified on `:8000` (10/10 checks: picker, metrics, 30 rows ordered by |OBSERVED|, calib note, scene legend switching, train hides OBSERVED, 0 console errors / 0 failed requests); Vitest 22 passed (5 new), typecheck + build clean. Docs updated (README §9, §11)

---

## Verification checklist (run where Python 3.11 / uv / Node 20 / pnpm / Docker are available)

```bash
uv sync --all-packages
uv run python -m virtualcell_ml.cli build-fixture --seed 13
uv run pytest services/ml/tests services/api/tests
uv run python -m virtualcell_ml.cli outputs
uv run python -m virtualcell_ml.cli outputs-site
pnpm install && pnpm --filter web build && pnpm --filter web test:e2e
docker compose -f infra/docker-compose.yml up --build
```
