# Data directory (DVC pointers only)

Raw and derived datasets are **never committed** to git. Only DVC pointer files and the
fixture data card live here.

| Pointer | Target | Notes |
| --- | --- | --- |
| `raw.dvc` | `data/raw/fixture_crispr_screen.h5ad` | Fixture AnnData produced by `python -m virtualcell_ml.cli build-fixture` |
| `processed.dvc` | `artifacts/datasets/<dataset_id>/` | Parquet tables (genes, control stats, deltas, perturbations, network, annotations) |

## Fixture dataset (data card)

- **Name**: Fixture CRISPRi pilot screen (synthetic)
- **Generator**: `services/ml/virtualcell_ml/fixture.py`
- **Seed**: 13 (configurable)
- **Shape**: 192 genes x (4 control + 140 perturbations x 24 cells) cells
- **Truth model**: effects propagate from the knocked-down target over a modular STRING-like
  network with a nonlinear saturating diffusion + target-specific amplitude; includes
  direct on-target transcript reduction. This produces non-linear structure so the
  headline model *can* beat linear baselines, while leaving headroom for uncertainty.
- **Split**: by perturbation only (train 88 / val 14 / calib 10 / test 24 — exact counts
  depend on seed and are recorded in `perturbations.parquet`).

This fixture is for development, CI and demos. Replace it with a real publicly available
CRISPRi Perturb-seq screen via `python -m virtualcell_ml.cli ingest --h5ad <path>` and
re-run the pipeline; every number in the UI is traceable through the provenance manifest.
