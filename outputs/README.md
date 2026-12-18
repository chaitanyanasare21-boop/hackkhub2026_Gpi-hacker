# VirtualCell3D outputs

Self-contained, reproducible outputs for the expected outcome and the 100-point rubric.
Everything here was generated from persisted artifacts by
`python -m virtualcell_ml.cli outputs` (see `REPORT.md` for the full write-up).

**Labels:** model outputs are `PREDICTED`; measured pseudo-bulk deltas are `OBSERVED`
(only for held-out perturbations). Cell geometry is schematic, not subcellular localization.

## Index

| Path | What it contains |
|---|---|
| `REPORT.md` | Complete generated report: PASS/FAIL vs expected outcome, all tables, ablations, gene activity, caveats |
| `summary.json` | Machine-readable summary + provenance + rubric mapping |
| `stage1/` | cell-eval2 + internal evaluation of the headline model vs Mean/Ridge/KNN baselines on the held-out test split |
| `stage2/` | 10-round blind-oracle learning curves (adaptive vs Uniform Random vs Ridge-Linear), ALC-AUC, per-round deltas |
| `uncertainty/` | Predicted uncertainty vs actual OOD error (Spearman/Pearson + CI, coverage, per-round, per-point CSV) |
| `unseen_oracle/` | Fresh single-seed blind splits (seeds [777, 2027, 31415, 20261218]) and K562 <-> RPE1 swap evidence |
| `ablations/` | Stage 1 loss/prior ablations and Stage 2 acquisition ablations |
| `gene_activity/` | Gene-activity-on-cell-body per perturbation: combined table, per-perturbation CSVs, index, hotspots, region summary, held-out validation |
| `correctness_check/` | Automated PASS/FAIL audit (leakage, reproducibility, artifacts, labels, gene-activity integrity) |

## Current verdict summary

- Stage 1 cell-eval2: **PASS**
- Stage 2 ALC-AUC beats Uniform Random (both lines, seeds 1-10): **PASS**
- Uncertainty tracks OOD error (both lines): **PASS**
- Overall expected outcome: **PASS**

## Query examples

```python
import pandas as pd
# All genes for one knockdown, sorted by predicted |activity|:
df = pd.read_csv("gene_activity/per_perturbation/<perturbation_id>.csv")
# All knockdowns for one gene (hotspot lookup):
all_df = pd.read_parquet("gene_activity/gene_activity_all.parquet")
hot = all_df[all_df["symbol"] == "GENE_SYMBOL"].sort_values("predicted_abs_activity", ascending=False)
```

## Regenerate

```powershell
cd C:\Users\CCC\Desktop\project\VirtualCell3D
$env:PYTHONPATH = 'services/ml'
$env:PYTHONIOENCODING = 'utf-8'
.venv\Scripts\python.exe -m virtualcell_ml.cli outputs
```
