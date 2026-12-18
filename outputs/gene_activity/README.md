# Gene activity on the cell body

**What this answers:** if we knock down (CRISPRi) a target gene, what is the predicted
activity of every gene positioned in the cell body?

For each of the 140 perturbations, the headline model predicts a
standardized transcriptome shift over all 192 genes. Each gene's
PREDICTED activity is placed at its precomputed 3D gene-layout coordinate in the
schematic cell body, giving `26,880` perturbation x gene rows.

## Labels and units

- **PREDICTED** = `predicted_activity` (deep-ensemble mean standardized delta),
  `predicted_sd_raw`, `predicted_sd_calibrated`, `ci90_low`, `ci90_high`.
- **OBSERVED** = `observed_activity` (pseudo-bulk standardized delta measured in the
  screen). Populated **only** for held-out perturbations (`split != "train"`); empty
  for training perturbations. Never mixed with predicted values.
- Units: standardized delta = (perturbed pseudo-bulk log1p expression - control mean)
  / control SD (ddof=1). A negative value on the target gene means knockdown.
- `is_responder`: `|predicted_activity| >= 0.5`.
- `response_rank`: 1 = strongest |predicted activity| within the perturbation.
- `uncertainty_rank`: 1 = most uncertain gene (highest calibrated SD) in the perturbation.

## Schematic geometry disclaimer

Schematic layout: gene positions encode similarity in the STRING gene-network two-dimensional layout projected into 3D, not true subcellular localization. Cell geometry (membrane, nucleus, organelles) is schematic and not to scale.

`x, y, z, radius, schematic_region, cluster_id` come from `layout.bin` (network-similarity
layout constrained to the cell shell). `inner_shell / mid_shell / outer_shell` are equal
radial thirds of that schematic shell - they are **not** nucleus/cytoplasm/membrane
localization. The target gene is flagged with `is_target = True`.

## Files

| File | Contents |
|---|---|
| `gene_activity_all.parquet` / `.csv` | Combined table: 26,880 rows (140 perturbations x 192 genes) |
| `per_perturbation/<perturbation_id>.csv` | One file per knockdown (140 files), sorted by predicted activity magnitude |
| `perturbation_index.csv` | Per-knockdown summary: target activity + 90% CI, effect norm, responders, top up/down genes, most uncertain gene, held-out scores |
| `top_activity_by_perturbation.csv` | Top-10 up and top-10 down genes per knockdown |
| `gene_body_hotspots.csv` | Per-gene hotspots across all knockdowns with coordinates |
| `region_summary.csv` | Activity/uncertainty aggregated by schematic shell |
| `heldout_validation.csv` | PREDICTED vs OBSERVED per held-out **test** perturbation (23 rows) |
| `summary.json` | Provenance, column dictionary, validation summary, top hotspots |

## Held-out validation (test split, 23 unseen perturbations)

- Pearson@top100: 0.6827 (stored metric: 0.6827, match: True)
- Direction concordance@top100: 0.7496
- MAE (all genes): 0.1727
- 90% calibrated coverage: 0.8976

## Provenance

- Dataset: `fixture-crispr-pilot@v1-b8f3aca5ed56` (synthetic fixture)
- Model: `ensemble-v1`, checkpoint `sha256:1fafc6db4939edbee11a7be4b2b3b6b3143076365bcb06b85af6947dd1bf8d49`
- Layout: `fr-v1`, etag `vcell-layout-ed951a35190edfa3`
- Seed: 13, code commit: `dev`

## Example

```python
import pandas as pd
df = pd.read_csv("gene_activity/per_perturbation/PERT_GENE000.csv")
print(df.head(10))  # strongest predicted activities for this knockdown
```
