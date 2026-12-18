import type { DecodedPrediction } from "../api/queries";
import { Z90 } from "./methods";

/**
 * Row of the Observations panel: measured OBSERVED delta beside the PREDICTED value for one
 * gene. Pure presentation shaping of decoded bundle arrays — never a metric computation.
 */
export interface ObservationRow {
  geneId: number;
  symbol: string;
  /** Index into the decoded bundle vectors. */
  index: number;
  observed: number;
  predicted: number;
  /** PREDICTED − OBSERVED. */
  residual: number;
  sdCal: number;
  /** OBSERVED falls inside PREDICTED ± Z90 × calibrated SD. */
  covered90: boolean;
  baselineMean: number | null;
}

export interface ObservationRowsResult {
  rows: ObservationRow[];
  /** Number of genes with a finite OBSERVED value (0 for training-split perturbations). */
  totalObserved: number;
  /** Symmetric color-scale bound over the returned rows (never 0). */
  vmax: number;
}

/**
 * Build the top-N genes ranked by |OBSERVED Δ| for a held-out perturbation. Returns empty rows
 * when the bundle carries no OBSERVED vector (training split), so nothing is fabricated.
 */
export function buildObservationRows(
  prediction: DecodedPrediction | null,
  genes: ReadonlyArray<{ gene_id: number; symbol: string }>,
  topN = 30,
): ObservationRowsResult {
  if (!prediction || !prediction.observed) {
    return { rows: [], totalObserved: 0, vmax: 1 };
  }
  const obs = prediction.observed;
  const pred = prediction.predictedMean;
  const sd = prediction.predictedSdCal;
  const bm = prediction.baselineMean;
  const n = Math.min(obs.length, pred.length);
  const all: ObservationRow[] = [];
  for (let i = 0; i < n; i += 1) {
    const o = obs[i];
    if (!Number.isFinite(o)) continue;
    const p = Number.isFinite(pred[i]) ? pred[i] : 0;
    const s = i < sd.length && Number.isFinite(sd[i]) ? sd[i] : 0;
    const g = genes.length > i ? genes[i] : undefined;
    const residual = p - o;
    all.push({
      geneId: g ? g.gene_id : i,
      symbol: g ? g.symbol : `gene ${i}`,
      index: i,
      observed: o,
      predicted: p,
      residual,
      sdCal: s,
      covered90: Math.abs(residual) <= Z90 * s,
      baselineMean: bm && i < bm.length && Number.isFinite(bm[i]) ? bm[i] : null,
    });
  }
  all.sort((a, b) => Math.abs(b.observed) - Math.abs(a.observed));
  const rows = all.slice(0, topN);
  let vm = 0;
  for (const r of rows) {
    vm = Math.max(vm, Math.abs(r.observed), Math.abs(r.predicted));
  }
  return { rows, totalObserved: all.length, vmax: vm > 1e-6 ? vm : 1 };
}
