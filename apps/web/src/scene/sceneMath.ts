import type { Mode } from "@vcell/contracts";
import type { DecodedPrediction } from "../api/queries";
import { clusterRgb, divergingRgb, sequentialRgb } from "../lib/colors";
import { clamp } from "../lib/format";

/** Scene constants (cell radius = 1 unit; schematic, not to scale). */
export const CELL_RADIUS = 1.0;
export const NUCLEUS_RADIUS = 0.22;
export const GENE_BASE_RADIUS = 0.0105;
/** Above this many genes the gene field switches from InstancedMesh to GPU sprites. */
export const POINTS_THRESHOLD = 20000;

export interface ModeMeta {
  label: string;
  vector: string;
  kind: "diverging" | "sequential";
  legendTitle: string;
  legendLow: string;
  legendHigh: string;
}

export const MODE_META: Record<Mode, ModeMeta> = {
  predicted: {
    label: "PREDICTED",
    vector: "predicted_mean",
    kind: "diverging",
    legendTitle: "PREDICTED standardized Δ (ensemble mean)",
    legendLow: "down (knockdown)",
    legendHigh: "up",
  },
  observed: {
    label: "OBSERVED",
    vector: "observed_delta",
    kind: "diverging",
    legendTitle: "OBSERVED standardized Δ (held-out screen)",
    legendLow: "down",
    legendHigh: "up",
  },
  difference: {
    label: "PREDICTED − OBSERVED",
    vector: "predicted_mean - observed_delta",
    kind: "diverging",
    legendTitle: "Residual: PREDICTED − OBSERVED",
    legendLow: "model over-predicts",
    legendHigh: "model under-predicts",
  },
  uncertainty: {
    label: "PREDICTED SD",
    vector: "predicted_sd_calibrated",
    kind: "sequential",
    legendTitle: "PREDICTED uncertainty (calibrated SD)",
    legendLow: "low",
    legendHigh: "high",
  },
};

export function modeValues(pred: DecodedPrediction, mode: Mode): Float32Array {
  const n = pred.predictedMean.length;
  if (mode === "predicted") return pred.predictedMean;
  if (mode === "uncertainty") return pred.predictedSdCal;
  if (mode === "observed") return pred.observed ?? new Float32Array(n);
  const out = new Float32Array(n);
  if (pred.observed) {
    for (let i = 0; i < n; i += 1) out[i] = pred.predictedMean[i] - pred.observed[i];
  }
  return out;
}

export interface GeneVisualBuffers {
  colors: Float32Array;
  halo: Float32Array;
  state: Float32Array;
  prop: Float32Array;
  /** node radii in cell-space units */
  radii: Float32Array;
  /** sprite sizes in px @ dist 2.2 */
  sizes: Float32Array;
}

export interface GeneVisualSpec {
  nGenes: number;
  values: Float32Array;
  vmax: number;
  kind: "diverging" | "sequential";
}

export interface GeneVisualArgs {
  prediction: DecodedPrediction;
  mode: Mode;
  positions: Float32Array;
  geneIds: Int32Array;
  targetGeneId: number;
  targetGeneIndex: number;
  selectedGeneIndex: number | null;
  hoveredGeneIndex: number | null;
  /** null when search is inactive; otherwise 1 = matches search, 0 = dimmed. */
  searchMatch: Uint8Array | null;
  /** normalized expression in [0,1] per gene, or null for uniform sizing. */
  exprNorm: Float32Array | null;
}

export function computeGeneVisuals(args: GeneVisualArgs): { buffers: GeneVisualBuffers; spec: GeneVisualSpec } {
  const { prediction, mode, positions, geneIds, targetGeneId, targetGeneIndex } = args;
  const n = prediction.predictedMean.length;
  const values = modeValues(prediction, mode);
  const kind = MODE_META[mode].kind;
  let vmax = 0;
  for (let i = 0; i < n; i += 1) {
    const a = Math.abs(values[i]);
    if (Number.isFinite(a) && a > vmax) vmax = a;
  }
  if (vmax < 1e-6) vmax = 1;
  const maxSd = (() => {
    let m = 0;
    for (let i = 0; i < n; i += 1) {
      const v = prediction.predictedSdCal[i];
      if (Number.isFinite(v) && v > m) m = v;
    }
    return m > 1e-6 ? m : 1;
  })();

  // Radial propagation phase: Euclidean distance from the perturbed target gene.
  const tx = positions[targetGeneIndex * 3];
  const ty = positions[targetGeneIndex * 3 + 1];
  const tz = positions[targetGeneIndex * 3 + 2];
  const distances = new Float32Array(n);
  let maxDist = 1e-6;
  for (let i = 0; i < n; i += 1) {
    const dx = positions[i * 3] - tx;
    const dy = positions[i * 3 + 1] - ty;
    const dz = positions[i * 3 + 2] - tz;
    const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
    distances[i] = d;
    if (d > maxDist) maxDist = d;
  }

  const colors = new Float32Array(n * 3);
  const halo = new Float32Array(n);
  const state = new Float32Array(n);
  const prop = new Float32Array(n);
  const radii = new Float32Array(n);
  const sizes = new Float32Array(n);

  for (let i = 0; i < n; i += 1) {
    const v = values[i];
    const t = kind === "diverging" ? clamp(v / vmax, -1, 1) : clamp(v / vmax, 0, 1);
    const rgb = kind === "diverging" ? divergingRgb(t) : sequentialRgb(t);
    colors[i * 3] = rgb[0];
    colors[i * 3 + 1] = rgb[1];
    colors[i * 3 + 2] = rgb[2];

    const sdNorm = clamp(prediction.predictedSdCal[i] / maxSd, 0, 1.4);
    halo[i] = mode === "uncertainty" ? 0.55 + 0.85 * sdNorm : 0.6 * sdNorm;

    const gid = geneIds[i];
    const isTarget = gid === targetGeneId || i === targetGeneIndex;
    let st = 0;
    if (args.selectedGeneIndex === i) st = 1;
    else if (args.hoveredGeneIndex === i) st = 2;
    else if (isTarget) st = 3;
    else if (args.searchMatch && args.searchMatch[i] === 0) st = 4;
    state[i] = st;

    prop[i] = clamp(distances[i] / maxDist, 0, 1);

    const expr = args.exprNorm ? 0.78 + 0.62 * clamp(args.exprNorm[i], 0, 1) : 1.0;
    const mag = 1.0 + 0.35 * clamp(Math.abs(v) / vmax, 0, 1);
    let r = GENE_BASE_RADIUS * expr * mag;
    if (st === 1) r *= 1.9;
    else if (st === 2) r *= 1.45;
    else if (st === 3) r *= 1.65;
    radii[i] = r;
    sizes[i] = 7.0 * expr * mag * (st === 1 ? 1.8 : st === 2 ? 1.45 : st === 3 ? 1.6 : 1.0);
  }

  return {
    buffers: { colors, halo, state, prop, radii, sizes },
    spec: { nGenes: n, values, vmax, kind },
  };
}

export interface ClusterVisuals {
  nClusters: number;
  colors: Float32Array;
  radii: Float32Array;
  values: Float32Array;
  counts: Uint32Array;
  vmax: number;
  kind: "diverging" | "sequential";
}

/** LOD cluster glyph aggregates: mean value & count per layout cluster. */
export function computeClusterVisuals(layout: {
  clusters: Float32Array;
  centroids: Float32Array;
  header: { n_clusters: number };
}, prediction: DecodedPrediction | null, mode: Mode): ClusterVisuals {
  const nClusters = Math.max(1, layout.header.n_clusters | 0);
  const n = layout.clusters.length;
  const counts = new Uint32Array(nClusters);
  const sums = new Float64Array(nClusters);
  const values = prediction ? modeValues(prediction, mode) : new Float32Array(0);
  const kind = MODE_META[mode].kind;
  for (let i = 0; i < n; i += 1) {
    const c = clamp(Math.round(layout.clusters[i]), 0, nClusters - 1);
    counts[c] += 1;
    sums[c] += prediction ? values[i] : 0;
  }
  const means = new Float32Array(nClusters);
  let vmax = 0;
  for (let c = 0; c < nClusters; c += 1) {
    means[c] = counts[c] > 0 ? sums[c] / counts[c] : 0;
    const a = Math.abs(means[c]);
    if (a > vmax) vmax = a;
  }
  if (vmax < 1e-6) vmax = 1;
  const colors = new Float32Array(nClusters * 3);
  const radii = new Float32Array(nClusters);
  let maxCount = 1;
  for (let c = 0; c < nClusters; c += 1) {
    if (counts[c] > maxCount) maxCount = counts[c];
  }
  for (let c = 0; c < nClusters; c += 1) {
    const v = means[c];
    const t = kind === "diverging" ? clamp(v / vmax, -1, 1) : clamp(v / vmax, 0, 1);
    const rgb = kind === "diverging" ? divergingRgb(t) : sequentialRgb(t);
    colors[c * 3] = rgb[0];
    colors[c * 3 + 1] = rgb[1];
    colors[c * 3 + 2] = rgb[2];
    const frac = Math.sqrt(counts[c] / maxCount);
    radii[c] = 0.028 + 0.035 * frac;
  }
  return { nClusters, colors, radii, values: means, counts, vmax, kind };
}

export interface NeutralVisualArgs {
  n: number;
  positions: Float32Array;
  clusters: Float32Array;
  geneIds: Int32Array;
  exprNorm: Float32Array | null;
  selectedGeneIndex: number | null;
  hoveredGeneIndex: number | null;
  searchMatch: Uint8Array | null;
}

/** Cluster-colored idle state shown before a perturbation is selected. */
export function computeNeutralVisuals(args: NeutralVisualArgs): { buffers: GeneVisualBuffers; spec: GeneVisualSpec } {
  const { n, clusters, exprNorm } = args;
  const colors = new Float32Array(n * 3);
  const halo = new Float32Array(n);
  const state = new Float32Array(n);
  const prop = new Float32Array(n);
  const radii = new Float32Array(n);
  const sizes = new Float32Array(n);
  for (let i = 0; i < n; i += 1) {
    const rgb = clusterRgb(clusters[i] ?? 0);
    colors[i * 3] = rgb[0];
    colors[i * 3 + 1] = rgb[1];
    colors[i * 3 + 2] = rgb[2];
    halo[i] = 0;
    let st = 0;
    if (args.selectedGeneIndex === i) st = 1;
    else if (args.hoveredGeneIndex === i) st = 2;
    else if (args.searchMatch && args.searchMatch[i] === 0) st = 4;
    state[i] = st;
    prop[i] = 1;
    const expr = exprNorm ? 0.78 + 0.62 * clamp(exprNorm[i], 0, 1) : 1.0;
    let r = GENE_BASE_RADIUS * expr;
    if (st === 1) r *= 1.9;
    else if (st === 2) r *= 1.45;
    radii[i] = r;
    sizes[i] = 7.0 * expr * (st === 1 ? 1.8 : st === 2 ? 1.45 : 1.0);
  }
  return {
    buffers: { colors, halo, state, prop, radii, sizes },
    spec: { nGenes: n, values: new Float32Array(n), vmax: 1, kind: "diverging" },
  };
}

/** Build the Float32 clip plane (a,b,c,d) for an axis-aligned slice; returns null when disabled. */
export function slicePlaneVector(slice: {
  enabled: boolean;
  axis: "x" | "y" | "z";
  offset: number;
}): [number, number, number, number] | null {
  if (!slice.enabled) return null;
  const nx = slice.axis === "x" ? 1 : 0;
  const ny = slice.axis === "y" ? 1 : 0;
  const nz = slice.axis === "z" ? 1 : 0;
  // Keep points where (n . p) <= offset  ⇔  (n . p) - offset <= 0; discard when dot + d > 0.
  return [nx, ny, nz, -slice.offset];
}

/** Normalized expression (rank-based percentile in [0,1]) used for the node-size encoding. */
export function expressionPercentiles(genes: { gene_id: number; expression_mean: number }[]): {
  byGeneId: Map<number, number>;
  exprNorm: Float32Array | null;
  geneIds: Int32Array;
  geneIndexById: Map<number, number>;
} {
  const geneIndexById = new Map<number, number>();
  const geneIds = new Int32Array(genes.length);
  for (let i = 0; i < genes.length; i += 1) {
    geneIds[i] = genes[i].gene_id;
    geneIndexById.set(genes[i].gene_id, i);
  }
  if (genes.length === 0) {
    return { byGeneId: new Map(), exprNorm: null, geneIds, geneIndexById };
  }
  const order = genes
    .map((g, i) => ({ i, v: g.expression_mean }))
    .sort((a, b) => a.v - b.v || a.i - b.i);
  const byGeneId = new Map<number, number>();
  const exprNorm = new Float32Array(genes.length);
  const denom = Math.max(1, genes.length - 1);
  for (let rank = 0; rank < order.length; rank += 1) {
    const { i } = order[rank];
    const norm = rank / denom;
    exprNorm[i] = norm;
    byGeneId.set(genes[i].gene_id, norm);
  }
  return { byGeneId, exprNorm, geneIds, geneIndexById };
}
