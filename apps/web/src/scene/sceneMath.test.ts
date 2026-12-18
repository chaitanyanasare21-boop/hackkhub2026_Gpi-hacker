import { describe, expect, it } from "vitest";
import type { DecodedPrediction } from "../api/queries";
import {
  GENE_BASE_RADIUS,
  computeClusterVisuals,
  computeGeneVisuals,
  computeNeutralVisuals,
  expressionPercentiles,
  modeValues,
  slicePlaneVector,
} from "./sceneMath";

const POSITIONS = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]);
const GENE_IDS = new Int32Array([10, 11, 12, 13]);

function makePrediction(overrides: Partial<DecodedPrediction> = {}): DecodedPrediction {
  const predictedSdCal = new Float32Array([0.1, 0.3, 0.05, 0.2]);
  return {
    header: {} as DecodedPrediction["header"],
    arrays: {},
    predictedMean: new Float32Array([0.8, -0.4, 0.0, 0.2]),
    predictedSd: predictedSdCal,
    predictedSdCal,
    baselineMean: null,
    baselineRidge: null,
    baselineKnn: null,
    observed: new Float32Array([0.5, -0.5, 0.1, 0.2]),
    ...overrides,
  };
}

describe("modeValues", () => {
  it("returns predicted, calibrated sd and observed vectors", () => {
    const p = makePrediction();
    expect(modeValues(p, "predicted")).toBe(p.predictedMean);
    expect(modeValues(p, "uncertainty")).toBe(p.predictedSdCal);
    expect(modeValues(p, "observed")).toBe(p.observed);
  });

  it("returns the residual only when observed exists, otherwise zeros", () => {
    const diff = modeValues(makePrediction(), "difference");
    expect(diff[0]).toBeCloseTo(0.3, 5);
    expect(diff[1]).toBeCloseTo(0.1, 5);
    expect(diff[2]).toBeCloseTo(-0.1, 5);
    expect(diff[3]).toBeCloseTo(0, 5);

    const noObs = makePrediction({ observed: null });
    expect(Array.from(modeValues(noObs, "difference"))).toEqual([0, 0, 0, 0]);
    expect(Array.from(modeValues(noObs, "observed"))).toEqual([0, 0, 0, 0]);
  });
});

describe("computeGeneVisuals", () => {
  const base = () => ({
    prediction: makePrediction(),
    mode: "predicted" as const,
    positions: POSITIONS,
    geneIds: GENE_IDS,
    targetGeneId: 11,
    targetGeneIndex: 1,
    selectedGeneIndex: null,
    hoveredGeneIndex: null,
    searchMatch: null,
    exprNorm: null,
  });

  it("computes vmax, target state and radial propagation phase", () => {
    const { buffers, spec } = computeGeneVisuals(base());
    expect(spec.nGenes).toBe(4);
    expect(spec.vmax).toBeCloseTo(0.8, 6);
    expect(buffers.colors).toHaveLength(12);
    expect(buffers.state[1]).toBe(3); // perturbed target glyph
    expect(buffers.state[0]).toBe(0);
    // Radial phase = distance from the target at (1,0,0) normalized by max distance.
    expect(buffers.prop[1]).toBe(0);
    expect(buffers.prop[0]).toBeCloseTo(1 / Math.SQRT2, 5);
    expect(buffers.prop[2]).toBeCloseTo(1, 5);
    for (const r of buffers.radii) {
      expect(r).toBeGreaterThanOrEqual(GENE_BASE_RADIUS * 0.78);
    }
  });

  it("applies priority: selected > hovered > target > search dim", () => {
    const { buffers } = computeGeneVisuals({
      ...base(),
      selectedGeneIndex: 0,
      hoveredGeneIndex: 0,
      searchMatch: new Uint8Array([0, 1, 0, 0]),
    });
    expect(buffers.state[0]).toBe(1);
    expect(buffers.state[1]).toBe(3);
    expect(buffers.state[2]).toBe(4);
    expect(buffers.state[3]).toBe(4);
  });

  it("keeps vmax finite and non-zero for all-zero predictions", () => {
    const zero = makePrediction({
      predictedMean: new Float32Array(4),
      predictedSdCal: new Float32Array(4),
      observed: null,
    });
    const { buffers, spec } = computeGeneVisuals({ ...base(), prediction: zero });
    expect(spec.vmax).toBe(1);
    expect(Array.from(buffers.colors).every((c) => Number.isFinite(c))).toBe(true);
  });
});

describe("computeNeutralVisuals", () => {
  it("shows cluster colors, no halo, and search dimming", () => {
    const out = computeNeutralVisuals({
      n: 4,
      positions: POSITIONS,
      clusters: new Float32Array([0, 1, 2, 0]),
      geneIds: GENE_IDS,
      exprNorm: null,
      selectedGeneIndex: 2,
      hoveredGeneIndex: 1,
      searchMatch: new Uint8Array([0, 1, 1, 1]),
    });
    expect(out.spec.nGenes).toBe(4);
    expect(Array.from(out.buffers.state)).toEqual([4, 2, 1, 0]);
    expect(Array.from(out.buffers.halo)).toEqual([0, 0, 0, 0]);
    expect(Array.from(out.buffers.prop)).toEqual([1, 1, 1, 1]);
    // Gene 0 (cluster 0) and gene 1 (cluster 1) get different cluster palette colors.
    expect(out.buffers.colors[0]).not.toBe(out.buffers.colors[3]);
  });
});

describe("computeClusterVisuals", () => {
  it("aggregates mean prediction and counts per cluster", () => {
    const layout = {
      clusters: new Float32Array([0, 0, 1, 1]),
      centroids: new Float32Array(6),
      header: { n_clusters: 2 },
    };
    const out = computeClusterVisuals(layout, makePrediction(), "predicted");
    expect(out.nClusters).toBe(2);
    expect(Array.from(out.counts)).toEqual([2, 2]);
    expect(out.values[0]).toBeCloseTo(0.2, 5);
    expect(out.values[1]).toBeCloseTo(0.1, 5);
    expect(out.vmax).toBeCloseTo(0.2, 5);
    expect(out.radii[0]).toBeCloseTo(out.radii[1], 6);
    for (const r of out.radii) {
      expect(r).toBeGreaterThan(0);
    }
  });
});

describe("slicePlaneVector", () => {
  it("returns null when disabled and a unit normal with -offset otherwise", () => {
    expect(slicePlaneVector({ enabled: false, axis: "x", offset: 0.2 })).toBeNull();
    expect(slicePlaneVector({ enabled: true, axis: "x", offset: 0.2 })).toEqual([1, 0, 0, -0.2]);
    expect(slicePlaneVector({ enabled: true, axis: "y", offset: -0.1 })).toEqual([0, 1, 0, 0.1]);
    expect(slicePlaneVector({ enabled: true, axis: "z", offset: 0.3 })).toEqual([0, 0, 1, -0.3]);
  });
});

describe("expressionPercentiles", () => {
  it("maps expression to rank percentiles and preserves gene ids", () => {
    const out = expressionPercentiles([
      { gene_id: 7, expression_mean: 5 },
      { gene_id: 3, expression_mean: 1 },
      { gene_id: 9, expression_mean: 3 },
    ]);
    expect(Array.from(out.geneIds)).toEqual([7, 3, 9]);
    expect(out.geneIndexById.get(9)).toBe(2);
    expect(out.byGeneId.get(3)).toBe(0);
    expect(out.byGeneId.get(7)).toBeCloseTo(1, 6);
    expect(out.byGeneId.get(9)).toBeCloseTo(0.5, 6);
    expect(out.exprNorm).not.toBeNull();
    expect(out.exprNorm?.[1]).toBe(0);
  });

  it("handles an empty gene list", () => {
    const out = expressionPercentiles([]);
    expect(out.exprNorm).toBeNull();
    expect(out.geneIds).toHaveLength(0);
  });
});
