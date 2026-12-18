import { describe, expect, it } from "vitest";
import type { DecodedPrediction } from "../api/queries";
import { buildObservationRows } from "./observations";

const GENES = [
  { gene_id: 10, symbol: "GENE010" },
  { gene_id: 11, symbol: "GENE011" },
  { gene_id: 12, symbol: "GENE012" },
  { gene_id: 13, symbol: "GENE013" },
];

function makePrediction(overrides: Partial<DecodedPrediction> = {}): DecodedPrediction {
  return {
    header: {} as DecodedPrediction["header"],
    arrays: {},
    predictedMean: new Float32Array([0.8, -0.4, 0.0, 0.2]),
    predictedSd: new Float32Array([0.1, 0.3, 0.05, 0.2]),
    predictedSdCal: new Float32Array([0.1, 0.3, 0.05, 0.2]),
    baselineMean: new Float32Array([0.05, -0.02, 0.01, 0.0]),
    baselineRidge: null,
    baselineKnn: null,
    observed: new Float32Array([0.5, -0.5, 0.1, 0.2]),
    ...overrides,
  };
}

describe("buildObservationRows", () => {
  it("ranks genes by |OBSERVED| and pairs every observed value with PREDICTED", () => {
    const { rows, totalObserved, vmax } = buildObservationRows(makePrediction(), GENES, 30);
    expect(totalObserved).toBe(4);
    // GENE010 and GENE011 tie at |OBSERVED| = 0.5; the sort is stable so GENE010 stays first.
    expect(rows.map((r) => r.symbol)).toEqual(["GENE010", "GENE011", "GENE013", "GENE012"]);
    const first = rows[0];
    expect(first.geneId).toBe(10);
    expect(first.index).toBe(0);
    expect(first.observed).toBeCloseTo(0.5, 6);
    expect(first.predicted).toBeCloseTo(0.8, 6);
    expect(first.residual).toBeCloseTo(0.3, 6);
    expect(first.baselineMean).toBeCloseTo(0.05, 6);
    expect(vmax).toBeCloseTo(0.8, 6);
  });

  it("marks OBSERVED inside PREDICTED ± 1.645 × calibrated SD", () => {
    const { rows } = buildObservationRows(makePrediction(), GENES, 30);
    const bySymbol = new Map(rows.map((r) => [r.symbol, r]));
    // residual 0.1 <= 1.645 * 0.3 -> covered
    expect(bySymbol.get("GENE011")?.covered90).toBe(true);
    // residual 0.3 > 1.645 * 0.1 -> outside the 90% interval
    expect(bySymbol.get("GENE010")?.covered90).toBe(false);
    // residual 0 -> always covered
    expect(bySymbol.get("GENE013")?.covered90).toBe(true);
  });

  it("truncates to topN rows while still reporting the full observed count", () => {
    const { rows, totalObserved } = buildObservationRows(makePrediction(), GENES, 2);
    expect(rows).toHaveLength(2);
    expect(totalObserved).toBe(4);
  });

  it("returns nothing when the bundle carries no OBSERVED vector (training split)", () => {
    const result = buildObservationRows(makePrediction({ observed: null }), GENES, 30);
    expect(result.rows).toEqual([]);
    expect(result.totalObserved).toBe(0);
    expect(result.vmax).toBe(1);
    expect(buildObservationRows(null, GENES, 30).rows).toEqual([]);
  });

  it("skips non-finite OBSERVED entries and keeps vmax finite for all-zero rows", () => {
    const partial = makePrediction({
      predictedMean: new Float32Array([0.0, 0.3, 0.0, 0.0]),
      observed: new Float32Array([Number.NaN, 0.2, 0.0, 0.0]),
      baselineMean: null,
    });
    const { rows, totalObserved, vmax } = buildObservationRows(partial, GENES, 30);
    expect(totalObserved).toBe(3);
    expect(rows.map((r) => r.symbol)).toEqual(["GENE011", "GENE012", "GENE013"]);
    expect(rows.every((r) => r.baselineMean === null)).toBe(true);
    expect(vmax).toBeCloseTo(0.3, 6);

    const zero = makePrediction({
      predictedMean: new Float32Array([0, 0, 0, 0]),
      observed: new Float32Array([0, 0, 0, 0]),
    });
    expect(buildObservationRows(zero, GENES, 30).vmax).toBe(1);
  });
});
