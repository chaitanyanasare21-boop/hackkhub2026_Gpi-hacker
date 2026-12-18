import { useMemo } from "react";
import type { GeneSummary } from "@vcell/contracts";
import type { DecodedPrediction } from "../../api/queries";
import { useAppStore } from "../../store/useAppStore";
import { divergingCss } from "../../lib/colors";
import { clamp, fmtNum, fmtSigned } from "../../lib/format";
import { OBSERVED_DISCLAIMER, PREDICTED_DISCLAIMER, TRAIN_SPLIT_NOTE } from "../../lib/methods";
import { Chip, SectionTitle } from "../common";

const TOP_N = 30;

interface DegRow {
  geneId: number;
  symbol: string;
  pred: number;
  sdCal: number;
  obs: number | null;
  mean: number | null;
  ridge: number | null;
  knn: number | null;
}

/**
 * Top differentially expressed genes for the selected perturbation. Columns keep
 * PREDICTED beside OBSERVED and the mandatory baselines on the same row.
 */
export function TopDegTable({ prediction, genes }: { prediction: DecodedPrediction | null; genes: GeneSummary[] }) {
  const selectedGeneId = useAppStore((s) => s.selectedGeneId);
  const selectGene = useAppStore((s) => s.selectGene);
  const focusGene = useAppStore((s) => s.focusGene);

  const { rows, total, vmax } = useMemo(() => {
    if (!prediction) return { rows: [] as DegRow[], total: 0, vmax: 1 };
    const pred = prediction.predictedMean;
    const sd = prediction.predictedSdCal;
    const obs = prediction.observed;
    const bm = prediction.baselineMean;
    const br = prediction.baselineRidge;
    const bk = prediction.baselineKnn;
    const n = pred.length;
    const all: DegRow[] = [];
    for (let i = 0; i < n; i += 1) {
      const g = genes.length > i ? genes[i] : undefined;
      const o = obs && i < obs.length && Number.isFinite(obs[i]) ? obs[i] : null;
      all.push({
        geneId: g ? g.gene_id : i,
        symbol: g ? g.symbol : `gene ${i}`,
        pred: pred[i],
        sdCal: Number.isFinite(sd[i]) ? sd[i] : 0,
        obs: o,
        mean: bm && i < bm.length ? bm[i] : null,
        ridge: br && i < br.length ? br[i] : null,
        knn: bk && i < bk.length ? bk[i] : null,
      });
    }
    all.sort((a, b) => Math.abs(b.obs ?? b.pred) - Math.abs(a.obs ?? a.pred));
    const top = all.slice(0, TOP_N);
    let vm = 0;
    for (const r of top) {
      vm = Math.max(vm, Math.abs(r.pred), r.obs !== null ? Math.abs(r.obs) : 0);
    }
    return { rows: top, total: n, vmax: vm > 1e-6 ? vm : 1 };
  }, [prediction, genes]);

  if (!prediction) {
    return (
      <div className="p-3 text-[11px] text-ink-400" data-testid="deg-panel">
        <SectionTitle>Top differentially expressed genes</SectionTitle>
        Select a perturbation to see its top genes with PREDICTED, OBSERVED and baseline values side by side.
      </div>
    );
  }

  const hasObserved = prediction.observed !== null;
  const sdTitle = "PREDICTED calibrated SD (conformal-multiplicative scaling fitted on the calibration split only)";
  const colorStyle = (v: number | null) =>
    v === null || !Number.isFinite(v) ? undefined : { color: divergingCss(clamp(v / vmax, -1, 1)) };

  return (
    <div className="space-y-1.5 p-2.5" data-testid="deg-panel">
      <SectionTitle
        right={
          <span className="font-mono text-[10px] text-ink-400">
            top {rows.length} / {total} · ranked by |{hasObserved ? "OBSERVED" : "PREDICTED"} Δ|
          </span>
        }
      >
        Top differentially expressed genes
      </SectionTitle>

      <div className="vcell-scroll max-h-[380px] overflow-auto rounded border border-ink-600">
        <table className="vcell-table min-w-[440px]" data-testid="deg-table">
          <thead>
            <tr>
              <th>Gene</th>
              <th className="text-right" title={PREDICTED_DISCLAIMER}>
                <span className="text-accent-predicted">PRED</span>
              </th>
              <th className="text-right" title={sdTitle}>
                SD cal.
              </th>
              <th className="text-right" title={OBSERVED_DISCLAIMER}>
                <span className="text-accent-observed">OBS</span>
              </th>
              <th className="text-right" title="Baseline: perturbation-agnostic mean delta (mandatory baseline)">
                <span className="text-accent-baseline">base mean</span>
              </th>
              <th className="text-right" title="Baseline: ridge on network features">
                <span className="text-accent-baseline">ridge</span>
              </th>
              <th className="text-right" title="Baseline: kNN transfer over the gene network">
                <span className="text-accent-baseline">kNN</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => {
              const selected = r.geneId === selectedGeneId;
              return (
                <tr
                  key={r.geneId}
                  data-testid={`deg-row-${r.symbol}`}
                  onClick={() => selectGene(r.geneId)}
                  onDoubleClick={() => focusGene(r.geneId)}
                  className={`cursor-pointer ${selected ? "bg-accent-predicted/20" : ""}`}
                  title="Click to select the gene; double-click to focus the camera"
                >
                  <td className="font-mono text-ink-100">{r.symbol}</td>
                  <td className="text-right font-mono" style={colorStyle(r.pred)}>
                    {fmtSigned(r.pred, 2)}
                  </td>
                  <td className="text-right font-mono text-ink-400">{fmtNum(r.sdCal, 2)}</td>
                  <td className="text-right font-mono" style={colorStyle(r.obs)}>
                    {r.obs !== null ? fmtSigned(r.obs, 2) : "—"}
                  </td>
                  <td className="text-right font-mono text-ink-200">{fmtSigned(r.mean, 2)}</td>
                  <td className="text-right font-mono text-ink-200">{fmtSigned(r.ridge, 2)}</td>
                  <td className="text-right font-mono text-ink-200">{fmtSigned(r.knn, 2)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <div className="flex flex-wrap items-center gap-1.5 text-[10px] leading-snug text-ink-400">
        <Chip kind="predicted">PREDICTED</Chip>
        <Chip kind="observed">OBSERVED</Chip>
        <Chip kind="baseline">BASELINE</Chip>
        <span>
          {hasObserved
            ? "OBSERVED = held-out pseudo-bulk standardized delta. Cells are colored by signed Δ."
            : `OBSERVED unavailable for the ${prediction.header.split} split. ${TRAIN_SPLIT_NOTE}`}
        </span>
      </div>
    </div>
  );
}
