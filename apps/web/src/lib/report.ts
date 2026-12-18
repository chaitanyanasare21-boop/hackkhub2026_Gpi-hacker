import { jsPDF } from "jspdf";
import type { EvalMetricsResponse, GeneSummary } from "@vcell/contracts";
import type { DecodedPrediction } from "../api/queries";
import { csvCell, fmtCI, fmtNum, fmtSigned } from "./format";
import {
  BASELINE_DISCLAIMER,
  INTERVAL_NOTE,
  METHODS_FOOTNOTE,
  OBSERVED_DISCLAIMER,
  PREDICTED_DISCLAIMER,
  SCHEMATIC_DISCLAIMER,
  Z90,
} from "./methods";

function download(filename: string, blob: Blob): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/** Full-precision CSV of PREDICTED / cal SD / OBSERVED / baselines for every gene, with provenance columns. */
export function buildPredictionsCsv(prediction: DecodedPrediction, genes: GeneSummary[]): string {
  const h = prediction.header;
  const header = [
    "perturbation_id",
    "target_symbol",
    "split",
    "is_held_out",
    "dataset_version",
    "model_checkpoint_hash",
    "code_commit",
    "seed",
    "calibration_status",
    "gene_id",
    "symbol",
    "community",
    "predicted_mean",
    "predicted_sd",
    "predicted_sd_calibrated",
    "observed_delta",
    "baseline_mean",
    "baseline_ridge",
    "baseline_knn",
  ];
  const lines = [header.join(",")];
  const num = (arr: Float32Array | null, i: number): string =>
    arr && i < arr.length && Number.isFinite(arr[i]) ? String(arr[i]) : "";
  const n = prediction.predictedMean.length;
  for (let i = 0; i < n; i += 1) {
    const g = genes.length > i ? genes[i] : undefined;
    const row: (string | number)[] = [
      h.perturbation_id,
      h.target_symbol,
      h.split,
      h.is_held_out ? "true" : "false",
      h.provenance.dataset_version,
      h.provenance.model_checkpoint_hash,
      h.provenance.code_commit,
      h.provenance.seed === null || h.provenance.seed === undefined ? "" : h.provenance.seed,
      h.provenance.calibration_status ?? "",
      g ? g.gene_id : i,
      g ? g.symbol : `gene ${i}`,
      g ? g.community : "",
      num(prediction.predictedMean, i),
      num(prediction.predictedSd, i),
      num(prediction.predictedSdCal, i),
      num(prediction.observed, i),
      num(prediction.baselineMean, i),
      num(prediction.baselineRidge, i),
      num(prediction.baselineKnn, i),
    ];
    lines.push(row.map(csvCell).join(","));
  }
  return `${lines.join("\n")}\n`;
}

export function exportPredictionsCsv(prediction: DecodedPrediction, genes: GeneSummary[]): void {
  const csv = buildPredictionsCsv(prediction, genes);
  download(
    `virtualcell3d_${prediction.header.perturbation_id}_${prediction.header.split}_predictions.csv`,
    new Blob([csv], { type: "text/csv;charset=utf-8" }),
  );
}

interface PdfWriteOptions {
  size?: number;
  bold?: boolean;
  font?: "helvetica" | "courier";
  color?: [number, number, number];
}

/**
 * Per-perturbation PDF report: provenance, target card, PREDICTED/OBSERVED/baseline table,
 * held-out evaluation summary (backend numbers only), disclaimers and methods footnote.
 * Uses WinAnsi-safe characters only (no Greek letters).
 */
export function exportPerturbationPdf(args: {
  prediction: DecodedPrediction;
  genes: GeneSummary[];
  evalData: EvalMetricsResponse | null;
}): void {
  const { prediction, genes, evalData } = args;
  const h = prediction.header;
  const doc = new jsPDF({ unit: "mm", format: "a4" });
  const margin = 12;
  const width = 210 - margin * 2;
  let y = 16;

  const write = (text: string, opts: PdfWriteOptions = {}): void => {
    const size = opts.size ?? 8.5;
    doc.setFontSize(size);
    doc.setFont(opts.font ?? "helvetica", opts.bold ? "bold" : "normal");
    const color = opts.color ?? [20, 28, 44];
    doc.setTextColor(color[0], color[1], color[2]);
    const chunks = (doc.splitTextToSize(text, width) as string[]) ?? [text];
    for (const chunk of chunks) {
      if (y > 282) {
        doc.addPage();
        y = 16;
      }
      doc.text(chunk, margin, y);
      y += size * 0.46 + 0.5;
    }
  };
  const gap = (mm = 2): void => {
    y += mm;
  };
  const pad = (s: string, w: number): string => (s.length >= w ? s.slice(0, w) : s.padEnd(w, " "));

  write("VirtualCell3D - Perturbation report", { size: 15, bold: true });
  write("PREDICTED model output beside OBSERVED held-out data and mandatory baselines. Evaluation computed in the backend only.", {
    size: 8,
    color: [90, 104, 126],
  });
  gap(2);

  write("Provenance", { size: 10.5, bold: true });
  write(`  perturbation: ${h.perturbation_id}   target: ${h.target_symbol} (gene #${h.target_gene_id})   split: ${h.split}   held_out: ${String(h.is_held_out)}`);
  write(`  dataset_version: ${h.provenance.dataset_version}`);
  write(`  model_checkpoint_hash: ${h.provenance.model_checkpoint_hash}`);
  write(`  code_commit: ${h.provenance.code_commit}   seed: ${h.provenance.seed ?? "n/a"}   calibration_status: ${h.provenance.calibration_status ?? "n/a"}`);
  write(`  artifact: ${h.dataset_version}   layout gene_index_hash: ${h.gene_index_hash}`);
  gap(2);

  write("Target card", { size: 10.5, bold: true });
  const ti = genes.findIndex((g) => g.gene_id === h.target_gene_id);
  const targetIdx = ti >= 0 ? ti : h.target_gene_id;
  const inRange = targetIdx >= 0 && targetIdx < prediction.predictedMean.length;
  const tPred = inRange ? prediction.predictedMean[targetIdx] : h.target_predicted_delta;
  const tSd = inRange ? prediction.predictedSdCal[targetIdx] : 0;
  const tObs = inRange && prediction.observed ? prediction.observed[targetIdx] : h.target_observed_delta;
  write(`  PREDICTED target delta: ${fmtSigned(tPred, 3)} +/- ${fmtNum(Z90 * tSd, 3)} (90% interval; ${INTERVAL_NOTE})`);
  write(`  OBSERVED target delta: ${tObs !== null ? fmtSigned(tObs, 3) : "unavailable for this split (model was fitted on training-split perturbations)"}`);
  write(`  PREDICTED effect norm: ${fmtNum(h.predicted_effect_norm, 3)}   responder genes: ${h.n_responders} (|delta| >= ${fmtNum(h.responder_threshold, 3)})`);
  write(`  baseline note: ${h.baseline_note}`);
  gap(2);

  write("Top genes (PREDICTED beside OBSERVED and baselines)", { size: 10.5, bold: true });
  const rows: { symbol: string; pred: number; sd: number; obs: number | null; mean: number | null; ridge: number | null; knn: number | null }[] = [];
  const n = prediction.predictedMean.length;
  for (let i = 0; i < n; i += 1) {
    const g = genes.length > i ? genes[i] : undefined;
    const obs = prediction.observed && i < prediction.observed.length ? prediction.observed[i] : null;
    rows.push({
      symbol: g ? g.symbol : `gene${i}`,
      pred: prediction.predictedMean[i],
      sd: i < prediction.predictedSdCal.length ? prediction.predictedSdCal[i] : 0,
      obs,
      mean: prediction.baselineMean && i < prediction.baselineMean.length ? prediction.baselineMean[i] : null,
      ridge: prediction.baselineRidge && i < prediction.baselineRidge.length ? prediction.baselineRidge[i] : null,
      knn: prediction.baselineKnn && i < prediction.baselineKnn.length ? prediction.baselineKnn[i] : null,
    });
  }
  rows.sort((a, b) => Math.abs(b.obs ?? b.pred) - Math.abs(a.obs ?? a.pred));
  const top = rows.slice(0, 15);
  const courier = { font: "courier" as const, size: 7.6 };
  write(`${pad("gene", 11)}${pad("PRED", 9)}${pad("SDcal", 8)}${pad("OBS", 9)}${pad("baseMean", 10)}${pad("ridge", 9)}${pad("kNN", 9)}`, { ...courier, bold: true });
  for (const r of top) {
    write(
      `${pad(r.symbol, 11)}${pad(fmtSigned(r.pred, 3), 9)}${pad(fmtNum(r.sd, 3), 8)}${pad(r.obs !== null ? fmtSigned(r.obs, 3) : "-", 9)}${pad(fmtSigned(r.mean, 3), 10)}${pad(fmtSigned(r.ridge, 3), 9)}${pad(fmtSigned(r.knn, 3), 9)}`,
      courier,
    );
  }
  write(
    prediction.observed
      ? "Ranked by |OBSERVED delta|. OBSERVED = measured pseudo-bulk standardized delta from the held-out screen."
      : "Ranked by |PREDICTED delta| because OBSERVED is unavailable for this split.",
    { size: 7.5, color: [90, 104, 126] },
  );
  gap(2);

  if (evalData) {
    write("Held-out evaluation (backend-computed, 95% bootstrap CIs)", { size: 10.5, bold: true });
    write(
      `  headline: ${evalData.headline_model}   beats_baselines: ${String(evalData.beats_baselines)}   beat_mean: ${String(evalData.beat_mean)}   beat_ridge: ${String(evalData.beat_ridge)}   failing: ${evalData.failing_baselines.join(", ") || "none"}`,
    );
    if (evalData.failing_note) write(`  BASELINE FAILURE: ${evalData.failing_note}`, { bold: true, color: [170, 30, 45] });
    for (const [id, m] of Object.entries(evalData.metrics)) {
      if (!m.available) {
        write(`  ${m.label} (${id}): unavailable`);
        continue;
      }
      write(
        `  ${m.label} (${id}): Pearson@100 ${fmtCI(m.pearson_top100, "num", 3)}; Recall@1 ${fmtCI(m.recall_at_1, "pct", 1)} (chance ${fmtNum(m.chance_recall_at_1 * 100, 1)}%); Direction ${fmtCI(m.direction_concordance, "num", 2)}; Cov90 cal ${fmtCI(m.coverage_90_calibrated, "pct", 1)}`,
      );
    }
    for (const c of evalData.comparisons) {
      if (c.model_id !== evalData.headline_model) continue;
      write(
        `  paired comparison vs ${c.baseline_id} (${c.metric}): delta ${fmtSigned(c.delta, 3)} [95% CI ${fmtNum(c.ci_low, 3)}, ${fmtNum(c.ci_high, 3)}] improved=${String(c.improved)}`,
        { size: 7.6 },
      );
    }
    gap(2);
  }

  write("Disclaimers", { size: 10.5, bold: true });
  write(`  ${PREDICTED_DISCLAIMER}`);
  write(`  ${OBSERVED_DISCLAIMER}`);
  write(`  ${BASELINE_DISCLAIMER}`);
  write(`  ${SCHEMATIC_DISCLAIMER}`);
  write(`  ${INTERVAL_NOTE}`);
  gap(2);
  write(`Methods footnote: ${METHODS_FOOTNOTE}`, { size: 7.4, color: [60, 74, 96] });
  write(`Generated ${new Date().toISOString()} by VirtualCell3D web export.`, { size: 7.4, color: [90, 104, 126] });

  doc.save(`virtualcell3d_${h.perturbation_id}_${h.split}_report.pdf`);
}
