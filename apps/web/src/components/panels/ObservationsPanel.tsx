import { useMemo } from "react";
import type { EvalMetricsResponse, GeneSummary, Mode, PerturbationSummary, Split } from "@vcell/contracts";
import { usePerturbations, type DecodedPrediction } from "../../api/queries";
import { useAppStore } from "../../store/useAppStore";
import { divergingCss } from "../../lib/colors";
import { clamp, fmtNum, fmtPct, fmtSigned } from "../../lib/format";
import { INTERVAL_NOTE, OBSERVED_DISCLAIMER, PREDICTED_DISCLAIMER, TRAIN_SPLIT_NOTE, Z90 } from "../../lib/methods";
import { buildObservationRows } from "../../lib/observations";
import { Chip, ErrorBox, SectionTitle, Spinner, type ChipKind } from "../common";

const TOP_N = 30;

const SPLIT_ORDER: Split[] = ["test", "calib", "val"];

const SPLIT_KIND: Record<Split, ChipKind> = {
  train: "neutral",
  val: "warning",
  calib: "warning",
  test: "observed",
};

const SCENE_MODES: { id: Mode; label: string; title: string }[] = [
  { id: "observed", label: "OBSERVED", title: "Color the 3D gene field by measured OBSERVED Δ" },
  { id: "difference", label: "Residual", title: "Color the 3D gene field by PREDICTED − OBSERVED residual" },
  { id: "predicted", label: "PREDICTED", title: "Color the 3D gene field by PREDICTED Δ" },
];

const ACTION_BUTTON =
  "rounded border border-ink-500 px-1.5 py-0.5 text-[10px] font-semibold text-ink-100 hover:bg-ink-700 disabled:cursor-not-allowed disabled:opacity-40";

/**
 * Observations panel: pick a held-out perturbation (val / calib / test) and read its measured
 * OBSERVED pseudo-bulk deltas beside PREDICTED values, gene by gene, plus the backend-computed
 * per-perturbation metrics when the API provides them (test split). Training-split perturbations
 * never show OBSERVED values: the model was fitted on them. The action buttons and row
 * double-click jump straight to OBSERVED / residual colouring in the 3D scene.
 */
export function ObservationsPanel({
  prediction,
  genes,
  evalData,
  loading,
}: {
  prediction: DecodedPrediction | null;
  genes: GeneSummary[];
  evalData: EvalMetricsResponse | null;
  loading: boolean;
}) {
  const datasetId = useAppStore((s) => s.datasetId);
  const selectedPerturbationId = useAppStore((s) => s.selectedPerturbationId);
  const selectPerturbation = useAppStore((s) => s.selectPerturbation);
  const selectedGeneId = useAppStore((s) => s.selectedGeneId);
  const selectGene = useAppStore((s) => s.selectGene);
  const focusGene = useAppStore((s) => s.focusGene);
  const mode = useAppStore((s) => s.mode);
  const setMode = useAppStore((s) => s.setMode);

  const heldOutQuery = usePerturbations(datasetId, { split: "held_out", limit: 500 });
  const heldOut = useMemo(() => heldOutQuery.data?.perturbations ?? [], [heldOutQuery.data]);
  const heldOutById = useMemo(() => new Map(heldOut.map((p) => [p.perturbation_id, p])), [heldOut]);
  const grouped = useMemo(() => {
    const map = new Map<Split, PerturbationSummary[]>();
    for (const split of SPLIT_ORDER) map.set(split, []);
    for (const p of heldOut) {
      const bucket = map.get(p.split);
      if (bucket) bucket.push(p);
    }
    for (const bucket of map.values()) bucket.sort((a, b) => b.effect_norm - a.effect_norm);
    return SPLIT_ORDER.map((split) => [split, map.get(split) ?? []] as const).filter(([, list]) => list.length > 0);
  }, [heldOut]);
  const nTest = useMemo(() => heldOut.filter((p) => p.split === "test").length, [heldOut]);
  // Prefer a test-split perturbation: the backend per-perturbation metrics cover that split.
  const firstHeldOut = useMemo(
    () => heldOut.find((p) => p.split === "test") ?? heldOut[0] ?? null,
    [heldOut],
  );

  const header = prediction?.header ?? null;
  const selectedSummary = selectedPerturbationId ? heldOutById.get(selectedPerturbationId) ?? null : null;
  const pickerValue = selectedSummary ? selectedSummary.perturbation_id : "";
  const observedAvailable = Boolean(prediction?.observed && header?.is_held_out);

  const { rows, totalObserved, vmax } = useMemo(
    () => buildObservationRows(prediction, genes, TOP_N),
    [prediction, genes],
  );

  const perPert = useMemo(() => {
    if (!evalData) return null;
    const model = evalData.metrics[evalData.headline_model];
    if (!model || !model.available) return null;
    return model.per_perturbation.find((m) => m.perturbation_id === header?.perturbation_id) ?? null;
  }, [evalData, header]);

  const colorStyle = (v: number | null) =>
    v === null || !Number.isFinite(v) ? undefined : { color: divergingCss(clamp(v / vmax, -1, 1)) };

  return (
    <div className="space-y-2 p-2.5" data-testid="observations-panel">
      <SectionTitle
        right={<span className="font-mono text-[10px] text-ink-400">{heldOut.length} held-out</span>}
      >
        Observations · measured OBSERVED data
      </SectionTitle>

      {heldOutQuery.isLoading ? <Spinner label="Loading held-out perturbations…" /> : null}
      {heldOutQuery.error ? (
        <ErrorBox
          title="Held-out perturbations failed to load"
          error={heldOutQuery.error}
          onRetry={() => void heldOutQuery.refetch()}
        />
      ) : null}

      {!heldOutQuery.isLoading && !heldOutQuery.error ? (
        <div className="space-y-1">
          <label
            htmlFor="observation-picker"
            className="block text-[10px] font-semibold uppercase tracking-[0.12em] text-ink-400"
          >
            Pick a held-out perturbation
          </label>
          <select
            id="observation-picker"
            data-testid="observation-picker"
            value={pickerValue}
            onChange={(e) => {
              if (e.target.value) selectPerturbation(e.target.value);
            }}
            className="w-full"
          >
            <option value="">
              {selectedPerturbationId
                ? "Current selection has no OBSERVED (not held-out) — pick a held-out perturbation…"
                : "Select a held-out perturbation…"}
            </option>
            {grouped.map(([split, list]) => (
              <optgroup key={split} label={`${split} · ${list.length} with OBSERVED`}>
                {list.map((p) => (
                  <option key={p.perturbation_id} value={p.perturbation_id}>
                    {p.target_symbol} · {p.perturbation_id}
                    {p.is_hit ? " · hit" : ""} · |Δ| {fmtNum(p.effect_norm, 2)}
                  </option>
                ))}
              </optgroup>
            ))}
          </select>
          <div className="text-[10px] leading-snug text-ink-400">
            Held-out perturbations (val / calib / test) carry measured OBSERVED pseudo-bulk deltas.{" "}
            {TRAIN_SPLIT_NOTE}
          </div>
        </div>
      ) : null}

      {!selectedPerturbationId ? (
        <div
          className="rounded border border-ink-600 bg-ink-950/50 p-2.5 text-[11px] leading-snug text-ink-300"
          data-testid="observations-empty"
        >
          <div className="mb-1 flex items-center gap-1.5">
            <Chip kind="observed" title={OBSERVED_DISCLAIMER}>
              OBSERVED
            </Chip>
            <Chip kind="predicted" title={PREDICTED_DISCLAIMER}>
              PREDICTED
            </Chip>
          </div>
          Pick a held-out perturbation above to see measured OBSERVED values next to PREDICTED values gene by gene
          and jump to the observed field in the 3D scene.
          {firstHeldOut ? (
            <div className="mt-1.5">
              <button
                type="button"
                data-testid="use-first-heldout"
                className={ACTION_BUTTON}
                onClick={() => selectPerturbation(firstHeldOut.perturbation_id)}
              >
                Use {firstHeldOut.target_symbol} ({firstHeldOut.split})
              </button>
            </div>
          ) : null}
        </div>
      ) : loading ? (
        <Spinner label="Decoding prediction bundle…" />
      ) : prediction && header && !observedAvailable ? (
        <div
          className="rounded border border-ink-600 bg-ink-950/50 p-2.5 text-[11px] leading-snug text-ink-300"
          data-testid="observations-train-unavailable"
        >
          <div className="mb-1 flex items-center gap-1.5">
            <Chip kind="predicted" title={PREDICTED_DISCLAIMER}>
              PREDICTED only
            </Chip>
            <Chip kind="neutral">OBSERVED unavailable</Chip>
          </div>
          This perturbation is in the <span className="font-mono">{header.split}</span> split. {TRAIN_SPLIT_NOTE}
          {firstHeldOut ? (
            <div className="mt-1.5">
              <button
                type="button"
                data-testid="observations-pick-heldout"
                className={ACTION_BUTTON}
                onClick={() => selectPerturbation(firstHeldOut.perturbation_id)}
              >
                Pick {firstHeldOut.target_symbol} ({firstHeldOut.split})
              </button>
            </div>
          ) : null}
        </div>
      ) : prediction && header && observedAvailable ? (
        <div className="space-y-2.5" data-testid="observations-detail">
          {/* ------------------------------------------------ selected observation */}
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="font-mono text-sm font-bold text-ink-100" data-testid="observation-perturbation">
              {header.target_symbol}
            </span>
            <span className="text-[10px] text-ink-400">{header.perturbation_id}</span>
            <Chip
              kind={SPLIT_KIND[header.split]}
              title="Split: splits are by perturbation; no target appears across splits"
            >
              {header.split}
            </Chip>
            {selectedSummary?.is_hit ? (
              <Chip kind="danger" title="Hit: large observed effect size">
                hit
              </Chip>
            ) : null}
            <Chip kind="observed" title={OBSERVED_DISCLAIMER}>
              OBSERVED available
            </Chip>
          </div>

          {/* ------------------------------------------------ jump to 3D scene */}
          <div className="vcell-panel flex flex-wrap items-center gap-1.5 rounded-lg p-1.5" data-testid="observation-scene-actions">
            <span className="text-[10px] font-semibold uppercase tracking-[0.12em] text-ink-400">3D scene</span>
            {SCENE_MODES.map((m) => {
              const enabled = Boolean(header.mode_availability[m.id]);
              const active = mode === m.id;
              return (
                <button
                  key={m.id}
                  type="button"
                  data-testid={`obs-scene-${m.id}`}
                  disabled={!enabled}
                  title={m.title}
                  onClick={() => setMode(m.id)}
                  className={`rounded px-2 py-0.5 text-[10px] font-semibold transition-colors ${
                    active
                      ? "bg-accent-predicted/25 text-ink-100 ring-1 ring-accent-predicted"
                      : enabled
                        ? "text-ink-200 hover:bg-ink-700"
                        : "cursor-not-allowed text-ink-500"
                  }`}
                >
                  {m.label}
                </button>
              );
            })}
            <span className="ml-auto text-[10px] text-ink-400">
              viewport: <span className="font-mono text-ink-200">{mode}</span>
            </span>
          </div>

          {/* ------------------------------------------------ target OBSERVED vs PREDICTED */}
          <div className="grid grid-cols-2 gap-1.5" data-testid="observation-target-compare">
            <div className="rounded border border-ink-700 bg-ink-950/40 p-1.5">
              <Chip kind="observed" title={OBSERVED_DISCLAIMER}>
                OBSERVED target Δ
              </Chip>
              <div className="mt-0.5 font-mono text-base font-semibold text-ink-100" data-testid="obs-target-observed">
                {fmtSigned(header.target_observed_delta, 3)}
              </div>
            </div>
            <div className="rounded border border-ink-700 bg-ink-950/40 p-1.5">
              <Chip kind="predicted" title={PREDICTED_DISCLAIMER}>
                PREDICTED target Δ
              </Chip>
              <div className="mt-0.5 font-mono text-base font-semibold text-ink-100" data-testid="obs-target-predicted">
                {fmtSigned(header.target_predicted_delta, 3)}
              </div>
            </div>
          </div>
          <div className="flex flex-wrap justify-between gap-2 font-mono text-[10px] text-ink-400">
            <span>
              OBSERVED effect norm |Δ|{" "}
              <span className="text-ink-200">{fmtNum(selectedSummary?.effect_norm ?? null, 3)}</span>
            </span>
            <span>
              PREDICTED effect norm <span className="text-ink-200">{fmtNum(header.predicted_effect_norm, 3)}</span>
            </span>
          </div>

          {/* ------------------------------------------------ backend metrics */}
          {perPert ? (
            <div data-testid="observation-metrics">
              <SectionTitle
                right={
                  <span className="font-mono text-[10px] text-ink-400">
                    {evalData?.headline_model} · {header.split} split
                  </span>
                }
              >
                Per-perturbation metrics · backend-computed
              </SectionTitle>
              <table className="vcell-table rounded border border-ink-600">
                <tbody>
                  <tr>
                    <td>OBSERVED effect norm |Δ|</td>
                    <td className="text-right font-mono" data-testid="obs-metric-effect-norm">
                      {fmtNum(perPert.effect_norm, 3)}
                    </td>
                  </tr>
                  <tr>
                    <td>Pearson@top100 (OBSERVED vs PREDICTED)</td>
                    <td className="text-right font-mono" data-testid="obs-metric-pearson-top100">
                      {fmtNum(perPert.pearson_top100, 3)}
                    </td>
                  </tr>
                  <tr>
                    <td>Pearson@top500</td>
                    <td className="text-right font-mono">{fmtNum(perPert.pearson_top500, 3)}</td>
                  </tr>
                  <tr>
                    <td>Direction concordance</td>
                    <td className="text-right font-mono">{fmtNum(perPert.direction_concordance, 2)}</td>
                  </tr>
                  <tr>
                    <td title={INTERVAL_NOTE}>90% interval coverage (calibrated)</td>
                    <td className="text-right font-mono">{fmtPct(perPert.coverage_90, 1)}</td>
                  </tr>
                  <tr>
                    <td>Retrieval rank of target</td>
                    <td className="text-right font-mono">{perPert.retrieval_rank}</td>
                  </tr>
                  <tr>
                    <td>Target Δ · PREDICTED vs OBSERVED</td>
                    <td className="text-right font-mono">
                      <span className="text-accent-predicted">{fmtSigned(perPert.target_pred, 3)}</span>
                      <span className="text-ink-400"> / </span>
                      <span className="text-accent-observed">{fmtSigned(perPert.target_obs, 3)}</span>
                    </td>
                  </tr>
                </tbody>
              </table>
              <div className="mt-1 text-[10px] leading-snug text-ink-400">
                Values from GET /eval/metrics for the headline model; split-level 95% bootstrap CIs and baselines
                are in the Metrics tab.
              </div>
            </div>
          ) : (
            <div
              className="rounded border border-ink-600 bg-ink-950/50 p-2 text-[10px] leading-snug text-ink-400"
              data-testid="observation-metrics-note"
            >
              Backend per-perturbation metrics are computed on the held-out{" "}
              <span className="font-mono">test</span> split only ({nTest} perturbations). This perturbation is in{" "}
              <span className="font-mono">{header.split}</span>: gene-level OBSERVED vs PREDICTED values are shown
              below, and split-level metrics (with baselines and CIs) are in the Metrics tab.
            </div>
          )}

          {/* ------------------------------------------------ observed genes table */}
          <div data-testid="observation-genes">
            <SectionTitle
              right={
                <span className="font-mono text-[10px] text-ink-400">
                  top {rows.length} / {totalObserved} · ranked by |OBSERVED Δ|
                </span>
              }
            >
              Observed vs predicted genes
            </SectionTitle>
            <div className="vcell-scroll max-h-[380px] overflow-auto rounded border border-ink-600">
              <table className="vcell-table min-w-[360px]" data-testid="observation-gene-table">
                <thead>
                  <tr>
                    <th>Gene</th>
                    <th className="text-right" title={OBSERVED_DISCLAIMER}>
                      <span className="text-accent-observed">OBS</span>
                    </th>
                    <th className="text-right" title={PREDICTED_DISCLAIMER}>
                      <span className="text-accent-predicted">PRED</span>
                    </th>
                    <th className="text-right" title="PREDICTED − OBSERVED residual">
                      PRED − OBS
                    </th>
                    <th
                      className="text-right"
                      title={`✓ = OBSERVED falls inside PREDICTED mean ± ${Z90.toFixed(3)} × calibrated SD`}
                    >
                      in 90% CI
                    </th>
                    <th className="text-right" title="PREDICTED calibrated SD (conformal-multiplicative, calibration split only)">
                      SD cal.
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((r) => {
                    const selected = r.geneId === selectedGeneId;
                    return (
                      <tr
                        key={r.geneId}
                        data-testid={`obs-row-${r.symbol}`}
                        onClick={() => selectGene(r.geneId)}
                        onDoubleClick={() => {
                          focusGene(r.geneId);
                          if (header.mode_availability.observed) setMode("observed");
                        }}
                        className={`cursor-pointer ${selected ? "bg-accent-observed/15" : ""}`}
                        title="Click to select the gene; double-click to fly to it and view OBSERVED in 3D"
                      >
                        <td className="font-mono text-ink-100">{r.symbol}</td>
                        <td className="text-right font-mono" style={colorStyle(r.observed)}>
                          {fmtSigned(r.observed, 2)}
                        </td>
                        <td className="text-right font-mono" style={colorStyle(r.predicted)}>
                          {fmtSigned(r.predicted, 2)}
                        </td>
                        <td className="text-right font-mono" style={colorStyle(r.residual)}>
                          {fmtSigned(r.residual, 2)}
                        </td>
                        <td className="text-right font-mono">
                          {r.covered90 ? (
                            <span className="text-accent-observed">✓</span>
                          ) : (
                            <span className="text-ink-500">—</span>
                          )}
                        </td>
                        <td className="text-right font-mono text-ink-400">{fmtNum(r.sdCal, 2)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <div className="mt-1.5 flex flex-wrap items-center gap-1.5 text-[10px] leading-snug text-ink-400">
              <Chip kind="observed">OBSERVED</Chip>
              <Chip kind="predicted">PREDICTED</Chip>
              <span>
                OBSERVED = measured pseudo-bulk standardized delta ({header.split} split). {INTERVAL_NOTE} Cells
                are colored by signed Δ; click a row to select the gene, double-click to fly to it in OBSERVED
                mode.
              </span>
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}
