import { useEffect, useMemo, useRef, useState } from "react";
import embed from "vega-embed";
import type {
  BlindOracleComparison,
  BlindOraclePolicyCurve,
  BlindOracleResponse,
} from "@vcell/contracts";
import { useBlindOracle } from "../api/queries";
import { useAppStore } from "../store/useAppStore";
import { fmtCI, fmtNum, fmtSigned } from "../lib/format";
import { Chip, ErrorBox, SectionTitle, Spinner, errorMessage } from "./common";

const AXIS_COLOR = "#9fb2cc";
const GRID_COLOR = "rgba(107, 132, 168, 0.18)";
const POLICY_ORDER = ["adaptive", "random", "linear"] as const;
const POLICY_COLORS: Record<string, string> = {
  adaptive: "#4fe0c4",
  random: "#f2a33a",
  linear: "#8b7bff",
};
const FALLBACK_COLORS = ["#ff8a94", "#c8d5e6"];
const SHORT_LABELS: Record<string, string> = {
  adaptive: "Adaptive (V-optimal)",
  random: "Random (baseline)",
  linear: "Linear greedy",
};
const CELL_LINE_OPTIONS = ["K562", "RPE1"] as const;
const BTN =
  "rounded border border-ink-500 px-2 py-0.5 text-[11px] font-semibold text-ink-100 hover:bg-ink-700 disabled:cursor-not-allowed disabled:opacity-40";
const PRIMARY_BTN =
  "rounded bg-accent-predicted/30 px-2.5 py-1 text-[11px] font-semibold text-ink-100 ring-1 ring-accent-predicted/60 hover:bg-accent-predicted/40 disabled:cursor-not-allowed disabled:opacity-40";

function orderedPolicies(curves: Record<string, BlindOraclePolicyCurve>): BlindOraclePolicyCurve[] {
  const known = POLICY_ORDER.flatMap((p) => (curves[p] ? [curves[p]] : []));
  const rest = Object.values(curves).filter(
    (c) => !(POLICY_ORDER as readonly string[]).includes(c.policy),
  );
  return [...known, ...rest];
}

interface ChartSeries {
  policy: string;
  label: string;
  mean: number[];
  ci_low: number[];
  ci_high: number[];
}

/** Line + shaded 95% CI band chart (rounds on x) rendered with vega-embed. */
function OracleChart({
  series,
  xValues,
  xTitle,
  yTitle,
  dataTestId,
  zeroRule,
  yZero,
}: {
  series: ChartSeries[];
  xValues: number[];
  xTitle: string;
  yTitle: string;
  dataTestId: string;
  zeroRule?: boolean;
  yZero?: boolean;
}) {
  const chartRef = useRef<HTMLDivElement>(null);
  const [chartError, setChartError] = useState<string | null>(null);

  const rows = useMemo(() => {
    const out: {
      policy: string;
      policy_label: string;
      x: number;
      mean: number;
      ci_low: number;
      ci_high: number;
    }[] = [];
    for (const s of series) {
      const n = Math.min(xValues.length, s.mean.length, s.ci_low.length, s.ci_high.length);
      for (let i = 0; i < n; i += 1) {
        out.push({
          policy: s.policy,
          policy_label: s.label,
          x: xValues[i],
          mean: s.mean[i],
          ci_low: s.ci_low[i],
          ci_high: s.ci_high[i],
        });
      }
    }
    return out;
  }, [series, xValues]);

  const labels = useMemo(() => series.map((s) => s.label), [series]);
  const ranges = useMemo(
    () => series.map((s, i) => POLICY_COLORS[s.policy] ?? FALLBACK_COLORS[i % FALLBACK_COLORS.length]),
    [series],
  );
  const xMin = xValues.length > 0 ? xValues[0] : 0;
  const xMax = xValues.length > 0 ? xValues[xValues.length - 1] : 10;
  const yMax = useMemo(() => {
    let m = yZero ? 0.05 : -Infinity;
    for (const r of rows) m = Math.max(m, r.mean, r.ci_high);
    return Number.isFinite(m) ? m * 1.08 : 1;
  }, [rows, yZero]);

  const spec = useMemo(() => {
    const xScale = { domain: [xMin, Math.max(xMax, xMin + 1)], nice: false, zero: false };
    const yScale = yZero
      ? { domain: [0, yMax], nice: false, zero: true }
      : { domain: [Math.min(0, ...rows.map((r) => r.ci_low)) * 1.01, yMax], nice: false, zero: false };
    const color = {
      field: "policy_label",
      type: "nominal",
      scale: { domain: labels, range: ranges },
      legend: {
        title: null,
        labelColor: AXIS_COLOR,
        orient: "bottom",
        direction: "horizontal",
        columns: 3,
        symbolType: "stroke",
        symbolStrokeWidth: 3,
        labelFontSize: 10,
        labelLimit: 160,
      },
    };
    const layer: Record<string, unknown>[] = [
      {
        mark: { type: "area", opacity: 0.16, line: false },
        encoding: {
          x: { field: "x", type: "quantitative", axis: null, scale: xScale },
          y: { field: "ci_low", type: "quantitative", scale: yScale, axis: null },
          y2: { field: "ci_high" },
          color,
        },
      },
      {
        mark: { type: "line", strokeWidth: 2, point: { filled: true, size: 22 } },
        encoding: {
          x: {
            field: "x",
            type: "quantitative",
            title: xTitle,
            scale: xScale,
            axis: {
              labelColor: AXIS_COLOR,
              titleColor: AXIS_COLOR,
              gridColor: GRID_COLOR,
              tickColor: AXIS_COLOR,
              tickMinStep: 1,
              format: "d",
            },
          },
          y: {
            field: "mean",
            type: "quantitative",
            title: yTitle,
            scale: yScale,
            axis: {
              labelColor: AXIS_COLOR,
              titleColor: AXIS_COLOR,
              gridColor: GRID_COLOR,
              tickColor: AXIS_COLOR,
            },
          },
          color,
          order: { field: "x", type: "quantitative" },
          tooltip: [
            { field: "policy_label", type: "nominal", title: "policy" },
            { field: "x", type: "quantitative", title: "round", format: "d" },
            { field: "mean", type: "quantitative", title: "mean", format: ".3f" },
            { field: "ci_low", type: "quantitative", title: "ci low", format: ".3f" },
            { field: "ci_high", type: "quantitative", title: "ci high", format: ".3f" },
          ],
        },
      },
    ];
    if (zeroRule) {
      layer.unshift({
        mark: { type: "rule", color: "rgba(159, 178, 204, 0.45)", strokeDash: [4, 3] },
        encoding: { y: { datum: 0 } },
      });
    }
    return {
      $schema: "https://vega.github.io/schema/vega-lite/v5.json",
      width: 520,
      height: 200,
      background: "transparent",
      data: { values: rows },
      layer,
      resolve: { scale: { y: "shared" } },
      config: {
        view: { stroke: null },
        axis: { domainColor: AXIS_COLOR, titleFontSize: 10, labelFontSize: 9, titlePadding: 6 },
        legend: { padding: 2 },
      },
    };
  }, [rows, labels, ranges, xTitle, yTitle, xMin, xMax, yMax, yZero, zeroRule]);

  useEffect(() => {
    const el = chartRef.current;
    if (!el || rows.length === 0) return;
    let cancelled = false;
    let result: Awaited<ReturnType<typeof embed>> | null = null;
    setChartError(null);
    embed(el, spec as unknown as Parameters<typeof embed>[1], { actions: false, renderer: "canvas" })
      .then((res) => {
        if (cancelled) res.finalize();
        else result = res;
      })
      .catch((err: unknown) => {
        if (!cancelled) setChartError(err instanceof Error ? err.message : String(err));
      });
    return () => {
      cancelled = true;
      if (result) result.finalize();
      el.innerHTML = "";
    };
  }, [spec, rows.length]);

  return (
    <div className="rounded border border-ink-600 bg-[#070b14] p-1" data-testid={dataTestId}>
      <div ref={chartRef} className="w-full" />
      {chartError ? (
        <div className="p-2 text-[10px] text-accent-danger">Chart failed to render: {chartError}</div>
      ) : null}
    </div>
  );
}

function scalarComparison(
  comparisons: BlindOracleComparison[],
  policy: string,
  baseline: string,
): BlindOracleComparison | null {
  return (
    comparisons.find(
      (c) => c.policy === policy && c.baseline === baseline && c.metric === "alc_auc_pearson_top100",
    ) ?? null
  );
}

function PassChip({ pass, label }: { pass: boolean; label: string }) {
  return (
    <Chip kind={pass ? "observed" : "danger"} title={`${label}: ${pass ? "PASS" : "FAIL"}`}>
      {label} {pass ? "PASS" : "FAIL"}
    </Chip>
  );
}

function OracleResultView({ result }: { result: BlindOracleResponse }) {
  const policies = useMemo(() => orderedPolicies(result.curves), [result]);
  const rounds = policies[0]?.rounds ?? [];
  const verdict = result.verdict;
  const oracle = result.oracle;

  const learningSeries: ChartSeries[] = policies.map((p) => ({
    policy: p.policy,
    label: SHORT_LABELS[p.policy] ?? p.label,
    mean: p.pearson_top100.mean,
    ci_low: p.pearson_top100.ci_low,
    ci_high: p.pearson_top100.ci_high,
  }));
  const uncertaintySeries: ChartSeries[] = policies.map((p) => ({
    policy: p.policy,
    label: SHORT_LABELS[p.policy] ?? p.label,
    mean: p.uncertainty_error_spearman_by_round.mean,
    ci_low: p.uncertainty_error_spearman_by_round.ci_low,
    ci_high: p.uncertainty_error_spearman_by_round.ci_high,
  }));

  const scalarComparisons = result.comparisons.filter((c) => c.metric === "alc_auc_pearson_top100");
  const adaptVsRandom = scalarComparison(result.comparisons, "adaptive", "random");
  const adaptVsLinear = scalarComparison(result.comparisons, "adaptive", "linear");
  const adaptive = result.curves["adaptive"];
  const unc = adaptive?.uncertainty_final.unc_vs_rmse ?? null;
  const uncAlt = adaptive?.uncertainty_final.unc_vs_top100_error ?? null;
  const wins = verdict.checks.beats_random_rounds ?? [];
  const finalRounds = rounds.length > 0 ? rounds[rounds.length - 1] : Number(oracle.rounds ?? 10);

  return (
    <div className="space-y-3" data-testid="oracle-result">
      <div className="rounded border border-ink-600 bg-ink-950/40 p-2 text-[11px]" data-testid="oracle-summary">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="font-semibold text-ink-100">Blind oracle</span>
          <Chip kind="predicted" title="Synthetic cell-line-context oracle; not real K562/RPE1 measurements">
            {String(oracle.cell_line)}
          </Chip>
          <Chip kind="neutral" title={`Blind seeds: ${oracle.blind_seeds.join(", ")}`}>
            blind seed {String(oracle.blind_seed)}
          </Chip>
          <Chip kind="neutral">{Number(oracle.n_seeds)} paired seed(s)</Chip>
          <Chip kind="warning" title={oracle.note}>
            SYNTHETIC ORACLE
          </Chip>
          <PassChip pass={verdict.stage2_pass} label="Stage 2 ALC-AUC" />
          <PassChip pass={verdict.uncertainty_pass} label="Uncertainty" />
          <PassChip pass={verdict.pass} label="Overall" />
          <span className="ml-auto text-[10px] text-ink-400">runtime {fmtNum(result.runtime_sec, 1)}s</span>
        </div>
        <div className="mt-1 text-[10px] leading-snug text-ink-400">
          {String(oracle.n_genes)} genes · {String(oracle.n_perturbations)} perturbations ·{" "}
          {String(oracle.n_probe)} held-out probe (never acquired) · {String(oracle.n_init)} initial observed ·{" "}
          {Number(oracle.rounds)} rounds × batch {Number(oracle.batch_size)} · surrogate ridge α={" "}
          {String(oracle.alpha ?? "—")}. {String(oracle.note)}
        </div>
        {!verdict.pass ? (
          <div className="mt-1 text-[10px] font-semibold text-accent-danger" data-testid="oracle-fail-note">
            {!verdict.stage2_pass
              ? "Stage 2 FAILED: adaptive ALC-AUC did not strictly beat uniform random with a 95% CI excluding 0 on this blind seed. "
              : ""}
            {!verdict.uncertainty_pass
              ? "Uncertainty tracking FAILED: predicted uncertainty does not track OOD error with a positive 95% CI on this blind seed."
              : ""}
          </div>
        ) : null}
      </div>

      <div className="flex flex-wrap gap-3">
        <div className="min-w-0 flex-1" data-testid="oracle-learning-section">
          <SectionTitle right={<span className="text-[10px] text-ink-400">rounds 1–{finalRounds} vs baselines</span>}>
            Learning curve · unseen probe Pearson@top100
          </SectionTitle>
          <OracleChart
            series={learningSeries}
            xValues={rounds}
            xTitle={`round (batch b=${Number(oracle.batch_size)}, initial ${String(oracle.n_init)} observed)`}
            yTitle="probe Pearson@top100"
            dataTestId="oracle-learning-chart"
            yZero
          />
          <div className="mt-1 text-[10px] leading-snug text-ink-400">
            Round 0 = initial observed set only; each round acquires b={Number(oracle.batch_size)} hidden
            candidates from the adaptive / random / linear policy, reveals them, then refits the surrogate.
            Score = mean per-probe Pearson over top-100 |observed Δ| genes on the {String(oracle.n_probe)}{" "}
            held-out probe perturbations. Line = mean across paired blind seeds; band = 95% bootstrap CI.
          </div>
        </div>
        <div className="min-w-0 flex-1" data-testid="oracle-uncertainty-section">
          <SectionTitle right={<span className="text-[10px] text-ink-400">Spearman(uncertainty, OOD error)</span>}>
            Uncertainty calibration by round
          </SectionTitle>
          <OracleChart
            series={uncertaintySeries}
            xValues={rounds}
            xTitle="round"
            yTitle="Spearman(RMS posterior SD, probe RMSE)"
            dataTestId="oracle-uncertainty-chart"
            zeroRule
          />
          <div className="mt-1 text-[10px] leading-snug text-ink-400">
            Per round, for the {String(oracle.n_probe)} unseen probe perturbations: per-probe RMS posterior SD
            vs per-probe RMSE. Positive rank correlation means higher predicted uncertainty tracks higher actual
            out-of-distribution error.
          </div>
        </div>
      </div>

      <div className="grid gap-3 lg:grid-cols-2">
        <div data-testid="oracle-alc-section">
          <SectionTitle>ALC-AUC over rounds 1–{finalRounds} (mean of probe Pearson@top100)</SectionTitle>
          <table className="vcell-table" data-testid="oracle-policy-table">
            <thead>
              <tr>
                <th>Policy</th>
                <th className="text-right">ALC-AUC Pearson@top100</th>
                <th className="text-right">ALC MAE (rounds 1–{finalRounds})</th>
                <th className="text-right">Coverage@90 (final)</th>
              </tr>
            </thead>
            <tbody>
              {policies.map((p) => {
                const cov = p.coverage_90_total_by_round;
                const last = cov.mean.length > 0 ? cov.mean.length - 1 : 0;
                return (
                  <tr key={p.policy} data-testid={`oracle-policy-row-${p.policy}`}>
                    <td>
                      <div className="flex items-center gap-1">
                        <span
                          className="inline-block h-2 w-2 rounded-full"
                          style={{ background: POLICY_COLORS[p.policy] ?? "#c8d5e6" }}
                        />
                        <span className={p.policy === "random" ? "text-ink-200" : "font-semibold text-ink-100"}>
                          {SHORT_LABELS[p.policy] ?? p.label}
                        </span>
                        {p.policy === "random" ? <Chip kind="baseline">baseline</Chip> : null}
                        {p.policy === "adaptive" ? <Chip kind="predicted">policy</Chip> : null}
                      </div>
                    </td>
                    <td className="text-right font-mono">{fmtCI(p.alc_auc_pearson_top100, "num", 4)}</td>
                    <td className="text-right font-mono">{fmtCI(p.alc_auc_mae, "num", 4)}</td>
                    <td className="text-right font-mono">
                      {fmtNum(cov.mean[last], 3)} [{fmtNum(cov.ci_low[last], 3)}, {fmtNum(cov.ci_high[last], 3)}]
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>

          <div className="mt-1.5 space-y-1">
            {scalarComparisons.map((c) => (
              <div
                key={`${c.policy}-${c.baseline}`}
                data-testid={`oracle-comparison-${c.policy}-${c.baseline}`}
                className={`flex flex-wrap items-center justify-between gap-x-2 rounded border px-1.5 py-0.5 font-mono text-[10px] ${
                  c.improved ? "border-accent-observed/40 text-ink-200" : "border-accent-danger/50 text-accent-danger"
                }`}
              >
                <span>
                  {c.policy} vs {c.baseline} · ALC-AUC
                </span>
                <span>
                  Δ {fmtSigned(c.delta ?? 0, 4)} [95% CI {fmtNum(c.ci_low ?? 0, 4)}, {fmtNum(c.ci_high ?? 0, 4)}] ·{" "}
                  {c.improved ? "improved (CI > 0)" : "not improved"}
                </span>
              </div>
            ))}
          </div>
          <div className="mt-1.5 text-[10px] leading-snug text-ink-400" data-testid="oracle-round-wins">
            Adaptive beats uniform random on {wins.length}/{finalRounds} rounds (rounds {wins.join(", ") || "none"}
            ).{" "}
            {adaptVsRandom && adaptVsLinear
              ? `A−R Δ ${fmtSigned(adaptVsRandom.delta ?? 0, 4)}; A−L Δ ${fmtSigned(adaptVsLinear.delta ?? 0, 4)}.`
              : ""}{" "}
            “Improved” requires the paired-seed bootstrap 95% CI of the difference to exclude 0.
          </div>
        </div>

        <div data-testid="oracle-calibration-section">
          <SectionTitle right={<PassChip pass={verdict.uncertainty_pass} label="Uncertainty" />}>
            Predicted uncertainty vs actual OOD error (final round {finalRounds})
          </SectionTitle>
          {unc ? (
            <div className="space-y-1 rounded border border-ink-600 bg-ink-950/40 p-2 text-[11px]">
              <div className="text-[10px] text-ink-400">{adaptive?.uncertainty_final.primary}</div>
              <table className="vcell-table">
                <thead>
                  <tr>
                    <th>Correlation</th>
                    <th className="text-right">Estimate</th>
                    <th className="text-right">95% bootstrap CI</th>
                    <th className="text-right">p</th>
                  </tr>
                </thead>
                <tbody>
                  <tr data-testid="oracle-unc-spearman">
                    <td>Spearman ρ (uncertainty vs RMSE)</td>
                    <td className="text-right font-mono">{fmtNum(unc.spearman, 3)}</td>
                    <td className="text-right font-mono">
                      [{fmtNum(unc.spearman_ci_low, 3)}, {fmtNum(unc.spearman_ci_high, 3)}]
                    </td>
                    <td className="text-right font-mono">{unc.spearman_p < 0.001 ? "<0.001" : fmtNum(unc.spearman_p, 4)}</td>
                  </tr>
                  <tr data-testid="oracle-unc-pearson">
                    <td>Pearson r (uncertainty vs RMSE)</td>
                    <td className="text-right font-mono">{fmtNum(unc.pearson, 3)}</td>
                    <td className="text-right font-mono">
                      [{fmtNum(unc.pearson_ci_low, 3)}, {fmtNum(unc.pearson_ci_high, 3)}]
                    </td>
                    <td className="text-right font-mono">{unc.pearson_p < 0.001 ? "<0.001" : fmtNum(unc.pearson_p, 4)}</td>
                  </tr>
                  {uncAlt ? (
                    <tr>
                      <td>Spearman ρ (uncertainty vs 1 − Pearson@top100)</td>
                      <td className="text-right font-mono">{fmtNum(uncAlt.spearman, 3)}</td>
                      <td className="text-right font-mono">
                        [{fmtNum(uncAlt.spearman_ci_low, 3)}, {fmtNum(uncAlt.spearman_ci_high, 3)}]
                      </td>
                      <td className="text-right font-mono">
                        {uncAlt.spearman_p < 0.001 ? "<0.001" : fmtNum(uncAlt.spearman_p, 4)}
                      </td>
                    </tr>
                  ) : null}
                </tbody>
              </table>
              <div className="text-[10px] leading-snug text-ink-400">
                n = {unc.n} probe perturbation evaluations (pooled across {Number(oracle.n_seeds)} paired blind
                seed(s)); per-seed Spearman:{" "}
                {(unc.per_seed_spearman ?? []).map((v) => fmtNum(v, 3)).join(", ") || "—"}. Bootstrap resamples
                probes; CI widens to include the point estimate. Positive CI lower bound is required for PASS.
              </div>
            </div>
          ) : (
            <div className="text-[11px] text-ink-400">No adaptive uncertainty record returned.</div>
          )}
          <div className="mt-1.5 text-[10px] leading-snug text-ink-400">
            Protocol: {String(oracle.protocol)}
          </div>
        </div>
      </div>
    </div>
  );
}

/**
 * Live blind-oracle panel (Stage 2): swap the hidden oracle to a fresh blind seed or switch the
 * cell-line context (K562 ↔ RPE1), run the full 10-round loop live, and compare Adaptive vs
 * Uniform Random vs Ridge-Linear on the same unseen probe perturbations.
 */
export function LiveOraclePanel() {
  const open = useAppStore((s) => s.oraclePanelOpen);
  const setOpen = useAppStore((s) => s.setOraclePanelOpen);
  const mutation = useBlindOracle();
  const [cellLine, setCellLine] = useState<string>("K562");
  const [blindSeed, setBlindSeed] = useState("2026");
  const [nSeeds, setNSeeds] = useState("3");
  const [formError, setFormError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, setOpen]);

  if (!open) return null;

  const result = mutation.data ?? null;

  const run = async () => {
    setFormError(null);
    const seed = Number(blindSeed);
    const seeds = Number(nSeeds);
    if (!Number.isInteger(seed) || seed < 0 || seed > 2_000_000_000) {
      setFormError("Blind seed must be an integer between 0 and 2,000,000,000.");
      return;
    }
    if (!Number.isInteger(seeds) || seeds < 1 || seeds > 8) {
      setFormError("Paired seeds must be an integer between 1 and 8.");
      return;
    }
    try {
      await mutation.mutateAsync({
        cell_line: cellLine,
        blind_seed: seed,
        n_seeds: seeds,
        rounds: 10,
        batch_size: 20,
      });
    } catch (err) {
      setFormError(errorMessage(err));
    }
  };

  const randomizeSeed = () => {
    setBlindSeed(String(Math.floor(Math.random() * 900000) + 1000));
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 p-3"
      data-testid="oracle-panel-overlay"
      onClick={(e) => {
        if (e.target === e.currentTarget) setOpen(false);
      }}
    >
      <div
        className="vcell-panel vcell-scroll max-h-[94vh] w-full max-w-6xl overflow-y-auto rounded-lg border border-ink-500 bg-ink-900 p-3 shadow-2xl"
        data-testid="oracle-panel"
      >
        <div className="mb-2 flex flex-wrap items-center gap-2">
          <div>
            <div className="text-sm font-bold tracking-tight text-ink-100">
              Live blind oracle · unseen-input swap
            </div>
            <div className="text-[10px] leading-snug text-ink-400">
              Synthetic cell-line-context oracle (not real K562/RPE1 measurements). A fresh blind seed or cell
              line rebuilds a brand-new unseen screen; probe perturbations are never acquired.
            </div>
          </div>
          <button
            type="button"
            data-testid="oracle-panel-close"
            className={`${BTN} ml-auto`}
            onClick={() => setOpen(false)}
          >
            Close
          </button>
        </div>

        <form
          className="mb-3 flex flex-wrap items-end gap-2 rounded border border-ink-600 bg-ink-950/40 p-2"
          data-testid="oracle-controls"
          onSubmit={(e) => {
            e.preventDefault();
            void run();
          }}
        >
          <label className="text-[10px] text-ink-400">
            Cell line
            <select
              aria-label="Oracle cell line"
              data-testid="oracle-cell-line"
              value={cellLine}
              onChange={(e) => setCellLine(e.target.value)}
              className="mt-0.5 block !bg-ink-950/70 !py-1 !text-[11px]"
            >
              {CELL_LINE_OPTIONS.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </label>
          <label className="text-[10px] text-ink-400">
            Blind seed
            <div className="mt-0.5 flex items-center gap-1">
              <input
                type="number"
                min={0}
                max={2000000000}
                step={1}
                aria-label="Blind seed"
                data-testid="oracle-blind-seed"
                value={blindSeed}
                onChange={(e) => setBlindSeed(e.target.value)}
                className="w-28 !bg-ink-950/70 !py-1 !text-[11px]"
              />
              <button type="button" data-testid="oracle-random-seed" className={BTN} onClick={randomizeSeed}>
                New seed
              </button>
            </div>
          </label>
          <label className="text-[10px] text-ink-400">
            Paired seeds
            <select
              aria-label="Paired blind seeds"
              data-testid="oracle-n-seeds"
              value={nSeeds}
              onChange={(e) => setNSeeds(e.target.value)}
              className="mt-0.5 block !bg-ink-950/70 !py-1 !text-[11px]"
            >
              <option value="1">1 (fastest)</option>
              <option value="3">3</option>
              <option value="6">6</option>
            </select>
          </label>
          <button
            type="submit"
            data-testid="oracle-run"
            className={PRIMARY_BTN}
            disabled={mutation.isPending}
          >
            {mutation.isPending ? "Running 10-round loop…" : "Swap oracle & run 10-round loop"}
          </button>
          <span className="max-w-[380px] text-[10px] leading-snug text-ink-400">
            Fixed protocol: 10 rounds × batch 20, adaptive vs uniform random vs ridge-linear on the identical
            split; ALC-AUC over rounds 1–10.
          </span>
        </form>

        {mutation.isPending ? (
          <div className="rounded border border-ink-600 bg-ink-950/40 p-4">
            <Spinner
              label={`Running 10 rounds × 3 policies × ${nSeeds} paired blind seed(s) on ${cellLine} — rebuilding the hidden screen and scoring unseen probe perturbations…`}
            />
          </div>
        ) : null}

        {formError ? (
          <div className="mb-2 text-[11px] text-accent-danger" role="alert" data-testid="oracle-form-error">
            {formError}
          </div>
        ) : null}

        {mutation.error && !mutation.isPending ? (
          <ErrorBox
            title="Blind oracle run failed"
            error={mutation.error}
            onRetry={() => void run()}
          />
        ) : null}

        {result && !mutation.isPending ? <OracleResultView result={result} /> : null}

        {!result && !mutation.isPending && !mutation.error ? (
          <div className="rounded border border-dashed border-ink-600 p-3 text-[11px] leading-relaxed text-ink-400">
            Choose a cell line (K562 or RPE1) and a blind seed, then run the loop. Each run is deterministic for
            its <span className="font-mono">(cell_line, blind_seed)</span>: replicate k uses seed + 7919·k. The
            response plots the 10-round learning curve against Uniform Random and Ridge-Linear baselines, the
            ALC-AUC verdict, and the uncertainty–OOD-error correlation.
          </div>
        ) : null}
      </div>
    </div>
  );
}
