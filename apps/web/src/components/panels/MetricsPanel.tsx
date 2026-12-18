import type { CI, EvalMetricsResponse, ModelMetrics } from "@vcell/contracts";
import { fmtCI, fmtNum, fmtPct } from "../../lib/format";
import { INTERVAL_NOTE } from "../../lib/methods";
import { Chip, SectionTitle } from "../common";
import { HeadlineSummary } from "./BaselineFailureBanner";

const MODEL_ORDER = [
  "ensemble-v1",
  "baseline_mean",
  "baseline_ridge",
  "baseline_knn",
  "baseline_gears",
];
const QUARTILES = ["Q1", "Q2", "Q3", "Q4"] as const;

function orderedModelIds(data: EvalMetricsResponse): string[] {
  const ids = Object.keys(data.metrics);
  const head = ids.filter((id) => id === data.headline_model);
  const known = MODEL_ORDER.filter((id) => id !== data.headline_model && ids.includes(id));
  const rest = ids.filter((id) => id !== data.headline_model && !MODEL_ORDER.includes(id));
  return [...head, ...known, ...rest];
}

function MetricCell({ ci, kind = "num", digits = 3 }: { ci: CI; kind?: "num" | "pct"; digits?: number }) {
  const f = kind === "pct" ? (v: number) => fmtPct(v, 1) : (v: number) => fmtNum(v, digits);
  return (
    <td className="text-right font-mono">
      <div className="text-ink-100">{f(ci.mean)}</div>
      <div className="text-[9px] text-ink-400">
        [{f(ci.ci_low)}, {f(ci.ci_high)}]
      </div>
    </td>
  );
}

function ModelRow({ m, headline, chance1, chance5 }: { m: ModelMetrics; headline: boolean; chance1: number; chance5: number }) {
  return (
    <tr className={headline ? "bg-accent-predicted/10" : undefined} data-testid={`metrics-row-${m.model_id}`}>
      <td>
        <div className="flex items-center gap-1">
          <span className={headline ? "font-semibold text-ink-100" : "text-ink-200"}>{m.label}</span>
          {headline ? (
            <Chip kind="predicted">headline</Chip>
          ) : (
            <Chip kind="baseline">baseline</Chip>
          )}
        </div>
        <div className="text-[9px] text-ink-400">
          {m.model_id} · n={m.n_heldout} · chance@1 {fmtPct(chance1, 1)} · chance@5 {fmtPct(chance5, 1)}
        </div>
      </td>
      {m.available ? (
        <>
          <MetricCell ci={m.pearson_top100} />
          <MetricCell ci={m.pearson_top500} />
          <MetricCell ci={m.recall_at_1} kind="pct" />
          <MetricCell ci={m.recall_at_5} kind="pct" />
          <MetricCell ci={m.direction_concordance} />
          <MetricCell ci={m.target_check} />
          <MetricCell ci={m.coverage_90_raw} kind="pct" />
          <MetricCell ci={m.coverage_90_calibrated} kind="pct" />
        </>
      ) : (
        <td colSpan={8} className="text-center text-[10px] text-ink-400">
          not available (adapter not installed in this environment)
        </td>
      )}
    </tr>
  );
}

/**
 * Metric display layer (T4.4): every number comes from GET /eval/metrics (backend-computed,
 * bootstrap 95% CIs), with baseline rows on identical splits, chance-retrieval annotations,
 * interval coverage before/after calibration, and the effect-size quartile table.
 */
export function MetricsPanel({ data }: { data: EvalMetricsResponse }) {
  const headline = data.metrics[data.headline_model];
  const modelIds = orderedModelIds(data);
  const quartileModelIds = [data.headline_model, "baseline_mean", "baseline_ridge"].filter((id) =>
    Boolean(data.metrics[id]),
  );
  const calEntries = Object.entries(data.calibration ?? {}).filter(
    ([, v]) => v === null || typeof v !== "object",
  ) as [string, string | number | boolean | null][];

  if (!headline) {
    return (
      <div className="p-3 text-[11px] text-ink-400" data-testid="metrics-panel">
        No metrics found for headline model <span className="font-mono">{data.headline_model}</span>.
      </div>
    );
  }

  return (
    <div className="space-y-3 p-2.5" data-testid="metrics-panel">
      <div>
        <SectionTitle
          right={
            <Chip kind={data.beats_baselines ? "observed" : "danger"}>
              beats_baselines: {String(data.beats_baselines)}
            </Chip>
          }
        >
          Held-out comparison · backend-evaluated
        </SectionTitle>
        <HeadlineSummary data={data} />
      </div>

      <div>
        <SectionTitle>Headline vs baselines (95% bootstrap CIs)</SectionTitle>
        <div className="vcell-scroll overflow-x-auto rounded border border-ink-600">
          <table className="vcell-table min-w-[760px]" data-testid="metrics-table">
            <thead>
              <tr>
                <th>Model</th>
                <th className="text-right">Pearson@100</th>
                <th className="text-right">Pearson@500</th>
                <th className="text-right">Recall@1</th>
                <th className="text-right">Recall@5</th>
                <th className="text-right">Direction conc.</th>
                <th className="text-right">Target check</th>
                <th className="text-right">Cov90 raw</th>
                <th className="text-right">Cov90 cal.</th>
              </tr>
            </thead>
            <tbody>
              {modelIds.map((id) => {
                const m = data.metrics[id];
                return (
                  <ModelRow
                    key={id}
                    m={m}
                    headline={id === data.headline_model}
                    chance1={headline.chance_recall_at_1}
                    chance5={headline.chance_recall_at_5}
                  />
                );
              })}
            </tbody>
          </table>
        </div>
        <div className="mt-1.5 space-y-1 text-[10px] leading-snug text-ink-400">
          <div>
            Chance retrieval (uniform over the {headline.n_heldout} candidate targets): Recall@1 ={" "}
            {fmtPct(headline.chance_recall_at_1, 1)}, Recall@5 = {fmtPct(headline.chance_recall_at_5, 1)}.
          </div>
          <div>
            Target check = Pearson between PREDICTED and OBSERVED on-target reduction across held-out perturbations.
            Headline mean on-target reduction: PREDICTED {fmtNum(headline.target_reduction_pred_mean, 3)} vs OBSERVED{" "}
            {fmtNum(headline.target_reduction_obs_mean, 3)}.
          </div>
          <div>
            {INTERVAL_NOTE} Coverage is the fraction of held-out entries whose OBSERVED delta falls inside the 90%
            interval: PREDICTED coverage raw {fmtCI(headline.coverage_90_raw, "pct", 1)} → calibrated{" "}
            {fmtCI(headline.coverage_90_calibrated, "pct", 1)}.
          </div>
        </div>
      </div>

      <div>
        <SectionTitle>Calibration artifact</SectionTitle>
        {calEntries.length > 0 ? (
          <div className="grid grid-cols-2 gap-x-3 gap-y-0.5 rounded border border-ink-600 bg-ink-950/40 p-1.5 font-mono text-[10px] text-ink-300">
            {calEntries.map(([k, v]) => (
              <div key={k} className="flex justify-between gap-2">
                <span className="text-ink-400">{k}</span>
                <span className="text-ink-100">{typeof v === "number" ? fmtNum(v, 4) : String(v)}</span>
              </div>
            ))}
          </div>
        ) : (
          <div className="text-[10px] text-ink-400">No calibration metadata recorded for this artifact.</div>
        )}
      </div>

      <div>
        <SectionTitle>Effect-size quartile stratification</SectionTitle>
        <div className="vcell-scroll overflow-x-auto rounded border border-ink-600">
          <table className="vcell-table min-w-[460px]" data-testid="quartile-table">
            <thead>
              <tr>
                <th>Quartile</th>
                <th>Model</th>
                <th className="text-right">n</th>
                <th className="text-right">Pearson@100 [CI]</th>
                <th className="text-right">Direction conc. [CI]</th>
              </tr>
            </thead>
            <tbody>
              {QUARTILES.flatMap((q) =>
                quartileModelIds.map((id, j) => {
                  const m = data.metrics[id];
                  const qm = m.available ? m.by_effect_quartile[q] : null;
                  return (
                    <tr key={`${q}-${id}`} data-testid={`quartile-row-${q}-${id}`}>
                      <td>{j === 0 ? q : ""}</td>
                      <td>
                        <span className={id === data.headline_model ? "font-semibold text-ink-100" : "text-ink-300"}>
                          {m.label}
                        </span>
                      </td>
                      <td className="text-right font-mono">{qm ? qm.n : "—"}</td>
                      <td className="text-right font-mono">
                        {qm ? fmtCI(qm.pearson_top100, "num", 3) : "—"}
                      </td>
                      <td className="text-right font-mono">
                        {qm ? fmtCI(qm.direction_concordance, "num", 2) : "—"}
                      </td>
                    </tr>
                  );
                }),
              )}
            </tbody>
          </table>
        </div>
        <div className="mt-1 text-[10px] text-ink-400">
          Quartiles Q1 (smallest) → Q4 (largest) stratify held-out perturbations by OBSERVED effect norm. Every
          quartile shows the headline beside the mean and ridge baselines.
        </div>
      </div>
    </div>
  );
}
