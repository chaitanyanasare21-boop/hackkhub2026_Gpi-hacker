import type { EvalMetricsResponse } from "@vcell/contracts";
import { fmtCI, fmtNum, fmtSigned } from "../../lib/format";
import { Chip } from "../common";

/**
 * Explicit baseline-failure banner. Evaluation runs in the backend only (paired-bootstrap
 * comparisons vs baselines on identical splits); this component only renders the verdict.
 */
export function BaselineFailureBanner({ data }: { data: EvalMetricsResponse }) {
  const headline = data.headline_model;

  if (data.beats_baselines && data.failing_baselines.length === 0) {
    return (
      <div
        className="flex flex-wrap items-center gap-2 rounded-md border border-accent-observed/40 bg-accent-observed/10 px-2.5 py-1.5 text-[11px] text-ink-200"
        data-testid="baseline-pass-banner"
      >
        <Chip kind="observed">Baselines beaten</Chip>
        <span>
          Headline model <span className="font-mono text-ink-100">{headline}</span> beats the mean and ridge baselines
          on held-out Pearson@top100 (paired-bootstrap 95% CIs in the Metrics tab).
        </span>
      </div>
    );
  }

  const failingComparisons = data.comparisons.filter((c) => c.model_id === headline && !c.improved);
  const note =
    data.failing_note && data.failing_note.trim().length > 0
      ? data.failing_note
      : "Headline model does not beat every required baseline on the held-out split.";

  return (
    <div
      className="rounded-md border border-accent-danger/60 bg-accent-danger/10 px-3 py-2 text-[11px] text-ink-100"
      role="alert"
      data-testid="baseline-failure-banner"
    >
      <div className="flex flex-wrap items-center gap-2">
        <Chip kind="danger">Baseline failure</Chip>
        <span className="font-semibold">{note}</span>
      </div>
      <div className="mt-1.5 flex flex-wrap items-center gap-1.5 text-ink-200">
        <span className="text-ink-400">Failing baselines:</span>
        {data.failing_baselines.length > 0 ? (
          data.failing_baselines.map((b) => (
            <Chip key={b} kind="danger">
              {b}
            </Chip>
          ))
        ) : (
          <span className="text-ink-400">unspecified</span>
        )}
        <span className="ml-2 text-ink-400">
          beat_mean: <span className="font-mono">{String(data.beat_mean)}</span> · beat_ridge:{" "}
          <span className="font-mono">{String(data.beat_ridge)}</span>
        </span>
      </div>
      {failingComparisons.length > 0 ? (
        <ul className="mt-1.5 space-y-0.5 font-mono text-[10px] text-ink-300">
          {failingComparisons.map((c) => (
            <li key={`${c.baseline_id}-${c.metric}`}>
              vs {c.baseline_id} · {c.metric}: Δ {fmtSigned(c.delta, 3)} [95% CI {fmtNum(c.ci_low, 3)},{" "}
              {fmtNum(c.ci_high, 3)}] — not improved
            </li>
          ))}
        </ul>
      ) : null}
      <div className="mt-1 text-[10px] text-ink-400">
        All metrics are computed in the backend from committed artifacts; the UI does not recompute headline numbers.
        {headline === "ensemble-v1" ? "" : ` Headline: ${headline}.`}
      </div>
    </div>
  );
}

export function HeadlineSummary({ data }: { data: EvalMetricsResponse }) {
  const m = data.metrics[data.headline_model];
  if (!m) return null;
  const ridge = data.metrics["baseline_ridge"];
  const mean = data.metrics["baseline_mean"];
  return (
    <div className="grid grid-cols-2 gap-1.5 text-[10px] text-ink-300" data-testid="headline-summary">
      <div className="rounded border border-ink-600 bg-ink-950/40 p-1.5">
        <div className="text-ink-400">Headline Pearson@100</div>
        <div className="font-mono text-[11px] text-ink-100">{fmtCI(m.pearson_top100, "num", 3)}</div>
      </div>
      <div className="rounded border border-ink-600 bg-ink-950/40 p-1.5">
        <div className="text-ink-400">Mean baseline Pearson@100</div>
        <div className="font-mono text-[11px] text-ink-100">
          {mean && mean.available ? fmtCI(mean.pearson_top100, "num", 3) : "unavailable"}
        </div>
      </div>
      <div className="rounded border border-ink-600 bg-ink-950/40 p-1.5">
        <div className="text-ink-400">Ridge baseline Pearson@100</div>
        <div className="font-mono text-[11px] text-ink-100">
          {ridge && ridge.available ? fmtCI(ridge.pearson_top100, "num", 3) : "unavailable"}
        </div>
      </div>
      <div className="rounded border border-ink-600 bg-ink-950/40 p-1.5">
        <div className="text-ink-400">Recall@1 (chance {fmtNum(m.chance_recall_at_1 * 100, 1)}%)</div>
        <div className="font-mono text-[11px] text-ink-100">{fmtCI(m.recall_at_1, "pct", 1)}</div>
      </div>
    </div>
  );
}
