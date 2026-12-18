import { useEffect, useMemo, useRef, useState } from "react";
import embed from "vega-embed";
import type {
  ALObservationItem,
  ALObjective,
  ALPolicy,
  ALRound,
  ALSimulationResponse,
} from "@vcell/contracts";
import {
  useALRun,
  useALRuns,
  useALSimulation,
  useCreateALRun,
  useProposeALRound,
  useSubmitObservations,
} from "../api/queries";
import { useAppStore } from "../store/useAppStore";
import { fmtCI, fmtNum, fmtSigned, fmtTime } from "../lib/format";
import { AL_RANDOM_FLOOR_NOTE, SIMULATION_NOTE } from "../lib/methods";
import { Chip, ErrorBox, SectionTitle, Spinner, errorMessage } from "./common";

const AXIS_COLOR = "#9fb2cc";
const GRID_COLOR = "rgba(107, 132, 168, 0.18)";
const FALLBACK_COLORS = ["#4fe0c4", "#ffcc4d", "#8b7bff", "#ff8a94", "#c8d5e6"];

const POLICY_COLORS: Record<string, string> = {
  default_hybrid: "#8b7bff",
  uncertainty: "#4fe0c4",
  greedy_expected_effect: "#ffcc4d",
  random: "#f2a33a",
};
const POLICY_ORDER: ALPolicy[] = ["default_hybrid", "uncertainty", "greedy_expected_effect", "random"];
const POLICIES: ALPolicy[] = ["default_hybrid", "uncertainty", "greedy_expected_effect", "random"];
const OBJECTIVES: ALObjective[] = ["find_hits", "learn_model"];
const BTN =
  "rounded border border-ink-500 px-2 py-0.5 text-[11px] font-semibold text-ink-100 hover:bg-ink-700 disabled:cursor-not-allowed disabled:opacity-40";
const PRIMARY_BTN =
  "rounded bg-accent-predicted/30 px-2 py-0.5 text-[11px] font-semibold text-ink-100 ring-1 ring-accent-predicted/60 hover:bg-accent-predicted/40 disabled:cursor-not-allowed disabled:opacity-40";

type ALMetric = "hit_recovery" | "recall_at_1";

function orderedPolicies(sim: ALSimulationResponse) {
  const known = POLICY_ORDER.flatMap((p) => sim.policies.filter((x) => x.policy === p));
  const rest = sim.policies.filter((p) => !POLICY_ORDER.includes(p.policy));
  return [...known, ...rest];
}

/** Hit-recovery / Recall@1 vs budget per policy, shaded 95% CI bands (simulation artifact). */
function SimulationChartSection({ sim }: { sim: ALSimulationResponse }) {
  const [metric, setMetric] = useState<ALMetric>("hit_recovery");
  const chartRef = useRef<HTMLDivElement>(null);
  const [chartError, setChartError] = useState<string | null>(null);

  const policies = useMemo(() => orderedPolicies(sim), [sim]);
  const colorDomain = useMemo(() => policies.map((p) => p.policy_label), [policies]);
  const colorRange = useMemo(
    () => policies.map((p, i) => POLICY_COLORS[p.policy] ?? FALLBACK_COLORS[i % FALLBACK_COLORS.length]),
    [policies],
  );

  const rows = useMemo(() => {
    const out: {
      policy: string;
      policy_label: string;
      budget: number;
      mean: number;
      ci_low: number;
      ci_high: number;
    }[] = [];
    for (const p of policies) {
      const series = metric === "hit_recovery" ? p.hit_recovery : p.recall_at_1;
      const n = Math.min(p.budget_points.length, series.length);
      for (let i = 0; i < n; i += 1) {
        const ci = series[i];
        out.push({
          policy: p.policy,
          policy_label: p.policy_label,
          budget: p.budget_points[i],
          mean: ci.mean,
          ci_low: ci.ci_low,
          ci_high: ci.ci_high,
        });
      }
    }
    return out;
  }, [policies, metric]);

  const maxBudget = useMemo(() => rows.reduce((m, r) => Math.max(m, r.budget), 0), [rows]);
  const yMax = useMemo(() => {
    let m = 0.05;
    for (const r of rows) m = Math.max(m, r.mean, r.ci_high);
    return Math.min(1, m * 1.08);
  }, [rows]);

  const spec = useMemo(() => {
    const yTitle = metric === "hit_recovery" ? "hit recovery (fraction of hits)" : "Recall@1 (true target ranked #1)";
    const yScale = { domain: [0, yMax], nice: false, zero: true };
    const xScale = { domain: [0, Math.max(1, maxBudget)], nice: false, zero: true };
    const color = {
      field: "policy_label",
      type: "nominal",
      scale: { domain: colorDomain, range: colorRange },
      legend: {
        title: null,
        labelColor: AXIS_COLOR,
        orient: "bottom",
        direction: "horizontal",
        columns: 4,
        symbolType: "stroke",
        symbolStrokeWidth: 3,
        labelFontSize: 10,
        labelLimit: 160,
      },
    };
    return {
      $schema: "https://vega.github.io/schema/vega-lite/v5.json",
      width: 436,
      height: 118,
      background: "transparent",
      data: { values: rows },
      layer: [
        {
          mark: { type: "area", opacity: 0.16, line: false },
          encoding: {
            x: { field: "budget", type: "quantitative", axis: null, scale: xScale },
            y: { field: "ci_low", type: "quantitative", scale: yScale, axis: null },
            y2: { field: "ci_high" },
            color,
          },
        },
        {
          mark: { type: "line", strokeWidth: 2, point: { filled: true, size: 26 } },
          encoding: {
            x: {
              field: "budget",
              type: "quantitative",
              title: "wet-lab budget (observations spent)",
              scale: xScale,
              axis: { labelColor: AXIS_COLOR, titleColor: AXIS_COLOR, gridColor: GRID_COLOR, tickColor: AXIS_COLOR },
            },
            y: {
              field: "mean",
              type: "quantitative",
              title: yTitle,
              scale: yScale,
              axis: { labelColor: AXIS_COLOR, titleColor: AXIS_COLOR, gridColor: GRID_COLOR, tickColor: AXIS_COLOR },
            },
            color,
            order: { field: "budget", type: "quantitative" },
            tooltip: [
              { field: "policy_label", type: "nominal", title: "policy" },
              { field: "budget", type: "quantitative", title: "budget" },
              { field: "mean", type: "quantitative", title: "mean", format: ".3f" },
              { field: "ci_low", type: "quantitative", title: "ci low", format: ".3f" },
              { field: "ci_high", type: "quantitative", title: "ci high", format: ".3f" },
            ],
          },
        },
      ],
      resolve: { scale: { y: "shared" } },
      config: {
        view: { stroke: null },
        axis: { domainColor: AXIS_COLOR, titleFontSize: 10, labelFontSize: 9, titlePadding: 6 },
        legend: { padding: 2 },
      },
    };
  }, [rows, metric, colorDomain, colorRange, maxBudget, yMax]);

  useEffect(() => {
    const el = chartRef.current;
    if (!el || rows.length === 0) return;
    let cancelled = false;
    let result: Awaited<ReturnType<typeof embed>> | null = null;
    setChartError(null);
    embed(el, spec as Parameters<typeof embed>[1], { actions: false, renderer: "canvas" })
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
    <div
      className="flex w-[470px] shrink-0 flex-col gap-1 border-r border-ink-600 p-2.5"
      data-testid="al-simulation-section"
    >
      <SectionTitle
        right={
          <select
            aria-label="Simulation metric"
            data-testid="al-metric-select"
            value={metric}
            onChange={(e) => setMetric(e.target.value as ALMetric)}
            className="!py-0.5 !text-[10px]"
          >
            <option value="hit_recovery">hit recovery</option>
            <option value="recall_at_1">Recall@1</option>
          </select>
        }
      >
        Active-learning simulation · {sim.n_seeds} paired seeds
      </SectionTitle>
      <div className="rounded border border-ink-600 bg-[#070b14] p-1" data-testid="al-simulation-chart">
        <div ref={chartRef} className="w-full" />
        {chartError ? (
          <div className="p-2 text-[10px] text-accent-danger">Chart failed to render: {chartError}</div>
        ) : null}
      </div>
      <div className="text-[10px] leading-snug text-ink-400" data-testid="al-simulation-note">
        {SIMULATION_NOTE} Line = mean; shaded band = 95% bootstrap CI. Budget {sim.budget}, batch{" "}
        {sim.batch_size}, hit = {sim.hit_definition}. {AL_RANDOM_FLOOR_NOTE}
      </div>
    </div>
  );
}

/** Policy AUCs beside the pure-random baseline, with every paired comparison spelled out. */
function PolicyComparisonSection({ sim }: { sim: ALSimulationResponse }) {
  const policies = useMemo(() => orderedPolicies(sim), [sim]);
  const surrogateText = useMemo(() => {
    const entries = Object.entries(sim.surrogate ?? {}).filter(
      ([, v]) => v === null || typeof v !== "object",
    );
    if (entries.length === 0) return "deterministic ridge-per-gene surrogate";
    return entries
      .slice(0, 4)
      .map(([k, v]) => `${k}=${String(v)}`)
      .join(" · ");
  }, [sim.surrogate]);

  return (
    <div
      className="flex w-[440px] shrink-0 flex-col gap-1 border-r border-ink-600 p-2.5"
      data-testid="al-policy-section"
    >
      <SectionTitle>AUC vs pure random (paired-seed 95% bootstrap CIs)</SectionTitle>
      <div className="vcell-scroll min-h-0 flex-1 space-y-1.5 overflow-y-auto pr-1">
        <table className="vcell-table" data-testid="al-policy-table">
          <thead>
            <tr>
              <th>Policy</th>
              <th className="text-right">AUC hit recovery</th>
              <th className="text-right">AUC Recall@1</th>
            </tr>
          </thead>
          <tbody>
            {policies.map((p) => (
              <tr key={p.policy} data-testid={`al-policy-row-${p.policy}`}>
                <td>
                  <div className="flex items-center gap-1">
                    <span className={p.policy === "random" ? "text-ink-200" : "font-semibold text-ink-100"}>
                      {p.policy_label}
                    </span>
                    {p.policy === "random" ? (
                      <Chip kind="baseline">baseline</Chip>
                    ) : (
                      <Chip kind="predicted">policy</Chip>
                    )}
                  </div>
                </td>
                <td className="text-right font-mono">{fmtCI(p.auc_hit_recovery, "num", 3)}</td>
                <td className="text-right font-mono">{fmtCI(p.auc_recall_at_1, "num", 3)}</td>
              </tr>
            ))}
          </tbody>
        </table>

        {sim.comparisons.map((c) => (
          <div
            key={`${c.policy}-${c.metric}`}
            data-testid={`al-comparison-${c.policy}-${c.metric}`}
            className={`flex flex-wrap items-center justify-between gap-x-2 rounded border px-1.5 py-0.5 font-mono text-[10px] ${
              c.improved ? "border-accent-observed/40 text-ink-200" : "border-accent-danger/50 text-accent-danger"
            }`}
          >
            <span>
              {c.policy} vs {c.baseline} · {c.metric === "auc_hit_recovery" ? "AUC hit recovery" : "AUC Recall@1"}
            </span>
            <span>
              Δ {fmtSigned(c.delta, 3)} [95% CI {fmtNum(c.ci_low, 3)}, {fmtNum(c.ci_high, 3)}] ·{" "}
              {c.improved ? "improved" : "not improved"}
            </span>
          </div>
        ))}

        <div className="text-[10px] leading-snug text-ink-400">
          Surrogate: {surrogateText}. A policy is marked “improved” only when the paired-seed 95% CI of the AUC
          difference vs pure random excludes 0; otherwise it is labeled “not improved”.
        </div>
      </div>
    </div>
  );
}

/** Live AL runs: create run, propose a batch, enter OBSERVED effect norms (append-only ledger). */
function LiveRunSection({ datasetId }: { datasetId: string | null }) {
  const activeRunId = useAppStore((s) => s.activeRunId);
  const setActiveRunId = useAppStore((s) => s.setActiveRunId);

  const runsQuery = useALRuns(datasetId);
  const runsData = runsQuery.data;
  const runs = useMemo(() => runsData ?? [], [runsData]);
  const activeQuery = useALRun(activeRunId);
  const createMutation = useCreateALRun();
  const proposeMutation = useProposeALRound();
  const submitMutation = useSubmitObservations();

  useEffect(() => {
    if (!activeRunId && runs.length > 0) setActiveRunId(runs[0].id);
  }, [activeRunId, runs, setActiveRunId]);

  const [showCreate, setShowCreate] = useState(false);
  const [form, setForm] = useState({
    name: "",
    objective: "find_hits" as ALObjective,
    policy: "default_hybrid" as ALPolicy,
    budget: "12",
    batch: "4",
    turnaround: "24",
    seed: "13",
  });
  const [formError, setFormError] = useState<string | null>(null);
  const [proposeError, setProposeError] = useState<string | null>(null);
  const [obsValues, setObsValues] = useState<Record<string, string>>({});
  const [obsError, setObsError] = useState<string | null>(null);

  const detail = activeQuery.data ?? null;
  const run = detail?.run ?? null;
  const rounds = detail?.rounds ?? [];
  const spentPct =
    run && run.budget > 0 ? Math.min(100, Math.round((run.budget_spent / run.budget) * 100)) : 0;

  const submitCreate = async () => {
    if (!datasetId) {
      setFormError("No dataset selected.");
      return;
    }
    const budget = Number(form.budget);
    const batchSize = Number(form.batch);
    const turnaround = Number(form.turnaround);
    const seed = Number(form.seed);
    if (!Number.isInteger(budget) || budget < 1) {
      setFormError("Budget must be a positive integer.");
      return;
    }
    if (!Number.isInteger(batchSize) || batchSize < 1 || batchSize > budget) {
      setFormError("Batch size must be a positive integer no larger than the budget.");
      return;
    }
    if (!Number.isFinite(turnaround) || turnaround < 0) {
      setFormError("Turnaround must be a non-negative number of hours.");
      return;
    }
    if (!Number.isInteger(seed)) {
      setFormError("Seed must be an integer.");
      return;
    }
    try {
      const name = form.name.trim();
      const res = await createMutation.mutateAsync({
        dataset_id: datasetId,
        ...(name ? { name } : {}),
        objective: form.objective,
        policy: form.policy,
        budget,
        batch_size: batchSize,
        turnaround_hours: turnaround,
        seed,
      });
      setActiveRunId(res.run.id);
      setShowCreate(false);
      setFormError(null);
      setProposeError(null);
      setObsError(null);
    } catch (err) {
      setFormError(errorMessage(err));
    }
  };

  const propose = async () => {
    if (!activeRunId) return;
    setProposeError(null);
    try {
      await proposeMutation.mutateAsync(activeRunId);
    } catch (err) {
      setProposeError(errorMessage(err));
    }
  };

  const obsKey = (roundId: string, geneId: number) => `${roundId}:${geneId}`;

  const submitRound = async (round: ALRound) => {
    if (!activeRunId) return;
    setObsError(null);
    const observations: ALObservationItem[] = [];
    for (const item of round.proposed) {
      const raw = (obsValues[obsKey(round.id, item.gene_id)] ?? "").trim();
      const val = Number(raw);
      if (raw === "" || !Number.isFinite(val) || val < 0) {
        setObsError(
          `Round ${round.round_index + 1}: enter a non-negative OBSERVED effect norm for ${item.symbol}.`,
        );
        return;
      }
      observations.push({ gene_id: item.gene_id, symbol: item.symbol, observed_effect_norm: val });
    }
    try {
      await submitMutation.mutateAsync({
        runId: activeRunId,
        roundIndex: round.round_index,
        body: { observations, note: "entered via VirtualCell3D web UI" },
      });
    } catch (err) {
      setObsError(errorMessage(err));
    }
  };

  return (
    <div className="flex min-w-0 flex-1 flex-col gap-1 p-2.5" data-testid="al-run-section">
      <SectionTitle
        right={
          <div className="flex items-center gap-1">
            {runs.length > 0 ? (
              <select
                aria-label="Active learning run"
                data-testid="al-run-select"
                value={activeRunId ?? ""}
                onChange={(e) => setActiveRunId(e.target.value || null)}
                className="max-w-[200px] !py-0.5 !text-[10px]"
              >
                {runs.map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.name} · {r.policy} · {r.budget_spent}/{r.budget}
                  </option>
                ))}
              </select>
            ) : null}
            <button
              type="button"
              data-testid="al-new-run-toggle"
              onClick={() => setShowCreate((v) => !v)}
              className={BTN}
            >
              {showCreate ? "Close form" : "New run"}
            </button>
          </div>
        }
      >
        Active-learning rounds · append-only budget ledger
      </SectionTitle>

      <div className="vcell-scroll min-h-0 flex-1 space-y-1.5 overflow-y-auto pr-1">
        {showCreate ? (
          <form
            className="rounded border border-ink-600 bg-ink-950/40 p-2"
            data-testid="al-create-run"
            onSubmit={(e) => {
              e.preventDefault();
              void submitCreate();
            }}
          >
            <div className="mb-1.5 flex items-center justify-between gap-2">
              <div className="text-[11px] font-semibold text-ink-100">New active-learning run</div>
              <span className="text-[10px] text-ink-400">
                proposals are hard-capped by the fixed wet-lab budget
              </span>
            </div>
            <div className="grid grid-cols-4 gap-1.5">
              <label className="text-[10px] text-ink-400">
                Name (optional)
                <input
                  type="text"
                  data-testid="al-create-name"
                  value={form.name}
                  onChange={(e) => setForm({ ...form, name: e.target.value })}
                  className="mt-0.5 w-full !bg-ink-950/70 !py-0.5 !text-[11px]"
                  placeholder="rounds-demo"
                  autoComplete="off"
                />
              </label>
              <label className="text-[10px] text-ink-400">
                Objective
                <select
                  data-testid="al-create-objective"
                  value={form.objective}
                  onChange={(e) => setForm({ ...form, objective: e.target.value as ALObjective })}
                  className="mt-0.5 w-full !bg-ink-950/70 !py-0.5 !text-[11px]"
                >
                  {OBJECTIVES.map((o) => (
                    <option key={o} value={o}>
                      {o}
                    </option>
                  ))}
                </select>
              </label>
              <label className="text-[10px] text-ink-400">
                Policy
                <select
                  data-testid="al-create-policy"
                  value={form.policy}
                  onChange={(e) => setForm({ ...form, policy: e.target.value as ALPolicy })}
                  className="mt-0.5 w-full !bg-ink-950/70 !py-0.5 !text-[11px]"
                >
                  {POLICIES.map((p) => (
                    <option key={p} value={p}>
                      {p}
                    </option>
                  ))}
                </select>
              </label>
              <label className="text-[10px] text-ink-400">
                Budget
                <input
                  type="number"
                  min={1}
                  step={1}
                  data-testid="al-create-budget"
                  value={form.budget}
                  onChange={(e) => setForm({ ...form, budget: e.target.value })}
                  className="mt-0.5 w-full !bg-ink-950/70 !py-0.5 !text-[11px]"
                />
              </label>
              <label className="text-[10px] text-ink-400">
                Batch size
                <input
                  type="number"
                  min={1}
                  step={1}
                  data-testid="al-create-batch"
                  value={form.batch}
                  onChange={(e) => setForm({ ...form, batch: e.target.value })}
                  className="mt-0.5 w-full !bg-ink-950/70 !py-0.5 !text-[11px]"
                />
              </label>
              <label className="text-[10px] text-ink-400">
                Turnaround (h)
                <input
                  type="number"
                  min={0}
                  step={1}
                  data-testid="al-create-turnaround"
                  value={form.turnaround}
                  onChange={(e) => setForm({ ...form, turnaround: e.target.value })}
                  className="mt-0.5 w-full !bg-ink-950/70 !py-0.5 !text-[11px]"
                />
              </label>
              <label className="text-[10px] text-ink-400">
                Seed
                <input
                  type="number"
                  step={1}
                  data-testid="al-create-seed"
                  value={form.seed}
                  onChange={(e) => setForm({ ...form, seed: e.target.value })}
                  className="mt-0.5 w-full !bg-ink-950/70 !py-0.5 !text-[11px]"
                />
              </label>
              <div className="flex items-end">
                <button
                  type="submit"
                  data-testid="al-create-submit"
                  className={`${PRIMARY_BTN} w-full`}
                  disabled={createMutation.isPending}
                >
                  {createMutation.isPending ? "Creating…" : "Create run"}
                </button>
              </div>
            </div>
            <div className="mt-1 text-[10px] text-ink-400">
              default_hybrid: round 0 = 30% community-stratified random; later rounds = 50% exploit
              (disagreement × expected effect, de-duplicated by cluster) + 50% random. Creating or proposing
              requires an analyst or admin token.
            </div>
            {formError ? (
              <div className="mt-1 text-[10px] text-accent-danger" role="alert" data-testid="al-create-error">
                {formError}
              </div>
            ) : null}
          </form>
        ) : null}

        {runsQuery.isLoading ? <Spinner label="Loading AL runs…" /> : null}
        {runsQuery.error ? (
          <ErrorBox
            title="AL runs failed to load"
            error={runsQuery.error}
            onRetry={() => void runsQuery.refetch()}
          />
        ) : null}
        {!runsQuery.isLoading && !runsQuery.error && runs.length === 0 && !showCreate ? (
          <div className="text-[11px] leading-snug text-ink-400">
            No active-learning runs yet. Create a run to propose batches under the fixed wet-lab budget;
            every proposal and observation is written to the append-only ledger.
          </div>
        ) : null}
        {activeQuery.error ? (
          <ErrorBox
            title="AL run failed to load"
            error={activeQuery.error}
            onRetry={() => void activeQuery.refetch()}
          />
        ) : null}

        {run ? (
          <div className="space-y-1.5">
            <div
              className="rounded border border-ink-600 bg-ink-950/40 px-2 py-1.5 text-[11px]"
              data-testid="al-run-summary"
            >
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="font-mono font-semibold text-ink-100">{run.name}</span>
                <Chip kind="predicted">{run.policy}</Chip>
                <Chip kind="neutral">{run.objective}</Chip>
                <Chip kind={run.status === "active" ? "observed" : "neutral"}>{run.status}</Chip>
                <span className="text-ink-300">
                  budget {run.budget_spent}/{run.budget} spent · {run.budget_remaining} remaining
                </span>
                <span className="text-[10px] text-ink-400">
                  batch {run.batch_size} · seed {run.seed} · turnaround {run.turnaround_hours}h · created{" "}
                  {fmtTime(run.created_at)}
                </span>
              </div>
              <div className="mt-1 h-1.5 w-full overflow-hidden rounded bg-ink-700">
                <div className="h-full rounded bg-accent-predicted" style={{ width: `${spentPct}%` }} />
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                data-testid="al-propose-round"
                className={PRIMARY_BTN}
                onClick={() => void propose()}
                disabled={
                  !activeRunId ||
                  proposeMutation.isPending ||
                  !run ||
                  run.status !== "active" ||
                  run.budget_remaining <= 0
                }
              >
                {proposeMutation.isPending
                  ? "Proposing…"
                  : `Propose next round (batch ${Math.min(run.batch_size, run.budget_remaining)} of ${run.budget_remaining} remaining)`}
              </button>
              <span className="text-[10px] text-ink-400">
                Server-side policy selection; each pick is appended to the ledger before any observation is
                accepted.
              </span>
            </div>
            {proposeError ? (
              <div className="text-[10px] text-accent-danger" role="alert" data-testid="al-propose-error">
                {proposeError}
              </div>
            ) : null}
            {obsError ? (
              <div className="text-[10px] text-accent-danger" role="alert" data-testid="al-observations-error">
                {obsError}
              </div>
            ) : null}

            {rounds.length === 0 ? (
              <div className="text-[11px] text-ink-400">
                No rounds proposed yet. Propose the first batch to see gene picks and enter OBSERVED effect
                norms.
              </div>
            ) : null}

            {rounds.map((round) => {
              const pendingSubmit =
                submitMutation.isPending && submitMutation.variables?.roundIndex === round.round_index;
              return (
                <div
                  key={round.id}
                  data-testid={`al-round-${round.round_index}`}
                  className="rounded border border-ink-600 bg-ink-950/30 p-2 text-[11px]"
                >
                  <div className="mb-1 flex flex-wrap items-center gap-1.5">
                    <span className="font-semibold text-ink-100">Round {round.round_index + 1}</span>
                    <Chip kind="predicted">{round.policy}</Chip>
                    <span className="text-ink-400">
                      {round.proposed.length} picks · spent after {round.budget_spent_after} (
                      {round.budget_remaining_after} remaining)
                    </span>
                    {round.observed ? (
                      <Chip kind="observed">observed</Chip>
                    ) : (
                      <Chip kind="warning">awaiting observations</Chip>
                    )}
                    <span className="ml-auto text-[10px] text-ink-400" title={`round seed ${round.seed}`}>
                      {fmtTime(round.created_at)}
                    </span>
                  </div>

                  <div className="vcell-scroll overflow-x-auto rounded border border-ink-700/70">
                    <table className="vcell-table min-w-[560px]">
                      <thead>
                        <tr>
                          <th>Gene</th>
                          <th>Component</th>
                          <th className="text-right">Score</th>
                          <th
                            className="text-right"
                            title="PREDICTED effect norm of the candidate (surrogate, ensemble mean)"
                          >
                            <span className="text-accent-predicted">PRED. |Δ|</span>
                          </th>
                          <th className="text-right" title="Ensemble uncertainty">
                            Unc.
                          </th>
                          <th className="text-right">Cluster</th>
                          {!round.observed ? (
                            <th className="text-right" title="OBSERVED effect norm (|Δ|) measured in the wet-lab round">
                              <span className="text-accent-observed">OBSERVED |Δ|</span>
                            </th>
                          ) : null}
                        </tr>
                      </thead>
                      <tbody>
                        {round.proposed.map((item) => {
                          const key = obsKey(round.id, item.gene_id);
                          return (
                            <tr key={item.gene_id}>
                              <td className="font-mono text-ink-100">{item.symbol}</td>
                              <td>
                                {item.component === "random" ? (
                                  <Chip kind="baseline">random</Chip>
                                ) : (
                                  <Chip kind="predicted">{item.component}</Chip>
                                )}
                              </td>
                              <td className="text-right font-mono">{fmtNum(item.score, 3)}</td>
                              <td className="text-right font-mono">{fmtNum(item.predicted_effect_norm, 3)}</td>
                              <td className="text-right font-mono">{fmtNum(item.uncertainty, 3)}</td>
                              <td className="text-right font-mono text-ink-400">{item.cluster}</td>
                              {!round.observed ? (
                                <td className="text-right">
                                  <input
                                    type="number"
                                    min={0}
                                    step="0.01"
                                    inputMode="decimal"
                                    aria-label={`OBSERVED effect norm for ${item.symbol}`}
                                    data-testid={`al-observation-${item.symbol}`}
                                    value={obsValues[key] ?? ""}
                                    placeholder="≥ 0"
                                    onChange={(e) =>
                                      setObsValues((prev) => ({ ...prev, [key]: e.target.value }))
                                    }
                                    className="w-20 !py-0.5 text-right font-mono !text-[11px]"
                                  />
                                </td>
                              ) : null}
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>

                  {!round.observed ? (
                    <div className="mt-1.5 flex flex-wrap items-center gap-2">
                      <button
                        type="button"
                        data-testid={`al-submit-observations-${round.round_index}`}
                        className={PRIMARY_BTN}
                        disabled={pendingSubmit || submitMutation.isPending}
                        onClick={() => void submitRound(round)}
                      >
                        {pendingSubmit ? "Submitting…" : "Submit OBSERVED observations"}
                      </button>
                      <span className="text-[10px] text-ink-400">
                        Enter the measured OBSERVED effect norm (|Δ| ≥ 0) for every picked gene; the server
                        validates the batch and appends to the append-only ledger.
                      </span>
                    </div>
                  ) : null}
                </div>
              );
            })}
          </div>
        ) : null}
      </div>
    </div>
  );
}

/**
 * Bottom timeline (T5.6): policy comparison from the backend simulation artifact (hit recovery /
 * Recall@1 vs budget with 95% CI bands and paired comparisons against pure random) beside live
 * active-learning runs with budget ledger, proposed batches and observation entry.
 */
export function BottomTimeline() {
  const datasetId = useAppStore((s) => s.datasetId);
  const simQuery = useALSimulation(datasetId);
  const sim = simQuery.data ?? null;

  return (
    <section
      className="flex h-[256px] shrink-0 items-stretch border-t border-ink-600 bg-ink-900"
      data-testid="bottom-timeline"
    >
      {sim ? (
        <>
          <SimulationChartSection sim={sim} />
          <PolicyComparisonSection sim={sim} />
        </>
      ) : (
        <div className="flex w-[910px] shrink-0 flex-col gap-1 border-r border-ink-600 p-2.5 text-[11px] text-ink-400">
          <SectionTitle>Active-learning simulation</SectionTitle>
          {simQuery.isLoading ? <Spinner label="Loading AL simulation artifact…" /> : null}
          {simQuery.error ? (
            <ErrorBox
              title="AL simulation failed to load"
              error={simQuery.error}
              onRetry={() => void simQuery.refetch()}
            />
          ) : null}
          {!simQuery.isLoading && !simQuery.error ? (
            <span>
              No simulation artifact for this dataset. Run{" "}
              <span className="font-mono">python -m virtualcell_ml.cli al-simulate</span> and restart the API.
            </span>
          ) : null}
        </div>
      )}
      <LiveRunSection datasetId={datasetId} />
    </section>
  );
}
