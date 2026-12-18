import { useMemo, useState } from "react";
import type { PerturbationSummary, Split } from "@vcell/contracts";
import { useALRuns, useGenes, usePerturbations, usePrediction } from "../api/queries";
import { useAppStore } from "../store/useAppStore";
import { fmtNum, fmtSigned } from "../lib/format";
import { PREDICTED_DISCLAIMER, OBSERVED_DISCLAIMER, TRAIN_SPLIT_NOTE, Z90 } from "../lib/methods";
import { Chip, ErrorBox, SectionTitle, Spinner, type ChipKind } from "./common";

const SPLIT_KIND: Record<Split, ChipKind> = {
  train: "neutral",
  val: "warning",
  calib: "warning",
  test: "observed",
};

function SplitChip({ split }: { split: Split }) {
  return (
    <Chip kind={SPLIT_KIND[split]} title={`Split: ${split} (splits are by perturbation; no target appears across splits)`}>
      {split}
    </Chip>
  );
}

function PerturbationRow({
  p,
  active,
  onSelect,
}: {
  p: PerturbationSummary;
  active: boolean;
  onSelect: () => void;
}) {
  return (
    <button
      type="button"
      data-testid="perturbation-item"
      data-perturbation-id={p.perturbation_id}
      data-symbol={p.target_symbol}
      onClick={onSelect}
      className={`flex w-full items-center gap-2 border-b border-ink-700/60 px-2.5 py-1.5 text-left text-[11px] transition-colors ${
        active ? "bg-accent-predicted/20 ring-1 ring-inset ring-accent-predicted/60" : "hover:bg-ink-700/50"
      }`}
    >
      <span className="w-20 truncate font-mono font-semibold text-ink-100">{p.target_symbol}</span>
      <SplitChip split={p.split} />
      {p.is_hit ? (
        <Chip kind="danger" title="Hit: large observed effect size">
          hit
        </Chip>
      ) : null}
      <span className="ml-auto font-mono text-ink-300" title="Observed effect norm in the screen">
        |Δ| {fmtNum(p.effect_norm, 2)}
      </span>
    </button>
  );
}

export function LeftPanel() {
  const datasetId = useAppStore((s) => s.datasetId);
  const selectedPerturbationId = useAppStore((s) => s.selectedPerturbationId);
  const selectedGeneId = useAppStore((s) => s.selectedGeneId);
  const activeRunId = useAppStore((s) => s.activeRunId);
  const selectPerturbation = useAppStore((s) => s.selectPerturbation);
  const focusGene = useAppStore((s) => s.focusGene);

  const perturbationsQuery = usePerturbations(datasetId, { limit: 500 });
  const predictionQuery = usePrediction(selectedPerturbationId, datasetId);
  const genesQuery = useGenes(datasetId);
  const runsQuery = useALRuns(datasetId);

  const [filter, setFilter] = useState("");
  const [heldOutOnly, setHeldOutOnly] = useState(false);

  const perturbations = perturbationsQuery.data?.perturbations ?? [];
  const filtered = useMemo(() => {
    const q = filter.trim().toLowerCase();
    return perturbations.filter((p) => {
      if (heldOutOnly && !p.is_held_out) return false;
      if (!q) return true;
      return p.target_symbol.toLowerCase().includes(q) || p.perturbation_id.toLowerCase().includes(q);
    });
  }, [perturbations, filter, heldOutOnly]);

  const genes = genesQuery.data?.genes ?? [];
  const indexByGeneId = useMemo(() => {
    const m = new Map<number, number>();
    genes.forEach((g, i) => m.set(g.gene_id, i));
    return m;
  }, [genes]);
  const geneMap = useMemo(() => new Map(genes.map((g) => [g.gene_id, g])), [genes]);

  const prediction = predictionQuery.data ?? null;
  const header = prediction ? prediction.header : null;

  const targetInfo = useMemo(() => {
    if (!prediction || !prediction.header) return null;
    const h = prediction.header;
    const ti = indexByGeneId.get(h.target_gene_id) ?? h.target_gene_id;
    const inRange = ti >= 0 && ti < prediction.predictedMean.length;
    const pred = inRange ? prediction.predictedMean[ti] : h.target_predicted_delta;
    const sd = inRange ? prediction.predictedSdCal[ti] : null;
    const obs = inRange && prediction.observed ? prediction.observed[ti] : h.target_observed_delta;
    return { pred, sd, obs, half: sd !== null ? Z90 * sd : null };
  }, [prediction, indexByGeneId, geneMap]);

  const selectedInfo = useMemo(() => {
    if (selectedGeneId === null) return null;
    const gene = geneMap.get(selectedGeneId) ?? null;
    const idx = indexByGeneId.get(selectedGeneId) ?? selectedGeneId;
    const inRange = prediction !== null && idx >= 0 && idx < prediction.predictedMean.length;
    return {
      geneId: selectedGeneId,
      gene,
      idx,
      predicted: prediction && inRange ? prediction.predictedMean[idx] : null,
      sdCal: prediction && inRange ? prediction.predictedSdCal[idx] : null,
      observed: prediction && inRange && prediction.observed ? prediction.observed[idx] : null,
      baselineMean: prediction && inRange && prediction.baselineMean ? prediction.baselineMean[idx] : null,
      baselineRidge: prediction && inRange && prediction.baselineRidge ? prediction.baselineRidge[idx] : null,
      baselineKnn: prediction && inRange && prediction.baselineKnn ? prediction.baselineKnn[idx] : null,
      isTarget: prediction ? prediction.header.target_gene_id === selectedGeneId : false,
    };
  }, [selectedGeneId, geneMap, indexByGeneId, prediction]);

  const runs = runsQuery.data ?? [];
  const activeRun = runs.find((r) => r.id === activeRunId) ?? null;

  return (
    <aside
      className="flex w-[290px] shrink-0 flex-col overflow-hidden border-r border-ink-600 bg-ink-900/60"
      data-testid="left-panel"
    >
      {/* ------------------------------------------------ perturbation browser */}
      <div className="flex min-h-0 flex-1 flex-col">
        <div className="border-b border-ink-700 p-2.5">
          <SectionTitle
            right={
              <span className="font-mono text-[10px] text-ink-400">
                {filtered.length}/{perturbations.length}
              </span>
            }
          >
            Perturbations
          </SectionTitle>
          <div className="flex items-center gap-2">
            <input
              type="text"
              aria-label="Filter perturbations"
              data-testid="perturbation-filter"
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
              placeholder="Filter symbol…"
              className="w-full !bg-ink-950/70 !py-1 text-[11px]"
              spellCheck={false}
            />
            <label className="flex shrink-0 items-center gap-1 text-[10px] text-ink-300">
              <input
                type="checkbox"
                data-testid="heldout-filter"
                checked={heldOutOnly}
                onChange={(e) => setHeldOutOnly(e.target.checked)}
              />
              held-out
            </label>
          </div>
        </div>
        <div className="vcell-scroll min-h-0 flex-1 overflow-auto" data-testid="perturbation-list">
          {perturbationsQuery.isLoading ? (
            <div className="p-3">
              <Spinner label="Loading perturbations…" />
            </div>
          ) : perturbationsQuery.error ? (
            <div className="p-2">
              <ErrorBox title="Perturbations failed to load" error={perturbationsQuery.error} onRetry={() => void perturbationsQuery.refetch()} />
            </div>
          ) : filtered.length === 0 ? (
            <div className="p-3 text-[11px] text-ink-400">No perturbations match the current filter.</div>
          ) : (
            filtered.map((p) => (
              <PerturbationRow
                key={p.perturbation_id}
                p={p}
                active={p.perturbation_id === selectedPerturbationId}
                onSelect={() => selectPerturbation(p.perturbation_id)}
              />
            ))
          )}
        </div>
      </div>

      {/* ------------------------------------------------ target card */}
      <div className="vcell-scroll max-h-[44%] shrink-0 overflow-auto border-t border-ink-600 bg-ink-900/80 p-2.5" data-testid="target-card">
        {header && targetInfo ? (
          <div className="text-[11px]">
            <SectionTitle
              right={
                <>
                  <SplitChip split={header.split} />
                  {header.is_held_out ? (
                    <Chip kind="observed" title={OBSERVED_DISCLAIMER}>
                      OBSERVED available
                    </Chip>
                  ) : (
                    <Chip kind="neutral" title={TRAIN_SPLIT_NOTE}>
                      OBSERVED unavailable
                    </Chip>
                  )}
                </>
              }
            >
              Target
            </SectionTitle>
            <div className="mb-1 flex items-baseline gap-2">
              <span className="font-mono text-base font-bold text-ink-100" data-testid="target-symbol">
                {header.target_symbol}
              </span>
              <span className="text-[10px] text-ink-400">{header.perturbation_id}</span>
            </div>

            <div className="space-y-1">
              <div className="flex items-center justify-between gap-2">
                <Chip kind="predicted" title={PREDICTED_DISCLAIMER}>
                  Predicted target Δ
                </Chip>
                <span className="font-mono text-ink-100" data-testid="target-predicted">
                  {fmtSigned(targetInfo.pred, 3)}
                  {targetInfo.half !== null ? (
                    <span className="text-ink-400"> ± {fmtNum(targetInfo.half, 3)} (90%)</span>
                  ) : null}
                </span>
              </div>
              <div className="flex items-center justify-between gap-2">
                <Chip kind="observed" title={OBSERVED_DISCLAIMER}>
                  Observed target Δ
                </Chip>
                <span className="font-mono text-ink-100" data-testid="target-observed">
                  {targetInfo.obs !== null ? fmtSigned(targetInfo.obs, 3) : "unavailable"}
                </span>
              </div>
              <div className="flex items-center justify-between gap-2 text-ink-300">
                <span>Predicted effect norm</span>
                <span className="font-mono">{fmtNum(header.predicted_effect_norm, 3)}</span>
              </div>
              <div className="flex items-center justify-between gap-2 text-ink-300">
                <span title={`Genes with |PREDICTED Δ| ≥ ${fmtNum(header.responder_threshold, 3)}`}>Responder genes</span>
                <span className="font-mono">
                  {header.n_responders} <span className="text-ink-400">(|Δ| ≥ {fmtNum(header.responder_threshold, 2)})</span>
                </span>
              </div>
            </div>

            {!header.is_held_out ? (
              <div className="mt-2 rounded border border-ink-600 bg-ink-950/50 p-1.5 text-[10px] leading-snug text-ink-400">
                {TRAIN_SPLIT_NOTE}
              </div>
            ) : null}

            <div className="mt-2 text-[10px] leading-snug text-ink-400" data-testid="baseline-note">
              {header.baseline_note}
            </div>
          </div>
        ) : (
          <div className="text-[11px] text-ink-400">
            {selectedPerturbationId
              ? predictionQuery.error
                ? "Target card unavailable (prediction failed to load)."
                : "Loading target card…"
              : "Select a perturbation to inspect its target gene, PREDICTED shift and OBSERVED data."}
          </div>
        )}

        {/* budget summary */}
        <div className="mt-2.5 border-t border-ink-700 pt-2" data-testid="target-budget">
          <SectionTitle>Wet-lab budget (active-learning run)</SectionTitle>
          {activeRun ? (
            <div className="text-[11px] text-ink-300">
              <div className="flex justify-between">
                <span className="truncate font-mono text-ink-100" title={activeRun.name}>
                  {activeRun.name}
                </span>
                <Chip kind={activeRun.status === "active" ? "predicted" : "neutral"}>{activeRun.status}</Chip>
              </div>
              <div className="mt-1 h-1.5 w-full overflow-hidden rounded bg-ink-700">
                <div
                  className="h-full bg-accent-predicted"
                  style={{ width: `${activeRun.budget > 0 ? Math.min(100, (activeRun.budget_spent / activeRun.budget) * 100) : 0}%` }}
                />
              </div>
              <div className="mt-1 flex justify-between font-mono text-[10px] text-ink-400">
                <span>
                  spent {activeRun.budget_spent} / {activeRun.budget}
                </span>
                <span>remaining {activeRun.budget_remaining}</span>
              </div>
            </div>
          ) : (
            <div className="text-[10px] leading-snug text-ink-400">
              No active run selected. Create one in the bottom Active Learning panel; every proposal is debited from
              an append-only budget ledger.
            </div>
          )}
        </div>
      </div>

      {/* ------------------------------------------------ selected gene card */}
      {selectedInfo ? (
        <div className="vcell-scroll max-h-[34%] shrink-0 overflow-auto border-t border-ink-600 bg-ink-900 p-2.5" data-testid="selected-gene-card">
          <SectionTitle
            right={
              <button
                type="button"
                onClick={() => focusGene(selectedInfo.geneId)}
                className="rounded border border-ink-500 px-1.5 py-0.5 text-[10px] text-ink-100 hover:bg-ink-700"
                data-testid="focus-gene"
              >
                Focus
              </button>
            }
          >
            Selected gene
          </SectionTitle>
          <div className="mb-1 flex items-baseline gap-2">
            <span className="font-mono text-sm font-bold text-ink-100" data-testid="selected-gene-symbol">
              {selectedInfo.gene?.symbol ?? `gene ${selectedInfo.geneId}`}
            </span>
            <span className="text-[10px] text-ink-400">#{selectedInfo.geneId}</span>
            {selectedInfo.isTarget ? <Chip kind="warning">target</Chip> : null}
            {selectedInfo.gene?.is_hvg ? <Chip kind="neutral">HVG</Chip> : null}
          </div>
          {selectedInfo.gene ? (
            <div className="mb-1.5 text-[10px] leading-snug text-ink-400">
              community {selectedInfo.gene.community} · degree {selectedInfo.gene.degree} · expression{" "}
              {fmtNum(selectedInfo.gene.expression_mean, 2)} (control {fmtNum(selectedInfo.gene.control_mean, 2)})
              {selectedInfo.gene.go_cc.length ? (
                <div className="truncate" title={selectedInfo.gene.go_cc.join(", ")}>
                  CC: {selectedInfo.gene.go_cc.join(", ")}
                </div>
              ) : null}
              {selectedInfo.gene.go_bp.length ? (
                <div className="truncate" title={selectedInfo.gene.go_bp.join(", ")}>
                  BP: {selectedInfo.gene.go_bp.join(", ")}
                </div>
              ) : null}
            </div>
          ) : null}
          <table className="vcell-table">
            <thead>
              <tr>
                <th>Source</th>
                <th className="text-right">Δ (std.)</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>
                  <Chip kind="predicted">PREDICTED</Chip>
                </td>
                <td className="text-right font-mono">{fmtSigned(selectedInfo.predicted, 3)}</td>
              </tr>
              <tr>
                <td>
                  <Chip kind="predicted">PREDICTED SD (cal.)</Chip>
                </td>
                <td className="text-right font-mono">
                  {selectedInfo.sdCal !== null ? fmtNum(selectedInfo.sdCal, 3) : "—"}
                </td>
              </tr>
              <tr>
                <td>
                  <Chip kind="observed">OBSERVED</Chip>
                </td>
                <td className="text-right font-mono">
                  {selectedInfo.observed !== null ? fmtSigned(selectedInfo.observed, 3) : "unavailable"}
                </td>
              </tr>
              <tr>
                <td>
                  <Chip kind="baseline">Baseline mean</Chip>
                </td>
                <td className="text-right font-mono">{fmtSigned(selectedInfo.baselineMean, 3)}</td>
              </tr>
              <tr>
                <td>
                  <Chip kind="baseline">Baseline ridge</Chip>
                </td>
                <td className="text-right font-mono">{fmtSigned(selectedInfo.baselineRidge, 3)}</td>
              </tr>
              <tr>
                <td>
                  <Chip kind="baseline">Baseline kNN</Chip>
                </td>
                <td className="text-right font-mono">{fmtSigned(selectedInfo.baselineKnn, 3)}</td>
              </tr>
            </tbody>
          </table>
          <div className="mt-1 text-[10px] text-ink-400">
            {selectedInfo.observed !== null
              ? "90% interval = PREDICTED mean ± 1.645 × conformal-calibrated SD. See the scatter and top-DEG table in the right panel."
              : TRAIN_SPLIT_NOTE}
          </div>
        </div>
      ) : null}
    </aside>
  );
}
