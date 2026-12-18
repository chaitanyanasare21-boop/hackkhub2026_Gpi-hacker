import * as Tabs from "@radix-ui/react-tabs";
import { useEvalMetrics, useGenes, usePrediction } from "../api/queries";
import { useAppStore, type RightTab } from "../store/useAppStore";
import { exportPredictionsCsv, exportPerturbationPdf } from "../lib/report";
import { BASELINE_DISCLAIMER } from "../lib/methods";
import { Chip, ErrorBox, Spinner } from "./common";
import { BaselineFailureBanner } from "./panels/BaselineFailureBanner";
import { MetricsPanel } from "./panels/MetricsPanel";
import { ObservationsPanel } from "./panels/ObservationsPanel";
import { PredictedObservedScatter } from "./panels/PredictedObservedScatter";
import { RetrievalHistogram } from "./panels/RetrievalHistogram";
import { TopDegTable } from "./panels/TopDegTable";

const TAB_DEFS: { id: RightTab; label: string }[] = [
  { id: "compare", label: "Predicted vs observed" },
  { id: "observations", label: "Observations" },
  { id: "metrics", label: "Metrics" },
  { id: "retrieval", label: "Retrieval" },
];

const EXPORT_BUTTON =
  "rounded border border-ink-500 px-1.5 py-0.5 text-[10px] font-semibold text-ink-100 hover:bg-ink-700 disabled:cursor-not-allowed disabled:opacity-40";

/**
 * Right panel (T4.1 / T4.3): baseline-failure verdict above the tabs, then
 * predicted-vs-observed scatter + top-DEG table, the Observations tab (pick a held-out
 * perturbation, OBSERVED beside PREDICTED per gene + backend per-perturbation metrics, jump to
 * OBSERVED in 3D), the backend-computed metrics layer, and the retrieval-rank histogram.
 * Exports: PNG viewport (via store → Viewport canvas), CSV predictions and a per-perturbation
 * PDF report. Every number shown originates from the API.
 */
export function RightPanel() {
  const datasetId = useAppStore((s) => s.datasetId);
  const perturbationId = useAppStore((s) => s.selectedPerturbationId);
  const rightTab = useAppStore((s) => s.rightTab);
  const setRightTab = useAppStore((s) => s.setRightTab);
  const requestExport = useAppStore((s) => s.requestExport);

  const predictionQuery = usePrediction(perturbationId, datasetId);
  const genesQuery = useGenes(datasetId);
  const evalQuery = useEvalMetrics(datasetId);

  const prediction = predictionQuery.data ?? null;
  const genes = genesQuery.data?.genes ?? [];
  const evalData = evalQuery.data ?? null;
  const canExport = Boolean(prediction) && !predictionQuery.isLoading;

  return (
    <aside
      className="flex h-full w-[430px] shrink-0 flex-col border-l border-ink-600 bg-ink-900"
      data-testid="right-panel"
    >
      {/* ------------------------------------------------------------- header */}
      <div className="flex shrink-0 items-center justify-between gap-2 border-b border-ink-600 px-2.5 py-1.5">
        <div className="text-[10px] font-semibold uppercase tracking-[0.12em] text-ink-400">
          Evidence · PREDICTED vs OBSERVED
        </div>
        <div className="flex items-center gap-1">
          <button
            type="button"
            data-testid="export-png"
            disabled={!prediction}
            title="Export the 3D viewport as PNG with provenance + disclaimer footer"
            className={EXPORT_BUTTON}
            onClick={() => requestExport("png")}
          >
            PNG
          </button>
          <button
            type="button"
            data-testid="export-csv"
            disabled={!canExport || !prediction}
            title="Export all genes: PREDICTED, calibrated SD, OBSERVED, baselines + provenance columns"
            className={EXPORT_BUTTON}
            onClick={() => {
              if (prediction) exportPredictionsCsv(prediction, genes);
            }}
          >
            CSV
          </button>
          <button
            type="button"
            data-testid="export-pdf"
            disabled={!canExport || !prediction}
            title="Export a per-perturbation PDF report with held-out evaluation and methods footnote"
            className={EXPORT_BUTTON}
            onClick={() => {
              if (prediction) exportPerturbationPdf({ prediction, genes, evalData });
            }}
          >
            PDF
          </button>
        </div>
      </div>

      {/* ------------------------------------------- baseline verdict banner */}
      <div className="shrink-0 space-y-1.5 border-b border-ink-600 px-2.5 py-2">
        {evalQuery.isLoading ? <Spinner label="Loading backend evaluation metrics…" /> : null}
        {evalQuery.error ? (
          <ErrorBox
            title="Evaluation metrics failed to load"
            error={evalQuery.error}
            onRetry={() => void evalQuery.refetch()}
          />
        ) : null}
        {evalData ? <BaselineFailureBanner data={evalData} /> : null}
      </div>

      {/* --------------------------------------------------------------- tabs */}
      <Tabs.Root
        value={rightTab}
        onValueChange={(v) => setRightTab(v as RightTab)}
        className="flex min-h-0 flex-1 flex-col"
      >
        <Tabs.List
          className="flex shrink-0 gap-0.5 border-b border-ink-600 px-1.5"
          aria-label="Evidence views"
        >
          {TAB_DEFS.map((t) => (
            <Tabs.Trigger key={t.id} value={t.id} data-testid={`tab-${t.id}`} className="vcell-tab">
              {t.label}
            </Tabs.Trigger>
          ))}
        </Tabs.List>

        <div className="vcell-scroll min-h-0 flex-1 overflow-y-auto">
          <Tabs.Content value="compare">
            {predictionQuery.error ? (
              <div className="p-2.5">
                <ErrorBox
                  title="Prediction bundle failed to load"
                  error={predictionQuery.error}
                  onRetry={() => void predictionQuery.refetch()}
                />
              </div>
            ) : null}
            <PredictedObservedScatter prediction={prediction} genes={genes} />
            <div className="border-t border-ink-600">
              <TopDegTable prediction={prediction} genes={genes} />
            </div>
          </Tabs.Content>

          <Tabs.Content value="observations">
            {predictionQuery.error ? (
              <div className="p-2.5">
                <ErrorBox
                  title="Prediction bundle failed to load"
                  error={predictionQuery.error}
                  onRetry={() => void predictionQuery.refetch()}
                />
              </div>
            ) : null}
            <ObservationsPanel
              prediction={prediction}
              genes={genes}
              evalData={evalData}
              loading={Boolean(perturbationId) && predictionQuery.isLoading}
            />
          </Tabs.Content>

          <Tabs.Content value="metrics">
            {evalData ? (
              <MetricsPanel data={evalData} />
            ) : evalQuery.error ? (
              <div className="p-2.5">
                <ErrorBox
                  title="Evaluation metrics failed to load"
                  error={evalQuery.error}
                  onRetry={() => void evalQuery.refetch()}
                />
              </div>
            ) : (
              <div className="p-2.5">
                <Spinner label="Loading backend evaluation metrics…" />
              </div>
            )}
          </Tabs.Content>

          <Tabs.Content value="retrieval">
            {evalData ? (
              <RetrievalHistogram data={evalData} />
            ) : evalQuery.error ? (
              <div className="p-2.5">
                <ErrorBox
                  title="Evaluation metrics failed to load"
                  error={evalQuery.error}
                  onRetry={() => void evalQuery.refetch()}
                />
              </div>
            ) : (
              <div className="p-2.5">
                <Spinner label="Loading backend evaluation metrics…" />
              </div>
            )}
          </Tabs.Content>
        </div>
      </Tabs.Root>

      {/* ------------------------------------------------------------- footer */}
      <div className="shrink-0 border-t border-ink-600 px-2.5 py-1.5 text-[10px] leading-snug text-ink-400">
        <div className="mb-1 flex flex-wrap items-center gap-1.5">
          <Chip kind="predicted">PREDICTED</Chip>
          <Chip kind="observed">OBSERVED</Chip>
          <Chip kind="baseline">BASELINE</Chip>
        </div>
        {BASELINE_DISCLAIMER} All evaluation numbers are computed in the backend only; exports carry
        dataset version, checkpoint hash and code commit.
      </div>
    </aside>
  );
}
