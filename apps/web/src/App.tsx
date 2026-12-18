import { useEffect } from "react";
import { useDatasets } from "./api/queries";
import { useAppStore } from "./store/useAppStore";
import { TopBar } from "./components/TopBar";
import { LeftPanel } from "./components/LeftPanel";
import { Viewport } from "./components/Viewport";
import { RightPanel } from "./components/RightPanel";
import { BottomTimeline } from "./components/BottomTimeline";
import { LiveOraclePanel } from "./components/LiveOraclePanel";
import { ErrorBox, Spinner } from "./components/common";

/**
 * Application shell (T3.4): top bar (dataset + search + provenance), left perturbation/target
 * panel, 3D viewport, right evidence panel, bottom active-learning timeline. The shell only
 * loads the dataset list; all numeric content is fetched from the API.
 */
export function App() {
  const datasetId = useAppStore((s) => s.datasetId);
  const setDatasetId = useAppStore((s) => s.setDatasetId);
  const datasetsQuery = useDatasets();
  const datasets = datasetsQuery.data?.datasets ?? [];

  // Default to the first published dataset when none is selected (or the stored one vanished).
  useEffect(() => {
    if (datasets.length === 0) return;
    if (!datasetId || !datasets.some((d) => d.dataset_id === datasetId)) {
      setDatasetId(datasets[0].dataset_id);
    }
  }, [datasets, datasetId, setDatasetId]);

  if (datasetsQuery.isLoading) {
    return (
      <div className="flex h-screen w-screen items-center justify-center bg-ink-950 text-ink-100">
        <Spinner label="Connecting to VirtualCell3D API…" />
      </div>
    );
  }

  if (datasetsQuery.error) {
    return (
      <div className="flex h-screen w-screen items-center justify-center bg-ink-950 p-8 text-ink-100">
        <div className="w-full max-w-lg space-y-2">
          <ErrorBox
            title="Could not load datasets from the API"
            error={datasetsQuery.error}
            onRetry={() => void datasetsQuery.refetch()}
          />
          <p className="text-[11px] leading-snug text-ink-400">
            Start the API (<span className="font-mono">uv run vcell-api</span> or{" "}
            <span className="font-mono">docker compose -f infra/docker-compose.yml up</span>) and make
            sure the fixture pipeline has produced <span className="font-mono">artifacts/manifest.json</span>.
          </p>
        </div>
      </div>
    );
  }

  if (datasets.length === 0) {
    return (
      <div className="flex h-screen w-screen items-center justify-center bg-ink-950 p-8 text-ink-100">
        <div className="vcell-panel max-w-lg rounded-lg p-4 text-xs leading-relaxed text-ink-300">
          <div className="mb-1 text-sm font-semibold text-ink-100">No datasets available</div>
          The API is reachable but returned no datasets. Build the fixture artifacts first:
          <pre className="mt-2 overflow-x-auto rounded bg-ink-950/70 p-2 font-mono text-[11px] text-ink-100">
            uv run python -m virtualcell_ml.cli pipeline --seed 13
          </pre>
        </div>
      </div>
    );
  }

  return (
    <div
      className="flex h-screen w-screen flex-col overflow-hidden bg-ink-950 text-ink-100"
      data-testid="app-shell"
    >
      <TopBar />
      <div className="flex min-h-0 flex-1">
        <LeftPanel />
        <main className="relative min-w-0 flex-1">
          <Viewport />
        </main>
        <RightPanel />
      </div>
      <BottomTimeline />
      <LiveOraclePanel />
    </div>
  );
}
