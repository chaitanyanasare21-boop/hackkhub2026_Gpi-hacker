import { useDatasets, useMe, usePrediction } from "../api/queries";
import { useAppStore } from "../store/useAppStore";
import { shortHash, shortVersion } from "../lib/format";
import { PREDICTED_DISCLAIMER } from "../lib/methods";
import { Chip } from "./common";
import { SearchBox } from "./SearchBox";

function ProvItem({ label, value, title, testId }: { label: string; value: string; title?: string; testId: string }) {
  return (
    <div className="flex items-center gap-1 text-[11px]" title={title} data-testid={testId}>
      <span className="text-ink-400">{label}</span>
      <span className="font-mono text-ink-100">{value}</span>
    </div>
  );
}

/** Top bar: dataset selector, gene search, and provenance for every displayed number. */
export function TopBar() {
  const datasetId = useAppStore((s) => s.datasetId);
  const perturbationId = useAppStore((s) => s.selectedPerturbationId);
  const token = useAppStore((s) => s.token);
  const setDatasetId = useAppStore((s) => s.setDatasetId);
  const setToken = useAppStore((s) => s.setToken);
  const setOraclePanelOpen = useAppStore((s) => s.setOraclePanelOpen);

  const datasetsQuery = useDatasets();
  const meQuery = useMe();
  const predictionQuery = usePrediction(perturbationId, datasetId);

  const datasets = datasetsQuery.data?.datasets ?? [];
  const dataset = datasets.find((d) => d.dataset_id === datasetId) ?? datasets[0] ?? null;
  const prov =
    predictionQuery.data?.header.provenance ?? meQuery.data?.provenance ?? datasetsQuery.data?.provenance ?? null;

  return (
    <header
      className="flex h-12 shrink-0 items-center gap-3 border-b border-ink-600 bg-ink-900 px-3"
      data-testid="topbar"
    >
      <div className="flex items-baseline gap-2">
        <span className="text-sm font-bold tracking-tight text-ink-100">VirtualCell3D</span>
        <span className="hidden text-[10px] uppercase tracking-widest text-ink-400 xl:inline">
          CRISPRi perturbation atlas
        </span>
      </div>

      <div className="h-5 w-px bg-ink-600" />

      {datasets.length > 0 ? (
        <select
          aria-label="Dataset"
          data-testid="dataset-select"
          value={dataset?.dataset_id ?? ""}
          onChange={(e) => setDatasetId(e.target.value)}
          className="max-w-[190px] !bg-ink-950/70 !py-1 text-[11px]"
        >
          {datasets.map((d) => (
            <option key={d.dataset_id} value={d.dataset_id}>
              {d.name} ({d.organism})
            </option>
          ))}
        </select>
      ) : (
        <span className="text-[11px] text-ink-400">
          {datasetsQuery.isLoading ? "Loading datasets…" : datasetsQuery.error ? "API unreachable" : "No datasets"}
        </span>
      )}

      <SearchBox />

      <button
        type="button"
        data-testid="oracle-panel-toggle"
        onClick={() => setOraclePanelOpen(true)}
        className="rounded border border-accent-predicted/60 bg-accent-predicted/15 px-2 py-0.5 text-[11px] font-semibold text-ink-100 hover:bg-accent-predicted/25"
        title="Live blind oracle: swap to a fresh blind seed or switch K562 ↔ RPE1 and run the 10-round active-learning loop vs Random and Linear baselines"
      >
        Live oracle
      </button>

      <a
        href="/outputs-site/"
        data-testid="results-site-link"
        className="rounded border border-ink-500 bg-ink-800 px-2 py-0.5 text-[11px] font-semibold text-ink-100 hover:bg-ink-700"
        title="External results website generated from outputs/: Stage 1/2, uncertainty, ablations, gene activity on the cell body, correctness audit"
      >
        Results site
      </a>

      <div className="mx-1 h-5 w-px bg-ink-600" />

      <Chip kind="predicted" title={PREDICTED_DISCLAIMER}>
        PREDICTED
      </Chip>

      {prov ? (
        <div className="flex min-w-0 flex-1 items-center gap-3 overflow-hidden">
          <ProvItem
            label="dataset"
            value={shortVersion(prov.dataset_version)}
            title={`Dataset version: ${prov.dataset_version}`}
            testId="provenance-dataset"
          />
          <ProvItem
            label="checkpoint"
            value={shortHash(prov.model_checkpoint_hash)}
            title={`Model checkpoint hash: ${prov.model_checkpoint_hash}`}
            testId="provenance-checkpoint"
          />
          <ProvItem
            label="seed"
            value={prov.seed === null || prov.seed === undefined ? "—" : String(prov.seed)}
            title="Pipeline random seed"
            testId="provenance-seed"
          />
          <ProvItem
            label="calibration"
            value={prov.calibration_status ?? "none"}
            title="Conformal calibration status (fitted on the calibration split only)"
            testId="provenance-calibration"
          />
          <ProvItem
            label="commit"
            value={shortHash(prov.code_commit, 10)}
            title={`Code commit: ${prov.code_commit}`}
            testId="provenance-commit"
          />
        </div>
      ) : (
        <div className="min-w-0 flex-1 text-[11px] text-ink-400">
          {meQuery.isLoading ? "Loading provenance…" : "Provenance unavailable"}
        </div>
      )}

      <div className="flex items-center gap-1.5" title="Bearer token. Dev mode accepts dev:<role>:<subject> (viewer | analyst | admin).">
        <span className="text-[10px] uppercase tracking-wide text-ink-400">token</span>
        <input
          type="text"
          aria-label="Auth token"
          data-testid="token-input"
          value={token}
          onChange={(e) => setToken(e.target.value)}
          className="w-40 !bg-ink-950/70 !py-1 font-mono !text-[10px]"
          spellCheck={false}
          autoComplete="off"
        />
      </div>

      {dataset ? (
        <span className="hidden text-[10px] text-ink-400 2xl:inline" title="Genes × perturbations × control cells">
          {dataset.n_genes} genes · {dataset.n_perturbations} perturbations
        </span>
      ) : null}
    </header>
  );
}
