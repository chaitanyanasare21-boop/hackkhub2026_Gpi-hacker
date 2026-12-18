import { useEffect, useMemo, useRef, useState } from "react";
import embed from "vega-embed";
import type { EvalMetricsResponse } from "@vcell/contracts";
import { fmtCI, fmtPct } from "../../lib/format";
import { Chip, SectionTitle } from "../common";

const AXIS_COLOR = "#9fb2cc";
const GRID_COLOR = "rgba(107, 132, 168, 0.18)";

/**
 * Retrieval-rank histogram (Vega-Lite): for each held-out perturbation the true target is
 * ranked among all candidate genes by |PREDICTED Δ|; rank 1 = exact top hit. Chance
 * retrieval level is annotated explicitly for Recall@1 and Recall@5.
 */
export function RetrievalHistogram({ data }: { data: EvalMetricsResponse }) {
  const modelIds = useMemo(() => {
    const ids = Object.keys(data.metrics).filter((id) => data.metrics[id].available);
    const head = ids.filter((id) => id === data.headline_model);
    return [...head, ...ids.filter((id) => id !== data.headline_model)];
  }, [data]);

  const [modelId, setModelId] = useState(data.headline_model);
  const activeId = data.metrics[modelId]?.available ? modelId : data.headline_model;
  const model = data.metrics[activeId];
  const chartRef = useRef<HTMLDivElement>(null);
  const [chartError, setChartError] = useState<string | null>(null);

  const spec = useMemo(() => {
    const bins = model?.retrieval_histogram ?? [];
    const isHeadline = activeId === data.headline_model;
    return {
      $schema: "https://vega.github.io/schema/vega-lite/v5.json",
      width: 340,
      height: 140,
      background: "transparent",
      data: {
        values: bins.map((b) => ({
          bin_start: b.bin_start,
          bin_end: b.bin_end,
          count: b.count,
          label: `${b.bin_start}–${b.bin_end}`,
        })),
      },
      mark: { type: "bar", color: isHeadline ? "#7c5cff" : "#f2a33a", tooltip: true },
      encoding: {
        x: {
          field: "bin_start",
          type: "quantitative",
          title: "retrieval rank of the true perturbation (1 = best)",
          scale: { nice: false, zero: false, domainMin: 0.5 },
          axis: { labelColor: AXIS_COLOR, titleColor: AXIS_COLOR, gridColor: GRID_COLOR, tickColor: AXIS_COLOR },
        },
        x2: { field: "bin_end" },
        y: {
          field: "count",
          type: "quantitative",
          title: "held-out perturbations",
          axis: { labelColor: AXIS_COLOR, titleColor: AXIS_COLOR, gridColor: GRID_COLOR, tickColor: AXIS_COLOR },
        },
        tooltip: [
          { field: "label", type: "nominal", title: "rank bin" },
          { field: "count", type: "quantitative", title: "perturbations" },
        ],
      },
      config: {
        view: { stroke: null },
        axis: { domainColor: AXIS_COLOR, titleFontSize: 10, labelFontSize: 9, titlePadding: 6 },
      },
    };
  }, [model, activeId, data.headline_model]);

  useEffect(() => {
    const el = chartRef.current;
    if (!el || !model || model.retrieval_histogram.length === 0) return;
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
  }, [spec, model]);

  if (!model) {
    return (
      <div className="p-3 text-[11px] text-ink-400" data-testid="retrieval-panel">
        No retrieval metrics available.
      </div>
    );
  }

  return (
    <div className="space-y-2.5 p-2.5" data-testid="retrieval-panel">
      <SectionTitle
        right={
          <select
            aria-label="Model for retrieval histogram"
            data-testid="retrieval-model-select"
            value={activeId}
            onChange={(e) => setModelId(e.target.value)}
            className="!bg-ink-950/70 !py-0.5 !text-[10px]"
          >
            {modelIds.map((id) => (
              <option key={id} value={id}>
                {data.metrics[id].label}
              </option>
            ))}
          </select>
        }
      >
        Retrieval rank of the true perturbation
      </SectionTitle>

      {model.retrieval_histogram.length > 0 ? (
        <div className="rounded border border-ink-600 bg-[#070b14] p-1.5" data-testid="retrieval-chart">
          <div ref={chartRef} className="w-full" />
          {chartError ? (
            <div className="p-2 text-[10px] text-accent-danger">Chart failed to render: {chartError}</div>
          ) : null}
        </div>
      ) : (
        <div className="text-[11px] text-ink-400">This model has no held-out retrieval histogram (not available).</div>
      )}

      <div className="rounded border border-ink-600 bg-ink-950/40 p-2 text-[10px] leading-snug text-ink-300" data-testid="retrieval-chance">
        <div className="mb-1 flex flex-wrap items-center gap-1.5">
          <Chip kind="predicted">Chance annotation</Chip>
          <span>
            {model.n_heldout} held-out candidate targets · random retrieval would give Recall@1 ={" "}
            <span className="font-mono text-ink-100" data-testid="chance-recall-1">
              {fmtPct(model.chance_recall_at_1, 1)}
            </span>{" "}
            and Recall@5 ={" "}
            <span className="font-mono text-ink-100">{fmtPct(model.chance_recall_at_5, 1)}</span>.
          </span>
        </div>
        <div>
          <span className="font-semibold text-ink-100">{model.label}</span>: Recall@1{" "}
          <span className="font-mono text-ink-100">{fmtCI(model.recall_at_1, "pct", 1)}</span> · Recall@5{" "}
          <span className="font-mono text-ink-100">{fmtCI(model.recall_at_5, "pct", 1)}</span> (95% bootstrap CIs).
        </div>
        <div className="mt-1 text-ink-400">
          Ranks are computed in the backend by ordering all genes by |PREDICTED Δ| and locating the perturbed target.
          Chance is derived analytically from the candidate count, not estimated from the data.
        </div>
      </div>

      <div>
        <SectionTitle>Recall beside baselines (same held-out perturbations)</SectionTitle>
        <div className="vcell-scroll overflow-x-auto rounded border border-ink-600">
          <table className="vcell-table min-w-[420px]" data-testid="retrieval-table">
            <thead>
              <tr>
                <th>Model</th>
                <th className="text-right">Recall@1 [CI]</th>
                <th className="text-right">Recall@5 [CI]</th>
                <th className="text-right">Chance@1</th>
                <th className="text-right">Chance@5</th>
              </tr>
            </thead>
            <tbody>
              {modelIds.map((id) => {
                const m = data.metrics[id];
                return (
                  <tr
                    key={id}
                    data-testid={`retrieval-row-${id}`}
                    className={id === data.headline_model ? "bg-accent-predicted/10" : undefined}
                  >
                    <td>
                      <div className="flex items-center gap-1">
                        <span className={id === data.headline_model ? "font-semibold text-ink-100" : "text-ink-200"}>
                          {m.label}
                        </span>
                        {id === data.headline_model ? (
                          <Chip kind="predicted">headline</Chip>
                        ) : (
                          <Chip kind="baseline">Baseline</Chip>
                        )}
                      </div>
                    </td>
                    <td className="text-right font-mono">{fmtCI(m.recall_at_1, "pct", 1)}</td>
                    <td className="text-right font-mono">{fmtCI(m.recall_at_5, "pct", 1)}</td>
                    <td className="text-right font-mono text-ink-400">{fmtPct(m.chance_recall_at_1, 1)}</td>
                    <td className="text-right font-mono text-ink-400">{fmtPct(m.chance_recall_at_5, 1)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
