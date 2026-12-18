import { useEffect, useMemo, useRef, useState } from "react";
import { DeckGL } from "@deck.gl/react";
import { OrthographicView } from "@deck.gl/core";
import { LineLayer, ScatterplotLayer } from "@deck.gl/layers";
import type { GeneSummary } from "@vcell/contracts";
import type { DecodedPrediction } from "../../api/queries";
import { useAppStore } from "../../store/useAppStore";
import { divergingRgb, legendGradient } from "../../lib/colors";
import { clamp, fmtNum, fmtSigned } from "../../lib/format";
import { OBSERVED_DISCLAIMER, PREDICTED_DISCLAIMER, SCATTER_NOTE, TRAIN_SPLIT_NOTE } from "../../lib/methods";
import { Chip, SectionTitle } from "../common";

interface ScatterDatum {
  geneId: number;
  symbol: string;
  obs: number;
  pred: number;
  sdCal: number;
  residual: number;
}

interface GridLine {
  source: [number, number];
  target: [number, number];
  kind: "grid" | "axis" | "diag";
}

/**
 * PREDICTED vs OBSERVED scatter for one held-out perturbation (deck.gl).
 * x = OBSERVED standardized delta, y = PREDICTED ensemble mean, one point per gene;
 * color = residual (PREDICTED − OBSERVED) on a diverging scale.
 */
export function PredictedObservedScatter({
  prediction,
  genes,
}: {
  prediction: DecodedPrediction | null;
  genes: GeneSummary[];
}) {
  const selectedGeneId = useAppStore((s) => s.selectedGeneId);
  const hoveredGeneId = useAppStore((s) => s.hoveredGeneId);
  const selectGene = useAppStore((s) => s.selectGene);
  const focusGene = useAppStore((s) => s.focusGene);
  const setHoveredGene = useAppStore((s) => s.setHoveredGene);

  const containerRef = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ width: 380, height: 280 });
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const update = () => {
      const r = el.getBoundingClientRect();
      setSize({
        width: Math.max(240, Math.floor(r.width)),
        height: Math.max(220, Math.floor(r.height)),
      });
    };
    update();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const rows = useMemo<ScatterDatum[]>(() => {
    if (!prediction || !prediction.observed) return [];
    const obs = prediction.observed;
    const pred = prediction.predictedMean;
    const sd = prediction.predictedSdCal;
    const n = Math.min(obs.length, pred.length);
    const geneAt = (i: number): GeneSummary | undefined => (genes.length > i ? genes[i] : undefined);
    const out: ScatterDatum[] = [];
    for (let i = 0; i < n; i += 1) {
      const o = obs[i];
      const p = pred[i];
      if (!Number.isFinite(o) || !Number.isFinite(p)) continue;
      const g = geneAt(i);
      out.push({
        geneId: g ? g.gene_id : i,
        symbol: g ? g.symbol : `gene ${i}`,
        obs: o,
        pred: p,
        sdCal: Number.isFinite(sd[i]) ? sd[i] : 0,
        residual: p - o,
      });
    }
    return out;
  }, [prediction, genes]);

  const domain = useMemo(() => {
    let maxAbs = 0;
    let residMax = 0;
    for (const d of rows) {
      maxAbs = Math.max(maxAbs, Math.abs(d.obs), Math.abs(d.pred));
      residMax = Math.max(residMax, Math.abs(d.residual));
    }
    const half = Math.max(0.5, maxAbs * 1.08);
    return { min: -half, max: half, span: half * 2, residMax: residMax > 1e-6 ? residMax : 1 };
  }, [rows]);

  const grid = useMemo<GridLine[]>(() => {
    const { min, max } = domain;
    const ticks = [min, min / 2, 0, max / 2, max];
    const lines: GridLine[] = [];
    for (const t of ticks) {
      const kind: GridLine["kind"] = t === 0 ? "axis" : "grid";
      lines.push({ source: [t, min], target: [t, max], kind });
      lines.push({ source: [min, t], target: [max, t], kind });
    }
    lines.push({ source: [min, min], target: [max, max], kind: "diag" });
    return lines;
  }, [domain]);

  const hoveredDatum = useMemo(
    () => (hoveredGeneId === null ? null : rows.find((d) => d.geneId === hoveredGeneId) ?? null),
    [hoveredGeneId, rows],
  );
  const selectedDatum = useMemo(
    () => (selectedGeneId === null ? null : rows.find((d) => d.geneId === selectedGeneId) ?? null),
    [selectedGeneId, rows],
  );

  const layers = useMemo(() => {
    if (rows.length === 0) return [];
    const gridLayer = new LineLayer<GridLine>({
      id: "scatter-grid",
      data: grid,
      getSourcePosition: (d): [number, number] => d.source,
      getTargetPosition: (d): [number, number] => d.target,
      getColor: (d): [number, number, number, number] =>
        d.kind === "diag"
          ? [242, 163, 58, 170]
          : d.kind === "axis"
            ? [159, 178, 204, 130]
            : [107, 132, 168, 45],
      getWidth: (d): number => (d.kind === "diag" ? 1.4 : 1),
      widthUnits: "pixels",
      pickable: false,
    });

    const pointLayer = new ScatterplotLayer<ScatterDatum>({
      id: "scatter-points",
      data: rows,
      pickable: true,
      radiusUnits: "pixels",
      radiusMinPixels: 1.5,
      radiusMaxPixels: 14,
      antialiasing: true,
      stroked: true,
      filled: true,
      lineWidthUnits: "pixels",
      lineWidthMinPixels: 0.5,
      getPosition: (d): [number, number] => [d.obs, d.pred],
      getRadius: (d): number => (d.geneId === selectedGeneId ? 6 : d.geneId === hoveredGeneId ? 4.6 : 2.6),
      getFillColor: (d): [number, number, number, number] => {
        if (d.geneId === selectedGeneId) return [255, 255, 255, 255];
        const rgb = divergingRgb(clamp(d.residual / domain.residMax, -1, 1));
        return [Math.round(rgb[0] * 255), Math.round(rgb[1] * 255), Math.round(rgb[2] * 255), 225];
      },
      getLineColor: (d): [number, number, number, number] =>
        d.geneId === selectedGeneId ? [255, 204, 77, 255] : [7, 11, 20, 200],
      getLineWidth: (d): number => (d.geneId === selectedGeneId ? 2 : 0.6),
      updateTriggers: {
        getRadius: [selectedGeneId, hoveredGeneId],
        getFillColor: [selectedGeneId, domain.residMax],
        getLineColor: [selectedGeneId],
      },
      onHover: (info) => {
        setHoveredGene(info.object ? info.object.geneId : null);
      },
      onClick: (info) => {
        if (info.object) selectGene(info.object.geneId);
      },
    });

    return [gridLayer, pointLayer];
  }, [rows, grid, domain.residMax, selectedGeneId, hoveredGeneId, setHoveredGene, selectGene]);

  // Must stay above the early returns below: calling useMemo only when observed data
  // exists violates the rules of hooks when switching between train and held-out rows.
  const scatterView = useMemo(() => new OrthographicView({ id: "scatter", flipY: false }), []);

  if (!prediction) {
    return (
      <div className="p-3 text-[11px] text-ink-400" data-testid="scatter-panel">
        <SectionTitle>PREDICTED vs OBSERVED</SectionTitle>
        Select a perturbation to compare its PREDICTED transcriptome shift with OBSERVED data (held-out splits only).
      </div>
    );
  }

  if (rows.length === 0) {
    return (
      <div className="space-y-2 p-2.5" data-testid="scatter-panel">
        <SectionTitle>PREDICTED vs OBSERVED</SectionTitle>
        <div
          className="rounded border border-ink-600 bg-ink-950/50 p-2.5 text-[11px] leading-snug text-ink-300"
          data-testid="scatter-unavailable"
        >
          <div className="mb-1 flex items-center gap-1.5">
            <Chip kind="predicted">Predicted</Chip>
            <Chip kind="neutral">OBSERVED unavailable</Chip>
          </div>
          OBSERVED data exists only for held-out perturbations (val / calib / test). This perturbation is in the{" "}
          <span className="font-mono">{prediction.header.split}</span> split. {TRAIN_SPLIT_NOTE}
        </div>
      </div>
    );
  }

  const { min, max, span } = domain;
  const zoom = Math.log2(Math.min(size.width, size.height) / (span * 1.18));

  return (
    <div className="space-y-2 p-2.5" data-testid="scatter-panel">
      <SectionTitle
        right={
          <>
            <Chip kind="predicted" title={PREDICTED_DISCLAIMER}>
              y: PREDICTED
            </Chip>
            <Chip kind="observed" title={OBSERVED_DISCLAIMER}>
              x: OBSERVED
            </Chip>
          </>
        }
      >
        PREDICTED vs OBSERVED · {prediction.header.perturbation_id}
      </SectionTitle>

      <div
        ref={containerRef}
        className="relative w-full overflow-hidden rounded border border-ink-600 bg-[#070b14]"
        style={{ height: 280 }}
      >
        <DeckGL
          key={`${prediction.header.perturbation_id}-${size.width}-${size.height}`}
          width={size.width}
          height={size.height}
          views={scatterView}
          layers={layers}
          controller={true}
          initialViewState={{ target: [(min + max) / 2, (min + max) / 2, 0], zoom }}
          style={{ position: "absolute", left: "0px", top: "0px" }}
        />
        <div className="pointer-events-none absolute left-2 top-1.5 text-[9px] font-semibold uppercase tracking-wide text-ink-400">
          PREDICTED Δ (y)
        </div>
        <div className="pointer-events-none absolute bottom-1.5 right-2 text-[9px] font-semibold uppercase tracking-wide text-ink-400">
          OBSERVED Δ (x)
        </div>
        <div className="pointer-events-none absolute bottom-1.5 left-2 font-mono text-[9px] text-ink-400">
          {fmtNum(min, 2)} … {fmtNum(max, 2)}
        </div>
        <div className="pointer-events-none absolute right-2 top-1.5 font-mono text-[9px] text-ink-400">
          n = {rows.length} genes · diagonal = perfect agreement
        </div>
      </div>

      <div className="flex items-center gap-2 text-[10px] text-ink-400">
        <span>residual</span>
        <span className="font-mono text-ink-300">{fmtSigned(-domain.residMax, 2)}</span>
        <span className="h-2 flex-1 rounded-sm" style={{ background: legendGradient("diverging") }} />
        <span className="font-mono text-ink-300">{fmtSigned(domain.residMax, 2)}</span>
        <span>(PREDICTED − OBSERVED)</span>
      </div>

      <div className="min-h-[18px] font-mono text-[10px] text-ink-300" data-testid="scatter-hover">
        {hoveredDatum
          ? `${hoveredDatum.symbol}: PREDICTED ${fmtSigned(hoveredDatum.pred, 3)} · OBSERVED ${fmtSigned(hoveredDatum.obs, 3)} · residual ${fmtSigned(hoveredDatum.residual, 3)} · SD(cal.) ${fmtNum(hoveredDatum.sdCal, 3)}`
          : selectedDatum
            ? `selected ${selectedDatum.symbol}: PREDICTED ${fmtSigned(selectedDatum.pred, 3)} · OBSERVED ${fmtSigned(selectedDatum.obs, 3)} · residual ${fmtSigned(selectedDatum.residual, 3)}`
            : "Hover a point to read its values; click to select the gene (double-click in the 3D viewport or press Focus to fly to it)."}
      </div>

      <div className="flex flex-wrap items-center gap-1.5">
        <button
          type="button"
          disabled={selectedGeneId === null}
          onClick={() => selectedGeneId !== null && focusGene(selectedGeneId)}
          className="rounded border border-ink-500 px-2 py-0.5 text-[10px] text-ink-100 hover:bg-ink-700 disabled:cursor-not-allowed disabled:opacity-40"
        >
          Focus selected gene
        </button>
        <span className="text-[10px] leading-snug text-ink-400">{SCATTER_NOTE}</span>
      </div>
    </div>
  );
}
