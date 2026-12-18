import { useCallback, useEffect, useMemo, useRef } from "react";
import { Canvas } from "@react-three/fiber";
import * as THREE from "three";
import * as Slider from "@radix-ui/react-slider";
import * as Switch from "@radix-ui/react-switch";
import type { Mode } from "@vcell/contracts";
import { useGenes, useLayout, usePrediction } from "../api/queries";
import { useAppStore, type SliceAxis } from "../store/useAppStore";
import { createPickContext, disposePickContext, type PickContext } from "../scene/picking";
import { MODE_META, expressionPercentiles, modeValues } from "../scene/sceneMath";
import { legendGradient } from "../lib/colors";
import { fmtNum, fmtSigned, shortHash } from "../lib/format";
import { OBSERVED_DISCLAIMER, PREDICTED_DISCLAIMER, SCHEMATIC_DISCLAIMER } from "../lib/methods";
import { CellSceneContents } from "./cell/CellScene";
import { Chip, ErrorBox, Spinner } from "./common";

const MODE_ORDER: Mode[] = ["predicted", "observed", "difference", "uncertainty"];
const MODE_BUTTON: Record<Mode, string> = {
  predicted: "Predicted",
  observed: "Observed",
  difference: "Difference",
  uncertainty: "Uncertainty",
};
const MODE_TITLE: Record<Mode, string> = {
  predicted: "PREDICTED ensemble mean standardized delta",
  observed: "OBSERVED standardized delta from the held-out screen",
  difference: "Residual PREDICTED − OBSERVED (held-out perturbations only)",
  uncertainty: "PREDICTED calibrated SD (ensemble uncertainty)",
};

function fitText(ctx: CanvasRenderingContext2D, text: string, maxWidth: number): string {
  if (ctx.measureText(text).width <= maxWidth) return text;
  let lo = 0;
  let hi = text.length;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (ctx.measureText(`${text.slice(0, mid)}…`).width <= maxWidth) lo = mid;
    else hi = mid - 1;
  }
  return `${text.slice(0, lo)}…`;
}

export function Viewport() {
  const datasetId = useAppStore((s) => s.datasetId);
  const perturbationId = useAppStore((s) => s.selectedPerturbationId);
  const mode = useAppStore((s) => s.mode);
  const slice = useAppStore((s) => s.slice);
  const lodMode = useAppStore((s) => s.lodMode);
  const searchQuery = useAppStore((s) => s.searchQuery);
  const hoveredGeneId = useAppStore((s) => s.hoveredGeneId);
  const propagationVersion = useAppStore((s) => s.propagationVersion);
  const exportsPng = useAppStore((s) => s.exports.png);
  const setMode = useAppStore((s) => s.setMode);
  const setSlice = useAppStore((s) => s.setSlice);
  const setLodMode = useAppStore((s) => s.setLodMode);

  const layoutQuery = useLayout(datasetId);
  const genesQuery = useGenes(datasetId);
  const predictionQuery = usePrediction(perturbationId, datasetId);
  const layout = layoutQuery.data ?? null;
  const prediction = predictionQuery.data ?? null;

  const pickCtxRef = useRef<PickContext | null>(null);
  if (!pickCtxRef.current) pickCtxRef.current = createPickContext();
  const glRef = useRef<THREE.WebGLRenderer | null>(null);
  const controlsRef = useRef<any>(null);
  const lodStateRef = useRef(false);
  const clusterFocusRef = useRef({ cluster: -1, version: 0 });

  useEffect(() => {
    const ctx = pickCtxRef.current;
    return () => {
      if (ctx) disposePickContext(ctx);
    };
  }, []);

  // If the selected mode is unavailable for the active perturbation (e.g. OBSERVED on a
  // training-split perturbation), fall back to PREDICTED instead of showing an empty field.
  useEffect(() => {
    if (!prediction) return;
    if (!prediction.header.mode_availability[mode]) setMode("predicted");
  }, [prediction, mode, setMode]);

  const mapping = useMemo(() => {
    const n = layout ? Math.floor(layout.positions.length / 3) : 0;
    const genes = genesQuery.data?.genes ?? [];
    if (n > 0 && genes.length === n) {
      const e = expressionPercentiles(genes);
      return { geneIds: e.geneIds, geneIndexById: e.geneIndexById, exprNorm: e.exprNorm };
    }
    const ids = new Int32Array(n);
    const map = new Map<number, number>();
    for (let i = 0; i < n; i += 1) {
      ids[i] = i;
      map.set(i, i);
    }
    return { geneIds: ids, geneIndexById: map, exprNorm: null as Float32Array | null };
  }, [layout, genesQuery.data]);

  const searchMatch = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return null;
    const genes = genesQuery.data?.genes ?? [];
    const n = mapping.geneIds.length;
    const out = new Uint8Array(n);
    if (genes.length === n) {
      for (let i = 0; i < n; i += 1) {
        const g = genes[i];
        out[i] = g.symbol.toLowerCase().includes(q) || String(g.gene_id) === q ? 1 : 0;
      }
    } else {
      out.fill(1);
    }
    return out;
  }, [searchQuery, genesQuery.data, mapping]);

  const geneById = useMemo(() => {
    const m = new Map<number, { gene_id: number; symbol: string; community: number; expression_mean: number }>();
    for (const g of genesQuery.data?.genes ?? []) m.set(g.gene_id, g);
    return m;
  }, [genesQuery.data]);

  const legend = useMemo(() => {
    if (!prediction) return null;
    const values = modeValues(prediction, mode);
    let vmax = 0;
    for (let i = 0; i < values.length; i += 1) {
      const a = Math.abs(values[i]);
      if (Number.isFinite(a) && a > vmax) vmax = a;
    }
    if (vmax < 1e-6) vmax = 1;
    return { vmax, meta: MODE_META[mode] };
  }, [prediction, mode]);

  const hover = useMemo(() => {
    if (hoveredGeneId === null || !prediction) return null;
    const idx = mapping.geneIndexById.get(hoveredGeneId) ?? hoveredGeneId;
    if (idx < 0 || idx >= prediction.predictedMean.length) return null;
    const gene = geneById.get(hoveredGeneId);
    return {
      geneId: hoveredGeneId,
      symbol: gene?.symbol ?? `gene ${hoveredGeneId}`,
      community: gene?.community ?? null,
      predicted: prediction.predictedMean[idx],
      sdCal: prediction.predictedSdCal[idx],
      observed: prediction.observed ? prediction.observed[idx] : null,
      baselineMean: prediction.baselineMean ? prediction.baselineMean[idx] : null,
    };
  }, [hoveredGeneId, prediction, mapping, geneById]);

  const exportPng = useCallback(() => {
    const gl = glRef.current;
    if (!gl) return;
    const src = gl.domElement;
    if (src.width < 2 || src.height < 2) return;
    const header = prediction ? prediction.header : null;
    const scale = Math.max(1, Math.min(2, src.width / 1200));
    const lines = [
      `VirtualCell3D — ${MODE_META[mode].label}${header ? ` — ${header.perturbation_id} (target ${header.target_symbol})` : ""}`,
      header
        ? `dataset ${header.dataset_version} · checkpoint ${shortHash(header.provenance.model_checkpoint_hash, 16)} · commit ${header.provenance.code_commit} · seed ${header.provenance.seed ?? "n/a"} · calibration ${header.provenance.calibration_status ?? "n/a"}`
        : "no perturbation selected",
      mode === "observed" || mode === "difference" ? OBSERVED_DISCLAIMER : PREDICTED_DISCLAIMER,
      SCHEMATIC_DISCLAIMER,
      `Exported ${new Date().toISOString()}`,
    ];
    const lineStep = Math.round(13 * scale);
    const footer = Math.round(14 * scale) + lines.length * lineStep + 6;
    const out = document.createElement("canvas");
    out.width = src.width;
    out.height = src.height + footer;
    const ctx = out.getContext("2d");
    if (!ctx) return;
    ctx.fillStyle = "#05080f";
    ctx.fillRect(0, 0, out.width, out.height);
    ctx.drawImage(src, 0, 0);
    ctx.fillStyle = "#c8d5e6";
    ctx.font = `${Math.round(11 * scale)}px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace`;
    const maxWidth = out.width - Math.round(24 * scale);
    lines.forEach((line, i) => {
      ctx.fillText(fitText(ctx, line, maxWidth), Math.round(12 * scale), src.height + Math.round(18 * scale) + i * lineStep);
    });
    try {
      const a = document.createElement("a");
      a.href = out.toDataURL("image/png");
      a.download = `virtualcell3d_${header ? header.perturbation_id : "viewport"}_${mode}.png`;
      a.click();
    } catch (err) {
      console.error("PNG export failed", err);
    }
  }, [mode, prediction]);

  const lastPng = useRef(0);
  useEffect(() => {
    if (exportsPng === lastPng.current) return;
    lastPng.current = exportsPng;
    if (exportsPng > 0) exportPng();
  }, [exportsPng, exportPng]);

  const header = prediction ? prediction.header : null;
  const avail = header ? header.mode_availability : null;
  const layoutDisclaimer =
    layout && layout.header.disclaimer && layout.header.disclaimer !== SCHEMATIC_DISCLAIMER
      ? ` ${layout.header.disclaimer}`
      : "";

  return (
    <div className="relative h-full w-full overflow-hidden bg-ink-950" data-testid="viewport">
      {layout ? (
        <Canvas
          gl={{ antialias: true, preserveDrawingBuffer: true, powerPreference: "high-performance" }}
          camera={{ position: [0, 0, 2.85], fov: 45, near: 0.05, far: 50 }}
          dpr={[1, 2]}
          onCreated={({ gl }) => {
            glRef.current = gl;
            gl.localClippingEnabled = true;
            gl.domElement.style.outline = "none";
          }}
        >
          <CellSceneContents
            layout={layout}
            prediction={prediction}
            mode={mode}
            slice={slice}
            pickCtx={pickCtxRef.current}
            controlsRef={controlsRef}
            lodStateRef={lodStateRef}
            clusterFocusRef={clusterFocusRef}
            geneIds={mapping.geneIds}
            geneIndexById={mapping.geneIndexById}
            exprNorm={mapping.exprNorm}
            searchMatch={searchMatch}
            propagationVersion={propagationVersion}
          />
        </Canvas>
      ) : null}

      {!layout && !layoutQuery.error ? (
        <div className="absolute inset-0 flex items-center justify-center">
          <Spinner label="Decoding gene layout bundle…" />
        </div>
      ) : null}

      {layoutQuery.error ? (
        <div className="absolute inset-0 flex items-center justify-center p-6">
          <ErrorBox title="Gene layout failed to load" error={layoutQuery.error} onRetry={() => void layoutQuery.refetch()} />
        </div>
      ) : null}

      {/* ------------------------------------------------ mode toolbar */}
      <div className="pointer-events-auto absolute left-3 top-3 flex flex-col gap-2">
        <div className="vcell-panel flex items-center gap-1 rounded-lg p-1.5" role="toolbar" aria-label="Color mode">
          {MODE_ORDER.map((m) => {
            const enabled = Boolean(prediction) && (avail ? avail[m] : false);
            const active = mode === m;
            return (
              <button
                key={m}
                type="button"
                data-testid={`mode-${m}`}
                disabled={!enabled}
                title={MODE_TITLE[m]}
                onClick={() => setMode(m)}
                className={`rounded px-2.5 py-1 text-[11px] font-semibold transition-colors ${
                  active
                    ? "bg-accent-predicted/25 text-ink-100 ring-1 ring-accent-predicted"
                    : enabled
                      ? "text-ink-200 hover:bg-ink-700"
                      : "cursor-not-allowed text-ink-500"
                }`}
              >
                {MODE_BUTTON[m]}
              </button>
            );
          })}
        </div>

        {/* ---------------------------------------------- slice + LOD controls */}
        <div className="vcell-panel flex items-center gap-3 rounded-lg px-2.5 py-1.5 text-[11px] text-ink-300">
          <label className="flex items-center gap-1.5" title="Clip the cell by an axis-aligned plane">
            <Switch.Root
              checked={slice.enabled}
              onCheckedChange={(v) => setSlice({ enabled: v })}
              data-testid="slice-toggle"
              className="relative h-4 w-8 rounded-full bg-ink-600 transition-colors data-[state=checked]:bg-accent-predicted"
            >
              <Switch.Thumb className="block h-3 w-3 translate-x-0.5 rounded-full bg-ink-100 transition-transform data-[state=checked]:translate-x-[18px]" />
            </Switch.Root>
            <span>Slice</span>
          </label>
          <select
            aria-label="Slice axis"
            value={slice.axis}
            disabled={!slice.enabled}
            onChange={(e) => setSlice({ axis: e.target.value as SliceAxis })}
            className="!py-0.5"
          >
            <option value="x">X</option>
            <option value="y">Y</option>
            <option value="z">Z</option>
          </select>
          <Slider.Root
            className="relative flex h-4 w-32 touch-none select-none items-center"
            min={-0.9}
            max={0.9}
            step={0.01}
            value={[slice.offset]}
            onValueChange={(v) => setSlice({ offset: v[0] ?? 0 })}
            disabled={!slice.enabled}
            aria-label="Slice offset"
          >
            <Slider.Track className="relative h-1 grow rounded bg-ink-600">
              <Slider.Range className="absolute h-full rounded bg-accent-predicted" />
            </Slider.Track>
            <Slider.Thumb className="block h-3 w-3 rounded-full border border-accent-predicted bg-ink-100" />
          </Slider.Root>
          <span className="w-10 font-mono text-ink-400">{fmtSigned(slice.offset, 2)}</span>
          <span className="h-4 w-px bg-ink-600" />
          <span className="text-ink-400">LOD</span>
          {(["auto", "full", "clusters"] as const).map((m) => (
            <button
              key={m}
              type="button"
              data-testid={`lod-${m}`}
              onClick={() => setLodMode(m)}
              className={`rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase ${
                lodMode === m ? "bg-ink-600 text-ink-100" : "text-ink-400 hover:text-ink-100"
              }`}
            >
              {m}
            </button>
          ))}
        </div>
      </div>

      {/* ------------------------------------------------ prediction status */}
      {perturbationId && predictionQuery.isLoading ? (
        <div className="vcell-panel absolute left-1/2 top-3 -translate-x-1/2 rounded-lg px-3 py-1.5">
          <Spinner label="Decoding PREDICTED bundle in worker…" />
        </div>
      ) : null}
      {predictionQuery.error ? (
        <div className="absolute bottom-3 left-3 w-80">
          <ErrorBox title="Prediction bundle failed" error={predictionQuery.error} onRetry={() => void predictionQuery.refetch()} />
        </div>
      ) : null}
      {!perturbationId && layout ? (
        <div className="vcell-panel absolute left-1/2 top-3 -translate-x-1/2 rounded-lg px-3 py-1.5 text-[11px] text-ink-300" data-testid="no-perturbation-hint">
          Select a perturbation on the left to load its PREDICTED transcriptome shift.
        </div>
      ) : null}

      {/* ------------------------------------------------ hover card */}
      {hover ? (
        <div
          className="vcell-panel pointer-events-none absolute right-3 top-3 w-64 rounded-lg p-2.5 text-[11px]"
          data-testid="hover-card"
        >
          <div className="mb-1 flex items-center justify-between gap-2">
            <span className="font-mono text-xs font-semibold text-ink-100">{hover.symbol}</span>
            <span className="text-ink-400">gene #{hover.geneId}{hover.community !== null ? ` · community ${hover.community}` : ""}</span>
          </div>
          <div className="grid grid-cols-[auto_1fr] items-center gap-x-2 gap-y-1">
            <Chip kind="predicted">Predicted</Chip>
            <span className="text-right font-mono text-ink-100">{fmtSigned(hover.predicted, 3)}</span>
            <Chip kind="predicted" title="Conformal-calibrated ensemble SD">SD (cal.)</Chip>
            <span className="text-right font-mono text-ink-200">{fmtNum(hover.sdCal, 3)}</span>
            {hover.observed !== null ? (
              <>
                <Chip kind="observed">Observed</Chip>
                <span className="text-right font-mono text-ink-100">{fmtSigned(hover.observed, 3)}</span>
              </>
            ) : null}
            {hover.baselineMean !== null ? (
              <>
                <Chip kind="baseline">Mean baseline</Chip>
                <span className="text-right font-mono text-ink-200">{fmtSigned(hover.baselineMean, 3)}</span>
              </>
            ) : null}
          </div>
          <div className="mt-1 text-[10px] text-ink-400">
            Mode: {MODE_META[mode].label}. Click to inspect in the right panel.
          </div>
        </div>
      ) : null}

      {/* ------------------------------------------------ legend */}
      {legend ? (
        <div className="vcell-panel pointer-events-none absolute bottom-3 right-3 w-64 rounded-lg p-2.5" data-testid="legend">
          <div className="mb-1 flex items-center justify-between gap-2">
            <span className="text-[10px] font-semibold uppercase tracking-wide text-ink-300">{legend.meta.legendTitle}</span>
            {mode === "observed" ? (
              <Chip kind="observed">Observed</Chip>
            ) : mode === "difference" ? (
              <Chip kind="warning">Residual</Chip>
            ) : (
              <Chip kind="predicted">Predicted</Chip>
            )}
          </div>
          <div className="h-2.5 w-full rounded-sm" style={{ background: legendGradient(legend.meta.kind) }} />
          <div className="mt-1 flex justify-between font-mono text-[10px] text-ink-400">
            <span>{legend.meta.legendLow} ({legend.meta.kind === "sequential" ? "0" : fmtSigned(-legend.vmax, 2)})</span>
            <span>{legend.meta.legendHigh} ({fmtSigned(legend.vmax, 2)})</span>
          </div>
          <div className="mt-1.5 text-[10px] leading-snug text-ink-400">
            Node size = expression percentile; halo = PREDICTED uncertainty. Amber octahedron = perturbed target gene.
          </div>
        </div>
      ) : null}

      {/* ------------------------------------------------ persistent disclaimer */}
      <div
        className="vcell-panel pointer-events-none absolute bottom-3 left-3 max-w-[46%] rounded-lg px-2.5 py-1.5 text-[10px] leading-snug text-ink-300"
        data-testid="schematic-disclaimer"
      >
        {SCHEMATIC_DISCLAIMER}
        {layoutDisclaimer}
      </div>
    </div>
  );
}
