import { useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { Canvas } from "@react-three/fiber";
import type { LayoutHeader, PredictionHeader, Provenance } from "@vcell/contracts";
import type { DecodedLayout, DecodedPrediction } from "./api/queries";
import { CellSceneContents } from "./components/cell/CellScene";
import { POINTS_THRESHOLD } from "./scene/sceneMath";
import { createPickContext, disposePickContext, type PickContext } from "./scene/picking";
import { useAppStore, type SliceState } from "./store/useAppStore";
import { SCHEMATIC_DISCLAIMER } from "./lib/methods";
import "./index.css";

/**
 * Frame-time benchmark for the 25k-node path (T6.5).
 * Renders synthetic genes through the exact production scene (CellSceneContents → GeneField →
 * buildGeneObjects) with per-instance typed arrays, ref-driven uniforms and no React state
 * updates per frame. Measures rAF frame intervals after a warmup and publishes
 * window.__VCELL_BENCH__ = { done, nodes, frames, p50, p95, p99, mean, max, fps, pass, ... }.
 * scripts/perf-benchmark.mjs drives this page with Playwright and asserts p95 <= 16.7 ms.
 */

const N_CLUSTERS = 24;
const TARGET_P95_MS = 16.7;
const NO_SLICE: SliceState = { enabled: false, axis: "x", offset: 0 };
const PROVENANCE: Provenance = {
  dataset_version: "benchmark-synthetic",
  model_checkpoint_hash: "sha256:benchmark-synthetic",
  code_commit: "benchmark",
  seed: 13,
  calibration_status: "benchmark",
};

interface BenchResult {
  done: true;
  nodes: number;
  clusters: number;
  frames: number;
  warmupFrames: number;
  p50: number;
  p95: number;
  p99: number;
  mean: number;
  max: number;
  fps: number;
  thresholdMs: number;
  pass: boolean;
  kind: "points" | "instanced";
  renderer: string;
  dpr: number;
  note: string;
}

declare global {
  interface Window {
    __VCELL_BENCH__?: Partial<Omit<BenchResult, "done">> & { done: boolean };
  }
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function percentile(sorted: number[], p: number): number {
  if (sorted.length === 0) return Number.NaN;
  const idx = (sorted.length - 1) * p;
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
}

function buildSynthetic(n: number, nClusters: number, seed: number) {
  const rnd = mulberry32(seed);
  const positions = new Float32Array(n * 3);
  const clusters = new Float32Array(n);
  const sums = new Float64Array(nClusters * 3);
  const counts = new Uint32Array(nClusters);
  const r0 = 0.26;
  const r1 = 0.96;

  for (let i = 0; i < n; i += 1) {
    // Uniform-in-volume shell placement between the nucleus radius and the membrane.
    const u = rnd();
    const r = Math.cbrt(r0 ** 3 + u * (r1 ** 3 - r0 ** 3));
    const cosT = 2 * rnd() - 1;
    const sinT = Math.sqrt(Math.max(0, 1 - cosT * cosT));
    const phi = 2 * Math.PI * rnd();
    const x = r * sinT * Math.cos(phi);
    const y = r * sinT * Math.sin(phi);
    const z = r * cosT;
    positions[i * 3] = x;
    positions[i * 3 + 1] = y;
    positions[i * 3 + 2] = z;

    // Angular sectors as synthetic communities so cluster centroids spread over the shell.
    const c = Math.min(nClusters - 1, Math.floor((phi / (2 * Math.PI)) * nClusters));
    clusters[i] = c;
    sums[c * 3] += x;
    sums[c * 3 + 1] += y;
    sums[c * 3 + 2] += z;
    counts[c] += 1;
  }

  const centroids = new Float32Array(nClusters * 3);
  for (let c = 0; c < nClusters; c += 1) {
    const k = Math.max(1, counts[c]);
    centroids[c * 3] = sums[c * 3] / k;
    centroids[c * 3 + 1] = sums[c * 3 + 1] / k;
    centroids[c * 3 + 2] = sums[c * 3 + 2] / k;
  }

  const predictedMean = new Float32Array(n);
  const predictedSd = new Float32Array(n);
  const predictedSdCal = new Float32Array(n);
  const baselineMean = new Float32Array(n);
  const baselineRidge = new Float32Array(n);
  const baselineKnn = new Float32Array(n);
  const observed = new Float32Array(n);
  const exprNorm = new Float32Array(n);
  for (let i = 0; i < n; i += 1) {
    predictedMean[i] = (rnd() * 2 - 1) * 1.6;
    const sd = 0.15 + rnd() * 0.45;
    predictedSd[i] = sd;
    predictedSdCal[i] = sd * 0.95;
    baselineMean[i] = (rnd() * 2 - 1) * 0.25;
    baselineRidge[i] = (rnd() * 2 - 1) * 0.9;
    baselineKnn[i] = (rnd() * 2 - 1) * 1.1;
    observed[i] = predictedMean[i] * 0.55 + (rnd() * 2 - 1) * 0.6;
    exprNorm[i] = rnd();
  }

  const geneIds = new Int32Array(n);
  const geneIndexById = new Map<number, number>();
  for (let i = 0; i < n; i += 1) {
    geneIds[i] = i;
    geneIndexById.set(i, i);
  }

  const layoutHeader: LayoutHeader = {
    header_version: 1,
    provenance: PROVENANCE,
    dataset_version: "benchmark-synthetic",
    layout_version: "benchmark-synthetic",
    n_genes: n,
    n_clusters: nClusters,
    gene_index_hash: "benchmark-synthetic",
    vectors: [],
    payload_bytes: 0,
    disclaimer: SCHEMATIC_DISCLAIMER,
  };

  const predictionHeader: PredictionHeader = {
    header_version: 1,
    provenance: PROVENANCE,
    dataset_version: "benchmark-synthetic",
    perturbation_id: "benchmark-synthetic-perturbation",
    target_gene_id: 0,
    target_symbol: "GENE0",
    split: "test",
    is_held_out: true,
    n_genes: n,
    gene_index_hash: "benchmark-synthetic",
    vectors: [],
    payload_bytes: 0,
    mode_availability: { predicted: true, observed: true, difference: true, uncertainty: true },
    target_predicted_delta: predictedMean[0] ?? 0,
    target_observed_delta: observed[0] ?? 0,
    predicted_effect_norm: 1,
    n_responders: 1,
    responder_threshold: 0.5,
    baseline_note: "synthetic benchmark payload",
  };

  return {
    positions,
    clusters,
    centroids,
    exprNorm,
    geneIds,
    geneIndexById,
    predictedMean,
    predictedSd,
    predictedSdCal,
    baselineMean,
    baselineRidge,
    baselineKnn,
    observed,
    layoutHeader,
    predictionHeader,
  };
}

function BenchmarkApp() {
  const params = new URLSearchParams(window.location.search);
  const requestedNodes = Number(params.get("nodes") ?? "25000");
  const n = Number.isFinite(requestedNodes) && requestedNodes > 0 ? Math.floor(requestedNodes) : 25000;
  const warmup = Math.max(10, Math.floor(Number(params.get("warmup") ?? "60") || 60));
  const framesTarget = Math.max(30, Math.floor(Number(params.get("frames") ?? "600") || 600));

  const data = useMemo(() => buildSynthetic(n, N_CLUSTERS, 13), [n]);
  const layout: DecodedLayout = useMemo(
    () => ({
      header: data.layoutHeader,
      positions: data.positions,
      clusters: data.clusters,
      centroids: data.centroids,
      etag: null,
    }),
    [data],
  );
  const prediction: DecodedPrediction = useMemo(
    () => ({
      header: data.predictionHeader,
      arrays: {},
      predictedMean: data.predictedMean,
      predictedSd: data.predictedSd,
      predictedSdCal: data.predictedSdCal,
      baselineMean: data.baselineMean,
      baselineRidge: data.baselineRidge,
      baselineKnn: data.baselineKnn,
      observed: data.observed,
    }),
    [data],
  );

  const pickCtxRef = useRef<PickContext | null>(null);
  if (!pickCtxRef.current) pickCtxRef.current = createPickContext();
  useEffect(() => {
    const ctx = pickCtxRef.current;
    return () => {
      if (ctx) disposePickContext(ctx);
    };
  }, []);

  const controlsRef = useRef<any>(null);
  const lodStateRef = useRef(false);
  const clusterFocusRef = useRef({ cluster: -1, version: 0 });
  const rendererInfoRef = useRef<{ renderer: string; dpr: number }>({ renderer: "unknown", dpr: 1 });
  const [glReady, setGlReady] = useState(false);
  const [result, setResult] = useState<BenchResult | null>(null);

  useEffect(() => {
    // Force the full-node path (25k nodes > POINTS_THRESHOLD uses GPU sprites).
    useAppStore.setState({ lodMode: "full", selectedGeneId: null, hoveredGeneId: null });
    window.__VCELL_BENCH__ = { done: false, nodes: n };
  }, [n]);

  useEffect(() => {
    if (!glReady) return;
    let raf = 0;
    let cancelled = false;
    let last = 0;
    let count = 0;
    const samples: number[] = [];
    const total = warmup + framesTarget;

    const finish = () => {
      const sorted = [...samples].sort((a, b) => a - b);
      const mean = samples.reduce((s, v) => s + v, 0) / Math.max(1, samples.length);
      const p50 = percentile(sorted, 0.5);
      const p95 = percentile(sorted, 0.95);
      const p99 = percentile(sorted, 0.99);
      const res: BenchResult = {
        done: true,
        nodes: n,
        clusters: N_CLUSTERS,
        frames: samples.length,
        warmupFrames: warmup,
        p50,
        p95,
        p99,
        mean,
        max: sorted.length ? sorted[sorted.length - 1] : Number.NaN,
        fps: mean > 0 ? 1000 / mean : Number.NaN,
        thresholdMs: TARGET_P95_MS,
        pass: p95 <= TARGET_P95_MS,
        kind: n > POINTS_THRESHOLD ? "points" : "instanced",
        renderer: rendererInfoRef.current.renderer,
        dpr: rendererInfoRef.current.dpr,
        note: "rAF frame interval measured in this browser after warmup; depends on GPU/driver (headless software GL is advisory).",
      };
      setResult(res);
      window.__VCELL_BENCH__ = res;
    };

    const tick = (t: number) => {
      if (cancelled) return;
      if (last > 0) {
        const dt = t - last;
        // Ignore tab-switch / GC outliers above 250 ms — they are not steady-state frame times.
        if (dt > 0 && dt < 250 && count > warmup) samples.push(dt);
      }
      last = t;
      count += 1;
      if (count >= total) {
        finish();
        return;
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => {
      cancelled = true;
      cancelAnimationFrame(raf);
    };
  }, [glReady, n, warmup, framesTarget]);

  return (
    <div style={{ position: "relative", width: "100vw", height: "100vh", overflow: "hidden", background: "#05080f" }}>
      <Canvas
        gl={{ antialias: true, preserveDrawingBuffer: false, powerPreference: "high-performance" }}
        camera={{ position: [0, 0, 2.85], fov: 45, near: 0.05, far: 50 }}
        dpr={[1, 2]}
        onCreated={({ gl }) => {
          gl.localClippingEnabled = true;
          gl.domElement.style.outline = "none";
          const ctx = gl.getContext();
          const dbg = ctx.getExtension("WEBGL_debug_renderer_info");
          const renderer = dbg ? String(ctx.getParameter(dbg.UNMASKED_RENDERER_WEBGL)) : "unknown";
          rendererInfoRef.current = { renderer, dpr: gl.getPixelRatio() };
          setGlReady(true);
        }}
      >
        <CellSceneContents
          layout={layout}
          prediction={prediction}
          mode="predicted"
          slice={NO_SLICE}
          pickCtx={pickCtxRef.current}
          controlsRef={controlsRef}
          lodStateRef={lodStateRef}
          clusterFocusRef={clusterFocusRef}
          geneIds={data.geneIds}
          geneIndexById={data.geneIndexById}
          exprNorm={data.exprNorm}
          searchMatch={null}
          propagationVersion={1}
          interactive={false}
        />
      </Canvas>
      <div
        data-testid="bench-status"
        style={{
          position: "absolute",
          left: 12,
          top: 12,
          padding: "8px 10px",
          borderRadius: 6,
          background: "rgba(11, 18, 32, 0.88)",
          border: "1px solid rgba(58, 80, 117, 0.55)",
          color: "#c8d5e6",
          fontFamily: "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace",
          fontSize: 11,
          lineHeight: 1.5,
          pointerEvents: "none",
        }}
      >
        <div style={{ fontWeight: 700, color: "#e8eef7" }}>
          VirtualCell3D frame-time benchmark · {n.toLocaleString()} nodes (
          {n > POINTS_THRESHOLD ? "GPU points" : "instanced"})
        </div>
        {result ? (
          <>
            <div>
              p50 {result.p50.toFixed(2)} ms · p95 {result.p95.toFixed(2)} ms · p99 {result.p99.toFixed(2)} ms ·{" "}
              {result.fps.toFixed(1)} fps ({result.frames} frames after {result.warmupFrames} warmup)
            </div>
            <div style={{ color: result.pass ? "#4fe0c4" : "#ff8a94" }}>
              p95 ≤ {result.thresholdMs} ms target: {result.pass ? "PASS" : "FAIL"} · renderer: {result.renderer} · dpr{" "}
              {result.dpr}
            </div>
          </>
        ) : (
          <div>warming up and measuring… (window.__VCELL_BENCH__.done becomes true when finished)</div>
        )}
      </div>
    </div>
  );
}

const container = document.getElementById("benchmark-root");
if (container) {
  createRoot(container).render(<BenchmarkApp />);
}
