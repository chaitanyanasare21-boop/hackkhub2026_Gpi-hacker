import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import type {
  ALRunCreate,
  ALObservationsRequest,
  LayoutHeader,
  PredictionHeader,
  Split,
} from "@vcell/contracts";
import { api } from "./client";
import { decodeInWorker } from "../lib/decodeClient";
import { requireVector } from "../lib/bundle";

/**
 * TanStack Query hooks. All numeric vectors arrive as binary bundles and are decoded
 * in a Web Worker (see src/workers/decode.worker.ts).
 */

export interface DecodedPrediction {
  header: PredictionHeader;
  arrays: Record<string, Float32Array>;
  predictedMean: Float32Array;
  predictedSd: Float32Array;
  predictedSdCal: Float32Array;
  baselineMean: Float32Array | null;
  baselineRidge: Float32Array | null;
  baselineKnn: Float32Array | null;
  observed: Float32Array | null;
}

export interface DecodedLayout {
  header: LayoutHeader;
  positions: Float32Array;
  clusters: Float32Array;
  centroids: Float32Array;
  etag: string | null;
}

/** Decoded layouts kept in memory so conditional requests can use If-None-Match → 304. */
const layoutMemory = new Map<string, DecodedLayout>();

export function useMe() {
  return useQuery({ queryKey: ["me"], queryFn: () => api.getMe(), retry: 1 });
}

export function useDatasets() {
  return useQuery({ queryKey: ["datasets"], queryFn: () => api.listDatasets() });
}

export function useGenes(datasetId: string | null) {
  return useQuery({
    queryKey: ["genes", datasetId],
    queryFn: () => api.listGenes(datasetId),
    enabled: Boolean(datasetId),
    staleTime: 5 * 60 * 1000,
  });
}

export function usePerturbations(
  datasetId: string | null,
  params: { query?: string; split?: Split | "held_out"; limit?: number } = {},
) {
  const { query, split, limit = 500 } = params;
  return useQuery({
    queryKey: ["perturbations", datasetId, query ?? "", split ?? "", limit],
    queryFn: () => api.listPerturbations({ dataset: datasetId, query, split, limit }),
    enabled: Boolean(datasetId),
    staleTime: 60 * 1000,
  });
}

export function usePrediction(perturbationId: string | null, datasetId: string | null) {
  return useQuery({
    queryKey: ["prediction", datasetId, perturbationId],
    enabled: Boolean(perturbationId),
    staleTime: Infinity,
    queryFn: async (): Promise<DecodedPrediction> => {
      const { buffer } = await api.fetchPredictionBundle(perturbationId as string, datasetId);
      const { header, arrays } = await decodeInWorker<PredictionHeader>(buffer);
      return {
        header,
        arrays,
        predictedMean: requireVector(arrays, "predicted_mean"),
        predictedSd: requireVector(arrays, "predicted_sd"),
        predictedSdCal: requireVector(arrays, "predicted_sd_calibrated"),
        baselineMean: arrays["baseline_mean"] ?? null,
        baselineRidge: arrays["baseline_ridge"] ?? null,
        baselineKnn: arrays["baseline_knn"] ?? null,
        observed: arrays["observed_delta"] ?? null,
      };
    },
  });
}

export function useLayout(datasetId: string | null) {
  return useQuery({
    queryKey: ["layout", datasetId],
    enabled: Boolean(datasetId),
    staleTime: Infinity,
    queryFn: async (): Promise<DecodedLayout> => {
      const key = datasetId as string;
      const cached = layoutMemory.get(key) ?? null;
      const result = await api.fetchLayoutBundle(key, cached?.etag ?? null);
      if (result.notModified && cached) {
        return cached;
      }
      if (!result.buffer) {
        throw new Error("layout endpoint returned no payload");
      }
      const { header, arrays } = await decodeInWorker<LayoutHeader>(result.buffer);
      const decoded: DecodedLayout = {
        header,
        positions: requireVector(arrays, "positions"),
        clusters: requireVector(arrays, "clusters"),
        centroids: requireVector(arrays, "cluster_centroids"),
        etag: result.etag,
      };
      layoutMemory.set(key, decoded);
      return decoded;
    },
  });
}

export function useEvalMetrics(datasetId: string | null) {
  return useQuery({
    queryKey: ["eval", datasetId],
    queryFn: () => api.getEvalMetrics(datasetId),
    enabled: Boolean(datasetId),
  });
}

export function useALSimulation(datasetId: string | null) {
  return useQuery({
    queryKey: ["al-simulation", datasetId],
    queryFn: () => api.getALSimulation(datasetId),
    enabled: Boolean(datasetId),
    staleTime: 5 * 60 * 1000,
  });
}

export function useALRuns(datasetId: string | null) {
  return useQuery({
    queryKey: ["al-runs", datasetId],
    queryFn: () => api.listALRuns(datasetId),
    enabled: Boolean(datasetId),
  });
}

export function useALRun(runId: string | null) {
  return useQuery({
    queryKey: ["al-run", runId],
    queryFn: () => api.getALRun(runId as string),
    enabled: Boolean(runId),
  });
}

export function useCreateALRun() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: ALRunCreate) => api.createALRun(body),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ["al-runs"] });
    },
  });
}

export function useProposeALRound() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (runId: string) => api.proposeALRound(runId),
    onSuccess: (_data, runId) => {
      void qc.invalidateQueries({ queryKey: ["al-run", runId] });
      void qc.invalidateQueries({ queryKey: ["al-runs"] });
    },
  });
}

export function useSubmitObservations() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (vars: { runId: string; roundIndex: number; body: ALObservationsRequest }) =>
      api.submitALObservations(vars.runId, vars.roundIndex, vars.body),
    onSuccess: (_data, vars) => {
      void qc.invalidateQueries({ queryKey: ["al-run", vars.runId] });
      void qc.invalidateQueries({ queryKey: ["al-runs"] });
    },
  });
}

export interface BlindOracleParams {
  cell_line?: string;
  blind_seed?: number;
  n_seeds?: number;
  rounds?: number;
  batch_size?: number;
}

/** Live blind-oracle 10-round loop on a fresh synthetic unseen screen. */
export function useBlindOracle() {
  return useMutation({
    mutationFn: (params: BlindOracleParams) => api.runBlindOracle(params),
  });
}
