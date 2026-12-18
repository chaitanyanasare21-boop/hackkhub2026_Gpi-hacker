import { create } from "zustand";
import type { Mode } from "@vcell/contracts";
import { getAuthToken, setAuthToken } from "../api/client";

export type RightTab = "compare" | "observations" | "metrics" | "retrieval";
export type LodMode = "auto" | "clusters" | "full";
export type SliceAxis = "x" | "y" | "z";
export type CompareBaseline = "baseline_mean" | "baseline_ridge" | "baseline_knn" | "none";

export interface SliceState {
  enabled: boolean;
  axis: SliceAxis;
  /** Offset along the chosen axis in cell-space units (cell radius = 1). */
  offset: number;
}

export interface ExportCounters {
  png: number;
  csv: number;
  pdf: number;
}

interface AppState {
  datasetId: string | null;
  selectedPerturbationId: string | null;
  selectedGeneId: number | null;
  hoveredGeneId: number | null;
  mode: Mode;
  slice: SliceState;
  searchQuery: string;
  lodMode: LodMode;
  token: string;
  activeRunId: string | null;
  rightTab: RightTab;
  compareBaseline: CompareBaseline;
  oraclePanelOpen: boolean;
  /** Incremented on every explicit focus request (double click / "Focus" button). */
  focusVersion: number;
  /** Incremented when the selected perturbation changes — restarts the PREDICTED propagation wave. */
  propagationVersion: number;
  exports: ExportCounters;

  setDatasetId: (id: string) => void;
  selectPerturbation: (id: string | null) => void;
  selectGene: (id: number | null) => void;
  focusGene: (id: number) => void;
  setHoveredGene: (id: number | null) => void;
  setMode: (mode: Mode) => void;
  setSlice: (patch: Partial<SliceState>) => void;
  setSearchQuery: (q: string) => void;
  setLodMode: (mode: LodMode) => void;
  setToken: (token: string) => void;
  setActiveRunId: (id: string | null) => void;
  setRightTab: (tab: RightTab) => void;
  setCompareBaseline: (b: CompareBaseline) => void;
  setOraclePanelOpen: (open: boolean) => void;
  requestExport: (kind: keyof ExportCounters) => void;
}

export const useAppStore = create<AppState>((set) => ({
  datasetId: import.meta.env.VITE_DEFAULT_DATASET_ID ?? null,
  selectedPerturbationId: null,
  selectedGeneId: null,
  hoveredGeneId: null,
  mode: "predicted",
  slice: { enabled: false, axis: "x", offset: 0 },
  searchQuery: "",
  lodMode: "auto",
  token: getAuthToken(),
  activeRunId: null,
  rightTab: "compare",
  compareBaseline: "baseline_mean",
  oraclePanelOpen: false,
  focusVersion: 0,
  propagationVersion: 0,
  exports: { png: 0, csv: 0, pdf: 0 },

  setDatasetId: (id) =>
    set({
      datasetId: id,
      selectedPerturbationId: null,
      selectedGeneId: null,
      hoveredGeneId: null,
      activeRunId: null,
    }),
  selectPerturbation: (id) =>
    set((s) => ({
      selectedPerturbationId: id,
      selectedGeneId: null,
      hoveredGeneId: null,
      propagationVersion: id ? s.propagationVersion + 1 : s.propagationVersion,
    })),
  selectGene: (id) => set({ selectedGeneId: id }),
  focusGene: (id) => set((s) => ({ selectedGeneId: id, focusVersion: s.focusVersion + 1 })),
  setHoveredGene: (id) =>
    set((s) => (s.hoveredGeneId === id ? s : { hoveredGeneId: id })),
  setMode: (mode) => set({ mode }),
  setSlice: (patch) => set((s) => ({ slice: { ...s.slice, ...patch } })),
  setSearchQuery: (q) => set({ searchQuery: q }),
  setLodMode: (lodMode) => set({ lodMode }),
  setToken: (token) => {
    setAuthToken(token);
    set({ token });
  },
  setActiveRunId: (activeRunId) => set({ activeRunId }),
  setRightTab: (rightTab) => set({ rightTab }),
  setCompareBaseline: (compareBaseline) => set({ compareBaseline }),
  setOraclePanelOpen: (oraclePanelOpen) => set({ oraclePanelOpen }),
  requestExport: (kind) => set((s) => ({ exports: { ...s.exports, [kind]: s.exports[kind] + 1 } })),
}));
