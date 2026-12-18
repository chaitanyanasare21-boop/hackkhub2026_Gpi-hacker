import type {
  ALRun,
  ALRunCreate,
  ALRunDetailResponse,
  ALLedgerResponse,
  ALObservationsRequest,
  ALObservationsResponse,
  ALRoundResponse,
  ALSimulationResponse,
  AuditResponse,
  BlindOracleResponse,
  DatasetsResponse,
  EvalMetricsResponse,
  GenesResponse,
  MeResponse,
  PerturbationsResponse,
  Provenance,
  Split,
} from "@vcell/contracts";
import { PROVENANCE_HEADER } from "@vcell/contracts";

/**
 * Typed fetch client for the VirtualCell3D API (contract: @vcell/contracts).
 * Every request sends the bearer token (dev token or OIDC JWT) and the response
 * provenance header is captured for display.
 */

const rawBase = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/+$/, "");
export const API_BASE = `${rawBase}/api/v1`;
export const WS_BASE = `${rawBase.replace(/^http/, "ws")}/api/v1`;

const TOKEN_KEY = "vcell.token";
const DEFAULT_TOKEN = import.meta.env.VITE_DEV_TOKEN ?? "dev:analyst:web-user";

let authToken: string | null = null;

function readStoredToken(): string {
  try {
    return window.localStorage.getItem(TOKEN_KEY) ?? DEFAULT_TOKEN;
  } catch {
    return DEFAULT_TOKEN;
  }
}

export function getAuthToken(): string {
  if (authToken === null) {
    authToken = readStoredToken();
  }
  return authToken;
}

export function setAuthToken(token: string): void {
  authToken = token;
  try {
    window.localStorage.setItem(TOKEN_KEY, token);
  } catch {
    // storage unavailable (private mode / tests) — keep the in-memory token
  }
}

export class ApiError extends Error {
  readonly status: number;
  readonly code: string | null;
  readonly payload: unknown;

  constructor(status: number, message: string, code: string | null, payload: unknown) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.payload = payload;
  }
}

function errorFromDetail(status: number, payload: unknown): ApiError {
  const detail = (payload as { detail?: unknown } | null)?.detail;
  if (typeof detail === "string") {
    return new ApiError(status, detail, null, payload);
  }
  if (detail && typeof detail === "object" && !Array.isArray(detail)) {
    const d = detail as { code?: string; message?: string };
    return new ApiError(status, d.message ?? `HTTP ${status}`, d.code ?? null, payload);
  }
  if (Array.isArray(detail)) {
    const msg = detail
      .map((item) => {
        if (item && typeof item === "object") {
          const it = item as { loc?: unknown[]; msg?: string };
          const loc = Array.isArray(it.loc) ? it.loc.join(".") : "";
          return loc ? `${loc}: ${it.msg ?? "invalid"}` : (it.msg ?? "invalid");
        }
        return String(item);
      })
      .join("; ");
    return new ApiError(status, msg || `HTTP ${status}`, "validation_error", payload);
  }
  return new ApiError(status, `HTTP ${status}`, null, payload);
}

export function parseProvenanceHeader(headers: Headers): Provenance | null {
  const raw = headers.get(PROVENANCE_HEADER);
  if (!raw) return null;
  try {
    return JSON.parse(raw) as Provenance;
  } catch {
    return null;
  }
}

interface RequestOptions {
  method?: "GET" | "POST";
  body?: unknown;
  headers?: Record<string, string>;
  accept?: string;
}

async function rawFetch(path: string, options: RequestOptions = {}): Promise<Response> {
  const headers: Record<string, string> = { ...(options.headers ?? {}) };
  const token = getAuthToken();
  if (token) headers["Authorization"] = `Bearer ${token}`;
  if (options.accept) headers["Accept"] = options.accept;
  if (options.body !== undefined) headers["Content-Type"] = "application/json";
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      method: options.method ?? "GET",
      headers,
      body: options.body !== undefined ? JSON.stringify(options.body) : undefined,
    });
  } catch (err) {
    throw new ApiError(0, `Network error contacting API: ${String(err)}`, "network_error", null);
  }
  if (!response.ok) {
    let payload: unknown = null;
    try {
      payload = await response.json();
    } catch {
      payload = null;
    }
    throw errorFromDetail(response.status, payload);
  }
  return response;
}

async function requestJson<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const response = await rawFetch(path, { ...options, accept: "application/json" });
  return (await response.json()) as T;
}

function qs(params: Record<string, string | number | boolean | null | undefined>): string {
  const sp = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v !== "") sp.set(k, String(v));
  }
  const s = sp.toString();
  return s ? `?${s}` : "";
}

export interface BinaryResult {
  buffer: ArrayBuffer;
  provenance: Provenance | null;
}

export interface LayoutFetchResult {
  notModified: boolean;
  etag: string | null;
  buffer: ArrayBuffer | null;
  provenance: Provenance | null;
}

export const api = {
  health: (): Promise<{ status: string; artifacts_loaded: boolean; db_ready: boolean; code_commit: string }> =>
    fetch(`${rawBase}/healthz`).then((r) => {
      if (!r.ok) throw new ApiError(r.status, "health check failed", null, null);
      return r.json();
    }),

  getMe: (): Promise<MeResponse> => requestJson<MeResponse>("/me"),

  listDatasets: (): Promise<DatasetsResponse> => requestJson<DatasetsResponse>("/datasets"),

  listGenes: (dataset?: string | null, query?: string, limit = 5000): Promise<GenesResponse> =>
    requestJson<GenesResponse>(`/genes${qs({ dataset, query, limit })}`),

  listPerturbations: (params: {
    dataset?: string | null;
    query?: string;
    split?: Split | "held_out";
    limit?: number;
  }): Promise<PerturbationsResponse> =>
    requestJson<PerturbationsResponse>(`/perturbations${qs({ ...params, limit: params.limit ?? 500 })}`),

  fetchPredictionBundle: async (perturbationId: string, dataset?: string | null): Promise<BinaryResult> => {
    const response = await rawFetch(
      `/perturbations/${encodeURIComponent(perturbationId)}/prediction${qs({ dataset })}`,
      { accept: "application/octet-stream" },
    );
    return { buffer: await response.arrayBuffer(), provenance: parseProvenanceHeader(response.headers) };
  },

  fetchLayoutBundle: async (
    dataset?: string | null,
    etag?: string | null,
    version?: string | null,
  ): Promise<LayoutFetchResult> => {
    const headers: Record<string, string> = {};
    if (etag) headers["If-None-Match"] = etag;
    const response = await fetch(
      `${API_BASE}/genes/layout${qs({ dataset, version })}`,
      { headers: { ...headers, Authorization: `Bearer ${getAuthToken()}` } },
    );
    if (response.status === 304) {
      return { notModified: true, etag: response.headers.get("ETag"), buffer: null, provenance: parseProvenanceHeader(response.headers) };
    }
    if (!response.ok) {
      let payload: unknown = null;
      try {
        payload = await response.json();
      } catch {
        payload = null;
      }
      throw errorFromDetail(response.status, payload);
    }
    return {
      notModified: false,
      etag: response.headers.get("ETag"),
      buffer: await response.arrayBuffer(),
      provenance: parseProvenanceHeader(response.headers),
    };
  },

  getEvalMetrics: (dataset?: string | null, model?: string | null): Promise<EvalMetricsResponse> =>
    requestJson<EvalMetricsResponse>(`/eval/metrics${qs({ dataset, model })}`),

  listALRuns: (dataset?: string | null): Promise<ALRun[]> =>
    requestJson<ALRun[]>(`/al/runs${qs({ dataset })}`),

  createALRun: (body: ALRunCreate): Promise<ALRunDetailResponse> =>
    requestJson<ALRunDetailResponse>("/al/runs", { method: "POST", body }),

  getALRun: (runId: string): Promise<ALRunDetailResponse> =>
    requestJson<ALRunDetailResponse>(`/al/runs/${encodeURIComponent(runId)}`),

  proposeALRound: (runId: string): Promise<ALRoundResponse> =>
    requestJson<ALRoundResponse>(`/al/runs/${encodeURIComponent(runId)}/rounds`, { method: "POST" }),

  submitALObservations: (
    runId: string,
    roundIndex: number,
    body: ALObservationsRequest,
  ): Promise<ALObservationsResponse> =>
    requestJson<ALObservationsResponse>(
      `/al/runs/${encodeURIComponent(runId)}/rounds/${roundIndex}/observations`,
      { method: "POST", body },
    ),

  getALLedger: (runId: string): Promise<ALLedgerResponse> =>
    requestJson<ALLedgerResponse>(`/al/runs/${encodeURIComponent(runId)}/ledger`),

  getALSimulation: (dataset?: string | null): Promise<ALSimulationResponse> =>
    requestJson<ALSimulationResponse>(`/al/simulation${qs({ dataset })}`),

  getAuditLog: (limit = 100): Promise<AuditResponse> =>
    requestJson<AuditResponse>(`/audit${qs({ limit })}`),

  runBlindOracle: (params: {
    cell_line?: string;
    blind_seed?: number;
    n_seeds?: number;
    rounds?: number;
    batch_size?: number;
  }): Promise<BlindOracleResponse> => requestJson<BlindOracleResponse>(`/oracle/blind${qs({ ...params })}`),
};
