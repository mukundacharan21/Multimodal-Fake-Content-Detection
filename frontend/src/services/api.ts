                                                                                                
                                                                                            
import type {
  AnalysisRecord,
  BatchAccepted,
  BatchSummary,
  EngineStatus,
  HistoryPage,
  JobAccepted,
  JobStatusResponse,
  Modality,
  ModelsStatus,
  PublicConfig,
  StatsResponse,
} from "@/types/api";

export const API_BASE = "/api/v1";

export class ApiError extends Error {
  code: string;
  status: number;
  details?: unknown;
  constructor(status: number, code: string, message: string, details?: unknown) {
    super(message);
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, init);
  } catch {
    throw new ApiError(0, "NETWORK_ERROR", "The backend could not be reached. Check that the API server is running on port 8000.");
  }
  const ct = res.headers.get("content-type") ?? "";
  const body = ct.includes("application/json") ? await res.json().catch(() => null) : null;
  if (!res.ok) {
    const err = body?.error;
    throw new ApiError(res.status, err?.code ?? `HTTP_${res.status}`, err?.message ?? `Request failed (${res.status}).`, err?.details);
  }
  return body as T;
}

function form(file: File): FormData {
  const f = new FormData();
  f.append("file", file, file.name);
  return f;
}

export const api = {
  health: () => request<{ status: string; database: string; version: string }>("/health"),
  config: () => request<PublicConfig>("/config"),
  modelsStatus: () => request<ModelsStatus>("/models/status"),
  loadModel: (m: Exclude<Modality, "crossmodal">) => request<EngineStatus>(`/models/${m}/load`, { method: "POST" }),
  stats: () => request<StatsResponse>("/stats"),

  analyzeText: (text: string) =>
    request<JobAccepted>("/analyze/text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    }),
  analyzeImage: (file: File) => request<AnalysisRecord>("/analyze/image", { method: "POST", body: form(file) }),
  analyzeVideo: (file: File) => request<JobAccepted>("/analyze/video", { method: "POST", body: form(file) }),
  analyzeBatch: (text: string, files: File[]) => {
    const f = new FormData();
    if (text.trim()) f.append("text", text);
    files.forEach((file) => f.append("files", file, file.name));
    return request<BatchAccepted>("/analyze/batch", { method: "POST", body: f });
  },
  analyzeCrossModal: (article: string, image: File) => {
    const f = new FormData();
    f.append("article", article);
    f.append("image", image, image.name);
    return request<JobAccepted>("/analyze/cross-modal", { method: "POST", body: f });
  },
  batch: (id: string) => request<BatchSummary>(`/batches/${encodeURIComponent(id)}`),

  job: (id: string) => request<JobStatusResponse>(`/jobs/${encodeURIComponent(id)}`),
  history: (p: { modality?: Modality | ""; q?: string; limit?: number; offset?: number; status?: string }) => {
    const qs = new URLSearchParams();
    if (p.modality) qs.set("modality", p.modality);
    if (p.q) qs.set("q", p.q);
    if (p.status) qs.set("status", p.status);
    qs.set("limit", String(p.limit ?? 20));
    qs.set("offset", String(p.offset ?? 0));
    return request<HistoryPage>(`/history?${qs.toString()}`);
  },
  analysis: (id: string) => request<AnalysisRecord>(`/history/${encodeURIComponent(id)}`),
  deleteAnalysis: (id: string) => request<{ deleted: string }>(`/history/${encodeURIComponent(id)}`, { method: "DELETE" }),
  clearHistory: (modality?: Modality) =>
    request<{ deleted: number }>(`/history?confirm=true${modality ? `&modality=${modality}` : ""}`, { method: "DELETE" }),
  reportUrl: (id: string, format: string) => `${API_BASE}/history/${encodeURIComponent(id)}/report?format=${format}`,
};
