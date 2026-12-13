import { useQuery } from "@tanstack/react-query";
import { api } from "@/services/api";
import type { JobStatusResponse } from "@/types/api";

export const TERMINAL = ["completed", "completed_with_limitations", "failed"];

export function useModelsStatus() {
  return useQuery({ queryKey: ["models-status"], queryFn: api.modelsStatus, refetchInterval: 15000, staleTime: 5000 });
}

export function usePublicConfig() {
  return useQuery({ queryKey: ["config"], queryFn: api.config, staleTime: Infinity });
}

export function useStats() {
  return useQuery({ queryKey: ["stats"], queryFn: api.stats, refetchInterval: 20000 });
}

                                                                 
export function useJob(jobId: string | null | undefined) {
  return useQuery<JobStatusResponse>({
    queryKey: ["job", jobId],
    queryFn: () => api.job(jobId as string),
    enabled: !!jobId,
    refetchInterval: (q) => (q.state.data && TERMINAL.includes(q.state.data.status) ? false : 1500),
    refetchIntervalInBackground: true,
  });
}

export function useAnalysis(id: string | undefined) {
  return useQuery({ queryKey: ["analysis", id], queryFn: () => api.analysis(id as string), enabled: !!id });
}
