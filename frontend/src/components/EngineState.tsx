import { Link } from "react-router-dom";
import { AlertTriangle, CircleCheck, CircleDashed, KeyRound, Loader2, PackageX } from "lucide-react";
import type { EngineStatus } from "@/types/api";
import { cn } from "@/lib/utils";

const STATE: Record<EngineStatus["state"], { text: string; tone: string; Icon: typeof CircleCheck }> = {
  ready: { text: "Loaded", tone: "text-good", Icon: CircleCheck },
  not_loaded: { text: "Ready, loads on first use", tone: "text-good", Icon: CircleDashed },
  loading: { text: "Loading", tone: "text-ink-2", Icon: Loader2 },
  missing_checkpoint: { text: "Checkpoint missing", tone: "text-warn", Icon: PackageX },
  not_configured: { text: "Not configured", tone: "text-warn", Icon: KeyRound },
  dependency_missing: { text: "Dependency missing", tone: "text-bad", Icon: AlertTriangle },
  error: { text: "Failed to load", tone: "text-bad", Icon: AlertTriangle },
};

export function stateText(s?: EngineStatus) {
  if (!s) return "Checking";
  if (s.modality === "text" && s.state === "ready") return "API keys configured";
  return STATE[s.state]?.text ?? s.state;
}

export function EngineStateLabel({ status, className }: { status?: EngineStatus; className?: string }) {
  if (!status) return <span className={cn("text-sm text-ink-3", className)}>Checking</span>;
  const s = STATE[status.state] ?? STATE.error;
  return (
    <span className={cn("inline-flex items-center gap-1.5 text-sm font-medium", s.tone, className)}>
      <s.Icon className={cn("size-4", status.state === "loading" && "animate-spin")} aria-hidden />
      {stateText(status)}
    </span>
  );
}

                                                                                           
export function EngineUnavailable({ status }: { status: EngineStatus }) {
  return (
    <div role="status" className="rounded-xl border border-warn/40 bg-warn/6 p-5">
      <div className="flex items-start gap-3">
        <AlertTriangle className="mt-0.5 size-5 shrink-0 text-warn" aria-hidden />
        <div className="min-w-0">
          <p className="font-semibold">{status.name} is not available</p>
          <p className="mt-1 text-[15px] text-ink-2">{status.message}</p>
          {status.required_files && status.required_files.length > 0 && (
            <p className="mt-3 text-sm text-ink-2">
              Needs: {status.required_files.join("; ")}. Set {(status.env_vars ?? []).slice(0, 2).join(" and ")} in{" "}
              <code className="rounded bg-surface-2 px-1">backend/.env</code>, then restart the API.
            </p>
          )}
          {status.modality === "text" && (
            <p className="mt-3 text-sm text-ink-2">
              Add <code className="rounded bg-surface-2 px-1">TAVILY_API_KEY</code> and the key and model id of your LLM provider to{" "}
              <code className="rounded bg-surface-2 px-1">backend/.env</code>, then restart the API.
            </p>
          )}
          <Link to="/models" className="mt-3 inline-block text-sm font-medium underline underline-offset-4">
            Open model status
          </Link>
        </div>
      </div>
    </div>
  );
}
