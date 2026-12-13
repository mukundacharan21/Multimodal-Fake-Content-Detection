import { CircleCheck, CircleDashed, CircleMinus, CircleX, Loader2, TriangleAlert } from "lucide-react";
import type { JobStatusResponse, StageInfo, StageStatus } from "@/types/api";
import { cn } from "@/lib/utils";
import { duration } from "@/utils/format";

                                                                      
export const CROSS_STAGES: { key: string; label: string; detail: string }[] = [
  { key: "text", label: "Article claim verification", detail: "Claims are extracted and each one is checked against web sources." },
  { key: "authenticity", label: "Image authenticity detection", detail: "ResNet50 + CBAM + SRM classifier and Grad-CAM." },
  { key: "visual", label: "Visual content understanding", detail: "A vision model describes the image without seeing the article." },
  { key: "comparison", label: "Cross-modal comparison", detail: "Each claim is compared with what the image actually shows." },
];

const STATUS: Record<StageStatus, { text: string; Icon: typeof CircleCheck; tone: string; bar: string }> = {
  pending: { text: "Waiting", Icon: CircleDashed, tone: "text-ink-3", bar: "bg-rule-strong" },
  running: { text: "Running", Icon: Loader2, tone: "text-ink", bar: "bg-ink" },
  done: { text: "Done", Icon: CircleCheck, tone: "text-good", bar: "bg-good" },
  failed: { text: "Failed", Icon: CircleX, tone: "text-bad", bar: "bg-bad" },
  skipped: { text: "Not run", Icon: CircleMinus, tone: "text-ink-2", bar: "bg-ink-3" },
  unavailable: { text: "Unavailable", Icon: TriangleAlert, tone: "text-warn", bar: "bg-warn" },
};

function StageRow({ label, detail, s }: { label: string; detail: string; s?: StageInfo }) {
  const status = s?.status ?? "pending";
  const st = STATUS[status] ?? STATUS.pending;
  const pct = status === "pending" ? 0 : status === "running" ? s?.percent ?? 0 : 100;
  return (
    <li className="grid gap-x-4 gap-y-2 py-4 first:pt-0 last:pb-0 sm:grid-cols-[minmax(0,1fr)_minmax(0,1.1fr)] sm:items-center">
      <div className="min-w-0">
        <p className="flex items-center gap-2 font-medium">
          <st.Icon className={cn("size-[18px] shrink-0", st.tone, status === "running" && "animate-spin")} aria-hidden />
          {label}
        </p>
        <p className="mt-0.5 pl-[26px] text-sm text-ink-3">{detail}</p>
      </div>
      <div className="min-w-0 pl-[26px] sm:pl-0">
        <div className="flex items-center gap-3">
          <div
            className="relative h-2 flex-1 overflow-hidden rounded-full bg-surface-2 ring-1 ring-rule"
            role="progressbar"
            aria-label={`${label} progress`}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Math.round(pct)}
            aria-valuetext={`${st.text}${status === "running" ? `, ${Math.round(pct)}%` : ""}`}
          >
            <div className={cn("h-full rounded-full transition-[width] duration-500 ease-out", st.bar)} style={{ width: `${Math.max(status === "pending" ? 0 : 3, pct)}%` }} />
          </div>
          <span className={cn("tabular w-24 shrink-0 text-right text-sm", st.tone)}>
            {status === "running" ? `${Math.round(pct)}%` : st.text}
          </span>
        </div>
        {s?.message && <p className="mt-1.5 truncate text-sm text-ink-2" title={s.message}>{s.message}</p>}
      </div>
    </li>
  );
}

                                                                                                
                                        
export function StageProgress({ job, finished = false }: { job?: JobStatusResponse; finished?: boolean }) {
  const stages = job?.progress?.stages ?? {};
  const heading = finished ? "Where the analysis stopped" : job?.status === "queued" || !job ? "Waiting to start" : "Checking the article and the image";
  return (
    <section className="rounded-xl border border-rule bg-surface p-5 sm:p-6" aria-live="polite" aria-label="Analysis progress">
      <div className="mb-5 flex flex-wrap items-baseline justify-between gap-2 border-b border-rule pb-4">
        <h2 className="text-lg font-semibold">{heading}</h2>
        {!finished && job?.started_at && <p className="text-sm text-ink-3">Running for {duration(job.started_at, new Date().toISOString())}</p>}
      </div>
      <ol className="divide-y divide-rule">
        {CROSS_STAGES.map((c) => (
          <StageRow key={c.key} label={c.label} detail={c.detail} s={stages[c.key]} />
        ))}
      </ol>
      {!finished && (
        <p className="mt-5 text-sm text-ink-3">
          The first three stages run at the same time. Results are shown only when every stage has finished.
        </p>
      )}
    </section>
  );
}
