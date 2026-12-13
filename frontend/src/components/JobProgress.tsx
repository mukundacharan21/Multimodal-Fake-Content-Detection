import { Loader2 } from "lucide-react";
import { Progress } from "@/components/ui/progress";
import type { JobStatusResponse } from "@/types/api";
import { duration } from "@/utils/format";

export function JobProgress({ job, steps }: { job?: JobStatusResponse; steps: { stage: string; label: string }[] }) {
  const pct = job?.progress?.percent ?? 0;
  const stage = job?.progress?.stage ?? "queued";
  const activeIndex = Math.max(0, steps.findIndex((s) => s.stage === stage));
  return (
    <div className="rounded-xl border border-rule bg-surface p-5" aria-live="polite">
      <div className="flex items-center justify-between gap-4">
        <p className="flex items-center gap-2 font-medium">
          <Loader2 className="size-4 animate-spin" aria-hidden />
          {job?.progress?.message || (job?.status === "queued" ? "Waiting to start" : "Working")}
        </p>
        <span className="tabular text-sm text-ink-2">{Math.round(pct)}%</span>
      </div>
      <Progress value={pct} className="mt-3" label="Analysis progress" />
      <ol className="mt-4 grid gap-x-4 gap-y-1.5 text-sm sm:grid-cols-2">
        {steps.map((s, i) => (
          <li key={s.stage} className={i < activeIndex ? "text-ink-2" : i === activeIndex ? "font-medium text-ink" : "text-ink-3"}>
            <span className="tabular mr-2 inline-block w-5 text-ink-3">{i + 1}.</span>
            {s.label}
          </li>
        ))}
      </ol>
      {job?.started_at && <p className="mt-3 text-xs text-ink-3">Running for {duration(job.started_at, new Date().toISOString())}</p>}
    </div>
  );
}
