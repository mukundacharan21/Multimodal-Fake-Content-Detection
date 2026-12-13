import { Link } from "react-router-dom";
import { FileText, Film, Image as ImageIcon, Layers, Loader2, Trash2 } from "lucide-react";
import type { AnalysisSummary, Modality } from "@/types/api";
import { Badge } from "@/components/ui/badge";
import { ConfirmDialog } from "@/components/ui/alert-dialog";
import { VERDICTS } from "@/lib/verdicts";
import { dateTime, relative } from "@/utils/format";

const ICON: Record<Modality, typeof FileText> = { text: FileText, image: ImageIcon, video: Film, crossmodal: Layers };
const KIND: Record<Modality, string> = { text: "Article", image: "Image", video: "Video", crossmodal: "Article + image" };

export function MiniDistribution({ counts }: { counts: Record<string, number> }) {
  const total = Object.values(counts).reduce((a, b) => a + b, 0);
  if (!total) return null;
  return (
    <span className="flex items-center gap-2">
      <span className="flex h-2 w-24 overflow-hidden rounded-full ring-1 ring-rule" aria-hidden>
        {VERDICTS.filter((v) => counts[v.key]).map((v) => (
          <span key={v.key} style={{ width: `${(counts[v.key] / total) * 100}%`, background: v.color }} />
        ))}
      </span>
      <span className="text-xs text-ink-3">
        {VERDICTS.filter((v) => counts[v.key])
          .map((v) => `${counts[v.key]} ${v.label.toLowerCase()}`)
          .join(", ")}
      </span>
    </span>
  );
}

export function StatusOrVerdict({ a }: { a: AnalysisSummary }) {
  if (a.status === "queued" || a.status === "processing")
    return (
      <Badge>
        <Loader2 className="size-3.5 animate-spin" /> {a.status === "queued" ? "Queued" : "Running"}
      </Badge>
    );
  if (a.status === "failed") return <Badge tone="bad">Failed</Badge>;
  if (a.modality === "text") return a.summary_counts ? <MiniDistribution counts={a.summary_counts} /> : <Badge>Completed</Badge>;
  const bad = a.verdict === "FAKE" || a.verdict === "MANIPULATED";
  return <Badge tone={bad ? "bad" : "good"}>{a.verdict === "MANIPULATED" ? "Manipulated" : a.verdict === "FAKE" ? "Fake" : "Real"}</Badge>;
}

export function HistoryRows({ items, onDelete }: { items: AnalysisSummary[]; onDelete?: (id: string) => void }) {
  return (
    <ul className="divide-y divide-rule overflow-hidden rounded-xl border border-rule bg-surface">
      {items.map((a) => {
        const Icon = ICON[a.modality];
        return (
          <li key={a.analysis_id} className="grid grid-cols-[auto_1fr_auto] items-center gap-4 px-4 py-3.5 hover:bg-surface-2/50 sm:px-5">
            <span className="grid size-9 place-items-center rounded-lg border border-rule" title={KIND[a.modality]}>
              <Icon className="size-[18px] text-ink-2" aria-label={KIND[a.modality]} />
            </span>
            <Link to={`/analysis/${a.analysis_id}`} className="min-w-0">
              <span className="block truncate font-medium hover:underline hover:underline-offset-4">{a.title || `${KIND[a.modality]} analysis`}</span>
              <span className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1">
                <StatusOrVerdict a={a} />
                {a.headline && a.modality === "text" && <span className="truncate text-sm text-ink-2">{a.headline}</span>}
              </span>
            </Link>
            <span className="flex items-center gap-2">
              <time dateTime={a.created_at} title={dateTime(a.created_at)} className="hidden text-sm text-ink-3 sm:block">
                {relative(a.created_at)}
              </time>
              {onDelete && (
                <ConfirmDialog
                  title="Delete this analysis?"
                  description="The stored report and its generated images will be removed. This cannot be undone."
                  confirmLabel="Delete analysis"
                  onConfirm={() => onDelete(a.analysis_id)}
                  trigger={
                    <button type="button" className="grid size-8 cursor-pointer place-items-center rounded-md text-ink-3 hover:bg-bad/10 hover:text-bad" aria-label={`Delete ${a.title ?? "analysis"}`}>
                      <Trash2 className="size-4" />
                    </button>
                  }
                />
              )}
            </span>
          </li>
        );
      })}
    </ul>
  );
}
