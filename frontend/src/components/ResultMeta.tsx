import { AlertTriangle, Download, Info } from "lucide-react";
import type { AnalysisRecord } from "@/types/api";
import { Button } from "@/components/ui/button";
import { DefinitionList } from "@/components/ui/panel";
import { api } from "@/services/api";
import { dateTime, duration } from "@/utils/format";

const FORMAT_LABEL: Record<string, string> = { html: "HTML report", md: "Markdown", json: "JSON" };

export function ReportDownloads({ record }: { record: AnalysisRecord }) {
  if (!record.report_formats.length) return null;
  return (
    <div className="flex flex-wrap gap-2">
      {record.report_formats.map((f) => (
        <Button key={f} asChild variant={f === "html" ? "primary" : "secondary"} size="sm">
          <a href={api.reportUrl(record.analysis_id, f)} download>
            <Download /> {FORMAT_LABEL[f] ?? f}
          </a>
        </Button>
      ))}
    </div>
  );
}

export function AnalysisMetadata({ record, extra = [] }: { record: AnalysisRecord; extra?: [string, React.ReactNode][] }) {
  return (
    <DefinitionList
      rows={[
        ["Analysis ID", <code className="text-[13px]">{record.analysis_id}</code>],
        ["Model", record.model ? `${record.model.name}` : "n/a"],
        ["Model version", record.model?.version ?? "n/a"],
        ["Framework", record.model?.framework ?? "n/a"],
        ["Submitted", dateTime(record.created_at)],
        ["Processing time", duration(record.started_at ?? record.created_at, record.completed_at)],
        ...extra,
      ]}
    />
  );
}

export function Notes({ warnings, limitations }: { warnings: string[]; limitations: string[] }) {
  if (!warnings.length && !limitations.length) return null;
  return (
    <div className={warnings.length && limitations.length ? "grid gap-4 md:grid-cols-2" : "grid gap-4"}>
      {warnings.length > 0 && (
        <section className="rounded-xl border border-warn/40 bg-warn/6 p-5">
          <h3 className="flex items-center gap-2 font-semibold">
            <AlertTriangle className="size-4 text-warn" aria-hidden /> Processing warnings
          </h3>
          <ul className="mt-3 list-disc space-y-1.5 pl-5 text-[15px] text-ink-2">
            {warnings.map((w, i) => (
              <li key={i}>{w}</li>
            ))}
          </ul>
        </section>
      )}
      {limitations.length > 0 && (
        <section className="rounded-xl border border-rule bg-surface p-5">
          <h3 className="flex items-center gap-2 font-semibold">
            <Info className="size-4 text-ink-2" aria-hidden /> What this result cannot tell you
          </h3>
          <ul className="mt-3 list-disc space-y-1.5 pl-5 text-[15px] text-ink-2">
            {limitations.map((w, i) => (
              <li key={i}>{w}</li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}
