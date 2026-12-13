import { useState } from "react";
import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Search } from "lucide-react";
import { toast } from "sonner";
import { PageHeader, Page } from "@/layouts/AppShell";
import { Button } from "@/components/ui/button";
import { ConfirmDialog } from "@/components/ui/alert-dialog";
import { Skeleton } from "@/components/ui/skeleton";
import { HistoryRows } from "@/components/HistoryRows";
import { ErrorNotice } from "@/components/ErrorNotice";
import { usePublicConfig } from "@/hooks/queries";
import { api } from "@/services/api";
import type { Modality } from "@/types/api";
import { cn } from "@/lib/utils";

const FILTERS: { key: Modality | ""; label: string }[] = [
  { key: "", label: "All" },
  { key: "text", label: "Text" },
  { key: "image", label: "Image" },
  { key: "video", label: "Video" },
  { key: "crossmodal", label: "Cross-modal" },
];
const PAGE = 15;

export default function HistoryPage() {
  const [modality, setModality] = useState<Modality | "">("");
  const [q, setQ] = useState("");
  const [query, setQuery] = useState("");
  const [offset, setOffset] = useState(0);
  const qc = useQueryClient();
  const { data: cfg } = usePublicConfig();

  const list = useQuery({
    queryKey: ["history", modality, query, offset],
    queryFn: () => api.history({ modality, q: query, limit: PAGE, offset }),
    placeholderData: keepPreviousData,
    refetchInterval: (qq) => (qq.state.data?.items.some((i) => i.status === "queued" || i.status === "processing") ? 3000 : false),
  });

  const refresh = () => {
    qc.invalidateQueries({ queryKey: ["history"] });
    qc.invalidateQueries({ queryKey: ["stats"] });
  };
  const del = useMutation({
    mutationFn: api.deleteAnalysis,
    onSuccess: () => {
      toast.success("Analysis deleted");
      refresh();
    },
    onError: (e: Error) => toast.error(e.message),
  });
  const clear = useMutation({
    mutationFn: () => api.clearHistory(modality || undefined),
    onSuccess: (r) => {
      toast.success(`Deleted ${r.deleted} analyses`);
      setOffset(0);
      refresh();
    },
    onError: (e: Error) => toast.error(e.message),
  });

  const data = list.data;
  const scope = modality ? `${modality} analyses` : "analyses";

  return (
    <>
      <PageHeader
        title="Analysis history"
        intro={`Every analysis is stored with its report and model version.${cfg?.retention_days ? ` Records older than ${cfg.retention_days} days are removed automatically.` : ""}`}
      >
        <ConfirmDialog
          title={`Clear all ${scope}?`}
          description="Every matching report and its generated images will be deleted. This cannot be undone."
          confirmLabel="Clear history"
          onConfirm={() => clear.mutate()}
          trigger={
            <Button variant="danger" disabled={!data?.total}>
              Clear history
            </Button>
          }
        />
      </PageHeader>
      <Page className="space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex gap-1" role="group" aria-label="Filter by type">
            {FILTERS.map((f) => (
              <button
                key={f.key || "all"}
                type="button"
                aria-pressed={modality === f.key}
                onClick={() => {
                  setModality(f.key);
                  setOffset(0);
                }}
                className={cn(
                  "cursor-pointer rounded-md px-3.5 py-1.5 text-[15px]",
                  modality === f.key ? "bg-ink text-paper" : "text-ink-2 hover:bg-surface-2",
                )}
              >
                {f.label}
              </button>
            ))}
          </div>
          <form
            className="relative"
            onSubmit={(e) => {
              e.preventDefault();
              setQuery(q.trim());
              setOffset(0);
            }}
          >
            <Search className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-ink-3" aria-hidden />
            <input
              value={q}
              onChange={(e) => setQ(e.target.value)}
              placeholder="Search titles and findings"
              aria-label="Search history"
              className="h-10 w-72 rounded-md border border-rule-strong bg-surface pl-9 pr-3 text-[15px] placeholder:text-ink-3 focus:border-ink focus:outline-none"
            />
          </form>
        </div>

        {list.error && <ErrorNotice error={list.error} title="History could not be loaded" />}
        {!data && list.isLoading && <Skeleton className="h-72" />}
        {data && data.items.length === 0 && (
          <div className="rounded-xl border border-dashed border-rule-strong p-10 text-center">
            <p className="text-lg font-medium">{query || modality ? "Nothing matches these filters" : "No analyses yet"}</p>
            <p className="mt-1 text-ink-2">
              {query || modality ? "Change the filter or search term." : "Results appear here after you verify an article or check an image or video."}
            </p>
          </div>
        )}
        {data && data.items.length > 0 && (
          <>
            <HistoryRows items={data.items} onDelete={(id) => del.mutate(id)} />
            <div className="flex items-center justify-between text-sm text-ink-2">
              <span className="tabular">
                {offset + 1} to {Math.min(offset + PAGE, data.total)} of {data.total}
              </span>
              <div className="flex gap-2">
                <Button variant="secondary" size="sm" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>
                  Previous
                </Button>
                <Button variant="secondary" size="sm" disabled={offset + PAGE >= data.total} onClick={() => setOffset(offset + PAGE)}>
                  Next
                </Button>
              </div>
            </div>
          </>
        )}
      </Page>
    </>
  );
}
