import { useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { useMutation, useQuery } from "@tanstack/react-query";
import { Film, Image as ImageIcon, Plus, X } from "lucide-react";
import { PageHeader, Page } from "@/layouts/AppShell";
import { Button } from "@/components/ui/button";
import { Panel, SectionTitle } from "@/components/ui/panel";
import { ErrorNotice } from "@/components/ErrorNotice";
import { HistoryRows } from "@/components/HistoryRows";
import { usePublicConfig } from "@/hooks/queries";
import { api } from "@/services/api";
import { bytes } from "@/utils/format";

export default function CombinedPage() {
  const [params, setParams] = useSearchParams();
  const batchId = params.get("batch");
  const [text, setText] = useState("");
  const [files, setFiles] = useState<File[]>([]);
  const { data: cfg } = usePublicConfig();
  const accept = [...(cfg?.image_extensions ?? []), ...(cfg?.video_extensions ?? [])];

  const submit = useMutation({
    mutationFn: () => api.analyzeBatch(text, files),
    onSuccess: (b) => setParams({ batch: b.batch_id }),
  });
  const batch = useQuery({
    queryKey: ["batch", batchId],
    queryFn: () => api.batch(batchId as string),
    enabled: !!batchId,
    refetchInterval: (q) => (q.state.data?.complete ? false : 2000),
  });

  return (
    <>
      <PageHeader
        title="Analyse several items"
        intro="Submit an article together with images or videos. Each item goes to its own engine, and the findings are listed side by side."
      />
      <Page className="space-y-8">
        {!batchId && (
          <section className="grid gap-6 lg:grid-cols-2">
            <div>
              <label htmlFor="ctext" className="mb-2 block font-medium">
                Article text (optional)
              </label>
              <textarea
                id="ctext"
                rows={12}
                value={text}
                onChange={(e) => setText(e.target.value)}
                placeholder="Paste an English news article."
                className="read w-full resize-y rounded-xl border border-rule-strong bg-surface p-4 text-[17px] placeholder:text-ink-3 focus:border-ink focus:outline-none"
              />
            </div>
            <div>
              <p className="mb-2 font-medium">Images and videos (optional)</p>
              <label className="flex cursor-pointer items-center justify-center gap-2 rounded-xl border-2 border-dashed border-rule-strong bg-surface/60 px-4 py-6 text-[15px] hover:bg-surface has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-ink">
                <Plus className="size-4" /> Add files
                <input
                  type="file"
                  multiple
                  className="sr-only"
                  accept={accept.join(",")}
                  onChange={(e) => {
                    setFiles((f) => [...f, ...Array.from(e.target.files ?? [])].slice(0, 10));
                    e.target.value = "";
                  }}
                />
              </label>
              <ul className="mt-3 divide-y divide-rule rounded-xl border border-rule bg-surface">
                {files.length === 0 && <li className="p-4 text-sm text-ink-3">No files added.</li>}
                {files.map((f, i) => (
                  <li key={i} className="flex items-center gap-3 px-4 py-2.5 text-[15px]">
                    {f.type.startsWith("video") ? <Film className="size-4 text-ink-2" /> : <ImageIcon className="size-4 text-ink-2" />}
                    <span className="min-w-0 flex-1 truncate">{f.name}</span>
                    <span className="tabular text-sm text-ink-3">{bytes(f.size)}</span>
                    <button type="button" className="cursor-pointer rounded p-1 text-ink-3 hover:text-bad" aria-label={`Remove ${f.name}`} onClick={() => setFiles((x) => x.filter((_, j) => j !== i))}>
                      <X className="size-4" />
                    </button>
                  </li>
                ))}
              </ul>
            </div>
            <div className="lg:col-span-2">
              {submit.error && <div className="mb-4"><ErrorNotice error={submit.error} title="The items could not be submitted" /></div>}
              <Button size="lg" disabled={submit.isPending || (!text.trim() && files.length === 0)} onClick={() => submit.mutate()}>
                {submit.isPending ? "Uploading" : "Analyse all items"}
              </Button>
              <p className="mt-3 max-w-[75ch] text-sm text-ink-2">
                There is no combined score. The engines were trained separately and measure different things, so their outputs are shown next to
                each other and never averaged.
              </p>
            </div>
          </section>
        )}

        {batchId && (
          <>
            <div className="flex flex-wrap items-center justify-between gap-3">
              <p className="text-ink-2">{batch.data?.complete ? "All items have finished." : "Items are being analysed. This page updates automatically."}</p>
              <Button
                variant="secondary"
                onClick={() => {
                  setParams({});
                  setText("");
                  setFiles([]);
                  submit.reset();
                }}
              >
                Start a new set
              </Button>
            </div>
            {submit.data && submit.data.rejected.length > 0 && (
              <Panel className="border-warn/40 p-5">
                <p className="font-semibold">Some items were not accepted</p>
                <ul className="mt-2 list-disc pl-5 text-[15px] text-ink-2">
                  {submit.data.rejected.map((r, i) => (
                    <li key={i}>
                      {r.item}: {r.error.message}
                    </li>
                  ))}
                </ul>
              </Panel>
            )}
            {batch.error && <ErrorNotice error={batch.error} />}
            {batch.data && (
              <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
                <section>
                  <SectionTitle title="Items" />
                  <HistoryRows items={batch.data.items} />
                </section>
                <section>
                  <SectionTitle title="Findings side by side" />
                  <Panel className="p-5">
                    <ul className="space-y-3 text-[15px]">
                      {batch.data.findings.map((f, i) => (
                        <li key={i} className="border-l-2 border-rule-strong pl-3">
                          {f}
                        </li>
                      ))}
                    </ul>
                    <p className="mt-5 rounded-lg bg-surface-2 p-3 text-sm text-ink-2">{batch.data.note}</p>
                  </Panel>
                  <p className="mt-3 text-sm text-ink-3">
                    Open an item for its full report, or find it later in <Link to="/history" className="underline underline-offset-4">history</Link>.
                  </p>
                </section>
              </div>
            )}
          </>
        )}
      </Page>
    </>
  );
}
