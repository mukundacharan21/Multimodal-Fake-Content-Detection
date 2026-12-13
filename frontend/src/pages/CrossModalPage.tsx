import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import { PageHeader, Page } from "@/layouts/AppShell";
import { Button } from "@/components/ui/button";
import { FileDrop } from "@/components/FileDrop";
import { EngineUnavailable, EngineStateLabel } from "@/components/EngineState";
import { ErrorNotice } from "@/components/ErrorNotice";
import { StageProgress } from "@/components/StageProgress";
import { CrossModalResultView } from "@/components/results/CrossModalResultView";
import { TERMINAL, useJob, useModelsStatus, usePublicConfig } from "@/hooks/queries";
import { api } from "@/services/api";
import type { AnalysisRecord, CrossModalResult } from "@/types/api";
import { cn } from "@/lib/utils";

export default function CrossModalPage() {
  const [params, setParams] = useSearchParams();
  const jobId = params.get("job");
  const [text, setText] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const { data: status } = useModelsStatus();
  const { data: cfg } = usePublicConfig();
  const qc = useQueryClient();
  const max = cfg?.max_text_chars ?? 15000;
  const min = cfg?.min_text_chars ?? 25;
  const exts = cfg?.image_extensions ?? [".bmp", ".jpeg", ".jpg", ".png", ".webp"];

  const url = useMemo(() => (file ? URL.createObjectURL(file) : null), [file]);
  useEffect(() => () => {
    if (url) URL.revokeObjectURL(url);
  }, [url]);

  const submit = useMutation({
    mutationFn: () => api.analyzeCrossModal(text, file as File),
    onSuccess: (acc) => {
      setParams({ job: acc.job_id });
      toast.success("Verification started");
    },
  });
  const job = useJob(jobId);
  const done = job.data && TERMINAL.includes(job.data.status);

  useEffect(() => {
    if (done) {
      qc.invalidateQueries({ queryKey: ["stats"] });
      qc.invalidateQueries({ queryKey: ["history"] });
    }
  }, [done, qc]);

  const textEngine = status?.text;
  const imageEngine = status?.image;
  const vision = status?.vision;
  const blocked = (textEngine && !textEngine.available) || (imageEngine && !imageEngine.available);
  const chars = text.trim().length;
  const tooLong = text.length > max;
  const tooShort = chars > 0 && chars < min;
  const missing = !chars ? "Paste the article text." : !file ? "Add the image published with the article." : null;
  const running = !!jobId && !done;
  const record = job.data?.record as AnalysisRecord<CrossModalResult> | undefined;

  const reset = () => {
    setParams({});
    submit.reset();
  };

  return (
    <>
      <PageHeader
        title="Cross-Modal Verification"
        intro="Check a news article together with the image published alongside it. The claims, the image's authenticity and whether the image actually shows what the article describes are judged separately."
      />
      <Page className="space-y-8">
        {!jobId && (
          <>
            {textEngine && !textEngine.available && <EngineUnavailable status={textEngine} />}
            {imageEngine && !imageEngine.available && <EngineUnavailable status={imageEngine} />}
            {vision && !vision.available && (
              <div role="status" className="rounded-xl border border-warn/40 bg-warn/6 p-5 text-[15px]">
                <p className="font-semibold">Visual content understanding is not configured</p>
                <p className="mt-1 text-ink-2">
                  {vision.message} The article and the image can still be checked, but they will not be compared with each other. The image
                  classifier is never used in place of visual understanding.
                </p>
              </div>
            )}

            <section className="grid gap-6 lg:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)]">
              <div>
                <label htmlFor="cm-article" className="mb-2 block font-medium">
                  Article text
                </label>
                <textarea
                  id="cm-article"
                  value={text}
                  onChange={(e) => setText(e.target.value)}
                  rows={14}
                  disabled={submit.isPending}
                  placeholder="Paste the full text of an English news article."
                  aria-invalid={tooLong || tooShort}
                  aria-describedby="cm-count"
                  className="read w-full resize-y rounded-xl border border-rule-strong bg-surface p-5 text-[18px] leading-relaxed placeholder:text-ink-3 focus:border-ink focus:outline-none aria-[invalid=true]:border-bad"
                />
                <div className="mt-2 flex flex-wrap items-center justify-between gap-3">
                  <span id="cm-count" className={cn("tabular text-sm", tooLong || tooShort ? "font-medium text-bad" : "text-ink-2")}>
                    {text.length.toLocaleString()} / {max.toLocaleString()} characters
                    {tooShort && `, at least ${min} needed`}
                    {tooLong && ", too long"}
                  </span>
                  <Button variant="ghost" size="sm" onClick={() => setText("")} disabled={!text || submit.isPending}>
                    Clear
                  </Button>
                </div>
              </div>

              <div>
                <p className="mb-2 font-medium">Image published with the article</p>
                <FileDrop
                  kind="image"
                  accept={exts}
                  maxMb={cfg?.max_image_upload_mb ?? 20}
                  file={file}
                  onFile={(f) => {
                    setFile(f);
                    submit.reset();
                  }}
                  disabled={submit.isPending}
                  preview={url && <img src={url} alt="Selected image preview" className="mx-auto max-h-80 w-full rounded-lg object-contain" />}
                />
              </div>
            </section>

            {submit.error && <ErrorNotice error={submit.error} title="The article and image could not be submitted" />}

            <section className="flex flex-col gap-6 border-t border-rule pt-6 lg:flex-row lg:items-start lg:justify-between">
              <div>
                <Button size="lg" onClick={() => submit.mutate()} disabled={!!blocked || submit.isPending || !!missing || tooShort || tooLong}>
                  {submit.isPending ? "Starting" : "Verify Article & Image"}
                </Button>
                <p className="mt-2 text-sm text-ink-2" aria-live="polite">
                  {missing ?? "A run takes one to a few minutes, mostly for the web search behind each claim."}
                </p>
              </div>
              <dl className="grid gap-x-8 gap-y-2 text-sm sm:grid-cols-[auto_auto]">
                <dt className="text-ink-2">Claim verification</dt>
                <dd><EngineStateLabel status={textEngine} /></dd>
                <dt className="text-ink-2">Image authenticity</dt>
                <dd><EngineStateLabel status={imageEngine} /></dd>
                <dt className="text-ink-2">Visual understanding</dt>
                <dd><EngineStateLabel status={vision} /></dd>
              </dl>
            </section>

            <aside className="grid gap-4 text-[15px] text-ink-2 md:grid-cols-3">
              <div>
                <h2 className="font-semibold text-ink">What gets checked</h2>
                <p className="mt-1">
                  Up to 10 factual claims against live web sources, the image with the face-manipulation classifier, and each claim against
                  what the image visibly shows.
                </p>
              </div>
              <div>
                <h2 className="font-semibold text-ink">What it will not do</h2>
                <p className="mt-1">
                  Judge the article from the image, treat a real-looking photo as correctly captioned, or guess who, where or when unless
                  it is readable in the image.
                </p>
              </div>
              <div>
                <h2 className="font-semibold text-ink">Files</h2>
                <p className="mt-1">
                  {exts.map((e) => e.slice(1).toUpperCase()).join(", ")} up to {cfg?.max_image_upload_mb ?? 20} MB. The upload is deleted after
                  analysis; the image is sent to your configured vision provider with its metadata removed.
                </p>
              </div>
            </aside>
          </>
        )}

        {jobId && (
          <div className="flex flex-wrap items-center justify-between gap-3">
            <p className="text-ink-2">
              {running ? "Verification in progress. You can leave this page; the result is saved to history." : "Verification finished."}
            </p>
            <Button variant="secondary" onClick={reset}>
              Verify another article and image
            </Button>
          </div>
        )}
        {jobId && job.error && <ErrorNotice error={job.error} title="The job status could not be loaded" />}
        {running && <StageProgress job={job.data} />}
        {done && job.data?.status === "failed" && (
          <>
            <ErrorNotice error={job.data.error ?? { message: "The analysis failed." }} title="The analysis failed" />
            {job.data.progress?.stages && <StageProgress job={job.data} finished />}
          </>
        )}
        {done && job.data?.status !== "failed" && record?.result && <CrossModalResultView record={record} />}
      </Page>
    </>
  );
}
