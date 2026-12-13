import { useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import { PageHeader, Page } from "@/layouts/AppShell";
import { Button } from "@/components/ui/button";
import { EngineUnavailable } from "@/components/EngineState";
import { ErrorNotice } from "@/components/ErrorNotice";
import { JobProgress } from "@/components/JobProgress";
import { TextResultView } from "@/components/results/TextResultView";
import { TERMINAL, useJob, useModelsStatus, usePublicConfig } from "@/hooks/queries";
import { api } from "@/services/api";
import type { AnalysisRecord, TextResult } from "@/types/api";
import { cn } from "@/lib/utils";

                                                                                             
                                                                          
const EXAMPLE = `India's Chandrayaan-3 mission landed its Vikram lander near the Moon's south pole on 23 August 2023, making India the first country to land in that region.

The Indian Space Research Organisation (ISRO) launched the mission from the Satish Dhawan Space Centre in Sriharikota on 14 July 2023.

The mission cost more than 2 billion US dollars, making it one of the most expensive lunar missions ever attempted.

The Pragyan rover later confirmed the presence of sulphur in the lunar surface near the landing site.

Many commentators believe India will become the world's leading space power within the next decade.`;

const STEPS = [
  { stage: "validation", label: "Validate the article" },
  { stage: "claim_extraction", label: "Extract claims" },
  { stage: "query_generation", label: "Write search queries" },
  { stage: "research", label: "Search, read sources and verify claims" },
  { stage: "overall", label: "Write the overall assessment" },
  { stage: "finalising", label: "Prepare the report" },
];

export default function TextPage() {
  const [params, setParams] = useSearchParams();
  const jobId = params.get("job");
  const [text, setText] = useState("");
  const { data: status } = useModelsStatus();
  const { data: cfg } = usePublicConfig();
  const qc = useQueryClient();
  const max = cfg?.max_text_chars ?? 15000;
  const min = cfg?.min_text_chars ?? 25;

  const submit = useMutation({
    mutationFn: () => api.analyzeText(text),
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

  const engine = status?.text;
  const unavailable = engine && !engine.available;
  const tooLong = text.length > max;
  const running = !!jobId && !done;

  return (
    <>
      <PageHeader
        title="Verify a news article"
        intro="Paste an English news article. Each factual claim is searched on the live web and judged only on the sources retrieved for it."
      />
      <Page className="space-y-8">
        {unavailable && <EngineUnavailable status={engine} />}

        {!jobId && (
          <section className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_300px]">
            <div>
              <label htmlFor="article" className="mb-2 block font-medium">
                Article text
              </label>
              <textarea
                id="article"
                value={text}
                onChange={(e) => setText(e.target.value)}
                rows={16}
                placeholder="Paste the full text of an English news article here."
                className="read w-full resize-y rounded-xl border border-rule-strong bg-surface p-5 text-[18px] leading-relaxed placeholder:text-ink-3 focus:border-ink focus:outline-none"
                aria-describedby="article-count"
              />
              <div className="mt-2 flex flex-wrap items-center justify-between gap-3">
                <span id="article-count" className={cn("tabular text-sm", tooLong ? "font-medium text-bad" : "text-ink-2")}>
                  {text.length.toLocaleString()} / {max.toLocaleString()} characters
                </span>
                <div className="flex gap-2">
                  <Button variant="ghost" size="sm" onClick={() => setText("")} disabled={!text}>
                    Clear
                  </Button>
                  <Button variant="secondary" size="sm" onClick={() => setText(EXAMPLE)}>
                    Use example article
                  </Button>
                </div>
              </div>
              {submit.error && <div className="mt-4"><ErrorNotice error={submit.error} title="The article could not be submitted" /></div>}
              <Button
                size="lg"
                className="mt-6"
                onClick={() => submit.mutate()}
                disabled={!!unavailable || submit.isPending || text.trim().length < min || tooLong}
              >
                {submit.isPending ? "Starting" : "Analyse article"}
              </Button>
            </div>
            <aside className="space-y-4 text-[15px] text-ink-2">
              <div className="rounded-xl border border-rule bg-surface p-5">
                <h2 className="font-semibold text-ink">Before you start</h2>
                <ul className="mt-2 list-disc space-y-1.5 pl-5">
                  <li>English text only, {min} to {max.toLocaleString()} characters.</li>
                  <li>Up to 10 factual claims are checked; opinions and predictions are labelled, not verified.</li>
                  <li>Each claim uses 1 to 2 searches and 2 to 3 sources, so a run takes one to a few minutes.</li>
                  <li>Uses your configured search and language-model API credits.</li>
                </ul>
              </div>
              <p className="text-sm">
                The example article mixes accurate statements with a deliberately wrong cost figure and an opinion, so you can see several
                verdicts in one report.
              </p>
            </aside>
          </section>
        )}

        {jobId && (
          <div className="flex flex-wrap items-center justify-between gap-3">
            <p className="text-ink-2">{running ? "Verification in progress. You can leave this page; the result is saved to history." : "Verification finished."}</p>
            <Button variant="secondary" onClick={() => setParams({})}>
              Verify another article
            </Button>
          </div>
        )}
        {jobId && job.error && <ErrorNotice error={job.error} title="The job status could not be loaded" />}
        {running && <JobProgress job={job.data} steps={STEPS} />}
        {done && job.data?.status === "failed" && !job.data.record?.result && <ErrorNotice error={job.data.error ?? { message: "The analysis failed." }} title="The analysis failed" />}
        {done && job.data?.record?.result && <TextResultView record={job.data.record as AnalysisRecord<TextResult>} />}
      </Page>
    </>
  );
}
