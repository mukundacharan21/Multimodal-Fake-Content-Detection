import { useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import { PageHeader, Page } from "@/layouts/AppShell";
import { Button } from "@/components/ui/button";
import { FileDrop } from "@/components/FileDrop";
import { EngineUnavailable } from "@/components/EngineState";
import { ErrorNotice } from "@/components/ErrorNotice";
import { JobProgress } from "@/components/JobProgress";
import { DefinitionList } from "@/components/ui/panel";
import { VideoResultView } from "@/components/results/VideoResultView";
import { TERMINAL, useJob, useModelsStatus, usePublicConfig } from "@/hooks/queries";
import { api } from "@/services/api";
import type { AnalysisRecord, VideoResult } from "@/types/api";
import { bytes, seconds } from "@/utils/format";

const STEPS = [
  { stage: "queued", label: "Wait for a free model slot" },
  { stage: "loading_model", label: "Load the video model" },
  { stage: "metadata", label: "Read video metadata" },
  { stage: "sampling", label: "Sample 3 clips of 16 frames" },
  { stage: "decoding", label: "Decode frames and crop the face" },
  { stage: "inference", label: "Run EfficientNetV2B0 + BiGRU" },
  { stage: "explain", label: "Grad-CAM for suspicious frames" },
  { stage: "artifacts", label: "Save frames and the report" },
];

export default function VideoPage() {
  const [params, setParams] = useSearchParams();
  const jobId = params.get("job");
  const [file, setFile] = useState<File | null>(null);
  const [meta, setMeta] = useState<{ duration: number; w: number; h: number } | null>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const { data: status } = useModelsStatus();
  const { data: cfg } = usePublicConfig();
  const qc = useQueryClient();
  const url = useMemo(() => (file ? URL.createObjectURL(file) : null), [file]);
  useEffect(() => () => {
    if (url) URL.revokeObjectURL(url);
  }, [url]);

  const submit = useMutation({
    mutationFn: (f: File) => api.analyzeVideo(f),
    onSuccess: (acc) => {
      setParams({ job: acc.job_id });
      toast.success("Video analysis started");
    },
  });
  const job = useJob(jobId);
  const done = job.data && TERMINAL.includes(job.data.status);
  useEffect(() => {
    if (done) {
      qc.invalidateQueries({ queryKey: ["stats"] });
      qc.invalidateQueries({ queryKey: ["history"] });
      qc.invalidateQueries({ queryKey: ["models-status"] });
    }
  }, [done, qc]);

  const engine = status?.video;
  const unavailable = engine && !engine.available;
  const exts = cfg?.video_extensions ?? [".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"];
  const running = !!jobId && !done;

  const player = url && (
    <video
      ref={videoRef}
      src={url}
      controls
      preload="metadata"
      className="mx-auto max-h-[420px] w-full rounded-lg bg-black"
      onLoadedMetadata={(e) => setMeta({ duration: e.currentTarget.duration, w: e.currentTarget.videoWidth, h: e.currentTarget.videoHeight })}
    />
  );

  const seek = (t: number) => {
    const v = videoRef.current;
    if (v) {
      v.currentTime = t;
      v.pause();
      v.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  };

  return (
    <>
      <PageHeader
        title="Check a video"
        intro="Upload a video with a visible face. Short runs of consecutive frames are analysed in time, and the result shows which sampled frames looked most manipulated."
      />
      <Page className="space-y-8">
        {unavailable && <EngineUnavailable status={engine} />}

        {!jobId && (
          <section className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_300px]">
            <div>
              <FileDrop
                kind="video"
                accept={exts}
                maxMb={cfg?.max_video_upload_mb ?? 250}
                file={file}
                onFile={(f) => {
                  setFile(f);
                  setMeta(null);
                  submit.reset();
                }}
                disabled={submit.isPending}
                preview={
                  <div>
                    {player}
                    {file && (
                      <DefinitionList
                        className="mt-3"
                        rows={[
                          ["File size", `${bytes(file.size)} (limit ${cfg?.max_video_upload_mb ?? 250} MB)`],
                          ["Duration", meta ? seconds(meta.duration) : "reading"],
                          ["Resolution", meta ? `${meta.w}×${meta.h}` : "reading"],
                        ]}
                      />
                    )}
                  </div>
                }
              />
              {submit.error && <div className="mt-4"><ErrorNotice error={submit.error} title="The video could not be submitted" /></div>}
              <Button size="lg" className="mt-6" disabled={!file || submit.isPending || !!unavailable} onClick={() => file && submit.mutate(file)}>
                {submit.isPending ? "Uploading" : "Analyse video"}
              </Button>
            </div>
            <aside className="rounded-xl border border-rule bg-surface p-5 text-[15px] text-ink-2">
              <h2 className="font-semibold text-ink">Supported videos</h2>
              <ul className="mt-2 list-disc space-y-1.5 pl-5">
                <li>{exts.map((e) => e.slice(1).toUpperCase()).join(", ")}, up to {cfg?.max_video_upload_mb ?? 250} MB.</li>
                <li>The model was trained on face manipulations (FaceForensics++). It is not built to detect fully AI-generated scenes.</li>
                <li>Processing runs in the background and usually takes under a minute on a GPU, longer on a CPU.</li>
                <li>Your browser plays the preview locally. The server deletes the upload after analysis and keeps only sampled frames.</li>
              </ul>
            </aside>
          </section>
        )}

        {jobId && (
          <div className="flex flex-wrap items-center justify-between gap-3">
            <p className="text-ink-2">{running ? "Analysis in progress. You can leave this page; the result is saved to history." : "Analysis finished."}</p>
            <Button
              variant="secondary"
              onClick={() => {
                setParams({});
                setFile(null);
                submit.reset();
              }}
            >
              Check another video
            </Button>
          </div>
        )}
        {jobId && url && <div className="max-w-3xl">{player}</div>}
        {jobId && job.error && <ErrorNotice error={job.error} title="The job status could not be loaded" />}
        {running && <JobProgress job={job.data} steps={STEPS} />}
        {done && job.data?.status === "failed" && <ErrorNotice error={job.data.error ?? { message: "The analysis failed." }} title="The analysis failed" />}
        {done && job.data?.record?.result && (
          <VideoResultView record={job.data.record as AnalysisRecord<VideoResult>} onSeek={url ? seek : undefined} />
        )}
      </Page>
    </>
  );
}
