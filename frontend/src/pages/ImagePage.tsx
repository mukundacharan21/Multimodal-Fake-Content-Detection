import { useEffect, useMemo, useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import { PageHeader, Page } from "@/layouts/AppShell";
import { Button } from "@/components/ui/button";
import { FileDrop } from "@/components/FileDrop";
import { EngineUnavailable } from "@/components/EngineState";
import { ErrorNotice } from "@/components/ErrorNotice";
import { ImageResultView } from "@/components/results/ImageResultView";
import { useModelsStatus, usePublicConfig } from "@/hooks/queries";
import { api } from "@/services/api";
import type { AnalysisRecord, ImageResult } from "@/types/api";

export default function ImagePage() {
  const [file, setFile] = useState<File | null>(null);
  const { data: status } = useModelsStatus();
  const { data: cfg } = usePublicConfig();
  const qc = useQueryClient();
  const url = useMemo(() => (file ? URL.createObjectURL(file) : null), [file]);
  useEffect(() => () => {
    if (url) URL.revokeObjectURL(url);
  }, [url]);

  const run = useMutation({
    mutationFn: (f: File) => api.analyzeImage(f),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["stats"] });
      qc.invalidateQueries({ queryKey: ["history"] });
      qc.invalidateQueries({ queryKey: ["models-status"] });
      toast.success("Image analysed");
    },
  });

  const engine = status?.image;
  const unavailable = engine && !engine.available;
  const exts = cfg?.image_extensions ?? [".bmp", ".jpeg", ".jpg", ".png", ".webp"];

  const reset = () => {
    setFile(null);
    run.reset();
  };

  return (
    <>
      <PageHeader
        title="Check an image"
        intro="Upload a face image. The ResNet50 + CBAM + SRM classifier estimates whether it is real or fake and shows the regions that drove its decision."
      />
      <Page className="space-y-8">
        {unavailable && <EngineUnavailable status={engine} />}

        {!run.data && (
          <section className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_300px]">
            <div>
              <FileDrop
                kind="image"
                accept={exts}
                maxMb={cfg?.max_image_upload_mb ?? 20}
                file={file}
                onFile={(f) => {
                  setFile(f);
                  run.reset();
                }}
                disabled={run.isPending}
                preview={
                  url && (
                    <div className="relative mx-auto max-w-md overflow-hidden rounded-lg">
                      <img src={url} alt="Selected image preview" className="max-h-96 w-full object-contain" />
                      {run.isPending && (
                        <div className="absolute inset-0 bg-ink/10" aria-hidden>
                          <div className="absolute inset-x-0 h-1/3 animate-[scan_1.6s_ease-in-out_infinite] bg-gradient-to-b from-transparent via-paper/50 to-transparent" />
                        </div>
                      )}
                    </div>
                  )
                }
              />
              {run.error && <div className="mt-4"><ErrorNotice error={run.error} title="The image could not be analysed" /></div>}
              <Button size="lg" className="mt-6" disabled={!file || run.isPending || !!unavailable} onClick={() => file && run.mutate(file)}>
                {run.isPending ? "Analysing" : "Analyse image"}
              </Button>
              {run.isPending && <p className="mt-2 text-sm text-ink-2" aria-live="polite">Running the classifier and Grad-CAM. The first run also loads the model.</p>}
            </div>
            <aside className="rounded-xl border border-rule bg-surface p-5 text-[15px] text-ink-2">
              <h2 className="font-semibold text-ink">Supported images</h2>
              <ul className="mt-2 list-disc space-y-1.5 pl-5">
                <li>{exts.map((e) => e.slice(1).toUpperCase()).join(", ")}, up to {cfg?.max_image_upload_mb ?? 20} MB.</li>
                <li>Images are resized to 224×224 and normalised exactly as during training.</li>
                <li>The model was trained on face images; other subjects give less reliable results.</li>
                <li>The upload is deleted after analysis. Only previews and the Grad-CAM images are kept with the record.</li>
              </ul>
            </aside>
          </section>
        )}

        {run.data && (
          <>
            <div className="flex flex-wrap items-center justify-between gap-3">
              <p className="text-ink-2">Result for {run.data.input.filename}</p>
              <Button variant="secondary" onClick={reset}>
                Check another image
              </Button>
            </div>
            <ImageResultView record={run.data as AnalysisRecord<ImageResult>} />
          </>
        )}
      </Page>
    </>
  );
}
