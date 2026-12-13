import { useMutation, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import { PageHeader, Page } from "@/layouts/AppShell";
import { Button } from "@/components/ui/button";
import { Panel, DefinitionList } from "@/components/ui/panel";
import { Skeleton } from "@/components/ui/skeleton";
import { EngineStateLabel } from "@/components/EngineState";
import { ErrorNotice } from "@/components/ErrorNotice";
import { useModelsStatus } from "@/hooks/queries";
import { api } from "@/services/api";
import type { EngineStatus } from "@/types/api";

function Code({ children }: { children: React.ReactNode }) {
  return <code className="rounded bg-surface-2 px-1.5 py-0.5 text-[13px] break-all">{children}</code>;
}

function EngineSection({ s }: { s: EngineStatus }) {
  const qc = useQueryClient();
  const load = useMutation({
    mutationFn: () => api.loadModel(s.modality as "text" | "image" | "video"),
    onSuccess: () => {
      toast.success(`${s.name} loaded`);
      qc.invalidateQueries({ queryKey: ["models-status"] });
    },
    onError: (e: Error) => {
      toast.error(e.message);
      qc.invalidateQueries({ queryKey: ["models-status"] });
    },
  });
  const d = s.details ?? {};
  const rows: [React.ReactNode, React.ReactNode][] = [["State", <EngineStateLabel status={s} />], ["Message", s.message]];
  if (s.modality !== "text") {
    rows.push(["Checkpoint", s.checkpoint_path ? <Code>{s.checkpoint_path}</Code> : "not set"]);
    rows.push(["Checkpoint found", s.checkpoint_exists ? "Yes" : "No"]);
  }
  if (s.modality === "video") {
    const rc = d.run_config ?? {};
    rows.push(["Run configuration", `${rc.experiment_id ?? "n/a"} (${rc.config_hash ?? "n/a"}), ${s.run_config_source === "run_json" ? "read from run JSON" : "embedded recorded run"}`]);
    rows.push(["Scorer and threshold", `${rc.scorer} at ${rc.threshold}`]);
    rows.push(["Enabled domain", "Face manipulation (FaceForensics++ C23)"]);
    rows.push(["General AI-video mode", s.experimental_general_mode ?? "Not enabled"]);
    if (d.parameter_count) rows.push(["Parameters", Number(d.parameter_count).toLocaleString()]);
    if (d.face_detector) rows.push(["Face detector", d.face_detector]);
    if (d.precision) rows.push(["Precision", d.precision]);
  }
  if (s.modality === "image" && d.parameters) {
    rows.push(["Parameters", Number(d.parameters).toLocaleString()]);
    rows.push(["Device", `${d.device}${d.amp ? " (mixed precision)" : ""}`]);
  }
  if (s.modality === "text" && s.configuration) {
    Object.entries(s.configuration).forEach(([k, v]) => rows.push([k, v]));
  }
  if (s.env_vars) rows.push(["Environment variables", <span className="flex flex-wrap gap-1.5">{s.env_vars.map((e) => <Code key={e}>{e}</Code>)}</span>]);
  if (s.run_config_warnings?.length) rows.push(["Configuration notes", s.run_config_warnings.join(" ")]);

  return (
    <Panel className="p-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="text-xl font-semibold">{s.name}</h2>
          <p className="text-sm text-ink-3">
            {s.framework}, model id <Code>{s.model_id}</Code>
          </p>
        </div>
        {s.modality !== "text" && (
          <Button variant="secondary" size="sm" disabled={!s.available || s.loaded || load.isPending} onClick={() => load.mutate()}>
            {s.loaded ? "Loaded" : load.isPending ? "Loading" : "Load now"}
          </Button>
        )}
      </div>
      {d.architecture && <p className="mt-3 text-[15px] text-ink-2">{String(d.architecture)}</p>}
      <DefinitionList className="mt-4" rows={rows} />
      {s.required_files && (
        <p className="mt-4 text-sm text-ink-2">
          Required files: {s.required_files.join("; ")}. Missing files are never replaced by random or generic pretrained weights.
        </p>
      )}
    </Panel>
  );
}

export default function ModelsPage() {
  const { data, error, isLoading } = useModelsStatus();
  const m = data?.video.recorded_metrics;
  return (
    <>
      <PageHeader title="Model status" intro="Which detectors can run on this server, what they need, and the evaluation figures recorded when they were trained." />
      <Page className="space-y-6">
        {error && <ErrorNotice error={error} title="The backend could not be reached" />}
        {isLoading && <Skeleton className="h-96" />}
        {data && (
          <>
            <EngineSection s={data.text} />
            <EngineSection s={data.image} />
            <EngineSection s={data.video} />
            {m && (
              <Panel className="p-6">
                <h2 className="text-xl font-semibold">Recorded evaluation of the video model</h2>
                <p className="mt-1 max-w-[75ch] text-[15px] text-ink-2">
                  Copied from the training notebook's output for the run {data.video.details?.run_config?.experiment_id}. The figures describe those
                  test sets only; they are not a guarantee of accuracy on uploaded videos.
                </p>
                <div className="mt-4 grid gap-6 md:grid-cols-2">
                  <DefinitionList
                    rows={[
                      ["Test set", m.in_domain.dataset],
                      ["Videos", `${m.in_domain.n} (${m.in_domain.n_real} real, ${m.in_domain.n_fake} fake)`],
                      ["ROC-AUC", `${m.in_domain.roc_auc.toFixed(4)} (95% CI ${m.in_domain.roc_auc_ci95[0]} to ${m.in_domain.roc_auc_ci95[1]})`],
                      ["F1-score", m.in_domain.f1.toFixed(4)],
                      ["Balanced accuracy", m.in_domain.balanced_accuracy.toFixed(4)],
                      ["Threshold", `${m.in_domain.threshold}, selected on validation`],
                    ]}
                  />
                  <DefinitionList
                    rows={[
                      ["Cross-dataset test", m.cross_dataset.dataset],
                      ["Videos", `${m.cross_dataset.n}`],
                      ["ROC-AUC", `${m.cross_dataset.roc_auc.toFixed(4)} (95% CI ${m.cross_dataset.roc_auc_ci95[0]} to ${m.cross_dataset.roc_auc_ci95[1]})`],
                      ["F1-score", m.cross_dataset.f1.toFixed(4)],
                      ["Balanced accuracy", m.cross_dataset.balanced_accuracy.toFixed(4)],
                    ]}
                  />
                </div>
                <p className="mt-4 text-sm text-ink-3">
                  The image notebook and the text module do not include held-out evaluation results, so this site reports none for them.
                </p>
              </Panel>
            )}
            <p className="text-sm text-ink-3">
              Concurrent model inferences allowed: {data.inference.max_concurrent}. Running now: {data.inference.active}. Background jobs:{" "}
              {data.inference.active_jobs}.
            </p>
          </>
        )}
      </Page>
    </>
  );
}
