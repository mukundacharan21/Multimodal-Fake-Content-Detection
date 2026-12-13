import { useEffect } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { ArrowLeft, Trash2 } from "lucide-react";
import { toast } from "sonner";
import { PageHeader, Page } from "@/layouts/AppShell";
import { Button } from "@/components/ui/button";
import { ConfirmDialog } from "@/components/ui/alert-dialog";
import { Skeleton } from "@/components/ui/skeleton";
import { ErrorNotice } from "@/components/ErrorNotice";
import { JobProgress } from "@/components/JobProgress";
import { AnalysisView } from "@/components/results/AnalysisView";
import { TERMINAL, useAnalysis, useJob } from "@/hooks/queries";
import { api } from "@/services/api";
import { dateTime } from "@/utils/format";

const TITLE = { text: "Article verification", image: "Image analysis", video: "Video analysis", crossmodal: "Article and image verification" } as const;

export default function AnalysisPage() {
  const { id } = useParams();
  const nav = useNavigate();
  const qc = useQueryClient();
  const rec = useAnalysis(id);
  const pending = rec.data && !TERMINAL.includes(rec.data.status);
  const job = useJob(pending ? id : null);

  useEffect(() => {
    if (job.data && TERMINAL.includes(job.data.status)) qc.invalidateQueries({ queryKey: ["analysis", id] });
  }, [job.data, id, qc]);

  const del = useMutation({
    mutationFn: () => api.deleteAnalysis(id as string),
    onSuccess: () => {
      toast.success("Analysis deleted");
      qc.invalidateQueries({ queryKey: ["history"] });
      qc.invalidateQueries({ queryKey: ["stats"] });
      nav("/history");
    },
  });

  const r = rec.data;
  return (
    <>
      <PageHeader title={r ? TITLE[r.modality] : "Analysis"} intro={
          r
            ? r.modality === "text"
              ? `“${r.title ?? ""}” Submitted ${dateTime(r.created_at)}.`
              : `${r.title ?? "Upload"}, submitted ${dateTime(r.created_at)}`
            : undefined
        }>
        <div className="flex gap-2">
          <Button asChild variant="ghost">
            <Link to="/history">
              <ArrowLeft /> History
            </Link>
          </Button>
          {r && (
            <ConfirmDialog
              title="Delete this analysis?"
              description="The stored report and its generated images will be removed. This cannot be undone."
              confirmLabel="Delete analysis"
              onConfirm={() => del.mutate()}
              trigger={
                <Button variant="danger">
                  <Trash2 /> Delete
                </Button>
              }
            />
          )}
        </div>
      </PageHeader>
      <Page>
        {rec.isLoading && <Skeleton className="h-96" />}
        {rec.error && <ErrorNotice error={rec.error} title="This analysis could not be loaded" />}
        {pending && (
          <JobProgress
            job={job.data}
            steps={[
              { stage: "queued", label: "Queued" },
              { stage: job.data?.progress?.stage ?? "processing", label: "Processing" },
            ]}
          />
        )}
        {r && !pending && <AnalysisView record={r} />}
      </Page>
    </>
  );
}
