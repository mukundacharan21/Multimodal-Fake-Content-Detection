import type { AnalysisRecord, CrossModalResult, ImageResult, TextResult, VideoResult } from "@/types/api";
import { CrossModalResultView } from "./CrossModalResultView";
import { TextResultView } from "./TextResultView";
import { ImageResultView } from "./ImageResultView";
import { VideoResultView } from "./VideoResultView";
import { ErrorNotice } from "@/components/ErrorNotice";
import { Notes } from "@/components/ResultMeta";

                                                                         
export function AnalysisView({ record }: { record: AnalysisRecord }) {
  if (record.status === "failed" && !(record.modality === "text" && record.result)) {
    return (
      <div className="space-y-6">
        <ErrorNotice
          title="This analysis failed"
          error={{ name: "Error", message: record.error?.message ?? "The analysis did not complete." } as Error}
        />
        <Notes warnings={record.warnings} limitations={record.limitations} />
      </div>
    );
  }
  if (!record.result) return null;
  if (record.modality === "text") return <TextResultView record={record as AnalysisRecord<TextResult>} />;
  if (record.modality === "crossmodal") return <CrossModalResultView record={record as AnalysisRecord<CrossModalResult>} />;
  if (record.modality === "image") return <ImageResultView record={record as AnalysisRecord<ImageResult>} />;
  return <VideoResultView record={record as AnalysisRecord<VideoResult>} />;
}
