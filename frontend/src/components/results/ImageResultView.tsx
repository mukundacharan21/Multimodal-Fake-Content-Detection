import { useState } from "react";
import type { AnalysisRecord, ImageResult } from "@/types/api";
import { BinaryVerdict } from "@/components/VerdictBadge";
import { ScoreScale } from "@/components/ScoreScale";
import { Panel, SectionTitle, DefinitionList } from "@/components/ui/panel";
import { AnalysisMetadata, Notes, ReportDownloads } from "@/components/ResultMeta";
import { bytes, num, pct } from "@/utils/format";

export function ImageResultView({ record }: { record: AnalysisRecord<ImageResult> }) {
  const r = record.result as ImageResult;
  const [alpha, setAlpha] = useState(0.45);                                  
  const inp = record.input;

  return (
    <div className="space-y-10">
      <section className="grid gap-8 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.1fr)] lg:items-end">
        <div>
          <p className="text-sm font-medium text-ink-2">Classifier output</p>
          <div className="mt-2 flex flex-wrap items-center gap-4">
            <BinaryVerdict label={r.label} />
            <span className="tabular text-[1.35rem] font-semibold">{pct(r.confidence, 2)} confidence</span>
          </div>
          <p className="mt-3 max-w-[60ch] text-[15px] text-ink-2">
            The ResNet50 + CBAM + SRM model gives a fake probability of <span className="tabular font-medium text-ink">{num(r.fake_probability, 4)}</span>.
            Images at or above {r.threshold} are labelled fake; the confidence is the probability of the label shown.
          </p>
          <div className="mt-5">
            <ReportDownloads record={record} />
          </div>
        </div>
        <Panel className="p-5">
          <ScoreScale value={r.fake_probability} threshold={r.threshold} lowLabel="real" highLabel="fake" valueLabel="fake probability" />
        </Panel>
      </section>

      <section>
        <SectionTitle title="Original and Grad-CAM">
          <label className="flex items-center gap-3 text-sm text-ink-2">
            Heatmap strength
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={alpha}
              onChange={(e) => setAlpha(Number(e.target.value))}
              className="w-36 accent-[var(--ink)]"
              aria-label="Grad-CAM overlay strength"
            />
            <span className="tabular w-10">{Math.round(alpha * 100)}%</span>
          </label>
        </SectionTitle>
        <div className="grid gap-4 md:grid-cols-2">
          <figure className="overflow-hidden rounded-xl border border-rule bg-surface">
            <div className="grid aspect-square place-items-center bg-surface-2">
              <img src={r.images.original} alt={`Uploaded image ${inp.filename}`} className="size-full object-contain" />
            </div>
            <figcaption className="border-t border-rule px-4 py-3 text-sm text-ink-2">
              Uploaded image, {inp.width}×{inp.height} {inp.format}
            </figcaption>
          </figure>
          <figure className="overflow-hidden rounded-xl border border-rule bg-surface">
            <div className="relative aspect-square bg-surface-2">
              <img src={r.images.model_input} alt="Model input, resized to 224 by 224" className="absolute inset-0 size-full object-contain [image-rendering:auto]" />
              {r.images.gradcam_heatmap && (
                <img
                  src={r.images.gradcam_heatmap}
                  alt="Grad-CAM heatmap over the model input"
                  className="absolute inset-0 size-full object-contain"
                  style={{ opacity: alpha }}
                />
              )}
            </div>
            <figcaption className="border-t border-rule px-4 py-3 text-sm text-ink-2">
              {r.gradcam.available
                ? "Grad-CAM over the 224×224 model input. Warm colours increased the fake score most."
                : "Grad-CAM could not be generated for this image."}
            </figcaption>
          </figure>
        </div>
        <div className="mt-4 grid gap-4 md:grid-cols-[minmax(0,1fr)_auto]">
          <p className="max-w-[80ch] text-[15px] text-ink-2">{r.gradcam.explanation}</p>
          <div className="flex items-center gap-2 text-xs text-ink-3" aria-hidden>
            <span>Low</span>
            <span className="h-2.5 w-40 rounded-full" style={{ background: "linear-gradient(90deg,#00007f,#0000ff,#00ffff,#7fff7f,#ffff00,#ff0000,#7f0000)" }} />
            <span>High influence</span>
          </div>
        </div>
      </section>

      <Notes warnings={record.warnings} limitations={record.limitations} />

      <section className="grid gap-6 lg:grid-cols-2">
        <Panel className="p-5">
          <SectionTitle title="Prediction details" />
          <DefinitionList
            rows={[
              ["Label", r.label],
              ["Fake probability (sigmoid)", num(r.fake_probability, 6)],
              ["Real probability", num(r.real_probability, 6)],
              ["Raw logit", num(r.logit, 4)],
              ["Threshold", r.threshold],
              ["Decision rule", r.decision_rule],
              ["Preprocessing", `${r.preprocessing.resize}; ${r.preprocessing.normalization}`],
              ["Grad-CAM layer", r.gradcam.target_layer],
            ]}
          />
        </Panel>
        <Panel className="p-5">
          <SectionTitle title="Analysis record" />
          <AnalysisMetadata
            record={record}
            extra={[
              ["File", inp.filename],
              ["File size", bytes(inp.size_bytes)],
              ["SHA-256", <code className="text-[12px] break-all">{inp.sha256}</code>],
            ]}
          />
        </Panel>
      </section>
    </div>
  );
}
