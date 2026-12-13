import { useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Flame, ScanFace } from "lucide-react";
import type { AnalysisRecord, VideoFrame, VideoResult } from "@/types/api";
import { BinaryVerdict } from "@/components/VerdictBadge";
import { ScoreScale } from "@/components/ScoreScale";
import { Panel, SectionTitle, DefinitionList } from "@/components/ui/panel";
import { Badge } from "@/components/ui/badge";
import { AnalysisMetadata, Notes, ReportDownloads } from "@/components/ResultMeta";
import { cn } from "@/lib/utils";
import { bytes, num, seconds } from "@/utils/format";

const tooltipStyle = { background: "var(--surface)", border: "1px solid var(--rule)", borderRadius: 8, color: "var(--ink)", fontSize: 13 };
const CLIP_NAMES = ["Clip 1 (centred)", "Clip 2", "Clip 3", "Clip 4", "Clip 5"];

function Timeline({ r, selected, onSelect }: { r: VideoResult; selected: VideoFrame; onSelect: (f: VideoFrame) => void }) {
  const dur = Math.max(r.video.duration || r.video.num_frames / (r.video.fps || 25), 0.001);
  const top = new Set(r.most_suspicious_frames.map((t) => t.position));
  return (
    <div>
      <div className="relative h-24 rounded-lg border border-rule bg-surface-2/60 px-3">
        <div className="ruler-ticks absolute inset-x-3 bottom-0 h-3" aria-hidden />
        {r.clips.map((c) => (
          <div key={c.clip_index} className="absolute inset-x-3" style={{ top: 10 + c.clip_index * 18 }}>
            {c.frames.map((f) => {
              const isSel = f.clip === selected.clip && f.position === selected.position;
              const hot = f.p_fake >= r.threshold;
              return (
                <button
                  key={f.position}
                  type="button"
                  onClick={() => onSelect(f)}
                  aria-label={`${CLIP_NAMES[c.clip_index]}, frame ${f.frame_index} at ${f.time_seconds.toFixed(2)} s, P(fake) ${f.p_fake.toFixed(2)}`}
                  className={cn(
                    "absolute top-0 h-3 w-1.5 -translate-x-1/2 cursor-pointer rounded-[2px] transition-transform hover:scale-y-150",
                    hot ? "bg-bad" : "bg-ink-2",
                    c.clip_index > 0 && "opacity-60",
                    isSel && "scale-y-150 outline-2 outline-offset-1 outline-ink",
                    c.clip_index === 0 && top.has(f.position) && "ring-2 ring-bad/40",
                  )}
                  style={{ left: `${(f.time_seconds / dur) * 100}%` }}
                />
              );
            })}
          </div>
        ))}
      </div>
      <div className="mt-1.5 flex justify-between text-xs text-ink-3">
        <span>0 s</span>
        <span>
          Each row is one evaluated clip; each mark is a sampled frame. Red marks have P(fake) at or above the threshold.
        </span>
        <span className="tabular">{seconds(dur)}</span>
      </div>
    </div>
  );
}

export function VideoResultView({ record, onSeek }: { record: AnalysisRecord<VideoResult>; onSeek?: (seconds: number) => void }) {
  const r = record.result as VideoResult;
  const [clipIdx, setClipIdx] = useState(0);
  const [selected, setSelected] = useState<VideoFrame>(() => {
    const t = r.most_suspicious_frames[0];
    return r.clips[0].frames[t ? t.position : 0];
  });
  const clip = r.clips[clipIdx];
  const chartData = useMemo(
    () => clip.frames.map((f) => ({ pos: f.position + 1, frame: f.frame_index, time: f.time_seconds, p: f.p_fake, a: f.attention })),
    [clip],
  );
  const camFor = (f: VideoFrame) => (f.clip === 0 ? r.most_suspicious_frames.find((t) => t.position === f.position)?.gradcam_url : undefined);
  const select = (f: VideoFrame) => {
    setSelected(f);
    setClipIdx(f.clip);
    onSeek?.(f.time_seconds);
  };
  const selCam = camFor(selected);

  return (
    <div className="space-y-10">
      {             }
      <section className="grid gap-8 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.1fr)] lg:items-end">
        <div>
          <p className="text-sm font-medium text-ink-2">Spatio-temporal model output</p>
          <div className="mt-2 flex flex-wrap items-center gap-4">
            <BinaryVerdict label={r.label} />
            <span className="tabular text-[1.35rem] font-semibold">Suspicion score {num(r.suspicion_score, 3)}</span>
          </div>
          <p className="mt-3 max-w-[62ch] text-[15px] text-ink-2">
            The score is the attention-weighted average of per-frame fake probabilities, averaged over {r.clips_evaluated} clips of{" "}
            {r.frames_per_clip} frames. Videos at or above the validation-selected threshold of {num(r.threshold, 3)} are labelled manipulated.
          </p>
          {r.near_threshold && (
            <p className="mt-3">
              <Badge tone="warn">Within 0.10 of the threshold: uncertain</Badge>
            </p>
          )}
          <div className="mt-5">
            <ReportDownloads record={record} />
          </div>
        </div>
        <Panel className="p-5">
          <ScoreScale value={r.suspicion_score} threshold={r.threshold} lowLabel="real" highLabel="manipulated" valueLabel="suspicion score" />
          <div className="mt-4 grid grid-cols-3 gap-3 border-t border-rule pt-4 text-center">
            {r.per_clip_scores.map((s, i) => (
              <div key={i}>
                <p className="tabular text-lg font-semibold">{num(s, 3)}</p>
                <p className="text-xs text-ink-3">{CLIP_NAMES[i]}</p>
              </div>
            ))}
          </div>
        </Panel>
      </section>

      <section className="grid grid-cols-2 gap-px overflow-hidden rounded-xl border border-rule bg-rule sm:grid-cols-4">
        {[
          ["Frames analysed", `${r.frames_analysed}`],
          ["Clips evaluated", `${r.clips_evaluated}`],
          ["Frames per clip", `${r.frames_per_clip} (4 × 4)`],
          ["Face crop", r.face.crop_used ? (r.face.found ? "Face found" : "No face, whole frame") : "Not used"],
        ].map(([k, v]) => (
          <div key={k} className="bg-surface px-5 py-4">
            <p className="text-sm text-ink-2">{k}</p>
            <p className="tabular mt-1 text-lg font-semibold">{v}</p>
          </div>
        ))}
      </section>

      {              }
      <section>
        <SectionTitle title="Where the sampled frames sit in the video">
          {onSeek && <span className="text-sm text-ink-2">Select a mark to jump the player to that frame.</span>}
        </SectionTitle>
        <Timeline r={r} selected={selected} onSelect={select} />
      </section>

      {            }
      <section>
        <SectionTitle title="Frame-level evidence">
          <div className="flex gap-1" role="tablist" aria-label="Clip">
            {r.clips.map((c) => (
              <button
                key={c.clip_index}
                role="tab"
                aria-selected={clipIdx === c.clip_index}
                onClick={() => setClipIdx(c.clip_index)}
                className={cn(
                  "cursor-pointer rounded-md px-3 py-1.5 text-sm",
                  clipIdx === c.clip_index ? "bg-ink text-paper" : "text-ink-2 hover:bg-surface-2",
                )}
              >
                {CLIP_NAMES[c.clip_index]}
              </button>
            ))}
          </div>
        </SectionTitle>
        <div className="grid gap-4 lg:grid-cols-2">
          <Panel className="p-5">
            <h3 className="font-semibold">Per-frame fake probability</h3>
            <p className="mb-3 text-sm text-ink-2">From the auxiliary frame head. Dashed line: the video threshold.</p>
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={chartData} margin={{ top: 8, right: 12, bottom: 4, left: -16 }}>
                  <CartesianGrid stroke="var(--rule)" vertical={false} />
                  <XAxis dataKey="pos" tick={{ fill: "var(--ink-3)", fontSize: 12 }} tickLine={false} axisLine={{ stroke: "var(--rule)" }} />
                  <YAxis domain={[0, 1]} ticks={[0, 0.25, 0.5, 0.75, 1]} tick={{ fill: "var(--ink-3)", fontSize: 12 }} tickLine={false} axisLine={false} />
                  <ReferenceLine y={r.threshold} stroke="var(--threshold)" strokeDasharray="5 4" />
                  <Tooltip
                    contentStyle={tooltipStyle}
                    labelFormatter={(_, p) => (p?.[0] ? `Frame ${p[0].payload.frame} at ${p[0].payload.time.toFixed(2)} s` : "")}
                    formatter={(v) => [Number(v).toFixed(3), "P(fake)"]}
                  />
                  <Line
                    type="linear"
                    dataKey="p"
                    stroke="var(--ink)"
                    strokeWidth={2}
                    isAnimationActive={false}
                    dot={(props: any) => (
                      <circle
                        key={props.index}
                        cx={props.cx}
                        cy={props.cy}
                        r={4.5}
                        fill={props.payload.p >= r.threshold ? "var(--bad)" : "var(--surface)"}
                        stroke={props.payload.p >= r.threshold ? "var(--bad)" : "var(--ink)"}
                        strokeWidth={2}
                        className="cursor-pointer"
                        onClick={() => select(clip.frames[props.index])}
                      />
                    )}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
            <p className="mt-1 text-center text-xs text-ink-3">Position of the frame within the clip</p>
          </Panel>
          <Panel className="p-5">
            <h3 className="font-semibold">Temporal attention weights</h3>
            <p className="mb-3 text-sm text-ink-2">
              How much each frame contributed to the clip embedding (weights sum to 1). Dashed line: uniform weight 1/16. Not a heatmap.
            </p>
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} margin={{ top: 8, right: 12, bottom: 4, left: -16 }} barCategoryGap={3}>
                  <CartesianGrid stroke="var(--rule)" vertical={false} />
                  <XAxis dataKey="pos" tick={{ fill: "var(--ink-3)", fontSize: 12 }} tickLine={false} axisLine={{ stroke: "var(--rule)" }} />
                  <YAxis tick={{ fill: "var(--ink-3)", fontSize: 12 }} tickLine={false} axisLine={false} tickFormatter={(v) => Number(v).toFixed(2)} />
                  <ReferenceLine y={r.primary_clip.uniform_attention} stroke="var(--threshold)" strokeDasharray="5 4" />
                  <Tooltip
                    cursor={{ fill: "var(--surface-2)" }}
                    contentStyle={tooltipStyle}
                    labelFormatter={(_, p) => (p?.[0] ? `Frame ${p[0].payload.frame} at ${p[0].payload.time.toFixed(2)} s` : "")}
                    formatter={(v) => [Number(v).toFixed(4), "Attention weight"]}
                  />
                  <Bar dataKey="a" radius={[3, 3, 0, 0]} isAnimationActive={false} onClick={(_: any, i: number) => select(clip.frames[i])} className="cursor-pointer">
                    {chartData.map((_, i) => (
                      <Cell key={i} fill={selected.clip === clipIdx && selected.position === i ? "var(--ink)" : "var(--ink-3)"} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
            <p className="mt-1 text-center text-xs text-ink-3">Position of the frame within the clip</p>
          </Panel>
        </div>
      </section>

      {                         }
      <section>
        <SectionTitle title="Frame gallery" />
        <div className="grid gap-6 xl:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)]">
          <div className="grid grid-cols-4 gap-2 sm:grid-cols-8 xl:grid-cols-4 2xl:grid-cols-8">
            {clip.frames.map((f) => {
              const isSel = selected.clip === f.clip && selected.position === f.position;
              const isTop = f.clip === 0 && r.most_suspicious_frames.some((t) => t.position === f.position);
              return (
                <button
                  key={f.position}
                  type="button"
                  onClick={() => select(f)}
                  className={cn(
                    "group relative cursor-pointer overflow-hidden rounded-md border text-left",
                    isSel ? "border-ink ring-2 ring-ink" : "border-rule hover:border-rule-strong",
                  )}
                  aria-label={`Frame ${f.frame_index}, P(fake) ${f.p_fake.toFixed(2)}`}
                  aria-pressed={isSel}
                >
                  <img src={f.image_url} alt="" loading="lazy" className="aspect-square w-full object-cover" />
                  <span className={cn("tabular absolute inset-x-0 bottom-0 px-1.5 py-0.5 text-[11px] font-medium text-white", f.p_fake >= r.threshold ? "bg-bad/85" : "bg-black/55")}>
                    {f.p_fake.toFixed(2)}
                  </span>
                  {isTop && (
                    <span className="absolute right-1 top-1 rounded bg-surface/90 p-0.5" title="Among the most suspicious frames">
                      <Flame className="size-3.5 text-bad" />
                    </span>
                  )}
                </button>
              );
            })}
          </div>

          <Panel className="p-5">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h3 className="font-semibold">
                Frame {selected.frame_index} at {selected.time_seconds.toFixed(2)} s
              </h3>
              <span className="text-sm text-ink-3">
                {CLIP_NAMES[selected.clip]}, position {selected.position + 1} of {r.frames_per_clip}
              </span>
            </div>
            <div className={cn("mt-4 grid gap-3", selCam ? "grid-cols-2" : "grid-cols-1")}>
              <figure>
                <img src={selected.image_url} alt={`Model input for frame ${selected.frame_index}`} className="w-full rounded-md border border-rule" />
                <figcaption className="mt-1.5 text-xs text-ink-3">Model input (224×224{r.face.found ? " face crop" : ""})</figcaption>
              </figure>
              {selCam && (
                <figure>
                  <img src={selCam} alt={`Grad-CAM for frame ${selected.frame_index}`} className="w-full rounded-md border border-rule" />
                  <figcaption className="mt-1.5 text-xs text-ink-3">Grad-CAM, spatial influence on the frame head</figcaption>
                </figure>
              )}
            </div>
            <DefinitionList
              className="mt-4"
              rows={[
                ["P(fake), frame head", <span className={selected.p_fake >= r.threshold ? "font-semibold text-bad" : ""}>{num(selected.p_fake, 4)}</span>],
                ["Temporal attention weight", `${num(selected.attention, 4)} (uniform ${num(r.primary_clip.uniform_attention, 4)})`],
                ["Segment", `${selected.segment + 1} of 4`],
              ]}
            />
            {!selCam && selected.clip === 0 && r.explainability.gradcam.available && (
              <p className="mt-3 text-sm text-ink-3">Grad-CAM is computed for the four most suspicious frames of clip 1.</p>
            )}
            <p className="mt-3 text-sm text-ink-2">{r.explainability.gradcam.explanation}</p>
          </Panel>
        </div>
      </section>

      {                  }
      {r.face.crop_used && r.face.context_preview_url && (
        <section className="grid gap-6 lg:grid-cols-[minmax(0,440px)_minmax(0,1fr)]">
          <figure>
            <img src={r.face.context_preview_url} alt="First sampled frame with the face crop box" className="w-full rounded-xl border border-rule" />
            <figcaption className="mt-2 text-sm text-ink-3">First sampled frame. The green box is the single crop applied to every frame of the clips.</figcaption>
          </figure>
          <div>
            <h3 className="flex items-center gap-2 font-semibold">
              <ScanFace className="size-5" aria-hidden /> Face crop
            </h3>
            <p className="mt-2 text-[15px] text-ink-2">
              The face model was trained on face crops: one square box per video (the union of detections, enlarged {r.face.crop_scale}×) so the crop
              cannot itself introduce frame-to-frame jitter.
            </p>
            <DefinitionList
              className="mt-3"
              rows={[
                ["Face found", r.face.found ? "Yes" : "No, the whole frame was used"],
                ["Detector", r.face.detector ?? "n/a"],
                ["Crop box (x, y, w, h)", r.face.box ? r.face.box.join(", ") : "n/a"],
              ]}
            />
          </div>
        </section>
      )}

      <Notes warnings={record.warnings} limitations={record.limitations} />

      <section className="grid gap-6 lg:grid-cols-2">
        <Panel className="p-5">
          <SectionTitle title="Video and model settings" />
          <DefinitionList
            rows={[
              ["Resolution", `${r.video.width}×${r.video.height}`],
              ["Frame rate", `${num(r.video.fps, 2)} fps`],
              ["Frames in file", `${r.video.num_frames}`],
              ["Duration", seconds(r.video.duration)],
              ["Scorer", `${r.scorer}: ${r.scorer_description}`],
              ["Threshold", <span>{num(r.threshold, 3)}<span className="mt-1 block text-sm text-ink-3">{r.threshold_note}</span></span>],
              ["Flip test-time augmentation", r.tta_flip ? "Yes" : "No"],
              ["Run configuration", `${r.run_config.experiment_id} (${r.run_config.config_hash}), ${r.run_config.source === "run_json" ? "from run JSON" : "embedded recorded run"}`],
              ["Degenerate clip", r.degenerate_clip ? "Yes, too few frames" : "No"],
            ]}
          />
        </Panel>
        <Panel className="p-5">
          <SectionTitle title="Analysis record" />
          <AnalysisMetadata
            record={record}
            extra={[
              ["File", record.input.filename],
              ["File size", bytes(record.input.size_bytes)],
              ["Inference time", seconds(r.timings_seconds.inference)],
            ]}
          />
        </Panel>
      </section>
    </div>
  );
}
