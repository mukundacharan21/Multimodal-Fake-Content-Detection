import { useMemo, useState } from "react";
import { ChevronDown } from "lucide-react";
import type { AnalysisRecord, ArticleClaim, ClaimImageComparison, CrossEvidence, CrossModalResult, VisualElement } from "@/types/api";
import { Badge } from "@/components/ui/badge";
import { Panel, SectionTitle, DefinitionList } from "@/components/ui/panel";
import { BinaryVerdict, ToneVerdict, VerdictChip } from "@/components/VerdictBadge";
import { ScoreScale } from "@/components/ScoreScale";
import { AnalysisMetadata, Notes, ReportDownloads } from "@/components/ResultMeta";
import { SourceLink } from "@/components/results/TextResultView";
import {
  AUTHENTICITY_META,
  FACTUALITY_META,
  FLAG_LABEL,
  RELATION_META,
  VERDICTS,
  relationshipMeta,
  type VerdictMeta,
} from "@/lib/verdicts";
import { cn } from "@/lib/utils";
import { bytes, num } from "@/utils/format";

const TOPIC: Record<string, string> = {
  same_subject: "Same subject",
  related_subject: "Related subject",
  unrelated_subject: "Unrelated subject",
  unclear: "Unclear",
};
const EVENT: Record<string, string> = {
  consistent_with_event: "Consistent with the reported event (not proof that it is that event)",
  not_the_event: "Not the reported event",
  cannot_tell: "Cannot tell from the image",
};

function words(s: string) {
  return s.replaceAll("_", " ");
}

function ElementTag({ id }: { id: string }) {
  return <span className="tabular inline-block rounded bg-surface-2 px-1.5 text-xs font-semibold text-ink-2 ring-1 ring-rule">{id}</span>;
}

                                                                           
function Overall({ r, record }: { r: CrossModalResult; record: AnalysisRecord }) {
  const f = r.final_assessment;
  const readings: [string, VerdictMeta][] = [
    ["Article factuality", FACTUALITY_META[r.article_factuality.verdict]],
    ["Image authenticity", AUTHENTICITY_META[r.image_authenticity.verdict]],
    ["Article-image relationship", relationshipMeta(r.relationship_verdict)],
  ];
  return (
    <section aria-labelledby="overall-title" className="grid gap-8 lg:grid-cols-[minmax(0,1.6fr)_minmax(280px,1fr)]">
      <div>
        <p className="text-sm font-medium text-ink-2">Overall assessment</p>
        <h2 id="overall-title" className="mt-1 text-[1.75rem] font-semibold leading-tight tracking-[-0.015em] sm:text-[2rem]">
          {f.headline}
        </h2>
        <p className="read mt-4 max-w-[68ch] text-[19px]">{f.summary}</p>
        {f.flags.length > 0 && (
          <ul className="mt-4 flex flex-wrap gap-2" aria-label="Flags">
            {f.flags.map((x) => (
              <li key={x}>
                <Badge tone={x === "comparison_not_completed" ? "neutral" : x === "article_partly_unsupported" ? "warn" : "bad"}>
                  {FLAG_LABEL[x] ?? words(x)}
                </Badge>
              </li>
            ))}
          </ul>
        )}
      </div>
      <Panel className="self-start p-5">
        <h3 className="font-semibold">Three separate findings</h3>
        <p className="mt-1 text-sm text-ink-2">Each answers a different question. They are never averaged or merged into one score.</p>
        <dl className="mt-4 divide-y divide-rule">
          {readings.map(([k, m]) => (
            <div key={k} className="flex items-center justify-between gap-3 py-2.5">
              <dt className="text-[15px] text-ink-2">{k}</dt>
              <dd>
                <ToneVerdict meta={m} />
              </dd>
            </div>
          ))}
        </dl>
        <div className="mt-4 border-t border-rule pt-4">
          <ReportDownloads record={record} />
        </div>
      </Panel>
    </section>
  );
}

                                                                                   
function AssessmentCard({ title, question, meta, children }: { title: string; question: string; meta: VerdictMeta; children: React.ReactNode }) {
  return (
    <Panel className="flex flex-col p-5 sm:p-6">
      <h3 className="text-lg font-semibold">{title}</h3>
      <p className="text-sm text-ink-3">{question}</p>
      <div className="mt-4">
        <ToneVerdict meta={meta} variant="solid" />
      </div>
      <div className="mt-4 flex-1 space-y-4 text-[15px]">{children}</div>
    </Panel>
  );
}

function ArticleCard({ r }: { r: CrossModalResult }) {
  const a = r.article_factuality;
  const counts = a.verdict_counts;
  const total = Object.values(counts).reduce((x, y) => x + (y ?? 0), 0);
  const opinions = r.article_claims.filter((c) => c.claim_type !== "factual").length;
  return (
    <AssessmentCard title="Article factuality" question="Are the article's claims supported by web evidence?" meta={FACTUALITY_META[a.verdict]}>
      <p className="text-ink-2">{a.explanation}</p>
      {total > 0 && (
        <div>
          <div className="flex h-2.5 overflow-hidden rounded-full ring-1 ring-rule" aria-hidden>
            {VERDICTS.filter((v) => counts[v.key]).map((v) => (
              <span key={v.key} style={{ width: `${((counts[v.key] ?? 0) / total) * 100}%`, background: v.color }} className="border-r-2 border-surface last:border-r-0" />
            ))}
          </div>
          <ul className="mt-2.5 space-y-1 text-sm">
            {VERDICTS.filter((v) => counts[v.key]).map((v) => (
              <li key={v.key} className="flex items-center justify-between gap-3">
                <span className="flex items-center gap-2 text-ink-2">
                  <span className="size-2.5 rounded-[3px]" style={{ background: v.color }} aria-hidden />
                  {v.label}
                </span>
                <span className="tabular">{counts[v.key]}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
      <p className="text-sm text-ink-3">
        {a.assessed_claims} of {a.factual_claims} factual claims checked against sources
        {opinions > 0 ? `; ${opinions} opinion or prediction${opinions > 1 ? "s" : ""} not checked as fact` : ""}. The image played no part in this verdict.
      </p>
    </AssessmentCard>
  );
}

function ImageCard({ r, record }: { r: CrossModalResult; record: AnalysisRecord }) {
  const a = r.image_authenticity;
  const inp = record.input?.image ?? {};
  return (
    <AssessmentCard title="Image authenticity" question="Does the image show signs of manipulation?" meta={AUTHENTICITY_META[a.verdict]}>
      <div className="grid grid-cols-2 gap-2">
        <figure>
          <div className="grid aspect-square place-items-center overflow-hidden rounded-lg border border-rule bg-surface-2">
            <img src={a.images.original} alt={`Uploaded image ${inp.filename ?? ""}`} className="size-full object-contain" />
          </div>
          <figcaption className="mt-1 text-xs text-ink-3">Original</figcaption>
        </figure>
        <figure>
          <div className="grid aspect-square place-items-center overflow-hidden rounded-lg border border-rule bg-surface-2">
            {a.images.gradcam_overlay ? (
              <img src={a.images.gradcam_overlay} alt="Grad-CAM overlay on the 224 by 224 model input" className="size-full object-contain" />
            ) : (
              <span className="px-3 text-center text-xs text-ink-3">Grad-CAM unavailable</span>
            )}
          </div>
          <figcaption className="mt-1 text-xs text-ink-3">Grad-CAM, warm areas raised the fake score</figcaption>
        </figure>
      </div>
      <div className="flex flex-wrap items-center gap-3">
        <span className="text-ink-2">Classifier prediction</span>
        <BinaryVerdict label={a.classifier_label} className="px-2.5 py-0.5 text-base" />
      </div>
      <ScoreScale value={a.fake_probability} threshold={a.threshold} lowLabel="real" highLabel="fake" valueLabel="fake probability" />
      <p className="text-ink-2">{a.explanation}</p>
    </AssessmentCard>
  );
}

function RelationshipCard({ r, elements }: { r: CrossModalResult; elements: Map<string, VisualElement> }) {
  const rel = r.relationship;
  const meta = relationshipMeta(r.relationship_verdict);
  const cited = useMemo(() => {
    const ids = new Set<string>();
    r.claim_image_comparisons.forEach((c) => c.visual_evidence_ids.forEach((i) => ids.add(i)));
    (rel.contradicting_elements ?? []).forEach((c) => ids.add(c.element_id));
    const list = [...ids].map((i) => elements.get(i)).filter(Boolean) as VisualElement[];
    return { list: list.length ? list : [...elements.values()].slice(0, 4), referenced: list.length > 0 };
  }, [r, rel, elements]);
  const contra = new Set((rel.contradicting_elements ?? []).map((c) => c.element_id));

  return (
    <AssessmentCard title="Article-image relationship" question="Does the image show what the article describes?" meta={meta}>
      {r.relationship_verdict ? (
        <>
          <p className="text-sm text-ink-3">{meta.meaning}</p>
          <p>{rel.explanation}</p>
        </>
      ) : (
        <div className="rounded-lg border border-rule bg-surface-2/60 p-4">
          <p className="font-medium">The comparison could not be completed.</p>
          {rel.reason && <p className="mt-1 text-ink-2">{rel.reason}</p>}
          <p className="mt-2 text-sm text-ink-2">{rel.explanation}</p>
        </div>
      )}
      {r.image_description && (
        <div>
          <h4 className="text-sm font-semibold">What the image shows</h4>
          <p className="mt-1 text-ink-2">{r.image_description.summary}</p>
        </div>
      )}
      {r.relationship_verdict && cited.list.length > 0 && (
        <div>
          <h4 className="text-sm font-semibold">{cited.referenced ? "Visual details used in the comparison" : "Main visual details"}</h4>
          <ul className="mt-1.5 space-y-1.5">
            {cited.list.map((e) => (
              <li key={e.element_id} className="flex gap-2">
                <ElementTag id={e.element_id} />
                <span className={cn("min-w-0", contra.has(e.element_id) ? "text-bad" : "text-ink-2")}>
                  {e.description}
                  {contra.has(e.element_id) && <span className="sr-only"> (conflicts with the article)</span>}
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </AssessmentCard>
  );
}

                                                                                        
function ComparisonTable({ r }: { r: CrossModalResult }) {
  const [onlyVisual, setOnlyVisual] = useState(false);
  const rows = r.claim_image_comparisons.filter((c) => !onlyVisual || c.visually_assessable);
  const counts = r.relationship.relation_counts ?? {};
  const cell = "block px-4 py-1.5 first:pt-4 last:pb-4 align-top md:table-cell md:py-3 md:first:pt-3 md:last:pb-3 max-md:before:mb-1 max-md:before:block max-md:before:text-xs max-md:before:font-medium max-md:before:text-ink-3 max-md:before:content-[attr(data-label)]";

  if (!r.relationship_verdict) {
    return (
      <section>
        <SectionTitle title="Claim-to-image comparison" />
        <div className="rounded-xl border border-dashed border-rule-strong p-8 text-center">
          <p className="text-lg font-medium">No comparison is available for this analysis</p>
          <p className="mx-auto mt-1 max-w-[60ch] text-ink-2">
            Visual understanding did not complete, so no claim was compared with the image. The article and image findings above are
            still valid on their own.
          </p>
        </div>
      </section>
    );
  }

  return (
    <section aria-labelledby="cmp-title">
      <div className="mb-4 flex flex-wrap items-end justify-between gap-3">
        <div>
          <h2 id="cmp-title" className="text-xl font-semibold tracking-[-0.01em]">Claim-to-image comparison</h2>
          <p className="mt-1 text-sm text-ink-2">
            {(Object.keys(RELATION_META) as (keyof typeof RELATION_META)[])
              .filter((k) => counts[k])
              .map((k) => `${counts[k]} ${RELATION_META[k].label.toLowerCase()}`)
              .join(", ")}
            . Not being shown in the image is never treated as a contradiction.
          </p>
        </div>
        <label className="flex cursor-pointer items-center gap-2 text-sm text-ink-2">
          <input type="checkbox" checked={onlyVisual} onChange={(e) => setOnlyVisual(e.target.checked)} className="size-4 accent-[var(--ink)]" />
          Only claims an image could show ({r.relationship.visually_assessable_claims ?? 0})
        </label>
      </div>
      <div className="overflow-hidden rounded-xl border border-rule bg-surface">
        <table className="w-full text-[15px]">
          <thead className="hidden border-b border-rule bg-surface-2 text-left text-sm text-ink-2 md:table-header-group">
            <tr>
              <th scope="col" className="w-[30%] px-4 py-2.5 font-medium">Article claim</th>
              <th scope="col" className="w-[28%] px-4 py-2.5 font-medium">Visual evidence</th>
              <th scope="col" className="w-[15%] px-4 py-2.5 font-medium">Comparison result</th>
              <th scope="col" className="px-4 py-2.5 font-medium">Explanation</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-rule">
            {rows.map((c) => (
              <ComparisonRow key={c.claim_id} c={c} cell={cell} />
            ))}
          </tbody>
        </table>
        {rows.length === 0 && <p className="p-6 text-center text-ink-2">No claim in this article describes something an image could show.</p>}
      </div>
    </section>
  );
}

function ComparisonRow({ c, cell }: { c: ClaimImageComparison; cell: string }) {
  const meta = RELATION_META[c.relation];
  const adjusted = c.model_relation !== c.relation;
  return (
    <tr className="block md:table-row">
      <td className={cell} data-label="Article claim">
        <span className="tabular mr-2 text-sm font-semibold text-ink-3">{c.claim_id}</span>
        <span className="font-medium">{c.claim_text}</span>
        <span className="mt-1.5 flex flex-wrap items-center gap-2 text-sm text-ink-3">
          {c.text_verdict ? <VerdictChip verdict={c.text_verdict} size="sm" /> : <span>Not verified</span>}
          {!c.visually_assessable && <span>not something an image could show</span>}
        </span>
      </td>
      <td className={cell} data-label="Visual evidence">
        {c.visual_elements.length > 0 && (
          <ul className="mb-1.5 space-y-1">
            {c.visual_elements.map((e) => (
              <li key={e.element_id} className="flex gap-2">
                <ElementTag id={e.element_id} />
                <span className="min-w-0">{e.description}</span>
              </li>
            ))}
          </ul>
        )}
        <p className="text-ink-2">{c.visual_evidence}</p>
        {c.unestablished_aspects.length > 0 && (
          <p className="mt-1.5 text-sm text-ink-2">
            <span className="font-medium text-ink">Cannot be confirmed from the image: </span>
            {c.unestablished_aspects.join("; ")}
          </p>
        )}
      </td>
      <td className={cell} data-label="Comparison result">
        <ToneVerdict meta={meta} />
        {adjusted && <p className="mt-1.5 text-xs text-ink-3">Adjusted from “{RELATION_META[c.model_relation].label}”</p>}
      </td>
      <td className={cell} data-label="Explanation">
        <p>{c.explanation}</p>
        {c.policy_notes.map((n, i) => (
          <p key={i} className="mt-1.5 text-sm text-ink-3">{n}</p>
        ))}
      </td>
    </tr>
  );
}

                                                                                          
function EvidenceList({ title, items, tone }: { title: string; items: CrossEvidence[]; tone: "good" | "bad" }) {
  if (!items.length) return null;
  return (
    <div>
      <h5 className={cn("text-sm font-semibold", tone === "good" ? "text-good" : "text-bad")}>{title}</h5>
      <ul className="mt-2 space-y-3">
        {items.map((e) => (
          <li key={e.evidence_id} className="rounded-lg border border-rule bg-surface-2/60 p-4">
            <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
              <span className="tabular text-sm font-semibold text-ink-2">[{e.source_id}]</span>
              <SourceLink url={e.url}>{e.source_title || e.url}</SourceLink>
              <span className="text-sm text-ink-2">{e.publisher}</span>
              <span className="text-sm text-ink-3">{e.publication_date ? `Published ${e.publication_date}` : "Publication date unavailable"}</span>
            </div>
            <blockquote className="read mt-2 border-l-2 border-rule-strong pl-4 text-[17px] italic">“{e.excerpt}”</blockquote>
          </li>
        ))}
      </ul>
    </div>
  );
}

function ClaimEvidence({ c }: { c: ArticleClaim }) {
  const cited = new Set([...c.supporting_evidence, ...c.contradicting_evidence].map((e) => e.source_id));
  const others = c.sources.filter((s) => !cited.has(s.source_id));
  return (
    <details className="group rounded-xl border border-rule bg-surface">
      <summary className="flex cursor-pointer list-none items-start gap-3 p-4 hover:bg-surface-2/50 [&::-webkit-details-marker]:hidden">
        <span className="tabular mt-0.5 text-sm font-semibold text-ink-3">{c.claim_id}</span>
        <span className="min-w-0 flex-1">
          <span className="block font-medium">{c.text}</span>
          <span className="mt-1.5 flex flex-wrap items-center gap-2 text-sm text-ink-2">
            {c.verdict ? <VerdictChip verdict={c.verdict} size="sm" /> : <Badge tone="warn">Not verified</Badge>}
            {c.confidence_score != null && <span>Confidence {c.confidence_score}/100</span>}
            <span className="text-ink-3">{c.sources.length} source{c.sources.length === 1 ? "" : "s"}</span>
          </span>
        </span>
        <ChevronDown className="mt-1 size-4 shrink-0 text-ink-3 transition-transform group-open:rotate-180" aria-hidden />
      </summary>
      <div className="space-y-4 border-t border-rule p-4 text-[15px]">
        {c.explanation && <p>{c.explanation}</p>}
        <EvidenceList title="Supporting evidence" items={c.supporting_evidence} tone="good" />
        <EvidenceList title="Contradicting evidence" items={c.contradicting_evidence} tone="bad" />
        {others.length > 0 && (
          <div>
            <h5 className="text-sm font-semibold">Other sources read for this claim</h5>
            <ul className="mt-1.5 space-y-1">
              {others.map((s) => (
                <li key={s.source_id} className="flex flex-wrap items-baseline gap-x-2">
                  <span className="tabular text-sm text-ink-3">[{s.source_id}]</span>
                  <SourceLink url={s.url}>{s.title || s.url}</SourceLink>
                  <span className="text-sm text-ink-3">{s.publisher}</span>
                </li>
              ))}
            </ul>
          </div>
        )}
        {!c.sources.length && <p className="text-ink-3">No sources were retrieved for this claim.</p>}
      </div>
    </details>
  );
}

function VisionRecord({ r }: { r: CrossModalResult }) {
  const d = r.image_description;
  if (!d) return null;
  const list = (xs: string[]) => (xs.length ? xs.join("; ") : "None noted");
  return (
    <Panel className="p-5 sm:p-6">
      <SectionTitle title="What the vision model saw" />
      <p className="max-w-[80ch] text-[15px] text-ink-2">
        Written before the model saw the article, so the description is not steered by it. Names are only kept when they are
        readable in the image itself.
      </p>
      <div className="mt-4 grid gap-6 lg:grid-cols-2">
        <DefinitionList
          rows={[
            ["Image type", words(d.image_type)],
            ["Scene", d.scene],
            ["Setting", d.setting],
            ["Main subjects", list(d.main_subjects)],
            ["Objects", list(d.objects)],
            ["Activities", list(d.activities)],
            ["People", d.people_description],
          ]}
        />
        <DefinitionList
          rows={[
            ["Visible text", d.visible_text.length ? d.visible_text.map((t) => `“${t.text}” (${t.context}, ${t.legibility})`).join("; ") : "None"],
            ["Identified from visible text", d.identified_entities.length ? d.identified_entities.map((e) => `${e.name}: ${e.basis}`).join("; ") : "None"],
            ["Dates or times shown", list(d.visible_dates_or_times)],
            ["Location clues", list(d.location_clues)],
            ["Cannot be established", list(d.cannot_establish)],
            ["Image quality", d.quality_notes],
          ]}
        />
      </div>
      <div className="mt-5 overflow-x-auto">
        <table className="w-full min-w-[560px] text-[15px]">
          <caption className="mb-2 text-left text-sm font-semibold">Visual elements ({r.extracted_visual_elements.length})</caption>
          <thead className="border-b border-rule text-left text-sm text-ink-2">
            <tr>
              <th scope="col" className="py-2 pr-3 font-medium">ID</th>
              <th scope="col" className="py-2 pr-3 font-medium">Element</th>
              <th scope="col" className="py-2 pr-3 font-medium">Type</th>
              <th scope="col" className="py-2 pr-3 font-medium">Where</th>
              <th scope="col" className="py-2 font-medium">Certainty</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-rule">
            {r.extracted_visual_elements.map((e) => (
              <tr key={e.element_id}>
                <td className="py-2 pr-3 align-top"><ElementTag id={e.element_id} /></td>
                <td className="py-2 pr-3 align-top">{e.description}</td>
                <td className="py-2 pr-3 align-top text-ink-2">{words(e.category)}</td>
                <td className="py-2 pr-3 align-top text-ink-2">{e.location_in_image}</td>
                <td className="py-2 align-top text-ink-2">{e.certainty}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Panel>
  );
}

function AnalysisDetails({ r }: { r: CrossModalResult }) {
  const a = r.image_authenticity;
  const rel = r.relationship;
  const vu = r.visual_understanding;
  const f = r.article_factuality;
  return (
    <div className="grid gap-6 lg:grid-cols-2">
      <Panel className="p-5 sm:p-6">
        <SectionTitle title="Image analysis details" />
        <DefinitionList
          rows={[
            ["Classifier", "ResNet50 + CBAM + SRM, unchanged threshold"],
            ["Classifier label", a.classifier_label],
            ["Fake probability", num(a.fake_probability, 6)],
            ["Threshold", a.threshold],
            ["Inconclusive band", `${a.inconclusive_band[0]} to ${a.inconclusive_band[1]}`],
            ["Vision model", vu.provider ? `${vu.provider} / ${vu.model}` : "Not configured"],
            ["Visual understanding", vu.status === "completed" ? "Completed" : `${vu.status}: ${vu.reason ?? ""}`],
            ...(rel.verdict
              ? ([
                  ["Article subject", rel.article_subject],
                  ["Image topic", `${TOPIC[rel.topic_relation ?? ""] ?? rel.topic_relation} (${rel.topic_relation_confidence} confidence). ${rel.topic_relation_explanation ?? ""}`],
                  ["Shows the reported event?", EVENT[rel.depicts_reported_event ?? ""] ?? rel.depicts_reported_event],
                  ["Decision rule", rel.decision_rule],
                  ["Model's suggestion", rel.model_suggested_verdict ? relationshipMeta(rel.model_suggested_verdict).label : "n/a"],
                ] as [string, React.ReactNode][])
              : []),
          ]}
        />
        {rel.alternative_interpretations && rel.alternative_interpretations.length > 0 && (
          <div className="mt-4">
            <h4 className="text-sm font-semibold">Other reasonable readings of the image</h4>
            <ul className="mt-1.5 list-disc space-y-1 pl-5 text-[15px] text-ink-2">
              {rel.alternative_interpretations.map((x, i) => <li key={i}>{x}</li>)}
            </ul>
          </div>
        )}
        {rel.contradicting_elements && rel.contradicting_elements.length > 0 && (
          <div className="mt-4">
            <h4 className="text-sm font-semibold">Visible details that conflict with the article</h4>
            <ul className="mt-1.5 space-y-1.5 text-[15px]">
              {rel.contradicting_elements.map((x) => (
                <li key={x.element_id} className="flex gap-2">
                  <ElementTag id={x.element_id} />
                  <span className="text-ink-2">{x.explanation}</span>
                </li>
              ))}
            </ul>
          </div>
        )}
        {rel.policy_notes && rel.policy_notes.length > 0 && (
          <div className="mt-4">
            <h4 className="text-sm font-semibold">Rule adjustments</h4>
            <ul className="mt-1.5 list-disc space-y-1 pl-5 text-sm text-ink-2">
              {rel.policy_notes.map((x, i) => <li key={i}>{x}</li>)}
            </ul>
          </div>
        )}
      </Panel>
      <Panel className="p-5 sm:p-6">
        <SectionTitle title="How the article verdict was reached" />
        <p className="text-[15px] text-ink-2">
          Each checked claim counts by the confidence of its verdict and by how many independent sources back it. Claims that could
          not be checked are left out rather than counted as false, and a verdict of True or False needs every factual claim checked.
          The result is not a probability.
        </p>
        {f.claim_contributions.length > 0 && (
          <div className="mt-4 overflow-x-auto">
            <table className="tabular w-full min-w-[420px] text-sm">
              <thead className="border-b border-rule text-left text-ink-2">
                <tr>
                  <th scope="col" className="py-2 pr-3 font-medium">Claim</th>
                  <th scope="col" className="py-2 pr-3 font-medium">Verdict</th>
                  <th scope="col" className="py-2 pr-3 font-medium">Confidence</th>
                  <th scope="col" className="py-2 pr-3 font-medium">Independent sources</th>
                  <th scope="col" className="py-2 font-medium">Weight</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-rule">
                {f.claim_contributions.map((c) => (
                  <tr key={c.claim_id}>
                    <td className="py-2 pr-3">{c.claim_id}</td>
                    <td className="py-2 pr-3"><VerdictChip verdict={c.verdict} size="sm" /></td>
                    <td className="py-2 pr-3">{c.confidence ?? "n/a"}</td>
                    <td className="py-2 pr-3">{c.independent_groups}</td>
                    <td className="py-2">{c.weight.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {f.unchecked_claims.length > 0 && <p className="mt-3 text-sm text-ink-2">Not checked: {f.unchecked_claims.join(", ")}.</p>}
        {f.notes?.map((n, i) => (
          <p key={i} className="mt-2 text-sm text-ink-2">{n}</p>
        ))}
      </Panel>
    </div>
  );
}

                                                                        
export function CrossModalResultView({ record }: { record: AnalysisRecord<CrossModalResult> }) {
  const r = record.result as CrossModalResult;
  const elements = useMemo(() => new Map(r.extracted_visual_elements.map((e) => [e.element_id, e])), [r]);
  const inp = record.input ?? {};
  const checked = r.article_claims.filter((c) => c.sources.length > 0);

  return (
    <div className="space-y-12">
      <Overall r={r} record={record} />

      <section aria-label="Separate assessments" className="grid gap-5 lg:grid-cols-3">
        <ArticleCard r={r} />
        <ImageCard r={r} record={record} />
        <RelationshipCard r={r} elements={elements} />
      </section>

      <ComparisonTable r={r} />

      <section aria-labelledby="support-title" className="space-y-6">
        <h2 id="support-title" className="border-b border-rule pb-3 text-2xl font-semibold tracking-[-0.015em]">Supporting information</h2>

        <div>
          <SectionTitle title="Sources and evidence">
            <span className="text-sm text-ink-2">{checked.length} of {r.article_claims.length} claims have sources</span>
          </SectionTitle>
          <div className="space-y-3">
            {r.article_claims.map((c) => (
              <ClaimEvidence key={c.claim_id} c={c} />
            ))}
          </div>
        </div>

        <VisionRecord r={r} />
        <AnalysisDetails r={r} />
        <Notes warnings={record.warnings} limitations={record.limitations} />

        <Panel className="p-5 sm:p-6">
          <SectionTitle title="Analysis record" />
          <AnalysisMetadata
            record={record}
            extra={[
              ["Article", `${(inp.article?.char_count ?? 0).toLocaleString()} characters, ${(inp.article?.word_count ?? 0).toLocaleString()} words`],
              ["Image", `${inp.image?.filename ?? "image"}, ${inp.image?.width}×${inp.image?.height} ${inp.image?.format ?? ""}, ${bytes(inp.image?.size_bytes)}`],
              ["Image SHA-256", <code className="text-[12px] break-all">{inp.image?.sha256}</code>],
            ]}
          />
        </Panel>
      </section>
    </div>
  );
}
