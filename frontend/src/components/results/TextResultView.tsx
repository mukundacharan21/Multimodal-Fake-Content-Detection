import { useMemo, useState } from "react";
import { Bar, BarChart, Cell, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { ChevronDown, ExternalLink, ShieldAlert } from "lucide-react";
import type { AnalysisRecord, ClaimAnalysis, EvidenceItem, TextResult, Verdict } from "@/types/api";
import { VERDICTS, VERDICT_BY_KEY, RELATIONSHIP_LABEL } from "@/lib/verdicts";
import { VerdictChip } from "@/components/VerdictBadge";
import { Panel, SectionTitle, DefinitionList } from "@/components/ui/panel";
import { Badge } from "@/components/ui/badge";
import { AnalysisMetadata, Notes, ReportDownloads } from "@/components/ResultMeta";
import { cn } from "@/lib/utils";

function isHttp(url: string) {
  return /^https?:\/\//i.test(url);
}

export function SourceLink({ url, children }: { url: string; children: React.ReactNode }) {
  if (!isHttp(url)) return <span>{children}</span>;
  return (
    <a href={url} target="_blank" rel="noopener noreferrer" className="inline-flex items-baseline gap-1 font-medium underline decoration-rule-strong underline-offset-4 hover:decoration-ink">
      {children}
      <ExternalLink className="size-3.5 shrink-0 translate-y-0.5" aria-hidden />
    </a>
  );
}

                                                                                
function Distribution({ counts, filter, onFilter }: { counts: Record<Verdict, number>; filter: Verdict | null; onFilter: (v: Verdict | null) => void }) {
  const data = VERDICTS.map((v) => ({ key: v.key, name: `${v.symbol} ${v.label}`, value: counts[v.key] ?? 0, color: v.color }));
  const max = Math.max(1, ...data.map((d) => d.value));
  return (
    <div>
      <div className="h-[300px]" role="img" aria-label="Number of claims for each verdict">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} layout="vertical" margin={{ top: 4, right: 36, bottom: 4, left: 8 }} barCategoryGap={6}>
            <XAxis type="number" hide domain={[0, max]} allowDecimals={false} />
            <YAxis type="category" dataKey="name" width={150} tickLine={false} axisLine={false} tick={{ fill: "var(--ink-2)", fontSize: 13 }} />
            <Tooltip
              cursor={{ fill: "var(--surface-2)" }}
              contentStyle={{ background: "var(--surface)", border: "1px solid var(--rule)", borderRadius: 8, color: "var(--ink)" }}
              formatter={(v) => [`${v} claim${v === 1 ? "" : "s"}`, "Claims"]}
            />
            <Bar dataKey="value" radius={[0, 4, 4, 0]} onClick={(d: any) => onFilter(filter === d.key ? null : d.key)} className="cursor-pointer">
              {data.map((d) => (
                <Cell key={d.key} fill={d.color} fillOpacity={filter && filter !== d.key ? 0.3 : 1} />
              ))}
              <LabelList dataKey="value" position="right" fill="var(--ink)" fontSize={13} />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
      <p className="mt-2 text-sm text-ink-3">
        Claims are judged one by one; no overall real or fake percentage is computed. Select a bar to show only those claims.
      </p>
    </div>
  );
}

                                                                            
function Evidence({ items, labels, empty }: { items: EvidenceItem[]; labels: Record<string, string>; empty: string }) {
  if (!items.length) return <p className="text-[15px] text-ink-3">{empty}</p>;
  return (
    <ul className="space-y-3">
      {items.map((e) => (
        <li key={e.evidence_id} className="rounded-lg border border-rule bg-surface-2/60 p-4">
          <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
            <span className="tabular text-sm font-semibold text-ink-2">[{e.source_id}]</span>
            <SourceLink url={e.url}>{e.source_title || e.domain}</SourceLink>
            <span className="text-sm text-ink-2">{e.publisher}</span>
          </div>
          <div className="mt-1.5 flex flex-wrap gap-1.5">
            <Badge tone={e.evidence_relationship === "supports" ? "good" : e.evidence_relationship === "contradicts" ? "bad" : "neutral"}>
              {RELATIONSHIP_LABEL[e.evidence_relationship] ?? e.evidence_relationship}
            </Badge>
            <Badge>{labels[e.effective_category] ?? e.effective_category}</Badge>
            <Badge>{e.publication_date ? `Published ${e.publication_date}` : "Publication date unavailable"}</Badge>
            <Badge>{e.directness} evidence</Badge>
            <Badge>Independence group {e.independence_group}</Badge>
            {e.content_status !== "full_text" && <Badge tone="warn">Only the search snippet was inspected</Badge>}
            {e.injection_suspected && (
              <Badge tone="bad">
                <ShieldAlert className="size-3.5" /> Instruction-like text detected and ignored
              </Badge>
            )}
          </div>
          <blockquote className="read mt-3 border-l-2 border-rule-strong pl-4 text-[17px] italic">“{e.excerpt}”</blockquote>
          <p className="mt-1 text-xs text-ink-3">Quoted from the retrieved page; the quotation was checked word for word.</p>
          <p className="mt-3 text-[15px]">
            <span className="text-ink-3">AI explanation: </span>
            {e.relevance_explanation}
          </p>
          {(e.confirms || e.contradicts || e.missing_context || e.discrepancies.length > 0) && (
            <ul className="mt-2 list-disc space-y-1 pl-5 text-[15px] text-ink-2">
              {e.confirms && <li>Confirms: {e.confirms}</li>}
              {e.contradicts && <li>Contradicts: {e.contradicts}</li>}
              {e.missing_context && <li>Missing context: {e.missing_context}</li>}
              {e.discrepancies.map((d, i) => (
                <li key={i}>Discrepancy: {d}</li>
              ))}
            </ul>
          )}
        </li>
      ))}
    </ul>
  );
}

                                                                         
function ClaimCard({ a, labels, defaultOpen }: { a: ClaimAnalysis; labels: Record<string, string>; defaultOpen: boolean }) {
  const [open, setOpen] = useState(defaultOpen);
  const v = a.verification;
  const byId = new Map(a.evidence.map((e) => [e.evidence_id, e]));
  const pick = (ids: string[]) => ids.map((i) => byId.get(i)).filter(Boolean) as EvidenceItem[];
  const sup = v ? pick(v.supporting_evidence_ids) : [];
  const con = v ? pick(v.contradicting_evidence_ids) : [];
  const cited = new Set(v ? [...v.supporting_evidence_ids, ...v.contradicting_evidence_ids, ...v.context_evidence_ids] : []);
  const ctx = [...(v ? pick(v.context_evidence_ids) : []), ...a.evidence.filter((e) => !cited.has(e.evidence_id))];
  const color = v ? VERDICT_BY_KEY[v.verdict]?.color : "var(--rule-strong)";

  return (
    <article className="overflow-hidden rounded-xl border border-rule bg-surface" style={{ borderLeft: `5px solid ${color}` }}>
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        className="flex w-full cursor-pointer items-start gap-4 p-5 text-left hover:bg-surface-2/50"
      >
        <span className="tabular mt-0.5 text-sm font-semibold text-ink-3">{a.claim.claim_id}</span>
        <span className="min-w-0 flex-1">
          <span className="block text-[17px] font-medium leading-snug">{a.claim.normalized_claim}</span>
          <span className="mt-2 flex flex-wrap items-center gap-2">
            {v ? <VerdictChip verdict={v.verdict} size="sm" /> : <Badge tone="warn">Not verified</Badge>}
            {v?.confidence_score != null && (
              <span className="text-sm text-ink-2">
                Confidence {v.confidence_score}/100, {v.confidence_level?.toLowerCase()}
              </span>
            )}
            <span className="text-sm text-ink-3">
              {a.claim.claim_type} claim, {a.claim.category.replaceAll("_", " ")}
            </span>
          </span>
        </span>
        <ChevronDown className={cn("mt-1 size-5 shrink-0 text-ink-3 transition-transform", open && "rotate-180")} aria-hidden />
      </button>

      {open && (
        <div className="space-y-6 border-t border-rule p-5">
          <div className="grid gap-4 lg:grid-cols-2">
            <div>
              <h4 className="text-sm font-semibold text-ink-2">Original statement</h4>
              <p className="read mt-1 text-[17px]">“{a.claim.original_text}”</p>
            </div>
            <div>
              <h4 className="text-sm font-semibold text-ink-2">Context in the article</h4>
              <p className="read mt-1 text-[17px] text-ink-2">{a.claim.context}</p>
            </div>
          </div>

          {!v && (
            <p className="rounded-lg border border-warn/40 bg-warn/6 p-3 text-[15px]">
              Verification did not complete: {a.error ?? "a processing stage failed"}. No verdict is shown because none was produced.
            </p>
          )}

          {v && (
            <>
              <div className="grid gap-4 lg:grid-cols-[1fr_1fr]">
                <div>
                  <h4 className="text-sm font-semibold text-ink-2">Short explanation</h4>
                  <p className="mt-1 text-[15px]">{v.short_explanation}</p>
                </div>
                <div>
                  <h4 className="text-sm font-semibold text-ink-2">Confidence in this assessment</h4>
                  <div className="mt-1 flex items-center gap-3">
                    <div className="h-2 w-40 overflow-hidden rounded-full bg-surface-2 ring-1 ring-rule" aria-hidden>
                      <div className="h-full bg-ink" style={{ width: `${v.confidence_score ?? 0}%` }} />
                    </div>
                    <span className="tabular text-sm">{v.confidence_score ?? "n/a"}/100</span>
                  </div>
                  <p className="mt-1 text-[15px] text-ink-2">{v.confidence_explanation}</p>
                </div>
              </div>

              <section>
                <h4 className="mb-2 font-semibold">Supporting evidence</h4>
                <Evidence items={sup} labels={labels} empty="None of the retrieved sources supported this claim." />
              </section>
              <section>
                <h4 className="mb-2 font-semibold">Contradicting evidence</h4>
                <Evidence items={con} labels={labels} empty="None of the retrieved sources contradicted this claim." />
              </section>
              {ctx.length > 0 && (
                <section>
                  <h4 className="mb-2 font-semibold">Context and other retrieved evidence</h4>
                  <Evidence items={ctx} labels={labels} empty="" />
                </section>
              )}

              {v.missing_information.length > 0 && (
                <section>
                  <h4 className="mb-1 font-semibold">Missing information</h4>
                  <ul className="list-disc space-y-1 pl-5 text-[15px] text-ink-2">
                    {v.missing_information.map((m, i) => (
                      <li key={i}>{m}</li>
                    ))}
                  </ul>
                </section>
              )}
              {v.timeline_notes && (
                <p className="text-[15px]">
                  <span className="font-semibold">Timeline: </span>
                  {v.timeline_notes}
                </p>
              )}
              <section className="grid gap-4 lg:grid-cols-2">
                <div>
                  <h4 className="font-semibold">Final reasoning</h4>
                  <p className="mt-1 text-[15px]">{v.final_reasoning}</p>
                </div>
                <div>
                  <h4 className="font-semibold">Why not another verdict</h4>
                  <p className="mt-1 text-[15px] text-ink-2">{v.why_not_other_verdicts}</p>
                </div>
              </section>
              <p className="text-sm text-ink-3">
                Independent evidence groups: {v.independent_source_count}. Repeats of one press release count once.
                {v.generated_by === "system" && " This verdict was set by the system's integrity rules, not by the model."}
              </p>
              {v.policy_notes.map((n, i) => (
                <p key={i} className="rounded-lg bg-surface-2 p-3 text-sm text-ink-2">
                  Integrity safeguard: {n}
                </p>
              ))}
            </>
          )}

          {(a.queries.length > 0 || a.limitations.length > 0) && (
            <details className="rounded-lg border border-rule p-4 text-[15px]">
              <summary className="cursor-pointer font-medium">Research notes for {a.claim.claim_id}</summary>
              {a.queries.length > 0 && (
                <>
                  <p className="mt-3 text-sm font-semibold text-ink-2">Search queries used</p>
                  <ul className="mt-1 space-y-1">
                    {a.queries.map((q, i) => (
                      <li key={i}>
                        <code className="rounded bg-surface-2 px-1.5 py-0.5 text-[13px]">{q.query}</code>{" "}
                        <span className="text-sm text-ink-3">({q.purpose})</span>
                      </li>
                    ))}
                  </ul>
                </>
              )}
              {a.limitations.length > 0 && (
                <ul className="mt-3 list-disc space-y-1 pl-5 text-ink-2">
                  {a.limitations.map((l, i) => (
                    <li key={i}>{l}</li>
                  ))}
                </ul>
              )}
            </details>
          )}
        </div>
      )}
    </article>
  );
}

                                                                        
export function TextResultView({ record }: { record: AnalysisRecord<TextResult> }) {
  const r = record.result as TextResult;
  const [filter, setFilter] = useState<Verdict | null>(null);
  const claims = useMemo(
    () => r.claim_analyses.filter((a) => !filter || a.verification?.verdict === filter),
    [r.claim_analyses, filter],
  );
  const used = new Set(r.claim_analyses.flatMap((a) => a.source_ids));
  const refs = r.sources.filter((s) => used.has(s.source_id));
  const m = r.metadata ?? {};

  if (r.status === "failed") {
    return (
      <div className="space-y-6">
        <Panel className="p-6">
          <h2 className="text-xl font-semibold">The analysis could not be completed</h2>
          <p className="mt-2 text-ink-2">Stage: {r.failed_stage ?? "unknown"}</p>
          <ul className="mt-3 list-disc pl-5 text-[15px]">
            {r.errors.map((e, i) => (
              <li key={i}>{e}</li>
            ))}
          </ul>
          <p className="mt-3 text-[15px] text-ink-2">No verdicts were invented. Fix the problem above and submit the article again.</p>
        </Panel>
        <Notes warnings={record.warnings} limitations={record.limitations} />
      </div>
    );
  }

  return (
    <div className="space-y-10">
      {                           }
      <section className="grid gap-8 lg:grid-cols-[minmax(0,1.5fr)_minmax(0,1fr)]">
        <div>
          <p className="text-sm font-medium text-ink-2">Overall assessment</p>
          <h2 className="mt-1 text-[1.9rem] font-semibold leading-tight tracking-[-0.015em]">{r.overall?.headline ?? "Claim-level findings"}</h2>
          {r.overall && <p className="read mt-4 max-w-[68ch] text-[18px]">{r.overall.summary}</p>}
          {r.overall && r.overall.key_findings.length > 0 && (
            <ul className="mt-4 list-disc space-y-1.5 pl-5 text-[15px]">
              {r.overall.key_findings.map((k, i) => (
                <li key={i}>{k}</li>
              ))}
            </ul>
          )}
          {r.overall?.reader_guidance && (
            <p className="mt-4 rounded-lg border-l-4 border-ink bg-surface px-4 py-3 text-[15px]">
              <span className="font-semibold">Reader guidance: </span>
              {r.overall.reader_guidance}
            </p>
          )}
          <p className="mt-3 text-sm text-ink-3">
            {r.overall?.generated_by === "llm"
              ? "Written by the language model strictly from the claim results below."
              : "A system-generated description of the claim results below."}{" "}
            Article summary: {r.article_summary}
          </p>
          <div className="mt-5">
            <ReportDownloads record={record} />
          </div>
        </div>
        <Panel className="p-5">
          <SectionTitle title="Verdict distribution" className="mb-2" />
          <p className="tabular mb-3 text-sm text-ink-2">
            {r.claims_total} claims extracted, {r.factual_claims} factual
          </p>
          <Distribution counts={r.verdict_counts} filter={filter} onFilter={setFilter} />
        </Panel>
      </section>

      {               }
      <section>
        <SectionTitle title="Claim-by-claim report">
          {filter && (
            <button type="button" className="cursor-pointer text-sm underline underline-offset-4" onClick={() => setFilter(null)}>
              Showing {VERDICT_BY_KEY[filter].label.toLowerCase()} only. Show all claims
            </button>
          )}
        </SectionTitle>
        <p className="mb-4 max-w-[75ch] text-sm text-ink-3">{r.confidence_note}</p>
        <div className="space-y-3">
          {claims.map((a, i) => (
            <ClaimCard key={a.claim.claim_id} a={a} labels={r.source_category_labels} defaultOpen={i === 0 && !filter} />
          ))}
        </div>
      </section>

      {                }
      <section>
        <SectionTitle title="Sources retrieved during this analysis" />
        {refs.length === 0 ? (
          <p className="text-ink-3">No sources were retrieved.</p>
        ) : (
          <Panel>
            <ol className="divide-y divide-rule">
              {refs.map((s) => (
                <li key={s.source_id} className="grid gap-1 p-4 sm:grid-cols-[56px_1fr]">
                  <span className="tabular text-sm font-semibold text-ink-3">[{s.source_id}]</span>
                  <div className="min-w-0">
                    <SourceLink url={s.url}>{s.title || s.domain}</SourceLink>
                    <p className="mt-1 text-sm text-ink-2">
                      {s.publisher}. {r.source_category_labels[s.source_category] ?? s.source_category}.{" "}
                      {s.publication_date ? `Published ${s.publication_date}.` : "Publication date unavailable."} Retrieved {s.retrieval_date}.
                      {s.content_status !== "full_text" && " Snippet only; the full page was not inspected."}
                    </p>
                    <p className="mt-1 text-xs text-ink-3">Used for {s.found_for_claims.join(", ")}</p>
                  </div>
                </li>
              ))}
            </ol>
          </Panel>
        )}
      </section>

      <Notes warnings={record.warnings} limitations={[...new Set([...record.limitations])]} />

      {                 }
      <section className="grid gap-6 lg:grid-cols-2">
        <Panel className="p-5">
          <SectionTitle title="Research metadata" />
          <DefinitionList
            rows={[
              ["Search provider", m.search_provider],
              ["Language model", `${m.llm_provider} / ${m.llm_model}`],
              ["Claims analysed", m.claims_analyzed],
              ["Searches performed", m.searches_performed],
              ["Page extraction calls", m.extract_calls],
              ["LLM calls", m.llm_calls],
              ["Unique sources inspected", m.unique_sources_retrieved],
              ["Usable evidence items", m.usable_evidence_items],
              ["Excerpts rejected (not found in source)", m.rejected_excerpts],
              ["Search / extraction failures", `${m.search_failures} / ${m.extraction_failures}`],
            ]}
          />
        </Panel>
        <Panel className="p-5">
          <SectionTitle title="Analysis record" />
          <AnalysisMetadata record={record} extra={[["Article length", `${record.input.char_count} characters, ${record.input.word_count} words`]]} />
        </Panel>
      </section>

      <details className="rounded-xl border border-rule bg-surface p-5">
        <summary className="cursor-pointer font-medium">Article text as analysed</summary>
        <p className="read mt-4 max-w-[72ch] whitespace-pre-wrap text-[17px]">{r.article_text}</p>
      </details>
    </div>
  );
}
