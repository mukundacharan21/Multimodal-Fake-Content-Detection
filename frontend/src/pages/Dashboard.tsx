import { useState } from "react";
import { Link } from "react-router-dom";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { FileText, Film, Image as ImageIcon, Layers } from "lucide-react";
import { PageHeader, Page } from "@/layouts/AppShell";
import { Button } from "@/components/ui/button";
import { Panel, SectionTitle } from "@/components/ui/panel";
import { Skeleton } from "@/components/ui/skeleton";
import { EngineStateLabel } from "@/components/EngineState";
import { ErrorNotice } from "@/components/ErrorNotice";
import { HistoryRows } from "@/components/HistoryRows";
import { useModelsStatus, useStats } from "@/hooks/queries";
import { VERDICTS } from "@/lib/verdicts";
import type { Modality } from "@/types/api";

const MODS: { m: Modality; icon: typeof FileText; title: string; body: string; to: string; cta: string }[] = [
  { m: "text", icon: FileText, title: "Text analysis", body: "Verify news articles and identify misleading or unsupported claims.", to: "/text", cta: "Verify an article" },
  { m: "image", icon: ImageIcon, title: "Image analysis", body: "Detect potentially manipulated or AI-generated images.", to: "/image", cta: "Check an image" },
  { m: "video", icon: Film, title: "Video analysis", body: "Identify manipulated videos through spatial and temporal analysis.", to: "/video", cta: "Check a video" },
];

function ActivityChart({ daily }: { daily: { date: string; text: number; image: number; video: number }[] }) {
  const [table, setTable] = useState(false);
  const data = daily.map((d) => ({ ...d, day: new Date(d.date + "T00:00:00").toLocaleDateString(undefined, { month: "short", day: "numeric" }) }));
  return (
    <Panel className="p-5">
      <SectionTitle title="Analyses in the last 14 days" className="mb-3">
        <button type="button" onClick={() => setTable((t) => !t)} className="cursor-pointer text-sm underline underline-offset-4">
          {table ? "Show chart" : "Show as table"}
        </button>
      </SectionTitle>
      {table ? (
        <div className="max-h-64 overflow-auto">
          <table className="tabular w-full text-sm">
            <thead className="text-left text-ink-2">
              <tr>
                <th className="py-1.5 font-medium">Date</th>
                <th className="font-medium">Text</th>
                <th className="font-medium">Image</th>
                <th className="font-medium">Video</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-rule">
              {data.map((d) => (
                <tr key={d.date}>
                  <td className="py-1.5">{d.day}</td>
                  <td>{d.text}</td>
                  <td>{d.image}</td>
                  <td>{d.video}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <div className="h-64" role="img" aria-label="Stacked bar chart of daily analyses by type">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={data} margin={{ top: 4, right: 4, bottom: 0, left: -20 }} barCategoryGap="22%">
              <CartesianGrid stroke="var(--rule)" vertical={false} />
              <XAxis dataKey="day" tick={{ fill: "var(--ink-3)", fontSize: 12 }} tickLine={false} axisLine={{ stroke: "var(--rule)" }} interval="preserveStartEnd" />
              <YAxis allowDecimals={false} tick={{ fill: "var(--ink-3)", fontSize: 12 }} tickLine={false} axisLine={false} />
              <Tooltip cursor={{ fill: "var(--surface-2)" }} contentStyle={{ background: "var(--surface)", border: "1px solid var(--rule)", borderRadius: 8, color: "var(--ink)", fontSize: 13 }} />
              <Bar dataKey="text" name="Text" stackId="a" fill="var(--mod-text)" stroke="var(--surface)" strokeWidth={1} />
              <Bar dataKey="image" name="Image" stackId="a" fill="var(--mod-image)" stroke="var(--surface)" strokeWidth={1} />
              <Bar dataKey="video" name="Video" stackId="a" fill="var(--mod-video)" stroke="var(--surface)" strokeWidth={1} radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}
      <ul className="mt-3 flex flex-wrap gap-4 text-sm text-ink-2" aria-label="Legend">
        {[
          ["Text", "var(--mod-text)"],
          ["Image", "var(--mod-image)"],
          ["Video", "var(--mod-video)"],
        ].map(([n, c]) => (
          <li key={n} className="flex items-center gap-1.5">
            <span className="size-3 rounded-[3px]" style={{ background: c }} aria-hidden />
            {n}
          </li>
        ))}
      </ul>
    </Panel>
  );
}

function FindingBar({ label, value, total, tone }: { label: string; value: number; total: number; tone: string }) {
  return (
    <div className="grid grid-cols-[minmax(120px,40%)_1fr_40px] items-center gap-3 text-sm">
      <span className="text-ink-2">{label}</span>
      <span className="h-2 overflow-hidden rounded-full bg-surface-2 ring-1 ring-rule">
        <span className="block h-full rounded-full" style={{ width: `${total ? (value / total) * 100 : 0}%`, background: tone }} />
      </span>
      <span className="tabular text-right">{value}</span>
    </div>
  );
}

export default function Dashboard() {
  const { data: status } = useModelsStatus();
  const stats = useStats();
  const s = stats.data;

  const imgV = s?.verdicts.image ?? {};
  const vidV = s?.verdicts.video ?? {};
  const txtV = s?.verdicts.text ?? {};
  const imgTotal = (imgV.REAL ?? 0) + (imgV.FAKE ?? 0);
  const vidTotal = (vidV.REAL ?? 0) + (vidV.MANIPULATED ?? 0);
  const claimTotal = Object.values(txtV).reduce((a, b) => a + b, 0);

  return (
    <>
      <PageHeader title="Dashboard" intro="Start a new analysis or pick up a previous one. All figures on this page come from stored analyses.">
        <Button asChild variant="secondary">
          <Link to="/combined">
            <Layers /> Analyse several items
          </Link>
        </Button>
      </PageHeader>
      <Page className="space-y-10">
        <section className="grid overflow-hidden rounded-xl border border-rule bg-surface md:grid-cols-3">
          {MODS.map((x, i) => (
            <div key={x.m} className={`flex flex-col p-6 ${i > 0 ? "border-t border-rule md:border-l md:border-t-0" : ""}`}>
              <div className="flex items-center justify-between gap-3">
                <x.icon className="size-6 text-ink-2" aria-hidden />
                <EngineStateLabel status={status?.[x.m as "text" | "image" | "video"]} />
              </div>
              <h2 className="mt-4 text-[1.6rem] font-semibold tracking-[-0.015em]">{x.title}</h2>
              <p className="mt-1 flex-1 text-[15px] text-ink-2">{x.body}</p>
              <div className="mt-6 flex items-end justify-between">
                <Button asChild>
                  <Link to={x.to}>{x.cta}</Link>
                </Button>
                <span className="text-right">
                  <span className="tabular block text-2xl font-semibold">{s ? s.by_modality[x.m] : "–"}</span>
                  <span className="text-xs text-ink-3">analyses</span>
                </span>
              </div>
            </div>
          ))}
        </section>

        {stats.error && <ErrorNotice error={stats.error} title="Statistics could not be loaded" />}

        <section className="grid gap-6 lg:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]">
          {s ? <ActivityChart daily={s.daily} /> : <Skeleton className="h-80" />}
          <Panel className="p-5">
            <SectionTitle title="Findings so far" className="mb-3">
              <span className="tabular text-sm text-ink-2">{s?.total ?? 0} analyses in total</span>
            </SectionTitle>
            <div className="space-y-5">
              <div>
                <h3 className="mb-2 text-sm font-semibold">Images</h3>
                <div className="space-y-1.5">
                  <FindingBar label="Real" value={imgV.REAL ?? 0} total={imgTotal} tone="var(--good)" />
                  <FindingBar label="Fake" value={imgV.FAKE ?? 0} total={imgTotal} tone="var(--bad)" />
                </div>
              </div>
              <div>
                <h3 className="mb-2 text-sm font-semibold">Videos</h3>
                <div className="space-y-1.5">
                  <FindingBar label="Real" value={vidV.REAL ?? 0} total={vidTotal} tone="var(--good)" />
                  <FindingBar label="Manipulated" value={vidV.MANIPULATED ?? 0} total={vidTotal} tone="var(--bad)" />
                </div>
              </div>
              <div>
                <h3 className="mb-2 text-sm font-semibold">Article claims</h3>
                {claimTotal === 0 ? (
                  <p className="text-sm text-ink-3">No verified articles yet.</p>
                ) : (
                  <div className="space-y-1.5">
                    {VERDICTS.filter((v) => txtV[v.key]).map((v) => (
                      <FindingBar key={v.key} label={v.label} value={txtV[v.key]} total={claimTotal} tone={v.color} />
                    ))}
                  </div>
                )}
              </div>
            </div>
          </Panel>
        </section>

        <section>
          <SectionTitle title="Recent analyses">
            <Link to="/history" className="text-sm underline underline-offset-4">
              Open full history
            </Link>
          </SectionTitle>
          {s ? (
            s.recent.length ? (
              <HistoryRows items={s.recent} />
            ) : (
              <Panel className="p-8 text-center">
                <p className="text-lg font-medium">No analyses yet</p>
                <p className="mt-1 text-ink-2">Verify an article or check an image or video, and it will appear here.</p>
              </Panel>
            )
          ) : (
            <Skeleton className="h-48" />
          )}
        </section>
      </Page>
    </>
  );
}
