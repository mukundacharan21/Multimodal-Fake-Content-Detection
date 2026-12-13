import type { HTMLAttributes, ReactNode } from "react";
import { cn } from "@/lib/utils";

                                                                                                
export function Panel({ className, ...p }: HTMLAttributes<HTMLDivElement>) {
  return <div className={cn("rounded-xl border border-rule bg-surface", className)} {...p} />;
}

export function SectionTitle({ title, children, className }: { title: string; children?: ReactNode; className?: string }) {
  return (
    <div className={cn("mb-4 flex flex-wrap items-end justify-between gap-3", className)}>
      <h2 className="text-xl font-semibold tracking-[-0.01em]">{title}</h2>
      {children}
    </div>
  );
}

export function DefinitionList({ rows, className }: { rows: [ReactNode, ReactNode][]; className?: string }) {
  return (
    <dl className={cn("divide-y divide-rule text-[15px]", className)}>
      {rows.map(([k, v], i) => (
        <div key={i} className="grid grid-cols-[minmax(120px,min(38%,280px))_1fr] gap-4 py-2.5">
          <dt className="text-ink-2">{k}</dt>
          <dd className="min-w-0 break-words">{v}</dd>
        </div>
      ))}
    </dl>
  );
}
