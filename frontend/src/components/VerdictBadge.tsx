import { VERDICT_BY_KEY, type VerdictMeta } from "@/lib/verdicts";
import type { Verdict } from "@/types/api";
import { cn } from "@/lib/utils";

export function VerdictChip({ verdict, className, size = "md" }: { verdict: Verdict; className?: string; size?: "sm" | "md" }) {
  const v = VERDICT_BY_KEY[verdict];
  if (!v) return <span className="text-sm">{verdict}</span>;
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 rounded-full font-semibold text-white whitespace-nowrap",
        size === "sm" ? "px-2 py-0.5 text-xs" : "px-3 py-1 text-sm",
        className,
      )}
      style={{ backgroundColor: v.color }}
    >
      <span aria-hidden>{v.symbol}</span>
      {v.label}
    </span>
  );
}

export function BinaryVerdict({ label, className }: { label: string; className?: string }) {
  const bad = label === "FAKE" || label === "MANIPULATED";
  return (
    <span
      className={cn(
        "inline-flex items-center gap-2 rounded-lg px-3.5 py-1.5 text-lg font-bold tracking-[0.02em]",
        bad ? "bg-bad text-white" : "bg-good text-white",
        className,
      )}
    >
      <span aria-hidden>{bad ? "✘" : "✔"}</span>
      {label === "MANIPULATED" ? "Manipulated" : label === "FAKE" ? "Fake" : "Real"}
    </span>
  );
}

const TONE_SOFT: Record<VerdictMeta["tone"], string> = {
  good: "bg-good/12 text-good ring-good/35",
  bad: "bg-bad/12 text-bad ring-bad/35",
  warn: "bg-warn/12 text-warn ring-warn/35",
  info: "bg-info/12 text-info ring-info/35",
  neutral: "bg-surface-2 text-ink-2 ring-rule",
};
const TONE_SOLID: Record<VerdictMeta["tone"], string> = {
  good: "bg-good text-white ring-good",
  bad: "bg-bad text-white ring-bad",
  warn: "bg-warn text-white ring-warn",
  info: "bg-info text-white ring-info",
  neutral: "bg-ink-3 text-white ring-ink-3",
};

                                                                                                             
export function ToneVerdict({ meta, variant = "soft", className }: { meta: VerdictMeta; variant?: "soft" | "solid"; className?: string }) {
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 whitespace-nowrap rounded-full font-semibold ring-1",
        variant === "solid" ? "px-3.5 py-1 text-base" : "px-2.5 py-0.5 text-sm",
        (variant === "solid" ? TONE_SOLID : TONE_SOFT)[meta.tone],
        className,
      )}
    >
      <span aria-hidden>{meta.symbol}</span>
      {meta.label}
    </span>
  );
}
