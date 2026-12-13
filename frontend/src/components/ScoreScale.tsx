import { cn } from "@/lib/utils";

   
                                                                                           
                                                                                           
                                                             
   
export function ScoreScale({
  value,
  threshold,
  lowLabel,
  highLabel,
  valueLabel,
  className,
}: {
  value: number;
  threshold: number;
  lowLabel: string;
  highLabel: string;
  valueLabel: string;
  className?: string;
}) {
  const v = Math.min(1, Math.max(0, value));
  const t = Math.min(1, Math.max(0, threshold));
  const above = value >= threshold;
  return (
    <figure className={cn("w-full", className)} aria-label={`${valueLabel} ${value.toFixed(3)}, threshold ${threshold.toFixed(3)}`}>
      <div className="relative h-[72px]">
        {                                                            }
        <div className="absolute bottom-3 h-3 rounded-sm bg-bad/14" style={{ left: `${t * 100}%`, right: 0 }} />
        <div className="absolute bottom-3 h-3 rounded-sm bg-good/14" style={{ left: 0, width: `${t * 100}%` }} />
        <div className="ruler-ticks absolute inset-x-0 bottom-0 h-3" aria-hidden />
        {               }
        <div className="absolute bottom-0 top-6 w-0 border-l-2 border-dashed border-[var(--threshold)]" style={{ left: `${t * 100}%` }} />
        <div
          className="tabular absolute top-0 -translate-x-1/2 whitespace-nowrap text-xs text-ink-2"
          style={{ left: `${Math.min(92, Math.max(8, t * 100))}%` }}
        >
          threshold {threshold.toFixed(3)}
        </div>
        {                    }
        <div className="absolute bottom-1 -translate-x-1/2" style={{ left: `${v * 100}%` }}>
          <div className={cn("size-5 rotate-45 rounded-[3px] border-2 border-surface shadow", above ? "bg-bad" : "bg-good")} />
        </div>
      </div>
      <figcaption className="mt-2 flex justify-between text-xs text-ink-3">
        <span>0 ({lowLabel})</span>
        <span className="tabular font-medium text-ink">
          {valueLabel} {value.toFixed(3)}
        </span>
        <span>({highLabel}) 1</span>
      </figcaption>
    </figure>
  );
}
