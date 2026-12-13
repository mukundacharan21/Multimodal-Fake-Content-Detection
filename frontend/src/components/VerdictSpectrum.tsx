import { useState } from "react";
import { VERDICTS } from "@/lib/verdicts";

   
                                                                                                
                                                                     
   
export function VerdictSpectrum() {
  const [active, setActive] = useState(7);                                            
  const v = VERDICTS[active];
  return (
    <div>
      <div className="grid grid-cols-9 items-end gap-1.5 sm:gap-2" role="list" aria-label="The nine claim verdicts">
        {VERDICTS.map((x, i) => (
          <button
            key={x.key}
            role="listitem"
            type="button"
            aria-label={`${x.label}: ${x.meaning}`}
            onMouseEnter={() => setActive(i)}
            onFocus={() => setActive(i)}
            onClick={() => setActive(i)}
            className="group flex cursor-pointer flex-col items-stretch gap-2 focus-visible:outline-none"
          >
            <span
              className="spectrum-bar block rounded-t-md transition-[height,opacity] group-focus-visible:outline-2 group-focus-visible:outline-offset-2 group-focus-visible:outline-ink"
              style={{
                backgroundColor: x.color,
                height: i === active ? 112 : 64 + ((i * 7) % 3) * 10,
                opacity: i === active ? 1 : 0.72,
                animationDelay: `${i * 45}ms`,
              }}
            />
            <span className={i === active ? "text-center text-sm font-semibold text-ink" : "text-center text-sm text-ink-3"} aria-hidden>
              {x.symbol}
            </span>
          </button>
        ))}
      </div>
      <p className="mt-4 min-h-12 text-[15px]" aria-live="polite">
        <span className="font-semibold">{v.label}.</span> <span className="text-ink-2">{v.meaning}</span>
      </p>
    </div>
  );
}
