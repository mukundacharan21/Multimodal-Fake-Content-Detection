import { XCircle } from "lucide-react";
import { ApiError } from "@/services/api";

export function ErrorNotice({ error, title = "The request failed" }: { error: unknown; title?: string }) {
  const e = error as ApiError | Error | undefined;
  if (!e) return null;
  const code = e instanceof ApiError ? e.code : undefined;
  return (
    <div role="alert" className="flex items-start gap-3 rounded-xl border border-bad/40 bg-bad/6 p-4">
      <XCircle className="mt-0.5 size-5 shrink-0 text-bad" aria-hidden />
      <div className="min-w-0">
        <p className="font-semibold">{title}</p>
        <p className="mt-1 text-[15px] text-ink-2">{e.message}</p>
        {code && <p className="mt-1 text-xs text-ink-3">Error code {code}</p>}
      </div>
    </div>
  );
}
