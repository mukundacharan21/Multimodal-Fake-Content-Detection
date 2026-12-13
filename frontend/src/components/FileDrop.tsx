import { useCallback, useId, useRef, useState, type DragEvent, type ReactNode } from "react";
import { UploadCloud, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { bytes } from "@/utils/format";

export interface FileDropProps {
  accept: string[];                                                 
  maxMb: number;
  file: File | null;
  onFile: (f: File | null) => void;
  disabled?: boolean;
  kind: "image" | "video";
  preview?: ReactNode;
}

                                                                                               
                                             
export function FileDrop({ accept, maxMb, file, onFile, disabled, kind, preview }: FileDropProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const id = useId();

  const take = useCallback(
    (f: File | undefined | null) => {
      setProblem(null);
      if (!f) return;
      const ext = "." + (f.name.split(".").pop() ?? "").toLowerCase();
      if (!accept.includes(ext)) {
        setProblem(`“${f.name}” is not a supported ${kind}. Use ${accept.join(", ")}.`);
        return;
      }
      if (f.size > maxMb * 1024 * 1024) {
        setProblem(`“${f.name}” is ${bytes(f.size)}; the limit is ${maxMb} MB.`);
        return;
      }
      onFile(f);
    },
    [accept, kind, maxMb, onFile],
  );

  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setOver(false);
    if (!disabled) take(e.dataTransfer.files?.[0]);
  };

  if (file) {
    return (
      <div className="rounded-xl border border-rule bg-surface">
        <div className="flex items-center justify-between gap-3 border-b border-rule px-4 py-3">
          <div className="min-w-0">
            <p className="truncate font-medium">{file.name}</p>
            <p className="tabular flex gap-3 text-sm text-ink-2">
              <span>{bytes(file.size)}</span>
              <span>{file.type || "unknown type"}</span>
            </p>
          </div>
          <Button variant="ghost" size="sm" onClick={() => onFile(null)} disabled={disabled}>
            <X /> Remove
          </Button>
        </div>
        {preview && <div className="p-4">{preview}</div>}
      </div>
    );
  }

  return (
    <div>
      <label
        htmlFor={id}
        onDragOver={(e) => {
          e.preventDefault();
          if (!disabled) setOver(true);
        }}
        onDragLeave={() => setOver(false)}
        onDrop={onDrop}
        className={cn(
          "flex min-h-56 cursor-pointer flex-col items-center justify-center gap-3 rounded-xl border-2 border-dashed px-6 py-10 text-center transition-colors has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-2 has-[:focus-visible]:outline-ink",
          over ? "border-ink bg-surface" : "border-rule-strong bg-surface/60 hover:bg-surface",
          disabled && "pointer-events-none opacity-60",
        )}
      >
        <UploadCloud className="size-9 text-ink-2" aria-hidden />
        <span className="text-lg font-medium">Drop {kind === "image" ? "an image" : "a video"} here</span>
        <span className="text-sm text-ink-2">
          {accept.map((a) => a.slice(1).toUpperCase()).join(", ")} up to {maxMb} MB
        </span>
        <span className="inline-flex h-8 items-center rounded-md border border-rule-strong bg-surface px-3 text-sm font-medium">
          Browse files
        </span>
        <input
          ref={inputRef}
          id={id}
          type="file"
          className="sr-only"
          accept={accept.join(",")}
          disabled={disabled}
          onChange={(e) => {
            take(e.target.files?.[0]);
            e.target.value = "";
          }}
        />
      </label>
      {problem && (
        <p role="alert" className="mt-2 text-sm text-bad">
          {problem}
        </p>
      )}
    </div>
  );
}
