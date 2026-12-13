import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const badgeVariants = cva("inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-[13px] font-medium leading-5 whitespace-nowrap", {
  variants: {
    tone: {
      neutral: "bg-surface-2 text-ink-2 ring-1 ring-rule",
      good: "bg-good/12 text-good ring-1 ring-good/35",
      bad: "bg-bad/12 text-bad ring-1 ring-bad/35",
      warn: "bg-warn/12 text-warn ring-1 ring-warn/35",
      info: "bg-info/12 text-info ring-1 ring-info/35",
      solid: "bg-ink text-paper",
    },
  },
  defaultVariants: { tone: "neutral" },
});

export interface BadgeProps extends React.HTMLAttributes<HTMLSpanElement>, VariantProps<typeof badgeVariants> {}

export function Badge({ className, tone, ...props }: BadgeProps) {
  return <span className={cn(badgeVariants({ tone }), className)} {...props} />;
}
