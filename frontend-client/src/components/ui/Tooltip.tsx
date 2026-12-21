import type { ReactNode } from "react";
import { cn } from "../../lib/cn";

interface Props {
  text: string;
  children: ReactNode;
  className?: string;
}

export function Tooltip({ text, children, className }: Props) {
  return (
    <span className={cn("group relative inline-flex items-center", className)}>
      {children}
      <span
        role="tooltip"
        className={cn(
          "pointer-events-none absolute bottom-full left-1/2 z-20 mb-2 w-max max-w-[300px] -translate-x-1/2",
          "border border-border bg-elevated px-3 py-2 text-left text-sm leading-snug text-ink shadow-sm",
          "opacity-0 transition-opacity duration-100",
          "group-hover:opacity-100 group-focus-within:opacity-100",
        )}
      >
        {text}
      </span>
    </span>
  );
}
