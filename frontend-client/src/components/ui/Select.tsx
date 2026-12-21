import type { SelectHTMLAttributes } from "react";
import { cn } from "../../lib/cn";

export function Select({ className, children, ...props }: SelectHTMLAttributes<HTMLSelectElement>) {
  return (
    <select
      className={cn(
        "w-full border border-border bg-elevated px-3.5 py-2 text-base text-ink",
        "focus-visible:outline focus-visible:outline-1 focus-visible:outline-focus",
        className,
      )}
      {...props}
    >
      {children}
    </select>
  );
}
