import type { InputHTMLAttributes } from "react";
import { cn } from "../../lib/cn";

export function Input({ className, ...props }: InputHTMLAttributes<HTMLInputElement>) {
  return (
    <input
      className={cn(
        "w-full border border-border bg-elevated px-3.5 py-2 text-base text-ink placeholder:text-dim",
        "focus-visible:outline focus-visible:outline-1 focus-visible:outline-focus",
        "disabled:opacity-50",
        className,
      )}
      {...props}
    />
  );
}
