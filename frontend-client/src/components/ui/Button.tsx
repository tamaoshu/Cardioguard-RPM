import type { ButtonHTMLAttributes } from "react";
import { cn } from "../../lib/cn";

type Variant = "solid" | "outline" | "ghost";

interface Props extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: Variant;
}

const variants: Record<Variant, string> = {
  solid:
    "bg-ink text-bg hover:opacity-85 disabled:bg-dim disabled:text-muted",
  outline:
    "border border-border bg-transparent text-ink hover:border-ink disabled:text-dim disabled:border-border",
  ghost: "bg-transparent text-muted hover:text-ink disabled:text-dim",
};

export function Button({ className, variant = "solid", type = "button", ...props }: Props) {
  return (
    <button
      type={type}
      className={cn(
        "inline-flex items-center justify-center gap-2 px-3.5 py-2 text-base font-medium transition-colors",
        "focus-visible:outline focus-visible:outline-1 focus-visible:outline-offset-2 focus-visible:outline-focus",
        "disabled:cursor-not-allowed",
        variants[variant],
        className,
      )}
      {...props}
    />
  );
}
