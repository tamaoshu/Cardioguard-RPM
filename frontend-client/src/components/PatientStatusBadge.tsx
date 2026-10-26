import type { RiskStatus } from "../types";
import { cn } from "../lib/cn";

interface Props {
  status: RiskStatus | string | null | undefined;
  className?: string;
}

export function PatientStatusBadge({ status, className }: Props) {
  const normalized = (status ?? "NORMAL").toUpperCase();

  if (normalized === "CRITICAL") {
    return (
      <span
        className={cn(
          "inline-flex items-center border border-ink bg-ink px-2 py-0.5 text-[11px] font-semibold tracking-wide text-bg",
          "animate-pulse",
          className,
        )}
      >
        CRITICAL
      </span>
    );
  }

  if (normalized === "PRE_ALERT") {
    return (
      <span
        className={cn(
          "inline-flex items-center border border-muted bg-muted/20 px-2 py-0.5 text-[11px] font-medium tracking-wide text-ink",
          className,
        )}
      >
        PRE-ALERT
      </span>
    );
  }

  if (normalized === "UNRELIABLE") {
    return (
      <span
        className={cn(
          "inline-flex items-center border border-dashed border-muted px-2 py-0.5 text-[11px] font-medium tracking-wide text-muted",
          className,
        )}
      >
        NOISE
      </span>
    );
  }

  return (
    <span
      className={cn(
        "inline-flex items-center border border-border px-2 py-0.5 text-[11px] font-medium tracking-wide text-muted",
        className,
      )}
    >
      NORMAL
    </span>
  );
}
