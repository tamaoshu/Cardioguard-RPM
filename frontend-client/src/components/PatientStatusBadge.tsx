import type { RiskStatus } from "../types";
import { useI18n } from "../i18n/I18nContext";
import { formatRiskStatus } from "../i18n/formatters";
import { cn } from "../lib/cn";

interface Props {
  status: RiskStatus | string | null | undefined;
  className?: string;
}

export function PatientStatusBadge({ status, className }: Props) {
  const { t } = useI18n();
  const normalized = (status ?? "NORMAL").toUpperCase();
  const label = formatRiskStatus(normalized, t);

  if (normalized === "CRITICAL") {
    return (
      <span
        className={cn(
          "inline-flex items-center border border-ink bg-ink px-3 py-1 text-sm font-semibold tracking-wide text-bg",
          "animate-pulse",
          className,
        )}
      >
        {label}
      </span>
    );
  }

  if (normalized === "PRE_ALERT") {
    return (
      <span
        className={cn(
          "inline-flex items-center border border-muted bg-muted/20 px-3 py-1 text-sm font-medium tracking-wide text-ink",
          className,
        )}
      >
        {label}
      </span>
    );
  }

  if (normalized === "UNRELIABLE") {
    return (
      <span
        className={cn(
          "inline-flex items-center border border-dashed border-muted px-3 py-1 text-sm font-medium tracking-wide text-muted",
          className,
        )}
      >
        {label}
      </span>
    );
  }

  return (
    <span
      className={cn(
        "inline-flex items-center border border-border px-3 py-1 text-sm font-medium tracking-wide text-muted",
        className,
      )}
    >
      {label}
    </span>
  );
}
