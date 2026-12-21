import { Moon, Sun } from "lucide-react";
import { useTheme } from "../hooks/useTheme";
import { useI18n } from "../i18n/I18nContext";
import { cn } from "../lib/cn";

interface Props {
  compact?: boolean;
  className?: string;
}

export function ThemeSwitch({ compact = false, className }: Props) {
  const { theme, setTheme } = useTheme();
  const { t } = useI18n();

  const btnBase =
    "inline-flex items-center justify-center gap-1.5 px-3 py-1.5 text-sm font-medium transition-colors focus-visible:outline focus-visible:outline-1 focus-visible:outline-offset-1 focus-visible:outline-focus cursor-pointer";

  return (
    <div
      role="group"
      aria-label={t("themeLabel")}
      className={cn(
        "inline-flex items-center border border-border bg-elevated p-0.5",
        className,
      )}
    >
      <button
        type="button"
        aria-pressed={theme === "light"}
        aria-label={t("themeLight")}
        title={t("themeLight")}
        onClick={() => setTheme("light")}
        className={cn(
          btnBase,
          theme === "light" ? "bg-ink text-bg" : "text-muted hover:text-ink",
        )}
      >
        <Sun className="h-4 w-4" strokeWidth={1.5} />
        {!compact && <span className="hidden sm:inline">{t("themeLight")}</span>}
      </button>
      <button
        type="button"
        aria-pressed={theme === "dark"}
        aria-label={t("themeDark")}
        title={t("themeDark")}
        onClick={() => setTheme("dark")}
        className={cn(
          btnBase,
          theme === "dark" ? "bg-ink text-bg" : "text-muted hover:text-ink",
        )}
      >
        <Moon className="h-4 w-4" strokeWidth={1.5} />
        {!compact && <span className="hidden sm:inline">{t("themeDark")}</span>}
      </button>
    </div>
  );
}
