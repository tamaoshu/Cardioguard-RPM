import type { ReactNode } from "react";
import { Activity, LogOut } from "lucide-react";
import { Link } from "react-router-dom";
import type { AuthUser } from "../types";
import { useI18n } from "../i18n/I18nContext";
import { formatPersonName } from "../i18n/formatters";
import { ThemeSwitch } from "./ThemeSwitch";
import { Button } from "./ui/Button";

interface Props {
  user: AuthUser;
  onLogout: () => void;
  children: ReactNode;
}

export function AppShell({ user, onLogout, children }: Props) {
  const { locale, setLocale, t } = useI18n();

  return (
    <div className="min-h-screen bg-bg text-ink">
      <header className="flex items-center justify-between border-b border-border px-6 py-4">
        <Link to="/" className="flex items-center gap-3 text-ink no-underline">
          <Activity className="h-7 w-7" strokeWidth={1.75} />
          <div>
            <div className="text-xl font-semibold tracking-wide">CardioGuard</div>
            <div className="text-sm text-muted">{t("brandSub")}</div>
          </div>
        </Link>

        <div className="flex items-center gap-3.5">
          <div className="hidden text-right sm:block">
            <div className="text-base font-medium">{formatPersonName(user.fullName, t)}</div>
            <div className="font-mono text-sm text-muted">{user.email}</div>
          </div>
          <ThemeSwitch />
          <select
            aria-label={t("language")}
            className="border border-border bg-elevated px-3 py-2 text-base text-ink"
            value={locale}
            onChange={(e) => setLocale(e.target.value === "en" ? "en" : "uk")}
          >
            <option value="uk">Українська</option>
            <option value="en">English</option>
          </select>
          <Button variant="outline" onClick={onLogout} className="px-3.5 py-2">
            <LogOut className="h-5 w-5" strokeWidth={1.75} />
            <span className="hidden sm:inline">{t("logout")}</span>
          </Button>
        </div>
      </header>
      <main className="mx-auto w-full max-w-[1600px] px-4 py-6 sm:px-6">{children}</main>
    </div>
  );
}
