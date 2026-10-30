import type { ReactNode } from "react";
import { Activity, LogOut } from "lucide-react";
import { Link } from "react-router-dom";
import type { AuthUser } from "../types";
import { useI18n } from "../i18n/I18nContext";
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
      <header className="flex items-center justify-between border-b border-border px-5 py-3">
        <Link to="/" className="flex items-center gap-2 text-ink no-underline">
          <Activity className="h-5 w-5" strokeWidth={1.5} />
          <div>
            <div className="text-sm font-semibold tracking-wide">CardioGuard</div>
            <div className="text-[11px] text-muted">{t("brandSub")}</div>
          </div>
        </Link>

        <div className="flex items-center gap-3">
          <div className="hidden text-right sm:block">
            <div className="text-sm">{user.fullName}</div>
            <div className="font-mono text-[11px] text-muted">{user.email}</div>
          </div>
          <select
            aria-label={t("language")}
            className="border border-border bg-elevated px-2 py-1.5 text-xs text-ink"
            value={locale}
            onChange={(e) => setLocale(e.target.value === "en" ? "en" : "uk")}
          >
            <option value="uk">UK</option>
            <option value="en">EN</option>
          </select>
          <Button variant="outline" onClick={onLogout} className="px-2.5 py-1.5">
            <LogOut className="h-4 w-4" strokeWidth={1.5} />
            <span className="hidden sm:inline">{t("logout")}</span>
          </Button>
        </div>
      </header>
      <main className="mx-auto w-full max-w-[1400px] px-4 py-5 sm:px-6">{children}</main>
    </div>
  );
}
