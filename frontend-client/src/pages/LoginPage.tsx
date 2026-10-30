import { useState, type FormEvent } from "react";
import { Navigate, useLocation, useNavigate } from "react-router-dom";
import { Activity } from "lucide-react";
import { Button } from "../components/ui/Button";
import { Input } from "../components/ui/Input";
import { useAuth } from "../hooks/useAuth";
import { useI18n } from "../i18n/I18nContext";

export function LoginPage() {
  const { user, login, loading, error, clearError } = useAuth();
  const { t, locale, setLocale } = useI18n();
  const navigate = useNavigate();
  const location = useLocation();
  const [email, setEmail] = useState("doctor@cardioguard.local");
  const [password, setPassword] = useState("Doctor123!");
  const [submitting, setSubmitting] = useState(false);

  if (!loading && user) {
    return <Navigate to="/" replace />;
  }

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    clearError();
    setSubmitting(true);
    try {
      await login(email.trim(), password);
      const redirect = (location.state as { from?: string } | null)?.from ?? "/";
      navigate(redirect, { replace: true });
    } catch {
      
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="flex min-h-screen items-center justify-center bg-bg px-4">
      <div className="w-full max-w-md border border-border bg-surface p-8">
        <div className="mb-8 flex items-start justify-between gap-4">
          <div className="flex items-center gap-3">
            <Activity className="h-7 w-7" strokeWidth={1.5} />
            <div>
              <h1 className="text-xl font-semibold tracking-wide">CardioGuard</h1>
              <p className="text-sm text-muted">{t("loginSubtitle")}</p>
            </div>
          </div>
          <select
            aria-label={t("language")}
            className="border border-border bg-elevated px-2 py-1 text-xs"
            value={locale}
            onChange={(e) => setLocale(e.target.value === "en" ? "en" : "uk")}
          >
            <option value="uk">UK</option>
            <option value="en">EN</option>
          </select>
        </div>

        <form className="space-y-4" onSubmit={onSubmit}>
          <label className="block space-y-1.5">
            <span className="text-xs text-muted">{t("email")}</span>
            <Input
              type="email"
              autoComplete="username"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
            />
          </label>
          <label className="block space-y-1.5">
            <span className="text-xs text-muted">{t("password")}</span>
            <Input
              type="password"
              autoComplete="current-password"
              required
              value={password}
              onChange={(e) => setPassword(e.target.value)}
            />
          </label>

          {error ? <p className="text-sm text-ink">{error}</p> : null}

          <Button type="submit" className="w-full" disabled={submitting}>
            {submitting ? t("loading") : t("signIn")}
          </Button>
        </form>

        <p className="mt-6 font-mono text-[11px] text-muted">{t("loginHint")}</p>
      </div>
    </div>
  );
}
