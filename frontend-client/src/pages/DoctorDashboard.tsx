import { useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import { Plus, Trash2 } from "lucide-react";
import { AppShell } from "../components/AppShell";
import { PatientStatusBadge } from "../components/PatientStatusBadge";
import { Button } from "../components/ui/Button";
import { Input } from "../components/ui/Input";
import { Select } from "../components/ui/Select";
import { useAuth } from "../hooks/useAuth";
import { useDashboardLive } from "../hooks/useDashboardLive";
import { usePatients } from "../hooks/usePatients";
import { useI18n } from "../i18n/I18nContext";
import {
  formatPersonName,
  formatSex,
  translateErrorMessage,
} from "../i18n/formatters";
import { interpolate } from "../i18n/translations";
import { apiErrorMessage } from "../api/http";

export function DoctorDashboard() {
  const { user, logout } = useAuth();
  const { t } = useI18n();
  const { patients, loading, error, create, remove } = usePatients();
  const live = useDashboardLive(patients);
  const [showForm, setShowForm] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [fullName, setFullName] = useState("");
  const [birthYear, setBirthYear] = useState(1985);
  const [biologicalSex, setBiologicalSex] = useState("FEMALE");
  const [medicalHistory, setMedicalHistory] = useState("");

  if (!user) return null;

  async function onCreate(e: FormEvent) {
    e.preventDefault();
    setFormError(null);
    setSaving(true);
    try {
      await create({
        fullName: fullName.trim(),
        birthYear,
        biologicalSex,
        medicalHistory: medicalHistory.trim() || undefined,
        alertThreshold: 0.7,
      });
      setFullName("");
      setMedicalHistory("");
      setShowForm(false);
    } catch (err) {
      setFormError(apiErrorMessage(err, t("errorGeneric")));
    } finally {
      setSaving(false);
    }
  }

  async function onDelete(patientId: string, name: string) {
    const confirmed = window.confirm(
      interpolate(t("deletePatientConfirm"), { name }),
    );
    if (!confirmed) return;
    setDeletingId(patientId);
    try {
      await remove(patientId);
    } catch (err) {
      window.alert(apiErrorMessage(err, t("errorGeneric")));
    } finally {
      setDeletingId(null);
    }
  }

  return (
    <AppShell user={user} onLogout={() => void logout()}>
      <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-3xl font-semibold tracking-tight">{t("dashboardTitle")}</h1>
          <p className="text-lg text-muted">{t("dashboardLede")}</p>
        </div>
        <Button variant="outline" onClick={() => setShowForm((v) => !v)}>
          <Plus className="h-5 w-5" strokeWidth={1.5} />
          {t("addPatient")}
        </Button>
      </div>

      {showForm ? (
        <form
          onSubmit={onCreate}
          className="mb-6 grid gap-3 border border-border bg-surface p-4 sm:grid-cols-2"
        >
          <label className="space-y-1.5 sm:col-span-2">
            <span className="text-base text-muted">{t("fullName")}</span>
            <Input required value={fullName} onChange={(e) => setFullName(e.target.value)} />
          </label>
          <label className="space-y-1.5">
            <span className="text-base text-muted">{t("birthYear")}</span>
            <Input
              type="number"
              min={1900}
              max={2100}
              required
              value={birthYear}
              onChange={(e) => setBirthYear(Number(e.target.value))}
            />
          </label>
          <label className="space-y-1.5">
            <span className="text-base text-muted">{t("biologicalSex")}</span>
            <Select value={biologicalSex} onChange={(e) => setBiologicalSex(e.target.value)}>
              <option value="FEMALE">{t("sexFemale")}</option>
              <option value="MALE">{t("sexMale")}</option>
              <option value="OTHER">{t("sexOther")}</option>
            </Select>
          </label>
          <label className="space-y-1.5 sm:col-span-2">
            <span className="text-base text-muted">{t("medicalHistory")}</span>
            <Input value={medicalHistory} onChange={(e) => setMedicalHistory(e.target.value)} />
          </label>
          {formError ? (
            <p className="text-base sm:col-span-2">{translateErrorMessage(formError, t)}</p>
          ) : null}
          <div className="flex gap-2 sm:col-span-2">
            <Button type="submit" disabled={saving}>
              {saving ? t("saving") : t("create")}
            </Button>
            <Button type="button" variant="ghost" onClick={() => setShowForm(false)}>
              {t("cancel")}
            </Button>
          </div>
        </form>
      ) : null}

      {loading ? <p className="text-base text-muted">{t("loading")}</p> : null}
      {error ? <p className="text-base">{translateErrorMessage(error, t)}</p> : null}

      {!loading && patients.length === 0 ? (
        <p className="border border-dashed border-border px-4 py-10 text-center text-base text-muted">
          {t("noPatients")}
        </p>
      ) : (
        <ul className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
          {patients.map((patient) => {
            const card = live[patient.id];
            const displayName = formatPersonName(patient.fullName, t);
            return (
              <li key={patient.id} className="border border-border bg-surface p-5">
                <div className="mb-3 flex items-start justify-between gap-3">
                  <div>
                    <div className="text-xl font-semibold">{displayName}</div>
                    <div className="font-mono text-base text-muted">
                      {formatSex(patient.biologicalSex, t)} · {patient.birthYear}
                    </div>
                  </div>
                  <PatientStatusBadge status={card?.risk} />
                </div>
                <div className="mb-4 flex flex-wrap gap-4 font-mono text-lg">
                  <span>
                    {t("bpm")}{" "}
                    <span className="text-ink">
                      {card?.bpm != null ? card.bpm.toFixed(0) : "—"}
                    </span>
                  </span>
                  <span>
                    {t("sqi")}{" "}
                    <span className="text-ink">
                      {card?.sqi != null ? card.sqi.toFixed(2) : "—"}
                    </span>
                  </span>
                  <span>
                    {t("threshold")}{" "}
                    <span className="text-ink">{patient.alertThreshold.toFixed(2)}</span>
                  </span>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <Link
                    to={`/patients/${patient.id}`}
                    className="inline-flex border border-border px-3.5 py-2 text-base font-medium text-ink no-underline hover:border-ink"
                  >
                    {t("openLive")}
                  </Link>
                  <Button
                    variant="outline"
                    className="border-border text-ink hover:border-ink"
                    disabled={deletingId === patient.id}
                    onClick={() => void onDelete(patient.id, displayName)}
                  >
                    <Trash2 className="h-5 w-5" strokeWidth={1.5} />
                    {deletingId === patient.id ? t("deleting") : t("deletePatient")}
                  </Button>
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </AppShell>
  );
}
