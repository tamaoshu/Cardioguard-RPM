import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { ArrowLeft } from "lucide-react";
import { acknowledgeAlert, listAlerts } from "../api/alertsApi";
import { apiErrorMessage } from "../api/http";
import {
  clearDemoPatientRecords,
  getPatient,
  isDemoPatient,
  updateThreshold,
} from "../api/patientsApi";
import { interpolate } from "../i18n/translations";
import {
  downloadReportPdf,
  generateSoapReport,
  getReport,
  listReports,
  type ClinicalReport,
  type ClinicalReportSummary,
} from "../api/reportsApi";
import { sendTelemetryControl } from "../api/telemetryApi";
import { AlertList } from "../components/AlertList";
import { AppShell } from "../components/AppShell";
import {
  GeneratorControl,
  type GeneratorState,
} from "../components/GeneratorControl";
import { HrvMetrics } from "../components/HrvMetrics";
import { PatientStatusBadge } from "../components/PatientStatusBadge";
import { RiskProbabilityChart } from "../components/RiskProbabilityChart";
import { SoapReportModal } from "../components/SoapReportModal";
import { ValidationTrack } from "../components/ValidationTrack";
import { WaveformCanvas } from "../components/WaveformCanvas";
import { Button } from "../components/ui/Button";
import { useAuth } from "../hooks/useAuth";
import { useConfusionMatrix } from "../hooks/useConfusionMatrix";
import { usePatientTelemetry } from "../hooks/usePatientTelemetry";
import { useI18n } from "../i18n/I18nContext";
import {
  formatDateTime,
  formatPersonName,
  translateErrorMessage,
} from "../i18n/formatters";
import {
  loadGeneratorState,
  saveGeneratorState,
} from "../lib/generatorStateStore";
import type { PatientDetail, ProcessedMessage, SignalMode } from "../types";

const defaultGenerator = (threshold: number): GeneratorState => ({
  mode: "synthetic",
  bpm: 75,
  rhythmType: "NORMAL",
  noiseLevel: 0.05,
  baselineDrift: false,
  profile: "normal",
  threshold,
  running: false,
});

function resolveInitialGenerator(
  patientId: string,
  alertThreshold: number,
): GeneratorState {
  const saved = loadGeneratorState(patientId);
  if (!saved) return defaultGenerator(alertThreshold);
  return { ...saved, threshold: alertThreshold };
}

export function PatientLiveView() {
  const { patientId = "" } = useParams();
  const { user, logout } = useAuth();
  const { t, locale } = useI18n();
  const [patient, setPatient] = useState<PatientDetail | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [controlError, setControlError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [ackBusy, setAckBusy] = useState<string | null>(null);
  const [generator, setGeneratorState] = useState<GeneratorState>(defaultGenerator(0.5));
  const generatorPatientIdRef = useRef<string | null>(null);
  const [soapOpen, setSoapOpen] = useState(false);
  const [soapBusy, setSoapBusy] = useState(false);
  const [pdfBusy, setPdfBusy] = useState(false);
  const [soapError, setSoapError] = useState<string | null>(null);
  const [soapMessage, setSoapMessage] = useState<string | null>(null);
  const [soapReport, setSoapReport] = useState<ClinicalReport | null>(null);
  const [soapHistory, setSoapHistory] = useState<ClinicalReportSummary[]>([]);
  const soapGenIdRef = useRef(0);
  const [clearBusy, setClearBusy] = useState(false);
  const [clearMessage, setClearMessage] = useState<string | null>(null);
  const [showFiltered, setShowFiltered] = useState(true);
  const [showAttention, setShowAttention] = useState(true);

  const telemetry = usePatientTelemetry(patient?.telemetryToken);
  const { counts, matchRate, push, reset } = useConfusionMatrix();
  const pushRef = useRef(push);

  const setAlerts = telemetry.setAlerts;
  const upsertAlert = telemetry.upsertAlert;
  const clearSessionUi = telemetry.clearSessionUi;
  const onWindowReady = telemetry.onWindowReady;

  const setGenerator = useCallback(
    (update: GeneratorState | ((prev: GeneratorState) => GeneratorState)) => {
      setGeneratorState((prev) => {
        const next = typeof update === "function" ? update(prev) : update;
        const id = generatorPatientIdRef.current;
        if (id) saveGeneratorState(id, next);
        return next;
      });
    },
    [],
  );

  useEffect(() => {
    pushRef.current = push;
  }, [push]);

  useEffect(() => {
    const handler = (msg: ProcessedMessage) => {
      if (msg.analysis?.window_ready) {
        pushRef.current(msg.analysis.ground_truth_class, msg.analysis.predicted_class);
      }
    };
    onWindowReady(handler);
    return () => onWindowReady(null);
  }, [onWindowReady]);

  useEffect(() => {
    if (telemetry.raw.length === 0) return;
    setGenerator((g) => (g.running ? g : { ...g, running: true }));
  }, [telemetry.raw.length, setGenerator]);

  useEffect(() => {
    const src = telemetry.signalSource;
    if (src !== "dataset" && src !== "synthetic") return;
    setGenerator((g) => (g.mode === src ? g : { ...g, mode: src as SignalMode }));
  }, [telemetry.signalSource, setGenerator]);

  useEffect(() => {
    let cancelled = false;
    setSoapReport(null);
    setSoapHistory([]);
    (async () => {
      try {
        const data = await getPatient(patientId);
        if (cancelled) return;
        generatorPatientIdRef.current = data.id;
        setPatient(data);
        setGenerator(resolveInitialGenerator(data.id, data.alertThreshold));
        reset();
        const [alerts, reports] = await Promise.all([
          listAlerts(patientId),
          listReports(patientId).catch(() => [] as ClinicalReportSummary[]),
        ]);
        if (cancelled) return;
        setAlerts(alerts);
        setSoapHistory(reports);
        if (reports.length > 0) {
          const latest = await getReport(patientId, reports[0].id).catch(() => null);
          if (!cancelled && latest) {
            setSoapReport(latest);
          }
        }
      } catch (err) {
        if (!cancelled) setLoadError(apiErrorMessage(err, t("errorGeneric")));
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [patientId, reset, setAlerts, setGenerator, t]);

  const applyControl = useCallback(
    async (command: "START_GENERATOR" | "STOP_GENERATOR" | "UPDATE_GENERATOR" | "SWITCH_MODE") => {
      if (!patient) return;
      setBusy(true);
      setControlError(null);
      try {
        await sendTelemetryControl(patient.id, {
          command,
          mode: generator.mode,
          params:
            generator.mode === "synthetic"
              ? {
                  bpm: generator.bpm,
                  rhythm_type: generator.rhythmType,
                  noise_level: generator.noiseLevel,
                  baseline_drift: generator.baselineDrift,
                }
              : { profile: generator.profile },
        });
        if (command === "START_GENERATOR" || command === "UPDATE_GENERATOR") {
          setGenerator((g) => ({ ...g, running: true }));
        } else if (command === "STOP_GENERATOR") {
          setGenerator((g) => ({ ...g, running: false }));
          clearSessionUi();
        } else {
          saveGeneratorState(patient.id, generator);
        }
      } catch (err) {
        setControlError(apiErrorMessage(err, t("errorGeneric")));
      } finally {
        setBusy(false);
      }
    },
    [patient, generator, t, clearSessionUi, setGenerator],
  );

  const onThresholdCommit = useCallback(
    async (threshold: number) => {
      if (!patient) return;
      setBusy(true);
      setControlError(null);
      try {
        const updated = await updateThreshold(patient.id, threshold);
        setPatient(updated);
        setGenerator((g) => ({ ...g, threshold: updated.alertThreshold }));
      } catch (err) {
        setControlError(apiErrorMessage(err, t("errorGeneric")));
      } finally {
        setBusy(false);
      }
    },
    [patient, t, setGenerator],
  );

  const onAck = useCallback(
    async (alertId: string) => {
      if (!patient) return;
      setAckBusy(alertId);
      try {
        const updated = await acknowledgeAlert(patient.id, alertId);
        upsertAlert(updated);
      } catch (err) {
        setControlError(apiErrorMessage(err, t("errorGeneric")));
      } finally {
        setAckBusy(null);
      }
    },
    [patient, upsertAlert, t],
  );

  useEffect(() => {
    return () => {
      soapGenIdRef.current += 1;
    };
  }, [patientId]);

  const onGenerateSoap = useCallback(async () => {
    if (!patient || soapBusy) return;
    const genId = ++soapGenIdRef.current;
    setSoapBusy(true);
    setSoapError(null);
    setSoapMessage(t("soapStarted"));
    try {
      const report = await generateSoapReport(patient.id, 30);
      if (genId !== soapGenIdRef.current) return;
      setSoapReport(report);
      setSoapHistory((prev) => [
        { id: report.id, patientId: report.patientId, createdAt: report.createdAt },
        ...prev.filter((r) => r.id !== report.id),
      ]);
      setSoapMessage(t("soapReady"));
      setSoapOpen(true);
    } catch (err) {
      if (genId !== soapGenIdRef.current) return;
      setSoapError(apiErrorMessage(err, t("errorGeneric")));
      setSoapMessage(null);
    } finally {
      if (genId === soapGenIdRef.current) setSoapBusy(false);
    }
  }, [patient, soapBusy, t]);

  const onSelectReport = useCallback(
    async (reportId: string) => {
      if (!patient) return;
      setSoapError(null);
      if (soapReport?.id === reportId) {
        setSoapOpen(true);
        return;
      }
      try {
        const report = await getReport(patient.id, reportId);
        setSoapReport(report);
        setSoapOpen(true);
      } catch (err) {
        setSoapError(apiErrorMessage(err, t("errorGeneric")));
      }
    },
    [patient, soapReport?.id, t],
  );

  const onDownloadPdf = useCallback(async () => {
    if (!soapReport) return;
    setPdfBusy(true);
    setSoapError(null);
    try {
      const blob = await downloadReportPdf(soapReport.id);
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `cardioguard-report-${soapReport.id}.pdf`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      setSoapError(apiErrorMessage(err, t("errorGeneric")));
    } finally {
      setPdfBusy(false);
    }
  }, [soapReport, t]);

  const onClearDemoRecords = useCallback(async () => {
    if (!patient || !isDemoPatient(patient.telemetryToken)) return;
    const ok = window.confirm(t("clearDemoConfirm"));
    if (!ok) return;
    setClearBusy(true);
    setClearMessage(null);
    setControlError(null);
    try {
      const result = await clearDemoPatientRecords(patient.id);
      clearSessionUi();
      reset();
      setSoapReport(null);
      setSoapOpen(false);
      setSoapMessage(null);
      setSoapError(null);
      setClearMessage(
        interpolate(t("clearDemoDone"), {
          alerts: result.alertsDeleted,
          reports: result.reportsDeleted,
        }),
      );
    } catch (err) {
      setControlError(apiErrorMessage(err, t("errorGeneric")));
    } finally {
      setClearBusy(false);
    }
  }, [patient, t, clearSessionUi, reset]);

  if (!user) return null;

  if (loadError) {
    return (
      <AppShell user={user} onLogout={() => void logout()}>
        <p className="text-base">{translateErrorMessage(loadError, t)}</p>
        <Link to="/" className="mt-4 inline-block text-base text-muted">
          {t("backToDashboard")}
        </Link>
      </AppShell>
    );
  }

  if (!patient) {
    return (
      <AppShell user={user} onLogout={() => void logout()}>
        <p className="text-base text-muted">{t("loading")}</p>
      </AppShell>
    );
  }

  return (
    <AppShell user={user} onLogout={() => void logout()}>
      <div className="mb-5 flex flex-wrap items-start justify-between gap-4">
        <div>
          <Link
            to="/"
            className="mb-2 inline-flex items-center gap-1.5 text-base text-muted no-underline hover:text-ink"
          >
            <ArrowLeft className="h-4 w-4" strokeWidth={1.5} />
            {t("backToDashboard")}
          </Link>
          <div className="flex flex-wrap items-center gap-3">
            <h1 className="text-3xl font-semibold tracking-tight">
              {formatPersonName(patient.fullName, t)}
            </h1>
            <PatientStatusBadge status={telemetry.risk?.risk_status} />
          </div>
          <p className="text-lg text-muted">{t("liveStudio")}</p>
        </div>
        <div className="text-right font-mono text-base text-muted">
          <div>
            {t("connection")}:{" "}
            <span className="text-ink">
              {telemetry.connected ? t("wsConnected") : t("wsDisconnected")}
            </span>
          </div>
          <div className="mt-1 max-w-[320px] truncate" title={patient.telemetryToken}>
            {t("telemetryTokenShort")} ···{patient.telemetryToken.slice(-8)}
          </div>
        </div>
      </div>

      <div className="grid gap-5 xl:grid-cols-[minmax(0,1fr)_380px]">
        <div className="min-w-0 space-y-5">
          <WaveformCanvas
            raw={telemetry.raw}
            filtered={telemetry.filtered}
            attentionSnapshot={telemetry.attentionSnapshot}
            samplesReceived={telemetry.samplesReceived}
            showFiltered={showFiltered}
            showAttention={showAttention && telemetry.attentionAvailable !== false}
            attentionAvailable={telemetry.attentionAvailable !== false}
            onToggleFiltered={setShowFiltered}
            onToggleAttention={setShowAttention}
          />
          <ValidationTrack
            groundTruth={telemetry.gtSegments}
            predicted={telemetry.aiSegments}
            confusion={counts}
            matchRate={matchRate}
            lastGt={telemetry.lastGt}
            lastPred={telemetry.lastPred}
            probabilities={telemetry.analysis?.probabilities}
          />
          <div className="grid min-w-0 gap-5 lg:grid-cols-2">
            <HrvMetrics analysis={telemetry.analysis} risk={telemetry.risk} />
            <RiskProbabilityChart
              series={telemetry.pSeries}
              threshold={telemetry.risk?.threshold ?? generator.threshold}
            />
          </div>
          <AlertList alerts={telemetry.alerts} onAck={onAck} busyId={ackBusy} />
        </div>

        <div className="space-y-5">
          <GeneratorControl
            value={generator}
            busy={busy}
            onChange={setGenerator}
            onStart={() => void applyControl("START_GENERATOR")}
            onStop={() => void applyControl("STOP_GENERATOR")}
            onApply={() =>
              void applyControl(generator.running ? "UPDATE_GENERATOR" : "START_GENERATOR")
            }
            onThresholdCommit={(tau) => void onThresholdCommit(tau)}
          />

          <div className="border border-border bg-surface p-5">
            <div className="mb-3 text-lg font-semibold">{t("soapPanelTitle")}</div>
            <div className="flex flex-col gap-2">
              <Button
                variant="outline"
                disabled={soapBusy}
                onClick={() => void onGenerateSoap()}
              >
                {soapBusy ? t("soapGenerating") : t("generateSoap")}
              </Button>
              <Button
                variant="outline"
                disabled={!soapReport}
                onClick={() => {
                  setSoapError(null);
                  setSoapOpen(true);
                }}
              >
                {t("openSoapReport")}
              </Button>
              <Button
                variant="outline"
                disabled={!soapReport || pdfBusy}
                onClick={() => void onDownloadPdf()}
              >
                {pdfBusy ? t("saving") : t("exportPdf")}
              </Button>
            </div>
            {soapMessage ? (
              <p className="mt-2 text-sm text-muted">{soapMessage}</p>
            ) : null}
            {soapError ? (
              <p className="mt-2 text-sm text-ink">{translateErrorMessage(soapError, t)}</p>
            ) : null}
            {soapHistory.length > 0 ? (
              <div className="mt-3 border-t border-border pt-3">
                <div className="mb-1.5 text-sm font-medium text-muted">
                  {t("soapHistory")} ({soapHistory.length})
                </div>
                <ul className="flex max-h-44 flex-col gap-1 overflow-y-auto">
                  {soapHistory.map((item) => {
                    const active = soapReport?.id === item.id;
                    return (
                      <li key={item.id}>
                        <button
                          type="button"
                          onClick={() => void onSelectReport(item.id)}
                          className={`w-full truncate px-2.5 py-1.5 text-left font-mono text-sm transition-colors ${
                            active
                              ? "bg-ink text-bg"
                              : "border border-border text-ink hover:bg-elevated"
                          }`}
                        >
                          {formatDateTime(item.createdAt, locale)}
                        </button>
                      </li>
                    );
                  })}
                </ul>
              </div>
            ) : null}
          </div>

          {isDemoPatient(patient.telemetryToken) ? (
            <div className="border border-border bg-surface p-5">
              <div className="mb-3 text-lg font-semibold">{t("clearDemoRecords")}</div>
              <Button
                variant="outline"
                disabled={clearBusy || busy}
                onClick={() => void onClearDemoRecords()}
              >
                {clearBusy ? t("clearing") : t("clearDemoRecords")}
              </Button>
              {clearMessage ? (
                <p className="mt-2 text-sm text-muted">{clearMessage}</p>
              ) : null}
            </div>
          ) : null}

          {controlError ? (
            <p className="text-base text-ink">{translateErrorMessage(controlError, t)}</p>
          ) : null}
        </div>
      </div>

      <SoapReportModal
        open={soapOpen}
        report={soapReport}
        busy={soapBusy}
        error={soapError}
        pdfBusy={pdfBusy}
        onClose={() => setSoapOpen(false)}
        onDownloadPdf={() => void onDownloadPdf()}
      />
    </AppShell>
  );
}
