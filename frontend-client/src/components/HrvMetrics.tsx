import type { AnalysisBlock, RiskStatusPayload } from "../types";
import { useI18n } from "../i18n/I18nContext";
import { PatientStatusBadge } from "./PatientStatusBadge";

interface Props {
  analysis: AnalysisBlock | null;
  risk: RiskStatusPayload | null;
}

function Metric({ label, value, unit }: { label: string; value: string; unit?: string }) {
  return (
    <div className="border border-border bg-elevated px-3 py-3">
      <div className="text-[10px] uppercase tracking-wider text-muted">{label}</div>
      <div className="mt-1 font-mono text-2xl leading-none text-ink">
        {value}
        {unit ? <span className="ml-1 text-sm text-muted">{unit}</span> : null}
      </div>
    </div>
  );
}

function fmt(n: number | null | undefined, digits = 1): string {
  if (n == null || !Number.isFinite(n)) return "—";
  return n.toFixed(digits);
}

export function HrvMetrics({ analysis, risk }: Props) {
  const { t } = useI18n();

  return (
    <div className="min-w-0 border border-border bg-surface p-4">
      <div className="mb-3 flex items-center justify-between gap-2">
        <h3 className="text-sm font-medium">{t("hrvPanel")}</h3>
        <PatientStatusBadge status={risk?.risk_status} />
      </div>
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Metric label="BPM" value={fmt(analysis?.hr_bpm, 0)} />
        <Metric label="SDNN" value={fmt(analysis?.sdnn_ms)} unit="ms" />
        <Metric label="RMSSD" value={fmt(analysis?.rmssd_ms)} unit="ms" />
        <Metric label="SQI" value={fmt(analysis?.sqi ?? risk?.sqi, 2)} />
      </div>
      <div className="mt-3 flex flex-wrap gap-4 font-mono text-xs text-muted">
        <span>
          p(arr) {fmt(risk?.p_arrhythmia, 2)} · τ {fmt(risk?.threshold, 2)}
        </span>
        <span>
          {t("latency")}: {fmt(analysis?.inference_latency_ms, 1)} ms
        </span>
      </div>
    </div>
  );
}
