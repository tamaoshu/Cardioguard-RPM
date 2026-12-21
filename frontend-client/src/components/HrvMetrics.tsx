import type { AnalysisBlock, RiskStatusPayload } from "../types";
import { useI18n } from "../i18n/I18nContext";
import { PatientStatusBadge } from "./PatientStatusBadge";
import { Tooltip } from "./ui/Tooltip";

interface Props {
  analysis: AnalysisBlock | null;
  risk: RiskStatusPayload | null;
}

function Metric({
  label,
  value,
  unit,
  tip,
}: {
  label: string;
  value: string;
  unit?: string;
  tip: string;
}) {
  return (
    <div className="border border-border bg-elevated px-3.5 py-3.5">
      <Tooltip text={tip}>
        <button
          type="button"
          className="inline-flex items-center gap-1 border-0 bg-transparent p-0 text-sm font-medium uppercase tracking-wider text-muted outline-none"
        >
          {label}
          <span className="font-mono text-sm text-muted/80" aria-hidden>
            ⓘ
          </span>
        </button>
      </Tooltip>
      <div className="mt-1 font-mono text-2xl font-semibold leading-none text-ink">
        {value}
        {unit ? <span className="ml-1 text-base font-normal text-muted">{unit}</span> : null}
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
    <div className="min-w-0 border border-border bg-surface p-5">
      <div className="mb-3 flex items-center justify-between gap-2">
        <h3 className="text-lg font-semibold">{t("hrvPanel")}</h3>
        <PatientStatusBadge status={risk?.risk_status} />
      </div>
      <div className="grid grid-cols-2 gap-3">
        <Metric
          label={t("bpm")}
          value={fmt(analysis?.hr_bpm, 0)}
          tip={t("tipBpm")}
        />
        <Metric
          label="SDNN"
          value={fmt(analysis?.sdnn_ms)}
          unit={t("unitMs")}
          tip={t("tipSdnn")}
        />
        <Metric
          label="RMSSD"
          value={fmt(analysis?.rmssd_ms)}
          unit={t("unitMs")}
          tip={t("tipRmssd")}
        />
        <Metric
          label={t("sqi")}
          value={fmt(analysis?.sqi ?? risk?.sqi, 2)}
          tip={t("tipSqi")}
        />
      </div>
      <div className="mt-3 flex flex-wrap gap-4 font-mono text-base text-muted">
        <Tooltip text={t("tipPArr")}>
          <button
            type="button"
            className="inline-flex items-center gap-1 border-0 bg-transparent p-0 font-mono text-base text-muted outline-none"
          >
            {t("probArrShort")} {fmt(risk?.p_arrhythmia, 2)} · τ {fmt(risk?.threshold, 2)}
            <span className="text-sm" aria-hidden>
              ⓘ
            </span>
          </button>
        </Tooltip>
        <Tooltip text={t("tipLatency")}>
          <button
            type="button"
            className="inline-flex items-center gap-1 border-0 bg-transparent p-0 font-mono text-base text-muted outline-none"
          >
            {t("latency")}: {fmt(analysis?.inference_latency_ms, 1)} {t("unitMs")}
            <span className="text-sm" aria-hidden>
              ⓘ
            </span>
          </button>
        </Tooltip>
      </div>
    </div>
  );
}
