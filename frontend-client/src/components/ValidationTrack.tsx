import type { ConfusionCounts, PredictedClass } from "../types";
import { useI18n } from "../i18n/I18nContext";
import { cn } from "../lib/cn";

interface Segment {
  label: string;
  match: boolean | null;
}

interface Props {
  groundTruth: Segment[];
  predicted: Segment[];
  confusion: ConfusionCounts;
  matchRate: number;
  lastGt: string | null;
  lastPred: string | null;
}

function toneFor(label: string, match: boolean | null): string {
  const upper = label.toUpperCase();
  if (match === false) return "bg-[repeating-linear-gradient(-45deg,#1c1c1c_0_4px,#4a4a4a_4px_8px)]";
  if (upper === "ARRHYTHMIA" || upper === "AFIB") return "bg-muted";
  if (upper === "NOISE") return "bg-dim";
  return "bg-ink/70";
}

function TrackRow({ title, segments }: { title: string; segments: Segment[] }) {
  return (
    <div className="space-y-1">
      <div className="text-[10px] uppercase tracking-wider text-muted">{title}</div>
      <div className="flex h-5 overflow-hidden border border-border">
        {segments.length === 0 ? (
          <div className="flex-1 bg-elevated" />
        ) : (
          segments.map((seg, idx) => (
            <div
              key={`${title}-${idx}-${seg.label}`}
              className={cn("min-w-0 flex-1", toneFor(seg.label, seg.match))}
              title={seg.label}
            />
          ))
        )}
      </div>
    </div>
  );
}

function metric(label: string, value: number): { label: string; value: string } {
  return { label, value: Number.isFinite(value) ? value.toFixed(0) : "—" };
}

export function ValidationTrack({
  groundTruth,
  predicted,
  confusion,
  matchRate,
  lastGt,
  lastPred,
}: Props) {
  const { t } = useI18n();
  const total = confusion.tp + confusion.tn + confusion.fp + confusion.fn;
  const sensitivity = confusion.tp + confusion.fn > 0 ? confusion.tp / (confusion.tp + confusion.fn) : 0;
  const specificity = confusion.tn + confusion.fp > 0 ? confusion.tn / (confusion.tn + confusion.fp) : 0;
  const precision = confusion.tp + confusion.fp > 0 ? confusion.tp / (confusion.tp + confusion.fp) : 0;
  const f1 = precision + sensitivity > 0 ? (2 * precision * sensitivity) / (precision + sensitivity) : 0;

  return (
    <div className="border border-border bg-surface p-4">
      <div className="mb-3 flex flex-wrap items-end justify-between gap-3">
        <div>
          <h3 className="text-sm font-medium">{t("validationTrack")}</h3>
          <p className="text-xs text-muted">
            {t("lastWindow")}: {formatClass(lastGt)} / {formatClass(lastPred)}
          </p>
        </div>
        <div className="font-mono text-sm">
          {t("matchRate")}: <span className="text-ink">{(matchRate * 100).toFixed(1)}%</span>
          <span className="text-muted"> · n={total}</span>
        </div>
      </div>

      <div className="space-y-3">
        <TrackRow title={t("groundTruth")} segments={groundTruth} />
        <TrackRow title={t("aiInference")} segments={predicted} />
      </div>

      <div className="mt-4 grid grid-cols-2 gap-2 sm:grid-cols-4">
        {[
          metric("TP", confusion.tp),
          metric("TN", confusion.tn),
          metric("FP", confusion.fp),
          metric("FN", confusion.fn),
        ].map((cell) => (
          <div key={cell.label} className="border border-border bg-elevated px-3 py-2">
            <div className="text-[10px] uppercase tracking-wider text-muted">{cell.label}</div>
            <div className="font-mono text-lg">{cell.value}</div>
          </div>
        ))}
      </div>

      <div className="mt-3 flex flex-wrap gap-4 font-mono text-xs text-muted">
        <span>F1 {(f1 * 100).toFixed(1)}%</span>
        <span>Sens {(sensitivity * 100).toFixed(1)}%</span>
        <span>Spec {(specificity * 100).toFixed(1)}%</span>
      </div>
    </div>
  );
}

function formatClass(value: string | null): string {
  if (!value) return "—";
  const upper = value.toUpperCase() as PredictedClass | string;
  if (upper === "ARRHYTHMIA") return "ARRHYTHMIA";
  if (upper === "NOISE") return "NOISE";
  if (upper === "NORMAL") return "NORMAL";
  return upper;
}
