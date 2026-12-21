import type { ConfusionCounts, PredictedClass } from "../types";
import { useI18n } from "../i18n/I18nContext";
import { formatClassLabel, type TranslateFn } from "../i18n/formatters";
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
  probabilities?: Partial<Record<PredictedClass, number>> | null;
}

type ClassKind = "NORMAL" | "ARRHYTHMIA" | "NOISE" | "OTHER";

interface Run {
  key: string;
  count: number;
  mark: string;
  tip: string;
  tone: string;
  ink: "light" | "dark";
}

function classKind(label: string): ClassKind {
  const upper = label.toUpperCase();
  if (upper === "ARRHYTHMIA" || upper === "AFIB") return "ARRHYTHMIA";
  if (upper === "NOISE" || upper.includes("NOISE") || upper === "UNRELIABLE_NOISE") {
    return "NOISE";
  }
  if (upper === "NORMAL") return "NORMAL";
  return "OTHER";
}

function classMark(label: string): string {
  switch (classKind(label)) {
    case "ARRHYTHMIA":
      return "A";
    case "NOISE":
      return "S";
    case "NORMAL":
      return "N";
    default:
      return "?";
  }
}

function toneForClass(label: string): string {
  switch (classKind(label)) {
    case "ARRHYTHMIA":
      return "bg-[repeating-linear-gradient(90deg,var(--color-muted)_0_3px,var(--color-elevated)_3px_7px)]";
    case "NOISE":
      return "bg-[repeating-linear-gradient(45deg,var(--color-dim)_0_2px,var(--color-surface)_2px_6px)]";
    case "NORMAL":
      return "bg-ink/80";
    default:
      return "bg-elevated";
  }
}

function inkForClass(label: string): "light" | "dark" {
  return classKind(label) === "NORMAL" ? "dark" : "light";
}

function buildClassRuns(segments: Segment[], t: TranslateFn): Run[] {
  const runs: Run[] = [];
  for (const seg of segments) {
    const key = classKind(seg.label);
    const last = runs[runs.length - 1];
    if (last && last.key === key) {
      last.count += 1;
      continue;
    }
    runs.push({
      key,
      count: 1,
      mark: classMark(seg.label),
      tip: formatClassLabel(seg.label, t),
      tone: toneForClass(seg.label),
      ink: inkForClass(seg.label),
    });
  }
  return runs;
}

function TrackRow({ title, runs }: { title: string; runs: Run[] }) {
  return (
    <div className="space-y-1">
      <div className="text-sm font-medium uppercase tracking-wider text-muted">{title}</div>
      <div className="flex h-9 overflow-hidden border border-border">
        {runs.length === 0 ? (
          <div className="flex-1 bg-elevated" />
        ) : (
          runs.map((run, idx) => (
            <div
              key={`${title}-${idx}-${run.key}`}
              className={cn(
                "flex min-w-0 items-center justify-center border-r border-border/60 last:border-r-0",
                run.tone,
              )}
              style={{ flexGrow: run.count, flexBasis: 0 }}
              title={`${run.tip} ×${run.count}`}
            >
              <span
                className={cn(
                  "select-none font-mono text-sm font-semibold leading-none",
                  run.ink === "dark" ? "text-bg" : "bg-bg/85 px-1 py-0.5 text-ink",
                )}
              >
                {run.mark}
              </span>
            </div>
          ))
        )}
      </div>
    </div>
  );
}

function ClassCard({
  title,
  label,
  accent,
  footer,
  t,
}: {
  title: string;
  label: string | null;
  accent?: boolean;
  footer?: string | null;
  t: TranslateFn;
}) {
  const display = label ? formatClassLabel(label, t) : "—";
  const mark = label ? classMark(label) : "·";
  return (
    <div
      className={cn(
        "min-w-0 flex-1 border border-border bg-elevated px-3.5 py-3.5",
        accent ? "ring-1 ring-ink/30" : null,
      )}
    >
      <div className="text-sm font-medium uppercase tracking-wider text-muted">{title}</div>
      <div className="mt-1 flex items-baseline gap-2">
        <span className="font-mono text-3xl font-semibold text-ink">{mark}</span>
        <span className="truncate font-mono text-lg font-medium text-ink">{display}</span>
      </div>
      {footer ? <div className="mt-2 font-mono text-sm text-muted">{footer}</div> : null}
    </div>
  );
}

function formatProbs(
  probabilities: Partial<Record<PredictedClass, number>> | null | undefined,
): string | null {
  if (!probabilities) return null;
  const entries: Array<[string, number]> = [
    ["N", probabilities.NORMAL ?? 0],
    ["A", probabilities.ARRHYTHMIA ?? 0],
    ["S", probabilities.NOISE ?? 0],
  ];
  return entries.map(([k, v]) => `${k} ${(v * 100).toFixed(0)}%`).join(" · ");
}

export function ValidationTrack({
  groundTruth,
  predicted,
  confusion,
  matchRate,
  lastGt,
  lastPred,
  probabilities,
}: Props) {
  const { t } = useI18n();
  const total = confusion.tp + confusion.tn + confusion.fp + confusion.fn;
  const sensitivity =
    confusion.tp + confusion.fn > 0 ? confusion.tp / (confusion.tp + confusion.fn) : 0;
  const specificity =
    confusion.tn + confusion.fp > 0 ? confusion.tn / (confusion.tn + confusion.fp) : 0;
  const precision =
    confusion.tp + confusion.fp > 0 ? confusion.tp / (confusion.tp + confusion.fp) : 0;
  const f1 =
    precision + sensitivity > 0 ? (2 * precision * sensitivity) / (precision + sensitivity) : 0;

  const lastMatch =
    lastGt && lastPred
      ? normalizeForCompare(lastGt) === normalizeForCompare(lastPred)
      : null;

  const gtRuns = buildClassRuns(groundTruth, t);
  const aiRuns = buildClassRuns(predicted, t);
  const probsLine = formatProbs(probabilities);

  return (
    <div className="border border-border bg-surface p-5">
      <div className="mb-3 flex flex-wrap items-end justify-between gap-3">
        <div>
          <h3 className="text-lg font-semibold">{t("validationTrack")}</h3>
          <p className="text-base text-muted">
            {t("matchRate")}:{" "}
            <span className="font-mono text-ink">{(matchRate * 100).toFixed(1)}%</span>
            <span className="text-muted"> · n={total}</span>
          </p>
        </div>
        <div className="flex flex-wrap gap-3 text-sm font-medium uppercase tracking-wider text-muted">
          <span>N {t("classNormal")}</span>
          <span>A {t("classArrhythmia")}</span>
          <span>S {t("classNoise")}</span>
        </div>
      </div>

      <div className="mb-3 flex flex-wrap items-stretch gap-2">
        <ClassCard title={t("groundTruth")} label={lastGt} t={t} />
        <div className="flex w-10 shrink-0 items-center justify-center font-mono text-2xl text-muted">
          {lastMatch === true ? "=" : lastMatch === false ? "≠" : "·"}
        </div>
        <ClassCard
          title={t("aiInference")}
          label={lastPred}
          accent
          footer={probsLine}
          t={t}
        />
      </div>

      <div className="space-y-2">
        <TrackRow title={t("groundTruth")} runs={gtRuns} />
        <TrackRow title={t("aiInference")} runs={aiRuns} />
      </div>

      <details className="mt-3 border border-border bg-elevated px-3.5 py-2.5">
        <summary className="cursor-pointer text-base font-medium text-muted">{t("sessionDetails")}</summary>
        <div className="mt-2 flex flex-wrap gap-3 font-mono text-base text-muted">
          <span>TP {confusion.tp}</span>
          <span>TN {confusion.tn}</span>
          <span>FP {confusion.fp}</span>
          <span>FN {confusion.fn}</span>
          <span>F1 {(f1 * 100).toFixed(1)}%</span>
          <span>{t("metricSens")} {(sensitivity * 100).toFixed(1)}%</span>
          <span>{t("metricSpec")} {(specificity * 100).toFixed(1)}%</span>
        </div>
      </details>
    </div>
  );
}

function normalizeForCompare(value: string): string {
  const upper = value.toUpperCase();
  if (upper === "AFIB") return "ARRHYTHMIA";
  if (upper.includes("NOISE")) return "NOISE";
  return upper;
}
