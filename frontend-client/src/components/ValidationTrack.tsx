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
      return "bg-[repeating-linear-gradient(90deg,#8a8a8a_0_3px,#1c1c1c_3px_7px)]";
    case "NOISE":
      return "bg-[repeating-linear-gradient(45deg,#4a4a4a_0_2px,#141414_2px_6px)]";
    case "NORMAL":
      return "bg-ink/80";
    default:
      return "bg-elevated";
  }
}

function inkForClass(label: string): "light" | "dark" {
  return classKind(label) === "NORMAL" ? "dark" : "light";
}

function toneForAgreement(match: boolean | null): string {
  if (match === true) return "bg-ink";
  if (match === false) {
    return "bg-[repeating-linear-gradient(-45deg,#f5f5f5_0_1px,#1c1c1c_1px_5px)]";
  }
  return "bg-elevated";
}

function buildClassRuns(segments: Segment[]): Run[] {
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
      tip: formatClass(seg.label),
      tone: toneForClass(seg.label),
      ink: inkForClass(seg.label),
    });
  }
  return runs;
}

function buildAgreementRuns(
  segments: Segment[],
  matchLabel: string,
  mismatchLabel: string,
): Run[] {
  const runs: Run[] = [];
  for (const seg of segments) {
    const key =
      seg.match === true ? "match" : seg.match === false ? "mismatch" : "unknown";
    const last = runs[runs.length - 1];
    if (last && last.key === key) {
      last.count += 1;
      continue;
    }
    runs.push({
      key,
      count: 1,
      mark: seg.match === true ? "=" : seg.match === false ? "≠" : "·",
      tip:
        seg.match === true ? matchLabel : seg.match === false ? mismatchLabel : "—",
      tone: toneForAgreement(seg.match),
      ink: seg.match === true ? "dark" : "light",
    });
  }
  return runs;
}

function TrackRow({ title, runs }: { title: string; runs: Run[] }) {
  return (
    <div className="space-y-1">
      <div className="text-[10px] uppercase tracking-wider text-muted">{title}</div>
      <div className="flex h-7 overflow-hidden border border-border">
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
                  "select-none font-mono text-[11px] font-semibold leading-none",
                  run.ink === "dark" ? "text-bg" : "text-ink",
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

function Swatch({
  className,
  mark,
  label,
  ink,
}: {
  className: string;
  mark: string;
  label: string;
  ink: "light" | "dark";
}) {
  return (
    <span className="inline-flex items-center gap-1.5 text-[10px] uppercase tracking-wider text-muted">
      <span
        className={cn(
          "inline-flex h-4 w-6 items-center justify-center border border-border font-mono text-[10px] font-semibold",
          className,
          ink === "dark" ? "text-bg" : "text-ink",
        )}
        aria-hidden
      >
        {mark}
      </span>
      {label}
    </span>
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

  const agreementSegments =
    groundTruth.length > 0
      ? groundTruth.map((seg, i) => ({
          label: predicted[i]?.label ?? seg.label,
          match: seg.match ?? predicted[i]?.match ?? null,
        }))
      : [];

  const gtRuns = buildClassRuns(groundTruth);
  const aiRuns = buildClassRuns(predicted);
  const agreementRuns = buildAgreementRuns(
    agreementSegments,
    t("segmentMatch"),
    t("segmentMismatch"),
  );

  return (
    <div className="border border-border bg-surface p-4">
      <div className="mb-3 flex flex-wrap items-end justify-between gap-3">
        <div>
          <h3 className="text-sm font-medium">{t("validationTrack")}</h3>
          <p className="text-xs text-muted">
            {t("lastWindow")}:{" "}
            <span className="font-mono text-ink">
              {lastGt ? `${classMark(lastGt)} ${formatClass(lastGt)}` : "—"} →{" "}
              {lastPred ? `${classMark(lastPred)} ${formatClass(lastPred)}` : "—"}
            </span>
            {lastMatch !== null ? (
              <span className={cn("ml-2 font-mono", lastMatch ? "text-ink" : "text-muted")}>
                {lastMatch ? `= ${t("segmentMatch")}` : `≠ ${t("segmentMismatch")}`}
              </span>
            ) : null}
          </p>
        </div>
        <div className="font-mono text-sm">
          {t("matchRate")}: <span className="text-ink">{(matchRate * 100).toFixed(1)}%</span>
          <span className="text-muted"> · n={total}</span>
        </div>
      </div>

      <div className="mb-3 flex flex-wrap gap-x-4 gap-y-2">
        <Swatch
          className={toneForClass("NORMAL")}
          mark="N"
          label={t("classNormal")}
          ink="dark"
        />
        <Swatch
          className={toneForClass("ARRHYTHMIA")}
          mark="A"
          label={t("classArrhythmia")}
          ink="light"
        />
        <Swatch className={toneForClass("NOISE")} mark="S" label={t("classNoise")} ink="light" />
        <Swatch
          className={toneForAgreement(true)}
          mark="="
          label={t("segmentMatch")}
          ink="dark"
        />
        <Swatch
          className={toneForAgreement(false)}
          mark="≠"
          label={t("segmentMismatch")}
          ink="light"
        />
      </div>

      <div className="space-y-2">
        <TrackRow title={t("groundTruth")} runs={gtRuns} />
        <TrackRow title={t("agreementTrack")} runs={agreementRuns} />
        <TrackRow title={t("aiInference")} runs={aiRuns} />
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

function normalizeForCompare(value: string): string {
  const upper = value.toUpperCase();
  if (upper === "AFIB") return "ARRHYTHMIA";
  if (upper.includes("NOISE")) return "NOISE";
  return upper;
}

function formatClass(value: string | null): string {
  if (!value) return "—";
  const upper = value.toUpperCase() as PredictedClass | string;
  if (upper === "AFIB") return "ARRHYTHMIA";
  if (upper === "UNRELIABLE_NOISE") return "NOISE*";
  if (upper === "ARRHYTHMIA" || upper === "NOISE" || upper === "NORMAL") return upper;
  return upper;
}
