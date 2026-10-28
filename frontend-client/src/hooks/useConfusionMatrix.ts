import { useCallback, useMemo, useState } from "react";
import type { ConfusionCounts } from "../types";

const empty: ConfusionCounts = { tp: 0, tn: 0, fp: 0, fn: 0 };

function normalizeClass(label: string | null | undefined): string | null {
  if (!label) return null;
  const upper = label.toUpperCase();
  if (upper === "AFIB") return "ARRHYTHMIA";
  return upper;
}

export function useConfusionMatrix() {
  const [counts, setCounts] = useState<ConfusionCounts>(empty);

  const push = useCallback((gt: string | null | undefined, pred: string | null | undefined) => {
    const g = normalizeClass(gt);
    const p = normalizeClass(pred);
    if (!g || !p || g === "NOISE" || p === "NOISE") return;

    const gtPos = g === "ARRHYTHMIA";
    const predPos = p === "ARRHYTHMIA";

    setCounts((prev) => {
      if (gtPos && predPos) return { ...prev, tp: prev.tp + 1 };
      if (!gtPos && !predPos) return { ...prev, tn: prev.tn + 1 };
      if (!gtPos && predPos) return { ...prev, fp: prev.fp + 1 };
      return { ...prev, fn: prev.fn + 1 };
    });
  }, []);

  const reset = useCallback(() => setCounts(empty), []);

  const matchRate = useMemo(() => {
    const total = counts.tp + counts.tn + counts.fp + counts.fn;
    if (total === 0) return 0;
    return (counts.tp + counts.tn) / total;
  }, [counts]);

  return { counts, matchRate, push, reset };
}
