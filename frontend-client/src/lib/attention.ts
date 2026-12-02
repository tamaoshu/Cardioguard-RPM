import { ATTENTION_TIME_STRIDE, FS, WINDOW_SECONDS } from "../types";

const TARGET_LEN = FS * WINDOW_SECONDS;


export function upsampleAttention(
  weights: number[] | null | undefined,
  targetLen = TARGET_LEN,
  stride = ATTENTION_TIME_STRIDE,
): number[] | null {
  if (!weights || weights.length === 0) return null;
  if (weights.length === targetLen) return weights.slice();

  const srcLen = weights.length;
  const outLen = targetLen > 0 ? targetLen : Math.round(srcLen * stride);
  const out = new Array<number>(outLen).fill(0);
  if (srcLen === 1) {
    out.fill(weights[0] ?? 0);
    return out;
  }

  for (let i = 0; i < outLen; i++) {
    // Map output sample into [0, srcLen - 1] continuously.
    const srcPos = ((i + 0.5) / outLen) * srcLen - 0.5;
    const lo = Math.max(0, Math.min(srcLen - 2, Math.floor(srcPos)));
    const hi = lo + 1;
    const t = Math.max(0, Math.min(1, srcPos - lo));
    const a = weights[lo] ?? 0;
    const b = weights[hi] ?? a;
    out[i] = a + (b - a) * t;
  }
  return out;
}

export interface AttentionSnapshot {
  /** Upsampled or raw weights (UI upsamples if needed). */
  weights: number[];
  /** Exclusive end index in the cumulative telemetry sample stream. */
  endSampleIndex: number;
  timestampMs: number;
}

/**
 * Align a latched attention window to the currently visible ring.
 * Returns per-visible-sample weights (0 where the window has scrolled away).
 */
export function alignAttentionToView(
  snapshot: AttentionSnapshot | null | undefined,
  samplesReceived: number,
  viewLen: number,
): number[] | null {
  if (!snapshot || snapshot.weights.length === 0 || viewLen < 2) return null;
  const weights = upsampleAttention(snapshot.weights);
  if (!weights) return null;

  const viewStart = samplesReceived - viewLen;
  const attnStart = snapshot.endSampleIndex - weights.length;
  const out = new Array<number>(viewLen).fill(0);
  for (let i = 0; i < viewLen; i++) {
    const abs = viewStart + i;
    const idx = abs - attnStart;
    if (idx >= 0 && idx < weights.length) {
      out[i] = weights[idx] ?? 0;
    }
  }
  return out;
}
