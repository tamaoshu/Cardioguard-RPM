import { useEffect, useRef } from "react";
import { FS, RING_CAPACITY, WINDOW_SECONDS } from "../types";
import { useI18n } from "../i18n/I18nContext";
import { CANVAS_PALETTES, useTheme } from "../hooks/useTheme";
import {
  alignAttentionToView,
  type AttentionSnapshot,
} from "../lib/attention";
import { cn } from "../lib/cn";

interface Props {
  raw: number[];
  filtered: number[];
  attentionSnapshot?: AttentionSnapshot | null;
  samplesReceived: number;
  showFiltered: boolean;
  showAttention: boolean;
  /** false — модель не повертає ваги уваги: перемикач приховано. */
  attentionAvailable?: boolean;
  onToggleFiltered: (next: boolean) => void;
  onToggleAttention: (next: boolean) => void;
}

const ECG_H = 310;
const ATTN_H = 94;
const GAP = 8;
const Y_EMA = 0.12;
const MIN_Y_SPAN = 0.9;

function visibleExtent(samples: number[]): { min: number; max: number } | null {
  if (samples.length < 2) return null;
  const start = Math.max(0, samples.length - FS * WINDOW_SECONDS);
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  for (let i = start; i < samples.length; i++) {
    const v = samples[i];
    if (v == null || !Number.isFinite(v)) continue;
    if (v < min) min = v;
    if (v > max) max = v;
  }
  if (!Number.isFinite(min) || !Number.isFinite(max)) return null;
  return { min, max };
}

function niceTicks(yMin: number, yMax: number): number[] {
  const mid = 0;
  const span = yMax - yMin;
  const step = span > 3 ? 1 : span > 1.5 ? 0.5 : 0.25;
  const ticks: number[] = [];
  const start = Math.ceil(yMin / step) * step;
  for (let z = start; z <= yMax + 1e-9; z += step) {
    ticks.push(Math.round(z * 1000) / 1000);
  }
  if (!ticks.includes(mid) && mid >= yMin && mid <= yMax) {
    ticks.push(mid);
    ticks.sort((a, b) => a - b);
  }
  return ticks.length > 0 ? ticks : [yMin, mid, yMax];
}

export function WaveformCanvas({
  raw,
  filtered,
  attentionSnapshot,
  samplesReceived,
  showFiltered,
  showAttention,
  attentionAvailable = true,
  onToggleFiltered,
  onToggleAttention,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const rawRef = useRef(raw);
  const filteredRef = useRef(filtered);
  const attnSnapRef = useRef(attentionSnapshot);
  const samplesReceivedRef = useRef(samplesReceived);
  const showFilteredRef = useRef(showFiltered);
  const showAttentionRef = useRef(showAttention);
  const yRangeRef = useRef<{ min: number; max: number }>({ min: -2, max: 2 });
  const { theme } = useTheme();
  const themeRef = useRef(theme);
  const { t } = useI18n();
  const waitingLabel = t("ecgWaiting");
  const attnLabel = t("attentionStripLabel");
  const attnEmptyLabel = t("attentionStripEmpty");
  const attnLowLabel = t("attentionLow");
  const attnHighLabel = t("attentionHigh");
  const secUnit = t("unitSecShort");

  useEffect(() => {
    themeRef.current = theme;
  }, [theme]);

  useEffect(() => {
    rawRef.current = raw;
    filteredRef.current = filtered;
    attnSnapRef.current = attentionSnapshot;
    samplesReceivedRef.current = samplesReceived;
    showFilteredRef.current = showFiltered;
    showAttentionRef.current = showAttention;
  }, [
    raw,
    filtered,
    attentionSnapshot,
    samplesReceived,
    showFiltered,
    showAttention,
  ]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const parent = canvas.parentElement;
    if (!parent) return;

    let raf = 0;
    let alive = true;

    const draw = () => {
      if (!alive) return;
      const samplesRaw = rawRef.current;
      const samplesFiltered = filteredRef.current;
      const drawFiltered = showFilteredRef.current;
      const drawAttention = showAttentionRef.current;
      const viewLen = Math.min(
        RING_CAPACITY,
        Math.max(samplesRaw.length, samplesFiltered.length),
      );
      const aligned = drawAttention
        ? alignAttentionToView(
          attnSnapRef.current,
          samplesReceivedRef.current,
          viewLen > 0 ? viewLen : RING_CAPACITY,
        )
        : null;

      const extents: Array<{ min: number; max: number }> = [];
      const extRaw = visibleExtent(samplesRaw);
      if (extRaw) extents.push(extRaw);
      if (drawFiltered) {
        const extF = visibleExtent(samplesFiltered);
        if (extF) extents.push(extF);
      }
      if (extents.length > 0) {
        let lo = Math.min(...extents.map((e) => e.min));
        let hi = Math.max(...extents.map((e) => e.max));
        const pad = Math.max(0.12, (hi - lo) * 0.18);
        lo -= pad;
        hi += pad;
        if (hi - lo < MIN_Y_SPAN) {
          const mid = (hi + lo) / 2;
          lo = mid - MIN_Y_SPAN / 2;
          hi = mid + MIN_Y_SPAN / 2;
        }
        const prev = yRangeRef.current;
        yRangeRef.current = {
          min: prev.min + (lo - prev.min) * Y_EMA,
          max: prev.max + (hi - prev.max) * Y_EMA,
        };
      }
      const yMin = yRangeRef.current.min;
      const yMax = yRangeRef.current.max;
      const ySpan = Math.max(1e-6, yMax - yMin);

      const dpr = window.devicePixelRatio || 1;
      const cssW = Math.max(1, parent.clientWidth);
      const cssH = drawAttention ? ECG_H + GAP + ATTN_H : ECG_H;
      if (
        canvas.width !== Math.floor(cssW * dpr) ||
        canvas.height !== Math.floor(cssH * dpr)
      ) {
        canvas.width = Math.floor(cssW * dpr);
        canvas.height = Math.floor(cssH * dpr);
        canvas.style.width = `${cssW}px`;
        canvas.style.height = `${cssH}px`;
      }

      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const w = cssW;
      const palette = CANVAS_PALETTES[themeRef.current].waveform;
      const padL = 60;
      const padR = 18;
      const padT = 16;
      const padB = 32;
      const plotW = Math.max(1, w - padL - padR);
      const ecgPlotH = Math.max(1, ECG_H - padT - padB);
      const yAt = (z: number) => padT + ((yMax - z) / ySpan) * ecgPlotH;
      const xAt = (sec: number) => padL + (sec / WINDOW_SECONDS) * plotW;

      ctx.fillStyle = palette.bg;
      ctx.fillRect(0, 0, w, cssH);

      ctx.strokeStyle = palette.grid;
      ctx.lineWidth = 1;
      for (let s = 0; s <= WINDOW_SECONDS; s++) {
        const x = xAt(s);
        ctx.beginPath();
        ctx.moveTo(x, padT);
        ctx.lineTo(x, padT + ecgPlotH);
        ctx.stroke();
      }
      const ticks = niceTicks(yMin, yMax);
      for (const z of ticks) {
        const y = yAt(z);
        ctx.beginPath();
        ctx.moveTo(padL, y);
        ctx.lineTo(padL + plotW, y);
        ctx.stroke();
      }

      if (0 >= yMin && 0 <= yMax) {
        ctx.strokeStyle = palette.zeroLine;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(padL, yAt(0));
        ctx.lineTo(padL + plotW, yAt(0));
        ctx.stroke();
        ctx.setLineDash([]);
      }

      const paintTrace = (samples: number[], color: string, width: number) => {
        if (samples.length < 2) return;
        const start = Math.max(0, samples.length - FS * WINDOW_SECONDS);
        ctx.strokeStyle = color;
        ctx.lineWidth = width;
        ctx.lineJoin = "round";
        ctx.lineCap = "round";
        ctx.beginPath();
        for (let i = start; i < samples.length; i++) {
          const sec = (i - start) / FS;
          const x = xAt(sec);
          const y = yAt(samples[i] ?? 0);
          if (i === start) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      };

      ctx.save();
      ctx.beginPath();
      ctx.rect(padL, padT, plotW, ecgPlotH);
      ctx.clip();
      paintTrace(samplesRaw, palette.rawTrace, 1.25);
      if (drawFiltered) paintTrace(samplesFiltered, palette.filteredTrace, 2);
      ctx.restore();

      if (samplesFiltered.length < 2 && samplesRaw.length < 2) {
        ctx.fillStyle = palette.label;
        ctx.font = "18px IBM Plex Sans, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(waitingLabel, w / 2, ECG_H / 2);
      }

      ctx.fillStyle = palette.label;
      ctx.font = "500 15px IBM Plex Mono, monospace";
      ctx.textAlign = "center";
      for (let s = 0; s <= WINDOW_SECONDS; s += 2) {
        ctx.fillText(`${s}${secUnit}`, xAt(s), ECG_H - 9);
      }
      ctx.textAlign = "right";
      for (const z of ticks) {
        if (z < yMin - 1e-6 || z > yMax + 1e-6) continue;
        const label =
          Math.abs(z) >= 10 || Math.abs(z) < 0.05
            ? z.toFixed(0)
            : z.toFixed(1);
        ctx.fillText(label, padL - 8, yAt(z) + 5);
      }

      if (drawAttention) {
        const top = ECG_H + GAP;
        const stripPadT = 26;
        const stripPadB = 18;
        const stripH = Math.max(1, ATTN_H - stripPadT - stripPadB);

        ctx.fillStyle = palette.bg;
        ctx.fillRect(0, top, w, ATTN_H);

        ctx.strokeStyle = palette.grid;
        ctx.beginPath();
        ctx.moveTo(0, top);
        ctx.lineTo(w, top);
        ctx.stroke();

        ctx.fillStyle = palette.label;
        ctx.font = "500 14.5px IBM Plex Sans, sans-serif";
        ctx.textAlign = "left";
        ctx.textBaseline = "top";
        let title = attnLabel;
        const snap = attnSnapRef.current;
        if (snap?.timestampMs) {
          const ageSec = Math.max(0, (Date.now() - snap.timestampMs) / 1000);
          title = `${attnLabel} · ${ageSec.toFixed(1)}${secUnit}`;
        }
        ctx.fillText(title, padL, top + 4);
        ctx.textAlign = "right";
        ctx.fillText(`${attnLowLabel} → ${attnHighLabel}`, padL + plotW, top + 4);

        ctx.strokeStyle = palette.grid;
        for (let s = 0; s <= WINDOW_SECONDS; s++) {
          const x = xAt(s);
          ctx.beginPath();
          ctx.moveTo(x, top + stripPadT);
          ctx.lineTo(x, top + stripPadT + stripH);
          ctx.stroke();
        }

        const stripBase = top + stripPadT + stripH;
        let maxW = 0;
        if (aligned) {
          for (let i = 0; i < aligned.length; i++) {
            maxW = Math.max(maxW, aligned[i] ?? 0);
          }
        }

        ctx.save();
        ctx.beginPath();
        ctx.rect(padL, top + stripPadT, plotW, stripH);
        ctx.clip();

        if (aligned && maxW > 1e-12) {
          ctx.beginPath();
          ctx.moveTo(padL, stripBase);
          for (let i = 0; i < aligned.length; i++) {
            const sec = (i / Math.max(1, aligned.length - 1)) * WINDOW_SECONDS;
            const a = (aligned[i] ?? 0) / maxW;
            const y = stripBase - a * stripH;
            const x = xAt(sec);
            ctx.lineTo(x, y);
          }
          ctx.lineTo(padL + plotW, stripBase);
          ctx.closePath();
          const grad = ctx.createLinearGradient(0, top + stripPadT, 0, stripBase);
          grad.addColorStop(0, palette.attnGradTop);
          grad.addColorStop(1, palette.attnGradBottom);
          ctx.fillStyle = grad;
          ctx.fill();

          ctx.strokeStyle = palette.attnStroke;
          ctx.lineWidth = 1.6;
          ctx.lineJoin = "round";
          ctx.lineCap = "round";
          ctx.beginPath();
          for (let i = 0; i < aligned.length; i++) {
            const sec = (i / Math.max(1, aligned.length - 1)) * WINDOW_SECONDS;
            const a = (aligned[i] ?? 0) / maxW;
            const y = stripBase - a * stripH;
            const x = xAt(sec);
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          }
          ctx.stroke();
        } else {
          ctx.fillStyle = palette.emptyText;
          ctx.font = "15px IBM Plex Sans, sans-serif";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(
            attnEmptyLabel,
            padL + plotW / 2,
            top + stripPadT + stripH / 2,
          );
        }
        ctx.restore();

        ctx.strokeStyle = palette.attnSeparator;
        ctx.beginPath();
        ctx.moveTo(padL, stripBase);
        ctx.lineTo(padL + plotW, stripBase);
        ctx.stroke();
      }

      raf = requestAnimationFrame(draw);
    };

    raf = requestAnimationFrame(draw);
    return () => {
      alive = false;
      cancelAnimationFrame(raf);
    };
  }, [
    waitingLabel,
    attnLabel,
    attnEmptyLabel,
    attnLowLabel,
    attnHighLabel,
    secUnit,
  ]);

  return (
    <div className="w-full border border-border bg-bg">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border px-4 py-3">
        <span className="text-lg font-semibold tracking-wide text-ink">
          {t("oscilloscope")}
        </span>
        <div className="flex flex-wrap items-center gap-4 font-mono text-sm text-muted">
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-0.5 w-5 bg-wave-raw" />
            {t("traceRaw")}
          </span>
          <label className="inline-flex cursor-pointer items-center gap-1.5">
            <input
              type="checkbox"
              className="h-4 w-4 accent-ink"
              checked={showFiltered}
              onChange={(e) => onToggleFiltered(e.target.checked)}
            />
            <span className="inline-block h-0.5 w-5 bg-wave-filtered" />
            {t("traceFiltered")}
          </label>
          {attentionAvailable && (
            <label className="inline-flex cursor-pointer items-center gap-1.5">
              <input
                type="checkbox"
                className="h-4 w-4 accent-ink"
                checked={showAttention}
                onChange={(e) => onToggleAttention(e.target.checked)}
              />
              <span
                className={cn("inline-block h-3 w-4 rounded-sm")}
                style={{ background: "rgba(232, 93, 4, 0.55)" }}
              />
              {t("traceAttention")}
            </label>
          )}
        </div>
      </div>
      <canvas ref={canvasRef} className="block w-full" aria-label={t("oscilloscope")} />
    </div>
  );
}
