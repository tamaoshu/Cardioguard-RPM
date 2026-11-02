import { useEffect, useRef } from "react";
import { FS, WINDOW_SECONDS } from "../types";
import { useI18n } from "../i18n/I18nContext";

interface Props {
  raw: number[];
  filtered: number[];
}

const Y_MIN = -3;
const Y_MAX = 3;

export function WaveformCanvas({ raw, filtered }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const rawRef = useRef(raw);
  const filteredRef = useRef(filtered);
  const { t } = useI18n();
  const waitingLabel = t("ecgWaiting");

  useEffect(() => {
    rawRef.current = raw;
    filteredRef.current = filtered;
  }, [raw, filtered]);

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
      const dpr = window.devicePixelRatio || 1;
      const cssW = Math.max(1, parent.clientWidth);
      const cssH = 320;
      if (canvas.width !== Math.floor(cssW * dpr) || canvas.height !== Math.floor(cssH * dpr)) {
        canvas.width = Math.floor(cssW * dpr);
        canvas.height = Math.floor(cssH * dpr);
        canvas.style.width = `${cssW}px`;
        canvas.style.height = `${cssH}px`;
      }

      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const w = cssW;
      const h = cssH;
      const padL = 40;
      const padR = 12;
      const padT = 16;
      const padB = 24;
      const plotW = Math.max(1, w - padL - padR);
      const plotH = Math.max(1, h - padT - padB);
      const yRange = Y_MAX - Y_MIN;
      const yAt = (z: number) => padT + ((Y_MAX - z) / yRange) * plotH;
      const xAt = (sec: number) => padL + (sec / WINDOW_SECONDS) * plotW;

      ctx.fillStyle = "#0A0A0A";
      ctx.fillRect(0, 0, w, h);

      ctx.strokeStyle = "#1C1C1C";
      ctx.lineWidth = 1;
      for (let s = 0; s <= WINDOW_SECONDS; s++) {
        const x = xAt(s);
        ctx.beginPath();
        ctx.moveTo(x, padT);
        ctx.lineTo(x, padT + plotH);
        ctx.stroke();
      }
      for (let z = Y_MIN; z <= Y_MAX; z++) {
        const y = yAt(z);
        ctx.beginPath();
        ctx.moveTo(padL, y);
        ctx.lineTo(padL + plotW, y);
        ctx.stroke();
      }

      ctx.strokeStyle = "#4A4A4A";
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(padL, yAt(0));
      ctx.lineTo(padL + plotW, yAt(0));
      ctx.stroke();
      ctx.setLineDash([]);

      const paintTrace = (samples: number[], color: string, width: number) => {
        if (samples.length < 2) return;
        const start = Math.max(0, samples.length - FS * WINDOW_SECONDS);
        ctx.strokeStyle = color;
        ctx.lineWidth = width;
        ctx.beginPath();
        for (let i = start; i < samples.length; i++) {
          const sec = (i - start) / FS;
          const x = xAt(sec);
          const y = yAt(Math.max(Y_MIN, Math.min(Y_MAX, samples[i] ?? 0)));
          if (i === start) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      };

      ctx.save();
      ctx.beginPath();
      ctx.rect(padL, padT, plotW, plotH);
      ctx.clip();
      paintTrace(samplesRaw, "#5C5C5C", 1);
      paintTrace(samplesFiltered, "#FFFFFF", 1.5);
      ctx.restore();

      if (samplesFiltered.length < 2 && samplesRaw.length < 2) {
        ctx.fillStyle = "#8A8A8A";
        ctx.font = "14px IBM Plex Sans, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(waitingLabel, w / 2, h / 2);
      }

      ctx.fillStyle = "#8A8A8A";
      ctx.font = "11px IBM Plex Sans, sans-serif";
      ctx.textAlign = "center";
      for (let s = 0; s <= WINDOW_SECONDS; s += 2) {
        ctx.fillText(`${s}s`, xAt(s), h - 6);
      }
      ctx.textAlign = "right";
      for (const z of [-2, 0, 2]) {
        ctx.fillText(String(z), padL - 6, yAt(z) + 3);
      }

      raf = requestAnimationFrame(draw);
    };

    raf = requestAnimationFrame(draw);
    return () => {
      alive = false;
      cancelAnimationFrame(raf);
    };
  }, [waitingLabel]);

  return (
    <div className="w-full border border-border bg-bg">
      <div className="flex items-center justify-between border-b border-border px-3 py-2">
        <span className="text-xs font-medium tracking-wide text-ink">{t("oscilloscope")}</span>
        <div className="flex items-center gap-4 font-mono text-[10px] text-muted">
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-px w-4 bg-wave-raw" />
            {t("traceRaw")}
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-px w-4 bg-wave-filtered" />
            {t("traceFiltered")}
          </span>
        </div>
      </div>
      <canvas ref={canvasRef} className="block w-full" aria-label="Waveform" />
    </div>
  );
}
