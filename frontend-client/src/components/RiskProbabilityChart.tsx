import { useEffect, useRef } from "react";
import { useI18n } from "../i18n/I18nContext";

interface Point {
  t: number;
  p: number;
}

interface Props {
  series: Point[];
  threshold: number;
}

export function RiskProbabilityChart({ series, threshold }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const { t } = useI18n();

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const parent = canvas.parentElement;
    if (!parent) return;

    const dpr = window.devicePixelRatio || 1;
    const cssW = Math.max(1, parent.clientWidth);
    const cssH = 120;
    canvas.width = Math.floor(cssW * dpr);
    canvas.height = Math.floor(cssH * dpr);
    canvas.style.width = `${cssW}px`;
    canvas.style.height = `${cssH}px`;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const pad = { l: 28, r: 8, t: 10, b: 18 };
    const plotW = cssW - pad.l - pad.r;
    const plotH = cssH - pad.t - pad.b;

    ctx.fillStyle = "#141414";
    ctx.fillRect(0, 0, cssW, cssH);

    ctx.strokeStyle = "#2A2A2A";
    ctx.strokeRect(pad.l, pad.t, plotW, plotH);

    const yAt = (v: number) => pad.t + (1 - v) * plotH;

    ctx.strokeStyle = "#8A8A8A";
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(pad.l, yAt(threshold));
    ctx.lineTo(pad.l + plotW, yAt(threshold));
    ctx.stroke();
    ctx.setLineDash([]);

    if (series.length >= 2) {
      const t0 = series[0]?.t ?? 0;
      const t1 = series[series.length - 1]?.t ?? 1;
      const span = Math.max(1, t1 - t0);
      ctx.strokeStyle = "#FFFFFF";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      series.forEach((pt, i) => {
        const x = pad.l + ((pt.t - t0) / span) * plotW;
        const y = yAt(Math.max(0, Math.min(1, pt.p)));
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }

    ctx.fillStyle = "#8A8A8A";
    ctx.font = "10px IBM Plex Mono, monospace";
    ctx.textAlign = "right";
    ctx.fillText("1", pad.l - 4, pad.t + 8);
    ctx.fillText("0", pad.l - 4, pad.t + plotH);
    ctx.textAlign = "left";
    ctx.fillText(`τ=${threshold.toFixed(2)}`, pad.l + 4, yAt(threshold) - 4);
  }, [series, threshold]);

  return (
    <div className="border border-border bg-surface p-4">
      <h3 className="mb-2 text-sm font-medium">{t("riskTrajectory")}</h3>
      <canvas ref={canvasRef} className="block w-full" aria-label="p arrhythmia trajectory" />
    </div>
  );
}
