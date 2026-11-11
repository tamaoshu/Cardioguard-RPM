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
  const containerRef = useRef<HTMLDivElement>(null);
  const seriesRef = useRef(series);
  const thresholdRef = useRef(threshold);
  const drawRef = useRef<() => void>(() => undefined);
  const { t } = useI18n();

  useEffect(() => {
    seriesRef.current = series;
    thresholdRef.current = threshold;
    drawRef.current();
  }, [series, threshold]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    let raf = 0;
    let alive = true;

    const draw = () => {
      if (!alive) return;
      const points = seriesRef.current;
      const tau = thresholdRef.current;
      const dpr = window.devicePixelRatio || 1;
      const cssW = Math.max(1, Math.floor(container.clientWidth));
      const cssH = 120;
      if (canvas.width !== Math.floor(cssW * dpr) || canvas.height !== Math.floor(cssH * dpr)) {
        canvas.width = Math.floor(cssW * dpr);
        canvas.height = Math.floor(cssH * dpr);
        canvas.style.width = `${cssW}px`;
        canvas.style.height = `${cssH}px`;
      }

      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const pad = { l: 28, r: 8, t: 10, b: 18 };
      const plotW = Math.max(1, cssW - pad.l - pad.r);
      const plotH = Math.max(1, cssH - pad.t - pad.b);

      ctx.fillStyle = "#141414";
      ctx.fillRect(0, 0, cssW, cssH);

      ctx.strokeStyle = "#2A2A2A";
      ctx.strokeRect(pad.l, pad.t, plotW, plotH);

      const yAt = (v: number) => pad.t + (1 - Math.max(0, Math.min(1, v))) * plotH;
      const clampedTau = Math.max(0, Math.min(1, tau));

      ctx.strokeStyle = "#8A8A8A";
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(pad.l, yAt(clampedTau));
      ctx.lineTo(pad.l + plotW, yAt(clampedTau));
      ctx.stroke();
      ctx.setLineDash([]);

      if (points.length >= 2) {
        const t0 = points[0]?.t ?? 0;
        const t1 = points[points.length - 1]?.t ?? 1;
        const span = Math.max(1, t1 - t0);
        ctx.save();
        ctx.beginPath();
        ctx.rect(pad.l, pad.t, plotW, plotH);
        ctx.clip();
        ctx.strokeStyle = "#FFFFFF";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        points.forEach((pt, i) => {
          const x = pad.l + ((pt.t - t0) / span) * plotW;
          const y = yAt(pt.p);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();
        ctx.restore();
      }

      ctx.fillStyle = "#8A8A8A";
      ctx.font = "10px IBM Plex Mono, monospace";
      ctx.textAlign = "right";
      ctx.fillText("1", pad.l - 4, pad.t + 8);
      ctx.fillText("0", pad.l - 4, pad.t + plotH);
      ctx.textAlign = "left";
      const labelY = Math.max(pad.t + 10, Math.min(pad.t + plotH - 2, yAt(clampedTau) - 4));
      ctx.fillText(`τ=${clampedTau.toFixed(2)}`, pad.l + 4, labelY);
    };

    const schedule = () => {
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(draw);
    };

    drawRef.current = schedule;
    schedule();
    const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(schedule) : null;
    ro?.observe(container);
    window.addEventListener("resize", schedule);

    return () => {
      alive = false;
      cancelAnimationFrame(raf);
      drawRef.current = () => undefined;
      ro?.disconnect();
      window.removeEventListener("resize", schedule);
    };
  }, []);

  return (
    <div className="min-w-0 border border-border bg-surface p-4">
      <h3 className="mb-2 text-sm font-medium">{t("riskTrajectory")}</h3>
      <div ref={containerRef} className="w-full min-w-0 overflow-hidden">
        <canvas
          ref={canvasRef}
          className="block max-w-full"
          aria-label="p arrhythmia trajectory"
        />
      </div>
    </div>
  );
}
