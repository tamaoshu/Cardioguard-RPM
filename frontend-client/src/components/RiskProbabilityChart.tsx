import { useEffect, useRef } from "react";
import { useI18n } from "../i18n/I18nContext";
import { CANVAS_PALETTES, useTheme } from "../hooks/useTheme";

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
  const { theme } = useTheme();
  const themeRef = useRef(theme);
  const { t } = useI18n();

  useEffect(() => {
    seriesRef.current = series;
    thresholdRef.current = threshold;
    themeRef.current = theme;
    drawRef.current();
  }, [series, threshold, theme]);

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
      const cssH = 185;
      if (canvas.width !== Math.floor(cssW * dpr) || canvas.height !== Math.floor(cssH * dpr)) {
        canvas.width = Math.floor(cssW * dpr);
        canvas.height = Math.floor(cssH * dpr);
        canvas.style.width = `${cssW}px`;
        canvas.style.height = `${cssH}px`;
      }

      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const palette = CANVAS_PALETTES[themeRef.current].riskChart;
      const pad = { l: 42, r: 12, t: 14, b: 24 };
      const plotW = Math.max(1, cssW - pad.l - pad.r);
      const plotH = Math.max(1, cssH - pad.t - pad.b);

      ctx.fillStyle = palette.bg;
      ctx.fillRect(0, 0, cssW, cssH);

      ctx.strokeStyle = palette.border;
      ctx.strokeRect(pad.l, pad.t, plotW, plotH);

      const yAt = (v: number) => pad.t + (1 - Math.max(0, Math.min(1, v))) * plotH;
      const clampedTau = Math.max(0, Math.min(1, tau));

      ctx.strokeStyle = palette.thresholdLine;
      ctx.lineWidth = 1.25;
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
        ctx.strokeStyle = palette.seriesLine;
        ctx.lineWidth = 2;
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

      ctx.fillStyle = palette.label;
      ctx.font = "500 15px IBM Plex Mono, monospace";
      ctx.textAlign = "right";
      ctx.fillText("1", pad.l - 6, pad.t + 12);
      ctx.fillText("0", pad.l - 6, pad.t + plotH);
      ctx.textAlign = "left";
      const labelY = Math.max(pad.t + 15, Math.min(pad.t + plotH - 4, yAt(clampedTau) - 5));
      ctx.fillText(`τ=${clampedTau.toFixed(2)}`, pad.l + 6, labelY);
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
    <div className="min-w-0 border border-border bg-surface p-5">
      <h3 className="mb-3 text-lg font-semibold">{t("riskTrajectory")}</h3>
      <div ref={containerRef} className="w-full min-w-0 overflow-hidden">
        <canvas
          ref={canvasRef}
          className="block max-w-full"
          aria-label={t("riskTrajectory")}
        />
      </div>
    </div>
  );
}
