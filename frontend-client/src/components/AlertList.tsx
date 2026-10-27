import type { AlertResponse } from "../types";
import { useI18n } from "../i18n/I18nContext";
import { Button } from "./ui/Button";

interface Props {
  alerts: AlertResponse[];
  onAck: (alertId: string) => void;
  busyId?: string | null;
}

export function AlertList({ alerts, onAck, busyId }: Props) {
  const { t } = useI18n();

  return (
    <div className="border border-border bg-surface p-4">
      <h3 className="mb-3 text-sm font-medium">{t("incidentLog")}</h3>
      {alerts.length === 0 ? (
        <p className="text-sm text-muted">{t("noIncidents")}</p>
      ) : (
        <ul className="max-h-64 space-y-2 overflow-auto">
          {alerts.map((alert) => (
            <li
              key={alert.id}
              className="flex items-start justify-between gap-3 border border-border bg-elevated px-3 py-2"
            >
              <div className="min-w-0">
                <div className="font-mono text-sm text-ink">
                  {alert.detectedClass} · {(alert.confidence * 100).toFixed(0)}%
                </div>
                <div className="text-xs text-muted">
                  {new Date(alert.createdAt).toLocaleString()} · {alert.hrBpm.toFixed(0)} BPM · SQI{" "}
                  {alert.sqiScore.toFixed(2)}
                </div>
              </div>
              {alert.acknowledged ? (
                <span className="shrink-0 text-[11px] uppercase tracking-wide text-muted">
                  {t("acknowledged")}
                </span>
              ) : (
                <Button
                  variant="outline"
                  className="shrink-0 px-2 py-1 text-xs"
                  disabled={busyId === alert.id}
                  onClick={() => onAck(alert.id)}
                >
                  {t("acknowledge")}
                </Button>
              )}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
