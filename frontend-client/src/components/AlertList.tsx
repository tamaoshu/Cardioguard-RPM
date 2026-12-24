import type { AlertResponse } from "../types";
import { useI18n } from "../i18n/I18nContext";
import { formatClassLabel, formatDateTime } from "../i18n/formatters";
import { formatEventDuration } from "../lib/alerts";
import { Button } from "./ui/Button";

interface Props {
  alerts: AlertResponse[];
  onAck: (alertId: string) => void;
  busyId?: string | null;
}

export function AlertList({ alerts, onAck, busyId }: Props) {
  const { t, locale } = useI18n();

  return (
    <div className="border border-border bg-surface p-5">
      <h3 className="mb-3 text-lg font-semibold">{t("incidentLog")}</h3>
      {alerts.length === 0 ? (
        <p className="text-base text-muted">{t("noIncidents")}</p>
      ) : (
        <ul className="max-h-72 space-y-2 overflow-auto">
          {alerts.map((alert) => {
            const triggerCount = Math.max(1, alert.triggerCount ?? 1);
            const maxConf = Math.max(alert.maxConfidence ?? alert.confidence, alert.confidence);
            const duration = formatEventDuration(alert.createdAt, alert.lastTriggeredAt, {
              sec: t("unitSecShort"),
              min: t("unitMinShort"),
            });
            const confText =
              maxConf > alert.confidence + 0.005
                ? `${(alert.confidence * 100).toFixed(0)}% (${t("alertMaxConf")} ${(maxConf * 100).toFixed(0)}%)`
                : `${(alert.confidence * 100).toFixed(0)}%`;

            return (
              <li
                key={alert.id}
                className="flex items-start justify-between gap-3 border border-border bg-elevated px-3.5 py-2.5"
              >
                <div className="min-w-0">
                  <div className="font-mono text-lg font-medium text-ink">
                    {formatClassLabel(alert.detectedClass, t)} · {confText}
                  </div>
                  <div className="text-base text-muted">
                    {t("alertStart")}: {formatDateTime(alert.createdAt, locale)} · {t("alertDuration")}: {duration} ·{" "}
                    {t("alertTriggers")}: {triggerCount}
                  </div>
                  <div className="text-sm text-muted">
                    {alert.hrBpm.toFixed(0)} {t("bpmUnit")} · {t("sqi")} {alert.sqiScore.toFixed(2)}
                  </div>
                </div>
                {alert.acknowledged ? (
                  <span className="shrink-0 text-sm font-medium uppercase tracking-wide text-muted">
                    {t("acknowledged")}
                  </span>
                ) : (
                  <Button
                    variant="outline"
                    className="shrink-0 px-3 py-1.5 text-base"
                    disabled={busyId === alert.id}
                    onClick={() => onAck(alert.id)}
                  >
                    {t("acknowledge")}
                  </Button>
                )}
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
