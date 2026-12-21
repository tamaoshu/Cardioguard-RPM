import { Button } from "./ui/Button";
import type { ClinicalReport } from "../api/reportsApi";
import { useI18n } from "../i18n/I18nContext";
import {
  formatDateTime,
  formatSoapSource,
  translateErrorMessage,
} from "../i18n/formatters";

interface Props {
  open: boolean;
  report: ClinicalReport | null;
  busy: boolean;
  error: string | null;
  pdfBusy: boolean;
  onClose: () => void;
  onDownloadPdf: () => void;
}

export function SoapReportModal({
  open,
  report,
  busy,
  error,
  pdfBusy,
  onClose,
  onDownloadPdf,
}: Props) {
  const { t, locale } = useI18n();
  if (!open) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4">
      <div
        role="dialog"
        aria-modal="true"
        aria-label={t("soapTitle")}
        className="flex max-h-[85vh] w-full max-w-3xl flex-col border border-border bg-bg"
      >
        <div className="flex items-center justify-between border-b border-border px-4 py-3">
          <div>
            <div className="text-xl font-semibold text-ink">{t("soapTitle")}</div>
            {report ? (
              <div className="mt-0.5 text-base text-muted">
                {t("soapSource")}: {formatSoapSource(report.llmSource, t)} · {formatDateTime(report.createdAt, locale)}
              </div>
            ) : null}
          </div>
          <Button variant="ghost" onClick={onClose}>
            {t("close")}
          </Button>
        </div>

        <div className="min-h-0 flex-1 overflow-auto px-4 py-4">
          {busy ? (
            <p className="text-base text-muted">{t("soapGenerating")}</p>
          ) : null}
          {error ? <p className="text-base text-ink">{translateErrorMessage(error, t)}</p> : null}
          {!busy && report ? (
            <pre className="whitespace-pre-wrap font-sans text-base leading-relaxed text-ink">
              {report.soapSummaryText}
            </pre>
          ) : null}
        </div>

        <div className="flex justify-end gap-2 border-t border-border px-4 py-3">
          <Button variant="outline" onClick={onClose}>
            {t("close")}
          </Button>
          <Button
            variant="solid"
            onClick={onDownloadPdf}
            disabled={!report || pdfBusy || busy}
          >
            {pdfBusy ? t("saving") : t("exportPdf")}
          </Button>
        </div>
      </div>
    </div>
  );
}
