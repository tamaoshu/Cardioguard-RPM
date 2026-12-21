import type { Locale, TranslationKey } from "./translations";

export type TranslateFn = (
  key: TranslationKey,
  vars?: Record<string, string | number>,
) => string;

export function formatSex(
  sex: string | null | undefined,
  t: TranslateFn,
): string {
  const norm = (sex ?? "").trim().toUpperCase();
  if (norm === "MALE" || norm === "M") return t("sexMale");
  if (norm === "FEMALE" || norm === "F") return t("sexFemale");
  if (norm === "OTHER" || norm === "U") return t("sexOther");
  return sex && sex.trim().length > 0 ? sex : "—";
}

export function formatRiskStatus(
  status: string | null | undefined,
  t: TranslateFn,
): string {
  const normalized = (status ?? "NORMAL").toUpperCase();
  if (normalized === "CRITICAL") return t("statusCritical");
  if (normalized === "PRE_ALERT") return t("statusPreAlert");
  if (normalized === "UNRELIABLE") return t("statusUnreliable");
  return t("statusNormal");
}

export function formatClassLabel(
  value: string | null | undefined,
  t: TranslateFn,
): string {
  if (!value) return "—";
  const upper = value.toUpperCase();
  if (upper === "NORMAL") return t("classNormal");
  if (upper === "ARRHYTHMIA" || upper === "AFIB") return t("classArrhythmia");
  if (upper === "UNRELIABLE_NOISE") return t("classUnreliableNoise");
  if (upper === "NOISE" || upper.includes("NOISE")) return t("classNoise");
  return value;
}

export function formatSoapSource(
  source: string | null | undefined,
  t: TranslateFn,
): string {
  const norm = (source ?? "").trim().toLowerCase();
  if (norm === "ollama") return t("soapSourceOllama");
  if (norm === "fallback" || norm === "template") return t("soapSourceFallback");
  if (norm === "unknown" || norm === "") return t("soapSourceUnknown");
  return source ?? t("soapSourceUnknown");
}

const DEMO_NAME_KEYS: Record<string, TranslationKey> = {
  "Demo Doctor": "demoDoctorName",
  "Demo Patient": "demoPatientName",
  "Demo Patient Arrhythmia": "demoPatientArrhythmiaName",
  "Demo Patient Noise": "demoPatientNoiseName",
};

export function formatPersonName(
  name: string | null | undefined,
  t: TranslateFn,
): string {
  if (!name) return "";
  const key = DEMO_NAME_KEYS[name.trim()];
  return key ? t(key) : name;
}

export function formatDateTime(
  value: string | number | Date,
  locale: Locale,
): string {
  return new Date(value).toLocaleString(locale === "uk" ? "uk-UA" : "en-US");
}

export function translateErrorMessage(
  message: string | null | undefined,
  t: TranslateFn,
): string | null {
  if (!message) return null;
  const trimmed = message.trim();
  if (trimmed === "Invalid credentials" || trimmed === "Login failed") {
    return t("errorInvalidCredentials");
  }
  if (trimmed === "Failed to load patients") {
    return t("errorLoadPatients");
  }
  if (trimmed === "Validation failed") {
    return t("errorValidation");
  }
  if (trimmed === "Request failed" || trimmed === "Network Error") {
    return t("errorGeneric");
  }
  return message;
}
