

from __future__ import annotations

import logging
import re
from typing import Any

import httpx

logger = logging.getLogger(__name__)

CLASS_UA: dict[str, str] = {
    "NORMAL": "нормальний ритм (клас моделі)",
    "ARRHYTHMIA": "аритмія (клас моделі)",
    "AFIB": "аритмія / AFib (клас моделі)",
    "NOISE": "шум / низька якість сигналу (клас моделі)",
    "UNRELIABLE_NOISE": "недостовірний сигнал / шум (клас моделі)",
    "UNKNOWN": "невизначено",
    "CRITICAL": "критична тривога (клас моделі)",
}

FORBIDDEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"не\s+повідомляв", re.IGNORECASE),
    re.compile(r"поставлен[оа]\s+діагноз", re.IGNORECASE),
    re.compile(r"підтверджено\s+діагноз", re.IGNORECASE),
    re.compile(r"забезпечити\s+(її\s+)?лікування", re.IGNORECASE),
    re.compile(r"КСІ", re.IGNORECASE),
    re.compile(r"АРРХТМ", re.IGNORECASE),
    re.compile(r"інтервал(?:ьна)?\s+між\s+серцевими", re.IGNORECASE),
)

SYSTEM_PROMPT = """Ти клінічний асистент системи дистанційного моніторингу CardioGuard-RPM.
Сформуй структурований висновок українською мовою за стандартом SOAP.

ЖОРСТКІ ПРАВИЛА:
1. Використовуй ЛИШЕ факти з блоку «Факти сесії». Не вигадуй скарги, анамнез, ліки, ПІБ.
2. У S (Subjective) обовʼязково вкажи, що субʼєктивних даних з опитування немає —
   доступна лише телеметрія / стенд випробувань класифікатора.
3. У O (Objective) перелічи метрики з правильними назвами:
   ЧСС (BPM), SDNN (мс), RMSSD (мс), SQI (0–1). Не перекладай SDNN як «інтервал між імпульсами».
4. «Вікна класу аритмія (ШІ)» — це кількість 10-секундних вікон класифікатора, НЕ клінічні напади. Не плутай вікна аритмії, кількість подій тривог (`persisted_alert_count`) та сумарну кількість спрацювань (`persisted_alert_trigger_count`).
5. У A (Assessment) НЕ став клінічний діагноз. Формулюй: «за даними ШІ-класифікатора… потребує верифікації лікарем».
6. У P (Plan) рекомендуй лише дії стенду: перегляд Ground Truth vs AI, підтвердження/відхилення тривог,
   перевірка шуму/SQI, коригування порогу τ, повторний запис. Не призначай лікування.
7. Числа копіюй точно з фактів (допускається формат 73.3 або 73,3).
8. Не згадуй telemetry_token, UUID, email, ПІБ.

Формат відповіді (строго):
S (Subjective):
...

O (Objective):
...

A (Assessment):
...

P (Plan):
...
"""

def _fmt(value: Any, digits: int = 1) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "н/д"

def _as_int(value: Any) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0

def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default

def map_class_ua(raw: Any) -> str:
    
    key = str(raw or "UNKNOWN").strip().upper()
    if key in CLASS_UA:
        return CLASS_UA[key]
    for known, label in CLASS_UA.items():
        if known in key:
            return label
    return f"{key} (клас моделі)"

def normalize_session_facts(metrics: dict[str, Any]) -> dict[str, Any]:
    
    duration_min = _as_float(metrics.get("session_duration_min", 0.0))
    observed = metrics.get("observed_span_min")
    observed_min = _as_float(observed, duration_min) if observed is not None else duration_min
    persisted_events = _as_int(metrics.get("persisted_alert_count", 0))
    raw_triggers = metrics.get("persisted_alert_trigger_count")
    persisted_triggers = (
        _as_int(raw_triggers) if raw_triggers is not None else persisted_events
    )
    return {
        "session_duration_min": round(duration_min, 1),
        "observed_span_min": round(observed_min, 2),
        "window_count": _as_int(metrics.get("window_count", 0)),
        "hr_bpm_mean": round(_as_float(metrics.get("hr_bpm_mean")), 1),
        "hr_bpm_min": round(_as_float(metrics.get("hr_bpm_min")), 1),
        "hr_bpm_max": round(_as_float(metrics.get("hr_bpm_max")), 1),
        "sdnn_ms_mean": round(_as_float(metrics.get("sdnn_ms_mean")), 1),
        "rmssd_ms_mean": round(_as_float(metrics.get("rmssd_ms_mean")), 1),
        "sqi_mean": round(_as_float(metrics.get("sqi_mean")), 2),
        "arrhythmia_window_count": _as_int(metrics.get("arrhythmia_episode_count", 0)),
        "noise_window_count": _as_int(metrics.get("noise_episode_count", 0)),
        "persisted_alert_count": persisted_events,
        "persisted_alert_trigger_count": persisted_triggers,
        "dominant_class_raw": str(metrics.get("dominant_class", "UNKNOWN")),
        "dominant_class_ua": map_class_ua(metrics.get("dominant_class", "UNKNOWN")),
        "metrics_source": str(metrics.get("metrics_source", "unknown")),
    }

def facts_prompt_block(facts: dict[str, Any]) -> str:
    
    return (
        "Факти сесії (єдине дозволене джерело чисел):\n"
        f"- Тривалість вікна агрегації: {facts['session_duration_min']} хв\n"
        f"- Спостережуваний інтервал даних: {facts['observed_span_min']} хв\n"
        f"- Кількість вікон аналізу (10 с): {facts['window_count']}\n"
        f"- ЧСС (BPM): середнє {facts['hr_bpm_mean']}, мін {facts['hr_bpm_min']}, "
        f"макс {facts['hr_bpm_max']}\n"
        f"- SDNN: {facts['sdnn_ms_mean']} мс (варіабельність RR, не «інтервал між ударами»)\n"
        f"- RMSSD: {facts['rmssd_ms_mean']} мс\n"
        f"- SQI: {facts['sqi_mean']} (якість сигналу, 0–1; не «КСІ»)\n"
        f"- Вікна класу аритмія (ШІ): {facts['arrhythmia_window_count']} "
        f"(це кількість класифікованих вікон, не клінічні напади)\n"
        f"- Вікна класу шум / UNRELIABLE (ШІ): {facts['noise_window_count']}\n"
        f"- Події клінічних тривог у БД: {facts['persisted_alert_count']} "
        f"(сумарно спрацювань: {facts['persisted_alert_trigger_count']})\n"
        f"- Домінуючий клас моделі: {facts['dominant_class_ua']} "
        f"[{facts['dominant_class_raw']}]\n"
        f"- Джерело агрегації: {facts['metrics_source']}\n"
    )

def build_fallback_soap(metrics: dict[str, Any]) -> str:
    
    facts = normalize_session_facts(metrics)
    duration = _fmt(facts["session_duration_min"], 1)
    bpm_mean = _fmt(facts["hr_bpm_mean"], 1)
    bpm_min = _fmt(facts["hr_bpm_min"], 1)
    bpm_max = _fmt(facts["hr_bpm_max"], 1)
    sdnn = _fmt(facts["sdnn_ms_mean"], 1)
    rmssd = _fmt(facts["rmssd_ms_mean"], 1)
    sqi = _fmt(facts["sqi_mean"], 2)
    arr_n = int(facts["arrhythmia_window_count"])
    noise_n = int(facts["noise_window_count"])
    alert_events_n = int(facts["persisted_alert_count"])
    alert_triggers_n = int(facts["persisted_alert_trigger_count"])
    windows = int(facts["window_count"])
    dominant = str(facts["dominant_class_ua"])

    subjective = (
        f"Субʼєктивні дані з опитування пацієнта відсутні. "
        f"Доступна лише телеметрія сесії дистанційного моніторингу / стенду випробувань "
        f"(вікно агрегації {duration} хв)."
    )

    objective = (
        f"- Вікон аналізу (10 с): {windows}\n"
        f"- ЧСС (BPM): середнє {bpm_mean}, мін {bpm_min}, макс {bpm_max}\n"
        f"- SDNN: {sdnn} мс; RMSSD: {rmssd} мс\n"
        f"- SQI: {sqi}\n"
        f"- Вікна класу аритмія (ШІ): {arr_n}\n"
        f"- Вікна класу шум/UNRELIABLE (ШІ): {noise_n}\n"
        f"- Події клінічних тривог у БД: {alert_events_n} (сумарно спрацювань: {alert_triggers_n})\n"
        f"- Домінуючий клас моделі: {dominant}"
    )

    if arr_n > 0:
        assessment = (
            f"За даними ШІ-класифікатора домінує клас «{dominant}»; "
            f"зафіксовано {arr_n} вікон з міткою аритмії. "
            "Це автоматична класифікація 10-секундних вікон, а не клінічний діагноз; "
            "потрібна верифікація лікарем (стрічка Ground Truth vs AI, тривоги)."
        )
        plan = (
            "- Переглянути ValidationTrack (Ground Truth vs AI) та матрицю помилок.\n"
            "- Підтвердити або відхилити клінічні тривоги в журналі.\n"
            "- Оцінити вклад шуму/SQI; за потреби зменшити рівень шуму генератора "
            "або повторити запис.\n"
            "- За потреби скоригувати поріг чутливості τ і експортувати PDF-звіт."
        )
    else:
        assessment = (
            f"За даними ШІ-класифікатора домінує клас «{dominant}»; "
            "критичних вікон аритмії в агрегаті не зафіксовано. "
            "Автоматичний висновок не замінює клінічну оцінку лікаря."
        )
        plan = (
            "- Продовжити плановий моніторинг на стенді.\n"
            "- За появи PRE_ALERT/CRITICAL — перевірити GT vs AI та SQI.\n"
            "- За потреби експортувати PDF-звіт до історії спостереження."
        )

    return (
        "S (Subjective):\n"
        f"{subjective}\n\n"
        "O (Objective):\n"
        f"{objective}\n\n"
        "A (Assessment):\n"
        f"{assessment}\n\n"
        "P (Plan):\n"
        f"{plan}"
    )

def _number_variants(value: float, digits: int) -> set[str]:
    
    rounded = round(float(value), digits)
    plain = f"{rounded:.{digits}f}"
    variants = {plain, plain.replace(".", ",")}
    if digits > 0 and plain.endswith("0"):
        short = plain.rstrip("0").rstrip(".")
        if short:
            variants.add(short)
            variants.add(short.replace(".", ","))
    as_int = int(round(rounded))
    if plain == f"{float(as_int):.{digits}f}":
        variants.add(str(as_int))
    return variants

def _text_contains_any_number(text: str, value: float, digits: int) -> bool:
    
    return any(token and token in text for token in _number_variants(value, digits))

def validate_soap_text(text: str, facts: dict[str, Any]) -> list[str]:
    
    problems: list[str] = []
    cleaned = text.strip()
    if "S (Subjective)" not in cleaned and "Subjective" not in cleaned:
        problems.append("missing_S")
    if "O (Objective)" not in cleaned and "Objective" not in cleaned:
        problems.append("missing_O")
    if "A (Assessment)" not in cleaned and "Assessment" not in cleaned:
        problems.append("missing_A")
    if "P (Plan)" not in cleaned and "Plan" not in cleaned:
        problems.append("missing_P")

    for pattern in FORBIDDEN_PATTERNS:
        if pattern.search(cleaned):
            problems.append(f"forbidden:{pattern.pattern}")

    
    lower = cleaned.lower()
    grounded = any(
        marker in lower
        for marker in (
            "субʼєктивн",
            "суб'єктивн",
            "опитуван",
            "телеметр",
            "стенд",
            "відсутн",
            "немає даних",
            "немає суб",
            "моніторинг",
            "сесія",
            "без скарг",
            "скарги не",
            "не збирал",
        )
    )
    if not grounded:
        logger.info("SOAP subjective markers weak; accepting structured S/O/A/P")

    
    metric_hits = 0
    metrics_expected = 0
    for name, digits in (("hr_bpm_mean", 1), ("sdnn_ms_mean", 1), ("sqi_mean", 2)):
        value = float(facts[name])
        if name in ("hr_bpm_mean", "sdnn_ms_mean") and value <= 0.0:
            continue
        metrics_expected += 1
        if _text_contains_any_number(cleaned, value, digits):
            metric_hits += 1
    if metrics_expected > 0 and metric_hits == 0:
        problems.append("missing_number:core_metrics")

    return problems

def finalize_soap_text(text: str, metrics: dict[str, Any]) -> tuple[str, str]:
    
    facts = normalize_session_facts(metrics)
    problems = validate_soap_text(text, facts)
    if problems:
        logger.warning("SOAP rejected (%s); using fallback", ", ".join(problems[:6]))
        return build_fallback_soap(metrics), "fallback"
    return text.strip(), "ollama"

class LlmSoapAssistant:
    

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_s: float = 45.0,
        enabled: bool = True,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.enabled = enabled

    def _user_prompt(self, metrics: dict[str, Any]) -> str:
        facts = normalize_session_facts(metrics)
        return (
            f"{facts_prompt_block(facts)}\n"
            "Сформуй SOAP українською строго за правилами system-повідомлення."
        )

    async def generate_soap(self, metrics: dict[str, Any]) -> dict[str, Any]:
        
        safe_metrics = dict(metrics or {})
        for banned in ("full_name", "patient_name", "email", "medical_history", "pii"):
            safe_metrics.pop(banned, None)

        if not self.enabled:
            return {
                "soap_summary_text": build_fallback_soap(safe_metrics),
                "source": "fallback",
            }

        url = f"{self.base_url}/v1/chat/completions"
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": self._user_prompt(safe_metrics)},
            ],
        }
        timeout = httpx.Timeout(
            connect=10.0,
            read=float(self.timeout_s),
            write=30.0,
            pool=10.0,
        )
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
            choices = data.get("choices") or []
            if not choices:
                raise ValueError(f"empty choices from Ollama url={url}")
            content = choices[0].get("message", {}).get("content", "")
            if not isinstance(content, str) or not content.strip():
                raise ValueError("empty LLM content")
            soap, source = finalize_soap_text(content, safe_metrics)
            return {"soap_summary_text": soap, "source": source}
        except Exception as exc:  
            logger.warning(
                "Ollama SOAP unavailable type=%s repr=%r url=%s model=%s; using fallback",
                type(exc).__name__,
                exc,
                url,
                self.model,
            )
            return {
                "soap_summary_text": build_fallback_soap(safe_metrics),
                "source": "fallback",
            }
