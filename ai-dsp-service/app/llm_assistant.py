
from __future__ import annotations

import logging
from typing import Any

import httpx

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "Ти клінічний асистент системи дистанційного моніторингу CardioGuard-RPM. "
    "Сформуй структурований висновок українською мовою за стандартом SOAP "
    "(Subjective / Objective / Assessment / Plan). "
    "Використовуй лише надані числові метрики сесії. "
    "Не вигадуй ПІБ, діагнози поза метриками й не згадуй ідентифікатори пацієнта. "
    "Відповідь строго у форматі:\n"
    "S (Subjective):\n...\n"
    "O (Objective):\n...\n"
    "A (Assessment):\n...\n"
    "P (Plan):\n..."
)

def _fmt(value: Any, digits: int = 1) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "н/д"

def build_fallback_soap(metrics: dict[str, Any]) -> str:
    duration_min = _fmt(metrics.get("session_duration_min", 0), 1)
    bpm_mean = _fmt(metrics.get("hr_bpm_mean"), 1)
    bpm_min = _fmt(metrics.get("hr_bpm_min"), 1)
    bpm_max = _fmt(metrics.get("hr_bpm_max"), 1)
    sdnn = _fmt(metrics.get("sdnn_ms_mean"), 1)
    rmssd = _fmt(metrics.get("rmssd_ms_mean"), 1)
    sqi = _fmt(metrics.get("sqi_mean"), 2)
    arrhythmia_n = int(metrics.get("arrhythmia_episode_count", 0) or 0)
    noise_n = int(metrics.get("noise_episode_count", 0) or 0)
    windows = int(metrics.get("window_count", 0) or 0)
    dominant = str(metrics.get("dominant_class", "UNKNOWN"))

    if arrhythmia_n > 0:
        subjective = (
            f"Сесія дистанційного моніторингу тривалістю {duration_min} хв. "
            f"Зафіксовано {arrhythmia_n} епізод(ів) з імовірністю аритмії за даними ШІ-класифікатора."
        )
        assessment = (
            f"Домінуючий клас моделі: {dominant}. "
            f"Кількість аритмічних епізодів ({arrhythmia_n}) потребує клінічної верифікації лікарем. "
            "Автоматичний висновок не є остаточним діагнозом."
        )
        plan = (
            "Рекомендовано переглянути стрічку Ground Truth vs AI, підтвердити або відхилити тривоги, "
            "за потреби повторити запис у спокійному стані та скоригувати поріг τ."
        )
    else:
        subjective = (
            f"Сесія моніторингу {duration_min} хв без критичних аритмічних епізодів "
            "за даними автоматичної класифікації."
        )
        assessment = (
            f"Домінуючий клас: {dominant}. Ознак стійкої аритмії в агрегованих метриках не виявлено. "
            "Потрібна клінічна інтерпретація лікаря."
        )
        plan = (
            "Продовжити плановий моніторинг; за появи симптомів ініціювати повторну сесію "
            "та експорт PDF-звіту до історії спостереження."
        )

    return (
        "S (Subjective):\n"
        f"{subjective}\n\n"
        "O (Objective):\n"
        f"- Вікон аналізу: {windows}\n"
        f"- HR (BPM): середнє {bpm_mean}, мін {bpm_min}, макс {bpm_max}\n"
        f"- SDNN: {sdnn} мс; RMSSD: {rmssd} мс\n"
        f"- Середній SQI: {sqi}\n"
        f"- Епізоди аритмії (ШІ): {arrhythmia_n}; шум/UNRELIABLE: {noise_n}\n\n"
        "A (Assessment):\n"
        f"{assessment}\n\n"
        "P (Plan):\n"
        f"{plan}"
    )

def _normalize_soap(text: str, metrics: dict[str, Any]) -> str:
    cleaned = text.strip()
    if "S (Subjective)" in cleaned and "O (Objective)" in cleaned:
        return cleaned
    if "Subjective" in cleaned and "Objective" in cleaned:
        return cleaned
    logger.warning("LLM response missing SOAP sections; using fallback")
    return build_fallback_soap(metrics)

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
        return (
            "Агреговані деідентифіковані метрики сесії (JSON-подібні поля):\n"
            f"{metrics}\n\n"
            "Сформуй SOAP українською."
        )

    async def generate_soap(self, metrics: dict[str, Any]) -> dict[str, Any]:
        if not self.enabled:
            return {
                "soap_summary_text": build_fallback_soap(metrics),
                "source": "fallback",
            }

        url = f"{self.base_url}/v1/chat/completions"
        payload = {
            "model": self.model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": self._user_prompt(metrics)},
            ],
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                response = await client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
            content = (
                data.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )
            if not isinstance(content, str) or not content.strip():
                raise ValueError("empty LLM content")
            return {
                "soap_summary_text": _normalize_soap(content, metrics),
                "source": "ollama",
            }
        except Exception as exc:  # noqa: BLE001 — demo must not fail on LLM outage
            logger.warning("Ollama SOAP unavailable (%s); using fallback", exc)
            return {
                "soap_summary_text": build_fallback_soap(metrics),
                "source": "fallback",
            }
