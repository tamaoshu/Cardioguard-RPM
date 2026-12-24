from __future__ import annotations

import pytest

from app.llm_assistant import (
    LlmSoapAssistant,
    build_fallback_soap,
    finalize_soap_text,
    map_class_ua,
    normalize_session_facts,
    validate_soap_text,
)

SAMPLE = {
    "session_duration_min": 30.0,
    "observed_span_min": 3.95,
    "hr_bpm_mean": 73.3,
    "hr_bpm_min": 44.0,
    "hr_bpm_max": 119.9,
    "sdnn_ms_mean": 131.1,
    "rmssd_ms_mean": 148.4,
    "sqi_mean": 0.96,
    "arrhythmia_episode_count": 528,
    "noise_episode_count": 90,
    "window_count": 800,
    "dominant_class": "ARRHYTHMIA",
    "metrics_source": "influx",
}

def test_map_class_ua() -> None:
    assert "аритмія" in map_class_ua("ARRHYTHMIA").lower()
    assert "шум" in map_class_ua("NOISE").lower()

def test_normalize_session_facts_glossary() -> None:
    facts = normalize_session_facts(SAMPLE)
    assert facts["arrhythmia_window_count"] == 528
    assert facts["observed_span_min"] == 3.95
    assert "аритмія" in facts["dominant_class_ua"].lower()


def test_soap_distinguishes_alert_events_and_trigger_counts() -> None:
    from app.llm_assistant import facts_prompt_block

    metrics = {
        **SAMPLE,
        "persisted_alert_count": 3,
        "persisted_alert_trigger_count": 17,
    }
    facts = normalize_session_facts(metrics)
    assert facts["persisted_alert_count"] == 3
    assert facts["persisted_alert_trigger_count"] == 17
    prompt = facts_prompt_block(facts)
    assert "Події клінічних тривог у БД: 3 (сумарно спрацювань: 17)" in prompt
    fallback = build_fallback_soap(metrics)
    assert "Події клінічних тривог у БД: 3 (сумарно спрацювань: 17)" in fallback

def test_fallback_soap_contains_sections_and_disclaimer() -> None:
    text = build_fallback_soap(SAMPLE)
    assert "S (Subjective):" in text
    assert "O (Objective):" in text
    assert "A (Assessment):" in text
    assert "P (Plan):" in text
    assert "опитування" in text.lower() or "суб" in text.lower()
    assert "SDNN" in text
    assert "SQI" in text
    assert "не клінічний діагноз" in text.lower() or "верифікац" in text.lower()
    assert "73.3" in text
    assert "528" in text
    assert "КСІ" not in text
    assert "АРРХТМ" not in text

def test_validate_rejects_hallucinated_subjective() -> None:
    facts = normalize_session_facts(SAMPLE)
    bad = """S (Subjective):
В часи сесії пацієнт не повідомляв про жодного дискомфорту чи болі.

O (Objective):
Середня частота 73.3, SDNN 131.1, SQI 0.96, 528 епізодів.

A (Assessment):
Пацієнт у стані аритмії.

P (Plan):
Забезпечити її лікування.
S (Subjective):
Субʼєктивні дані з опитування відсутні; доступна лише телеметрія стенду.

O (Objective):
- ЧСС середнє 73.3 BPM (мін 44.0, макс 119.9)
- SDNN 131.1 мс; RMSSD 148.4 мс; SQI 0.96
- Вікна класу аритмія (ШІ): 528

A (Assessment):
За даними ШІ-класифікатора домінує аритмія (клас моделі); потрібна верифікація лікарем.

P (Plan):
Переглянути Ground Truth vs AI та скоригувати τ за потреби.
S (Subjective):
Суб'єктивні дані відсутні, лише телеметрія.

O (Objective):
ЧСС середнє 73,3 BPM; SDNN 131,1 мс; SQI 0,96.

A (Assessment):
За даними ШІ-класифікатора потрібна верифікація.

P (Plan):
Переглянути Ground Truth vs AI.
S (Subjective):
Суб'єктивні дані відсутні, лише телеметрія.

O (Objective):
ЧСС близько 73, SDNN близько 131, без точних десяткових.

A (Assessment):
За даними ШІ-класифікатора потрібна верифікація.

P (Plan):
Переглянути Ground Truth vs AI.
S (Subjective):
Суб'єктивні дані відсутні; доступна лише телеметрія стенду.

O (Objective):
Сигнал низької якості, метрики ЧСС/SDNN недоступні.

A (Assessment):
За даними ШІ-класифікатора домінує шум; потрібна верифікація.

P (Plan):
Переглянути Ground Truth vs AI.
S (Subjective):
Суб'єктивні дані відсутні; доступна лише телеметрія стенду.

O (Objective):
ЧСС/SDNN недоступні; SQI 0.85.

A (Assessment):
За даними ШІ-класифікатора домінує шум; потрібна верифікація.

P (Plan):
Переглянути Ground Truth vs AI.
S (Subjective):
Пацієнт не повідомляв про дискомфорт.

O (Objective):
КСІ 0.96, інтервал між серцевими імпульсами 131.

A (Assessment):
Діагноз АРРХТМія підтверджено.

P (Plan):
Забезпечити лікування.
"""
    soap, source = finalize_soap_text(bad, SAMPLE)
    assert source == "fallback"
    assert "SQI" in soap
    assert "не повідомляв" not in soap

@pytest.mark.asyncio
async def test_generate_soap_disabled_uses_fallback() -> None:
    assistant = LlmSoapAssistant(
        base_url="http://127.0.0.1:9",
        model="none",
        enabled=False,
    )
    result = await assistant.generate_soap({"hr_bpm_mean": 70.0, "window_count": 1})
    assert result["source"] == "fallback"
    assert "S (Subjective):" in result["soap_summary_text"]

@pytest.mark.asyncio
async def test_generate_soap_unreachable_ollama_falls_back() -> None:
    assistant = LlmSoapAssistant(
        base_url="http://127.0.0.1:9",
        model="qwen2.5:14b",
        timeout_s=0.5,
        enabled=True,
    )
    result = await assistant.generate_soap(
        {"hr_bpm_mean": 72.0, "arrhythmia_episode_count": 0, "window_count": 5}
    )
    assert result["source"] == "fallback"
    assert "S (Subjective):" in result["soap_summary_text"]
