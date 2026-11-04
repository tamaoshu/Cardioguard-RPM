
from __future__ import annotations

import pytest

from app.llm_assistant import LlmSoapAssistant, build_fallback_soap

def test_fallback_soap_contains_sections() -> None:
    metrics = {
        "session_duration_min": 12.5,
        "hr_bpm_mean": 78.0,
        "hr_bpm_min": 60.0,
        "hr_bpm_max": 110.0,
        "sdnn_ms_mean": 42.0,
        "rmssd_ms_mean": 35.0,
        "sqi_mean": 0.91,
        "arrhythmia_episode_count": 2,
        "noise_episode_count": 0,
        "window_count": 40,
        "dominant_class": "ARRHYTHMIA",
    }
    text = build_fallback_soap(metrics)
    assert "S (Subjective):" in text
    assert "O (Objective):" in text
    assert "A (Assessment):" in text
    assert "P (Plan):" in text
    assert "78.0" in text

@pytest.mark.asyncio
async def test_generate_soap_disabled_uses_fallback() -> None:
    assistant = LlmSoapAssistant(
        base_url="http://127.0.0.1:9",
        model="none",
        enabled=False,
    )
    result = await assistant.generate_soap({"hr_bpm_mean": 70.0, "window_count": 1})
    assert result["source"] == "fallback"
    assert "SOAP" not in result["soap_summary_text"] or "S (Subjective)" in result["soap_summary_text"]

@pytest.mark.asyncio
async def test_generate_soap_unreachable_ollama_falls_back() -> None:
    assistant = LlmSoapAssistant(
        base_url="http://127.0.0.1:9",
        model="llama3.2:3b",
        timeout_s=0.5,
        enabled=True,
    )
    result = await assistant.generate_soap(
        {"hr_bpm_mean": 72.0, "arrhythmia_episode_count": 0, "window_count": 5}
    )
    assert result["source"] == "fallback"
    assert "S (Subjective):" in result["soap_summary_text"]
