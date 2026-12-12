# Вікно агрегації SOAP / SessionMetricsAggregator

## Фактичне значення в коді

- Default: `cardioguard.soap.default-session-minutes: **30**`
  (`core-service/src/main/resources/application.yml`).
- Clamp у `SessionMetricsAggregator.aggregate`:
  `minutes = max(5, min(sessionMinutes, 24*60))` → допустимий діапазон
  **5 … 1440** хв.
- Твердження про «5–10 хв» у тексті записки **не** відповідає default
  конфігурації; фактичний default — 30 хв.

## Крок вікон у live DSP

- Offline датасет: `STEP_SEC = 2.0` (`preprocess_data.py`).
- Live ring-buffer: `INFERENCE_STEP = 100` @ 100 Hz = **1 с**.
- Тому за 14.85 хв live очікувано ≈ `14.85 * 60 ≈ 891` вікон при
  безперервній видачі, а не ≈445 (крок 2 с).

## Баг підрахунку «613 вікон / 2208 аритмій»

Influx пише один point з кількома fields; Flux CSV без pivot дає рядок
на кожне поле з тим самим `predicted_class`. Парсер рахував клас на
кожному рядку → інфляція ×~N_fields. Виправлено: клас рахується лише
для `_field == "hr_bpm"` (один раз на вікно).
