# Чекліст демо-відео CardioGuard-RPM (Sprint 4)

Тривалість орієнтовно 3–5 хв. Запис екрана з UI на http://localhost:3000
після `docker compose up --build`.

## Підготовка

1. Підняти стек: `docker compose up --build`.
2. Дочекатися healthy: core `:8080`, ai-dsp `:8081`, frontend `:3000`.
3. (Опційно) дочекатися `ollama-init` / `ollama pull`; інакше SOAP піде через fallback-шаблон.

## Сценарій запису

1. **Login** — `doctor@cardioguard.local` / `Doctor123!`.
2. **Dashboard** — список пацієнтів, live-бейдж ризику.
3. **Live View** — відкрити Demo Patient; показати осцилограф (raw + filtered).
4. **ValidationTrack** — Ground Truth vs AI, Match %, матриця помилок.
5. **Generator** — synthetic → AFib / підвищений BPM → зміна хвилі та PRE_ALERT/CRITICAL.
6. **Alerts** — поява клінічної тривоги; Acknowledge.
7. **SOAP** — «Згенерувати SOAP-висновок» → модальне вікно з S/O/A/P українською.
8. **PDF** — «Експортувати PDF-звіт» → завантаження файлу без ПІБ пацієнта.
9. (Опційно) коротко показати `GET /health` ai-dsp з `backpressure_dropped_frames_total`.

## Що не показувати

- Сирі секрети з `.env`, токени JWT у відкритому вигляді.
- Розшифровані ПІБ у логах або сторонніх інструментах.
