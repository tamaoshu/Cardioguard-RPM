# Стан виправлень після рецензії

## Сесія 1 / Етап 1 — аудит розбиття та витоку (P0)

Статус: **ЗРОБЛЕНО**

- Базовий commit: `136921a093f1ba22df3cff626f88dbdcd948c17e`
- Робоча гілка: `fix/review-2026-12`
- Поточне legacy-розбиття: `data/processed/dataset_{train,test}_ext_v3.npz`
- **ВИТІК = ТАК**
- Основне розбиття надалі: **`splits/split_v2.json`**
- Основні dataset-файли надалі:
  `data/processed/dataset_{train,test}_split_v2.npz`
- **Перенавчання всіх експериментів у Сесії 2 = ТАК**

### Зроблено

- `audit_split.py` створює точні списки legacy train/test і п'яти OOF
  train/val-фолдів:
  `results_new/split_audit/records_by_split.csv`.
- Legacy ext_v3: 44 312 train-вікон / 42 record IDs / 40 patient groups;
  32 053 test-вікон / 29 record IDs / 28 patient groups. Разом — 66
  унікальних patient groups, а не 71 «пацієнт». Джерело:
  `results_new/split_audit/manifest.json`.
- Виявлено два перетини train/test patient groups:
  `119` (MIT 119 ↔ NSTDB 119e*) і `201_202`. Явні відповіді:
  `results_new/split_audit/overlaps.md`.
- AFDB: у `RECORDS` 25 назв, але `.dat` мають 23; без сигналу `00735` і
  `03665`. Поточний поділ — 18 train / 5 test. Джерело:
  `results_new/split_audit/overlaps.md`.
- Кардіостимулятори 102/104/107/217 відсутні в обох поділах. Джерело:
  `results_new/split_audit/overlaps.md`.
- `bw`/`em`/`ma` не є окремими ECG-record IDs, але використовуються як
  джерело синтетичного шуму в обох поділах. Джерело:
  `results_new/split_audit/overlaps.md`.
- Проведено один inference frozen checkpoint-а; передбачення:
  `results_new/split_audit/preds_full.parquet`, provenance і hashes:
  `results_new/split_audit/sensitivity_provenance.json`.
- Чутливість legacy-моделі:
  - повний test, n=32 053: Macro F1 `0.856324`, recall
    N/A/Noise = `0.908292 / 0.865241 / 0.787780`, macro AUC `0.932842`;
  - без груп `119;201_202`, n=29 084: Macro F1 `0.882919`, recall
    `0.905769 / 0.859811 / 0.886655`, macro AUC `0.967304`.
  Джерело всіх чисел: `results_new/split_audit/sensitivity.csv`.
- Створено group-aware `splits/split_v2.json`: 202 та NSTDB 119e*
  перенесено у train; AFDB не змінено.
- `prepare_extended_dataset.py` читає split v2 та повністю перебудував NPZ:
  - train: 47 287 вікон, 45 record IDs, 40 patient groups;
  - test: 29 078 вікон, 26 record IDs, 26 patient groups;
  - patient-group overlap: немає.
  Джерела: `results_new/split_audit/split_v2_build.txt`,
  `results_new/split_audit/v2/manifest.json`,
  `results_new/split_audit/v2/overlaps.md`.
- `train.py` і `train_cv.py` за замовчуванням використовують NPZ split v2.
  Hold-out і OOF-фолди групуються за семантичним `patient_group`, а не raw
  `record_id`.
- Фінальна стара модель — один checkpoint, не ансамбль:
  `results_new/FINAL_MODEL.md`.
- Python-тести: **54 passed**, coverage 86.09%;
  `results_new/split_audit/pytest.txt`. IDE lint: помилок немає.

### Залишилось

- У Сесії 2 заново навчити 01–08 на split v2; legacy checkpoint не вважати
  фінальним для виправленого протоколу.
- Для нових прогонів зберігати пер-віконні передбачення та рахувати метрики
  лише з них.
- Додати справжній original-signal `window_start` у майбутню схему NPZ.
- Java-тести не запускались: Maven (`mvn`) і wrapper відсутні у середовищі;
  Java-код на цьому етапі не змінювався.

### Ухвалені рішення

- Legacy ext_v3 лишається тільки для відтворення старої оцінки та аналізу
  чутливості.
- Split v2 змінює класичний AAMI DS2 через перенесення 202 до train; нові
  метрики не називати метриками незміненого classic DS2.
- Тест не використовувався для підбору порогів, епох або конфігурацій;
  застосовано пороги `0.5/0.5` із frozen checkpoint.
- Відкриті питання й безпечні рішення: `results_new/QUESTIONS.md`.

## Сесія 2 / Етап 2 — єдиний протокол, абляції, CI (P0)

Статус: **ЗРОБЛЕНО**

### Протокол і відтворення

- Код metadata/time-disjoint noise: commit `698b1f4`; єдиний OOF runner:
  `23d7993`; протокол перед batch: `2f657b8`.
- Split: той самий `splits/split_v2.json`; NPZ повністю перебудовано.
  Train/test лишилися `47 287 / 29 078` вікон і `40 / 26` patient groups.
- `window_start` тепер є відліком від початку оригінального ECG, `fs` —
  оригінальна частота. Train/test noise `bw/em/ma` розділено за неперетинними
  половинами часу. Hashes і доказ: `results_new/ablation/dataset_provenance.json`.
- Єдиний бюджет: 5-fold patient-group OOF, 20 epochs, seed `42…46`, однакові
  LR/scheduler/sampler/selection. Повний опис:
  `results_new/ablation/protocol.md`.
- Виконано 20 унікальних навчань: 4 вагові рецептури × 5 seed. `+EMA` argmax
  і `+EMA + thresholds` використовують ті самі збережені p, без фіктивного
  повторного навчання. Manifest: `results_new/ablation/run_manifest.csv`.
- Для кожного run локально збережено checkpoint, OOF і test parquet зі схемою
  `record_id, patient_group, window_start, fs, y_true, p_normal, p_arr,
  p_noise`; test inference почався лише після створення
  `results_new/ablation/selection.json`.

### Ключові test-числа

Джерело: `results_new/ablation/table_3_2_new.csv`.

- Baseline без EMA, argmax: Macro F1 `0.865103 ± 0.017267`, Macro AUC
  `0.963119 ± 0.005262`, patient-bootstrap 95% CI F1
  `[0.804022; 0.913546]`.
- Стара фінальна рецептура / EMA + thresholds 0.50/0.50:
  Macro F1 `0.878857 ± 0.006094`, Macro AUC `0.965494 ± 0.002826`,
  CI `[0.819542; 0.925081]`.
- Без уваги, thresholds 0.50/0.50: Macro F1 `0.882019 ± 0.006806`,
  Macro AUC `0.966863 ± 0.001061`, CI `[0.825144; 0.927714]`.
- Без аугментації: Macro F1 `0.878933 ± 0.008449`, CI
  `[0.818588; 0.926701]`.
- FINAL_CONFIG: Macro F1 `0.871996 ± 0.008736`; recall
  Normal/Arrhythmia/Noise `0.830717 / 0.948508 / 0.870260`;
  CI F1 `[0.811451; 0.921068]`.

### Довірчі інтервали й абляції

- Patient-bootstrap: 1000 перевибірок 26 test-груп; paired draws однакові для
  конфігурацій. Повні результати:
  `results_new/ablation/pairwise_diffs.csv`.
- За Macro F1 **жодна чиста абляція не значуща**: усі paired 95% CI містять
  нуль. Коректний висновок: **«різниця в межах розкиду»**.
- EMA проти baseline: Δ F1 `+0.007827`, CI
  `[-0.002842; 0.019774]`.
- Без уваги проти повної рецептури: Δ F1 `+0.003161`, CI
  `[-0.001571; 0.009021]`.
- Без аугментації проти повної рецептури: Δ F1 `+0.000076`, CI
  `[-0.013459; 0.008843]`.
- Окремі class recall мають значущі trade-off, але це не є значущою перевагою
  Macro F1. Стислий висновок: `results_new/ablation/summary.md`.

### FINAL_CONFIG

- Обрано **лише за OOF до test inference**: `no_attention` мав найбільший
  середній OOF selection score `0.701556 ± 0.023897`.
- Checkpoint: `results_new/ablation/final/model_best.pt`.
- SHA-256:
  `3dde0e3fa9054c970ae03a07c4dad4228c70b98a0319d474d1575a0dbfd89a01`.
- Конфіг: EMA увімкнено, attention вимкнено, augmentation увімкнено,
  canonical seed 42, chosen epoch і run hashes у `run_manifest.csv`.
- Пороги з pooled OOF seed 42: `tau_arrhythmia=0.10`,
  `tau_noise=0.70`.
- Машиночитний запис: `results_new/ablation/final_config.json`.
- Обмеження: OOF min recall `0.696367` не досяг floor 0.80; критерій
  постфактум не змінювався.

### Інші перевірки

- AUC `0.9328`: 03/04/05 справді мають однакові ваги/p; 06 має інші ваги.
  Точні AUC `0.9328313401` і `0.9328423910`, збіг лише після округлення.
  Доказ: `results_new/ablation/auc_check.md`,
  `auc_check_evidence.json`.
- Правила argmax / 0.50/0.50 / 0.30/0.70:
  `results_new/ablation/threshold_rules.csv` і `threshold_rules.md`.
- Legacy CV/test recall аритмії `0.638049 / 0.865241`; новий reference seed 42
  під однаковим argmax `0.613358 / 0.873151`. Записи-аутсайдери:
  `results_new/ablation/cv_vs_test.md`, `cv_vs_test_outliers.csv`.
- Legacy Macro F1 `0.8564` відтворюється на старому ext_v3; новий reference
  не є тим самим test. Пояснення: `results_new/REPRO.md`.
- 6 літературних кандидатів із DOI та позначенням протоколу:
  `results_new/ablation/literature_candidates.md`.
- Фінальні Python-тести: **61 passed**, 1 warning; лог
  `results_new/ablation/pytest_final.txt`. IDE lint змінених файлів: помилок
  немає.

### Що лишилось

- Сесії 3–4 повинні використовувати тільки `FINAL_CONFIG` вище та справжні
  `window_start/fs`.
- Старі per-window OOF predictions 06 відсутні, тому точні legacy
  record-level OOF recalls неможливо відновити; це не впливає на новий
  повністю збережений OOF.
- Відкрите методичне обмеження: FINAL_CONFIG не виконує OOF recall floor;
  див. `results_new/QUESTIONS.md` Q5.

## Сесія 3 / Етап 3 — SQI (P0)

Статус: **ЗРОБЛЕНО**

### Що робить код

- «Формула 2.2» у репозиторії як рядок відсутня. Реалізація:
  `ai-dsp-service/app/dsp_pipeline.compute_sqi` — частка Welch-потужності
  0,5–8 Гц, нуль якщо `max|x|≥5`.
- Виклик **після** Баттерворта 0,5–8 Гц у `ECGRingBuffer.get_window_result`,
  тому на смугообмеженому сигналі SQI ≈ 1 (SOAP mean 0,98 узгоджується).
- Поріг `0.45` збігається з `cardioguard.alert.sqi-min`; `K` —
  `consecutive-windows` у Java `AlertService`.

### Ключові числа (FINAL_CONFIG, seed 42)

Джерела: `results_new/sqi/summary.csv`, `alerts.csv`, `alignment.json`,
`windows_test.parquet`, `decision.json`.

- Вирівнювання сирих зрізів із `X`: median corr ≈ 1.0; test reconstructed
  22 942 / 29 078 (решта — суміші).
- Noise→Arrhythmia на split_v2 + τ 0.10/0.70: **382**, не 1088.
- З 382 вікон поточний SQI `< 0.45`: **1** (0,26%). Твердження про
  «відсікання 1088» — хибне; треба прибрати з тексту.
- ROC-AUC Noise vs rest (test): (a) 0.931; (b) raw 0.307; QRS 0.847;
  kSQI 0.899.
- Хибні Noise-тривоги test, K=2, θ=0.70: none/a = 63; raw = 62; QRS = 14;
  kSQI = 59. Повний бар'єр (a) = none.

### Ухвалені рішення

- OOF-критерій (AUC≥0.80 і менше false alerts за K=2, ніж none і ніж (a))
  виконав лише **kSQI**. Обрано опцію `pre_filter_ksqi`
  (`decision.json`).
- Типовий код лишається `post_filter`. Новий режим: `SQI_MODE=pre_filter_ksqi`,
  поріг Юдена OOF `KSQI_THRESHOLD=1.9936138513636577`, mapped 0/1 для Java
  `sqi-min=0.45`. Формула: `results_new/sqi/formula.md`.
- **Сесія 4: використовувати `pre_filter_ksqi`** (через env), не legacy
  post-filter як аналітичний бар'єр шуму.
- QRS сильніше ріже тривоги, але OOF AUC 0.758 < 0.80 — не обрано.
- Практичний виграш kSQI малий; це чесне виконання правила, не велике
  клінічне покращення.
- ADC vs production scale: `QUESTIONS.md` Q6.

### Артефакти й тести

- Скрипти: `analyze_sqi.py`, `sqi_analysis.py`; тести:
  `tests/test_sqi_analysis.py` + DSP mode tests.
- Root pytest: **67 passed**; ai-dsp: **46 passed**, coverage 85.90%;
  `results_new/sqi/pytest.txt`.

### Що лишилось

- Сесія 4: стрімінговий ризик-автомат / θ_pat з `FINAL_CONFIG` і
  `SQI_MODE=pre_filter_ksqi`.
- У тексті записки прибрати твердження про відсікання 1088 через SQI<0.45.

## Сесія 4 / Етап 4 — чесні метрики тривог (P0)

Статус: **ЗРОБЛЕНО**

### Факти (Крок 0)

- Крок вікна в коді: **2 с** (`preprocess_data.STEP_SEC`), вікно 10 с.
  Структурна мін. затримка: `10+(K−1)·2` с. Джерело:
  `results_new/alarms/facts.md`.
- Після збереження тривоги `AlertService` скидає лічильник і одразу знову
  приймає CRITICAL; `acknowledge()` не зупиняє автомат. **Refractory /
  дедуплікації немає.** Джерело: `facts.md`,
  `core-service/.../AlertService.java`.

### Виправлення автомата (Крок 1)

- Явний пріоритет: UNRELIABLE → Noise-veto → NORMAL → PRE_ALERT → CRITICAL;
  клас `NOISE` не може дати CRITICAL.
- Мінімум θ_pat=0.35: слайдер UI, `PatientService.normalizeThreshold`,
  SQL CHECK, OpenAPI `minimum: 0.35`.
- Java: `mvn -f core-service test` (JDK 21) → **105 passed**, 0 failures;
  лог `results_new/alarms/mvn_test.txt`.
- Root pytest після змін скрипта: **28 passed** (`tests/`).

### Офлайн-повтор і сітка (Кроки 2–3)

- Вхід: `results_new/sqi/windows_{oof,test}.parquet` + alignment kSQI;
  вирівняно з `.../no_attention/seed_42/{oof,test}_predictions.parquet`
  (test n=29 078).
- Правило вибору записано **до** тесту:
  `results_new/alarms/selection_rule.md`.
- Сітка: θ∈{0.5,0.6,0.7,0.8}, K∈{1,2,3}, SQI∈{none, pre_filter_ksqi};
  `source` ∈ {all, AFDB, MIT-BIH}. Повний CSV:
  `results_new/alarms/alarm_metrics.csv` (144 рядки).

### Робоча точка

- **Не обрана.** Жодна OOF/`all` точка не досягла чутливості епізодів ≥ 0.90.
  Правило не послаблювалось. Джерело:
  `results_new/alarms/operating_point.json`.
- Діагностика (макс. OOF sens → мін. FA/год → менше K):
  **θ=0.5, K=1, SQI=none**.
  - OOF/all: sens `0.7465`, FA/год `217.35`, latency median/p90 `10/12` с
    (епізодів 568, виявлено 424).
  - Test/all (звіт): sens `0.8962`, FA/год `67.16`, latency `10/12` с.
  - OOF/AFDB: sens `1.0000`, FA/год `447.82`.
  - Test/AFDB: sens `1.0000`, FA/год `137.97`.
  Джерело рядків: `alarm_metrics.csv`.

### Ухвалені рішення

- Офлайн Noise-veto за FINAL_CONFIG 0.10/0.70; прод лишається 0.50/0.50
  (`QUESTIONS.md` Q8).
- Refractory не додавався; дедуплікація — чесне обмеження (Q11).
- Епізоди = максимальні серії `y_true=Arrhythmia` (мітка вікна при частці
  ≥0.05); анотації ритму не читались.
- Вибір точки лише на OOF/`all`; AFDB/MIT-BIH лише звіт.

### Артефакти

- `results_new/alarms/{facts,selection_rule,README}.md`
- `alarm_metrics.csv`, `latency.csv`, `operating_point.json`
- `sens_vs_false_per_hour.png`, `latency_hist.png`
- `mvn_test.txt`, `eval.log`

### Що лишилось

- У тексті записки: крок 2 с (не 1 с); прибрати «відсікання 1088»; не
  подавати FA/год як клінічну частоту; не вигадувати end-to-end затримку;
  зазначити, що робоча точка за правилом ≥0.90 на OOF не існує.
- За бажанням окремо: узгодити прод-пороги з FINAL_CONFIG 0.10/0.70.

## Сесія 5 / Етапи 5–6 — продуктивність і дефекти коду

Статус: **ЗРОБЛЕНО**

### Етап 5 — продуктивність

- Backpressure з absolute-rate pacing (`scripts/load_backpressure.py`):
  - 60/20, 20 с: produced 1201 / consumed 411 / dropped 600;
    effective Hz **60.050 / 20.550** (≥95% номіналу); latency p50/p95/p99
    3328.53 / 3342.50 / 3541.04 мс.
    Джерело: `results_new/perf/backpressure_60_20.md`.
  - Ramp 10→30 / consumer 10 Гц, 30 с: effective **19.967 / 10.200** Гц;
    drop 16.36%. Джерело: `backpressure_ramp_10_30.md`.
- RSS ≥10 хв (`scripts/perf_rss_memory.py`): duration 600 с, message JSON
  **1928 B**, RSS **72.54–72.79 MiB** (`message_size_bytes.json`,
  `rss_over_time.csv`).
- Latency microbench (warmup 50, runs 200, CPU): PyTorch mean **8.21** мс,
  ONNX **3.20** мс; вузький симетричний розкид **не** підтверджено
  (`latency_summary.md`).
- k6 + Docker Compose: doctor NFR2 **PASS** (p95≪1000 мс;
  `patients_list` p95≈17.7 мс; `auth_login` p95≈286 мс). SOAP create
  окремо: `soap_report_duration_ms` p95≈168.8 с (бюджет сценарію 360 с).
  Джерело: `results_new/perf/k6_table.md`.
- RR cap: `PEAK_DISTANCE=33` → RR≥330 мс / HR≲182; на test NPZ
  **34.38%** вікон з unconstrained HR>182. HR не вхід класифікатора.
  Джерело: `results_new/perf/rr_cap_note.md`.

### Етап 6 — дефекти

- `SessionMetricsAggregator`: class counts лише на `_field=="hr_bpm"`
  (раз на вікно). SOAP default **30** хв (clamp 5…1440); live step
  `INFERENCE_STEP=100` = **1 с**. Артефакти: `results_new/soap/`.
  Оригінальної Influx-сесії в репо немає (Q12).
- Демо arrhythmia record **201→232** (test split_v2) у
  `generator.py` / `sensor_emulator.py`.
- JaCoCo: **BRANCH 86.96%** (260/299), LINE 97.4%; gate BRANCH≥0.80 у
  `pom.xml`. `mvn -f core-service verify` → **135 tests**, BUILD SUCCESS.
  Джерело: `results_new/coverage/SUMMARY.md`.

### Артефакти

- `results_new/perf/` (+ `README.md`)
- `results_new/soap/`
- `results_new/coverage/`

## Сесія 6 / Етап 7 — безпека й мережа (P1)

Статус: **ЗРОБЛЕНО**

### Мережа

- As-is порти: `results_new/security/ports.md` (5432/8086/19092/11434/8081/8080
  були на хості).
- Default compose: внутрішні порти **не** публікуються; лише
  `frontend-client` `${FRONTEND_PORT:-80}:80`. Override:
  `docker-compose.dev.yml`.
- 443 не піднімався (немає сертифікатів) — Q13 / `limitations.md`.

### Telemetry ingest

- UUID path без міграції + обов’язкові `exp`/`sig` HMAC
  (`TELEMETRY_WS_SECRET`). Тести foreign/expired/missing.
- Документ: `results_new/security/telemetry_token.md`.

### Doctor STOMP `/ws`

- Прибрано `permitAll` для `/ws/**`; фронт додає `access_token`.
- Nginx без `auth_request` — `results_new/security/ws_auth.md`.

### IDOR / TLS docs

- SOAP/PDF foreign-doctor 403 IT; ACL = `loadOwned` (`idor.md`).
- JDBC без `sslmode`; pgcrypto key як bind-param (`db_tls_pii.md`).

### Тести

- `mvn -f core-service verify` → **137 passed**, BUILD SUCCESS.
- ai-dsp pytest для HMAC зелений.

## Сесія 6 / Етап 8 — фільтр і версії (P2)

Статус: **ЧАСТКОВО (lean + versions; full band retrain budget-gated)**

### Фільтр

- Lean аналіз R-амплітуди після bands 0.5–8 / 0.5–25 / 1–40 і trim
  0/400/N=FS: `results_new/filter/` (`scripts/filter_band_edge_analysis.py`).
- Повне перенавчання FINAL_CONFIG на нових смугах (3 seed × 2 NPZ):
  **не виконувалось** (budget після Етапу 7).

### Версії / Spring Boot

- Таблиця: `results_new/versions/versions.md` (офіційні URL).
- Bump 3.3.5 → 4.1.3: **SUCCESS** на `chore/spring-boot-4.1`,
  змерджено в `fix/review-2026-12` (fast-forward `41bf175`).
  `mvn -f core-service verify` → 137 passed. Деталі:
  `results_new/versions/spring_boot_bump.md`.

## Сесія 8 — тривоги v2 і ансамбль (офлайн)

Статус: **ЗРОБЛЕНО** (Java-порт hysteresis пропущено)

### Що перевіряли

- Офлайн-сітка legacy vs гістерезис+refractory на
  `results_new/sqi/windows_{oof,test}.parquet` (seed 42).
- Ансамбль 5 seed `no_attention` + температурне калібрування;
  потім повтор сітки тривог на каліброваних p.
- Нового навчання / інференсу / Docker / k6 не було.
- Правила до тесту: `results_new/alarm_v2/selection_rule_{A,B}.md`.

### Ключові числа (експеримент A)

Джерела: `alarm_v2/chosen_configs.json`, `test_eval.csv`, `bootstrap.csv`.

- legacy обрано на OOF: θ=0.5, K=2, SQI=none; sens `0.7025`,
  FA/год `99.20`.
- hysteresis: **жодна** OOF-точка не досягла sens ≥ 0.70
  (макс. `0.6408`); діагностика FA/год `16.25`.
- Тест: legacy sens `0.8547` / FA/год `24.95`; діагн. hysteresis
  sens `0.7785` / FA/год `14.24`.
- Bootstrap FA ratio нова/legacy: `0.553` CI `[0.338; 0.726]`;
  Δ sens: `−0.075` CI `[−0.096; −0.045]`.
- Висновок: за протоколом покращення **не підтверджено** (немає
  допустимої hysteresis-точки з sens ≥ 0.70 на OOF).

### Ключові числа (експеримент B)

Джерела: `alarm_v2/ensemble_thresholds.json`, `ensemble_metrics.csv`,
`ensemble_bootstrap.csv`.

- T = `1.3933`; пороги ансамблю лишились `0.50/0.50` (floor не виконано).
- Test Macro F1: seed42 `0.8723`; mean-of-5 `0.8720`; ensemble
  `0.8927`; ensemble+T `0.8920`.
- Bootstrap (ensemble − mean-of-5): Δ F1 `+0.021` CI
  `[−0.010; 0.055]` (містить 0); Δ AUC `+0.0033` CI
  `[0.0018; 0.0051]`.
- Калібрування покращило OOF NLL/ECE, але на тесті NLL/ECE гірші за
  сирий ансамбль.

### B2 і Java

- Сітка на каліброваному ансамблі: знову hysteresis без sens ≥ 0.70;
  артефакти `alarm_v2/alarm_ensemble_*`.
- Java `AlertService` з прапорцем hysteresis: **не реалізовано**
  (умова покращення FA при sens ≥ 0.70 на OOF не виконана).

### Артефакти

- Каталог: `results_new/alarm_v2/` (`README.md`, engine, runners,
  CSV/JSON/PNG).
- Pytest: `tests/test_alarm_engine.py` (8 passed).

### Що не зроблено

- Порт hysteresis у Java / `mvn test`.
- Нове навчання, інференс, Docker, k6.
- Push у remote.

## Сесія 8b — діагностика чутливості / метрика v2

Статус: **ЗРОБЛЕНО** (пост-фактум перегляд; файли v1 не змінювались)

### Діагностика OOF

Джерело: `results_new/alarm_v2/diag_missed_oof.md`.

- 35 епізодів: legacy (θ=0.5, K=2) виявив, hysteresis
  (θ_in=θ_out=0.5, K=2, R=0) — ні.
- У **100%** на старті епізоду hysteresis уже був ACTIVE.
- Медіана lead від початку вікна-тригера: 6 с.

### Метрика v2

- Виявлення: `t_alert ∈ [t_ep_start − 10, t_ep_end]`; допуск 10 с
  зафіксовано в `selection_rule_A_v2.md` до сітки.
- OOF: обидва сімейства досягли sens ≥ 0.70.
  - legacy: K=3, SQI=pre_filter_ksqi; FA/год `48.34`; n_alerts `3435`;
    alerts/ep `3.812` (`chosen_configs_v2.json`).
  - hysteresis: θ_in=0.5, θ_out=0.35, K=2, R=30, median5; FA/год
    `5.367`; n_alerts `630`; alerts/ep `0.861`.
- Тест (`test_eval_v2.csv`): legacy FA/год `6.252` / sens `0.8547`;
  hysteresis FA/год `8.728` / sens `0.7751`; alerts/ep `7.491` vs
  `0.758`.
- Bootstrap (`bootstrap_v2.csv`): FA ratio hyst/legacy `1.537` CI
  `[0.278; 3.314]`; Δ sens `−0.080` CI `[−0.112; −0.039]`;
  alerts/ep ratio `0.104` CI `[0.063; 0.157]`.

### Висновок

На OOF v2 дозволяє обрати hysteresis з нижчим FA/год при sens ≥ 0.70.
На тесті для обраної пари FA/год у hysteresis **не менший**; чутливість
нижча. Менше alerts/ep — так. Це не є підтвердженим покращенням FA/год
на hold-out. Деталі: `results_new/alarm_v2/README_v2.md`.

