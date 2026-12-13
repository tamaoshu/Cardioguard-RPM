# Аудит: що з `results_new` реально запускає `docker compose up`

Дата зрізу: 2026-12-13. Режим: лише читання коду, git, `docker compose config` і хешів файлів на диску. Моделі не перенавчались, k6 і прод-стенд не піднімались. Тести не перезапускались: цифри взято зі збережених логів.

Статуси: **[В ПРОДІ]** — код або конфіг дефолтного `docker compose up`; **[ТІЛЬКИ ОФЛАЙН]** — скрипти й артефакти `results_new`, які сервіси не читають; **[ОПЦІЙНО]** — є в коді, але вимкнено, доки не задати env; **НЕ ПІДТВЕРДЖЕНО** — немає файла, метаданих або лога.

Репозиторій git: `C:/Users/yozor/Desktop/history/diploma` (`git rev-parse --show-toplevel`).

---

## 1. Git-стан

Команди виконано в `diploma/`.

| Питання | Факт | Доказ |
|---|---|---|
| Гілка | `fix/review-2026-12` | `git rev-parse --abbrev-ref HEAD` |
| HEAD | `3930ad6c14d88208e0b832785dc4ae6841a6efde` | `git rev-parse HEAD` |
| HEAD = tip гілки | так, обидва ревізії збігаються | `git rev-parse fix/review-2026-12` → той самий SHA |
| База `136921a…` є предком HEAD | так, 50 комітів попереду | `git merge-base --is-ancestor` (exit 0); `git rev-list --count 136921a..HEAD` → `50` |
| Tracked-зміни | немає | `git status`: чисто, крім untracked |
| Untracked на момент аудиту | `results_new/alarm_v2/ensemble_calibrated_oof.parquet`, `results_new/alarm_v2/ensemble_calibrated_test.parquet` | `git status --short` |
| Remote / upstream | remote відсутній (`git remote -v` порожній). Upstream для гілки не налаштований (`fatal: no upstream configured`). Число unpushed-комітів відносно origin **НЕ ПІДТВЕРДЖЕНО**: порівнювати ні з чим. Усі 50 комітів після бази існують лише локально. | `git remote -v`; `git rev-parse --abbrev-ref --symbolic-full-name '@{upstream}'` |

`git log --oneline -30` (від новішого):

```
3930ad6 Сесія 8b: тест v2, bootstrap і підсумок метрики чутливості.
83d2bc5 Сесія 8b: OOF-сітка v2 і вибір конфігурацій до тесту.
ab1f35a Сесія 8b: зафіксувати selection_rule_A_v2 до перерахунку сітки.
8c06f59 Сесія 8b: діагностика OOF-пропусків hysteresis (ACTIVE до епізоду).
407c23f Сесія 8: підсумок alarm_v2, тест ансамблю-тривог і STATE.
926b69c Сесія 8: OOF-сітка тривог на каліброваному ансамблі до тесту.
7e9e4e9 Сесія 8: тест тривог A, bootstrap і метрики ансамблю B.
19e5b82 Сесія 8: пороги й температура ансамблю зафіксовані на OOF.
47aa5fd Сесія 8: OOF-сітка тривог і вибір конфігурацій до тесту.
6dae7c4 Сесія 8: гістерезисний автомат тривог і юніт-тести.
b063a27 Сесія 8: зафіксувати правила вибору A/B до розрахунків.
6036673 Сесія 7: звіт
e822dfe Record Spring Boot 4.1.3 merge into fix/review-2026-12.
41bf175 Migrate core-service to Spring Boot 4.1.3 on chore branch.
a4d088a Add Session 6 Stage 8 lean filter edges, versions table, Boot bump note.
8f92509 Record Session 6 Stage 7 security outcomes in STATE/QUESTIONS.
9438008 Document JDBC TLS stand limits and pgcrypto key logging risk.
71ad036 Add SOAP/PDF foreign-doctor IDOR integration tests.
c288f71 Require JWT for STOMP /ws handshake; document Nginx has no auth.
a07c160 Require HMAC exp+sig for ai-dsp telemetry WebSocket ingest.
c7b3c93 Stop publishing internal ports; expose only Nginx on 80 with dev override.
9bf0b03 Document Compose published ports before network hardening.
f4b3fa4 Refresh Session 5 Maven verify log after BRANCH gate pass.
14440fa Record Session 5 perf and defect outcomes in STATE/ENV.
ff8cdd6 Raise JaCoCo BRANCH gate to 80% and cover low-branch classes.
835ec48 Quantify test windows affected by RR>=330 ms peak distance cap.
105a441 Export k6 doctor/SOAP/auth summaries with per-endpoint latency table.
b4c42f9 Record PyTorch/ONNX inference latency raw runs and summary.
1930c58 Add 10-minute RSS memory profile for BackpressureQueue path.
98a92f9 Count Influx predicted_class once per window for SOAP metrics.
```

`git diff --stat 136921a093f1ba22df3cff626f88dbdcd948c17e HEAD`: **235 files changed, 25489 insertions(+), 328 deletions(-)**.

Групування `git diff --numstat` (сума рядків збігається з `--stat`):

| Група | Файлів | `+` | `-` |
|---|---:|---:|---:|
| core-service | 28 | 982 | 38 |
| ai-dsp-service | 10 | 304 | 10 |
| frontend-client | 2 | 6 | 2 |
| scripts | 6 | 902 | 76 |
| docs | 1 | 7 | 1 |
| results (`results_new` + `results_old`) | 161 | 18138 | 0 |
| кореневі скрипти, `tests/`, `splits/`, `infra/`, `load-tests/` | 24 | 5114 | 184 |
| compose і `.gitignore` | 3 | 36 | 17 |

Файли ваг **не входять у diff**. `.gitignore:54-62` ігнорує `models/*.onnx`, `models/*.pt`, `ai-dsp-service/models/*.{onnx,pt}`, `results_new/ablation/runs/` і `results_new/ablation/final/`. Зміна ONNX/PT на диску не видна в `git diff`.

У diff ai-dsp **немає** `inference_engine.py`. Пороги класифікатора 0.50/0.50 на цій гілці не редагувались.

---

## 2. Що стартує за `docker compose up`

Джерело: `diploma/docker-compose.yml` і `docker compose config` (рендер з `.env` проєкту). Єдиний опублікований порт у рендері: `frontend-client` `published: "80"` / `target: 80`. Рядків `SQI_MODE` і `KSQI_THRESHOLD` у рендері немає.

### Сервіси дефолтного compose

| Сервіс | Образ / збірка | Порт на хост | Мережі |
|---|---|---|---|
| postgres | `postgres:16-alpine` | немає | `backend-secure-net` |
| influxdb | `influxdb:2.7` | немає | `backend-secure-net` |
| redpanda | `redpandadata/redpanda:v24.2.4` | немає (всередині слухає 9092 і 19092) | `backend-secure-net` |
| redpanda-init | той самий образ, `restart: "no"` | немає | `backend-secure-net` |
| ollama | `ollama/ollama:0.5.7` | немає | `backend-secure-net` |
| ollama-init | той самий образ, pull `OLLAMA_MODEL` | немає | `backend-secure-net` |
| ai-dsp-service | build `./ai-dsp-service/Dockerfile` | немає (процес на 8081 всередині) | `backend-secure-net`, `frontend-net` |
| core-service | build `./core-service/Dockerfile` | немає (процес на 8080 всередині) | обидві |
| frontend-client | build `./frontend-client/Dockerfile` | **`${FRONTEND_PORT:-80}:80`** | `frontend-net` |

Volumes: named `postgres_data`, `influx_data`, `redpanda_data`, `ollama_data`; bind `./infra/postgres/init.sql`, `./data:/data:ro` (у ai-dsp), `./ai-dsp-service/models:/app/models:ro`.

ai-dsp env у compose (`docker-compose.yml:121-137`), серед іншого:

- `MODEL_PATH=/app/models/cardio_cnn_lstm.onnx`
- `AUTO_START_GENERATOR=true`
- `TELEMETRY_WS_SECRET=${TELEMETRY_WS_SECRET:-cardioguard-telemetry-ws-dev-secret}`
- `TELEMETRY_WS_TTL_SEC=${TELEMETRY_WS_TTL_SEC:-3600}`
- `LLM_ENABLED=${LLM_ENABLED:-true}`

core-service (`docker-compose.yml:164-181`): `SERVER_PORT=8080`, `SEED_DEMO_DATA=${SEED_DEMO_DATA:-true}`, `SOAP_SESSION_MINUTES=${SOAP_SESSION_MINUTES:-30}`, той самий `TELEMETRY_WS_SECRET`. Java цей секрет **не читає**: пошук `TELEMETRY_WS_SECRET` / `telemetryWsSecret` у `core-service/**/*.java` і `application.yml` — збігів немає. Його читає лише ai-dsp.

Файл `.env` у корені `diploma/` існує (21 ключ). Серед них **немає** `SQI_MODE`, `KSQI_THRESHOLD`, `MODEL_PATH`. Є `SOAP_SESSION_MINUTES=30` і `LLM_ENABLED=true` — ті самі значення, що й дефолти compose. Секрети з `.env` у цей звіт не копіювались.

### `docker-compose.dev.yml`

Сам по собі стек не стартує. Підключається другим файлом: коментар у `docker-compose.dev.yml:1-2`. Додає публікацію портів:

| Сервіс | Порти на хост |
|---|---|
| postgres | `5432:5432` |
| influxdb | `8086:8086` |
| redpanda | `19092:19092`, `18082:18082`, `18081:18081` |
| ollama | `${OLLAMA_PORT:-11434}:11434` |
| ai-dsp-service | `${AI_DSP_PORT:-8081}:8081` |
| core-service | `${CORE_SERVICE_PORT:-8080}:8080` |

### Змінні, що змінюють поведінку

`INFERENCE_STEP` і `PEAK_DISTANCE` **не є env**. Це константи Python.

| Ім'я | Де задано | Дефолт | Хто читає | У дефолтному compose |
|---|---|---|---|---|
| `SQI_MODE` | `ai-dsp-service/app/config.py:58` | `post_filter` | `main.py:76-90` → `SessionManager` → `resolve_sqi` (`dsp_pipeline.py:151-164`) | не передається → код лишає `post_filter` **[В ПРОДІ]** |
| `KSQI_THRESHOLD` | `config.py:59-61`; дубль константи `dsp_pipeline.py:37` | `1.9936138513636577` | `resolve_sqi` лише якщо mode = `pre_filter_ksqi` (`dsp_pipeline.py:158-160`) | не передається. Число лежить у дефолті Settings, на бал SQI в дефолтному режимі не впливає **[ОПЦІЙНО]** |
| `MODEL_PATH` | compose `docker-compose.yml:128`; інакше `config.py:36-38` | `/app/models/cardio_cnn_lstm.onnx` у контейнері | `main.py:49` `CardioInferenceEngine` | так **[В ПРОДІ]** |
| `TELEMETRY_WS_SECRET` | compose ai-dsp і core; `config.py:63-66` | `cardioguard-telemetry-ws-dev-secret` | `telemetry_ws_auth.py:22-47`, виклик `main.py:245-250` | так, обов'язковий для ingest **[В ПРОДІ]** |
| `TELEMETRY_WS_TTL_SEC` | compose; `config.py:67` | `3600` | `issue_query` (клієнт/емулятор); сервер перевіряє `exp`, не цей TTL окремо | так |
| `AUTO_START_GENERATOR` | compose `"true"`; `config.py:44` | `True` | `main.py:94-98` | так **[В ПРОДІ]** |
| `SOAP_SESSION_MINUTES` | compose; `application.yml:72`; `.env` = `30` | `30` | `SoapReportService.java:58-60` через `cardioguard.soap.default-session-minutes` | так **[В ПРОДІ]** |
| `SEED_DEMO_DATA` | compose; `application.yml:44` | `true` | `cardioguard.seed.enabled` | так |
| `cardioguard.alert.pre-alert-floor` | `application.yml:40` | `0.35` | `AlertService.java:148` | не env, зашито в yml **[В ПРОДІ]** |
| `cardioguard.alert.consecutive-windows` (K) | `application.yml:41` | `2` | `AlertService.java:120` | так **[В ПРОДІ]** |
| `cardioguard.alert.sqi-min` | `application.yml:42` | `0.45` | `AlertService.java:149` | так **[В ПРОДІ]** |
| θ пацієнта | `PatientProfile.java:43` поле `0.70`; SQL `infra/postgres/init.sql:22-23` | `0.70`, CHECK `0.35…0.95` | `AlertService.java:104-105`; `PatientService.normalizeThreshold` `PatientService.java:130-135` | так **[В ПРОДІ]** |
| `INFERENCE_STEP` | `dsp_pipeline.py:24` | `100` семплів = 1 с при `FS=100` | `consume_step` `dsp_pipeline.py:294-304` | константа, env її не перекриває **[В ПРОДІ]** |
| `PEAK_DISTANCE` | `dsp_pipeline.py:27` | `33` | `compute_cardio_metrics` (RR/HR, не класифікатор) | константа **[В ПРОДІ]** |
| `STEP_SEC` | `preprocess_data.py:20` | `2.0` | офлайн-скрипти (`eval_alarms.py`, `alarm_v2/`) | сервіси compose цей модуль не імпортують **[ТІЛЬКИ ОФЛАЙН]** |
| `TAU_AFIB` / `NOISE_OVERRIDE_THRESHOLD` | `inference_engine.py:19-20` | `0.50` / `0.50` | `apply_decision_thresholds` `inference_engine.py:44-59` | константи, не env **[В ПРОДІ]** |

---

## 3. Модель у проді

Дефолтний процес вантажить **ONNX**, не `.pt`.

- Шлях у контейнері: `/app/models/cardio_cnn_lstm.onnx` (`docker-compose.yml:128`), з хоста `./ai-dsp-service/models` (`docker-compose.yml:140`).
- Той самий дефолт поза compose: `config.py:36-38`, `inference_engine.py:24-26`.
- Файл на диску: `ai-dsp-service/models/cardio_cnn_lstm.onnx`.
- SHA-256: `740d0e402af4885308e9b02ae7f0523606db5d6f08a0df9ca23416edc9004e0f`.
- Розмір 1 112 891 байт. mtime **2026-12-02 17:33:05**.
- Формат: ONNX, IR 8, opset 17. Виходи графа: `logits`, `attention`. `metadata_props` порожні — всередині файла немає імені checkpoint і немає дати експорту.
- Байт-в-байт той самий файл лежить у `ai-dsp-service/models/cardio_model.onnx`, `models/cardio_cnn_lstm.onnx`, `models/cardio_model.onnx` (той самий SHA). `inference_engine.py:66-68` підставить `cardio_model.onnx` лише якщо `cardio_cnn_lstm.onnx` відсутній. Зараз обидва є і однакові.

### Це не FINAL_CONFIG і не файл `07_no_attention`

| Файл | SHA-256 | Що в метаданих / графі |
|---|---|---|
| `results_new/ablation/final/model_best.pt` | `3dde0e3fa9054c970ae03a07c4dad4228c70b98a0319d474d1575a0dbfd89a01` (збігається з `final_config.json:22` і `STATE.md:145-146`) | `use_attention=False`, архітектура `CNN-BiLSTM-avg+max`, epoch 10, seed 42, `calibrated_tau=0.1`, `noise_override_threshold=0.7`, `classifier.0.weight` форма `(64, 256)`, параметрів `attention.*` = 0. mtime **2026-12-12 16:52:50** |
| `results_new/ablation/runs/no_attention/seed_42/model_best.pt` | `e30a53ca6d394cc124aa8cd36b4c6b31f8107f9cd2b6ca87efebee1f201a4ee4` (збігається з рядком `no_attention,42` у `run_manifest.csv`) | ті самі ваги, що й `final/model_best.pt`: 46/46 тензорів, max abs **0.0**. Інший SHA, бо `run_ablation.py:225-233` копіює файл і дописує `calibrated_tau` / `noise_override_threshold` перед `torch.save`. У seed-42 ці пороги ще `0.5/0.5` |
| `ai-dsp-service/models/model_best.pt` (і `models/model_best.pt`, і `docs/model_comparison/06_patient_cv/model_best.pt`) | `3d77f1fa919037b37c65a6e41c5615d80abe6fa4d0ebf2b61c000b41100ae263` | архітектура `CNN-BiLSTM-TemporalAttention+avg+max`, epoch 12, seed 42, protocol `5-fold StratifiedGroupKFold OOF…`, `ema_decay=0.999`, `calibrated_tau=0.5`, `noise_override_threshold=0.5`, `classifier.0.weight` `(64, 384)`, 3 тензори `attention.*`. mtime pt **2026-12-01 17:50:57**. Це legacy `06_patient_cv`, не split_v2 FINAL |
| `docs/model_comparison/06_patient_cv/cardio_cnn_lstm.onnx` | `c2a143bbfe9ac96f82885091c3e8d393723ce1cba8f75824fb37e70a98a44152` | mtime **2026-12-01 17:50:06**. **Не** дорівнює продовому ONNX |
| `docs/model_comparison/07_no_attention/cardio_cnn_lstm.onnx` | `b04b1e45ba7466ce3871b605d7b5f62d62619bda2a7bb6e65072da179c3c2787` | інший розмір (1 010 765). Стара абляція 07, не FINAL_CONFIG |

Порівняння тензорів прод-ONNX із legacy pt `3d77f1fa…` (onnx 1.23.1 + torch 2.11.0+cu128, CPU, без навчання):

| Тензор | Результат |
|---|---|
| `classifier.0.weight` `(64, 384)` | max abs **0.0** проти `model.classifier.0.weight` |
| `classifier.4.weight` | max abs **0.0** |
| `attention.projection.weight` | max abs **0.0** проти `onnx::MatMul_467` (транспонований) |
| `attention.projection.bias` | max abs **0.0** |
| `attention.score_vector.weight` | max abs **0.0** проти `onnx::MatMul_468` (транспонований) |
| `features.0.weight` проти `onnx::Conv_371` | max abs **2.52** — сирі Conv не збігаються |

Ненульова різниця Conv очікувана для експорту з `do_constant_folding=True` (`train.py:537-549`): BatchNorm згортається в згортку, імена ініціалізаторів стають `onnx::Conv_*` / `onnx::LSTM_*`. Повної рівності всіх 45 тензорів state_dict з 23 ініціалізаторами ONNX **немає** і через пакування LSTM (`onnx::LSTM_421` має форму `(2, 512)`, а не `weight_ih_l0`).

Висновок, який хеші дозволяють: прод-ONNX містить **навчений** шар уваги (12 вузлів `/model/attention/projection/MatMul`, `Tanh`, `score_vector/MatMul`, `Softmax`, …) і голова класифікатора та ваги уваги **збігаються** з legacy checkpoint SHA `3d77f1fa…`. FINAL_CONFIG (SHA `3dde0e3f…`, голова `(64, 256)`, уваги немає) цим файлом бути не може: інша архітектура, інший SHA, mtime на 10 днів пізніше за ONNX.

Хто експортував саме цей ONNX: функція `export_onnx` у `train.py:527-549` пише `logits` + `attention`, opset 17. Точної команди й commit для файла `740d0e40…` у репозиторії немає (файл у gitignore, `metadata_props` порожні). mtime **2026-12-02 17:33:05** пізніший за ONNX у `06_patient_cv` (2026-12-01). Це повторний експорт тієї ж сім'ї ваг, не копія байтів `06_patient_cv/cardio_cnn_lstm.onnx`.

### Attention, ансамбль, температура

- **Attention у проді: так, навчений шар.** Граф вище. Тест `test_smoke_pipeline.py:84-101` лише перевіряє, що вектор уваги існує, невід'ємний і сумується в 1. Однаковий вектор дає і `use_attention=False` (`model.py:143-146`, рівномірні ваги). Тому тест сам по собі шар не доводить; доводять вузли `/model/attention/*` і збіг ваг із pt.
- EMA в рантаймі окремим модулем **немає**. У метаданих legacy pt є `ema_decay=0.999` — це слід навчання, не крок інференсу.
- Ансамбль 5 seed і температура `T=1.3933` живуть у `results_new/alarm_v2/` (`ensemble_thresholds.json`, `run_ensemble.py`). У `ai-dsp-service/app/` згадка `temperature` є лише в запиті до Ollama (`llm_assistant.py:323`, `temperature: 0.1`) — це семплінг тексту SOAP, не калібрування softmax. **[ТІЛЬКИ ОФЛАЙН]** для ансамблю і `T`.

`final/model_best.pt` на диску є, але gitignore не пускає його в коміт, і compose на нього не вказує.

---

## 4. Пороги й логіка тривог

### Класифікація в ai-dsp: 0.50 / 0.50

`inference_engine.py:19-20`:

```python
TAU_AFIB = 0.50
NOISE_OVERRIDE_THRESHOLD = 0.50
```

`apply_decision_thresholds` (`inference_engine.py:55-59`): спочатку Noise, якщо `p_noise >= 0.50`, інакше AFib/Arrhythmia, якщо `p_arr >= 0.50`, інакше Normal. Пороги `0.10/0.70` з `final_config.json:16-19` цей клас не читає. Файл `inference_engine.py` не входить у diff відносно бази `136921a`.

Це збігається з формулюванням STATE сесії 4 (`STATE.md:292-293`) і `QUESTIONS.md` Q8: офлайн-сітка на 0.10/0.70, прод лишається 0.50/0.50. **[В ПРОДІ]** = 0.50/0.50. **[ТІЛЬКИ ОФЛАЙН]** = 0.10/0.70.

Окремо від класифікатора: θ пацієнта за замовчуванням **0.70** (`PatientProfile.java:43`, демо в `application.yml:56` і `:62`). Це поріг CRITICAL у Java, не τ класифікатора.

### AlertService

Пріоритет у `classifyRisk` (`AlertService.java:147-165`), зверху вниз:

1. **UNRELIABLE** — `alertBlocked` або `sqi < sqi-min` (0.45).
2. **Noise-veto** — `predictedClass` дорівнює `NOISE` (без урахування регістру): CRITICAL неможливий. Якщо `p_arr < floor` → `NORMAL`, інакше `PRE_ALERT`. Лічильник у гілці `else` скидається (`AlertService.java:142-144`).
3. **NORMAL** — `p_arr < pre-alert-floor` (0.35).
4. **PRE_ALERT** — `floor <= p_arr < θ`.
5. **CRITICAL** — `p_arr >= θ`.

K = `consecutive-windows` = **2** (`application.yml:41`). Лічильник росте лише на `CRITICAL`. Після `save` одразу `counter.set(0)` (`AlertService.java:135`). `acknowledge` (`AlertService.java:78-87`) ставить `acknowledged=true` і автомат не зупиняє.

`resetConsecutiveCritical` викликається при видаленні пацієнта (`PatientController.java:81`) і при очищенні демо-записів (`DemoPatientResetService`). Це не refractory і не дедуплікація за часом.

Гістерезису (θ_in/θ_out), refractory `R` і median-smooth у `AlertService.java` немає. Офлайн-автомат — `results_new/alarm_v2/alarm_engine.py`. STATE сесії 8 (`STATE.md:456-458`) це підтверджує: порт у Java не робився. **[ТІЛЬКИ ОФЛАЙН]**.

Мінімум θ = 0.35 **[В ПРОДІ]**:

- `PatientService.java:132` — відхилення, якщо значення `< 0.35` або `> 0.95` (відсотки `> 1` діляться на 100).
- SQL CHECK `infra/postgres/init.sql:22-23` і тест-схема `core-service/src/test/resources/schema-init.sql:22-23`.
- OpenAPI `docs/api/openapi.yaml:811` (`minimum: 0.35`).
- Слайдер `frontend-client/src/components/GeneratorControl.tsx:136` `min={0.35}`.
- Floor у правилах ризику: `application.yml:40`.

Дефолт нового пацієнта, якщо поріг не передали: `0.70` (`PatientService.java:79`).

### Який крок керує затримкою в проді

Дві різні константи:

| Константа | Значення | Де працює |
|---|---|---|
| `preprocess_data.STEP_SEC` | 2 с (`preprocess_data.py:19-22`, вікно 10 с) | офлайн NPZ, `eval_alarms.py`, `alarm_v2`. У `docker compose` не імпортується |
| `INFERENCE_STEP` | 100 семплів / `FS=100` = **1 с** (`dsp_pipeline.py:14,24`) | live ring buffer. Саме він вирішує, коли з'явиться наступне повідомлення, яке Java порахує як одне вікно для K |

Java K не знає секунд. Вона рахує повідомлення `windowReady` (`AlertService.java:91-92,118-120`). Темп цих повідомлень задає `consume_step(INFERENCE_STEP)` (`dsp_pipeline.py:294-304`, виклик з `pipeline.py:230`).

Розрахунок для поточного K = 2, потік 100 Гц, холодний буфер:

- Місткість буфера `CAPACITY = 1400` (`dsp_pipeline.py:23`). `is_ready` вимагає `len >= 1400` (`dsp_pipeline.py:275-277`).
- 1400 / 100 Гц = **14 с** до першого вікна.
- Вікно інференсу — останні `WINDOW_SAMPLES = 1000` семплів = 10 с (`dsp_pipeline.py:348`). Попереду них `TRANSIENT_SAMPLES = 400` = 4 с (`dsp_pipeline.py:25`).
- Наступні вікна — кожні 100 семплів = 1 с.
- CRITICAL має повторитись K разів. Друге вікно через 1 с. Запис тривоги на другому: **14 + (2−1)×1 = 15 с** від старту неперервного потоку, якщо обидва вікна CRITICAL.

Формула офлайн-звітів `10 + (K−1)×2` (`results_new/alarms/facts.md:11`) для K=2 дає 12 с. Вона описує hop NPZ, не live-сервіс. Для вже заповненого буфера структурний мінімум live такий: довжина вікна 10 с плюс `(K−1)` кроків по 1 с = **11 с** від початку першого з K вікон до моменту запису. Холодний старт довший на 4 с transient (15 с від t=0).

---

## 5. SQI у проді

Дефолтний режим: **`post_filter`** **[В ПРОДІ]**.

- Константа і дефолт Settings: `dsp_pipeline.py:32-34`, `config.py:57-58`.
- Перемикання: env `SQI_MODE`. Дозволені рядки `post_filter` і `pre_filter_ksqi` (`main.py:76-79`). Невідоме значення скидається в `post_filter`.
- Compose цю змінну не передає. У `.env` її немає. Контейнер не копіює `.env` (`ai-dsp-service/Dockerfile` копіює `requirements-runtime.txt`, `app/`, `models/`).

`pre_filter_ksqi` **[ОПЦІЙНО]**: `resolve_sqi` (`dsp_pipeline.py:158-160`) рахує kurtosis сирого вікна і мапить у `{0.0, 1.0}` порогом `KSQI_THRESHOLD`, щоб Java й далі порівнювала з `sqi-min=0.45` (`dsp_pipeline.py:138-148`).

Число `1.9936138513636577` є дефолтом коду (`config.py:59-61`, `dsp_pipeline.py:37`). У дефолтному запуску воно **не змінює** бал: гілка `post_filter` викликає `compute_sqi(filtered_window)` і поріг kSQI не читає (`dsp_pipeline.py:164`).

### Legacy SQI після Баттерворта

Так для дефолтного шляху. `get_window_result` (`dsp_pipeline.py:347-365`):

1. `bandpass_filter` зі смугою `F_LOW=0.5`, `F_HIGH=8.0` (`dsp_pipeline.py:16-18,347`).
2. `resolve_sqi(..., mode=post_filter)` рахує `compute_sqi` **на відфільтрованому** вікні (`dsp_pipeline.py:360-364,164`).
3. `compute_sqi` (`dsp_pipeline.py:100-123`) — частка Welch-потужності в тій самій смузі 0.5–8 Гц; `0`, якщо `max|x| >= 5`.

Окремий перегляд осцилографа фільтрує 0.5–40 Гц (`dsp_pipeline.py:307-308`) і в SQI інференсу не йде.

Числове «майже нічого не відсікає» на live SOAP-сесії цим аудитом **не перераховувалось**. Офлайн-вимір на test split_v2 уже лежить у `results_new/sqi/summary.csv`, рядок `test,sqi_a_current`: `mean_all=0.924477`, `n_noise_to_arr=382`, `n_noise_to_arr_below_0_45=1`, `legacy_1088_reproduced=False`. Середнє не дорівнює 1. Поріг 0.45 відсікає 1 з 382 вікон Noise→Arrhythmia на цьому наборі. Формулювання STATE «SQI ≈ 1 (SOAP mean 0,98)» (`STATE.md:194`) цим csv не підтверджене: у таблиці mean_all тесту 0.924, окремого SOAP-експорту в репозиторії немає (Q12 у `QUESTIONS.md`).

---

## 6. Безпека й мережа

### Порти дефолтного compose

На хост опубліковано лише **80** (`docker-compose.yml:204-205`; `docker compose config` → `published: "80"`). Postgres 5432, Influx 8086, Redpanda 19092, Ollama 11434, ai-dsp 8081, core 8080 у дефолтному файлі **без** `ports:`. Вони з'являються лише з `docker-compose.dev.yml`.

### HMAC на telemetry ingest

Обов'язковий на дефолтному шляху. `main.py:239-255`: до обробки кадрів `verify_telemetry_ws` вимагає `exp` і `sig`. Порожній секрет, пропущений `exp`/`sig`, прострочений `exp` і чужий підпис повертають `ok=False` (`telemetry_ws_auth.py:30-46`). Клієнт отримує close `1008` з `unauthorized:…`.

Тести (існують у дереві; цей аудит їх не перезапускав):

- Юніт: `ai-dsp-service/tests/test_telemetry_ws_auth.py` — valid, missing/bad sig, expired, foreign token, roundtrip (`test_verify_rejects_missing_and_bad_sig`, `test_verify_rejects_expired`, `test_verify_rejects_foreign_token_signature`).
- HTTP/WS: `test_ws_ingest.py:118-148` — foreign sig, expired, і URL без query; очікується close 1008.

Прапорця «вимкнути HMAC» у compose немає.

### `/ws` лікаря

`SecurityConfig.java:39-42`: `permitAll` лише для `/actuator/health`, `/actuator/info` і `POST /api/auth/login|/api/auth/refresh`. Далі `anyRequest().authenticated()`. Окремого `permitAll` для `/ws/**` немає.

`JwtAuthFilter.java:57-66` бере Bearer і, якщо його немає, query `access_token`.

Фронт: `frontend-client/src/ws/stompClient.ts:6-11` додає `?access_token=` до `ws(s)://<host>/ws`.

Nginx (`frontend-client/nginx.conf:25-32`) проксує `/ws` на `core-service:8080` **без** `auth_request`. Перевірка JWT — у Spring, не в Nginx. Це збігається з `results_new/security/ws_auth.md` і `limitations.md:11-14`.

OpenAPI цьому суперечить і в рантайм не входить: `docs/api/openapi.yaml:578` досі каже, що `/ws/**` дозволено без JWT, `security: []` на рядку 579.

### TLS / 443

Немає. `nginx.conf:2` — `listen 80`. У `frontend-client/nginx.conf` немає `listen 443` і `ssl_certificate`. Пошук `listen 443` / `ssl_` по `*.conf,yml,yaml` — збігів немає. Обмеження зафіксоване в `results_new/security/limitations.md:3`. JDBC URL у compose — `jdbc:postgresql://postgres:5432/...` без `sslmode` (`docker-compose.yml:166`).

---

## 7. Версії

Те, що зашито в файли, з яких збирається образ. Діапазони `>=` у requirements — не пін образу: `pip install` під час `docker build` візьме актуальний сумісний реліз. Хостовий freeze з `results_new/ENV.md` — середовище експериментів, не шар Docker.

| Компонент | Дефолтний запуск | Джерело |
|---|---|---|
| Spring Boot | **4.1.3** | `core-service/pom.xml:8-12` |
| Java | **21** (build `maven:3.9.9-eclipse-temurin-21`, runtime `eclipse-temurin:21-jre`) | `pom.xml:21`; `core-service/Dockerfile:1,7` |
| Python у контейнері ai-dsp | **3.11** (`python:3.11-slim`) | `ai-dsp-service/Dockerfile:1` |
| Python хоста, яким ганяли pytest у логах | **3.14.4** | шапка `results_new/ablation/pytest_final.txt:9` |
| React | `^19.3.1` | `frontend-client/package.json:17` |
| Node / Nginx образів фронта | `node:22-alpine`, `nginx:1.27-alpine` | `frontend-client/Dockerfile:1,8` |
| Postgres | `postgres:16-alpine` | `docker-compose.yml:3` |
| InfluxDB | `influxdb:2.7` | `docker-compose.yml:21` |
| Redpanda | `redpandadata/redpanda:v24.2.4` | `docker-compose.yml:42` |
| Ollama | `ollama/ollama:0.5.7`, модель `${OLLAMA_MODEL:-qwen2.5:14b}` | `docker-compose.yml:83,105` |
| ONNX Runtime у **образі** | обмеження `onnxruntime>=1.16` | `ai-dsp-service/requirements-runtime.txt:5`. Точний пін у образі **НЕ ПІДТВЕРДЖЕНО** (немає lockfile в COPY) |
| ONNX Runtime на **хості** експериментів | 1.30.0 | `import onnxruntime` під час цього аудиту; те саме в `results_new/versions/versions.md:19` і `perf/latency_summary.md` |
| JaCoCo | 0.8.12; gate LINE і BRANCH по 0.80 на BUNDLE | `pom.xml:23-24,171-179` |

STATE про bump 3.3.5 → 4.1.3 (`STATE.md:406-408`) збігається з поточним `pom.xml`. Лог `results_new/versions/spring_boot_4_1_verify.txt:58` містить `Spring Boot :: (v4.1.3)` і `Tests run: 137`. Старіший лог `results_new/coverage/mvn_verify.txt:116` ще показує `v3.3.5` — це зріз Сесії 5, не поточний pom.

### Що в тексті записки застаріло

Файл пояснювальної записки (docx/pdf/tex) у дереві `C:\Users\yozor\Desktop\history` **відсутній**. Чи оновлено поданий текст записки — **НЕ ПІДТВЕРДЖЕНО**.

У репозиторії лишились тексти зі старим описом:

| Текст | Що вже не збігається з кодом |
|---|---|
| `core-service/README.md:3` | «Spring Boot 3.3». Pom — 4.1.3. Файл не входив у diff від `136921a` |
| `docs/api/openapi.yaml:578-579` | «`/ws/**` дозволено без JWT». `SecurityConfig.java:39-42` цього permitAll не має |
| `docs/model_comparison/06_patient_cv/README.md:36` | 06 з увагою і порогами 0.50/0.50 названо основною моделлю комплексу на `dataset_test_ext_v3.npz`. Для **запуску** це досі правда (розділ 3). Для протоколу split_v2 / FINAL_CONFIG — ні |
| `docs/model_comparison/07_no_attention/README.md` | інший експеримент (hold-out, epoch 4, ext_v3). Це не checkpoint `3dde0e3f…` |
| `reports/chapter3_metrics.md` (gitignore, рядок 68) | n=32053, пороги 0.50, матриця з **1088**, «CNN–BiLSTM–Attention», latency PyTorch 6.637 мс / ONNX 3.121 мс. Сесія 5 міряла інші latency (`STATE.md:329-331`: 8.21 / 3.20 мс) |

STATE сама просить прибрати з записки «відсікання 1088», крок «1 с» як єдиний крок сегментації і подачу FA/год як клінічної частоти (`STATE.md:239,307-310`). Цей аудит текст записки не бачив, тому не підтверджує, що правки внесені.

---

## 8. Тести й покриття

Перезапуск не робився. Зрізи різні за датою, скоупом і версією Boot. Однакові імена «pytest» / «mvn» позначають різні команди.

### Python

| Число в STATE | Що є на диску | Скоуп |
|---|---|---|
| 54 passed, coverage 86.09% (сесія 1) | `results_new/split_audit/pytest.txt:28-29`: `54 passed`, `Total coverage: 86.09%` | повний транскрипт pytest |
| 61 passed (сесія 2) | `results_new/ablation/pytest_final.txt:59`: `61 passed, 1 warning in 52.79s`. TOTAL coverage у тому ж файлі **46%** (рахується й `train.py` / `train_cv.py`) | повний транскрипт |
| 67 passed і 46 passed, ai-dsp coverage 85.90% (сесія 3) | `results_new/sqi/pytest.txt` — **три рядки-нотатка**, не вивід pytest: «Root suite: 67 passed», «ai-dsp-service: 46 passed… 85.90%», дата 2026-12-12 | сирого лога немає |
| 28 passed у `tests/` (сесія 4) | пошук `28 passed` по `results_new` знаходить лише `STATE.md:263` | лога немає. **НЕ ПІДТВЕРДЖЕНО** збереженим виводом |
| 8 passed `test_alarm_engine.py` (сесія 8) | лише `STATE.md:464` | лога немає. **НЕ ПІДТВЕРДЖЕНО** |
| 80 passed, coverage 86.07% | `results_new/VERIFY.md:6` і `ENV.md:59` описують команду `pytest tests/ ai-dsp-service/tests/ -q` | сирого лога в `results_new` немає |

46 і 28 не є розбиттям 67 і не є розбиттям 61. 67 і 46 у нотатці сесії 3 — два окремі прогони (root і ai-dsp). 28 — пізніше й лише каталог `tests/`, без лога. 80 — ще пізніший спільний прогін `tests/` + `ai-dsp-service/tests/`, теж без транскрипта. Суперечать одне одному лише якщо читати їх як один і той самий прогін.

### Java і JaCoCo

| Число | Лог | Boot у тому лозі |
|---|---|---|
| 105 passed | `results_new/alarms/mvn_test.txt:202` `Tests run: 105, Failures: 0` ; `:209` `BUILD SUCCESS`. У тому ж файлі рядок 104: `Spring Boot :: (v3.3.5)` | 3.3.5, команда `test` (сесія 4) |
| 135 tests, BRANCH 86.96%, LINE 97.4% | `results_new/coverage/mvn_verify.txt:227` `Tests run: 135` ; `:116` Boot **v3.3.5** ; `:244` coverage checks met. `coverage/SUMMARY.md:1-6` прив'язує 86.96% до цього прогону | 3.3.5, `verify` (сесія 5) |
| Перерахунок csv | цей аудит: сума `results_new/coverage/jacoco.csv` (65 рядків класів) BRANCH **260/299 = 0.869565**, LINE **1122/1152 = 0.973958**, INSTRUCTION **4948/5079 = 0.974208** | той самий csv сесії 5, не прогін 137 |
| 137 passed | `results_new/versions/spring_boot_4_1_verify.txt:182` `Tests run: 137` ; `:58` Boot **v4.1.3** ; `:2131` `All coverage checks have been met` ; `:2133` `BUILD SUCCESS` | 4.1.3. Відсотка гілок у лозі **немає**. Нового `jacoco.csv` після 137 тестів у `results_new/coverage/` немає (`VERIFY.md:27-28`) |

105, 135 і 137 — три успішні прогони в різні моменти (додаткові тести безпеки й bump Boot між ними). 86.96% / 97.4% виміряні на прогоні **135 / Boot 3.3.5**. Gate у поточному `pom.xml:171-179` вимагає і LINE, і BRANCH ≥ 0.80; лог 4.1.3 каже, що check пройдено, але нове відношення гілок **НЕ ПІДТВЕРДЖЕНО** числом.

STATE (`STATE.md:348-349` і `:389`) викладає 86.96% і 137 у різних сесіях і не стверджує, що 86.96% пораховано на 137 тестах. Змішування цих чисел в одну цифру покриття було б помилкою читача. `REPORT.md:75-77` уже розділяє зрізи.

---

## 9. Офлайн-результат і код

| Твердження STATE | Де в коді / на диску | Статус | Доказ |
|---|---|---|---|
| FINAL_CONFIG: `no_attention`, EMA, τ 0.10/0.70, SHA `3dde0e3f…` | Файл `results_new/ablation/final/model_best.pt` є; метадані `use_attention=False`, `calibrated_tau=0.1`, `noise_override_threshold=0.7`, `ema_decay=0.999`. `docker compose` вантажить інший ONNX | **[ТІЛЬКИ ОФЛАЙН]** як модель сервісу. Файл експерименту на диску є | `final_config.json`; розділ 3; `MODEL_PATH` у `docker-compose.yml:128` |
| split_v2, немає перетину пацієнтів | `splits/split_v2.json` читають `prepare_extended_dataset.py`, `train.py`, `train_cv.py`. Жоден сервіс compose цей json не відкриває. Аудит перетину груп цим прогоном не перераховувався; STATE і `VERIFY.md:13` посилаються на `ablation/split_v2_audit/` | **[ТІЛЬКИ ОФЛАЙН]** для відсутності перетину. На live-класифікацію split не впливає | grep `split_v2` по `*.py,yml,java,ts,tsx`: збіги в скриптах навчання й коментарі генератора, не в `AlertService` / `inference_engine` |
| SQI `pre_filter_ksqi` | Реалізовано, дефолт `post_filter` | **[ОПЦІЙНО]** | розділ 5 |
| Noise-veto і мінімум θ=0.35 | `AlertService.java:152-155`; `PatientService.java:132`; SQL CHECK; слайдер | **[В ПРОДІ]** | розділ 4 |
| Гістерезис + refractory | `results_new/alarm_v2/alarm_engine.py`, тести `tests/test_alarm_engine.py`. У `AlertService.java` після save лише `counter.set(0)` | **[ТІЛЬКИ ОФЛАЙН]** | `STATE.md:456-458` збігається з кодом |
| Ансамбль 5 seed + температура | `results_new/alarm_v2/run_ensemble.py`, `ensemble_thresholds.json` (`T=1.3933` у STATE). У app-сервісі немає | **[ТІЛЬКИ ОФЛАЙН]** | розділ 3 |
| Demo record 232 у `generator.py` / `sensor_emulator.py` | `generator.py:46-48` `"arrhythmia": 232`; `sensor_emulator.py:42-44` те саме. `AUTO_START_GENERATOR=true`. `data/raw/232.csv` на диску є (`Test-Path` → True). Якщо csv не прочитається, генератор падає в synthetic (`generator.py:193-195`) | **[В ПРОДІ]** як id профілю arrhythmia в коді, який стартує разом із ai-dsp | `docker-compose.yml:130`; `Dockerfile` копіює `app/` |
| `SessionMetricsAggregator` рахує клас лише на `hr_bpm` | `SessionMetricsAggregator.java:209-217` | **[В ПРОДІ]** | той рядок |
| SOAP default 30 хв | `application.yml:72`, compose, `.env`, clamp 5…1440 у `SessionMetricsAggregator.java:45`, вибір хвилин у `SoapReportService.java:58-60` | **[В ПРОДІ]** | розділ 2 |
| Пороги класифікатора прода 0.50/0.50 | `inference_engine.py:19-20` | **[В ПРОДІ]** | розділ 4 |
| K=2, sqi-min=0.45, floor=0.35 | `application.yml:40-42` | **[В ПРОДІ]** | розділ 4 |
| HMAC exp/sig, JWT на `/ws`, лише порт 80, без 443 | розділ 6 | **[В ПРОДІ]** | розділ 6 |
| Повне перенавчання FINAL_CONFIG на інших смугах фільтра | STATE сесія 6: не виконувалось | **НЕ ПІДТВЕРДЖЕНО** як відсутність інших checkpoint-ів поза переліченими шляхами; у перелічених шляхах окремого retrain-артефакта немає. Смуга інференсу лишилась 0.5–8 Гц | `dsp_pipeline.py:16-18`; `STATE.md:400-401` |

---

## 10. Три різні «FA/год» — не одна величина

Знаменник годин у всіх трьох test-рядках однаковий: `hours=16.154444444444444` (тривалість test-вікон split_v2). Чисельник — різні правила тривоги. Жодне з чисел не пораховане на продовому ONNX і на порогах 0.50/0.50: сітки сидять на прогнозах `no_attention` seed 42.

| Число | Де рядок | Правило | K | SQI | Що таке «хибна» | Чутливість у тому ж рядку |
|---|---|---|---|---|---|---|
| **67.16417910447761** (STATE: 67.16) | `results_new/alarms/alarm_metrics.csv:74` | legacy-лічильник K поспіль, θ=0.5, без гістерезису. Діагностика: робочу точку **не** обрано (`operating_point.json`: `selected=false`, бо OOF sens < 0.90) | **1** | `none` | `n_false_alerts=1085` / 16.154444 год. Крок вікна в цій сітці — `STEP_SEC=2` (`structural_min_latency_sec=10` = 10+(1−1)×2) | test sens `0.8961937716262975` |
| **24.94669509594883** (STATE: 24.95) | `results_new/alarm_v2/test_eval.csv:2` | сімейство `legacy`, метрика виявлення **v1** (епізод без допуску −10 с). Обрано на OOF за правилом sens ≥ 0.70 (`oof_selected=True`) | **2** | `none` | `n_false_alerts=403`, і `n_false_alarm_events=403` (у цьому рядку збігаються) | test sens `0.8546712802768166` |
| **6.252149391292386** (STATE: 6.252) | `results_new/alarm_v2/test_eval_v2.csv:2` | сімейство `legacy`, колонка `metric_version=2`. Виявлення: `t_alert` у `[t_ep_start−10, t_ep_end]` (`selection_rule_A_v2.md`, `lead_sec=10`). Інший K і інший SQI, ніж у рядку 24.95 | **3** | **`pre_filter_ksqi`** | `n_false_alerts=101` / ті самі 16.154444 год. `structural_min_latency_sec=14` = 10+(3−1)×2 | test sens теж `0.8546712802768166` (247/289). Збіг чутливості з рядком K=2 — властивість цих двох конфігурацій на v1 і v2, не доказ, що FA та сама |

Чим вони відрізняються, без вибору «правильної»:

- Усі три — офлайн FA на годину **розмічених вікон test split_v2**, не частота тривог живого compose і не прод-пороги 0.50/0.50.
- 67.16: K=1, SQI вимкнено, поріг чутливості протоколу 0.90 не виконаний, рядок діагностичний.
- 24.95: K=2, SQI вимкнено, метрика v1, точка обрана на OOF при порозі sens 0.70.
- 6.252: K=3, SQI `pre_filter_ksqi`, метрика v2 з допуском 10 с до початку епізоду. Менший чисельник (101 проти 403 і 1085) виходить з іншого K і іншого SQI, не з перерахунку того самого правила.

Поруч у тих самих csv є інші FA (гістерезис 14.24 і 8.728). Це ще інші рядки, не ці три.

---

## A) Що реально працює в проді

1. `docker compose up` піднімає postgres 16, influx 2.7, redpanda v24.2.4, ollama 0.5.7, ai-dsp, core, frontend. На хост відкритий лише порт 80.
2. ai-dsp вантажить `cardio_cnn_lstm.onnx` (SHA `740d0e40…`) з навченим attention; ваги уваги й класифікатора збігаються з legacy pt SHA `3d77f1fa…` (epoch 12, τ у метаданих pt 0.5/0.5).
3. Клас вікна: Noise при `p≥0.50`, інакше Arrhythmia при `p≥0.50`, інакше Normal.
4. Java: UNRELIABLE → Noise-veto → NORMAL → PRE_ALERT → CRITICAL; K=2; floor 0.35; sqi-min 0.45; θ пацієнта за замовчуванням 0.70, мінімум 0.35 (код, SQL, слайдер).
5. Після запису тривоги лічильник K обнуляється одразу. `acknowledge` автомат не гасить.
6. Live-вікна йдуть щосекунди (`INFERENCE_STEP=100`). Холодний мінімум до тривоги при K=2 — 15 с від старту потоку.
7. SQI за замовчуванням — частка потужності 0.5–8 Гц **після** Баттерворта 0.5–8 Гц.
8. Генератор стартує сам; профіль arrhythmia — запис **232**, якщо `data/raw/232.csv` читається.
9. SOAP, якщо хвилини не передали, бере 30. Підрахунок класів у агрегаторі — один раз на поле `hr_bpm`.
10. Ingest `/ws/telemetry/{uuid}` вимагає HMAC `exp`+`sig`. STOMP `/ws` вимагає JWT; фронт додає `access_token`.
11. TLS на 443 немає.
12. Образ core збирається зі Spring Boot 4.1.3 і Java 21. Образ ai-dsp — Python 3.11. ONNX Runtime у образі не запінений точніше за `>=1.16`.

## B) Що є тільки в експериментах і не можна писати в записці як реалізоване

1. FINAL_CONFIG як модель, яку вантажить сервіс: `no_attention`, EMA-checkpoint SHA `3dde0e3f…`, пороги класифікації 0.10/0.70.
2. Ансамбль п'яти seed і температурне калібрування `T=1.3933`.
3. Гістерезис, refractory і median-smooth автомата тривог.
4. Режим `SQI_MODE=pre_filter_ksqi` і робоче застосування порога kSQI 1.9936… (у дефолті вимкнено).
5. Відсутність перетину пацієнтів split_v2 як властивість живого інференсу. Split читають скрипти навчання.
6. Метрики FA/год 67.16, 24.95 і 6.252, Macro F1 FINAL_CONFIG і «робоча точка тривог» — офлайн-сітки на прогнозах seed 42, не на ONNX з контейнера.
7. Твердження, що SQI&lt;0.45 відсікає 1088 вікон.
8. End-to-end затримка «сенсор → екран» і клінічна частота хибних тривог. У репозиторії є структурні затримки вікон і офлайн FA/год.
9. Перенавчання на інших смугах фільтра (сесія 6: не виконувалось).
10. Покриття гілок 86.96% як вимір прогону 137 тестів на Boot 4.1.3. Ця цифра — csv прогону 135 / Boot 3.3.5.

## C) Де код і STATE.md розходяться

1. **Обрана модель сесії 2 не є файлом дефолтного запуску.** STATE (`STATE.md:141-150`) називає фінальним `results_new/ablation/final/model_best.pt`, SHA `3dde0e3f…`, без уваги, τ 0.10/0.70. Сервіс вантажить ONNX SHA `740d0e40…` з шаром `/model/attention/*` і порогами `inference_engine.py:19-20` = 0.50/0.50. Ваги уваги цього ONNX збігаються з legacy pt `3d77f1fa…`. Сесія 4 (`STATE.md:292-293`) розрив **порогів** визнає. Розрив **файла ваг** у STATE окремо не названий: `MODEL_PATH` у compose не змінювався (його немає в diff ваг, ваги в gitignore).
2. **«Крок у коді = 2 с» не є кроком live-тривог.** Сесія 4 (`STATE.md:247-248`, `alarms/facts.md:5-11`) подає `STEP_SEC=2` як крок коду і мінімум `10+(K−1)·2`. Live-сервіс крокує `INFERENCE_STEP=1` с (`dsp_pipeline.py:24`). Сесія 5 (`STATE.md:343-344`) вже пише про 1 с для live, не скасовуючи формулу сесії 4. Обидві константи існують; дефолтний compose виконує лише 1 с.
3. **OpenAPI досі описує відкритий `/ws`.** `docs/api/openapi.yaml:578` каже, що `/ws/**` без JWT. `SecurityConfig.java:39-42` і STATE сесії 6 (`STATE.md:378-379`) — навпаки: `permitAll` для `/ws/**` прибрано, фронт шле `access_token` (`stompClient.ts:6-11`). OpenAPI входив у diff (`docs`, +7/−1) і це речення лишилось.
4. **README core-service лишився на Boot 3.3.** `core-service/README.md:3` проти `pom.xml:11` (4.1.3) і `STATE.md:406-408`. README не змінювався у diff від `136921a`.
5. **86.96% не є покриттям прогону, який STATE називає останнім зеленим verify.** `STATE.md:348-349` дає BRANCH 86.96% разом із 135 тестами. `STATE.md:389` і `:408` дають 137 тестів на Boot 4.1.3. Лог 137 (`spring_boot_4_1_verify.txt`) відсоток гілок не друкує; `coverage/jacoco.csv` відповідає 135 / Boot 3.3.5 (перерахунок цього аудиту: 260/299). Це різні зрізи, не один вимір.
