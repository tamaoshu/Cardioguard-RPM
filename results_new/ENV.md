# Середовище відтворення

Знято: 2026-12-12.

## Код і seed

- Базовий commit до змін: `136921a093f1ba22df3cff626f88dbdcd948c17e`
- Гілка: `fix/review-2026-12`
- Commit аудиту legacy-розбиття: `9b8019d`
- Commit аналізу чутливості: `0bdea21`
- Commit реалізації split v2: `6e246c6`
- Seed побудови ext_v3 та split v2: `42`
- Commit temporal provenance/time-disjoint noise: `698b1f4`
- Commit єдиного OOF-протоколу та runner: `23d7993`
- Commit зафіксованого протоколу перед batch: `2f657b8`
- Seed навчання Сесії 2: `42, 43, 44, 45, 46`

## Артефакти Сесії 2

- Train NPZ SHA-256:
  `a3d0ea76ff174dfe1ef4497b0c3de475f6cc2c0f880f746f7c09d16113795c04`.
- Test NPZ SHA-256:
  `b8889780cd90b87b3e948bc12434aba7793ac7d4422aacc93a2c80f48316ec79`.
- Повна схема й аудит noise ranges:
  `results_new/ablation/dataset_provenance.json`.
- Команда batch: `python run_ablation.py`.
- Точна команда, elapsed time, chosen epoch і checkpoint hash кожного run:
  `results_new/ablation/run_manifest.csv`.
- Фінальний checkpoint SHA-256:
  `3dde0e3fa9054c970ae03a07c4dad4228c70b98a0319d474d1575a0dbfd89a01`.

## Артефакти Сесії 3 (SQI)

- Команда: `python analyze_sqi.py --out-dir results_new/sqi`
- FINAL_CONFIG preds:
  `results_new/ablation/runs/no_attention/seed_42/{oof,test}_predictions.parquet`
- Рішення: `results_new/sqi/decision.json` → Session 4 `SQI_MODE=pre_filter_ksqi`
- kSQI Youden (OOF only): `1.9936138513636577`

## Артефакти Сесії 4 (alarms)

- Команда: `python eval_alarms.py --out-dir results_new/alarms`
- Правило вибору (до тесту): `results_new/alarms/selection_rule.md`
- Результати: `results_new/alarms/alarm_metrics.csv`, `operating_point.json`
- Java тести: `mvn -f core-service test` (JDK 21
  `C:\Users\yozor\.jdks\ms-21.0.10`); лог
  `results_new/alarms/mvn_test.txt` → **105 passed**
- Commit фактів: `5588d11`
- Commit автомата: `26a6c38`
- Commit скрипта/правила: `09126fb`
- Commit метрик/STATE: `81939ac`

## Артефакти Сесії 6 (security + versions)

- Порти: default лише `frontend-client:80`; override `docker-compose.dev.yml`
- Telemetry HMAC: `TELEMETRY_WS_SECRET` (compose + ai-dsp Settings)
- Smoke: `http://127.0.0.1/` → 200; `POST /api/auth/login` → 200
- Java: `mvn -f core-service verify` → **137 passed**
- Pytest: **80 passed**, coverage 86.07%
- Versions: `results_new/versions/versions.md`
- Spring Boot bump: `chore/spring-boot-4.1` → **4.1.3**, verify green,
  not merged into `fix/review-2026-12`
- Filter lean: `results_new/filter/`

## Артефакти Сесії 5 (perf + defects)

- Backpressure: `python scripts/load_backpressure.py` →
  `results_new/perf/backpressure_60_20.*`, `backpressure_ramp_10_30.*`
- RSS: `python scripts/perf_rss_memory.py --duration 600` →
  `rss_over_time.*`, `message_size_bytes.json`
- Latency: `python scripts/bench_inference_latency.py` →
  `latency_*`, device=cpu, torch 2.11.0+cu128, onnxruntime 1.30.0,
  `torch.get_num_threads()=24`
- k6: `k6.exe v2.4.0`; Docker `29.9.3`; Compose `v5.7.0`
  ```text
  k6 run --summary-export results_new/perf/k6_doctor_api_summary.json load-tests/k6/scenarios/doctor_api.js
  k6 run --summary-export results_new/perf/k6_soap_report_summary.json load-tests/k6/scenarios/soap_report.js
  k6 run --summary-export results_new/perf/k6_auth_login_summary.json load-tests/k6/scenarios/auth_login_bench.js
  python scripts/parse_k6_summary.py
  ```
- RR note: `python scripts/rr_cap_analysis.py`
- Java verify: `mvn -f core-service verify` (JDK 21
  `C:\Users\yozor\.jdks\ms-21.0.10`) → **135 passed**, BRANCH **86.96%**
- Coverage dump: `results_new/coverage/` (`mvn_verify.txt` BUILD SUCCESS)
- Commits: backpressure `f23cc94`; demo 232 `5ed6484`; SOAP fix `98a92f9`;
  RSS `1930c58`; latency `b4c42f9`; k6 `105a441`; RR note `835ec48`;
  JaCoCo `ff8cdd6`; STATE `14440fa`

## Платформа

- ОС: Microsoft Windows 11 Pro, 10.0.26200, 64-bit
- CPU: 13th Gen Intel(R) Core(TM) i9-13900HX; 24 cores / 32 logical processors
- RAM: 31.81 GiB
- GPU: NVIDIA GeForce RTX 4070 Laptop GPU, 8188 MiB
- NVIDIA driver: 591.86
- Python: 3.14.4
- pip: 26.0.1

`lscpu` на Windows відсутній; еквівалентні CPU/RAM дані отримано через
`Get-CimInstance`. GPU-дані отримано через `nvidia-smi`.

## pip freeze

```text
aiohappyeyeballs==2.7.1
aiohttp==3.14.3
aiokafka==0.15.0
aiosignal==1.4.0
altair==6.3.0
annotated-doc==0.0.5
annotated-types==0.8.0
anyio==4.13.0
argon2-cffi==25.1.0
argon2-cffi-bindings==25.1.0
arrow==1.4.0
asttokens==3.0.1
async-lru==2.3.0
attrs==26.1.0
babel==2.18.0
beautifulsoup4==4.14.3
bleach==6.3.0
catboost==1.2.10
certifi==2026.4.22
cffi==2.0.0
charset-normalizer==3.4.7
click==8.5.0
cloudpickle==3.1.2
colorama==0.4.6
comm==0.2.3
contourpy==1.3.3
coverage==7.18.0
cycler==0.12.1
debugpy==1.8.20
decorator==5.3.0
defusedxml==0.7.1
executing==2.2.1
fastapi==0.142.2
fastjsonschema==2.21.2
filelock==3.32.3
flatbuffers==25.12.19
fonttools==4.63.0
fqdn==1.5.1
frozenlist==1.8.0
fsspec==2026.7.0
graphviz==0.21
h11==0.16.0
httpcore==1.0.9
httptools==0.8.0
httpx==0.28.1
idna==3.15
imbalanced-learn==0.14.1
influxdb-client==1.50.0
iniconfig==2.3.1
ipykernel==7.2.0
ipython==9.13.0
ipython_pygments_lexers==1.1.1
ipywidgets==8.1.8
isoduration==20.11.0
itsdangerous==2.2.0
jedi==0.20.0
Jinja2==3.1.6
joblib==1.5.3
json5==0.14.0
jsonpointer==3.1.1
jsonschema==4.26.0
jsonschema-specifications==2025.9.1
jupyter==1.1.1
jupyter-console==6.6.3
jupyter-events==0.12.1
jupyter-lsp==2.3.1
jupyter_client==8.8.0
jupyter_core==5.9.1
jupyter_server==2.18.2
jupyter_server_terminals==0.5.4
jupyterlab==4.5.7
jupyterlab_pygments==0.3.0
jupyterlab_server==2.28.0
jupyterlab_widgets==3.0.16
kiwisolver==1.3.3
lark==1.3.1
lightgbm==4.6.0
llvmlite==0.47.0
MarkupSafe==3.0.3
matplotlib==3.10.9
matplotlib-inline==0.2.2
mistune==3.2.1
ml_dtypes==0.6.0
mpmath==1.3.0
multidict==6.9.1
narwhals==2.21.2
nbclient==0.10.4
nbconvert==7.17.1
nbformat==5.10.4
nest-asyncio==1.6.0
networkx==3.6.1
notebook==7.5.6
notebook_shim==0.2.4
numba==0.65.1
numpy==2.4.4
onnx==1.23.1
onnx-ir==1.0.0
onnxruntime==1.30.0
onnxscript==0.7.2
opentelemetry-api==1.45.0
packaging==26.2
pandas==3.0.2
pandocfilters==1.5.1
parso==0.8.7
pillow==12.2.0
platformdirs==4.9.6
plotly==6.7.0
pluggy==1.7.0
prometheus_client==0.25.0
prompt_toolkit==3.0.52
propcache==0.5.4
protobuf==7.36.2
psutil==7.2.2
pure_eval==0.2.3
pyarrow==25.0.1
pycparser==3.0
pydantic==2.13.5
pydantic-settings==2.16.2
pydantic_core==2.46.5
pydeck==0.9.3
Pygments==2.20.0
pyparsing==3.3.2
pypdf==7.2.0
pytest==9.1.1
pytest-asyncio==1.4.0
pytest-cov==7.1.0
python-dateutil==2.9.0.post0
python-dotenv==1.2.4
python-json-logger==4.1.0
python-multipart==0.0.32
pywinpty==3.0.3
PyYAML==6.0.3
pyzmq==27.1.0
reactivex==6.1.0
referencing==0.37.0
requests==2.34.2
rfc3339-validator==0.1.4
rfc3986-validator==0.1.1
rfc3987-syntax==1.1.0
rpds-py==0.30.0
scikit-learn==1.8.0
scipy==1.17.1
seaborn==0.13.2
Send2Trash==2.1.0
setuptools==78.1.0
shap==0.51.0
six==1.17.0
sklearn-compat==0.1.5
slicer==0.0.8
soundfile==0.14.0
soupsieve==2.8.3
stack-data==0.6.3
starlette==1.7.0
streamlit==1.65.0
sympy==1.14.0
terminado==0.18.1
threadpoolctl==3.6.0
tinycss2==1.4.0
toml==0.10.2
torch==2.11.0+cu128
torchvision==0.26.0+cu128
tornado==6.5.5
tqdm==4.67.3
traitlets==5.15.0
typing-inspection==0.4.4
typing_extensions==4.15.0
tzdata==2026.2
uri-template==1.3.0
urllib3==2.7.0
uvicorn==0.54.0
watchdog==6.0.0
watchfiles==1.3.0
wcwidth==0.7.0
webcolors==25.10.0
webencodings==0.5.1
websocket-client==1.9.0
websockets==17.1
wfdb==4.3.1
widgetsnbextension==4.0.15
xgboost==3.2.0
yarl==1.25.1
```
