# core-service

[English](README.en.md) | **Українська**

Мікросервіс бізнес-логіки CardioGuard-RPM (Java 21 / Spring Boot 4.1.x):

- JWT-автентифікація та RBAC (`ROLE_DOCTOR`, `ROLE_ADMIN`);
- профілі пацієнтів з шифруванням `pgcrypto`;
- міст Kafka (`telemetry.processed`) → STOMP;
- клінічні тривоги та незмінний аудит;
- генерація SOAP-висновків (через `ai-dsp-service`) та експорт PDF-звітів;
- керування генератором через `telemetry.control`.

## Запуск

Через кореневий Compose (порт `8080` на хост відкриває dev-override):

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build core-service
```

Сервіс слухає порт **8080** (у стандартному `docker compose up` доступний лише через проксі Nginx на порту `80`).

## Демо-обліковий запис

| Поле | Значення |
|------|----------|
| Email | `doctor@cardioguard.local` |
| Password | `Doctor123!` |

## Приклади API

```bash
# Login
curl -c cookies.txt -X POST http://localhost:8080/api/auth/login \
  -H "Content-Type: application/json" \
  -d '{"email":"doctor@cardioguard.local","password":"Doctor123!"}'

# Patients (підставте accessToken)
curl -H "Authorization: Bearer <accessToken>" http://localhost:8080/api/patients

# Control generator for a patient
curl -X POST http://localhost:8080/api/telemetry/<patientId>/control \
  -H "Authorization: Bearer <accessToken>" \
  -H "Content-Type: application/json" \
  -d '{"command":"UPDATE_GENERATOR","mode":"synthetic","params":{"bpm":125,"rhythm_type":"AFIB","noise_level":0.08,"baseline_drift":true}}'
```

STOMP endpoint: `ws://localhost:8080/ws?access_token=<accessToken>` (handshake вимагає JWT)  
Телеметрія: `/topic/telemetry.<telemetry_token>`  
Ризик: `/topic/risk.<telemetry_token>`  
Тривоги: `/topic/alerts.<telemetry_token>`
