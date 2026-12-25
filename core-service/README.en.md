# core-service

**English** | [Українська](README.md)

Core business-logic microservice for CardioGuard-RPM (Java 21 / Spring Boot 4.1.x):

- JWT authentication and RBAC (`ROLE_DOCTOR`, `ROLE_ADMIN`);
- patient profiles encrypted with `pgcrypto`;
- Kafka (`telemetry.processed`) → STOMP bridge;
- clinical alerts and immutable audit log;
- SOAP summary generation (via `ai-dsp-service`) and PDF report export;
- generator control over `telemetry.control`.

## Running

Via the root Compose file (port `8080` is exposed on the host by the dev override):

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build core-service
```

The service listens on port **8080** (under the default `docker compose up`, it is accessible only through the Nginx proxy on port `80`).

## Demo Account

| Field | Value |
|-------|-------|
| Email | `doctor@cardioguard.local` |
| Password | `Doctor123!` |

## API Examples

```bash
# Login
curl -c cookies.txt -X POST http://localhost:8080/api/auth/login \
  -H "Content-Type: application/json" \
  -d '{"email":"doctor@cardioguard.local","password":"Doctor123!"}'

# Patients (substitute your accessToken)
curl -H "Authorization: Bearer <accessToken>" http://localhost:8080/api/patients

# Control generator for a patient
curl -X POST http://localhost:8080/api/telemetry/<patientId>/control \
  -H "Authorization: Bearer <accessToken>" \
  -H "Content-Type: application/json" \
  -d '{"command":"UPDATE_GENERATOR","mode":"synthetic","params":{"bpm":125,"rhythm_type":"AFIB","noise_level":0.08,"baseline_drift":true}}'
```

STOMP endpoint: `ws://localhost:8080/ws?access_token=<accessToken>` (handshake requires JWT)  
Telemetry: `/topic/telemetry.<telemetry_token>`  
Risk: `/topic/risk.<telemetry_token>`  
Alerts: `/topic/alerts.<telemetry_token>`
