# Обмеження поточної версії (безпека / мережа)

Чесний список для тексту записки / рецензії після Сесії 6:

1. **Edge TLS (443)** — не налаштовано (немає сертифікатів у репо); публікується лише HTTP `:80` на `frontend-client`.
2. **JDBC TLS** — `sslmode=require` не ввімкнено; stand Postgres без TLS.
3. **Host emulator** — `sensor_emulator.py` → `127.0.0.1:8081` потребує
   `docker compose -f docker-compose.yml -f docker-compose.dev.yml` (або мережу compose).
4. **Ingest HMAC** — доводить знання секрету + TTL + UUID у payload; **не**
   перевіряє існування пацієнта в Postgres на ai-dsp.
5. **STOMP topics** — потрібен doctor JWT на `/ws`, але немає per-patient
   destination ACL на брокері.
6. **OwnershipGuard** — не використовується в runtime; ACL = `PatientService.loadOwned`.
7. **Nginx `/ws`** — без `auth_request`; JWT лише в Spring.
