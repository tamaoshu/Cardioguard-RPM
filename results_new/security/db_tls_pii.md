# JDBC TLS and pgcrypto key exposure (Session 6)

## TLS app ↔ Postgres

- Compose JDBC URL: `jdbc:postgresql://postgres:5432/cardioguard` — **no**
  `sslmode=require` (or any SSL params).
- Postgres image has no TLS certificates configured in this stand.
- Enabling `sslmode=require` without server TLS **breaks** the demo.
- Decision: leave URL as-is; document stand limitation (traffic stays on
  Docker bridge `backend-secure-net`, not exposed on host after port hardening).

## pgcrypto / PII key

- `PiiCryptoService` calls `pgp_sym_encrypt(?, ?)` / `pgp_sym_decrypt(?, ?)`
  with the key as a **JDBC bind parameter** (`PII_ENCRYPTION_KEY`).
- Hibernate `show-sql` is not enabled in `application.yml`.
- Compose Postgres has **no** `log_statement=all` (or equivalent) set.
- Risk: if an operator enables verbose statement logging that prints bind
  values, the key could appear in DB logs. App logs do not intentionally
  print `PII_ENCRYPTION_KEY` or `TELEMETRY_WS_SECRET`.

No exaggeration: default stand does not currently leak the key via
configured logging.
