# Spring Boot bump (Session 6 / Етап 8)

## Target

From pinned **3.3.5** (OSS EOL 2025-06-30 per
https://api.spring.io/projects/spring-boot/generations/3.3.x)
to OSS-supported **4.1.3**
(https://api.spring.io/projects/spring-boot/generations/4.1.x,
OSS until 2027-07-31).

Branch: `chore/spring-boot-4.1` (not merged into `fix/review-2026-12`).

## Result: **SUCCESS** on side branch

`mvn -f core-service verify` → **137 tests, Failures: 0, Errors: 0**,
`BUILD SUCCESS` (JDK 21). Log: `results_new/versions/spring_boot_4_1_verify.txt`.

### POM / starters

| Was (3.3.5) | Now (4.1.3) |
|-------------|-------------|
| `spring-boot-starter-aop` | `spring-boot-starter-aspectj` |
| (implicit RestTemplate via web) | `spring-boot-starter-restclient` |
| `spring-boot-starter-test` only | + `security-test`, `kafka-test`, `webmvc-test`, `data-jpa-test` |
| `spring-boot-starter-kafka` | unchanged artifact name |

### Code migrations

- `RestTemplateBuilder`: `org.springframework.boot.restclient`; timeouts
  `connectTimeout` / `readTimeout` (Duration).
- Jackson 3 for Kafka/ObjectMapper usage:
  `tools.jackson.databind.*` (annotations stay `com.fasterxml.jackson.annotation`).
- Tests: `@MockBean` → `@MockitoBean`;
  `@AutoConfigureMockMvc` →
  `org.springframework.boot.webmvc.test.autoconfigure.AutoConfigureMockMvc`.
- Ambiguous `new ResponseEntity<>(null, …)` →
  `ResponseEntity.status(HttpStatus.OK).<String>build()`.

### First blocker (resolved)

Initial resolve failed with missing managed version for
`spring-boot-starter-aop` — Boot 4 renamed the starter to
`spring-boot-starter-aspectj`.

## Decision

- **This branch** pins **4.1.3** and is verify-green.
- **`fix/review-2026-12`** still on **3.3.5** until an explicit merge.
- Merge when ready: review this branch, then merge into the review line
  (or open PR). Docker image rebuild of `core-service` recommended after merge.
