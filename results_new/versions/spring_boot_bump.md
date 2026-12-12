# Spring Boot bump attempt (Session 6 / Етап 8)

## Target

From pinned **3.3.5** (OSS EOL 2025-06-30 per
https://api.spring.io/projects/spring-boot/generations/3.3.x)
to OSS-supported **4.1.3**
(https://api.spring.io/projects/spring-boot/generations/4.1.x,
OSS until 2027-07-31).

Branch: `chore/spring-boot-4.1` (not merged).

## Result: **FAILED before tests** — rolled back

`mvn -f core-service dependency:resolve` failed immediately:

```text
'dependencies.dependency.version' for
org.springframework.boot:spring-boot-starter-aop:jar is missing.
```

Parent `spring-boot-starter-parent:4.1.3` did not supply a managed version
for `spring-boot-starter-aop` in this POM layout (Boot 4 BOM / starter
reorganization). No further migration (Jakarta, test slices, etc.) was
attempted.

## Decision

- Keep **3.3.5** on `fix/review-2026-12`.
- Do **not** merge `chore/spring-boot-4.1`.
- Full Boot 4 migration is out of Stage 8 scope (would require more than a
  version bump). Documented limitation: runtime is on an **EOL OSS** line.
