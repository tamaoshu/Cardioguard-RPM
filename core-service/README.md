# core-service

Мікросервіс бізнес-логіки CardioGuard-RPM на Java 21 / Spring Boot 3.3:

- автентифікація JWT та RBAC;
- профілі пацієнтів з `pgcrypto`;
- міст Kafka → STOMP;
- клінічні тривоги, аудит, експорт PDF.

Схема PostgreSQL уже підключена через `infra/postgres/init.sql` у Docker Compose.
Реалізація модулів Spring — у наступній ітерації розробки.
