# Doctor STOMP `/ws` authentication (Session 6)

## Nginx

[`frontend-client/nginx.conf`](../../frontend-client/nginx.conf) proxies `/ws` to
`core-service:8080/ws` with Upgrade headers. **No `auth_request`, no JWT
validation at Nginx.**

## Application (Spring Security)

- Previously: `SecurityConfig` had `.requestMatchers("/ws/**").permitAll()`.
- Now: `/ws/**` requires authentication like other routes.
- Handshake JWT: query param `access_token` (already supported by
  `JwtAuthFilter.resolveToken`) or `Authorization: Bearer`.
- Frontend: `stompClient.ts` appends `?access_token=` from `getAccessToken()`.

## Limitation

Subscribe destinations `/topic/telemetry.{uuid}` are not further scoped to
the doctor's patient list at the broker layer — possession of a valid doctor
JWT is required to open `/ws`, but topic ACLs are not per-patient.
