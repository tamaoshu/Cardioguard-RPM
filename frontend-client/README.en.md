# frontend-client

**English** | [Українська](README.md)

CardioGuard-RPM SPA (React 19, TypeScript, Vite, Tailwind).

A minimalist monochrome clinician workspace with live telemetry over JWT-authenticated REST and STOMP WebSocket to `core-service`.

## Local Development

Requires a running `core-service` on `:8080` (for example, via `docker compose -f docker-compose.yml -f docker-compose.dev.yml up`).

```bash
npm install
npm run dev
```

Open http://localhost:5173

Vite proxy rules:

- `/api`, `/actuator` → `http://127.0.0.1:8080`
- `/ws` → `ws://127.0.0.1:8080`

Demo clinician: `doctor@cardioguard.local` / `Doctor123!`

## Build

```bash
npm run build
```

Build artifacts are output to `dist/`. The Docker image (Nginx) is built from the monorepo root:

```bash
docker compose up --build frontend-client
```

UI: http://localhost (port `${FRONTEND_PORT:-80}`)
