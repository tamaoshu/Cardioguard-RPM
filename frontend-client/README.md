# frontend-client

[English](README.en.md) | **Українська**

SPA CardioGuard-RPM (React 19, TypeScript, Vite, Tailwind).

Мінімалістичний монохромний кабінет лікаря з live-телеметрією через JWT REST
та STOMP WebSocket до `core-service`.

## Локальний запуск (dev)

Потрібен запущений `core-service` на `:8080` (наприклад, через `docker compose -f docker-compose.yml -f docker-compose.dev.yml up`).

```bash
npm install
npm run dev
```

Відкрити http://localhost:5173

Vite проксі:

- `/api`, `/actuator` → `http://127.0.0.1:8080`
- `/ws` → `ws://127.0.0.1:8080`

Демо-лікар: `doctor@cardioguard.local` / `Doctor123!`

## Збірка

```bash
npm run build
```

Артефакти в `dist/`. Docker-образ (nginx) збирається з кореня монорепо:

```bash
docker compose up --build frontend-client
```

UI: http://localhost (порт `${FRONTEND_PORT:-80}`)
