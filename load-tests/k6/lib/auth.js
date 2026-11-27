import http from 'k6/http';
import { check } from 'k6';
import {
  BASE_URL,
  DOCTOR_EMAIL,
  DOCTOR_PASSWORD,
  authHeaders,
  jsonOrNull,
} from './config.js';

export function login(email = DOCTOR_EMAIL, password = DOCTOR_PASSWORD) {
  const res = http.post(
    `${BASE_URL}/api/auth/login`,
    JSON.stringify({ email, password }),
    {
      headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
      tags: { name: 'auth_login' },
    },
  );

  const ok = check(res, {
    'login status 200': (r) => r.status === 200,
    'login has accessToken': (r) => {
      const body = jsonOrNull(r);
      return body && typeof body.accessToken === 'string' && body.accessToken.length > 10;
    },
  });

  if (!ok) return null;
  const body = jsonOrNull(res);
  return {
    accessToken: body.accessToken,
    email: body.email,
    role: body.role,
    expiresInSeconds: body.expiresInSeconds,
  };
}

export function refreshAccessToken() {
  const res = http.post(`${BASE_URL}/api/auth/refresh`, null, {
    headers: { Accept: 'application/json' },
    tags: { name: 'auth_refresh' },
  });
  if (res.status !== 200) return null;
  const body = jsonOrNull(res);
  if (!body || !body.accessToken) return null;
  return body.accessToken;
}

export function bearer(accessToken) {
  return authHeaders(accessToken);
}
