
export const BASE_URL = __ENV.BASE_URL || 'http://localhost:8080';

export const WS_URL =
  __ENV.WS_URL ||
  BASE_URL.replace(/^http/, 'ws').replace(/\/$/, '') + '/ws';

export const DOCTOR_EMAIL = __ENV.DOCTOR_EMAIL || 'doctor@cardioguard.local';
export const DOCTOR_PASSWORD = __ENV.DOCTOR_PASSWORD || 'Doctor123!';

export const SEED_TELEMETRY_TOKENS = [
  '9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d',
  'a1a1a1a1-b2b2-c3c3-d4d4-e5e5e5e5e5e5',
  'f1f1f1f1-a2a2-b3b3-c4c4-d5d5d5d5d5d5',
];

export function intEnv(name, fallback) {
  const raw = __ENV[name];
  if (raw === undefined || raw === '') return fallback;
  const n = Number.parseInt(raw, 10);
  return Number.isFinite(n) ? n : fallback;
}

export function boolEnv(name, fallback) {
  const raw = (__ENV[name] || '').toLowerCase();
  if (raw === '') return fallback;
  return raw === '1' || raw === 'true' || raw === 'yes';
}

export function authHeaders(accessToken) {
  return {
    Authorization: `Bearer ${accessToken}`,
    'Content-Type': 'application/json',
    Accept: 'application/json',
  };
}

export function jsonOrNull(res) {
  try {
    return res.json();
  } catch (_) {
    return null;
  }
}
