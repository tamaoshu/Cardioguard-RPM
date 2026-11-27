import http from 'k6/http';
import { check, sleep } from 'k6';
import { login, bearer } from '../lib/auth.js';
import { BASE_URL, intEnv, jsonOrNull } from '../lib/config.js';

export const options = {
  vus: intEnv('VUS', 3),
  duration: __ENV.DURATION || '30s',
  thresholds: {
    http_req_failed: ['rate<0.01'],

    'http_req_duration{name:auth_login}': ['p(95)<2000'],
    'http_req_duration{name:patients_list}': ['p(95)<800'],
    checks: ['rate>0.99'],
  },
};

export function setup() {
  const session = login();
  if (!session) {
    throw new Error('smoke setup: login failed — is core-service up at ' + BASE_URL + '?');
  }
  return { accessToken: session.accessToken };
}

export default function (data) {
  const headers = bearer(data.accessToken);

  const health = http.get(`${BASE_URL}/actuator/health`, {
    tags: { name: 'actuator_health' },
  });
  check(health, { 'health 200': (r) => r.status === 200 });

  const list = http.get(`${BASE_URL}/api/patients`, {
    headers,
    tags: { name: 'patients_list' },
  });
  const patients = jsonOrNull(list);
  check(list, {
    'patients list 200': (r) => r.status === 200,
    'patients is array': () => Array.isArray(patients),
    'patients non-empty': () => Array.isArray(patients) && patients.length > 0,
  });

  if (Array.isArray(patients) && patients.length > 0) {
    const id = patients[0].id;
    const detail = http.get(`${BASE_URL}/api/patients/${id}`, {
      headers,
      tags: { name: 'patient_detail' },
    });
    check(detail, { 'patient detail 200': (r) => r.status === 200 });
  }

  sleep(1);
}
