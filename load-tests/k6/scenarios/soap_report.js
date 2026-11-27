import http from 'k6/http';
import { check, sleep } from 'k6';
import { Trend } from 'k6/metrics';
import { login, bearer } from '../lib/auth.js';
import { BASE_URL, intEnv, jsonOrNull } from '../lib/config.js';

const soapDuration = new Trend('soap_report_duration_ms', true);

export const options = {
  scenarios: {
    soap: {
      executor: 'per-vu-iterations',
      vus: intEnv('VUS', 1),
      iterations: intEnv('ITERATIONS', 1),
      maxDuration: __ENV.MAX_DURATION || '10m',
    },
  },
  thresholds: {

    soap_report_duration_ms: ['p(95)<360000'],
    checks: ['rate>0.80'],
    http_req_failed: ['rate<0.2'],
  },
};

export function setup() {
  const session = login();
  if (!session) {
    throw new Error('soap_report setup: login failed at ' + BASE_URL);
  }
  const headers = bearer(session.accessToken);
  const list = http.get(`${BASE_URL}/api/patients`, {
    headers,
    tags: { name: 'patients_list' },
  });
  const patients = jsonOrNull(list);
  if (!Array.isArray(patients) || patients.length === 0) {
    throw new Error('soap_report setup: no patients');
  }
  const patientId = __ENV.PATIENT_ID || patients[0].id;
  return { accessToken: session.accessToken, patientId: patientId };
}

export default function (data) {
  const headers = bearer(data.accessToken);
  const sessionMinutes = intEnv('SESSION_MINUTES', 5);

  const t0 = Date.now();
  const create = http.post(
    `${BASE_URL}/api/patients/${data.patientId}/reports/soap`,
    JSON.stringify({ sessionMinutes: sessionMinutes }),
    {
      headers,
      tags: { name: 'soap_create' },
      timeout: '320s',
    },
  );
  soapDuration.add(Date.now() - t0);

  const report = jsonOrNull(create);
  const created = check(create, {
    'soap create 200': (r) => r.status === 200,
    'soap has id': () => report && report.id,
  });
  if (!created || !report) {
    return;
  }

  const list = http.get(`${BASE_URL}/api/patients/${data.patientId}/reports`, {
    headers,
    tags: { name: 'soap_list' },
  });
  check(list, { 'soap list 200': (r) => r.status === 200 });

  const one = http.get(
    `${BASE_URL}/api/patients/${data.patientId}/reports/${report.id}`,
    { headers, tags: { name: 'soap_get' } },
  );
  check(one, { 'soap get 200': (r) => r.status === 200 });

  const pdf = http.get(`${BASE_URL}/api/reports/${report.id}/pdf`, {
    headers: {
      Authorization: headers.Authorization,
      Accept: 'application/pdf',
    },
    tags: { name: 'soap_pdf' },
    responseType: 'binary',
    timeout: '60s',
  });
  check(pdf, {
    'soap pdf 200': (r) => r.status === 200,
    'soap pdf non-empty': (r) => r.body && r.body.length > 100,
  });

  sleep(1);
}
