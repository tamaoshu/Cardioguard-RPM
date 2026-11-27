import http from 'k6/http';
import { check, sleep } from 'k6';
import { Counter } from 'k6/metrics';
import { login, bearer } from '../lib/auth.js';
import { BASE_URL, intEnv, jsonOrNull } from '../lib/config.js';

const createsOk = new Counter('doctor_api_creates_ok');
const startsOk = new Counter('doctor_api_starts_ok');

const createEveryNth = intEnv('CREATE_EVERY_N', 20);

export const options = {
  scenarios: {
    doctor_browse: {
      executor: 'ramping-vus',
      startVUs: 0,
      stages: [
        { duration: '20s', target: intEnv('VUS_RAMP1', 10) },
        { duration: '30s', target: intEnv('VUS_RAMP2', 30) },
        { duration: '30s', target: intEnv('VUS_RAMP3', 50) },
        { duration: '20s', target: 0 },
      ],
      gracefulRampDown: '10s',
    },
  },
  thresholds: {
    http_req_failed: ['rate<0.02'],
    'http_req_duration{name:patients_list}': ['p(95)<1000'],
    'http_req_duration{name:patient_detail}': ['p(95)<1000'],
    'http_req_duration{name:patient_alerts}': ['p(95)<1000'],
    checks: ['rate>0.95'],
  },
};

export function setup() {
  const session = login();
  if (!session) {
    throw new Error('doctor_api setup: login failed at ' + BASE_URL);
  }
  return { accessToken: session.accessToken };
}

function pickPatient(patients) {
  if (!Array.isArray(patients) || patients.length === 0) return null;
  const idx = Math.floor(Math.random() * patients.length);
  return patients[idx];
}

export default function (data) {
  const headers = bearer(data.accessToken);

  const list = http.get(`${BASE_URL}/api/patients`, {
    headers,
    tags: { name: 'patients_list' },
  });
  const patients = jsonOrNull(list);
  check(list, {
    'list 200': (r) => r.status === 200,
    'list array': () => Array.isArray(patients),
  });

  const patient = pickPatient(patients);
  if (patient) {
    const detail = http.get(`${BASE_URL}/api/patients/${patient.id}`, {
      headers,
      tags: { name: 'patient_detail' },
    });
    check(detail, { 'detail 200': (r) => r.status === 200 });

    const alerts = http.get(`${BASE_URL}/api/patients/${patient.id}/alerts`, {
      headers,
      tags: { name: 'patient_alerts' },
    });
    check(alerts, { 'alerts 200': (r) => r.status === 200 });
  }

  if (__ITER % createEveryNth === 0 && __VU === 1) {
    const name = `Load Patient ${Date.now()}-${__ITER}`;
    const createRes = http.post(
      `${BASE_URL}/api/patients`,
      JSON.stringify({
        fullName: name,
        birthYear: 1988,
        biologicalSex: 'OTHER',
        medicalHistory: 'k6 load-test patient',
        alertThreshold: 0.7,
      }),
      { headers, tags: { name: 'patient_create' } },
    );
    const created = jsonOrNull(createRes);
    const createdOk = check(createRes, {
      'create 200': (r) => r.status === 200,
      'create has id': () => created && created.id,
      'create has telemetryToken': () => created && created.telemetryToken,
    });
    if (createdOk && created) {
      createsOk.add(1);
      const controlRes = http.post(
        `${BASE_URL}/api/telemetry/${created.id}/control`,
        JSON.stringify({
          command: 'START_GENERATOR',
          mode: 'synthetic',
          params: {
            bpm: 75,
            rhythm_type: 'NORMAL',
            noise_level: 0.05,
            baseline_drift: false,
          },
        }),
        { headers, tags: { name: 'telemetry_start' } },
      );
      const controlBody = jsonOrNull(controlRes);
      const startOk = check(controlRes, {
        'start 200': (r) => r.status === 200,
        'start accepted': () => controlBody && controlBody.accepted === true,
      });
      if (startOk) startsOk.add(1);

      http.post(
        `${BASE_URL}/api/telemetry/${created.id}/control`,
        JSON.stringify({ command: 'STOP_GENERATOR' }),
        { headers, tags: { name: 'telemetry_stop' } },
      );
      sleep(0.5);
    }
  }

  sleep(0.5);
}
