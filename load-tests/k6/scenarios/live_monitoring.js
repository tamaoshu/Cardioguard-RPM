import http from 'k6/http';
import { check, sleep } from 'k6';
import { login, bearer } from '../lib/auth.js';
import {
  BASE_URL,
  WS_URL,
  SEED_TELEMETRY_TOKENS,
  boolEnv,
  intEnv,
  jsonOrNull,
} from '../lib/config.js';
import {
  alertsDestination,
  riskDestination,
  runStompSubscriptions,
  telemetryDestination,
} from '../lib/stomp.js';

const multiPatient = boolEnv('MULTI_PATIENT', false);
const holdMs = intEnv('HOLD_MS', 20000);
const subscribeAlerts = boolEnv('SUBSCRIBE_ALERTS', false);

export const options = {
  scenarios: {
    live_stomp: {
      executor: 'ramping-vus',
      startVUs: 0,
      stages: [
        { duration: '15s', target: intEnv('VUS_RAMP1', 20) },
        { duration: '45s', target: intEnv('VUS_RAMP2', 50) },
        { duration: '30s', target: intEnv('VUS_RAMP3', 100) },
        { duration: '15s', target: 0 },
      ],
      gracefulRampDown: '10s',
    },
  },
  thresholds: {
    stomp_errors: ['count<50'],
    stomp_connect_ms: ['p(95)<3000'],
    stomp_first_telemetry_ms: ['p(95)<10000'],
    stomp_telemetry_messages: ['count>0'],
    checks: ['rate>0.90'],
  },
};

function startGenerators(headers, patients) {
  const started = [];
  for (let i = 0; i < patients.length; i++) {
    const p = patients[i];

    const rhythms = ['NORMAL', 'AFIB', 'TACHYCARDIA'];
    const res = http.post(
      `${BASE_URL}/api/telemetry/${p.id}/control`,
      JSON.stringify({
        command: 'START_GENERATOR',
        mode: 'synthetic',
        params: {
          bpm: 70 + i * 15,
          rhythm_type: rhythms[i % rhythms.length],
          noise_level: 0.05,
          baseline_drift: false,
        },
      }),
      { headers, tags: { name: 'telemetry_start_seed' } },
    );
    const body = jsonOrNull(res);
    check(res, {
      'seed start 200': (r) => r.status === 200,
      'seed start accepted': () => body && body.accepted === true,
    });
    started.push({
      id: p.id,
      telemetryToken: p.telemetryToken,
    });
  }

  sleep(3);
  return started;
}

export function setup() {
  const session = login();
  if (!session) {
    throw new Error('live_monitoring setup: login failed at ' + BASE_URL);
  }
  const headers = bearer(session.accessToken);
  const list = http.get(`${BASE_URL}/api/patients`, {
    headers,
    tags: { name: 'patients_list' },
  });
  const patients = jsonOrNull(list);
  if (!Array.isArray(patients) || patients.length === 0) {
    throw new Error('live_monitoring setup: no patients');
  }

  const seedSet = {};
  for (let i = 0; i < SEED_TELEMETRY_TOKENS.length; i++) {
    seedSet[SEED_TELEMETRY_TOKENS[i]] = true;
  }

  let targets = patients.filter((p) => seedSet[p.telemetryToken]);
  if (targets.length === 0) {
    targets = [patients[0]];
  }
  if (!multiPatient) {
    targets = [targets[0]];
  } else {
    targets = targets.slice(0, 3);
  }

  const dspUrl = __ENV.AI_DSP_URL || 'http://localhost:8081';
  const healthRes = http.get(`${dspUrl}/health`, { tags: { name: 'dsp_health' } });
  const healthBody = jsonOrNull(healthRes);
  if (healthBody && healthBody.active_count >= healthBody.max_sessions) {
    throw new Error(
      'DSP at MAX_SESSIONS (' +
        healthBody.active_count +
        '). Restart ai-dsp-service or STOP unused generators before live_monitoring.',
    );
  }

  const started = startGenerators(headers, targets);
  return {
    accessToken: session.accessToken,
    patients: started,
    multiPatient: multiPatient,
  };
}

export default function (data) {
  const patients = data.patients || [];
  if (patients.length === 0) {
    throw new Error('no patients in setup data');
  }

  let patient;
  if (data.multiPatient) {
    patient = patients[(__VU - 1) % patients.length];
  } else {
    patient = patients[0];
  }

  const token = patient.telemetryToken;
  const destinations = [telemetryDestination(token), riskDestination(token)];
  if (subscribeAlerts || __VU % 5 === 0) {
    destinations.push(alertsDestination(token));
  }

  const result = runStompSubscriptions(WS_URL, destinations, {
    durationMs: holdMs,
    requireTelemetry: true,
  });

  check(result, {
    'session connected': (r) => r.connected === true,
    'received telemetry': (r) => r.telemetryCount > 0,
  });
}
