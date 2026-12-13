import { login } from '../lib/auth.js';
import { intEnv } from '../lib/config.js';

export const options = {
  scenarios: {
    login_bench: {
      executor: 'per-vu-iterations',
      vus: intEnv('VUS', 5),
      iterations: intEnv('ITERATIONS', 20),
      maxDuration: '2m',
    },
  },
  thresholds: {
    'http_req_duration{name:auth_login}': ['p(95)<1000'],
    checks: ['rate>0.95'],
  },
};

export default function () {
  const session = login();
  if (!session) {
    throw new Error('login failed');
  }
}
