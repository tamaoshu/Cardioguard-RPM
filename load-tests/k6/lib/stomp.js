import ws from 'k6/ws';
import { check } from 'k6';
import { Counter, Trend } from 'k6/metrics';

export const stompConnectMs = new Trend('stomp_connect_ms', true);
export const stompFirstMsgMs = new Trend('stomp_first_telemetry_ms', true);
export const stompMessages = new Counter('stomp_messages_total');
export const stompTelemetryMessages = new Counter('stomp_telemetry_messages');
export const stompRiskMessages = new Counter('stomp_risk_messages');
export const stompAlertMessages = new Counter('stomp_alert_messages');
export const stompErrors = new Counter('stomp_errors');

export function splitStompFrames(data) {
  const text = typeof data === 'string' ? data : String(data);
  const parts = text.split('\0');
  const frames = [];
  for (let i = 0; i < parts.length; i++) {
    const part = parts[i];
    if (!part || !part.trim()) continue;
    frames.push(part);
  }
  return frames;
}

export function parseStompFrame(raw) {
  const normalized = raw.replace(/^\ufeff/, '');
  const headerEnd = normalized.indexOf('\n\n');
  let headerBlock;
  let body;
  if (headerEnd < 0) {
    headerBlock = normalized;
    body = '';
  } else {
    headerBlock = normalized.slice(0, headerEnd);
    body = normalized.slice(headerEnd + 2);
  }
  const lines = headerBlock.split(/\r?\n/);
  const command = (lines[0] || '').trim();
  const headers = {};
  for (let i = 1; i < lines.length; i++) {
    const line = lines[i];
    const idx = line.indexOf(':');
    if (idx < 0) continue;
    const key = line.slice(0, idx).trim();
    const value = line.slice(idx + 1).trim();
    headers[key] = value;
  }
  return { command, headers, body };
}

function buildFrame(command, headers, body) {
  let out = command + '\n';
  const keys = Object.keys(headers || {});
  for (let i = 0; i < keys.length; i++) {
    const k = keys[i];
    out += k + ':' + headers[k] + '\n';
  }
  out += '\n';
  if (body) out += body;
  out += '\0';
  return out;
}

export function runStompSubscriptions(wsUrl, destinations, opts) {
  const durationMs = (opts && opts.durationMs) || 15000;
  const requireTelemetry = !opts || opts.requireTelemetry !== false;
  const t0 = Date.now();
  let connected = false;
  let firstTelemetryAt = null;
  let telemetryCount = 0;
  let buffer = '';

  const res = ws.connect(wsUrl, { tags: { name: 'stomp_ws' } }, function (socket) {
    socket.on('open', function () {
      socket.send(
        buildFrame('CONNECT', {
          'accept-version': '1.1,1.2',
          'heart-beat': '0,0',
        }),
      );
    });

    socket.on('message', function (data) {
      buffer += typeof data === 'string' ? data : String(data);
      const chunks = buffer.split('\0');
      buffer = chunks.pop() || '';
      for (let i = 0; i < chunks.length; i++) {
        const chunk = chunks[i];
        if (!chunk || !chunk.trim()) continue;
        let frame;
        try {
          frame = parseStompFrame(chunk);
        } catch (_) {
          stompErrors.add(1);
          continue;
        }

        if (frame.command === 'CONNECTED') {
          connected = true;
          stompConnectMs.add(Date.now() - t0);
          for (let d = 0; d < destinations.length; d++) {
            socket.send(
              buildFrame('SUBSCRIBE', {
                id: 'sub-' + d,
                destination: destinations[d],
                ack: 'auto',
              }),
            );
          }
          continue;
        }

        if (frame.command === 'ERROR') {
          stompErrors.add(1);
          continue;
        }

        if (frame.command === 'MESSAGE') {
          stompMessages.add(1);
          const dest = frame.headers.destination || '';
          if (dest.indexOf('/topic/telemetry.') === 0) {
            stompTelemetryMessages.add(1);
            telemetryCount += 1;
            if (firstTelemetryAt === null) {
              firstTelemetryAt = Date.now();
              stompFirstMsgMs.add(firstTelemetryAt - t0);
            }
          } else if (dest.indexOf('/topic/risk.') === 0) {
            stompRiskMessages.add(1);
          } else if (dest.indexOf('/topic/alerts.') === 0) {
            stompAlertMessages.add(1);
          }
        }
      }
    });

    socket.on('error', function () {
      stompErrors.add(1);
    });

    socket.setTimeout(function () {
      try {
        socket.send(buildFrame('DISCONNECT', { receipt: 'bye-1' }));
      } catch (_) {
        
      }
      socket.close();
    }, durationMs);
  });

  check(res, {
    'stomp ws status 101': (r) => r && r.status === 101,
  });
  check(
    { connected: connected, telemetryCount: telemetryCount },
    {
      'stomp CONNECTED received': (r) => r.connected === true,
      'stomp telemetry received': (r) => !requireTelemetry || r.telemetryCount > 0,
    },
  );

  return {
    connected,
    telemetryCount,
    firstTelemetryMs: firstTelemetryAt ? firstTelemetryAt - t0 : null,
  };
}

export function telemetryDestination(token) {
  return '/topic/telemetry.' + token;
}

export function riskDestination(token) {
  return '/topic/risk.' + token;
}

export function alertsDestination(token) {
  return '/topic/alerts.' + token;
}
