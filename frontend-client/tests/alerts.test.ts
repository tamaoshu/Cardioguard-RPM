import assert from "node:assert/strict";
import { test } from "node:test";
import type { AlertResponse } from "../src/types.ts";
import { formatEventDuration, upsertAlertInList } from "../src/lib/alerts.ts";

function makeAlert(overrides: Partial<AlertResponse> = {}): AlertResponse {
  return {
    id: "evt-1",
    patientId: "pat-1",
    detectedClass: "ARRHYTHMIA",
    confidence: 0.81,
    maxConfidence: 0.81,
    hrBpm: 112,
    sdnnMs: 42,
    rmssdMs: 31,
    sqiScore: 0.9,
    acknowledged: false,
    createdAt: "2026-12-24T10:00:00Z",
    lastTriggeredAt: "2026-12-24T10:00:00Z",
    triggerCount: 1,
    ...overrides,
  };
}

test("upsertAlertInList prepends a new event", () => {
  const first = makeAlert({ id: "evt-1" });
  const second = makeAlert({ id: "evt-2", createdAt: "2026-12-24T10:05:00Z" });
  const result = upsertAlertInList([first], second);
  assert.equal(result.length, 2);
  assert.equal(result[0].id, "evt-2");
  assert.equal(result[1].id, "evt-1");
});

test("upsertAlertInList updates an existing event in place without duplicating", () => {
  const original = makeAlert({ id: "evt-1", acknowledged: true, triggerCount: 1 });
  const other = makeAlert({ id: "evt-0" });
  const updated = makeAlert({
    id: "evt-1",
    acknowledged: true,
    triggerCount: 4,
    confidence: 0.88,
    maxConfidence: 0.94,
    lastTriggeredAt: "2026-12-24T10:01:30Z",
  });

  const result = upsertAlertInList([other, original], updated);
  assert.equal(result.length, 2);
  assert.equal(result[0].id, "evt-0");
  assert.equal(result[1].id, "evt-1");
  assert.equal(result[1].triggerCount, 4);
  assert.equal(result[1].maxConfidence, 0.94);
  assert.equal(result[1].acknowledged, true);
  assert.equal(result[1].lastTriggeredAt, "2026-12-24T10:01:30Z");
});

test("formatEventDuration formats zero, seconds, and minutes", () => {
  const labels = { sec: "s", min: "m" };
  assert.equal(formatEventDuration("2026-12-24T10:00:00Z", undefined, labels), "0 s");
  assert.equal(
    formatEventDuration("2026-12-24T10:00:00Z", "2026-12-24T10:00:45Z", labels),
    "45 s",
  );
  assert.equal(
    formatEventDuration("2026-12-24T10:00:00Z", "2026-12-24T10:02:00Z", labels),
    "2 m",
  );
  assert.equal(
    formatEventDuration("2026-12-24T10:00:00Z", "2026-12-24T10:02:15Z", labels),
    "2 m 15 s",
  );
});
