import type { AlertResponse } from "../types.ts";

export function upsertAlertInList(
  prev: AlertResponse[],
  incoming: AlertResponse,
): AlertResponse[] {
  const index = prev.findIndex((item) => item.id === incoming.id);
  if (index === -1) {
    return [incoming, ...prev];
  }
  const next = prev.slice();
  next[index] = incoming;
  return next;
}

export function formatEventDuration(
  createdAt: string,
  lastTriggeredAt: string | undefined,
  labels: { sec: string; min: string },
): string {
  const startMs = Date.parse(createdAt);
  const endMs = lastTriggeredAt ? Date.parse(lastTriggeredAt) : startMs;
  if (!Number.isFinite(startMs) || !Number.isFinite(endMs) || endMs <= startMs) {
    return `0 ${labels.sec}`;
  }
  const totalSec = Math.round((endMs - startMs) / 1000);
  if (totalSec < 60) {
    return `${totalSec} ${labels.sec}`;
  }
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  return secs > 0 ? `${mins} ${labels.min} ${secs} ${labels.sec}` : `${mins} ${labels.min}`;
}
