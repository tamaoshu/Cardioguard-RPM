import type { ControlRequest } from "../types";
import { http } from "./http";

export async function sendTelemetryControl(
  patientId: string,
  body: ControlRequest,
): Promise<Record<string, unknown>> {
  const { data } = await http.post<Record<string, unknown>>(
    `/api/telemetry/${patientId}/control`,
    body,
  );
  return data;
}
