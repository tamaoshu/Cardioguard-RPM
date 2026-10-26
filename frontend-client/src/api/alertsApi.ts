import type { AlertResponse } from "../types";
import { http } from "./http";

export async function listAlerts(patientId: string): Promise<AlertResponse[]> {
  const { data } = await http.get<AlertResponse[]>(`/api/patients/${patientId}/alerts`);
  return data;
}

export async function acknowledgeAlert(patientId: string, alertId: string): Promise<AlertResponse> {
  const { data } = await http.post<AlertResponse>(
    `/api/patients/${patientId}/alerts/${alertId}/ack`,
  );
  return data;
}
