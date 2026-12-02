import type { CreatePatientRequest, PatientDetail, PatientSummary } from "../types";
import { http } from "./http";

export async function listPatients(): Promise<PatientSummary[]> {
  const { data } = await http.get<PatientSummary[]>("/api/patients");
  return data;
}

export async function getPatient(patientId: string): Promise<PatientDetail> {
  const { data } = await http.get<PatientDetail>(`/api/patients/${patientId}`);
  return data;
}

export async function createPatient(payload: CreatePatientRequest): Promise<PatientDetail> {
  const { data } = await http.post<PatientDetail>("/api/patients", payload);
  return data;
}

export async function updateThreshold(patientId: string, alertThreshold: number): Promise<PatientDetail> {
  const { data } = await http.patch<PatientDetail>(`/api/patients/${patientId}/threshold`, {
    alertThreshold,
  });
  return data;
}

export interface ClearDemoRecordsResult {
  patientId: string;
  telemetryToken: string;
  alertsDeleted: number;
  reportsDeleted: number;
}
export const DEMO_TELEMETRY_TOKEN = "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d";

export function isDemoPatient(telemetryToken: string | null | undefined): boolean {
  return telemetryToken === DEMO_TELEMETRY_TOKEN;
}

export async function clearDemoPatientRecords(
  patientId: string,
): Promise<ClearDemoRecordsResult> {
  const { data } = await http.delete<ClearDemoRecordsResult>(
    `/api/patients/${patientId}/demo-records`,
  );
  return data;
}

export type DeletePatientResult = ClearDemoRecordsResult;

export async function deletePatient(patientId: string): Promise<DeletePatientResult> {
  const { data } = await http.delete<DeletePatientResult>(`/api/patients/${patientId}`);
  return data;
}
