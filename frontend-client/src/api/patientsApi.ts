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
