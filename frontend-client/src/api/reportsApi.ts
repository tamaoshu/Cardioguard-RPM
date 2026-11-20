import { http } from "./http";

export interface ClinicalReport {
  id: string;
  patientId: string;
  doctorId: string;
  soapSummaryText: string;
  sessionMetrics: Record<string, unknown>;
  llmSource: string;
  createdAt: string;
}

export interface ClinicalReportSummary {
  id: string;
  patientId: string;
  createdAt: string;
}

export async function generateSoapReport(
  patientId: string,
  sessionMinutes = 30,
): Promise<ClinicalReport> {
  const { data } = await http.post<ClinicalReport>(
    `/api/patients/${patientId}/reports/soap`,
    { sessionMinutes },
    { timeout: 600_000 },
  );
  return data;
}

export async function listReports(patientId: string): Promise<ClinicalReportSummary[]> {
  const { data } = await http.get<ClinicalReportSummary[]>(
    `/api/patients/${patientId}/reports`,
  );
  return data;
}

export async function getReport(
  patientId: string,
  reportId: string,
): Promise<ClinicalReport> {
  const { data } = await http.get<ClinicalReport>(
    `/api/patients/${patientId}/reports/${reportId}`,
  );
  return data;
}

export async function downloadReportPdf(reportId: string): Promise<Blob> {
  const { data } = await http.get<Blob>(`/api/reports/${reportId}/pdf`, {
    responseType: "blob",
  });
  return data;
}
