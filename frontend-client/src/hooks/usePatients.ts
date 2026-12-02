import { useCallback, useEffect, useState } from "react";
import { apiErrorMessage } from "../api/http";
import * as patientsApi from "../api/patientsApi";
import type { CreatePatientRequest, PatientSummary } from "../types";

export function usePatients() {
  const [patients, setPatients] = useState<PatientSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const reload = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await patientsApi.listPatients();
      setPatients(data);
    } catch (err) {
      setError(apiErrorMessage(err, "Failed to load patients"));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void reload();
  }, [reload]);

  const create = useCallback(async (payload: CreatePatientRequest) => {
    const created = await patientsApi.createPatient(payload);
    setPatients((prev) => [created, ...prev]);
    return created;
  }, []);

  const remove = useCallback(async (patientId: string) => {
    await patientsApi.deletePatient(patientId);
    setPatients((prev) => prev.filter((p) => p.id !== patientId));
  }, []);

  return { patients, loading, error, reload, create, remove };
}
