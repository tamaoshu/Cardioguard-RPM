import { useEffect, useState } from "react";
import type { PatientSummary, RiskStatus } from "../types";
import {
  getSharedStompClient,
  riskDestination,
  telemetryDestination,
} from "../ws/stompClient";

export interface LiveCardState {
  bpm: number | null;
  sqi: number | null;
  risk: RiskStatus | string | null;
}

export function useDashboardLive(patients: PatientSummary[]) {
  const [live, setLive] = useState<Record<string, LiveCardState>>({});

  useEffect(() => {
    if (patients.length === 0) {
      setLive({});
      return;
    }

    const client = getSharedStompClient();
    const unsubs: Array<() => void> = [];

    for (const patient of patients) {
      const token = patient.telemetryToken;
      unsubs.push(
        client.subscribe(riskDestination(token), (body) => {
          try {
            const msg = JSON.parse(body) as {
              risk_status?: string;
              sqi?: number;
            };
            setLive((prev) => ({
              ...prev,
              [patient.id]: {
                bpm: prev[patient.id]?.bpm ?? null,
                sqi: msg.sqi ?? prev[patient.id]?.sqi ?? null,
                risk: msg.risk_status ?? prev[patient.id]?.risk ?? null,
              },
            }));
          } catch {
            
          }
        }),
      );
      unsubs.push(
        client.subscribe(telemetryDestination(token), (body) => {
          try {
            const msg = JSON.parse(body) as {
              analysis?: { hr_bpm?: number; sqi?: number; window_ready?: boolean };
            };
            if (!msg.analysis) return;
            setLive((prev) => ({
              ...prev,
              [patient.id]: {
                bpm: msg.analysis?.hr_bpm ?? prev[patient.id]?.bpm ?? null,
                sqi: msg.analysis?.sqi ?? prev[patient.id]?.sqi ?? null,
                risk: prev[patient.id]?.risk ?? null,
              },
            }));
          } catch {
            
          }
        }),
      );
    }

    return () => {
      unsubs.forEach((u) => u());
    };
  }, [patients]);

  return live;
}
