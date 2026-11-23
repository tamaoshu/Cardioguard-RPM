import { useCallback, useEffect, useRef, useState } from "react";
import type {
  AlertResponse,
  AnalysisBlock,
  ProcessedMessage,
  RiskStatusPayload,
} from "../types";
import { RING_CAPACITY } from "../types";
import {
  alertsDestination,
  getSharedStompClient,
  riskDestination,
  telemetryDestination,
} from "../ws/stompClient";

export interface ValidationSegment {
  label: string;
  match: boolean | null;
}

interface TelemetryState {
  connected: boolean;
  raw: number[];
  filtered: number[];
  analysis: AnalysisBlock | null;
  risk: RiskStatusPayload | null;
  alerts: AlertResponse[];
  gtSegments: ValidationSegment[];
  aiSegments: ValidationSegment[];
  lastGt: string | null;
  lastPred: string | null;
  pSeries: Array<{ t: number; p: number }>;
  signalSource: string | null;
}

const MAX_SEGMENTS = 60;
const MAX_P_POINTS = 120;

function pushRing(prev: number[], chunk: number[] | undefined): number[] {
  if (!chunk || chunk.length === 0) return prev;
  const next = prev.length === 0 ? chunk.slice() : prev.concat(chunk);
  if (next.length <= RING_CAPACITY) return next;
  return next.slice(next.length - RING_CAPACITY);
}

function pushSegment(
  prev: ValidationSegment[],
  label: string | null | undefined,
  match: boolean | null,
): ValidationSegment[] {
  if (!label) return prev;
  const next = [...prev, { label, match }];
  return next.length > MAX_SEGMENTS ? next.slice(next.length - MAX_SEGMENTS) : next;
}

export function usePatientTelemetry(telemetryToken: string | null | undefined) {
  const [state, setState] = useState<TelemetryState>({
    connected: false,
    raw: [],
    filtered: [],
    analysis: null,
    risk: null,
    alerts: [],
    gtSegments: [],
    aiSegments: [],
    lastGt: null,
    lastPred: null,
    pSeries: [],
    signalSource: null,
  });

  const onWindowReadyRef = useRef<((msg: ProcessedMessage) => void) | null>(null);

  useEffect(() => {
    if (!telemetryToken) return;

    const client = getSharedStompClient();

    setState({
      connected: client.isConnected(),
      raw: [],
      filtered: [],
      analysis: null,
      risk: null,
      alerts: [],
      gtSegments: [],
      aiSegments: [],
      lastGt: null,
      lastPred: null,
      pSeries: [],
      signalSource: null,
    });

    const unsubTelemetry = client.subscribe(telemetryDestination(telemetryToken), (body) => {
      try {
        const msg = JSON.parse(body) as ProcessedMessage;
        setState((prev) => {
          const analysis = msg.analysis ?? null;
          const windowReady = Boolean(analysis?.window_ready);

          const latchedAnalysis = windowReady ? analysis : prev.analysis;
          const nextSource = msg.signal_source ?? prev.signalSource;
          const sourceChanged =
            nextSource != null &&
            prev.signalSource != null &&
            nextSource !== prev.signalSource;

          const rawBase = sourceChanged ? [] : prev.raw;
          const filteredBase = sourceChanged ? [] : prev.filtered;
          return {
            ...prev,
            connected: true,
            raw: pushRing(rawBase, msg.waveform_chunk?.raw),
            filtered: pushRing(filteredBase, msg.waveform_chunk?.filtered),
            analysis: sourceChanged ? (windowReady ? analysis : null) : latchedAnalysis,
            signalSource: nextSource,
            lastGt: windowReady
              ? analysis?.ground_truth_class ?? (sourceChanged ? null : prev.lastGt)
              : sourceChanged
                ? null
                : prev.lastGt,
            lastPred: windowReady
              ? analysis?.predicted_class ?? (sourceChanged ? null : prev.lastPred)
              : sourceChanged
                ? null
                : prev.lastPred,
            gtSegments: windowReady
              ? pushSegment(
                  sourceChanged ? [] : prev.gtSegments,
                  analysis?.ground_truth_class,
                  analysis?.is_match ?? null,
                )
              : sourceChanged
                ? []
                : prev.gtSegments,
            aiSegments: windowReady
              ? pushSegment(
                  sourceChanged ? [] : prev.aiSegments,
                  analysis?.predicted_class,
                  analysis?.is_match ?? null,
                )
              : sourceChanged
                ? []
                : prev.aiSegments,
          };
        });
        if (msg.analysis?.window_ready) {
          onWindowReadyRef.current?.(msg);
        }
      } catch {
        
      }
    });

    const unsubRisk = client.subscribe(riskDestination(telemetryToken), (body) => {
      try {
        const risk = JSON.parse(body) as RiskStatusPayload;
        setState((prev) => {
          const point = { t: Date.now(), p: risk.p_arrhythmia };
          const pSeries = [...prev.pSeries, point];
          return {
            ...prev,
            connected: true,
            risk,
            pSeries: pSeries.length > MAX_P_POINTS ? pSeries.slice(pSeries.length - MAX_P_POINTS) : pSeries,
          };
        });
      } catch {
        
      }
    });

    const unsubAlerts = client.subscribe(alertsDestination(telemetryToken), (body) => {
      try {
        const alert = JSON.parse(body) as AlertResponse;
        setState((prev) => {
          if (prev.alerts.some((a) => a.id === alert.id)) return prev;
          return { ...prev, alerts: [alert, ...prev.alerts] };
        });
      } catch {
        
      }
    });

    const poll = window.setInterval(() => {
      setState((prev) =>
        prev.connected === client.isConnected()
          ? prev
          : { ...prev, connected: client.isConnected() },
      );
    }, 1000);

    return () => {
      unsubTelemetry();
      unsubRisk();
      unsubAlerts();
      window.clearInterval(poll);
    };
  }, [telemetryToken]);

  const setAlerts = useCallback((alerts: AlertResponse[]) => {
    setState((prev) => ({ ...prev, alerts }));
  }, []);

  const upsertAlert = useCallback((alert: AlertResponse) => {
    setState((prev) => ({
      ...prev,
      alerts: prev.alerts.map((a) => (a.id === alert.id ? alert : a)),
    }));
  }, []);

  const clearSessionUi = useCallback(() => {
    setState((prev) => ({
      ...prev,
      raw: [],
      filtered: [],
      analysis: null,
      risk: null,
      alerts: [],
      gtSegments: [],
      aiSegments: [],
      lastGt: null,
      lastPred: null,
      pSeries: [],
    }));
  }, []);

  const onWindowReady = useCallback((handler: ((msg: ProcessedMessage) => void) | null) => {
    onWindowReadyRef.current = handler;
  }, []);

  return { ...state, setAlerts, upsertAlert, clearSessionUi, onWindowReady };
}
