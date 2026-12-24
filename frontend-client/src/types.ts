export type UserRole = "ROLE_DOCTOR" | "ROLE_ADMIN";

export type RhythmType = "NORMAL" | "AFIB" | "TACHYCARDIA" | "BRADYCARDIA";

export type SignalMode = "synthetic" | "dataset";

export type PredictedClass = "NORMAL" | "ARRHYTHMIA" | "NOISE";

export type RiskStatus = "NORMAL" | "PRE_ALERT" | "CRITICAL" | "UNRELIABLE";

export type DatasetProfile = "normal" | "arrhythmia" | "noise";

export interface LoginResponse {
  accessToken: string;
  expiresInSeconds: number;
  tokenType: string;
  role: UserRole;
  email: string;
  fullName: string;
}

export interface AuthUser {
  email: string;
  fullName: string;
  role: UserRole;
}

export interface PatientSummary {
  id: string;
  telemetryToken: string;
  fullName: string;
  alertThreshold: number;
  birthYear: number;
  biologicalSex: string;
}

export interface PatientDetail extends PatientSummary {
  medicalHistory: string | null;
  assignedDoctorId: string;
}

export interface CreatePatientRequest {
  fullName: string;
  medicalHistory?: string;
  birthYear: number;
  biologicalSex: string;
  alertThreshold?: number;
}

export interface GeneratorParams {
  bpm?: number;
  rhythm_type?: RhythmType;
  noise_level?: number;
  baseline_drift?: boolean;
  profile?: DatasetProfile;
}

export interface ControlRequest {
  command: "START_GENERATOR" | "STOP_GENERATOR" | "UPDATE_GENERATOR" | "SWITCH_MODE";
  mode?: SignalMode;
  params?: GeneratorParams;
}

export interface WaveformChunk {
  raw: number[];
  filtered: number[];
}

export interface AnalysisBlock {
  window_ready: boolean;
  hr_bpm: number;
  sdnn_ms: number;
  rmssd_ms: number;
  sqi: number;
  predicted_class: PredictedClass | string;
  probabilities: Partial<Record<PredictedClass, number>>;
  ground_truth_class: PredictedClass | string;
  is_match: boolean | null;
  inference_latency_ms: number;
  alert_blocked: boolean;
  attention_weights?: number[] | null;
}

export const ATTENTION_TIME_STRIDE = 8;

export interface ProcessedMessage {
  telemetry_token: string;
  timestamp_ms: number;
  waveform_chunk: WaveformChunk;
  analysis: AnalysisBlock;
  signal_source?: SignalMode | string;
}

export interface RiskStatusPayload {
  telemetry_token: string;
  risk_status: RiskStatus | string;
  p_arrhythmia: number;
  threshold: number;
  sqi: number;
  window_ready: boolean;
}

export interface AlertResponse {
  id: string;
  patientId: string;
  detectedClass: string;
  confidence: number;
  hrBpm: number;
  sdnnMs: number;
  rmssdMs: number;
  sqiScore: number;
  acknowledged: boolean;
  createdAt: string;
  lastTriggeredAt?: string;
  triggerCount?: number;
  maxConfidence?: number;
}

export interface ConfusionCounts {
  tp: number;
  tn: number;
  fp: number;
  fn: number;
}

export const FS = 100;
export const WINDOW_SECONDS = 10;
export const RING_CAPACITY = FS * WINDOW_SECONDS;
