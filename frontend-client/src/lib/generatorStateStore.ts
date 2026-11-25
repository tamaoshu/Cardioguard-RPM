import type { GeneratorState } from "../components/GeneratorControl";

const STORAGE_KEY = "cardioguard.generatorState.v1";

type StoreMap = Record<string, GeneratorState>;

function readAll(): StoreMap {
  try {
    const raw = sessionStorage.getItem(STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as StoreMap;
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
}

function writeAll(map: StoreMap): void {
  try {
    sessionStorage.setItem(STORAGE_KEY, JSON.stringify(map));
  } catch {
    
  }
}

export function loadGeneratorState(patientId: string): GeneratorState | null {
  const saved = readAll()[patientId];
  return saved ?? null;
}

export function saveGeneratorState(patientId: string, state: GeneratorState): void {
  const map = readAll();
  map[patientId] = state;
  writeAll(map);
}

export function clearGeneratorState(patientId: string): void {
  const map = readAll();
  if (!(patientId in map)) return;
  delete map[patientId];
  writeAll(map);
}
