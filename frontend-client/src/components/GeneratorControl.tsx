import { useEffect, useState } from "react";
import type { DatasetProfile, RhythmType, SignalMode } from "../types";
import { useI18n } from "../i18n/I18nContext";
import { Button } from "./ui/Button";
import { Select } from "./ui/Select";
import { Slider } from "./ui/Slider";

export interface GeneratorState {
  mode: SignalMode;
  bpm: number;
  rhythmType: RhythmType;
  noiseLevel: number;
  baselineDrift: boolean;
  profile: DatasetProfile;
  threshold: number;
  running: boolean;
}

interface Props {
  value: GeneratorState;
  busy?: boolean;
  onChange: (next: GeneratorState) => void;
  onStart: () => void;
  onStop: () => void;
  onApply: () => void;
  onThresholdCommit: (threshold: number) => void;
}

export function GeneratorControl({
  value,
  busy = false,
  onChange,
  onStart,
  onStop,
  onApply,
  onThresholdCommit,
}: Props) {
  const { t } = useI18n();
  const [localTau, setLocalTau] = useState(value.threshold);

  useEffect(() => {
    setLocalTau(value.threshold);
  }, [value.threshold]);

  return (
    <div className="border border-border bg-surface p-4">
      <h3 className="mb-3 text-sm font-medium">{t("generatorPanel")}</h3>

      <div className="space-y-4">
        <label className="block space-y-1.5">
          <span className="text-xs text-muted">{t("signalSource")}</span>
          <Select
            value={value.mode}
            disabled={busy}
            onChange={(e) =>
              onChange({ ...value, mode: e.target.value === "dataset" ? "dataset" : "synthetic" })
            }
          >
            <option value="synthetic">{t("synthetic")}</option>
            <option value="dataset">{t("dataset")}</option>
          </Select>
        </label>

        {value.mode === "synthetic" ? (
          <>
            <label className="block space-y-1.5">
              <div className="flex justify-between text-xs text-muted">
                <span>{t("targetBpm")}</span>
                <span className="font-mono text-ink">{value.bpm}</span>
              </div>
              <Slider
                min={40}
                max={180}
                step={1}
                value={value.bpm}
                disabled={busy}
                onChange={(e) => onChange({ ...value, bpm: Number(e.target.value) })}
              />
            </label>

            <label className="block space-y-1.5">
              <span className="text-xs text-muted">{t("rhythm")}</span>
              <Select
                value={value.rhythmType}
                disabled={busy}
                onChange={(e) => onChange({ ...value, rhythmType: e.target.value as RhythmType })}
              >
                <option value="NORMAL">{t("rhythmNormal")}</option>
                <option value="AFIB">{t("rhythmAfib")}</option>
                <option value="BRADYCARDIA">{t("rhythmBrady")}</option>
                <option value="TACHYCARDIA">{t("rhythmTachy")}</option>
              </Select>
            </label>

            <label className="block space-y-1.5">
              <div className="flex justify-between text-xs text-muted">
                <span>{t("noiseAmplitude")}</span>
                <span className="font-mono text-ink">{value.noiseLevel.toFixed(2)}</span>
              </div>
              <Slider
                min={0}
                max={0.5}
                step={0.01}
                value={value.noiseLevel}
                disabled={busy}
                onChange={(e) => onChange({ ...value, noiseLevel: Number(e.target.value) })}
              />
            </label>

            <label className="flex items-center justify-between gap-3 text-xs text-muted">
              <span>{t("baselineWandering")}</span>
              <input
                type="checkbox"
                className="h-4 w-4 accent-white"
                checked={value.baselineDrift}
                disabled={busy}
                onChange={(e) => onChange({ ...value, baselineDrift: e.target.checked })}
              />
            </label>
          </>
        ) : (
          <label className="block space-y-1.5">
            <span className="text-xs text-muted">{t("patientProfile")}</span>
            <Select
              value={value.profile}
              disabled={busy}
              onChange={(e) => onChange({ ...value, profile: e.target.value as DatasetProfile })}
            >
              <option value="normal">{t("profileNormal")}</option>
              <option value="arrhythmia">{t("profileAfib")}</option>
              <option value="noise">{t("profileNoise")}</option>
            </Select>
          </label>
        )}

        <label className="block space-y-1.5">
          <div className="flex justify-between text-xs text-muted">
            <span>{t("alertThreshold")}</span>
            <span className="font-mono text-ink">{localTau.toFixed(2)}</span>
          </div>
          <Slider
            min={0.2}
            max={0.9}
            step={0.01}
            value={localTau}
            disabled={busy}
            onChange={(e) => setLocalTau(Number(e.target.value))}
            onMouseUp={() => {
              onChange({ ...value, threshold: localTau });
              onThresholdCommit(localTau);
            }}
            onTouchEnd={() => {
              onChange({ ...value, threshold: localTau });
              onThresholdCommit(localTau);
            }}
          />
        </label>

        <div className="flex flex-wrap gap-2 pt-1">
          {value.running ? (
            <Button variant="outline" disabled={busy} onClick={onStop}>
              {t("stopGenerator")}
            </Button>
          ) : (
            <Button disabled={busy} onClick={onStart}>
              {t("startGenerator")}
            </Button>
          )}
          <Button variant="outline" disabled={busy || !value.running} onClick={onApply}>
            {t("applyParams")}
          </Button>
        </div>
      </div>
    </div>
  );
}
