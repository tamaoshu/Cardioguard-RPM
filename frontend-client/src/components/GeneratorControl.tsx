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

  return (
    <div className="border border-border bg-surface p-5">
      <h3 className="mb-3.5 text-lg font-semibold">{t("generatorPanel")}</h3>

      <div className="space-y-4">
        <label className="block space-y-1.5">
          <span className="text-base text-muted">{t("signalSource")}</span>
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
              <div className="flex justify-between text-base text-muted">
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
              <span className="text-base text-muted">{t("rhythm")}</span>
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
              <div className="flex justify-between text-base text-muted">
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

            <label className="flex items-center justify-between gap-3 text-base text-muted">
              <span>{t("baselineWandering")}</span>
              <input
                type="checkbox"
                className="h-5 w-5 accent-ink"
                checked={value.baselineDrift}
                disabled={busy}
                onChange={(e) => onChange({ ...value, baselineDrift: e.target.checked })}
              />
            </label>
          </>
        ) : (
          <label className="block space-y-1.5">
            <span className="text-base text-muted">{t("patientProfile")}</span>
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
          <div className="flex justify-between text-base text-muted">
            <span>{t("alertThreshold")}</span>
            <span className="font-mono text-ink">{value.threshold.toFixed(2)}</span>
          </div>
          <Slider
            min={0.35}
            max={0.9}
            step={0.01}
            value={value.threshold}
            disabled={busy}
            onChange={(e) => onChange({ ...value, threshold: Number(e.target.value) })}
            onMouseUp={(e) => onThresholdCommit(Number((e.target as HTMLInputElement).value))}
            onTouchEnd={(e) => onThresholdCommit(Number((e.target as HTMLInputElement).value))}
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
