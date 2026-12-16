"""Compute all ablation metrics and patient-level uncertainty from saved probabilities."""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from prediction_io import sha256_file
from train import predict_with_thresholds

ROOT = Path(__file__).resolve().parent
METRIC_NAMES = (
    "macro_f1",
    "macro_auc",
    "precision_normal",
    "precision_arrhythmia",
    "precision_noise",
    "recall_normal",
    "recall_arrhythmia",
    "recall_noise",
    "min_recall",
)
BOOTSTRAP_METRICS = (
    "macro_f1",
    "recall_normal",
    "recall_arrhythmia",
    "recall_noise",
)


@dataclass(frozen=True)
class View:
    name: str
    source_config: str
    rule: str
    tau: float | None = None
    noise_threshold: float | None = None
    alias_of: str = ""


def _probabilities(frame: pd.DataFrame) -> np.ndarray:
    return frame[["p_normal", "p_arr", "p_noise"]].to_numpy(dtype=np.float64)


def _predict(view: View, probabilities: np.ndarray) -> np.ndarray:
    if view.rule == "argmax":
        return probabilities.argmax(axis=1).astype(np.int64)
    if view.rule == "threshold":
        assert view.tau is not None and view.noise_threshold is not None
        return predict_with_thresholds(
            probabilities,
            tau=view.tau,
            noise_threshold=view.noise_threshold,
        )
    raise ValueError(f"Unknown decision rule {view.rule!r}")


def _confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return np.bincount(3 * y_true + y_pred, minlength=9).reshape(3, 3)


def _metrics_from_confusion(confusion: np.ndarray) -> dict[str, float]:
    diagonal = np.diag(confusion).astype(np.float64)
    actual = confusion.sum(axis=1).astype(np.float64)
    predicted = confusion.sum(axis=0).astype(np.float64)
    recall = np.divide(
        diagonal, actual, out=np.zeros(3, dtype=np.float64), where=actual > 0
    )
    precision = np.divide(
        diagonal,
        predicted,
        out=np.zeros(3, dtype=np.float64),
        where=predicted > 0,
    )
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros(3, dtype=np.float64),
        where=(precision + recall) > 0,
    )
    return {
        "macro_f1": float(f1.mean()),
        "precision_normal": float(precision[0]),
        "precision_arrhythmia": float(precision[1]),
        "precision_noise": float(precision[2]),
        "recall_normal": float(recall[0]),
        "recall_arrhythmia": float(recall[1]),
        "recall_noise": float(recall[2]),
        "min_recall": float(recall.min()),
    }


def _metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, float]:
    result = _metrics_from_confusion(_confusion(y_true, y_pred))
    result["macro_auc"] = float(
        roc_auc_score(y_true, probabilities, multi_class="ovr", average="macro")
    )
    return result


def _load_frame(out_dir: Path, config: str, seed: int, split: str) -> pd.DataFrame:
    path = (
        out_dir
        / "runs"
        / config
        / f"seed_{seed}"
        / f"{split}_predictions.parquet"
    )
    frame = pd.read_parquet(path)
    required = {
        "record_id",
        "patient_group",
        "window_start",
        "fs",
        "y_true",
        "p_normal",
        "p_arr",
        "p_noise",
    }
    if missing := required - set(frame.columns):
        raise KeyError(f"{path} lacks {sorted(missing)}")
    return frame


def _views(selection: dict[str, object]) -> list[View]:
    selected = str(selection["selected_config"])
    thresholds = selection["thresholds"]
    assert isinstance(thresholds, dict)
    final_tau = float(thresholds["tau_afib"])
    final_noise = float(thresholds["tau_noise"])
    return [
        View("baseline", "baseline_no_ema", "argmax"),
        View("+EMA", "reference_old_final", "argmax"),
        View(
            "+EMA+thresholds_0.50_0.50",
            "reference_old_final",
            "threshold",
            0.5,
            0.5,
        ),
        View(
            "without_attention",
            "no_attention",
            "threshold",
            0.5,
            0.5,
        ),
        View(
            "without_augmentation",
            "no_augmentation",
            "threshold",
            0.5,
            0.5,
        ),
        View(
            "reference_old_final",
            "reference_old_final",
            "threshold",
            0.5,
            0.5,
            alias_of="+EMA+thresholds_0.50_0.50",
        ),
        View(
            "final",
            selected,
            "threshold",
            final_tau,
            final_noise,
        ),
    ]


def _patient_confusions(
    frame: pd.DataFrame,
    y_pred: np.ndarray,
    groups: list[str],
) -> np.ndarray:
    y_true = frame["y_true"].to_numpy(dtype=np.int64)
    patient_group = frame["patient_group"].astype(str).to_numpy()
    return np.stack(
        [_confusion(y_true[patient_group == group], y_pred[patient_group == group]) for group in groups]
    )


def analyze(
    in_dir: Path,
    out_dir: Path,
    seeds: list[int],
    *,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    selection = json.loads((in_dir / "selection.json").read_text(encoding="utf-8"))
    views = _views(selection)
    _write_run_manifest(in_dir, out_dir, seeds)
    base = _load_frame(in_dir, "reference_old_final", seeds[0], "test")
    groups = sorted(base["patient_group"].astype(str).unique())
    if len(groups) != 26:
        raise ValueError(f"Expected 26 held-out patient groups, got {len(groups)}")
    identity_columns = ["record_id", "patient_group", "window_start", "fs", "y_true"]

    per_run_rows: list[dict[str, object]] = []
    metric_by_view: dict[str, dict[int, dict[str, float]]] = {}
    confusion_by_view: dict[str, dict[int, np.ndarray]] = {}
    for view in views:
        metric_by_view[view.name] = {}
        confusion_by_view[view.name] = {}
        for seed in seeds:
            frame = _load_frame(in_dir, view.source_config, seed, "test")
            if not frame[identity_columns].equals(base[identity_columns]):
                raise ValueError(
                    f"Test rows differ for view={view.name}, seed={seed}; "
                    "paired analysis is invalid"
                )
            probabilities = _probabilities(frame)
            y_true = frame["y_true"].to_numpy(dtype=np.int64)
            y_pred = _predict(view, probabilities)
            metrics = _metrics(y_true, y_pred, probabilities)
            metric_by_view[view.name][seed] = metrics
            confusion_by_view[view.name][seed] = _patient_confusions(
                frame, y_pred, groups
            )
            per_run_rows.append(
                {
                    "config": view.name,
                    "source_config": view.source_config,
                    "alias_of": view.alias_of,
                    "decision_rule": view.rule,
                    "tau_afib": view.tau,
                    "tau_noise": view.noise_threshold,
                    "seed": seed,
                    **metrics,
                }
            )

    per_run = pd.DataFrame(per_run_rows)
    per_run.to_csv(out_dir / "per_run_metrics.csv", index=False)

    rng = np.random.default_rng(bootstrap_seed)
    draws = np.stack(
        [
            np.bincount(
                rng.integers(0, len(groups), size=len(groups)),
                minlength=len(groups),
            )
            for _ in range(bootstrap_samples)
        ]
    )
    bootstrap_values: dict[str, dict[str, np.ndarray]] = {
        view.name: {
            metric: np.empty(bootstrap_samples, dtype=np.float64)
            for metric in BOOTSTRAP_METRICS
        }
        for view in views
    }
    for view in views:
        for sample_index, counts in enumerate(draws):
            values = {metric: [] for metric in BOOTSTRAP_METRICS}
            for seed in seeds:
                patient_cms = confusion_by_view[view.name][seed]
                confusion = np.tensordot(counts, patient_cms, axes=(0, 0))
                metrics = _metrics_from_confusion(confusion)
                for metric in BOOTSTRAP_METRICS:
                    values[metric].append(metrics[metric])
            for metric in BOOTSTRAP_METRICS:
                bootstrap_values[view.name][metric][sample_index] = float(
                    np.mean(values[metric])
                )

    table_rows: list[dict[str, object]] = []
    for view in views:
        subset = per_run[per_run["config"] == view.name]
        row: dict[str, object] = {
            "config": view.name,
            "source_config": view.source_config,
            "alias_of": view.alias_of,
            "decision_rule": view.rule,
            "tau_afib": view.tau,
            "tau_noise": view.noise_threshold,
            "n_seeds": len(seeds),
            "n_test_patient_groups": len(groups),
        }
        for metric in METRIC_NAMES:
            row[f"{metric}_mean"] = float(subset[metric].mean())
            row[f"{metric}_std"] = float(subset[metric].std(ddof=1))
        for metric in BOOTSTRAP_METRICS:
            low, high = np.quantile(
                bootstrap_values[view.name][metric], [0.025, 0.975]
            )
            row[f"{metric}_patient_ci_low"] = float(low)
            row[f"{metric}_patient_ci_high"] = float(high)
        table_rows.append(row)
    pd.DataFrame(table_rows).to_csv(out_dir / "table_3_2_new.csv", index=False)

    pairwise_rows: list[dict[str, object]] = []
    for left, right in itertools.combinations(views, 2):
        for metric in BOOTSTRAP_METRICS:
            per_seed_delta = [
                metric_by_view[left.name][seed][metric]
                - metric_by_view[right.name][seed][metric]
                for seed in seeds
            ]
            distribution = (
                bootstrap_values[left.name][metric]
                - bootstrap_values[right.name][metric]
            )
            low, high = np.quantile(distribution, [0.025, 0.975])
            significant = bool(low > 0.0 or high < 0.0)
            pairwise_rows.append(
                {
                    "config_a": left.name,
                    "config_b": right.name,
                    "metric": metric,
                    "delta_a_minus_b_mean_over_seeds": float(
                        np.mean(per_seed_delta)
                    ),
                    "patient_bootstrap_ci_low": float(low),
                    "patient_bootstrap_ci_high": float(high),
                    "significant_95pct": significant,
                    "interpretation": (
                        "significant"
                        if significant
                        else "difference within variability"
                    ),
                }
            )
    pd.DataFrame(pairwise_rows).to_csv(
        out_dir / "pairwise_diffs.csv", index=False
    )

    _write_threshold_analysis(in_dir, out_dir, seeds)
    _write_cv_vs_test(in_dir, out_dir, seeds[0])
    provenance = {
        "seeds": seeds,
        "bootstrap_unit": "patient_group",
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": bootstrap_seed,
        "n_test_patient_groups": len(groups),
        "paired_bootstrap": True,
        "metrics_source": "saved per-window parquet probabilities only",
        "outputs": {
            name: {
                "path": str(out_dir / name),
                "sha256": sha256_file(out_dir / name),
            }
            for name in (
                "per_run_metrics.csv",
                "table_3_2_new.csv",
                "pairwise_diffs.csv",
                "threshold_rules.csv",
                "cv_vs_test_by_group.csv",
                "cv_vs_test_outliers.csv",
                "run_manifest.csv",
            )
        },
    }
    (out_dir / "analysis_provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _write_run_manifest(in_dir: Path, out_dir: Path, seeds: list[int]) -> None:
    rows: list[dict[str, object]] = []
    for config in (
        "reference_old_final",
        "baseline_no_ema",
        "no_attention",
        "no_augmentation",
    ):
        for seed in seeds:
            run_dir = in_dir / "runs" / config / f"seed_{seed}"
            report = json.loads(
                (run_dir / "report.json").read_text(encoding="utf-8")
            )
            chosen_index = int(report["chosen_epoch"]) - 1
            test_artifact = report["test_artifact"]
            rows.append(
                {
                    "config": config,
                    "seed": seed,
                    "folds": int(report["folds"]),
                    "epochs_budget": int(report["epochs_budget"]),
                    "chosen_epoch": int(report["chosen_epoch"]),
                    "oof_macro_f1": float(
                        report["oof"]["macro_f1_at_chosen"]
                    ),
                    "oof_selection_score": float(
                        report["oof"]["selection_per_epoch"][chosen_index]
                    ),
                    "elapsed_sec": float(report["elapsed_sec"]),
                    "checkpoint": str(run_dir / "model_best.pt"),
                    "checkpoint_sha256": str(
                        test_artifact["checkpoint_sha256"]
                    ),
                    "oof_predictions": str(
                        run_dir / "oof_predictions.parquet"
                    ),
                    "test_predictions": str(
                        run_dir / "test_predictions.parquet"
                    ),
                    "train_dataset_sha256": str(
                        report["artifacts"]["train_dataset_sha256"]
                    ),
                    "test_dataset_sha256": str(
                        test_artifact["dataset_sha256"]
                    ),
                }
            )
    pd.DataFrame(rows).to_csv(out_dir / "run_manifest.csv", index=False)


def _write_threshold_analysis(in_dir: Path, out_dir: Path, seeds: list[int]) -> None:
    rows: list[dict[str, object]] = []
    example: dict[str, object] | None = None
    for split in ("oof", "test"):
        for seed in seeds:
            frame = _load_frame(in_dir, "reference_old_final", seed, split)
            probabilities = _probabilities(frame)
            argmax = probabilities.argmax(axis=1)
            rules = {
                "argmax": argmax,
                "thresholds_0.50_0.50": predict_with_thresholds(
                    probabilities, tau=0.5, noise_threshold=0.5
                ),
                "thresholds_0.30_0.70": predict_with_thresholds(
                    probabilities, tau=0.3, noise_threshold=0.7
                ),
            }
            for name, predicted in rules.items():
                rows.append(
                    {
                        "split": split,
                        "seed": seed,
                        "rule": name,
                        "n_windows": len(argmax),
                        "n_changed_vs_argmax": int(np.sum(predicted != argmax)),
                        "fraction_changed_vs_argmax": float(
                            np.mean(predicted != argmax)
                        ),
                    }
                )
            if example is None:
                fixed = rules["thresholds_0.50_0.50"]
                indices = np.flatnonzero((fixed == 0) & (argmax != 0))
                if indices.size:
                    index = int(indices[0])
                    example = {
                        "split": split,
                        "seed": seed,
                        "row": index,
                        "argmax_class": int(argmax[index]),
                        "threshold_class": int(fixed[index]),
                        "p_normal": float(probabilities[index, 0]),
                        "p_arr": float(probabilities[index, 1]),
                        "p_noise": float(probabilities[index, 2]),
                    }
    frame = pd.DataFrame(rows)
    frame.to_csv(out_dir / "threshold_rules.csv", index=False)
    mean_changed = (
        frame.groupby(["split", "rule"])["n_changed_vs_argmax"]
        .mean()
        .reset_index()
    )
    lines = [
        "# Правила рішення на однакових ймовірностях",
        "",
        "Джерело: `runs/reference_old_final/seed_*/{oof,test}_predictions.parquet`.",
        "Пороги фінальної моделі вибрано лише з OOF і зафіксовано у `selection.json` до test-evaluation.",
        "",
        "Середня кількість змінених вікон відносно argmax:",
        "",
    ]
    for row in mean_changed.itertuples(index=False):
        lines.append(
            f"- {row.split}, {row.rule}: {float(row.n_changed_vs_argmax):.1f}."
        )
    if example is not None:
        lines.extend(
            [
                "",
                "Фактичний приклад, де порогове правило повертає Normal, хоча argmax — інший клас:",
                "",
                f"- `{json.dumps(example, ensure_ascii=False)}`",
            ]
        )
    (out_dir / "threshold_rules.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def _write_cv_vs_test(in_dir: Path, out_dir: Path, seed: int) -> None:
    rows: list[dict[str, object]] = []
    summaries: dict[str, dict[str, float]] = {}
    for split in ("oof", "test"):
        frame = _load_frame(in_dir, "reference_old_final", seed, split)
        probabilities = _probabilities(frame)
        y_pred = probabilities.argmax(axis=1)
        y_true = frame["y_true"].to_numpy(dtype=np.int64)
        summaries[split] = _metrics(y_true, y_pred, probabilities)
        group_keys = ["patient_group"]
        if split == "oof":
            group_keys.append("fold")
        for keys, subset in frame.assign(y_pred=y_pred).groupby(group_keys):
            if not isinstance(keys, tuple):
                keys = (keys,)
            confusion = _confusion(
                subset["y_true"].to_numpy(dtype=np.int64),
                subset["y_pred"].to_numpy(dtype=np.int64),
            )
            metrics = _metrics_from_confusion(confusion)
            rows.append(
                {
                    "split": split,
                    "patient_group": str(keys[0]),
                    "fold": int(keys[1]) if len(keys) > 1 else "",
                    "n_windows": len(subset),
                    "arrhythmia_support": int(confusion[1].sum()),
                    **metrics,
                }
            )
    detail = pd.DataFrame(rows)
    detail.to_csv(out_dir / "cv_vs_test_by_group.csv", index=False)
    eligible = detail[detail["arrhythmia_support"] > 0]
    outliers = (
        eligible.sort_values("recall_arrhythmia")
        .groupby("split", group_keys=False)
        .head(5)
    )
    outliers.to_csv(out_dir / "cv_vs_test_outliers.csv", index=False)

    lines = ["# CV проти test", ""]
    legacy_path = ROOT / "reports" / "cv_report.json"
    if legacy_path.is_file():
        # Optional: legacy 06 CV report (ext_v3 split with patient leakage).
        legacy_report = json.loads(legacy_path.read_text(encoding="utf-8"))
        chosen = int(legacy_report["chosen_epoch"]) - 1
        legacy_oof_arr = float(legacy_report["oof"]["recall_per_epoch"][chosen][1])
        legacy_test_arr = float(legacy_report["test"]["recall_per_class"][1])
        lines += [
            "## Legacy 06",
            "",
            f"- OOF recall аритмії на вибраній епосі: `{legacy_oof_arr:.6f}`.",
            f"- Test recall аритмії: `{legacy_test_arr:.6f}`.",
            "",
        ]
    lines += [
        f"## Новий split_v2, reference seed {seed}, однаковий argmax",
        "",
        f"- OOF recall аритмії: `{summaries['oof']['recall_arrhythmia']:.6f}`.",
        f"- Test recall аритмії: `{summaries['test']['recall_arrhythmia']:.6f}`.",
        "- Деталі за patient_group/fold: `cv_vs_test_by_group.csv`; п'ять найнижчих recall серед груп із підтримкою аритмії: `cv_vs_test_outliers.csv`.",
        "- Розрив пояснюється різним складом пацієнтів і нерівномірною складністю записів; test не використовувався для вибору епохи, конфігурації чи порогів.",
    ]
    (out_dir / "cv_vs_test.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--in-dir",
        type=Path,
        default=None,
        help="Optional read-only input directory containing selection.json and runs/ (defaults to --out-dir).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results_new" / "ablation",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261212)
    args = parser.parse_args(argv)
    in_dir = args.in_dir if args.in_dir is not None else args.out_dir
    analyze(
        in_dir,
        args.out_dir,
        args.seeds,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )


if __name__ == "__main__":
    main()
