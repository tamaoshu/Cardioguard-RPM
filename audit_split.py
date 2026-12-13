"""Reproducible audit of the legacy ext_v3 ECG train/test split.

The script deliberately reads the persisted NPZ files instead of reconstructing
record lists from documentation. It also reproduces the five OOF folds used by
``train_cv.py``. No model is trained and no test-set choice is made here.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Iterable

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

ROOT: Final[Path] = Path(__file__).resolve().parent
DEFAULT_TRAIN_NPZ: Final[Path] = ROOT / "data" / "processed" / "dataset_train_ext_v3.npz"
DEFAULT_TEST_NPZ: Final[Path] = ROOT / "data" / "processed" / "dataset_test_ext_v3.npz"
DEFAULT_OUT_DIR: Final[Path] = ROOT / "results_new" / "split_audit"
DEFAULT_AFDB_DIR: Final[Path] = ROOT / "data" / "external" / "afdb"
DEFAULT_NSTDB_DIR: Final[Path] = ROOT / "data" / "external" / "nstdb"
PACEMAKER_RECORDS: Final[frozenset[int]] = frozenset({102, 104, 107, 217})
NSTDB_ID_BASE: Final[int] = 20_000_000
AFDB_ID_BASE: Final[int] = 300_000


@dataclass(frozen=True)
class RecordInfo:
    record_id: int
    source: str
    human_name: str
    patient_group: str


def decode_record(record_id: int) -> RecordInfo:
    """Decode the integer ID scheme used by prepare_extended_dataset.py."""
    rid = int(record_id)
    if rid >= NSTDB_ID_BASE:
        encoded = rid - NSTDB_ID_BASE
        patient = encoded // 100
        snr_code = encoded % 100
        snr = -(snr_code - 90) if snr_code >= 90 else snr_code
        snr_tag = f"_{abs(snr)}" if snr < 0 else f"{snr:02d}"
        return RecordInfo(rid, "NSTDB", f"{patient}e{snr_tag}", str(patient))
    if rid >= AFDB_ID_BASE:
        name = f"{rid - AFDB_ID_BASE:05d}"
        return RecordInfo(rid, "AFDB", name, name)
    if rid in {201, 202}:
        return RecordInfo(rid, "MIT-BIH", str(rid), "201_202")
    return RecordInfo(rid, "MIT-BIH", str(rid), str(rid))


def load_labels_and_records(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    with np.load(path) as data:
        missing = {"y", "record_ids"} - set(data.files)
        if missing:
            raise KeyError(f"{path} lacks keys: {sorted(missing)}")
        y = np.asarray(data["y"], dtype=np.int64)
        record_ids = np.asarray(data["record_ids"], dtype=np.int64)
    if y.ndim != 1 or record_ids.ndim != 1 or y.shape != record_ids.shape:
        raise ValueError(f"Invalid y/record_ids arrays in {path}")
    return y, record_ids


def rows_for_indices(
    record_ids: np.ndarray,
    indices: np.ndarray,
    split: str,
    fold: int | None,
) -> list[dict[str, str | int]]:
    counts = Counter(int(x) for x in record_ids[indices])
    rows: list[dict[str, str | int]] = []
    for rid in sorted(counts):
        info = decode_record(rid)
        rows.append(
            {
                "record_id": rid,
                "source": info.source,
                "split": split,
                "fold": "" if fold is None else fold,
                "n_windows": counts[rid],
                "patient_group": info.patient_group,
                "human_name": info.human_name,
            }
        )
    return rows


def patient_groups(record_ids: Iterable[int]) -> set[str]:
    return {decode_record(int(rid)).patient_group for rid in record_ids}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(
    path: Path,
    *,
    train_npz: Path,
    test_npz: Path,
    train_y: np.ndarray,
    train_ids: np.ndarray,
    test_y: np.ndarray,
    test_ids: np.ndarray,
    split_config: Path | None,
    seed: int,
    folds: int,
    group_aware_folds: bool,
) -> None:
    def dataset_entry(
        dataset_path: Path, y: np.ndarray, record_ids: np.ndarray
    ) -> dict[str, object]:
        records = set(int(x) for x in np.unique(record_ids))
        return {
            "path": str(dataset_path),
            "sha256": _sha256(dataset_path),
            "n_windows": int(y.size),
            "n_record_ids": len(records),
            "n_patient_groups": len(patient_groups(records)),
            "class_counts": {
                str(label): int(np.sum(y == label)) for label in range(3)
            },
        }

    payload: dict[str, object] = {
        "seed": seed,
        "cv_folds": folds,
        "cv_group_key": "patient_group" if group_aware_folds else "record_ids",
        "train": dataset_entry(train_npz, train_y, train_ids),
        "test": dataset_entry(test_npz, test_y, test_ids),
        "patient_group_overlap": sorted(
            patient_groups(train_ids) & patient_groups(test_ids)
        ),
    }
    if split_config is not None:
        payload["split_config"] = {
            "path": str(split_config),
            "sha256": _sha256(split_config),
        }
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def write_records_csv(
    path: Path,
    train_y: np.ndarray,
    train_ids: np.ndarray,
    test_ids: np.ndarray,
    *,
    folds: int,
    seed: int,
    group_aware_folds: bool,
) -> None:
    all_train = np.arange(train_ids.size)
    all_test = np.arange(test_ids.size)
    rows = rows_for_indices(train_ids, all_train, "train", None)
    rows.extend(rows_for_indices(test_ids, all_test, "test", None))

    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    dummy_x = np.zeros((train_y.size, 1), dtype=np.uint8)
    fold_groups: np.ndarray = train_ids
    if group_aware_folds:
        fold_groups = np.asarray(
            [decode_record(int(rid)).patient_group for rid in train_ids],
            dtype=object,
        )
    for fold, (fit_idx, val_idx) in enumerate(
        splitter.split(dummy_x, train_y, groups=fold_groups), start=1
    ):
        rows.extend(rows_for_indices(train_ids, fit_idx, "cv_train", fold))
        rows.extend(rows_for_indices(train_ids, val_idx, "cv_val", fold))

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "record_id",
                "source",
                "split",
                "fold",
                "n_windows",
                "patient_group",
                "human_name",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def _yn(value: bool) -> str:
    return "ТАК" if value else "НІ"


def _fmt(items: Iterable[object]) -> str:
    values = [str(x) for x in items]
    return ", ".join(values) if values else "немає"


def write_overlap_report(
    path: Path,
    train_ids: np.ndarray,
    test_ids: np.ndarray,
    *,
    train_npz: Path,
    test_npz: Path,
    afdb_dir: Path,
    nstdb_dir: Path,
    group_aware_folds: bool,
) -> None:
    train_records = set(int(x) for x in np.unique(train_ids))
    test_records = set(int(x) for x in np.unique(test_ids))
    train_groups = patient_groups(train_records)
    test_groups = patient_groups(test_records)
    overlap = sorted(train_groups & test_groups)

    pacemakers_present = sorted((train_records | test_records) & PACEMAKER_RECORDS)
    afdb_catalog = [
        line.strip()
        for line in (afdb_dir / "RECORDS").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    afdb_dat = sorted(p.stem for p in afdb_dir.glob("*.dat"))
    afdb_without_signal = sorted(set(afdb_catalog) - set(afdb_dat))
    afdb_train = sorted(
        decode_record(rid).human_name
        for rid in train_records
        if decode_record(rid).source == "AFDB"
    )
    afdb_test = sorted(
        decode_record(rid).human_name
        for rid in test_records
        if decode_record(rid).source == "AFDB"
    )
    nstdb_noise_tracks = [name for name in ("bw", "em", "ma") if (nstdb_dir / f"{name}.dat").is_file()]

    def side(record_id: int) -> str:
        locations = []
        if record_id in train_records:
            locations.append("train")
        if record_id in test_records:
            locations.append("test")
        return "+".join(locations) if locations else "відсутній"

    def nstdb_sides(patient: str) -> set[str]:
        result: set[str] = set()
        for rid in train_records:
            info = decode_record(rid)
            if info.source == "NSTDB" and info.patient_group == patient:
                result.add("train")
        for rid in test_records:
            info = decode_record(rid)
            if info.source == "NSTDB" and info.patient_group == patient:
                result.add("test")
        return result

    nst_118_sides = nstdb_sides("118")
    nst_119_sides = nstdb_sides("119")
    split_118 = side(118) not in nst_118_sides
    split_119 = side(119) not in nst_119_sides
    split_201_202 = side(201) != side(202)

    lines = [
        "# Аудит перетинів розбиття",
        "",
        f"Джерела чисел: `{train_npz.as_posix()}`, `{test_npz.as_posix()}`, "
        "каталоги `data/external/*/RECORDS` і наявні `.dat`.",
        "",
        "## Явні відповіді",
        "",
        f"- Перетин `patient_group` між train і test: **{_yn(bool(overlap))}** "
        f"— `{_fmt(overlap)}`.",
        f"- NSTDB 118e* і MIT-BIH 118 по різні боки: **{_yn(split_118)}** — "
        f"MIT 118: {side(118)}; NSTDB 118e*: {_fmt(sorted(nst_118_sides))}.",
        f"- NSTDB 119e* і MIT-BIH 119 по різні боки: **{_yn(split_119)}** — "
        f"MIT 119: {side(119)}; NSTDB 119e*: {_fmt(sorted(nst_119_sides))}.",
        f"- 201 і 202 по різні боки: **{_yn(split_201_202)}** — "
        f"201: {side(201)}; 202: {side(202)}; обидва мають "
        "`patient_group=201_202`.",
        f"- Кардіостимулятори 102/104/107/217 виключено: "
        f"**{_yn(not pacemakers_present)}**; знайдено: `{_fmt(pacemakers_present)}`.",
        f"- `bw`/`em`/`ma` є самостійними ECG-record IDs у train/test: **НІ**.",
        f"- `bw`/`em`/`ma` використовуються як джерело шуму для синтетичного mix "
        f"в обох поділах: **{_yn(set(nstdb_noise_tracks) == {'bw', 'em', 'ma'})}**. "
        "Код викликає `mix_noise_onto_normal_windows` окремо для MIT train і test; "
        "змішані вікна зберігають MIT `record_id`.",
        "",
        "## Кількості",
        "",
        f"- Train: {train_ids.size} вікон, {len(train_records)} record IDs, "
        f"{len(train_groups)} унікальних patient groups.",
        f"- Test: {test_ids.size} вікон, {len(test_records)} record IDs, "
        f"{len(test_groups)} унікальних patient groups.",
        f"- Разом без подвійного рахунку: {len(train_groups | test_groups)} patient groups.",
        f"- Перетин record IDs: `{_fmt(sorted(train_records & test_records))}`; "
        "це не виявляє семантичний витік.",
        "",
        "## AFDB",
        "",
        f"- У `RECORDS`: {len(afdb_catalog)} назв; реально мають `.dat`: {len(afdb_dat)}.",
        f"- Без `.dat`: `{_fmt(afdb_without_signal)}`.",
        f"- Поточний train: {len(afdb_train)} — `{_fmt(afdb_train)}`.",
        f"- Поточний test: {len(afdb_test)} — `{_fmt(afdb_test)}`.",
        "",
        "## Валідація фінального протоколу",
        "",
        "Протокол `06_patient_cv` не має одного фіксованого val. "
        "Він використовує 5-fold `StratifiedGroupKFold` на train. Для цього "
        f"аудиту `groups={'patient_group' if group_aware_folds else 'record_ids'}`. "
        "Точні списки `cv_train`/`cv_val` кожного фолду "
        "є у `records_by_split.csv`. Для legacy ext_v3 `record_ids` не кодували "
        "споріднені NSTDB/MIT та 201/202, тому така перевірка сама по собі не "
        "захищала від семантичного patient leakage. У split_v2 пов'язані записи "
        "заздалегідь розміщені на одному боці.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-npz", type=Path, default=DEFAULT_TRAIN_NPZ)
    parser.add_argument("--test-npz", type=Path, default=DEFAULT_TEST_NPZ)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--split-config", type=Path)
    parser.add_argument("--afdb-dir", type=Path, default=DEFAULT_AFDB_DIR)
    parser.add_argument("--nstdb-dir", type=Path, default=DEFAULT_NSTDB_DIR)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--group-aware-folds", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    train_y, train_ids = load_labels_and_records(args.train_npz)
    test_y, test_ids = load_labels_and_records(args.test_npz)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_records_csv(
        args.out_dir / "records_by_split.csv",
        train_y,
        train_ids,
        test_ids,
        folds=args.folds,
        seed=args.seed,
        group_aware_folds=args.group_aware_folds,
    )
    write_overlap_report(
        args.out_dir / "overlaps.md",
        train_ids,
        test_ids,
        train_npz=args.train_npz,
        test_npz=args.test_npz,
        afdb_dir=args.afdb_dir,
        nstdb_dir=args.nstdb_dir,
        group_aware_folds=args.group_aware_folds,
    )
    write_manifest(
        args.out_dir / "manifest.json",
        train_npz=args.train_npz,
        test_npz=args.test_npz,
        train_y=train_y,
        train_ids=train_ids,
        test_y=test_y,
        test_ids=test_ids,
        split_config=args.split_config,
        seed=args.seed,
        folds=args.folds,
        group_aware_folds=args.group_aware_folds,
    )
    print(f"Wrote {args.out_dir / 'records_by_split.csv'}")
    print(f"Wrote {args.out_dir / 'overlaps.md'}")
    print(f"Wrote {args.out_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
