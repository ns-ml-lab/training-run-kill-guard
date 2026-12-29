"""Prepare compact LCBench curves and locked dataset split.

Reads zip directly. Uses epochs 1 to 50.
Epoch 0 is initialization. Epoch 51 mostly repeats epoch 50.
No test metrics are saved. Raw data stays out of Git.
"""

import csv
import hashlib
import importlib.util
import time
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ZIP_PATH = PROJECT_ROOT / "2_data" / "original" / "data_2k_lw.zip"
MANIFEST_PATH = PROJECT_ROOT / "2_data" / "split_manifest.csv"
PREPARED_DIR = PROJECT_ROOT / "2_data" / "prepared"
RUNS_PATH = PREPARED_DIR / "runs.csv"
CURVES_PATH = PREPARED_DIR / "curves.npz"

SEED = 42
EXPECTED_DATASETS = 35
EXPECTED_RUNS_PER_DATASET = 2000
LOCKED_COUNT = 7
FOLD_COUNT = 4

DATASETS = [
    "APSFailure", "Amazon_employee_access", "Australian", "Fashion-MNIST",
    "KDDCup09_appetency", "MiniBooNE", "adult", "airlines", "albert",
    "bank-marketing", "blood-transfusion-service-center", "car", "christine",
    "cnae-9", "connect-4", "covertype", "credit-g", "dionis", "fabert",
    "helena", "higgs", "jannis", "jasmine",
    "jungle_chess_2pcs_raw_endgame_complete", "kc1", "kr-vs-kp",
    "mfeat-factors", "nomao", "numerai28.6", "phoneme", "segment",
    "shuttle", "sylvine", "vehicle", "volkert",
]

CURVE_TAGS = {
    "val_accuracy_percent": "Train/val_accuracy",
    "train_accuracy_percent": "Train/train_accuracy",
    "train_loss": "Train/loss",
    "val_cross_entropy": "Train/val_cross_entropy",
    "learning_rate": "Train/lr",
    "time_seconds": "time",
}


def load_reader_class():
    # Reuse tested invalid number reader from data check script.
    path = Path(__file__).resolve().parent / "00_check_data.py"
    spec = importlib.util.spec_from_file_location("check_data", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.InvalidNumberReader


def make_split():
    # Deterministic hash order. First 7 locked. Rest round robin folds.
    ranked = sorted(
        DATASETS,
        key=lambda name: hashlib.sha256(f"{SEED}:{name}".encode()).hexdigest(),
    )
    split = {}
    for rank, name in enumerate(ranked):
        digest = hashlib.sha256(f"{SEED}:{name}".encode()).hexdigest()
        if rank < LOCKED_COUNT:
            split[name] = ("locked_test", "")
        else:
            fold = (rank - LOCKED_COUNT) % FOLD_COUNT
            split[name] = ("development", str(fold))
        split[name] = split[name] + (digest,)
    return split


def write_manifest(split):
    # Manifest first, before any modeling data is prepared.
    with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "split", "fold", "hash_seed_42"])
        for name in DATASETS:
            part, fold, digest = split[name]
            writer.writerow([name, part, fold, digest])


def clean_curve(values, tag):
    # Keep epochs 1 to 50. Missing or invalid values become NaN.
    if not isinstance(values, list) or len(values) != 52:
        raise ValueError(f"{tag} length is not 52")
    cleaned = []
    for value in values[1:51]:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            cleaned.append(float("nan"))
        else:
            cleaned.append(float(value))
    return cleaned


def main():
    start = time.time()
    try:
        import ijson
        import numpy as np
    except ImportError as error:
        print(f"STOP: missing package {error.name}. Ask Leo before installing.")
        return

    if len(DATASETS) != EXPECTED_DATASETS or len(set(DATASETS)) != EXPECTED_DATASETS:
        raise ValueError("Dataset list must contain 35 unique names")
    if not ZIP_PATH.exists():
        raise FileNotFoundError(ZIP_PATH)

    split = make_split()
    write_manifest(split)
    PREPARED_DIR.mkdir(parents=True, exist_ok=True)

    total_runs = EXPECTED_DATASETS * EXPECTED_RUNS_PER_DATASET
    curves = {
        name: np.full((total_runs, 50), np.nan, dtype=np.float32)
        for name in CURVE_TAGS
    }
    dataset_index = np.full(total_runs, -1, dtype=np.int16)
    config_ids = np.full(total_runs, -1, dtype=np.int32)
    run_rows = []
    seen_datasets = []
    row = 0
    reader_class = load_reader_class()

    with zipfile.ZipFile(ZIP_PATH) as archive:
        members = [name for name in archive.namelist() if name.endswith(".json")]
        if len(members) != 1:
            raise ValueError(f"Expected one JSON member, found {members}")
        with archive.open(members[0]) as raw:
            reader = reader_class(raw)
            for dataset_name, dataset_runs in ijson.kvitems(
                reader, "", use_float=True
            ):
                if dataset_name not in split:
                    raise ValueError(f"Unexpected dataset {dataset_name}")
                if len(dataset_runs) != EXPECTED_RUNS_PER_DATASET:
                    raise ValueError(
                        f"{dataset_name} runs {len(dataset_runs)} expected 2000"
                    )
                seen_datasets.append(dataset_name)
                part, fold, _ = split[dataset_name]
                for config_id_text, run in dataset_runs.items():
                    log = run["log"]
                    epochs = log["epoch"]
                    if epochs != list(range(52)) and epochs != [
                        float(i) for i in range(52)
                    ]:
                        raise ValueError(f"{dataset_name} epoch list changed")
                    for output_name, tag in CURVE_TAGS.items():
                        curves[output_name][row] = clean_curve(log[tag], tag)
                    dataset_index[row] = DATASETS.index(dataset_name)
                    config_ids[row] = int(config_id_text)
                    final_accuracy = float(curves["val_accuracy_percent"][row, -1])
                    final_time = float(curves["time_seconds"][row, -1])
                    if not np.isfinite(final_accuracy):
                        raise ValueError(f"{dataset_name} final accuracy missing")
                    config = run["config"]
                    run_rows.append(
                        {
                            "dataset": dataset_name,
                            "config_id": int(config_id_text),
                            "split": part,
                            "fold": fold,
                            "final_val_accuracy_percent": final_accuracy,
                            "final_time_seconds": final_time,
                            **{f"config_{key}": value for key, value in config.items()},
                        }
                    )
                    row += 1
                print(f"Prepared {dataset_name} runs {len(dataset_runs)} split {part} fold {fold}")

    if sorted(seen_datasets) != sorted(DATASETS):
        raise ValueError("Seen datasets do not match expected dataset list")
    if row != total_runs:
        raise ValueError(f"Rows {row} expected {total_runs}")

    fieldnames = list(run_rows[0].keys())
    with RUNS_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(run_rows)

    np.savez_compressed(
        CURVES_PATH,
        dataset_index=dataset_index,
        config_id=config_ids,
        **curves,
    )

    print("\nPrepare summary")
    print("Datasets:", len(seen_datasets))
    print("Runs:", row)
    print("Locked datasets:", sum(v[0] == "locked_test" for v in split.values()))
    print("Development datasets:", sum(v[0] == "development" for v in split.values()))
    for fold in range(FOLD_COUNT):
        count = sum(v[1] == str(fold) for v in split.values())
        print(f"Fold {fold} datasets:", count)
    for name, values in curves.items():
        print(name, values.shape, "missing", int(np.isnan(values).sum()))
    print("Infinity or NaN tokens replaced with null:", reader.replacements)
    print("Manifest:", MANIFEST_PATH)
    print("Runs file:", RUNS_PATH)
    print("Curves file:", CURVES_PATH)
    print("Seconds:", round(time.time() - start, 2))


if __name__ == "__main__":
    main()
