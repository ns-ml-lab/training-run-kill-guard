"""Build the Step 6 model feature table from checkpoint features.

Development datasets only. Locked test stays untouched.
Only facts known by the checkpoint enter as model features.
Unusual dataset signs are routing facts, never model features.
Final accuracy is saved for scoring only, never as a feature.
"""

import csv
import math
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREPARED_DIR = PROJECT_ROOT / "2_data" / "prepared"
RUNS_PATH = PREPARED_DIR / "runs.csv"
CURVES_PATH = PREPARED_DIR / "curves.npz"
FEATURES_PATH = PREPARED_DIR / "checkpoint_features.csv"
OUT_PATH = PREPARED_DIR / "model_features.csv"
TABLE_DIR = PROJECT_ROOT / "5_results" / "tables"
SCHEMA_PATH = TABLE_DIR / "feature_schema.csv"
CHECKPOINTS = [5, 10, 15]
TOTAL_EPOCHS = 50
EXPECTED_ROWS = 168000

CURVE_FIELDS = [
    "val_accuracy_percent", "best_val_accuracy_percent",
    "train_accuracy_percent", "train_val_gap_percent",
    "val_cross_entropy", "train_loss", "learning_rate",
    "val_slope_all", "val_slope_recent",
    "val_improvement_from_epoch_1", "val_volatility",
    "train_loss_slope_recent",
]
PEER_FIELDS = ["peer_percentile", "gap_to_best_peer_percent",
               "gap_to_median_peer_percent"]
RUNTIME_FIELDS = ["elapsed_seconds", "seconds_per_epoch"]


def to_float(value):
    # Parse one table value. Boolean text counts as 1 or 0.
    # Return None when the value is not numeric.
    if isinstance(value, str):
        if value == "True":
            return 1.0
        if value == "False":
            return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def fmt(value):
    # Short stable formatting for saved tables.
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6f}"
    return value


def write_csv(path, fieldnames, rows):
    # Save one table with a fixed header.
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def median(values):
    # Median of a non empty numeric list.
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def quartiles(values):
    # Return q1, median, q3 for a numeric list.
    ordered = sorted(values)

    def pct(p):
        pos = p * (len(ordered) - 1)
        low = int(math.floor(pos))
        high = int(math.ceil(pos))
        if low == high:
            return ordered[low]
        return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)

    return pct(0.25), pct(0.5), pct(0.75)


def main():
    start = time.time()
    try:
        import numpy as np
    except ImportError:
        print("STOP: numpy is not installed. Ask Leo before installing.")
        return

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    print("Step 1 of 6: load prepared data", flush=True)
    with RUNS_PATH.open(newline="", encoding="utf-8") as handle:
        runs = list(csv.DictReader(handle))
    curves = np.load(CURVES_PATH)
    val_acc_all = curves["val_accuracy_percent"]
    lr_all = curves["learning_rate"]
    run_index = {}
    for index, run in enumerate(runs):
        run_index[(run["dataset"], int(run["config_id"]))] = index

    with FEATURES_PATH.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        feature_fields = reader.fieldnames or []
        rows = list(reader)
    if len(rows) != EXPECTED_ROWS:
        raise ValueError(f"Feature rows {len(rows)} expected {EXPECTED_ROWS}")
    config_fields = [f for f in feature_fields
                     if f.startswith("config_") and f != "config_id"]
    print(f"Loaded rows {len(rows)} config fields {len(config_fields)}", flush=True)

    # Config field kinds: numeric when every value parses, else category.
    print("Step 2 of 6: config kinds and log transforms", flush=True)
    numeric_config = []
    category_config = []
    wide_config = []
    for field in config_fields:
        values = []
        is_numeric = True
        for row in rows:
            value = to_float(row[field])
            if value is None:
                is_numeric = False
                break
            values.append(value)
        if not is_numeric:
            category_config.append(field)
            continue
        numeric_config.append(field)
        low = min(values)
        high = max(values)
        if low > 0 and high / low > 100:
            wide_config.append(field)
    print(f"Numeric config {len(numeric_config)} category config {len(category_config)} wide log {len(wide_config)}", flush=True)

    # Peer counts per dataset and checkpoint.
    peer_counts = {}
    for row in rows:
        key = (row["dataset"], int(row["checkpoint_epoch"]))
        peer_counts[key] = peer_counts.get(key, 0) + 1

    # Stricter unusual signs at checkpoint 10.
    # A sign needs distance beyond 1.5 interquartile ranges from the
    # pooled median of dataset medians. Flag needs at least 2 signs.
    print("Step 3 of 6: unusual dataset signs", flush=True)
    group10 = {}
    for row in rows:
        if int(row["checkpoint_epoch"]) == 10:
            group10.setdefault(row["dataset"], []).append(row)
    medians = {}
    for name, group in group10.items():
        medians[name] = {
            "level": median([float(r["val_accuracy_percent"]) for r in group]),
            "slope": median([float(r["val_slope_recent"]) for r in group]),
            "runtime": median([float(r["seconds_per_epoch"]) for r in group]),
        }
    stats = {}
    for kind in ("level", "slope", "runtime"):
        vals = [m[kind] for m in medians.values()]
        q1, med, q3 = quartiles(vals)
        stats[kind] = (med, max(q3 - q1, 1e-12))
    sign_count = {}
    for name, m in medians.items():
        count = 0
        for kind in ("level", "slope", "runtime"):
            med, iqr = stats[kind]
            if abs(m[kind] - med) / iqr > 1.5:
                count += 1
        sign_count[name] = count
    flagged = [n for n, c in sign_count.items() if c >= 2]
    print(f"Unusual flagged datasets {len(flagged)} of {len(medians)}", flush=True)

    # Build output rows.
    print("Step 4 of 6: build model feature rows", flush=True)
    out_rows = []
    for row in rows:
        checkpoint = int(row["checkpoint_epoch"])
        index = run_index[(row["dataset"], int(row["config_id"]))]
        curve = val_acc_all[index, :checkpoint].astype(float)
        epochs_since_best = checkpoint - 1 - int(np.nanargmax(curve))
        lr_now = float(lr_all[index, checkpoint - 1])
        lr_first = float(lr_all[index, 0])
        lr_ratio = lr_now / lr_first if lr_first != 0 else 1.0
        peer_missing = 0
        try:
            float(row["peer_percentile"])
        except (TypeError, ValueError):
            peer_missing = 1
        out = {
            "dataset": row["dataset"],
            "config_id": str(int(float(row["config_id"]))),
            "fold": row["fold"],
            "checkpoint_epoch": checkpoint,
            "checkpoint_fraction": row["checkpoint_fraction"],
            "good_run": row["good_run"],
            "final_val_accuracy_percent": row["final_val_accuracy_percent"],
            "epochs_since_best": epochs_since_best,
            "best_minus_now_percent": fmt(
                float(row["best_val_accuracy_percent"]) - float(row["val_accuracy_percent"])),
            "lr_ratio_to_start": fmt(lr_ratio),
            "peer_count": peer_counts[(row["dataset"], checkpoint)],
            "peer_missing_flag": peer_missing,
            "unusual_sign_count": sign_count[row["dataset"]],
            "unusual_flag": 1 if sign_count[row["dataset"]] >= 2 else 0,
        }
        for field in CURVE_FIELDS + PEER_FIELDS + RUNTIME_FIELDS:
            out[field] = row[field]
        out["log_elapsed_seconds"] = fmt(math.log1p(float(row["elapsed_seconds"])))
        for field in numeric_config:
            value = to_float(row[field])
            out[field] = fmt(value)
            if field in wide_config:
                out[field + "_log"] = fmt(math.log(value))
        for field in category_config:
            out[field + "_cat"] = row[field]
        out_rows.append(out)

    print("Step 5 of 6: save model features", flush=True)
    fieldnames = list(out_rows[0].keys())
    write_csv(OUT_PATH, fieldnames, out_rows)

    # Feature schema with family, role, and EDA trace.
    print("Step 6 of 6: save feature schema", flush=True)
    schema = []

    def add(name, family, role, trace):
        schema.append({"column": name, "family": family, "role": role,
                       "eda_trace": trace})

    for name in ("dataset", "config_id", "fold"):
        add(name, "key", "key", "identity and fold only, never a model feature")
    add("good_run", "label", "label", "exact top 200 rule, EDA tie count 1060")
    add("final_val_accuracy_percent", "label", "scoring_only",
        "final score, banned as a feature")
    add("checkpoint_epoch", "checkpoint", "model_feature",
        "checkpoints 5, 10, 15 of 50")
    add("checkpoint_fraction", "checkpoint", "model_feature",
        "pooled form, per checkpoint models are the rival form")
    for name in CURVE_FIELDS:
        add(name, "curve", "model_feature",
            "curve decile spreads measured in EDA")
    add("epochs_since_best", "curve", "model_feature",
        "EDA epochs since best table, good runs sit closer to best")
    add("best_minus_now_percent", "curve", "model_feature",
        "drop from best so far, from EDA curve table")
    add("lr_ratio_to_start", "curve", "model_feature",
        "schedule shape constant in EDA, ratio keeps schedule state")
    for name in PEER_FIELDS:
        add(name, "peer", "model_feature",
            "peer decile spread 0.666 at epoch 15, strongest EDA signal")
    add("peer_count", "peer", "model_feature", "peer group size at checkpoint")
    add("peer_missing_flag", "peer", "model_feature",
        "peer missing 0 in prepared data, flag routes to Check in the app")
    for name in RUNTIME_FIELDS:
        add(name, "runtime", "model_feature", "runtime deciles measured in EDA")
    add("log_elapsed_seconds", "runtime", "model_feature",
        "log shape for wide runtime range")
    for name in numeric_config:
        add(name, "config", "model_feature", "config known at run start")
        if name in wide_config:
            add(name + "_log", "config", "model_feature",
                "log transform, positive wide range field")
    for name in category_config:
        add(name + "_cat", "config", "model_feature",
            "category text, encoding fit inside training folds only")
    add("unusual_sign_count", "unusual", "routing_only",
        "stricter distance sign, EDA quartile sign flagged 24 of 28, too broad")
    add("unusual_flag", "unusual", "routing_only",
        "at least 2 strict signs, routes to Check, never a Kill feature")
    write_csv(SCHEMA_PATH, list(schema[0].keys()), schema)

    print("Feature build summary")
    print("Rows:", len(out_rows))
    print("Columns:", len(fieldnames))
    print("Numeric config:", len(numeric_config))
    print("Category config:", len(category_config))
    print("Wide log config:", len(wide_config))
    print("Unusual flagged datasets:", len(flagged))
    print("Output:", OUT_PATH)
    print("Schema:", SCHEMA_PATH)
    print("Seconds:", round(time.time() - start, 2))


if __name__ == "__main__":
    main()
