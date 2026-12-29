"""Step 10 final test for the Training Run Kill Guard.

One run only on the 7 locked datasets, with the frozen winner.
Modes:
  dry   Plumbing check on development rows with the frozen
        bundle. The bundle was refit on all development data, so
        this is an in-sample sanity check, not a reproduction of
        the out of fold Step 9 numbers. Locked data is not scored.
  final Write the freeze manifest first, then score the frozen
        winner, the fixed epoch rival, and the no kill baseline
        on the same locked rows. Refuses to run if final results
        already exist.

Preset pass mark, set before test access:
  PASS  saved at or above 0.20, false kill at or below 0.05,
        best lost at or below 0.5 points.
  FAIL  false kill above 0.05 or best lost above 0.5 points.
  PARK  otherwise. The claim follows the verdict, nothing else.

Rival: fixed epoch discard at epoch 10, bottom half by peer
percentile. It was the most chosen pilot rival setting and the
best valid rival in the pilot. Baseline: kill nothing.
Locked features are rebuilt here with the Step 2 and Step 6
logic. Config kinds and the unusual reference come frozen
from development data only.
"""

import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREPARED_DIR = PROJECT_ROOT / "2_data" / "prepared"
RUNS_PATH = PREPARED_DIR / "runs.csv"
CURVES_PATH = PREPARED_DIR / "curves.npz"
FEATURES_PATH = PREPARED_DIR / "model_features.csv"
SCHEMA_PATH = PROJECT_ROOT / "5_results" / "tables" / "feature_schema.csv"
TABLE_DIR = PROJECT_ROOT / "5_results" / "tables"
MODEL_DIR = PROJECT_ROOT / "4_model"
BUNDLE_PATH = MODEL_DIR / "winner_bundle.joblib"
WINNER_THRESHOLDS_PATH = TABLE_DIR / "winner_thresholds.csv"
MAIN_SUMMARY_PATH = TABLE_DIR / "main_summary.csv"
TRAIN_SCRIPT_PATH = PROJECT_ROOT / "3_code" / "11_train_main.py"
MANIFEST_PATH = TABLE_DIR / "freeze_manifest.csv"
FINAL_SUMMARY_PATH = TABLE_DIR / "final_summary.csv"
FINAL_BY_DATASET_PATH = TABLE_DIR / "final_by_dataset.csv"
FINAL_PREDICTIONS_PATH = PREPARED_DIR / "final_predictions.csv"

CHECKPOINTS = [5, 10, 15]
TOTAL_EPOCHS = 50
LOCKED_DATASETS = ["Fashion-MNIST", "adult", "covertype", "fabert",
                   "kc1", "numerai28.6", "shuttle"]
PASS_SAVED_MIN = 0.20
PASS_FALSE_KILL_MAX = 0.05
PASS_BEST_LOST_MAX = 0.5
RIVAL_EPOCH = 10
RIVAL_BOTTOM_SHARE = 0.5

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


def sha256_of(path):
    # File hash for the freeze manifest.
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def slope(values):
    # Simple change per epoch across the window.
    if len(values) < 2:
        return 0.0
    return float((values[-1] - values[0]) / (len(values) - 1))


def replay(probs, good, final_acc, seconds_per_epoch, unusual, peer_missing,
           thresholds):
    # Sequential Continue, Check, Kill replay. Same rules as Step 8.
    import numpy as np

    runs = probs.shape[0]
    alive = np.ones(runs, dtype=bool)
    killed = np.zeros(runs, dtype=bool)
    checked = np.zeros(runs, dtype=bool)
    saved_epochs = np.zeros(runs, dtype=float)
    saved_runtime = np.zeros(runs, dtype=float)
    for j, checkpoint in enumerate(CHECKPOINTS):
        kill_t, check_t = thresholds[checkpoint]
        p = probs[:, j]
        blocked = (unusual == 1) | (peer_missing == 1)
        kill_now = alive & (p <= kill_t) & ~blocked
        check_now = alive & ~kill_now & ((p <= check_t) | (blocked & (p <= kill_t)))
        saved_epochs[kill_now] = TOTAL_EPOCHS - checkpoint
        saved_runtime[kill_now] = seconds_per_epoch[kill_now, j] * (TOTAL_EPOCHS - checkpoint)
        killed |= kill_now
        checked |= check_now
        alive &= ~kill_now
    total_good = float(np.sum(good))
    false_kill = float(np.sum(killed & (good == 1))) / total_good if total_good else 0.0
    check_share = float(np.sum(checked & ~killed)) / runs if runs else 0.0
    best_all = float(np.max(final_acc)) if runs else 0.0
    kept = final_acc[~killed]
    best_kept = float(np.max(kept)) if kept.size else 0.0
    return {
        "runs": runs,
        "saved_epochs_share": float(np.sum(saved_epochs)) / (runs * TOTAL_EPOCHS),
        "saved_runtime_share": float(np.sum(saved_runtime)),
        "false_kill_rate": false_kill,
        "check_share": check_share,
        "best_lost": best_all - best_kept,
        "killed": killed,
        "checked": checked,
    }


def ece_score(probs, labels, bins=10):
    # Expected calibration error with equal width bins.
    import numpy as np

    total = len(labels)
    score = 0.0
    for b in range(bins):
        low = b / bins
        high = (b + 1) / bins
        mask = (probs >= low) & (probs < high if b < bins - 1 else probs <= high)
        count = int(np.sum(mask))
        if count:
            score += (count / total) * abs(float(np.mean(probs[mask]))
                                          - float(np.mean(labels[mask])))
    return score


def build_checkpoint_rows(runs, curves, wanted_split):
    # Step 2 logic, for one split only. Returns checkpoint row dicts.
    import numpy as np

    val_acc = curves["val_accuracy_percent"]
    train_acc = curves["train_accuracy_percent"]
    train_loss = curves["train_loss"]
    val_ce = curves["val_cross_entropy"]
    learning_rate = curves["learning_rate"]
    time_seconds = curves["time_seconds"]

    by_dataset = {}
    for index, run in enumerate(runs):
        by_dataset.setdefault(run["dataset"], []).append(index)

    output_rows = []
    for dataset, indices in by_dataset.items():
        if runs[indices[0]]["split"] != wanted_split:
            continue
        if len(indices) != 2000:
            raise ValueError(f"{dataset} runs {len(indices)} expected 2000")
        final_accuracy = np.array(
            [float(runs[i]["final_val_accuracy_percent"]) for i in indices])
        config_ids = np.array([int(runs[i]["config_id"]) for i in indices])
        order = np.lexsort((config_ids, -final_accuracy))
        good_label = np.zeros(len(indices), dtype=int)
        good_label[order[:200]] = 1

        for checkpoint in CHECKPOINTS:
            epoch_index = checkpoint - 1
            peer_val = val_acc[indices, epoch_index].astype(float)
            peer_best = float(np.nanmax(peer_val))
            peer_median = float(np.nanmedian(peer_val))
            order_r = np.argsort(peer_val)
            ranks = np.empty(len(indices), dtype=float)
            ranks[order_r] = np.arange(len(indices), dtype=float)
            peer_percentile = ranks / max(len(indices) - 1, 1)

            for local_index, row_index in enumerate(indices):
                run = runs[row_index]
                val_window = val_acc[row_index, :checkpoint].astype(float)
                loss_window = train_loss[row_index, :checkpoint].astype(float)
                recent_val = val_window[-3:]
                recent_loss = loss_window[-3:]
                current_val = float(val_window[-1])
                current_train = float(train_acc[row_index, epoch_index])
                elapsed = float(time_seconds[row_index, epoch_index])
                config = {key: value for key, value in run.items()
                          if key.startswith("config_")}
                output_rows.append({
                    "dataset": dataset,
                    "config_id": run["config_id"],
                    "fold": run["fold"],
                    "checkpoint_epoch": checkpoint,
                    "checkpoint_fraction": checkpoint / TOTAL_EPOCHS,
                    "good_run": int(good_label[local_index]),
                    "final_val_accuracy_percent": float(final_accuracy[local_index]),
                    "val_accuracy_percent": current_val,
                    "best_val_accuracy_percent": float(np.nanmax(val_window)),
                    "train_accuracy_percent": current_train,
                    "train_val_gap_percent": current_train - current_val,
                    "val_cross_entropy": float(val_ce[row_index, epoch_index]),
                    "train_loss": float(train_loss[row_index, epoch_index]),
                    "learning_rate": float(learning_rate[row_index, epoch_index]),
                    "elapsed_seconds": elapsed,
                    "seconds_per_epoch": elapsed / checkpoint,
                    "val_slope_all": slope(val_window),
                    "val_slope_recent": slope(recent_val),
                    "val_improvement_from_epoch_1": float(val_window[-1] - val_window[0]),
                    "val_volatility": float(np.nanstd(np.diff(val_window)))
                    if checkpoint > 1 else 0.0,
                    "train_loss_slope_recent": slope(recent_loss),
                    "peer_percentile": float(peer_percentile[local_index]),
                    "gap_to_best_peer_percent": peer_best - current_val,
                    "gap_to_median_peer_percent": current_val - peer_median,
                    **config,
                })
    return output_rows


def frozen_config_kinds():
    # Config field kinds frozen from the development feature schema.
    with SCHEMA_PATH.open(newline="", encoding="utf-8") as handle:
        schema = list(csv.DictReader(handle))
    numeric_config = []
    wide_config = []
    category_config = []
    for row in schema:
        if row["family"] != "config" or row["role"] != "model_feature":
            continue
        column = row["column"]
        if column.endswith("_cat"):
            category_config.append(column[:-4])
        elif column.endswith("_log"):
            wide_config.append(column[:-4])
        else:
            numeric_config.append(column)
    return numeric_config, wide_config, category_config


def development_unusual_stats():
    # Unusual reference from development rows only: pooled median
    # and interquartile range of dataset medians at checkpoint 10.
    with FEATURES_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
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
    return stats


def build_model_rows(checkpoint_rows, runs, curves, numeric_config,
                     wide_config, category_config, unusual_stats):
    # Step 6 logic with frozen config kinds and frozen unusual
    # reference. Returns model row dicts in checkpoint row order.
    import numpy as np

    val_acc_all = curves["val_accuracy_percent"]
    lr_all = curves["learning_rate"]
    run_index = {}
    for index, run in enumerate(runs):
        run_index[(run["dataset"], int(run["config_id"]))] = index

    peer_counts = {}
    for row in checkpoint_rows:
        key = (row["dataset"], int(row["checkpoint_epoch"]))
        peer_counts[key] = peer_counts.get(key, 0) + 1

    group10 = {}
    for row in checkpoint_rows:
        if int(row["checkpoint_epoch"]) == 10:
            group10.setdefault(row["dataset"], []).append(row)
    sign_count = {}
    for name, group in group10.items():
        med = {
            "level": median([float(r["val_accuracy_percent"]) for r in group]),
            "slope": median([float(r["val_slope_recent"]) for r in group]),
            "runtime": median([float(r["seconds_per_epoch"]) for r in group]),
        }
        count = 0
        for kind in ("level", "slope", "runtime"):
            ref, iqr = unusual_stats[kind]
            if abs(med[kind] - ref) / iqr > 1.5:
                count += 1
        sign_count[name] = count

    def to_float(value):
        if isinstance(value, str):
            if value == "True":
                return 1.0
            if value == "False":
                return 0.0
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    out_rows = []
    for row in checkpoint_rows:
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
                out[field + "_log"] = fmt(math.log(value)) if value and value > 0 else ""
        for field in category_config:
            out[field + "_cat"] = row[field]
        out_rows.append(out)
    return out_rows


def run_matrix(row_subset):
    # Build per run checkpoint matrices for replay.
    import numpy as np

    by_run = {}
    for r in row_subset:
        by_run.setdefault((r["dataset"], int(r["config_id"])), {})[int(r["checkpoint_epoch"])] = r
    keys = sorted(by_run.keys())
    spe = np.zeros((len(keys), len(CHECKPOINTS)))
    good = np.zeros(len(keys), dtype=int)
    final_acc = np.zeros(len(keys), dtype=float)
    unusual = np.zeros(len(keys), dtype=int)
    peer_missing = np.zeros(len(keys), dtype=int)
    for i, key in enumerate(keys):
        good[i] = int(by_run[key][CHECKPOINTS[0]]["good_run"])
        final_acc[i] = float(by_run[key][CHECKPOINTS[0]]["final_val_accuracy_percent"])
        unusual[i] = int(by_run[key][CHECKPOINTS[0]]["unusual_flag"])
        for j, cp in enumerate(CHECKPOINTS):
            spe[i, j] = float(by_run[key][cp]["seconds_per_epoch"])
            peer_missing[i] = max(peer_missing[i], int(by_run[key][cp]["peer_missing_flag"]))
    return keys, good, final_acc, spe, unusual, peer_missing


def score_bundle(bundle, model_rows):
    # Frozen model plus frozen Platt calibration. Returns a
    # probability matrix aligned with run_matrix keys, and the
    # flat checkpoint probabilities in model row order.
    import numpy as np

    num_cols = bundle["num_cols"]
    cat_cols = bundle["cat_cols"]
    X_num = np.array([[float(r[c]) if r[c] not in ("", None) else np.nan
                       for c in num_cols] for r in model_rows], dtype=float)
    X_cat = np.array([[r[c] for c in cat_cols] for r in model_rows], dtype=object)
    X_all = np.hstack([X_num.astype(object), X_cat]) if cat_cols else X_num
    raw = bundle["model"].predict_proba(X_all)[:, 1]
    clipped = np.clip(raw, 1e-6, 1 - 1e-6)
    logit = bundle["platt_coef"] * clipped + bundle["platt_intercept"]
    cal = 1.0 / (1.0 + np.exp(-logit))
    prob_by_key = {}
    for r, p in zip(model_rows, cal):
        prob_by_key.setdefault((r["dataset"], int(r["config_id"])), {})[int(r["checkpoint_epoch"])] = float(p)
    return prob_by_key, cal


def load_bundle():
    import joblib

    bundle = joblib.load(BUNDLE_PATH)
    thresholds = {int(cp): tuple(vals) for cp, vals in bundle["thresholds"].items()}
    return bundle, thresholds


def dry_run(bundle, thresholds):
    # Plumbing check only. The frozen bundle was refit on all
    # development data, so scoring development rows is in-sample.
    # The bundle thresholds were chosen on the bundle's own
    # development scores (script 16), so the dry run checks
    # serving sanity, not headline reproduction: kills must
    # happen, false kill must sit inside the official limit,
    # Check inside its cap, and best lost inside its cap. The
    # out of fold Step 8 summary is printed for reference only.
    # The locked test is the honest judge of the shipped bundle.
    import numpy as np

    print("Phase 1 of 2: load development features", flush=True)
    with FEATURES_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 168000:
        raise ValueError(f"Development rows {len(rows)} expected 168000")
    print("Phase 2 of 2: score with frozen bundle and replay", flush=True)
    prob_by_key, flat = score_bundle(bundle, rows)
    if float(np.min(flat)) < 0.0 or float(np.max(flat)) > 1.0:
        print("DRY RUN: FAIL, probabilities outside 0 to 1")
        return False
    keys, good, final_acc, spe, unusual, peer_missing = run_matrix(rows)
    probs = np.zeros((len(keys), len(CHECKPOINTS)))
    for i, key in enumerate(keys):
        for j, cp in enumerate(CHECKPOINTS):
            probs[i, j] = prob_by_key[key][cp]
    result = replay(probs, good, final_acc, spe, unusual, peer_missing, thresholds)
    with MAIN_SUMMARY_PATH.open(newline="", encoding="utf-8") as handle:
        summary = {r["candidate"]: r for r in csv.DictReader(handle)}
    winner_row = summary[bundle["winner"]]
    outer_saved = float(winner_row["mean_saved_epochs_share"])
    outer_fk = float(winner_row["pooled_false_kill_rate"])
    print(f"In-sample replay: saved {result['saved_epochs_share']:.4f} "
          f"false kill {result['false_kill_rate']:.4f} "
          f"check {result['check_share']:.4f} best lost {result['best_lost']:.2f}")
    print(f"Out of fold Step 8: saved {outer_saved:.4f} false kill {outer_fk:.4f}")
    ok = (result["saved_epochs_share"] > 0.0
          and result["false_kill_rate"] <= PASS_FALSE_KILL_MAX
          and result["check_share"] <= 0.30
          and result["best_lost"] <= PASS_BEST_LOST_MAX)
    print("DRY RUN PLUMBING:", "OK" if ok else "FAIL, STOP, DO NOT RUN FINAL")
    return ok


def final_run(bundle, thresholds):
    # The one locked test run. Freeze first, score second.
    import numpy as np
    from sklearn.metrics import brier_score_loss, log_loss

    if FINAL_SUMMARY_PATH.exists():
        print("STOP: final results already exist. The locked test runs once.")
        return

    print("Phase 1 of 5: freeze manifest before test access", flush=True)
    manifest_rows = [
        {"item": "winner", "value": bundle["winner"], "sha256": ""},
        {"item": "winner_bundle.joblib", "value": str(BUNDLE_PATH),
         "sha256": sha256_of(BUNDLE_PATH)},
        {"item": "winner_thresholds.csv", "value": str(WINNER_THRESHOLDS_PATH),
         "sha256": sha256_of(WINNER_THRESHOLDS_PATH)},
        {"item": "11_train_main.py", "value": str(TRAIN_SCRIPT_PATH),
         "sha256": sha256_of(TRAIN_SCRIPT_PATH)},
        {"item": "13_final_test.py", "value": str(Path(__file__).resolve()),
         "sha256": sha256_of(Path(__file__).resolve())},
        {"item": "thresholds", "value": json.dumps(
            {str(cp): list(thresholds[cp]) for cp in CHECKPOINTS}), "sha256": ""},
        {"item": "pass_mark", "value": (
            f"saved>={PASS_SAVED_MIN} false_kill<={PASS_FALSE_KILL_MAX} "
            f"best_lost<={PASS_BEST_LOST_MAX}"), "sha256": ""},
        {"item": "locked_datasets", "value": ";".join(LOCKED_DATASETS),
         "sha256": ""},
        {"item": "frozen_at", "value": time.strftime("%Y-%m-%d %H:%M:%S"),
         "sha256": ""},
    ]
    if MANIFEST_PATH.exists():
        print(f"Manifest already exists, keeping the first freeze: {MANIFEST_PATH}",
              flush=True)
    else:
        write_csv(MANIFEST_PATH, ["item", "value", "sha256"], manifest_rows)
        print(f"Manifest saved: {MANIFEST_PATH}", flush=True)

    print("Phase 2 of 5: build locked features", flush=True)
    with RUNS_PATH.open(newline="", encoding="utf-8") as handle:
        runs = list(csv.DictReader(handle))
    if len(runs) != 70000:
        raise ValueError(f"Runs {len(runs)} expected 70000")
    curves = np.load(CURVES_PATH)
    locked_names = sorted({r["dataset"] for r in runs if r["split"] == "locked_test"})
    if locked_names != LOCKED_DATASETS:
        raise ValueError(f"Locked datasets {locked_names} do not match the split plan")
    checkpoint_rows = build_checkpoint_rows(runs, curves, "locked_test")
    if len(checkpoint_rows) != 42000:
        raise ValueError(f"Locked checkpoint rows {len(checkpoint_rows)} expected 42000")
    numeric_config, wide_config, category_config = frozen_config_kinds()
    unusual_stats = development_unusual_stats()
    model_rows = build_model_rows(checkpoint_rows, runs, curves, numeric_config,
                                  wide_config, category_config, unusual_stats)
    print(f"Locked rows {len(model_rows)} numeric config {len(numeric_config)} "
          f"category config {len(category_config)}", flush=True)

    print("Phase 3 of 5: score frozen winner on locked rows", flush=True)
    prob_by_key, flat_probs = score_bundle(bundle, model_rows)
    keys, good, final_acc, spe, unusual, peer_missing = run_matrix(model_rows)
    probs = np.zeros((len(keys), len(CHECKPOINTS)))
    for i, key in enumerate(keys):
        for j, cp in enumerate(CHECKPOINTS):
            probs[i, j] = prob_by_key[key][cp]
    total_time = {}
    for run in runs:
        total_time[(run["dataset"], int(run["config_id"]))] = float(run["final_time_seconds"])
    total_runtime = sum(total_time[key] for key in keys)
    result = replay(probs, good, final_acc, spe, unusual, peer_missing, thresholds)
    saved_runtime_share = result["saved_runtime_share"] / total_runtime if total_runtime else 0.0

    labels = np.array([int(r["good_run"]) for r in model_rows])
    ll = float(log_loss(labels, flat_probs, labels=[0, 1]))
    brier = float(brier_score_loss(labels, flat_probs))
    ece = float(ece_score(flat_probs, labels))

    print("Phase 4 of 5: score rival and baseline on the same rows", flush=True)
    by_key_rows = {}
    for r in checkpoint_rows:
        by_key_rows.setdefault((r["dataset"], int(r["config_id"])), {})[int(r["checkpoint_epoch"])] = r
    rival_killed = np.zeros(len(keys), dtype=bool)
    rival_saved_epochs = 0.0
    rival_saved_runtime = 0.0
    for i, key in enumerate(keys):
        row10 = by_key_rows[key][RIVAL_EPOCH]
        if float(row10["peer_percentile"]) < RIVAL_BOTTOM_SHARE:
            rival_killed[i] = True
            rival_saved_epochs += TOTAL_EPOCHS - RIVAL_EPOCH
            rival_saved_runtime += max(0.0, total_time[key] - float(row10["elapsed_seconds"]))
    rival = {
        "saved_epochs_share": rival_saved_epochs / (len(keys) * TOTAL_EPOCHS),
        "saved_runtime_share": rival_saved_runtime / total_runtime if total_runtime else 0.0,
        "false_kill_rate": float(np.sum(rival_killed & (good == 1))) / float(np.sum(good)),
        "check_share": 0.0,
        "best_lost": float(np.max(final_acc)) - float(np.max(final_acc[~rival_killed])),
        "killed": rival_killed,
    }

    print("Phase 5 of 5: save final tables and verdict", flush=True)
    dataset_of = np.array([key[0] for key in keys])
    by_dataset_rows = []
    for name in LOCKED_DATASETS:
        mask = dataset_of == name
        sub = replay(probs[mask], good[mask], final_acc[mask], spe[mask],
                     unusual[mask], peer_missing[mask], thresholds)
        by_dataset_rows.append({
            "dataset": name, "runs": int(np.sum(mask)),
            "saved_epochs_share": fmt(sub["saved_epochs_share"]),
            "false_kill_rate": fmt(sub["false_kill_rate"]),
            "check_share": fmt(sub["check_share"]),
            "best_lost": fmt(sub["best_lost"]),
            "unusual_flag": int(unusual[mask][0]),
        })
    by_dataset_rows.sort(key=lambda r: -float(r["false_kill_rate"]))
    write_csv(FINAL_BY_DATASET_PATH,
              ["dataset", "runs", "saved_epochs_share", "false_kill_rate",
               "check_share", "best_lost", "unusual_flag"], by_dataset_rows)
    worst_fk = max(float(r["false_kill_rate"]) for r in by_dataset_rows)

    if result["false_kill_rate"] > PASS_FALSE_KILL_MAX or result["best_lost"] > PASS_BEST_LOST_MAX:
        verdict = "FAIL"
    elif result["saved_epochs_share"] >= PASS_SAVED_MIN:
        verdict = "PASS"
    else:
        verdict = "PARK"
    summary_rows = [
        {"method": f"winner_{bundle['winner']}", "saved_epochs_share": fmt(result["saved_epochs_share"]),
         "saved_runtime_share": fmt(saved_runtime_share),
         "false_kill_rate": fmt(result["false_kill_rate"]),
         "worst_dataset_false_kill": fmt(worst_fk),
         "check_share": fmt(result["check_share"]), "best_lost": fmt(result["best_lost"]),
         "log_loss": fmt(ll), "brier": fmt(brier), "ece": fmt(ece), "verdict": verdict},
        {"method": "rival_fixed_epoch_10_bottom_half", "saved_epochs_share": fmt(rival["saved_epochs_share"]),
         "saved_runtime_share": fmt(rival["saved_runtime_share"]),
         "false_kill_rate": fmt(rival["false_kill_rate"]),
         "worst_dataset_false_kill": "",
         "check_share": fmt(0.0), "best_lost": fmt(rival["best_lost"]),
         "log_loss": "", "brier": "", "ece": "", "verdict": ""},
        {"method": "baseline_no_kill", "saved_epochs_share": fmt(0.0),
         "saved_runtime_share": fmt(0.0), "false_kill_rate": fmt(0.0),
         "worst_dataset_false_kill": fmt(0.0),
         "check_share": fmt(0.0), "best_lost": fmt(0.0),
         "log_loss": "", "brier": "", "ece": "", "verdict": ""},
    ]
    write_csv(FINAL_SUMMARY_PATH,
              ["method", "saved_epochs_share", "saved_runtime_share",
               "false_kill_rate", "worst_dataset_false_kill", "check_share",
               "best_lost", "log_loss", "brier", "ece", "verdict"], summary_rows)
    pred_rows = []
    for r, p in zip(model_rows, flat_probs):
        pred_rows.append({
            "dataset": r["dataset"], "config_id": r["config_id"],
            "checkpoint_epoch": r["checkpoint_epoch"], "good_run": r["good_run"],
            "prob_good": fmt(float(p)),
            "final_val_accuracy_percent": r["final_val_accuracy_percent"],
        })
    write_csv(FINAL_PREDICTIONS_PATH,
              ["dataset", "config_id", "checkpoint_epoch", "good_run",
               "prob_good", "final_val_accuracy_percent"], pred_rows)

    print("Final test summary")
    print(f"Winner {bundle['winner']}: saved {result['saved_epochs_share']:.4f} "
          f"runtime saved {saved_runtime_share:.4f} "
          f"false kill {result['false_kill_rate']:.4f} "
          f"worst dataset {worst_fk:.4f} check {result['check_share']:.4f} "
          f"best lost {result['best_lost']:.2f}")
    print(f"  log loss {ll:.4f} brier {brier:.4f} ece {ece:.4f}")
    print(f"Rival fixed epoch: saved {rival['saved_epochs_share']:.4f} "
          f"false kill {rival['false_kill_rate']:.4f} best lost {rival['best_lost']:.2f}")
    print(f"Verdict: {verdict}")


def main():
    start = time.time()
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode not in ("dry", "final"):
        print("Usage: python 13_final_test.py dry   (development check)")
        print("       python 13_final_test.py final (one locked test run)")
        return
    try:
        import joblib  # noqa: F401
        import numpy as np  # noqa: F401
        import sklearn  # noqa: F401
    except ImportError:
        print("STOP: scikit-learn is not installed. Ask Leo before installing.")
        return
    bundle, thresholds = load_bundle()
    print(f"Frozen winner: {bundle['winner']}", flush=True)
    if mode == "dry":
        dry_run(bundle, thresholds)
    else:
        final_run(bundle, thresholds)
    print("Seconds:", round(time.time() - start, 2))


if __name__ == "__main__":
    main()
