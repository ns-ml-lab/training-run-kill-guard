"""Explore development data only and fill the hypothesis log.

Reads prepared runs, curves, and checkpoint features.
Locked test datasets are never used.
No model, feature, or threshold is tuned here.
Every rate is saved with count and denominator.
"""

import csv
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREPARED_DIR = PROJECT_ROOT / "2_data" / "prepared"
RUNS_PATH = PREPARED_DIR / "runs.csv"
CURVES_PATH = PREPARED_DIR / "curves.npz"
FEATURES_PATH = PREPARED_DIR / "checkpoint_features.csv"
TABLE_DIR = PROJECT_ROOT / "5_results" / "tables"
CHECKPOINTS = [5, 10, 15]
TOTAL_EPOCHS = 50
EXPECTED_DEV_DATASETS = 28
EXPECTED_RUNS_PER_DATASET = 2000

SIGNAL_FIELDS = [
    "val_accuracy_percent",
    "val_slope_recent",
    "val_slope_all",
    "peer_percentile",
    "gap_to_median_peer_percent",
    "train_val_gap_percent",
    "val_volatility",
    "seconds_per_epoch",
]


def quartiles(values):
    # Return min, q1, median, q3, max for a numeric array.
    import numpy as np

    clean = values[np.isfinite(values)]
    if clean.size == 0:
        return [float("nan")] * 5
    q = np.percentile(clean, [0, 25, 50, 75, 100])
    return [float(x) for x in q]


def decile_edges(values):
    # Return 11 decile edges, or None when the field is constant.
    import numpy as np

    clean = values[np.isfinite(values)]
    if clean.size == 0 or float(np.nanmax(clean)) == float(np.nanmin(clean)):
        return None
    return np.percentile(clean, list(range(0, 101, 10)))


def decile_index(value, edges):
    # Place one value into a decile bin from 0 to 9.
    import numpy as np

    if not np.isfinite(value):
        return -1
    index = int(np.searchsorted(edges, value, side="right") - 1)
    return min(max(index, 0), 9)


def write_csv(path, fieldnames, rows):
    # Save one table with a fixed header.
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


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


def main():
    start = time.time()
    try:
        import numpy as np
    except ImportError:
        print("STOP: numpy is not installed. Ask Leo before installing.")
        return

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    print("Step 1 of 7: load prepared data", flush=True)
    with RUNS_PATH.open(newline="", encoding="utf-8") as handle:
        runs = list(csv.DictReader(handle))
    curves = np.load(CURVES_PATH)
    val_acc_all = curves["val_accuracy_percent"]
    lr_all = curves["learning_rate"]
    if val_acc_all.shape != (len(runs), TOTAL_EPOCHS):
        raise ValueError("Curve shape does not match runs")

    with FEATURES_PATH.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        feature_fields = reader.fieldnames or []
        feature_rows = list(reader)
    expected_rows = EXPECTED_DEV_DATASETS * EXPECTED_RUNS_PER_DATASET * len(CHECKPOINTS)
    if len(feature_rows) != expected_rows:
        raise ValueError(f"Feature rows {len(feature_rows)} expected {expected_rows}")
    numeric_fields = []
    for field in feature_fields:
        if field in ("dataset",):
            continue
        is_numeric = True
        for row in feature_rows:
            if to_float(row[field]) is None:
                is_numeric = False
                break
        if is_numeric:
            numeric_fields.append(field)
    config_fields = [f for f in numeric_fields if f.startswith("config_")]
    print(f"Loaded runs {len(runs)} feature rows {len(feature_rows)}", flush=True)

    # Development run indices and exact good labels, same rule as features.
    print("Step 2 of 7: target table and label ties", flush=True)
    dev_by_dataset = {}
    for index, run in enumerate(runs):
        if run["split"] == "development":
            dev_by_dataset.setdefault(run["dataset"], []).append(index)
    if len(dev_by_dataset) != EXPECTED_DEV_DATASETS:
        raise ValueError(f"Development datasets {len(dev_by_dataset)} expected 28")

    good_by_run_index = {}
    target_rows = []
    total_tie_extra = 0
    for dataset, indices in sorted(dev_by_dataset.items()):
        finals = np.array([float(runs[i]["final_val_accuracy_percent"]) for i in indices])
        config_ids = np.array([int(runs[i]["config_id"]) for i in indices])
        order = np.lexsort((config_ids, -finals))
        good_local = np.zeros(len(indices), dtype=int)
        good_local[order[:200]] = 1
        for local, row_index in enumerate(indices):
            good_by_run_index[row_index] = int(good_local[local])
        cutoff = float(finals[order[199]])
        tie_count = int(np.sum(finals == cutoff))
        tie_inside = int(np.sum(good_local[finals == cutoff] == 1))
        tie_extra = tie_count - tie_inside
        total_tie_extra += tie_extra
        q = quartiles(finals)
        target_rows.append({
            "dataset": dataset, "runs": len(indices),
            "good_runs": int(good_local.sum()),
            "good_rate": fmt(float(good_local.mean())),
            "final_min": fmt(q[0]), "final_q1": fmt(q[1]),
            "final_median": fmt(q[2]), "final_q3": fmt(q[3]),
            "final_max": fmt(q[4]), "cutoff_accuracy": fmt(cutoff),
            "tie_count_at_cutoff": tie_count, "tie_extra_outside_top200": tie_extra,
        })
    write_csv(TABLE_DIR / "eda_target_by_dataset.csv", list(target_rows[0].keys()), target_rows)

    # Curve table by checkpoint and good label, from checkpoint features.
    print("Step 3 of 7: curve, starter, and schedule checks", flush=True)
    by_checkpoint_good = {}
    for row in feature_rows:
        key = (int(row["checkpoint_epoch"]), int(row["good_run"]))
        by_checkpoint_good.setdefault(key, []).append(row)
    curve_rows = []
    for checkpoint in CHECKPOINTS:
        for good in (0, 1):
            group = by_checkpoint_good[(checkpoint, good)]
            vals = np.array([float(r["val_accuracy_percent"]) for r in group])
            losses = np.array([float(r["train_loss"]) for r in group])
            vq = quartiles(vals)
            lq = quartiles(losses)
            curve_rows.append({
                "checkpoint_epoch": checkpoint, "good_run": good,
                "rows": len(group),
                "val_q1": fmt(vq[1]), "val_median": fmt(vq[2]), "val_q3": fmt(vq[3]),
                "train_loss_q1": fmt(lq[1]), "train_loss_median": fmt(lq[2]),
                "train_loss_q3": fmt(lq[3]),
            })
    write_csv(TABLE_DIR / "eda_curve_by_checkpoint.csv", list(curve_rows[0].keys()), curve_rows)

    # Slow and fast starters plus schedule shape, from full curves.
    starter_rows = []
    pooled_slow = pooled_fast = pooled_runs = 0
    shape_counts = {}
    since_best = {}
    for dataset, indices in sorted(dev_by_dataset.items()):
        epoch5 = val_acc_all[indices, 4].astype(float)
        median5 = float(np.median(epoch5))
        slow = fast = 0
        for local, row_index in enumerate(indices):
            good = good_by_run_index[row_index]
            if epoch5[local] <= median5 and good == 1:
                slow += 1
            if epoch5[local] > median5 and good == 0:
                fast += 1
            curve = val_acc_all[row_index, :].astype(float)
            for checkpoint in CHECKPOINTS:
                window = curve[:checkpoint]
                epochs_since = checkpoint - 1 - int(np.nanargmax(window))
                key = (checkpoint, good)
                since_best.setdefault(key, []).append(epochs_since)
            lr = lr_all[row_index, :].astype(float)
            if float(np.nanmax(lr) - np.nanmin(lr)) <= 1e-12:
                shape = "constant"
            elif lr[-1] < lr[0]:
                shape = "decreasing"
            elif lr[-1] > lr[0]:
                shape = "increasing"
            else:
                shape = "other"
            shape_counts[shape] = shape_counts.get(shape, 0) + 1
        pooled_slow += slow
        pooled_fast += fast
        pooled_runs += len(indices)
        starter_rows.append({
            "dataset": dataset, "runs": len(indices),
            "slow_starters_good": slow,
            "slow_starter_rate": fmt(slow / len(indices)),
            "fast_starters_not_good": fast,
            "fast_starter_rate": fmt(fast / len(indices)),
        })
    write_csv(TABLE_DIR / "eda_starters_by_dataset.csv", list(starter_rows[0].keys()), starter_rows)
    slow_rate = pooled_slow / pooled_runs
    fast_rate = pooled_fast / pooled_runs
    best_rows = []
    for checkpoint in CHECKPOINTS:
        for good in (0, 1):
            values = np.array(since_best.get((checkpoint, good), []), dtype=float)
            best_rows.append({
                "checkpoint_epoch": checkpoint, "good_run": good,
                "rows": int(values.size),
                "mean_epochs_since_best": fmt(float(np.mean(values))) if values.size else "",
                "share_at_best_now": fmt(float(np.mean(values == 0))) if values.size else "",
            })
    write_csv(TABLE_DIR / "eda_epochs_since_best.csv", list(best_rows[0].keys()), best_rows)
    shape_rows = [
        {"schedule_shape": shape, "runs": count,
         "share": fmt(count / pooled_runs)}
        for shape, count in sorted(shape_counts.items())
    ]
    write_csv(TABLE_DIR / "eda_schedule_shapes.csv", list(shape_rows[0].keys()), shape_rows)

    # Peer deciles and simple signal deciles, pooled per checkpoint.
    print("Step 4 of 7: peer and signal deciles", flush=True)
    peer_rows = []
    peer_spread_by_checkpoint = {}
    for checkpoint in CHECKPOINTS:
        group = [r for r in feature_rows if int(r["checkpoint_epoch"]) == checkpoint]
        edges = decile_edges(np.array([float(r["peer_percentile"]) for r in group]))
        bins = {}
        for row in group:
            b = decile_index(float(row["peer_percentile"]), edges)
            bins.setdefault(b, []).append(int(row["good_run"]))
        rates = []
        for b in range(10):
            labels = bins.get(b, [])
            rate = float(np.mean(labels)) if labels else float("nan")
            rates.append(rate)
            peer_rows.append({
                "checkpoint_epoch": checkpoint, "peer_decile": b + 1,
                "rows": len(labels), "good_runs": int(sum(labels)),
                "good_rate": fmt(rate),
            })
        peer_spread_by_checkpoint[checkpoint] = rates[-1] - rates[0]
    write_csv(TABLE_DIR / "eda_peer_deciles.csv", list(peer_rows[0].keys()), peer_rows)

    signal_rows = []
    signal_spread = {}
    for checkpoint in CHECKPOINTS:
        group = [r for r in feature_rows if int(r["checkpoint_epoch"]) == checkpoint]
        labels_all = np.array([int(r["good_run"]) for r in group])
        for field in SIGNAL_FIELDS + config_fields:
            values = np.array([to_float(r[field]) for r in group], dtype=float)
            edges = decile_edges(values)
            if edges is None:
                signal_rows.append({
                    "checkpoint_epoch": checkpoint, "field": field,
                    "decile": "all", "rows": len(group),
                    "good_runs": int(labels_all.sum()),
                    "good_rate": fmt(float(labels_all.mean())),
                    "note": "constant field, no deciles",
                })
                signal_spread[(checkpoint, field)] = 0.0
                continue
            bins = {}
            for value, label in zip(values, labels_all):
                b = decile_index(float(value), edges)
                if b >= 0:
                    bins.setdefault(b, []).append(int(label))
            rates = []
            for b in range(10):
                labels = bins.get(b, [])
                rate = float(np.mean(labels)) if labels else float("nan")
                rates.append(rate)
                signal_rows.append({
                    "checkpoint_epoch": checkpoint, "field": field,
                    "decile": b + 1, "rows": len(labels),
                    "good_runs": int(sum(labels)), "good_rate": fmt(rate),
                    "note": "",
                })
            signal_spread[(checkpoint, field)] = rates[-1] - rates[0]
    write_csv(TABLE_DIR / "eda_signal_deciles.csv", list(signal_rows[0].keys()), signal_rows)

    # Dataset shift signs at checkpoint 10, compared across datasets.
    print("Step 5 of 7: dataset shift signs", flush=True)
    group10 = [r for r in feature_rows if int(r["checkpoint_epoch"]) == 10]
    per_dataset = {}
    for row in group10:
        per_dataset.setdefault(row["dataset"], []).append(row)
    medians = {}
    for name, group in per_dataset.items():
        medians[name] = {
            "level": float(np.median([float(r["val_accuracy_percent"]) for r in group])),
            "slope": float(np.median([float(r["val_slope_recent"]) for r in group])),
            "runtime": float(np.median([float(r["seconds_per_epoch"]) for r in group])),
        }
    shift_rows = []
    unusual_dataset_count = 0
    level_values = np.array([m["level"] for m in medians.values()])
    slope_values = np.array([m["slope"] for m in medians.values()])
    runtime_values = np.array([m["runtime"] for m in medians.values()])
    bounds = {
        "level": quartiles(level_values)[1:4:2],
        "slope": quartiles(slope_values)[1:4:2],
        "runtime": quartiles(runtime_values)[1:4:2],
    }
    starter_by_dataset = {r["dataset"]: r for r in starter_rows}
    target_by_dataset = {r["dataset"]: r for r in target_rows}
    for name, m in sorted(medians.items()):
        signs = []
        if m["level"] < bounds["level"][0] or m["level"] > bounds["level"][1]:
            signs.append("level_outside_quartiles")
        if m["slope"] < bounds["slope"][0] or m["slope"] > bounds["slope"][1]:
            signs.append("slope_outside_quartiles")
        if m["runtime"] < bounds["runtime"][0] or m["runtime"] > bounds["runtime"][1]:
            signs.append("runtime_outside_quartiles")
        if signs:
            unusual_dataset_count += 1
        shift_rows.append({
            "dataset": name, "rows_checkpoint10": len(per_dataset[name]),
            "median_val_accuracy": fmt(m["level"]),
            "median_slope_recent": fmt(m["slope"]),
            "median_seconds_per_epoch": fmt(m["runtime"]),
            "final_spread_iqr": fmt(float(target_by_dataset[name]["final_q3"]) - float(target_by_dataset[name]["final_q1"])),
            "slow_starter_rate": starter_by_dataset[name]["slow_starter_rate"],
            "unusual_signs": ";".join(signs) if signs else "none",
        })
    write_csv(TABLE_DIR / "eda_dataset_shift.csv", list(shift_rows[0].keys()), shift_rows)

    # Quality counts on checkpoint features.
    print("Step 6 of 7: quality and leakage counts", flush=True)
    quality_rows = []
    seen_keys = {}
    duplicate_rows = 0
    for row in feature_rows:
        key = (row["dataset"], row["config_id"], row["checkpoint_epoch"])
        seen_keys[key] = seen_keys.get(key, 0) + 1
    duplicate_rows = sum(c - 1 for c in seen_keys.values() if c > 1)
    for field in numeric_fields:
        values = []
        missing = 0
        for row in feature_rows:
            value = to_float(row[field])
            if value is None:
                missing += 1
                continue
            if value != value or value in (float("inf"), float("-inf")):
                missing += 1
            else:
                values.append(value)
        arr = np.array(values) if values else np.array([float("nan")])
        quality_rows.append({
            "field": field, "rows": len(feature_rows),
            "missing_or_nonfinite": missing,
            "unique_values": int(len(np.unique(arr))) if values else 0,
            "min": fmt(float(np.nanmin(arr))), "max": fmt(float(np.nanmax(arr))),
            "constant": "yes" if values and float(np.nanmax(arr)) == float(np.nanmin(arr)) else "no",
        })
    peer_missing_count = 0
    for row in feature_rows:
        try:
            float(row["peer_percentile"])
        except (TypeError, ValueError):
            peer_missing_count += 1
    write_csv(TABLE_DIR / "eda_quality.csv", list(quality_rows[0].keys()), quality_rows)

    # Hypothesis log rows from measured findings only.
    print("Step 7 of 7: hypothesis log", flush=True)
    log_rows = []

    def add_log(finding, count, feature_idea, candidate, risk, decision):
        log_rows.append({
            "finding": finding, "evidence_count": count,
            "step6_feature_idea": feature_idea,
            "step7_candidate_or_rival": candidate,
            "risk": risk, "keep_or_drop": decision,
        })

    spread15 = signal_spread.get((15, "val_accuracy_percent"), 0.0)
    add_log(
        f"Checkpoint accuracy separates good runs, decile spread at epoch 15 is {spread15:.3f}",
        expected_rows // len(CHECKPOINTS), "val_accuracy_percent level",
        "all candidates", "level alone can mislead on shifted datasets",
        "keep" if spread15 > 0.05 else "drop",
    )
    peer_spread15 = peer_spread_by_checkpoint.get(15, 0.0)
    add_log(
        f"Peer rank separates good runs, decile spread at epoch 15 is {peer_spread15:.3f}",
        expected_rows // len(CHECKPOINTS), "peer_percentile and peer gaps",
        "all candidates and median peer rival", "peer context may be missing in real use",
        "keep" if peer_spread15 > 0.05 else "drop",
    )
    slope_spread15 = signal_spread.get((15, "val_slope_recent"), 0.0)
    add_log(
        f"Recent slope signal spread at epoch 15 is {slope_spread15:.3f}",
        expected_rows // len(CHECKPOINTS), "val_slope_recent and val_slope_all",
        "all candidates", "slope is noisy for slow starters",
        "keep" if abs(slope_spread15) > 0.05 else "drop",
    )
    add_log(
        f"Slow starters are {slow_rate:.3f} of development runs and still finish good",
        pooled_runs, "best so far and epochs since best style curve facts",
        "patience rival", "killing slow starters raises false kill risk", "keep",
    )
    add_log(
        f"Fast starters are {fast_rate:.3f} of development runs and do not finish good",
        pooled_runs, "curve level with slope, not level alone",
        "fixed epoch rival", "early strength can fade", "keep",
    )
    add_log(
        f"Label ties at the exact cutoff add {total_tie_extra} runs outside the exact top 200 across datasets",
        EXPECTED_DEV_DATASETS, "none, label rule only",
        "none", "tie handling changes the good rate if done loosely",
        "keep" if total_tie_extra > 0 else "drop",
    )
    add_log(
        f"{unusual_dataset_count} of 28 datasets show at least one unusual shift sign at checkpoint 10",
        EXPECTED_DEV_DATASETS, "unusual dataset signs as Check routing facts",
        "guard form with Check route", "pooled score can fail on a shifted dataset", "keep",
    )
    add_log(
        f"Peer missing count in prepared data is {peer_missing_count}",
        expected_rows, "peer missing flag and Check route",
        "safer peer missing variant", "real use may lack peer context even when this data does not", "keep",
    )
    for field in SIGNAL_FIELDS:
        spread = signal_spread.get((15, field), 0.0)
        if field in ("val_accuracy_percent", "peer_percentile", "val_slope_recent"):
            continue
        if abs(spread) <= 0.05:
            add_log(
                f"Weak or reversed signal for {field} at epoch 15, spread {spread:.3f}",
                expected_rows // len(CHECKPOINTS), field,
                "none unless Step 8 ablation supports it",
                "weak facts add noise", "drop",
            )
    add_log(
        f"Duplicate checkpoint rows counted {duplicate_rows}",
        expected_rows, "none, quality only", "none",
        "duplicates would double count evidence", "keep",
    )
    add_log(
        f"Learning rate schedule shapes counted {shape_counts}",
        pooled_runs, "learning rate schedule state",
        "all candidates", "schedule change can look like a curve change", "keep",
    )
    write_csv(TABLE_DIR / "hypothesis_log.csv", list(log_rows[0].keys()), log_rows)

    print("EDA summary")
    print("Development datasets: 28")
    print("Feature rows:", len(feature_rows))
    print("Slow starter rate:", round(slow_rate, 4))
    print("Fast starter rate:", round(fast_rate, 4))
    print("Tie extra runs:", total_tie_extra)
    print("Unusual datasets:", unusual_dataset_count)
    print("Peer missing rows:", peer_missing_count)
    print("Hypothesis log rows:", len(log_rows))
    print("Tables:", TABLE_DIR)
    print("Seconds:", round(time.time() - start, 2))


if __name__ == "__main__":
    main()
