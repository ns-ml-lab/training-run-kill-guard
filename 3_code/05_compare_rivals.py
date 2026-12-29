# Compare guard advice with simple rivals on unseen development datasets.
# Rival settings are chosen on inner datasets only, then scored once outside.
import csv
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNS_PATH = PROJECT_ROOT / "2_data" / "prepared" / "runs.csv"
CURVES_PATH = PROJECT_ROOT / "2_data" / "prepared" / "curves.npz"
DECISIONS_PATH = PROJECT_ROOT / "2_data" / "prepared" / "pilot_decisions.csv"
OUTPUT_PATH = PROJECT_ROOT / "5_results" / "tables" / "pilot_compare.csv"
CHECKPOINTS = [5, 10, 15]
PEER_CACHE = {}
BEST_EPOCH_CACHE = {}
TOTAL_EPOCHS = 50


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def metrics(run_rows, kill_epoch, check_runs=None):
    # Saved epochs and runtime are counted against finishing every run.
    total_runs = len(run_rows)
    good_total = sum(int(row["good_run"]) for row in run_rows)
    saved_epochs = 0
    saved_runtime = 0.0
    total_runtime = 0.0
    false_kills = 0
    killed = 0
    by_dataset = defaultdict(list)
    for index, row in enumerate(run_rows):
        final_time = float(row["final_time_seconds"])
        total_runtime += final_time
        epoch = kill_epoch[index]
        kept_final = float(row["final_val_accuracy_percent"])
        if epoch is not None:
            killed += 1
            saved_epochs += TOTAL_EPOCHS - epoch
            saved_runtime += max(0.0, final_time - float(row["elapsed_at_kill"]))
            false_kills += int(row["good_run"])
            kept_final = None
        by_dataset[row["dataset"]].append((float(row["final_val_accuracy_percent"]), kept_final))
    best_lost = []
    worst_false = 0.0
    for dataset, values in by_dataset.items():
        best_all = max(value[0] for value in values)
        kept = [value[1] for value in values if value[1] is not None]
        best_lost.append(best_all - (max(kept) if kept else 0.0))
    return {
        "runs": total_runs,
        "saved_epoch_share": saved_epochs / (total_runs * TOTAL_EPOCHS),
        "saved_runtime_share": saved_runtime / total_runtime if total_runtime else 0.0,
        "false_kill_rate": false_kills / good_total if good_total else 0.0,
        "check_run_share": len(check_runs or set()) / total_runs,
        "best_lost_percent_points": float(np.mean(best_lost)),
        "killed_share": killed / total_runs,
    }


def add_elapsed(run_rows, curves, row_index, kill_epoch):
    for index, row in enumerate(run_rows):
        epoch = kill_epoch[index]
        row["elapsed_at_kill"] = float(curves["time_seconds"][row_index[index], epoch - 1]) if epoch else 0.0


def patience_kills(run_rows, curves, row_index, patience):
    kills = [None] * len(run_rows)
    for index in range(len(run_rows)):
        curve = curves["val_accuracy_percent"][row_index[index]]
        for epoch in CHECKPOINTS:
            cache_key = (row_index[index], epoch)
            if cache_key not in BEST_EPOCH_CACHE:
                BEST_EPOCH_CACHE[cache_key] = int(np.argmax(curve[:epoch])) + 1
            best_epoch = BEST_EPOCH_CACHE[cache_key]
            if epoch - best_epoch >= patience:
                kills[index] = epoch
                break
    return kills


def peer_percentiles(run_rows, curves, row_index, epoch):
    groups = defaultdict(list)
    for index, row in enumerate(run_rows):
        groups[row["dataset"]].append(index)
    result = {}
    for dataset, indexes in groups.items():
        cache_key = (dataset, epoch)
        if cache_key in PEER_CACHE:
            cached = PEER_CACHE[cache_key]
            for index in indexes:
                result[index] = cached[row_index[index]]
            continue
        values = np.array([curves["val_accuracy_percent"][row_index[i], epoch - 1] for i in indexes])
        order = np.argsort(values, kind="stable")
        ranks = np.empty(len(indexes), dtype=float)
        ranks[order] = np.arange(len(indexes)) / max(1, len(indexes) - 1)
        cached = {}
        for index, rank in zip(indexes, ranks):
            result[index] = float(rank)
            cached[row_index[index]] = float(rank)
        PEER_CACHE[cache_key] = cached
    return result


def median_kills(run_rows, curves, row_index, cutoff):
    kills = [None] * len(run_rows)
    alive = set(range(len(run_rows)))
    for epoch in CHECKPOINTS:
        percentile = peer_percentiles(run_rows, curves, row_index, epoch)
        for index in list(alive):
            if percentile[index] < cutoff:
                kills[index] = epoch
                alive.remove(index)
    return kills


def successive_kills(run_rows, curves, row_index, keep_fraction):
    kills = [None] * len(run_rows)
    alive = set(range(len(run_rows)))
    for epoch in CHECKPOINTS:
        groups = defaultdict(list)
        for index in alive:
            groups[run_rows[index]["dataset"]].append(index)
        for indexes in groups.values():
            ranked = sorted(indexes, key=lambda i: curves["val_accuracy_percent"][row_index[i], epoch - 1])
            kill_count = int(math.floor(len(ranked) * (1.0 - keep_fraction)))
            for index in ranked[:kill_count]:
                kills[index] = epoch
                alive.remove(index)
    return kills


def fixed_kills(run_rows, curves, row_index, epoch, bottom_share):
    percentile = peer_percentiles(run_rows, curves, row_index, epoch)
    return [epoch if percentile[index] < bottom_share else None for index in range(len(run_rows))]


RIVALS = {
    "patience": ([2, 3, 5, 8, 12], patience_kills),
    "median_peer": ([0.2, 0.3, 0.4, 0.5], median_kills),
    "successive_halving": ([0.5, 0.7], successive_kills),
    "fixed_epoch": ([(5, 0.5), (10, 0.3), (10, 0.5), (10, 0.7), (15, 0.5)],
                    lambda rows, curves, idx, setting: fixed_kills(rows, curves, idx, setting[0], setting[1])),
}


def score_rows(run_rows, curves, row_index, kills, check_runs=None):
    copied = [dict(row) for row in run_rows]
    add_elapsed(copied, curves, row_index, kills)
    return metrics(copied, kills, check_runs)


def main():
    started = time.time()
    runs = read_csv(RUNS_PATH)
    decisions = read_csv(DECISIONS_PATH)
    loaded = np.load(CURVES_PATH)
    curves = {name: loaded[name] for name in loaded.files}
    if len(runs) != 70000 or len(decisions) != 672000:
        raise SystemExit(f"Unexpected rows runs={len(runs)} decisions={len(decisions)}")

    # Good label is exact top 200 final scores in each dataset.
    by_dataset = defaultdict(list)
    for index, row in enumerate(runs):
        by_dataset[row["dataset"]].append(index)
    for indexes in by_dataset.values():
        ranked = sorted(indexes, key=lambda i: (-float(runs[i]["final_val_accuracy_percent"]), int(runs[i]["config_id"])))
        good = set(ranked[:200])
        for index in indexes:
            runs[index]["good_run"] = 1 if index in good else 0
            runs[index]["row_index"] = index

    development = [row for row in runs if row["split"] == "development"]
    development_by_key = {(row["dataset"], int(row["config_id"])): row for row in development}
    results = []

    # Guard: pool the four outer folds. Each development run appears once.
    for candidate in sorted({row["candidate"] for row in decisions}):
        print(f"Scoring guard {candidate}", flush=True)
        rows = [row for row in decisions if row["candidate"] == candidate]
        grouped = defaultdict(list)
        for row in rows:
            grouped[(row["dataset"], int(row["config_id"]))].append(row)
        run_rows, kills, check_runs = [], [], set()
        calibration_rows = []
        for key, checkpoints in grouped.items():
            checkpoints.sort(key=lambda row: int(row["checkpoint_epoch"]))
            first = checkpoints[0]
            run = development_by_key[key]
            run_rows.append(dict(run))
            kill = None
            for row in checkpoints:
                calibration_rows.append((float(row["prob_good_calibrated"]), int(row["good_run"])))
                if row["advice"] == "Check" and kill is None:
                    check_runs.add(len(run_rows) - 1)
                if row["advice"] == "Kill" and kill is None:
                    kill = int(row["checkpoint_epoch"])
                    run_rows[-1]["elapsed_at_kill"] = float(row["elapsed_seconds"])
            kills.append(kill)
            if kill is None:
                run_rows[-1]["elapsed_at_kill"] = 0.0
        result = metrics(run_rows, kills, check_runs)
        bins = [0, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 1.01]
        weighted_error, total = 0.0, 0
        for low, high in zip(bins, bins[1:]):
            part = [(p, y) for p, y in calibration_rows if low <= p < high]
            if part:
                weighted_error += len(part) * abs(np.mean([p for p, y in part]) - np.mean([y for p, y in part]))
                total += len(part)
        result.update({"method": candidate, "kind": "guard", "setting": "inner_threshold",
                       "calibration_error": weighted_error / total})
        results.append(result)

    # Rivals: choose setting inside each outer training part only.
    for name, (settings, function) in RIVALS.items():
        print(f"Scoring rival {name}", flush=True)
        pooled_rows, pooled_kills = [], []
        chosen = []
        for outer_fold in range(4):
            print(f"Rival {name} fold {outer_fold}", flush=True)
            inner = [row for row in development if int(row["fold"]) != outer_fold]
            outer = [row for row in development if int(row["fold"]) == outer_fold]
            inner_index = [row["row_index"] for row in inner]
            outer_index = [row["row_index"] for row in outer]
            options = []
            for setting in settings:
                kills = function(inner, curves, inner_index, setting)
                score = score_rows(inner, curves, inner_index, kills)
                valid = score["false_kill_rate"] <= 0.05 and score["best_lost_percent_points"] <= 0.5
                options.append((valid, score["saved_epoch_share"], -score["false_kill_rate"], setting))
            options.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
            setting = options[0][3]
            chosen.append(str(setting))
            kills = function(outer, curves, outer_index, setting)
            copied = [dict(row) for row in outer]
            add_elapsed(copied, curves, outer_index, kills)
            pooled_rows.extend(copied)
            pooled_kills.extend(kills)
        result = metrics(pooled_rows, pooled_kills)
        result.update({"method": name, "kind": "rival", "setting": ";".join(chosen),
                       "calibration_error": ""})
        results.append(result)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fields = ["method", "kind", "setting", "runs", "saved_epoch_share", "saved_runtime_share",
              "false_kill_rate", "check_run_share", "best_lost_percent_points", "killed_share",
              "calibration_error"]
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row[field] for field in fields} for row in results)

    print("Pilot compare summary")
    for row in sorted(results, key=lambda item: item["saved_epoch_share"], reverse=True):
        print(row)
    print(f"Output: {OUTPUT_PATH}")
    print(f"Seconds: {time.time() - started:.2f}")


if __name__ == "__main__":
    main()
