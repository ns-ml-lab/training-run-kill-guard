"""Calibrate pilot probabilities and choose decision thresholds.

Calibration and thresholds use inner out of fold predictions only.
Outer test rows receive calibrated probability and Continue, Check,
or Kill advice. Locked datasets are absent.
"""

import csv
import math
import time
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS_PATH = PROJECT_ROOT / "2_data" / "prepared" / "pilot_predictions.csv"
OUTPUT_PATH = PROJECT_ROOT / "2_data" / "prepared" / "pilot_decisions.csv"
THRESHOLDS_PATH = PROJECT_ROOT / "5_results" / "tables" / "pilot_thresholds.csv"

KILL_GRID = [0.0005, 0.001, 0.002, 0.003, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20]
CHECK_WIDTH_GRID = [0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30]


def logit(probability):
    probability = min(0.999999, max(0.000001, probability))
    return math.log(probability / (1.0 - probability))


def sigmoid(value):
    return 1.0 / (1.0 + math.exp(-value))


def fit_platt(rows):
    # One feature logistic calibration on raw probability logit.
    from sklearn.linear_model import LogisticRegression

    x = [[logit(float(row["prob_good_raw"]))] for row in rows]
    y = [int(row["good_run"]) for row in rows]
    model = LogisticRegression(max_iter=1000)
    model.fit(x, y)
    return float(model.coef_[0][0]), float(model.intercept_[0])


def calibrate(row, slope, intercept):
    return sigmoid(slope * logit(float(row["prob_good_raw"])) + intercept)


def group_runs(rows):
    runs = {}
    for row in rows:
        key = (row["dataset"], row["config_id"])
        runs.setdefault(key, []).append(row)
    for values in runs.values():
        values.sort(key=lambda row: int(row["checkpoint_epoch"]))
    return runs


def replay_metrics(rows, kill_threshold, check_upper, runs=None):
    # Sequential replay. Kill stops. Check and Continue move onward.
    if runs is None:
        runs = group_runs(rows)
    saved_epochs = 0
    good_total = 0
    good_killed = 0
    check_runs = 0
    best_lost_values = []
    by_dataset = defaultdict(list)
    for (dataset, _), values in runs.items():
        good = int(values[0]["good_run"])
        good_total += good
        killed_at = None
        saw_check = False
        for row in values:
            probability = float(row["prob_good_calibrated"])
            checkpoint = int(row["checkpoint_epoch"])
            if probability <= kill_threshold:
                killed_at = checkpoint
                break
            if probability <= check_upper:
                saw_check = True
        if killed_at is not None:
            saved_epochs += 50 - killed_at
            good_killed += good
        if saw_check:
            check_runs += 1
        by_dataset[dataset].append(
            (float(values[0]["final_val_accuracy_percent"]), killed_at is None)
        )
    for values in by_dataset.values():
        best_all = max(value for value, _ in values)
        kept = [value for value, is_kept in values if is_kept]
        best_kept = max(kept) if kept else 0.0
        best_lost_values.append(best_all - best_kept)
    total_runs = len(runs)
    return {
        "saved_epoch_share": saved_epochs / (total_runs * 50),
        "false_kill_rate": good_killed / good_total if good_total else 0.0,
        "check_run_share": check_runs / total_runs,
        "best_lost_percent_points": (
            sum(best_lost_values) / len(best_lost_values)
            if best_lost_values else 0.0
        ),
    }


def choose_thresholds(inner_rows):
    # Choose on inner predictions only. Pass limits come from B2.
    options = []
    runs = group_runs(inner_rows)
    for kill_threshold in KILL_GRID:
        for width in CHECK_WIDTH_GRID:
            check_upper = min(0.95, kill_threshold + width)
            metrics = replay_metrics(inner_rows, kill_threshold, check_upper, runs)
            valid = (
                metrics["false_kill_rate"] <= 0.05
                and metrics["check_run_share"] <= 0.30
                and metrics["best_lost_percent_points"] <= 0.5
            )
            options.append((valid, kill_threshold, check_upper, metrics))
    valid_options = [option for option in options if option[0]]
    if valid_options:
        _, kill_threshold, check_upper, metrics = max(
            valid_options,
            key=lambda option: (
                option[3]["saved_epoch_share"],
                -option[3]["false_kill_rate"],
                -option[3]["check_run_share"],
            ),
        )
        return kill_threshold, check_upper, metrics, True
    _, kill_threshold, check_upper, metrics = min(
        options,
        key=lambda option: (
            option[3]["false_kill_rate"],
            option[3]["best_lost_percent_points"],
            -option[3]["saved_epoch_share"],
        ),
    )
    return kill_threshold, check_upper, metrics, False


def main():
    start = time.time()
    try:
        import sklearn  # noqa: F401
    except ImportError as error:
        print(f"STOP: missing package {error.name}. Ask Leo before installing.")
        return
    with PREDICTIONS_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 2688000:
        raise ValueError(f"Prediction rows {len(rows)} expected 2688000")

    decisions = []
    threshold_rows = []
    indexed = defaultdict(list)
    for row in rows:
        indexed[(row["candidate"], int(row["outer_fold"]), row["kind"])].append(row)
    candidates = sorted({row["candidate"] for row in rows})
    for candidate in candidates:
        for outer_fold in range(4):
            inner = indexed[(candidate, outer_fold, "inner_oof")]
            outer = indexed[(candidate, outer_fold, "outer_test")]
            slope, intercept = fit_platt(inner)
            for row in inner + outer:
                row["prob_good_calibrated"] = calibrate(row, slope, intercept)
            kill_threshold, check_upper, inner_metrics, valid = choose_thresholds(inner)
            threshold_rows.append({
                "candidate": candidate,
                "outer_fold": outer_fold,
                "kill_threshold": kill_threshold,
                "check_upper": check_upper,
                "inner_valid": valid,
                "inner_saved_epoch_share": inner_metrics["saved_epoch_share"],
                "inner_false_kill_rate": inner_metrics["false_kill_rate"],
                "inner_check_run_share": inner_metrics["check_run_share"],
                "inner_best_lost_percent_points": inner_metrics[
                    "best_lost_percent_points"
                ],
            })
            for row in outer:
                probability = float(row["prob_good_calibrated"])
                if probability <= kill_threshold:
                    advice = "Kill"
                elif probability <= check_upper:
                    advice = "Check"
                else:
                    advice = "Continue"
                decisions.append({
                    **row,
                    "prob_good_calibrated": probability,
                    "kill_threshold": kill_threshold,
                    "check_upper": check_upper,
                    "advice": advice,
                })
            print(f"Done {candidate} outer fold {outer_fold}")

    THRESHOLDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(decisions[0].keys()))
        writer.writeheader()
        writer.writerows(decisions)
    with THRESHOLDS_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(threshold_rows[0].keys()))
        writer.writeheader()
        writer.writerows(threshold_rows)
    print("Calibration summary")
    print("Decision rows:", len(decisions))
    for row in threshold_rows:
        print(row)
    print("Output:", OUTPUT_PATH)
    print("Thresholds:", THRESHOLDS_PATH)
    print("Seconds:", round(time.time() - start, 2))


if __name__ == "__main__":
    main()
