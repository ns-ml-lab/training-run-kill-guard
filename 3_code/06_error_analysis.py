# Check pooled pilot result dataset by dataset.
# Average can hide one weak dataset.
# Locked datasets are absent from pilot decisions.
import csv
import time
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DECISIONS_PATH = PROJECT_ROOT / "2_data" / "prepared" / "pilot_decisions.csv"
OUTPUT_PATH = PROJECT_ROOT / "5_results" / "tables" / "pilot_per_dataset.csv"
CHECKPOINTS = [5, 10, 15]
TOTAL_EPOCHS = 50


def replay(rows):
    # rows are checkpoint rows for one candidate and one dataset.
    runs = {}
    for row in rows:
        config_id = int(row["config_id"])
        runs.setdefault(config_id, []).append(row)
    saved_epochs = 0
    good_total = 0
    good_killed = 0
    check_runs = 0
    killed_runs = 0
    best_all = -1.0
    best_kept = -1.0
    for config_rows in runs.values():
        config_rows.sort(key=lambda r: int(r["checkpoint_epoch"]))
        first = config_rows[0]
        good = int(first["good_run"])
        final_score = float(first["final_val_accuracy_percent"])
        good_total += good
        best_all = max(best_all, final_score)
        killed_at = None
        saw_check = False
        for row in config_rows:
            epoch = int(row["checkpoint_epoch"])
            advice = row["advice"]
            if advice == "Check":
                saw_check = True
            if advice == "Kill":
                killed_at = epoch
                break
        if saw_check:
            check_runs += 1
        if killed_at is None:
            best_kept = max(best_kept, final_score)
        else:
            killed_runs += 1
            saved_epochs += TOTAL_EPOCHS - killed_at
            good_killed += good
    total_runs = len(runs)
    return {
        "runs": total_runs,
        "saved_epoch_share": saved_epochs / (total_runs * TOTAL_EPOCHS),
        "false_kill_rate": good_killed / good_total if good_total else 0.0,
        "check_run_share": check_runs / total_runs,
        "best_lost_percent_points": best_all - max(best_kept, 0.0),
        "killed_share": killed_runs / total_runs,
    }


def main():
    start = time.time()
    print("Per dataset pilot check", flush=True)
    print("Simple meaning: average can hide one weak dataset.", flush=True)
    groups = defaultdict(list)
    with DECISIONS_PATH.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            groups[(row["candidate"], row["dataset"])].append(row)
    print(f"Groups: {len(groups)}", flush=True)
    results = []
    for (candidate, dataset), rows in sorted(groups.items()):
        result = replay(rows)
        result.update({"candidate": candidate, "dataset": dataset})
        results.append(result)
        print(f"Done {candidate} {dataset}", flush=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fields = ["candidate", "dataset", "runs", "saved_epoch_share", "false_kill_rate", "check_run_share", "best_lost_percent_points", "killed_share"]
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in results:
            writer.writerow({field: result[field] for field in fields})
    print("Worst dataset per candidate", flush=True)
    candidates = sorted({row["candidate"] for row in results})
    for candidate in candidates:
        rows = [row for row in results if row["candidate"] == candidate]
        worst_false = max(rows, key=lambda r: r["false_kill_rate"])
        worst_saved = min(rows, key=lambda r: r["saved_epoch_share"])
        worst_best = max(rows, key=lambda r: r["best_lost_percent_points"])
        print(candidate, "worst_false_kill", worst_false["dataset"], round(worst_false["false_kill_rate"], 4), "lowest_saved", worst_saved["dataset"], round(worst_saved["saved_epoch_share"], 4), "worst_best_lost", worst_best["dataset"], round(worst_best["best_lost_percent_points"], 4), flush=True)
    print(f"Output: {OUTPUT_PATH}", flush=True)
    print(f"Seconds: {time.time() - start:.2f}", flush=True)


if __name__ == "__main__":
    main()
