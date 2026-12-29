"""Step 9 error analysis for the Training Run Kill Guard.

Winner only. Out of fold development predictions only.
Locked test stays untouched.
First check: replay must reproduce the Step 8 pooled summary.
Slices: dataset worst first, checkpoint, calibration band,
unusual flag, and every false kill listed one by one.
Threshold scan is diagnostic only. No new threshold is chosen here.
"""

import csv
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREPARED_DIR = PROJECT_ROOT / "2_data" / "prepared"
PREDICTIONS_PATH = PREPARED_DIR / "main_predictions.csv"
TABLE_DIR = PROJECT_ROOT / "5_results" / "tables"
THRESHOLDS_PATH = TABLE_DIR / "main_thresholds.csv"
WINNER_PATH = TABLE_DIR / "main_winner.csv"
SUMMARY_PATH = TABLE_DIR / "main_summary.csv"
CHECKPOINTS = [5, 10, 15]
TOTAL_EPOCHS = 50
KILL_GRID = [0.02, 0.05, 0.08, 0.11, 0.14, 0.17, 0.20, 0.25, 0.30, 0.35, 0.40]
MAX_FALSE_KILL = 0.05
MAX_BEST_LOST = 0.5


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


def main():
    start = time.time()
    print("Phase 1 of 5: load winner, thresholds, predictions", flush=True)
    with WINNER_PATH.open(newline="", encoding="utf-8") as handle:
        winner = list(csv.DictReader(handle))[0]["winner"]
    print(f"Winner: {winner}", flush=True)
    if winner == "none":
        print("STOP: no winner in Step 8. Nothing to analyse.")
        return
    thresholds = {}
    with THRESHOLDS_PATH.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["candidate"] == winner:
                key = (int(row["outer_fold"]), int(row["checkpoint_epoch"]))
                thresholds[key] = (float(row["kill_threshold"]),
                                   float(row["check_threshold"]))
    with PREDICTIONS_PATH.open(newline="", encoding="utf-8") as handle:
        pred_rows = [r for r in csv.DictReader(handle) if r["candidate"] == winner]
    print(f"Winner prediction rows: {len(pred_rows)}", flush=True)

    # Build one record per run with per checkpoint probabilities.
    runs = {}
    for r in pred_rows:
        key = (r["dataset"], int(r["config_id"]))
        rec = runs.setdefault(key, {
            "dataset": r["dataset"], "config_id": int(r["config_id"]),
            "outer_fold": int(r["outer_fold"]),
            "good": int(r["good_run"]),
            "final_acc": float(r["final_val_accuracy_percent"]),
            "unusual": int(r["unusual_flag"]),
            "peer_missing": int(r["peer_missing_flag"]),
            "probs": {}, "spe": {},
        })
        rec["probs"][int(r["checkpoint_epoch"])] = float(r["prob_good"])
        rec["spe"][int(r["checkpoint_epoch"])] = float(r["seconds_per_epoch"])
        rec["peer_missing"] = max(rec["peer_missing"], int(r["peer_missing_flag"]))
    run_list = [runs[k] for k in sorted(runs.keys())]
    print(f"Runs: {len(run_list)}", flush=True)

    print("Phase 2 of 5: replay decisions with the frozen thresholds", flush=True)
    for rec in run_list:
        kill_t_by_cp = thresholds
        fold = rec["outer_fold"]
        blocked = rec["unusual"] == 1 or rec["peer_missing"] == 1
        rec["blocked"] = blocked
        rec["killed"] = False
        rec["checked"] = False
        rec["kill_checkpoint"] = ""
        rec["saved_epochs"] = 0
        alive = True
        for cp in CHECKPOINTS:
            if not alive:
                break
            kill_t, check_t = kill_t_by_cp[(fold, cp)]
            p = rec["probs"][cp]
            if p <= kill_t and not blocked:
                rec["killed"] = True
                rec["kill_checkpoint"] = cp
                rec["saved_epochs"] = TOTAL_EPOCHS - cp
                alive = False
            elif p <= check_t or (blocked and p <= kill_t):
                rec["checked"] = True
    total_runs = len(run_list)
    total_good = sum(r["good"] for r in run_list)
    killed_good = [r for r in run_list if r["killed"] and r["good"] == 1]
    saved_share = sum(r["saved_epochs"] for r in run_list) / (total_runs * TOTAL_EPOCHS)
    false_kill = len(killed_good) / total_good if total_good else 0.0
    check_share = sum(1 for r in run_list if r["checked"] and not r["killed"]) / total_runs
    best_all = max(r["final_acc"] for r in run_list)
    best_kept = max(r["final_acc"] for r in run_list if not r["killed"])
    best_lost = best_all - best_kept
    print(f"Replay: saved {saved_share:.4f} false kill {false_kill:.4f} "
          f"check {check_share:.4f} best lost {best_lost:.2f}", flush=True)

    # Reproduction check against the Step 8 summary.
    with SUMMARY_PATH.open(newline="", encoding="utf-8") as handle:
        summary = {r["candidate"]: r for r in csv.DictReader(handle)}
    s = summary[winner]
    repro = {
        "saved_diff": abs(saved_share - float(s["mean_saved_epochs_share"])),
        "false_kill_diff": abs(false_kill - float(s["pooled_false_kill_rate"])),
        "check_diff": abs(check_share - float(s["pooled_check_share"])),
        "best_lost_diff": abs(best_lost - float(s["pooled_best_lost"])),
    }
    repro_ok = all(v <= 0.0015 for v in repro.values())
    print(f"Reproduction of Step 8 summary: {'OK' if repro_ok else 'MISMATCH'} {repro}",
          flush=True)

    print("Phase 3 of 5: slices by dataset and checkpoint", flush=True)
    by_dataset = []
    for dataset in sorted({r["dataset"] for r in run_list}):
        sub = [r for r in run_list if r["dataset"] == dataset]
        good_sub = sum(r["good"] for r in sub)
        fk = sum(1 for r in sub if r["killed"] and r["good"] == 1)
        d_best_all = max(r["final_acc"] for r in sub)
        kept = [r["final_acc"] for r in sub if not r["killed"]]
        d_best_lost = d_best_all - max(kept) if kept else d_best_all
        by_dataset.append({
            "dataset": dataset, "runs": len(sub),
            "saved_epochs_share": fmt(sum(r["saved_epochs"] for r in sub) / (len(sub) * TOTAL_EPOCHS)),
            "false_kills": fk,
            "false_kill_rate": fmt(fk / good_sub if good_sub else 0.0),
            "check_share": fmt(sum(1 for r in sub if r["checked"] and not r["killed"]) / len(sub)),
            "best_lost": fmt(d_best_lost),
            "unusual_flag": sub[0]["unusual"],
        })
    by_dataset.sort(key=lambda r: (-float(r["false_kill_rate"]), -r["false_kills"]))
    write_csv(TABLE_DIR / "error_by_dataset.csv", list(by_dataset[0].keys()), by_dataset)

    by_checkpoint = []
    for cp in CHECKPOINTS:
        kills = [r for r in run_list if r["kill_checkpoint"] == cp]
        by_checkpoint.append({
            "checkpoint_epoch": cp, "kills": len(kills),
            "false_kills": sum(1 for r in kills if r["good"] == 1),
            "saved_epochs": sum(r["saved_epochs"] for r in kills),
            "kill_thresholds_used": ";".join(
                str(thresholds[(f, cp)][0]) for f in range(4)),
        })
    write_csv(TABLE_DIR / "error_by_checkpoint.csv", list(by_checkpoint[0].keys()), by_checkpoint)

    false_kill_rows = [{
        "dataset": r["dataset"], "config_id": r["config_id"],
        "kill_checkpoint": r["kill_checkpoint"],
        "prob_at_kill": fmt(r["probs"][r["kill_checkpoint"]]),
        "final_val_accuracy_percent": fmt(r["final_acc"]),
        "unusual_flag": r["unusual"],
    } for r in sorted(killed_good, key=lambda r: r["kill_checkpoint"])]
    write_csv(TABLE_DIR / "error_false_kills.csv",
              ["dataset", "config_id", "kill_checkpoint", "prob_at_kill",
               "final_val_accuracy_percent", "unusual_flag"], false_kill_rows)

    print("Phase 4 of 5: calibration bands and unusual slice", flush=True)
    band_rows = []
    for cp in CHECKPOINTS:
        for low in [0.0, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70]:
            high = {0.0: 0.02, 0.02: 0.05, 0.05: 0.10, 0.10: 0.20,
                    0.20: 0.35, 0.35: 0.50, 0.50: 0.70, 0.70: 1.01}[low]
            sub = [r for r in run_list if low <= r["probs"][cp] < high]
            if not sub:
                continue
            band_rows.append({
                "checkpoint_epoch": cp, "prob_low": fmt(low), "prob_high": fmt(min(high, 1.0)),
                "rows": len(sub),
                "mean_prob": fmt(sum(r["probs"][cp] for r in sub) / len(sub)),
                "good_rate": fmt(sum(r["good"] for r in sub) / len(sub)),
            })
    write_csv(TABLE_DIR / "error_calibration_bands.csv", list(band_rows[0].keys()), band_rows)

    unusual_runs = [r for r in run_list if r["unusual"] == 1]
    unusual_kills = sum(1 for r in unusual_runs if r["killed"])
    print(f"Unusual runs {len(unusual_runs)} kills among them {unusual_kills} "
          f"(rule says kills must be 0)", flush=True)

    print("Phase 5 of 5: threshold scan, diagnostic only", flush=True)
    scan_rows = []
    for cp in CHECKPOINTS:
        for kill_t in KILL_GRID:
            killed = 0
            fk = 0
            saved = 0
            kept_best = 0.0
            for r in run_list:
                blocked = r["blocked"]
                if r["probs"][cp] <= kill_t and not blocked:
                    killed += 1
                    saved += TOTAL_EPOCHS - cp
                    if r["good"] == 1:
                        fk += 1
                else:
                    kept_best = max(kept_best, r["final_acc"])
            fk_rate = fk / total_good if total_good else 0.0
            lost = best_all - kept_best
            blocker = "none"
            if fk_rate > MAX_FALSE_KILL:
                blocker = "false_kill"
            elif lost > MAX_BEST_LOST:
                blocker = "best_lost"
            scan_rows.append({
                "checkpoint_epoch": cp, "kill_threshold": fmt(kill_t),
                "kills": killed, "false_kill_rate": fmt(fk_rate),
                "saved_epochs_share": fmt(saved / (total_runs * TOTAL_EPOCHS)),
                "best_lost": fmt(lost), "first_blocker": blocker,
            })
    write_csv(TABLE_DIR / "error_threshold_scan.csv", list(scan_rows[0].keys()), scan_rows)

    summary_rows = [
        {"item": "winner", "value": winner},
        {"item": "reproduction_ok", "value": "yes" if repro_ok else "no"},
        {"item": "saved_epochs_share", "value": fmt(saved_share)},
        {"item": "false_kill_rate", "value": fmt(false_kill)},
        {"item": "false_kill_count", "value": len(killed_good)},
        {"item": "check_share", "value": fmt(check_share)},
        {"item": "best_lost", "value": fmt(best_lost)},
        {"item": "unusual_runs", "value": len(unusual_runs)},
        {"item": "unusual_kills", "value": unusual_kills},
        {"item": "worst_dataset", "value": by_dataset[0]["dataset"]},
        {"item": "worst_dataset_false_kill_rate", "value": by_dataset[0]["false_kill_rate"]},
    ]
    write_csv(TABLE_DIR / "error_summary.csv", ["item", "value"], summary_rows)

    print("Error analysis summary")
    print(f"Winner {winner} reproduction {'OK' if repro_ok else 'MISMATCH'}")
    print(f"False kills {len(killed_good)} of {total_good} good runs")
    print(f"Worst dataset {by_dataset[0]['dataset']} false kill rate {by_dataset[0]['false_kill_rate']}")
    for row in by_checkpoint:
        print(f"Checkpoint {row['checkpoint_epoch']}: kills {row['kills']} false kills {row['false_kills']}")
    print("Seconds:", round(time.time() - start, 2))


if __name__ == "__main__":
    main()
