"""Diagnose why the pooled threshold chooser returns all zero.

Read only. Nothing is written and the bundle is not touched.
For one checkpoint at a time, with all other thresholds zero,
print pooled false kill, worst dataset false kill, and saved
share for each kill threshold in the grid. This shows which
cap blocks the chooser, and by how much.
"""

import csv
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREPARED_DIR = PROJECT_ROOT / "2_data" / "prepared"
PREDICTIONS_PATH = PREPARED_DIR / "main_predictions.csv"
WINNER_PATH = PROJECT_ROOT / "5_results" / "tables" / "main_winner.csv"

CHECKPOINTS = [5, 10, 15]
TOTAL_EPOCHS = 50
KILL_GRID = [0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045,
             0.05, 0.055, 0.06, 0.08, 0.11, 0.14, 0.17, 0.20, 0.25, 0.30,
             0.35, 0.40]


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
        "saved_epochs_share": float(np.sum(saved_epochs)) / (runs * TOTAL_EPOCHS),
        "false_kill_rate": false_kill,
        "check_share": check_share,
        "best_lost": best_all - best_kept,
        "killed": killed,
    }


def main():
    start = time.time()
    try:
        import numpy as np
    except ImportError:
        print("STOP: numpy is not installed. Ask Leo before installing.")
        return

    with WINNER_PATH.open(newline="", encoding="utf-8") as handle:
        winner = next(csv.DictReader(handle))["winner"]
    print(f"Winner: {winner}", flush=True)
    with PREDICTIONS_PATH.open(newline="", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["candidate"] == winner]
    print(f"Winner prediction rows: {len(rows)}", flush=True)

    by_run = {}
    for r in rows:
        by_run.setdefault((r["dataset"], int(r["config_id"])), {})[int(r["checkpoint_epoch"])] = r
    keys = sorted(by_run.keys())
    probs = np.zeros((len(keys), len(CHECKPOINTS)))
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
            probs[i, j] = float(by_run[key][cp]["prob_good"])
            spe[i, j] = float(by_run[key][cp]["seconds_per_epoch"])
            peer_missing[i] = max(peer_missing[i], int(by_run[key][cp]["peer_missing_flag"]))
    dataset_of = np.array([k[0] for k in keys])
    names = sorted(set(dataset_of.tolist()))

    def worst_group(killed):
        worst = 0.0
        worst_name = ""
        for name in names:
            mask = dataset_of == name
            tg = float(np.sum(good[mask]))
            rate = float(np.sum(killed[mask] & (good[mask] == 1))) / tg if tg else 0.0
            if rate > worst:
                worst, worst_name = rate, name
        return worst, worst_name

    for cp in CHECKPOINTS:
        print(f"Single checkpoint {cp}, kill only, check threshold = kill + 0.03")
        print("  kill_t  pooled_fk  worst_fk  worst_dataset        saved   check")
        for kill_t in KILL_GRID:
            thresholds = {c: (0.0, 0.0) for c in CHECKPOINTS}
            thresholds[cp] = (kill_t, min(kill_t + 0.03, 0.90))
            res = replay(probs, good, final_acc, spe, unusual, peer_missing, thresholds)
            worst, worst_name = worst_group(res["killed"])
            print(f"  {kill_t:.3f}   {res['false_kill_rate']:.4f}    "
                  f"{worst:.4f}    {worst_name:<18} {res['saved_epochs_share']:.4f}  "
                  f"{res['check_share']:.4f}", flush=True)
    print("Seconds:", round(time.time() - start, 2))


if __name__ == "__main__":
    main()
