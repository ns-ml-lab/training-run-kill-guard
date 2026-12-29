"""Choose the frozen bundle thresholds on the bundle's own scores.

Why this exists: thresholds chosen on out of fold scores did
not transfer to the frozen bundle. The bundle is a different
fit, trained on all development data, and its calibrated score
floor sits higher (between 0.025 and 0.03 at epoch 10) than the
out of fold floor (about 0.024). A kill line at 0.025 therefore
killed nothing when the bundle scored development rows.

This script scores all development rows with the frozen bundle
itself, prints the score floor at each checkpoint, and chooses
thresholds on those scores with the same chooser and the same
caps as the earlier repair: choice margin 0.025, worst dataset
cap 0.10, Check cap 0.30, best lost cap 0.5, finer check steps.
The model and its Platt calibration are not changed.

Honest limit, stated plainly: these thresholds are chosen on
data the bundle trained on, so development numbers for the
repaired bundle are optimistic by construction. The locked
test is the only honest judge of the shipped bundle, and it
stays untouched here.

Safety: the current bundle is copied to
winner_bundle_before_repair_bundle_scores.joblib first. If
the chooser returns all zero kill thresholds, nothing changes.
"""

import csv
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREPARED_DIR = PROJECT_ROOT / "2_data" / "prepared"
FEATURES_PATH = PREPARED_DIR / "model_features.csv"
RUNS_PATH = PREPARED_DIR / "runs.csv"
TABLE_DIR = PROJECT_ROOT / "5_results" / "tables"
MODEL_DIR = PROJECT_ROOT / "4_model"
BUNDLE_PATH = MODEL_DIR / "winner_bundle.joblib"
BUNDLE_BACKUP_PATH = MODEL_DIR / "winner_bundle_before_repair_bundle_scores.joblib"
WINNER_THRESHOLDS_PATH = TABLE_DIR / "winner_thresholds.csv"

CHECKPOINTS = [5, 10, 15]
TOTAL_EPOCHS = 50
KILL_GRID = [0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045,
             0.05, 0.055, 0.06, 0.08, 0.11, 0.14, 0.17, 0.20, 0.25, 0.30,
             0.35, 0.40]
CHECK_STEPS = [0.005, 0.01, 0.02, 0.03, 0.06, 0.10, 0.15, 0.20, 0.30]
MAX_CHECK = 0.30
MAX_BEST_LOST = 0.5
CHOOSE_MAX_FALSE_KILL = 0.025
CHOOSE_MAX_WORST_GROUP_FALSE_KILL = 0.10
FLOOR_PROBES = [0.02, 0.025, 0.03, 0.035, 0.04, 0.05, 0.08]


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


def score_bundle(bundle, model_rows):
    # Frozen model plus frozen Platt calibration. Same code as
    # the final test script, so the scores match serving exactly.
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


def choose_thresholds(probs, good, final_acc, seconds_per_epoch, unusual,
                      peer_missing, total_runtime, groups=None):
    # Greedy per checkpoint choice. Same chooser as the earlier
    # repair, with the margin and the worst dataset cap.
    import numpy as np

    group_idx = None
    group_good = None
    if groups is not None:
        names = sorted(set(groups))
        pos = {name: k for k, name in enumerate(names)}
        group_idx = np.array([pos[g] for g in groups])
        group_good = np.bincount(group_idx, weights=(good == 1).astype(float),
                                 minlength=len(names))

    def worst_group_false_kill(killed):
        if group_idx is None:
            return 0.0
        killed_good = np.bincount(
            group_idx, weights=(killed & (good == 1)).astype(float),
            minlength=len(group_good))
        rates = np.where(group_good > 0,
                         killed_good / np.maximum(group_good, 1.0), 0.0)
        return float(np.max(rates)) if rates.size else 0.0

    thresholds = {cp: (0.0, 0.0) for cp in CHECKPOINTS}
    for checkpoint in CHECKPOINTS:
        best = None
        for kill_t in KILL_GRID:
            for step in CHECK_STEPS:
                check_t = min(kill_t + step, 0.90)
                trial = dict(thresholds)
                trial[checkpoint] = (kill_t, check_t)
                result = replay(probs, good, final_acc, seconds_per_epoch,
                                unusual, peer_missing, trial)
                feasible = (result["false_kill_rate"] <= CHOOSE_MAX_FALSE_KILL
                            and worst_group_false_kill(result["killed"])
                            <= CHOOSE_MAX_WORST_GROUP_FALSE_KILL
                            and result["check_share"] <= MAX_CHECK
                            and result["best_lost"] <= MAX_BEST_LOST)
                score = result["saved_epochs_share"] if feasible else -1.0
                if best is None or score > best[0]:
                    best = (score, kill_t, check_t)
        if best is not None and best[0] >= 0:
            thresholds[checkpoint] = (best[1], best[2])
    result = replay(probs, good, final_acc, seconds_per_epoch, unusual,
                    peer_missing, thresholds)
    result["saved_runtime_share"] = (result["saved_runtime_share"] / total_runtime
                                     if total_runtime else 0.0)
    return thresholds, result


def main():
    start = time.time()
    try:
        import joblib
        import numpy as np
    except ImportError:
        print("STOP: joblib or numpy is not installed. Ask Leo before installing.")
        return

    print("Phase 1 of 5: load frozen bundle and development features", flush=True)
    bundle = joblib.load(BUNDLE_PATH)
    print(f"Winner: {bundle['winner']}", flush=True)
    print(f"Current bundle thresholds: {bundle['thresholds']}", flush=True)
    with FEATURES_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 168000:
        raise ValueError(f"Development rows {len(rows)} expected 168000")
    with RUNS_PATH.open(newline="", encoding="utf-8") as handle:
        total_time = {(r["dataset"], int(r["config_id"])): float(r["final_time_seconds"])
                      for r in csv.DictReader(handle)}

    print("Phase 2 of 5: score development rows with the frozen bundle", flush=True)
    prob_by_key, _ = score_bundle(bundle, rows)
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
    total_rt = np.zeros(len(keys), dtype=float)
    for i, key in enumerate(keys):
        good[i] = int(by_run[key][CHECKPOINTS[0]]["good_run"])
        final_acc[i] = float(by_run[key][CHECKPOINTS[0]]["final_val_accuracy_percent"])
        unusual[i] = int(by_run[key][CHECKPOINTS[0]]["unusual_flag"])
        total_rt[i] = total_time[key]
        for j, cp in enumerate(CHECKPOINTS):
            probs[i, j] = prob_by_key[key][cp]
            spe[i, j] = float(by_run[key][cp]["seconds_per_epoch"])
            peer_missing[i] = max(peer_missing[i], int(by_run[key][cp]["peer_missing_flag"]))

    print("Phase 3 of 5: score floor at each checkpoint", flush=True)
    for j, cp in enumerate(CHECKPOINTS):
        col = probs[:, j]
        shares = " ".join(f"<={p}: {float(np.mean(col <= p)):.3f}" for p in FLOOR_PROBES)
        print(f"  epoch {cp}: min {float(np.min(col)):.4f} "
              f"p1 {float(np.percentile(col, 1)):.4f} "
              f"p5 {float(np.percentile(col, 5)):.4f} {shares}", flush=True)

    print("Phase 4 of 5: choose thresholds on the bundle's own scores", flush=True)
    thresholds, result = choose_thresholds(
        probs, good, final_acc, spe, unusual, peer_missing,
        float(np.sum(total_rt)), groups=[k[0] for k in keys])
    print(f"Chosen thresholds: {thresholds}", flush=True)
    print(f"On bundle scores: saved {result['saved_epochs_share']:.4f} "
          f"false kill {result['false_kill_rate']:.4f} "
          f"check {result['check_share']:.4f} best lost {result['best_lost']:.2f}",
          flush=True)
    if all(thresholds[cp][0] == 0.0 for cp in CHECKPOINTS):
        print("STOP: chooser returned all zero kill thresholds. "
              "Bundle left untouched.")
        return

    print("Phase 5 of 5: back up current bundle, save, verify", flush=True)
    if not BUNDLE_BACKUP_PATH.exists():
        BUNDLE_BACKUP_PATH.write_bytes(BUNDLE_PATH.read_bytes())
        print(f"Pre repair bundle saved: {BUNDLE_BACKUP_PATH}", flush=True)
    bundle["thresholds"] = {str(cp): list(thresholds[cp]) for cp in CHECKPOINTS}
    joblib.dump(bundle, BUNDLE_PATH)
    write_csv(WINNER_THRESHOLDS_PATH,
              ["checkpoint_epoch", "kill_threshold", "check_threshold"],
              [{"checkpoint_epoch": cp, "kill_threshold": fmt(thresholds[cp][0]),
                "check_threshold": fmt(thresholds[cp][1])} for cp in CHECKPOINTS])
    check = joblib.load(BUNDLE_PATH)
    print(f"Reloaded thresholds: {check['thresholds']}", flush=True)
    print("Model and calibration were not changed.")
    print("Seconds:", round(time.time() - start, 2))


if __name__ == "__main__":
    main()
