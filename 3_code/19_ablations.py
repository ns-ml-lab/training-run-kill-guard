"""Feature family ablations for the Training Run Kill Guard.

Question: what does each family of signs earn? Following the
Step 6 plan order, the guard is rebuilt four times on
development data only:

  curve only
  curve plus peer
  curve plus peer plus config
  curve plus peer plus config plus runtime (all features)

Checkpoint columns travel with every set, because the pooled
form needs them. Unusual columns are never features; they
only route decisions, as in the main run.

Method, kept identical to Step 8 so the sets are comparable:
logistic only (the Step 8 winner), with the per fold tuned
logistic settings read from main_tuning.csv. Same 4 outer
folds by dataset, same A and B split seeds, same grouped
calibration folds, same Platt calibration, and thresholds
chosen on B with the repaired chooser (margin 0.025, worst
dataset cap 0.10, Check cap 0.30, finer check steps). Each
set is scored on its fold's unseen datasets, and the four
folds are pooled by counts.

The all features set should land near the Step 8 logistic
pooled result. Small differences come from the repaired
chooser's finer check grid. The locked test is not touched.
"""

import csv
import json
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREPARED_DIR = PROJECT_ROOT / "2_data" / "prepared"
FEATURES_PATH = PREPARED_DIR / "model_features.csv"
RUNS_PATH = PREPARED_DIR / "runs.csv"
TABLE_DIR = PROJECT_ROOT / "5_results" / "tables"
SCHEMA_PATH = TABLE_DIR / "feature_schema.csv"
TUNING_PATH = TABLE_DIR / "main_tuning.csv"
OUT_PATH = TABLE_DIR / "ablation_summary.csv"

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

FEATURE_SETS = [
    ("curve_only", ["checkpoint", "curve"]),
    ("plus_peer", ["checkpoint", "curve", "peer"]),
    ("plus_config", ["checkpoint", "curve", "peer", "config"]),
    ("all_features", ["checkpoint", "curve", "peer", "config", "runtime"]),
]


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
        "saved_epochs_total": float(np.sum(saved_epochs)),
        "false_kill_count": float(np.sum(killed & (good == 1))),
        "good_total": total_good,
        "checked_count": float(np.sum(checked & ~killed)),
        "saved_epochs_share": float(np.sum(saved_epochs)) / (runs * TOTAL_EPOCHS),
        "false_kill_rate": false_kill,
        "check_share": check_share,
        "best_lost": best_all - best_kept,
        "killed": killed,
        "checked": checked,
    }


def choose_thresholds(probs, good, final_acc, seconds_per_epoch, unusual,
                      peer_missing, total_runtime, groups=None):
    # Greedy per checkpoint choice. Same chooser as the repair
    # scripts, with the margin and the worst dataset cap.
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
    return thresholds, result


def run_matrix(row_subset, prob_by_key, total_time):
    # Build per run checkpoint matrices for replay.
    import numpy as np

    by_run = {}
    for r in row_subset:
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
    return keys, probs, good, final_acc, spe, unusual, peer_missing, total_rt


def grouped_groups(names, seed, groups=3):
    # Split dataset names into grouped folds. Same as Step 8.
    import numpy as np

    rng = np.random.default_rng(seed)
    shuffled = list(names)
    rng.shuffle(shuffled)
    return [set(shuffled[i::groups]) for i in range(groups)]


def main():
    start = time.time()
    try:
        import numpy as np
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import log_loss
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
    except ImportError:
        print("STOP: scikit-learn is not installed. Ask Leo before installing.")
        return

    print("Phase 1 of 4: load features, schema, and tuned settings", flush=True)
    with SCHEMA_PATH.open(newline="", encoding="utf-8") as handle:
        schema = list(csv.DictReader(handle))
    family_of = {r["column"]: r["family"] for r in schema
                 if r["role"] == "model_feature"}
    with FEATURES_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    with RUNS_PATH.open(newline="", encoding="utf-8") as handle:
        total_time = {(r["dataset"], int(r["config_id"])): float(r["final_time_seconds"])
                      for r in csv.DictReader(handle)}
    with TUNING_PATH.open(newline="", encoding="utf-8") as handle:
        tuning = [r for r in csv.DictReader(handle) if r["candidate"] == "logistic"]
    best_params = {}
    for fold in range(4):
        fold_rows = [r for r in tuning if int(r["outer_fold"]) == fold]
        best_row = min(fold_rows, key=lambda r: float(r["inner_log_loss"]))
        params = json.loads(best_row["params"])
        if params.get("class_weight") == "None":
            params["class_weight"] = None
        best_params[fold] = params
    print(f"Logistic settings per fold: {best_params}", flush=True)

    fold_of = {}
    for r in rows:
        fold_of[r["dataset"]] = int(r["fold"])
    y_all = np.array([int(r["good_run"]) for r in rows])
    dataset_arr = np.array([r["dataset"] for r in rows])

    def build_X(num_cols, cat_cols):
        # Design matrix for one feature set, Step 8 layout.
        X_num = np.array([[float(r[c]) if r[c] not in ("", None) else np.nan
                           for c in num_cols] for r in rows], dtype=float)
        X_cat = np.array([[r[c] for c in cat_cols] for r in rows], dtype=object)
        if cat_cols:
            return np.hstack([X_num.astype(object), X_cat])
        return X_num

    def make_model(num_idx, cat_idx, params):
        # Logistic pipeline with Step 8 preprocessing.
        numeric_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ])
        transformers = [("num", numeric_pipe, num_idx)]
        if cat_idx:
            try:
                encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            except TypeError:
                encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)
            cat_pipe = Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", encoder),
            ])
            transformers.append(("cat", cat_pipe, cat_idx))
        clf = LogisticRegression(C=params["C"],
                                 class_weight=params["class_weight"],
                                 max_iter=1000)
        return Pipeline([("prep", ColumnTransformer(transformers)),
                         ("clf", clf)])

    summary_rows = []
    for set_name, families in FEATURE_SETS:
        cols = [c for c, fam in family_of.items() if fam in families]
        num_cols = [c for c in cols if not c.endswith("_cat")]
        cat_cols = [c for c in cols if c.endswith("_cat")]
        num_idx = list(range(len(num_cols)))
        cat_idx = list(range(len(num_cols), len(num_cols) + len(cat_cols)))
        X_all = build_X(num_cols, cat_cols)
        print(f"Phase 2 of 4: feature set {set_name} "
              f"({len(cols)} features)", flush=True)

        pooled = {"runs": 0, "saved_epochs_total": 0.0, "false_kill_count": 0.0,
                  "good_total": 0.0, "checked_count": 0.0}
        all_probs = []
        all_labels = []
        worst_best_lost = 0.0
        for fold in range(4):
            test_datasets = sorted({d for d, f in fold_of.items() if f == fold})
            train_datasets = sorted({d for d, f in fold_of.items() if f != fold})
            split_rng = np.random.default_rng(2000 + fold)
            shuffled = list(train_datasets)
            split_rng.shuffle(shuffled)
            a_names = set(shuffled[:14])
            b_names = set(shuffled[14:])
            params = best_params[fold]

            a_global = [i for i, r in enumerate(rows) if r["dataset"] in a_names]
            a_pos = {g: k for k, g in enumerate(a_global)}
            a_rows = [rows[i] for i in a_global]
            a_groups = grouped_groups(sorted(a_names), 3000 + fold)
            a_raw = np.zeros(len(a_rows))
            for g in range(3):
                val_names = a_groups[g]
                tr_idx = [a_global[k] for k, r in enumerate(a_rows)
                          if r["dataset"] not in val_names]
                va_idx = [a_global[k] for k, r in enumerate(a_rows)
                          if r["dataset"] in val_names]
                model = make_model(num_idx, cat_idx, params)
                model.fit(X_all[tr_idx], y_all[tr_idx])
                a_raw[[a_pos[i] for i in va_idx]] = model.predict_proba(X_all[va_idx])[:, 1]
            a_labels = np.array([int(r["good_run"]) for r in a_rows])
            platt = LogisticRegression(C=1.0, max_iter=1000)
            platt.fit(np.clip(a_raw, 1e-6, 1 - 1e-6).reshape(-1, 1), a_labels)

            def calibrate(raw):
                return platt.predict_proba(
                    np.clip(raw, 1e-6, 1 - 1e-6).reshape(-1, 1))[:, 1]

            a_mask = np.array([r["dataset"] in a_names for r in rows])
            model_a = make_model(num_idx, cat_idx, params)
            model_a.fit(X_all[a_mask], y_all[a_mask])

            def probs_for(names):
                mask = np.array([r["dataset"] in names for r in rows])
                subset = [r for r in rows if r["dataset"] in names]
                cal = calibrate(model_a.predict_proba(X_all[mask])[:, 1])
                by_key = {}
                for r, p in zip(subset, cal):
                    by_key.setdefault((r["dataset"], int(r["config_id"])), {})[int(r["checkpoint_epoch"])] = float(p)
                return by_key, subset

            b_prob_by_key, b_rows = probs_for(b_names)
            b_keys, b_probs, b_good, b_final, b_spe, b_unusual, b_pm, b_total = \
                run_matrix(b_rows, b_prob_by_key, total_time)
            thresholds, _ = choose_thresholds(
                b_probs, b_good, b_final, b_spe, b_unusual, b_pm,
                float(np.sum(b_total)), groups=[k[0] for k in b_keys])

            t_prob_by_key, t_rows = probs_for(set(test_datasets))
            t_keys, t_probs, t_good, t_final, t_spe, t_unusual, t_pm, t_total = \
                run_matrix(t_rows, t_prob_by_key, total_time)
            result = replay(t_probs, t_good, t_final, t_spe, t_unusual,
                            t_pm, thresholds)
            for field in pooled:
                pooled[field] += result[field]
            worst_best_lost = max(worst_best_lost, result["best_lost"])
            all_probs.extend(t_probs.flatten().tolist())
            all_labels.extend(np.repeat(t_good, len(CHECKPOINTS)).tolist())
            print(f"  fold {fold}: saved {result['saved_epochs_share']:.4f} "
                  f"false kill {result['false_kill_rate']:.4f} "
                  f"thresholds {thresholds}", flush=True)

        saved = pooled["saved_epochs_total"] / (pooled["runs"] * TOTAL_EPOCHS)
        fk = pooled["false_kill_count"] / pooled["good_total"]
        check = pooled["checked_count"] / pooled["runs"]
        ll = float(log_loss(all_labels, np.clip(all_probs, 1e-7, 1 - 1e-7),
                            labels=[0, 1]))
        summary_rows.append({
            "feature_set": set_name, "n_features": len(cols),
            "saved_epochs_share": fmt(saved), "false_kill_rate": fmt(fk),
            "check_share": fmt(check), "worst_fold_best_lost": fmt(worst_best_lost),
            "log_loss": fmt(ll),
        })
        print(f"  pooled: saved {saved:.4f} false kill {fk:.4f} "
              f"check {check:.4f} log loss {ll:.4f}", flush=True)

    print("Phase 3 of 4: save ablation summary", flush=True)
    write_csv(OUT_PATH,
              ["feature_set", "n_features", "saved_epochs_share",
               "false_kill_rate", "check_share", "worst_fold_best_lost",
               "log_loss"],
              summary_rows)
    print("Phase 4 of 4: summary", flush=True)
    for r in summary_rows:
        print(f"{r['feature_set']}: features {r['n_features']} "
              f"saved {r['saved_epochs_share']} "
              f"false kill {r['false_kill_rate']} "
              f"check {r['check_share']} log loss {r['log_loss']}")
    print("Seconds:", round(time.time() - start, 2))


if __name__ == "__main__":
    main()
