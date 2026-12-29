"""Step 8 main training for the Training Run Kill Guard.

Development datasets only. Locked test stays untouched.
Inner folds tune. Outer folds estimate.
Calibration and thresholds come from split inner datasets.
Winner rule: guardrails first, then most saved, tie to simpler.
Search uses 120 trees for random forest. Final fits use 300 trees.
Repeats 22 and 33 change only the final model seed, with the
calibration and thresholds from seed 11 kept fixed.
Step 9 fix: finer kill grid inside the 0.02 to 0.05 cliff.
Step 9 fix 2: threshold choice uses a safety margin, false kill
at or below 0.025 on choice data, half the official 0.05 limit.
The winner rule still judges on the official 0.05 limit.
Step 9 fix 3: threshold choice also caps the worst single
dataset false kill on choice data at 0.10, so a pooled pass
cannot hide one bad dataset at choice time.
"""

import csv
import json
import math
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREPARED_DIR = PROJECT_ROOT / "2_data" / "prepared"
FEATURES_PATH = PREPARED_DIR / "model_features.csv"
SCHEMA_PATH = PROJECT_ROOT / "5_results" / "tables" / "feature_schema.csv"
RUNS_PATH = PREPARED_DIR / "runs.csv"
TABLE_DIR = PROJECT_ROOT / "5_results" / "tables"
PREDICTIONS_PATH = PREPARED_DIR / "main_predictions.csv"
MODEL_DIR = PROJECT_ROOT / "4_model"
CHECKPOINTS = [5, 10, 15]
TOTAL_EPOCHS = 50
TRIALS = 10
REPEAT_SEEDS = [11, 22, 33]
CANDIDATES = ["logistic", "hist_gradient_boosting", "random_forest"]
KILL_GRID = [0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045,
             0.05, 0.055, 0.06, 0.08, 0.11, 0.14, 0.17, 0.20, 0.25, 0.30,
             0.35, 0.40]
CHECK_STEPS = [0.03, 0.06, 0.10, 0.15, 0.20, 0.30]
MAX_FALSE_KILL = 0.05
CHOOSE_MAX_FALSE_KILL = 0.025
CHOOSE_MAX_WORST_GROUP_FALSE_KILL = 0.10
MAX_CHECK = 0.30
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


def replay(probs, good, final_acc, seconds_per_epoch, unusual, peer_missing,
           thresholds):
    # Sequential Continue, Check, Kill replay on one run set.
    # probs, seconds_per_epoch: shape (runs, checkpoints).
    # thresholds: dict checkpoint -> (kill_t, check_t).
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
    # Greedy per checkpoint choice inside the preset guardrails.
    # When groups are given, the worst single group false kill on
    # the choice data must also stay under its own cap.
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


def ece_score(probs, labels, bins=10):
    # Expected calibration error with equal width bins.
    import numpy as np

    total = len(labels)
    if total == 0:
        return 0.0
    error = 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    for b in range(bins):
        mask = (probs >= edges[b]) & (probs < edges[b + 1] if b < bins - 1
                                      else probs <= edges[b + 1])
        count = int(np.sum(mask))
        if count:
            error += count / total * abs(float(np.mean(probs[mask]))
                                         - float(np.mean(labels[mask])))
    return float(error)


def main():
    start = time.time()
    try:
        import numpy as np
        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import brier_score_loss, log_loss
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
    except ImportError:
        print("STOP: scikit-learn is not installed. Ask Leo before installing.")
        return

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("Phase 1 of 6: load features and schema", flush=True)
    with SCHEMA_PATH.open(newline="", encoding="utf-8") as handle:
        schema = list(csv.DictReader(handle))
    num_cols = [r["column"] for r in schema
                if r["role"] == "model_feature" and not r["column"].endswith("_cat")]
    cat_cols = [r["column"] for r in schema
                if r["role"] == "model_feature" and r["column"].endswith("_cat")]
    with FEATURES_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    with RUNS_PATH.open(newline="", encoding="utf-8") as handle:
        run_rows = list(csv.DictReader(handle))
    total_time = {}
    for run in run_rows:
        total_time[(run["dataset"], int(run["config_id"]))] = float(run["final_time_seconds"])
    print(f"Rows {len(rows)} numeric {len(num_cols)} category {len(cat_cols)}", flush=True)

    datasets = sorted({r["dataset"] for r in rows})
    fold_of = {}
    for r in rows:
        fold_of[r["dataset"]] = int(r["fold"])
    y_all = np.array([int(r["good_run"]) for r in rows])
    X_num = np.array([[float(r[c]) if r[c] not in ("", None) else np.nan
                       for c in num_cols] for r in rows], dtype=float)
    X_cat = np.array([[r[c] for c in cat_cols] for r in rows], dtype=object)
    X_all = np.hstack([X_num.astype(object), X_cat]) if cat_cols else X_num
    num_idx = list(range(len(num_cols)))
    cat_idx = list(range(len(num_cols), len(num_cols) + len(cat_cols)))
    dataset_arr = np.array([r["dataset"] for r in rows])
    fold_arr = np.array([int(r["fold"]) for r in rows])

    def make_preprocess(candidate):
        numeric_steps = [("impute", SimpleImputer(strategy="median"))]
        if candidate == "logistic":
            numeric_steps.append(("scale", StandardScaler()))
        numeric_pipe = Pipeline(numeric_steps)
        transformers = [("num", numeric_pipe, num_idx)]
        if cat_cols:
            try:
                encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            except TypeError:
                encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)
            cat_pipe = Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", encoder),
            ])
            transformers.append(("cat", cat_pipe, cat_idx))
        return ColumnTransformer(transformers)

    def make_model(candidate, params, seed, final=False):
        if candidate == "logistic":
            clf = LogisticRegression(C=params["C"],
                                     class_weight=params["class_weight"],
                                     max_iter=1000)
        elif candidate == "hist_gradient_boosting":
            clf = HistGradientBoostingClassifier(
                max_iter=300, learning_rate=params["learning_rate"],
                max_leaf_nodes=params["max_leaf_nodes"],
                min_samples_leaf=params["min_samples_leaf"],
                l2_regularization=params["l2_regularization"],
                random_state=seed)
        else:
            trees = 300 if final else 120
            clf = RandomForestClassifier(
                n_estimators=trees, max_depth=params["max_depth"],
                min_samples_leaf=params["min_samples_leaf"],
                max_features=params["max_features"],
                class_weight=params["class_weight"],
                n_jobs=-1, random_state=seed)
        return Pipeline([("prep", make_preprocess(candidate)), ("clf", clf)])

    def sample_params(candidate, rng):
        if candidate == "logistic":
            return {"C": float(10 ** rng.uniform(-3, 2)),
                    "class_weight": rng.choice([None, "balanced"])}
        if candidate == "hist_gradient_boosting":
            return {"learning_rate": float(10 ** rng.uniform(-2, -0.52)),
                    "max_leaf_nodes": int(rng.choice([15, 31, 63])),
                    "min_samples_leaf": int(rng.choice([20, 40, 80])),
                    "l2_regularization": float(rng.choice([0.0, 0.1, 1.0]))}
        return {"max_depth": rng.choice([6, 10, 14, None]),
                "min_samples_leaf": int(rng.choice([1, 5, 10])),
                "max_features": ["sqrt", 0.5][int(rng.integers(0, 2))],
                "class_weight": rng.choice([None, "balanced_subsample"])}

    def grouped_groups(names, seed, groups=3):
        rng = np.random.default_rng(seed)
        order = list(names)
        rng.shuffle(order)
        return [set(order[i::groups]) for i in range(groups)]

    def run_matrix(row_subset):
        # Build per run checkpoint matrices for replay.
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
                spe[i, j] = float(by_run[key][cp]["seconds_per_epoch"])
                peer_missing[i] = max(peer_missing[i], int(by_run[key][cp]["peer_missing_flag"]))
        return keys, probs, good, final_acc, spe, unusual, peer_missing, total_rt

    tuning_rows = []
    metric_rows = []
    threshold_rows = []
    prediction_rows = []
    best_params_by_fold = {}

    for outer_fold in range(4):
        test_datasets = {d for d in datasets if fold_of[d] == outer_fold}
        train_datasets = [d for d in datasets if fold_of[d] != outer_fold]
        train_mask = np.array([fold_of[r["dataset"]] != outer_fold for r in rows])
        test_mask = ~train_mask
        print(f"Outer fold {outer_fold}: train datasets {len(train_datasets)} test {len(test_datasets)}", flush=True)

        # Tuning with inner grouped folds.
        print(f"Phase 2 fold {outer_fold}: tuning {TRIALS} trials per candidate", flush=True)
        inner_groups = grouped_groups(train_datasets, 1000 + outer_fold)
        best_params_by_fold[outer_fold] = {}
        for cand_index, candidate in enumerate(CANDIDATES):
            rng = np.random.default_rng(5000 + outer_fold * 100 + cand_index)
            best = None
            for trial in range(TRIALS):
                params = sample_params(candidate, rng)
                losses = []
                for g in range(3):
                    val_names = inner_groups[g]
                    va = train_mask & np.isin(dataset_arr, list(val_names))
                    tr = train_mask & ~np.isin(dataset_arr, list(val_names))
                    model = make_model(candidate, params, 11)
                    model.fit(X_all[tr], y_all[tr])
                    prob = model.predict_proba(X_all[va])[:, 1]
                    losses.append(log_loss(y_all[va], np.clip(prob, 1e-7, 1 - 1e-7), labels=[0, 1]))
                mean_loss = float(np.mean(losses))
                tuning_rows.append({
                    "outer_fold": outer_fold, "candidate": candidate,
                    "trial": trial, "inner_log_loss": fmt(mean_loss),
                    "params": json.dumps({k: (str(v) if v is None or isinstance(v, str) else v)
                                          for k, v in params.items()}, sort_keys=True),
                })
                if best is None or mean_loss < best[0]:
                    best = (mean_loss, params)
            best_params_by_fold[outer_fold][candidate] = best[1]
            print(f"  {candidate} best inner log loss {best[0]:.4f}", flush=True)

        # Calibration and threshold split, then outer scoring per repeat.
        print(f"Phase 3 fold {outer_fold}: calibration, thresholds, outer scoring", flush=True)
        split_rng = np.random.default_rng(2000 + outer_fold)
        shuffled = list(train_datasets)
        split_rng.shuffle(shuffled)
        a_names = set(shuffled[:14])
        b_names = set(shuffled[14:])
        a_rows = [r for r in rows if r["dataset"] in a_names]
        b_rows = [r for r in rows if r["dataset"] in b_names]
        test_rows = [r for r in rows if r["dataset"] in test_datasets]
        b_keys, _, b_good, b_final, b_spe, b_unusual, b_peer_missing, b_total = run_matrix(b_rows)
        t_keys, _, t_good, t_final, t_spe, t_unusual, t_peer_missing, t_total = run_matrix(test_rows)

        for candidate in CANDIDATES:
            params = best_params_by_fold[outer_fold][candidate]
            # Out of fold raw probabilities inside A.
            a_groups = grouped_groups(sorted(a_names), 3000 + outer_fold)
            a_global = [i for i, r in enumerate(rows) if r["dataset"] in a_names]
            a_pos = {g: k for k, g in enumerate(a_global)}
            a_raw = np.zeros(len(a_rows))
            for g in range(3):
                val_names = a_groups[g]
                tr_idx = [a_global[k] for k, r in enumerate(a_rows)
                          if r["dataset"] not in val_names]
                va_idx = [a_global[k] for k, r in enumerate(a_rows)
                          if r["dataset"] in val_names]
                model = make_model(candidate, params, REPEAT_SEEDS[0], final=True)
                model.fit(X_all[tr_idx], y_all[tr_idx])
                a_raw[[a_pos[i] for i in va_idx]] = model.predict_proba(X_all[va_idx])[:, 1]
            a_labels = np.array([int(r["good_run"]) for r in a_rows])
            platt = LogisticRegression(C=1.0, max_iter=1000)
            platt.fit(np.clip(a_raw, 1e-6, 1 - 1e-6).reshape(-1, 1), a_labels)

            def calibrate(raw):
                return platt.predict_proba(np.clip(raw, 1e-6, 1 - 1e-6).reshape(-1, 1))[:, 1]

            # Model trained on A only, thresholds chosen on B.
            a_mask = np.array([r["dataset"] in a_names for r in rows])
            b_mask = np.array([r["dataset"] in b_names for r in rows])
            model_a = make_model(candidate, params, REPEAT_SEEDS[0], final=True)
            model_a.fit(X_all[a_mask], y_all[a_mask])
            b_raw = model_a.predict_proba(X_all[b_mask])[:, 1]
            b_cal = calibrate(b_raw)
            b_prob_by_key = {}
            b_row_list = [r for r in rows if r["dataset"] in b_names]
            for r, p in zip(b_row_list, b_cal):
                b_prob_by_key.setdefault((r["dataset"], int(r["config_id"])), {})[int(r["checkpoint_epoch"])] = p
            b_probs = np.zeros((len(b_keys), len(CHECKPOINTS)))
            for i, key in enumerate(b_keys):
                for j, cp in enumerate(CHECKPOINTS):
                    b_probs[i, j] = b_prob_by_key[key][cp]
            thresholds, _ = choose_thresholds(
                b_probs, b_good, b_final, b_spe, b_unusual, b_peer_missing,
                float(np.sum(b_total)), groups=[k[0] for k in b_keys])
            for cp in CHECKPOINTS:
                threshold_rows.append({
                    "outer_fold": outer_fold, "candidate": candidate,
                    "checkpoint_epoch": cp,
                    "kill_threshold": fmt(thresholds[cp][0]),
                    "check_threshold": fmt(thresholds[cp][1]),
                })

            # Repeats: final model seed changes only.
            for seed in REPEAT_SEEDS:
                final_model = make_model(candidate, params, seed, final=True)
                final_model.fit(X_all[train_mask], y_all[train_mask])
                t_raw = final_model.predict_proba(X_all[test_mask])[:, 1]
                t_cal = calibrate(t_raw)
                t_row_list = [r for r in rows if r["dataset"] in test_datasets]
                prob_by_key = {}
                for r, p in zip(t_row_list, t_cal):
                    prob_by_key.setdefault((r["dataset"], int(r["config_id"])), {})[int(r["checkpoint_epoch"])] = p
                t_probs = np.zeros((len(t_keys), len(CHECKPOINTS)))
                for i, key in enumerate(t_keys):
                    for j, cp in enumerate(CHECKPOINTS):
                        t_probs[i, j] = prob_by_key[key][cp]
                result = replay(t_probs, t_good, t_final, t_spe, t_unusual,
                                t_peer_missing, thresholds)
                runtime_share = result["saved_runtime_share"] / float(np.sum(t_total)) if np.sum(t_total) else 0.0
                row_probs = t_cal
                t_labels = np.array([int(r["good_run"]) for r in t_row_list])
                metric_rows.append({
                    "outer_fold": outer_fold, "candidate": candidate, "seed": seed,
                    "log_loss": fmt(log_loss(t_labels,
                                             np.clip(row_probs, 1e-7, 1 - 1e-7), labels=[0, 1])),
                    "brier": fmt(brier_score_loss(t_labels, row_probs)),
                    "ece": fmt(ece_score(row_probs, t_labels)),
                    "saved_epochs_share": fmt(result["saved_epochs_share"]),
                    "saved_runtime_share": fmt(runtime_share),
                    "false_kill_rate": fmt(result["false_kill_rate"]),
                    "check_share": fmt(result["check_share"]),
                    "best_lost": fmt(result["best_lost"]),
                })
                if seed == REPEAT_SEEDS[0]:
                    for r, p in zip(t_row_list, t_cal):
                        prediction_rows.append({
                            "dataset": r["dataset"], "config_id": r["config_id"],
                            "checkpoint_epoch": r["checkpoint_epoch"],
                            "candidate": candidate, "outer_fold": outer_fold,
                            "prob_good": fmt(float(p)), "good_run": r["good_run"],
                            "final_val_accuracy_percent": r["final_val_accuracy_percent"],
                            "unusual_flag": r["unusual_flag"],
                            "peer_missing_flag": r["peer_missing_flag"],
                            "seconds_per_epoch": r["seconds_per_epoch"],
                        })
            print(f"  {candidate} outer scoring done", flush=True)

    print("Phase 4 of 6: save tuning, metrics, thresholds, predictions", flush=True)
    write_csv(TABLE_DIR / "main_tuning.csv", list(tuning_rows[0].keys()), tuning_rows)
    write_csv(TABLE_DIR / "main_outer_metrics.csv", list(metric_rows[0].keys()), metric_rows)
    write_csv(TABLE_DIR / "main_thresholds.csv", list(threshold_rows[0].keys()), threshold_rows)
    write_csv(PREDICTIONS_PATH, list(prediction_rows[0].keys()), prediction_rows)

    # Pooled winner rule from seed 11 outer predictions.
    print("Phase 5 of 6: winner rule on pooled outer predictions", flush=True)
    summary_rows = []
    pooled = {}
    for candidate in CANDIDATES:
        subset = [r for r in prediction_rows if r["candidate"] == candidate]
        keys, probs, good, final_acc, spe, unusual, peer_missing, total_rt = run_matrix(subset)
        prob_by_key = {}
        for r in subset:
            prob_by_key.setdefault((r["dataset"], int(r["config_id"])), {})[int(r["checkpoint_epoch"])] = float(r["prob_good"])
        for i, key in enumerate(keys):
            for j, cp in enumerate(CHECKPOINTS):
                probs[i, j] = prob_by_key[key][cp]
        # Thresholds differ per fold. Replay per fold then pool counts.
        pooled_saved = pooled_false = pooled_good = pooled_check = 0.0
        pooled_runs = 0
        best_all = float(np.max(final_acc))
        best_kept = 0.0
        key_pos = {k: i for i, k in enumerate(keys)}
        for outer_fold in range(4):
            fold_keys = [k for k in keys if fold_of[k[0]] == outer_fold]
            idx = [key_pos[k] for k in fold_keys]
            th = {}
            for row in threshold_rows:
                if row["outer_fold"] == outer_fold and row["candidate"] == candidate:
                    th[int(row["checkpoint_epoch"])] = (float(row["kill_threshold"]), float(row["check_threshold"]))
            res = replay(probs[idx], good[idx], final_acc[idx], spe[idx],
                         unusual[idx], peer_missing[idx], th)
            pooled_saved += res["saved_epochs_share"] * len(idx)
            pooled_false += res["false_kill_rate"] * float(np.sum(good[idx]))
            pooled_good += float(np.sum(good[idx]))
            pooled_check += res["check_share"] * len(idx)
            pooled_runs += len(idx)
            kept = final_acc[idx][~res["killed"]]
            if kept.size:
                best_kept = max(best_kept, float(np.max(kept)))
        pooled[candidate] = {
            "saved_epochs_share": pooled_saved / pooled_runs,
            "false_kill_rate": pooled_false / pooled_good if pooled_good else 0.0,
            "check_share": pooled_check / pooled_runs,
            "best_lost": best_all - best_kept,
        }
        fold_metrics = [m for m in metric_rows if m["candidate"] == candidate]
        summary_rows.append({
            "candidate": candidate,
            "mean_log_loss": fmt(float(np.mean([float(m["log_loss"]) for m in fold_metrics]))),
            "mean_saved_epochs_share": fmt(pooled[candidate]["saved_epochs_share"]),
            "pooled_false_kill_rate": fmt(pooled[candidate]["false_kill_rate"]),
            "pooled_check_share": fmt(pooled[candidate]["check_share"]),
            "pooled_best_lost": fmt(pooled[candidate]["best_lost"]),
            "guardrails_pass": "yes" if (pooled[candidate]["false_kill_rate"] <= MAX_FALSE_KILL
                                         and pooled[candidate]["check_share"] <= MAX_CHECK
                                         and pooled[candidate]["best_lost"] <= MAX_BEST_LOST) else "no",
        })
    write_csv(TABLE_DIR / "main_summary.csv", list(summary_rows[0].keys()), summary_rows)

    passing = [r for r in summary_rows if r["guardrails_pass"] == "yes"]
    winner = None
    if passing:
        passing.sort(key=lambda r: (-float(r["mean_saved_epochs_share"]),
                                    CANDIDATES.index(r["candidate"])))
        winner = passing[0]["candidate"]
    winner_rows = [{"winner": winner if winner else "none",
                    "rule": "guardrails first, then most saved epochs, tie to simpler candidate"}]
    write_csv(TABLE_DIR / "main_winner.csv", list(winner_rows[0].keys()), winner_rows)
    print(f"Winner: {winner if winner else 'none'}", flush=True)

    # Refit winner on all development data and freeze the bundle.
    print("Phase 6 of 6: refit winner and freeze bundle", flush=True)
    if winner:
        import joblib

        fold_choice = min(range(4), key=lambda f: min(
            float(t["inner_log_loss"]) for t in tuning_rows
            if t["outer_fold"] == f and t["candidate"] == winner))
        params = best_params_by_fold[fold_choice][winner]
        split_rng = np.random.default_rng(3000)
        shuffled = list(datasets)
        split_rng.shuffle(shuffled)
        a_names = set(shuffled[:19])
        b_names = set(shuffled[19:])
        a_rows = [r for r in rows if r["dataset"] in a_names]
        a_groups = grouped_groups(sorted(a_names), 4000)
        a_raw = np.zeros(len(a_rows))
        a_global = [i for i, r in enumerate(rows) if r["dataset"] in a_names]
        a_pos = {g: k for k, g in enumerate(a_global)}
        for g in range(3):
            val_names = a_groups[g]
            tr_idx = [a_global[k] for k, r in enumerate(a_rows)
                      if r["dataset"] not in val_names]
            va_idx = [a_global[k] for k, r in enumerate(a_rows)
                      if r["dataset"] in val_names]
            model = make_model(winner, params, REPEAT_SEEDS[0], final=True)
            model.fit(X_all[tr_idx], y_all[tr_idx])
            a_raw[[a_pos[i] for i in va_idx]] = model.predict_proba(X_all[va_idx])[:, 1]
        a_labels = np.array([int(r["good_run"]) for r in a_rows])
        platt = LogisticRegression(C=1.0, max_iter=1000)
        platt.fit(np.clip(a_raw, 1e-6, 1 - 1e-6).reshape(-1, 1), a_labels)

        def calibrate2(raw):
            return platt.predict_proba(np.clip(raw, 1e-6, 1 - 1e-6).reshape(-1, 1))[:, 1]

        a_mask = np.array([r["dataset"] in a_names for r in rows])
        b_mask = np.array([r["dataset"] in b_names for r in rows])
        model_a = make_model(winner, params, REPEAT_SEEDS[0], final=True)
        model_a.fit(X_all[a_mask], y_all[a_mask])
        b_rows = [r for r in rows if r["dataset"] in b_names]
        b_cal = calibrate2(model_a.predict_proba(X_all[b_mask])[:, 1])
        b_keys, _, b_good, b_final, b_spe, b_unusual, b_peer_missing, b_total = run_matrix(b_rows)
        prob_by_key = {}
        for r, p in zip(b_rows, b_cal):
            prob_by_key.setdefault((r["dataset"], int(r["config_id"])), {})[int(r["checkpoint_epoch"])] = p
        b_probs = np.zeros((len(b_keys), len(CHECKPOINTS)))
        for i, key in enumerate(b_keys):
            for j, cp in enumerate(CHECKPOINTS):
                b_probs[i, j] = prob_by_key[key][cp]
        thresholds, _ = choose_thresholds(b_probs, b_good, b_final, b_spe,
                                          b_unusual, b_peer_missing,
                                          float(np.sum(b_total)),
                                          groups=[k[0] for k in b_keys])
        final_model = make_model(winner, params, REPEAT_SEEDS[0], final=True)
        final_model.fit(X_all, y_all)
        bundle = {
            "winner": winner, "params": {k: (str(v) if isinstance(v, str) or v is None else v)
                                         for k, v in params.items()},
            "model": final_model, "platt_coef": float(platt.coef_[0][0]),
            "platt_intercept": float(platt.intercept_[0]),
            "thresholds": {str(cp): list(thresholds[cp]) for cp in CHECKPOINTS},
            "num_cols": num_cols, "cat_cols": cat_cols,
        }
        joblib.dump(bundle, MODEL_DIR / "winner_bundle.joblib")
        write_csv(TABLE_DIR / "winner_thresholds.csv",
                  ["checkpoint_epoch", "kill_threshold", "check_threshold"],
                  [{"checkpoint_epoch": cp, "kill_threshold": fmt(thresholds[cp][0]),
                    "check_threshold": fmt(thresholds[cp][1])} for cp in CHECKPOINTS])
        print(f"Bundle saved for {winner}", flush=True)
    else:
        print("No winner passed the guardrails. No bundle saved.", flush=True)

    print("Training summary")
    for row in summary_rows:
        print(row["candidate"], "saved", row["mean_saved_epochs_share"],
              "false kill", row["pooled_false_kill_rate"],
              "check", row["pooled_check_share"],
              "best lost", row["pooled_best_lost"],
              "pass", row["guardrails_pass"])
    print("Seconds:", round(time.time() - start, 2))


if __name__ == "__main__":
    main()
