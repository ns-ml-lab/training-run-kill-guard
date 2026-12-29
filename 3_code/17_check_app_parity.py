"""Parity test between the demo app and the training scripts.

Step 11 contract: serving must give the same numbers as
training. This test proves two things on all development rows:

1. The app's scoring function returns the same calibrated
   probabilities as the reference scoring used by the final
   test script (the same code, kept here as the reference).
2. The app's single run decision walk matches the batch
   replay decisions at the frozen thresholds: the same runs
   are killed, at the same checkpoint, and the same runs are
   checked.

Prints PARITY: OK only when both hold exactly.
"""

import csv
import importlib.util
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "demo" / "app.py"
PREPARED_DIR = PROJECT_ROOT / "2_data" / "prepared"
FEATURES_PATH = PREPARED_DIR / "model_features.csv"

CHECKPOINTS = [5, 10, 15]
TOTAL_EPOCHS = 50


def reference_score(bundle, model_rows):
    # Reference scoring, copied from the final test script.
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
    return prob_by_key


def batch_decisions(prob_by_key, by_run, thresholds):
    # Batch replay at the frozen thresholds. Returns, per run,
    # the kill checkpoint or None, and whether it was checked.
    import numpy as np

    keys = sorted(by_run.keys())
    out = {}
    for key in keys:
        probs = np.array([prob_by_key[key][cp] for cp in CHECKPOINTS])
        first = by_run[key][CHECKPOINTS[0]]
        unusual = int(first["unusual_flag"])
        peer_missing = max(int(by_run[key][cp]["peer_missing_flag"])
                           for cp in CHECKPOINTS)
        alive = True
        killed_at = None
        checked = False
        for j, cp in enumerate(CHECKPOINTS):
            if not alive:
                break
            kill_t, check_t = thresholds[cp]
            p = float(probs[j])
            blocked = (unusual == 1) or (peer_missing == 1)
            kill_now = (p <= kill_t) and not blocked
            check_now = (not kill_now) and ((p <= check_t) or (blocked and p <= kill_t))
            if check_now:
                checked = True
            if kill_now:
                killed_at = cp
                alive = False
        out[key] = (killed_at, checked)
    return out


def main():
    start = time.time()
    try:
        import joblib
        import numpy as np
    except ImportError:
        print("STOP: joblib or numpy is not installed. Ask Leo before installing.")
        return

    print("Phase 1 of 3: load app module, bundle, and rows", flush=True)
    spec = importlib.util.spec_from_file_location("kill_guard_app", APP_PATH)
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    bundle, thresholds = app.load_bundle()
    with FEATURES_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 168000:
        raise ValueError(f"Development rows {len(rows)} expected 168000")
    by_run = {}
    for r in rows:
        by_run.setdefault((r["dataset"], int(r["config_id"])), {})[int(r["checkpoint_epoch"])] = r

    print("Phase 2 of 3: compare app scores with reference scores", flush=True)
    app_probs = app.score_rows(bundle, rows)
    ref_probs = reference_score(bundle, rows)
    max_diff = 0.0
    for key, per_cp in ref_probs.items():
        for cp, p in per_cp.items():
            max_diff = max(max_diff, abs(app_probs[key][cp] - p))
    print(f"Max probability difference: {max_diff:.12f}", flush=True)
    scores_ok = max_diff < 1e-9

    print("Phase 3 of 3: compare app decisions with batch replay", flush=True)
    batch = batch_decisions(ref_probs, by_run, thresholds)
    mismatches = 0
    for key, (batch_killed_at, batch_checked) in batch.items():
        first = by_run[key][CHECKPOINTS[0]]
        unusual = int(first["unusual_flag"])
        peer_missing = max(int(by_run[key][cp]["peer_missing_flag"])
                           for cp in CHECKPOINTS)
        decisions = app.decide_run(ref_probs[key], unusual, peer_missing, thresholds)
        app_killed_at = next((cp for cp, d in decisions if d == "Kill"), None)
        app_checked = any(d == "Check" for _, d in decisions)
        if app_killed_at != batch_killed_at or app_checked != batch_checked:
            mismatches += 1
    print(f"Decision mismatches: {mismatches} of {len(batch)} runs", flush=True)
    decisions_ok = mismatches == 0

    print("PARITY:", "OK" if (scores_ok and decisions_ok) else "FAIL")
    print("Seconds:", round(time.time() - start, 2))


if __name__ == "__main__":
    main()
