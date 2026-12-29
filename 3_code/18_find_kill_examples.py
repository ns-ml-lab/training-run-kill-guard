"""List example runs for each advice, using the app's own code.

Read only. Loads the demo app's scoring and decision
functions, walks every development example run, and prints
the first few runs for each advice at the later look
(epoch 15), plus the counts for all three advices. Use the
printed task and run number in the app to see that advice.
"""

import importlib.util
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "demo" / "app.py"
CHECKPOINTS = [5, 10, 15]
SHOW_PER_ADVICE = 5


def main():
    start = time.time()
    try:
        import joblib  # noqa: F401
    except ImportError:
        print("STOP: joblib is not installed. Ask Leo before installing.")
        return

    spec = importlib.util.spec_from_file_location("kill_guard_app", APP_PATH)
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)

    bundle, thresholds = app.load_bundle()
    rows = app.load_feature_rows()
    prob_by_key = app.score_rows(bundle, rows)
    by_run = {}
    for r in rows:
        by_run.setdefault((r["dataset"], int(r["config_id"])), {})[int(r["checkpoint_epoch"])] = r

    found = {"Kill": [], "Check": [], "Continue": []}
    counts = {"Kill": 0, "Check": 0, "Continue": 0}
    for key in sorted(by_run.keys()):
        first = by_run[key][CHECKPOINTS[0]]
        unusual = int(first["unusual_flag"])
        peer_missing = max(int(by_run[key][cp]["peer_missing_flag"])
                           for cp in CHECKPOINTS)
        decisions = app.decide_run(prob_by_key[key], unusual, peer_missing,
                                   thresholds)
        decision_by_cp = dict(decisions)
        killed_at = next((cp for cp, d in decisions if d == "Kill"), None)
        if killed_at is not None:
            advice = "Kill"
        else:
            advice = decision_by_cp[15]
        counts[advice] += 1
        if len(found[advice]) < SHOW_PER_ADVICE:
            found[advice].append((key[0], key[1], killed_at))

    for advice in ["Kill", "Check", "Continue"]:
        print(f"{advice}: {counts[advice]} runs at the later look")
        for dataset, config_id, killed_at in found[advice]:
            extra = f" (advised at epoch {killed_at})" if killed_at else ""
            print(f"  Task {dataset}, run number {config_id}{extra}")
    print("Seconds:", round(time.time() - start, 2))


if __name__ == "__main__":
    main()
