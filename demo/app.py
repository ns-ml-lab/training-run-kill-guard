"""Training Run Kill Guard, demo app.

Serves the frozen Step 8 bundle (version kill-guard-logistic-v1)
on prepared example runs. The engineer picks a run and a
checkpoint and gets the guard's advice: Continue, Check, or
Kill, with the good run chance, the expected saving, and a
plain reason. Kill is advice only. The engineer owns the
decision.

The page is written for any reader, not only ML engineers:
every label is plain words, the advice is one big line, and
the technical details sit in a collapsed section at the end.

Demo limit, stated plainly: example runs use the feature rows
built by Step 6. The app does not rebuild features from raw
curves, and it logs nothing.

The scoring and decision functions in this file are importable
without running the interface, so the parity test
(17_check_app_parity.py) can call the exact code the app runs.
"""

import csv
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
BUNDLE_PATH = PROJECT_ROOT / "4_model" / "winner_bundle.joblib"
FEATURES_PATH = PROJECT_ROOT / "2_data" / "prepared" / "model_features.csv"
EXAMPLES_PATH = APP_DIR / "example_runs.csv"
BUNDLE_URL = ("https://github.com/ns-ml-lab/training-run-kill-guard"
              "/releases/download/v1.0/winner_bundle.joblib")
VERSION_ID = "kill-guard-logistic-v1"
CHECKPOINTS = [5, 10, 15]
TOTAL_EPOCHS = 50
CHECKPOINT_LABELS = {
    5: "Early look (epoch 5 of 50)",
    10: "Middle look (epoch 10 of 50)",
    15: "Later look (epoch 15 of 50)",
}
ADVICE_STYLE = {
    "Continue": ("🟢", "Continue",
                 "This run looks healthy. Let it keep training."),
    "Check": ("🟡", "Check",
              "This run is doubtful. A person should look before "
              "any decision."),
    "Kill": ("🔴", "Kill",
             "This run is very unlikely to end well. Stopping it "
             "now saves real training time."),
}


def load_bundle():
    # Load the frozen bundle and its thresholds. Local runs
    # use the bundle in 4_model. A public deployment has no
    # 4_model folder, so it downloads the same bundle from
    # the GitHub Release once and caches it in the temp dir.
    path = BUNDLE_PATH
    if not path.exists():
        import tempfile
        import urllib.request

        path = Path(tempfile.gettempdir()) / "winner_bundle.joblib"
        if not path.exists():
            urllib.request.urlretrieve(BUNDLE_URL, path)
    import joblib

    bundle = joblib.load(path)
    thresholds = {int(cp): tuple(vals) for cp, vals in bundle["thresholds"].items()}
    return bundle, thresholds


def load_feature_rows():
    # Load the prepared example feature rows. Local runs use
    # the full table; a public deployment uses the smaller
    # example file that ships inside demo/.
    path = FEATURES_PATH if FEATURES_PATH.exists() else EXAMPLES_PATH
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def score_rows(bundle, model_rows):
    # Frozen model plus frozen Platt calibration. Same code as
    # the final test script, so serving matches training.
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


def decide_run(probs, unusual, peer_missing, thresholds):
    # Walk the checkpoints in order for one run. Returns a list
    # of (checkpoint, decision) up to and including a Kill.
    # Unusual or peer missing runs can never be advised Kill.
    decisions = []
    blocked = (unusual == 1) or (peer_missing == 1)
    for cp in CHECKPOINTS:
        kill_t, check_t = thresholds[cp]
        p = probs[cp]
        if blocked:
            decision = "Check" if p <= check_t else "Continue"
        elif p <= kill_t:
            decision = "Kill"
        elif p <= check_t:
            decision = "Check"
        else:
            decision = "Continue"
        decisions.append((cp, decision))
        if decision == "Kill":
            break
    return decisions


def chance_words(prob):
    # Turn a probability into everyday words.
    pct = prob * 100.0
    if pct >= 50:
        return f"{pct:.0f} percent. Better than a coin flip."
    if pct >= 20:
        return f"{pct:.0f} percent. A real chance, not a sure thing."
    if pct >= 5:
        return (f"{pct:.0f} percent. Roughly {round(pct)} in 100 "
                f"runs like this end up among the best.")
    return (f"{pct:.1f} percent. Only about {max(1, round(pct))} "
            f"in 100 runs like this end up among the best.")


def reason_lines(row, prob, kill_t, check_t):
    # Short plain lines for why the score sits where it sits.
    peer_pct = float(row["peer_percentile"]) * 100.0
    acc = float(row["val_accuracy_percent"])
    gap = float(row["gap_to_median_peer_percent"])
    slope = float(row["val_slope_recent"])
    lines = [
        f"Score so far: {acc:.1f} percent correct on held out data.",
        f"Standing: ahead of {peer_pct:.0f} percent of the other runs "
        f"on the same task ({gap:+.1f} points against the middle run).",
        "Direction: still improving."
        if slope > 0 else "Direction: flat or falling lately.",
        f"The guard stops a run at this point when its chance of a "
        f"top finish falls to {kill_t * 100:.1f} percent or less, and "
        f"asks for a check at {check_t * 100:.1f} percent or less.",
    ]
    return lines


def main():
    # Streamlit interface. Runs only under streamlit run.
    import streamlit as st

    st.set_page_config(page_title="Training Run Kill Guard", layout="centered")
    st.title("Training Run Kill Guard")
    st.write(
        "Training a model takes time and money, and many runs are "
        "clearly going nowhere long before they finish. This guard "
        "looks at a run early and gives one of three pieces of "
        "advice: let it continue, have a person check it, or stop "
        "it and save the remaining time. The advice is only "
        "advice. The engineer always makes the final call.")
    st.write("Try it: pick an example run on the left, and pick "
             "how far it has trained. The advice updates at once.")

    @st.cache_resource
    def cached_bundle():
        # Load the frozen bundle once, not on every click.
        return load_bundle()

    @st.cache_data
    def cached_rows_and_scores():
        # Score every example run once, then reuse the scores.
        # Without this, each click rescores all 168,000 rows and
        # the page looks frozen for many seconds.
        bundle_inner, _ = load_bundle()
        rows_inner = load_feature_rows()
        return rows_inner, score_rows(bundle_inner, rows_inner)

    bundle, thresholds = cached_bundle()
    rows, prob_by_key = cached_rows_and_scores()
    by_run = {}
    for r in rows:
        by_run.setdefault((r["dataset"], int(r["config_id"])), {})[int(r["checkpoint_epoch"])] = r

    st.sidebar.header("Pick a run")
    datasets = sorted({k[0] for k in by_run})
    dataset = st.sidebar.selectbox("Task (dataset)", datasets)
    config_ids = sorted(k[1] for k in by_run if k[0] == dataset)
    config_id = st.sidebar.selectbox(
        "Run number", config_ids,
        help="Each number is one training run with one set of settings.")
    checkpoint_label = st.sidebar.radio(
        "How far has it trained?", [CHECKPOINT_LABELS[cp] for cp in CHECKPOINTS])
    checkpoint = next(cp for cp in CHECKPOINTS
                      if CHECKPOINT_LABELS[cp] == checkpoint_label)
    gpu_cost = st.sidebar.number_input(
        "Your GPU price, dollars per hour", min_value=0.0,
        value=3.0, step=0.5,
        help="Used only to turn saved time into saved money.")

    key = (dataset, config_id)
    run_rows = by_run[key]
    probs = prob_by_key[key]
    first = run_rows[CHECKPOINTS[0]]
    unusual = int(first["unusual_flag"])
    peer_missing = max(int(run_rows[cp]["peer_missing_flag"]) for cp in CHECKPOINTS)
    decisions = decide_run(probs, unusual, peer_missing, thresholds)
    decision_by_cp = dict(decisions)
    killed_at = next((cp for cp, d in decisions if d == "Kill"), None)

    if killed_at is not None and killed_at < checkpoint:
        advice = "Kill"
        note = f"The guard already advised stopping at epoch {killed_at}."
    else:
        advice = decision_by_cp[checkpoint]
        note = ""
    icon, advice_word, advice_line = ADVICE_STYLE[advice]
    st.header(f"{icon} Advice: {advice_word}")
    st.write(advice_line)
    if note:
        st.write(note)

    row = run_rows[checkpoint]
    prob = probs[checkpoint]
    kill_t, check_t = thresholds[checkpoint]
    st.subheader("Chance this run ends up among the best")
    st.progress(min(max(prob, 0.0), 1.0))
    st.write(chance_words(prob))

    st.subheader("Why")
    for line in reason_lines(row, prob, kill_t, check_t):
        st.write(f"- {line}")
    if unusual == 1:
        st.warning("Careful: this run looks very different from the "
                   "typical run on this task, so the guard never advises "
                   "stopping it. It asks for a check instead.")
    if peer_missing == 1:
        st.warning("Some comparison data for this run is missing, so "
                   "the guard asks for a check instead of advising a "
                   "stop.")

    if advice == "Kill":
        stop_cp = killed_at if killed_at is not None else checkpoint
        spe = float(run_rows[stop_cp]["seconds_per_epoch"])
        saved_epochs = TOTAL_EPOCHS - stop_cp
        saved_hours = spe * saved_epochs / 3600.0
        st.subheader("What stopping saves")
        col1, col2, col3 = st.columns(3)
        col1.metric("Training steps saved", f"{saved_epochs} of {TOTAL_EPOCHS}")
        col2.metric("GPU time saved", f"{saved_hours:.2f} hours")
        if gpu_cost > 0:
            col3.metric("Money saved", f"${saved_hours * gpu_cost:.2f}")
        st.write("These numbers are for this one run, at the price "
                 "you entered.")

    st.divider()
    st.subheader("How well does the guard work?")
    st.write(
        "Before release, the guard was tested once on 14,000 runs "
        "from 7 tasks it had never seen during training. It saved "
        "37 percent of all training steps and 35 percent of the "
        "training time, while wrongly stopping only 3.3 percent of "
        "the good runs. The test verdict was PASS. Its weakest "
        "task still lost 11 percent of good runs, and on one task "
        "it stopped that task's single best run, losing half a "
        "point there. Both facts stay on the record.")
    with st.expander("Technical details"):
        st.write(f"Model version {VERSION_ID}. Advice lines by "
                 f"checkpoint: "
                 + "; ".join(f"epoch {cp}: stop at or below "
                             f"{thresholds[cp][0] * 100:.1f} percent, "
                             f"check at or below "
                             f"{thresholds[cp][1] * 100:.1f} percent"
                             for cp in CHECKPOINTS)
                 + ". Demo limit: example runs use prepared feature "
                   "rows; the app does not rebuild features from raw "
                   "curves and logs nothing.")


if __name__ == "__main__":
    main()
