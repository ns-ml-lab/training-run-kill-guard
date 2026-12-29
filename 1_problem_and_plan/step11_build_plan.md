# Step 11 Build Plan: Demo App

Status: Step 10 verdict is PASS, so the launch gate in the
deployment plan is open. This document is the concrete build
plan for the demo app. Nothing is built until this plan is
approved.

## What the app is

A Streamlit app in `public-github/demo/`. An engineer opens
it, picks one example training run and a checkpoint, and gets
the frozen guard's advice for that run: Continue, Check, or
Kill. Kill is advice only. The engineer owns the decision,
and that line stays on screen.

## Inputs

- Dataset and run picker, from prepared development example
  runs (the feature rows already built by Step 6). The demo
  scores real feature rows with the real frozen bundle. It
  does not rebuild features from raw curves; that limit is
  stated on the app page.
- Checkpoint picker: epoch 5, 10, or 15 of 50.
- GPU cost per hour, entered by the engineer. Money figures
  appear only when a cost is entered, and are labelled as
  computed from that price.

## Outputs, for the chosen run at the chosen checkpoint

- Advice: Continue, Check, or Kill, from the frozen bundle
  thresholds, applied in checkpoint order up to the chosen
  checkpoint.
- Good run chance, as a percent, from the calibrated score.
- Kill risk, stated in plain words tied to the advice.
- If the advice is Kill: epochs saved and runtime saved by
  stopping at that checkpoint, and money saved at the
  entered GPU price.
- A simple reason in plain words: where the run stands
  against its peers, its recent slope, and its score against
  the kill and check lines.
- Unusual warning when the run's unusual flag is set, and a
  Check route when peer context is missing. Unusual or peer
  missing runs are never advised Kill, matching training.

## Locked test panel

A fixed panel shows the Step 10 locked test results:
saved 37.26 percent of epochs, runtime saved 34.54 percent,
false kill 3.29 percent, worst dataset 11 percent (shuttle),
Check 11.11 percent, verdict PASS, and the honest footnote:
one locked dataset (adult) lost its best run by 0.55 points.
No development headline numbers are shown as product claims.

## Version and parity

- The bundle is served under one version id:
  `kill-guard-logistic-v1`, shown in the app footer with the
  frozen thresholds.
- Parity test script `17_check_app_parity.py`: loads the
  app's scoring function and the final test script's scoring
  on the same development rows and requires identical
  probabilities, then requires the app's single run advice to
  match the batch replay decisions at the frozen thresholds
  on all development runs. The app is not released until the
  parity test passes.

## Files

- `demo/app.py`: the Streamlit app.
- `demo/README_demo.md`: how to run it, inputs, outputs,
  limits.
- `3_code/17_check_app_parity.py`: the parity test.
- `requirements.txt`: streamlit added, versions pinned to
  the ones already used by the project where they overlap.

## Out of scope for this build

- No GitHub push, no public deployment, no resume changes.
  Those are separate approvals.
- No manual raw curve entry. Example runs only, stated
  plainly in the app.
- No retraining, no threshold changes. The bundle is frozen.
- Step 12 monitoring is a separate plan: the app logs
  nothing in this build, and the README says so.

## Release steps

1. Build `app.py` and the parity test.
2. Review both for errors and accuracy.
3. Write to the project folder after double confirmation.
4. Run the parity test. It must pass before the app is
   called ready.
5. Run the app locally once and check the three advices
   render: one Continue, one Check, one Kill example.
