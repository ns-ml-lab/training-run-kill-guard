# Step 8: Training and Validation

Train and tune on development datasets only.
Inner folds choose. Outer folds estimate.
Locked test stays untouched until Step 10.

## Data

Development: 28 datasets, 56,000 runs, 168,000 checkpoint rows.
Locked test: 7 datasets, untouched.
Outer folds: 4 folds, train 21 datasets, test 7 unseen datasets.
Inner folds: grouped folds inside the 21 training datasets.
Calibration folds and threshold folds are split.
At least 3 repeats. Seeds and spread are logged.

## Candidates and forms

Logistic regression baseline.
Histogram gradient boosting or XGBoost strong standard.
Random forest rival.
Hybrid form first: pooled score model, calibration per checkpoint, thresholds per checkpoint.
Rival forms: pooled calibration and thresholds, per checkpoint models.

## Feature ablation

Curve only.
Curve plus peer.
Curve plus peer plus config.
Curve plus peer plus config plus runtime.
Judge at equal saved budget or equal false kill.
Worst dataset false kill reported for every form.

## Tuning order

Log loss first, for honest good run chance.
Brier score as rival check.
Then decision replay inside preset limits:
false kill, Check share, best score lost, worst dataset false kill.
Then most saved budget at equal safety.
Equal trials and equal compute for every candidate and rival.
Preprocessing, feature selection, calibration, thresholds, and early stopping fit inside training folds only.

## Rivals

Fixed epoch discard.
Median peer rule.
Patience early stopping.
Successive halving or ASHA style discard.
Simple curve extrapolation.
Judge rivals at equal saved budget or equal false kill.

## Winner rule

Guardrails first.
Tie goes to the simpler model.
No winner is allowed.
Best inner score is not performance.
Report train, inner, and outer loss and metrics, with repeat spread.

## Refit and freeze

After the winner locks, refit on all development data.
Calibration and thresholds come from out of fold predictions.
Fold ensemble is a rival refit form.
Never refit on locked test before Step 10.
Freeze model, features, thresholds, and code before Step 10.

## Unknown to preset

Exact trial counts, repeat count, seeds, patience, and gain margin.
Guardrail numbers.
Check capacity.
Engineer cost per hour.
EDA hypothesis log trace.

## Gate

Inner chooses, outer estimates, locked test untouched.
Equal budget for candidates and rivals.
Winner, refit, and freeze rules named.
Trial log complete.
