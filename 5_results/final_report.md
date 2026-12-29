# Final Report: Training Run Kill Guard

## Question

Can a guard, looking at a training run at epochs 5, 10, and
15 of 50, tell the engineer which runs to stop, saving a
large share of training compute while almost never stopping
a run that would have finished among the best?

## Data

LCBench light file (CC BY 4.0, Zimmer, Lindauer, and
Hutter): 70,000 training runs across 35 datasets, 2,000
runs per dataset, each with a full 50 epoch curve. A run is
labelled good when its final validation accuracy sits in
the exact top 10 percent on its own dataset (200 good runs
per dataset). The split is by dataset, never by run:
28 development datasets (56,000 runs) and 7 locked test
datasets (14,000 runs) that were not touched until the
final test.

## Method

Features come in four families: the run's own curve, its
standing against peer runs on the same dataset, its
configuration, and its runtime. Three candidate models
(logistic regression, histogram gradient boosting, random
forest) were tuned with equal budget inside 4 outer folds
grouped by dataset, scored by log loss first, then by a
decision replay inside preset safety limits: false kill at
or below 5 percent, Check at or below 30 percent, best
score lost at or below 0.5 points. Probabilities were
calibrated with Platt scaling on out of fold predictions.
Decision thresholds were chosen per checkpoint under a
stricter choice margin (false kill 2.5 percent) and a
worst dataset cap (10 percent).

The winner was logistic regression: pooled development
saved 32.85 percent of epochs at 2.96 percent false kill.

## Error analysis findings

Three findings shaped the final guard:

1. A pooled average hides weak datasets. The first winner
   wrongly stopped 39.5 percent of good runs on one
   dataset. A worst dataset cap in threshold choice fixed
   the worst of it; the final winner's worst development
   dataset sat at 20 percent.
2. Calibrated scores pile up on a floor. The frozen
   bundle's lowest possible score is 0.027, and about
   55 percent of runs sit on it. Thresholds must be chosen
   against the exact model that will serve them; scores
   from fold models did not transfer, and the dry run
   caught the mismatch before the test was opened.
3. A run's own curve is weak evidence this early. The
   ablation below shows peer standing carries the signal.

## Ablations (development, pooled)

| Features | Saved | False kill | Check | Log loss |
| --- | --- | --- | --- | --- |
| Curve only | 1.6% | 1.18% | 16.06% | 0.309 |
| Plus peer | 37.8% | 3.98% | 12.38% | 0.214 |
| Plus config | 41.8% | 3.86% | 13.07% | 0.206 |
| Plus runtime | 40.7% | 2.91% | 13.03% | 0.213 |

Runtime features add nothing to the decision. They exist
to turn a decision into time and money saved.

## Locked test (one run, frozen first)

Preset pass mark: saved at or above 20 percent, false kill
at or below 5 percent, best score lost at or below
0.5 points.

| Measure | Guard | Fixed epoch rival | No kill |
| --- | --- | --- | --- |
| Saved epochs | 37.26% | 40.00% | 0% |
| Saved runtime | 34.54% | not scored | 0% |
| False kill | 3.29% | 6.93% | 0% |
| Check | 11.11% | n/a | 0% |
| Best lost, pooled | 0 | 0 | 0 |

Guard log loss 0.1998, Brier 0.0563, calibration error
0.0185. Verdict: PASS.

Per dataset, saved ranged from 33.8 to 40.0 percent.
Worst false kill: shuttle, 11 percent. Two datasets lost
no good runs at all. One dataset, adult, lost its single
best run, by 0.55 points; the pooled best lost measure
reads 0 because it tracks only the global best score, so
the per dataset fact is reported here in plain sight.

## What this means in practice

Per 100 units of planned training compute, the guard
returns about 37, keeps about 97 of every 100 good runs,
and sends about 1 run in 9 to a person for a check. Money
figures follow from the engineer's own GPU price; at an
example price of 3 dollars per GPU hour and 10 GPU hours
per run, 1,000 runs a month costing 30,000 dollars would
save about 10,400 dollars a month at the measured runtime
saving of 34.54 percent. The example is labelled
an example, not a claim.

## Limits

- Proof covers tabular MLP runs from one benchmark.
  Nothing is proven for image, language, or very large
  training.
- The shipped bundle kills only at epoch 15. Earlier
  checkpoints route to Check or Continue, because no
  earlier kill line passed every safety cap.
- Peer context is required for a Kill advice. Where peer
  context is absent in real use, the guard must stay at
  Check; the prepared data contained no such case, so
  that route is untested on real examples.
- A killed run never reveals its final score. In
  production, false kill can only be measured on an audit
  share of stopped runs that are allowed to finish. See
  the Step 12 monitoring plan.

## Reproduce

Scripts run in numbered order in `3_code/`. The frozen
bundle is `4_model/winner_bundle.joblib`, version
kill-guard-logistic-v1. The freeze record for the locked
test is `5_results/tables/freeze_manifest.csv`. Serving
parity is checked by `3_code/17_check_app_parity.py`
(PARITY: OK, max probability difference 0, 0 decision
mismatches on 56,000 runs).
