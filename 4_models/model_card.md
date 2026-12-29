# Model Card: kill-guard-logistic-v1

## What it is

A logistic regression model with Platt calibration that
scores a training run's chance of finishing among the best
10 percent on its dataset, at epochs 5, 10, and 15 of 50.
Decision thresholds turn the score into Continue, Check,
or Kill advice. Only the epoch 15 threshold can advise
Kill; earlier checkpoints advise Check or Continue.

## Where to get it

The frozen bundle ships as the asset of GitHub Release
v1.0 (`winner_bundle.joblib`). Place it in `4_model/` to
run the demo and the scripts. Bundles are not kept in Git.

## Training data

LCBench light file (CC BY 4.0, Zimmer, Lindauer, and
Hutter), 28 development datasets, 56,000 runs. Split by
dataset. Features: the run's early curve, its standing
against peer runs on the same dataset, its configuration,
and its runtime.

## Locked test performance

Tested once, frozen first, on 14,000 runs from 7 unseen
datasets: saved 37.26 percent of epochs, 34.54 percent of
runtime, false kill 3.29 percent, Check 11.11 percent,
log loss 0.1998, calibration error 0.0185. Worst dataset
false kill 11 percent (shuttle). One dataset (adult) lost
its single best run by 0.55 points.

## Limits

Proof covers tabular MLP runs from one benchmark only.
The bundle's lowest possible score is 0.027. A Kill advice
needs peer context; without it, the guard advises Check.
