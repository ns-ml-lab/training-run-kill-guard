# Project Question

## Simple problem

An engineer starts many training runs.
Many runs are weak.
All runs keep using GPU time.
Training Run Kill Guard watches early training.
It advises Continue, Check, or Kill.
The engineer makes the final decision.

## Problem type

Binary classification with calibrated risk.
The model estimates the chance that a run will become good.
A decision rule turns that chance into Continue, Check, or Kill advice.
Decision cost matters, so plain accuracy is not enough.

## User and decision

User: ML engineer running a training sweep.
Decision time: early checkpoints at 10, 20, and 30 percent of planned training budget.
In the LCBench proof, checkpoints are epochs 5, 10, and 15 of 50.
The app may accept a log and map it to the nearest supported checkpoint.
The guard advises. The engineer decides.

## Input

Training log up to the checkpoint only.
Train and validation curve.
Learning rate.
Runtime per epoch.
Peer runs at the same checkpoint, if available.
Run config and dataset context, if available.
No future epochs.
No test metrics.

If peer context is missing, the guard must say Check or use a safer peer missing variant.
If the dataset pattern looks unusual compared with training datasets, the guard must say Check more.
It must not Kill with false confidence.

## Output

Continue, Check, or Kill advice.
Good run chance.
Kill risk in plain words.
Expected runtime saved.
Money saved only if the engineer gives cost per hour.
Simple reason for the advice.
Unusual dataset warning when needed.

## Label

Good run means final validation score in the exact top 10 percent on the same dataset.
Reason: a sweep goal is to keep runs that could be selected.

## Proof

Saved epoch share.
Saved runtime share.
Good runs killed.
Best final score lost.
Check burden.
Calibration error.
Worst dataset false kill.

Pilot pass direction:
Save at least 40 percent of epochs.
Kill good runs at or below 5 percent pooled.
Lose best final score by at most 0.5 percentage points.
Keep Check share at or below 30 percent.
Beat the best valid simple rival by at least 5 percentage points saved.
Keep calibration error at or below 0.05.
Report worst dataset false kill. Do not hide it in the average.

## Rivals

Fixed epoch discard.
Median peer rule.
Patience early stopping.
Successive halving discard.
Simple curve extrapolation.

Guard and rivals get the same tuning budget.
Calibration and thresholds are chosen inside training datasets only.
Locked test stays untouched until final test.

## Cost rule

Kill advice must balance saved runtime against the risk of losing a good run.
Runtime saved is reported first.
Dollar saving is shown only from engineer given cost per hour.
No fake GPU money claim.

## Out of scope

No automatic killing.
No claim of proof on large image or language model runs yet.
No replacement of engineer judgment.
No platform pile. The product stays a guard.

## Benefit

Save GPU time.
Save money when cost is known.
Protect good slow runs.
Make the stop decision clear and honest.
