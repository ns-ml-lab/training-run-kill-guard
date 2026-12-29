# Step 6: Feature Engineering

A feature is a fact the model may use at the checkpoint.
Checkpoints are epochs 5, 10, and 15 of 50.
Only facts known by the checkpoint may enter.
EDA hypothesis log rows trace each feature family.
EDA results are not run yet, so finding rows stay Unknown to fill.
Negative findings block feature families.

## Feature families

Curve:
Validation accuracy level and train loss level.
Slope from epoch 1 to checkpoint and last 3 epochs.
Best validation accuracy so far.
Epochs since best.
Train and validation gap.
Learning rate schedule state.

Peer:
Peer means other runs on the same dataset at the same checkpoint.
Rank percentile inside peers.
Gap to median peer and gap to best peer.
Peer count.
Peer missing flag.
Peer missing must lead to Check or a safer variant.

Config:
Values known at run start only.
Log transform for positive scale values where the range is wide.
Category encoding fit inside training folds only.

Runtime:
Runtime so far and runtime per epoch.
Money is not a feature. Money comes from engineer given cost per hour.

Checkpoint:
Checkpoint fraction as a feature in the pooled form.
Per checkpoint models are the rival form.

Unusual dataset:
Level, slope, runtime, config range, and peer count signs.
These are Check routing facts, not silent Kill features.

## Banned

Future epochs.
Final score except as label.
Test metrics.
Locked test facts.
Dataset identity as a feature.

## Fitting rules

Encoding, scaling, fill values, and feature selection fit inside training folds only.
Same feature schema for development, locked test, and app.
Missing values keep a missing flag.

## Ablation order

Curve only.
Curve plus peer.
Curve plus peer plus config.
Curve plus peer plus config plus runtime.
Judge at equal saved budget or equal false kill.
Worst dataset false kill is reported for every form.

## Gate

No future data.
No locked test use.
Peer missing form named.
Dataset identity rule named.
Hypothesis log trace complete or Unknown marked.
