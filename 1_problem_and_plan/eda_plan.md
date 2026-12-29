# Step 5: Exploratory Data Analysis

EDA means looking before building.
Development data only: 28 datasets, 56,000 runs, 168,000 checkpoint rows.
Locked test: 7 datasets, untouched.
No model, feature, or threshold is tuned from EDA plots.
Every plot and table shows sample size.
Every rate shows count and denominator.

## 1. Target
Table by dataset: runs, good runs, good rate, final accuracy min, quartiles, median, max.
Plot: final accuracy spread by dataset.
Count label ties at the exact top 10 percent line.
Decision: if ties are common, keep exact count rule and report tie risk.

## 2. Curves
At epochs 5, 10, 15, and 50, table validation accuracy and train loss quartiles by good and not good.
Plot median curve and quartile band by good and not good.
Slope from epoch 1 to checkpoint and last 3 epochs.
Best epoch so far and epochs since best.
Slow starter: bottom half at epoch 5, good at final.
Fast starter: top half at epoch 5, not good at final.
Count and rate each by dataset.
Train and validation gap at checkpoint.
Learning rate schedule shape counts.

## 3. Peers
Peer means other runs on same dataset at same checkpoint.
Rank percentile, gap to median peer, gap to best peer.
Table good rate by peer rank decile at each checkpoint.
Peer missing rate.
Decision: peer missing must lead to Check or safer variant in later steps.

## 4. Dataset shift
By dataset: curve level, slope, runtime per epoch, config ranges, final spread, slow starter rate.
Plot dataset medians with quartiles, sorted.
Flag unusual signs: level outside development quartiles, slope sign change, runtime outlier, config outside development range, peer count low.
These signs are candidates for Check guardrail, not locked thresholds.

## 5. Difficulty and rivals
Overlap plots for checkpoint accuracy, slope, peer rank, config, runtime by good and not good.
Simple signal table: good rate by decile for each candidate fact.
Rival signal: fixed epoch, median peer, patience style facts.
Negative findings stay: facts with weak or reversed signal are named.

## 6. Quality and leakage
Missing, infinity, duplicate, constant, and extreme counts by field and dataset.
Banned fields named: future epochs, final score except label, test metrics, locked test facts.
Allowed fields named: config known at start, curve up to checkpoint, runtime up to checkpoint, peers up to checkpoint.

## 7. Hypothesis log
Columns: finding, evidence count, Step 6 feature idea, Step 7 candidate or rival, risk, keep or drop.
One row per finding, including negative findings.
No feature enters Step 6 without a log row or a named reason.

## Gate
Target understood, ties counted, leakage named, locked test untouched.
Slow and fast starters counted.
Dataset shift signs measured.
Peer missing behavior named.
Hypothesis log complete.
