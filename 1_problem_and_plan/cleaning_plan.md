# Cleaning plan

## Schema

One unit is one training run on one dataset.
Use epochs 1 to 50.
Exclude epoch 0 and epoch 51.
Curves are train accuracy, validation accuracy, train loss, validation loss, learning rate, and runtime.
Run config must be known at start.
Test metrics are not features.

## Units

Accuracy is in percent units.
Best score lost is reported in percentage points.
Runtime is in seconds.
Learning rate is handled on log scale when used as a feature.

## Missing and invalid values

Final validation score missing count is 0.
Infinity train loss count is 4.
Mark Infinity as missing, count it, and keep the run.
Missing feature fill values are learned inside training datasets only.
Add a missing flag where fill is used.
Stop if final label is missing or runtime does not increase.

## Duplicates and outliers

Count duplicate run IDs.
Do not delete duplicates blindly.
No clipping before exploratory evidence.
Flag extreme loss or runtime, do not remove silently.
Slow starter runs are real signal, not a deletion reason.

## Encoding and scaling

Tree models can use numeric config values directly.
Logistic scaling is fit inside training datasets only.
Category encoding is fit inside training datasets only.
Unknown category gets a safe value.
Same cleaning pipeline is used for development, locked test, and app input.

## Leakage boundary

Future epochs are banned.
Final score is label only.
Peer features use same checkpoint peer curves only.
Cleaning rules are never fit on outer fold or locked test.

## Report

Report rows before and after.
Report every change count.
Report removed rows with reason, if any.
Gate: counts explained, pipeline repeatable, no test learning.
