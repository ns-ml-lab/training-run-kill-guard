# Split plan

## Real use

Engineer starts a sweep on a new dataset or task.
Guard sees early curves only.
Guard must work without final scores.

## Split rule

Split by dataset.
Never split by run only.
Development datasets: 28.
Locked test datasets: 7.
Locked test datasets are kc1, adult, fabert, shuttle, Fashion-MNIST, covertype, and numerai28.6.
Locked test stays untouched until final test.

## Development proof

Use 4 outer folds.
Each outer fold trains on 21 datasets.
Each outer fold tests on 7 unseen datasets.
Inner folds inside training datasets choose tuning, calibration, and thresholds.
Outer fold never chooses settings.

## Leakage boundary

Features use checkpoint history only.
Future epochs are banned.
Test metrics are banned as features.
Final label is used only as training target and scoring label.
Peer features use same checkpoint peer curves only.
Encoding, scaling, calibration, and thresholds fit inside training datasets only.

## Counts

Development runs: 56,000.
Locked test runs: 14,000.
Development checkpoint rows: 168,000.
Good run rate is exactly 10 percent per dataset.

## Report rule

Report pooled result and worst dataset result.
Report saved epochs, saved runtime, good runs killed, Check share, best score lost, and calibration error.
Peer missing use needs a safer Check rule or peer missing variant.
