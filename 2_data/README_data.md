# Data

## Source

LCBench light training logs.
File used locally: data_2k_lw.zip.
Primary record: https://figshare.com/articles/dataset/data_2k_lw_zip/11662422/1
Licence: CC BY 4.0.
Attribution: Zimmer, Lindauer, and Hutter.

Raw data is not included in this repository.
Raw logs are not republished here.
Download the data from the primary record if you want to reproduce the work.

## Size

Zip size checked locally: 339,058,687 bytes.
JSON inside zip: 974,453,809 bytes.
Datasets: 35.
Runs: 70,000.
Runs per dataset: 2,000.
Epochs used: 1 to 50.
Epoch 0 and epoch 51 are excluded.

## Unit and label

One unit is one training run on one dataset.
Checkpoint rows use epochs 5, 10, and 15.
Label uses final validation score at epoch 50.
Good run means final validation score in the exact top 10 percent on the same dataset.

## Fields allowed

Train curve up to checkpoint.
Validation curve up to checkpoint.
Learning rate up to checkpoint.
Runtime up to checkpoint.
Run config known at start.
Peer runs at the same checkpoint, if available.

Future epochs are not used.
Test metrics are not used as features.

## Quality checks

Final validation score missing count: 0.
Runtime increases in every run.
Infinity train loss values found: 4.
Those values are marked missing and counted.
Accuracy values are in percent units.

## Coverage limit

Runs are MLP models on tabular datasets.
This is not proof on large image runs.
This is not proof on language model runs.
Peer context is available in this proof.
Peer missing use needs a safer Check rule or peer missing variant.

## Compute

Proof uses CPU replay of logged runs.
No GPU training is needed for the proof.
Streaming parse avoids loading the full JSON at once.
