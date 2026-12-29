# Training Run Kill Guard, Demo

A Streamlit demo of the frozen Training Run Kill Guard
(version kill-guard-logistic-v1).

Live demo: https://training-run-kill-guard.streamlit.app

The public app serves example runs from three datasets
(APSFailure, christine, phoneme) and downloads the frozen
bundle from GitHub Release v1.0 at startup. Local runs use
the full prepared table when it is present.

## Run it

From the project root:

```
streamlit run demo/app.py
```

Requires the frozen bundle at `4_model/winner_bundle.joblib`
and the prepared example rows at
`2_data/prepared/model_features.csv`.

## What it does

Pick a dataset, one example run, and a checkpoint (epoch 5,
10, or 15 of 50). The app scores that run with the frozen
bundle and shows the guard's advice: Continue, Check, or
Kill, with the good run chance, a plain reason, and, for a
Kill advice, the epochs, GPU hours, and money saved at a GPU
price you enter. Kill is advice only. The engineer owns the
decision.

Unusual runs and runs with missing peer context are never
advised Kill. They route to Check, matching training.

## Locked test result

On 14,000 runs from 7 datasets the project never trained on
(Step 10, frozen before the run): saved 37.26 percent of
epochs, runtime saved 34.54 percent, false kill 3.29
percent, Check 11.11 percent, verdict PASS. Worst dataset
false kill 11 percent (shuttle). Honest footnote: one locked
dataset (adult) lost its best run by 0.55 points.

## Limits

- Example runs use the feature rows built by Step 6. The app
  does not rebuild features from raw curves.
- The app logs nothing. Monitoring is Step 12, a separate
  plan.
- Parity with training is checked by
  `3_code/17_check_app_parity.py`. Run it after any change:

```
python 3_code/17_check_app_parity.py
```

It must print PARITY: OK.
