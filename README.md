# Training Run Kill Guard

A guard that watches a training run early and advises the
engineer: Continue, Check, or Kill. Kill is advice only. The
engineer owns the decision.

## The problem

A training sweep starts hundreds or thousands of runs. Most
of them are never going to finish well, but they burn the
full training budget anyway, because nobody can tell early
which ones are hopeless. Engineers guess, or they wait.

## What the guard does

At epochs 5, 10, and 15 of a 50 epoch run, the guard scores
the run's chance of finishing among the best 10 percent on
its task. The score comes from a model trained on 56,000
historical runs. If the chance is very low, the guard
advises Kill and states the expected saving. If the run is
doubtful, or its shape is unusual, or its peer context is
missing, the guard advises Check. Otherwise, Continue.

## Locked test result

The guard was frozen, then tested once on 14,000 runs from
7 datasets it never trained on (LCBench, split by dataset):

- Saved 37.26 percent of all training epochs
- Saved 34.54 percent of total runtime
- Wrongly stopped 3.29 percent of good runs (limit: 5)
- Check share 11.11 percent
- Best score lost, pooled: 0
- Calibration error 0.0185, log loss 0.1998
- Verdict against the preset pass mark: PASS

The blind rival (stop the bottom half of runs at epoch 10)
saved 40.00 percent but wrongly stopped 6.93 percent of
good runs, failing the safety limit.

Honest limits: the worst locked dataset (shuttle) lost
11 percent of its good runs, and one locked dataset
(adult) lost its single best run, by 0.55 points. All
proof is on tabular MLP training runs from LCBench.
Nothing is proven for image or language model training.

## What carries the signal

Ablations on development data, same procedure each time:

| Features | Saved | False kill | Log loss |
| --- | --- | --- | --- |
| Curve only | 1.6% | 1.18% | 0.309 |
| Plus peer standing | 37.8% | 3.98% | 0.214 |
| Plus run settings | 41.8% | 3.86% | 0.206 |
| Plus runtime | 40.7% | 2.91% | 0.213 |

A run's own curve is nearly useless this early. Judging the
run against its peers on the same task is what works.

## Demo

Live demo: https://training-run-kill-guard.streamlit.app

Or run it locally:

```
streamlit run demo/app.py
```

Pick an example run and a checkpoint and see the advice,
the chance, the reason, and the saving. See
`demo/README_demo.md`. Serving parity with training is
checked by `3_code/17_check_app_parity.py`.

## Layout

- `1_problem_and_plan/`: the plan for every step, 1 to 12
- `2_data/`: data notes and the split manifest (raw data
  is not included)
- `3_code/`: numbered scripts in pipeline order
- `4_models/`: the model card. The frozen bundle ships as
  a Release asset; place it in `4_model/` to run
- `5_results/`: tables, figures, and the final report
- `demo/`: the Streamlit demo app

## Data and licence

Data: LCBench light file, CC BY 4.0, by Zimmer, Lindauer,
and Hutter. DOI 10.6084/m9.figshare.11662422.v1. Raw data
is not redistributed here.
