# Step 7: Model Selection

The guard estimates good run chance at a checkpoint.
The engineer owns the final Continue, Check, or Kill decision.
No hero model is locked before Step 8 proof.

## Candidates

Logistic regression checkpoint baseline.
Histogram gradient boosting or XGBoost strong standard.
Random forest checkpoint rival.

## Form

Hybrid form first:
Pooled score model across checkpoints.
Calibration per checkpoint.
Continue, Check, and Kill thresholds per checkpoint.

Rival forms:
Pooled calibration and thresholds.
Per checkpoint models.

## Rivals

Fixed epoch discard.
Median peer rule.
Patience early stopping.
Successive halving or ASHA style discard.
Simple curve extrapolation.

## Loss and calibration

Log loss for honest good run chance.
Brier score as rival check.
Class weight as rival form, calibration rechecked.
Platt calibration when calibration data is small.
Isotonic calibration when calibration data is enough.
Calibration fits inside training datasets only.

## Advanced options

Parametric curve ensemble, PFN, probabilistic rollout, Bayesian multi fidelity, and pruner named candidate enter only by explicit selection.
Equal tuning budget is required.
PFN licence and CPU feasibility are Unknown.

## Proof rule

Judge at equal saved budget or equal false kill.
Report saved epochs, saved runtime, false kill, Check share, best score lost, calibration error, and worst dataset false kill.
Unusual dataset signs route to Check before Kill.
Peer missing routes to Check or a safer variant.

## Unknown to preset

EDA hypothesis log trace.
Guardrail numbers.
Check capacity.
Engineer cost per hour for money saved.

## Gate

Candidates and rivals named.
Loss and calibration named.
Advanced options explicit only.
Locked test untouched.
