# Offline contact baselines — Gate 2B

**Implemented and pipeline-tested on mocks; physical performance UNKNOWN.** All models are in [contact.py](../../tools/force_aware/contact.py), outside production training/control. No classifier accuracy, force error or physical latency is reported from synthetic data.

## A — state and velocity

`StateVelocityDetector` fits a regularized logistic regression on named joint q/dq, standardized using valid rows from training sessions only. `position_only=True` is the q-only memorization control. It uses no effort, future command or task-phase label as a feature. Both classes must occur in the training labels; probabilities on invalid rows remain NaN. This intentionally simple model tests how much contact classification can be explained by pose/motion alone.

## B — simple physical effort residual

`EffortResidualDetector` estimates, for each motor,

```
tau_expected(q,dq) = b + a*sin(q) + c*cos(q) + v*dq + f*tanh(dq/0.02)
r = tau_reported - tau_expected
```

Fit the five coefficients with ridge regression using only independently labelled **contact-free training rows**. Sin/cos terms approximate local gravity and zero offsets; the velocity terms approximate viscous and smoothed Coulomb friction. This is a quasi-static proxy, not an identified multibody model. Motor angles differ from URDF angles; joint coupling, inertia, payload changes, temperature, backlash and hysteresis can dominate its error. The default eligible speed bound is 0.5 rad/s, a configurable offline restriction, not a hardware safety limit. No acceleration or centered/future derivative is used.

Score the maximum absolute residual standardized by contact-free training noise over arm joints, excluding J8 squeeze. The numerical noise floor prevents division by zero; it is not a measured sensitivity limit. Fit a detection threshold using validation sessions only after calibration permits transfer. Evaluate per-arm and per-phase scores in the real study; the initial implementation returns an aggregate score.

`command_effort_diagnostic` separately computes

```
tau_reported - [cmd_kp*(cmd_q-q) + cmd_kd*(cmd_dq-dq) + cmd_tau]
```

using **row k's preceding command**. It checks motor-law agreement, not external torque. Contact may cause the commanded motor effort itself; subtracting that law can remove the contact signal. Never describe its residual as ground-truth force.

When `torque_calibration=null`, the consumer limits effort statistics/models to their original session and rejects transfer. Thus B's real cross-session comparison is blocked today. A matching non-null calibration record and motor/gain/decode configuration is required to unlock it; metadata equality does not itself validate physical calibration. No end-effector force in Newtons is computed.

## C — small causal temporal classifier

`CausalContactClassifier` has two Conv1d layers (kernel 5, 16 hidden channels), ReLU and a one-channel readout. Left padding gives a **nine-sample past/current receptive field**. At 30 Hz this spans ~267 ms, compared with the shorter span of nine samples at 60 Hz; no OpenArm sample-rate equivalence to NeuralActuator is assumed. A 48-channel q/dq/tau input yields 5169 trainable parameters. Added preceding-command features are an optional separately declared ablation.

`causal_windows` applies frozen train statistics, returns only full valid past-to-current windows, and rejects windows with gaps beyond the configured 60 ms default. Call it per mapped episode; do not concatenate sessions or episodes. Invoke the model on each window and use its final logit. Direct whole-episode forward is a low-level test interface; only full-window outputs are eligible for scored comparisons. No recurrent hidden state carries between episodes. Input NaN is rejected rather than imputed as zero.

Synthetic tests exercise forward shape, backward gradients, causal future perturbations, deterministic repeated forward and data plumbing. There is no GPU training, trained physical contact model or released weight artifact.

## Independent labels and partitions required

Collect synchronized contact/free-motion reference events, preferably fixture F/T, instrumented holder or calibrated contact switch. Clear video may supply coarse contact intervals, but cannot validate subframe timing or occluded resistance. Record reference timestamp, clock synchronization/error bound, force frame/sign if relevant, phase, contact point, confidence, annotators and uncertainty intervals. Include holder contact, incidental gripper/body contact, grasp force and free motion as distinct events. A threshold on the same motor effort used as input is **not independent ground truth**.

Split entire collection sessions before fitting physical coefficients, statistics, thresholds, architecture selection or windows. Use training, validation and untouched test sessions with different collection days and holder/battery poses. Add a held-out pose/orientation/clearance test. Duplicate recordings and near-identical trajectories must not cross splits. Freeze session manifests and label revision hashes. The current simple label API requires binary labels for all supplied episode frames; uncertain frames need reviewed fully labelled segments, separate episode identifiers and correct mapping, not forced zero labels.

For B/C, calibration/comparability must be resolved before any pooled effort experiment. Do not use full held-out-session statistics or labels to estimate its offset/noise. If a later protocol permits an unlabeled calibration prefix, preregister and exclude that prefix from scoring; implement it separately with explicit provenance.

## Required controls and metrics

| Control | Purpose / implementation |
|---|---|
| q only vs q/dq | `position_only=True`; exposes pose memorization |
| Matched poses without contact | Repeat insertion poses/motions with clearance or fixture absent; independently verify no contact |
| Motion/load/temperature negatives | Measure friction/inertial/thermal false positives without fixture contact |
| Delayed telemetry | `delay_scores(trace,n)` for 1/2/3-frame replay delays, NaN prefix and no wrapping; re-score onset at the delayed decision time |
| Effort removed or shuffled | Compare C on q/dq to q/dq/tau and a separately constructed session-preserving shuffled-effort control; never mix labels across splits |
| Unseen alignment and task phase | Freeze starts and test pose blocks where contact can be present or absent at similar joint configurations |
| Dropout/staleness | Report eligible coverage and abstentions; no arbitrary zero-fill or future interpolation |

Report event AUPRC, precision/recall/F1 at a validation-selected threshold, false alarms per free-motion minute, onset-delay distribution, calibration/Brier score, abstention fraction and per-phase/pose results. Freeze the event matching tolerance from reference uncertainty before scoring. Bootstrap over sessions, not overlapping windows. Report latency including reference uncertainty, acquisition age, snapshot availability and inference time; no synthetic runtime is a hardware guarantee.

The [NeuralActuator reference](https://arxiv.org/abs/2607.11734v2) motivates history-dependent actuator/contact models, but its supervised force heads and validated platforms do not establish OpenArm accuracy. These small baselines must first demonstrate signal value over pose memorization and free-motion confounds.
