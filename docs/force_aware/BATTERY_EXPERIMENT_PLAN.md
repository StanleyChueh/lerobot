# First battery policy experiment — Gate 2B

**NO-GO for live execution or action modification now. GO for offline evidence collection design and replay.** No controller has been added. This experiment targets the insertion stage of the existing 50-episode real task; it does not retrain SmolVLA or prioritize Pringles.

## Matched policy/controller comparison

| Arm | Frozen components | Experimental difference |
|---|---|---|
| A | Exact original SmolVLA weights, images/language/state16, normalization/processors, action16 interface and original validated controller | None; original behavior |
| B | The SAME checkpoint and all observation/processing/action settings from A | A separately validated contact-aware controller may react to a validated contact signal |

First establish the checkpoint/run identity in `BATTERY_BASELINE_AUDIT.md`. Pin code, policy/processor hashes, camera order/resize, normalizer tensors, task text, action interpretation/units/order, command-rate/chunk-refresh settings, resets, speed limits and original safety guards. Do not add contact features to the VLA, switch checkpoints or change the action interface in this comparison.

B's later controller must have an explicit bounded state machine for detection, cautious pause/withdrawal, reassessment, retry and stop. Hardware owners must validate correction direction and bounds, frame transforms, limit precedence and stale-signal fallback. Design review and replay are permitted here; **no live policy-action override is implemented**. A sham controller with the same software/timing path but zero intervention is a useful extra control. If intervention changes effective policy refresh rate, separately match or report that confound.

## Staged gates

1. Resolve baseline and independent phase/outcome evidence. Validate original baseline execution parity before interpreting any improvement.
2. Collect approved synchronized free-motion/static-hold and labelled battery-contact recordings, with hardware owners. Validate `openarm_telemetry/1` freshness, command visibility, missingness and clock mapping. Existing 50 demos have no such sidecars.
3. Evaluate detectors A/B/C on session-disjoint labels, matched no-contact poses and unseen alignment states. Resolve calibration/comparability for effort models. Freeze detector/threshold using validation data only. Report false alarms, misses and abstentions.
4. Measure whether detection arrives in time, then validate a controller offline and in the hardware team's approved safety process. Shadow logging must produce no action change. Retained labels, detector outputs and policy outputs are distinct artifacts.
5. Only after these gates, run a preregistered paired A/B evaluation. This phase authorizes none of those physical operations.

## Is the signal early enough?

Use independently timestamped first contact `t_contact` with uncertainty ±δ and a measured last useful correction time `t_deadline` (before irreversible jam, damage/protection condition or loss of correction authority). A visible touch in a 30 Hz video bounds an interval; it does not supply exact onset time. Synchronized force/contact instrumentation is preferable.

Log hardware-read start, state age/freshness, snapshot reference and completion, feature-window end, detector start/end, trigger time, command dispatch, command acknowledgement/receipt where observable, and physical correction onset. Schema row k becomes available after `t + snapshot_s`; its command history precedes the action being predicted. Read a future row only for offline command validation. Camera/network/controller timings need additional logs.

Compute per event:

```
reaction completion = detection availability + decision/transport/actuation delay
usable margin = earliest plausible deadline - latest plausible reaction completion
```

Use conservative clock uncertainty and p95/p99 delay bounds, including queueing and missed ticks. Useful correction requires positive margin under a hardware-approved safety margin; current data cannot establish that inequality. A 30 Hz sample adds up to a tick of wait, plus state age and computation. A causal temporal model need not wait for future samples, but its signal onset may still be delayed. Replay 1/2/3-frame score delays and test how much event coverage retains positive margin. Shifting a trace measures timing sensitivity, not actual closed-loop recovery success.

Reject the pathway if the signal is consistently too late or false alarms during contact-free task poses exceed the preregistered tolerance. A detector that predicts phase early from position without detecting contact is not a useful resistance sensor.

## Starts, outcomes and analysis

Freeze a physical start manifest outside the training demonstrations: robot joints, verified grasp/right-arm possession, battery pose in gripper, holder pose, approach offset/orientation, clearance, lighting and reset tolerance. Use identical starts for paired A/B trials, randomizing arm order within each start block. Preserve object/holder identity and normalizer. A full-task block includes grasp/transfer failures; an insertion-only block starts from an independently verified pre-insertion condition. Report both; do not silently condition away upstream failures.

A reasonable first pilot is 30 matched starts × two controller arms, with a fixed frozen checkpoint. No invented training-seed factor is needed because weights are unchanged. Repeat across collection sessions to expose variability; determine confirmatory sample size using paired discordance and the practical effect target before claiming benefit. Pilot selection requires a fresh confirmatory set. Freeze timeout, retry budget, stop rules, blind adjudication and primary endpoint before running.

Primary insertion endpoint: battery seated to independently defined depth/tolerance, retained after release/withdrawal, and electrical continuity if required by the task. Use measured depth/fixture sensor or reviewed calibrated views; detector output cannot certify its own success. Full-task success additionally requires correct pickup and handover within the fixed time budget. Independent secondary measures: first-pass seating, retries, time to seating, drop/slip, aborted approach, recovery success, and phase-specific failure counts with UNKNOWN retained.

Safety endpoints: protective stops, overcurrent/temperature, collisions, holder/battery damage, drops and operator intervention per attempted trial. Record measured peak force only with calibrated reference data. Hardware owners set numerical current/force/velocity/displacement/energy limits and reaction/abort conditions. The detector never disables existing limits, and missing/stale/faulted telemetry must not trigger an unvalidated corrective motion.

Report paired success risk difference and confidence interval, McNemar discordance, per-start/phase outcomes, session-block bootstrap and latency/abstention distributions. Use all attempted trials in the denominator. Preregister a meaningful benefit (proposed +10 percentage points) and no increase in serious safety events. A small/wide-interval pilot is inconclusive, not proof that all force feedback fails.

## Outstanding dependencies and decision

- Exact original battery checkpoint, training config/processors and evaluation videos/trial logs: **UNKNOWN**.
- Real synchronized telemetry, event labels, motor calibration/effort comparability and safety/clock validation: **not supplied**.
- Independent seating criterion, matched physical starts, detector thresholds and safe correction envelope: **not established**.
- Current scope: offline adapter and baseline implementations, real-format mocks, tests and experiment design only.

**GO offline. NO-GO for physical contact accuracy claims, controller deployment or live action changes.** No GPU training, hardware connection, model deployment or result upload was performed.
