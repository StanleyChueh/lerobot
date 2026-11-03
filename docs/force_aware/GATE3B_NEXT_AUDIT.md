# Gate 3B: independent NEXT audit

Date: 2026-11-03. Primary task: bimanual OpenArm battery insertion.

## Repository identity and preservation

The original Gate 2B branch exists, is clean, and contains real executable work:
`/home/csl/Stanley_ws/lerobot_experiment/lerobot`, branch
`research/gate2b-battery-telemetry`, commit
`6c59507a79a06f3d425159738004c77c997f74ca`. `tools/force_aware/telemetry.py`,
`contact.py`, the committed mock and the Gate 2B audit/tests were inspected.
Nothing in that checkout was overwritten or recreated.

The supplied working directory belongs to `StanleyChueh/lerobot_openarm`, not
`StanleyChueh/lerobot`. Its head is the pre-existing Gate 3A commit
`94682a4b439cdd476c3a4d9254fe653897ddeadc`. The independent implementation is
in the separate nested Git checkout `research/gate3b_lerobot`, cloned from the
actual Gate 2B repository, branch `research/gate3b-next-reproduction`. Its parent
is exactly Gate 2B; `origin` points to `https://github.com/StanleyChueh/lerobot.git`.
No remote branch was pushed. The final feature SHA is provided in the delivery
response and can be recovered with `git rev-parse HEAD` in that checkout.

Hardware references:

- Gate 2A: `f558bc25c1e84861c69db4e67999a664cd694218`.
- Evaluation update: `8e43f494ff0155ab494afef22df666dc19085c61`.
- `telemetry.py` is byte-identical between those two commits, SHA-256
  `48c474db7e2da7f1b202706cec2a75bed70d0d482d958975a0d70a9c7de2d15b`.
- The new tests contain exact Git blobs of Gate 2A's committed mock session.
  Its embedded provenance refers to the earlier producer and a dirty generator
  checkout; this historical metadata is retained honestly. `PIN.json` pins the
  actual fixture bytes to Gate 2A. It is not relabeled as a real recording.

See [source evidence](gate3b_evidence/source_provenance.json).

## Independently checked primary sources

Official release:
[philiphan0109/factr2_next at 0df02c5b26e33911078152b6c587d6e8a160d279](https://github.com/philiphan0109/factr2_next/tree/0df02c5b26e33911078152b6c587d6e8a160d279).
The clean checkout's dataset, models, training, checkpoint, buffer, recorder,
inference, Piper driver and YAML configurations were read directly. File hashes
are recorded. Only its non-ROS scientific modules are executed in parity tests.
No Gate 3A implementation is imported or copied into this branch.

Paper: [FACTR 2, arXiv:2606.12406v1, sections 4–5 and appendix A.1](https://arxiv.org/html/2606.12406v1).
The software release and paper differ in consequential ways:

| Item | Released code at pinned SHA | Paper / OpenArm consequence |
|---|---|---|
| Features | float32 `[q, dq, q_cmd - q]` | No measured effort, future action, or acceleration in the predictor input |
| Supervision | measured effort at the window's LAST row | Free-motion reconstruction, not future torque prediction or a contact classifier |
| Recurrent model | 2-layer unidirectional LSTM, 128 hidden units, stateless per window | Hidden state resets; rolling window provides history |
| Head | 128 → 256 → output, ReLU, dropout 0.1; recurrent dropout 0.1 | One 21-input/7-output OpenArm model per arm; J8 grippers excluded |
| Other models | MLP and GRU available; stateful recurrent path explicitly unsupported | This reproduction intentionally implements released default LSTM only |
| Training | Adam, lr 0.001, normalized MSE, batch 2048, 20 epochs, final epoch | Paper lists AdamW, decay 1e-6, clipping 1, early stopping; do not claim paper-training equivalence |
| Scaling | mean/std over training windows and time axes; std + 1e-6; targets scaled separately | Overlapping windows weight interior rows repeatedly; freeze train statistics for val/test |
| Windows | H=50, ending at target sample | No inherent H-sample contact lag after warm-up |
| Rate | recorder target 50 Hz; Piper publishes 100 Hz, reads/commands 200 Hz | Paper reports 100 Hz data/inference. H=30 is NOT automatically the paper-equivalent history at 30 Hz |
| Split | accepts separate H5s, or contiguous/random WINDOW split | Window splits are not independent session splits; this adapter requires distinct train/val/test sessions |
| H5 sync | loader truncates streams to minimum length; does not check timestamps | OpenArm rejects malformed clocks/cadence and never interpolates or silently truncates |
| Residual | measured motor effort minus predicted free effort | Nominal effort residual; neither calibrated external joint torque nor Cartesian force on OpenArm |
| Inference sync | ROS approximate sync slop 30 ms | Too consequential to copy blindly into a 33.3 ms OpenArm period |
| Postprocessing | optional EMA alpha .2, L1 magnitude, hysteresis low/high 1/2 | Runtime/demo defaults, not portable thresholds or necessarily paper evaluation settings |

The reproduced architecture follows the released source (Apache-2.0), attributed
above. Checkpoint tensor keys/shapes are compatible with the official loader.
This is an architecture/algorithm reproduction, not a port of Piper weights.

## Transfer assumptions that require evidence

OpenArm has seven arm joints, mixed DM motors, interleaved 16D dataset ordering,
separate gripper squeeze commands, motor-side nominal effort, host receive times,
and a different controller and payload. Arm features are explicitly reordered by
`LJ1..LJ7` or `RJ1..RJ7`, not sliced from the interleaved vector. Position/velocity
are nominal rad/rad/s; decoded `tau` has nominal N·m units without calibrated
joint torque, transmission, or Cartesian-force interpretation.

The predictor is specific to arm, mount, gains, gravity feed-forward, URDF,
calibration, command shaping, temperature regime and payload. A held battery is
part of the free-motion payload regime; transfer between empty and loaded hands
must be tested separately. Left/right models cannot share weights merely because
their joint counts match. Motor effort includes gravity/friction/controller errors
and can react to grasping, a handover, cable drag or backlash as well as insertion.

A current-row command must actually precede the measured state. In this sidecar,
`cmd_q` is the last transmitted MIT target; `sent`, `desired` and dataset `action`
are not substitutes. Host-receive ordering does not prove motor acquisition or
firmware actuation timing. That uncertainty remains in any physical latency claim.

The new path does not weaken Gate 2B's prohibition on effortless calibration
transfer. It separately requires a named comparability group, attestor, evidence,
payload, mount and controller plus equal telemetry hardware signatures before
fitting across sessions. This permits an explicitly audited nominal-effort
experiment, not an N·m accuracy claim.

## Software contract and five comparisons

All code is isolated under `tools/force_aware/next_repro`. No production imports,
robot/CAN calls, policy changes, hardware connections, deployment or VLA training
were added. `train` and `compare` are offline CPU commands.

| Method | Signal | Fit/calibration |
|---|---|---|
| Raw motor effort | max absolute effort divided by per-joint train std, over both arms | No mean subtraction, learned inverse dynamics or contact input |
| Simple physics residual | effort minus ridge-fit bias + sin(q) + cos(q) + viscous/Coulomb friction proxy | Only verified free train rows; deliberately not a full identified rigid-body observer |
| NEXT right | right measured effort minus right LSTM free prediction | Contact-free train windows only |
| NEXT left | left measured effort minus left LSTM free prediction | Contact-free train windows only |
| NEXT bimanual fusion | max(left standardized residual score, right score) | Strict synchronized OR; missing arm yields UNKNOWN, never zero or no-contact |

Every method uses the same train/val/test recording partition, payload/controller
regime, eligible test rows, train-only nuisance scales and validation free-motion
false-positive budget (default 1%, strict `score > threshold`). Test labels never
set thresholds. The primary comparison uses the intersection of all five valid
masks, including both warm-up requirements. Method-specific availability and the
number of excluded rows are also reported; conditional recall must not hide
missing contact observations. Fusion requires the same session/tick and bounded
inter-joint receive-time skew (at most one nominal period). Max fusion avoids
cancelling opposing reaction torques. It is our OpenArm contact baseline, not an
official learned bimanual network.

Use the unsmoothed residuals for the primary comparison. Any EMA/hysteresis
ablation must apply the same causal settings and reset behavior to every method,
report its delay, and be selected on validation sessions only. Publish precision,
recall, F1, free false positives, availability and phase/session-specific results.
The implemented metrics exclude independently marked UNKNOWN rows; interval
onset latency is available through `onset_delays`. Report misses separately and
bootstrap by physical session for uncertainty in a real experiment. No numeric
physical contact metrics exist yet.

## 30 Hz feasibility and latency

[Measured CPU benchmark](gate3b_evidence/benchmark.json) times two full released-size
models, input normalization, denormalization-equivalent arithmetic, residual
magnitude and max fusion, using one CPU thread and batch size one. Weights are
random for compute timing. This is not a trained estimator accuracy experiment.

| H at 30 Hz | Observed sample span / cold start | Interpretation |
|---:|---:|---|
| 1 | 0 s | Instantaneous ablation |
| 10 | 0.300 s | Short-history ablation |
| 15 | 0.467 s | Approximately preserves H=50 at the paper's 100 Hz (0.490 s) |
| 30 | 0.967 s | Approximately preserves H=50 at released recorder 50 Hz (0.980 s) |
| 50 | 1.633 s | Preserves the released sample count, not elapsed duration |

Keep H=50 as the code-reproduction reference; compare H=10/15/30/50 on whole
heldout sessions. Changing history or sample rate requires retraining and new
normalization. Do not upsample 30 Hz telemetry to manufacture information.
A missing row invalidates the window; re-warming takes H-1 further intervals.

Once warm, each prediction uses the newest sample, so H does not impose a fixed
H/30 lag. A software test adds an effort-only pulse and verifies that its residual
appears on that same row. This tests subtraction/alignment only: physical contact
also changes motion/controller response, and an LSTM can suppress or distort it.

With ideal sampling a persistent onset waits 0–33.3 ms (mean 16.7 ms) for a row,
before receive/snapshot, processing and actuator delays. The ideal phase sweep
also shows that a 10 ms pulse is observed on only 30% of 30 Hz sample phases.
There is no guarantee short impacts are observable. Nyquist is 15 Hz only for
appropriately band-limited input; it does not make unfiltered collisions safe.
EMA alpha .2 adds a low-frequency delay of about 4 periods: 133 ms at 30 Hz versus
80 ms at 50 Hz. Its half-step crossing is the fourth sample and 90% crossing the
11th; actual contact-threshold crossing depends on amplitude. A history window
and this causal filter are different delay mechanisms.

**Decision:** CPU compute is feasible at 30 Hz on this machine. Physical contact
sensitivity and end-to-end latency at 30 Hz remain UNKNOWN. A synchronized,
independent high-rate reference is needed before deciding whether insertion
contacts are slow enough for this stream. Standalone timing excludes cameras,
VLA inference, bus traffic and scheduler contention; repeat under the intended
read-only workload. No force-aware controller is authorized by these results.
