# Gate 3B experiment readiness

**Ready for reproducible offline algorithm checks and planning real collection.
Not ready for a force-accuracy claim or force-aware deployment.**

Implementation and audit:
[algorithm and rate audit](GATE3B_NEXT_AUDIT.md),
[collection/labeling protocol](GATE3B_RECORDING_PROTOCOL.md),
[reproduction commands](GATE3B_REPRODUCTION.md).

| Objective | Result / evidence |
|---|---|
| Preserve actual Gate 2B | Confirmed clean branch and full requested SHA; new checkout has Gate 2B as parent |
| Independently audit official NEXT | Pinned source read and numerical parity executed; release/paper rate and optimizer differences documented |
| Isolated free-motion prediction | `tools/force_aware/next_repro`: official LSTM, normalization, CPU fitting, checkpoint loading and residual replay |
| Fair five-way comparison | Raw, physics, right NEXT, left NEXT and strict bimanual fusion; train/val/test isolation and shared evaluation mask |
| Telemetry tests | Pinned Gate 2A fixture plus explicit toy 30 Hz sessions; final JUnit artifact and commands preserved |
| Real recording/labels | Concrete protocol and manifest requirements; physical collection has not occurred |
| 30 Hz | Standalone CPU timing passes the compute budget; sensing accuracy/contact latency remain unverified |
| Manual FIRST-inspired baseline | All 50 original episodes inventoried and hash checked; review template and tested sampling tool ready; no fabricated phase labels |
| Existing battery SmolVLA | Exact checkpoint recovered and tied to original dataset statistics; associated evaluation logs not located |

## Existing 50-demo checkpoint recovered

Checkpoint:
[`ethanCSL/openarm_plugbattery_lerobot_real_smolvla_v00`](https://huggingface.co/ethanCSL/openarm_plugbattery_lerobot_real_smolvla_v00/tree/ba97a525d16d32710de1b667284e55d254b544a5),
revision **`ba97a525d16d32710de1b667284e55d254b544a5`**.
Remote LFS advertises model-weight SHA-256
`5d4de4ccd9088d9fe847f2e60dd4bb20da3a98e4d031a7034aa548be868baff3`.
Weights were not downloaded or executed; this is a remote-reported digest.

The newly accessible train config names
`ethanCSL/openarm_plugbattery_lerobot_real_v00`, `episodes=null`,
`exclude_episodes=null`, seed 1000, batch 32, 20,000 updates, chunk/action steps 50,
and `outputs/train/smolvla_plugbattery_lerobot_real_v00`. The former dataset name
redirects to
[`ethanCSL/openarm_insertbattery_lerobot_real_v00@24eb901651f35bbab3ff7c375ce2dcd05abb1c16`](https://huggingface.co/datasets/ethanCSL/openarm_insertbattery_lerobot_real_v00/tree/24eb901651f35bbab3ff7c375ce2dcd05abb1c16).

All five original tabular shards were re-read and their hashes checked against
Gate 2B evidence: **50 episodes, 38,178 frames, 30 Hz**. Checkpoint state/action
normalizer count, min, max, mean and std match that dataset exactly after float32
conversion, including count 38,178 and 16-channel statistics. This is strong
artifact evidence linking the named checkpoint to the original 50-demo dataset,
not just a filename match. The original training config did not pin dataset/base
revisions or training-code SHA, so those historical details remain unverified.

The config/preprocessor declare state width 6 while their statistics have width
16; a restored full checkpoint and actual serving path still need a compatibility
check. Do not assert that this mismatch caused any task failure. Camera rename
map is right wrist → camera1, wrist → camera2, body → camera3. Preserved small
files and hashes are in [checkpoint evidence](gate3b_evidence/battery_checkpoint/)
and [identity report](gate3b_evidence/battery_identity.json).

This updates Gate 2B's limited cached-candidate finding: the full small-file
artifacts can now be retrieved publicly. Gate 2B evidence has been preserved.

## Evaluation logs: unresolved association

The recorded search covers the hardware repository's outputs, original training
checkout's outputs, force-training checkout's outputs, and local HF LeRobot
metadata (JSON/JSONL/CSV/log/text, <=5 MB each, excluding tokenizer content).
Counts and hits are in the identity report. The concrete battery run summaries
found are GR00T v02:

- `outputs/eval_logs/20261103_100725_async_rtc_openarm_insertbattery_lerobot_real_gr00t_v02/summary.json`
- `outputs/eval_logs/20261103_114731_async_rtc_openarm_insertbattery_lerobot_real_gr00t_v02/summary.json`

Those runs cannot be substituted for SmolVLA evaluation. Cached
`openarm_plugbattery_lerobot_real_v00_test` contains three episodes but no verified
checkpoint association in the searched metadata. Existing `real_v01` has 50
episodes too, but 35,481 frames; it is not the original dataset and was not used
for this baseline. The public author/search dataset query returned an empty list;
it is not evidence that private/renamed evaluation datasets do not exist.

**Associated historical SmolVLA trial logs/videos, success denominator and reported
low-success result remain UNKNOWN.** The user was asked for their location while
independent work continued. Checkpoint identity is resolved to the extent above;
historical evaluation identity is not. Full-task and insertion-conditional
success must remain separate, and no success percentage is inferred here.

## Manual FIRST-inspired baseline, separate from NEXT

[Inventory](gate3b_evidence/manual_first/inventory.json) contains every original
episode and input hashes. [Review template](gate3b_evidence/manual_first/manual_phases.csv)
is explicitly UNKNOWN for all episodes until a reviewer inspects the videos.
This is a prepared annotation/sampling baseline, not completed physical contact
annotation. The old demonstrations lack telemetry and cannot be paired with
newly made synthetic streams.

Review body and both wrist views independently. Use actual contact evidence to
mark C, the one second preceding a supported onset as PC, other visible noncontact
frames as F, and occluded/ambiguous portions as UNKNOWN. Contact takes precedence
over PC when intervals overlap. Preserve operational task labels (pickup,
handover, alignment, insertion, seating, recovery) in the separate annotation
ledger. Keep handover contacts distinguishable from slot insertion contacts;
report an insertion-only weighting ablation so handover does not dominate.

`phase-weights` accepts reviewed half-open intervals with annotator/evidence. It
emits sample-anchor probabilities, never retimed trajectories. Default F/PC/C
weights are 1/5/5, a prespecified starting baseline, not a claimed paper-optimal
ratio. Compare uniform 1/1/1, PC-only 1/5/1, C-only 1/1/5, and combined 1/5/5,
using the same reviewed eligible anchors and training budget in a later authorized
VLA experiment. UNKNOWN anchors are excluded from both sides. Chunks remain
inside the original episode. No force input is added, and no policy is trained
in this gate.

The fixed preparation split is episodes divisible by five → validation (10),
others → train (40). It is by episode, not a claimed physical-session split:
legacy session IDs are unavailable. If recording/session membership is recovered,
replace the split with grouped sessions BEFORE tuning. This dataset split is
independent of the new NEXT recordings' train/val/test session split. The legacy
50-demo checkpoint used all episodes and cannot itself serve as a heldout-loss
baseline for this new 40/10 preparation.

## Validation and remaining work

The focused scientific suite passes with official parity enabled; details are in
[reproduction](GATE3B_REPRODUCTION.md) and [JUnit](gate3b_evidence/tests.xml).
It includes Gate 2B's existing 29 telemetry tests. Tests cover target-final-row
alignment, command causality, float32/C-order normalization, exact joint names,
stale/missing/invalid samples, cadence/gaps, acquisition stamps, copies retaining
session identity, comparability and gain mismatch, immutable split/data hashes,
batch/stream replay, and interval onset timing. Phase sampling tests protect
split and chunk boundaries. No full robot/VLA/processor integration suite was
run in this standalone scientific environment.

Two full-size H=50 models were also fitted for two CPU epochs on explicitly
synthetic train sessions and scored on separate toy sessions. The five-method
smoke comparison produces 130 common eligible rows out of 180 test rows, with
warm-up/final-boundary rows excluded. Toy validation losses are large and do not
establish estimator quality or convergence. No contact labels or force-accuracy
numbers are reported for this smoke run. Checkpoint artifacts live in
`/tmp/gate3b-smoke/runs`; metrics and hashes are preserved in the evidence folder.

Remaining experiment requirements:

1. Physically independent free-motion and contact recordings in each payload regime.
2. Verified cross-session effort comparability and independent synchronized contact/onset reference.
3. Whole-session validation of H and smoothing, plus test availability and contact metrics.
4. Human video annotation of the original 50 demonstrations before real phase-weight generation.
5. Historical SmolVLA evaluation logs/videos and runtime config; full checkpoint serving compatibility.

No synthetic test proves force-estimation accuracy. No real contact detector,
VLA training, hardware connection, force-aware control or deployment was performed.
