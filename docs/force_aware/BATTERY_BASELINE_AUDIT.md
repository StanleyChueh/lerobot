# Battery baseline audit — Gate 2B, 2026-10-29

**Exact low-success SmolVLA checkpoint: UNKNOWN. Reported insertion success: unverified.** No success rate is estimated here. Primary task is the existing real battery task; Pringles and simulation evaluation results are excluded.

Training base: `eb5990f328124ef51ff5eba0ef636e4a0f97101f`; branch `research/gate2b-battery-telemetry`. Hardware source inspected read-only at `8377bbf78b206aa5928a51b5bfaaaf97a2a818a3` (clean local checkout). The new audit reuses that repository's `tools/dataset_diagnostics` loader/technical checks.

## Actual data and available baseline evidence

`ethanCSL/openarm_insertbattery_lerobot_real_v00` at pinned revision `24eb901651f35bbab3ff7c375ce2dcd05abb1c16`: 50 episodes, 38178 frames, 30 Hz; durations min/median/max 19.33/24.88/34.50 s. Actual task text: “Pick up the battery with the left arm, pass it to the right arm, and then use the right arm to insert the battery into the charging station”. Handover precedes insertion and must be separated from insertion-stage failures.

All tabular shards were read. State and action are 16D float32, interleaved `RJ1.pos,LJ1.pos,...,RJ8.pos,LJ8.pos`. Declared body/wrist/right-wrist cameras are AV1 RGB at 30 Hz. Reused schema, finite-value, episode-length, frame-continuity, timestamp-grid, duration, camera metadata-span and mean/std checks pass. Metadata camera PASS does not establish video freshness or contact visibility. These recordings have no torque/velocity sidecar, contact labels, camera capture timestamps, or synchronized force reference. They cannot be retrospectively paired with newly generated mock telemetry.

Scoped baseline search ([machine-readable evidence](gate2b_evidence/battery_audit.json)):

| Location | Training configs read | Evaluation summaries read | Battery references |
|---|---:|---:|---:|
| Hugging Face local Hub cache | 8 | 0 | 0 |
| `lerobot_openarm/outputs` | 4 | 50 | 0 |
| Training repository `outputs` | 0 | 0 | 0 |
| `lerobot_force_training/outputs` | 0 | 0 | 0 |

A public API query for author `ethanCSL` and search `battery` returned an empty list. This does not enumerate private repositories or prove that no baseline exists. One **unverified** cached candidate is `ethanCSL/openarm_plugbattery_lerobot_real_smolvla_v00`, revision `ba97a525d16d32710de1b667284e55d254b544a5`, with only `config.json`. It declares SmolVLA, state6 and action16, but supplies no training dataset/config, processor statistics, model weights or evaluation association. It is **not substituted** for the insertion baseline. No weight download or model execution was attempted.

Required evidence: exact checkpoint ID + revision/hash, original train config and processors, dataset revision/episode selection, training code SHA, base weight revision, seed and budget, checkpoint-selection rule, runtime/evaluation config, trial starts, attempted-trial denominator, outcome annotations and corresponding videos/logs. The baseline cannot be recovered from a naming similarity or a state-width field.

## What existing video can diagnose

Reviewed body-camera episode 0, 1 and 9 contact sheets at 2 s sampling, from the first pinned video shard. Each sheet is row-major from the episode start; cells are roughly 0,2,...,22 s (short episode 1 has fewer source cells). These are demonstrations, not policy evaluation rollouts:

- [Episode 0](gate2b_evidence/battery_ep0_body.jpg)
- [Episode 1](gate2b_evidence/battery_ep1_body.jpg)
- [Episode 9](gate2b_evidence/battery_ep9_body.jpg)

Visible activities include left-arm pickup, arm-to-arm transfer and right-arm motion toward/over the holder. The battery and mating interface are frequently occluded by the grippers/holder. Position at the holder is not proof of first contact, applied resistance, completed seating or success. No frames were classified as successful/failed trials. Wrist footage, remaining episodes and policy evaluation videos were not reviewed in this phase; they are additional evidence, not assumed missing from the dataset.

## Phase-level annotation protocol

Annotate episode ID, phase, start/end frame, visibility, confidence, annotator and evidence source. Bound uncertain events by intervals, use `UNKNOWN/occluded`, and distinguish demonstration from policy evaluation. Two annotators review independently and adjudicate discrepancies; do not infer contact labels from the detector under evaluation.

| Phase | Operational boundary / evidence | Current diagnosability |
|---|---|---|
| Grasp | First deliberate closure around battery → stable lift; annotate transfer and right-arm possession separately | Coarse pickup/transfer visible; retention and slip require closer video |
| Approach | Right arm possesses battery and moves toward holder → enters predefined pre-insertion region | Coarse motion visible; metric region needs calibration |
| Alignment | Battery pose adjustment relative to slot before insertion attempt | Some pose changes visible; fine axis/clearance often occluded |
| First contact | Earliest independently confirmed battery/holder contact, with timestamp interval | UNKNOWN in sampled body views; needs clear synchronized video/reference |
| Insertion | Advance relative to holder after contact → depth criterion or abort | Candidate attempt visible; penetration depth/resistance unverified |
| Seating | Independent depth/retention/electrical criterion met → release/withdrawal verification | UNKNOWN; appearance alone is insufficient |
| Recovery/failure | Retreat/reorientation/retry after stalled attempt, drop, protective stop, timeout or intervention | Large retreat/retry can be annotated if visible; jam/safety cause needs logs |

Report both full-task success and insertion success conditional on a verified pre-insertion state. Do not drop upstream grasp/handover failures from the full-task denominator. No phase-level success rates are presently available.

**GO:** continued offline phase annotation and data inspection. **NO-GO:** attributing reported low success to contact resistance, or evaluating a supposedly matched policy pair before baseline identity and trial evidence are established.
