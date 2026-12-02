# Smooth and reactive chunked execution for GR00T N1.7: literature and plan (2026-12-02)

Question: can GR00T be trained with training-time RTC (TT-RTC), and is anything better than Async+RTC for smooth,
real-time trajectories on OpenArm?

**Status (2026-12-02, branch `update_dev`):** training-time RTC is now available for GR00T N1.7, SmolVLA and pi0.5
(`--policy.rtc_training_max_delay`, inference with `--inference.rtc.mode=trained`). The relative-action prefix guard
was removed: the prefix is re-anchored through `GrootN17PackInputsStep.encode_rtc_prefix` (per-horizon stats).
Nothing has been trained or evaluated on the robot yet.

## Finding first: our "Async+RTC" GR00T runs had no RTC guidance

- Training command uses `--policy.use_relative_actions=true`.
- The openarm policy server (`lerobot_openarm/.../policy_server.py:_rtc_chunk`) re-anchors the unexecuted tail with
  `reanchor_relative_rtc_prefix` and passes it as `prev_chunk_left_over`.
- But `GrootPolicy._prepare_n1_7_rtc_inputs` returns `(inputs, None)` whenever `use_relative_actions` is true
  (installed lerobot 3f2c29ef `modeling_groot.py:356`; same guard in this repo `modeling_groot.py:378`).
  The server logs "guided by N actions" but the model ignores the prefix.
- So "Async+RTC" = async + `latest_only` aggregation, **no overlap blending**. Any smoothness it showed came from async
  scheduling, not RTC. Check: the server log should contain "Disabling native GR00T RTC prefix for relative-action policy".
- Open question before removing the guard: GR00T normalizes relative actions with **per-horizon stats**
  (`processor_groot.py:_compute_horizon_relative_action_stats`). The re-anchored prefix must be normalized with the stats
  rows of its *new* positions (0..k), not the old ones. Verify what `server._openarm_normalizer` does with a (T, A) tail.

## Papers

| Method | When | Retrain? | Evidence vs RTC | Overhead |
|---|---|---|---|---|
| IT-RTC, Black et al. [2506.07339] | inference | no | baseline | +20–200 % FLOPs (guidance backprop) |
| **TT-RTC**, Black et al. [2512.05964] | training | fine-tune | Sim (Kinetix): better than IT-RTC for delay ≥ 2, slightly worse at 0–1. Real (π0.6): same success and speed, 108 ms vs 135 ms latency | none at inference |
| Legato [2602.12978], RSS 2026 | training | fine-tune | Real, 5 tasks: beats IT-RTC on all; vs TT-RTC (pour only): score 9.46→9.72, time 81.7→75.7 s, NSPARC jerk 2.46→1.65 | not stated |
| REMAC [2601.20130], ICLR 2026 | training (LoRA) | fine-tune | Real: 0.90/0.94/0.81 vs RTC 0.82/0.85/0.75 success. No TT-RTC comparison | none (merged LoRA) |
| A2C2 [2509.23224] | training (residual head) | small head | Comparison [2605.08168], LIBERO d=20: ~58 % vs TT-RTC ~33 %, IT-RTC ~20 %, naive ~11 % | ~1.75× FLOPs |
| VLASH [2512.01031] | training + state rollforward | fine-tune | ~55 % at d=20, but with ground-truth future state (upper bound) | none |
| SEAM [2607.04609] | inference | no | π0.5 LIBERO-10: boundary jerk −28 %, discontinuity −27 %; **IT-RTC is smoother (BJ 0.090 vs 0.141)**, SEAM is cheaper (1.01× vs 1.22×) | 1.01× |
| FutureRTC [2607.24008] | adapter predicts execution-time obs | adapter only | not read | adapter |

Comparison paper: Agouzoul et al., "Understanding Asynchronous Inference Methods for VLAs" [2605.08168]. It runs
IT-RTC, TT-RTC, VLASH and A2C2 under one protocol. It reports success only, with no smoothness metrics and no real robot.
Its advice: IT-RTC for no retraining at low delay, TT-RTC for fine-tuning with short chunks, A2C2 for long chunks and
large delays. A2C2 composes with the others in principle, but they did not test it.

Not verified here: the SEAM tail, REMAC results and the 2605.08168 tail came from model-written summaries of truncated
pages. Legato numbers come from its project page. FutureRTC and EagleVLA were not read.

## TT-RTC recipe (2512.05964)

- Sample a delay per example, `d ∈ {0..d_max}`: uniform (real robot, d_max ≈ 10 at 50 Hz) or `p(d) ∝ λ^d` (sim).
- Prefix positions `< d`: ground-truth action, flow time set to the clean end. Loss only on the postfix.
- The timestep is **per token**: adaLN scale/shift/gate per token, with no new parameters.
- Fine-tune from a base model not trained this way (π0.6: 8k steps, batch 512).
- Inference: overwrite the prefix with the committed actions at every Euler step and hold its time at clean.
- Limits: hard prefix only, the delay distribution must cover the real latency, and early actions get slightly less loss.

## What it takes for GR00T N1.7 in this repo

Already here: pi0.5 TT-RTC (`rtc_training_max_delay`, `RTCConfig.mode="trained"`, `make_flow_matching_inputs(prefix_mask=)`,
`euler_integrate(hard_prefix=, hard_prefix_mask=)`). The GR00T port needs:

1. `action_encoder`: accept a `(B, T)` timestep (it already expands to `(B, T)` internally).
2. DiT / AlternateVLDiT: `TimestepEncoder` on `(B, L)`; `AdaLayerNorm` and the `proj_out_1` modulation broadcast per
   token (`chunk(dim=-1)`, no `[:, None]` when 3-D). L = 1 state token + T action tokens; the state token takes the
   postfix time.
3. `GR00TN17ActionHead.forward`: sample the prefix mask, pass `prefix_mask` to `make_flow_matching_inputs`, and mask
   the loss with `action_mask & ~prefix`.
4. `GrootConfig.rtc_training_max_delay` + a `mode="trained"` inference path through `euler_integrate(hard_prefix=...)`.
5. The relative-action prefix contract (re-anchor plus per-horizon normalization), which the guard above currently blocks.

Pretrained GR00T uses a global timestep. A per-token timestep matches it exactly when every token shares one time, so
the checkpoint loads unchanged, and fine-tuning teaches it the mixed-time case.

## Recommended order (pre-register metrics first)

Metrics (all from the client timing log plus joint traces): success, completion time, chunk-boundary jump
‖a_new[0] − a_old[k]‖, jerk at boundaries (NSPARC or the 95th-percentile of |jerk|), and measured delay d.

0. Measure the real inference delay d in control steps (GR00T 3B on your GPU). This sets d_max.
1. **Fix the dropped relative prefix** (no retraining), then compare IT-RTC vs the current async on the same checkpoint.
   This is the cheapest likely win, because today there is no blending at all.
2. **TT-RTC fine-tune of GR00T** (port above, d_max ≥ measured d plus margin), resumed from the current checkpoint for
   a few k steps. Inference cost is unchanged. It is expected to beat IT-RTC when d ≥ 2.
3. If still not smooth enough: Legato (the best published real-robot smoothness vs TT-RTC, but only on 1 task) or an
   A2C2 residual head (best under large delay in simulation). Both cost more to implement.
4. Cheap add-on at any stage: low-pass filtering or interpolation on the client (`policies/rtc/action_interpolator.py`).
   It is a control-side change and does not fix chunk-boundary inconsistency.
