# Gate 2B validation and reproduction

Base: `eb5990f328124ef51ff5eba0ef636e4a0f97101f`. Branch: `research/gate2b-battery-telemetry`. Hardware source: `8377bbf78b206aa5928a51b5bfaaaf97a2a818a3`. Final tested feature commit is reported in the delivery response. All new executable code stays under `tools/force_aware`; existing tracked baseline source/configuration remains unchanged.

## Results

**42 passed, 4 skipped, 0 failed** in the final focused CPU suite: 29 new Gate 2B cases, six prior provisional cases and seven existing processor cases pass. The four skipped processor cases require CUDA or at least two GPUs. Ruff check/format, compile validation and whitespace checks pass. Synthetic data tests validate software causality/format only, not contact detection accuracy or physical force.

Tests exercise layout/version/dtype rejection; LJ/RJ named order and action permutations; duplicate/missing ticks, clocks and closure; failed/stale/missing/faulted telemetry; dataset cadence and shifted targets; static/multi-session ambiguity; target-command timing and next-row feature exclusion; crash prefixes/final witnesses; copied-session identity; overlapping episodes; session-isolated statistics and calibration transfer refusal; A/B baseline fit interfaces; C causal forward/backward; gap/window rejection; position-only and delayed-score controls. The earlier suite preserves baseline state padding/projection restoration and processor regression coverage; a full SmolVLA checkpoint restore is not newly verified.

Exact final suite command:

```bash
CUDA_VISIBLE_DEVICES='' PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 UV_CACHE_DIR=/tmp/force-aware-uv \
  uv run --offline --no-sync --with pytest --with matplotlib python -m pytest \
  tests/force_aware tests/processor/test_smolvla_processor.py -q -rs
```

Static checks:

```bash
UV_CACHE_DIR=/tmp/force-aware-uv uv run --offline --no-sync --with ruff ruff check tools/force_aware tests/force_aware
UV_CACHE_DIR=/tmp/force-aware-uv uv run --offline --no-sync --with ruff ruff format --check tools/force_aware tests/force_aware
UV_CACHE_DIR=/tmp/force-aware-uv uv run --no-sync python -m compileall -q tools/force_aware tests/force_aware
git diff --check eb5990f328124ef51ff5eba0ef636e4a0f97101f
```

The initial new test run had 23 passes and one failed test expectation: the test supplied inconsistent array lengths while expecting the final-witness error. It was corrected to supply a real session-length prefix and now exercises the intended rejection. Initial lint issues were fixed. There are no unresolved software-test failures.

## Actual data audit

```bash
UV_CACHE_DIR=/tmp/force-aware-uv uv run --offline --no-sync --with pytest --with matplotlib python \
  tools/force_aware/battery_review.py \
  --hardware-root /home/csl/Stanley_ws/lerobot_openarm \
  --dataset-root /tmp/force-aware-data/openarm_insertbattery_lerobot_real_v00 \
  --search-root /home/csl/.cache/huggingface/hub \
  --search-root /home/csl/Stanley_ws/lerobot_openarm/outputs \
  --search-root /home/csl/Stanley_ws/lerobot_force_training/outputs \
  --search-root outputs \
  --output docs/force_aware/gate2b_evidence/battery_audit.json
```

Completed successfully. Uses existing pinned actual tabular data and unchanged hardware diagnostics. Output records scope, counts, check results, cached candidate hashes and UNKNOWN baseline identity. The dataset remains pinned to `24eb901651f35bbab3ff7c375ce2dcd05abb1c16`; raw dataset/video blob hashes are in the preceding phase's `evidence/provenance.json`.

Video derivation command pattern, executed for episode windows listed in `gate2b_evidence/video_review.json`:

```bash
ffmpeg -v error -y -ss 0 -i /tmp/force-aware-data/openarm_insertbattery_lerobot_real_v00/videos/observation.images.body_cam/chunk-000/file-000.mp4 \
  -t 24.2 -vf 'fps=1/2,scale=320:-1,tile=4x3' -frames:v 1 docs/force_aware/gate2b_evidence/battery_ep0_body.jpg
```

Body-camera contact sheets for episodes 0/1/9 were inspected. They are coarse demonstration review artifacts, not success measurements or independent force/contact labels.

The public checkpoint query was:

```bash
curl -L --fail --max-time 30 'https://huggingface.co/api/models?author=ethanCSL&search=battery&full=true' -o /tmp/gate2b-models.json
```

It returned `[]`; output is preserved. Private repositories were not enumerated. The pinned GitHub tree was fetched and the initially matching clean local hardware checkout supplied schema/diagnostics; sandbox DNS required approved network escalation. No credentials were read. No external communication, model/result uploads or robots were involved.

## Mock regeneration

See `REAL_TELEMETRY_INTEGRATION.md` for the exact executed `uv run --project` generator command. It completed with 23 Parquet rows and explicitly forbidden Python socket construction. Only the existing hardware environment supplies the compiled codec; normal consumer/tests use pandas/pyarrow/NumPy/CPU PyTorch and never import the robot plugin. The fixture, schema and hardware source hashes are in `gate2b_evidence/provenance.json`; fixture identity remains stable if copied.

The hardware worktree changed concurrently late in the run. It was left untouched. Final mocks were regenerated by compiling immutable producer/fake source from `git show 8377bbf...:<path>`, and provenance hashes refer to those committed blobs. The diagnostics directory still matches the pinned commit.

Neither hardware team's full robot test suite nor live control was run. Real telemetry clock/safety validation, detector performance, hardware response delay, force calibration and full checkpoint execution remain untested.

## Decision

**GO:** real-format offline adapter, mock regression tests, baseline code interfaces and independent-label evaluation design.

**NO-GO:** real contact/force performance claims; cross-session uncalibrated effort transfer; matched battery policy evaluation before exact baseline identification; contact-aware live action modification before detector timing and hardware safety validation.

Outstanding evidence: checkpoint/config/processors and original battery evaluation run; physical synchronized telemetry; independent contact/seating labels; calibration/comparability; approved safety limits/correction bounds and matched start manifest. No GPU training, deployment, hardware connection or result upload was performed.
