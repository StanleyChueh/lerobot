# Reproducing Gate 3B

Run from the independent `StanleyChueh/lerobot` checkout:

```bash
cd /home/csl/Stanley_ws/lerobot_openarm_factr2/research/gate3b_lerobot
git rev-parse HEAD
git merge-base HEAD 6c59507a79a06f3d425159738004c77c997f74ca
```

The merge base must be the requested Gate 2B SHA. Existing source and data remain
in their original locations. All run/output directories below must be new: the
research commands refuse overwriting existing artifacts. Use a fresh scratch path
when repeating the smoke run.

## Environment

Actual tested packages/interpreter are recorded in
[environment.json](gate3b_evidence/environment.json). Tests ran in the available
standalone Python 3.10 scientific environment, with CPU PyTorch 2.7.0 operations
from an installed `2.7.0+cu128` wheel. CUDA was disabled. This module does not
import the main LeRobot package, which has its own Python 3.12+ requirements.
The official ROS/hardware environment is not required for these offline checks.

A separate Python 3.12 environment can install the pinned scientific dependencies
in `tools/force_aware/next_repro/requirements.txt`; it has not been the environment
used for the recorded run. Use a CPU PyTorch wheel if creating a new environment.
Do not sync the entire LeRobot project or hardware dependencies just to run these
checks. The commands here use the already available interpreter and `uv
--no-project --offline`; no dependency downloads occur during reproduction.

## Independent official-source parity and regression tests

Obtain the official source and pin the exact audited revision:

```bash
git clone https://github.com/philiphan0109/factr2_next.git /tmp/gate3b-official-next
git -C /tmp/gate3b-official-next checkout --detach 0df02c5b26e33911078152b6c587d6e8a160d279
```

The tests assert a clean source checkout and full SHA before importing its
scientific dataset/model/training/checkpoint/buffer modules. No ROS nodes or
robot drivers are imported.

```bash
CUDA_VISIBLE_DEVICES='' PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
FACTR2_NEXT_SRC=/tmp/gate3b-official-next OMP_NUM_THREADS=1 \
UV_CACHE_DIR=/tmp/gate3b-uv uv run --no-project --offline --python /usr/bin/python \
  python -m pytest --confcutdir=tests/force_aware \
  tests/force_aware/test_next_repro.py tests/force_aware/test_real_telemetry.py \
  -q -rs --tb=short --junitxml=/tmp/gate3b-tests.xml
```

`--confcutdir` deliberately avoids the repository-wide conftest, which imports
unrelated LeRobot policy dependencies. This is a focused module and existing
telemetry regression suite, not a claim that full robot/VLA integration passed.
Without `FACTR2_NEXT_SRC`, the single official-parity test explicitly skips; it
was enabled in the delivered run. Expected final result: **54 passed, no skips**.
The delivered JUnit artifact is `gate3b_evidence/tests.xml`.

Parity includes exact H5 windows/final targets, exact normalization, identical
forward outputs/input gradients/parameter gradients, the official HistoryBuffer,
and loading our checkpoint with the official loader. A discovered float32
reduction-order mismatch was fixed by producing official-compatible contiguous
C-order windows; tolerances were not loosened to hide it. An initial synthetic
writer dtype error was also corrected. The earlier environment/root-conftest
failures were setup issues, not passing integration tests.

## Full-size CPU smoke and five-way comparison

This runs only NEXT on artificial equations with no physical-force meaning:

```bash
UV_CACHE_DIR=/tmp/gate3b-uv uv run --no-project --offline --python /usr/bin/python \
  python -m tools.force_aware.next_repro mock --output /tmp/gate3b-smoke

OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' UV_CACHE_DIR=/tmp/gate3b-uv \
uv run --no-project --offline --python /usr/bin/python \
  python -m tools.force_aware.next_repro train \
  --manifest /tmp/gate3b-smoke/experiment.json --arm left \
  --history 50 --epochs 2 --batch-size 64 --output /tmp/gate3b-smoke/runs/left

OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' UV_CACHE_DIR=/tmp/gate3b-uv \
uv run --no-project --offline --python /usr/bin/python \
  python -m tools.force_aware.next_repro train \
  --manifest /tmp/gate3b-smoke/experiment.json --arm right \
  --history 50 --epochs 2 --batch-size 64 --output /tmp/gate3b-smoke/runs/right

OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' UV_CACHE_DIR=/tmp/gate3b-uv \
uv run --no-project --offline --python /usr/bin/python \
  python -m tools.force_aware.next_repro compare \
  --manifest /tmp/gate3b-smoke/experiment.json --runs /tmp/gate3b-smoke/runs \
  --output /tmp/gate3b-smoke/comparison
```

Outputs per arm: official-compatible `model.pt`, `normalization.npz`,
`config.yaml`, `metrics.json`, plus `provenance.json` recording actual joint order,
arm, hardware signature, named comparability, session partitions, input/meta hashes,
seed and package versions. Test data is not collected by the fitting path.
The comparison rechecks hashes against the run so changes after fitting cannot
silently alter the cohort. No physical calibration or force-accuracy metric is
inferred from this exercise.

For real recordings, fill `tools/force_aware/next_repro/experiment.example.json`.
It intentionally fails until paths and evidence/attestations are supplied. Use
stable physical session identities; never use mock data as a stand-in for actual
battery demonstrations. Fit one arm at a time with 20 epochs/batch 2048/lr .001
for release defaults; the two-epoch/batch-64 command above is only a smoke test.
Try histories 10/15/30/50 on validation sessions, then freeze the choice.

Independent binary contact labels for `compare --labels labels.csv` have columns:

```csv
session_id,tick,label
```

Use exact `openarm-session:<hash>` identities from run provenance, 0/1 contact
and -1 UNKNOWN. Missing labels stay UNKNOWN, duplicates are rejected, and known
contact cannot overlap an attested free interval. No labels means no contact
metrics. Interval onset scoring is separately available as
`tools.force_aware.next_repro.compare.onset_delays`; see the labeling protocol for
its limits and the independent event ledger.

## Compute and sampling latency

```bash
CUDA_VISIBLE_DEVICES='' UV_CACHE_DIR=/tmp/gate3b-uv \
uv run --no-project --offline --python /usr/bin/python \
  python -m tools.force_aware.next_repro benchmark \
  --output /tmp/gate3b-benchmark.json --iterations 500
```

The report contains CPU identity, package/thread settings, per-history two-arm
p50/p95/p99/max durations, deadline misses, cold-start spans, ideal sampling-phase
misses and EMA timing. It is not an OpenArm contact-accuracy result.

## Original battery data and manual phase baseline

The five data shards and meta/info.json below were actually downloaded, all
38178 tabular rows were read, and hashes were verified against existing Gate 2B
provenance. Videos were not downloaded or newly labeled in Gate 3B.

```bash
mkdir -p /tmp/gate3b-battery/meta /tmp/gate3b-battery/data/chunk-000
curl -L --fail --max-time 45 https://huggingface.co/datasets/ethanCSL/openarm_insertbattery_lerobot_real_v00/resolve/24eb901651f35bbab3ff7c375ce2dcd05abb1c16/meta/info.json -o /tmp/gate3b-battery/meta/info.json
curl -L --fail --max-time 45 https://huggingface.co/datasets/ethanCSL/openarm_insertbattery_lerobot_real_v00/resolve/24eb901651f35bbab3ff7c375ce2dcd05abb1c16/meta/stats.json -o /tmp/gate3b-battery/meta/stats.json
for shard in 000 001 002 003 004; do
  curl -L --fail --max-time 45 "https://huggingface.co/datasets/ethanCSL/openarm_insertbattery_lerobot_real_v00/resolve/24eb901651f35bbab3ff7c375ce2dcd05abb1c16/data/chunk-000/file-${shard}.parquet" -o "/tmp/gate3b-battery/data/chunk-000/file-${shard}.parquet"
done

UV_CACHE_DIR=/tmp/gate3b-uv uv run --no-project --offline --python /usr/bin/python \
  python -m tools.force_aware.next_repro phase-inventory \
  --dataset /tmp/gate3b-battery --output /tmp/gate3b-manual-review
```

Review all three camera views, split each template interval into reviewed F/PC/C
or explicit UNKNOWN intervals, and preserve evidence/annotator information:

```bash
UV_CACHE_DIR=/tmp/gate3b-uv uv run --no-project --offline --python /usr/bin/python \
  python -m tools.force_aware.next_repro phase-weights \
  --inventory /tmp/gate3b-manual-review/inventory.json \
  --annotations /path/to/reviewed_manual_phases.csv \
  --chunk 50 --output /tmp/gate3b-manual-weights
```

The untouched UNKNOWN template correctly refuses to generate weights. No
plausible-looking dummy phases are provided as real annotations.

## Checkpoint identity and evaluation search

The pinned small checkpoint files are preserved under
`gate3b_evidence/battery_checkpoint`; no model weights are needed for this audit.
Their source URL pattern is
`https://huggingface.co/ethanCSL/openarm_plugbattery_lerobot_real_smolvla_v00/resolve/ba97a525d16d32710de1b667284e55d254b544a5/<filename>`.
The Hub model API and revision tree listing are also preserved, including the
remote LFS digest. Tokenizer/model-weight downloads were not performed.

```bash
UV_CACHE_DIR=/tmp/gate3b-uv uv run --no-project --offline --python /usr/bin/python \
  python -m tools.force_aware.next_repro battery-audit \
  --model-dir docs/force_aware/gate3b_evidence/battery_checkpoint \
  --dataset /tmp/gate3b-battery \
  --scan-root /home/csl/Stanley_ws/lerobot_openarm/outputs \
  --scan-root /home/csl/Stanley_ws/lerobot_experiment/lerobot/outputs \
  --scan-root /home/csl/Stanley_ws/lerobot_force_training/outputs \
  --scan-root /home/csl/.cache/huggingface/lerobot/ethanCSL \
  --output /tmp/gate3b-battery-identity.json
```

The offline audit reproduces normalizer equality and records the actual local
search scope. A missing or inaccessible historical log stays unresolved.

## Static checks

```bash
UV_CACHE_DIR=/tmp/gate3b-uv uv run --no-project --offline --python /usr/bin/python \
  --with ruff ruff check tools/force_aware/next_repro tests/force_aware/test_next_repro.py
UV_CACHE_DIR=/tmp/gate3b-uv uv run --no-project --offline --python /usr/bin/python \
  --with ruff ruff format --check tools/force_aware/next_repro tests/force_aware/test_next_repro.py
UV_CACHE_DIR=/tmp/gate3b-uv uv run --no-project --offline --python /usr/bin/python \
  python -m compileall -q tools/force_aware/next_repro tests/force_aware/test_next_repro.py
git diff --check 6c59507a79a06f3d425159738004c77c997f74ca
```

Ruff was downloaded once with approved network access into the temporary cache;
it is available offline there. No commit, push, hardware action, force-aware
control or VLA integration is implied by executing these research commands.
