# Real telemetry integration — Gate 2B

**GO for offline consumption of the finalized format using hardware-generated mocks. NO-GO for a real-data contact claim or production training integration.** The contract is now available; synchronized physical recordings remain absent from this study.

Pinned source: [TELEMETRY_SCHEMA.md](https://github.com/StanleyChueh/lerobot_openarm/blob/8377bbf78b206aa5928a51b5bfaaaf97a2a818a3/docs/force_aware/TELEMETRY_SCHEMA.md), SHA256 `5a349ee99ed0fc50fa81e2ad4d89e7464e7ad37fb95063eda29f13d218d5e0e1`. The hardware handoff explicitly recommends a standalone consumer rather than importing the robot plugin. Implementation: [telemetry.py](../../tools/force_aware/telemetry.py); the old provisional fixture module remains separate and unchanged.

## Consumer rules

- Require `openarm_telemetry/1`, exact metadata field lists, all 340 columns in producer order, int64 tick and float64 other columns. Require explicit calibration/configuration provenance and clock origin. Sort parts by tick; reject duplicate/missing ticks, writer errors, invalid clock/closure/counts. A crash prefix (`closed=false`) may be read without claiming a complete session.
- Telemetry is L1–L8 then R1–R8, joint-major. Dataset vectors are mapped by `.pos` names, retaining their own order; actions are separately reordered by their names. Sixteen unique LJ/RJ names are mandatory. q/cmd_q are motor-output radians, dq rad/s, tau firmware-reported N·m estimates; gripper q is motor angle, not opening in metres. URDF angles require calibration; no implicit conversion exists here.
- Session identity hashes fixed clock origin and first-row clocks, so copying a session directory does not make a new train/test identity. Episode identities must be qualified by dataset revision and episode; mapped windows must not overlap. No window may span sessions or disconnect rows.
- Align a complete episode using **bit-identical float32 q** over consecutive observation rows. Require exactly one match over the supplied session inventory. Cadence comparison uses dataset-relative timestamp differences; no invented absolute clock mapping is used. Static holds, repeated trajectories or repeated sessions with multiple matching windows are refused. Do not resolve ambiguity using target actions, best distance, timestamp guesses, or outcome labels. The hardware team may later supply reviewed episode markers; this consumer does not modify recording.
- Row k measurement comes before action k. All input fields are allowlisted from row k: q, dq, tau and the preceding cmd_q/dq/kp/kd/tau. `desired` and `sent` are never input fields. **Row k+1 is only an offline target witness:** its desired must equal action k, with exactly one motor command per joint and a command time consistent with observation/snapshot availability. Missing final witness, multiple commands or an invalid age rejects alignment. There is no feature shift from k+1 into k.
- Feature availability is conservatively `t + snapshot_s`. Target-witness timing uses the schema's row-local `t - cmd_age_s`, allowing 1 ms clock/decode tolerance for validation only. This is not a measured action-dispatch timestamp or an allowance to consume a future input. Camera timestamps and network/controller delays are not in this schema.
- Failed snapshots, active holds/faults, disabled status, absent taps, dropped/error/control frames, nonfinite payloads, untraceable/old states or `state_fresh != 1` invalidate affected measurements. Age must be nonnegative and ≤ stale_s (at most 50 ms). Invalid values become **NaN plus a mask**, never measured zeros. A current command may have been held longer than 50 ms; its age alone is not stale-state evidence. Full valid temporal windows are required; gaps invalidate windows.
- Normalization fits exactly declared training sessions, excluding validation/test sessions and invalid rows. Joint feature order is retained and checked at transform time. Statistics never update on test data. Windows stay within an episode; duplicate trajectory screening across different sessions remains an additional dataset review requirement.

The contract restricts uncalibrated effort comparison to a session. Therefore tau normalizers/residual models **reject cross-session fit or transform** when torque calibration is null; a declared matching calibration and effort configuration is required for transfer. This check verifies provenance equality, not the truth of a calibration certificate. Do not silently normalize a held-out session using its labels or full-session statistics to bypass this restriction.

## Hardware-generated fixture

[make_hardware_mock.py](../../tools/force_aware/make_hardware_mock.py) compiles only telemetry and `plugins/tests/telemetry_fakes.py` read with immutable `git show <SHA>:<path>`. Concurrent changes to the hardware working tree are never imported. It bypasses plugin initializers and blocks Python socket construction throughout. It uses the hardware `FakeWire`, codec and `MotorTelemetry` writer; it never constructs `OpenArm`, `WireTap`, a robot or a controller. The hardware repository was not modified.

```bash
UV_CACHE_DIR=/tmp/force-aware-uv uv run --project /home/csl/Stanley_ws/lerobot_openarm --no-sync python \
  /home/csl/Stanley_ws/lerobot_experiment/lerobot/tools/force_aware/make_hardware_mock.py \
  --hardware-root /home/csl/Stanley_ws/lerobot_openarm --output /tmp/gate2b-pinned-hardware-mock
```

This ran successfully using the hardware environment's installed openarm_can codec. The committed fixture has 23 telemetry rows (22 observation + one final), and a 20-frame mock episode with next-row target witnesses. Its ~3 ms synthetic cadence is not a physical 30 Hz performance measurement. The fixture is under `tests/force_aware/fixtures/hardware_mock`, explicitly marked MOCK_ONLY; no synthetic contacts or force ground truth are implied.

Example consumer API:

```python
from pathlib import Path
from tools.force_aware.telemetry import load_session, align_episode

session = load_session(Path("/path/to/one/session"))
features = align_episode(
    [session], episode="dataset-revision/episode-0",
    states=states, state_names=state_names,
    actions=actions, action_names=action_names, timestamps=timestamps,
)
# Input-only arrays; never slice next-row desired into a training input.
qdq = features.matrix(("q", "dq"))
```

The caller supplies all candidate sessions and original episode arrays; this snippet is not a robot or training hook. Alignment rejection is actionable evidence, not permission to change tolerances until a match appears.

## Test and integration boundary

Tests cover actual Parquet layout/dtypes/version, bad ticks/clocks/closure, reordered action names, wrong target shift/cadence, ambiguous static holds and sessions, missing/stale/faulted data, future command exclusion, final target witness, copied-session identity, overlapping episodes, train-only statistics, calibration transfer refusal and causal classifier behavior. See `GATE2B_VALIDATION.md` for exact results/commands.

There is no import from these modules into `src/lerobot`, no new policy feature mapping, and no action modification. Remaining prerequisites: physical sidecar validation, original battery baseline/run artifacts, synchronized independent contact labels and calibration/effort comparability. Original battery demonstrations cannot be paired with these mock recordings.
