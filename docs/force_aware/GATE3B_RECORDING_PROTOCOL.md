# Gate 3B: real recording and labeling protocol

This is a future collection plan. No hardware was connected or commanded in this
work. Keep the existing approved teleoperation/control path and gains; collect
telemetry as a read-only sidecar. Do not add force-feedback, force-aware action
modification or learned safety decisions during this experiment.

## Collection units and coverage

A session is a physical recording with a stable clock origin, robot/controller
configuration, payload/mount and calibration. Restarted recordings, dates and
operators should be recorded as grouping metadata. Splitting long sessions into
files or renaming/copying them must not create independent train/test examples.
Archive raw parts, meta, frame ledgers, videos and checksums before annotation.

For each arm record the existing sidecar's q, dq, reported effort, measured-state
freshness/age/status, actual transmitted MIT target/gains/feed-forward, command
age/count, bus counters, snapshot times, holds and faults. Keep both arms and
J8/gripper squeeze in the raw archive, although J8 is excluded from the seven-joint
estimators. Record software/firmware SHAs, motor types/limits, calibration and URDF
hashes, gains, gravity/controller configuration, speed limits, battery/fixture
identity, grasp, payload, ambient/motor temperatures and operator/session IDs.

Pilot target: at least six physically independent free-motion sessions per stable
payload/controller regime, around 10 minutes each if coverage permits. Use three
for train, one for validation, two for untouched test; collect independent contact
sessions assigned to validation/test in advance. These are planning targets, not
a power calculation or a guarantee that 10 minutes is sufficient. More windows
from one session do not replace independent sessions.

Free-motion blocks should include:

1. Slow static holds and smooth movements through the battery-task workspace,
   joint reversals, several speeds and coordinated multi-joint trajectories.
2. Left-only, right-only and simultaneous bimanual motion with the other arm
   parked or moving, without arm/fixture contact, human guidance or cable snagging.
3. Separate empty-hand and representative held-battery configurations. In the
   loaded regime the grasp remains stable; exclude pickup, closure, handover and
   release transitions from free-motion supervision. Name payload differences.
4. Cold/warm repeats and a fresh-session repeat of the same prescribed motion,
   so thermal drift and between-session repeatability can be measured.

An operator/video reviewer attests half-open `start_tick,stop_tick` free intervals
with identity, evidence and confidence. Unknown contact or external support is
not free. Do not automatically call all low-effort frames free, or train on task
contact sessions just because the residual appears small. Histories crossing an
unverified interval, missing row, hold, saturation, gain change or bad clock are
rejected; never impute zero effort or interpolate over them.

Before pooling sessions, verify decoded signs/units, fixed transmitted gains,
controller/mount/payload identity, time alignment and repeatability. The manifest
requires this comparability attestation. Nominal motor effort remains nominal;
absolute joint-torque error requires an independently calibrated reference and
its uncertainty, not just a matching signature.

## Contact trials and independent reference

Plan balanced right-only, left-only and shared bimanual contact trials, including
approach without contact, initial touch, alignment adjustment, insertion,
seating, withdrawal, stalled/retry cases and free-motion confounders. Cover
several fixture starts, speeds, grasps and temperatures. Randomize trial order
within approved operating conditions, retain every attempted trial, and keep
human interventions and aborts in the record. Do not deliberately create unsafe
jams or use a learned detector to decide operating limits.

During the full battery task distinguish pickup, handover, right-hand possession,
approach, alignment, initial slot contact, insertion, seating, release and recovery.
A left-arm fixture reaction and a right-arm insertion load need separate arm
labels and an any-contact label. A right-only estimator can legitimately miss a
left-only event. Report that limitation rather than changing the ground truth.

Use a synchronized instrumented fixture/load cell or F/T reference when possible,
plus clear body and wrist views. Log the reference's actual rate and acquisition
timestamps; aim for >=200 Hz for onset timing, subject to its verified bandwidth.
Video at 30 Hz alone has frame-scale uncertainty and may be occluded. Synchronize
with a visible/electrically recorded event; estimate clock offset and drift at
start/end. Gate 2A's frame ledger helps associate observations with frames, but
host read time is not camera exposure time or actuator acquisition time.

Two reviewers label independently without viewing detector outputs. Store:

- recording/session identity, episode/trial ID, arm, phase and evidence source;
- contact state 0/1/UNKNOWN for each assessed interval;
- earliest/latest plausible onset and offset, visibility and confidence;
- insertion depth/seating criterion, retention/electrical verification if used;
- drop, slip, retreat, retry, timeout, abort and human intervention;
- annotators, annotation revision, disagreement and adjudication.

Use interval bounds for uncertain onsets. Force magnitude should come from the
independent sensor, with its calibration and coordinate transform. Do not infer
contact from the effort threshold, NEXT, commanded gripper overlap, or apparent
position over the holder. Demonstration seating appearance alone is insufficient.

## Evaluation and rate decision

Freeze the session split and test manifests before model selection. Fit NEXT and
physics only on train free motion; fit input/target/noise scales on train only.
Choose H, optional smoothing and thresholds using validation sessions. Test labels
are scored once with those frozen settings. Report common-mask and per-method
availability, including contact events during warm-up or missing data. Bootstrap
uncertainty across sessions, not adjacent overlapping windows.

Record detection output availability time, sample acquisition/receive bounds and
compute duration. For onset `[lo,hi]` and emitted estimate time e, report latency
interval `[e-hi,e-lo]`, adding actual measured processing time if e only describes
snapshot availability. Report false detections before onset and misses through
the event end separately. A detection already active before contact is a false
positive, not a new zero-latency onset. The supplied helper reports the first
above-threshold sample within an event; event-state/false-alarm adjudication must
also inspect the preceding independent free interval.

Compare 30 Hz histories 10/15/30/50. If a higher-rate sidecar/reference recording
becomes available, downsample the SAME heldout sessions with causal decimation
and a documented anti-alias filter; include its group delay. This separates rate
loss from scene/payload changes. Measure precision/recall, false alarms per free
minute, event misses, onset latency intervals and phase/arm-specific results.
Predefine tolerable onset delay from the task's physical requirements. No such
physical tolerance has been measured here, so no universal 30 Hz pass threshold
or safety claim is invented.
