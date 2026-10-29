"""Offline consumer of openarm_telemetry/1 at hardware commit 8377bbf.

No plugin, CAN, robot, policy, or training-pipeline imports. Row k+1 is used only
for target validation; all input features come from row k or earlier.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

SCHEMA = "openarm_telemetry/1"
HARDWARE_SHA = "8377bbf78b206aa5928a51b5bfaaaf97a2a818a3"
JOINTS = [f"{side}J{i}" for side in "LR" for i in range(1, 9)]
ROW_FIELDS = [
    "kind",
    "t",
    "t_wall",
    "obs_t0",
    "obs_read_s",
    "snapshot_ok",
    "snapshot_s",
    "hold",
    "motor_fault",
]
SIDE_FIELDS = ["tap_ok", "rx_dropped", "bus_errors", "ctrl_frames", "squeeze_tau"]
JOINT_FIELDS = [
    "q",
    "dq",
    "tau",
    "t_mos",
    "t_rotor",
    "status",
    "rx_n",
    "rx_age_s",
    "state_age_s",
    "state_fresh",
    "stale",
    "cmd_q",
    "cmd_dq",
    "cmd_kp",
    "cmd_kd",
    "cmd_tau",
    "cmd_n",
    "cmd_age_s",
    "sent",
    "desired",
]
COLUMNS = (
    ["tick", *ROW_FIELDS]
    + [f"{s}.{f}" for s in "LR" for f in SIDE_FIELDS]
    + [f"{j}.{f}" for j in JOINTS for f in JOINT_FIELDS]
)
# Explicit allowlist: neither desired/sent nor next-row commands can become inputs.
INPUT_FIELDS = ("q", "dq", "tau", "cmd_q", "cmd_dq", "cmd_kp", "cmd_kd", "cmd_tau")
Array = NDArray[np.float64]


def joint_names(names: list[str]) -> list[str]:
    """Validate the 16D dataset schema and map to telemetry identifiers by name."""
    mapped = [n.removesuffix(".pos") for n in names]
    if len(names) != 16 or set(mapped) != set(JOINTS) or any(not n.endswith(".pos") for n in names):
        raise ValueError("Expected 16 unique LJ/RJ .pos names")
    return mapped


@dataclass
class Session:
    """One validated session; never concatenate sessions before alignment."""

    identity: str
    rows: pd.DataFrame
    meta: dict[str, Any]


def load_session(directory: Path) -> Session:
    """Validate exact on-disk layout, types, ticks, clocks and session closure."""
    meta = json.loads((directory / "meta.json").read_text())
    layouts = {
        "schema": SCHEMA,
        "columns": COLUMNS,
        "joints": JOINTS,
        "row_fields": ROW_FIELDS,
        "side_fields": SIDE_FIELDS,
        "joint_fields": JOINT_FIELDS,
    }
    if any(meta.get(k) != v for k, v in layouts.items()):
        raise ValueError("Unsupported schema or layout (expected 340 columns)")
    if not 0 < meta.get("stale_s", 0) <= 0.05:
        raise ValueError("Invalid freshness threshold")
    if not isinstance(meta.get("provenance"), dict) or "torque_calibration" not in meta["provenance"]:
        raise ValueError("Missing explicit torque calibration provenance")
    if any(k not in meta for k in ("motor_types", "decode_limits", "gains")):
        raise ValueError("Missing effort configuration provenance")
    clock = meta.get("clock", {})
    if set(clock) != {"perf_counter", "time"} or not np.isfinite(list(clock.values())).all():
        raise ValueError("Missing session clock origin")
    frames = []
    for part in sorted(directory.glob("part-*.parquet")):
        table = pq.read_table(part)
        if table.column_names != COLUMNS or len(table.schema) != 340:
            raise ValueError("Parquet column layout mismatch")
        if any(f.type != (pa.int64() if f.name == "tick" else pa.float64()) for f in table.schema):
            raise ValueError("Parquet dtype mismatch")
        frames.append(table.to_pandas())
    if not frames:
        raise ValueError("No telemetry rows")
    rows = pd.concat(frames, ignore_index=True).sort_values("tick", kind="stable").reset_index(drop=True)
    if not np.array_equal(rows.tick.to_numpy(), np.arange(len(rows))):
        raise ValueError("Duplicate or missing ticks")
    t = rows.t.to_numpy()
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Nonmonotonic telemetry clock")
    if not np.isfinite(rows.t_wall).all():
        raise ValueError("Missing wall clock")
    if not rows.kind.isin([0.0, 1.0]).all() or not rows.snapshot_ok.isin([0.0, 1.0]).all():
        raise ValueError("Invalid row kind or snapshot flag")
    final = np.flatnonzero(rows.kind.to_numpy() == 1)
    if (len(final) and final.tolist() != [len(rows) - 1]) or (meta.get("closed") and len(final) != 1):
        raise ValueError("Invalid disconnect boundary")
    if meta.get("closed") and (meta.get("rows") != len(rows) or meta.get("parts") != len(frames)):
        raise ValueError("Incomplete closed session")
    if meta.get("errors", {}).get("writer", 0):
        raise ValueError("Writer errors require explicit recovery; session rejected")
    obs = rows[rows.kind == 0]
    if (
        not np.isfinite(obs[["obs_t0", "obs_read_s", "snapshot_s"]]).all().all()
        or ((obs.obs_t0 > obs.t) | (obs.obs_read_s < 0) | (obs.snapshot_s < 0)).any()
    ):
        raise ValueError("Invalid observation timing")
    # A copied session remains the SAME split identity; paths are not session IDs.
    origin = json.dumps(
        {"clock": clock, "first_t": float(t[0]), "first_wall": float(rows.t_wall.iloc[0])}, sort_keys=True
    )
    identity = "openarm-session:" + hashlib.sha256(origin.encode()).hexdigest()
    return Session(identity, rows, meta)


@dataclass(frozen=True)
class EpisodeFeatures:
    """Input-only episode arrays in dataset order; invalid measurements stay NaN."""

    session: str
    episode: str
    start_tick: int
    names: tuple[str, ...]
    times: Array
    available_times: Array
    values: dict[str, Array]
    valid: NDArray[np.bool_]
    provenance: dict[str, Any]

    def matrix(self, fields: tuple[str, ...]) -> Array:
        """Flatten only explicitly permitted, current-row input fields."""
        if not fields or any(f not in INPUT_FIELDS for f in fields):
            raise ValueError("Not an input field")
        return np.concatenate([self.values[f] for f in fields], axis=1)

    def effort_reference(self) -> str:
        """Restrict uncalibrated effort to its original session."""
        calibration = self.provenance.get("torque_calibration")
        if calibration is None:
            return self.session
        return json.dumps(
            {"calibration": calibration, "configuration": self.provenance["effort_configuration"]},
            sort_keys=True,
        )


def align_episode(
    sessions: list[Session],
    *,
    episode: str,
    states: Array,
    state_names: list[str],
    actions: Array,
    action_names: list[str],
    timestamps: Array,
    cadence_tolerance_s: float = 0.02,
) -> EpisodeFeatures:
    """Require one exact consecutive window globally; refuse static-hold ambiguity.

    Timestamp differences check cadence only; dataset-relative timestamps cannot
    identify a session. Following rows validate targets and NEVER supply features.
    """
    names = joint_names(state_names)
    action_joints = joint_names(action_names)
    states = np.asarray(states, dtype=np.float32)
    actions = np.asarray(actions, dtype=np.float32)
    if states.ndim != 2 or actions.ndim != 2:
        raise ValueError("Expected two-dimensional state/action arrays")
    if actions.shape[1] != 16:
        raise ValueError("Expected 16D action arrays")
    actions = actions[:, [action_joints.index(j) for j in names]]
    timestamps = np.asarray(timestamps, dtype=np.float64)
    count = len(states)
    if count < 2 or states.shape != (count, 16) or actions.shape != states.shape:
        raise ValueError("Expected at least two 16D frames")
    if not np.isfinite(states).all() or not np.isfinite(actions).all():
        raise ValueError("Nonfinite dataset values")
    if timestamps.shape != (count,) or not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
        raise ValueError("Invalid dataset timestamps")
    if not np.isfinite(cadence_tolerance_s) or cadence_tolerance_s < 0:
        raise ValueError("Invalid cadence tolerance")
    if len({s.identity for s in sessions}) != len(sessions):
        raise ValueError("Repeated session identity")
    hits = []
    for session in sessions:
        rows = session.rows
        q = rows[[f"{j}.q" for j in names]].to_numpy(dtype=np.float32)
        for start in np.flatnonzero((q == states[0]).all(axis=1)):
            stop = start + count
            if (
                stop <= len(rows)
                and (rows.kind.iloc[start:stop] == 0).all()
                and np.array_equal(q[start:stop].view(np.uint32), states.view(np.uint32))
            ):
                hits.append((session, int(start)))
    if len(hits) != 1:
        raise ValueError(f"Matched {len(hits)} windows; need exactly one (static holds may be ambiguous)")
    session, start = hits[0]
    rows = session.rows.iloc[start : start + count].reset_index(drop=True)
    following = session.rows.iloc[start + 1 : start + count + 1].reset_index(drop=True)
    if len(following) != count or not (following.kind == 0).all():
        raise ValueError("No observation-row witness for final target action")
    desired = following[[f"{j}.desired" for j in names]].to_numpy(dtype=np.float32)
    if not np.array_equal(desired, actions):
        raise ValueError("Target action does not equal next-row desired (shift mismatch)")
    if np.any(np.abs(np.diff(rows.t) - np.diff(timestamps)) > cadence_tolerance_s):
        raise ValueError("Dataset/telemetry cadence mismatch")
    available = (rows.t + rows.snapshot_s).to_numpy()
    # The next-row command is checked only as an audit witness for action k.
    command_times = following.t.to_numpy()[:, None] - following[[f"{j}.cmd_age_s" for j in names]].to_numpy()
    command_n = following[[f"{j}.cmd_n" for j in names]].to_numpy()
    if (
        not np.isfinite(command_times).all()
        or not (command_n == 1).all()
        or (command_times < available[:, None] - 0.001).any()
        or (command_times > following.t.to_numpy()[:, None]).any()
    ):
        raise ValueError("Ambiguous or noncausal target command witness")
    values = {field: rows[[f"{j}.{field}" for j in names]].to_numpy() for field in INPUT_FIELDS}
    valid = np.ones((count, 16), dtype=bool)
    for i, j in enumerate(names):
        side = j[0]
        age = rows[f"{j}.state_age_s"]
        cmd_age = rows[f"{j}.cmd_age_s"]
        valid[:, i] = (
            (rows.snapshot_ok == 1)
            & (rows.hold == 0)
            & (rows.motor_fault == 0)
            & (rows[f"{side}.tap_ok"] == 1)
            & (rows[f"{side}.rx_dropped"] == 0)
            & (rows[f"{side}.bus_errors"] == 0)
            & (rows[f"{side}.ctrl_frames"] == 0)
            & (rows[f"{j}.status"] == 1)
            & (rows[f"{j}.t_mos"] > 0)
            & (rows[f"{j}.stale"] == 0)
            & (rows[f"{j}.state_fresh"] == 1)
            & age.between(0, session.meta["stale_s"])
            & cmd_age.ge(0)
        ).to_numpy()
        valid[:, i] &= np.isfinite(np.stack([v[:, i] for v in values.values()])).all(axis=0)
    for value in values.values():
        value[~valid] = np.nan
    return EpisodeFeatures(
        session.identity,
        episode,
        start,
        tuple(names),
        rows.t.to_numpy(),
        available,
        values,
        valid,
        session.meta["provenance"]
        | {"effort_configuration": {k: session.meta[k] for k in ("motor_types", "decode_limits", "gains")}},
    )


def check_episode_boundaries(episodes: list[EpisodeFeatures]) -> None:
    """Reject overlapping mapped episodes within a session and duplicate episode IDs."""
    seen: set[tuple[str, int]] = set()
    ids: set[str] = set()
    for ep in episodes:
        if ep.episode in ids:
            raise ValueError("Duplicate episode identity")
        ids.add(ep.episode)
        ticks = {(ep.session, t) for t in range(ep.start_tick, ep.start_tick + len(ep.times))}
        if seen & ticks:
            raise ValueError("Episode windows overlap")
        seen |= ticks


@dataclass(frozen=True)
class SessionNormalizer:
    """Train-only statistics for named fields; splitting happens before fitting."""

    fields: tuple[str, ...]
    mean: Array
    scale: Array
    training_sessions: frozenset[str]
    names: tuple[str, ...]
    effort_reference: str | None

    @classmethod
    def fit(
        cls,
        episodes: list[EpisodeFeatures],
        *,
        fields: tuple[str, ...],
        train_sessions: set[str],
        heldout_sessions: set[str],
    ) -> "SessionNormalizer":
        """Require exactly the training sessions and disjoint validation/test sessions."""
        check_episode_boundaries(episodes)
        if (
            not train_sessions
            or train_sessions & heldout_sessions
            or {e.session for e in episodes} != train_sessions
        ):
            raise ValueError("Train/heldout session isolation violated")
        if len({e.names for e in episodes}) != 1:
            raise ValueError("Inconsistent feature joint ordering")
        references = {e.effort_reference() for e in episodes} if "tau" in fields else set()
        if len(references) > 1:
            raise ValueError("Uncalibrated or incompatible effort across sessions")
        arrays = [e.matrix(fields)[e.valid.all(axis=1)] for e in episodes]
        values = np.concatenate(arrays)
        if not len(values) or not np.isfinite(values).all():
            raise ValueError("No finite valid training rows")
        return cls(
            fields,
            values.mean(0),
            np.maximum(values.std(0), 1e-8),
            frozenset(train_sessions),
            episodes[0].names,
            next(iter(references)) if references else None,
        )

    def transform(self, episode: EpisodeFeatures) -> Array:
        """Use frozen training statistics, preserving invalid entries as NaN."""
        if episode.names != self.names:
            raise ValueError("Feature joint ordering mismatch")
        if self.effort_reference is not None and episode.effort_reference() != self.effort_reference:
            raise ValueError("Uncalibrated or incompatible effort across sessions")
        return (episode.matrix(self.fields) - self.mean) / self.scale
