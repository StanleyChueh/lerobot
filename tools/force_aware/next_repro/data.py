"""Strict telemetry-to-NEXT contract, independent of ROS and the Gate 3A adapter."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..telemetry import Session, load_session


def digest(path: Path) -> str:
    """Hash a file without loading large recordings into memory."""
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class ArmData:
    """One arm of one session; invalid values stay NaN and never bridge windows."""

    identity: str
    arm: str
    names: tuple[str, ...]
    ticks: np.ndarray
    times: np.ndarray
    available: np.ndarray
    acquired: np.ndarray
    cmd: np.ndarray
    x: np.ndarray
    tau: np.ndarray
    valid: np.ndarray
    free: np.ndarray
    signature: str
    mock: bool


def arm_data(session: Session, arm: str, free: np.ndarray, hz: float = 30.0) -> ArmData:
    """Read by joint NAME, with the transmitted command preceding the measurement.

    No interpolation, zero filling, target actions, desired or sent positions.
    Ages are host receive ages; this cannot establish actuator acquisition time.
    """
    if arm not in ("left", "right") or not np.isfinite(hz) or hz <= 0:
        raise ValueError("Invalid arm or sample rate")
    rows, meta = session.rows, session.meta
    side = "L" if arm == "left" else "R"
    names = tuple(f"{side}J{i}" for i in range(1, 8))
    free = np.asarray(free, dtype=bool)
    if free.shape != (len(rows),):
        raise ValueError("Contact-free mask must cover every telemetry row")
    get = lambda f: rows[[f"{j}.{f}" for j in names]].to_numpy()  # noqa: E731
    q, dq, cmd, tau = (get(f).astype(np.float32) for f in ("q", "dq", "cmd_q", "tau"))
    ages, cmd_ages = get("state_age_s"), get("cmd_age_s")
    valid = (
        (rows.kind == 0)
        & (rows.snapshot_ok == 1)
        & (rows.hold == 0)
        & (rows.motor_fault == 0)
        & (rows[f"{side}.tap_ok"] == 1)
        & (rows[f"{side}.bus_errors"] == 0)
        & (rows[f"{side}.ctrl_frames"] == 0)
    ).to_numpy()
    drops = rows[f"{side}.rx_dropped"].to_numpy()
    valid &= np.isfinite(drops) & (drops == 0)  # conservative: a dropped-frame session needs recovery
    valid &= ((get("stale") == 0) & (get("state_fresh") == 1) & (get("status") == 1)).all(1)
    valid &= (
        (ages >= 0)
        & (ages <= meta["stale_s"])
        & (cmd_ages >= ages)
        & (cmd_ages <= 1.5 / hz)
        & (get("cmd_n") == 1)
    ).all(1)
    valid &= np.isfinite(
        np.concatenate([q, dq, cmd, tau, get("cmd_kp"), get("cmd_kd"), get("cmd_tau"), get("cmd_dq")], axis=1)
    ).all(1)
    gains = np.concatenate([get("cmd_kp"), get("cmd_kd")], axis=1)
    # Capture quantized, actually transmitted gains, not the configuration's pre-quantization gains.
    gain_rows = gains[valid]
    gain_ref = gain_rows[0] if len(gain_rows) else np.full(14, np.nan)
    if len(gain_rows) and not np.allclose(gain_rows, gain_ref, rtol=0, atol=1e-9):
        raise ValueError("Transmitted gains changed: split recording/configuration before fitting")
    for k, j in enumerate(names):
        limits = meta["decode_limits"]
        lim = limits[j] if j in limits else limits[meta["motor_types"][j]]
        pmax, vmax, tmax = (
            (float(lim[k]) for k in ("pMax", "vMax", "tMax"))
            if isinstance(lim, dict)
            else (float(v) for v in lim)
        )
        valid &= (
            (np.abs(q[:, k]) < pmax - 2 * pmax / 65535)
            & (np.abs(cmd[:, k]) < pmax - 2 * pmax / 65535)
            & (np.abs(dq[:, k]) < vmax - 2 * vmax / 4095)
            & (np.abs(tau[:, k]) < tmax - 2 * tmax / 4095)
            & (np.abs(get("cmd_tau")[:, k]) < tmax - 2 * tmax / 4095)
        )
    t = rows.t.to_numpy()
    available = t + rows.snapshot_s.to_numpy()
    acquired = t[:, None] - ages
    valid &= np.isfinite(available) & (available >= t)
    # Reject reordered or repeated host receive stamps; tolerate one floating point ulp.
    repeated = np.zeros(len(rows), bool)
    repeated[1:] = (np.diff(acquired, axis=0) <= 0).any(1)
    valid &= ~repeated
    x = np.concatenate([q, dq, cmd - q], axis=1)
    x[~valid], tau[~valid] = np.nan, np.nan
    prov = meta["provenance"]
    signature = json.dumps(
        {
            "motor_types": meta["motor_types"],
            "limits": meta["decode_limits"],
            "gains": gain_ref.tolist(),
            "calibration": prov.get("torque_calibration"),
            "calibration_sha256": prov.get("calibration_sha256"),
            "urdf_sha256": prov.get("urdf_sha256"),
            "openarm_can": prov.get("openarm_can"),
            "hz": hz,
        },
        sort_keys=True,
    )
    mock = bool(meta.get("mock_fixture") or prov.get("mock"))
    return ArmData(
        session.identity,
        arm,
        names,
        rows.tick.to_numpy(),
        t,
        available,
        acquired,
        cmd,
        x,
        tau,
        valid,
        free,
        signature,
        mock,
    )


def window_indices(data: ArmData, history: int, hz: float, free_only: bool = True) -> np.ndarray:
    """Return final row indices for contiguous causal windows, including the current row."""
    if history < 1 or not np.isfinite(hz) or hz <= 0:
        raise ValueError("History and sample rate must be positive")
    use = data.valid & (data.free if free_only else True)
    ends, run = [], 0
    for i in range(len(use)):
        contiguous = (
            i > 0
            and data.ticks[i] == data.ticks[i - 1] + 1
            and 0.5 / hz <= data.times[i] - data.times[i - 1] <= 1.5 / hz
        )
        run = (run + 1 if contiguous else 1) if use[i] else 0
        if run >= history:
            ends.append(i)
    return np.asarray(ends, dtype=np.int64)


def windows(data: ArmData, history: int, hz: float, free_only: bool = True) -> tuple:
    """Official float32 features and FINAL-row target, with output timestamps preserved."""
    ends = window_indices(data, history, hz, free_only)
    x = (
        np.stack([data.x[i - history + 1 : i + 1] for i in ends])
        if len(ends)
        else np.empty((0, history, 21), np.float32)
    )
    # Official H5 loading produces C-order windows; reduction order otherwise
    # changes float32 normalization despite element-for-element equal inputs.
    return np.ascontiguousarray(x), np.ascontiguousarray(data.tau[ends]), ends


def read_manifest(path: Path, arm: str) -> tuple[dict[str, Any], dict[str, list[ArmData]]]:
    """Require explicit independent sessions and a comparability attestation before transfer.

    Paths/renaming never create new sessions. Train, validation and test are all
    required; validation selects hyperparameters, test is not used for fitting.
    """
    cfg = json.loads(path.read_text())
    if cfg.get("schema") != "openarm-next-experiment/1":
        raise ValueError("Unsupported experiment manifest")
    comp = cfg.get("comparability", {})
    if not all(comp.get(k) for k in ("group", "attested_by", "evidence", "payload", "mount", "controller")):
        raise ValueError(
            "Explicit effort comparability attestation required (nominal effort is not calibrated)"
        )
    groups = {s: [] for s in ("train", "val", "test")}
    seen, signatures, mocks = set(), set(), set()
    for record in cfg["recordings"]:
        root = (path.parent / record["path"]).resolve()
        session = load_session(root)
        if not session.meta.get("closed"):
            raise ValueError("Only closed, complete recordings may enter a NEXT experiment")
        if session.identity in seen:
            raise ValueError("Duplicate session identity across experiment splits")
        seen.add(session.identity)
        free = np.zeros(len(session.rows), bool)
        for interval in record.get("free_intervals", []):
            a, b = interval["start_tick"], interval["stop_tick"]
            if (
                not interval.get("attested_by")
                or not interval.get("evidence")
                or not (0 <= a < b <= len(free))
            ):
                raise ValueError("Invalid or unattested contact-free interval")
            free[a:b] = True
        data = arm_data(session, arm, free, cfg["hz"])
        groups[record["split"]].append(data)
        signatures.add(data.signature)
        mocks.add(data.mock)
    if not all(groups.values()) or len(signatures) != 1 or len(mocks) != 1:
        raise ValueError("Need train/val/test with one hardware signature and no mock/real mixing")
    return cfg, groups


def export_h5(data: ArmData, history: int, hz: float, path: Path) -> None:
    """Official H5 view: one episode per contiguous valid contact-free run; never overwrite."""
    import h5py

    ends = window_indices(data, 1, hz)
    runs = np.split(
        ends,
        np.flatnonzero(
            (np.diff(ends) != 1)
            | (np.diff(data.times[ends]) > 1.5 / hz)
            | (np.diff(data.times[ends]) < 0.5 / hz)
        )
        + 1,
    )
    with h5py.File(path, "x") as out:
        for k, indices in enumerate(runs):
            if len(indices) < history:
                continue
            ep = out.create_group(f"ep_{k:04d}")
            ep.attrs["session_id"] = data.identity
            for name, value in (
                ("joint_pos", data.x[:, :7]),
                ("joint_vel", data.x[:, 7:14]),
                ("joint_cmd", data.cmd),
                ("measured_joint_torque", data.tau),
            ):
                group = ep.create_group(name)
                group.create_dataset("data", data=value[indices])
                group.create_dataset("timestamps", data=np.round(data.times[indices] * 1e9).astype(np.int64))
