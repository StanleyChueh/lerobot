"""Explicitly synthetic 30 Hz sessions: pipeline reproduction, never real data."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..telemetry import COLUMNS, JOINTS


def make_experiment(fixture: Path, output: Path, n: int = 180) -> Path:
    """Use Gate 2A schema with toy motion and distinct simulated clocks/seeds.

    No sockets, robot imports or physical force parameters. Distinct clocks are
    constructed ONLY for toy simulations, never to relabel copied recordings.
    """
    if output.exists() or n < 60:
        raise ValueError("Need a new mock directory and >=60 rows")
    base_meta = json.loads((fixture / "meta.json").read_text())
    output.mkdir(parents=True)
    recordings = []
    for seed, split in enumerate(("train", "val", "test")):
        meta = json.loads(json.dumps(base_meta))
        rng = np.random.default_rng(seed)
        t = 1000 + seed * 100 + np.arange(n) / 30
        cols = {k: np.zeros(n, np.float64) for k in COLUMNS}
        cols.update(
            {
                "tick": np.arange(n, dtype=np.int64),
                "t": t,
                "t_wall": t + 1790000000,
                "obs_t0": t - 0.002,
                "obs_read_s": np.full(n, 0.002),
                "snapshot_ok": np.ones(n),
                "snapshot_s": np.full(n, 0.0001),
            }
        )
        cols["kind"][-1] = 1
        for side in "LR":
            cols[f"{side}.tap_ok"][:] = 1
        for j in JOINTS:
            freq, phase = rng.uniform(0.2, 0.6), rng.uniform(0, 6)
            local_t = t - t[0]
            q = 0.25 * np.sin(freq * local_t + phase)
            dq = 0.25 * freq * np.cos(freq * local_t + phase)
            cmd = q + 0.01 * np.sin(local_t * 1.3 + phase)
            effort = 1.2 * np.sin(q + 0.2) + 0.05 * dq + 3 * (cmd - q)
            if split == "test" and j in ("RJ4", "LJ3"):
                effort[n // 2 : n // 2 + 15] += 2  # artificial additive perturbation
            values = {
                "q": q,
                "dq": dq,
                "cmd_q": cmd,
                "tau": effort,
                "t_mos": 30,
                "t_rotor": 30,
                "status": 1,
                "rx_n": 2,
                "rx_age_s": 0.0003,
                "state_age_s": 0.0003,
                "state_fresh": 1,
                "cmd_kp": 50,
                "cmd_kd": 2,
                "cmd_n": 1,
                "cmd_age_s": 0.03,
                "sent": cmd,
                "desired": cmd,
            }
            for field, value in values.items():
                cols[f"{j}.{field}"] = np.broadcast_to(value, (n,)).copy()
        folder = output / split
        folder.mkdir()
        table = pd.DataFrame(cols)[COLUMNS].astype(
            {k: "int64" if k == "tick" else "float64" for k in COLUMNS}
        )
        table.to_parquet(folder / "part-00001.parquet", index=False)
        meta.update(
            {
                "clock": {"perf_counter": float(t[0]), "time": float(t[0] + 1790000000)},
                "rows": n,
                "parts": 1,
                "closed": True,
                "mock_fixture": "Gate 3B toy simulation; no physical-force meaning",
            }
        )
        meta["provenance"]["mock"] = True
        (folder / "meta.json").write_text(json.dumps(meta, indent=2))
        intervals = (
            [
                {
                    "start_tick": 0,
                    "stop_tick": n - 1,
                    "attested_by": "synthetic generator",
                    "evidence": "toy equations without contact term",
                }
            ]
            if split != "test"
            else []
        )
        recordings.append({"path": split, "split": split, "free_intervals": intervals})
    manifest = {
        "schema": "openarm-next-experiment/1",
        "hz": 30,
        "false_positive_rate": 0.01,
        "comparability": {
            "group": "MOCK_ONLY",
            "attested_by": "synthetic generator",
            "evidence": "same toy equations; NOT physical calibration",
            "payload": "toy",
            "mount": "toy",
            "controller": "toy",
        },
        "recordings": recordings,
    }
    path = output / "experiment.json"
    path.write_text(json.dumps(manifest, indent=2))
    return path
