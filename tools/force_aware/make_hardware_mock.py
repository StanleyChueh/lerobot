"""Generate real-format mock Parquet using the pinned hardware producer and FakeWire.

Run using the hardware repository's existing environment (openarm_can codec only).
Robot package initializers are bypassed; socket construction is forbidden throughout.
"""

import argparse
import hashlib
import json
import socket
import subprocess
import sys
import time
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np

HARDWARE_SHA = "8377bbf78b206aa5928a51b5bfaaaf97a2a818a3"


def module(name: str, path: Path, source: bytes) -> types.ModuleType:
    """Compile immutable Git source without invoking plugin initializers."""
    result = types.ModuleType(name)
    result.__file__ = str(path)
    result.__package__ = name.rpartition(".")[0]
    sys.modules[name] = result
    exec(compile(source, str(path), "exec"), result.__dict__)
    return result


def main() -> None:
    """Create a socket-free hardware-generated mock session and episode arrays."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hardware-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.hardware_root.resolve()
    sha = HARDWARE_SHA
    source_paths = [
        "plugins/lerobot_robot_openarm_umeow/lerobot_robot_openarm_umeow/telemetry.py",
        "plugins/tests/telemetry_fakes.py",
    ]
    sources = {
        p: subprocess.check_output(["git", "-C", str(root), "show", sha + ":" + p]) for p in source_paths
    }
    source_hashes = {p: hashlib.sha256(content).hexdigest() for p, content in sources.items()}
    args.output.mkdir(parents=True, exist_ok=True)
    pkg = "lerobot_robot_openarm_umeow"
    sys.modules[pkg] = types.ModuleType(pkg)
    common = types.ModuleType(pkg + ".common")
    common.REPO_ROOT = root
    sys.modules[pkg + ".common"] = common
    with patch.object(socket, "socket", side_effect=AssertionError("Sockets forbidden in mock generator")):
        tel = module(pkg + ".telemetry", root / source_paths[0], sources[source_paths[0]])
        sys.modules[pkg].telemetry = tel
        fake = module("gate2b_hardware_fakes", root / source_paths[1], sources[source_paths[1]])
        wire = fake.FakeWire()
        arms = [
            tel._Arm(s, "fake_" + s, wire.taps[s], fake.SEND, fake.RECV, [f"{s}J{i}" for i in range(1, 9)])
            for s in "LR"
        ]
        meta = {
            "provenance": {
                "git_sha": sha,
                "torque_calibration": None,
                "mock": True,
                "source_sha256": source_hashes,
            },
            "motor_types": {j: str(fake.TYPES[int(j[2:]) - 1]) for j in tel.JOINTS},
            "decode_limits": fake.LIMITS,
            "gains": {s: {"kp": 50.0, "kd": 2.0} for s in "LR"},
        }
        producer = tel.MotorTelemetry(args.output, wire.channels, fake.LIMITS, arms, meta)
        robot = types.SimpleNamespace(
            _last_sent={},
            _last_desired={},
            _fault=None,
            _motor_fault=None,
            gripper_squeeze_tau={"L": 0.0, "R": 0.0},
        )
        states, actions, stamps = [], [], []
        names = [f"{s}J{i}.pos" for i in range(1, 9) for s in "RL"]
        try:
            for tick in range(22):
                t0 = time.perf_counter()
                obs = wire.read()
                producer.snapshot(obs, t0, time.perf_counter() - t0, robot)
                if tick < 20:
                    states.append([obs[n] for n in names])
                    stamps.append(time.perf_counter())
                command = {n: 0.01 * tick + 0.001 * i for i, n in enumerate(names)}
                if tick < 20:
                    actions.append([command[n] for n in names])
                wire.command(command, {}, {}, 50.0, 2.0)
                robot._last_sent = robot._last_desired = command
                time.sleep(0.003)
        finally:
            producer.close(robot)
        np.savez(
            args.output / "episode.npz",
            states=np.asarray(states, dtype=np.float32),
            actions=np.asarray(actions, dtype=np.float32),
            timestamps=np.asarray(stamps) - stamps[0],
            names=np.asarray(names),
        )
        (args.output / "session_path.txt").write_text(str(producer.dir.resolve()))
        (args.output / "MOCK_ONLY.json").write_text(
            json.dumps(
                {"hardware_sha": sha, "mock": True, "no_socket": True, "source_sha256": source_hashes},
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
