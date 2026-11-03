"""Independent NEXT parity/contract tests; entirely CPU and MOCK telemetry."""

import importlib
import json
import os
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from tools.force_aware.next_repro import OFFICIAL_SHA
from tools.force_aware.next_repro.compare import (
    Physics,
    frame_metrics,
    fuse,
    magnitude,
    noise_scale,
    onset_delays,
    threshold,
)
from tools.force_aware.next_repro.data import arm_data, digest, export_h5, read_manifest, windows
from tools.force_aware.next_repro.experiment import compare
from tools.force_aware.next_repro.mock import make_experiment
from tools.force_aware.next_repro.model import (
    MODEL,
    NextLSTM,
    ReplayStream,
    Run,
    collect,
    normalization,
    train,
)
from tools.force_aware.next_repro.phase import weights
from tools.force_aware.telemetry import load_session

FIXTURE = Path(__file__).parent / "fixtures/gate2a_mock"


@pytest.fixture
def experiment(tmp_path: Path) -> Path:
    return make_experiment(FIXTURE, tmp_path / "mock")


def test_gate2a_fixture_pinned_and_ordered() -> None:
    pin = json.loads((FIXTURE / "PIN.json").read_text())
    for file, sha in pin["files_sha256"].items():
        assert digest(FIXTURE / file) == sha
    session = load_session(FIXTURE)
    for arm, side in (("left", "L"), ("right", "R")):
        data = arm_data(session, arm, np.ones(len(session.rows), bool))
        assert data.names == tuple(f"{side}J{i}" for i in range(1, 8))
        for k in range(7):
            np.testing.assert_array_equal(
                data.x[data.valid, k], session.rows.loc[data.valid, f"{side}J{k + 1}.q"].astype(np.float32)
            )
        assert not data.valid[6] and not data.valid[90:96].any() and not data.valid[-1]
        x, y, ends = windows(data, 10, 30)
        assert len(x) > 40
        np.testing.assert_array_equal(x[0, -1], data.x[ends[0]])
        np.testing.assert_array_equal(y, data.tau[ends])
    right = arm_data(session, "right", np.ones(len(session.rows), bool))
    assert not right.valid[81]


@pytest.mark.parametrize(
    "column,value",
    [
        ("RJ2.state_age_s", -0.01),
        ("RJ2.cmd_age_s", -1),
        ("RJ2.cmd_age_s", 0),
        ("RJ2.cmd_n", 2),
        ("RJ2.cmd_age_s", 0.1),
        ("RJ2.state_fresh", 0),
        ("RJ2.stale", 1),
        ("RJ2.tau", np.nan),
        ("RJ2.q", np.nan),
        ("RJ2.cmd_q", np.nan),
        ("RJ2.tau", 54),
        ("RJ2.dq", 45),
        ("hold", 1),
        ("R.tap_ok", 0),
        ("R.bus_errors", 1),
        ("motor_fault", 1),
    ],
)
def test_invalid_rows_break_history(experiment: Path, column: str, value: float) -> None:
    session = load_session(experiment.parent / "train")
    session.rows.loc[40, column] = value
    data = arm_data(session, "right", np.ones(len(session.rows), bool))
    assert not data.valid[40]
    _, _, ends = windows(data, 10, 30)
    assert not set(range(40, 50)) & set(ends)
    assert 50 in ends and np.isnan(data.tau[40]).all()


def test_no_future_or_target_leakage(experiment: Path) -> None:
    s = load_session(experiment.parent / "train")
    free = np.ones(len(s.rows), bool)
    before = arm_data(s, "right", free)
    s.rows.loc[60:, ["RJ2.desired", "RJ2.sent"]] = 999
    np.testing.assert_array_equal(before.x, arm_data(s, "right", free).x)
    s.rows.loc[60:, "RJ2.cmd_q"] += 1
    np.testing.assert_array_equal(before.x[:60], arm_data(s, "right", free).x[:60])
    model = NextLSTM({"dropout": 0.0}).eval()
    x = torch.from_numpy(windows(before, 15, 30)[0][:2])
    with torch.inference_mode():
        np.testing.assert_array_equal(model(x).numpy(), model(x).numpy())


def test_gap_repeated_acquisition_and_free_boundaries(experiment: Path) -> None:
    s = load_session(experiment.parent / "train")
    s.rows.loc[40:, "t"] += 0.2
    data = arm_data(s, "right", np.ones(len(s.rows), bool))
    _, _, ends = windows(data, 10, 30)
    assert not set(range(40, 49)) & set(ends) and 49 in ends
    s.rows.loc[70, "RJ2.state_age_s"] += 1 / 30
    data = arm_data(s, "right", np.ones(len(s.rows), bool))
    assert not data.valid[70]
    data.free[100:110] = False
    _, _, ends = windows(data, 10, 30)
    assert not set(range(100, 119)) & set(ends) and 119 in ends
    with pytest.raises(ValueError):
        windows(data, 0, 30)


def test_manifest_split_copy_and_comparability(experiment: Path) -> None:
    cfg, groups = read_manifest(experiment, "right")
    assert len({groups[s][0].identity for s in groups}) == 3
    shutil.copytree(experiment.parent / "train", experiment.parent / "renamed")
    cfg["recordings"][1]["path"] = "renamed"
    experiment.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="Duplicate session"):
        read_manifest(experiment, "right")
    cfg["comparability"].pop("evidence")
    experiment.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="comparability"):
        read_manifest(experiment, "right")


def test_hardware_gain_and_mock_mismatch(experiment: Path) -> None:
    s = load_session(experiment.parent / "train")
    s.rows.loc[50:, "RJ1.cmd_kp"] = 60
    with pytest.raises(ValueError, match="gains changed"):
        arm_data(s, "right", np.ones(len(s.rows), bool))
    path = experiment.parent / "val/meta.json"
    meta = json.loads(path.read_text())
    meta["provenance"]["torque_calibration"] = "different"
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="hardware signature"):
        read_manifest(experiment, "right")


def test_train_normalization_checkpoint_and_comparison(experiment: Path, tmp_path: Path) -> None:
    torch.set_num_threads(1)
    _, groups = read_manifest(experiment, "right")
    xtr, ytr = collect(groups["train"], 15, 30)
    nrm = normalization(xtr, ytr)
    xva, yva = collect(groups["val"], 15, 30)
    assert not np.allclose(
        nrm["x_mean"], normalization(np.concatenate([xtr, xva + 100]), np.concatenate([ytr, yva]))["x_mean"]
    )
    for arm in ("left", "right"):
        metrics = train(
            experiment,
            arm,
            tmp_path / "runs" / arm,
            history=15,
            epochs=2,
            batch_size=64,
            model_config={"hidden_size": 16, "head_hidden": 16, "dropout": 0.0},
        )
        assert np.isfinite(metrics["train_loss"]).all() and metrics["mock_only"]
    run = Run(tmp_path / "runs/right")
    with np.load(tmp_path / "runs/right/normalization.npz") as norm:
        np.testing.assert_array_equal(norm["x_mean"], nrm["x_mean"])
    data = groups["test"][0]
    residual = run.estimate(data, 30)
    x, y, ends = windows(data, 15, 30, False)
    np.testing.assert_allclose(residual[ends], y - run.predict(x), atol=1e-6)
    assert np.isnan(residual[:14]).all()
    pulse = replace(data, tau=data.tau.copy())
    pulse.tau[60, 3] += 2
    difference = run.estimate(pulse, 30) - residual
    assert difference[60, 3] == pytest.approx(2, abs=1e-6)
    assert np.allclose(difference[14:60], 0) and np.allclose(difference[61:-1], 0)
    # A warmed buffer does not add H samples of artificial lag to an effort-only perturbation.
    event = onset_delays(
        np.abs(difference[:, 3]),
        data.times,
        data.available,
        [{"onset_lower": data.times[60] - 0.02, "onset_upper": data.times[60] - 0.02, "end": data.times[61]}],
        1,
    )[0]
    assert event["delay_lower_s"] == pytest.approx(0.0201)
    stream = ReplayStream(run, 30)
    for row in range(len(data.times)):
        value = stream.push(data, row)
        if row in ends:
            np.testing.assert_allclose(value, residual[row], atol=1e-6)
        else:
            assert value is None
    broken = replace(data, valid=data.valid.copy())
    broken.valid[60] = False
    stream = ReplayStream(run, 30)
    emitted = [stream.push(broken, row) for row in range(80)]
    assert all(value is None for value in emitted[60:75]) and emitted[75] is not None
    assert stream.push(replace(data, identity="new-session"), 80) is None
    with pytest.raises(ValueError, match="sample rate"):
        run.estimate(data, 50)
    with pytest.raises(ValueError, match="contract mismatch"):
        run.estimate(replace(data, arm="left"), 30)
    report = compare(experiment, tmp_path / "runs", tmp_path / "comparison")
    assert report["force_accuracy"] == "NOT MEASURED" and len(report["methods"]) == 5
    assert report["common_test_rows"] > 100
    assert not any("contact" in m for m in report["methods"].values())
    raw_path = experiment.parent / "test/part-00001.parquet"
    table = pd.read_parquet(raw_path)
    table.loc[50, "RJ1.q"] += 0.01
    table.to_parquet(raw_path, index=False)
    with pytest.raises(ValueError, match="content changed"):
        compare(experiment, tmp_path / "runs", tmp_path / "altered")


def test_physics_fusion_threshold_and_metrics(experiment: Path) -> None:
    _, groups = read_manifest(experiment, "right")
    _, lg = read_manifest(experiment, "left")
    data, left = groups["test"][0], lg["test"][0]
    physical = Physics.fit(groups["train"])
    score = magnitude(physical.residual(data), noise_scale([physical.residual(groups["train"][0])[:-1]]))
    left_score = np.ones(len(score))
    fused = fuse(left_score, score, left, data, 30)
    np.testing.assert_array_equal(fused[:-1], np.maximum(left_score, score)[:-1])
    missing = replace(left, valid=left.valid.copy())
    missing.valid[50] = False
    assert np.isnan(fuse(left_score, score, missing, data, 30)[50])
    with pytest.raises(ValueError):
        fuse(left_score, score, replace(left, identity="other"), data, 30)
    assert threshold(np.arange(100, dtype=float), 0.01) == 99
    result = frame_metrics(np.array([0, 2, 3, 0, 9]), np.array([0, 0, 1, 1, -1]), 1, np.ones(5, bool))
    assert (result["tp"], result["fp"], result["fn"], result["excluded"]) == (1, 1, 1, 1)
    delay = onset_delays(
        np.array([0, 0, 3]),
        np.array([0, 0.03, 0.06]),
        np.array([0.001, 0.031, 0.061]),
        [{"onset_lower": 0.02, "onset_upper": 0.04, "end": 0.1}],
        2,
    )[0]
    assert delay["delay_lower_s"] == pytest.approx(0.021)
    assert delay["delay_upper_s"] == pytest.approx(0.041)


def test_manual_phase_weights_do_not_retime_or_cross_split(tmp_path: Path) -> None:
    inv = tmp_path / "inventory.json"
    inv.write_text(
        json.dumps(
            {
                "episodes": [
                    {"episode_index": 0, "frames": 10, "split": "train"},
                    {"episode_index": 1, "frames": 10, "split": "val"},
                ]
            }
        )
    )
    annotations = tmp_path / "manual.csv"
    pd.DataFrame(
        [
            {
                "episode_index": ep,
                "start_frame": a,
                "stop_frame": b,
                "phase": phase,
                "annotator": "reviewer",
                "evidence": "mock video",
                "reviewed": True,
            }
            for ep in (0, 1)
            for a, b, phase in ((0, 3, "F"), (3, 6, "PC"), (6, 10, "C"))
        ]
    ).to_csv(annotations, index=False)
    result = weights(inv, annotations, tmp_path / "weights", chunk=3)
    anchors = pd.read_parquet(tmp_path / "weights/anchors.parquet")
    assert set(anchors.episode_index) == {0} and anchors.frame_index.max() == 7
    assert result["force_input"] is False and anchors.phase_probability.sum() == pytest.approx(1)
    assert anchors.loc[anchors.phase == "PC", "phase_probability"].iloc[0] == pytest.approx(
        5 * anchors.loc[anchors.phase == "F", "phase_probability"].iloc[0]
    )
    ann = pd.read_csv(annotations)
    ann["phase"] = "UNKNOWN"
    ann.to_csv(annotations, index=False)
    with pytest.raises(ValueError, match="manual video annotation"):
        weights(inv, annotations, tmp_path / "unknown", chunk=3)


def test_official_numerical_parity(experiment: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = os.environ.get("FACTR2_NEXT_SRC")
    if not source:
        pytest.skip("Set FACTR2_NEXT_SRC to pinned official repository root for independent parity")
    root = Path(source)
    assert (
        subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        == OFFICIAL_SHA
    )
    assert not subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"], text=True).strip()
    monkeypatch.syspath_prepend(str(root / "src/factr2_next"))
    official_models = importlib.import_module("factr2_next.training.models")
    official_data = importlib.import_module("factr2_next.training.dataset")
    official_train = importlib.import_module("factr2_next.training.train")
    official_load = importlib.import_module("factr2_next.inference.checkpoint")
    official_buffer = importlib.import_module("factr2_next.inference.history_buffer")
    torch.set_num_threads(1)
    cfg, groups = read_manifest(experiment, "right")
    data, history = groups["train"][0], 15
    x, y, _ = windows(data, history, cfg["hz"])
    export_h5(data, history, cfg["hz"], tmp_path / "train.h5")
    keys = {k: k for k in ("joint_pos", "joint_vel", "joint_cmd", "measured_joint_torque")}
    ds = official_data.NextTorqueDataset([tmp_path / "train.h5"], keys, history)
    np.testing.assert_array_equal(ds.x, x)
    np.testing.assert_array_equal(ds.y, y)
    expected = official_train.fit_normalization(ds.x, ds.y)
    for k, v in normalization(x, y).items():
        np.testing.assert_array_equal(v, expected[k])
    ours, official = NextLSTM(), official_models.build_model(MODEL, 21, 7, history)
    official.load_state_dict(ours.state_dict(), strict=True)
    ours.eval(), official.eval()
    a, b = torch.from_numpy(x[:4]).requires_grad_(), torch.from_numpy(x[:4]).requires_grad_()
    out_a, out_b = ours(a), official(b)
    torch.testing.assert_close(out_a, out_b, rtol=0, atol=0)
    out_a.square().mean().backward()
    out_b.square().mean().backward()
    torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
    for p, q in zip(ours.parameters(), official.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
    hb = official_buffer.HistoryBuffer(history)
    for i in range(history):
        hb.append(data.x[i, :7], data.x[i, 7:14], data.cmd[i])
    np.testing.assert_array_equal(hb.array(), x[0])
    train(experiment, "right", tmp_path / "run", history=history, epochs=1, batch_size=64)
    loaded, run = official_load.load_checkpoint(tmp_path / "run", "cpu"), Run(tmp_path / "run")
    with torch.inference_mode():
        z = torch.from_numpy((x[:4] - run.norm["x_mean"]) / run.norm["x_std"])
        pred = loaded.model(z).numpy() * run.norm["y_std"] + run.norm["y_mean"]
    np.testing.assert_array_equal(pred, run.predict(x[:4]))
