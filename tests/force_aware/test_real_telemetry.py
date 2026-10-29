"""Actual Parquet contract and causal model tests; fixture is hardware-generated MOCK data."""

import json
import shutil
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from tools.force_aware.contact import (
    CausalContactClassifier,
    EffortResidualDetector,
    StateVelocityDetector,
    causal_windows,
    command_effort_diagnostic,
)
from tools.force_aware.telemetry import (
    COLUMNS,
    EpisodeFeatures,
    SessionNormalizer,
    align_episode,
    check_episode_boundaries,
    joint_names,
    load_session,
)

FIXTURE = Path(__file__).parent / "fixtures/hardware_mock"


def episode(directory: Path = FIXTURE / "session", **overrides: Any) -> EpisodeFeatures:
    arrays = np.load(FIXTURE / "episode.npz")
    options = {
        "episode": "mock/0",
        "states": arrays["states"],
        "state_names": arrays["names"].tolist(),
        "actions": arrays["actions"],
        "action_names": arrays["names"].tolist(),
        "timestamps": arrays["timestamps"],
    }
    return align_episode([load_session(directory)], **(options | overrides))


@pytest.fixture
def session_dir(tmp_path: Path) -> Path:
    shutil.copytree(FIXTURE / "session", tmp_path / "session")
    return tmp_path / "session"


def rewrite(directory: Path, change: Callable[[pd.DataFrame], Any]) -> None:
    path = next(directory.glob("*.parquet"))
    df = pd.read_parquet(path)
    change(df)
    df.to_parquet(path, index=False)


def test_actual_format_order_and_units() -> None:
    s = load_session(FIXTURE / "session")
    assert len(COLUMNS) == 340 and s.rows.shape[1] == 340
    e = episode()
    assert e.names[:4] == ("RJ1", "LJ1", "RJ2", "LJ2")
    arrays = np.load(FIXTURE / "episode.npz")
    mask = e.valid.all(1)
    assert mask.sum() >= 15
    np.testing.assert_array_equal(e.values["q"][mask].astype(np.float32), arrays["states"][mask])
    assert np.all(e.available_times >= e.times)
    with pytest.raises(ValueError):
        joint_names(["LJ1.pos"] * 16)


@pytest.mark.parametrize(
    "error", ["version", "columns", "dtype", "tick_gap", "tick_duplicate", "clock", "closure"]
)
def test_bad_session_contract(session_dir: Path, error: str) -> None:
    if error in ("version", "columns", "closure"):
        path = session_dir / "meta.json"
        meta = json.loads(path.read_text())
        if error == "version":
            meta["schema"] = "openarm_telemetry/2"
        elif error == "columns":
            meta["columns"] = meta["columns"][:-1]
        else:
            meta["rows"] += 1
        path.write_text(json.dumps(meta))
    else:

        def change(df: pd.DataFrame) -> None:
            if error == "dtype":
                df["LJ1.q"] = df["LJ1.q"].astype(np.float32)
            elif error == "tick_gap":
                df.loc[5, "tick"] = 100
            elif error == "tick_duplicate":
                df.loc[5, "tick"] = 4
            else:
                df.loc[5, "t"] = df.loc[4, "t"]

        rewrite(session_dir, change)
    with pytest.raises(ValueError):
        load_session(session_dir)


def test_target_shift_and_name_mapping() -> None:
    data = np.load(FIXTURE / "episode.npz")
    names = data["names"].tolist()
    reordered = episode(actions=data["actions"][:, ::-1], action_names=names[::-1])
    np.testing.assert_array_equal(reordered.values["q"], episode().values["q"])
    with pytest.raises(ValueError, match="two-dimensional"):
        episode(actions=data["actions"][0])
    with pytest.raises(ValueError, match="shift mismatch"):
        episode(actions=np.roll(data["actions"], 1, axis=0))
    with pytest.raises(ValueError, match="cadence"):
        episode(timestamps=np.arange(len(data["states"])) * 0.2)


def test_static_ambiguity_and_multiple_sessions(session_dir: Path) -> None:
    s = load_session(session_dir)
    other = replace(s, identity="other-session")
    data = np.load(FIXTURE / "episode.npz")
    with pytest.raises(ValueError, match="2 windows"):
        align_episode(
            [s, other],
            episode="0",
            states=data["states"],
            actions=data["actions"],
            state_names=data["names"].tolist(),
            action_names=data["names"].tolist(),
            timestamps=data["timestamps"],
        )

    def change(df: pd.DataFrame) -> None:
        for c in [c for c in df if c.endswith(".q")]:
            df[c] = 0.0

    rewrite(session_dir, change)
    with pytest.raises(ValueError, match="static holds"):
        episode(
            session_dir, states=np.zeros((3, 16)), actions=np.zeros((3, 16)), timestamps=np.arange(3) / 30
        )


@pytest.mark.parametrize(
    "column,value",
    [
        ("RJ2.stale", 1.0),
        ("RJ2.state_age_s", 0.2),
        ("RJ2.state_fresh", 0.0),
        ("R.tap_ok", 0.0),
        ("R.rx_dropped", 1.0),
        ("motor_fault", 1.0),
        ("RJ2.tau", np.nan),
        ("snapshot_ok", 0.0),
        ("hold", 1.0),
    ],
)
def test_missing_stale_masks_not_zero(session_dir: Path, column: str, value: float) -> None:
    rewrite(session_dir, lambda df: df.__setitem__(column, df[column].mask(df.index == 5, value)))
    e = episode(session_dir)
    assert not e.valid[5, 2] and np.isnan(e.values["tau"][5, 2])


def test_no_next_command_in_inputs(session_dir: Path) -> None:
    before = episode(session_dir)
    rewrite(
        session_dir, lambda df: df.__setitem__("RJ2.cmd_tau", df["RJ2.cmd_tau"].mask(df.index >= 8, 123.0))
    )
    after = episode(session_dir)
    for field in before.values:
        np.testing.assert_array_equal(before.values[field][:8], after.values[field][:8])
    with pytest.raises(ValueError):
        after.matrix(("desired",))
    with pytest.raises(ValueError):
        after.matrix(("sent",))


def test_command_witness_causality(session_dir: Path) -> None:
    rewrite(
        session_dir, lambda df: df.__setitem__("RJ2.cmd_age_s", df["RJ2.cmd_age_s"].mask(df.index == 5, -1.0))
    )
    with pytest.raises(ValueError, match="noncausal"):
        episode(session_dir)


def test_boundaries_and_train_only_normalization() -> None:
    e = episode()
    other = replace(
        e, session="heldout", episode="heldout/0", values={k: v + 100 for k, v in e.values.items()}
    )
    with pytest.raises(ValueError, match="overlap"):
        check_episode_boundaries([e, replace(e, episode="overlap")])
    with pytest.raises(ValueError):
        SessionNormalizer.fit(
            [e, other], fields=("q", "dq"), train_sessions={e.session}, heldout_sessions={"heldout"}
        )
    with pytest.raises(ValueError):
        SessionNormalizer.fit([e], fields=("q",), train_sessions={e.session}, heldout_sessions={e.session})
    norm = SessionNormalizer.fit(
        [e], fields=("q", "dq"), train_sessions={e.session}, heldout_sessions={"heldout"}
    )
    mean = norm.mean.copy()
    norm.transform(other)
    np.testing.assert_array_equal(norm.mean, mean)
    np.testing.assert_allclose(norm.mean, e.matrix(("q", "dq"))[e.valid.all(1)].mean(0))
    with pytest.raises(ValueError, match="ordering"):
        norm.transform(replace(other, names=other.names[::-1]))


def test_crashed_session_prefix_and_final_boundary(session_dir: Path) -> None:
    meta_path = session_dir / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["closed"] = False
    meta_path.write_text(json.dumps(meta))
    rewrite(session_dir, lambda df: df.drop(df.index[-1], inplace=True))
    assert len(load_session(session_dir).rows) == 22
    s = load_session(session_dir)
    data = np.load(FIXTURE / "episode.npz")
    names = data["names"].tolist()
    states = s.rows[[n.removesuffix(".pos") + ".q" for n in names]].to_numpy()
    with pytest.raises(ValueError, match="final target"):
        episode(session_dir, states=states, actions=np.zeros((22, 16)), timestamps=s.rows.t.to_numpy())


def test_baselines_synthetic_pipeline_only() -> None:
    e = episode()
    labels = {e.episode: (np.arange(len(e.times)) >= 10).astype(float)}
    train, holdout = {e.session}, {"heldout"}
    a = StateVelocityDetector.fit([e], labels, train_sessions=train, heldout_sessions=holdout, iterations=2)
    assert a.predict(e).shape == (20,)
    b = EffortResidualDetector.fit([e], labels, train_sessions=train, heldout_sessions=holdout)
    assert b.score(e).shape == (20,) and command_effort_diagnostic(e).shape == (20, 16)
    with pytest.raises(ValueError):
        EffortResidualDetector.fit([e], labels, train_sessions=train, heldout_sessions=train)
    norm = SessionNormalizer.fit(
        [e], fields=("q", "dq", "tau"), train_sessions=train, heldout_sessions=holdout
    )
    windows, indices = causal_windows(e, norm)
    assert windows.shape[1:] == (9, 48) and np.all(indices >= 8)
    net = CausalContactClassifier(48).cpu().eval()
    x = torch.from_numpy(np.nan_to_num(norm.transform(e))).float()
    with torch.no_grad():
        old = net(x)
        altered = x.clone()
        altered[12:] += 200
        torch.testing.assert_close(net(altered)[:12], old[:12], rtol=0, atol=0)
        torch.testing.assert_close(net(x), old, rtol=0, atol=0)
    assert sum(p.numel() for p in net.parameters()) < 10000
    assert b.training_sessions == frozenset(train)


def test_uncalibrated_effort_cannot_transfer_sessions() -> None:
    e = episode()
    other = replace(e, session="other", episode="other/0")
    with pytest.raises(ValueError, match="effort across sessions"):
        SessionNormalizer.fit(
            [e, other], fields=("tau",), train_sessions={e.session, "other"}, heldout_sessions={"test"}
        )
    norm = SessionNormalizer.fit([e], fields=("tau",), train_sessions={e.session}, heldout_sessions={"test"})
    with pytest.raises(ValueError, match="effort across sessions"):
        norm.transform(other)
    labels = {e.episode: np.zeros(len(e.times))}
    model = EffortResidualDetector.fit([e], labels, train_sessions={e.session}, heldout_sessions={"test"})
    with pytest.raises(ValueError, match="effort across sessions"):
        model.score(other)


def test_invalid_or_gapped_windows_and_model_gradient() -> None:
    e = episode()
    norm = SessionNormalizer.fit(
        [e], fields=("q", "dq"), train_sessions={e.session}, heldout_sessions={"test"}
    )
    _, healthy_indices = causal_windows(e, norm, length=3)
    times = e.times.copy()
    times[8:] += 0.5
    _, gapped_indices = causal_windows(replace(e, times=times), norm, length=3)
    assert 8 in healthy_indices and 8 not in gapped_indices and 9 not in gapped_indices
    assert np.all(gapped_indices >= 2)
    net = CausalContactClassifier(32).cpu()
    x = torch.tensor(np.nan_to_num(norm.transform(e)), dtype=torch.float32)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x), torch.zeros(len(x)))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_copy_does_not_create_independent_session(session_dir: Path) -> None:
    assert load_session(session_dir).identity == load_session(FIXTURE / "session").identity


def test_future_command_row_not_an_input(session_dir: Path) -> None:
    # Future row mutation never changes earlier command inputs.
    before = episode(session_dir)
    rewrite(session_dir, lambda df: df.__setitem__("RJ1.cmd_q", df["RJ1.cmd_q"].mask(df.index == 10, 9.0)))
    after = episode(session_dir)
    np.testing.assert_array_equal(before.values["cmd_q"][:10], after.values["cmd_q"][:10])


def test_position_and_delayed_score_controls() -> None:
    from tools.force_aware.contact import delay_scores

    e = episode()
    labels = {e.episode: (np.arange(len(e.times)) >= 10).astype(float)}
    position = StateVelocityDetector.fit(
        [e], labels, train_sessions={e.session}, heldout_sessions={"test"}, iterations=2, position_only=True
    )
    assert position.normalizer.fields == ("q",)
    x = np.arange(20, dtype=float)
    delayed = delay_scores(x, 3)
    assert np.isnan(delayed[:3]).all()
    np.testing.assert_array_equal(delayed[3:], x[:-3])
    assert np.isnan(delay_scores(x, 50)).all()
    with pytest.raises(ValueError):
        delay_scores(x, -1)
