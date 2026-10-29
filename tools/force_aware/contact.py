"""Small CPU/offline contact baselines; no controller or physical-force claims."""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn

from .telemetry import Array, EpisodeFeatures, SessionNormalizer


def _labels(episode: EpisodeFeatures, labels: dict[str, Array]) -> Array:
    y = np.asarray(labels[episode.episode])
    if y.shape != (len(episode.times),) or not np.isin(y, [0, 1]).all():
        raise ValueError("Need binary independent contact labels for every frame")
    return y


@dataclass(frozen=True)
class StateVelocityDetector:
    """A: logistic regression on q/dq, deliberately exposing pose memorization."""

    normalizer: SessionNormalizer
    weights: Array
    bias: float

    @classmethod
    def fit(
        cls,
        episodes: list[EpisodeFeatures],
        labels: dict[str, Array],
        *,
        train_sessions: set[str],
        heldout_sessions: set[str],
        iterations: int = 100,
        position_only: bool = False,
    ) -> "StateVelocityDetector":
        """Fit on train sessions only; callers supply independently sourced labels."""
        normalizer = SessionNormalizer.fit(
            episodes,
            fields=("q",) if position_only else ("q", "dq"),
            train_sessions=train_sessions,
            heldout_sessions=heldout_sessions,
        )
        x = np.concatenate([normalizer.transform(e)[e.valid.all(1)] for e in episodes])
        y = np.concatenate([_labels(e, labels)[e.valid.all(1)] for e in episodes])
        if set(y.tolist()) != {0, 1} or iterations < 1:
            raise ValueError("Training needs both label classes and positive iterations")
        weights = np.zeros(x.shape[1])
        bias = 0.0
        for _ in range(iterations):
            error = 1 / (1 + np.exp(-np.clip(x @ weights + bias, -30, 30))) - y
            weights -= 0.05 * (x.T @ error / len(x) + 0.001 * weights)
            bias -= 0.05 * float(error.mean())
        return cls(normalizer, weights, bias)

    def predict(self, episode: EpisodeFeatures) -> Array:
        """Return probabilities, preserving invalid rows as NaN."""
        x = self.normalizer.transform(episode)
        return 1 / (1 + np.exp(-np.clip(x @ self.weights + self.bias, -30, 30)))


def physical_basis(episode: EpisodeFeatures) -> Array:
    """Quasi-static per-joint gravity/friction proxy, not an identified rigid-body model."""
    q, dq = episode.values["q"], episode.values["dq"]
    return np.stack([np.ones_like(q), np.sin(q), np.cos(q), dq, np.tanh(dq / 0.02)], axis=-1)


@dataclass(frozen=True)
class EffortResidualDetector:
    """B: reported effort minus fitted sinusoidal gravity and viscous/Coulomb friction."""

    coefficients: Array
    noise: Array
    training_sessions: frozenset[str]
    names: tuple[str, ...]
    max_speed: float
    effort_reference: str

    @classmethod
    def fit(
        cls,
        episodes: list[EpisodeFeatures],
        labels: dict[str, Array],
        *,
        train_sessions: set[str],
        heldout_sessions: set[str],
        max_speed: float = 0.5,
    ) -> "EffortResidualDetector":
        """Identify only from independently labelled contact-free TRAIN rows."""
        # Reuse exact session/episode isolation checks; no heldout noise-floor fitting.
        SessionNormalizer.fit(
            episodes,
            fields=("q", "dq", "tau"),
            train_sessions=train_sessions,
            heldout_sessions=heldout_sessions,
        )
        if not np.isfinite(max_speed) or max_speed <= 0:
            raise ValueError("Need positive quasi-static speed bound")
        basis, efforts = [], []
        for e in episodes:
            mask = e.valid.all(1) & (_labels(e, labels) == 0) & (np.abs(e.values["dq"]) <= max_speed).all(1)
            basis.append(physical_basis(e)[mask])
            efforts.append(e.values["tau"][mask])
        x, y = np.concatenate(basis), np.concatenate(efforts)
        if len(x) < 6:
            raise ValueError("Insufficient valid contact-free training rows")
        coefficients = np.stack(
            [np.linalg.solve(x[:, j].T @ x[:, j] + 0.001 * np.eye(5), x[:, j].T @ y[:, j]) for j in range(16)]
        )
        residual = y - np.einsum("tjk,jk->tj", x, coefficients)
        # Firmware resolution is NOT calibration; floor merely prevents division by zero.
        noise = np.maximum(np.std(residual, axis=0), 1e-3)
        return cls(
            coefficients,
            noise,
            frozenset(train_sessions),
            episodes[0].names,
            max_speed,
            episodes[0].effort_reference(),
        )

    def residual(self, episode: EpisodeFeatures) -> Array:
        """Return uncalibrated effort residual; fast-motion frames are ineligible."""
        if episode.names != self.names:
            raise ValueError("Joint ordering differs from fit")
        if episode.effort_reference() != self.effort_reference:
            raise ValueError("Uncalibrated or incompatible effort across sessions")
        result = episode.values["tau"] - np.einsum("tjk,jk->tj", physical_basis(episode), self.coefficients)
        result[(np.abs(episode.values["dq"]) > self.max_speed).any(1)] = np.nan
        return result

    def score(self, episode: EpisodeFeatures) -> Array:
        """Maximum arm-joint standardized residual, excluding gripper J8 squeeze."""
        arms = [i for i, j in enumerate(self.names) if not j.endswith("8")]
        return np.max(np.abs(self.residual(episode)[:, arms]) / self.noise[arms], axis=1)


def command_effort_diagnostic(episode: EpisodeFeatures) -> Array:
    """Check motor-law agreement using PRECEDING command; not an external-force observer."""
    v = episode.values
    return v["tau"] - (
        v["cmd_kp"] * (v["cmd_q"] - v["q"]) + v["cmd_kd"] * (v["cmd_dq"] - v["dq"]) + v["cmd_tau"]
    )


class CausalContactClassifier(nn.Module):
    """C: tiny causal temporal CNN. Fresh forward per episode; no hidden session state."""

    def __init__(self, input_dim: int, hidden_dim: int = 16) -> None:
        """Build a nine-frame receptive field with two left-padded kernel-five layers."""
        super().__init__()
        self.first = nn.Conv1d(input_dim, hidden_dim, 5)
        self.second = nn.Conv1d(hidden_dim, hidden_dim, 5)
        self.readout = nn.Conv1d(hidden_dim, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return per-frame logits for ONE finite (time,features) episode."""
        if x.ndim != 2 or not len(x) or not torch.isfinite(x).all():
            raise ValueError("Require one finite episode; drop invalid windows before inference")
        y = x.T.unsqueeze(0)
        y = functional.relu(self.first(functional.pad(y, (4, 0))))
        y = functional.relu(self.second(functional.pad(y, (4, 0))))
        return self.readout(y)[0, 0]


def causal_windows(
    episode: EpisodeFeatures, normalizer: SessionNormalizer, *, length: int = 9, max_gap_s: float = 0.06
) -> tuple[Array, np.ndarray]:
    """Return only full valid past-to-present windows from this episode, with end indices."""
    if length < 1 or not np.isfinite(max_gap_s) or max_gap_s <= 0:
        raise ValueError("Invalid window bounds")
    x = normalizer.transform(episode)
    windows, indices = [], []
    for end in range(length - 1, len(x)):
        start = end - length + 1
        if (
            np.isfinite(x[start : end + 1]).all()
            and (np.diff(episode.times[start : end + 1]) <= max_gap_s).all()
        ):
            windows.append(x[start : end + 1])
            indices.append(end)
    return (
        np.stack(windows) if windows else np.empty((0, length, x.shape[1])),
        np.asarray(indices, dtype=int),
    )


def delay_scores(scores: Array, frames: int) -> Array:
    """Offline latency control: shift past scores forward, never wrap future scores."""
    if scores.ndim != 1 or not isinstance(frames, int) or frames < 0:
        raise ValueError("Need a 1D score trace and nonnegative integer delay")
    delayed = np.full(len(scores), np.nan)
    if frames == 0:
        return scores.copy()
    if frames < len(scores):
        delayed[frames:] = scores[:-frames]
    return delayed
