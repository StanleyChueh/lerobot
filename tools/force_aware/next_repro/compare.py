"""Fair offline effort/contact comparison. Synthetic metrics are never force accuracy."""

from dataclasses import dataclass

import numpy as np

from .data import ArmData


def physics_basis(data: ArmData) -> np.ndarray:
    """Simple quasi-static gravity/friction proxy, not full rigid-body dynamics."""
    q, dq = data.x[:, :7], data.x[:, 7:14]
    return np.stack([np.ones_like(q), np.sin(q), np.cos(q), dq, np.tanh(dq / 0.02)], axis=-1)


@dataclass
class Physics:
    """Ridge fit on independently attested free-motion TRAIN samples only."""

    coefficients: np.ndarray
    signature: str

    @classmethod
    def fit(cls, records: list[ArmData]) -> "Physics":
        """No contact labels, validation rows, or future accelerations enter the fit."""
        if not records or len({r.signature for r in records}) != 1:
            raise ValueError("Need compatible training records")
        x = np.concatenate([physics_basis(r)[r.valid & r.free] for r in records])
        y = np.concatenate([r.tau[r.valid & r.free] for r in records])
        if len(x) < 6:
            raise ValueError("Need at least six free-motion rows")
        coefficients = np.stack(
            [np.linalg.solve(x[:, j].T @ x[:, j] + 1e-3 * np.eye(5), x[:, j].T @ y[:, j]) for j in range(7)]
        )
        return cls(coefficients, records[0].signature)

    def residual(self, data: ArmData) -> np.ndarray:
        """Return nominal effort residuals, leaving invalid samples NaN."""
        if data.signature != self.signature:
            raise ValueError("Physics configuration mismatch")
        return data.tau - np.einsum("tjk,jk->tj", physics_basis(data), self.coefficients)


def noise_scale(residuals: list[np.ndarray]) -> np.ndarray:
    """Training free-motion std with a numerical floor, never a physical calibration."""
    values = np.concatenate(residuals)
    values = values[np.isfinite(values).all(1)]
    if not len(values):
        raise ValueError("No finite residuals for train-only noise scale")
    return np.maximum(values.std(0), 1e-3)


def magnitude(residual: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Maximum absolute standardized joint effort; no arm or gripper cancellation."""
    return np.max(np.abs(residual) / scale, axis=1)


def fuse(
    left: np.ndarray, right: np.ndarray, left_data: ArmData, right_data: ArmData, hz: float
) -> np.ndarray:
    """Strict synchronized OR/max fusion. A missing/stale arm produces UNKNOWN."""
    if (
        left_data.identity != right_data.identity
        or not np.array_equal(left_data.ticks, right_data.ticks)
        or not np.array_equal(left_data.times, right_data.times)
    ):
        raise ValueError("Fusion requires the same telemetry session and tick")
    all_acquired = np.concatenate([left_data.acquired, right_data.acquired], axis=1)
    skew = np.ptp(all_acquired, axis=1)
    good = left_data.valid & right_data.valid & np.isfinite(skew) & (skew <= 1 / hz)
    out = np.maximum(left, right)
    out[~good] = np.nan
    return out


def threshold(free_validation_scores: np.ndarray, false_positive_rate: float = 0.01) -> float:
    """Choose on VALIDATION free-motion only; strict > handles quantile ties."""
    scores = free_validation_scores[np.isfinite(free_validation_scores)]
    if not len(scores) or not 0 < false_positive_rate < 1:
        raise ValueError("Need validation free scores and a false-positive budget in (0,1)")
    return float(np.quantile(scores, 1 - false_positive_rate, method="higher"))


def frame_metrics(scores: np.ndarray, labels: np.ndarray, cutoff: float, mask: np.ndarray) -> dict:
    """Binary contact labels only; -1/occluded/ambiguous frames stay unevaluated."""
    labels = np.asarray(labels)
    if labels.shape != scores.shape or not np.isin(labels, [-1, 0, 1]).all():
        raise ValueError("Need one independent -1/0/1 label per row")
    use = mask & np.isfinite(scores) & (labels >= 0)
    pred, truth = scores[use] > cutoff, labels[use] == 1
    tp, fp = int((pred & truth).sum()), int((pred & ~truth).sum())
    fn, tn = int((~pred & truth).sum()), int((~pred & ~truth).sum())
    divide = lambda a, b: a / b if b else None  # noqa: E731
    return {
        "n": int(use.sum()),
        "excluded": int(len(use) - use.sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": divide(tp, tp + fp),
        "recall": divide(tp, tp + fn),
        "f1": divide(2 * tp, 2 * tp + fp + fn),
        "free_false_positive_rate": divide(fp, fp + tn),
    }


def onset_delays(
    scores: np.ndarray, times: np.ndarray, available: np.ndarray, events: list[dict], cutoff: float
) -> list[dict]:
    """Report interval-bounded onset latency including logging availability; never backdate.

    Each independent event supplies lower/upper onset times and an end time.
    Missing detections remain misses. Compute time must be added by the caller.
    """
    out = []
    for event in events:
        lo, hi, end = (event[k] for k in ("onset_lower", "onset_upper", "end"))
        if not lo <= hi < end:
            raise ValueError("Invalid independently annotated event bounds")
        hits = np.flatnonzero(np.isfinite(scores) & (scores > cutoff) & (times >= lo) & (times <= end))
        if not len(hits):
            out.append({"miss": True})
        else:
            emitted = float(available[hits[0]])
            out.append(
                {
                    "miss": False,
                    "emitted": emitted,
                    "delay_lower_s": emitted - hi,
                    "delay_upper_s": emitted - lo,
                }
            )
    return out
