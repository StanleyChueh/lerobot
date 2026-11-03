"""CPU-only reproduction of the released NEXT LSTM, loss and checkpoint format."""

import json
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn

from . import OFFICIAL_SHA
from .data import ArmData, digest, read_manifest, windows

MODEL = {
    "type": "lstm",
    "state_mode": "stateless",
    "hidden_size": 128,
    "num_layers": 2,
    "bidirectional": False,
    "head_hidden": 256,
    "head_layers": 2,
    "dropout": 0.1,
}


class NextLSTM(nn.Module):
    """Same state_dict names and operations as official LSTMRegressor (21 -> 7)."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        """Build the released two-layer recurrent backbone and regression head."""
        super().__init__()
        cfg = MODEL | (config or {})
        if cfg["type"] != "lstm" or cfg["state_mode"] != "stateless" or cfg["bidirectional"]:
            raise ValueError("This reproduction requires a stateless unidirectional LSTM")
        width, layers, drop = int(cfg["hidden_size"]), int(cfg["num_layers"]), float(cfg["dropout"])
        self.lstm = nn.LSTM(21, width, layers, batch_first=True, dropout=drop if layers > 1 else 0.0)
        head: list[nn.Module] = []
        for _ in range(max(0, int(cfg["head_layers"]) - 1)):
            head.extend([nn.Linear(width, int(cfg["head_hidden"])), nn.ReLU()])
            if drop > 0:
                head.append(nn.Dropout(drop))
            width = int(cfg["head_hidden"])
        head.append(nn.Linear(width, 7))
        self.head = nn.Sequential(*head)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reset hidden state on every window; supervise only its final timestep."""
        sequence, _ = self.lstm(x)
        return self.head(sequence[:, -1])


def normalization(x: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Official window-weighted training statistics; heldout data never enters."""
    if not len(x) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Need finite training windows")
    return {
        "x_mean": x.mean(axis=(0, 1)),
        "x_std": x.std(axis=(0, 1)) + 1e-6,
        "y_mean": y.mean(axis=0),
        "y_std": y.std(axis=0) + 1e-6,
    }


def collect(records: list[ArmData], history: int, hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Build windows separately before concatenation so no session can be bridged."""
    arrays = [windows(r, history, hz) for r in records]
    x, y = np.concatenate([a[0] for a in arrays]), np.concatenate([a[1] for a in arrays])
    if not len(x):
        raise ValueError("No contact-free windows at this history/rate")
    return x, y


def train(
    manifest: Path,
    arm: str,
    output: Path,
    *,
    history: int = 50,
    epochs: int = 20,
    batch_size: int = 2048,
    seed: int = 0,
    model_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Match RELEASED code: Adam 1e-3, normalized MSE, final epoch, CPU.

    The paper's AdamW/clipping/early stopping differ from this release. No VLA
    is instantiated. Test windows are never collected or used for normalization.
    """
    if epochs < 1 or batch_size < 1 or history < 1:
        raise ValueError("Positive epochs, batch size and history required")
    cfg, groups = read_manifest(manifest, arm)
    if output.exists():
        raise ValueError("Run directory exists; refusing overwrite")
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True)
    mcfg = MODEL | (model_config or {})
    xtr, ytr = collect(groups["train"], history, cfg["hz"])
    xva, yva = collect(groups["val"], history, cfg["hz"])
    norm = normalization(xtr, ytr)
    datasets = []
    for x, y in ((xtr, ytr), (xva, yva)):
        datasets.append(
            torch.utils.data.TensorDataset(
                torch.from_numpy((x - norm["x_mean"]) / norm["x_std"]),
                torch.from_numpy((y - norm["y_mean"]) / norm["y_std"]),
            )
        )
    loaders = [
        torch.utils.data.DataLoader(d, batch_size=batch_size, shuffle=(k == 0))
        for k, d in enumerate(datasets)
    ]
    model = NextLSTM(mcfg).cpu()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    metrics: dict[str, Any] = {
        "arm": arm,
        "train_loss": [],
        "val_loss": [],
        "mock_only": groups["train"][0].mock,
    }
    for _ in range(epochs):
        for k, loader in enumerate(loaders):
            model.train(k == 0)
            total, count = 0.0, 0
            with torch.set_grad_enabled(k == 0):
                for x, y in loader:
                    loss = nn.functional.mse_loss(model(x), y)
                    if k == 0:
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        optimizer.step()
                    total += loss.item() * len(x)
                    count += len(x)
            metrics["train_loss" if k == 0 else "val_loss"].append(total / count)
    output.mkdir(parents=True, exist_ok=False)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_size": 21,
            "output_size": 7,
            "history": history,
            "model": mcfg,
        },
        output / "model.pt",
    )
    np.savez(output / "normalization.npz", **norm)
    run_cfg = {
        "model": mcfg,
        "data": {"history": history, "hz": cfg["hz"]},
        "train": {
            "epochs": epochs,
            "batch_size": batch_size,
            "seed": seed,
            "device": "cpu",
            "learning_rate": 1e-3,
            "optimizer": "Adam",
        },
    }
    (output / "config.yaml").write_text(yaml.safe_dump(run_cfg))
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    provenance = {
        "official_sha": OFFICIAL_SHA,
        "arm": arm,
        "names": list(groups["train"][0].names),
        "manifest_sha256": digest(manifest),
        "manifest": cfg,
        "sessions": {k: [r.identity for r in rs] for k, rs in groups.items()},
        "signature": groups["train"][0].signature,
        "mock_only": groups["train"][0].mock,
        "source_sha256": {
            str(r["path"]): {
                p.name: digest(p)
                for p in [
                    manifest.parent / r["path"] / "meta.json",
                    *sorted((manifest.parent / r["path"]).glob("*.parquet")),
                ]
            }
            for r in cfg["recordings"]
        },
        "torch": torch.__version__,
        "numpy": np.__version__,
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2))
    return metrics


class Run:
    """Load our official-compatible checkpoint and preserve OpenArm provenance checks."""

    def __init__(self, directory: Path) -> None:
        """Restore weights, frozen normalization and explicit research provenance."""
        checkpoint = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
        self.history = int(checkpoint["history"])
        self.model = NextLSTM(checkpoint["model"]).cpu().eval()
        self.model.load_state_dict(checkpoint["model_state_dict"])
        with np.load(directory / "normalization.npz") as z:
            self.norm = {k: z[k].copy() for k in z.files}
        self.provenance = json.loads((directory / "provenance.json").read_text())

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Denormalize free-effort prediction; no recurrent state survives this call."""
        with torch.inference_mode():
            pred = self.model(torch.from_numpy((x - self.norm["x_mean"]) / self.norm["x_std"]))
        return pred.numpy() * self.norm["y_std"] + self.norm["y_mean"]

    def estimate(self, data: ArmData, hz: float) -> np.ndarray:
        """Residual at the SAME sample: tau_measured - tau_free_predicted."""
        if hz != self.provenance["manifest"]["hz"]:
            raise ValueError("Inference sample rate differs from training")
        if (
            data.arm != self.provenance["arm"]
            or data.signature != self.provenance["signature"]
            or data.mock != self.provenance["mock_only"]
        ):
            raise ValueError("Checkpoint arm/hardware/mock contract mismatch")
        x, y, ends = windows(data, self.history, hz, free_only=False)
        result = np.full_like(data.tau, np.nan)
        for a in range(0, len(x), 256):
            result[ends[a : a + 256]] = y[a : a + 256] - self.predict(x[a : a + 256])
        return result


class ReplayStream:
    """Causal row-at-a-time offline replay, resetting on session/gap/invalid samples."""

    def __init__(self, run: Run, hz: float) -> None:
        """Keep history only; hidden LSTM state is never carried between windows."""
        if hz != run.provenance["manifest"]["hz"]:
            raise ValueError("Stream sample rate differs from training")
        self.run, self.hz = run, hz
        self.rows: deque = deque(maxlen=run.history)
        self.previous: tuple | None = None

    def push(self, data: ArmData, row: int) -> np.ndarray | None:
        """Read this row and past state only; warm-up/missing estimates return None."""
        if data.arm != self.run.provenance["arm"] or data.signature != self.run.provenance["signature"]:
            raise ValueError("Stream/checkpoint contract mismatch")
        if data.mock != self.run.provenance["mock_only"]:
            raise ValueError("Stream mock/real mismatch")
        key = (data.identity, int(data.ticks[row]), float(data.times[row]))
        continuous = (
            self.previous is not None
            and key[0] == self.previous[0]
            and key[1] == self.previous[1] + 1
            and 0.5 / self.hz <= key[2] - self.previous[2] <= 1.5 / self.hz
        )
        if not continuous or not data.valid[row]:
            self.rows.clear()
        self.previous = key
        if not data.valid[row]:
            return None
        self.rows.append(data.x[row].copy())
        if len(self.rows) < self.run.history:
            return None
        return data.tau[row] - self.run.predict(np.stack(self.rows)[None])[0]
