"""Manual FIRST-inspired sample weighting for the ORIGINAL battery demonstrations."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import digest

DATASET_SHA = "24eb901651f35bbab3ff7c375ce2dcd05abb1c16"


def inventory(dataset: Path, output: Path) -> dict:
    """Inventory all 50 actual episodes and emit UNANNOTATED review intervals.

    Original data has no effort. No phases or physical contact are inferred from
    joint positions. This baseline changes sample probabilities only, not time.
    """
    if output.exists():
        raise ValueError("Inventory output exists")
    info = json.loads((dataset / "meta/info.json").read_text())
    paths = sorted(dataset.glob("data/chunk-*/file-*.parquet"))
    if not paths:
        raise ValueError("No actual dataset shards")
    provenance_path = Path(__file__).resolve().parents[3] / "docs/force_aware/evidence/provenance.json"
    pinned = json.loads(provenance_path.read_text())["datasets"]["openarm_insertbattery_lerobot_real_v00"]
    if pinned["sha"] != DATASET_SHA:
        raise ValueError("Original battery revision mismatch")
    for file in [dataset / "meta/info.json", *paths]:
        if digest(file) != pinned["sha256"].get(str(file.relative_to(dataset))):
            raise ValueError("Original battery file hash mismatch")
    data = pd.concat(
        [pd.read_parquet(p, columns=["episode_index", "frame_index", "timestamp"]) for p in paths],
        ignore_index=True,
    )
    if info["total_episodes"] != 50 or info["fps"] != 30 or data.episode_index.nunique() != 50:
        raise ValueError("Expected original 50-episode 30 Hz battery data")
    records = []
    for ep, rows in data.groupby("episode_index", sort=True):
        rows = rows.sort_values("frame_index")
        n = len(rows)
        if not np.array_equal(rows.frame_index, np.arange(n)):
            raise ValueError("Episode frame discontinuity")
        if not np.allclose(rows.timestamp, np.arange(n) / 30, atol=1e-4):
            raise ValueError("Episode timestamp discontinuity")
        records.append(
            {
                "episode_index": int(ep),
                "frames": n,
                "duration_s": n / 30,
                "split": "val" if int(ep) % 5 == 0 else "train",
            }
        )
    result = {
        "dataset": "ethanCSL/openarm_insertbattery_lerobot_real_v00",
        "revision": DATASET_SHA,
        "revision_verification": "All input shards and info.json verified against Gate 2B pinned hashes",
        "frames": len(data),
        "episodes": records,
        "session_isolation": "UNKNOWN: legacy recording session IDs unavailable; split is by episode only",
        "source_sha256": {
            str(p.relative_to(dataset)): digest(p) for p in [dataset / "meta/info.json", *paths]
        },
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "inventory.json").write_text(json.dumps(result, indent=2))
    pd.DataFrame(
        [
            {
                "episode_index": r["episode_index"],
                "start_frame": 0,
                "stop_frame": r["frames"],
                "phase": "UNKNOWN",
                "annotator": "",
                "evidence": "",
                "reviewed": False,
            }
            for r in records
        ]
    ).to_csv(output / "manual_phases.csv", index=False)
    return result


def weights(
    inventory_path: Path,
    annotations_path: Path,
    output: Path,
    phase_weights: tuple[float, float, float] = (1.0, 5.0, 5.0),
    chunk: int = 50,
) -> dict:
    """Create uniform and phase-weighted anchor distributions on identical TRAIN frames.

    Intervals are half-open. Split before constructing anchors. UNKNOWN anchors
    stay excluded from both arms of the comparison, never silently become free.
    A chunk must lie inside its episode; sampling never stitches trajectories.
    """
    if output.exists() or chunk < 1 or not np.isfinite(phase_weights).all() or min(phase_weights) <= 0:
        raise ValueError("Need new output, positive chunk and positive finite phase weights")
    inv = json.loads(inventory_path.read_text())
    ann = pd.read_csv(annotations_path, keep_default_na=False)
    known = {r["episode_index"] for r in inv["episodes"]}
    if not set(ann.episode_index) <= known:
        raise ValueError("Annotation names an unknown episode")
    anchors = []
    for record in inv["episodes"]:
        ep, n = record["episode_index"], record["frames"]
        phase = np.full(n, "UNKNOWN", dtype=object)
        covered = np.zeros(n, bool)
        for row in ann[ann.episode_index == ep].itertuples():
            a, b = int(row.start_frame), int(row.stop_frame)
            if not 0 <= a < b <= n or covered[a:b].any() or row.phase not in ("F", "PC", "C", "UNKNOWN"):
                raise ValueError("Invalid/overlapping manual phase interval")
            reviewed = str(row.reviewed).lower() == "true"
            if row.phase != "UNKNOWN" and (not reviewed or not row.annotator or not row.evidence):
                raise ValueError("Known phases require reviewed independent annotation evidence")
            phase[a:b], covered[a:b] = row.phase, True
        if not covered.all():
            raise ValueError("Explicitly annotate UNKNOWN gaps; do not imply free motion")
        if record["split"] == "train":
            for frame in range(max(0, n - chunk + 1)):
                if phase[frame] != "UNKNOWN":
                    anchors.append((ep, frame, phase[frame]))
    if not anchors:
        raise ValueError("No reviewed training anchors: manual video annotation is still required")
    table = pd.DataFrame(anchors, columns=["episode_index", "frame_index", "phase"])
    mapping = dict(zip(("F", "PC", "C"), phase_weights, strict=True))
    table["uniform_probability"] = 1 / len(table)
    w = table.phase.map(mapping).to_numpy(float)
    table["phase_probability"] = w / w.sum()
    output.mkdir(parents=True, exist_ok=False)
    table.to_parquet(output / "anchors.parquet", index=False)
    result = {
        "manual_only": True,
        "force_input": False,
        "chunk": chunk,
        "phase_weights": mapping,
        "inventory_sha256": digest(inventory_path),
        "annotations_sha256": digest(annotations_path),
        "eligible_train_anchors": len(table),
        "unknown_excluded": True,
        "expected_phase_mass": table.groupby("phase")["phase_probability"].sum().to_dict(),
    }
    (output / "sampling.json").write_text(json.dumps(result, indent=2))
    return result
