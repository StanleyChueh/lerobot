"""One runnable comparison protocol; five methods share a common evaluation mask."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .compare import Physics, frame_metrics, fuse, magnitude, noise_scale, threshold
from .data import digest, read_manifest
from .model import Run


def compare(manifest: Path, run_root: Path, output: Path, labels_path: Path | None = None) -> dict:
    """Fit nuisance baselines on train, thresholds on val, report frozen test scores.

    Labels CSV uses session_id,tick,label (-1 unknown). Absent labels yield no
    contact metrics. Test free motion can have reconstruction summaries only.
    """
    if output.exists():
        raise ValueError("Comparison output exists")
    cfg, left = read_manifest(manifest, "left")
    _, right = read_manifest(manifest, "right")
    runs = {a: Run(run_root / a) for a in ("left", "right")}
    for run in runs.values():
        if run.provenance["manifest_sha256"] != digest(manifest):
            raise ValueError("Run was trained with a different split/manifest")
        for recording in cfg["recordings"]:
            root = manifest.parent / recording["path"]
            current = {p.name: digest(p) for p in [root / "meta.json", *sorted(root.glob("*.parquet"))]}
            if current != run.provenance["source_sha256"][str(recording["path"])]:
                raise ValueError("Recording content changed since training")
    groups = {"left": left, "right": right}
    physical = {a: Physics.fit(groups[a]["train"]) for a in groups}
    scales = {}
    for a, splits in groups.items():
        tr = splits["train"]
        scales[a] = {
            "raw": noise_scale([r.tau[r.valid & r.free] for r in tr]),
            "physics": noise_scale([physical[a].residual(r)[r.valid & r.free] for r in tr]),
            "next": noise_scale([runs[a].estimate(r, cfg["hz"])[r.free] for r in tr]),
        }
    tables = {"val": [], "test": []}
    methods = ["raw_effort", "physics_residual", "next_right", "next_left", "next_fusion"]
    labels = pd.read_csv(labels_path) if labels_path else None
    if labels is not None and labels.duplicated(["session_id", "tick"]).any():
        raise ValueError("Duplicate independent labels")
    for split in tables:
        for left_data, right_data in zip(left[split], right[split], strict=True):
            score = {}
            next_res = {
                a: runs[a].estimate(d, cfg["hz"]) for a, d in (("left", left_data), ("right", right_data))
            }
            for a, d in (("left", left_data), ("right", right_data)):
                score[a] = {
                    "raw": magnitude(d.tau, scales[a]["raw"]),
                    "physics": magnitude(physical[a].residual(d), scales[a]["physics"]),
                    "next": magnitude(next_res[a], scales[a]["next"]),
                }
            values = {
                "raw_effort": fuse(
                    score["left"]["raw"], score["right"]["raw"], left_data, right_data, cfg["hz"]
                ),
                "physics_residual": fuse(
                    score["left"]["physics"], score["right"]["physics"], left_data, right_data, cfg["hz"]
                ),
                "next_left": score["left"]["next"],
                "next_right": score["right"]["next"],
                "next_fusion": fuse(
                    score["left"]["next"], score["right"]["next"], left_data, right_data, cfg["hz"]
                ),
            }
            common = np.isfinite(np.stack(list(values.values()))).all(0)
            tab = pd.DataFrame(
                {
                    "session_id": left_data.identity,
                    "tick": left_data.ticks,
                    "t": left_data.times,
                    "available": np.maximum(left_data.available, right_data.available),
                    "free": left_data.free & right_data.free,
                    "common": common,
                    **values,
                }
            )
            if labels is not None:
                tab = tab.merge(
                    labels[["session_id", "tick", "label"]],
                    on=["session_id", "tick"],
                    how="left",
                    validate="one_to_one",
                )
                tab["label"] = tab["label"].fillna(-1)
                if not tab.label.isin([-1, 0, 1]).all() or (tab.free & (tab.label == 1)).any():
                    raise ValueError("Invalid labels or contact labels contradict free-motion attestation")
            tables[split].append(tab)
    val, test = (pd.concat(tables[s], ignore_index=True) for s in ("val", "test"))
    cuts = {
        m: threshold(val.loc[val.common & val.free, m].to_numpy(), cfg.get("false_positive_rate", 0.01))
        for m in methods
    }
    report = {
        "mock_only": left["train"][0].mock,
        "force_accuracy": "NOT MEASURED",
        "protocol": "train-only fit; validation free false-positive quantile; heldout common-mask test",
        "common_test_rows": int(test.common.sum()),
        "test_rows": len(test),
        "methods": {m: {"threshold": cuts[m], "available_rows": int(test[m].notna().sum())} for m in methods},
    }
    for m in methods:
        if labels is not None:
            report["methods"][m]["contact"] = frame_metrics(
                test[m].to_numpy(), test.label.to_numpy(), cuts[m], test.common.to_numpy()
            )
    output.mkdir(parents=True, exist_ok=False)
    for split, table in (("val", val), ("test", test)):
        table.to_parquet(output / f"{split}_scores.parquet", index=False)
    (output / "comparison.json").write_text(json.dumps(report, indent=2))
    np.savez(
        output / "physics_and_scales.npz",
        **{
            f"{a}_{k}": v
            for a in groups
            for k, v in ({"coefficients": physical[a].coefficients} | scales[a]).items()
        },
    )
    return report
