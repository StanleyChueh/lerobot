"""Offline checkpoint identity and evaluation-log search with explicit evidence scope."""

import json
from pathlib import Path

import numpy as np

from .data import digest


def audit(model_dir: Path, dataset: Path, roots: list[Path], output: Path) -> dict:
    """Compare small checkpoint artifacts to original dataset; never load VLA weights."""
    from safetensors.numpy import load_file

    api = json.loads((model_dir / "model_api.json").read_text())
    tree = json.loads((model_dir / "model_tree.json").read_text())
    train = json.loads((model_dir / "train_config.json").read_text())
    stats = json.loads((dataset / "meta/stats.json").read_text())
    norm = load_file(model_dir / "policy_preprocessor_step_5_normalizer_processor.safetensors")
    checks = {}
    for field in ("observation.state", "action"):
        checks[field] = {}
        for stat in ("count", "mean", "std", "min", "max"):
            a, b = np.asarray(stats[field][stat]), norm[field + "." + stat]
            checks[field][stat] = {
                "dataset_shape": list(a.shape),
                "checkpoint_shape": list(b.shape),
                "max_absolute_difference": float(np.max(np.abs(a - b))),
                "match_float32": bool(np.array_equal(a.astype(np.float32), b)),
            }
    searches = []
    for root in roots:
        scanned, hits = 0, []
        for path in sorted(root.rglob("*")) if root.exists() else []:
            if (
                not path.is_file()
                or path.suffix not in (".json", ".jsonl", ".csv", ".log", ".txt")
                or "tokenizer" in str(path)
                or path.stat().st_size > 5_000_000
            ):
                continue
            scanned += 1
            text = path.read_text(errors="replace").lower()
            if "battery" in text and any(k in text for k in ("smolvla", "checkpoint", "pretrained")):
                hits.append(
                    {
                        "path": str(path),
                        "sha256": digest(path),
                        "smolvla_mentioned": "smolvla" in text,
                        "groot_mentioned": "groot" in text,
                    }
                )
        searches.append({"root": str(root), "exists": root.exists(), "files_scanned": scanned, "hits": hits})
    model_blob = next(row for row in tree if row["path"] == "model.safetensors")
    matched = all(check["match_float32"] for field in checks.values() for check in field.values())
    result = {
        "checkpoint": api["id"],
        "revision": api["sha"],
        "model_weights_sha256_remote_lfs": model_blob["lfs"]["oid"],
        "weights_downloaded_or_executed": False,
        "training_dataset": train["dataset"],
        "normalizer_comparison": checks,
        "training_summary": {k: train[k] for k in ("seed", "steps", "batch_size", "output_dir")},
        "identity_conclusion": (
            "Train config uses all episodes; normalizer is float32-identical to original 38178-frame dataset"
            if matched
            and train["dataset"].get("episodes") is None
            and train["dataset"].get("exclude_episodes") is None
            else "Dataset/normalizer association requires review"
        ),
        "limits": "Dataset/base revision and training code SHA not pinned in original config; exact historical runtime unverified",
        "evaluation_log_search": searches,
        "associated_smolvla_evaluation_logs": "NOT LOCATED; do not substitute GR00T runs or unattributed test data",
        "small_file_sha256": {p.name: digest(p) for p in sorted(model_dir.iterdir()) if p.is_file()},
    }
    if output.exists():
        raise ValueError("Audit output exists")
    output.write_text(json.dumps(result, indent=2))
    return result
