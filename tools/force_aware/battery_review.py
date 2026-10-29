"""Read-only battery audit orchestration; reuses the pinned hardware diagnostics."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


def main() -> None:
    """Audit actual battery data and inventory scoped baseline provenance files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hardware-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--search-root", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.hardware_root.resolve()))
    from tools.dataset_diagnostics.loader import load_dataset
    from tools.dataset_diagnostics.technical import run_technical_checks

    view = load_dataset(root=args.dataset_root)
    checked = run_technical_checks(view, check_videos=False)
    searches = []
    for root in args.search_root:
        counts, matches = {}, []
        for pattern in ("train_config.json", "run_meta*.json", "summary.json", "trials.jsonl"):
            files = sorted(root.rglob(pattern)) if root.exists() else []
            counts[pattern] = len(files)
            for path in files:
                try:
                    content = path.read_text()
                    if "insertbattery" in content or "plugbattery" in content:
                        matches.append(str(path))
                except (OSError, UnicodeError):
                    continue
        searches.append(
            {"root": str(root), "inspected_counts": counts, "battery_mentions": sorted(set(matches))}
        )
    candidates = []
    hub = Path.home() / ".cache/huggingface/hub"
    for repo in sorted(hub.glob("models--*battery*")):
        ref = repo / "refs/main"
        if not ref.exists():
            continue
        sha = ref.read_text().strip()
        snapshot = repo / "snapshots" / sha
        files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshot.glob("*.json")}
        config_path = snapshot / "config.json"
        config = json.loads(config_path.read_text()) if config_path.exists() else {}
        candidates.append(
            {
                "cached_repo": repo.name,
                "sha": sha,
                "json_sha256": files,
                "policy_type": config.get("type"),
                "training_dataset": None,
                "status": "UNVERIFIED candidate; not substituted for insertion baseline",
            }
        )
    data = view.data
    durations = data.groupby("episode_index").size().to_numpy() / view.fps
    schema = args.hardware_root / "docs/force_aware/TELEMETRY_SCHEMA.md"
    result = {
        "baseline_identity": "UNKNOWN",
        "dataset_sha": json.loads((args.dataset_root / "api.json").read_text())["sha"],
        "episodes": view.info["total_episodes"],
        "frames": len(data),
        "fps": view.fps,
        "duration_s_min_median_max": [
            float(durations.min()),
            float(np.median(durations)),
            float(durations.max()),
        ],
        "state_names": view.names("observation.state"),
        "action_names": view.names("action"),
        "technical_scope": "all tabular shards and metadata video spans; not all video content",
        "checks": [c.to_dict() for c in checked],
        "baseline_search": searches,
        "cached_candidates": candidates,
        "schema_sha256": hashlib.sha256(schema.read_bytes()).hexdigest(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, default=_json))


def _json(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))


if __name__ == "__main__":
    main()
