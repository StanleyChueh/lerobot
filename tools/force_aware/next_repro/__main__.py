"""Reproduce NEXT offline: train, compare, benchmark, phase-inventory, phase-weights."""

import argparse
import json
from pathlib import Path

from .battery import audit
from .benchmark import benchmark
from .experiment import compare
from .mock import make_experiment
from .model import train
from .phase import inventory, weights


def main() -> None:
    """Expose deliberately offline research commands only."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--manifest", type=Path, required=True)
    tr.add_argument("--arm", choices=["left", "right"], required=True)
    tr.add_argument("--output", type=Path, required=True)
    tr.add_argument("--history", type=int, default=50)
    tr.add_argument("--epochs", type=int, default=20)
    tr.add_argument("--batch-size", type=int, default=2048)
    tr.add_argument("--seed", type=int, default=0)
    cp = sub.add_parser("compare")
    cp.add_argument("--manifest", type=Path, required=True)
    cp.add_argument("--runs", type=Path, required=True)
    cp.add_argument("--labels", type=Path)
    cp.add_argument("--output", type=Path, required=True)
    bm = sub.add_parser("benchmark")
    bm.add_argument("--output", type=Path, required=True)
    bm.add_argument("--iterations", type=int, default=500)
    inv = sub.add_parser("phase-inventory")
    inv.add_argument("--dataset", type=Path, required=True)
    inv.add_argument("--output", type=Path, required=True)
    wt = sub.add_parser("phase-weights")
    wt.add_argument("--inventory", type=Path, required=True)
    wt.add_argument("--annotations", type=Path, required=True)
    wt.add_argument("--output", type=Path, required=True)
    wt.add_argument("--chunk", type=int, default=50)
    mk = sub.add_parser("mock")
    mk.add_argument("--fixture", type=Path, default=Path("tests/force_aware/fixtures/gate2a_mock"))
    mk.add_argument("--output", type=Path, required=True)
    ba = sub.add_parser("battery-audit")
    ba.add_argument("--model-dir", type=Path, required=True)
    ba.add_argument("--dataset", type=Path, required=True)
    ba.add_argument("--scan-root", type=Path, action="append", default=[])
    ba.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train":
        result = train(
            args.manifest,
            args.arm,
            args.output,
            history=args.history,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.seed,
        )
    elif args.command == "compare":
        result = compare(args.manifest, args.runs, args.output, args.labels)
    elif args.command == "benchmark":
        result = benchmark(args.output, args.iterations)
    elif args.command == "phase-inventory":
        result = inventory(args.dataset, args.output)
    elif args.command == "phase-weights":
        result = weights(args.inventory, args.annotations, args.output, chunk=args.chunk)
    elif args.command == "mock":
        result = {"mock_manifest": str(make_experiment(args.fixture, args.output))}
    else:
        result = audit(args.model_dir, args.dataset, args.scan_root, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
