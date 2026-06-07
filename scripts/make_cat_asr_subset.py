#!/usr/bin/env python3
"""Create deterministic small manifest subsets for CAT-ASR experiments."""

from __future__ import annotations

import argparse
import random
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_manifest", required=True)
    parser.add_argument("--output_manifest", required=True)
    parser.add_argument("--num_samples", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--mode",
        choices=["head", "random"],
        default="random",
        help="Subset selection mode. Use 'head' for the first N rows or "
        "'random' for a deterministic random sample.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    input_manifest = Path(args.input_manifest)
    output_manifest = Path(args.output_manifest)

    with open(input_manifest, "r", encoding="utf-8") as f:
        rows = [line.rstrip("\n") for line in f if line.strip() and not line.startswith("#")]

    if args.num_samples <= 0:
        raise ValueError("--num_samples must be > 0")
    if args.num_samples > len(rows):
        raise ValueError(
            f"Requested {args.num_samples} samples, but manifest only has {len(rows)} rows."
        )

    if args.mode == "head":
        subset = rows[: args.num_samples]
    else:
        rng = random.Random(args.seed)
        indices = sorted(rng.sample(range(len(rows)), args.num_samples))
        subset = [rows[idx] for idx in indices]

    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(output_manifest, "w", encoding="utf-8") as f:
        f.write("\n".join(subset))
        f.write("\n")

    print(f"Wrote {len(subset)} rows to {output_manifest}")


if __name__ == "__main__":
    main()
