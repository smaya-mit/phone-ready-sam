#!/usr/bin/env python
"""Create data/coco_{eval,repro,calib}_ids.txt. Already done and committed: do NOT rerun."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from samphone import coco as C  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    splits = C.make_subset(seed=args.seed)
    print({k: (len(v), str(C.split_file(k))) for k, v in splits.items()})
