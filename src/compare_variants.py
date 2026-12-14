#!/usr/bin/env python
# AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
"""Paired mIoU difference between two variants on the same split.

Both variants segment the same objects, so compare per object (B - A) instead of two averages.
The 95% interval comes from resampling IMAGES (objects in one image aren't independent).
Reads the per-instance files eval_miou.py writes. When a variant has several runs on a split,
``pick_run`` chooses one; ``--run-a`` / ``--run-b`` name a session explicitly.

    uv run src/compare_variants.py --split select w8a8-bc-mixed-k32-nr w8a8-bc-sq-fold-mixed-k32-nr
    uv run src/compare_variants.py --split eval --run-a a4b25db83d fp32-4mask w8-fp16-bc
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from samphone.config import RESULTS_DIR  # noqa: E402


def session_of(path: Path) -> str:
    """'evit-sam-l0__fp32-4mask__eval__a4b25db83d-085cda.jsonl' -> 'a4b25db83d'"""
    return path.stem.split("__")[3].rsplit("-", 1)[0]


def n_rows(path: Path) -> int:
    """Per-instance rows in a run (objects x prompts); a partial run has fewer."""
    with path.open() as f:
        return sum(1 for line in f if line.strip())


def find_runs(
    model: str, variant: str, split: str, run: str | None = None
) -> list[Path]:
    """Every per-instance file for this variant and split, or only session ``run``'s."""
    runs = sorted(
        (RESULTS_DIR / "per_instance").glob(f"{model}__{variant}__{split}__*.jsonl")
    )
    if run:
        runs = [p for p in runs if session_of(p) == run]
    if not runs:
        which = f" in session {run}" if run else ""
        raise FileNotFoundError(f"no per-instance run for {variant} on {split}{which}")
    return runs


def pick_run(runs: list[Path]) -> Path:
    """Choose one file when a variant has several runs on a split.

    Don't use file mtimes: a git checkout gives every file the same time, so the choice would
    depend on filesystem order. (fp32-4mask on eval has a full run, a4b25db83d, 14,190 rows,
    and a partial Phase 1 run, 6133c6eb4b, 1,470 rows.)
    """
    if len(runs) == 1:
        return runs[0]
    # choose among several runs, or raise with a message naming the --run flags.
    counts = {p: n_rows(p) for p in runs}
    best = max(counts.values())
    top = [p for p in runs if counts[p] == best]
    if len(top) == 1:
        return top[0]
    raise SystemExit(
        f"several complete runs: {[session_of(p) for p in top]}; pass --run-a/--run-b"
    )


def load(path: Path) -> dict:
    rows = map(json.loads, path.read_text().splitlines())
    return {(r["image_id"], r["ann_id"], r["prompt"]): r["iou"] for r in rows}


def paired(a: dict, b: dict, prompt: str, n_boot: int = 5000, seed: int = 0) -> dict:
    """Mean (b - a) in mIoU points with a 95% image-bootstrap interval."""
    keys = [k for k in a if k[2] == prompt and k in b]
    imgs = sorted({k[0] for k in keys})
    idx = {img: i for i, img in enumerate(imgs)}
    sums, counts = np.zeros(len(imgs)), np.zeros(len(imgs))
    diffs = np.array([b[k] - a[k] for k in keys]) * 100
    for k, d in zip(keys, diffs):
        sums[idx[k[0]]] += d
        counts[idx[k[0]]] += 1
    rng = np.random.default_rng(seed)
    boot = [
        sums[s].sum() / counts[s].sum()
        for s in (rng.integers(0, len(imgs), len(imgs)) for _ in range(n_boot))
    ]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "prompt": prompt,
        "objects": len(keys),
        "images": len(imgs),
        "a_miou": round(float(np.mean([a[k] for k in keys]) * 100), 2),
        "b_miou": round(float(np.mean([b[k] for k in keys]) * 100), 2),
        "diff": round(float(diffs.mean()), 2),
        "ci95": [round(float(lo), 2), round(float(hi), 2)],
        "b_better": round(float(np.mean(diffs > 0.5)), 3),
        "b_worse": round(float(np.mean(diffs < -0.5)), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("a", help="variant A (reference)")
    ap.add_argument("b", help="variant B")
    ap.add_argument("--split", default="select")
    ap.add_argument("--model", default="evit-sam-l0")
    ap.add_argument("--run-a", help="session_id of A's run (when A has several)")
    ap.add_argument("--run-b", help="session_id of B's run (when B has several)")
    args = ap.parse_args()
    pa = pick_run(find_runs(args.model, args.a, args.split, args.run_a))
    pb = pick_run(find_runs(args.model, args.b, args.split, args.run_b))
    a, b = load(pa), load(pb)
    print(f"A = {pa.name}\nB = {pb.name}")
    for prompt in ("box", "point"):
        r = paired(a, b, prompt)
        sig = "" if r["ci95"][0] <= 0 <= r["ci95"][1] else "  (interval excludes 0)"
        print(
            f"{prompt:5s} A {r['a_miou']:.2f}  B {r['b_miou']:.2f}  B-A {r['diff']:+.2f} "
            f"[{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]{sig}  "
            f"({r['objects']} objects, {r['images']} images)"
        )


if __name__ == "__main__":
    main()
