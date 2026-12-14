#!/usr/bin/env python
# AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
"""Pool the one-model-per-tab bench results of one demo/web/test/bench_steps.html run.

Each tab posts its own results/device_bench/raw_*.json with meta.tag = "<run>-p<pass>". This
pools every pass of one run per model (all timed encodes and load times together) and writes one
JSON in bench.html's format, for scripts/log_device_bench.py:

    uv run scripts/combine_device_bench.py 20261211T1145 > /tmp/bench.json
    uv run scripts/log_device_bench.py /tmp/bench.json --device "iPhone 16 Pro Max (iOS 18.7, Safari 26.5)"
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "device_bench"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "run", help="the run id shown on the launcher page, e.g. 20261211T1145"
    )
    args = ap.parse_args()
    runs = []
    for f in sorted(RAW.glob("raw_*.json")):
        d = json.loads(f.read_text())
        tag = d["meta"].get("tag", "")
        if tag.startswith(args.run + "-p"):
            runs.append((f.name, d))
    if not runs:
        sys.exit(f"no raw bench files tagged {args.run}-p*")
    pooled, order, steps = {}, [], []
    for name, d in runs:
        for r in d["results"]:
            k = r["key"]
            if k not in pooled:
                pooled[k] = {
                    **r,
                    "times_ms": [],
                    "ready_ms": [],
                    "crashes": 0,
                    "error": None,
                }
                order.append(k)
            p = pooled[k]
            p["times_ms"] += r.get("times_ms") or []
            p["ready_ms"] += r.get("ready_ms") or []
            p["crashes"] += r.get("crashes") or 0
            p["error"] = p["error"] or r.get("error")
            if p.get("cosine_vs_laptop") is None:  # a crashed pass has none
                p["cosine_vs_laptop"] = r.get("cosine_vs_laptop")
            steps.append(
                {
                    "file": name,
                    "tag": d["meta"]["tag"],
                    "date": d["meta"]["date"],
                    "key": k,
                    "median_ms": r.get("median_ms"),
                    "crashes": r.get("crashes"),
                }
            )
    results = []
    for k in order:
        p = pooled[k]
        t, rd = np.array(p["times_ms"]), np.array(p["ready_ms"])
        results.append(
            {
                **p,
                "median_ms": float(np.percentile(t, 50)) if t.size else None,
                "p10_ms": float(np.percentile(t, 10)) if t.size else None,
                "p90_ms": float(np.percentile(t, 90)) if t.size else None,
                "ready_ms_median": float(np.median(rd)) if rd.size else None,
                "n_runs": int(t.size),
            }
        )
    meta = {
        **runs[0][1]["meta"],
        "tag": args.run,
        "rounds": len({s["tag"] for s in steps}),
        "protocol": "one model per fresh tab (test/bench_steps.html), passes pooled",
        "steps": steps,
    }
    json.dump({"meta": meta, "results": results}, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
