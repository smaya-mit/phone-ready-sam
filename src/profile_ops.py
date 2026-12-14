#!/usr/bin/env python
# AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
"""Per-operator profile and thread sweep of encoder files. Analysis, not results rows.

Writes JSON to results/profiles/<session>.json. Run it on the timing laptop in the final-run
session (plugged in, cool), right after benchmark.py, with the same --graph-opt the variant was
timed with.

Examples:
    uv run src/profile_ops.py --encoder models/l0_encoder.fp32_static.onnx \
        models/l0_encoder.w8a8_bc_mixed_k32.onnx --graph-opt disable all
    uv run src/profile_ops.py --encoder models/l0_encoder.w8a8_bc_mixed_k32.onnx \
        --graph-opt all --sweep 1 2 4 8
"""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from samphone.op_profile import op_times, thread_sweep  # noqa: E402
from samphone.profile import PhoneProfile  # noqa: E402
from samphone.results import SESSION_ID, env_info  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--encoder", nargs="+", required=True)
    ap.add_argument(
        "--graph-opt",
        nargs="+",
        default=[PhoneProfile.graph_optimization],
        help="one level for all encoders, or one per encoder",
    )
    ap.add_argument("--threads", type=int, default=PhoneProfile.threads)
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument(
        "--sweep", type=int, nargs="*", help="also time at these thread counts"
    )
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    opts = (
        args.graph_opt * len(args.encoder)
        if len(args.graph_opt) == 1
        else args.graph_opt
    )
    if len(opts) != len(args.encoder):
        ap.error("--graph-opt takes one level, or one per --encoder")

    env = env_info()
    out = {
        "session_id": SESSION_ID,
        "who": env["who"],
        "cpu": env["cpu"],
        "profiles": [],
    }
    for enc, opt in zip(args.encoder, opts):
        p = replace(PhoneProfile(), threads=args.threads, graph_optimization=opt)
        r = op_times(enc, p, runs=args.runs)
        out["profiles"].append(r)
        print(f"\n{r['encoder']}  [{r['profile']}]  run median {r['run_median_ms']} ms")
        print(
            f"  integer kernels {r['integer_share']:.0%}, Q/DQ conversions {r['convert_share']:.0%}"
        )
        for row in r["by_op_type"][:8]:
            print(
                f"  {row['op']:24s} {row['ms']:8.1f} ms  {row['share']:6.1%}  ({row['nodes']} nodes)"
            )
    if args.sweep:
        labels = {Path(e).name: e for e in args.encoder}
        out["thread_sweep"] = thread_sweep(
            labels, args.sweep, dict(zip(labels, opts)), runs=args.runs
        )
        print("\nthread sweep (median ms):")
        for row in out["thread_sweep"]:
            print(
                f"  {row['threads']} threads  {row['median_ms']:8.1f}  {row['encoder']}"
            )

    path = args.out or Path("results/profiles") / f"{SESSION_ID}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
