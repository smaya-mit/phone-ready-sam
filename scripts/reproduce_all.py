#!/usr/bin/env python
# AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
"""Push-the-button reproduction: models, every variant, accuracy, timing, mobile check, profile,
then a summary table and the report's figures.

    uv sync --group torch
    uv run scripts/reproduce_all.py                 # everything (~5-6 h on an Apple-silicon laptop, longer on x86)
    uv run scripts/reproduce_all.py --quick         # 100 eval images instead of 1,000 (~1.5 h)
    uv run scripts/reproduce_all.py --dry-run       # print the commands only

It only chains the project's own scripts, so every number comes from the same code as the
report: scripts/download_models.py, src/compress.py, src/eval_miou.py, src/benchmark.py,
src/profile_ops.py and scripts/make_poster_figures.py.

Steps (pick some with --steps, e.g. --steps table,figures):
    models     official ONNX files + the two FP32 base files (needs `uv sync --group torch`)
    build      every encoder variant into models/ (skips files that exist; ~25 min)
    baselines  accuracy and timing for FP32 L0, EdgeSAM-3x and EdgeSAM
    accuracy   mIoU of every built variant on the eval split (~12 min each at 1,000 images)
    timing     phone-profile latency of every timed variant, FP32 re-timed before each (~1 min each)
    mobile     ORT's static NNAPI / Core ML check for every built encoder
    profile    per-operator profile of FP32 and the headline (where the time goes)
    table      summary of this run next to the reported numbers -> <out>/summary.md
    figures    the report's figures, redrawn from results/ -> <out>/figures/

Every measurement is appended to results/results.csv with this run's session id (--session),
as the project's rules require. Timing needs a laptop with at least 4 physical cores,
plugged in, cool and otherwise idle. A test run you don't want to keep can be undone with
`git checkout results/ && git clean -fd results/per_instance`.

The figures step redraws the report's figures from the reported sessions in results/ (the ones
the report cites), not from this run; compare this run with them in summary.md.
"""

from __future__ import annotations

import argparse
import csv
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

STEPS = (
    "models",
    "build",
    "baselines",
    "accuracy",
    "timing",
    "mobile",
    "profile",
    "table",
    "figures",
)
QUICK_IMAGES = 100
REPORTED_TIMING = "final_jack_1129"  # official latency session
BASE_ENCODER = ROOT / "models" / "l0_encoder.fp32_static.onnx"
BASE_DECODER = ROOT / "models" / "l0_decoder.fp32_4mask.onnx"


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--steps", default=",".join(STEPS), help="comma-separated (default: all)"
    )
    ap.add_argument(
        "--quick",
        action="store_true",
        help=f"accuracy on {QUICK_IMAGES} eval images instead of 1,000",
    )
    ap.add_argument(
        "--variants",
        nargs="+",
        default=None,
        help="only these variants in build/accuracy/timing (default: all)",
    )
    ap.add_argument(
        "--session",
        default=None,
        help="session id for every row of this run (default: repro_<date>)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="summary + figures (default .cache/reproduce/<session>)",
    )
    ap.add_argument("--dry-run", action="store_true", help="print the commands only")
    ap.add_argument(
        "--keep-going", action="store_true", help="don't stop at the first failure"
    )
    args = ap.parse_args()

    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    unknown = set(steps) - set(STEPS)
    if unknown:
        ap.error(f"unknown steps {sorted(unknown)}; choose from {', '.join(STEPS)}")
    session = args.session or (
        ("quick_" if args.quick else "repro_") + datetime.now().strftime("%m%d%H%M")
    )
    out = args.out or ROOT / ".cache" / "reproduce" / session
    env = {**os.environ, "SAMPHONE_SESSION_ID": session}
    py = [sys.executable]
    failures: list[str] = []

    def run(cmd: list[str]) -> None:
        print("\n$ " + " ".join(shlex.quote(str(c)) for c in cmd), flush=True)
        if args.dry_run:
            return
        t = time.time()
        r = subprocess.run([str(c) for c in cmd], cwd=ROOT, env=env)
        print(f"  ({time.time() - t:.0f} s, exit {r.returncode})", flush=True)
        if r.returncode:
            failures.append(" ".join(map(str, cmd)))
            if not args.keep_going:
                sys.exit(
                    f"failed: {failures[-1]}\n(rerun with --keep-going to continue)"
                )

    print(f"session {session} | steps {', '.join(steps)} | output {out}")
    if args.quick:
        print(
            f"--quick: accuracy on the first {QUICK_IMAGES} eval images (n_images says so)"
        )
    max_images = ["--max-images", str(QUICK_IMAGES)] if args.quick else []

    if "models" in steps:
        run([*py, "scripts/download_models.py", "--export"])

    if "build" in steps:
        if args.variants:
            for method, v in selected(args.variants):
                run([*py, "src/compress.py", "--method", method, "--variant", v])
        else:
            run([*py, "src/compress.py", "--build-all"])

    if "baselines" in steps:
        run([*py, "src/eval_miou.py", "--model", "evit-sam-l0", "--variant", "fp32-4mask",
             "--encoder", BASE_ENCODER, "--decoder", BASE_DECODER, *max_images])  # fmt: skip
        for model in ("edgesam-3x", "edgesam"):
            run([*py, "src/eval_miou.py", "--model", model, *max_images])
        run(
            [
                *py,
                "src/benchmark.py",
                "--models",
                "evit-sam-l0",
                "edgesam-3x",
                "edgesam",
            ]
        )

    if "accuracy" in steps or "timing" in steps:
        from samphone.compress import final_commands

        keep = set(args.variants) if args.variants else None
        cmds = final_commands(
            accuracy="accuracy" in steps, timing="timing" in steps, prefix=py
        )
        if not cmds and not args.dry_run:
            print("no built variants in models/: run the build step first")
        for cmd in cmds:
            if keep and cmd[cmd.index("--variant") + 1] not in keep:
                continue
            run([*cmd, *max_images] if "src/eval_miou.py" in cmd else cmd)

    if "mobile" in steps:
        run([*py, "src/compress.py", "--mobile-all"])

    if "profile" in steps:
        from samphone.compress import HEADLINE
        from samphone.compress.common import encoder_path

        run([*py, "src/profile_ops.py", "--encoder", BASE_ENCODER, encoder_path(HEADLINE),
             "--graph-opt", "disable", "all", "--runs", "20",
             "--out", out / "profile.json"])  # fmt: skip

    if "table" in steps and not args.dry_run:
        out.mkdir(parents=True, exist_ok=True)
        text = summary(session)
        (out / "summary.md").write_text(text)
        print("\n" + text)

    if "figures" in steps:
        run([*py, "scripts/make_poster_figures.py", "--out", out / "figures"])

    if failures:
        sys.exit("failed commands:\n  " + "\n  ".join(failures))
    print(f"\ndone: session {session}" + ("" if args.dry_run else f", output in {out}"))


def selected(names: list[str]) -> list[tuple[str, str]]:
    from samphone.compress import variants

    known = dict((v, m) for m, v in variants())
    missing = [n for n in names if n not in known]
    if missing:
        sys.exit(f"unknown variants {missing}; see `uv run src/compress.py --list`")
    return [(known[n], n) for n in names]


def summary(session: str) -> str:
    """This session's accuracy and speedup per variant, next to the reported numbers."""
    rows, seen = [], set()
    with open(ROOT / "results" / "results.csv") as f:
        for r in csv.DictReader(f):
            k = tuple(r.values())
            if k not in seen:  # merges left a few exact duplicates
                seen.add(k)
                rows.append(r)

    def acc(r: dict) -> str:
        return f"{float(r['miou_box']):.2f} / {float(r['miou_point']):.2f}"

    def key(r: dict) -> tuple[str, str]:
        return r["model"], r["variant"]

    mine = [r for r in rows if r["session_id"] == session]
    reported_acc: dict = {}  # latest complete eval run per variant, from other sessions
    for r in sorted(rows, key=lambda r: r["date"]):
        if (
            r["kind"] == "accuracy"
            and r["split"] == "eval"
            and r["n_images"] == "1000"
            and r["session_id"] != session
        ):
            reported_acc[key(r)] = r
    reported_speed = {
        key(r): r
        for r in rows
        if r["session_id"] == REPORTED_TIMING
        and r["kind"] == "latency"
        and r["component"] == "encoder"
        and r["variant"] != "fp32"
    }
    out: dict = {}
    for r in mine:
        d = out.setdefault(key(r), {})
        if r["kind"] == "accuracy":
            d["acc"] = acc(r) + (
                "" if r["n_images"] == "1000" else f" ({r['n_images']} img)"
            )
        elif r["kind"] == "latency" and r["component"] == "encoder":
            if r["variant"] != "fp32":
                d["speed"] = f"{float(r['speedup']):.2f}x"
            d["size"] = f"{float(r['size_mb']):.1f}"
            d.setdefault("ms", f"{float(r['median_ms']):.0f}")
    lines = [
        f"# Reproduction run `{session}`",
        "",
        "Accuracy: eval mIoU box / point. Speedup: FP32 median / variant median, FP32 re-timed",
        "in the same run. Reported: the report's numbers (latest complete eval run; timing",
        f"session `{REPORTED_TIMING}`, Apple M4). Compare speedups, never milliseconds, across",
        "machines.",
        "",
        "| Model | Variant | Size (MB) | Accuracy (this run) | Accuracy (reported) "
        "| Median ms (this run) | Speedup (this run) | Speedup (reported) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for (model, variant), d in sorted(out.items()):
        ra = reported_acc.get((model, variant))
        rs = reported_speed.get((model, variant))
        cells = [
            model,
            variant,
            d.get("size", ""),
            d.get("acc", ""),
            acc(ra) if ra else "",
            d.get("ms", ""),
            d.get("speed", ""),
            f"{float(rs['speedup']):.2f}x" if rs else "",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    if not out:
        lines.append("| (no rows with this session id yet) | | | | | | | |")
    if any("img)" in d.get("acc", "") for d in out.values()):
        lines += ["", f"--quick rows use the first {QUICK_IMAGES} eval images. On those, FP32 L0 "
                  "scores 78.27 / 54.98 and EdgeSAM-3x 75.89 / 50.84 (session 6133c6eb4b); "
                  "compare with those, not with the 1,000-image column."]  # fmt: skip
    l0, e3 = out.get(("evit-sam-l0", "fp32"), {}), out.get(("edgesam-3x", "fp32"), {})
    if l0.get("ms") and e3.get("ms"):
        ratio = float(l0["ms"]) / float(e3["ms"])
        lines += ["", f"EdgeSAM-3x encoder vs L0 FP32 in this run: {ratio:.2f}x faster "
                  "(reported: about 1.76x, Apple M5)."]  # fmt: skip
    lines += [
        "",
        "Mobile-check rows and EdgeSAM timings are in results/results.csv under the same",
        "session id; the profile (if run) is next to this file.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
