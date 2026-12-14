#!/usr/bin/env python
# AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
"""Is the headline's speedup INT8 math, or a faster memory layout for the neck's upsampling?

At graph-opt "all", ORT converts the quantized encoder to channels-last (NHWC) around its
QLinearConvs. That also moves the neck's 3 bicubic Resizes to NHWC, where ORT's CPU bicubic
kernel is about 25x faster (x86) than in channels-first (NCHW). The FP32 baseline never gets
this layout, at any optimization level. So part of the reported speedup is a layout effect.

This script measures how much, on the machine it runs on:

1. Builds a **fair FP32 baseline** (in a temp folder): the FP32 encoder with each Resize wrapped
   as Transpose -> NHWC Resize -> Transpose. Same math, same output (checked). It runs with
   graph optimization off, like the reported FP32 baseline: at higher levels ORT's transpose
   optimizer cancels the added Transposes and the Resizes go back to NCHW.
2. Checks the headline's optimized graphs: in which layout its Resizes run at "all" and
   "extended", and what feeds them (FP32 from a DequantizeLinear, or UINT8).
3. Profiles the Resize (and Transpose) time in each encoder (ORT profiler).
4. Times five configurations interleaved (phone profile: 4 threads, seeded input), so
   thermal drift hits all of them equally, and reports the headline's speedup against each.

Run it on the official timing Mac, plugged in, after the other jobs are done:

    uv run scripts/check_resize_layout.py

It takes about 5 minutes on an M4. Output: a table on screen, plus
``results/resize_layout/<session>.json`` and ``.md`` (commit those, or send them). This is an
analysis, not an official latency: it writes nothing to ``results/results.csv``.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from samphone.compress import HEADLINE  # noqa: E402
from samphone.op_profile import encoder_feed, op_times  # noqa: E402
from samphone.profile import PhoneProfile  # noqa: E402
from samphone.results import SESSION_ID, env_info  # noqa: E402

MODELS = REPO / "models"
FP32 = MODELS / "l0_encoder.fp32_static.onnx"
HEAD = MODELS / f"l0_encoder.{HEADLINE.replace('-', '_')}.onnx"
TO_NHWC, TO_NCHW = [0, 2, 3, 1], [0, 3, 1, 2]


def make_nhwc_resize(src: Path, dst: Path) -> int:
    """Wrap every cubic Resize in ``src`` as Transpose -> NHWC Resize -> Transpose.

    Handles Resizes that take ``sizes`` (input 3, as in L0's neck) or ``scales`` (input 2):
    the size or scale vector is permuted with a Gather, so it works for computed vectors too.
    Returns the number of Resizes changed.
    """
    import onnx
    from onnx import helper, numpy_helper

    m = onnx.load(str(src))
    g = m.graph
    perm = numpy_helper.from_array(np.array(TO_NHWC, dtype=np.int64), "nhwc_perm")
    g.initializer.append(perm)
    new_nodes, changed = [], 0
    for n in g.node:
        attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        if n.op_type != "Resize" or attrs.get("mode") != b"cubic":
            new_nodes.append(n)
            continue
        k = f"nhwc{changed}"
        x, out = n.input[0], n.output[0]
        new_nodes.append(
            helper.make_node(
                "Transpose", [x], [f"{k}_in"], perm=TO_NHWC, name=f"{k}_t1"
            )
        )
        inputs = [f"{k}_in"] + list(n.input[1:])
        for i in (2, 3):  # scales, sizes: permute to NHWC order
            if len(inputs) > i and inputs[i]:
                new_nodes.append(
                    helper.make_node(
                        "Gather", [inputs[i], "nhwc_perm"], [f"{k}_v{i}"], axis=0
                    )
                )
                inputs[i] = f"{k}_v{i}"
        n.input[:] = inputs
        n.output[0] = f"{k}_out"
        new_nodes.append(n)
        new_nodes.append(
            helper.make_node(
                "Transpose", [f"{k}_out"], [out], perm=TO_NCHW, name=f"{k}_t2"
            )
        )
        changed += 1
    del g.node[:]
    g.node.extend(new_nodes)
    onnx.save(m, str(dst))
    return changed


def session(path: Path, opt: str, threads: int, save_to: Path | None = None):
    import onnxruntime as ort

    so = replace(
        PhoneProfile(), threads=threads, graph_optimization=opt
    ).session_options()
    if save_to is not None:
        so.optimized_model_filepath = str(save_to)
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def resize_layout(path: Path, opt: str, tmp: Path) -> list[dict]:
    """The Resizes in ORT's optimized graph: output sizes, layout, and what feeds them."""
    import onnx
    from onnx import numpy_helper

    saved = tmp / f"opt_{path.stem}_{opt}.onnx"
    session(path, opt, 1, save_to=saved)
    g = onnx.load(str(saved)).graph
    inits = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    producer = {o: n.op_type for n in g.node for o in n.output}
    rows = []
    for n in g.node:
        if n.op_type != "Resize":
            continue
        sizes = inits.get(n.input[3]) if len(n.input) > 3 else None
        sizes = None if sizes is None else [int(v) for v in sizes]
        layout = "?"
        if sizes and len(sizes) == 4:
            layout = "NHWC" if sizes[3] > sizes[1] else "NCHW"
        rows.append(
            {
                "node": n.name,
                "sizes": sizes,
                "layout": layout,
                "fed_by": producer.get(n.input[0], "graph input"),
            }
        )
    return rows


def resize_ms(path: Path, opt: str, threads: int) -> dict:
    """Kernel ms per run for Resize and Transpose, from ORT's profiler (10 runs)."""
    prof = op_times(
        path,
        replace(PhoneProfile(), threads=threads, graph_optimization=opt),
        runs=10,
        warmup=3,
    )
    by = {r["op"]: r["ms"] for r in prof["by_op_type"]}
    return {
        "resize_ms": by.get("Resize", 0.0),
        "transpose_ms": by.get("Transpose", 0.0),
        "kernel_total_ms": prof["kernel_total_ms"],
    }


def interleaved(configs, feed, threads, rounds, runs, warmup) -> dict:
    """Median/p10/p90 ms per config; each round runs every config once, in turn."""
    sessions = {c[0]: session(c[1], c[2], threads) for c in configs}
    times = {label: [] for label in sessions}
    for r in range(rounds):
        for label, sess in sessions.items():
            for _ in range(warmup):
                sess.run(None, feed)
            for _ in range(runs):
                a = time.perf_counter()
                sess.run(None, feed)
                times[label].append((time.perf_counter() - a) * 1000)
            print(
                f"  round {r + 1}/{rounds}  {label:<28} "
                f"{np.median(times[label][-runs:]):8.1f} ms",
                flush=True,
            )
    return {
        label: {
            "median_ms": round(float(np.median(t)), 1),
            "p10_ms": round(float(np.percentile(t, 10)), 1),
            "p90_ms": round(float(np.percentile(t, 90)), 1),
            "n": len(t),
        }
        for label, t in times.items()
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--fp32", type=Path, default=FP32)
    p.add_argument("--headline", type=Path, default=HEAD)
    p.add_argument("--threads", type=int, default=PhoneProfile.threads)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument(
        "--runs", type=int, default=30, help="timed runs per config per round"
    )
    p.add_argument(
        "--warmup", type=int, default=5, help="warm-up runs per config per round"
    )
    p.add_argument("--out", type=Path, default=REPO / "results" / "resize_layout")
    a = p.parse_args()
    for f in (a.fp32, a.headline):
        if not f.exists():
            sys.exit(f"missing {f}: build it first (see final_commands())")

    import onnxruntime as ort

    env = env_info()
    print(
        f"session {SESSION_ID} · {env['cpu']} · ORT {ort.__version__} · {a.threads} threads"
    )
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        fair = tmp / "l0_encoder.fp32_nhwc_resize.onnx"
        n = make_nhwc_resize(a.fp32, fair)
        feed = encoder_feed(a.fp32)

        # 1. Same output?
        ref = session(a.fp32, "disable", a.threads).run(None, feed)[0]
        got = session(fair, "disable", a.threads).run(None, feed)[0]
        diff = float(np.abs(ref - got).max())
        print(
            f"\n1. Fair FP32 baseline: {n} Resizes moved to NHWC; max |diff| vs FP32 = {diff:.2e}"
        )

        # 2. Layout of the headline's Resizes after ORT's optimizations.
        print("\n2. Headline's Resizes in ORT's optimized graph")
        layouts = {}
        for opt in ("all", "extended"):
            layouts[opt] = resize_layout(a.headline, opt, tmp)
            for r in layouts[opt]:
                print(
                    f"   opt {opt:<8} {r['layout']}  sizes {r['sizes']}  fed by {r['fed_by']}"
                )

        configs = [
            ("fp32 opt-disable (reported)", a.fp32, "disable"),
            ("fp32 opt-all", a.fp32, "all"),
            ("fp32-nhwc-resize opt-disable", fair, "disable"),
            ("headline opt-all (reported)", a.headline, "all"),
            ("headline opt-extended", a.headline, "extended"),
        ]

        # 3. Where the Resize time goes.
        print("\n3. Profiler: Resize and Transpose kernel ms per run")
        prof = {}
        for label, path, opt in configs:
            prof[label] = resize_ms(path, opt, a.threads)
            r = prof[label]
            print(
                f"   {label:<30} Resize {r['resize_ms']:7.1f}  Transpose {r['transpose_ms']:6.1f}"
                f"  (all kernels {r['kernel_total_ms']:7.1f})"
            )

        # 4. Interleaved timing.
        print(
            f"\n4. Interleaved timing ({a.rounds} rounds x ({a.warmup} warm-up + {a.runs} runs))"
        )
        timing = interleaved(configs, feed, a.threads, a.rounds, a.runs, a.warmup)

    head = timing["headline opt-all (reported)"]["median_ms"]
    lines = [
        f"# Resize layout check, session `{SESSION_ID}`",
        "",
        f"{env['cpu']} · {env['os']} · ORT {ort.__version__} · {a.threads} threads · "
        f"{datetime.now():%Y-%m-%d %H:%M} · commit {env['repo_commit']}",
        "",
        f"Fair FP32 baseline: {n} Resizes in NHWC, max |diff| vs FP32 {diff:.2e}.",
        "",
        "Headline's Resizes after ORT optimization: "
        + "; ".join(
            f"opt {opt}: "
            + ", ".join(sorted({f"{r['layout']} fed by {r['fed_by']}" for r in rows}))
            for opt, rows in layouts.items()
        ),
        "",
        "| Encoder | Median ms | p10 | p90 | Resize ms | Transpose ms | Headline speedup vs it |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for label, _, _ in configs:
        t, r = timing[label], prof[label]
        lines.append(
            f"| {label} | {t['median_ms']} | {t['p10_ms']} | {t['p90_ms']} | "
            f"{r['resize_ms']} | {r['transpose_ms']} | {t['median_ms'] / head:.2f}× |"
        )
    md = "\n".join(lines) + "\n"
    print("\n" + md)

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{SESSION_ID}.md").write_text(md)
    (a.out / f"{SESSION_ID}.json").write_text(
        json.dumps(
            {
                "session_id": SESSION_ID,
                "env": env,
                "settings": vars(a)
                | {"fp32": str(a.fp32), "headline": str(a.headline), "out": str(a.out)},
                "nhwc_resizes": n,
                "max_abs_diff": diff,
                "headline_resizes": layouts,
                "profile": prof,
                "timing": timing,
            },
            indent=2,
        )
    )
    print(f"wrote {a.out / SESSION_ID}.md and .json")


if __name__ == "__main__":
    main()
