# AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
"""Per-operator profiling and thread sweeps. Analysis only: never a results.csv latency.

Uses ORT's built-in profiler (SessionOptions.enable_profiling), which records every node's
kernel time in a JSON trace. ``op_times`` sums those per operator type over the timed runs, so
you can see e.g. how much of the encoder's time is still FP32 Conv after quantization, and how
much the Q/DQ conversions cost. ``thread_sweep`` times the encoder at 1/2/4/8 threads.

Same session settings as the phone profile (samphone.profile), same seeded input. Like
benchmark.py, run it on the timing laptop, plugged in and cool; numbers from different machines
aren't comparable. The profiler adds a little overhead per node, so its total is slightly above
benchmark.py's median: use it for shares, not for latency.

    uv run src/profile_ops.py --encoder models/l0_encoder.w8a8_bc_mixed_k32.onnx --graph-opt all
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from .profile import PhoneProfile

# Kernel op types that do the math in integers (after ORT's QDQ fusion, x86 CPU provider).
INT_OPS = {
    "QLinearConv",
    "QLinearMatMul",
    "MatMulInteger",
    "ConvInteger",
    "QGemm",
    "MatMulIntegerToFloat",
    "DynamicQuantizeMatMul",
    "QLinearAdd",
    "QLinearMul",
}
CONVERT_OPS = {"QuantizeLinear", "DequantizeLinear", "DynamicQuantizeLinear"}


def encoder_feed(encoder: str | Path) -> dict:
    """The seeded timing input, exactly as benchmark.py feeds the L0 encoder."""
    import onnxruntime as ort

    from .benchmark import seeded_image
    from .preprocess import preprocess_image

    sess = ort.InferenceSession(str(encoder), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    return {inp.name: preprocess_image(seeded_image(), inp.shape[-1])}


def op_times(
    encoder: str | Path,
    profile: PhoneProfile = PhoneProfile(),
    runs: int = 20,
    warmup: int = 5,
) -> dict:
    """Mean ms per run for each operator type (and the slowest nodes), from ORT's profiler."""
    import onnxruntime as ort

    feed = encoder_feed(encoder)
    so = profile.session_options()
    so.enable_profiling = True
    with tempfile.TemporaryDirectory() as d:
        so.profile_file_prefix = os.path.join(d, "ort")
        sess = ort.InferenceSession(
            str(encoder), so, providers=["CPUExecutionProvider"]
        )
        for _ in range(warmup + runs):
            sess.run(None, feed)
        trace = json.loads(Path(sess.end_profiling()).read_text())

    run_windows = [
        (e["ts"], e["ts"] + e["dur"])
        for e in trace
        if e.get("cat") == "Session" and e.get("name") == "model_run"
    ][-runs:]
    t0 = run_windows[0][0]
    by_type, by_node = defaultdict(float), defaultdict(float)
    count = defaultdict(int)
    for e in trace:
        if e.get("cat") != "Node" or not e["name"].endswith("_kernel_time"):
            continue
        if e["ts"] < t0:
            continue  # warm-up runs
        op = e.get("args", {}).get("op_name", "?")
        by_type[op] += e["dur"] / 1000 / runs
        by_node[e["name"][: -len("_kernel_time")], op] += e["dur"] / 1000 / runs
        count[op] += 1
    total = sum(by_type.values())
    run_ms = float(np.median([(b - a) / 1000 for a, b in run_windows]))
    types = sorted(by_type.items(), key=lambda kv: -kv[1])
    return {
        "encoder": Path(encoder).name,
        "profile": profile.name,
        "runs": runs,
        "run_median_ms": round(run_ms, 1),
        "kernel_total_ms": round(total, 1),
        "integer_share": round(
            sum(v for k, v in by_type.items() if k in INT_OPS) / total, 3
        ),
        "convert_share": round(
            sum(v for k, v in by_type.items() if k in CONVERT_OPS) / total, 3
        ),
        "by_op_type": [
            {
                "op": k,
                "ms": round(v, 2),
                "share": round(v / total, 3),
                "nodes": count[k] // runs,
            }
            for k, v in types
        ],
        "top_nodes": [
            {"node": n, "op": op, "ms": round(v, 2)}
            for (n, op), v in sorted(by_node.items(), key=lambda kv: -kv[1])[:15]
        ],
    }


def median_ms(
    encoder: str | Path, profile: PhoneProfile = PhoneProfile(), runs=20, warmup=5
) -> float:
    """Plain median latency (no profiler), for sweeps. Not a results.csv number."""
    import onnxruntime as ort

    feed = encoder_feed(encoder)
    sess = ort.InferenceSession(
        str(encoder), profile.session_options(), providers=["CPUExecutionProvider"]
    )
    for _ in range(warmup):
        sess.run(None, feed)
    t = []
    for _ in range(runs):
        a = time.perf_counter()
        sess.run(None, feed)
        t.append(time.perf_counter() - a)
    return float(np.median(t) * 1000)


def thread_sweep(
    encoders: dict[str, str | Path],
    threads=(1, 2, 4, 8),
    graph_opt: dict[str, str] | None = None,
    runs: int = 20,
) -> list[dict]:
    """Median ms for each encoder at each thread count, interleaved so drift hits all equally.

    ``graph_opt`` maps an encoder label to its graph-optimization level (default: the profile's).
    """
    graph_opt = graph_opt or {}
    rows = []
    for t in threads:
        for label, enc in encoders.items():
            p = replace(
                PhoneProfile(),
                threads=t,
                graph_optimization=graph_opt.get(
                    label, PhoneProfile.graph_optimization
                ),
            )
            rows.append(
                {
                    "encoder": label,
                    "threads": t,
                    "median_ms": round(median_ms(enc, p, runs), 1),
                }
            )
    return rows
