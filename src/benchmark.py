#!/usr/bin/env python
"""THE timing script: latency, peak memory, size, params and MACs under the phone profile.

Every run appends rows to results/results.csv. For any variant other than fp32, the FP32
baseline is re-measured first in the same process, so the ``speedup`` column is always a
same-session ratio (FP32 median / variant median).

Examples:
    uv run src/benchmark.py --models evit-sam-l0 edgesam-3x
    uv run src/benchmark.py --models evit-sam-l0 --variant int8-dynamic \
        --encoder models/l0_encoder.int8_dynamic.onnx --decoder models/l0_decoder.fp32_4mask.onnx
"""

import argparse
import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from samphone.benchmark import benchmark_runner, make_feeds  # noqa: E402
from samphone.model_stats import model_stats  # noqa: E402
from samphone.profile import PhoneProfile  # noqa: E402
from samphone.results import SESSION_ID, append_row  # noqa: E402
from samphone.sam_onnx import OnnxSam  # noqa: E402


def bench_one(model, variant, enc, dec, profile, memory, baseline=None):
    """Benchmark one variant; returns {component: median_ms} for use as a later baseline."""
    runner = OnnxSam(
        model,
        encoder_path=enc,
        decoder_path=dec,
        session_options=profile.session_options(),
        variant=variant,
    )
    res = benchmark_runner(runner, None, profile, memory=memory)
    enc_feed, dec_feed = make_feeds(runner)
    medians = {}
    for comp, path, feed in (
        ("encoder", runner.encoder_path, enc_feed),
        ("decoder", runner.decoder_path, dec_feed),
    ):
        lat = res[comp]["latency"]
        mem = res[comp].get("memory", {})
        st = model_stats(path, feed=feed)
        medians[comp] = lat["median_ms"]
        base = (baseline or {}).get(
            comp, lat["median_ms"] if variant == "fp32" else None
        )
        append_row(
            "latency",
            model,
            variant,
            comp,
            profile=profile,
            median_ms=lat["median_ms"],
            p10_ms=lat["p10_ms"],
            p90_ms=lat["p90_ms"],
            speedup=(base / lat["median_ms"]) if base else None,
            size_mb=st["size_mb"],
            params_m=st["params"] / 1e6,
            gmacs=st["gmacs"],
            peak_mem_mb=mem.get("peak_delta_mb"),
            details={
                "file": Path(path).name,
                "latency": {k: v for k, v in lat.items() if k != "samples_ms"},
                "memory": mem,
                "params_by_dtype": st["params_by_dtype"],
                "macs_by_op": st["by_op"],
            },
        )
        speed = f"{base / lat['median_ms']:.2f}x" if base else "n/a"
        print(
            f"{model:12s} {variant:16s} {comp:8s} median {lat['median_ms']:8.2f} ms  "
            f"p10 {lat['p10_ms']:8.2f}  p90 {lat['p90_ms']:8.2f}  speedup {speed}"
        )
    return medians


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--models", nargs="+", default=["evit-sam-l0", "edgesam-3x"])
    ap.add_argument("--variant", default="fp32")
    ap.add_argument("--encoder", help="override encoder .onnx (single model only)")
    ap.add_argument("--decoder", help="override decoder .onnx (single model only)")
    ap.add_argument("--threads", type=int, default=PhoneProfile.threads)
    ap.add_argument("--graph-opt", default=PhoneProfile.graph_optimization)
    ap.add_argument("--runs", type=int, default=PhoneProfile.runs)
    ap.add_argument("--warmup", type=int, default=PhoneProfile.warmup)
    ap.add_argument("--no-memory", action="store_true")
    args = ap.parse_args()
    if (args.encoder or args.decoder) and len(args.models) != 1:
        ap.error("--encoder/--decoder need exactly one --models entry")
    if args.variant == "fp32" and (
        args.encoder
        or args.decoder
        or args.graph_opt != PhoneProfile.graph_optimization
    ):
        ap.error(
            "fp32 is reserved for the baseline (official files, no graph opt): "
            "give this run its own --variant label"
        )
    if args.variant == "torch-fp32":
        ap.error("torch-fp32 is reserved for the PyTorch reference (not timed here)")

    profile = PhoneProfile(
        threads=args.threads,
        graph_optimization=args.graph_opt,
        runs=args.runs,
        warmup=args.warmup,
    )
    print(f"session {SESSION_ID} | profile {profile.name}")
    for model in args.models:
        baseline = None
        if args.variant != "fp32":
            # Same-session FP32 baseline first, ALWAYS under the reference profile (no graph opt),
            # so e.g. `--variant fp32-graphopt --graph-opt all` measures what fusion alone buys.
            ref = dataclasses.replace(
                profile, graph_optimization=PhoneProfile.graph_optimization
            )
            baseline = bench_one(model, "fp32", None, None, ref, not args.no_memory)
        bench_one(
            model,
            args.variant,
            args.encoder,
            args.decoder,
            profile,
            not args.no_memory,
            baseline,
        )


if __name__ == "__main__":
    main()
