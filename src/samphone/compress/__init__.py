# AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
"""Phase 2 compression ladder: one module per method, all starting from the same FP32 files.

    graphopt      fp32-graphopt-offline                 rung 1
    fp16          fp16                                  rung 2 (size + accuracy only)
    int8_dynamic  int8-dynamic                          rung 3
    int8_static   int8-static-{minmax,entropy,percentile}  rung 4
    bias_correction  w8a16/w8a8-percentile-aclip-bc     rung 4b (better INT8 weights)
    mixed         w8a8-bc-mixed-k32                     rung 5 (builds on bias_correction)
    smoothquant   w8a8-bc-sq*                           own SmoothQuant; holds HEADLINE
    w8_fp16       w8-fp16-bc                            INT8 weights + FP16 compute (phone GPUs)
    webgpu        headline-webgpu{,-noact}              the headline for WebGPU (phone GPUs)
    gpu_ladder    fp16-webgpu, w8-fp16-bc-webgpu-{all16,attn32}  GPU ladder G1, G2, G3a
    mobile        (checks any variant file)

Each method module has METHOD, VARIANTS, TIMED and ``build(variant, force=False) -> Path``.
Driven by ``uv run src/compress.py``.
"""

from __future__ import annotations

import sys

from . import (
    bias_correction,
    fp16,
    gpu_ladder,
    graphopt,
    int8_dynamic,
    int8_static,
    mixed,
    smoothquant,
    w8_fp16,
    webgpu,
)
from .common import BASE_DECODER, BASE_VARIANT, MODEL, encoder_path

LADDER = {
    m.METHOD: m
    for m in (
        graphopt,
        fp16,
        int8_dynamic,
        int8_static,
        bias_correction,
        mixed,
        smoothquant,
        w8_fp16,
        webgpu,
        gpu_ladder,
    )
}


# The variant the report and demo highlight (V4). SmoothQuant lets 4 more layers run INT8 at no
# measurable accuracy cost, so it is ~5% faster than keeping 32 layers in FP32 (k32-nr).
HEADLINE = "w8a8-bc-sq-foldonly-mixed-k28-nr"


def build_all(methods=None, force: bool = False, log=print) -> dict:
    """Build every registered variant, in ladder order (dependencies come first).

    Rungs that aren't implemented on this branch (NotImplementedError) are skipped and reported.
    Returns {variant: path, or "skipped: ..." / "failed: ..."}.
    """
    import time

    out = {}
    for method, v in variants(methods):
        t = time.time()
        try:
            out[v] = LADDER[method].build(v, force=force)
            log(f"built   {v:36s} {time.time() - t:6.0f}s")
        except NotImplementedError as e:
            out[v] = f"skipped: {e}"
            log(f"skipped {v:36s} (not implemented on this branch)")
        except Exception as e:  # keep going; report at the end
            out[v] = f"failed: {type(e).__name__}: {e}"
            log(f"FAILED  {v:36s} {type(e).__name__}: {e}")
    return out


def variants(methods=None) -> list[tuple[str, str]]:
    """[(method, variant), ...] for the given methods (default: all)."""
    methods = methods or list(LADDER)
    return [(m, v) for m in methods for v in LADDER[m].VARIANTS]


def existing(methods=None) -> dict:
    """{variant: path} for variant files that have been built on this machine."""
    return {
        v: encoder_path(v) for _, v in variants(methods) if encoder_path(v).exists()
    }


def final_commands(
    methods=None,
    accuracy: bool = True,
    timing: bool = True,
    prefix: list[str] | None = None,
) -> list[list[str]]:
    """The canonical-script commands for the final run, for every BUILT variant.

    Accuracy: src/eval_miou.py on all 1,000 eval images. Timing: src/benchmark.py, which
    re-measures FP32 in the same session. Timing must run on the laptop that owns the official
    numbers, cool and plugged in. Untimed methods (FP16) get accuracy only.
    """
    prefix = prefix or [sys.executable]
    cmds = []
    for method, v in variants(methods):
        enc = encoder_path(v)
        if not enc.exists():
            continue
        common = ["--variant", v, "--encoder", str(enc), "--decoder", str(BASE_DECODER)]
        if accuracy:
            cmds.append([*prefix, "src/eval_miou.py", "--model", MODEL, *common])
        if timing and LADDER[method].TIMED:
            # Quantized (QDQ) files need ORT's fusion to run integer kernels: without it they
            # are slower than FP32. benchmark.py still times FP32 unoptimized.
            opt = getattr(LADDER[method], "GRAPH_OPT", None)
            extra = ["--graph-opt", opt] if opt else []
            cmds.append(
                [*prefix, "src/benchmark.py", "--models", MODEL, *common, *extra]
            )
    return cmds


__all__ = [
    "LADDER",
    "HEADLINE",
    "build_all",
    "BASE_VARIANT",
    "variants",
    "existing",
    "final_commands",
    "encoder_path",
]
