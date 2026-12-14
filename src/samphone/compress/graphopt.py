# AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
"""Rung 1: graph optimization only.

What: ORT fuses neighboring ops (e.g. Conv + activation) and folds constants. No numbers change.
Why: isolates how much speedup comes from fusion alone, before any precision change.
Expect: small. Phase 1 measured ~1.01x encoder on an M5 (online optimization, session d8d02a1cfa).

Notes:
- This rung saves the optimized graph to a file and times it under the normal phone profile
  (graph opt disabled at load), so the file itself carries the fusions.
- Level "all" adds layout ops specific to the CPU it was built on (e.g. NCHWc on x86). Fine for
  timing on the same laptop, and is NOT a starting point for quantization: quantized rungs
  start from common.prep_encoder() instead. It may be mobile-checked and converted to .ort
: we build on ARM64 Macs, the same CPU family as phones.
- Phase 1's `fp32-graphopt` rows were online optimization of the official file; this file
  variant is named `fp32-graphopt-offline` so the two don't mix in results.csv.
"""

from __future__ import annotations

from pathlib import Path

import onnxruntime as ort

from ..profile import PhoneProfile
from .common import BASE_ENCODER, build_once

METHOD = "graphopt"
VARIANTS = ["fp32-graphopt-offline"]
TIMED = True
SETTINGS = {"source": BASE_ENCODER.name, "graph_optimization": "all"}


def build(variant: str = VARIANTS[0], force: bool = False) -> Path:
    return build_once(variant, _make, force=force, method=METHOD, settings=SETTINGS)


def _make(out: Path) -> None:
    """Write BASE_ENCODER, graph-optimized, to ``out``.

    (phase2-graphopt):
      1. so = samphone.profile.PhoneProfile(graph_optimization="all").session_options()
      2. so.optimized_model_filepath = str(out)
      3. Creating ort.InferenceSession(str(BASE_ENCODER), so, providers=["CPUExecutionProvider"])
         writes the optimized graph to ``out``. You don't need to run it.
    Docs: https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html
    """

    so = PhoneProfile(graph_optimization="all").session_options()
    so.optimized_model_filepath = str(out)
    ort.InferenceSession(str(BASE_ENCODER), so, providers=["CPUExecutionProvider"])
