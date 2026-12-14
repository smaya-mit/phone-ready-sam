"""The reference "phone profile": the ONE place that defines how every latency is measured.

If a teammate changes anything here, bump ``PhoneProfile.version``
so old and new numbers are never mixed in the results table.
"""

from __future__ import annotations

import os
import warnings
from dataclasses import asdict, dataclass

GRAPH_OPT_LEVELS = ("disable", "basic", "extended", "all")


@dataclass(frozen=True)
class PhoneProfile:
    """Reference measurement profile from the proposal (Sec. 3.1).

    threads: ORT intra-op threads. 4 is a rough proxy for a phone's CPU budget, not an equivalent.
    graph_optimization: ORT's online graph-optimization level for the session.
        Default "disable": the proposal's compression ladder treats "graph optimization
        only" as its own first rung, so the FP32 *baseline* must run without ORT's fusions,
        otherwise that rung measures ~nothing. Phase 2 produces an offline-optimized model
        and benchmarks it under this same profile.
    warmup / runs: untimed warm-up iterations, then timed iterations (median + spread).
    """

    threads: int = 4
    graph_optimization: str = "disable"
    batch_size: int = 1
    warmup: int = 10
    runs: int = 100
    version: str = "v1"

    @property
    def name(self) -> str:
        base = f"phone-{self.threads}t-opt_{self.graph_optimization}-{self.version}"
        # Short smoke runs must not pass for protocol runs in results.csv.
        if (self.warmup, self.runs) != (PhoneProfile.warmup, PhoneProfile.runs):
            base += f"-w{self.warmup}r{self.runs}"
        return base

    def session_options(self):
        return make_session_options(self)

    def as_dict(self) -> dict:
        return {**asdict(self), "name": self.name}

    def check_host(self) -> list[str]:
        """Warnings about this machine that make the numbers less trustworthy."""
        msgs = []
        try:
            import psutil

            physical = psutil.cpu_count(logical=False) or os.cpu_count()
        except ImportError:
            physical = os.cpu_count()
        if physical is not None and self.threads > physical:
            msgs.append(
                f"profile asks for {self.threads} threads but this host has {physical} physical cores "
                "(free Colab has 1-2): threads will time-slice and latencies are NOT representative. "
                "Use Colab for accuracy; run official latency numbers on a laptop."
            )
        return msgs


def make_session_options(profile: PhoneProfile):
    """Build ``onnxruntime.SessionOptions`` implementing ``profile``.

    ---------------------------------------------------------------------------------------
    configure the session. ORT docs:
    https://onnxruntime.ai/docs/api/python/api_summary.html#sessionoptions
    https://onnxruntime.ai/docs/performance/tune-performance/threading.html

      Required (the tests check these):
        * intra_op_num_threads = profile.threads   -- threads used INSIDE one operator
                                                      (e.g. splitting a big conv)
        * inter_op_num_threads = 1                 -- threads running independent ops in
                                                      parallel; we keep ops sequential
        * execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        * graph_optimization_level: map profile.graph_optimization
              "disable"  -> ort.GraphOptimizationLevel.ORT_DISABLE_ALL
              "basic"    -> ORT_ENABLE_BASIC
              "extended" -> ORT_ENABLE_EXTENDED
              "all"      -> ORT_ENABLE_ALL
          and raise ValueError for anything else.

      Worth knowing / discussing (not tested):
        * Why does inter_op > 1 make little sense for a batch-1 CNN/ViT on a phone?
        * ORT worker threads "spin" (busy-wait) between ops by default. That lowers latency
          but burns battery; phones' ORT builds often disable it. Config key:
          so.add_session_config_entry("session.intra_op.allow_spinning", "0"|"1").
          If you change it, bump PhoneProfile.version.
        * so.optimized_model_filepath = "x.onnx" saves the graph AFTER optimization -- this
          is how Phase 2 will produce the "graph optimization only" model.
    ---------------------------------------------------------------------------------------
    """
    import onnxruntime as ort

    levels = {
        "disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
        "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
        "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    }
    if profile.graph_optimization not in levels:
        raise ValueError(
            f"graph_optimization must be one of {GRAPH_OPT_LEVELS}, "
            f"got {profile.graph_optimization!r}"
        )

    so = ort.SessionOptions()
    so.intra_op_num_threads = profile.threads  # workers inside one operator
    so.inter_op_num_threads = 1  # batch-1 graph is mostly a chain: no parallel ops
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = levels[profile.graph_optimization]
    # Thread spinning is left at ORT's default (on). Phone builds often turn it off;
    # changing it is a protocol change, so it would need a new PhoneProfile.version.
    return so


def warn_if_bad_host(profile: PhoneProfile) -> None:
    for m in profile.check_host():
        warnings.warn(m, stacklevel=2)
