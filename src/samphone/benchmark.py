"""Latency + peak-memory harness.

Encoder and decoder are timed SEPARATELY: the encoder runs once per photo, the decoder on
every click, so they matter for different UX reasons (time-to-first-mask vs. interactivity).
Only the ORT ``session.run`` call is timed; pre/post-processing is excluded so that variants
of the same model differ only in the graph being executed.
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable

import numpy as np

from .config import SRC_DIR
from .profile import PhoneProfile, warn_if_bad_host


def time_fn(fn: Callable[[], object], warmup: int, runs: int) -> dict:
    """Time ``fn()`` and summarize.

    ---------------------------------------------------------------------------------------
    Implements the timing loop.

      1. Call fn() ``warmup`` times WITHOUT timing. (Why? First runs pay for memory-arena
         allocation, kernel selection, cold caches, and CPU frequency ramp-up.)
      2. Call fn() ``runs`` more times, timing EACH call individually with
         time.perf_counter() (monotonic, high resolution -- not time.time()).
      3. Return a dict with (all in milliseconds, plain Python floats):
             "median_ms", "mean_ms", "std_ms", "p10_ms", "p90_ms", "min_ms", "max_ms",
             "iqr_ms" (p75 - p25), "n" (= runs), "samples_ms" (list of every sample)
         np.percentile is your friend.

      Discussion for the notebook: the proposal reports the MEDIAN and a spread rather than
      the mean. Look at a histogram of samples_ms -- what does the right tail come from,
      and why would it make the mean misleading on a laptop?
      Optional: Python's garbage collector can fire mid-loop; gc.disable()/gc.enable()
      around the timed section removes that noise source.
    ---------------------------------------------------------------------------------------
    """
    # 1. Untimed warm-up: memory arenas, kernel selection, caches, CPU frequency ramp.
    for _ in range(warmup):
        fn()

    # 2. Time each call on its own with a monotonic high-resolution clock. Python's
    #    garbage collector is paused so a collection can't land inside a timed call
    #    (it only adds noise); it is always restored afterwards.
    samples: list[float] = []
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        for _ in range(runs):
            t0 = time.perf_counter()
            fn()
            samples.append((time.perf_counter() - t0) * 1000.0)
    finally:
        if gc_was_enabled:
            gc.enable()

    # 3. Median and spread, all in milliseconds as plain floats. The median is robust
    #    to the right tail (interruptions only ever make a run slower).
    a = np.asarray(samples, dtype=np.float64)
    p10, p25, p50, p75, p90 = np.percentile(a, [10, 25, 50, 75, 90])
    return {
        "median_ms": float(p50),
        "mean_ms": float(a.mean()),
        "std_ms": float(a.std()),
        "p10_ms": float(p10),
        "p90_ms": float(p90),
        "min_ms": float(a.min()),
        "max_ms": float(a.max()),
        "iqr_ms": float(p75 - p25),
        "n": int(runs),
        "samples_ms": [float(x) for x in samples],
    }


def _session(path: str | Path, profile: PhoneProfile):
    import onnxruntime as ort

    return ort.InferenceSession(
        str(path), profile.session_options(), providers=["CPUExecutionProvider"]
    )


def benchmark_session(
    path: str | Path, feed: dict[str, np.ndarray], profile: PhoneProfile
) -> dict:
    sess = _session(path, profile)
    return time_fn(lambda: sess.run(None, feed), profile.warmup, profile.runs)


def seeded_image(seed: int = 0, size: int = 512) -> np.ndarray:
    """The protocol's "same random-seeded input", as a uint8 RGB image.

    Feeding it through the normal preprocessing gives every variant a byte-identical encoder
    input. FP32/INT8 kernel timings don't depend on pixel values, so noise is as good as a photo.
    """
    return np.random.default_rng(seed).integers(0, 256, (size, size, 3), dtype=np.uint8)


def make_feeds(runner, image_rgb: np.ndarray | None = None) -> tuple[dict, dict]:
    """Encoder/decoder inputs for timing: the seeded image (default) and a single center click.

    A single positive click (+ the padding point) is the decoder's most common workload in a
    tap-to-segment app, and keeps decoder shapes identical across all variants.
    """
    if image_rgb is None:
        image_rgb = seeded_image()
    enc_feed = runner.encoder_feed(image_rgb)
    state = runner.set_image(image_rgb)
    h, w = image_rgb.shape[:2]
    dec_feed = runner.decoder_feed(
        state, points=np.array([[w // 2, h // 2]]), point_labels=np.array([1])
    )
    return enc_feed, dec_feed


# ---- peak memory (measured in a fresh subprocess so nothing else pollutes the high-water mark)
_PEAK_MEM_SCRIPT = r"""
import json, sys, platform
import numpy as np
import onnxruntime as ort
from samphone.profile import PhoneProfile
args = json.loads(sys.argv[1])
def rss_mb():
    system = platform.system()
    if system == "Linux":
        # Not ru_maxrss: Linux carries the parent's high-water mark across exec.
        with open("/proc/self/status") as f:
            return next(int(l.split()[1]) for l in f if l.startswith("VmHWM:")) / 2**10
    if system == "Windows":
        import psutil
        return psutil.Process().memory_info().peak_wset / 2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # bytes on macOS
feed = dict(np.load(args["feed"]))
base = rss_mb()
sess = ort.InferenceSession(args["model"], PhoneProfile(**args["profile"]).session_options(), providers=["CPUExecutionProvider"])
after_load = rss_mb()
for _ in range(args["runs"]):
    sess.run(None, feed)
peak = rss_mb()
print(json.dumps({"rss_baseline_mb": base, "rss_after_load_mb": after_load, "rss_peak_mb": peak,
                  "peak_delta_mb": peak - base}))
"""


def peak_memory(
    path: str | Path, feed: dict[str, np.ndarray], profile: PhoneProfile, runs: int = 3
) -> dict:
    """Peak resident memory of loading + running one model, relative to a bare interpreter."""
    with tempfile.TemporaryDirectory() as td:
        feed_path = os.path.join(td, "feed.npz")
        np.savez(feed_path, **feed)
        prof = {k: v for k, v in profile.as_dict().items() if k != "name"}
        arg = json.dumps(
            {"model": str(path), "feed": feed_path, "profile": prof, "runs": runs}
        )
        env = {
            **os.environ,
            "PYTHONPATH": f"{SRC_DIR}{os.pathsep}{os.environ.get('PYTHONPATH', '')}",
        }
        out = subprocess.run(
            [sys.executable, "-c", _PEAK_MEM_SCRIPT, arg],
            capture_output=True,
            text=True,
            env=env,
        )
        if out.returncode != 0:
            raise RuntimeError(out.stderr[-2000:])
        return json.loads(out.stdout.strip().splitlines()[-1])


def benchmark_runner(
    runner,
    image_rgb: np.ndarray | None = None,
    profile: PhoneProfile | None = None,
    memory: bool = True,
) -> dict:
    """Latency (+ optional peak memory) for the encoder and decoder of one OnnxSam variant."""
    profile = profile or PhoneProfile()
    warn_if_bad_host(profile)
    enc_feed, dec_feed = make_feeds(runner, image_rgb)
    out = {}
    for comp, path, feed in (
        ("encoder", runner.encoder_path, enc_feed),
        ("decoder", runner.decoder_path, dec_feed),
    ):
        res = {"latency": benchmark_session(path, feed, profile)}
        if memory:
            res["memory"] = peak_memory(path, feed, profile)
        out[comp] = res
    return out
