# AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
"""Shared pieces of the Phase 2 compression ladder. Everyone uses these; edit with care.

Every rung starts from the SAME FP32 files and changes one thing, so each results row shows
one technique on its own (no stacking). The only chains are: quantized rungs start from the
prepped encoder (``prep_encoder``), and mixed precision starts from the best static INT8 setup.

    BASE_ENCODER  models/l0_encoder.fp32_static.onnx  (scripts/download_models.py --export)
    BASE_DECODER  models/l0_decoder.fp32_4mask.onnx   (Phase 2 uses the 4-mask decoder)

Only the encoder is compressed; the decoder stays FP32 in the main ladder.
"""

from __future__ import annotations

import datetime as _dt
import functools
import json
import os
from pathlib import Path
from typing import Callable

import numpy as np
from onnxruntime.quantization import CalibrationDataReader

from ..config import CACHE_DIR, MODELS_DIR

MODEL = "evit-sam-l0"
ENCODER_SIZE = 512
ENCODER_INPUT = "input_image"
BASE_VARIANT = "fp32-4mask"
BASE_ENCODER = MODELS_DIR / "l0_encoder.fp32_static.onnx"
BASE_DECODER = MODELS_DIR / "l0_decoder.fp32_4mask.onnx"
PREP_ENCODER = MODELS_DIR / "l0_encoder.fp32_prep.onnx"
CALIB_CACHE = CACHE_DIR / "calib" / f"l0_calib_{ENCODER_SIZE}.npy"


def encoder_path(variant: str) -> Path:
    """Where a variant's encoder lives: 'int8-static-entropy' -> models/l0_encoder.int8_static_entropy.onnx"""
    return MODELS_DIR / f"l0_encoder.{variant.replace('-', '_')}.onnx"


def check_base() -> None:
    """Fail early, with the fix, if the FP32 starting files aren't there (models/ isn't in git)."""
    missing = [p for p in (BASE_ENCODER, BASE_DECODER) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"missing {[p.name for p in missing]} in {MODELS_DIR}. Create them with "
            "`uv run scripts/download_models.py --export` (needs `uv sync --group torch`), "
            "or copy them from a teammate."
        )


def write_meta(path: Path, method: str, settings: dict) -> Path:
    """Save how a model file was made next to it (<file>.json), so anyone can rebuild it."""
    import onnxruntime as ort

    from ..results import env_info

    env = env_info()
    meta = {
        "file": path.name,
        "method": method,
        "settings": settings,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "who": env["who"],
        "onnxruntime": ort.__version__,
        "repo_commit": env["repo_commit"],
        "cpu": env["cpu"],
    }
    out = path.with_suffix(".json")
    out.write_text(json.dumps(meta, indent=2, default=str))
    return out


def build_once(
    variant: str,
    make: Callable[[Path], None],
    force: bool = False,
    method: str | None = None,
    settings: dict | None = None,
) -> Path:
    """Run ``make(out_path)`` unless the variant's file already exists (``force=True`` rebuilds)."""
    out = encoder_path(variant)
    if out.exists() and not force:
        print(f"{out.name} exists, skipping build (force=True rebuilds)")
        return out
    check_base()
    out.parent.mkdir(parents=True, exist_ok=True)
    make(out)
    if not out.exists():
        raise RuntimeError(f"build for {variant} finished but {out} was not written")
    write_meta(out, method or variant, settings or {})
    print(f"wrote {out}")
    return out


# ---- shared prep step -------------------------------------------------------------------------


def prep_encoder(force: bool = False) -> Path:
    """ORT's recommended pre-quantization step: shape inference + basic graph cleanup.

    All quantized rungs (INT8 dynamic / static / mixed / SmoothQuant) start from this file.
    The graph-opt and FP16 rungs start from BASE_ENCODER.
    """
    from onnxruntime.quantization import quant_pre_process

    check_base()
    if PREP_ENCODER.exists() and not force:
        return PREP_ENCODER
    quant_pre_process(str(BASE_ENCODER), str(PREP_ENCODER))
    write_meta(
        PREP_ENCODER,
        "prep",
        {"tool": "quant_pre_process", "source": BASE_ENCODER.name},
    )
    print(f"wrote {PREP_ENCODER}")
    return PREP_ENCODER


# ---- calibration data (static INT8 only) ------------------------------------------------------


def calibration_tensors(n: int | None = None, force: bool = False) -> np.ndarray:
    """Preprocessed calibration images, (N, 3, 512, 512) float32, memory-mapped from disk.

    Uses ONLY data/coco_calib_ids.txt (300 images), never the eval split.
    Built once (~0.9 GB file under the cache dir), then reused by every calibration method.
    """
    from .. import coco as C
    from ..preprocess import load_rgb, preprocess_image

    ids = C.load_split("calib")
    if force or not CALIB_CACHE.exists():
        coco = load_coco()
        paths = C.fetch_images(coco, ids)
        CALIB_CACHE.parent.mkdir(parents=True, exist_ok=True)
        tmp = CALIB_CACHE.with_name(CALIB_CACHE.stem + ".part.npy")
        arr = np.lib.format.open_memmap(
            tmp,
            mode="w+",
            dtype=np.float32,
            shape=(len(ids), 3, ENCODER_SIZE, ENCODER_SIZE),
        )
        for i, p in enumerate(paths):
            arr[i] = preprocess_image(load_rgb(p), ENCODER_SIZE)[0]
        arr.flush()
        del arr
        tmp.rename(CALIB_CACHE)
        print(f"wrote {CALIB_CACHE} ({len(ids)} calib images)")
    arr = np.load(CALIB_CACHE, mmap_mode="r")
    return arr[:n] if n else arr


class CalibReader(CalibrationDataReader):
    """Feeds calibration images to ORT's calibrator one at a time.

    ``__len__`` and ``set_range`` let ORT calibrate in slices (extra_options
    ``CalibStridedMinMax``, used by int8_static for Entropy / Percentile, which otherwise keep
    every image's activations in memory at once).
    """

    def __init__(self, n: int | None = None, input_name: str = ENCODER_INPUT):
        self.data = calibration_tensors(n)
        self.input_name = input_name
        self.start, self.end = 0, len(self.data)
        self.i = 0

    def __len__(self):
        return len(self.data)

    def set_range(self, start_index: int, end_index: int):
        self.start, self.end = start_index, min(end_index, len(self.data))
        self.i = self.start

    def get_next(self):
        if self.i >= self.end:
            return None
        x = np.ascontiguousarray(self.data[self.i : self.i + 1])
        self.i += 1
        return {self.input_name: x}

    def rewind(self):
        self.i = self.start


# ---- quick check (minutes, not the 1,000-image eval) -------------------------------------------


@functools.lru_cache(maxsize=1)
def load_coco():
    """COCO annotations, loaded once per process (~20 s)."""
    from .. import coco as C

    return C.load_coco()


def quick_check(
    encoder: str | Path,
    variant: str,
    n_images: int = 20,
    decoder: str | Path | None = None,
) -> dict:
    """Size + how closely a variant's masks match FP32's, on the repro split (not eval).

    Catches broken builds in minutes. It is NOT the reported accuracy: that is the 1,000-image
    ``src/eval_miou.py`` run in the final-run section. Nothing is written to results.csv.
    """
    from .. import coco as C
    from ..accuracy import agreement
    from ..model_stats import file_size_mb
    from ..profile import PhoneProfile
    from ..sam_onnx import OnnxSam

    check_base()
    # Accuracy doesn't depend on threads: all cores + full graph opt, like eval_miou.py.
    fast = PhoneProfile(
        threads=os.cpu_count(), graph_optimization="all"
    ).session_options()
    ref = OnnxSam(
        MODEL,
        encoder_path=BASE_ENCODER,
        decoder_path=BASE_DECODER,
        session_options=fast,
        variant=BASE_VARIANT,
    )
    var = OnnxSam(
        MODEL,
        encoder_path=encoder,
        decoder_path=decoder or BASE_DECODER,
        session_options=fast,
        variant=variant,
    )
    ag = agreement(var, ref, load_coco(), C.load_split("repro"), max_images=n_images)
    size, base = file_size_mb(encoder), file_size_mb(BASE_ENCODER)
    return {
        "variant": variant,
        "encoder": Path(encoder).name,
        "size_mb": round(size, 2),
        "smaller_than_fp32": f"{base / size:.2f}x",
        "agreement_vs_fp32": ag,
    }
