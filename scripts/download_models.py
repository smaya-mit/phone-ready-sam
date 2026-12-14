#!/usr/bin/env python
# AI USE DISCLAIMER - Edited with Claude Opus 5.5 (Claude Code)
"""Fetch the official ONNX models (and optionally PyTorch checkpoints) into the shared cache.

    uv run scripts/download_models.py                       # L0 + EdgeSAM ONNX
    uv run scripts/download_models.py --export              # + L0's Phase 2 base files in models/
    uv run scripts/download_models.py --models evit-sam-l1 --torch

--export re-exports the two files Phase 2 starts from, which Hugging Face
doesn't host: l0_encoder.fp32_static.onnx (batch fixed to 1) and l0_decoder.fp32_4mask.onnx
(all 4 mask tokens). It needs `uv sync --group torch`, takes about a minute, and skips files
that already exist (--force rebuilds). It does the same as notebook 01 §4b, without the notebook.

Set SAMPHONE_CACHE to put them on a shared Drive folder (Colab). Files are never committed.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from samphone.config import MODELS, MODELS_DIR  # noqa: E402
from samphone.download import fetch_onnx, fetch_torch_checkpoint  # noqa: E402

L0_ENCODER = MODELS_DIR / "l0_encoder.fp32_static.onnx"
L0_DECODER = MODELS_DIR / "l0_decoder.fp32_4mask.onnx"


def export_l0_base(force: bool = False) -> None:
    """Re-export L0's Phase 2 base files from the PyTorch checkpoint, then check the encoder."""
    import numpy as np
    import onnxruntime as ort

    if L0_ENCODER.exists() and L0_DECODER.exists() and not force:
        print(
            f"export: {L0_ENCODER.name} and {L0_DECODER.name} exist (--force rebuilds)"
        )
        return
    from samphone.sam_torch import export_decoder, export_encoder, load_torch_model

    # Clones the pinned efficientvit repo and downloads the .pt checkpoint.
    model = load_torch_model("evit-sam-l0")
    export_decoder("evit-sam-l0", L0_DECODER, model=model)
    export_encoder("evit-sam-l0", L0_ENCODER, model=model)

    # Same weights as the official encoder? Compare embeddings on one seeded input.
    def embed(path, x):
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        return sess.run(None, {"input_image": x})[0].ravel()

    x = np.random.default_rng(0).standard_normal((1, 3, 512, 512)).astype(np.float32)
    a, b = embed(fetch_onnx("evit-sam-l0")[0], x), embed(L0_ENCODER, x)
    cos = float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
    if cos < 0.9999:
        raise RuntimeError(
            f"re-exported encoder disagrees with the official one (cosine {cos})"
        )
    print(f"export: wrote {L0_ENCODER} and {L0_DECODER}")
    print(f"        encoder matches the official file (cosine {cos:.6f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--models",
        nargs="+",
        default=["evit-sam-l0", "edgesam-3x"],
        choices=sorted(MODELS),
    )
    ap.add_argument(
        "--torch",
        action="store_true",
        help="also fetch PyTorch checkpoints (reference check)",
    )
    ap.add_argument(
        "--export",
        action="store_true",
        help="also re-export L0's Phase 2 base files into models/ (needs the torch group)",
    )
    ap.add_argument(
        "--force", action="store_true", help="with --export: rebuild existing files"
    )
    args = ap.parse_args()
    for name in args.models:
        enc, dec = fetch_onnx(name)
        print(f"{name}\n  encoder {enc}\n  decoder {dec}")
        if args.torch and MODELS[name].torch_checkpoint:
            print(f"  torch   {fetch_torch_checkpoint(name)}")
    if args.export:
        export_l0_base(force=args.force)
