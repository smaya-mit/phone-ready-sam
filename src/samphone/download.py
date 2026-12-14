"""Fetch official model files (ONNX + PyTorch checkpoints) into the shared cache."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from .config import CACHE_DIR, SamModelSpec, get_spec

EFFICIENTVIT_REPO_URL = "https://github.com/mit-han-lab/efficientvit.git"
# The PyTorch reference's code, pinned so every run uses the same commit.
EFFICIENTVIT_COMMIT = "de7d7733cc0329f391b33f1f459271562ec27bd5"


def _hf_download(repo: str, filename: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo_id=repo, filename=filename, cache_dir=str(CACHE_DIR / "hf")
        )
    )


def fetch_onnx(spec: SamModelSpec | str) -> tuple[Path, Path]:
    """Return local paths to (encoder.onnx, decoder.onnx), downloading if needed."""
    spec = get_spec(spec) if isinstance(spec, str) else spec
    enc = _hf_download(spec.hf_repo, spec.encoder_file)
    dec = _hf_download(spec.hf_repo, spec.decoder_file)
    return enc, dec


def fetch_torch_checkpoint(spec: SamModelSpec | str) -> Path:
    spec = get_spec(spec) if isinstance(spec, str) else spec
    if spec.torch_checkpoint is None:
        raise ValueError(f"{spec.name} has no PyTorch checkpoint registered.")
    return _hf_download(*spec.torch_checkpoint)


def ensure_efficientvit_repo(commit: str = EFFICIENTVIT_COMMIT) -> Path:
    """Put mit-han-lab/efficientvit at the pinned commit on sys.path, for the PyTorch reference.

    We deliberately do NOT ``pip install`` it: its requirements pull in diffusion / training
    stacks we never use. The SAM model only needs torch, torchvision, omegaconf and
    ``segment_anything`` (see requirements-torch.txt).

    Args:
        commit: full hash to check out. An existing clone at another commit is moved to it.
            It is recorded in every results row (``details.env.efficientvit_commit``).
    """
    dest = CACHE_DIR / "efficientvit"
    if not (dest / ".git").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", EFFICIENTVIT_REPO_URL, str(dest)],
            check=True,
        )
    # Needs the network only when the commit differs.
    if efficientvit_commit() != commit:
        git = ["git", "-C", str(dest)]
        subprocess.run(
            [*git, "fetch", "-q", "--depth", "1", "origin", commit], check=True
        )
        subprocess.run([*git, "checkout", "-q", commit], check=True)
    if str(dest) not in sys.path:
        sys.path.insert(0, str(dest))
    return dest


def efficientvit_commit() -> str | None:
    dest = CACHE_DIR / "efficientvit"
    if not (dest / ".git").exists():
        return None
    out = subprocess.run(
        ["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    return out.stdout.strip() or None
