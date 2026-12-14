# AI USE DISCLAIMER - Edited with Claude Opus 5.5 (Claude Code)
"""Model registry and shared paths.

Every notebook / script reads model locations from here, so a teammate never has to
hard-code a path. Models are pulled from the Hugging Face Hub (our "shared storage"
for official weights) and cached under ``CACHE_DIR``.
"""

from __future__ import annotations

import functools
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

# src/samphone/config.py -> SRC_DIR = src/, REPO_ROOT = repo root.
SRC_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = SRC_DIR.parent

# Big files (models, COCO images) live here. Point it at Google Drive in Colab so the
# cache survives runtime resets:  os.environ["SAMPHONE_CACHE"] = "/content/drive/MyDrive/samphone_cache"
CACHE_DIR = Path(os.environ.get("SAMPHONE_CACHE", REPO_ROOT / ".cache")).expanduser()

DATA_DIR = REPO_ROOT / "data"  # small, committed files: the fixed COCO id lists
RESULTS_DIR = (
    REPO_ROOT / "results"
)  # results.csv (append-only) + per_instance/ live here
RESULTS_FILE = RESULTS_DIR / "results.csv"
# Our own exports / compressed variants, named l0_encoder.<variant>.onnx (never committed).
MODELS_DIR = (
    CACHE_DIR / "models" if "SAMPHONE_CACHE" in os.environ else REPO_ROOT / "models"
)


@dataclass(frozen=True)
class SamModelSpec:
    """Everything needed to run one SAM family member through ONNX Runtime.

    Attributes:
        name: Short key used everywhere (results file, CLI flags).
        hf_repo / encoder_file / decoder_file: where the official ONNX files live on the HF Hub.
        encoder_size: side length of the square image the *encoder* consumes (after resize + pad).
        prompt_size: side length of the coordinate frame the *decoder* expects prompts in.
            For EfficientViT-SAM-L* this is 1024 even though the encoder sees 512 -- the
            prompt encoder / mask decoder are inherited unchanged from original SAM.
        mask_output / score_output: ONNX output names. EdgeSAM returns (scores, masks) while
            EfficientViT-SAM returns (masks, iou_predictions), so we bind by *name*, never position.
        torch_checkpoint: optional (repo, file) of the PyTorch weights, for the reference check.
    """

    name: str
    hf_repo: str
    encoder_file: str
    decoder_file: str
    encoder_size: int
    prompt_size: int = 1024
    mask_output: str = "masks"
    score_output: str = "iou_predictions"
    torch_model_name: str | None = None
    torch_checkpoint: tuple[str, str] | None = None
    notes: str = ""
    extra: dict = field(default_factory=dict)


MODELS: dict[str, SamModelSpec] = {
    "evit-sam-l0": SamModelSpec(
        name="evit-sam-l0",
        hf_repo="mit-han-lab/efficientvit-sam",
        encoder_file="onnx/l0_encoder.onnx",
        decoder_file="onnx/l0_decoder.onnx",
        encoder_size=512,
        torch_model_name="efficientvit-sam-l0",
        torch_checkpoint=("mit-han-lab/efficientvit-sam", "efficientvit_sam_l0.pt"),
        notes="Primary model. 512x512 encoder input, ~35 GMACs (paper).",
    ),
    "evit-sam-l1": SamModelSpec(
        name="evit-sam-l1",
        hf_repo="mit-han-lab/efficientvit-sam",
        encoder_file="onnx/l1_encoder.onnx",
        decoder_file="onnx/l1_decoder.onnx",
        encoder_size=512,
        torch_model_name="efficientvit-sam-l1",
        torch_checkpoint=("mit-han-lab/efficientvit-sam", "efficientvit_sam_l1.pt"),
        notes="Stretch goal (Phase 3).",
    ),
    "edgesam": SamModelSpec(
        name="edgesam",
        hf_repo="chongzhou/EdgeSAM",
        encoder_file="edge_sam_encoder.onnx",
        decoder_file="edge_sam_decoder.onnx",
        encoder_size=1024,
        mask_output="masks",
        score_output="scores",
        notes="Original EdgeSAM, the model the proposal cites (42.1 COCO mAP). Same "
        "architecture and file sizes as EdgeSAM-3x, reported alongside it. "
        "'scores' is a stability score.",
    ),
    "edgesam-3x": SamModelSpec(
        name="edgesam-3x",
        hf_repo="chongzhou/EdgeSAM",
        encoder_file="edge_sam_3x_encoder.onnx",
        decoder_file="edge_sam_3x_decoder.onnx",
        encoder_size=1024,
        mask_output="masks",
        score_output="scores",
        notes="Baseline (b): strongest existing mobile SAM. 1024x1024 encoder input. "
        "Its 'scores' output is a stability score, not predicted IoU.",
    ),
}


def get_spec(name: str) -> SamModelSpec:
    if name not in MODELS:
        raise KeyError(f"Unknown model '{name}'. Known: {sorted(MODELS)}")
    return MODELS[name]


# --- Who is running this? (the results.csv ``who`` column) ---------------------------
# Identity is per person, so it never lives in this committed file as a value. It's
# looked up at run time from the sources below.


def _git_user_name() -> str | None:
    """``git config user.name`` as seen from this repo (repo-local wins over global)."""
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "config", "user.name"],
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:  # git not installed
        return None
    return out.stdout.strip() or None


def _prompt_for_who() -> str | None:
    """Ask on the terminal. None when nobody can answer (headless run, notebook, CI)."""
    if not sys.stdin.isatty():
        return None
    try:
        answer = input("Your name for the results.csv 'who' column (GitHub username): ")
    except EOFError:
        return None
    return answer.strip() or None


@functools.cache
def resolve_who() -> str:
    """The name written to results.csv's ``who`` column, decided once per process.

    Tries, in order: the SAMPHONE_USER environment variable, ``git config user.name``,
    then a terminal prompt (skipped when nobody can answer). By convention the
    value is your GitHub username. It's lowercased and cut to its first word, so a full
    name set by mistake still gives one word ("Jack Tanny" -> "jack"), and it's "unknown"
    if every source is empty. Cached, so a prompt is shown at most once even
    though every appended row asks. The name is also written back to SAMPHONE_USER so
    subprocesses (e.g. the peak-memory probe) inherit it without prompting.
    """
    # `or` returns the first truthy value and never calls the sources after it.
    name = os.environ.get("SAMPHONE_USER") or _git_user_name() or _prompt_for_who()
    if not name or not name.strip():
        return "unknown"
    name = name.split()[0].lower()
    os.environ["SAMPHONE_USER"] = name
    return name
