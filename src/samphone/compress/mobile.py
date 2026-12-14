# AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
"""Mobile readiness. Runs on ANY variant file; not a rung itself.

What: ORT's model usability checker reports, per model, how much of the graph NNAPI (Android)
and Core ML (iOS) can take, and how many partitions it splits into. Each handoff between the
accelerator and the CPU costs time. Then convert final models to the .ort mobile format.

This is static analysis: it doesn't run anything on an accelerator, and real support also
depends on the phone's OS and ORT version. Report % of ops supported and partition counts only.

Notes:
- Run it on the FP32 base FIRST. If an op in EfficientViT blocks Core ML / NNAPI, better to
  know now. Fixes to try: fixed shapes (fp32_static already has batch 1), op rewrites, re-export.
- Expect QDQ (static INT8) to fare far better than dynamic INT8: ConvInteger / MatMulInteger
  are generally not supported by the accelerators.
- FP32 base (ORT 1.32, 2026-11-24): NNAPI 433/436 nodes in 2 partitions (MAYBE); Core ML
  NeuralNetwork blocked by the 2 ReduceMean in the final LayerNorm (/enc/norm, 4 partitions, NO);
  Core ML MLProgram blocked by the 4 Pad in the linear-attention blocks (stages.4
  context_module, 6 partitions, NO). 3 nodes are unsupported everywhere for a dynamic shape.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

CHECKER = "onnxruntime.tools.check_onnx_model_mobile_usability"
CONVERTER = "onnxruntime.tools.convert_onnx_models_to_ort"
# The checker reports one block per execution provider, in this order.
EPS = ("NNAPI", "CoreML NeuralNetwork", "CoreML MLProgram")
EP_SHORT = {
    "NNAPI": "NNAPI",
    "CoreML NeuralNetwork": "CoreML NN",
    "CoreML MLProgram": "CoreML MLP",
}
# Every variant may be checked and converted; these notes are printed with --ort so
# nobody mistakes what the .ort file is good for. The team builds and reports on Apple
# Silicon Macs, so "built on this machine" means ARM64, the same CPU family as phones.
ORT_NOTES = {
    "fp32-graphopt-offline": (
        "CPU fusions baked in on the build machine (ARM64 on our Macs; e.g. NhwcFusedConv). "
        "NNAPI / Core ML can't take those com.microsoft ops, so expect a CPU-only phone model."
    ),
    "int8-dynamic": (
        "ConvInteger / MatMulInteger aren't supported by NNAPI or Core ML, so this runs on "
        "the phone's CPU only. Kept as a CPU-only phone model."
    ),
}


def _run_tool(*args: str) -> str:
    """Run an ORT tool as ``python -m <tool> ...`` and return stdout + stderr.

    The tools log through Python's logging module, which writes to stderr, so the report is
    mostly in stderr. A tool module isn't importable as a function (``import onnxruntime``
    doesn't load ``onnxruntime.tools``), which is why these run as subprocesses.
    """
    r = subprocess.run([sys.executable, "-m", *args], capture_output=True, text=True)
    out = r.stdout + r.stderr
    if r.returncode:
        raise RuntimeError(f"{args[0]} failed (exit {r.returncode}):\n{out[-2000:]}")
    return out


def check_usability(model: str | Path) -> str:
    """Run the usability checker on one model and return its full text report."""
    return _run_tool(CHECKER, "--log_level", "info", str(model))


def parse_report(text: str) -> dict:
    """Summarize one ``check_usability()`` report as ``{ep: {...}}`` for each EP in ``EPS``.

    Each EP's block starts with ``Checking <EP>`` and ends with ``================``. The lines
    worth keeping look like this (FP32 base, ORT 1.32):

        INFO:  Checking CoreML NeuralNetwork
        INFO:  4 partitions with a total of 431/436 nodes can be handled by the CoreML NeuralNetwork EP.
        INFO:  	Partition sizes: [373, 51, 2, 5]
        INFO:  	Unsupported ops: ai.onnx:ReduceMean
        INFO:  Unsupported nodes due to input having a dynamic shape=3
        INFO:  Model should perform well with CoreML NeuralNetwork as is: NO

    Returns, per EP: ``partitions``, ``nodes_supported``, ``nodes_total`` and
    ``frac_nodes_supported`` (0-1; the proposal reports it as a %). Raises ValueError if a block
    has no partitions line, so a change in the checker's wording fails loudly.
    """
    summary = {}
    for ep in EPS:
        # This EP's block: from its "Checking <EP>" header up to the next "Checking".
        block = text.split(f"Checking {ep}")[1].split("Checking")[0]
        m = re.search(r"(\d+) partitions? with a total of (\d+)/(\d+) nodes", block)
        if m is None:
            raise ValueError(f"no partitions line for {ep}:\n{block}")
        partitions, supported, total = map(int, m.groups())
        summary[ep] = {
            "partitions": partitions,
            "nodes_supported": supported,
            "nodes_total": total,
            "frac_nodes_supported": supported / total,
        }
    return summary


def to_ort(model: str | Path, output_dir: str | Path | None = None) -> Path:
    """Convert one .onnx to the .ort mobile format and return the .ort path.

    Uses the "Runtime" optimization style, which ORT recommends when the model will run on
    NNAPI or Core ML: only basic optimizations are applied now, and the rest are recorded and
    applied on the phone after the accelerator has claimed its nodes. ("Fixed" bakes in the
    optimizations of the machine doing the conversion.)

    Writes ``<stem>.with_runtime_opt.ort`` and a ``.required_operators...config`` (the op list
    for a minimal ORT build) next to the model, or in ``output_dir``. Never commit .ort files.
    """
    model = Path(model)
    out_dir = Path(output_dir) if output_dir else model.parent
    args = [CONVERTER, "--optimization_style", "Runtime", "--output_dir", str(out_dir)]
    _run_tool(*args, str(model))
    ort_path = out_dir / f"{model.stem}.with_runtime_opt.ort"
    if not ort_path.exists():
        raise RuntimeError(f"conversion finished but {ort_path} was not written")
    return ort_path


def ort_note(variant: str) -> str | None:
    """A caveat to print when converting ``variant`` to .ort, or None.

    Nothing is refused: the FP32 base is a phone-CPU reference, int8-dynamic is kept
    as a CPU-only model, and fp32-graphopt-offline is valid on ARM64 like the Macs we report on.
    """
    return ORT_NOTES.get(variant)


# ---- recording (results.csv rows of kind "mobile") ---------------------------------


def record(variant: str, encoder: str | Path) -> dict:
    """Check one encoder file, append a ``kind="mobile"`` row to results.csv, return its summary.

    The row has model / variant / component="encoder" / size_mb and the usual environment
    columns. The per-EP summary from ``parse_report`` is in ``details["mobile"]``. ORT's
    version is in ``ort_version``, and it matters: support differs between ORT releases.
    """
    from ..model_stats import file_size_mb
    from ..results import append_row
    from .common import MODEL

    encoder = Path(encoder)
    summary = parse_report(check_usability(encoder))
    append_row(
        "mobile",
        MODEL,
        variant,
        "encoder",
        size_mb=file_size_mb(encoder),
        details={"encoder": encoder.name, "mobile": summary},
    )
    return summary


def check_all(targets: dict[str, Path]) -> dict[str, dict]:
    """``record()`` every ``{variant: encoder path}`` and return ``{variant: summary}``."""
    out = {}
    for variant, path in targets.items():
        print(f"checking {variant} ({Path(path).name}) ...")
        out[variant] = record(variant, path)
    return out


def format_table(summaries: dict[str, dict]) -> str:
    """``{variant: parse_report(...)}`` as a text table: % of nodes and partitions per EP."""
    width = max([len(v) for v in summaries] + [len("variant")])
    head = f"{'variant':{width}s}  " + "  ".join(f"{EP_SHORT[ep]:>16s}" for ep in EPS)
    lines = [head, "-" * len(head)]
    for variant, s in summaries.items():
        cells = [
            f"{100 * s[ep]['frac_nodes_supported']:5.1f}% / {s[ep]['partitions']} part"
            for ep in EPS
        ]
        lines.append(f"{variant:{width}s}  " + "  ".join(f"{c:>16s}" for c in cells))
    return "\n".join(lines)
