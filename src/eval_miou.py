#!/usr/bin/env python
"""THE accuracy script: mIoU on data/coco_eval_ids.txt with GT-box and center-point prompts.

Appends one row (miou_box + miou_point) to results/results.csv and writes per-instance IoUs to
results/per_instance/ for paired comparisons in Phase 2.

Examples:
    uv run src/eval_miou.py --model evit-sam-l0                     # official ONNX, FP32
    uv run src/eval_miou.py --model evit-sam-l0 --torch             # PyTorch FP32 reference
    uv run src/eval_miou.py --model edgesam-3x --max-images 100     # quick look
    uv run src/eval_miou.py --model evit-sam-l0 --variant fp32-4mask --score stability \
        --encoder models/l0_encoder.fp32_static.onnx --decoder models/l0_decoder.fp32_4mask.onnx
    uv run src/eval_miou.py --model evit-sam-l0 --variant int8-static-entropy \
        --encoder models/l0_encoder.int8static_entropy.onnx --decoder models/l0_decoder.fp32_4mask.onnx
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from samphone import coco as C  # noqa: E402
from samphone.accuracy import evaluate  # noqa: E402
from samphone.config import RESULTS_DIR  # noqa: E402
from samphone.profile import PhoneProfile  # noqa: E402
from samphone.results import append_row, new_records_path  # noqa: E402


def main():
    """Evaluate one model variant on one split, then log it.

    Writes one accuracy row to results.csv and one JSONL file of per-object IoUs. A run with
    --max-images is logged too, with its smaller n_images, so check that column before quoting.
    """
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", required=True)
    ap.add_argument(
        "--variant",
        default=None,
        help="label for this variant (default fp32 / torch-fp32)",
    )
    ap.add_argument("--encoder")
    ap.add_argument("--decoder")
    ap.add_argument(
        "--torch",
        action="store_true",
        help="evaluate the PyTorch reference instead of ONNX",
    )
    ap.add_argument(
        "--score",
        choices=["model", "stability"],
        default="model",
        help="rank candidate masks by the decoder's own score (default) or by SAM's "
        "stability score; 'stability' appends -stability to the variant label",
    )
    ap.add_argument("--split", default="eval")
    ap.add_argument("--max-images", type=int)
    ap.add_argument(
        "--cuda",
        action="store_true",
        help="ORT CUDA provider (needs onnxruntime-gpu; accuracy only!)",
    )
    args = ap.parse_args()
    if args.torch and (args.encoder or args.decoder):
        ap.error("--torch can't be combined with --encoder/--decoder")
    if args.torch and args.variant not in (None, "torch-fp32"):
        ap.error("--torch is always logged as torch-fp32: drop --variant")
    if not args.torch and args.variant == "torch-fp32":
        ap.error("torch-fp32 is reserved for the PyTorch reference: use --torch")
    if args.torch and args.score != "model":
        ap.error("--score applies to ONNX runs only")
    if (args.encoder or args.decoder) and args.variant in (None, "fp32"):
        ap.error("--encoder/--decoder need their own --variant label (not fp32)")

    # Both runners have the same set_image / predict interface, so evaluate() takes either.
    if args.torch:
        from samphone.sam_torch import TorchEfficientViTSam

        runner = TorchEfficientViTSam(args.model)
    else:
        from samphone.sam_onnx import OnnxSam

        # Accuracy doesn't depend on threads; use every core + full graph optimization for speed.
        fast = PhoneProfile(
            threads=os.cpu_count(), graph_optimization="all"
        ).session_options()
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"] if args.cuda else None
        )
        runner = OnnxSam(
            args.model,
            encoder_path=args.encoder,
            decoder_path=args.decoder,
            session_options=fast,
            providers=providers,
            variant=args.variant or "fp32",
            score=args.score,
        )
        if args.score == "stability":
            n_masks = runner.decoder.get_outputs()
            n_masks = next(
                o for o in n_masks if o.name == runner.spec.mask_output
            ).shape[1]
            if n_masks == 1:
                ap.error(
                    "--score stability needs a 4-mask decoder (the official L0 decoder "
                    "returns one mask): pass --decoder models/l0_decoder.fp32_4mask.onnx"
                )
            if not runner.variant.endswith("-stability"):
                runner.variant += "-stability"
    # ONNX: runner.variant already carries any -stability suffix. Torch: torch-fp32.
    variant = (args.variant or runner.variant) if args.torch else runner.variant

    coco = C.load_coco()
    ids = C.load_split(args.split)
    rec_path = new_records_path(args.model, variant, args.split)
    summary = evaluate(
        runner, coco, ids, max_images=args.max_images, records_path=rec_path
    )
    append_row(
        "accuracy",
        args.model,
        variant,
        "both",
        miou_box=summary["box"]["miou"],
        miou_point=summary["point"]["miou"],
        split=args.split,
        n_images=summary["box"]["n_images"],
        details={
            "summary": summary,
            "per_instance_file": str(rec_path.relative_to(RESULTS_DIR.parent)),
            "score_rule": "torch-upstream" if args.torch else args.score,
        },
    )
    for prompt, s in summary.items():
        print(
            f"{args.model} {variant} {prompt:5s} mIoU {s['miou']:.2f}  (S {s['miou_small']:.1f} / "
            f"M {s['miou_medium']:.1f} / L {s['miou_large']:.1f}, n={s['n_instances']})"
        )


if __name__ == "__main__":
    main()
