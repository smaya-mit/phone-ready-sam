# AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
"""Python reference masks for checking the browser demo's JavaScript (test/check.mjs).

For a few repro images (never eval), runs the real pipeline (samphone.sam_onnx.OnnxSam) with
the demo's encoders and saves, per image: the PIL-resized pixels the encoder sees, the prompts
(GT box and center click, as in the accuracy protocol) and Python's masks. check.mjs feeds the
same pixels and prompts through demo/web/sam.js + onnxruntime-web and compares masks.

    uv run demo/web/test/make_reference.py            # writes .cache/web_demo_ref/
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from samphone.accuracy import _prompt_kwargs  # noqa: E402
from samphone.coco import fetch_images, image_path, instances, load_coco  # noqa: E402
from samphone.coco import load_split  # noqa: E402
from samphone.preprocess import load_rgb, longest_side_shape  # noqa: E402
from samphone.sam_onnx import OnnxSam  # noqa: E402

OUT = ROOT / ".cache" / "web_demo_ref"
DECODER = ROOT / "models" / "l0_decoder.fp32_4mask.onnx"
ENCODERS = {
    "fp32": ROOT / "models" / "l0_encoder.fp32_static.onnx",
    "headline": ROOT / "models" / "l0_encoder.w8a8_bc_sq_foldonly_mixed_k28_nr.onnx",
    "w8fp16": ROOT / "models" / "l0_encoder.w8_fp16_bc.onnx",  # the GPU encoder
}
N_IMAGES, N_OBJECTS = 4, 4


def main() -> None:
    import onnxruntime as ort

    OUT.mkdir(parents=True, exist_ok=True)
    coco = load_coco()
    ids = load_split("repro")[:N_IMAGES]
    fetch_images(coco, ids)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    runners = {
        k: OnnxSam("evit-sam-l0", e, DECODER, session_options=opts, variant=k)
        for k, e in ENCODERS.items()
    }
    cases = []
    for img_id in ids:
        img = load_rgb(image_path(coco, img_id))
        h, w = img.shape[:2]
        nh, nw = longest_side_shape(h, w, 512)
        resized = np.asarray(Image.fromarray(img).resize((nw, nh), Image.BILINEAR))
        (OUT / f"{img_id}_rgb.bin").write_bytes(resized.tobytes())
        for r in runners.values():
            r.set_image(img)
        for ann in instances(coco, img_id)[:N_OBJECTS]:
            gt = coco.annToMask(ann).astype(bool)
            for prompt in ("box", "point"):
                kw = _prompt_kwargs(prompt, ann, gt)
                case = {
                    "image_id": img_id,
                    "h": h,
                    "w": w,
                    "nh": nh,
                    "nw": nw,
                    "ann_id": ann["id"],
                    "prompt": prompt,
                    "box": kw["box"].tolist() if "box" in kw else None,
                    "points": (
                        [
                            {"x": float(x), "y": float(y), "label": 1}
                            for x, y in kw["points"]
                        ]
                        if "points" in kw
                        else []
                    ),
                    "masks": {},
                }
                for k, r in runners.items():
                    name = f"{img_id}_{ann['id']}_{prompt}_{k}.bin"
                    (OUT / name).write_bytes(np.packbits(r.predict(**kw)).tobytes())
                    case["masks"][k] = name
                cases.append(case)
    (OUT / "cases.json").write_text(json.dumps(cases, indent=1))
    print(f"{len(cases)} cases from {len(ids)} repro images -> {OUT}")


if __name__ == "__main__":
    main()
