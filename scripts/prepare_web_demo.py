#!/usr/bin/env python
# AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
"""Fill demo/web/ with what the browser demo loads but git doesn't keep.

- models/: the FP32 4-mask decoder, the FP32 encoder, the headline encoder, the GPU encoder
  (w8-fp16-bc, made WebGPU-ready below) and models.json (labels, file sizes, eval mIoU).
  The encoders come from models/ (build them first: ``uv run src/compress.py --build-all``).
- vendor/ort/: onnxruntime-web, pinned (WebAssembly build, plus the WebGPU build for the GPU
  encoder), from jsdelivr.
- samples/: a few COCO val2017 photos from the repro split (never eval).

    uv run scripts/prepare_web_demo.py
    uv run scripts/serve_web_demo.py      # then open http://localhost:8000
"""

import json
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from samphone.compress import HEADLINE  # noqa: E402
from samphone.compress.common import encoder_path  # noqa: E402
from samphone.compress.webgpu import webgpu_ready  # noqa: E402

WEB = ROOT / "demo" / "web"
ORT_WEB = "1.31.1"  # released 2026-10-26
ORT_FILES = (
    "ort.wasm.min.mjs",
    "ort-wasm-simd-threaded.mjs",
    "ort-wasm-simd-threaded.wasm",
    # WebGPU build, loaded only when the GPU encoder is picked
    "ort.webgpu.min.mjs",
    "ort-wasm-simd-threaded.asyncify.mjs",
    "ort-wasm-simd-threaded.asyncify.wasm",
)
DECODER = ROOT / "models" / "l0_decoder.fp32_4mask.onnx"
# The demo's encoders: three per backend, GPU first (Phase 4). Numbers shown on the page:
# - miou: eval split, box / point, run ON THE iPHONE (16 Pro Max, Safari) where it could be;
#   FP32 can't finish an eval on the iPhone GPU (out of memory), so its GPU number is from the
#   laptop GPU (the same 79.31 / 56.34 as on every other backend).
# - phone_ms: iPhone 16 Pro Max encode median from one bench session per backend, so the
#   three models of a backend are compared within one session (docs/phase4-reproduce.md).
# Each number names its session_id in results.csv.
DEVICE = "iPhone 16 Pro Max, Safari"
ENCODERS = {
    "gpu_g4": {
        "short": "G4",  # the compact phone layout
        "label": "G4: INT8 weights + FP16",
        "role": "ours",
        "variant": "w8-fp16-bc",  # the page's copy: long convs in FP32 (webgpu_ready)
        "ep": "webgpu",
        "miou": "79.31 / 56.41",
        "miou_session": "16f50a32e0",
        "phone_ms": 238,
        "phone_session": "0551b5669a",
    },
    "gpu_edgesam": {
        "short": "EdgeSAM",  # the compact phone layout
        "label": "EdgeSAM-3x",
        "role": "baseline",
        "variant": "edgesam-3x",
        "ep": "webgpu",
        "miou": "77.26 / 52.75",
        "miou_session": "aedae766ad",
        "phone_ms": 154,
        "phone_session": "0551b5669a",
    },
    "gpu_fp32": {
        "short": "FP32",  # the compact phone layout
        "label": "FP32 original",
        "role": "original",
        "variant": "fp32-static",
        "file_path": ROOT / "models" / "l0_encoder.fp32_static.onnx",
        "ep": "webgpu",
        "miou": "79.31 / 56.34",
        "miou_session": "6c8d228dc1",
        "miou_note": "laptop GPU: FP32 can't finish an eval on the iPhone GPU",
        "phone_ms": 293,
        "phone_session": "0551b5669a",
        "warn": "Often crashes phone browsers (out of memory)",
    },
    "cpu_v4": {
        "short": "V4",  # the compact phone layout
        "label": "V4: INT8 headline",
        "role": "ours",
        "variant": HEADLINE,
        "ep": "wasm",
        "miou": "79.17 / 55.95",
        "miou_session": "15c110b56a",
        "phone_ms": 832,
        "phone_session": "5c36d1c919",
    },
    "cpu_edgesam": {
        "short": "EdgeSAM",  # the compact phone layout
        "label": "EdgeSAM-3x",
        "role": "baseline",
        "variant": "edgesam-3x",
        "ep": "wasm",
        "miou": "77.26 / 52.75",
        "miou_session": "15c110b56a",
        "phone_ms": 617,
        "phone_session": "5c36d1c919",
    },
    "cpu_fp32": {
        "short": "FP32",  # the compact phone layout
        "label": "FP32 original",
        "role": "original",
        "variant": "fp32-static",
        "file_path": ROOT / "models" / "l0_encoder.fp32_static.onnx",
        "ep": "wasm",
        "miou": "79.31 / 56.34",
        "miou_session": "aedae766ad",
        "phone_ms": 979,
        "phone_session": "5c36d1c919",
    },
}
# On-device benchmark (bench.html): the compressed L0 encoders vs EdgeSAM-3x and FP32 L0,
# on the GPU (WebGPU) and the CPU (WebAssembly). (key, label, file, input size, backend, family,
# is a reference for speedups, checked by default[, graph-optimization level, default "all"]).
# Files come from models/ (build the headline-webgpu variants with uv run src/compress.py
# --method webgpu) and the HF cache.
BENCH = [
    (
        "gpu_headline",
        "L0 headline for GPU (V4 plan, FP16 + INT8 grid)",
        "headline-webgpu",
        512,
        "webgpu",
        "l0",
        False,
        True,
    ),
    (
        "gpu_noact",
        "L0 V4 weights, FP16 activations",
        "headline-webgpu-noact",
        512,
        "webgpu",
        "l0",
        False,
        False,
    ),
    (
        "gpu_w8fp16",
        "L0 INT8 weights + FP16 (V5, demo copy)",
        "w8-fp16-bc-webgpu",
        512,
        "webgpu",
        "l0",
        False,
        False,
    ),
    (
        "gpu_g0b",
        "GPU ladder G0b: INT8 weights, all FP32 (memory vs FP16 math)",
        "w8-fp16-bc-webgpu-all32",
        512,
        "webgpu",
        "l0",
        False,
        False,
    ),
    (
        "gpu_g1",
        "GPU ladder G1: FP32 weights, all FP16",
        "fp16-webgpu",
        512,
        "webgpu",
        "l0",
        False,
        False,
    ),
    (
        "gpu_g2",
        "GPU ladder G2: INT8 weights, all FP16",
        "w8-fp16-bc-webgpu-all16",
        512,
        "webgpu",
        "l0",
        False,
        False,
    ),
    (
        "gpu_g3a",
        "GPU ladder G3a: G2 + attention in FP32",
        "w8-fp16-bc-webgpu-attn32",
        512,
        "webgpu",
        "l0",
        False,
        False,
    ),
    (
        "gpu_conv512",
        "G3b rule, convs with reduction >= 512 in FP32 (33)",
        "w8-fp16-bc-webgpu-conv512",
        512,
        "webgpu",
        "l0",
        False,
        False,
    ),
    (
        "gpu_conv2048",
        "G3b rule, reduction >= 2048 in FP32 (10)",
        "w8-fp16-bc-webgpu-conv2048",
        512,
        "webgpu",
        "l0",
        False,
        False,
    ),
    (
        "gpu_conv4096",
        "G3b rule, reduction >= 4096 in FP32 (1)",
        "w8-fp16-bc-webgpu-conv4096",
        512,
        "webgpu",
        "l0",
        False,
        False,
    ),
    (
        "gpu_edgesam",
        "EdgeSAM-3x (FP32)",
        "edgesam-3x",
        1024,
        "webgpu",
        "edgesam",
        True,
        True,
    ),
    (
        "gpu_fp32",
        "L0 FP32 original (may run out of memory on a phone)",
        "fp32-static",
        512,
        "webgpu",
        "l0-fp32",
        True,
        False,
    ),
    (
        "cpu_headline",
        "L0 headline (V4, INT8)",
        HEADLINE,
        512,
        "wasm",
        "l0",
        False,
        True,
    ),
    (
        "cpu_attn",
        "L0 V4-attn (INT8, attention in FP32)",
        "w8a8-bc-sq-foldonly-attn24",
        512,
        "wasm",
        "l0",
        False,
        False,
    ),
    (
        "cpu_edgesam",
        "EdgeSAM-3x (FP32)",
        "edgesam-3x",
        1024,
        "wasm",
        "edgesam",
        True,
        True,
    ),
    ("cpu_fp32", "L0 FP32 original", "fp32-static", 512, "wasm", "l0-fp32", True, True),
    # The layout question on the phone's CPU: is V4's gain the neck's Resizes running channels-last?
    # Fair FP32: its Resizes wrapped as Transpose -> NHWC Resize -> Transpose, with graph
    # optimization off (at higher levels ORT cancels the Transposes). V4 at "extended": no layout
    # transformer, so its Resizes stay channels-first.
    (
        "cpu_fp32_nhwc",
        "L0 FP32, Resizes channels-last (fair baseline), opt off",
        "fp32-static-nhwc-resize",
        512,
        "wasm",
        "l0",
        False,
        False,
        "disabled",
    ),
    (
        "cpu_headline_ext",
        "L0 headline (V4), opt extended (no channels-last layout)",
        "w8a8-bc-sq-foldonly-mixed-k28-nr",
        512,
        "wasm",
        "l0",
        False,
        False,
        "extended",
    ),
]
SAMPLE_IDS = (
    17178,
    31217,
    147338,
    240250,
    224222,
)  # repro split, data/coco_repro_ids.txt


def mb(path: Path) -> float:
    return round(path.stat().st_size / 2**20, 1)


def copy(src: Path, dst: Path) -> None:
    if not dst.exists() or dst.stat().st_size != src.stat().st_size:
        shutil.copy2(src, dst)


def main() -> None:
    models, vendor, samples = WEB / "models", WEB / "vendor" / "ort", WEB / "samples"
    for d in (models, vendor, samples):
        d.mkdir(parents=True, exist_ok=True)

    manifest = {
        "default": {"webgpu": "gpu_g4", "wasm": "cpu_v4"},
        "device": DEVICE,
        "encoders": {},
        "samples": [],
    }
    edgesam_dec = edgesam_decoder_for_web(models / "edge_sam_3x_decoder_web.onnx")
    for key, e in ENCODERS.items():
        edgesam = e["variant"] == "edgesam-3x"
        src = e.get("file_path") or (
            bench_source("edgesam-3x", models)
            if edgesam
            else encoder_path(e["variant"])
        )
        if not src.exists():
            raise SystemExit(
                f"{src} missing: build it first (uv run src/compress.py --build-all)"
            )
        dst = models / src.name
        if e.get("ep") == "webgpu" and "fp16" in e["variant"]:
            dst = models / src.name.replace(".onnx", "_webgpu.onnx")
            if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
                webgpu_ready(src, dst)
        else:
            copy(src, dst)
        manifest["encoders"][key] = {
            **{k: v for k, v in e.items() if k != "file_path"},
            "file": dst.name,
            "size_mb": mb(dst),
            # EdgeSAM: 1024 input, its own decoder, stability score
            "decoder": "edgesam" if edgesam else "l0",
            "size": 1024 if edgesam else 512,
            "score_output": "scores" if edgesam else "iou_predictions",
        }
    copy(DECODER, models / DECODER.name)
    manifest["decoders"] = {
        "l0": {"file": DECODER.name, "size_mb": mb(DECODER)},
        "edgesam": {"file": edgesam_dec.name, "size_mb": mb(edgesam_dec)},
    }

    for name in ORT_FILES:
        dst = vendor / name
        if not dst.exists():
            url = f"https://cdn.jsdelivr.net/npm/onnxruntime-web@{ORT_WEB}/dist/{name}"
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, dst)

    from samphone.coco import fetch_images, image_path, load_coco, load_split

    repro = set(load_split("repro"))
    assert set(SAMPLE_IDS) <= repro, "samples must come from the repro split"
    coco = load_coco()
    fetch_images(coco, list(SAMPLE_IDS))
    licenses = {lic["id"]: lic for lic in coco.dataset["licenses"]}
    manifest["sample_credits"] = []
    for i in SAMPLE_IDS:
        src = image_path(coco, i)
        copy(src, samples / src.name)
        manifest["samples"].append(src.name)
        # COCO photos are Flickr photos under Creative Commons licenses: credit each one
        info, lic = coco.imgs[i], licenses[coco.imgs[i]["license"]]
        manifest["sample_credits"].append(
            {
                "file": src.name,
                "flickr": info.get("flickr_url", ""),
                "license": lic["name"],
                "license_url": lic["url"],
            }
        )

    (models / "models.json").write_text(json.dumps(manifest, indent=1))
    make_bench(models, image_path(coco, SAMPLE_IDS[0]))
    for k, v in manifest["encoders"].items():
        print(f"{k:9s} {v['file']}  {v['size_mb']} MB")
    print(f"ready: {WEB} (serve it with: uv run scripts/serve_web_demo.py)")


def bench_source(name: str, models: Path) -> Path:
    if name == "edgesam-3x":
        from samphone.download import fetch_onnx

        return fetch_onnx("edgesam-3x")[0]
    if name == "w8-fp16-bc-webgpu":
        return models / "l0_encoder.w8_fp16_bc_webgpu.onnx"  # made by main() above
    if name == "fp32-static":
        return ROOT / "models" / "l0_encoder.fp32_static.onnx"
    if name == "fp32-static-nhwc-resize":  # layout-matched FP32 baseline
        dst = ROOT / "models" / "l0_encoder.fp32_static_nhwc_resize.onnx"
        if not dst.exists():
            from check_resize_layout import make_nhwc_resize

            n = make_nhwc_resize(ROOT / "models" / "l0_encoder.fp32_static.onnx", dst)
            print(f"{dst.name}: {n} Resizes wrapped channels-last")
        return dst
    return encoder_path(name)


def edgesam_decoder_for_web(dst: Path) -> Path:
    """EdgeSAM-3x's decoder with its 2 INT16 Casts routed through INT32 instead.

    onnxruntime-web's WebGPU build has no Cast kernel for INT16, and the decoder turns a
    boolean mask into INT16 and then INT64 (twice). BOOL -> INT32 -> INT64 gives the same
    values, so the outputs don't change (checked below). Used by src/eval_on_device.py.
    """
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto

    from samphone.download import fetch_onnx

    src = fetch_onnx("edgesam-3x")[1]
    m = onnx.load(str(src))
    n = 0
    for node in m.graph.node:
        for a in node.attribute:
            if node.op_type == "Cast" and a.name == "to" and a.i == TensorProto.INT16:
                a.i, n = TensorProto.INT32, n + 1
    assert n == 2, f"expected 2 INT16 Casts, found {n}"
    onnx.save(m, str(dst))
    rng = np.random.default_rng(0)
    for k in (2, 3):  # a box (2 corners + padding-free) and a click with padding
        feed = {
            "image_embeddings": rng.standard_normal((1, 256, 64, 64)).astype(
                np.float32
            ),
            "point_coords": rng.uniform(0, 1024, (1, k, 2)).astype(np.float32),
            "point_labels": np.array([[1, 2, 3][:k]], np.float32),
        }
        a, b = (
            ort.InferenceSession(str(f), providers=["CPUExecutionProvider"]).run(
                None, feed
            )
            for f in (src, dst)
        )
        assert all(np.array_equal(x, y) for x, y in zip(a, b)), "web decoder differs"
    return dst


def make_bench(models: Path, photo: Path) -> None:
    """models/bench.json, the files bench.html loads, one preprocessed photo per input size and
    each file's output on it from native ORT on this computer (bench.html's "Agrees").
    """
    import numpy as np
    import onnxruntime as ort

    from samphone.preprocess import load_rgb, preprocess_image

    out = models / "bench"
    out.mkdir(exist_ok=True)
    img = load_rgb(photo)
    inputs = {s: preprocess_image(img, s) for s in (512, 1024)}
    for s, x in inputs.items():
        (out / f"input_{s}.bin").write_bytes(x.tobytes())
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    listing, refs = [], {}
    for key, label, name, size, ep, family, reference, default, *rest in BENCH:
        opt = rest[0] if rest else "all"
        src = bench_source(name, models)
        if not src.exists():
            raise SystemExit(f"{src} missing: build it first")
        dst = models / src.name
        if dst != src:
            copy(src, dst)
        ref = f"ref_{src.stem}.bin"
        if ref not in refs:
            sess = ort.InferenceSession(
                str(dst), opts, providers=["CPUExecutionProvider"]
            )
            emb = sess.run(None, {sess.get_inputs()[0].name: inputs[size]})[0]
            (out / ref).write_bytes(emb.astype(np.float32).tobytes())
            refs[ref] = True
        listing.append(
            {
                "key": key,
                "label": label,
                # a non-default level is part of the label, so its results row is distinct
                "variant": name if opt == "all" else f"{name}-opt{opt}",
                "opt": opt,
                "file": dst.name,
                "size": size,
                "size_mb": mb(dst),
                "ep": ep,
                "family": family,
                "reference": reference,
                "default": default,
                "ref": ref,
            }
        )
    (models / "bench.json").write_text(
        json.dumps({"photo": photo.name, "models": listing}, indent=1)
    )
    print(f"bench: {len(listing)} entries in {models / 'bench.json'}")


if __name__ == "__main__":
    main()
