#!/usr/bin/env python
# AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
"""mIoU with the encoder running on a GPU in a browser (onnxruntime-web, WebGPU).

The same protocol as src/eval_miou.py (split, prompts, scoring, FP32 decoder), except that the
encoder runs in a browser: this script serves demo/web/ plus a small API, the page
demo/web/test/gpu_eval.html fetches each preprocessed image, runs the encoder on WebGPU and
posts the embedding back. Then the FP32 decoder and the mIoU run here, through the same
``evaluate()``. So the only thing that changes against eval_miou.py is where (and in what
precision) the encoder runs.

Embeddings are cached in .cache/webgpu_emb/<variant>/<split>/, so an interrupted run resumes;
once the row is logged they are deleted (about 4 GB per run) unless --keep-cache.

    uv run src/eval_webgpu.py --model evit-sam-l0 --variant headline-webgpu \
        --encoder models/l0_encoder.headline_webgpu.onnx --decoder models/l0_decoder.fp32_4mask.onnx
    uv run src/eval_webgpu.py --model edgesam-3x --variant fp32
    # then open the printed URL in a browser with WebGPU (e.g. Chrome), on this computer

Browser timings it logs are informal (no fixed warm-up, one browser), like the demo's.
"""

import argparse
import functools
import json
import os
import re
import shutil
import statistics
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from samphone import coco as C  # noqa: E402
from samphone.accuracy import evaluate  # noqa: E402
from samphone.config import CACHE_DIR, RESULTS_DIR, get_spec  # noqa: E402
from samphone.preprocess import load_rgb, preprocess_image  # noqa: E402
from samphone.profile import PhoneProfile  # noqa: E402
from samphone.results import append_row, new_records_path  # noqa: E402
from samphone.sam_onnx import ImageState, OnnxSam  # noqa: E402
from serve_web_demo import WEB, Handler  # noqa: E402


class CachedEncoderSam(OnnxSam):
    """OnnxSam whose set_image returns embeddings computed elsewhere (the browser).

    evaluate() calls set_image once per image, in the order of ``ids``, so the ids are
    consumed in that order; the image size is checked against the cached one.
    """

    def __init__(self, *args, emb_dir: Path, ids: list[int], **kw):
        super().__init__(*args, **kw)
        self.emb_dir, self.queue = emb_dir, list(ids)

    def set_image(self, image_rgb):
        img_id = self.queue.pop(0)
        z = np.load(self.emb_dir / f"{img_id}.npz")
        assert tuple(z["hw"]) == image_rgb.shape[:2], f"size mismatch for {img_id}"
        self._state = ImageState(
            embeddings=z["emb"], original_size=tuple(image_rgb.shape[:2])
        )
        return self._state


def collect(args, spec, coco, ids, emb_dir: Path, encoder: Path) -> dict:
    """Serve the encoder and the images until the browser has posted every embedding."""
    todo = [i for i in ids if not (emb_dir / f"{i}.npz").exists()]
    info = {"ms": []}
    if not todo:
        print("all embeddings cached")
        return info
    C.fetch_images(coco, todo)
    done = threading.Event()
    emb_shape = None

    class Api(Handler):
        def log_message(self, *a):
            pass

        def _send(self, body: bytes, ctype: str):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/api/job":
                job = {"encoder": f"/enc/{encoder.name}", "size": spec.encoder_size}
                job["todo"] = todo
                return self._send(json.dumps(job).encode(), "application/json")
            if self.path == f"/enc/{encoder.name}":
                return self._send(encoder.read_bytes(), "application/octet-stream")
            m = re.fullmatch(r"/api/input/(\d+)", self.path)
            if m:
                img = load_rgb(C.image_path(coco, int(m[1])))
                x = preprocess_image(img, spec.encoder_size)
                return self._send(x.tobytes(), "application/octet-stream")
            return super().do_GET()

        def do_POST(self):
            nonlocal emb_shape
            body = self.rfile.read(int(self.headers["Content-Length"]))
            m = re.fullmatch(r"/api/emb/(\d+)\?ms=([\d.]+)", self.path)
            if m:
                img_id = int(m[1])
                emb = np.frombuffer(body, np.float32).reshape(1, 256, 64, 64)
                hw = load_rgb(C.image_path(coco, img_id)).shape[:2]
                np.savez(emb_dir / f"{img_id}.npz", emb=emb, hw=np.array(hw))
                info["ms"].append(float(m[2]))
                emb_shape = emb.shape
            elif self.path == "/api/done":
                info.update(json.loads(body or b"{}"))
                done.set()
            self._send(b"ok", "text/plain")

    server = ThreadingHTTPServer(
        ("127.0.0.1", args.port), functools.partial(Api, directory=str(WEB))
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    ep = f"?ep={args.ep}" if args.ep != "webgpu" else ""
    print(
        f"{len(todo)} images to encode. Open in a browser on this computer:\n"
        f"  http://localhost:{args.port}/test/gpu_eval.html{ep}",
        flush=True,
    )
    t = time.time()
    while not done.wait(30):
        n = len(info["ms"])
        print(f"  {n} / {len(todo)} after {time.time() - t:.0f} s", flush=True)
    server.shutdown()
    if "error" in info:
        raise SystemExit(f"browser error: {info['error']}")
    missing = [i for i in todo if not (emb_dir / f"{i}.npz").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} embeddings missing; run again to resume")
    return info


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", required=True)
    ap.add_argument(
        "--variant",
        required=True,
        help="label; '-webgpu' (or '-wasm') is added unless the label already has it",
    )
    ap.add_argument("--encoder", help="default: the model's official encoder")
    ap.add_argument("--decoder", help="default: the model's official decoder")
    ap.add_argument("--split", default="eval")
    ap.add_argument("--max-images", type=int)
    ap.add_argument("--ep", default="webgpu", choices=["webgpu", "wasm"])
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--no-log", action="store_true", help="smoke test: don't log a row")
    ap.add_argument(
        "--keep-cache",
        action="store_true",
        help="keep the ~4 GB of embeddings after logging (default: delete them)",
    )
    args = ap.parse_args()

    spec = get_spec(args.model)
    from samphone.download import fetch_onnx

    off_enc, off_dec = fetch_onnx(spec)
    encoder = Path(args.encoder) if args.encoder else off_enc
    decoder = Path(args.decoder) if args.decoder else off_dec
    # The backend goes in the label once: w8-fp16-bc -> w8-fp16-bc-webgpu, while
    # headline-webgpu and headline-webgpu-noact already name it.
    variant = (
        args.variant if f"-{args.ep}" in args.variant else f"{args.variant}-{args.ep}"
    )

    coco = C.load_coco()
    ids = C.load_split(args.split)
    ids = ids[: args.max_images] if args.max_images else ids
    emb_dir = CACHE_DIR / "webgpu_emb" / f"{args.model}_{variant}" / args.split
    emb_dir.mkdir(parents=True, exist_ok=True)
    stamp = emb_dir / "encoder.json"
    meta = {"encoder": str(encoder), "bytes": encoder.stat().st_size}
    if stamp.exists() and json.loads(stamp.read_text()) != meta:
        raise SystemExit(f"{emb_dir} holds embeddings of another file: delete it first")
    stamp.write_text(json.dumps(meta))

    info = collect(args, spec, coco, ids, emb_dir, encoder)

    fast = PhoneProfile(threads=os.cpu_count(), graph_optimization="all")
    runner = CachedEncoderSam(
        spec,
        encoder_path=off_enc,  # not run; OnnxSam just needs a loadable encoder
        decoder_path=decoder,
        session_options=fast.session_options(),
        variant=variant,
        emb_dir=emb_dir,
        ids=ids,
    )
    rec_path = new_records_path(args.model, variant, args.split)
    summary = evaluate(
        runner, coco, ids, records_path=None if args.no_log else rec_path
    )
    ms = info.get("ms", [])
    if args.no_log:
        print(summary["box"]["miou"], summary["point"]["miou"], info)
        return
    append_row(
        "accuracy",
        args.model,
        variant,
        "both",
        miou_box=summary["box"]["miou"],
        miou_point=summary["point"]["miou"],
        split=args.split,
        n_images=summary["box"]["n_images"],
        size_mb=round(encoder.stat().st_size / 2**20, 2),
        details={
            "summary": summary,
            "per_instance_file": str(rec_path.relative_to(RESULTS_DIR.parent)),
            "score_rule": "model",
            "encoder_file": encoder.name,
            "decoder_file": decoder.name,
            "encoder_runtime": f"onnxruntime-web, {args.ep} (browser)",
            "browser": {k: v for k, v in info.items() if k != "ms"},
            # informal: whatever the browser was doing, no fixed warm-up
            "encode_ms_median_informal": statistics.median(ms) if ms else None,
            "n_encoded_this_run": len(ms),
        },
    )
    for prompt, s in summary.items():
        print(f"{args.model} {variant} {prompt:5s} mIoU {s['miou']:.2f}")
    if not args.keep_cache:
        # ~4 GB per run (1,000 x 256x64x64 FP32). Logged, with per-instance IoUs, so the
        # embeddings are only needed to rescore. Keeping them filled the laptop's disk and
        # crashed WSL three times on Dec 11.
        shutil.rmtree(emb_dir)
        print(f"deleted {emb_dir} (--keep-cache keeps it)")


if __name__ == "__main__":
    main()
