#!/usr/bin/env python
# AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
"""mIoU with the WHOLE model running on a phone, in its browser.

The phone opens demo/web/test/phone_eval.html and runs the encoder (on its GPU with WebGPU, or
its CPU with WebAssembly), the FP32 decoder and the mask post-processing, with the demo's
JavaScript (sam.js). This script is only the proctor: it hands out each photo, already resized
as preprocess.py does, with its prompts (GT box and center point), and scores the masks
the phone sends back against COCO. Same split, prompts and mask rule as eval_miou.py.

WebGPU only runs on https:// or localhost pages, so a phone needs --tunnel: a Cloudflare quick
tunnel (no account; the photos and masks pass through Cloudflare) that prints an https URL.

One model:

    uv run src/eval_on_device.py --model evit-sam-l0 --variant w8-fp16-bc-webgpu \
        --encoder demo/web/models/l0_encoder.w8_fp16_bc_webgpu.onnx \
        --decoder models/l0_decoder.fp32_4mask.onnx --ep webgpu \
        --device "iPhone 16 Pro Max (iOS 26, Safari)" --tunnel

A queue (one link for the whole night; the page reloads itself for the next model):

    uv run src/eval_on_device.py --queue jobs.json --device "..." --tunnel

jobs.json is a list of {"model", "variant", "encoder"?, "decoder"?, "ep", "split"?, "max_images"?, "log"?}. Results per image are
cached in .cache/ondevice/, so a run that stops can resume. Encode and decode times are informal.
"""

import argparse
import functools
import gzip
import json
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from samphone import coco as C  # noqa: E402
from samphone.accuracy import PROMPTS  # noqa: E402
from samphone.config import CACHE_DIR, RESULTS_DIR, get_spec  # noqa: E402
from samphone.metrics import mask_iou, summarize  # noqa: E402
from samphone.preprocess import load_rgb, longest_side_shape  # noqa: E402
from samphone.prompts import bbox_xywh_to_xyxy, center_point_from_mask  # noqa: E402
from samphone.results import append_row, new_records_path  # noqa: E402
from serve_web_demo import WEB, Handler  # noqa: E402

assert PROMPTS == ("box", "point"), "phone_eval.html sends box then point"


def start_tunnel(port: int, tries: int = 6) -> tuple[subprocess.Popen, str]:
    """Cloudflare quick tunnel to localhost:port; returns (process, https URL).

    Quick tunnels are rate limited (HTTP 429 after a few in a row), so retry with a pause.
    """
    exe = shutil.which("cloudflared") or str(Path.home() / ".local/bin/cloudflared")
    if not Path(exe).exists():
        raise SystemExit(
            "cloudflared not found: download it from "
            "https://github.com/cloudflare/cloudflared/releases to ~/.local/bin/cloudflared"
        )
    for attempt in range(1, tries + 1):
        p = subprocess.Popen(
            [exe, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        last = ""
        for line in p.stderr:
            last = line.strip()
            m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
            if m and "api.trycloudflare" not in m[0]:
                # keep draining stderr so the tunnel never blocks on a full pipe
                threading.Thread(
                    target=lambda: [None for _ in p.stderr], daemon=True
                ).start()
                return p, m[0]
        wait = 30 * attempt
        print(
            f"tunnel attempt {attempt} failed ({last[-80:]}); retrying in {wait} s",
            flush=True,
        )
        time.sleep(wait)
    raise SystemExit("could not start a Cloudflare quick tunnel")


class Job:
    """One model on one backend: its files, its cache folder and what's left to do."""

    def __init__(self, spec: dict, device: str, split: str, ids: list[int]):
        from samphone.download import fetch_onnx

        self.model, self.ep = spec["model"], spec.get("ep", "webgpu")
        self.spec = get_spec(self.model)
        off_enc, off_dec = fetch_onnx(self.spec)
        self.encoder = Path(spec.get("encoder") or off_enc)
        if self.model == "edgesam-3x" and not spec.get("decoder"):
            # the WebGPU build has no INT16 Cast; same outputs (scripts/prepare_web_demo.py)
            off_dec = ROOT / "demo/web/models/edge_sam_3x_decoder_web.onnx"
            if not off_dec.exists():
                raise SystemExit(f"{off_dec} missing: run scripts/prepare_web_demo.py")
        self.decoder = Path(spec.get("decoder") or off_dec)
        v = spec["variant"]
        self.label = v if f"-{self.ep}" in v else f"{v}-{self.ep}"
        self.variant = f"{self.label}-ondevice"
        self.device, self.split, self.ids = device, split, ids
        self.log = spec.get("log", True)  # false: a check, kept out of results.csv
        self.dir = CACHE_DIR / "ondevice" / f"{self.model}_{self.variant}" / split
        self.dir.mkdir(parents=True, exist_ok=True)
        stamp = self.dir / "files.json"
        meta = {
            "encoder": str(self.encoder),
            "encoder_bytes": self.encoder.stat().st_size,
            "decoder": str(self.decoder),
            "device": device,
        }
        if stamp.exists() and json.loads(stamp.read_text()) != meta:
            raise SystemExit(
                f"{self.dir} holds another run (files or device): delete it"
            )
        stamp.write_text(json.dumps(meta))
        self.todo = [i for i in ids if not (self.dir / f"{i}.json").exists()]
        self.info: dict = {"encode_ms": [], "decode_ms": []}

    def job_json(self) -> dict:
        return {
            "label": self.label,
            "encoder": f"/enc/{self.encoder.name}",
            "decoder": f"/dec/{self.decoder.name}",
            "size": self.spec.encoder_size,
            "score_output": self.spec.score_output,
            "ep": self.ep,
            "todo": [i for i in self.ids if not (self.dir / f"{i}.json").exists()],
        }

    def finish(self, log: bool) -> None:
        records = {p: [] for p in PROMPTS}
        for i in self.ids:
            for r in json.loads((self.dir / f"{i}.json").read_text()):
                records[r["prompt"]].append(r)
        summary = {p: summarize(records[p]) for p in PROMPTS}
        for p, s in summary.items():
            print(
                f"{self.model} {self.variant} {p:5s} mIoU {s['miou']:.2f}", flush=True
            )
        stamp = self.dir / "logged.json"  # a restarted server must not log it again
        if not log or stamp.exists():
            return
        rec_path = new_records_path(self.model, self.variant, self.split)
        rec_path.parent.mkdir(parents=True, exist_ok=True)
        with open(rec_path, "w") as f:
            for p in PROMPTS:
                for r in records[p]:
                    f.write(json.dumps(r) + "\n")
        enc, dec = self.info["encode_ms"], self.info["decode_ms"]
        append_row(
            "accuracy",
            self.model,
            self.variant,
            "both",
            machine=self.device,
            miou_box=summary["box"]["miou"],
            miou_point=summary["point"]["miou"],
            split=self.split,
            n_images=summary["box"]["n_images"],
            size_mb=round(self.encoder.stat().st_size / 2**20, 1),
            details={
                "summary": summary,
                "per_instance_file": str(rec_path.relative_to(RESULTS_DIR.parent)),
                "score_rule": "model",
                "encoder_file": self.encoder.name,
                "decoder_file": self.decoder.name,
                "runtime": "whole model in the browser (demo/web/test/phone_eval.html): "
                f"encoder on {self.ep}, decoder on wasm",
                "browser": {
                    k: v for k, v in self.info.items() if not k.endswith("_ms")
                },
                # informal; this run's images only (a resumed run times only its own part)
                "encode_ms_median_informal": statistics.median(enc) if enc else None,
                "decode_ms_per_image_median_informal": (
                    statistics.median(dec) if dec else None
                ),
                "n_images_this_run": len(enc),
            },
        )
        stamp.write_text(json.dumps({"per_instance_file": rec_path.name}))


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model")
    ap.add_argument("--variant", help="label; backend + '-ondevice' are added")
    ap.add_argument("--encoder", help="default: the model's official encoder")
    ap.add_argument("--decoder", help="default: the model's official decoder")
    ap.add_argument("--ep", default="webgpu", choices=["webgpu", "wasm"])
    ap.add_argument("--queue", type=Path, help="JSON list of jobs instead of one model")
    ap.add_argument("--device", required=True, help="phone/laptop, OS and browser")
    ap.add_argument("--split", default="eval")
    ap.add_argument("--max-images", type=int)
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument(
        "--tunnel", action="store_true", help="Cloudflare https URL for a phone"
    )
    ap.add_argument(
        "--tunnel-url",
        help="reuse a tunnel that is still running (keeps the phone's link)",
    )
    ap.add_argument("--no-log", action="store_true", help="smoke test: don't log rows")
    args = ap.parse_args()
    if args.queue:
        specs = json.loads(args.queue.read_text())
    elif args.model and args.variant:
        specs = [vars(args) | {"model": args.model}]
    else:
        ap.error("give --model and --variant, or --queue")

    coco = C.load_coco()
    jobs = []
    for s in specs:  # a job may set its own "split", "max_images" and "log": false
        split = s.get("split") or args.split
        ids = C.load_split(split)
        n = s.get("max_images") or args.max_images
        jobs.append(Job(s, args.device, split, ids[:n] if n else ids))
    for j in jobs:
        print(
            f"queued {j.variant} ({j.split}): {len(j.todo)} of {len(j.ids)} images to do",
            flush=True,
        )
        C.fetch_images(coco, j.ids)
    Proctor(args, coco, jobs).run()


class Proctor:
    """Serves the page, the current job's files, photos and prompts; scores the masks."""

    def __init__(self, args, coco, jobs: list[Job]):
        self.args, self.coco, self.jobs = args, coco, jobs
        self.k = 0  # current job
        self.gts: dict[int, list] = (
            {}
        )  # image id -> [(ann, gt mask)] until its result arrives
        self.lock = threading.Lock()
        self.all_done = threading.Event()
        self.only_host = None  # set to the tunnel host with --tunnel
        self._skip_finished()

    def _skip_finished(self) -> None:
        while self.k < len(self.jobs) and not self.jobs[self.k].job_json()["todo"]:
            j = self.jobs[self.k]
            j.finish(not self.args.no_log and j.log)
            self.k += 1
        if self.k >= len(self.jobs):
            self.all_done.set()

    @property
    def job(self) -> Job | None:
        return self.jobs[self.k] if self.k < len(self.jobs) else None

    def image_and_anns(self, img_id: int):
        job = self.job
        img = load_rgb(C.image_path(self.coco, img_id))
        h, w = img.shape[:2]
        nh, nw = longest_side_shape(h, w, job.spec.encoder_size)
        if (nh, nw) != (h, w):  # exactly as preprocess.preprocess_image
            img = np.asarray(Image.fromarray(img).resize((nw, nh), Image.BILINEAR))
        anns = [
            (a, self.coco.annToMask(a).astype(bool))
            for a in C.instances(self.coco, img_id)
        ]
        return img, (h, w, nh, nw), anns

    def result(self, img_id: int, query: str, body: bytes) -> None:
        job = self.job
        q = dict(kv.split("=") for kv in query.split("&"))
        data = gzip.decompress(body) if q.get("enc") == "gzip" else body
        with self.lock:
            anns = self.gts.pop(img_id)
        h, w = anns[0][1].shape if anns else (0, 0)
        n = (h * w + 7) // 8
        bits = np.frombuffer(data, np.uint8)
        assert bits.size == n * 2 * len(anns), f"{img_id}: {bits.size} bytes"
        recs, j = [], 0
        for a, gt in anns:
            for p in PROMPTS:
                pred = np.unpackbits(bits[n * j : n * (j + 1)])[: h * w]
                j += 1
                recs.append(
                    {
                        "image_id": img_id,
                        "ann_id": a["id"],
                        "area": float(a["area"]),
                        "prompt": p,
                        "iou": mask_iou(pred.reshape(h, w).astype(bool), gt),
                    }
                )
        (job.dir / f"{img_id}.json").write_text(json.dumps(recs))
        job.info["encode_ms"].append(float(q["encode_ms"]))
        job.info["decode_ms"].append(float(q["decode_ms"]))

    def done(self, body: bytes) -> None:
        job = self.job
        msg = json.loads(body or b"{}")
        if job is None:  # a stale tab after the queue finished
            return
        if "error" in msg:
            print(
                f"{job.variant}: browser error: {msg['error']} (reload the page to resume)"
            )
            return
        job.info.update(msg)
        left = job.job_json()["todo"]
        if left:
            print(
                f"{job.variant}: {len(left)} images missing; the page will resume them"
            )
            return
        job.finish(not self.args.no_log and job.log)
        self.k += 1
        self._skip_finished()

    def handler(self):
        proctor = self

        class Api(Handler):
            def log_message(self, *a):
                pass

            def _send(self, body: bytes, ctype: str):
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _foreign(self) -> bool:
                """With --tunnel, only the tunnel's host may take part (not a stray tab)."""
                host = proctor.only_host
                if host and self.headers.get("Host") != host:
                    self.send_error(403, "this run only takes the tunnel link")
                    return True
                return False

            def do_GET(self):
                job = proctor.job
                if (
                    self.path.startswith(("/api/", "/enc/", "/dec/"))
                    and self._foreign()
                ):
                    return
                if self.path == "/api/job":
                    body = job.job_json() if job else {"all_done": True}
                    return self._send(json.dumps(body).encode(), "application/json")
                if job and self.path == f"/enc/{job.encoder.name}":
                    return self._send(
                        job.encoder.read_bytes(), "application/octet-stream"
                    )
                if job and self.path == f"/dec/{job.decoder.name}":
                    return self._send(
                        job.decoder.read_bytes(), "application/octet-stream"
                    )
                m = re.fullmatch(r"/api/(meta|image)/(\d+)", self.path)
                if m and job:
                    img_id = int(m[2])
                    img, (h, w, nh, nw), anns = proctor.image_and_anns(img_id)
                    if m[1] == "image":
                        return self._send(img.tobytes(), "application/octet-stream")
                    with proctor.lock:
                        proctor.gts[img_id] = anns
                    meta = {"h": h, "w": w, "nh": nh, "nw": nw, "anns": []}
                    for a, gt in anns:
                        meta["anns"].append(
                            {
                                "ann_id": a["id"],
                                "box": [float(v) for v in bbox_xywh_to_xyxy(a["bbox"])],
                                "point": [float(v) for v in center_point_from_mask(gt)],
                            }
                        )
                    return self._send(json.dumps(meta).encode(), "application/json")
                return super().do_GET()

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                if self._foreign():
                    return
                m = re.fullmatch(r"/api/result/(\d+)\?(.*)", self.path)
                if m:
                    proctor.result(int(m[1]), m[2], body)
                elif self.path == "/api/done":
                    proctor.done(body)
                elif self.path == "/api/bench":  # demo/web/bench.html?report=1
                    out = (
                        RESULTS_DIR
                        / "device_bench"
                        / time.strftime("raw_%Y%m%d_%H%M%S.json")
                    )
                    out.parent.mkdir(exist_ok=True)
                    out.write_bytes(body)
                    print(
                        f"  bench results saved: {out} (log: scripts/log_device_bench.py)",
                        flush=True,
                    )
                elif self.path == "/api/log":
                    print(
                        f"  [{time.strftime('%H:%M:%S')}] phone: {body.decode()[:2000]}",
                        flush=True,
                    )
                self._send(b"ok", "text/plain")

        return Api

    def run(self) -> None:
        if self.all_done.is_set():
            return
        a = self.args
        server = ThreadingHTTPServer(
            ("127.0.0.1", a.port), functools.partial(self.handler(), directory=str(WEB))
        )
        threading.Thread(target=server.serve_forever, daemon=True).start()
        page = "/test/phone_eval.html"
        tunnel = None
        if a.tunnel_url:
            url = a.tunnel_url.rstrip("/")
            self.only_host = url.split("://", 1)[1]
            print(f"Open on the phone (same link):\n  {url}{page}", flush=True)
        elif a.tunnel:
            tunnel, url = start_tunnel(a.port)
            self.only_host = url.split("://", 1)[1].rstrip("/")
            print(
                f"Open on the phone (one link for the whole queue):\n  {url}{page}",
                flush=True,
            )
        else:
            print(
                f"Open on this computer:\n  http://localhost:{a.port}{page}", flush=True
            )
        t = time.time()
        while not self.all_done.wait(60):
            j = self.job
            n = len(j.info["encode_ms"]) if j else 0
            print(
                f"  {j.variant if j else ''}: {n} / {len(j.todo) if j else 0} "
                f"this run, {time.time() - t:.0f} s",
                flush=True,
            )
        time.sleep(5)  # let the page read "all_done"
        server.shutdown()
        if tunnel:
            tunnel.terminate()


if __name__ == "__main__":
    main()
