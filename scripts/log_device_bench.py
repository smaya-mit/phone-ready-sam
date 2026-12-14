#!/usr/bin/env python
# AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
"""Log one demo/web/bench.html run (the JSON from "Copy results") to results.csv.

Keeps the JSON in results/device_bench/<session>.json and appends one latency row per model,
all with this run's session_id, so speedups are only ever read within one device visit.
``speedup`` is against FP32 L0 when it ran; the ratio to EdgeSAM-3x is in details.

    uv run scripts/log_device_bench.py bench.json --device "iPhone 16 Pro Max (iOS 26.1, Safari)"
"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from samphone.config import RESULTS_DIR  # noqa: E402
from samphone.results import SESSION_ID, append_row  # noqa: E402

MODEL = {"edgesam": "edgesam-3x", "l0": "evit-sam-l0", "l0-fp32": "evit-sam-l0"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "json", type=Path, help="the copied results (a file, or - for stdin)"
    )
    ap.add_argument("--device", required=True, help="phone/laptop, OS and browser")
    args = ap.parse_args()
    text = sys.stdin.read() if str(args.json) == "-" else args.json.read_text()
    run = json.loads(text)
    meta, results = run["meta"], [r for r in run["results"] if r.get("median_ms")]
    ep = meta["ep"]
    keep = RESULTS_DIR / "device_bench" / f"{SESSION_ID}.json"
    keep.parent.mkdir(parents=True, exist_ok=True)
    keep.write_text(json.dumps({**run, "device": args.device}, indent=1))

    def ref(family):
        return next((r for r in results if r["family"] == family), None)

    fp32, edge = ref("l0-fp32"), ref("edgesam")
    for r in results:
        append_row(
            "latency",
            MODEL[r["family"]],
            # same label rule as src/eval_on_device.py: backend once, then -ondevice
            (r["variant"] if f"-{ep}" in r["variant"] else f"{r['variant']}-{ep}")
            + "-ondevice",
            "encoder",
            machine=args.device,
            # cpu and ort_version stay the laptop's (the machine that writes the row), as on the
            # on-device accuracy rows; the phone's GPU and onnxruntime-web version are in details
            profile=SimpleNamespace(
                threads=4 if ep == "wasm" and meta.get("crossOriginIsolated") else "",
                graph_optimization="all",
                name=f"browser-{ep}-r{meta['rounds']}x{meta['runs']}",
            ),
            median_ms=r["median_ms"],
            p10_ms=r["p10_ms"],
            p90_ms=r["p90_ms"],
            speedup=fp32["median_ms"] / r["median_ms"] if fp32 else None,
            size_mb=r["size_mb"],
            details={
                "source": "demo/web/bench.html",
                "bench_file": str(keep.relative_to(RESULTS_DIR.parent)),
                "vs_edgesam_3x": edge["median_ms"] / r["median_ms"] if edge else None,
                "ready_ms_median": r["ready_ms_median"],
                "cosine_vs_laptop": r["cosine_vs_laptop"],
                "n_runs": r["n_runs"],
                "input_size": r.get("input_size"),
                "device_runtime": f"onnxruntime-web {meta.get('ort') or ''}".strip(),
                "device_adapter": meta.get("adapter"),
                "crashes": r.get("crashes"),
                "browser": meta,
            },
        )
        print(f"{r['key']:14s} {r['median_ms']:8.1f} ms")
    print(f"logged {len(results)} rows, session {SESSION_ID}, kept {keep}")


if __name__ == "__main__":
    main()
