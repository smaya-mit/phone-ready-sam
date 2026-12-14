#!/usr/bin/env python
# AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
"""Serve demo/web/ locally, with the headers that let onnxruntime-web use several threads.

Browsers only allow WebAssembly threads on "cross-origin isolated" pages, which needs the
COOP/COEP headers below. Without them the demo still works, on one thread.

    uv run scripts/serve_web_demo.py            # http://localhost:8000 on this computer
    uv run scripts/serve_web_demo.py --port 9000
"""

import argparse
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WEB = Path(__file__).resolve().parents[1] / "demo" / "web"


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".mjs": "text/javascript",
        ".js": "text/javascript",
        ".wasm": "application/wasm",
        ".onnx": "application/octet-stream",
    }

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    if not (WEB / "models" / "models.json").exists():
        raise SystemExit("run `uv run scripts/prepare_web_demo.py` first")
    server = ThreadingHTTPServer(
        (args.host, args.port), functools.partial(Handler, directory=str(WEB))
    )
    print(f"serving {WEB} at http://localhost:{args.port}  (Ctrl+C stops)")
    server.serve_forever()


if __name__ == "__main__":
    main()
