#!/usr/bin/env python3
"""Serve the static LiteRT browser demo (frontend/litert-web/).

Adds COOP/COEP headers (so SharedArrayBuffer works for WASM threads) and
correct MIME types for .tflite / .whl files.

Usage:
    uv run serve_litert_web.py [--port 8765]
Then open http://localhost:8765/ in a Chromium-based browser.
"""

import argparse
import http.server
import mimetypes
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "frontend" / "litert-web"


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def end_headers(self):
        # credentialless (instead of require-corp) keeps cross-origin
        # isolated contexts (SharedArrayBuffer/WASM threads) working while
        # still allowing CDN modules without CORP headers (esm.sh).
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "credentialless")
        self.send_header("Cross-Origin-Resource-Policy", "cross-origin")
        path = self.path.split("?", 1)[0]
        if path.endswith((".html", ".js", ".css")):
            # Revalidate the small app assets so a frontend update is picked
            # up without a hard refresh. Large model files are cached by the
            # app itself in OPFS.
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def guess_type(self, path):
        path = str(path)
        if path.endswith(".tflite") or path.endswith(".whl"):
            return "application/octet-stream"
        if path.endswith(".ttf"):
            return "font/ttf"
        return super().guess_type(path)


def _lan_ip() -> str:
    """Best-effort local network IP (no packets are sent)."""
    import socket

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Bind address (default 0.0.0.0 = exposed to the local network)",
    )
    args = parser.parse_args()
    mimetypes.add_type("application/wasm", ".wasm")
    server = http.server.ThreadingHTTPServer((args.host, args.port), Handler)
    lan = _lan_ip()
    print(f"Serving {ROOT}")
    print(f"  local:  http://127.0.0.1:{args.port}/")
    if args.host == "0.0.0.0":
        print(f"  LAN:    http://{lan}:{args.port}/")
        print(
            "  note: microphone capture needs a secure context — over plain HTTP\n"
            "        on a LAN address the browser blocks it (use https or localhost)."
        )
    print("Ctrl+C to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
