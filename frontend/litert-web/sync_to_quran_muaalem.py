#!/usr/bin/env python3
"""Publish the static LiteRT demo into the quran-muaalem Pages folder.

The quran-muaalem repository deploys only this folder to GitHub Pages:
https://obadx.github.io/quran-muaalem/

Usage:
    uv run frontend/litert-web/sync_to_quran_muaalem.py
    uv run frontend/litert-web/sync_to_quran_muaalem.py --dest ../quran-muaalem/web
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_DEST = HERE.parents[2] / "quran-muaalem" / "web"

FILES = (
    "index.html",
    "app.css",
    "app.js",
    "audio.js",
    "coi-serviceworker.js",
    "i18n.js",
    "inference.js",
    "pcm-worklet.js",
    "quran.js",
)
DIRECTORIES = ("data", "fonts", "vendor/litert")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    args = parser.parse_args()
    dest = args.dest.resolve()

    for name in FILES:
        source = HERE / name
        if not source.exists():
            raise SystemExit(f"missing app file: {source}")
    for name in DIRECTORIES:
        source = HERE / name
        if not source.exists():
            raise SystemExit(f"missing app directory: {source}")

    dest.mkdir(parents=True, exist_ok=True)

    # Replace only the runtime files. Keep quran-muaalem's web/README.md and
    # web/tools/ (including the quran-transcript updater) untouched.
    for name in FILES:
        target = dest / name
        if target.exists():
            target.unlink()
        shutil.copy2(HERE / name, target)
    for name in DIRECTORIES:
        target = dest / name
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(
            HERE / name,
            target,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

    # GitHub Pages' Jekyll step is bypassed by the Actions artifact upload,
    # but this also makes the folder safe to serve directly from a branch.
    (dest / ".nojekyll").write_text("", encoding="utf-8")

    print(f"Synced LiteRT demo to {dest}")
    print("  https://obadx.github.io/quran-muaalem/")


if __name__ == "__main__":
    main()
