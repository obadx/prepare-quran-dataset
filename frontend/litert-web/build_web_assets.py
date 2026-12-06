#!/usr/bin/env python3
"""Build/vendor the wheels used by the LiteRT web demo's Pyodide runtime.

Why this exists
---------------
* ``quran-transcript``: built from the local checkout
  (``../quran-transcript``) so the browser runs the latest error-explainer.
* ``fuzzysearch``: PyPI only ships an sdist; building it normally produces a
  platform-specific C-extension wheel, which Pyodide cannot install.  Its C
  modules are optional accelerators (pure-Python fallback in ``common.py``),
  so we repackage the pure ``.py`` sources into a ``py3-none-any`` wheel.
* ``xmltodict`` / ``attrs``: pure wheels, copied from a normal pip build.

Usage:
    uv run frontend/litert-web/build_web_assets.py
"""

import argparse
import base64
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
QT_REPO = HERE.parent.parent.parent / "quran-transcript"


def _record_line(name: str, data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
    return f"{name},sha256={digest.decode()},{len(data)}"


def build_pure_wheel_from_package(pkg_name: str, out_dir: Path) -> Path:
    """Repackage an installed package's pure ``.py`` files as py3-none-any."""
    import importlib

    pkg = importlib.import_module(pkg_name)
    pkg_dir = Path(pkg.__file__).parent
    version = getattr(pkg, "__version__", None) or _dist_version(pkg_name)
    wheel_name = f"{pkg_name}-{version}-py3-none-any.whl"
    wheel_path = out_dir / wheel_name

    files: dict[str, bytes] = {}
    for path in sorted(pkg_dir.rglob("*.py")):
        rel = path.relative_to(pkg_dir.parent).as_posix()
        files[rel] = path.read_bytes()

    dist_info = f"{pkg_name}-{version}.dist-info"
    requires = []
    if pkg_name == "fuzzysearch":
        requires = ["attrs"]
    metadata = (
        f"Metadata-Version: 2.1\nName: {pkg_name}\nVersion: {version}\n"
        + "".join(f"Requires-Dist: {r}\n" for r in requires)
        + "\n"
    )
    files[f"{dist_info}/METADATA"] = metadata.encode()
    files[f"{dist_info}/WHEEL"] = (
        "Wheel-Version: 1.0\nGenerator: build_web_assets.py\n"
        "Root-Is-Purelib: true\nTag: py3-none-any\n"
    ).encode()
    record = [_record_line(name, data) for name, data in files.items()]
    record.append(f"{dist_info}/RECORD,,")
    files[f"{dist_info}/RECORD"] = ("\n".join(record) + "\n").encode()

    with zipfile.ZipFile(wheel_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    print(f"  built {wheel_name} ({wheel_path.stat().st_size / 1e3:.0f} KB)")
    return wheel_path


def _dist_version(pkg_name: str) -> str:
    from importlib.metadata import version

    return version(pkg_name)


def relax_wheel_metadata(
    wheel_path: Path,
    replacements: dict[str, str],
    drop_prefixes: tuple[str, ...] = (),
) -> None:
    """Rewrite wheel METADATA requirements for the Pyodide environment.

    Pyodide 0.28.3 ships numpy 2.2.5 / pydantic 2.10.6 while
    quran-transcript's project pins newer minimums; the C `levenshtein` dep
    is replaced by ``data/Levenshtein.py``.  The wheel is rebuilt in place
    with an updated METADATA and a freshly computed RECORD.
    """
    with zipfile.ZipFile(wheel_path) as zf:
        entries = {name: zf.read(name) for name in zf.namelist()}

    meta_name = next(n for n in entries if n.endswith(".dist-info/METADATA"))
    lines = entries[meta_name].decode().splitlines()
    new_lines = []
    for line in lines:
        if not line.startswith("Requires-Dist:"):
            new_lines.append(line)
            continue
        requirement = line.split(":", 1)[1].strip()
        if any(requirement.startswith(p) for p in drop_prefixes):
            print(f"    dropped requirement: {requirement}")
            continue
        for old, new in replacements.items():
            if requirement.startswith(old):
                requirement = new
                print(f"    relaxed requirement: {line.split(':', 1)[1].strip()} -> {requirement}")
                break
        new_lines.append(f"Requires-Dist: {requirement}")
    entries[meta_name] = ("\n".join(new_lines) + "\n").encode()

    record_name = next(n for n in entries if n.endswith(".dist-info/RECORD"))
    record = [
        _record_line(name, data)
        for name, data in entries.items()
        if name != record_name and not name.endswith(".pyc")
    ]
    record.append(f"{record_name},,")
    entries[record_name] = ("\n".join(record) + "\n").encode()

    with zipfile.ZipFile(wheel_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--skip-quran-wheel",
        action="store_true",
        help="Reuse the existing quran-transcript wheel in data/.",
    )
    args = parser.parse_args()

    DATA.mkdir(parents=True, exist_ok=True)

    if not args.skip_quran_wheel:
        if not (QT_REPO / "pyproject.toml").exists():
            raise SystemExit(f"quran-transcript checkout not found at {QT_REPO}")
        print(f"Building quran-transcript wheel from {QT_REPO} ...")
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(
                ["uv", "build", "--wheel", "-o", tmp, str(QT_REPO)],
                check=True,
            )
            wheel = next(Path(tmp).glob("quran_transcript-*.whl"))
            dst = DATA / wheel.name
            shutil.copy2(wheel, dst)
            print("  relaxing metadata pins for the Pyodide runtime:")
            relax_wheel_metadata(
                dst,
                replacements={
                    "numpy>=2.2.6": "numpy>=2.2",
                    "pydantic>=2.12.5": "pydantic>=2.9",
                },
                drop_prefixes=("levenshtein",),
            )
            print(f"  vendored {dst.name} ({dst.stat().st_size / 1e6:.1f} MB)")

    print("Building pure fuzzysearch wheel ...")
    build_pure_wheel_from_package("fuzzysearch", DATA)

    print("Vendoring xmltodict / attrs pure wheels ...")
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            ["uvx", "pip", "wheel", "xmltodict", "attrs", "--wheel-dir", tmp],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        for wheel in Path(tmp).glob("*.whl"):
            if "py3-none-any" in wheel.name:
                shutil.copy2(wheel, DATA / wheel.name)
                print(f"  vendored {wheel.name}")
            else:
                print(f"  skipped non-pure wheel {wheel.name}")

    print("Vendoring Quran fonts (me_quran + HafsSmart/Tanzil) ...")
    fonts_dir = HERE / "fonts"
    fonts_dir.mkdir(exist_ok=True)
    src_fonts = QT_REPO / "app" / "fonts"
    for font_name in ("me_quran_Regular.ttf", "HafsSmart_08.ttf"):
        src = src_fonts / font_name
        if src.exists():
            shutil.copy2(src, fonts_dir / font_name)
            print(f"  vendored fonts/{font_name}")
        else:
            print(f"  WARNING: missing {src}")

    print("Generating static Moshaf settings schema ...")
    schema_code = """
import json
from quran_transcript import MoshafAttributes

DEFAULT_MOSHAF = {
    "rewaya": "hafs",
    "madd_monfasel_len": 4,
    "madd_mottasel_len": 4,
    "madd_mottasel_waqf": 4,
    "madd_aared_len": 4,
    "tasheel_or_madd": "madd",
}
print(json.dumps(
    {"schema": MoshafAttributes.model_json_schema(), "defaults": DEFAULT_MOSHAF},
    ensure_ascii=False,
))
"""
    env = {**os.environ, "PYTHONPATH": str(QT_REPO / "src")}
    result = subprocess.run(
        [sys.executable, "-c", schema_code],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    schema_path = DATA / "moshaf_schema.json"
    schema_path.write_text(result.stdout, encoding="utf-8")
    print(f"  wrote data/moshaf_schema.json ({schema_path.stat().st_size / 1e3:.0f} KB)")

    print("\ndata/ contents:")
    for p in sorted(DATA.iterdir()):
        print(f"  {p.name}  ({p.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    sys.exit(main())
