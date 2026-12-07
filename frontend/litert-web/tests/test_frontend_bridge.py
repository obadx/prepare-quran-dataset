"""Regression checks for the browser bridge.

Run explicitly with:

    uv run pytest frontend/litert-web/tests/test_frontend_bridge.py

The repository's default pytest target is narrower, so these checks are
opt-in. The geometry test skips when the local checkpoint is unavailable.
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

import pytest

FRONTEND = Path(__file__).resolve().parents[1]
REPO_ROOT = FRONTEND.parents[1]
INFERENCE_JS = FRONTEND / "inference.js"
QURAN_JS = FRONTEND / "quran.js"
CHECKPOINT = REPO_ROOT / "results-fastconformer-base-v1/checkpoint-2180265"


def _js_constants() -> dict[str, int]:
    source = INFERENCE_JS.read_text(encoding="utf-8")
    return {
        name: int(value)
        for name, value in re.findall(r"^const ([A-Z0-9_]+) = (\d+);", source, re.M)
    }


def test_quran_transcript_version_is_vendored() -> None:
    """quran.js and data/ must agree on a Pyodide-compatible wheel."""
    source = QURAN_JS.read_text(encoding="utf-8")
    match = re.search(
        r'export const QURAN_TRANSCRIPT_VERSION = "([^"]+)";', source
    )
    assert match
    version = match.group(1)
    wheel = FRONTEND / "data" / f"quran_transcript-{version}-py3-none-any.whl"
    assert wheel.exists(), wheel
    with zipfile.ZipFile(wheel) as zf:
        metadata_name = next(
            name for name in zf.namelist() if name.endswith(".dist-info/METADATA")
        )
        metadata = zf.read(metadata_name).decode()
    assert f"Version: {version}" in metadata
    assert "Requires-Dist: levenshtein" not in metadata
    assert "Requires-Dist: pydantic>=2.9" in metadata
    assert "Requires-Dist: numpy>=2.2" in metadata


def test_streaming_geometry_constants_match_export() -> None:
    """Keep the JS streaming geometry in sync with StreamingGeometry."""
    if not CHECKPOINT.exists():
        pytest.skip(f"checkpoint not available: {CHECKPOINT}")

    from prepare_quran_dataset.modeling_fastconformer_cache_aware.litert_export import (
        StreamingGeometry,
    )
    from prepare_quran_dataset.modeling_fastconformer_cache_aware.modeling_fastconformer_cache_aware_ctc import (
        FastConformerCacheAwareMultilevelCTC,
    )

    model = FastConformerCacheAwareMultilevelCTC.from_pretrained(
        str(CHECKPOINT)
    ).eval()
    model.setup_streaming_params()
    geo = StreamingGeometry.from_model(model)
    constants = _js_constants()

    expected = {
        "SAMPLE_RATE": int(model.config.processor_kwargs["sample_rate"]),
        "HOP": geo.hop,
        "FRONT_PAD": geo.processor_front_pad,
        "PROCESSOR_CHUNK": geo.processor_chunk,
        "PROCESSOR_OVERLAP": geo.processor_overlap,
        "PROCESSOR_SAMPLES": geo.processor_samples,
        "PROCESSOR_FRAMES": geo.processor_frames,
        "DROP_START": geo.processor_drop_start,
        "DROP_END": geo.processor_drop_end,
        "FIRST_FRAMES": geo.first_frames,
        "CHUNK_FRAMES": geo.chunk_frames,
        "OVERLAP_FRAMES": geo.overlap_frames,
        "MODEL_FRAMES": geo.model_frames,
        "WARMUP_FRAMES": geo.warmup_frames,
        "ENCODER_FRAMES": geo.encoder_frames,
    }
    assert {name: constants[name] for name in expected} == expected

    # The overlap and advance invariants are the ones the streaming loop uses.
    assert geo.processor_chunk - geo.processor_overlap == 8320
    assert geo.processor_samples == geo.processor_chunk + geo.processor_front_pad
    assert geo.model_frames == geo.chunk_frames + geo.overlap_frames
    assert geo.warmup_frames == geo.model_frames - geo.first_frames


def test_ui_translation_keys_exist_in_both_languages() -> None:
    """Every static/dynamic UI key must exist in both dictionaries."""
    index = (FRONTEND / "index.html").read_text(encoding="utf-8")
    app = (FRONTEND / "app.js").read_text(encoding="utf-8")
    inference = (FRONTEND / "inference.js").read_text(encoding="utf-8")
    quran = QURAN_JS.read_text(encoding="utf-8")
    i18n = (FRONTEND / "i18n.js").read_text(encoding="utf-8")

    keys = set()
    for source in (index, app):
        keys.update(re.findall(r'data-i18n(?:-aria)?="([^"]+)"', source))
        keys.update(re.findall(r'\bt\("([^"]+)"', source))
        keys.update(re.findall(r'setStatus\([^,]+,\s*"([^"]+)"', source))
        keys.update(re.findall(r'\["(error\.[^"]+)"', source))
    for source in (inference, quran):
        keys.update(re.findall(r'update\("([^"]+)"', source))

    key_counts: dict[str, int] = {}
    for key in re.findall(r'^\s{4}"([^"]+)":', i18n, re.M):
        key_counts[key] = key_counts.get(key, 0) + 1

    missing = sorted(key for key in keys if key_counts.get(key, 0) < 2)
    assert not missing, f"missing translations: {missing}"


def test_quran_bridge_uses_space_free_reference() -> None:
    """The frontend must pass space-free reference phonemes to explain_error."""
    source = QURAN_JS.read_text(encoding="utf-8")
    assert re.search(
        r"quran_phonetizer\(\s*text,\s*moshaf,\s*remove_spaces=True\s*\)",
        source,
    ), "quran.js must call quran_phonetizer(..., remove_spaces=True)"

    # This is the oracle example from quran-transcript 0.7.1. With spaces in
    # the reference it collapses to one wrong error at "ثِير"; without spaces
    # it produces these two errors.
    from quran_transcript import MoshafAttributes, explain_error, quran_phonetizer

    uthmani = (
        "وَقَالَا ٱلْحَمْدُ لِلَّهِ ٱلَّذِى فَضَّلَنَا عَلَىٰ كَثِيرٍۢ "
        "مِّنْ عِبَادِهِ ٱلْمُؤْمِنِينَ"
    )
    predicted = (
        "وَقَاالَلحَمدُلِللَااهِللَذِۦۦفَضضَلَنَااعَلَااكَثِۦۦرِمممِن"
        "عِبَاادِهِلمُءمِنِۦۦن"
    )
    moshaf = MoshafAttributes(
        rewaya="hafs",
        madd_monfasel_len=4,
        madd_mottasel_len=4,
        madd_mottasel_waqf=4,
        madd_aared_len=4,
        tasheel_or_madd="madd",
    )
    ref = quran_phonetizer(uthmani, moshaf, remove_spaces=True)
    errors = explain_error(
        uthmani_text=uthmani,
        ref_ph_text=ref.phonemes,
        predicted_ph_text=predicted,
        mappings=ref.mappings,
    )
    summary = [
        (
            tuple(error.uthmani_pos),
            uthmani[error.uthmani_pos[0] : error.uthmani_pos[1]],
            [rule.name.ar for rule in error.ref_tajweed_rules],
        )
        for error in errors
    ]
    assert summary == [
        ((62, 65), "مِّ", ["إدغام بغنة"]),
        ((89, 90), "ي", ["المد العارض للسكون"]),
    ]
