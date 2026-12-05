#!/usr/bin/env python3
"""Compare two exported bundles (by default LiteRT fp32 vs int8) on the phonemes level.

Runs both bundles on a few recordings from the held-out test moshafs (``test_moshaf_ids`` in
the train config), greedily CTC-decodes the phonemes head, and compares:

* the two bundles with each other: frame argmax agreement, max logit difference, and the
  edits that turn one decoded phoneme string into the other;
* each bundle with the reference phonemes, rebuilt from the Uthmani text exactly as
  ``train_streaming`` builds training labels, using the training PER convention.

Writes ``report.html`` (summary table, then one card per recording with an audio player and
the Reference / baseline / candidate phonemes as aligned tiles), ``results.json``, and a
console summary.  Run from the repository root (``train_streaming`` is imported from there)::

    uv run python -m prepare_quran_dataset.fastconformer_export.compare_bundles \\
        --artifacts exports/base-v1 --num-recordings 20
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import os
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..ctc_decoding import ctc_collapse

LEVEL = "phonemes"
SAMPLE_RATE = 16000


# --------------------------------------------------------------------------------------
# Comparison logic: pure functions, no model or dataset needed.
# --------------------------------------------------------------------------------------


def decode(logits: np.ndarray, id_to_token: dict[int, str]) -> str:
    """Greedy CTC decode of one ``[frames, vocab]`` logits matrix to a phoneme string."""
    ids = ctc_collapse([int(i) for i in logits.argmax(-1)])
    return "".join(id_to_token[i] for i in ids)


def per_counts(prediction: str, reference: str) -> tuple[int, int]:
    """``(distance, length)`` with ``train_streaming.compute_per_level_stats``'s convention."""
    import Levenshtein

    return min(Levenshtein.distance(prediction, reference), len(reference)), len(reference)


@dataclass
class RowMarks:
    """Per-character display marks for one row of tiles."""

    differs: list[bool]  # filled highlight: differs from the other bundle
    wrong: list[bool]  # outline: differs from the reference
    gaps: dict[int, int] = field(default_factory=dict)  # position -> tokens missing here


def _side_marks(a: str, b: str) -> tuple[list[bool], dict[int, int], list[bool], dict[int, int]]:
    """Which characters of ``a`` and ``b`` take part in an edit, and where each has a gap."""
    import Levenshtein

    a_marks, b_marks = [False] * len(a), [False] * len(b)
    a_gaps: dict[int, int] = {}
    b_gaps: dict[int, int] = {}
    for tag, i1, i2, j1, j2 in Levenshtein.opcodes(a, b):
        if tag == "equal":
            continue
        for i in range(i1, i2):
            a_marks[i] = True
        for j in range(j1, j2):
            b_marks[j] = True
        if tag == "insert":
            a_gaps[i1] = a_gaps.get(i1, 0) + (j2 - j1)
        elif tag == "delete":
            b_gaps[j1] = b_gaps.get(j1, 0) + (i2 - i1)
    return a_marks, a_gaps, b_marks, b_gaps


def edits(a: str, b: str, context: int = 6) -> list[dict]:
    """Every edit turning ``a`` into ``b``, with a little of ``a`` around it."""
    import Levenshtein

    out = []
    for tag, i1, i2, j1, j2 in Levenshtein.opcodes(a, b):
        if tag == "equal":
            continue
        out.append(
            {
                "op": tag,
                "position": i1,
                "baseline": a[i1:i2],
                "candidate": b[j1:j2],
                "context_before": a[max(0, i1 - context) : i1],
                "context_after": a[i2 : i2 + context],
            }
        )
    return out


def compare_recording(
    baseline_logits: np.ndarray,
    candidate_logits: np.ndarray,
    reference: str,
    id_to_token: dict[int, str],
) -> dict:
    """Every number and string the report shows for one recording."""
    if baseline_logits.shape != candidate_logits.shape:
        raise ValueError(
            f"Logit shapes differ: {baseline_logits.shape} vs {candidate_logits.shape}."
        )
    base_ids = baseline_logits.argmax(-1)
    cand_ids = candidate_logits.argmax(-1)
    baseline = decode(baseline_logits, id_to_token)
    candidate = decode(candidate_logits, id_to_token)
    base_dist, ref_len = per_counts(baseline, reference)
    cand_dist, _ = per_counts(candidate, reference)
    pair_edits = edits(baseline, candidate)
    import Levenshtein

    return {
        "frames": int(len(base_ids)),
        "frames_differing": int((base_ids != cand_ids).sum()),
        "frame_agreement": float((base_ids == cand_ids).mean()) if len(base_ids) else 1.0,
        "max_abs_logit_diff": float(np.abs(baseline_logits - candidate_logits).max())
        if baseline_logits.size
        else 0.0,
        "reference": reference,
        "baseline": baseline,
        "candidate": candidate,
        "reference_length": ref_len,
        "baseline_distance": base_dist,
        "candidate_distance": cand_dist,
        "baseline_per": base_dist / max(ref_len, 1),
        "candidate_per": cand_dist / max(ref_len, 1),
        "pair_distance": Levenshtein.distance(baseline, candidate),
        "identical": baseline == candidate,
        "edits": pair_edits,
    }


def row_marks(result: dict) -> dict[str, RowMarks]:
    """Tile marks for the reference, baseline and candidate rows of one recording."""
    ref, base, cand = result["reference"], result["baseline"], result["candidate"]
    base_pair, base_gaps, cand_pair, cand_gaps = _side_marks(base, cand)
    ref_vs_base, _, base_wrong, _ = _side_marks(ref, base)
    ref_vs_cand, _, cand_wrong, _ = _side_marks(ref, cand)
    return {
        "reference": RowMarks(
            differs=[False] * len(ref),
            wrong=[x or y for x, y in zip(ref_vs_base, ref_vs_cand)],
        ),
        "baseline": RowMarks(differs=base_pair, wrong=base_wrong, gaps=base_gaps),
        "candidate": RowMarks(differs=cand_pair, wrong=cand_wrong, gaps=cand_gaps),
    }


def summarize(results: list[dict]) -> dict:
    """Pooled numbers over all recordings (PER pooled the way training pools it)."""
    ref_len = sum(r["reference_length"] for r in results)
    frames = sum(r["frames"] for r in results)
    return {
        "recordings": len(results),
        "identical": sum(r["identical"] for r in results),
        "baseline_per": sum(r["baseline_distance"] for r in results) / max(ref_len, 1),
        "candidate_per": sum(r["candidate_distance"] for r in results) / max(ref_len, 1),
        "pair_edits": sum(r["pair_distance"] for r in results),
        "decoded_phonemes": sum(len(r["baseline"]) for r in results),
        "frame_agreement": sum(r["frame_agreement"] * r["frames"] for r in results)
        / max(frames, 1),
        "max_abs_logit_diff": max((r["max_abs_logit_diff"] for r in results), default=0.0),
    }


# --------------------------------------------------------------------------------------
# HTML report
# --------------------------------------------------------------------------------------

CSS = """
.cmp { --bg:#ffffff; --fg:#1d1d1f; --muted:#6e6e73; --card:#f5f5f7; --line:#d2d2d7;
       --tile:#ffffff; --pair:#ffd60a55; --pairline:#b38f00; --wrong:#d70015; --ok:#248a3d;
       background:var(--bg); color:var(--fg); font:14px/1.45 system-ui, sans-serif;
       padding:16px; max-width:1200px; }
@media (prefers-color-scheme: dark) {
  .cmp { --bg:#1c1c1e; --fg:#f5f5f7; --muted:#a1a1a6; --card:#2c2c2e; --line:#48484a;
         --tile:#1c1c1e; --pair:#ffd60a40; --pairline:#ffd60a; --wrong:#ff453a; --ok:#30d158; }
}
.cmp h1 { font-size:20px; margin:0 0 4px; }
.cmp .muted { color:var(--muted); }
.cmp table { border-collapse:collapse; margin:12px 0 20px; width:100%; }
.cmp th, .cmp td { border-bottom:1px solid var(--line); padding:4px 8px; text-align:right;
                   font-variant-numeric:tabular-nums; white-space:nowrap; }
.cmp th:first-child, .cmp td:first-child { text-align:left; }
.cmp tr.total td { font-weight:600; border-top:2px solid var(--line); }
.cmp .bad { color:var(--wrong); font-weight:600; }
.cmp .good { color:var(--ok); }
.cmp details { background:var(--card); border-radius:8px; margin:10px 0; padding:8px 12px; }
.cmp summary { cursor:pointer; font-weight:600; }
.cmp .row { display:flex; align-items:flex-start; gap:8px; margin:6px 0; }
.cmp .label { width:110px; flex:none; font-weight:600; padding-top:4px; }
.cmp .tiles { display:flex; flex-wrap:wrap; direction:rtl; gap:2px; flex:1; }
.cmp .t { display:inline-block; min-width:22px; padding:2px 3px; text-align:center;
          border:1px solid var(--line); border-radius:3px; background:var(--tile);
          font:18px/1.4 "Noto Naskh Arabic", "Amiri", serif; }
.cmp .t.pair { background:var(--pair); border-color:var(--pairline); }
.cmp .t.wrong { outline:2px solid var(--wrong); outline-offset:-2px; }
.cmp .t.gap { border-style:dashed; border-color:var(--pairline); color:var(--pairline);
              font-size:12px; min-width:14px; }
.cmp .legend .t { font-size:13px; min-width:16px; }
.cmp ul.edits { margin:4px 0 0 118px; padding:0; list-style:none; }
.cmp ul.edits li { margin:3px 0; }
.cmp ul.edits .t { font-size:15px; min-width:18px; }
.cmp .ctx { font:17px "Noto Naskh Arabic", "Amiri", serif; }
.cmp mark { background:var(--pair); color:inherit; }
.cmp audio { height:32px; vertical-align:middle; }
"""


def _tile(char: str, classes: str) -> str:
    shown = "◌" + char if unicodedata.combining(char) else char
    name = unicodedata.name(char, f"U+{ord(char):04X}")
    return f'<span class="t {classes}" title="{html.escape(name)}">{html.escape(shown)}</span>'


def _tiles(text: str, marks: RowMarks) -> str:
    parts = []
    for i, char in enumerate(text):
        if i in marks.gaps:
            parts.append(_gap(marks.gaps[i]))
        classes = " ".join(
            c for c, on in (("pair", marks.differs[i]), ("wrong", marks.wrong[i])) if on
        )
        parts.append(_tile(char, classes))
    if len(text) in marks.gaps:
        parts.append(_gap(marks.gaps[len(text)]))
    return "".join(parts)


def _snippet(text: str) -> str:
    """A few phonemes as small inline tiles, or ∅ for nothing."""
    if not text:
        return '<span class="muted">∅</span>'
    return '<bdi dir="rtl">' + "".join(_tile(ch, "") for ch in text) + "</bdi>"


def _gap(count: int) -> str:
    return f'<span class="t gap" title="{count} missing here">{"·" * count}</span>'


def _audio_tag(wave: np.ndarray | None) -> str:
    if wave is None:
        return ""
    import soundfile as sf

    buffer = io.BytesIO()
    try:
        sf.write(buffer, wave, SAMPLE_RATE, format="OGG", subtype="VORBIS")
        mime = "audio/ogg"
    except Exception:
        buffer = io.BytesIO()
        sf.write(buffer, wave, SAMPLE_RATE, format="FLAC")
        mime = "audio/flac"
    data = base64.b64encode(buffer.getvalue()).decode()
    return f'<audio controls preload="none" src="data:{mime};base64,{data}"></audio>'


def _fmt_per(value: float, other: float) -> str:
    cls = "bad" if value > other + 1e-12 else ""
    return f'<td class="{cls}">{value:.4f}</td>'


def render_html(
    recordings: list[dict],
    results: list[dict],
    summary: dict,
    baseline_name: str,
    candidate_name: str,
    waves: list[np.ndarray | None] | None = None,
) -> str:
    waves = waves or [None] * len(results)
    b, c = html.escape(baseline_name), html.escape(candidate_name)
    out = [
        f'<div class="cmp"><style>{CSS}</style>',
        f"<h1>{b} vs {c}: phonemes</h1>",
        f'<p class="muted">{summary["recordings"]} recordings from the held-out test moshafs. '
        f"Greedy CTC decoding of the phonemes head only. PER uses the training convention "
        f"(Levenshtein distance / reference length, pooled).</p>",
        '<p class="legend">'
        '<span class="t pair">ب</span> differs between the two bundles &nbsp; '
        '<span class="t wrong">ب</span> differs from the reference &nbsp; '
        '<span class="t gap">·</span> the other bundle has extra phonemes here &nbsp; '
        "Diacritics are shown on ◌. Hover a tile for its Unicode name.</p>",
        "<table><tr><th>recording</th><th>moshaf</th><th>seconds</th>"
        f"<th>PER {b}</th><th>PER {c}</th><th>{b}↔{c} edits</th>"
        "<th>frame agreement</th><th>max |Δlogit|</th></tr>",
    ]
    for rec, res in zip(recordings, results):
        edits_cls = "bad" if res["pair_distance"] else "good"
        out.append(
            f'<tr><td><a href="#r{html.escape(rec["id"])}">{html.escape(rec["id"])}</a></td>'
            f'<td>{html.escape(str(rec["moshaf_id"]))}</td><td>{rec["seconds"]:.1f}</td>'
            f'{_fmt_per(res["baseline_per"], res["candidate_per"])}'
            f'{_fmt_per(res["candidate_per"], res["baseline_per"])}'
            f'<td class="{edits_cls}">{res["pair_distance"]}</td>'
            f'<td>{res["frame_agreement"]:.2%}</td><td>{res["max_abs_logit_diff"]:.2f}</td></tr>'
        )
    s = summary
    out.append(
        f'<tr class="total"><td>all ({s["identical"]}/{s["recordings"]} identical)</td><td></td><td></td>'
        f'{_fmt_per(s["baseline_per"], s["candidate_per"])}'
        f'{_fmt_per(s["candidate_per"], s["baseline_per"])}'
        f'<td>{s["pair_edits"]} / {s["decoded_phonemes"]}</td>'
        f'<td>{s["frame_agreement"]:.2%}</td><td>{s["max_abs_logit_diff"]:.2f}</td></tr></table>'
    )

    for rec, res, wave in zip(recordings, results, waves):
        marks = row_marks(res)
        state = "identical" if res["identical"] else f'{res["pair_distance"]} edits'
        out.append(
            f'<details id="r{html.escape(rec["id"])}"{"" if res["identical"] else " open"}>'
            f'<summary>{html.escape(rec["id"])} · {rec["seconds"]:.1f} s · {state} · '
            f'PER {res["baseline_per"]:.4f} / {res["candidate_per"]:.4f}</summary>'
            f'<div class="row"><span class="label">audio</span>{_audio_tag(wave)}</div>'
        )
        for label, key in (("Reference", "reference"), (b, "baseline"), (c, "candidate")):
            out.append(
                f'<div class="row"><span class="label">{label}</span>'
                f'<div class="tiles">{_tiles(res[key], marks[key])}</div></div>'
            )
        if res["edits"]:
            out.append('<ul class="edits">')
            for e in res["edits"]:
                out.append(
                    f'<li>{e["op"]} at {e["position"]}: {b} {_snippet(e["baseline"])} → '
                    f'{c} {_snippet(e["candidate"])} &nbsp;<span class="muted">in</span> '
                    f'<bdi dir="rtl" class="ctx">…{html.escape(e["context_before"])}'
                    f'<mark>{html.escape(e["baseline"])}</mark>'
                    f'{html.escape(e["context_after"])}…</bdi></li>'
                )
            out.append("</ul>")
        out.append("</details>")
    out.append("</div>")
    return "\n".join(out)


def print_console(
    recordings: list[dict], results: list[dict], summary: dict, baseline: str, candidate: str
) -> None:
    print(
        f"\n{'recording':22} {'sec':>5} {'PER ' + baseline:>16} {'PER ' + candidate:>16} "
        f"{'edits':>6} {'frames agree':>13}"
    )
    for rec, res in zip(recordings, results):
        print(
            f"{rec['id']:22} {rec['seconds']:5.1f} {res['baseline_per']:16.4f} "
            f"{res['candidate_per']:16.4f} {res['pair_distance']:6d} {res['frame_agreement']:13.2%}"
        )
    s = summary
    print(
        f"{'ALL':22} {'':5} {s['baseline_per']:16.4f} {s['candidate_per']:16.4f} "
        f"{s['pair_edits']:6d} {s['frame_agreement']:13.2%}"
    )
    print(
        f"\n{s['identical']}/{s['recordings']} recordings decode identically; "
        f"{s['pair_edits']} edits over {s['decoded_phonemes']} decoded phonemes."
    )
    for rec, res in zip(recordings, results):
        if res["identical"]:
            continue
        print(f"\n--- {rec['id']} ({res['pair_distance']} edits)")
        print(f"  REF  {res['reference']}")
        print(f"  {baseline:<4} {res['baseline']}")
        print(f"  {candidate:<4} {res['candidate']}")
        for e in res["edits"]:
            print(
                f"    {e['op']:7} @{e['position']:4d}: …{e['context_before']}"
                f"[{e['baseline'] or '∅'} → {e['candidate'] or '∅'}]{e['context_after']}…"
            )


# --------------------------------------------------------------------------------------
# Data and models
# --------------------------------------------------------------------------------------


def sample_test_recordings(
    train_config_path: str, num_recordings: int, seed: int
) -> list[dict]:
    """A few recordings from each test moshaf, with training-identical reference phonemes."""
    sys.path.insert(0, os.getcwd())
    import train_streaming
    from datasets import Audio, load_dataset
    from quran_transcript import MoshafAttributes, quran_phonetizer

    config = train_streaming.TrainConfig.from_yaml(train_config_path)
    moshaf_ids = list(config.test_moshaf_ids or [])
    if not moshaf_ids:
        raise ValueError(f"{train_config_path} has no test_moshaf_ids.")
    max_seconds = config.max_audio_seconds or float("inf")

    metadata = load_dataset(
        "obadx/mualem-recitations-annotated", name="moshaf_metadata", split="train"
    )
    moshaf_dict = {example["id"]: example for example in metadata}
    special = train_streaming.prepare_special_moshaf_ways(moshaf_dict)

    per_moshaf = [
        num_recordings // len(moshaf_ids) + (i < num_recordings % len(moshaf_ids))
        for i in range(len(moshaf_ids))
    ]
    recordings = []
    for moshaf_id, count in zip(moshaf_ids, per_moshaf):
        if count == 0:
            continue
        stream = load_dataset(
            "obadx/muaalem-annotated-v3",
            name=f"moshaf_{moshaf_id}",
            split="train",
            streaming=True,
        )
        stream = stream.cast_column("audio", Audio(decode=False))
        stream = stream.shuffle(seed=seed, buffer_size=200)
        taken = 0
        for example in stream:
            if not example["uthmani"] or example["duration_seconds"] > max_seconds:
                continue
            segment = example["segment_index"]
            attributes = special.get(moshaf_id, {}).get(segment) or MoshafAttributes(
                **moshaf_dict[moshaf_id]
            )
            reference = quran_phonetizer(
                example["uthmani"], attributes, remove_spaces=True
            ).phonemes
            audio = example["audio"]
            recordings.append(
                {
                    "id": f"{moshaf_id}/{segment}",
                    "moshaf_id": moshaf_id,
                    "segment_index": segment,
                    "seconds": float(example["duration_seconds"]),
                    "uthmani": example["uthmani"],
                    "reference": reference,
                    "audio_bytes": audio["bytes"],
                }
            )
            taken += 1
            if taken == count:
                break
        print(f"moshaf {moshaf_id}: {taken} recordings", flush=True)
    return recordings


def make_backend(artifacts: Path, manifest: dict, bundle: str):
    from .streaming_driver import LiteRtBackend, OnnxBackend

    fmt, _, precision = bundle.partition("/")
    if precision not in manifest["bundles"].get(fmt, {}):
        available = [f"{f}/{p}" for f, ps in manifest["bundles"].items() for p in ps]
        raise ValueError(f"No bundle {bundle!r}; the manifest has {available}.")
    return {"litert": LiteRtBackend, "onnx": OnnxBackend}[fmt](artifacts, precision)


def load_phoneme_vocab(vocab_path: Path) -> dict[int, str]:
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))[LEVEL]
    return {int(i): token for token, i in vocab.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--num-recordings", type=int, default=20)
    parser.add_argument("--baseline", default="litert/fp32")
    parser.add_argument("--candidate", default="litert/int8")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--train-config",
        default="configs/train/streaming/train_config_fastconformer_base_v1.yml",
    )
    parser.add_argument("--vocab", type=Path, default=Path("vocab_streaming/vocab.json"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--no-audio", action="store_true", help="Leave audio out of the HTML.")
    args = parser.parse_args()

    from .streaming_driver import StreamingGeometry, load_manifest, stream_waveform
    from .validate import _load_audio

    output_dir = args.output_dir or args.artifacts / "compare"
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(args.artifacts)
    geometry = StreamingGeometry.from_json(manifest["geometry"])
    if LEVEL not in geometry.levels:
        raise ValueError(f"The export has no {LEVEL!r} level: {geometry.levels}.")
    id_to_token = load_phoneme_vocab(args.vocab)
    baseline = make_backend(args.artifacts, manifest, args.baseline)
    candidate = make_backend(args.artifacts, manifest, args.candidate)

    recordings = sample_test_recordings(args.train_config, args.num_recordings, args.seed)
    results, waves = [], []
    for index, rec in enumerate(recordings, 1):
        wave = _load_audio(io.BytesIO(rec["audio_bytes"]))
        base_logits = stream_waveform(baseline, geometry, wave)[LEVEL]
        cand_logits = stream_waveform(candidate, geometry, wave)[LEVEL]
        res = compare_recording(base_logits, cand_logits, rec["reference"], id_to_token)
        results.append(res)
        waves.append(None if args.no_audio else wave)
        print(
            f"  {index}/{len(recordings)} {rec['id']}: "
            f"{'identical' if res['identical'] else str(res['pair_distance']) + ' edits'}",
            flush=True,
        )

    summary = summarize(results)
    print_console(recordings, results, summary, args.baseline, args.candidate)

    report = render_html(recordings, results, summary, args.baseline, args.candidate, waves)
    (output_dir / "report.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>Bundle comparison</title>" + report,
        encoding="utf-8",
    )
    meta = [{k: v for k, v in rec.items() if k != "audio_bytes"} for rec in recordings]
    (output_dir / "results.json").write_text(
        json.dumps(
            {
                "baseline": args.baseline,
                "candidate": args.candidate,
                "seed": args.seed,
                "summary": summary,
                "recordings": [{**m, **r} for m, r in zip(meta, results)],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nWrote {output_dir / 'report.html'} and {output_dir / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
