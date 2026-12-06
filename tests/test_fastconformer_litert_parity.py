#!/usr/bin/env python3
"""Compare exported streaming LiteRT models with PyTorch on qdat_bench.

Runs the full qdat_bench train split (or a smaller subset with
``--num-samples``) and decodes the phonemes with both:

  * greedy CTC decoding,
  * CTC prefix beam search with ``--beam-size`` (default 30).

For every sample it compares the PyTorch model, the exported fp32 model,
and the exported int8 model against the dataset reference and against
each other.  All per-sample and aggregate metrics are written to JSON.

Usage:
    uv run --all-extras python tests/test_fastconformer_litert_parity.py
"""

import argparse
import io
import json
import os
import re
from datetime import datetime, timezone

import librosa
import numpy as np
import torch
from datasets import Audio, load_dataset
from tqdm import tqdm

from prepare_quran_dataset.modeling_fastconformer_cache_aware.litert_export import (
    LiteRTCallable,
    StreamingGeometry,
    initial_cache_arrays,
    make_mel_chunks,
    make_streaming_mel,
    run_streaming,
)
from prepare_quran_dataset.modeling_fastconformer_cache_aware.modeling_fastconformer_cache_aware_ctc import (
    FastConformerCacheAwareMultilevelCTC,
)
from prepare_quran_dataset.modeling_fastconformer_cache_aware.multi_level_tokenizer import (
    MultiLevelTokenizer,
)

try:
    from tests.ctc_decoding import (
        beam_search_ids,
        distance_and_rate,
        greedy_ids,
    )
except ImportError:
    from ctc_decoding import (
        beam_search_ids,
        distance_and_rate,
        greedy_ids,
    )

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
DEFAULT_MODEL = os.path.join(ROOT, "results-fastconformer-base-v1/checkpoint-2180265")
DEFAULT_TFLITE_DIR = os.path.join(ROOT, "fastconformer-litert")
DEFAULT_VOCAB = os.path.join(ROOT, "vocab_streaming")
DEFAULT_JSON = os.path.join(ROOT, "fastconformer-litert", "qdat_bench_results.json")

MODELS = ("torch", "f32", "int8")
PAIRWISE = (
    ("int8", "torch"),
    ("int8", "f32"),
    ("f32", "torch"),
)


def load_wav(row) -> np.ndarray:
    audio = row["audio"]
    source = (
        io.BytesIO(audio["bytes"]) if audio.get("bytes") is not None else audio["path"]
    )
    wav, _ = librosa.load(source, sr=16000, mono=True)
    return wav.astype(np.float32)


def reference_ids(tokenizer, row) -> list[int]:
    text = re.sub(r"\s+", "", row["phonetic_transcript"])
    encoded = tokenizer.tokenize([text], [row["sifat"]], to_dict=True)
    ids = encoded["input_ids"]["phonemes"][0]
    special = set(tokenizer.special_tokens)
    return [int(token) for token in ids if int(token) not in special]


def decode_ids(tokenizer, ids: list[int]) -> str:
    return tokenizer.decode({"phonemes": [ids]}, place_zeros_in_between=False)[
        "phonemes"
    ][0]


def strip_special(ids: list[int], special: set[int]) -> list[int]:
    return [token for token in ids if token not in special]


def frame_agreement(reference: np.ndarray, got: np.ndarray) -> float:
    n = min(len(reference), len(got))
    if n == 0:
        return 1.0
    return float((reference[:n].argmax(axis=-1) == got[:n].argmax(axis=-1)).mean())


def model_metrics(
    ids_by_model: dict[str, list[int]],
    reference: list[int],
    tokenizer,
) -> dict:
    metrics = {}
    for model in MODELS:
        ids = ids_by_model[model]
        distance, rate = distance_and_rate(ids, reference)
        metrics[model] = {
            "length": len(ids),
            "edit_distance": distance,
            "per": rate,
            "phonemes": decode_ids(tokenizer, ids),
        }

    metrics["pairwise"] = {}
    for left, right in PAIRWISE:
        distance, rate = distance_and_rate(ids_by_model[left], ids_by_model[right])
        metrics["pairwise"][f"{left}_vs_{right}"] = {
            "edit_distance": distance,
            "per": rate,
            "exact": ids_by_model[left] == ids_by_model[right],
        }
    return metrics


def compare_ids(predicted: list[int], reference: list[int]) -> dict:
    distance, rate = distance_and_rate(predicted, reference)
    return {
        "edit_distance": distance,
        "per": rate,
        "exact": predicted == reference,
    }


def summarize_decoder(samples: list[dict], decoder: str) -> dict:
    total_reference = sum(s["reference_length"] for s in samples)
    summary = {}

    for model in MODELS:
        entries = [s[decoder][model] for s in samples]
        total_distance = sum(e["edit_distance"] for e in entries)
        summary[model] = {
            "avg_per": float(np.mean([e["per"] for e in entries])),
            "micro_per": total_distance / total_reference if total_reference else 0.0,
            "avg_edit_distance": float(np.mean([e["edit_distance"] for e in entries])),
            "total_edit_distance": total_distance,
            "total_reference_length": total_reference,
        }

    summary["pairwise"] = {}
    for left, right in PAIRWISE:
        key = f"{left}_vs_{right}"
        entries = [s[decoder]["pairwise"][key] for s in samples]
        total_distance = sum(e["edit_distance"] for e in entries)
        total_right_length = sum(s[decoder][right]["length"] for s in samples)
        exact_count = sum(e["exact"] for e in entries)
        summary["pairwise"][key] = {
            "avg_per": float(np.mean([e["per"] for e in entries])),
            "micro_per": total_distance / total_right_length
            if total_right_length
            else 0.0,
            "avg_edit_distance": float(np.mean([e["edit_distance"] for e in entries])),
            "exact_count": exact_count,
            "exact_rate": exact_count / len(entries),
        }
    return summary


def summarize_beam_vs_greedy(samples: list[dict]) -> dict:
    summary = {}
    for model in MODELS:
        entries = [s["beam_vs_greedy"][model] for s in samples]
        total_distance = sum(e["edit_distance"] for e in entries)
        total_greedy_length = sum(s["greedy"][model]["length"] for s in samples)
        exact_count = sum(e["exact"] for e in entries)
        summary[model] = {
            "avg_per": float(np.mean([e["per"] for e in entries])),
            "micro_per": total_distance / total_greedy_length
            if total_greedy_length
            else 0.0,
            "avg_edit_distance": float(np.mean([e["edit_distance"] for e in entries])),
            "exact_count": exact_count,
            "exact_rate": exact_count / len(entries),
            "avg_per_change_vs_reference": float(
                np.mean(
                    [
                        s["beam_search"][model]["per"] - s["greedy"][model]["per"]
                        for s in samples
                    ]
                )
            ),
        }
    return summary


def summarize_frame(samples: list[dict]) -> dict:
    keys = ("f32_vs_torch", "int8_vs_torch", "f32_vs_int8")
    return {
        key: float(np.mean([s["frame_agreement"][key] for s in samples]))
        for key in keys
    }


def summarize_processor(samples: list[dict]) -> dict:
    entries = [s["processor"] for s in samples]
    return {
        "frames_match": all(e["frames_match"] for e in entries),
        "avg_max_abs_diff": float(np.mean([e["max_abs_diff"] for e in entries])),
        "avg_mean_abs_diff": float(np.mean([e["mean_abs_diff"] for e in entries])),
        "avg_mean_abs_diff_excluding_last": float(
            np.mean([e["mean_abs_diff_excluding_last"] for e in entries])
        ),
        "avg_max_abs_diff_excluding_last": float(
            np.mean([e["max_abs_diff_excluding_last"] for e in entries])
        ),
    }


def print_summary(name: str, summary: dict) -> None:
    print(f"\n=== {name} ===")
    for model in MODELS:
        entry = summary[model]
        print(
            f"{model:>5}: avg PER={entry['avg_per']:.4f}  "
            f"micro PER={entry['micro_per']:.4f}  "
            f"avg edits={entry['avg_edit_distance']:.2f}"
        )
    for key, entry in summary["pairwise"].items():
        print(
            f"{key:>15}: avg PER={entry['avg_per']:.4f}  "
            f"micro PER={entry['micro_per']:.4f}  "
            f"avg edits={entry['avg_edit_distance']:.2f}  "
            f"exact={entry['exact_count']}"
        )


def print_table(name: str, samples: list[dict], decoder: str) -> None:
    print(f"\n{name}")
    print(
        f"{'id':<14} {'torch PER':>9} {'f32 PER':>8} {'int8 PER':>9} "
        f"{'int8/torch':>11} {'int8/f32':>9} {'int8==torch':>12} "
        f"{'d_ref_torch':>11} {'d_ref_f32':>9} {'d_ref_int8':>10} "
        f"{'d_int8_torch':>12}"
    )
    for sample in samples:
        entry = sample[decoder]
        pairwise = entry["pairwise"]
        print(
            f"{sample['id']:<14} "
            f"{entry['torch']['per']:9.4f} "
            f"{entry['f32']['per']:8.4f} "
            f"{entry['int8']['per']:9.4f} "
            f"{pairwise['int8_vs_torch']['per']:11.4f} "
            f"{pairwise['int8_vs_f32']['per']:9.4f} "
            f"{'yes' if pairwise['int8_vs_torch']['exact'] else 'no':>12} "
            f"{entry['torch']['edit_distance']:11d} "
            f"{entry['f32']['edit_distance']:9d} "
            f"{entry['int8']['edit_distance']:10d} "
            f"{pairwise['int8_vs_torch']['edit_distance']:12d}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--tflite-dir", default=DEFAULT_TFLITE_DIR)
    parser.add_argument("--vocab", default=DEFAULT_VOCAB)
    parser.add_argument("--dataset", default="obadx/qdat_bench")
    parser.add_argument(
        "--num-samples",
        type=int,
        default=0,
        help="0 runs the full dataset; a positive number runs a random subset.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--beam-size", type=int, default=30)
    parser.add_argument(
        "--no-beam",
        action="store_true",
        help="Run greedy decoding only.",
    )
    parser.add_argument(
        "--print-samples",
        action="store_true",
        help="Print the full per-sample table.",
    )
    parser.add_argument("--output-json", default=DEFAULT_JSON)
    args = parser.parse_args()

    print("Loading model...")
    model = FastConformerCacheAwareMultilevelCTC.from_pretrained(args.model_id).eval()
    model.setup_streaming_params()

    # NeMo adds dither in eval mode too, which makes comparisons random.
    model.processor._processor.featurizer.dither = 0.0

    levels = list(model.level_to_lm_head)
    phonemes_index = levels.index("phonemes")
    geo = StreamingGeometry.from_model(model)
    tokenizer = MultiLevelTokenizer(args.vocab)

    processor = LiteRTCallable(
        os.path.join(
            args.tflite_dir,
            "fastconformer_streaming_processor_f32.tflite",
        )
    )
    f32_runner = LiteRTCallable(
        os.path.join(args.tflite_dir, "fastconformer_streaming_f32.tflite")
    )
    int8_runner = LiteRTCallable(
        os.path.join(args.tflite_dir, "fastconformer_streaming_int8.tflite")
    )
    init_caches = initial_cache_arrays(model)

    dataset = load_dataset(args.dataset, split="train")
    dataset = dataset.cast_column("audio", Audio(decode=False))
    if args.num_samples > 0:
        dataset = dataset.shuffle(seed=args.seed).select(
            range(min(args.num_samples, len(dataset)))
        )

    samples = []
    for row in tqdm(dataset, desc="qdat_bench"):
        wav = load_wav(row)
        audio = torch.from_numpy(wav)[None, :]

        padded_audio = torch.nn.functional.pad(audio, (geo.processor_front_pad, 0))
        padded_length = torch.tensor([padded_audio.shape[1]], dtype=torch.int64)
        with torch.no_grad():
            mel, mel_len = model.processor(padded_audio, padded_length)
            torch_out = model(
                processed_signal=mel,
                processed_length=mel_len,
                return_dict=True,
            )

        n_valid = int(torch_out.encoder_lengths[0])
        torch_logits = torch_out.logits["phonemes"][0, :n_valid].numpy()

        reference_mel = mel[0].numpy()
        streaming_mel = make_streaming_mel(wav, processor, geo)
        mel_diff = np.abs(streaming_mel - reference_mel)
        processor_entry = {
            "frames_match": reference_mel.shape[1] == streaming_mel.shape[1],
            "reference_frames": int(reference_mel.shape[1]),
            "streaming_frames": int(streaming_mel.shape[1]),
            "max_abs_diff": float(mel_diff.max()),
            "mean_abs_diff": float(mel_diff.mean()),
            "mean_abs_diff_excluding_last": float(mel_diff[:, :-1].mean())
            if mel_diff.shape[1] > 1
            else 0.0,
            "max_abs_diff_excluding_last": float(mel_diff[:, :-1].max())
            if mel_diff.shape[1] > 1
            else 0.0,
        }

        chunks = make_mel_chunks(wav, processor, geo, mel=streaming_mel)
        f32_parts, _ = run_streaming(chunks, f32_runner, init_caches, levels)
        int8_parts, _ = run_streaming(chunks, int8_runner, init_caches, levels)

        n_valid = min(
            n_valid,
            len(f32_parts[phonemes_index]),
            len(int8_parts[phonemes_index]),
        )
        f32_logits = f32_parts[phonemes_index][:n_valid]
        int8_logits = int8_parts[phonemes_index][:n_valid]
        torch_logits = torch_logits[:n_valid]

        reference = reference_ids(tokenizer, row)
        special = set(tokenizer.special_tokens)

        greedy = {
            "torch": strip_special(greedy_ids(torch_logits), special),
            "f32": strip_special(greedy_ids(f32_logits), special),
            "int8": strip_special(greedy_ids(int8_logits), special),
        }
        beam = {
            "torch": strip_special(
                beam_search_ids(torch_logits, args.beam_size), special
            ),
            "f32": strip_special(beam_search_ids(f32_logits, args.beam_size), special),
            "int8": strip_special(
                beam_search_ids(int8_logits, args.beam_size), special
            ),
        }

        entry = {
            "id": row["id"],
            "reference_length": len(reference),
            "reference_phonemes": decode_ids(tokenizer, reference),
            "processor": processor_entry,
            "frame_agreement": {
                "f32_vs_torch": frame_agreement(torch_logits, f32_logits),
                "int8_vs_torch": frame_agreement(torch_logits, int8_logits),
                "f32_vs_int8": frame_agreement(f32_logits, int8_logits),
            },
            "greedy": model_metrics(greedy, reference, tokenizer),
        }

        if not args.no_beam:
            entry["beam_search"] = model_metrics(beam, reference, tokenizer)
            entry["beam_vs_greedy"] = {
                model: compare_ids(beam[model], greedy[model]) for model in MODELS
            }

        samples.append(entry)

    summary = {
        "num_samples": len(samples),
        "processor": summarize_processor(samples),
        "frame_agreement": summarize_frame(samples),
        "greedy": summarize_decoder(samples, "greedy"),
    }
    if not args.no_beam:
        summary["beam_search"] = summarize_decoder(samples, "beam_search")
        summary["beam_vs_greedy"] = summarize_beam_vs_greedy(samples)

    payload = {
        "meta": {
            "dataset": args.dataset,
            "split": "train",
            "num_samples": len(samples),
            "seed": args.seed,
            "beam_size": None if args.no_beam else args.beam_size,
            "model_id": args.model_id,
            "tflite_dir": args.tflite_dir,
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
        "samples": samples,
        "summary": summary,
    }

    output_dir = os.path.dirname(os.path.abspath(args.output_json))
    os.makedirs(output_dir, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print_summary("Greedy", summary["greedy"])
    if not args.no_beam:
        print_summary(
            f"Beam search (beam_size={args.beam_size})",
            summary["beam_search"],
        )
        print("\n=== Beam vs greedy ===")
        for model, entry in summary["beam_vs_greedy"].items():
            print(
                f"{model:>5}: avg PER={entry['avg_per']:.4f}  "
                f"micro PER={entry['micro_per']:.4f}  "
                f"avg edits={entry['avg_edit_distance']:.2f}  "
                f"exact={entry['exact_count']}  "
                f"avg PER change vs ref="
                f"{entry['avg_per_change_vs_reference']:+.4f}"
            )
    processor_summary = summary["processor"]
    print("\n=== Processor streaming vs offline ===")
    print(f"frame counts match: {processor_summary['frames_match']}")
    print(f"mean abs diff: {processor_summary['avg_mean_abs_diff']:.3e}")
    print(
        "mean abs diff excluding last frame: "
        f"{processor_summary['avg_mean_abs_diff_excluding_last']:.3e}"
    )
    print(f"max abs diff: {processor_summary['avg_max_abs_diff']:.3e}")
    print(
        "max abs diff excluding last frame: "
        f"{processor_summary['avg_max_abs_diff_excluding_last']:.3e}"
    )
    print(
        "note: the exported mel uses RFFT2D + COMPLEX_ABS; the last frame "
        "is affected by padding the final chunk to the fixed window."
    )

    print("\n=== Frame agreement ===")
    for key, value in summary["frame_agreement"].items():
        print(f"{key:>15}: {value:.4f}")

    failures = []
    if not processor_summary["frames_match"]:
        failures.append("processor frame counts differ")
    if processor_summary["avg_mean_abs_diff"] > 5e-4:
        failures.append("processor mean abs diff > 5e-4")
    if processor_summary["avg_max_abs_diff_excluding_last"] > 0.01:
        failures.append("processor max abs diff (without last frame) > 0.01")
    if summary["frame_agreement"]["f32_vs_torch"] < 0.99:
        failures.append("f32 frame agreement < 0.99")
    if summary["frame_agreement"]["int8_vs_torch"] < 0.85:
        failures.append("int8 frame agreement < 0.85")
    if (
        summary["greedy"]["f32"]["avg_per"]
        > summary["greedy"]["torch"]["avg_per"] + 0.02
    ):
        failures.append("greedy f32 PER is more than 0.02 worse than torch")
    if (
        summary["greedy"]["int8"]["avg_per"]
        > summary["greedy"]["torch"]["avg_per"] + 0.05
    ):
        failures.append("greedy int8 PER is more than 0.05 worse than torch")

    if failures:
        print("\nFAILED:")
        for failure in failures:
            print(f"  - {failure}")
        raise SystemExit(1)

    if args.print_samples:
        print_table("Greedy", samples, "greedy")
        if not args.no_beam:
            print_table(
                f"Beam search (beam_size={args.beam_size})",
                samples,
                "beam_search",
            )

    print(f"\nSaved {len(samples)} samples to {args.output_json}")


if __name__ == "__main__":
    main()
