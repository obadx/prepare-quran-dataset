#!/usr/bin/env python3
"""Export the FastConformer cache-aware model to LiteRT.

Writes three files:

  fastconformer_streaming_processor_f32.tflite  raw audio -> log-mel
  fastconformer_streaming_f32.tflite            mel + caches -> logits + caches
  fastconformer_streaming_int8.tflite           same graph, int8 weights

The model is exported as one streaming graph.  Offline inference simply
runs the same graph over fixed-size mel chunks.  In the int8 model the
``pre_encode`` subsampling front-end stays float32.

Usage:
    uv run --extra nemo --extra litert export_fastconformer_to_litert.py
"""

from __future__ import annotations

import argparse
import os

import litert_torch
import numpy as np
import torch
from ai_edge_quantizer import (
    algorithm_manager,
    qtyping,
    quantizer,
    recipe,
)

from prepare_quran_dataset.modeling_fastconformer_cache_aware.litert_export import (
    LiteRTCallable,
    MelSpectrogramExportWrapper,
    StreamingASRWrapper,
    StreamingGeometry,
    initial_cache_tensors,
    list_tflite_tensors,
    prepare_encoder_for_export,
)
from prepare_quran_dataset.modeling_fastconformer_cache_aware.modeling_fastconformer_cache_aware_ctc import (
    FastConformerCacheAwareMultilevelCTC,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(
    SCRIPT_DIR, "results-fastconformer-base-v1/checkpoint-2180265"
)
DEFAULT_REPO_ID = "obadx/muaalem-fastconformer-base-v1"

QUANTIZED_TYPES = {"INT8", "UINT8", "INT16", "UINT16", "FLOAT16"}


def export_processor(
    model: FastConformerCacheAwareMultilevelCTC,
    path: str,
    geo: StreamingGeometry,
) -> None:
    """Write the fp32 log-mel processor to ``path``."""
    wrapper = MelSpectrogramExportWrapper(model.processor).eval()
    audio = torch.zeros(1, geo.processor_samples)
    length = torch.tensor([geo.processor_samples], dtype=torch.int32)

    print("\n[1/3] Processor (float32)")
    litert_torch.convert(wrapper, (audio, length)).export(path)
    print(f"  saved {path} ({os.path.getsize(path) / 1e6:.1f} MB)")

    bad = [
        tensor
        for tensor in list_tflite_tensors(path)
        if tensor["type"] in QUANTIZED_TYPES
    ]
    if bad:
        raise RuntimeError(f"Processor must stay float32, found {bad[:3]}")


def export_streaming_model(
    model: FastConformerCacheAwareMultilevelCTC,
    path: str,
    geo: StreamingGeometry,
) -> None:
    """Write the fixed-shape fp32 streaming ASR model to ``path``."""
    prepare_encoder_for_export(
        model,
        max_encoder_frames=geo.encoder_frames + geo.last_channel_cache_size,
    )
    wrapper = StreamingASRWrapper(model).eval()

    mel = torch.zeros(1, geo.features, geo.model_frames)
    cache_ch, cache_t, cache_len = initial_cache_tensors(model)

    print("\n[2/3] Streaming model (float32)")
    litert_torch.convert(wrapper, (mel, cache_ch, cache_t, cache_len)).export(path)
    print(f"  saved {path} ({os.path.getsize(path) / 1e6:.1f} MB)")


def quantize_int8(f32_path: str, int8_path: str) -> None:
    """Write the dynamic-int8 model, keeping ``pre_encode`` in fp32."""
    print("\n[3/3] Streaming model (int8)")
    qt = quantizer.Quantizer(f32_path)
    qt.load_quantization_recipe(recipe.dynamic_wi8_afp32())
    qt.update_quantization_recipe(
        regex=".*pre_encode.*",
        operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
        algorithm_key=algorithm_manager.AlgorithmName.NO_QUANTIZE,
    )
    qt.quantize().export_model(int8_path, overwrite=True)
    print(f"  saved {int8_path} ({os.path.getsize(int8_path) / 1e6:.1f} MB)")


def check_pre_encode_fp32(path: str) -> None:
    """Raise if the quantizer changed any ``pre_encode`` tensor."""
    tensors = list_tflite_tensors(path)
    pre_encode = [t for t in tensors if "pre_encode" in t["name"]]
    if not pre_encode:
        names = "\n".join(t["name"] for t in tensors[:20])
        raise RuntimeError(
            "No pre_encode tensors found.  First tensor names:\n" + names
        )

    bad = [t for t in pre_encode if t["type"] in QUANTIZED_TYPES]
    if bad:
        raise RuntimeError(f"pre_encode was quantized: {bad[:3]}")

    n_int8 = sum(1 for t in tensors if t["type"] == "INT8")
    print(
        f"  pre_encode: {len(pre_encode)} tensors, all float32; "
        f"{n_int8} int8 tensors elsewhere"
    )


def print_signature(path: str, levels: list[str]) -> None:
    """Print the TFLite input/output tensors and CTC level order."""
    runner = LiteRTCallable(path)
    print("  inputs:")
    for detail in runner.input_details:
        shape = tuple(int(x) for x in detail["shape"])
        print(f"    {detail['name']}: {shape} {np.dtype(detail['dtype']).name}")
    print("  outputs:")
    for detail in runner.output_details:
        shape = tuple(int(x) for x in detail["shape"])
        print(f"    {detail['name']}: {shape} {np.dtype(detail['dtype']).name}")
    print(f"  level order: {levels}")


def build_litert_card(
    geo: StreamingGeometry,
    levels: list[str],
    model: FastConformerCacheAwareMultilevelCTC,
) -> str:
    """Build the small LiteRT model card uploaded with the artifacts."""
    n_layers = len(model.encoder.layers)
    d_model = model.encoder.d_model
    last_time_cache = model.encoder.conv_context_size[0]

    return f"""# LiteRT streaming exports

All models in this repository are **full streaming** models. There is no
offline graph. The caller keeps the attention/convolution caches between
chunks; offline inference is simply the same streaming graph run over chunks.

## Files

| File | Contents |
|---|---|
| `fastconformer_streaming_processor_f32.tflite` | fp32 log-mel processor |
| `fastconformer_streaming_f32.tflite` | fp32 streaming ASR model |
| `fastconformer_streaming_int8.tflite` | dynamic-int8 streaming ASR model |

The int8 model keeps the `pre_encode` subsampling front-end in fp32. The
processor is also fp32.

## Streaming interface

| Input | Shape | Dtype |
|---|---|---|
| `mel` | `(1, {geo.features}, {geo.model_frames})` | float32 |
| `cache_last_channel` | `({n_layers}, 1, {geo.last_channel_cache_size}, {d_model})` | float32 |
| `cache_last_time` | `({n_layers}, 1, {d_model}, {last_time_cache})` | float32 |
| `cache_last_channel_len` | `(1,)` | int32 |

| Output | Shape |
|---|---|
| 11 CTC logits | `(1, {geo.encoder_frames}, vocab_size)` |
| encoder length | `(1,)` int32 |
| updated caches | same shapes as the cache inputs |

Output order: `{", ".join(levels)}`.

## Chunking

- processor chunk: **{geo.processor_chunk} samples + {geo.processor_front_pad} front pad**
- processor input: **{geo.processor_samples} samples**, **{geo.processor_frames} mel frames**
- middle chunks keep **{geo.chunk_frames} frames**, advance **{geo.chunk_frames} frames**
- first model chunk: **{geo.warmup_frames} zero mel frames + {geo.first_frames} real frames**
- steady state: **{geo.overlap_frames}-frame overlap + {geo.chunk_frames} new frames**
- model input: **{geo.model_frames} mel frames**
- model output: **{geo.encoder_frames} encoder frames per step**

## Limitations

This release was trained and validated on the **phonemes** CTC head only.
The other CTC heads are present in the graph but are not part of the trained
release and should not be relied upon.

## License

QML v1. Commercial use is allowed subject to the license terms. See
`LICENSE` in this repository.
"""


def push_to_hub(
    files: list[str],
    repo_id: str,
    public: bool,
) -> None:
    """Upload exported LiteRT files to the Hugging Face Hub."""
    from dotenv import load_dotenv
    from huggingface_hub import HfApi

    load_dotenv(os.path.join(SCRIPT_DIR, ".env"))
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN not found in .env; cannot push.")

    api = HfApi(token=token)
    user = api.whoami()
    print(f"\nAuthenticated as: {user.get('name') or user.get('email')}")
    api.create_repo(repo_id=repo_id, private=not public, exist_ok=True)
    print(f"Repo: https://huggingface.co/{repo_id}")

    for path in files:
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        name = os.path.basename(path)
        print(f"Uploading {name} ({os.path.getsize(path) / 1e6:.1f} MB)...")
        api.upload_file(
            path_or_fileobj=path,
            path_in_repo=name,
            repo_id=repo_id,
        )
        print(f"  https://huggingface.co/{repo_id}/blob/main/{name}")


def main() -> None:
    """Export the processor and the streaming models."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model-id",
        default=DEFAULT_MODEL,
        help="Hugging Face model id or local checkpoint directory.",
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.join(SCRIPT_DIR, "fastconformer-litert"),
        help="Directory for the .tflite files.",
    )
    parser.add_argument(
        "--prefix",
        default="fastconformer",
        help="Output filename prefix.",
    )
    parser.add_argument(
        "--push-to-hub",
        action="store_true",
        help="Upload the exported files to the Hugging Face Hub.",
    )
    parser.add_argument(
        "--repo-id",
        default=DEFAULT_REPO_ID,
        help="Hugging Face repo for --push-to-hub.",
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="Create the repo as public if it does not exist.",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    proc_path = os.path.join(
        args.output_dir, f"{args.prefix}_streaming_processor_f32.tflite"
    )
    f32_path = os.path.join(args.output_dir, f"{args.prefix}_streaming_f32.tflite")
    int8_path = os.path.join(args.output_dir, f"{args.prefix}_streaming_int8.tflite")

    print("Loading model...")
    model = FastConformerCacheAwareMultilevelCTC.from_pretrained(args.model_id).eval()
    model.setup_streaming_params()

    geo = StreamingGeometry.from_model(model)
    levels = list(model.level_to_lm_head)
    cache_ch, cache_t, cache_len = initial_cache_tensors(model)

    print(
        f"  levels ({len(levels)}): {levels}\n"
        f"  chunk frames: first={geo.first_frames}, "
        f"next={geo.chunk_frames}, overlap={geo.overlap_frames}, "
        f"model={geo.model_frames}\n"
        f"  processor: chunk={geo.processor_chunk} + "
        f"front_pad={geo.processor_front_pad} = "
        f"{geo.processor_samples} samples -> {geo.processor_frames} frames\n"
        f"  caches: {tuple(cache_ch.shape)}, {tuple(cache_t.shape)}, "
        f"{tuple(cache_len.shape)}"
    )

    export_processor(model, proc_path, geo)
    export_streaming_model(model, f32_path, geo)
    quantize_int8(f32_path, int8_path)
    check_pre_encode_fp32(int8_path)

    print("\nDone")
    print_signature(f32_path, levels)

    if args.push_to_hub:
        card_path = os.path.join(args.output_dir, "LITERT_STREAMING.md")
        with open(card_path, "w", encoding="utf-8") as f:
            f.write(build_litert_card(geo, levels, model))
        push_to_hub(
            [card_path, proc_path, f32_path, int8_path],
            args.repo_id,
            args.public,
        )

    print(
        "\nNext: run the qdat_bench parity check:\n"
        "  uv run --all-extras python "
        "tests/test_fastconformer_litert_parity.py"
    )


if __name__ == "__main__":
    main()
