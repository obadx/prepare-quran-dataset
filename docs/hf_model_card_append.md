## Release limitations: phonemes-level only

> **This release was trained and validated on the `phonemes` CTC head only.**
> The other 10 CTC heads are present in the exported graphs but are not part of
> the trained/validated release and should not be relied upon. All reported PER
> and edit-distance numbers are phonemes-level metrics only.

Additional limitations:

- Arabic Quranic recitation only.
- The model can make mistakes.
- It must not be presented as a substitute for a qualified teacher.
- The final mel frame of a short final audio chunk has a fixed-window edge
  artifact in the LiteRT processor; see the streaming analysis below.

## Streaming analysis

The full analysis is also available as [`STREAMING_ANALYSIS.md`](STREAMING_ANALYSIS.md).

{{STREAMING_ANALYSIS}}

## LiteRT streaming exports

There is **no offline LiteRT model** in this release. All exported graphs are
full streaming graphs.

| File | Contents |
|---|---|
| `fastconformer_streaming_processor_f32.tflite` | fp32 log-mel processor |
| `fastconformer_streaming_f32.tflite` | fp32 streaming ASR model |
| `fastconformer_streaming_int8.tflite` | dynamic-int8 streaming ASR model |

The processor and the `pre_encode` subsampling front-end stay fp32. The int8
model quantizes the rest of the encoder and CTC heads.

See [`LITERT_STREAMING.md`](LITERT_STREAMING.md) for the exact input/output
shapes and chunking geometry.

## License

This release is licensed under the **Quran Muaalem License (QML), Version 1.0**.
QML v1 is the Apache License 2.0 plus additional conditions. See
[`LICENSE`](LICENSE) for the full text and [`NOTICE`](NOTICE) for the advisory
notice.

**Commercial use is permitted.** QML v1 does not ban selling products, charging
fees, or offering hosted services. It adds the following conditions:

1. **AI advisory notice.** Every end user must be shown the AI advisory notice
   before first use and from the main menu or an About/Help screen afterwards.
   The notice must be shown in every interface language and always in Arabic.
2. **Islamic Sharia compliance.** Every use, modification, distribution, and
   deployment must adhere to the rulings of Islamic Sharia.
3. **Commercial-use conditions.** Commercial use is allowed, but:
   - the product must not include advertisements or advertising/tracking code;
   - if you charge for access, you must provide a free-access path for people
     in low-income and lower-middle-income economies and for individuals who
     cannot afford the fee.

The additional conditions cannot be removed. A breach that is not cured within
30 days can terminate the license.

### AI advisory notice

**English:** This Quranic Teacher is an artificial-intelligence model that may
make mistakes. It is intended for assistance only and must not be relied upon.
It is not a replacement for a proficient, authorized teacher, because the Quran
is only received through oral transmission (mushafahah).

**العربية:** هذا المعلّم القرآني نموذج ذكاء اصطناعي قد يخطئ؛ فهو للإعانة فقط
ولا يُعتمد عليه، وليس بديلاً عن معلّمٍ مُتقِنٍ مُجاز؛ لأنّ القرآن لا يُؤخذ إلا
بالمشافهة.

## Training and export code

The training and export code lives in
[`obadx/prepare-quran-dataset`](https://github.com/obadx/prepare-quran-dataset):

- [`train_streaming.py`](https://github.com/obadx/prepare-quran-dataset/blob/fastconformer/train_streaming.py)
- [`export_fastconformer_to_litert.py`](https://github.com/obadx/prepare-quran-dataset/blob/fastconformer/export_fastconformer_to_litert.py)
- [`tests/test_fastconformer_litert_parity.py`](https://github.com/obadx/prepare-quran-dataset/blob/fastconformer/tests/test_fastconformer_litert_parity.py)
- [`docs/streaming_analysis.md`](https://github.com/obadx/prepare-quran-dataset/blob/fastconformer/docs/streaming_analysis.md)

## Existing artifacts

The model weights (`model.safetensors`), configuration, tokenizer, and the
`qdat_bench_*` / `test_results_*` JSON files already in this repository are
preserved.
