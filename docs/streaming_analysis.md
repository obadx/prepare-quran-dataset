# Streaming FastConformer SN Models - Silence/Noise Dataset Analysis

> **Metric scope.** `per_phonemes` is the phonemes-level PER. The `avg_per`
> columns in the existing tables follow the source metric and average over the
> available levels unless stated otherwise. The LiteRT section at the bottom of
> this document is **phonemes-only**.

| Model | from | pre-enc | noise in train | noise in augment | max_noise_input_seconds | [left, right, C] | Test per_phonemes | Test avg_per | QDAT per_phonemes | QDAT avg_per | eval_silence_per |
|-------|:-:|:-:|:-:|:-:|:-:|:-:|--:|--:|--:|--:|--:|
| sn-v6 | ar-pcd | bf16 | Yes | No | 12.0 | [78, 12, 0] | 0.0457 | 0.0245 | 0.2805 | 0.1647 | 0.000599 |
| sn-v7 | ar-pcd | bf16 | Yes | Yes | 12.0 | [78, 12, 0] | 0.0457 | 0.0196 | 0.2876 | 0.1640 | 0.000559 |
| sn-v8 | ar-pcd | bf16 | No | Yes | 12.0 | [78, 12, 0] | 0.0733 | 0.0727 | 0.2537 | 0.1435 | N/A |
| sn-v9 | ar-pcd | bf16 | No | No | 12.0 | [78, 12, 0] | 0.0732 | 0.0601 | 0.2782 | 0.1440 | N/A |
| v1 | ar-pcd | bf16 | Yes | Yes | 30.0 | [78, 12, 0] | 0.0453 | 0.0195 | 0.2613 | 0.1562 | 0.000526 |
| c5_v1 | ar-pcd | bf16 | Yes | Yes | 30.0 | [78, 12, 5] | 0.0530 | 0.0439 | 0.2350 | 0.1272 | 0.4962 |
| c5_v3 | en-str-m | bf16 | Yes | Yes | 30.0 | [78, 12, 5] | 0.0160 | 0.0155 | 0.1865 | 0.1187 | 0.000173 |
| v6 | en-str-m | bf16 | Yes | Yes | 30.0 | [78, 12, 0] | 0.0179 | 0.0116 | 0.1834 | 0.1155 | 0.000177 |
| c5_v4 | en-str-m | fp32 | Yes | Yes | 30.0 | [78, 12, 5] | 0.0190 | 0.0072 | 0.1792 | 0.1045 | 0.000140 |
| v7 | en-str-m | fp32 | Yes | Yes | 30.0 | [78, 12, 0] | 0.0216 | 0.0080 | 0.2018 | 0.1220 | 0.000151 |
| c2_v1 | en-str-m | fp32 | Yes | Yes | 30.0 | [78, 12, 2] | 0.0176 | 0.0069 | 0.2357 | 0.1607 | 0.000076 |

Where `from` is the pretrained NeMo checkpoint the encoder weights were loaded from:

- `ar-pcd`: [`nvidia/stt_ar_fastconformer_hybrid_large_pcd_v1.0`](https://huggingface.co/nvidia/stt_ar_fastconformer_hybrid_large_pcd_v1.0)
- `en-str-m`: [`nvidia/stt_en_fastconformer_hybrid_large_streaming_multi`](https://huggingface.co/nvidia/stt_en_fastconformer_hybrid_large_streaming_multi)

`pre-enc` is the dtype used by the encoder's pre-encode front-end (the subsampling
convolutions applied to the log-mel features), controlled by the model kwarg
`fp32_pre_encode`. The default is `bf16` (`fp32_pre_encode: false`). With `fp32`, the
front-end runs in float32 with autocast disabled — since log-mel features' dynamic range
makes these convolutions numerically fragile under bf16 — and its output is cast back to
bf16 so all downstream layers are unaffected.

## Streaming Results

| Model | from | pre-enc | [left, right, C] | Test per_phonemes | Test avg_per | QDAT per_phonemes | QDAT avg_per |
|-------|:-:|:-:|:-:|--:|--:|--:|--:|
| c5_v3 | en-str-m | bf16 | [78, 12, 5] | 0.0524 | 0.0287 | 0.2544 | 0.1121 |
| v6 | en-str-m | bf16 | [78, 12, 0] | 0.0180 | 0.0118 | 0.1818 | 0.1149 |
| c5_v4 | en-str-m | fp32 | [78, 12, 5] | 0.0392 | 0.0222 | 0.2025 | 0.1031 |
| v7 | en-str-m | fp32 | [78, 12, 0] | 0.0217 | 0.0080 | 0.2002 | 0.1214 |
| c2_v1 | en-str-m | fp32 | [78, 12, 2] | 0.0448 | 0.0230 | 0.2389 | 0.1379 |

## Muallem-annotated-v3 + tlog

> Default att_context_size: `[78, 12, 0]`

| Model | off-T-phonemes | str-T-phonemes | off-Q-phonemes | str-Q-phonemes |
|-------|--:|--:|--:|--:|
| base-v1 | 0.00211 | 0.00211 | 0.0572 | 0.0572 |

* **T**: for Testset
* **Q**: for qdat
* **off**: offline
* **str**: streaming

---

## LiteRT Streaming Export — Phonemes-Level Results

This section evaluates the exported streaming LiteRT graphs for `base-v1` on the
full `obadx/qdat_bench` train split (159 samples).

**Every PER and edit-distance number in this section is for the `phonemes` CTC
head only.** The 10 sifat heads (hams, shidda, tafkheem, ...) are not included in
these numbers.

### Setup

| Item | Value |
|---|---|
| Checkpoint | `results-fastconformer-base-v1/checkpoint-2180265` |
| Dataset | `obadx/qdat_bench`, `train` split, 159 samples |
| Processor | fp32, 8,560-sample chunk + 120 front pad = 8,680 input, 55 mel frames |
| Streaming model | fixed 57-frame mel chunks, attention and convolution caches |
| Quantization | dynamic int8 weights; `pre_encode` and processor stay fp32 |
| Dither | disabled before comparison so runs are deterministic |
| Decoding | greedy and CTC prefix beam search, `beam_size=30`, no LM |
| Reference | `phonetic_transcript` + `sifat`, tokenized with `MultiLevelTokenizer` |

The processor chunking follows the proven `StreamingProcessorMath` from
`tests/test_streaming_processor.py`:

- `hop = 160`, `n_fft = 512`, `window = 400`, `front_pad = 120`
- `chunk = calc_chunk_from_frames(50) = 8,560` samples
- `drop_start = 2`, `drop_end = 1`
- advance = `8,560 - 240 = 8,320` samples = **52 mel frames**
- middle chunks keep **52 frames**, exactly the model stride
- processor input after front padding = **8,680 samples**, **55 frames**

With the torch processor, this streaming math matches the offline processor at
about `1e-6`. The exported processor now uses `torch.fft.rfft` + `torch.abs`,
which LiteRT lowers to `RFFT2D` + `COMPLEX_ABS`. Its full-chunk mel error is
`1.11e-6` mean and `3.96e-3` average max. The final frame is still affected by
padding the last partial chunk to the fixed 8,680-sample input.

`avg PER` is the mean of the per-sample PER values. `micro PER` is the total
edit distance divided by the total number of reference phonemes. `edit distance`
is the Levenshtein distance between the decoded phoneme sequences.

### Processor streaming vs offline

| Metric | Value |
|---|---:|
| frame counts match | 159/159 |
| mean abs mel difference | 2.86e-4 |
| mean abs mel difference, excluding final frame | 1.11e-6 |
| average per-sample max abs mel difference, excluding final frame | 3.96e-3 |
| torch streaming vs offline, exact math | ~1e-6 |

### Greedy vs beam search

| Decoder | torch avg PER | f32 avg PER | int8 avg PER | torch micro PER | f32 micro PER | int8 micro PER |
|---|---:|---:|---:|---:|---:|---:|
| greedy | 0.0590 | 0.0591 | 0.0597 | 0.0571 | 0.0572 | 0.0578 |
| beam-30 | 0.0577 | 0.0577 | 0.0582 | 0.0558 | 0.0558 | 0.0563 |

| Decoder | torch avg edits | f32 avg edits | int8 avg edits |
|---|---:|---:|---:|
| greedy | 3.32 | 3.33 | 3.36 |
| beam-30 | 3.25 | 3.25 | 3.27 |

### Decoded phoneme comparison

`int8/torch`, `int8/f32`, and `f32/torch` are decoded-vs-decoded comparisons:
the edit distance is divided by the length of the second sequence in each pair.
`exact` counts samples where both decoders produced the same token sequence.

| Decoder | int8/torch avg PER | int8/torch edits | exact | int8/f32 avg PER | int8/f32 edits | exact | f32/torch avg PER | f32/torch edits | exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| greedy | 0.0042 | 0.23 | 128/159 | 0.0023 | 0.13 | 142/159 | 0.0029 | 0.16 | 138/159 |
| beam-30 | 0.0042 | 0.23 | 124/159 | 0.0017 | 0.09 | 145/159 | 0.0032 | 0.18 | 133/159 |

### Beam search vs greedy

| Model | avg PER greedy | avg PER beam | change | avg edits beam/greedy | exact |
|---|---:|---:|---:|---:|---:|
| torch | 0.0590 | 0.0577 | -0.0013 | 0.18 | 134/159 |
| f32 | 0.0591 | 0.0577 | -0.0014 | 0.18 | 133/159 |
| int8 | 0.0597 | 0.0582 | -0.0015 | 0.18 | 133/159 |

Negative `change` means beam search improved over greedy. In this run beam
search improved all three models by a small amount.

### Frame agreement

Frame agreement is the fraction of valid frames where the argmax phoneme is the
same in both models.

| Pair | average agreement |
|---|---:|
| f32 vs torch | 0.9955 |
| int8 vs torch | 0.9836 |
| f32 vs int8 | 0.9869 |

### Reproduce

```bash
uv run --all-extras python tests/test_fastconformer_litert_parity.py
```

The full per-sample table, decoded phoneme strings, pairwise edit distances, and
all summaries are written to:

```text
fastconformer-litert/qdat_bench_results.json
```

The JSON has one entry per sample with `processor`, `greedy`, and `beam_search`
sections, plus `summary.processor`, `summary.greedy`, `summary.beam_search`,
`summary.beam_vs_greedy`, and `summary.frame_agreement`.
