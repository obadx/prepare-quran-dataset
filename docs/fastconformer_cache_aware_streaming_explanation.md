# FastConformer Cache-Aware Streaming — Under the Hood

## File Index

| File | Content |
|---|---|
| `nemo/collections/asr/parts/submodules/subsampling.py` | `ConvSubsampling`, `calc_length()`, `get_sampling_frames()`, `get_streaming_cache_size()` |
| `nemo/collections/asr/modules/conformer_encoder.py` | `ConformerEncoder`, `setup_streaming_params()`, `forward()`, `forward_internal()`, `streaming_post_process()` |
| `nemo/collections/asr/parts/utils/streaming_utils.py` | `CacheAwareStreamingAudioBuffer`, `__iter__()` |
| `nemo/collections/asr/parts/mixins/streaming.py` | `cache_aware_stream_step()` (encoder-level orchestration) |
| `nemo/collections/asr/parts/mixins/mixins.py` | `conformer_stream_step()` (model-level wrapper + decoding) |

---

## 1. Subsampling Architecture (dw_striding, causal)

The encoder uses 2 stages of CausalConv2D (since `subsampling_factor=4`, and `log2(4)=2` stages).

**Source:** `subsampling.py:142-154` (init), `subsampling.py:300-320` (causal conv params)

Each stage:
- `kernel_size=3`, `stride=2`
- `_left_padding = kernel_size - 1 = 2` (causal: pad left only)
- `_right_padding = stride - 1 = 1`
- `_ceil_mode = False`

### calc_length

**Source:** `subsampling.py:566-576`

```python
def calc_length(lengths, all_paddings, kernel_size, stride, ceil_mode, repeat_num=1):
    add_pad = all_paddings - kernel_size
    for i in range(repeat_num):
        lengths = floor((lengths + add_pad) / stride) + 1
    return lengths
```

For causal dw_striding: `add_pad = (2+1) - 3 = 0`, `stride=2`, `ceil_mode=False`, `repeat_num=2`.

After 2 stages:
```
output = floor(floor(T/2) + 1 / 2) + 1
```

### Trace table

| Input T | Stage 1: `floor(T/2)+1` | Stage 2: `floor(S1/2)+1` | Encoder frames |
|---------|------------------------|------------------------|----------------|
| 1 | 1 | 1 | **1** |
| 2 | 2 | 2 | **2** |
| 3 | 2 | 2 | **2** |
| 4 | 3 | 2 | **2** |
| 5 | 3 | 2 | **2** |
| 6 | 4 | 3 | **3** |
| 7 | 4 | 3 | **3** |
| 8 | 5 | 3 | **3** |
| 9 | 5 | 3 | **3** |
| 10 | 6 | 4 | **4** |

Pattern: first output costs 1 input, each subsequent output costs ~4 inputs on average.

---

## 2. `sampling_frames = [1, 4]`

### What it is

**Source:** `subsampling.py:379-380`

```python
def get_sampling_frames(self):
    return [1, self.subsampling_factor]   # [1, 4]
```

Two values representing the **minimum input mel frames needed per output encoder frame**:

| Index | Value | Meaning |
|-------|-------|---------|
| `[0]` | **1** | Step 0: first output needs only 1 mel frame (causal conv left-pads zeros, giving a "free" first output) |
| `[1]` | **4** | Steps 1+: each output frame consumes `subsampling_factor` input mel frames on average |

### Why two values?

Step 0 has no cache. The causal conv's left padding is filled with zeros, so the first input position produces a valid (but zero-padded) output. This makes the first output "cheap" — only 1 real mel frame needed.

Steps 1+ have real cache frames from the previous step. There's no zero-padding bonus, so each output frame costs the full subsampling factor.

---

## 3. `pre_encode_cache_size = [0, 5]`

### What it is

**Source:** `subsampling.py:382-383`

```python
def get_streaming_cache_size(self):
    return [0, self.subsampling_factor + 1]   # [0, 5]
```

### What "pre-encode" is

``pre_encode`` is the **subsampling module** — a ``nn.Module`` attribute of the
encoder (``self.pre_encode``).  For ``dw_striding`` it consists of 2 causal
stride-2 ``Conv2D`` layers that reduce the mel frame rate from ~200 Hz
(10 ms stride) to ~50 Hz::

    mel frames (10ms)  →  causal conv stride-2 (layer 1)  →  causal conv stride-2 (layer 2)
    200 Hz              →  100 Hz                          →  50 Hz

It is **not** an optional preprocessing stage — it is a structural part of the
encoder.  The Conformer blocks that follow operate at the 50 Hz rate, so the
pre-encode / subsampling cannot be removed or bypassed.

#### Offline (cache=None): zero-padding

During a full-utterance forward pass the causal conv's left padding is simply
filled with zeros::

    causal conv input:  |0|0| actual mel frame 0 | actual mel frame 1 | ...
                         ↑──↑ kernel_size-1 = 2 zero-padded

This is safe because the entire utterance is available — the zero-padded
output for frame 0 is washed out by the attention context of the first
Conformer block.

#### Streaming (cache provided): real prior frames instead of zeros

When streaming, the ``CacheAwareStreamingAudioBuffer`` prepends
``pre_encode_cache_size[1] = 5`` **real mel frames** from the buffer instead
of zeros::

    buffer: ... |previous chunk|===current chunk===| ...
                    ↑─ 5 real frames ─↑
    conv input:    [frame-5][frame-4]...[frame-1] | actual mel frame 0 | ...

These are actual audio data from the prior chunk, not zeros.  This gives the
causal conv genuine left context, producing more accurate subsampled outputs
at the chunk boundary.  The 5 prepended frames produce 2 encoder frames after
subsampling (see `drop_extra_pre_encoded` below).

### Why `subsampling_factor + 1 = 5`?

The two causal convs have a combined receptive field. The number of cache frames needed is `subsampling_factor + 1 = 5` because:

```
5 input mel frames → stage1: floor(5/2)+1 = 3 → stage2: floor(3/2)+1 = 2 encoder frames
```

These 2 encoder frames are computed entirely from the cache (prior context). They overlap with the previous step's outputs and must be dropped later.

| Index | Value | Meaning |
|-------|-------|---------|
| `[0]` | **0** | Step 0: no prior context, zeros are padded by causal conv |
| `[1]` | **5** | Steps 1+: 5 real mel frames sliced from buffer before `buffer_idx` |

### How it's applied in `CacheAwareStreamingAudioBuffer.__iter__`

**Source:** `streaming_utils.py:1449-1496`

Step 0: `pre_encode_cache_size[0]=0` — no frames prepended.

Steps 1+: `pre_encode_cache_size[1]=5`:

```python
start_pre_encode_cache = buffer_idx - 5   # 5 frames before current position
cache_pre_encode = buffer[:, :, start_pre_encode_cache : buffer_idx]
audio_chunk = torch.cat((cache_pre_encode, audio_chunk), dim=-1)
```

```
Buffer: |--- previous chunk ---|=== current chunk ===| ...
                               ↑
                          buffer_idx = 49 (step 0)
                             101 (step 1)
        5 cache frames ----┘
```

---

## 4. `drop_extra_pre_encoded = 2`

### The formula

**Source:** `conformer_encoder.py:896-904`

```python
drop_extra_pre_encoded = 1 + (pre_encode_cache_size[1] - 1) // subsampling_factor
                       = 1 + (5 - 1) // 4
                       = 1 + 4 // 4
                       = 2
```

### The math

5 cache frames produce 2 encoder frames after subsampling (see section 3). These 2 frames are entirely from the cache — they overlap with the previous step. We drop them to avoid accumulating duplicate outputs.

### Where it's applied

**Source:** `conformer_encoder.py:547-550`

```python
if self.streaming_cfg.drop_extra_pre_encoded > 0 and cache_last_channel is not None:
    audio_signal = audio_signal[:, self.streaming_cfg.drop_extra_pre_encoded :, :]
    length = (length - self.streaming_cfg.drop_extra_pre_encoded).clamp(min=0)
```

### Visual

```
Step input: ┌───── 5 cache ──────┬───────────── 52 chunk ─────────────┐
            [X][X][O][O][O][O][O][O][O][O][O][O][O][O][O]
             ↑─↑ dropped
             computed from cache = redundant with previous step

15 subsampled frames → drop 2 → 13 ← valid_out_len
```

### Why not just pad zeros and avoid all this?

If we simply zero-padded the left side of the conv (like offline mode), the
first 2 encoder outputs would be computed from zeros and would be inaccurate
for real audio.  By prepending real prior mel frames we get accurate
subsampled values, then drop only the overlapping region.  The net result is
identical to the offline forward pass.

---

## 5. `chunk_size = [49, 52]`

### The formula

**Source:** `conformer_encoder.py:868-872`

```python
streaming_cfg.chunk_size = [
    sampling_frames[0] + self.subsampling_factor * lookahead_steps,   # 1 + 4*12 = 49
    sampling_frames[1] + self.subsampling_factor * lookahead_steps,   # 4 + 4*12 = 52
]
```

where `lookahead_steps = att_context_size[1] = 12` (from `chunked_limited` style).

### Why two values?

Step 0 uses `chunk_size[0]=49` because the first output costs only 1 mel frame (zero-padding bonus). Steps 1+ use `chunk_size[1]=52` because each output costs the full 4 mel frames.

Both converge to **13 encoder outputs** after their respective processing paths:

| | Step 0 (chunk=49, cache=0) | Steps 1+ (chunk=52, cache=5) |
|---|---|---|
| Total input | 49 | 57 |
| After subsampling | 13 | 15 |
| `drop_extra_pre_encoded` | 0 | 2 |
| **Final output** | **13** | **13** |

---

## 6. `shift_size = [49, 52]`

### The formula

**Source:** `conformer_encoder.py:876-882`

```python
streaming_cfg.shift_size = [
    sampling_frames[0] + sampling_frames[1] * (lookahead_steps - cache_drop_size),   # 1 + 4*12 = 49
    sampling_frames[1] + sampling_frames[1] * (lookahead_steps - cache_drop_size),   # 4 + 4*12 = 52
]
```

where `cache_drop_size = 0` for `chunked_limited` style.

Step 0 advances by 49 mel frames, steps 1+ advance by 52 mel frames = **520ms**.

---

## 7. `valid_out_len = 13`

### The formula

**Source:** `conformer_encoder.py:884-889`

```python
valid_out_len = (shift_size[1] - sampling_frames[1]) // subsampling_factor + 1
              = (52 - 4) // 4 + 1
              = 48 // 4 + 1
              = 12 + 1
              = 13
```

This is the number of **unique encoder frames** per step (520ms of audio).

### Where it's applied

**Source:** `conformer_encoder.py:506-508` (`streaming_post_process`)

```python
if self.streaming_cfg.valid_out_len > 0 and (not keep_all_outputs or self.att_context_style == "regular"):
    encoded = encoded[:, :, : self.streaming_cfg.valid_out_len]
    encoded_len = torch.clamp(encoded_len, max=self.streaming_cfg.valid_out_len)
```

---

## 8. End-to-End Streaming Step Comparison

### Step 0 (no prior cache)

```
Raw audio [0–520ms] + [520–1000ms] → 16000 samples
    ⬇ preprocessor (center=True STFT)
101 mel frames (chunk = first 49 used by buffer)
    ⬇ subsampling 2× causal stride-2
    ⬇ drop_extra_pre_encoded = 0
    ⬇ streaming_post_process (valid_out_len = 13)
13 encoder outputs for [0–520ms]
```

### Steps 1+ (with cache)

```
Raw audio [520–1040ms] + [1040–1520ms] → 16000 samples
    ⬇ preprocessor
101 mel frames (but buffer extracts only chunk + cache)
    ⬇ CacheAwareStreamingAudioBuffer prepends 5 cache frames
57 total mel frames
    ⬇ subsampling → 15 encoder frames
    ⬇ drop_extra_pre_encoded = 2 → 13
    ⬇ streaming_post_process (valid_out_len = 13)
13 encoder outputs for [520–1040ms]
```

### Comparison table

| | Step 0 (no cache) | Steps 1+ (with cache) |
|---|---|---|
| Chunk size | `chunk_size[0]=49` | `chunk_size[1]=52` |
| Pre-encode cache | 0 (zero-padded by conv) | `pre_encode_cache_size[1]=5` (real frames) |
| Total mel input | 49 | 57 |
| Stage 1 output | `floor(49/2)+1=25` | `floor(57/2)+1=29` |
| Stage 2 output | `floor(25/2)+1=13` | `floor(29/2)+1=15` |
| `drop_extra_pre_encoded` | 0 | 2 |
| `valid_out_len` clip | 13 | 13 |
| **Final encoder frames** | **13** | **13** |

---

## 9. Buffer Mechanics (CacheAwareStreamingAudioBuffer)

**Source:** `streaming_utils.py:1366-1504`

### Buffer state across 4 steps (3.16s of audio)

```
Total audio: chunk + 2×shift + lookahead = 8320 + 2×8320 + 7680 = 32640 samples
         ⬇ preprocessor (center=True; floor(32640/160)+1 = 205 mel frames)

Step 0: |← chunk_size[0]=49 →| buffer_idx=49
        [░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░]
         ↑ 13 outputs for audio [0–520ms]

Step 1: |← cache=5 →|← chunk_size[1]=52 →| buffer_idx=101 (49+52)
        [░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░]
                       ↑ 13 outputs for audio [520–1040ms]

Step 2: |← cache=5 →|← chunk_size[1]=52 →| buffer_idx=153 (101+52)
        [░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░]
                                       ↑ 13 outputs for audio [1040–1560ms]

Step 3: |← cache=5 →|← chunk_size[1]=52 →| buffer_idx=205 (= end)
        [░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░]
                                                       ↑ 13 outputs (last chunk)
```

---

## 10. The Orchestration Flow

### `cache_aware_stream_step` (encoder level)

**Source:** `streaming.py:41-75`

```python
def cache_aware_stream_step(self, processed_signal, ..., drop_extra_pre_encoded=None):
    if drop_extra_pre_encoded is not None:
        # Temporarily override the config
        self.streaming_cfg.drop_extra_pre_encoded = drop_extra_pre_encoded

    encoder_output = self(audio_signal, length, cache_last_channel, ...)
    # This calls forward() → forward_internal() → applies drop_extra_pre_encoded inside

    encoder_output = self.streaming_post_process(encoder_output, keep_all_outputs=keep_all_outputs)
    # This clips to valid_out_len

    # Restore original drop_extra_pre_encoded
```

### `conformer_stream_step` (model level)

**Source:** `mixins.py:587-723`

```python
def conformer_stream_step(self, processed_signal, ..., return_transcription=True):
    # 1. Call encoder.cache_aware_stream_step()
    encoded, encoded_len, cache_ch, cache_t, cache_len = self.encoder.cache_aware_stream_step(...)

    # 2. Decode
    log_probs = decoder(encoder_output=encoded)
    predictions = log_probs.argmax(dim=-1)

    # 3. Concatenate with previous predictions (for CTC decoding continuity)
    if previous_pred_out is not None:
        greedy_predictions = torch.cat((previous_pred_out, predictions), dim=-1)
    else:
        greedy_predictions = predictions

    # 4. Transcribe
    if return_transcription:
        transcribed = decoding.ctc_decoder_predictions_tensor(greedy_predictions, ...)

    return greedy_predictions, transcribed, cache_ch, cache_t, cache_len, best_hyp
```

---

## 11. Parameter Summary (from the test config)

| Parameter | Value | Source |
|-----------|-------|--------|
| `sample_rate` | 16000 Hz | preprocessor config |
| `window_stride` | 0.01s (10ms) | preprocessor config |
| `subsampling_factor` | 4 | encoder config |
| `att_context_style` | `chunked_limited` | encoder config |
| `att_context_size` | `[78, 12]` | encoder config |
| `lookahead_steps` | 12 | `att_context_size[1]` |
| `sampling_frames` | `[1, 4]` | `get_sampling_frames()` |
| `pre_encode_cache_size` | `[0, 5]` | `get_streaming_cache_size()` |
| `drop_extra_pre_encoded` | 2 | `1 + (5-1)//4` |
| `chunk_size` | `[49, 52]` (mel frames) | `[1+4×12, 4+4×12]` |
| `shift_size` | `[49, 52]` (mel frames) | `[1+4×12, 4+4×12]` |
| `valid_out_len` | 13 (encoder frames) | `(52-4)//4 + 1` |
| `chunk_duration` | 520ms | `52 × 10ms` |
| `lookahead_duration` | 480ms | `12 × subsampling × 10ms` |
| `step_latency` | 520ms | equals chunk duration |

---

## 12. Key Equations Cheat Sheet

| Equation | Value |
|----------|-------|
| `sampling_frames = [1, subsampling_factor]` | `[1, 4]` |
| `pre_encode_cache_size = [0, subsampling_factor + 1]` | `[0, 5]` |
| `drop_extra_pre_encoded = 1 + (cache_size - 1) // subsampling_factor` | `2` |
| `chunk_size[N] = sampling_frames[N] + subsampling_factor × lookahead_steps` | `[49, 52]` |
| `shift_size[1] = sampling_frames[1] × (1 + lookahead_steps - cache_drop_size)` | `52` |
| `valid_out_len = (shift_size[1] - sampling_frames[1]) // subsampling_factor + 1` | `13` |
| `calc_length(T) = floor(floor(T/2)+1 / 2) + 1` | (two causal stride-2 stages) |
