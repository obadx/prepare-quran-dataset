# المعلم القرآني — LiteRT Web (streaming)

A fully on-device browser demo for Quran recitation:

1. **FastConformer streaming (int8)** runs in the browser with LiteRT.js.
   Raw mic PCM is processed chunk-by-chunk by the fp32 feature processor,
   the ASR model keeps its attention/convolution caches between chunks, and
   a greedy CTC decoder emits phonemes **while you recite**.
2. **quran-transcript 0.7.2** runs in the browser through Pyodide. The final
   phoneme string is fuzzy-searched against the whole-Quran phoneme index.
3. The best match is rendered as the **exact matched Uthmani segment** with
   error spans highlighted in red and clickable Tajweed rule spans in blue
   (CSS Custom Highlight API). The report below the verse explains each
   error, and the other search results are listed underneath. Error cards are
   sorted by Uthmani position; clicking a card highlights and scrolls to its
   span in the verse.
4. **All processing stays on the device.** Audio is never uploaded. The
   public model files are fetched once and cached in OPFS.
5. The interface is **Arabic/English**, defaults to the browser language, and
   remembers the user's choice. Quran text and phonemes always stay RTL. A
   visible note above the mic explains the correct start/stop and one-stop
   conditions for the correction feature.

There is **no offline model** in this frontend. The exported LiteRT files are
full streaming graphs; "offline" is simply the same graph run over chunks.

## Run

```bash
# from the repository root
uv run serve_litert_web.py          # http://127.0.0.1:8765/
# local-only:
uv run serve_litert_web.py --host 127.0.0.1
```

The server sends `Cross-Origin-Opener-Policy` and
`Cross-Origin-Embedder-Policy: credentialless` so `SharedArrayBuffer` and
threaded WASM are available. The LiteRT WASM runtime is vendored under
`vendor/litert/` because browsers refuse to create a worker from a
cross-origin CDN script; that is what makes the threaded path work. The
default is 4 threads. If the browser cannot use threads, the app falls back to
one thread automatically and reports the reason in the Diagnostics panel.

The microphone needs a secure context (`https://` or `localhost`). On a LAN
address over plain HTTP the browser blocks `getUserMedia`; model download and
search still work, but recording does not.

## Hugging Face Space

The demo is also published as a free Hugging Face Static Space:

```text
https://huggingface.co/spaces/obadx/muaalem-fastconformer-base-v1-demo
https://obadx-muaalem-fastconformer-base-v1-demo.static.hf.space
```

The Space uses a prebuilt static upload because HF Static Spaces with build
commands currently require build credits. The sync tool lives in
`quran-muaalem/web/tools/sync_hf_space.py`.

## GitHub Pages

The demo is published by the `quran-muaalem` repository at:

```text
https://obadx.github.io/quran-muaalem/
```

The `quran-muaalem` Pages workflow deploys only the static `web/` directory.
The VitePress docs source is kept in `quran-muaalem/docs/`, but it is no longer
deployed.

After changing the frontend, sync it into the Pages directory:

```bash
uv run frontend/litert-web/sync_to_quran_muaalem.py
```

Then commit and push both repositories. The sync preserves
`quran-muaalem/web/README.md` and `web/tools/` (the quran-transcript updater).
GitHub Pages cannot set custom `COOP`/`COEP` headers, so the app includes
`coi-serviceworker.js`; it enables `crossOriginIsolated` on first visit and
preserves the threaded model path.
The worker is configured with `coepDegrade: false` so Safari does not switch
to `require-corp` and block the Pyodide CDN. Without the worker the app still
works in single-thread mode.

The first visit follows the browser language (Arabic browsers get Arabic,
others get English); the header toggle switches language and is remembered in
`localStorage`. The Arabic AI advisory remains visible in English mode as
required by the QML license.

## Model

Public repository:
[`obadx/muaalem-fastconformer-base-v1`](https://huggingface.co/obadx/muaalem-fastconformer-base-v1)

| File | Size | Role |
|---|---:|---|
| `fastconformer_streaming_processor_f32.tflite` | ~1.2 MB | raw 16 kHz PCM chunk → 80-bin log-mel |
| `fastconformer_streaming_int8.tflite` | ~120 MB | mel + caches → phoneme logits + new caches |

Threading:

- ASR model: **4 LiteRT/WASM threads** by default
- feature processor: **1 thread**
- decoding: **greedy CTC** (argmax, collapse repeats, drop PAD/EOS)

Streaming geometry used by `inference.js`:

- processor chunk: 8,560 samples + 120 front pad = 8,680 samples
- processor output: 55 mel frames, keep 52 middle frames
- advance: 8,320 samples
- first ASR chunk: 8 zero frames + 49 real frames
- steady state: 5-frame overlap + 52 new frames
- ASR input: 57 mel frames; output: 13 encoder frames per step
- attention/convolution caches are kept between steps

The model was trained and validated on the **phonemes** CTC head only. The
other ten heads are still present in the exported graph but are not part of
this release.

## quran-transcript assets

`data/` is generated from the `../quran-transcript` checkout (currently
0.7.2):

```bash
uv run frontend/litert-web/build_web_assets.py
```

For the deployed quran-muaalem site, the self-contained updater lives in
`quran-muaalem/web/tools/update_quran_transcript.py`; see
`quran-muaalem/web/README.md`. It downloads and SHA-verifies the PyPI wheel,
relaxes its Pyodide metadata, updates the JS version, and regenerates the
Moshaf schema. The sync script preserves those files.

Regression checks for the bridge and streaming geometry:

```bash
uv run pytest -q frontend/litert-web/tests/test_frontend_bridge.py
```

This rebuilds the pure-Python browser wheel, vendors the Pyodide-compatible
dependencies, copies the Quran fonts, and writes `data/moshaf_schema.json`.
The pure-Python `Levenshtein.py` shim is loaded into Pyodide at boot because
the C extension is unavailable there.

## Files

| Path | Purpose |
|---|---|
| `index.html`, `app.css`, `app.js` | bilingual mic-centered UI, live phonemes, report-style error display |
| `i18n.js` | Arabic/English strings, language detection/persistence, sura names |
| `coi-serviceworker.js` | COOP/COEP shim for GitHub Pages (threaded WASM) |
| `sync_to_quran_muaalem.py` | copy the static demo into `quran-muaalem/web/` |
| `audio.js`, `pcm-worklet.js` | raw 16 kHz PCM capture from the mic / decode uploaded files |
| `inference.js` | LiteRT.js download/cache/compile + `StreamingRecognizer` |
| `quran.js` | Pyodide bridge: `PhoneticSearch`, `quran_phonetizer`, `explain_error` |
| `data/` | vendored wheels, vocab, Moshaf schema, Levenshtein shim |
| `vendor/litert/` | LiteRT.js 2.6.0 WASM runtime (threaded + fallbacks) |
| `fonts/` | me_quran Uthmani font |
| `build_web_assets.py` | regenerate the vendored wheels/schema/fonts |

## License

The model artifacts are released under the **Quran Muaalem License (QML)
v1** (Apache 2.0 plus additional conditions). Commercial use is allowed; the
additional conditions cannot be removed. See the model repository's
[`LICENSE`](https://huggingface.co/obadx/muaalem-fastconformer-base-v1/blob/main/LICENSE)
and
[`NOTICE`](https://huggingface.co/obadx/muaalem-fastconformer-base-v1/blob/main/NOTICE).

The UI shows the AI advisory notice in Arabic and English. This app is an aid,
not a substitute for a qualified Quran teacher.

## Notes / limits

- The int8 model is a dynamic-int8 streaming graph; its `pre_encode`
  subsampling front-end stays fp32. The feature processor is fp32.
- Recording is raw PCM: echo cancellation, noise suppression, AGC and lossy
  codecs are disabled. The live path uses a stateful 16 kHz resampler when the
  browser does not honour the requested context rate.
- iOS Safari does not currently support relaxed SIMD, which LiteRT.js requires
  for threaded WASM. iPhones therefore run in single-thread mode; Android
  Chrome can use the 4-thread path. The Diagnostics panel reports the exact
  fallback reason.
- The Diagnostics panel under settings shows cross-origin isolation, thread
  capabilities, service-worker state, microphone sample rate, capture mode,
  peak/RMS, and resampling status.
- For correction, start at a correct point and stop at a valid stop. Use no
  more than one stop within the same segment; the correction feature operates
  on one segment. Live correction while reciting is planned for the future,
  in shaa Allah.
- The first run downloads about 120 MB and writes the files to OPFS. Later
  loads read from local storage. The advanced settings panel can clear the
  cache.
- The browser support target is a current Chromium-based browser with
  WebAssembly threads and relaxed SIMD. Other browsers fall back to
  single-threaded WASM where possible; Safari/Firefox may lack the CSS
  Custom Highlight API, in which case the error cards still show the details
  without in-verse highlighting.
- The UI shows the QML v1 AI advisory notice in Arabic (and English) and keeps
  it visible; this is an aid, not a substitute for a qualified Quran teacher.
