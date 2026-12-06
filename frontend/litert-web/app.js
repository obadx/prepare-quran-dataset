import {
  initModel,
  createRecognizer,
  getModelCacheInfo,
  clearModelCache,
} from "./inference.js";
import {
  initQuran,
  quranSearch,
  quranExplain,
  quranMoshafSchema,
  quranMoshafDefaults,
} from "./quran.js";
import { MicRecorder, fileToPcm, pcmToWavBlob } from "./audio.js";

const $ = (id) => document.getElementById(id);
const SETTINGS_KEY = "moshaf_settings";
const ERROR_TYPE_AR = { normal: "عادي", tajweed: "تجويد", tashkeel: "حركات" };
const SPEECH_TYPE_AR = { replace: "استبدال", delete: "حذف", insert: "إضافة" };
const TASHKEEL_AR = {
  fatha: "فتحة",
  dama: "ضمة",
  kasra: "كسرة",
  skoon: "سكون",
};
const BASIC_FIELDS = [
  "rewaya",
  "recitation_speed",
  "madd_monfasel_len",
  "madd_mottasel_len",
  "madd_mottasel_waqf",
  "madd_aared_len",
  "madd_alleen_len",
  "tasheel_or_madd",
  "meem_mokhfah",
  "ghonna_lam_and_raa",
];

const state = {
  modelReady: false,
  quranReady: false,
  recording: false,
  searching: false,
  loading: false,
  processing: false,
  fileBusy: false,
  modelInfo: null,
  recorder: null,
  recorderPromise: null,
  recognizer: null,
  audio: null,
  phonemesText: "",
  results: [],
  selected: 0,
  moshafSchema: null,
  moshafDefaults: {},
  raf: null,
  playbackUrl: null,
};

const arabize = (map, value) => map[value] || value;
const setStatus = (id, text) => {
  const el = $(id);
  if (el) el.textContent = text;
};
const setDisabled = (id, value) => {
  const el = $(id);
  if (el) el.disabled = value;
};

function downloadProgress(got, total) {
  const el = $("dlProgress");
  el.hidden = false;
  el.value = total ? Math.round((got / total) * 100) : 0;
}

function enableMic() {
  const ready = state.modelReady && state.quranReady;
  const busy = state.loading || state.processing || state.fileBusy;
  setDisabled("micBtn", !ready || state.recording || busy);
  setDisabled("stopBtn", !state.recording);
  $("stopBtn").hidden = !state.recording;
}

function setLivePhonemes(text) {
  state.phonemesText = text || "";
  $("livePhonemes").textContent = state.phonemesText;
}

function isMicAllowed() {
  return (
    window.isSecureContext ||
    ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname)
  );
}

// ------------------------------------------------------------- boot warnings
(function initWarnings() {
  const msgs = [];
  if (!isMicAllowed()) {
    msgs.push(
      "الميكروفون يتطلب HTTPS أو localhost — افتح الصفحة عبر HTTPS أو على localhost."
    );
  }
  const mobile = /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent);
  if (mobile || (navigator.deviceMemory && navigator.deviceMemory < 4)) {
    msgs.push(
      "تنبيه: نموذج int8 حجمه ~120MB. إن فشل التحميل أو التشغيل فقد لا تكفي ذاكرة الجهاز."
    );
  }
  if (msgs.length) {
    $("mobileWarn").hidden = false;
    $("mobileWarn").textContent = msgs.join(" — ");
  }
  if (!window.isSecureContext && isMicAllowed()) {
    console.info("Secure context is available through localhost.");
  }
})();

// ------------------------------------------------------------- model cache
async function updateCacheInfo() {
  const info = await getModelCacheInfo();
  const el = $("cacheInfo");
  if (!el) return;
  if (info.entries) {
    el.textContent = `الملفات المحفوظة: ${info.entries} ملف (~${(
      info.bytes / 1e6
    ).toFixed(0)}MB)`;
    $("clearCacheBtn").hidden = false;
  } else {
    el.textContent = "لا توجد ملفات محفوظة — سيُنزَّل النموذج في المرة الأولى.";
    $("clearCacheBtn").hidden = true;
  }
}

$("clearCacheBtn").addEventListener("click", async () => {
  await clearModelCache();
  await updateCacheInfo();
  setStatus("liveStatus", "تم حذف الملفات المحفوظة.");
});

updateCacheInfo();

// ------------------------------------------------------------- settings form
async function loadMoshafSchema() {
  try {
    const resp = await fetch("data/moshaf_schema.json");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    state.moshafSchema = data.schema;
    state.moshafDefaults = data.defaults || {};
    buildMoshafForm();
  } catch (err) {
    console.warn("moshaf schema unavailable:", err);
    $("moshafForm").textContent = "تعذّر تحميل إعدادات القراءة.";
  }
}

function fieldChoices(prop) {
  if (prop.enum) return { values: prop.enum, nullable: false };
  if (Array.isArray(prop.anyOf)) {
    const values = [];
    let nullable = false;
    for (const alt of prop.anyOf) {
      if (alt.type === "null") nullable = true;
      else if (alt.enum) values.push(...alt.enum);
      else if (alt.const !== undefined) values.push(alt.const);
    }
    if (values.length) return { values, nullable };
  }
  if (prop.const !== undefined) return { values: [prop.const], nullable: false };
  return null;
}

function saveMoshafForm() {
  const values = {};
  document.querySelectorAll("#moshafForm [data-field]").forEach((el) => {
    let v = el.value;
    if (v === "__null__") {
      values[el.dataset.field] = null;
      return;
    }
    if (/^-?\d+$/.test(v)) v = Number(v);
    values[el.dataset.field] = v;
  });
  localStorage.setItem(SETTINGS_KEY, JSON.stringify(values));
}

function getMoshafSettings() {
  try {
    return JSON.parse(localStorage.getItem(SETTINGS_KEY) || "{}");
  } catch {
    return {};
  }
}

function makeMoshafGroup(props, keys, title) {
  const group = document.createElement("div");
  group.className = "moshaf-group";
  if (title) {
    const h = document.createElement("div");
    h.className = "moshaf-group-title";
    h.textContent = title;
    group.appendChild(h);
  }
  const saved = getMoshafSettings();
  for (const key of keys) {
    const prop = props[key];
    if (!prop) continue;
    const row = document.createElement("label");
    row.className = "moshaf-row";
    const name = document.createElement("span");
    name.className = "moshaf-name";
    name.textContent = prop.field_arabic_name || prop.title || key;
    if (prop.description) name.title = prop.description;
    row.appendChild(name);

    const choices = fieldChoices(prop);
    let input;
    if (choices) {
      input = document.createElement("select");
      if (choices.nullable) {
        const opt = document.createElement("option");
        opt.value = "__null__";
        opt.textContent = "تلقائي";
        input.appendChild(opt);
      }
      for (const value of choices.values) {
        const opt = document.createElement("option");
        opt.value = String(value);
        opt.textContent = String(value);
        input.appendChild(opt);
      }
      const current =
        key in saved
          ? saved[key]
          : prop.default !== undefined
          ? prop.default
          : state.moshafDefaults[key];
      input.value =
        current === null || current === undefined ? "__null__" : String(current);
      if (input.value === "") {
        const opt = document.createElement("option");
        opt.value = String(prop.default);
        opt.textContent = String(prop.default);
        input.insertBefore(opt, input.firstChild);
        input.value = String(prop.default);
      }
    } else {
      input = document.createElement("input");
      input.type = "text";
      const current =
        key in saved
          ? saved[key]
          : prop.default !== undefined
          ? prop.default
          : state.moshafDefaults[key];
      input.value = current === undefined || current === null ? "" : String(current);
    }
    input.dataset.field = key;
    input.className = "moshaf-input";
    input.addEventListener("change", saveMoshafForm);
    row.appendChild(input);
    group.appendChild(row);
  }
  return group;
}

function buildMoshafForm() {
  const schema = state.moshafSchema;
  if (!schema) return;
  const props = schema.properties || {};
  const form = $("moshafForm");
  form.replaceChildren();
  form.appendChild(makeMoshafGroup(props, BASIC_FIELDS, "أساسي"));
  const advancedKeys = Object.keys(props).filter((k) => !BASIC_FIELDS.includes(k));
  if (advancedKeys.length) {
    const details = document.createElement("details");
    details.className = "moshaf-advanced";
    const summary = document.createElement("summary");
    summary.textContent = `متقدم (${advancedKeys.length} حقلاً)`;
    details.appendChild(summary);
    details.appendChild(makeMoshafGroup(props, advancedKeys, ""));
    form.appendChild(details);
  }
}

$("resetMoshafBtn").addEventListener("click", () => {
  localStorage.removeItem(SETTINGS_KEY);
  buildMoshafForm();
});

$("errRatio").addEventListener("input", () => {
  $("errRatioVal").textContent = Number($("errRatio").value).toFixed(2);
});

loadMoshafSchema();

// ------------------------------------------------------------- model loading
async function boot() {
  state.loading = true;
  enableMic();

  const modelPromise = initModel(
    (text) => setStatus("modelStatus", text),
    downloadProgress
  )
    .then((info) => {
      state.modelReady = true;
      state.modelInfo = info;
      setStatus(
        "modelStatus",
        `النموذج int8 جاهز — النموذج ${info.modelThreads} خيوط · المعالج ${info.processorThreads}`
      );
      $("dlProgress").hidden = true;
      if (!info.threads) {
        setStatus(
          "liveStatus",
          "تنبيه: SharedArrayBuffer غير متاح، لذلك يعمل النموذج بخيط واحد."
        );
      }
    })
    .catch((err) => {
      console.error(err);
      setStatus("modelStatus", "فشل تحميل النموذج: " + String(err));
    });

  const quranPromise = initQuran((text) => setStatus("quranStatus", text))
    .then(() => {
      state.quranReady = true;
      setStatus("quranStatus", "البحث والتصحيح جاهزان (quran-transcript 0.7.1)");
      if (!state.moshafSchema) {
        state.moshafSchema = quranMoshafSchema();
        state.moshafDefaults = quranMoshafDefaults();
        buildMoshafForm();
      }
    })
    .catch((err) => {
      console.error(err);
      setStatus("quranStatus", "فشل تحميل quran-transcript: " + String(err));
    });

  await Promise.allSettled([modelPromise, quranPromise]);
  state.loading = false;
  if (navigator.storage && navigator.storage.persist) {
    navigator.storage.persist().catch(() => {});
  }
  await updateCacheInfo();
  enableMic();
}

// ------------------------------------------------------------- live waveform
function startWave(analyser) {
  const canvas = $("liveWave");
  canvas.hidden = false;
  const ctx = canvas.getContext("2d");
  const data = new Uint8Array(analyser.fftSize);
  const draw = () => {
    if (!state.recording) return;
    analyser.getByteTimeDomainData(data);
    const w = canvas.clientWidth || 600;
    const h = canvas.clientHeight || 80;
    if (canvas.width !== w) canvas.width = w;
    if (canvas.height !== h) canvas.height = h;
    ctx.clearRect(0, 0, w, h);
    ctx.strokeStyle = "#0f766e";
    ctx.lineWidth = 2;
    ctx.beginPath();
    const step = w / data.length;
    let peak = 0;
    for (let i = 0; i < data.length; i++) {
      const v = (data[i] - 128) / 128;
      const x = i * step;
      const y = h / 2 + v * (h / 2 - 2);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
      peak = Math.max(peak, Math.abs(v));
    }
    ctx.stroke();
    setStatus(
      "liveStatus",
      state.recording ? `يستمع… (المستوى ${(peak * 100).toFixed(0)}%)` : ""
    );
    state.raf = requestAnimationFrame(draw);
  };
  state.raf = requestAnimationFrame(draw);
}

function stopWave() {
  if (state.raf) cancelAnimationFrame(state.raf);
  state.raf = null;
  $("liveWave").hidden = true;
}

function renderPlayback(audio) {
  const el = $("playback");
  if (state.playbackUrl) URL.revokeObjectURL(state.playbackUrl);
  state.playbackUrl = URL.createObjectURL(pcmToWavBlob(audio.wav, audio.trueLen));
  el.src = state.playbackUrl;
  el.hidden = false;
}

// ------------------------------------------------------------- recording
async function startRecording() {
  if (
    state.recording ||
    state.processing ||
    state.fileBusy ||
    !state.modelReady ||
    !state.quranReady
  ) {
    return;
  }
  if (!isMicAllowed()) {
    setStatus("liveStatus", "الميكروفون يتطلب HTTPS أو localhost.");
    return;
  }
  state.recording = true;
  state.results = [];
  state.selected = 0;
  $("resultSection").hidden = true;
  $("othersSection").hidden = true;
  $("searchStatus").textContent = "";
  setLivePhonemes("");
  setStatus("liveStatus", "جارٍ فتح الميكروفون…");
  enableMic();

  state.recognizer = createRecognizer({
    onPhonemes: (text) => setLivePhonemes(text),
    onStatus: (text) => setStatus("liveStatus", text),
  });
  state.recorder = new MicRecorder();
  state.recorderPromise = state.recorder
    .start(
      (analyser) => startWave(analyser),
      (chunk) => state.recognizer.feed(chunk)
    )
    .catch((err) => {
      console.error(err);
      state.recording = false;
      state.recognizer = null;
      $("micBtn").classList.remove("recording");
      stopWave();
      setStatus("liveStatus", "تعذّر فتح الميكروفون: " + String(err));
      enableMic();
      return null;
    });
  $("micBtn").classList.add("recording");
}

async function stopRecording() {
  if (!state.recording) return;
  state.recording = false;
  state.processing = true;
  $("micBtn").classList.remove("recording");
  enableMic();
  setStatus("liveStatus", "إنهاء المعالجة…");
  stopWave();
  if (state.recorder) state.recorder.stop();

  try {
    await state.recorderPromise;
    const result = await state.recognizer.flush();
    state.audio = result;
    renderPlayback(result);
    setLivePhonemes(result.phonemesText);
    setStatus("liveStatus", "تم التعرف — راجع النتيجة أدناه.");
    await runSearch(result.phonemesText);
  } catch (err) {
    console.error(err);
    setStatus("liveStatus", "خطأ أثناء المعالجة: " + String(err));
  } finally {
    state.recorder = null;
    state.recorderPromise = null;
    state.recognizer = null;
    state.processing = false;
    enableMic();
  }
}

$("micBtn").addEventListener("click", startRecording);
$("stopBtn").addEventListener("click", stopRecording);

$("fileInput").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file || state.recording || state.processing || state.fileBusy) return;
  state.fileBusy = true;
  enableMic();
  try {
    state.results = [];
    state.selected = 0;
    $("resultSection").hidden = true;
    $("othersSection").hidden = true;
    $("searchStatus").textContent = "";
    setLivePhonemes("");
    setStatus("liveStatus", "فك ترميز الملف…");
    const audio = await fileToPcm(file);
    state.audio = { ...audio, trueLen: audio.wav.length };
    renderPlayback(state.audio);
    setStatus("liveStatus", "جارٍ التعرف على الفونيمات…");
    state.recognizer = createRecognizer({
      onPhonemes: setLivePhonemes,
    });
    const chunk = 1600;
    for (let offset = 0; offset < audio.wav.length; offset += chunk) {
      await state.recognizer.feed(audio.wav.subarray(offset, offset + chunk));
    }
    const result = await state.recognizer.flush();
    state.audio = result;
    setLivePhonemes(result.phonemesText);
    setStatus("liveStatus", "تم التعرف — راجع النتيجة أدناه.");
    await runSearch(result.phonemesText);
  } catch (err) {
    console.error(err);
    setStatus("liveStatus", "خطأ في الملف: " + String(err));
  } finally {
    state.fileBusy = false;
    state.recognizer = null;
    event.target.value = "";
    enableMic();
  }
});

// ------------------------------------------------------------- search
function refLabel(result) {
  const same = result.end[0] === result.start[0];
  const start = `سورة ${result.sura_name} (${result.start[0]}) : ${result.start[1]}`;
  const end = same
    ? `${result.end[1]}`
    : `سورة ${result.end_sura_name} (${result.end[0]}) : ${result.end[1]}`;
  return `${start} ← ${end}`;
}

async function runSearch(phonemesText) {
  if (state.searching) return;
  if (!phonemesText.trim()) {
    setStatus("searchStatus", "لم يُسمع نص كافٍ — أعد التسجيل بميكروفون قريب.");
    return;
  }
  state.searching = true;
  setStatus("searchStatus", "جارٍ البحث في القرآن…");
  try {
    const ratio = Number($("errRatio").value);
    const out = quranSearch(phonemesText, ratio);
    state.results = out.results || [];
    if (!state.results.length) {
      $("resultSection").hidden = true;
      $("othersSection").hidden = true;
      setStatus("searchStatus", "لا توجد نتائج — جرّب رفع نسبة الأخطاء.");
      return;
    }
    renderResults();
    selectResult(0);
  } catch (err) {
    console.error(err);
    setStatus("searchStatus", "خطأ في البحث: " + String(err));
  } finally {
    state.searching = false;
  }
}

function renderResults() {
  const container = $("otherResults");
  container.replaceChildren();
  if (state.results.length < 2) {
    $("othersSection").hidden = true;
    return;
  }
  $("othersSection").hidden = false;
  state.results.forEach((result, index) => {
    const item = document.createElement("div");
    item.className = "result-item";
    item.dataset.index = index;
    const ref = document.createElement("div");
    ref.className = "ref";
    ref.textContent = refLabel(result);
    const text = document.createElement("div");
    text.className = "txt";
    text.textContent =
      result.uthmani.slice(0, 100) + (result.uthmani.length > 100 ? "…" : "");
    item.append(ref, text);
    item.addEventListener("click", () => selectResult(index));
    container.appendChild(item);
  });
}

function selectResult(index) {
  const result = state.results[index];
  if (!result) return;
  state.selected = index;
  document.querySelectorAll(".result-item").forEach((item) => {
    item.classList.toggle("active", Number(item.dataset.index) === index);
  });

  try {
    const explanation = quranExplain(
      result.start[0],
      result.start[1],
      state.phonemesText,
      {
        snippet: result.uthmani,
        endSura: result.end[0],
        endAya: result.end[1],
        wordStart: result.start[2],
        wordEnd: result.end[2],
        settings: getMoshafSettings(),
      }
    );

    $("resultSection").hidden = false;
    $("bestTitle").textContent = `نتيجة ${index + 1} من ${state.results.length}`;
    $("bestMeta").textContent = refLabel(result);
    renderAya(explanation);
    setStatus("searchStatus", "");
  } catch (err) {
    console.error(err);
    setStatus("searchStatus", "خطأ في التصحيح: " + String(err));
  }
}

// ------------------------------------------------------------- report render
function clearHighlights() {
  if (window.CSS && CSS.highlights) {
    CSS.highlights.delete("rt-error");
    CSS.highlights.delete("rt-rule");
  }
}

function makeRange(textNode, start, end) {
  const length = textNode.length;
  const s = Math.max(0, Math.min(start, length));
  const e = Math.max(s, Math.min(end, length));
  if (s === e) return null;
  const range = document.createRange();
  range.setStart(textNode, s);
  range.setEnd(textNode, e);
  return range;
}

function ruleChip(rule) {
  const chip = document.createElement("button");
  chip.type = "button";
  chip.className = "chip";
  chip.textContent = rule.name_ar || rule.name_en || rule.type;
  if (rule.start !== undefined && rule.end !== undefined) {
    chip.dataset.start = rule.start;
    chip.dataset.end = rule.end;
    chip.classList.add("chip-click");
  }
  return chip;
}

function renderAya(explanation) {
  const uthmani = explanation.uthmani;
  const container = $("bestAya");
  container.replaceChildren();
  clearHighlights();

  const textNode = document.createTextNode(uthmani);
  container.appendChild(textNode);

  const supportsHighlights = !!(
    window.CSS &&
    CSS.highlights &&
    typeof window.Highlight === "function"
  );
  $("hlWarning").hidden = supportsHighlights;

  if (supportsHighlights) {
    const errorHighlight = new Highlight();
    for (const error of explanation.errors) {
      const range = makeRange(textNode, error.uthmani_pos[0], error.uthmani_pos[1]);
      if (range) errorHighlight.add(range);
    }
    if (explanation.errors.length) CSS.highlights.set("rt-error", errorHighlight);
  }

  const full = $("fullAya");
  const fullLabel = $("fullAyaLabel");
  if (explanation.full_uthmani && explanation.full_uthmani !== uthmani) {
    full.hidden = false;
    fullLabel.hidden = false;
    full.textContent = explanation.full_uthmani;
  } else {
    full.hidden = true;
    fullLabel.hidden = true;
  }

  const panel = $("bestExplain");
  panel.replaceChildren();
  if (!explanation.errors.length) {
    const ok = document.createElement("div");
    ok.className = "no-errors";
    ok.textContent = "لا توجد أخطاء وفق المحاذاة الحالية.";
    panel.appendChild(ok);
    return;
  }

  explanation.errors.forEach((error, index) => {
    const card = document.createElement("div");
    card.className = `err-card type-${error.error_type}`;

    const head = document.createElement("div");
    head.className = "err-head";
    const num = document.createElement("span");
    num.className = "err-num";
    num.textContent = String(index + 1);
    const type = document.createElement("span");
    type.className = "badge badge-type";
    type.textContent = arabize(ERROR_TYPE_AR, error.error_type);
    const op = document.createElement("span");
    op.className = "badge badge-op";
    op.textContent = arabize(SPEECH_TYPE_AR, error.speech_error_type);
    head.append(num, type, op);
    card.appendChild(head);

    const loc = document.createElement("div");
    loc.className = "line loc";
    loc.appendChild(document.createTextNode("الموضع: "));
    const snippet = uthmani.slice(error.uthmani_pos[0], error.uthmani_pos[1]);
    const code = document.createElement("span");
    code.className = "uth-snippet";
    code.textContent = snippet || "—";
    loc.appendChild(code);
    card.appendChild(loc);

    if (error.error_type === "normal") {
      const line = document.createElement("div");
      line.className = "line";
      if (error.speech_error_type === "replace") {
        line.textContent = `المتوقع: ${error.expected_names} — المسموع: ${error.predicted_names}`;
      } else if (error.speech_error_type === "insert") {
        line.textContent = `أُضيف: ${error.predicted_names}`;
      } else {
        line.textContent = `حُذف: ${error.expected_names}`;
      }
      card.appendChild(line);
    } else if (error.error_type === "tashkeel") {
      const line = document.createElement("div");
      line.className = "line";
      const expected = arabize(TASHKEEL_AR, error.expected_tashkeel) || "—";
      const heard = arabize(TASHKEEL_AR, error.predicted_tashkeel) || "—";
      line.textContent = `الحركة الصحيحة: ${expected} — المسموعة: ${heard}`;
      card.appendChild(line);
    }

    if (error.error_type !== "normal") {
      const ruleSections = [
        ["القواعد المرجعية", error.ref_rules],
        ["أُضيفت", error.inserted_rules],
        ["استُبدلت", error.replaced_rules],
        ["فُقدت", error.missing_rules],
      ];
      for (const [label, rules] of ruleSections) {
        if (!rules || !rules.length) continue;
        const line = document.createElement("div");
        line.className = "line";
        line.appendChild(document.createTextNode(label + ": "));
        for (const rule of rules) {
          const chip = ruleChip(rule);
          if (chip.dataset.start !== undefined && supportsHighlights) {
            chip.addEventListener("click", () => {
              if (chip.classList.contains("active")) {
                CSS.highlights.delete("rt-rule");
                chip.classList.remove("active");
                return;
              }
              const range = makeRange(
                textNode,
                Number(chip.dataset.start),
                Number(chip.dataset.end)
              );
              const highlight = new Highlight();
              if (range) highlight.add(range);
              CSS.highlights.set("rt-rule", highlight);
              document.querySelectorAll("button.chip.active").forEach((el) => {
                el.classList.remove("active");
              });
              chip.classList.add("active");
            });
          }
          line.appendChild(chip);
          line.appendChild(document.createTextNode(" "));
        }
        card.appendChild(line);
      }
    }

    if (error.expected_len !== -1) {
      const count = document.createElement("div");
      count.className = "line count";
      count.textContent = `تغيّر العدد: المتوقع ${error.expected_len} — المسموع ${error.predicted_len}`;
      card.appendChild(count);
    }

    panel.appendChild(card);
  });
}

// ------------------------------------------------------------- boot
boot();
