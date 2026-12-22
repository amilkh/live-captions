const micButton       = document.getElementById("micButton");
const micDeviceSelect = document.getElementById("micDevice");
const scanMicsButton  = document.getElementById("scanMics");
const transcript      = document.getElementById("transcript");
const languageSelect  = document.getElementById("language");
const targetLangSelect = document.getElementById("targetLang");
const hintDirection   = document.getElementById("hint-direction");
const viewLink        = document.getElementById("viewLink");
const qrToggle        = document.getElementById("qrToggle");
const qrPopup         = document.getElementById("qrPopup");
const qrUrl           = document.getElementById("qrUrl");

const LANG_LABELS = { ja: "JA", en: "EN", zh: "ZH" };
const TARGET_LABELS = { en: "EN", ja: "JP", zh: "ZH" };

function updateHint() {
  if (!hintDirection) return;
  const src = LANG_LABELS[languageSelect.value] || languageSelect.value.toUpperCase();
  const tgt = TARGET_LABELS[targetLangSelect.value] || targetLangSelect.value.toUpperCase();
  hintDirection.textContent = `${src} → ${tgt} translation`;
}

// When source language changes, auto-set a sensible translation target
// (EN→JP for English guest, JA→EN for normal lecture). ZH is never auto-set.
function syncTargetToSource(srcLang) {
  if (srcLang === "en") targetLangSelect.value = "ja";
  else if (srcLang === "ja") targetLangSelect.value = "en";
  updateHint();
}

// ?view  → read-only viewer (audience)
const isViewer = new URLSearchParams(location.search).has("view");

// Presenter token from the page URL, sent with /ws and the presenter API calls
const PRESENTER_TOKEN = new URLSearchParams(location.search).get("t") || "";

// Server settings: viewer link, and whether this session is recorded (off by default)
const configReady = fetch("/api/config")
  .then((r) => (r.ok ? r.json() : {}))
  .catch(() => ({}));

let ws;
let isRunning = false;
let partialEl = null;
let lastFinalText = "";

// ---------------------------------------------------------------------------
// Audio recording - MediaRecorder captures the full mic stream for later use
// ---------------------------------------------------------------------------

let mediaRecorder = null;
let recordedChunks = [];
let recordingStream = null;
let _recordingSessionId = null;  // YYYYMMDD_HHMMSS fixed at mic-start; shared across save/append calls
let _chunkIndex = 0;             // chunk 0 = WebM init segment (must use /save not /append)

function _sessionQs() {
  const t = PRESENTER_TOKEN ? `t=${encodeURIComponent(PRESENTER_TOKEN)}` : "";
  const s = _recordingSessionId ? `session=${encodeURIComponent(_recordingSessionId)}` : "";
  const parts = [t, s].filter(Boolean);
  return parts.length ? `?${parts.join("&")}` : "";
}

function startRecording(stream) {
  recordedChunks = [];
  _chunkIndex = 0;
  const now = new Date();
  _recordingSessionId = `${now.getFullYear()}${String(now.getMonth()+1).padStart(2,"0")}${String(now.getDate()).padStart(2,"0")}_${String(now.getHours()).padStart(2,"0")}${String(now.getMinutes()).padStart(2,"0")}${String(now.getSeconds()).padStart(2,"0")}`;
  const mimeType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
    ? "audio/webm;codecs=opus"
    : "audio/webm";
  try {
    mediaRecorder = new MediaRecorder(stream, { mimeType });
  } catch (_) {
    mediaRecorder = new MediaRecorder(stream);
  }
  mediaRecorder.ondataavailable = (e) => {
    if (e.data.size === 0) return;
    recordedChunks.push(e.data);
    // Stream each chunk to the server immediately so audio is saved continuously.
    // Chunk 0 contains the WebM init segment - use save (creates/truncates file).
    // Subsequent chunks use append so we never lose more than 5 s on a crash.
    const endpoint = _chunkIndex === 0 ? "/api/save-audio" : "/api/append-audio";
    fetch(`${endpoint}${_sessionQs()}`, { method: "POST", body: e.data }).catch(() => {});
    _chunkIndex++;
  };
  mediaRecorder.start(5000); // fire ondataavailable every 5 s
}

function stopRecordingAndDownload() {
  if (!mediaRecorder || mediaRecorder.state === "inactive") return;
  mediaRecorder.onstop = () => {
    if (recordedChunks.length === 0) return;
    const blob = new Blob(recordedChunks, { type: mediaRecorder.mimeType });
    fetch(`/api/save-audio${_sessionQs()}`, { method: "POST", body: blob }).catch(() => {});
    // Also download locally as backup
    const url = URL.createObjectURL(blob);
    const a   = document.createElement("a");
    a.href     = url;
    a.download = `lecture_${_recordingSessionId || "unknown"}.webm`;
    a.click();
    URL.revokeObjectURL(url);
    recordedChunks = [];
  };
  mediaRecorder.stop();
  if (recordingStream) {
    recordingStream.getTracks().forEach((t) => t.stop());
    recordingStream = null;
  }
}

// ---------------------------------------------------------------------------
// Web Speech API - browser-native fallback when ASR server is unavailable
// ---------------------------------------------------------------------------

let speechRec = null;
let usingWebSpeech = false;
let _speechCommitInterval = null;

async function postBroadcast(text, lang, translation = "") {
  const qs = PRESENTER_TOKEN ? `?t=${encodeURIComponent(PRESENTER_TOKEN)}` : "";
  await fetch(`/api/broadcast${qs}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, lang, translation }),
  });
}

function startWebSpeech() {
  if (usingWebSpeech) return;
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SR) {
    addErrorLine("Web Speech API not supported in this browser (try Chrome).");
    return;
  }
  usingWebSpeech = true;
  const langVal = languageSelect?.value || "ja";
  const bcp47 = langVal === "ja" ? "ja-JP" : langVal === "zh" ? "zh-CN" : "en-US";
  addStatusLine(`[status] Using Web Speech API (${bcp47}) - no server needed`);

  speechRec = new SR();
  speechRec.lang = bcp47;
  speechRec.continuous = true;
  speechRec.interimResults = true;
  speechRec.maxAlternatives = 1;

  let _latestInterim = "";
  let _committedLen = 0;
  let _lastCommitTime = Date.now();
  let _recentJa = [];  // last 2 committed Japanese segments for translation context

  function commitSegments(text) {
    if (!text) return;
    const parts = text.split(/(?<=[。！？])\s*/).map(s => s.trim()).filter(s => s.length > 1);
    (parts.length ? parts : [text]).forEach(s => {
      const ctx = _recentJa.slice(-2).join(" ");
      if (looksJapanese(s)) { _recentJa.push(s); if (_recentJa.length > 2) _recentJa.shift(); }
      addFinalEntry(s, langVal, ctx)
        .then(trl => postBroadcast(s, langVal, trl))
        .catch(() => postBroadcast(s, langVal, ""));
    });
  }

  // Smart interval: check every 1s, break at last 。！？ after 2s, force-restart at 8s.
  // For 。！？ cuts: commit directly from interim (punctuation boundaries are stable).
  // For the 8 s force: call speechRec.stop() so Chrome fires a clean isFinal instead of
  // slicing interim text - avoids ordering/duplication when Chrome revises its interim.
  _speechCommitInterval = setInterval(() => {
    const now = Date.now();
    const full = _latestInterim;
    if (!full || full.length <= _committedLen) return;
    const elapsed = now - _lastCommitTime;
    if (elapsed < 2000) return;

    const newPart = full.slice(_committedLen);
    const m = newPart.match(/^[\s\S]*[。！？]/);

    if (m) {
      const chunk = m[0].trim();
      if (chunk.length < 4) return;
      _committedLen += m[0].length;
      _lastCommitTime = now;
      clearPartial();
      commitSegments(chunk);
    } else if (elapsed >= 8000) {
      // No clean punctuation boundary - force Chrome to finalize cleanly
      _lastCommitTime = now;
      try { speechRec.stop(); } catch (_) {}
    }
  }, 1000);

  speechRec.onresult = (e) => {
    for (let i = e.resultIndex; i < e.results.length; i++) {
      if (e.results[i].isFinal) {
        const full = e.results[i][0].transcript;
        const newPart = full.length > _committedLen
          ? full.slice(_committedLen).trim()
          : "";
        _latestInterim = "";
        _committedLen = 0;
        if (newPart) {
          _lastCommitTime = Date.now();
          commitSegments(newPart);
        }
      } else {
        const full = e.results[i][0].transcript;
        _latestInterim = full;
        const newPart = full.length > _committedLen ? full.slice(_committedLen).trim() : full.trim();
        updatePartial(newPart || full.trim());
      }
    }
  };

  speechRec.onerror = (e) => {
    if (e.error === "aborted" || e.error === "no-speech" || e.error === "network") return;
    addErrorLine(`Web Speech error: ${e.error}`);
  };

  speechRec.onend = () => {
    if (isRunning && usingWebSpeech) {
      // Commit any uncommitted interim before restarting to avoid duplicates
      const pending = _latestInterim.slice(_committedLen).trim();
      if (pending.length > 3) commitSegments(pending);
      _latestInterim = "";
      _committedLen = 0;
      _lastCommitTime = Date.now();
      _recentJa = [];
      try { speechRec.start(); } catch (_) {}
    }
  };

  try { speechRec.start(); } catch (e) { addErrorLine(`Web Speech start failed: ${e}`); }
}

function stopWebSpeech() {
  usingWebSpeech = false;
  if (speechRec) {
    try { speechRec.abort(); } catch (_) {}
    speechRec = null;
  }
  clearInterval(_speechCommitInterval);
  _speechCommitInterval = null;
}

// ---------------------------------------------------------------------------
// Mic device enumeration
// ---------------------------------------------------------------------------

async function populateMicDevices() {
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const inputs  = devices.filter((d) => d.kind === "audioinput");
    // Restore saved id, or fall back to current selection
    const saved = localStorage.getItem("preferredMicId");
    const prev  = micDeviceSelect.value || saved;
    micDeviceSelect.innerHTML = "";
    const def = document.createElement("option");
    def.value = "";
    def.textContent = "Default Mic";
    micDeviceSelect.appendChild(def);
    inputs.forEach((d, i) => {
      const opt = document.createElement("option");
      opt.value = d.deviceId;
      opt.textContent = d.label || `Microphone ${i + 1}`;
      micDeviceSelect.appendChild(opt);
    });
    if (prev && [...micDeviceSelect.options].some((o) => o.value === prev)) {
      micDeviceSelect.value = prev;
    }
  } catch (_) { /* permission not yet granted */ }
}

function saveMicPreference() {
  localStorage.setItem("preferredMicId", micDeviceSelect.value);
}

// Re-enumerate whenever a device is added/removed or mic permission is granted
navigator.mediaDevices?.addEventListener("devicechange", populateMicDevices);

// ---------------------------------------------------------------------------
// Transcript rendering
// ---------------------------------------------------------------------------

function addStatusLine(text) {
  const el = document.createElement("div");
  el.className = "status-line";
  el.textContent = text;
  transcript.appendChild(el);
  transcript.scrollTop = transcript.scrollHeight;
}

function addErrorLine(text) {
  const el = document.createElement("div");
  el.className = "error-line";
  el.textContent = text;
  transcript.appendChild(el);
  transcript.scrollTop = transcript.scrollHeight;
}

function clearPartial() {
  if (partialEl) { partialEl.remove(); partialEl = null; }
}

function updatePartial(text) {
  if (!text) { clearPartial(); return; }
  if (!partialEl) {
    partialEl = document.createElement("div");
    partialEl.className = "partial";
    transcript.appendChild(partialEl);
  }
  // Never go backwards - only update if new text is longer or similar length
  if (partialEl.textContent && text.length < partialEl.textContent.length * 0.75) return;
  partialEl.textContent = text;
  transcript.scrollTop = transcript.scrollHeight;
}

// Returns a Promise<string> - the translation text (empty string if none).
// preTranslation: if set (viewer mode), skip the fetch and use it directly.
function addFinalEntry(text, detectedLang, contextJa = "", preTranslation = "") {
  if (!text || text === lastFinalText) return Promise.resolve("");
  const selectedLang = languageSelect.value;
  if (shouldSuppressFinal(text, detectedLang, selectedLang)) return Promise.resolve("");
  lastFinalText = text;
  clearPartial();

  const entry = document.createElement("div");
  entry.className = "entry";

  const srcEl = document.createElement("div");
  srcEl.className = "entry-source";
  srcEl.textContent = text;
  entry.appendChild(srcEl);

  transcript.appendChild(entry);
  transcript.scrollTop = transcript.scrollHeight;

  const tgt = targetLangSelect.value;
  const srcLang = detectedLang || (looksJapanese(text) ? "ja" : looksEnglish(text) ? "en" : "");
  if (!srcLang || srcLang === tgt) return Promise.resolve("");

  const trlEl = document.createElement("div");
  trlEl.className = "entry-translation loading";
  trlEl.textContent = "…";
  entry.appendChild(trlEl);

  // Viewer path: server already translated - use it directly, no fetch needed
  if (preTranslation) {
    const result = stripTranslationNotes(preTranslation);
    if (result) {
      trlEl.className = "entry-translation";
      trlEl.textContent = result;
      transcript.scrollTop = transcript.scrollHeight;
    } else {
      trlEl.remove();
    }
    return Promise.resolve(preTranslation);
  }

  return (async () => {
    for (let attempt = 0; attempt < 2; attempt++) {
      try {
        const resp = await fetch("/api/translate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text, target_lang: targetLangSelect.value, context_ja: contextJa }),
        });
        if (!resp.ok || !resp.body) {
          if (attempt === 0) { await new Promise(r => setTimeout(r, 2000)); continue; }
          trlEl.remove(); return "";
        }
        const reader = resp.body.getReader();
        const dec = new TextDecoder();
        trlEl.className = "entry-translation";
        trlEl.textContent = "";
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          trlEl.textContent += dec.decode(value, { stream: true });
          transcript.scrollTop = transcript.scrollHeight;
        }
        const raw = trlEl.textContent;
        if (/(?:Error\s*\d{3}|<!doctype|<html)/i.test(raw)) {
          trlEl.remove(); return "";
        }
        const result = stripTranslationNotes(raw);
        if (!result) { trlEl.remove(); return ""; }
        trlEl.textContent = result;
        return raw;
      } catch (_) {
        if (attempt === 0) { await new Promise(r => setTimeout(r, 2000)); continue; }
        trlEl.remove();
      }
    }
    return "";
  })();
}

// Strip LLM garbage that sometimes follows the actual translation
function stripTranslationNotes(text) {
  let t = text
    .replace(/\s*[\(\[]?[Nn]ote[:\s\)].*/s, "")   // "Note: ..."
    .replace(/\s*\bLet'?s try .*/s, "")             // "Let's try simplifying..."
    .replace(/\s*\(.*?translation.*?\)/gi, "")       // "(more direct translation: ...)"
    .split(" / ")[0]                                 // take first of "A / B / C" alternatives
    .split("\n")[0]                                  // take first line only
    .trim();
  // Remove any trailing technical noise containing "WebAPI", "API", "error", etc.
  t = t.replace(/[\/|]\s*(WebAPI|API|error|unavailable).*/gi, "").trim();
  return t;
}

function looksJapanese(text) {
  return /[\u3000-\u9fff\uff00-\uffef]/.test(text);
}
function looksEnglish(text) {
  return /[A-Za-z]/.test(text) && !looksJapanese(text);
}
function inferLanguage(text, detectedLang) {
  if (detectedLang === "ja" || detectedLang === "en") return detectedLang;
  if (looksJapanese(text)) return "ja";
  if (looksEnglish(text))  return "en";
  return "";
}

function pushLanguageConfig(lang) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type: "config", language: lang }));
  }
}

function shouldSuppressPartial(text, detectedLang, selectedLang) {
  if (selectedLang === "ja") return detectedLang === "en" || looksEnglish(text);
  if (selectedLang === "en") return detectedLang === "ja" || looksJapanese(text);
  return false;
}

function shouldSuppressFinal(text, detectedLang, selectedLang) {
  if (selectedLang === "ja") return detectedLang === "en" || looksEnglish(text);
  if (selectedLang === "en") return detectedLang === "ja" || looksJapanese(text);
  return false;
}

// ---------------------------------------------------------------------------
// Shared WebSocket message handler (used by both mic and viewer modes)
// ---------------------------------------------------------------------------

function handleWsMessage(event) {
  try {
    const msg = JSON.parse(event.data);
    if (msg.type === "partial") {
      if (!shouldSuppressPartial(msg.text || "", msg.lang || "", languageSelect.value)) {
        updatePartial(msg.text || "");
      }
    } else if (msg.type === "final") {
      addFinalEntry(msg.text || "", msg.lang || "", "", msg.translation || "");
    } else if (msg.type === "status") {
      // Suppress routine internal messages (model ready, language change, etc.)
      const m = msg.message || "";
      const isNoise = /^(Remote ready|Language set to|CUDA)/i.test(m);
      if (!isNoise) { clearPartial(); addStatusLine(m); }
    } else if (msg.type === "session_start") {
      transcript.innerHTML = "";
      clearPartial();
    } else if (msg.type === "error") {
      clearPartial();
      addErrorLine(`Error: ${msg.message}`);
      // Auto-fallback to Web Speech when the ASR backend errors (rate limits, etc.)
      if (!isViewer && !usingWebSpeech) { stopServerAudio(); startWebSpeech(); }
    }
  } catch {
    addStatusLine(String(event.data));
  }
}

// ---------------------------------------------------------------------------
// Viewer mode - auto-connects to /ws/view, no mic
// ---------------------------------------------------------------------------

function wsViewUrl() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${location.host}/ws/view`;
}

let _wsDisconnectCount = 0;

function connectViewerSocket() {
  if (ws && ws.readyState <= 1) return;
  ws = new WebSocket(wsViewUrl());
  let pingTimer = null;
  ws.onopen  = () => {
    _wsDisconnectCount = 0;
    addStatusLine("[status] Connected to transcript feed");
    pingTimer = setInterval(() => {
      if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "ping" }));
    }, 15000);
  };
  ws.onclose = () => {
    clearInterval(pingTimer);
    _wsDisconnectCount++;
    // If embedded in another page, tell it so it can offer a different route
    if (window.parent !== window) {
      window.parent.postMessage({ type: "ws_disconnected", count: _wsDisconnectCount }, "*");
    }
    if (_wsDisconnectCount >= 3) {
      addStatusLine("[status] WebSocket blocked - switching to SSE…");
      connectViewerSSE();
      return;
    }
    addStatusLine("[status] Disconnected - reconnecting in 3 s…");
    setTimeout(connectViewerSocket, 3000);
  };
  ws.onerror = () => {};
  ws.onmessage = handleWsMessage;
}

function connectViewerSSE() {
  addStatusLine("[status] Connecting via SSE…");
  const es = new EventSource("/api/stream");
  es.onopen = () => addStatusLine("[status] SSE connected");
  es.onmessage = (e) => handleWsMessage({ data: e.data });
  es.onerror = () => {
    es.close();
    addStatusLine("[status] SSE failed - retrying in 5 s…");
    setTimeout(connectViewerSSE, 5000);
  };
}

// ---------------------------------------------------------------------------
// Mic mode - presenter
// ---------------------------------------------------------------------------

function wsUrl() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${location.host}/ws?t=${encodeURIComponent(PRESENTER_TOKEN)}`;
}

async function connectSocket() {
  if (ws && ws.readyState <= 1) return;
  ws = new WebSocket(wsUrl());
  ws.binaryType = "arraybuffer";

  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });

  ws.onclose = () => {
    if (isRunning && !usingWebSpeech) {
      clearPartial();
      addStatusLine("[status] Connection dropped - reconnecting…");
      micButton.className = "btn btn-mic mic-on";
      setTimeout(async () => {
        try {
          ws = null;
          await connectSocket();
          addStatusLine("[status] Reconnected.");
        } catch (e) {
          addErrorLine(`Reconnect failed - stopping mic: ${e}`);
          stopMic();
        }
      }, 1500);
    }
  };
  ws.onmessage = handleWsMessage;

  pushLanguageConfig(languageSelect.value);
  micButton.className = "btn btn-mic mic-on";
}

// ---------------------------------------------------------------------------
// Server ASR: stream 16 kHz PCM to /ws, which relays it to the configured ASR
// backend. Web Speech stays as the fallback.
// ---------------------------------------------------------------------------

let audioCtx = null;
let micStream = null;

function micConstraints() {
  const deviceId = micDeviceSelect.value;
  return {
    audio: {
      ...(deviceId ? { deviceId: { exact: deviceId } } : {}),
      channelCount: 1,
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,   // lifts quiet speakers so VAD still triggers
    },
  };
}

async function startServerAudio() {
  await connectSocket();
  micStream = await navigator.mediaDevices.getUserMedia(micConstraints());
  audioCtx = new AudioContext();
  await audioCtx.audioWorklet.addModule("/static/pcm-worklet.js");
  const src = audioCtx.createMediaStreamSource(micStream);
  const node = new AudioWorkletNode(audioCtx, "pcm-recorder", {
    processorOptions: { targetSampleRate: 16000, chunkMillis: 200 },
  });
  node.port.onmessage = (e) => {
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(e.data);
  };
  const mute = audioCtx.createGain();
  mute.gain.value = 0;             // keep the graph pulling without playback
  src.connect(node);
  node.connect(mute).connect(audioCtx.destination);
  addStatusLine("[status] Streaming to server ASR");
}

function stopServerAudio() {
  if (audioCtx) { audioCtx.close().catch(() => {}); audioCtx = null; }
  if (micStream) { micStream.getTracks().forEach((t) => t.stop()); micStream = null; }
}

async function startMic() {
  partialEl = null;
  lastFinalText = "";

  // Request mic permission so device labels appear in the dropdown,
  // then, only if the server records sessions, open a second stream for MediaRecorder.
  try {
    const tmp = await navigator.mediaDevices.getUserMedia({ audio: true });
    tmp.getTracks().forEach((t) => t.stop());
    await populateMicDevices();
  } catch (_) {}

  if ((await configReady).recording) try {
    const deviceId = micDeviceSelect.value;
    const constraints = deviceId
      ? { audio: { deviceId: { exact: deviceId } } }
      : { audio: true };
    recordingStream = await navigator.mediaDevices.getUserMedia(constraints);
    startRecording(recordingStream);
    addStatusLine("[status] This session is being recorded");
  } catch (_) { /* recording unavailable - continue without it */ }

  isRunning = true;
  micButton.textContent = "Stop Mic";
  micButton.className = "btn btn-mic mic-on";
  try {
    await startServerAudio();
  } catch (e) {
    addErrorLine(`Server ASR unavailable (${e}), using Web Speech`);
    stopServerAudio();
    startWebSpeech();
  }
}

function stopMic() {
  isRunning = false;
  clearPartial();
  stopWebSpeech();
  stopServerAudio();
  stopRecordingAndDownload();
  if (ws && ws.readyState === WebSocket.OPEN) ws.close();
  micButton.textContent = "Start Mic";
  micButton.className = "btn btn-mic mic-off";
}

// ---------------------------------------------------------------------------
// Init
// ---------------------------------------------------------------------------

if (isViewer) {
  // Hide mic controls and source language picker (viewers don't control these)
  micButton.style.display        = "none";
  micDeviceSelect.style.display  = "none";
  scanMicsButton.style.display   = "none";
  languageSelect.style.display   = "none";
  // Hide presenter-only nav controls that clutter mobile viewer
  viewLink.style.display         = "none";
  qrToggle.style.display         = "none";
  document.querySelector(".brand-en").textContent = "Viewer";
  // Force target language to English (overrides any browser-restored stale value).
  // Without this, if the browser restores targetLangSelect="ja", srcLang===tgt
  // and addFinalEntry exits before fetching any translation.
  syncTargetToSource("ja");
  connectViewerSocket();
} else {
  // Force Japanese as default, overriding any browser session-restored value
  languageSelect.value = "ja";
  syncTargetToSource("ja");
  // Enumerate devices first (labels may be empty before permission).
  // Then request a throw-away stream to unlock labels, re-enumerate so the
  // microphone names appear in the dropdown before the user clicks anything.
  populateMicDevices();
  navigator.mediaDevices?.getUserMedia({ audio: true }).then((s) => {
    s.getTracks().forEach((t) => t.stop());
    populateMicDevices();
  }).catch(() => {});

  micButton.addEventListener("click", async () => {
    if (!isRunning) {
      try { await startMic(); }
      catch (err) {
        const msg = !navigator.mediaDevices
          ? "Microphone not available - use a secure origin (HTTPS or localhost)."
          : `Could not start microphone: ${err}`;
        addErrorLine(msg);
        stopMic();
      }
    } else {
      stopMic();
    }
  });

  // Auto-start mic on page load (silently skip if permission not yet granted)
  startMic().catch(() => {});
}

languageSelect.addEventListener("change", () => {
  syncTargetToSource(languageSelect.value);
  if (ws && ws.readyState === WebSocket.OPEN) pushLanguageConfig(languageSelect.value);
});

targetLangSelect.addEventListener("change", updateHint);

updateHint();

// Save audio to the server when the tab closes so closing without Stop Mic doesn't lose the recording.
// pagehide fires more reliably than beforeunload on mobile/Chrome.
window.addEventListener("pagehide", () => {
  if (!PRESENTER_TOKEN) return;
  if (!mediaRecorder || mediaRecorder.state === "inactive") return;
  if (recordedChunks.length === 0) return;
  const blob = new Blob(recordedChunks, { type: mediaRecorder.mimeType || "audio/webm" });
  navigator.sendBeacon(`/api/save-audio${_sessionQs()}`, blob);
});

micDeviceSelect.addEventListener("change", saveMicPreference);

// Scan button: request permission then re-enumerate so labels appear
scanMicsButton?.addEventListener("click", async () => {
  try {
    const tmp = await navigator.mediaDevices.getUserMedia({ audio: true });
    tmp.getTracks().forEach((t) => t.stop());
    await populateMicDevices();
  } catch (err) {
    addErrorLine(`Could not scan mics: ${err}`);
  }
});

// ---------------------------------------------------------------------------
// View link + QR popup
// ---------------------------------------------------------------------------

// Ask the server for the viewer link so PUBLIC_VIEW_URL applies to the button and the QR code.
async function refreshViewUrl() {
  const url = (await configReady).view_url || `${location.origin}/?view`;
  if (viewLink) { viewLink.href = url; }
  if (qrUrl)    { qrUrl.textContent = url; }
  const qrImg = document.querySelector(".qr-img");
  if (qrImg) qrImg.src = `/api/qr?t=${Date.now()}`;
}
refreshViewUrl();

if (qrToggle) {
  qrToggle.addEventListener("click", (e) => {
    e.stopPropagation();
    qrPopup.hidden = !qrPopup.hidden;
    qrToggle.textContent = qrPopup.hidden ? "▾" : "▴";
  });
  document.addEventListener("click", (e) => {
    if (!qrPopup.hidden && !qrPopup.contains(e.target) && e.target !== qrToggle) {
      qrPopup.hidden = true;
      qrToggle.textContent = "▾";
    }
  });
}

