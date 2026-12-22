"""
Qwen3-ASR streaming transcription server.

Speaks the same WebSocket protocol as the other servers in this folder, so the web app
only needs REMOTE_WS_URL to point here.

Language map: client sends "ja" / "en" / "auto"; we map to Qwen3-ASR names.
"""
import asyncio
import json
import logging
import os
import re
import threading
from collections import deque
from contextlib import suppress
from threading import Lock

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("qwen-transcriber")

MODEL_ID          = os.getenv("QWEN_ASR_MODEL", "Qwen/Qwen3-ASR-1.7B")
MIN_SAMPLES       = int(os.getenv("MIN_SAMPLES", str(16000)))        # 1 s
WINDOW_SAMPLES    = int(os.getenv("WINDOW_SAMPLES", str(16000 * 6))) # 6 s
TRANSCRIBE_INTERVAL = float(os.getenv("TRANSCRIBE_INTERVAL", "0.6"))
SILENCE_RMS_THRESHOLD = float(os.getenv("SILENCE_RMS", "0.02"))
SILENCE_CHUNKS_FINAL  = int(os.getenv("SILENCE_CHUNKS", "8"))        # 8×200 ms = 1.6 s
PARTIAL_TIMEOUT   = float(os.getenv("PARTIAL_TIMEOUT", "5.0"))
MAX_PARTIAL_AGE   = float(os.getenv("MAX_PARTIAL_AGE", "6.0"))

# Map client language codes → Qwen3-ASR language names (None = auto-detect)
_LANG_MAP = {"ja": "Japanese", "en": "English", "auto": None}

# Vocabulary context passed to model.transcribe(context=...) to guide proper nouns.
# Loaded from context/vocab.csv (JP column) at startup; falls back to empty string.
def _load_asr_context() -> str:
    import csv, pathlib
    vocab_path = pathlib.Path(__file__).parent.parent / "context" / "vocab.csv"
    if not vocab_path.exists():
        return ""
    try:
        with open(vocab_path, newline="", encoding="utf-8") as f:
            rows = [r[0] for r in csv.reader(f) if r and r[0] and r[0] != "jp"]
        return "、".join(rows)
    except Exception:
        return ""

_ASR_CONTEXT = _load_asr_context()

# Sentence-ending punctuation - commit immediately on detection
_SENTENCE_END = frozenset("。！？.!?")

# Known Whisper-style hallucinations (text-level; no per-segment scores in qwen-asr)
_HALLUCINATIONS: set[str] = {
    "ご視聴ありがとうございました",
    "ありがとうございました",
    "ありがとうございます",
    "字幕は自動生成されています",
    "字幕制作",
    "チャンネル登録をお願いします",
    "お疲れ様でした",
    "ご清聴ありがとうございました",
    "Thank you for watching.",
    "Thank you for watching",
    "Thank you.",
    "Thank you",
    "Thank you very much.",
    "Thank you very much",
    "Please subscribe.",
    "[Music]",
    "[Applause]",
    "[Laughter]",
}

_HALLUCINATION_SUBSTRINGS = {
    "私はあなたを愛しています",
    "両側の両端を切り取ります",
}

def _is_hallucination(text: str) -> bool:
    t = text.strip().rstrip("。．.")
    if t in _HALLUCINATIONS or text.strip() in _HALLUCINATIONS:
        return True
    return any(s in text for s in _HALLUCINATION_SUBSTRINGS)


def _is_repetitive_loop(text: str) -> bool:
    if not text:
        return False
    parts = [p.strip() for p in text.replace("、", ",").replace("。", ",").split(",") if p.strip()]
    if len(parts) >= 4 and len(set(parts)) / len(parts) < 0.3:
        return True
    n = len(text)
    for unit_len in range(2, min(14, n // 4 + 1)):
        unit = text[:unit_len]
        count, pos = 0, 0
        while pos + unit_len <= n and text[pos:pos + unit_len] == unit:
            count += 1; pos += unit_len
        if count >= 4 and count * unit_len >= n * 0.6:
            return True
    if re.search(r'(.{2,10})\1{4,}', text):
        return True
    return False


_EN_HOLD_WORDS = frozenset({
    "of", "the", "a", "an", "and", "or", "but", "to", "for", "in", "on",
    "at", "by", "with", "from", "about", "as", "is", "are", "was", "were",
    "that", "which", "who", "what", "when", "where", "how", "i", "we", "you",
    "it", "this", "these", "those", "my", "our", "its", "their",
})

def _ends_mid_sentence_en(text: str) -> bool:
    words = text.rstrip(".,").lower().split()
    return bool(words) and words[-1] in _EN_HOLD_WORDS


def _stable_prefix(texts: list[str]) -> str:
    if len(texts) < 2:
        return texts[-1] if texts else ""
    word_lists = [t.split() for t in texts]
    min_len = min(len(w) for w in word_lists)
    stable: list[str] = []
    for i in range(min_len):
        if all(wl[i] == word_lists[0][i] for wl in word_lists):
            stable.append(word_lists[0][i])
        else:
            break
    return " ".join(stable) if stable else texts[-1]


def _stable_prefix_ja(texts: list[str]) -> str:
    """Character-level stable prefix for Japanese (no word spaces)."""
    if len(texts) < 2:
        return texts[-1] if texts else ""
    first = texts[0]
    end = 0
    for i, ch in enumerate(first):
        if all(i < len(t) and t[i] == ch for t in texts[1:]):
            end = i + 1
        else:
            break
    return first[:end] if end >= 4 else texts[-1]


def _chunk_rms(data: bytes) -> float:
    samples = np.frombuffer(data, dtype=np.int16).astype(np.float32)
    return float(np.sqrt(np.mean(samples ** 2))) / 32768.0


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

app = FastAPI(title="Qwen3-ASR Server")
model = None
model_lock = Lock()


def ensure_model() -> None:
    global model
    with model_lock:
        if model is not None:
            return
        import torch
        from qwen_asr import Qwen3ASRModel
        logger.info("Loading %s ...", MODEL_ID)
        model = Qwen3ASRModel.from_pretrained(
            MODEL_ID,
            dtype=torch.bfloat16,
            device_map="cuda:0",
        )
        logger.info("Model loaded.")


if not os.getenv("QWEN_SKIP_LOAD"):
    ensure_model()


@app.get("/health")
async def health() -> dict:
    return {"ok": True, "model": MODEL_ID}


# ---------------------------------------------------------------------------
# WebSocket
# ---------------------------------------------------------------------------

@app.websocket("/ws")
async def ws_transcribe(ws: WebSocket) -> None:
    await ws.accept()
    pcm               = bytearray()
    language          = "auto"
    last_sent         = ""
    last_lang         = "ja"
    silent_count      = 0
    last_sent_time    = 0.0
    first_partial_time = 0.0
    _recent: deque    = deque(maxlen=3)
    stop_event        = asyncio.Event()

    async def transcribe_loop() -> None:
        nonlocal last_sent, last_lang, last_sent_time, first_partial_time

        while not stop_event.is_set():
            await asyncio.sleep(TRANSCRIBE_INTERVAL)
            if len(pcm) // 2 < MIN_SAMPLES:
                continue

            now = asyncio.get_running_loop().time()
            _is_en = language == "en"
            _partial_timeout = 5.0 if _is_en else PARTIAL_TIMEOUT
            _max_partial_age = 12.0 if _is_en else MAX_PARTIAL_AGE

            _can_timeout_commit = not (_is_en and _ends_mid_sentence_en(last_sent))
            is_stale = last_sent and _can_timeout_commit and (now - last_sent_time) >= _partial_timeout
            is_old   = first_partial_time > 0 and (now - first_partial_time) >= _max_partial_age
            if is_stale or is_old:
                await ws.send_text(json.dumps({"type": "final", "text": last_sent, "lang": last_lang}))
                del pcm[:]
                last_sent = ""; last_sent_time = 0.0; first_partial_time = 0.0; silent_count = 0
                _recent.clear()
                continue

            start_byte = max(0, len(pcm) - WINDOW_SAMPLES * 2)
            audio = np.frombuffer(bytes(pcm[start_byte:]), dtype=np.int16).astype(np.float32) / 32768.0
            if float(np.sqrt(np.mean(audio ** 2))) < SILENCE_RMS_THRESHOLD:
                continue  # audio is too quiet - skip to avoid hallucinations
            lang_arg = _LANG_MAP.get(language)  # None = auto-detect

            try:
                loop = asyncio.get_running_loop()
                results = await loop.run_in_executor(
                    None,
                    lambda: model.transcribe(
                        audio=(audio, 16000),
                        language=lang_arg,
                        context=_ASR_CONTEXT,
                    )
                )
                result = results[0] if results else None
                text = result.text.strip() if result else ""
                detected = result.language or last_lang if result else last_lang
            except Exception as exc:
                logger.exception("Transcription failed: %s", exc)
                await ws.send_text(json.dumps({"type": "error", "message": f"Transcription error: {exc}"}))
                continue

            if text and not _is_hallucination(text) and not _is_repetitive_loop(text):
                _recent.append(text)
                if len(_recent) >= 2:
                    if _is_en:
                        display_text = _stable_prefix(list(_recent))
                    else:
                        display_text = _stable_prefix_ja(list(_recent))
                else:
                    display_text = text

                if text != last_sent:
                    if not last_sent:
                        first_partial_time = asyncio.get_running_loop().time()
                    last_sent = text
                    last_lang = detected
                    last_sent_time = asyncio.get_running_loop().time()

                await ws.send_text(json.dumps({"type": "partial", "text": display_text, "lang": detected}))

    task = asyncio.create_task(transcribe_loop())
    await ws.send_text(json.dumps({"type": "status", "message": f"Qwen3-ASR ready ({MODEL_ID})"}))

    try:
        while True:
            msg = await ws.receive()
            if "bytes" in msg and msg["bytes"] is not None:
                data = msg["bytes"]
                pcm.extend(data)
                cap = WINDOW_SAMPLES * 2 * 4
                if len(pcm) > cap:
                    del pcm[: len(pcm) - cap]

                if language == "en":
                    if last_sent and last_sent[-1] in _SENTENCE_END:
                        _silence_chunks = 6
                    elif _ends_mid_sentence_en(last_sent):
                        _silence_chunks = 999
                    else:
                        _silence_chunks = 10
                else:
                    # Japanese: 1.6s after sentence-end punct, 2.5s otherwise
                    if last_sent and last_sent[-1] in _SENTENCE_END:
                        _silence_chunks = 8
                    else:
                        _silence_chunks = 13

                if _chunk_rms(data) < SILENCE_RMS_THRESHOLD:
                    silent_count += 1
                    if silent_count == _silence_chunks and last_sent:
                        await ws.send_text(json.dumps({"type": "final", "text": last_sent, "lang": last_lang}))
                        del pcm[:]
                        last_sent = ""; last_sent_time = 0.0; first_partial_time = 0.0; silent_count = 0
                        _recent.clear()
                else:
                    silent_count = 0

            elif "text" in msg and msg["text"] is not None:
                payload = json.loads(msg["text"])
                if payload.get("type") == "config":
                    selected = payload.get("language", "auto")
                    language = selected if selected in {"auto", "en", "ja"} else "auto"
                    await ws.send_text(json.dumps({"type": "status", "message": f"Language set to {language}"}))
                elif payload.get("type") == "stop":
                    break
            elif msg.get("type") == "websocket.disconnect":
                break
    except WebSocketDisconnect:
        pass
    except Exception:
        logger.exception("WebSocket session failed")
    finally:
        if last_sent:
            with suppress(Exception):
                await ws.send_text(json.dumps({"type": "final", "text": last_sent, "lang": last_lang}))
        stop_event.set()
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        with suppress(Exception):
            await ws.close()
