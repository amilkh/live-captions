"""
Fallback ASR server using the OpenAI transcription API (batch requests over a sliding window).

Speaks the same WebSocket protocol as qwen_server.py. Use it when no GPU is available.
Requires OPENAI_API_KEY.
"""
import asyncio
import io
import json
import logging
import os
import wave
from collections import deque
from contextlib import suppress

import httpx
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("cloud-asr")

OPENAI_API_KEY      = os.getenv("OPENAI_API_KEY", "")
WHISPER_MODEL       = os.getenv("WHISPER_MODEL", "whisper-1")
MIN_SAMPLES         = int(os.getenv("MIN_SAMPLES", str(16000)))
WINDOW_SAMPLES      = int(os.getenv("WINDOW_SAMPLES", str(16000 * 5)))  # 5 s
TRANSCRIBE_INTERVAL = float(os.getenv("TRANSCRIBE_INTERVAL", "1.5"))
SILENCE_RMS         = float(os.getenv("SILENCE_RMS", "0.02"))
SILENCE_CHUNKS      = int(os.getenv("SILENCE_CHUNKS", "10"))  # 10×200 ms = 2 s

_LANG_MAP = {"ja": "ja", "en": "en", "auto": None}

_HALLUCINATIONS = {
    "ご視聴ありがとうございました", "ありがとうございました", "ありがとうございます",
    "Thank you for watching.", "Thank you.", "Thank you",
    "[Music]", "[Applause]", "[Laughter]",
}


def _pcm_to_wav(pcm: bytes) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm)
    return buf.getvalue()


def _rms(data: bytes) -> float:
    s = np.frombuffer(data, dtype=np.int16).astype(np.float32)
    return float(np.sqrt(np.mean(s ** 2))) / 32768.0


app = FastAPI(title="Cloud ASR Server")


@app.get("/health")
async def health() -> dict:
    return {"ok": bool(OPENAI_API_KEY), "model": f"openai/{WHISPER_MODEL}"}


@app.websocket("/ws")
async def ws_transcribe(ws: WebSocket) -> None:
    if not OPENAI_API_KEY:
        await ws.accept()
        await ws.send_text(json.dumps({"type": "error", "message": "OPENAI_API_KEY not set"}))
        await ws.close()
        return

    await ws.accept()
    pcm          = bytearray()
    language     = "auto"
    last_sent    = ""
    last_lang    = "ja"
    silent_count = 0
    stop_event   = asyncio.Event()
    _http        = httpx.AsyncClient(timeout=30.0, trust_env=False)

    async def transcribe_loop() -> None:
        nonlocal last_sent, last_lang

        while not stop_event.is_set():
            await asyncio.sleep(TRANSCRIBE_INTERVAL)
            if len(pcm) // 2 < MIN_SAMPLES:
                continue

            start = max(0, len(pcm) - WINDOW_SAMPLES * 2)
            audio = np.frombuffer(bytes(pcm[start:]), dtype=np.int16).astype(np.float32) / 32768.0
            if float(np.sqrt(np.mean(audio ** 2))) < SILENCE_RMS:
                continue

            wav = _pcm_to_wav(bytes(pcm[start:]))
            lang_arg = _LANG_MAP.get(language)

            try:
                form: dict = {"model": (None, WHISPER_MODEL), "response_format": (None, "json")}
                if lang_arg:
                    form["language"] = (None, lang_arg)
                form["file"] = ("audio.wav", wav, "audio/wav")

                resp = await _http.post(
                    "https://api.openai.com/v1/audio/transcriptions",
                    headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
                    files=form,
                )
                resp.raise_for_status()
                text = resp.json().get("text", "").strip()
                detected = lang_arg or last_lang
            except Exception as exc:
                logger.exception("Whisper API error: %s", exc)
                await ws.send_text(json.dumps({"type": "error", "message": str(exc)}))
                continue

            if text and text.strip() not in _HALLUCINATIONS and text != last_sent:
                last_sent = text
                last_lang = detected
                await ws.send_text(json.dumps({"type": "partial", "text": text, "lang": detected}))

    task = asyncio.create_task(transcribe_loop())
    await ws.send_text(json.dumps({"type": "status",
                                   "message": f"Cloud ASR ready (OpenAI {WHISPER_MODEL})"}))

    try:
        while True:
            msg = await ws.receive()
            if "bytes" in msg and msg["bytes"]:
                data = msg["bytes"]
                pcm.extend(data)
                cap = WINDOW_SAMPLES * 2 * 4
                if len(pcm) > cap:
                    del pcm[: len(pcm) - cap]

                if _rms(data) < SILENCE_RMS:
                    silent_count += 1
                    if silent_count == SILENCE_CHUNKS and last_sent:
                        await ws.send_text(json.dumps(
                            {"type": "final", "text": last_sent, "lang": last_lang}))
                        del pcm[:]
                        last_sent = ""
                        silent_count = 0
                else:
                    silent_count = 0

            elif "text" in msg and msg["text"]:
                payload = json.loads(msg["text"])
                if payload.get("type") == "config":
                    language = payload.get("language", "auto")
                elif payload.get("type") == "stop":
                    break
            elif msg.get("type") == "websocket.disconnect":
                break
    except WebSocketDisconnect:
        pass
    finally:
        if last_sent:
            with suppress(Exception):
                await ws.send_text(json.dumps(
                    {"type": "final", "text": last_sent, "lang": last_lang}))
        stop_event.set()
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        await _http.aclose()
        with suppress(Exception):
            await ws.close()
