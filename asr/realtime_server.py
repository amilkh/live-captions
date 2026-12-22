"""
Realtime ASR server using the OpenAI Realtime API (WebSocket streaming).

Speaks the same browser-facing protocol as the other servers in this folder. The API's
server-side voice activity detection decides when a turn ends, so this backend needs no
hallucination filter of its own. Requires OPENAI_API_KEY.

Env overrides:
  TRANSCRIPTION_MODEL     gpt-4o-mini-transcribe or gpt-4o-transcribe
  TRANSCRIPTION_LANGUAGE  ISO-639-1 code, or "auto" to detect
  TURN_MODE               vad (default) or timer
  SILENCE_DURATION_MS     silence before a turn is committed
  MAX_TURN_SECONDS        upper bound on one turn before a forced commit
  VAD_THRESHOLD           0.0 to 1.0; raise it if background noise triggers the VAD
"""
import asyncio
import base64
import json
import logging
import os
from contextlib import suppress
from pathlib import Path

import numpy as np
import websockets
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("realtime-asr")

OPENAI_API_KEY      = os.getenv("OPENAI_API_KEY", "")
TRANSCRIPTION_MODEL = os.getenv("TRANSCRIPTION_MODEL",    "gpt-4o-mini-transcribe")
LANGUAGE            = os.getenv("TRANSCRIPTION_LANGUAGE", "ja")

# GA (non-beta) transcription session endpoint.
# Do NOT send OpenAI-Beta: realtime=v1 - that activates the old disabled beta shape.
REALTIME_URL = "wss://api.openai.com/v1/realtime?intent=transcription"
# TURN_MODE=vad (default): OpenAI server VAD commits at natural pauses.
# TURN_MODE=timer: blind commit every COMMIT_SECONDS (old behaviour; cuts words).
TURN_MODE           = os.getenv("TURN_MODE", "vad")
COMMIT_SECONDS      = float(os.getenv("COMMIT_SECONDS", "2"))
VAD_THRESHOLD       = float(os.getenv("VAD_THRESHOLD", "0.25"))
SILENCE_DURATION_MS = int(os.getenv("SILENCE_DURATION_MS", "400"))
# In vad mode, force a commit when one turn runs longer than this (lecturers
# rarely pause), so captions never lag by more than ~MAX_TURN_SECONDS.
MAX_TURN_SECONDS    = float(os.getenv("MAX_TURN_SECONDS", "6"))
# far_field suits a laptop or room mic; near_field a headset; "none" disables.
NOISE_REDUCTION     = os.getenv("NOISE_REDUCTION", "far_field")
# Vocabulary hint for names and terms the model otherwise mishears.
TRANSCRIPTION_PROMPT = os.getenv("TRANSCRIPTION_PROMPT", "")
_prompt_file = Path(os.getenv("TRANSCRIPTION_PROMPT_FILE",
                              Path(__file__).parent.parent / "context/asr_prompt.txt"))
if not TRANSCRIPTION_PROMPT and _prompt_file.exists():
    TRANSCRIPTION_PROMPT = _prompt_file.read_text(encoding="utf-8").strip()


def _resample_16k_to_24k(pcm: bytes) -> bytes:
    """Upsample 16-bit mono PCM from 16 kHz → 24 kHz (linear interpolation).
    OpenAI Realtime API requires 24 kHz; our browser AudioWorklet outputs 16 kHz."""
    s = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    n = int(len(s) * 24_000 / 16_000)
    r = np.interp(np.linspace(0, len(s) - 1, n), np.arange(len(s)), s)
    return r.astype(np.int16).tobytes()


app = FastAPI(title="Realtime ASR Server")


@app.get("/health")
async def health() -> dict:
    return {
        "ok":            bool(OPENAI_API_KEY),
        "transcription": TRANSCRIPTION_MODEL,
        "language":      LANGUAGE,
    }


@app.websocket("/ws")
async def ws_transcribe(local_ws: WebSocket) -> None:
    if not OPENAI_API_KEY:
        await local_ws.accept()
        await local_ws.send_text(json.dumps({
            "type": "error", "message": "OPENAI_API_KEY not set",
        }))
        await local_ws.close()
        return

    await local_ws.accept()

    # ── Connect to OpenAI Realtime GA API ────────────────────
    # NOTE: do NOT include OpenAI-Beta header - it routes to the old disabled
    # beta shape and causes an immediate 4000 beta_api_shape_disabled close.
    try:
        openai_ws = await websockets.connect(
            REALTIME_URL,
            additional_headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
            max_size=10 * 1024 * 1024,
        )
    except Exception as exc:
        await local_ws.send_text(json.dumps({
            "type": "error",
            "message": f"OpenAI Realtime connect failed: {exc}",
        }))
        await local_ws.close()
        return

    # ── Wait for session.created ──────────────────────────────
    try:
        raw = await asyncio.wait_for(openai_ws.recv(), timeout=10)
        evt = json.loads(raw)
        if evt.get("type") != "session.created":
            logger.warning("Unexpected first event: %s", evt.get("type"))
    except Exception as exc:
        await local_ws.send_text(json.dumps({
            "type": "error", "message": f"session.created wait failed: {exc}",
        }))
        await local_ws.close()
        return

    # ── Configure transcription session ──────────────────────
    # The GA transcription session uses the audio.input schema, NOT the old
    # flat session.update shape (which required modalities/instructions).
    lang_field = {} if LANGUAGE == "auto" else {"language": LANGUAGE}
    await openai_ws.send(json.dumps({
        "type": "session.update",
        "session": {
            "type": "transcription",
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": 24000},
                    "transcription": {
                        "model": TRANSCRIPTION_MODEL,
                        **lang_field,
                        **({"prompt": TRANSCRIPTION_PROMPT} if TRANSCRIPTION_PROMPT else {}),
                    },
                    **({} if NOISE_REDUCTION == "none"
                       else {"noise_reduction": {"type": NOISE_REDUCTION}}),
                    "turn_detection": None if TURN_MODE == "timer" else {
                        "type": "server_vad",
                        "threshold": VAD_THRESHOLD,
                        "prefix_padding_ms": 300,
                        "silence_duration_ms": SILENCE_DURATION_MS,
                    },
                }
            },
        },
    }))

    # Wait for session.updated confirmation
    try:
        raw = await asyncio.wait_for(openai_ws.recv(), timeout=10)
        evt = json.loads(raw)
        if evt.get("type") == "error":
            err = evt.get("error", {})
            await local_ws.send_text(json.dumps({
                "type": "error", "message": f"session.update rejected: {err.get('message')}",
            }))
            await local_ws.close()
            return
    except Exception as exc:
        logger.warning("session.updated wait: %s", exc)

    await local_ws.send_text(json.dumps({
        "type":    "status",
        "message": "ASR ready",
    }))

    stop_event  = asyncio.Event()
    partials: dict[str, str] = {}   # item_id → accumulated delta text
    turn_started: list[float] = []  # monotonic start of the current VAD turn
    rate_limited: list[bool] = []   # set once the quota error has been reported

    # ── Receive loop: OpenAI → local client ──────────────────
    async def recv_from_openai() -> None:
        try:
            async for raw in openai_ws:
                evt   = json.loads(raw)
                etype = evt.get("type", "")

                if etype == "conversation.item.input_audio_transcription.failed":
                    logger.error("Transcription FAILED: %s", evt)
                    # Quota exhausted: tell the page so it falls back to Web Speech.
                    if (evt.get("error") or {}).get("code") == "rate_limit_exceeded" and not rate_limited:
                        rate_limited.append(True)
                        await local_ws.send_text(json.dumps({
                            "type": "error",
                            "message": "Server ASR rate limit reached, switching to browser speech",
                        }))
                elif etype not in ("", "input_audio_buffer.speech_started", "input_audio_buffer.speech_stopped"):
                    logger.info("OpenAI event: %s", etype)

                if etype == "input_audio_buffer.speech_started":
                    turn_started[:] = [asyncio.get_running_loop().time()]
                elif etype in ("input_audio_buffer.speech_stopped", "input_audio_buffer.committed"):
                    turn_started.clear()

                if etype == "conversation.item.input_audio_transcription.delta":
                    iid   = evt.get("item_id", "x")
                    delta = evt.get("delta", "")
                    if delta:
                        partials[iid] = partials.get(iid, "") + delta
                        # partials suppressed - they cause a visible "correcting" effect

                elif etype == "conversation.item.input_audio_transcription.completed":
                    iid  = evt.get("item_id", "x")
                    text = evt.get("transcript", "").strip()
                    partials.pop(iid, None)
                    if text:
                        logger.info("Transcript: %d chars", len(text))
                        await local_ws.send_text(json.dumps({
                            "type": "final",
                            "text": text,
                            "lang": LANGUAGE,
                        }))

                elif etype == "error":
                    err = evt.get("error", {})
                    msg = err.get("message", "")
                    if "buffer too small" in msg or "buffer is empty" in msg:
                        pass  # normal when timer fires during silence
                    else:
                        logger.error("OpenAI error: %s", err)
                        await local_ws.send_text(json.dumps({
                            "type":    "error",
                            "message": msg or "Unknown Realtime API error",
                        }))

        except Exception as exc:
            logger.warning("OpenAI recv loop ended: %s", exc)
        finally:
            stop_event.set()

    recv_task = asyncio.create_task(recv_from_openai())

    async def max_turn_loop() -> None:
        loop = asyncio.get_running_loop()
        while not stop_event.is_set():
            await asyncio.sleep(0.5)
            if turn_started and loop.time() - turn_started[0] > MAX_TURN_SECONDS:
                # restart the clock: speech continues into a new item after the commit
                turn_started[:] = [loop.time()]
                with suppress(Exception):
                    await openai_ws.send(json.dumps({"type": "input_audio_buffer.commit"}))

    # TURN_MODE=timer: commit on a fixed interval; errors during silence are suppressed
    async def commit_loop() -> None:
        while not stop_event.is_set():
            await asyncio.sleep(COMMIT_SECONDS)
            if stop_event.is_set():
                break
            try:
                await openai_ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
            except Exception:
                pass

    commit_task = asyncio.create_task(commit_loop() if TURN_MODE == "timer" else max_turn_loop())

    # ── Send loop: local client → OpenAI ─────────────────────
    audio_chunks = 0
    try:
        while not stop_event.is_set():
            msg = await local_ws.receive()

            if "bytes" in msg and msg["bytes"]:
                audio_chunks += 1
                if audio_chunks % 50 == 1:
                    logger.info("Audio flowing: chunk %d", audio_chunks)
                # Resample 16 kHz → 24 kHz, then forward as base64
                pcm24 = _resample_16k_to_24k(msg["bytes"])
                await openai_ws.send(json.dumps({
                    "type":  "input_audio_buffer.append",
                    "audio": base64.b64encode(pcm24).decode(),
                }))

            elif msg.get("type") == "websocket.disconnect":
                break

    except WebSocketDisconnect:
        pass
    finally:
        stop_event.set()
        recv_task.cancel()
        if commit_task:
            commit_task.cancel()
        with suppress(asyncio.CancelledError):
            await recv_task
        if commit_task:
            commit_task.cancel()
            with suppress(asyncio.CancelledError):
                await commit_task
        with suppress(Exception):
            await openai_ws.close()
        with suppress(Exception):
            await local_ws.close()
