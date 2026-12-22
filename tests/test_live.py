"""
Integration tests against running services.
Requires the Qwen ASR server and the web app to be running.

  pytest --live -m live tests/test_live.py

These tests send real audio to the Qwen server and verify end-to-end behaviour.
"""
import asyncio
import json
import os
import time
import wave
from pathlib import Path

import httpx
import numpy as np
import pytest
import websockets

QWEN_URL   = os.getenv("QWEN_URL",   "ws://127.0.0.1:9000/ws")
QWEN_HTTP  = os.getenv("QWEN_HTTP",  "http://127.0.0.1:9000")
WEB_URL    = os.getenv("WEB_URL",    "http://127.0.0.1:8080")
WS_VIEW    = os.getenv("WS_VIEW",    "ws://127.0.0.1:8080/ws/view")
FIXTURE_DIR = Path(__file__).parent / "fixtures"

pytestmark = pytest.mark.live


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_wav(name: str) -> bytes:
    path = FIXTURE_DIR / name
    if not path.exists():
        pytest.skip(f"Fixture missing: {name} - supply your own 16 kHz mono clip")
    with wave.open(str(path)) as wf:
        return wf.readframes(wf.getnframes())


async def _stream_audio(ws, pcm: bytes, chunk_ms: int = 200, sr: int = 16000):
    """Send PCM in real-time chunks."""
    chunk = sr * 2 * chunk_ms // 1000  # bytes per chunk
    for i in range(0, len(pcm), chunk):
        await ws.send(pcm[i:i + chunk])
        await asyncio.sleep(chunk_ms / 1000 * 0.9)  # slightly faster than real-time


async def _collect(ws, timeout: float = 10.0) -> list[dict]:
    results = []
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
            msg = json.loads(raw)
            results.append(msg)
            if msg.get("type") == "final":
                break
        except asyncio.TimeoutError:
            pass
        except Exception:
            break
    return results


# ---------------------------------------------------------------------------
# Service health
# ---------------------------------------------------------------------------

class TestHealth:
    def test_qwen_health(self):
        r = httpx.get(f"{QWEN_HTTP}/health", timeout=5.0)
        assert r.status_code == 200
        body = r.json()
        assert body.get("ok") is True
        assert "Qwen" in body.get("model", ""), f"Unexpected model: {body}"

    def test_web_health(self):
        r = httpx.get(f"{WEB_URL}/api/health", timeout=5.0)
        assert r.status_code == 200
        body = r.json()
        assert body.get("ok") is True
        assert "9000" in body.get("remote_ws_url", ""), \
            f"Web app should point to Qwen (9000): {body}"


# ---------------------------------------------------------------------------
# Qwen ASR - Japanese speech
# ---------------------------------------------------------------------------

class TestQwenJapanese:
    @pytest.mark.slow
    @pytest.mark.asyncio
    async def test_speech_produces_partial(self):
        """A Japanese speech clip should yield at least one partial transcript."""
        pcm = _load_wav("speech_ja.wav")
        async with websockets.connect(QWEN_URL, ping_interval=None) as ws:
            await ws.send(json.dumps({"type": "config", "language": "ja"}))
            send_task = asyncio.create_task(_stream_audio(ws, pcm))
            results = await _collect(ws, timeout=20.0)
            send_task.cancel()

        partials = [r for r in results if r.get("type") == "partial"]
        assert len(partials) >= 1, f"Expected partials, got: {[r['type'] for r in results]}"

        # Text should be Japanese characters
        text = partials[-1].get("text", "")
        assert any(ord(c) > 0x3000 for c in text), \
            f"Expected Japanese text, got: {text!r}"

    @pytest.mark.slow
    @pytest.mark.asyncio
    async def test_speech_produces_final(self):
        """After speech ends (silence), server should commit a final."""
        pcm_speech = _load_wav("speech_ja.wav")
        pcm_silence = b"\x00\x00" * 16000 * 3  # 3s silence after speech
        pcm = pcm_speech + pcm_silence

        async with websockets.connect(QWEN_URL, ping_interval=None) as ws:
            await ws.send(json.dumps({"type": "config", "language": "ja"}))
            send_task = asyncio.create_task(_stream_audio(ws, pcm))
            results = await _collect(ws, timeout=25.0)
            send_task.cancel()

        finals = [r for r in results if r.get("type") == "final"]
        assert len(finals) >= 1, \
            f"Expected at least one final after silence, got: {[r['type'] for r in results]}"

    @pytest.mark.asyncio
    async def test_no_hallucinations_on_silence(self):
        """3 seconds of silence should produce zero transcripts."""
        pcm = b"\x00\x00" * 16000 * 3

        async with websockets.connect(QWEN_URL, ping_interval=None) as ws:
            await ws.send(json.dumps({"type": "config", "language": "ja"}))
            # Stream silence
            chunk = 3200
            for i in range(0, len(pcm), chunk):
                await ws.send(pcm[i:i + chunk])
                await asyncio.sleep(0.18)
            await asyncio.sleep(1.0)
            await ws.send(json.dumps({"type": "stop"}))

            results = await _collect(ws, timeout=5.0)

        text_msgs = [r for r in results if r.get("type") in ("partial", "final")]
        assert len(text_msgs) == 0, \
            f"Silence should produce no transcripts, got: {[r.get('text') for r in text_msgs]}"

    @pytest.mark.asyncio
    async def test_near_silence_no_hallucinations(self):
        """Sub-threshold noise should not trigger any transcription."""
        rng = np.random.default_rng(42)
        noise = (rng.normal(0, 0.004, 16000 * 4) * 32767).astype(np.int16).tobytes()

        async with websockets.connect(QWEN_URL, ping_interval=None) as ws:
            await ws.send(json.dumps({"type": "config", "language": "ja"}))
            chunk = 3200
            for i in range(0, len(noise), chunk):
                await ws.send(noise[i:i + chunk])
                await asyncio.sleep(0.18)
            await ws.send(json.dumps({"type": "stop"}))
            results = await _collect(ws, timeout=5.0)

        text_msgs = [r for r in results if r.get("type") in ("partial", "final")]
        assert len(text_msgs) == 0, \
            f"Near-silence noise should produce no transcripts, got: {[r.get('text') for r in text_msgs]}"

    @pytest.mark.asyncio
    async def test_language_config_accepted(self):
        async with websockets.connect(QWEN_URL, ping_interval=None) as ws:
            await ws.send(json.dumps({"type": "config", "language": "en"}))
            # Collect status response
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=3.0)
                msg = json.loads(raw)
            except asyncio.TimeoutError:
                pytest.skip("Server did not respond to config")
            # Either a status "Language set to en" or the existing ready message
            assert msg.get("type") in ("status", "partial", "final")


# ---------------------------------------------------------------------------
# Viewer WebSocket - connection stability
# ---------------------------------------------------------------------------

class TestViewerWebSocket:
    @pytest.mark.asyncio
    async def test_viewer_gets_immediate_ping(self):
        async with websockets.connect(WS_VIEW, ping_interval=None) as ws:
            raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
            msg = json.loads(raw)
            assert msg["type"] == "ping", f"Expected ping on connect, got: {msg}"

    @pytest.mark.slow
    @pytest.mark.asyncio
    async def test_viewer_stays_connected_30s(self):
        """Viewer connection should survive 30s (server pings every 15s)."""
        disconnect_count = 0
        start = time.time()

        async with websockets.connect(WS_VIEW, ping_interval=None) as ws:
            deadline = time.time() + 30
            while time.time() < deadline:
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
                    msg = json.loads(raw)
                    assert msg.get("type") in ("ping",), \
                        f"Unexpected message during idle: {msg}"
                except asyncio.TimeoutError:
                    # No message in 5s is fine
                    pass
                except websockets.exceptions.ConnectionClosed:
                    disconnect_count += 1
                    break

        assert disconnect_count == 0, \
            f"Viewer disconnected {disconnect_count} times during 30s idle"
        assert time.time() - start >= 29, "Connection should stay alive full 30s"
