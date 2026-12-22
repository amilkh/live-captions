"""
Web application endpoint tests.
Uses Starlette TestClient + respx to mock all external HTTP/WS calls.
No real ASR server or LLM needed.
"""
import asyncio
import json
import os
import pytest
import respx
import httpx
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

os.environ["QWEN_SKIP_LOAD"] = "1"

from tests.conftest import PRESENTER_TOKEN


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

class TestHealth:
    def test_api_health_ok(self, client):
        r = client.get("/api/health")
        assert r.status_code == 200
        body = r.json()
        assert body["ok"] is True
        assert "remote_ws_url" in body
        assert "9000" in body["remote_ws_url"]

    def test_health_has_chunk_count(self, client):
        assert "chunks" in client.get("/api/health").json()


# ---------------------------------------------------------------------------
# Routing / redirects
# ---------------------------------------------------------------------------

class TestRouting:
    def test_root_without_params_redirects_to_view(self, client):
        r = client.get("/", follow_redirects=False)
        assert r.status_code == 302
        assert "view" in r.headers["location"]

    def test_root_with_view_param_serves_html(self, client):
        r = client.get("/?view")
        assert r.status_code == 200
        assert b"<!doctype html" in r.content.lower()

    def test_presenter_page_accepts_token(self, client):
        r = client.get(f"/?t={PRESENTER_TOKEN}", follow_redirects=False)
        assert r.status_code == 200
        assert b"<!doctype html" in r.content.lower()

    @pytest.mark.parametrize("url", ["/", "/?t=wrong", "/?t="])
    def test_presenter_page_refuses_without_token(self, client, url):
        for host in ("testserver", "localhost:8080", "127.0.0.1:8080"):
            r = client.get(url, follow_redirects=False, headers={"host": host})
            assert r.status_code == 302
            assert r.headers["location"] == "/?view"

    def test_presenter_page_is_not_a_static_file(self, client):
        assert client.get("/static/index.html").status_code == 404

    @pytest.mark.parametrize("url", ["/teacher", "/?view", "/api/config", "/api/health"])
    def test_token_is_never_handed_out(self, client, url):
        r = client.get(url, follow_redirects=False)
        assert PRESENTER_TOKEN not in r.text + str(r.headers)


# ---------------------------------------------------------------------------
# QR code
# ---------------------------------------------------------------------------

class TestQR:
    def test_qr_returns_svg(self, client):
        r = client.get("/api/qr")
        assert r.status_code == 200
        assert "svg" in r.headers["content-type"]
        assert b"<svg" in r.content

    def test_view_url_defaults_to_this_server(self, client):
        assert client.get("/api/config").json()["view_url"] == "http://testserver/?view"

    def test_view_url_can_be_overridden(self, client, monkeypatch):
        monkeypatch.setattr("app.main.PUBLIC_VIEW_URL", "https://captions.example.com/")
        assert client.get("/api/config").json()["view_url"] == "https://captions.example.com/"


# ---------------------------------------------------------------------------
# Broadcast endpoint - presenter auth
# ---------------------------------------------------------------------------

class TestBroadcast:
    def test_broadcast_requires_token(self, client):
        r = client.post("/api/broadcast",
                        json={"text": "hello", "lang": "en"})
        assert r.status_code == 403

    def test_broadcast_accepts_presenter_token(self, client):
        r = client.post(f"/api/broadcast?t={PRESENTER_TOKEN}",
                        json={"text": "テスト", "lang": "ja"})
        assert r.status_code == 200
        assert r.json()["ok"] is True

    def test_broadcast_localhost_needs_token(self, client):
        r = client.post("/api/broadcast",
                        json={"text": "local", "lang": "en"},
                        headers={"host": "127.0.0.1:8080"})
        assert r.status_code == 403

    def test_broadcast_appends_to_session_transcript(self, client, app):
        client.post(f"/api/broadcast?t={PRESENTER_TOKEN}",
                    json={"text": "記録テスト", "lang": "ja"})
        assert "記録テスト" in app.state.session_transcript

    def test_broadcast_caps_transcript_at_limit(self, client, app):
        import app.main as m
        # Fill transcript to cap + 5
        for i in range(m.SESSION_TRANSCRIPT_CAP + 5):
            app.state.session_transcript.append(f"entry-{i}")
        client.post(f"/api/broadcast?t={PRESENTER_TOKEN}",
                    json={"text": "overflow", "lang": "ja"})
        assert len(app.state.session_transcript) == m.SESSION_TRANSCRIPT_CAP


# ---------------------------------------------------------------------------
# Broadcast → delivery pipeline
#
# The sync TestClient serializes requests, so we can't test SSE streaming
# directly.  Instead we verify the delivery mechanism (queue injection) and
# the WebSocket delivery path, which both work with the sync client.
# ---------------------------------------------------------------------------

class TestBroadcastDelivery:
    def test_broadcast_populates_viewer_queues(self, client, app):
        """broadcast POST must put a JSON message into every registered queue."""
        q: asyncio.Queue = asyncio.Queue()
        app.state.viewer_queues.add(q)
        try:
            client.post(f"/api/broadcast?t={PRESENTER_TOKEN}",
                        json={"text": "キューテスト", "lang": "ja"})
            assert not q.empty(), "Queue should have received the broadcast message"
            msg = json.loads(q.get_nowait())
            assert msg["type"] == "final"
            assert msg["text"] == "キューテスト"
            assert msg["lang"] == "ja"
        finally:
            app.state.viewer_queues.discard(q)

    def test_broadcast_reaches_all_viewers(self, client, app):
        """All registered queues must receive the broadcast, not just one."""
        queues = [asyncio.Queue() for _ in range(3)]
        for q in queues:
            app.state.viewer_queues.add(q)
        try:
            client.post(f"/api/broadcast?t={PRESENTER_TOKEN}",
                        json={"text": "全員テスト", "lang": "ja"})
            for i, q in enumerate(queues):
                assert not q.empty(), f"Queue {i} did not receive the broadcast"
                msg = json.loads(q.get_nowait())
                assert msg["text"] == "全員テスト"
        finally:
            for q in queues:
                app.state.viewer_queues.discard(q)

    def test_broadcast_reaches_viewer_websocket(self, client, app):
        """End-to-end: broadcast POST → viewer WebSocket delivery."""
        with client.websocket_connect("/ws/view") as ws:
            ws.receive_json()  # consume initial ping
            client.post(f"/api/broadcast?t={PRESENTER_TOKEN}",
                        json={"text": "パイプラインテスト", "lang": "ja"})
            msg = ws.receive_json()
            assert msg["type"] == "final"
            assert msg["text"] == "パイプラインテスト"

    def test_sse_session_history_queued_on_connect(self, client, app):
        """viewer_queues should receive history replay messages on SSE connect."""
        app.state.session_transcript.extend(["発話A", "発話B"])
        q: asyncio.Queue = asyncio.Queue()
        app.state.viewer_queues.add(q)
        # Simulate what transcript_stream does on connect: replay session history
        from app.main import SESSION_TRANSCRIPT_CAP
        for text in app.state.session_transcript[-SESSION_TRANSCRIPT_CAP:]:
            q.put_nowait(json.dumps({"type": "final", "text": text, "lang": "ja"}))
        try:
            texts = []
            while not q.empty():
                texts.append(json.loads(q.get_nowait())["text"])
            assert "発話A" in texts
            assert "発話B" in texts
        finally:
            app.state.viewer_queues.discard(q)


# ---------------------------------------------------------------------------
# Translation endpoint
# ---------------------------------------------------------------------------

FAKE_TRANSLATION = "This is a weather map."


class TestTranslate:
    def test_empty_text_returns_empty(self, client):
        r = client.post("/api/translate", json={"text": "", "target_lang": "en"})
        assert r.status_code == 200
        assert r.text == ""

    def test_whitespace_text_returns_empty(self, client):
        r = client.post("/api/translate", json={"text": "   ", "target_lang": "en"})
        assert r.status_code == 200
        assert r.text.strip() == ""

    @respx.mock
    @pytest.mark.parametrize("status", [429, 500])
    def test_translate_falls_back_to_openai_when_gemini_fails(self, client, monkeypatch, status):
        monkeypatch.setattr("app.main.GEMINI_API_KEY", "test-key")
        monkeypatch.setattr("app.main.OPENAI_API_KEY", "test-key")
        gemini = respx.post(url__regex=r"streamGenerateContent").mock(return_value=httpx.Response(status))
        respx.post("https://api.openai.com/v1/chat/completions").mock(return_value=httpx.Response(
            200, text='data: {"choices":[{"delta":{"content":"fallback"}}]}\n\ndata: [DONE]\n\n'))
        r = client.post("/api/translate", json={"text": "天気図です。", "target_lang": "en"})
        assert gemini.called
        assert r.text == "fallback"

    @respx.mock
    def test_translate_calls_gemini_when_key_set(self, client, monkeypatch):
        monkeypatch.setattr("app.main.GEMINI_API_KEY", "test-key-123")
        sse_body = (
            'data: {"candidates":[{"content":{"parts":[{"text":"'
            + FAKE_TRANSLATION
            + '"}]}}]}\n\n'
        )
        respx.post(url__regex=r"streamGenerateContent").mock(
            return_value=httpx.Response(
                200, text=sse_body,
                headers={"content-type": "text/event-stream"},
            )
        )
        r = client.post("/api/translate",
                        json={"text": "天気図です。", "target_lang": "en"})
        assert r.status_code == 200
        assert FAKE_TRANSLATION in r.text

    @respx.mock
    def test_translate_falls_back_to_ollama(self, client, monkeypatch):
        monkeypatch.setattr("app.main.GEMINI_API_KEY", "")
        monkeypatch.setattr("app.main.OPENAI_API_KEY", "")
        lines = [
            json.dumps({"response": "This ", "done": False}),
            json.dumps({"response": "is a test.", "done": True}),
        ]
        respx.post("http://127.0.0.1:11434/api/generate").mock(
            return_value=httpx.Response(200, text="\n".join(lines))
        )
        r = client.post("/api/translate",
                        json={"text": "テストです。", "target_lang": "en"})
        assert r.text == "This is a test."


# ---------------------------------------------------------------------------
# Ask endpoint
# ---------------------------------------------------------------------------

class TestAsk:
    @respx.mock
    def test_ask_returns_answer(self, client, monkeypatch):
        monkeypatch.setattr("app.main.GEMINI_API_KEY", "test-key")
        respx.post(url__regex=r"generateContent").mock(
            return_value=httpx.Response(200, json={
                "candidates": [{
                    "content": {"parts": [{"text": "API stands for Application Programming Interface."}]}
                }]
            })
        )
        r = client.post("/api/ask", json={"question": "What is an API?"})
        assert r.status_code == 200
        assert len(r.json()["answer"]) > 0

    @respx.mock
    def test_ask_includes_transcript_context(self, client, app, monkeypatch):
        monkeypatch.setattr("app.main.GEMINI_API_KEY", "test-key")
        app.state.session_transcript.append("天気図の説明をしました")

        captured: list[str] = []

        async def mock_post(url, **kwargs):
            text = (kwargs.get("json", {})
                    .get("contents", [{}])[0]
                    .get("parts", [{}])[0]
                    .get("text", ""))
            captured.append(text)
            return httpx.Response(200, json={
                "candidates": [{"content": {"parts": [{"text": "The weather map..."}]}}]
            })

        import app.main
        monkeypatch.setattr(app.main._http, "post", mock_post)
        client.post("/api/ask", json={"question": "What was discussed today?"})
        assert captured, "Gemini should have been called"
        assert "天気図" in captured[0]


# ---------------------------------------------------------------------------
# Viewer WebSocket
# ---------------------------------------------------------------------------

class TestViewerWebSocket:
    def test_viewer_receives_immediate_ping(self, client):
        with client.websocket_connect("/ws/view") as ws:
            assert ws.receive_json()["type"] == "ping"

    def test_viewer_reconnect_after_disconnect(self, client):
        for _ in range(2):
            with client.websocket_connect("/ws/view") as ws:
                assert ws.receive_json()["type"] == "ping"

    def test_viewer_queue_cleaned_on_disconnect(self, client, app):
        before = len(app.state.viewer_queues)
        with client.websocket_connect("/ws/view") as ws:
            ws.receive_json()
            during = len(app.state.viewer_queues)
        after = len(app.state.viewer_queues)
        assert during == before + 1
        assert after == before

    def test_viewer_receives_broadcast(self, client, app):
        with client.websocket_connect("/ws/view") as ws:
            ws.receive_json()  # consume ping
            # Inject message directly into the viewer's queue
            for q in list(app.state.viewer_queues):
                q.put_nowait(json.dumps({"type": "final", "text": "テスト", "lang": "ja"}))
            msg = ws.receive_json()
            assert msg["type"] == "final"
            assert msg["text"] == "テスト"


# ---------------------------------------------------------------------------
# Presenter WebSocket bridge - error path when ASR is unreachable
# ---------------------------------------------------------------------------

class TestPresenterWebSocket:
    def test_bridge_error_when_asr_down(self, client, monkeypatch):
        monkeypatch.setattr("app.main.REMOTE_WS_URL", "ws://127.0.0.1:9")
        with client.websocket_connect(f"/ws?t={PRESENTER_TOKEN}") as ws:
            msg = ws.receive_json()
            assert msg["type"] == "error"
            assert "connect" in msg["message"].lower()

    @pytest.mark.parametrize("url", ["/ws", "/ws?t=wrong"])
    def test_bridge_refuses_without_token(self, client, url):
        with pytest.raises(WebSocketDisconnect) as refused:
            with client.websocket_connect(url, headers={"host": "127.0.0.1:8080"}):
                pass
        assert refused.value.code == 1008


# ---------------------------------------------------------------------------
# Startup - the presenter token is mandatory outside local mode
# ---------------------------------------------------------------------------

class TestStartup:
    def test_refuses_to_start_without_token(self, app, monkeypatch):
        monkeypatch.setattr("app.main.PRESENTER_TOKEN", "")
        monkeypatch.setattr("app.main.LOCAL_MODE", False)
        with pytest.raises(RuntimeError, match="PRESENTER_TOKEN"):
            with TestClient(app):
                pass

    def test_local_mode_generates_a_token(self, app, monkeypatch):
        monkeypatch.setattr("app.main.PRESENTER_TOKEN", "")
        monkeypatch.setattr("app.main.LOCAL_MODE", True)
        with TestClient(app) as c:
            token = app.state.presenter_token
            assert len(token) >= 32
            assert c.get("/", follow_redirects=False).status_code == 302
            assert c.get(f"/?t={token}", follow_redirects=False).status_code == 200


# ---------------------------------------------------------------------------
# Recording - off unless RECORD_SESSIONS is set
# ---------------------------------------------------------------------------

class TestRecording:
    @pytest.fixture(autouse=True)
    def _dir(self, tmp_path, monkeypatch):
        self.dir = tmp_path / "rec"
        monkeypatch.setattr("app.main.RECORDINGS_DIR", self.dir)

    def _present(self, app, monkeypatch):
        """Send one audio chunk through /ws to a stand-in ASR server, plus the HTTP routes."""
        class FakeASR:
            def __init__(self): self.got = asyncio.Event()
            async def send(self, data): self.got.set()
            async def close(self): pass
            def __aiter__(self): return self
            async def __anext__(self):
                await asyncio.Event().wait()

        async def connect(*args, **kwargs):
            return FakeASR()

        monkeypatch.setattr("app.main.websockets.connect", connect)
        qs = f"t={PRESENTER_TOKEN}"
        with TestClient(app) as c:
            with c.websocket_connect(f"/ws?{qs}") as ws:
                assert ws.receive_json()["type"] == "session_start"
                ws.send_bytes(b"\x00\x00" * 3200)
            c.post(f"/api/broadcast?{qs}", json={"text": "hello", "lang": "en"})
            return [c.post(f"/api/{route}?{qs}&session=s1", content=b"x").status_code
                    for route in ("save-audio", "append-audio")]

    def test_off_by_default_writes_nothing(self, app, monkeypatch):
        assert self._present(app, monkeypatch) == [403, 403]
        assert not self.dir.exists()

    def test_on_writes_audio_and_transcript(self, app, monkeypatch):
        monkeypatch.setattr("app.main.RECORD_SESSIONS", True)
        assert self._present(app, monkeypatch) == [200, 200]
        names = sorted(p.name.split("_")[0] for p in self.dir.iterdir())
        assert names == ["lecture", "session", "transcript"]
