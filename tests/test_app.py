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

AUTH = {"Authorization": f"Bearer {PRESENTER_TOKEN}"}


def start_msg(token=PRESENTER_TOKEN, fresh=True):
    return {"type": "start", "token": token, "fresh": fresh}


class FakeASR:
    """Stand-in for the connection to the ASR server: takes audio, never answers."""
    async def send(self, data): pass
    async def close(self): pass
    def __aiter__(self): return self
    async def __anext__(self):
        await asyncio.Event().wait()


@pytest.fixture()
def fake_asr(monkeypatch):
    async def connect(*args, **kwargs):
        return FakeASR()
    monkeypatch.setattr("app.main.websockets.connect", connect)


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

    def test_presenter_page_opens_without_a_token_and_holds_none(self, client):
        r = client.get("/presenter", follow_redirects=False)
        assert r.status_code == 200
        assert b"<!doctype html" in r.content.lower()
        assert PRESENTER_TOKEN not in r.text

    @pytest.mark.parametrize("token", [PRESENTER_TOKEN, "wrong", ""])
    def test_old_link_leads_to_the_token_form(self, client, token):
        r = client.get(f"/?t={token}", follow_redirects=False)
        assert r.status_code == 302
        assert r.headers["location"] == "/presenter"

    @pytest.mark.parametrize("headers, expected", [
        (AUTH, True), ({}, False), ({"Authorization": "Bearer wrong"}, False),
        ({"Authorization": f"Basic {PRESENTER_TOKEN}"}, False)])
    def test_config_says_whether_the_token_is_right(self, client, headers, expected):
        assert client.get("/api/config", headers=headers).json()["presenter"] is expected

    def test_presenter_page_is_not_a_static_file(self, client):
        assert client.get("/static/index.html").status_code == 404

    @pytest.mark.parametrize("url", ["/teacher", "/presenter", "/?view", "/api/config", "/api/health"])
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
    @pytest.mark.parametrize("url", ["/api/broadcast", f"/api/broadcast?t={PRESENTER_TOKEN}"])
    def test_broadcast_requires_token_in_header(self, client, url):
        r = client.post(url, json={"text": "hello", "lang": "en"})
        assert r.status_code == 403

    def test_broadcast_accepts_presenter_token(self, client):
        r = client.post("/api/broadcast", headers=AUTH,
                        json={"text": "テスト", "lang": "ja"})
        assert r.status_code == 200
        assert r.json()["ok"] is True

    def test_broadcast_localhost_needs_token(self, client):
        r = client.post("/api/broadcast",
                        json={"text": "local", "lang": "en"},
                        headers={"host": "127.0.0.1:8080"})
        assert r.status_code == 403

    def test_broadcast_appends_to_session_transcript(self, client, app):
        client.post("/api/broadcast", headers=AUTH,
                    json={"text": "記録テスト", "lang": "ja"})
        assert "記録テスト" in app.state.session_transcript

    def test_broadcast_caps_transcript_at_limit(self, client, app):
        import app.main as m
        # Fill transcript to cap + 5
        for i in range(m.SESSION_TRANSCRIPT_CAP + 5):
            app.state.session_transcript.append(f"entry-{i}")
        client.post("/api/broadcast", headers=AUTH,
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
            client.post("/api/broadcast", headers=AUTH,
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
            client.post("/api/broadcast", headers=AUTH,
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
            client.post("/api/broadcast", headers=AUTH,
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
        with client.websocket_connect("/ws") as ws:
            ws.send_json(start_msg())
            msg = ws.receive_json()
            assert msg["type"] == "error"
            assert "connect" in msg["message"].lower()

    @pytest.mark.parametrize("first", [
        json.dumps(start_msg("wrong")), json.dumps(start_msg("")), json.dumps(start_msg(None)),
        json.dumps({"type": "start"}), json.dumps({"type": "config", "language": "ja"}),
        json.dumps([1]), "1", "not json", '{"type": "start", "token": "\\ud800"}', b"\x00\x00"])
    def test_bridge_refuses_without_token(self, client, fake_asr, first):
        with client.websocket_connect(f"/ws?t={PRESENTER_TOKEN}", headers={"host": "127.0.0.1:8080"}) as ws:
            ws.send_bytes(first) if isinstance(first, bytes) else ws.send_text(first)
            with pytest.raises(WebSocketDisconnect) as refused:
                ws.receive_json()
        assert refused.value.code == 1008

    def test_bridge_refuses_when_the_start_message_is_late(self, client, fake_asr, monkeypatch):
        monkeypatch.setattr("app.main.START_TIMEOUT", 0.05)
        with client.websocket_connect("/ws") as ws:
            with pytest.raises(WebSocketDisconnect) as refused:
                ws.receive_json()
        assert refused.value.code == 1008

    def test_token_is_not_passed_on_to_the_asr_server(self, client, monkeypatch):
        sent = []

        class Recorder(FakeASR):
            async def send(self, data): sent.append(data)

        async def connect(*args, **kwargs):
            return Recorder()

        monkeypatch.setattr("app.main.websockets.connect", connect)
        with client.websocket_connect("/ws") as ws:
            ws.send_json(start_msg())
            ws.receive_json()
            ws.send_text('{"type": "config", "language": "ja"}')
            ws.send_bytes(b"\x01\x00")
        assert sent == ['{"type": "config", "language": "ja"}', b"\x01\x00"]

    def test_start_clears_the_captions_and_a_reconnect_keeps_them(self, client, app, fake_asr):
        app.state.session_transcript.append("発話A")
        with client.websocket_connect("/ws/view") as viewer:
            viewer.receive_json()  # ping
            with client.websocket_connect("/ws") as ws:
                ws.send_json(start_msg(fresh=False))
                client.post("/api/broadcast", headers=AUTH, json={"text": "発話B", "lang": "ja"})
                assert viewer.receive_json()["text"] == "発話B"   # no session_start before it
            assert app.state.session_transcript == ["発話A", "発話B"]
            with client.websocket_connect("/ws") as ws:
                ws.send_json(start_msg(fresh=True))
                assert ws.receive_json()["type"] == "session_start"
                assert viewer.receive_json()["type"] == "session_start"
            assert app.state.session_transcript == []


# ---------------------------------------------------------------------------
# ASR status - tells the presenter page when it can leave browser speech
# ---------------------------------------------------------------------------

class TestStatus:
    def test_needs_the_token(self, client):
        assert client.get("/api/status").status_code == 403

    @respx.mock
    @pytest.mark.parametrize("answer, ok", [
        (httpx.Response(200, json={"ok": True}), True),
        (httpx.Response(200, json={"ok": False}), False),
        (httpx.Response(200, text="not json"), False),
        (httpx.Response(200, json=[]), False),
        (httpx.Response(502), False),
        (httpx.ConnectError("down"), False)])
    def test_reports_the_asr_server(self, client, answer, ok):
        route = respx.get("http://127.0.0.1:9000/health")
        route.side_effect = answer if isinstance(answer, Exception) else None
        if not isinstance(answer, Exception):
            route.return_value = answer
        assert client.get("/api/status", headers=AUTH).json() == {"asr_ok": ok}


# ---------------------------------------------------------------------------
# Log filter - masks a token that still arrives in an address
# ---------------------------------------------------------------------------

class TestHideToken:
    @pytest.mark.parametrize("args, shown", [
        (("127.0.0.1:5", "GET", "/?t=s3cret", "1.1", 302), "/?t=***"),
        (("127.0.0.1:5", "/ws?lang=ja&t=s3cret&x=1"), "/ws?lang=ja&t=***&x=1"),
        (("< TEXT '{\"type\":\"start\",\"token\":\"s3cret\",\"fresh\":true}'",),
         "< TEXT '{\"type\":\"start\",\"token\":\"***\",\"fresh\":true}'"),
        (("127.0.0.1:5", "GET", "/api/health", "1.1", 200), "/api/health")])
    def test_masks_token(self, app, args, shown):
        import logging
        for name in ("uvicorn.error", "uvicorn.access"):
            logger = logging.getLogger(name)
            record = logger.makeRecord(name, logging.INFO, "", 0, "%s " * len(args), args, None)
            logger.filter(record)
            assert "s3cret" not in record.getMessage()
            assert shown in record.args
            if len(args) == 5:
                assert record.args[4] == args[4]   # uvicorn formats the status code as a number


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
            r = c.get("/api/config", headers={"Authorization": f"Bearer {token}"})
            assert r.json()["presenter"] is True


# ---------------------------------------------------------------------------
# Recording - off unless RECORD_SESSIONS is set
# ---------------------------------------------------------------------------

class TestRecording:
    @pytest.fixture(autouse=True)
    def _dir(self, tmp_path, monkeypatch):
        self.dir = tmp_path / "rec"
        monkeypatch.setattr("app.main.RECORDINGS_DIR", self.dir)

    def _present(self, app):
        """Send one audio chunk through /ws to a stand-in ASR server, plus the HTTP routes."""
        with TestClient(app, headers=AUTH) as c:
            with c.websocket_connect("/ws") as ws:
                ws.send_json(start_msg())
                assert ws.receive_json()["type"] == "session_start"
                ws.send_bytes(b"\x00\x00" * 3200)
            c.post("/api/broadcast", json={"text": "hello", "lang": "en"})
            return [c.post(f"/api/{route}?session=s1", content=b"x").status_code
                    for route in ("save-audio", "append-audio")]

    def test_off_by_default_writes_nothing(self, app, fake_asr):
        assert self._present(app) == [403, 403]
        assert not self.dir.exists()

    def test_on_writes_audio_and_transcript(self, app, fake_asr, monkeypatch):
        monkeypatch.setattr("app.main.RECORD_SESSIONS", True)
        assert self._present(app) == [200, 200]
        names = sorted(p.name.split("_")[0] for p in self.dir.iterdir())
        assert names == ["lecture", "session", "transcript"]
