import asyncio
import io
import json
import logging
import os
import re
import secrets
import threading
import wave
from contextlib import asynccontextmanager, suppress
from datetime import datetime
from pathlib import Path
from typing import Optional

import httpx
import qrcode
import qrcode.image.svg
import websockets
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.requests import HTTPConnection

logger = logging.getLogger("app")


class HideToken(logging.Filter):
    """Mask presenter tokens in uvicorn's log lines, for example when someone opens an old /?t=... link."""

    _token = re.compile(r"""([?&]t=|"token":\s*")[^&\s"']+""")

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple):
            record.args = tuple(self._mask(a) for a in record.args)
        return True

    def _mask(self, arg):
        text = str(arg)
        masked = self._token.sub(r"\1***", text)
        return arg if masked == text else masked


for _name in ("uvicorn.error", "uvicorn.access"):
    logging.getLogger(_name).addFilter(HideToken())


def _env_flag(name: str) -> bool:
    return os.getenv(name, "false").strip().lower() in {"1", "true", "yes", "on"}


REMOTE_WS_URL     = os.getenv("REMOTE_WS_URL", "ws://127.0.0.1:9000/ws")
# ws://host:port/ws -> http://host:port/health
ASR_HEALTH_URL    = os.getenv("ASR_HEALTH_URL", re.sub(r"^ws", "http", REMOTE_WS_URL).rsplit("/", 1)[0] + "/health")
OLLAMA_URL        = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL      = os.getenv("OLLAMA_MODEL", "qwen2.5:14b")
TRANSLATION_MODEL = os.getenv("TRANSLATION_MODEL", "qwen2.5-coder:7b")

FORCE_LOCAL = _env_flag("FORCE_LOCAL")

_STATIC_DIR = Path(__file__).parent / "static"
_PAGES_DIR  = Path(__file__).parent / "pages"


GEMINI_API_KEY  = "" if FORCE_LOCAL else os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL    = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

OPENAI_API_KEY  = os.getenv("OPENAI_API_KEY", "")
CONTEXT_DIR     = Path("context")
# Off unless set: no audio or transcript is written to disk.
RECORD_SESSIONS = _env_flag("RECORD_SESSIONS")
RECORDINGS_DIR  = Path(os.getenv("RECORDINGS_DIR", "recordings"))
# Required by the presenter page, /ws and the presenter API calls.
PRESENTER_TOKEN = os.getenv("PRESENTER_TOKEN", "").strip()
# Local mode may start without PRESENTER_TOKEN: a random one is made and logged.
LOCAL_MODE      = _env_flag("LOCAL_MODE")
# Viewers get finals pre-translated into this language ("" disables).
VIEWER_TARGET_LANG = os.getenv("VIEWER_TARGET_LANG", "en")
# Link behind the View button and QR code. Set it when viewers use a different address.
PUBLIC_VIEW_URL = os.getenv("PUBLIC_VIEW_URL", "")
# Comma-separated origins allowed to call the API from another site.
CORS_ORIGINS    = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
# Optional "source=target, source=target" term list for the LLM translators.
TRANSLATION_GLOSSARY = os.getenv("TRANSLATION_GLOSSARY", "")
SESSION_TRANSCRIPT_CAP = 200
START_TIMEOUT = 10.0  # seconds a new /ws connection has to send its start message

_http: Optional[httpx.AsyncClient] = None


def _resolve_presenter_token() -> str:
    """Return the presenter token, or refuse to start when none is set outside local mode."""
    if PRESENTER_TOKEN:
        return PRESENTER_TOKEN
    if not LOCAL_MODE:
        raise RuntimeError("PRESENTER_TOKEN is not set. Set it, or set LOCAL_MODE=true on your own machine.")
    token = secrets.token_urlsafe(24)
    logging.getLogger("uvicorn.error").info("Local mode: presenter page is /presenter#k=%s", token)
    return token


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _http
    _app.state.presenter_token = _resolve_presenter_token()
    _http = httpx.AsyncClient(
        timeout=httpx.Timeout(120.0, connect=10.0), trust_env=False
    )
    # Per-instance mutable state - reset on every server start (and test setup).
    _app.state.viewer_queues: set[asyncio.Queue] = set()
    _app.state.session_transcript: list[str] = []
    if RECORD_SESSIONS:
        RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    _app.state.transcript_path = RECORDINGS_DIR / f"transcript_{ts}.txt"

    if CONTEXT_DIR.exists():
        for p in CONTEXT_DIR.iterdir():
            if p.suffix in {".txt", ".md", ".csv"} and p.name != ".gitkeep":
                _index_file(p)
    yield
    await _http.aclose()


app = FastAPI(title="Live Captions", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)
app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")


@app.get("/static/app.js")
async def serve_app_js() -> FileResponse:
    return FileResponse(
        str(_STATIC_DIR / "app.js"),
        media_type="text/javascript; charset=utf-8",
        headers={"Cache-Control": "no-cache, must-revalidate"},
    )


def _view_url(request: Request) -> str:
    """Public viewer link: PUBLIC_VIEW_URL if set, otherwise this server's own address."""
    return PUBLIC_VIEW_URL or f"{str(request.base_url).rstrip('/')}/?view"


@app.get("/api/config")
async def client_config(request: Request) -> dict:
    return {"view_url": _view_url(request), "recording": RECORD_SESSIONS, "presenter": _is_presenter(request)}


# ---------------------------------------------------------------------------
# WAV recorder
# ---------------------------------------------------------------------------

class WavRecorder:
    SAMPLE_RATE  = 16000
    SAMPLE_WIDTH = 2
    CHANNELS     = 1

    def __init__(self) -> None:
        RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = RECORDINGS_DIR / f"session_{ts}.wav"
        self._wf   = wave.open(str(self.path), "wb")
        self._wf.setnchannels(self.CHANNELS)
        self._wf.setsampwidth(self.SAMPLE_WIDTH)
        self._wf.setframerate(self.SAMPLE_RATE)
        self._lock = threading.Lock()
        logger.info("Recording started: %s", self.path)

    def write(self, data: bytes) -> None:
        with self._lock:
            self._wf.writeframes(data)

    def close(self) -> None:
        with self._lock:
            self._wf.close()
        logger.info("Recording saved: %s", self.path)


# ---------------------------------------------------------------------------
# RAG index
# ---------------------------------------------------------------------------

_chunks: list[str] = []
_chunk_tokens: list[set[str]] = []


def _tokenize(text: str) -> set[str]:
    tokens: set[str] = set(text.lower().split())
    for i in range(len(text) - 1):
        pair = text[i : i + 2]
        if any(ord(c) > 0x3000 for c in pair):
            tokens.add(pair)
    return tokens


def _index_file(path: Path) -> None:
    text = path.read_text(encoding="utf-8", errors="replace")
    size, step = 500, 350
    for i in range(0, max(1, len(text) - size + 1), step):
        chunk = text[i : i + size].strip()
        if len(chunk) > 40:
            _chunks.append(chunk)
            _chunk_tokens.append(_tokenize(chunk))


def _retrieve(query: str, k: int = 6) -> list[str]:
    if not _chunks:
        return []
    q_tokens = _tokenize(query)
    scores = [len(q_tokens & ct) for ct in _chunk_tokens]
    top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [_chunks[i] for i in top if scores[i] > 0]


# ---------------------------------------------------------------------------
# Auth helper
# ---------------------------------------------------------------------------

# The token never travels in a URL, because servers and proxies log URLs. HTTP calls send it in the
# Authorization header. Browsers cannot set headers on a WebSocket, so /ws takes it in the first message.

def _token_ok(conn: HTTPConnection, given: str) -> bool:
    return secrets.compare_digest(given.encode(), conn.app.state.presenter_token.encode())


def _is_presenter(request: Request) -> bool:
    """True when the request carries "Authorization: Bearer <presenter token>"."""
    scheme, _, given = request.headers.get("authorization", "").partition(" ")
    return scheme.lower() == "bearer" and _token_ok(request, given.strip())


async def _start_message(ws: WebSocket) -> Optional[dict]:
    """Read {"type": "start", "token": ..., "fresh": ...}. None when it is late, malformed or has the wrong token."""
    try:
        msg = json.loads(await asyncio.wait_for(ws.receive_text(), START_TIMEOUT))
        return msg if msg["type"] == "start" and _token_ok(ws, msg["token"]) else None
    except (asyncio.TimeoutError, WebSocketDisconnect, AttributeError, LookupError, TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class TranslateRequest(BaseModel):
    text: str
    target_lang: str = "en"
    context_ja: str = ""  # last 1-2 Japanese segments for translation context


class AskRequest(BaseModel):
    question: str


class BroadcastRequest(BaseModel):
    text: str
    lang: str = "ja"
    translation: str = ""


# ---------------------------------------------------------------------------
# HTTP endpoints
# ---------------------------------------------------------------------------

@app.get("/api/health")
async def health() -> dict:
    return {"ok": True, "remote_ws_url": REMOTE_WS_URL, "chunks": len(_chunks)}


@app.get("/api/status")
async def status(request: Request) -> dict:
    """Is the ASR server up? The presenter page asks before it leaves browser speech recognition."""
    if not _is_presenter(request):
        raise HTTPException(status_code=403, detail="Forbidden")
    try:
        r = await _http.get(ASR_HEALTH_URL, timeout=2.0)
        return {"asr_ok": r.status_code == 200 and bool(r.json().get("ok"))}
    except (httpx.HTTPError, ValueError, AttributeError):
        return {"asr_ok": False}


def _page() -> FileResponse:
    return FileResponse(
        str(_PAGES_DIR / "index.html"),
        headers={"Cache-Control": "no-cache, must-revalidate"},
    )


@app.get("/")
async def index(request: Request) -> Response:
    if "view" in request.query_params:
        return _page()
    # Old presenter links (/?t=...) lead to the page that asks for the token; the token in them is ignored.
    return RedirectResponse(url="/presenter" if "t" in request.query_params else "/?view", status_code=302)


@app.get("/presenter")
async def presenter() -> Response:
    """The page is public. It holds no token: it reads one from its #k=... fragment, or asks for it."""
    return _page()


@app.post("/api/broadcast")
async def broadcast_transcript(req: BroadcastRequest, request: Request) -> dict:
    if not _is_presenter(request):
        raise HTTPException(status_code=403, detail="Forbidden")
    state = request.app.state
    msg = json.dumps({"type": "final", "text": req.text, "lang": req.lang, "translation": req.translation})
    for q in list(state.viewer_queues):
        q.put_nowait(msg)
    state.session_transcript.append(req.text)
    if len(state.session_transcript) > SESSION_TRANSCRIPT_CAP:
        del state.session_transcript[:-SESSION_TRANSCRIPT_CAP]
    if RECORD_SESSIONS:
        with suppress(OSError), open(state.transcript_path, "a", encoding="utf-8") as f:
            f.write(req.text + "\n")
    return {"ok": True}


@app.post("/api/save-audio")
async def save_audio(request: Request, session: str = "") -> dict:
    if not _is_presenter(request):
        raise HTTPException(status_code=403, detail="Forbidden")
    if not RECORD_SESSIONS:
        raise HTTPException(status_code=403, detail="Recording is off")
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = session if session else datetime.now().strftime("%Y%m%d_%H%M%S")
    path = RECORDINGS_DIR / f"lecture_{ts}.webm"
    data = await request.body()
    path.write_bytes(data)
    logger.info("Audio saved: %s (%d bytes)", path, len(data))
    return {"ok": True, "path": str(path)}


@app.post("/api/append-audio")
async def append_audio(request: Request, session: str = "") -> dict:
    """Append a single MediaRecorder chunk to the session file.
    Called every 5 s so audio is on the server continuously with no Stop Mic needed."""
    if not _is_presenter(request):
        raise HTTPException(status_code=403, detail="Forbidden")
    if not RECORD_SESSIONS:
        raise HTTPException(status_code=403, detail="Recording is off")
    if not session:
        raise HTTPException(status_code=400, detail="session required")
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    path = RECORDINGS_DIR / f"lecture_{session}.webm"
    data = await request.body()
    with open(path, "ab") as f:
        f.write(data)
    return {"ok": True, "bytes": len(data)}


@app.get("/api/stream")
async def transcript_stream(request: Request) -> StreamingResponse:
    """SSE endpoint - works through proxies that block WebSocket upgrades."""
    state = request.app.state
    q: asyncio.Queue = asyncio.Queue()
    state.viewer_queues.add(q)

    async def event_gen():
        try:
            for text in state.session_transcript[-30:]:
                data = json.dumps({"type": "final", "text": text, "lang": "ja"})
                yield f"data: {data}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=20.0)
                    yield f"data: {msg}\n\n"
                except asyncio.TimeoutError:
                    yield 'data: {"type":"ping"}\n\n'
        finally:
            state.viewer_queues.discard(q)

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Access-Control-Allow-Origin": "*",
        },
    )


@app.get("/api/qr")
async def qr(request: Request) -> Response:
    img = qrcode.make(_view_url(request), image_factory=qrcode.image.svg.SvgFillImage)
    buf = io.BytesIO()
    img.save(buf)
    return Response(content=buf.getvalue(), media_type="image/svg+xml")


# ---------------------------------------------------------------------------
# Gemini / Ollama helpers
# ---------------------------------------------------------------------------

async def _gemini_complete(prompt: str) -> str:
    if not GEMINI_API_KEY:
        resp = await _http.post(
            f"{OLLAMA_URL}/api/generate",
            json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False,
                  "options": {"temperature": 0}},
        )
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    resp = await _http.post(
        f"{GEMINI_API_BASE}/{GEMINI_MODEL}:generateContent",
        headers={"x-goog-api-key": GEMINI_API_KEY},
        json={"contents": [{"parts": [{"text": prompt}]}],
              "generationConfig": {"temperature": 0, "maxOutputTokens": 1024, "thinkingConfig": {"thinkingBudget": 0}}},
    )
    resp.raise_for_status()
    return resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()


@app.post("/api/translate")
async def translate(req: TranslateRequest) -> StreamingResponse:
    if not req.text.strip():
        async def _empty():
            return
            yield
        return StreamingResponse(_empty(), media_type="text/plain; charset=utf-8")
    return StreamingResponse(_translate_stream(req), media_type="text/plain; charset=utf-8")


async def _translate_text(text: str, target_lang: str = "en") -> str:
    """Translate once on the server, so viewers need not each call /api/translate."""
    out = b""
    async for chunk in _translate_stream(TranslateRequest(text=text, target_lang=target_lang)):
        out += chunk
    return out.decode("utf-8", "ignore").strip()


def _translate_stream(req: TranslateRequest):
    lang_name = {
        "zh": "Mandarin Chinese (Simplified)",
        "ja": "Japanese",
    }.get(req.target_lang, "English")

    _glossary_block = f"Glossary: {TRANSLATION_GLOSSARY}\n\n" if TRANSLATION_GLOSSARY else ""
    _context_block = f"Context (do not translate): {req.context_ja}\n\n" if req.context_ja else ""
    prompt = (
        f"{_glossary_block}"
        f"{_context_block}"
        f"Translate to {lang_name}. Reply with translation only.\n\n{req.text}"
    )

    async def token_stream():
        try:
            sent = False
            if GEMINI_API_KEY:
                try:
                    async with _http.stream(
                        "POST",
                        f"{GEMINI_API_BASE}/{GEMINI_MODEL}:streamGenerateContent?alt=sse",
                        headers={"x-goog-api-key": GEMINI_API_KEY},
                        json={"contents": [{"parts": [{"text": prompt}]}],
                              "generationConfig": {"temperature": 0, "maxOutputTokens": 1024,
                                                   "thinkingConfig": {"thinkingBudget": 0}}},
                    ) as resp:
                        resp.raise_for_status()
                        async for line in resp.aiter_lines():
                            if not line.startswith("data:"):
                                continue
                            try:
                                data = json.loads(line[5:])
                                token = data["candidates"][0]["content"]["parts"][0].get("text", "")
                            except (ValueError, LookupError):
                                continue
                            if token:
                                sent = True
                                yield token.encode()
                except httpx.HTTPError as exc:
                    logger.warning("Gemini translation failed: %s", exc)
            if sent:
                return
            if OPENAI_API_KEY:
                async with _http.stream(
                    "POST",
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
                    json={"model": "gpt-4o-mini", "stream": True, "temperature": 0,
                          "max_tokens": 256,
                          "messages": [{"role": "user", "content": prompt}]},
                ) as resp:
                    async for line in resp.aiter_lines():
                        if not line.startswith("data:") or line == "data: [DONE]":
                            continue
                        try:
                            token = json.loads(line[5:])["choices"][0]["delta"].get("content", "")
                            if token:
                                yield token.encode()
                        except Exception:
                            continue
            else:
                async with _http.stream(
                    "POST",
                    f"{OLLAMA_URL}/api/generate",
                    json={"model": TRANSLATION_MODEL, "prompt": prompt, "stream": True,
                          "keep_alive": -1, "options": {"temperature": 0, "num_predict": 256}},
                ) as resp:
                    async for line in resp.aiter_lines():
                        if not line:
                            continue
                        try:
                            data = json.loads(line)
                        except Exception:
                            continue
                        token = data.get("response", "")
                        if token:
                            yield token.encode()
                        if data.get("done"):
                            break
        except Exception as exc:
            logger.error("Streaming translate error: %s", exc)

    return token_stream()


@app.post("/api/ask")
async def ask(req: AskRequest, request: Request) -> dict:
    chunks = _retrieve(req.question)
    context_text = "\n---\n".join(chunks) if chunks else "(none)"
    recent = request.app.state.session_transcript[-50:]
    transcript_text = "\n".join(recent) if recent else "(nothing transcribed yet)"
    prompt = (
        "You are a helpful assistant for a live seminar. "
        "Always reply in English regardless of the language of the question, "
        "unless the user explicitly asks for a different language. "
        "Answer the question concisely. Use the session transcript first for questions "
        "about what was discussed today, and the knowledge base for background information.\n\n"
        f"Today's session transcript (most recent last):\n{transcript_text}\n\n"
        f"Knowledge base:\n{context_text}\n\n"
        f"Question: {req.question}\nAnswer:"
    )
    try:
        return {"answer": await _gemini_complete(prompt)}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))


# ---------------------------------------------------------------------------
# WebSocket - mic bridge (presenter → ASR server → viewers)
# ---------------------------------------------------------------------------

async def _drain(q: asyncio.Queue) -> None:
    while not q.empty():
        await asyncio.sleep(0.2)


@app.websocket("/ws")
async def bridge(client_ws: WebSocket) -> None:
    await client_ws.accept()
    start = await _start_message(client_ws)
    if start is None:
        with suppress(RuntimeError, WebSocketDisconnect):
            await client_ws.close(code=1008)
        return
    state = client_ws.app.state

    try:
        remote_ws = await websockets.connect(
            REMOTE_WS_URL,
            ping_interval=20,
            ping_timeout=20,
            max_size=4 * 1024 * 1024,
            proxy=None,
        )
    except Exception as exc:
        await client_ws.send_text(
            json.dumps({"type": "error",
                        "message": f"Could not connect to remote transcriber: {exc}"})
        )
        await client_ws.close()
        return

    # "fresh" marks a press of Start Mic. A reconnect leaves it out, so the captions so far stay on every screen.
    if start.get("fresh"):
        session_start = json.dumps({"type": "session_start"})
        await client_ws.send_text(session_start)
        for q in list(state.viewer_queues):
            q.put_nowait(session_start)
        state.session_transcript.clear()

    recorder: Optional[WavRecorder] = None
    loop = asyncio.get_event_loop()

    async def client_to_remote() -> None:
        nonlocal recorder
        while True:
            msg = await client_ws.receive()
            if "bytes" in msg and msg["bytes"] is not None:
                data = msg["bytes"]
                await remote_ws.send(data)
                if RECORD_SESSIONS:
                    if recorder is None:
                        recorder = await loop.run_in_executor(None, WavRecorder)
                    await loop.run_in_executor(None, recorder.write, data)
            elif "text" in msg and msg["text"] is not None:
                await remote_ws.send(msg["text"])
            elif msg.get("type") == "websocket.disconnect":
                break

    viewer_out: asyncio.Queue = asyncio.Queue()

    async def viewer_fanout() -> None:
        # One translation per final, shared by every viewer; order preserved.
        while True:
            message = await viewer_out.get()
            with suppress(Exception):
                parsed = json.loads(message)
                if (VIEWER_TARGET_LANG and parsed.get("type") == "final"
                        and parsed.get("text") and not parsed.get("translation")):
                    parsed["translation"] = await asyncio.wait_for(
                        _translate_text(parsed["text"], VIEWER_TARGET_LANG), timeout=15)
                    message = json.dumps(parsed, ensure_ascii=False)
            for q in list(state.viewer_queues):
                q.put_nowait(message)

    async def remote_to_client() -> None:
        async for message in remote_ws:
            if isinstance(message, bytes):
                await client_ws.send_bytes(message)
            else:
                await client_ws.send_text(message)
                viewer_out.put_nowait(message)
                try:
                    parsed = json.loads(message)
                    if parsed.get("type") == "final" and parsed.get("text"):
                        state.session_transcript.append(parsed["text"])
                        if len(state.session_transcript) > SESSION_TRANSCRIPT_CAP:
                            del state.session_transcript[:-SESSION_TRANSCRIPT_CAP]
                except Exception:
                    pass

    fanout_task = asyncio.create_task(viewer_fanout())
    relay_tasks = [
        asyncio.create_task(client_to_remote()),
        asyncio.create_task(remote_to_client()),
    ]
    done, pending = await asyncio.wait(relay_tasks, return_when=asyncio.FIRST_COMPLETED)
    # let queued finals finish translating before the fan-out stops
    with suppress(Exception):
        await asyncio.wait_for(_drain(viewer_out), timeout=20)
    fanout_task.cancel()
    for task in pending:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
    for task in done:
        with suppress(Exception):
            task.result()

    if recorder is not None:
        await loop.run_in_executor(None, recorder.close)

    with suppress(Exception):
        await remote_ws.close()
    with suppress(WebSocketDisconnect, RuntimeError, Exception):
        await client_ws.close()


# ---------------------------------------------------------------------------
# WebSocket - viewer (audience): receive-only transcript feed
# ---------------------------------------------------------------------------

@app.websocket("/ws/view")
async def viewer(client_ws: WebSocket) -> None:
    await client_ws.accept()
    state = client_ws.app.state
    q: asyncio.Queue = asyncio.Queue()
    state.viewer_queues.add(q)

    async def send_loop() -> None:
        while True:
            msg = await q.get()
            await client_ws.send_text(msg)

    async def recv_loop() -> None:
        while True:
            msg = await client_ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break

    async def ping_loop() -> None:
        await client_ws.send_text(json.dumps({"type": "ping"}))
        while True:
            await asyncio.sleep(15)
            await client_ws.send_text(json.dumps({"type": "ping"}))

    tasks = [
        asyncio.create_task(send_loop()),
        asyncio.create_task(recv_loop()),
        asyncio.create_task(ping_loop()),
    ]
    done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    for task in pending:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
    for task in done:
        with suppress(Exception):
            task.result()

    state.viewer_queues.discard(q)
    with suppress(WebSocketDisconnect, Exception):
        await client_ws.close()
