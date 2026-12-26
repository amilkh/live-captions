# Live Captions

Live Captions turns a speaker's microphone into Japanese or English captions in the browser, with a translation under each line. The presenter runs one page with the microphone, and the audience follows a read-only page on their own phones or laptops.

## Architecture

```mermaid
flowchart LR
    MIC["Presenter page<br/>AudioWorklet, 16 kHz PCM"] -- "WebSocket /ws" --> APP["FastAPI app<br/>app/main.py"]
    APP -- "PCM audio" --> ASR["One ASR server<br/>asr/*.py"]
    ASR -- "partial / final text" --> APP
    APP -- "captions" --> MIC
    APP -- "final text" --> TR["Translation chain"]
    TR -- "translated text" --> APP
    APP -- "WebSocket /ws/view" --> VIEW["Viewer pages"]
    APP -. "SSE /api/stream (fallback)" .-> VIEW
    APP -. "only if RECORD_SESSIONS=true" .-> DISK[("recordings/")]
```

The ASR servers share one small WebSocket protocol, so `REMOTE_WS_URL` is the only web app setting that changes when you switch:

| Server | Speech recognition | Needs |
| --- | --- | --- |
| `asr/qwen_server.py` | Qwen3-ASR-1.7B, run locally | NVIDIA GPU |
| `asr/realtime_server.py` | OpenAI Realtime API, streaming | `OPENAI_API_KEY` |
| `asr/whisper_api_server.py` | OpenAI transcription API, batch requests | `OPENAI_API_KEY` |

If the ASR server cannot be reached, the presenter page switches to the browser's Web Speech API, and returns to the server by itself once it answers again.

## Stack

- **Backend:** Python, FastAPI, uvicorn, websockets, httpx
- **Frontend:** plain JavaScript, AudioWorklet, MediaRecorder, no build step
- **Speech recognition:** Qwen3-ASR or OpenAI
- **Translation:** Gemini first, then OpenAI if a key is set, otherwise Ollama
- **Tests:** pytest, respx

## Run it locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # set PRESENTER_TOKEN and the keys you use
```

Start one ASR server. Without a GPU:

```bash
uvicorn asr.realtime_server:app --env-file .env --port 9000
```

With an NVIDIA GPU, in a separate virtual environment:

```bash
pip install -r requirements-qwen.txt
uvicorn asr.qwen_server:app --env-file .env --port 9000
```

Then start the web app in another terminal:

```bash
uvicorn app.main:app --env-file .env --port 8080
```

- Presenter: `http://localhost:8080/presenter#k=<PRESENTER_TOKEN>`. The page remembers the token in that browser and removes it from the address bar, so later `http://localhost:8080/presenter` is enough. Without a token, the page asks for one. It then asks for the microphone and starts on load.
- Viewer: <http://localhost:8080/?view>
- Floating caption window: <http://localhost:8080/static/overlay.html>

The server does not start without `PRESENTER_TOKEN`. On your own machine you can set `LOCAL_MODE=true` instead, and the server logs a presenter link with a new random token at each start.

Browsers only allow the microphone on `localhost` or HTTPS. To present from another device, create a certificate and run the small TLS proxy, then open `https://<host>:8443/presenter#k=<PRESENTER_TOKEN>`:

```bash
openssl req -x509 -newkey rsa:2048 -nodes -days 365 -keyout key.pem -out cert.pem -subj "/CN=live-captions"
python3 scripts/ssl_proxy.py 8443 8080
```

### Updating from the first version

The first version took the token from the address (`/?t=...`), and servers and proxies write addresses to their logs. After updating:

1. Set a new `PRESENTER_TOKEN` and restart the web app. The token in old logs then opens nothing.
2. Open the new link once: `/presenter#k=<PRESENTER_TOKEN>`. Old `/?t=...` links lead to a page that asks for the token.
3. If your own scripts call `/api/broadcast`, `/api/save-audio` or `/api/append-audio`, send the header `Authorization: Bearer <PRESENTER_TOKEN>`. A script that connects to `/ws` sends `{"type": "start", "token": "<PRESENTER_TOKEN>", "fresh": true}` as its first message.

### Optional context

Files in `context/` are ignored by git.

- `vocab.csv`: terms in the first column, passed to Qwen3-ASR as context
- `asr_prompt.txt`: vocabulary hint for the OpenAI Realtime server
- Any `.txt`, `.md` or `.csv`: indexed at startup for `POST /api/ask`, which answers questions from these files and the current transcript. It is an API endpoint only; the page has no question box.

### Tests

```bash
pip install -r requirements-test.txt
python3 -m pytest                  # no GPU, keys or network needed
python3 -m pytest --live -m live   # needs the Qwen server and the web app running
```

Tests that need speech clips are skipped unless you add your own to `tests/fixtures/`.

## Design decisions

- **Sliding window with explicit commits.** The Qwen server decodes up to the last 6 seconds of audio about every 0.6 seconds and sends partial text. It commits a final line after a pause, when the text stops changing, or when a line has been open too long, so continuous speech still produces captions.
- **Pause rules depend on language.** Japanese and English use different silence lengths. An English line that ends in a word such as "of" or "the" is held longer, because the speaker is probably mid-phrase.
- **Stable partials.** The Qwen server shows the prefix that recent decodes agree on, by word for English and by character for Japanese.
- **Filters before display.** The Qwen server skips quiet audio, and drops known silence hallucinations and repeated phrases.
- **Forced commits in streaming mode.** The Realtime server lets the API detect pauses, and commits anyway when one turn passes `MAX_TURN_SECONDS`.
- **One translation per line for viewers.** On the server ASR path, the app translates each final once and sends the result to every viewer, in order, so viewers do not each trigger a request.
- **Two viewer transports.** Some networks block WebSocket upgrades. After three failed connections, the viewer page moves to server-sent events.
- **Presenter and viewer are separate.** The presenter page, `/ws` and the calls that post captions or audio need the presenter token, including from `localhost`. Viewers get a receive-only feed.
- **The presenter token stays out of URLs.** The link carries it after `#`, which browsers do not send. The page then sends it in the `Authorization` header, or in the first `/ws` message, because browsers cannot set headers on a WebSocket. If someone opens an old `/?t=...` link, the app masks the token in uvicorn's log.
- **Speech is kept during short drops.** The presenter page holds up to 15 seconds of audio while the connection is down and sends it after reconnecting. Audio sent just before the browser notices the drop can still be lost. Captions already shown stay on the viewers' screens.
- **Recording is opt-in.** Nothing is written to disk unless `RECORD_SESSIONS=true`. When it is on, the presenter page says so and uploads audio every 5 seconds, so a crash loses only the last few seconds.
- **Lightweight retrieval.** `/api/ask` ranks text chunks by word and Japanese character-pair overlap, with no embedding model or vector database.

## Known limits

- **One shared presenter token.** There are no user accounts. The presenter's browser keeps the token in local storage, so use a browser profile that others do not share. To change it, set a new `PRESENTER_TOKEN` and restart.
- **Viewer routes are open.** Anyone who can reach the server can read the captions and call `/api/translate` and `/api/ask`, which use your API keys. Add authentication or rate limits before exposing it to the internet.
- **Cloud services receive your data.** Gemini and OpenAI get the caption text, and the OpenAI ASR servers get the audio. The browser's Web Speech fallback may also send audio to the browser vendor. For local processing, use the Qwen server with Ollama and leave both API keys empty.
- **One session at a time.** State is in memory in a single process. Start Mic clears the current transcript; an automatic reconnect does not.
- **Replayed audio depends on the ASR server.** `asr/realtime_server.py` transcribes everything it receives. The other two decode a window of the latest few seconds, so after a longer drop they can still miss the start of the replayed audio.
- **The OpenAI Realtime server ignores the page's language menu.** It uses `TRANSCRIPTION_LANGUAGE`, and it sends final lines only, not partials.
- **Hallucination filtering is a fixed list.** Real speech that matches it, such as "Thank you", is dropped too.
- **No accuracy or latency benchmark is included.**

## Third-party components

No third-party source code was identified in this repository. It installs or calls:

| Component | Licence |
| --- | --- |
| Qwen3-ASR-1.7B weights, `qwen-asr` | Apache-2.0 |
| PyTorch | BSD-3-Clause and others |
| FastAPI | MIT |
| uvicorn, websockets, httpx, python-dotenv, qrcode | BSD-3-Clause |
| NumPy | BSD-3-Clause and others |
| pytest | MIT |
| pytest-asyncio | Apache-2.0 |
| respx | BSD-3-Clause |

Gemini and OpenAI are external services with their own terms.

## Licence

This code is released under the [MIT License](LICENSE). The components above keep their own licences.
