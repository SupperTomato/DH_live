"""DH_live fast realtime server.

Speech-to-text, the chat model and the voice all come from one OpenAI-compatible API (see
voiceapi/cloud.py), so this machine needs no graphics card and no local models: it only serves
the page, and the visitor's browser draws the face.

What it does differently from server_realtime.py:
  * Fully async: the chat stream never blocks other requests.
  * Replies are cut into sentences while the chat model is still writing, and up to three
    sentences are voiced at the same time, then sent to the browser in order (no fixed sleeps).
  * Speech-to-text starts early: the page reports a short pause and the server transcribes right
    away; if the person really stopped talking, the result is ready when the turn ends.
  * The page remembers the conversation and sends recent turns with each question.
  * Static files are gzip-compressed (the 4.6 MB WebAssembly file shrinks a lot) and revalidated.
  * Optional HTTPS listener (browsers only allow the microphone on HTTPS or localhost) plus an
    optional plain-HTTP listener for this machine only.

Run from the repository root:
    python web_demo/server_fast.py --port 8888 --cert cert.pem --key key.pem
Settings come from environment variables; see deploy/config.example.env.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import gzip
import json
import logging
import mimetypes
import os
import signal
import stat
import sys
import time
from pathlib import Path

import anyio.to_thread
import uvicorn
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import Headers

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from voiceapi.cloud import Chunker, CloudVoice, Settings, clean_for_speech, pause_after  # noqa: E402

log = logging.getLogger("dh.server")
mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("text/javascript", ".js")

START_PAGE = "/static/MiniLive_RealTime.html"
TTS_PARALLEL = 3                      # sentences voiced at the same time
MIN_SPEECH_BYTES = 16000 * 2 // 4     # under a quarter second is not worth transcribing
MAX_UTTERANCE_SECONDS = 60
FALLBACK_LINE = "Sorry, I lost my train of thought for a second. Could you say that again?"

_voice: CloudVoice | None = None


def voice() -> CloudVoice:
    global _voice
    if _voice is None:
        _voice = CloudVoice(Settings())
    return _voice


# ---------------------------------------------------------------- static files

class FastStatic(StaticFiles):
    """Static files with gzip for code and WebAssembly; browsers revalidate instead of keeping
    stale copies, so an update shows up on the next reload."""

    COMPRESS = {".wasm", ".js", ".mjs", ".css", ".html", ".json", ".svg", ".ico", ".txt", ".ttf", ".map"}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._gz: dict[str, tuple[int, int, bytes]] = {}

    def _compress(self, full_path: str, st: os.stat_result) -> bytes:
        hit = self._gz.get(full_path)
        if hit and hit[0] == st.st_mtime_ns and hit[1] == st.st_size:
            return hit[2]
        with open(full_path, "rb") as f:
            body = gzip.compress(f.read(), compresslevel=6, mtime=0)
        self._gz[full_path] = (st.st_mtime_ns, st.st_size, body)
        return body

    def warm(self):
        """Compress everything once at start-up so the first visitor does not wait for it."""
        for root, _dirs, files in os.walk(self.directory):
            for name in files:
                if os.path.splitext(name)[1].lower() in self.COMPRESS:
                    path = os.path.join(root, name)
                    try:
                        self._compress(path, os.stat(path))
                    except OSError:
                        pass

    async def get_response(self, path: str, scope) -> Response:
        ext = os.path.splitext(path)[1].lower()
        compressible = ext in self.COMPRESS
        if compressible and scope["method"] in ("GET", "HEAD"):
            req = Headers(scope=scope)
            if "gzip" in req.get("accept-encoding", "").lower():
                full_path, st = await anyio.to_thread.run_sync(self.lookup_path, path)
                if st is not None and stat.S_ISREG(st.st_mode):
                    etag = f'"{st.st_mtime_ns:x}-{st.st_size:x}-gz"'
                    headers = {"ETag": etag, "Vary": "Accept-Encoding", "Cache-Control": "no-cache"}
                    tags = [t.strip().removeprefix("W/") for t in req.get("if-none-match", "").split(",")]
                    if etag in tags:
                        return Response(status_code=304, headers=headers)
                    body = await anyio.to_thread.run_sync(self._compress, full_path, st)
                    media = mimetypes.guess_type(full_path)[0] or "application/octet-stream"
                    headers["Content-Encoding"] = "gzip"
                    return Response(body, media_type=media, headers=headers)
        response = await super().get_response(path, scope)
        response.headers.setdefault("Cache-Control", "no-cache")
        if compressible:
            response.headers["Vary"] = "Accept-Encoding"
        return response


static_files = FastStatic(directory=str(HERE / "static"))
app = FastAPI(title="DH_live fast", docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/static", static_files, name="static")


@app.get("/")
async def index(request: Request):
    query = request.url.query
    return RedirectResponse(START_PAGE + (f"?{query}" if query else ""), status_code=302)


@app.get("/favicon.ico")
async def favicon():
    return FileResponse(HERE / "static" / "common" / "favicon.ico")


@app.get("/api/health")
async def health():
    return {"ok": True}


@app.get("/api/config")
async def api_config():
    s = voice().s
    return {"voices": [label for label, _model, _voice in s.voices]}


@app.get("/ca.crt")
async def ca_cert():
    """The public certificate of the local certificate authority, so phones and laptops can
    trust this server. Only a certificate is ever served, never a private key."""
    path = os.path.expanduser(os.environ.get("DH_CA_CERT", "").strip())
    if not path or not os.path.isfile(path):
        raise HTTPException(status_code=404)
    with open(path, "rb") as f:
        body = f.read(65536)
    if b"BEGIN CERTIFICATE" not in body or b"PRIVATE KEY" in body:
        raise HTTPException(status_code=404)
    return Response(body, media_type="application/x-x509-ca-cert",
                    headers={"Content-Disposition": 'attachment; filename="dh-live-ca.crt"'})


# ---------------------------------------------------------------- speech to text

@app.websocket("/asr")
async def asr_socket(ws: WebSocket, samplerate: int = 16000):
    """The page streams 16-bit mono PCM while someone talks, plus short text commands:
    "pause" (they paused: transcribe early), "resume" (they went on), "reset" (drop the audio)
    and "vad" (their turn ended: send the final text, then an idx -1 marker).
    A numbered pause ("pause 7") always hears back, tagged {"early": "7"}, even when nothing was
    heard or the early pass failed, so the page can judge from the words whether the turn is over."""
    await ws.accept()
    cv = voice()
    rate = samplerate if 8000 <= samplerate <= 48000 else 16000
    max_bytes = rate * 2 * MAX_UTTERANCE_SECONDS
    buf = bytearray()
    state = {"seg": 0, "spec": None}
    send_lock = asyncio.Lock()

    async def send(obj):
        async with send_lock:
            await ws.send_text(json.dumps(obj, ensure_ascii=False))

    async def transcribe_early(audio: bytes, seg: int, tag: str):
        """Text of the turn so far, or None when the early pass failed."""
        t = time.perf_counter()
        try:
            text = await cv.transcribe(audio, rate)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.warning("early speech-to-text failed: %s", e)
            text = None
        else:
            log.info("speech-to-text (early) %.2fs for %.1fs of audio", time.perf_counter() - t, len(audio) / (2 * rate))
        if state["seg"] == seg and (text or tag):
            reply = {"text": text or "", "finished": False, "idx": seg}
            if tag:
                reply["early"] = tag
                if text is None:
                    reply["failed"] = True
            with contextlib.suppress(Exception):
                await send(reply)
        return text

    def drop_early():
        task, state["spec"] = state["spec"], None
        if task is not None:
            task.cancel()

    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            data = msg.get("bytes")
            if data is not None:
                if len(buf) + len(data) <= max_bytes:
                    buf.extend(data)
                continue
            cmd, _, arg = (msg.get("text") or "").strip().partition(" ")
            if cmd == "pause":
                drop_early()
                tag = arg.strip()[:16]
                if len(buf) >= MIN_SPEECH_BYTES:
                    state["spec"] = asyncio.create_task(transcribe_early(bytes(buf), state["seg"], tag))
                elif tag:
                    await send({"text": "", "finished": False, "idx": state["seg"], "early": tag})
            elif cmd == "resume":
                drop_early()
            elif cmd == "reset":
                drop_early()
                buf.clear()
            elif cmd == "vad":
                task, state["spec"] = state["spec"], None
                audio = bytes(buf)
                buf.clear()
                seg = state["seg"]
                state["seg"] += 1
                t = time.perf_counter()
                text, error, early = "", None, False
                try:
                    if task is not None:
                        text = await task
                        early = text is not None
                    if not early and len(audio) >= MIN_SPEECH_BYTES:
                        text = await cv.transcribe(audio, rate)
                    text = text or ""
                except Exception as e:
                    error = str(e)[:200]
                    log.warning("speech-to-text failed: %s", e)
                log.info("turn ended: text ready %.2fs later (%s), %.1fs of audio",
                         time.perf_counter() - t, "early result" if early else "full pass", len(audio) / (2 * rate))
                if text:
                    await send({"text": text, "finished": True, "idx": seg})
                end = {"text": "", "finished": True, "idx": -1}
                if error:
                    end["error"] = error
                await send(end)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        drop_early()


# ---------------------------------------------------------------- chat and voice

def clean_history(raw, limit: int):
    out = []
    if isinstance(raw, list):
        for m in raw[-limit:]:
            if isinstance(m, dict) and m.get("role") in ("user", "assistant"):
                content = str(m.get("content") or "").strip()[:2000]
                if content:
                    out.append({"role": m["role"], "content": content})
    return out


def _is_cjk(ch: str) -> bool:
    return "　" <= ch <= "鿿" or "가" <= ch <= "힯" or "＀" <= ch <= "￯"


async def reply_stream(prompt: str, history, voice_index: int):
    cv = voice()
    t0 = time.perf_counter()
    marks: dict[str, float] = {}
    messages = [{"role": "system", "content": cv.s.system_prompt}, *history, {"role": "user", "content": prompt}]
    queue: asyncio.Queue = asyncio.Queue()
    limit = asyncio.Semaphore(TTS_PARALLEL)
    tasks: list[asyncio.Task] = []

    async def speak(text: str) -> tuple[str, str]:
        """(16 kHz WAV for the face, WAV at the voice's own quality or ""), both base64."""
        words = clean_for_speech(text)
        if not words:
            return "", ""
        async with limit:
            for attempt in (1, 2):
                try:
                    # the second try uses the backup voice when one is set
                    face, hq = await cv.speak(words, voice_index, fallback=attempt == 2, pause=pause_after(text))
                    return (base64.b64encode(face).decode("ascii"),
                            base64.b64encode(hq).decode("ascii") if hq else "")
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    log.warning("voice failed (try %d) for %r: %s", attempt, words[:60], e)
                    if attempt == 2:
                        return "", ""
                    await asyncio.sleep(0.1)
        return "", ""

    def submit(text: str):
        task = asyncio.create_task(speak(text))
        tasks.append(task)
        queue.put_nowait((text, task))

    async def produce():
        chunker = Chunker()
        models = [cv.s.llm_model] + ([cv.s.llm_fallback] if cv.s.llm_fallback else [])
        try:
            for model in models:
                try:
                    async for piece in cv.chat_stream(messages, model):
                        marks.setdefault("first_token", time.perf_counter() - t0)
                        for sentence in chunker.feed(piece):
                            submit(sentence)
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    log.warning("chat with %s failed: %s", model, e)
                if "first_token" in marks:
                    break  # an answer (maybe cut short) is out; the backup model is not needed
            rest = chunker.flush()
            if rest:
                submit(rest)
            if "first_token" not in marks:
                submit(FALLBACK_LINE)
        finally:
            queue.put_nowait(None)

    producer = asyncio.create_task(produce())
    previous, chunks, chars = "", 0, 0
    try:
        while True:
            item = await queue.get()
            if item is None:
                break
            text, task = item
            audio, audio_hq = await task
            if chunks == 0:
                marks["first_audio"] = time.perf_counter() - t0
            gap = " " if previous and not (_is_cjk(previous[-1]) or _is_cjk(text[0])) else ""
            previous = text
            chunks += 1
            chars += len(text)
            line = {"text": gap + text, "audio": audio, "endpoint": False}
            if audio_hq:
                line["audio_hq"] = audio_hq   # what the visitor hears; "audio" drives the mouth
            yield json.dumps(line, ensure_ascii=False) + "\n"
        yield json.dumps({"text": "", "audio": "", "endpoint": True}) + "\n"
    finally:
        producer.cancel()
        for task in tasks:
            task.cancel()
        log.info("reply: first words %.2fs, first audio %.2fs, done %.2fs, %d pieces, %d chars",
                 marks.get("first_token", -1), marks.get("first_audio", -1), time.perf_counter() - t0, chunks, chars)


@app.post("/eb_stream")
async def eb_stream(request: Request):
    try:
        body = await request.json()
    except ValueError:
        raise HTTPException(status_code=400, detail="invalid JSON")
    if not isinstance(body, dict) or body.get("input_mode", "text") != "text":
        raise HTTPException(status_code=400, detail="invalid input mode")
    prompt = str(body.get("prompt") or "").strip()[:4000]
    if not prompt:
        raise HTTPException(status_code=400, detail="empty prompt")
    try:
        voice_index = int(body.get("voice_id") or 0)
    except (TypeError, ValueError):
        voice_index = 0
    history = clean_history(body.get("history"), voice().s.history_messages)
    return StreamingResponse(
        reply_stream(prompt, history, voice_index),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------- start-up

class _Server(uvicorn.Server):
    """A uvicorn server that leaves signals to us, so one Ctrl+C or SIGTERM stops every listener."""

    def install_signal_handlers(self):  # uvicorn before 0.29
        pass

    @contextlib.contextmanager
    def capture_signals(self):  # uvicorn 0.29 and later
        yield


def _server(host: str, port: int, args, certfile=None, keyfile=None) -> _Server:
    config = uvicorn.Config(
        app, host=host, port=port, ssl_certfile=certfile, ssl_keyfile=keyfile,
        log_level=args.log_level, access_log=args.access_log, lifespan="off",
        server_header=False, proxy_headers=False, timeout_keep_alive=30,
    )
    return _Server(config)


async def _serve(servers):
    loop = asyncio.get_running_loop()

    def stop(*_):
        for s in servers:
            s.should_exit = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop)
        except (NotImplementedError, RuntimeError):
            signal.signal(sig, stop)
    warm = loop.run_in_executor(None, static_files.warm)
    try:
        await asyncio.gather(*(s.serve() for s in servers))
    finally:
        warm.cancel()
        if _voice is not None:
            await _voice.aclose()


def _run(coro):
    """Run on uvloop when it is installed (faster sockets), else on plain asyncio."""
    try:
        import uvloop
    except ImportError:
        return asyncio.run(coro)
    if hasattr(asyncio, "Runner"):  # Python 3.11 and later
        with asyncio.Runner(loop_factory=uvloop.new_event_loop) as runner:
            return runner.run(coro)
    uvloop.install()
    return asyncio.run(coro)


def main():
    parser = argparse.ArgumentParser(description="DH_live fast realtime server")
    parser.add_argument("--addr", default="0.0.0.0", help="address to listen on")
    parser.add_argument("--port", type=int, default=8888, help="main port (HTTPS when --cert is given)")
    parser.add_argument("--cert", help="TLS certificate (PEM) for HTTPS")
    parser.add_argument("--key", help="TLS private key (PEM) for HTTPS")
    parser.add_argument("--local-http-port", type=int, default=0,
                        help="also serve plain HTTP on 127.0.0.1 at this port (0 = off)")
    parser.add_argument("--log-level", default="info")
    parser.add_argument("--access-log", action="store_true", help="log every request")
    args = parser.parse_args()
    if bool(args.cert) != bool(args.key):
        parser.error("--cert and --key go together")

    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    s = Settings()
    log.info("chat %s (backup %s), speech-to-text %s, voices %s (backup %s)",
             s.llm_model, s.llm_fallback or "none", s.stt_model, ", ".join(v[0] for v in s.voices),
             s.tts_fallback[0] if s.tts_fallback else "none")

    servers = [_server(args.addr, args.port, args, args.cert, args.key)]
    if args.local_http_port:
        servers.append(_server("127.0.0.1", args.local_http_port, args))
    _run(_serve(servers))


if __name__ == "__main__":
    main()
