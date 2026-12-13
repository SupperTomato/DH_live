"""Chat, speech-to-text and text-to-speech through any OpenAI-compatible API, without blocking.

Everything is configured with environment variables (see deploy/config.example.env), so no
address, model name or key lives in the code.
"""
from __future__ import annotations

import json
import logging
import os
import re
import struct

import httpx
import numpy as np

try:  # fast, high-quality resampler (optional; falls back to linear interpolation)
    import soxr
except ImportError:  # pragma: no cover
    soxr = None

log = logging.getLogger("dh.cloud")

FACE_RATE = 16000  # the browser face engine expects 16 kHz mono 16-bit WAV for lip-sync

DEFAULT_PROMPT = (
    "You are a friendly digital human on a live video call. Talk the way people speak: warm, "
    "natural and brief, usually one to three short sentences. Never use lists, markdown, emojis, "
    "code or links, because everything you write is spoken aloud. Answer in the language the user "
    "speaks. If you did not catch what they said, ask them to say it again."
)


class ApiError(RuntimeError):
    pass


def _read_key() -> str:
    key = os.environ.get("DH_API_KEY", "").strip()
    path = os.environ.get("DH_API_KEY_FILE", "").strip()
    if not key and path:
        with open(os.path.expanduser(path), encoding="utf-8") as f:
            key = f.read().strip()
    return key


def parse_voices(spec: str, default_model: str):
    """'Label|model|voice, Label2|model|voice' -> [(label, model, voice)].

    'Label|voice' uses the default voice model, and a bare 'voice' is also its own label.
    """
    voices = []
    for item in (spec or "").split(","):
        parts = [p.strip() for p in item.split("|")]
        if not parts[0]:
            continue
        if len(parts) == 1:
            voices.append((parts[0], default_model, parts[0]))
        elif len(parts) == 2:
            voices.append((parts[0], default_model, parts[1]))
        else:
            voices.append((parts[0], parts[1] or default_model, parts[2]))
    return voices or [("Default", default_model, "")]


class Settings:
    def __init__(self):
        env = os.environ.get
        self.base_url = env("DH_API_BASE", "http://127.0.0.1:8000/v1").rstrip("/")
        self.api_key = _read_key()
        self.llm_model = env("DH_LLM_MODEL", "gpt-4o-mini")
        self.llm_fallback = env("DH_LLM_FALLBACK", "").strip()  # tried when the chat model fails
        self.stt_model = env("DH_STT_MODEL", "whisper-1")
        self.stt_language = env("DH_STT_LANGUAGE", "")
        self.tts_model = env("DH_TTS_MODEL", "tts-1")
        self.voices = parse_voices(env("DH_TTS_VOICES", "alloy"), self.tts_model)
        fallback = env("DH_TTS_FALLBACK", "").strip()  # one voice, used when a voice fails
        self.tts_fallback = parse_voices(fallback, self.tts_model)[0] if fallback else None
        self.tts_rate = int(env("DH_TTS_RATE", "24000"))  # rate of the raw PCM the voice API returns
        # also send the voice at its own quality for playback (the face still reads a 16 kHz copy)
        self.voice_hq = env("DH_VOICE_HQ", "1").strip().lower() not in ("0", "false", "no", "off")
        prompt_file = env("DH_SYSTEM_PROMPT_FILE", "")
        if prompt_file and os.path.isfile(os.path.expanduser(prompt_file)):
            with open(os.path.expanduser(prompt_file), encoding="utf-8") as f:
                self.system_prompt = f.read().strip()
        else:
            self.system_prompt = env("DH_SYSTEM_PROMPT", DEFAULT_PROMPT)
        self.max_tokens = int(env("DH_MAX_TOKENS", "220"))
        self.temperature = float(env("DH_TEMPERATURE", "0.7"))
        self.history_messages = int(env("DH_HISTORY_MESSAGES", "16"))


# ---------------------------------------------------------------- audio helpers

def wav_bytes(samples: np.ndarray, rate: int) -> bytes:
    pcm = np.asarray(samples, dtype="<i2").tobytes()
    return b"".join([
        b"RIFF", struct.pack("<I", 36 + len(pcm)), b"WAVE",
        b"fmt ", struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16),
        b"data", struct.pack("<I", len(pcm)), pcm,
    ])


def decode_audio(data: bytes, assumed_rate: int):
    """(int16 mono samples, sample rate) from WAV bytes or raw 16-bit PCM."""
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return np.frombuffer(data[: len(data) // 2 * 2], dtype="<i2"), assumed_rate
    rate, channels, bits, pcm = assumed_rate, 1, 16, None
    pos = 12
    while pos + 8 <= len(data):
        cid = data[pos:pos + 4]
        size = struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body = pos + 8
        if cid == b"fmt ":
            channels, rate = struct.unpack("<HI", data[body + 2:body + 8])
            bits = struct.unpack("<H", data[body + 14:body + 16])[0]
        elif cid == b"data":
            pcm = data[body:]
            if 0 < size < len(pcm):  # streamed WAVs may carry a wrong size; then take the rest
                pcm = pcm[:size]
            break
        pos = body + size + (size & 1)
    if pcm is None:
        raise ApiError("voice API returned a WAV without audio data")
    if bits != 16:
        raise ApiError(f"unsupported WAV sample size: {bits} bit")
    x = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype="<i2")
    if channels > 1:
        x = x[: x.size // channels * channels].reshape(-1, channels).mean(axis=1).astype("<i2")
    return x, rate


def trim_silence(x: np.ndarray, rate: int, lead_ms: int = 50, tail_ms: int = 110, level: float = 0.012,
                 fade_ms: int = 8):
    """Cut dead air at both ends so speech starts sooner and sentences join without long gaps.

    The cut keeps 50 ms before the first loud sample, because soft first sounds ("h", "f", "s")
    start well below the loudness test, and each cut end fades in or out over 8 ms so it cannot
    click. The fades only touch the quiet margin kept around the speech, never a sample loud
    enough to pass the loudness test."""
    if x.size == 0:
        return x
    loud = np.flatnonzero(np.abs(x.astype(np.int32)) > int(32768 * level))
    if loud.size == 0:
        return x[:0]
    start = max(0, int(loud[0]) - rate * lead_ms // 1000)
    end = min(x.size, int(loud[-1]) + 1 + rate * tail_ms // 1000)
    y = x[start:end]
    n = min(rate * fade_ms // 1000, y.size // 2)
    if n > 1 and (start > 0 or end < x.size):
        y = y.astype(np.float32)
        ramp = (0.5 - 0.5 * np.cos(np.pi * (np.arange(n, dtype=np.float32) + 0.5) / n)).astype(np.float32)
        if start > 0:
            y[:n] *= ramp
        if end < x.size:
            y[-n:] *= ramp[::-1]
        y = np.round(y).astype(x.dtype)
    return y


def resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst or x.size == 0:
        return x
    f = x.astype(np.float32) / 32768.0
    if soxr is not None:
        y = soxr.resample(f, src, dst, quality="HQ")
    else:
        n = max(1, int(round(f.size * dst / src)))
        y = np.interp(np.linspace(0, f.size - 1, n), np.arange(f.size), f)
    return np.clip(np.round(y * 32767.0), -32768, 32767).astype("<i2")


def speech_wavs(data: bytes, assumed_rate: int, pause: float = 0.0, voice_copy: bool = True):
    """(16 kHz WAV for the face engine, WAV at the voice's own rate or None). Both are trimmed of
    dead air and end with `pause` seconds of silence, so they line up exactly."""
    x, rate = decode_audio(data, assumed_rate)
    x = trim_silence(x, rate)
    if pause > 0 and x.size:
        x = np.concatenate([x, np.zeros(int(rate * pause), dtype="<i2")])
    face = wav_bytes(resample(x, rate, FACE_RATE), FACE_RATE)
    voice = wav_bytes(x, rate) if voice_copy and rate != FACE_RATE and x.size else None
    return face, voice


def to_face_wav(data: bytes, assumed_rate: int) -> bytes:
    return speech_wavs(data, assumed_rate, voice_copy=False)[0]


_SENTENCE_END = set(".!?。！？…\n")
_CLAUSE_END = set(",;:，、；：—")


def pause_after(text: str) -> float:
    """Seconds of silence after a spoken piece: a breath after a sentence, a beat after a comma.
    (Every piece already ends with about 0.13 s of quiet from trimming.)"""
    t = (text or "").rstrip()
    while t and t[-1] in _CLOSERS:
        t = t[:-1].rstrip()
    if not t:
        return 0.0
    if t[-1] in _SENTENCE_END:
        return 0.2
    if t[-1] in _CLAUSE_END:
        return 0.04
    return 0.0


# ---------------------------------------------------------------- text helpers

_URL = re.compile(r"https?://\S+|www\.\S+")
_MARKDOWN = re.compile(r"[*_`#>|~]+")
_EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿️‍]+")
_TAGS = re.compile(r"\([^)]*\)|\[[^\]]*\]|（[^）]*）")
_SPACES = re.compile(r"\s+")
_WORDY = re.compile(r"\w")


def clean_for_speech(text: str) -> str:
    """What the voice should say: no links, emojis or markdown symbols."""
    t = _URL.sub(" ", text)
    t = _EMOJI.sub(" ", t)
    t = _MARKDOWN.sub(" ", t)
    t = _SPACES.sub(" ", t).strip()
    return t if _WORDY.search(t) else ""


def clean_transcript(text: str) -> str:
    """Drop sound tags such as (laughs) or [music]; empty when nothing was really said."""
    t = _SPACES.sub(" ", _TAGS.sub(" ", text or "")).strip()
    return t if _WORDY.search(t) else ""


_CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯豈-﫿]")
_STRONG_CJK = set("。！？；…\n")
_WEAK_CJK = set("，、：—")
_WESTERN = set(".!?;:,")
_CLOSERS = set("\"'”’)]）】」』")
_ABBREV = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "approx", "no", "fig", "mt"}


class Chunker:
    """Cut streamed chat text into pieces worth voicing: a short first piece so the avatar starts
    talking quickly, then whole sentences so the voice sounds natural."""

    FIRST = (8, 20, 70)    # (min length at a sentence end, min length at a comma, hard limit)
    LATER = (30, 90, 180)

    def __init__(self):
        self.buf = ""
        self.first = True

    def feed(self, text: str):
        self.buf += text
        out = []
        while True:
            cut = self._cut()
            if not cut:
                break
            piece, self.buf = self.buf[:cut].strip(), self.buf[cut:]
            if piece:
                out.append(piece)
                self.first = False
        return out

    def flush(self) -> str:
        piece, self.buf = self.buf.strip(), ""
        return piece

    @staticmethod
    def _abbreviation(b: str, i: int) -> bool:
        k = i
        while k > 0 and (b[k - 1].isalpha() or b[k - 1] == "."):
            k -= 1
        word = b[k:i].lower()
        return word in _ABBREV or (len(word) == 1 and word.isalpha())

    def _cut(self) -> int:
        b = self.buf
        n = len(b)
        strong_min, weak_min, hard = self.FIRST if self.first else self.LATER
        if _CJK.search(b):  # each CJK character carries about a syllable
            strong_min, weak_min, hard = max(2, strong_min * 2 // 5), weak_min * 2 // 5, hard * 2 // 5
        i = 0
        while i < n:
            ch = b[i]
            kind, end = None, i + 1
            if ch in _STRONG_CJK or ch in _WEAK_CJK:
                while end < n and b[end] in _CLOSERS:
                    end += 1
                kind = "strong" if ch in _STRONG_CJK else "weak"
            elif ch in _WESTERN:
                while end < n and (b[end] in _WESTERN or b[end] in _CLOSERS):
                    end += 1
                if end >= n:
                    break  # the next character decides whether this ends a sentence
                if b[end].isspace():
                    run = b[i:end]
                    if any(c in "!?" for c in run):
                        kind = "strong"
                    elif "." in run:
                        if not (run[0] == "." and self._abbreviation(b, i)):
                            # after a period, a lowercase word means an abbreviation such as
                            # "p.m. today", not a new sentence, so wait for that word
                            j = end
                            while j < n and b[j].isspace():
                                j += 1
                            if j >= n:
                                break
                            if not b[j].islower():
                                kind = "strong"
                    else:
                        kind = "weak"
            if kind:
                size = len(b[:end].strip())
                if size >= (strong_min if kind == "strong" else weak_min):
                    return end
            i = end
        if n >= hard:
            space = b.rfind(" ", 0, hard)
            return space if space > hard // 2 else hard
        return 0


# ---------------------------------------------------------------- API client

class CloudVoice:
    # A stalled service should hand over to a backup quickly instead of freezing the avatar.
    CHAT_TIMEOUT = httpx.Timeout(12.0, connect=3.0)    # longest wait between streamed pieces
    STT_TIMEOUT = httpx.Timeout(20.0, connect=3.0)
    TTS_TIMEOUT = httpx.Timeout(10.0, connect=3.0)

    def __init__(self, settings: Settings):
        self.s = settings
        headers = {"Authorization": f"Bearer {settings.api_key}"} if settings.api_key else {}
        self.http = httpx.AsyncClient(
            base_url=settings.base_url,
            headers=headers,
            timeout=httpx.Timeout(30.0, connect=5.0),
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16, keepalive_expiry=120.0),
        )

    async def aclose(self):
        await self.http.aclose()

    @staticmethod
    async def _fail(what: str, r: httpx.Response):
        detail = (await r.aread())[:300].decode("utf-8", "replace")
        raise ApiError(f"{what} HTTP {r.status_code}: {detail}")

    async def chat_stream(self, messages, model: str | None = None):
        body = {
            "model": model or self.s.llm_model,
            "messages": messages,
            "max_tokens": self.s.max_tokens,
            "temperature": self.s.temperature,
            "stream": True,
        }
        async with self.http.stream("POST", "/chat/completions", json=body, timeout=self.CHAT_TIMEOUT) as r:
            if r.status_code != 200:
                await self._fail("chat", r)
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    j = json.loads(data)
                except ValueError:
                    continue
                for choice in j.get("choices") or ():
                    piece = (choice.get("delta") or {}).get("content")
                    if piece:
                        yield piece

    async def transcribe(self, pcm: bytes, rate: int = 16000) -> str:
        x = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype="<i2")
        data = {"model": self.s.stt_model}
        if self.s.stt_language:
            data["language"] = self.s.stt_language
        files = {"file": ("speech.wav", wav_bytes(x, rate), "audio/wav")}
        r = await self.http.post("/audio/transcriptions", data=data, files=files, timeout=self.STT_TIMEOUT)
        if r.status_code != 200:
            await self._fail("speech-to-text", r)
        try:
            text = r.json().get("text", "")
        except ValueError:
            text = r.text
        return clean_transcript(text)

    async def speak(self, text: str, voice_index: int = 0, fallback: bool = False, pause: float = 0.0):
        """(16 kHz WAV for the face engine, WAV at the voice's own quality or None) of the text,
        trimmed of dead air and followed by `pause` seconds of silence.
        With fallback=True it uses the backup voice (DH_TTS_FALLBACK) when there is one."""
        entry = self.s.voices[voice_index % len(self.s.voices)]
        if fallback and self.s.tts_fallback:
            entry = self.s.tts_fallback
        _label, model, voice = entry
        body = {"model": model, "input": text, "response_format": "pcm"}
        if voice:
            body["voice"] = voice
        r = await self.http.post("/audio/speech", json=body, timeout=self.TTS_TIMEOUT)
        if r.status_code != 200:
            await self._fail("voice", r)
        rate = re.search(r"rate=(\d+)", r.headers.get("content-type", ""))
        return speech_wavs(r.content, int(rate.group(1)) if rate else self.s.tts_rate,
                           pause=pause, voice_copy=self.s.voice_hq)
