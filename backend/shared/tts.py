"""Groq text-to-speech for the answer's "Play" button.

Every answer is written through shared/llm_gateway.py; this module only turns
already-written text into audio.

The Orpheus voice model generates audio token by token like an LLM, and on
long inputs it loses its place: it skips sentences, repeats a row, or trails
off into gibberish (a 600-char answer came back as 86s of audio reading one
sub-division five times). So the text is (1) rewritten into plain speakable
English -- no markup, symbols, ISO dates or "a / b" paths -- and (2) sent as
short sentence-sized chunks, which the model reads faithfully, and the clips
are joined back into one WAV.
"""

from __future__ import annotations

import html
import logging
import re
import struct
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import requests

from shared import config

log = logging.getLogger(__name__)


def available() -> bool:
    # The Microsoft voices need no key; the Groq voice needs the LLM key.
    return config.TTS_ENGINE == "edge" or config.LLM_ENABLED


# --- Text -> speakable text -------------------------------------------------

_MONTHS = ["January", "February", "March", "April", "May", "June", "July",
           "August", "September", "October", "November", "December"]

_NEUTRAL_CHARS = {
    " ": " ", " ": " ", " ": " ", "​": "",
    "‐": "-", "‑": "-", "‒": "-",
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "•": ". ", "·": ", ", "…": ".",
    "−": "-",
}
# Spelled out in English only: in a Telugu answer "at least" / "rupees" would be English
# words in the middle of Telugu -- that language's voice reads the symbol in its own words.
_ENGLISH_CHARS = {
    "≥": " at least ", "≤": " at most ", "→": " to ", "←": " from ",
    "₹": " rupees ", "×": " times ",
}
_CHAR_MAP = {**_NEUTRAL_CHARS, **_ENGLISH_CHARS}
_CHAR_RE = re.compile("|".join(map(re.escape, _CHAR_MAP)))
_NEUTRAL_CHAR_RE = re.compile("|".join(map(re.escape, _NEUTRAL_CHARS)))

# Ordered rewrites: (pattern, replacement). Each fixes something the voice
# model either reads wrongly ("slash", "underscore") or silently drops.
# Markup and layout: every language.
_MARKUP_RULES: list[tuple[re.Pattern[str], Any]] = [
    # HTML / markdown markup.
    (re.compile(r"<[^>\n]{1,200}>"), " "),
    (re.compile(r"\[([^\]]*)\]\([^)]*\)"), r"\1"),                 # [text](link)
    (re.compile(r"\*\*|__|`+|~~"), ""),
    (re.compile(r"^\s{0,3}#{1,6}\s*", re.M), ""),                     # headings
    (re.compile(r"^\s*(?:[-*+]|\d{1,2}[.)])\s+", re.M), ""),          # list bullets
    (re.compile(r"^\s*\|?\s*:?-{3,}.*$", re.M), ""),                  # table rule rows
    # Square brackets are vocal directions to Orpheus ("[cheerful]"): never send them.
    (re.compile(r"\[([^\]]*)\]"), r"(\1)"),
    # A line break ends a sentence.
    (re.compile(r"(?<![.!?:;,])[ \t]*\n+"), ". "),
    (re.compile(r"\n+"), " "),
]
# Symbols, dates and ranges spelled out in English words: English answers only.
_ENGLISH_RULES: list[tuple[re.Pattern[str], Any]] = [
    # Dates: 2026-07-01 -> 1 July 2026; 2026-07 -> July 2026.
    (re.compile(r"\b(\d{4})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\b"),
     lambda m: f"{int(m[3])} {_MONTHS[int(m[2]) - 1]} {m[1]}"),
    (re.compile(r"\b(\d{4})-(0[1-9]|1[0-2])\b(?!-)"),
     lambda m: f"{_MONTHS[int(m[2]) - 1]} {m[1]}"),
    # Comparisons and arrows.
    (re.compile(r"\s*>=\s*"), " at least "),
    (re.compile(r"\s*<=\s*"), " at most "),
    (re.compile(r"\s*-+>\s*"), " to "),
    (re.compile(r"\s+>\s+"), " more than "),
    (re.compile(r"\s+<\s+"), " less than "),
    # Ranges: "3-30 days" / "3–30" -> "3 to 30".
    (re.compile(r"(?<![\d.\w-])(\d{1,3})\s?[–-]\s?(\d{1,3})\b(?![-\w])"), r"\1 to \2"),
    (re.compile(r"\s*[–—]\s*"), ", "),
    # Signs and units.
    (re.compile(r"(?<![\w.])-(?=\d)"), "minus "),
    (re.compile(r"(?<=\d)\s?%"), " percent"),
    (re.compile(r"(?<=\d)\s?Cr\b"), " crore"),
    (re.compile(r"(?<=\d)\s?L\b"), " lakh"),
    (re.compile(r"~\s*(?=\d)"), "about "),
    (re.compile(r"\s*&\s*"), " and "),
]
# Layout symbols and punctuation tidying: every language.
_TIDY_RULES: list[tuple[re.Pattern[str], Any]] = [
    # "AGRA / EDC AGRA" is a path, not a fraction: pause instead of "slash".
    (re.compile(r"(?<=[A-Za-z)])\s*/\s*|\s*/\s*(?=[A-Za-z(])"), ", "),
    (re.compile(r"\s*\|\s*"), ", "),
    (re.compile(r"_+"), " "),
    (re.compile(r"[#*~^=\\{}<>]"), " "),   # after _COMPARISON_SIGNS for other languages
    # Tidy the punctuation the rules above leave behind.
    (re.compile(r"\(\s*\)"), ""),
    (re.compile(r"\s+([,.;:!?])"), r"\1"),
    (re.compile(r"([,;:])(?:\s*[,;:])+"), r"\1"),
    (re.compile(r"[,;:]\s*([.!?])"), r"\1"),
    (re.compile(r"([.!?])(?:\s*[.,;:])+"), r"\1"),
    (re.compile(r"\s+"), " "),
]


# Other languages keep comparison signs as symbols their own voice reads ("≥ 30" in Telugu
# words) instead of the tidy step deleting "<" / ">" / "=".
_COMPARISON_SIGNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\s*>=\s*"), " ≥ "), (re.compile(r"\s*<=\s*"), " ≤ "),
    (re.compile(r"\s*-+>\s*"), " → "), (re.compile(r"\s+>\s+"), " > "), (re.compile(r"\s+<\s+"), " < "),
]
_LOOSE_SYMBOLS = re.compile(r"[#*~^=\\{}]")
# "2026-இல்" / "2026-এ": a case ending joined to a number. The Tamil voice read the hyphen
# as "minus" (seen 26 Nov); without it the number and its ending read naturally.
_NUMBER_SUFFIX_HYPHEN = re.compile(r"(?<=\d)-(?=[^\W\d_])")


def speakable(text: str, language: str = "en") -> str:
    """The text as the voice should say it: no markup, and for English symbols / dates /
    ranges spelled out. Other languages keep them: their voice reads them in that language,
    where English words ("percent", "to") would be read out as English mid-sentence."""
    out = html.unescape(text or "")
    english = language in ("", "en")
    if english:
        out = _CHAR_RE.sub(lambda m: _CHAR_MAP[m.group(0)], out)
    else:
        out = _NEUTRAL_CHAR_RE.sub(lambda m: _NEUTRAL_CHARS[m.group(0)], out)
    for pattern, repl in _MARKUP_RULES:
        out = pattern.sub(repl, out)
    if english:
        rules = _ENGLISH_RULES + _TIDY_RULES
    else:
        out = _NUMBER_SUFFIX_HYPHEN.sub("", out)
        for pattern, repl in _COMPARISON_SIGNS:
            out = pattern.sub(repl, out)
        # The tidy rules minus the one that deletes "<" / ">" (kept as comparison signs).
        rules = [(p, r) if p.pattern != r"[#*~^=\\{}<>]" else (_LOOSE_SYMBOLS, " ") for p, r in _TIDY_RULES]
    for pattern, repl in rules:
        out = pattern.sub(repl, out)
    return out.strip(" ,;:")


def _cap(text: str, limit: int) -> str:
    """Groq bills per character: cut long answers at a sentence boundary."""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    if end >= limit // 2:
        return cut[: end + 1]
    return cut.rsplit(" ", 1)[0] + "."


def _split_long(piece: str, size: int) -> list[str]:
    """A sentence longer than one chunk: break at commas, then at words."""
    out: list[str] = []
    current = ""
    for part in re.split(r"(?<=[,;:])\s+", piece):
        while len(part) > size:
            head = part[:size].rsplit(" ", 1)[0] or part[:size]
            out.append(head)
            part = part[len(head):].strip()
        if current and len(current) + 1 + len(part) > size:
            out.append(current)
            current = part
        else:
            current = f"{current} {part}".strip()
    if current:
        out.append(current)
    return out


def chunk_text(text: str, size: int) -> list[str]:
    """Whole sentences packed into chunks of at most `size` characters."""
    chunks: list[str] = []
    current = ""
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if not sentence:
            continue
        pieces = [sentence] if len(sentence) <= size else _split_long(sentence, size)
        for piece in pieces:
            if current and len(current) + 1 + len(piece) > size:
                chunks.append(current)
                current = piece
            else:
                current = f"{current} {piece}".strip()
    if current:
        chunks.append(current)
    return chunks


def _prepare_tts_text(text: str) -> str:
    return _cap(speakable(text), config.GROQ_TTS_MAX_CHARS)


# --- WAV joining --------------------------------------------------------------

def _wav_parts(wav: bytes) -> tuple[bytes, bytes] | None:
    """(fmt chunk body, PCM data). Groq streams its WAVs, so the RIFF and data
    sizes are 0xFFFFFFFF placeholders: the data runs to the end of the file."""
    if len(wav) < 12 or wav[:4] != b"RIFF" or wav[8:12] != b"WAVE":
        return None
    pos, fmt = 12, None
    while pos + 8 <= len(wav):
        cid, size = wav[pos:pos + 4], struct.unpack("<I", wav[pos + 4:pos + 8])[0]
        body = pos + 8
        if cid == b"data":
            end = len(wav) if size == 0xFFFFFFFF else min(len(wav), body + size)
            return (fmt, wav[body:end]) if fmt else None
        if cid == b"fmt ":
            fmt = wav[body:body + size]
        pos = body + size + (size & 1)
    return None


def _join_wavs(clips: list[bytes]) -> bytes | None:
    parts = [_wav_parts(c) for c in clips]
    if not parts or any(p is None for p in parts):
        return clips[0] if len(clips) == 1 else None
    fmt = parts[0][0]
    channels, rate, _, _, bits = struct.unpack("<HIIHH", fmt[2:16])
    frame = channels * bits // 8
    gap = b"\x00" * (int(rate * 0.12) * frame)  # a short breath between chunks
    pcm = gap.join(p[1][: len(p[1]) - len(p[1]) % frame] for p in parts)
    return (b"RIFF" + struct.pack("<I", 4 + 8 + len(fmt) + 8 + len(pcm)) + b"WAVE"
            + b"fmt " + struct.pack("<I", len(fmt)) + fmt
            + b"data" + struct.pack("<I", len(pcm)) + pcm)


# --- Synthesis ------------------------------------------------------------------

# Audio per chunk is cached, so replaying an answer (or one that shares
# sentences with it) costs nothing.
_TTS_CACHE: OrderedDict[str, bytes] = OrderedDict()
_TTS_CACHE_SIZE = config.GROQ_TTS_CACHE_SIZE
_TTS_CACHE_LOCK = threading.Lock()
_RETRY_IN_RE = re.compile(r"try again in ([\d.]+)\s*(ms|s)")


def _cached_chunk(chunk: str) -> bytes | None:
    with _TTS_CACHE_LOCK:
        audio = _TTS_CACHE.get(chunk)
        if audio is not None:
            _TTS_CACHE.move_to_end(chunk)
        return audio


def _store_chunk(chunk: str, audio: bytes) -> None:
    with _TTS_CACHE_LOCK:
        _TTS_CACHE[chunk] = audio
        while len(_TTS_CACHE) > _TTS_CACHE_SIZE:
            _TTS_CACHE.popitem(last=False)


def _speak_chunk(chunk: str) -> bytes | None:
    audio = _cached_chunk(chunk)
    if audio is None:
        audio = _synthesize(chunk)
        if audio:
            _store_chunk(chunk, audio)
    return audio


def text_to_speech(text: str) -> bytes | None:
    """Synthesize speech for the summary "Play" button. Returns WAV bytes."""
    if not config.GROQ_API_KEY:
        return None
    clean = _prepare_tts_text(text or "")
    if not clean:
        return None
    chunks = chunk_text(clean, max(60, config.GROQ_TTS_CHUNK_CHARS))
    log.info("Groq TTS: %d chars in %d chunk(s).", len(clean), len(chunks))
    with ThreadPoolExecutor(max_workers=min(4, len(chunks))) as pool:
        clips = list(pool.map(_speak_chunk, chunks))
    if any(c is None for c in clips):
        # A gap would silently drop part of the answer -- fail instead.
        return None
    return _join_wavs(clips)


def _synthesize(clean: str) -> bytes | None:
    payload: dict[str, Any] = {
        "model": config.GROQ_TTS_MODEL,
        "input": clean,
        "voice": config.GROQ_TTS_VOICE,
        "response_format": "wav",
    }
    try:
        payload["speed"] = float(config.GROQ_TTS_SPEED)
    except (TypeError, ValueError):
        pass

    for attempt in range(3):
        try:
            response = requests.post(
                f"{config.GROQ_BASE_URL}/audio/speech",
                headers={
                    "Authorization": f"Bearer {config.GROQ_API_KEY}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=config.GROQ_TTS_TIMEOUT,
            )
        except Exception as exc:
            log.warning("Groq TTS error: %s", exc)
            return None
        if response.status_code == 200:
            return response.content
        if response.status_code == 429 and attempt < 2:
            # The per-minute character budget is small: wait it out briefly. The
            # daily one ("try again in 28m") fails at once -- the Play button
            # then reads the answer with the browser's own voice.
            m = _RETRY_IN_RE.search(response.text)
            wait = (float(m[1]) / (1000 if m[2] == "ms" else 1)) if m else 5.0
            if wait <= 10:
                time.sleep(wait + 0.5)
                continue
        log.warning("Groq TTS failed [%s]: %s", response.status_code, response.text[:400])
        return None
    return None


# --- Microsoft neural voices (every chat language but Punjabi) -------------------
#
# Measured 26 Nov (an answer-style paragraph per language, each recording checked
# against its text by an audio model): Microsoft's neural voices read the text as
# written in 9/10 languages, where Orpheus is English-only and skips / repeats on long
# text, and Gemini TTS changed numbers ("87" -> "87 percent", 1,342 -> 1,00,032 in
# Kannada) and translated Hinglish into English. The voices stream MP3, so playback
# starts within about a second instead of after the whole answer is synthesised.
# They are reached through the `edge-tts` package (the endpoint behind Edge's Read
# Aloud, no key); the same voices are sold officially as Azure Speech.

EDGE_VOICES = {
    "en": "en-IN-NeerjaNeural", "hinglish": "hi-IN-SwaraNeural", "hi": "hi-IN-SwaraNeural",
    "bn": "bn-IN-TanishaaNeural", "mr": "mr-IN-AarohiNeural", "ta": "ta-IN-PallaviNeural",
    "te": "te-IN-ShrutiNeural", "gu": "gu-IN-DhwaniNeural", "kn": "kn-IN-SapnaNeural",
    "ml": "ml-IN-SobhanaNeural",
}
LANGUAGES = set(EDGE_VOICES) | {"pa"}


def prepare(text: str, language: str) -> str:
    """The text the voice reads, capped at TTS_MAX_CHARS (at a sentence end)."""
    english = language in ("", "en", "hinglish")
    return _cap(speakable(text, "en" if english else language), config.TTS_MAX_CHARS)


def _cache_get(key: str) -> bytes | None:
    return _cached_chunk(key)


async def _edge_stream(text: str, voice: str):
    import edge_tts  # imported here: only the voice endpoint needs it

    communicate = edge_tts.Communicate(text, voice, rate=config.TTS_RATE or "+0%")
    async for chunk in communicate.stream():
        if chunk.get("type") == "audio" and chunk.get("data"):
            yield chunk["data"]


def _gemini_tts(text: str) -> bytes | None:
    """WAV from Gemini TTS -- only for Punjabi, which has no Microsoft voice."""
    model = (config.TTS_GEMINI_MODEL or "").strip()
    base, key = config.PROVIDERS.get("gemini", ("", ""))
    if not model or not key:
        return None
    native = (base or "https://generativelanguage.googleapis.com/v1beta/openai").rsplit("/openai", 1)[0]
    try:
        response = requests.post(
            f"{native}/models/{model.removeprefix('models/')}:generateContent", params={"key": key},
            json={"contents": [{"parts": [{"text": text}]}],
                  "generationConfig": {"responseModalities": ["AUDIO"], "speechConfig": {
                      "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Kore"}}}}},
            timeout=config.GROQ_TTS_TIMEOUT)
        if response.status_code != 200:
            log.warning("Gemini TTS HTTP %s: %s", response.status_code, response.text[:300])
            return None
        import base64

        inline = response.json()["candidates"][0]["content"]["parts"][0]["inlineData"]
        pcm = base64.b64decode(inline["data"])
    except Exception as exc:  # a failed voice falls back to the browser's own
        log.warning("Gemini TTS failed: %s", exc)
        return None
    rate = 24000
    m = re.search(r"rate=(\d+)", inline.get("mimeType", ""))
    if m:
        rate = int(m[1])
    return (b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVE"
            + b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16)
            + b"data" + struct.pack("<I", len(pcm)) + pcm)


async def speech(text: str, language: str):
    """(media type, async iterator of audio bytes) for the Play button, or None when no voice
    could start. The first audio bytes are already fetched, so a failure shows up here
    (and the browser voice takes over) rather than as a broken stream."""
    import asyncio

    language = language if language in LANGUAGES else "en"
    clean = prepare(text, language)
    if not clean:
        return None
    voice = EDGE_VOICES.get(language)
    if config.TTS_ENGINE == "groq" and language in ("en", "hinglish"):
        voice = None
    key = f"{voice or config.TTS_ENGINE}|{language}|{clean}"
    cached = _cache_get(key)
    if cached is not None:
        media = "audio/mpeg" if voice else "audio/wav"

        async def replay():
            yield cached
        return media, replay()

    if voice:
        source = _edge_stream(clean, voice)
        try:
            first = await asyncio.wait_for(source.__anext__(), timeout=config.GROQ_TTS_TIMEOUT)
        except (StopAsyncIteration, Exception) as exc:  # noqa: BLE001 -- any failure = no voice
            log.warning("Microsoft voice %s failed to start: %s", voice, exc)
            await source.aclose()
            return None
        log.info("TTS: %s, %d chars, streaming", voice, len(clean))

        async def stream():
            parts = [first]
            yield first
            async for chunk in source:
                parts.append(chunk)
                yield chunk
            _store_chunk(key, b"".join(parts))   # complete clips only: replays cost nothing
        return "audio/mpeg", stream()

    # No streaming voice: Punjabi (Gemini TTS) or English on the Groq voice.
    audio = await asyncio.to_thread(_gemini_tts if language == "pa" else text_to_speech, clean)
    if not audio:
        return None
    _store_chunk(key, audio)
    log.info("TTS: %s, %d chars, %s", language, len(clean), "gemini" if language == "pa" else "groq")

    async def whole():
        yield audio
    return "audio/wav", whole()
