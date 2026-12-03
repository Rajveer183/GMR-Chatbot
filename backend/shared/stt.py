"""Speech-to-text for the mic button when the answer language is Auto-detect.

The browser's own speech recognition (Web Speech API) cannot detect a language: it
must be told one up front. With Auto-detect it was told English, so a Telugu question
came back as English-sounding words and the answer language was then detected from
that garbage. When a language IS picked in the dropdown the frontend keeps the browser
recognizer (live text while speaking); only Auto-detect records audio and sends it here.

Measured 26 Nov on 22 clips (two questions per chat language, Hinglish included):
  * Groq Whisper's own language label: 12/22. It called Bengali, Marathi, Gujarati and
    Punjabi "Hindi" and Malayalam "Croatian"; its avg_logprob does not flag those cases.
  * An LLM reading Whisper's transcript: at best 7/11 on the hard ones -- once the words
    are written in the wrong script too much is lost.
  * Gemini listening to the audio itself: 18/22, misses only Hindi-like short Gujarati /
    Marathi / Punjabi sentences.
So the language comes from Gemini hearing the audio (STT_LANGUAGE_MODEL), Whisper's
auto-detect runs alongside as the fallback, and the text is Gemini's transcript when it
is in that language's script, else Whisper transcribing again with the language fixed
(Gemini sometimes writes Indian languages in Latin letters).

3 Dec: for the Indian languages the text now comes first from a local open-source model,
AI4Bharat IndicConformer (voice_stt/server.py, LOCAL_STT_URL): 1.4% character errors on 16
clips in 8 languages vs Whisper's 20.7%. When it is off or down, the chain above is unchanged.
"""

from __future__ import annotations

import base64
import logging
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor

import requests

from shared import config, llm_gateway

log = logging.getLogger(__name__)

# Languages the chat answers in (gmr_agents/language.py LANGUAGES), by Whisper's
# language name and ISO code -- Whisper reports either depending on the server.
SUPPORTED = {
    "english": "en", "hindi": "hi", "bengali": "bn", "marathi": "mr", "tamil": "ta",
    "telugu": "te", "gujarati": "gu", "punjabi": "pa", "panjabi": "pa", "kannada": "kn", "malayalam": "ml",
}
_CODES = set(SUPPORTED.values())

# Whisper's usual mislabels for Indian speech: Hindi heard as Urdu / Nepali / Sanskrit
# (and written in that script), Bengali as Assamese. Anything else outside the list is
# most often accented English.
_FALLBACK_AS = {"urdu": "hi", "ur": "hi", "nepali": "hi", "ne": "hi", "sanskrit": "hi", "sa": "hi",
                "assamese": "bn", "as": "bn"}

# Unicode block of each language's own script (None = Latin).
_SCRIPT = {"en": None, "hi": (0x0900, 0x097F), "mr": (0x0900, 0x097F), "bn": (0x0980, 0x09FF),
           "pa": (0x0A00, 0x0A7F), "gu": (0x0A80, 0x0AFF), "ta": (0x0B80, 0x0BFF),
           "te": (0x0C00, 0x0C7F), "kn": (0x0C80, 0x0CFF), "ml": (0x0D00, 0x0D7F)}

MAX_BYTES = 20 * 1024 * 1024   # Groq's free tier takes up to 25 MB per file


def available() -> bool:
    return bool(config.GROQ_API_KEY and config.GROQ_BASE_URL)


def _language_code(name: str | None) -> str | None:
    key = (name or "").strip().lower()
    return SUPPORTED.get(key) or (key if key in _CODES else None)


def _clean(text: object) -> str:
    return " ".join(str(text or "").split())


def in_script(text: str, language: str) -> bool:
    """Most of the text's letters are in the language's own script (Latin for English)."""
    # Vowel signs (matras) are combining marks, not letters, but they are the script too.
    letters = [c for c in text if c.isalpha() or unicodedata.category(c).startswith("M")]
    if not letters or language not in _SCRIPT:
        return False
    block = _SCRIPT[language]
    if block is None:
        hits = sum(c.isascii() for c in letters)
    else:
        hits = sum(block[0] <= ord(c) <= block[1] for c in letters)
    return hits >= 0.6 * len(letters)


def _retry_after(value: str | None) -> float | None:
    try:
        return max(0.0, float(value)) if value else 1.0
    except ValueError:
        return None


def _whisper(audio: bytes, filename: str, content_type: str, language: str | None) -> dict | None:
    data = {"model": config.GROQ_STT_MODEL, "response_format": "verbose_json", "temperature": "0"}
    if language:
        data["language"] = language
    for attempt in range(2):
        try:
            response = requests.post(
                f"{config.GROQ_BASE_URL}/audio/transcriptions",
                headers={"Authorization": f"Bearer {config.GROQ_API_KEY}"},
                data=data,
                files={"file": (filename, audio, content_type or "application/octet-stream")},
                timeout=config.GROQ_STT_TIMEOUT,
            )
        except requests.RequestException as exc:
            log.warning("speech-to-text request failed: %s", exc)
            return None
        # Per-minute limit (about 20 clips a minute on the free tier): one short wait, then give up.
        wait = _retry_after(response.headers.get("retry-after")) if response.status_code == 429 else None
        if attempt == 0 and wait is not None and wait <= 5:
            time.sleep(wait)
            continue
        break
    if response.status_code != 200:
        log.warning("speech-to-text HTTP %s: %s", response.status_code, response.text[:300])
        return None
    try:
        return response.json()
    except ValueError:
        log.warning("speech-to-text returned non-JSON: %s", response.text[:200])
        return None


# Languages the local IndicConformer service (voice_stt/server.py) transcribes; English stays with Whisper.
_LOCAL_LANGUAGES = {"hi", "bn", "mr", "ta", "te", "gu", "pa", "kn", "ml"}
# A machine-wide HTTP(S)_PROXY / ALL_PROXY with no NO_PROXY (seen on a dev laptop) routes even
# 127.0.0.1 through the proxy, which mangles the request (404). The service is local: never proxy it.
_LOCAL_SESSION = requests.Session()
_LOCAL_SESSION.trust_env = False


def _local(audio: bytes, filename: str, content_type: str, language: str) -> str:
    """The clip's text from the local open-source IndicConformer, or "" (off, unreachable, slow,
    or an audio format it can't decode) so the next candidate is tried. 3 Dec on 16 clips in
    8 languages: 1.4% character errors vs Whisper's 20.7%, ~0.5 s on a laptop CPU."""
    if not config.LOCAL_STT_URL or language not in _LOCAL_LANGUAGES:
        return ""
    try:
        response = _LOCAL_SESSION.post(f"{config.LOCAL_STT_URL}/transcribe", data={"language": language},
                                 files={"file": (filename, audio, content_type or "application/octet-stream")},
                                 timeout=config.LOCAL_STT_TIMEOUT or 8)
    except requests.RequestException as exc:
        log.info("local speech-to-text unavailable: %s", exc)
        return ""
    if response.status_code != 200:
        log.warning("local speech-to-text HTTP %s: %s", response.status_code, response.text[:200])
        return ""
    try:
        return _clean(response.json().get("text"))
    except (ValueError, AttributeError):
        return ""


_HEAR_SYSTEM = (
    "Listen to the audio: one spoken question for an electricity-meter analytics chatbot. "
    "Identify the language spoken and transcribe it exactly, in that language's own script "
    "(English words used inside an Indian-language sentence stay as they are said). "
    "Reply with JSON only: {\"language\": \"<code>\", \"text\": \"<transcript>\"}, code one of "
    "en, hi, bn, mr, ta, te, gu, pa, kn, ml. Write the transcript as plain characters, never "
    "\\u escape codes. "
    "Do not default to Hindi: Marathi, Gujarati, Punjabi and Bengali share many words with "
    "Hindi, so decide by the grammar words and verb endings you hear (Marathi: aahe/aahet, "
    "kiti, madhye, -la/-chi; Gujarati: chhe, ketla/ketli, ma, -nu/-ni; Punjabi: vich, kinne, "
    "han/hai, -da/-di; Bengali: aachhe, koto, -gulo/-guli, hoyechhe). Hindi uses hai/hain, "
    "kitne, mein, ka/ki/ke. Pick hi only when the grammar is Hindi."
)

_AUDIO_FORMATS = {"audio/wav": "wav", "audio/x-wav": "wav", "audio/wave": "wav", "audio/mpeg": "mp3", "audio/mp3": "mp3"}


def _hear(audio: bytes, content_type: str) -> dict | None:
    """{"language": code, "text": ...} from the audio model hearing the clip, or None."""
    spec = (config.STT_LANGUAGE_MODEL or "").strip()
    fmt = _AUDIO_FORMATS.get((content_type or "").split(";")[0].strip().lower())
    if not spec or ":" not in spec or fmt is None:
        return None
    provider, model = spec.split(":", 1)
    base, key = config.PROVIDERS.get(provider, ("", ""))
    if not base or not key:
        return None
    payload = {
        "model": model, "temperature": 0,
        "messages": [{"role": "system", "content": _HEAR_SYSTEM},
                     {"role": "user", "content": [{"type": "input_audio", "input_audio": {
                         "data": base64.b64encode(audio).decode("ascii"), "format": fmt}}]}],
    }
    effort = config.PROVIDER_REASONING_EFFORT.get(provider)
    if effort:
        payload["reasoning_effort"] = effort
    try:
        response = requests.post(f"{base}/chat/completions", headers={"Authorization": f"Bearer {key}"},
                                 json=payload, timeout=config.GROQ_STT_TIMEOUT)
        if response.status_code != 200:
            log.warning("speech language check HTTP %s: %s", response.status_code, response.text[:200])
            return None
        content = response.json()["choices"][0]["message"]["content"]
    except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as exc:
        log.warning("speech language check failed: %s", exc)
        return None
    return _parse_heard(content)


_LANGUAGE_FIELD = re.compile(r'"language"\s*:\s*"([A-Za-z]+)"')


def _parse_heard(content: object) -> dict | None:
    data = llm_gateway.extract_json(content if isinstance(content, str) else None)
    if isinstance(data, dict):
        code = _language_code(str(data.get("language")))
        return {"language": code, "text": _clean(data.get("text"))} if code else None
    # Seen live: the right language, but the transcript written as \u escapes with one cut short
    # ("\u0dാ"), so the JSON does not parse. Keep the language; the text is not trusted
    # (Whisper then transcribes in that language).
    match = _LANGUAGE_FIELD.search(content) if isinstance(content, str) else None
    code = _language_code(match.group(1)) if match else None
    if code:
        log.info("speech language check: broken JSON, language %s kept, text dropped", code)
        return {"language": code, "text": ""}
    log.warning("speech language check: no usable reply: %s", str(content)[:200])
    return None


def transcribe(audio: bytes, filename: str = "speech.wav", content_type: str = "audio/wav") -> dict | None:
    """{"text": ..., "language": "te"} for the recorded question, or None when it can't be
    transcribed. The language is always one the chat answers in."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        heard_job = pool.submit(_hear, audio, content_type)
        whisper = _whisper(audio, filename, content_type, None)
        heard = heard_job.result()
    whisper_label = str((whisper or {}).get("language") or "").strip().lower()
    whisper_code = _language_code(whisper_label)
    if heard:
        code = heard["language"]
    elif whisper is not None:
        code = whisper_code or _FALLBACK_AS.get(whisper_label, "en")
    else:
        return None
    # The text: the first candidate written in the language's own script. Each source fails
    # some language -- Gemini writes Latin letters or broken JSON, Whisper forced to Malayalam
    # wrote Gurmukhi -- so the later (extra-call) ones are only tried when needed. The local
    # IndicConformer goes first for Indian languages: it is trained on them and far more exact.
    candidates = [
        ("indicconformer", lambda: _local(audio, filename, content_type, code)),
        ("audio model", lambda: (heard or {}).get("text") or ""),
        ("whisper", lambda: _clean(whisper.get("text")) if whisper is not None and whisper_code == code else ""),
        (f"whisper as {code}", lambda: _clean((_whisper(audio, filename, content_type, code) or {}).get("text"))),
        ("audio model again", lambda: ((_hear(audio, content_type) if heard else None) or {}).get("text") or ""),
    ]
    text, source, seen = "", "best effort", []
    for name, get in candidates:
        got = get()
        if got and in_script(got, code):
            text, source = got, name
            break
        seen.append(got)
    else:
        text = next((t for t in seen if t), "")
    log.info("speech-to-text: %s (audio model %s, whisper %r), text from %s, %d chars",
             code, heard and heard["language"], whisper_label, source, len(text))
    return {"text": text, "language": code}
