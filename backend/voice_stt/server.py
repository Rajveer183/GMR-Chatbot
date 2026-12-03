"""Local open-source speech-to-text for the mic: AI4Bharat IndicConformer 600M (MIT), CPU.

Runs in its OWN virtualenv (torch / transformers stay out of the backend's) and listens on
127.0.0.1 only. The backend (shared/stt.py) sends it the recorded question once the spoken
language is known; if this service is down or slow the backend falls back to Groq Whisper.

    py -3.11 -m venv voice_stt/.venv
    voice_stt/.venv/Scripts/python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
    voice_stt/.venv/Scripts/python -m pip install -r voice_stt/requirements.txt
    voice_stt/.venv/Scripts/python voice_stt/server.py            # from backend/, port 8090

The model files are gated on Hugging Face (accept the terms once, HF_TOKEN in backend/.env);
they download on the first start into outputs/models, pinned to MODEL_REVISION. The model's
own loader (model_onnx.py) is imported from that pinned local copy -- never trust_remote_code.

Measured 3 Dec 2026 on an i5-1145G7 (4 cores), 16 clips in 8 languages (~3.8 s each):
CTC decoding 0.55 s average, 1.4% character errors (Groq Whisper large-v3: 20.7%, and
Malayalam came back in Gurmukhi script); ~2.6 GB RAM, ~7 s to load.
"""

from __future__ import annotations

import importlib.util
import io
import json
import logging
import os
import threading
import time

import numpy as np
import soundfile as sf
import torch
import torchaudio
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_REPO = "ai4bharat/indic-conformer-600m-multilingual"
MODEL_REVISION = "2a77d305038dfc502fd9464e7d028b90381976cb"   # the version whose model_onnx.py was reviewed
CACHE_DIR = os.path.join(BACKEND, "outputs", "models")
LANGUAGES = {"hi", "bn", "mr", "ta", "te", "gu", "pa", "kn", "ml"}   # the chat's Indian languages
MAX_SECONDS = 60
RATE = 16000

log = logging.getLogger("voice_stt")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def _token() -> str | None:
    token = os.environ.get("HF_TOKEN")
    if token:
        return token.strip()
    try:
        from dotenv import dotenv_values
        return (dotenv_values(os.path.join(BACKEND, ".env")).get("HF_TOKEN") or "").strip() or None
    except Exception:
        return None


def _snapshot() -> str:
    from huggingface_hub import snapshot_download

    patterns = ["assets/*", "config.json", "model_onnx.py"]
    try:   # already downloaded: no network, no token needed
        return snapshot_download(MODEL_REPO, revision=MODEL_REVISION, cache_dir=CACHE_DIR,
                                 allow_patterns=patterns, local_files_only=True)
    except Exception:
        log.info("downloading %s@%s (~2.4 GB) into %s", MODEL_REPO, MODEL_REVISION[:8], CACHE_DIR)
        return snapshot_download(MODEL_REPO, revision=MODEL_REVISION, cache_dir=CACHE_DIR,
                                 allow_patterns=patterns, token=_token())


def _load():
    folder = _snapshot()
    spec = importlib.util.spec_from_file_location("indic_model_onnx", os.path.join(folder, "model_onnx.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with open(os.path.join(folder, "config.json"), encoding="utf-8") as fh:
        cfg = {k: v for k, v in json.load(fh).items() if k != "auto_map"}
    model = module.IndicASRModel(module.IndicASRConfig(ts_folder=folder, FRAME_DURATION_MS=0.08, **cfg)).eval()
    with torch.inference_mode():
        model(torch.zeros(1, RATE), "hi", "ctc")   # warm-up: the first call is slower
    return model


torch.set_num_threads(os.cpu_count() or 4)
app = FastAPI(title="voice_stt")
_MODEL = {"model": None}
_LOCK = threading.Lock()   # one clip at a time: parallel runs would only fight over the CPU cores


@app.on_event("startup")
def _startup() -> None:
    started = time.perf_counter()
    _MODEL["model"] = _load()
    log.info("IndicConformer ready in %.1fs", time.perf_counter() - started)


@app.get("/health")
def health() -> dict:
    return {"ok": _MODEL["model"] is not None, "model": MODEL_REPO, "revision": MODEL_REVISION[:8],
            "languages": sorted(LANGUAGES)}


@app.post("/transcribe")
def transcribe(file: UploadFile = File(...), language: str = Form(...)) -> dict:
    model = _MODEL["model"]
    if model is None:
        raise HTTPException(status_code=503, detail="model still loading")
    if language not in LANGUAGES:
        raise HTTPException(status_code=400, detail=f"unsupported language {language!r}")
    try:
        audio, rate = sf.read(io.BytesIO(file.file.read()), dtype="float32")
    except Exception as exc:   # e.g. WebM: the frontend sends 16 kHz WAV, anything else is the caller's fallback
        raise HTTPException(status_code=415, detail=f"cannot decode audio: {exc}") from exc
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if not len(audio):
        raise HTTPException(status_code=400, detail="empty audio")
    if len(audio) / rate > MAX_SECONDS:
        raise HTTPException(status_code=413, detail="recording too long")
    wav = torch.from_numpy(np.ascontiguousarray(audio))[None]
    if rate != RATE:
        wav = torchaudio.functional.resample(wav, rate, RATE)
    started = time.perf_counter()
    with _LOCK, torch.inference_mode():
        text = model(wav, language, "ctc")   # CTC: faster than RNNT and as accurate on our clips
    ms = (time.perf_counter() - started) * 1000
    log.info("transcribed %.1fs of %s in %.0f ms", wav.shape[-1] / RATE, language, ms)
    return {"text": " ".join(str(text).split()), "language": language, "ms": round(ms)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("VOICE_STT_PORT", "8090")))
