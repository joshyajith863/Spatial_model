"""Offline speech-to-text with faster-whisper (optional).

Runs on the laptop's CPU (int8), so voice works in a VR headset browser that
has no speech recognition of its own, and nothing leaves the machine. When
faster-whisper is not installed the web pages fall back to the browser's own
Web Speech API (Chrome/Edge; it sends audio to the browser vendor).

    pip install faster-whisper          # first use downloads the model (~140 MB for base.en)

Settings (environment):
    WHISPER_MODEL   tiny.en | base.en (default) | small.en | base | small ...
                    ".en" models are English-only and faster; plain ones also
                    understand other languages.
    WHISPER_DEVICE  cpu (default) | cuda
    USE_WHISPER=0   turn it off even when installed
"""

from __future__ import annotations

import os
import tempfile
import threading
import time

_model = None
_model_name = None
_lock = threading.Lock()
_last_error: str | None = None


def model_name() -> str:
    return os.getenv("WHISPER_MODEL", "base.en").strip() or "base.en"


def installed() -> bool:
    try:
        import faster_whisper  # noqa: F401
    except Exception:
        return False
    return True


def enabled() -> bool:
    if os.getenv("USE_WHISPER", "").strip().lower() in {"0", "false", "no", "off"}:
        return False
    return installed()


def _load():
    global _model, _model_name, _last_error
    name = model_name()
    with _lock:
        if _model is not None and _model_name == name:
            return _model
        from faster_whisper import WhisperModel

        device = os.getenv("WHISPER_DEVICE", "cpu")
        compute = "int8" if device == "cpu" else "float16"
        try:
            _model = WhisperModel(name, device=device, compute_type=compute)
            _model_name = name
            _last_error = None
        except Exception as exc:  # noqa: BLE001 - surfaced in status()
            _last_error = f"{type(exc).__name__}: {exc}"
            raise
        return _model


def transcribe(audio: bytes, prompt: str | None = None, suffix: str = ".webm") -> dict:
    """Text from a short recording (webm/ogg/wav/mp4 - anything ffmpeg/PyAV reads).

    `prompt` biases the vocabulary: the plan's room names go here so "sauna"
    or "KHH" come out spelled the way the plan spells them.
    """
    global _last_error
    model = _load()
    started = time.perf_counter()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
        handle.write(audio)
        path = handle.name
    try:
        segments, info = model.transcribe(
            path, beam_size=1, vad_filter=True, initial_prompt=prompt or None,
            condition_on_previous_text=False)
        text = " ".join(segment.text.strip() for segment in segments).strip()
    except Exception as exc:  # noqa: BLE001
        _last_error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    return {"text": text, "language": getattr(info, "language", None),
            "seconds": round(time.perf_counter() - started, 2)}


def status() -> dict:
    return {
        "engine": "whisper" if enabled() else "browser",
        "installed": installed(),
        "enabled": enabled(),
        "model": model_name() if enabled() else None,
        "loaded": _model is not None,
        "last_error": _last_error,
        "hint": None if enabled() else (
            "Server speech recognition is off: the page uses the browser's own (Chrome/Edge). "
            "For offline voice that also works in a VR headset: pip install faster-whisper"),
    }
