"""One small client for a local Ollama server, shared by every LLM feature.

The LLM is used for judgement only: what a room probably is, what a person
meant by a correction, which detection looks wrong. It never produces
geometry or numbers; those come from the parsers and app/skg. Every caller
must cope with `None` (server down, model missing, bad JSON) by falling back
to rules, so the app works the same without an LLM, only less cleverly.

Configuration (read on every call, so it can change without a restart):

    USE_LLM=1                     turn it on (off by default)
    OLLAMA_URL=http://host:11434  server; a full /api/generate URL also works
    OLLAMA_HOST=host:11434        Ollama's own variable, used if OLLAMA_URL is unset
    OLLAMA_MODEL=llama3.2         any model you have pulled
    OLLAMA_TIMEOUT=60             seconds per request
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Callable

DEFAULT_MODEL = "llama3.2"

# Tests (and anyone embedding the app) can swap the transport:
# fn(system, prompt) -> raw text the model returned.
_override: Callable[[str, str], str] | None = None
_last_error: str | None = None


def set_client(fn: Callable[[str, str], str] | None) -> None:
    """Replace the Ollama call with `fn(system, prompt) -> str` (None restores it)."""
    global _override
    _override = fn


def enabled() -> bool:
    return _override is not None or os.getenv("USE_LLM", "0").strip().lower() in {"1", "true", "yes", "on"}


def model() -> str:
    return os.getenv("OLLAMA_MODEL", DEFAULT_MODEL)


def base_url() -> str:
    url = os.getenv("OLLAMA_URL")
    if not url:
        host = os.getenv("OLLAMA_HOST", "localhost:11434")
        url = host if "://" in host else f"http://{host}"
    url = url.rstrip("/")
    for suffix in ("/api/generate", "/api/chat", "/api"):
        if url.endswith(suffix):
            url = url[: -len(suffix)]
            break
    return url


def _timeout() -> float:
    try:
        return float(os.getenv("OLLAMA_TIMEOUT", "60"))
    except ValueError:
        return 60.0


def _ollama(system: str, prompt: str) -> str:
    body = json.dumps({
        "model": model(), "system": system, "prompt": prompt,
        "format": "json", "stream": False,
        # Low temperature: we want the same answer for the same plan.
        "options": {"temperature": 0.1},
    }).encode()
    req = urllib.request.Request(
        f"{base_url()}/api/generate", data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=_timeout()) as resp:
        return json.loads(resp.read())["response"]


def complete_json(system: str, prompt: str) -> dict | None:
    """Ask the model for a JSON object. None when off, unreachable or unparseable."""
    global _last_error
    if not enabled():
        return None
    try:
        raw = (_override or _ollama)(system, prompt)
        data = _parse_json(raw)
        if not isinstance(data, dict):
            raise ValueError("the model did not return a JSON object")
        _last_error = None
        return data
    except Exception as exc:  # noqa: BLE001 - any failure means "use the rules"
        _last_error = f"{type(exc).__name__}: {exc}"
        return None


def _parse_json(raw: str):
    raw = (raw or "").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Small models sometimes wrap the object in prose or code fences.
        start, end = raw.find("{"), raw.rfind("}")
        if start >= 0 and end > start:
            return json.loads(raw[start:end + 1])
        raise


def status() -> dict:
    """What the UI shows: is the LLM on, reachable, and is the model there?"""
    info = {"enabled": enabled(), "model": model(), "url": base_url(),
            "reachable": False, "model_available": False, "last_error": _last_error}
    if _override is not None:
        info.update(reachable=True, model_available=True, url="(test client)")
        return info
    if not info["enabled"]:
        return info
    try:
        with urllib.request.urlopen(f"{base_url()}/api/tags", timeout=3) as resp:
            tags = json.loads(resp.read()).get("models", [])
        info["reachable"] = True
        names = {t.get("name", "") for t in tags} | {t.get("model", "") for t in tags}
        want = model()
        info["model_available"] = any(
            n == want or n.split(":")[0] == want.split(":")[0] for n in names if n)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        info["last_error"] = f"{type(exc).__name__}: {exc}"
    return info
