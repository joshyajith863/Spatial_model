"""One small client for a local Ollama server, shared by every LLM feature.

The LLM is used for judgement only: what a room probably is, what a person
meant by a correction, which detection looks wrong. It never produces
geometry or numbers; those come from the parsers and app/skg. Every caller
must cope with `None` (server down, model missing, bad JSON) by falling back
to rules, so the app works the same without an LLM, only less cleverly.

Configuration (read on every call, so it can change without a restart):

    USE_LLM=1 / 0                 force it on / off; unset = on when Ollama
                                  is running with a model pulled
    OLLAMA_URL=http://host:11434  server; a full /api/generate URL also works
    OLLAMA_HOST=host:11434        Ollama's own variable, used if OLLAMA_URL is unset
    OLLAMA_MODEL=qwen3:4b         any model you have pulled; unset = pick one
                                  that is pulled (llama3.2 if present)
    OLLAMA_TIMEOUT=300            seconds per request (CPU-only laptops are slow)
    OLLAMA_NUM_CTX=4096           context window; bigger costs RAM
    OLLAMA_THINK=0                1 lets "thinking" models (Qwen3, ...) reason
                                  first: better answers, several times slower
    OLLAMA_KEEP_ALIVE=30m         keep the model loaded between requests

Built to run on a laptop CPU with a small model (3-4B): "thinking" is off,
the temperature is low, and the model stays loaded, so a review takes tens
of seconds rather than minutes.
"""

from __future__ import annotations

import json
import os
import re
import time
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
    """USE_LLM=1 forces it on, USE_LLM=0 off. Unset: on when an Ollama server
    answers at OLLAMA_URL/OLLAMA_HOST (default localhost:11434) with a model
    pulled, so a running Ollama is picked up without any configuration."""
    if _override is not None:
        return True
    flag = os.getenv("USE_LLM", "").strip().lower()
    if flag in {"1", "true", "yes", "on"}:
        return True
    if flag in {"0", "false", "no", "off"}:
        return False
    return any("embed" not in name.lower() for name in pulled_models())


_tags_cache: tuple[float, list[str]] | None = None


def pulled_models(max_age_s: float = 30.0) -> list[str]:
    """Names of the models the Ollama server has pulled ([] if unreachable)."""
    global _tags_cache
    if _tags_cache and time.monotonic() - _tags_cache[0] < max_age_s:
        return _tags_cache[1]
    try:
        with urllib.request.urlopen(f"{base_url()}/api/tags", timeout=1.5) as resp:
            names = [m.get("name") or m.get("model") for m in json.loads(resp.read()).get("models", [])]
        names = [n for n in names if n]
    except (urllib.error.URLError, OSError, ValueError):
        names = []
    _tags_cache = (time.monotonic(), names)
    return names


def _same_model(name: str, want: str) -> bool:
    """'qwen3:4b' == 'qwen3:4b'; 'llama3.2' == 'llama3.2:latest'."""
    name, want = name.lower(), want.lower()
    return name == want or (":" not in want and name == f"{want}:latest")


def model() -> str:
    """OLLAMA_MODEL, else the default if pulled, else the only/first model pulled."""
    want = os.getenv("OLLAMA_MODEL", "").strip()
    if want:
        return want
    if _override is not None:
        return DEFAULT_MODEL
    pulled = [n for n in pulled_models() if "embed" not in n.lower()]
    for name in pulled:
        if _same_model(name, DEFAULT_MODEL):
            return name
    return pulled[0] if pulled else DEFAULT_MODEL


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


def _env_number(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


def _timeout() -> float:
    return _env_number("OLLAMA_TIMEOUT", 300.0)


def _ollama(system: str, prompt: str, tokens: int | None = None) -> str:
    payload = {
        "model": model(), "system": system, "prompt": prompt,
        "format": "json", "stream": False,
        "keep_alive": os.getenv("OLLAMA_KEEP_ALIVE", "30m"),
        # Low temperature: we want the same answer for the same plan.
        "options": {"temperature": 0.1,
                    "num_ctx": int(_env_number("OLLAMA_NUM_CTX", 4096))},
        # Thinking models (Qwen3, DeepSeek-R1) would otherwise "reason" for
        # hundreds of tokens first: minutes on a CPU, for a JSON answer.
        "think": os.getenv("OLLAMA_THINK", "0").strip().lower() in {"1", "true", "yes", "on"},
    }
    if tokens:
        payload["options"]["num_predict"] = tokens
    try:
        return _post_generate(payload)
    except urllib.error.HTTPError as exc:
        # Older Ollama, or a model without a thinking switch: try without it.
        if exc.code == 400 and "think" in payload:
            payload.pop("think")
            return _post_generate(payload)
        raise


def _post_generate(payload: dict) -> str:
    req = urllib.request.Request(
        f"{base_url()}/api/generate", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=_timeout()) as resp:
        return json.loads(resp.read())["response"]


def complete_json(system: str, prompt: str, tokens: int | None = None) -> dict | None:
    """Ask the model for a JSON object, of at most `tokens`. None when off, unreachable or unparseable."""
    global _last_error
    if not enabled():
        return None
    try:
        raw = _override(system, prompt) if _override else _ollama(system, prompt, tokens)
        data = _parse_json(raw)
        if not isinstance(data, dict):
            raise ValueError("the model did not return a JSON object")
        _last_error = None
        return data
    except Exception as exc:  # noqa: BLE001 - any failure means "use the rules"
        _last_error = f"{type(exc).__name__}: {exc}"
        return None


def _parse_json(raw: str):
    # A thinking model may still put its reasoning in front of the answer.
    raw = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S).strip()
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
            "reachable": False, "model_available": False, "models": [],
            "last_error": _last_error}
    if _override is not None:
        info.update(reachable=True, model_available=True, url="(test client)")
        return info
    pulled = pulled_models(max_age_s=0)
    if not info["enabled"]:
        if os.getenv("USE_LLM", "").strip().lower() in {"0", "false", "no", "off"}:
            info["last_error"] = "Turned off with USE_LLM=0."
        else:
            info["last_error"] = (f"No Ollama answering at {base_url()}. Start Ollama "
                                  "(and pull a model, e.g. ollama pull qwen3:4b).")
        return info
    if pulled:
        info["reachable"] = True
        info["models"] = pulled
        info["model_available"] = any(_same_model(n, info["model"]) for n in pulled)
        if not info["model_available"]:
            info["last_error"] = (f"Model '{info['model']}' is not pulled; "
                                  f"available: {', '.join(pulled)}. Set OLLAMA_MODEL.")
    else:
        try:
            urllib.request.urlopen(f"{base_url()}/api/tags", timeout=3).close()
            info["reachable"] = True  # running, but nothing pulled yet
            info["last_error"] = "Ollama is running but has no models; run: ollama pull qwen3:4b"
        except (urllib.error.URLError, OSError) as exc:
            info["last_error"] = f"{type(exc).__name__}: {exc}"
    return info
