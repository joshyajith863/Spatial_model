"""Append-only log of human verification edits (free training data later).

One JSONL file per blueprint. Logging never raises: a failed write must not fail
an edit the user already made.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

LOG_DIR = Path("data/corrections")


def log_corrections(blueprint_id: str, edits: dict) -> Path | None:
    record = {"ts": round(time.time(), 3), "blueprint_id": blueprint_id, "edits": edits}
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        path = LOG_DIR / f"{blueprint_id}.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return path
    except OSError:
        return None
