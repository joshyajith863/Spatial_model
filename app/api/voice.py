"""Voice assistant endpoints.

    GET  /api/voice/status                 what will listen and speak
    POST /api/voice/transcribe             audio -> text (offline Whisper)
    POST /api/voice/{blueprint_id}/ask     text -> spoken reply + view actions
    POST /api/voice/{blueprint_id}/listen  audio -> text -> reply, in one round trip

The reply is plain text for the browser to speak (speechSynthesis); actions
tell the 2D plan and the 3D / VR viewer what to show: teleport, route,
highlight, roof, view, reload (after a correction).
"""

from __future__ import annotations

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel

from app.api.blueprints import (BLUEPRINTS, _apply_and_record, _draft, undo_blueprint)
from app.api import redesign
from app.api.cost import job_of
from app.cost import words as cost_words
from app.cost.estimate import CostError
from app.edits import EditError
from app.llm import answer
from app.llm import client as llm
from app.llm.corrections import interpret
from app.skg import store
from app.skg.from_floorplan import build_skg
from app.voice import stt
from app.voice import furnish
from app.voice.assistant import Context, respond, room_at

router = APIRouter()

MAX_AUDIO_BYTES = 10 * 1024 * 1024


class Where(BaseModel):
    x: float
    y: float


class AskRequest(BaseModel):
    text: str
    # Where the user stands, in plan metres (the 3D viewer sends this), or the
    # room they are in. Used for "here", "this room", "how do I get to ...".
    here: Where | None = None
    room: str | None = None
    picked: str | None = None  # the furniture item picked in the 3D view: "it"
    allow_edits: bool = True   # a sentence that corrects the plan is applied


class AskResponse(BaseModel):
    text: str                  # what was heard / typed
    reply: str                 # say this
    intent: str
    actions: list[dict]
    result: dict | None
    understood_by: str         # "rules" | "llm"
    changed: bool              # the plan was edited: reload views
    here: str | None           # the room the user is in, if known


def _graph(blueprint_id: str, bp: dict):
    """The confirmed graph, else a draft one built from the plan as it is now
    (cheap: a few dozen rooms), so voice works before "confirm"."""
    return bp.get("graph") or store.get(blueprint_id) or build_skg(bp["floorplan"])


def _answer(blueprint_id: str, body: AskRequest) -> AskResponse:
    bp, floorplan = _draft(blueprint_id)
    here_point = (body.here.x, body.here.y) if body.here else None
    here = None
    if body.room and any(r.id == body.room for r in floorplan.rooms):
        here = body.room
    elif here_point:
        here = room_at(floorplan, *here_point)

    def correct(text: str) -> dict:
        current = bp["floorplan"]
        reading = interpret(text, current)
        result = _apply_and_record(blueprint_id, bp, current, reading.ops, text,
                                   reading.by, reading.notes)
        return {"understood": result.understood, "changes": result.changes,
                "notes": result.notes, "interpreted_by": result.interpreted_by}

    def undo() -> dict:
        try:
            undo_blueprint(blueprint_id)
        except HTTPException as exc:
            raise EditError(str(exc.detail)) from exc
        return {}

    def cost(text: str):
        try:
            return cost_words.read(text, *job_of(blueprint_id))
        except CostError as exc:
            return cost_words.Done(str(exc))

    ctx = Context(fp=floorplan, graph=_graph(blueprint_id, bp), here=here,
                  here_point=here_point if here else None,
                  correct=correct if body.allow_edits else None, undo=undo,
                  environment=bp.get("environment"), talk=bp.setdefault("talk", []))
    ctx.furnish = lambda text: furnish.read(text, ctx, bp, body.picked)
    ctx.cost = cost
    ctx.redesign = lambda text, sure=False: redesign.chat(blueprint_id, bp, floorplan, text, sure, body.allow_edits)
    ctx.undo_furnish = lambda: furnish.undo(bp)
    reply = respond(body.text, ctx)
    ctx.talk.append((body.text, reply.reply))
    del ctx.talk[:-answer.REMEMBER]
    if reply.result is not None and reply.intent in ("find_path", "check_egress",
                                                     "compute_area", "go_to", "room_info"):
        bp["last_query"] = {"text": body.text, "intent": reply.intent, "result": reply.result}
    return AskResponse(
        text=body.text, reply=reply.reply, intent=reply.intent, actions=reply.actions,
        result=reply.result, understood_by=reply.by, changed=reply.changed, here=here,
    )


@router.get("/status")
def voice_status():
    """Speech in (Whisper on this machine, else the browser's), speech out
    (the browser's speechSynthesis), and whether the LLM helps read commands."""
    info = llm.status()
    return {
        "stt": stt.status(),
        "tts": {"engine": "browser"},
        "llm": {"enabled": info.get("enabled"), "model": info.get("model"),
                "reachable": info.get("reachable")},
    }


def _prompt_for(blueprint_id: str | None) -> str | None:
    bp = BLUEPRINTS.get(blueprint_id or "")
    floorplan = bp.get("floorplan") if bp else None
    if floorplan is None:
        return None
    names = sorted({r.label for r in floorplan.rooms if r.label})
    words = "Rooms: " + ", ".join(names) + ". " if names else ""
    return words + "Take me to the kitchen. How big is this room? Where is the exit?"


async def _read_audio(audio: UploadFile) -> tuple[bytes, str]:
    data = await audio.read()
    if not data:
        raise HTTPException(status_code=422, detail="Empty recording.")
    if len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Recording too long; keep it under a minute.")
    name = (audio.filename or "").lower()
    suffix = next((s for s in (".webm", ".ogg", ".wav", ".mp4", ".m4a", ".mp3")
                   if name.endswith(s)), ".webm")
    return data, suffix


def _transcribe(data: bytes, suffix: str, blueprint_id: str | None) -> dict:
    if not stt.enabled():
        raise HTTPException(status_code=503, detail=stt.status()["hint"])
    try:
        return stt.transcribe(data, prompt=_prompt_for(blueprint_id), suffix=suffix)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Speech recognition failed: {exc}") from exc


@router.post("/transcribe")
async def transcribe(audio: UploadFile = File(...),
                     blueprint_id: str | None = Query(None, description="Bias toward this plan's room names")):
    """A short recording -> text, on this machine (faster-whisper)."""
    data, suffix = await _read_audio(audio)
    return _transcribe(data, suffix, blueprint_id)


@router.post("/{blueprint_id}/ask", response_model=AskResponse)
def ask(blueprint_id: str, body: AskRequest):
    """One command in words -> a reply to speak and actions for the views."""
    if not body.text.strip():
        raise HTTPException(status_code=422, detail="Say something first.")
    return _answer(blueprint_id, body)


@router.post("/{blueprint_id}/listen", response_model=AskResponse)
async def listen(blueprint_id: str, audio: UploadFile = File(...),
                 x: float | None = Form(None), y: float | None = Form(None),
                 room: str | None = Form(None), allow_edits: bool = Form(True)):
    """Recording in, reply out: transcribe with Whisper, then answer."""
    _draft(blueprint_id)
    data, suffix = await _read_audio(audio)
    heard = _transcribe(data, suffix, blueprint_id)["text"]
    if not heard:
        raise HTTPException(status_code=422, detail="I didn't hear anything. Try again, a bit closer.")
    here = Where(x=x, y=y) if x is not None and y is not None else None
    return _answer(blueprint_id, AskRequest(text=heard, here=here, room=room,
                                            allow_edits=allow_edits))
