"""New versions of a plan from a wish in plain words (app/analysis/redesign.py).

    POST /api/blueprints/{id}/redesign           {"text": "a bigger kitchen and a second bathroom"}
    POST /api/blueprints/{id}/redesign/{n}/use   take version n; POST /{id}/undo brings the old plan back

In the chat the same is done by saying it: see `chat`, called from voice.py.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.analysis import redesign, wishes
from app.analysis.wishes import WishError
from app.design import fitted
from app.api.blueprints import CorrectionResponse, _draft, _refresh_graph, _snapshot
from app.cost.estimate import STOREY_M, CostError, estimate
from app.cost.words import money
from app.llm import client as llm
from app.models import Correction, NormalizedFloorplan

router = APIRouter()

EXAMPLES = "Say what should change, like: a bigger kitchen and a second bathroom; 3 bedrooms; open up the kitchen and the living room."
_ASKED = re.compile(r"^[\\/]?\s*re-?design\b", re.I)
_USE = re.compile(r"^(?:please )?(?:use|take|accept|apply|choose|pick|keep|go with|i(?:'ll| will)? (?:take|like|want|choose))(?: the)? (?:version|option|plan|design)"
                  r"(?: number| no\.?)? ?(?P<n>\d+|one|two|three)$|^(?:use|take|accept|apply|choose|pick|go with)(?: the)? (?P<nth>first|second|third) (?:version|option|one)$", re.I)
_NTH = {"one": 1, "two": 2, "three": 3, "first": 1, "second": 2, "third": 3}


@dataclass
class Done:
    reply: str
    result: dict | None = None
    actions: list[dict] = field(default_factory=list)
    changed: bool = False
    by: str = "rules"


def _state(fp: NormalizedFloorplan) -> str:
    """The parts of a plan a version is worked out from."""
    fitted.named(fp)        # or naming them later would look like a change
    return fp.model_dump_json(include={"walls", "rooms", "openings", "stairs", "fixtures", "cabinets", "exits"})


def _cost_line(old: NormalizedFloorplan, new: NormalizedFloorplan) -> str | None:
    try:
        more = estimate([(new, STOREY_M)])["total"] - estimate([(old, STOREY_M)])["total"]
    except CostError:
        return None
    if abs(more) < 1000:
        return None
    return f"About {money(round(abs(more), -3))} {'more' if more > 0 else 'less'} for walls and tiles in Kerala; pipes and fittings not counted"


def make(bp: dict, fp: NormalizedFloorplan, text: str, sure: bool = True) -> Done | None:
    """Versions for this wish, kept with the plan until one is used. None: not a wish."""
    reading = wishes.read(text, fp, sure=sure)
    if reading is None:
        if not sure:
            return None
        rest = _ASKED.sub("", text).strip(" .:!?")
        if not rest or re.fullmatch(r"(?:the |my |our )?(?:house|home|plan|layout)", rest, re.I):
            return Done(EXAMPLES)
        hint = "" if llm.enabled() else " With Ollama running I can read freer wording too."
        return Done(f"I did not understand what should change. {EXAMPLES}{hint}")
    found = redesign.propose(fp, reading.wishes)
    for v in found:
        line = _cost_line(fp, v.floorplan)
        if line:
            v.changes.append(line)
    bp["versions"] = {"text": _ASKED.sub("", text).strip(" .:!?"), "state": _state(fp), "list": found}
    wanted = "; ".join(w.words(fp) for w in reading.wishes)
    said = [f"You want: {wanted}.", "One way to do it:" if len(found) == 1 else f"{len(found)} versions, the best first:"]
    said += [f"\n{i}. {v.title}." for i, v in enumerate(found, 1)]
    said.append("\nThese are sketches. Say: use version 1.")
    return Done(" ".join(said).replace(" \n", "\n"), {"wish": wanted, "versions": [v.as_dict() for v in found]}, by=reading.by)


def use(blueprint_id: str, bp: dict, fp: NormalizedFloorplan, n: int) -> Done:
    """Make version `n` the plan. Undo brings the old one back."""
    kept = bp.get("versions")
    if not kept:
        raise WishError("There are no versions yet. Ask for one first, like: a bigger kitchen.")
    if kept["state"] != _state(fp):
        bp.pop("versions")
        raise WishError("The plan was changed since these versions were made. Ask for new ones.")
    if not 1 <= n <= len(kept["list"]):
        count = len(kept["list"])
        raise WishError("There is only version 1." if count == 1 else f"There are versions 1 to {count}.")
    version = kept["list"][n - 1]
    stood = _in_the_way(bp, fp)
    _snapshot(bp)
    new = version.floorplan.model_copy(deep=True)
    new.corrections.append(Correction(text=f"redesign: {kept['text']}", interpreted_by="structured", notes=version.notes))
    new.warnings.append(f"Redesign: {version.title}.")
    bp["floorplan"] = new
    bp.pop("versions")
    bp["environment"] = None                 # the light and air were those of the old plan
    _refresh_graph(blueprint_id, bp)
    now = [x for x in _in_the_way(bp, new) if x not in stood]
    reply = f"Done: {version.title}."
    if now:
        reply += f" {len(now)} piece{'s' if len(now) != 1 else ''} of furniture {'are' if len(now) != 1 else 'is'} in the way now; move {'them' if len(now) != 1 else 'it'} in the 3D view."
    return Done(reply + " Say undo to go back.", actions=[{"type": "reload"}], changed=True)


def _in_the_way(bp: dict, fp: NormalizedFloorplan) -> list[str]:
    from app.design import layout
    from app.voice import furnish

    design = furnish.current(bp)
    return list(layout.check(fp, design, furnish._used(design))) if design.items else []


def chat(blueprint_id: str, bp: dict, fp: NormalizedFloorplan, text: str, sure: bool = False, may_edit: bool = True) -> Done | None:
    """Answer a sentence about changing the house, or None when it is not one."""
    said = re.sub(r"\s+", " ", text).strip(" .!?")
    try:
        pick = _USE.match(said)
        if pick:
            if not may_edit:
                return Done("I can only show versions here, not use them.")
            word = (pick.group("n") or pick.group("nth")).lower()
            return use(blueprint_id, bp, fp, _NTH.get(word) or int(word))
        return make(bp, fp, text, sure=sure or bool(_ASKED.match(said)))
    except WishError as exc:
        return Done(str(exc))


class Wanted(BaseModel):
    text: str


@router.post("/{blueprint_id}/redesign")
def redesign_blueprint(blueprint_id: str, body: Wanted):
    """Up to three versions of the plan; the plan itself stays as it is."""
    bp, fp = _draft(blueprint_id)
    try:
        done = make(bp, fp, body.text)
    except WishError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if done.result is None:
        raise HTTPException(status_code=422, detail=done.reply)
    return {"reply": done.reply, "read_by": done.by, **done.result}


@router.post("/{blueprint_id}/redesign/{n}/use", response_model=CorrectionResponse)
def use_version(blueprint_id: str, n: int):
    bp, fp = _draft(blueprint_id)
    try:
        done = use(blueprint_id, bp, fp, n)
    except WishError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return CorrectionResponse(
        id=blueprint_id, filename=bp["filename"], status=bp["status"], floorplan=bp["floorplan"],
        understood=["redesign"], changes=[done.reply], notes=[], interpreted_by="structured", applied=True, can_undo=True)
