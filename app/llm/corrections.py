"""Turn a person's correction, in their own words, into edit ops.

"room 3 is the sauna", "rooms 1, 3 and 4 are one bathroom", "the stair in
the living room is a fireplace", "the window between the kitchen and the hall
is a door", "remove room_7", "the hall is the exit".

The LLM (when on) reads the sentence next to a description of the plan and
answers with ops from app/edits.py; the ops are validated and tried on a copy
first. When the LLM is off, unreachable, or answers with something that does
not apply, plain rules take over. Either way the person gets back what was
understood, so a misread is visible and can be undone.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from pydantic import ValidationError

from app.edits import (EditError, _shape, apply_ops, canonical_label, describe_op,
                       opening_rooms, parse_op, resolve_room)
from app.llm import client as llm
from app.llm.describe import describe_plan
from app.models import NormalizedFloorplan

SYSTEM_PROMPT = """You turn a person's correction of an automatically detected floor plan into edit operations.
The person knows the building; trust them, but map their words onto the plan's real ids and numbers.
Answer with JSON: {"ops": [...], "note": "short remark or empty"}.
Allowed ops (use ids and numbers exactly as in the plan):
  {"op":"set_label","room":"room_3","label":"Sauna"}
  {"op":"merge_rooms","rooms":["room_1","room_3"],"label":"Bathroom"}   (label optional)
  {"op":"delete_room","room":"room_7"}
  {"op":"set_opening_kind","opening":4,"kind":"door"}                     (kind: door or window)
  {"op":"delete_opening","opening":4}
  {"op":"delete_stair","stair":0}            (e.g. "that stair is a chimney / fireplace / shelf")
  {"op":"confirm_stair","stair":0}
  {"op":"mark_exit","room":"room_2","exit":true}
Pick rooms by label, number, size, fixtures or neighbours as the person describes them.
Do not invent ids. If the sentence does not ask for a change you can express, return {"ops": [], "note": "why"}."""


@dataclass
class Interpretation:
    ops: list = field(default_factory=list)  # validated op models
    by: str = "rules"                        # "llm" | "rules"
    notes: list[str] = field(default_factory=list)


def interpret(text: str, fp: NormalizedFloorplan) -> Interpretation:
    """Ops for `text`; raises EditError when neither the LLM nor the rules understand it."""
    text = (text or "").strip()
    if not text:
        raise EditError("Say what is wrong, e.g. 'room 3 is the sauna'.")

    # Rules first: instant, and exact for the usual phrasings. The LLM (slow
    # on a CPU) only reads what the rules could not fully understand.
    rules, rule_notes = rule_ops(text, fp)
    if rules and not rule_notes:
        return Interpretation(ops=rules, by="rules", notes=[])

    llm_note = None
    if llm.enabled():
        prompt = json.dumps({"plan": describe_plan(fp), "correction": text}, ensure_ascii=False)
        data = llm.complete_json(SYSTEM_PROMPT, prompt)
        if data is not None:
            ops, problems = _valid_ops(data.get("ops"), fp)
            if ops:
                remark = str(data.get("note") or "").strip()
                notes = problems + ([f"LLM: {remark}"] if remark else [])
                return Interpretation(ops=ops, by="llm", notes=notes)
        else:
            llm_note = "The LLM was not reachable, so plain rules read this."

    ops, notes = rules, rule_notes
    if not ops:
        hint = ("Try: 'room 3 is the sauna', 'merge room 1 and room 3 into a bathroom', "
                "'stair 0 is a chimney', 'opening 4 is a door', 'delete room 7', "
                "'room 2 is an exit'.")
        raise EditError(" ".join(n for n in [*notes, llm_note, f"Could not read that. {hint}"] if n))
    if llm_note:
        notes.insert(0, llm_note)
    return Interpretation(ops=ops, by="rules", notes=notes)


def _valid_ops(raw, fp: NormalizedFloorplan) -> tuple[list, list[str]]:
    """Keep the ops that parse and apply to a copy of the plan."""
    ops, problems = [], []
    if not isinstance(raw, list):
        return [], ["The model's answer had no list of ops."]
    for item in raw[:20]:
        try:
            op = parse_op(item)
        except (ValidationError, TypeError, ValueError):
            problems.append(f"Ignored an op the model got wrong: {json.dumps(item)[:120]}")
            continue
        trial = fp.model_copy(deep=True)
        try:
            apply_ops(trial, [*ops, op], source="human")
        except EditError as exc:
            problems.append(f"Ignored '{describe_op(op)}': {exc}")
            continue
        ops.append(op)
    return ops, problems


# --- rules -------------------------------------------------------------------

_NOT_STAIR_THINGS = (r"chimney|fireplace|stove|hearth|oven|shel(?:f|ves)|bookcase|grill|"
                     r"radiator|bench(?:es)?|bed|table|rack|wardrobe|heater|tiles?|sauna|"
                     r"lauteet|platform|slats?|decking|deck|cabinet|cupboard|counter|"
                     r"railing|fence|hatching|kiuas|furniture")
# "a chimney", "the sauna benches", "an old tiled stove", "lauteet", "wrong"
_NOT_STAIR = (r"(?:not\s+an?\s+stairs?|no\s+stairs?|(?:(?:an?|the|some|just)\s+)?(?:[a-z-]+\s+){0,2}"
              r"(?:" + _NOT_STAIR_THINGS + r")|wrong|fake|false|nothing)")
_IS = r"(?:is|are|'s|should\s+be|=)\s+(?:actually\s+|really\s+|just\s+)?"


def _split_clauses(text: str) -> list[str]:
    thing = r"(?:the\s+)?(?:room|stair|door|window|opening)s?"
    soft = re.compile(
        # "room 3 is X, room 5 is Y" (but not "rooms 1, 3 and 4 are one")
        r",\s*(?:and\s+)?(?=" + thing + r"\b(?![\s\d,]*(?:and|are)\b))"
        # "room 3 is X and room 5 is Y" (but not "1 and room 3 is/are one ...")
        + r"|\s+and\s+(?=" + thing + r"\s*\S+\s+is\s+(?!one\b|the\s+same\b|all\b))",
        re.I)
    out = []
    for part in re.split(r"[;\n]+|(?<=[a-z0-9])\.\s+|\.$", text.strip(), flags=re.I):
        start = 0
        for m in soft.finditer(part):
            head = part[start:m.start()]
            if re.search(r"\bbetween\b", head, re.I) and " and " in m.group(0).lower() + " ":
                continue  # "between the kitchen and room 1" is one place
            out.append(head)
            start = m.end()
        out.append(part[start:])
    return [p.strip(" .") for p in out if p and p.strip(" .")]


def rule_ops(text: str, fp: NormalizedFloorplan) -> tuple[list, list[str]]:
    ops, notes = [], []
    for clause in _split_clauses(text):
        try:
            found = _clause_ops(clause, fp)
        except EditError as exc:
            notes.append(f"'{clause}': {exc}")
            continue
        if found is None:
            notes.append(f"Did not understand '{clause}'.")
        else:
            ops.extend(found)
    return ops, notes


def _room_list(text: str) -> list[str]:
    text = re.sub(r"^(?:the\s+)?rooms?\s*", "", text.strip(), flags=re.I)
    items = re.split(r"\s*(?:,|&|\+|\band\b|\bwith\b)\s*", text, flags=re.I)
    return [re.sub(r"^(?:the\s+)?rooms?\s*", "", i, flags=re.I).strip() for i in items if i.strip()]


def _clause_ops(clause: str, fp: NormalizedFloorplan):
    c = re.sub(r"\s+", " ", clause).strip()
    low = c.lower()

    # merge: "merge room 1, 3 and 4 into a bathroom" / "1, 3 and 4 are one bathroom"
    m = re.match(r"^(?:merge|join|combine|unite)\s+(.+?)(?:\s+(?:into|as|to)\s+(?:an?\s+|the\s+|one\s+)?(.+))?$", low)
    if not m:
        m = re.match(r"^(.+?)\s+(?:are|is|form|make)\s+(?:all\s+)?(?:one|the\s+same|a\s+single|together\s+one)"
                     r"(?:\s+room)?(?:\s*[,:-]?\s*(?:an?\s+|the\s+)?(.+))?$", low)
    if m:
        refs = _room_list(m.group(1))
        if len(refs) < 2:
            raise EditError("name at least two rooms to merge")
        label = (m.group(2) or "").strip() or None
        label = None if label in {"room", "space"} else label
        ids = [resolve_room(fp, r) for r in refs]
        return [parse_op({"op": "merge_rooms", "rooms": ids, "label": label})]

    # stairs that are not stairs
    m = re.match(r"^(?:there\s+is\s+|there's\s+)?no\s+stairs?(?:\s+(?:in|near|by|at)\s+(?:the\s+)?(.+))?$", low)
    if m:
        return [parse_op({"op": "delete_stair", "stair": _pick_stair(fp, None, m.group(1))})]
    m = re.match(r"^(?:delete|remove|drop)\s+(?:the\s+)?stairs?\s*(\d+)?(?:\s+(?:in|near|by|at)\s+(?:the\s+)?(.+))?$", low)
    if m:
        return [parse_op({"op": "delete_stair", "stair": _pick_stair(fp, m.group(1), m.group(2))})]
    m = re.match(r"^(?:the\s+|that\s+)?(?:stairs?|staircase)\s*(\d+)?(?:\s+(?:in|near|by|at|next\s+to)\s+(?:the\s+)?(.+?))?\s+"
                 + _IS + _NOT_STAIR + r"\b.*$", low) or \
        re.match(r"^(?:the\s+|that\s+)?(?:stairs?|staircase)\s*(\d+)?(?:\s+(?:in|near|by|at|next\s+to)\s+(?:the\s+)?(.+?))?\s+"
                 r"(?:is\s+not|isn't|are\s+not|aren't)\s+(?:a\s+)?(?:stairs?|real)\b.*$", low)
    if m:
        return [parse_op({"op": "delete_stair", "stair": _pick_stair(fp, m.group(1), m.group(2))})]
    m = re.match(r"^(?:the\s+)?(?:stairs?|staircase)\s*(\d+)?(?:\s+(?:in|near|by|at)\s+(?:the\s+)?(.+?))?\s+(?:is|are)\s+"
                 r"(?:right|correct|real|fine|ok|okay|a\s+stair(?:case)?)$", low)
    if m:
        return [parse_op({"op": "confirm_stair", "stair": _pick_stair(fp, m.group(1), m.group(2))})]

    # doors and windows
    opening_ref = (r"(?:the\s+|that\s+|this\s+)?(door|window|opening)\s*#?\s*(\d+)?"
                   r"(?:\s+(?:in|of|on|into|to|between|from)\s+(?:the\s+)?(.+?))?")
    m = re.match(r"^" + opening_ref + r"\s+" + _IS + r"(?:an?\s+)?(door|window|opening)$", low)
    if m:
        kind_said, num, where, new_kind = m.groups()
        if new_kind == "opening":
            return None
        index = _pick_opening(fp, kind_said, num, where, prefer=("window" if new_kind == "door" else "door"))
        return [parse_op({"op": "set_opening_kind", "opening": index, "kind": new_kind})]
    m = re.match(r"^(?:delete|remove|drop)\s+" + opening_ref + r"$", low) or \
        re.match(r"^" + opening_ref + r"\s+(?:is\s+(?:wrong|fake|not\s+there|a\s+mistake|nothing)|"
                 r"(?:is\s+not|isn't)\s+(?:a\s+|an\s+)?(?:door|window|real|there)|does\s*n[o']t\s+exist)$", low)
    if m:
        kind_said, num, where = m.groups()
        return [parse_op({"op": "delete_opening",
                          "opening": _pick_opening(fp, kind_said, num, where)})]

    # exits
    m = re.match(r"^(.+?)\s+(?:is\s+not|isn't)\s+(?:an?\s+|the\s+)?(?:exit|way\s+out)$", low)
    if m:
        return [parse_op({"op": "mark_exit", "room": resolve_room(fp, m.group(1)), "exit": False})]
    m = re.match(r"^(?:the\s+)?(?:exits?|way\s+out|front\s+door)\s+(?:is|are)\s+(?:in\s+|through\s+)?(?:the\s+)?(.+)$", low) or \
        re.match(r"^(.+?)\s+(?:is|has)\s+(?:an?\s+|the\s+)?(?:main\s+|front\s+|building\s+)?(?:exit|way\s+out|outside\s+door)$", low)
    if m:
        return [parse_op({"op": "mark_exit", "room": resolve_room(fp, r)}) for r in _room_list(m.group(1))]

    # delete rooms
    m = re.match(r"^(?:delete|remove|drop)\s+(?:the\s+)?(.+)$", low) or \
        re.match(r"^(.+?)\s+(?:is\s+not|isn't|are\s+not|aren't)\s+(?:a\s+|real\s+)?rooms?(?:\s+at\s+all)?$", low) or \
        re.match(r"^(.+?)\s+(?:is|are)\s+(?:not\s+real|outside|fake|a\s+mistake|nothing|wrong)$", low)
    if m:
        return [parse_op({"op": "delete_room", "room": resolve_room(fp, r)}) for r in _room_list(m.group(1))]

    # names: "rename room 3 to sauna", "call room 3 the sauna", "room 3 is the sauna"
    m = re.match(r"^(?:rename|call|name|label|mark)\s+(.+?)\s+(?:to|as|=)\s+(.+)$", c, flags=re.I) or \
        re.match(r"^(?:rename|call|name|label)\s+((?:room\s*)?\S+)\s+(.+)$", c, flags=re.I) or \
        re.match(r"^(.+?)\s+" + _IS + r"(.+)$", c, flags=re.I) or \
        re.match(r"^(.+?)\s*(?::|->|=)\s*(.+)$", c, flags=re.I)
    if m:
        target, label = m.group(1).strip(), m.group(2).strip()
        label = re.sub(r"^(?:called|named)\s+", "", label, flags=re.I)
        # "room 3 is next to the kitchen" describes, it does not name.
        if len(label.split()) > 4 or re.match(
                r"^(?:not|next|near|beside|behind|between|in|on|at|with|has|have|"
                r"bigger|smaller|larger|too|connected|open|closed|missing|wrong)\b",
                label, flags=re.I):
            return None
        if re.match(r"^(?:the\s+)?(?:stairs?|door|window|opening)\b", target, flags=re.I):
            return None
        label = re.sub(r"^(?:an?|the)\s+", "", label, flags=re.I)
        return [parse_op({"op": "set_label", "room": resolve_room(fp, target),
                          "label": canonical_label(label)})]
    return None


def _pick_stair(fp: NormalizedFloorplan, index, where) -> int:
    if not fp.stairs:
        raise EditError("the plan has no stairs")
    if index is not None:
        return int(index)
    if where:
        rid = resolve_room(fp, where)
        hits = [i for i, s in enumerate(fp.stairs) if s.room_id == rid]
        if not hits:  # stairs often sit on a room's edge; take the nearest
            from shapely.geometry import Polygon
            room = _shape(next(r for r in fp.rooms if r.id == rid))
            near = sorted((room.distance(Polygon([(p.x, p.y) for p in s.polygon])), i)
                          for i, s in enumerate(fp.stairs))
            hits = [i for d, i in near if d <= 0.5][:1]
        if len(hits) == 1:
            return hits[0]
        if not hits:
            raise EditError(f"no stair in {rid}")
        raise EditError(f"{rid} has stairs {hits}; say which number")
    if len(fp.stairs) == 1:
        return 0
    raise EditError(f"the plan has {len(fp.stairs)} stairs (0-{len(fp.stairs) - 1}); say which")


def _pick_opening(fp: NormalizedFloorplan, kind_said, num, where, prefer=None) -> int:
    if not fp.openings:
        raise EditError("the plan has no doors or windows")
    if num is not None:
        return int(num)
    if not where:
        raise EditError("say which one: its number (hover it on the plan) or the room it is in")
    touches = opening_rooms(fp)
    refs = _room_list(where)
    rids = [resolve_room(fp, r) for r in refs]
    kinds = {kind_said} if kind_said in {"door", "window"} else {"door", "window"}
    hits = [i for i, o in enumerate(fp.openings)
            if o.kind in kinds and all(r in touches[i] for r in rids)]
    if not hits and prefer and kind_said == "opening":
        hits = [i for i, o in enumerate(fp.openings) if o.kind == prefer and all(r in touches[i] for r in rids)]
    if len(hits) == 1:
        return hits[0]
    what = kind_said if kind_said != "opening" else "door or window"
    if not hits:
        raise EditError(f"no {what} found at {', '.join(rids)}")
    raise EditError(f"{len(hits)} {what}s at {', '.join(rids)} (numbers {hits}); say which")
