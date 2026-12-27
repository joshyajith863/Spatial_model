"""Open questions about the plan, answered in plain words by the local LLM.

    "is this a good house for a family of five?"   "why is the hall so dark?"
    "where should the desk go?"                    "and for my grandmother?"

The model gets the plan as facts (sizes, windows, doors, light, what the checker
found) and a few rules of thumb, and explains or advises from them. It never
measures: a sentence with a measure or a price that is not in what it was given is
left out of the answer (`checked`). It cannot change the plan either; it can only
say which words would.

The facts come first in the prompt and the question last. Ollama keeps what it has
read, so on a laptop only the first question about a plan waits for all of it.
"""

from __future__ import annotations

import math
import re

from app.edits import ROOM_TYPES, _shape, label_type, opening_rooms
from app.llm import client as llm

MAX_ROOMS = 40
MAX_WORDS = 110
REMEMBER = 3            # earlier turns the model is shown
ANSWER_TOKENS = 260     # stops a small model that does not stop by itself

SYSTEM = (
    "You are the assistant in an app that shows one house plan. A person asks about it, often a home owner, "
    "not an architect. Answer like a friendly, practical architect: the answer first, then the reason from the "
    "FACTS. Two to four short sentences, no lists, no headings.\n"
    "- WORKED OUT is already judged correctly: rely on it, do not judge sizes or numbers of people yourself.\n"
    "- Speak only of rooms in the FACTS, by their names. Copy numbers exactly; never calculate or invent one.\n"
    "- Never say a room has or lacks something unless the FACTS say so. If they do not tell, say what is missing.\n"
    "- Never mention the FACTS or how you know; just say it.\n"
    "- For taste, furniture and general house questions use common sense and fit it to this plan.\n"
    "- Asked why, or about your last answer: give the facts behind it in new words, do not repeat it.\n"
    "- You cannot change the plan yourself. If WORDS THAT WORK are given and one fits, name it.\n"
    "- If it has nothing to do with houses, say kindly that you only know about this plan.\n"
    'Answer in the language of the question, as JSON: {"answer": "..."}'
)

WORDS = ("WORDS THAT WORK (they type these): 'a bigger kitchen', 'a second bathroom', 'another bedroom', 'swap the kitchen and the bedroom', "
         "'open up the kitchen and the living room', 'put a sofa in the living room', '/suggest', '/estimate', 'check the light and air'")

DOOR_FOR_WHEELS_M = 0.8
SLEEPS_TWO_M2 = 9.0
PEOPLE_PER_BATHROOM = 4

_QUESTION = re.compile(
    r"^(?:and |but |so |then |ok(?:ay)? )*(?:what|which|who|whose|where|when|why|how|is|are|am|was|do|does|did|can|could|should|"
    r"shall|would|will|may|might|has|have we|tell me (?:why|how|what|if|whether|which|where|more)|explain|"
    r"do you|i wonder|i am wondering|any (?:tips|advice|thoughts|ideas)|give me (?:some )?(?:advice|tips)|advise|compare)\b", re.I)
# A question in form, a wish in fact: the redesign gets it first.
_WISH = re.compile(
    r"^(?:(?:can|could|may|shall) (?:i|we)\b|(?:how|what) about\b|what if\b|how (?:can|could|do|would|should) (?:i|we) "
    r"(?:make|get|fit|add|have|enlarge|join|merge|open)\b|(?:is|would) it (?:be )?possible\b|(?:can|could|would) you\b)", re.I)


# About changing something: only then is the model given words to recommend, or it adds them to every answer.
_CHANGE = re.compile(r"\b(?:chang|improv|bigger|larger|smaller|fix|better|make|made|more|enough|add|extend|widen|need|should|renovat|remodel|"
                     r"rebuild|remove|move|join|merge|open up|swap|cost|budget|afford)\w*", re.I)


def is_question(text: str) -> bool:
    said = text.strip()
    return bool(_QUESTION.match(said)) or said.endswith("?")


def is_wish(text: str) -> bool:
    return bool(_WISH.match(text.strip()))


# --- the facts -------------------------------------------------------------------

def names(fp) -> dict[str, str]:
    """What to call each room; rooms that share a name also get their number."""
    labels = [r.label.lower() if r.label and not r.label.isupper() else r.label for r in fp.rooms]
    beds = [r for r in fp.rooms if label_type(r.label) == "Bedroom"]
    if labels.count("bedroom") == 1 and len(beds) > 1 and max(beds, key=lambda r: r.area_m2).label == "Bedroom":
        labels[labels.index("bedroom")] = "main bedroom"       # beside a "bedroom 2", "the bedroom" says little
    said = {}
    for r, label in zip(fp.rooms, labels):
        number = r.id.split("_")[-1]
        said[r.id] = f"room {number} (no name)" if not label else f"{label} (room {number})" if labels.count(label) > 1 else label
    return said


def _short(fp) -> dict[str, str]:
    """The names again, with "living room, dining room and kitchen" cut to "living room" where that is clear."""
    full = names(fp)
    first = {rid: re.split(r",| and | with | / ", n)[0].strip() for rid, n in full.items()}
    return {rid: n if list(first.values()).count(n) == 1 else full[rid] for rid, n in first.items()}


def _rating(room) -> str:
    """How big it is for what it is: small, usual or roomy."""
    from app.analysis.redesign import USUAL

    parts = [ROOM_TYPES.get(p.strip().lower(), p.strip()) for p in re.split(r",| and | with |/|&", re.sub(r"\s+\d+$", "", room.label or ""), flags=re.I)]
    usual = sum(USUAL.get(p, 0) for p in parts)
    if not usual:
        return ""
    ratio = room.area_m2 / usual
    return " (small)" if ratio < 0.7 else " (roomy)" if ratio > 1.35 else " (usual size)"


def _size(room) -> str | None:
    shape = _shape(room)
    box = shape.minimum_rotated_rectangle
    if box.geom_type != "Polygon" or shape.area < 0.8 * box.area:
        return None                                    # an L shape: its box would mislead
    c = list(box.exterior.coords)
    a, b = sorted((math.dist(c[0], c[1]), math.dist(c[1], c[2])))
    return f"{a:.1f} x {b:.1f} m"


def _light(room: dict | None) -> list[str]:
    if not room:
        return []
    out = []
    status = room["daylight"]["status"]
    if status != "no target":
        out.append(f"daylight {'good' if status == 'meets target' else status}")
    air = (room.get("ventilation") or {}).get("status")
    if air:
        out.append(f"fresh air {air}")
    return out


def _doors(fp) -> list[tuple[list[str], object]]:
    return [(touched, o) for o, touched in zip(fp.openings, opening_rooms(fp)) if o.kind == "door" and touched]


def _living(kind: str | None) -> bool:
    from app.analysis.improve import GROUP, HABITABLE

    return GROUP.get(kind or "") in HABITABLE


def _count(n: int, word: str) -> str:
    return f"{n or 'no'} {word}{'s' if n != 1 else ''}"


def judged(ctx) -> str:
    """What follows from the plan. Rules decide it, so that the model only has to say it."""
    from app.analysis import improve
    from app.voice.assistant import _env_rooms, route_points

    fp, name = ctx.fp, _short(ctx.fp)
    kind = {r.id: label_type(r.label) for r in fp.rooms}
    area = {r.id: r.area_m2 for r in fp.rooms}
    doors = _doors(fp)
    beds = sorted((i for i in kind if kind[i] == "Bedroom"), key=lambda i: -area[i])
    baths = [i for i in kind if kind[i] == "Bathroom"]
    wcs = [i for i in kind if kind[i] == "WC"]
    out, good, weak = [], [], []

    if beds:
        sleeps = sum(2 if area[i] >= SLEEPS_TWO_M2 else 1 for i in beds)
        single = [name[i] for i in beds if area[i] < SLEEPS_TWO_M2]
        people = min(sleeps, PEOPLE_PER_BATHROOM * len(baths)) if baths else sleeps
        out.append(f"People: {_count(len(beds), 'bedroom')}, room for {sleeps} to sleep"
                   + (f" ({', '.join(single)}: one person)" if single else " (each is big enough for two)")
                   + f"; {_count(len(baths), 'bathroom')}" + (f" and {_count(len(wcs), 'separate WC')}" if wcs else "")
                   + f". This floor suits up to {people} people" + ("." if baths else ", but no bathroom is named in the plan."))
        good.append(f"suits up to {people} people")
    elif any(kind.values()):
        out.append("People: no room is named as a bedroom.")

    lit: dict[str, int] = {}
    for o, touched in zip(fp.openings, opening_rooms(fp)):
        for t in touched if o.kind == "window" else ():
            lit[t] = lit.get(t, 0) + 1
    outer = {touched[0]: o.width_m for touched, o in doors if len(touched) == 1}
    each = []
    for b in beds:
        best = None
        for t in baths:
            try:
                path = ctx.graph.find_path(b, t)
            except (ValueError, KeyError):
                continue
            length = route_points(fp, path, None)[1]
            if best is None or (len(path), length) < best[0]:
                best = ((len(path), length), path)
        says = [f"{area[b]:.1f} m2", _count(lit.get(b, 0), "window")]
        if best:
            between = [name[i] for i in best[1][1:-1]]
            says.append(f"bathroom through the {' and the '.join(between)}" if between else "its own bathroom")
        each.append(f"{name[b]}: {', '.join(says)}")
    if each:
        out.append("Bedrooms: " + "; ".join(each) + ".")

    use = {i for i in kind if kind[i] and kind[i] not in ("Closet", "Storage", "Pantry", "Dressing Room", "Technical Room")}
    narrow = {}
    for i in use:
        own = [o.width_m for touched, o in doors if i in touched]
        if own and max(own) < DOOR_FOR_WHEELS_M - 0.005:
            narrow[i] = max(own)
    steps = " There is a stair on this floor." if fp.stairs else " The drawing does not tell whether there are steps."
    if doors:
        out.append("Wheelchair or walking frame (doors of 0.8 m or more): "
                   + (f"not yet, these rooms have only narrower doors: {', '.join(f'{name[i]} ({w:.2f} m)' for i, w in sorted(narrow.items(), key=lambda x: x[1]))}."
                      if narrow else "the doors are wide enough.") + steps)

    blind = [name[i] + (f" (it has a {outer[i]:.1f} m door to the outside)" if i in outer else "")
             for i in kind if _living(kind[i]) and i not in lit]
    if any(_living(k) for k in kind.values()):
        out.append("Rooms people live in without a window: " + (", ".join(blind) if blind else "none") + ".")
    light = {i: r for i, r in _env_rooms(ctx).items() if i in kind and _living(kind[i])}
    if light:
        order = sorted(light, key=lambda i: -light[i]["daylight"]["avg_df"])
        out.append("From brightest to darkest: " + ", ".join(name[i] for i in order) + ".")

    desk = sorted((i for i in kind if i in lit and kind[i] in ("Office", "Library", "Bedroom")), key=lambda i: (kind[i] == "Bedroom", -area[i]))
    desk = desk or [i for i in kind if i in lit and kind[i] in ("Living Room", "Dining Room")]
    if desk:
        out.append("For a desk or quiet work: " + ", ".join(name[i] for i in desk) + " (with a window, best beside it).")

    entries = [name[i] for i in outer if kind[i] != "Garage"]
    if entries:
        out.append("Doors to the outside: " + ", ".join(entries) + ".")
    for i in kind:
        if kind[i] == "Garage" and area[i] >= 12:
            out.append(f"The {name[i]} holds {'two cars' if area[i] >= 30 else 'one car'}.")

    rate = {r.id: _rating(r) for r in fp.rooms}
    good += [f"roomy {name[i]}" for i in kind if "roomy" in rate[i] and _living(kind[i])]
    good += [f"own bathroom for the {name[b]}" for b in beds if any(b in t and x in t for t, _ in doors for x in baths)]
    weak += [f"small {name[i]}" for i in kind if "small" in rate[i]]
    weak += [f"no window in the {name[i]}" for i in kind if _living(kind[i]) and i not in lit]
    weak += ["narrow doors for a wheelchair"] if narrow else []
    found = improve.report(fp)["suggestions"][:3]
    weak += ["could be better: " + ", ".join(s["title"][0].lower() + s["title"][1:] for s in found)] if found else []
    out.append(f"Good points: {', '.join(good) or 'nothing special'}. Weak points: {'; '.join(weak) or 'none found'}.")
    return "\n".join(f"- {line}" for line in out)


def facts(ctx) -> str:
    """The plan in words and numbers, short enough for a small model."""
    from app.voice.assistant import _env_rooms

    fp, full, name = ctx.fp, names(ctx.fp), _short(ctx.fp)
    light = _env_rooms(ctx)
    to: dict[str, list[str]] = {}
    for touched, o in _doors(fp):
        for rid in touched:
            other = next((name[t] for t in touched if t != rid), "outside")
            if other not in to.setdefault(rid, []):
                to[rid].append(other)
    windows: dict[str, int] = {}
    for o, touched in zip(fp.openings, opening_rooms(fp)):
        for rid in touched if o.kind == "window" else ():
            windows[rid] = windows.get(rid, 0) + 1
    has: dict[str, set[str]] = {}
    for f in fp.fixtures:
        if f.room_id:
            has.setdefault(f.room_id, set()).add("toilet or basin" if f.kind == "round" else "bathtub")
    for s in fp.stairs:
        if s.room_id:
            has.setdefault(s.room_id, set()).add("stair")

    rooms = sorted(fp.rooms, key=lambda r: -r.area_m2)
    lines = [f"This floor has {len(rooms)} rooms, {sum(r.area_m2 for r in rooms):.1f} m2 in total. The largest first:"]
    for r in rooms[:MAX_ROOMS]:
        parts = [f"{r.area_m2:.1f} m2{_rating(r)}"]
        if len(r.polygon) >= 3 and _size(r):
            parts.append(_size(r))
        parts.append(_count(windows.get(r.id, 0), "window"))
        parts.append("doors to " + ", ".join(to[r.id]) if to.get(r.id) else "no door in the drawing")
        parts += [f"has {', '.join(sorted(has[r.id]))}"] if r.id in has else []
        parts += ["marked as an exit"] if r.id in fp.exits else []
        parts += _light(light.get(r.id))
        lines.append(f"- {full[r.id]}: {'; '.join(parts)}")
    if len(rooms) > MAX_ROOMS:
        lines.append(f"- and {len(rooms) - MAX_ROOMS} smaller rooms")
    if not light:
        lines.append("Daylight and fresh air are not worked out yet.")
    lines.append(f"WORKED OUT\n{judged(ctx)}")
    return re.sub(r"\broom_(\d+)", r"room \1", "\n".join(lines))


# --- the answer --------------------------------------------------------------------

_NUMBER = re.compile(r"\d+(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?")
_UNIT = re.compile(r"\s*(?:-|–|to )?\s*(?:%|percent|m2|m²|m\b|cm\b|mm\b|met(?:er|re)s?|sq|square|feet|foot|ft\b|inch|lux|degrees|°|₹|rs\b|rupees|lakhs?|crores?|dollars?|euros?|x \d)", re.I)
_MONEY = re.compile(r"(?:₹|\$|€|£|rs\.?|inr)\s*$", re.I)


def _known(number: str, known: list[float]) -> bool:
    value = float(number.replace(",", ""))
    slack = 0.5 * 10 ** -len(number.split(".")[1]) if "." in number else 0.5
    return any(abs(value - k) <= slack + 1e-9 for k in known)


_NOTES = re.compile(r"(?:\baccording to |\bbased on )?\b(?:the )?(?:facts?|worked[- ]out)(?: section| list| part)?(?:,| (?:(?:clearly |also )?"
                    r"(?:states?|says?|shows?|confirms?|lists?|mentions?|tells?(?: us)?|indicates?)|provided)(?: that)?)\s*", re.I)
_QUOTED = re.compile(r"(?<!\w)[\"'\u2018\u201c](.{3,80}?)[\"'\u2019\u201d](?!\w)")


def works(command: str, fp) -> bool:
    """Would the app understand these words?"""
    from app.analysis.wishes import WishError, read
    from app.voice.assistant import read_intent

    command = command.strip(" .,!")
    if re.fullmatch(r"[/\\](?:suggest|estimate|redesign.*)", command) or re.match(r"(?:put|place) (?:an? |the )?\w.* in (?:the )?\w", command) \
            or command == "check the light and air":
        return True
    if read_intent(command)[0] not in ("unknown", "correction"):
        return True
    try:
        return read(command, fp) is not None
    except WishError:
        return False


def checked(said: str, given: str, fp) -> str:
    """The answer as plain sentences, without those that state a measure nobody gave
    or recommend words the app does not know."""
    said = re.sub(r"[*_`#]+", "", said)
    said = re.sub(r"\s*\n+\s*(?:[-•]\s*|\d+[.)]\s+)?", " ", said).strip()
    said = _NOTES.sub("", said)
    said = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m[1] + m[2].upper(), said)
    known = [float(n.replace(",", "")) for n in _NUMBER.findall(given)]
    keep = []
    for sentence in re.split(r"(?<=[.!?])\s+", said):
        for m in _NUMBER.finditer(sentence):
            measure = _UNIT.match(sentence, m.end()) or _MONEY.search(sentence[:m.start()]) or float(m[0].replace(",", "")) > 20
            if measure and not _known(m[0], known):
                break
        else:
            if not re.search(r"\b(?:typ(?:e|ing)|say(?:ing)?)\b", sentence, re.I) or all(works(q, fp) for q in _QUOTED.findall(sentence)):
                keep.append(sentence)
    out = []
    for sentence in keep:
        if out and len(" ".join(out + [sentence]).split()) > MAX_WORDS:
            break
        out.append(sentence)
    return " ".join(out).strip()


def named(said: str, fp) -> list[str]:
    """The rooms an answer is about, to show them; none when it speaks of many."""
    low, found = said.lower(), []
    for rid, name in sorted(names(fp).items(), key=lambda x: -len(x[1])):
        if re.search(rf"(?<!\w){re.escape(name.lower())}(?!\w)", low):
            low = low.replace(name.lower(), " ")
            found.append(rid)
    return found if len(found) <= 2 else []


def ask(question: str, ctx, extra: str = "") -> str | None:
    """The answer; "" when it held nothing but invented numbers; None when no model answered."""
    known = facts(ctx)
    now = []
    if extra:
        now.append(extra)
    for q, a in ctx.talk[-REMEMBER:]:
        now.append(f"Earlier they said: {q}\nYou answered: {a[:300]}")
    if _CHANGE.search(question):
        now.append(WORDS)
    if ctx.here:
        now.append(f"They are in the {names(ctx.fp)[ctx.here]} now.")
    now.append(f"Question: {question.strip()}")
    later = "\n".join(now)
    data = llm.complete_json(SYSTEM, f"FACTS\n{known}\n\n{later}", tokens=ANSWER_TOKENS)
    if not isinstance(data, dict) or not isinstance(data.get("answer"), str):
        return None
    return checked(data["answer"], f"{known}\n{later}", ctx.fp)
