"""The voice assistant: one sentence in, one spoken answer and view actions out.

    "take me to the kitchen"          -> teleport there (3D / VR)
    "how do I get to the sauna"       -> the route from where you stand, drawn
    "how big is this room"            -> area of the room you are in
    "where is the nearest exit"       -> route to an exit
    "what rooms are there"            -> a short list
    "tell me about the hall"          -> size, doors, windows, neighbours
    "hide the roof" / "top view"      -> view actions
    "this room is the sauna"          -> a correction (undo with "undo")

Same split as the rest of the project: plain rules read the usual phrasings
at once; the local LLM (when on) only picks one of these intents and fills
its slots for sentences the rules cannot read. Every number in an answer
comes from the plan and the room graph, never from the model.

The reply is written to be spoken: short, no ids, numbers rounded.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable

from app.edits import ROOM_TYPES, EditError, _shape, label_type, opening_rooms, resolve_room
from app.llm import answer
from app.llm import client as llm
from app.models import NormalizedFloorplan

INTENTS = ("go_to", "find_path", "compute_area", "total_area", "compare", "chat", "question", "check_egress", "where_am_i",
           "where_is", "list_rooms", "count_rooms", "room_info", "describe_plan", "roof",
           "view", "scenery", "doors", "furnish", "cost", "redesign", "improve", "daylight", "ventilation", "dark_rooms", "correction", "undo", "help",
           "unknown")

HELP = ("You can say: take me to the kitchen; how do I get to the bedroom; how big is this "
        "room; where is the nearest exit; what rooms are there; tell me about the hall; "
        "show or hide the roof, or make it flat; show the trees; textured walls; open the doors; how can I improve this plan; how bright is the kitchen; is the bedroom well ventilated; "
        "which rooms are dark; estimate the cost; redesign the house, like: a bigger kitchen and a second bathroom; put a sofa in the living room; move it left 50 cm; turn it; or fix the plan, like: this room is the sauna.")


@dataclass
class Reply:
    reply: str
    intent: str = "unknown"
    actions: list[dict] = field(default_factory=list)
    result: dict | None = None
    by: str = "rules"          # who read the sentence: "rules" | "llm"
    changed: bool = False      # the plan was edited: reload the 2D/3D views


# --- reading the sentence ------------------------------------------------------

_POLITE = re.compile(
    r"^(?:(?:hey|ok|okay|hi)\s+(?:copilot|assistant|spatial)\s*[,!.]?\s*|please\s+|"
    r"(?:can|could|would|will)\s+you\s+(?:please\s+)?|i\s+(?:want|would\s+like|'d\s+like)\s+to\s+|"
    r"let'?s\s+|now\s+)+", re.I)
_HERE = r"(?:here|this\s+room|the\s+room\s+i'?m\s+in|where\s+i\s+am|my\s+room|me)"
_THE = r"(?:the\s+)?"


def _clean(text: str) -> str:
    t = re.sub(r"\s+", " ", (text or "").strip()).strip(" ?.!")
    t = _POLITE.sub("", t)
    return t.strip(" ?.!,").lower()


_RULES: list[tuple[str, str]] = [
    ("help", r"^(?:help|what can (?:you do|i say|i ask)|commands|how does this work)$"),
    ("undo", r"^(?:undo|undo (?:that|it|the last (?:change|fix|edit))|revert(?: that)?|"
             r"that'?s wrong,? undo)$"),
    ("roof", r"^(?:(?P<on>show|turn on|put on|put back|add|bring back|switch to|change to|use|give me|"
             r"try)\s+(?:an? )?" + _THE + r"|(?:make|change|switch|turn) " + _THE
             + r"roof (?:to |into )?(?:an? |the )?)?"
             r"(?:(?P<flat>flat|concrete|terrace|slab)|(?P<pitched>pitched|sloped|sloping|tiled|tile|"
             r"hipped|gable|gabled|kerala|traditional))(?: roof)?$"),
    ("roof", r"^(?P<on>show|turn on|put on|put back|add|bring back)\s+" + _THE + r"roof$"),
    ("scenery", r"^(?:(?P<on>show|turn on|add|bring back|put|give me)|(?P<off>hide|turn off|remove|"
                r"take away|lose|no))\s+(?:me\s+)?(?:the |some )?(?P<outdoors>trees|garden|outdoors|"
                r"outside|nature|landscape|surroundings|scenery|grass|palms?|sky)(?: around(?: the house)?)?$"),
    ("scenery", r"^(?:make |use |show |switch to |turn on )?(?:the )?(?:(?P<textured>textured|realistic|real)|"
                r"(?P<plain>plain|simple|flat colou?red?))\s+(?:walls|materials|textures|look)$"),
    ("scenery", r"^(?:make (?:it|the walls|the house) )(?:look )?(?:(?P<textured>realistic|textured|real)|"
                r"(?P<plain>plain|simple))$"),
    ("improve", r"^(?:how (?:can|could|do|would) (?:i|we|you) improve|(?:can you )?(?:suggest|recommend|give me|"
                r"show me|any)(?: some| any)? (?:improvements?|ideas|changes)|what (?:should|could|would) "
                r"(?:i|we|you) (?:improve|change)|improve)(?: (?:for|to|in|about|on))?"
                r"(?: (?:this|the|my))?(?: (?:plan|house|layout|blueprint|design|home))?\??$"),
    ("doors", r"^(?:(?P<open>open|swing open|unlock)|(?P<close>close|shut|lock))\s+(?:all\s+)?(?:the\s+|every\s+)?doors?(?:\s+(?:please|now))?$"),
    ("roof", r"^(?P<off>hide|remove|turn off|take off|take away|lose)\s+" + _THE + r"roof$"),
    ("roof", r"^" + _THE + r"roof\s+(?:(?P<on>on)|(?P<off>off))$"),
    ("view", r"^(?:(?P<top>top view|bird'?s?[- ]eye(?: view)?|(?:view |look |see it )?from (?:above|the top)|"
             r"overview|show (?:me )?(?:the )?whole (?:plan|house|building|thing))|"
             r"(?P<reset>reset(?: the)? view|start(?:ing)? (?:view|position)|go back to the start))$"),
    ("where_am_i", r"^(?:where am i|which room am i in|what room (?:is this|am i in)|"
                   r"what is this room|where are we)$"),
    ("find_path", r"^(?:show me |find |what is |what's )?(?:the )?(?:path|route|way)\s+from\s+"
                  + _THE + r"(?P<a>.+?)\s+to\s+" + _THE + r"(?P<b>.+)$"),
    ("chat", r"^(?:(?P<hello>hello|hi|hey|good (?:morning|afternoon|evening)|namaste)(?: there)?|"
             r"(?P<thanks>thanks?|thank you|thx|cheers)(?: (?:you|a lot|so much|very much))*|(?:great|nice|cool|perfect|ok|okay|good)(?: (?P<ok>job|work|thanks))?)$"),
    ("compare", r"^(?:(?:which|what)(?: is|'s)?|show me|where is)\s+" + _THE + r"(?:(?P<k1>\w+(?: room)?) is " + _THE + r")?"
                r"(?:(?P<big>biggest|largest)|(?P<small>smallest|tiniest))(?:\s+(?P<k2>\w+(?: room)?))?"
                r"(?: (?:in|of) (?:the |this )?(?:plan|house|home|apartment|building))?$"),
    ("dark_rooms", r"^(?:which|what) rooms? (?:have|has|get|gets) (?:the )?(?:poor|bad|worst|too little|little|no|not enough) "
                   r"(?:day|sun)?(?:light|ventilation|air|fresh air)$"),
    ("dark_rooms", r"^(?:which|what) rooms? (?:are|is) (?:too )?(?:dark|dim|gloomy|stuffy|"
                   r"badly ventilated|poorly ventilated)|^(?:any|are there(?: any)?) "
                   r"(?:dark|stuffy) rooms|^(?:what are )?(?:the )?(?:daylight|light|"
                   r"ventilation) (?:problems|issues)$"),
    ("daylight", r"^(?:how (?:bright|dark|light|sunny) is|is there enough (?:day)?light in|"
                 r"(?:what is |what's )?(?:the )?(?:daylight|light|illumination|lux|daylight "
                 r"factor)(?: level)?s? (?:in|of|for))\s+" + _THE + r"(?P<r>.+?)\??$"),
    ("daylight", r"^is\s+" + _THE + r"(?P<r>.+?)\s+(?:bright|dark|well lit|light) enough\??$"),
    ("ventilation", r"^(?:is|how well is|how airy is|how is)\s+" + _THE + r"(?P<r>.+?)\s*"
                    r"(?:well |properly |naturally )?(?:ventilated|aired|airy|ventilation)?\??$"
                    r"(?<=ventilated)|^(?:how airy is|what about the (?:air|ventilation) in|"
                    r"(?:what is |what's )?(?:the )?(?:ventilation|air ?flow|fresh air) (?:in|of|"
                    r"for))\s+" + _THE + r"(?P<r2>.+?)\??$"),
    ("find_path", r"^how (?:do|can|would) (?:i|we|you) (?:get|go|walk) from\s+" + _THE
                  + r"(?P<a>.+?)\s+to\s+" + _THE + r"(?P<b>.+)$"),
    ("check_egress", r"^(?:(?:show me |find |where is |where's |what is |what's )?(?:the )?"
                     r"(?:nearest |closest )?(?:exit|way out|emergency exit|escape route|"
                     r"evacuation route|fire exit)|egress|how do i get out|get me out)"
                     r"(?:\s+(?:from|of|for)\s+" + _THE + r"(?P<r>.+))?$"),
    ("find_path", r"^(?:show me |find |what is |what's )?(?:the )?(?:path|route|way)\s+"
                  r"(?:to|into)\s+" + _THE + r"(?P<b>.+)$"),
    ("find_path", r"^how (?:do|can|would) (?:i|we|you) (?:get|go|walk)\s+(?:to|into)\s+"
                  + _THE + r"(?P<b>.+)$"),
    ("go_to", r"^(?:go|take me|teleport(?: me)?|walk|move|bring me|jump|send me|put me|"
              r"lead me|navigate)\s+(?:back\s+)?(?:to|into|in)\s+" + _THE + r"(?P<r>.+)$"),
    ("go_to", r"^(?:enter|visit)\s+" + _THE + r"(?P<r>.+)$"),
    ("total_area", r"^(?:what is |what's )?(?:the )?(?:total|overall|whole|gross)\s+"
                   r"(?:floor\s+)?(?:area|size)(?:\s+of\s+(?:the\s+)?(?:plan|house|home|"
                   r"apartment|flat|building))?$"),
    ("total_area", r"^how (?:big|large) is (?:the |this )?(?:house|home|apartment|flat|"
                   r"building|plan|place)$"),
    ("total_area", r"^(?:what is |what's )?(?:the )?(?:area|size|floor area) of (?:the |this )?(?:whole )?"
                   r"(?:house|home|apartment|flat|building|plan|place|floor)$"),
    ("compute_area", r"^(?:what is |what's )?(?:the )?(?:area|size|floor area)\s+of\s+"
                     + _THE + r"(?P<r>.+)$"),
    ("compute_area", r"^how (?:big|large|small) is\s+" + _THE + r"(?P<r>.+)$"),
    ("compute_area", r"^how many square (?:met(?:er|re)s?|feet) (?:is|has|in)\s+" + _THE
                     + r"(?P<r>.+)$"),
    ("count_rooms", r"^how many\s+(?P<kind>.+?)(?:\s+(?:are there|is there|do we have|"
                    r"does it have|in (?:the |this )?(?:plan|house|home|apartment|building)))*$"),
    ("list_rooms", r"^(?:what|which) rooms(?: are there| do we have| does it have| are in "
                   r"(?:the |this )?(?:plan|house|home|apartment|building))?$|"
                   r"^(?:list|name|read out|show)(?: me)?(?: all)? (?:the )?rooms$"),
    ("describe_plan", r"^(?:describe|summari[sz]e|explain)\s+(?:the |this )?(?:plan|house|"
                      r"home|apartment|flat|building|layout|place)$|"
                      r"^(?:give me )?(?:an |a )?(?:overview|summary|tour)$"),
    ("where_is", r"^where(?: is|'s| are)\s+" + _THE + r"(?P<r>.+)$"),
    ("room_info", r"^(?:tell me about|describe|what about|what is in|what's in|info on|"
                  r"information about)\s+" + _THE + r"(?P<r>.+)$"),
    ("room_info", r"^what(?: is|'s) next to\s+" + _THE + r"(?P<r>.+)$"),
    ("room_info", r"^how many (?:doors|windows) (?:does|do|are in|in|has)\s+" + _THE
                  + r"(?P<r>.+?)(?:\s+have)?$"),
]
_RULES_RE = [(intent, re.compile(pattern, re.I)) for intent, pattern in _RULES]

# Sentences that change the plan rather than ask about it.
_CORRECTION = re.compile(
    r"\b(?:is|are|'s)\s+(?:actually\s+|really\s+|just\s+)?(?:an?|the|one|not)\b|"
    r"\bshould be\b|\brename\b|\bcall (?:it|this|that|room)\b|\blabel\b|\bmerge\b|"
    r"\b(?:delete|remove)\s+(?:the\s+)?(?:room|door|window|opening|stair)|"
    r"\bis\s+(?:a|an)\s+(?:exit|door|window)\b|\bis wrong\b|\bisn'?t\b|\bnot a\b|"
    # any statement "X is Y" ("room 2 is bedroom 2"); questions were read above
    r"^(?!(?:what|where|which|how|who|why|when|is|are|do|does|can|could|should)\b)"
    r".+?\s(?:is|are)\s+\S", re.I)


def read_intent(text: str) -> tuple[str, dict]:
    """(intent, slots) from the rules alone; ("unknown", {}) when they cannot read it."""
    t = _clean(text)
    if not t:
        return "unknown", {}
    for intent, pattern in _RULES_RE:
        m = pattern.match(t)
        if not m:
            continue
        slots = {k: v.strip() for k, v in m.groupdict().items() if v}
        if intent == "count_rooms" and not re.search(r"room|bed|bath|toilet|wc|kitchen|"
                                                     r"sauna|closet|hall|floor", slots.get("kind", "")):
            continue
        return intent, slots
    if _CORRECTION.search(t):
        return "correction", {}
    return "unknown", {}


LLM_PROMPT = (
    "You route a spoken command for a floor-plan assistant. Answer JSON only: "
    '{"intent": one of ' + ", ".join(i for i in INTENTS if i != "unknown") + " or unknown, "
    '"room": string or null, "room_from": string or null, "room_to": string or null, '
    '"on": true/false/null}. '
    "go_to = move the viewer into a room; find_path = route between rooms (room_from null "
    "means from where the user stands); check_egress = way out; where_am_i; where_is = "
    "where a room is; room_info = facts about a room; count_rooms needs room = the kind; "
    "roof uses on; view uses room = 'top' or 'reset'; correction = the user says the plan "
    "is wrong (a room's name, a door, a stair). Copy room names as the user said them. "
    "furnish = furniture or materials: also give \"command\", the wish rewritten as one of: "
    "put a <thing> in the <room>; use the <material> on the <room> floor; move the <thing> "
    "left 50 cm; turn the <thing> 90; remove the <thing>; show me <things>. "
    "cost = what it costs to build the house. "
    "question = they ask for advice or an opinion, or tell something about themselves that needs an answer in words. "
    "redesign = they want the house itself changed: rooms bigger, smaller, new, gone or joined, or a need that asks for it. Never compute anything."
)


def _llm_intent(text: str, room_names: list[str]) -> tuple[str, dict]:
    data = llm.complete_json(LLM_PROMPT, f"Rooms: {', '.join(room_names)}\nCommand: {text}")
    if not isinstance(data, dict):
        return "unknown", {}
    intent = str(data.get("intent") or "unknown")
    if intent not in INTENTS:
        return "unknown", {}
    slots = {}
    if data.get("room"):
        slots["r"] = str(data["room"])
        slots["kind"] = str(data["room"])
    if data.get("command"):
        slots["command"] = str(data["command"])
    if data.get("room_from"):
        slots["a"] = str(data["room_from"])
    if data.get("room_to"):
        slots["b"] = str(data["room_to"])
    if intent == "find_path" and "b" not in slots and "r" in slots:
        slots["b"] = slots["r"]
    if intent == "roof":
        slots["on" if data.get("on") is not False else "off"] = "1"
    if intent == "view":
        slots["top" if str(data.get("room") or "").lower().startswith("top") else "reset"] = "1"
    return intent, slots


# --- plan facts -------------------------------------------------------------------

def _spoken(fp, room_id: str) -> str:
    """'the Kitchen' reads oddly when spoken; 'the kitchen' does not."""
    room = next((r for r in fp.rooms if r.id == room_id), None)
    if room is None or not room.label:
        return f"room {room_id.split('_')[-1]}"
    label = room.label
    # "Living Room" -> "the living room"; acronyms ("WC", "KHH") stay as written.
    words = label.split()
    if all(not (len(w) > 1 and w.isupper()) for w in words):
        label = label.lower()
    return "the " + label


def _inside_point(room) -> tuple[float, float]:
    shape = _shape(room)
    point = shape.representative_point() if not shape.is_empty else None
    if point is None:
        xs = [p.x for p in room.polygon]
        ys = [p.y for p in room.polygon]
        return sum(xs) / len(xs), sum(ys) / len(ys)
    centroid = shape.centroid
    # The centroid when it is inside (it looks centred); else a point that is.
    return ((round(centroid.x, 3), round(centroid.y, 3)) if shape.contains(centroid)
            else (round(point.x, 3), round(point.y, 3)))


def room_at(fp: NormalizedFloorplan, x: float, y: float) -> str | None:
    """The room containing plan point (x, y), else the nearest within 0.5 m."""
    from shapely.geometry import Point as SPoint

    point = SPoint(x, y)
    best, best_d = None, 0.5
    for room in fp.rooms:
        if len(room.polygon) < 3:
            continue
        shape = _shape(room)
        if shape.contains(point):
            return room.id
        d = shape.distance(point)
        if d < best_d:
            best, best_d = room.id, d
    return best


def _door_points(fp: NormalizedFloorplan) -> dict[frozenset, tuple[float, float]]:
    points = {}
    for opening, rooms in zip(fp.openings, opening_rooms(fp)):
        if opening.kind == "door" and len(rooms) == 2:
            key = frozenset(rooms)
            points.setdefault(key, ((opening.start.x + opening.end.x) / 2,
                                    (opening.start.y + opening.end.y) / 2))
    return points


def route_points(fp: NormalizedFloorplan, path: list[str],
                 start: tuple[float, float] | None = None) -> tuple[list, float]:
    """A walkable polyline through the rooms' centres and the doors between
    them (plan metres), and its length. Approximate: room to door to room."""
    rooms = {r.id: r for r in fp.rooms}
    doors = _door_points(fp)
    points: list[tuple[float, float]] = []
    for i, room_id in enumerate(path):
        if room_id not in rooms:
            continue
        if i == 0 and start is not None:
            points.append(start)
        else:
            points.append(_inside_point(rooms[room_id]))
        if i + 1 < len(path):
            door = doors.get(frozenset((room_id, path[i + 1])))
            if door:
                points.append(door)
    length = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
    return [[round(x, 3), round(y, 3)] for x, y in points], round(length, 1)


def _compass(fp: NormalizedFloorplan, room_id: str) -> str:
    room = next(r for r in fp.rooms if r.id == room_id)
    xs = [p.x for r in fp.rooms for p in r.polygon]
    ys = [p.y for r in fp.rooms for p in r.polygon]
    if not xs:
        return ""
    cx, cy = _inside_point(room)
    fx = (cx - min(xs)) / max(1e-6, max(xs) - min(xs))
    fy = (cy - min(ys)) / max(1e-6, max(ys) - min(ys))
    ns = "top" if fy > 0.66 else "bottom" if fy < 0.34 else ""
    ew = "right" if fx > 0.66 else "left" if fx < 0.34 else ""
    if not ns and not ew:
        return "in the middle of the plan"
    return f"at the {ns + ' ' if ns else ''}{ew}{' side' if not ns else ''} of the plan".replace(
        "  ", " ").replace(" side", "" if ns else " side")


def _neighbours(fp: NormalizedFloorplan, room_id: str, graph) -> list[str]:
    if graph is None or room_id not in graph.graph:
        return []
    return sorted(graph.graph.neighbors(room_id))


def _list_names(names: list[str]) -> str:
    if not names:
        return "nothing"
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + " and " + names[-1]


def _m2(value: float) -> str:
    return f"{value:.1f} square metres" if value < 100 else f"{round(value)} square metres"


def _m(value: float) -> str:
    return f"about {round(value)} metres" if value >= 2 else "a few steps"


# --- answering ----------------------------------------------------------------------

@dataclass
class Context:
    fp: NormalizedFloorplan
    graph: object                      # SpatialKnowledgeGraph
    here: str | None = None            # room id the user is in
    here_point: tuple[float, float] | None = None
    correct: Callable[[str], dict] | None = None   # applies a correction; returns a summary
    undo: Callable[[], dict] | None = None
    environment: dict | None = None    # this floor's light & air report, once run
    cost: Callable[[str], object] | None = None     # the building cost; None if not about it
    redesign: Callable[..., object] | None = None   # other versions of the plan; None if not about them
    furnish: Callable[[str], object] | None = None  # furniture and materials; None if not about them
    undo_furnish: Callable[[], bool] | None = None  # True when furnishing was the last change
    placed: list = field(default_factory=list)      # furniture on this floor
    talk: list = field(default_factory=list)        # what was said before: (sentence, reply)


def _resolve(ctx: Context, ref: str | None) -> str:
    if ref is None or re.fullmatch(_HERE, ref.strip().lower()):
        if ctx.here:
            return ctx.here
        raise EditError("I don't know which room you're in. Say a room's name, or move into "
                        "a room in the 3D view first.")
    ref = re.sub(r"\s+(?:please|now)$", "", ref.strip(), flags=re.I) or ref
    try:
        return resolve_room(ctx.fp, ref)
    except EditError:
        return _retry(ctx, ref)


def _retry(ctx: Context, ref: str) -> str:
    # "the master bedroom" -> "bedroom"; "kitchen area" -> "kitchen"
    words = ref.split()
    for size in range(len(words) - 1, 0, -1):
        for start in range(0, len(words) - size + 1):
            try:
                return resolve_room(ctx.fp, " ".join(words[start:start + size]))
            except EditError:
                continue
    return resolve_room(ctx.fp, ref)  # raises with the list of rooms


def _names_a_part(text: str) -> bool:
    from app.analysis.wishes import about_rooms

    return about_rooms(text) or bool(re.search(r"\d|\b(?:this|here|room|door|window|opening|stair|step|wardrobe|cabinet|exit|wall|plan|scale)", text.lower()))


_ROOM_WORDS = re.compile(r"\b(?:room|" + "|".join(re.escape(w) for w in sorted(ROOM_TYPES, key=len, reverse=True) if len(w) > 2) + r")", re.I)


def _in_words(text: str, ctx: Context) -> Reply:
    """An open question: the model answers it from the plan's facts."""
    if not llm.enabled():
        return Reply("That needs the language model, and it is off. Start Ollama (ollama pull qwen3.5:4b, once) and ask again. "
                     "Without it I can still tell you sizes, routes, light, air and cost, and suggest improvements.", "question")
    said = answer.ask(text, ctx)
    if said is None:
        why = llm.status().get("last_error")
        return Reply(f"The language model did not answer{f' ({why})' if why else ''}. Please ask again.", "question")
    if not said:
        return Reply("I can't answer that from what the drawing tells me, and I don't want to guess a number.", "question", by="llm")
    rooms = answer.named(said, ctx.fp)
    return Reply(said, "question", [{"type": "highlight", "rooms": rooms}] if rooms else [], by="llm")


def respond(text: str, ctx: Context) -> Reply:
    """Answer one command. Never raises for a sentence it cannot use; it says so."""
    intent, slots = read_intent(text)
    by = "rules"
    asked = intent in ("unknown", "correction") and answer.is_question(text)
    if asked:
        intent = "unknown"        # a question never changes the plan
    if intent == "correction" and llm.enabled() and not _names_a_part(text):
        intent = "unknown"        # "my mother is moving in": nothing on the plan is named, so ask the model
    try:
        done = ctx.cost(text) if ctx.cost else None
        if done is not None:
            return Reply(done.reply, "cost", [], done.result)
        if asked and llm.enabled() and not answer.is_wish(text):
            done = ctx.furnish(_clean(text)) if ctx.furnish else None
            return Reply(done.reply, "furnish", done.actions, done.result) if done else _in_words(text, ctx)
        done = ctx.redesign(text) if ctx.redesign and intent in ("unknown", "correction") else None
        if done is not None:
            return Reply(done.reply, "redesign", done.actions, done.result, changed=done.changed, by=done.by)
        # "The sofa is 2 m wide" reads like a correction of the plan: ask the furniture first.
        if intent in ("unknown", "correction") and ctx.furnish:
            done = ctx.furnish(_clean(text))
            if done is not None:
                return Reply(done.reply, "furnish", done.actions, done.result)
        if asked:
            return _in_words(text, ctx)
        if intent == "unknown" and llm.enabled():
            names = [r.label or r.id for r in ctx.fp.rooms]
            intent, slots = _llm_intent(text, names)
            by = "llm"
            if intent == "cost":
                done = ctx.cost("estimate") if ctx.cost else None
                if done is not None:
                    return Reply(done.reply, "cost", [], done.result, by=by)
                intent = "unknown"
            if intent == "redesign":
                done = ctx.redesign(text, sure=True) if ctx.redesign else None
                if done is not None:
                    return Reply(done.reply, "redesign", done.actions, done.result, changed=done.changed, by=by)
                intent = "unknown"
            if intent == "furnish":
                done = ctx.furnish(_clean(slots.get("command", ""))) if ctx.furnish else None
                if done is not None:
                    return Reply(done.reply, "furnish", done.actions, done.result, by=by)
                intent = "unknown"
            if intent in ("question", "unknown"):
                return _in_words(text, ctx)
        reply = _answer(intent, slots, text, ctx)
    except EditError as exc:
        # "where is the best place for a piano": read as a room's name, but it is not one.
        if by == "rules" and intent not in ("correction", "undo", "go_to") and answer.is_question(text) and llm.enabled() \
                and not any(_ROOM_WORDS.search(v) or re.fullmatch(_HERE, v) for v in slots.values()):
            return _in_words(text, ctx)
        reply = Reply(reply=str(exc), intent=intent)
    except ValueError as exc:  # graph: no path, unknown room
        reply = Reply(reply=str(exc), intent=intent)
    reply.by = by if intent != "unknown" else "rules"
    return reply


def _answer(intent: str, slots: dict, text: str, ctx: Context) -> Reply:
    fp, graph = ctx.fp, ctx.graph
    if not fp.rooms and intent not in ("help", "roof", "scenery", "doors", "view", "undo", "correction"):
        return Reply("This plan has no rooms yet, so I can't answer that.", intent)

    if intent == "help":
        return Reply(HELP, intent)

    if intent == "chat":
        return Reply("Hello! Ask me anything about this plan." if "hello" in slots else "You're welcome." if "thanks" in slots or slots.get("ok") == "thanks"
                     else "Good. What next?", intent)

    if intent == "compare":
        kind = next((k for k in (slots.get("k1"), slots.get("k2")) if k and k not in ("room", "one", "space")), None)
        rooms = [r for r in fp.rooms if not kind or label_type(r.label) == ROOM_TYPES.get(kind, kind.capitalize())]
        if not rooms:
            return Reply(f"There is no {kind} in this plan.", intent)
        rooms.sort(key=lambda r: r.area_m2, reverse="big" in slots)
        best, word = rooms[0], "largest" if "big" in slots else "smallest"
        more = f" Next comes {_spoken(fp, rooms[1].id)} with {_m2(rooms[1].area_m2)}." if len(rooms) > 1 else ""
        return Reply(f"The {word} {kind or 'room'} is {_spoken(fp, best.id)}, {_m2(best.area_m2)}.{more}", intent,
                     [{"type": "highlight", "rooms": [best.id]}], {"room": best.id, "area_m2": best.area_m2})

    if intent in ("daylight", "ventilation", "dark_rooms"):
        return _environment_answer(intent, slots, ctx)
    if intent == "undo":
        if ctx.undo_furnish and ctx.undo_furnish():
            return Reply("Undone.", intent, [{"type": "furnish"}])
        if ctx.undo is None:
            return Reply("There's nothing to undo here.", intent)
        ctx.undo()
        return Reply("Done, I undid the last change.", intent, [{"type": "reload"}], changed=True)

    if intent == "scenery":
        if "outdoors" in slots:
            on = "off" not in slots
            return Reply("Trees and garden on." if on else "Outdoors off.", intent,
                         [{"type": "outdoors", "on": on}])
        textured = "plain" not in slots
        return Reply("Textured walls on." if textured else "Plain walls.", intent,
                     [{"type": "look", "textured": textured}])
    if intent == "improve":
        from app.analysis import improve

        found = improve.report(fp)
        top = found["suggestions"][:3]
        if not top:
            return Reply(" ".join(found["notes"]), intent)
        ideas = [re.sub(r"\s*\(room_\d+\)", "", s["title"]) for s in top]
        return Reply(f"{len(found['suggestions'])} idea{'s' if len(found['suggestions']) != 1 else ''}: "
                     + "; ".join(ideas) + ". Say, for example, apply idea 1.", intent,
                     [{"type": "highlight", "rooms": sorted({r for s in top for r in s["rooms"]})}],
                     result=found)
    if intent == "doors":
        opening = "close" not in slots
        return Reply("Opening the doors." if opening else "Closing the doors.", intent,
                     [{"type": "doors", "open": opening}])
    if intent == "roof":
        style = "flat" if "flat" in slots else "pitched" if "pitched" in slots else None
        on = "on" in slots or style is not None
        action = {"type": "roof", "on": on}
        if style:
            action["style"] = style
            text = "Flat concrete roof on." if style == "flat" else "Pitched tiled roof on."
        else:
            text = "Roof on." if on else "Roof off."
        return Reply(text, intent, [action])

    if intent == "view":
        mode = "top" if "top" in slots else "reset"
        return Reply("Here's the view from above." if mode == "top" else "Back to the start.",
                     intent, [{"type": "view", "mode": mode}])

    if intent == "where_am_i":
        if not ctx.here:
            return Reply("I can't tell where you are. In the 3D view, walk or teleport into a "
                         "room and ask again.", intent)
        room = next(r for r in fp.rooms if r.id == ctx.here)
        return Reply(f"You're in {_spoken(fp, ctx.here)}, {_m2(room.area_m2)}.", intent,
                     [{"type": "highlight", "rooms": [ctx.here]}], {"room": ctx.here})

    if intent == "go_to":
        room_id = _resolve(ctx, slots.get("r"))
        room = next(r for r in fp.rooms if r.id == room_id)
        x, y = _inside_point(room)
        return Reply(f"Taking you to {_spoken(fp, room_id)}.", intent,
                     [{"type": "teleport", "room": room_id, "label": room.label,
                       "point": [x, y]},
                      {"type": "highlight", "rooms": [room_id]}], {"room": room_id})

    if intent == "find_path":
        start = _resolve(ctx, slots.get("a"))
        end = _resolve(ctx, slots.get("b"))
        if start == end:
            return Reply(f"You're already in {_spoken(fp, end)}.", intent,
                         [{"type": "highlight", "rooms": [end]}], {"path": [end], "hops": 0})
        path = graph.find_path(start, end)
        from_here = slots.get("a") is None or start == ctx.here
        points, length = route_points(fp, path, ctx.here_point if from_here else None)
        steps = [_spoken(fp, r) for r in path[1:-1]]
        doors = len(path) - 1
        origin = "here" if from_here and ctx.here else _spoken(fp, start)
        if steps:
            reply = (f"From {origin} to {_spoken(fp, end)}, go through {_list_names(steps)}: "
                     f"{doors} doors, {_m(length)}.")
        else:
            reply = (f"{_spoken(fp, end).capitalize()} is the next room from {origin}, "
                     f"through one door, {_m(length)}.")
        return Reply(reply, intent, [{"type": "route", "rooms": path, "points": points,
                                      "distance_m": length},
                                     {"type": "highlight", "rooms": path}],
                     {"path": path, "hops": doors, "approx_distance_m": length})

    if intent == "check_egress":
        start = _resolve(ctx, slots.get("r"))
        try:
            result = graph.check_egress(start)
        except ValueError:
            if not graph.exits:
                return Reply("No exits are marked on this plan, and I can't guess one. Tell me "
                             "which room leads outside, for example: the hall is an exit.", intent)
            return Reply(f"I can't find a way from {_spoken(fp, start)} to an exit; a door may "
                         "be missing from the plan.", intent)
        path = result["path"]
        points, length = route_points(fp, path, ctx.here_point if start == ctx.here else None)
        exit_room = path[-1]
        if len(path) == 1:
            reply = f"{_spoken(fp, start).capitalize()} is itself an exit."
        else:
            steps = [_spoken(fp, r) for r in path[1:-1]]
            via = f", going through {_list_names(steps)}" if steps else ""
            reply = f"The nearest exit is through {_spoken(fp, exit_room)}{via}, {_m(length)}."
        if result.get("provisional_exits"):
            reply += (" No exits are marked yet, so I assumed the end rooms are exits. "
                      "Say, for example, the hall is an exit.")
        result = {**result, "approx_distance_m": length}
        return Reply(reply, intent, [{"type": "route", "rooms": path, "points": points,
                                      "distance_m": length, "exit": True},
                                     {"type": "highlight", "rooms": path}], result)

    if intent == "compute_area":
        room_id = _resolve(ctx, slots.get("r"))
        room = next(r for r in fp.rooms if r.id == room_id)
        area = float(graph.compute_area(room_id)) if graph and room_id in graph.room_geometry \
            else room.area_m2
        reply = f"{_spoken(fp, room_id).capitalize()} is {_m2(area)}."
        if any(w.startswith("Scale uncalibrated") for w in fp.warnings):
            reply += " The scale was estimated, so treat that as approximate."
        return Reply(reply, intent, [{"type": "highlight", "rooms": [room_id]}],
                     {"room": room_id, "area_m2": round(area, 2)})

    if intent == "total_area":
        total = sum(r.area_m2 for r in fp.rooms)
        return Reply(f"The rooms add up to {_m2(total)}, in {len(fp.rooms)} rooms.", intent,
                     result={"area_m2": round(total, 2), "rooms": len(fp.rooms)})

    if intent == "list_rooms":
        named = [_spoken(fp, r.id) for r in fp.rooms if r.label]
        unnamed = len(fp.rooms) - len(named)
        reply = f"There are {len(fp.rooms)} rooms"
        if named and unnamed:
            more = "one more" if unnamed == 1 else f"{unnamed} more"
            reply += f": {_list_names(named + [more + ' without a name'])}"
        elif named:
            reply += f": {_list_names(named)}"
        else:
            reply += ", none of them named yet"
        return Reply(reply + ".", intent, [{"type": "highlight", "rooms": [r.id for r in fp.rooms]}],
                     {"rooms": [r.id for r in fp.rooms]})

    if intent == "count_rooms":
        kind = re.sub(r"^(?:the\s+)?", "", slots.get("kind", "rooms")).strip()
        singular = re.sub(r"(?:es|s)$", "", kind) if kind not in ("rooms", "room") else "room"
        if kind in ("rooms", "room"):
            return Reply(f"There are {len(fp.rooms)} rooms.", intent,
                         result={"count": len(fp.rooms)})
        from app.edits import canonical_label

        target = canonical_label(singular).lower()
        hits = [r.id for r in fp.rooms if r.label and (
            (label_type(r.label) or "").lower() == target or singular.lower() in r.label.lower())]
        word = kind if len(hits) != 1 else singular
        return Reply(f"There {'is' if len(hits) == 1 else 'are'} {len(hits) or 'no'} {word}.",
                     intent, [{"type": "highlight", "rooms": hits}] if hits else [],
                     {"count": len(hits), "rooms": hits})

    if intent in ("where_is", "room_info"):
        room_id = _resolve(ctx, slots.get("r"))
        room = next(r for r in fp.rooms if r.id == room_id)
        touches = opening_rooms(fp)
        doors = sum(1 for o, rs in zip(fp.openings, touches) if o.kind == "door" and room_id in rs)
        windows = sum(1 for o, rs in zip(fp.openings, touches) if o.kind == "window" and room_id in rs)
        nbrs = [_spoken(fp, r) for r in _neighbours(fp, room_id, graph)]
        actions = [{"type": "highlight", "rooms": [room_id]}]
        if intent == "where_is":
            reply = f"{_spoken(fp, room_id).capitalize()} is {_compass(fp, room_id)}"
            reply += f", next to {_list_names(nbrs)}." if nbrs else "."
            if ctx.here and ctx.here != room_id:
                try:
                    path = graph.find_path(ctx.here, room_id)
                    points, length = route_points(fp, path, ctx.here_point)
                    reply += f" It's {_m(length)} from here."
                    actions.insert(0, {"type": "route", "rooms": path, "points": points,
                                       "distance_m": length})
                except ValueError:
                    pass
            return Reply(reply, intent, actions, {"room": room_id})
        parts = [f"{_spoken(fp, room_id).capitalize()} is {_m2(room.area_m2)}"]
        parts.append(f"with {doors} door{'s' if doors != 1 else ''} and "
                     f"{windows} window{'s' if windows != 1 else ''}")
        reply = ", ".join(parts) + "."
        if nbrs:
            reply += f" It opens to {_list_names(nbrs)}."
        if room_id in fp.exits:
            reply += " It's marked as an exit."
        stairs = sum(1 for s in fp.stairs if s.room_id == room_id)
        if stairs:
            reply += " There's a stair in it."
        return Reply(reply, intent, actions, {"room": room_id, "area_m2": room.area_m2,
                                              "doors": doors, "windows": windows})

    if intent == "describe_plan":
        total = sum(r.area_m2 for r in fp.rooms)
        named = [_spoken(fp, r.id) for r in fp.rooms if r.label]
        doors = sum(1 for o in fp.openings if o.kind == "door")
        windows = sum(1 for o in fp.openings if o.kind == "window")
        reply = (f"{len(fp.rooms)} rooms, {_m2(total)} in all, with {doors} doors and "
                 f"{windows} windows.")
        if named:
            reply += f" Named rooms: {_list_names(named[:8])}"
            reply += f" and {len(named) - 8} more." if len(named) > 8 else "."
        if fp.stairs:
            reply += f" There {'is a stair' if len(fp.stairs) == 1 else f'are {len(fp.stairs)} stairs'}."
        return Reply(reply, intent, result={"rooms": len(fp.rooms), "area_m2": round(total, 2)})

    if intent == "correction":
        if ctx.correct is None:
            return Reply("I can't change this plan from here.", intent)
        said = _here_words(text, ctx)
        summary = ctx.correct(said)
        changes = [_speakable(c) for c in (summary.get("changes") or summary.get("understood") or [])]
        reply = ("Done: " + "; ".join(changes) + ". Say undo if that's wrong.") if changes \
            else "I didn't change anything."
        return Reply(reply, intent, [{"type": "reload"}], summary, changed=bool(changes))

    return Reply("Sorry, I didn't get that. " + HELP, "unknown")


def _speakable(change: str) -> str:
    """'room_2: unnamed -> Kitchen' -> 'room 2 is now Kitchen'."""
    change = re.sub(r"\broom_(\d+)", r"room \1", change)
    m = re.match(r"^(room \d+): .+? -> (.+)$", change)
    if m:
        return f"{m.group(1)} is now {m.group(2)}"
    return change.replace(" -> ", " to ")


def _here_words(text: str, ctx: Context) -> str:
    """'this room is the sauna' -> 'room_4 is the sauna' when the user is in room_4."""
    if not ctx.here:
        return text
    return re.sub(r"\b(?:this room|the room i'?m in|here)\b", ctx.here, text, flags=re.I)


# --- light & air (answers from the last analysis) ---------------------------------

def _env_rooms(ctx: Context) -> dict[str, dict]:
    env = ctx.environment or {}
    levels = env.get("levels") or []
    return {r["room_id"]: r for r in (levels[0]["rooms"] if levels else [])}


def _environment_answer(intent: str, slots: dict, ctx: Context) -> Reply:
    rooms = _env_rooms(ctx)
    if not rooms:
        return Reply(reply="I haven't worked out the light and air yet. "
                           "Say: check the light and air. Then ask me again.", intent=intent)
    if intent == "dark_rooms":
        dark = [r for r in rooms.values()
                if r["daylight"]["status"] in ("too dark", "slightly low")
                or (r["daylight"]["status"] == "no window" and r["daylight"]["target_df"])]
        stuffy = [r for r in rooms.values()
                  if r.get("ventilation", {}).get("status") in ("poor", "windows do not open")]
        name = lambda r: _spoken(ctx.fp, r["room_id"])  # noqa: E731
        parts = []
        parts.append(f"Too dark: {_list_names([name(r) for r in dark])}." if dark
                     else "Every living space gets enough daylight.")
        if stuffy:
            parts.append(f"Poorly ventilated: {_list_names([name(r) for r in stuffy])}.")
        return Reply(reply=" ".join(parts), intent=intent,
                     result={"dark": [r["room_id"] for r in dark],
                             "stuffy": [r["room_id"] for r in stuffy]})
    room_id = _resolve(ctx, slots.get("r") or slots.get("r2"))
    room = rooms.get(room_id)
    spoken = _spoken(ctx.fp, room_id)
    if room is None:
        return Reply(reply=f"I have no light and air figures for {spoken}; run the analysis "
                           "again.", intent=intent)
    if intent == "daylight":
        d = room["daylight"]
        verdict = {
            "meets target": "that's bright enough",
            "slightly low": "a little under what it should get",
            "too dark": "that's too dark",
            "no window": "it has no window",
            "borrowed light": "it has no window, so that light comes in from next door",
            "no target": "there's no target for that kind of room",
        }.get(d["status"], d["status"])
        target = f" against a target of {d['target_df']:g} percent" if d.get("target_df") else ""
        text = (f"{spoken.capitalize()} averages a {d['avg_df']:.1f} percent daylight factor, about "
                f"{d['avg_lux']} lux on a dull day{target}; {verdict}.")
        return Reply(reply=text, intent=intent, result={"room": room_id, "daylight": d},
                     actions=[{"type": "highlight", "rooms": [room_id]}])
    v = room.get("ventilation") or {}
    status = v.get("status", "")
    if status == "windows do not open":
        text = f"{spoken.capitalize()} has windows, but none of them open, so it gets no fresh air from outside."
    elif status in ("no openable window", "needs extract fan"):
        text = f"{spoken.capitalize()} has no window that opens" + (
            "; it needs an extract fan." if status == "needs extract fan" else ".")
    else:
        how = {"cross": "air crosses the room between windows on different sides",
               "through": f"air flows through to {v.get('via_label') or 'the next room'}",
               "single-sided": "windows on one side only",
               "stack": "air rises up the stairwell"}.get(v.get("mode"), v.get("mode", ""))
        text = (f"{spoken.capitalize()} gets about {v.get('ach', 0):g} air changes an hour with the "
                f"windows open, {how}. That's {status}.")
    return Reply(reply=text, intent=intent, result={"room": room_id, "ventilation": v},
                 actions=[{"type": "highlight", "rooms": [room_id]}])
