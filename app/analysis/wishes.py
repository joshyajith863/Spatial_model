"""Read a wish for the house in plain words: "a bigger kitchen and a second
bathroom", "open up the kitchen and the living room", "3 bedrooms".

Rules read it. They are strict: a sentence with a word they do not know is
left alone, so "make the sofa bigger" or "how big is the kitchen" never
changes a wall. When someone clearly asks for a redesign (`sure`), the
language model may read what the rules cannot. It only says what is wanted;
where walls go is worked out in redesign.py.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.analysis.reshape import name
from app.edits import ROOM_TYPES, canonical_label, label_type
from app.llm import client as llm
from app.models import NormalizedFloorplan

SQFT_M2 = 0.092903
DO = ("bigger", "smaller", "add", "join", "remove", "become", "swap", "keep")
MANY = {"Bedroom", "Bathroom", "WC", "Office", "Storage", "Closet"}   # a house may want another one


class WishError(ValueError):
    """The text is for people."""


@dataclass
class Wish:
    do: str
    rooms: list[str] = field(default_factory=list)   # the rooms it is about; for "add": what it goes next to
    kind: str | None = None                          # what is added, or what a room becomes
    to_m2: float | None = None
    by_m2: float | None = None
    much: bool = False

    def words(self, fp: NormalizedFloorplan) -> str:
        r = [name(fp, i) for i in self.rooms if any(x.id == i for x in fp.rooms)]
        kind = (self.kind or "").lower() if self.kind != "WC" else "WC"
        size = f" of {self.to_m2:.0f} m²" if self.to_m2 else ""
        a = "an" if kind[:1] in "aeiou" and kind else "a"
        return {"bigger": f"{' and '.join(r)} bigger" + (f" ({self.to_m2:.0f} m²)" if self.to_m2 else ""),
                "smaller": f"{' and '.join(r)} smaller" + (f" ({self.to_m2:.0f} m²)" if self.to_m2 else ""),
                "add": f"{a} new {kind}{size}".replace("an new", "a new") + (f" next to {r[0]}" if r else ""),
                "join": f"{' and '.join(r)} as one room", "remove": f"no {' or '.join(x.removeprefix('the ') for x in r)}",
                "become": f"{' and '.join(r)} as {a} {kind}", "swap": f"{' and '.join(r)} swapped",
                "keep": f"{' and '.join(r)} left alone"}[self.do]


@dataclass
class Reading:
    wishes: list[Wish]
    by: str = "rules"
    notes: list[str] = field(default_factory=list)


# --- words -------------------------------------------------------------------------------

NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
NOT_ROOMS = {"ensuite", "wardrobe", "store", "bath", "shower", "deck", "s", "k", "at", "et", "th", "rt", "mh", "oh", "tk", "vh", "ph", "kh", "var"}
KINDS = sorted((w for w in ROOM_TYPES if w not in NOT_ROOMS and len(w) > 1), key=len, reverse=True)

# (action, words). The first that is found wins; the order matters.
ACTIONS = [
    ("join", r"open(?:ed)? up|open[- ]plan|open|join(?:ed)?|combined?|merged?|connect(?:ed)?|knock(?:ed)? through|"
             r"(?:remove|take out|take away|knock down|break|demolish) (?:the )?walls? between|no walls? between|(?:in ?to )?(?:one|a single)(?: big| large)? (?:room|space)"),
    ("swap", r"swap(?:ped)?|exchange|switch|trade(?: places)?"),
    ("keep", r"keep|leave|do not (?:touch|change|shrink|move)|without (?:touching|changing|shrinking)|not (?:touching|changing)|same size|as (?:it is|they are)|alone"),
    ("remove", r"get rid of|do not (?:need|want)|remove|delete|drop|without|no longer|no"),
    ("bigger", r"bigger|larger|wider|longer|enlarged?|expand(?:ed)?|extend(?:ed)?|increased?|grow|roomier|(?:more )?spacious|(?:more|extra) (?:space|room)|big|large"),
    ("smaller", r"smaller|narrower|shorter|shrink|shrunk|reduced?|less (?:space|room)|small"),
    ("add", r"add(?:ed|itional)?|another|second|third|fourth|extra|more|new|create|build|make room for|fit in|squeeze in|include"),
]
FILLER = set("""a an the my our we i us it its is that so please pls would like love want wants wanted need needs to have has had having with can could you
may might should shall must will be become get give let make makes made do for of in on at as from than then also too just really very some much lot way bit
little slightly by more house home plan layout space version versions redesign design change changes alter try maybe and with into there here all both each
if possible instead least about around roughly me one room rooms next beside near attached own size side out thanks thank""".split()) - {"is"}
BESIDE = r"(?:next to|beside|near|attached to|adjacent to|close to|for|in|inside|off|to|with|from|of)"
SIZE = re.compile(r"(?P<by>\bby )?(?:\bat least |\bto |\bof |\babout |\baround )?(?P<n>\d+(?:\.\d+)?) ?"
                  r"(?P<u>%|percent|m2|m²|sqm|sq\.? ?m|square met(?:er|re)s?|sq\.? ?ft|sqft|square (?:feet|foot))(?!\w)(?P<rel> (?:more|bigger|larger|smaller|less|extra))?")


def _tidy(text: str) -> str:
    text = re.sub(r"[’`]", "'", text.lower().strip())
    for short, full in (("i'd", "i would"), ("we'd", "we would"), ("don't", "do not"), ("let's", "let us"), ("doesn't", "does not"), ("en-suite", "ensuite")):
        text = text.replace(short, full)
    text = re.sub(r"(?:is |are |feels |looks )?(?:far |much |way |a bit |a little )?too (?:small|tiny|narrow|cramped)|(?:is|feels) (?:cramped|tiny)", "bigger", text)
    text = re.sub(r"(?:is |are |feels |looks )?(?:far |much |way |a bit |a little )?too (?:big|large|wide)", "smaller", text)
    return re.sub(r"\s+", " ", re.sub(r"[!?\"()]|\.(?!\d)", " ", text)).strip()


@dataclass
class _Mention:
    said: str
    kind: str
    plural: bool
    number: str | None = None

    def find(self, fp: NormalizedFloorplan) -> list[str]:
        if self.kind == "#":
            rid = f"room_{self.number}"
            if not any(r.id == rid for r in fp.rooms):
                raise WishError(f"There is no room {self.number} in this plan.")
            return [rid]
        wanted = f"{self.kind} {self.number}" if self.number else None
        same = [r for r in fp.rooms if r.label and (r.label == wanted if wanted else label_type(r.label) == self.kind)]
        if not same and not wanted:
            word = re.sub(r" room$", "", self.kind.lower())
            same = [r for r in fp.rooms if r.label and re.search(rf"\b{re.escape(word)}\b", r.label.lower())]
        if not same:
            raise WishError(f"There is no {(wanted or self.kind).lower() if self.kind != 'WC' else 'WC'} in this plan. Name the rooms first, "
                            "like: room 3 is the kitchen." if not any(r.label for r in fp.rooms) else
                            f"There is no {(wanted or self.kind).lower() if self.kind != 'WC' else 'WC'} in this plan.")
        same.sort(key=lambda r: r.area_m2, reverse="master" in self.said)
        return [r.id for r in (same if self.plural else same[:1])]


def _mentions(text: str) -> tuple[str, list[_Mention]]:
    """Put a mark, <0>, <1>..., for every room."""
    found: list[_Mention] = []

    def mark(m) -> str:
        said = m.group(0)
        if m.group("id"):
            found.append(_Mention(said, "#", False, m.group("id")))
        else:
            word = m.group("kind")
            found.append(_Mention(said, ROOM_TYPES[word], bool(m.group("s")), m.group("n")))
        return f"<{len(found) - 1}>"

    kinds = "|".join(re.escape(k) for k in KINDS)
    return re.sub(rf"\broom (?P<id>\d+)\b|\b(?P<kind>{kinds})(?P<s>e?s)?\b(?: (?P<n>\d+)\b(?! ?(?:m\b|m2|m²|%|sq|percent|square)))?", mark, text), found


def about_rooms(text: str) -> bool:
    """Does the sentence name a room at all?"""
    return bool(_mentions(_tidy(text))[1])


def _read(text: str, fp: NormalizedFloorplan, sure: bool) -> Reading | None:
    text = _tidy(text)
    text = re.sub(r"^[\\/]? ?re-?design\b(?: (?:the|my|our) (?:house|home|plan|layout))?(?: (?:with|so that|to have|for))?[: ]*", "", text)
    text = re.sub(r"\ban? ensuite(?: bathroom)?", "an ensuite", text)
    size, marks = [], r"<(\d+)>"

    def sized(m) -> str:
        size.append(m)
        return f" @{len(size) - 1} "
    text, rooms = _mentions(SIZE.sub(sized, text) if SIZE.search(text) else text)
    if not rooms:
        return None
    text = re.sub(rf"between (?:the )?{marks} (?:and|from) (?:the )?{marks}", r"between <\1> <\2>", text)
    parts = [p.strip() for p in re.split(r"[,;]|\b(?:and|but|then|plus|while|also)\b", text) if p.strip()]

    # What each part asks for. A part with only a room takes the action beside it.
    read = []
    for part in parts:
        do = next((d for d, words in ACTIONS if re.search(rf"\b(?:{words})\b", part)), None)
        rest = part
        for d, words in ACTIONS:
            rest = re.sub(rf"\b(?:{words})\b", " ", rest)
        ensuite = "ensuite" in rest
        become = re.search(rf"(?:{marks}|\bit) (?:in ?to|to|as) (?:an? |the )?(?:new )?{marks}", part)
        verb = re.search(r"\b(?:turn|convert|change|use|make|transform)\b", part)
        rest = re.sub(rf"{marks}|@\d+|\bensuite\b|\b(?:turn|convert|use|transform|adjacent|close|off|inside)\b", " ", rest)
        unknown = [w for w in re.findall(r"[^\s]+", rest) if w not in FILLER and w not in NUMBERS and not w.isdigit()]
        if unknown:
            return None
        read.append({"part": part, "do": "become" if become and verb and become.group(1) else do,
                     "rooms": [int(i) for i in re.findall(marks, part)], "ensuite": ensuite,
                     "sizes": [size[int(i)] for i in re.findall(r"@(\d+)", part)]})

    wishes: list[Wish] = []
    for i, r in enumerate(read):
        if not r["rooms"] and (r["do"] or r["sizes"]):      # "... and make it bigger"
            if r["do"] not in (None, "bigger", "smaller", "keep") or not re.search(r"\bit\b", r["part"]) or not i or not read[i - 1]["rooms"]:
                return None
            r["rooms"] = read[i - 1]["rooms"][:1]
        if r["do"] is None and r["rooms"] and not r["sizes"] and not r["ensuite"]:
            bare = not re.search(r"\b(?:need|want|like|have|give|get|\d+|two|three|four|five|six)\b", re.sub(marks, "", r["part"]))
            before = next((x for x in reversed(read[:i]) if x["do"]), None)
            after = next((x for x in read[i + 1:] if x["do"]), None)
            if before is None and after and bare and after["do"] in ("bigger", "smaller", "join", "swap"):
                r["do"] = after["do"]
            elif before and (bare or before["do"] != "add"):
                r["do"] = before["do"]
        wishes += _wishes(r, rooms, fp, sure)

    # Rooms to join or swap may have been listed over several parts.
    out: list[Wish] = []
    for w in wishes:
        last = out[-1] if out else None
        if w.do in ("join", "swap") and last and last.do == w.do and len(last.rooms) == 1:
            last.rooms += [x for x in w.rooms if x not in last.rooms]
        else:
            out.append(w)
    for w in out:
        if w.do == "join" and len(w.rooms) == 1:       # "an open kitchen": to where people sit
            w.rooms += _to_open(fp, w.rooms[0])
        if w.do in ("join", "swap") and len(w.rooms) < 2:
            raise WishError("Which two rooms? Say it like: open up the kitchen and the living room.")
    if not out or (not sure and all(w.do == "keep" for w in out)):
        return None
    return Reading(out)


def _to_open(fp: NormalizedFloorplan, rid: str) -> list[str]:
    from app.analysis.reshape import shared_walls

    order = {"Living Room": 0, "Dining Room": 1, "Kitchen": 2}
    near = [r for r in fp.rooms if r.id != rid and label_type(r.label) in order and shared_walls(fp, rid, r.id)]
    return [r.id for r in sorted(near, key=lambda r: order[label_type(r.label)])[:1]]


def _wishes(r: dict, rooms: list[_Mention], fp: NormalizedFloorplan, sure: bool) -> list[Wish]:
    part, do, at = r["part"], r["do"], [rooms[i] for i in r["rooms"]]
    much = bool(re.search(r"\b(?:much|lot|way|big|huge)\b", part))

    if r["ensuite"]:
        beside = at[0].find(fp) if at else _Mention("bedroom", "Bedroom", False).find(fp)
        return [Wish("add", beside, "Bathroom")]
    if not at:
        return []
    if do == "become":
        if at[1].kind == "#":
            raise WishError("What should it become? Say it like: turn the office into a bedroom.")
        return [Wish("become", at[0].find(fp), at[1].kind)]

    # "3 bedrooms" is how many there should be; "3 more bedrooms" how many to add.
    count = re.search(r"\b(\d+|one|two|three|four|five|six)\b(?P<more> (?:more|extra|additional|new|other))?[a-z ]*<\d+>", re.sub(r"@\d+", "", part))
    n = NUMBERS.get(count.group(1), None) or int(count.group(1)) if count else 1
    if do in ("add", None) and at[0].kind != "#" and (do == "add" or at[0].plural or count or re.search(r"\b(?:need|want|like|have|give|get)\b", part)):
        kind = at[0].kind
        have = sum(label_type(x.label) == kind for x in fp.rooms)
        total = bool(count) and at[0].plural and not count.group("more") and not re.search(r"\b(?:add|more|extra|another|build|create)\b", part)
        if not r["sizes"] or do == "add" or not have:
            if total:
                if n <= have:
                    raise WishError(f"The plan already has {have} {kind.lower()}{'s' if have != 1 else ''}.")
                n -= have
            elif do is None and have and kind not in MANY:
                raise WishError(f"The plan already has a {kind.lower()}. Say what should change, like: a bigger {kind.lower()}.")
            beside = at[1].find(fp)[:1] if len(at) > 1 and re.search(rf"{BESIDE} (?:the |my |our )?<\d+>$", part) else []
            to = _m2(r["sizes"][0], 0.0)[0] if r["sizes"] else None
            return [Wish("add", list(beside), kind, to_m2=to) for _ in range(min(n, 4))]
    if do is None and not r["sizes"]:
        return []
    if do == "remove" and not sure and any(m.kind == "#" for m in at):
        return []            # "delete room 5" corrects what was read, it does not rebuild
    if do in ("join", "swap"):
        return [Wish(do, list(dict.fromkeys(x for m in at for x in m.find(fp))))]
    if do in ("remove", "keep"):
        return [Wish(do, [rid]) for m in at for rid in m.find(fp)]

    out = []
    for m in at[:1] if re.search(r"\bthan\b|\bfrom\b", part) else at:
        for rid in m.find(fp):
            area = next(x.area_m2 for x in fp.rooms if x.id == rid)
            to, by = _m2(r["sizes"][0], area) if r["sizes"] else (None, None)
            act = do if do in ("bigger", "smaller") else "bigger"
            if to:
                act = "bigger" if to >= area else "smaller"
            out.append(Wish(act, [rid], None, to, by, much))
    return out


def _m2(m, area: float) -> tuple[float | None, float | None]:
    """(to this size, by this much)"""
    n, unit = float(m.group("n")), m.group("u")
    if unit in ("%", "percent"):
        return None, round(area * n / 100, 3)
    value = n * SQFT_M2 if "f" in unit else n
    return (None, value) if m.group("by") or m.group("rel") else (value, None)


# --- the language model ---------------------------------------------------------------------

PROMPT = (
    "You read what someone wants changed about their house plan. Reply with JSON only: "
    '{"wishes": [{"do": ..., "room": ..., "other": ..., "kind": ..., "m2": ...}]}. '
    '"do" is one of: bigger, smaller, add, join, remove, become, swap, keep. '
    '"room" and "other" must be names from the list of rooms. "kind" is the type of a room to add, or what a room becomes. '
    '"m2" is a size in square metres, only if they gave one. Leave out what is not known. Turn needs into wishes: '
    '"my mother moves in" = add a Bedroom. At most 4 wishes. If it is not about rooms, reply {"wishes": []}.')


def _ask_model(text: str, fp: NormalizedFloorplan) -> Reading | None:
    listed = ", ".join(f"{r.label or r.id} ({r.area_m2:.0f} m2)" for r in fp.rooms)
    data = llm.complete_json(PROMPT, f"Rooms: {listed}\nWish: {text}")
    out = []
    for w in (data.get("wishes") if isinstance(data, dict) and isinstance(data.get("wishes"), list) else [])[:4]:
        try:
            do, kind = str(w["do"]).lower(), canonical_label(w["kind"]) if w.get("kind") else None
            if do not in DO or (do in ("add", "become") and not kind):
                continue
            ids = []
            for ref in (w.get("room"), w.get("other")):
                if ref:
                    _, marks = _mentions(_tidy(str(ref).replace("_", " ")))
                    if marks:
                        ids += marks[0].find(fp)[:1]
            if (do != "add" and not ids) or (do in ("join", "swap") and len(ids) < 2):
                continue
            m2 = float(w["m2"]) if w.get("m2") else None
            out.append(Wish(do, ids, kind if do in ("add", "become") else None, to_m2=m2 if m2 and 0.5 < m2 < 500 else None))
        except (WishError, KeyError, TypeError, ValueError, AttributeError):
            continue
    return Reading(out, by="llm") if out else None


def read(text: str, fp: NormalizedFloorplan, sure: bool = False) -> Reading | None:
    """What is wanted, or None when the sentence is not (clearly) about that."""
    found = _read(text, fp, sure)
    if found is None and sure and llm.enabled():
        found = _ask_model(text, fp)
    return found
