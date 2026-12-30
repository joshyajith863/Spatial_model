"""Furnishing in plain words, for the chat and for voice in VR.

    "put a sofa in the living room"         "add 4 chairs to the dining room"
    "use the leaf wallpaper on the living room walls"
    "move the sofa left 50 cm"              "turn it 90 degrees"
    "move the table to the kitchen"         "replace the sofa with the rivet sofa"
    "remove the rug"                        "remove the wallpaper from the hall"
    "the sofa is 210 cm wide"               "show me round tables"

Left, right, up and down are as on the plan. "It" is the piece picked in the
3D view, else the last one named. The design on the server is changed and the
view is told to redraw it ({"type": "furnish"}).
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field

from app.design import catalogue, fitted, layout, products
from app.design.layout import Design, Item, Surface
from app.design.products import DEFAULT_SIZE, Product, ProductError
from app.edits import EditError, resolve_room

UNDO_LIMIT = 60
IT = r"(?:it|this|that|this one|that one|the selected (?:one|piece|item)|the picked (?:one|piece|item))"
_N = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "eight": 8, "a pair of": 2}
_AMOUNT = r"(?P<n>-?\d+(?:[.,]\d+)?)\s*(?P<u>mm|cm|centimet(?:er|re)s?|m|met(?:er|re)s?|inch(?:es)?|in|feet|foot|ft)\b"
_SCALE = {"mm": .001, "c": .01, "m": 1.0, "i": .0254, "f": .3048}


@dataclass
class Done:
    reply: str
    actions: list[dict] = field(default_factory=list)
    result: dict | None = None
    picked: str | None = None


# --- the stored design, with undo ----------------------------------------------------

def current(bp: dict) -> Design:
    """What is placed on this floor: the wardrobes of the plan, then what was added."""
    own, fp = bp.get("design") or Design(), bp.get("floorplan")
    if fp is None or not fp.cabinets:
        return own
    return own.model_copy(update={"items": [*fitted.items(fp, {i.id for i in own.items}), *own.items]})


def _remember(bp: dict, product: Product | None = None) -> None:
    log = bp.setdefault("design_history", [])
    fp = bp.get("floorplan")
    log.append((len(bp.get("history") or []), (bp.get("design") or Design()).model_copy(deep=True), product,
                [c.model_copy(deep=True) for c in fp.cabinets] if fp else []))
    del log[:-UNDO_LIMIT]


def store(bp: dict, design: Design) -> bool:
    """Keep the old design for undo. The length of the plan's own history says
    which of the two was changed last. True: a wardrobe of the plan changed."""
    if design == current(bp):
        return False
    _remember(bp)
    bp["design"] = design.model_copy(update={"items": [i for i in design.items if not fitted.is_fitted(i)]})
    fp = bp.get("floorplan")
    return fp is not None and fitted.put_back(fp, [i for i in design.items if fitted.is_fitted(i)])


def undo(bp: dict) -> bool:
    """Undo the last furnishing change, if that was the last change of all."""
    log = bp.get("design_history") or []
    if not log or log[-1][0] < len(bp.get("history") or []):
        return False
    _, bp["design"], product, cabinets = log.pop()
    if bp.get("floorplan") is not None:
        bp["floorplan"].cabinets = cabinets
    if product is not None:
        products.save(product)
    return True


# --- finding what was meant -------------------------------------------------------------

def _words(text: str) -> set[str]:
    return catalogue._words(text)


def _metres(n: str, unit: str) -> float:
    unit = unit.lower()
    return float(n.replace(",", ".")) * _SCALE["mm" if unit == "mm" else unit[0]]


def _used(design: Design) -> dict[str, Product]:
    out = {}
    for ref in [*design.items, *design.surfaces]:
        try:
            out.setdefault(ref.product, products.get(ref.product))
        except KeyError:
            continue
    return out


def _fits(product: Product, want: set[str]) -> int:
    have = _words(f"{product.name} {product.shape}")
    if product.kind == "furniture":
        have |= _words(catalogue.GROUP_WORDS.get(product.shape, ""))
    return len(want & have) if want <= have else 0


def find_product(text: str, kind: str = "furniture") -> Product | None:
    """From the person's own products, then the catalogue, then the starters."""
    want = _words(text)
    if not want:
        return None
    mine = [p for p in products.listing() if p.kind == kind]
    named = [p for p in mine if not p.builtin and _words(p.name) >= want]
    if named:
        return named[0]
    if kind == "furniture":
        plain = len(want) == 1 and [p for p in mine if p.builtin and _fits(p, want)]
        if plain:                       # "a sofa": the best rated one
            top = catalogue.search(group=catalogue.group_of(text), limit=1)
            try:
                return catalogue.add(top[0]["id"]) if top and catalogue.group_of(text) else plain[0]
            except ProductError:        # no internet: the plain starter piece
                return plain[0]
        group = catalogue.group_of(text)
        hits = catalogue.search(text, limit=1) or (catalogue.search(group=group, limit=1) if group else [])
        if hits:
            return catalogue.add(hits[0]["id"])
    return next((p for p in mine if _fits(p, want)), None)


def _items(design: Design, text: str, picked: str | None, used: dict[str, Product]) -> list[Item]:
    text = re.sub(r"^(?:the|my|that|this)\s+(?=\w)", "", text.strip()) if not re.fullmatch(IT, text.strip()) else text
    if re.fullmatch(IT, text.strip()):
        hit = [i for i in design.items if i.id == picked] or [i for i in design.items if not fitted.is_fitted(i)][-1:]
        if not hit:
            raise EditError("There is no furniture yet. Say, for example: put a sofa in the living room.")
        return hit
    every = re.match(r"^(?:all|every)(?: of)?(?: the)?\s+(.*)$", text)
    text = every.group(1) if every else text
    if every and re.fullmatch(r"furniture|things?|items?|pieces?|", text):
        return [i for i in design.items if not fitted.is_fitted(i)]
    want = _words(text)
    hits = [i for i in design.items if i.product in used and _fits(used[i.product], want)]
    if every:
        return hits
    chosen = [i for i in hits if i.id == picked] or hits[-1:]
    return chosen


def _room(ctx, text: str | None, fallback: bool = True) -> str | None:
    fp = ctx.fp
    if text and not re.fullmatch(r"here|this room|the room", text.strip()):
        try:
            return resolve_room(fp, text)
        except EditError:
            # "The bedroom" in a house with several: the emptiest, then the largest.
            named = re.sub(r"^(?:the|a|an|my)\s+|s$", "", text.strip().lower())
            alike = [r for r in fp.rooms if r.label and named and named in r.label.lower()]
            if len(alike) < 2:
                raise
            if ctx.here in {r.id for r in alike}:
                return ctx.here
            held = ctx.placed or []
            shapes = layout.room_shapes(fp)
            count = {r.id: sum(shapes[r.id].contains(layout.Point(i.x, i.y)) for i in held) if r.id in shapes else 99 for r in alike}
            return min(alike, key=lambda r: (count[r.id], -r.area_m2)).id
    if ctx.here:
        return ctx.here
    if fallback and fp.rooms:
        living = next((r for r in fp.rooms if r.label and "living" in r.label.lower()), None)
        return (living or max(fp.rooms, key=lambda r: r.area_m2)).id
    return None


def _say(ctx, room_id: str) -> str:
    from app.voice.assistant import _spoken

    label = next((r.label for r in ctx.fp.rooms if r.id == room_id), None)
    twins = label and sum(r.label == label for r in ctx.fp.rooms) > 1
    return _spoken(ctx.fp, room_id) + (f" ({room_id.replace('_', ' ')})" if twins else "")


def _warn(ctx, design: Design, ids: list[str]) -> str:
    notes = layout.check(ctx.fp, design, _used(design))
    said = [f"it {n}" for i in ids for n in notes.get(i, [])]
    return f" Careful: {' and '.join(dict.fromkeys(said))}." if said else ""


def _redraw(picked: str | None = None, look: bool = False) -> list[dict]:
    """`look`: bring the camera to the piece, because it is new there."""
    return [{"type": "furnish", "picked": picked, "look": look}]


# --- the commands -----------------------------------------------------------------------

def add_items(ctx, bp: dict, product: Product, room_id: str, n: int = 1) -> Done:
    design = current(bp).model_copy(deep=True)
    ids = []
    for _ in range(n):
        spot = layout.suggest_place(ctx.fp, design, _used(design), product, room_id)
        spot.id = "i" + uuid.uuid4().hex[:12]
        design.items.append(spot)
        ids.append(spot.id)
    store(bp, design)
    what = product.name if n == 1 else f"{n} × {product.name}"
    return Done(f"{what} in {_say(ctx, room_id)}.{_warn(ctx, design, ids)}", _redraw(ids[-1], look=True),
                {"product": product.model_dump()}, ids[-1])


def cover(ctx, bp: dict, product: Product, target: str, room_id: str | None) -> Done:
    design = current(bp).model_copy(deep=True)
    if target == "roof":
        room_id = None
    design.surfaces = [s for s in design.surfaces
                       if s.target != target or (room_id is not None and s.room != room_id)]
    design.surfaces.append(Surface(target=target, room=room_id, product=product.id))
    store(bp, design)
    where = "the roof" if target == "roof" else (
        f"{'the walls' if target == 'wall' else 'the floor'} of {_say(ctx, room_id)}" if room_id
        else "every wall" if target == "wall" else "every floor")
    actions = _redraw()
    if target == "roof":
        actions.append({"type": "roof", "on": True})
    return Done(f"{product.name} on {where}.", actions, {"product": product.model_dump()})


_ROOF_ETC = r"(?P<target>floors?|walls?|roof)"
PLACE = re.compile(r"^(?:put|place|add|set|drop|insert|bring in|get me|give me|i(?:'d| would) like|i want|i need)\s+(?:up\s+)?"
                   r"(?:(?P<n>\d{1,2}|a pair of|an?|one|two|three|four|five|six|eight|another|the|some|my)\s+)?(?P<what>.+?)"
                   r"(?:\s+(?:in|into|to|inside|at|for|on|against)\s+(?P<room>(?:the\s+)?.+?))?$")
SURFACE = re.compile(r"^(?:use|put|lay|apply|set|try|add|install|hang)\s+(?:the |my |a |some )?(?P<what>.+?)\s+(?:on|in|for|over|to|onto)\s+"
                     r"(?P<where>.*\b(?:floors?|walls?|roof)\b.*)$")
COVER = re.compile(r"^(?:cover|tile|pave|paper|wallpaper|clad|do)\s+(?P<where>.*\b(?:floors?|walls?|roof)\b.*?)\s+(?:with|in|using)\s+"
                   r"(?:the |my |a |some )?(?P<what>.+)$")
STRIP = re.compile(r"^(?:remove|take off|take away|delete|clear|strip)\s+(?P<what>.+?)\s+(?:from|off|on|in|of)\s+(?P<where>.+)$")
MOVE = re.compile(r"^(?:move|shift|push|slide|nudge|pull)\s+(?P<what>.+?)\s+(?:to the |to |towards the )?(?P<dir>left|right|up|down)"
                  rf"(?:\s+(?:by\s+)?{_AMOUNT})?$")
MOVE2 = re.compile(rf"^(?:move|shift|push|slide|nudge|pull)\s+(?P<what>.+?)\s+(?:by\s+)?{_AMOUNT}\s+(?:to the |to )?"
                   r"(?P<dir>left|right|up|down)$")
MOVE_ROOM = re.compile(r"^(?:move|put|take|bring|send)\s+(?P<what>.+?)\s+(?:to|into|in)\s+(?P<room>.+)$")
WALL = re.compile(r"^(?:move|push|put|set|place)\s+(?P<what>.+?)\s+(?:against|along|to|on) (?:a |the )?(?:nearest )?wall$")
TURN = re.compile(r"^(?:turn|rotate|spin|swing)\s+(?P<what>.+?)(?:\s+(?:by\s+)?(?P<deg>\d{1,3})(?:\s*(?:°|deg|degrees?))?)?"
                  r"(?:\s+(?:to the )?(?P<dir>left|right|around|clockwise|anti-?clockwise|counter-?clockwise))?$")
REMOVE = re.compile(r"^(?:remove|delete|take away|take out|get rid of|clear|lose)\s+(?P<what>.+)$")
REPLACE = re.compile(r"^(?:replace|swap|change|exchange)\s+(?P<what>.+?)\s+(?:with|for|to)\s+(?:the |an? |another )?(?P<new>.+)$")
COPY = re.compile(r"^(?:copy|duplicate|clone)\s+(?P<what>.+)$")
SIZE = re.compile(r"^(?:make\s+)?(?P<what>.+?)\s+(?:(?:is|are|should be|to)\s+)?" + _AMOUNT
                  + r"\s+(?P<side>wide|long|deep|high|tall)$")
TILE = re.compile(r"^(?:make\s+)?(?P<what>.+?)\s+(?:(?:is|are|should be|to)\s+)?(?P<a>\d+(?:[.,]\d+)?)\s*(?:x|×|by)\s*"
                  r"(?P<n>\d+(?:[.,]\d+)?)\s*(?P<u>mm|cm|m|inch(?:es)?|in)$")
FIND = re.compile(r"^(?:show|find|search(?: for)?|browse|look for|list|see|get)\s+(?:me\s+)?(?:some |the |all )?"
                  r"(?:(?:top|best|highest)[ -]?rated |best |top )?(?P<what>.+?)$")
LIST = re.compile(r"^(?:what(?:'s| is)?(?: the)? (?:furniture|in the design|furnished)(?: (?:is|do) (?:there|i have|we have))?|"
                  r"list (?:the |my |all )?furniture|which furniture.*|what have i (?:placed|added))$")
FURNITURE = re.compile(r"^(?:furniture|the catalogue|catalog(?:ue)?|the shop|shop|products?)$")


def _where(ctx, where: str) -> tuple[str, str | None]:
    target = re.search(r"\b(floor|wall|roof)s?\b", where).group(1)
    rest = re.sub(r"\b(?:the|all|every|whole|of|in|on|entire|house|building|everywhere)\b|\b(?:floor|wall|roof)s?\b", " ", where)
    rest = re.sub(r"\s+", " ", rest).strip(" '")
    if target == "roof":
        return target, None
    if rest:
        return target, _room(ctx, re.sub(r"'s$", "", rest))
    if re.search(r"\b(?:all|every|whole|entire|everywhere|house)\b", where):
        return target, None
    return target, ctx.here


def read(text: str, ctx, bp: dict, picked: str | None = None) -> Done | None:
    """Do what the sentence asks, or None when it is not about furnishing."""
    try:
        return _read(re.sub(r"\s+", " ", text.lower()).strip(" .!?"), ctx, bp, picked)
    except ProductError as exc:
        return Done(str(exc))


def _read(t: str, ctx, bp: dict, picked: str | None) -> Done | None:  # noqa: C901 - one branch a command
    design = current(bp).model_copy(deep=True)
    used = _used(design)
    ctx.placed = design.items

    if LIST.match(t):
        names = [used[i.product].name for i in design.items if i.product in used]
        names += [f"{used[s.product].name} ({s.target})" for s in design.surfaces if s.product in used]
        return Done(f"{len(names)} in this floor: " + "; ".join(names) + "." if names else
                    "Nothing is furnished yet.", result={"items": names})

    if re.fullmatch(r"(?:remove|delete|clear|take away)(?: all| all the| the| everything| every)*"
                    r"(?: furniture| design| interior| everything)?", t) and re.search(r"furniture|design|interior|everything", t):
        built_in = [i for i in design.items if fitted.is_fitted(i)]
        store(bp, Design(items=built_in))
        return Done("Cleared the furniture and materials on this floor."
                    + (" The built-in wardrobes of the plan stay; say: remove all wardrobes." if built_in else ""), _redraw())

    if m := SURFACE.match(t) or COVER.match(t):
        product = find_product(m["what"], "surface")
        if product:
            target, room = _where(ctx, m["where"])
            return cover(ctx, bp, product, target, room)
        if re.search(r"\b(?:tiles?|wallpaper|flooring|laminate|parquet|material|carpet|shingles?|paint)\b", m["what"]):
            return Done(f"You have no material called \"{m['what']}\" yet. Attach a photo of it, or paste a link to it.",
                        [{"type": "catalogue", "group": "mine"}])

    if m := STRIP.match(t):
        if re.search(r"\b(?:floors?|walls?|roof)\b", m["where"]):
            target, room = _where(ctx, m["where"])
        else:
            target = "floor" if re.search(r"floor|til(?:e|ing)|laminate|parquet", m["what"]) else \
                "wall" if re.search(r"wall", m["what"]) else None
            room = None
            if target:
                room = _room(ctx, m["where"])
        if target:
            gone = [s for s in design.surfaces if s.target == target and room in (None, s.room)]
            if gone:
                design.surfaces = [s for s in design.surfaces if s not in gone]
                store(bp, design)
                return Done("Removed.", _redraw())
            return Done("Nothing to remove there.")

    if m := MOVE.match(t) or MOVE2.match(t):
        hits = _items(design, m["what"], picked, used)
        if hits:
            step = _metres(m["n"], m["u"]) if m["n"] else 0.5
            dx, dy = {"left": (-1, 0), "right": (1, 0), "up": (0, 1), "down": (0, -1)}[m["dir"]]
            for i in hits:
                was = (i.x, i.y)
                i.x, i.y = round(i.x + dx * step, 3), round(i.y + dy * step, 3)
                if used[i.product].shape == "picture":            # it goes along the wall, or on to the next one
                    spot = layout.hang(ctx.fp, used[i.product], i)
                    i.x, i.y, i.rotation_deg = spot.x, spot.y, spot.rotation_deg
                    if len(hits) == 1 and layout.math.dist(was, (i.x, i.y)) < 0.02:
                        return Done(f"There is no free wall further {m['dir']} for it. Drag it, or say: move it to another room.", picked=i.id)
            store(bp, design)
            return Done(f"Moved {step:g} m {m['dir']}.{_warn(ctx, design, [i.id for i in hits])}", _redraw(hits[-1].id),
                        picked=hits[-1].id)

    if m := WALL.match(t):
        hits = _items(design, m["what"], picked, used)
        if hits:
            item = hits[-1]
            room = next((rid for rid, s in layout.room_shapes(ctx.fp).items() if s.contains(layout.Point(item.x, item.y))), None)
            if room:
                design.items.remove(item)
                spot = layout.against_wall(layout.without(ctx.fp, item.id), design, used, used[item.product], room, item)
                design.items.append(spot)
                store(bp, design)
                return Done(f"Against the wall.{_warn(ctx, design, [spot.id])}", _redraw(spot.id), picked=spot.id)

    if m := TURN.match(t):
        hits = _items(design, m["what"], picked, used)
        if hits:
            hits = [i for i in hits if used[i.product].shape != "picture"]
            if not hits:
                return Done("A picture hangs flat on its wall. To put it on another one, drag it or say: move it left 1 m.")
            way = m["dir"] or ""
            deg = float(m["deg"] or (180 if way == "around" else 90)) * (-1 if way in ("right", "clockwise") else 1)
            for i in hits:
                i.rotation_deg = (i.rotation_deg + deg) % 360
            store(bp, design)
            return Done(f"Turned {abs(deg):g}°.{_warn(ctx, design, [i.id for i in hits])}", _redraw(hits[-1].id), picked=hits[-1].id)

    if m := REPLACE.match(t):
        hits = _items(design, m["what"], picked, used)
        if hits:
            new = find_product(m["new"])
            if new is None:
                return Done(f"I found no furniture called \"{m['new']}\".")
            for i in hits:
                i.product = new.id
            store(bp, design)
            return Done(f"{new.name} instead.{_warn(ctx, design, [i.id for i in hits])}", _redraw(hits[-1].id), picked=hits[-1].id)

    if m := COPY.match(t):
        hits = _items(design, m["what"], picked, used)
        if hits:
            i = hits[-1]
            room = next((rid for rid, s in layout.room_shapes(ctx.fp).items() if s.contains(layout.Point(i.x, i.y))), None)
            return add_items(ctx, bp, used[i.product], room or _room(ctx, None))

    if m := TILE.match(t):
        p = next((p for p in [*used.values(), *products.listing()] if not p.builtin and p.kind == "surface"
                  and _words(m["what"]) <= _words(p.name)), None)
        if p:
            size = {"width_m": _metres(m["a"], m["u"]), "height_m": _metres(m["n"], m["u"])}
            return _resize(bp, p, size)
    if m := SIZE.match(t):
        hits = _items(design, m["what"], picked, used)
        p = used[hits[-1].product] if hits else next(
            (p for p in products.listing() if not p.builtin and _fits(p, _words(m["what"]))), None)
        if p:
            side = {"wide": "width_m", "long": "width_m", "deep": "depth_m"}.get(m["side"], "height_m")
            if p.shape == "bed" and m["side"] == "long":
                side = "depth_m"
            if hits and fitted.is_fitted(hits[-1]):
                return _resize_fitted(ctx, bp, design, hits[-1], p, {side: _metres(m["n"], m["u"])})
            return _resize(bp, p, {side: _metres(m["n"], m["u"])})

    if m := MOVE_ROOM.match(t):
        what = re.sub(r"^(?:the|my)\s+", "", m["what"])
        named = t.startswith("move") or re.match(r"^(?:the|it|this|that)\b", m["what"])
        hits = _items(design, m["what"], picked, used) if named else []
        if hits and what:
            room = _room(ctx, m["room"])
            item = hits[-1]
            design.items.remove(item)
            spot = layout.suggest_place(layout.without(ctx.fp, item.id), design, used, used[item.product], room)
            spot.id = item.id
            design.items.append(spot)
            store(bp, design)
            return Done(f"Moved to {_say(ctx, room)}.{_warn(ctx, design, [spot.id])}", _redraw(spot.id, look=True), picked=spot.id)

    if m := REMOVE.match(t):
        what = m["what"]
        room = None
        if inside := re.match(r"^(.+?)\s+(?:in|from)\s+(?:the\s+)?(.+)$", what):
            what, room = inside.group(1), _room(ctx, inside.group(2))
        many = room or re.search(r"\w{3}s$", what) and not re.match(r"(?:all|every|this)\b", what)
        hits = _items(design, "all " + re.sub(r"^(?:the|my)\s+", "", what) if many else what, picked, used)
        if room:
            shape = layout.room_shapes(ctx.fp)[room]
            hits = [i for i in hits if shape.contains(layout.Point(i.x, i.y))]
        if hits:
            names = list(dict.fromkeys(used[i.product].name for i in hits if i.product in used))
            design.items = [i for i in design.items if i not in hits]
            store(bp, design)
            return Done(f"Removed {', '.join(names[:3])}{' and more' if len(names) > 3 else ''}.", _redraw())
        gone = [s for s in design.surfaces if s.product in used and _words(what) and _words(what) <= (
            _words(used[s.product].name) | {s.target, "material"})]
        if gone:
            design.surfaces = [s for s in design.surfaces if s not in gone]
            store(bp, design)
            return Done("Removed.", _redraw())

    if m := PLACE.match(t):
        what = m["what"]
        if catalogue.group_of(what) or any(_words(p.name) >= _words(what) for p in products.listing() if not p.builtin):
            room = _room(ctx, re.sub(r"^the\s+", "", m["room"]) if m["room"] else None)
            product = find_product(what)
            if product:
                n = m["n"] or "a"
                return add_items(ctx, bp, product, room, max(1, min(12, int(n) if n.isdigit() else _N.get(n, 1))))
            hit = find_product(what, "surface")
            if hit:
                return Done(f"Where should {hit.name} go: floor, walls or roof?", result={"product": hit.model_dump()})
            return Done(f"I found no furniture called \"{what}\".", [{"type": "catalogue", "text": what}])

    if m := FIND.match(t):
        what = m["what"]
        group = catalogue.group_of(what)
        if FURNITURE.match(what) or group:
            extra = "" if not group else " ".join(sorted(_words(what) - _words(catalogue.GROUP_WORDS.get(group or "", "")) - {"rated", "best", "top"}))
            hits = catalogue.search(extra, group)
            if not hits:
                return Done(f"Nothing in the catalogue matches \"{what}\".")
            return Done(f"{len(hits)} to choose from, best first. Click one to place it.",
                        [{"type": "catalogue", "group": group, "text": extra}])
    return None


def _resize_fitted(ctx, bp: dict, design: Design, item: Item, product: Product, size: dict) -> Done:
    new = product.model_copy(update=size)
    if any(not 0.1 <= v <= 10 for v in size.values()):
        return Done("That size cannot be right.")
    item.product = products.fitted_id(new.width_m, new.depth_m, new.height_m)
    turn, out = layout.math.radians(item.rotation_deg), (new.depth_m - product.depth_m) / 2      # its back stays where it is
    item.x, item.y = round(item.x + layout.math.sin(turn) * out, 3), round(item.y - layout.math.cos(turn) * out, 3)
    store(bp, design)
    return Done(f"{new.name}: {new.width_m * 100:g} cm × {new.depth_m * 100:g} cm × {new.height_m * 100:g} cm."
                f"{_warn(ctx, design, [item.id])}", _redraw(item.id), picked=item.id)


def _resize(bp: dict, product: Product, size: dict) -> Done:
    if product.builtin:
        w, d, h = DEFAULT_SIZE[product.shape]
        return Done(f"The starter {product.name.lower()} has a fixed size ({w:g} × {d:g} × {h:g} m). Attach a photo or a "
                    "3D file of the real one to set its size.")
    if any(not 0.005 <= v <= 30 for v in size.values()):
        return Done("That size cannot be right.")
    _remember(bp, product)
    p = products.save(product.model_copy(update={**size, "size_source": "person"}))
    said = " × ".join(f"{v * 100:g} cm" for v in ((p.width_m, p.height_m) if p.kind == "surface"
                                                  else (p.width_m, p.depth_m, p.height_m)))
    return Done(f"{p.name}: {said}.", _redraw())
