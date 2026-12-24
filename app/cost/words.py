"""The cost estimate in plain words, for the chat and for voice.

    "estimate"      "estimate the cost in Kochi with a premium finish"
    "transport is 20000"     "3 trips at 4500"     "no transport"
    "labour is 480 per sq ft"     "labour is 6 lakh"     "mason wage is 1300 a day"
    "cement is 400 a bag"    "steel is 68000 a tonne"    "sand is 65 per cft"
    "basic finish"   "the walls are laterite"   "the site is in Wayanad"
    "the builder's rate is 2300 per sq ft"      "use the published prices"
    "update the rates"
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.cost import places
from app.cost.estimate import FINISHES, FLOORING, MATERIALS, SQFT, VARY, WAGES, WALLS, Settings, estimate, load, update
from app.cost.scrape import CFT, DISTRICTS

ASK = re.compile(
    r"^(?:re-?)?(?:estimate|calculate|work out|show|give me|what(?:'s| is)|get)?(?: me)?(?: an?| the| my)?(?: rough| new| total)*"
    r" ?(?:estimate|estimation|(?:building|construction|house|project|total|overall)(?: \w+)? (?:cost|price|budget)|cost estimate|costing|budget|cost)\b"
    r"|\bcost of (?:the |this |my |a )?(?:total |whole |entire )*(?:house|building|construction|project|plan|home)"
    r"|\bhow much (?:would|will|does|do|is|to)\b.*\b(?:cost|build|construct)"
    r"|\bwhat (?:would|will|does) (?:it|this|that|the (?:house|building|plan))(?: \w+)? cost\b|\bcost to build\b")
NOT_HOUSE = re.compile(r"\b(?:sofa|table|chairs?|bed|lamp|rug|mirror|wardrobe|cabinet|stool|desk|picture)\b")
RESET = re.compile(r"\b(?:reset|start over|clear)\b.*\b(?:estimate|cost|prices|rates)\b|\b(?:use|back to)(?: the)? published (?:prices|rates|figures)\b")
UPDATE = re.compile(r"\b(?:update|refresh|check|scrape|get|fetch)\b(?: the)?(?: latest| new| current)?(?: \w+)? (?:rates|prices)\b")
KERALA_ONLY = f"I only have rates for Kerala. Tell me a district, like: the site is in Ernakulam. Districts: {', '.join(DISTRICTS.values())}."

_AMOUNT = (r"(?:₹|rs\.?|inr|rupees)?\s*(?P<n>\d[\d,]*(?:\.\d+)?)\s*(?P<k>k|thousand|lakhs?|lacs?|crores?|cr)?\b"
           r"(?!\s*(?:(?:cm|mm|m|met(?:er|re)s?|inch(?:es)?|feet|foot|ft|x|by|percent|px|pixels?|degrees|floors?|rooms?)\b|[x×%]))"
           r"(?:\s*(?:rupees|rs))?(?:\s*(?:/|per|an?|each|for an?|for each|for)\s*(?P<unit>(?:100 |1,?000 )?[a-z]+\.?(?: ?(?:ft|feet|foot|f|m|met(?:er|re)s?|yards?)\b)?[²³23]?))?")
_IS = r"(?:\s+(?:cost|costs|charges?|price|prices|rate|rates|wages?|expenses?|only))*\s*(?:is|are|was|=|:|of|at|to|for|will be|costs?)?\s*(?:about |around |only )?"
_TIMES = {"k": 1e3, "t": 1e3, "l": 1e5, "c": 1e7}
ITEMS = {  # what is said: the item
    r"cement": "cement", r"(?:tmt |reinforcement )?(?:steel|tmt)(?: bars?| rods?)?": "steel", r"(?:m[- ]?|river )?sand": "sand",
    r"(?:20 ?mm )?(?:metal|aggregates?|jelly|gravel|chips)": "aggregate",
    r"(?:solid |cement |concrete )*blocks?": "block", r"laterite(?: stones?| blocks?)?|vettukallu": "laterite",
    r"(?:red |clay |wire[- ]cut )*bricks?": "brick", r"aac(?: blocks?)?": "aac",
    r"(?:wall|bathroom) tiles?": "wall_tile", r"vitrified(?: tiles?)?": "vitrified", r"ceramic(?: tiles?)?": "ceramic",
    r"granite(?: flooring)?": "granite", r"(?:floor(?:ing)? )?tiles?|flooring": "tiles", r"(?:emulsion )?paint": "paint",
    r"masons?|mesthiri|mestri": "mason", r"carpenters?": "carpenter", r"plumbers?": "plumber",
    r"electricians?|wireman|wiremen": "electrician", r"helpers?|labourers?|laborers?|unskilled(?: workers?)?": "helper",
}
FILLER = r"^(?:(?:and|the|my|our|set|make|put|add|include|with|if|say|a|extra)\s+)*"


@dataclass
class Done:
    reply: str
    result: dict | None = None


def money(rupees: float) -> str:
    """₹32.6 lakh, ₹1.24 crore, ₹18,500."""
    if rupees >= 1e7:
        return f"₹{rupees / 1e7:.2f} crore"
    if rupees >= 1e5:
        return f"₹{rupees / 1e5:.1f} lakh"
    digits = f"{rupees:,.0f}" if rupees >= 100 or abs(rupees - round(rupees)) < 0.005 else f"{rupees:.2f}"
    return f"₹{digits}"


def _value(m: re.Match) -> float:
    return float(m["n"].replace(",", "")) * (_TIMES[m["k"][0]] if m["k"] else 1)


def _per(m: re.Match) -> str:
    """The unit, as one of: sqft m2 cft unit m3 tonne kg quintal bag thousand litre day trip ''."""
    unit = (m["unit"] or "").replace(".", "").replace(",", "").strip()
    for name, pattern in {"sqft": r"sq\w* ?f|sft|sqft|square f", "m2": r"sq\w* ?m|m2|m²|square m", "unit": r"100 c|unit",
                          "cft": r"cft|cu\w* ?f|cubic f", "m3": r"m3|m³|cu\w* ?m|cubic m|cum", "thousand": r"1000|thousand",
                          "tonne": r"ton|mt\b|metric", "kg": r"kg|kilo", "quintal": r"quintal", "bag": r"bag|sack",
                          "litre": r"lit|l$", "day": r"day", "trip": r"trip|load"}.items():
        if re.match(pattern, unit):
            return name
    return ""


def _unit_price(item: str, value: float, per: str) -> float:
    """In the unit the rates use: bag, kg, m3, piece, m2, litre or day."""
    if item == "cement":
        return value / 20 if per == "tonne" else value
    if item == "steel":
        return value / {"tonne": 1000, "quintal": 100}.get(per, 1000 if not per and value > 1000 else 1)
    if item in ("sand", "aggregate"):
        dense = 1.6 if item == "sand" else 1.5
        per = per or ("cft" if value < 300 else "m3" if value <= 3500 else "unit")
        return {"cft": value / CFT, "unit": value / (100 * CFT), "tonne": value * dense}.get(per, value)
    if item in WALLS:
        return value / 1000 if per == "thousand" or (not per and value > 1000) else value
    if item in ("vitrified", "ceramic", "granite", "wall_tile"):
        return value if per == "m2" else value / SQFT
    return value


def _settings(text: str, s: Settings, anchored: bool) -> tuple[Settings, list[str]]:
    """The settings said in the text, and what was understood, in words."""
    s = s.model_copy(deep=True)
    said: list[str] = []
    start = FILLER if anchored else r"\b"

    def find(pattern: str) -> re.Match | None:
        return re.search(start + pattern, text)

    m = find(rf"(?:(?:transport(?:ation)?|delivery|freight|lorry){_IS})?(?P<trips>\d+)\s*(?:trips?|loads?)\s*(?:at|of|for|x|@|,)?\s*{_AMOUNT}")
    back = m or find(rf"(?:transport(?:ation)?|delivery|freight|lorry){_IS}{_AMOUNT}(?:\s*(?:for|x|,)\s*(?P<trips>\d+)\s*(?:trips?|loads?))?")
    if find(r"(?:no|without|remove|exclude) (?:the )?(?:transport|delivery)"):
        s.transport = 0.0
        said.append("No extra transport")
    elif back:
        s.transport = _value(back) * int(back["trips"] or 1)
        said.append(f"Transport {money(s.transport)}")

    m = find(rf"(?:(?:builder|contractor)(?:'?s)?|all[- ]in|construction|building|square f\w+|sq ?ft)? ?(?:rate|quote){_IS}{_AMOUNT}")
    if m and _per(m) in ("sqft", "") and 300 <= _value(m) <= 50000:
        s.rate = _value(m)
        said.append(f"All-in rate {money(s.rate)} per sq ft")
    m = find(rf"(?:total )?labou?r{_IS}{_AMOUNT}")
    if m:
        value = _value(m)
        if _per(m) == "sqft" or (not _per(m) and value < 5000):
            s.labour_rate, s.labour_total = value, None
            said.append(f"Labour {money(value)} per sq ft")
        elif _per(m) == "day":
            s.prices["helper"] = value
            said.append(f"Helper {money(value)} a day")
        else:
            s.labour_rate, s.labour_total = None, value
            said.append(f"Labour {money(value)} in all")

    for finish, words in {"basic": "basic|economy|budget", "standard": "standard|normal", "premium": "premium|luxury"}.items():
        if find(rf"(?:{words}) (?:finish(?:es)?|speci\w+)\b") or find(rf"finish(?:es)?(?: is| are| =|:)? (?:{words})\b") \
                or (not anchored and re.search(rf"\b(?:{words})\b(?! (?:rate|price)s?)", text)):
            s.finish = finish
            said.append(f"{finish.capitalize()} finish")
            break
    kinds = r"(?P<wall>laterite|(?:solid |concrete |cement )*blocks?|(?:red |clay )?bricks?|aac)"
    m = find(rf"walls? (?:are |is |will be |= ?)?(?:made |built |all )?(?:of |in |with |from )?{kinds}\b") or find(rf"{kinds} (?:stone )?walls?\b")
    if m:
        s.wall = next(k for k in ("laterite", "aac", "brick", "block") if k in m["wall"])
        said.append(f"Walls: {WALLS[s.wall][0]}")

    # Wall words can match inside longer ones ("aac blocks"), so what is used is blanked out.
    left = text
    for pattern, item in sorted(ITEMS.items(), key=lambda kv: kv[1] not in ("aac", "laterite", "wall_tile", "vitrified", "ceramic", "granite")):
        m = re.search(start + rf"(?:{pattern}){_IS}{_AMOUNT}", left)
        if not m:
            continue
        left = left[:m.start()] + " " * (m.end() - m.start()) + left[m.end():]
        item = FLOORING[s.finish][0] if item == "tiles" else item
        s.prices[item] = round(_unit_price(item, _value(m), _per(m)), 4)
        if item in WALLS:
            s.wall = item
        for grade, (key, _) in FLOORING.items():     # a price for a floor means that floor
            if key == item and item != FLOORING[s.finish][0]:
                s.finish = grade
        said.append(_said_price(item, s.prices[item]))
    return s, said


def _said_price(item: str, price: float) -> str:
    if item in WAGES:
        return f"{WAGES[item]} {money(price)} a day"
    if item in WALLS:
        return f"{WALLS[item][0]} {money(price)} each"
    for key, name in FLOORING.values():
        if key == item:
            return f"{name} {money(price * SQFT)} per sq ft"
    if item == "wall_tile":
        return f"Bathroom wall tiles {money(price * SQFT)} per sq ft"
    name, unit = MATERIALS[item]
    return f"{name} {money(price)} per {'bag' if unit == 'bags' else 'litre' if unit == 'litres' else unit}"


_PLACE = re.compile(r"\b(?:site|plot|land|house|building|location|place|project|district|we|i)\b.*\b(?:is|are|am|'s|in|at|near)\b|^(?:build(?:ing)? (?:it )?|in )")
_ELSEWHERE = re.compile(r"\b(?:in|at|near|for) (?!(?:the|this|my|a|an|all|total|detail|rupees|inr|kerala|lakhs?|short|words)\b)(?P<where>[a-z][a-z ]{2,30}?)(?:$|,| with | and )")


def read(text: str, job: dict, levels: list[tuple]) -> Done | None:
    """Answer a sentence about the cost; None when it is about something else.

    `job` is the plan's or the building's own record; the settings are kept in it.
    """
    t = re.sub(r"\s+", " ", text.lower()).strip().rstrip(".!?")
    t = re.sub(r"^(?:[/\\]|please |can you |could you |tell me )+", "", t).strip()
    now: Settings = job.get("cost") or Settings()
    if UPDATE.search(t):
        return _updated()
    if RESET.search(t):
        job["cost"] = Settings(finish=now.finish, district=now.district, near=now.near, wall=now.wall)
        return answer(job, levels, ["Published prices again"])
    asking = bool(ASK.search(t)) and not NOT_HOUSE.search(t)
    settings, said = _settings(t, now, anchored=not asking)
    if asking or _PLACE.search(t):
        place = places.by_name(t)
        if place:
            settings.district, settings.near = place[0], place[1]
            said.append(f"Site: {_place_name(*place)}")
        elif asking and re.search(r"\bkerala\b", t):
            settings.district = settings.near = None
        elif asking:
            other = _ELSEWHERE.search(t)
            if other and not said:
                return Done(KERALA_ONLY)
    if not asking and not said:
        return None
    job["cost"] = settings
    return answer(job, levels, said)


def _place_name(district: str, town: str | None) -> str:
    name = DISTRICTS[district]
    return name if not town or town == name else f"{town}, {name}"


def here(lat: float, lon: float, job: dict, levels: list[tuple]) -> Done:
    """The district from GPS."""
    district, town = places.by_position(lat, lon)
    if district is None:
        return Done(f"You seem to be {'near ' + town + ', ' if town else ''}outside Kerala. {KERALA_ONLY}")
    settings: Settings = job.get("cost") or Settings()
    job["cost"] = settings.model_copy(update={"district": district, "near": town})
    return answer(job, levels, [f"You are near {_place_name(district, town)}"])


def answer(job: dict, levels: list[tuple], said: list[str] | None = None) -> Done:
    r = estimate(levels, job.get("cost"))
    s = r["settings"]
    parts = [f"{'; '.join(said)}." if said else ""]
    about = "" if r["low"] == r["high"] else f", likely between {money(r['low'])} and {money(r['high'])}"
    floors = f" on {r['floors']} floors" if r["floors"] > 1 else ""
    parts.append(f"About {money(r['total'])} to build{about}. That is {r['area_sqft']:,} sq ft{floors} with a {s['finish']} finish, "
                 f"{'at your own rate' if s['rate'] else 'at rates for ' + r['place'] if s['district'] else 'at average rates for Kerala'}.")
    parts.append("Transport is included as you gave it." if r["transport"]["cost"] else
                 "No extra transport is included." if r["transport"]["given"] else
                 "Extra transport is not included.")
    parts += [VARY, *r["warnings"]]
    return Done(" ".join(p for p in parts if p), r)


def _updated() -> Done:
    was = load()["read_on"]
    r = update()
    if not r["reached"]:
        return Done(f"I could not reach the pages with the rates, so I keep those read on {was}.")
    text = f"Rates read again today: {len(r['changed'])} changed." if r["changed"] else "Rates read again today: nothing has changed."
    return Done(text + (f" {len(r['missed'])} could not be read and keep their old value." if r["missed"] else "") + " Say estimate to use them.")


assert set(FINISHES) == set(FLOORING)
