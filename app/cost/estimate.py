"""An early cost estimate for building a plan in Kerala.

How it is worked out, per square foot of built-up area (every floor):

1. The all-in rate for the finish: the average of the builders' guides.
2. Labour: the average of what the guides give for labour in Kerala, split over
   the trades and moved up or down with the district's official daily wages.
3. Materials: quantities (walls and floors measured on the plan, the rest by
   published rules of thumb) times the district's official market prices.
4. What is left of the all-in rate covers wiring, plumbing, doors, windows,
   shuttering, fittings and the contractor. It is worked out with the state's
   average prices, so a district or a price of your own changes the total.
5. Extra transport, only when the person gives it.

It is a first idea of the budget. It is not a quotation.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from app.cost.scrape import DISTRICTS, scrape

SHIPPED = Path(__file__).with_name("rates.json")
UPDATED = Path("data/cost/rates.json")
SQFT = 0.09290304          # m2
STOREY_M = 2.7             # a single plan has no height of its own
SKIRTING_WASTE = 1.05      # tiles cut and broken
WALL_TILE_M = 2.1          # bathrooms are tiled this high

VARY = "Charges for labour and transportation may vary."
EXCLUDED = ("Land, permits, design fees, the compound wall, well, septic tank, connections, modular kitchen, "
            "wardrobes and loose furniture are not included.")

FINISHES = ("basic", "standard", "premium")
FLOORING = {"basic": ("ceramic", "Ceramic floor tiles"), "standard": ("vitrified", "Vitrified floor tiles"),
            "premium": ("granite", "Granite flooring")}
# wall material: (name, pieces in a cubic metre of wall with 10 mm joints)
WALLS = {"block": ("Solid concrete blocks 12×8×6 in", 96.3), "laterite": ("Laterite stones 16×8×8 in", 54.8),
         "brick": ("Wire cut bricks 9×4×3 in", 418.0), "aac": ("AAC blocks 24×8×8 in", 24.0)}
MATERIALS = {"cement": ("Cement", "bags"), "steel": ("Steel (TMT)", "kg"), "sand": ("M-sand", "m³"),
             "aggregate": ("20 mm metal", "m³"), "walls": ("Walls", "pieces"), "floor": ("Flooring", "m²"),
             "wall_tile": ("Bathroom wall tiles", "m²"), "paint": ("Paint", "litres")}
WAGES = {"mason": "Mason", "carpenter": "Carpenter", "plumber": "Plumber", "electrician": "Wireman", "helper": "Helper"}
# trade: (name, who does it besides helpers); half the wage bill is taken to be helpers
TRADES = {"foundation": ("Digging and foundation", ("mason",)), "concrete": ("Concrete, steel and shuttering", ("carpenter",)),
          "masonry": ("Walls", ("mason",)), "plaster": ("Plastering", ("mason",)), "flooring": ("Flooring", ("mason",)),
          "painting": ("Painting", ("mason",)), "services": ("Wiring and plumbing", ("electrician", "plumber"))}


class Settings(BaseModel):
    """What the person said about the job; kept with the plan."""
    finish: Literal["basic", "standard", "premium"] = "standard"
    district: Literal[tuple(DISTRICTS)] | None = None  # type: ignore[valid-type]
    near: str | None = None                       # the town GPS found
    wall: Literal["block", "laterite", "brick", "aac"] = "block"
    rate: float | None = Field(None, gt=0)        # all in, per sq ft, instead of the guides'
    labour_rate: float | None = Field(None, gt=0)   # per sq ft
    labour_total: float | None = Field(None, gt=0)  # for the job
    transport: float | None = Field(None, ge=0)     # for the job
    prices: dict[str, float] = {}                 # material or wage: rupees per unit


class CostError(ValueError):
    """The text is for people."""


# --- rates --------------------------------------------------------------------------------

_lock = threading.Lock()


def _read(path: Path) -> dict | None:
    try:
        rates = json.loads(path.read_text("utf-8"))
        return rates if rates["prices"] and rates["figures"] and rates["sources"] else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def load() -> dict:
    """The rates read last: from an update on this computer, or as shipped."""
    shipped, updated = _read(SHIPPED), _read(UPDATED)
    return updated if updated and updated["read_on"] >= shipped["read_on"] else shipped


def update(get=None) -> dict:
    """Read the pages again. {read_on, missed, changed}; keeps the old rates when offline."""
    with _lock:
        old = load()
        new, missed = scrape(old, get) if get else scrape(old)
        changed = [k for k, v in new["prices"].items() if v != old["prices"].get(k)]
        changed += [k for k, v in new["figures"].items() if v != old["figures"].get(k)]
        # Every figure missed: nothing was reached, so this is not a new reading.
        reached = len(missed) < len(new["prices"]) + sum(map(len, new["figures"].values())) and not (
            any("government" in m for m in missed) and len(missed) > 5)
        if reached:
            UPDATED.parent.mkdir(parents=True, exist_ok=True)
            part = UPDATED.with_suffix(".part")
            part.write_text(json.dumps(new, ensure_ascii=False), "utf-8")
            part.replace(UPDATED)
        return {"read_on": new["read_on"] if reached else old["read_on"], "reached": reached,
                "missed": missed, "changed": changed}


def _range(rates: dict, what: str) -> tuple[float, float, float]:
    """(low, middle, high) averaged over the sources."""
    figures = rates["figures"][what]
    low = sum(f["low"] for f in figures) / len(figures)
    high = sum(f["high"] for f in figures) / len(figures)
    return low, (low + high) / 2, high


def _labour_rate(rates: dict, finish: str) -> float:
    """Rupees per sq ft: guides that give a share of the whole, and one that gives rupees."""
    whole = _range(rates, f"rate.{finish}")[1]
    standard = _range(rates, "rate.standard")[1]
    values = [(f["low"] + f["high"]) / 2 * whole for f in rates["figures"]["labour.share"]]
    values += [(f["low"] + f["high"]) / 2 * whole / standard for f in rates["figures"]["labour.rate"]]
    return sum(values) / len(values)


# --- measuring the plan ---------------------------------------------------------------------

def measure(levels: list[tuple]) -> dict:
    """Areas and the volume of wall over all floors. `levels` is [(floorplan, height)]."""
    from app.analysis.environment import _room_polys
    from app.building import outline
    from app.mesh.builder import MeshOptions, _plan_geometry, wall_depth_at

    built = floor = wall_m3 = tiled = 0.0
    for fp, height in levels:
        opts = MeshOptions()
        shape = outline(fp)
        built += shape.area if shape is not None else 0.0
        rooms = _room_polys(fp)
        floor += sum(poly.area for _, poly in rooms)
        tiled += sum(poly.length * WALL_TILE_M for room, poly in rooms if _is_bath(room.label))
        walls, _ = _plan_geometry(fp, opts)
        volume = walls.area * height if walls is not None else 0.0
        for o in fp.openings:
            top = o.head_m or (opts.door_height_m if o.kind == "door" else opts.window_head_m)
            sill = 0.0 if o.kind == "door" else (o.sill_m if o.sill_m is not None else opts.window_sill_m)
            volume -= o.width_m * max(min(top, height) - sill, 0) * wall_depth_at(fp, o, opts.wall_thickness_m)
        wall_m3 += max(volume, 0.0)
    return {"built_m2": built, "floor_m2": floor, "wall_m3": wall_m3, "bath_wall_m2": tiled, "floors": len(levels)}


def _is_bath(label: str | None) -> bool:
    import re

    return bool(re.search(r"bath|toilet|\bw\.?c\b|lavator|shower|ensuite|washroom|powder", (label or "").lower()))


# --- the estimate -----------------------------------------------------------------------------

def _price(rates: dict, item: str, settings: Settings) -> tuple[float, str]:
    """(rupees, where from): the person's own, the district's, or the state average."""
    if item in settings.prices:
        return settings.prices[item], "yours"
    table = rates["prices"][item]
    if settings.district and settings.district in table:
        return table[settings.district], "district"
    return table["avg"], "state"


def estimate(levels: list[tuple], settings: Settings | None = None, rates: dict | None = None) -> dict:
    settings = settings or Settings()
    rates = rates or load()
    size = measure(levels)
    area = size["built_m2"] / SQFT
    if area < 20:
        raise CostError("This plan has no rooms or walls to measure, so there is nothing to estimate yet.")
    finish = settings.finish
    low, mid, high = _range(rates, f"rate.{finish}")
    whole = settings.rate or mid

    # Materials, once with the state's average prices (what the guides' rates are taken
    # to hold) and once as they are for this plan, this district and this person.
    floor_item, floor_name = FLOORING[finish]
    wall_name, per_m3 = WALLS[settings.wall]
    amounts = {k: _range(rates, f"use.{k}")[1] * area for k in ("cement", "steel", "sand", "aggregate", "paint")}
    amounts |= {"walls": size["wall_m3"] * per_m3, "floor": size["floor_m2"] * SKIRTING_WASTE,
                "wall_tile": size["bath_wall_m2"] * SKIRTING_WASTE}
    usual = sum(_range(rates, f"use.{k}")[1] * rates["prices"][k]["avg"] for k in ("cement", "steel", "sand", "aggregate", "paint"))
    usual += _range(rates, "walls")[1] + _range(rates, "use.floor")[1] * SQFT * rates["prices"][floor_item]["avg"]
    materials = []
    for key, amount in amounts.items():
        if amount <= 0:
            continue
        item = {"walls": settings.wall, "floor": floor_item}.get(key, key)
        price, origin = _price(rates, item, settings)
        name, unit = MATERIALS[key]
        materials.append({"key": item, "name": {"walls": wall_name, "floor": floor_name}.get(key, name), "amount": round(amount, 1),
                          "unit": unit, "price": round(price, 2), "from": origin, "cost": round(amount * price)})

    # Labour: the usual rate, split over the trades, each following the wages of its people.
    usual_labour = _labour_rate(rates, finish)
    split = {k: _range(rates, f"trade.{k}")[1] for k in TRADES}

    def wage_index(who: tuple[str, ...]) -> float:
        def ratio(person: str) -> float:
            return _price(rates, person, settings)[0] / rates["prices"][person]["avg"]
        return (sum(map(ratio, who)) / len(who) + ratio("helper")) / 2

    trades = {k: usual_labour * v / sum(split.values()) * wage_index(TRADES[k][1]) * area for k, v in split.items()}
    asked = settings.labour_total or (settings.labour_rate or 0) * area
    if asked:
        factor = asked / sum(trades.values())
        trades = {k: v * factor for k, v in trades.items()}
    labour = sum(trades.values())

    # The rest of the all-in rate. With a rate of the person's own, that rate is the total.
    material_sum = sum(m["cost"] for m in materials)
    if settings.rate:
        rest = max(whole - (labour + material_sum) / area, 0.0)
    else:
        rest = max(whole - usual_labour - usual, 0.0)
    parts = {"Wiring, plumbing and sanitary ware": _range(rates, "share.services")[1] * whole,
             "Doors and windows": _range(rates, "share.doors")[1] * whole,
             "Contractor and supervision": _range(rates, "contractor")[1] * whole / _range(rates, "rate.standard")[1]}
    squeeze = min(1.0, rest / sum(parts.values()))
    parts = {k: v * squeeze for k, v in parts.items()}
    parts["Shuttering, waterproofing, putty, fittings and the rest"] = rest - sum(parts.values())
    other = [{"name": k, "cost": round(v * area)} for k, v in parts.items() if v * area >= 1]

    other_sum = sum(o["cost"] for o in other)
    transport = settings.transport or 0
    work = whole * area if settings.rate else labour + material_sum + other_sum
    total = work + transport
    spread = (1.0, 1.0) if settings.rate else (low / mid, high / mid)
    warnings = []
    for fp, _ in levels:
        if any(w.startswith("Scale uncalibrated") for w in fp.warnings):
            warnings.append("The scale of this plan is estimated, so the area and the cost are too. Calibrate it for a better figure.")
            break
    if settings.rate and labour + material_sum > work * 1.001:
        warnings.append("Your rate is less than labour and materials alone at these prices. Ask what it leaves out.")
    used = {f["source"] for k in (f"rate.{finish}", "labour.share", "labour.rate") for f in rates["figures"][k]}
    order = ["gov", *(k for k in rates["sources"] if k != "gov")]
    return {
        "total": round(total), "low": round(work * spread[0] + transport), "high": round(work * spread[1] + transport),
        "per_sqft": round(total / area), "currency": "INR",
        "area_sqft": round(area), "area_m2": round(size["built_m2"], 1), "floors": size["floors"], "wall_m3": round(size["wall_m3"], 1),
        "labour": {"cost": round(labour), "per_sqft": round(labour / area), "from": "yours" if asked else "published",
                   "trades": [{"key": k, "name": TRADES[k][0], "cost": round(v)} for k, v in trades.items()],
                   "wages": [{"key": k, "name": name, "price": round(_price(rates, k, settings)[0]), "from": _price(rates, k, settings)[1]}
                             for k, name in WAGES.items()]},
        "materials": {"cost": material_sum, "items": materials},
        "other": {"cost": other_sum, "items": other},
        "transport": {"cost": round(transport), "given": settings.transport is not None},
        "settings": settings.model_dump(), "place": DISTRICTS.get(settings.district or "", "Kerala average"),
        "vary": VARY, "excluded": EXCLUDED, "warnings": warnings, "read_on": rates["read_on"],
        "sources": [{**rates["sources"][k], "used_for": "prices and wages" if k == "gov" else "rate and labour" if k in used else "quantities"}
                    for k in order if k in rates["sources"]],
    }
