"""Daylight and natural ventilation, per room and per floor.

Two questions, answered from the plan's geometry with published methods. No
machine-learning model is involved and nothing is guessed by the LLM: every
number comes from a formula below or from a Radiance ray trace.

Daylight (overcast sky, the standard daylight-factor sky)
    A grid of points 0.75 m above each floor (the "work plane"). At each point
    the daylight factor DF = what share of the outdoor light reaches it:

    * sky component: the CIE overcast sky seen through each window of the
      room, integrated over the window (L = Lz (1 + 2 sin a) / 3);
    * internally reflected component: the BRE split-flux formula
      IRC = 0.85 W / (A (1 - R)) x (C Rfw + 5 Rcw), C = 39 (no obstruction);

    both times the glazing factor (glass transmittance x dirt x frame).
    With Radiance installed (``pip install pyradiance``) the grid is ray traced
    through the whole building instead (light through doors, from other rooms,
    shading by upper floors), see app/analysis/radiance.py.
    lux = DF x outdoor sky illuminance (10,000 lux by default).
    Targets: average DF 2% kitchens, 1.5% living rooms, 1% bedrooms
    (BS 8206-2). Bathrooms, stores and halls have none.

Ventilation (natural, windows open)
    CIBSE AM10 / BS 5925 single-room formulas:

    * single-sided, wind:  Q = 0.025 A U
    * single-sided, stack: Q = Cd A/3 sqrt(g h dT / T)
    * cross (windows on different sides, or through an open door to a room
      whose windows face another way): Q = Cd Aw U sqrt(dCp),
      1/Aw^2 = sum 1/Ai^2
    * stack through the stairs (several floors): Q = Cd Aw sqrt(2 g H dT / T)

    air changes per hour = Q x 3600 / room volume; 4 ACH is the usual purge
    rate. Window opening areas are compared with the building-code share of
    the floor area for the chosen climate (NBC India 2016 Part 3 for its
    climates; check your local bye-laws).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import LineString, Point as SPoint, Polygon
from shapely.prepared import prep

from app.models import NormalizedFloorplan

SECTORS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
CD = 0.61                 # discharge coefficient of a sharp-edged opening
G = 9.81
T_MEAN_K = 293.0
DELTA_CP = 0.5            # windward-leeward pressure coefficient difference (moderate)
C_OBSTRUCTION = 39.0      # BRE IRC coefficient for no outside obstruction
PURGE_ACH = 4.0
DEFAULT_SILL_M = 0.9
DEFAULT_HEAD_M = 2.1
DOOR_HEIGHT_M = 2.05
LUX_TARGET = 300.0        # a room "reads daylit" where the work plane gets this

# Average daylight factor targets (BS 8206-2), by words in the room name.
DF_TARGETS = (
    (("kitchen",), 2.0, "kitchen"),
    (("living", "lounge", "family", "dining", "drawing", "sitting", "study", "office",
      "hall room", "great room"), 1.5, "living room"),
    (("bed", "master", "guest", "nursery", "kids"), 1.0, "bedroom"),
)
NO_TARGET_WORDS = ("bath", "wc", "toilet", "shower", "utility", "store", "closet", "wardrobe",
                   "laundry", "corridor", "hall", "foyer", "lobby", "passage", "stair", "sauna",
                   "garage", "pantry", "porch", "terrace", "balcony", "shaft", "duct", "khh",
                   "vestibule", "entry", "entrance", "landing", "dress", "room")
WET_WORDS = ("bath", "wc", "toilet", "shower", "kitchen", "utility", "laundry", "sauna")

# Window area as a share of floor area (NBC India 2016, Part 3: openings for
# light and ventilation of habitable rooms and kitchens, excluding doors).
CLIMATE_SHARES = {
    "warm_humid": (1 / 6, "1/6 (warm-humid)"),
    "composite": (1 / 8, "1/8 (composite/temperate)"),
    "hot_dry": (1 / 10, "1/10 (hot-dry)"),
    "cold": (1 / 12, "1/12 (cold)"),
}


@dataclass
class EnvOptions:
    latitude: float | None = None
    north_offset_deg: float = 0.0
    sky_lux: float = 10000.0
    climate: str = "composite"
    wind_mps: float = 2.0            # wind at the building
    delta_t_k: float = 3.0           # indoor-outdoor temperature difference
    openable_fraction: float = 0.5   # share of each window that opens
    glazing_factor: float = 0.6      # glass 0.8 x dirt 0.9 x frame 0.85
    floor_reflectance: float = 0.2
    wall_reflectance: float = 0.5
    ceiling_reflectance: float = 0.7
    grid_m: float = 0.5
    work_plane_m: float = 0.75
    sill_m: float = DEFAULT_SILL_M
    head_m: float = DEFAULT_HEAD_M
    engine: str = "auto"             # auto | builtin | radiance
    quality: str = "fast"            # radiance: fast | accurate

    def validate(self) -> None:
        if self.climate not in CLIMATE_SHARES:
            raise ValueError(f"climate must be one of {', '.join(CLIMATE_SHARES)}")
        if not 0.2 <= self.grid_m <= 2.0:
            raise ValueError("grid_m must be between 0.2 and 2 m")
        if not 0 < self.glazing_factor <= 1 or not 0 < self.openable_fraction <= 1:
            raise ValueError("glazing_factor and openable_fraction must be in (0, 1]")
        if self.engine not in ("auto", "builtin", "radiance"):
            raise ValueError("engine must be auto, builtin or radiance")
        if self.latitude is not None and not -90 <= self.latitude <= 90:
            raise ValueError("latitude must be between -90 and 90")


@dataclass
class LevelData:
    """One storey in building coordinates (offset applied)."""

    floorplan: NormalizedFloorplan
    elevation_m: float = 0.0
    height_m: float = 2.7
    name: str = "Ground floor"
    blueprint_id: str | None = None

    @property
    def ceiling_m(self) -> float:
        # Floor to ceiling: the storey height less a slab, capped at a room height.
        return max(2.2, min(self.height_m - (0.25 if self.height_m > 2.95 else 0.0), 3.0))


@dataclass
class Window:
    index: int
    room_id: str | None
    start: np.ndarray
    end: np.ndarray
    outward: np.ndarray      # unit vector, plan, pointing outside
    sill: float
    head: float
    thickness: float
    width: float
    internal: bool = False   # rooms on both sides: borrowed light only
    bearing: float = 0.0
    openable: float = 0.5    # share that opens for air

    @property
    def open_area(self) -> float:
        return self.area * self.openable

    @property
    def area(self) -> float:
        return self.width * max(self.head - self.sill, 0.0)

    @property
    def mid(self) -> np.ndarray:
        return (self.start + self.end) / 2


# --- room helpers ------------------------------------------------------------------
def _room_polys(fp: NormalizedFloorplan) -> list[tuple]:
    out = []
    for room in fp.rooms:
        if len(room.polygon) < 3:
            continue
        poly = Polygon([(p.x, p.y) for p in room.polygon])
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty or poly.area < 0.3:
            continue
        if poly.geom_type != "Polygon":
            poly = max(poly.geoms, key=lambda g: g.area)
        out.append((room, poly))
    return out


def _room_at(rooms, x: float, y: float):
    point = SPoint(x, y)
    for room, poly in rooms:
        if poly.buffer(0.02).contains(point):
            return room
    return None


def _bearing(vx: float, vy: float, north_offset_deg: float) -> float:
    return (math.degrees(math.atan2(vx, vy)) + north_offset_deg) % 360.0


def sector(bearing_deg: float) -> str:
    return SECTORS[int(round(bearing_deg / 45.0)) % 8]


def _spread(bearings: list[float]) -> float:
    largest = 0.0
    for i, a in enumerate(bearings):
        for b in bearings[i + 1:]:
            d = abs(a - b) % 360.0
            largest = max(largest, min(d, 360.0 - d))
    return largest


def _thickness(fp: NormalizedFloorplan, opening) -> float:
    if opening.wall_index is not None and 0 <= opening.wall_index < len(fp.walls):
        t = fp.walls[opening.wall_index].thickness_m
        if t:
            return float(t)
    return 0.15


def windows_of(level: LevelData, rooms, opts: EnvOptions) -> list[Window]:
    """Every window with the room it lights and the way it faces.

    The room is found by probing both sides of the window line; the side with
    no room is outside. A window with rooms on both sides lights neither from
    the sky (borrowed light), and is kept only for airflow between rooms.
    """
    fp = level.floorplan
    top = level.ceiling_m
    out: list[Window] = []
    for index, o in enumerate(fp.openings):
        if o.kind != "window":
            continue
        a = np.array([o.start.x, o.start.y], dtype=float)
        b = np.array([o.end.x, o.end.y], dtype=float)
        length = float(np.hypot(*(b - a)))
        if length < 0.2:
            continue
        u = (b - a) / length
        n = np.array([-u[1], u[0]])
        thick = _thickness(fp, o)
        mid = (a + b) / 2
        probe = thick / 2 + 0.25
        left = _room_at(rooms, *(mid + n * probe))
        right = _room_at(rooms, *(mid - n * probe))
        if left is None and right is None:
            continue
        internal = left is not None and right is not None and left.id != right.id
        room = left or right
        outward = -n if left is not None else n
        sill = o.sill_m if o.sill_m is not None else opts.sill_m
        head = min(o.head_m or opts.head_m, top)
        if head - sill < 0.1:
            continue
        out.append(Window(
            index=index, room_id=room.id, start=a, end=b, outward=outward,
            sill=sill, head=head, thickness=thick, width=max(o.width_m, length),
            internal=internal,
            bearing=_bearing(outward[0], outward[1], opts.north_offset_deg),
            openable=o.openable if o.openable is not None else opts.openable_fraction,
        ))
    return out


def doors_between(level: LevelData, rooms) -> list[tuple[str, str | None, float]]:
    """(room a, room b or None for outside, door area) for every door."""
    out = []
    fp = level.floorplan
    for o in fp.openings:
        if o.kind != "door":
            continue
        a = np.array([o.start.x, o.start.y])
        b = np.array([o.end.x, o.end.y])
        length = float(np.hypot(*(b - a)))
        if length < 0.3:
            continue
        u = (b - a) / length
        n = np.array([-u[1], u[0]])
        mid = (a + b) / 2
        probe = _thickness(fp, o) / 2 + 0.25
        left = _room_at(rooms, *(mid + n * probe))
        right = _room_at(rooms, *(mid - n * probe))
        if left is None and right is None:
            continue
        if left is not None and right is not None and left.id == right.id:
            continue
        first = left or right
        other = right if left is not None else None
        out.append((first.id, other.id if other is not None else None,
                    max(o.width_m, length) * min(o.head_m or DOOR_HEIGHT_M, level.ceiling_m)))
    return out


def df_target(label: str | None) -> tuple[float | None, str]:
    text = (label or "").lower()
    if not text:
        return None, "unnamed room"
    for words, target, kind in DF_TARGETS:
        if any(w in text for w in words):
            return target, kind
    if any(w in text for w in NO_TARGET_WORDS):
        return None, "service space"
    return 1.0, "habitable room"


def _is_wet(label: str | None) -> bool:
    text = (label or "").lower()
    return any(w in text for w in WET_WORDS)


# --- daylight grid ------------------------------------------------------------------
def grid_points(poly: Polygon, spacing: float) -> np.ndarray:
    """Points on a building-wide grid inside the room, kept 0.3 m off the walls."""
    inner = poly.buffer(-0.3)
    if inner.is_empty:
        inner = poly.buffer(-0.1)
    if inner.is_empty:
        c = poly.representative_point()
        return np.array([[c.x, c.y]])
    x0, y0, x1, y1 = inner.bounds
    xs = np.arange(math.floor(x0 / spacing) * spacing + spacing / 2, x1, spacing)
    ys = np.arange(math.floor(y0 / spacing) * spacing + spacing / 2, y1, spacing)
    test = prep(inner)
    pts = [(x, y) for x in xs for y in ys if test.contains(SPoint(x, y))]
    if not pts:
        c = inner.representative_point()
        pts = [(c.x, c.y)]
    return np.array(pts, dtype=float)


def _window_patches(w: Window, step: float = 0.2):
    """Patch centres (plan x, y, height z) and area of a window's glazing."""
    nu = max(3, int(math.ceil(w.width / step)))
    nv = max(3, int(math.ceil((w.head - w.sill) / step)))
    us = (np.arange(nu) + 0.5) / nu
    vs = (np.arange(nv) + 0.5) / nv
    along = w.start[None, :] + (w.end - w.start)[None, :] * us[:, None]  # (nu, 2)
    zs = w.sill + (w.head - w.sill) * vs
    xy = np.repeat(along, nv, axis=0)
    z = np.tile(zs, nu)
    area = w.area / (nu * nv)
    return xy, z, area


def sky_component(points: np.ndarray, work_plane: float, w: Window) -> np.ndarray:
    """Sky component (%, unglazed) at points from one window, CIE overcast sky."""
    xy, z, area = _window_patches(w)
    d_xy = xy[None, :, :] - points[:, None, :]               # (p, k, 2)
    dz = (z[None, :] - work_plane)                            # (1, k)
    dz = np.broadcast_to(dz, d_xy.shape[:2])
    r2 = (d_xy ** 2).sum(-1) + dz ** 2
    r = np.sqrt(r2)
    out_dot = (d_xy * w.outward[None, None, :]).sum(-1)      # ray leaves through the window
    cos_w = np.clip(out_dot / r, 0.0, 1.0)
    sin_alt = np.clip(dz / r, 0.0, 1.0)                       # only sky above the work plane
    domega = area * cos_w / np.maximum(r2, 1e-6)
    lum = (1.0 + 2.0 * sin_alt) / 3.0
    e = (lum * sin_alt * domega).sum(-1)
    return e / (7.0 * math.pi / 9.0) * 100.0


def _visible(points: np.ndarray, poly: Polygon, w: Window) -> np.ndarray:
    """Points that see the window's middle without crossing the room outline."""
    inner = w.mid - w.outward * (w.thickness / 2 + 0.03)
    room = prep(poly.buffer(0.05))
    return np.array([room.covers(LineString([tuple(p), tuple(inner)])) for p in points])


@dataclass
class RoomSurfaces:
    floor: float
    perimeter: float
    height: float
    windows: float
    window_mid: float

    def reflectances(self, o: EnvOptions) -> tuple[float, float, float, float]:
        walls = max(self.perimeter * self.height - self.windows, 0.0)
        total = 2 * self.floor + self.perimeter * self.height
        mean = (self.floor * o.floor_reflectance + self.floor * o.ceiling_reflectance
                + walls * o.wall_reflectance + self.windows * 0.1) / max(total, 1e-6)
        low = self.perimeter * self.window_mid
        high = self.perimeter * max(self.height - self.window_mid, 0.0)
        r_fw = (self.floor * o.floor_reflectance + low * o.wall_reflectance) / max(self.floor + low, 1e-6)
        r_cw = (self.floor * o.ceiling_reflectance + high * o.wall_reflectance) / max(self.floor + high, 1e-6)
        return total, mean, r_fw, r_cw


def internally_reflected(s: RoomSurfaces, o: EnvOptions) -> float:
    """BRE split-flux IRC (%, unglazed) for a room."""
    if s.windows <= 0:
        return 0.0
    total, mean, r_fw, r_cw = s.reflectances(o)
    return 0.85 * s.windows / (total * (1 - mean)) * (C_OBSTRUCTION * r_fw + 5 * r_cw)


# --- ventilation ------------------------------------------------------------------------
def _series(*areas: float) -> float:
    areas = [a for a in areas if a > 0]
    if not areas:
        return 0.0
    return 1.0 / math.sqrt(sum(1.0 / a ** 2 for a in areas))


def single_sided(area: float, height: float, o: EnvOptions) -> float:
    """m^3/s through one side's openings: the larger of wind and stack."""
    if area <= 0:
        return 0.0
    wind = 0.025 * area * o.wind_mps
    stack = CD * area / 3 * math.sqrt(G * max(height, 0.1) * o.delta_t_k / T_MEAN_K)
    return max(wind, stack)


def cross(a1: float, a2: float, o: EnvOptions, *more: float) -> float:
    aw = _series(a1, a2, *more)
    return CD * aw * o.wind_mps * math.sqrt(DELTA_CP)


def _groups(windows: list[Window]) -> list[list[Window]]:
    """Windows grouped by the way they face (within 60 degrees)."""
    groups: list[list[Window]] = []
    for w in sorted(windows, key=lambda w: w.bearing):
        for g in groups:
            if _spread([g[0].bearing, w.bearing]) < 60:
                g.append(w)
                break
        else:
            groups.append([w])
    return groups


def _rate_ach(ach: float) -> str:
    if ach >= PURGE_ACH:
        return "good"
    if ach >= 2.0:
        return "fair"
    return "poor"


# --- the analysis ---------------------------------------------------------------------
@dataclass
class _RoomWork:
    level: int
    room: object
    poly: Polygon
    windows: list[Window] = field(default_factory=list)
    points: np.ndarray | None = None
    df: np.ndarray | None = None


def analyse(levels: list[LevelData], opts: EnvOptions | None = None) -> dict:
    """Daylight and ventilation for every room of every level."""
    opts = opts or EnvOptions()
    opts.validate()
    if not levels:
        raise ValueError("Nothing to analyse: no levels.")
    notes: list[str] = []
    work: list[_RoomWork] = []
    level_windows: list[list[Window]] = []
    level_doors: list[list] = []
    level_rooms: list[list] = []
    for i, level in enumerate(levels):
        rooms = _room_polys(level.floorplan)
        level_rooms.append(rooms)
        wins = windows_of(level, rooms, opts)
        level_windows.append(wins)
        level_doors.append(doors_between(level, rooms))
        for room, poly in rooms:
            rw = _RoomWork(level=i, room=room, poly=poly,
                           windows=[w for w in wins if w.room_id == room.id and not w.internal])
            rw.points = grid_points(poly, opts.grid_m)
            work.append(rw)

    if not any(level_windows):
        notes.append("No windows were found next to a room, so every room reads as dark "
                     "and unventilated. Check the windows on the plan.")

    # Builtin daylight (always computed: it is the fallback and the cross-check).
    for rw in work:
        level = levels[rw.level]
        surfaces = RoomSurfaces(
            floor=rw.poly.area, perimeter=rw.poly.length, height=level.ceiling_m,
            windows=sum(w.area for w in rw.windows),
            window_mid=(np.mean([(w.sill + w.head) / 2 for w in rw.windows])
                        if rw.windows else 1.5))
        irc = internally_reflected(surfaces, opts)
        sc = np.zeros(len(rw.points))
        for w in rw.windows:
            seen = _visible(rw.points, rw.poly, w)
            if seen.any():
                sc[seen] += sky_component(rw.points[seen], opts.work_plane_m, w)
        rw.df = (sc + irc) * opts.glazing_factor

    engine = "builtin"
    if opts.engine in ("auto", "radiance"):
        from app.analysis import radiance

        if radiance.available():
            try:
                traced = radiance.trace_daylight(
                    levels, [(rw.level, rw.points) for rw in work], opts)
                for rw, df in zip(work, traced):
                    rw.df = df
                engine = "radiance"
            except Exception as exc:  # noqa: BLE001 - fall back to the formulas
                notes.append(f"Radiance failed ({exc}); used the built-in daylight method.")
        elif opts.engine == "radiance":
            notes.append("Radiance is not installed (pip install pyradiance); "
                         "used the built-in daylight method.")

    share, share_text = CLIMATE_SHARES[opts.climate]
    findings: list[dict] = []
    report_levels = []
    by_id = {}
    for i, level in enumerate(levels):
        rooms_out = []
        points_out = []
        level_work = [r for r in work if r.level == i]
        # Twin flats repeat their room names: number the repeats so findings
        # can tell "Living Room" from "Living Room 2".
        seen: dict[str, int] = {}
        counts: dict[str, int] = {}
        for rw in level_work:
            key = (rw.room.label or rw.room.id).strip().lower()
            counts[key] = counts.get(key, 0) + 1
        for rw in level_work:
            room = rw.room
            label = room.label or room.id
            key = label.strip().lower()
            seen[key] = seen.get(key, 0) + 1
            name = label if counts[key] == 1 or seen[key] == 1 else f"{label} ({seen[key]})"
            df = rw.df if rw.df is not None else np.zeros(len(rw.points))
            for (x, y), v in zip(rw.points, df):
                points_out.append([round(float(x), 2), round(float(y), 2), round(float(v), 2)])
            avg = float(df.mean()) if len(df) else 0.0
            low = float(df.min()) if len(df) else 0.0
            lux = df * opts.sky_lux / 100.0
            target, kind = df_target(room.label)
            window_area = sum(w.area for w in rw.windows)
            openable = sum(w.open_area for w in rw.windows)
            height = level.ceiling_m
            volume = rw.poly.area * height
            if not rw.windows:
                # Ray tracing sees light borrowed through doors, stairwells
                # and open plan; the formulas only count a room's own windows.
                d_status = "borrowed light" if avg >= 1.0 else "no window"
            elif target is None:
                d_status = "no target"
            elif avg >= target:
                d_status = "meets target"
            elif avg >= 0.7 * target:
                d_status = "slightly low"
            else:
                d_status = "too dark"
            daylight = {
                "avg_df": round(avg, 2), "min_df": round(low, 2),
                "uniformity": round(low / avg, 2) if avg > 0 else 0.0,
                "avg_lux": round(float(lux.mean()) if len(lux) else 0.0),
                "daylit_share": round(float((lux >= LUX_TARGET).mean()) if len(lux) else 0.0, 2),
                "target_df": target, "room_kind": kind, "status": d_status,
            }
            entry = {
                "room_id": room.id, "label": room.label, "name": name, "level": i,
                "floor_area_m2": round(rw.poly.area, 2), "volume_m3": round(volume, 1),
                "window_area_m2": round(window_area, 2), "openable_area_m2": round(openable, 2),
                "window_to_floor": round(window_area / rw.poly.area, 3) if rw.poly.area else 0.0,
                "sectors": sorted({sector(w.bearing) for w in rw.windows}),
                "daylight": daylight,
            }
            rooms_out.append(entry)
            by_id[(i, room.id)] = (entry, rw)
        report_levels.append({
            "index": i, "name": level.name, "elevation_m": level.elevation_m,
            "height_m": level.height_m, "blueprint_id": level.blueprint_id,
            "grid_m": opts.grid_m, "points": points_out, "rooms": rooms_out,
            "windows": [{"room_id": w.room_id, "sector": sector(w.bearing),
                         "area_m2": round(w.area, 2), "internal": w.internal,
                         "start": [round(float(w.start[0]), 2), round(float(w.start[1]), 2)],
                         "end": [round(float(w.end[0]), 2), round(float(w.end[1]), 2)],
                         "outward": [round(float(w.outward[0]), 3), round(float(w.outward[1]), 3)]}
                        for w in level_windows[i]],
        })

    # Ventilation, room by room.
    flows = []  # arrows for the viewer
    for (i, room_id), (entry, rw) in by_id.items():
        level = levels[i]
        height = level.ceiling_m
        volume = max(entry["volume_m3"], 1e-6)
        opening = [w for w in rw.windows if w.open_area > 0.01]
        groups = _groups(opening)
        openable = [sum(w.open_area for w in g) for g in groups]
        mode, via, q = "none", None, 0.0
        if len(groups) >= 2:
            big = sorted(openable, reverse=True)
            q = cross(big[0], sum(big[1:]), opts)
            mode = "cross"
            a, b = sorted(groups, key=lambda g: -sum(w.open_area for w in g))[:2]
            flows.append({"level": i, "kind": "cross", "room_id": room_id,
                          "from": [round(float(v), 2) for v in a[0].mid],
                          "to": [round(float(v), 2) for v in b[0].mid]})
        elif groups:
            win_h = max(w.head - w.sill for w in opening)
            q = single_sided(openable[0], win_h, opts)
            mode = "single-sided"
            # Through an open door to a neighbour whose windows face another way.
            best = None
            for a, b, door_area in level_doors[i]:
                other = b if a == room_id else a if b == room_id else None
                if other is None or (i, other) not in by_id:
                    continue
                nwin = [w for w in by_id[(i, other)][1].windows if w.open_area > 0.01]
                if not nwin or _spread([opening[0].bearing] + [w.bearing for w in nwin]) < 90:
                    continue
                other_open = sum(w.open_area for w in nwin)
                q_through = cross(openable[0], other_open, opts, door_area)
                if best is None or q_through > best[0]:
                    best = (q_through, other, nwin[0])
            if best and best[0] > q:
                q, via = best[0], best[1]
                mode = "through"
                flows.append({"level": i, "kind": "through", "room_id": room_id, "via": via,
                              "from": [round(float(v), 2) for v in opening[0].mid],
                              "to": [round(float(v), 2) for v in best[2].mid]})
        ach = q * 3600.0 / volume
        if mode == "none":
            if _is_wet(entry["label"]):
                status = "needs extract fan"
            elif rw.windows:
                status = "windows do not open"
            else:
                status = "no openable window"
        else:
            status = _rate_ach(ach)
        ratio = entry["window_to_floor"]
        target, _kind = df_target(entry["label"])
        habitable = target is not None or "kitchen" in (entry["label"] or "").lower()
        entry["ventilation"] = {
            "mode": mode, "via": via, "via_label": _label(by_id, i, via),
            "airflow_m3h": round(q * 3600.0), "ach": round(ach, 1), "status": status,
            "purge_ach": PURGE_ACH,
            "opening_share_target": round(share, 3) if habitable else None,
            "opening_share_ok": (ratio >= share) if habitable else None,
        }

    # Stack ventilation through the stairs (buildings with several floors).
    stack = None
    if len(levels) >= 2:
        order = sorted(range(len(levels)), key=lambda k: levels[k].elevation_m)
        low, high = order[0], order[-1]
        a_low = sum(w.open_area for w in level_windows[low] if not w.internal)
        a_high = sum(w.open_area for w in level_windows[high] if not w.internal)
        stair_area = sum(Polygon([(p.x, p.y) for p in st.polygon]).area
                         for k in order[:-1] for st in levels[k].floorplan.stairs
                         if len(st.polygon) >= 3)
        if a_low > 0 and a_high > 0 and stair_area > 0:
            mid_low = np.mean([(w.sill + w.head) / 2 for w in level_windows[low]]) + levels[low].elevation_m
            mid_high = np.mean([(w.sill + w.head) / 2 for w in level_windows[high]]) + levels[high].elevation_m
            h = max(float(mid_high - mid_low), 0.5)
            q = CD * _series(a_low, a_high, stair_area) * math.sqrt(2 * G * h * opts.delta_t_k / T_MEAN_K)
            total_volume = sum(e["volume_m3"] for e, _ in by_id.values())
            stack = {
                "height_m": round(h, 2), "stair_area_m2": round(stair_area, 2),
                "airflow_m3h": round(q * 3600.0),
                "ach": round(q * 3600.0 / max(total_volume, 1e-6), 2),
                "message": (f"Warm air rises up the stairs: with the windows open on "
                            f"{levels[low].name} and {levels[high].name} ({h:.1f} m apart) "
                            f"and {opts.delta_t_k:g} K warmer inside, about "
                            f"{q * 3600:.0f} m³/h flows through the house "
                            f"({q * 3600 / max(total_volume, 1e-6):.1f} air changes per hour)."),
            }
            for k in order[:-1]:
                for st in levels[k].floorplan.stairs:
                    c = Polygon([(p.x, p.y) for p in st.polygon]).centroid
                    flows.append({"level": k, "kind": "stack", "room_id": st.room_id,
                                  "from": [round(c.x, 2), round(c.y, 2)],
                                  "to": [round(c.x, 2), round(c.y, 2)],
                                  "rise_m": round(levels[high].elevation_m - levels[k].elevation_m
                                                  + levels[high].ceiling_m, 2)})
        elif stair_area > 0:
            notes.append("Stack ventilation through the stairs needs openable windows on the "
                         "lowest and the top floor.")
        elif stair_area <= 0:
            notes.append("No stairs on the plans, so stack ventilation between floors was not estimated.")

    # Findings, worst first.
    for (i, room_id), (entry, _rw) in by_id.items():
        name = entry["name"] + (f" on {levels[i].name}" if len(levels) > 1 else "")
        d = entry["daylight"]
        v = entry["ventilation"]
        if d["status"] == "too dark":
            findings.append(_finding("warning", "daylight", i, room_id,
                            f"{name} is dark: average daylight factor {d['avg_df']:.1f}% "
                            f"(about {d['avg_lux']} lux under a {opts.sky_lux:,.0f} lux sky); "
                            f"a {d['room_kind']} should reach {d['target_df']:g}%."))
        elif d["status"] == "slightly low":
            findings.append(_finding("info", "daylight", i, room_id,
                            f"{name} is a little under its daylight target "
                            f"({d['avg_df']:.1f}% against {d['target_df']:g}%)."))
        elif d["status"] == "no window" and d["target_df"] is not None:
            findings.append(_finding("warning", "daylight", i, room_id,
                            f"{name} has no window: no daylight at all."))
        elif d["status"] == "borrowed light" and d["target_df"] is not None:
            findings.append(_finding("info", "daylight", i, room_id,
                            f"{name} has no window of its own; it borrows daylight from next "
                            f"door ({d['avg_df']:.1f}% average)."))
        if v["status"] == "poor":
            findings.append(_finding("warning", "ventilation", i, room_id,
                            f"{name} airs poorly: about {v['ach']:g} air changes per hour with "
                            f"windows open ({v['mode']}); {PURGE_ACH:g} is the usual purge rate."))
        if v["status"] == "windows do not open" and d["target_df"] is not None:
            findings.append(_finding("warning", "ventilation", i, room_id,
                            f"{name} has windows but none of them open (fixed glazing): "
                            "no natural ventilation."))
        if v["status"] == "needs extract fan":
            findings.append(_finding("info", "ventilation", i, room_id,
                            f"{name} has no openable window: it needs a mechanical extract fan."))
        if v["opening_share_ok"] is False:
            findings.append(_finding("info", "openings", i, room_id,
                            f"{name}: windows are {entry['window_to_floor']:.0%} of the floor area; "
                            f"the code share for this climate is {share_text}."))
    findings.sort(key=lambda f: (f["severity"] != "warning", f["level"], f["category"]))

    basis = [
        f"Daylight engine: {engine}. Overcast (CIE) sky of {opts.sky_lux:,.0f} lux; "
        f"grid every {opts.grid_m:g} m at {opts.work_plane_m:g} m above the floor.",
        f"Glazing factor {opts.glazing_factor:g} (glass x dirt x frame); reflectances floor "
        f"{opts.floor_reflectance:g}, walls {opts.wall_reflectance:g}, ceiling {opts.ceiling_reflectance:g}.",
        "Built-in method: CIE overcast sky component through each room's own windows plus the "
        "BRE split-flux internally reflected component; no outside obstructions.",
        "Daylight factor targets (average): kitchen 2%, living room 1.5%, bedroom 1% (BS 8206-2).",
        f"Ventilation: CIBSE AM10 / BS 5925 formulas, wind {opts.wind_mps:g} m/s at the building, "
        f"{opts.delta_t_k:g} K inside-outside, {opts.openable_fraction:.0%} of each window opens, "
        f"Cd {CD}, wind pressure difference {DELTA_CP}.",
        f"Window share of floor area compared with {share_text} (NBC India 2016 Part 3); "
        "check local bye-laws.",
        "Window heights: from the drawing when it has them (IFC), else "
        f"{opts.sill_m:g}-{opts.head_m:g} m.",
    ]
    if opts.latitude is not None:
        altitude = max(0.0, 90.0 - abs(opts.latitude - (23.44 if opts.latitude >= 0 else -23.44)))
        basis.append(f"Summer noon sun at latitude {opts.latitude:g}: {altitude:.0f}° above the horizon.")
        south = sum(w.area for ws in level_windows for w in ws
                    if sector(w.bearing) in (("S", "SE", "SW") if opts.latitude >= 0 else ("N", "NE", "NW")))
        if altitude >= 55 and south > 0:
            findings.append(_finding("info", "sun", None, None,
                            f"{south:.1f} m² of glazing faces the midday sun ({altitude:.0f}° high in "
                            "summer): a short overhang shades it well."))
    if opts.north_offset_deg == 0.0:
        notes.append("North was not set: the top of the drawing is taken as north.")

    return {
        "engine": engine,
        "sky_lux": opts.sky_lux,
        "climate": opts.climate,
        "levels": report_levels,
        "stack": stack,
        "flows": flows,
        "findings": findings,
        "notes": notes,
        "basis": basis,
    }


def _label(by_id, level: int, room_id: str | None) -> str | None:
    if room_id is None or (level, room_id) not in by_id:
        return None
    return by_id[(level, room_id)][0]["name"]


def _finding(severity: str, category: str, level, room_id, message: str) -> dict:
    return {"severity": severity, "category": category, "level": level,
            "room_id": room_id, "message": message}
