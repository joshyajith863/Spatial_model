"""Deterministic site screening (WORKPLAN Phase 10, minimal).

This is a **proxy** report, not an energy or daylight simulation. It answers
three questions from geometry alone:

  * how much glazing each room has (window-to-floor ratio),
  * which compass facade that glazing faces (matched wall normal + north offset),
  * whether a room has windows on different sides (cross-ventilation possible).

No code numbers are cited and no result is fabricated: every value is computed
from the floorplan and the caller's latitude/assumptions, and the limits used
are stated as rules of thumb in `basis`.
"""
from __future__ import annotations

import math

from shapely.geometry import Point as SPoint, Polygon

from app.models import NormalizedFloorplan

SECTORS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
SUMMER_DECLINATION_DEG = 23.44
# Rules of thumb, not code values: glazing below 10% of floor area usually reads
# as dark; above 30% it tends to overheat/glare in summer.
MIN_WINDOW_FLOOR_RATIO = 0.10
MAX_WINDOW_FLOOR_RATIO = 0.30
# Bearings must differ by at least this much for air to cross a room.
CROSS_VENTILATION_MIN_SPREAD_DEG = 90.0
PROBE_M = 0.3


def solar_noon_altitude(latitude_deg: float) -> float:
    """Sun height at solar noon on the summer solstice (degrees above horizon)."""
    declination = SUMMER_DECLINATION_DEG if latitude_deg >= 0 else -SUMMER_DECLINATION_DEG
    return max(0.0, 90.0 - abs(latitude_deg - declination))


def _bearing(vector_x: float, vector_y: float, north_offset_deg: float) -> float:
    """Compass bearing of a plan vector; plan +y is north before the offset."""
    return (math.degrees(math.atan2(vector_x, vector_y)) + north_offset_deg) % 360.0


def _sector(bearing_deg: float) -> str:
    return SECTORS[int(round(bearing_deg / 45.0)) % 8]


def _angular_spread(bearings: list[float]) -> float:
    """Largest shortest-arc difference between any two bearings."""
    largest = 0.0
    for i, first in enumerate(bearings):
        for second in bearings[i + 1:]:
            diff = abs(first - second) % 360.0
            largest = max(largest, min(diff, 360.0 - diff))
    return largest


def analyse_site(
    floorplan: NormalizedFloorplan,
    latitude: float,
    north_offset_deg: float = 0.0,
    sill_m: float = 0.9,
    head_m: float = 2.1,
) -> dict:
    """Screen a floorplan for daylight, orientation and ventilation issues."""
    if not -90.0 <= latitude <= 90.0:
        raise ValueError("latitude must be between -90 and 90")
    if head_m <= sill_m or sill_m < 0:
        raise ValueError("window head must be above the sill (and the sill >= 0)")

    rooms = [
        (room, Polygon([(point.x, point.y) for point in room.polygon]))
        for room in floorplan.rooms
        if len(room.polygon) >= 3
    ]
    plan_centre = None
    if rooms:
        xs = [coord[0] for _, polygon in rooms for coord in polygon.exterior.coords]
        ys = [coord[1] for _, polygon in rooms for coord in polygon.exterior.coords]
        plan_centre = SPoint(sum(xs) / len(xs), sum(ys) / len(ys))

    def room_at(point: SPoint):
        for room, polygon in rooms:
            if polygon.buffer(0.01).contains(point):
                return room
        return None

    window_height = head_m - sill_m
    windows: list[dict] = []
    unmatched = 0
    for index, opening in enumerate(floorplan.openings):
        if opening.kind != "window":
            continue
        room = None
        outward = None
        if opening.wall_index is not None and 0 <= opening.wall_index < len(floorplan.walls):
            wall = floorplan.walls[opening.wall_index]
            dx = wall.end.x - wall.start.x
            dy = wall.end.y - wall.start.y
            length = math.hypot(dx, dy)
            if length > 0:
                nx, ny = -dy / length, dx / length
                mid = SPoint((wall.start.x + wall.end.x) / 2, (wall.start.y + wall.end.y) / 2)
                for sign in (1.0, -1.0):
                    probe = SPoint(mid.x + nx * PROBE_M * sign, mid.y + ny * PROBE_M * sign)
                    found = room_at(probe)
                    if found is not None:
                        room = found
                        outward = (-nx * sign, -ny * sign)
                        break
                if outward is None and plan_centre is not None:
                    # No room on either side (detached wall): point away from the plan.
                    sign = 1.0 if (mid.x - plan_centre.x) * nx + (mid.y - plan_centre.y) * ny >= 0 else -1.0
                    outward = (nx * sign, ny * sign)
        if outward is None:
            unmatched += 1
            continue

        bearing = _bearing(outward[0], outward[1], north_offset_deg)
        windows.append({
            "index": index,
            "room_id": room.id if room else None,
            "bearing_deg": round(bearing, 1),
            "sector": _sector(bearing),
            "width_m": round(max(opening.width_m, 0.0), 3),
            "area_m2": round(max(opening.width_m, 0.0) * window_height, 3),
        })

    room_reports: list[dict] = []
    findings: list[dict] = []
    for room, polygon in rooms:
        room_windows = [window for window in windows if window["room_id"] == room.id]
        glazing = sum(window["area_m2"] for window in room_windows)
        ratio = glazing / room.area_m2 if room.area_m2 > 0 else 0.0
        sectors = sorted({window["sector"] for window in room_windows})
        room_reports.append({
            "room_id": room.id,
            "label": room.label,
            "floor_area_m2": round(room.area_m2, 2),
            "glazing_area_m2": round(glazing, 2),
            "window_to_floor": round(ratio, 3),
            "sectors": sectors,
        })

        if room_windows and ratio < MIN_WINDOW_FLOOR_RATIO:
            findings.append({
                "severity": "warning", "category": "daylight_low", "room_id": room.id,
                "message": f"{room.label or room.id}: glazing is {ratio:.1%} of floor area "
                           f"(under {MIN_WINDOW_FLOOR_RATIO:.0%}); the room may read as dark.",
            })
        if room_windows and ratio > MAX_WINDOW_FLOOR_RATIO:
            findings.append({
                "severity": "warning", "category": "daylight_high", "room_id": room.id,
                "message": f"{room.label or room.id}: glazing is {ratio:.1%} of floor area "
                           f"(over {MAX_WINDOW_FLOOR_RATIO:.0%}); expect summer gain and glare.",
            })
        if room_windows:
            spread = _angular_spread([window["bearing_deg"] for window in room_windows])
            if spread < CROSS_VENTILATION_MIN_SPREAD_DEG:
                findings.append({
                    "severity": "warning", "category": "single_sided_ventilation",
                    "room_id": room.id,
                    "message": f"{room.label or room.id}: windows span {spread:.0f}° "
                               f"(under {CROSS_VENTILATION_MIN_SPREAD_DEG:.0f}°); "
                               "cross-ventilation is unlikely.",
                })

    altitude = solar_noon_altitude(latitude)
    south_windows = [w for w in windows if w["sector"] in ("S", "SE", "SW")]
    east_west = [w for w in windows if w["sector"] in ("E", "W")]
    if altitude >= 55.0 and south_windows:
        findings.append({
            "severity": "warning", "category": "summer_sun_south", "room_id": None,
            "message": f"Summer noon sun stands {altitude:.0f}° high: "
                       f"{sum(w['area_m2'] for w in south_windows):.2f} m² of south-ish glazing "
                       "faces steep direct gain; consider shading or overhangs.",
        })
    if altitude < 35.0 and east_west:
        findings.append({
            "severity": "warning", "category": "summer_sun_east_west", "room_id": None,
            "message": f"Summer noon sun is only {altitude:.0f}° high: "
                       f"{sum(w['area_m2'] for w in east_west):.2f} m² of east/west glazing "
                       "takes low morning/evening sun.",
        })
    if unmatched:
        findings.append({
            "severity": "info", "category": "unmatched_windows", "room_id": None,
            "message": f"{unmatched} window(s) could not be matched to a wall and were "
                       "left out of the orientation report.",
        })
    if north_offset_deg == 0.0:
        findings.append({
            "severity": "info", "category": "north_assumed", "room_id": None,
            "message": "No north offset was given; the plan's +y axis is treated as north.",
        })

    findings.sort(key=lambda item: (item["severity"] != "warning", item["category"]))

    basis = [
        f"Window height is assumed {sill_m:g} m sill to {head_m:g} m head; "
        "glazing area = opening width x height.",
        "Orientation comes from the normal of each window's matched wall, rotated by "
        "north_offset_deg (plan +y = north at 0).",
        "Summer noon altitude = 90° - |latitude - 23.44°| (solar noon only; longitude and "
        "hourly sun paths are not modelled).",
        f"Window-to-floor limits ({MIN_WINDOW_FLOOR_RATIO:.0%}/{MAX_WINDOW_FLOOR_RATIO:.0%}) "
        "and the ventilation spread limit are rules of thumb, not quoted code values.",
        "This is a screening proxy: it does not compute energy, shading, or HVAC loads.",
    ]
    return {
        "latitude": latitude,
        "north_offset_deg": north_offset_deg,
        "sill_m": sill_m,
        "head_m": head_m,
        "summer_noon_altitude_deg": round(altitude, 1),
        "windows": windows,
        "rooms": room_reports,
        "findings": findings,
        "basis": basis,
    }
